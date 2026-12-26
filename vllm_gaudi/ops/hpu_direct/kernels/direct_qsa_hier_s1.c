// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Hierarchical QSA Decode Indexer Stage 1 (Coarse Block Scoring):
//   - Scores compressed sub-block summaries comp_summary_u32 [64, n_subs, num_blks_p1] UINT32
//     against all active decode/MTP queries q_idx [128, 4, V, B] BF16 (skipping tokens with
//     vis_groups[l, b] <= 512), taking max across active tokens and across n_subs sub-blocks
//     per logical KV block.
//   - On-the-fly 10-cycle flat [32, 64] -> [lo0..31, hi0..31] de-interleave + 5-stage 32x32
//     SIMD butterfly transpose converts 32 flat summary rows (blk_batch = 32 / n_subs blocks)
//     into exact Layout-B in VLM for zero-reduction 4-head ReLU-summed BF16 MACs.
//   - Chunks are rounded to exact multiples of 64 blocks (256B-aligned float64 stores) so
//     adjacent cores never overlap and zero partial stores are issued.
//   - VLM: hs1_q_vlm[256] (64 KiB) + hs1_c_vlm[32] (8 KiB) = 72 KiB <= 80 KiB. Strictly 0 LUT.
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   q_idx:            [128, 4, V, B] BF16          (PyTorch [B, V, 4, 128])
//   comp_summary_u32: [64, n_subs, num_blks_p1] U32 (PyTorch [num_blks+1, n_subs, 128] BF16)
//   bt:               [max_blks, B] INT32          (PyTorch [B, max_blks])
//   vis_groups:       [V, B] INT32                 (PyTorch [B, V])
//
// Output:
//   coarse_scores:    [max_blks, B] FP32 (SRAM)    (PyTorch [B, max_blks])
//
// Grid: [num_chunks, B, 1, 1, 1]
#include "direct_common.h"

__local__ bfloat128 hs1_q_vlm[256];            // 64 KiB VLM: up to 2 active tokens * 4 heads * 32 chunks
__local__ float64   hs1_c_vlm[32];             //  8 KiB VLM: 32-row Layout-B transposed summary block
__local__ unsigned int hs1_q_slm[2 * 4 * 64];  //  2 KiB SLM: extra active tokens (indices 2, 3)

static inline float64 hs1_swap_halves_64(float64 x) {
    return v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);
}

static inline float64 hs1_fold_pair_pack(float128 a0, float128 a1, bool64 hi_half) {
    float64 s0 = a0.v1 + a0.v2;
    float64 s1 = a1.v1 + a1.v2;
    s0 += hs1_swap_halves_64(s0);
    s1 += hs1_swap_halves_64(s1);
    return v_f32_mov_vb(s1, 0, s0, hi_half, 0);
}

static inline float64 hs1_finish_packed_relu_sum(float64 p01, float64 p23) {
    float64 r01 = v_f32_max_b(p01, 0.0f, 0, p01, 1, 0);
    float64 r23 = v_f32_max_b(p23, 0.0f, 0, p23, 1, 0);
    float64 s01 = r01 + hs1_swap_halves_64(r01);
    float64 s23 = r23 + hs1_swap_halves_64(r23);
    return s01 + s23;
}

// De-interleave flat [lo0, hi0, lo1, hi1, ..., lo31, hi31] -> [lo0..lo31, hi0..hi31] (10 VPU ops).
// All shuffle masks have strictly uniform bit-5 per 8-lane group.
static inline float64 hs1_deinterleave_64(
    float64 raw, uchar256 m_de_lo, uchar256 m_de_hi, uchar256 m_x8,
    bool64 b_odd4, bool64 b_odd8, bool64 hi_half) {
    float64 d_lo   = v_f32_shuffle_b(raw, m_de_lo, 0, 0);
    float64 d_hi   = v_f32_shuffle_b(raw, m_de_hi, 0, 0);
    float64 de16   = v_f32_mov_vb(d_hi, 0, d_lo, b_odd4, 0);
    float64 p02    = v_f32_mov_dual_group_all_b(de16, 0xffffffff, 0, 2, 0, 2, D_W_ALL_DG, 0);
    float64 p13    = v_f32_mov_dual_group_all_b(de16, 0xffffffff, 1, 3, 1, 3, D_W_ALL_DG, 0);
    float64 p02_sw = v_f32_shuffle_b(p02, m_x8, 0, 0);
    float64 p13_sw = v_f32_shuffle_b(p13, m_x8, 0, 0);
    float64 lo32   = v_f32_mov_vb(p13_sw, 0, p02,    b_odd8, 0);
    float64 hi32   = v_f32_mov_vb(p13,    0, p02_sw, b_odd8, 0);
    return v_f32_mov_vb(hi32, 0, lo32, hi_half, 0);
}

// In-place 5-stage 32x32 dual-half SIMD butterfly transpose on hs1_c_vlm[0..31].
// Converts row r=[lo(r,0..31), hi(r,0..31)] -> row c=[lo(0..31,c), hi(0..31,c)] (Layout B).
static inline void hs1_transpose_32x32(
    uchar256 m_x1, uchar256 m_x2, uchar256 m_x4, uchar256 m_x8,
    bool64 b_odd1, bool64 b_odd2, bool64 b_odd4, bool64 b_odd8, bool64 b_odd16) {
    // Stage 1 (stride 1): 2x2 transpose
    for (int i = 0; i < 32; i += 2) {
        float64 a  = hs1_c_vlm[i];
        float64 b  = hs1_c_vlm[i + 1];
        float64 ax = v_f32_shuffle_b(a, m_x1, 0, 0);
        float64 bx = v_f32_shuffle_b(b, m_x1, 0, 0);
        hs1_c_vlm[i]     = v_f32_mov_vb(bx, 0, a,  b_odd1, 0);
        hs1_c_vlm[i + 1] = v_f32_mov_vb(b,  0, ax, b_odd1, 0);
    }
    // Stage 2 (stride 2): 4x4 transpose
    for (int i = 0; i < 32; i += 4) {
        for (int j = 0; j < 2; ++j) {
            float64 a  = hs1_c_vlm[i + j];
            float64 b  = hs1_c_vlm[i + j + 2];
            float64 ax = v_f32_shuffle_b(a, m_x2, 0, 0);
            float64 bx = v_f32_shuffle_b(b, m_x2, 0, 0);
            hs1_c_vlm[i + j]     = v_f32_mov_vb(bx, 0, a,  b_odd2, 0);
            hs1_c_vlm[i + j + 2] = v_f32_mov_vb(b,  0, ax, b_odd2, 0);
        }
    }
    // Stage 3 (stride 4): 8x8 transpose
    for (int i = 0; i < 32; i += 8) {
        for (int j = 0; j < 4; ++j) {
            float64 a  = hs1_c_vlm[i + j];
            float64 b  = hs1_c_vlm[i + j + 4];
            float64 ax = v_f32_shuffle_b(a, m_x4, 0, 0);
            float64 bx = v_f32_shuffle_b(b, m_x4, 0, 0);
            hs1_c_vlm[i + j]     = v_f32_mov_vb(bx, 0, a,  b_odd4, 0);
            hs1_c_vlm[i + j + 4] = v_f32_mov_vb(b,  0, ax, b_odd4, 0);
        }
    }
    // Stage 4 (stride 8): 16x16 transpose
    for (int i = 0; i < 32; i += 16) {
        for (int j = 0; j < 8; ++j) {
            float64 a  = hs1_c_vlm[i + j];
            float64 b  = hs1_c_vlm[i + j + 8];
            float64 ax = v_f32_shuffle_b(a, m_x8, 0, 0);
            float64 bx = v_f32_shuffle_b(b, m_x8, 0, 0);
            hs1_c_vlm[i + j]     = v_f32_mov_vb(bx, 0, a,  b_odd8, 0);
            hs1_c_vlm[i + j + 8] = v_f32_mov_vb(b,  0, ax, b_odd8, 0);
        }
    }
    // Stage 5 (stride 16): 32x32 transpose
    for (int j = 0; j < 16; ++j) {
        float64 a  = hs1_c_vlm[j];
        float64 b  = hs1_c_vlm[j + 16];
        float64 ax = v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
        float64 bx = v_f32_mov_dual_group_all_b(b, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
        hs1_c_vlm[j]      = v_f32_mov_vb(bx, 0, a,  b_odd16, 0);
        hs1_c_vlm[j + 16] = v_f32_mov_vb(b,  0, ax, b_odd16, 0);
    }
}

static inline void hs1_load_q_to_vlm(tensor q_idx, int b, int l, int vlm_tok_slot, bool64 hi_half) {
    const int base = vlm_tok_slot * 128;
    for (int h = 0; h < 4; ++h) {
        for (int c = 0; c < 32; ++c) {
            unsigned int p01 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     h, l, b, 0}, q_idx));
            unsigned int p23 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, h, l, b, 0}, q_idx));
            uint64 qv = v_u32_mov_b(p01, 0, (uint64){0}, 1, 0);
            qv = v_u32_mov_vb(p23, 0, qv, hi_half, 0);
            hs1_q_vlm[base + h * 32 + c] = (bfloat128)qv;
        }
    }
}

static inline void hs1_load_q_to_slm(tensor q_idx, int b, int l, int slm_tok_slot) {
    for (int h = 0; h < 4; ++h) {
        const int base = (slm_tok_slot * 4 + h) * 64;
        for (int c = 0; c < 32; ++c) {
            unsigned int p01 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     h, l, b, 0}, q_idx));
            unsigned int p23 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, h, l, b, 0}, q_idx));
            hs1_q_slm[base + c * 2]     = p01;
            hs1_q_slm[base + c * 2 + 1] = p23;
        }
    }
}

static inline float64 hs1_score_slm_tok(int slm_tok_slot, bool64 hi_half) {
    const int b0 = (slm_tok_slot * 4 + 0) * 64;
    const int b1 = (slm_tok_slot * 4 + 1) * 64;
    const int b2 = (slm_tok_slot * 4 + 2) * 64;
    const int b3 = (slm_tok_slot * 4 + 3) * 64;
    float128 a0 = (float128){0}, a1 = (float128){0}, a2 = (float128){0}, a3 = (float128){0};
    for (int c = 0; c < 32; ++c) {
        bfloat128 kv = (bfloat128)(uint64)hs1_c_vlm[c];
        uint64 q0 = v_u32_mov_b(hs1_q_slm[b0 + c * 2], 0, (uint64){0}, 1, 0);
        q0 = v_u32_mov_vb(hs1_q_slm[b0 + c * 2 + 1], 0, q0, hi_half, 0);
        uint64 q1 = v_u32_mov_b(hs1_q_slm[b1 + c * 2], 0, (uint64){0}, 1, 0);
        q1 = v_u32_mov_vb(hs1_q_slm[b1 + c * 2 + 1], 0, q1, hi_half, 0);
        uint64 q2 = v_u32_mov_b(hs1_q_slm[b2 + c * 2], 0, (uint64){0}, 1, 0);
        q2 = v_u32_mov_vb(hs1_q_slm[b2 + c * 2 + 1], 0, q2, hi_half, 0);
        uint64 q3 = v_u32_mov_b(hs1_q_slm[b3 + c * 2], 0, (uint64){0}, 1, 0);
        q3 = v_u32_mov_vb(hs1_q_slm[b3 + c * 2 + 1], 0, q3, hi_half, 0);
        if (c == 0) {
            a0 = v_bf16_mul_acc32_b((bfloat128)q0, kv, 0, (float128){0}, 1, 0);
            a1 = v_bf16_mul_acc32_b((bfloat128)q1, kv, 0, (float128){0}, 1, 0);
            a2 = v_bf16_mul_acc32_b((bfloat128)q2, kv, 0, (float128){0}, 1, 0);
            a3 = v_bf16_mul_acc32_b((bfloat128)q3, kv, 0, (float128){0}, 1, 0);
        } else {
            a0 = v_bf16_mac_acc32_b((bfloat128)q0, kv, a0, 0, 1, 0);
            a1 = v_bf16_mac_acc32_b((bfloat128)q1, kv, a1, 0, 1, 0);
            a2 = v_bf16_mac_acc32_b((bfloat128)q2, kv, a2, 0, 1, 0);
            a3 = v_bf16_mac_acc32_b((bfloat128)q3, kv, a3, 0, 1, 0);
        }
    }
    return hs1_finish_packed_relu_sum(hs1_fold_pair_pack(a0, a1, hi_half),
                                      hs1_fold_pair_pack(a2, a3, hi_half));
}

static inline float64 hs1_score_direct_tok(tensor q_idx, int b, int l, bool64 hi_half) {
    float128 a0 = (float128){0}, a1 = (float128){0}, a2 = (float128){0}, a3 = (float128){0};
    for (int c = 0; c < 32; ++c) {
        bfloat128 kv = (bfloat128)(uint64)hs1_c_vlm[c];
        unsigned int p00 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     0, l, b, 0}, q_idx));
        unsigned int p01 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, 0, l, b, 0}, q_idx));
        unsigned int p10 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     1, l, b, 0}, q_idx));
        unsigned int p11 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, 1, l, b, 0}, q_idx));
        unsigned int p20 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     2, l, b, 0}, q_idx));
        unsigned int p21 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, 2, l, b, 0}, q_idx));
        unsigned int p30 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     3, l, b, 0}, q_idx));
        unsigned int p31 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, 3, l, b, 0}, q_idx));
        uint64 q0 = v_u32_mov_b(p00, 0, (uint64){0}, 1, 0);
        q0 = v_u32_mov_vb(p01, 0, q0, hi_half, 0);
        uint64 q1 = v_u32_mov_b(p10, 0, (uint64){0}, 1, 0);
        q1 = v_u32_mov_vb(p11, 0, q1, hi_half, 0);
        uint64 q2 = v_u32_mov_b(p20, 0, (uint64){0}, 1, 0);
        q2 = v_u32_mov_vb(p21, 0, q2, hi_half, 0);
        uint64 q3 = v_u32_mov_b(p30, 0, (uint64){0}, 1, 0);
        q3 = v_u32_mov_vb(p31, 0, q3, hi_half, 0);
        if (c == 0) {
            a0 = v_bf16_mul_acc32_b((bfloat128)q0, kv, 0, (float128){0}, 1, 0);
            a1 = v_bf16_mul_acc32_b((bfloat128)q1, kv, 0, (float128){0}, 1, 0);
            a2 = v_bf16_mul_acc32_b((bfloat128)q2, kv, 0, (float128){0}, 1, 0);
            a3 = v_bf16_mul_acc32_b((bfloat128)q3, kv, 0, (float128){0}, 1, 0);
        } else {
            a0 = v_bf16_mac_acc32_b((bfloat128)q0, kv, a0, 0, 1, 0);
            a1 = v_bf16_mac_acc32_b((bfloat128)q1, kv, a1, 0, 1, 0);
            a2 = v_bf16_mac_acc32_b((bfloat128)q2, kv, a2, 0, 1, 0);
            a3 = v_bf16_mac_acc32_b((bfloat128)q3, kv, a3, 0, 1, 0);
        }
    }
    return hs1_finish_packed_relu_sum(hs1_fold_pair_pack(a0, a1, hi_half),
                                      hs1_fold_pair_pack(a2, a3, hi_half));
}

void main(tensor q_idx, tensor comp_summary_u32, tensor bt, tensor vis_groups,
          tensor coarse_scores,
          int bsz, int seq_len, int max_blks, int num_blks_p1,
          int num_chunks, int n_subs) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const uint64 lane_u = read_lane_id_4b_b();
    const int64 lane_i = (int64)lane_u;
    const uint64 l8 = lane_u & 7u;
    const uint64 grp_bit = (lane_u & 8u) << 2;

    const uchar256 m_x1 = (uchar256)((((l8 ^ 1u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x2 = (uchar256)((((l8 ^ 2u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x4 = (uchar256)((((l8 ^ 4u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x8 = (uchar256)(((l8 | (grp_bit ^ 0x20u) | 0x80u)) * 0x01010101u);
    const uint64 idx_de = ((lane_u & 3u) << 1) | ((lane_u & 8u) >> 3);
    const uchar256 m_de_lo = (uchar256)((idx_de | 0x80u) * 0x01010101u);
    const uchar256 m_de_hi = (uchar256)((idx_de | 0xA0u) * 0x01010101u);

    const bool64 b_odd1  = v_u32_cmp_neq_b(lane_u & 1u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd2  = v_u32_cmp_neq_b(lane_u & 2u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd4  = v_u32_cmp_neq_b(lane_u & 4u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd8  = v_u32_cmp_neq_b(lane_u & 8u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd16 = v_u32_cmp_neq_b(lane_u & 16u, 0u, 0, (bool64){0}, 1, 0);
    const bool64 hi_half = v_i32_cmp_geq_b(lane_i, 32, 0, (bool64){0}, 1, 0);
    const int64 lane_g8  = lane_i >> 3;
    const int64 lane_dg  = lane_i >> 4;

    if (num_chunks < 1) num_chunks = 1;
    const int max_grps = max_blks * 32;
    const int eff_nsubs = (n_subs == 1) ? 1 : ((n_subs == 2) ? 2 : 4);
    const int blk_batch = (eff_nsubs == 1) ? 32 : ((eff_nsubs == 2) ? 16 : 8);
    const int n_batches = (eff_nsubs == 1) ? 2  : ((eff_nsubs == 2) ? 4  : 8);
    const float64 z_f   = (float64)0.0f;
    const float64 neg1_f = (float64)(-1.0f);

    for (int b = begin[1]; b < end[1] && b < bsz; ++b) {
        int vis_max = 0;
        int act_cnt = 0;
        int act_l[4] = {0, 0, 0, 0};
        for (int l = 0; l < seq_len; ++l) {
            int vl = s_i32_ld_g((__global__ int*)gen_addr((int5){l, b, 0, 0, 0}, vis_groups));
            if (vl > max_grps) vl = max_grps;
            if (vl > vis_max) vis_max = vl;
            if (vl > 512) {
                if (act_cnt < 4) act_l[act_cnt] = l;
                ++act_cnt;
            }
        }
        if (vis_max <= 512 || act_cnt == 0) continue;

        int active_blks = (vis_max + 31) >> 5;
        if (active_blks > max_blks) active_blks = max_blks;
        if (active_blks <= 0) continue;

        int raw_bpc = (active_blks + num_chunks - 1) / num_chunks;
        if (raw_bpc < 1) raw_bpc = 1;
        int bpc = (raw_bpc + 63) & ~63;

        int q_loaded = 0;
        for (int cid = begin[0]; cid < end[0] && cid < num_chunks; ++cid) {
            const int b_start = cid * bpc;
            if (b_start >= active_blks) continue;
            int b_end = b_start + bpc;
            if (b_end > active_blks) b_end = active_blks;

            if (!q_loaded) {
                hs1_load_q_to_vlm(q_idx, b, act_l[0], 0, hi_half);
                if (act_cnt >= 2) hs1_load_q_to_vlm(q_idx, b, act_l[1], 1, hi_half);
                if (act_cnt >= 3) hs1_load_q_to_slm(q_idx, b, act_l[2], 0);
                if (act_cnt >= 4) hs1_load_q_to_slm(q_idx, b, act_l[3], 1);
                q_loaded = 1;
            }

            for (int blk64 = b_start; blk64 < b_end; blk64 += 64) {
                float64 out64 = neg1_f;

                for (int batch_i = 0; batch_i < n_batches; ++batch_i) {
                    const int blk_b0 = blk64 + batch_i * blk_batch;
                    if (blk_b0 >= active_blks) break;

                    // Load 32 flat summary rows -> de-interleave into hs1_c_vlm[0..31]
                    int row = 0;
                    for (int bi = 0; bi < blk_batch; ++bi) {
                        const int blk = blk_b0 + bi;
                        if (blk < active_blks) {
                            int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){blk, b, 0, 0, 0}, bt));
                            if (phys < 0 || phys >= num_blks_p1) phys = 0;
                            for (int s = 0; s < eff_nsubs; ++s) {
                                float64 raw = (float64)v_u32_ld_tnsr_b(
                                    (int5){0, s, phys, 0, 0}, comp_summary_u32);
                                hs1_c_vlm[row++] = hs1_deinterleave_64(
                                    raw, m_de_lo, m_de_hi, m_x8, b_odd4, b_odd8, hi_half);
                            }
                        } else {
                            for (int s = 0; s < eff_nsubs; ++s) {
                                hs1_c_vlm[row++] = z_f;
                            }
                        }
                    }

                    // 5-stage 32x32 SIMD butterfly transpose -> Layout-B in hs1_c_vlm[0..31]
                    hs1_transpose_32x32(m_x1, m_x2, m_x4, m_x8,
                                        b_odd1, b_odd2, b_odd4, b_odd8, b_odd16);

                    // Score all active query tokens against the 32 transposed summary rows
                    float64 tot_max;
                    if (act_cnt == 1) {
                        bfloat128 kv0 = (bfloat128)(uint64)hs1_c_vlm[0];
                        float128 a0 = v_bf16_mul_acc32_b(hs1_q_vlm[0],  kv0, 0, (float128){0}, 1, 0);
                        float128 a1 = v_bf16_mul_acc32_b(hs1_q_vlm[32], kv0, 0, (float128){0}, 1, 0);
                        float128 a2 = v_bf16_mul_acc32_b(hs1_q_vlm[64], kv0, 0, (float128){0}, 1, 0);
                        float128 a3 = v_bf16_mul_acc32_b(hs1_q_vlm[96], kv0, 0, (float128){0}, 1, 0);
                        for (int c = 1; c < 32; ++c) {
                            bfloat128 kv = (bfloat128)(uint64)hs1_c_vlm[c];
                            a0 = v_bf16_mac_acc32_b(hs1_q_vlm[c],      kv, a0, 0, 1, 0);
                            a1 = v_bf16_mac_acc32_b(hs1_q_vlm[32 + c], kv, a1, 0, 1, 0);
                            a2 = v_bf16_mac_acc32_b(hs1_q_vlm[64 + c], kv, a2, 0, 1, 0);
                            a3 = v_bf16_mac_acc32_b(hs1_q_vlm[96 + c], kv, a3, 0, 1, 0);
                        }
                        tot_max = hs1_finish_packed_relu_sum(
                            hs1_fold_pair_pack(a0, a1, hi_half),
                            hs1_fold_pair_pack(a2, a3, hi_half));
                    } else {
                        bfloat128 kv0 = (bfloat128)(uint64)hs1_c_vlm[0];
                        float128 a00 = v_bf16_mul_acc32_b(hs1_q_vlm[0],   kv0, 0, (float128){0}, 1, 0);
                        float128 a01 = v_bf16_mul_acc32_b(hs1_q_vlm[32],  kv0, 0, (float128){0}, 1, 0);
                        float128 a02 = v_bf16_mul_acc32_b(hs1_q_vlm[64],  kv0, 0, (float128){0}, 1, 0);
                        float128 a03 = v_bf16_mul_acc32_b(hs1_q_vlm[96],  kv0, 0, (float128){0}, 1, 0);
                        float128 a10 = v_bf16_mul_acc32_b(hs1_q_vlm[128], kv0, 0, (float128){0}, 1, 0);
                        float128 a11 = v_bf16_mul_acc32_b(hs1_q_vlm[160], kv0, 0, (float128){0}, 1, 0);
                        float128 a12 = v_bf16_mul_acc32_b(hs1_q_vlm[192], kv0, 0, (float128){0}, 1, 0);
                        float128 a13 = v_bf16_mul_acc32_b(hs1_q_vlm[224], kv0, 0, (float128){0}, 1, 0);
                        for (int c = 1; c < 32; ++c) {
                            bfloat128 kv = (bfloat128)(uint64)hs1_c_vlm[c];
                            a00 = v_bf16_mac_acc32_b(hs1_q_vlm[c],       kv, a00, 0, 1, 0);
                            a01 = v_bf16_mac_acc32_b(hs1_q_vlm[32 + c],  kv, a01, 0, 1, 0);
                            a02 = v_bf16_mac_acc32_b(hs1_q_vlm[64 + c],  kv, a02, 0, 1, 0);
                            a03 = v_bf16_mac_acc32_b(hs1_q_vlm[96 + c],  kv, a03, 0, 1, 0);
                            a10 = v_bf16_mac_acc32_b(hs1_q_vlm[128 + c], kv, a10, 0, 1, 0);
                            a11 = v_bf16_mac_acc32_b(hs1_q_vlm[160 + c], kv, a11, 0, 1, 0);
                            a12 = v_bf16_mac_acc32_b(hs1_q_vlm[192 + c], kv, a12, 0, 1, 0);
                            a13 = v_bf16_mac_acc32_b(hs1_q_vlm[224 + c], kv, a13, 0, 1, 0);
                        }
                        float64 tot0 = hs1_finish_packed_relu_sum(
                            hs1_fold_pair_pack(a00, a01, hi_half),
                            hs1_fold_pair_pack(a02, a03, hi_half));
                        float64 tot1 = hs1_finish_packed_relu_sum(
                            hs1_fold_pair_pack(a10, a11, hi_half),
                            hs1_fold_pair_pack(a12, a13, hi_half));
                        tot_max = v_f32_max_b(tot0, tot1, 0, tot0, 1, 0);
                        if (act_cnt >= 3) {
                            float64 tot2 = hs1_score_slm_tok(0, hi_half);
                            tot_max = v_f32_max_b(tot_max, tot2, 0, tot_max, 1, 0);
                        }
                        if (act_cnt >= 4) {
                            float64 tot3 = hs1_score_slm_tok(1, hi_half);
                            tot_max = v_f32_max_b(tot_max, tot3, 0, tot_max, 1, 0);
                        }
                        if (act_cnt > 4) {
                            for (int l = act_l[3] + 1; l < seq_len; ++l) {
                                int vl = s_i32_ld_g((__global__ int*)gen_addr((int5){l, b, 0, 0, 0}, vis_groups));
                                if (vl > max_grps) vl = max_grps;
                                if (vl > 512) {
                                    float64 tot_l = hs1_score_direct_tok(q_idx, b, l, hi_half);
                                    tot_max = v_f32_max_b(tot_max, tot_l, 0, tot_max, 1, 0);
                                }
                            }
                        }
                    }

                    // Reduce 32 sub-block scores -> blk_batch block maxes and pack into out64
                    if (eff_nsubs == 1) {
                        if (batch_i == 0) {
                            out64 = tot_max;
                        } else {
                            out64 = v_f32_mov_vb(tot_max, 0, out64, hi_half, 0);
                        }
                    } else {
                        float64 m1 = v_f32_max_b(tot_max, v_f32_shuffle_b(tot_max, m_x1, 0, 0), 0, tot_max, 1, 0);
                        float64 m_red = (eff_nsubs == 4)
                            ? v_f32_max_b(m1, v_f32_shuffle_b(m1, m_x2, 0, 0), 0, m1, 1, 0)
                            : m1;
                        float64 de16 = v_f32_mov_vb(v_f32_shuffle_b(m_red, m_de_hi, 0, 0), 0,
                                                    v_f32_shuffle_b(m_red, m_de_lo, 0, 0), b_odd4, 0);
                        float64 d0 = v_f32_mov_dual_group_all_b(de16, 0xffffffff, 0, 0, 0, 0, D_W_ALL_DG, 0);
                        float64 d1 = v_f32_mov_dual_group_all_b(de16, 0xffffffff, 1, 1, 1, 1, D_W_ALL_DG, 0);
                        float64 d1_sw = v_f32_shuffle_b(d1, m_x8, 0, 0);
                        float64 blk16 = v_f32_mov_vb(d1_sw, 0, d0, b_odd8, 0);
                        if (eff_nsubs == 2) {
                            bool64 m_dg = v_i32_cmp_eq_b(lane_dg, batch_i, 0, (bool64){0}, 1, 0);
                            out64 = v_f32_mov_vb(blk16, 0, out64, m_dg, 0);
                        } else {
                            float64 blk8 = v_f32_mov_vb(v_f32_shuffle_b(blk16, m_de_hi, 0, 0), 0,
                                                        v_f32_shuffle_b(blk16, m_de_lo, 0, 0), b_odd4, 0);
                            bool64 m_g8 = v_i32_cmp_eq_b(lane_g8, batch_i, 0, (bool64){0}, 1, 0);
                            out64 = v_f32_mov_vb(blk8, 0, out64, m_g8, 0);
                        }
                    }
                }

                // Mask out-of-range lanes >= active_blks to -1.0f and emit aligned 256B vector store
                bool64 oob = v_i32_cmp_geq_b(lane_i + blk64, active_blks, 0, (bool64){0}, 1, 0);
                out64 = v_f32_mov_vb(neg1_f, 0, out64, oob, 0);
                v_f32_st_tnsr((int5){blk64, b, 0, 0, 0}, coarse_scores, out64);
            }
        }
    }
}
