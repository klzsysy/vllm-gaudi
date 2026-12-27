// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Hierarchical QSA Decode Indexer Stage 1 (Coarse Block Scoring):
//   - Single-pass over comp_summary_u32 [64, n_subs, num_blks_p1] UINT32 with pipelined
//     32-row HBM summary bursts, 4-row interleaved de-interleave, and 2-pair interleaved
//     5-stage 32x32 SIMD butterfly transpose into exact Layout-B in VLM.
//   - ZERO SLM spill for V = 1..4:
//       * Token 0:     pre-broadcast in hs1_q_vlm[128] (32 KiB VLM) -> 1 MAC/head/chunk.
//       * Tokens 1..3: 16-chunk-per-vector packed in hs1_q_pack[24] (6 KiB VLM) + precomputed
//                      shuffle masks hs1_bcast_m[16] (4 KiB VLM) -> Q0..Q3 stay in 4 VRF regs
//                      for 16 chunks, 1-cycle uniform-bit5 v_f32_shuffle_b broadcast + MAC!
//   - Chunks are rounded to exact multiples of 64 blocks (256B-aligned float64 stores) so
//     adjacent cores never overlap and zero partial stores are issued.
//   - VLM: 32 + 8 + 6 + 4 = 50 KiB <= 80 KiB (30 KiB headroom). Strictly 0 LUT.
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

__local__ bfloat128 hs1_q_vlm[128];   // 32 KiB VLM: token 0 * 4 heads * 32 chunks
__local__ float64   hs1_c_vlm[32];    //  8 KiB VLM: 32-row Layout-B transposed summary block
__local__ float64   hs1_q_pack[24];   //  6 KiB VLM: tokens 1..3 * 4 heads * 2 (16-chunk packed)
__local__ uchar256  hs1_bcast_m[16];  //  4 KiB VLM: 16 uniform-bit5 broadcast shuffle masks
__local__ int       hs1_phys_slm[32]; // 128 B SLM: prefetched physical block IDs for 1 batch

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

static inline void hs1_deinterleave_64_x4(
    int r, uchar256 m_de_lo, uchar256 m_de_hi, uchar256 m_x8,
    bool64 b_odd4, bool64 b_odd8, bool64 hi_half) {
    float64 raw0 = hs1_c_vlm[r + 0];
    float64 raw1 = hs1_c_vlm[r + 1];
    float64 raw2 = hs1_c_vlm[r + 2];
    float64 raw3 = hs1_c_vlm[r + 3];

    float64 d0_lo = v_f32_shuffle_b(raw0, m_de_lo, 0, 0);
    float64 d0_hi = v_f32_shuffle_b(raw0, m_de_hi, 0, 0);
    float64 d1_lo = v_f32_shuffle_b(raw1, m_de_lo, 0, 0);
    float64 d1_hi = v_f32_shuffle_b(raw1, m_de_hi, 0, 0);
    float64 d2_lo = v_f32_shuffle_b(raw2, m_de_lo, 0, 0);
    float64 d2_hi = v_f32_shuffle_b(raw2, m_de_hi, 0, 0);
    float64 d3_lo = v_f32_shuffle_b(raw3, m_de_lo, 0, 0);
    float64 d3_hi = v_f32_shuffle_b(raw3, m_de_hi, 0, 0);

    float64 de0 = v_f32_mov_vb(d0_hi, 0, d0_lo, b_odd4, 0);
    float64 de1 = v_f32_mov_vb(d1_hi, 0, d1_lo, b_odd4, 0);
    float64 de2 = v_f32_mov_vb(d2_hi, 0, d2_lo, b_odd4, 0);
    float64 de3 = v_f32_mov_vb(d3_hi, 0, d3_lo, b_odd4, 0);

    float64 p02_0 = v_f32_mov_dual_group_all_b(de0, 0xffffffff, 0, 2, 0, 2, D_W_ALL_DG, 0);
    float64 p13_0 = v_f32_mov_dual_group_all_b(de0, 0xffffffff, 1, 3, 1, 3, D_W_ALL_DG, 0);
    float64 p02_1 = v_f32_mov_dual_group_all_b(de1, 0xffffffff, 0, 2, 0, 2, D_W_ALL_DG, 0);
    float64 p13_1 = v_f32_mov_dual_group_all_b(de1, 0xffffffff, 1, 3, 1, 3, D_W_ALL_DG, 0);
    float64 p02_2 = v_f32_mov_dual_group_all_b(de2, 0xffffffff, 0, 2, 0, 2, D_W_ALL_DG, 0);
    float64 p13_2 = v_f32_mov_dual_group_all_b(de2, 0xffffffff, 1, 3, 1, 3, D_W_ALL_DG, 0);
    float64 p02_3 = v_f32_mov_dual_group_all_b(de3, 0xffffffff, 0, 2, 0, 2, D_W_ALL_DG, 0);
    float64 p13_3 = v_f32_mov_dual_group_all_b(de3, 0xffffffff, 1, 3, 1, 3, D_W_ALL_DG, 0);

    float64 p02s_0 = v_f32_shuffle_b(p02_0, m_x8, 0, 0);
    float64 p13s_0 = v_f32_shuffle_b(p13_0, m_x8, 0, 0);
    float64 p02s_1 = v_f32_shuffle_b(p02_1, m_x8, 0, 0);
    float64 p13s_1 = v_f32_shuffle_b(p13_1, m_x8, 0, 0);
    float64 p02s_2 = v_f32_shuffle_b(p02_2, m_x8, 0, 0);
    float64 p13s_2 = v_f32_shuffle_b(p13_2, m_x8, 0, 0);
    float64 p02s_3 = v_f32_shuffle_b(p02_3, m_x8, 0, 0);
    float64 p13s_3 = v_f32_shuffle_b(p13_3, m_x8, 0, 0);

    float64 lo0 = v_f32_mov_vb(p13s_0, 0, p02_0,  b_odd8, 0);
    float64 hi0 = v_f32_mov_vb(p13_0,  0, p02s_0, b_odd8, 0);
    float64 lo1 = v_f32_mov_vb(p13s_1, 0, p02_1,  b_odd8, 0);
    float64 hi1 = v_f32_mov_vb(p13_1,  0, p02s_1, b_odd8, 0);
    float64 lo2 = v_f32_mov_vb(p13s_2, 0, p02_2,  b_odd8, 0);
    float64 hi2 = v_f32_mov_vb(p13_2,  0, p02s_2, b_odd8, 0);
    float64 lo3 = v_f32_mov_vb(p13s_3, 0, p02_3,  b_odd8, 0);
    float64 hi3 = v_f32_mov_vb(p13_3,  0, p02s_3, b_odd8, 0);

    hs1_c_vlm[r + 0] = v_f32_mov_vb(hi0, 0, lo0, hi_half, 0);
    hs1_c_vlm[r + 1] = v_f32_mov_vb(hi1, 0, lo1, hi_half, 0);
    hs1_c_vlm[r + 2] = v_f32_mov_vb(hi2, 0, lo2, hi_half, 0);
    hs1_c_vlm[r + 3] = v_f32_mov_vb(hi3, 0, lo3, hi_half, 0);
}

static inline void hs1_transpose_32x32(
    uchar256 m_x1, uchar256 m_x2, uchar256 m_x4, uchar256 m_x8,
    bool64 b_odd1, bool64 b_odd2, bool64 b_odd4, bool64 b_odd8, bool64 b_odd16) {
    for (int i = 0; i < 32; i += 4) {
        float64 a0 = hs1_c_vlm[i + 0], b0 = hs1_c_vlm[i + 1];
        float64 a1 = hs1_c_vlm[i + 2], b1 = hs1_c_vlm[i + 3];
        float64 ax0 = v_f32_shuffle_b(a0, m_x1, 0, 0), bx0 = v_f32_shuffle_b(b0, m_x1, 0, 0);
        float64 ax1 = v_f32_shuffle_b(a1, m_x1, 0, 0), bx1 = v_f32_shuffle_b(b1, m_x1, 0, 0);
        hs1_c_vlm[i + 0] = v_f32_mov_vb(bx0, 0, a0,  b_odd1, 0);
        hs1_c_vlm[i + 1] = v_f32_mov_vb(b0,  0, ax0, b_odd1, 0);
        hs1_c_vlm[i + 2] = v_f32_mov_vb(bx1, 0, a1,  b_odd1, 0);
        hs1_c_vlm[i + 3] = v_f32_mov_vb(b1,  0, ax1, b_odd1, 0);
    }
    for (int i = 0; i < 32; i += 4) {
        float64 a0 = hs1_c_vlm[i + 0], b0 = hs1_c_vlm[i + 2];
        float64 a1 = hs1_c_vlm[i + 1], b1 = hs1_c_vlm[i + 3];
        float64 ax0 = v_f32_shuffle_b(a0, m_x2, 0, 0), bx0 = v_f32_shuffle_b(b0, m_x2, 0, 0);
        float64 ax1 = v_f32_shuffle_b(a1, m_x2, 0, 0), bx1 = v_f32_shuffle_b(b1, m_x2, 0, 0);
        hs1_c_vlm[i + 0] = v_f32_mov_vb(bx0, 0, a0,  b_odd2, 0);
        hs1_c_vlm[i + 2] = v_f32_mov_vb(b0,  0, ax0, b_odd2, 0);
        hs1_c_vlm[i + 1] = v_f32_mov_vb(bx1, 0, a1,  b_odd2, 0);
        hs1_c_vlm[i + 3] = v_f32_mov_vb(b1,  0, ax1, b_odd2, 0);
    }
    for (int i = 0; i < 32; i += 8) {
        for (int j = 0; j < 4; j += 2) {
            float64 a0 = hs1_c_vlm[i + j], b0 = hs1_c_vlm[i + j + 4];
            float64 a1 = hs1_c_vlm[i + j + 1], b1 = hs1_c_vlm[i + j + 5];
            float64 ax0 = v_f32_shuffle_b(a0, m_x4, 0, 0), bx0 = v_f32_shuffle_b(b0, m_x4, 0, 0);
            float64 ax1 = v_f32_shuffle_b(a1, m_x4, 0, 0), bx1 = v_f32_shuffle_b(b1, m_x4, 0, 0);
            hs1_c_vlm[i + j]     = v_f32_mov_vb(bx0, 0, a0,  b_odd4, 0);
            hs1_c_vlm[i + j + 4] = v_f32_mov_vb(b0,  0, ax0, b_odd4, 0);
            hs1_c_vlm[i + j + 1] = v_f32_mov_vb(bx1, 0, a1,  b_odd4, 0);
            hs1_c_vlm[i + j + 5] = v_f32_mov_vb(b1,  0, ax1, b_odd4, 0);
        }
    }
    for (int i = 0; i < 32; i += 16) {
        for (int j = 0; j < 8; j += 2) {
            float64 a0 = hs1_c_vlm[i + j], b0 = hs1_c_vlm[i + j + 8];
            float64 a1 = hs1_c_vlm[i + j + 1], b1 = hs1_c_vlm[i + j + 9];
            float64 ax0 = v_f32_shuffle_b(a0, m_x8, 0, 0), bx0 = v_f32_shuffle_b(b0, m_x8, 0, 0);
            float64 ax1 = v_f32_shuffle_b(a1, m_x8, 0, 0), bx1 = v_f32_shuffle_b(b1, m_x8, 0, 0);
            hs1_c_vlm[i + j]     = v_f32_mov_vb(bx0, 0, a0,  b_odd8, 0);
            hs1_c_vlm[i + j + 8] = v_f32_mov_vb(b0,  0, ax0, b_odd8, 0);
            hs1_c_vlm[i + j + 1] = v_f32_mov_vb(bx1, 0, a1,  b_odd8, 0);
            hs1_c_vlm[i + j + 9] = v_f32_mov_vb(b1,  0, ax1, b_odd8, 0);
        }
    }
    for (int j = 0; j < 16; j += 2) {
        float64 a0 = hs1_c_vlm[j], b0 = hs1_c_vlm[j + 16];
        float64 a1 = hs1_c_vlm[j + 1], b1 = hs1_c_vlm[j + 17];
        float64 ax0 = v_f32_mov_dual_group_all_b(a0, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
        float64 bx0 = v_f32_mov_dual_group_all_b(b0, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
        float64 ax1 = v_f32_mov_dual_group_all_b(a1, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
        float64 bx1 = v_f32_mov_dual_group_all_b(b1, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
        hs1_c_vlm[j]      = v_f32_mov_vb(bx0, 0, a0,  b_odd16, 0);
        hs1_c_vlm[j + 16] = v_f32_mov_vb(b0,  0, ax0, b_odd16, 0);
        hs1_c_vlm[j + 1]  = v_f32_mov_vb(bx1, 0, a1,  b_odd16, 0);
        hs1_c_vlm[j + 17] = v_f32_mov_vb(b1,  0, ax1, b_odd16, 0);
    }
}

static inline void hs1_load_q0_vlm(tensor q_idx, int b, int l, bool64 hi_half) {
    for (int h = 0; h < 4; ++h) {
        for (int c = 0; c < 32; ++c) {
            unsigned int p01 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     h, l, b, 0}, q_idx));
            unsigned int p23 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, h, l, b, 0}, q_idx));
            uint64 qv = v_u32_mov_b(p01, 0, (uint64){0}, 1, 0);
            qv = v_u32_mov_vb(p23, 0, qv, hi_half, 0);
            hs1_q_vlm[h * 32 + c] = (bfloat128)qv;
        }
    }
}

static inline void hs1_load_q_packed_vlm(
    tensor q_idx, int b, int l, int pack_slot, int64 lane_m15, bool64 hi_half) {
    const int base = pack_slot * 8;
    for (int h = 0; h < 4; ++h) {
        for (int g = 0; g < 2; ++g) {
            uint64 lo_v = (uint64)0;
            uint64 hi_v = (uint64)0;
            for (int k = 0; k < 16; ++k) {
                const int c = g * 16 + k;
                unsigned int p01 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     h, l, b, 0}, q_idx));
                unsigned int p23 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, h, l, b, 0}, q_idx));
                bool64 mk = v_i32_cmp_eq_b(lane_m15, k, 0, (bool64){0}, 1, 0);
                lo_v = v_u32_mov_vb(p01, 0, lo_v, mk, 0);
                hi_v = v_u32_mov_vb(p23, 0, hi_v, mk, 0);
            }
            hs1_q_pack[base + h * 2 + g] = (float64)v_u32_mov_vb(hi_v, 0, lo_v, hi_half, 0);
        }
    }
}

static inline float64 hs1_score_packed_vlm_tok(int pack_slot, bool64 hi_half) {
    const int base = pack_slot * 8;
    float128 a0 = (float128){0}, a1 = (float128){0}, a2 = (float128){0}, a3 = (float128){0};
    {
        const float64 Q0 = hs1_q_pack[base + 0];
        const float64 Q1 = hs1_q_pack[base + 2];
        const float64 Q2 = hs1_q_pack[base + 4];
        const float64 Q3 = hs1_q_pack[base + 6];
        {
            const uchar256 mk = hs1_bcast_m[0];
            bfloat128 kv = (bfloat128)(uint64)hs1_c_vlm[0];
            bfloat128 q0 = (bfloat128)v_f32_shuffle_b(Q0, mk, 0, 0);
            bfloat128 q1 = (bfloat128)v_f32_shuffle_b(Q1, mk, 0, 0);
            bfloat128 q2 = (bfloat128)v_f32_shuffle_b(Q2, mk, 0, 0);
            bfloat128 q3 = (bfloat128)v_f32_shuffle_b(Q3, mk, 0, 0);
            a0 = v_bf16_mul_acc32_b(q0, kv, 0, (float128){0}, 1, 0);
            a1 = v_bf16_mul_acc32_b(q1, kv, 0, (float128){0}, 1, 0);
            a2 = v_bf16_mul_acc32_b(q2, kv, 0, (float128){0}, 1, 0);
            a3 = v_bf16_mul_acc32_b(q3, kv, 0, (float128){0}, 1, 0);
        }
        for (int k = 1; k < 16; ++k) {
            const uchar256 mk = hs1_bcast_m[k];
            bfloat128 kv = (bfloat128)(uint64)hs1_c_vlm[k];
            bfloat128 q0 = (bfloat128)v_f32_shuffle_b(Q0, mk, 0, 0);
            bfloat128 q1 = (bfloat128)v_f32_shuffle_b(Q1, mk, 0, 0);
            bfloat128 q2 = (bfloat128)v_f32_shuffle_b(Q2, mk, 0, 0);
            bfloat128 q3 = (bfloat128)v_f32_shuffle_b(Q3, mk, 0, 0);
            a0 = v_bf16_mac_acc32_b(q0, kv, a0, 0, 1, 0);
            a1 = v_bf16_mac_acc32_b(q1, kv, a1, 0, 1, 0);
            a2 = v_bf16_mac_acc32_b(q2, kv, a2, 0, 1, 0);
            a3 = v_bf16_mac_acc32_b(q3, kv, a3, 0, 1, 0);
        }
    }
    {
        const float64 Q0 = hs1_q_pack[base + 1];
        const float64 Q1 = hs1_q_pack[base + 3];
        const float64 Q2 = hs1_q_pack[base + 5];
        const float64 Q3 = hs1_q_pack[base + 7];
        for (int k = 0; k < 16; ++k) {
            const uchar256 mk = hs1_bcast_m[k];
            bfloat128 kv = (bfloat128)(uint64)hs1_c_vlm[16 + k];
            bfloat128 q0 = (bfloat128)v_f32_shuffle_b(Q0, mk, 0, 0);
            bfloat128 q1 = (bfloat128)v_f32_shuffle_b(Q1, mk, 0, 0);
            bfloat128 q2 = (bfloat128)v_f32_shuffle_b(Q2, mk, 0, 0);
            bfloat128 q3 = (bfloat128)v_f32_shuffle_b(Q3, mk, 0, 0);
            a0 = v_bf16_mac_acc32_b(q0, kv, a0, 0, 1, 0);
            a1 = v_bf16_mac_acc32_b(q1, kv, a1, 0, 1, 0);
            a2 = v_bf16_mac_acc32_b(q2, kv, a2, 0, 1, 0);
            a3 = v_bf16_mac_acc32_b(q3, kv, a3, 0, 1, 0);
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
        uint64 q0 = v_u32_mov_vb(p01, 0, v_u32_mov_b(p00, 0, (uint64){0}, 1, 0), hi_half, 0);
        uint64 q1 = v_u32_mov_vb(p11, 0, v_u32_mov_b(p10, 0, (uint64){0}, 1, 0), hi_half, 0);
        uint64 q2 = v_u32_mov_vb(p21, 0, v_u32_mov_b(p20, 0, (uint64){0}, 1, 0), hi_half, 0);
        uint64 q3 = v_u32_mov_vb(p31, 0, v_u32_mov_b(p30, 0, (uint64){0}, 1, 0), hi_half, 0);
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
    const int64 lane_m15 = lane_i & 15;
    const uint64 l8 = lane_u & 7u;
    const uint64 grp_bit = (lane_u & 8u) << 2;

    const uchar256 m_x1 = (uchar256)((((l8 ^ 1u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x2 = (uchar256)((((l8 ^ 2u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x4 = (uchar256)((((l8 ^ 4u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x8 = (uchar256)(((l8 | (grp_bit ^ 0x20u) | 0x80u)) * 0x01010101u);
    const uint64 idx_de = ((lane_u & 3u) << 1) | ((lane_u & 8u) >> 3);
    const uchar256 m_de_lo = (uchar256)((idx_de | 0x80u) * 0x01010101u);
    const uchar256 m_de_hi = (uchar256)((idx_de | 0xA0u) * 0x01010101u);

    for (int k = 0; k < 16; ++k) {
        const unsigned int mb = (((unsigned int)k & 7u) | (((unsigned int)k & 8u) << 2) | 0x80u);
        hs1_bcast_m[k] = (uchar256)(uint64)(mb * 0x01010101u);
    }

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
    const float64 z_f    = (float64)0.0f;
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
                hs1_load_q0_vlm(q_idx, b, act_l[0], hi_half);
                if (act_cnt >= 2) hs1_load_q_packed_vlm(q_idx, b, act_l[1], 0, lane_m15, hi_half);
                if (act_cnt >= 3) hs1_load_q_packed_vlm(q_idx, b, act_l[2], 1, lane_m15, hi_half);
                if (act_cnt >= 4) hs1_load_q_packed_vlm(q_idx, b, act_l[3], 2, lane_m15, hi_half);
                q_loaded = 1;
            }

            #pragma loop_unroll(1)
            for (int blk64 = b_start; blk64 < b_end; blk64 += 64) {
                float64 out64 = neg1_f;

                #pragma loop_unroll(1)
                for (int batch_i = 0; batch_i < n_batches; ++batch_i) {
                    const int blk_b0 = blk64 + batch_i * blk_batch;
                    if (blk_b0 >= active_blks) break;

                    if (blk_b0 + blk_batch <= active_blks) {
                        #pragma loop_unroll(4)
                        for (int bi = 0; bi < blk_batch; ++bi) {
                            int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_b0 + bi, b, 0, 0, 0}, bt));
                            hs1_phys_slm[bi] = (phys < 0 || phys >= num_blks_p1) ? 0 : phys;
                        }
                        if (eff_nsubs == 2) {
                            #pragma loop_unroll(4)
                            for (int bi = 0; bi < 16; ++bi) {
                                const int phys = hs1_phys_slm[bi];
                                hs1_c_vlm[bi * 2 + 0] = (float64)v_u32_ld_tnsr_b((int5){0, 0, phys, 0, 0}, comp_summary_u32);
                                hs1_c_vlm[bi * 2 + 1] = (float64)v_u32_ld_tnsr_b((int5){0, 1, phys, 0, 0}, comp_summary_u32);
                            }
                        } else if (eff_nsubs == 4) {
                            #pragma loop_unroll(2)
                            for (int bi = 0; bi < 8; ++bi) {
                                const int phys = hs1_phys_slm[bi];
                                hs1_c_vlm[bi * 4 + 0] = (float64)v_u32_ld_tnsr_b((int5){0, 0, phys, 0, 0}, comp_summary_u32);
                                hs1_c_vlm[bi * 4 + 1] = (float64)v_u32_ld_tnsr_b((int5){0, 1, phys, 0, 0}, comp_summary_u32);
                                hs1_c_vlm[bi * 4 + 2] = (float64)v_u32_ld_tnsr_b((int5){0, 2, phys, 0, 0}, comp_summary_u32);
                                hs1_c_vlm[bi * 4 + 3] = (float64)v_u32_ld_tnsr_b((int5){0, 3, phys, 0, 0}, comp_summary_u32);
                            }
                        } else {
                            #pragma loop_unroll(4)
                            for (int bi = 0; bi < 32; ++bi) {
                                const int phys = hs1_phys_slm[bi];
                                hs1_c_vlm[bi] = (float64)v_u32_ld_tnsr_b((int5){0, 0, phys, 0, 0}, comp_summary_u32);
                            }
                        }
                    } else {
                        int row = 0;
                        for (int bi = 0; bi < blk_batch; ++bi) {
                            const int blk = blk_b0 + bi;
                            if (blk < active_blks) {
                                int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){blk, b, 0, 0, 0}, bt));
                                if (phys < 0 || phys >= num_blks_p1) phys = 0;
                                for (int s = 0; s < eff_nsubs; ++s) {
                                    hs1_c_vlm[row++] = (float64)v_u32_ld_tnsr_b(
                                        (int5){0, s, phys, 0, 0}, comp_summary_u32);
                                }
                            } else {
                                for (int s = 0; s < eff_nsubs; ++s) {
                                    hs1_c_vlm[row++] = z_f;
                                }
                            }
                        }
                    }

                    for (int r = 0; r < 32; r += 4) {
                        hs1_deinterleave_64_x4(r, m_de_lo, m_de_hi, m_x8, b_odd4, b_odd8, hi_half);
                    }
                    hs1_transpose_32x32(m_x1, m_x2, m_x4, m_x8,
                                        b_odd1, b_odd2, b_odd4, b_odd8, b_odd16);

                    // Token 0: peak-speed pre-broadcast VLM MAC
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
                    float64 tot_max = hs1_finish_packed_relu_sum(
                        hs1_fold_pair_pack(a0, a1, hi_half),
                        hs1_fold_pair_pack(a2, a3, hi_half));

                    // Tokens 1..3: pure-VLM 1-cycle uniform-bit5 shuffle broadcast + MAC (ZERO SLM spill!)
                    if (act_cnt >= 2) {
                        float64 tot1 = hs1_score_packed_vlm_tok(0, hi_half);
                        tot_max = v_f32_max_b(tot_max, tot1, 0, tot_max, 1, 0);
                    }
                    if (act_cnt >= 3) {
                        float64 tot2 = hs1_score_packed_vlm_tok(1, hi_half);
                        tot_max = v_f32_max_b(tot_max, tot2, 0, tot_max, 1, 0);
                    }
                    if (act_cnt >= 4) {
                        float64 tot3 = hs1_score_packed_vlm_tok(2, hi_half);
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

                bool64 oob = v_i32_cmp_geq_b(lane_i + blk64, active_blks, 0, (bool64){0}, 1, 0);
                out64 = v_f32_mov_vb(neg1_f, 0, out64, oob, 0);
                v_f32_st_tnsr((int5){blk64, b, 0, 0, 0}, coarse_scores, out64);
            }
        }
    }
}
