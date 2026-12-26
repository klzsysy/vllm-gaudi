// SPDX-License-Identifier: Apache-2.0
// 24-TPC Strictly 0-LUT Direct QSA Hierarchical Indexer Summary Builder!
// Unpacks Layout-B comp_u32 [64, 32, num_blks_p1] UINT32 for each physical block in
// phys_blks [n_blks] INT32 via 5-stage 32x32 SIMD butterfly + interleave (8 KiB VLM),
// computes FP32 sub-block means -> BF16, and writes comp_summary [128, n_subs, num_blks_p1] BF16:
//   - n_subs == 4: s in 0..3, mean of groups [8s..8s+7]   (scale 0.125f)
//   - n_subs == 2: s in 0..1, mean of groups [16s..16s+15] (scale 0.0625f)
// Grid: [n_blks, 1, 1, 1, 1], num_cores = min(24, n_blks), split_dim = 0.
// VLM footprint: 8 KiB (<= 80 KiB), strictly 0 VPU LUTs!
#include "direct_common.h"

__local__ float64 bs_blk_vlm[32];  // 8 KiB VLM: 32 rows x 256B for in-place 5-stage butterfly

void main(tensor comp_u32, tensor phys_blks, tensor comp_summary,
          int n_blks, int num_blks_p1, int n_subs) {
    if (n_subs != 2 && n_subs != 4) return;
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < n_blks) ? end[0] : n_blks;
    if (begin[0] >= lim) return;

    const uint64 lane_u = read_lane_id_4b_b();
    const uint64 l8 = lane_u & 7u;
    const uint64 grp_bit = (lane_u & 8u) << 2;
    const uchar256 m_x1 = (uchar256)((((l8 ^ 1u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x2 = (uchar256)((((l8 ^ 2u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x4 = (uchar256)((((l8 ^ 4u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x8 = (uchar256)(((l8 | (grp_bit ^ 0x20u) | 0x80u)) * 0x01010101u);
    const uint64 l16 = lane_u & 15u;
    const uchar256 m_il_lo = (uchar256)((((l16 >> 1) | 0x80u)) * 0x01010101u);
    const uchar256 m_il_hi = (uchar256)((((l16 >> 1) | 0xA0u)) * 0x01010101u);

    const bool64 b_odd1  = v_u32_cmp_neq_b(lane_u & 1u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd2  = v_u32_cmp_neq_b(lane_u & 2u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd4  = v_u32_cmp_neq_b(lane_u & 4u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd8  = v_u32_cmp_neq_b(lane_u & 8u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd16 = v_u32_cmp_neq_b(lane_u & 16u, 0u, 0, (bool64){0}, 1, 0);

    const int g_per_sub = (n_subs == 2) ? 16 : 8;
    const float64 v_inv = (n_subs == 2) ? (float64)0.0625f : (float64)0.125f;
    const bfloat128 zbf = {0};

    #pragma loop_unroll(1)
    for (int idx = begin[0]; idx < lim; ++idx) {
        const int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){idx, 0, 0, 0, 0}, phys_blks));
        if (phys < 0 || phys >= num_blks_p1) continue;

        #pragma loop_unroll(1)
        for (int c = 0; c < 32; ++c) {
            bs_blk_vlm[c] = (float64)v_u32_ld_tnsr_b((int5){0, c, phys, 0, 0}, comp_u32);
        }

        // Stage 1 (stride 1): 2x2 transpose
        for (int i = 0; i < 32; i += 2) {
            float64 a = bs_blk_vlm[i];
            float64 b = bs_blk_vlm[i + 1];
            float64 ax = v_f32_shuffle_b(a, m_x1, 0, 0);
            float64 bx = v_f32_shuffle_b(b, m_x1, 0, 0);
            bs_blk_vlm[i]     = v_f32_mov_vb(bx, 0, a, b_odd1, 0);
            bs_blk_vlm[i + 1] = v_f32_mov_vb(b,  0, ax, b_odd1, 0);
        }
        // Stage 2 (stride 2): 4x4 transpose
        for (int i = 0; i < 32; i += 4) {
            for (int j = 0; j < 2; ++j) {
                float64 a = bs_blk_vlm[i + j];
                float64 b = bs_blk_vlm[i + j + 2];
                float64 ax = v_f32_shuffle_b(a, m_x2, 0, 0);
                float64 bx = v_f32_shuffle_b(b, m_x2, 0, 0);
                bs_blk_vlm[i + j]     = v_f32_mov_vb(bx, 0, a, b_odd2, 0);
                bs_blk_vlm[i + j + 2] = v_f32_mov_vb(b,  0, ax, b_odd2, 0);
            }
        }
        // Stage 3 (stride 4): 8x8 transpose
        for (int i = 0; i < 32; i += 8) {
            for (int j = 0; j < 4; ++j) {
                float64 a = bs_blk_vlm[i + j];
                float64 b = bs_blk_vlm[i + j + 4];
                float64 ax = v_f32_shuffle_b(a, m_x4, 0, 0);
                float64 bx = v_f32_shuffle_b(b, m_x4, 0, 0);
                bs_blk_vlm[i + j]     = v_f32_mov_vb(bx, 0, a, b_odd4, 0);
                bs_blk_vlm[i + j + 4] = v_f32_mov_vb(b,  0, ax, b_odd4, 0);
            }
        }
        // Stage 4 (stride 8): 16x16 transpose
        for (int i = 0; i < 32; i += 16) {
            for (int j = 0; j < 8; ++j) {
                float64 a = bs_blk_vlm[i + j];
                float64 b = bs_blk_vlm[i + j + 8];
                float64 ax = v_f32_shuffle_b(a, m_x8, 0, 0);
                float64 bx = v_f32_shuffle_b(b, m_x8, 0, 0);
                bs_blk_vlm[i + j]     = v_f32_mov_vb(bx, 0, a, b_odd8, 0);
                bs_blk_vlm[i + j + 8] = v_f32_mov_vb(b,  0, ax, b_odd8, 0);
            }
        }
        // Stage 5 (stride 16): 32x32 transpose + [lo0..31, hi0..31] interleave -> flat bfloat128 rows
        for (int j = 0; j < 16; ++j) {
            float64 a = bs_blk_vlm[j];
            float64 b = bs_blk_vlm[j + 16];
            float64 ax = v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
            float64 bx = v_f32_mov_dual_group_all_b(b, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
            float64 r0 = v_f32_mov_vb(bx, 0, a,  b_odd16, 0);  // g = j
            float64 r1 = v_f32_mov_vb(b,  0, ax, b_odd16, 0);  // g = j + 16

            {
                float64 ev = v_f32_mov_dual_group_all_b(r0, 0xffffffff, 0, 0, 1, 1, D_W_ALL_DG, 0);
                float64 od = v_f32_mov_dual_group_all_b(r0, 0xffffffff, 2, 2, 3, 3, D_W_ALL_DG, 0);
                float64 ev_sw = v_f32_shuffle_b(ev, m_x8, 0, 0);
                float64 od_sw = v_f32_shuffle_b(od, m_x8, 0, 0);
                float64 ca = v_f32_mov_vb(od_sw, 0, ev, b_odd8, 0);
                float64 cb = v_f32_mov_vb(od,    0, ev_sw, b_odd8, 0);
                float64 comb = v_f32_mov_vb(cb, 0, ca, b_odd16, 0);
                float64 out_lo = v_f32_shuffle_b(comb, m_il_lo, 0, 0);
                float64 out_hi = v_f32_shuffle_b(comb, m_il_hi, 0, 0);
                bs_blk_vlm[j] = v_f32_mov_vb(out_hi, 0, out_lo, b_odd1, 0);
            }
            {
                float64 ev = v_f32_mov_dual_group_all_b(r1, 0xffffffff, 0, 0, 1, 1, D_W_ALL_DG, 0);
                float64 od = v_f32_mov_dual_group_all_b(r1, 0xffffffff, 2, 2, 3, 3, D_W_ALL_DG, 0);
                float64 ev_sw = v_f32_shuffle_b(ev, m_x8, 0, 0);
                float64 od_sw = v_f32_shuffle_b(od, m_x8, 0, 0);
                float64 ca = v_f32_mov_vb(od_sw, 0, ev, b_odd8, 0);
                float64 cb = v_f32_mov_vb(od,    0, ev_sw, b_odd8, 0);
                float64 comb = v_f32_mov_vb(cb, 0, ca, b_odd16, 0);
                float64 out_lo = v_f32_shuffle_b(comb, m_il_lo, 0, 0);
                float64 out_hi = v_f32_shuffle_b(comb, m_il_hi, 0, 0);
                bs_blk_vlm[j + 16] = v_f32_mov_vb(out_hi, 0, out_lo, b_odd1, 0);
            }
        }

        // Compute FP32 sub-block means -> BF16 and store flat bfloat128 rows to comp_summary.
        #pragma loop_unroll(1)
        for (int s = 0; s < n_subs; ++s) {
            const int g0 = s * g_per_sub;
            float64 sum_lo = (float64)0.0f;
            float64 sum_hi = (float64)0.0f;
            #pragma loop_unroll(1)
            for (int k = 0; k < g_per_sub; ++k) {
                float128 vf = v_convert_bf16_to_f32_all_b(
                    (bfloat128)(uint64)bs_blk_vlm[g0 + k], 0, (float128){0}, 1, 0);
                sum_lo = sum_lo + vf.v1;
                sum_hi = sum_hi + vf.v2;
            }
            bfloat128 out_bf = v_convert_f32_to_bf16_all_b(
                (float128){sum_lo * v_inv, sum_hi * v_inv}, SW_RHNE, zbf, 1, 0);
            v_bf16_st_tnsr((int5){0, s, phys, 0, 0}, comp_summary, out_bf);
        }
    }
}
