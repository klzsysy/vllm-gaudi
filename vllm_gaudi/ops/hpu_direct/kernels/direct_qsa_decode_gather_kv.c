// SPDX-License-Identifier: Apache-2.0
// 24-TPC Paged KV Gather (HBM -> SRAM) for Batched BF16 2xMME QSA Decode Attention!
//   Gathers Nk (= 512) BF16 keys & values for tokens [m_start .. m_start + M_sub - 1]
//   for tile g_start = ti * (Nk / 4) across BOTH KV heads (kvh = 0, 1) simultaneously,
//   sharing sel_gids / block_table lookups and HBM 1 KiB burst reads!
//   Outputs:
//     s_k_t    [256, Nk, 2, M_sub] BF16  (== [batch=2*M_sub, Nk, 256] for MME Q@K^T!)
//     s_v_t    [256, Nk, 2, M_sub] BF16  (== [batch=2*M_sub, Nk, 256] for MME P@V!)
//     s_mask_t [Nk, M_sub]         BF16  (0.0 valid, -1e30 invalid; shared across both KV heads!)
// Grid: [M_sub * (Nk / 32), 1, 1, 1, 1], num_cores = 24, split_dim = 0.
// VLM footprint: 0 B, strictly 0 VPU LUTs!
#include "direct_common.h"

void main(tensor sel_gids_t, tensor bt_t, tensor lpos_t,
          tensor k_cache_t, tensor v_cache_t,
          tensor s_k_t, tensor s_v_t, tensor s_mask_t,
          int B, int V, int max_blks, int m_start, int M_sub,
          int g_start, int Nk, int n_groups_cap, int is_dense) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n_blk32 = Nk >> 5;
    const int total = M_sub * n_blk32;
    const int lim = (end[0] < total) ? end[0] : total;
    if (begin[0] >= lim) return;

    const bfloat128 z_bf = {0};
    const int64 lid = as_int64(read_lane_id_4b_b());
    const int64 bit_lo = v_convert_f32_to_i32_b(as_float64(((lid & 15) + 127) << 23), 0, 0, 1, 0);
    const bool64 is_hi = v_i32_cmp_geq_b(lid, 16, 0, (bool64){0}, 1, 0);

    int lm = begin[0] / n_blk32;
    int blk32 = begin[0] - lm * n_blk32;
    int prev_lm = -1;
    int cur_lpos = -1;
    int cur_visg = 0;
    int cur_b = 0;

    #pragma loop_unroll(1)
    for (int wid = begin[0]; wid < lim; ++wid) {
        const int m = m_start + lm;
        if (lm != prev_lm) {
            cur_lpos = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, lpos_t));
            cur_visg = (cur_lpos >= 0) ? ((cur_lpos + 1) >> 2) : 0;
            cur_b = m / V;
            prev_lm = lm;
        }
        const int k_base = blk32 << 5;
        const int g_base = g_start + (blk32 << 3);
        int valid_lo = 0;
        int valid_hi = 0;

        #pragma loop_unroll(1)
        for (int g = 0; g < 8; ++g) {
            const int gi = g_base + g;
            int gid = -1;
            if (cur_lpos >= 0) {
                if (is_dense != 0) {
                    if (gi < n_groups_cap && (gi << 2) <= cur_lpos) gid = gi;
                } else {
                    if (gi < 512) {
                        int cand = s_i32_ld_g((__global__ int*)gen_addr((int5){gi, m, 0, 0, 0}, sel_gids_t));
                        if (cand >= 0 && cand < cur_visg) gid = cand;
                    }
                }
            }
            int phys_blk = -1;
            if (gid >= 0) {
                const int blk_idx = gid >> 5;
                if (blk_idx < max_blks) {
                    phys_blk = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_idx, cur_b, 0, 0, 0}, bt_t));
                }
            }

            if (phys_blk >= 0) {
                const int tok0_log = gid << 2;
                const int tok0_phys = (phys_blk << 7) + ((gid & 31) << 2);
                #pragma loop_unroll(1)
                for (int r = 0; r < 4; ++r) {
                    const int ki = (g << 2) + r;
                    const int k_idx = k_base + ki;
                    if (tok0_log + r <= cur_lpos) {
                        const int slot = tok0_phys + r;
                        bfloat128 k0_0 = v_bf16_ld_tnsr_b((int5){0,   0, slot, 0, 0}, k_cache_t);
                        bfloat128 k0_1 = v_bf16_ld_tnsr_b((int5){128, 0, slot, 0, 0}, k_cache_t);
                        bfloat128 k1_0 = v_bf16_ld_tnsr_b((int5){0,   1, slot, 0, 0}, k_cache_t);
                        bfloat128 k1_1 = v_bf16_ld_tnsr_b((int5){128, 1, slot, 0, 0}, k_cache_t);
                        v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_k_t, k0_0);
                        v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_k_t, k0_1);
                        v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_k_t, k1_0);
                        v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_k_t, k1_1);

                        bfloat128 v0_0 = v_bf16_ld_tnsr_b((int5){0,   0, slot, 0, 0}, v_cache_t);
                        bfloat128 v0_1 = v_bf16_ld_tnsr_b((int5){128, 0, slot, 0, 0}, v_cache_t);
                        bfloat128 v1_0 = v_bf16_ld_tnsr_b((int5){0,   1, slot, 0, 0}, v_cache_t);
                        bfloat128 v1_1 = v_bf16_ld_tnsr_b((int5){128, 1, slot, 0, 0}, v_cache_t);
                        v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_v_t, v0_0);
                        v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_v_t, v0_1);
                        v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_v_t, v1_0);
                        v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_v_t, v1_1);
                        if (ki < 16) {
                            valid_lo |= (1 << ki);
                        } else {
                            valid_hi |= (1 << (ki - 16));
                        }
                    } else {
                        v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_k_t, z_bf);
                        v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_k_t, z_bf);
                        v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_k_t, z_bf);
                        v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_k_t, z_bf);
                        v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_v_t, z_bf);
                        v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_v_t, z_bf);
                        v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_v_t, z_bf);
                        v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_v_t, z_bf);
                    }
                }
            } else {
                #pragma loop_unroll(1)
                for (int r = 0; r < 4; ++r) {
                    const int ki = (g << 2) + r;
                    const int k_idx = k_base + ki;
                    v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_k_t, z_bf);
                    v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_k_t, z_bf);
                    v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_k_t, z_bf);
                    v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_k_t, z_bf);
                    v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_v_t, z_bf);
                    v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_v_t, z_bf);
                    v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_v_t, z_bf);
                    v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_v_t, z_bf);
                }
            }
        }

        int64 vbits = v_i32_mov_vb((int64)valid_hi, 0, (int64)valid_lo, is_hi, 0);
        bool64 is_val = v_i32_cmp_neq_b(vbits & bit_lo, 0, 0, (bool64){0}, 1, 0);
        float64 mf = v_f32_mov_vb((float64)0.0f, 0, (float64)(-1e30f), is_val, 0);
        bfloat128 mv = v_convert_f32_to_bf16_all_b((float128){mf, mf}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
        v_bf16_st_tnsr_partial((int5){k_base, lm, 0, 0, 0}, s_mask_t, mv, 31, 0);

        ++blk32;
        if (blk32 == n_blk32) {
            blk32 = 0;
            ++lm;
        }
    }
}
