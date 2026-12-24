// SPDX-License-Identifier: Apache-2.0
// 24-TPC 5-Pass 128-Lane Vectorized BF16 3-Bit Radix Tile Top-K + Local-Tail Append + Physical Slot Resolve!
//
// For each tile t in 0..n_tiles-1:
//   - Selects exact top k_hist = m_sel - loc_cnt history groups in [0, tile_loc0[t]) from
//     non-negative BF16 tile_scores[g, t] (strictly ordered as int16 in [0x0000..0x7F7F]!)
//     using 5-pass 128-lane 3-bit radix threshold + hardware ST_TNSR_SQZ stream compaction!
//   - Appends exact local-tail groups [tile_loc0[t], tile_end_g[t]) and pads remaining with -1.
//   - Resolves physical group slots via block_table[b, gid / gpb] * gpb + (gid % gpb) with
//     bit-shift gpb==32 specialization, block-table L1 scalar cache, and 64-lane 256B vector bursts!
//
// Two-stage SOF-fenced execution (eliminates intra-kernel st_tnsr_sqz -> ld_g RAW hazard on out_gids!):
//   mode == 0: selects exact top k_hist + appends local-tail + pads -1 -> out_gids [m_sel, n_tiles]
//   mode == 1: resolves out_gids via block_table -> out_slots [m_sel, n_tiles]
// Grid: [n_tiles, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

static inline int64 qsa_prefix_sum_64(
    int64 x, uint64 lane_u, uint64 l8, uint64 l16,
    uchar256 m1, uchar256 m2, uchar256 m4, uchar256 m7) {
    x = v_i32_add_vb(x, (int64)v_f32_shuffle_b((float64)x, m1, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 1u, 0, (bool64){0}, 1, 0), 0);
    x = v_i32_add_vb(x, (int64)v_f32_shuffle_b((float64)x, m2, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 2u, 0, (bool64){0}, 1, 0), 0);
    x = v_i32_add_vb(x, (int64)v_f32_shuffle_b((float64)x, m4, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 4u, 0, (bool64){0}, 1, 0), 0);
    int64 g8_tot = (int64)v_f32_shuffle_b((float64)x, m7, 0, 0);
    int64 swap8 = v_i32_mov_group_b(g8_tot, 0xffffffff, 0x3f, g8_tot, 1, 0);
    x = v_i32_add_vb(x, swap8, 0, x, v_u32_cmp_geq_b(l16, 8u, 0, (bool64){0}, 1, 0), 0);
    int64 dg_tot = g8_tot + swap8;
    int64 t0 = v_i32_mov_dual_group_all_b(dg_tot, 0xffffffff, 0, 0, 0, 0, D_W_ALL_DG, 0);
    int64 t1 = v_i32_mov_dual_group_all_b(dg_tot, 0xffffffff, 1, 1, 1, 1, D_W_ALL_DG, 0);
    int64 t2 = v_i32_mov_dual_group_all_b(dg_tot, 0xffffffff, 2, 2, 2, 2, D_W_ALL_DG, 0);
    x = v_i32_add_vb(x, t0, 0, x, v_u32_cmp_geq_b(lane_u, 16u, 0, (bool64){0}, 1, 0), 0);
    x = v_i32_add_vb(x, t1, 0, x, v_u32_cmp_geq_b(lane_u, 32u, 0, (bool64){0}, 1, 0), 0);
    x = v_i32_add_vb(x, t2, 0, x, v_u32_cmp_geq_b(lane_u, 48u, 0, (bool64){0}, 1, 0), 0);
    return x;
}

void main(tensor tile_scores, tensor tile_loc0, tensor tile_end_g,
          tensor block_table, tensor out_gids, tensor out_slots,
          int batch_idx, int n_tiles, int m_sel, int gpb, int max_blocks, int total_grps_cap,
          int mode) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int64 lane_i = (int64)read_lane_id_4b_b();

    if (mode == 1) {
        // Stage 2 (post-SOF barrier): resolve physical group slots via block_table[b, gid / gpb] * gpb + (gid % gpb)!
        // Uses shift/mask for gpb == 32 (eliminates 768 software integer divisions/tile), caches prev_blk -> phys_base,
        // and emits 256B full-vector v_i32_st_tnsr bursts instead of 768 unpipelined 4B scalar write-through stores!
        const int is_gpb32 = (gpb == 32);
        for (int ti = begin[0]; ti < end[0]; ++ti) {
            if (ti >= n_tiles) break;
            int cached_blk = -1;
            int cached_phys_base = 0;
            int base = 0;
            #pragma loop_unroll(1)
            for (; base + 64 <= m_sel; base += 64) {
                int64 slot_v = (int64)0;
                #pragma loop_unroll(4)
                for (int k = 0; k < 64; ++k) {
                    const int gid = s_i32_ld_g((__global__ int*)gen_addr((int5){base + k, ti, 0, 0, 0}, out_gids));
                    int slot = 0;
                    if (gid >= 0) {
                        int blk = is_gpb32 ? (gid >> 5) : (gid / gpb);
                        const int rem = is_gpb32 ? (gid & 31) : (gid - blk * gpb);
                        if (blk >= max_blocks) blk = max_blocks - 1;
                        if (blk != cached_blk) {
                            cached_blk = blk;
                            int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){blk, batch_idx, 0, 0, 0}, block_table));
                            if (phys < 0) phys = 0;
                            cached_phys_base = is_gpb32 ? (phys << 5) : (phys * gpb);
                        }
                        slot = cached_phys_base + rem;
                        if (slot >= total_grps_cap) slot = 0;
                    }
                    bool64 mk = v_i32_cmp_eq_b(lane_i, k, 0, (bool64){0}, 1, 0);
                    slot_v = v_i32_mov_vb((int64)slot, 0, slot_v, mk, 0);
                }
                v_i32_st_tnsr((int5){base, ti, 0, 0, 0}, out_slots, slot_v);
            }
            for (int i = base; i < m_sel; ++i) {
                const int gid = s_i32_ld_g((__global__ int*)gen_addr((int5){i, ti, 0, 0, 0}, out_gids));
                int slot = 0;
                if (gid >= 0) {
                    int blk = is_gpb32 ? (gid >> 5) : (gid / gpb);
                    const int rem = is_gpb32 ? (gid & 31) : (gid - blk * gpb);
                    if (blk >= max_blocks) blk = max_blocks - 1;
                    if (blk != cached_blk) {
                        cached_blk = blk;
                        int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){blk, batch_idx, 0, 0, 0}, block_table));
                        if (phys < 0) phys = 0;
                        cached_phys_base = is_gpb32 ? (phys << 5) : (phys * gpb);
                    }
                    slot = cached_phys_base + rem;
                    if (slot >= total_grps_cap) slot = 0;
                }
                s_i32_st_g((__global__ int*)gen_addr((int5){i, ti, 0, 0, 0}, out_slots), slot);
            }
        }
        return;
    }

    const uint64 lane_u = (uint64)lane_i;
    const uint64 l8 = lane_u & 7u;
    const uint64 l16 = lane_u & 15u;
    const short128 lane_s = (short128)read_lane_id_2b_b();

    // Exact shift-by-1/2/4/bcast7 masks for qsa_prefix_sum_64 (verbatim from verified vllm_qsa_idx_s1.c)
    const uint64 grp_bit = (lane_u & 8u) << 2;
    const uint64 s1 = v_u32_sub_vb(l8, 1u, 0, 0u, v_u32_cmp_geq_b(l8, 1u, 0, (bool64){0}, 1, 0), 0);
    const uint64 s2 = v_u32_sub_vb(l8, 2u, 0, 0u, v_u32_cmp_geq_b(l8, 2u, 0, (bool64){0}, 1, 0), 0);
    const uint64 s4 = v_u32_sub_vb(l8, 4u, 0, 0u, v_u32_cmp_geq_b(l8, 4u, 0, (bool64){0}, 1, 0), 0);
    const uchar256 m1 = (uchar256)(((s1 | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m2 = (uchar256)(((s2 | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m4 = (uchar256)(((s4 | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m7 = (uchar256)(((7u | grp_bit | 0x80u)) * 0x01010101u);

    for (int ti = begin[0]; ti < end[0]; ++ti) {
        if (ti >= n_tiles) break;
        const int loc0 = s_i32_ld_g((__global__ int*)gen_addr((int5){ti, 0, 0, 0, 0}, tile_loc0));
        const int endg = s_i32_ld_g((__global__ int*)gen_addr((int5){ti, 0, 0, 0, 0}, tile_end_g));
        const int loc_cnt = (endg > loc0) ? (endg - loc0) : 0;
        const int k_hist = (m_sel > loc_cnt) ? (m_sel - loc_cnt) : 0;

        int hist_emitted = 0;
        if (loc0 <= k_hist) {
            // Fast path: ALL history groups [0..loc0-1] fit without radix selection (64-lane vector stores)!
            int g = 0;
            for (; g + 64 <= loc0; g += 64) {
                v_i32_st_tnsr((int5){g, ti, 0, 0, 0}, out_gids, lane_i + (int64)g);
            }
            if (g < loc0) {
                v_i32_st_tnsr_partial((int5){g, ti, 0, 0, 0}, out_gids, lane_i + (int64)g, loc0 - g - 1, 0);
            }
            hist_emitted = loc0;
        } else if (k_hist > 0) {
            // 5-pass 128-lane vectorized 3-bit radix over positive BF16 (int16 in [0..0x7F7F])!
            // Shift sequence: 12, 9, 6, 3, 0 -> covers all 15 non-sign bits!
            const int nvec128 = (loc0 + 127) >> 7;
            const int last_rem = loc0 - ((nvec128 - 1) << 7);
            const short128 neg1_s = (short128)(-1);
            const bool128 last_oob = v_i16_cmp_geq_b(lane_s, (short)last_rem, 0, (bool128){0}, 1, 0);

            int64 thresh_v = (int64)0;
            for (int shift = 12; shift >= 0; shift -= 3) {
                const int64 c1_32 = thresh_v | (1 << shift);
                const int64 c2_32 = thresh_v | (2 << shift);
                const int64 c3_32 = thresh_v | (3 << shift);
                const int64 c4_32 = thresh_v | (4 << shift);
                const int64 c5_32 = thresh_v | (5 << shift);
                const int64 c6_32 = thresh_v | (6 << shift);
                const int64 c7_32 = thresh_v | (7 << shift);
                const short128 c1 = v_convert_i32_to_i16_all_b((int128){c1_32, c1_32}, 0, (short128){0}, 1, 0);
                const short128 c2 = v_convert_i32_to_i16_all_b((int128){c2_32, c2_32}, 0, (short128){0}, 1, 0);
                const short128 c3 = v_convert_i32_to_i16_all_b((int128){c3_32, c3_32}, 0, (short128){0}, 1, 0);
                const short128 c4 = v_convert_i32_to_i16_all_b((int128){c4_32, c4_32}, 0, (short128){0}, 1, 0);
                const short128 c5 = v_convert_i32_to_i16_all_b((int128){c5_32, c5_32}, 0, (short128){0}, 1, 0);
                const short128 c6 = v_convert_i32_to_i16_all_b((int128){c6_32, c6_32}, 0, (short128){0}, 1, 0);
                const short128 c7 = v_convert_i32_to_i16_all_b((int128){c7_32, c7_32}, 0, (short128){0}, 1, 0);

                short128 n1 = (short128)0, n2 = (short128)0, n3 = (short128)0, n4 = (short128)0;
                short128 n5 = (short128)0, n6 = (short128)0, n7 = (short128)0;
                for (int v = 0; v < nvec128; ++v) {
                    short128 sv = (short128)v_bf16_ld_tnsr_b((int5){v << 7, ti, 0, 0, 0}, tile_scores);
                    if (v == nvec128 - 1 && last_rem < 128) {
                        sv = v_i16_mov_vb(neg1_s, 0, sv, last_oob, 0);
                    }
                    n1 = v_i16_add_vb(n1, (short)1, 0, n1, v_i16_cmp_geq_b(sv, c1, 0, (bool128){0}, 1, 0), 0);
                    n2 = v_i16_add_vb(n2, (short)1, 0, n2, v_i16_cmp_geq_b(sv, c2, 0, (bool128){0}, 1, 0), 0);
                    n3 = v_i16_add_vb(n3, (short)1, 0, n3, v_i16_cmp_geq_b(sv, c3, 0, (bool128){0}, 1, 0), 0);
                    n4 = v_i16_add_vb(n4, (short)1, 0, n4, v_i16_cmp_geq_b(sv, c4, 0, (bool128){0}, 1, 0), 0);
                    n5 = v_i16_add_vb(n5, (short)1, 0, n5, v_i16_cmp_geq_b(sv, c5, 0, (bool128){0}, 1, 0), 0);
                    n6 = v_i16_add_vb(n6, (short)1, 0, n6, v_i16_cmp_geq_b(sv, c6, 0, (bool128){0}, 1, 0), 0);
                    n7 = v_i16_add_vb(n7, (short)1, 0, n7, v_i16_cmp_geq_b(sv, c7, 0, (bool128){0}, 1, 0), 0);
                }
                int128 t1 = v_convert_i16_to_i32_all_b(n1, 0, (int128){0}, 1, 0);
                int128 t2 = v_convert_i16_to_i32_all_b(n2, 0, (int128){0}, 1, 0);
                int128 t3 = v_convert_i16_to_i32_all_b(n3, 0, (int128){0}, 1, 0);
                int128 t4 = v_convert_i16_to_i32_all_b(n4, 0, (int128){0}, 1, 0);
                int128 t5 = v_convert_i16_to_i32_all_b(n5, 0, (int128){0}, 1, 0);
                int128 t6 = v_convert_i16_to_i32_all_b(n6, 0, (int128){0}, 1, 0);
                int128 t7 = v_convert_i16_to_i32_all_b(n7, 0, (int128){0}, 1, 0);
                int64 r1 = v_i32_reduce_nolut_add(t1.v1 + t1.v2);
                int64 r2 = v_i32_reduce_nolut_add(t2.v1 + t2.v2);
                int64 r3 = v_i32_reduce_nolut_add(t3.v1 + t3.v2);
                int64 r4 = v_i32_reduce_nolut_add(t4.v1 + t4.v2);
                int64 r5 = v_i32_reduce_nolut_add(t5.v1 + t5.v2);
                int64 r6 = v_i32_reduce_nolut_add(t6.v1 + t6.v2);
                int64 r7 = v_i32_reduce_nolut_add(t7.v1 + t7.v2);
                thresh_v = v_i32_mov_vb(c1_32, 0, thresh_v, v_i32_cmp_geq_b(r1, k_hist, 0, (bool64){0}, 1, 0), 0);
                thresh_v = v_i32_mov_vb(c2_32, 0, thresh_v, v_i32_cmp_geq_b(r2, k_hist, 0, (bool64){0}, 1, 0), 0);
                thresh_v = v_i32_mov_vb(c3_32, 0, thresh_v, v_i32_cmp_geq_b(r3, k_hist, 0, (bool64){0}, 1, 0), 0);
                thresh_v = v_i32_mov_vb(c4_32, 0, thresh_v, v_i32_cmp_geq_b(r4, k_hist, 0, (bool64){0}, 1, 0), 0);
                thresh_v = v_i32_mov_vb(c5_32, 0, thresh_v, v_i32_cmp_geq_b(r5, k_hist, 0, (bool64){0}, 1, 0), 0);
                thresh_v = v_i32_mov_vb(c6_32, 0, thresh_v, v_i32_cmp_geq_b(r6, k_hist, 0, (bool64){0}, 1, 0), 0);
                thresh_v = v_i32_mov_vb(c7_32, 0, thresh_v, v_i32_cmp_geq_b(r7, k_hist, 0, (bool64){0}, 1, 0), 0);
            }

            // Emit strictly > thresh via hardware ST_TNSR_SQZ stream compaction!
            const int64 v_thr = thresh_v;
            reset_sqz_cntr((char)0, 0);
            int64 gt_cnt = (int64)0;
            for (int v = 0; v < nvec128; ++v) {
                const int off0 = v << 7;
                short128 sv = (short128)v_bf16_ld_tnsr_b((int5){off0, ti, 0, 0, 0}, tile_scores);
                if (v == nvec128 - 1 && last_rem < 128) {
                    sv = v_i16_mov_vb(neg1_s, 0, sv, last_oob, 0);
                }
                // v_convert_i16_to_i32_all_b(0) unpacks even lanes (0,2..126) in v1, odd (1,3..127) in v2!
                int128 s32 = v_convert_i16_to_i32_all_b(sv, 0, (int128){0}, 1, 0);
                int64 g_ev = (lane_i << 1) + off0;
                int64 g_od = g_ev + 1;
                bool64 gt0 = v_i32_cmp_grt_b(s32.v1, v_thr, 0, (bool64){0}, 1, 0);
                bool64 gt1 = v_i32_cmp_grt_b(s32.v2, v_thr, 0, (bool64){0}, 1, 0);
                gt_cnt = v_i32_add_vb(gt_cnt, 1, 0, gt_cnt, gt0, 0);
                gt_cnt = v_i32_add_vb(gt_cnt, 1, 0, gt_cnt, gt1, 0);
                v_i32_st_tnsr_sqz((int5){0, ti, 0, 0, 0}, out_gids, (char)0, g_ev, 0, from_bool64(gt0), 0);
                v_i32_st_tnsr_sqz((int5){0, ti, 0, 0, 0}, out_gids, (char)0, g_od, 0, from_bool64(gt1), 0);
            }
            int64 rem_vec = (int64)k_hist - v_i32_reduce_nolut_add(gt_cnt);
            const int target_bytes = k_hist << 2;
            for (int v = 0; v < nvec128; ++v) {
                if (s_i32_mov_sqz_lo(0) >= target_bytes) break;
                const int off0 = v << 7;
                short128 sv = (short128)v_bf16_ld_tnsr_b((int5){off0, ti, 0, 0, 0}, tile_scores);
                if (v == nvec128 - 1 && last_rem < 128) {
                    sv = v_i16_mov_vb(neg1_s, 0, sv, last_oob, 0);
                }
                int128 s32 = v_convert_i16_to_i32_all_b(sv, 0, (int128){0}, 1, 0);
                int64 g_ev = (lane_i << 1) + off0;
                int64 g_od = g_ev + 1;

                bool64 eq0 = v_i32_cmp_eq_b(s32.v1, v_thr, 0, (bool64){0}, 1, 0);
                int64 ones0 = v_i32_mov_vb(1, 0, 0, eq0, 0);
                int64 ps0 = qsa_prefix_sum_64(ones0, lane_u, l8, l16, m1, m2, m4, m7);
                bool64 tk0 = v_i32_cmp_leq_vb(ps0, rem_vec, 0, (bool64){0}, eq0, 0);
                v_i32_st_tnsr_sqz((int5){0, ti, 0, 0, 0}, out_gids, (char)0, g_ev, 0, from_bool64(tk0), 0);
                rem_vec = rem_vec - v_i32_reduce_nolut_add(ones0);

                if (s_i32_mov_sqz_lo(0) >= target_bytes) break;
                bool64 eq1 = v_i32_cmp_eq_b(s32.v2, v_thr, 0, (bool64){0}, 1, 0);
                int64 ones1 = v_i32_mov_vb(1, 0, 0, eq1, 0);
                int64 ps1 = qsa_prefix_sum_64(ones1, lane_u, l8, l16, m1, m2, m4, m7);
                bool64 tk1 = v_i32_cmp_leq_vb(ps1, rem_vec, 0, (bool64){0}, eq1, 0);
                v_i32_st_tnsr_sqz((int5){0, ti, 0, 0, 0}, out_gids, (char)0, g_od, 0, from_bool64(tk1), 0);
                rem_vec = rem_vec - v_i32_reduce_nolut_add(ones1);
            }
            v_i32_st_tnsr_sqz((int5){0, ti, 0, 0, 0}, out_gids, (char)0, (int64)0, SW_FLUSH, (bool256){0}, 0);
            hist_emitted = k_hist;
        }

        // Append exact local tail [loc0..endg-1] and pad remaining to m_sel with -1
        int pos = hist_emitted;
        for (int g = loc0; g < endg && pos < m_sel; ++g, ++pos) {
            s_i32_st_g((__global__ int*)gen_addr((int5){pos, ti, 0, 0, 0}, out_gids), g);
        }
        for (; pos < m_sel; ++pos) {
            s_i32_st_g((__global__ int*)gen_addr((int5){pos, ti, 0, 0, 0}, out_gids), -1);
        }
    }
}
