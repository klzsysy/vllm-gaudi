// SPDX-License-Identifier: Apache-2.0
// 0-LUT Hierarchical QSA Decode Indexer Stage 1 Top-K (Coarse Block Selection):
//   - Selects cand_k candidate logical KV blocks per batch item from coarse_scores [max_blks, B]
//     using 5-pass 128-lane VLM-resident BF16 3-bit radix + hardware ST_TNSR_SQZ stream compaction.
//   - Always pins sink block (blk == 0) and recency tail ([act_blk - 4 .. act_blk - 1]) via
//     score override 65024.0f (0x477E > 32768.0f = 0x4700 cap) -> guaranteed selected in strict-gt
//     pass with zero duplicates.
//   - Fast paths: vis_max <= 512 emits all -1; act_blk <= cand_k emits [0..act_blk-1, -1..].
//   - VLM: hs1t_s_vlm[64] (16 KiB <= 80 KiB, covers up to 8,192 blocks = 1M context). Strictly 0 LUT.
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   coarse_scores: [max_blks, B] FP32 (PyTorch [B, max_blks])
//   vis_groups:    [V, B] INT32       (PyTorch [B, V])
//
// Output:
//   cand_blks:     [cand_k, B] INT32  (PyTorch [B, cand_k])
//
// Grid: [B, 1, 1, 1, 1]
#include "direct_common.h"

__local__ short128 hs1t_s_vlm[64];  // 16 KiB VLM: up to 8,192 BF16 coarse block scores

// Exact 64-lane inclusive prefix sum of int32 vector x in pure VPU registers (0-LUT).
static inline int64 hs1t_prefix_sum_64(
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

void main(tensor coarse_scores, tensor vis_groups, tensor cand_blks,
          int bsz, int seq_len, int max_blks, int cand_k) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const uint64 lane_u = read_lane_id_4b_b();
    const int64 lane_i = (int64)lane_u;
    const uint64 l8 = lane_u & 7u;
    const uint64 l16 = lane_u & 15u;
    const uint64 grp_bit = (lane_u & 8u) << 2;
    const uint64 s1 = v_u32_sub_vb(l8, 1u, 0, 0u, v_u32_cmp_geq_b(l8, 1u, 0, (bool64){0}, 1, 0), 0);
    const uint64 s2 = v_u32_sub_vb(l8, 2u, 0, 0u, v_u32_cmp_geq_b(l8, 2u, 0, (bool64){0}, 1, 0), 0);
    const uint64 s4 = v_u32_sub_vb(l8, 4u, 0, 0u, v_u32_cmp_geq_b(l8, 4u, 0, (bool64){0}, 1, 0), 0);
    const uchar256 m1 = (uchar256)(((s1 | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m2 = (uchar256)(((s2 | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m4 = (uchar256)(((s4 | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m7 = (uchar256)(((7u | grp_bit | 0x80u)) * 0x01010101u);

    const int max_grps = max_blks * 32;
    const int64 neg_one = (int64)(-1);
    const float64 zero_f = (float64)0.0f;
    const float64 cap_f  = (float64)32768.0f;  // 0x4700 in BF16
    const float64 pin_f  = (float64)65024.0f;  // 0x477E in BF16 (> 0x4700 strictly!)
    const float64 neg1_f = (float64)(-1.0f);   // 0xBF80 (-16512 < 0)

    for (int b = begin[0]; b < end[0] && b < bsz; ++b) {
        int vis_max = 0;
        for (int l = 0; l < seq_len; ++l) {
            int vl = s_i32_ld_g((__global__ int*)gen_addr((int5){l, b, 0, 0, 0}, vis_groups));
            if (vl > max_grps) vl = max_grps;
            if (vl > vis_max) vis_max = vl;
        }
        int act_blk = (vis_max + 31) >> 5;
        if (act_blk > max_blks) act_blk = max_blks;

        if (vis_max <= 512) {
            int c = 0;
            for (; c + 64 <= cand_k; c += 64) {
                v_i32_st_tnsr((int5){c, b, 0, 0, 0}, cand_blks, neg_one);
            }
            if (c < cand_k) {
                v_i32_st_tnsr_partial((int5){c, b, 0, 0, 0}, cand_blks, neg_one, cand_k - c - 1, 0);
            }
            continue;
        }

        if (act_blk <= cand_k) {
            int c = 0;
            for (; c + 64 <= cand_k; c += 64) {
                int64 ids = lane_i + c;
                bool64 ok = v_i32_cmp_less_b(ids, act_blk, 0, (bool64){0}, 1, 0);
                ids = v_i32_mov_vb(ids, 0, neg_one, ok, 0);
                v_i32_st_tnsr((int5){c, b, 0, 0, 0}, cand_blks, ids);
            }
            if (c < cand_k) {
                int64 ids = lane_i + c;
                bool64 ok = v_i32_cmp_less_b(ids, act_blk, 0, (bool64){0}, 1, 0);
                ids = v_i32_mov_vb(ids, 0, neg_one, ok, 0);
                v_i32_st_tnsr_partial((int5){c, b, 0, 0, 0}, cand_blks, ids, cand_k - c - 1, 0);
            }
            continue;
        }

        // act_blk > cand_k: load coarse scores into hs1t_s_vlm[0..nvec128-1] as BF16 short128
        const int eff_blk = (act_blk > 8192) ? 8192 : act_blk;
        const int nvec128 = (eff_blk + 127) >> 7;
        const int recent_lo = eff_blk - 4;

        for (int v = 0; v < nvec128; ++v) {
            const int off0 = v << 7;
            const int off1 = off0 + 64;
            float64 s0 = v_f32_ld_tnsr_b((int5){off0, b, 0, 0, 0}, coarse_scores, SW_L0CS);
            float64 s1 = (off1 < eff_blk)
                ? v_f32_ld_tnsr_b((int5){off1, b, 0, 0, 0}, coarse_scores, SW_L0CS)
                : neg1_f;
            int64 id0 = lane_i + off0;
            int64 id1 = lane_i + off1;
            bool64 ok0 = v_i32_cmp_less_b(id0, eff_blk, 0, (bool64){0}, 1, 0);
            bool64 ok1 = v_i32_cmp_less_b(id1, eff_blk, 0, (bool64){0}, 1, 0);

            // Clamp valid scores to [+0.0f, 32768.0f], normalizing -0.0f -> +0.0f
            s0 = v_f32_min_b(v_f32_max_b(s0, zero_f, 0, s0, 1, 0), cap_f, 0, s0, 1, 0);
            s1 = v_f32_min_b(v_f32_max_b(s1, zero_f, 0, s1, 1, 0), cap_f, 0, s1, 1, 0);
            s0 = v_f32_mov_vb(zero_f, 0, s0, v_f32_cmp_eq_b(s0, zero_f, 0, (bool64){0}, 1, 0), 0);
            s1 = v_f32_mov_vb(zero_f, 0, s1, v_f32_cmp_eq_b(s1, zero_f, 0, (bool64){0}, 1, 0), 0);
            s0 = v_f32_mov_vb(s0, 0, neg1_f, ok0, 0);
            s1 = v_f32_mov_vb(s1, 0, neg1_f, ok1, 0);

            // Pin sink (blk == 0) and recency tail (eff_blk - 4 <= blk < eff_blk) to 65024.0f
            bool64 is_sink0 = v_i32_cmp_eq_b(id0, 0, 0, (bool64){0}, 1, 0);
            bool64 is_rec0  = v_i32_cmp_geq_b(id0, recent_lo, 0, (bool64){0}, 1, 0) & ok0;
            bool64 is_rec1  = v_i32_cmp_geq_b(id1, recent_lo, 0, (bool64){0}, 1, 0) & ok1;
            s0 = v_f32_mov_vb(pin_f, 0, s0, is_sink0, 0);
            s0 = v_f32_mov_vb(pin_f, 0, s0, is_rec0,  0);
            s1 = v_f32_mov_vb(pin_f, 0, s1, is_rec1,  0);

            // Non-linear pack: s0 -> even lanes (0,2..126), s1 -> odd lanes (1,3..127)
            bfloat128 bf = v_convert_f32_to_bf16_all_b((float128){s0, s1}, SW_RHNE, (bfloat128){0}, 1, 0);
            hs1t_s_vlm[v] = (short128)bf;
        }

        // 5-pass 128-lane VLM BF16 3-bit radix for target K = cand_k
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
                short128 sv = hs1t_s_vlm[v];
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
            thresh_v = v_i32_mov_vb(c1_32, 0, thresh_v, v_i32_cmp_geq_b(r1, cand_k, 0, (bool64){0}, 1, 0), 0);
            thresh_v = v_i32_mov_vb(c2_32, 0, thresh_v, v_i32_cmp_geq_b(r2, cand_k, 0, (bool64){0}, 1, 0), 0);
            thresh_v = v_i32_mov_vb(c3_32, 0, thresh_v, v_i32_cmp_geq_b(r3, cand_k, 0, (bool64){0}, 1, 0), 0);
            thresh_v = v_i32_mov_vb(c4_32, 0, thresh_v, v_i32_cmp_geq_b(r4, cand_k, 0, (bool64){0}, 1, 0), 0);
            thresh_v = v_i32_mov_vb(c5_32, 0, thresh_v, v_i32_cmp_geq_b(r5, cand_k, 0, (bool64){0}, 1, 0), 0);
            thresh_v = v_i32_mov_vb(c6_32, 0, thresh_v, v_i32_cmp_geq_b(r6, cand_k, 0, (bool64){0}, 1, 0), 0);
            thresh_v = v_i32_mov_vb(c7_32, 0, thresh_v, v_i32_cmp_geq_b(r7, cand_k, 0, (bool64){0}, 1, 0), 0);
        }

        // Exact-cand_k compaction via hardware ST_TNSR_SQZ: strict-gt first, then prefix-summed eq.
        // Non-linear unpack v_convert_i16_to_i32_all_b(0) restores s0 -> v1 (off0) and s1 -> v2 (off1)!
        const int64 v_thr = thresh_v;
        reset_sqz_cntr((char)0, 0);
        int64 gt_cnt = (int64)0;
        for (int v = 0; v < nvec128; ++v) {
            const int off0 = v << 7;
            const int off1 = off0 + 64;
            int128 s32 = v_convert_i16_to_i32_all_b(hs1t_s_vlm[v], 0, (int128){0}, 1, 0);
            int64 g0 = lane_i + off0;
            int64 g1 = lane_i + off1;
            bool64 gt0 = v_i32_cmp_grt_b(s32.v1, v_thr, 0, (bool64){0}, 1, 0);
            bool64 gt1 = v_i32_cmp_grt_b(s32.v2, v_thr, 0, (bool64){0}, 1, 0);
            gt_cnt = v_i32_add_vb(gt_cnt, 1, 0, gt_cnt, gt0, 0);
            gt_cnt = v_i32_add_vb(gt_cnt, 1, 0, gt_cnt, gt1, 0);
            v_i32_st_tnsr_sqz((int5){0, b, 0, 0, 0}, cand_blks, (char)0, g0, 0, from_bool64(gt0), 0);
            v_i32_st_tnsr_sqz((int5){0, b, 0, 0, 0}, cand_blks, (char)0, g1, 0, from_bool64(gt1), 0);
        }

        int64 rem_vec = (int64)cand_k - v_i32_reduce_nolut_add(gt_cnt);
        const int target_bytes = cand_k << 2;
        for (int v = 0; v < nvec128; ++v) {
            if (s_i32_mov_sqz_lo(0) >= target_bytes) break;
            const int off0 = v << 7;
            const int off1 = off0 + 64;
            int128 s32 = v_convert_i16_to_i32_all_b(hs1t_s_vlm[v], 0, (int128){0}, 1, 0);

            int64 g0 = lane_i + off0;
            bool64 eq0 = v_i32_cmp_eq_b(s32.v1, v_thr, 0, (bool64){0}, 1, 0);
            int64 ones0 = v_i32_mov_vb(1, 0, 0, eq0, 0);
            int64 ps0 = hs1t_prefix_sum_64(ones0, lane_u, l8, l16, m1, m2, m4, m7);
            bool64 tk0 = v_i32_cmp_leq_vb(ps0, rem_vec, 0, (bool64){0}, eq0, 0);
            v_i32_st_tnsr_sqz((int5){0, b, 0, 0, 0}, cand_blks, (char)0, g0, 0, from_bool64(tk0), 0);
            rem_vec = rem_vec - v_i32_reduce_nolut_add(ones0);

            if (s_i32_mov_sqz_lo(0) >= target_bytes) break;
            int64 g1 = lane_i + off1;
            bool64 eq1 = v_i32_cmp_eq_b(s32.v2, v_thr, 0, (bool64){0}, 1, 0);
            int64 ones1 = v_i32_mov_vb(1, 0, 0, eq1, 0);
            int64 ps1 = hs1t_prefix_sum_64(ones1, lane_u, l8, l16, m1, m2, m4, m7);
            bool64 tk1 = v_i32_cmp_leq_vb(ps1, rem_vec, 0, (bool64){0}, eq1, 0);
            v_i32_st_tnsr_sqz((int5){0, b, 0, 0, 0}, cand_blks, (char)0, g1, 0, from_bool64(tk1), 0);
            rem_vec = rem_vec - v_i32_reduce_nolut_add(ones1);
        }
        v_i32_st_tnsr_sqz((int5){0, b, 0, 0, 0}, cand_blks, (char)0, (int64)0, SW_FLUSH, (bool256){0}, 0);
        cache_flush(0, 1, 0);
    }
}
