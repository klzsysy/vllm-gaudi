// 24-core parallel QSA Indexer Stage 2: Exact Top-512 merge over <= 12,288 candidates using
// 3-bit-per-pass radix search + exact-512 Gaudi2 hardware stream compaction (v_i32_st_tnsr_sqz + SW_FLUSH).
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   cand_scores: [total_cand, L, B] FP32   (PyTorch [B, L, nchunks * 512])
//   cand_gids:   [total_cand, L, B] INT32  (PyTorch [B, L, nchunks * 512])
//   vis_groups:  [L, B] INT32              (PyTorch [B, L])
//
// Output:
//   top_gids:    [512, L, B] INT32         (PyTorch [B, L, 512])
static inline int64 prefix_sum_64(
    int64 x, uint64 lane_u, uint64 l8, uint64 l16,
    uchar256 m1, uchar256 m2, uchar256 m4, uchar256 m7) {
    const int W_ALL = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x = v_i32_add_vb(x, (int64)v_f32_shuffle_b((float64)x, m1, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 1u, 0, (bool64){0}, 1, 0), 0);
    x = v_i32_add_vb(x, (int64)v_f32_shuffle_b((float64)x, m2, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 2u, 0, (bool64){0}, 1, 0), 0);
    x = v_i32_add_vb(x, (int64)v_f32_shuffle_b((float64)x, m4, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 4u, 0, (bool64){0}, 1, 0), 0);
    int64 g8_tot = (int64)v_f32_shuffle_b((float64)x, m7, 0, 0);
    int64 swap8 = v_i32_mov_group_b(g8_tot, 0xffffffff, 0x3f, g8_tot, 1, 0);
    x = v_i32_add_vb(x, swap8, 0, x, v_u32_cmp_geq_b(l16, 8u, 0, (bool64){0}, 1, 0), 0);
    int64 dg_tot = g8_tot + swap8;
    int64 t0 = v_i32_mov_dual_group_all_b(dg_tot, 0xffffffff, 0, 0, 0, 0, W_ALL, 0);
    int64 t1 = v_i32_mov_dual_group_all_b(dg_tot, 0xffffffff, 1, 1, 1, 1, W_ALL, 0);
    int64 t2 = v_i32_mov_dual_group_all_b(dg_tot, 0xffffffff, 2, 2, 2, 2, W_ALL, 0);
    x = v_i32_add_vb(x, t0, 0, x, v_u32_cmp_geq_b(lane_u, 16u, 0, (bool64){0}, 1, 0), 0);
    x = v_i32_add_vb(x, t1, 0, x, v_u32_cmp_geq_b(lane_u, 32u, 0, (bool64){0}, 1, 0), 0);
    x = v_i32_add_vb(x, t2, 0, x, v_u32_cmp_geq_b(lane_u, 48u, 0, (bool64){0}, 1, 0), 0);
    return x;
}

void main(tensor cand_scores, tensor cand_gids, tensor vis_groups, tensor top_gids,
          int bsz, int seq_len, int total_cand) {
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
    const int nvec = total_cand >> 6;

    for (int b = begin[1]; b < end[1] && b < bsz; ++b) {
        for (int l = begin[0]; l < end[0] && l < seq_len; ++l) {
            int vis_l = s_i32_ld_g((__global__ int*)gen_addr((int5){l, b, 0, 0, 0}, vis_groups));
            if (vis_l <= 512) {
                for (int c = 0; c < 8; ++c) {
                    v_i32_st_tnsr((int5){c * 64, l, b, 0, 0}, top_gids, lane_i + c * 64);
                }
                continue;
            }

            int64 thresh = 0;
            for (int shift = 28; shift >= 1; shift -= 3) {
                int64 c1 = thresh | (1 << shift);
                int64 c2 = thresh | (2 << shift);
                int64 c3 = thresh | (3 << shift);
                int64 c4 = thresh | (4 << shift);
                int64 c5 = thresh | (5 << shift);
                int64 c6 = thresh | (6 << shift);
                int64 c7 = thresh | (7 << shift);
                int64 n1 = 0, n2 = 0, n3 = 0, n4 = 0, n5 = 0, n6 = 0, n7 = 0;
                for (int v = 0; v < nvec; ++v) {
                    int64 sv = (int64)v_f32_ld_tnsr_b((int5){v * 64, l, b, 0, 0}, cand_scores);
                    n1 = v_i32_add_vb(n1, 1, 0, n1, v_i32_cmp_geq_b(sv, c1, 0, (bool64){0}, 1, 0), 0);
                    n2 = v_i32_add_vb(n2, 1, 0, n2, v_i32_cmp_geq_b(sv, c2, 0, (bool64){0}, 1, 0), 0);
                    n3 = v_i32_add_vb(n3, 1, 0, n3, v_i32_cmp_geq_b(sv, c3, 0, (bool64){0}, 1, 0), 0);
                    n4 = v_i32_add_vb(n4, 1, 0, n4, v_i32_cmp_geq_b(sv, c4, 0, (bool64){0}, 1, 0), 0);
                    n5 = v_i32_add_vb(n5, 1, 0, n5, v_i32_cmp_geq_b(sv, c5, 0, (bool64){0}, 1, 0), 0);
                    n6 = v_i32_add_vb(n6, 1, 0, n6, v_i32_cmp_geq_b(sv, c6, 0, (bool64){0}, 1, 0), 0);
                    n7 = v_i32_add_vb(n7, 1, 0, n7, v_i32_cmp_geq_b(sv, c7, 0, (bool64){0}, 1, 0), 0);
                }
                thresh = v_i32_mov_vb(c1, 0, thresh, v_i32_cmp_geq_b(v_i32_reduce_nolut_add(n1), 512, 0, (bool64){0}, 1, 0), 0);
                thresh = v_i32_mov_vb(c2, 0, thresh, v_i32_cmp_geq_b(v_i32_reduce_nolut_add(n2), 512, 0, (bool64){0}, 1, 0), 0);
                thresh = v_i32_mov_vb(c3, 0, thresh, v_i32_cmp_geq_b(v_i32_reduce_nolut_add(n3), 512, 0, (bool64){0}, 1, 0), 0);
                thresh = v_i32_mov_vb(c4, 0, thresh, v_i32_cmp_geq_b(v_i32_reduce_nolut_add(n4), 512, 0, (bool64){0}, 1, 0), 0);
                thresh = v_i32_mov_vb(c5, 0, thresh, v_i32_cmp_geq_b(v_i32_reduce_nolut_add(n5), 512, 0, (bool64){0}, 1, 0), 0);
                thresh = v_i32_mov_vb(c6, 0, thresh, v_i32_cmp_geq_b(v_i32_reduce_nolut_add(n6), 512, 0, (bool64){0}, 1, 0), 0);
                thresh = v_i32_mov_vb(c7, 0, thresh, v_i32_cmp_geq_b(v_i32_reduce_nolut_add(n7), 512, 0, (bool64){0}, 1, 0), 0);
            }
            {
                int64 c1 = thresh | 1;
                int64 n1 = 0;
                for (int v = 0; v < nvec; ++v) {
                    int64 sv = (int64)v_f32_ld_tnsr_b((int5){v * 64, l, b, 0, 0}, cand_scores);
                    n1 = v_i32_add_vb(n1, 1, 0, n1, v_i32_cmp_geq_b(sv, c1, 0, (bool64){0}, 1, 0), 0);
                }
                thresh = v_i32_mov_vb(c1, 0, thresh, v_i32_cmp_geq_b(v_i32_reduce_nolut_add(n1), 512, 0, (bool64){0}, 1, 0), 0);
            }

            // Exact-512 compaction: prefix-sum truncation guarantees zero OOB spill into adjacent rows!
            reset_sqz_cntr((char)0, 0);
            int64 gt_cnt = 0;
            for (int v = 0; v < nvec; ++v) {
                int64 sv = (int64)v_f32_ld_tnsr_b((int5){v * 64, l, b, 0, 0}, cand_scores);
                int64 gi = v_i32_ld_tnsr_b((int5){v * 64, l, b, 0, 0}, cand_gids);
                bool64 gt = v_i32_cmp_grt_b(sv, thresh, 0, (bool64){0}, 1, 0);
                gt_cnt = v_i32_add_vb(gt_cnt, 1, 0, gt_cnt, gt, 0);
                v_i32_st_tnsr_sqz((int5){0, l, b, 0, 0}, top_gids, (char)0, gi, 0, from_bool64(gt), 0);
            }
            int64 rem_vec = 512 - v_i32_reduce_nolut_add(gt_cnt);
            for (int v = 0; v < nvec; ++v) {
                if (s_i32_mov_sqz_lo(0) >= 2048) break;
                int64 sv = (int64)v_f32_ld_tnsr_b((int5){v * 64, l, b, 0, 0}, cand_scores);
                int64 gi = v_i32_ld_tnsr_b((int5){v * 64, l, b, 0, 0}, cand_gids);
                bool64 eq = v_i32_cmp_eq_b(sv, thresh, 0, (bool64){0}, 1, 0);
                int64 ones = v_i32_mov_vb(1, 0, 0, eq, 0);
                int64 psum = prefix_sum_64(ones, lane_u, l8, l16, m1, m2, m4, m7);
                bool64 eq_take = v_i32_cmp_leq_vb(psum, rem_vec, 0, (bool64){0}, eq, 0);
                v_i32_st_tnsr_sqz((int5){0, l, b, 0, 0}, top_gids, (char)0, gi, 0, from_bool64(eq_take), 0);
                rem_vec = rem_vec - v_i32_reduce_nolut_add(ones);
            }
            v_i32_st_tnsr_sqz((int5){0, l, b, 0, 0}, top_gids, (char)0, (int64)0, SW_FLUSH, (bool256){0}, 0);
        }
    }
}
