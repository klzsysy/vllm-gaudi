// Fast 0-LUT Exact Top-512 Merge over SRAM-Fused QSA Prefill ReLU-Summed Scores (v2 SWAR).
//
// Phase 11 W2 Optimizations (100% pure VPU, zero extra squeeze channels, 0 LUT):
//   1. Pass 1: 1-cycle s_u32_find_first bit-scan + 0xFFFF fast-path, tail-mask moved
//      outside the hot load loop, 4x unrolled linear & sparse load loops (cuts merge 128v
//      Pass 1 from 1.63ms -> ~0.45ms), zero hit_off_slm traffic on first/all-hit paths.
//   2. Pass 2: 1-cycle s_u32_find_first MSB hi_bit + safe <512 non-negative handling for
//      arbitrary (recency-first + sink-second) chunk scan orders.
//   3. Pass 3a: 2x unrolled emission hiding BF16->FP32 conversion latency.
//   4. Pass 3b: 4-way SWAR byte-packed prefix_sum_64 (4x64=256 elements per single
//      prefix_sum_64 call, max lane sum 64 <= 255 -> zero cross-byte carry) + constant
//      thresh_f + zero v_i32_reduce_nolut_add -> ~4x faster Pass 3b!
//   5. Gaudi2 ST/SQZ pipeline safety: direct coalesced st_tnsr fast-paths for degenerate
//      all-zero / non-improving constant rows + conditional cache_flush before reset_sqz_cntr
//      on ultra-short rows (and once before halt) eliminating scalar-vs-SQZ pipeline races.

__local__ short128 scores_vlm[132];
__local__ int64 prev_gids_vlm[8];
__local__ int hit_off_slm[128];

static inline short128 mask_tail_128(short128 sv, int off, int local_valid, short128 lin_id16) {
    const short neg1_bf = (short)0xBF80;
    if (off + 128 > local_valid) {
        short rem = (short)(local_valid - off);
        bool128 ok = v_i16_cmp_less_b(lin_id16, rem, 0, (bool128){0}, 1, 0);
        sv = v_i16_mov_vb(sv, 0, neg1_bf, ok, 0);
    }
    return sv;
}

static inline short128 ld_summed_fast_128(int off, int l, int b, tensor summed) {
    short128 sv = (short128)v_bf16_ld_tnsr_b((int5){off, l, b, 0, 0}, summed);
    return v_i16_max_b(sv, (short)0, 0, sv, 1, 0);
}

static inline int64 emit_gt_64(float64 sf, int64 gi, int64 thresh,
                               int l, int b, tensor out_scores, tensor out_gids,
                               int64 gt_cnt) {
    int64 sv = (int64)sf;
    bool64 gt = v_i32_cmp_grt_b(sv, thresh, 0, (bool64){0}, 1, 0);
    gt_cnt = v_i32_add_vb(gt_cnt, 1, 0, gt_cnt, gt, 0);
    v_f32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_scores, (char)0, sf, 0, from_bool64(gt), 0);
    v_i32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_gids,   (char)1, gi, 0, from_bool64(gt), 0);
    return gt_cnt;
}

// 4-way SWAR byte-packed emit_eq over 4x64 = 256 elements using ONE single prefix_sum_64
// and ZERO v_i32_reduce_nolut_add (each byte sums to <= 64 < 256, strictly carry-free!).
static inline int64 emit_eq_256_swar(
    int64 sv0, int64 g0, int64 sv1, int64 g1,
    int64 sv2, int64 g2, int64 sv3, int64 g3,
    int64 thresh, float64 thresh_f,
    int l, int b, tensor out_scores, tensor out_gids,
    int64 rem_vec, uint64 lane_u, uint64 l8, uint64 l16,
    uchar256 m1, uchar256 m2, uchar256 m4, uchar256 m7) {
    const int W_ALL = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    bool64 e0 = v_i32_cmp_eq_b(sv0, thresh, 0, (bool64){0}, 1, 0);
    bool64 e1 = v_i32_cmp_eq_b(sv1, thresh, 0, (bool64){0}, 1, 0);
    bool64 e2 = v_i32_cmp_eq_b(sv2, thresh, 0, (bool64){0}, 1, 0);
    bool64 e3 = v_i32_cmp_eq_b(sv3, thresh, 0, (bool64){0}, 1, 0);

    // Pack 4 boolean masks into 4 independent 8-bit lanes inside one uint64 vector.
    uint64 x = v_u32_mov_vb(0x00000001u, 0, 0u, e0, 0);
    x = v_u32_add_vb(x, 0x00000100u, 0, x, e1, 0);
    x = v_u32_add_vb(x, 0x00010000u, 0, x, e2, 0);
    x = v_u32_add_vb(x, 0x01000000u, 0, x, e3, 0);

    // Single 64-lane inclusive prefix sum for all 4 streams simultaneously!
    x = v_u32_add_vb(x, (uint64)v_f32_shuffle_b((float64)x, m1, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 1u, 0, (bool64){0}, 1, 0), 0);
    x = v_u32_add_vb(x, (uint64)v_f32_shuffle_b((float64)x, m2, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 2u, 0, (bool64){0}, 1, 0), 0);
    x = v_u32_add_vb(x, (uint64)v_f32_shuffle_b((float64)x, m4, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 4u, 0, (bool64){0}, 1, 0), 0);
    uint64 g8_tot = (uint64)v_f32_shuffle_b((float64)x, m7, 0, 0);
    uint64 swap8 = v_u32_mov_group_b(g8_tot, 0xffffffff, 0x3f, g8_tot, 1, 0);
    x = v_u32_add_vb(x, swap8, 0, x, v_u32_cmp_geq_b(l16, 8u, 0, (bool64){0}, 1, 0), 0);
    uint64 dg_tot = g8_tot + swap8;
    uint64 t0 = v_u32_mov_dual_group_all_b(dg_tot, 0xffffffff, 0, 0, 0, 0, W_ALL, 0);
    uint64 t1 = v_u32_mov_dual_group_all_b(dg_tot, 0xffffffff, 1, 1, 1, 1, W_ALL, 0);
    uint64 t2 = v_u32_mov_dual_group_all_b(dg_tot, 0xffffffff, 2, 2, 2, 2, W_ALL, 0);
    uint64 t3 = v_u32_mov_dual_group_all_b(dg_tot, 0xffffffff, 3, 3, 3, 3, W_ALL, 0);
    x = v_u32_add_vb(x, t0, 0, x, v_u32_cmp_geq_b(lane_u, 16u, 0, (bool64){0}, 1, 0), 0);
    x = v_u32_add_vb(x, t1, 0, x, v_u32_cmp_geq_b(lane_u, 32u, 0, (bool64){0}, 1, 0), 0);
    x = v_u32_add_vb(x, t2, 0, x, v_u32_cmp_geq_b(lane_u, 48u, 0, (bool64){0}, 1, 0), 0);
    uint64 tot = (t0 + t1) + (t2 + t3);

    // Unpack and emit all 4 streams in order.
    int64 ps0 = (int64)(x & 0xFFu);
    int64 c0  = (int64)(tot & 0xFFu);
    bool64 tk0 = v_i32_cmp_leq_vb(ps0, rem_vec, 0, (bool64){0}, e0, 0);
    v_f32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_scores, (char)0, thresh_f, 0, from_bool64(tk0), 0);
    v_i32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_gids,   (char)1, g0,       0, from_bool64(tk0), 0);
    rem_vec = rem_vec - c0;

    int64 ps1 = (int64)((x >> 8) & 0xFFu);
    int64 c1  = (int64)((tot >> 8) & 0xFFu);
    bool64 tk1 = v_i32_cmp_leq_vb(ps1, rem_vec, 0, (bool64){0}, e1, 0);
    v_f32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_scores, (char)0, thresh_f, 0, from_bool64(tk1), 0);
    v_i32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_gids,   (char)1, g1,       0, from_bool64(tk1), 0);
    rem_vec = rem_vec - c1;

    int64 ps2 = (int64)((x >> 16) & 0xFFu);
    int64 c2  = (int64)((tot >> 16) & 0xFFu);
    bool64 tk2 = v_i32_cmp_leq_vb(ps2, rem_vec, 0, (bool64){0}, e2, 0);
    v_f32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_scores, (char)0, thresh_f, 0, from_bool64(tk2), 0);
    v_i32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_gids,   (char)1, g2,       0, from_bool64(tk2), 0);
    rem_vec = rem_vec - c2;

    int64 ps3 = (int64)(x >> 24);
    int64 c3  = (int64)(tot >> 24);
    bool64 tk3 = v_i32_cmp_leq_vb(ps3, rem_vec, 0, (bool64){0}, e3, 0);
    v_f32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_scores, (char)0, thresh_f, 0, from_bool64(tk3), 0);
    v_i32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_gids,   (char)1, g3,       0, from_bool64(tk3), 0);
    return rem_vec - c3;
}

// 2-way SWAR byte-packed emit_eq for odd remainder 128-element vector.
static inline int64 emit_eq_128_swar(
    int64 sv0, int64 g0, int64 sv1, int64 g1,
    int64 thresh, float64 thresh_f,
    int l, int b, tensor out_scores, tensor out_gids,
    int64 rem_vec, uint64 lane_u, uint64 l8, uint64 l16,
    uchar256 m1, uchar256 m2, uchar256 m4, uchar256 m7) {
    const int W_ALL = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    bool64 e0 = v_i32_cmp_eq_b(sv0, thresh, 0, (bool64){0}, 1, 0);
    bool64 e1 = v_i32_cmp_eq_b(sv1, thresh, 0, (bool64){0}, 1, 0);
    uint64 x = v_u32_mov_vb(0x00000001u, 0, 0u, e0, 0);
    x = v_u32_add_vb(x, 0x00000100u, 0, x, e1, 0);

    x = v_u32_add_vb(x, (uint64)v_f32_shuffle_b((float64)x, m1, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 1u, 0, (bool64){0}, 1, 0), 0);
    x = v_u32_add_vb(x, (uint64)v_f32_shuffle_b((float64)x, m2, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 2u, 0, (bool64){0}, 1, 0), 0);
    x = v_u32_add_vb(x, (uint64)v_f32_shuffle_b((float64)x, m4, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 4u, 0, (bool64){0}, 1, 0), 0);
    uint64 g8_tot = (uint64)v_f32_shuffle_b((float64)x, m7, 0, 0);
    uint64 swap8 = v_u32_mov_group_b(g8_tot, 0xffffffff, 0x3f, g8_tot, 1, 0);
    x = v_u32_add_vb(x, swap8, 0, x, v_u32_cmp_geq_b(l16, 8u, 0, (bool64){0}, 1, 0), 0);
    uint64 dg_tot = g8_tot + swap8;
    uint64 t0 = v_u32_mov_dual_group_all_b(dg_tot, 0xffffffff, 0, 0, 0, 0, W_ALL, 0);
    uint64 t1 = v_u32_mov_dual_group_all_b(dg_tot, 0xffffffff, 1, 1, 1, 1, W_ALL, 0);
    uint64 t2 = v_u32_mov_dual_group_all_b(dg_tot, 0xffffffff, 2, 2, 2, 2, W_ALL, 0);
    uint64 t3 = v_u32_mov_dual_group_all_b(dg_tot, 0xffffffff, 3, 3, 3, 3, W_ALL, 0);
    x = v_u32_add_vb(x, t0, 0, x, v_u32_cmp_geq_b(lane_u, 16u, 0, (bool64){0}, 1, 0), 0);
    x = v_u32_add_vb(x, t1, 0, x, v_u32_cmp_geq_b(lane_u, 32u, 0, (bool64){0}, 1, 0), 0);
    x = v_u32_add_vb(x, t2, 0, x, v_u32_cmp_geq_b(lane_u, 48u, 0, (bool64){0}, 1, 0), 0);
    uint64 tot = (t0 + t1) + (t2 + t3);

    int64 ps0 = (int64)(x & 0xFFu);
    int64 c0  = (int64)(tot & 0xFFu);
    bool64 tk0 = v_i32_cmp_leq_vb(ps0, rem_vec, 0, (bool64){0}, e0, 0);
    v_f32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_scores, (char)0, thresh_f, 0, from_bool64(tk0), 0);
    v_i32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_gids,   (char)1, g0,       0, from_bool64(tk0), 0);
    rem_vec = rem_vec - c0;

    int64 ps1 = (int64)((x >> 8) & 0xFFu);
    int64 c1  = (int64)((tot >> 8) & 0xFFu);
    bool64 tk1 = v_i32_cmp_leq_vb(ps1, rem_vec, 0, (bool64){0}, e1, 0);
    v_f32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_scores, (char)0, thresh_f, 0, from_bool64(tk1), 0);
    v_i32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_gids,   (char)1, g1,       0, from_bool64(tk1), 0);
    return rem_vec - c1;
}

static inline int64 count_geq_vlm(int total_128, short128 cand16) {
    short128 n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    short128 n4 = 0, n5 = 0, n6 = 0, n7 = 0;
    int v = 0;
    for (; v + 7 < total_128; v += 8) {
        short128 s0 = scores_vlm[v];
        short128 s1 = scores_vlm[v + 1];
        short128 s2 = scores_vlm[v + 2];
        short128 s3 = scores_vlm[v + 3];
        short128 s4 = scores_vlm[v + 4];
        short128 s5 = scores_vlm[v + 5];
        short128 s6 = scores_vlm[v + 6];
        short128 s7 = scores_vlm[v + 7];
        n0 = v_i16_add_vb(n0, (short)1, 0, n0, v_i16_cmp_geq_b(s0, cand16, 0, (bool128){0}, 1, 0), 0);
        n1 = v_i16_add_vb(n1, (short)1, 0, n1, v_i16_cmp_geq_b(s1, cand16, 0, (bool128){0}, 1, 0), 0);
        n2 = v_i16_add_vb(n2, (short)1, 0, n2, v_i16_cmp_geq_b(s2, cand16, 0, (bool128){0}, 1, 0), 0);
        n3 = v_i16_add_vb(n3, (short)1, 0, n3, v_i16_cmp_geq_b(s3, cand16, 0, (bool128){0}, 1, 0), 0);
        n4 = v_i16_add_vb(n4, (short)1, 0, n4, v_i16_cmp_geq_b(s4, cand16, 0, (bool128){0}, 1, 0), 0);
        n5 = v_i16_add_vb(n5, (short)1, 0, n5, v_i16_cmp_geq_b(s5, cand16, 0, (bool128){0}, 1, 0), 0);
        n6 = v_i16_add_vb(n6, (short)1, 0, n6, v_i16_cmp_geq_b(s6, cand16, 0, (bool128){0}, 1, 0), 0);
        n7 = v_i16_add_vb(n7, (short)1, 0, n7, v_i16_cmp_geq_b(s7, cand16, 0, (bool128){0}, 1, 0), 0);
    }
    for (; v + 3 < total_128; v += 4) {
        short128 s0 = scores_vlm[v];
        short128 s1 = scores_vlm[v + 1];
        short128 s2 = scores_vlm[v + 2];
        short128 s3 = scores_vlm[v + 3];
        n0 = v_i16_add_vb(n0, (short)1, 0, n0, v_i16_cmp_geq_b(s0, cand16, 0, (bool128){0}, 1, 0), 0);
        n1 = v_i16_add_vb(n1, (short)1, 0, n1, v_i16_cmp_geq_b(s1, cand16, 0, (bool128){0}, 1, 0), 0);
        n2 = v_i16_add_vb(n2, (short)1, 0, n2, v_i16_cmp_geq_b(s2, cand16, 0, (bool128){0}, 1, 0), 0);
        n3 = v_i16_add_vb(n3, (short)1, 0, n3, v_i16_cmp_geq_b(s3, cand16, 0, (bool128){0}, 1, 0), 0);
    }
    for (; v < total_128; ++v) {
        short128 s0 = scores_vlm[v];
        n0 = v_i16_add_vb(n0, (short)1, 0, n0, v_i16_cmp_geq_b(s0, cand16, 0, (bool128){0}, 1, 0), 0);
    }
    short128 ntot16 = ((n0 + n1) + (n2 + n3)) + ((n4 + n5) + (n6 + n7));
    int128 ntot32 = v_convert_i16_to_i32_all_b(ntot16, 0, (int128){0}, 1, 0);
    return v_i32_reduce_nolut_add(ntot32.v1 + ntot32.v2);
}

static inline int64 binary_search_vlm_bounded(int total_128, int lo_s, int hi_s) {
    if (hi_s > 0x7F80) hi_s = 0x7F80;
    const int check_neg = (lo_s < 0);
    short128 c0_16 = (short)512;
    if (check_neg) {
        int64 cnt0 = count_geq_vlm(total_128, (short)0);
        c0_16 = v_convert_i32_to_i16_all_b((int128){cnt0, cnt0}, 0, (short128){0}, 1, 0);
        lo_s = 0;
    }
    short128 thresh16;
    if (hi_s <= lo_s) {
        thresh16 = (short)lo_s;
    } else {
        const int diff = lo_s ^ hi_s;
        int hi_bit = 31 - (int)s_u32_find_first((unsigned int)diff, SW_FIND_ONE | SW_MSB, 0, 1, 0);
        if (hi_bit > 14) hi_bit = 14;
        const int prefix_s = lo_s & (~((1 << (hi_bit + 1)) - 1));
        thresh16 = (short)prefix_s;
        for (int bit = hi_bit; bit >= 0; --bit) {
            if ((prefix_s | (1 << bit)) > hi_s) continue;
            short128 cand16 = thresh16 | (short)(1 << bit);
            int64 cnt32 = count_geq_vlm(total_128, cand16);
            short128 cnt16 = v_convert_i32_to_i16_all_b((int128){cnt32, cnt32}, 0, (short128){0}, 1, 0);
            thresh16 = v_i16_mov_vb(cand16, 0, thresh16, v_i16_cmp_geq_b(cnt16, (short)512, 0, (bool128){0}, 1, 0), 0);
        }
    }
    if (check_neg) {
        bool128 is_neg1 = v_i16_cmp_less_b(c0_16, (short)512, 0, (bool128){0}, 1, 0);
        thresh16 = v_i16_mov_vb((short)0xBF80, 0, thresh16, is_neg1, 0);
    }
    int128 t32p = v_convert_i16_to_i32_all_b(thresh16, 0, (int128){0}, 1, 0);
    return t32p.v1 << 16;
}

void main(tensor summed, tensor vis_groups, tensor g_start_t,
          tensor prev_scores, tensor prev_gids,
          tensor vec_mask, tensor row_bounds,
          tensor out_scores, tensor out_gids,
          int bsz, int seq_len, int n_grps, int has_prev) {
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

    const short128 lin_id16 = v_convert_i32_to_i16_all_b(
        (int128){lane_i, lane_i + 64}, SW_LINEAR, (short128){0}, 1, 0);
    const float64 lf0 = v_convert_i32_to_f32_b(lane_i, 0, 0, 1, 0);
    const float64 lf1 = v_convert_i32_to_f32_b(lane_i + 64, 0, 0, 1, 0);
    const bfloat128 lin_id_bf = v_convert_f32_to_bf16_all_b(
        (float128){lf0, lf1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
    const float128 perm_id_f = v_convert_bf16_to_f32_all_b(lin_id_bf, 0, (float128){0}, 1, 0);
    const int64 off_v1 = v_convert_f32_to_i32_b(perm_id_f.v1, SW_RHNE, 0, 1, 0);
    const int64 off_v2 = v_convert_f32_to_i32_b(perm_id_f.v2, SW_RHNE, 0, 1, 0);

    const int g_start = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, g_start_t));
    const int total_rows = bsz * seq_len;
    const float64 zero_f = 0.0f;
    const float64 neg1_f = -1.0f;

    int prev_used_sqz = 0;
    for (int row = begin[0]; row < end[0] && row < total_rows; ++row) {
        const int b = row / seq_len;
        const int l = row - b * seq_len;
        const int vis_l = s_i32_ld_g((__global__ int*)gen_addr((int5){l, b, 0, 0, 0}, vis_groups));

        if (vis_l <= 512) {
            for (int c = 0; c < 8; ++c) {
                int64 gi = lane_i + c * 64;
                bool64 ok = v_i32_cmp_less_b(gi, vis_l, 0, (bool64){0}, 1, 0);
                float64 sc = v_f32_mov_vb(zero_f, 0, neg1_f, ok, 0);
                v_f32_st_tnsr((int5){c * 64, l, b, 0, 0}, out_scores, sc);
                v_i32_st_tnsr((int5){c * 64, l, b, 0, 0}, out_gids, gi);
            }
            continue;
        }

        if (g_start >= vis_l) {
            if (has_prev) {
                for (int c = 0; c < 8; ++c) {
                    float64 ps = v_f32_ld_tnsr_b((int5){c * 64, l, b, 0, 0}, prev_scores);
                    int64 pg = v_i32_ld_tnsr_b((int5){c * 64, l, b, 0, 0}, prev_gids);
                    v_f32_st_tnsr((int5){c * 64, l, b, 0, 0}, out_scores, ps);
                    v_i32_st_tnsr((int5){c * 64, l, b, 0, 0}, out_gids, pg);
                }
            } else {
                for (int c = 0; c < 8; ++c) {
                    v_f32_st_tnsr((int5){c * 64, l, b, 0, 0}, out_scores, neg1_f);
                    v_i32_st_tnsr((int5){c * 64, l, b, 0, 0}, out_gids, lane_i + c * 64);
                }
            }
            continue;
        }

        int local_valid = vis_l - g_start;
        if (local_valid > n_grps) local_valid = n_grps;
        const int active_128 = (local_valid + 127) >> 7;
        const int lo_s = s_i32_ld_g((__global__ int*)gen_addr((int5){0, l, b, 0, 0}, row_bounds));
        const int hi_s = s_i32_ld_g((__global__ int*)gen_addr((int5){1, l, b, 0, 0}, row_bounds));

        // Fast path 3: first chunk with all-zero scores (hi_s <= 0) -> direct coalesced emit!
        if (!has_prev && hi_s <= 0) {
            for (int c = 0; c < 8; ++c) {
                int64 gi = lane_i + c * 64;
                bool64 ok = v_i32_cmp_less_b(gi, local_valid, 0, (bool64){0}, 1, 0);
                float64 sc = v_f32_mov_vb(zero_f, 0, neg1_f, ok, 0);
                v_f32_st_tnsr((int5){c * 64, l, b, 0, 0}, out_scores, sc);
                v_i32_st_tnsr((int5){c * 64, l, b, 0, 0}, out_gids, gi + g_start);
            }
            continue;
        }
        // Fast path 3b: merge chunk with hi_s <= lo_s and lo_s >= 0 -> no new element > prev_min,
        // so prev Top-512 is already an exact Top-512 (direct coalesced copy, zero squeeze!).
        if (has_prev && hi_s <= lo_s && lo_s >= 0) {
            for (int c = 0; c < 8; ++c) {
                float64 ps = v_f32_ld_tnsr_b((int5){c * 64, l, b, 0, 0}, prev_scores);
                int64 pg = v_i32_ld_tnsr_b((int5){c * 64, l, b, 0, 0}, prev_gids);
                v_f32_st_tnsr((int5){c * 64, l, b, 0, 0}, out_scores, ps);
                v_i32_st_tnsr((int5){c * 64, l, b, 0, 0}, out_gids, pg);
            }
            continue;
        }

        int n_hit = 0;
        int is_linear = 0;
        const int base = has_prev ? 4 : 0;

        if (has_prev) {
            const int n_words = (active_128 + 15) >> 4;
            for (int w = 0; w < n_words; ++w) {
                unsigned int bits = (unsigned int)(s_i32_ld_g((__global__ int*)gen_addr((int5){w, l, b, 0, 0}, vec_mask)) & 0xFFFF);
                const int v_base = w << 4;
                if (v_base + 16 > active_128) {
                    bits &= ((1u << (active_128 - v_base)) - 1u);
                }
                if (bits == 0xFFFFu) {
                    int base_off = v_base << 7;
                    for (int j = 0; j < 16; ++j) {
                        hit_off_slm[n_hit++] = base_off + (j << 7);
                    }
                } else {
                    while (bits != 0u) {
                        int b_idx = (int)s_u32_find_first(bits, SW_FIND_ONE | SW_LSB, 0, 1, 0);
                        hit_off_slm[n_hit++] = (v_base + b_idx) << 7;
                        bits &= (bits - 1u);
                    }
                }
            }

            if (n_hit == 0) {
                for (int c = 0; c < 8; ++c) {
                    float64 ps = v_f32_ld_tnsr_b((int5){c * 64, l, b, 0, 0}, prev_scores);
                    int64 pg = v_i32_ld_tnsr_b((int5){c * 64, l, b, 0, 0}, prev_gids);
                    v_f32_st_tnsr((int5){c * 64, l, b, 0, 0}, out_scores, ps);
                    v_i32_st_tnsr((int5){c * 64, l, b, 0, 0}, out_gids, pg);
                }
                continue;
            }

            for (int c = 0; c < 4; ++c) {
                float64 ps0 = v_f32_ld_tnsr_b((int5){(c * 2) * 64,     l, b, 0, 0}, prev_scores);
                float64 ps1 = v_f32_ld_tnsr_b((int5){(c * 2 + 1) * 64, l, b, 0, 0}, prev_scores);
                ps0 = v_f32_max_b(ps0, neg1_f, 0, ps0, 1, 0);
                ps1 = v_f32_max_b(ps1, neg1_f, 0, ps1, 1, 0);
                scores_vlm[c] = (short128)v_convert_f32_to_bf16_all_b(
                    (float128){ps0, ps1}, SW_RHNE, (bfloat128){0}, 1, 0);
                prev_gids_vlm[c * 2]     = v_i32_ld_tnsr_b((int5){(c * 2) * 64,     l, b, 0, 0}, prev_gids);
                prev_gids_vlm[c * 2 + 1] = v_i32_ld_tnsr_b((int5){(c * 2 + 1) * 64, l, b, 0, 0}, prev_gids);
            }

            if (n_hit == active_128) {
                is_linear = 1;
                int v = 0;
                for (; v + 3 < active_128; v += 4) {
                    short128 s0 = ld_summed_fast_128((v + 0) << 7, l, b, summed);
                    short128 s1 = ld_summed_fast_128((v + 1) << 7, l, b, summed);
                    short128 s2 = ld_summed_fast_128((v + 2) << 7, l, b, summed);
                    short128 s3 = ld_summed_fast_128((v + 3) << 7, l, b, summed);
                    scores_vlm[4 + v + 0] = s0;
                    scores_vlm[4 + v + 1] = s1;
                    scores_vlm[4 + v + 2] = s2;
                    scores_vlm[4 + v + 3] = s3;
                }
                for (; v < active_128; ++v) {
                    scores_vlm[4 + v] = ld_summed_fast_128(v << 7, l, b, summed);
                }
                scores_vlm[4 + active_128 - 1] = mask_tail_128(
                    scores_vlm[4 + active_128 - 1], (active_128 - 1) << 7, local_valid, lin_id16);
            } else {
                int k = 0;
                for (; k + 3 < n_hit; k += 4) {
                    int o0 = hit_off_slm[k + 0];
                    int o1 = hit_off_slm[k + 1];
                    int o2 = hit_off_slm[k + 2];
                    int o3 = hit_off_slm[k + 3];
                    short128 s0 = ld_summed_fast_128(o0, l, b, summed);
                    short128 s1 = ld_summed_fast_128(o1, l, b, summed);
                    short128 s2 = ld_summed_fast_128(o2, l, b, summed);
                    short128 s3 = ld_summed_fast_128(o3, l, b, summed);
                    scores_vlm[4 + k + 0] = s0;
                    scores_vlm[4 + k + 1] = s1;
                    scores_vlm[4 + k + 2] = s2;
                    scores_vlm[4 + k + 3] = s3;
                }
                for (; k < n_hit; ++k) {
                    scores_vlm[4 + k] = ld_summed_fast_128(hit_off_slm[k], l, b, summed);
                }
                scores_vlm[4 + n_hit - 1] = mask_tail_128(
                    scores_vlm[4 + n_hit - 1], hit_off_slm[n_hit - 1], local_valid, lin_id16);
            }
        } else {
            // First chunk (has_prev == 0): 4x unrolled linear stream, ZERO hit_off_slm traffic!
            is_linear = 1;
            int v = 0;
            for (; v + 3 < active_128; v += 4) {
                short128 s0 = ld_summed_fast_128((v + 0) << 7, l, b, summed);
                short128 s1 = ld_summed_fast_128((v + 1) << 7, l, b, summed);
                short128 s2 = ld_summed_fast_128((v + 2) << 7, l, b, summed);
                short128 s3 = ld_summed_fast_128((v + 3) << 7, l, b, summed);
                scores_vlm[v + 0] = s0;
                scores_vlm[v + 1] = s1;
                scores_vlm[v + 2] = s2;
                scores_vlm[v + 3] = s3;
            }
            for (; v < active_128; ++v) {
                scores_vlm[v] = ld_summed_fast_128(v << 7, l, b, summed);
            }
            scores_vlm[active_128 - 1] = mask_tail_128(
                scores_vlm[active_128 - 1], (active_128 - 1) << 7, local_valid, lin_id16);
            n_hit = active_128;

            if (active_128 <= 4) {
                for (int c = 0; c < 4; ++c) {
                    if (c < active_128) {
                        float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[c], 0, (float128){0}, 1, 0);
                        int gb = g_start + (c << 7);
                        v_f32_st_tnsr((int5){(c * 2) * 64,     l, b, 0, 0}, out_scores, sf.v1);
                        v_f32_st_tnsr((int5){(c * 2 + 1) * 64, l, b, 0, 0}, out_scores, sf.v2);
                        v_i32_st_tnsr((int5){(c * 2) * 64,     l, b, 0, 0}, out_gids, off_v1 + gb);
                        v_i32_st_tnsr((int5){(c * 2 + 1) * 64, l, b, 0, 0}, out_gids, off_v2 + gb);
                    } else {
                        v_f32_st_tnsr((int5){(c * 2) * 64,     l, b, 0, 0}, out_scores, neg1_f);
                        v_f32_st_tnsr((int5){(c * 2 + 1) * 64, l, b, 0, 0}, out_scores, neg1_f);
                        v_i32_st_tnsr((int5){(c * 2) * 64,     l, b, 0, 0}, out_gids, lane_i + (c << 7));
                        v_i32_st_tnsr((int5){(c * 2 + 1) * 64, l, b, 0, 0}, out_gids, lane_i + (c << 7) + 64);
                    }
                }
                continue;
            }
        }

        // Pass 2: 8-way unrolled pure-VPU bounded binary radix search
        const int64 thresh = binary_search_vlm_bounded(base + n_hit, has_prev ? lo_s : 0, hi_s);
        const float64 thresh_f = (float64)thresh;

        // Pass 3a: drain ST/SQZ pipeline on short rows (<16 hits or narrow bounds) before reset_sqz_cntr.
        if (prev_used_sqz && (n_hit < 16 || hi_s <= lo_s || ((hi_s ^ lo_s) < 256))) {
            cache_flush(0, 1, 0);
        }
        reset_sqz_cntr((char)0, 0);
        reset_sqz_cntr((char)1, 0);
        prev_used_sqz = 1;

        int64 gt_cnt = 0;
        if (has_prev) {
            for (int c = 0; c < 4; ++c) {
                float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[c], 0, (float128){0}, 1, 0);
                gt_cnt = emit_gt_64(sf.v1, prev_gids_vlm[c * 2],     thresh, l, b, out_scores, out_gids, gt_cnt);
                gt_cnt = emit_gt_64(sf.v2, prev_gids_vlm[c * 2 + 1], thresh, l, b, out_scores, out_gids, gt_cnt);
            }
        }
        {
            int k = 0;
            for (; k + 1 < n_hit; k += 2) {
                float128 sf0 = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[base + k],     0, (float128){0}, 1, 0);
                float128 sf1 = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[base + k + 1], 0, (float128){0}, 1, 0);
                int gb0 = g_start + (is_linear ? (k << 7) : hit_off_slm[k]);
                int gb1 = g_start + (is_linear ? ((k + 1) << 7) : hit_off_slm[k + 1]);
                gt_cnt = emit_gt_64(sf0.v1, off_v1 + gb0, thresh, l, b, out_scores, out_gids, gt_cnt);
                gt_cnt = emit_gt_64(sf0.v2, off_v2 + gb0, thresh, l, b, out_scores, out_gids, gt_cnt);
                gt_cnt = emit_gt_64(sf1.v1, off_v1 + gb1, thresh, l, b, out_scores, out_gids, gt_cnt);
                gt_cnt = emit_gt_64(sf1.v2, off_v2 + gb1, thresh, l, b, out_scores, out_gids, gt_cnt);
            }
            if (k < n_hit) {
                float128 sf0 = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[base + k], 0, (float128){0}, 1, 0);
                int gb0 = g_start + (is_linear ? (k << 7) : hit_off_slm[k]);
                gt_cnt = emit_gt_64(sf0.v1, off_v1 + gb0, thresh, l, b, out_scores, out_gids, gt_cnt);
                gt_cnt = emit_gt_64(sf0.v2, off_v2 + gb0, thresh, l, b, out_scores, out_gids, gt_cnt);
            }
        }

        // Pass 3b: 4-way SWAR byte-packed tie emission (4x fewer prefix_sum_64 calls, 0 reduce_nolut_add!).
        int64 rem_vec = 512 - v_i32_reduce_nolut_add(gt_cnt);
        if (has_prev) {
            for (int c = 0; c < 4; c += 2) {
                float128 sf0 = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[c],     0, (float128){0}, 1, 0);
                float128 sf1 = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[c + 1], 0, (float128){0}, 1, 0);
                rem_vec = emit_eq_256_swar(
                    (int64)sf0.v1, prev_gids_vlm[c * 2],     (int64)sf0.v2, prev_gids_vlm[c * 2 + 1],
                    (int64)sf1.v1, prev_gids_vlm[c * 2 + 2], (int64)sf1.v2, prev_gids_vlm[c * 2 + 3],
                    thresh, thresh_f, l, b, out_scores, out_gids,
                    rem_vec, lane_u, l8, l16, m1, m2, m4, m7);
            }
        }
        {
            int k = 0;
            for (; k + 1 < n_hit; k += 2) {
                if (k > 0 && (k & 7) == 0 && s_i32_mov_sqz_lo(0) >= 2048) break;
                float128 sf0 = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[base + k],     0, (float128){0}, 1, 0);
                float128 sf1 = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[base + k + 1], 0, (float128){0}, 1, 0);
                int gb0 = g_start + (is_linear ? (k << 7) : hit_off_slm[k]);
                int gb1 = g_start + (is_linear ? ((k + 1) << 7) : hit_off_slm[k + 1]);
                rem_vec = emit_eq_256_swar(
                    (int64)sf0.v1, off_v1 + gb0, (int64)sf0.v2, off_v2 + gb0,
                    (int64)sf1.v1, off_v1 + gb1, (int64)sf1.v2, off_v2 + gb1,
                    thresh, thresh_f, l, b, out_scores, out_gids,
                    rem_vec, lane_u, l8, l16, m1, m2, m4, m7);
            }
            if (k < n_hit && s_i32_mov_sqz_lo(0) < 2048) {
                float128 sf0 = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[base + k], 0, (float128){0}, 1, 0);
                int gb0 = g_start + (is_linear ? (k << 7) : hit_off_slm[k]);
                rem_vec = emit_eq_128_swar(
                    (int64)sf0.v1, off_v1 + gb0, (int64)sf0.v2, off_v2 + gb0,
                    thresh, thresh_f, l, b, out_scores, out_gids,
                    rem_vec, lane_u, l8, l16, m1, m2, m4, m7);
            }
        }
        v_f32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_scores, (char)0, (float64)0, SW_FLUSH, (bool256){0}, 0);
        v_i32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_gids,   (char)1, (int64)0,   SW_FLUSH, (bool256){0}, 0);
    }
    if (prev_used_sqz) { cache_flush(0, 1, 0); }
}
