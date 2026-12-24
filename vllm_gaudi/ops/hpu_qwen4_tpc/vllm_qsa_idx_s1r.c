// 24-core Parallel QSA Decode Indexer Stage 1b (Chunk Radix Top-512 Compaction):
//   - Runs AFTER hardware SOF / FENCE3 guarantees all vllm_qsa_idx_s1 scratch_scores HBM
//     writes have committed (100% immune to Gaudi2 intra-kernel st_tnsr -> ld_tnsr RAW!).
//   - Reads scratch_scores with SW_L0CS (bypassing L0D cache) and compacts each chunk's
//     [g_start, g_end_l) scores into 512 exact-FP32 candidates (cand_scores, cand_gids):
//       * n_local <= 512:   direct 8-vector copy + -1e9f / -1 padding
//       * n_local <= 32768: 5-pass 128-lane VLM-resident BF16 3-bit radix using 64 KiB
//                           s_vlm[256] (covers up to 3.14M context at 24 chunks, 0-LUT!)
//       * n_local > 32768:  HBM FP32 radix fallback
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   scratch_scores: [max_blks*32, L, B] FP32     (PyTorch [B, L, max_blks*32])
//   vis_groups:     [L, B] INT32                 (PyTorch [B, L])
//
// Outputs:
//   cand_scores:    [512, num_chunks, L, B] FP32 (PyTorch [B, L, num_chunks, 512])
//   cand_gids:      [512, num_chunks, L, B] INT32

__local__ short128 s_vlm[256];  // 64 KiB VLM: up to 32,768 BF16 scores per chunk (0-LUT)

// Exact 64-lane inclusive prefix sum of int32 vector x in pure VPU registers (0-LUT).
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

// 5-pass 128-lane VLM-resident BF16 (short128) 3-bit radix Top-512 compaction (0-LUT).
// Emits EXACT FP32 scores from scratch_scores so Stage 2 remains 100% FP32-exact.
static inline void radix_topk512_vlm_bf16(
    int g_start, int g_end, int n_local, int cid, int l, int b,
    int64 lane_i, uint64 lane_u, uint64 l8, uint64 l16,
    uchar256 m1, uchar256 m2, uchar256 m4, uchar256 m7,
    tensor scratch_scores, tensor cand_scores, tensor cand_gids) {
    const int nvec128 = (n_local + 127) >> 7;
    const float64 zero_f = 0.0f;
    const float64 neg1_f = -1.0f;

    for (int v = 0; v < nvec128; ++v) {
        const int off0 = g_start + v * 128;
        const int off1 = off0 + 64;
        float64 s0 = v_f32_ld_tnsr_b((int5){off0, l, b, 0, 0}, scratch_scores, SW_L0CS);
        float64 s1 = (off1 < g_end) ? v_f32_ld_tnsr_b((int5){off1, l, b, 0, 0}, scratch_scores, SW_L0CS) : neg1_f;
        bool64 ok0 = v_i32_cmp_less_b(lane_i + off0, g_end, 0, (bool64){0}, 1, 0);
        bool64 ok1 = v_i32_cmp_less_b(lane_i + off1, g_end, 0, (bool64){0}, 1, 0);
        s0 = v_f32_mov_vb(v_f32_max_b(s0, zero_f, 0, s0, 1, 0), 0, neg1_f, ok0, 0);
        s1 = v_f32_mov_vb(v_f32_max_b(s1, zero_f, 0, s1, 1, 0), 0, neg1_f, ok1, 0);
        bfloat128 bf = v_convert_f32_to_bf16_all_b((float128){s0, s1}, SW_RHNE, (bfloat128){0}, 1, 0);
        s_vlm[v] = (short128)bf;
    }

    short128 thresh16 = (short)0;
    for (int shift = 12; shift >= 0; shift -= 3) {
        short128 c1 = thresh16 | (short)(1 << shift);
        short128 c2 = thresh16 | (short)(2 << shift);
        short128 c3 = thresh16 | (short)(3 << shift);
        short128 c4 = thresh16 | (short)(4 << shift);
        short128 c5 = thresh16 | (short)(5 << shift);
        short128 c6 = thresh16 | (short)(6 << shift);
        short128 c7 = thresh16 | (short)(7 << shift);
        short128 n1 = 0, n2 = 0, n3 = 0, n4 = 0, n5 = 0, n6 = 0, n7 = 0;
        for (int v = 0; v < nvec128; ++v) {
            short128 sv = s_vlm[v];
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
        thresh16 = v_i16_mov_vb(c1, 0, thresh16, v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){r1, r1}, 0, (short128){0}, 1, 0), (short)512, 0, (bool128){0}, 1, 0), 0);
        thresh16 = v_i16_mov_vb(c2, 0, thresh16, v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){r2, r2}, 0, (short128){0}, 1, 0), (short)512, 0, (bool128){0}, 1, 0), 0);
        thresh16 = v_i16_mov_vb(c3, 0, thresh16, v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){r3, r3}, 0, (short128){0}, 1, 0), (short)512, 0, (bool128){0}, 1, 0), 0);
        thresh16 = v_i16_mov_vb(c4, 0, thresh16, v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){r4, r4}, 0, (short128){0}, 1, 0), (short)512, 0, (bool128){0}, 1, 0), 0);
        thresh16 = v_i16_mov_vb(c5, 0, thresh16, v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){r5, r5}, 0, (short128){0}, 1, 0), (short)512, 0, (bool128){0}, 1, 0), 0);
        thresh16 = v_i16_mov_vb(c6, 0, thresh16, v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){r6, r6}, 0, (short128){0}, 1, 0), (short)512, 0, (bool128){0}, 1, 0), 0);
        thresh16 = v_i16_mov_vb(c7, 0, thresh16, v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){r7, r7}, 0, (short128){0}, 1, 0), (short)512, 0, (bool128){0}, 1, 0), 0);
    }
    int128 t32p = v_convert_i16_to_i32_all_b(thresh16, 0, (int128){0}, 1, 0);
    const int64 thresh = t32p.v1 << 16;

    reset_sqz_cntr((char)0, 0);
    reset_sqz_cntr((char)1, 0);
    int64 gt_cnt = 0;
    for (int v = 0; v < nvec128; ++v) {
        const int off0 = g_start + v * 128;
        const int off1 = off0 + 64;
        float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)s_vlm[v], 0, (float128){0}, 1, 0);
        float64 ex0 = v_f32_ld_tnsr_b((int5){off0, l, b, 0, 0}, scratch_scores, SW_L0CS);
        float64 ex1 = (off1 < g_end) ? v_f32_ld_tnsr_b((int5){off1, l, b, 0, 0}, scratch_scores, SW_L0CS) : neg1_f;
        int64 g0 = lane_i + off0;
        int64 g1 = lane_i + off1;
        bool64 gt0 = v_i32_cmp_grt_b((int64)sf.v1, thresh, 0, (bool64){0}, 1, 0);
        bool64 gt1 = v_i32_cmp_grt_b((int64)sf.v2, thresh, 0, (bool64){0}, 1, 0);
        gt_cnt = v_i32_add_vb(gt_cnt, 1, 0, gt_cnt, gt0, 0);
        gt_cnt = v_i32_add_vb(gt_cnt, 1, 0, gt_cnt, gt1, 0);
        v_i32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_gids,   (char)0, g0,  0, from_bool64(gt0), 0);
        v_f32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_scores, (char)1, ex0, 0, from_bool64(gt0), 0);
        v_i32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_gids,   (char)0, g1,  0, from_bool64(gt1), 0);
        v_f32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_scores, (char)1, ex1, 0, from_bool64(gt1), 0);
    }
    int64 rem_vec = 512 - v_i32_reduce_nolut_add(gt_cnt);
    for (int v = 0; v < nvec128; ++v) {
        if (s_i32_mov_sqz_lo(0) >= 2048) break;
        const int off0 = g_start + v * 128;
        const int off1 = off0 + 64;
        float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)s_vlm[v], 0, (float128){0}, 1, 0);
        float64 ex0 = v_f32_ld_tnsr_b((int5){off0, l, b, 0, 0}, scratch_scores, SW_L0CS);
        int64 g0 = lane_i + off0;
        bool64 eq0 = v_i32_cmp_eq_b((int64)sf.v1, thresh, 0, (bool64){0}, 1, 0);
        int64 ones0 = v_i32_mov_vb(1, 0, 0, eq0, 0);
        int64 ps0 = prefix_sum_64(ones0, lane_u, l8, l16, m1, m2, m4, m7);
        bool64 tk0 = v_i32_cmp_leq_vb(ps0, rem_vec, 0, (bool64){0}, eq0, 0);
        v_i32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_gids,   (char)0, g0,  0, from_bool64(tk0), 0);
        v_f32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_scores, (char)1, ex0, 0, from_bool64(tk0), 0);
        rem_vec = rem_vec - v_i32_reduce_nolut_add(ones0);

        if (s_i32_mov_sqz_lo(0) >= 2048) break;
        float64 ex1 = (off1 < g_end) ? v_f32_ld_tnsr_b((int5){off1, l, b, 0, 0}, scratch_scores, SW_L0CS) : neg1_f;
        int64 g1 = lane_i + off1;
        bool64 eq1 = v_i32_cmp_eq_b((int64)sf.v2, thresh, 0, (bool64){0}, 1, 0);
        int64 ones1 = v_i32_mov_vb(1, 0, 0, eq1, 0);
        int64 ps1 = prefix_sum_64(ones1, lane_u, l8, l16, m1, m2, m4, m7);
        bool64 tk1 = v_i32_cmp_leq_vb(ps1, rem_vec, 0, (bool64){0}, eq1, 0);
        v_i32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_gids,   (char)0, g1,  0, from_bool64(tk1), 0);
        v_f32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_scores, (char)1, ex1, 0, from_bool64(tk1), 0);
        rem_vec = rem_vec - v_i32_reduce_nolut_add(ones1);
    }
    v_i32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_gids,   (char)0, (int64)0,  SW_FLUSH, (bool256){0}, 0);
    v_f32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_scores, (char)1, (float64)0, SW_FLUSH, (bool256){0}, 0);
    cache_flush(0, 1, 0);
}

// Fallback HBM FP32 radix when n_local > 32768.
static inline void radix_topk512_hbm_f32(
    int g_start, int g_end, int n_local, int cid, int l, int b,
    int64 lane_i, uint64 lane_u, uint64 l8, uint64 l16,
    uchar256 m1, uchar256 m2, uchar256 m4, uchar256 m7,
    tensor scratch_scores, tensor cand_scores, tensor cand_gids) {
    const int nvec = (n_local + 63) >> 6;
    const int last_rem = n_local - (nvec - 1) * 64;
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
            int64 sv = (int64)v_f32_ld_tnsr_b((int5){g_start + v * 64, l, b, 0, 0}, scratch_scores, SW_L0CS);
            if (v == nvec - 1 && last_rem < 64) {
                bool64 oob = v_i32_cmp_geq_b(lane_i, last_rem, 0, (bool64){0}, 1, 0);
                sv = v_i32_mov_vb(-1, 0, sv, oob, 0);
            }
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
            int64 sv = (int64)v_f32_ld_tnsr_b((int5){g_start + v * 64, l, b, 0, 0}, scratch_scores, SW_L0CS);
            if (v == nvec - 1 && last_rem < 64) {
                bool64 oob = v_i32_cmp_geq_b(lane_i, last_rem, 0, (bool64){0}, 1, 0);
                sv = v_i32_mov_vb(-1, 0, sv, oob, 0);
            }
            n1 = v_i32_add_vb(n1, 1, 0, n1, v_i32_cmp_geq_b(sv, c1, 0, (bool64){0}, 1, 0), 0);
        }
        thresh = v_i32_mov_vb(c1, 0, thresh, v_i32_cmp_geq_b(v_i32_reduce_nolut_add(n1), 512, 0, (bool64){0}, 1, 0), 0);
    }
    reset_sqz_cntr((char)0, 0);
    reset_sqz_cntr((char)1, 0);
    int64 gt_cnt = 0;
    for (int v = 0; v < nvec; ++v) {
        float64 sf = v_f32_ld_tnsr_b((int5){g_start + v * 64, l, b, 0, 0}, scratch_scores, SW_L0CS);
        int64 sv = (int64)sf;
        int64 gids = lane_i + (g_start + v * 64);
        bool64 valid = v_i32_cmp_less_b(gids, g_end, 0, (bool64){0}, 1, 0);
        bool64 gt = v_i32_cmp_grt_vb(sv, thresh, 0, (bool64){0}, valid, 0);
        gt_cnt = v_i32_add_vb(gt_cnt, 1, 0, gt_cnt, gt, 0);
        v_i32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_gids,   (char)0, gids, 0, from_bool64(gt), 0);
        v_f32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_scores, (char)1, sf,   0, from_bool64(gt), 0);
    }
    int64 rem_vec = 512 - v_i32_reduce_nolut_add(gt_cnt);
    for (int v = 0; v < nvec; ++v) {
        if (s_i32_mov_sqz_lo(0) >= 2048) break;
        float64 sf = v_f32_ld_tnsr_b((int5){g_start + v * 64, l, b, 0, 0}, scratch_scores, SW_L0CS);
        int64 sv = (int64)sf;
        int64 gids = lane_i + (g_start + v * 64);
        bool64 valid = v_i32_cmp_less_b(gids, g_end, 0, (bool64){0}, 1, 0);
        bool64 eq = v_i32_cmp_eq_vb(sv, thresh, 0, (bool64){0}, valid, 0);
        int64 ones = v_i32_mov_vb(1, 0, 0, eq, 0);
        int64 psum = prefix_sum_64(ones, lane_u, l8, l16, m1, m2, m4, m7);
        bool64 eq_take = v_i32_cmp_leq_vb(psum, rem_vec, 0, (bool64){0}, eq, 0);
        v_i32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_gids,   (char)0, gids, 0, from_bool64(eq_take), 0);
        v_f32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_scores, (char)1, sf,   0, from_bool64(eq_take), 0);
        rem_vec = rem_vec - v_i32_reduce_nolut_add(ones);
    }
    v_i32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_gids,   (char)0, (int64)0,  SW_FLUSH, (bool256){0}, 0);
    v_f32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_scores, (char)1, (float64)0, SW_FLUSH, (bool256){0}, 0);
    cache_flush(0, 1, 0);
}

void main(tensor scratch_scores, tensor vis_groups,
          tensor cand_scores, tensor cand_gids,
          int bsz, int seq_len, int max_blks, int num_chunks) {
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
    const float64 neg_inf = (float64)(-1e9f);
    const int64 neg_one = (int64)(-1);

    for (int b = begin[1]; b < end[1] && b < bsz; ++b) {
        for (int l0 = 0; l0 < seq_len; l0 += 3) {
            const int lt = (seq_len - l0 < 3) ? (seq_len - l0) : 3;

            int vis_arr[3] = {0, 0, 0};
            int active_mask = 0;
            int vis_max = 0;
            for (int li = 0; li < lt; ++li) {
                int vl = s_i32_ld_g((__global__ int*)gen_addr((int5){l0 + li, b, 0, 0, 0}, vis_groups));
                if (vl > max_grps) vl = max_grps;
                vis_arr[li] = vl;
                if (vl > 512) {
                    active_mask |= (1 << li);
                    if (vl > vis_max) vis_max = vl;
                }
            }
            if (active_mask == 0) continue;

            int active_blks = (vis_max + 31) >> 5;
            if (active_blks > max_blks) active_blks = max_blks;
            int blks_per_chunk = (active_blks + num_chunks - 1) / num_chunks;
            if (blks_per_chunk < 1) blks_per_chunk = 1;

            for (int cid = begin[0]; cid < end[0] && cid < num_chunks; ++cid) {
                const int b_start = cid * blks_per_chunk;
                int b_end = b_start + blks_per_chunk;
                if (b_end > active_blks) b_end = active_blks;
                const int g_start = b_start * 32;

                for (int li = 0; li < lt; ++li) {
                    if (!(active_mask & (1 << li))) continue;
                    const int l = l0 + li;
                    int g_end_l = b_end * 32;
                    if (g_end_l > vis_arr[li]) g_end_l = vis_arr[li];
                    if (b_start >= b_end || g_start >= g_end_l) {
                        for (int c = 0; c < 8; ++c) {
                            v_f32_st_tnsr((int5){c * 64, cid, l, b, 0}, cand_scores, neg_inf);
                            v_i32_st_tnsr((int5){c * 64, cid, l, b, 0}, cand_gids, neg_one);
                        }
                        continue;
                    }
                    const int n_local = g_end_l - g_start;
                    if (n_local <= 512) {
                        for (int c = 0; c < 8; ++c) {
                            const int off = g_start + c * 64;
                            if (off < g_end_l) {
                                float64 s = v_f32_ld_tnsr_b((int5){off, l, b, 0, 0}, scratch_scores, SW_L0CS);
                                int64 gids = lane_i + off;
                                bool64 valid = v_i32_cmp_less_b(gids, g_end_l, 0, (bool64){0}, 1, 0);
                                s = v_f32_mov_vb(s, 0, neg_inf, valid, 0);
                                gids = v_i32_mov_vb(gids, 0, neg_one, valid, 0);
                                v_f32_st_tnsr((int5){c * 64, cid, l, b, 0}, cand_scores, s);
                                v_i32_st_tnsr((int5){c * 64, cid, l, b, 0}, cand_gids, gids);
                            } else {
                                v_f32_st_tnsr((int5){c * 64, cid, l, b, 0}, cand_scores, neg_inf);
                                v_i32_st_tnsr((int5){c * 64, cid, l, b, 0}, cand_gids, neg_one);
                            }
                        }
                    } else if (n_local <= 32768) {
                        radix_topk512_vlm_bf16(g_start, g_end_l, n_local, cid, l, b,
                                               lane_i, lane_u, l8, l16, m1, m2, m4, m7,
                                               scratch_scores, cand_scores, cand_gids);
                    } else {
                        radix_topk512_hbm_f32(g_start, g_end_l, n_local, cid, l, b,
                                              lane_i, lane_u, l8, l16, m1, m2, m4, m7,
                                              scratch_scores, cand_scores, cand_gids);
                    }
                }
            }
        }
    }
}
