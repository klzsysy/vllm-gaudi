// 24-core Fused Multi-Query QSA Decode Indexer Stage 1:
//   - Fuses up to 3 speculative tokens (L <= 3, e.g. MTP K=2) into ONE single HBM sweep of
//     comp_packed (3x less comp_packed HBM traffic) using 2-half q_vlm[192] (48 KiB) + packed
//     2-head partials aux_vlm[96] (24 KiB, B_TILE=16 blocks) + 3 KiB q_slm + 64 B phys_slm.
//     Total VLM = 72 KiB <= 80 KiB, strictly 0 VPU LUT instructions.
//   - 5-pass 128-lane VLM-resident BF16 (short128) 3-bit radix Top-512 reusing aux_vlm[96]
//     (zero HBM radix traffic), emitting exact FP32 scores from scratch_scores so Stage 2
//     remains 100% FP32-exact.
//
// comp_packed layout (Layout B): [num_blks_p1, 32, 128] BF16
//   For chunk c in 0..31 (dims 4c..4c+3), group g in 0..31:
//     lane 2*g + 0      = K[g, 4c+0]
//     lane 2*g + 1      = K[g, 4c+1]
//     lane 64 + 2*g + 0 = K[g, 4c+2]
//     lane 64 + 2*g + 1 = K[g, 4c+3]
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   q_idx:       [128, 4, L, B] BF16          (PyTorch [B, L, 4, 128])
//   comp_packed: [128, 32, num_blks_p1] BF16  (PyTorch [num_blocks+1, 32, 128])
//   bt:          [max_blks, B] INT32          (PyTorch [B, max_blks])
//   vis_groups:  [L, B] INT32                 (PyTorch [B, L])
//
// Outputs:
//   scratch_scores: [max_blks*32, L, B] FP32
//   cand_scores:    [512, nchunks, L, B] FP32
//   cand_gids:      [512, nchunks, L, B] INT32

__local__ bfloat128 q_vlm[192];            // 48 KiB VLM: 3 tokens * 4 heads * 16 chunks (or 1 tok * 4 * 32)
__local__ float64   aux_vlm[96];           // 24 KiB VLM: B_TILE=16 * 3 * 2 partials, reused as short128 s_vlm[96]
__local__ unsigned int q_slm[3 * 4 * 64];  // 3 KiB SLM: raw packed BF16 pairs for up to 3 tokens
__local__ int phys_slm[16];                // 64 B SLM: cached block-table physical IDs for current B_TILE

static inline float64 swap_halves_64(float64 x) {
    const int writes = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    return v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, writes, 0);
}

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

static inline float64 fold_pair_pack(float128 a0, float128 a1, bool64 hi_half) {
    float64 s0 = a0.v1 + a0.v2;
    float64 s1 = a1.v1 + a1.v2;
    s0 += swap_halves_64(s0);
    s1 += swap_halves_64(s1);
    return v_f32_mov_vb(s1, 0, s0, hi_half, 0);
}

static inline float64 finish_packed_relu_sum(float64 p01, float64 p23) {
    float64 r01 = v_f32_max_b(p01, 0.0f, 0, p01, 1, 0);
    float64 r23 = v_f32_max_b(p23, 0.0f, 0, p23, 1, 0);
    float64 s01 = r01 + swap_halves_64(r01);
    float64 s23 = r23 + swap_halves_64(r23);
    return s01 + s23;
}

static inline void load_q_slm_range(tensor q_idx, int b, int l0, int lt) {
    for (int li = 0; li < lt; ++li) {
        const int l = l0 + li;
        for (int h = 0; h < 4; ++h) {
            const int base = (li * 4 + h) * 64;
            for (int c = 0; c < 32; ++c) {
                unsigned int p01 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     h, l, b, 0}, q_idx));
                unsigned int p23 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, h, l, b, 0}, q_idx));
                q_slm[base + c * 2]     = p01;
                q_slm[base + c * 2 + 1] = p23;
            }
        }
    }
}

static inline void broadcast_q_half_from_slm(int lt, int c_half, bool64 hi_half) {
    for (int li = 0; li < lt; ++li) {
        for (int h = 0; h < 4; ++h) {
            const int s_base = (li * 4 + h) * 64 + c_half * 2;
            const int v_base = (li * 4 + h) * 16;
            for (int cl = 0; cl < 16; ++cl) {
                unsigned int p01 = q_slm[s_base + cl * 2];
                unsigned int p23 = q_slm[s_base + cl * 2 + 1];
                uint64 qv = v_u32_mov_b(p01, 0, (uint64){0}, 1, 0);
                qv = v_u32_mov_vb(p23, 0, qv, hi_half, 0);
                q_vlm[v_base + cl] = (bfloat128)qv;
            }
        }
    }
}

static inline void emit_block_score(
    float64 tot, int g_base, int local_off, int vis_l, int n_local,
    int cid, int l, int b, int64 lane_i,
    tensor scratch_scores, tensor cand_scores, tensor cand_gids) {
    int64 gids = lane_i + g_base;
    bool64 oob = v_i32_cmp_geq_b(gids, vis_l, 0, (bool64){0}, 1, 0);
    tot = v_f32_mov_vb(-1e9f, 0, tot, oob, 0);
    if (n_local <= 512) {
        gids = v_i32_mov_vb(-1, 0, gids, oob, 0);
        v_f32_st_tnsr_partial((int5){local_off, cid, l, b, 0}, cand_scores, tot, 31, 0);
        v_i32_st_tnsr_partial((int5){local_off, cid, l, b, 0}, cand_gids, gids, 31, 0);
    } else {
        v_f32_st_tnsr_partial((int5){g_base, l, b, 0, 0}, scratch_scores, tot, 31, 0);
    }
}

// 5-pass 128-lane VLM-resident BF16 (short128) 3-bit radix Top-512 compaction (0-LUT, 0 HBM radix traffic).
// Emits EXACT FP32 scores from scratch_scores so Stage 2 remains 100% FP32-exact!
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
        float64 s0 = v_f32_ld_tnsr_b((int5){off0, l, b, 0, 0}, scratch_scores);
        float64 s1 = (off1 < g_end) ? v_f32_ld_tnsr_b((int5){off1, l, b, 0, 0}, scratch_scores) : neg1_f;
        bool64 ok0 = v_i32_cmp_less_b(lane_i + off0, g_end, 0, (bool64){0}, 1, 0);
        bool64 ok1 = v_i32_cmp_less_b(lane_i + off1, g_end, 0, (bool64){0}, 1, 0);
        s0 = v_f32_mov_vb(v_f32_max_b(s0, zero_f, 0, s0, 1, 0), 0, neg1_f, ok0, 0);
        s1 = v_f32_mov_vb(v_f32_max_b(s1, zero_f, 0, s1, 1, 0), 0, neg1_f, ok1, 0);
        bfloat128 bf = v_convert_f32_to_bf16_all_b((float128){s0, s1}, SW_RHNE, (bfloat128){0}, 1, 0);
        aux_vlm[v] = (float64)bf;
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
            short128 sv = (short128)aux_vlm[v];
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
        float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)aux_vlm[v], 0, (float128){0}, 1, 0);
        float64 ex0 = v_f32_ld_tnsr_b((int5){off0, l, b, 0, 0}, scratch_scores);
        float64 ex1 = (off1 < g_end) ? v_f32_ld_tnsr_b((int5){off1, l, b, 0, 0}, scratch_scores) : neg1_f;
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
        float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)aux_vlm[v], 0, (float128){0}, 1, 0);
        float64 ex0 = v_f32_ld_tnsr_b((int5){off0, l, b, 0, 0}, scratch_scores);
        int64 g0 = lane_i + off0;
        bool64 eq0 = v_i32_cmp_eq_b((int64)sf.v1, thresh, 0, (bool64){0}, 1, 0);
        int64 ones0 = v_i32_mov_vb(1, 0, 0, eq0, 0);
        int64 ps0 = prefix_sum_64(ones0, lane_u, l8, l16, m1, m2, m4, m7);
        bool64 tk0 = v_i32_cmp_leq_vb(ps0, rem_vec, 0, (bool64){0}, eq0, 0);
        v_i32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_gids,   (char)0, g0,  0, from_bool64(tk0), 0);
        v_f32_st_tnsr_sqz((int5){0, cid, l, b, 0}, cand_scores, (char)1, ex0, 0, from_bool64(tk0), 0);
        rem_vec = rem_vec - v_i32_reduce_nolut_add(ones0);

        if (s_i32_mov_sqz_lo(0) >= 2048) break;
        float64 ex1 = (off1 < g_end) ? v_f32_ld_tnsr_b((int5){off1, l, b, 0, 0}, scratch_scores) : neg1_f;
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
}

// Fallback HBM FP32 radix when n_local > 12288.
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
            int64 sv = (int64)v_f32_ld_tnsr_b((int5){g_start + v * 64, l, b, 0, 0}, scratch_scores);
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
            int64 sv = (int64)v_f32_ld_tnsr_b((int5){g_start + v * 64, l, b, 0, 0}, scratch_scores);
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
        float64 sf = v_f32_ld_tnsr_b((int5){g_start + v * 64, l, b, 0, 0}, scratch_scores);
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
        float64 sf = v_f32_ld_tnsr_b((int5){g_start + v * 64, l, b, 0, 0}, scratch_scores);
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
}

void main(tensor q_idx, tensor comp_packed, tensor bt, tensor vis_groups,
          tensor scratch_scores, tensor cand_scores, tensor cand_gids,
          int bsz, int seq_len, int max_blks, int num_blks_p1, int num_chunks) {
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
    const bool64 hi_half = v_i32_cmp_geq_b(lane_i, 32, 0, (bool64){0}, 1, 0);
    const int max_grps = max_blks * 32;

    // 2D index space: [num_chunks, bsz]. Tiles L in groups of up to 3 tokens sharing one comp_packed sweep.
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

            int q_slm_loaded = 0;
            int q1_vlm_loaded = 0;

            for (int cid = begin[0]; cid < end[0] && cid < num_chunks; ++cid) {
                const int b_start = cid * blks_per_chunk;
                int b_end = b_start + blks_per_chunk;
                if (b_end > active_blks) b_end = active_blks;
                const int g_start = b_start * 32;

                int n_local_arr[3] = {0, 0, 0};
                int any_work = 0;
                for (int li = 0; li < lt; ++li) {
                    if (!(active_mask & (1 << li))) continue;
                    const int l = l0 + li;
                    int g_end_l = b_end * 32;
                    if (g_end_l > vis_arr[li]) g_end_l = vis_arr[li];
                    if (b_start >= b_end || g_start >= g_end_l) {
                        for (int c = 0; c < 8; ++c) {
                            v_f32_st_tnsr((int5){c * 64, cid, l, b, 0}, cand_scores, (float64)(-1e9f));
                            v_i32_st_tnsr((int5){c * 64, cid, l, b, 0}, cand_gids, (int64)(-1));
                        }
                    } else {
                        n_local_arr[li] = g_end_l - g_start;
                        any_work = 1;
                    }
                }
                if (!any_work) continue;

                int single_li = -1;
                int act_cnt = 0;
                for (int li = 0; li < lt; ++li) {
                    if (n_local_arr[li] > 0) {
                        single_li = li;
                        ++act_cnt;
                    }
                }

                if (act_cnt == 1) {
                    const int l = l0 + single_li;
                    const int vis_l = vis_arr[single_li];
                    const int n_local = n_local_arr[single_li];
                    int b_end_l = (vis_l + 31) >> 5;
                    if (b_end_l > b_end) b_end_l = b_end;

                    if (!q1_vlm_loaded || lt > 1) {
                        for (int h = 0; h < 4; ++h) {
                            for (int c = 0; c < 32; ++c) {
                                unsigned int p01 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     h, l, b, 0}, q_idx));
                                unsigned int p23 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, h, l, b, 0}, q_idx));
                                uint64 qv = v_u32_mov_b(p01, 0, (uint64){0}, 1, 0);
                                qv = v_u32_mov_vb(p23, 0, qv, hi_half, 0);
                                q_vlm[h * 32 + c] = (bfloat128)qv;
                            }
                        }
                        q1_vlm_loaded = 1;
                    }

                    for (int blk = b_start; blk < b_end_l; ++blk) {
                        int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){blk, b, 0, 0, 0}, bt));
                        if (phys < 0 || phys >= num_blks_p1) phys = 0;
                        bfloat128 kv0 = v_bf16_ld_tnsr_b((int5){0, 0, phys, 0, 0}, comp_packed);
                        float128 a0 = v_bf16_mul_acc32_b(q_vlm[0],  kv0, 0, (float128){0}, 1, 0);
                        float128 a1 = v_bf16_mul_acc32_b(q_vlm[32], kv0, 0, (float128){0}, 1, 0);
                        float128 a2 = v_bf16_mul_acc32_b(q_vlm[64], kv0, 0, (float128){0}, 1, 0);
                        float128 a3 = v_bf16_mul_acc32_b(q_vlm[96], kv0, 0, (float128){0}, 1, 0);
                        for (int c = 1; c < 32; ++c) {
                            bfloat128 kv = v_bf16_ld_tnsr_b((int5){0, c, phys, 0, 0}, comp_packed);
                            a0 = v_bf16_mac_acc32_b(q_vlm[c],      kv, a0, 0, 1, 0);
                            a1 = v_bf16_mac_acc32_b(q_vlm[32 + c], kv, a1, 0, 1, 0);
                            a2 = v_bf16_mac_acc32_b(q_vlm[64 + c], kv, a2, 0, 1, 0);
                            a3 = v_bf16_mac_acc32_b(q_vlm[96 + c], kv, a3, 0, 1, 0);
                        }
                        float64 p01 = fold_pair_pack(a0, a1, hi_half);
                        float64 p23 = fold_pair_pack(a2, a3, hi_half);
                        float64 tot = finish_packed_relu_sum(p01, p23);
                        emit_block_score(tot, blk * 32, (blk - b_start) * 32, vis_l, n_local,
                                         cid, l, b, lane_i, scratch_scores, cand_scores, cand_gids);
                    }
                    if (n_local <= 512) {
                        for (int blk = b_end_l - b_start; blk < 16; ++blk) {
                            v_f32_st_tnsr_partial((int5){blk * 32, cid, l, b, 0}, cand_scores, (float64)(-1e9f), 31, 0);
                            v_i32_st_tnsr_partial((int5){blk * 32, cid, l, b, 0}, cand_gids, (int64)(-1), 31, 0);
                        }
                    } else {
                        int g_end_l = g_start + n_local;
                        if (n_local <= 12288) {
                            radix_topk512_vlm_bf16(g_start, g_end_l, n_local, cid, l, b,
                                                   lane_i, lane_u, l8, l16, m1, m2, m4, m7,
                                                   scratch_scores, cand_scores, cand_gids);
                        } else {
                            radix_topk512_hbm_f32(g_start, g_end_l, n_local, cid, l, b,
                                                  lane_i, lane_u, l8, l16, m1, m2, m4, m7,
                                                  scratch_scores, cand_scores, cand_gids);
                        }
                    }
                    continue;
                }

                if (!q_slm_loaded) {
                    load_q_slm_range(q_idx, b, l0, lt);
                    q_slm_loaded = 1;
                }

                for (int tb0 = b_start; tb0 < b_end; tb0 += 16) {
                    int tb1 = tb0 + 16;
                    if (tb1 > b_end) tb1 = b_end;
                    const int n_tb = tb1 - tb0;

                    // --- Pass 1: chunks c = 0..15 (cache bt phys IDs in SLM for Pass 2) ---
                    broadcast_q_half_from_slm(lt, 0, hi_half);
                    for (int tbi = 0; tbi < n_tb; ++tbi) {
                        int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){tb0 + tbi, b, 0, 0, 0}, bt));
                        if (phys < 0 || phys >= num_blks_p1) phys = 0;
                        phys_slm[tbi] = phys;

                        bfloat128 kv0 = v_bf16_ld_tnsr_b((int5){0, 0, phys, 0, 0}, comp_packed);
                        float128 a00 = v_bf16_mul_acc32_b(q_vlm[0],  kv0, 0, (float128){0}, 1, 0);
                        float128 a01 = v_bf16_mul_acc32_b(q_vlm[16], kv0, 0, (float128){0}, 1, 0);
                        float128 a02 = v_bf16_mul_acc32_b(q_vlm[32], kv0, 0, (float128){0}, 1, 0);
                        float128 a03 = v_bf16_mul_acc32_b(q_vlm[48], kv0, 0, (float128){0}, 1, 0);
                        float128 a10 = v_bf16_mul_acc32_b(q_vlm[64],  kv0, 0, (float128){0}, 1, 0);
                        float128 a11 = v_bf16_mul_acc32_b(q_vlm[80],  kv0, 0, (float128){0}, 1, 0);
                        float128 a12 = v_bf16_mul_acc32_b(q_vlm[96],  kv0, 0, (float128){0}, 1, 0);
                        float128 a13 = v_bf16_mul_acc32_b(q_vlm[112], kv0, 0, (float128){0}, 1, 0);
                        if (lt == 3) {
                            float128 a20 = v_bf16_mul_acc32_b(q_vlm[128], kv0, 0, (float128){0}, 1, 0);
                            float128 a21 = v_bf16_mul_acc32_b(q_vlm[144], kv0, 0, (float128){0}, 1, 0);
                            float128 a22 = v_bf16_mul_acc32_b(q_vlm[160], kv0, 0, (float128){0}, 1, 0);
                            float128 a23 = v_bf16_mul_acc32_b(q_vlm[176], kv0, 0, (float128){0}, 1, 0);
                            for (int c = 1; c < 16; ++c) {
                                bfloat128 kv = v_bf16_ld_tnsr_b((int5){0, c, phys, 0, 0}, comp_packed);
                                a00 = v_bf16_mac_acc32_b(q_vlm[c],       kv, a00, 0, 1, 0);
                                a01 = v_bf16_mac_acc32_b(q_vlm[16 + c],  kv, a01, 0, 1, 0);
                                a02 = v_bf16_mac_acc32_b(q_vlm[32 + c],  kv, a02, 0, 1, 0);
                                a03 = v_bf16_mac_acc32_b(q_vlm[48 + c],  kv, a03, 0, 1, 0);
                                a10 = v_bf16_mac_acc32_b(q_vlm[64 + c],  kv, a10, 0, 1, 0);
                                a11 = v_bf16_mac_acc32_b(q_vlm[80 + c],  kv, a11, 0, 1, 0);
                                a12 = v_bf16_mac_acc32_b(q_vlm[96 + c],  kv, a12, 0, 1, 0);
                                a13 = v_bf16_mac_acc32_b(q_vlm[112 + c], kv, a13, 0, 1, 0);
                                a20 = v_bf16_mac_acc32_b(q_vlm[128 + c], kv, a20, 0, 1, 0);
                                a21 = v_bf16_mac_acc32_b(q_vlm[144 + c], kv, a21, 0, 1, 0);
                                a22 = v_bf16_mac_acc32_b(q_vlm[160 + c], kv, a22, 0, 1, 0);
                                a23 = v_bf16_mac_acc32_b(q_vlm[176 + c], kv, a23, 0, 1, 0);
                            }
                            aux_vlm[tbi * 6 + 0] = fold_pair_pack(a00, a01, hi_half);
                            aux_vlm[tbi * 6 + 1] = fold_pair_pack(a02, a03, hi_half);
                            aux_vlm[tbi * 6 + 2] = fold_pair_pack(a10, a11, hi_half);
                            aux_vlm[tbi * 6 + 3] = fold_pair_pack(a12, a13, hi_half);
                            aux_vlm[tbi * 6 + 4] = fold_pair_pack(a20, a21, hi_half);
                            aux_vlm[tbi * 6 + 5] = fold_pair_pack(a22, a23, hi_half);
                        } else {
                            for (int c = 1; c < 16; ++c) {
                                bfloat128 kv = v_bf16_ld_tnsr_b((int5){0, c, phys, 0, 0}, comp_packed);
                                a00 = v_bf16_mac_acc32_b(q_vlm[c],       kv, a00, 0, 1, 0);
                                a01 = v_bf16_mac_acc32_b(q_vlm[16 + c],  kv, a01, 0, 1, 0);
                                a02 = v_bf16_mac_acc32_b(q_vlm[32 + c],  kv, a02, 0, 1, 0);
                                a03 = v_bf16_mac_acc32_b(q_vlm[48 + c],  kv, a03, 0, 1, 0);
                                a10 = v_bf16_mac_acc32_b(q_vlm[64 + c],  kv, a10, 0, 1, 0);
                                a11 = v_bf16_mac_acc32_b(q_vlm[80 + c],  kv, a11, 0, 1, 0);
                                a12 = v_bf16_mac_acc32_b(q_vlm[96 + c],  kv, a12, 0, 1, 0);
                                a13 = v_bf16_mac_acc32_b(q_vlm[112 + c], kv, a13, 0, 1, 0);
                            }
                            aux_vlm[tbi * 6 + 0] = fold_pair_pack(a00, a01, hi_half);
                            aux_vlm[tbi * 6 + 1] = fold_pair_pack(a02, a03, hi_half);
                            aux_vlm[tbi * 6 + 2] = fold_pair_pack(a10, a11, hi_half);
                            aux_vlm[tbi * 6 + 3] = fold_pair_pack(a12, a13, hi_half);
                        }
                    }

                    // --- Pass 2: chunks c = 16..31 (reads phys from 1-cycle SLM!) ---
                    broadcast_q_half_from_slm(lt, 16, hi_half);
                    for (int tbi = 0; tbi < n_tb; ++tbi) {
                        const int blk = tb0 + tbi;
                        const int phys = phys_slm[tbi];
                        const int g_base = blk * 32;
                        const int local_off = (blk - b_start) * 32;

                        bfloat128 kv0 = v_bf16_ld_tnsr_b((int5){0, 16, phys, 0, 0}, comp_packed);
                        float128 a00 = v_bf16_mul_acc32_b(q_vlm[0],  kv0, 0, (float128){0}, 1, 0);
                        float128 a01 = v_bf16_mul_acc32_b(q_vlm[16], kv0, 0, (float128){0}, 1, 0);
                        float128 a02 = v_bf16_mul_acc32_b(q_vlm[32], kv0, 0, (float128){0}, 1, 0);
                        float128 a03 = v_bf16_mul_acc32_b(q_vlm[48], kv0, 0, (float128){0}, 1, 0);
                        float128 a10 = v_bf16_mul_acc32_b(q_vlm[64],  kv0, 0, (float128){0}, 1, 0);
                        float128 a11 = v_bf16_mul_acc32_b(q_vlm[80],  kv0, 0, (float128){0}, 1, 0);
                        float128 a12 = v_bf16_mul_acc32_b(q_vlm[96],  kv0, 0, (float128){0}, 1, 0);
                        float128 a13 = v_bf16_mul_acc32_b(q_vlm[112], kv0, 0, (float128){0}, 1, 0);
                        if (lt == 3) {
                            float128 a20 = v_bf16_mul_acc32_b(q_vlm[128], kv0, 0, (float128){0}, 1, 0);
                            float128 a21 = v_bf16_mul_acc32_b(q_vlm[144], kv0, 0, (float128){0}, 1, 0);
                            float128 a22 = v_bf16_mul_acc32_b(q_vlm[160], kv0, 0, (float128){0}, 1, 0);
                            float128 a23 = v_bf16_mul_acc32_b(q_vlm[176], kv0, 0, (float128){0}, 1, 0);
                            for (int c = 1; c < 16; ++c) {
                                bfloat128 kv = v_bf16_ld_tnsr_b((int5){0, 16 + c, phys, 0, 0}, comp_packed);
                                a00 = v_bf16_mac_acc32_b(q_vlm[c],       kv, a00, 0, 1, 0);
                                a01 = v_bf16_mac_acc32_b(q_vlm[16 + c],  kv, a01, 0, 1, 0);
                                a02 = v_bf16_mac_acc32_b(q_vlm[32 + c],  kv, a02, 0, 1, 0);
                                a03 = v_bf16_mac_acc32_b(q_vlm[48 + c],  kv, a03, 0, 1, 0);
                                a10 = v_bf16_mac_acc32_b(q_vlm[64 + c],  kv, a10, 0, 1, 0);
                                a11 = v_bf16_mac_acc32_b(q_vlm[80 + c],  kv, a11, 0, 1, 0);
                                a12 = v_bf16_mac_acc32_b(q_vlm[96 + c],  kv, a12, 0, 1, 0);
                                a13 = v_bf16_mac_acc32_b(q_vlm[112 + c], kv, a13, 0, 1, 0);
                                a20 = v_bf16_mac_acc32_b(q_vlm[128 + c], kv, a20, 0, 1, 0);
                                a21 = v_bf16_mac_acc32_b(q_vlm[144 + c], kv, a21, 0, 1, 0);
                                a22 = v_bf16_mac_acc32_b(q_vlm[160 + c], kv, a22, 0, 1, 0);
                                a23 = v_bf16_mac_acc32_b(q_vlm[176 + c], kv, a23, 0, 1, 0);
                            }
                            if (n_local_arr[0] > 0 && g_base < vis_arr[0]) {
                                float64 tot0 = finish_packed_relu_sum(
                                    aux_vlm[tbi * 6 + 0] + fold_pair_pack(a00, a01, hi_half),
                                    aux_vlm[tbi * 6 + 1] + fold_pair_pack(a02, a03, hi_half));
                                emit_block_score(tot0, g_base, local_off, vis_arr[0], n_local_arr[0],
                                                 cid, l0, b, lane_i, scratch_scores, cand_scores, cand_gids);
                            }
                            if (n_local_arr[1] > 0 && g_base < vis_arr[1]) {
                                float64 tot1 = finish_packed_relu_sum(
                                    aux_vlm[tbi * 6 + 2] + fold_pair_pack(a10, a11, hi_half),
                                    aux_vlm[tbi * 6 + 3] + fold_pair_pack(a12, a13, hi_half));
                                emit_block_score(tot1, g_base, local_off, vis_arr[1], n_local_arr[1],
                                                 cid, l0 + 1, b, lane_i, scratch_scores, cand_scores, cand_gids);
                            }
                            if (n_local_arr[2] > 0 && g_base < vis_arr[2]) {
                                float64 tot2 = finish_packed_relu_sum(
                                    aux_vlm[tbi * 6 + 4] + fold_pair_pack(a20, a21, hi_half),
                                    aux_vlm[tbi * 6 + 5] + fold_pair_pack(a22, a23, hi_half));
                                emit_block_score(tot2, g_base, local_off, vis_arr[2], n_local_arr[2],
                                                 cid, l0 + 2, b, lane_i, scratch_scores, cand_scores, cand_gids);
                            }
                        } else {
                            for (int c = 1; c < 16; ++c) {
                                bfloat128 kv = v_bf16_ld_tnsr_b((int5){0, 16 + c, phys, 0, 0}, comp_packed);
                                a00 = v_bf16_mac_acc32_b(q_vlm[c],       kv, a00, 0, 1, 0);
                                a01 = v_bf16_mac_acc32_b(q_vlm[16 + c],  kv, a01, 0, 1, 0);
                                a02 = v_bf16_mac_acc32_b(q_vlm[32 + c],  kv, a02, 0, 1, 0);
                                a03 = v_bf16_mac_acc32_b(q_vlm[48 + c],  kv, a03, 0, 1, 0);
                                a10 = v_bf16_mac_acc32_b(q_vlm[64 + c],  kv, a10, 0, 1, 0);
                                a11 = v_bf16_mac_acc32_b(q_vlm[80 + c],  kv, a11, 0, 1, 0);
                                a12 = v_bf16_mac_acc32_b(q_vlm[96 + c],  kv, a12, 0, 1, 0);
                                a13 = v_bf16_mac_acc32_b(q_vlm[112 + c], kv, a13, 0, 1, 0);
                            }
                            if (n_local_arr[0] > 0 && g_base < vis_arr[0]) {
                                float64 tot0 = finish_packed_relu_sum(
                                    aux_vlm[tbi * 6 + 0] + fold_pair_pack(a00, a01, hi_half),
                                    aux_vlm[tbi * 6 + 1] + fold_pair_pack(a02, a03, hi_half));
                                emit_block_score(tot0, g_base, local_off, vis_arr[0], n_local_arr[0],
                                                 cid, l0, b, lane_i, scratch_scores, cand_scores, cand_gids);
                            }
                            if (n_local_arr[1] > 0 && g_base < vis_arr[1]) {
                                float64 tot1 = finish_packed_relu_sum(
                                    aux_vlm[tbi * 6 + 2] + fold_pair_pack(a10, a11, hi_half),
                                    aux_vlm[tbi * 6 + 3] + fold_pair_pack(a12, a13, hi_half));
                                emit_block_score(tot1, g_base, local_off, vis_arr[1], n_local_arr[1],
                                                 cid, l0 + 1, b, lane_i, scratch_scores, cand_scores, cand_gids);
                            }
                        }
                    }
                }

                for (int li = 0; li < lt; ++li) {
                    const int n_local = n_local_arr[li];
                    if (n_local <= 0) continue;
                    const int l = l0 + li;
                    if (n_local <= 512) {
                        int n_written_blks = (n_local + 31) >> 5;
                        for (int blk = n_written_blks; blk < 16; ++blk) {
                            v_f32_st_tnsr_partial((int5){blk * 32, cid, l, b, 0}, cand_scores, (float64)(-1e9f), 31, 0);
                            v_i32_st_tnsr_partial((int5){blk * 32, cid, l, b, 0}, cand_gids, (int64)(-1), 31, 0);
                        }
                    } else {
                        const int g_end_l = g_start + n_local;
                        if (n_local <= 12288) {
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
}
