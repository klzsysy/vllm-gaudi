// 24-core parallel QSA Indexer Stage 1: VLM-resident direct paged BF16 scoring + per-core local Top-512!
// Reads fixed-width qsa_bt [B, max_blks] and stops dynamically at vis_groups[b, l] (zero cold context buckets!).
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
__local__ bfloat128 q_vlm[128]; // 4 heads * 32 chunks = 32 KiB VLM

static inline float64 swap_halves_64(float64 x) {
    const int writes = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    return v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, writes, 0);
}

// Exact 64-lane inclusive prefix sum of int32 vector x in pure VPU registers (zero memory).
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

    for (int b = begin[2]; b < end[2] && b < bsz; ++b) {
        for (int l = begin[1]; l < end[1] && l < seq_len; ++l) {
            int vis_l = s_i32_ld_g((__global__ int*)gen_addr((int5){l, b, 0, 0, 0}, vis_groups));
            if (vis_l <= 512) continue;
            if (vis_l > max_grps) vis_l = max_grps;
            int active_blks = (vis_l + 31) >> 5;
            if (active_blks > max_blks) active_blks = max_blks;

            int blks_per_chunk = (active_blks + num_chunks - 1) / num_chunks;
            if (blks_per_chunk < 1) blks_per_chunk = 1;
            int q_loaded = 0;

            for (int cid = begin[0]; cid < end[0] && cid < num_chunks; ++cid) {
                int b_start = cid * blks_per_chunk;
                int b_end = b_start + blks_per_chunk;
                if (b_end > active_blks) b_end = active_blks;

                if (b_start >= b_end || vis_l <= 0) {
                    for (int c = 0; c < 8; ++c) {
                        v_f32_st_tnsr((int5){c * 64, cid, l, b, 0}, cand_scores, (float64)(-1e9f));
                        v_i32_st_tnsr((int5){c * 64, cid, l, b, 0}, cand_gids, (int64)(-1));
                    }
                    continue;
                }

                if (!q_loaded) {
                    for (int h = 0; h < 4; ++h) {
                        for (int c = 0; c < 32; ++c) {
                            unsigned int p01 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     h, l, b, 0}, q_idx));
                            unsigned int p23 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, h, l, b, 0}, q_idx));
                            uint64 qv = v_u32_mov_b(p01, 0, (uint64){0}, 1, 0);
                            qv = v_u32_mov_vb(p23, 0, qv, hi_half, 0);
                            q_vlm[h * 32 + c] = (bfloat128)qv;
                        }
                    }
                    q_loaded = 1;
                }

                const int g_start = b_start * 32;
                int g_end = b_end * 32;
                if (g_end > vis_l) g_end = vis_l;
                const int n_local = g_end - g_start;

                if (n_local <= 512) {
                    // Fast path: chunk fits in <= 512 slots -> write directly with zero scratch & zero radix pass!
                    for (int blk = b_start; blk < b_end; ++blk) {
                        int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){blk, b, 0, 0, 0}, bt));
                        if (phys < 0 || phys >= num_blks_p1) phys = 0;
                        const int g_base = blk * 32;
                        const int local_off = (blk - b_start) * 32;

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
                        float64 s0 = a0.v1 + a0.v2; float64 s1 = a1.v1 + a1.v2;
                        float64 s2 = a2.v1 + a2.v2; float64 s3 = a3.v1 + a3.v2;
                        s0 += swap_halves_64(s0); s1 += swap_halves_64(s1);
                        s2 += swap_halves_64(s2); s3 += swap_halves_64(s3);
                        s0 = v_f32_max_b(s0, 0.0f, 0, s0, 1, 0); s1 = v_f32_max_b(s1, 0.0f, 0, s1, 1, 0);
                        s2 = v_f32_max_b(s2, 0.0f, 0, s2, 1, 0); s3 = v_f32_max_b(s3, 0.0f, 0, s3, 1, 0);
                        float64 tot = (s0 + s1) + (s2 + s3);
                        int64 gids = lane_i + g_base;
                        bool64 oob = v_i32_cmp_geq_b(gids, vis_l, 0, (bool64){0}, 1, 0);
                        tot = v_f32_mov_vb(-1e9f, 0, tot, oob, 0);
                        gids = v_i32_mov_vb(-1, 0, gids, oob, 0);
                        v_f32_st_tnsr_partial((int5){local_off, cid, l, b, 0}, cand_scores, tot, 31, 0);
                        v_i32_st_tnsr_partial((int5){local_off, cid, l, b, 0}, cand_gids, gids, 31, 0);
                    }
                    for (int blk = b_end - b_start; blk < 16; ++blk) {
                        v_f32_st_tnsr_partial((int5){blk * 32, cid, l, b, 0}, cand_scores, (float64)(-1e9f), 31, 0);
                        v_i32_st_tnsr_partial((int5){blk * 32, cid, l, b, 0}, cand_gids, (int64)(-1), 31, 0);
                    }
                    continue;
                }

                // Long path: score slice into scratch_scores[b, l, g_start..g_end), then parallel local Top-512!
                for (int blk = b_start; blk < b_end; ++blk) {
                    int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){blk, b, 0, 0, 0}, bt));
                    if (phys < 0 || phys >= num_blks_p1) phys = 0;
                    const int g_base = blk * 32;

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
                    float64 s0 = a0.v1 + a0.v2; float64 s1 = a1.v1 + a1.v2;
                    float64 s2 = a2.v1 + a2.v2; float64 s3 = a3.v1 + a3.v2;
                    s0 += swap_halves_64(s0); s1 += swap_halves_64(s1);
                    s2 += swap_halves_64(s2); s3 += swap_halves_64(s3);
                    s0 = v_f32_max_b(s0, 0.0f, 0, s0, 1, 0); s1 = v_f32_max_b(s1, 0.0f, 0, s1, 1, 0);
                    s2 = v_f32_max_b(s2, 0.0f, 0, s2, 1, 0); s3 = v_f32_max_b(s3, 0.0f, 0, s3, 1, 0);
                    float64 tot = (s0 + s1) + (s2 + s3);
                    bool64 oob = v_i32_cmp_geq_b(lane_i + g_base, vis_l, 0, (bool64){0}, 1, 0);
                    tot = v_f32_mov_vb(-1e9f, 0, tot, oob, 0);
                    v_f32_st_tnsr_partial((int5){g_base, l, b, 0, 0}, scratch_scores, tot, 31, 0);
                }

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

                // Dual hardware stream compaction into 4D [512, nchunks, L, B]:
                // Exact prefix-sum truncation guarantees strictly 512 elements written (zero OOB spill!).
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
        }
    }
}
