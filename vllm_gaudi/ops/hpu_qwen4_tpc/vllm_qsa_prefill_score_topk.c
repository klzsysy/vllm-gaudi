// Fused QSA Prefill ReLU-Sum + Causal Mask + Running Top-512 Merge + 128-Wide VLM Radix Top-512.
//
// Replaces PyTorch: F.relu(logits).sum(dim=2, fp32) + arange/add + valid mask + where(-1e9)
//                   + torch.topk(k=512) + gather + merge cat + merge torch.topk + merge gather!
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   logits:      [n_grps, 4, L, B] BF16    (PyTorch [B, L, 4, n_grps], output of BF16 MME bmm)
//   vis_groups:  [L, B] INT32              (PyTorch [B, L])
//   g_start_t:   [1] INT32                 (PyTorch [1], scalar chunk start gid on device)
//   prev_scores: [512, L, B] FP32          (PyTorch [B, L, 512], dummy [1, 1, 512] if has_prev==0)
//   prev_gids:   [512, L, B] INT32         (PyTorch [B, L, 512], dummy [1, 1, 512] if has_prev==0)
//
// Outputs:
//   out_scores:  [512, L, B] FP32          (PyTorch [B, L, 512])
//   out_gids:    [512, L, B] INT32         (PyTorch [B, L, 512])
//
// Packs pairs of linear 64-lane FP32 scores into 128-lane BF16 (short128) via matched
// v_convert_f32_to_bf16_all_b / v_convert_bf16_to_f32_all_b (exact identity roundtrip on linear
// lanes!). Runs 15-bit binary search across 128 lanes/vector (4x fewer VPU ops than 31-bit FP32).
//
// Supports n_grps % 64 == 0, 512 <= n_grps <= 8192:
//   scores_vlm[68]   = (8192 + 512) / 128 short128 vectors = 17 KiB VLM
//   prev_gids_vlm[8] = 512 / 64 int64 vectors              =  2 KiB VLM
//   Total VLM = 19 KiB.
__local__ short128 scores_vlm[68];
__local__ int64 prev_gids_vlm[8];

static inline float64 ld_bf16_linear_f32(int5 pos, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(pos, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, 0, 1, 0);
}

static inline float64 relu_sum4_64(int off, int l, int b, int local_valid,
                                   int64 lane_i, tensor logits) {
    const float64 zero_f = 0.0f;
    const float64 neg1_f = -1.0f;
    if (off >= local_valid) {
        return neg1_f;
    }
    float64 h0 = ld_bf16_linear_f32((int5){off, 0, l, b, 0}, logits);
    float64 h1 = ld_bf16_linear_f32((int5){off, 1, l, b, 0}, logits);
    float64 h2 = ld_bf16_linear_f32((int5){off, 2, l, b, 0}, logits);
    float64 h3 = ld_bf16_linear_f32((int5){off, 3, l, b, 0}, logits);
    h0 = v_f32_max_b(h0, zero_f, 0, h0, 1, 0);
    h1 = v_f32_max_b(h1, zero_f, 0, h1, 1, 0);
    h2 = v_f32_max_b(h2, zero_f, 0, h2, 1, 0);
    h3 = v_f32_max_b(h3, zero_f, 0, h3, 1, 0);
    float64 tot = (h0 + h1) + (h2 + h3);
    if (off + 64 > local_valid) {
        int64 gi = lane_i + off;
        bool64 ok = v_i32_cmp_less_b(gi, local_valid, 0, (bool64){0}, 1, 0);
        tot = v_f32_mov_vb(tot, 0, neg1_f, ok, 0);
    }
    return tot;
}

// Exact 64-lane inclusive prefix sum of int32 vector x in pure VPU registers (zero memory).
// Uses strictly intra-8-lane shuffle (+1/+2/+4), mov_group (+8), and mov_dual_group (+16/+32/+48).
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

static inline int64 emit_eq_64(float64 sf, int64 gi, int64 thresh,
                               int l, int b, tensor out_scores, tensor out_gids,
                               int64 rem_vec, uint64 lane_u, uint64 l8, uint64 l16,
                               uchar256 m1, uchar256 m2, uchar256 m4, uchar256 m7) {
    int64 sv = (int64)sf;
    bool64 eq = v_i32_cmp_eq_b(sv, thresh, 0, (bool64){0}, 1, 0);
    int64 ones = v_i32_mov_vb(1, 0, 0, eq, 0);
    int64 psum = prefix_sum_64(ones, lane_u, l8, l16, m1, m2, m4, m7);
    bool64 eq_take = v_i32_cmp_leq_vb(psum, rem_vec, 0, (bool64){0}, eq, 0);
    v_f32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_scores, (char)0, sf, 0, from_bool64(eq_take), 0);
    v_i32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_gids,   (char)1, gi, 0, from_bool64(eq_take), 0);
    return rem_vec - v_i32_reduce_nolut_add(ones);
}

void main(tensor logits, tensor vis_groups, tensor g_start_t,
          tensor prev_scores, tensor prev_gids,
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

    const int g_start = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, g_start_t));
    const int total_rows = bsz * seq_len;
    const float64 zero_f = 0.0f;
    const float64 neg1_f = -1.0f;

    for (int row = begin[0]; row < end[0] && row < total_rows; ++row) {
        const int b = row / seq_len;
        const int l = row - b * seq_len;
        const int vis_l = s_i32_ld_g((__global__ int*)gen_addr((int5){l, b, 0, 0, 0}, vis_groups));

        // Fast path 1: <= 512 visible groups (first 2048 tokens or pad rows) — all visible groups fit.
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

        // Fast path 2: entire chunk is beyond vis_l -> pass through previous Top-512 untouched!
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

        // Pass 1: Fused ReLU(logits).sum(dim=head, fp32) + causal mask -> 128-wide BF16 in VLM!
        for (int v = 0; v < active_128; ++v) {
            const int off = v * 128;
            float64 s0 = relu_sum4_64(off,      l, b, local_valid, lane_i, logits);
            float64 s1_v = relu_sum4_64(off + 64, l, b, local_valid, lane_i, logits);
            bfloat128 b128 = v_convert_f32_to_bf16_all_b(
                (float128){s0, s1_v}, SW_RHNE, (bfloat128){0}, 1, 0);
            scores_vlm[v] = (short128)b128;
        }

        int total_128 = active_128;
        if (has_prev) {
            for (int c = 0; c < 4; ++c) {
                float64 ps0 = v_f32_ld_tnsr_b((int5){(c * 2) * 64,     l, b, 0, 0}, prev_scores);
                float64 ps1 = v_f32_ld_tnsr_b((int5){(c * 2 + 1) * 64, l, b, 0, 0}, prev_scores);
                ps0 = v_f32_max_b(ps0, neg1_f, 0, ps0, 1, 0);
                ps1 = v_f32_max_b(ps1, neg1_f, 0, ps1, 1, 0);
                bfloat128 pb = v_convert_f32_to_bf16_all_b(
                    (float128){ps0, ps1}, SW_RHNE, (bfloat128){0}, 1, 0);
                scores_vlm[active_128 + c] = (short128)pb;
                prev_gids_vlm[c * 2]     = v_i32_ld_tnsr_b((int5){(c * 2) * 64,     l, b, 0, 0}, prev_gids);
                prev_gids_vlm[c * 2 + 1] = v_i32_ld_tnsr_b((int5){(c * 2 + 1) * 64, l, b, 0, 0}, prev_gids);
            }
            total_128 = active_128 + 4;
        }

        // Fast path 3: total candidates <= 512 -> unpack and copy directly!
        if (total_128 <= 4) {
            for (int c = 0; c < 4; ++c) {
                if (c < active_128) {
                    float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[c], 0, (float128){0}, 1, 0);
                    v_f32_st_tnsr((int5){(c * 2) * 64,     l, b, 0, 0}, out_scores, sf.v1);
                    v_f32_st_tnsr((int5){(c * 2 + 1) * 64, l, b, 0, 0}, out_scores, sf.v2);
                    v_i32_st_tnsr((int5){(c * 2) * 64,     l, b, 0, 0}, out_gids, lane_i + (g_start + c * 128));
                    v_i32_st_tnsr((int5){(c * 2 + 1) * 64, l, b, 0, 0}, out_gids, lane_i + (g_start + c * 128 + 64));
                } else {
                    v_f32_st_tnsr((int5){(c * 2) * 64,     l, b, 0, 0}, out_scores, neg1_f);
                    v_f32_st_tnsr((int5){(c * 2 + 1) * 64, l, b, 0, 0}, out_scores, neg1_f);
                    v_i32_st_tnsr((int5){(c * 2) * 64,     l, b, 0, 0}, out_gids, lane_i + c * 128);
                    v_i32_st_tnsr((int5){(c * 2 + 1) * 64, l, b, 0, 0}, out_gids, lane_i + c * 128 + 64);
                }
            }
            continue;
        }

        // Pass 2: 128-wide VLM-resident 15-bit binary radix search over non-negative BF16 bits!
        // 4-way unrolled inner loop = 4x fewer VPU ops than 31-bit FP32 search.
        short128 thresh16 = 0;
        for (int bit = 14; bit >= 0; --bit) {
            short128 cand16 = thresh16 | (short)(1 << bit);
            short128 n0 = 0, n1 = 0, n2 = 0, n3 = 0;
            int v = 0;
            for (; v + 3 < total_128; v += 4) {
                short128 sv0 = scores_vlm[v];
                short128 sv1 = scores_vlm[v + 1];
                short128 sv2 = scores_vlm[v + 2];
                short128 sv3 = scores_vlm[v + 3];
                n0 = v_i16_add_vb(n0, (short)1, 0, n0, v_i16_cmp_geq_b(sv0, cand16, 0, (bool128){0}, 1, 0), 0);
                n1 = v_i16_add_vb(n1, (short)1, 0, n1, v_i16_cmp_geq_b(sv1, cand16, 0, (bool128){0}, 1, 0), 0);
                n2 = v_i16_add_vb(n2, (short)1, 0, n2, v_i16_cmp_geq_b(sv2, cand16, 0, (bool128){0}, 1, 0), 0);
                n3 = v_i16_add_vb(n3, (short)1, 0, n3, v_i16_cmp_geq_b(sv3, cand16, 0, (bool128){0}, 1, 0), 0);
            }
            for (; v < total_128; ++v) {
                short128 sv0 = scores_vlm[v];
                n0 = v_i16_add_vb(n0, (short)1, 0, n0, v_i16_cmp_geq_b(sv0, cand16, 0, (bool128){0}, 1, 0), 0);
            }
            short128 ntot16 = (n0 + n1) + (n2 + n3);
            int128 ntot32 = v_convert_i16_to_i32_all_b(ntot16, 0, (int128){0}, 1, 0);
            int64 cnt32 = v_i32_reduce_nolut_add(ntot32.v1 + ntot32.v2);
            short128 cnt16 = v_convert_i32_to_i16_all_b((int128){cnt32, cnt32}, 0, (short128){0}, 1, 0);
            thresh16 = v_i16_mov_vb(cand16, 0, thresh16, v_i16_cmp_geq_b(cnt16, (short)512, 0, (bool128){0}, 1, 0), 0);
        }

        // Convert uniform 16-bit BF16 threshold to exact 32-bit FP32 bit pattern (thresh16 << 16).
        int128 t32p = v_convert_i16_to_i32_all_b(thresh16, 0, (int128){0}, 1, 0);
        int64 thresh = t32p.v1 << 16;

        // Pass 3: Dual hardware stream compaction (strictly 512 elements written -> zero OOB spill!).
        reset_sqz_cntr((char)0, 0);
        reset_sqz_cntr((char)1, 0);

        int64 gt_cnt = 0;
        for (int v = 0; v < active_128; ++v) {
            float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[v], 0, (float128){0}, 1, 0);
            gt_cnt = emit_gt_64(sf.v1, lane_i + (g_start + v * 128),      thresh, l, b, out_scores, out_gids, gt_cnt);
            gt_cnt = emit_gt_64(sf.v2, lane_i + (g_start + v * 128 + 64), thresh, l, b, out_scores, out_gids, gt_cnt);
        }
        if (has_prev) {
            for (int c = 0; c < 4; ++c) {
                float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[active_128 + c], 0, (float128){0}, 1, 0);
                gt_cnt = emit_gt_64(sf.v1, prev_gids_vlm[c * 2],     thresh, l, b, out_scores, out_gids, gt_cnt);
                gt_cnt = emit_gt_64(sf.v2, prev_gids_vlm[c * 2 + 1], thresh, l, b, out_scores, out_gids, gt_cnt);
            }
        }
        int64 rem_vec = 512 - v_i32_reduce_nolut_add(gt_cnt);

        for (int v = 0; v < active_128; ++v) {
            if (s_i32_mov_sqz_lo(0) >= 2048) break;
            float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[v], 0, (float128){0}, 1, 0);
            rem_vec = emit_eq_64(sf.v1, lane_i + (g_start + v * 128),      thresh, l, b, out_scores, out_gids,
                                 rem_vec, lane_u, l8, l16, m1, m2, m4, m7);
            if (s_i32_mov_sqz_lo(0) >= 2048) break;
            rem_vec = emit_eq_64(sf.v2, lane_i + (g_start + v * 128 + 64), thresh, l, b, out_scores, out_gids,
                                 rem_vec, lane_u, l8, l16, m1, m2, m4, m7);
        }
        if (has_prev) {
            for (int c = 0; c < 4; ++c) {
                if (s_i32_mov_sqz_lo(0) >= 2048) break;
                float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[active_128 + c], 0, (float128){0}, 1, 0);
                rem_vec = emit_eq_64(sf.v1, prev_gids_vlm[c * 2],     thresh, l, b, out_scores, out_gids,
                                     rem_vec, lane_u, l8, l16, m1, m2, m4, m7);
                if (s_i32_mov_sqz_lo(0) >= 2048) break;
                rem_vec = emit_eq_64(sf.v2, prev_gids_vlm[c * 2 + 1], thresh, l, b, out_scores, out_gids,
                                     rem_vec, lane_u, l8, l16, m1, m2, m4, m7);
            }
        }
        v_f32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_scores, (char)0, (float64)0, SW_FLUSH, (bool256){0}, 0);
        v_i32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_gids,   (char)1, (int64)0,   SW_FLUSH, (bool256){0}, 0);
    }
}
