// Fast 0-LUT Exact Top-512 Merge over SRAM-Fused QSA Prefill ReLU-Summed Scores.
//
// Features:
//   1. Reads 4x smaller pre-summed BF16 [B, L, n_grps] (from Synapse SRAM-fused F.relu(bmm).sum(dim=2))
//      via full-width 256B loads (v_bf16_ld_tnsr_b, 128 BF16/load).
//   2. Uses Synapse-fused per-128-vector hit bitmask (vec_mask [B, L, 8] int32, 16 bits/word) and
//      per-row BF16 bit bounds (row_bounds [B, L, 2] int32 = [lo_bf16_i16, hi_bf16_i16]) via 1-cycle
//      read-only s_i32_ld_g (ZERO cache_flush, ZERO aso, ZERO stale squeeze-counter reads!):
//      - 0-hit rows skip reading summed[l, b, :] from HBM altogether and copy prev Top-512 directly!
//      - Sparse-hit merge rows load & search ONLY the hitting 128-element vectors (not all 64..128!).
//      - Pass 2 narrows binary search to [hi_bit .. 0] where hi_bit = msb(lo_s ^ hi_s) (typically
//        4..8 bits on merge chunks instead of 15, skipping >50% of VLM passes!).
//   3. Supports n_grps up to 16384 (512 blocks/chunk) with 35 KiB VLM + 512 B SLM (strictly 0 LUT).
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   summed:      [n_grps, L, B] BF16   (PyTorch [B, L, n_grps], non-negative ReLU-summed scores)
//   vis_groups:  [L, B] INT32          (PyTorch [B, L])
//   g_start_t:   [1] INT32             (PyTorch [1], scalar chunk start gid on device)
//   prev_scores: [512, L, B] FP32      (PyTorch [B, L, 512], dummy [1, 1, 512] if has_prev==0)
//   prev_gids:   [512, L, B] INT32     (PyTorch [B, L, 512], dummy [1, 1, 512] if has_prev==0)
//   vec_mask:    [8, L, B] INT32       (PyTorch [B, L, 8], 16 bits/word: bit (v&15) of word (v>>4)
//                                       set iff any element in [v*128..v*128+127] > prev_min;
//                                       dummy [1, 1, 8] if has_prev==0)
//   row_bounds:  [2, L, B] INT32       (PyTorch [B, L, 2]: [prev_min_bf16_i16, max_bf16_i16])
//
// Outputs:
//   out_scores:  [512, L, B] FP32      (PyTorch [B, L, 512])
//   out_gids:    [512, L, B] INT32     (PyTorch [B, L, 512])
//
// VLM layout (total 35 KiB VLM + 512 B SLM, strictly 0 LUT instructions):
//   scores_vlm[132]  = (16384 + 512) / 128 short128 vectors = 33.0 KiB VLM
//   prev_gids_vlm[8] = 512 / 64 int64 vectors               =  2.0 KiB VLM
//   hit_off_slm[128] = 128 int32 offsets in scalar local mem = 512 B SLM
__local__ short128 scores_vlm[132];
__local__ int64 prev_gids_vlm[8];
__local__ int hit_off_slm[128];

static inline short128 ld_summed_masked_128(int off, int l, int b, int local_valid,
                                            short128 lin_id16, tensor summed) {
    const short neg1_bf = (short)0xBF80; // -1.0f in BF16 (signed -16512 < 0)
    short128 sv = (short128)v_bf16_ld_tnsr_b((int5){off, l, b, 0, 0}, summed);
    // Clamp -0.0 (0x8000 = -32768) or any negative input to +0.0 (0x0000).
    sv = v_i16_max_b(sv, (short)0, 0, sv, 1, 0);
    if (off + 128 > local_valid) {
        short rem = (short)(local_valid - off);
        bool128 ok = v_i16_cmp_less_b(lin_id16, rem, 0, (bool128){0}, 1, 0);
        sv = v_i16_mov_vb(sv, 0, neg1_bf, ok, 0);
    }
    return sv;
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

// 8-way unrolled pure-VPU binary radix search over non-negative BF16 bit patterns in scores_vlm[0..total_128-1],
// narrowed strictly to bits [hi_bit .. 0] where lo_s and hi_s can differ.
static inline int64 binary_search_vlm_bounded(int total_128, int lo_s, int hi_s) {
    if (lo_s < 0) lo_s = 0;
    if (hi_s > 0x7F80) hi_s = 0x7F80;
    if (hi_s <= lo_s) {
        return (int64)(lo_s << 16);
    }
    const int diff = lo_s ^ hi_s;
    int hi_bit = 14;
    while (hi_bit > 0 && ((diff >> hi_bit) & 1) == 0) {
        --hi_bit;
    }
    const int prefix_s = lo_s & (~((1 << (hi_bit + 1)) - 1));
    short128 thresh16 = (short)prefix_s;

    for (int bit = hi_bit; bit >= 0; --bit) {
        // If even setting `bit` on the lower prefix exceeds hi_s, cand16 > hi_s is guaranteed (cnt == 0).
        if ((prefix_s | (1 << bit)) > hi_s) {
            continue;
        }
        short128 cand16 = thresh16 | (short)(1 << bit);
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
        int64 cnt32 = v_i32_reduce_nolut_add(ntot32.v1 + ntot32.v2);
        short128 cnt16 = v_convert_i32_to_i16_all_b((int128){cnt32, cnt32}, 0, (short128){0}, 1, 0);
        thresh16 = v_i16_mov_vb(cand16, 0, thresh16, v_i16_cmp_geq_b(cnt16, (short)512, 0, (bool128){0}, 1, 0), 0);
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

    // Exact lane index maps matching full-width linear v_bf16_ld_tnsr_b -> v_convert_bf16_to_f32_all_b(..., 0).
    // Integers 0..127 are strictly exact in BF16 (8-bit significand).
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

    for (int row = begin[0]; row < end[0] && row < total_rows; ++row) {
        const int b = row / seq_len;
        const int l = row - b * seq_len;
        const int vis_l = s_i32_ld_g((__global__ int*)gen_addr((int5){l, b, 0, 0, 0}, vis_groups));

        // Fast path 1: <= 512 visible groups — all visible groups fit directly.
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

        // Fast path 2: entire chunk is beyond vis_l -> pass through previous Top-512 untouched.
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

        int n_hit = 0;
        const int base = has_prev ? 4 : 0;

        if (has_prev) {
            // Decode 16-bit-per-word vec_mask [8, L, B] into compact SLM offset list.
            // Zero HBM reads from `summed` for non-hitting vectors!
            const int n_words = (active_128 + 15) >> 4;
            for (int w = 0; w < n_words; ++w) {
                int bits = s_i32_ld_g((__global__ int*)gen_addr((int5){w, l, b, 0, 0}, vec_mask)) & 0xFFFF;
                const int v_base = w << 4;
                if (v_base + 16 > active_128) {
                    bits &= ((1 << (active_128 - v_base)) - 1);
                }
                if (bits != 0) {
                    int b_idx = 0;
                    while (bits != 0) {
                        if (bits & 1) {
                            hit_off_slm[n_hit++] = (v_base + b_idx) << 7;
                        }
                        bits >>= 1;
                        ++b_idx;
                    }
                }
            }

            // Fast path 2b: 0 hitting vectors -> direct pass-through without reading `summed`!
            if (n_hit == 0) {
                for (int c = 0; c < 8; ++c) {
                    float64 ps = v_f32_ld_tnsr_b((int5){c * 64, l, b, 0, 0}, prev_scores);
                    int64 pg = v_i32_ld_tnsr_b((int5){c * 64, l, b, 0, 0}, prev_gids);
                    v_f32_st_tnsr((int5){c * 64, l, b, 0, 0}, out_scores, ps);
                    v_i32_st_tnsr((int5){c * 64, l, b, 0, 0}, out_gids, pg);
                }
                continue;
            }

            // Load running Top-512 into scores_vlm[0..3] and prev_gids_vlm[0..7].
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

            // Load ONLY the n_hit vectors from HBM into contiguous scores_vlm[4 .. 4 + n_hit - 1]!
            for (int k = 0; k < n_hit; ++k) {
                scores_vlm[4 + k] = ld_summed_masked_128(hit_off_slm[k], l, b, local_valid, lin_id16, summed);
            }
        } else {
            // First chunk (has_prev == 0): stream all active_128 vectors into scores_vlm[0..active_128-1].
            for (int v = 0; v < active_128; ++v) {
                int off = v << 7;
                scores_vlm[v] = ld_summed_masked_128(off, l, b, local_valid, lin_id16, summed);
                hit_off_slm[v] = off;
            }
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

        // Pass 2: 8-way unrolled pure-VPU bounded binary radix search over ONLY (base + n_hit) vectors!
        const int64 thresh = binary_search_vlm_bounded(base + n_hit, has_prev ? lo_s : 0, hi_s);

        // Pass 3: Dual hardware stream compaction over ONLY (base + n_hit) vectors (strictly 512 items).
        reset_sqz_cntr((char)0, 0);
        reset_sqz_cntr((char)1, 0);

        int64 gt_cnt = 0;
        if (has_prev) {
            for (int c = 0; c < 4; ++c) {
                float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[c], 0, (float128){0}, 1, 0);
                gt_cnt = emit_gt_64(sf.v1, prev_gids_vlm[c * 2],     thresh, l, b, out_scores, out_gids, gt_cnt);
                gt_cnt = emit_gt_64(sf.v2, prev_gids_vlm[c * 2 + 1], thresh, l, b, out_scores, out_gids, gt_cnt);
            }
        }
        for (int k = 0; k < n_hit; ++k) {
            float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[base + k], 0, (float128){0}, 1, 0);
            int gb = g_start + hit_off_slm[k];
            gt_cnt = emit_gt_64(sf.v1, off_v1 + gb, thresh, l, b, out_scores, out_gids, gt_cnt);
            gt_cnt = emit_gt_64(sf.v2, off_v2 + gb, thresh, l, b, out_scores, out_gids, gt_cnt);
        }

        int64 rem_vec = 512 - v_i32_reduce_nolut_add(gt_cnt);
        if (has_prev) {
            for (int c = 0; c < 4; ++c) {
                float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[c], 0, (float128){0}, 1, 0);
                rem_vec = emit_eq_64(sf.v1, prev_gids_vlm[c * 2],     thresh, l, b, out_scores, out_gids,
                                     rem_vec, lane_u, l8, l16, m1, m2, m4, m7);
                rem_vec = emit_eq_64(sf.v2, prev_gids_vlm[c * 2 + 1], thresh, l, b, out_scores, out_gids,
                                     rem_vec, lane_u, l8, l16, m1, m2, m4, m7);
            }
        }
        for (int k = 0; k < n_hit; ++k) {
            if ((k & 7) == 0 && s_i32_mov_sqz_lo(0) >= 2048) break;
            float128 sf = v_convert_bf16_to_f32_all_b((bfloat128)scores_vlm[base + k], 0, (float128){0}, 1, 0);
            int gb = g_start + hit_off_slm[k];
            rem_vec = emit_eq_64(sf.v1, off_v1 + gb, thresh, l, b, out_scores, out_gids,
                                 rem_vec, lane_u, l8, l16, m1, m2, m4, m7);
            rem_vec = emit_eq_64(sf.v2, off_v2 + gb, thresh, l, b, out_scores, out_gids,
                                 rem_vec, lane_u, l8, l16, m1, m2, m4, m7);
        }
        v_f32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_scores, (char)0, (float64)0, SW_FLUSH, (bool256){0}, 0);
        v_i32_st_tnsr_sqz((int5){0, l, b, 0, 0}, out_gids,   (char)1, (int64)0,   SW_FLUSH, (bool256){0}, 0);
    }
}
