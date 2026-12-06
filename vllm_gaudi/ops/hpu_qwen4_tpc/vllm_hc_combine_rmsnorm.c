// Fused HyperConnection residual injection + 4-group GemmaRMSNorm.
// Replaces: reshape + bo*inj + add + cast_f32 + square + mean + rsqrt + mul(w_p1) + cast_bf16.
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   hyper_in: [hc_count * H, T] BF16  (PyTorch [T, 4 * 2048])
//   prev_out: [H, T] BF16             (PyTorch [T, 2048], dummy [1, 1] if has_prev==0)
//   prev_inj: [hc_count, T] BF16      (PyTorch [T, 4], dummy [1, 1] if has_inj==0)
//   w_p1:     [hc_count * H] FP32     (precomputed 1.0 + hc_norm.weight.float())
//
// Outputs:
//   hyper_out: [hc_count * H, T] BF16
//   xn_out:    [hc_count * H, T] BF16
//
// Uses full-width 128-BF16 vector loads (v_bf16_ld_tnsr_b + v_convert_bf16_to_f32_all_b)
// and only 12 KiB VLM (fits in Gaudi2 small VLM with zero spills!), caching w_p1[s] once
// per stream across all rows assigned to each of the 24 TPC cores.
__local__ bfloat128 grp_bf[24];
__local__ bfloat128 w_bf_vlm[24];

static inline float64 ld_bf16_scalar_bcast(int5 pos, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(pos, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    float64 f = v_convert_bf16_to_f32_b(u, 0, 0, 1, 0);
    const int writes = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    float64 g = v_f32_mov_dual_group_all_b(f, 0xffffffff, 0, 0, 0, 0, writes, 0);
    return v_f32_shuffle_b(g, (unsigned char)128, 0, 0);
}

static inline bfloat128 ld_w_as_bf128(int col, tensor w_p1) {
    float64 w0 = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, w_p1);
    float64 w1 = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, w_p1);
    return v_convert_f32_to_bf16_all_b((float128){w0, w1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
}

void main(tensor hyper_in, tensor prev_out, tensor prev_inj, tensor w_p1,
          tensor hyper_out, tensor xn_out,
          int hidden_size, int hc_count, int rows, int has_prev, int has_inj,
          float eps, int mode_per_row) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = hidden_size >> 7;
    const float inv_h = 1.0f / (float)hidden_size;

    if (mode_per_row) {
        for (int s = 0; s < hc_count; ++s) {
            const int base = s * hidden_size;
            for (int j = 0; j < n128; ++j) {
                w_bf_vlm[j] = ld_w_as_bf128(base + j * 128, w_p1);
            }

            for (int r = begin[0]; r < end[0] && r < rows; ++r) {
                float64 inj_f = 1.0f;
                if (has_prev && has_inj) {
                    inj_f = ld_bf16_scalar_bcast((int5){s, r, 0, 0, 0}, prev_inj);
                }

                float64 sq0 = 0.0f, sq1 = 0.0f;
                for (int j = 0; j < n128; ++j) {
                    const int col = base + j * 128;
                    bfloat128 hb = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, hyper_in);
                    float128 xf = v_convert_bf16_to_f32_all_b(hb, 0, (float128){0}, 1, 0);
                    float64 x0 = xf.v1;
                    float64 x1 = xf.v2;
                    if (has_prev) {
                        bfloat128 pb = v_bf16_ld_tnsr_b((int5){j * 128, r, 0, 0, 0}, prev_out);
                        float128 pf = v_convert_bf16_to_f32_all_b(pb, 0, (float128){0}, 1, 0);
                        if (has_inj) {
                            x0 = v_f32_mac_b(pf.v1, inj_f, x0, 0, 1, 0);
                            x1 = v_f32_mac_b(pf.v2, inj_f, x1, 0, 1, 0);
                        } else {
                            x0 = x0 + pf.v1;
                            x1 = x1 + pf.v2;
                        }
                    }
                    bfloat128 xb = v_convert_f32_to_bf16_all_b(
                        (float128){x0, x1}, SW_RHNE, (bfloat128){0}, 1, 0);
                    v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, hyper_out, xb);
                    grp_bf[j] = xb;
                    sq0 = v_f32_mac_b(x0, x0, sq0, 0, 1, 0);
                    sq1 = v_f32_mac_b(x1, x1, sq1, 0, 1, 0);
                }

                float64 sum_sq = v_f32_reduce_nolut_add(sq0 + sq1);
                float64 rstd = rsqrt_f32(sum_sq * inv_h + eps);

                for (int j = 0; j < n128; ++j) {
                    const int col = base + j * 128;
                    float128 xf = v_convert_bf16_to_f32_all_b(grp_bf[j], 0, (float128){0}, 1, 0);
                    float128 wf = v_convert_bf16_to_f32_all_b(w_bf_vlm[j], 0, (float128){0}, 1, 0);
                    float64 y0 = xf.v1 * rstd * wf.v1;
                    float64 y1 = xf.v2 * rstd * wf.v2;
                    bfloat128 yb = v_convert_f32_to_bf16_all_b(
                        (float128){y0, y1}, SW_RHNE, (bfloat128){0}, 1, 0);
                    v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, xn_out, yb);
                }
            }
        }
        return;
    }

    // Decode / small-batch path: 1D grid over rows * hc_count saturates up to 24 TPC cores!
    const int total_items = rows * hc_count;
    for (int wid = begin[0]; wid < end[0] && wid < total_items; ++wid) {
        const int r = wid >> 2;
        const int s = wid & 3;
        const int base = s * hidden_size;
        float64 inj_f = 1.0f;
        if (has_prev && has_inj) {
            inj_f = ld_bf16_scalar_bcast((int5){s, r, 0, 0, 0}, prev_inj);
        }

        float64 sq0 = 0.0f, sq1 = 0.0f;
        for (int j = 0; j < n128; ++j) {
            const int col = base + j * 128;
            bfloat128 hb = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, hyper_in);
            float128 xf = v_convert_bf16_to_f32_all_b(hb, 0, (float128){0}, 1, 0);
            float64 x0 = xf.v1;
            float64 x1 = xf.v2;
            if (has_prev) {
                bfloat128 pb = v_bf16_ld_tnsr_b((int5){j * 128, r, 0, 0, 0}, prev_out);
                float128 pf = v_convert_bf16_to_f32_all_b(pb, 0, (float128){0}, 1, 0);
                if (has_inj) {
                    x0 = v_f32_mac_b(pf.v1, inj_f, x0, 0, 1, 0);
                    x1 = v_f32_mac_b(pf.v2, inj_f, x1, 0, 1, 0);
                } else {
                    x0 = x0 + pf.v1;
                    x1 = x1 + pf.v2;
                }
            }
            bfloat128 xb = v_convert_f32_to_bf16_all_b(
                (float128){x0, x1}, SW_RHNE, (bfloat128){0}, 1, 0);
            v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, hyper_out, xb);
            grp_bf[j] = xb;
            sq0 = v_f32_mac_b(x0, x0, sq0, 0, 1, 0);
            sq1 = v_f32_mac_b(x1, x1, sq1, 0, 1, 0);
        }

        float64 sum_sq = v_f32_reduce_nolut_add(sq0 + sq1);
        float64 rstd = rsqrt_f32(sum_sq * inv_h + eps);

        for (int j = 0; j < n128; ++j) {
            const int col = base + j * 128;
            float128 xf = v_convert_bf16_to_f32_all_b(grp_bf[j], 0, (float128){0}, 1, 0);
            bfloat128 wb = ld_w_as_bf128(col, w_p1);
            float128 wf = v_convert_bf16_to_f32_all_b(wb, 0, (float128){0}, 1, 0);
            float64 y0 = xf.v1 * rstd * wf.v1;
            float64 y1 = xf.v2 * rstd * wf.v2;
            bfloat128 yb = v_convert_f32_to_bf16_all_b(
                (float128){y0, y1}, SW_RHNE, (bfloat128){0}, 1, 0);
            v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, xn_out, yb);
        }
    }
}
