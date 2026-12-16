// SPDX-License-Identifier: Apache-2.0
// 24-TPC Super-Fused In-SRAM Epilogue + MoE SumK + SharedExpert Gate + HC Combine + Grouped Gemma RMSNorm + FP8 Quant!
// Eliminates 120 standalone TPC launches (40 o_proj epilogues + 40 moe_sum_k + 40 se_dn epilogues) AND all s_block_out / s_routed_out SRAM traffic!
//   prev_mode == 0: no prev block output -> Grouped Gemma RMSNorm(s_hyper) + FP8 quant -> s_xn_bf16, s_xn_fp8, s_xn_sc
//   prev_mode == 1: fuse o_proj dequant (raw_o * x_sc * w_sc) -> s_hyper += prev * s_inj -> RMSNorm + FP8 quant
//   prev_mode == 2: fuse sum_k(s_moe_ys) + se_dn * x_sc * w_sc * sigmoid(s_se_gate) -> s_hyper += prev * s_inj -> RMSNorm + FP8 quant
//   prev_mode == 3: fuse sum_k(s_moe_ys) + se_dn * x_sc * w_sc * sigmoid(s_se_gate) -> s_hyper += prev * s_inj ONLY (pre-Layer 1 PLE!)
//   prev_mode == 4: plain BF16 prev_out in raw_o [2048, M] -> s_hyper += raw_o * s_inj -> RMSNorm + FP8 quant (e.g., MTP L40!)
// Grid: [M, 1, 1, 1, 1], num_cores = min(24, M), split_dim = 0.
#include "direct_common.h"

__local__ bfloat128 hcf_nw_vlm[64];    // 16 KiB VLM: hc_norm_w_p1 [4 * 16] BF16
__local__ bfloat128 hcf_wsc_vlm[16];   //  4 KiB VLM: w_sc [2048] BF16 (when prev_mode in {1, 2, 3})
__local__ bfloat128 hcf_prev_vlm[16];  //  4 KiB VLM: fused prev_out [2048] BF16
__local__ bfloat128 hcf_xn_vlm[64];    // 16 KiB VLM: hyper / normalized xn [8192]

#define HCF_SUM64_X4(v0, v1, v2, v3, ms8, ms4, ms2, ms1) do {                          \
    v0 = v0 + v_f32_mov_dual_group_all_b(v0, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);   \
    v1 = v1 + v_f32_mov_dual_group_all_b(v1, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);   \
    v2 = v2 + v_f32_mov_dual_group_all_b(v2, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);   \
    v3 = v3 + v_f32_mov_dual_group_all_b(v3, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);   \
    v0 = v0 + v_f32_mov_dual_group_all_b(v0, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);   \
    v1 = v1 + v_f32_mov_dual_group_all_b(v1, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);   \
    v2 = v2 + v_f32_mov_dual_group_all_b(v2, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);   \
    v3 = v3 + v_f32_mov_dual_group_all_b(v3, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);   \
    v0 = v0 + v_f32_shuffle_b(v0, ms8, 0, 0);                                          \
    v1 = v1 + v_f32_shuffle_b(v1, ms8, 0, 0);                                          \
    v2 = v2 + v_f32_shuffle_b(v2, ms8, 0, 0);                                          \
    v3 = v3 + v_f32_shuffle_b(v3, ms8, 0, 0);                                          \
    v0 = v0 + v_f32_shuffle_b(v0, ms4, 0, 0);                                          \
    v1 = v1 + v_f32_shuffle_b(v1, ms4, 0, 0);                                          \
    v2 = v2 + v_f32_shuffle_b(v2, ms4, 0, 0);                                          \
    v3 = v3 + v_f32_shuffle_b(v3, ms4, 0, 0);                                          \
    v0 = v0 + v_f32_shuffle_b(v0, ms2, 0, 0);                                          \
    v1 = v1 + v_f32_shuffle_b(v1, ms2, 0, 0);                                          \
    v2 = v2 + v_f32_shuffle_b(v2, ms2, 0, 0);                                          \
    v3 = v3 + v_f32_shuffle_b(v3, ms2, 0, 0);                                          \
    v0 = v0 + v_f32_shuffle_b(v0, ms1, 0, 0);                                          \
    v1 = v1 + v_f32_shuffle_b(v1, ms1, 0, 0);                                          \
    v2 = v2 + v_f32_shuffle_b(v2, ms1, 0, 0);                                          \
    v3 = v3 + v_f32_shuffle_b(v3, ms1, 0, 0);                                          \
} while (0)

#define HCF_RSQRT_FAST_X4(x0, x1, x2, x3, y0, y1, y2, y3) do {                         \
    const float64 _th = (float64)1.5f;                                                 \
    const float64 _nh0 = x0 * (-0.5f), _nh1 = x1 * (-0.5f);                            \
    const float64 _nh2 = x2 * (-0.5f), _nh3 = x3 * (-0.5f);                            \
    y0 = as_float64((int64)0x5f375a86 - (as_int64(x0) >> 1));                          \
    y1 = as_float64((int64)0x5f375a86 - (as_int64(x1) >> 1));                          \
    y2 = as_float64((int64)0x5f375a86 - (as_int64(x2) >> 1));                          \
    y3 = as_float64((int64)0x5f375a86 - (as_int64(x3) >> 1));                          \
    float64 _q0 = y0 * y0, _q1 = y1 * y1, _q2 = y2 * y2, _q3 = y3 * y3;                \
    y0 = y0 * v_f32_mac_b(_nh0, _q0, _th, 0, 1, 0);                                    \
    y1 = y1 * v_f32_mac_b(_nh1, _q1, _th, 0, 1, 0);                                    \
    y2 = y2 * v_f32_mac_b(_nh2, _q2, _th, 0, 1, 0);                                    \
    y3 = y3 * v_f32_mac_b(_nh3, _q3, _th, 0, 1, 0);                                    \
    _q0 = y0 * y0; _q1 = y1 * y1; _q2 = y2 * y2; _q3 = y3 * y3;                        \
    y0 = y0 * v_f32_mac_b(_nh0, _q0, _th, 0, 1, 0);                                    \
    y1 = y1 * v_f32_mac_b(_nh1, _q1, _th, 0, 1, 0);                                    \
    y2 = y2 * v_f32_mac_b(_nh2, _q2, _th, 0, 1, 0);                                    \
    y3 = y3 * v_f32_mac_b(_nh3, _q3, _th, 0, 1, 0);                                    \
} while (0)

void main(tensor s_hyper, tensor s_inj, tensor hc_norm_w_p1,
          tensor raw_o, tensor x_sc_t, tensor w_sc_t, tensor s_moe_ys, tensor s_se_gate,
          tensor s_xn_bf16, tensor s_xn_fp8, tensor s_xn_sc,
          int M, int prev_mode, float eps, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < M) ? end[0] : M;
    if (begin[0] >= lim) return;

    const bfloat128 z_bf = {0};
    const minifloat256 z_f8 = {0};
    const float64 v_inv_2048 = (float64)(1.0f / 2048.0f);
    const float64 v_eps = (float64)eps;
    const float inv_fp8_max = 1.0f / fp8_max;
    const bfloat fp8_max_b = (bfloat)fp8_max;
    const bfloat neg_fp8_max_b = (bfloat)(-fp8_max);

    const uint64 lid = as_uint64(read_lane_id_4b_b());
    const uint64 l8 = lid & 7u;
    const uint64 grp = (lid & 8u) << 2;
    const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
    const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);

    if (prev_mode != 3) {
        for (int j = 0; j < 64; ++j) {
            hcf_nw_vlm[j] = v_bf16_ld_tnsr_b((int5){j << 7, 0, 0, 0, 0}, hc_norm_w_p1);
        }
    }
    if (prev_mode == 1 || prev_mode == 2 || prev_mode == 3) {
        for (int j = 0; j < 16; ++j) {
            int c = j << 7;
            float64 w0 = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, w_sc_t);
            float64 w1 = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, w_sc_t);
            hcf_wsc_vlm[j] = v_convert_f32_to_bf16_all_b((float128){w0, w1}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
        }
    }

    for (int t = begin[0]; t < lim; ++t) {
        bfloat128 inj_b0 = z_bf, inj_b1 = z_bf, inj_b2 = z_bf, inj_b3 = z_bf;
        if (prev_mode != 0) {
            float64 inj_v = d_ld_bf16_linear_f32((int5){0, t, 0, 0, 0}, s_inj);
            float64 i0 = d_bcast_lane64(inj_v, 0);
            float64 i1 = d_bcast_lane64(inj_v, 1);
            float64 i2 = d_bcast_lane64(inj_v, 2);
            float64 i3 = d_bcast_lane64(inj_v, 3);
            inj_b0 = v_convert_f32_to_bf16_all_b((float128){i0, i0}, SW_RHNE, z_bf, 1, 0);
            inj_b1 = v_convert_f32_to_bf16_all_b((float128){i1, i1}, SW_RHNE, z_bf, 1, 0);
            inj_b2 = v_convert_f32_to_bf16_all_b((float128){i2, i2}, SW_RHNE, z_bf, 1, 0);
            inj_b3 = v_convert_f32_to_bf16_all_b((float128){i3, i3}, SW_RHNE, z_bf, 1, 0);

            if (prev_mode == 1) {
                float64 xsc = d_bcast_lane64(v_f32_ld_tnsr_b((int5){t, 0, 0, 0, 0}, x_sc_t), 0);
                bfloat128 xsc_b = v_convert_f32_to_bf16_all_b((float128){xsc, xsc}, SW_RHNE, z_bf, 1, 0);
                for (int j = 0; j < 16; j += 2) {
                    bfloat128 s0 = v_bf16_mul_b(hcf_wsc_vlm[j],     xsc_b, 0, z_bf, 1, 0);
                    bfloat128 s1 = v_bf16_mul_b(hcf_wsc_vlm[j + 1], xsc_b, 0, z_bf, 1, 0);
                    bfloat128 y0 = v_bf16_ld_tnsr_b((int5){j << 7,       t, 0, 0, 0}, raw_o);
                    bfloat128 y1 = v_bf16_ld_tnsr_b((int5){(j + 1) << 7, t, 0, 0, 0}, raw_o);
                    hcf_prev_vlm[j]     = v_bf16_mul_b(y0, s0, 0, z_bf, 1, 0);
                    hcf_prev_vlm[j + 1] = v_bf16_mul_b(y1, s1, 0, z_bf, 1, 0);
                }
            } else if (prev_mode == 2 || prev_mode == 3) {
                float64 xsc = d_bcast_lane64(v_f32_ld_tnsr_b((int5){t, 0, 0, 0, 0}, x_sc_t), 0);
                float64 g_v = d_ld_bf16_linear_f32((int5){0, t, 0, 0, 0}, s_se_gate);
                float64 sig = d_sigmoid_fast(d_bcast_lane64(g_v, 0));
                float64 eff_sc = xsc * sig;
                bfloat128 xsc_b = v_convert_f32_to_bf16_all_b((float128){eff_sc, eff_sc}, SW_RHNE, z_bf, 1, 0);
                for (int j = 0; j < 16; ++j) {
                    int col = j << 7;
                    float128 a0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 0, t, 0, 0}, s_moe_ys), 0, (float128){0}, 1, 0);
                    float128 a1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 1, t, 0, 0}, s_moe_ys), 0, (float128){0}, 1, 0);
                    float128 a2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 2, t, 0, 0}, s_moe_ys), 0, (float128){0}, 1, 0);
                    float128 a3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 3, t, 0, 0}, s_moe_ys), 0, (float128){0}, 1, 0);
                    float64 s_lo = (a0.v1 + a1.v1) + (a2.v1 + a3.v1);
                    float64 s_hi = (a0.v2 + a1.v2) + (a2.v2 + a3.v2);
                    float128 a4 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 4, t, 0, 0}, s_moe_ys), 0, (float128){0}, 1, 0);
                    float128 a5 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 5, t, 0, 0}, s_moe_ys), 0, (float128){0}, 1, 0);
                    float128 a6 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 6, t, 0, 0}, s_moe_ys), 0, (float128){0}, 1, 0);
                    float128 a7 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 7, t, 0, 0}, s_moe_ys), 0, (float128){0}, 1, 0);
                    s_lo = s_lo + ((a4.v1 + a5.v1) + (a6.v1 + a7.v1));
                    s_hi = s_hi + ((a4.v2 + a5.v2) + (a6.v2 + a7.v2));
                    bfloat128 rt_b = v_convert_f32_to_bf16_all_b((float128){s_lo, s_hi}, SW_RHNE, z_bf, 1, 0);
                    bfloat128 se_s = v_bf16_mul_b(hcf_wsc_vlm[j], xsc_b, 0, z_bf, 1, 0);
                    bfloat128 se_y = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, t, 0, 0, 0}, raw_o), se_s, 0, z_bf, 1, 0);
                    hcf_prev_vlm[j] = v_bf16_add_b(rt_b, se_y, 0, z_bf, 1, 0);
                }
            } else {
                // prev_mode == 4 or 5: plain BF16 prev_out in raw_o
                for (int j = 0; j < 16; j += 2) {
                    hcf_prev_vlm[j]     = v_bf16_ld_tnsr_b((int5){j << 7,       t, 0, 0, 0}, raw_o);
                    hcf_prev_vlm[j + 1] = v_bf16_ld_tnsr_b((int5){(j + 1) << 7, t, 0, 0, 0}, raw_o);
                }
            }
        }

        if (prev_mode == 3 || prev_mode == 5) {
            // Pre-Layer 1 PLE standalone combine ONLY!
            for (int j = 0; j < 16; ++j) {
                const int col = j << 7;
                bfloat128 p = hcf_prev_vlm[j];
                bfloat128 h0 = v_bf16_mac_b(p, inj_b0, v_bf16_ld_tnsr_b((int5){col,        t, 0, 0, 0}, s_hyper), 0, 1, 0);
                bfloat128 h1 = v_bf16_mac_b(p, inj_b1, v_bf16_ld_tnsr_b((int5){col + 2048, t, 0, 0, 0}, s_hyper), 0, 1, 0);
                bfloat128 h2 = v_bf16_mac_b(p, inj_b2, v_bf16_ld_tnsr_b((int5){col + 4096, t, 0, 0, 0}, s_hyper), 0, 1, 0);
                bfloat128 h3 = v_bf16_mac_b(p, inj_b3, v_bf16_ld_tnsr_b((int5){col + 6144, t, 0, 0, 0}, s_hyper), 0, 1, 0);
                v_bf16_st_tnsr((int5){col,        t, 0, 0, 0}, s_hyper, h0);
                v_bf16_st_tnsr((int5){col + 2048, t, 0, 0, 0}, s_hyper, h1);
                v_bf16_st_tnsr((int5){col + 4096, t, 0, 0, 0}, s_hyper, h2);
                v_bf16_st_tnsr((int5){col + 6144, t, 0, 0, 0}, s_hyper, h3);
            }
            continue;
        }

        // Pass 1: Combine + sum-of-squares across ALL 4 streams interleaved
        float64 ss0 = (float64)0.0f, ss1 = (float64)0.0f, ss2 = (float64)0.0f, ss3 = (float64)0.0f;
        float64 tt0 = (float64)0.0f, tt1 = (float64)0.0f, tt2 = (float64)0.0f, tt3 = (float64)0.0f;
        if (prev_mode != 0) {
            for (int j = 0; j < 16; ++j) {
                const int col = j << 7;
                bfloat128 p = hcf_prev_vlm[j];
                bfloat128 h0 = v_bf16_mac_b(p, inj_b0, v_bf16_ld_tnsr_b((int5){col,        t, 0, 0, 0}, s_hyper), 0, 1, 0);
                bfloat128 h1 = v_bf16_mac_b(p, inj_b1, v_bf16_ld_tnsr_b((int5){col + 2048, t, 0, 0, 0}, s_hyper), 0, 1, 0);
                bfloat128 h2 = v_bf16_mac_b(p, inj_b2, v_bf16_ld_tnsr_b((int5){col + 4096, t, 0, 0, 0}, s_hyper), 0, 1, 0);
                bfloat128 h3 = v_bf16_mac_b(p, inj_b3, v_bf16_ld_tnsr_b((int5){col + 6144, t, 0, 0, 0}, s_hyper), 0, 1, 0);
                v_bf16_st_tnsr((int5){col,        t, 0, 0, 0}, s_hyper, h0);
                v_bf16_st_tnsr((int5){col + 2048, t, 0, 0, 0}, s_hyper, h1);
                v_bf16_st_tnsr((int5){col + 4096, t, 0, 0, 0}, s_hyper, h2);
                v_bf16_st_tnsr((int5){col + 6144, t, 0, 0, 0}, s_hyper, h3);
                hcf_xn_vlm[j]      = h0;
                hcf_xn_vlm[j + 16] = h1;
                hcf_xn_vlm[j + 32] = h2;
                hcf_xn_vlm[j + 48] = h3;
                float128 f0 = v_convert_bf16_to_f32_all_b(h0, 0, (float128){0}, 1, 0);
                float128 f1 = v_convert_bf16_to_f32_all_b(h1, 0, (float128){0}, 1, 0);
                float128 f2 = v_convert_bf16_to_f32_all_b(h2, 0, (float128){0}, 1, 0);
                float128 f3 = v_convert_bf16_to_f32_all_b(h3, 0, (float128){0}, 1, 0);
                ss0 = v_f32_mac_b(f0.v1, f0.v1, ss0, 0, 1, 0);
                tt0 = v_f32_mac_b(f0.v2, f0.v2, tt0, 0, 1, 0);
                ss1 = v_f32_mac_b(f1.v1, f1.v1, ss1, 0, 1, 0);
                tt1 = v_f32_mac_b(f1.v2, f1.v2, tt1, 0, 1, 0);
                ss2 = v_f32_mac_b(f2.v1, f2.v1, ss2, 0, 1, 0);
                tt2 = v_f32_mac_b(f2.v2, f2.v2, tt2, 0, 1, 0);
                ss3 = v_f32_mac_b(f3.v1, f3.v1, ss3, 0, 1, 0);
                tt3 = v_f32_mac_b(f3.v2, f3.v2, tt3, 0, 1, 0);
            }
        } else {
            for (int j = 0; j < 16; ++j) {
                const int col = j << 7;
                bfloat128 h0 = v_bf16_ld_tnsr_b((int5){col,        t, 0, 0, 0}, s_hyper);
                bfloat128 h1 = v_bf16_ld_tnsr_b((int5){col + 2048, t, 0, 0, 0}, s_hyper);
                bfloat128 h2 = v_bf16_ld_tnsr_b((int5){col + 4096, t, 0, 0, 0}, s_hyper);
                bfloat128 h3 = v_bf16_ld_tnsr_b((int5){col + 6144, t, 0, 0, 0}, s_hyper);
                hcf_xn_vlm[j]      = h0;
                hcf_xn_vlm[j + 16] = h1;
                hcf_xn_vlm[j + 32] = h2;
                hcf_xn_vlm[j + 48] = h3;
                float128 f0 = v_convert_bf16_to_f32_all_b(h0, 0, (float128){0}, 1, 0);
                float128 f1 = v_convert_bf16_to_f32_all_b(h1, 0, (float128){0}, 1, 0);
                float128 f2 = v_convert_bf16_to_f32_all_b(h2, 0, (float128){0}, 1, 0);
                float128 f3 = v_convert_bf16_to_f32_all_b(h3, 0, (float128){0}, 1, 0);
                ss0 = v_f32_mac_b(f0.v1, f0.v1, ss0, 0, 1, 0);
                tt0 = v_f32_mac_b(f0.v2, f0.v2, tt0, 0, 1, 0);
                ss1 = v_f32_mac_b(f1.v1, f1.v1, ss1, 0, 1, 0);
                tt1 = v_f32_mac_b(f1.v2, f1.v2, tt1, 0, 1, 0);
                ss2 = v_f32_mac_b(f2.v1, f2.v1, ss2, 0, 1, 0);
                tt2 = v_f32_mac_b(f2.v2, f2.v2, tt2, 0, 1, 0);
                ss3 = v_f32_mac_b(f3.v1, f3.v1, ss3, 0, 1, 0);
                tt3 = v_f32_mac_b(f3.v2, f3.v2, tt3, 0, 1, 0);
            }
        }
        ss0 = ss0 + tt0; ss1 = ss1 + tt1; ss2 = ss2 + tt2; ss3 = ss3 + tt3;
        HCF_SUM64_X4(ss0, ss1, ss2, ss3, ms8, ms4, ms2, ms1);
        float64 var0 = v_f32_mac_b(ss0, v_inv_2048, v_eps, 0, 1, 0);
        float64 var1 = v_f32_mac_b(ss1, v_inv_2048, v_eps, 0, 1, 0);
        float64 var2 = v_f32_mac_b(ss2, v_inv_2048, v_eps, 0, 1, 0);
        float64 var3 = v_f32_mac_b(ss3, v_inv_2048, v_eps, 0, 1, 0);
        float64 r0, r1, r2, r3;
        HCF_RSQRT_FAST_X4(var0, var1, var2, var3, r0, r1, r2, r3);
        bfloat128 rb0 = v_convert_f32_to_bf16_all_b((float128){r0, r0}, SW_RHNE, z_bf, 1, 0);
        bfloat128 rb1 = v_convert_f32_to_bf16_all_b((float128){r1, r1}, SW_RHNE, z_bf, 1, 0);
        bfloat128 rb2 = v_convert_f32_to_bf16_all_b((float128){r2, r2}, SW_RHNE, z_bf, 1, 0);
        bfloat128 rb3 = v_convert_f32_to_bf16_all_b((float128){r3, r3}, SW_RHNE, z_bf, 1, 0);

        // Pass 2: Normalize all 4 streams interleaved -> store s_xn_bf16 + track 4-way absmax!
        bfloat128 am0 = z_bf, am1 = z_bf, am2 = z_bf, am3 = z_bf;
        for (int j = 0; j < 16; ++j) {
            const int col = j << 7;
            bfloat128 s0 = v_bf16_mul_b(hcf_nw_vlm[j],      rb0, 0, z_bf, 1, 0);
            bfloat128 s1 = v_bf16_mul_b(hcf_nw_vlm[j + 16], rb1, 0, z_bf, 1, 0);
            bfloat128 s2 = v_bf16_mul_b(hcf_nw_vlm[j + 32], rb2, 0, z_bf, 1, 0);
            bfloat128 s3 = v_bf16_mul_b(hcf_nw_vlm[j + 48], rb3, 0, z_bf, 1, 0);
            bfloat128 x0 = v_bf16_mul_b(hcf_xn_vlm[j],      s0, 0, z_bf, 1, 0);
            bfloat128 x1 = v_bf16_mul_b(hcf_xn_vlm[j + 16], s1, 0, z_bf, 1, 0);
            bfloat128 x2 = v_bf16_mul_b(hcf_xn_vlm[j + 32], s2, 0, z_bf, 1, 0);
            bfloat128 x3 = v_bf16_mul_b(hcf_xn_vlm[j + 48], s3, 0, z_bf, 1, 0);
            hcf_xn_vlm[j]      = x0;
            hcf_xn_vlm[j + 16] = x1;
            hcf_xn_vlm[j + 32] = x2;
            hcf_xn_vlm[j + 48] = x3;
            v_bf16_st_tnsr((int5){col,        t, 0, 0, 0}, s_xn_bf16, x0);
            v_bf16_st_tnsr((int5){col + 2048, t, 0, 0, 0}, s_xn_bf16, x1);
            v_bf16_st_tnsr((int5){col + 4096, t, 0, 0, 0}, s_xn_bf16, x2);
            v_bf16_st_tnsr((int5){col + 6144, t, 0, 0, 0}, s_xn_bf16, x3);
            am0 = v_bf16_max_b(am0, v_bf16_abs_b(x0, 0, z_bf, 1, 0), 0, am0, 1, 0);
            am1 = v_bf16_max_b(am1, v_bf16_abs_b(x1, 0, z_bf, 1, 0), 0, am1, 1, 0);
            am2 = v_bf16_max_b(am2, v_bf16_abs_b(x2, 0, z_bf, 1, 0), 0, am2, 1, 0);
            am3 = v_bf16_max_b(am3, v_bf16_abs_b(x3, 0, z_bf, 1, 0), 0, am3, 1, 0);
        }
        bfloat128 amax_all = v_bf16_max_b(v_bf16_max_b(am0, am1, 0, am0, 1, 0),
                                          v_bf16_max_b(am2, am3, 0, am2, 1, 0), 0, am0, 1, 0);
        float128 af = v_convert_bf16_to_f32_all_b(amax_all, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(af.v1, af.v2, 0, af.v1, 1, 0));
        float64 sc = (amax + (float64)1e-8f) * (float64)inv_fp8_max;
        v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, s_xn_sc, sc, 0, 0);

        // Pass 3: 4-way unrolled per-row FP8 E4M3 quantization -> SRAM s_xn_fp8!
        float64 inv_s = d_recip_fast(sc);
        bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, z_bf, 1, 0);
        for (int j = 0; j < 64; j += 4) {
            bfloat128 m0 = v_bf16_mul_b(hcf_xn_vlm[j],     inv_b, 0, z_bf, 1, 0);
            bfloat128 m1 = v_bf16_mul_b(hcf_xn_vlm[j + 1], inv_b, 0, z_bf, 1, 0);
            bfloat128 m2 = v_bf16_mul_b(hcf_xn_vlm[j + 2], inv_b, 0, z_bf, 1, 0);
            bfloat128 m3 = v_bf16_mul_b(hcf_xn_vlm[j + 3], inv_b, 0, z_bf, 1, 0);
            bfloat128 q0 = v_bf16_min_b(v_bf16_max_b(m0, neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
            bfloat128 q1 = v_bf16_min_b(v_bf16_max_b(m1, neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
            bfloat128 q2 = v_bf16_min_b(v_bf16_max_b(m2, neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
            bfloat128 q3 = v_bf16_min_b(v_bf16_max_b(m3, neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
            minifloat256 f8_0 = v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE, z_f8, 1, 0);
            minifloat256 f8_1 = v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE, z_f8, 1, 0);
            v_f8_st_tnsr((int5){j << 7,       t, 0, 0, 0}, s_xn_fp8, f8_0);
            v_f8_st_tnsr((int5){(j + 2) << 7, t, 0, 0, 0}, s_xn_fp8, f8_1);
        }
    }
}
