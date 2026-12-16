// SPDX-License-Identifier: Apache-2.0
// 24-TPC 0-LUT fused per-row FP8 input quantization + per-core 256-expert histogram.
//
// Tensors (TPC dim order = reversed PyTorch dim order):
//   x_bf16:   [H, T] BF16       (PyTorch [T, H], H % 256 == 0, H <= 4096)
//   topk_ids: [K, T] INT32      (PyTorch [T, K])
//   x_fp8:    [H, T] FP8_143    (PyTorch [T, H])
//   x_scale:  [1, T] FP32       (PyTorch [T, 1])
//   hist:     [256, 24] INT32   (SRAM: per-core expert token counts)
//
// Grid: [24, 1, 1, 1, 1], split_dim=0, num_cores=24 (core c owns [t0, t1)).
#include "direct_common.h"

__local__ bfloat128 qh_row_vlm[32];
__local__ int qh_hist_slm[256];

void main(tensor x_bf16, tensor topk_ids, tensor x_fp8, tensor x_scale,
          tensor hist, int T, int H, int K, float fp8_max, int skip_quant) {
    const int5 begin = get_index_space_offset();
    const int c = begin[0];
    const int n128 = H >> 7;
    const float inv_fp8_max = 1.0f / fp8_max;
    const bfloat b_fp8 = (bfloat)fp8_max;
    const bfloat b_nfp8 = (bfloat)(-fp8_max);
    const bfloat128 zbf = {0};
    const minifloat256 z8 = {0};

    const int t0 = (T * c) / 24;
    const int t1 = (T * (c + 1)) / 24;

    for (int e = 0; e < 256; ++e) {
        qh_hist_slm[e] = 0;
    }

    if (skip_quant != 0) {
        if (K == 8) {
            #pragma loop_unroll(1)
            for (int t = t0; t < t1; ++t) {
                int e0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, t, 0, 0, 0}, topk_ids));
                int e1 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, t, 0, 0, 0}, topk_ids));
                int e2 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, t, 0, 0, 0}, topk_ids));
                int e3 = s_i32_ld_g((__global__ int*)gen_addr((int5){3, t, 0, 0, 0}, topk_ids));
                int e4 = s_i32_ld_g((__global__ int*)gen_addr((int5){4, t, 0, 0, 0}, topk_ids));
                int e5 = s_i32_ld_g((__global__ int*)gen_addr((int5){5, t, 0, 0, 0}, topk_ids));
                int e6 = s_i32_ld_g((__global__ int*)gen_addr((int5){6, t, 0, 0, 0}, topk_ids));
                int e7 = s_i32_ld_g((__global__ int*)gen_addr((int5){7, t, 0, 0, 0}, topk_ids));
                qh_hist_slm[e0 & 255] += 1;
                qh_hist_slm[e1 & 255] += 1;
                qh_hist_slm[e2 & 255] += 1;
                qh_hist_slm[e3 & 255] += 1;
                qh_hist_slm[e4 & 255] += 1;
                qh_hist_slm[e5 & 255] += 1;
                qh_hist_slm[e6 & 255] += 1;
                qh_hist_slm[e7 & 255] += 1;
            }
        } else {
            for (int t = t0; t < t1; ++t) {
                for (int k = 0; k < K; ++k) {
                    int eid = s_i32_ld_g((__global__ int*)gen_addr((int5){k, t, 0, 0, 0}, topk_ids));
                    qh_hist_slm[eid & 255] += 1;
                }
            }
        }
        for (int e = 0; e < 256; e += 4) {
            s_i32_st_tnsr_s((int5){e + 0, c, 0, 0, 0}, hist, qh_hist_slm[e + 0]);
            s_i32_st_tnsr_s((int5){e + 1, c, 0, 0, 0}, hist, qh_hist_slm[e + 1]);
            s_i32_st_tnsr_s((int5){e + 2, c, 0, 0, 0}, hist, qh_hist_slm[e + 2]);
            s_i32_st_tnsr_s((int5){e + 3, c, 0, 0, 0}, hist, qh_hist_slm[e + 3]);
        }
        return;
    }

    for (int t = t0; t < t1; ++t) {
        // 1. 4-Way Interleaved 128-Lane BF16 absmax + VLM cache (0 FP32 converts!)
        bfloat128 m0 = zbf, m1 = zbf, m2 = zbf, m3 = zbf;
        int j = 0;
        for (; j + 3 < n128; j += 4) {
            bfloat128 x0 = v_bf16_ld_tnsr_b((int5){j << 7,       t, 0, 0, 0}, x_bf16);
            bfloat128 x1 = v_bf16_ld_tnsr_b((int5){(j + 1) << 7, t, 0, 0, 0}, x_bf16);
            bfloat128 x2 = v_bf16_ld_tnsr_b((int5){(j + 2) << 7, t, 0, 0, 0}, x_bf16);
            bfloat128 x3 = v_bf16_ld_tnsr_b((int5){(j + 3) << 7, t, 0, 0, 0}, x_bf16);
            qh_row_vlm[j]     = x0;
            qh_row_vlm[j + 1] = x1;
            qh_row_vlm[j + 2] = x2;
            qh_row_vlm[j + 3] = x3;
            m0 = v_bf16_max_b(m0, v_bf16_abs_b(x0, 0, zbf, 1, 0), 0, m0, 1, 0);
            m1 = v_bf16_max_b(m1, v_bf16_abs_b(x1, 0, zbf, 1, 0), 0, m1, 1, 0);
            m2 = v_bf16_max_b(m2, v_bf16_abs_b(x2, 0, zbf, 1, 0), 0, m2, 1, 0);
            m3 = v_bf16_max_b(m3, v_bf16_abs_b(x3, 0, zbf, 1, 0), 0, m3, 1, 0);
        }
        for (; j < n128; ++j) {
            bfloat128 x0 = v_bf16_ld_tnsr_b((int5){j << 7, t, 0, 0, 0}, x_bf16);
            qh_row_vlm[j] = x0;
            m0 = v_bf16_max_b(m0, v_bf16_abs_b(x0, 0, zbf, 1, 0), 0, m0, 1, 0);
        }
        bfloat128 m03 = v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0),
                                     v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0);
        float128 mf = v_convert_bf16_to_f32_all_b(m03, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(mf.v1, mf.v2, 0, mf.v1, 1, 0));
        float64 scale = (amax + 1e-8f) * inv_fp8_max;
        v_f32_st_tnsr_partial((int5){0, t, 0, 0, 0}, x_scale, scale, 0, 0);
        float64 inv_s_f = d_recip_fast(scale);
        bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s_f, inv_s_f}, SW_RHNE, zbf, 1, 0);

        // 2. 4-Way Interleaved Pure-BF16 Scale, Clamp, FP8 E4M3 Quant & Store!
        j = 0;
        for (; j + 3 < n128; j += 4) {
            bfloat128 q0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(qh_row_vlm[j],     inv_b, 0, zbf, 1, 0), b_nfp8, 0, zbf, 1, 0), b_fp8, 0, zbf, 1, 0);
            bfloat128 q1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(qh_row_vlm[j + 1], inv_b, 0, zbf, 1, 0), b_nfp8, 0, zbf, 1, 0), b_fp8, 0, zbf, 1, 0);
            bfloat128 q2 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(qh_row_vlm[j + 2], inv_b, 0, zbf, 1, 0), b_nfp8, 0, zbf, 1, 0), b_fp8, 0, zbf, 1, 0);
            bfloat128 q3 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(qh_row_vlm[j + 3], inv_b, 0, zbf, 1, 0), b_nfp8, 0, zbf, 1, 0), b_fp8, 0, zbf, 1, 0);
            minifloat256 f0 = v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR, z8, 1, 0);
            minifloat256 f1 = v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE | SW_LINEAR, z8, 1, 0);
            v_f8_st_tnsr((int5){j << 7,       t, 0, 0, 0}, x_fp8, f0);
            v_f8_st_tnsr((int5){(j + 2) << 7, t, 0, 0, 0}, x_fp8, f1);
        }
        for (; j < n128; j += 2) {
            bfloat128 q0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(qh_row_vlm[j],     inv_b, 0, zbf, 1, 0), b_nfp8, 0, zbf, 1, 0), b_fp8, 0, zbf, 1, 0);
            bfloat128 q1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(qh_row_vlm[j + 1], inv_b, 0, zbf, 1, 0), b_nfp8, 0, zbf, 1, 0), b_fp8, 0, zbf, 1, 0);
            v_f8_st_tnsr((int5){j << 7, t, 0, 0, 0}, x_fp8,
                         v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR, z8, 1, 0));
        }

        // 3. Per-token topk_ids SLM histogram accumulation.
        for (int k = 0; k < K; ++k) {
            int eid = s_i32_ld_g((__global__ int*)gen_addr((int5){k, t, 0, 0, 0}, topk_ids));
            if (eid >= 0 && eid < 256) {
                qh_hist_slm[eid] += 1;
            }
        }
    }

    // Store SLM histogram [0..255] to hist[:, c] in SRAM.
    for (int e = 0; e < 256; ++e) {
        s_i32_st_tnsr_s((int5){e, c, 0, 0, 0}, hist, qh_hist_slm[e]);
    }
}
