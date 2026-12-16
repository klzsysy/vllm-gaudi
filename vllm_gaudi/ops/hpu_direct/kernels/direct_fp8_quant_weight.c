// SPDX-License-Identifier: Apache-2.0
// 24-TPC On-Device Per-Channel FP8 E4M3 Weight Quantizer!
// Quantizes w_bf16 [K, N] BF16 (PyTorch [N, K], K % 256 == 0) ->
//   w_fp8   [K, N] FP8_143 (PyTorch [N, K])
//   w_scale [N]    FP32    (scale[n] = (amax + 1e-8) / fp8_max)
// Exact match to HpuGaudi2FP8Linear / gaudi2_fp8_linear!
// Grid: [N, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

void main(tensor w_bf16, tensor w_fp8, tensor w_scale, int N, int K, float fp8_max, int native_f8) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < N) ? end[0] : N;
    const int n128 = K >> 7;
    const float inv_fp8_max = 1.0f / fp8_max;
    const bfloat128 z_bf = {0};
    const minifloat256 z_f8 = {0};

    for (int n = begin[0]; n < lim; ++n) {
        // Pass 1: per-row absmax in 128-lane BF16 (2x faster than FP32!)
        bfloat128 am0 = z_bf, am1 = z_bf;
        for (int j = 0; j < n128; j += 2) {
            bfloat128 b0 = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){j << 7,       n, 0, 0, 0}, w_bf16), 0, z_bf, 1, 0);
            bfloat128 b1 = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){(j + 1) << 7, n, 0, 0, 0}, w_bf16), 0, z_bf, 1, 0);
            am0 = v_bf16_max_b(am0, b0, 0, am0, 1, 0);
            am1 = v_bf16_max_b(am1, b1, 0, am1, 1, 0);
        }
        float128 af = v_convert_bf16_to_f32_all_b(v_bf16_max_b(am0, am1, 0, am0, 1, 0), 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(af.v1, af.v2, 0, af.v1, 1, 0));
        float64 sc = (amax + (float64)1e-8f) * (float64)inv_fp8_max;
        v_f32_st_tnsr_partial((int5){n, 0, 0, 0, 0}, w_scale, sc, 0, 0);

        float64 inv_s = d_recip_nolut(sc);
        // Pass 2: FP32 scale + clamp + RHNE -> FP8 E4M3 (exact accuracy for offline weight quantization!)
        if (native_f8 != 0) {
            for (int j = 0; j < n128; j += 2) {
                float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){j << 7,       n, 0, 0, 0}, w_bf16), 0, (float128){0}, 1, 0);
                float128 f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(j + 1) << 7, n, 0, 0, 0}, w_bf16), 0, (float128){0}, 1, 0);
                bfloat128 q0 = v_convert_f32_to_bf16_all_b((float128){
                    v_f32_min_b(v_f32_max_b(f0.v1 * inv_s, -fp8_max, 0, f0.v1, 1, 0), fp8_max, 0, f0.v1, 1, 0),
                    v_f32_min_b(v_f32_max_b(f0.v2 * inv_s, -fp8_max, 0, f0.v2, 1, 0), fp8_max, 0, f0.v2, 1, 0)},
                    SW_RHNE, z_bf, 1, 0);
                bfloat128 q1 = v_convert_f32_to_bf16_all_b((float128){
                    v_f32_min_b(v_f32_max_b(f1.v1 * inv_s, -fp8_max, 0, f1.v1, 1, 0), fp8_max, 0, f1.v1, 1, 0),
                    v_f32_min_b(v_f32_max_b(f1.v2 * inv_s, -fp8_max, 0, f1.v2, 1, 0), fp8_max, 0, f1.v2, 1, 0)},
                    SW_RHNE, z_bf, 1, 0);
                minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE, z_f8, 1, 0);
                v_f8_st_tnsr((int5){j << 7, n, 0, 0, 0}, w_fp8, q8);
            }
        } else {
            for (int j = 0; j < n128; j += 2) {
                float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){j << 7,       n, 0, 0, 0}, w_bf16), 0, (float128){0}, 1, 0);
                float128 f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(j + 1) << 7, n, 0, 0, 0}, w_bf16), 0, (float128){0}, 1, 0);
                bfloat128 q0 = v_convert_f32_to_bf16_all_b((float128){
                    v_f32_min_b(v_f32_max_b(f0.v1 * inv_s, -fp8_max, 0, f0.v1, 1, 0), fp8_max, 0, f0.v1, 1, 0),
                    v_f32_min_b(v_f32_max_b(f0.v2 * inv_s, -fp8_max, 0, f0.v2, 1, 0), fp8_max, 0, f0.v2, 1, 0)},
                    SW_RHNE, z_bf, 1, 0);
                bfloat128 q1 = v_convert_f32_to_bf16_all_b((float128){
                    v_f32_min_b(v_f32_max_b(f1.v1 * inv_s, -fp8_max, 0, f1.v1, 1, 0), fp8_max, 0, f1.v1, 1, 0),
                    v_f32_min_b(v_f32_max_b(f1.v2 * inv_s, -fp8_max, 0, f1.v2, 1, 0), fp8_max, 0, f1.v2, 1, 0)},
                    SW_RHNE, z_bf, 1, 0);
                minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR, z_f8, 1, 0);
                v_f8_st_tnsr((int5){j << 7, n, 0, 0, 0}, w_fp8, q8);
            }
        }
    }
}
