// SPDX-License-Identifier: Apache-2.0
// 24-TPC 0-LUT 4x-Unrolled Sequential K-Reduction (y_partials[H, K, T] -> out[H, T]).
// Processes 512 BF16 (1 KiB) per loop iter (4 iters for H=2048) to saturate HBM read bandwidth!
#include "direct_common.h"

void main(tensor y_partials, tensor out_bf16, int T, int K, int H, int add_res) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < T) ? end[0] : T;
    const int n512 = H >> 9;  // 4 for H=2048
    const bfloat128 zbf = {0};

    if (K == 8) {
        // Pure 128-lane BF16 balanced pairwise tree add (3.3x fewer VPU ops, 0 converts, 100% HBM BW floor!)
        for (int t = begin[0]; t < lim; ++t) {
            #pragma loop_unroll(1)
            for (int g = 0; g < n512; ++g) {
                const int c0 = g << 9;
                const int c1 = c0 + 128;
                const int c2 = c0 + 256;
                const int c3 = c0 + 384;
                bfloat128 a0 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c0, 0, t, 0, 0}, y_partials),
                                            v_bf16_ld_tnsr_b((int5){c0, 1, t, 0, 0}, y_partials), 0, zbf, 1, 0);
                bfloat128 a1 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c1, 0, t, 0, 0}, y_partials),
                                            v_bf16_ld_tnsr_b((int5){c1, 1, t, 0, 0}, y_partials), 0, zbf, 1, 0);
                bfloat128 a2 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c2, 0, t, 0, 0}, y_partials),
                                            v_bf16_ld_tnsr_b((int5){c2, 1, t, 0, 0}, y_partials), 0, zbf, 1, 0);
                bfloat128 a3 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c3, 0, t, 0, 0}, y_partials),
                                            v_bf16_ld_tnsr_b((int5){c3, 1, t, 0, 0}, y_partials), 0, zbf, 1, 0);

                bfloat128 b0 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c0, 2, t, 0, 0}, y_partials),
                                            v_bf16_ld_tnsr_b((int5){c0, 3, t, 0, 0}, y_partials), 0, zbf, 1, 0);
                bfloat128 b1 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c1, 2, t, 0, 0}, y_partials),
                                            v_bf16_ld_tnsr_b((int5){c1, 3, t, 0, 0}, y_partials), 0, zbf, 1, 0);
                bfloat128 b2 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c2, 2, t, 0, 0}, y_partials),
                                            v_bf16_ld_tnsr_b((int5){c2, 3, t, 0, 0}, y_partials), 0, zbf, 1, 0);
                bfloat128 b3 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c3, 2, t, 0, 0}, y_partials),
                                            v_bf16_ld_tnsr_b((int5){c3, 3, t, 0, 0}, y_partials), 0, zbf, 1, 0);
                a0 = v_bf16_add_b(a0, b0, 0, zbf, 1, 0);
                a1 = v_bf16_add_b(a1, b1, 0, zbf, 1, 0);
                a2 = v_bf16_add_b(a2, b2, 0, zbf, 1, 0);
                a3 = v_bf16_add_b(a3, b3, 0, zbf, 1, 0);

                b0 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c0, 4, t, 0, 0}, y_partials),
                                  v_bf16_ld_tnsr_b((int5){c0, 5, t, 0, 0}, y_partials), 0, zbf, 1, 0);
                b1 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c1, 4, t, 0, 0}, y_partials),
                                  v_bf16_ld_tnsr_b((int5){c1, 5, t, 0, 0}, y_partials), 0, zbf, 1, 0);
                b2 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c2, 4, t, 0, 0}, y_partials),
                                  v_bf16_ld_tnsr_b((int5){c2, 5, t, 0, 0}, y_partials), 0, zbf, 1, 0);
                b3 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c3, 4, t, 0, 0}, y_partials),
                                  v_bf16_ld_tnsr_b((int5){c3, 5, t, 0, 0}, y_partials), 0, zbf, 1, 0);

                bfloat128 d0 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c0, 6, t, 0, 0}, y_partials),
                                            v_bf16_ld_tnsr_b((int5){c0, 7, t, 0, 0}, y_partials), 0, zbf, 1, 0);
                bfloat128 d1 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c1, 6, t, 0, 0}, y_partials),
                                            v_bf16_ld_tnsr_b((int5){c1, 7, t, 0, 0}, y_partials), 0, zbf, 1, 0);
                bfloat128 d2 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c2, 6, t, 0, 0}, y_partials),
                                            v_bf16_ld_tnsr_b((int5){c2, 7, t, 0, 0}, y_partials), 0, zbf, 1, 0);
                bfloat128 d3 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){c3, 6, t, 0, 0}, y_partials),
                                            v_bf16_ld_tnsr_b((int5){c3, 7, t, 0, 0}, y_partials), 0, zbf, 1, 0);
                b0 = v_bf16_add_b(b0, d0, 0, zbf, 1, 0);
                b1 = v_bf16_add_b(b1, d1, 0, zbf, 1, 0);
                b2 = v_bf16_add_b(b2, d2, 0, zbf, 1, 0);
                b3 = v_bf16_add_b(b3, d3, 0, zbf, 1, 0);

                bfloat128 r0 = v_bf16_add_b(a0, b0, 0, zbf, 1, 0);
                bfloat128 r1 = v_bf16_add_b(a1, b1, 0, zbf, 1, 0);
                bfloat128 r2 = v_bf16_add_b(a2, b2, 0, zbf, 1, 0);
                bfloat128 r3 = v_bf16_add_b(a3, b3, 0, zbf, 1, 0);
                if (add_res) {
                    r0 = v_bf16_add_b(r0, v_bf16_ld_tnsr_b((int5){c0, t, 0, 0, 0}, out_bf16), 0, zbf, 1, 0);
                    r1 = v_bf16_add_b(r1, v_bf16_ld_tnsr_b((int5){c1, t, 0, 0, 0}, out_bf16), 0, zbf, 1, 0);
                    r2 = v_bf16_add_b(r2, v_bf16_ld_tnsr_b((int5){c2, t, 0, 0, 0}, out_bf16), 0, zbf, 1, 0);
                    r3 = v_bf16_add_b(r3, v_bf16_ld_tnsr_b((int5){c3, t, 0, 0, 0}, out_bf16), 0, zbf, 1, 0);
                }
                v_bf16_st_tnsr((int5){c0, t, 0, 0, 0}, out_bf16, r0);
                v_bf16_st_tnsr((int5){c1, t, 0, 0, 0}, out_bf16, r1);
                v_bf16_st_tnsr((int5){c2, t, 0, 0, 0}, out_bf16, r2);
                v_bf16_st_tnsr((int5){c3, t, 0, 0, 0}, out_bf16, r3);
            }
        }
        return;
    }

    for (int t = begin[0]; t < lim; ++t) {
        for (int g = 0; g < n512; ++g) {
            int c0 = g * 512;
            int c1 = c0 + 128;
            int c2 = c0 + 256;
            int c3 = c0 + 384;

            bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0, 0, t, 0, 0}, y_partials);
            bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c1, 0, t, 0, 0}, y_partials);
            bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c2, 0, t, 0, 0}, y_partials);
            bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c3, 0, t, 0, 0}, y_partials);
            float128 a0 = v_convert_bf16_to_f32_all_b(b0, 0, (float128){0}, 1, 0);
            float128 a1 = v_convert_bf16_to_f32_all_b(b1, 0, (float128){0}, 1, 0);
            float128 a2 = v_convert_bf16_to_f32_all_b(b2, 0, (float128){0}, 1, 0);
            float128 a3 = v_convert_bf16_to_f32_all_b(b3, 0, (float128){0}, 1, 0);

            for (int k = 1; k < K; ++k) {
                b0 = v_bf16_ld_tnsr_b((int5){c0, k, t, 0, 0}, y_partials);
                b1 = v_bf16_ld_tnsr_b((int5){c1, k, t, 0, 0}, y_partials);
                b2 = v_bf16_ld_tnsr_b((int5){c2, k, t, 0, 0}, y_partials);
                b3 = v_bf16_ld_tnsr_b((int5){c3, k, t, 0, 0}, y_partials);
                float128 f0 = v_convert_bf16_to_f32_all_b(b0, 0, (float128){0}, 1, 0);
                float128 f1 = v_convert_bf16_to_f32_all_b(b1, 0, (float128){0}, 1, 0);
                float128 f2 = v_convert_bf16_to_f32_all_b(b2, 0, (float128){0}, 1, 0);
                float128 f3 = v_convert_bf16_to_f32_all_b(b3, 0, (float128){0}, 1, 0);
                a0.v1 = a0.v1 + f0.v1; a0.v2 = a0.v2 + f0.v2;
                a1.v1 = a1.v1 + f1.v1; a1.v2 = a1.v2 + f1.v2;
                a2.v1 = a2.v1 + f2.v1; a2.v2 = a2.v2 + f2.v2;
                a3.v1 = a3.v1 + f3.v1; a3.v2 = a3.v2 + f3.v2;
            }
            if (add_res) {
                float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, t, 0, 0, 0}, out_bf16), 0, (float128){0}, 1, 0);
                float128 f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, t, 0, 0, 0}, out_bf16), 0, (float128){0}, 1, 0);
                float128 f2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c2, t, 0, 0, 0}, out_bf16), 0, (float128){0}, 1, 0);
                float128 f3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c3, t, 0, 0, 0}, out_bf16), 0, (float128){0}, 1, 0);
                a0.v1 = a0.v1 + f0.v1; a0.v2 = a0.v2 + f0.v2;
                a1.v1 = a1.v1 + f1.v1; a1.v2 = a1.v2 + f1.v2;
                a2.v1 = a2.v1 + f2.v1; a2.v2 = a2.v2 + f2.v2;
                a3.v1 = a3.v1 + f3.v1; a3.v2 = a3.v2 + f3.v2;
            }

            v_bf16_st_tnsr((int5){c0, t, 0, 0, 0}, out_bf16,
                           v_convert_f32_to_bf16_all_b(a0, SW_RHNE, (bfloat128){0}, 1, 0));
            v_bf16_st_tnsr((int5){c1, t, 0, 0, 0}, out_bf16,
                           v_convert_f32_to_bf16_all_b(a1, SW_RHNE, (bfloat128){0}, 1, 0));
            v_bf16_st_tnsr((int5){c2, t, 0, 0, 0}, out_bf16,
                           v_convert_f32_to_bf16_all_b(a2, SW_RHNE, (bfloat128){0}, 1, 0));
            v_bf16_st_tnsr((int5){c3, t, 0, 0, 0}, out_bf16,
                           v_convert_f32_to_bf16_all_b(a3, SW_RHNE, (bfloat128){0}, 1, 0));
        }
    }
}
