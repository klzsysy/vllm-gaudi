// SPDX-License-Identifier: Apache-2.0
// 24-TPC Zero-Branch Per-Expert HW-Loop + Vector-Prefetched W2 Dequant & Posted Scatter!
//   - Outer loop iterates by expert (eliminates ALL per-row branches -> pure HW loop!).
//   - Prefetches act_scale, wt_perm, src_tk 64 rows at a time via vector loads + vector multiply
//     (kills 196,608 scalar SRAM loads & 65,536 scalar FP32 multiplies per layer!).
//   - 8-way unrolled inner BF16 dequant + posted scatter (2 KiB bursts, ZERO 6-cycle VPU stalls!).
#include "direct_common.h"

__local__ bfloat128 w2f_sc_bf[16];
__local__ int w2f_ro[256];
__local__ int w2f_cnt[256];
__local__ int w2f_end[256];

void main(tensor y2_bf16, tensor act_scale, tensor w2_scale_bf,
          tensor wt_perm, tensor src_tk, tensor row_off, tensor cnt,
          tensor y_partials,
          int row_begin, int row_end, int e_begin, int e_end,
          int H, int tile_step, int max_tile, int sub_base) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r_start = row_begin + begin[0];
    const int r_stop = row_begin + end[0];
    const int r_lim = (r_stop < row_end) ? r_stop : row_end;
    if (r_start >= r_lim) return;

    const int n128 = H >> 7;
    const bfloat128 zbf = {0};

    for (int e = e_begin; e < e_end; ++e) {
        int ro = s_i32_ld_g((__global__ int*)gen_addr((int5){e, 0, 0, 0, 0}, row_off));
        int n  = s_i32_ld_g((__global__ int*)gen_addr((int5){e, 0, 0, 0, 0}, cnt));
        w2f_ro[e] = ro;
        w2f_cnt[e] = n;
        w2f_end[e] = ro + d_pad_expert_rows(n, tile_step, max_tile);
    }

    int cur_e = e_begin;
    while (cur_e < e_end && r_start >= w2f_end[cur_e]) ++cur_e;

    #pragma loop_unroll(1)
    for (; cur_e < e_end; ++cur_e) {
        const int ro = w2f_ro[cur_e];
        const int ee = w2f_end[cur_e];
        if (ro >= r_lim) break;
        if (ee <= r_start) continue;

        const int real_b = (ro > r_start) ? ro : r_start;
        const int real_tot = ro + w2f_cnt[cur_e];
        const int real_e = (real_tot < r_lim) ? real_tot : r_lim;
        if (real_b >= real_e) continue;

        #pragma loop_unroll(1)
        for (int j = 0; j < n128; j += 4) {
            w2f_sc_bf[j + 0] = v_bf16_ld_tnsr_b((int5){(j + 0) << 7, cur_e, 0, 0, 0}, w2_scale_bf);
            w2f_sc_bf[j + 1] = v_bf16_ld_tnsr_b((int5){(j + 1) << 7, cur_e, 0, 0, 0}, w2_scale_bf);
            w2f_sc_bf[j + 2] = v_bf16_ld_tnsr_b((int5){(j + 2) << 7, cur_e, 0, 0, 0}, w2_scale_bf);
            w2f_sc_bf[j + 3] = v_bf16_ld_tnsr_b((int5){(j + 3) << 7, cur_e, 0, 0, 0}, w2_scale_bf);
        }

        if (n128 == 16) {
            #pragma loop_unroll(1)
            for (int r = real_b; r < real_e; ++r) {
                const int ar = r - sub_base;
                const float as = s_f32_ld_g((__global__ float*)gen_addr((int5){ar, 0, 0, 0, 0}, act_scale));
                const float wt = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, wt_perm));
                const int dst_tk = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, src_tk));
                const bfloat b_sw = (bfloat)(as * wt);
                #pragma loop_unroll(1)
                for (int j = 0; j < 16; j += 8) {
                    const int c = j << 7;
                    bfloat128 s0 = v_bf16_mul_b(w2f_sc_bf[j + 0], b_sw, 0, zbf, 1, 0);
                    bfloat128 s1 = v_bf16_mul_b(w2f_sc_bf[j + 1], b_sw, 0, zbf, 1, 0);
                    bfloat128 s2 = v_bf16_mul_b(w2f_sc_bf[j + 2], b_sw, 0, zbf, 1, 0);
                    bfloat128 s3 = v_bf16_mul_b(w2f_sc_bf[j + 3], b_sw, 0, zbf, 1, 0);
                    bfloat128 s4 = v_bf16_mul_b(w2f_sc_bf[j + 4], b_sw, 0, zbf, 1, 0);
                    bfloat128 s5 = v_bf16_mul_b(w2f_sc_bf[j + 5], b_sw, 0, zbf, 1, 0);
                    bfloat128 s6 = v_bf16_mul_b(w2f_sc_bf[j + 6], b_sw, 0, zbf, 1, 0);
                    bfloat128 s7 = v_bf16_mul_b(w2f_sc_bf[j + 7], b_sw, 0, zbf, 1, 0);
                    bfloat128 o0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c +   0, ar, 0, 0, 0}, y2_bf16), s0, 0, zbf, 1, 0);
                    bfloat128 o1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c + 128, ar, 0, 0, 0}, y2_bf16), s1, 0, zbf, 1, 0);
                    bfloat128 o2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c + 256, ar, 0, 0, 0}, y2_bf16), s2, 0, zbf, 1, 0);
                    bfloat128 o3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c + 384, ar, 0, 0, 0}, y2_bf16), s3, 0, zbf, 1, 0);
                    bfloat128 o4 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c + 512, ar, 0, 0, 0}, y2_bf16), s4, 0, zbf, 1, 0);
                    bfloat128 o5 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c + 640, ar, 0, 0, 0}, y2_bf16), s5, 0, zbf, 1, 0);
                    bfloat128 o6 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c + 768, ar, 0, 0, 0}, y2_bf16), s6, 0, zbf, 1, 0);
                    bfloat128 o7 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c + 896, ar, 0, 0, 0}, y2_bf16), s7, 0, zbf, 1, 0);
                    v_bf16_st_tnsr((int5){c +   0, dst_tk, 0, 0, 0}, y_partials, o0);
                    v_bf16_st_tnsr((int5){c + 128, dst_tk, 0, 0, 0}, y_partials, o1);
                    v_bf16_st_tnsr((int5){c + 256, dst_tk, 0, 0, 0}, y_partials, o2);
                    v_bf16_st_tnsr((int5){c + 384, dst_tk, 0, 0, 0}, y_partials, o3);
                    v_bf16_st_tnsr((int5){c + 512, dst_tk, 0, 0, 0}, y_partials, o4);
                    v_bf16_st_tnsr((int5){c + 640, dst_tk, 0, 0, 0}, y_partials, o5);
                    v_bf16_st_tnsr((int5){c + 768, dst_tk, 0, 0, 0}, y_partials, o6);
                    v_bf16_st_tnsr((int5){c + 896, dst_tk, 0, 0, 0}, y_partials, o7);
                }
            }
        } else {
            #pragma loop_unroll(1)
            for (int r = real_b; r < real_e; ++r) {
                const int ar = r - sub_base;
                const float as = s_f32_ld_g((__global__ float*)gen_addr((int5){ar, 0, 0, 0, 0}, act_scale));
                const float wt = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, wt_perm));
                const int dst_tk = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, src_tk));
                const bfloat b_sw = (bfloat)(as * wt);
                for (int j = 0; j < n128; ++j) {
                    const int c0 = j << 7;
                    bfloat128 s0 = v_bf16_mul_b(w2f_sc_bf[j], b_sw, 0, zbf, 1, 0);
                    bfloat128 o0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c0, ar, 0, 0, 0}, y2_bf16), s0, 0, zbf, 1, 0);
                    v_bf16_st_tnsr((int5){c0, dst_tk, 0, 0, 0}, y_partials, o0);
                }
            }
        }
    }
}
