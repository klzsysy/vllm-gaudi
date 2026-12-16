// SPDX-License-Identifier: Apache-2.0
// 24-TPC Minimal Phase 2 Recurrent FP32 State Update ONLY (S_f32 = alpha*S_f32 + dS, S_bf = bf16(S_f32))!
// Moves out_intra & out_sum off the critical recurrent path (~6 us/chunk!).
// Grid: [32 * 128 = 4096, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

void main(tensor s_f32, tensor s_bf, tensor dS_in, tensor alpha_all, int chunk_local) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = 32 * 128;
    const int lim = (end[0] < total) ? end[0] : total;
    const bfloat128 z_bf = {0};

    float64 alpha_vec = v_f32_ld_tnsr_b((int5){0, chunk_local, 0, 0, 0}, alpha_all);
    int loaded_h = -1;
    float64 v_alpha = (float64)1.0f;

    int idx = begin[0];
    for (; idx + 1 < lim; idx += 2) {
        const int h0 = idx >> 7, r0 = idx & 127;
        const int h1 = (idx + 1) >> 7, r1 = (idx + 1) & 127;
        float64 a0, a1;
        if (h0 != loaded_h) { v_alpha = d_bcast_lane32(alpha_vec, h0); loaded_h = h0; }
        a0 = v_alpha;
        if (h1 != loaded_h) { v_alpha = d_bcast_lane32(alpha_vec, h1); loaded_h = h1; }
        a1 = v_alpha;

        float64 s00 = v_f32_ld_tnsr_b((int5){0, r0, h0, 0, 0}, s_f32);
        float64 s01 = v_f32_ld_tnsr_b((int5){64, r0, h0, 0, 0}, s_f32);
        float64 d00 = d_ld_bf16_linear_f32((int5){0, r0, h0, 0, 0}, dS_in);
        float64 d01 = d_ld_bf16_linear_f32((int5){64, r0, h0, 0, 0}, dS_in);

        float64 s10 = v_f32_ld_tnsr_b((int5){0, r1, h1, 0, 0}, s_f32);
        float64 s11 = v_f32_ld_tnsr_b((int5){64, r1, h1, 0, 0}, s_f32);
        float64 d10 = d_ld_bf16_linear_f32((int5){0, r1, h1, 0, 0}, dS_in);
        float64 d11 = d_ld_bf16_linear_f32((int5){64, r1, h1, 0, 0}, dS_in);

        float64 ns00 = v_f32_mac_b(a0, s00, d00, 0, 1, 0);
        float64 ns01 = v_f32_mac_b(a0, s01, d01, 0, 1, 0);
        float64 ns10 = v_f32_mac_b(a1, s10, d10, 0, 1, 0);
        float64 ns11 = v_f32_mac_b(a1, s11, d11, 0, 1, 0);

        v_f32_st_tnsr((int5){0, r0, h0, 0, 0}, s_f32, ns00);
        v_f32_st_tnsr((int5){64, r0, h0, 0, 0}, s_f32, ns01);
        v_f32_st_tnsr((int5){0, r1, h1, 0, 0}, s_f32, ns10);
        v_f32_st_tnsr((int5){64, r1, h1, 0, 0}, s_f32, ns11);

        v_bf16_st_tnsr((int5){0, r0, h0, 0, 0}, s_bf,
                       v_convert_f32_to_bf16_all_b((float128){ns00, ns01}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
        v_bf16_st_tnsr((int5){0, r1, h1, 0, 0}, s_bf,
                       v_convert_f32_to_bf16_all_b((float128){ns10, ns11}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
    }
    if (idx < lim) {
        const int h0 = idx >> 7, r0 = idx & 127;
        if (h0 != loaded_h) { v_alpha = d_bcast_lane32(alpha_vec, h0); loaded_h = h0; }
        float64 s00 = v_f32_ld_tnsr_b((int5){0, r0, h0, 0, 0}, s_f32);
        float64 s01 = v_f32_ld_tnsr_b((int5){64, r0, h0, 0, 0}, s_f32);
        float64 d00 = d_ld_bf16_linear_f32((int5){0, r0, h0, 0, 0}, dS_in);
        float64 d01 = d_ld_bf16_linear_f32((int5){64, r0, h0, 0, 0}, dS_in);
        float64 ns00 = v_f32_mac_b(v_alpha, s00, d00, 0, 1, 0);
        float64 ns01 = v_f32_mac_b(v_alpha, s01, d01, 0, 1, 0);
        v_f32_st_tnsr((int5){0, r0, h0, 0, 0}, s_f32, ns00);
        v_f32_st_tnsr((int5){64, r0, h0, 0, 0}, s_f32, ns01);
        v_bf16_st_tnsr((int5){0, r0, h0, 0, 0}, s_bf,
                       v_convert_f32_to_bf16_all_b((float128){ns00, ns01}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
    }
}
