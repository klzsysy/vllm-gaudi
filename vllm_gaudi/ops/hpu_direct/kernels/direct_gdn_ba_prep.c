// SPDX-License-Identifier: Apache-2.0
// 24-TPC Standalone 2-Token Interleaved GDN BA -> g (softplus*g_decay) & beta (sigmoid) FP32 Kernel!
// Grid: [seq_len, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

static inline float64 gba_log_nolut(float64 x) {
    const int64 xi = as_int64(x);
    const int64 e = ((xi + 0x004afb0d) >> 23) - 127;
    const float64 m = as_float64(xi - (e << 23));
    const float64 z = (m - 1.0f) * d_recip_nolut(m + 1.0f);
    const float64 z2 = z * z;
    float64 p = v_f32_mac_b((float64)0.28571429f, z2, (float64)0.40000001f, 0, 1, 0);
    p = v_f32_mac_b(p, z2, (float64)0.66666669f, 0, 1, 0);
    p = v_f32_mac_b(p, z2, (float64)2.0f, 0, 1, 0);
    return v_f32_mac_b(v_convert_i32_to_f32_b(e, 0, 0, 1, 0), (float64)0.6931471806f, z * p, 0, 1, 0);
}

static inline float64 gba_sigmoid_nolut(float64 g) {
    const float64 e = d_exp_nolut(-v_f32_abs_b(g, 0, g, 1, 0));
    const float64 r = d_recip_nolut((float64)1.0f + e);
    return v_f32_sel_less_f32_b(g, 0.0f, e * r, r, 0, r, 1, 0);
}

void main(tensor t_qkvz_ba, tensor t_g_decay, tensor t_dt_bias,
          tensor t_out_g, tensor t_out_beta, int tok_off, int seq_len) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < seq_len) ? end[0] : seq_len;
    if (begin[0] >= lim) return;

    const float64 gd = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, t_g_decay);
    const float64 dt = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, t_dt_bias);

    int r = begin[0];
    #pragma loop_unroll(1)
    for (; r + 1 < lim; r += 2) {
        const int row0 = tok_off + r;
        const int row1 = row0 + 1;
        float64 ba0 = d_ld_bf16_linear_f32((int5){12288, row0, 0, 0, 0}, t_qkvz_ba);
        float64 ba1 = d_ld_bf16_linear_f32((int5){12288, row1, 0, 0, 0}, t_qkvz_ba);
        float64 a0 = v_f32_mov_dual_group_all_b(ba0, 0xffffffff, 2, 3, 2, 3, D_W_ALL_DG, 0);
        float64 a1 = v_f32_mov_dual_group_all_b(ba1, 0xffffffff, 2, 3, 2, 3, D_W_ALL_DG, 0);
        float64 x0 = a0 + dt, x1 = a1 + dt;
        float64 sp0 = v_f32_sel_grt_f32_b(x0, 20.0f, x0, gba_log_nolut((float64)1.0f + d_exp_nolut(x0)), 0, x0, 1, 0);
        float64 sp1 = v_f32_sel_grt_f32_b(x1, 20.0f, x1, gba_log_nolut((float64)1.0f + d_exp_nolut(x1)), 0, x1, 1, 0);
        float64 g0 = gd * sp0, g1 = gd * sp1;
        float64 b0 = gba_sigmoid_nolut(ba0), b1 = gba_sigmoid_nolut(ba1);
        v_f32_st_tnsr_partial((int5){0, r + 0, 0, 0, 0}, t_out_g, g0, 31, 0);
        v_f32_st_tnsr_partial((int5){0, r + 1, 0, 0, 0}, t_out_g, g1, 31, 0);
        v_f32_st_tnsr_partial((int5){0, r + 0, 0, 0, 0}, t_out_beta, b0, 31, 0);
        v_f32_st_tnsr_partial((int5){0, r + 1, 0, 0, 0}, t_out_beta, b1, 31, 0);
    }
    if (r < lim) {
        const int row = tok_off + r;
        float64 ba = d_ld_bf16_linear_f32((int5){12288, row, 0, 0, 0}, t_qkvz_ba);
        float64 a_v = v_f32_mov_dual_group_all_b(ba, 0xffffffff, 2, 3, 2, 3, D_W_ALL_DG, 0);
        float64 x = a_v + dt;
        float64 sp = v_f32_sel_grt_f32_b(x, 20.0f, x, gba_log_nolut((float64)1.0f + d_exp_nolut(x)), 0, x, 1, 0);
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t_out_g, gd * sp, 31, 0);
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t_out_beta, gba_sigmoid_nolut(ba), 31, 0);
    }
}
