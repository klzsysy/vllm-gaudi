// SPDX-License-Identifier: Apache-2.0
// 24-TPC Strictly 0-LUT Direct GDN Decode Conv1d(K=4) + SiLU + In-Place conv_state Update!
// Eliminates BOTH hardware LUT usage AND the separate 30x conv_state scatter TPC launch!
// Race-free for V=1..8 and store_slot == load_slot (loads win[0..2] before writing store_slots!).
#include "direct_common.h"

__local__ bfloat128 gdc_win_bf[11];
__local__ float64   gdc_wf0[11];
__local__ float64   gdc_wf1[11];

void main(tensor x, tensor conv_state, tensor conv_w_t, tensor conv_bias,
          tensor load_indices, tensor store_indices, tensor conv_out,
          int channels, int batches, int seq_len, int st_len, int num_slots, int has_bias) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int st_base = st_len - 3;
    const bfloat128 zbf = {0};

    for (int cg = begin[0]; cg < end[0]; ++cg) {
        const int ch = cg * 128;
        if (ch >= channels) continue;

        float64 w0_0 = v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, conv_w_t);
        float64 w1_0 = v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, conv_w_t);
        float64 w0_1 = v_f32_ld_tnsr_b((int5){ch,      1, 0, 0, 0}, conv_w_t);
        float64 w1_1 = v_f32_ld_tnsr_b((int5){ch + 64, 1, 0, 0, 0}, conv_w_t);
        float64 w0_2 = v_f32_ld_tnsr_b((int5){ch,      2, 0, 0, 0}, conv_w_t);
        float64 w1_2 = v_f32_ld_tnsr_b((int5){ch + 64, 2, 0, 0, 0}, conv_w_t);
        float64 w0_3 = v_f32_ld_tnsr_b((int5){ch,      3, 0, 0, 0}, conv_w_t);
        float64 w1_3 = v_f32_ld_tnsr_b((int5){ch + 64, 3, 0, 0, 0}, conv_w_t);
        float64 b0 = has_bias ? v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, conv_bias) : (float64)0.0f;
        float64 b1 = has_bias ? v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, conv_bias) : (float64)0.0f;

        for (int b = begin[1]; b < end[1] && b < batches; ++b) {
            const int load_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, load_indices));
            const int valid_load = (load_raw > 0) && (load_raw < num_slots);
            const int row_base = b * seq_len;

            if (valid_load) {
                for (int t = 0; t < 3; ++t) {
                    int5 sp = {ch, st_base + t, load_raw, 0, 0};
                    gdc_win_bf[t] = v_bf16_ld_tnsr_b(sp, conv_state);
                    gdc_wf0[t] = d_ld_bf16_linear_f32(sp, conv_state);
                    gdc_wf1[t] = d_ld_bf16_linear_f32((int5){ch + 64, st_base + t, load_raw, 0, 0}, conv_state);
                }
            } else {
                for (int t = 0; t < 3; ++t) {
                    gdc_win_bf[t] = zbf;
                    gdc_wf0[t] = (float64)0.0f;
                    gdc_wf1[t] = (float64)0.0f;
                }
            }

            for (int r = 0; r < seq_len; ++r) {
                int5 xp = {ch, row_base + r, 0, 0, 0};
                gdc_win_bf[3 + r] = v_bf16_ld_tnsr_b(xp, x);
                gdc_wf0[3 + r] = d_ld_bf16_linear_f32(xp, x);
                gdc_wf1[3 + r] = d_ld_bf16_linear_f32((int5){ch + 64, row_base + r, 0, 0, 0}, x);
            }

            for (int r = 0; r < seq_len; ++r) {
                int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){row_base + r, 0, 0, 0, 0}, store_indices));
                if (slot >= 0 && slot < num_slots) {
                    for (int p = 0; p < st_base; ++p) {
                        v_bf16_st_tnsr((int5){ch, p, slot, 0, 0}, conv_state, zbf);
                    }
                    for (int t = 0; t < 3; ++t) {
                        v_bf16_st_tnsr((int5){ch, st_base + t, slot, 0, 0}, conv_state, gdc_win_bf[r + 1 + t]);
                    }
                }
                float64 a0 = v_f32_mac_b(gdc_wf0[r + 0], w0_0, b0, 0, 1, 0);
                float64 a1 = v_f32_mac_b(gdc_wf1[r + 0], w1_0, b1, 0, 1, 0);
                a0 = v_f32_mac_b(gdc_wf0[r + 1], w0_1, a0, 0, 1, 0);
                a1 = v_f32_mac_b(gdc_wf1[r + 1], w1_1, a1, 0, 1, 0);
                a0 = v_f32_mac_b(gdc_wf0[r + 2], w0_2, a0, 0, 1, 0);
                a1 = v_f32_mac_b(gdc_wf1[r + 2], w1_2, a1, 0, 1, 0);
                a0 = v_f32_mac_b(gdc_wf0[r + 3], w0_3, a0, 0, 1, 0);
                a1 = v_f32_mac_b(gdc_wf1[r + 3], w1_3, a1, 0, 1, 0);

                bfloat128 y_bf = v_convert_f32_to_bf16_all_b((float128){a0, a1}, SW_RHNE | SW_LINEAR, zbf, 1, 0);
                float128 y = v_convert_bf16_to_f32_all_b(y_bf, 0, (float128){0}, 1, 0);
                bfloat128 out_bf = v_convert_f32_to_bf16_all_b(
                    (float128){d_silu_nolut(y.v1), d_silu_nolut(y.v2)}, SW_RHNE, zbf, 1, 0);
                v_bf16_st_tnsr((int5){ch, row_base + r, 0, 0, 0}, conv_out, out_bf);
            }
        }
    }
}
