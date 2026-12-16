// SPDX-License-Identifier: Apache-2.0
// 24-TPC Phase 2 Recurrence Fused (100% SRAM):
//   u_new_sram[s] = u_full[s] - ws_oi[0..127]
//   out_inter_sram[s] = ws_oi[128..255]
// Grid: [32 * 128 = 4096, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

void main(tensor u_full, tensor ws_oi, tensor u_new_sram, tensor out_inter_sram) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = 32 * 128;
    const int lim = (end[0] < total) ? end[0] : total;
    const bfloat128 z_bf = {0};

    int idx = begin[0];
    for (; idx + 1 < lim; idx += 2) {
        const int h0 = idx >> 7, r0 = idx & 127;
        const int h1 = (idx + 1) >> 7, r1 = (idx + 1) & 127;

        bfloat128 u0 = v_bf16_ld_tnsr_b((int5){0, r0, h0, 0, 0}, u_full);
        bfloat128 w0 = v_bf16_ld_tnsr_b((int5){0, r0, h0, 0, 0}, ws_oi);
        bfloat128 oi0 = v_bf16_ld_tnsr_b((int5){0, 128 + r0, h0, 0, 0}, ws_oi);
        bfloat128 u1 = v_bf16_ld_tnsr_b((int5){0, r1, h1, 0, 0}, u_full);
        bfloat128 w1 = v_bf16_ld_tnsr_b((int5){0, r1, h1, 0, 0}, ws_oi);
        bfloat128 oi1 = v_bf16_ld_tnsr_b((int5){0, 128 + r1, h1, 0, 0}, ws_oi);

        float128 uf0 = v_convert_bf16_to_f32_all_b(u0, 0, (float128){0}, 1, 0);
        float128 wf0 = v_convert_bf16_to_f32_all_b(w0, 0, (float128){0}, 1, 0);
        float128 uf1 = v_convert_bf16_to_f32_all_b(u1, 0, (float128){0}, 1, 0);
        float128 wf1 = v_convert_bf16_to_f32_all_b(w1, 0, (float128){0}, 1, 0);

        v_bf16_st_tnsr((int5){0, r0, h0, 0, 0}, u_new_sram,
                       v_convert_f32_to_bf16_all_b((float128){uf0.v1 - wf0.v1, uf0.v2 - wf0.v2}, SW_RHNE, z_bf, 1, 0));
        v_bf16_st_tnsr((int5){0, r1, h1, 0, 0}, u_new_sram,
                       v_convert_f32_to_bf16_all_b((float128){uf1.v1 - wf1.v1, uf1.v2 - wf1.v2}, SW_RHNE, z_bf, 1, 0));
        v_bf16_st_tnsr((int5){0, r0, h0, 0, 0}, out_inter_sram, oi0);
        v_bf16_st_tnsr((int5){0, r1, h1, 0, 0}, out_inter_sram, oi1);
    }
    if (idx < lim) {
        const int h0 = idx >> 7, r0 = idx & 127;
        bfloat128 u0 = v_bf16_ld_tnsr_b((int5){0, r0, h0, 0, 0}, u_full);
        bfloat128 w0 = v_bf16_ld_tnsr_b((int5){0, r0, h0, 0, 0}, ws_oi);
        bfloat128 oi0 = v_bf16_ld_tnsr_b((int5){0, 128 + r0, h0, 0, 0}, ws_oi);
        float128 uf0 = v_convert_bf16_to_f32_all_b(u0, 0, (float128){0}, 1, 0);
        float128 wf0 = v_convert_bf16_to_f32_all_b(w0, 0, (float128){0}, 1, 0);
        v_bf16_st_tnsr((int5){0, r0, h0, 0, 0}, u_new_sram,
                       v_convert_f32_to_bf16_all_b((float128){uf0.v1 - wf0.v1, uf0.v2 - wf0.v2}, SW_RHNE, z_bf, 1, 0));
        v_bf16_st_tnsr((int5){0, r0, h0, 0, 0}, out_inter_sram, oi0);
    }
}
