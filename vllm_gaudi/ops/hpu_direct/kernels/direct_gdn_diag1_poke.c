// SPDX-License-Identifier: Apache-2.0
// 24-TPC Pure-BF16 In-Place Diagonal-1.0 Poke for Nilpotent-4 64x64 Inverse:
//   Y  [128, 32, total_mats] -> I + Y   (pure i16 select, ZERO FP32 conversion!)
//   Y2 [128, 32, total_mats] -> I + Y2
// Grid: [total_mats * 32, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

void main(tensor Y_io, tensor Y2_io, int total_mats) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = total_mats << 5;
    const int lim = (end[0] < total) ? end[0] : total;

    const short128 v_lane = (short128)read_lane_id_2b_b();
    const short128 v_one_bf = (short128)0x3F80;

    int idx = begin[0];
    for (; idx + 1 < lim; idx += 2) {
        const int b0 = idx >> 5, rp0 = idx & 31;
        const int b1 = (idx + 1) >> 5, rp1 = (idx + 1) & 31;
        const short d0a = (short)(rp0 << 1);
        const short d0b = (short)(65 + (rp0 << 1));
        const short d1a = (short)(rp1 << 1);
        const short d1b = (short)(65 + (rp1 << 1));

        short128 y0 = (short128)v_bf16_ld_tnsr_b((int5){0, rp0, b0, 0, 0}, Y_io);
        short128 z0 = (short128)v_bf16_ld_tnsr_b((int5){0, rp0, b0, 0, 0}, Y2_io);
        short128 y1 = (short128)v_bf16_ld_tnsr_b((int5){0, rp1, b1, 0, 0}, Y_io);
        short128 z1 = (short128)v_bf16_ld_tnsr_b((int5){0, rp1, b1, 0, 0}, Y2_io);

        y0 = v_i16_sel_eq_i16_b(v_lane, d0a, v_one_bf, y0, 0, y0, 1, 0);
        y0 = v_i16_sel_eq_i16_b(v_lane, d0b, v_one_bf, y0, 0, y0, 1, 0);
        z0 = v_i16_sel_eq_i16_b(v_lane, d0a, v_one_bf, z0, 0, z0, 1, 0);
        z0 = v_i16_sel_eq_i16_b(v_lane, d0b, v_one_bf, z0, 0, z0, 1, 0);

        y1 = v_i16_sel_eq_i16_b(v_lane, d1a, v_one_bf, y1, 0, y1, 1, 0);
        y1 = v_i16_sel_eq_i16_b(v_lane, d1b, v_one_bf, y1, 0, y1, 1, 0);
        z1 = v_i16_sel_eq_i16_b(v_lane, d1a, v_one_bf, z1, 0, z1, 1, 0);
        z1 = v_i16_sel_eq_i16_b(v_lane, d1b, v_one_bf, z1, 0, z1, 1, 0);

        v_bf16_st_tnsr((int5){0, rp0, b0, 0, 0}, Y_io, (bfloat128)y0);
        v_bf16_st_tnsr((int5){0, rp0, b0, 0, 0}, Y2_io, (bfloat128)z0);
        v_bf16_st_tnsr((int5){0, rp1, b1, 0, 0}, Y_io, (bfloat128)y1);
        v_bf16_st_tnsr((int5){0, rp1, b1, 0, 0}, Y2_io, (bfloat128)z1);
    }
    if (idx < lim) {
        const int b0 = idx >> 5, rp0 = idx & 31;
        const short d0a = (short)(rp0 << 1);
        const short d0b = (short)(65 + (rp0 << 1));
        short128 y0 = (short128)v_bf16_ld_tnsr_b((int5){0, rp0, b0, 0, 0}, Y_io);
        short128 z0 = (short128)v_bf16_ld_tnsr_b((int5){0, rp0, b0, 0, 0}, Y2_io);
        y0 = v_i16_sel_eq_i16_b(v_lane, d0a, v_one_bf, y0, 0, y0, 1, 0);
        y0 = v_i16_sel_eq_i16_b(v_lane, d0b, v_one_bf, y0, 0, y0, 1, 0);
        z0 = v_i16_sel_eq_i16_b(v_lane, d0a, v_one_bf, z0, 0, z0, 1, 0);
        z0 = v_i16_sel_eq_i16_b(v_lane, d0b, v_one_bf, z0, 0, z0, 1, 0);
        v_bf16_st_tnsr((int5){0, rp0, b0, 0, 0}, Y_io, (bfloat128)y0);
        v_bf16_st_tnsr((int5){0, rp0, b0, 0, 0}, Y2_io, (bfloat128)z0);
    }
}
