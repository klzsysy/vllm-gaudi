// SPDX-License-Identifier: Apache-2.0
// 24-TPC Zero-Branch Zero-Convert 16x16 -> 32x32 Block Inverse Stitcher!
// Assembles inv32_01 [32, 32, total_blocks] from:
//   rows [0..15]:  [inv16_0 (16), zeros (16)] (hardware 0-pad on dim0=16 load!)
//   rows [16..31]: [inv16_10 (16), inv16_1 (16)]
// Grid: [total_blocks * 16, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

void main(tensor inv16_0, tensor inv16_1, tensor inv16_10, tensor inv32_01_out,
          int total_blocks) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = total_blocks << 4;
    const int lim = (end[0] < total) ? end[0] : total;

    int idx = begin[0];
    for (; idx + 1 < lim; idx += 2) {
        const int b0 = idx >> 4, r0 = idx & 15;
        const int b1 = (idx + 1) >> 4, r1 = (idx + 1) & 15;

        bfloat128 t0 = v_bf16_ld_tnsr_b((int5){0, r0, b0, 0, 0}, inv16_0);
        bfloat128 l0 = v_bf16_ld_tnsr_b((int5){0, r0, b0, 0, 0}, inv16_10);
        bfloat128 d0 = v_bf16_ld_tnsr_b((int5){0, r0, b0, 0, 0}, inv16_1);

        bfloat128 t1 = v_bf16_ld_tnsr_b((int5){0, r1, b1, 0, 0}, inv16_0);
        bfloat128 l1 = v_bf16_ld_tnsr_b((int5){0, r1, b1, 0, 0}, inv16_10);
        bfloat128 d1 = v_bf16_ld_tnsr_b((int5){0, r1, b1, 0, 0}, inv16_1);

        v_bf16_st_tnsr((int5){0, r0, b0, 0, 0}, inv32_01_out, t0);
        v_bf16_st_tnsr((int5){0, 16 + r0, b0, 0, 0}, inv32_01_out, l0);
        v_bf16_st_tnsr((int5){16, 16 + r0, b0, 0, 0}, inv32_01_out, d0);

        v_bf16_st_tnsr((int5){0, r1, b1, 0, 0}, inv32_01_out, t1);
        v_bf16_st_tnsr((int5){0, 16 + r1, b1, 0, 0}, inv32_01_out, l1);
        v_bf16_st_tnsr((int5){16, 16 + r1, b1, 0, 0}, inv32_01_out, d1);
    }
    if (idx < lim) {
        const int b0 = idx >> 4, r0 = idx & 15;
        bfloat128 t0 = v_bf16_ld_tnsr_b((int5){0, r0, b0, 0, 0}, inv16_0);
        bfloat128 l0 = v_bf16_ld_tnsr_b((int5){0, r0, b0, 0, 0}, inv16_10);
        bfloat128 d0 = v_bf16_ld_tnsr_b((int5){0, r0, b0, 0, 0}, inv16_1);
        v_bf16_st_tnsr((int5){0, r0, b0, 0, 0}, inv32_01_out, t0);
        v_bf16_st_tnsr((int5){0, 16 + r0, b0, 0, 0}, inv32_01_out, l0);
        v_bf16_st_tnsr((int5){16, 16 + r0, b0, 0, 0}, inv32_01_out, d0);
    }
}
