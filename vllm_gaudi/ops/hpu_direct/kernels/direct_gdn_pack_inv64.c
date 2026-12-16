// SPDX-License-Identifier: Apache-2.0
// 24-TPC Ultra-Fast Zero-Convert In-SRAM 32x32 -> 64x64 Block Inverse Stitcher (~2 us)!
// Assembles inv01 [64, 64, total_blocks] from:
//   rows [0..31]:  [inv32_0 (32), zeros (32)]  (hardware 0-padding on dim0=32 load!)
//   rows [32..63]: [inv32_10 (32), inv32_1 (32)]
// Grid: [total_blocks * 32, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

void main(tensor inv32_0, tensor inv32_1, tensor inv32_10, tensor inv01_out,
          int total_blocks) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = total_blocks << 5;
    const int lim = (end[0] < total) ? end[0] : total;

    int idx = begin[0];
    for (; idx + 1 < lim; idx += 2) {
        const int b0 = idx >> 5, r0 = idx & 31;
        const int b1 = (idx + 1) >> 5, r1 = (idx + 1) & 31;

        bfloat128 t0 = v_bf16_ld_tnsr_b((int5){0, r0, b0, 0, 0}, inv32_0);
        bfloat128 l0 = v_bf16_ld_tnsr_b((int5){0, r0, b0, 0, 0}, inv32_10);
        bfloat128 d0 = v_bf16_ld_tnsr_b((int5){0, r0, b0, 0, 0}, inv32_1);

        bfloat128 t1 = v_bf16_ld_tnsr_b((int5){0, r1, b1, 0, 0}, inv32_0);
        bfloat128 l1 = v_bf16_ld_tnsr_b((int5){0, r1, b1, 0, 0}, inv32_10);
        bfloat128 d1 = v_bf16_ld_tnsr_b((int5){0, r1, b1, 0, 0}, inv32_1);

        v_bf16_st_tnsr((int5){0, r0, b0, 0, 0}, inv01_out, t0);
        v_bf16_st_tnsr((int5){0, 32 + r0, b0, 0, 0}, inv01_out, l0);
        v_bf16_st_tnsr((int5){32, 32 + r0, b0, 0, 0}, inv01_out, d0);

        v_bf16_st_tnsr((int5){0, r1, b1, 0, 0}, inv01_out, t1);
        v_bf16_st_tnsr((int5){0, 32 + r1, b1, 0, 0}, inv01_out, l1);
        v_bf16_st_tnsr((int5){32, 32 + r1, b1, 0, 0}, inv01_out, d1);
    }
    if (idx < lim) {
        const int b0 = idx >> 5, r0 = idx & 31;
        bfloat128 t0 = v_bf16_ld_tnsr_b((int5){0, r0, b0, 0, 0}, inv32_0);
        bfloat128 l0 = v_bf16_ld_tnsr_b((int5){0, r0, b0, 0, 0}, inv32_10);
        bfloat128 d0 = v_bf16_ld_tnsr_b((int5){0, r0, b0, 0, 0}, inv32_1);
        v_bf16_st_tnsr((int5){0, r0, b0, 0, 0}, inv01_out, t0);
        v_bf16_st_tnsr((int5){0, 32 + r0, b0, 0, 0}, inv01_out, l0);
        v_bf16_st_tnsr((int5){32, 32 + r0, b0, 0, 0}, inv01_out, d0);
    }
}
