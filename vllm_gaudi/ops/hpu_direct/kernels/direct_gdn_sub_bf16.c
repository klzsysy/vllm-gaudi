// SPDX-License-Identifier: Apache-2.0
// 24-TPC Single-Cycle Native BF16 Subtract (sub.bf16): out = a - b (4x unrolled!).
// Supports cols==256 and cols==128 for arbitrary batched total_heads (B_c=1..16).
#include "direct_common.h"

void main(tensor a_in, tensor b_in, tensor out_bf,
          int cols, int rows_shift, int total_heads) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int rows_use = 1 << rows_shift;
    const int row_mask = rows_use - 1;
    const int total = total_heads << rows_shift;
    const int lim = (end[0] < total) ? end[0] : total;
    const bfloat128 z_bf = {0};

    if (cols == 256) {
        int i = begin[0];
        for (; i + 1 < lim; i += 2) {
            const int h0 = i >> rows_shift, r0 = i & row_mask;
            const int h1 = (i + 1) >> rows_shift, r1 = (i + 1) & row_mask;
            bfloat128 a00 = v_bf16_ld_tnsr_b((int5){0, r0, h0, 0, 0}, a_in);
            bfloat128 b00 = v_bf16_ld_tnsr_b((int5){0, r0, h0, 0, 0}, b_in);
            bfloat128 a01 = v_bf16_ld_tnsr_b((int5){128, r0, h0, 0, 0}, a_in);
            bfloat128 b01 = v_bf16_ld_tnsr_b((int5){128, r0, h0, 0, 0}, b_in);
            bfloat128 a10 = v_bf16_ld_tnsr_b((int5){0, r1, h1, 0, 0}, a_in);
            bfloat128 b10 = v_bf16_ld_tnsr_b((int5){0, r1, h1, 0, 0}, b_in);
            bfloat128 a11 = v_bf16_ld_tnsr_b((int5){128, r1, h1, 0, 0}, a_in);
            bfloat128 b11 = v_bf16_ld_tnsr_b((int5){128, r1, h1, 0, 0}, b_in);
            v_bf16_st_tnsr((int5){0, r0, h0, 0, 0}, out_bf, v_bf16_sub_b(a00, b00, 0, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){128, r0, h0, 0, 0}, out_bf, v_bf16_sub_b(a01, b01, 0, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r1, h1, 0, 0}, out_bf, v_bf16_sub_b(a10, b10, 0, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){128, r1, h1, 0, 0}, out_bf, v_bf16_sub_b(a11, b11, 0, z_bf, 1, 0));
        }
        if (i < lim) {
            const int h0 = i >> rows_shift, r0 = i & row_mask;
            bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, r0, h0, 0, 0}, a_in);
            bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, r0, h0, 0, 0}, b_in);
            bfloat128 a1 = v_bf16_ld_tnsr_b((int5){128, r0, h0, 0, 0}, a_in);
            bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, r0, h0, 0, 0}, b_in);
            v_bf16_st_tnsr((int5){0, r0, h0, 0, 0}, out_bf, v_bf16_sub_b(a0, b0, 0, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){128, r0, h0, 0, 0}, out_bf, v_bf16_sub_b(a1, b1, 0, z_bf, 1, 0));
        }
    } else {
        int i = begin[0];
        for (; i + 3 < lim; i += 4) {
            const int h0 = i >> rows_shift, r0 = i & row_mask;
            const int h1 = (i + 1) >> rows_shift, r1 = (i + 1) & row_mask;
            const int h2 = (i + 2) >> rows_shift, r2 = (i + 2) & row_mask;
            const int h3 = (i + 3) >> rows_shift, r3 = (i + 3) & row_mask;
            bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, r0, h0, 0, 0}, a_in);
            bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, r0, h0, 0, 0}, b_in);
            bfloat128 a1 = v_bf16_ld_tnsr_b((int5){0, r1, h1, 0, 0}, a_in);
            bfloat128 b1 = v_bf16_ld_tnsr_b((int5){0, r1, h1, 0, 0}, b_in);
            bfloat128 a2 = v_bf16_ld_tnsr_b((int5){0, r2, h2, 0, 0}, a_in);
            bfloat128 b2 = v_bf16_ld_tnsr_b((int5){0, r2, h2, 0, 0}, b_in);
            bfloat128 a3 = v_bf16_ld_tnsr_b((int5){0, r3, h3, 0, 0}, a_in);
            bfloat128 b3 = v_bf16_ld_tnsr_b((int5){0, r3, h3, 0, 0}, b_in);
            v_bf16_st_tnsr((int5){0, r0, h0, 0, 0}, out_bf, v_bf16_sub_b(a0, b0, 0, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r1, h1, 0, 0}, out_bf, v_bf16_sub_b(a1, b1, 0, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r2, h2, 0, 0}, out_bf, v_bf16_sub_b(a2, b2, 0, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r3, h3, 0, 0}, out_bf, v_bf16_sub_b(a3, b3, 0, z_bf, 1, 0));
        }
        for (; i < lim; ++i) {
            const int h0 = i >> rows_shift, r0 = i & row_mask;
            bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, r0, h0, 0, 0}, a_in);
            bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, r0, h0, 0, 0}, b_in);
            v_bf16_st_tnsr((int5){0, r0, h0, 0, 0}, out_bf, v_bf16_sub_b(a0, b0, 0, z_bf, 1, 0));
        }
    }
}
