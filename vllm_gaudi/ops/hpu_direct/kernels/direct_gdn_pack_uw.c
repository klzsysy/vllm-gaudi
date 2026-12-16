// SPDX-License-Identifier: Apache-2.0
// 24-TPC Batched (B_c=1..2) In-SRAM Pack [u0, w0] & [u1, w1] -> u_full & wq_pack[0..127]!
#include "direct_common.h"

void main(tensor uw0, tensor uw1, tensor u_full, tensor wq_pack, int total_heads) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = total_heads << 6;
    const int lim = (end[0] < total) ? end[0] : total;

    int idx = begin[0];
    for (; idx + 1 < lim; idx += 2) {
        const int ha = idx >> 6, ra = idx & 63;
        const int hb = (idx + 1) >> 6, rb = (idx + 1) & 63;
        bfloat128 u0a = v_bf16_ld_tnsr_b((int5){0, ra, ha, 0, 0}, uw0);
        bfloat128 w0a = v_bf16_ld_tnsr_b((int5){128, ra, ha, 0, 0}, uw0);
        bfloat128 u1a = v_bf16_ld_tnsr_b((int5){0, ra, ha, 0, 0}, uw1);
        bfloat128 w1a = v_bf16_ld_tnsr_b((int5){128, ra, ha, 0, 0}, uw1);
        bfloat128 u0b = v_bf16_ld_tnsr_b((int5){0, rb, hb, 0, 0}, uw0);
        bfloat128 w0b = v_bf16_ld_tnsr_b((int5){128, rb, hb, 0, 0}, uw0);
        bfloat128 u1b = v_bf16_ld_tnsr_b((int5){0, rb, hb, 0, 0}, uw1);
        bfloat128 w1b = v_bf16_ld_tnsr_b((int5){128, rb, hb, 0, 0}, uw1);

        v_bf16_st_tnsr((int5){0, ra, ha, 0, 0}, u_full, u0a);
        v_bf16_st_tnsr((int5){0, ra + 64, ha, 0, 0}, u_full, u1a);
        v_bf16_st_tnsr((int5){0, ra, ha, 0, 0}, wq_pack, w0a);
        v_bf16_st_tnsr((int5){0, ra + 64, ha, 0, 0}, wq_pack, w1a);

        v_bf16_st_tnsr((int5){0, rb, hb, 0, 0}, u_full, u0b);
        v_bf16_st_tnsr((int5){0, rb + 64, hb, 0, 0}, u_full, u1b);
        v_bf16_st_tnsr((int5){0, rb, hb, 0, 0}, wq_pack, w0b);
        v_bf16_st_tnsr((int5){0, rb + 64, hb, 0, 0}, wq_pack, w1b);
    }
    if (idx < lim) {
        const int ha = idx >> 6, ra = idx & 63;
        bfloat128 u0a = v_bf16_ld_tnsr_b((int5){0, ra, ha, 0, 0}, uw0);
        bfloat128 w0a = v_bf16_ld_tnsr_b((int5){128, ra, ha, 0, 0}, uw0);
        bfloat128 u1a = v_bf16_ld_tnsr_b((int5){0, ra, ha, 0, 0}, uw1);
        bfloat128 w1a = v_bf16_ld_tnsr_b((int5){128, ra, ha, 0, 0}, uw1);
        v_bf16_st_tnsr((int5){0, ra, ha, 0, 0}, u_full, u0a);
        v_bf16_st_tnsr((int5){0, ra + 64, ha, 0, 0}, u_full, u1a);
        v_bf16_st_tnsr((int5){0, ra, ha, 0, 0}, wq_pack, w0a);
        v_bf16_st_tnsr((int5){0, ra + 64, ha, 0, 0}, wq_pack, w1a);
    }
}
