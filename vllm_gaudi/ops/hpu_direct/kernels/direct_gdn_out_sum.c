// SPDX-License-Identifier: Apache-2.0
// 24-TPC Phase 3 Single-Cycle Native BF16 Output Sum (add.bf16) with Token-Coalesced HBM Burst Writes!
// Iterates token t OUTER and head h=0..31 INNER so every token writes 32 consecutive 256B vectors
// (8 KiB contiguous HBM burst!) directly into out_hbm[t, 0..31, 0..127] with ZERO EDMA overhead!
// Grid: [num_b * 128, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

void main(tensor core_all, tensor out_inter_all, tensor out_hbm,
          int T_valid, int t_off_base, int num_b) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_toks = num_b << 7;
    const int lim = (end[0] < total_toks) ? end[0] : total_toks;
    const bfloat128 z_bf = {0};

    for (int lt = begin[0]; lt < lim; ++lt) {
        const int gt = t_off_base + lt;
        if (gt >= T_valid) break;
        const int cb = lt >> 7;
        const int r = lt & 127;
        const int hb_base = cb << 5;

        for (int h = 0; h < 32; h += 4) {
            const int hb0 = hb_base + h;
            const int hb1 = hb0 + 1;
            const int hb2 = hb0 + 2;
            const int hb3 = hb0 + 3;
            bfloat128 c0 = v_bf16_ld_tnsr_b((int5){0, r, hb0, 0, 0}, core_all);
            bfloat128 o0 = v_bf16_ld_tnsr_b((int5){0, r, hb0, 0, 0}, out_inter_all);
            bfloat128 c1 = v_bf16_ld_tnsr_b((int5){0, r, hb1, 0, 0}, core_all);
            bfloat128 o1 = v_bf16_ld_tnsr_b((int5){0, r, hb1, 0, 0}, out_inter_all);
            bfloat128 c2 = v_bf16_ld_tnsr_b((int5){0, r, hb2, 0, 0}, core_all);
            bfloat128 o2 = v_bf16_ld_tnsr_b((int5){0, r, hb2, 0, 0}, out_inter_all);
            bfloat128 c3 = v_bf16_ld_tnsr_b((int5){0, r, hb3, 0, 0}, core_all);
            bfloat128 o3 = v_bf16_ld_tnsr_b((int5){0, r, hb3, 0, 0}, out_inter_all);

            v_bf16_st_tnsr((int5){0, h,     gt, 0, 0}, out_hbm, v_bf16_add_b(c0, o0, 0, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, h + 1, gt, 0, 0}, out_hbm, v_bf16_add_b(c1, o1, 0, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, h + 2, gt, 0, 0}, out_hbm, v_bf16_add_b(c2, o2, 0, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, h + 3, gt, 0, 0}, out_hbm, v_bf16_add_b(c3, o3, 0, z_bf, 1, 0));
        }
    }
}
