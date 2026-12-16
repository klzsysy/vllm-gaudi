// SPDX-License-Identifier: Apache-2.0
// 24-TPC QSA Sparse FlashAttention 4-Head Interleaved Online FP32 Accumulator + Final Normalize!
// Supports 3 modes via prev_mode:
//   prev_mode == 0 (single-chunk, n_kv_blks == 1): O = PV (bf16 -> normalize -> out_hbm)
//   prev_mode == 1 (kb == 1, skipped kb == 0 acc!): O = alpha * s_O_bf16 + PV -> s_O_f32 (or out_hbm if is_last)
//   prev_mode == 2 (kb >= 2):                       O = alpha * s_O_f32  + PV -> s_O_f32 (or out_hbm if is_last)
// Processes 2 heads simultaneously inside the 4-head group (eliminates 6-cycle VPU RAW stalls!).
// Grid: [B_t * 2 * 256, 1, 1, 1, 1] (= B_t * 512 4-head groups), 24 cores, split_dim=0.
#include "direct_common.h"

void main(tensor s_O_f32, tensor s_O_bf16, tensor s_PV_bf16, tensor s_alpha, tensor s_l_run,
          tensor d_scale_v_t, tensor out_hbm,
          int tok_base, int B_t, int prev_mode, int is_last) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = B_t << 9;  // B_t * 2 * 256 (4 heads per work item)
    const int lim = (end[0] < total) ? end[0] : total;
    const bfloat128 z_bf = {0};

    float64 v_dsv = (float64)0.0f;
    if (is_last != 0) {
        v_dsv = d_bcast_lane64(v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, d_scale_v_t), 0);
    }

    for (int gidx = begin[0]; gidx < lim; ++gidx) {
        const int bh = gidx >> 8;
        const int row0 = (gidx & 255) << 2;

        float64 al_4 = (float64)0.0f;
        if (prev_mode != 0) {
            al_4 = v_f32_ld_tnsr_b((int5){row0, bh, 0, 0, 0}, s_alpha);
        }
        float64 norm_4 = (float64)0.0f;
        if (is_last != 0) {
            float64 lr_4 = v_f32_ld_tnsr_b((int5){row0, bh, 0, 0, 0}, s_l_run);
            norm_4 = v_f32_sel_leq_f32_b(lr_4, (float64)1e-4f, (float64)0.0f,
                                         d_recip_fast(lr_4) * v_dsv, 0, (float64)0.0f, 1, 0);
        }

        const int ti = bh >> 1;
        const int hkv = bh & 1;
        const int tok = row0 >> 3;
        const int r_base = row0 & 7;
        const int h_base = (hkv << 3) + r_base;
        const int gt = tok_base + (ti << 7) + tok;

        // 2-head interleaved pairs (k, k+1) to hide 6-cycle mac/convert latency!
        for (int k = 0; k < 4; k += 2) {
            const int ra = row0 + k;
            const int rb = ra + 1;
            bfloat128 pva0 = v_bf16_ld_tnsr_b((int5){0,   ra, bh, 0, 0}, s_PV_bf16);
            bfloat128 pva1 = v_bf16_ld_tnsr_b((int5){128, ra, bh, 0, 0}, s_PV_bf16);
            bfloat128 pvb0 = v_bf16_ld_tnsr_b((int5){0,   rb, bh, 0, 0}, s_PV_bf16);
            bfloat128 pvb1 = v_bf16_ld_tnsr_b((int5){128, rb, bh, 0, 0}, s_PV_bf16);
            float128 fa0 = v_convert_bf16_to_f32_all_b(pva0, 0, (float128){0}, 1, 0);
            float128 fa1 = v_convert_bf16_to_f32_all_b(pva1, 0, (float128){0}, 1, 0);
            float128 fb0 = v_convert_bf16_to_f32_all_b(pvb0, 0, (float128){0}, 1, 0);
            float128 fb1 = v_convert_bf16_to_f32_all_b(pvb1, 0, (float128){0}, 1, 0);

            float64 oa0, oa1, oa2, oa3, ob0, ob1, ob2, ob3;
            if (prev_mode == 0) {
                oa0 = fa0.v1; oa1 = fa0.v2; oa2 = fa1.v1; oa3 = fa1.v2;
                ob0 = fb0.v1; ob1 = fb0.v2; ob2 = fb1.v1; ob3 = fb1.v2;
            } else if (prev_mode == 1) {
                // Previous chunk (kb==0) was stored directly by MME PV(0) in BF16 at s_O_bf16 (zero kb==0 TPC launch!)
                float64 ala = d_bcast_dg(d_bcast_in_dg16(al_4, k), 0);
                float64 alb = d_bcast_dg(d_bcast_in_dg16(al_4, k + 1), 0);
                float128 pa0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   ra, bh, 0, 0}, s_O_bf16), 0, (float128){0}, 1, 0);
                float128 pa1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, ra, bh, 0, 0}, s_O_bf16), 0, (float128){0}, 1, 0);
                float128 pb0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   rb, bh, 0, 0}, s_O_bf16), 0, (float128){0}, 1, 0);
                float128 pb1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, rb, bh, 0, 0}, s_O_bf16), 0, (float128){0}, 1, 0);
                oa0 = v_f32_mac_b(ala, pa0.v1, fa0.v1, 0, 1, 0);
                oa1 = v_f32_mac_b(ala, pa0.v2, fa0.v2, 0, 1, 0);
                oa2 = v_f32_mac_b(ala, pa1.v1, fa1.v1, 0, 1, 0);
                oa3 = v_f32_mac_b(ala, pa1.v2, fa1.v2, 0, 1, 0);
                ob0 = v_f32_mac_b(alb, pb0.v1, fb0.v1, 0, 1, 0);
                ob1 = v_f32_mac_b(alb, pb0.v2, fb0.v2, 0, 1, 0);
                ob2 = v_f32_mac_b(alb, pb1.v1, fb1.v1, 0, 1, 0);
                ob3 = v_f32_mac_b(alb, pb1.v2, fb1.v2, 0, 1, 0);
            } else {
                float64 ala = d_bcast_dg(d_bcast_in_dg16(al_4, k), 0);
                float64 alb = d_bcast_dg(d_bcast_in_dg16(al_4, k + 1), 0);
                oa0 = v_f32_mac_b(ala, v_f32_ld_tnsr_b((int5){0,   ra, bh, 0, 0}, s_O_f32), fa0.v1, 0, 1, 0);
                oa1 = v_f32_mac_b(ala, v_f32_ld_tnsr_b((int5){64,  ra, bh, 0, 0}, s_O_f32), fa0.v2, 0, 1, 0);
                oa2 = v_f32_mac_b(ala, v_f32_ld_tnsr_b((int5){128, ra, bh, 0, 0}, s_O_f32), fa1.v1, 0, 1, 0);
                oa3 = v_f32_mac_b(ala, v_f32_ld_tnsr_b((int5){192, ra, bh, 0, 0}, s_O_f32), fa1.v2, 0, 1, 0);
                ob0 = v_f32_mac_b(alb, v_f32_ld_tnsr_b((int5){0,   rb, bh, 0, 0}, s_O_f32), fb0.v1, 0, 1, 0);
                ob1 = v_f32_mac_b(alb, v_f32_ld_tnsr_b((int5){64,  rb, bh, 0, 0}, s_O_f32), fb0.v2, 0, 1, 0);
                ob2 = v_f32_mac_b(alb, v_f32_ld_tnsr_b((int5){128, rb, bh, 0, 0}, s_O_f32), fb1.v1, 0, 1, 0);
                ob3 = v_f32_mac_b(alb, v_f32_ld_tnsr_b((int5){192, rb, bh, 0, 0}, s_O_f32), fb1.v2, 0, 1, 0);
            }

            if (is_last == 0) {
                v_f32_st_tnsr((int5){0,   ra, bh, 0, 0}, s_O_f32, oa0);
                v_f32_st_tnsr((int5){64,  ra, bh, 0, 0}, s_O_f32, oa1);
                v_f32_st_tnsr((int5){128, ra, bh, 0, 0}, s_O_f32, oa2);
                v_f32_st_tnsr((int5){192, ra, bh, 0, 0}, s_O_f32, oa3);
                v_f32_st_tnsr((int5){0,   rb, bh, 0, 0}, s_O_f32, ob0);
                v_f32_st_tnsr((int5){64,  rb, bh, 0, 0}, s_O_f32, ob1);
                v_f32_st_tnsr((int5){128, rb, bh, 0, 0}, s_O_f32, ob2);
                v_f32_st_tnsr((int5){192, rb, bh, 0, 0}, s_O_f32, ob3);
            } else {
                float64 na = d_bcast_dg(d_bcast_in_dg16(norm_4, k), 0);
                float64 nb = d_bcast_dg(d_bcast_in_dg16(norm_4, k + 1), 0);
                const int ha = h_base + k;
                const int hb = ha + 1;
                v_bf16_st_tnsr((int5){0,   ha, gt, 0, 0}, out_hbm,
                               v_convert_f32_to_bf16_all_b((float128){oa0 * na, oa1 * na}, SW_RHNE, z_bf, 1, 0));
                v_bf16_st_tnsr((int5){128, ha, gt, 0, 0}, out_hbm,
                               v_convert_f32_to_bf16_all_b((float128){oa2 * na, oa3 * na}, SW_RHNE, z_bf, 1, 0));
                v_bf16_st_tnsr((int5){0,   hb, gt, 0, 0}, out_hbm,
                               v_convert_f32_to_bf16_all_b((float128){ob0 * nb, ob1 * nb}, SW_RHNE, z_bf, 1, 0));
                v_bf16_st_tnsr((int5){128, hb, gt, 0, 0}, out_hbm,
                               v_convert_f32_to_bf16_all_b((float128){ob2 * nb, ob3 * nb}, SW_RHNE, z_bf, 1, 0));
            }
        }
    }
}
