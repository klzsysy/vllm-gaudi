// SPDX-License-Identifier: Apache-2.0
// 24-TPC Ultra-Fast 8-Way Interleaved 128-Lane BF16 Schraudolph Sigmoid Gate + Mean Mix!
// Processes 2 x 4 streams (256 output dims = 1024 input elems) per iteration -> 8 independent vectors > 6-cycle VPU latency -> ZERO NOPs!
// Grid: [T_tile, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

__local__ bfloat128 hgm_wsc_vlm[64];  // 16 KiB VLM: cached BF16 (-128 * log2(e) * w_up_sc) [4 * 16]

void main(tensor s_up_raw, tensor s_down_sc, tensor w_up_sc, tensor s_xn_bf16, tensor mixed_out_hbm,
          int tok_base, int T_tile, int w_sc_is_bf16) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < T_tile) ? end[0] : T_tile;
    if (begin[0] >= lim) return;
    const bfloat128 z_bf = {0};
    const float64 v_neg_k = (float64)(-184.6649652337873f);
    const bfloat b_hi = (bfloat)15360.0f;
    const bfloat b_lo = (bfloat)(-15360.0f);
    const bfloat b_one = (bfloat)1.0f;
    const bfloat b_two = (bfloat)2.0f;
    const bfloat b_qtr = (bfloat)0.25f;
    const short128 i_bias = (short128)16252;
    const short128 i_rmag = (short128)0x7ef3;

    if (w_sc_is_bf16 != 0) {
        #pragma loop_unroll(1)
        for (int j = 0; j < 64; j += 4) {
            hgm_wsc_vlm[j + 0] = v_bf16_ld_tnsr_b((int5){(j + 0) << 7, 0, 0, 0, 0}, w_up_sc);
            hgm_wsc_vlm[j + 1] = v_bf16_ld_tnsr_b((int5){(j + 1) << 7, 0, 0, 0, 0}, w_up_sc);
            hgm_wsc_vlm[j + 2] = v_bf16_ld_tnsr_b((int5){(j + 2) << 7, 0, 0, 0, 0}, w_up_sc);
            hgm_wsc_vlm[j + 3] = v_bf16_ld_tnsr_b((int5){(j + 3) << 7, 0, 0, 0, 0}, w_up_sc);
        }
    } else {
        for (int j = 0; j < 64; ++j) {
            float64 w0 = v_f32_ld_tnsr_b((int5){j << 7,        0, 0, 0, 0}, w_up_sc) * v_neg_k;
            float64 w1 = v_f32_ld_tnsr_b((int5){(j << 7) + 64, 0, 0, 0, 0}, w_up_sc) * v_neg_k;
            hgm_wsc_vlm[j] = v_convert_f32_to_bf16_all_b((float128){w0, w1}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
        }
    }

    for (int t = begin[0]; t < lim; ++t) {
        const int gt = tok_base + t;
        float64 dsc = d_bcast_lane64(v_f32_ld_tnsr_b((int5){t, 0, 0, 0, 0}, s_down_sc), 0);
        bfloat128 dsc_b = v_convert_f32_to_bf16_all_b((float128){dsc, dsc}, SW_RHNE, z_bf, 1, 0);

        for (int j = 0; j < 16; j += 2) {
            const int cA = j << 7;
            const int cB = (j + 1) << 7;
            // 8-way interleaved 128-lane BF16 (j and j+1 x 4 streams -> ZERO 6-cycle VPU stalls!)
            bfloat128 sA0 = v_bf16_mul_b(hgm_wsc_vlm[j],      dsc_b, 0, z_bf, 1, 0);
            bfloat128 sA1 = v_bf16_mul_b(hgm_wsc_vlm[j + 16], dsc_b, 0, z_bf, 1, 0);
            bfloat128 sA2 = v_bf16_mul_b(hgm_wsc_vlm[j + 32], dsc_b, 0, z_bf, 1, 0);
            bfloat128 sA3 = v_bf16_mul_b(hgm_wsc_vlm[j + 48], dsc_b, 0, z_bf, 1, 0);
            bfloat128 sB0 = v_bf16_mul_b(hgm_wsc_vlm[j + 1],  dsc_b, 0, z_bf, 1, 0);
            bfloat128 sB1 = v_bf16_mul_b(hgm_wsc_vlm[j + 17], dsc_b, 0, z_bf, 1, 0);
            bfloat128 sB2 = v_bf16_mul_b(hgm_wsc_vlm[j + 33], dsc_b, 0, z_bf, 1, 0);
            bfloat128 sB3 = v_bf16_mul_b(hgm_wsc_vlm[j + 49], dsc_b, 0, z_bf, 1, 0);

            bfloat128 uA0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){cA,        t, 0, 0, 0}, s_up_raw), sA0, 0, z_bf, 1, 0);
            bfloat128 uA1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){cA + 2048, t, 0, 0, 0}, s_up_raw), sA1, 0, z_bf, 1, 0);
            bfloat128 uA2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){cA + 4096, t, 0, 0, 0}, s_up_raw), sA2, 0, z_bf, 1, 0);
            bfloat128 uA3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){cA + 6144, t, 0, 0, 0}, s_up_raw), sA3, 0, z_bf, 1, 0);
            bfloat128 uB0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){cB,        t, 0, 0, 0}, s_up_raw), sB0, 0, z_bf, 1, 0);
            bfloat128 uB1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){cB + 2048, t, 0, 0, 0}, s_up_raw), sB1, 0, z_bf, 1, 0);
            bfloat128 uB2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){cB + 4096, t, 0, 0, 0}, s_up_raw), sB2, 0, z_bf, 1, 0);
            bfloat128 uB3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){cB + 6144, t, 0, 0, 0}, s_up_raw), sB3, 0, z_bf, 1, 0);

            uA0 = v_bf16_min_b(v_bf16_max_b(uA0, b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
            uA1 = v_bf16_min_b(v_bf16_max_b(uA1, b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
            uA2 = v_bf16_min_b(v_bf16_max_b(uA2, b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
            uA3 = v_bf16_min_b(v_bf16_max_b(uA3, b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
            uB0 = v_bf16_min_b(v_bf16_max_b(uB0, b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
            uB1 = v_bf16_min_b(v_bf16_max_b(uB1, b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
            uB2 = v_bf16_min_b(v_bf16_max_b(uB2, b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
            uB3 = v_bf16_min_b(v_bf16_max_b(uB3, b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);

            bfloat128 dA0 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(uA0, SW_RHNE, (short128)0, 1, 0) + i_bias), b_one, 0, z_bf, 1, 0);
            bfloat128 dA1 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(uA1, SW_RHNE, (short128)0, 1, 0) + i_bias), b_one, 0, z_bf, 1, 0);
            bfloat128 dA2 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(uA2, SW_RHNE, (short128)0, 1, 0) + i_bias), b_one, 0, z_bf, 1, 0);
            bfloat128 dA3 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(uA3, SW_RHNE, (short128)0, 1, 0) + i_bias), b_one, 0, z_bf, 1, 0);
            bfloat128 dB0 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(uB0, SW_RHNE, (short128)0, 1, 0) + i_bias), b_one, 0, z_bf, 1, 0);
            bfloat128 dB1 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(uB1, SW_RHNE, (short128)0, 1, 0) + i_bias), b_one, 0, z_bf, 1, 0);
            bfloat128 dB2 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(uB2, SW_RHNE, (short128)0, 1, 0) + i_bias), b_one, 0, z_bf, 1, 0);
            bfloat128 dB3 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(uB3, SW_RHNE, (short128)0, 1, 0) + i_bias), b_one, 0, z_bf, 1, 0);

            bfloat128 rA0 = as_bfloat128(i_rmag - as_short128(dA0));
            bfloat128 rA1 = as_bfloat128(i_rmag - as_short128(dA1));
            bfloat128 rA2 = as_bfloat128(i_rmag - as_short128(dA2));
            bfloat128 rA3 = as_bfloat128(i_rmag - as_short128(dA3));
            bfloat128 rB0 = as_bfloat128(i_rmag - as_short128(dB0));
            bfloat128 rB1 = as_bfloat128(i_rmag - as_short128(dB1));
            bfloat128 rB2 = as_bfloat128(i_rmag - as_short128(dB2));
            bfloat128 rB3 = as_bfloat128(i_rmag - as_short128(dB3));

            bfloat128 gA0 = v_bf16_mul_b(rA0, v_bf16_mac_b(dA0, rA0, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);
            bfloat128 gA1 = v_bf16_mul_b(rA1, v_bf16_mac_b(dA1, rA1, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);
            bfloat128 gA2 = v_bf16_mul_b(rA2, v_bf16_mac_b(dA2, rA2, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);
            bfloat128 gA3 = v_bf16_mul_b(rA3, v_bf16_mac_b(dA3, rA3, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);
            bfloat128 gB0 = v_bf16_mul_b(rB0, v_bf16_mac_b(dB0, rB0, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);
            bfloat128 gB1 = v_bf16_mul_b(rB1, v_bf16_mac_b(dB1, rB1, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);
            bfloat128 gB2 = v_bf16_mul_b(rB2, v_bf16_mac_b(dB2, rB2, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);
            bfloat128 gB3 = v_bf16_mul_b(rB3, v_bf16_mac_b(dB3, rB3, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);

            bfloat128 xA0 = v_bf16_ld_tnsr_b((int5){cA,        t, 0, 0, 0}, s_xn_bf16);
            bfloat128 xA1 = v_bf16_ld_tnsr_b((int5){cA + 2048, t, 0, 0, 0}, s_xn_bf16);
            bfloat128 xA2 = v_bf16_ld_tnsr_b((int5){cA + 4096, t, 0, 0, 0}, s_xn_bf16);
            bfloat128 xA3 = v_bf16_ld_tnsr_b((int5){cA + 6144, t, 0, 0, 0}, s_xn_bf16);
            bfloat128 xB0 = v_bf16_ld_tnsr_b((int5){cB,        t, 0, 0, 0}, s_xn_bf16);
            bfloat128 xB1 = v_bf16_ld_tnsr_b((int5){cB + 2048, t, 0, 0, 0}, s_xn_bf16);
            bfloat128 xB2 = v_bf16_ld_tnsr_b((int5){cB + 4096, t, 0, 0, 0}, s_xn_bf16);
            bfloat128 xB3 = v_bf16_ld_tnsr_b((int5){cB + 6144, t, 0, 0, 0}, s_xn_bf16);

            bfloat128 pA01 = v_bf16_mac_b(gA1, xA1, v_bf16_mul_b(gA0, xA0, 0, z_bf, 1, 0), 0, 1, 0);
            bfloat128 pA23 = v_bf16_mac_b(gA3, xA3, v_bf16_mul_b(gA2, xA2, 0, z_bf, 1, 0), 0, 1, 0);
            bfloat128 pB01 = v_bf16_mac_b(gB1, xB1, v_bf16_mul_b(gB0, xB0, 0, z_bf, 1, 0), 0, 1, 0);
            bfloat128 pB23 = v_bf16_mac_b(gB3, xB3, v_bf16_mul_b(gB2, xB2, 0, z_bf, 1, 0), 0, 1, 0);

            v_bf16_st_tnsr((int5){cA, gt, 0, 0, 0}, mixed_out_hbm, v_bf16_mul_b(v_bf16_add_b(pA01, pA23, 0, z_bf, 1, 0), b_qtr, 0, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){cB, gt, 0, 0, 0}, mixed_out_hbm, v_bf16_mul_b(v_bf16_add_b(pB01, pB23, 0, z_bf, 1, 0), b_qtr, 0, z_bf, 1, 0));
        }
    }
}
