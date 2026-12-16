// SPDX-License-Identifier: Apache-2.0
// 24-TPC Zero-Branch 8-Way Zero-NOP 128-Lane BF16 HC Sigmoid Gate + 4-Stream Mean Mix + Per-Row FP8 Quant!
//   flags (in flags SRF):
//     bit 0: do_quant (0 = BF16 mixed_out only; 1 = FP8 out_fp8 + out_sc)
//     bit 1: native_f8 (1 = 1-cycle zero-SW_LINEAR FP8 for Attn; 0 = SW_LINEAR FP8 for MoE)
//     bit 2: w_sc_is_bf16 (1 = w_up_sc is pre-baked BF16 [-128*log2(e)*w_up_sc]; 0 = FP32 w_up_sc)
//   Hot path (do_quant=1, write_bf16=0): ZERO branches inside HW loop + 8-way sigmoid (~28 VRF regs <= 40)
//   + 0.25 scale-folding + 1-cycle native FP8 quant!
// Grid: [M, 1, 1, 1, 1], num_cores = min(24, M), split_dim = 0.
#include "direct_common.h"

__local__ bfloat128 hmq_wsc_vlm[64];  // 16 KiB VLM: cached BF16 (-128 * log2(e) * w_up_sc) [4 * 16]
__local__ bfloat128 hmq_mix_vlm[16];  //  4 KiB VLM: current token mixed [2048] for zero-reread FP8 quant!
__local__ uchar256  hmq_ms_vlm[4];    //  1 KiB VLM: shuffle masks

void main(tensor s_up_raw, tensor s_down_sc, tensor w_up_sc, tensor s_xn_bf16,
          tensor mixed_out_bf16, tensor out_fp8, tensor out_sc,
          int tok_base, int M_tile, int flags, int write_bf16, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < M_tile) ? end[0] : M_tile;
    if (begin[0] >= lim) return;

    const int do_quant = flags & 1;
    const int native_f8 = (flags >> 1) & 1;
    const int w_sc_is_bf16 = (flags >> 2) & 1;

    const bfloat128 z_bf = {0};
    const minifloat256 z_f8 = {0};
    const float64 v_neg_k = (float64)(-184.6649652337873f);
    const bfloat b_hi = (bfloat)15360.0f;
    const bfloat b_lo = (bfloat)(-15360.0f);
    const bfloat b_one = (bfloat)1.0f;
    const bfloat b_two = (bfloat)2.0f;
    const bfloat b_qtr = (bfloat)0.25f;
    const short128 i_bias = (short128)16252;
    const short128 i_rmag = (short128)0x7ef3;
    const float inv_fp8_max = 1.0f / (fp8_max * 0.99f);
    const float inv_fp8_max_qtr = 0.25f / (fp8_max * 0.99f);

    if (w_sc_is_bf16 != 0) {
        #pragma loop_unroll(1)
        for (int j = 0; j < 64; j += 4) {
            hmq_wsc_vlm[j + 0] = v_bf16_ld_tnsr_b((int5){(j + 0) << 7, 0, 0, 0, 0}, w_up_sc);
            hmq_wsc_vlm[j + 1] = v_bf16_ld_tnsr_b((int5){(j + 1) << 7, 0, 0, 0, 0}, w_up_sc);
            hmq_wsc_vlm[j + 2] = v_bf16_ld_tnsr_b((int5){(j + 2) << 7, 0, 0, 0, 0}, w_up_sc);
            hmq_wsc_vlm[j + 3] = v_bf16_ld_tnsr_b((int5){(j + 3) << 7, 0, 0, 0, 0}, w_up_sc);
        }
    } else {
        #pragma loop_unroll(1)
        for (int j = 0; j < 64; ++j) {
            float64 w0 = v_f32_ld_tnsr_b((int5){j << 7,        0, 0, 0, 0}, w_up_sc) * v_neg_k;
            float64 w1 = v_f32_ld_tnsr_b((int5){(j << 7) + 64, 0, 0, 0, 0}, w_up_sc) * v_neg_k;
            hmq_wsc_vlm[j] = v_convert_f32_to_bf16_all_b((float128){w0, w1}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
        }
    }

    {
        const uint64 lid = as_uint64(read_lane_id_4b_b());
        const uint64 l8 = lid & 7u;
        const uint64 grp = (lid & 8u) << 2;
        hmq_ms_vlm[0] = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
        hmq_ms_vlm[1] = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
        hmq_ms_vlm[2] = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
        hmq_ms_vlm[3] = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);
    }

    if (do_quant != 0 && write_bf16 == 0) {
        // HOT PATH (80/81 HC calls): ZERO branches inside HW loop + 8-way zero-NOP sigmoid + 0.25 scale-fold!
        #pragma loop_unroll(1)
        for (int t = begin[0]; t < lim; ++t) {
            const int gt = tok_base + t;
            float64 dsc = d_bcast_lane64(v_f32_ld_tnsr_b((int5){t, 0, 0, 0, 0}, s_down_sc), 0);
            bfloat128 dsc_b = v_convert_f32_to_bf16_all_b((float128){dsc, dsc}, SW_RHNE, z_bf, 1, 0);
            bfloat128 am0 = z_bf, am1 = z_bf;

            #pragma loop_unroll(1)
            for (int j = 0; j < 16; j += 2) {
                const int cA = j << 7;
                const int cB = (j + 1) << 7;
                bfloat128 sA0 = v_bf16_mul_b(hmq_wsc_vlm[j],      dsc_b, 0, z_bf, 1, 0);
                bfloat128 sA1 = v_bf16_mul_b(hmq_wsc_vlm[j + 16], dsc_b, 0, z_bf, 1, 0);
                bfloat128 sA2 = v_bf16_mul_b(hmq_wsc_vlm[j + 32], dsc_b, 0, z_bf, 1, 0);
                bfloat128 sA3 = v_bf16_mul_b(hmq_wsc_vlm[j + 48], dsc_b, 0, z_bf, 1, 0);
                bfloat128 sB0 = v_bf16_mul_b(hmq_wsc_vlm[j + 1],  dsc_b, 0, z_bf, 1, 0);
                bfloat128 sB1 = v_bf16_mul_b(hmq_wsc_vlm[j + 17], dsc_b, 0, z_bf, 1, 0);
                bfloat128 sB2 = v_bf16_mul_b(hmq_wsc_vlm[j + 33], dsc_b, 0, z_bf, 1, 0);
                bfloat128 sB3 = v_bf16_mul_b(hmq_wsc_vlm[j + 49], dsc_b, 0, z_bf, 1, 0);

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

                bfloat128 nA0 = v_bf16_mac_b(dA0, rA0, b_two, SW_NEG, 1, 0);
                bfloat128 nA1 = v_bf16_mac_b(dA1, rA1, b_two, SW_NEG, 1, 0);
                bfloat128 nA2 = v_bf16_mac_b(dA2, rA2, b_two, SW_NEG, 1, 0);
                bfloat128 nA3 = v_bf16_mac_b(dA3, rA3, b_two, SW_NEG, 1, 0);
                bfloat128 nB0 = v_bf16_mac_b(dB0, rB0, b_two, SW_NEG, 1, 0);
                bfloat128 nB1 = v_bf16_mac_b(dB1, rB1, b_two, SW_NEG, 1, 0);
                bfloat128 nB2 = v_bf16_mac_b(dB2, rB2, b_two, SW_NEG, 1, 0);
                bfloat128 nB3 = v_bf16_mac_b(dB3, rB3, b_two, SW_NEG, 1, 0);

                bfloat128 gA0 = v_bf16_mul_b(rA0, nA0, 0, z_bf, 1, 0);
                bfloat128 gA1 = v_bf16_mul_b(rA1, nA1, 0, z_bf, 1, 0);
                bfloat128 gA2 = v_bf16_mul_b(rA2, nA2, 0, z_bf, 1, 0);
                bfloat128 gA3 = v_bf16_mul_b(rA3, nA3, 0, z_bf, 1, 0);
                bfloat128 gB0 = v_bf16_mul_b(rB0, nB0, 0, z_bf, 1, 0);
                bfloat128 gB1 = v_bf16_mul_b(rB1, nB1, 0, z_bf, 1, 0);
                bfloat128 gB2 = v_bf16_mul_b(rB2, nB2, 0, z_bf, 1, 0);
                bfloat128 gB3 = v_bf16_mul_b(rB3, nB3, 0, z_bf, 1, 0);

                bfloat128 xA0 = v_bf16_ld_tnsr_b((int5){cA,        t, 0, 0, 0}, s_xn_bf16);
                bfloat128 xA1 = v_bf16_ld_tnsr_b((int5){cA + 2048, t, 0, 0, 0}, s_xn_bf16);
                bfloat128 xA2 = v_bf16_ld_tnsr_b((int5){cA + 4096, t, 0, 0, 0}, s_xn_bf16);
                bfloat128 xA3 = v_bf16_ld_tnsr_b((int5){cA + 6144, t, 0, 0, 0}, s_xn_bf16);
                bfloat128 xB0 = v_bf16_ld_tnsr_b((int5){cB,        t, 0, 0, 0}, s_xn_bf16);
                bfloat128 xB1 = v_bf16_ld_tnsr_b((int5){cB + 2048, t, 0, 0, 0}, s_xn_bf16);
                bfloat128 xB2 = v_bf16_ld_tnsr_b((int5){cB + 4096, t, 0, 0, 0}, s_xn_bf16);
                bfloat128 xB3 = v_bf16_ld_tnsr_b((int5){cB + 6144, t, 0, 0, 0}, s_xn_bf16);

                bfloat128 pA0 = v_bf16_mul_b(gA0, xA0, 0, z_bf, 1, 0);
                bfloat128 pA2 = v_bf16_mul_b(gA2, xA2, 0, z_bf, 1, 0);
                bfloat128 pB0 = v_bf16_mul_b(gB0, xB0, 0, z_bf, 1, 0);
                bfloat128 pB2 = v_bf16_mul_b(gB2, xB2, 0, z_bf, 1, 0);
                pA0 = v_bf16_mac_b(gA1, xA1, pA0, 0, 1, 0);
                pA2 = v_bf16_mac_b(gA3, xA3, pA2, 0, 1, 0);
                pB0 = v_bf16_mac_b(gB1, xB1, pB0, 0, 1, 0);
                pB2 = v_bf16_mac_b(gB3, xB3, pB2, 0, 1, 0);
                bfloat128 mA = v_bf16_add_b(pA0, pA2, 0, z_bf, 1, 0);
                bfloat128 mB = v_bf16_add_b(pB0, pB2, 0, z_bf, 1, 0);
                hmq_mix_vlm[j]     = mA;
                hmq_mix_vlm[j + 1] = mB;
                am0 = v_bf16_max_b(am0, v_bf16_abs_b(mA, 0, z_bf, 1, 0), 0, am0, 1, 0);
                am1 = v_bf16_max_b(am1, v_bf16_abs_b(mB, 0, z_bf, 1, 0), 0, am1, 1, 0);
            }

            float128 af = v_convert_bf16_to_f32_all_b(v_bf16_max_b(am0, am1, 0, am0, 1, 0), 0, (float128){0}, 1, 0);
            float64 amax = v_f32_max_b(af.v1, af.v2, 0, af.v1, 1, 0);
            amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, hmq_ms_vlm[0], 0, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, hmq_ms_vlm[1], 0, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, hmq_ms_vlm[2], 0, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, hmq_ms_vlm[3], 0, 0), 0, amax, 1, 0);
            float64 sc = (amax + (float64)1e-8f) * (float64)inv_fp8_max_qtr;
            v_f32_st_tnsr_partial((int5){gt, 0, 0, 0, 0}, out_sc, sc, 0, 0);
            float64 inv_s = d_recip_fast(sc) * (float64)0.25f;
            bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, z_bf, 1, 0);

            if (native_f8 != 0) {
                #pragma loop_unroll(1)
                for (int j = 0; j < 16; j += 8) {
                    bfloat128 q0 = v_bf16_mul_b(hmq_mix_vlm[j + 0], inv_b, 0, z_bf, 1, 0);
                    bfloat128 q1 = v_bf16_mul_b(hmq_mix_vlm[j + 1], inv_b, 0, z_bf, 1, 0);
                    bfloat128 q2 = v_bf16_mul_b(hmq_mix_vlm[j + 2], inv_b, 0, z_bf, 1, 0);
                    bfloat128 q3 = v_bf16_mul_b(hmq_mix_vlm[j + 3], inv_b, 0, z_bf, 1, 0);
                    bfloat128 q4 = v_bf16_mul_b(hmq_mix_vlm[j + 4], inv_b, 0, z_bf, 1, 0);
                    bfloat128 q5 = v_bf16_mul_b(hmq_mix_vlm[j + 5], inv_b, 0, z_bf, 1, 0);
                    bfloat128 q6 = v_bf16_mul_b(hmq_mix_vlm[j + 6], inv_b, 0, z_bf, 1, 0);
                    bfloat128 q7 = v_bf16_mul_b(hmq_mix_vlm[j + 7], inv_b, 0, z_bf, 1, 0);
                    minifloat256 f0 = v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE, z_f8, 1, 0);
                    minifloat256 f1 = v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE, z_f8, 1, 0);
                    minifloat256 f2 = v_convert_bf16_to_f8_all_b((bfloat256){q4, q5}, SW_RHNE, z_f8, 1, 0);
                    minifloat256 f3 = v_convert_bf16_to_f8_all_b((bfloat256){q6, q7}, SW_RHNE, z_f8, 1, 0);
                    v_f8_st_tnsr((int5){(j + 0) << 7, gt, 0, 0, 0}, out_fp8, f0);
                    v_f8_st_tnsr((int5){(j + 2) << 7, gt, 0, 0, 0}, out_fp8, f1);
                    v_f8_st_tnsr((int5){(j + 4) << 7, gt, 0, 0, 0}, out_fp8, f2);
                    v_f8_st_tnsr((int5){(j + 6) << 7, gt, 0, 0, 0}, out_fp8, f3);
                }
            } else {
                #pragma loop_unroll(1)
                for (int j = 0; j < 16; j += 4) {
                    bfloat128 q0 = v_bf16_mul_b(hmq_mix_vlm[j + 0], inv_b, 0, z_bf, 1, 0);
                    bfloat128 q1 = v_bf16_mul_b(hmq_mix_vlm[j + 1], inv_b, 0, z_bf, 1, 0);
                    bfloat128 q2 = v_bf16_mul_b(hmq_mix_vlm[j + 2], inv_b, 0, z_bf, 1, 0);
                    bfloat128 q3 = v_bf16_mul_b(hmq_mix_vlm[j + 3], inv_b, 0, z_bf, 1, 0);
                    minifloat256 f0 = v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR, z_f8, 1, 0);
                    minifloat256 f1 = v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE | SW_LINEAR, z_f8, 1, 0);
                    v_f8_st_tnsr((int5){(j + 0) << 7, gt, 0, 0, 0}, out_fp8, f0);
                    v_f8_st_tnsr((int5){(j + 2) << 7, gt, 0, 0, 0}, out_fp8, f1);
                }
            }
        }
    } else {
        // Fallback path (write_bf16=1 and/or do_quant=0): clean 4-way
        #pragma loop_unroll(1)
        for (int t = begin[0]; t < lim; ++t) {
            const int gt = tok_base + t;
            float64 dsc = d_bcast_lane64(v_f32_ld_tnsr_b((int5){t, 0, 0, 0, 0}, s_down_sc), 0);
            bfloat128 dsc_b = v_convert_f32_to_bf16_all_b((float128){dsc, dsc}, SW_RHNE, z_bf, 1, 0);
            bfloat128 amax_b = z_bf;
            #pragma loop_unroll(1)
            for (int j = 0; j < 16; ++j) {
                const int c = j << 7;
                bfloat128 s0 = v_bf16_mul_b(hmq_wsc_vlm[j],      dsc_b, 0, z_bf, 1, 0);
                bfloat128 s1 = v_bf16_mul_b(hmq_wsc_vlm[j + 16], dsc_b, 0, z_bf, 1, 0);
                bfloat128 s2 = v_bf16_mul_b(hmq_wsc_vlm[j + 32], dsc_b, 0, z_bf, 1, 0);
                bfloat128 s3 = v_bf16_mul_b(hmq_wsc_vlm[j + 48], dsc_b, 0, z_bf, 1, 0);
                bfloat128 u0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c,        t, 0, 0, 0}, s_up_raw), s0, 0, z_bf, 1, 0), b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
                bfloat128 u1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c + 2048, t, 0, 0, 0}, s_up_raw), s1, 0, z_bf, 1, 0), b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
                bfloat128 u2 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c + 4096, t, 0, 0, 0}, s_up_raw), s2, 0, z_bf, 1, 0), b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
                bfloat128 u3 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c + 6144, t, 0, 0, 0}, s_up_raw), s3, 0, z_bf, 1, 0), b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
                bfloat128 d0 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(u0, SW_RHNE, (short128)0, 1, 0) + i_bias), b_one, 0, z_bf, 1, 0);
                bfloat128 d1 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(u1, SW_RHNE, (short128)0, 1, 0) + i_bias), b_one, 0, z_bf, 1, 0);
                bfloat128 d2 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(u2, SW_RHNE, (short128)0, 1, 0) + i_bias), b_one, 0, z_bf, 1, 0);
                bfloat128 d3 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(u3, SW_RHNE, (short128)0, 1, 0) + i_bias), b_one, 0, z_bf, 1, 0);
                bfloat128 r0 = as_bfloat128(i_rmag - as_short128(d0));
                bfloat128 r1 = as_bfloat128(i_rmag - as_short128(d1));
                bfloat128 r2 = as_bfloat128(i_rmag - as_short128(d2));
                bfloat128 r3 = as_bfloat128(i_rmag - as_short128(d3));
                bfloat128 g0 = v_bf16_mul_b(r0, v_bf16_mac_b(d0, r0, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);
                bfloat128 g1 = v_bf16_mul_b(r1, v_bf16_mac_b(d1, r1, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);
                bfloat128 g2 = v_bf16_mul_b(r2, v_bf16_mac_b(d2, r2, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);
                bfloat128 g3 = v_bf16_mul_b(r3, v_bf16_mac_b(d3, r3, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);
                bfloat128 x0 = v_bf16_ld_tnsr_b((int5){c,        t, 0, 0, 0}, s_xn_bf16);
                bfloat128 x1 = v_bf16_ld_tnsr_b((int5){c + 2048, t, 0, 0, 0}, s_xn_bf16);
                bfloat128 x2 = v_bf16_ld_tnsr_b((int5){c + 4096, t, 0, 0, 0}, s_xn_bf16);
                bfloat128 x3 = v_bf16_ld_tnsr_b((int5){c + 6144, t, 0, 0, 0}, s_xn_bf16);
                bfloat128 p01 = v_bf16_mac_b(g1, x1, v_bf16_mul_b(g0, x0, 0, z_bf, 1, 0), 0, 1, 0);
                bfloat128 p23 = v_bf16_mac_b(g3, x3, v_bf16_mul_b(g2, x2, 0, z_bf, 1, 0), 0, 1, 0);
                bfloat128 mixed = v_bf16_mul_b(v_bf16_add_b(p01, p23, 0, z_bf, 1, 0), b_qtr, 0, z_bf, 1, 0);
                v_bf16_st_tnsr((int5){c, gt, 0, 0, 0}, mixed_out_bf16, mixed);
                hmq_mix_vlm[j] = mixed;
                amax_b = v_bf16_max_b(amax_b, v_bf16_abs_b(mixed, 0, z_bf, 1, 0), 0, amax_b, 1, 0);
            }
            if (do_quant != 0) {
                float128 af = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
                float64 amax = v_f32_max_b(af.v1, af.v2, 0, af.v1, 1, 0);
                amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, hmq_ms_vlm[0], 0, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, hmq_ms_vlm[1], 0, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, hmq_ms_vlm[2], 0, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, hmq_ms_vlm[3], 0, 0), 0, amax, 1, 0);
                float64 sc = (amax + (float64)1e-8f) * (float64)inv_fp8_max;
                v_f32_st_tnsr_partial((int5){gt, 0, 0, 0, 0}, out_sc, sc, 0, 0);
                float64 inv_s = d_recip_fast(sc);
                bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, z_bf, 1, 0);
                if (native_f8 != 0) {
                    #pragma loop_unroll(1)
                    for (int j = 0; j < 16; j += 4) {
                        bfloat128 q0 = v_bf16_mul_b(hmq_mix_vlm[j + 0], inv_b, 0, z_bf, 1, 0);
                        bfloat128 q1 = v_bf16_mul_b(hmq_mix_vlm[j + 1], inv_b, 0, z_bf, 1, 0);
                        bfloat128 q2 = v_bf16_mul_b(hmq_mix_vlm[j + 2], inv_b, 0, z_bf, 1, 0);
                        bfloat128 q3 = v_bf16_mul_b(hmq_mix_vlm[j + 3], inv_b, 0, z_bf, 1, 0);
                        v_f8_st_tnsr((int5){(j + 0) << 7, gt, 0, 0, 0}, out_fp8, v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE, z_f8, 1, 0));
                        v_f8_st_tnsr((int5){(j + 2) << 7, gt, 0, 0, 0}, out_fp8, v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE, z_f8, 1, 0));
                    }
                } else {
                    #pragma loop_unroll(1)
                    for (int j = 0; j < 16; j += 4) {
                        bfloat128 q0 = v_bf16_mul_b(hmq_mix_vlm[j + 0], inv_b, 0, z_bf, 1, 0);
                        bfloat128 q1 = v_bf16_mul_b(hmq_mix_vlm[j + 1], inv_b, 0, z_bf, 1, 0);
                        bfloat128 q2 = v_bf16_mul_b(hmq_mix_vlm[j + 2], inv_b, 0, z_bf, 1, 0);
                        bfloat128 q3 = v_bf16_mul_b(hmq_mix_vlm[j + 3], inv_b, 0, z_bf, 1, 0);
                        v_f8_st_tnsr((int5){(j + 0) << 7, gt, 0, 0, 0}, out_fp8, v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR, z_f8, 1, 0));
                        v_f8_st_tnsr((int5){(j + 2) << 7, gt, 0, 0, 0}, out_fp8, v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE | SW_LINEAR, z_f8, 1, 0));
                    }
                }
            }
        }
    }
}
