// SPDX-License-Identifier: Apache-2.0
// 24-TPC 2-Token 6-Way Zero-NOP 128-Lane BF16 HC Down SiLU + Zero-SW_LINEAR FP8 Quant + Block-Inject 2*Sigmoid!
// Reads SRAM s_di_raw [320, T_tile] BF16 -> SRAM s_down_fp8 [256, T_tile] + s_down_sc [T_tile] + inj_out [4, T]!
// Grid: [T_tile, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

void main(tensor s_di_raw, tensor s_xn_sc, tensor w_di_sc,
          tensor s_down_fp8, tensor s_down_sc, tensor inj_out_hbm,
          int tok_base, int T_tile, int use_combine, float inv_hc, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < T_tile) ? end[0] : T_tile;
    if (begin[0] >= lim) return;
    const float inv_fp8_max = 1.0f / (fp8_max * 0.99f);
    const bfloat128 z_bf = {0};
    const minifloat256 z_f8 = {0};
    const bfloat b_neg_k = (bfloat)(-184.6649652337873f);  // -128 * log2(e)
    const bfloat b_hi = (bfloat)15360.0f;
    const bfloat b_lo = (bfloat)(-15360.0f);
    const bfloat b_one = (bfloat)1.0f;
    const bfloat b_two = (bfloat)2.0f;
    const short128 i_bias = (short128)16252;
    const short128 i_rmag = (short128)0x7ef3;

    const uint64 lid = as_uint64(read_lane_id_4b_b());
    const uint64 l8 = lid & 7u;
    const uint64 grp = (lid & 8u) << 2;
    const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
    const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);

    // Load w_di_sc[0..255] * inv_hc once per core as 2 linear BF16 vectors!
    const float64 v_ihc = (float64)inv_hc;
    float64 w0 = v_f32_ld_tnsr_b((int5){0,   0, 0, 0, 0}, w_di_sc) * v_ihc;
    float64 w1 = v_f32_ld_tnsr_b((int5){64,  0, 0, 0, 0}, w_di_sc) * v_ihc;
    float64 w2 = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, w_di_sc) * v_ihc;
    float64 w3 = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, w_di_sc) * v_ihc;
    bfloat128 wb0 = v_convert_f32_to_bf16_all_b((float128){w0, w1}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
    bfloat128 wb1 = v_convert_f32_to_bf16_all_b((float128){w2, w3}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
    float64 wi = (use_combine != 0) ? (v_f32_ld_tnsr_b((int5){256, 0, 0, 0, 0}, w_di_sc) * v_ihc) : (float64)0.0f;
    bfloat128 wib = v_convert_f32_to_bf16_all_b((float128){wi, wi}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);

    int t = begin[0];
    // 2-token 6-way interleaved main loop (6 independent vectors = Gaudi2 6-cycle VPU latency -> 0 NOPs!)
    #pragma loop_unroll(1)
    for (; t + 1 < lim; t += 2) {
        const int tB = t + 1;
        float64 xsc2 = v_f32_ld_tnsr_b((int5){t, 0, 0, 0, 0}, s_xn_sc);
        float64 xscA = d_bcast_lane64(xsc2, 0);
        float64 xscB = d_bcast_lane64(xsc2, 1);
        bfloat128 xsc_bA = v_convert_f32_to_bf16_all_b((float128){xscA, xscA}, SW_RHNE, z_bf, 1, 0);
        bfloat128 xsc_bB = v_convert_f32_to_bf16_all_b((float128){xscB, xscB}, SW_RHNE, z_bf, 1, 0);

        bfloat128 s0A = v_bf16_mul_b(wb0, xsc_bA, 0, z_bf, 1, 0);
        bfloat128 s1A = v_bf16_mul_b(wb1, xsc_bA, 0, z_bf, 1, 0);
        bfloat128 s2A = v_bf16_mul_b(wib, xsc_bA, 0, z_bf, 1, 0);
        bfloat128 s0B = v_bf16_mul_b(wb0, xsc_bB, 0, z_bf, 1, 0);
        bfloat128 s1B = v_bf16_mul_b(wb1, xsc_bB, 0, z_bf, 1, 0);
        bfloat128 s2B = v_bf16_mul_b(wib, xsc_bB, 0, z_bf, 1, 0);

        bfloat128 x0A = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0,   t,  0, 0, 0}, s_di_raw), s0A, 0, z_bf, 1, 0);
        bfloat128 x1A = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, t,  0, 0, 0}, s_di_raw), s1A, 0, z_bf, 1, 0);
        bfloat128 x2A = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){256, t,  0, 0, 0}, s_di_raw), s2A, 0, z_bf, 1, 0);
        bfloat128 x0B = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0,   tB, 0, 0, 0}, s_di_raw), s0B, 0, z_bf, 1, 0);
        bfloat128 x1B = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, tB, 0, 0, 0}, s_di_raw), s1B, 0, z_bf, 1, 0);
        bfloat128 x2B = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){256, tB, 0, 0, 0}, s_di_raw), s2B, 0, z_bf, 1, 0);

        bfloat128 t0A = v_bf16_mul_b(x0A, b_neg_k, 0, z_bf, 1, 0);
        bfloat128 t1A = v_bf16_mul_b(x1A, b_neg_k, 0, z_bf, 1, 0);
        bfloat128 t2A = v_bf16_mul_b(x2A, b_neg_k, 0, z_bf, 1, 0);
        bfloat128 t0B = v_bf16_mul_b(x0B, b_neg_k, 0, z_bf, 1, 0);
        bfloat128 t1B = v_bf16_mul_b(x1B, b_neg_k, 0, z_bf, 1, 0);
        bfloat128 t2B = v_bf16_mul_b(x2B, b_neg_k, 0, z_bf, 1, 0);

        t0A = v_bf16_min_b(v_bf16_max_b(t0A, b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
        t1A = v_bf16_min_b(v_bf16_max_b(t1A, b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
        t2A = v_bf16_min_b(v_bf16_max_b(t2A, b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
        t0B = v_bf16_min_b(v_bf16_max_b(t0B, b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
        t1B = v_bf16_min_b(v_bf16_max_b(t1B, b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
        t2B = v_bf16_min_b(v_bf16_max_b(t2B, b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);

        short128 e0A = v_convert_bf16_to_i16_b(t0A, SW_RHNE, (short128)0, 1, 0) + i_bias;
        short128 e1A = v_convert_bf16_to_i16_b(t1A, SW_RHNE, (short128)0, 1, 0) + i_bias;
        short128 e2A = v_convert_bf16_to_i16_b(t2A, SW_RHNE, (short128)0, 1, 0) + i_bias;
        short128 e0B = v_convert_bf16_to_i16_b(t0B, SW_RHNE, (short128)0, 1, 0) + i_bias;
        short128 e1B = v_convert_bf16_to_i16_b(t1B, SW_RHNE, (short128)0, 1, 0) + i_bias;
        short128 e2B = v_convert_bf16_to_i16_b(t2B, SW_RHNE, (short128)0, 1, 0) + i_bias;

        bfloat128 d0A = v_bf16_add_b(as_bfloat128(e0A), b_one, 0, z_bf, 1, 0);
        bfloat128 d1A = v_bf16_add_b(as_bfloat128(e1A), b_one, 0, z_bf, 1, 0);
        bfloat128 d2A = v_bf16_add_b(as_bfloat128(e2A), b_one, 0, z_bf, 1, 0);
        bfloat128 d0B = v_bf16_add_b(as_bfloat128(e0B), b_one, 0, z_bf, 1, 0);
        bfloat128 d1B = v_bf16_add_b(as_bfloat128(e1B), b_one, 0, z_bf, 1, 0);
        bfloat128 d2B = v_bf16_add_b(as_bfloat128(e2B), b_one, 0, z_bf, 1, 0);

        bfloat128 r0A = as_bfloat128(i_rmag - as_short128(d0A));
        bfloat128 r1A = as_bfloat128(i_rmag - as_short128(d1A));
        bfloat128 r2A = as_bfloat128(i_rmag - as_short128(d2A));
        bfloat128 r0B = as_bfloat128(i_rmag - as_short128(d0B));
        bfloat128 r1B = as_bfloat128(i_rmag - as_short128(d1B));
        bfloat128 r2B = as_bfloat128(i_rmag - as_short128(d2B));

        bfloat128 nr0A = v_bf16_mac_b(d0A, r0A, b_two, SW_NEG, 1, 0);
        bfloat128 nr1A = v_bf16_mac_b(d1A, r1A, b_two, SW_NEG, 1, 0);
        bfloat128 nr2A = v_bf16_mac_b(d2A, r2A, b_two, SW_NEG, 1, 0);
        bfloat128 nr0B = v_bf16_mac_b(d0B, r0B, b_two, SW_NEG, 1, 0);
        bfloat128 nr1B = v_bf16_mac_b(d1B, r1B, b_two, SW_NEG, 1, 0);
        bfloat128 nr2B = v_bf16_mac_b(d2B, r2B, b_two, SW_NEG, 1, 0);

        r0A = v_bf16_mul_b(r0A, nr0A, 0, z_bf, 1, 0);
        r1A = v_bf16_mul_b(r1A, nr1A, 0, z_bf, 1, 0);
        r2A = v_bf16_mul_b(r2A, nr2A, 0, z_bf, 1, 0);
        r0B = v_bf16_mul_b(r0B, nr0B, 0, z_bf, 1, 0);
        r1B = v_bf16_mul_b(r1B, nr1B, 0, z_bf, 1, 0);
        r2B = v_bf16_mul_b(r2B, nr2B, 0, z_bf, 1, 0);

        bfloat128 a0A = v_bf16_mul_b(x0A, r0A, 0, z_bf, 1, 0);
        bfloat128 a1A = v_bf16_mul_b(x1A, r1A, 0, z_bf, 1, 0);
        bfloat128 a0B = v_bf16_mul_b(x0B, r0B, 0, z_bf, 1, 0);
        bfloat128 a1B = v_bf16_mul_b(x1B, r1B, 0, z_bf, 1, 0);
        if (use_combine != 0) {
            v_bf16_st_tnsr_partial((int5){0, tok_base + t,  0, 0, 0}, inj_out_hbm, v_bf16_mul_b(r2A, b_two, 0, z_bf, 1, 0), 3, 0);
            v_bf16_st_tnsr_partial((int5){0, tok_base + tB, 0, 0, 0}, inj_out_hbm, v_bf16_mul_b(r2B, b_two, 0, z_bf, 1, 0), 3, 0);
        }

        bfloat128 amA = v_bf16_max_b(v_bf16_abs_b(a0A, 0, z_bf, 1, 0), v_bf16_abs_b(a1A, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
        bfloat128 amB = v_bf16_max_b(v_bf16_abs_b(a0B, 0, z_bf, 1, 0), v_bf16_abs_b(a1B, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
        float128 afA = v_convert_bf16_to_f32_all_b(amA, 0, (float128){0}, 1, 0);
        float128 afB = v_convert_bf16_to_f32_all_b(amB, 0, (float128){0}, 1, 0);
        float64 mA = v_f32_max_b(afA.v1, afA.v2, 0, afA.v1, 1, 0);
        float64 mB = v_f32_max_b(afB.v1, afB.v2, 0, afB.v1, 1, 0);
        mA = v_f32_max_b(mA, v_f32_mov_dual_group_all_b(mA, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, mA, 1, 0);
        mB = v_f32_max_b(mB, v_f32_mov_dual_group_all_b(mB, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, mB, 1, 0);
        mA = v_f32_max_b(mA, v_f32_mov_dual_group_all_b(mA, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, mA, 1, 0);
        mB = v_f32_max_b(mB, v_f32_mov_dual_group_all_b(mB, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, mB, 1, 0);
        mA = v_f32_max_b(mA, v_f32_shuffle_b(mA, ms8, 0, 0), 0, mA, 1, 0);
        mB = v_f32_max_b(mB, v_f32_shuffle_b(mB, ms8, 0, 0), 0, mB, 1, 0);
        mA = v_f32_max_b(mA, v_f32_shuffle_b(mA, ms4, 0, 0), 0, mA, 1, 0);
        mB = v_f32_max_b(mB, v_f32_shuffle_b(mB, ms4, 0, 0), 0, mB, 1, 0);
        mA = v_f32_max_b(mA, v_f32_shuffle_b(mA, ms2, 0, 0), 0, mA, 1, 0);
        mB = v_f32_max_b(mB, v_f32_shuffle_b(mB, ms2, 0, 0), 0, mB, 1, 0);
        mA = v_f32_max_b(mA, v_f32_shuffle_b(mA, ms1, 0, 0), 0, mA, 1, 0);
        mB = v_f32_max_b(mB, v_f32_shuffle_b(mB, ms1, 0, 0), 0, mB, 1, 0);

        float64 scA = (mA + (float64)1e-8f) * (float64)inv_fp8_max;
        float64 scB = (mB + (float64)1e-8f) * (float64)inv_fp8_max;
        v_f32_st_tnsr_partial((int5){t,  0, 0, 0, 0}, s_down_sc, scA, 0, 0);
        v_f32_st_tnsr_partial((int5){tB, 0, 0, 0, 0}, s_down_sc, scB, 0, 0);

        float64 inv_sA = d_recip_fast(scA);
        float64 inv_sB = d_recip_fast(scB);
        bfloat128 inv_bA = v_convert_f32_to_bf16_all_b((float128){inv_sA, inv_sA}, SW_RHNE, z_bf, 1, 0);
        bfloat128 inv_bB = v_convert_f32_to_bf16_all_b((float128){inv_sB, inv_sB}, SW_RHNE, z_bf, 1, 0);
        bfloat128 q0A = v_bf16_mul_b(a0A, inv_bA, 0, z_bf, 1, 0);
        bfloat128 q1A = v_bf16_mul_b(a1A, inv_bA, 0, z_bf, 1, 0);
        bfloat128 q0B = v_bf16_mul_b(a0B, inv_bB, 0, z_bf, 1, 0);
        bfloat128 q1B = v_bf16_mul_b(a1B, inv_bB, 0, z_bf, 1, 0);
        v_f8_st_tnsr((int5){0, t,  0, 0, 0}, s_down_fp8,
                     v_convert_bf16_to_f8_all_b((bfloat256){q0A, q1A}, SW_RHNE, z_f8, 1, 0));
        v_f8_st_tnsr((int5){0, tB, 0, 0, 0}, s_down_fp8,
                     v_convert_bf16_to_f8_all_b((bfloat256){q0B, q1B}, SW_RHNE, z_f8, 1, 0));
    }

    // Tail for odd token count
    for (; t < lim; ++t) {
        float64 xsc = d_bcast_lane64(v_f32_ld_tnsr_b((int5){t, 0, 0, 0, 0}, s_xn_sc), 0);
        bfloat128 xsc_b = v_convert_f32_to_bf16_all_b((float128){xsc, xsc}, SW_RHNE, z_bf, 1, 0);

        bfloat128 s0 = v_bf16_mul_b(wb0, xsc_b, 0, z_bf, 1, 0);
        bfloat128 s1 = v_bf16_mul_b(wb1, xsc_b, 0, z_bf, 1, 0);
        bfloat128 s2 = v_bf16_mul_b(wib, xsc_b, 0, z_bf, 1, 0);

        bfloat128 x0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0,   t, 0, 0, 0}, s_di_raw), s0, 0, z_bf, 1, 0);
        bfloat128 x1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, t, 0, 0, 0}, s_di_raw), s1, 0, z_bf, 1, 0);
        bfloat128 x2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){256, t, 0, 0, 0}, s_di_raw), s2, 0, z_bf, 1, 0);

        bfloat128 t0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(x0, b_neg_k, 0, z_bf, 1, 0), b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
        bfloat128 t1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(x1, b_neg_k, 0, z_bf, 1, 0), b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);
        bfloat128 t2 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(x2, b_neg_k, 0, z_bf, 1, 0), b_lo, 0, z_bf, 1, 0), b_hi, 0, z_bf, 1, 0);

        short128 e0 = v_convert_bf16_to_i16_b(t0, SW_RHNE, (short128)0, 1, 0) + i_bias;
        short128 e1 = v_convert_bf16_to_i16_b(t1, SW_RHNE, (short128)0, 1, 0) + i_bias;
        short128 e2 = v_convert_bf16_to_i16_b(t2, SW_RHNE, (short128)0, 1, 0) + i_bias;

        bfloat128 d0 = v_bf16_add_b(as_bfloat128(e0), b_one, 0, z_bf, 1, 0);
        bfloat128 d1 = v_bf16_add_b(as_bfloat128(e1), b_one, 0, z_bf, 1, 0);
        bfloat128 d2 = v_bf16_add_b(as_bfloat128(e2), b_one, 0, z_bf, 1, 0);

        bfloat128 r0 = as_bfloat128(i_rmag - as_short128(d0));
        bfloat128 r1 = as_bfloat128(i_rmag - as_short128(d1));
        bfloat128 r2 = as_bfloat128(i_rmag - as_short128(d2));

        r0 = v_bf16_mul_b(r0, v_bf16_mac_b(d0, r0, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);
        r1 = v_bf16_mul_b(r1, v_bf16_mac_b(d1, r1, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);
        r2 = v_bf16_mul_b(r2, v_bf16_mac_b(d2, r2, b_two, SW_NEG, 1, 0), 0, z_bf, 1, 0);

        bfloat128 a0 = v_bf16_mul_b(x0, r0, 0, z_bf, 1, 0);
        bfloat128 a1 = v_bf16_mul_b(x1, r1, 0, z_bf, 1, 0);
        if (use_combine != 0) {
            v_bf16_st_tnsr_partial((int5){0, tok_base + t, 0, 0, 0}, inj_out_hbm, v_bf16_mul_b(r2, b_two, 0, z_bf, 1, 0), 3, 0);
        }

        bfloat128 am_b = v_bf16_max_b(v_bf16_abs_b(a0, 0, z_bf, 1, 0), v_bf16_abs_b(a1, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
        float128 af = v_convert_bf16_to_f32_all_b(am_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_max_b(af.v1, af.v2, 0, af.v1, 1, 0);
        amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, amax, 1, 0);
        amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, amax, 1, 0);
        amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms8, 0, 0), 0, amax, 1, 0);
        amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms4, 0, 0), 0, amax, 1, 0);
        amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms2, 0, 0), 0, amax, 1, 0);
        amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms1, 0, 0), 0, amax, 1, 0);
        float64 sc = (amax + (float64)1e-8f) * (float64)inv_fp8_max;
        v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, s_down_sc, sc, 0, 0);

        float64 inv_s = d_recip_fast(sc);
        bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, z_bf, 1, 0);
        bfloat128 q0 = v_bf16_mul_b(a0, inv_b, 0, z_bf, 1, 0);
        bfloat128 q1 = v_bf16_mul_b(a1, inv_b, 0, z_bf, 1, 0);
        v_f8_st_tnsr((int5){0, t, 0, 0, 0}, s_down_fp8,
                     v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE, z_f8, 1, 0));
    }
}
