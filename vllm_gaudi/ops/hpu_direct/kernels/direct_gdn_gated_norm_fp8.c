// SPDX-License-Identifier: Apache-2.0
// 24-TPC Zero-Branch 8-Head Zero-NOP GDN Gated RMSNorm + Zero-SW_LINEAR Native FP8 Quant!
// Hoists gate_is_sig OUTSIDE token loop (ZERO inner branches -> HW loop + 0 VLM spills + 8-way zero-NOP!)
// Grid: [seq_len, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

__local__ bfloat128 ggn_nb_vlm[8];   // 2 KiB VLM: 8 normalized heads before gate
__local__ bfloat128 ggn_y_vlm[32];   // 8 KiB VLM: 32 gated heads [4096] for zero-reread FP8 quant!
__local__ uchar256  ggn_ms_vlm[4];   // 1 KiB VLM: shuffle masks

// 8-way interleaved 128-lane BF16 Schraudolph Sigmoid (~28 VRF regs <= 40 -> ZERO spills, ZERO NOPs!)
#define GGN_SIGMOID_X8(x0, x1, x2, x3, x4, x5, x6, x7, o0, o1, o2, o3, o4, o5, o6, o7) do { \
    const bfloat _nk = (bfloat)(-184.6649652337873f); \
    const bfloat _lo = (bfloat)(-15360.0f), _hi = (bfloat)15360.0f; \
    const bfloat _one = (bfloat)1.0f, _two = (bfloat)2.0f; \
    const short128 _bi = (short128)16252, _rm = (short128)0x7ef3, _zs = (short128)0; \
    const bfloat128 _zb = {0}; \
    bfloat128 _t0 = v_bf16_mul_b((x0), _nk, 0, _zb, 1, 0); \
    bfloat128 _t1 = v_bf16_mul_b((x1), _nk, 0, _zb, 1, 0); \
    bfloat128 _t2 = v_bf16_mul_b((x2), _nk, 0, _zb, 1, 0); \
    bfloat128 _t3 = v_bf16_mul_b((x3), _nk, 0, _zb, 1, 0); \
    bfloat128 _t4 = v_bf16_mul_b((x4), _nk, 0, _zb, 1, 0); \
    bfloat128 _t5 = v_bf16_mul_b((x5), _nk, 0, _zb, 1, 0); \
    bfloat128 _t6 = v_bf16_mul_b((x6), _nk, 0, _zb, 1, 0); \
    bfloat128 _t7 = v_bf16_mul_b((x7), _nk, 0, _zb, 1, 0); \
    _t0 = v_bf16_min_b(v_bf16_max_b(_t0, _lo, 0, _zb, 1, 0), _hi, 0, _zb, 1, 0); \
    _t1 = v_bf16_min_b(v_bf16_max_b(_t1, _lo, 0, _zb, 1, 0), _hi, 0, _zb, 1, 0); \
    _t2 = v_bf16_min_b(v_bf16_max_b(_t2, _lo, 0, _zb, 1, 0), _hi, 0, _zb, 1, 0); \
    _t3 = v_bf16_min_b(v_bf16_max_b(_t3, _lo, 0, _zb, 1, 0), _hi, 0, _zb, 1, 0); \
    _t4 = v_bf16_min_b(v_bf16_max_b(_t4, _lo, 0, _zb, 1, 0), _hi, 0, _zb, 1, 0); \
    _t5 = v_bf16_min_b(v_bf16_max_b(_t5, _lo, 0, _zb, 1, 0), _hi, 0, _zb, 1, 0); \
    _t6 = v_bf16_min_b(v_bf16_max_b(_t6, _lo, 0, _zb, 1, 0), _hi, 0, _zb, 1, 0); \
    _t7 = v_bf16_min_b(v_bf16_max_b(_t7, _lo, 0, _zb, 1, 0), _hi, 0, _zb, 1, 0); \
    bfloat128 _d0 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(_t0, SW_RHNE, _zs, 1, 0) + _bi), _one, 0, _zb, 1, 0); \
    bfloat128 _d1 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(_t1, SW_RHNE, _zs, 1, 0) + _bi), _one, 0, _zb, 1, 0); \
    bfloat128 _d2 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(_t2, SW_RHNE, _zs, 1, 0) + _bi), _one, 0, _zb, 1, 0); \
    bfloat128 _d3 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(_t3, SW_RHNE, _zs, 1, 0) + _bi), _one, 0, _zb, 1, 0); \
    bfloat128 _d4 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(_t4, SW_RHNE, _zs, 1, 0) + _bi), _one, 0, _zb, 1, 0); \
    bfloat128 _d5 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(_t5, SW_RHNE, _zs, 1, 0) + _bi), _one, 0, _zb, 1, 0); \
    bfloat128 _d6 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(_t6, SW_RHNE, _zs, 1, 0) + _bi), _one, 0, _zb, 1, 0); \
    bfloat128 _d7 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(_t7, SW_RHNE, _zs, 1, 0) + _bi), _one, 0, _zb, 1, 0); \
    bfloat128 _r0 = as_bfloat128(_rm - as_short128(_d0)); \
    bfloat128 _r1 = as_bfloat128(_rm - as_short128(_d1)); \
    bfloat128 _r2 = as_bfloat128(_rm - as_short128(_d2)); \
    bfloat128 _r3 = as_bfloat128(_rm - as_short128(_d3)); \
    bfloat128 _r4 = as_bfloat128(_rm - as_short128(_d4)); \
    bfloat128 _r5 = as_bfloat128(_rm - as_short128(_d5)); \
    bfloat128 _r6 = as_bfloat128(_rm - as_short128(_d6)); \
    bfloat128 _r7 = as_bfloat128(_rm - as_short128(_d7)); \
    bfloat128 _n0 = v_bf16_mac_b(_d0, _r0, _two, SW_NEG, 1, 0); \
    bfloat128 _n1 = v_bf16_mac_b(_d1, _r1, _two, SW_NEG, 1, 0); \
    bfloat128 _n2 = v_bf16_mac_b(_d2, _r2, _two, SW_NEG, 1, 0); \
    bfloat128 _n3 = v_bf16_mac_b(_d3, _r3, _two, SW_NEG, 1, 0); \
    bfloat128 _n4 = v_bf16_mac_b(_d4, _r4, _two, SW_NEG, 1, 0); \
    bfloat128 _n5 = v_bf16_mac_b(_d5, _r5, _two, SW_NEG, 1, 0); \
    bfloat128 _n6 = v_bf16_mac_b(_d6, _r6, _two, SW_NEG, 1, 0); \
    bfloat128 _n7 = v_bf16_mac_b(_d7, _r7, _two, SW_NEG, 1, 0); \
    (o0) = v_bf16_mul_b(_r0, _n0, 0, _zb, 1, 0); \
    (o1) = v_bf16_mul_b(_r1, _n1, 0, _zb, 1, 0); \
    (o2) = v_bf16_mul_b(_r2, _n2, 0, _zb, 1, 0); \
    (o3) = v_bf16_mul_b(_r3, _n3, 0, _zb, 1, 0); \
    (o4) = v_bf16_mul_b(_r4, _n4, 0, _zb, 1, 0); \
    (o5) = v_bf16_mul_b(_r5, _n5, 0, _zb, 1, 0); \
    (o6) = v_bf16_mul_b(_r6, _n6, 0, _zb, 1, 0); \
    (o7) = v_bf16_mul_b(_r7, _n7, 0, _zb, 1, 0); \
} while (0)

#define GGN_TOKEN_LOOP(SILU_POST_) do { \
    _Pragma("loop_unroll(1)") \
    for (int r = begin[0]; r < lim; ++r) { \
        const int row = tok_off + r; \
        bfloat128 am0 = zbf, am1 = zbf, am2 = zbf, am3 = zbf; \
        _Pragma("loop_unroll(1)") \
        for (int g = 0; g < 4; ++g) { \
            const int h0 = g << 3; \
            const int h_off = h0 << 7; \
            bfloat128 ob0 = v_bf16_ld_tnsr_b((int5){0, h0 + 0, r, 0, 0}, t_gdn_out); \
            bfloat128 ob1 = v_bf16_ld_tnsr_b((int5){0, h0 + 1, r, 0, 0}, t_gdn_out); \
            bfloat128 ob2 = v_bf16_ld_tnsr_b((int5){0, h0 + 2, r, 0, 0}, t_gdn_out); \
            bfloat128 ob3 = v_bf16_ld_tnsr_b((int5){0, h0 + 3, r, 0, 0}, t_gdn_out); \
            bfloat128 ob4 = v_bf16_ld_tnsr_b((int5){0, h0 + 4, r, 0, 0}, t_gdn_out); \
            bfloat128 ob5 = v_bf16_ld_tnsr_b((int5){0, h0 + 5, r, 0, 0}, t_gdn_out); \
            bfloat128 ob6 = v_bf16_ld_tnsr_b((int5){0, h0 + 6, r, 0, 0}, t_gdn_out); \
            bfloat128 ob7 = v_bf16_ld_tnsr_b((int5){0, h0 + 7, r, 0, 0}, t_gdn_out); \
            ggn_nb_vlm[0] = ob0; ggn_nb_vlm[1] = ob1; ggn_nb_vlm[2] = ob2; ggn_nb_vlm[3] = ob3; \
            ggn_nb_vlm[4] = ob4; ggn_nb_vlm[5] = ob5; ggn_nb_vlm[6] = ob6; ggn_nb_vlm[7] = ob7; \
            float64 ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7; \
            { \
                float128 s0f = v_bf16_mac_acc32_b(ob0, ob0, (float128){0}, 0, 1, 0); \
                float128 s1f = v_bf16_mac_acc32_b(ob1, ob1, (float128){0}, 0, 1, 0); \
                float128 s2f = v_bf16_mac_acc32_b(ob2, ob2, (float128){0}, 0, 1, 0); \
                float128 s3f = v_bf16_mac_acc32_b(ob3, ob3, (float128){0}, 0, 1, 0); \
                ss0 = s0f.v1 + s0f.v2; ss1 = s1f.v1 + s1f.v2; \
                ss2 = s2f.v1 + s2f.v2; ss3 = s3f.v1 + s3f.v2; \
                float128 s4f = v_bf16_mac_acc32_b(ob4, ob4, (float128){0}, 0, 1, 0); \
                float128 s5f = v_bf16_mac_acc32_b(ob5, ob5, (float128){0}, 0, 1, 0); \
                float128 s6f = v_bf16_mac_acc32_b(ob6, ob6, (float128){0}, 0, 1, 0); \
                float128 s7f = v_bf16_mac_acc32_b(ob7, ob7, (float128){0}, 0, 1, 0); \
                ss4 = s4f.v1 + s4f.v2; ss5 = s5f.v1 + s5f.v2; \
                ss6 = s6f.v1 + s6f.v2; ss7 = s7f.v1 + s7f.v2; \
            } \
            { \
                const uchar256 ms8 = ggn_ms_vlm[0], ms4 = ggn_ms_vlm[1]; \
                const uchar256 ms2 = ggn_ms_vlm[2], ms1 = ggn_ms_vlm[3]; \
                D_SUM64_X4(ss0, ss1, ss2, ss3, ms8, ms4, ms2, ms1); \
                D_SUM64_X4(ss4, ss5, ss6, ss7, ms8, ms4, ms2, ms1); \
            } \
            ss0 = ss0 * inv_128 + v_eps; ss1 = ss1 * inv_128 + v_eps; \
            ss2 = ss2 * inv_128 + v_eps; ss3 = ss3 * inv_128 + v_eps; \
            ss4 = ss4 * inv_128 + v_eps; ss5 = ss5 * inv_128 + v_eps; \
            ss6 = ss6 * inv_128 + v_eps; ss7 = ss7 * inv_128 + v_eps; \
            float64 rs0, rs1, rs2, rs3, rs4, rs5, rs6, rs7; \
            D_RSQRT_FAST_X4(ss0, ss1, ss2, ss3, rs0, rs1, rs2, rs3); \
            D_RSQRT_FAST_X4(ss4, ss5, ss6, ss7, rs4, rs5, rs6, rs7); \
            bfloat128 nw0 = v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs0, rs0}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0); \
            bfloat128 nw1 = v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs1, rs1}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0); \
            bfloat128 nw2 = v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs2, rs2}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0); \
            bfloat128 nw3 = v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs3, rs3}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0); \
            bfloat128 nw4 = v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs4, rs4}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0); \
            bfloat128 nw5 = v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs5, rs5}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0); \
            bfloat128 nw6 = v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs6, rs6}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0); \
            bfloat128 nw7 = v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs7, rs7}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0); \
            ggn_nb_vlm[0] = v_bf16_mul_b(ggn_nb_vlm[0], nw0, 0, zbf, 1, 0); \
            ggn_nb_vlm[1] = v_bf16_mul_b(ggn_nb_vlm[1], nw1, 0, zbf, 1, 0); \
            ggn_nb_vlm[2] = v_bf16_mul_b(ggn_nb_vlm[2], nw2, 0, zbf, 1, 0); \
            ggn_nb_vlm[3] = v_bf16_mul_b(ggn_nb_vlm[3], nw3, 0, zbf, 1, 0); \
            ggn_nb_vlm[4] = v_bf16_mul_b(ggn_nb_vlm[4], nw4, 0, zbf, 1, 0); \
            ggn_nb_vlm[5] = v_bf16_mul_b(ggn_nb_vlm[5], nw5, 0, zbf, 1, 0); \
            ggn_nb_vlm[6] = v_bf16_mul_b(ggn_nb_vlm[6], nw6, 0, zbf, 1, 0); \
            ggn_nb_vlm[7] = v_bf16_mul_b(ggn_nb_vlm[7], nw7, 0, zbf, 1, 0); \
            bfloat128 zb0 = v_bf16_ld_tnsr_b((int5){8192 + h_off +   0, row, 0, 0, 0}, t_qkvz); \
            bfloat128 zb1 = v_bf16_ld_tnsr_b((int5){8192 + h_off + 128, row, 0, 0, 0}, t_qkvz); \
            bfloat128 zb2 = v_bf16_ld_tnsr_b((int5){8192 + h_off + 256, row, 0, 0, 0}, t_qkvz); \
            bfloat128 zb3 = v_bf16_ld_tnsr_b((int5){8192 + h_off + 384, row, 0, 0, 0}, t_qkvz); \
            bfloat128 zb4 = v_bf16_ld_tnsr_b((int5){8192 + h_off + 512, row, 0, 0, 0}, t_qkvz); \
            bfloat128 zb5 = v_bf16_ld_tnsr_b((int5){8192 + h_off + 640, row, 0, 0, 0}, t_qkvz); \
            bfloat128 zb6 = v_bf16_ld_tnsr_b((int5){8192 + h_off + 768, row, 0, 0, 0}, t_qkvz); \
            bfloat128 zb7 = v_bf16_ld_tnsr_b((int5){8192 + h_off + 896, row, 0, 0, 0}, t_qkvz); \
            bfloat128 gb0, gb1, gb2, gb3, gb4, gb5, gb6, gb7; \
            GGN_SIGMOID_X8(zb0, zb1, zb2, zb3, zb4, zb5, zb6, zb7, \
                           gb0, gb1, gb2, gb3, gb4, gb5, gb6, gb7); \
            SILU_POST_ \
            bfloat128 y0 = v_bf16_mul_b(ggn_nb_vlm[0], gb0, 0, zbf, 1, 0); \
            bfloat128 y1 = v_bf16_mul_b(ggn_nb_vlm[1], gb1, 0, zbf, 1, 0); \
            bfloat128 y2 = v_bf16_mul_b(ggn_nb_vlm[2], gb2, 0, zbf, 1, 0); \
            bfloat128 y3 = v_bf16_mul_b(ggn_nb_vlm[3], gb3, 0, zbf, 1, 0); \
            bfloat128 y4 = v_bf16_mul_b(ggn_nb_vlm[4], gb4, 0, zbf, 1, 0); \
            bfloat128 y5 = v_bf16_mul_b(ggn_nb_vlm[5], gb5, 0, zbf, 1, 0); \
            bfloat128 y6 = v_bf16_mul_b(ggn_nb_vlm[6], gb6, 0, zbf, 1, 0); \
            bfloat128 y7 = v_bf16_mul_b(ggn_nb_vlm[7], gb7, 0, zbf, 1, 0); \
            ggn_y_vlm[h0 + 0] = y0; ggn_y_vlm[h0 + 1] = y1; \
            ggn_y_vlm[h0 + 2] = y2; ggn_y_vlm[h0 + 3] = y3; \
            ggn_y_vlm[h0 + 4] = y4; ggn_y_vlm[h0 + 5] = y5; \
            ggn_y_vlm[h0 + 6] = y6; ggn_y_vlm[h0 + 7] = y7; \
            bfloat128 a0 = v_bf16_abs_b(y0, 0, zbf, 1, 0); \
            bfloat128 a1 = v_bf16_abs_b(y1, 0, zbf, 1, 0); \
            bfloat128 a2 = v_bf16_abs_b(y2, 0, zbf, 1, 0); \
            bfloat128 a3 = v_bf16_abs_b(y3, 0, zbf, 1, 0); \
            bfloat128 a4 = v_bf16_abs_b(y4, 0, zbf, 1, 0); \
            bfloat128 a5 = v_bf16_abs_b(y5, 0, zbf, 1, 0); \
            bfloat128 a6 = v_bf16_abs_b(y6, 0, zbf, 1, 0); \
            bfloat128 a7 = v_bf16_abs_b(y7, 0, zbf, 1, 0); \
            am0 = v_bf16_max_b(am0, a0, 0, am0, 1, 0); \
            am1 = v_bf16_max_b(am1, a1, 0, am1, 1, 0); \
            am2 = v_bf16_max_b(am2, a2, 0, am2, 1, 0); \
            am3 = v_bf16_max_b(am3, a3, 0, am3, 1, 0); \
            am0 = v_bf16_max_b(am0, a4, 0, am0, 1, 0); \
            am1 = v_bf16_max_b(am1, a5, 0, am1, 1, 0); \
            am2 = v_bf16_max_b(am2, a6, 0, am2, 1, 0); \
            am3 = v_bf16_max_b(am3, a7, 0, am3, 1, 0); \
        } \
        bfloat128 amax_b = v_bf16_max_b(v_bf16_max_b(am0, am1, 0, am0, 1, 0), \
                                        v_bf16_max_b(am2, am3, 0, am2, 1, 0), 0, am0, 1, 0); \
        float128 af = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0); \
        float64 amax = v_f32_max_b(af.v1, af.v2, 0, af.v1, 1, 0); \
        amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, amax, 1, 0); \
        amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, amax, 1, 0); \
        amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ggn_ms_vlm[0], 0, 0), 0, amax, 1, 0); \
        amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ggn_ms_vlm[1], 0, 0), 0, amax, 1, 0); \
        amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ggn_ms_vlm[2], 0, 0), 0, amax, 1, 0); \
        amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ggn_ms_vlm[3], 0, 0), 0, amax, 1, 0); \
        float64 sc = (amax + (float64)1e-8f) * (float64)inv_fp8_max; \
        v_f32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, t_out_sc, sc, 0, 0); \
        float64 inv_s = d_recip_fast(sc); \
        bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, zbf, 1, 0); \
        _Pragma("loop_unroll(1)") \
        for (int j = 0; j < 32; j += 8) { \
            bfloat128 q0 = v_bf16_mul_b(ggn_y_vlm[j + 0], inv_b, 0, zbf, 1, 0); \
            bfloat128 q1 = v_bf16_mul_b(ggn_y_vlm[j + 1], inv_b, 0, zbf, 1, 0); \
            bfloat128 q2 = v_bf16_mul_b(ggn_y_vlm[j + 2], inv_b, 0, zbf, 1, 0); \
            bfloat128 q3 = v_bf16_mul_b(ggn_y_vlm[j + 3], inv_b, 0, zbf, 1, 0); \
            bfloat128 q4 = v_bf16_mul_b(ggn_y_vlm[j + 4], inv_b, 0, zbf, 1, 0); \
            bfloat128 q5 = v_bf16_mul_b(ggn_y_vlm[j + 5], inv_b, 0, zbf, 1, 0); \
            bfloat128 q6 = v_bf16_mul_b(ggn_y_vlm[j + 6], inv_b, 0, zbf, 1, 0); \
            bfloat128 q7 = v_bf16_mul_b(ggn_y_vlm[j + 7], inv_b, 0, zbf, 1, 0); \
            minifloat256 f0 = v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE, zf8, 1, 0); \
            minifloat256 f1 = v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE, zf8, 1, 0); \
            minifloat256 f2 = v_convert_bf16_to_f8_all_b((bfloat256){q4, q5}, SW_RHNE, zf8, 1, 0); \
            minifloat256 f3 = v_convert_bf16_to_f8_all_b((bfloat256){q6, q7}, SW_RHNE, zf8, 1, 0); \
            v_f8_st_tnsr((int5){(j + 0) << 7, row, 0, 0, 0}, t_out_fp8, f0); \
            v_f8_st_tnsr((int5){(j + 2) << 7, row, 0, 0, 0}, t_out_fp8, f1); \
            v_f8_st_tnsr((int5){(j + 4) << 7, row, 0, 0, 0}, t_out_fp8, f2); \
            v_f8_st_tnsr((int5){(j + 6) << 7, row, 0, 0, 0}, t_out_fp8, f3); \
        } \
    } \
} while (0)

void main(tensor t_qkvz, tensor t_nw, tensor t_gdn_out, tensor t_out_fp8, tensor t_out_sc,
          int tok_off, int seq_len, int gate_is_sig, float eps, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < seq_len) ? end[0] : seq_len;
    if (begin[0] >= lim) return;

    const bfloat128 zbf = {0};
    const minifloat256 zf8 = {0};
    const float inv_128 = 1.0f / 128.0f;
    const float64 v_eps = (float64)eps;
    const float inv_fp8_max = 1.0f / (fp8_max * 0.99f);

    {
        const uint64 lid = as_uint64(read_lane_id_4b_b());
        const uint64 l8 = lid & 7u;
        const uint64 grp = (lid & 8u) << 2;
        ggn_ms_vlm[0] = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
        ggn_ms_vlm[1] = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
        ggn_ms_vlm[2] = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
        ggn_ms_vlm[3] = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);
    }

    const bfloat128 nw_bf = v_convert_f32_to_bf16_all_b(
        (float128){v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, t_nw),
                   v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, t_nw)},
        SW_RHNE | SW_LINEAR, zbf, 1, 0);

    if (gate_is_sig != 0) {
        GGN_TOKEN_LOOP({});
    } else {
        GGN_TOKEN_LOOP({
            gb0 = v_bf16_mul_b(zb0, gb0, 0, zbf, 1, 0);
            gb1 = v_bf16_mul_b(zb1, gb1, 0, zbf, 1, 0);
            gb2 = v_bf16_mul_b(zb2, gb2, 0, zbf, 1, 0);
            gb3 = v_bf16_mul_b(zb3, gb3, 0, zbf, 1, 0);
            gb4 = v_bf16_mul_b(zb4, gb4, 0, zbf, 1, 0);
            gb5 = v_bf16_mul_b(zb5, gb5, 0, zbf, 1, 0);
            gb6 = v_bf16_mul_b(zb6, gb6, 0, zbf, 1, 0);
            gb7 = v_bf16_mul_b(zb7, gb7, 0, zbf, 1, 0);
        });
    }
    #undef GGN_TOKEN_LOOP
}
