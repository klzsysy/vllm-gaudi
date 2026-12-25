// SPDX-License-Identifier: Apache-2.0
// 24-TPC Zero-Branch Per-Expert HW-Loop 2-Row 8-Way Zero-NOP Fused W13 Dequant + SwiGLU + FP8 Quant!
//   - Outer loop iterates by expert (eliminates ALL 3 per-row branches -> pure HW loop!).
//   - Inner loop processes 2 real rows at a time via 8-way zero-NOP SiLU (32 VRF regs <= 40, 0 spills!)
//     + 2-row interleaved 6-stage shuffle absmax + vector-prefetched x_perm_scale (64x fewer SRAM loads!).
#include "direct_common.h"

__local__ bfloat128 swf_gsc_bf[4];
__local__ bfloat128 swf_usc_bf[4];
__local__ uchar256  swf_ms_vlm[4];
__local__ int swf_ro[256];
__local__ int swf_cnt[256];
__local__ int swf_end[256];

#define SWF_SILU_X8(x0, x1, x2, x3, x4, x5, x6, x7, o0, o1, o2, o3, o4, o5, o6, o7) do { \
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
    _r0 = v_bf16_mul_b(_r0, _n0, 0, _zb, 1, 0); \
    _r1 = v_bf16_mul_b(_r1, _n1, 0, _zb, 1, 0); \
    _r2 = v_bf16_mul_b(_r2, _n2, 0, _zb, 1, 0); \
    _r3 = v_bf16_mul_b(_r3, _n3, 0, _zb, 1, 0); \
    _r4 = v_bf16_mul_b(_r4, _n4, 0, _zb, 1, 0); \
    _r5 = v_bf16_mul_b(_r5, _n5, 0, _zb, 1, 0); \
    _r6 = v_bf16_mul_b(_r6, _n6, 0, _zb, 1, 0); \
    _r7 = v_bf16_mul_b(_r7, _n7, 0, _zb, 1, 0); \
    (o0) = v_bf16_mul_b((x0), _r0, 0, _zb, 1, 0); \
    (o1) = v_bf16_mul_b((x1), _r1, 0, _zb, 1, 0); \
    (o2) = v_bf16_mul_b((x2), _r2, 0, _zb, 1, 0); \
    (o3) = v_bf16_mul_b((x3), _r3, 0, _zb, 1, 0); \
    (o4) = v_bf16_mul_b((x4), _r4, 0, _zb, 1, 0); \
    (o5) = v_bf16_mul_b((x5), _r5, 0, _zb, 1, 0); \
    (o6) = v_bf16_mul_b((x6), _r6, 0, _zb, 1, 0); \
    (o7) = v_bf16_mul_b((x7), _r7, 0, _zb, 1, 0); \
} while (0)

void main(tensor gu_bf16, tensor x_perm_scale, tensor w13_scale_bf,
          tensor row_off, tensor cnt, tensor act_fp8, tensor act_scale,
          int row_begin, int row_end, int e_begin, int e_end,
          float fp8_max, int tile_step, int max_tile, int sub_base) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r_start = row_begin + begin[0];
    const int r_stop = row_begin + end[0];
    const int r_lim = (r_stop < row_end) ? r_stop : row_end;
    if (r_start >= r_lim) return;

    const float inv_fp8_max = 1.0f / (fp8_max * 0.99f);
    const bfloat128 zbf = {0};
    const minifloat256 z8 = {0};
    {
        const uint64 lid = read_lane_id_4b_b();
        const uint64 l8 = lid & 7u;
        const uint64 grp = (lid & 8u) << 2;
        swf_ms_vlm[0] = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
        swf_ms_vlm[1] = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
        swf_ms_vlm[2] = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
        swf_ms_vlm[3] = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);
    }

    for (int e = e_begin; e < e_end; ++e) {
        int ro = s_i32_ld_g((__global__ int*)gen_addr((int5){e, 0, 0, 0, 0}, row_off));
        int n  = s_i32_ld_g((__global__ int*)gen_addr((int5){e, 0, 0, 0, 0}, cnt));
        swf_ro[e] = ro;
        swf_cnt[e] = n;
        swf_end[e] = ro + d_pad_expert_rows(n, tile_step, max_tile);
    }

    int cur_e = e_begin;
    while (cur_e < e_end && r_start >= swf_end[cur_e]) ++cur_e;

    #pragma loop_unroll(1)
    for (; cur_e < e_end; ++cur_e) {
        const int ro = swf_ro[cur_e];
        const int ee = swf_end[cur_e];
        if (ro >= r_lim) break;
        if (ee <= r_start) continue;

        const int real_b = (ro > r_start) ? ro : r_start;
        const int real_tot = ro + swf_cnt[cur_e];
        const int real_e = (real_tot < r_lim) ? real_tot : r_lim;
        const int pad_b = (real_tot > r_start) ? real_tot : r_start;
        const int pad_e = (ee < r_lim) ? ee : r_lim;

        if (real_b < real_e) {
            swf_gsc_bf[0] = v_bf16_ld_tnsr_b((int5){0,   cur_e, 0, 0, 0}, w13_scale_bf);
            swf_gsc_bf[1] = v_bf16_ld_tnsr_b((int5){128, cur_e, 0, 0, 0}, w13_scale_bf);
            swf_gsc_bf[2] = v_bf16_ld_tnsr_b((int5){256, cur_e, 0, 0, 0}, w13_scale_bf);
            swf_gsc_bf[3] = v_bf16_ld_tnsr_b((int5){384, cur_e, 0, 0, 0}, w13_scale_bf);
            swf_usc_bf[0] = v_bf16_ld_tnsr_b((int5){512, cur_e, 0, 0, 0}, w13_scale_bf);
            swf_usc_bf[1] = v_bf16_ld_tnsr_b((int5){640, cur_e, 0, 0, 0}, w13_scale_bf);
            swf_usc_bf[2] = v_bf16_ld_tnsr_b((int5){768, cur_e, 0, 0, 0}, w13_scale_bf);
            swf_usc_bf[3] = v_bf16_ld_tnsr_b((int5){896, cur_e, 0, 0, 0}, w13_scale_bf);

            int r = real_b;
            const int real_e2 = real_b + ((real_e - real_b) & ~1);
            #pragma loop_unroll(1)
            for (; r < real_e2; r += 2) {
                const int r1 = r + 1;
                const int ar = r - sub_base;
                const int ar1 = ar + 1;
                const bfloat b_xsA = (bfloat)s_f32_ld_g((__global__ float*)gen_addr((int5){r,  0, 0, 0, 0}, x_perm_scale));
                const bfloat b_xsB = (bfloat)s_f32_ld_g((__global__ float*)gen_addr((int5){r1, 0, 0, 0, 0}, x_perm_scale));

                    bfloat128 gA0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0,   ar,  0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_gsc_bf[0], b_xsA, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 gA1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, ar,  0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_gsc_bf[1], b_xsA, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 gA2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){256, ar,  0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_gsc_bf[2], b_xsA, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 gA3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){384, ar,  0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_gsc_bf[3], b_xsA, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 gB0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0,   ar1, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_gsc_bf[0], b_xsB, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 gB1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, ar1, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_gsc_bf[1], b_xsB, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 gB2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){256, ar1, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_gsc_bf[2], b_xsB, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 gB3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){384, ar1, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_gsc_bf[3], b_xsB, 0, zbf, 1, 0), 0, zbf, 1, 0);

                    bfloat128 sA0, sA1, sA2, sA3, sB0, sB1, sB2, sB3;
                    SWF_SILU_X8(gA0, gA1, gA2, gA3, gB0, gB1, gB2, gB3,
                                sA0, sA1, sA2, sA3, sB0, sB1, sB2, sB3);

                    bfloat128 uA0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){512, ar,  0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_usc_bf[0], b_xsA, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 uA1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){640, ar,  0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_usc_bf[1], b_xsA, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 uA2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){768, ar,  0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_usc_bf[2], b_xsA, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 uA3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){896, ar,  0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_usc_bf[3], b_xsA, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 uB0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){512, ar1, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_usc_bf[0], b_xsB, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 uB1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){640, ar1, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_usc_bf[1], b_xsB, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 uB2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){768, ar1, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_usc_bf[2], b_xsB, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 uB3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){896, ar1, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_usc_bf[3], b_xsB, 0, zbf, 1, 0), 0, zbf, 1, 0);

                    bfloat128 yA0 = v_bf16_mul_b(sA0, uA0, 0, zbf, 1, 0);
                    bfloat128 yA1 = v_bf16_mul_b(sA1, uA1, 0, zbf, 1, 0);
                    bfloat128 yA2 = v_bf16_mul_b(sA2, uA2, 0, zbf, 1, 0);
                    bfloat128 yA3 = v_bf16_mul_b(sA3, uA3, 0, zbf, 1, 0);
                    bfloat128 yB0 = v_bf16_mul_b(sB0, uB0, 0, zbf, 1, 0);
                    bfloat128 yB1 = v_bf16_mul_b(sB1, uB1, 0, zbf, 1, 0);
                    bfloat128 yB2 = v_bf16_mul_b(sB2, uB2, 0, zbf, 1, 0);
                    bfloat128 yB3 = v_bf16_mul_b(sB3, uB3, 0, zbf, 1, 0);

                    bfloat128 mA = v_bf16_max_b(
                        v_bf16_max_b(v_bf16_abs_b(yA0, 0, zbf, 1, 0), v_bf16_abs_b(yA1, 0, zbf, 1, 0), 0, zbf, 1, 0),
                        v_bf16_max_b(v_bf16_abs_b(yA2, 0, zbf, 1, 0), v_bf16_abs_b(yA3, 0, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 mB = v_bf16_max_b(
                        v_bf16_max_b(v_bf16_abs_b(yB0, 0, zbf, 1, 0), v_bf16_abs_b(yB1, 0, zbf, 1, 0), 0, zbf, 1, 0),
                        v_bf16_max_b(v_bf16_abs_b(yB2, 0, zbf, 1, 0), v_bf16_abs_b(yB3, 0, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
                    float128 mfA = v_convert_bf16_to_f32_all_b(mA, 0, (float128){0}, 1, 0);
                    float128 mfB = v_convert_bf16_to_f32_all_b(mB, 0, (float128){0}, 1, 0);
                    float64 amA = v_f32_max_b(mfA.v1, mfA.v2, 0, mfA.v1, 1, 0);
                    float64 amB = v_f32_max_b(mfB.v1, mfB.v2, 0, mfB.v1, 1, 0);
                    amA = v_f32_max_b(amA, v_f32_mov_dual_group_all_b(amA, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, amA, 1, 0);
                    amB = v_f32_max_b(amB, v_f32_mov_dual_group_all_b(amB, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, amB, 1, 0);
                    amA = v_f32_max_b(amA, v_f32_mov_dual_group_all_b(amA, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, amA, 1, 0);
                    amB = v_f32_max_b(amB, v_f32_mov_dual_group_all_b(amB, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, amB, 1, 0);
                    amA = v_f32_max_b(amA, v_f32_shuffle_b(amA, swf_ms_vlm[0], 0, 0), 0, amA, 1, 0);
                    amB = v_f32_max_b(amB, v_f32_shuffle_b(amB, swf_ms_vlm[0], 0, 0), 0, amB, 1, 0);
                    amA = v_f32_max_b(amA, v_f32_shuffle_b(amA, swf_ms_vlm[1], 0, 0), 0, amA, 1, 0);
                    amB = v_f32_max_b(amB, v_f32_shuffle_b(amB, swf_ms_vlm[1], 0, 0), 0, amB, 1, 0);
                    amA = v_f32_max_b(amA, v_f32_shuffle_b(amA, swf_ms_vlm[2], 0, 0), 0, amA, 1, 0);
                    amB = v_f32_max_b(amB, v_f32_shuffle_b(amB, swf_ms_vlm[2], 0, 0), 0, amB, 1, 0);
                    amA = v_f32_max_b(amA, v_f32_shuffle_b(amA, swf_ms_vlm[3], 0, 0), 0, amA, 1, 0);
                    amB = v_f32_max_b(amB, v_f32_shuffle_b(amB, swf_ms_vlm[3], 0, 0), 0, amB, 1, 0);

                    float64 scA = (amA + (float64)1e-8f) * (float64)inv_fp8_max;
                    float64 scB = (amB + (float64)1e-8f) * (float64)inv_fp8_max;
                    v_f32_st_tnsr_partial((int5){ar,  0, 0, 0, 0}, act_scale, scA, 0, 0);
                    v_f32_st_tnsr_partial((int5){ar1, 0, 0, 0, 0}, act_scale, scB, 0, 0);
                    float64 isA = d_recip_fast(scA), isB = d_recip_fast(scB);
                    bfloat128 ibA = v_convert_f32_to_bf16_all_b((float128){isA, isA}, SW_RHNE, zbf, 1, 0);
                    bfloat128 ibB = v_convert_f32_to_bf16_all_b((float128){isB, isB}, SW_RHNE, zbf, 1, 0);

                    bfloat128 qA0 = v_bf16_mul_b(yA0, ibA, 0, zbf, 1, 0);
                    bfloat128 qA1 = v_bf16_mul_b(yA1, ibA, 0, zbf, 1, 0);
                    bfloat128 qA2 = v_bf16_mul_b(yA2, ibA, 0, zbf, 1, 0);
                    bfloat128 qA3 = v_bf16_mul_b(yA3, ibA, 0, zbf, 1, 0);
                    bfloat128 qB0 = v_bf16_mul_b(yB0, ibB, 0, zbf, 1, 0);
                    bfloat128 qB1 = v_bf16_mul_b(yB1, ibB, 0, zbf, 1, 0);
                    bfloat128 qB2 = v_bf16_mul_b(yB2, ibB, 0, zbf, 1, 0);
                    bfloat128 qB3 = v_bf16_mul_b(yB3, ibB, 0, zbf, 1, 0);
                    v_f8_st_tnsr((int5){0,   ar,  0, 0, 0}, act_fp8, v_convert_bf16_to_f8_all_b((bfloat256){qA0, qA1}, SW_RHNE | SW_LINEAR, z8, 1, 0));
                    v_f8_st_tnsr((int5){256, ar,  0, 0, 0}, act_fp8, v_convert_bf16_to_f8_all_b((bfloat256){qA2, qA3}, SW_RHNE | SW_LINEAR, z8, 1, 0));
                    v_f8_st_tnsr((int5){0,   ar1, 0, 0, 0}, act_fp8, v_convert_bf16_to_f8_all_b((bfloat256){qB0, qB1}, SW_RHNE | SW_LINEAR, z8, 1, 0));
                    v_f8_st_tnsr((int5){256, ar1, 0, 0, 0}, act_fp8, v_convert_bf16_to_f8_all_b((bfloat256){qB2, qB3}, SW_RHNE | SW_LINEAR, z8, 1, 0));
                }
            if (r < real_e) {
                const int ar = r - sub_base;
                const bfloat b_xs = (bfloat)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, x_perm_scale));
                    bfloat128 g0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0,   ar, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_gsc_bf[0], b_xs, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 g1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, ar, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_gsc_bf[1], b_xs, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 g2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){256, ar, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_gsc_bf[2], b_xs, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 g3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){384, ar, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_gsc_bf[3], b_xs, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 s0, s1, s2, s3;
                    D_SILU_BF128_X4(g0, g1, g2, g3, s0, s1, s2, s3);
                    bfloat128 u0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){512, ar, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_usc_bf[0], b_xs, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 u1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){640, ar, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_usc_bf[1], b_xs, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 u2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){768, ar, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_usc_bf[2], b_xs, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 u3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){896, ar, 0, 0, 0}, gu_bf16), v_bf16_mul_b(swf_usc_bf[3], b_xs, 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 y0 = v_bf16_mul_b(s0, u0, 0, zbf, 1, 0);
                    bfloat128 y1 = v_bf16_mul_b(s1, u1, 0, zbf, 1, 0);
                    bfloat128 y2 = v_bf16_mul_b(s2, u2, 0, zbf, 1, 0);
                    bfloat128 y3 = v_bf16_mul_b(s3, u3, 0, zbf, 1, 0);
                    bfloat128 m03 = v_bf16_max_b(
                        v_bf16_max_b(v_bf16_abs_b(y0, 0, zbf, 1, 0), v_bf16_abs_b(y1, 0, zbf, 1, 0), 0, zbf, 1, 0),
                        v_bf16_max_b(v_bf16_abs_b(y2, 0, zbf, 1, 0), v_bf16_abs_b(y3, 0, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
                    float128 mf = v_convert_bf16_to_f32_all_b(m03, 0, (float128){0}, 1, 0);
                    float64 amax = v_f32_max_b(mf.v1, mf.v2, 0, mf.v1, 1, 0);
                    amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, amax, 1, 0);
                    amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, amax, 1, 0);
                    amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, swf_ms_vlm[0], 0, 0), 0, amax, 1, 0);
                    amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, swf_ms_vlm[1], 0, 0), 0, amax, 1, 0);
                    amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, swf_ms_vlm[2], 0, 0), 0, amax, 1, 0);
                    amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, swf_ms_vlm[3], 0, 0), 0, amax, 1, 0);
                    float64 scale = (amax + 1e-8f) * inv_fp8_max;
                    v_f32_st_tnsr_partial((int5){ar, 0, 0, 0, 0}, act_scale, scale, 0, 0);
                    float64 inv_s_f = d_recip_fast(scale);
                    bfloat128 inv_s = v_convert_f32_to_bf16_all_b((float128){inv_s_f, inv_s_f}, SW_RHNE, zbf, 1, 0);
                    bfloat128 q0 = v_bf16_mul_b(y0, inv_s, 0, zbf, 1, 0);
                    bfloat128 q1 = v_bf16_mul_b(y1, inv_s, 0, zbf, 1, 0);
                    bfloat128 q2 = v_bf16_mul_b(y2, inv_s, 0, zbf, 1, 0);
                    bfloat128 q3 = v_bf16_mul_b(y3, inv_s, 0, zbf, 1, 0);
                    v_f8_st_tnsr((int5){0,   ar, 0, 0, 0}, act_fp8, v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR, z8, 1, 0));
                    v_f8_st_tnsr((int5){256, ar, 0, 0, 0}, act_fp8, v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE | SW_LINEAR, z8, 1, 0));
                }
        }

        // Zero-branch HW loop for padded tail rows!
        #pragma loop_unroll(1)
        for (int r = pad_b; r < pad_e; ++r) {
            const int ar = r - sub_base;
            v_f8_st_tnsr((int5){0,   ar, 0, 0, 0}, act_fp8, z8);
            v_f8_st_tnsr((int5){256, ar, 0, 0, 0}, act_fp8, z8);
            s_f32_st_tnsr_s((int5){ar, 0, 0, 0, 0}, act_scale, 1e-8f);
        }
    }
}
