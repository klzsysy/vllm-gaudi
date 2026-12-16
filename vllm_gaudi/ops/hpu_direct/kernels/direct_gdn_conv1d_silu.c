// SPDX-License-Identifier: Apache-2.0
// 24-TPC Zero-Branch 8-Token Zero-NOP Standalone GDN Causal Conv1d (K=4) + SiLU + Split Q/K/V!
// Processes 8 tokens/iter with hoisted Q/K/V dispatch (HW loop, ZERO inner branches, ZERO VLM spills!)
// Grid: [64 * n_tb, 1, 1, 1, 1], chunk_t = 256, n_tb = (seq_len + 255) >> 8, 24 cores.
// flags bit0 = has_bias, bit1 = skip_store.
#include "direct_common.h"

__local__ bfloat128 gcv_w_vlm[4];    // 4 taps
__local__ float64   gcv_b_vlm[2];    // [b_ev, b_od]

static inline float128 gcv_deinterleave_evod(
    float64 f0, float64 f1, int64 v_lane, int64 v_l16, int64 v_l8) {
    const float64 zf = (float64)0.0f;
    float64 e0 = zf, e1 = zf, o0 = zf, o1 = zf;
    for (int k = 0; k < 8; ++k) {
        const int se = k << 1;
        const int so = se + 1;
        const unsigned int be = (unsigned int)((se & 7) | ((se & 8) << 2) | 0x80);
        const unsigned int bo = (unsigned int)((so & 7) | ((so & 8) << 2) | 0x80);
        const uchar256 me = (uchar256)(uint64)(be * 0x01010101u);
        const uchar256 mo = (uchar256)(uint64)(bo * 0x01010101u);
        e0 = v_f32_sel_eq_i32_b(v_l8, k, v_f32_shuffle_b(f0, me, 0, 0), e0, 0, zf, 1, 0);
        e1 = v_f32_sel_eq_i32_b(v_l8, k, v_f32_shuffle_b(f1, me, 0, 0), e1, 0, zf, 1, 0);
        o0 = v_f32_sel_eq_i32_b(v_l8, k, v_f32_shuffle_b(f0, mo, 0, 0), o0, 0, zf, 1, 0);
        o1 = v_f32_sel_eq_i32_b(v_l8, k, v_f32_shuffle_b(f1, mo, 0, 0), o1, 0, zf, 1, 0);
    }
    float64 ev_lo = v_f32_sel_less_i32_b(v_lane, 32,
        v_f32_mov_dual_group_all_b(e0, 0xffffffff, 0, 2, 0, 0, D_W_ALL_DG, 0),
        v_f32_mov_dual_group_all_b(e1, 0xffffffff, 0, 0, 0, 2, D_W_ALL_DG, 0), 0, zf, 1, 0);
    float64 ev_hi = v_f32_sel_less_i32_b(v_lane, 32,
        v_f32_mov_dual_group_all_b(e0, 0xffffffff, 1, 3, 0, 0, D_W_ALL_DG, 0),
        v_f32_mov_dual_group_all_b(e1, 0xffffffff, 0, 0, 1, 3, D_W_ALL_DG, 0), 0, zf, 1, 0);
    float64 ev = v_f32_sel_less_i32_b(v_l16, 8, ev_lo, ev_hi, 0, zf, 1, 0);

    float64 od_lo = v_f32_sel_less_i32_b(v_lane, 32,
        v_f32_mov_dual_group_all_b(o0, 0xffffffff, 0, 2, 0, 0, D_W_ALL_DG, 0),
        v_f32_mov_dual_group_all_b(o1, 0xffffffff, 0, 0, 0, 2, D_W_ALL_DG, 0), 0, zf, 1, 0);
    float64 od_hi = v_f32_sel_less_i32_b(v_lane, 32,
        v_f32_mov_dual_group_all_b(o0, 0xffffffff, 1, 3, 0, 0, D_W_ALL_DG, 0),
        v_f32_mov_dual_group_all_b(o1, 0xffffffff, 0, 0, 1, 3, D_W_ALL_DG, 0), 0, zf, 1, 0);
    float64 od = v_f32_sel_less_i32_b(v_l16, 8, od_lo, od_hi, 0, zf, 1, 0);
    return (float128){ev, od};
}

// 8-way interleaved 128-lane BF16 Schraudolph SiLU (32 VRF regs <= 40 -> ZERO spills, ZERO NOPs!)
#define GCV_SILU_X8(x0, x1, x2, x3, x4, x5, x6, x7, o0, o1, o2, o3, o4, o5, o6, o7) do { \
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

#define GCV_LOOP8(OUT_TNSR_, OUT_CH_) do { \
    const int _r_vec_end = r_start + ((r_end - r_start) & ~7); \
    _Pragma("loop_unroll(1)") \
    for (; r < _r_vec_end; r += 8) { \
        const int _row = tok_off + r; \
        bfloat128 _x0 = v_bf16_ld_tnsr_b((int5){ch, _row + 0, 0, 0, 0}, t_in); \
        bfloat128 _x1 = v_bf16_ld_tnsr_b((int5){ch, _row + 1, 0, 0, 0}, t_in); \
        bfloat128 _x2 = v_bf16_ld_tnsr_b((int5){ch, _row + 2, 0, 0, 0}, t_in); \
        bfloat128 _x3 = v_bf16_ld_tnsr_b((int5){ch, _row + 3, 0, 0, 0}, t_in); \
        bfloat128 _x4 = v_bf16_ld_tnsr_b((int5){ch, _row + 4, 0, 0, 0}, t_in); \
        bfloat128 _x5 = v_bf16_ld_tnsr_b((int5){ch, _row + 5, 0, 0, 0}, t_in); \
        bfloat128 _x6 = v_bf16_ld_tnsr_b((int5){ch, _row + 6, 0, 0, 0}, t_in); \
        bfloat128 _x7 = v_bf16_ld_tnsr_b((int5){ch, _row + 7, 0, 0, 0}, t_in); \
        bfloat128 _y0, _y1, _y2, _y3, _y4, _y5, _y6, _y7; \
        { \
            const bfloat128 _w0 = gcv_w_vlm[0], _w1 = gcv_w_vlm[1], _w2 = gcv_w_vlm[2], _w3 = gcv_w_vlm[3]; \
            const float128 _bi = (float128){gcv_b_vlm[0], gcv_b_vlm[1]}; \
            float128 _a0 = v_bf16_mac_acc32_b(rb0, _w0, _bi, 0, 1, 0); \
            float128 _a1 = v_bf16_mac_acc32_b(rb1, _w0, _bi, 0, 1, 0); \
            float128 _a2 = v_bf16_mac_acc32_b(rb2, _w0, _bi, 0, 1, 0); \
            float128 _a3 = v_bf16_mac_acc32_b(_x0, _w0, _bi, 0, 1, 0); \
            _a0 = v_bf16_mac_acc32_b(rb1, _w1, _a0, 0, 1, 0); \
            _a1 = v_bf16_mac_acc32_b(rb2, _w1, _a1, 0, 1, 0); \
            _a2 = v_bf16_mac_acc32_b(_x0, _w1, _a2, 0, 1, 0); \
            _a3 = v_bf16_mac_acc32_b(_x1, _w1, _a3, 0, 1, 0); \
            _a0 = v_bf16_mac_acc32_b(rb2, _w2, _a0, 0, 1, 0); \
            _a1 = v_bf16_mac_acc32_b(_x0, _w2, _a1, 0, 1, 0); \
            _a2 = v_bf16_mac_acc32_b(_x1, _w2, _a2, 0, 1, 0); \
            _a3 = v_bf16_mac_acc32_b(_x2, _w2, _a3, 0, 1, 0); \
            _a0 = v_bf16_mac_acc32_b(_x0, _w3, _a0, 0, 1, 0); \
            _a1 = v_bf16_mac_acc32_b(_x1, _w3, _a1, 0, 1, 0); \
            _a2 = v_bf16_mac_acc32_b(_x2, _w3, _a2, 0, 1, 0); \
            _a3 = v_bf16_mac_acc32_b(_x3, _w3, _a3, 0, 1, 0); \
            _y0 = v_convert_f32_to_bf16_all_b(_a0, SW_RHNE, zbf, 1, 0); \
            _y1 = v_convert_f32_to_bf16_all_b(_a1, SW_RHNE, zbf, 1, 0); \
            _y2 = v_convert_f32_to_bf16_all_b(_a2, SW_RHNE, zbf, 1, 0); \
            _y3 = v_convert_f32_to_bf16_all_b(_a3, SW_RHNE, zbf, 1, 0); \
            float128 _a4 = v_bf16_mac_acc32_b(_x1, _w0, _bi, 0, 1, 0); \
            float128 _a5 = v_bf16_mac_acc32_b(_x2, _w0, _bi, 0, 1, 0); \
            float128 _a6 = v_bf16_mac_acc32_b(_x3, _w0, _bi, 0, 1, 0); \
            float128 _a7 = v_bf16_mac_acc32_b(_x4, _w0, _bi, 0, 1, 0); \
            _a4 = v_bf16_mac_acc32_b(_x2, _w1, _a4, 0, 1, 0); \
            _a5 = v_bf16_mac_acc32_b(_x3, _w1, _a5, 0, 1, 0); \
            _a6 = v_bf16_mac_acc32_b(_x4, _w1, _a6, 0, 1, 0); \
            _a7 = v_bf16_mac_acc32_b(_x5, _w1, _a7, 0, 1, 0); \
            _a4 = v_bf16_mac_acc32_b(_x3, _w2, _a4, 0, 1, 0); \
            _a5 = v_bf16_mac_acc32_b(_x4, _w2, _a5, 0, 1, 0); \
            _a6 = v_bf16_mac_acc32_b(_x5, _w2, _a6, 0, 1, 0); \
            _a7 = v_bf16_mac_acc32_b(_x6, _w2, _a7, 0, 1, 0); \
            _a4 = v_bf16_mac_acc32_b(_x4, _w3, _a4, 0, 1, 0); \
            _a5 = v_bf16_mac_acc32_b(_x5, _w3, _a5, 0, 1, 0); \
            _a6 = v_bf16_mac_acc32_b(_x6, _w3, _a6, 0, 1, 0); \
            _a7 = v_bf16_mac_acc32_b(_x7, _w3, _a7, 0, 1, 0); \
            _y4 = v_convert_f32_to_bf16_all_b(_a4, SW_RHNE, zbf, 1, 0); \
            _y5 = v_convert_f32_to_bf16_all_b(_a5, SW_RHNE, zbf, 1, 0); \
            _y6 = v_convert_f32_to_bf16_all_b(_a6, SW_RHNE, zbf, 1, 0); \
            _y7 = v_convert_f32_to_bf16_all_b(_a7, SW_RHNE, zbf, 1, 0); \
        } \
        rb0 = _x5; rb1 = _x6; rb2 = _x7; \
        bfloat128 _o0, _o1, _o2, _o3, _o4, _o5, _o6, _o7; \
        GCV_SILU_X8(_y0, _y1, _y2, _y3, _y4, _y5, _y6, _y7, \
                    _o0, _o1, _o2, _o3, _o4, _o5, _o6, _o7); \
        v_bf16_st_tnsr((int5){(OUT_CH_), r + 0, 0, 0, 0}, (OUT_TNSR_), _o0); \
        v_bf16_st_tnsr((int5){(OUT_CH_), r + 1, 0, 0, 0}, (OUT_TNSR_), _o1); \
        v_bf16_st_tnsr((int5){(OUT_CH_), r + 2, 0, 0, 0}, (OUT_TNSR_), _o2); \
        v_bf16_st_tnsr((int5){(OUT_CH_), r + 3, 0, 0, 0}, (OUT_TNSR_), _o3); \
        v_bf16_st_tnsr((int5){(OUT_CH_), r + 4, 0, 0, 0}, (OUT_TNSR_), _o4); \
        v_bf16_st_tnsr((int5){(OUT_CH_), r + 5, 0, 0, 0}, (OUT_TNSR_), _o5); \
        v_bf16_st_tnsr((int5){(OUT_CH_), r + 6, 0, 0, 0}, (OUT_TNSR_), _o6); \
        v_bf16_st_tnsr((int5){(OUT_CH_), r + 7, 0, 0, 0}, (OUT_TNSR_), _o7); \
    } \
} while (0)

void main(tensor t_in, tensor t_state, tensor t_w, tensor t_bias,
          tensor t_out_q, tensor t_out_k, tensor t_out_v,
          int tok_off, int seq_len, int st_len, int num_slots,
          int has_init, int load_slot, int store_slot, int flags) {
    if (seq_len <= 0) return;
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n_tb = (seq_len + 255) >> 8;
    const int total = 64 * n_tb;
    const int lim = (end[0] < total) ? end[0] : total;
    if (begin[0] >= lim) return;

    const bfloat128 zbf = {0};
    const int st_base = st_len - 3;
    const int valid_load = (has_init != 0) && (load_slot > 0) && (load_slot < num_slots);
    const int valid_store = (store_slot >= 0) && (store_slot < num_slots) && ((flags & 2) == 0);
    const int has_bias = flags & 1;

    int prev_cg = -1;
    int cg = begin[0] / n_tb;
    int tb = begin[0] - cg * n_tb;

    #pragma loop_unroll(1)
    for (int wid = begin[0]; wid < lim; ++wid) {
        const int ch = cg << 7;
        if (cg != prev_cg) {
            for (int tap = 0; tap < 4; ++tap) {
                gcv_w_vlm[tap] = v_convert_f32_to_bf16_all_b(
                    (float128){v_f32_ld_tnsr_b((int5){ch,      tap, 0, 0, 0}, t_w),
                               v_f32_ld_tnsr_b((int5){ch + 64, tap, 0, 0, 0}, t_w)},
                    SW_RHNE | SW_LINEAR, zbf, 1, 0);
            }
            if (has_bias != 0) {
                const int64 v_lane = (int64)read_lane_id_4b_b();
                float128 b = gcv_deinterleave_evod(
                    v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, t_bias),
                    v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, t_bias),
                    v_lane, v_lane & 15, v_lane & 7);
                gcv_b_vlm[0] = b.v1; gcv_b_vlm[1] = b.v2;
            } else {
                gcv_b_vlm[0] = (float64)0.0f; gcv_b_vlm[1] = (float64)0.0f;
            }
            prev_cg = cg;
        }

        const int r_start = tb << 8;
        int r_end = r_start + 256;
        if (r_end > seq_len) r_end = seq_len;

        bfloat128 rb0 = zbf, rb1 = zbf, rb2 = zbf;
        if (r_start >= 3) {
            rb0 = v_bf16_ld_tnsr_b((int5){ch, tok_off + r_start - 3, 0, 0, 0}, t_in);
            rb1 = v_bf16_ld_tnsr_b((int5){ch, tok_off + r_start - 2, 0, 0, 0}, t_in);
            rb2 = v_bf16_ld_tnsr_b((int5){ch, tok_off + r_start - 1, 0, 0, 0}, t_in);
        } else if (valid_load != 0) {
            rb0 = v_bf16_ld_tnsr_b((int5){ch, st_base + 0, load_slot, 0, 0}, t_state);
            rb1 = v_bf16_ld_tnsr_b((int5){ch, st_base + 1, load_slot, 0, 0}, t_state);
            rb2 = v_bf16_ld_tnsr_b((int5){ch, st_base + 2, load_slot, 0, 0}, t_state);
        }

        int r = r_start;
        if (cg < 16) {
            GCV_LOOP8(t_out_q, ch);
        } else if (cg < 32) {
            GCV_LOOP8(t_out_k, ch - 2048);
        } else {
            GCV_LOOP8(t_out_v, ch - 4096);
        }

        const int is_q = (cg < 16);
        const int is_k = (cg >= 16 && cg < 32);
        const int out_ch = is_q ? ch : (is_k ? (ch - 2048) : (ch - 4096));
        #pragma loop_unroll(1)
        for (; r < r_end; ++r) {
            bfloat128 x = v_bf16_ld_tnsr_b((int5){ch, tok_off + r, 0, 0, 0}, t_in);
            float128 a = v_bf16_mac_acc32_b(rb0, gcv_w_vlm[0], (float128){gcv_b_vlm[0], gcv_b_vlm[1]}, 0, 1, 0);
            a = v_bf16_mac_acc32_b(rb1, gcv_w_vlm[1], a, 0, 1, 0);
            a = v_bf16_mac_acc32_b(rb2, gcv_w_vlm[2], a, 0, 1, 0);
            a = v_bf16_mac_acc32_b(x,   gcv_w_vlm[3], a, 0, 1, 0);
            bfloat128 y = v_convert_f32_to_bf16_all_b(a, SW_RHNE, zbf, 1, 0);
            bfloat128 o, _d1, _d2, _d3;
            D_SILU_BF128_X4(y, zbf, zbf, zbf, o, _d1, _d2, _d3);
            (void)_d1; (void)_d2; (void)_d3;
            if (is_q) v_bf16_st_tnsr((int5){out_ch, r, 0, 0, 0}, t_out_q, o);
            else if (is_k) v_bf16_st_tnsr((int5){out_ch, r, 0, 0, 0}, t_out_k, o);
            else v_bf16_st_tnsr((int5){out_ch, r, 0, 0, 0}, t_out_v, o);
            rb0 = rb1; rb1 = rb2; rb2 = x;
        }

        if ((tb == n_tb - 1) && (valid_store != 0)) {
            for (int p = 0; p < st_base; ++p) {
                v_bf16_st_tnsr((int5){ch, p, store_slot, 0, 0}, t_state, zbf);
            }
            v_bf16_st_tnsr((int5){ch, st_base + 0, store_slot, 0, 0}, t_state, rb0);
            v_bf16_st_tnsr((int5){ch, st_base + 1, store_slot, 0, 0}, t_state, rb1);
            v_bf16_st_tnsr((int5){ch, st_base + 2, store_slot, 0, 0}, t_state, rb2);
        }

        ++tb;
        if (tb == n_tb) {
            tb = 0;
            ++cg;
        }
    }
    #undef GCV_LOOP8
}
