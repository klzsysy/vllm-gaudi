// SPDX-License-Identifier: Apache-2.0
// 24-TPC QSA FlashAttention 4-Head Interleaved Per-Row FP8 Q Quantizer + GQA Permute!
// Processes 4 GQA heads simultaneously -> 4-way interleaved max reduction + 1 single vectorized d_recip_fast
// + 1 single 4-float masked store to s_Q_scale (eliminating 110+ cycles/row of serial NOP stalls!).
// Grid: [B_t * 128 * 4, 1, 1, 1, 1] (= B_t * 512 4-head groups), 24 cores, split_dim=0.
#include "direct_common.h"

#define Q_REDUCE_MAX4(v0, v1, v2, v3, m1, m2, m4, m8) do { \
    float64 _t0 = v_f32_mov_dual_group_all_b((v0), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    float64 _t1 = v_f32_mov_dual_group_all_b((v1), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    float64 _t2 = v_f32_mov_dual_group_all_b((v2), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    float64 _t3 = v_f32_mov_dual_group_all_b((v3), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    (v0) = v_f32_max_b((v0), _t0, 0, (v0), 1, 0); (v1) = v_f32_max_b((v1), _t1, 0, (v1), 1, 0); \
    (v2) = v_f32_max_b((v2), _t2, 0, (v2), 1, 0); (v3) = v_f32_max_b((v3), _t3, 0, (v3), 1, 0); \
    _t0 = v_f32_mov_dual_group_all_b((v0), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    _t1 = v_f32_mov_dual_group_all_b((v1), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    _t2 = v_f32_mov_dual_group_all_b((v2), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    _t3 = v_f32_mov_dual_group_all_b((v3), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    (v0) = v_f32_max_b((v0), _t0, 0, (v0), 1, 0); (v1) = v_f32_max_b((v1), _t1, 0, (v1), 1, 0); \
    (v2) = v_f32_max_b((v2), _t2, 0, (v2), 1, 0); (v3) = v_f32_max_b((v3), _t3, 0, (v3), 1, 0); \
    _t0 = v_f32_shuffle_b((v0), (m8), 0, 0); _t1 = v_f32_shuffle_b((v1), (m8), 0, 0); \
    _t2 = v_f32_shuffle_b((v2), (m8), 0, 0); _t3 = v_f32_shuffle_b((v3), (m8), 0, 0); \
    (v0) = v_f32_max_b((v0), _t0, 0, (v0), 1, 0); (v1) = v_f32_max_b((v1), _t1, 0, (v1), 1, 0); \
    (v2) = v_f32_max_b((v2), _t2, 0, (v2), 1, 0); (v3) = v_f32_max_b((v3), _t3, 0, (v3), 1, 0); \
    _t0 = v_f32_shuffle_b((v0), (m4), 0, 0); _t1 = v_f32_shuffle_b((v1), (m4), 0, 0); \
    _t2 = v_f32_shuffle_b((v2), (m4), 0, 0); _t3 = v_f32_shuffle_b((v3), (m4), 0, 0); \
    (v0) = v_f32_max_b((v0), _t0, 0, (v0), 1, 0); (v1) = v_f32_max_b((v1), _t1, 0, (v1), 1, 0); \
    (v2) = v_f32_max_b((v2), _t2, 0, (v2), 1, 0); (v3) = v_f32_max_b((v3), _t3, 0, (v3), 1, 0); \
    _t0 = v_f32_shuffle_b((v0), (m2), 0, 0); _t1 = v_f32_shuffle_b((v1), (m2), 0, 0); \
    _t2 = v_f32_shuffle_b((v2), (m2), 0, 0); _t3 = v_f32_shuffle_b((v3), (m2), 0, 0); \
    (v0) = v_f32_max_b((v0), _t0, 0, (v0), 1, 0); (v1) = v_f32_max_b((v1), _t1, 0, (v1), 1, 0); \
    (v2) = v_f32_max_b((v2), _t2, 0, (v2), 1, 0); (v3) = v_f32_max_b((v3), _t3, 0, (v3), 1, 0); \
    _t0 = v_f32_shuffle_b((v0), (m1), 0, 0); _t1 = v_f32_shuffle_b((v1), (m1), 0, 0); \
    _t2 = v_f32_shuffle_b((v2), (m1), 0, 0); _t3 = v_f32_shuffle_b((v3), (m1), 0, 0); \
    (v0) = v_f32_max_b((v0), _t0, 0, (v0), 1, 0); (v1) = v_f32_max_b((v1), _t1, 0, (v1), 1, 0); \
    (v2) = v_f32_max_b((v2), _t2, 0, (v2), 1, 0); (v3) = v_f32_max_b((v3), _t3, 0, (v3), 1, 0); \
} while (0)

void main(tensor q_hbm, tensor s_Q_fp8, tensor s_Q_scale, tensor s_m_run, tensor s_l_run,
          int tok_base, int B_t) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = B_t << 9;  // B_t * 128 * 4 (4 heads per work item)
    const int lim = (end[0] < total) ? end[0] : total;
    const bfloat fp8_max_b = (bfloat)224.0f;
    const bfloat neg_fp8_max_b = (bfloat)(-224.0f);
    const bfloat128 z_bf = {0};
    const minifloat256 z_f8 = {0};

    const uint64 lane_u = read_lane_id_4b_b();
    const int64 lane_i = (int64)lane_u;
    const uint64 l8 = lane_u & 7u;
    const uint64 grp = (lane_u & 8u) << 2;
    const uchar256 m1 = (uchar256)((((l8 ^ 1u) | grp | 0x80u)) * 0x01010101u);
    const uchar256 m2 = (uchar256)((((l8 ^ 2u) | grp | 0x80u)) * 0x01010101u);
    const uchar256 m4 = (uchar256)((((l8 ^ 4u) | grp | 0x80u)) * 0x01010101u);
    const uchar256 m8 = (uchar256)(((l8 | (grp ^ 0x20u) | 0x80u)) * 0x01010101u);

    for (int gidx = begin[0]; gidx < lim; ++gidx) {
        const int hgrp = gidx & 3;       // 0..3 -> heads 0..3, 4..7, 8..11, 12..15
        const int h0 = hgrp << 2;
        const int lt = gidx >> 2;
        const int ti = lt >> 7;
        const int tok = lt & 127;
        const int hkv = hgrp >> 1;
        const int r0 = (hgrp & 1) << 2;
        const int bh = (ti << 1) + hkv;
        const int row0 = (tok << 3) + r0;
        const int gt = tok_base + lt;

        bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0,   h0 + 0, gt, 0, 0}, q_hbm);
        bfloat128 a1 = v_bf16_ld_tnsr_b((int5){128, h0 + 0, gt, 0, 0}, q_hbm);
        bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0,   h0 + 1, gt, 0, 0}, q_hbm);
        bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, h0 + 1, gt, 0, 0}, q_hbm);
        bfloat128 c0 = v_bf16_ld_tnsr_b((int5){0,   h0 + 2, gt, 0, 0}, q_hbm);
        bfloat128 c1 = v_bf16_ld_tnsr_b((int5){128, h0 + 2, gt, 0, 0}, q_hbm);
        bfloat128 d0 = v_bf16_ld_tnsr_b((int5){0,   h0 + 3, gt, 0, 0}, q_hbm);
        bfloat128 d1 = v_bf16_ld_tnsr_b((int5){128, h0 + 3, gt, 0, 0}, q_hbm);

        // 128-lane BF16 abs + max across halves -> only 4 BF16->F32 converts instead of 8!
        bfloat128 am0 = v_bf16_max_b(v_bf16_abs_b(a0, 0, z_bf, 1, 0), v_bf16_abs_b(a1, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
        bfloat128 am1 = v_bf16_max_b(v_bf16_abs_b(b0, 0, z_bf, 1, 0), v_bf16_abs_b(b1, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
        bfloat128 am2 = v_bf16_max_b(v_bf16_abs_b(c0, 0, z_bf, 1, 0), v_bf16_abs_b(c1, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
        bfloat128 am3 = v_bf16_max_b(v_bf16_abs_b(d0, 0, z_bf, 1, 0), v_bf16_abs_b(d1, 0, z_bf, 1, 0), 0, z_bf, 1, 0);

        float128 f0 = v_convert_bf16_to_f32_all_b(am0, 0, (float128){0}, 1, 0);
        float128 f1 = v_convert_bf16_to_f32_all_b(am1, 0, (float128){0}, 1, 0);
        float128 f2 = v_convert_bf16_to_f32_all_b(am2, 0, (float128){0}, 1, 0);
        float128 f3 = v_convert_bf16_to_f32_all_b(am3, 0, (float128){0}, 1, 0);
        float64 r0v = v_f32_max_b(f0.v1, f0.v2, 0, f0.v1, 1, 0);
        float64 r1v = v_f32_max_b(f1.v1, f1.v2, 0, f1.v1, 1, 0);
        float64 r2v = v_f32_max_b(f2.v1, f2.v2, 0, f2.v1, 1, 0);
        float64 r3v = v_f32_max_b(f3.v1, f3.v2, 0, f3.v1, 1, 0);
        Q_REDUCE_MAX4(r0v, r1v, r2v, r3v, m1, m2, m4, m8);

        float64 amax_4 = r0v;
        amax_4 = v_f32_sel_eq_i32_b(lane_i, 1, r1v, amax_4, 0, amax_4, 1, 0);
        amax_4 = v_f32_sel_eq_i32_b(lane_i, 2, r2v, amax_4, 0, amax_4, 1, 0);
        amax_4 = v_f32_sel_eq_i32_b(lane_i, 3, r3v, amax_4, 0, amax_4, 1, 0);
        float64 sc_4 = (amax_4 + (float64)1e-8f) * (float64)(1.0f / 224.0f);
        float64 inv_4 = d_recip_fast(sc_4);
        v_f32_st_tnsr_partial((int5){row0, bh, 0, 0, 0}, s_Q_scale, sc_4, 3, 0);

        // 128-lane BF16 scale + clamp -> direct bf16->f8 (ZERO FP32 scale/clamp/convert!)
        float64 is0 = d_bcast_dg(d_bcast_in_dg16(inv_4, 0), 0);
        float64 is1 = d_bcast_dg(d_bcast_in_dg16(inv_4, 1), 0);
        float64 is2 = d_bcast_dg(d_bcast_in_dg16(inv_4, 2), 0);
        float64 is3 = d_bcast_dg(d_bcast_in_dg16(inv_4, 3), 0);
        bfloat128 bi0 = v_convert_f32_to_bf16_all_b((float128){is0, is0}, SW_RHNE, z_bf, 1, 0);
        bfloat128 bi1 = v_convert_f32_to_bf16_all_b((float128){is1, is1}, SW_RHNE, z_bf, 1, 0);
        bfloat128 bi2 = v_convert_f32_to_bf16_all_b((float128){is2, is2}, SW_RHNE, z_bf, 1, 0);
        bfloat128 bi3 = v_convert_f32_to_bf16_all_b((float128){is3, is3}, SW_RHNE, z_bf, 1, 0);

        a0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(a0, bi0, 0, z_bf, 1, 0), neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
        a1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(a1, bi0, 0, z_bf, 1, 0), neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
        b0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(b0, bi1, 0, z_bf, 1, 0), neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
        b1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(b1, bi1, 0, z_bf, 1, 0), neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
        c0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(c0, bi2, 0, z_bf, 1, 0), neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
        c1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(c1, bi2, 0, z_bf, 1, 0), neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
        d0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(d0, bi3, 0, z_bf, 1, 0), neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
        d1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(d1, bi3, 0, z_bf, 1, 0), neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);

        v_f8_st_tnsr((int5){0, row0 + 0, bh, 0, 0}, s_Q_fp8, v_convert_bf16_to_f8_all_b((bfloat256){a0, a1}, SW_RHNE | SW_LINEAR, z_f8, 1, 0));
        v_f8_st_tnsr((int5){0, row0 + 1, bh, 0, 0}, s_Q_fp8, v_convert_bf16_to_f8_all_b((bfloat256){b0, b1}, SW_RHNE | SW_LINEAR, z_f8, 1, 0));
        v_f8_st_tnsr((int5){0, row0 + 2, bh, 0, 0}, s_Q_fp8, v_convert_bf16_to_f8_all_b((bfloat256){c0, c1}, SW_RHNE | SW_LINEAR, z_f8, 1, 0));
        v_f8_st_tnsr((int5){0, row0 + 3, bh, 0, 0}, s_Q_fp8, v_convert_bf16_to_f8_all_b((bfloat256){d0, d1}, SW_RHNE | SW_LINEAR, z_f8, 1, 0));
    }
}
