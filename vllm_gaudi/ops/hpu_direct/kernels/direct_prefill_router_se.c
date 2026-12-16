// SPDX-License-Identifier: Apache-2.0
// 24-TPC Ultra-Fast Split-Phase Router Top-8 + 8-Way SiLU + Native-FP8 SharedExpert Quant!
//   Phase 1 (3-token interleaved, ~29 VRF regs <= 40 -> ZERO spills, fast compile):
//     - Packs BF16 router logits into monotonic uint32 keys ((ord_u16 << 16) | (255 - eid)):
//       every argmax butterfly stage collapses from 16 VPU ops -> 2 ops (shuffle + v_u32_max_b),
//       and winner masking collapses from 40 ops -> 7 ops!
//   Phase 2 (2-token interleaved, 8-way zero-NOP SiLU, ~32 VRF regs <= 40 -> ZERO spills):
//     - Computes SharedExpert SwiGLU + fused 1-cycle native FP8 quant (SW_RHNE, ZERO SW_LINEAR
//       -> matches native_f8 moe_w_se_dn_fp8 & eliminates quant_rows completely!).
//   Disjoint column slices ([0..255] vs [256..1281]) -> ZERO duplicate HBM reads!
// Grid: [T, 1, 1, 1, 1], num_cores = 24, split_dim = 0.
#include "direct_common.h"

__local__ uchar256 prs_ms_vlm[4];

// 8-way interleaved 128-lane BF16 Schraudolph SiLU (~32 VRF regs <= 40 -> ZERO spills, ZERO NOPs!)
#define PRS_SILU_X8(x0, x1, x2, x3, x4, x5, x6, x7, o0, o1, o2, o3, o4, o5, o6, o7) do { \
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

static inline uint64 prs_pack_key(float64 r, uint64 inv_eid) {
    // Normalize -0.0 -> +0.0 so ties with 0.0 break strictly by lowest expert ID (matches torch.topk).
    // Uses 1-op v_u32_sel_less_i32_b (also avoids tpc-clang DAGCombiner hang on v64i32 >> 31).
    const int64 ri = as_int64(v_f32_add_b(r, 0.0f, 0, r, 1, 0));
    const uint64 mk = v_u32_sel_less_i32_b(ri, 0, 0xFFFF0000u, 0x80000000u, 0, (uint64)0u, 1, 0);
    return (as_uint64(ri) ^ mk) | inv_eid;
}

static inline float64 prs_unpack_val(uint64 k) {
    const uint64 hi = k & (uint64)0xFFFF0000u;
    const uint64 inv_m = v_u32_sel_less_i32_b(as_int64(hi), 0, 0x80000000u, 0xFFFF0000u, 0, (uint64)0u, 1, 0);
    return as_float64(hi ^ inv_m);
}

#define PRS_U32_MAX64_X3(a, b, c, ms8, ms4, ms2, ms1) do { \
    a = v_u32_max_b(a, as_uint64(v_i32_mov_dual_group_all_b(as_int64(a), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0)), 0, a, 1, 0); \
    b = v_u32_max_b(b, as_uint64(v_i32_mov_dual_group_all_b(as_int64(b), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0)), 0, b, 1, 0); \
    c = v_u32_max_b(c, as_uint64(v_i32_mov_dual_group_all_b(as_int64(c), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0)), 0, c, 1, 0); \
    a = v_u32_max_b(a, as_uint64(v_i32_mov_dual_group_all_b(as_int64(a), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0)), 0, a, 1, 0); \
    b = v_u32_max_b(b, as_uint64(v_i32_mov_dual_group_all_b(as_int64(b), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0)), 0, b, 1, 0); \
    c = v_u32_max_b(c, as_uint64(v_i32_mov_dual_group_all_b(as_int64(c), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0)), 0, c, 1, 0); \
    a = v_u32_max_b(a, as_uint64(v_i32_shuffle_b(as_int64(a), ms8, 0, 0)), 0, a, 1, 0); \
    b = v_u32_max_b(b, as_uint64(v_i32_shuffle_b(as_int64(b), ms8, 0, 0)), 0, b, 1, 0); \
    c = v_u32_max_b(c, as_uint64(v_i32_shuffle_b(as_int64(c), ms8, 0, 0)), 0, c, 1, 0); \
    a = v_u32_max_b(a, as_uint64(v_i32_shuffle_b(as_int64(a), ms4, 0, 0)), 0, a, 1, 0); \
    b = v_u32_max_b(b, as_uint64(v_i32_shuffle_b(as_int64(b), ms4, 0, 0)), 0, b, 1, 0); \
    c = v_u32_max_b(c, as_uint64(v_i32_shuffle_b(as_int64(c), ms4, 0, 0)), 0, c, 1, 0); \
    a = v_u32_max_b(a, as_uint64(v_i32_shuffle_b(as_int64(a), ms2, 0, 0)), 0, a, 1, 0); \
    b = v_u32_max_b(b, as_uint64(v_i32_shuffle_b(as_int64(b), ms2, 0, 0)), 0, b, 1, 0); \
    c = v_u32_max_b(c, as_uint64(v_i32_shuffle_b(as_int64(c), ms2, 0, 0)), 0, c, 1, 0); \
    a = v_u32_max_b(a, as_uint64(v_i32_shuffle_b(as_int64(a), ms1, 0, 0)), 0, a, 1, 0); \
    b = v_u32_max_b(b, as_uint64(v_i32_shuffle_b(as_int64(b), ms1, 0, 0)), 0, b, 1, 0); \
    c = v_u32_max_b(c, as_uint64(v_i32_shuffle_b(as_int64(c), ms1, 0, 0)), 0, c, 1, 0); \
} while (0)

#define PRS_MASK_REDUCE4(k0, k1, k2, k3, bv, cur) do { \
    k0 = v_u32_sel_eq_u32_b(k0, bv, 0u, k0, 0, z_u32, 1, 0); \
    k1 = v_u32_sel_eq_u32_b(k1, bv, 0u, k1, 0, z_u32, 1, 0); \
    k2 = v_u32_sel_eq_u32_b(k2, bv, 0u, k2, 0, z_u32, 1, 0); \
    k3 = v_u32_sel_eq_u32_b(k3, bv, 0u, k3, 0, z_u32, 1, 0); \
    cur = v_u32_max_b(v_u32_max_b(k0, k1, 0, z_u32, 1, 0), \
                      v_u32_max_b(k2, k3, 0, z_u32, 1, 0), 0, z_u32, 1, 0); \
} while (0)

void main(tensor rt_se_bf16, tensor topk_ids, tensor topk_wt_bf16,
          tensor se_act_fp8, tensor se_act_sc, tensor se_gate_bf16,
          int T, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < T) ? end[0] : T;
    if (begin[0] >= lim) return;

    const bfloat128 zbf = {0};
    const minifloat256 zf8 = {0};
    const uint64 z_u32 = (uint64)0u;
    const float inv_fp8_max = 1.0f / (fp8_max * 0.99f);
    const int64 lane_i = (int64)read_lane_id_4b_b();
    const uint64 lid = as_uint64(lane_i);
    const uint64 l8 = lid & 7u;
    const uint64 grp = (lid & 8u) << 2;
    prs_ms_vlm[0] = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
    prs_ms_vlm[1] = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
    prs_ms_vlm[2] = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
    prs_ms_vlm[3] = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);
    const bool64 m8 = v_i32_cmp_less_b(lane_i, 8, 0, (bool64){0}, 1, 0);

    // =========================================================================
    // Phase 1: Router Top-8 + Softmax (cols 0..255), 3-token interleaved (~29 VRF regs)
    // =========================================================================
    {
        const uchar256 ms8 = prs_ms_vlm[0], ms4 = prs_ms_vlm[1];
        const uchar256 ms2 = prs_ms_vlm[2], ms1 = prs_ms_vlm[3];
        const uint64 ie0 = (uint64)255u - lid;
        const uint64 ie1 = (uint64)191u - lid;
        const uint64 ie2 = (uint64)127u - lid;
        const uint64 ie3 = (uint64)63u  - lid;

        int m = begin[0];
        #pragma clang loop unroll(disable)
        for (; m + 2 < lim; m += 3) {
            const int m0 = m, m1 = m + 1, m2 = m + 2;
            uint64 kA0 = prs_pack_key(d_ld_bf16_linear_f32((int5){0,   m0, 0, 0, 0}, rt_se_bf16), ie0);
            uint64 kA1 = prs_pack_key(d_ld_bf16_linear_f32((int5){64,  m0, 0, 0, 0}, rt_se_bf16), ie1);
            uint64 kA2 = prs_pack_key(d_ld_bf16_linear_f32((int5){128, m0, 0, 0, 0}, rt_se_bf16), ie2);
            uint64 kA3 = prs_pack_key(d_ld_bf16_linear_f32((int5){192, m0, 0, 0, 0}, rt_se_bf16), ie3);
            uint64 kB0 = prs_pack_key(d_ld_bf16_linear_f32((int5){0,   m1, 0, 0, 0}, rt_se_bf16), ie0);
            uint64 kB1 = prs_pack_key(d_ld_bf16_linear_f32((int5){64,  m1, 0, 0, 0}, rt_se_bf16), ie1);
            uint64 kB2 = prs_pack_key(d_ld_bf16_linear_f32((int5){128, m1, 0, 0, 0}, rt_se_bf16), ie2);
            uint64 kB3 = prs_pack_key(d_ld_bf16_linear_f32((int5){192, m1, 0, 0, 0}, rt_se_bf16), ie3);
            uint64 kC0 = prs_pack_key(d_ld_bf16_linear_f32((int5){0,   m2, 0, 0, 0}, rt_se_bf16), ie0);
            uint64 kC1 = prs_pack_key(d_ld_bf16_linear_f32((int5){64,  m2, 0, 0, 0}, rt_se_bf16), ie1);
            uint64 kC2 = prs_pack_key(d_ld_bf16_linear_f32((int5){128, m2, 0, 0, 0}, rt_se_bf16), ie2);
            uint64 kC3 = prs_pack_key(d_ld_bf16_linear_f32((int5){192, m2, 0, 0, 0}, rt_se_bf16), ie3);

            uint64 curA = v_u32_max_b(v_u32_max_b(kA0, kA1, 0, z_u32, 1, 0), v_u32_max_b(kA2, kA3, 0, z_u32, 1, 0), 0, z_u32, 1, 0);
            uint64 curB = v_u32_max_b(v_u32_max_b(kB0, kB1, 0, z_u32, 1, 0), v_u32_max_b(kB2, kB3, 0, z_u32, 1, 0), 0, z_u32, 1, 0);
            uint64 curC = v_u32_max_b(v_u32_max_b(kC0, kC1, 0, z_u32, 1, 0), v_u32_max_b(kC2, kC3, 0, z_u32, 1, 0), 0, z_u32, 1, 0);
            uint64 wkA = z_u32, wkB = z_u32, wkC = z_u32;

            #pragma clang loop unroll(disable)
            for (int t = 0; t < 8; ++t) {
                uint64 bvA = curA, bvB = curB, bvC = curC;
                PRS_U32_MAX64_X3(bvA, bvB, bvC, ms8, ms4, ms2, ms1);
                bool64 mt = v_i32_cmp_eq_b(lane_i, t, 0, (bool64){0}, 1, 0);
                wkA = as_uint64(v_i32_mov_vb(as_int64(bvA), 0, as_int64(wkA), mt, 0));
                wkB = as_uint64(v_i32_mov_vb(as_int64(bvB), 0, as_int64(wkB), mt, 0));
                wkC = as_uint64(v_i32_mov_vb(as_int64(bvC), 0, as_int64(wkC), mt, 0));
                PRS_MASK_REDUCE4(kA0, kA1, kA2, kA3, bvA, curA);
                PRS_MASK_REDUCE4(kB0, kB1, kB2, kB3, bvB, curB);
                PRS_MASK_REDUCE4(kC0, kC1, kC2, kC3, bvC, curC);
            }

            v_i32_st_tnsr_partial((int5){0, m0, 0, 0, 0}, topk_ids, (int64)255 - as_int64(wkA & (uint64)0xFFu), 7, 0);
            v_i32_st_tnsr_partial((int5){0, m1, 0, 0, 0}, topk_ids, (int64)255 - as_int64(wkB & (uint64)0xFFu), 7, 0);
            v_i32_st_tnsr_partial((int5){0, m2, 0, 0, 0}, topk_ids, (int64)255 - as_int64(wkC & (uint64)0xFFu), 7, 0);

            float64 vA = prs_unpack_val(wkA), vB = prs_unpack_val(wkB), vC = prs_unpack_val(wkC);
            float64 eA = v_f32_mov_vb(d_exp_fast(vA - d_bcast_lane64(vA, 0)), 0, (float64)0.0f, m8, 0);
            float64 eB = v_f32_mov_vb(d_exp_fast(vB - d_bcast_lane64(vB, 0)), 0, (float64)0.0f, m8, 0);
            float64 eC = v_f32_mov_vb(d_exp_fast(vC - d_bcast_lane64(vC, 0)), 0, (float64)0.0f, m8, 0);
            float64 sA = eA, sB = eB, sC = eC;
            sA = sA + v_f32_shuffle_b(sA, ms4, 0, 0); sB = sB + v_f32_shuffle_b(sB, ms4, 0, 0); sC = sC + v_f32_shuffle_b(sC, ms4, 0, 0);
            sA = sA + v_f32_shuffle_b(sA, ms2, 0, 0); sB = sB + v_f32_shuffle_b(sB, ms2, 0, 0); sC = sC + v_f32_shuffle_b(sC, ms2, 0, 0);
            sA = sA + v_f32_shuffle_b(sA, ms1, 0, 0); sB = sB + v_f32_shuffle_b(sB, ms1, 0, 0); sC = sC + v_f32_shuffle_b(sC, ms1, 0, 0);
            float64 wA = eA * d_recip_fast(v_f32_max_b(sA, (float64)1e-12f, 0, sA, 1, 0));
            float64 wB = eB * d_recip_fast(v_f32_max_b(sB, (float64)1e-12f, 0, sB, 1, 0));
            float64 wC = eC * d_recip_fast(v_f32_max_b(sC, (float64)1e-12f, 0, sC, 1, 0));
            v_bf16_st_tnsr_partial((int5){0, m0, 0, 0, 0}, topk_wt_bf16,
                                   v_convert_f32_to_bf16_all_b((float128){wA, wA}, SW_RHNE | SW_LINEAR, zbf, 1, 0), 7, 0);
            v_bf16_st_tnsr_partial((int5){0, m1, 0, 0, 0}, topk_wt_bf16,
                                   v_convert_f32_to_bf16_all_b((float128){wB, wB}, SW_RHNE | SW_LINEAR, zbf, 1, 0), 7, 0);
            v_bf16_st_tnsr_partial((int5){0, m2, 0, 0, 0}, topk_wt_bf16,
                                   v_convert_f32_to_bf16_all_b((float128){wC, wC}, SW_RHNE | SW_LINEAR, zbf, 1, 0), 7, 0);
        }

        #pragma clang loop unroll(disable)
        for (; m < lim; ++m) {
            uint64 k0 = prs_pack_key(d_ld_bf16_linear_f32((int5){0,   m, 0, 0, 0}, rt_se_bf16), ie0);
            uint64 k1 = prs_pack_key(d_ld_bf16_linear_f32((int5){64,  m, 0, 0, 0}, rt_se_bf16), ie1);
            uint64 k2 = prs_pack_key(d_ld_bf16_linear_f32((int5){128, m, 0, 0, 0}, rt_se_bf16), ie2);
            uint64 k3 = prs_pack_key(d_ld_bf16_linear_f32((int5){192, m, 0, 0, 0}, rt_se_bf16), ie3);
            uint64 cur = v_u32_max_b(v_u32_max_b(k0, k1, 0, z_u32, 1, 0), v_u32_max_b(k2, k3, 0, z_u32, 1, 0), 0, z_u32, 1, 0);
            uint64 wk = z_u32;
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 8; ++t) {
                uint64 bv = cur;
                bv = v_u32_max_b(bv, as_uint64(v_i32_mov_dual_group_all_b(as_int64(bv), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0)), 0, bv, 1, 0);
                bv = v_u32_max_b(bv, as_uint64(v_i32_mov_dual_group_all_b(as_int64(bv), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0)), 0, bv, 1, 0);
                bv = v_u32_max_b(bv, as_uint64(v_i32_shuffle_b(as_int64(bv), ms8, 0, 0)), 0, bv, 1, 0);
                bv = v_u32_max_b(bv, as_uint64(v_i32_shuffle_b(as_int64(bv), ms4, 0, 0)), 0, bv, 1, 0);
                bv = v_u32_max_b(bv, as_uint64(v_i32_shuffle_b(as_int64(bv), ms2, 0, 0)), 0, bv, 1, 0);
                bv = v_u32_max_b(bv, as_uint64(v_i32_shuffle_b(as_int64(bv), ms1, 0, 0)), 0, bv, 1, 0);
                bool64 mt = v_i32_cmp_eq_b(lane_i, t, 0, (bool64){0}, 1, 0);
                wk = as_uint64(v_i32_mov_vb(as_int64(bv), 0, as_int64(wk), mt, 0));
                PRS_MASK_REDUCE4(k0, k1, k2, k3, bv, cur);
            }
            v_i32_st_tnsr_partial((int5){0, m, 0, 0, 0}, topk_ids, (int64)255 - as_int64(wk & (uint64)0xFFu), 7, 0);
            float64 wv = prs_unpack_val(wk);
            float64 we = v_f32_mov_vb(d_exp_fast(wv - d_bcast_lane64(wv, 0)), 0, (float64)0.0f, m8, 0);
            float64 sm = we;
            sm = sm + v_f32_shuffle_b(sm, ms4, 0, 0);
            sm = sm + v_f32_shuffle_b(sm, ms2, 0, 0);
            sm = sm + v_f32_shuffle_b(sm, ms1, 0, 0);
            float64 wt = we * d_recip_fast(v_f32_max_b(sm, (float64)1e-12f, 0, sm, 1, 0));
            v_bf16_st_tnsr_partial((int5){0, m, 0, 0, 0}, topk_wt_bf16,
                                   v_convert_f32_to_bf16_all_b((float128){wt, wt}, SW_RHNE | SW_LINEAR, zbf, 1, 0), 7, 0);
        }
    }

    // =========================================================================
    // Phase 2: SharedExpert SwiGLU + Native-FP8 Quant + Gate Copy (cols 256..1281)
    //          2-token interleaved 8-way zero-NOP SiLU (~32 VRF regs, pure HW loop!)
    // =========================================================================
    {
        int m = begin[0];
        const int lim2 = begin[0] + ((lim - begin[0]) & ~1);
        #pragma clang loop unroll(disable)
        for (; m < lim2; m += 2) {
            const int m0 = m, m1 = m + 1;
            bfloat128 gbA0 = v_bf16_ld_tnsr_b((int5){256, m0, 0, 0, 0}, rt_se_bf16);
            bfloat128 gbA1 = v_bf16_ld_tnsr_b((int5){384, m0, 0, 0, 0}, rt_se_bf16);
            bfloat128 gbA2 = v_bf16_ld_tnsr_b((int5){512, m0, 0, 0, 0}, rt_se_bf16);
            bfloat128 gbA3 = v_bf16_ld_tnsr_b((int5){640, m0, 0, 0, 0}, rt_se_bf16);
            bfloat128 gbB0 = v_bf16_ld_tnsr_b((int5){256, m1, 0, 0, 0}, rt_se_bf16);
            bfloat128 gbB1 = v_bf16_ld_tnsr_b((int5){384, m1, 0, 0, 0}, rt_se_bf16);
            bfloat128 gbB2 = v_bf16_ld_tnsr_b((int5){512, m1, 0, 0, 0}, rt_se_bf16);
            bfloat128 gbB3 = v_bf16_ld_tnsr_b((int5){640, m1, 0, 0, 0}, rt_se_bf16);
            bfloat128 sbA0, sbA1, sbA2, sbA3, sbB0, sbB1, sbB2, sbB3;
            PRS_SILU_X8(gbA0, gbA1, gbA2, gbA3, gbB0, gbB1, gbB2, gbB3,
                        sbA0, sbA1, sbA2, sbA3, sbB0, sbB1, sbB2, sbB3);
            bfloat128 yA0 = v_bf16_mul_b(sbA0, v_bf16_ld_tnsr_b((int5){768,  m0, 0, 0, 0}, rt_se_bf16), 0, zbf, 1, 0);
            bfloat128 yA1 = v_bf16_mul_b(sbA1, v_bf16_ld_tnsr_b((int5){896,  m0, 0, 0, 0}, rt_se_bf16), 0, zbf, 1, 0);
            bfloat128 yA2 = v_bf16_mul_b(sbA2, v_bf16_ld_tnsr_b((int5){1024, m0, 0, 0, 0}, rt_se_bf16), 0, zbf, 1, 0);
            bfloat128 yA3 = v_bf16_mul_b(sbA3, v_bf16_ld_tnsr_b((int5){1152, m0, 0, 0, 0}, rt_se_bf16), 0, zbf, 1, 0);
            bfloat128 yB0 = v_bf16_mul_b(sbB0, v_bf16_ld_tnsr_b((int5){768,  m1, 0, 0, 0}, rt_se_bf16), 0, zbf, 1, 0);
            bfloat128 yB1 = v_bf16_mul_b(sbB1, v_bf16_ld_tnsr_b((int5){896,  m1, 0, 0, 0}, rt_se_bf16), 0, zbf, 1, 0);
            bfloat128 yB2 = v_bf16_mul_b(sbB2, v_bf16_ld_tnsr_b((int5){1024, m1, 0, 0, 0}, rt_se_bf16), 0, zbf, 1, 0);
            bfloat128 yB3 = v_bf16_mul_b(sbB3, v_bf16_ld_tnsr_b((int5){1152, m1, 0, 0, 0}, rt_se_bf16), 0, zbf, 1, 0);
            bfloat128 sgA = v_bf16_ld_tnsr_b((int5){1280, m0, 0, 0, 0}, rt_se_bf16);
            bfloat128 sgB = v_bf16_ld_tnsr_b((int5){1280, m1, 0, 0, 0}, rt_se_bf16);
            v_bf16_st_tnsr_partial((int5){0, m0, 0, 0, 0}, se_gate_bf16, sgA, 0, 0);
            v_bf16_st_tnsr_partial((int5){0, m1, 0, 0, 0}, se_gate_bf16, sgB, 0, 0);
            bfloat128 mA = v_bf16_max_b(
                v_bf16_max_b(v_bf16_abs_b(yA0, 0, zbf, 1, 0), v_bf16_abs_b(yA1, 0, zbf, 1, 0), 0, zbf, 1, 0),
                v_bf16_max_b(v_bf16_abs_b(yA2, 0, zbf, 1, 0), v_bf16_abs_b(yA3, 0, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
            bfloat128 mB = v_bf16_max_b(
                v_bf16_max_b(v_bf16_abs_b(yB0, 0, zbf, 1, 0), v_bf16_abs_b(yB1, 0, zbf, 1, 0), 0, zbf, 1, 0),
                v_bf16_max_b(v_bf16_abs_b(yB2, 0, zbf, 1, 0), v_bf16_abs_b(yB3, 0, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
            float128 afA = v_convert_bf16_to_f32_all_b(mA, 0, (float128){0}, 1, 0);
            float128 afB = v_convert_bf16_to_f32_all_b(mB, 0, (float128){0}, 1, 0);
            float64 amA = v_f32_max_b(afA.v1, afA.v2, 0, afA.v1, 1, 0);
            float64 amB = v_f32_max_b(afB.v1, afB.v2, 0, afB.v1, 1, 0);
            amA = v_f32_max_b(amA, v_f32_mov_dual_group_all_b(amA, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, amA, 1, 0);
            amB = v_f32_max_b(amB, v_f32_mov_dual_group_all_b(amB, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, amB, 1, 0);
            amA = v_f32_max_b(amA, v_f32_mov_dual_group_all_b(amA, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, amA, 1, 0);
            amB = v_f32_max_b(amB, v_f32_mov_dual_group_all_b(amB, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, amB, 1, 0);
            amA = v_f32_max_b(amA, v_f32_shuffle_b(amA, prs_ms_vlm[0], 0, 0), 0, amA, 1, 0);
            amB = v_f32_max_b(amB, v_f32_shuffle_b(amB, prs_ms_vlm[0], 0, 0), 0, amB, 1, 0);
            amA = v_f32_max_b(amA, v_f32_shuffle_b(amA, prs_ms_vlm[1], 0, 0), 0, amA, 1, 0);
            amB = v_f32_max_b(amB, v_f32_shuffle_b(amB, prs_ms_vlm[1], 0, 0), 0, amB, 1, 0);
            amA = v_f32_max_b(amA, v_f32_shuffle_b(amA, prs_ms_vlm[2], 0, 0), 0, amA, 1, 0);
            amB = v_f32_max_b(amB, v_f32_shuffle_b(amB, prs_ms_vlm[2], 0, 0), 0, amB, 1, 0);
            amA = v_f32_max_b(amA, v_f32_shuffle_b(amA, prs_ms_vlm[3], 0, 0), 0, amA, 1, 0);
            amB = v_f32_max_b(amB, v_f32_shuffle_b(amB, prs_ms_vlm[3], 0, 0), 0, amB, 1, 0);
            float64 scA = (amA + (float64)1e-8f) * (float64)inv_fp8_max;
            float64 scB = (amB + (float64)1e-8f) * (float64)inv_fp8_max;
            v_f32_st_tnsr_partial((int5){m0, 0, 0, 0, 0}, se_act_sc, scA, 0, 0);
            v_f32_st_tnsr_partial((int5){m1, 0, 0, 0, 0}, se_act_sc, scB, 0, 0);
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
            v_f8_st_tnsr((int5){0,   m0, 0, 0, 0}, se_act_fp8, v_convert_bf16_to_f8_all_b((bfloat256){qA0, qA1}, SW_RHNE, zf8, 1, 0));
            v_f8_st_tnsr((int5){256, m0, 0, 0, 0}, se_act_fp8, v_convert_bf16_to_f8_all_b((bfloat256){qA2, qA3}, SW_RHNE, zf8, 1, 0));
            v_f8_st_tnsr((int5){0,   m1, 0, 0, 0}, se_act_fp8, v_convert_bf16_to_f8_all_b((bfloat256){qB0, qB1}, SW_RHNE, zf8, 1, 0));
            v_f8_st_tnsr((int5){256, m1, 0, 0, 0}, se_act_fp8, v_convert_bf16_to_f8_all_b((bfloat256){qB2, qB3}, SW_RHNE, zf8, 1, 0));
        }

        if (m < lim) {
            bfloat128 gb0 = v_bf16_ld_tnsr_b((int5){256, m, 0, 0, 0}, rt_se_bf16);
            bfloat128 gb1 = v_bf16_ld_tnsr_b((int5){384, m, 0, 0, 0}, rt_se_bf16);
            bfloat128 gb2 = v_bf16_ld_tnsr_b((int5){512, m, 0, 0, 0}, rt_se_bf16);
            bfloat128 gb3 = v_bf16_ld_tnsr_b((int5){640, m, 0, 0, 0}, rt_se_bf16);
            bfloat128 sb0, sb1, sb2, sb3;
            D_SILU_BF128_X4(gb0, gb1, gb2, gb3, sb0, sb1, sb2, sb3);
            bfloat128 y0 = v_bf16_mul_b(sb0, v_bf16_ld_tnsr_b((int5){768,  m, 0, 0, 0}, rt_se_bf16), 0, zbf, 1, 0);
            bfloat128 y1 = v_bf16_mul_b(sb1, v_bf16_ld_tnsr_b((int5){896,  m, 0, 0, 0}, rt_se_bf16), 0, zbf, 1, 0);
            bfloat128 y2 = v_bf16_mul_b(sb2, v_bf16_ld_tnsr_b((int5){1024, m, 0, 0, 0}, rt_se_bf16), 0, zbf, 1, 0);
            bfloat128 y3 = v_bf16_mul_b(sb3, v_bf16_ld_tnsr_b((int5){1152, m, 0, 0, 0}, rt_se_bf16), 0, zbf, 1, 0);
            bfloat128 am_b = v_bf16_max_b(
                v_bf16_max_b(v_bf16_abs_b(y0, 0, zbf, 1, 0), v_bf16_abs_b(y1, 0, zbf, 1, 0), 0, zbf, 1, 0),
                v_bf16_max_b(v_bf16_abs_b(y2, 0, zbf, 1, 0), v_bf16_abs_b(y3, 0, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
            float128 af = v_convert_bf16_to_f32_all_b(am_b, 0, (float128){0}, 1, 0);
            float64 amax = v_f32_max_b(af.v1, af.v2, 0, af.v1, 1, 0);
            amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, prs_ms_vlm[0], 0, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, prs_ms_vlm[1], 0, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, prs_ms_vlm[2], 0, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, prs_ms_vlm[3], 0, 0), 0, amax, 1, 0);
            float64 sc = (amax + (float64)1e-8f) * (float64)inv_fp8_max;
            v_f32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, se_act_sc, sc, 0, 0);
            float64 inv_s = d_recip_fast(sc);
            bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, zbf, 1, 0);
            bfloat128 q0 = v_bf16_mul_b(y0, inv_b, 0, zbf, 1, 0);
            bfloat128 q1 = v_bf16_mul_b(y1, inv_b, 0, zbf, 1, 0);
            bfloat128 q2 = v_bf16_mul_b(y2, inv_b, 0, zbf, 1, 0);
            bfloat128 q3 = v_bf16_mul_b(y3, inv_b, 0, zbf, 1, 0);
            v_f8_st_tnsr((int5){0,   m, 0, 0, 0}, se_act_fp8, v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE, zf8, 1, 0));
            v_f8_st_tnsr((int5){256, m, 0, 0, 0}, se_act_fp8, v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE, zf8, 1, 0));
            bfloat128 sg = v_bf16_ld_tnsr_b((int5){1280, m, 0, 0, 0}, rt_se_bf16);
            v_bf16_st_tnsr_partial((int5){0, m, 0, 0, 0}, se_gate_bf16, sg, 0, 0);
        }
    }
}
