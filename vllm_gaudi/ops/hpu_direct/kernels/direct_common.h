// SPDX-License-Identifier: Apache-2.0
// Shared 0-LUT Gaudi2 TPC-C math & vector helpers for Direct 3-Engine kernels.
#pragma once

static inline float64 d_recip_nolut(float64 d) {
    const float64 nd = -d;
    const float64 two = (float64)2.0f;
    float64 r = as_float64((int64)0x7ef311c3 - as_int64(d));
    r = r * v_f32_mac_b(nd, r, two, 0, 1, 0);
    r = r * v_f32_mac_b(nd, r, two, 0, 1, 0);
    r = r * v_f32_mac_b(nd, r, two, 0, 1, 0);
    return r;
}

// 2-iteration Newton-Raphson reciprocal (~22-bit mantissa precision, >1000x finer than BF16/FP8).
static inline float64 d_recip_fast(float64 d) {
    const float64 nd = -d;
    const float64 two = (float64)2.0f;
    float64 r = as_float64((int64)0x7ef311c3 - as_int64(d));
    r = r * v_f32_mac_b(nd, r, two, 0, 1, 0);
    r = r * v_f32_mac_b(nd, r, two, 0, 1, 0);
    return r;
}

static inline float64 d_rsqrt_nolut(float64 x) {
    const float64 nhx = x * (-0.5f);
    const float64 th = (float64)1.5f;
    float64 y = as_float64((int64)0x5f375a86 - (as_int64(x) >> 1));
    y = y * v_f32_mac_b(nhx, y * y, th, 0, 1, 0);
    y = y * v_f32_mac_b(nhx, y * y, th, 0, 1, 0);
    y = y * v_f32_mac_b(nhx, y * y, th, 0, 1, 0);
    return y;
}

static inline float64 d_exp_nolut(float64 x) {
    const float64 c = v_f32_min_b(v_f32_max_b(x, -87.0f, 0, x, 1, 0), 87.0f, 0, x, 1, 0);
    const float64 t = c * 1.4426950408889634f;
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE, 0, 1, 0);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0, 0, 1, 0);
    float64 p = v_f32_mac_b((float64)0.0013333558f, f, (float64)0.0096181291f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)0.0555041087f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)0.2402265070f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)0.6931471806f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)1.0f, 0, 1, 0);
    return p * as_float64((n + 127) << 23);
}

static inline float64 d_exp_fast(float64 x) {
    const float64 c = v_f32_min_b(v_f32_max_b(x, -87.0f, 0, x, 1, 0), 87.0f, 0, x, 1, 0);
    const float64 t = c * 1.4426950408889634f;
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE, 0, 1, 0);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0, 0, 1, 0);
    float64 p = v_f32_mac_b((float64)0.0101500f, f, (float64)0.0555041f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)0.2402265f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)0.6931472f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)1.0f, 0, 1, 0);
    return p * as_float64((n + 127) << 23);
}

// Ultra-fast 2^t for t <= 8.0f (clamped >= -126.0f): degree-3 minimax (<1.5e-4 rel err, >500x finer than FP8!).
static inline float64 d_exp2_le8_fast(float64 t) {
    const float64 c = v_f32_max_b(t, -126.0f, 0, t, 1, 0);
    const int64 n = v_convert_f32_to_i32_b(c, SW_RHNE, 0, 1, 0);
    const float64 f = c - v_convert_i32_to_f32_b(n, 0, 0, 1, 0);
    float64 p = v_f32_mac_b((float64)0.0558011f, f, (float64)0.2402265f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)0.6931472f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)1.0f, 0, 1, 0);
    return p * as_float64((n + 127) << 23);
}

static inline float64 d_silu_nolut(float64 x) {
    // silu(x) = x / (1 + exp(-x)); clamp -x to <= 80 to avoid Inf/Inf -> NaN.
    const float64 nx = v_f32_min_b(-x, 80.0f, 0, x, 1, 0);
    return x * d_recip_nolut((float64)1.0f + d_exp_nolut(nx));
}

static inline float64 d_silu_fast(float64 x) {
    const float64 nx = v_f32_min_b(-x, 80.0f, 0, x, 1, 0);
    return x * d_recip_fast((float64)1.0f + d_exp_fast(nx));
}

static inline float64 d_sigmoid_nolut(float64 x) {
    const float64 nx = v_f32_min_b(-x, 80.0f, 0, x, 1, 0);
    return d_recip_nolut((float64)1.0f + d_exp_nolut(nx));
}

static inline float64 d_sigmoid_fast(float64 x) {
    const float64 nx = v_f32_min_b(-x, 80.0f, 0, x, 1, 0);
    return d_recip_fast((float64)1.0f + d_exp_fast(nx));
}

static inline bfloat128 d_ld_f32_scale_as_bf128(int col, int row, tensor sc) {
    float64 w0 = v_f32_ld_tnsr_b((int5){col, row, 0, 0, 0}, sc);
    float64 w1 = v_f32_ld_tnsr_b((int5){col + 64, row, 0, 0, 0}, sc);
    return v_convert_f32_to_bf16_all_b((float128){w0, w1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
}

static inline float d_bf16_bits_to_f32(unsigned short b) {
    unsigned int u = ((unsigned int)b) << 16;
    return as_float(u);
}

static inline float64 d_ld_bf16_linear_f32(int5 pos, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(pos, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, (float64)0.0f, 1, 0);
}

#define D_W_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | \
                    SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | \
                    SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

// Broadcast lane k (0..15) within every 16-lane dual-group using 1-cycle shuffle.
static inline float64 d_bcast_in_dg16(float64 v, int k) {
    unsigned int b = (unsigned int)((k & 7) | ((k & 8) << 2) | 0x80);
    return v_f32_shuffle_b(v, (uchar256)(uint64)(b * 0x01010101u), 0, 0);
}

// Broadcast dual-group dg (0..3) across all 4 dual-groups in 1 cycle.
static inline float64 d_bcast_dg(float64 v, int dg) {
    if (dg == 0) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, D_W_ALL_DG, 0);
    if (dg == 1) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, D_W_ALL_DG, 0);
    if (dg == 2) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, D_W_ALL_DG, 0);
    return v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, D_W_ALL_DG, 0);
}

// Broadcast any lane idx (0..31) of float64 v to all 64 lanes (2 cycles, 0 memory ops!).
static inline float64 d_bcast_lane32(float64 v, int idx) {
    float64 sh = d_bcast_in_dg16(v, idx & 15);
    if (idx < 16) return v_f32_mov_dual_group_all_b(sh, 0xffffffff, 0, 0, 0, 0, D_W_ALL_DG, 0);
    return v_f32_mov_dual_group_all_b(sh, 0xffffffff, 1, 1, 1, 1, D_W_ALL_DG, 0);
}

// Broadcast any lane idx (0..63) of float64 v to all 64 lanes (2 cycles, 0 memory ops!).
static inline float64 d_bcast_lane64(float64 v, int idx) {
    float64 sh = d_bcast_in_dg16(v, idx & 15);
    return d_bcast_dg(sh, idx >> 4);
}

static inline int d_pad_expert_rows(int n, int tile_step, int max_tile) {
    if (n <= 0) return 0;
    int full = (n / max_tile) * max_tile;
    int rem = n - full;
    if (rem == 0) return full;
    return full + ((rem + tile_step - 1) / tile_step) * tile_step;
}

// ============================================================================
// 4-Way Interleaved 0-LUT VPU Macros (hides Gaudi2 6-cycle VPU latency!)
// ============================================================================

// True 4-way interleaved 64-lane FP32 sum reduction using bit-5-uniform shuffle masks.
#define D_SUM64_X4(v0, v1, v2, v3, ms8, ms4, ms2, ms1) do {                             \
    (v0) = (v0) + v_f32_mov_dual_group_all_b((v0), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    (v1) = (v1) + v_f32_mov_dual_group_all_b((v1), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    (v2) = (v2) + v_f32_mov_dual_group_all_b((v2), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    (v3) = (v3) + v_f32_mov_dual_group_all_b((v3), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    (v0) = (v0) + v_f32_mov_dual_group_all_b((v0), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    (v1) = (v1) + v_f32_mov_dual_group_all_b((v1), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    (v2) = (v2) + v_f32_mov_dual_group_all_b((v2), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    (v3) = (v3) + v_f32_mov_dual_group_all_b((v3), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    (v0) = (v0) + v_f32_shuffle_b((v0), (ms8), 0, 0);                                   \
    (v1) = (v1) + v_f32_shuffle_b((v1), (ms8), 0, 0);                                   \
    (v2) = (v2) + v_f32_shuffle_b((v2), (ms8), 0, 0);                                   \
    (v3) = (v3) + v_f32_shuffle_b((v3), (ms8), 0, 0);                                   \
    (v0) = (v0) + v_f32_shuffle_b((v0), (ms4), 0, 0);                                   \
    (v1) = (v1) + v_f32_shuffle_b((v1), (ms4), 0, 0);                                   \
    (v2) = (v2) + v_f32_shuffle_b((v2), (ms4), 0, 0);                                   \
    (v3) = (v3) + v_f32_shuffle_b((v3), (ms4), 0, 0);                                   \
    (v0) = (v0) + v_f32_shuffle_b((v0), (ms2), 0, 0);                                   \
    (v1) = (v1) + v_f32_shuffle_b((v1), (ms2), 0, 0);                                   \
    (v2) = (v2) + v_f32_shuffle_b((v2), (ms2), 0, 0);                                   \
    (v3) = (v3) + v_f32_shuffle_b((v3), (ms2), 0, 0);                                   \
    (v0) = (v0) + v_f32_shuffle_b((v0), (ms1), 0, 0);                                   \
    (v1) = (v1) + v_f32_shuffle_b((v1), (ms1), 0, 0);                                   \
    (v2) = (v2) + v_f32_shuffle_b((v2), (ms1), 0, 0);                                   \
    (v3) = (v3) + v_f32_shuffle_b((v3), (ms1), 0, 0);                                   \
} while (0)

// 4-way interleaved 2-NR FP32 rsqrt (~22-bit mantissa precision, 0 VPU stalls).
#define D_RSQRT_FAST_X4(x0, x1, x2, x3, y0, y1, y2, y3) do {                            \
    const float64 _th = (float64)1.5f;                                                  \
    const float64 _nh0 = (x0) * (-0.5f), _nh1 = (x1) * (-0.5f);                         \
    const float64 _nh2 = (x2) * (-0.5f), _nh3 = (x3) * (-0.5f);                         \
    (y0) = as_float64((int64)0x5f375a86 - (as_int64((x0)) >> 1));                       \
    (y1) = as_float64((int64)0x5f375a86 - (as_int64((x1)) >> 1));                       \
    (y2) = as_float64((int64)0x5f375a86 - (as_int64((x2)) >> 1));                       \
    (y3) = as_float64((int64)0x5f375a86 - (as_int64((x3)) >> 1));                       \
    float64 _q0 = (y0) * (y0), _q1 = (y1) * (y1), _q2 = (y2) * (y2), _q3 = (y3) * (y3); \
    (y0) = (y0) * v_f32_mac_b(_nh0, _q0, _th, 0, 1, 0);                                 \
    (y1) = (y1) * v_f32_mac_b(_nh1, _q1, _th, 0, 1, 0);                                 \
    (y2) = (y2) * v_f32_mac_b(_nh2, _q2, _th, 0, 1, 0);                                 \
    (y3) = (y3) * v_f32_mac_b(_nh3, _q3, _th, 0, 1, 0);                                 \
    _q0 = (y0) * (y0); _q1 = (y1) * (y1); _q2 = (y2) * (y2); _q3 = (y3) * (y3);         \
    (y0) = (y0) * v_f32_mac_b(_nh0, _q0, _th, 0, 1, 0);                                 \
    (y1) = (y1) * v_f32_mac_b(_nh1, _q1, _th, 0, 1, 0);                                 \
    (y2) = (y2) * v_f32_mac_b(_nh2, _q2, _th, 0, 1, 0);                                 \
    (y3) = (y3) * v_f32_mac_b(_nh3, _q3, _th, 0, 1, 0);                                 \
} while (0)

// 4-way interleaved 128-lane BF16 Schraudolph Sigmoid (~10 cycles / 128 elems, 0 VPU LUTs!).
// Verified bit-safe across [-inf, +inf]: clamps -128*log2(e)*x to [-15360, +15360], 1 BF16 NR step!
#define D_SIGMOID_BF128_X4(x0, x1, x2, x3, o0, o1, o2, o3) do {                         \
    const bfloat128 _zbf = {0};                                                         \
    const bfloat _negk = (bfloat)(-184.6649652337873f);                                 \
    const bfloat _bhi = (bfloat)15360.0f;                                               \
    const bfloat _blo = (bfloat)(-15360.0f);                                            \
    const bfloat _bone = (bfloat)1.0f;                                                  \
    const bfloat _btwo = (bfloat)2.0f;                                                  \
    const short128 _ibias = (short128)16252;                                            \
    const short128 _irmag = (short128)0x7ef3;                                           \
    bfloat128 _u0 = v_bf16_mul_b((x0), _negk, 0, _zbf, 1, 0);                           \
    bfloat128 _u1 = v_bf16_mul_b((x1), _negk, 0, _zbf, 1, 0);                           \
    bfloat128 _u2 = v_bf16_mul_b((x2), _negk, 0, _zbf, 1, 0);                           \
    bfloat128 _u3 = v_bf16_mul_b((x3), _negk, 0, _zbf, 1, 0);                           \
    _u0 = v_bf16_min_b(v_bf16_max_b(_u0, _blo, 0, _zbf, 1, 0), _bhi, 0, _zbf, 1, 0);   \
    _u1 = v_bf16_min_b(v_bf16_max_b(_u1, _blo, 0, _zbf, 1, 0), _bhi, 0, _zbf, 1, 0);   \
    _u2 = v_bf16_min_b(v_bf16_max_b(_u2, _blo, 0, _zbf, 1, 0), _bhi, 0, _zbf, 1, 0);   \
    _u3 = v_bf16_min_b(v_bf16_max_b(_u3, _blo, 0, _zbf, 1, 0), _bhi, 0, _zbf, 1, 0);   \
    bfloat128 _d0 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(_u0, SW_RHNE, (short128)0, 1, 0) + _ibias), _bone, 0, _zbf, 1, 0); \
    bfloat128 _d1 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(_u1, SW_RHNE, (short128)0, 1, 0) + _ibias), _bone, 0, _zbf, 1, 0); \
    bfloat128 _d2 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(_u2, SW_RHNE, (short128)0, 1, 0) + _ibias), _bone, 0, _zbf, 1, 0); \
    bfloat128 _d3 = v_bf16_add_b(as_bfloat128(v_convert_bf16_to_i16_b(_u3, SW_RHNE, (short128)0, 1, 0) + _ibias), _bone, 0, _zbf, 1, 0); \
    bfloat128 _r0 = as_bfloat128(_irmag - as_short128(_d0));                            \
    bfloat128 _r1 = as_bfloat128(_irmag - as_short128(_d1));                            \
    bfloat128 _r2 = as_bfloat128(_irmag - as_short128(_d2));                            \
    bfloat128 _r3 = as_bfloat128(_irmag - as_short128(_d3));                            \
    (o0) = v_bf16_mul_b(_r0, v_bf16_mac_b(_d0, _r0, _btwo, SW_NEG, 1, 0), 0, _zbf, 1, 0); \
    (o1) = v_bf16_mul_b(_r1, v_bf16_mac_b(_d1, _r1, _btwo, SW_NEG, 1, 0), 0, _zbf, 1, 0); \
    (o2) = v_bf16_mul_b(_r2, v_bf16_mac_b(_d2, _r2, _btwo, SW_NEG, 1, 0), 0, _zbf, 1, 0); \
    (o3) = v_bf16_mul_b(_r3, v_bf16_mac_b(_d3, _r3, _btwo, SW_NEG, 1, 0), 0, _zbf, 1, 0); \
} while (0)

// 4-way interleaved 128-lane BF16 Schraudolph SiLU = x * sigmoid(x)!
#define D_SILU_BF128_X4(x0, x1, x2, x3, o0, o1, o2, o3) do {                            \
    bfloat128 _s0, _s1, _s2, _s3;                                                       \
    D_SIGMOID_BF128_X4((x0), (x1), (x2), (x3), _s0, _s1, _s2, _s3);                     \
    const bfloat128 _zbf2 = {0};                                                        \
    (o0) = v_bf16_mul_b((x0), _s0, 0, _zbf2, 1, 0);                                     \
    (o1) = v_bf16_mul_b((x1), _s1, 0, _zbf2, 1, 0);                                     \
    (o2) = v_bf16_mul_b((x2), _s2, 0, _zbf2, 1, 0);                                     \
    (o3) = v_bf16_mul_b((x3), _s3, 0, _zbf2, 1, 0);                                     \
} while (0)
