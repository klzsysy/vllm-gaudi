// SPDX-License-Identifier: Apache-2.0
// 24-TPC 0-LUT Fused Outer-Product Transposed FP8 MoE (W13 Gate+Up + SiLU + FP8 Quant + W2 Down).
//
// Eliminates the inter-kernel 24-TPC SOB/monitor barrier between W13 and W2 (saving 24 SM2
// monitors & 1 SOB per layer = 960 monitors across 40L) AND keeps intermediate act_fp8
// (512 B for cnt=1, 1024 B for cnt=2, 1536 B for cnt=3) + act_scale (2/4/6 FP32) strictly in
// local VLM (zero SRAM writes/reads to s_moe_act_fp8 / s_moe_act_sc!).
//
// Lean M=1..3 kernel ONLY (cnt in {1, 2, 3}, <= 6 ARFs; never 8-ARF cnt=4!):
//   - Direct mode (is_direct != 0, e.g. M*K <= 24): bypasses plan256 completely, reading
//     topk_ids directly from u_exp [K, T] across 24 TPCs (zero planner barrier!).
//   - Planned mode (is_direct == 0): consumes single whole-expert queue plan_q (w13_q) from
//     direct_moe_plan256_fast (fused_mode=2 or 3), skipping w2_q completely.
//   - 100% bit-exact (max_abs_diff == 0.0) with separate vllm_moe_fp8_w13_trans + vllm_moe_fp8_w2_trans:
//       * W13: M1_Q4 (4 tiles, 16-wt pipe), M2_P4 (2 tiles, 16-wt pipe), M3_P4 (2 tiles, 6 ARFs,
//              8-wt pipe + 6 KiB SLM x_fp8 staging) + exact s4_quad + 0-LUT SiLU + per-256-half FP8 quant.
//       * W2:  M1_Q4 (4 tiles), M2_P4 (2 tiles), M3_P4 (2 tiles, 6 ARFs, zero VRF spills) reading
//              act_fp8/act_scale straight from local VLM via 1-op dual-group replicate +
//              single-op v_f8_shuffle_b + exact W2T_VLM_ACC + pre-weighted BF16 ys store.
//
// Tensors (11 <= 16; TPC dim order = reversed PyTorch dim order):
//   0. x_fp8:        [H, T] FP8 E4M3          (PyTorch [T, H], H % 256 == 0, H >= 256)
//   1. x_scale:      [1, T] FP32              (PyTorch [T, 1])
//   2. w13_fp8_t:    [2*I, H, E] FP8 E4M3     (PyTorch [E, H, 2*I], I % 256 == 0, I <= 1024)
//   3. w13_scale:    [2*I, E] FP32            (PyTorch [E, 2*I])
//   4. w2_fp8_t:     [H, I, E] FP8 E4M3       (PyTorch [E, I, H])
//   5. w2_scale:     [H, E] FP32              (PyTorch [E, H])
//   6. topk_weights: [K, T] FP32              (PyTorch [T, K])
//   7. u_exp:        [MAX_U + 1] INT32        (or topk_ids [K, T] when is_direct != 0)
//   8. u_tok:        [MAX_M, MAX_U] INT32     (from plan256_fast)
//   9. plan_q:       [MAX_Q1 + 1, 24] INT32   (single w13_q from plan256_fast fused_mode!=0)
//  10. ys:           [H, K, T] BF16           (PyTorch [T, K, H], pre-weighted by topk_weights)

#define FM_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                   SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

// 12 KiB VLM (0 LUTs): shared accumulator staging (W13 uses [0..47], W2 reuses [0..23]).
volatile __local__ float64 fm_buf[48];
// 6 KiB VLM (0 SRAM traffic!): local intermediate act_fp8 & act_scale for cnt<=3, n_halves<=4.
__local__ minifloat256 fm_act_vlm[12];
__local__ float64      fm_asc_vlm[12];
// 256 B VLM: precomputed s4_quad shuffle mask (frees 1 VRF inside every MAC loop!).
__local__ uchar256     fm_shuf_s4;
// 6 KiB SLM staging for cnt==2..3 x_fp8 (eliminates 2048B-stride L0D cache-set thrashing!).
__local__ unsigned int fm_x[1536];
__local__ int   fm_ti[3];
__local__ int   fm_ki[3];
__local__ float fm_xs[3];
__local__ float fm_tw[3];

static inline minifloat fm_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline void fm_prefetch_x(tensor x_fp8, int tok, int hidden_size) {
    int5 pc = {0, tok, 0, 0, 0};
    const int lines = hidden_size >> 8;
    #pragma loop_unroll(1)
    for (int pf = 0; pf < lines; ++pf) {
        prefetch((__global__ void*)gen_addr(pc, x_fp8));
        pc[0] += 256;
    }
}

static inline void fm_copy_x_slm(tensor x_fp8, int tok, int k_off, int k_len, int slm_base) {
    int5 pc = {k_off, tok, 0, 0, 0};
    const int lines = k_len >> 8;
    #pragma loop_unroll(1)
    for (int pf = 0; pf < lines; ++pf) {
        prefetch((__global__ void*)gen_addr(pc, x_fp8));
        pc[0] += 256;
    }
    __global__ unsigned int* src = (__global__ unsigned int*)gen_addr((int5){k_off, tok, 0, 0, 0}, x_fp8);
    const int n4 = k_len >> 2;
    #pragma loop_unroll(1)
    for (int j = 0; j < n4; j += 8) {
        const unsigned int r0 = s_u32_ld_g_inc(&src), r1 = s_u32_ld_g_inc(&src);
        const unsigned int r2 = s_u32_ld_g_inc(&src), r3 = s_u32_ld_g_inc(&src);
        const unsigned int r4 = s_u32_ld_g_inc(&src), r5 = s_u32_ld_g_inc(&src);
        const unsigned int r6 = s_u32_ld_g_inc(&src), r7 = s_u32_ld_g_inc(&src);
        fm_x[slm_base + j + 0] = r0; fm_x[slm_base + j + 1] = r1;
        fm_x[slm_base + j + 2] = r2; fm_x[slm_base + j + 3] = r3;
        fm_x[slm_base + j + 4] = r4; fm_x[slm_base + j + 5] = r5;
        fm_x[slm_base + j + 6] = r6; fm_x[slm_base + j + 7] = r7;
    }
}

static inline float64 fm_recip_nr3(float64 d) {
    const float64 nd = -d;
    const float64 two = (float64)2.0f;
    float64 r = as_float64((int64)0x7ef311c3 - as_int64(d));
    r = r * v_f32_mac_b(nd, r, two, 0, 1, 0);
    r = r * v_f32_mac_b(nd, r, two, 0, 1, 0);
    r = r * v_f32_mac_b(nd, r, two, 0, 1, 0);
    return r;
}

static inline float64 fm_silu_nolut(float64 g) {
    const float64 c = v_f32_max_b(-v_f32_abs_b(g, 0, g, 1, 0), -87.0f, 0, g, 1, 0);
    const float64 t = c * 1.4426950408889634f;
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE, 0, 1, 0);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0, 0, 1, 0);
    float64 p = v_f32_mac_b((float64)0.0013333558f, f, (float64)0.0096181291f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)0.0555041087f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)0.2402265070f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)0.6931471806f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)1.0f, 0, 1, 0);
    const float64 e = p * as_float64((n + 127) << 23);
    const float64 r = fm_recip_nr3(1.0f + e);
    const float64 sig = v_f32_sel_less_f32_b(g, 0.0f, e * r, r, 0, r, 1, 0);
    return g * sig;
}

static inline float64 fm_s4_quad(
    float64 a0, float64 a1, float64 a2, float64 a3,
    int k, uchar256 shuf_s4, bool64 m1, bool64 m2, bool64 m3) {
    float64 t0, t1, t2, t3;
    if (k == 0) {
        t0 = v_f32_mov_dual_group_all_b(a0, 0xffffffff, 0, 0, 0, 0, FM_ALL_DG, 0);
        t1 = v_f32_mov_dual_group_all_b(a1, 0xffffffff, 0, 0, 0, 0, FM_ALL_DG, 0);
        t2 = v_f32_mov_dual_group_all_b(a2, 0xffffffff, 0, 0, 0, 0, FM_ALL_DG, 0);
        t3 = v_f32_mov_dual_group_all_b(a3, 0xffffffff, 0, 0, 0, 0, FM_ALL_DG, 0);
    } else if (k == 1) {
        t0 = v_f32_mov_dual_group_all_b(a0, 0xffffffff, 1, 1, 1, 1, FM_ALL_DG, 0);
        t1 = v_f32_mov_dual_group_all_b(a1, 0xffffffff, 1, 1, 1, 1, FM_ALL_DG, 0);
        t2 = v_f32_mov_dual_group_all_b(a2, 0xffffffff, 1, 1, 1, 1, FM_ALL_DG, 0);
        t3 = v_f32_mov_dual_group_all_b(a3, 0xffffffff, 1, 1, 1, 1, FM_ALL_DG, 0);
    } else if (k == 2) {
        t0 = v_f32_mov_dual_group_all_b(a0, 0xffffffff, 2, 2, 2, 2, FM_ALL_DG, 0);
        t1 = v_f32_mov_dual_group_all_b(a1, 0xffffffff, 2, 2, 2, 2, FM_ALL_DG, 0);
        t2 = v_f32_mov_dual_group_all_b(a2, 0xffffffff, 2, 2, 2, 2, FM_ALL_DG, 0);
        t3 = v_f32_mov_dual_group_all_b(a3, 0xffffffff, 2, 2, 2, 2, FM_ALL_DG, 0);
    } else {
        t0 = v_f32_mov_dual_group_all_b(a0, 0xffffffff, 3, 3, 3, 3, FM_ALL_DG, 0);
        t1 = v_f32_mov_dual_group_all_b(a1, 0xffffffff, 3, 3, 3, 3, FM_ALL_DG, 0);
        t2 = v_f32_mov_dual_group_all_b(a2, 0xffffffff, 3, 3, 3, 3, FM_ALL_DG, 0);
        t3 = v_f32_mov_dual_group_all_b(a3, 0xffffffff, 3, 3, 3, 3, FM_ALL_DG, 0);
    }
    float64 y = v_f32_shuffle_b(t0, shuf_s4, 0, 0);
    y = v_f32_mov_vb(v_f32_shuffle_b(t1, shuf_s4, 0, 0), 0, y, m1, 0);
    y = v_f32_mov_vb(v_f32_shuffle_b(t2, shuf_s4, 0, 0), 0, y, m2, 0);
    y = v_f32_mov_vb(v_f32_shuffle_b(t3, shuf_s4, 0, 0), 0, y, m3, 0);
    return y;
}

static inline minifloat256 fm_rep_dg(minifloat256 a, int dg) {
    if (dg == 0) return v_f8_mov_dual_group_all_b(a, 0xffffffff, 0, 0, 0, 0, FM_ALL_DG, 0);
    if (dg == 1) return v_f8_mov_dual_group_all_b(a, 0xffffffff, 1, 1, 1, 1, FM_ALL_DG, 0);
    if (dg == 2) return v_f8_mov_dual_group_all_b(a, 0xffffffff, 2, 2, 2, 2, FM_ALL_DG, 0);
    return v_f8_mov_dual_group_all_b(a, 0xffffffff, 3, 3, 3, 3, FM_ALL_DG, 0);
}

// ---- W13 macros (100% bit-exact sequential k-accumulation for cnt in {1, 2, 3}) ----
#define FM_W13_SLOT(GU, HH, II) (((GU) * 24) + ((HH) * 12) + ((II) << 2))
#define FM_STORE_SLOT(BASE, A) do {                                                                 \
    fm_buf[(BASE) + 0] = (A).v1; fm_buf[(BASE) + 1] = (A).v2;                                       \
    fm_buf[(BASE) + 2] = (A).v3; fm_buf[(BASE) + 3] = (A).v4;                                       \
} while (0)

#define FM_W13_M1_Q4(W0, W1, W2, W3, XV, DO_W) do {                                                 \
    if (DO_W) { c0[1] += 1; c1[1] += 1; c2[1] += 1; c3[1] += 1; }                                   \
    const minifloat _x = fm_b2f8((XV));                                                             \
    b0 = v_f8_mac_acc32_b((W0), _x, b0, 0); if (DO_W) (W0) = v_f8_ld_tnsr_b(c0, w13_fp8_t, SW_L0CS); \
    b1 = v_f8_mac_acc32_b((W1), _x, b1, 0); if (DO_W) (W1) = v_f8_ld_tnsr_b(c1, w13_fp8_t, SW_L0CS); \
    b2 = v_f8_mac_acc32_b((W2), _x, b2, 0); if (DO_W) (W2) = v_f8_ld_tnsr_b(c2, w13_fp8_t, SW_L0CS); \
    b3 = v_f8_mac_acc32_b((W3), _x, b3, 0); if (DO_W) (W3) = v_f8_ld_tnsr_b(c3, w13_fp8_t, SW_L0CS); \
} while (0)

#define FM_W13_M1_P4(WA, WB, WC, WD, UA, UB, UC, UD, PV, DO_W) do {                                 \
    if (DO_W) {                                                                                     \
        wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                         \
        uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                         \
    }                                                                                               \
    const minifloat _x0 = fm_b2f8((PV));                                                            \
    b0 = v_f8_mac_acc32_b((WA), _x0, b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UA), _x0, c0, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w13_fp8_t, SW_L0CS); \
    const minifloat _x1 = fm_b2f8((PV) >> 8);                                                       \
    b1 = v_f8_mac_acc32_b((WB), _x1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_fp8_t, SW_L0CS); \
    c1 = v_f8_mac_acc32_b((UB), _x1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w13_fp8_t, SW_L0CS); \
    const minifloat _x2 = fm_b2f8((PV) >> 16);                                                      \
    b0 = v_f8_mac_acc32_b((WC), _x2, b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UC), _x2, c0, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w13_fp8_t, SW_L0CS); \
    const minifloat _x3 = fm_b2f8((PV) >> 24);                                                      \
    b1 = v_f8_mac_acc32_b((WD), _x3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_fp8_t, SW_L0CS); \
    c1 = v_f8_mac_acc32_b((UD), _x3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w13_fp8_t, SW_L0CS); \
} while (0)

#define FM_W13_M2_P4(WA, WB, WC, WD, UA, UB, UC, UD, PA, PB, DO_W) do {                             \
    if (DO_W) {                                                                                     \
        wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                         \
        uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                         \
    }                                                                                               \
    const minifloat _a0 = fm_b2f8((PA)), _b0 = fm_b2f8((PB));                                       \
    b0 = v_f8_mac_acc32_b((WA), _a0, b0, 0); b1 = v_f8_mac_acc32_b((WA), _b0, b1, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UA), _a0, c0, 0); c1 = v_f8_mac_acc32_b((UA), _b0, c1, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w13_fp8_t, SW_L0CS); \
    const minifloat _a1 = fm_b2f8((PA) >> 8), _b1 = fm_b2f8((PB) >> 8);                             \
    b0 = v_f8_mac_acc32_b((WB), _a1, b0, 0); b1 = v_f8_mac_acc32_b((WB), _b1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UB), _a1, c0, 0); c1 = v_f8_mac_acc32_b((UB), _b1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w13_fp8_t, SW_L0CS); \
    const minifloat _a2 = fm_b2f8((PA) >> 16), _b2 = fm_b2f8((PB) >> 16);                           \
    b0 = v_f8_mac_acc32_b((WC), _a2, b0, 0); b1 = v_f8_mac_acc32_b((WC), _b2, b1, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UC), _a2, c0, 0); c1 = v_f8_mac_acc32_b((UC), _b2, c1, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w13_fp8_t, SW_L0CS); \
    const minifloat _a3 = fm_b2f8((PA) >> 24), _b3 = fm_b2f8((PB) >> 24);                           \
    b0 = v_f8_mac_acc32_b((WD), _a3, b0, 0); b1 = v_f8_mac_acc32_b((WD), _b3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UD), _a3, c0, 0); c1 = v_f8_mac_acc32_b((UD), _b3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w13_fp8_t, SW_L0CS); \
} while (0)

#define FM_W13_M3_P4(WA, WB, WC, WD, UA, UB, UC, UD, PA, PB, PC, DO_W) do {                         \
    if (DO_W) {                                                                                     \
        wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                         \
        uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                         \
    }                                                                                               \
    const minifloat _a0 = fm_b2f8((PA)), _b0 = fm_b2f8((PB)), _c0 = fm_b2f8((PC));                  \
    b0 = v_f8_mac_acc32_b((WA), _a0, b0, 0); b1 = v_f8_mac_acc32_b((WA), _b0, b1, 0); b2 = v_f8_mac_acc32_b((WA), _c0, b2, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UA), _a0, c0, 0); c1 = v_f8_mac_acc32_b((UA), _b0, c1, 0); c2 = v_f8_mac_acc32_b((UA), _c0, c2, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w13_fp8_t, SW_L0CS); \
    const minifloat _a1 = fm_b2f8((PA) >> 8), _b1 = fm_b2f8((PB) >> 8), _c1 = fm_b2f8((PC) >> 8);   \
    b0 = v_f8_mac_acc32_b((WB), _a1, b0, 0); b1 = v_f8_mac_acc32_b((WB), _b1, b1, 0); b2 = v_f8_mac_acc32_b((WB), _c1, b2, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UB), _a1, c0, 0); c1 = v_f8_mac_acc32_b((UB), _b1, c1, 0); c2 = v_f8_mac_acc32_b((UB), _c1, c2, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w13_fp8_t, SW_L0CS); \
    const minifloat _a2 = fm_b2f8((PA) >> 16), _b2 = fm_b2f8((PB) >> 16), _c2 = fm_b2f8((PC) >> 16);\
    b0 = v_f8_mac_acc32_b((WC), _a2, b0, 0); b1 = v_f8_mac_acc32_b((WC), _b2, b1, 0); b2 = v_f8_mac_acc32_b((WC), _c2, b2, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UC), _a2, c0, 0); c1 = v_f8_mac_acc32_b((UC), _b2, c1, 0); c2 = v_f8_mac_acc32_b((UC), _c2, c2, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w13_fp8_t, SW_L0CS); \
    const minifloat _a3 = fm_b2f8((PA) >> 24), _b3 = fm_b2f8((PB) >> 24), _c3 = fm_b2f8((PC) >> 24);\
    b0 = v_f8_mac_acc32_b((WD), _a3, b0, 0); b1 = v_f8_mac_acc32_b((WD), _b3, b1, 0); b2 = v_f8_mac_acc32_b((WD), _c3, b2, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UD), _a3, c0, 0); c1 = v_f8_mac_acc32_b((UD), _b3, c1, 0); c2 = v_f8_mac_acc32_b((UD), _c3, c2, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w13_fp8_t, SW_L0CS); \
} while (0)

// ---- W2 macros (reading directly from local VLM fm_act_vlm / fm_asc_vlm!) ----
#define FM_W2_VLM_ACC(BASE, BLK, SV, FIRST) do {                                                    \
    if (FIRST) {                                                                                    \
        fm_buf[(BASE) + 0] = (BLK).v1 * (SV);                                                       \
        fm_buf[(BASE) + 1] = (BLK).v2 * (SV);                                                       \
        fm_buf[(BASE) + 2] = (BLK).v3 * (SV);                                                       \
        fm_buf[(BASE) + 3] = (BLK).v4 * (SV);                                                       \
    } else {                                                                                        \
        const float64 _t0 = fm_buf[(BASE) + 0], _t1 = fm_buf[(BASE) + 1];                           \
        const float64 _t2 = fm_buf[(BASE) + 2], _t3 = fm_buf[(BASE) + 3];                           \
        fm_buf[(BASE) + 0] = v_f32_mac_b((BLK).v1, (SV), _t0, 0, 1, 0);                             \
        fm_buf[(BASE) + 1] = v_f32_mac_b((BLK).v2, (SV), _t1, 0, 1, 0);                             \
        fm_buf[(BASE) + 2] = v_f32_mac_b((BLK).v3, (SV), _t2, 0, 1, 0);                             \
        fm_buf[(BASE) + 3] = v_f32_mac_b((BLK).v4, (SV), _t3, 0, 1, 0);                             \
    }                                                                                               \
} while (0)

#define FM_W2_M1_Q4_STEP(W0, W1, W2, W3, J, DO_W) do {                                              \
    if (DO_W) { c0_[1] += 1; c1_[1] += 1; c2_[1] += 1; c3_[1] += 1; }                               \
    _xv = v_f8_shuffle_b(d0, (uchar256)(unsigned char)(0x80 | (J)), 0, _xv, 1, 0);                  \
    b0 = v_f8_mac_acc32_b((W0), _xv, b0, 0); if (DO_W) (W0) = v_f8_ld_tnsr_b(c0_, w2_fp8_t, SW_L0CS); \
    b1 = v_f8_mac_acc32_b((W1), _xv, b1, 0); if (DO_W) (W1) = v_f8_ld_tnsr_b(c1_, w2_fp8_t, SW_L0CS); \
    b2 = v_f8_mac_acc32_b((W2), _xv, b2, 0); if (DO_W) (W2) = v_f8_ld_tnsr_b(c2_, w2_fp8_t, SW_L0CS); \
    b3 = v_f8_mac_acc32_b((W3), _xv, b3, 0); if (DO_W) (W3) = v_f8_ld_tnsr_b(c3_, w2_fp8_t, SW_L0CS); \
} while (0)

#define FM_W2_M1_P4_STEP(W, U, WC, UC, B_ACC, C_ACC, J, DO_W) do {                                  \
    _xv = v_f8_shuffle_b(d0, (uchar256)(unsigned char)(0x80 | (J)), 0, _xv, 1, 0);                  \
    (B_ACC) = v_f8_mac_acc32_b((W), _xv, (B_ACC), 0); if (DO_W) (W) = v_f8_ld_tnsr_b((WC), w2_fp8_t, SW_L0CS); \
    (C_ACC) = v_f8_mac_acc32_b((U), _xv, (C_ACC), 0); if (DO_W) (U) = v_f8_ld_tnsr_b((UC), w2_fp8_t, SW_L0CS); \
} while (0)

#define FM_W2_M2_P4_STEP(W, U, WC, UC, J, DO_W) do {                                                \
    uchar256 _m = (uchar256)(unsigned char)(0x80 | (J));                                            \
    _xa = v_f8_shuffle_b(d0, _m, 0, _xa, 1, 0);                                                     \
    _xb = v_f8_shuffle_b(d1, _m, 0, _xb, 1, 0);                                                     \
    b0 = v_f8_mac_acc32_b((W), _xa, b0, 0); b1 = v_f8_mac_acc32_b((W), _xb, b1, 0);                 \
    if (DO_W) (W) = v_f8_ld_tnsr_b((WC), w2_fp8_t, SW_L0CS);                                        \
    c0 = v_f8_mac_acc32_b((U), _xa, c0, 0); c1 = v_f8_mac_acc32_b((U), _xb, c1, 0);                 \
    if (DO_W) (U) = v_f8_ld_tnsr_b((UC), w2_fp8_t, SW_L0CS);                                        \
} while (0)

#define FM_W2_M3_P4_STEP(W, U, WC, UC, J, DO_W) do {                                                \
    uchar256 _m = (uchar256)(unsigned char)(0x80 | (J));                                            \
    _xa = v_f8_shuffle_b(d0, _m, 0, _xa, 1, 0);                                                     \
    _xb = v_f8_shuffle_b(d1, _m, 0, _xb, 1, 0);                                                     \
    _xc = v_f8_shuffle_b(d2, _m, 0, _xc, 1, 0);                                                     \
    b0 = v_f8_mac_acc32_b((W), _xa, b0, 0); b1 = v_f8_mac_acc32_b((W), _xb, b1, 0); b2 = v_f8_mac_acc32_b((W), _xc, b2, 0); \
    if (DO_W) (W) = v_f8_ld_tnsr_b((WC), w2_fp8_t, SW_L0CS);                                        \
    c0 = v_f8_mac_acc32_b((U), _xa, c0, 0); c1 = v_f8_mac_acc32_b((U), _xb, c1, 0); c2 = v_f8_mac_acc32_b((U), _xc, c2, 0); \
    if (DO_W) (U) = v_f8_ld_tnsr_b((UC), w2_fp8_t, SW_L0CS);                                        \
} while (0)

#define FM_W2_S1_M1_STEP(W, WC, J, DO_W) do {                                                       \
    _xv = v_f8_shuffle_b(d0, (uchar256)(unsigned char)(0x80 | (J)), 0, _xv, 1, 0);                  \
    b0 = v_f8_mac_acc32_b((W), _xv, b0, 0); if (DO_W) (W) = v_f8_ld_tnsr_b((WC), w2_fp8_t, SW_L0CS); \
} while (0)

#define FM_W2_S1_M2_STEP(W, WC, J, DO_W) do {                                                       \
    uchar256 _m = (uchar256)(unsigned char)(0x80 | (J));                                            \
    _xa = v_f8_shuffle_b(d0, _m, 0, _xa, 1, 0);                                                     \
    _xb = v_f8_shuffle_b(d1, _m, 0, _xb, 1, 0);                                                     \
    b0 = v_f8_mac_acc32_b((W), _xa, b0, 0); b1 = v_f8_mac_acc32_b((W), _xb, b1, 0);                 \
    if (DO_W) (W) = v_f8_ld_tnsr_b((WC), w2_fp8_t, SW_L0CS);                                        \
} while (0)

#define FM_W2_S1_M3_STEP(W, WC, J, DO_W) do {                                                       \
    uchar256 _m = (uchar256)(unsigned char)(0x80 | (J));                                            \
    _xa = v_f8_shuffle_b(d0, _m, 0, _xa, 1, 0);                                                     \
    _xb = v_f8_shuffle_b(d1, _m, 0, _xb, 1, 0);                                                     \
    _xc = v_f8_shuffle_b(d2, _m, 0, _xc, 1, 0);                                                     \
    b0 = v_f8_mac_acc32_b((W), _xa, b0, 0); b1 = v_f8_mac_acc32_b((W), _xb, b1, 0); b2 = v_f8_mac_acc32_b((W), _xc, b2, 0); \
    if (DO_W) (W) = v_f8_ld_tnsr_b((WC), w2_fp8_t, SW_L0CS);                                        \
} while (0)

void main(tensor x_fp8, tensor x_scale,
          tensor w13_fp8_t, tensor w13_scale,
          tensor w2_fp8_t, tensor w2_scale,
          tensor topk_weights,
          tensor u_exp, tensor u_tok, tensor plan_q,
          tensor ys,
          int tokens, int topk, int inter_dim, int hidden_size,
          int num_experts, float fp8_max, int is_direct) {
    const int5 begin = get_index_space_offset();
    const int5 end   = begin + get_index_space_size();
    const int max_q1 = get_dim_size(plan_q, 0) - 1;
    const int n_items  = tokens * topk;
    const int n_halves = inter_dim >> 8;
    const int n_chunks = hidden_size >> 8;
    const float inv_fp8_max = 1.0f / fp8_max;
    const float neg_fp8_max = -fp8_max;

    // Precompute s4_quad shuffle masks ONCE per core (stored in VLM so MAC loops get full VRF budget!).
    const uint64 lane_u = read_lane_id_4b_b();
    const uint64 src_dg = ((lane_u >> 4) << 2) | ((lane_u & 15u) >> 2);
    const uint64 sb = (src_dg & 7u) | ((src_dg & 8u) << 2) | 0x80u;
    fm_shuf_s4 = (uchar256)(sb * 0x01010101u);
    const int64 l_mod4 = (int64)(lane_u & 3u);
    const bool64 m1 = v_i32_cmp_eq_b(l_mod4, 1, 0, (bool64){0}, 1, 0);
    const bool64 m2 = v_i32_cmp_eq_b(l_mod4, 2, 0, (bool64){0}, 1, 0);
    const bool64 m3 = v_i32_cmp_eq_b(l_mod4, 3, 0, (bool64){0}, 1, 0);

    for (int tid = begin[0]; tid < end[0] && tid < 24; ++tid) {
        int qcnt = 0;
        if (is_direct) {
            if (tid < n_items) {
                qcnt = 1 + ((n_items - 1 - tid) / 24);
            }
        } else {
            qcnt = s_i32_ld_g((__global__ int*)gen_addr((int5){max_q1, tid, 0, 0, 0}, plan_q));
        }

        #pragma loop_unroll(1)
        for (int qi = 0; qi < qcnt; ++qi) {
            int cnt, eid;
            if (is_direct) {
                const int idx = tid + qi * 24;
                const int ti = (topk == 8) ? (idx >> 3) : (idx / topk);
                const int ki = idx - ti * topk;
                cnt = 1;
                fm_ti[0] = ti;
                fm_ki[0] = ki;
                fm_xs[0] = s_f32_ld_g((__global__ float*)gen_addr((int5){0, ti, 0, 0, 0}, x_scale));
                fm_tw[0] = s_f32_ld_g((__global__ float*)gen_addr((int5){ki, ti, 0, 0, 0}, topk_weights));
                eid = s_i32_ld_g((__global__ int*)gen_addr((int5){ki, ti, 0, 0, 0}, u_exp));
                if (eid < 0) eid = 0;
                if (eid >= num_experts) eid = num_experts - 1;
                fm_prefetch_x(x_fp8, ti, hidden_size);
            } else {
                const int code  = s_i32_ld_g((__global__ int*)gen_addr((int5){qi, tid, 0, 0, 0}, plan_q));
                const int u     = code & 0xFF;
                const int m_off = (code >> 8) & 0x7F;
                cnt = ((code >> 15) & 3) + 1;
                if (cnt > 3) cnt = 3;
                eid = s_i32_ld_g((__global__ int*)gen_addr((int5){u, 0, 0, 0, 0}, u_exp));
                if (eid < 0) eid = 0;
                if (eid >= num_experts) eid = num_experts - 1;
                #pragma loop_unroll(1)
                for (int ii = 0; ii < cnt; ++ii) {
                    const int tk = s_i32_ld_g((__global__ int*)gen_addr((int5){m_off + ii, u, 0, 0, 0}, u_tok));
                    const int ti = tk & 0xFFFF;
                    const int ki = tk >> 16;
                    fm_ti[ii] = ti;
                    fm_ki[ii] = ki;
                    fm_xs[ii] = s_f32_ld_g((__global__ float*)gen_addr((int5){0, ti, 0, 0, 0}, x_scale));
                    fm_tw[ii] = s_f32_ld_g((__global__ float*)gen_addr((int5){ki, ti, 0, 0, 0}, topk_weights));
                    if (cnt == 1) {
                        fm_prefetch_x(x_fp8, ti, hidden_size);
                    } else if (hidden_size <= 2048) {
                        fm_copy_x_slm(x_fp8, ti, 0, hidden_size, ii << 9);
                    }
                }
            }

            const int t0 = fm_ti[0];
            const int t1 = (cnt >= 2) ? fm_ti[1] : t0;
            const int t2 = (cnt >= 3) ? fm_ti[2] : t0;

            // ================================================================================
            // STAGE 1: W13 Gate+Up + 0-LUT SiLU + Per-256-Half FP8 Quant -> Local VLM!
            // ================================================================================
            #pragma loop_unroll(1)
            for (int h0 = 0; h0 < n_halves; h0 += 2) {
                int nh = n_halves - h0;
                if (nh > 2) nh = 2;
                const int n0 = h0 << 8;

                if (cnt == 1 && nh == 2) {
                    int5 c0 = {n0, 0, eid, 0, 0}, c1 = {n0 + 256, 0, eid, 0, 0};
                    int5 c2 = {inter_dim + n0, 0, eid, 0, 0}, c3 = {inter_dim + n0 + 256, 0, eid, 0, 0};
                    minifloat256 w0a = v_f8_ld_tnsr_b(c0, w13_fp8_t, SW_L0CS), w1a = v_f8_ld_tnsr_b(c1, w13_fp8_t, SW_L0CS);
                    minifloat256 w2a = v_f8_ld_tnsr_b(c2, w13_fp8_t, SW_L0CS), w3a = v_f8_ld_tnsr_b(c3, w13_fp8_t, SW_L0CS);
                    c0[1] = 1; c1[1] = 1; c2[1] = 1; c3[1] = 1;
                    minifloat256 w0b = v_f8_ld_tnsr_b(c0, w13_fp8_t, SW_L0CS), w1b = v_f8_ld_tnsr_b(c1, w13_fp8_t, SW_L0CS);
                    minifloat256 w2b = v_f8_ld_tnsr_b(c2, w13_fp8_t, SW_L0CS), w3b = v_f8_ld_tnsr_b(c3, w13_fp8_t, SW_L0CS);
                    c0[1] = 2; c1[1] = 2; c2[1] = 2; c3[1] = 2;
                    minifloat256 w0c = v_f8_ld_tnsr_b(c0, w13_fp8_t, SW_L0CS), w1c = v_f8_ld_tnsr_b(c1, w13_fp8_t, SW_L0CS);
                    minifloat256 w2c = v_f8_ld_tnsr_b(c2, w13_fp8_t, SW_L0CS), w3c = v_f8_ld_tnsr_b(c3, w13_fp8_t, SW_L0CS);
                    c0[1] = 3; c1[1] = 3; c2[1] = 3; c3[1] = 3;
                    minifloat256 w0d = v_f8_ld_tnsr_b(c0, w13_fp8_t, SW_L0CS), w1d = v_f8_ld_tnsr_b(c1, w13_fp8_t, SW_L0CS);
                    minifloat256 w2d = v_f8_ld_tnsr_b(c2, w13_fp8_t, SW_L0CS), w3d = v_f8_ld_tnsr_b(c3, w13_fp8_t, SW_L0CS);

                    __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){0, t0, 0, 0, 0}, x_fp8);
                    unsigned int p0 = s_u32_ld_g_inc(&xp0);
                    unsigned int p1 = s_u32_ld_g_inc(&xp0);
                    float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};

                    #pragma loop_unroll(1)
                    for (int ks = 0; ks < hidden_size - 8; ks += 8) {
                        FM_W13_M1_Q4(w0a, w1a, w2a, w3a, p0,       1);
                        FM_W13_M1_Q4(w0b, w1b, w2b, w3b, p0 >> 8,  1);
                        FM_W13_M1_Q4(w0c, w1c, w2c, w3c, p0 >> 16, 1);
                        FM_W13_M1_Q4(w0d, w1d, w2d, w3d, p0 >> 24, 1); p0 = s_u32_ld_g_inc(&xp0);
                        FM_W13_M1_Q4(w0a, w1a, w2a, w3a, p1,       1);
                        FM_W13_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  1);
                        FM_W13_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 1);
                        FM_W13_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 1); p1 = s_u32_ld_g_inc(&xp0);
                    }
                    FM_W13_M1_Q4(w0a, w1a, w2a, w3a, p0,       1);
                    FM_W13_M1_Q4(w0b, w1b, w2b, w3b, p0 >> 8,  1);
                    FM_W13_M1_Q4(w0c, w1c, w2c, w3c, p0 >> 16, 1);
                    FM_W13_M1_Q4(w0d, w1d, w2d, w3d, p0 >> 24, 1);
                    FM_W13_M1_Q4(w0a, w1a, w2a, w3a, p1,       0);
                    FM_W13_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  0);
                    FM_W13_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 0);
                    FM_W13_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 0);

                    FM_STORE_SLOT(FM_W13_SLOT(0, 0, 0), b0);
                    FM_STORE_SLOT(FM_W13_SLOT(0, 1, 0), b1);
                    FM_STORE_SLOT(FM_W13_SLOT(1, 0, 0), b2);
                    FM_STORE_SLOT(FM_W13_SLOT(1, 1, 0), b3);
                } else if (cnt == 1) {
                    const int col_a = n0, col_b = inter_dim + n0;
                    int5 wc0 = {col_a, 0, eid, 0, 0}, wc1 = {col_a, 1, eid, 0, 0}, wc2 = {col_a, 2, eid, 0, 0}, wc3 = {col_a, 3, eid, 0, 0};
                    int5 uc0 = {col_b, 0, eid, 0, 0}, uc1 = {col_b, 1, eid, 0, 0}, uc2 = {col_b, 2, eid, 0, 0}, uc3 = {col_b, 3, eid, 0, 0};
                    minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13_fp8_t, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w13_fp8_t, SW_L0CS);
                    minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w13_fp8_t, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w13_fp8_t, SW_L0CS);
                    minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w13_fp8_t, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w13_fp8_t, SW_L0CS);
                    minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w13_fp8_t, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w13_fp8_t, SW_L0CS);
                    wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
                    uc0[1] = 4; uc1[1] = 5; uc2[1] = 6; uc3[1] = 7;
                    minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w13_fp8_t, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w13_fp8_t, SW_L0CS);
                    minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w13_fp8_t, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w13_fp8_t, SW_L0CS);
                    minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w13_fp8_t, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w13_fp8_t, SW_L0CS);
                    minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w13_fp8_t, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w13_fp8_t, SW_L0CS);

                    __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){0, t0, 0, 0, 0}, x_fp8);
                    unsigned int p0 = s_u32_ld_g_inc(&xp0);
                    unsigned int p1 = s_u32_ld_g_inc(&xp0);
                    float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};

                    #pragma loop_unroll(1)
                    for (int ks = 0; ks < hidden_size - 8; ks += 8) {
                        FM_W13_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp0);
                        FM_W13_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp0);
                    }
                    FM_W13_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 0);
                    FM_W13_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 0);

                    b0.v1 += b1.v1; b0.v2 += b1.v2; b0.v3 += b1.v3; b0.v4 += b1.v4;
                    c0.v1 += c1.v1; c0.v2 += c1.v2; c0.v3 += c1.v3; c0.v4 += c1.v4;
                    FM_STORE_SLOT(FM_W13_SLOT(0, 0, 0), b0);
                    FM_STORE_SLOT(FM_W13_SLOT(1, 0, 0), c0);
                } else if (cnt == 2) {
                    const int n_pass = nh;
                    #pragma loop_unroll(1)
                    for (int pass = 0; pass < n_pass; ++pass) {
                        const int col_a = (nh == 2) ? ((pass == 0) ? n0 : (inter_dim + n0)) : n0;
                        const int col_b = (nh == 2) ? (col_a + 256) : (inter_dim + n0);
                        const int slot_a0 = (nh == 2) ? FM_W13_SLOT(pass, 0, 0) : FM_W13_SLOT(0, 0, 0);
                        const int slot_b0 = (nh == 2) ? FM_W13_SLOT(pass, 1, 0) : FM_W13_SLOT(1, 0, 0);
                        float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};

                        #pragma loop_unroll(1)
                        for (int k_blk = 0; k_blk < hidden_size; k_blk += 2048) {
                            int k_len = hidden_size - k_blk;
                            if (k_len > 2048) k_len = 2048;
                            if (hidden_size > 2048) {
                                fm_copy_x_slm(x_fp8, t0, k_blk, k_len, 0);
                                fm_copy_x_slm(x_fp8, t1, k_blk, k_len, 512);
                            }
                            int5 wc0 = {col_a, k_blk + 0, eid, 0, 0}, wc1 = {col_a, k_blk + 1, eid, 0, 0};
                            int5 wc2 = {col_a, k_blk + 2, eid, 0, 0}, wc3 = {col_a, k_blk + 3, eid, 0, 0};
                            int5 uc0 = {col_b, k_blk + 0, eid, 0, 0}, uc1 = {col_b, k_blk + 1, eid, 0, 0};
                            int5 uc2 = {col_b, k_blk + 2, eid, 0, 0}, uc3 = {col_b, k_blk + 3, eid, 0, 0};
                            minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13_fp8_t, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w13_fp8_t, SW_L0CS);
                            minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w13_fp8_t, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w13_fp8_t, SW_L0CS);
                            minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w13_fp8_t, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w13_fp8_t, SW_L0CS);
                            minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w13_fp8_t, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w13_fp8_t, SW_L0CS);
                            wc0[1] = k_blk + 4; wc1[1] = k_blk + 5; wc2[1] = k_blk + 6; wc3[1] = k_blk + 7;
                            uc0[1] = k_blk + 4; uc1[1] = k_blk + 5; uc2[1] = k_blk + 6; uc3[1] = k_blk + 7;
                            minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w13_fp8_t, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w13_fp8_t, SW_L0CS);
                            minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w13_fp8_t, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w13_fp8_t, SW_L0CS);
                            minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w13_fp8_t, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w13_fp8_t, SW_L0CS);
                            minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w13_fp8_t, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w13_fp8_t, SW_L0CS);

                            const int n4 = k_len >> 2;
                            unsigned int pa0 = fm_x[0], pa1 = fm_x[512];
                            unsigned int pb0 = fm_x[1], pb1 = fm_x[513];
                            #pragma loop_unroll(1)
                            for (int j = 2; j < n4; j += 2) {
                                FM_W13_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, pa0, pa1, 1);
                                pa0 = fm_x[j]; pa1 = fm_x[512 + j];
                                FM_W13_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, pb0, pb1, 1);
                                pb0 = fm_x[j + 1]; pb1 = fm_x[513 + j];
                            }
                            FM_W13_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, pa0, pa1, 0);
                            FM_W13_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, pb0, pb1, 0);
                        }
                        FM_STORE_SLOT(slot_a0 + 0, b0);
                        FM_STORE_SLOT(slot_a0 + 4, b1);
                        FM_STORE_SLOT(slot_b0 + 0, c0);
                        FM_STORE_SLOT(slot_b0 + 4, c1);
                    }
                } else {
                    // cnt == 3: 2 tiles x 3 tokens = 6 ARFs (24 VRFs) + 8-weight pipeline (8 VRFs) = 32 VRFs (0 spills!).
                    const int n_pass = nh;
                    #pragma loop_unroll(1)
                    for (int pass = 0; pass < n_pass; ++pass) {
                        const int col_a = (nh == 2) ? ((pass == 0) ? n0 : (inter_dim + n0)) : n0;
                        const int col_b = (nh == 2) ? (col_a + 256) : (inter_dim + n0);
                        const int slot_a0 = (nh == 2) ? FM_W13_SLOT(pass, 0, 0) : FM_W13_SLOT(0, 0, 0);
                        const int slot_b0 = (nh == 2) ? FM_W13_SLOT(pass, 1, 0) : FM_W13_SLOT(1, 0, 0);
                        float256 b0 = {0}, b1 = {0}, b2 = {0};
                        float256 c0 = {0}, c1 = {0}, c2 = {0};

                        #pragma loop_unroll(1)
                        for (int k_blk = 0; k_blk < hidden_size; k_blk += 2048) {
                            int k_len = hidden_size - k_blk;
                            if (k_len > 2048) k_len = 2048;
                            if (hidden_size > 2048) {
                                fm_copy_x_slm(x_fp8, t0, k_blk, k_len, 0);
                                fm_copy_x_slm(x_fp8, t1, k_blk, k_len, 512);
                                fm_copy_x_slm(x_fp8, t2, k_blk, k_len, 1024);
                            }
                            int5 wc0 = {col_a, k_blk + 0, eid, 0, 0}, wc1 = {col_a, k_blk + 1, eid, 0, 0};
                            int5 wc2 = {col_a, k_blk + 2, eid, 0, 0}, wc3 = {col_a, k_blk + 3, eid, 0, 0};
                            int5 uc0 = {col_b, k_blk + 0, eid, 0, 0}, uc1 = {col_b, k_blk + 1, eid, 0, 0};
                            int5 uc2 = {col_b, k_blk + 2, eid, 0, 0}, uc3 = {col_b, k_blk + 3, eid, 0, 0};
                            minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13_fp8_t, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w13_fp8_t, SW_L0CS);
                            minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w13_fp8_t, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w13_fp8_t, SW_L0CS);
                            minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w13_fp8_t, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w13_fp8_t, SW_L0CS);
                            minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w13_fp8_t, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w13_fp8_t, SW_L0CS);
                            const int n4 = k_len >> 2;
                            unsigned int pa0 = fm_x[0], pa1 = fm_x[512], pa2 = fm_x[1024];
                            #pragma loop_unroll(1)
                            for (int j = 1; j < n4; ++j) {
                                FM_W13_M3_P4(w0, w1, w2, w3, u0, u1, u2, u3, pa0, pa1, pa2, 1);
                                pa0 = fm_x[j]; pa1 = fm_x[512 + j]; pa2 = fm_x[1024 + j];
                            }
                            FM_W13_M3_P4(w0, w1, w2, w3, u0, u1, u2, u3, pa0, pa1, pa2, 0);
                        }
                        FM_STORE_SLOT(slot_a0 + 0, b0);
                        FM_STORE_SLOT(slot_a0 + 4, b1);
                        FM_STORE_SLOT(slot_a0 + 8, b2);
                        FM_STORE_SLOT(slot_b0 + 0, c0);
                        FM_STORE_SLOT(slot_b0 + 4, c1);
                        FM_STORE_SLOT(slot_b0 + 8, c2);
                    }
                }

                // ---- W13 Epilogue -> local VLM (fm_act_vlm / fm_asc_vlm), ZERO SRAM writes! ----
                const uchar256 shuf_s4 = fm_shuf_s4;
                #pragma loop_unroll(1)
                for (int hh = 0; hh < nh; ++hh) {
                    const int h_idx = h0 + hh;
                    const int col0  = h_idx << 8;
                    #pragma loop_unroll(1)
                    for (int ii = 0; ii < cnt; ++ii) {
                        const int gb = FM_W13_SLOT(0, hh, ii);
                        const int ub = FM_W13_SLOT(1, hh, ii);
                        const float xs = fm_xs[ii];
                        const float64 ga0 = fm_buf[gb + 0], ga1 = fm_buf[gb + 1];
                        const float64 ga2 = fm_buf[gb + 2], ga3 = fm_buf[gb + 3];
                        const float64 ua0 = fm_buf[ub + 0], ua1 = fm_buf[ub + 1];
                        const float64 ua2 = fm_buf[ub + 2], ua3 = fm_buf[ub + 3];

                        float64 ys_q[4];
                        float64 amax_v = (float64)0.0f;
                        #pragma loop_unroll(1)
                        for (int q = 0; q < 4; ++q) {
                            const int q64 = col0 + (q << 6);
                            const float64 sg = v_f32_ld_tnsr_b((int5){q64,             eid, 0, 0, 0}, w13_scale, SW_L0CS) * xs;
                            const float64 su = v_f32_ld_tnsr_b((int5){inter_dim + q64, eid, 0, 0, 0}, w13_scale, SW_L0CS) * xs;
                            const float64 gv = fm_s4_quad(ga0, ga1, ga2, ga3, q, shuf_s4, m1, m2, m3) * sg;
                            const float64 uv = fm_s4_quad(ua0, ua1, ua2, ua3, q, shuf_s4, m1, m2, m3) * su;
                            const float64 yv = fm_silu_nolut(gv) * uv;
                            ys_q[q] = yv;
                            amax_v = v_f32_max_b(amax_v, v_f32_abs_b(yv, 0, yv, 1, 0), 0, amax_v, 1, 0);
                        }
                        const float64 amax = v_f32_reduce_nolut_max(amax_v);
                        const float64 scale = (amax + 1e-8f) * inv_fp8_max;
                        const float64 inv_s = fm_recip_nr3(scale);

                        bfloat128 qbf0 = v_convert_f32_to_bf16_all_b((float128){
                            v_f32_min_b(v_f32_max_b(ys_q[0] * inv_s, neg_fp8_max, 0, ys_q[0], 1, 0), fp8_max, 0, ys_q[0], 1, 0),
                            v_f32_min_b(v_f32_max_b(ys_q[1] * inv_s, neg_fp8_max, 0, ys_q[1], 1, 0), fp8_max, 0, ys_q[1], 1, 0)},
                            SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
                        bfloat128 qbf1 = v_convert_f32_to_bf16_all_b((float128){
                            v_f32_min_b(v_f32_max_b(ys_q[2] * inv_s, neg_fp8_max, 0, ys_q[2], 1, 0), fp8_max, 0, ys_q[2], 1, 0),
                            v_f32_min_b(v_f32_max_b(ys_q[3] * inv_s, neg_fp8_max, 0, ys_q[3], 1, 0), fp8_max, 0, ys_q[3], 1, 0)},
                            SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
                        minifloat256 q8 = v_convert_bf16_to_f8_all_b(
                            (bfloat256){qbf0, qbf1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0);
                        fm_asc_vlm[(ii << 2) + h_idx] = scale;
                        fm_act_vlm[(ii << 2) + h_idx] = q8;
                    }
                }
            }

            // ================================================================================
            // STAGE 2: W2 Down Projection Reading Directly From Local VLM -> Pre-Weighted ys!
            // ================================================================================
            #pragma loop_unroll(1)
            for (int cc = 0; cc < n_chunks; ) {
                const int n0 = cc << 8;
                int nt = 1;

                if (cnt == 1 && (cc + 4) <= n_chunks) {
                    nt = 4;
                    #pragma loop_unroll(1)
                    for (int h = 0; h < n_halves; ++h) {
                        const int kbase = h << 8;
                        const minifloat256 act_h = fm_act_vlm[h];
                        const float64 as0 = fm_asc_vlm[h];
                        int5 c0_ = {n0,       kbase, eid, 0, 0}, c1_ = {n0 + 256, kbase, eid, 0, 0};
                        int5 c2_ = {n0 + 512, kbase, eid, 0, 0}, c3_ = {n0 + 768, kbase, eid, 0, 0};
                        minifloat256 w0a = v_f8_ld_tnsr_b(c0_, w2_fp8_t, SW_L0CS), w1a = v_f8_ld_tnsr_b(c1_, w2_fp8_t, SW_L0CS);
                        minifloat256 w2a = v_f8_ld_tnsr_b(c2_, w2_fp8_t, SW_L0CS), w3a = v_f8_ld_tnsr_b(c3_, w2_fp8_t, SW_L0CS);
                        c0_[1] = kbase + 1; c1_[1] = kbase + 1; c2_[1] = kbase + 1; c3_[1] = kbase + 1;
                        minifloat256 w0b = v_f8_ld_tnsr_b(c0_, w2_fp8_t, SW_L0CS), w1b = v_f8_ld_tnsr_b(c1_, w2_fp8_t, SW_L0CS);
                        minifloat256 w2b = v_f8_ld_tnsr_b(c2_, w2_fp8_t, SW_L0CS), w3b = v_f8_ld_tnsr_b(c3_, w2_fp8_t, SW_L0CS);
                        c0_[1] = kbase + 2; c1_[1] = kbase + 2; c2_[1] = kbase + 2; c3_[1] = kbase + 2;
                        minifloat256 w0c = v_f8_ld_tnsr_b(c0_, w2_fp8_t, SW_L0CS), w1c = v_f8_ld_tnsr_b(c1_, w2_fp8_t, SW_L0CS);
                        minifloat256 w2c = v_f8_ld_tnsr_b(c2_, w2_fp8_t, SW_L0CS), w3c = v_f8_ld_tnsr_b(c3_, w2_fp8_t, SW_L0CS);
                        c0_[1] = kbase + 3; c1_[1] = kbase + 3; c2_[1] = kbase + 3; c3_[1] = kbase + 3;
                        minifloat256 w0d = v_f8_ld_tnsr_b(c0_, w2_fp8_t, SW_L0CS), w1d = v_f8_ld_tnsr_b(c1_, w2_fp8_t, SW_L0CS);
                        minifloat256 w2d = v_f8_ld_tnsr_b(c2_, w2_fp8_t, SW_L0CS), w3d = v_f8_ld_tnsr_b(c3_, w2_fp8_t, SW_L0CS);

                        float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                        minifloat256 _xv = (minifloat256)0;
                        #pragma loop_unroll(1)
                        for (int dg = 0; dg < 4; ++dg) {
                            const minifloat256 d0 = fm_rep_dg(act_h, dg);
                            const int j_end = (dg < 3) ? 64 : 60;
                            #pragma loop_unroll(1)
                            for (int j = 0; j < j_end; j += 4) {
                                FM_W2_M1_Q4_STEP(w0a, w1a, w2a, w3a, j + 0, 1);
                                FM_W2_M1_Q4_STEP(w0b, w1b, w2b, w3b, j + 1, 1);
                                FM_W2_M1_Q4_STEP(w0c, w1c, w2c, w3c, j + 2, 1);
                                FM_W2_M1_Q4_STEP(w0d, w1d, w2d, w3d, j + 3, 1);
                            }
                            if (dg == 3) {
                                FM_W2_M1_Q4_STEP(w0a, w1a, w2a, w3a, 60, 0);
                                FM_W2_M1_Q4_STEP(w0b, w1b, w2b, w3b, 61, 0);
                                FM_W2_M1_Q4_STEP(w0c, w1c, w2c, w3c, 62, 0);
                                FM_W2_M1_Q4_STEP(w0d, w1d, w2d, w3d, 63, 0);
                            }
                        }
                        FM_W2_VLM_ACC(0,  b0, as0, h == 0);
                        FM_W2_VLM_ACC(4,  b1, as0, h == 0);
                        FM_W2_VLM_ACC(8,  b2, as0, h == 0);
                        FM_W2_VLM_ACC(12, b3, as0, h == 0);
                    }
                } else if ((cc + 2) <= n_chunks) {
                    nt = 2;
                    #pragma loop_unroll(1)
                    for (int h = 0; h < n_halves; ++h) {
                        const int kbase = h << 8;
                        if (cnt == 1) {
                            const minifloat256 act0 = fm_act_vlm[h];
                            const float64 as0 = fm_asc_vlm[h];
                            int5 wc0 = {n0,       kbase,     eid, 0, 0}, wc1 = {n0,       kbase + 1, eid, 0, 0};
                            int5 wc2 = {n0,       kbase + 2, eid, 0, 0}, wc3 = {n0,       kbase + 3, eid, 0, 0};
                            int5 uc0 = {n0 + 256, kbase,     eid, 0, 0}, uc1 = {n0 + 256, kbase + 1, eid, 0, 0};
                            int5 uc2 = {n0 + 256, kbase + 2, eid, 0, 0}, uc3 = {n0 + 256, kbase + 3, eid, 0, 0};
                            minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_fp8_t, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_fp8_t, SW_L0CS);
                            minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_fp8_t, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_fp8_t, SW_L0CS);
                            minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_fp8_t, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w2_fp8_t, SW_L0CS);
                            minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_fp8_t, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w2_fp8_t, SW_L0CS);
                            float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
                            minifloat256 _xv = (minifloat256)0;
                            #pragma loop_unroll(1)
                            for (int dg = 0; dg < 4; ++dg) {
                                const minifloat256 d0 = fm_rep_dg(act0, dg);
                                const int j_end = (dg < 3) ? 64 : 60;
                                #pragma loop_unroll(1)
                                for (int j = 0; j < j_end; j += 4) {
                                    wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;
                                    uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;
                                    FM_W2_M1_P4_STEP(w0, u0, wc0, uc0, b0, c0, j + 0, 1);
                                    FM_W2_M1_P4_STEP(w1, u1, wc1, uc1, b1, c1, j + 1, 1);
                                    FM_W2_M1_P4_STEP(w2, u2, wc2, uc2, b0, c0, j + 2, 1);
                                    FM_W2_M1_P4_STEP(w3, u3, wc3, uc3, b1, c1, j + 3, 1);
                                }
                                if (dg == 3) {
                                    FM_W2_M1_P4_STEP(w0, u0, wc0, uc0, b0, c0, 60, 0);
                                    FM_W2_M1_P4_STEP(w1, u1, wc1, uc1, b1, c1, 61, 0);
                                    FM_W2_M1_P4_STEP(w2, u2, wc2, uc2, b0, c0, 62, 0);
                                    FM_W2_M1_P4_STEP(w3, u3, wc3, uc3, b1, c1, 63, 0);
                                }
                            }
                            b0.v1 += b1.v1; b0.v2 += b1.v2; b0.v3 += b1.v3; b0.v4 += b1.v4;
                            c0.v1 += c1.v1; c0.v2 += c1.v2; c0.v3 += c1.v3; c0.v4 += c1.v4;
                            FM_W2_VLM_ACC(0, b0, as0, h == 0);
                            FM_W2_VLM_ACC(8, c0, as0, h == 0);
                        } else if (cnt == 2) {
                            const minifloat256 act0 = fm_act_vlm[h];
                            const minifloat256 act1 = fm_act_vlm[4 + h];
                            const float64 as0 = fm_asc_vlm[h];
                            const float64 as1 = fm_asc_vlm[4 + h];
                            int5 wc0 = {n0,       kbase,     eid, 0, 0}, wc1 = {n0,       kbase + 1, eid, 0, 0};
                            int5 wc2 = {n0,       kbase + 2, eid, 0, 0}, wc3 = {n0,       kbase + 3, eid, 0, 0};
                            int5 uc0 = {n0 + 256, kbase,     eid, 0, 0}, uc1 = {n0 + 256, kbase + 1, eid, 0, 0};
                            int5 uc2 = {n0 + 256, kbase + 2, eid, 0, 0}, uc3 = {n0 + 256, kbase + 3, eid, 0, 0};
                            minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_fp8_t, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_fp8_t, SW_L0CS);
                            minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_fp8_t, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_fp8_t, SW_L0CS);
                            minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_fp8_t, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w2_fp8_t, SW_L0CS);
                            minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_fp8_t, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w2_fp8_t, SW_L0CS);
                            float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
                            minifloat256 _xa = (minifloat256)0, _xb = (minifloat256)0;
                            #pragma loop_unroll(1)
                            for (int dg = 0; dg < 4; ++dg) {
                                const minifloat256 d0 = fm_rep_dg(act0, dg);
                                const minifloat256 d1 = fm_rep_dg(act1, dg);
                                const int j_end = (dg < 3) ? 64 : 60;
                                #pragma loop_unroll(1)
                                for (int j = 0; j < j_end; j += 4) {
                                    wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;
                                    uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;
                                    FM_W2_M2_P4_STEP(w0, u0, wc0, uc0, j + 0, 1);
                                    FM_W2_M2_P4_STEP(w1, u1, wc1, uc1, j + 1, 1);
                                    FM_W2_M2_P4_STEP(w2, u2, wc2, uc2, j + 2, 1);
                                    FM_W2_M2_P4_STEP(w3, u3, wc3, uc3, j + 3, 1);
                                }
                                if (dg == 3) {
                                    FM_W2_M2_P4_STEP(w0, u0, wc0, uc0, 60, 0);
                                    FM_W2_M2_P4_STEP(w1, u1, wc1, uc1, 61, 0);
                                    FM_W2_M2_P4_STEP(w2, u2, wc2, uc2, 62, 0);
                                    FM_W2_M2_P4_STEP(w3, u3, wc3, uc3, 63, 0);
                                }
                            }
                            FM_W2_VLM_ACC(0,  b0, as0, h == 0); FM_W2_VLM_ACC(4,  b1, as1, h == 0);
                            FM_W2_VLM_ACC(8,  c0, as0, h == 0); FM_W2_VLM_ACC(12, c1, as1, h == 0);
                        } else {
                            // cnt == 3: 6 ARFs (24 VRFs) + 4-weight ping-pong (4 VRFs) + d0..d2 (3) + _xa.._xc (3) + 2 masks = 36 VRFs (0 spills!).
                            int5 wc0 = {n0,       kbase,     eid, 0, 0}, wc1 = {n0,       kbase + 1, eid, 0, 0};
                            int5 uc0 = {n0 + 256, kbase,     eid, 0, 0}, uc1 = {n0 + 256, kbase + 1, eid, 0, 0};
                            minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_fp8_t, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_fp8_t, SW_L0CS);
                            minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_fp8_t, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_fp8_t, SW_L0CS);
                            float256 b0 = {0}, b1 = {0}, b2 = {0};
                            float256 c0 = {0}, c1 = {0}, c2 = {0};
                            minifloat256 _xa = (minifloat256)0, _xb = (minifloat256)0, _xc = (minifloat256)0;
                            #pragma loop_unroll(1)
                            for (int dg = 0; dg < 4; ++dg) {
                                const minifloat256 d0 = fm_rep_dg(fm_act_vlm[h],     dg);
                                const minifloat256 d1 = fm_rep_dg(fm_act_vlm[4 + h], dg);
                                const minifloat256 d2 = fm_rep_dg(fm_act_vlm[8 + h], dg);
                                const int j_end = (dg < 3) ? 64 : 62;
                                #pragma loop_unroll(1)
                                for (int j = 0; j < j_end; j += 2) {
                                    wc0[1] += 2; wc1[1] += 2;
                                    uc0[1] += 2; uc1[1] += 2;
                                    FM_W2_M3_P4_STEP(w0, u0, wc0, uc0, j + 0, 1);
                                    FM_W2_M3_P4_STEP(w1, u1, wc1, uc1, j + 1, 1);
                                }
                                if (dg == 3) {
                                    FM_W2_M3_P4_STEP(w0, u0, wc0, uc0, 62, 0);
                                    FM_W2_M3_P4_STEP(w1, u1, wc1, uc1, 63, 0);
                                }
                            }
                            const float64 as0 = fm_asc_vlm[h];
                            const float64 as1 = fm_asc_vlm[4 + h];
                            const float64 as2 = fm_asc_vlm[8 + h];
                            FM_W2_VLM_ACC(0,  b0, as0, h == 0);
                            FM_W2_VLM_ACC(4,  b1, as1, h == 0);
                            FM_W2_VLM_ACC(8,  b2, as2, h == 0);
                            FM_W2_VLM_ACC(12, c0, as0, h == 0);
                            FM_W2_VLM_ACC(16, c1, as1, h == 0);
                            FM_W2_VLM_ACC(20, c2, as2, h == 0);
                        }
                    }
                } else {
                    nt = 1;
                    #pragma loop_unroll(1)
                    for (int h = 0; h < n_halves; ++h) {
                        const int kbase = h << 8;
                        const minifloat256 act0 = fm_act_vlm[h];
                        const float64 as0 = fm_asc_vlm[h];
                        int5 wc0 = {n0, kbase,     eid, 0, 0}, wc1 = {n0, kbase + 1, eid, 0, 0};
                        int5 wc2 = {n0, kbase + 2, eid, 0, 0}, wc3 = {n0, kbase + 3, eid, 0, 0};
                        minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_fp8_t, SW_L0CS);
                        minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_fp8_t, SW_L0CS);
                        minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_fp8_t, SW_L0CS);
                        minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_fp8_t, SW_L0CS);
                        if (cnt == 1) {
                            float256 b0 = {0};
                            minifloat256 _xv = (minifloat256)0;
                            #pragma loop_unroll(1)
                            for (int dg = 0; dg < 4; ++dg) {
                                const minifloat256 d0 = fm_rep_dg(act0, dg);
                                const int j_end = (dg < 3) ? 64 : 60;
                                #pragma loop_unroll(1)
                                for (int j = 0; j < j_end; j += 4) {
                                    wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;
                                    FM_W2_S1_M1_STEP(w0, wc0, j + 0, 1);
                                    FM_W2_S1_M1_STEP(w1, wc1, j + 1, 1);
                                    FM_W2_S1_M1_STEP(w2, wc2, j + 2, 1);
                                    FM_W2_S1_M1_STEP(w3, wc3, j + 3, 1);
                                }
                                if (dg == 3) {
                                    FM_W2_S1_M1_STEP(w0, wc0, 60, 0);
                                    FM_W2_S1_M1_STEP(w1, wc1, 61, 0);
                                    FM_W2_S1_M1_STEP(w2, wc2, 62, 0);
                                    FM_W2_S1_M1_STEP(w3, wc3, 63, 0);
                                }
                            }
                            FM_W2_VLM_ACC(0, b0, as0, h == 0);
                        } else if (cnt == 2) {
                            const minifloat256 act1 = fm_act_vlm[4 + h];
                            const float64 as1 = fm_asc_vlm[4 + h];
                            float256 b0 = {0}, b1 = {0};
                            minifloat256 _xa = (minifloat256)0, _xb = (minifloat256)0;
                            #pragma loop_unroll(1)
                            for (int dg = 0; dg < 4; ++dg) {
                                const minifloat256 d0 = fm_rep_dg(act0, dg);
                                const minifloat256 d1 = fm_rep_dg(act1, dg);
                                const int j_end = (dg < 3) ? 64 : 60;
                                #pragma loop_unroll(1)
                                for (int j = 0; j < j_end; j += 4) {
                                    wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;
                                    FM_W2_S1_M2_STEP(w0, wc0, j + 0, 1);
                                    FM_W2_S1_M2_STEP(w1, wc1, j + 1, 1);
                                    FM_W2_S1_M2_STEP(w2, wc2, j + 2, 1);
                                    FM_W2_S1_M2_STEP(w3, wc3, j + 3, 1);
                                }
                                if (dg == 3) {
                                    FM_W2_S1_M2_STEP(w0, wc0, 60, 0);
                                    FM_W2_S1_M2_STEP(w1, wc1, 61, 0);
                                    FM_W2_S1_M2_STEP(w2, wc2, 62, 0);
                                    FM_W2_S1_M2_STEP(w3, wc3, 63, 0);
                                }
                            }
                            FM_W2_VLM_ACC(0, b0, as0, h == 0);
                            FM_W2_VLM_ACC(4, b1, as1, h == 0);
                        } else {
                            float256 b0 = {0}, b1 = {0}, b2 = {0};
                            minifloat256 _xa = (minifloat256)0, _xb = (minifloat256)0, _xc = (minifloat256)0;
                            #pragma loop_unroll(1)
                            for (int dg = 0; dg < 4; ++dg) {
                                const minifloat256 d0 = fm_rep_dg(act0, dg);
                                const minifloat256 d1 = fm_rep_dg(fm_act_vlm[4 + h], dg);
                                const minifloat256 d2 = fm_rep_dg(fm_act_vlm[8 + h], dg);
                                const int j_end = (dg < 3) ? 64 : 60;
                                #pragma loop_unroll(1)
                                for (int j = 0; j < j_end; j += 4) {
                                    wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;
                                    FM_W2_S1_M3_STEP(w0, wc0, j + 0, 1);
                                    FM_W2_S1_M3_STEP(w1, wc1, j + 1, 1);
                                    FM_W2_S1_M3_STEP(w2, wc2, j + 2, 1);
                                    FM_W2_S1_M3_STEP(w3, wc3, j + 3, 1);
                                }
                                if (dg == 3) {
                                    FM_W2_S1_M3_STEP(w0, wc0, 60, 0);
                                    FM_W2_S1_M3_STEP(w1, wc1, 61, 0);
                                    FM_W2_S1_M3_STEP(w2, wc2, 62, 0);
                                    FM_W2_S1_M3_STEP(w3, wc3, 63, 0);
                                }
                            }
                            FM_W2_VLM_ACC(0, b0, as0,             h == 0);
                            FM_W2_VLM_ACC(4, b1, fm_asc_vlm[4+h], h == 0);
                            FM_W2_VLM_ACC(8, b2, fm_asc_vlm[8+h], h == 0);
                        }
                    }
                }

                // ---- W2 Epilogue -> Pre-Weighted BF16 ys[H, K, T] (exact match with w2_trans!) ----
                const uchar256 shuf_s4 = fm_shuf_s4;
                const int tile_stride = (nt == 4) ? 4 : ((cnt == 3) ? 12 : 8);
                #pragma loop_unroll(1)
                for (int tt = 0; tt < nt; ++tt) {
                    const int col0 = n0 + (tt << 8);
                    const float64 ws0 = v_f32_ld_tnsr_b((int5){col0,       eid, 0, 0, 0}, w2_scale, SW_L0CS);
                    const float64 ws1 = v_f32_ld_tnsr_b((int5){col0 + 64,  eid, 0, 0, 0}, w2_scale, SW_L0CS);
                    const float64 ws2 = v_f32_ld_tnsr_b((int5){col0 + 128, eid, 0, 0, 0}, w2_scale, SW_L0CS);
                    const float64 ws3 = v_f32_ld_tnsr_b((int5){col0 + 192, eid, 0, 0, 0}, w2_scale, SW_L0CS);
                    #pragma loop_unroll(1)
                    for (int ii = 0; ii < cnt; ++ii) {
                        const int b4 = tt * tile_stride + (ii << 2);
                        const float tw = fm_tw[ii];
                        const float64 a0 = fm_buf[b4 + 0], a1 = fm_buf[b4 + 1];
                        const float64 a2 = fm_buf[b4 + 2], a3 = fm_buf[b4 + 3];
                        const float64 y0 = fm_s4_quad(a0, a1, a2, a3, 0, shuf_s4, m1, m2, m3) * (ws0 * tw);
                        const float64 y1 = fm_s4_quad(a0, a1, a2, a3, 1, shuf_s4, m1, m2, m3) * (ws1 * tw);
                        const float64 y2 = fm_s4_quad(a0, a1, a2, a3, 2, shuf_s4, m1, m2, m3) * (ws2 * tw);
                        const float64 y3 = fm_s4_quad(a0, a1, a2, a3, 3, shuf_s4, m1, m2, m3) * (ws3 * tw);
                        const int ti = fm_ti[ii], ki = fm_ki[ii];
                        v_bf16_st_tnsr((int5){col0,       ki, ti, 0, 0}, ys,
                            v_convert_f32_to_bf16_all_b((float128){y0, y1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
                        v_bf16_st_tnsr((int5){col0 + 128, ki, ti, 0, 0}, ys,
                            v_convert_f32_to_bf16_all_b((float128){y2, y3}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
                    }
                }
                cc += nt;
            }
        }
    }
}
