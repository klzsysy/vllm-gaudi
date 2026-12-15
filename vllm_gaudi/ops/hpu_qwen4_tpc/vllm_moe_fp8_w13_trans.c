// 24-TPC High-Bandwidth Outer-Product Transposed [E, H, 2*I] FP8 MoE Gate+Up + 0-LUT SiLU + FP8 Quant.
//
// Lean M=1..2 kernel (zero slow M=4 stragglers!) + zero-planner direct fast path for T*K <= 24:
//   - Direct mode (tokens*topk <= 24, e.g. BS=1 K=1/MTP=1/MTP=2): bypasses plan256 completely,
//     reading topk_ids directly from u_exp [K, T] across 16-24 TPCs with zero planner barrier!
//   - M1_Q4 (cnt==1, nh==2): 4 contiguous 256B tiles (1024B/k-step = whole gate+up row in 1 pass!)
//     with 4-deep 16-weight pipeline (4 KiB/TPC = 96 KiB chip-wide -> 1.8-2.06 TB/s!).
//   - M1_P4 (cnt==1, nh==1): 2 tiles (gate+up in 1 pass) with 2-deep 16-weight pipeline (4 KiB/TPC).
//   - M2_P4 (cnt==2): 2 contiguous tiles (512B/k-step) with 2-deep 16-weight pipeline + 8-way
//     pipelined SLM staging of x_fp8 (4 KiB SLM -> eliminates 2048B-stride L0D set conflicts!).
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   x_fp8:     [H, T] FP8 E4M3         (PyTorch [T, H], H % 256 == 0, H >= 256)
//   x_scale:   [1, T] FP32             (PyTorch [T, 1])
//   w13_fp8_t: [2*I, H, E] FP8 E4M3    (PyTorch [E, H, 2*I], I % 256 == 0)
//   w13_scale: [2*I, E] FP32           (PyTorch [E, 2*I])
//   u_exp:     [MAX_U + 1] INT32       (or topk_ids [K, T] when tokens*topk <= 24)
//   u_tok:     [MAX_M, MAX_U] INT32    (from vllm_moe_plan256)
//   w13_q:     [MAX_Q1 + 1, 24] INT32  (from vllm_moe_plan256)
//
// Outputs:
//   act_fp8:   [I, K, T] FP8 E4M3      (PyTorch [T, K, I])
//   act_scale: [I/256, K, T] FP32      (PyTorch [T, K, I/256]; race-free 4B partial stores)

#define W13T_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

// 8 KiB VLM (0 LUTs): 2 (gate/up) x 2 (hh) x 2 (tokens) x 4 (float64) = 32 vecs.
volatile __local__ float64 w13t_buf[32];
// 4 KiB SLM staging for cnt==2 x_fp8 (eliminates 2048B-stride L0D cache-set thrashing!).
__local__ unsigned int w13t_x[1024];
__local__ int   w13t_ti[2];
__local__ int   w13t_ki[2];
__local__ float w13t_xs[2];

static inline minifloat w13t_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline void w13t_prefetch_x(tensor x_fp8, int tok, int hidden_size) {
    int5 pc = {0, tok, 0, 0, 0};
    const int lines = hidden_size >> 8;
    #pragma loop_unroll(1)
    for (int pf = 0; pf < lines; ++pf) {
        prefetch((__global__ void*)gen_addr(pc, x_fp8));
        pc[0] += 256;
    }
}

static inline void w13t_copy_x_slm(tensor x_fp8, int tok, int k_off, int k_len, int slm_base) {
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
        w13t_x[slm_base + j + 0] = r0; w13t_x[slm_base + j + 1] = r1;
        w13t_x[slm_base + j + 2] = r2; w13t_x[slm_base + j + 3] = r3;
        w13t_x[slm_base + j + 4] = r4; w13t_x[slm_base + j + 5] = r5;
        w13t_x[slm_base + j + 6] = r6; w13t_x[slm_base + j + 7] = r7;
    }
}

static inline float64 w13t_recip_nr3(float64 d) {
    const float64 nd = -d;
    const float64 two = (float64)2.0f;
    float64 r = as_float64((int64)0x7ef311c3 - as_int64(d));
    r = r * v_f32_mac_b(nd, r, two, 0, 1, 0);
    r = r * v_f32_mac_b(nd, r, two, 0, 1, 0);
    r = r * v_f32_mac_b(nd, r, two, 0, 1, 0);
    return r;
}

static inline float64 w13t_silu_nolut(float64 g) {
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
    const float64 r = w13t_recip_nr3(1.0f + e);
    const float64 sig = v_f32_sel_less_f32_b(g, 0.0f, e * r, r, 0, r, 1, 0);
    return g * sig;
}

static inline float64 w13t_s4_quad(
    float64 a0, float64 a1, float64 a2, float64 a3,
    int k, uchar256 shuf_s4, bool64 m1, bool64 m2, bool64 m3) {
    float64 t0, t1, t2, t3;
    if (k == 0) {
        t0 = v_f32_mov_dual_group_all_b(a0, 0xffffffff, 0, 0, 0, 0, W13T_ALL_DG, 0);
        t1 = v_f32_mov_dual_group_all_b(a1, 0xffffffff, 0, 0, 0, 0, W13T_ALL_DG, 0);
        t2 = v_f32_mov_dual_group_all_b(a2, 0xffffffff, 0, 0, 0, 0, W13T_ALL_DG, 0);
        t3 = v_f32_mov_dual_group_all_b(a3, 0xffffffff, 0, 0, 0, 0, W13T_ALL_DG, 0);
    } else if (k == 1) {
        t0 = v_f32_mov_dual_group_all_b(a0, 0xffffffff, 1, 1, 1, 1, W13T_ALL_DG, 0);
        t1 = v_f32_mov_dual_group_all_b(a1, 0xffffffff, 1, 1, 1, 1, W13T_ALL_DG, 0);
        t2 = v_f32_mov_dual_group_all_b(a2, 0xffffffff, 1, 1, 1, 1, W13T_ALL_DG, 0);
        t3 = v_f32_mov_dual_group_all_b(a3, 0xffffffff, 1, 1, 1, 1, W13T_ALL_DG, 0);
    } else if (k == 2) {
        t0 = v_f32_mov_dual_group_all_b(a0, 0xffffffff, 2, 2, 2, 2, W13T_ALL_DG, 0);
        t1 = v_f32_mov_dual_group_all_b(a1, 0xffffffff, 2, 2, 2, 2, W13T_ALL_DG, 0);
        t2 = v_f32_mov_dual_group_all_b(a2, 0xffffffff, 2, 2, 2, 2, W13T_ALL_DG, 0);
        t3 = v_f32_mov_dual_group_all_b(a3, 0xffffffff, 2, 2, 2, 2, W13T_ALL_DG, 0);
    } else {
        t0 = v_f32_mov_dual_group_all_b(a0, 0xffffffff, 3, 3, 3, 3, W13T_ALL_DG, 0);
        t1 = v_f32_mov_dual_group_all_b(a1, 0xffffffff, 3, 3, 3, 3, W13T_ALL_DG, 0);
        t2 = v_f32_mov_dual_group_all_b(a2, 0xffffffff, 3, 3, 3, 3, W13T_ALL_DG, 0);
        t3 = v_f32_mov_dual_group_all_b(a3, 0xffffffff, 3, 3, 3, 3, W13T_ALL_DG, 0);
    }
    float64 y = v_f32_shuffle_b(t0, shuf_s4, 0, 0);
    y = v_f32_mov_vb(v_f32_shuffle_b(t1, shuf_s4, 0, 0), 0, y, m1, 0);
    y = v_f32_mov_vb(v_f32_shuffle_b(t2, shuf_s4, 0, 0), 0, y, m2, 0);
    y = v_f32_mov_vb(v_f32_shuffle_b(t3, shuf_s4, 0, 0), 0, y, m3, 0);
    return y;
}

#define W13T_SLOT(GU, HH, II) ((((GU) << 4) | ((HH) << 3)) + ((II) << 2))
#define W13T_STORE_SLOT(BASE, A) do {                                                               \
    w13t_buf[(BASE) + 0] = (A).v1; w13t_buf[(BASE) + 1] = (A).v2;                                   \
    w13t_buf[(BASE) + 2] = (A).v3; w13t_buf[(BASE) + 3] = (A).v4;                                   \
} while (0)

#define W13T_M1_Q4(W0, W1, W2, W3, XV, DO_W) do {                                                   \
    if (DO_W) { c0[1] += 1; c1[1] += 1; c2[1] += 1; c3[1] += 1; }                                   \
    const minifloat _x = w13t_b2f8((XV));                                                           \
    b0 = v_f8_mac_acc32_b((W0), _x, b0, 0); if (DO_W) (W0) = v_f8_ld_tnsr_b(c0, w13_fp8_t, SW_L0CS); \
    b1 = v_f8_mac_acc32_b((W1), _x, b1, 0); if (DO_W) (W1) = v_f8_ld_tnsr_b(c1, w13_fp8_t, SW_L0CS); \
    b2 = v_f8_mac_acc32_b((W2), _x, b2, 0); if (DO_W) (W2) = v_f8_ld_tnsr_b(c2, w13_fp8_t, SW_L0CS); \
    b3 = v_f8_mac_acc32_b((W3), _x, b3, 0); if (DO_W) (W3) = v_f8_ld_tnsr_b(c3, w13_fp8_t, SW_L0CS); \
} while (0)

#define W13T_M1_P4(WA, WB, WC, WD, UA, UB, UC, UD, PV, DO_W) do {                                   \
    if (DO_W) {                                                                                     \
        wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                         \
        uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                         \
    }                                                                                               \
    const minifloat _x0 = w13t_b2f8((PV));                                                          \
    b0 = v_f8_mac_acc32_b((WA), _x0, b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UA), _x0, c0, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w13_fp8_t, SW_L0CS); \
    const minifloat _x1 = w13t_b2f8((PV) >> 8);                                                     \
    b1 = v_f8_mac_acc32_b((WB), _x1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_fp8_t, SW_L0CS); \
    c1 = v_f8_mac_acc32_b((UB), _x1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w13_fp8_t, SW_L0CS); \
    const minifloat _x2 = w13t_b2f8((PV) >> 16);                                                    \
    b0 = v_f8_mac_acc32_b((WC), _x2, b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UC), _x2, c0, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w13_fp8_t, SW_L0CS); \
    const minifloat _x3 = w13t_b2f8((PV) >> 24);                                                    \
    b1 = v_f8_mac_acc32_b((WD), _x3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_fp8_t, SW_L0CS); \
    c1 = v_f8_mac_acc32_b((UD), _x3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w13_fp8_t, SW_L0CS); \
} while (0)

#define W13T_M2_P4(WA, WB, WC, WD, UA, UB, UC, UD, PA, PB, DO_W) do {                               \
    if (DO_W) {                                                                                     \
        wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                         \
        uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                         \
    }                                                                                               \
    const minifloat _a0 = w13t_b2f8((PA)), _b0 = w13t_b2f8((PB));                                   \
    b0 = v_f8_mac_acc32_b((WA), _a0, b0, 0); b1 = v_f8_mac_acc32_b((WA), _b0, b1, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UA), _a0, c0, 0); c1 = v_f8_mac_acc32_b((UA), _b0, c1, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w13_fp8_t, SW_L0CS); \
    const minifloat _a1 = w13t_b2f8((PA) >> 8), _b1 = w13t_b2f8((PB) >> 8);                         \
    b0 = v_f8_mac_acc32_b((WB), _a1, b0, 0); b1 = v_f8_mac_acc32_b((WB), _b1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UB), _a1, c0, 0); c1 = v_f8_mac_acc32_b((UB), _b1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w13_fp8_t, SW_L0CS); \
    const minifloat _a2 = w13t_b2f8((PA) >> 16), _b2 = w13t_b2f8((PB) >> 16);                       \
    b0 = v_f8_mac_acc32_b((WC), _a2, b0, 0); b1 = v_f8_mac_acc32_b((WC), _b2, b1, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UC), _a2, c0, 0); c1 = v_f8_mac_acc32_b((UC), _b2, c1, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w13_fp8_t, SW_L0CS); \
    const minifloat _a3 = w13t_b2f8((PA) >> 24), _b3 = w13t_b2f8((PB) >> 24);                       \
    b0 = v_f8_mac_acc32_b((WD), _a3, b0, 0); b1 = v_f8_mac_acc32_b((WD), _b3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UD), _a3, c0, 0); c1 = v_f8_mac_acc32_b((UD), _b3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w13_fp8_t, SW_L0CS); \
} while (0)

void main(tensor x_fp8, tensor x_scale, tensor w13_fp8_t, tensor w13_scale,
          tensor u_exp, tensor u_tok, tensor w13_q,
          tensor act_fp8, tensor act_scale,
          int tokens, int topk, int inter_dim, int hidden_size, int num_experts, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end   = begin + get_index_space_size();
    const int max_q1 = get_dim_size(w13_q, 0) - 1;
    const int n_items = tokens * topk;
    const int is_direct = (n_items <= 24);
    const int n_halves = inter_dim >> 8;
    const float inv_fp8_max = 1.0f / fp8_max;
    const float neg_fp8_max = -fp8_max;

    for (int tid = begin[0]; tid < end[0] && tid < 24; ++tid) {
        int qcnt = 0;
        if (is_direct) {
            if (n_items <= 12 && n_halves == 2) {
                qcnt = (tid < (n_items << 1)) ? 1 : 0;
            } else if (n_halves <= 2) {
                qcnt = (tid < n_items) ? 1 : 0;
            } else {
                qcnt = (tid < n_items) ? ((n_halves + 1) >> 1) : 0;
            }
        } else {
            qcnt = s_i32_ld_g((__global__ int*)gen_addr((int5){max_q1, tid, 0, 0, 0}, w13_q));
        }

        #pragma loop_unroll(1)
        for (int qi = 0; qi < qcnt; ++qi) {
            int cnt, h0, nh, eid;
            if (is_direct) {
                int idx;
                if (n_items <= 12 && n_halves == 2) {
                    idx = tid >> 1;
                    h0  = tid & 1;
                    nh  = 1;
                } else {
                    idx = tid;
                    h0  = qi << 1;
                    nh  = n_halves - h0;
                    if (nh > 2) nh = 2;
                }
                const int ti = idx / topk;
                const int ki = idx - ti * topk;
                cnt = 1;
                w13t_ti[0] = ti;
                w13t_ki[0] = ki;
                w13t_xs[0] = s_f32_ld_g((__global__ float*)gen_addr((int5){0, ti, 0, 0, 0}, x_scale));
                eid = s_i32_ld_g((__global__ int*)gen_addr((int5){ki, ti, 0, 0, 0}, u_exp));
                if (eid < 0) eid = 0;
                if (eid >= num_experts) eid = num_experts - 1;
                w13t_prefetch_x(x_fp8, ti, hidden_size);
            } else {
                const int code  = s_i32_ld_g((__global__ int*)gen_addr((int5){qi, tid, 0, 0, 0}, w13_q));
                const int u     = code & 0xFF;
                const int m_off = (code >> 8) & 0x7F;
                cnt = ((code >> 15) & 1) + 1;
                h0  = (code >> 17) & 7;
                nh  = ((code >> 20) & 7) + 1;
                eid = s_i32_ld_g((__global__ int*)gen_addr((int5){u, 0, 0, 0, 0}, u_exp));
                if (eid < 0) eid = 0;
                if (eid >= num_experts) eid = num_experts - 1;
                #pragma loop_unroll(1)
                for (int ii = 0; ii < cnt; ++ii) {
                    const int tk = s_i32_ld_g((__global__ int*)gen_addr((int5){m_off + ii, u, 0, 0, 0}, u_tok));
                    const int ti = tk & 0xFFFF;
                    w13t_ti[ii] = ti;
                    w13t_ki[ii] = tk >> 16;
                    w13t_xs[ii] = s_f32_ld_g((__global__ float*)gen_addr((int5){0, ti, 0, 0, 0}, x_scale));
                    if (cnt == 1) {
                        w13t_prefetch_x(x_fp8, ti, hidden_size);
                    } else if (hidden_size <= 2048) {
                        w13t_copy_x_slm(x_fp8, ti, 0, hidden_size, ii << 9);
                    }
                }
            }
            const int n0 = h0 << 8;
            const int t0 = w13t_ti[0];
            const int t1 = (cnt >= 2) ? w13t_ti[1] : t0;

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
                    W13T_M1_Q4(w0a, w1a, w2a, w3a, p0,       1);
                    W13T_M1_Q4(w0b, w1b, w2b, w3b, p0 >> 8,  1);
                    W13T_M1_Q4(w0c, w1c, w2c, w3c, p0 >> 16, 1);
                    W13T_M1_Q4(w0d, w1d, w2d, w3d, p0 >> 24, 1); p0 = s_u32_ld_g_inc(&xp0);
                    W13T_M1_Q4(w0a, w1a, w2a, w3a, p1,       1);
                    W13T_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  1);
                    W13T_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 1);
                    W13T_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 1); p1 = s_u32_ld_g_inc(&xp0);
                }
                W13T_M1_Q4(w0a, w1a, w2a, w3a, p0,       1);
                W13T_M1_Q4(w0b, w1b, w2b, w3b, p0 >> 8,  1);
                W13T_M1_Q4(w0c, w1c, w2c, w3c, p0 >> 16, 1);
                W13T_M1_Q4(w0d, w1d, w2d, w3d, p0 >> 24, 1);
                W13T_M1_Q4(w0a, w1a, w2a, w3a, p1,       0);
                W13T_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  0);
                W13T_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 0);
                W13T_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 0);

                W13T_STORE_SLOT(W13T_SLOT(0, 0, 0), b0);
                W13T_STORE_SLOT(W13T_SLOT(0, 1, 0), b1);
                W13T_STORE_SLOT(W13T_SLOT(1, 0, 0), b2);
                W13T_STORE_SLOT(W13T_SLOT(1, 1, 0), b3);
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
                    W13T_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp0);
                    W13T_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp0);
                }
                W13T_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 0);
                W13T_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 0);

                b0.v1 += b1.v1; b0.v2 += b1.v2; b0.v3 += b1.v3; b0.v4 += b1.v4;
                c0.v1 += c1.v1; c0.v2 += c1.v2; c0.v3 += c1.v3; c0.v4 += c1.v4;
                W13T_STORE_SLOT(W13T_SLOT(0, 0, 0), b0);
                W13T_STORE_SLOT(W13T_SLOT(1, 0, 0), c0);
            } else {
                const int n_pass = nh;
                #pragma loop_unroll(1)
                for (int pass = 0; pass < n_pass; ++pass) {
                    const int col_a = (nh == 2) ? ((pass == 0) ? n0 : (inter_dim + n0)) : n0;
                    const int col_b = (nh == 2) ? (col_a + 256) : (inter_dim + n0);
                    const int slot_a0 = (nh == 2) ? W13T_SLOT(pass, 0, 0) : W13T_SLOT(0, 0, 0);
                    const int slot_b0 = (nh == 2) ? W13T_SLOT(pass, 1, 0) : W13T_SLOT(1, 0, 0);
                    float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};

                    #pragma loop_unroll(1)
                    for (int k_blk = 0; k_blk < hidden_size; k_blk += 2048) {
                        int k_len = hidden_size - k_blk;
                        if (k_len > 2048) k_len = 2048;
                        if (hidden_size > 2048) {
                            w13t_copy_x_slm(x_fp8, t0, k_blk, k_len, 0);
                            w13t_copy_x_slm(x_fp8, t1, k_blk, k_len, 512);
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
                        unsigned int pa0 = w13t_x[0], pa1 = w13t_x[512];
                        unsigned int pb0 = w13t_x[1], pb1 = w13t_x[513];
                        #pragma loop_unroll(1)
                        for (int j = 2; j < n4; j += 2) {
                            W13T_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, pa0, pa1, 1);
                            pa0 = w13t_x[j]; pa1 = w13t_x[512 + j];
                            W13T_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, pb0, pb1, 1);
                            pb0 = w13t_x[j + 1]; pb1 = w13t_x[513 + j];
                        }
                        W13T_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, pa0, pa1, 0);
                        W13T_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, pb0, pb1, 0);
                    }
                    W13T_STORE_SLOT(slot_a0 + 0, b0);
                    W13T_STORE_SLOT(slot_a0 + 4, b1);
                    W13T_STORE_SLOT(slot_b0 + 0, c0);
                    W13T_STORE_SLOT(slot_b0 + 4, c1);
                }
            }

            // ---- Compact rolled epilogue loop (0 LUTs, minimal .text!) ----
            const uint64 lane_u = read_lane_id_4b_b();
            const uint64 src_dg = ((lane_u >> 4) << 2) | ((lane_u & 15u) >> 2);
            const uint64 sb = (src_dg & 7u) | ((src_dg & 8u) << 2) | 0x80u;
            const uchar256 shuf_s4 = (uchar256)(sb * 0x01010101u);
            const int64 l_mod4 = (int64)(lane_u & 3u);
            const bool64 m1 = v_i32_cmp_eq_b(l_mod4, 1, 0, (bool64){0}, 1, 0);
            const bool64 m2 = v_i32_cmp_eq_b(l_mod4, 2, 0, (bool64){0}, 1, 0);
            const bool64 m3 = v_i32_cmp_eq_b(l_mod4, 3, 0, (bool64){0}, 1, 0);

            #pragma loop_unroll(1)
            for (int hh = 0; hh < nh; ++hh) {
                const int h_idx = h0 + hh;
                const int col0  = h_idx << 8;
                #pragma loop_unroll(1)
                for (int ii = 0; ii < cnt; ++ii) {
                    const int gb = W13T_SLOT(0, hh, ii);
                    const int ub = W13T_SLOT(1, hh, ii);
                    const float xs = w13t_xs[ii];
                    const float64 ga0 = w13t_buf[gb + 0], ga1 = w13t_buf[gb + 1];
                    const float64 ga2 = w13t_buf[gb + 2], ga3 = w13t_buf[gb + 3];
                    const float64 ua0 = w13t_buf[ub + 0], ua1 = w13t_buf[ub + 1];
                    const float64 ua2 = w13t_buf[ub + 2], ua3 = w13t_buf[ub + 3];

                    float64 ys_q[4];
                    float64 amax_v = (float64)0.0f;
                    #pragma loop_unroll(1)
                    for (int q = 0; q < 4; ++q) {
                        const int q64 = col0 + (q << 6);
                        const float64 sg = v_f32_ld_tnsr_b((int5){q64,             eid, 0, 0, 0}, w13_scale, SW_L0CS) * xs;
                        const float64 su = v_f32_ld_tnsr_b((int5){inter_dim + q64, eid, 0, 0, 0}, w13_scale, SW_L0CS) * xs;
                        const float64 gv = w13t_s4_quad(ga0, ga1, ga2, ga3, q, shuf_s4, m1, m2, m3) * sg;
                        const float64 uv = w13t_s4_quad(ua0, ua1, ua2, ua3, q, shuf_s4, m1, m2, m3) * su;
                        const float64 yv = w13t_silu_nolut(gv) * uv;
                        ys_q[q] = yv;
                        amax_v = v_f32_max_b(amax_v, v_f32_abs_b(yv, 0, yv, 1, 0), 0, amax_v, 1, 0);
                    }
                    const float64 amax = v_f32_reduce_nolut_max(amax_v);
                    const float64 scale = (amax + 1e-8f) * inv_fp8_max;
                    const int ti = w13t_ti[ii], ki = w13t_ki[ii];
                    v_f32_st_tnsr_partial((int5){h_idx, ki, ti, 0, 0}, act_scale, scale, 0, 0);
                    const float64 inv_s = w13t_recip_nr3(scale);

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
                    v_f8_st_tnsr((int5){col0, ki, ti, 0, 0}, act_fp8, q8);
                }
            }
        }
    }
}
