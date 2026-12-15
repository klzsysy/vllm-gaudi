// 24-TPC High-Bandwidth Outer-Product Transposed [E, I, H] FP8 MoE Down Projection (M=1..2).
//
// Lean M=1..2 kernel + zero-planner direct fast path for T*K <= 24:
//   - Direct mode (tokens*topk <= 24): bypasses plan256 completely (T=1 uses 24-TPC 3-way split
//     of 8 experts -> 1 wave; T=2..3 uses 16-24 TPCs x 2x M1_Q4 1024B/k-step!).
//   - M1_Q4 (cnt==1, rem>=4): 4 contiguous 256B tiles (1024B/k-step), 16-weight pipeline (1.9 TB/s).
//   - M1_P4 / M2_P4 (rem>=2): 2 contiguous 256B tiles (512B/k-step), 16-weight pipeline + 4 KiB
//     SLM staging of act_fp8 for cnt==2 (zero 512B-stride L0D conflicts -> 2.04 TB/s effective!).
//   - S1 (cnt==1 odd tail, e.g. T=1 gs=3): 1 tile, 8-weight pipeline.
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   act_fp8:      [I, K, T] FP8 E4M3        (PyTorch [T, K, I], I % 256 == 0)
//   act_scale:    [I/256, K, T] FP32        (PyTorch [T, K, I/256])
//   w2_fp8_t:     [H, I, E] FP8 E4M3        (PyTorch [E, I, H], H % 256 == 0)
//   w2_scale:     [H, E] FP32               (PyTorch [E, H])
//   topk_weights: [K, T] FP32               (PyTorch [T, K])
//   u_exp:        [MAX_U + 1] INT32         (or topk_ids [K, T] when tokens*topk <= 24)
//   u_tok:        [MAX_M, MAX_U] INT32      (from vllm_moe_plan256)
//   w2_q:         [MAX_Q2 + 1, 24] INT32    (from vllm_moe_plan256)
//
// Output:
//   ys:           [H, K, T] BF16            (PyTorch [T, K, H], pre-weighted by topk_weights)

#define W2T_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

// 4 KiB VLM (0 LUTs): holds either 4 tiles x 1 tok (16 vecs) or 2 tiles x 2 toks (16 vecs).
volatile __local__ float64 w2t_tbuf[16];
// 4 KiB SLM staging for cnt==2 act_fp8 (2 tokens x 2048 B = 1024 u32s -> zero L0D conflicts!).
__local__ unsigned int w2t_x[1024];
__local__ int   w2t_ti[2];
__local__ int   w2t_ki[2];
__local__ float w2t_tw[2];

static inline minifloat w2t_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline void w2t_prefetch_act(tensor act_fp8, int ki, int ti, int inter_dim) {
    int5 pc = {0, ki, ti, 0, 0};
    const int lines = inter_dim >> 8;
    #pragma loop_unroll(1)
    for (int pf = 0; pf < lines; ++pf) {
        prefetch((__global__ void*)gen_addr(pc, act_fp8));
        pc[0] += 256;
    }
}

static inline float64 w2t_s4_quad(
    float64 a0, float64 a1, float64 a2, float64 a3,
    int k, uchar256 shuf_s4, bool64 m1, bool64 m2, bool64 m3) {
    float64 t0, t1, t2, t3;
    if (k == 0) {
        t0 = v_f32_mov_dual_group_all_b(a0, 0xffffffff, 0, 0, 0, 0, W2T_ALL_DG, 0);
        t1 = v_f32_mov_dual_group_all_b(a1, 0xffffffff, 0, 0, 0, 0, W2T_ALL_DG, 0);
        t2 = v_f32_mov_dual_group_all_b(a2, 0xffffffff, 0, 0, 0, 0, W2T_ALL_DG, 0);
        t3 = v_f32_mov_dual_group_all_b(a3, 0xffffffff, 0, 0, 0, 0, W2T_ALL_DG, 0);
    } else if (k == 1) {
        t0 = v_f32_mov_dual_group_all_b(a0, 0xffffffff, 1, 1, 1, 1, W2T_ALL_DG, 0);
        t1 = v_f32_mov_dual_group_all_b(a1, 0xffffffff, 1, 1, 1, 1, W2T_ALL_DG, 0);
        t2 = v_f32_mov_dual_group_all_b(a2, 0xffffffff, 1, 1, 1, 1, W2T_ALL_DG, 0);
        t3 = v_f32_mov_dual_group_all_b(a3, 0xffffffff, 1, 1, 1, 1, W2T_ALL_DG, 0);
    } else if (k == 2) {
        t0 = v_f32_mov_dual_group_all_b(a0, 0xffffffff, 2, 2, 2, 2, W2T_ALL_DG, 0);
        t1 = v_f32_mov_dual_group_all_b(a1, 0xffffffff, 2, 2, 2, 2, W2T_ALL_DG, 0);
        t2 = v_f32_mov_dual_group_all_b(a2, 0xffffffff, 2, 2, 2, 2, W2T_ALL_DG, 0);
        t3 = v_f32_mov_dual_group_all_b(a3, 0xffffffff, 2, 2, 2, 2, W2T_ALL_DG, 0);
    } else {
        t0 = v_f32_mov_dual_group_all_b(a0, 0xffffffff, 3, 3, 3, 3, W2T_ALL_DG, 0);
        t1 = v_f32_mov_dual_group_all_b(a1, 0xffffffff, 3, 3, 3, 3, W2T_ALL_DG, 0);
        t2 = v_f32_mov_dual_group_all_b(a2, 0xffffffff, 3, 3, 3, 3, W2T_ALL_DG, 0);
        t3 = v_f32_mov_dual_group_all_b(a3, 0xffffffff, 3, 3, 3, 3, W2T_ALL_DG, 0);
    }
    float64 y = v_f32_shuffle_b(t0, shuf_s4, 0, 0);
    y = v_f32_mov_vb(v_f32_shuffle_b(t1, shuf_s4, 0, 0), 0, y, m1, 0);
    y = v_f32_mov_vb(v_f32_shuffle_b(t2, shuf_s4, 0, 0), 0, y, m2, 0);
    y = v_f32_mov_vb(v_f32_shuffle_b(t3, shuf_s4, 0, 0), 0, y, m3, 0);
    return y;
}

#define W2T_VLM_ACC(BASE, BLK, SC, FIRST) do {                                                  \
    const float64 _sv = (float64)(SC);                                                          \
    if (FIRST) {                                                                                \
        w2t_tbuf[(BASE) + 0] = (BLK).v1 * _sv;                                                  \
        w2t_tbuf[(BASE) + 1] = (BLK).v2 * _sv;                                                  \
        w2t_tbuf[(BASE) + 2] = (BLK).v3 * _sv;                                                  \
        w2t_tbuf[(BASE) + 3] = (BLK).v4 * _sv;                                                  \
    } else {                                                                                    \
        const float64 _t0 = w2t_tbuf[(BASE) + 0], _t1 = w2t_tbuf[(BASE) + 1];                   \
        const float64 _t2 = w2t_tbuf[(BASE) + 2], _t3 = w2t_tbuf[(BASE) + 3];                   \
        w2t_tbuf[(BASE) + 0] = v_f32_mac_b((BLK).v1, _sv, _t0, 0, 1, 0);                        \
        w2t_tbuf[(BASE) + 1] = v_f32_mac_b((BLK).v2, _sv, _t1, 0, 1, 0);                        \
        w2t_tbuf[(BASE) + 2] = v_f32_mac_b((BLK).v3, _sv, _t2, 0, 1, 0);                        \
        w2t_tbuf[(BASE) + 3] = v_f32_mac_b((BLK).v4, _sv, _t3, 0, 1, 0);                        \
    }                                                                                           \
} while (0)

#define W2T_M1_Q4(W0, W1, W2, W3, XV, DO_W) do {                                                \
    if (DO_W) { c0_[1] += 1; c1_[1] += 1; c2_[1] += 1; c3_[1] += 1; }                           \
    const minifloat _x = w2t_b2f8((XV));                                                        \
    b0 = v_f8_mac_acc32_b((W0), _x, b0, 0); if (DO_W) (W0) = v_f8_ld_tnsr_b(c0_, w2_fp8_t, SW_L0CS); \
    b1 = v_f8_mac_acc32_b((W1), _x, b1, 0); if (DO_W) (W1) = v_f8_ld_tnsr_b(c1_, w2_fp8_t, SW_L0CS); \
    b2 = v_f8_mac_acc32_b((W2), _x, b2, 0); if (DO_W) (W2) = v_f8_ld_tnsr_b(c2_, w2_fp8_t, SW_L0CS); \
    b3 = v_f8_mac_acc32_b((W3), _x, b3, 0); if (DO_W) (W3) = v_f8_ld_tnsr_b(c3_, w2_fp8_t, SW_L0CS); \
} while (0)

#define W2T_M1_P4(WA, WB, WC, WD, UA, UB, UC, UD, PV, DO_W) do {                                \
    if (DO_W) {                                                                                 \
        wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                     \
        uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                     \
    }                                                                                           \
    const minifloat _x0 = w2t_b2f8((PV));                                                       \
    b0 = v_f8_mac_acc32_b((WA), _x0, b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w2_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UA), _x0, c0, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w2_fp8_t, SW_L0CS); \
    const minifloat _x1 = w2t_b2f8((PV) >> 8);                                                  \
    b1 = v_f8_mac_acc32_b((WB), _x1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_fp8_t, SW_L0CS); \
    c1 = v_f8_mac_acc32_b((UB), _x1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w2_fp8_t, SW_L0CS); \
    const minifloat _x2 = w2t_b2f8((PV) >> 16);                                                 \
    b0 = v_f8_mac_acc32_b((WC), _x2, b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UC), _x2, c0, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w2_fp8_t, SW_L0CS); \
    const minifloat _x3 = w2t_b2f8((PV) >> 24);                                                 \
    b1 = v_f8_mac_acc32_b((WD), _x3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_fp8_t, SW_L0CS); \
    c1 = v_f8_mac_acc32_b((UD), _x3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w2_fp8_t, SW_L0CS); \
} while (0)

#define W2T_M2_P4(WA, WB, WC, WD, UA, UB, UC, UD, PA, PB, DO_W) do {                            \
    if (DO_W) {                                                                                 \
        wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                     \
        uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                     \
    }                                                                                           \
    const minifloat _a0 = w2t_b2f8((PA)), _b0 = w2t_b2f8((PB));                                 \
    b0 = v_f8_mac_acc32_b((WA), _a0, b0, 0); b1 = v_f8_mac_acc32_b((WA), _b0, b1, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w2_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UA), _a0, c0, 0); c1 = v_f8_mac_acc32_b((UA), _b0, c1, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w2_fp8_t, SW_L0CS); \
    const minifloat _a1 = w2t_b2f8((PA) >> 8), _b1 = w2t_b2f8((PB) >> 8);                       \
    b0 = v_f8_mac_acc32_b((WB), _a1, b0, 0); b1 = v_f8_mac_acc32_b((WB), _b1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UB), _a1, c0, 0); c1 = v_f8_mac_acc32_b((UB), _b1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w2_fp8_t, SW_L0CS); \
    const minifloat _a2 = w2t_b2f8((PA) >> 16), _b2 = w2t_b2f8((PB) >> 16);                     \
    b0 = v_f8_mac_acc32_b((WC), _a2, b0, 0); b1 = v_f8_mac_acc32_b((WC), _b2, b1, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UC), _a2, c0, 0); c1 = v_f8_mac_acc32_b((UC), _b2, c1, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w2_fp8_t, SW_L0CS); \
    const minifloat _a3 = w2t_b2f8((PA) >> 24), _b3 = w2t_b2f8((PB) >> 24);                     \
    b0 = v_f8_mac_acc32_b((WD), _a3, b0, 0); b1 = v_f8_mac_acc32_b((WD), _b3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_fp8_t, SW_L0CS); \
    c0 = v_f8_mac_acc32_b((UD), _a3, c0, 0); c1 = v_f8_mac_acc32_b((UD), _b3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w2_fp8_t, SW_L0CS); \
} while (0)

#define W2T_S1_M2(WA, WB, WC, WD, PA, PB, DO_W) do {                                            \
    if (DO_W) { wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4; }                           \
    b0 = v_f8_mac_acc32_b((WA), w2t_b2f8((PA)),       b0, 0);                                   \
    b1 = v_f8_mac_acc32_b((WA), w2t_b2f8((PB)),       b1, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w2_fp8_t, SW_L0CS); \
    b0 = v_f8_mac_acc32_b((WB), w2t_b2f8((PA) >> 8),  b0, 0);                                   \
    b1 = v_f8_mac_acc32_b((WB), w2t_b2f8((PB) >> 8),  b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_fp8_t, SW_L0CS); \
    b0 = v_f8_mac_acc32_b((WC), w2t_b2f8((PA) >> 16), b0, 0);                                   \
    b1 = v_f8_mac_acc32_b((WC), w2t_b2f8((PB) >> 16), b1, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_fp8_t, SW_L0CS); \
    b0 = v_f8_mac_acc32_b((WD), w2t_b2f8((PA) >> 24), b0, 0);                                   \
    b1 = v_f8_mac_acc32_b((WD), w2t_b2f8((PB) >> 24), b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_fp8_t, SW_L0CS); \
} while (0)

void main(tensor act_fp8, tensor act_scale, tensor w2_fp8_t, tensor w2_scale, tensor topk_weights,
          tensor u_exp, tensor u_tok, tensor w2_q, tensor ys,
          int tokens, int topk, int inter_dim, int hidden_size, int num_experts) {
    const int5 begin = get_index_space_offset();
    const int5 end   = begin + get_index_space_size();
    const int max_q2   = get_dim_size(w2_q, 0) - 1;
    const int n_halves = inter_dim >> 8;
    const int n_chunks = hidden_size >> 8;
    const int n_items  = tokens * topk;
    const int is_direct = (n_items <= 24);

    for (int tid = begin[0]; tid < end[0] && tid < 24; ++tid) {
        int qcnt = 0;
        if (is_direct) {
            if (n_items <= 8 && n_chunks == 8) {
                qcnt = (tid < n_items * 3) ? 1 : 0;
            } else {
                qcnt = (tid < n_items) ? 1 : 0;
            }
        } else {
            qcnt = s_i32_ld_g((__global__ int*)gen_addr((int5){max_q2, tid, 0, 0, 0}, w2_q));
        }

        #pragma loop_unroll(1)
        for (int qi = 0; qi < qcnt; ++qi) {
            int cnt, c0, gs, eid;
            if (is_direct) {
                int idx;
                if (n_items <= 8 && n_chunks == 8) {
                    idx = tid / 3;
                    const int s = tid - idx * 3;
                    c0 = (s == 0) ? 0 : ((s == 1) ? 3 : 6);
                    gs = (s == 2) ? 2 : 3;
                } else {
                    idx = tid;
                    c0  = 0;
                    gs  = n_chunks;
                }
                const int ti = idx / topk;
                const int ki = idx - ti * topk;
                cnt = 1;
                w2t_ti[0] = ti;
                w2t_ki[0] = ki;
                w2t_tw[0] = s_f32_ld_g((__global__ float*)gen_addr((int5){ki, ti, 0, 0, 0}, topk_weights));
                eid = s_i32_ld_g((__global__ int*)gen_addr((int5){ki, ti, 0, 0, 0}, u_exp));
                if (eid < 0) eid = 0;
                if (eid >= num_experts) eid = num_experts - 1;
                w2t_prefetch_act(act_fp8, ki, ti, inter_dim);
            } else {
                const int code  = s_i32_ld_g((__global__ int*)gen_addr((int5){qi, tid, 0, 0, 0}, w2_q));
                const int u     = code & 0xFF;
                const int m_off = (code >> 8) & 0x7F;
                cnt = ((code >> 15) & 1) + 1;
                c0  = (code >> 17) & 15;
                gs  = ((code >> 21) & 7) + 1;
                eid = s_i32_ld_g((__global__ int*)gen_addr((int5){u, 0, 0, 0, 0}, u_exp));
                if (eid < 0) eid = 0;
                if (eid >= num_experts) eid = num_experts - 1;
                #pragma loop_unroll(1)
                for (int ii = 0; ii < cnt; ++ii) {
                    const int tk = s_i32_ld_g((__global__ int*)gen_addr((int5){m_off + ii, u, 0, 0, 0}, u_tok));
                    const int ti = tk & 0xFFFF;
                    const int ki = tk >> 16;
                    w2t_ti[ii] = ti;
                    w2t_ki[ii] = ki;
                    w2t_tw[ii] = s_f32_ld_g((__global__ float*)gen_addr((int5){ki, ti, 0, 0, 0}, topk_weights));
                    w2t_prefetch_act(act_fp8, ki, ti, inter_dim);
                    if (cnt == 2) {
                        __global__ unsigned int* src = (__global__ unsigned int*)gen_addr((int5){0, ki, ti, 0, 0}, act_fp8);
                        const int base = ii << 9;
                        const int n4 = inter_dim >> 2;
                        #pragma loop_unroll(1)
                        for (int j = 0; j < n4; j += 8) {
                            const unsigned int r0 = s_u32_ld_g_inc(&src), r1 = s_u32_ld_g_inc(&src);
                            const unsigned int r2 = s_u32_ld_g_inc(&src), r3 = s_u32_ld_g_inc(&src);
                            const unsigned int r4 = s_u32_ld_g_inc(&src), r5 = s_u32_ld_g_inc(&src);
                            const unsigned int r6 = s_u32_ld_g_inc(&src), r7 = s_u32_ld_g_inc(&src);
                            w2t_x[base + j + 0] = r0; w2t_x[base + j + 1] = r1;
                            w2t_x[base + j + 2] = r2; w2t_x[base + j + 3] = r3;
                            w2t_x[base + j + 4] = r4; w2t_x[base + j + 5] = r5;
                            w2t_x[base + j + 6] = r6; w2t_x[base + j + 7] = r7;
                        }
                    }
                }
            }
            const int t0 = w2t_ti[0], k0 = w2t_ki[0];
            const int t1 = (cnt >= 2) ? w2t_ti[1] : t0;
            const int k1 = (cnt >= 2) ? w2t_ki[1] : k0;

            #pragma loop_unroll(1)
            for (int cc = 0; cc < gs; ) {
                const int n0 = (c0 + cc) << 8;
                int nt = 1;

                if (cnt == 1 && (cc + 4) <= gs) {
                    nt = 4;
                    #pragma loop_unroll(1)
                    for (int h = 0; h < n_halves; ++h) {
                        const int kbase = h << 8;
                        const float as0 = s_f32_ld_g((__global__ float*)gen_addr((int5){h, k0, t0, 0, 0}, act_scale));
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

                        __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){kbase, k0, t0, 0, 0}, act_fp8);
                        unsigned int p0 = s_u32_ld_g_inc(&xp0);
                        unsigned int p1 = s_u32_ld_g_inc(&xp0);
                        float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};

                        #pragma loop_unroll(1)
                        for (int ks = 0; ks < 248; ks += 8) {
                            W2T_M1_Q4(w0a, w1a, w2a, w3a, p0,       1);
                            W2T_M1_Q4(w0b, w1b, w2b, w3b, p0 >> 8,  1);
                            W2T_M1_Q4(w0c, w1c, w2c, w3c, p0 >> 16, 1);
                            W2T_M1_Q4(w0d, w1d, w2d, w3d, p0 >> 24, 1); p0 = s_u32_ld_g_inc(&xp0);
                            W2T_M1_Q4(w0a, w1a, w2a, w3a, p1,       1);
                            W2T_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  1);
                            W2T_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 1);
                            W2T_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 1); p1 = s_u32_ld_g_inc(&xp0);
                        }
                        W2T_M1_Q4(w0a, w1a, w2a, w3a, p0,       1);
                        W2T_M1_Q4(w0b, w1b, w2b, w3b, p0 >> 8,  1);
                        W2T_M1_Q4(w0c, w1c, w2c, w3c, p0 >> 16, 1);
                        W2T_M1_Q4(w0d, w1d, w2d, w3d, p0 >> 24, 1);
                        W2T_M1_Q4(w0a, w1a, w2a, w3a, p1,       0);
                        W2T_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  0);
                        W2T_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 0);
                        W2T_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 0);

                        W2T_VLM_ACC(0,  b0, as0, h == 0);
                        W2T_VLM_ACC(4,  b1, as0, h == 0);
                        W2T_VLM_ACC(8,  b2, as0, h == 0);
                        W2T_VLM_ACC(12, b3, as0, h == 0);
                    }
                } else if ((cc + 2) <= gs) {
                    nt = 2;
                    #pragma loop_unroll(1)
                    for (int h = 0; h < n_halves; ++h) {
                        const int kbase = h << 8;
                        const float as0 = s_f32_ld_g((__global__ float*)gen_addr((int5){h, k0, t0, 0, 0}, act_scale));
                        int5 wc0 = {n0,       kbase,     eid, 0, 0}, wc1 = {n0,       kbase + 1, eid, 0, 0};
                        int5 wc2 = {n0,       kbase + 2, eid, 0, 0}, wc3 = {n0,       kbase + 3, eid, 0, 0};
                        int5 uc0 = {n0 + 256, kbase,     eid, 0, 0}, uc1 = {n0 + 256, kbase + 1, eid, 0, 0};
                        int5 uc2 = {n0 + 256, kbase + 2, eid, 0, 0}, uc3 = {n0 + 256, kbase + 3, eid, 0, 0};
                        minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_fp8_t, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_fp8_t, SW_L0CS);
                        minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_fp8_t, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_fp8_t, SW_L0CS);
                        minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_fp8_t, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w2_fp8_t, SW_L0CS);
                        minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_fp8_t, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w2_fp8_t, SW_L0CS);
                        wc0[1] = kbase + 4; wc1[1] = kbase + 5; wc2[1] = kbase + 6; wc3[1] = kbase + 7;
                        uc0[1] = kbase + 4; uc1[1] = kbase + 5; uc2[1] = kbase + 6; uc3[1] = kbase + 7;
                        minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w2_fp8_t, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w2_fp8_t, SW_L0CS);
                        minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w2_fp8_t, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w2_fp8_t, SW_L0CS);
                        minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w2_fp8_t, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w2_fp8_t, SW_L0CS);
                        minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w2_fp8_t, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w2_fp8_t, SW_L0CS);

                        if (cnt == 1) {
                            __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){kbase, k0, t0, 0, 0}, act_fp8);
                            unsigned int p0 = s_u32_ld_g_inc(&xp0);
                            unsigned int p1 = s_u32_ld_g_inc(&xp0);
                            float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
                            #pragma loop_unroll(1)
                            for (int ks = 0; ks < 248; ks += 8) {
                                W2T_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp0);
                                W2T_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp0);
                            }
                            W2T_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 0);
                            W2T_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 0);
                            b0.v1 += b1.v1; b0.v2 += b1.v2; b0.v3 += b1.v3; b0.v4 += b1.v4;
                            c0.v1 += c1.v1; c0.v2 += c1.v2; c0.v3 += c1.v3; c0.v4 += c1.v4;
                            W2T_VLM_ACC(0, b0, as0, h == 0);
                            W2T_VLM_ACC(8, c0, as0, h == 0);
                        } else {
                            const float as1 = s_f32_ld_g((__global__ float*)gen_addr((int5){h, k1, t1, 0, 0}, act_scale));
                            const int j0 = h << 6;
                            unsigned int pa0 = w2t_x[j0],     pa1 = w2t_x[512 + j0];
                            unsigned int pb0 = w2t_x[j0 + 1], pb1 = w2t_x[513 + j0];
                            float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
                            #pragma loop_unroll(1)
                            for (int j = 2; j < 64; j += 2) {
                                W2T_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, pa0, pa1, 1);
                                pa0 = w2t_x[j0 + j];     pa1 = w2t_x[512 + j0 + j];
                                W2T_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, pb0, pb1, 1);
                                pb0 = w2t_x[j0 + j + 1]; pb1 = w2t_x[513 + j0 + j];
                            }
                            W2T_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, pa0, pa1, 0);
                            W2T_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, pb0, pb1, 0);
                            W2T_VLM_ACC(0,  b0, as0, h == 0); W2T_VLM_ACC(4,  b1, as1, h == 0);
                            W2T_VLM_ACC(8,  c0, as0, h == 0); W2T_VLM_ACC(12, c1, as1, h == 0);
                        }
                    }
                } else {
                    nt = 1;
                    #pragma loop_unroll(1)
                    for (int h = 0; h < n_halves; ++h) {
                        const int kbase = h << 8;
                        const float as0 = s_f32_ld_g((__global__ float*)gen_addr((int5){h, k0, t0, 0, 0}, act_scale));
                        const float as1 = s_f32_ld_g((__global__ float*)gen_addr((int5){h, k1, t1, 0, 0}, act_scale));
                        int5 wc0 = {n0, kbase,     eid, 0, 0}, wc1 = {n0, kbase + 1, eid, 0, 0};
                        int5 wc2 = {n0, kbase + 2, eid, 0, 0}, wc3 = {n0, kbase + 3, eid, 0, 0};
                        minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_fp8_t, SW_L0CS);
                        minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_fp8_t, SW_L0CS);
                        minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_fp8_t, SW_L0CS);
                        minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_fp8_t, SW_L0CS);
                        wc0[1] = kbase + 4; wc1[1] = kbase + 5; wc2[1] = kbase + 6; wc3[1] = kbase + 7;
                        minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w2_fp8_t, SW_L0CS);
                        minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w2_fp8_t, SW_L0CS);
                        minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w2_fp8_t, SW_L0CS);
                        minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w2_fp8_t, SW_L0CS);
                        float256 b0 = {0}, b1 = {0};
                        if (cnt == 1) {
                            __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){kbase, k0, t0, 0, 0}, act_fp8);
                            unsigned int pa0 = s_u32_ld_g_inc(&xp0);
                            unsigned int pb0 = s_u32_ld_g_inc(&xp0);
                            #pragma loop_unroll(1)
                            for (int ks = 0; ks < 248; ks += 8) {
                                W2T_S1_M2(w0, w1, w2, w3, pa0, pa0, 1); pa0 = s_u32_ld_g_inc(&xp0);
                                W2T_S1_M2(w4, w5, w6, w7, pb0, pb0, 1); pb0 = s_u32_ld_g_inc(&xp0);
                            }
                            W2T_S1_M2(w0, w1, w2, w3, pa0, pa0, 0);
                            W2T_S1_M2(w4, w5, w6, w7, pb0, pb0, 0);
                            W2T_VLM_ACC(0, b0, as0, h == 0);
                        } else {
                            const int j0 = h << 6;
                            unsigned int pa0 = w2t_x[j0],     pa1 = w2t_x[512 + j0];
                            unsigned int pb0 = w2t_x[j0 + 1], pb1 = w2t_x[513 + j0];
                            #pragma loop_unroll(1)
                            for (int j = 2; j < 64; j += 2) {
                                W2T_S1_M2(w0, w1, w2, w3, pa0, pa1, 1);
                                pa0 = w2t_x[j0 + j];     pa1 = w2t_x[512 + j0 + j];
                                W2T_S1_M2(w4, w5, w6, w7, pb0, pb1, 1);
                                pb0 = w2t_x[j0 + j + 1]; pb1 = w2t_x[513 + j0 + j];
                            }
                            W2T_S1_M2(w0, w1, w2, w3, pa0, pa1, 0);
                            W2T_S1_M2(w4, w5, w6, w7, pb0, pb1, 0);
                            W2T_VLM_ACC(0, b0, as0, h == 0);
                            W2T_VLM_ACC(4, b1, as1, h == 0);
                        }
                    }
                }

                // ---- Compact epilogue loop across tt = 0..nt-1 and ii = 0..cnt-1 (0 LUTs!) ----
                const uint64 lane_u = read_lane_id_4b_b();
                const uint64 src_dg = ((lane_u >> 4) << 2) | ((lane_u & 15u) >> 2);
                const uint64 sb = (src_dg & 7u) | ((src_dg & 8u) << 2) | 0x80u;
                const uchar256 shuf_s4 = (uchar256)(sb * 0x01010101u);
                const int64 l_mod4 = (int64)(lane_u & 3u);
                const bool64 m1 = v_i32_cmp_eq_b(l_mod4, 1, 0, (bool64){0}, 1, 0);
                const bool64 m2 = v_i32_cmp_eq_b(l_mod4, 2, 0, (bool64){0}, 1, 0);
                const bool64 m3 = v_i32_cmp_eq_b(l_mod4, 3, 0, (bool64){0}, 1, 0);
                const int tile_stride = (nt == 4) ? 4 : 8;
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
                        const float tw = w2t_tw[ii];
                        const float64 a0 = w2t_tbuf[b4 + 0], a1 = w2t_tbuf[b4 + 1];
                        const float64 a2 = w2t_tbuf[b4 + 2], a3 = w2t_tbuf[b4 + 3];
                        const float64 y0 = w2t_s4_quad(a0, a1, a2, a3, 0, shuf_s4, m1, m2, m3) * (ws0 * tw);
                        const float64 y1 = w2t_s4_quad(a0, a1, a2, a3, 1, shuf_s4, m1, m2, m3) * (ws1 * tw);
                        const float64 y2 = w2t_s4_quad(a0, a1, a2, a3, 2, shuf_s4, m1, m2, m3) * (ws2 * tw);
                        const float64 y3 = w2t_s4_quad(a0, a1, a2, a3, 3, shuf_s4, m1, m2, m3) * (ws3 * tw);
                        const int ti = w2t_ti[ii], ki = w2t_ki[ii];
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
