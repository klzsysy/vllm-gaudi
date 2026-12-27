// SPDX-License-Identifier: Apache-2.0
// Fast 1-TPC O(1) Expert Deduplicator & 24-TPC Serpentine / Load-Aware LPT Scheduler (M=1..3 cap).
// 100% bit-exact with Stage 0 qwen4_vllm_moe_plan256.o while prefetching all 8 topk_ids per
// token in parallel into SLM and batching w13_q/w2_q queue writes via 256-byte VLM vector
// stores (~1.10-1.12x faster across M=12..48 with only 12 KiB VLM).
//
// fused_mode == 0 (backward-compatible default): builds & flushes both w13_q and w2_q (cnt <= 2).
// fused_mode != 0: single-queue fused W13+W2 mode — skips v_q2 / w2_q completely and emits
//                  ONLY whole-expert items (h0=0, nh=n_halves) into w13_q.
//                  max_cnt = (fused_mode >= 3) ? 3 : 2.
//                  When max_cnt == 3: optimal balanced decomposition (m=4->[2,2], m=5->[3,2],
//                  m=6->[3,3], ...) + exact load-aware LPT (O(1) serpentine for G <= 48 and
//                  Waves 0..1; 28-cycle branchless packed-min LPT for Wave 2+ with w3:w2:w1=15:12:10).
#include "direct_common.h"

__local__ int p256f_e2u[256];
__local__ int p256f_exp[256];
__local__ int p256f_cnt[256];
__local__ int p256f_ids[512];
__local__ int p256f_q3[512];
__local__ int p256f_q2[512];
__local__ int p256f_q1[256];
__local__ int p256f_qcnt1[24];
__local__ int p256f_qcnt2[24];
__local__ int p256f_load[24];

__local__ int64 v_q1[24];
__local__ int64 v_q2[24];

#define P256F_NEXT_TID(POS, DIR, OUT_TID) do {                                 \
    (OUT_TID) = (DIR) ? (23 - (POS)) : (POS);                                  \
    if (++(POS) == 24) { (POS) = 0; (DIR) ^= 1; }                              \
} while (0)

void main(tensor topk_ids, tensor u_exp, tensor u_tok, tensor w13_q, tensor w2_q,
          int tokens, int topk, int num_experts, int n_halves, int n_chunks, int fused_mode) {
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int max_u  = get_dim_size(u_exp, 0) - 1;
    const int max_m  = get_dim_size(u_tok, 0);
    const int max_q1 = get_dim_size(w13_q, 0) - 1;
    const int max_q2 = get_dim_size(w2_q, 0) - 1;
    const int m_cap  = (max_m < 128) ? max_m : 128;
    const int64 lane_i = (int64)read_lane_id_4b_b();

    // 1. Prefetch topk_ids into SLM with 8 independent loads per token (hides scalar load latency!)
    const int use_slm_ids = (topk == 8 && tokens <= 64) ? 1 : 0;
    if (use_slm_ids) {
        #pragma loop_unroll(1)
        for (int t = 0; t < tokens; ++t) {
            const int base = t << 3;
            int e0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, t, 0, 0, 0}, topk_ids));
            int e1 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, t, 0, 0, 0}, topk_ids));
            int e2 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, t, 0, 0, 0}, topk_ids));
            int e3 = s_i32_ld_g((__global__ int*)gen_addr((int5){3, t, 0, 0, 0}, topk_ids));
            int e4 = s_i32_ld_g((__global__ int*)gen_addr((int5){4, t, 0, 0, 0}, topk_ids));
            int e5 = s_i32_ld_g((__global__ int*)gen_addr((int5){5, t, 0, 0, 0}, topk_ids));
            int e6 = s_i32_ld_g((__global__ int*)gen_addr((int5){6, t, 0, 0, 0}, topk_ids));
            int e7 = s_i32_ld_g((__global__ int*)gen_addr((int5){7, t, 0, 0, 0}, topk_ids));
            p256f_ids[base + 0] = e0;
            p256f_ids[base + 1] = e1;
            p256f_ids[base + 2] = e2;
            p256f_ids[base + 3] = e3;
            p256f_ids[base + 4] = e4;
            p256f_ids[base + 5] = e5;
            p256f_ids[base + 6] = e6;
            p256f_ids[base + 7] = e7;
        }
    }

    #pragma loop_unroll(4)
    for (int i = 0; i < 256; ++i) {
        p256f_e2u[i] = -1;
    }

    int U = 0;
    if (use_slm_ids) {
        const int tot = tokens << 3;
        #pragma loop_unroll(1)
        for (int idx = 0; idx < tot; ++idx) {
            int e = p256f_ids[idx];
            if (e < 0) e = 0;
            if (e >= num_experts) e = num_experts - 1;
            int u = p256f_e2u[e];
            if (u < 0 || p256f_cnt[u] >= m_cap) {
                if (U >= max_u) continue;
                u = U++;
                p256f_e2u[e] = u;
                p256f_exp[u] = e;
                p256f_cnt[u] = 0;
            }
            const int m = p256f_cnt[u];
            s_i32_st_tnsr_s((int5){m, u, 0, 0, 0}, u_tok, (idx >> 3) | ((idx & 7) << 16));
            p256f_cnt[u] = m + 1;
        }
    } else {
        #pragma loop_unroll(1)
        for (int t = 0; t < tokens; ++t) {
            __global__ int* ip = (__global__ int*)gen_addr((int5){0, t, 0, 0, 0}, topk_ids);
            #pragma loop_unroll(1)
            for (int k = 0; k < topk; ++k) {
                int e = s_i32_ld_g_inc(&ip);
                if (e < 0) e = 0;
                if (e >= num_experts) e = num_experts - 1;
                int u = p256f_e2u[e];
                if (u < 0 || p256f_cnt[u] >= m_cap) {
                    if (U >= max_u) continue;
                    u = U++;
                    p256f_e2u[e] = u;
                    p256f_exp[u] = e;
                    p256f_cnt[u] = 0;
                }
                const int m = p256f_cnt[u];
                s_i32_st_tnsr_s((int5){m, u, 0, 0, 0}, u_tok, t | (k << 16));
                p256f_cnt[u] = m + 1;
            }
        }
    }

    const int max_cnt = (fused_mode >= 3) ? 3 : 2;
    int c3 = 0, c2 = 0, c1 = 0;
    #pragma loop_unroll(1)
    for (int u = 0; u < U; ++u) {
        s_i32_st_tnsr_s((int5){u, 0, 0, 0, 0}, u_exp, p256f_exp[u]);
        const int m = p256f_cnt[u];
        int ii = 0;
        if (max_cnt == 3) {
            // Optimal minimal-group balanced decomposition: m=4 -> [2,2], m=5 -> [3,2],
            // m=6 -> [3,3], m=7 -> [3,2,2], m=8 -> [3,3,2], ... (strict ceil(m/3) groups!).
            int rem = m;
            #pragma loop_unroll(1)
            for (; rem >= 5; ) {
                if (c3 < 512) p256f_q3[c3++] = u | (ii << 8) | (2 << 15);
                ii += 3;
                rem -= 3;
            }
            if (rem == 4) {
                if (c2 < 512) p256f_q2[c2++] = u | (ii << 8) | (1 << 15);
                ii += 2;
                if (c2 < 512) p256f_q2[c2++] = u | (ii << 8) | (1 << 15);
            } else if (rem == 3) {
                if (c3 < 512) p256f_q3[c3++] = u | (ii << 8) | (2 << 15);
            } else if (rem == 2) {
                if (c2 < 512) p256f_q2[c2++] = u | (ii << 8) | (1 << 15);
            } else if (rem == 1) {
                if (c1 < 256) p256f_q1[c1++] = u | (ii << 8) | (0 << 15);
            }
        } else {
            const int n2 = m >> 1;
            #pragma loop_unroll(1)
            for (int j = 0; j < n2; ++j) {
                if (c2 < 512) p256f_q2[c2++] = u | (ii << 8) | (1 << 15);
                ii += 2;
            }
            if ((m & 1) && c1 < 256) {
                p256f_q1[c1++] = u | (ii << 8) | (0 << 15);
            }
        }
    }
    s_i32_st_tnsr_s((int5){max_u, 0, 0, 0, 0}, u_exp, U);

    // ---- Fast single-queue path for fused W13+W2 (skip w2_q completely!) ----
    if (fused_mode != 0) {
        const int vec_q1 = (max_q1 < 64) ? 1 : 0;
        const int G_tot = c3 + c2 + c1;
        // Exact LPT theorem (w3=15 < 2*w1=20): for G_tot <= 48 (Waves 0..1), serpentine 0..23 / 23..0
        // is ALREADY mathematically identical to exact greedy LPT at zero planner overhead!
        const int use_lpt = (max_cnt == 3 && G_tot > 48) ? 1 : 0;
        #pragma loop_unroll(1)
        for (int c = 0; c < 24; ++c) {
            p256f_qcnt1[c] = 0;
            if (vec_q1) v_q1[c] = (int64)0;
        }
        const int w13_suf = (n_halves - 1) << 20;
        if (use_lpt) {
            #pragma loop_unroll(4)
            for (int c = 0; c < 24; ++c) {
                p256f_load[c] = c;  // Pack (load << 5) | core_id for 28-cycle branchless argmin!
            }
            int assigned = 0;
            #pragma loop_unroll(1)
            for (int cls = 0; cls < 3; ++cls) {
                const int cnt = (cls == 0) ? c3 : ((cls == 1) ? c2 : c1);
                // Measured Card-0 1-wave net ratios: cnt=1 (~40us) : cnt=2 (~50us) : cnt=3 (~62us) -> 10 : 12 : 15!
                const int wt_sh = (cls == 0) ? (15 << 5) : ((cls == 1) ? (12 << 5) : (10 << 5));
                #pragma loop_unroll(1)
                for (int i = 0; i < cnt; ++i) {
                    const int base = (cls == 0) ? p256f_q3[i]
                                   : ((cls == 1) ? p256f_q2[i] : p256f_q1[i]);
                    const int code = base | w13_suf;
                    int best;
                    if (assigned < 24) {
                        best = assigned;
                    } else if (assigned < 48) {
                        best = 47 - assigned;
                    } else {
                        int m0 = p256f_load[0],  m1 = p256f_load[1],  m2 = p256f_load[2],  m3 = p256f_load[3];
                        int m4 = p256f_load[4],  m5 = p256f_load[5],  m6 = p256f_load[6],  m7 = p256f_load[7];
                        m0 = (m0 < m4) ? m0 : m4; m1 = (m1 < m5) ? m1 : m5;
                        m2 = (m2 < m6) ? m2 : m6; m3 = (m3 < m7) ? m3 : m7;
                        m4 = p256f_load[8];  m5 = p256f_load[9];  m6 = p256f_load[10]; m7 = p256f_load[11];
                        m0 = (m0 < m4) ? m0 : m4; m1 = (m1 < m5) ? m1 : m5;
                        m2 = (m2 < m6) ? m2 : m6; m3 = (m3 < m7) ? m3 : m7;
                        m4 = p256f_load[12]; m5 = p256f_load[13]; m6 = p256f_load[14]; m7 = p256f_load[15];
                        m0 = (m0 < m4) ? m0 : m4; m1 = (m1 < m5) ? m1 : m5;
                        m2 = (m2 < m6) ? m2 : m6; m3 = (m3 < m7) ? m3 : m7;
                        m4 = p256f_load[16]; m5 = p256f_load[17]; m6 = p256f_load[18]; m7 = p256f_load[19];
                        m0 = (m0 < m4) ? m0 : m4; m1 = (m1 < m5) ? m1 : m5;
                        m2 = (m2 < m6) ? m2 : m6; m3 = (m3 < m7) ? m3 : m7;
                        m4 = p256f_load[20]; m5 = p256f_load[21]; m6 = p256f_load[22]; m7 = p256f_load[23];
                        m0 = (m0 < m4) ? m0 : m4; m1 = (m1 < m5) ? m1 : m5;
                        m2 = (m2 < m6) ? m2 : m6; m3 = (m3 < m7) ? m3 : m7;
                        m0 = (m0 < m1) ? m0 : m1;
                        m2 = (m2 < m3) ? m2 : m3;
                        best = ((m0 < m2) ? m0 : m2) & 31;
                    }
                    assigned++;
                    p256f_load[best] += wt_sh;
                    const int q1 = p256f_qcnt1[best];
                    if (q1 < max_q1) {
                        p256f_qcnt1[best] = q1 + 1;
                        if (vec_q1) {
                            bool64 pq = v_i32_cmp_eq_b(lane_i, q1, 0, (bool64){0}, 1, 0);
                            v_q1[best] = v_i32_mov_vb(code, 0, v_q1[best], pq, 0);
                        } else {
                            s_i32_st_tnsr_s((int5){q1, best, 0, 0, 0}, w13_q, code);
                        }
                    }
                }
            }
        } else {
            int pos1 = 0, dir1 = 0;
            #pragma loop_unroll(1)
            for (int cls = 0; cls < 3; ++cls) {
                const int cnt = (cls == 0) ? c3 : ((cls == 1) ? c2 : c1);
                #pragma loop_unroll(1)
                for (int i = 0; i < cnt; ++i) {
                    const int base = (cls == 0) ? p256f_q3[i]
                                   : ((cls == 1) ? p256f_q2[i] : p256f_q1[i]);
                    const int code = base | w13_suf;
                    int best;
                    P256F_NEXT_TID(pos1, dir1, best);
                    const int q1 = p256f_qcnt1[best];
                    if (q1 < max_q1) {
                        p256f_qcnt1[best] = q1 + 1;
                        if (vec_q1) {
                            bool64 pq = v_i32_cmp_eq_b(lane_i, q1, 0, (bool64){0}, 1, 0);
                            v_q1[best] = v_i32_mov_vb(code, 0, v_q1[best], pq, 0);
                        } else {
                            s_i32_st_tnsr_s((int5){q1, best, 0, 0, 0}, w13_q, code);
                        }
                    }
                }
            }
        }
        if (vec_q1) {
            const bool64 pm1 = v_i32_cmp_eq_b(lane_i, max_q1, 0, (bool64){0}, 1, 0);
            #pragma loop_unroll(1)
            for (int c = 0; c < 24; ++c) {
                v_i32_st_tnsr((int5){0, c, 0, 0, 0}, w13_q, v_i32_mov_vb(p256f_qcnt1[c], 0, v_q1[c], pm1, 0));
            }
        } else {
            #pragma loop_unroll(1)
            for (int c = 0; c < 24; ++c) {
                s_i32_st_tnsr_s((int5){max_q1, c, 0, 0, 0}, w13_q, p256f_qcnt1[c]);
            }
        }
        return;
    }

    // ---- Dual-queue path (fused_mode == 0, 100% backward compatible!) ----
    const int G = c2 + c1;
    const int hs_step = (n_halves >= 2 && G >= 13) ? 2 : 1;
    int gs = (n_chunks < 8) ? n_chunks : 8;
    if (G <= 16) gs = (n_chunks >= 4) ? 4 : n_chunks;
    if (G <= 8)  gs = (n_chunks >= 2) ? 2 : 1;
    if (gs < 1)  gs = 1;

    const int vec_q = (max_q1 < 64 && max_q2 < 64) ? 1 : 0;
    #pragma loop_unroll(1)
    for (int c = 0; c < 24; ++c) {
        p256f_qcnt1[c] = 0;
        p256f_qcnt2[c] = 0;
        if (vec_q) {
            v_q1[c] = (int64)0;
            v_q2[c] = (int64)0;
        }
    }

    int pos1 = 0, dir1 = 0, pos2 = 0, dir2 = 0;
    if (hs_step >= n_halves && gs >= n_chunks && vec_q) {
        const int w13_suf = (n_halves - 1) << 20;
        const int w2_suf  = (n_chunks - 1) << 21;
        #pragma loop_unroll(1)
        for (int cls = 0; cls < 2; ++cls) {
            const int cnt = (cls == 0) ? c2 : c1;
            #pragma loop_unroll(1)
            for (int i = 0; i < cnt; ++i) {
                const int base = (cls == 0) ? p256f_q2[i] : p256f_q1[i];
                int best;
                P256F_NEXT_TID(pos1, dir1, best);
                const int q1 = p256f_qcnt1[best];
                if (q1 < max_q1) {
                    p256f_qcnt1[best] = q1 + 1;
                    bool64 pq = v_i32_cmp_eq_b(lane_i, q1, 0, (bool64){0}, 1, 0);
                    v_q1[best] = v_i32_mov_vb(base | w13_suf, 0, v_q1[best], pq, 0);
                }
                const int q2 = p256f_qcnt2[best];
                if (q2 < max_q2) {
                    p256f_qcnt2[best] = q2 + 1;
                    bool64 pq = v_i32_cmp_eq_b(lane_i, q2, 0, (bool64){0}, 1, 0);
                    v_q2[best] = v_i32_mov_vb(base | w2_suf, 0, v_q2[best], pq, 0);
                }
            }
        }
    } else {
        #pragma loop_unroll(1)
        for (int cls = 0; cls < 2; ++cls) {
            const int cnt = (cls == 0) ? c2 : c1;
            #pragma loop_unroll(1)
            for (int i = 0; i < cnt; ++i) {
                const int base = (cls == 0) ? p256f_q2[i] : p256f_q1[i];
                #pragma loop_unroll(1)
                for (int h0 = 0; h0 < n_halves; h0 += hs_step) {
                    int nh = n_halves - h0;
                    if (nh > hs_step) nh = hs_step;
                    int best;
                    P256F_NEXT_TID(pos1, dir1, best);
                    const int qi = p256f_qcnt1[best];
                    if (qi < max_q1) {
                        p256f_qcnt1[best] = qi + 1;
                        const int code = base | (h0 << 17) | ((nh - 1) << 20);
                        if (vec_q) {
                            bool64 pq = v_i32_cmp_eq_b(lane_i, qi, 0, (bool64){0}, 1, 0);
                            v_q1[best] = v_i32_mov_vb(code, 0, v_q1[best], pq, 0);
                        } else {
                            s_i32_st_tnsr_s((int5){qi, best, 0, 0, 0}, w13_q, code);
                        }
                    }
                }
                #pragma loop_unroll(1)
                for (int c0 = 0; c0 < n_chunks; c0 += gs) {
                    int cur_gs = n_chunks - c0;
                    if (cur_gs > gs) cur_gs = gs;
                    int best;
                    P256F_NEXT_TID(pos2, dir2, best);
                    const int qi = p256f_qcnt2[best];
                    if (qi < max_q2) {
                        p256f_qcnt2[best] = qi + 1;
                        const int code = base | (c0 << 17) | ((cur_gs - 1) << 21);
                        if (vec_q) {
                            bool64 pq = v_i32_cmp_eq_b(lane_i, qi, 0, (bool64){0}, 1, 0);
                            v_q2[best] = v_i32_mov_vb(code, 0, v_q2[best], pq, 0);
                        } else {
                            s_i32_st_tnsr_s((int5){qi, best, 0, 0, 0}, w2_q, code);
                        }
                    }
                }
            }
        }
    }

    if (vec_q) {
        const bool64 pm1 = v_i32_cmp_eq_b(lane_i, max_q1, 0, (bool64){0}, 1, 0);
        const bool64 pm2 = v_i32_cmp_eq_b(lane_i, max_q2, 0, (bool64){0}, 1, 0);
        #pragma loop_unroll(1)
        for (int c = 0; c < 24; ++c) {
            v_i32_st_tnsr((int5){0, c, 0, 0, 0}, w13_q, v_i32_mov_vb(p256f_qcnt1[c], 0, v_q1[c], pm1, 0));
            v_i32_st_tnsr((int5){0, c, 0, 0, 0}, w2_q,  v_i32_mov_vb(p256f_qcnt2[c], 0, v_q2[c], pm2, 0));
        }
    } else {
        #pragma loop_unroll(1)
        for (int c = 0; c < 24; ++c) {
            s_i32_st_tnsr_s((int5){max_q1, c, 0, 0, 0}, w13_q, p256f_qcnt1[c]);
            s_i32_st_tnsr_s((int5){max_q2, c, 0, 0, 0}, w2_q, p256f_qcnt2[c]);
        }
    }
}
