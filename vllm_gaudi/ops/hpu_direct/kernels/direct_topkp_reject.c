// SPDX-License-Identifier: Apache-2.0
// Strictly 0-LUT Direct Non-Greedy Top-K / Top-P + Stochastic Rejection Sampler!
// Matches vllm_gaudi/v1/sample/hpu_rejection_sampler.py::_random_rejection_sample_topk_fused
// mathematically across greedy, non-greedy (temp > 0, top_k <= 64, top_p in (0, 1]), and mixed
// greedy+non-greedy batches in ONE zero-sync Direct hardware chain!
//
//   mode == 0 (up to 24 cores in parallel, grid=[M, 1], ~4 us):
//     - Loads unsorted exact Top-64 (top_vals[0..63, m], top_idx[0..63, m]) from vocab_topk_bf16.
//     - Shell-sorts descending by val (tie-break by smaller token idx -> exact argmax at slot 0).
//     - For greedy requests (temp < 1e-5): writes argmax to row_out[0..2, m] and 0.0f to row_out[3, m].
//     - For non-greedy requests: applies 1/temp, exact tie-preserving top-k cutoff, 0-LUT FP32
//       softmax, exact exclusive-cumsum top-p cutoff + renormalization, inverse-CDF bonus draw,
//       exact draft_prob = P(d_tok), and exact residual recovery draw from P(v | v != d_tok).
//   mode == 1 (1 core, grid=[1, 1], ~1.5 us):
//     - Runs exact speculative rejection loop (greedy or stochastic per request b), writing
//       sampled_out [V, B], num_valid_out [B], last_idx_out [B], safe_idx_buf [M],
//       mtp_ids_tmp [M], and mtp_pos_tmp [M, n_pos_rows] (identical layout to direct_greedy_reject.c!).
//
// host_meta [240] INT32 layout (reinterprets float32 via as_float):
//   [  0.. 15]: rej_num_drafts[b]  (int32)
//   [ 64.. 79]: samp_temp[b]       (float32; < 1e-5f => greedy)
//   [ 80.. 95]: samp_topk[b]       (int32; clamped to [1, k_cap])
//   [ 96..111]: samp_topp[b]       (float32; in (0, 1])
//   [112..175]: samp_u_acc[m]      (float32; uniform in [1e-7, 1 - 1e-7])
//   [176..239]: samp_u_samp[m]     (float32; uniform in [1e-7, 1 - 1e-7])
#include "direct_common.h"

__local__ float tkp_sv[64];
__local__ int   tkp_si[64];
__local__ float tkp_sp[64];

static inline float tkp_recip_nolut(float d) {
    unsigned int u = 0x7ef311c3u - as_uint(d);
    float r = as_float(u);
    r = r * (2.0f - d * r);
    r = r * (2.0f - d * r);
    r = r * (2.0f - d * r);
    return r;
}

static inline float tkp_exp_nolut(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 87.0f) x = 87.0f;
    float t = x * 1.4426950408889634f;
    int n = (int)(t >= 0.0f ? (t + 0.5f) : (t - 0.5f));
    float f = t - (float)n;
    float p = 0.0013333558f * f + 0.0096181291f;
    p = p * f + 0.0555041087f;
    p = p * f + 0.2402265070f;
    p = p * f + 0.6931471806f;
    p = p * f + 1.0f;
    unsigned int ebits = (unsigned int)(n + 127) << 23;
    return p * as_float(ebits);
}

void main(tensor top_vals, tensor top_idx, tensor host_meta, tensor input_ids_io,
          tensor row_out, tensor sampled_out, tensor num_valid_out, tensor last_idx_out,
          tensor safe_idx_buf, tensor mtp_ids_tmp, tensor pos_io, tensor mtp_pos_tmp,
          int mode, int B, int V, int n_pos_rows, int prepare_mtp, int k_cap) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int M = B * V;

    if (mode == 0) {
        const int lim = (end[0] < M) ? end[0] : M;
        const int kc = (k_cap > 64) ? 64 : ((k_cap < 1) ? 1 : k_cap);

        #pragma loop_unroll(1)
        for (int m = begin[0]; m < lim; ++m) {
            const int b = m / V;
            const int j = m - b * V;

            // 1. Load Top-K values & token IDs into SLM
            __global__ float* vp = (__global__ float*)gen_addr((int5){0, m, 0, 0, 0}, top_vals);
            __global__ int*   ip = (__global__ int*)gen_addr((int5){0, m, 0, 0, 0}, top_idx);
            #pragma loop_unroll(4)
            for (int i = 0; i < kc; ++i) {
                tkp_sv[i] = s_f32_ld_g_inc(&vp);
                tkp_si[i] = s_i32_ld_g_inc(&ip);
            }

            // 2. Deterministic descending Shell sort (tie-break: smaller token idx first)
            #pragma loop_unroll(1)
            for (int gap = kc >> 1; gap > 0; gap >>= 1) {
                #pragma loop_unroll(1)
                for (int i = gap; i < kc; ++i) {
                    float vv = tkp_sv[i];
                    int ii = tkp_si[i];
                    int p = i;
                    #pragma loop_unroll(1)
                    for (; p >= gap; p -= gap) {
                        float pv = tkp_sv[p - gap];
                        int pi = tkp_si[p - gap];
                        if (pv > vv || (pv == vv && pi <= ii)) break;
                        tkp_sv[p] = pv;
                        tkp_si[p] = pi;
                    }
                    tkp_sv[p] = vv;
                    tkp_si[p] = ii;
                }
            }

            const int argmax_tok = tkp_si[0];
            const float temp = as_float((unsigned int)s_i32_ld_g(
                (__global__ int*)gen_addr((int5){64 + b, 0, 0, 0, 0}, host_meta)));

            if (temp < 1e-5f) {
                s_i32_st_g((__global__ int*)gen_addr((int5){0, m, 0, 0, 0}, row_out), argmax_tok);
                s_i32_st_g((__global__ int*)gen_addr((int5){1, m, 0, 0, 0}, row_out), argmax_tok);
                s_i32_st_g((__global__ int*)gen_addr((int5){2, m, 0, 0, 0}, row_out), argmax_tok);
                s_i32_st_g((__global__ int*)gen_addr((int5){3, m, 0, 0, 0}, row_out), 0);
                continue;
            }

            int tk = s_i32_ld_g((__global__ int*)gen_addr((int5){80 + b, 0, 0, 0, 0}, host_meta));
            if (tk < 1) tk = 1;
            if (tk > kc) tk = kc;
            const float tp = as_float((unsigned int)s_i32_ld_g(
                (__global__ int*)gen_addr((int5){96 + b, 0, 0, 0, 0}, host_meta)));
            const float u_s = as_float((unsigned int)s_i32_ld_g(
                (__global__ int*)gen_addr((int5){176 + m, 0, 0, 0, 0}, host_meta)));
            const int d_tok = (j + 1 < V)
                ? s_i32_ld_g((__global__ int*)gen_addr((int5){m + 1, 0, 0, 0, 0}, input_ids_io))
                : -1;

            // 3. Temperature scaling + exact tie-preserving top-k cutoff + 0-LUT softmax
            const float inv_t = tkp_recip_nolut(temp);
            const float vmax = tkp_sv[0];
            const float kth_sc = (tkp_sv[tk - 1] - vmax) * inv_t;

            int n_act = 0;
            float sum_p = 0.0f;
            #pragma loop_unroll(1)
            for (int i = 0; i < kc; ++i) {
                float sc = (tkp_sv[i] - vmax) * inv_t;
                if (sc < kth_sc) break;
                float e = tkp_exp_nolut(sc);
                tkp_sp[i] = e;
                sum_p += e;
                n_act = i + 1;
            }
            if (n_act < 1) {
                n_act = 1;
                tkp_sp[0] = 1.0f;
                sum_p = 1.0f;
            }
            const float inv_sum = tkp_recip_nolut(sum_p);
            #pragma loop_unroll(1)
            for (int i = 0; i < n_act; ++i) {
                tkp_sp[i] *= inv_sum;
            }

            // 4. Exact top-p nucleus cutoff (exclusive cumsum >= tp, always keeping index 0)
            int n_keep = n_act;
            if (tp < 1.0f) {
                float cum = 0.0f;
                float keep_sum = 0.0f;
                n_keep = 0;
                #pragma loop_unroll(1)
                for (int i = 0; i < n_act; ++i) {
                    if (i > 0 && cum >= tp) break;
                    cum += tkp_sp[i];
                    keep_sum += tkp_sp[i];
                    n_keep = i + 1;
                }
                const float inv_ks = tkp_recip_nolut(keep_sum);
                #pragma loop_unroll(1)
                for (int i = 0; i < n_keep; ++i) {
                    tkp_sp[i] *= inv_ks;
                }
            }

            // 5. Exact inverse-CDF bonus sample
            int samp_tok = tkp_si[n_keep - 1];
            float cdf = 0.0f;
            #pragma loop_unroll(1)
            for (int i = 0; i < n_keep; ++i) {
                cdf += tkp_sp[i];
                if (cdf >= u_s) {
                    samp_tok = tkp_si[i];
                    break;
                }
            }

            // 6. Exact draft probability P(d_tok) & residual recovery sample P(v | v != d_tok)
            float d_prob = 0.0f;
            float rem_sum = 0.0f;
            #pragma loop_unroll(1)
            for (int i = 0; i < n_keep; ++i) {
                if (tkp_si[i] == d_tok) {
                    d_prob += tkp_sp[i];
                } else {
                    rem_sum += tkp_sp[i];
                }
            }
            int recov_tok = argmax_tok;
            if (rem_sum > 1e-12f) {
                const float target_u = u_s * rem_sum;
                float rcdf = 0.0f;
                #pragma loop_unroll(1)
                for (int i = 0; i < n_keep; ++i) {
                    if (tkp_si[i] == d_tok) continue;
                    recov_tok = tkp_si[i];
                    rcdf += tkp_sp[i];
                    if (rcdf >= target_u) break;
                }
            }

            s_i32_st_g((__global__ int*)gen_addr((int5){0, m, 0, 0, 0}, row_out), argmax_tok);
            s_i32_st_g((__global__ int*)gen_addr((int5){1, m, 0, 0, 0}, row_out), samp_tok);
            s_i32_st_g((__global__ int*)gen_addr((int5){2, m, 0, 0, 0}, row_out), recov_tok);
            s_i32_st_g((__global__ int*)gen_addr((int5){3, m, 0, 0, 0}, row_out), (int)as_uint(d_prob));
        }
        return;
    }

    // mode == 1: 1-core speculative rejection & MTP Step-0 staging (matches direct_greedy_reject.c!)
    if (begin[0] != 0) return;

    #pragma loop_unroll(1)
    for (int b = 0; b < B; ++b) {
        const int base = b * V;
        int nd = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, host_meta));
        if (nd < 0) nd = 0;
        if (nd >= V) nd = V - 1;

        const float temp = as_float((unsigned int)s_i32_ld_g(
            (__global__ int*)gen_addr((int5){64 + b, 0, 0, 0, 0}, host_meta)));
        const int is_greedy = (temp < 1e-5f) ? 1 : 0;

        int num_acc = 0;
        #pragma loop_unroll(1)
        for (int j = 0; j < nd; ++j) {
            const int d_tok = s_i32_ld_g((__global__ int*)gen_addr((int5){base + j + 1, 0, 0, 0, 0}, input_ids_io));
            int kept = 0;
            if (is_greedy) {
                const int t_tok = s_i32_ld_g((__global__ int*)gen_addr((int5){0, base + j, 0, 0, 0}, row_out));
                kept = (d_tok == t_tok) ? 1 : 0;
            } else if (d_tok >= 0) {
                const float d_prob = as_float((unsigned int)s_i32_ld_g(
                    (__global__ int*)gen_addr((int5){3, base + j, 0, 0, 0}, row_out)));
                const float u_acc = as_float((unsigned int)s_i32_ld_g(
                    (__global__ int*)gen_addr((int5){112 + base + j, 0, 0, 0, 0}, host_meta)));
                kept = (d_prob >= u_acc) ? 1 : 0;
            }
            if (kept) {
                num_acc = j + 1;
            } else {
                break;
            }
        }

        // Write sampled_out[j, b] (PyTorch [B, V])
        #pragma loop_unroll(1)
        for (int j = 0; j < V; ++j) {
            int out_tok = -1;
            if (j < num_acc) {
                out_tok = s_i32_ld_g((__global__ int*)gen_addr((int5){base + j + 1, 0, 0, 0, 0}, input_ids_io));
            } else if (j == num_acc) {
                if (is_greedy) {
                    out_tok = s_i32_ld_g((__global__ int*)gen_addr((int5){0, base + num_acc, 0, 0, 0}, row_out));
                } else if (num_acc < nd) {
                    // Rejected draft at num_acc -> residual recovery token
                    out_tok = s_i32_ld_g((__global__ int*)gen_addr((int5){2, base + num_acc, 0, 0, 0}, row_out));
                } else {
                    // All nd drafts accepted -> sampled bonus token at row base + nd
                    out_tok = s_i32_ld_g((__global__ int*)gen_addr((int5){1, base + nd, 0, 0, 0}, row_out));
                }
            }
            s_i32_st_g((__global__ int*)gen_addr((int5){j, b, 0, 0, 0}, sampled_out), out_tok);
        }

        const int nv = num_acc + 1;
        s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, num_valid_out), nv);
        s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, last_idx_out), base + num_acc);

        if (prepare_mtp != 0) {
            #pragma loop_unroll(1)
            for (int j = 0; j < V; ++j) {
                const int sidx = (j < nv) ? (base + j) : (M - 1);
                s_i32_st_g((__global__ int*)gen_addr((int5){base + j, 0, 0, 0, 0}, safe_idx_buf), sidx);
            }
        }
    }

    if (prepare_mtp != 0) {
        #pragma loop_unroll(1)
        for (int m = 0; m < M; ++m) {
            const int sidx = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, safe_idx_buf));
            const int sb = sidx / V;
            const int sj = sidx - sb * V;
            int tok = s_i32_ld_g((__global__ int*)gen_addr((int5){sj, sb, 0, 0, 0}, sampled_out));
            if (tok < 0) tok = 0;
            s_i32_st_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, mtp_ids_tmp), tok);
            #pragma loop_unroll(1)
            for (int d = 0; d < n_pos_rows; ++d) {
                const int pv = s_i32_ld_g((__global__ int*)gen_addr((int5){sidx, d, 0, 0, 0}, pos_io));
                s_i32_st_g((__global__ int*)gen_addr((int5){m, d, 0, 0, 0}, mtp_pos_tmp), pv);
            }
        }
    }
}
