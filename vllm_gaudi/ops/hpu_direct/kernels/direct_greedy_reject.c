// SPDX-License-Identifier: Apache-2.0
// Strictly 0-LUT Direct Greedy Rejection Sampler + MTP Step-0 Input Gather (Zero-Sync Target -> MTP)!
// Matches hpu_rejection_sampler.py::rejection_sample_greedy + hpu_eagle.py::prepare_decode_tensors 100% bit-exact!
//   mode == 0 (1 core, ~2 us):
//     - Computes sampled_out [V, B] (PLACEHOLDER_TOKEN_ID = -1 after num_accepted)
//     - Computes num_valid_out [B] (= num_accepted + 1)
//     - Computes last_idx_out [B] (= b * V + num_accepted)
//     - Computes safe_idx_buf [M] (= (j <= num_accepted) ? (b*V + j) : (M - 1))
//     - Writes mtp_ids_out [M] = max(0, sampled[safe_idx[m]]) (staged into mtp_ids_tmp -> input_ids)
//     - Writes mtp_pos_tmp [M, n_pos_rows] = pos_io[safe_idx[m], d]
//   mode == 1 (24 cores, grid=[M*64, 1], ~4 us):
//     - Gathers multi_out[safe_idx[m]] -> prev_multi_h[m] (8192 BF16/row)
//     - Copies mtp_ids_tmp[m] -> input_ids_io[m] and mtp_pos_tmp[m, d] -> pos_io[m, d].
#include "direct_common.h"

void main(tensor target_argmax, tensor input_ids_io, tensor num_drafts_t,
          tensor sampled_out, tensor num_valid_out, tensor last_idx_out,
          tensor safe_idx_buf, tensor mtp_ids_tmp,
          tensor pos_io, tensor mtp_pos_tmp,
          tensor multi_out, tensor prev_multi_h,
          int mode, int B, int V, int n_pos_rows, int prepare_mtp) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int M = B * V;

    if (mode == 0) {
        if (begin[0] != 0) return;

        // 1. Greedy rejection sampling per request b in 0..B-1
        #pragma loop_unroll(1)
        for (int b = 0; b < B; ++b) {
            const int base = b * V;
            int nd = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, num_drafts_t));
            if (nd < 0) nd = 0;
            if (nd >= V) nd = V - 1;

            int num_acc = 0;
            #pragma loop_unroll(1)
            for (int j = 0; j < nd; ++j) {
                const int d_tok = s_i32_ld_g((__global__ int*)gen_addr((int5){base + j + 1, 0, 0, 0, 0}, input_ids_io));
                const int t_tok = s_i32_ld_g((__global__ int*)gen_addr((int5){base + j, 0, 0, 0, 0}, target_argmax));
                if (d_tok == t_tok) {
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
                    // For num_acc < nd: replacement token = target_argmax[base + num_acc].
                    // For num_acc == nd: bonus token = target_argmax[base + nd].
                    out_tok = s_i32_ld_g((__global__ int*)gen_addr((int5){base + num_acc, 0, 0, 0, 0}, target_argmax));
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

        // 2. Stage MTP Step-0 ids & positions via safe_idx (now ALL sampled_out[0..M-1] are written!)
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
        return;
    }

    // mode == 1: 24-core gather multi_out[safe_idx[m]] -> prev_multi_h[m] + finalize input_ids & pos_io
    const int total = M << 6;
    const int lim = (end[0] < total) ? end[0] : total;
    #pragma loop_unroll(1)
    for (int wid = begin[0]; wid < lim; ++wid) {
        const int m = wid >> 6;
        const int j = wid & 63;
        const int sidx = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, safe_idx_buf));
        bfloat128 hv = v_bf16_ld_tnsr_b((int5){j << 7, sidx, 0, 0, 0}, multi_out);
        v_bf16_st_tnsr((int5){j << 7, m, 0, 0, 0}, prev_multi_h, hv);
        if (j == 0) {
            const int tok = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, mtp_ids_tmp));
            s_i32_st_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, input_ids_io), tok);
            #pragma loop_unroll(1)
            for (int d = 0; d < n_pos_rows; ++d) {
                const int pv = s_i32_ld_g((__global__ int*)gen_addr((int5){m, d, 0, 0, 0}, mtp_pos_tmp));
                s_i32_st_g((__global__ int*)gen_addr((int5){m, d, 0, 0, 0}, pos_io), pv);
            }
        }
    }
}
