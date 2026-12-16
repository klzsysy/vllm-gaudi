// SPDX-License-Identifier: Apache-2.0
// 24-TPC Direct Qwen4 Embed -> 4-Stream HyperConnection Init & MTP Pre-FC Gemma RMSNorm!
//   mode == 0: embed lookup: hyper_out[t, c*2048 + d] = embed_tokens[clamp(input_ids[t], 0, V-1), d] for c=0..3
//   mode == 1: inputs_embeds copy: hyper_out[t, c*2048 + d] = inputs_embeds[t, d] for c=0..3 (VLM multimodal!)
//   mode == 2: MTP pre-FC Gemma RMSNorm:
//              emb_norm_out[t, 0..2047] = GemmaRMSNorm(embed_or_in[t], enorm_w_p1)
//              hid_norm_out[t, 0..8191] = GemmaRMSNorm(h_in[t], hnorm_w_p1) (full 8192-dim group!)
// Grid: mode 0/1: [M * 16, 1, 1, 1, 1]; mode 2: [max(24, M), 1, 1, 1, 1].
#include "direct_common.h"

void main(tensor input_ids_t, tensor embed_tokens_t, tensor inputs_embeds_t,
          tensor h_in_t, tensor enorm_w_p1_t, tensor hnorm_w_p1_t,
          tensor out_a_t, tensor out_b_t,
          int M, int vocab_size, int mode, int use_inputs_embeds, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const bfloat128 z_bf = {0};

    if (mode == 0 || mode == 1) {
        const int total = M * 16;  // 16 vectors of 128 BF16 = 2048 hidden dims per token
        const int lim = (end[0] < total) ? end[0] : total;
        for (int wid = begin[0]; wid < lim; ++wid) {
            const int t = wid >> 4;
            const int j = wid & 15;
            const int col = j << 7;
            bfloat128 v;
            if (mode == 1) {
                v = v_bf16_ld_tnsr_b((int5){col, t, 0, 0, 0}, inputs_embeds_t);
            } else {
                int tid = s_i32_ld_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, input_ids_t));
                if (tid < 0) tid = 0;
                if (tid >= vocab_size) tid = vocab_size - 1;
                v = v_bf16_ld_tnsr_b((int5){col, tid, 0, 0, 0}, embed_tokens_t);
            }
            v_bf16_st_tnsr((int5){col,        t, 0, 0, 0}, out_a_t, v);
            v_bf16_st_tnsr((int5){col + 2048, t, 0, 0, 0}, out_a_t, v);
            v_bf16_st_tnsr((int5){col + 4096, t, 0, 0, 0}, out_a_t, v);
            v_bf16_st_tnsr((int5){col + 6144, t, 0, 0, 0}, out_a_t, v);
        }
        return;
    }

    // mode == 2: MTP pre_fc_norm_embedding (2048) + pre_fc_norm_hidden (full 8192!)
    const int lim = (end[0] < M) ? end[0] : M;
    const float64 v_eps = (float64)eps;
    const float64 v_inv_2048 = (float64)(1.0f / 2048.0f);
    const float64 v_inv_8192 = (float64)(1.0f / 8192.0f);
    for (int t = begin[0]; t < lim; ++t) {
        int tid = 0;
        if (use_inputs_embeds == 0) {
            tid = s_i32_ld_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, input_ids_t));
            if (tid < 0) tid = 0;
            if (tid >= vocab_size) tid = vocab_size - 1;
        }
        // 1. Embedding RMSNorm (2048)
        float64 es0 = (float64)0.0f, es1 = (float64)0.0f;
        for (int j = 0; j < 16; ++j) {
            bfloat128 e = (use_inputs_embeds != 0)
                              ? v_bf16_ld_tnsr_b((int5){j << 7, t, 0, 0, 0}, inputs_embeds_t)
                              : v_bf16_ld_tnsr_b((int5){j << 7, tid, 0, 0, 0}, embed_tokens_t);
            float128 ef = v_convert_bf16_to_f32_all_b(e, 0, (float128){0}, 1, 0);
            es0 = v_f32_mac_b(ef.v1, ef.v1, es0, 0, 1, 0);
            es1 = v_f32_mac_b(ef.v2, ef.v2, es1, 0, 1, 0);
        }
        float64 ess = v_f32_reduce_nolut_add(es0 + es1);
        float64 ers = d_rsqrt_nolut(v_f32_mac_b(ess, v_inv_2048, v_eps, 0, 1, 0));
        bfloat128 ers_b = v_convert_f32_to_bf16_all_b((float128){ers, ers}, SW_RHNE, z_bf, 1, 0);
        for (int j = 0; j < 16; ++j) {
            bfloat128 e = (use_inputs_embeds != 0)
                              ? v_bf16_ld_tnsr_b((int5){j << 7, t, 0, 0, 0}, inputs_embeds_t)
                              : v_bf16_ld_tnsr_b((int5){j << 7, tid, 0, 0, 0}, embed_tokens_t);
            bfloat128 w = v_bf16_ld_tnsr_b((int5){j << 7, 0, 0, 0, 0}, enorm_w_p1_t);
            v_bf16_st_tnsr((int5){j << 7, t, 0, 0, 0}, out_a_t,
                           v_bf16_mul_b(e, v_bf16_mul_b(w, ers_b, 0, z_bf, 1, 0), 0, z_bf, 1, 0));
        }

        // 2. Hidden RMSNorm (full 8192)
        float64 hs0 = (float64)0.0f, hs1 = (float64)0.0f;
        for (int j = 0; j < 64; ++j) {
            bfloat128 h = v_bf16_ld_tnsr_b((int5){j << 7, t, 0, 0, 0}, h_in_t);
            float128 hf = v_convert_bf16_to_f32_all_b(h, 0, (float128){0}, 1, 0);
            hs0 = v_f32_mac_b(hf.v1, hf.v1, hs0, 0, 1, 0);
            hs1 = v_f32_mac_b(hf.v2, hf.v2, hs1, 0, 1, 0);
        }
        float64 hss = v_f32_reduce_nolut_add(hs0 + hs1);
        float64 hrs = d_rsqrt_nolut(v_f32_mac_b(hss, v_inv_8192, v_eps, 0, 1, 0));
        bfloat128 hrs_b = v_convert_f32_to_bf16_all_b((float128){hrs, hrs}, SW_RHNE, z_bf, 1, 0);
        for (int j = 0; j < 64; ++j) {
            bfloat128 h = v_bf16_ld_tnsr_b((int5){j << 7, t, 0, 0, 0}, h_in_t);
            bfloat128 w = v_bf16_ld_tnsr_b((int5){j << 7, 0, 0, 0, 0}, hnorm_w_p1_t);
            v_bf16_st_tnsr((int5){j << 7, t, 0, 0, 0}, out_b_t,
                           v_bf16_mul_b(h, v_bf16_mul_b(w, hrs_b, 0, z_bf, 1, 0), 0, z_bf, 1, 0));
        }
    }
}
