// SPDX-License-Identifier: Apache-2.0
// Strictly 0-LUT 1-Core Direct Async Speculative Decode Prep (~6 us, eliminates PyTorch _prep_hpu_impl graph!).
// Mirrors HPUModelRunner::_get_compiled_qwen4_decode_prep_fn 100% bit-exact in Direct HBM I/O buffers!
#include "direct_common.h"

void main(tensor packed_i32,
          tensor prev_sampled, tensor prev_nv, tensor prev_rv, tensor prev_drafts,
          tensor out_input_ids, tensor out_positions, tensor out_qsa_lpos, tensor out_slot_map,
          tensor out_gdn_load, tensor out_gdn_store,
          tensor out_load_4x16, tensor out_store_4x64,
          int B, int S, int K, int G,
          int prev_rows_cap, int prev_cols, int prev_drafts_rows, int has_drafts,
          int qsa_gid, int ple_gid, int mtp_gid) {
    const int5 begin = get_index_space_offset();
    if (begin[0] != 0) return;

    const int NS = K + 1;
    const int BS = B * S;
    const int off_prev_rows   = 0;
    const int off_prev_nd     = off_prev_rows + B;
    const int off_host_nv     = off_prev_nd + B;
    const int off_pos         = off_host_nv + B;
    const int off_qsa_pos     = off_pos + BS;
    const int off_slot_vars   = off_qsa_pos + BS;
    const int off_mamba_cands = off_slot_vars + NS * BS;
    const int off_spec_store  = off_mamba_cands + G * B * NS;
    const int off_tok_raw     = off_spec_store + G * B * S;
    const int off_draft_mask  = off_tok_raw + BS;

    const int q_g = (qsa_gid < G) ? qsa_gid : (G - 1);
    const int p_g = (ple_gid < G) ? ple_gid : (G - 1);
    const int m_g = (mtp_gid < G) ? mtp_gid : (G - 1);

    #pragma loop_unroll(1)
    for (int b = 0; b < B; ++b) {
        const int pr = s_i32_ld_g((__global__ int*)gen_addr((int5){off_prev_rows + b, 0, 0, 0, 0}, packed_i32));
        const int in_prev = (pr >= 0);
        int safe_pr = pr;
        if (safe_pr < 0) safe_pr = 0;
        if (safe_pr >= prev_rows_cap) safe_pr = prev_rows_cap - 1;

        const int p_nv = s_i32_ld_g((__global__ int*)gen_addr((int5){safe_pr, 0, 0, 0, 0}, prev_nv));
        const int p_rv = s_i32_ld_g((__global__ int*)gen_addr((int5){safe_pr, 0, 0, 0, 0}, prev_rv));
        const int p_nd = s_i32_ld_g((__global__ int*)gen_addr((int5){off_prev_nd + b, 0, 0, 0, 0}, packed_i32));
        const int h_nv = s_i32_ld_g((__global__ int*)gen_addr((int5){off_host_nv + b, 0, 0, 0, 0}, packed_i32));

        int delta = in_prev ? (p_nd + 1 - p_nv) : 0;
        const int resume_valid = in_prev ? p_rv : h_nv;
        int d_clamped = delta;
        if (d_clamped < 0) d_clamped = 0;
        if (d_clamped >= NS) d_clamped = NS - 1;

        // out_load_4x16 rows: 0=qsa_load, 1=ple_load, 2=mtp_qsa_load, 3=prep_delta
        s_i32_st_g((__global__ int*)gen_addr((int5){b, 3, 0, 0, 0}, out_load_4x16), delta);

        // Positions, QSA logical positions, and shifted slot mapping
        #pragma loop_unroll(1)
        for (int s = 0; s < S; ++s) {
            const int idx = b * S + s;
            int pv = s_i32_ld_g((__global__ int*)gen_addr((int5){off_pos + idx, 0, 0, 0, 0}, packed_i32)) - delta;
            if (pv < 0) pv = 0;
            s_i32_st_g((__global__ int*)gen_addr((int5){idx, 0, 0, 0, 0}, out_positions), pv);

            const int qpr = s_i32_ld_g((__global__ int*)gen_addr((int5){off_qsa_pos + idx, 0, 0, 0, 0}, packed_i32));
            int qp = qpr;
            if (qpr >= 0) {
                qp = qpr - delta;
                if (qp < 0) qp = 0;
            }
            s_i32_st_g((__global__ int*)gen_addr((int5){idx, 0, 0, 0, 0}, out_qsa_lpos), qp);

            const int sm = s_i32_ld_g((__global__ int*)gen_addr((int5){off_slot_vars + d_clamped * BS + idx, 0, 0, 0, 0}, packed_i32));
            s_i32_st_g((__global__ int*)gen_addr((int5){idx, 0, 0, 0, 0}, out_slot_map), sm);
        }

        // GDN / QSA / PLE / MTP state load & store slots
        int m_off = resume_valid - 1;
        if (m_off < 0) m_off = 0;
        if (m_off >= NS) m_off = NS - 1;

        #pragma loop_unroll(1)
        for (int g = 0; g < 4; ++g) {
            const int sg = (g < G) ? g : 0;
            const int ld_v = s_i32_ld_g((__global__ int*)gen_addr((int5){off_mamba_cands + (sg * B + b) * NS + m_off, 0, 0, 0, 0}, packed_i32));
            s_i32_st_g((__global__ int*)gen_addr((int5){b, g, 0, 0, 0}, out_gdn_load), ld_v);
            if (g == q_g) s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, out_load_4x16), ld_v);
            if (g == p_g) s_i32_st_g((__global__ int*)gen_addr((int5){b, 1, 0, 0, 0}, out_load_4x16), ld_v);
            if (g == m_g) s_i32_st_g((__global__ int*)gen_addr((int5){b, 2, 0, 0, 0}, out_load_4x16), ld_v);

            #pragma loop_unroll(1)
            for (int s = 0; s < S; ++s) {
                const int idx = b * S + s;
                const int st_v = s_i32_ld_g((__global__ int*)gen_addr((int5){off_spec_store + (sg * B + b) * S + s, 0, 0, 0, 0}, packed_i32));
                s_i32_st_g((__global__ int*)gen_addr((int5){idx, g, 0, 0, 0}, out_gdn_store), st_v);
                if (g == q_g) s_i32_st_g((__global__ int*)gen_addr((int5){idx, 0, 0, 0, 0}, out_store_4x64), st_v);
                if (g == p_g) s_i32_st_g((__global__ int*)gen_addr((int5){idx, 1, 0, 0, 0}, out_store_4x64), st_v);
                if (g == m_g) s_i32_st_g((__global__ int*)gen_addr((int5){idx, 2, 0, 0, 0}, out_store_4x64), st_v);
            }
        }

        // Token IDs & draft token IDs
        int lv_col = p_nv - 1;
        if (lv_col < 0) lv_col = 0;
        if (lv_col >= prev_cols) lv_col = prev_cols - 1;
        const int prev_last = s_i32_ld_g((__global__ int*)gen_addr((int5){lv_col, safe_pr, 0, 0, 0}, prev_sampled));
        const int raw0 = s_i32_ld_g((__global__ int*)gen_addr((int5){off_tok_raw + b * S, 0, 0, 0, 0}, packed_i32));
        const int col0 = in_prev ? prev_last : raw0;
        s_i32_st_g((__global__ int*)gen_addr((int5){b * S, 0, 0, 0, 0}, out_input_ids), col0);

        int safe_dr = pr;
        if (safe_dr < 0) safe_dr = 0;
        if (safe_dr >= prev_drafts_rows) safe_dr = prev_drafts_rows - 1;

        #pragma loop_unroll(1)
        for (int k = 0; k < K; ++k) {
            const int dm = s_i32_ld_g((__global__ int*)gen_addr((int5){off_draft_mask + b * K + k, 0, 0, 0, 0}, packed_i32));
            int dt;
            if (dm != 0 && has_drafts != 0) {
                dt = s_i32_ld_g((__global__ int*)gen_addr((int5){k, safe_dr, 0, 0, 0}, prev_drafts));
            } else {
                dt = s_i32_ld_g((__global__ int*)gen_addr((int5){off_tok_raw + b * S + 1 + k, 0, 0, 0, 0}, packed_i32));
            }
            s_i32_st_g((__global__ int*)gen_addr((int5){b * S + 1 + k, 0, 0, 0, 0}, out_input_ids), dt);
            s_i32_st_g((__global__ int*)gen_addr((int5){b * K + k, 3, 0, 0, 0}, out_store_4x64), dt);
        }
    }
}
