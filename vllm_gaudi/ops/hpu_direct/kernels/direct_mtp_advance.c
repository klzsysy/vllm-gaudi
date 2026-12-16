// SPDX-License-Identifier: Apache-2.0
// 24-TPC Strictly 0-LUT Direct MTP Multi-Step Gather & State Advance!
//   mode == 0 (Post-Step-0 Gather, grid=[B*64, 1], 24 cores):
//     Gathers sample_out[last_idx[b]] -> sample_b[b] (2048 BF16),
//             multi_out[last_idx[b]]  -> prev_multi_h[b] (8192 BF16),
//             pos[last_idx[b], 0]     -> cur_pos[b],
//             qsa_lpos[last_idx[b]]   -> cur_qsa_pos[b],
//             qsa_store[last_idx[b]]  -> qsa_load[b].
//   mode == 1 (Post-Argmax Step Advance, grid=[B, 1], min(24, B) cores):
//     Writes mtp_tok[b] -> draft_out[step_i, b] (or all K cols if skip_extra != 0).
//     If has_next_step != 0:
//       - input_ids[b] = mtp_tok[b]
//       - advances cur_pos -> pos_out[b] (clamped), cur_qsa_pos -> qsa_lpos_out[b] & slot_map_out[b]
//       - sets qsa_store_out[b] = scratch_slots[b]
//       - if step_i >= 1: sets qsa_load_out[b] = scratch_slots[b] and copies multi_out[b] -> prev_multi_h[b].
// NOTE: All tiny int32 tensors MUST use l0cd=true in DirectPlan so multi-core 4B stores never false-share L0D!
#include "direct_common.h"

void main(tensor sample_out, tensor sample_b,
          tensor multi_out, tensor prev_multi_h,
          tensor last_idx, tensor pos_io, tensor qsa_lpos_io,
          tensor slot_map_io, tensor qsa_bt,
          tensor qsa_load_io, tensor qsa_store_io, tensor scratch_slots,
          tensor cur_pos_buf, tensor cur_qsa_pos_buf,
          tensor mtp_tok_and_ids, tensor draft_out,
          int mode, int B, int M, int step_i, int K_spec,
          int has_next_step, int skip_extra,
          int eff_blks, int block_size, int max_model_len, int pad_slot_id) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();

    if (mode == 0) {
        const int total = B << 6;  // B * 64 vectors (8192 BF16/row)
        const int lim = (end[0] < total) ? end[0] : total;
        #pragma loop_unroll(1)
        for (int wid = begin[0]; wid < lim; ++wid) {
            const int b = wid >> 6;
            const int j = wid & 63;
            int li = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, last_idx));
            if (li < 0) li = 0;
            if (li >= M) li = M - 1;
            const int col = j << 7;

            bfloat128 hv = v_bf16_ld_tnsr_b((int5){col, li, 0, 0, 0}, multi_out);
            v_bf16_st_tnsr((int5){col, b, 0, 0, 0}, prev_multi_h, hv);

            if (j < 16) {
                bfloat128 sv = v_bf16_ld_tnsr_b((int5){col, li, 0, 0, 0}, sample_out);
                v_bf16_st_tnsr((int5){col, b, 0, 0, 0}, sample_b, sv);
            }
            if (j == 0) {
                int p0 = s_i32_ld_g((__global__ int*)gen_addr((int5){li, 0, 0, 0, 0}, pos_io));
                int qp0 = s_i32_ld_g((__global__ int*)gen_addr((int5){li, 0, 0, 0, 0}, qsa_lpos_io));
                int qs0 = s_i32_ld_g((__global__ int*)gen_addr((int5){li, 0, 0, 0, 0}, qsa_store_io));
                s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, cur_pos_buf), p0);
                s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, cur_qsa_pos_buf), qp0);
                s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, qsa_load_io), qs0);
            }
        }
        return;
    }

    // mode == 1: Post-argmax step advance (grid=[B, 1])
    // mtp_tok_and_ids is [64, 2] INT32: row 0 = input_ids (dst), row 1 = mtp_tok (src from argmax)!
    const int lim = (end[0] < B) ? end[0] : B;
    #pragma loop_unroll(1)
    for (int b = begin[0]; b < lim; ++b) {
        const int tok = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 1, 0, 0, 0}, mtp_tok_and_ids));
        if (skip_extra != 0) {
            #pragma loop_unroll(1)
            for (int k = 0; k < K_spec; ++k) {
                s_i32_st_g((__global__ int*)gen_addr((int5){k, b, 0, 0, 0}, draft_out), tok);
            }
            continue;
        }
        s_i32_st_g((__global__ int*)gen_addr((int5){step_i, b, 0, 0, 0}, draft_out), tok);
        if (has_next_step != 0) {
            s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, mtp_tok_and_ids), tok);

            const int cp = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, cur_pos_buf));
            const int next_p = cp + 1;
            const int clamped_p = (next_p >= max_model_len) ? 0 : next_p;
            s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, cur_pos_buf), next_p);
            s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, pos_io), clamped_p);

            const int cqp = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, cur_qsa_pos_buf));
            const int valid_r = (cqp >= 0);
            const int next_qp = valid_r ? (cqp + 1) : cqp;
            const int in_rng = valid_r && (next_qp < max_model_len);
            const int safe_qp = (in_rng && next_qp > 0) ? next_qp : 0;
            const int blk_col = safe_qp / block_size;
            int phys_blk = 0;
            if (in_rng && blk_col >= 0 && blk_col < eff_blks) {
                phys_blk = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_col, b, 0, 0, 0}, qsa_bt));
            }
            const int has_blk = in_rng && (phys_blk > 0);
            const int rem_p = safe_qp - blk_col * block_size;
            const int slot_i = has_blk ? (phys_blk * block_size + rem_p) : pad_slot_id;
            const int qp_out = has_blk ? next_qp : -1;
            s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, cur_qsa_pos_buf), next_qp);
            s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, qsa_lpos_io), qp_out);
            s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, slot_map_io), slot_i);

            const int sc_slot = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, scratch_slots));
            s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, qsa_store_io), sc_slot);
            if (step_i >= 1) {
                s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, qsa_load_io), sc_slot);
                #pragma loop_unroll(1)
                for (int j = 0; j < 64; ++j) {
                    bfloat128 hv = v_bf16_ld_tnsr_b((int5){j << 7, b, 0, 0, 0}, multi_out);
                    v_bf16_st_tnsr((int5){j << 7, b, 0, 0, 0}, prev_multi_h, hv);
                }
            }
        }
    }
}
