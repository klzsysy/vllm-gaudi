// SPDX-License-Identifier: Apache-2.0
// 24-TPC P4'-B1 Shared-V Softmax (Mode 0) + Output Finalize / Path-1 Hybrid BF16-Tail & FP8
// Exact Per-Token Partial Tail Fold / Sigmoid Gate (Mode 1) for Shared-V Nk=2048/1024 MME SDPA!
//   - Single-shot Nk = 2048 (is_first == 1 && is_last == 1): skips o_acc/alpha loads & stores!
//   - Multi-tile Nk = 1024 (n_tiles = 2): exact online softmax via ml_t / alpha_t / o_acc_t.
//   - Uses shared-V Q layout q_t {256, 8*V, 2, B} during partial tail fold, while reading gate_t
//     and writing out_t in standard {256, 16, M} layout.
//   - 16 tensors (<= -max-tensors 16), 8 KiB VLM (msm_s[32]), strictly 0 VPU LUTs!
#include "direct_common.h"

__local__ float64 msm_s[32];  // 8 KiB VLM: up to Nk = 2048 FP32 attention scores

void main(tensor s_raw_t, tensor mask_t, tensor p_bf16_t,
          tensor ml_t, tensor alpha_t,
          tensor o_tile_t, tensor o_acc_t,
          tensor q_t, tensor gate_t, tensor bt_t, tensor lpos_t,
          tensor k_cache_fp8, tensor v_cache_fp8, tensor kv_blk_sc, tensor kv_tail_bf16,
          tensor out_t,
          int B, int V, int max_blks, int b_start, int B_sub,
          int Nk, int is_first, int is_last, int mode,
          int num_tail_slots, float attn_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = B_sub * V * 16;
    const int lim = (end[0] < total) ? end[0] : total;
    if (begin[0] >= lim) return;

    const bfloat128 z_bf = {0};
    const bfloat256 z_bf2 = {0};
    const float64 neg_big = (float64)(-1e30f);
    const float64 neg_guard = (float64)(-1e20f);

    if (mode == 0) {
        const int n128 = Nk >> 7;
        const float64 v_sc = (float64)attn_scale;
        const uint64 lid = as_uint64(read_lane_id_4b_b());
        const bool64 is_l1 = v_i32_cmp_eq_b((int64)lid, 1, 0, (bool64){0}, 1, 0);
        const int single_shot = (is_first != 0 && is_last != 0);

        #pragma loop_unroll(1)
        for (int wid = begin[0]; wid < lim; ++wid) {
            const int lm = wid >> 4;
            const int h = wid & 15;
            const int kvh = h >> 3;
            const int qh = h & 7;
            int lb, v;
            if (V == 2) {
                lb = lm >> 1;
                v = lm & 1;
            } else if (V == 4) {
                lb = lm >> 2;
                v = lm & 3;
            } else if (V == 3) {
                lb = (lm * 21846) >> 16;
                v = lm - lb * 3;
            } else {
                lb = lm;
                v = 0;
            }
            const int rq = (v << 3) | qh;

            float64 m_vec = neg_big;
            #pragma loop_unroll(1)
            for (int j = 0; j < n128; ++j) {
                const int c = j << 7;
                bfloat128 sb = v_bf16_ld_tnsr_b((int5){c, rq, kvh, lb, 0}, s_raw_t);
                bfloat128 mb = v_bf16_ld_tnsr_b((int5){c, v, lb, 0, 0}, mask_t);
                float128 sf = v_convert_bf16_to_f32_all_b(sb, 0, (float128){0}, 1, 0);
                float128 mf = v_convert_bf16_to_f32_all_b(mb, 0, (float128){0}, 1, 0);
                float64 s0 = v_f32_max_b(v_f32_mac_b(sf.v1, v_sc, mf.v1, 0, 1, 0), neg_big, 0, neg_big, 1, 0);
                float64 s1 = v_f32_max_b(v_f32_mac_b(sf.v2, v_sc, mf.v2, 0, 1, 0), neg_big, 0, neg_big, 1, 0);
                msm_s[2 * j]     = s0;
                msm_s[2 * j + 1] = s1;
                m_vec = v_f32_max_b(m_vec, s0, 0, m_vec, 1, 0);
                m_vec = v_f32_max_b(m_vec, s1, 0, m_vec, 1, 0);
            }

            float64 m_tile = v_f32_reduce_nolut_max(m_vec);
            float64 m_new = m_tile;
            float64 l_old = (float64)0.0f;
            float64 alpha = (float64)0.0f;
            float64 m_sub;
            if (single_shot) {
                m_sub = v_f32_max_b(m_new, neg_guard, 0, m_new, 1, 0);
            } else {
                float64 m_old = neg_big;
                if (is_first == 0) {
                    float64 ml = v_f32_ld_tnsr_b((int5){0, rq, kvh, lb, 0}, ml_t);
                    m_old = d_bcast_lane64(ml, 0);
                    l_old = d_bcast_lane64(ml, 1);
                }
                m_new = v_f32_max_b(m_old, m_tile, 0, m_old, 1, 0);
                m_sub = v_f32_max_b(m_new, neg_guard, 0, m_new, 1, 0);
                if (is_first == 0) {
                    alpha = d_exp_fast(m_old - m_sub);
                }
            }

            float64 l_vec = (float64)0.0f;
            #pragma loop_unroll(1)
            for (int j = 0; j < n128; ++j) {
                float64 p0 = d_exp_fast(msm_s[2 * j]     - m_sub);
                float64 p1 = d_exp_fast(msm_s[2 * j + 1] - m_sub);
                l_vec = l_vec + p0 + p1;
                bfloat128 pb = v_convert_f32_to_bf16_all_b((float128){p0, p1}, SW_RHNE, z_bf, 1, 0);
                v_bf16_st_tnsr((int5){j << 7, rq, kvh, lb, 0}, p_bf16_t, pb);
            }

            float64 l_tile = v_f32_reduce_nolut_add(l_vec);
            float64 l_new = single_shot ? l_tile : v_f32_mac_b(l_old, alpha, l_tile, 0, 1, 0);
            float64 ml_out = v_f32_mov_vb(l_new, 0, m_new, is_l1, 0);
            v_f32_st_tnsr_partial((int5){0, rq, kvh, lb, 0}, ml_t, ml_out, 1, 0);
            if (!single_shot) {
                v_f32_st_tnsr_partial((int5){rq, kvh, lb, 0, 0}, alpha_t, alpha, 0, 0);
            }
        }
        return;
    }

    // MODE 1: Output Accumulate (if multi-tile) + Exact Per-Token <= 3 Partial Tail Fold + Sigmoid Gate!
    const bfloat128 v_sc_b = (bfloat128)(bfloat)attn_scale;
    #pragma loop_unroll(1)
    for (int wid = begin[0]; wid < lim; ++wid) {
        const int lm = wid >> 4;
        const int h = wid & 15;
        const int kvh = h >> 3;
        const int qh = h & 7;
        int lb, v;
        if (V == 2) {
            lb = lm >> 1;
            v = lm & 1;
        } else if (V == 4) {
            lb = lm >> 2;
            v = lm & 3;
        } else if (V == 3) {
            lb = (lm * 21846) >> 16;
            v = lm - lb * 3;
        } else {
            lb = lm;
            v = 0;
        }
        const int rq = (v << 3) | qh;

        float128 t01 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   rq, kvh, lb, 0}, o_tile_t), 0, (float128){0}, 1, 0);
        float128 t23 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, rq, kvh, lb, 0}, o_tile_t), 0, (float128){0}, 1, 0);
        float64 o0 = t01.v1;
        float64 o1 = t01.v2;
        float64 o2 = t23.v1;
        float64 o3 = t23.v2;

        if (is_first == 0) {
            float64 alpha = d_bcast_lane64(v_f32_ld_tnsr_b((int5){rq, kvh, lb, 0, 0}, alpha_t), 0);
            o0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,   rq, kvh, lb, 0}, o_acc_t), alpha, o0, 0, 1, 0);
            o1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64,  rq, kvh, lb, 0}, o_acc_t), alpha, o1, 0, 1, 0);
            o2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, rq, kvh, lb, 0}, o_acc_t), alpha, o2, 0, 1, 0);
            o3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, rq, kvh, lb, 0}, o_acc_t), alpha, o3, 0, 1, 0);
        }

        if (is_last == 0) {
            v_f32_st_tnsr((int5){0,   rq, kvh, lb, 0}, o_acc_t, o0);
            v_f32_st_tnsr((int5){64,  rq, kvh, lb, 0}, o_acc_t, o1);
            v_f32_st_tnsr((int5){128, rq, kvh, lb, 0}, o_acc_t, o2);
            v_f32_st_tnsr((int5){192, rq, kvh, lb, 0}, o_acc_t, o3);
            continue;
        }

        const int b = b_start + lb;
        const int m = b * V + v;
        float64 ml = v_f32_ld_tnsr_b((int5){0, rq, kvh, lb, 0}, ml_t);
        float64 m_cur = d_bcast_lane64(ml, 0);
        float64 l_cur = d_bcast_lane64(ml, 1);

        // Sparse mode: fold exact <= 3 partial tail keys (gid = vis_g) for token (b, v)
        // from lossless BF16 tail ring (or sealed FP8), reading Q from Shared-V {256, 8*V, 2, B}!
        const int lpos = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, lpos_t));
        const int vis_g = (lpos >= 0) ? ((lpos + 1) >> 2) : 0;
        const int tok0_log = vis_g << 2;
        if (lpos >= 0 && tok0_log <= lpos) {
            const int blk_idx = vis_g >> 5;
            const int phys_blk = (blk_idx < max_blks)
                                     ? s_i32_ld_g((__global__ int*)gen_addr((int5){blk_idx, b, 0, 0, 0}, bt_t))
                                     : -1;
            if (phys_blk >= 0) {
                const int ts = s_i32_ld_g((__global__ int*)gen_addr((int5){4, phys_blk, 0, 0, 0}, kv_blk_sc));
                const int tail_slot = (ts > 0 && ts < num_tail_slots) ? ts : 0;
                const int c_base = kvh << 8;
                const int off0 = (vis_g & 31) << 2;
                const int tok0_phys = (phys_blk << 7) + off0;
                bfloat128 ksc = z_bf, vsc = z_bf;
                if (tail_slot == 0) {
                    const float64 sc_v = v_f32_ld_tnsr_b((int5){kvh, phys_blk, 0, 0, 0}, kv_blk_sc);
                    const float64 kf = d_bcast_lane64(sc_v, 0);
                    const float64 vf = d_bcast_lane64(sc_v, 2);
                    ksc = v_convert_f32_to_bf16_all_b((float128){kf, kf}, SW_RHNE, z_bf, 1, 0);
                    vsc = v_convert_f32_to_bf16_all_b((float128){vf, vf}, SW_RHNE, z_bf, 1, 0);
                }
                bfloat128 q0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0,   rq, kvh, b, 0}, q_t), v_sc_b, 0, z_bf, 1, 0);
                bfloat128 q1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, rq, kvh, b, 0}, q_t), v_sc_b, 0, z_bf, 1, 0);
                #pragma loop_unroll(1)
                for (int r = 0; r < 3; ++r) {
                    if (tok0_log + r > lpos) break;
                    bfloat128 k0, k1, v0, v1;
                    if (tail_slot > 0) {
                        const int o = off0 + r;
                        k0 = v_bf16_ld_tnsr_b((int5){c_base,       0, o, tail_slot, 0}, kv_tail_bf16);
                        k1 = v_bf16_ld_tnsr_b((int5){c_base + 128, 0, o, tail_slot, 0}, kv_tail_bf16);
                        v0 = v_bf16_ld_tnsr_b((int5){c_base,       1, o, tail_slot, 0}, kv_tail_bf16);
                        v1 = v_bf16_ld_tnsr_b((int5){c_base + 128, 1, o, tail_slot, 0}, kv_tail_bf16);
                    } else {
                        const int slot = tok0_phys + r;
                        bfloat256 kb = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){0, kvh, slot, 0, 0}, k_cache_fp8), SW_LINEAR, z_bf2, 1, 0);
                        bfloat256 vb = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){0, kvh, slot, 0, 0}, v_cache_fp8), SW_LINEAR, z_bf2, 1, 0);
                        k0 = v_bf16_mul_b(kb.v1, ksc, 0, z_bf, 1, 0);
                        k1 = v_bf16_mul_b(kb.v2, ksc, 0, z_bf, 1, 0);
                        v0 = v_bf16_mul_b(vb.v1, vsc, 0, z_bf, 1, 0);
                        v1 = v_bf16_mul_b(vb.v2, vsc, 0, z_bf, 1, 0);
                    }
                    float128 acc = v_bf16_mac_acc32_b(
                        q1, k1, v_bf16_mac_acc32_b(q0, k0, (float128){0}, 0, 1, 0), 0, 1, 0);
                    float64 sc = v_f32_reduce_nolut_add(acc.v1 + acc.v2);
                    float64 m_new = v_f32_max_b(m_cur, sc, 0, m_cur, 1, 0);
                    float64 al = d_exp_fast(m_cur - m_new);
                    float64 p = d_exp_fast(sc - m_new);
                    l_cur = v_f32_mac_b(l_cur, al, p, 0, 1, 0);
                    m_cur = m_new;
                    bfloat128 pb = v_convert_f32_to_bf16_all_b((float128){p, p}, SW_RHNE, z_bf, 1, 0);
                    float128 o01 = v_bf16_mac_acc32_b(v0, pb, (float128){o0 * al, o1 * al}, 0, 1, 0);
                    float128 o23 = v_bf16_mac_acc32_b(v1, pb, (float128){o2 * al, o3 * al}, 0, 1, 0);
                    o0 = o01.v1; o1 = o01.v2; o2 = o23.v1; o3 = o23.v2;
                }
            }
        }

        float64 inv_l = d_recip_nolut(v_f32_max_b(l_cur, 1e-12f, 0, l_cur, 1, 0));
        float128 g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   h, m, 0, 0}, gate_t), 0, (float128){0}, 1, 0);
        float128 g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, h, m, 0, 0}, gate_t), 0, (float128){0}, 1, 0);
        o0 = o0 * inv_l * d_sigmoid_fast(g0.v1);
        o1 = o1 * inv_l * d_sigmoid_fast(g0.v2);
        o2 = o2 * inv_l * d_sigmoid_fast(g1.v1);
        o3 = o3 * inv_l * d_sigmoid_fast(g1.v2);
        v_bf16_st_tnsr((int5){0,   h, m, 0, 0}, out_t, v_convert_f32_to_bf16_all_b((float128){o0, o1}, SW_RHNE, z_bf, 1, 0));
        v_bf16_st_tnsr((int5){128, h, m, 0, 0}, out_t, v_convert_f32_to_bf16_all_b((float128){o2, o3}, SW_RHNE, z_bf, 1, 0));
    }
}
