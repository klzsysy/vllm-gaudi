// SPDX-License-Identifier: Apache-2.0
// 24-TPC Turbo Blocked BF16-MAC + Path-1 Hybrid (Lossless BF16 Active-Tail Ring + Sealed FP8 Main KV)
// FlashDecoding QSA Decode Attention (used for M == 1 or dense M <= 8)!
//   - Sealed history blocks (kv_blk_sc[4, phys_blk] == 0): reads 1B FP8 k_cache_fp8 & v_cache_fp8
//     (2x LESS HBM BANDWIDTH!) with block-cached kv_blk_sc [8, num_blks_p1] FP32 scales in VRF!
//   - Open active tail blocks (kv_blk_sc[4, phys_blk] == tail_slot > 0): reads lossless BF16 directly
//     from kv_tail_bf16 [512, 2, 128, num_tail_slots]!
//   - Uses 12 tensors (<= -max-tensors 16), 55 KiB VLM <= 80 KiB, strictly 0 VPU LUTs!
// NOTE: kv_blk_sc [8, num_blks_p1] is read-only here (after SOF-fenced scatter + 0x0A D-cache inv) -> bind l0cd = false!
#include "direct_common.h"

__local__ bfloat128 qsd2_q[4][8][2];
__local__ float64   qsd2_o[4][8][4];
__local__ bfloat128 qsd2_v[8][2];
__local__ float64   qsd2_m[4];
__local__ float64   qsd2_l[4];
__local__ float64   qsd2_s64[4];

__local__ int qsd2_lpos[4];
__local__ int qsd2_visg[4];

#define QSD2_SUM64_X4(v0, v1, v2, v3, ms8, ms4, ms2, ms1) do {                         \
    v0 = v0 + v_f32_mov_dual_group_all_b(v0, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);   \
    v1 = v1 + v_f32_mov_dual_group_all_b(v1, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);   \
    v2 = v2 + v_f32_mov_dual_group_all_b(v2, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);   \
    v3 = v3 + v_f32_mov_dual_group_all_b(v3, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);   \
    v0 = v0 + v_f32_mov_dual_group_all_b(v0, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);   \
    v1 = v1 + v_f32_mov_dual_group_all_b(v1, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);   \
    v2 = v2 + v_f32_mov_dual_group_all_b(v2, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);   \
    v3 = v3 + v_f32_mov_dual_group_all_b(v3, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);   \
    v0 = v0 + v_f32_shuffle_b(v0, ms8, 0, 0);                                          \
    v1 = v1 + v_f32_shuffle_b(v1, ms8, 0, 0);                                          \
    v2 = v2 + v_f32_shuffle_b(v2, ms8, 0, 0);                                          \
    v3 = v3 + v_f32_shuffle_b(v3, ms8, 0, 0);                                          \
    v0 = v0 + v_f32_shuffle_b(v0, ms4, 0, 0);                                          \
    v1 = v1 + v_f32_shuffle_b(v1, ms4, 0, 0);                                          \
    v2 = v2 + v_f32_shuffle_b(v2, ms4, 0, 0);                                          \
    v3 = v3 + v_f32_shuffle_b(v3, ms4, 0, 0);                                          \
    v0 = v0 + v_f32_shuffle_b(v0, ms2, 0, 0);                                          \
    v1 = v1 + v_f32_shuffle_b(v1, ms2, 0, 0);                                          \
    v2 = v2 + v_f32_shuffle_b(v2, ms2, 0, 0);                                          \
    v3 = v3 + v_f32_shuffle_b(v3, ms2, 0, 0);                                          \
    v0 = v0 + v_f32_shuffle_b(v0, ms1, 0, 0);                                          \
    v1 = v1 + v_f32_shuffle_b(v1, ms1, 0, 0);                                          \
    v2 = v2 + v_f32_shuffle_b(v2, ms1, 0, 0);                                          \
    v3 = v3 + v_f32_shuffle_b(v3, ms1, 0, 0);                                          \
} while (0)

void main(tensor q_t, tensor gate_t, tensor sel_gids_t, tensor bt_t, tensor lpos_t,
          tensor k_cache_fp8, tensor v_cache_fp8, tensor kv_blk_sc, tensor kv_tail_bf16,
          tensor part_o_t, tensor part_ml_t, tensor out_t,
          int B, int V, int max_blks, int n_groups_cap, int n_splits,
          int is_dense, int mode, int num_tail_slots, float attn_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const bfloat128 z_bf = {0};
    const bfloat256 z_bf2 = {0};

    if (mode == 1) {
        const int M = B * V;
        const int total = M * 16;
        const int lim = (end[0] < total) ? end[0] : total;
        if (begin[0] >= lim) return;
        for (int wid = begin[0]; wid < lim; ++wid) {
            const int m = wid >> 4;
            const int h = wid & 15;
            float64 m_glob = (float64)(-1e30f);
            for (int sp = 0; sp < n_splits; ++sp) {
                float64 ml = v_f32_ld_tnsr_b((int5){0, sp, h, m, 0}, part_ml_t);
                float64 ms = d_bcast_lane64(ml, 0);
                m_glob = v_f32_max_b(m_glob, ms, 0, m_glob, 1, 0);
            }
            float64 l_tot = (float64)0.0f;
            float64 o0 = (float64)0.0f, o1 = (float64)0.0f, o2 = (float64)0.0f, o3 = (float64)0.0f;
            for (int sp = 0; sp < n_splits; ++sp) {
                float64 ml = v_f32_ld_tnsr_b((int5){0, sp, h, m, 0}, part_ml_t);
                float64 ms = d_bcast_lane64(ml, 0);
                float64 ls = d_bcast_lane64(ml, 1);
                float64 w = d_exp_fast(ms - m_glob);
                l_tot = v_f32_mac_b(ls, w, l_tot, 0, 1, 0);
                o0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,   sp, h, m, 0}, part_o_t), w, o0, 0, 1, 0);
                o1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64,  sp, h, m, 0}, part_o_t), w, o1, 0, 1, 0);
                o2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, sp, h, m, 0}, part_o_t), w, o2, 0, 1, 0);
                o3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, sp, h, m, 0}, part_o_t), w, o3, 0, 1, 0);
            }
            float64 inv_l = d_recip_nolut(v_f32_max_b(l_tot, 1e-12f, 0, l_tot, 1, 0));
            float128 g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   h, m, 0, 0}, gate_t), 0, (float128){0}, 1, 0);
            float128 g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, h, m, 0, 0}, gate_t), 0, (float128){0}, 1, 0);
            o0 = o0 * inv_l * d_sigmoid_fast(g0.v1);
            o1 = o1 * inv_l * d_sigmoid_fast(g0.v2);
            o2 = o2 * inv_l * d_sigmoid_fast(g1.v1);
            o3 = o3 * inv_l * d_sigmoid_fast(g1.v2);
            v_bf16_st_tnsr((int5){0,   h, m, 0, 0}, out_t, v_convert_f32_to_bf16_all_b((float128){o0, o1}, SW_RHNE, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){128, h, m, 0, 0}, out_t, v_convert_f32_to_bf16_all_b((float128){o2, o3}, SW_RHNE, z_bf, 1, 0));
        }
        return;
    }

    const int total_workers = B * 2 * n_splits;
    const int lim = (end[0] < total_workers) ? end[0] : total_workers;
    if (begin[0] >= lim) return;

    const bfloat128 v_sc_b = (bfloat128)(bfloat)attn_scale;
    const uint64 lid = as_uint64(read_lane_id_4b_b());
    const uint64 l8 = lid & 7u;
    const uint64 grp = (lid & 8u) << 2;
    const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
    const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);

    const int64 q_lane = (int64)l8;
    const int64 t_slot = (int64)(lid >> 3);
    const bool64 m_q1 = v_i32_cmp_eq_b(q_lane, 1, 0, (bool64){0}, 1, 0);
    const bool64 m_q2 = v_i32_cmp_eq_b(q_lane, 2, 0, (bool64){0}, 1, 0);
    const bool64 m_q3 = v_i32_cmp_eq_b(q_lane, 3, 0, (bool64){0}, 1, 0);
    const bool64 m_q4 = v_i32_cmp_eq_b(q_lane, 4, 0, (bool64){0}, 1, 0);
    const bool64 m_q5 = v_i32_cmp_eq_b(q_lane, 5, 0, (bool64){0}, 1, 0);
    const bool64 m_q6 = v_i32_cmp_eq_b(q_lane, 6, 0, (bool64){0}, 1, 0);
    const bool64 m_q7 = v_i32_cmp_eq_b(q_lane, 7, 0, (bool64){0}, 1, 0);
    const bool64 is_l1 = v_i32_cmp_eq_b((int64)lid, 1, 0, (bool64){0}, 1, 0);
    const float64 neg_big = (float64)(-1e30f);

    for (int wid = begin[0]; wid < lim; ++wid) {
        const int sp = wid % n_splits;
        const int tmp = wid / n_splits;
        const int kvh = tmp & 1;
        const int c_base = kvh << 8;
        const int b = tmp >> 1;
        const int qh_base = kvh << 3;
        const int m_base = b * V;

        int max_lpos = -1;
        for (int v = 0; v < V; ++v) {
            const int lp = s_i32_ld_g((__global__ int*)gen_addr((int5){m_base + v, 0, 0, 0, 0}, lpos_t));
            qsd2_lpos[v] = lp;
            qsd2_visg[v] = (lp >= 0) ? ((lp + 1) >> 2) : 0;
            if (lp > max_lpos) max_lpos = lp;
            for (int q = 0; q < 8; ++q) {
                bfloat128 q0 = v_bf16_ld_tnsr_b((int5){0,   qh_base + q, m_base + v, 0, 0}, q_t);
                bfloat128 q1 = v_bf16_ld_tnsr_b((int5){128, qh_base + q, m_base + v, 0, 0}, q_t);
                qsd2_q[v][q][0] = v_bf16_mul_b(q0, v_sc_b, 0, z_bf, 1, 0);
                qsd2_q[v][q][1] = v_bf16_mul_b(q1, v_sc_b, 0, z_bf, 1, 0);
                qsd2_o[v][q][0] = (float64)0.0f;
                qsd2_o[v][q][1] = (float64)0.0f;
                qsd2_o[v][q][2] = (float64)0.0f;
                qsd2_o[v][q][3] = (float64)0.0f;
            }
            qsd2_m[v] = neg_big;
            qsd2_l[v] = (float64)0.0f;
        }

        int total_grps = 0;
        if (max_lpos >= 0) {
            if (is_dense != 0) {
                total_grps = (max_lpos >> 2) + 1;
                if (total_grps > n_groups_cap) total_grps = n_groups_cap;
            } else {
                total_grps = n_groups_cap;
            }
        }
        const int g_per_sp = (total_grps + n_splits - 1) / n_splits;
        const int g_start = sp * g_per_sp;
        int g_end = g_start + g_per_sp;
        if (g_end > total_grps) g_end = total_grps;

        const int sealed_blk_lim = (max_lpos >= 256) ? ((max_lpos >> 7) - 1) : 0;
        int t_cnt = 0;
        int tok_valid_bits = 0;
        int cached_phys_blk = -1;
        int cached_tail_slot = 0;
        bfloat128 ksc = z_bf, vsc = z_bf;
        for (int v = 0; v < V; ++v) qsd2_s64[v] = neg_big;

        #pragma loop_unroll(1)
        for (int gi = g_start; gi < g_end; ++gi) {
            int gid = gi;
            int gmask = (1 << V) - 1;
            if (is_dense == 0) {
                if (gi == 512) {
                    if ((qsd2_visg[0] << 2) > qsd2_lpos[0]) continue;
                    gid = qsd2_visg[0];
                } else {
                    gid = s_i32_ld_g((__global__ int*)gen_addr((int5){gi, m_base, 0, 0, 0}, sel_gids_t));
                    if (gid < 0 || gid >= qsd2_visg[0]) continue;
                }
                gmask = 1;
            }
            const int blk_idx = gid >> 5;
            if (blk_idx >= max_blks) continue;
            const int phys_blk = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_idx, b, 0, 0, 0}, bt_t));
            if (phys_blk < 0) continue;

            if (phys_blk != cached_phys_blk) {
                cached_phys_blk = phys_blk;
                if (blk_idx < sealed_blk_lim) {
                    cached_tail_slot = 0;
                } else {
                    const int ts = s_i32_ld_g((__global__ int*)gen_addr((int5){4, phys_blk, 0, 0, 0}, kv_blk_sc));
                    cached_tail_slot = (ts > 0 && ts < num_tail_slots) ? ts : 0;
                }
                if (cached_tail_slot == 0) {
                    // Load starting at dim0 = kvh (0 or 1): lane 0 = k_sc[kvh], lane 2 = v_sc[kvh].
                    // Avoids ternary d_bcast_lane64 which tpc-clang miscompiles by dropping 0x81/0x83!
                    const float64 sc_v = v_f32_ld_tnsr_b((int5){kvh, phys_blk, 0, 0, 0}, kv_blk_sc);
                    const float64 kf = d_bcast_lane64(sc_v, 0);
                    const float64 vf = d_bcast_lane64(sc_v, 2);
                    ksc = v_convert_f32_to_bf16_all_b((float128){kf, kf}, SW_RHNE, z_bf, 1, 0);
                    vsc = v_convert_f32_to_bf16_all_b((float128){vf, vf}, SW_RHNE, z_bf, 1, 0);
                }
            }
            const int tok0_log = gid << 2;
            const int off0 = (gid & 31) << 2;
            const int tok0_phys = (phys_blk << 7) + off0;

            #pragma loop_unroll(1)
            for (int r = 0; r < 4; ++r) {
                const int tlog = tok0_log + r;
                if (tlog > max_lpos) break;
                int kmask = 0;
                for (int v = 0; v < V; ++v) {
                    if (((gmask >> v) & 1) && (tlog <= qsd2_lpos[v])) kmask |= (1 << v);
                }
                if (kmask == 0) continue;

                bfloat128 k0, k1;
                if (cached_tail_slot > 0) {
                    const int o = off0 + r;
                    const int ts = cached_tail_slot;
                    k0 = v_bf16_ld_tnsr_b((int5){c_base,       0, o, ts, 0}, kv_tail_bf16);
                    k1 = v_bf16_ld_tnsr_b((int5){c_base + 128, 0, o, ts, 0}, kv_tail_bf16);
                    qsd2_v[t_cnt][0] = v_bf16_ld_tnsr_b((int5){c_base,       1, o, ts, 0}, kv_tail_bf16);
                    qsd2_v[t_cnt][1] = v_bf16_ld_tnsr_b((int5){c_base + 128, 1, o, ts, 0}, kv_tail_bf16);
                } else {
                    const int slot = tok0_phys + r;
                    bfloat256 kb = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){0, kvh, slot, 0, 0}, k_cache_fp8), SW_LINEAR, z_bf2, 1, 0);
                    bfloat256 vb = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){0, kvh, slot, 0, 0}, v_cache_fp8), SW_LINEAR, z_bf2, 1, 0);
                    k0 = v_bf16_mul_b(kb.v1, ksc, 0, z_bf, 1, 0);
                    k1 = v_bf16_mul_b(kb.v2, ksc, 0, z_bf, 1, 0);
                    qsd2_v[t_cnt][0] = v_bf16_mul_b(vb.v1, vsc, 0, z_bf, 1, 0);
                    qsd2_v[t_cnt][1] = v_bf16_mul_b(vb.v2, vsc, 0, z_bf, 1, 0);
                }
                const bool64 m_t = v_i32_cmp_eq_b(t_slot, t_cnt, 0, (bool64){0}, 1, 0);

                for (int v = 0; v < V; ++v) {
                    if (!((kmask >> v) & 1)) continue;
                    tok_valid_bits |= (1 << v);
                    float128 a0 = v_bf16_mac_acc32_b(qsd2_q[v][0][1], k1, v_bf16_mac_acc32_b(qsd2_q[v][0][0], k0, (float128){0}, 0, 1, 0), 0, 1, 0);
                    float128 a1 = v_bf16_mac_acc32_b(qsd2_q[v][1][1], k1, v_bf16_mac_acc32_b(qsd2_q[v][1][0], k0, (float128){0}, 0, 1, 0), 0, 1, 0);
                    float128 a2 = v_bf16_mac_acc32_b(qsd2_q[v][2][1], k1, v_bf16_mac_acc32_b(qsd2_q[v][2][0], k0, (float128){0}, 0, 1, 0), 0, 1, 0);
                    float128 a3 = v_bf16_mac_acc32_b(qsd2_q[v][3][1], k1, v_bf16_mac_acc32_b(qsd2_q[v][3][0], k0, (float128){0}, 0, 1, 0), 0, 1, 0);
                    float64 d0 = a0.v1 + a0.v2, d1 = a1.v1 + a1.v2, d2 = a2.v1 + a2.v2, d3 = a3.v1 + a3.v2;
                    QSD2_SUM64_X4(d0, d1, d2, d3, ms8, ms4, ms2, ms1);

                    float128 a4 = v_bf16_mac_acc32_b(qsd2_q[v][4][1], k1, v_bf16_mac_acc32_b(qsd2_q[v][4][0], k0, (float128){0}, 0, 1, 0), 0, 1, 0);
                    float128 a5 = v_bf16_mac_acc32_b(qsd2_q[v][5][1], k1, v_bf16_mac_acc32_b(qsd2_q[v][5][0], k0, (float128){0}, 0, 1, 0), 0, 1, 0);
                    float128 a6 = v_bf16_mac_acc32_b(qsd2_q[v][6][1], k1, v_bf16_mac_acc32_b(qsd2_q[v][6][0], k0, (float128){0}, 0, 1, 0), 0, 1, 0);
                    float128 a7 = v_bf16_mac_acc32_b(qsd2_q[v][7][1], k1, v_bf16_mac_acc32_b(qsd2_q[v][7][0], k0, (float128){0}, 0, 1, 0), 0, 1, 0);
                    float64 d4 = a4.v1 + a4.v2, d5 = a5.v1 + a5.v2, d6 = a6.v1 + a6.v2, d7 = a7.v1 + a7.v2;
                    QSD2_SUM64_X4(d4, d5, d6, d7, ms8, ms4, ms2, ms1);

                    float64 row8 = d0;
                    row8 = v_f32_mov_vb(d1, 0, row8, m_q1, 0);
                    row8 = v_f32_mov_vb(d2, 0, row8, m_q2, 0);
                    row8 = v_f32_mov_vb(d3, 0, row8, m_q3, 0);
                    row8 = v_f32_mov_vb(d4, 0, row8, m_q4, 0);
                    row8 = v_f32_mov_vb(d5, 0, row8, m_q5, 0);
                    row8 = v_f32_mov_vb(d6, 0, row8, m_q6, 0);
                    row8 = v_f32_mov_vb(d7, 0, row8, m_q7, 0);
                    qsd2_s64[v] = v_f32_mov_vb(row8, 0, qsd2_s64[v], m_t, 0);
                }

                ++t_cnt;
                if (t_cnt == 8) {
                    for (int v = 0; v < V; ++v) {
                        if (!((tok_valid_bits >> v) & 1)) continue;
                        float64 s64 = qsd2_s64[v];
                        float64 mb = s64;
                        mb = v_f32_max_b(mb, v_f32_mov_dual_group_all_b(mb, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, mb, 1, 0);
                        mb = v_f32_max_b(mb, v_f32_mov_dual_group_all_b(mb, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, mb, 1, 0);
                        mb = v_f32_max_b(mb, v_f32_shuffle_b(mb, ms8, 0, 0), 0, mb, 1, 0);

                        float64 mo = qsd2_m[v];
                        float64 mn = v_f32_max_b(mo, mb, 0, mb, 1, 0);
                        float64 alpha = d_exp_fast(mo - mn);
                        float64 p64 = d_exp_fast(s64 - mn);
                        float64 lb = p64;
                        lb = lb + v_f32_mov_dual_group_all_b(lb, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);
                        lb = lb + v_f32_mov_dual_group_all_b(lb, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
                        lb = lb + v_f32_shuffle_b(lb, ms8, 0, 0);
                        qsd2_m[v] = mn;
                        qsd2_l[v] = v_f32_mac_b(qsd2_l[v], alpha, lb, 0, 1, 0);

                        float64 pdg0 = d_bcast_dg(p64, 0);
                        float64 pdg1 = d_bcast_dg(p64, 1);
                        float64 pdg2 = d_bcast_dg(p64, 2);
                        float64 pdg3 = d_bcast_dg(p64, 3);
                        #pragma loop_unroll(1)
                        for (int q = 0; q < 8; ++q) {
                            float64 aq = d_bcast_in_dg16(alpha, q);
                            float128 o01 = {qsd2_o[v][q][0] * aq, qsd2_o[v][q][1] * aq};
                            float128 o23 = {qsd2_o[v][q][2] * aq, qsd2_o[v][q][3] * aq};

                            float64 p0 = d_bcast_in_dg16(pdg0, q),     p1 = d_bcast_in_dg16(pdg0, 8 + q);
                            float64 p2 = d_bcast_in_dg16(pdg1, q),     p3 = d_bcast_in_dg16(pdg1, 8 + q);
                            float64 p4 = d_bcast_in_dg16(pdg2, q),     p5 = d_bcast_in_dg16(pdg2, 8 + q);
                            float64 p6 = d_bcast_in_dg16(pdg3, q),     p7 = d_bcast_in_dg16(pdg3, 8 + q);

                            bfloat128 pb0 = v_convert_f32_to_bf16_all_b((float128){p0, p0}, SW_RHNE, z_bf, 1, 0);
                            bfloat128 pb1 = v_convert_f32_to_bf16_all_b((float128){p1, p1}, SW_RHNE, z_bf, 1, 0);
                            bfloat128 pb2 = v_convert_f32_to_bf16_all_b((float128){p2, p2}, SW_RHNE, z_bf, 1, 0);
                            bfloat128 pb3 = v_convert_f32_to_bf16_all_b((float128){p3, p3}, SW_RHNE, z_bf, 1, 0);
                            o01 = v_bf16_mac_acc32_b(qsd2_v[0][0], pb0, o01, 0, 1, 0);
                            o23 = v_bf16_mac_acc32_b(qsd2_v[0][1], pb0, o23, 0, 1, 0);
                            o01 = v_bf16_mac_acc32_b(qsd2_v[1][0], pb1, o01, 0, 1, 0);
                            o23 = v_bf16_mac_acc32_b(qsd2_v[1][1], pb1, o23, 0, 1, 0);
                            o01 = v_bf16_mac_acc32_b(qsd2_v[2][0], pb2, o01, 0, 1, 0);
                            o23 = v_bf16_mac_acc32_b(qsd2_v[2][1], pb2, o23, 0, 1, 0);
                            o01 = v_bf16_mac_acc32_b(qsd2_v[3][0], pb3, o01, 0, 1, 0);
                            o23 = v_bf16_mac_acc32_b(qsd2_v[3][1], pb3, o23, 0, 1, 0);

                            bfloat128 pb4 = v_convert_f32_to_bf16_all_b((float128){p4, p4}, SW_RHNE, z_bf, 1, 0);
                            bfloat128 pb5 = v_convert_f32_to_bf16_all_b((float128){p5, p5}, SW_RHNE, z_bf, 1, 0);
                            bfloat128 pb6 = v_convert_f32_to_bf16_all_b((float128){p6, p6}, SW_RHNE, z_bf, 1, 0);
                            bfloat128 pb7 = v_convert_f32_to_bf16_all_b((float128){p7, p7}, SW_RHNE, z_bf, 1, 0);
                            o01 = v_bf16_mac_acc32_b(qsd2_v[4][0], pb4, o01, 0, 1, 0);
                            o23 = v_bf16_mac_acc32_b(qsd2_v[4][1], pb4, o23, 0, 1, 0);
                            o01 = v_bf16_mac_acc32_b(qsd2_v[5][0], pb5, o01, 0, 1, 0);
                            o23 = v_bf16_mac_acc32_b(qsd2_v[5][1], pb5, o23, 0, 1, 0);
                            o01 = v_bf16_mac_acc32_b(qsd2_v[6][0], pb6, o01, 0, 1, 0);
                            o23 = v_bf16_mac_acc32_b(qsd2_v[6][1], pb6, o23, 0, 1, 0);
                            o01 = v_bf16_mac_acc32_b(qsd2_v[7][0], pb7, o01, 0, 1, 0);
                            o23 = v_bf16_mac_acc32_b(qsd2_v[7][1], pb7, o23, 0, 1, 0);

                            qsd2_o[v][q][0] = o01.v1; qsd2_o[v][q][1] = o01.v2;
                            qsd2_o[v][q][2] = o23.v1; qsd2_o[v][q][3] = o23.v2;
                        }
                        qsd2_s64[v] = neg_big;
                    }
                    t_cnt = 0;
                    tok_valid_bits = 0;
                }
            }
        }

        if (t_cnt > 0) {
            for (int v = 0; v < V; ++v) {
                if (!((tok_valid_bits >> v) & 1)) continue;
                float64 s64 = qsd2_s64[v];
                float64 mb = s64;
                mb = v_f32_max_b(mb, v_f32_mov_dual_group_all_b(mb, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, mb, 1, 0);
                mb = v_f32_max_b(mb, v_f32_mov_dual_group_all_b(mb, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, mb, 1, 0);
                mb = v_f32_max_b(mb, v_f32_shuffle_b(mb, ms8, 0, 0), 0, mb, 1, 0);

                float64 mo = qsd2_m[v];
                float64 mn = v_f32_max_b(mo, mb, 0, mb, 1, 0);
                float64 alpha = d_exp_fast(mo - mn);
                float64 p64 = d_exp_fast(s64 - mn);
                float64 lb = p64;
                lb = lb + v_f32_mov_dual_group_all_b(lb, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);
                lb = lb + v_f32_mov_dual_group_all_b(lb, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
                lb = lb + v_f32_shuffle_b(lb, ms8, 0, 0);
                qsd2_m[v] = mn;
                qsd2_l[v] = v_f32_mac_b(qsd2_l[v], alpha, lb, 0, 1, 0);

                float64 pdg0 = d_bcast_dg(p64, 0);
                float64 pdg1 = d_bcast_dg(p64, 1);
                float64 pdg2 = d_bcast_dg(p64, 2);
                float64 pdg3 = d_bcast_dg(p64, 3);
                #pragma loop_unroll(1)
                for (int q = 0; q < 8; ++q) {
                    float64 aq = d_bcast_in_dg16(alpha, q);
                    float128 o01 = {qsd2_o[v][q][0] * aq, qsd2_o[v][q][1] * aq};
                    float128 o23 = {qsd2_o[v][q][2] * aq, qsd2_o[v][q][3] * aq};
                    for (int t = 0; t < t_cnt; ++t) {
                        int dg = t >> 1;
                        float64 pd = (dg == 0) ? pdg0 : ((dg == 1) ? pdg1 : ((dg == 2) ? pdg2 : pdg3));
                        float64 pt = d_bcast_in_dg16(pd, ((t & 1) << 3) + q);
                        bfloat128 pb = v_convert_f32_to_bf16_all_b((float128){pt, pt}, SW_RHNE, z_bf, 1, 0);
                        o01 = v_bf16_mac_acc32_b(qsd2_v[t][0], pb, o01, 0, 1, 0);
                        o23 = v_bf16_mac_acc32_b(qsd2_v[t][1], pb, o23, 0, 1, 0);
                    }
                    qsd2_o[v][q][0] = o01.v1; qsd2_o[v][q][1] = o01.v2;
                    qsd2_o[v][q][2] = o23.v1; qsd2_o[v][q][3] = o23.v2;
                }
            }
        }

        if (n_splits == 1) {
            for (int v = 0; v < V; ++v) {
                const int m = m_base + v;
                float64 inv_l_all = d_recip_nolut(v_f32_max_b(qsd2_l[v], 1e-12f, 0, qsd2_l[v], 1, 0));
                for (int q = 0; q < 8; ++q) {
                    const int h = qh_base + q;
                    float64 inv_l = d_bcast_in_dg16(inv_l_all, q);
                    float128 g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   h, m, 0, 0}, gate_t), 0, (float128){0}, 1, 0);
                    float128 g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, h, m, 0, 0}, gate_t), 0, (float128){0}, 1, 0);
                    float64 o0 = qsd2_o[v][q][0] * inv_l * d_sigmoid_fast(g0.v1);
                    float64 o1 = qsd2_o[v][q][1] * inv_l * d_sigmoid_fast(g0.v2);
                    float64 o2 = qsd2_o[v][q][2] * inv_l * d_sigmoid_fast(g1.v1);
                    float64 o3 = qsd2_o[v][q][3] * inv_l * d_sigmoid_fast(g1.v2);
                    v_bf16_st_tnsr((int5){0,   h, m, 0, 0}, out_t, v_convert_f32_to_bf16_all_b((float128){o0, o1}, SW_RHNE, z_bf, 1, 0));
                    v_bf16_st_tnsr((int5){128, h, m, 0, 0}, out_t, v_convert_f32_to_bf16_all_b((float128){o2, o3}, SW_RHNE, z_bf, 1, 0));
                }
            }
        } else {
            for (int v = 0; v < V; ++v) {
                const int m = m_base + v;
                for (int q = 0; q < 8; ++q) {
                    const int h = qh_base + q;
                    v_f32_st_tnsr((int5){0,   sp, h, m, 0}, part_o_t, qsd2_o[v][q][0]);
                    v_f32_st_tnsr((int5){64,  sp, h, m, 0}, part_o_t, qsd2_o[v][q][1]);
                    v_f32_st_tnsr((int5){128, sp, h, m, 0}, part_o_t, qsd2_o[v][q][2]);
                    v_f32_st_tnsr((int5){192, sp, h, m, 0}, part_o_t, qsd2_o[v][q][3]);
                    float64 mq = d_bcast_in_dg16(qsd2_m[v], q);
                    float64 lq = d_bcast_in_dg16(qsd2_l[v], q);
                    float64 ml = v_f32_mov_vb(lq, 0, mq, is_l1, 0);
                    v_f32_st_tnsr_partial((int5){0, sp, h, m, 0}, part_ml_t, ml, 1, 0);
                }
            }
        }
    }
}
