// SPDX-License-Identifier: Apache-2.0
// 24-TPC FlashDecoding Paged Sparse/Dense GQA Decode Attention + Sigmoid Gate (B=1..12, V=1..4)!
// Zero VRF local arrays (all 8 GQA heads stored cleanly in __local__ VLM -> zero LLVM regalloc spills/crashes)!
#include "direct_common.h"

__local__ float64 qsd_q[8][4];  // 8 KiB VLM: 8 Q-heads x 256 dims pre-scaled
__local__ float64 qsd_o[8][4];  // 8 KiB VLM: 8 Q-heads x 256 dims output accum
__local__ float64 qsd_m[8];     // 2 KiB VLM: running max
__local__ float64 qsd_l[8];     // 2 KiB VLM: running sumexp

#define QSD_SUM64_X4(v0, v1, v2, v3, ms8, ms4, ms2, ms1) do {                          \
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

#define QSD_ONLINE_UPD(QIDX, SVAL) do {                                                \
    float64 _mo = qsd_m[QIDX];                                                         \
    float64 _mn = v_f32_max_b((SVAL), _mo, 0, _mo, 1, 0);                              \
    float64 _va = d_exp_fast(_mo - _mn);                                               \
    float64 _vp = d_exp_fast((SVAL) - _mn);                                            \
    qsd_m[QIDX] = _mn;                                                                 \
    qsd_l[QIDX] = v_f32_mac_b(qsd_l[QIDX], _va, _vp, 0, 1, 0);                         \
    qsd_o[QIDX][0] = v_f32_mac_b(v0.v1, _vp, qsd_o[QIDX][0] * _va, 0, 1, 0);           \
    qsd_o[QIDX][1] = v_f32_mac_b(v0.v2, _vp, qsd_o[QIDX][1] * _va, 0, 1, 0);           \
    qsd_o[QIDX][2] = v_f32_mac_b(v1.v1, _vp, qsd_o[QIDX][2] * _va, 0, 1, 0);           \
    qsd_o[QIDX][3] = v_f32_mac_b(v1.v2, _vp, qsd_o[QIDX][3] * _va, 0, 1, 0);           \
} while (0)

void main(tensor q_t, tensor gate_t, tensor sel_gids_t, tensor bt_t, tensor lpos_t,
          tensor k_cache_t, tensor v_cache_t,
          tensor part_o_t, tensor part_ml_t, tensor out_t,
          int B, int V, int max_blks, int n_groups_cap, int n_splits,
          int is_dense, int mode, float attn_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const bfloat128 z_bf = {0};

    if (mode == 1) {
        const int M = B * V;
        const int total = M * 16;
        const int lim = (end[0] < total) ? end[0] : total;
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

    const int M = B * V;
    const int total_workers = M * 2 * n_splits;
    const int lim = (end[0] < total_workers) ? end[0] : total_workers;
    const float64 v_sc = (float64)attn_scale;
    const int g_per_sp = (n_groups_cap + n_splits - 1) / n_splits;

    const uint64 lid = as_uint64(read_lane_id_4b_b());
    const uint64 l8 = lid & 7u;
    const uint64 grp = (lid & 8u) << 2;
    const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
    const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);
    const bool64 is_l1 = v_i32_cmp_eq_b((int64)lid, 1, 0, (bool64){0}, 1, 0);

    for (int wid = begin[0]; wid < lim; ++wid) {
        const int sp = wid % n_splits;
        const int tmp = wid / n_splits;
        const int kvh = tmp & 1;
        const int m = tmp >> 1;
        const int b = m / V;
        const int qh_base = kvh << 3;

        const int lpos = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, lpos_t));
        const int vis_g = (lpos >= 0) ? ((lpos + 1) >> 2) : 0;
        const int g_start = sp * g_per_sp;
        int g_end = g_start + g_per_sp;
        if (g_end > n_groups_cap) g_end = n_groups_cap;

        for (int q = 0; q < 8; ++q) {
            float128 q0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   qh_base + q, m, 0, 0}, q_t), 0, (float128){0}, 1, 0);
            float128 q1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, qh_base + q, m, 0, 0}, q_t), 0, (float128){0}, 1, 0);
            qsd_q[q][0] = q0.v1 * v_sc;
            qsd_q[q][1] = q0.v2 * v_sc;
            qsd_q[q][2] = q1.v1 * v_sc;
            qsd_q[q][3] = q1.v2 * v_sc;
            qsd_o[q][0] = (float64)0.0f;
            qsd_o[q][1] = (float64)0.0f;
            qsd_o[q][2] = (float64)0.0f;
            qsd_o[q][3] = (float64)0.0f;
            qsd_m[q] = (float64)(-1e30f);
            qsd_l[q] = (float64)0.0f;
        }

        if (lpos >= 0) {
            for (int gi = g_start; gi < g_end; ++gi) {
                int gid = gi;
                if (is_dense == 0) {
                    if (gi == 512) {
                        // 513th group: partial un-compressed tail group containing current token!
                        if ((vis_g << 2) > lpos) continue;
                        gid = vis_g;
                    } else {
                        gid = s_i32_ld_g((__global__ int*)gen_addr((int5){gi, m, 0, 0, 0}, sel_gids_t));
                        if (gid < 0 || gid >= vis_g) continue;
                    }
                } else {
                    if ((gid << 2) > lpos) break;
                }

            const int blk_idx = gid >> 5;
            if (blk_idx >= max_blks) continue;
            const int phys_blk = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_idx, b, 0, 0, 0}, bt_t));
            if (phys_blk < 0) continue;

            const int tok0_log = gid << 2;
            const int tok0_phys = (phys_blk << 7) + ((gid & 31) << 2);

            for (int r = 0; r < 4; ++r) {
                if (tok0_log + r > lpos) break;
                const int slot = tok0_phys + r;
                float128 k0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   kvh, slot, 0, 0}, k_cache_t), 0, (float128){0}, 1, 0);
                float128 k1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, kvh, slot, 0, 0}, k_cache_t), 0, (float128){0}, 1, 0);
                float128 v0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   kvh, slot, 0, 0}, v_cache_t), 0, (float128){0}, 1, 0);
                float128 v1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, kvh, slot, 0, 0}, v_cache_t), 0, (float128){0}, 1, 0);

                float64 d0 = v_f32_mac_b(qsd_q[0][3], k1.v2, v_f32_mac_b(qsd_q[0][2], k1.v1, v_f32_mac_b(qsd_q[0][1], k0.v2, qsd_q[0][0] * k0.v1, 0, 1, 0), 0, 1, 0), 0, 1, 0);
                float64 d1 = v_f32_mac_b(qsd_q[1][3], k1.v2, v_f32_mac_b(qsd_q[1][2], k1.v1, v_f32_mac_b(qsd_q[1][1], k0.v2, qsd_q[1][0] * k0.v1, 0, 1, 0), 0, 1, 0), 0, 1, 0);
                float64 d2 = v_f32_mac_b(qsd_q[2][3], k1.v2, v_f32_mac_b(qsd_q[2][2], k1.v1, v_f32_mac_b(qsd_q[2][1], k0.v2, qsd_q[2][0] * k0.v1, 0, 1, 0), 0, 1, 0), 0, 1, 0);
                float64 d3 = v_f32_mac_b(qsd_q[3][3], k1.v2, v_f32_mac_b(qsd_q[3][2], k1.v1, v_f32_mac_b(qsd_q[3][1], k0.v2, qsd_q[3][0] * k0.v1, 0, 1, 0), 0, 1, 0), 0, 1, 0);
                QSD_SUM64_X4(d0, d1, d2, d3, ms8, ms4, ms2, ms1);

                float64 d4 = v_f32_mac_b(qsd_q[4][3], k1.v2, v_f32_mac_b(qsd_q[4][2], k1.v1, v_f32_mac_b(qsd_q[4][1], k0.v2, qsd_q[4][0] * k0.v1, 0, 1, 0), 0, 1, 0), 0, 1, 0);
                float64 d5 = v_f32_mac_b(qsd_q[5][3], k1.v2, v_f32_mac_b(qsd_q[5][2], k1.v1, v_f32_mac_b(qsd_q[5][1], k0.v2, qsd_q[5][0] * k0.v1, 0, 1, 0), 0, 1, 0), 0, 1, 0);
                float64 d6 = v_f32_mac_b(qsd_q[6][3], k1.v2, v_f32_mac_b(qsd_q[6][2], k1.v1, v_f32_mac_b(qsd_q[6][1], k0.v2, qsd_q[6][0] * k0.v1, 0, 1, 0), 0, 1, 0), 0, 1, 0);
                float64 d7 = v_f32_mac_b(qsd_q[7][3], k1.v2, v_f32_mac_b(qsd_q[7][2], k1.v1, v_f32_mac_b(qsd_q[7][1], k0.v2, qsd_q[7][0] * k0.v1, 0, 1, 0), 0, 1, 0), 0, 1, 0);
                QSD_SUM64_X4(d4, d5, d6, d7, ms8, ms4, ms2, ms1);

                QSD_ONLINE_UPD(0, d0);
                QSD_ONLINE_UPD(1, d1);
                QSD_ONLINE_UPD(2, d2);
                QSD_ONLINE_UPD(3, d3);
                QSD_ONLINE_UPD(4, d4);
                QSD_ONLINE_UPD(5, d5);
                QSD_ONLINE_UPD(6, d6);
                QSD_ONLINE_UPD(7, d7);
            }
            }
        }

        if (n_splits == 1) {
            for (int q = 0; q < 8; ++q) {
                const int h = qh_base + q;
                float64 inv_l = d_recip_nolut(v_f32_max_b(qsd_l[q], 1e-12f, 0, qsd_l[q], 1, 0));
                float128 g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   h, m, 0, 0}, gate_t), 0, (float128){0}, 1, 0);
                float128 g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, h, m, 0, 0}, gate_t), 0, (float128){0}, 1, 0);
                float64 o0 = qsd_o[q][0] * inv_l * d_sigmoid_fast(g0.v1);
                float64 o1 = qsd_o[q][1] * inv_l * d_sigmoid_fast(g0.v2);
                float64 o2 = qsd_o[q][2] * inv_l * d_sigmoid_fast(g1.v1);
                float64 o3 = qsd_o[q][3] * inv_l * d_sigmoid_fast(g1.v2);
                v_bf16_st_tnsr((int5){0,   h, m, 0, 0}, out_t, v_convert_f32_to_bf16_all_b((float128){o0, o1}, SW_RHNE, z_bf, 1, 0));
                v_bf16_st_tnsr((int5){128, h, m, 0, 0}, out_t, v_convert_f32_to_bf16_all_b((float128){o2, o3}, SW_RHNE, z_bf, 1, 0));
            }
        } else {
            for (int q = 0; q < 8; ++q) {
                const int h = qh_base + q;
                v_f32_st_tnsr((int5){0,   sp, h, m, 0}, part_o_t, qsd_o[q][0]);
                v_f32_st_tnsr((int5){64,  sp, h, m, 0}, part_o_t, qsd_o[q][1]);
                v_f32_st_tnsr((int5){128, sp, h, m, 0}, part_o_t, qsd_o[q][2]);
                v_f32_st_tnsr((int5){192, sp, h, m, 0}, part_o_t, qsd_o[q][3]);
                float64 ml = v_f32_mov_vb(qsd_l[q], 0, qsd_m[q], is_l1, 0);
                v_f32_st_tnsr_partial((int5){0, sp, h, m, 0}, part_ml_t, ml, 1, 0);
            }
        }
    }
}
