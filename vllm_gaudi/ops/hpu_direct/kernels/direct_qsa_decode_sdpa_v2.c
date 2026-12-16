// SPDX-License-Identifier: Apache-2.0
// 24-TPC Turbo Blocked BF16-MAC + Shared-KV FlashDecoding QSA Decode Attention + Sigmoid Gate!
//   - Mode 2 (V > 1 && !is_dense): B-core O(2048) SRAM hash-table union/dedup of V tokens' top-512 groups
//     -> shares HBM K/V loads across all V=4 speculative tokens (up to 4x less HBM traffic!).
//   - Mode 0 (B * 2 * n_splits <= 24 workers = strictly 1 wave on 24 TPCs for B=1..12!):
//     * 8-key (2-group) tiled online softmax with lane = t*8 + q packing:
//       - v_bf16_mac_acc32_b (128 MACs/cycle, 0 bf16->f32 K/V conversions!) for BOTH QK^T and PV!
//       - 1 single d_exp_fast computes ALL 8 Q heads x 8 keys = 64 exponentials simultaneously!
//       - 3-instruction parallel max/sum reduction across all 8 Q heads!
//       - 8x fewer O rescalings & VLM round-trips!
//   - Mode 1 (n_splits > 1): FlashDecoding split merge + sigmoid gate -> BF16 out_t.
// VLM footprint: 55 KiB <= 80 KiB, strictly 0 VPU LUTs!
#include "direct_common.h"

__local__ bfloat128 qsd2_q[4][8][2];   // 16 KiB VLM: V<=4 tokens x 8 Q-heads x 256 BF16 (pre-scaled)
__local__ float64   qsd2_o[4][8][4];   // 32 KiB VLM: V<=4 tokens x 8 Q-heads x 256 FP32 (interleaved even/odd)
__local__ bfloat128 qsd2_v[8][2];      //  4 KiB VLM: 8-key tile of V [256 BF16]
__local__ float64   qsd2_m[4];         //  1 KiB VLM: running max (lane % 8 == q)
__local__ float64   qsd2_l[4];         //  1 KiB VLM: running sumexp (lane % 8 == q)
__local__ float64   qsd2_s64[4];       //  1 KiB VLM: 8-key x 8-head scores (lane = t*8 + q)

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

static inline int qsd2_ht_insert(
    tensor ht_gid_t, tensor ht_mask_t, tensor u_gids_t, tensor u_mask_t,
    int b, int gid, int bit, int cnt) {
    unsigned int h = ((unsigned int)gid * 2654435761u) & 4095u;
    for (int probe = 0; probe < 4096; ++probe) {
        int5 hc = {(int)h, b, 0, 0, 0};
        int cur = s_i32_ld_g((__global__ int*)gen_addr(hc, ht_gid_t));
        if (cur == gid) {
            __global__ int* mp = (__global__ int*)gen_addr(hc, ht_mask_t);
            s_i32_st_g(mp, s_i32_ld_g(mp) | bit);
            return cnt;
        }
        if (cur < 0) {
            s_i32_st_g((__global__ int*)gen_addr(hc, ht_gid_t), gid);
            s_i32_st_g((__global__ int*)gen_addr(hc, ht_mask_t), bit);
            int5 uc = {cnt, b, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(uc, u_gids_t), gid);
            s_i32_st_g((__global__ int*)gen_addr(uc, u_mask_t), (int)h);
            return cnt + 1;
        }
        h = (h + 1u) & 4095u;
    }
    return cnt;
}

void main(tensor q_t, tensor gate_t, tensor sel_gids_t, tensor bt_t, tensor lpos_t,
          tensor k_cache_t, tensor v_cache_t,
          tensor part_o_t, tensor part_ml_t, tensor out_t,
          tensor u_gids_t, tensor u_mask_t, tensor u_cnt_t,
          tensor ht_gid_t, tensor ht_mask_t,
          int B, int V, int max_blks, int n_groups_cap, int n_splits,
          int is_dense, int mode, float attn_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const bfloat128 z_bf = {0};

    // =========================================================================
    // MODE 2: Union/Deduplicate top-512 (+ partial tail) groups across V tokens!
    // Grid: [B, 1, 1, 1, 1], num_cores = min(24, B).
    // =========================================================================
    if (mode == 2) {
        const int lim = (end[0] < B) ? end[0] : B;
        if (begin[0] >= lim) return;
        for (int b = begin[0]; b < lim; ++b) {
            // Clear 4096-entry hash table via pure scalar stores (100% L0D coherent with s_i32_ld_g!).
            #pragma loop_unroll(1)
            for (int i = 0; i < 4096; i += 4) {
                s_i32_st_g((__global__ int*)gen_addr((int5){i + 0, b, 0, 0, 0}, ht_gid_t), -1);
                s_i32_st_g((__global__ int*)gen_addr((int5){i + 1, b, 0, 0, 0}, ht_gid_t), -1);
                s_i32_st_g((__global__ int*)gen_addr((int5){i + 2, b, 0, 0, 0}, ht_gid_t), -1);
                s_i32_st_g((__global__ int*)gen_addr((int5){i + 3, b, 0, 0, 0}, ht_gid_t), -1);
            }
            int cnt = 0;
            for (int v = 0; v < V; ++v) {
                const int m = b * V + v;
                const int lp = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, lpos_t));
                if (lp < 0) continue;
                const int vg = (lp + 1) >> 2;
                const int bit = 1 << v;
                #pragma loop_unroll(1)
                for (int gi = 0; gi < 512; ++gi) {
                    int gid = s_i32_ld_g((__global__ int*)gen_addr((int5){gi, m, 0, 0, 0}, sel_gids_t));
                    if (gid >= 0 && gid < vg) {
                        cnt = qsd2_ht_insert(ht_gid_t, ht_mask_t, u_gids_t, u_mask_t, b, gid, bit, cnt);
                    }
                }
                if ((vg << 2) <= lp) {
                    cnt = qsd2_ht_insert(ht_gid_t, ht_mask_t, u_gids_t, u_mask_t, b, vg, bit, cnt);
                }
            }
            // Resolve final bitmasks from ht_mask[slot] -> u_mask[i]
            #pragma loop_unroll(1)
            for (int i = 0; i < cnt; ++i) {
                __global__ int* ump = (__global__ int*)gen_addr((int5){i, b, 0, 0, 0}, u_mask_t);
                int slot = s_i32_ld_g(ump);
                s_i32_st_g(ump, s_i32_ld_g((__global__ int*)gen_addr((int5){slot, b, 0, 0, 0}, ht_mask_t)));
            }
            s_i32_st_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, u_cnt_t), cnt);
        }
        return;
    }

    // =========================================================================
    // MODE 1: FlashDecoding Split-Merge + Sigmoid Gate -> BF16 out_t!
    // Grid: [M * 16, 1, 1, 1, 1], num_cores = min(24, M * 16).
    // =========================================================================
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

    // =========================================================================
    // MODE 0: Turbo 8-Key Blocked BF16-MAC + Shared-KV FlashDecoding Attention!
    // Grid: [B * 2 * n_splits, 1, 1, 1, 1], num_cores = min(24, B * 2 * n_splits).
    // =========================================================================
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

        const int use_union = (is_dense == 0 && V > 1);
        int total_grps = 0;
        if (max_lpos >= 0) {
            if (is_dense != 0) {
                total_grps = (max_lpos >> 2) + 1;
                if (total_grps > n_groups_cap) total_grps = n_groups_cap;
            } else if (use_union != 0) {
                total_grps = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, u_cnt_t));
            } else {
                total_grps = n_groups_cap;  // V==1 sparse: 513
            }
        }
        const int g_per_sp = (total_grps + n_splits - 1) / n_splits;
        const int g_start = sp * g_per_sp;
        int g_end = g_start + g_per_sp;
        if (g_end > total_grps) g_end = total_grps;

        // Process 2 groups (= up to 8 KV tokens) per tile!
        int t_cnt = 0;
        int tok_valid_bits = 0;
        for (int v = 0; v < V; ++v) qsd2_s64[v] = neg_big;

        #pragma loop_unroll(1)
        for (int gi = g_start; gi < g_end; ++gi) {
            int gid = gi;
            int gmask = (1 << V) - 1;
            if (is_dense == 0) {
                if (use_union != 0) {
                    gid = s_i32_ld_g((__global__ int*)gen_addr((int5){gi, b, 0, 0, 0}, u_gids_t));
                    gmask = s_i32_ld_g((__global__ int*)gen_addr((int5){gi, b, 0, 0, 0}, u_mask_t));
                } else {
                    if (gi == 512) {
                        if ((qsd2_visg[0] << 2) > qsd2_lpos[0]) continue;
                        gid = qsd2_visg[0];
                    } else {
                        gid = s_i32_ld_g((__global__ int*)gen_addr((int5){gi, m_base, 0, 0, 0}, sel_gids_t));
                        if (gid < 0 || gid >= qsd2_visg[0]) continue;
                    }
                    gmask = 1;
                }
            }
            const int blk_idx = gid >> 5;
            if (blk_idx >= max_blks) continue;
            const int phys_blk = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_idx, b, 0, 0, 0}, bt_t));
            if (phys_blk < 0) continue;

            const int tok0_log = gid << 2;
            const int tok0_phys = (phys_blk << 7) + ((gid & 31) << 2);

            #pragma loop_unroll(1)
            for (int r = 0; r < 4; ++r) {
                const int tlog = tok0_log + r;
                if (tlog > max_lpos) break;
                // Build exact per-key active token mask!
                int kmask = 0;
                for (int v = 0; v < V; ++v) {
                    if (((gmask >> v) & 1) && (tlog <= qsd2_lpos[v])) kmask |= (1 << v);
                }
                if (kmask == 0) continue;

                const int slot = tok0_phys + r;
                // Load K & V ONCE from HBM as native BF16 (0 bf16->f32 conversions!)
                bfloat128 k0 = v_bf16_ld_tnsr_b((int5){0,   kvh, slot, 0, 0}, k_cache_t);
                bfloat128 k1 = v_bf16_ld_tnsr_b((int5){128, kvh, slot, 0, 0}, k_cache_t);
                qsd2_v[t_cnt][0] = v_bf16_ld_tnsr_b((int5){0,   kvh, slot, 0, 0}, v_cache_t);
                qsd2_v[t_cnt][1] = v_bf16_ld_tnsr_b((int5){128, kvh, slot, 0, 0}, v_cache_t);
                const bool64 m_t = v_i32_cmp_eq_b(t_slot, t_cnt, 0, (bool64){0}, 1, 0);

                // Score all active tokens v in 0..V-1 using 128-lane BF16 MAC!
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
                    // Flush 8-key tile: 1 single d_exp_fast per token for ALL 64 (t, q) scores + BF16-MAC PV!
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

        // Flush partial tail tile (0 < t_cnt < 8)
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

        // Write output or partial split buffers for all V tokens!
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
