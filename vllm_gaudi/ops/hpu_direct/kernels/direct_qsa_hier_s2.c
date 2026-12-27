// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Hierarchical QSA Decode Indexer Stage 2 (Fine Candidate-Block Scoring):
//   - Scores ONLY the cand_k candidate logical KV blocks selected in cand_blks [cand_k, B]
//     using the exact Layout-B BF16 MAC loop from vllm_qsa_idx_s1.c (fusing up to 3 active
//     tokens per sweep of comp_packed).
//   - Supports shared_v == 0 (per-token fine_scores [cand_k*32, V, B]) and shared_v == 1
//     (P4'-B1 Request-Shared max over active v in [0..V-1] into fine_scores [cand_k*32, 1, B],
//     preserving exact per-token causal masking before cross-v max reduction!).
//   - Chunks are rounded to even block counts (bpc = (raw_bpc + 1) & ~1) so every chunk
//     writes pairs (2j, 2j+1) = 64 FP32 = 256B-aligned v_f32_st_tnsr (zero partial stores,
//     zero cross-core overlap).
//   - Invalid/padded candidate entries (l_blk < 0 || l_blk >= max_blks) skip bt/comp_packed
//     reads and emit -1e9f; out-of-range groups ((l_blk << 5) + lane >= vis_l) emit -1e9f.
//   - VLM: hs2_q_vlm[192] (48 KiB) + hs2_aux_vlm[96] (24 KiB) = 72 KiB <= 80 KiB. Strictly 0 LUT.
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   q_idx:       [128, 4, V, B] BF16          (PyTorch [B, V, 4, 128])
//   comp_packed: [128, 32, num_blks_p1] BF16  (PyTorch [num_blocks+1, 32, 128])
//   bt:          [max_blks, B] INT32          (PyTorch [B, max_blks])
//   vis_groups:  [V, B] INT32                 (PyTorch [B, V])
//   cand_blks:   [cand_k, B] INT32            (PyTorch [B, cand_k])
//
// Output:
//   fine_scores: [cand_k * 32, shared_v ? 1 : V, B] FP32
//
// Grid: [num_chunks, B, 1, 1, 1]
#include "direct_common.h"

__local__ bfloat128 hs2_q_vlm[192];            // 48 KiB VLM: 3 tokens * 4 heads * 16 chunks (or 1 tok * 4 * 32)
__local__ float64   hs2_aux_vlm[96];           // 24 KiB VLM: B_TILE=16 * 3 * 2 partials
__local__ unsigned int hs2_q_slm[3 * 4 * 64];  //  3 KiB SLM: packed BF16 pairs for up to 3 active tokens
__local__ int hs2_phys_slm[16];                // 64 B SLM: physical block IDs (-1 for invalid/pad)
__local__ int hs2_lblk_slm[16];                // 64 B SLM: logical block IDs (-1 for invalid/pad)

static inline float64 hs2_swap_halves_64(float64 x) {
    return v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);
}

static inline float64 hs2_fold_pair_pack(float128 a0, float128 a1, bool64 hi_half) {
    float64 s0 = a0.v1 + a0.v2;
    float64 s1 = a1.v1 + a1.v2;
    s0 += hs2_swap_halves_64(s0);
    s1 += hs2_swap_halves_64(s1);
    return v_f32_mov_vb(s1, 0, s0, hi_half, 0);
}

static inline float64 hs2_finish_packed_relu_sum(float64 p01, float64 p23) {
    float64 r01 = v_f32_max_b(p01, 0.0f, 0, p01, 1, 0);
    float64 r23 = v_f32_max_b(p23, 0.0f, 0, p23, 1, 0);
    float64 s01 = r01 + hs2_swap_halves_64(r01);
    float64 s23 = r23 + hs2_swap_halves_64(r23);
    return s01 + s23;
}

static inline void hs2_load_q_slm_tok(tensor q_idx, int b, int l, int slm_slot) {
    for (int h = 0; h < 4; ++h) {
        const int base = (slm_slot * 4 + h) * 64;
        for (int c = 0; c < 32; ++c) {
            unsigned int p01 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     h, l, b, 0}, q_idx));
            unsigned int p23 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, h, l, b, 0}, q_idx));
            hs2_q_slm[base + c * 2]     = p01;
            hs2_q_slm[base + c * 2 + 1] = p23;
        }
    }
}

static inline void hs2_broadcast_q_half_from_slm(int act_cnt, int c_half, bool64 hi_half) {
    for (int ai = 0; ai < act_cnt; ++ai) {
        for (int h = 0; h < 4; ++h) {
            const int s_base = (ai * 4 + h) * 64 + c_half * 2;
            const int v_base = (ai * 4 + h) * 16;
            for (int cl = 0; cl < 16; ++cl) {
                unsigned int p01 = hs2_q_slm[s_base + cl * 2];
                unsigned int p23 = hs2_q_slm[s_base + cl * 2 + 1];
                uint64 qv = v_u32_mov_b(p01, 0, (uint64){0}, 1, 0);
                qv = v_u32_mov_vb(p23, 0, qv, hi_half, 0);
                hs2_q_vlm[v_base + cl] = (bfloat128)qv;
            }
        }
    }
}

static inline float64 hs2_mask_block_score(float64 tot, int l_blk, int vis_l, int64 lane_i) {
    if (l_blk < 0) return (float64)(-1e9f);
    int64 gids = lane_i + (l_blk << 5);
    bool64 oob = v_i32_cmp_geq_b(gids, vis_l, 0, (bool64){0}, 1, 0);
    return v_f32_mov_vb(-1e9f, 0, tot, oob, 0);
}

static inline void hs2_emit_pair_score(
    float64 tot_even, float64 tot_odd, int k_even, int l, int b,
    bool64 hi_half, tensor fine_scores) {
    float64 pair64 = v_f32_mov_vb(hs2_swap_halves_64(tot_odd), 0, tot_even, hi_half, 0);
    v_f32_st_tnsr((int5){k_even * 32, l, b, 0, 0}, fine_scores, pair64);
}

static inline void hs2_emit_pair_score_merge(
    float64 tot_even, float64 tot_odd, int k_even, int b,
    int merge_prev, bool64 hi_half, tensor fine_scores) {
    float64 pair64 = v_f32_mov_vb(hs2_swap_halves_64(tot_odd), 0, tot_even, hi_half, 0);
    if (merge_prev) {
        float64 prev = v_f32_ld_tnsr_b((int5){k_even * 32, 0, b, 0, 0}, fine_scores, SW_L0CS);
        pair64 = v_f32_max_b(prev, pair64, 0, prev, 1, 0);
    }
    v_f32_st_tnsr((int5){k_even * 32, 0, b, 0, 0}, fine_scores, pair64);
}

static inline float64 hs2_score_single_blk(
    int l_blk, int b, int max_blks, int num_blks_p1, int vis_l,
    int64 lane_i, bool64 hi_half, tensor bt, tensor comp_packed) {
    if (l_blk < 0 || l_blk >= max_blks) return (float64)(-1e9f);
    int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){l_blk, b, 0, 0, 0}, bt));
    if (phys < 0 || phys >= num_blks_p1) phys = 0;
    bfloat128 kv0 = v_bf16_ld_tnsr_b((int5){0, 0, phys, 0, 0}, comp_packed);
    float128 a0 = v_bf16_mul_acc32_b(hs2_q_vlm[0],  kv0, 0, (float128){0}, 1, 0);
    float128 a1 = v_bf16_mul_acc32_b(hs2_q_vlm[32], kv0, 0, (float128){0}, 1, 0);
    float128 a2 = v_bf16_mul_acc32_b(hs2_q_vlm[64], kv0, 0, (float128){0}, 1, 0);
    float128 a3 = v_bf16_mul_acc32_b(hs2_q_vlm[96], kv0, 0, (float128){0}, 1, 0);
    for (int c = 1; c < 32; ++c) {
        bfloat128 kv = v_bf16_ld_tnsr_b((int5){0, c, phys, 0, 0}, comp_packed);
        a0 = v_bf16_mac_acc32_b(hs2_q_vlm[c],      kv, a0, 0, 1, 0);
        a1 = v_bf16_mac_acc32_b(hs2_q_vlm[32 + c], kv, a1, 0, 1, 0);
        a2 = v_bf16_mac_acc32_b(hs2_q_vlm[64 + c], kv, a2, 0, 1, 0);
        a3 = v_bf16_mac_acc32_b(hs2_q_vlm[96 + c], kv, a3, 0, 1, 0);
    }
    float64 tot = hs2_finish_packed_relu_sum(
        hs2_fold_pair_pack(a0, a1, hi_half),
        hs2_fold_pair_pack(a2, a3, hi_half));
    return hs2_mask_block_score(tot, l_blk, vis_l, lane_i);
}

#define HS2_PASS2_BLK_2TOK(TBI, VIS0, VIS1, LANE_I, HI_HALF, COMP_PACKED, OUT0, OUT1) do { \
    const int _phys = hs2_phys_slm[(TBI)];                                                 \
    if (_phys < 0) {                                                                       \
        (OUT0) = (float64)(-1e9f);                                                         \
        (OUT1) = (float64)(-1e9f);                                                         \
    } else {                                                                               \
        const int _lblk = hs2_lblk_slm[(TBI)];                                             \
        bfloat128 _kv0 = v_bf16_ld_tnsr_b((int5){0, 16, _phys, 0, 0}, (COMP_PACKED));      \
        float128 _a00 = v_bf16_mul_acc32_b(hs2_q_vlm[0],   _kv0, 0, (float128){0}, 1, 0);  \
        float128 _a01 = v_bf16_mul_acc32_b(hs2_q_vlm[16],  _kv0, 0, (float128){0}, 1, 0);  \
        float128 _a02 = v_bf16_mul_acc32_b(hs2_q_vlm[32],  _kv0, 0, (float128){0}, 1, 0);  \
        float128 _a03 = v_bf16_mul_acc32_b(hs2_q_vlm[48],  _kv0, 0, (float128){0}, 1, 0);  \
        float128 _a10 = v_bf16_mul_acc32_b(hs2_q_vlm[64],  _kv0, 0, (float128){0}, 1, 0);  \
        float128 _a11 = v_bf16_mul_acc32_b(hs2_q_vlm[80],  _kv0, 0, (float128){0}, 1, 0);  \
        float128 _a12 = v_bf16_mul_acc32_b(hs2_q_vlm[96],  _kv0, 0, (float128){0}, 1, 0);  \
        float128 _a13 = v_bf16_mul_acc32_b(hs2_q_vlm[112], _kv0, 0, (float128){0}, 1, 0);  \
        for (int _c = 1; _c < 16; ++_c) {                                                  \
            bfloat128 _kv = v_bf16_ld_tnsr_b((int5){0, 16 + _c, _phys, 0, 0}, (COMP_PACKED)); \
            _a00 = v_bf16_mac_acc32_b(hs2_q_vlm[_c],       _kv, _a00, 0, 1, 0);            \
            _a01 = v_bf16_mac_acc32_b(hs2_q_vlm[16 + _c],  _kv, _a01, 0, 1, 0);            \
            _a02 = v_bf16_mac_acc32_b(hs2_q_vlm[32 + _c],  _kv, _a02, 0, 1, 0);            \
            _a03 = v_bf16_mac_acc32_b(hs2_q_vlm[48 + _c],  _kv, _a03, 0, 1, 0);            \
            _a10 = v_bf16_mac_acc32_b(hs2_q_vlm[64 + _c],  _kv, _a10, 0, 1, 0);            \
            _a11 = v_bf16_mac_acc32_b(hs2_q_vlm[80 + _c],  _kv, _a11, 0, 1, 0);            \
            _a12 = v_bf16_mac_acc32_b(hs2_q_vlm[96 + _c],  _kv, _a12, 0, 1, 0);            \
            _a13 = v_bf16_mac_acc32_b(hs2_q_vlm[112 + _c], _kv, _a13, 0, 1, 0);            \
        }                                                                                  \
        float64 _tot0 = hs2_finish_packed_relu_sum(                                        \
            hs2_aux_vlm[(TBI) * 6 + 0] + hs2_fold_pair_pack(_a00, _a01, (HI_HALF)),        \
            hs2_aux_vlm[(TBI) * 6 + 1] + hs2_fold_pair_pack(_a02, _a03, (HI_HALF)));       \
        float64 _tot1 = hs2_finish_packed_relu_sum(                                        \
            hs2_aux_vlm[(TBI) * 6 + 2] + hs2_fold_pair_pack(_a10, _a11, (HI_HALF)),        \
            hs2_aux_vlm[(TBI) * 6 + 3] + hs2_fold_pair_pack(_a12, _a13, (HI_HALF)));       \
        (OUT0) = hs2_mask_block_score(_tot0, _lblk, (VIS0), (LANE_I));                     \
        (OUT1) = hs2_mask_block_score(_tot1, _lblk, (VIS1), (LANE_I));                     \
    }                                                                                      \
} while (0)

#define HS2_PASS2_BLK_3TOK(TBI, VIS0, VIS1, VIS2, LANE_I, HI_HALF, COMP_PACKED, OUT0, OUT1, OUT2) do { \
    const int _phys = hs2_phys_slm[(TBI)];                                                             \
    if (_phys < 0) {                                                                                   \
        (OUT0) = (float64)(-1e9f);                                                                     \
        (OUT1) = (float64)(-1e9f);                                                                     \
        (OUT2) = (float64)(-1e9f);                                                                     \
    } else {                                                                                           \
        const int _lblk = hs2_lblk_slm[(TBI)];                                                         \
        bfloat128 _kv0 = v_bf16_ld_tnsr_b((int5){0, 16, _phys, 0, 0}, (COMP_PACKED));                  \
        float128 _a00 = v_bf16_mul_acc32_b(hs2_q_vlm[0],   _kv0, 0, (float128){0}, 1, 0);              \
        float128 _a01 = v_bf16_mul_acc32_b(hs2_q_vlm[16],  _kv0, 0, (float128){0}, 1, 0);              \
        float128 _a02 = v_bf16_mul_acc32_b(hs2_q_vlm[32],  _kv0, 0, (float128){0}, 1, 0);              \
        float128 _a03 = v_bf16_mul_acc32_b(hs2_q_vlm[48],  _kv0, 0, (float128){0}, 1, 0);              \
        float128 _a10 = v_bf16_mul_acc32_b(hs2_q_vlm[64],  _kv0, 0, (float128){0}, 1, 0);              \
        float128 _a11 = v_bf16_mul_acc32_b(hs2_q_vlm[80],  _kv0, 0, (float128){0}, 1, 0);              \
        float128 _a12 = v_bf16_mul_acc32_b(hs2_q_vlm[96],  _kv0, 0, (float128){0}, 1, 0);              \
        float128 _a13 = v_bf16_mul_acc32_b(hs2_q_vlm[112], _kv0, 0, (float128){0}, 1, 0);              \
        float128 _a20 = v_bf16_mul_acc32_b(hs2_q_vlm[128], _kv0, 0, (float128){0}, 1, 0);              \
        float128 _a21 = v_bf16_mul_acc32_b(hs2_q_vlm[144], _kv0, 0, (float128){0}, 1, 0);              \
        float128 _a22 = v_bf16_mul_acc32_b(hs2_q_vlm[160], _kv0, 0, (float128){0}, 1, 0);              \
        float128 _a23 = v_bf16_mul_acc32_b(hs2_q_vlm[176], _kv0, 0, (float128){0}, 1, 0);              \
        for (int _c = 1; _c < 16; ++_c) {                                                              \
            bfloat128 _kv = v_bf16_ld_tnsr_b((int5){0, 16 + _c, _phys, 0, 0}, (COMP_PACKED));          \
            _a00 = v_bf16_mac_acc32_b(hs2_q_vlm[_c],       _kv, _a00, 0, 1, 0);                        \
            _a01 = v_bf16_mac_acc32_b(hs2_q_vlm[16 + _c],  _kv, _a01, 0, 1, 0);                        \
            _a02 = v_bf16_mac_acc32_b(hs2_q_vlm[32 + _c],  _kv, _a02, 0, 1, 0);                        \
            _a03 = v_bf16_mac_acc32_b(hs2_q_vlm[48 + _c],  _kv, _a03, 0, 1, 0);                        \
            _a10 = v_bf16_mac_acc32_b(hs2_q_vlm[64 + _c],  _kv, _a10, 0, 1, 0);                        \
            _a11 = v_bf16_mac_acc32_b(hs2_q_vlm[80 + _c],  _kv, _a11, 0, 1, 0);                        \
            _a12 = v_bf16_mac_acc32_b(hs2_q_vlm[96 + _c],  _kv, _a12, 0, 1, 0);                        \
            _a13 = v_bf16_mac_acc32_b(hs2_q_vlm[112 + _c], _kv, _a13, 0, 1, 0);                        \
            _a20 = v_bf16_mac_acc32_b(hs2_q_vlm[128 + _c], _kv, _a20, 0, 1, 0);                        \
            _a21 = v_bf16_mac_acc32_b(hs2_q_vlm[144 + _c], _kv, _a21, 0, 1, 0);                        \
            _a22 = v_bf16_mac_acc32_b(hs2_q_vlm[160 + _c], _kv, _a22, 0, 1, 0);                        \
            _a23 = v_bf16_mac_acc32_b(hs2_q_vlm[176 + _c], _kv, _a23, 0, 1, 0);                        \
        }                                                                                              \
        float64 _tot0 = hs2_finish_packed_relu_sum(                                                    \
            hs2_aux_vlm[(TBI) * 6 + 0] + hs2_fold_pair_pack(_a00, _a01, (HI_HALF)),                    \
            hs2_aux_vlm[(TBI) * 6 + 1] + hs2_fold_pair_pack(_a02, _a03, (HI_HALF)));                   \
        float64 _tot1 = hs2_finish_packed_relu_sum(                                                    \
            hs2_aux_vlm[(TBI) * 6 + 2] + hs2_fold_pair_pack(_a10, _a11, (HI_HALF)),                    \
            hs2_aux_vlm[(TBI) * 6 + 3] + hs2_fold_pair_pack(_a12, _a13, (HI_HALF)));                   \
        float64 _tot2 = hs2_finish_packed_relu_sum(                                                    \
            hs2_aux_vlm[(TBI) * 6 + 4] + hs2_fold_pair_pack(_a20, _a21, (HI_HALF)),                    \
            hs2_aux_vlm[(TBI) * 6 + 5] + hs2_fold_pair_pack(_a22, _a23, (HI_HALF)));                   \
        (OUT0) = hs2_mask_block_score(_tot0, _lblk, (VIS0), (LANE_I));                                 \
        (OUT1) = hs2_mask_block_score(_tot1, _lblk, (VIS1), (LANE_I));                                 \
        (OUT2) = hs2_mask_block_score(_tot2, _lblk, (VIS2), (LANE_I));                                 \
    }                                                                                                  \
} while (0)

void main(tensor q_idx, tensor comp_packed, tensor bt, tensor vis_groups,
          tensor cand_blks, tensor fine_scores,
          int bsz, int seq_len, int max_blks, int num_blks_p1,
          int cand_k, int num_chunks, int shared_v) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const uint64 lane_u = read_lane_id_4b_b();
    const int64 lane_i = (int64)lane_u;
    const bool64 hi_half = v_i32_cmp_geq_b(lane_i, 32, 0, (bool64){0}, 1, 0);
    const int max_grps = max_blks * 32;
    const float64 neg_inf = (float64)(-1e9f);

    if (num_chunks < 1) num_chunks = 1;
    int raw_bpc = (cand_k + num_chunks - 1) / num_chunks;
    if (raw_bpc < 1) raw_bpc = 1;
    const int bpc = (raw_bpc + 1) & ~1;

    for (int b = begin[1]; b < end[1] && b < bsz; ++b) {
        if (shared_v != 0) {
            int vis_max = 0;
            for (int l = 0; l < seq_len; ++l) {
                int vl = s_i32_ld_g((__global__ int*)gen_addr((int5){l, b, 0, 0, 0}, vis_groups));
                if (vl > max_grps) vl = max_grps;
                if (vl > vis_max) vis_max = vl;
            }
            if (vis_max <= 512) continue;
        }

        int wrote_shared = 0;
        for (int l0 = 0; l0 < seq_len; l0 += 3) {
            const int lt = (seq_len - l0 < 3) ? (seq_len - l0) : 3;

            int act_ls[3] = {0, 0, 0};
            int act_vis[3] = {0, 0, 0};
            int act_cnt = 0;
            for (int li = 0; li < lt; ++li) {
                int vl = s_i32_ld_g((__global__ int*)gen_addr((int5){l0 + li, b, 0, 0, 0}, vis_groups));
                if (vl > max_grps) vl = max_grps;
                if ((shared_v != 0 && vl > 0) || (shared_v == 0 && vl > 512)) {
                    act_ls[act_cnt] = l0 + li;
                    act_vis[act_cnt] = vl;
                    ++act_cnt;
                }
            }
            if (act_cnt == 0) continue;

            const int merge_prev = (shared_v != 0 && wrote_shared != 0);
            if (merge_prev) {
                cache_flush(0, 1, 0);
            }

            int q_slm_loaded = 0;
            int q1_vlm_loaded = 0;

            for (int cid = begin[0]; cid < end[0] && cid < num_chunks; ++cid) {
                const int k_start = cid * bpc;
                if (k_start >= cand_k) continue;
                int k_end = k_start + bpc;
                if (k_end > cand_k) k_end = cand_k;

                if (act_cnt == 1) {
                    const int l = act_ls[0];
                    const int vis_l = act_vis[0];
                    if (!q1_vlm_loaded) {
                        for (int h = 0; h < 4; ++h) {
                            for (int c = 0; c < 32; ++c) {
                                unsigned int p01 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     h, l, b, 0}, q_idx));
                                unsigned int p23 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, h, l, b, 0}, q_idx));
                                uint64 qv = v_u32_mov_b(p01, 0, (uint64){0}, 1, 0);
                                qv = v_u32_mov_vb(p23, 0, qv, hi_half, 0);
                                hs2_q_vlm[h * 32 + c] = (bfloat128)qv;
                            }
                        }
                        q1_vlm_loaded = 1;
                    }

                    for (int k = k_start; k < k_end; k += 2) {
                        int l_blk0 = s_i32_ld_g((__global__ int*)gen_addr((int5){k, b, 0, 0, 0}, cand_blks));
                        float64 tot0 = hs2_score_single_blk(
                            l_blk0, b, max_blks, num_blks_p1, vis_l, lane_i, hi_half, bt, comp_packed);
                        float64 tot1 = neg_inf;
                        if (k + 1 < k_end) {
                            int l_blk1 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 1, b, 0, 0, 0}, cand_blks));
                            tot1 = hs2_score_single_blk(
                                l_blk1, b, max_blks, num_blks_p1, vis_l, lane_i, hi_half, bt, comp_packed);
                        }
                        if (shared_v != 0) {
                            hs2_emit_pair_score_merge(tot0, tot1, k, b, merge_prev, hi_half, fine_scores);
                        } else {
                            hs2_emit_pair_score(tot0, tot1, k, l, b, hi_half, fine_scores);
                        }
                    }
                    continue;
                }

                if (!q_slm_loaded) {
                    for (int ai = 0; ai < act_cnt; ++ai) {
                        hs2_load_q_slm_tok(q_idx, b, act_ls[ai], ai);
                    }
                    q_slm_loaded = 1;
                }

                for (int tb0 = k_start; tb0 < k_end; tb0 += 16) {
                    int tb1 = tb0 + 16;
                    if (tb1 > k_end) tb1 = k_end;
                    const int n_tb = tb1 - tb0;

                    // --- Pass 1: chunks c = 0..15 (cache cand_blks logical & phys IDs in SLM) ---
                    hs2_broadcast_q_half_from_slm(act_cnt, 0, hi_half);
                    for (int tbi = 0; tbi < n_tb; ++tbi) {
                        int l_blk = s_i32_ld_g((__global__ int*)gen_addr((int5){tb0 + tbi, b, 0, 0, 0}, cand_blks));
                        if (l_blk < 0 || l_blk >= max_blks) {
                            hs2_lblk_slm[tbi] = -1;
                            hs2_phys_slm[tbi] = -1;
                            continue;
                        }
                        hs2_lblk_slm[tbi] = l_blk;
                        int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){l_blk, b, 0, 0, 0}, bt));
                        if (phys < 0 || phys >= num_blks_p1) phys = 0;
                        hs2_phys_slm[tbi] = phys;

                        bfloat128 kv0 = v_bf16_ld_tnsr_b((int5){0, 0, phys, 0, 0}, comp_packed);
                        float128 a00 = v_bf16_mul_acc32_b(hs2_q_vlm[0],   kv0, 0, (float128){0}, 1, 0);
                        float128 a01 = v_bf16_mul_acc32_b(hs2_q_vlm[16],  kv0, 0, (float128){0}, 1, 0);
                        float128 a02 = v_bf16_mul_acc32_b(hs2_q_vlm[32],  kv0, 0, (float128){0}, 1, 0);
                        float128 a03 = v_bf16_mul_acc32_b(hs2_q_vlm[48],  kv0, 0, (float128){0}, 1, 0);
                        float128 a10 = v_bf16_mul_acc32_b(hs2_q_vlm[64],  kv0, 0, (float128){0}, 1, 0);
                        float128 a11 = v_bf16_mul_acc32_b(hs2_q_vlm[80],  kv0, 0, (float128){0}, 1, 0);
                        float128 a12 = v_bf16_mul_acc32_b(hs2_q_vlm[96],  kv0, 0, (float128){0}, 1, 0);
                        float128 a13 = v_bf16_mul_acc32_b(hs2_q_vlm[112], kv0, 0, (float128){0}, 1, 0);
                        if (act_cnt == 3) {
                            float128 a20 = v_bf16_mul_acc32_b(hs2_q_vlm[128], kv0, 0, (float128){0}, 1, 0);
                            float128 a21 = v_bf16_mul_acc32_b(hs2_q_vlm[144], kv0, 0, (float128){0}, 1, 0);
                            float128 a22 = v_bf16_mul_acc32_b(hs2_q_vlm[160], kv0, 0, (float128){0}, 1, 0);
                            float128 a23 = v_bf16_mul_acc32_b(hs2_q_vlm[176], kv0, 0, (float128){0}, 1, 0);
                            for (int c = 1; c < 16; ++c) {
                                bfloat128 kv = v_bf16_ld_tnsr_b((int5){0, c, phys, 0, 0}, comp_packed);
                                a00 = v_bf16_mac_acc32_b(hs2_q_vlm[c],       kv, a00, 0, 1, 0);
                                a01 = v_bf16_mac_acc32_b(hs2_q_vlm[16 + c],  kv, a01, 0, 1, 0);
                                a02 = v_bf16_mac_acc32_b(hs2_q_vlm[32 + c],  kv, a02, 0, 1, 0);
                                a03 = v_bf16_mac_acc32_b(hs2_q_vlm[48 + c],  kv, a03, 0, 1, 0);
                                a10 = v_bf16_mac_acc32_b(hs2_q_vlm[64 + c],  kv, a10, 0, 1, 0);
                                a11 = v_bf16_mac_acc32_b(hs2_q_vlm[80 + c],  kv, a11, 0, 1, 0);
                                a12 = v_bf16_mac_acc32_b(hs2_q_vlm[96 + c],  kv, a12, 0, 1, 0);
                                a13 = v_bf16_mac_acc32_b(hs2_q_vlm[112 + c], kv, a13, 0, 1, 0);
                                a20 = v_bf16_mac_acc32_b(hs2_q_vlm[128 + c], kv, a20, 0, 1, 0);
                                a21 = v_bf16_mac_acc32_b(hs2_q_vlm[144 + c], kv, a21, 0, 1, 0);
                                a22 = v_bf16_mac_acc32_b(hs2_q_vlm[160 + c], kv, a22, 0, 1, 0);
                                a23 = v_bf16_mac_acc32_b(hs2_q_vlm[176 + c], kv, a23, 0, 1, 0);
                            }
                            hs2_aux_vlm[tbi * 6 + 0] = hs2_fold_pair_pack(a00, a01, hi_half);
                            hs2_aux_vlm[tbi * 6 + 1] = hs2_fold_pair_pack(a02, a03, hi_half);
                            hs2_aux_vlm[tbi * 6 + 2] = hs2_fold_pair_pack(a10, a11, hi_half);
                            hs2_aux_vlm[tbi * 6 + 3] = hs2_fold_pair_pack(a12, a13, hi_half);
                            hs2_aux_vlm[tbi * 6 + 4] = hs2_fold_pair_pack(a20, a21, hi_half);
                            hs2_aux_vlm[tbi * 6 + 5] = hs2_fold_pair_pack(a22, a23, hi_half);
                        } else {
                            for (int c = 1; c < 16; ++c) {
                                bfloat128 kv = v_bf16_ld_tnsr_b((int5){0, c, phys, 0, 0}, comp_packed);
                                a00 = v_bf16_mac_acc32_b(hs2_q_vlm[c],       kv, a00, 0, 1, 0);
                                a01 = v_bf16_mac_acc32_b(hs2_q_vlm[16 + c],  kv, a01, 0, 1, 0);
                                a02 = v_bf16_mac_acc32_b(hs2_q_vlm[32 + c],  kv, a02, 0, 1, 0);
                                a03 = v_bf16_mac_acc32_b(hs2_q_vlm[48 + c],  kv, a03, 0, 1, 0);
                                a10 = v_bf16_mac_acc32_b(hs2_q_vlm[64 + c],  kv, a10, 0, 1, 0);
                                a11 = v_bf16_mac_acc32_b(hs2_q_vlm[80 + c],  kv, a11, 0, 1, 0);
                                a12 = v_bf16_mac_acc32_b(hs2_q_vlm[96 + c],  kv, a12, 0, 1, 0);
                                a13 = v_bf16_mac_acc32_b(hs2_q_vlm[112 + c], kv, a13, 0, 1, 0);
                            }
                            hs2_aux_vlm[tbi * 6 + 0] = hs2_fold_pair_pack(a00, a01, hi_half);
                            hs2_aux_vlm[tbi * 6 + 1] = hs2_fold_pair_pack(a02, a03, hi_half);
                            hs2_aux_vlm[tbi * 6 + 2] = hs2_fold_pair_pack(a10, a11, hi_half);
                            hs2_aux_vlm[tbi * 6 + 3] = hs2_fold_pair_pack(a12, a13, hi_half);
                        }
                    }

                    // --- Pass 2: chunks c = 16..31, emitting aligned even/odd block pairs (64 FP32 = 256B) ---
                    hs2_broadcast_q_half_from_slm(act_cnt, 16, hi_half);
                    if (act_cnt == 3) {
                        for (int j = 0; j < n_tb; j += 2) {
                            float64 ev0, ev1, ev2;
                            float64 od0 = neg_inf, od1 = neg_inf, od2 = neg_inf;
                            HS2_PASS2_BLK_3TOK(j, act_vis[0], act_vis[1], act_vis[2], lane_i, hi_half, comp_packed, ev0, ev1, ev2);
                            if (j + 1 < n_tb) {
                                HS2_PASS2_BLK_3TOK(j + 1, act_vis[0], act_vis[1], act_vis[2], lane_i, hi_half, comp_packed, od0, od1, od2);
                            }
                            if (shared_v != 0) {
                                float64 ev = v_f32_max_b(v_f32_max_b(ev0, ev1, 0, ev0, 1, 0), ev2, 0, ev2, 1, 0);
                                float64 od = v_f32_max_b(v_f32_max_b(od0, od1, 0, od0, 1, 0), od2, 0, od2, 1, 0);
                                hs2_emit_pair_score_merge(ev, od, tb0 + j, b, merge_prev, hi_half, fine_scores);
                            } else {
                                hs2_emit_pair_score(ev0, od0, tb0 + j, act_ls[0], b, hi_half, fine_scores);
                                hs2_emit_pair_score(ev1, od1, tb0 + j, act_ls[1], b, hi_half, fine_scores);
                                hs2_emit_pair_score(ev2, od2, tb0 + j, act_ls[2], b, hi_half, fine_scores);
                            }
                        }
                    } else {
                        for (int j = 0; j < n_tb; j += 2) {
                            float64 ev0, ev1;
                            float64 od0 = neg_inf, od1 = neg_inf;
                            HS2_PASS2_BLK_2TOK(j, act_vis[0], act_vis[1], lane_i, hi_half, comp_packed, ev0, ev1);
                            if (j + 1 < n_tb) {
                                HS2_PASS2_BLK_2TOK(j + 1, act_vis[0], act_vis[1], lane_i, hi_half, comp_packed, od0, od1);
                            }
                            if (shared_v != 0) {
                                float64 ev = v_f32_max_b(ev0, ev1, 0, ev0, 1, 0);
                                float64 od = v_f32_max_b(od0, od1, 0, od0, 1, 0);
                                hs2_emit_pair_score_merge(ev, od, tb0 + j, b, merge_prev, hi_half, fine_scores);
                            } else {
                                hs2_emit_pair_score(ev0, od0, tb0 + j, act_ls[0], b, hi_half, fine_scores);
                                hs2_emit_pair_score(ev1, od1, tb0 + j, act_ls[1], b, hi_half, fine_scores);
                            }
                        }
                    }
                }
            }
            if (shared_v != 0) wrote_shared = 1;
        }
    }
}
