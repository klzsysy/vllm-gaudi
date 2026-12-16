// SPDX-License-Identifier: Apache-2.0
// 24-TPC Strictly 0-LUT Exact Tie-Breaking BF16 Vocab Argmax!
//   mode == 0: 24-core 2D split [n_chunks, M] scans logits_bf16 [V_vocab, M].
//              When n_chunks == 1 writes out_argmax [M] directly;
//              when n_chunks > 1 writes part_val [64, M] & part_idx [64, M].
//   mode == 1: M-core Stage-2 reduction over n_chunks (<= 24) -> out_argmax [M].
// Tie-breaking: smallest token index wins (100% bit-exact with torch.argmax(dim=-1)).
#include "direct_common.h"

#define ARGMAX_STEP(v, ix, ov, oi) do {                                             \
    bool64 _tk = v_f32_cmp_grt_b((ov), (v), 0, (bool64){0}, 1, 0) |                 \
                 (v_f32_cmp_eq_b((ov), (v), 0, (bool64){0}, 1, 0) &                 \
                  v_i32_cmp_less_b((oi), (ix), 0, (bool64){0}, 1, 0));              \
    (v) = v_f32_mov_vb((ov), 0, (v), _tk, 0);                                       \
    (ix) = v_i32_mov_vb((oi), 0, (ix), _tk, 0);                                     \
} while (0)

#define ARGMAX_REDUCE64(v, ix, ms8, ms4, ms2, ms1) do {                             \
    {                                                                               \
        float64 _ov = v_f32_mov_dual_group_all_b((v), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
        int64 _oi = v_i32_mov_dual_group_all_b((ix), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);  \
        ARGMAX_STEP(v, ix, _ov, _oi);                                               \
    }                                                                               \
    {                                                                               \
        float64 _ov = v_f32_mov_dual_group_all_b((v), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
        int64 _oi = v_i32_mov_dual_group_all_b((ix), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);  \
        ARGMAX_STEP(v, ix, _ov, _oi);                                               \
    }                                                                               \
    {                                                                               \
        float64 _ov = v_f32_shuffle_b((v), (ms8), 0, 0);                            \
        int64 _oi = v_i32_shuffle_b((ix), (ms8), 0, 0);                             \
        ARGMAX_STEP(v, ix, _ov, _oi);                                               \
    }                                                                               \
    {                                                                               \
        float64 _ov = v_f32_shuffle_b((v), (ms4), 0, 0);                            \
        int64 _oi = v_i32_shuffle_b((ix), (ms4), 0, 0);                             \
        ARGMAX_STEP(v, ix, _ov, _oi);                                               \
    }                                                                               \
    {                                                                               \
        float64 _ov = v_f32_shuffle_b((v), (ms2), 0, 0);                            \
        int64 _oi = v_i32_shuffle_b((ix), (ms2), 0, 0);                             \
        ARGMAX_STEP(v, ix, _ov, _oi);                                               \
    }                                                                               \
    {                                                                               \
        float64 _ov = v_f32_shuffle_b((v), (ms1), 0, 0);                            \
        int64 _oi = v_i32_shuffle_b((ix), (ms1), 0, 0);                             \
        ARGMAX_STEP(v, ix, _ov, _oi);                                               \
    }                                                                               \
} while (0)

static inline float64 argmax_ld_bf16_linear_f32_l0cs(int5 pos, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(pos, t, SW_L0CS | SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, (float64)0.0f, 1, 0);
}

void main(tensor logits_bf16, tensor part_val, tensor part_idx, tensor out_argmax,
          int mode, int M, int vocab_size, int n_chunks) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int64 lane_i = (int64)read_lane_id_4b_b();
    const uint64 lid = as_uint64(lane_i);
    const uint64 l8 = lid & 7u;
    const uint64 grp = (lid & 8u) << 2;
    const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
    const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);
    const float64 neg_inf = as_float64((int64)0xFF800000);
    const int64 sent_idx = (int64)vocab_size;

    if (mode == 0) {
        const int total_w = M * n_chunks;
        const int lim = (end[0] < total_w) ? end[0] : total_w;
        const int n_vecs = (vocab_size + 127) >> 7;
        const int v_per = (n_vecs + n_chunks - 1) / n_chunks;

        #pragma loop_unroll(1)
        for (int wid = begin[0]; wid < lim; ++wid) {
            const int row = wid / n_chunks;
            const int ci = wid - row * n_chunks;
            int v0 = ci * v_per;
            int v1 = v0 + v_per;
            if (v0 > n_vecs) v0 = n_vecs;
            if (v1 > n_vecs) v1 = n_vecs;

            float64 max_0 = neg_inf;
            int64 idx_0 = sent_idx;
            float64 max_1 = neg_inf;
            int64 idx_1 = sent_idx;

            #pragma loop_unroll(1)
            for (int v = v0; v < v1; ++v) {
                const int c0 = v << 7;
                const int c1 = c0 + 64;
                float64 f0 = argmax_ld_bf16_linear_f32_l0cs((int5){c0, row, 0, 0, 0}, logits_bf16);
                float64 f1 = argmax_ld_bf16_linear_f32_l0cs((int5){c1, row, 0, 0, 0}, logits_bf16);
                int64 i0 = lane_i + c0;
                int64 i1 = lane_i + c1;
                if (c0 + 128 > vocab_size) {
                    bool64 v0m = v_i32_cmp_less_b(i0, vocab_size, 0, (bool64){0}, 1, 0);
                    bool64 v1m = v_i32_cmp_less_b(i1, vocab_size, 0, (bool64){0}, 1, 0);
                    f0 = v_f32_mov_vb(f0, 0, neg_inf, v0m, 0);
                    f1 = v_f32_mov_vb(f1, 0, neg_inf, v1m, 0);
                    i0 = v_i32_mov_vb(i0, 0, sent_idx, v0m, 0);
                    i1 = v_i32_mov_vb(i1, 0, sent_idx, v1m, 0);
                }
                if (v == v0) {
                    max_0 = f0;
                    idx_0 = i0;
                    max_1 = f1;
                    idx_1 = i1;
                } else {
                    bool64 g0 = v_f32_cmp_grt_b(f0, max_0, 0, (bool64){0}, 1, 0);
                    max_0 = v_f32_mov_vb(f0, 0, max_0, g0, 0);
                    idx_0 = v_i32_mov_vb(i0, 0, idx_0, g0, 0);

                    bool64 g1 = v_f32_cmp_grt_b(f1, max_1, 0, (bool64){0}, 1, 0);
                    max_1 = v_f32_mov_vb(f1, 0, max_1, g1, 0);
                    idx_1 = v_i32_mov_vb(i1, 0, idx_1, g1, 0);
                }
            }

            ARGMAX_STEP(max_0, idx_0, max_1, idx_1);
            float64 bv = max_0;
            int64 bi = idx_0;
            ARGMAX_REDUCE64(bv, bi, ms8, ms4, ms2, ms1);

            if (n_chunks == 1) {
                bi = v_i32_sel_eq_i32_b(bi, sent_idx, 0, bi, 0, bi, 1, 0);
                v_i32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, out_argmax, bi, 0, 0);
            } else {
                v_f32_st_tnsr_partial((int5){ci, row, 0, 0, 0}, part_val, bv, 0, 0);
                v_i32_st_tnsr_partial((int5){ci, row, 0, 0, 0}, part_idx, bi, 0, 0);
            }
        }
        return;
    }

    // mode == 1: Stage-2 reduction across n_chunks (<= 24 <= 64) per row
    const int lim = (end[0] < M) ? end[0] : M;
    const bool64 valid_c = v_i32_cmp_less_b(lane_i, n_chunks, 0, (bool64){0}, 1, 0);
    #pragma loop_unroll(1)
    for (int row = begin[0]; row < lim; ++row) {
        float64 bv = v_f32_ld_tnsr_b((int5){0, row, 0, 0, 0}, part_val);
        int64 bi = v_i32_ld_tnsr_b((int5){0, row, 0, 0, 0}, part_idx);
        bv = v_f32_mov_vb(bv, 0, neg_inf, valid_c, 0);
        bi = v_i32_mov_vb(bi, 0, sent_idx, valid_c, 0);
        ARGMAX_REDUCE64(bv, bi, ms8, ms4, ms2, ms1);
        bi = v_i32_sel_eq_i32_b(bi, sent_idx, 0, bi, 0, bi, 1, 0);
        v_i32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, out_argmax, bi, 0, 0);
    }
}
