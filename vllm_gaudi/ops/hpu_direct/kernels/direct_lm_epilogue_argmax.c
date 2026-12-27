// SPDX-License-Identifier: Apache-2.0
// 24-TPC Strictly 0-LUT Fused FP8 lm_head Epilogue + Exact Tie-Breaking Argmax!
// Eliminates writing/reading [M, V_vocab] BF16 logits in HBM (zero writes to h_idx_scratch).
//   mode == 0 (per MME tile ni = 0..n_tiles-1, n_act <= 32768):
//     Computes exact same BF16 dequant as direct_fp8_epilogue.c mode 5 in VRF:
//       lg = bf16(y_raw[row, loc_c] * bf16(bf16(w_scale[col_base + loc_c]) * bf16(x_scale[row])))
//     Reduces each worker slice (row, ci) in 128-wide 2x-unrolled BF16+U16 VRF,
//     merges across tiles in tiny SRAM part_val/part_idx [64, M], and when
//     (tile_flags & 2) && (n_chunks == 1) writes out_argmax[row] directly (skipping mode 1!).
//   mode == 1 (M cores, after final tile when n_chunks > 1):
//     Reduces n_chunks (<= 24) partials per row with exact smallest-index tie-breaking
//     and writes out_argmax[row].
#include "direct_common.h"

#define LM_ARGMAX_STEP(v, ix, ov, oi) do {                                          \
    bool64 _tk = v_f32_cmp_grt_b((ov), (v), 0, (bool64){0}, 1, 0) |                 \
                 (v_f32_cmp_eq_b((ov), (v), 0, (bool64){0}, 1, 0) &                 \
                  v_i32_cmp_less_b((oi), (ix), 0, (bool64){0}, 1, 0));              \
    (v) = v_f32_mov_vb((ov), 0, (v), _tk, 0);                                       \
    (ix) = v_i32_mov_vb((oi), 0, (ix), _tk, 0);                                     \
} while (0)

#define LM_ARGMAX_REDUCE64(v, ix, ms8, ms4, ms2, ms1) do {                          \
    {                                                                               \
        float64 _ov = v_f32_mov_dual_group_all_b((v), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
        int64 _oi = v_i32_mov_dual_group_all_b((ix), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);  \
        LM_ARGMAX_STEP(v, ix, _ov, _oi);                                            \
    }                                                                               \
    {                                                                               \
        float64 _ov = v_f32_mov_dual_group_all_b((v), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
        int64 _oi = v_i32_mov_dual_group_all_b((ix), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);  \
        LM_ARGMAX_STEP(v, ix, _ov, _oi);                                            \
    }                                                                               \
    {                                                                               \
        float64 _ov = v_f32_shuffle_b((v), (ms8), 0, 0);                            \
        int64 _oi = v_i32_shuffle_b((ix), (ms8), 0, 0);                             \
        LM_ARGMAX_STEP(v, ix, _ov, _oi);                                            \
    }                                                                               \
    {                                                                               \
        float64 _ov = v_f32_shuffle_b((v), (ms4), 0, 0);                            \
        int64 _oi = v_i32_shuffle_b((ix), (ms4), 0, 0);                             \
        LM_ARGMAX_STEP(v, ix, _ov, _oi);                                            \
    }                                                                               \
    {                                                                               \
        float64 _ov = v_f32_shuffle_b((v), (ms2), 0, 0);                            \
        int64 _oi = v_i32_shuffle_b((ix), (ms2), 0, 0);                             \
        LM_ARGMAX_STEP(v, ix, _ov, _oi);                                            \
    }                                                                               \
    {                                                                               \
        float64 _ov = v_f32_shuffle_b((v), (ms1), 0, 0);                            \
        int64 _oi = v_i32_shuffle_b((ix), (ms1), 0, 0);                             \
        LM_ARGMAX_STEP(v, ix, _ov, _oi);                                            \
    }                                                                               \
} while (0)

void main(tensor y_raw, tensor x_scale, tensor w_scale,
          tensor part_val, tensor part_idx, tensor out_argmax,
          int mode, int M, int vocab_size, int col_base, int n_act,
          int n_chunks, int tile_flags) {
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
        if (begin[0] >= lim) return;

        const bfloat128 z_bf = {0};
        const bfloat128 neg_inf_bf = as_bfloat128((short128)(short)0xFF80);
        const ushort128 sent_u16 = (ushort128)(unsigned short)32768u;
        const ushort128 lane16 = v_convert_u32_to_u16_all_b(
            (uint128){lid, lid + 64u}, SW_LINEAR, (ushort128){0}, 1, 0);
        const ushort128 n_act_u16 = (ushort128)(unsigned short)n_act;

        const int n_vecs = (n_act + 127) >> 7;
        const int n_full = n_act >> 7;
        const int v_per = (n_vecs + n_chunks - 1) / n_chunks;
        const int is_first_tile = tile_flags & 1;
        const int is_last_tile = (tile_flags >> 1) & 1;

        int prev_row = -1;
        bfloat128 xsc_b = z_bf;

        #pragma loop_unroll(1)
        for (int wid = begin[0]; wid < lim; ++wid) {
            const int row = wid / n_chunks;
            const int ci = wid - row * n_chunks;
            if (row != prev_row) {
                float64 xsc = d_bcast_lane64(v_f32_ld_tnsr_b((int5){row, 0, 0, 0, 0}, x_scale), 0);
                xsc_b = v_convert_f32_to_bf16_all_b((float128){xsc, xsc}, SW_RHNE, z_bf, 1, 0);
                prev_row = row;
            }

            int v0 = ci * v_per;
            int v1 = v0 + v_per;
            if (v0 > n_vecs) v0 = n_vecs;
            if (v1 > n_vecs) v1 = n_vecs;

            bfloat128 max_a = neg_inf_bf;
            ushort128 idx_a = sent_u16;
            bfloat128 max_b = neg_inf_bf;
            ushort128 idx_b = sent_u16;

            int v = v0;
            const int v1_full = (v1 < n_full) ? v1 : n_full;

            // Fast 2x-unrolled hot loop over full 128-column vectors (hides 6-cycle VPU latency!)
            if (v + 1 < v1_full) {
                const int loc0 = v << 7;
                const int loc1 = loc0 + 128;
                bfloat128 ws0 = d_ld_f32_scale_as_bf128(col_base + loc0, 0, w_scale);
                bfloat128 ws1 = d_ld_f32_scale_as_bf128(col_base + loc1, 0, w_scale);
                bfloat128 y0 = v_bf16_ld_tnsr_b((int5){loc0, row, 0, 0, 0}, y_raw);
                bfloat128 y1 = v_bf16_ld_tnsr_b((int5){loc1, row, 0, 0, 0}, y_raw);
                bfloat128 s0 = v_bf16_mul_b(ws0, xsc_b, 0, z_bf, 1, 0);
                bfloat128 s1 = v_bf16_mul_b(ws1, xsc_b, 0, z_bf, 1, 0);
                max_a = v_bf16_mul_b(y0, s0, 0, z_bf, 1, 0);
                max_b = v_bf16_mul_b(y1, s1, 0, z_bf, 1, 0);
                idx_a = (ushort128)(unsigned short)loc0 + lane16;
                idx_b = (ushort128)(unsigned short)loc1 + lane16;
                v += 2;

                #pragma loop_unroll(1)
                for (; v + 1 < v1_full; v += 2) {
                    const int lc0 = v << 7;
                    const int lc1 = lc0 + 128;
                    bfloat128 w0 = d_ld_f32_scale_as_bf128(col_base + lc0, 0, w_scale);
                    bfloat128 w1 = d_ld_f32_scale_as_bf128(col_base + lc1, 0, w_scale);
                    bfloat128 yv0 = v_bf16_ld_tnsr_b((int5){lc0, row, 0, 0, 0}, y_raw);
                    bfloat128 yv1 = v_bf16_ld_tnsr_b((int5){lc1, row, 0, 0, 0}, y_raw);
                    bfloat128 sc0 = v_bf16_mul_b(w0, xsc_b, 0, z_bf, 1, 0);
                    bfloat128 sc1 = v_bf16_mul_b(w1, xsc_b, 0, z_bf, 1, 0);
                    bfloat128 lg0 = v_bf16_mul_b(yv0, sc0, 0, z_bf, 1, 0);
                    bfloat128 lg1 = v_bf16_mul_b(yv1, sc1, 0, z_bf, 1, 0);
                    bool128 gt0 = v_bf16_cmp_grt_b(lg0, max_a, 0, (bool128){0}, 1, 0);
                    bool128 gt1 = v_bf16_cmp_grt_b(lg1, max_b, 0, (bool128){0}, 1, 0);
                    max_a = v_bf16_mov_vb(lg0, 0, max_a, gt0, 0);
                    max_b = v_bf16_mov_vb(lg1, 0, max_b, gt1, 0);
                    idx_a = v_u16_mov_vb((ushort128)(unsigned short)lc0 + lane16, 0, idx_a, gt0, 0);
                    idx_b = v_u16_mov_vb((ushort128)(unsigned short)lc1 + lane16, 0, idx_b, gt1, 0);
                }
            }

            // Remainder full vector (if odd count) and/or partial tail vector (loc_c + 128 > n_act)
            #pragma loop_unroll(1)
            for (; v < v1; ++v) {
                const int lc = v << 7;
                bfloat128 ws = d_ld_f32_scale_as_bf128(col_base + lc, 0, w_scale);
                bfloat128 yv = v_bf16_ld_tnsr_b((int5){lc, row, 0, 0, 0}, y_raw);
                bfloat128 sc = v_bf16_mul_b(ws, xsc_b, 0, z_bf, 1, 0);
                bfloat128 lg = v_bf16_mul_b(yv, sc, 0, z_bf, 1, 0);
                ushort128 ci16 = (ushort128)(unsigned short)lc + lane16;
                if (lc + 128 > n_act) {
                    bool128 vm = v_u16_cmp_less_b(ci16, n_act_u16, 0, (bool128){0}, 1, 0);
                    lg = v_bf16_mov_vb(lg, 0, neg_inf_bf, vm, 0);
                    ci16 = v_u16_mov_vb(ci16, 0, sent_u16, vm, 0);
                }
                if (v == v0) {
                    max_a = lg;
                    idx_a = ci16;
                } else {
                    bool128 gt = v_bf16_cmp_grt_b(lg, max_a, 0, (bool128){0}, 1, 0);
                    max_a = v_bf16_mov_vb(lg, 0, max_a, gt, 0);
                    idx_a = v_u16_mov_vb(ci16, 0, idx_a, gt, 0);
                }
            }

            // Unpack 128-lane (max_a, idx_a) & (max_b, idx_b) with identical non-linear lane map!
            float128 fa = v_convert_bf16_to_f32_all_b(max_a, 0, (float128){0}, 1, 0);
            uint128  ua = v_convert_u16_to_u32_all_b(idx_a, 0, (uint128){0}, 1, 0);
            float128 fb = v_convert_bf16_to_f32_all_b(max_b, 0, (float128){0}, 1, 0);
            uint128  ub = v_convert_u16_to_u32_all_b(idx_b, 0, (uint128){0}, 1, 0);

            int64 ia0 = as_int64(ua.v1) + col_base;
            int64 ia1 = as_int64(ua.v2) + col_base;
            int64 ib0 = as_int64(ub.v1) + col_base;
            int64 ib1 = as_int64(ub.v2) + col_base;
            ia0 = v_i32_mov_vb(sent_idx, 0, ia0, v_i32_cmp_geq_b(as_int64(ua.v1), 32768, 0, (bool64){0}, 1, 0), 0);
            ia1 = v_i32_mov_vb(sent_idx, 0, ia1, v_i32_cmp_geq_b(as_int64(ua.v2), 32768, 0, (bool64){0}, 1, 0), 0);
            ib0 = v_i32_mov_vb(sent_idx, 0, ib0, v_i32_cmp_geq_b(as_int64(ub.v1), 32768, 0, (bool64){0}, 1, 0), 0);
            ib1 = v_i32_mov_vb(sent_idx, 0, ib1, v_i32_cmp_geq_b(as_int64(ub.v2), 32768, 0, (bool64){0}, 1, 0), 0);

            float64 bv = fa.v1;
            int64   bi = ia0;
            LM_ARGMAX_STEP(bv, bi, fa.v2, ia1);
            LM_ARGMAX_STEP(bv, bi, fb.v1, ib0);
            LM_ARGMAX_STEP(bv, bi, fb.v2, ib1);
            LM_ARGMAX_REDUCE64(bv, bi, ms8, ms4, ms2, ms1);

            if (!is_first_tile) {
                float64 pv = v_f32_ld_tnsr_b((int5){ci, row, 0, 0, 0}, part_val);
                int64   pi = v_i32_ld_tnsr_b((int5){ci, row, 0, 0, 0}, part_idx);
                LM_ARGMAX_STEP(pv, pi, bv, bi);
                bv = pv;
                bi = pi;
            }

            if (is_last_tile && n_chunks == 1) {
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
        LM_ARGMAX_REDUCE64(bv, bi, ms8, ms4, ms2, ms1);
        bi = v_i32_sel_eq_i32_b(bi, sent_idx, 0, bi, 0, bi, 1, 0);
        v_i32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, out_argmax, bi, 0, 0);
    }
}
