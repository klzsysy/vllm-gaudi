// SPDX-License-Identifier: Apache-2.0
// 24-TPC Fused MoE W_rt_se [1408, M] Epilogue + Strictly 0-LUT FP32 Router Softmax + Top-8 + Renormalize!
//   cols 0..255    -> exact 0-LUT FP32 Softmax + butterfly Top-8 + Renorm -> topk_weights [8, M] + topk_ids [8, M]
//   cols 256..1279 -> SwiGLU + per-row FP8 quant -> se_act_fp8 [512, M] + se_act_sc [M] FP32
//   col  1280      -> se_gate_bf16 [1, M] BF16
// Strictly 0 VPU LUTs (zero lookup_1c/2c -> safe with 80 KiB VLM small_vlm=0!).
// Grid: [max(24, M), 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

__local__ bfloat128 rtse_wsc[10];  // cols 0..1279 BF16 w_scale
__local__ bfloat128 rtse_act[4];   // 512 BF16 SwiGLU activation
__local__ float64   rtse_exp[4];   // 256 FP32 router softmax probabilities

#define RTSE_ARGMAX_STEP(V, IDX, PV, PI) do {                                  \
    bool64 _gt = v_f32_cmp_grt_b((PV), (V), 0, (bool64){0}, 1, 0);             \
    bool64 _eq = v_f32_cmp_eq_b((PV), (V), 0, (bool64){0}, 1, 0);              \
    bool64 _lt = v_i32_cmp_less_vb((PI), (IDX), 0, (bool64){0}, _eq, 0);       \
    bool64 _tk = _gt | _lt;                                                    \
    (V)   = v_f32_mov_vb((PV), 0, (V),   _tk, 0);                              \
    (IDX) = v_i32_mov_vb((PI), 0, (IDX), _tk, 0);                              \
} while (0)

void main(tensor y_raw, tensor x_scale, tensor w_scale,
          tensor topk_weights, tensor topk_ids,
          tensor se_act_fp8, tensor se_act_sc, tensor se_gate_bf16,
          int M, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < M) ? end[0] : M;
    if (begin[0] >= lim) return;
    const bfloat128 z_bf = {0};
    const minifloat256 z_f8 = {0};
    const float inv_fp8_max = 1.0f / fp8_max;
    const bfloat fp8_max_b = (bfloat)fp8_max;
    const bfloat neg_fp8_max_b = (bfloat)(-fp8_max);
    const float neg_inf = -3.4028234e38f;

    const uint64 lid = as_uint64(read_lane_id_4b_b());
    const int64 lane_i = (int64)lid;
    const uint64 l8 = lid & 7u;
    const uint64 grp = (lid & 8u) << 2;
    const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
    const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);

    for (int j = 2; j < 10; ++j) {
        int c = j << 7;
        float64 w0 = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, w_scale);
        float64 w1 = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, w_scale);
        rtse_wsc[j] = v_convert_f32_to_bf16_all_b((float128){w0, w1}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
    }

    for (int m = begin[0]; m < lim; ++m) {
        float64 xsc = d_bcast_lane64(v_f32_ld_tnsr_b((int5){m, 0, 0, 0, 0}, x_scale), 0);

        // 1. Router logits [0..255] -> exact 0-LUT FP32 Softmax + butterfly Top-8 + Renormalize!
        float64 vmax = (float64)neg_inf;
        for (int j = 0; j < 4; ++j) {
            int c = j << 6;
            float64 yv = d_ld_bf16_linear_f32((int5){c, m, 0, 0, 0}, y_raw);
            float64 wv = v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, w_scale);
            float64 lv = yv * xsc * wv;
            rtse_exp[j] = lv;
            vmax = v_f32_max_b(vmax, lv, 0, vmax, 1, 0);
        }
        float64 row_max = v_f32_reduce_nolut_max(vmax);

        float64 cur_max = (float64)neg_inf;
        int64 cur_eid = (int64)0;
        for (int j = 0; j < 4; ++j) {
            float64 e = d_exp_nolut(rtse_exp[j] - row_max);
            rtse_exp[j] = e;
            bool64 gt = v_f32_cmp_grt_b(e, cur_max, 0, (bool64){0}, 1, 0);
            cur_max = v_f32_mov_vb(e, 0, cur_max, gt, 0);
            cur_eid = v_i32_mov_vb(lane_i + (j << 6), 0, cur_eid, gt, 0);
        }

        float64 win_vals = (float64)0.0f;
        int64 win_ids = (int64)0;
        float64 topk_sum = (float64)0.0f;
        #pragma loop_unroll(1)
        for (int t = 0; t < 8; ++t) {
            // Strictly 0-LUT 6-step butterfly argmax (exact deterministic tie-break on lowest eid!).
            float64 bv = cur_max;
            int64 bi = cur_eid;
            RTSE_ARGMAX_STEP(bv, bi,
                v_f32_mov_dual_group_all_b(bv, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0),
                v_i32_mov_dual_group_all_b(bi, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0));
            RTSE_ARGMAX_STEP(bv, bi,
                v_f32_mov_dual_group_all_b(bv, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0),
                v_i32_mov_dual_group_all_b(bi, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0));
            RTSE_ARGMAX_STEP(bv, bi, v_f32_shuffle_b(bv, ms8, 0, 0), v_i32_shuffle_b(bi, ms8, 0, 0));
            RTSE_ARGMAX_STEP(bv, bi, v_f32_shuffle_b(bv, ms4, 0, 0), v_i32_shuffle_b(bi, ms4, 0, 0));
            RTSE_ARGMAX_STEP(bv, bi, v_f32_shuffle_b(bv, ms2, 0, 0), v_i32_shuffle_b(bi, ms2, 0, 0));
            RTSE_ARGMAX_STEP(bv, bi, v_f32_shuffle_b(bv, ms1, 0, 0), v_i32_shuffle_b(bi, ms1, 0, 0));

            bool64 mt = v_i32_cmp_eq_b(lane_i, t, 0, (bool64){0}, 1, 0);
            win_vals = v_f32_mov_vb(bv, 0, win_vals, mt, 0);
            win_ids = v_i32_mov_vb(bi, 0, win_ids, mt, 0);
            topk_sum = topk_sum + bv;

            if (t < 7) {
                int64 win_lane = bi & 63;
                int64 win_vidx = bi >> 6;
                bool64 is_win = v_i32_cmp_eq_b(lane_i, win_lane, 0, (bool64){0}, 1, 0);
                float64 new_max = (float64)neg_inf;
                int64 new_eid = (int64)0;
                for (int j = 0; j < 4; ++j) {
                    float64 vj = rtse_exp[j];
                    bool64 is_hit = v_i32_cmp_eq_vb(win_vidx, j, 0, (bool64){0}, is_win, 0);
                    vj = v_f32_mov_vb(neg_inf, 0, vj, is_hit, 0);
                    rtse_exp[j] = vj;
                    bool64 gt = v_f32_cmp_grt_b(vj, new_max, 0, (bool64){0}, 1, 0);
                    new_max = v_f32_mov_vb(vj, 0, new_max, gt, 0);
                    new_eid = v_i32_mov_vb(lane_i + (j << 6), 0, new_eid, gt, 0);
                }
                cur_max = v_f32_mov_vb(new_max, 0, cur_max, is_win, 0);
                cur_eid = v_i32_mov_vb(new_eid, 0, cur_eid, is_win, 0);
            }
        }
        float64 inv_d = d_recip_nolut(v_f32_max_b(topk_sum, 1e-12f, 0, topk_sum, 1, 0));
        v_f32_st_tnsr((int5){0, m, 0, 0, 0}, topk_weights, win_vals * inv_d);
        v_i32_st_tnsr((int5){0, m, 0, 0, 0}, topk_ids, win_ids);

        // 2. SharedExpert gate_up [256..1279] -> SwiGLU + FP8 quant
        bfloat128 amax_b = z_bf;
        for (int j = 0; j < 4; ++j) {
            int cg = 256 + (j << 7);
            int cu = 768 + (j << 7);
            float128 gf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){cg, m, 0, 0, 0}, y_raw), 0, (float128){0}, 1, 0);
            float128 uf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){cu, m, 0, 0, 0}, y_raw), 0, (float128){0}, 1, 0);
            float128 wg = v_convert_bf16_to_f32_all_b(rtse_wsc[2 + j], 0, (float128){0}, 1, 0);
            float128 wu = v_convert_bf16_to_f32_all_b(rtse_wsc[6 + j], 0, (float128){0}, 1, 0);
            float64 a0 = d_silu_fast(gf.v1 * xsc * wg.v1) * (uf.v1 * xsc * wu.v1);
            float64 a1 = d_silu_fast(gf.v2 * xsc * wg.v2) * (uf.v2 * xsc * wu.v2);
            bfloat128 ab = v_convert_f32_to_bf16_all_b((float128){a0, a1}, SW_RHNE, z_bf, 1, 0);
            rtse_act[j] = ab;
            amax_b = v_bf16_max_b(amax_b, v_bf16_abs_b(ab, 0, z_bf, 1, 0), 0, amax_b, 1, 0);
        }
        float128 af = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(af.v1, af.v2, 0, af.v1, 1, 0));
        float64 sc = (amax + (float64)1e-8f) * (float64)inv_fp8_max;
        v_f32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, se_act_sc, sc, 0, 0);
        float64 inv_s = d_recip_fast(sc);
        bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, z_bf, 1, 0);
        for (int j = 0; j < 4; j += 2) {
            bfloat128 q0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(rtse_act[j],     inv_b, 0, z_bf, 1, 0), neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
            bfloat128 q1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(rtse_act[j + 1], inv_b, 0, z_bf, 1, 0), neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
            minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE, z_f8, 1, 0);
            v_f8_st_tnsr((int5){j << 7, m, 0, 0, 0}, se_act_fp8, q8);
        }

        // 3. SharedExpert gate scalar col 1280 -> BF16
        float64 wg_s = v_f32_ld_tnsr_b((int5){1280, 0, 0, 0, 0}, w_scale);
        float64 yg_s = d_ld_bf16_linear_f32((int5){1280, m, 0, 0, 0}, y_raw);
        float64 sg = yg_s * xsc * wg_s;
        bfloat128 sgb = v_convert_f32_to_bf16_all_b((float128){sg, sg}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
        v_bf16_st_tnsr_partial((int5){0, m, 0, 0, 0}, se_gate_bf16, sgb, 0, 0);
    }
}
