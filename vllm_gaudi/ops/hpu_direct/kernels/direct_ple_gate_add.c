// SPDX-License-Identifier: Apache-2.0
// 24-TPC Layer 1 PLE Gate + Norm + HC Combine + Post-Conv Residual Add!
//   mode == 0: Fused _ple_gate (exact match to HpuQwen4MoePLELayer._ple_gate):
//              key_val [10240, M] -> key [0..8191], val [8192..10239]; hyper [8192, M]
//              dot_c = sum(norm_key(key_c) * norm_query(hyper_c)) / sqrt(2048)
//              g_c = sigmoid(sign(dot_c) * sqrt(max(|dot_c|, 1e-6)))
//              gated_c = g_c * val; conv_in = norm_conv(gated)
//   mode == 1: PLE residual add: hyper[t, d] += gated[t, d] + conv_out[t, d]
//   mode == 2: Standalone HC combine (before Layer 1 PLE): hyper[t, c, d] += prev_out[t, d] * prev_inj[t, c]
// Grid: mode 0: [max(24, M * 4)]; mode 1/2: [max(24, M * 64)].
#include "direct_common.h"

void main(tensor hyper_t, tensor aux_a_t, tensor aux_b_t,
          tensor nk_w_t, tensor nq_w_t, tensor nc_w_t,
          tensor gated_t, tensor conv_in_t,
          int M, int mode, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const bfloat128 z_bf = {0};

    if (mode == 2) {
        // Standalone HC combine before PLE: aux_a = prev_out [2048, M], aux_b = prev_inj [4, M]
        const int total = M * 64;  // 64 vectors of 128 per token (= 8192)
        const int lim = (end[0] < total) ? end[0] : total;
        for (int wid = begin[0]; wid < lim; ++wid) {
            const int t = wid >> 6;
            const int blk = wid & 63;
            const int c = blk >> 4;
            const int j = blk & 15;
            float64 iv = d_ld_bf16_linear_f32((int5){0, t, 0, 0, 0}, aux_b_t);
            float64 ic = d_bcast_lane64(iv, c);
            bfloat128 inj_b = v_convert_f32_to_bf16_all_b((float128){ic, ic}, SW_RHNE, z_bf, 1, 0);
            bfloat128 po = v_bf16_ld_tnsr_b((int5){j << 7, t, 0, 0, 0}, aux_a_t);
            bfloat128 h = v_bf16_ld_tnsr_b((int5){blk << 7, t, 0, 0, 0}, hyper_t);
            v_bf16_st_tnsr((int5){blk << 7, t, 0, 0, 0}, hyper_t, v_bf16_mac_b(po, inj_b, h, 0, 1, 0));
        }
        return;
    }

    if (mode == 1) {
        // PLE residual add: aux_a = gated [8192, M], aux_b = conv_out [8192, M]
        const int total = M * 64;
        const int lim = (end[0] < total) ? end[0] : total;
        for (int wid = begin[0]; wid < lim; ++wid) {
            const int t = wid >> 6;
            const int col = (wid & 63) << 7;
            bfloat128 h = v_bf16_ld_tnsr_b((int5){col, t, 0, 0, 0}, hyper_t);
            bfloat128 g = v_bf16_ld_tnsr_b((int5){col, t, 0, 0, 0}, aux_a_t);
            bfloat128 cv = v_bf16_ld_tnsr_b((int5){col, t, 0, 0, 0}, aux_b_t);
            bfloat128 delta = v_bf16_add_b(g, cv, 0, z_bf, 1, 0);
            float128 hf = v_convert_bf16_to_f32_all_b(h, 0, (float128){0}, 1, 0);
            float128 df = v_convert_bf16_to_f32_all_b(delta, 0, (float128){0}, 1, 0);
            bfloat128 out = v_convert_f32_to_bf16_all_b((float128){hf.v1 + df.v1, hf.v2 + df.v2}, SW_RHNE, z_bf, 1, 0);
            v_bf16_st_tnsr((int5){col, t, 0, 0, 0}, hyper_t, out);
        }
        return;
    }

    // mode == 0: Fused _ple_gate per (token t, stream c in 0..3) -> 4*M independent work items!
    // aux_a = key_val [10240, M] (key at 0..8191, value at 8192..10239).
    const int total = M * 4;
    const int lim = (end[0] < total) ? end[0] : total;
    const float64 v_inv_2048 = (float64)(1.0f / 2048.0f);
    const float64 v_inv_sqrt = (float64)(0.02209708691207961f);  // 1 / sqrt(2048)
    const float64 v_eps = (float64)eps;

    for (int wid = begin[0]; wid < lim; ++wid) {
        const int t = wid >> 2;
        const int c = wid & 3;
        const int d_off = c << 11;  // c * 2048

        // Pass 1: RMS of key[c] and hyper[c]
        float64 sk0 = (float64)0.0f, sk1 = (float64)0.0f;
        float64 sq0 = (float64)0.0f, sq1 = (float64)0.0f;
        for (int j = 0; j < 16; ++j) {
            const int col = d_off + (j << 7);
            float128 kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, t, 0, 0, 0}, aux_a_t), 0, (float128){0}, 1, 0);
            float128 qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, t, 0, 0, 0}, hyper_t), 0, (float128){0}, 1, 0);
            sk0 = v_f32_mac_b(kf.v1, kf.v1, sk0, 0, 1, 0);
            sk1 = v_f32_mac_b(kf.v2, kf.v2, sk1, 0, 1, 0);
            sq0 = v_f32_mac_b(qf.v1, qf.v1, sq0, 0, 1, 0);
            sq1 = v_f32_mac_b(qf.v2, qf.v2, sq1, 0, 1, 0);
        }
        float64 rk = d_rsqrt_nolut(v_f32_mac_b(v_f32_reduce_nolut_add(sk0 + sk1), v_inv_2048, v_eps, 0, 1, 0));
        float64 rq = d_rsqrt_nolut(v_f32_mac_b(v_f32_reduce_nolut_add(sq0 + sq1), v_inv_2048, v_eps, 0, 1, 0));

        // Pass 2: dot(norm_key, norm_query) + RMS of value (since gated = g * value, rms(gated) = |g|*rms(value)!)
        float64 dp0 = (float64)0.0f, dp1 = (float64)0.0f;
        float64 sv0 = (float64)0.0f, sv1 = (float64)0.0f;
        for (int j = 0; j < 16; ++j) {
            const int col = d_off + (j << 7);
            float128 kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, t, 0, 0, 0}, aux_a_t), 0, (float128){0}, 1, 0);
            float128 qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, t, 0, 0, 0}, hyper_t), 0, (float128){0}, 1, 0);
            float128 wk = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, nk_w_t), 0, (float128){0}, 1, 0);
            float128 wq = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, nq_w_t), 0, (float128){0}, 1, 0);
            dp0 = v_f32_mac_b(kf.v1 * rk * wk.v1, qf.v1 * rq * wq.v1, dp0, 0, 1, 0);
            dp1 = v_f32_mac_b(kf.v2 * rk * wk.v2, qf.v2 * rq * wq.v2, dp1, 0, 1, 0);
            float128 vf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){8192 + (j << 7), t, 0, 0, 0}, aux_a_t), 0, (float128){0}, 1, 0);
            sv0 = v_f32_mac_b(vf.v1, vf.v1, sv0, 0, 1, 0);
            sv1 = v_f32_mac_b(vf.v2, vf.v2, sv1, 0, 1, 0);
        }
        float64 d = v_f32_reduce_nolut_add(dp0 + dp1) * v_inv_sqrt;
        float64 ad = v_f32_max_b(v_f32_abs_b(d, 0, d, 1, 0), 1e-6f, 0, d, 1, 0);
        float64 sq_ad = ad * d_rsqrt_nolut(ad);  // sqrt(|d|) = |d| * rsqrt(|d|)
        // sign(d) * sqrt(|d|)
        bool64 is_neg = v_f32_cmp_less_b(d, 0.0f, 0, (bool64){0}, 1, 0);
        float64 signed_sq = v_f32_mov_vb(-sq_ad, 0, sq_ad, is_neg, 0);
        float64 g = d_sigmoid_nolut(signed_sq);

        float64 vs = v_f32_reduce_nolut_add(sv0 + sv1) * (g * g);
        float64 rc = d_rsqrt_nolut(v_f32_mac_b(vs, v_inv_2048, v_eps, 0, 1, 0));

        // Pass 3: Write gated = bf16(g * val) AND conv_in = bf16(gated * rc * nc_w)
        bfloat128 g_b = v_convert_f32_to_bf16_all_b((float128){g, g}, SW_RHNE, z_bf, 1, 0);
        bfloat128 rc_b = v_convert_f32_to_bf16_all_b((float128){rc, rc}, SW_RHNE, z_bf, 1, 0);
        for (int j = 0; j < 16; ++j) {
            const int col = d_off + (j << 7);
            bfloat128 vb = v_bf16_ld_tnsr_b((int5){8192 + (j << 7), t, 0, 0, 0}, aux_a_t);
            bfloat128 gb = v_bf16_mul_b(vb, g_b, 0, z_bf, 1, 0);
            bfloat128 wc = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, nc_w_t);
            bfloat128 ci = v_bf16_mul_b(gb, v_bf16_mul_b(wc, rc_b, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
            v_bf16_st_tnsr((int5){col, t, 0, 0, 0}, gated_t, gb);
            v_bf16_st_tnsr((int5){col, t, 0, 0, 0}, conv_in_t, ci);
        }
    }
}
