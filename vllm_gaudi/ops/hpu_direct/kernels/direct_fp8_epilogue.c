// SPDX-License-Identifier: Apache-2.0
// 24-TPC Fused FP8 GEMM Dequant Epilogue (SRAM -> HBM/SRAM) with 6 modes!
//   mode == 0: out[row_base+m, col_base+n] = bf16(y_raw[m, n] * x_scale[m] * w_scale[col_base+n] * extra_scale)
//   mode == 1: SharedExpert gate_up -> act_fp8 [I, M_tile] + act_scale [M_tile]:
//              gate = y_raw[m, 0..I-1]*sc_g, up = y_raw[m, I..2I-1]*sc_u -> act = silu(gate)*up -> per-row FP8!
//   mode == 2: SharedExpert down + sigmoid(se_gate) + residual add into routed_out:
//              out[row_base+m, col_base+n] = bf16(aux[row_base+m, col_base+n] + y_raw[m, n]*x_sc*w_sc*sigmoid(se_gate[row_base+m]))
//   mode == 3: out[row_base+m, col_base+n] = bf16(aux[row_base+m, col_base+n] + y_raw[m, n]*x_sc*w_sc*extra_scale) (residual add!)
//   mode == 4: 24-TPC 2D-flattened Fused GDN W_qkvz_ba [12416, M] dequant + split (grid [M*97]):
//              cols 0..8191 -> out_bf16 (s_qkv [8192, M]), cols 8192..12287 -> aux_t (s_z [4096, M]), cols 12288..12351 -> se_gate_t (s_ba [64, M])!
//   mode == 5: 24-TPC 2D-flattened arbitrary-N BF16 dequant (grid [M*n128]): QSA 9856, PLE 10240, lm_head 32768!
//   mode == 6: SharedExpert down * sigmoid(se_gate) -> out_bf16 (no aux residual read; overlapped in MoE gather_x!)
#include "direct_common.h"

__local__ bfloat128 epi_wsc_vlm[40];  // 10 KiB VLM: cached BF16 w_scale (up to N_tile=5120!)
__local__ bfloat128 epi_act_vlm[16];  // 4 KiB VLM: SharedExpert SwiGLU act (up to I=2048!)

void main(tensor y_raw, tensor x_scale, tensor w_scale, tensor aux_t, tensor se_gate_t,
          tensor out_bf16, tensor out_fp8, tensor out_scale,
          int row_base, int col_base, int M_tile, int N_tile,
          int mode, float extra_scale, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float64 v_extra = (float64)extra_scale;
    const bfloat128 z_bf = {0};
    const minifloat256 z_f8 = {0};
    const int n128 = N_tile >> 7;

    // mode == 4: 24-TPC 2D-flattened Fused GDN W_qkvz_ba [12416, M] dequant + split (grid [M_tile * 97])!
    if (mode == 4) {
        const int total4 = M_tile * 97;
        const int lim4 = (end[0] < total4) ? end[0] : total4;
        if (begin[0] >= lim4) return;
        int m = begin[0] / 97;
        int j = begin[0] - m * 97;
        int prev_m = -1;
        float64 xsc = (float64)0.0f;
        bfloat128 xsc_b = z_bf;
        #pragma loop_unroll(1)
        for (int wid = begin[0]; wid < lim4; ++wid) {
            if (m != prev_m) {
                xsc = d_bcast_lane64(v_f32_ld_tnsr_b((int5){m, 0, 0, 0, 0}, x_scale), 0);
                xsc_b = v_convert_f32_to_bf16_all_b((float128){xsc, xsc}, SW_RHNE, z_bf, 1, 0);
                prev_m = m;
            }
            const int dst_m = row_base + m;
            if (j < 64) {
                const int c = j << 7;
                bfloat128 ws = d_ld_f32_scale_as_bf128(c, 0, w_scale);
                bfloat128 y = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, y_raw);
                v_bf16_st_tnsr((int5){c, dst_m, 0, 0, 0}, out_bf16,
                               v_bf16_mul_b(y, v_bf16_mul_b(ws, xsc_b, 0, z_bf, 1, 0), 0, z_bf, 1, 0));
            } else if (j < 96) {
                const int loc_c = (j - 64) << 7;
                const int c = 8192 + loc_c;
                bfloat128 ws = d_ld_f32_scale_as_bf128(c, 0, w_scale);
                bfloat128 y = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, y_raw);
                v_bf16_st_tnsr((int5){loc_c, dst_m, 0, 0, 0}, aux_t,
                               v_bf16_mul_b(y, v_bf16_mul_b(ws, xsc_b, 0, z_bf, 1, 0), 0, z_bf, 1, 0));
            } else {
                float64 w_ba = v_f32_ld_tnsr_b((int5){12288, 0, 0, 0, 0}, w_scale);
                float64 y_ba = d_ld_bf16_linear_f32((int5){12288, m, 0, 0, 0}, y_raw);
                float64 ba_f = y_ba * xsc * w_ba;
                bfloat128 ba_b = v_convert_f32_to_bf16_all_b((float128){ba_f, ba_f}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
                v_bf16_st_tnsr_partial((int5){0, dst_m, 0, 0, 0}, se_gate_t, ba_b, 63, 0);
            }
            ++j;
            if (j == 97) {
                j = 0;
                ++m;
            }
        }
        return;
    }

    // mode == 5: 24-TPC 2D-flattened arbitrary-N BF16 dequant (grid [M_tile * n128])!
    if (mode == 5) {
        const int total5 = M_tile * n128;
        const int lim5 = (end[0] < total5) ? end[0] : total5;
        if (begin[0] >= lim5) return;
        int m = begin[0] / n128;
        int j = begin[0] - m * n128;
        int prev_m = -1;
        bfloat128 xsc_b = z_bf;
        #pragma loop_unroll(1)
        for (int wid = begin[0]; wid < lim5; ++wid) {
            if (m != prev_m) {
                float64 xsc = d_bcast_lane64(v_f32_ld_tnsr_b((int5){m, 0, 0, 0, 0}, x_scale), 0) * v_extra;
                xsc_b = v_convert_f32_to_bf16_all_b((float128){xsc, xsc}, SW_RHNE, z_bf, 1, 0);
                prev_m = m;
            }
            const int loc_c = j << 7;
            const int glob_c = col_base + loc_c;
            bfloat128 ws = d_ld_f32_scale_as_bf128(glob_c, 0, w_scale);
            bfloat128 y = v_bf16_ld_tnsr_b((int5){loc_c, m, 0, 0, 0}, y_raw);
            v_bf16_st_tnsr((int5){glob_c, row_base + m, 0, 0, 0}, out_bf16,
                           v_bf16_mul_b(y, v_bf16_mul_b(ws, xsc_b, 0, z_bf, 1, 0), 0, z_bf, 1, 0));
            ++j;
            if (j == n128) {
                j = 0;
                ++m;
            }
        }
        return;
    }

    const int lim = (end[0] < M_tile) ? end[0] : M_tile;
    if (begin[0] >= lim) return;

    // Cache w_scale[col_base .. col_base + N_tile - 1] * extra_scale in VLM ONCE per core (when N_tile <= 5120)!
    if (n128 <= 40) {
        for (int j = 0; j < n128; ++j) {
            int c = col_base + (j << 7);
            float64 w0 = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, w_scale) * v_extra;
            float64 w1 = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, w_scale) * v_extra;
            epi_wsc_vlm[j] = v_convert_f32_to_bf16_all_b((float128){w0, w1}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
        }
    }

    if (mode == 0 || mode == 6) {
        // Pure 128-lane BF16 dequant: 4-way unrolled y_raw * (x_sc * w_sc) -> hides 6-cycle VPU latency!
        // mode == 6 multiplies x_sc by sigmoid(se_gate[dst_m]) without loading aux_t.
        const int n128_q = n128 & ~3;
        #pragma loop_unroll(1)
        for (int m = begin[0]; m < lim; ++m) {
            const int dst_m = row_base + m;
            float64 xsc = d_bcast_lane64(v_f32_ld_tnsr_b((int5){m, 0, 0, 0, 0}, x_scale), 0);
            if (mode == 6) {
                float64 g_v = d_ld_bf16_linear_f32((int5){0, dst_m, 0, 0, 0}, se_gate_t);
                float64 sig = d_sigmoid_fast(d_bcast_lane64(g_v, 0));
                xsc = xsc * sig;
            }
            bfloat128 xsc_b = v_convert_f32_to_bf16_all_b((float128){xsc, xsc}, SW_RHNE, z_bf, 1, 0);
            #pragma loop_unroll(1)
            for (int j = 0; j < n128_q; j += 4) {
                const int c = j << 7;
                bfloat128 s0 = v_bf16_mul_b(epi_wsc_vlm[j + 0], xsc_b, 0, z_bf, 1, 0);
                bfloat128 s1 = v_bf16_mul_b(epi_wsc_vlm[j + 1], xsc_b, 0, z_bf, 1, 0);
                bfloat128 s2 = v_bf16_mul_b(epi_wsc_vlm[j + 2], xsc_b, 0, z_bf, 1, 0);
                bfloat128 s3 = v_bf16_mul_b(epi_wsc_vlm[j + 3], xsc_b, 0, z_bf, 1, 0);
                bfloat128 y0 = v_bf16_ld_tnsr_b((int5){c +   0, m, 0, 0, 0}, y_raw);
                bfloat128 y1 = v_bf16_ld_tnsr_b((int5){c + 128, m, 0, 0, 0}, y_raw);
                bfloat128 y2 = v_bf16_ld_tnsr_b((int5){c + 256, m, 0, 0, 0}, y_raw);
                bfloat128 y3 = v_bf16_ld_tnsr_b((int5){c + 384, m, 0, 0, 0}, y_raw);
                v_bf16_st_tnsr((int5){col_base + c +   0, dst_m, 0, 0, 0}, out_bf16, v_bf16_mul_b(y0, s0, 0, z_bf, 1, 0));
                v_bf16_st_tnsr((int5){col_base + c + 128, dst_m, 0, 0, 0}, out_bf16, v_bf16_mul_b(y1, s1, 0, z_bf, 1, 0));
                v_bf16_st_tnsr((int5){col_base + c + 256, dst_m, 0, 0, 0}, out_bf16, v_bf16_mul_b(y2, s2, 0, z_bf, 1, 0));
                v_bf16_st_tnsr((int5){col_base + c + 384, dst_m, 0, 0, 0}, out_bf16, v_bf16_mul_b(y3, s3, 0, z_bf, 1, 0));
            }
            for (int j = n128_q; j < n128; ++j) {
                bfloat128 s0 = v_bf16_mul_b(epi_wsc_vlm[j], xsc_b, 0, z_bf, 1, 0);
                bfloat128 y0 = v_bf16_ld_tnsr_b((int5){j << 7, m, 0, 0, 0}, y_raw);
                v_bf16_st_tnsr((int5){col_base + (j << 7), dst_m, 0, 0, 0}, out_bf16, v_bf16_mul_b(y0, s0, 0, z_bf, 1, 0));
            }
        }
        return;
    }

    if (mode == 1) {
        // SharedExpert fused gate_up SwiGLU + per-row FP8 quantize (N_tile == 2 * I, I % 256 == 0)!
        const int half128 = n128 >> 1;
        const float inv_fp8_max = 1.0f / fp8_max;
        const bfloat fp8_max_b = (bfloat)fp8_max;
        const bfloat neg_fp8_max_b = (bfloat)(-fp8_max);
        for (int m = begin[0]; m < lim; ++m) {
            float64 xsc = d_bcast_lane64(v_f32_ld_tnsr_b((int5){m, 0, 0, 0, 0}, x_scale), 0);
            bfloat128 amax_b = z_bf;
            for (int j = 0; j < half128; ++j) {
                int c_g = j << 7;
                int c_u = (half128 + j) << 7;
                float128 gf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c_g, m, 0, 0, 0}, y_raw), 0, (float128){0}, 1, 0);
                float128 uf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c_u, m, 0, 0, 0}, y_raw), 0, (float128){0}, 1, 0);
                float128 wg = v_convert_bf16_to_f32_all_b(epi_wsc_vlm[j], 0, (float128){0}, 1, 0);
                float128 wu = v_convert_bf16_to_f32_all_b(epi_wsc_vlm[half128 + j], 0, (float128){0}, 1, 0);
                float64 a0 = d_silu_fast(gf.v1 * xsc * wg.v1) * (uf.v1 * xsc * wu.v1);
                float64 a1 = d_silu_fast(gf.v2 * xsc * wg.v2) * (uf.v2 * xsc * wu.v2);
                bfloat128 ab = v_convert_f32_to_bf16_all_b((float128){a0, a1}, SW_RHNE, z_bf, 1, 0);
                epi_act_vlm[j] = ab;
                amax_b = v_bf16_max_b(amax_b, v_bf16_abs_b(ab, 0, z_bf, 1, 0), 0, amax_b, 1, 0);
            }
            float128 af = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
            float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(af.v1, af.v2, 0, af.v1, 1, 0));
            float64 sc = (amax + (float64)1e-8f) * (float64)inv_fp8_max;
            v_f32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, out_scale, sc, 0, 0);
            float64 inv_s = d_recip_fast(sc);
            bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, z_bf, 1, 0);
            for (int j = 0; j < half128; j += 2) {
                bfloat128 q0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(epi_act_vlm[j],     inv_b, 0, z_bf, 1, 0), neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
                bfloat128 q1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(epi_act_vlm[j + 1], inv_b, 0, z_bf, 1, 0), neg_fp8_max_b, 0, z_bf, 1, 0), fp8_max_b, 0, z_bf, 1, 0);
                minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE, z_f8, 1, 0);
                v_f8_st_tnsr((int5){j << 7, m, 0, 0, 0}, out_fp8, q8);
            }
        }
        return;
    }

    // mode == 2 (SharedExpert down * sigmoid(se_gate) + routed_out) or mode == 3 (residual add):
    const int n128_q = n128 & ~3;
    #pragma loop_unroll(1)
    for (int m = begin[0]; m < lim; ++m) {
        const int dst_m = row_base + m;
        float64 xsc = d_bcast_lane64(v_f32_ld_tnsr_b((int5){m, 0, 0, 0, 0}, x_scale), 0);
        if (mode == 2) {
            float64 g_v = d_ld_bf16_linear_f32((int5){0, dst_m, 0, 0, 0}, se_gate_t);
            float64 sig = d_sigmoid_fast(d_bcast_lane64(g_v, 0));
            xsc = xsc * sig;
        }
        bfloat128 xsc_b = v_convert_f32_to_bf16_all_b((float128){xsc, xsc}, SW_RHNE, z_bf, 1, 0);
        #pragma loop_unroll(1)
        for (int j = 0; j < n128_q; j += 4) {
            const int c = j << 7;
            bfloat128 s0 = v_bf16_mul_b(epi_wsc_vlm[j + 0], xsc_b, 0, z_bf, 1, 0);
            bfloat128 s1 = v_bf16_mul_b(epi_wsc_vlm[j + 1], xsc_b, 0, z_bf, 1, 0);
            bfloat128 s2 = v_bf16_mul_b(epi_wsc_vlm[j + 2], xsc_b, 0, z_bf, 1, 0);
            bfloat128 s3 = v_bf16_mul_b(epi_wsc_vlm[j + 3], xsc_b, 0, z_bf, 1, 0);
            bfloat128 y0 = v_bf16_ld_tnsr_b((int5){c +   0, m, 0, 0, 0}, y_raw);
            bfloat128 y1 = v_bf16_ld_tnsr_b((int5){c + 128, m, 0, 0, 0}, y_raw);
            bfloat128 y2 = v_bf16_ld_tnsr_b((int5){c + 256, m, 0, 0, 0}, y_raw);
            bfloat128 y3 = v_bf16_ld_tnsr_b((int5){c + 384, m, 0, 0, 0}, y_raw);
            bfloat128 a0 = v_bf16_ld_tnsr_b((int5){col_base + c +   0, dst_m, 0, 0, 0}, aux_t);
            bfloat128 a1 = v_bf16_ld_tnsr_b((int5){col_base + c + 128, dst_m, 0, 0, 0}, aux_t);
            bfloat128 a2 = v_bf16_ld_tnsr_b((int5){col_base + c + 256, dst_m, 0, 0, 0}, aux_t);
            bfloat128 a3 = v_bf16_ld_tnsr_b((int5){col_base + c + 384, dst_m, 0, 0, 0}, aux_t);
            v_bf16_st_tnsr((int5){col_base + c +   0, dst_m, 0, 0, 0}, out_bf16, v_bf16_mac_b(y0, s0, a0, 0, 1, 0));
            v_bf16_st_tnsr((int5){col_base + c + 128, dst_m, 0, 0, 0}, out_bf16, v_bf16_mac_b(y1, s1, a1, 0, 1, 0));
            v_bf16_st_tnsr((int5){col_base + c + 256, dst_m, 0, 0, 0}, out_bf16, v_bf16_mac_b(y2, s2, a2, 0, 1, 0));
            v_bf16_st_tnsr((int5){col_base + c + 384, dst_m, 0, 0, 0}, out_bf16, v_bf16_mac_b(y3, s3, a3, 0, 1, 0));
        }
        for (int j = n128_q; j < n128; ++j) {
            const int c = j << 7;
            bfloat128 s0 = v_bf16_mul_b(epi_wsc_vlm[j], xsc_b, 0, z_bf, 1, 0);
            bfloat128 y0 = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, y_raw);
            bfloat128 a0 = v_bf16_ld_tnsr_b((int5){col_base + c, dst_m, 0, 0, 0}, aux_t);
            v_bf16_st_tnsr((int5){col_base + c, dst_m, 0, 0, 0}, out_bf16, v_bf16_mac_b(y0, s0, a0, 0, 1, 0));
        }
    }
}
