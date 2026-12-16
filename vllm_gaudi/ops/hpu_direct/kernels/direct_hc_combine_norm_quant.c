// SPDX-License-Identifier: Apache-2.0
// 24-TPC Zero-Branch 8-Way Zero-NOP Fused In-SRAM HyperConnection Combine + RMSNorm + Native FP8 Quant!
// Leverages Gaudi2's 40 VRF regs (V0..V39) for ZERO spills, ZERO 6-cycle VPU stalls, and 1-cycle SW_RHNE!
// Grid: [T_tile, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

__local__ bfloat128 hc_nw_vlm[64];    // 16 KiB VLM: cached hc_norm_w_p1 [4 * 16] BF16
__local__ bfloat128 hc_prev_vlm[16];  //  4 KiB VLM: current token prev_out [2048]
__local__ bfloat128 hc_xn_vlm[64];    // 16 KiB VLM: current token hyper / xn [8192]
__local__ bfloat128 hc_rb_vlm[4];     //  1 KiB VLM: per-stream inj_b / rsqrt_b
__local__ float64   hc_ss_vlm[4];     //  1 KiB VLM: per-stream sum-of-squares
__local__ uchar256  hc_ms_vlm[4];     //  1 KiB VLM: precomputed shuffle masks

#define HC_SUM64_X4(v0, v1, v2, v3, ms8, ms4, ms2, ms1) do {                           \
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

#define HC_RSQRT_FAST_X4(x0, x1, x2, x3, y0, y1, y2, y3) do {                          \
    const float64 _th = (float64)1.5f;                                                 \
    const float64 _nh0 = x0 * (-0.5f), _nh1 = x1 * (-0.5f);                            \
    const float64 _nh2 = x2 * (-0.5f), _nh3 = x3 * (-0.5f);                            \
    y0 = as_float64((int64)0x5f375a86 - (as_int64(x0) >> 1));                          \
    y1 = as_float64((int64)0x5f375a86 - (as_int64(x1) >> 1));                          \
    y2 = as_float64((int64)0x5f375a86 - (as_int64(x2) >> 1));                          \
    y3 = as_float64((int64)0x5f375a86 - (as_int64(x3) >> 1));                          \
    float64 _q0 = y0 * y0, _q1 = y1 * y1, _q2 = y2 * y2, _q3 = y3 * y3;                \
    y0 = y0 * v_f32_mac_b(_nh0, _q0, _th, 0, 1, 0);                                    \
    y1 = y1 * v_f32_mac_b(_nh1, _q1, _th, 0, 1, 0);                                    \
    y2 = y2 * v_f32_mac_b(_nh2, _q2, _th, 0, 1, 0);                                    \
    y3 = y3 * v_f32_mac_b(_nh3, _q3, _th, 0, 1, 0);                                    \
    _q0 = y0 * y0; _q1 = y1 * y1; _q2 = y2 * y2; _q3 = y3 * y3;                        \
    y0 = y0 * v_f32_mac_b(_nh0, _q0, _th, 0, 1, 0);                                    \
    y1 = y1 * v_f32_mac_b(_nh1, _q1, _th, 0, 1, 0);                                    \
    y2 = y2 * v_f32_mac_b(_nh2, _q2, _th, 0, 1, 0);                                    \
    y3 = y3 * v_f32_mac_b(_nh3, _q3, _th, 0, 1, 0);                                    \
} while (0)

void main(tensor hyper_hbm, tensor prev_out_hbm, tensor prev_inj_hbm, tensor hc_norm_w_p1,
          tensor s_xn_bf16, tensor s_xn_fp8, tensor s_xn_sc,
          int tok_base, int T_tile, int has_prev, float eps, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < T_tile) ? end[0] : T_tile;
    if (begin[0] >= lim) return;

    const bfloat128 z_bf = {0};
    const minifloat256 z_f8 = {0};
    const float64 v_inv_2048 = (float64)(1.0f / 2048.0f);
    const float64 v_eps = (float64)eps;
    const float inv_fp8_max = 1.0f / (fp8_max * 0.99f);

    {
        const uint64 lid = as_uint64(read_lane_id_4b_b());
        const uint64 l8 = lid & 7u;
        const uint64 grp = (lid & 8u) << 2;
        hc_ms_vlm[0] = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
        hc_ms_vlm[1] = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
        hc_ms_vlm[2] = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
        hc_ms_vlm[3] = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);
    }

    #pragma loop_unroll(1)
    for (int j = 0; j < 64; j += 4) {
        hc_nw_vlm[j + 0] = v_bf16_ld_tnsr_b((int5){(j + 0) << 7, 0, 0, 0, 0}, hc_norm_w_p1);
        hc_nw_vlm[j + 1] = v_bf16_ld_tnsr_b((int5){(j + 1) << 7, 0, 0, 0, 0}, hc_norm_w_p1);
        hc_nw_vlm[j + 2] = v_bf16_ld_tnsr_b((int5){(j + 2) << 7, 0, 0, 0, 0}, hc_norm_w_p1);
        hc_nw_vlm[j + 3] = v_bf16_ld_tnsr_b((int5){(j + 3) << 7, 0, 0, 0, 0}, hc_norm_w_p1);
    }

    #pragma loop_unroll(1)
    for (int t = begin[0]; t < lim; ++t) {
        const int gt = tok_base + t;

        // Pass 1: 8-way contiguous 2 KiB HBM bursts + FP32 sum-of-squares (ZERO stalls, ZERO spills!)
        if (has_prev != 0) {
            float64 inj_v = d_ld_bf16_linear_f32((int5){0, gt, 0, 0, 0}, prev_inj_hbm);
            float64 i0 = d_bcast_lane64(inj_v, 0);
            float64 i1 = d_bcast_lane64(inj_v, 1);
            float64 i2 = d_bcast_lane64(inj_v, 2);
            float64 i3 = d_bcast_lane64(inj_v, 3);
            hc_rb_vlm[0] = v_convert_f32_to_bf16_all_b((float128){i0, i0}, SW_RHNE, z_bf, 1, 0);
            hc_rb_vlm[1] = v_convert_f32_to_bf16_all_b((float128){i1, i1}, SW_RHNE, z_bf, 1, 0);
            hc_rb_vlm[2] = v_convert_f32_to_bf16_all_b((float128){i2, i2}, SW_RHNE, z_bf, 1, 0);
            hc_rb_vlm[3] = v_convert_f32_to_bf16_all_b((float128){i3, i3}, SW_RHNE, z_bf, 1, 0);
            #pragma loop_unroll(1)
            for (int j = 0; j < 16; j += 8) {
                hc_prev_vlm[j + 0] = v_bf16_ld_tnsr_b((int5){(j + 0) << 7, gt, 0, 0, 0}, prev_out_hbm);
                hc_prev_vlm[j + 1] = v_bf16_ld_tnsr_b((int5){(j + 1) << 7, gt, 0, 0, 0}, prev_out_hbm);
                hc_prev_vlm[j + 2] = v_bf16_ld_tnsr_b((int5){(j + 2) << 7, gt, 0, 0, 0}, prev_out_hbm);
                hc_prev_vlm[j + 3] = v_bf16_ld_tnsr_b((int5){(j + 3) << 7, gt, 0, 0, 0}, prev_out_hbm);
                hc_prev_vlm[j + 4] = v_bf16_ld_tnsr_b((int5){(j + 4) << 7, gt, 0, 0, 0}, prev_out_hbm);
                hc_prev_vlm[j + 5] = v_bf16_ld_tnsr_b((int5){(j + 5) << 7, gt, 0, 0, 0}, prev_out_hbm);
                hc_prev_vlm[j + 6] = v_bf16_ld_tnsr_b((int5){(j + 6) << 7, gt, 0, 0, 0}, prev_out_hbm);
                hc_prev_vlm[j + 7] = v_bf16_ld_tnsr_b((int5){(j + 7) << 7, gt, 0, 0, 0}, prev_out_hbm);
            }
            #pragma loop_unroll(1)
            for (int s = 0; s < 4; ++s) {
                const int sb = s << 4;
                const int cb = s << 11;
                const bfloat128 inj_b = hc_rb_vlm[s];
                float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                #pragma loop_unroll(1)
                for (int j = 0; j < 16; j += 8) {
                    const int c = cb + (j << 7);
                    bfloat128 h0 = v_bf16_mac_b(hc_prev_vlm[j + 0], inj_b, v_bf16_ld_tnsr_b((int5){c +   0, gt, 0, 0, 0}, hyper_hbm), 0, 1, 0);
                    bfloat128 h1 = v_bf16_mac_b(hc_prev_vlm[j + 1], inj_b, v_bf16_ld_tnsr_b((int5){c + 128, gt, 0, 0, 0}, hyper_hbm), 0, 1, 0);
                    bfloat128 h2 = v_bf16_mac_b(hc_prev_vlm[j + 2], inj_b, v_bf16_ld_tnsr_b((int5){c + 256, gt, 0, 0, 0}, hyper_hbm), 0, 1, 0);
                    bfloat128 h3 = v_bf16_mac_b(hc_prev_vlm[j + 3], inj_b, v_bf16_ld_tnsr_b((int5){c + 384, gt, 0, 0, 0}, hyper_hbm), 0, 1, 0);
                    bfloat128 h4 = v_bf16_mac_b(hc_prev_vlm[j + 4], inj_b, v_bf16_ld_tnsr_b((int5){c + 512, gt, 0, 0, 0}, hyper_hbm), 0, 1, 0);
                    bfloat128 h5 = v_bf16_mac_b(hc_prev_vlm[j + 5], inj_b, v_bf16_ld_tnsr_b((int5){c + 640, gt, 0, 0, 0}, hyper_hbm), 0, 1, 0);
                    bfloat128 h6 = v_bf16_mac_b(hc_prev_vlm[j + 6], inj_b, v_bf16_ld_tnsr_b((int5){c + 768, gt, 0, 0, 0}, hyper_hbm), 0, 1, 0);
                    bfloat128 h7 = v_bf16_mac_b(hc_prev_vlm[j + 7], inj_b, v_bf16_ld_tnsr_b((int5){c + 896, gt, 0, 0, 0}, hyper_hbm), 0, 1, 0);
                    hc_xn_vlm[sb + j + 0] = h0; hc_xn_vlm[sb + j + 1] = h1;
                    hc_xn_vlm[sb + j + 2] = h2; hc_xn_vlm[sb + j + 3] = h3;
                    hc_xn_vlm[sb + j + 4] = h4; hc_xn_vlm[sb + j + 5] = h5;
                    hc_xn_vlm[sb + j + 6] = h6; hc_xn_vlm[sb + j + 7] = h7;
                    v_bf16_st_tnsr((int5){c +   0, gt, 0, 0, 0}, hyper_hbm, h0);
                    v_bf16_st_tnsr((int5){c + 128, gt, 0, 0, 0}, hyper_hbm, h1);
                    v_bf16_st_tnsr((int5){c + 256, gt, 0, 0, 0}, hyper_hbm, h2);
                    v_bf16_st_tnsr((int5){c + 384, gt, 0, 0, 0}, hyper_hbm, h3);
                    v_bf16_st_tnsr((int5){c + 512, gt, 0, 0, 0}, hyper_hbm, h4);
                    v_bf16_st_tnsr((int5){c + 640, gt, 0, 0, 0}, hyper_hbm, h5);
                    v_bf16_st_tnsr((int5){c + 768, gt, 0, 0, 0}, hyper_hbm, h6);
                    v_bf16_st_tnsr((int5){c + 896, gt, 0, 0, 0}, hyper_hbm, h7);
                    a0 = v_bf16_mac_acc32_b(h0, h0, a0, 0, 1, 0);
                    a1 = v_bf16_mac_acc32_b(h1, h1, a1, 0, 1, 0);
                    a2 = v_bf16_mac_acc32_b(h2, h2, a2, 0, 1, 0);
                    a3 = v_bf16_mac_acc32_b(h3, h3, a3, 0, 1, 0);
                    a0 = v_bf16_mac_acc32_b(h4, h4, a0, 0, 1, 0);
                    a1 = v_bf16_mac_acc32_b(h5, h5, a1, 0, 1, 0);
                    a2 = v_bf16_mac_acc32_b(h6, h6, a2, 0, 1, 0);
                    a3 = v_bf16_mac_acc32_b(h7, h7, a3, 0, 1, 0);
                }
                hc_ss_vlm[s] = ((a0.v1 + a1.v1) + (a2.v1 + a3.v1)) +
                               ((a0.v2 + a1.v2) + (a2.v2 + a3.v2));
            }
        } else {
            #pragma loop_unroll(1)
            for (int s = 0; s < 4; ++s) {
                const int sb = s << 4;
                const int cb = s << 11;
                float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                #pragma loop_unroll(1)
                for (int j = 0; j < 16; j += 8) {
                    const int c = cb + (j << 7);
                    bfloat128 h0 = v_bf16_ld_tnsr_b((int5){c +   0, gt, 0, 0, 0}, hyper_hbm);
                    bfloat128 h1 = v_bf16_ld_tnsr_b((int5){c + 128, gt, 0, 0, 0}, hyper_hbm);
                    bfloat128 h2 = v_bf16_ld_tnsr_b((int5){c + 256, gt, 0, 0, 0}, hyper_hbm);
                    bfloat128 h3 = v_bf16_ld_tnsr_b((int5){c + 384, gt, 0, 0, 0}, hyper_hbm);
                    bfloat128 h4 = v_bf16_ld_tnsr_b((int5){c + 512, gt, 0, 0, 0}, hyper_hbm);
                    bfloat128 h5 = v_bf16_ld_tnsr_b((int5){c + 640, gt, 0, 0, 0}, hyper_hbm);
                    bfloat128 h6 = v_bf16_ld_tnsr_b((int5){c + 768, gt, 0, 0, 0}, hyper_hbm);
                    bfloat128 h7 = v_bf16_ld_tnsr_b((int5){c + 896, gt, 0, 0, 0}, hyper_hbm);
                    hc_xn_vlm[sb + j + 0] = h0; hc_xn_vlm[sb + j + 1] = h1;
                    hc_xn_vlm[sb + j + 2] = h2; hc_xn_vlm[sb + j + 3] = h3;
                    hc_xn_vlm[sb + j + 4] = h4; hc_xn_vlm[sb + j + 5] = h5;
                    hc_xn_vlm[sb + j + 6] = h6; hc_xn_vlm[sb + j + 7] = h7;
                    a0 = v_bf16_mac_acc32_b(h0, h0, a0, 0, 1, 0);
                    a1 = v_bf16_mac_acc32_b(h1, h1, a1, 0, 1, 0);
                    a2 = v_bf16_mac_acc32_b(h2, h2, a2, 0, 1, 0);
                    a3 = v_bf16_mac_acc32_b(h3, h3, a3, 0, 1, 0);
                    a0 = v_bf16_mac_acc32_b(h4, h4, a0, 0, 1, 0);
                    a1 = v_bf16_mac_acc32_b(h5, h5, a1, 0, 1, 0);
                    a2 = v_bf16_mac_acc32_b(h6, h6, a2, 0, 1, 0);
                    a3 = v_bf16_mac_acc32_b(h7, h7, a3, 0, 1, 0);
                }
                hc_ss_vlm[s] = ((a0.v1 + a1.v1) + (a2.v1 + a3.v1)) +
                               ((a0.v2 + a1.v2) + (a2.v2 + a3.v2));
            }
        }

        {
            float64 ss0 = hc_ss_vlm[0], ss1 = hc_ss_vlm[1], ss2 = hc_ss_vlm[2], ss3 = hc_ss_vlm[3];
            const uchar256 ms8 = hc_ms_vlm[0];
            const uchar256 ms4 = hc_ms_vlm[1];
            const uchar256 ms2 = hc_ms_vlm[2];
            const uchar256 ms1 = hc_ms_vlm[3];
            HC_SUM64_X4(ss0, ss1, ss2, ss3, ms8, ms4, ms2, ms1);
            float64 var0 = v_f32_mac_b(ss0, v_inv_2048, v_eps, 0, 1, 0);
            float64 var1 = v_f32_mac_b(ss1, v_inv_2048, v_eps, 0, 1, 0);
            float64 var2 = v_f32_mac_b(ss2, v_inv_2048, v_eps, 0, 1, 0);
            float64 var3 = v_f32_mac_b(ss3, v_inv_2048, v_eps, 0, 1, 0);
            float64 r0, r1, r2, r3;
            HC_RSQRT_FAST_X4(var0, var1, var2, var3, r0, r1, r2, r3);
            hc_rb_vlm[0] = v_convert_f32_to_bf16_all_b((float128){r0, r0}, SW_RHNE, z_bf, 1, 0);
            hc_rb_vlm[1] = v_convert_f32_to_bf16_all_b((float128){r1, r1}, SW_RHNE, z_bf, 1, 0);
            hc_rb_vlm[2] = v_convert_f32_to_bf16_all_b((float128){r2, r2}, SW_RHNE, z_bf, 1, 0);
            hc_rb_vlm[3] = v_convert_f32_to_bf16_all_b((float128){r3, r3}, SW_RHNE, z_bf, 1, 0);
        }

        // Pass 2: 8-way zero-NOP contiguous normalize (21 VRF regs <= 40 -> ZERO spills, HW loop!)
        bfloat128 am0 = z_bf, am1 = z_bf, am2 = z_bf, am3 = z_bf;
        #pragma loop_unroll(1)
        for (int s = 0; s < 4; ++s) {
            const int sb = s << 4;
            const int cb = s << 11;
            const bfloat128 rb = hc_rb_vlm[s];
            #pragma loop_unroll(1)
            for (int j = 0; j < 16; j += 8) {
                const int c = cb + (j << 7);
                bfloat128 s0 = v_bf16_mul_b(hc_nw_vlm[sb + j + 0], rb, 0, z_bf, 1, 0);
                bfloat128 s1 = v_bf16_mul_b(hc_nw_vlm[sb + j + 1], rb, 0, z_bf, 1, 0);
                bfloat128 s2 = v_bf16_mul_b(hc_nw_vlm[sb + j + 2], rb, 0, z_bf, 1, 0);
                bfloat128 s3 = v_bf16_mul_b(hc_nw_vlm[sb + j + 3], rb, 0, z_bf, 1, 0);
                bfloat128 s4 = v_bf16_mul_b(hc_nw_vlm[sb + j + 4], rb, 0, z_bf, 1, 0);
                bfloat128 s5 = v_bf16_mul_b(hc_nw_vlm[sb + j + 5], rb, 0, z_bf, 1, 0);
                bfloat128 s6 = v_bf16_mul_b(hc_nw_vlm[sb + j + 6], rb, 0, z_bf, 1, 0);
                bfloat128 s7 = v_bf16_mul_b(hc_nw_vlm[sb + j + 7], rb, 0, z_bf, 1, 0);
                bfloat128 x0 = v_bf16_mul_b(hc_xn_vlm[sb + j + 0], s0, 0, z_bf, 1, 0);
                bfloat128 x1 = v_bf16_mul_b(hc_xn_vlm[sb + j + 1], s1, 0, z_bf, 1, 0);
                bfloat128 x2 = v_bf16_mul_b(hc_xn_vlm[sb + j + 2], s2, 0, z_bf, 1, 0);
                bfloat128 x3 = v_bf16_mul_b(hc_xn_vlm[sb + j + 3], s3, 0, z_bf, 1, 0);
                bfloat128 x4 = v_bf16_mul_b(hc_xn_vlm[sb + j + 4], s4, 0, z_bf, 1, 0);
                bfloat128 x5 = v_bf16_mul_b(hc_xn_vlm[sb + j + 5], s5, 0, z_bf, 1, 0);
                bfloat128 x6 = v_bf16_mul_b(hc_xn_vlm[sb + j + 6], s6, 0, z_bf, 1, 0);
                bfloat128 x7 = v_bf16_mul_b(hc_xn_vlm[sb + j + 7], s7, 0, z_bf, 1, 0);
                hc_xn_vlm[sb + j + 0] = x0; hc_xn_vlm[sb + j + 1] = x1;
                hc_xn_vlm[sb + j + 2] = x2; hc_xn_vlm[sb + j + 3] = x3;
                hc_xn_vlm[sb + j + 4] = x4; hc_xn_vlm[sb + j + 5] = x5;
                hc_xn_vlm[sb + j + 6] = x6; hc_xn_vlm[sb + j + 7] = x7;
                v_bf16_st_tnsr((int5){c +   0, t, 0, 0, 0}, s_xn_bf16, x0);
                v_bf16_st_tnsr((int5){c + 128, t, 0, 0, 0}, s_xn_bf16, x1);
                v_bf16_st_tnsr((int5){c + 256, t, 0, 0, 0}, s_xn_bf16, x2);
                v_bf16_st_tnsr((int5){c + 384, t, 0, 0, 0}, s_xn_bf16, x3);
                v_bf16_st_tnsr((int5){c + 512, t, 0, 0, 0}, s_xn_bf16, x4);
                v_bf16_st_tnsr((int5){c + 640, t, 0, 0, 0}, s_xn_bf16, x5);
                v_bf16_st_tnsr((int5){c + 768, t, 0, 0, 0}, s_xn_bf16, x6);
                v_bf16_st_tnsr((int5){c + 896, t, 0, 0, 0}, s_xn_bf16, x7);
                bfloat128 a0 = v_bf16_abs_b(x0, 0, z_bf, 1, 0);
                bfloat128 a1 = v_bf16_abs_b(x1, 0, z_bf, 1, 0);
                bfloat128 a2 = v_bf16_abs_b(x2, 0, z_bf, 1, 0);
                bfloat128 a3 = v_bf16_abs_b(x3, 0, z_bf, 1, 0);
                bfloat128 a4 = v_bf16_abs_b(x4, 0, z_bf, 1, 0);
                bfloat128 a5 = v_bf16_abs_b(x5, 0, z_bf, 1, 0);
                bfloat128 a6 = v_bf16_abs_b(x6, 0, z_bf, 1, 0);
                bfloat128 a7 = v_bf16_abs_b(x7, 0, z_bf, 1, 0);
                am0 = v_bf16_max_b(am0, a0, 0, am0, 1, 0);
                am1 = v_bf16_max_b(am1, a1, 0, am1, 1, 0);
                am2 = v_bf16_max_b(am2, a2, 0, am2, 1, 0);
                am3 = v_bf16_max_b(am3, a3, 0, am3, 1, 0);
                am0 = v_bf16_max_b(am0, a4, 0, am0, 1, 0);
                am1 = v_bf16_max_b(am1, a5, 0, am1, 1, 0);
                am2 = v_bf16_max_b(am2, a6, 0, am2, 1, 0);
                am3 = v_bf16_max_b(am3, a7, 0, am3, 1, 0);
            }
        }

        float64 sc;
        {
            bfloat128 amax_all = v_bf16_max_b(v_bf16_max_b(am0, am1, 0, am0, 1, 0),
                                              v_bf16_max_b(am2, am3, 0, am2, 1, 0), 0, am0, 1, 0);
            float128 af = v_convert_bf16_to_f32_all_b(amax_all, 0, (float128){0}, 1, 0);
            float64 amax = v_f32_max_b(af.v1, af.v2, 0, af.v1, 1, 0);
            amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, hc_ms_vlm[0], 0, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, hc_ms_vlm[1], 0, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, hc_ms_vlm[2], 0, 0), 0, amax, 1, 0);
            amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, hc_ms_vlm[3], 0, 0), 0, amax, 1, 0);
            sc = (amax + (float64)1e-8f) * (float64)inv_fp8_max;
            v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, s_xn_sc, sc, 0, 0);
        }

        // Pass 3: 8-way zero-NOP 1-cycle ZERO-SW_LINEAR native FP8 quant -> SRAM s_xn_fp8!
        float64 inv_s = d_recip_fast(sc);
        bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, z_bf, 1, 0);
        #pragma loop_unroll(1)
        for (int j = 0; j < 64; j += 8) {
            bfloat128 q0 = v_bf16_mul_b(hc_xn_vlm[j + 0], inv_b, 0, z_bf, 1, 0);
            bfloat128 q1 = v_bf16_mul_b(hc_xn_vlm[j + 1], inv_b, 0, z_bf, 1, 0);
            bfloat128 q2 = v_bf16_mul_b(hc_xn_vlm[j + 2], inv_b, 0, z_bf, 1, 0);
            bfloat128 q3 = v_bf16_mul_b(hc_xn_vlm[j + 3], inv_b, 0, z_bf, 1, 0);
            bfloat128 q4 = v_bf16_mul_b(hc_xn_vlm[j + 4], inv_b, 0, z_bf, 1, 0);
            bfloat128 q5 = v_bf16_mul_b(hc_xn_vlm[j + 5], inv_b, 0, z_bf, 1, 0);
            bfloat128 q6 = v_bf16_mul_b(hc_xn_vlm[j + 6], inv_b, 0, z_bf, 1, 0);
            bfloat128 q7 = v_bf16_mul_b(hc_xn_vlm[j + 7], inv_b, 0, z_bf, 1, 0);
            minifloat256 f0 = v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE, z_f8, 1, 0);
            minifloat256 f1 = v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE, z_f8, 1, 0);
            minifloat256 f2 = v_convert_bf16_to_f8_all_b((bfloat256){q4, q5}, SW_RHNE, z_f8, 1, 0);
            minifloat256 f3 = v_convert_bf16_to_f8_all_b((bfloat256){q6, q7}, SW_RHNE, z_f8, 1, 0);
            v_f8_st_tnsr((int5){(j + 0) << 7, t, 0, 0, 0}, s_xn_fp8, f0);
            v_f8_st_tnsr((int5){(j + 2) << 7, t, 0, 0, 0}, s_xn_fp8, f1);
            v_f8_st_tnsr((int5){(j + 4) << 7, t, 0, 0, 0}, s_xn_fp8, f2);
            v_f8_st_tnsr((int5){(j + 6) << 7, t, 0, 0, 0}, s_xn_fp8, f3);
        }
    }
}
