// SPDX-License-Identifier: Apache-2.0
// 24-TPC 0-LUT VLM-cached FP8 token permutation into expert-bucketed contiguous layout.
// Writes x_perm_scale, wt_perm, src_tk directly to SRAM (zero HBM metadata traffic!),
// zeroes padded tail rows, and packs per-channel FP32->BF16 scales into SRAM!
#include "direct_common.h"

__local__ minifloat256 gx_tok_vlm[16];
__local__ int gx_pos_slm[256];

void main(tensor x_fp8, tensor x_scale, tensor topk_ids, tensor topk_wt,
          tensor core_off, tensor row_off, tensor cnt,
          tensor x_perm_fp8, tensor x_perm_scale, tensor wt_perm, tensor src_tk,
          tensor w13_scale_f32, tensor w2_scale_f32,
          tensor w13_scale_bf, tensor w2_scale_bf,
          int T, int H, int I, int K, int tile_step, int max_tile, int skip_scale_pack) {
    const int5 begin = get_index_space_offset();
    const int c = begin[0];
    const int n256 = H >> 8;

    const int t0 = (T * c) / 24;
    const int t1 = (T * (c + 1)) / 24;

    for (int e = 0; e < 256; e += 4) {
        gx_pos_slm[e + 0] = s_i32_ld_g((__global__ int*)gen_addr((int5){e + 0, c, 0, 0, 0}, core_off));
        gx_pos_slm[e + 1] = s_i32_ld_g((__global__ int*)gen_addr((int5){e + 1, c, 0, 0, 0}, core_off));
        gx_pos_slm[e + 2] = s_i32_ld_g((__global__ int*)gen_addr((int5){e + 2, c, 0, 0, 0}, core_off));
        gx_pos_slm[e + 3] = s_i32_ld_g((__global__ int*)gen_addr((int5){e + 3, c, 0, 0, 0}, core_off));
    }

    if (n256 == 8) {
        // Keep all 8 x 256B FP8 vectors in VRF registers (ZERO VLM spills) + SRAM-staged topk_ids/wt/x_scale!
        #pragma loop_unroll(1)
        for (int t = t0; t < t1; ++t) {
            minifloat256 v0 = v_f8_ld_tnsr_b((int5){0,    t, 0, 0, 0}, x_fp8);
            minifloat256 v1 = v_f8_ld_tnsr_b((int5){256,  t, 0, 0, 0}, x_fp8);
            minifloat256 v2 = v_f8_ld_tnsr_b((int5){512,  t, 0, 0, 0}, x_fp8);
            minifloat256 v3 = v_f8_ld_tnsr_b((int5){768,  t, 0, 0, 0}, x_fp8);
            minifloat256 v4 = v_f8_ld_tnsr_b((int5){1024, t, 0, 0, 0}, x_fp8);
            minifloat256 v5 = v_f8_ld_tnsr_b((int5){1280, t, 0, 0, 0}, x_fp8);
            minifloat256 v6 = v_f8_ld_tnsr_b((int5){1536, t, 0, 0, 0}, x_fp8);
            minifloat256 v7 = v_f8_ld_tnsr_b((int5){1792, t, 0, 0, 0}, x_fp8);
            float xs = s_f32_ld_g((__global__ float*)gen_addr((int5){0, t, 0, 0, 0}, x_scale));
            const int tk_base = t * K;

            #pragma loop_unroll(1)
            for (int k = 0; k < K; ++k) {
                int e = s_i32_ld_g((__global__ int*)gen_addr((int5){k, t, 0, 0, 0}, topk_ids));
                unsigned short wb = s_u16_ld_g((__global__ unsigned short*)gen_addr((int5){k, t, 0, 0, 0}, topk_wt));
                float wf = d_bf16_bits_to_f32(wb);
                int dst = gx_pos_slm[e];
                gx_pos_slm[e] = dst + 1;

                v_f8_st_tnsr((int5){0,    dst, 0, 0, 0}, x_perm_fp8, v0);
                v_f8_st_tnsr((int5){256,  dst, 0, 0, 0}, x_perm_fp8, v1);
                v_f8_st_tnsr((int5){512,  dst, 0, 0, 0}, x_perm_fp8, v2);
                v_f8_st_tnsr((int5){768,  dst, 0, 0, 0}, x_perm_fp8, v3);
                v_f8_st_tnsr((int5){1024, dst, 0, 0, 0}, x_perm_fp8, v4);
                v_f8_st_tnsr((int5){1280, dst, 0, 0, 0}, x_perm_fp8, v5);
                v_f8_st_tnsr((int5){1536, dst, 0, 0, 0}, x_perm_fp8, v6);
                v_f8_st_tnsr((int5){1792, dst, 0, 0, 0}, x_perm_fp8, v7);
                s_f32_st_tnsr_s((int5){dst, 0, 0, 0, 0}, x_perm_scale, xs);
                s_f32_st_tnsr_s((int5){dst, 0, 0, 0, 0}, wt_perm, wf);
                s_i32_st_tnsr_s((int5){dst, 0, 0, 0, 0}, src_tk, tk_base + k);
            }
        }
    } else {
        for (int t = t0; t < t1; ++t) {
            for (int j = 0; j < n256; ++j) {
                gx_tok_vlm[j] = v_f8_ld_tnsr_b((int5){j * 256, t, 0, 0, 0}, x_fp8);
            }
            float xs = s_f32_ld_g((__global__ float*)gen_addr((int5){0, t, 0, 0, 0}, x_scale));

            for (int k = 0; k < K; ++k) {
                int e = s_i32_ld_g((__global__ int*)gen_addr((int5){k, t, 0, 0, 0}, topk_ids));
                unsigned short wb = s_u16_ld_g((__global__ unsigned short*)gen_addr((int5){k, t, 0, 0, 0}, topk_wt));
                float wf = d_bf16_bits_to_f32(wb);
                int dst = gx_pos_slm[e];
                gx_pos_slm[e] = dst + 1;

                for (int j = 0; j < n256; ++j) {
                    v_f8_st_tnsr((int5){j * 256, dst, 0, 0, 0}, x_perm_fp8, gx_tok_vlm[j]);
                }
                s_f32_st_tnsr_s((int5){dst, 0, 0, 0, 0}, x_perm_scale, xs);
                s_f32_st_tnsr_s((int5){dst, 0, 0, 0, 0}, wt_perm, wf);
                s_i32_st_tnsr_s((int5){dst, 0, 0, 0, 0}, src_tk, t * K + k);
            }
        }
    }

    // Zero padded tail rows [cnt[e] .. M_pad[e]) AND pack per-channel FP32->BF16 scales into SRAM!
    const minifloat256 z8 = {0};
    const int n128_w13 = (2 * I) >> 7;
    const int n128_w2 = H >> 7;
    for (int e = c; e < 256; e += 24) {
        if (skip_scale_pack == 0) {
            for (int j = 0; j < n128_w13; ++j) {
                bfloat128 sb = d_ld_f32_scale_as_bf128(j * 128, e, w13_scale_f32);
                v_bf16_st_tnsr((int5){j * 128, e, 0, 0, 0}, w13_scale_bf, sb);
            }
            for (int j = 0; j < n128_w2; ++j) {
                bfloat128 sb = d_ld_f32_scale_as_bf128(j * 128, e, w2_scale_f32);
                v_bf16_st_tnsr((int5){j * 128, e, 0, 0, 0}, w2_scale_bf, sb);
            }
        }
        int n = s_i32_ld_g((__global__ int*)gen_addr((int5){e, 0, 0, 0, 0}, cnt));
        if (n <= 0) continue;
        int m_pad = d_pad_expert_rows(n, tile_step, max_tile);
        int ro = s_i32_ld_g((__global__ int*)gen_addr((int5){e, 0, 0, 0, 0}, row_off));
        for (int r = n; r < m_pad; ++r) {
            int dst = ro + r;
            for (int j = 0; j < n256; ++j) {
                v_f8_st_tnsr((int5){j * 256, dst, 0, 0, 0}, x_perm_fp8, z8);
            }
            s_f32_st_tnsr_s((int5){dst, 0, 0, 0, 0}, x_perm_scale, 0.0f);
        }
    }
}
