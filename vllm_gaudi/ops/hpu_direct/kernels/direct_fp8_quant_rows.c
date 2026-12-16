// SPDX-License-Identifier: Apache-2.0
// 24-TPC Fast Per-Row Dynamic FP8 E4M3 Activation Quantizer (HBM -> SRAM or HBM -> HBM)!
// Reads x_bf16 [K, M_total] starting at row_base for M_tile rows (K % 256 == 0, K <= 8192),
// caches row in VLM (<= 16 KiB) for single HBM read, computes 128-lane BF16 absmax -> scale -> FP8 E4M3!
// Grid: [M_tile, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

__local__ bfloat128 qr_row_vlm[64];  // 16 KiB VLM (supports up to K=8192 in single read!)

void main(tensor x_bf16, tensor x_fp8, tensor x_scale,
          int row_base, int M_tile, int K, float fp8_max, int linear_f8) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < M_tile) ? end[0] : M_tile;
    if (begin[0] >= lim) return;
    const int n128 = K >> 7;
    const float inv_fp8_max = 1.0f / (fp8_max * 0.99f);
    const bfloat128 z_bf = {0};
    const minifloat256 z_f8 = {0};

    const uint64 lid = as_uint64(read_lane_id_4b_b());
    const uint64 l8 = lid & 7u;
    const uint64 grp = (lid & 8u) << 2;
    const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
    const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);

    for (int m = begin[0]; m < lim; ++m) {
        const int src_m = row_base + m;
        bfloat128 am0 = z_bf, am1 = z_bf, am2 = z_bf, am3 = z_bf;
        int j = 0;
        #pragma loop_unroll(1)
        for (; j + 3 < n128; j += 4) {
            bfloat128 b0 = v_bf16_ld_tnsr_b((int5){j << 7,       src_m, 0, 0, 0}, x_bf16);
            bfloat128 b1 = v_bf16_ld_tnsr_b((int5){(j + 1) << 7, src_m, 0, 0, 0}, x_bf16);
            bfloat128 b2 = v_bf16_ld_tnsr_b((int5){(j + 2) << 7, src_m, 0, 0, 0}, x_bf16);
            bfloat128 b3 = v_bf16_ld_tnsr_b((int5){(j + 3) << 7, src_m, 0, 0, 0}, x_bf16);
            qr_row_vlm[j]     = b0;
            qr_row_vlm[j + 1] = b1;
            qr_row_vlm[j + 2] = b2;
            qr_row_vlm[j + 3] = b3;
            am0 = v_bf16_max_b(am0, v_bf16_abs_b(b0, 0, z_bf, 1, 0), 0, am0, 1, 0);
            am1 = v_bf16_max_b(am1, v_bf16_abs_b(b1, 0, z_bf, 1, 0), 0, am1, 1, 0);
            am2 = v_bf16_max_b(am2, v_bf16_abs_b(b2, 0, z_bf, 1, 0), 0, am2, 1, 0);
            am3 = v_bf16_max_b(am3, v_bf16_abs_b(b3, 0, z_bf, 1, 0), 0, am3, 1, 0);
        }
        for (; j < n128; j += 2) {
            bfloat128 b0 = v_bf16_ld_tnsr_b((int5){j << 7,       src_m, 0, 0, 0}, x_bf16);
            bfloat128 b1 = v_bf16_ld_tnsr_b((int5){(j + 1) << 7, src_m, 0, 0, 0}, x_bf16);
            qr_row_vlm[j]     = b0;
            qr_row_vlm[j + 1] = b1;
            am0 = v_bf16_max_b(am0, v_bf16_abs_b(b0, 0, z_bf, 1, 0), 0, am0, 1, 0);
            am1 = v_bf16_max_b(am1, v_bf16_abs_b(b1, 0, z_bf, 1, 0), 0, am1, 1, 0);
        }
        bfloat128 am_all = v_bf16_max_b(v_bf16_max_b(am0, am1, 0, am0, 1, 0),
                                        v_bf16_max_b(am2, am3, 0, am2, 1, 0), 0, am0, 1, 0);
        float128 af = v_convert_bf16_to_f32_all_b(am_all, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_max_b(af.v1, af.v2, 0, af.v1, 1, 0);
        amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, amax, 1, 0);
        amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, amax, 1, 0);
        amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms8, 0, 0), 0, amax, 1, 0);
        amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms4, 0, 0), 0, amax, 1, 0);
        amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms2, 0, 0), 0, amax, 1, 0);
        amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms1, 0, 0), 0, amax, 1, 0);
        float64 sc = (amax + (float64)1e-8f) * (float64)inv_fp8_max;
        v_f32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, x_scale, sc, 0, 0);

        float64 inv_s = d_recip_fast(sc);
        bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, z_bf, 1, 0);
        j = 0;
        if (linear_f8 == 0) {
            #pragma loop_unroll(1)
            for (; j + 3 < n128; j += 4) {
                bfloat128 q0 = v_bf16_mul_b(qr_row_vlm[j],     inv_b, 0, z_bf, 1, 0);
                bfloat128 q1 = v_bf16_mul_b(qr_row_vlm[j + 1], inv_b, 0, z_bf, 1, 0);
                bfloat128 q2 = v_bf16_mul_b(qr_row_vlm[j + 2], inv_b, 0, z_bf, 1, 0);
                bfloat128 q3 = v_bf16_mul_b(qr_row_vlm[j + 3], inv_b, 0, z_bf, 1, 0);
                v_f8_st_tnsr((int5){j << 7,       m, 0, 0, 0}, x_fp8,
                             v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE, z_f8, 1, 0));
                v_f8_st_tnsr((int5){(j + 2) << 7, m, 0, 0, 0}, x_fp8,
                             v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE, z_f8, 1, 0));
            }
            for (; j < n128; j += 2) {
                bfloat128 q0 = v_bf16_mul_b(qr_row_vlm[j],     inv_b, 0, z_bf, 1, 0);
                bfloat128 q1 = v_bf16_mul_b(qr_row_vlm[j + 1], inv_b, 0, z_bf, 1, 0);
                v_f8_st_tnsr((int5){j << 7, m, 0, 0, 0}, x_fp8,
                             v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE, z_f8, 1, 0));
            }
        } else {
            #pragma loop_unroll(1)
            for (; j + 3 < n128; j += 4) {
                bfloat128 q0 = v_bf16_mul_b(qr_row_vlm[j],     inv_b, 0, z_bf, 1, 0);
                bfloat128 q1 = v_bf16_mul_b(qr_row_vlm[j + 1], inv_b, 0, z_bf, 1, 0);
                bfloat128 q2 = v_bf16_mul_b(qr_row_vlm[j + 2], inv_b, 0, z_bf, 1, 0);
                bfloat128 q3 = v_bf16_mul_b(qr_row_vlm[j + 3], inv_b, 0, z_bf, 1, 0);
                v_f8_st_tnsr((int5){j << 7,       m, 0, 0, 0}, x_fp8,
                             v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR, z_f8, 1, 0));
                v_f8_st_tnsr((int5){(j + 2) << 7, m, 0, 0, 0}, x_fp8,
                             v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE | SW_LINEAR, z_f8, 1, 0));
            }
            for (; j < n128; j += 2) {
                bfloat128 q0 = v_bf16_mul_b(qr_row_vlm[j],     inv_b, 0, z_bf, 1, 0);
                bfloat128 q1 = v_bf16_mul_b(qr_row_vlm[j + 1], inv_b, 0, z_bf, 1, 0);
                v_f8_st_tnsr((int5){j << 7, m, 0, 0, 0}, x_fp8,
                             v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR, z_f8, 1, 0));
            }
        }
    }
}
