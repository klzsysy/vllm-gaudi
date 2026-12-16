// SPDX-License-Identifier: Apache-2.0
// 24-TPC 0-LUT 0-Scalar-Load 0-Spill Batched (B_c=1..2) Exact FP32 64x64 Inverse + L10 + Causal Scaled A!
//
// Compact ICACHE-resident code (~600 instructions, 0 VRF spills!):
// - Step 1: Running mask word (+0x01010101u) + d_exp_fast (0 scalar mul/and/or chains!).
// - Step 2: 4x-unrolled 4-accumulator exact FP32 forward-sub with early exit (m >= i skipped!).
// - Step 3: 4x-unrolled BF16 pack + store.
#include "direct_common.h"

__local__ float64 wy_L[64];    // 16 KiB VLM: strict lower-triangular -L_diag
__local__ float64 wy_inv[64];  // 16 KiB VLM: exact FP32 inverse (I + L)^-1

void main(tensor kk_qk, tensor g_cs_all, tensor beta_all,
          tensor inv0_out, tensor inv1_out, tensor L10_out, tensor A_out,
          int chunk_local_base, int num_b, float q_scale, int gqa_rep) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_wids = num_b << 6;

    const int64 v_lane = (int64)read_lane_id_4b_b();
    const float64 v_zero = (float64)0.0f;
    const float64 v_one = (float64)1.0f;
    const float64 v_qsc = (float64)q_scale;
    const bfloat128 z_bf = {0};

    // Only 4 base shuffle masks live in VRF (0x80..0x83); rest via +0x04040404 / +0x20202020!
    const uint64 u_m0 = (uint64)0x80808080u;
    const uint64 u_m1 = (uint64)0x81818181u;
    const uint64 u_m2 = (uint64)0x82828282u;
    const uint64 u_m3 = (uint64)0x83838383u;
    const uint64 u_step4  = (uint64)0x04040404u;
    const uint64 u_step20 = (uint64)0x20202020u;

    for (int wid = begin[0]; wid < end[0]; ++wid) {
        if (wid >= total_wids) break;
        const int cb = wid >> 6;
        const int lwid = wid & 63;
        const int h = lwid >> 1;
        const int hf = lwid & 1;
        const int hk = (gqa_rep == 2) ? (h >> 1) : ((gqa_rep == 1) ? h : (h / gqa_rep));
        const int cl = chunk_local_base + cb;
        const int h_out = (cb << 5) + h;
        const int hk_in = (gqa_rep == 2) ? ((cb << 4) + hk) : (cb * (32 / gqa_rep) + hk);

        float64 g0 = v_f32_ld_tnsr_b((int5){0, h, cl, 0, 0}, g_cs_all);
        float64 g1 = v_f32_ld_tnsr_b((int5){64, h, cl, 0, 0}, g_cs_all);
        float64 b0 = v_f32_ld_tnsr_b((int5){0, h, cl, 0, 0}, beta_all);
        float64 b1 = v_f32_ld_tnsr_b((int5){64, h, cl, 0, 0}, beta_all);

        // 1. Build -L_diag in VLM wy_L[64] + A_out + L10_out (2x unrolled, 0 spills, 0 scalar stalls!)
        if (hf == 0) {
            for (int dg = 0; dg < 4; ++dg) {
                float64 g_dg = d_bcast_dg(g0, dg);
                float64 b_dg = d_bcast_dg(b0, dg);
                const int ib = dg << 4;
                for (int half_dg = 0; half_dg < 2; ++half_dg) {
                    unsigned int mw = (half_dg == 0) ? 0x80808080u : 0xa0a0a0a0u;
                    const int kb = ib + (half_dg << 3);
                    for (int k = 0; k < 8; k += 2) {
                        const int i0 = kb + k, i1 = i0 + 1;
                        uchar256 mk0 = (uchar256)(uint64)mw;
                        mw += 0x01010101u;
                        uchar256 mk1 = (uchar256)(uint64)mw;
                        mw += 0x01010101u;

                        float64 gi0 = v_f32_shuffle_b(g_dg, mk0, 0, 0);
                        float64 gi1 = v_f32_shuffle_b(g_dg, mk1, 0, 0);
                        float64 bi0 = v_f32_shuffle_b(b_dg, mk0, 0, 0);
                        float64 bi1 = v_f32_shuffle_b(b_dg, mk1, 0, 0);

                        float64 kk0 = d_ld_bf16_linear_f32((int5){0, i0, hk_in, 0, 0}, kk_qk);
                        float64 kk1 = d_ld_bf16_linear_f32((int5){0, i1, hk_in, 0, 0}, kk_qk);
                        float64 d0 = d_exp_fast(gi0 - g0);
                        float64 d1 = d_exp_fast(gi1 - g0);

                        wy_L[i0] = v_f32_sel_less_i32_b(v_lane, i0, -(kk0 * bi0 * d0), v_zero, 0, v_zero, 1, 0);
                        wy_L[i1] = v_f32_sel_less_i32_b(v_lane, i1, -(kk1 * bi1 * d1), v_zero, 0, v_zero, 1, 0);

                        float64 qk0 = d_ld_bf16_linear_f32((int5){0, 128 + i0, hk_in, 0, 0}, kk_qk);
                        float64 qk1 = d_ld_bf16_linear_f32((int5){0, 128 + i1, hk_in, 0, 0}, kk_qk);
                        float64 a0 = v_f32_sel_leq_i32_b(v_lane, i0, qk0 * d0 * v_qsc, v_zero, 0, v_zero, 1, 0);
                        float64 a1 = v_f32_sel_leq_i32_b(v_lane, i1, qk1 * d1 * v_qsc, v_zero, 0, v_zero, 1, 0);

                        v_bf16_st_tnsr((int5){0, i0, h_out, 0, 0}, A_out, v_convert_f32_to_bf16_all_b((float128){a0, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){0, i1, h_out, 0, 0}, A_out, v_convert_f32_to_bf16_all_b((float128){a1, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                    }
                }
            }
        } else {
            for (int dg = 0; dg < 4; ++dg) {
                float64 g_dg = d_bcast_dg(g1, dg);
                float64 b_dg = d_bcast_dg(b1, dg);
                const int ib = dg << 4;
                for (int half_dg = 0; half_dg < 2; ++half_dg) {
                    unsigned int mw = (half_dg == 0) ? 0x80808080u : 0xa0a0a0a0u;
                    const int kb = ib + (half_dg << 3);
                    for (int k = 0; k < 8; ++k) {
                        const int i0 = kb + k;
                        const int r0 = 64 + i0;
                        uchar256 mk0 = (uchar256)(uint64)mw;
                        mw += 0x01010101u;

                        float64 gi0 = v_f32_shuffle_b(g_dg, mk0, 0, 0);
                        float64 bi0 = v_f32_shuffle_b(b_dg, mk0, 0, 0);
                        float64 kkd0 = d_ld_bf16_linear_f32((int5){64, r0, hk_in, 0, 0}, kk_qk);
                        float64 dd0 = d_exp_fast(gi0 - g1);
                        float64 dl0 = d_exp_fast(gi0 - g0);
                        wy_L[i0] = v_f32_sel_less_i32_b(v_lane, i0, -(kkd0 * bi0 * dd0), v_zero, 0, v_zero, 1, 0);

                        float64 qkl0 = d_ld_bf16_linear_f32((int5){0, 128 + r0, hk_in, 0, 0}, kk_qk);
                        float64 qkh0 = d_ld_bf16_linear_f32((int5){64, 128 + r0, hk_in, 0, 0}, kk_qk);
                        float64 al0 = qkl0 * dl0 * v_qsc;
                        float64 ah0 = v_f32_sel_leq_i32_b(v_lane, i0, qkh0 * dd0 * v_qsc, v_zero, 0, v_zero, 1, 0);
                        v_bf16_st_tnsr((int5){0, r0, h_out, 0, 0}, A_out, v_convert_f32_to_bf16_all_b((float128){al0, ah0}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));

                        float64 kkl0 = d_ld_bf16_linear_f32((int5){0, r0, hk_in, 0, 0}, kk_qk);
                        v_bf16_st_tnsr((int5){0, i0, h_out, 0, 0}, L10_out, v_convert_f32_to_bf16_all_b((float128){kkl0 * bi0 * dl0, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                    }
                }
            }
        }

        // 2. Exact FP32 forward-substitution in VLM (4-accumulator 4x-unrolled, early exit, 0 spills!)
        wy_inv[0] = v_f32_sel_eq_i32_b(v_lane, 0, v_one, v_zero, 0, v_zero, 1, 0);
        for (int i = 1; i < 64; ++i) {
            wy_inv[i] = v_zero;
        }

        for (int i = 1; i < 64; ++i) {
            float64 neg_li = wy_L[i];
            float64 a0 = v_f32_sel_eq_i32_b(v_lane, i, v_one, v_zero, 0, v_zero, 1, 0);
            float64 a1 = v_zero, a2 = v_zero, a3 = v_zero;

            for (int dg = 0; dg < 4; ++dg) {
                const int base = dg << 4;
                if (base >= i) break;
                float64 grp = d_bcast_dg(neg_li, dg);

                // q=0 (k=0..3, always needed since base < i)
                a0 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u_m0, 0, 0), wy_inv[base + 0], a0, 0, 1, 0);
                a1 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u_m1, 0, 0), wy_inv[base + 1], a1, 0, 1, 0);
                a2 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u_m2, 0, 0), wy_inv[base + 2], a2, 0, 1, 0);
                a3 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u_m3, 0, 0), wy_inv[base + 3], a3, 0, 1, 0);

                if (base + 4 < i) {
                    a0 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m0 + u_step4), 0, 0), wy_inv[base + 4], a0, 0, 1, 0);
                    a1 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m1 + u_step4), 0, 0), wy_inv[base + 5], a1, 0, 1, 0);
                    a2 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m2 + u_step4), 0, 0), wy_inv[base + 6], a2, 0, 1, 0);
                    a3 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m3 + u_step4), 0, 0), wy_inv[base + 7], a3, 0, 1, 0);
                }
                if (base + 8 < i) {
                    uint64 u8 = u_m0 + u_step20, u9 = u_m1 + u_step20, u10 = u_m2 + u_step20, u11 = u_m3 + u_step20;
                    a0 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u8,  0, 0), wy_inv[base + 8],  a0, 0, 1, 0);
                    a1 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u9,  0, 0), wy_inv[base + 9],  a1, 0, 1, 0);
                    a2 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u10, 0, 0), wy_inv[base + 10], a2, 0, 1, 0);
                    a3 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u11, 0, 0), wy_inv[base + 11], a3, 0, 1, 0);
                }
                if (base + 12 < i) {
                    uint64 u12 = u_m0 + (u_step20 + u_step4), u13 = u_m1 + (u_step20 + u_step4);
                    uint64 u14 = u_m2 + (u_step20 + u_step4), u15 = u_m3 + (u_step20 + u_step4);
                    a0 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u12, 0, 0), wy_inv[base + 12], a0, 0, 1, 0);
                    a1 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u13, 0, 0), wy_inv[base + 13], a1, 0, 1, 0);
                    a2 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u14, 0, 0), wy_inv[base + 14], a2, 0, 1, 0);
                    a3 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u15, 0, 0), wy_inv[base + 15], a3, 0, 1, 0);
                }
            }
            wy_inv[i] = (a0 + a1) + (a2 + a3);
        }

        // 3. 4x-unrolled BF16 pack + store (0 NOPs!)
        if (hf == 0) {
            for (int i = 0; i < 64; i += 4) {
                float64 w0 = wy_inv[i], w1 = wy_inv[i + 1], w2 = wy_inv[i + 2], w3 = wy_inv[i + 3];
                bfloat128 r0 = v_convert_f32_to_bf16_all_b((float128){w0, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
                bfloat128 r1 = v_convert_f32_to_bf16_all_b((float128){w1, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
                bfloat128 r2 = v_convert_f32_to_bf16_all_b((float128){w2, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
                bfloat128 r3 = v_convert_f32_to_bf16_all_b((float128){w3, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
                v_bf16_st_tnsr((int5){0, i,     h_out, 0, 0}, inv0_out, r0);
                v_bf16_st_tnsr((int5){0, i + 1, h_out, 0, 0}, inv0_out, r1);
                v_bf16_st_tnsr((int5){0, i + 2, h_out, 0, 0}, inv0_out, r2);
                v_bf16_st_tnsr((int5){0, i + 3, h_out, 0, 0}, inv0_out, r3);
            }
        } else {
            for (int i = 0; i < 64; i += 4) {
                float64 w0 = wy_inv[i], w1 = wy_inv[i + 1], w2 = wy_inv[i + 2], w3 = wy_inv[i + 3];
                bfloat128 r0 = v_convert_f32_to_bf16_all_b((float128){w0, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
                bfloat128 r1 = v_convert_f32_to_bf16_all_b((float128){w1, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
                bfloat128 r2 = v_convert_f32_to_bf16_all_b((float128){w2, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
                bfloat128 r3 = v_convert_f32_to_bf16_all_b((float128){w3, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
                v_bf16_st_tnsr((int5){0, i,     h_out, 0, 0}, inv1_out, r0);
                v_bf16_st_tnsr((int5){0, i + 1, h_out, 0, 0}, inv1_out, r1);
                v_bf16_st_tnsr((int5){0, i + 2, h_out, 0, 0}, inv1_out, r2);
                v_bf16_st_tnsr((int5){0, i + 3, h_out, 0, 0}, inv1_out, r3);
            }
        }
    }
}
