// SPDX-License-Identifier: Apache-2.0
// 24-TPC 0-LUT VRF-Resident Triangular 4-Way SIMD 16x16 Exact Inverse + 2-Row-Packed X16/E_neg/L10 + A_mat!
// Eliminates pack_inv32 & pack_inv64 completely: outputs contiguous [64, 64] X16 & E_neg
// (viewed as [128, 32, B] for 2x fewer converts/stores!) for 4-MME Nilpotent-4 64x64 inversion:
//   Y = X16 @ E_neg,  Y2 = Y @ Y,  diag1(Y, Y2),  T = (I+Y2) @ (I+Y),  inv64 = T @ X16.
// Grid: [num_b * 64, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

__local__ float64 wy_L16[16];  // 4 KiB VLM: DG0=-D0, DG1=-D1, DG2=-D2, DG3=-D3
__local__ float64 wy_inv[16];  // 4 KiB VLM: compact X16 emission (keeps .text < 24 KiB -> 100% I-cache!)
__local__ float64 wy_ep[4];    // 1 KiB VLM: HF1 ep scalars

#define WY_W_DG01 (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1)
#define WY_W_DG23 (SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

static inline float64 bcast_in_dg16_fast(float64 v, int j) {
    unsigned int b = (unsigned int)((j & 7) | ((j & 8) << 2) | 0x80);
    return v_f32_shuffle_b(v, (uchar256)(uint64)(b * 0x01010101u), 0, 0);
}

void main(tensor kk_qk, tensor g_cs_all, tensor beta_all,
          tensor X16_out, tensor E_neg_out,
          tensor L10_out, tensor A_out,
          int chunk_local_base, int num_b, float q_scale, int gqa_rep) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_wids = num_b << 6;
    const int half_blocks = num_b << 5;

    const int64 v_lane = (int64)read_lane_id_4b_b();
    const float64 v_zero = (float64)0.0f;
    const float64 v_one = (float64)1.0f;
    const float64 v_qsc = (float64)q_scale;
    const bfloat128 z_bf = {0};

    #pragma loop_unroll(1)
    for (int wid = begin[0]; wid < end[0]; ++wid) {
        if (wid >= total_wids) break;
        const int cb = wid >> 6;
        const int lwid = wid & 63;
        const int h = lwid >> 1;
        const int hf = lwid & 1;
        const int hk = (gqa_rep == 2) ? (h >> 1) : ((gqa_rep == 1) ? h : (h / gqa_rep));
        const int cl = chunk_local_base + cb;
        const int h_out = (cb << 5) + h;
        const int bid = (hf == 0) ? h_out : (half_blocks + h_out);
        const int hk_in = (gqa_rep == 2) ? ((cb << 4) + hk) : (cb * (32 / gqa_rep) + hk);

        // 1. Build wy_L16[0..15] + 2-row-packed E_neg_out [128,32,B] + L10_out [128,32,H] + A_out [128,128,H]
        // ZERO SW_LINEAR inside inner loops! Pre-packs e_neg ONCE per wid -> 10x fewer pack/mov_dg ops!
        const short128 v_lane128 = (short128)read_lane_id_2b_b();
        const short128 v_lane64_bf = v_lane128 & (short128)63;
        if (hf == 0) {
            float64 g0 = v_f32_ld_tnsr_b((int5){0, h, cl, 0, 0}, g_cs_all);
            float64 b0 = v_f32_ld_tnsr_b((int5){0, h, cl, 0, 0}, beta_all);
            float span_s = s_f32_ld_g((__global__ float*)gen_addr((int5){0, h, cl, 0, 0}, g_cs_all)) -
                           s_f32_ld_g((__global__ float*)gen_addr((int5){63, h, cl, 0, 0}, g_cs_all));
            if (span_s <= 140.0f && span_s >= -140.0f) {
                float64 g_mid = (d_bcast_lane64(g0, 0) + d_bcast_lane64(g0, 63)) * (float64)0.5f;
                float64 e_pos = d_exp_nolut(g0 - g_mid);
                float64 e_neg = d_exp_nolut(g_mid - g0);
                float64 neg_e_neg = -e_neg;
                float64 e_pb = e_pos * b0;
                float64 e_pq = e_pos * v_qsc;
                // Pre-pack ONCE per wid (0 SW_LINEAR inside the 64-row loop!):
                bfloat128 eneg0_q_bf = v_convert_f32_to_bf16_all_b((float128){e_neg, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
                bfloat128 eneg0_k_bf = v_convert_f32_to_bf16_all_b((float128){neg_e_neg, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);

                #pragma loop_unroll(1)
                for (int dg = 0; dg < 4; ++dg) {
                    const int ib = dg << 4;
                    float64 epb_dg = d_bcast_dg(e_pb, dg);
                    float64 epq_dg = d_bcast_dg(e_pq, dg);
                    #pragma loop_unroll(1)
                    for (int hd = 0; hd < 2; ++hd) {
                        unsigned int mw = (hd == 0) ? 0x80808080u : 0xa0a0a0a0u;
                        const int kb = hd << 3;
                        #pragma loop_unroll(1)
                        for (int kk_i = 0; kk_i < 8; kk_i += 2) {
                            const int k0 = kb + kk_i, k1 = k0 + 1;
                            const int i0 = ib + k0, i1 = i0 + 1;
                            const int rp = i0 >> 1;
                            uchar256 mk0 = (uchar256)(uint64)mw; mw += 0x01010101u;
                            uchar256 mk1 = (uchar256)(uint64)mw; mw += 0x01010101u;

                            bfloat128 qk0_bf = v_bf16_ld_tnsr_b((int5){0, 128 + i0, hk_in, 0, 0}, kk_qk);
                            bfloat128 qk1_bf = v_bf16_ld_tnsr_b((int5){0, 128 + i1, hk_in, 0, 0}, kk_qk);
                            bfloat128 kk0_bf = v_bf16_ld_tnsr_b((int5){0, i0,       hk_in, 0, 0}, kk_qk);
                            bfloat128 kk1_bf = v_bf16_ld_tnsr_b((int5){0, i1,       hk_in, 0, 0}, kk_qk);
                            float64 kk0 = d_ld_bf16_linear_f32((int5){0, i0, hk_in, 0, 0}, kk_qk);
                            float64 kk1 = d_ld_bf16_linear_f32((int5){0, i1, hk_in, 0, 0}, kk_qk);

                            float64 sq0 = v_f32_shuffle_b(epq_dg, mk0, 0, 0);
                            float64 sb0 = v_f32_shuffle_b(epb_dg, mk0, 0, 0);
                            float64 sq1 = v_f32_shuffle_b(epq_dg, mk1, 0, 0);
                            float64 sb1 = v_f32_shuffle_b(epb_dg, mk1, 0, 0);

                            // Broadcast scalar sq/sb -> 1-cycle non-SW_LINEAR convert!
                            bfloat128 sq0_b = v_convert_f32_to_bf16_all_b((float128){sq0, sq0}, SW_RHNE, z_bf, 1, 0);
                            bfloat128 sq1_b = v_convert_f32_to_bf16_all_b((float128){sq1, sq1}, SW_RHNE, z_bf, 1, 0);
                            bfloat128 sb0_b = v_convert_f32_to_bf16_all_b((float128){sb0, sb0}, SW_RHNE, z_bf, 1, 0);
                            bfloat128 sb1_b = v_convert_f32_to_bf16_all_b((float128){sb1, sb1}, SW_RHNE, z_bf, 1, 0);

                            bfloat128 ab0 = v_bf16_mul_b(qk0_bf, v_bf16_mul_b(eneg0_q_bf, sq0_b, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
                            bfloat128 ab1 = v_bf16_mul_b(qk1_bf, v_bf16_mul_b(eneg0_q_bf, sq1_b, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
                            ab0 = v_bf16_sel_leq_i16_b(v_lane128, (short)i0, ab0, z_bf, 0, z_bf, 1, 0);
                            ab1 = v_bf16_sel_leq_i16_b(v_lane128, (short)i1, ab1, z_bf, 0, z_bf, 1, 0);
                            v_bf16_st_tnsr((int5){0, i0, h_out, 0, 0}, A_out, ab0);
                            v_bf16_st_tnsr((int5){0, i1, h_out, 0, 0}, A_out, ab1);

                            bfloat128 lb0 = v_bf16_mul_b(kk0_bf, v_bf16_mul_b(eneg0_k_bf, sb0_b, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
                            bfloat128 lb1 = v_bf16_mul_b(kk1_bf, v_bf16_mul_b(eneg0_k_bf, sb1_b, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
                            bfloat128 en_p = as_bfloat128(v_f32_mov_dual_group_all_b(
                                as_float64(lb1), 0xffffffff, 0, 0, 0, 1, WY_W_DG23, as_float64(lb0)));
                            en_p = v_bf16_sel_less_i16_b(v_lane64_bf, (short)ib, en_p, z_bf, 0, z_bf, 1, 0);
                            v_bf16_st_tnsr((int5){0, rp, bid, 0, 0}, E_neg_out, en_p);

                            // Exact FP32 diagonal 16x16 blocks for wy_L16:
                            float64 l0 = kk0 * (neg_e_neg * sb0);
                            float64 l1 = kk1 * (neg_e_neg * sb1);
                            float64 d0 = v_f32_sel_less_i32_b(v_lane, i0, l0, v_zero, 0, v_zero, 1, 0);
                            float64 d1 = v_f32_sel_less_i32_b(v_lane, i1, l1, v_zero, 0, v_zero, 1, 0);
                            wy_L16[k0] = v_f32_sel_geq_i32_b(v_lane, ib, d0, wy_L16[k0], 0, v_zero, 1, 0);
                            wy_L16[k1] = v_f32_sel_geq_i32_b(v_lane, ib, d1, wy_L16[k1], 0, v_zero, 1, 0);
                        }
                    }
                }
            } else {
                #pragma loop_unroll(1)
                for (int dg = 0; dg < 4; ++dg) {
                    float64 g_dg = d_bcast_dg(g0, dg), b_dg = d_bcast_dg(b0, dg);
                    const int ib = dg << 4;
                    #pragma loop_unroll(1)
                    for (int k = 0; k < 16; k += 2) {
                        const int i0 = ib + k, i1 = i0 + 1, rp = i0 >> 1;
                        float64 dec0 = d_exp_fast(d_bcast_in_dg16(g_dg, k) - g0);
                        float64 l0 = -(d_ld_bf16_linear_f32((int5){0, i0, hk_in, 0, 0}, kk_qk) * d_bcast_in_dg16(b_dg, k) * dec0);
                        float64 a0 = v_f32_sel_leq_i32_b(v_lane, i0, d_ld_bf16_linear_f32((int5){0, 128 + i0, hk_in, 0, 0}, kk_qk) * dec0 * v_qsc, v_zero, 0, v_zero, 1, 0);
                        v_bf16_st_tnsr((int5){0, i0, h_out, 0, 0}, A_out, v_convert_f32_to_bf16_all_b((float128){a0, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                        float64 d0 = v_f32_sel_less_i32_b(v_lane, i0, l0, v_zero, 0, v_zero, 1, 0);
                        wy_L16[k] = v_f32_sel_geq_i32_b(v_lane, ib, d0, wy_L16[k], 0, v_zero, 1, 0);

                        float64 dec1 = d_exp_fast(d_bcast_in_dg16(g_dg, k + 1) - g0);
                        float64 l1 = -(d_ld_bf16_linear_f32((int5){0, i1, hk_in, 0, 0}, kk_qk) * d_bcast_in_dg16(b_dg, k + 1) * dec1);
                        float64 a1 = v_f32_sel_leq_i32_b(v_lane, i1, d_ld_bf16_linear_f32((int5){0, 128 + i1, hk_in, 0, 0}, kk_qk) * dec1 * v_qsc, v_zero, 0, v_zero, 1, 0);
                        v_bf16_st_tnsr((int5){0, i1, h_out, 0, 0}, A_out, v_convert_f32_to_bf16_all_b((float128){a1, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                        float64 d1 = v_f32_sel_less_i32_b(v_lane, i1, l1, v_zero, 0, v_zero, 1, 0);
                        wy_L16[k + 1] = v_f32_sel_geq_i32_b(v_lane, ib, d1, wy_L16[k + 1], 0, v_zero, 1, 0);
                        float64 e0 = v_f32_sel_less_i32_b(v_lane, ib, l0, v_zero, 0, v_zero, 1, 0);
                        float64 e1 = v_f32_sel_less_i32_b(v_lane, ib, l1, v_zero, 0, v_zero, 1, 0);
                        v_bf16_st_tnsr((int5){0, rp, bid, 0, 0}, E_neg_out, v_convert_f32_to_bf16_all_b((float128){e0, e1}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                    }
                }
            }
        } else {
            float64 g0 = v_f32_ld_tnsr_b((int5){0, h, cl, 0, 0}, g_cs_all);
            float64 g1 = v_f32_ld_tnsr_b((int5){64, h, cl, 0, 0}, g_cs_all);
            float64 b1 = v_f32_ld_tnsr_b((int5){64, h, cl, 0, 0}, beta_all);
            float span128 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, h, cl, 0, 0}, g_cs_all)) -
                            s_f32_ld_g((__global__ float*)gen_addr((int5){127, h, cl, 0, 0}, g_cs_all));
            if (span128 <= 140.0f && span128 >= -140.0f) {
                float64 g_midc = (d_bcast_lane64(g0, 0) + d_bcast_lane64(g1, 63)) * (float64)0.5f;
                float64 ec_pos = d_exp_nolut(g1 - g_midc);
                float64 ec_neg0 = d_exp_nolut(g_midc - g0);
                float64 ec_neg1 = d_exp_nolut(g_midc - g1);
                float64 neg_ec_neg1 = -ec_neg1;
                wy_ep[0] = ec_pos * b1;
                wy_ep[1] = ec_pos * v_qsc;
                // Pre-pack ONCE per wid (0 SW_LINEAR inside the 64-row loop!):
                //   eneg_q_bf = [+exp(g_midc - g0), +exp(g_midc - g1)] for A_out
                //   eneg_k_bf = [+exp(g_midc - g0), -exp(g_midc - g1)] for L10_out (lo64) & E_neg_out (hi64)
                bfloat128 eneg_q_bf = v_convert_f32_to_bf16_all_b((float128){ec_neg0, ec_neg1},     SW_RHNE | SW_LINEAR, z_bf, 1, 0);
                bfloat128 eneg_k_bf = v_convert_f32_to_bf16_all_b((float128){ec_neg0, neg_ec_neg1}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);

                #pragma loop_unroll(1)
                for (int dg = 0; dg < 4; ++dg) {
                    const int ib = dg << 4;
                    float64 ecb_dg = d_bcast_dg(wy_ep[0], dg);
                    float64 ecq_dg = d_bcast_dg(wy_ep[1], dg);
                    #pragma loop_unroll(1)
                    for (int hd = 0; hd < 2; ++hd) {
                        unsigned int mw = (hd == 0) ? 0x80808080u : 0xa0a0a0a0u;
                        const int kb = hd << 3;
                        #pragma loop_unroll(1)
                        for (int kk_i = 0; kk_i < 8; kk_i += 2) {
                            const int k0 = kb + kk_i, k1 = k0 + 1;
                            const int i0 = ib + k0, i1 = i0 + 1;
                            const int r0 = 64 + i0, r1 = 64 + i1;
                            const int rp = i0 >> 1;
                            uchar256 mk0 = (uchar256)(uint64)mw; mw += 0x01010101u;
                            uchar256 mk1 = (uchar256)(uint64)mw; mw += 0x01010101u;

                            bfloat128 qk0_bf = v_bf16_ld_tnsr_b((int5){0, 128 + r0, hk_in, 0, 0}, kk_qk);
                            bfloat128 qk1_bf = v_bf16_ld_tnsr_b((int5){0, 128 + r1, hk_in, 0, 0}, kk_qk);
                            bfloat128 kk0_bf = v_bf16_ld_tnsr_b((int5){0, r0,       hk_in, 0, 0}, kk_qk);
                            bfloat128 kk1_bf = v_bf16_ld_tnsr_b((int5){0, r1,       hk_in, 0, 0}, kk_qk);
                            float64 kkd0 = d_ld_bf16_linear_f32((int5){64, r0, hk_in, 0, 0}, kk_qk);
                            float64 kkd1 = d_ld_bf16_linear_f32((int5){64, r1, hk_in, 0, 0}, kk_qk);

                            float64 sq0 = v_f32_shuffle_b(ecq_dg, mk0, 0, 0);
                            float64 sb0 = v_f32_shuffle_b(ecb_dg, mk0, 0, 0);
                            float64 sq1 = v_f32_shuffle_b(ecq_dg, mk1, 0, 0);
                            float64 sb1 = v_f32_shuffle_b(ecb_dg, mk1, 0, 0);

                            bfloat128 sq0_b = v_convert_f32_to_bf16_all_b((float128){sq0, sq0}, SW_RHNE, z_bf, 1, 0);
                            bfloat128 sq1_b = v_convert_f32_to_bf16_all_b((float128){sq1, sq1}, SW_RHNE, z_bf, 1, 0);
                            bfloat128 sb0_b = v_convert_f32_to_bf16_all_b((float128){sb0, sb0}, SW_RHNE, z_bf, 1, 0);
                            bfloat128 sb1_b = v_convert_f32_to_bf16_all_b((float128){sb1, sb1}, SW_RHNE, z_bf, 1, 0);

                            // A_out (0 SW_LINEAR!):
                            bfloat128 ab0 = v_bf16_mul_b(qk0_bf, v_bf16_mul_b(eneg_q_bf, sq0_b, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
                            bfloat128 ab1 = v_bf16_mul_b(qk1_bf, v_bf16_mul_b(eneg_q_bf, sq1_b, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
                            ab0 = v_bf16_sel_leq_i16_b(v_lane128, (short)r0, ab0, z_bf, 0, z_bf, 1, 0);
                            ab1 = v_bf16_sel_leq_i16_b(v_lane128, (short)r1, ab1, z_bf, 0, z_bf, 1, 0);
                            v_bf16_st_tnsr((int5){0, r0, h_out, 0, 0}, A_out, ab0);
                            v_bf16_st_tnsr((int5){0, r1, h_out, 0, 0}, A_out, ab1);

                            // L10_out + E_neg_out (0 SW_LINEAR, 1-cycle mov_dg pack!):
                            bfloat128 ll0 = v_bf16_mul_b(kk0_bf, v_bf16_mul_b(eneg_k_bf, sb0_b, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
                            bfloat128 ll1 = v_bf16_mul_b(kk1_bf, v_bf16_mul_b(eneg_k_bf, sb1_b, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
                            bfloat128 l10_p = as_bfloat128(v_f32_mov_dual_group_all_b(
                                as_float64(ll1), 0xffffffff, 0, 0, 0, 1, WY_W_DG23, as_float64(ll0)));
                            v_bf16_st_tnsr((int5){0, rp, h_out, 0, 0}, L10_out, l10_p);
                            bfloat128 en_p = as_bfloat128(v_f32_mov_dual_group_all_b(
                                as_float64(ll0), 0xffffffff, 2, 3, 0, 0, WY_W_DG01, as_float64(ll1)));
                            en_p = v_bf16_sel_less_i16_b(v_lane64_bf, (short)ib, en_p, z_bf, 0, z_bf, 1, 0);
                            v_bf16_st_tnsr((int5){0, rp, bid, 0, 0}, E_neg_out, en_p);

                            // Exact FP32 diagonal 16x16 blocks for wy_L16:
                            float64 l0 = kkd0 * (neg_ec_neg1 * sb0);
                            float64 l1 = kkd1 * (neg_ec_neg1 * sb1);
                            float64 d0 = v_f32_sel_less_i32_b(v_lane, i0, l0, v_zero, 0, v_zero, 1, 0);
                            float64 d1 = v_f32_sel_less_i32_b(v_lane, i1, l1, v_zero, 0, v_zero, 1, 0);
                            wy_L16[k0] = v_f32_sel_geq_i32_b(v_lane, ib, d0, wy_L16[k0], 0, v_zero, 1, 0);
                            wy_L16[k1] = v_f32_sel_geq_i32_b(v_lane, ib, d1, wy_L16[k1], 0, v_zero, 1, 0);
                        }
                    }
                }
            } else {
                #pragma loop_unroll(1)
                for (int dg = 0; dg < 4; ++dg) {
                    float64 g_dg = d_bcast_dg(g1, dg), b_dg = d_bcast_dg(b1, dg);
                    const int ib = dg << 4;
                    #pragma loop_unroll(1)
                    for (int k = 0; k < 16; k += 2) {
                        const int i0 = ib + k, i1 = i0 + 1, r0 = 64 + i0, r1 = 64 + i1, rp = i0 >> 1;
                        float64 dd0 = d_exp_fast(d_bcast_in_dg16(g_dg, k) - g1);
                        float64 dl0 = d_exp_fast(d_bcast_in_dg16(g_dg, k) - g0);
                        float64 bi0 = d_bcast_in_dg16(b_dg, k);
                        float64 al0 = d_ld_bf16_linear_f32((int5){0, 128 + r0, hk_in, 0, 0}, kk_qk) * dl0 * v_qsc;
                        float64 ah0 = v_f32_sel_leq_i32_b(v_lane, i0, d_ld_bf16_linear_f32((int5){64, 128 + r0, hk_in, 0, 0}, kk_qk) * dd0 * v_qsc, v_zero, 0, v_zero, 1, 0);
                        v_bf16_st_tnsr((int5){0, r0, h_out, 0, 0}, A_out, v_convert_f32_to_bf16_all_b((float128){al0, ah0}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                        float64 l10_0 = d_ld_bf16_linear_f32((int5){0, r0, hk_in, 0, 0}, kk_qk) * bi0 * dl0;
                        float64 l0 = -(d_ld_bf16_linear_f32((int5){64, r0, hk_in, 0, 0}, kk_qk) * bi0 * dd0);
                        float64 d0 = v_f32_sel_less_i32_b(v_lane, i0, l0, v_zero, 0, v_zero, 1, 0);
                        wy_L16[k] = v_f32_sel_geq_i32_b(v_lane, ib, d0, wy_L16[k], 0, v_zero, 1, 0);

                        float64 dd1 = d_exp_fast(d_bcast_in_dg16(g_dg, k + 1) - g1);
                        float64 dl1 = d_exp_fast(d_bcast_in_dg16(g_dg, k + 1) - g0);
                        float64 bi1 = d_bcast_in_dg16(b_dg, k + 1);
                        float64 al1 = d_ld_bf16_linear_f32((int5){0, 128 + r1, hk_in, 0, 0}, kk_qk) * dl1 * v_qsc;
                        float64 ah1 = v_f32_sel_leq_i32_b(v_lane, i1, d_ld_bf16_linear_f32((int5){64, 128 + r1, hk_in, 0, 0}, kk_qk) * dd1 * v_qsc, v_zero, 0, v_zero, 1, 0);
                        v_bf16_st_tnsr((int5){0, r1, h_out, 0, 0}, A_out, v_convert_f32_to_bf16_all_b((float128){al1, ah1}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                        float64 l10_1 = d_ld_bf16_linear_f32((int5){0, r1, hk_in, 0, 0}, kk_qk) * bi1 * dl1;
                        v_bf16_st_tnsr((int5){0, rp, h_out, 0, 0}, L10_out, v_convert_f32_to_bf16_all_b((float128){l10_0, l10_1}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                        float64 l1 = -(d_ld_bf16_linear_f32((int5){64, r1, hk_in, 0, 0}, kk_qk) * bi1 * dd1);
                        float64 d1 = v_f32_sel_less_i32_b(v_lane, i1, l1, v_zero, 0, v_zero, 1, 0);
                        wy_L16[k + 1] = v_f32_sel_geq_i32_b(v_lane, ib, d1, wy_L16[k + 1], 0, v_zero, 1, 0);
                        float64 e0 = v_f32_sel_less_i32_b(v_lane, ib, l0, v_zero, 0, v_zero, 1, 0);
                        float64 e1 = v_f32_sel_less_i32_b(v_lane, ib, l1, v_zero, 0, v_zero, 1, 0);
                        v_bf16_st_tnsr((int5){0, rp, bid, 0, 0}, E_neg_out, v_convert_f32_to_bf16_all_b((float128){e0, e1}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                    }
                }
            }
        }

        // 2. VRF-Resident Triangular 4-Way SIMD 16x16 Exact FP32 Forward-Substitution!
        const int64 v_lane16 = v_lane & 15;
        float64 inv0 = v_f32_sel_eq_i32_b(v_lane16, 0, v_one, v_zero, 0, v_zero, 1, 0);
        float64 lk, a0, a1, a2, a3;

        lk = wy_L16[1];
        float64 inv1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 1, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);

        lk = wy_L16[2];
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 2, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);
        float64 inv2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 1), inv1, a0, 0, 1, 0);

        lk = wy_L16[3];
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 3, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);
        a1 = bcast_in_dg16_fast(lk, 1) * inv1;
        float64 inv3 = v_f32_mac_b(bcast_in_dg16_fast(lk, 2), inv2, a0 + a1, 0, 1, 0);

        lk = wy_L16[4];
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 4, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);
        a1 = bcast_in_dg16_fast(lk, 1) * inv1;
        a2 = bcast_in_dg16_fast(lk, 2) * inv2;
        a3 = bcast_in_dg16_fast(lk, 3) * inv3;
        float64 inv4 = (a0 + a1) + (a2 + a3);

        lk = wy_L16[5];
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 5, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);
        a1 = bcast_in_dg16_fast(lk, 1) * inv1;
        a2 = bcast_in_dg16_fast(lk, 2) * inv2;
        a3 = bcast_in_dg16_fast(lk, 3) * inv3;
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 4), inv4, a0, 0, 1, 0);
        float64 inv5 = (a0 + a1) + (a2 + a3);

        lk = wy_L16[6];
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 6, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);
        a1 = bcast_in_dg16_fast(lk, 1) * inv1;
        a2 = bcast_in_dg16_fast(lk, 2) * inv2;
        a3 = bcast_in_dg16_fast(lk, 3) * inv3;
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 4), inv4, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 5), inv5, a1, 0, 1, 0);
        float64 inv6 = (a0 + a1) + (a2 + a3);

        lk = wy_L16[7];
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 7, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);
        a1 = bcast_in_dg16_fast(lk, 1) * inv1;
        a2 = bcast_in_dg16_fast(lk, 2) * inv2;
        a3 = bcast_in_dg16_fast(lk, 3) * inv3;
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 4), inv4, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 5), inv5, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 6), inv6, a2, 0, 1, 0);
        float64 inv7 = (a0 + a1) + (a2 + a3);

        lk = wy_L16[8];
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 8, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);
        a1 = bcast_in_dg16_fast(lk, 1) * inv1;
        a2 = bcast_in_dg16_fast(lk, 2) * inv2;
        a3 = bcast_in_dg16_fast(lk, 3) * inv3;
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 4), inv4, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 5), inv5, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 6), inv6, a2, 0, 1, 0);
        a3 = v_f32_mac_b(bcast_in_dg16_fast(lk, 7), inv7, a3, 0, 1, 0);
        float64 inv8 = (a0 + a1) + (a2 + a3);

        lk = wy_L16[9];
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 9, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);
        a1 = bcast_in_dg16_fast(lk, 1) * inv1;
        a2 = bcast_in_dg16_fast(lk, 2) * inv2;
        a3 = bcast_in_dg16_fast(lk, 3) * inv3;
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 4), inv4, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 5), inv5, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 6), inv6, a2, 0, 1, 0);
        a3 = v_f32_mac_b(bcast_in_dg16_fast(lk, 7), inv7, a3, 0, 1, 0);
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 8), inv8, a0, 0, 1, 0);
        float64 inv9 = (a0 + a1) + (a2 + a3);

        lk = wy_L16[10];
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 10, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);
        a1 = bcast_in_dg16_fast(lk, 1) * inv1;
        a2 = bcast_in_dg16_fast(lk, 2) * inv2;
        a3 = bcast_in_dg16_fast(lk, 3) * inv3;
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 4), inv4, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 5), inv5, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 6), inv6, a2, 0, 1, 0);
        a3 = v_f32_mac_b(bcast_in_dg16_fast(lk, 7), inv7, a3, 0, 1, 0);
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 8), inv8, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 9), inv9, a1, 0, 1, 0);
        float64 inv10 = (a0 + a1) + (a2 + a3);

        lk = wy_L16[11];
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 11, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);
        a1 = bcast_in_dg16_fast(lk, 1) * inv1;
        a2 = bcast_in_dg16_fast(lk, 2) * inv2;
        a3 = bcast_in_dg16_fast(lk, 3) * inv3;
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 4), inv4, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 5), inv5, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 6), inv6, a2, 0, 1, 0);
        a3 = v_f32_mac_b(bcast_in_dg16_fast(lk, 7), inv7, a3, 0, 1, 0);
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 8), inv8, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 9), inv9, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 10), inv10, a2, 0, 1, 0);
        float64 inv11 = (a0 + a1) + (a2 + a3);

        lk = wy_L16[12];
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 12, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);
        a1 = bcast_in_dg16_fast(lk, 1) * inv1;
        a2 = bcast_in_dg16_fast(lk, 2) * inv2;
        a3 = bcast_in_dg16_fast(lk, 3) * inv3;
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 4), inv4, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 5), inv5, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 6), inv6, a2, 0, 1, 0);
        a3 = v_f32_mac_b(bcast_in_dg16_fast(lk, 7), inv7, a3, 0, 1, 0);
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 8), inv8, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 9), inv9, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 10), inv10, a2, 0, 1, 0);
        a3 = v_f32_mac_b(bcast_in_dg16_fast(lk, 11), inv11, a3, 0, 1, 0);
        float64 inv12 = (a0 + a1) + (a2 + a3);

        lk = wy_L16[13];
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 13, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);
        a1 = bcast_in_dg16_fast(lk, 1) * inv1;
        a2 = bcast_in_dg16_fast(lk, 2) * inv2;
        a3 = bcast_in_dg16_fast(lk, 3) * inv3;
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 4), inv4, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 5), inv5, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 6), inv6, a2, 0, 1, 0);
        a3 = v_f32_mac_b(bcast_in_dg16_fast(lk, 7), inv7, a3, 0, 1, 0);
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 8), inv8, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 9), inv9, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 10), inv10, a2, 0, 1, 0);
        a3 = v_f32_mac_b(bcast_in_dg16_fast(lk, 11), inv11, a3, 0, 1, 0);
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 12), inv12, a0, 0, 1, 0);
        float64 inv13 = (a0 + a1) + (a2 + a3);

        lk = wy_L16[14];
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 14, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);
        a1 = bcast_in_dg16_fast(lk, 1) * inv1;
        a2 = bcast_in_dg16_fast(lk, 2) * inv2;
        a3 = bcast_in_dg16_fast(lk, 3) * inv3;
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 4), inv4, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 5), inv5, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 6), inv6, a2, 0, 1, 0);
        a3 = v_f32_mac_b(bcast_in_dg16_fast(lk, 7), inv7, a3, 0, 1, 0);
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 8), inv8, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 9), inv9, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 10), inv10, a2, 0, 1, 0);
        a3 = v_f32_mac_b(bcast_in_dg16_fast(lk, 11), inv11, a3, 0, 1, 0);
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 12), inv12, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 13), inv13, a1, 0, 1, 0);
        float64 inv14 = (a0 + a1) + (a2 + a3);

        lk = wy_L16[15];
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 0), inv0, v_f32_sel_eq_i32_b(v_lane16, 15, v_one, v_zero, 0, v_zero, 1, 0), 0, 1, 0);
        a1 = bcast_in_dg16_fast(lk, 1) * inv1;
        a2 = bcast_in_dg16_fast(lk, 2) * inv2;
        a3 = bcast_in_dg16_fast(lk, 3) * inv3;
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 4), inv4, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 5), inv5, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 6), inv6, a2, 0, 1, 0);
        a3 = v_f32_mac_b(bcast_in_dg16_fast(lk, 7), inv7, a3, 0, 1, 0);
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 8), inv8, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 9), inv9, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 10), inv10, a2, 0, 1, 0);
        a3 = v_f32_mac_b(bcast_in_dg16_fast(lk, 11), inv11, a3, 0, 1, 0);
        a0 = v_f32_mac_b(bcast_in_dg16_fast(lk, 12), inv12, a0, 0, 1, 0);
        a1 = v_f32_mac_b(bcast_in_dg16_fast(lk, 13), inv13, a1, 0, 1, 0);
        a2 = v_f32_mac_b(bcast_in_dg16_fast(lk, 14), inv14, a2, 0, 1, 0);
        float64 inv15 = (a0 + a1) + (a2 + a3);

        // 3. Compact looped X16 [128, 32, B] emission (keeps .text < 24 KiB -> 100% fits in 32 KiB I-cache!)
        wy_inv[0]  = inv0;  wy_inv[1]  = inv1;  wy_inv[2]  = inv2;  wy_inv[3]  = inv3;
        wy_inv[4]  = inv4;  wy_inv[5]  = inv5;  wy_inv[6]  = inv6;  wy_inv[7]  = inv7;
        wy_inv[8]  = inv8;  wy_inv[9]  = inv9;  wy_inv[10] = inv10; wy_inv[11] = inv11;
        wy_inv[12] = inv12; wy_inv[13] = inv13; wy_inv[14] = inv14; wy_inv[15] = inv15;

        const int64 v_dg = v_lane >> 4;
        #pragma loop_unroll(1)
        for (int rp = 0; rp < 8; ++rp) {
            float64 va = wy_inv[rp << 1];
            float64 vb = wy_inv[(rp << 1) + 1];
            // Single SW_LINEAR convert packs BOTH rows (va, vb), then 1-cycle BF16 masking per DG (4x fewer SW_LINEAR!)
            bfloat128 pab = v_convert_f32_to_bf16_all_b((float128){va, vb}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
            const short128 v_dg64 = v_lane64_bf >> 4;
            bfloat128 b0 = v_bf16_sel_eq_i16_b(v_dg64, (short)0, pab, z_bf, 0, z_bf, 1, 0);
            bfloat128 b1 = v_bf16_sel_eq_i16_b(v_dg64, (short)1, pab, z_bf, 0, z_bf, 1, 0);
            bfloat128 b2 = v_bf16_sel_eq_i16_b(v_dg64, (short)2, pab, z_bf, 0, z_bf, 1, 0);
            bfloat128 b3 = v_bf16_sel_eq_i16_b(v_dg64, (short)3, pab, z_bf, 0, z_bf, 1, 0);
            v_bf16_st_tnsr((int5){0,      rp, bid, 0, 0}, X16_out, b0);
            v_bf16_st_tnsr((int5){0,  8 + rp, bid, 0, 0}, X16_out, b1);
            v_bf16_st_tnsr((int5){0, 16 + rp, bid, 0, 0}, X16_out, b2);
            v_bf16_st_tnsr((int5){0, 24 + rp, bid, 0, 0}, X16_out, b3);
        }
        (void)v_dg;
    }
}
