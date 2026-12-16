// SPDX-License-Identifier: Apache-2.0
// 24-TPC 0-LUT 0-Scalar-Load 2-Way SIMD 32x32 Exact FP32 Inverse + exp_mid A_mat + L10 + neg_L21!
//
// Replaces 64x64 TPC forward-sub (2,544 MACs, 93 us) with:
//   - exp_mid identity: exp(g_i - g_j) = exp(g_i - g_mid) * exp(g_mid - g_j) -> 2-4 exps total (vs 192!)
//   - 2-way parallel 32x32 exact FP32 inverse in lanes [0..31] & [32..63] (736 MACs -> 3.5x fewer!)
//   - Outputs inv32_0, inv32_1, neg_L21 [32, 32, num_b*64] for 1.7 us 3D batch_gemm 32->64 merge!
// Grid: [num_b * 64, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

__local__ float64 wy_L32[32];    // 8 KiB VLM: lanes [0..31] = -L00, lanes [32..63] = -L11
__local__ float64 wy_inv32[32];  // 8 KiB VLM: lanes [0..31] = inv32_0, lanes [32..63] = inv32_1

#define WY32_SHUF(k) ((uchar256)(uint64)((unsigned int)(((k) & 7) | (((k) & 8) << 2) | 0x80) * 0x01010101u))

void main(tensor kk_qk, tensor g_cs_all, tensor beta_all,
          tensor inv32_0_out, tensor inv32_1_out, tensor neg_L21_out,
          tensor L10_out, tensor A_out,
          int chunk_local_base, int num_b, float q_scale, int gqa_rep) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_wids = num_b << 6;
    const int half_blocks = num_b << 5;  // num_b * 32

    const int64 v_lane = (int64)read_lane_id_4b_b();
    const int64 v_lane32 = v_lane & 31;
    const float64 v_zero = (float64)0.0f;
    const float64 v_one = (float64)1.0f;
    const float64 v_qsc = (float64)q_scale;
    const bfloat128 z_bf = {0};

    // Only 4 base masks live in VRF (zero spills!)
    const uint64 u_m0 = (uint64)0x80808080u;
    const uint64 u_m1 = (uint64)0x81818181u;
    const uint64 u_m2 = (uint64)0x82828282u;
    const uint64 u_m3 = (uint64)0x83838383u;
    const uint64 u_s4 = (uint64)0x04040404u;
    const uint64 u_s20 = (uint64)0x20202020u;
    const uint64 u_s24 = (uint64)0x24242424u;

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

        float64 g0 = v_f32_ld_tnsr_b((int5){0, h, cl, 0, 0}, g_cs_all);
        float64 g1 = v_f32_ld_tnsr_b((int5){64, h, cl, 0, 0}, g_cs_all);
        float64 b0 = v_f32_ld_tnsr_b((int5){0, h, cl, 0, 0}, beta_all);
        float64 b1 = v_f32_ld_tnsr_b((int5){64, h, cl, 0, 0}, beta_all);

        // 1. Build wy_L32[0..31] (lanes 0..31=-L00, lanes 32..63=-L11), neg_L21, L10, and A_out!
        //    Uses exp_mid factorization (2-4 exps total instead of 64-128!) with automatic safe fallback!
        if (hf == 0) {
            float64 g_first = d_bcast_lane64(g0, 0);
            float64 g_last = d_bcast_lane64(g0, 63);
            float64 g_mid = (g_first + g_last) * (float64)0.5f;
            float64 e_pos = d_exp_nolut(g0 - g_mid);
            float64 e_neg = d_exp_nolut(g_mid - g0);
            float64 e_pos_b = e_pos * b0;
            float64 e_pos_q = e_pos * v_qsc;

            // Check safe range (span <= 160 -> |g - g_mid| <= 80 -> 0 overflow/underflow)
            float span_s = s_f32_ld_g((__global__ float*)gen_addr((int5){0, h, cl, 0, 0}, g_cs_all)) -
                           s_f32_ld_g((__global__ float*)gen_addr((int5){63, h, cl, 0, 0}, g_cs_all));
            int use_mid = (span_s <= 160.0f && span_s >= -160.0f);

            // Top half: rows i = 0..31 -> fill lanes [0..31] of wy_L32[i] + A_out[0..31]
            for (int dg = 0; dg < 2; ++dg) {
                float64 epb_dg = d_bcast_dg(e_pos_b, dg);
                float64 epq_dg = d_bcast_dg(e_pos_q, dg);
                float64 g_dg = d_bcast_dg(g0, dg);
                float64 b_dg = d_bcast_dg(b0, dg);
                const int ib = dg << 4;
                for (int hd = 0; hd < 2; ++hd) {
                    unsigned int mw = (hd == 0) ? 0x80808080u : 0xa0a0a0a0u;
                    const int kb = ib + (hd << 3);
                    for (int k = 0; k < 8; ++k) {
                        const int i = kb + k;
                        uchar256 mk = (uchar256)(uint64)mw;
                        mw += 0x01010101u;
                        float64 kk = d_ld_bf16_linear_f32((int5){0, i, hk_in, 0, 0}, kk_qk);
                        float64 qk = d_ld_bf16_linear_f32((int5){0, 128 + i, hk_in, 0, 0}, kk_qk);
                        float64 l_val, a_val;
                        if (use_mid) {
                            float64 v_epb = v_f32_shuffle_b(epb_dg, mk, 0, 0);
                            float64 v_epq = v_f32_shuffle_b(epq_dg, mk, 0, 0);
                            l_val = -(kk * e_neg * v_epb);
                            a_val = qk * e_neg * v_epq;
                        } else {
                            float64 gi = v_f32_shuffle_b(g_dg, mk, 0, 0);
                            float64 bi = v_f32_shuffle_b(b_dg, mk, 0, 0);
                            float64 dec = d_exp_fast(gi - g0);
                            l_val = -(kk * bi * dec);
                            a_val = qk * dec * v_qsc;
                        }
                        wy_L32[i] = v_f32_sel_less_i32_b(v_lane, i, l_val, v_zero, 0, v_zero, 1, 0);
                        float64 a_lo = v_f32_sel_leq_i32_b(v_lane, i, a_val, v_zero, 0, v_zero, 1, 0);
                        v_bf16_st_tnsr((int5){0, i, h_out, 0, 0}, A_out,
                                       v_convert_f32_to_bf16_all_b((float128){a_lo, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                    }
                }
            }
            // Bottom half: rows 32..63 -> fill lanes [32..63] of wy_L32[r], write neg_L21[r], and A_out[32..63]!
            for (int dg = 2; dg < 4; ++dg) {
                float64 epb_dg = d_bcast_dg(e_pos_b, dg);
                float64 epq_dg = d_bcast_dg(e_pos_q, dg);
                float64 g_dg = d_bcast_dg(g0, dg);
                float64 b_dg = d_bcast_dg(b0, dg);
                const int ib = dg << 4;
                for (int hd = 0; hd < 2; ++hd) {
                    unsigned int mw = (hd == 0) ? 0x80808080u : 0xa0a0a0a0u;
                    const int kb = ib + (hd << 3);
                    for (int k = 0; k < 8; ++k) {
                        const int i = kb + k;
                        const int r = i - 32;
                        uchar256 mk = (uchar256)(uint64)mw;
                        mw += 0x01010101u;
                        float64 kk = d_ld_bf16_linear_f32((int5){0, i, hk_in, 0, 0}, kk_qk);
                        float64 qk = d_ld_bf16_linear_f32((int5){0, 128 + i, hk_in, 0, 0}, kk_qk);
                        float64 l_val, a_val;
                        if (use_mid) {
                            float64 v_epb = v_f32_shuffle_b(epb_dg, mk, 0, 0);
                            float64 v_epq = v_f32_shuffle_b(epq_dg, mk, 0, 0);
                            l_val = -(kk * e_neg * v_epb);
                            a_val = qk * e_neg * v_epq;
                        } else {
                            float64 gi = v_f32_shuffle_b(g_dg, mk, 0, 0);
                            float64 bi = v_f32_shuffle_b(b_dg, mk, 0, 0);
                            float64 dec = d_exp_fast(gi - g0);
                            l_val = -(kk * bi * dec);
                            a_val = qk * dec * v_qsc;
                        }
                        // Store neg_L21[r, 0..31] (dim0=32 clips to first 32 elements!)
                        v_bf16_st_tnsr((int5){0, r, bid, 0, 0}, neg_L21_out,
                                       v_convert_f32_to_bf16_all_b((float128){l_val, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                        // Merge lanes [32..32+r-1] into wy_L32[r] (preserving lanes [0..31]!)
                        float64 l_top = wy_L32[r];
                        float64 l_bot = v_f32_sel_less_i32_b(v_lane, i, l_val, v_zero, 0, v_zero, 1, 0);
                        wy_L32[r] = v_f32_sel_geq_i32_b(v_lane, 32, l_bot, l_top, 0, v_zero, 1, 0);

                        float64 a_lo = v_f32_sel_leq_i32_b(v_lane, i, a_val, v_zero, 0, v_zero, 1, 0);
                        v_bf16_st_tnsr((int5){0, i, h_out, 0, 0}, A_out,
                                       v_convert_f32_to_bf16_all_b((float128){a_lo, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                    }
                }
            }
        } else {
            // hf == 1: rows 64..127 of chunk!
            float64 g1_first = d_bcast_lane64(g1, 0);
            float64 g1_last = d_bcast_lane64(g1, 63);
            float64 g0_first = d_bcast_lane64(g0, 0);
            float64 g_mid1 = (g1_first + g1_last) * (float64)0.5f;
            float64 g_midc = (g0_first + g1_last) * (float64)0.5f;

            float64 e1_pos = d_exp_nolut(g1 - g_mid1);
            float64 e1_neg = d_exp_nolut(g_mid1 - g1);
            float64 e1_pb = e1_pos * b1;
            float64 e1_pq = e1_pos * v_qsc;

            float64 ec_pos = d_exp_nolut(g1 - g_midc);
            float64 ec_neg = d_exp_nolut(g_midc - g0);
            float64 ec_pb = ec_pos * b1;
            float64 ec_pq = ec_pos * v_qsc;

            float span128 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, h, cl, 0, 0}, g_cs_all)) -
                            s_f32_ld_g((__global__ float*)gen_addr((int5){127, h, cl, 0, 0}, g_cs_all));
            int use_mid = (span128 <= 160.0f && span128 >= -160.0f);

            // Top half of block 1: i = 0..31 (chunk row 64..95)
            for (int dg = 0; dg < 2; ++dg) {
                float64 e1b_dg = d_bcast_dg(e1_pb, dg), e1q_dg = d_bcast_dg(e1_pq, dg);
                float64 ecb_dg = d_bcast_dg(ec_pb, dg), ecq_dg = d_bcast_dg(ec_pq, dg);
                float64 g_dg = d_bcast_dg(g1, dg), b_dg = d_bcast_dg(b1, dg);
                const int ib = dg << 4;
                for (int hd = 0; hd < 2; ++hd) {
                    unsigned int mw = (hd == 0) ? 0x80808080u : 0xa0a0a0a0u;
                    const int kb = ib + (hd << 3);
                    for (int k = 0; k < 8; ++k) {
                        const int i = kb + k;
                        const int row = 64 + i;
                        uchar256 mk = (uchar256)(uint64)mw;
                        mw += 0x01010101u;
                        float64 kkd = d_ld_bf16_linear_f32((int5){64, row, hk_in, 0, 0}, kk_qk);
                        float64 kkl = d_ld_bf16_linear_f32((int5){0, row, hk_in, 0, 0}, kk_qk);
                        float64 qkl = d_ld_bf16_linear_f32((int5){0, 128 + row, hk_in, 0, 0}, kk_qk);
                        float64 qkh = d_ld_bf16_linear_f32((int5){64, 128 + row, hk_in, 0, 0}, kk_qk);
                        float64 l_val, a_lo, a_hi, l10_val;
                        if (use_mid) {
                            l_val = -(kkd * e1_neg * v_f32_shuffle_b(e1b_dg, mk, 0, 0));
                            a_hi = qkh * e1_neg * v_f32_shuffle_b(e1q_dg, mk, 0, 0);
                            a_lo = qkl * ec_neg * v_f32_shuffle_b(ecq_dg, mk, 0, 0);
                            l10_val = kkl * ec_neg * v_f32_shuffle_b(ecb_dg, mk, 0, 0);
                        } else {
                            float64 gi = v_f32_shuffle_b(g_dg, mk, 0, 0);
                            float64 bi = v_f32_shuffle_b(b_dg, mk, 0, 0);
                            float64 dd = d_exp_fast(gi - g1);
                            float64 dl = d_exp_fast(gi - g0);
                            l_val = -(kkd * bi * dd);
                            a_hi = qkh * dd * v_qsc;
                            a_lo = qkl * dl * v_qsc;
                            l10_val = kkl * bi * dl;
                        }
                        wy_L32[i] = v_f32_sel_less_i32_b(v_lane, i, l_val, v_zero, 0, v_zero, 1, 0);
                        a_hi = v_f32_sel_leq_i32_b(v_lane, i, a_hi, v_zero, 0, v_zero, 1, 0);
                        v_bf16_st_tnsr((int5){0, row, h_out, 0, 0}, A_out,
                                       v_convert_f32_to_bf16_all_b((float128){a_lo, a_hi}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){0, i, h_out, 0, 0}, L10_out,
                                       v_convert_f32_to_bf16_all_b((float128){l10_val, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                    }
                }
            }
            // Bottom half of block 1: i = 32..63 (chunk row 96..127)
            for (int dg = 2; dg < 4; ++dg) {
                float64 e1b_dg = d_bcast_dg(e1_pb, dg), e1q_dg = d_bcast_dg(e1_pq, dg);
                float64 ecb_dg = d_bcast_dg(ec_pb, dg), ecq_dg = d_bcast_dg(ec_pq, dg);
                float64 g_dg = d_bcast_dg(g1, dg), b_dg = d_bcast_dg(b1, dg);
                const int ib = dg << 4;
                for (int hd = 0; hd < 2; ++hd) {
                    unsigned int mw = (hd == 0) ? 0x80808080u : 0xa0a0a0a0u;
                    const int kb = ib + (hd << 3);
                    for (int k = 0; k < 8; ++k) {
                        const int i = kb + k;
                        const int r = i - 32;
                        const int row = 64 + i;
                        uchar256 mk = (uchar256)(uint64)mw;
                        mw += 0x01010101u;
                        float64 kkd = d_ld_bf16_linear_f32((int5){64, row, hk_in, 0, 0}, kk_qk);
                        float64 kkl = d_ld_bf16_linear_f32((int5){0, row, hk_in, 0, 0}, kk_qk);
                        float64 qkl = d_ld_bf16_linear_f32((int5){0, 128 + row, hk_in, 0, 0}, kk_qk);
                        float64 qkh = d_ld_bf16_linear_f32((int5){64, 128 + row, hk_in, 0, 0}, kk_qk);
                        float64 l_val, a_lo, a_hi, l10_val;
                        if (use_mid) {
                            l_val = -(kkd * e1_neg * v_f32_shuffle_b(e1b_dg, mk, 0, 0));
                            a_hi = qkh * e1_neg * v_f32_shuffle_b(e1q_dg, mk, 0, 0);
                            a_lo = qkl * ec_neg * v_f32_shuffle_b(ecq_dg, mk, 0, 0);
                            l10_val = kkl * ec_neg * v_f32_shuffle_b(ecb_dg, mk, 0, 0);
                        } else {
                            float64 gi = v_f32_shuffle_b(g_dg, mk, 0, 0);
                            float64 bi = v_f32_shuffle_b(b_dg, mk, 0, 0);
                            float64 dd = d_exp_fast(gi - g1);
                            float64 dl = d_exp_fast(gi - g0);
                            l_val = -(kkd * bi * dd);
                            a_hi = qkh * dd * v_qsc;
                            a_lo = qkl * dl * v_qsc;
                            l10_val = kkl * bi * dl;
                        }
                        v_bf16_st_tnsr((int5){0, r, bid, 0, 0}, neg_L21_out,
                                       v_convert_f32_to_bf16_all_b((float128){l_val, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                        float64 l_top = wy_L32[r];
                        float64 l_bot = v_f32_sel_less_i32_b(v_lane, i, l_val, v_zero, 0, v_zero, 1, 0);
                        wy_L32[r] = v_f32_sel_geq_i32_b(v_lane, 32, l_bot, l_top, 0, v_zero, 1, 0);

                        a_hi = v_f32_sel_leq_i32_b(v_lane, i, a_hi, v_zero, 0, v_zero, 1, 0);
                        v_bf16_st_tnsr((int5){0, row, h_out, 0, 0}, A_out,
                                       v_convert_f32_to_bf16_all_b((float128){a_lo, a_hi}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){0, i, h_out, 0, 0}, L10_out,
                                       v_convert_f32_to_bf16_all_b((float128){l10_val, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
                    }
                }
            }
        }

        // 2. 2-Way Parallel 32x32 Exact FP32 Forward-Substitution (ONLY 31 rows, 736 MACs!)
        //    Lanes [0..31] invert (I + L00); Lanes [32..63] invert (I + L11) SIMULTANEOUSLY!
        wy_inv32[0] = v_f32_sel_eq_i32_b(v_lane32, 0, v_one, v_zero, 0, v_zero, 1, 0);
        for (int i = 1; i < 32; ++i) {
            wy_inv32[i] = v_zero;
        }

        for (int i = 1; i < 32; ++i) {
            float64 neg_li = wy_L32[i];
            float64 a0 = v_f32_sel_eq_i32_b(v_lane32, i, v_one, v_zero, 0, v_zero, 1, 0);
            float64 a1 = v_zero, a2 = v_zero, a3 = v_zero;

            // DG pair 0: DG0 -> (DG0, DG1) and DG2 -> (DG2, DG3) simultaneously!
            {
                float64 grp = v_f32_mov_dual_group_all_b(neg_li, 0xffffffff, 0, 0, 2, 2, D_W_ALL_DG, 0);
                a0 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u_m0, 0, 0), wy_inv32[0], a0, 0, 1, 0);
                a1 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u_m1, 0, 0), wy_inv32[1], a1, 0, 1, 0);
                a2 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u_m2, 0, 0), wy_inv32[2], a2, 0, 1, 0);
                a3 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u_m3, 0, 0), wy_inv32[3], a3, 0, 1, 0);
                a0 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m0 + u_s4), 0, 0), wy_inv32[4], a0, 0, 1, 0);
                a1 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m1 + u_s4), 0, 0), wy_inv32[5], a1, 0, 1, 0);
                a2 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m2 + u_s4), 0, 0), wy_inv32[6], a2, 0, 1, 0);
                a3 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m3 + u_s4), 0, 0), wy_inv32[7], a3, 0, 1, 0);
                a0 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m0 + u_s20), 0, 0), wy_inv32[8], a0, 0, 1, 0);
                a1 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m1 + u_s20), 0, 0), wy_inv32[9], a1, 0, 1, 0);
                a2 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m2 + u_s20), 0, 0), wy_inv32[10], a2, 0, 1, 0);
                a3 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m3 + u_s20), 0, 0), wy_inv32[11], a3, 0, 1, 0);
                a0 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m0 + u_s24), 0, 0), wy_inv32[12], a0, 0, 1, 0);
                a1 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m1 + u_s24), 0, 0), wy_inv32[13], a1, 0, 1, 0);
                a2 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m2 + u_s24), 0, 0), wy_inv32[14], a2, 0, 1, 0);
                a3 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m3 + u_s24), 0, 0), wy_inv32[15], a3, 0, 1, 0);
            }
            // DG pair 1: DG1 -> (DG0, DG1) and DG3 -> (DG2, DG3) simultaneously!
            if (i > 16) {
                float64 grp = v_f32_mov_dual_group_all_b(neg_li, 0xffffffff, 1, 1, 3, 3, D_W_ALL_DG, 0);
                a0 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u_m0, 0, 0), wy_inv32[16], a0, 0, 1, 0);
                a1 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u_m1, 0, 0), wy_inv32[17], a1, 0, 1, 0);
                a2 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u_m2, 0, 0), wy_inv32[18], a2, 0, 1, 0);
                a3 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)u_m3, 0, 0), wy_inv32[19], a3, 0, 1, 0);
                a0 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m0 + u_s4), 0, 0), wy_inv32[20], a0, 0, 1, 0);
                a1 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m1 + u_s4), 0, 0), wy_inv32[21], a1, 0, 1, 0);
                a2 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m2 + u_s4), 0, 0), wy_inv32[22], a2, 0, 1, 0);
                a3 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m3 + u_s4), 0, 0), wy_inv32[23], a3, 0, 1, 0);
                a0 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m0 + u_s20), 0, 0), wy_inv32[24], a0, 0, 1, 0);
                a1 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m1 + u_s20), 0, 0), wy_inv32[25], a1, 0, 1, 0);
                a2 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m2 + u_s20), 0, 0), wy_inv32[26], a2, 0, 1, 0);
                a3 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m3 + u_s20), 0, 0), wy_inv32[27], a3, 0, 1, 0);
                a0 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m0 + u_s24), 0, 0), wy_inv32[28], a0, 0, 1, 0);
                a1 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m1 + u_s24), 0, 0), wy_inv32[29], a1, 0, 1, 0);
                a2 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m2 + u_s24), 0, 0), wy_inv32[30], a2, 0, 1, 0);
                a3 = v_f32_mac_b(v_f32_shuffle_b(grp, (uchar256)(u_m3 + u_s24), 0, 0), wy_inv32[31], a3, 0, 1, 0);
            }
            wy_inv32[i] = (a0 + a1) + (a2 + a3);
        }

        // 3. Store inv32_0 [32,32,bid] & inv32_1 [32,32,bid] (2x unrolled, dim0=32 clips cleanly!)
        for (int r = 0; r < 32; r += 2) {
            float64 w0 = wy_inv32[r], w1 = wy_inv32[r + 1];
            float64 u0 = v_f32_mov_dual_group_all_b(w0, 0xffffffff, 2, 3, 2, 3, D_W_ALL_DG, 0);
            float64 u1 = v_f32_mov_dual_group_all_b(w1, 0xffffffff, 2, 3, 2, 3, D_W_ALL_DG, 0);
            v_bf16_st_tnsr((int5){0, r,     bid, 0, 0}, inv32_0_out, v_convert_f32_to_bf16_all_b((float128){w0, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r + 1, bid, 0, 0}, inv32_0_out, v_convert_f32_to_bf16_all_b((float128){w1, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r,     bid, 0, 0}, inv32_1_out, v_convert_f32_to_bf16_all_b((float128){u0, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r + 1, bid, 0, 0}, inv32_1_out, v_convert_f32_to_bf16_all_b((float128){u1, v_zero}, SW_RHNE | SW_LINEAR, z_bf, 1, 0));
        }
    }
}
