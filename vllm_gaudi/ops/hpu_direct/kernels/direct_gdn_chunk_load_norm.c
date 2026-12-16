// SPDX-License-Identifier: Apache-2.0
// 24-TPC Zero-Scalar-Load, 2-Pass VLM-Staged, Zero-Spill Batched GDN C=128 Chunk Loader!
// Pass 1: 4-way interleaved L2-norm of Q & K -> SRAM qk_in/k_only + 8 KiB VLM (0 VRF spills!).
// Pass 2: Read Q_norm/K_norm from 1-cycle VLM -> HBM q_exp, k_dec, rhs_uw0/1 (0 inner branches, 0 spills!).
// Grid: [num_b * Hk * 8, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

__local__ bfloat128 cln_qn_vlm[16];  // 4 KiB VLM
__local__ bfloat128 cln_kn_vlm[16];  // 4 KiB VLM

#define CLN_PASS2_LOOP(DG_, RHS_T_, TOFF_) do { \
    _Pragma("loop_unroll(1)") \
    for (int dt = 0; dt < 16; dt += 2) { \
        const int ta = t0 + dt, tb2 = ta + 1; \
        const int gta = t_off + ta, gtb = gta + 1; \
        const int tra = ta - (TOFF_), trb = tb2 - (TOFF_); \
        bfloat128 qna = cln_qn_vlm[dt]; \
        bfloat128 qnb = cln_qn_vlm[dt + 1]; \
        float64 egva = v_f32_ld_tnsr_b((int5){0, ta,  cl, 0, 0}, exp_g_T); \
        float64 egvb = v_f32_ld_tnsr_b((int5){0, tb2, cl, 0, 0}, exp_g_T); \
        float64 egda = v_f32_mov_dual_group_all_b(egva, 0xffffffff, (DG_), (DG_), (DG_), (DG_), D_W_ALL_DG, 0); \
        float64 egdb = v_f32_mov_dual_group_all_b(egvb, 0xffffffff, (DG_), (DG_), (DG_), (DG_), D_W_ALL_DG, 0); \
        float64 ge0a = v_f32_shuffle_b(egda, m0, 0, 0), ge1a = v_f32_shuffle_b(egda, m1, 0, 0); \
        float64 ge0b = v_f32_shuffle_b(egdb, m0, 0, 0), ge1b = v_f32_shuffle_b(egdb, m1, 0, 0); \
        bfloat128 qg0a = v_convert_f32_to_bf16_all_b((float128){ge0a * v_qsc, ge0a * v_qsc}, SW_RHNE, z_bf, 1, 0); \
        bfloat128 qg1a = v_convert_f32_to_bf16_all_b((float128){ge1a * v_qsc, ge1a * v_qsc}, SW_RHNE, z_bf, 1, 0); \
        bfloat128 qg0b = v_convert_f32_to_bf16_all_b((float128){ge0b * v_qsc, ge0b * v_qsc}, SW_RHNE, z_bf, 1, 0); \
        bfloat128 qg1b = v_convert_f32_to_bf16_all_b((float128){ge1b * v_qsc, ge1b * v_qsc}, SW_RHNE, z_bf, 1, 0); \
        v_bf16_st_tnsr((int5){0, ta,  h0_out, 0, 0}, q_exp, v_bf16_mul_b(qna, qg0a, 0, z_bf, 1, 0)); \
        v_bf16_st_tnsr((int5){0, ta,  h1_out, 0, 0}, q_exp, v_bf16_mul_b(qna, qg1a, 0, z_bf, 1, 0)); \
        v_bf16_st_tnsr((int5){0, tb2, h0_out, 0, 0}, q_exp, v_bf16_mul_b(qnb, qg0b, 0, z_bf, 1, 0)); \
        v_bf16_st_tnsr((int5){0, tb2, h1_out, 0, 0}, q_exp, v_bf16_mul_b(qnb, qg1b, 0, z_bf, 1, 0)); \
        bfloat128 kna = cln_kn_vlm[dt]; \
        bfloat128 knb = cln_kn_vlm[dt + 1]; \
        float64 edva = v_f32_ld_tnsr_b((int5){0, ta,  cl, 0, 0}, exp_dec_T); \
        float64 edvb = v_f32_ld_tnsr_b((int5){0, tb2, cl, 0, 0}, exp_dec_T); \
        float64 edda = v_f32_mov_dual_group_all_b(edva, 0xffffffff, (DG_), (DG_), (DG_), (DG_), D_W_ALL_DG, 0); \
        float64 eddb = v_f32_mov_dual_group_all_b(edvb, 0xffffffff, (DG_), (DG_), (DG_), (DG_), D_W_ALL_DG, 0); \
        float64 de0a = v_f32_shuffle_b(edda, m0, 0, 0), de1a = v_f32_shuffle_b(edda, m1, 0, 0); \
        float64 de0b = v_f32_shuffle_b(eddb, m0, 0, 0), de1b = v_f32_shuffle_b(eddb, m1, 0, 0); \
        bfloat128 d0a = v_convert_f32_to_bf16_all_b((float128){de0a, de0a}, SW_RHNE, z_bf, 1, 0); \
        bfloat128 d1a = v_convert_f32_to_bf16_all_b((float128){de1a, de1a}, SW_RHNE, z_bf, 1, 0); \
        bfloat128 d0b = v_convert_f32_to_bf16_all_b((float128){de0b, de0b}, SW_RHNE, z_bf, 1, 0); \
        bfloat128 d1b = v_convert_f32_to_bf16_all_b((float128){de1b, de1b}, SW_RHNE, z_bf, 1, 0); \
        v_bf16_st_tnsr((int5){0, ta,  h0_out, 0, 0}, k_dec, v_bf16_mul_b(kna, d0a, 0, z_bf, 1, 0)); \
        v_bf16_st_tnsr((int5){0, ta,  h1_out, 0, 0}, k_dec, v_bf16_mul_b(kna, d1a, 0, z_bf, 1, 0)); \
        v_bf16_st_tnsr((int5){0, tb2, h0_out, 0, 0}, k_dec, v_bf16_mul_b(knb, d0b, 0, z_bf, 1, 0)); \
        v_bf16_st_tnsr((int5){0, tb2, h1_out, 0, 0}, k_dec, v_bf16_mul_b(knb, d1b, 0, z_bf, 1, 0)); \
        float64 btva = v_f32_ld_tnsr_b((int5){0, ta,  cl, 0, 0}, beta_T); \
        float64 btvb = v_f32_ld_tnsr_b((int5){0, tb2, cl, 0, 0}, beta_T); \
        bfloat128 vb0a = v_bf16_ld_tnsr_b((int5){0, h0, gta, 0, 0}, v_hbm); \
        bfloat128 vb1a = v_bf16_ld_tnsr_b((int5){0, h1, gta, 0, 0}, v_hbm); \
        bfloat128 vb0b = v_bf16_ld_tnsr_b((int5){0, h0, gtb, 0, 0}, v_hbm); \
        bfloat128 vb1b = v_bf16_ld_tnsr_b((int5){0, h1, gtb, 0, 0}, v_hbm); \
        float64 btda = v_f32_mov_dual_group_all_b(btva, 0xffffffff, (DG_), (DG_), (DG_), (DG_), D_W_ALL_DG, 0); \
        float64 btdb = v_f32_mov_dual_group_all_b(btvb, 0xffffffff, (DG_), (DG_), (DG_), (DG_), D_W_ALL_DG, 0); \
        float64 bt0a = v_f32_shuffle_b(btda, m0, 0, 0), bt1a = v_f32_shuffle_b(btda, m1, 0, 0); \
        float64 bt0b = v_f32_shuffle_b(btdb, m0, 0, 0), bt1b = v_f32_shuffle_b(btdb, m1, 0, 0); \
        bfloat128 b0a = v_convert_f32_to_bf16_all_b((float128){bt0a, bt0a}, SW_RHNE, z_bf, 1, 0); \
        bfloat128 b1a = v_convert_f32_to_bf16_all_b((float128){bt1a, bt1a}, SW_RHNE, z_bf, 1, 0); \
        bfloat128 b0b = v_convert_f32_to_bf16_all_b((float128){bt0b, bt0b}, SW_RHNE, z_bf, 1, 0); \
        bfloat128 b1b = v_convert_f32_to_bf16_all_b((float128){bt1b, bt1b}, SW_RHNE, z_bf, 1, 0); \
        v_bf16_st_tnsr((int5){0, tra, h0_out, 0, 0}, (RHS_T_), v_bf16_mul_b(vb0a, b0a, 0, z_bf, 1, 0)); \
        v_bf16_st_tnsr((int5){0, tra, h1_out, 0, 0}, (RHS_T_), v_bf16_mul_b(vb1a, b1a, 0, z_bf, 1, 0)); \
        v_bf16_st_tnsr((int5){0, trb, h0_out, 0, 0}, (RHS_T_), v_bf16_mul_b(vb0b, b0b, 0, z_bf, 1, 0)); \
        v_bf16_st_tnsr((int5){0, trb, h1_out, 0, 0}, (RHS_T_), v_bf16_mul_b(vb1b, b1b, 0, z_bf, 1, 0)); \
        bfloat128 w0a = v_convert_f32_to_bf16_all_b((float128){bt0a * ge0a, bt0a * ge0a}, SW_RHNE, z_bf, 1, 0); \
        bfloat128 w1a = v_convert_f32_to_bf16_all_b((float128){bt1a * ge1a, bt1a * ge1a}, SW_RHNE, z_bf, 1, 0); \
        bfloat128 w0b = v_convert_f32_to_bf16_all_b((float128){bt0b * ge0b, bt0b * ge0b}, SW_RHNE, z_bf, 1, 0); \
        bfloat128 w1b = v_convert_f32_to_bf16_all_b((float128){bt1b * ge1b, bt1b * ge1b}, SW_RHNE, z_bf, 1, 0); \
        v_bf16_st_tnsr((int5){128, tra, h0_out, 0, 0}, (RHS_T_), v_bf16_mul_b(kna, w0a, 0, z_bf, 1, 0)); \
        v_bf16_st_tnsr((int5){128, tra, h1_out, 0, 0}, (RHS_T_), v_bf16_mul_b(kna, w1a, 0, z_bf, 1, 0)); \
        v_bf16_st_tnsr((int5){128, trb, h0_out, 0, 0}, (RHS_T_), v_bf16_mul_b(knb, w0b, 0, z_bf, 1, 0)); \
        v_bf16_st_tnsr((int5){128, trb, h1_out, 0, 0}, (RHS_T_), v_bf16_mul_b(knb, w1b, 0, z_bf, 1, 0)); \
    } \
} while (0)

void main(tensor q_hbm, tensor k_hbm, tensor v_hbm,
          tensor exp_g_T, tensor exp_dec_T, tensor beta_T,
          tensor qk_in, tensor k_only, tensor rhs_uw0, tensor rhs_uw1, tensor q_exp, tensor k_dec,
          int T_valid, int t_off_base, int chunk_local_base, int num_b, float q_scale, int gqa_rep) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_wids = num_b << 7;
    const bfloat128 z_bf = {0};
    const float64 v_qsc = (float64)q_scale;
    const uint64 lid = as_uint64(read_lane_id_4b_b());
    const uint64 l8 = lid & 7u;
    const uint64 grp = (lid & 8u) << 2;
    const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
    const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);

    #pragma loop_unroll(1)
    for (int wid = begin[0]; wid < end[0]; ++wid) {
        if (wid >= total_wids) break;
        const int cb = wid >> 7;
        const int lwid = wid & 127;
        const int hk = lwid >> 3;
        const int tb = lwid & 7;
        const int t0 = tb << 4;
        const int t_off = t_off_base + (cb << 7);
        const int cl = chunk_local_base + cb;
        const int h0 = hk * gqa_rep;
        const int h1 = h0 + 1;
        const int hk_out = (cb << 4) + hk;
        const int h0_out = (cb << 5) + h0;
        const int h1_out = h0_out + 1;

        const unsigned int b0 = (unsigned int)((h0 & 7) | ((h0 & 8) << 2) | 0x80);
        const uchar256 m0 = (uchar256)(uint64)(b0 * 0x01010101u);
        const unsigned int b1 = (unsigned int)((h1 & 7) | ((h1 & 8) << 2) | 0x80);
        const uchar256 m1 = (uchar256)(uint64)(b1 * 0x01010101u);
        const int dg = h0 >> 4;

        if (gqa_rep == 2 && (t_off + t0 + 16) <= T_valid) {
            // Pass 1: 4-way interleaved L2-norm -> SRAM qk_in/k_only + VLM (1 copy, 0 spills!)
            #pragma loop_unroll(1)
            for (int dt = 0; dt < 16; dt += 2) {
                const int ta = t0 + dt, tb2 = ta + 1;
                const int gta = t_off + ta, gtb = gta + 1;
                bfloat128 qba = v_bf16_ld_tnsr_b((int5){0, hk, gta, 0, 0}, q_hbm);
                bfloat128 kba = v_bf16_ld_tnsr_b((int5){0, hk, gta, 0, 0}, k_hbm);
                bfloat128 qbb = v_bf16_ld_tnsr_b((int5){0, hk, gtb, 0, 0}, q_hbm);
                bfloat128 kbb = v_bf16_ld_tnsr_b((int5){0, hk, gtb, 0, 0}, k_hbm);
                float128 qfa = v_convert_bf16_to_f32_all_b(qba, 0, (float128){0}, 1, 0);
                float128 kfa = v_convert_bf16_to_f32_all_b(kba, 0, (float128){0}, 1, 0);
                float128 qfb = v_convert_bf16_to_f32_all_b(qbb, 0, (float128){0}, 1, 0);
                float128 kfb = v_convert_bf16_to_f32_all_b(kbb, 0, (float128){0}, 1, 0);
                float64 sqa = v_f32_mac_b(qfa.v1, qfa.v1, qfa.v2 * qfa.v2, 0, 1, 0);
                float64 ska = v_f32_mac_b(kfa.v1, kfa.v1, kfa.v2 * kfa.v2, 0, 1, 0);
                float64 sqb = v_f32_mac_b(qfb.v1, qfb.v1, qfb.v2 * qfb.v2, 0, 1, 0);
                float64 skb = v_f32_mac_b(kfb.v1, kfb.v1, kfb.v2 * kfb.v2, 0, 1, 0);
                D_SUM64_X4(sqa, ska, sqb, skb, ms8, ms4, ms2, ms1);
                sqa = sqa + (float64)1e-6f; ska = ska + (float64)1e-6f;
                sqb = sqb + (float64)1e-6f; skb = skb + (float64)1e-6f;
                float64 qinva, kinva, qinvb, kinvb;
                D_RSQRT_FAST_X4(sqa, ska, sqb, skb, qinva, kinva, qinvb, kinvb);
                bfloat128 qna_bf = v_bf16_mul_b(qba, v_convert_f32_to_bf16_all_b((float128){qinva, qinva}, SW_RHNE, z_bf, 1, 0), 0, z_bf, 1, 0);
                bfloat128 kna_bf = v_bf16_mul_b(kba, v_convert_f32_to_bf16_all_b((float128){kinva, kinva}, SW_RHNE, z_bf, 1, 0), 0, z_bf, 1, 0);
                bfloat128 qnb_bf = v_bf16_mul_b(qbb, v_convert_f32_to_bf16_all_b((float128){qinvb, qinvb}, SW_RHNE, z_bf, 1, 0), 0, z_bf, 1, 0);
                bfloat128 knb_bf = v_bf16_mul_b(kbb, v_convert_f32_to_bf16_all_b((float128){kinvb, kinvb}, SW_RHNE, z_bf, 1, 0), 0, z_bf, 1, 0);
                v_bf16_st_tnsr((int5){0, ta,       hk_out, 0, 0}, qk_in,  kna_bf);
                v_bf16_st_tnsr((int5){0, ta,       hk_out, 0, 0}, k_only, kna_bf);
                v_bf16_st_tnsr((int5){0, 128 + ta, hk_out, 0, 0}, qk_in,  qna_bf);
                v_bf16_st_tnsr((int5){0, tb2,      hk_out, 0, 0}, qk_in,  knb_bf);
                v_bf16_st_tnsr((int5){0, tb2,      hk_out, 0, 0}, k_only, knb_bf);
                v_bf16_st_tnsr((int5){0, 128 + tb2,hk_out, 0, 0}, qk_in,  qnb_bf);
                cln_qn_vlm[dt]     = qna_bf;
                cln_kn_vlm[dt]     = kna_bf;
                cln_qn_vlm[dt + 1] = qnb_bf;
                cln_kn_vlm[dt + 1] = knb_bf;
            }
            // Pass 2: Read VLM qn/kn -> scale & write HBM q_exp/k_dec/rhs_uw0|1 (0 spills, 0 inner branches!)
            if (t0 < 64) {
                if (dg == 0) { CLN_PASS2_LOOP(0, rhs_uw0, 0); }
                else         { CLN_PASS2_LOOP(1, rhs_uw0, 0); }
            } else {
                if (dg == 0) { CLN_PASS2_LOOP(0, rhs_uw1, 64); }
                else         { CLN_PASS2_LOOP(1, rhs_uw1, 64); }
            }
            continue;
        }

        #pragma loop_unroll(1)
        for (int dt = 0; dt < 16; ++dt) {
            const int t = t0 + dt;
            const int gt = t_off + t;
            if (gt >= T_valid) {
                v_bf16_st_tnsr((int5){0, t, hk_out, 0, 0}, qk_in, z_bf);
                v_bf16_st_tnsr((int5){0, t, hk_out, 0, 0}, k_only, z_bf);
                v_bf16_st_tnsr((int5){0, 128 + t, hk_out, 0, 0}, qk_in, z_bf);
                for (int r = 0; r < gqa_rep; ++r) {
                    const int ho = (cb << 5) + h0 + r;
                    v_bf16_st_tnsr((int5){0, t, ho, 0, 0}, q_exp, z_bf);
                    v_bf16_st_tnsr((int5){0, t, ho, 0, 0}, k_dec, z_bf);
                    if (t < 64) {
                        v_bf16_st_tnsr((int5){0, t, ho, 0, 0}, rhs_uw0, z_bf);
                        v_bf16_st_tnsr((int5){128, t, ho, 0, 0}, rhs_uw0, z_bf);
                    } else {
                        v_bf16_st_tnsr((int5){0, t - 64, ho, 0, 0}, rhs_uw1, z_bf);
                        v_bf16_st_tnsr((int5){128, t - 64, ho, 0, 0}, rhs_uw1, z_bf);
                    }
                }
                continue;
            }
            bfloat128 qb = v_bf16_ld_tnsr_b((int5){0, hk, gt, 0, 0}, q_hbm);
            bfloat128 kb = v_bf16_ld_tnsr_b((int5){0, hk, gt, 0, 0}, k_hbm);
            float128 qf = v_convert_bf16_to_f32_all_b(qb, 0, (float128){0}, 1, 0);
            float128 kf = v_convert_bf16_to_f32_all_b(kb, 0, (float128){0}, 1, 0);
            float64 qinv = d_rsqrt_nolut(v_f32_reduce_nolut_add(v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2, 0, 1, 0)) + (float64)1e-6f);
            float64 kinv = d_rsqrt_nolut(v_f32_reduce_nolut_add(v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2, 0, 1, 0)) + (float64)1e-6f);
            float64 qn0 = qf.v1 * qinv, qn1 = qf.v2 * qinv;
            float64 kn0 = kf.v1 * kinv, kn1 = kf.v2 * kinv;
            bfloat128 kn_bf = v_convert_f32_to_bf16_all_b((float128){kn0, kn1}, SW_RHNE, z_bf, 1, 0);
            v_bf16_st_tnsr((int5){0, t, hk_out, 0, 0}, qk_in, kn_bf);
            v_bf16_st_tnsr((int5){0, t, hk_out, 0, 0}, k_only, kn_bf);
            v_bf16_st_tnsr((int5){0, 128 + t, hk_out, 0, 0}, qk_in, v_convert_f32_to_bf16_all_b((float128){qn0, qn1}, SW_RHNE, z_bf, 1, 0));
            float64 egv = v_f32_ld_tnsr_b((int5){0, t, cl, 0, 0}, exp_g_T);
            float64 edv = v_f32_ld_tnsr_b((int5){0, t, cl, 0, 0}, exp_dec_T);
            float64 btv = v_f32_ld_tnsr_b((int5){0, t, cl, 0, 0}, beta_T);
            for (int r = 0; r < gqa_rep; ++r) {
                const int h = h0 + r;
                const int ho = (cb << 5) + h;
                bfloat128 vb = v_bf16_ld_tnsr_b((int5){0, h, gt, 0, 0}, v_hbm);
                float128 vf = v_convert_bf16_to_f32_all_b(vb, 0, (float128){0}, 1, 0);
                float64 v_ge = d_bcast_lane32(egv, h), v_de = d_bcast_lane32(edv, h), v_bt = d_bcast_lane32(btv, h);
                float64 v_qg = v_ge * v_qsc, v_w = v_bt * v_ge;
                v_bf16_st_tnsr((int5){0, t, ho, 0, 0}, q_exp, v_convert_f32_to_bf16_all_b((float128){qn0 * v_qg, qn1 * v_qg}, SW_RHNE, z_bf, 1, 0));
                v_bf16_st_tnsr((int5){0, t, ho, 0, 0}, k_dec, v_convert_f32_to_bf16_all_b((float128){kn0 * v_de, kn1 * v_de}, SW_RHNE, z_bf, 1, 0));
                bfloat128 ru = v_convert_f32_to_bf16_all_b((float128){vf.v1 * v_bt, vf.v2 * v_bt}, SW_RHNE, z_bf, 1, 0);
                bfloat128 rw = v_convert_f32_to_bf16_all_b((float128){kn0 * v_w, kn1 * v_w}, SW_RHNE, z_bf, 1, 0);
                if (t < 64) {
                    v_bf16_st_tnsr((int5){0, t, ho, 0, 0}, rhs_uw0, ru);
                    v_bf16_st_tnsr((int5){128, t, ho, 0, 0}, rhs_uw0, rw);
                } else {
                    v_bf16_st_tnsr((int5){0, t - 64, ho, 0, 0}, rhs_uw1, ru);
                    v_bf16_st_tnsr((int5){128, t - 64, ho, 0, 0}, rhs_uw1, rw);
                }
            }
        }
    }
}
#undef CLN_PASS2_LOOP
