// SPDX-License-Identifier: Apache-2.0
// 24-TPC Zero-Scalar-Load Pre-Cumsum & Exp Kernel for ALL GDN C=128 Chunks at Once!
//
// Runs ONCE per GDN layer (~40 us TOTAL for T=8192 = 64 chunks!):
//   - Vector-loads g_hbm [32, T] & beta_hbm [32, T] (128 sequential vector loads/chunk!)
//   - Computes FP32 cumsum g_cs, exp(g_cs), exp(g_last - g_cs), alpha = exp(g_last)
//     100% vectorized across all HV=32 heads in parallel (0 scalar HBM loads, 0 scalar exps!).
//   - Writes BOTH head-fast [32, 128, NC] (for load_norm) AND time-fast [128, 32, NC] (for wy_inv64_a)!
//
// Grid: [num_chunks, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

__local__ float64 pre_gcs_vlm[128];   // 32 KiB VLM (lanes 0..31 = HV=32 heads)
__local__ float64 pre_beta_vlm[128];  // 32 KiB VLM

void main(tensor g_hbm, tensor beta_hbm,
          tensor g_cs_all, tensor beta_all,
          tensor exp_g_T, tensor exp_dec_T, tensor beta_T, tensor alpha_all,
          int T_valid, int chunk_base, int num_chunks) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int64 v_lane = (int64)read_lane_id_4b_b();
    const float64 v_zero = (float64)0.0f;

    for (int ci = begin[0]; ci < end[0]; ++ci) {
        if (ci >= num_chunks) break;
        const int t_off = (chunk_base + ci) * 128;

        // 1. Vectorized cumsum over t=0..127 for ALL 32 heads simultaneously!
        float64 acc_g = v_zero;
        for (int t = 0; t < 128; ++t) {
            int gt = t_off + t;
            float64 gv = v_zero;
            float64 bv = v_zero;
            if (gt < T_valid) {
                gv = v_f32_ld_tnsr_b((int5){0, gt, 0, 0, 0}, g_hbm);
                bv = v_f32_ld_tnsr_b((int5){0, gt, 0, 0, 0}, beta_hbm);
            }
            acc_g = acc_g + gv;
            pre_gcs_vlm[t] = acc_g;
            pre_beta_vlm[t] = bv;
            v_f32_st_tnsr((int5){0, t, ci, 0, 0}, beta_T, bv);
            v_f32_st_tnsr((int5){0, t, ci, 0, 0}, exp_g_T, d_exp_nolut(acc_g));
        }

        const float64 g_last = acc_g;
        v_f32_st_tnsr((int5){0, ci, 0, 0, 0}, alpha_all, d_exp_nolut(g_last));

        // 2. Vectorized exp(g_last - g_cs[t]) for ALL 32 heads simultaneously!
        for (int t = 0; t < 128; ++t) {
            v_f32_st_tnsr((int5){0, t, ci, 0, 0}, exp_dec_T, d_exp_nolut(g_last - pre_gcs_vlm[t]));
        }

        // 3. Pure-VPU transpose [32, 128] -> [128, 32] into SRAM g_cs_all & beta_all (0 scalar loads!)
        for (int h = 0; h < 16; ++h) {
            const unsigned int b = (unsigned int)((h & 7) | ((h & 8) << 2) | 0x80);
            const uchar256 sh_mask = (uchar256)(uint64)(b * 0x01010101u);
            float64 g0 = v_zero, g1 = v_zero;
            float64 b0 = v_zero, b1 = v_zero;
            for (int t = 0; t < 64; ++t) {
                bool64 m = v_i32_cmp_eq_b(v_lane, t, 0, (bool64){0}, 1, 0);
                float64 gv0 = v_f32_mov_dual_group_all_b(
                    v_f32_shuffle_b(pre_gcs_vlm[t], sh_mask, 0, 0), 0xffffffff, 0, 0, 0, 0, D_W_ALL_DG, 0);
                float64 gv1 = v_f32_mov_dual_group_all_b(
                    v_f32_shuffle_b(pre_gcs_vlm[64 + t], sh_mask, 0, 0), 0xffffffff, 0, 0, 0, 0, D_W_ALL_DG, 0);
                float64 bv0 = v_f32_mov_dual_group_all_b(
                    v_f32_shuffle_b(pre_beta_vlm[t], sh_mask, 0, 0), 0xffffffff, 0, 0, 0, 0, D_W_ALL_DG, 0);
                float64 bv1 = v_f32_mov_dual_group_all_b(
                    v_f32_shuffle_b(pre_beta_vlm[64 + t], sh_mask, 0, 0), 0xffffffff, 0, 0, 0, 0, D_W_ALL_DG, 0);
                g0 = v_f32_mov_vb(gv0, 0, g0, m, 0);
                g1 = v_f32_mov_vb(gv1, 0, g1, m, 0);
                b0 = v_f32_mov_vb(bv0, 0, b0, m, 0);
                b1 = v_f32_mov_vb(bv1, 0, b1, m, 0);
            }
            v_f32_st_tnsr((int5){0, h, ci, 0, 0}, g_cs_all, g0);
            v_f32_st_tnsr((int5){64, h, ci, 0, 0}, g_cs_all, g1);
            v_f32_st_tnsr((int5){0, h, ci, 0, 0}, beta_all, b0);
            v_f32_st_tnsr((int5){64, h, ci, 0, 0}, beta_all, b1);
        }
        for (int k = 0; k < 16; ++k) {
            const int h = 16 + k;
            const unsigned int b = (unsigned int)((k & 7) | ((k & 8) << 2) | 0x80);
            const uchar256 sh_mask = (uchar256)(uint64)(b * 0x01010101u);
            float64 g0 = v_zero, g1 = v_zero;
            float64 b0 = v_zero, b1 = v_zero;
            for (int t = 0; t < 64; ++t) {
                bool64 m = v_i32_cmp_eq_b(v_lane, t, 0, (bool64){0}, 1, 0);
                float64 gv0 = v_f32_mov_dual_group_all_b(
                    v_f32_shuffle_b(pre_gcs_vlm[t], sh_mask, 0, 0), 0xffffffff, 1, 1, 1, 1, D_W_ALL_DG, 0);
                float64 gv1 = v_f32_mov_dual_group_all_b(
                    v_f32_shuffle_b(pre_gcs_vlm[64 + t], sh_mask, 0, 0), 0xffffffff, 1, 1, 1, 1, D_W_ALL_DG, 0);
                float64 bv0 = v_f32_mov_dual_group_all_b(
                    v_f32_shuffle_b(pre_beta_vlm[t], sh_mask, 0, 0), 0xffffffff, 1, 1, 1, 1, D_W_ALL_DG, 0);
                float64 bv1 = v_f32_mov_dual_group_all_b(
                    v_f32_shuffle_b(pre_beta_vlm[64 + t], sh_mask, 0, 0), 0xffffffff, 1, 1, 1, 1, D_W_ALL_DG, 0);
                g0 = v_f32_mov_vb(gv0, 0, g0, m, 0);
                g1 = v_f32_mov_vb(gv1, 0, g1, m, 0);
                b0 = v_f32_mov_vb(bv0, 0, b0, m, 0);
                b1 = v_f32_mov_vb(bv1, 0, b1, m, 0);
            }
            v_f32_st_tnsr((int5){0, h, ci, 0, 0}, g_cs_all, g0);
            v_f32_st_tnsr((int5){64, h, ci, 0, 0}, g_cs_all, g1);
            v_f32_st_tnsr((int5){0, h, ci, 0, 0}, beta_all, b0);
            v_f32_st_tnsr((int5){64, h, ci, 0, 0}, beta_all, b1);
        }
    }
}
