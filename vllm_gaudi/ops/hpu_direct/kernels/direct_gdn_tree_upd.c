// SPDX-License-Identifier: Apache-2.0
// 24-TPC 0-LUT Associative 4-Chunk Binary-Tree Precomputation (Levels 1 & 2) in 10 TB/s SRAM!
// Composes pairs of affine matrix recurrences T_B(T_A(S)) where T(S) = alpha*S - S*P + M:
//   P_AB = alpha_B * P_A + alpha_A * P_B - (P_A @ P_B)  -> R_t_slot[..., sB]
//   M_AB = alpha_B * M_A +           M_B - (M_A @ P_B)  -> N_t_slot[..., sB]
// Exact FP32 VPU accumulation with native {ev64, od64} layout, hoisted V_lo/V_hi bank loops,
// ZERO SW_LINEAR packing, and ZERO VPU LUT instructions.
// Grid: [n_grp4 * 4096, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

#define TREE_FP32_L1(R_ROW, V_TNSR) do {                                                \
    const int _r = (R_ROW);                                                             \
    bfloat128 pA0b = v_bf16_ld_tnsr_b((int5){0, _r, h, s0, 0}, R_t_slot);               \
    bfloat128 pB0b = v_bf16_ld_tnsr_b((int5){0, _r, h, s1, 0}, R_t_slot);               \
    bfloat128 u0b  = v_bf16_ld_tnsr_b((int5){0, _r, h, u0_idx, 0}, U_buf);              \
    bfloat128 mA0b = v_bf16_ld_tnsr_b((int5){0, _r, h, s0, 0}, N_t_slot);               \
    bfloat128 mB0b = v_bf16_ld_tnsr_b((int5){0, _r, h, s1, 0}, N_t_slot);               \
    bfloat128 v0b  = v_bf16_ld_tnsr_b((int5){0, _r, h, 0, 0}, V_TNSR);                  \
    bfloat128 pA1b = v_bf16_ld_tnsr_b((int5){0, _r, h, s2, 0}, R_t_slot);               \
    bfloat128 pB1b = v_bf16_ld_tnsr_b((int5){0, _r, h, s3, 0}, R_t_slot);               \
    bfloat128 u1b  = v_bf16_ld_tnsr_b((int5){0, _r, h, u1_idx, 0}, U_buf);              \
    bfloat128 mA1b = v_bf16_ld_tnsr_b((int5){0, _r, h, s2, 0}, N_t_slot);               \
    bfloat128 mB1b = v_bf16_ld_tnsr_b((int5){0, _r, h, s3, 0}, N_t_slot);               \
    bfloat128 v1b  = v_bf16_ld_tnsr_b((int5){0, _r, h, 1, 0}, V_TNSR);                  \
    float128 pA0 = v_convert_bf16_to_f32_all_b(pA0b, 0, (float128){0}, 1, 0);           \
    float128 pB0 = v_convert_bf16_to_f32_all_b(pB0b, 0, (float128){0}, 1, 0);           \
    float128 u0  = v_convert_bf16_to_f32_all_b(u0b,  0, (float128){0}, 1, 0);           \
    float128 mA0 = v_convert_bf16_to_f32_all_b(mA0b, 0, (float128){0}, 1, 0);           \
    float128 mB0 = v_convert_bf16_to_f32_all_b(mB0b, 0, (float128){0}, 1, 0);           \
    float128 fv0 = v_convert_bf16_to_f32_all_b(v0b,  0, (float128){0}, 1, 0);           \
    float64 p01_e = v_f32_mac_b(v_a1, pA0.v1, v_f32_mac_b(v_a0, pB0.v1, -u0.v1, 0, 1, 0), 0, 1, 0); \
    float64 p01_o = v_f32_mac_b(v_a1, pA0.v2, v_f32_mac_b(v_a0, pB0.v2, -u0.v2, 0, 1, 0), 0, 1, 0); \
    float64 m01_e = v_f32_mac_b(v_a1, mA0.v1, mB0.v1 - fv0.v1, 0, 1, 0);                \
    float64 m01_o = v_f32_mac_b(v_a1, mA0.v2, mB0.v2 - fv0.v2, 0, 1, 0);                \
    v_bf16_st_tnsr((int5){0, _r, h, s1, 0}, R_t_slot,                                   \
                   v_convert_f32_to_bf16_all_b((float128){p01_e, p01_o}, SW_RHNE, z_bf, 1, 0)); \
    v_bf16_st_tnsr((int5){0, _r, h, s1, 0}, N_t_slot,                                   \
                   v_convert_f32_to_bf16_all_b((float128){m01_e, m01_o}, SW_RHNE, z_bf, 1, 0)); \
    float128 pA1 = v_convert_bf16_to_f32_all_b(pA1b, 0, (float128){0}, 1, 0);           \
    float128 pB1 = v_convert_bf16_to_f32_all_b(pB1b, 0, (float128){0}, 1, 0);           \
    float128 u1  = v_convert_bf16_to_f32_all_b(u1b,  0, (float128){0}, 1, 0);           \
    float128 mA1 = v_convert_bf16_to_f32_all_b(mA1b, 0, (float128){0}, 1, 0);           \
    float128 mB1 = v_convert_bf16_to_f32_all_b(mB1b, 0, (float128){0}, 1, 0);           \
    float128 fv1 = v_convert_bf16_to_f32_all_b(v1b,  0, (float128){0}, 1, 0);           \
    float64 p23_e = v_f32_mac_b(v_a3, pA1.v1, v_f32_mac_b(v_a2, pB1.v1, -u1.v1, 0, 1, 0), 0, 1, 0); \
    float64 p23_o = v_f32_mac_b(v_a3, pA1.v2, v_f32_mac_b(v_a2, pB1.v2, -u1.v2, 0, 1, 0), 0, 1, 0); \
    float64 m23_e = v_f32_mac_b(v_a3, mA1.v1, mB1.v1 - fv1.v1, 0, 1, 0);                \
    float64 m23_o = v_f32_mac_b(v_a3, mA1.v2, mB1.v2 - fv1.v2, 0, 1, 0);                \
    v_bf16_st_tnsr((int5){0, _r, h, s3, 0}, R_t_slot,                                   \
                   v_convert_f32_to_bf16_all_b((float128){p23_e, p23_o}, SW_RHNE, z_bf, 1, 0)); \
    v_bf16_st_tnsr((int5){0, _r, h, s3, 0}, N_t_slot,                                   \
                   v_convert_f32_to_bf16_all_b((float128){m23_e, m23_o}, SW_RHNE, z_bf, 1, 0)); \
} while (0)

#define TREE_FP32_L2(R_ROW, V_TNSR) do {                                                \
    const int _r = (R_ROW);                                                             \
    bfloat128 pAb  = v_bf16_ld_tnsr_b((int5){0, _r, h, s1, 0}, R_t_slot);               \
    bfloat128 mAb  = v_bf16_ld_tnsr_b((int5){0, _r, h, s1, 0}, N_t_slot);               \
    bfloat128 pB0b = v_bf16_ld_tnsr_b((int5){0, _r, h, s2, 0}, R_t_slot);               \
    bfloat128 mB0b = v_bf16_ld_tnsr_b((int5){0, _r, h, s2, 0}, N_t_slot);               \
    bfloat128 u0b  = v_bf16_ld_tnsr_b((int5){0, _r, h, u0_idx, 0}, U_buf);              \
    bfloat128 v0b  = v_bf16_ld_tnsr_b((int5){0, _r, h, 0, 0}, V_TNSR);                  \
    bfloat128 pB1b = v_bf16_ld_tnsr_b((int5){0, _r, h, s3, 0}, R_t_slot);               \
    bfloat128 mB1b = v_bf16_ld_tnsr_b((int5){0, _r, h, s3, 0}, N_t_slot);               \
    bfloat128 u1b  = v_bf16_ld_tnsr_b((int5){0, _r, h, u1_idx, 0}, U_buf);              \
    bfloat128 v1b  = v_bf16_ld_tnsr_b((int5){0, _r, h, 1, 0}, V_TNSR);                  \
    float128 pA  = v_convert_bf16_to_f32_all_b(pAb,  0, (float128){0}, 1, 0);           \
    float128 mA  = v_convert_bf16_to_f32_all_b(mAb,  0, (float128){0}, 1, 0);           \
    float128 pB0 = v_convert_bf16_to_f32_all_b(pB0b, 0, (float128){0}, 1, 0);           \
    float128 mB0 = v_convert_bf16_to_f32_all_b(mB0b, 0, (float128){0}, 1, 0);           \
    float128 u0  = v_convert_bf16_to_f32_all_b(u0b,  0, (float128){0}, 1, 0);           \
    float128 fv0 = v_convert_bf16_to_f32_all_b(v0b,  0, (float128){0}, 1, 0);           \
    float64 p012_e = v_f32_mac_b(v_a2, pA.v1, v_f32_mac_b(v_a01, pB0.v1, -u0.v1, 0, 1, 0), 0, 1, 0); \
    float64 p012_o = v_f32_mac_b(v_a2, pA.v2, v_f32_mac_b(v_a01, pB0.v2, -u0.v2, 0, 1, 0), 0, 1, 0); \
    float64 m012_e = v_f32_mac_b(v_a2, mA.v1, mB0.v1 - fv0.v1, 0, 1, 0);                \
    float64 m012_o = v_f32_mac_b(v_a2, mA.v2, mB0.v2 - fv0.v2, 0, 1, 0);                \
    v_bf16_st_tnsr((int5){0, _r, h, s2, 0}, R_t_slot,                                   \
                   v_convert_f32_to_bf16_all_b((float128){p012_e, p012_o}, SW_RHNE, z_bf, 1, 0)); \
    v_bf16_st_tnsr((int5){0, _r, h, s2, 0}, N_t_slot,                                   \
                   v_convert_f32_to_bf16_all_b((float128){m012_e, m012_o}, SW_RHNE, z_bf, 1, 0)); \
    float128 pB1 = v_convert_bf16_to_f32_all_b(pB1b, 0, (float128){0}, 1, 0);           \
    float128 mB1 = v_convert_bf16_to_f32_all_b(mB1b, 0, (float128){0}, 1, 0);           \
    float128 u1  = v_convert_bf16_to_f32_all_b(u1b,  0, (float128){0}, 1, 0);           \
    float128 fv1 = v_convert_bf16_to_f32_all_b(v1b,  0, (float128){0}, 1, 0);           \
    float64 p0123_e = v_f32_mac_b(v_a23, pA.v1, v_f32_mac_b(v_a01, pB1.v1, -u1.v1, 0, 1, 0), 0, 1, 0); \
    float64 p0123_o = v_f32_mac_b(v_a23, pA.v2, v_f32_mac_b(v_a01, pB1.v2, -u1.v2, 0, 1, 0), 0, 1, 0); \
    float64 m0123_e = v_f32_mac_b(v_a23, mA.v1, mB1.v1 - fv1.v1, 0, 1, 0);              \
    float64 m0123_o = v_f32_mac_b(v_a23, mA.v2, mB1.v2 - fv1.v2, 0, 1, 0);              \
    v_bf16_st_tnsr((int5){0, _r, h, s3, 0}, R_t_slot,                                   \
                   v_convert_f32_to_bf16_all_b((float128){p0123_e, p0123_o}, SW_RHNE, z_bf, 1, 0)); \
    v_bf16_st_tnsr((int5){0, _r, h, s3, 0}, N_t_slot,                                   \
                   v_convert_f32_to_bf16_all_b((float128){m0123_e, m0123_o}, SW_RHNE, z_bf, 1, 0)); \
} while (0)

void main(tensor R_t_slot, tensor N_t_slot,
          tensor U_buf, tensor V_lo, tensor V_hi,
          tensor alpha_all,
          int level, int n_grp4, int grp0_base, int slot_c0_local) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = n_grp4 << 12;
    const int lim = (end[0] < total) ? end[0] : total;
    const bfloat128 z_bf = {0};

    int cur_gi = -1;
    float64 a0_vec = (float64)0.0f;
    float64 a1_vec = (float64)0.0f;
    float64 a2_vec = (float64)0.0f;
    float64 a3_vec = (float64)0.0f;

    int idx = begin[0];
    while (idx < lim) {
        const int gi = idx >> 12;
        const int rem = idx & 4095;
        const int h = rem >> 7;
        const int r_start = rem & 127;
        const int seg_lim = ((idx >> 7) + 1) << 7;
        const int seg_end = (lim < seg_lim) ? lim : seg_lim;
        const int r_end = r_start + (seg_end - idx);

        const int base_s = grp0_base + (gi << 2);
        const int u0_idx = (gi << 1);
        const int u1_idx = u0_idx + 1;

        if (gi != cur_gi) {
            const int c_alpha = slot_c0_local + base_s;
            a0_vec = v_f32_ld_tnsr_b((int5){0, c_alpha + 0, 0, 0, 0}, alpha_all);
            a1_vec = v_f32_ld_tnsr_b((int5){0, c_alpha + 1, 0, 0, 0}, alpha_all);
            a2_vec = v_f32_ld_tnsr_b((int5){0, c_alpha + 2, 0, 0, 0}, alpha_all);
            a3_vec = v_f32_ld_tnsr_b((int5){0, c_alpha + 3, 0, 0, 0}, alpha_all);
            cur_gi = gi;
        }

        const float64 v_a0 = d_bcast_lane32(a0_vec, h);
        const float64 v_a1 = d_bcast_lane32(a1_vec, h);
        const float64 v_a2 = d_bcast_lane32(a2_vec, h);
        const float64 v_a3 = d_bcast_lane32(a3_vec, h);

        const int s0 = base_s + 0;
        const int s1 = base_s + 1;
        const int s2 = base_s + 2;
        const int s3 = base_s + 3;

        if (level == 1) {
            if (gi == 0) {
                #pragma loop_unroll(1)
                for (int r = r_start; r < r_end; ++r) TREE_FP32_L1(r, V_lo);
            } else {
                #pragma loop_unroll(1)
                for (int r = r_start; r < r_end; ++r) TREE_FP32_L1(r, V_hi);
            }
        } else {
            const float64 v_a01 = v_a0 * v_a1;
            const float64 v_a23 = v_a2 * v_a3;
            if (gi == 0) {
                #pragma loop_unroll(1)
                for (int r = r_start; r < r_end; ++r) TREE_FP32_L2(r, V_lo);
            } else {
                #pragma loop_unroll(1)
                for (int r = r_start; r < r_end; ++r) TREE_FP32_L2(r, V_hi);
            }
        }
        idx = seg_end;
    }
}
