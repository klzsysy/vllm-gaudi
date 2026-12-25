// SPDX-License-Identifier: Apache-2.0
// 24-TPC Phase 2 0-LUT 4-Chunk Parallel Prefix Scan State Update + Fused [S_0..S_3] SRAM Save!
// Advances 4 consecutive chunks in ONE kernel launch from exact native even/odd FP32 S_0:
//   s_bf_prev4[0] = BF16(S_0)
//   s_bf_prev4[k] = BF16(alpha_{0..k-1} * S_0 + (M_{0..k-1} - SR_{k-1}))   for k = 1, 2, 3
//   S_4 (FP32)    = alpha_{0..3} * S_0 + (M_{0..3} - SR_3) -> s_f32 & BF16(S_4) -> s_bf_next
// Uses 4-chain intra-row VPU pipelining (0 VRF spills), ZERO SW_LINEAR, and ZERO VPU LUTs.
// Grid: [32 * 128 = 4096, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

void main(tensor s_f32, tensor s_bf_next, tensor s_bf_prev4,
          tensor SR4_in, tensor M4_in,
          tensor alpha_all, int chunk_local) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = 32 * 128;
    const int lim = (end[0] < total) ? end[0] : total;
    const bfloat128 z_bf = {0};

    const float64 a0_vec = v_f32_ld_tnsr_b((int5){0, chunk_local + 0, 0, 0, 0}, alpha_all);
    const float64 a1_vec = v_f32_ld_tnsr_b((int5){0, chunk_local + 1, 0, 0, 0}, alpha_all);
    const float64 a2_vec = v_f32_ld_tnsr_b((int5){0, chunk_local + 2, 0, 0, 0}, alpha_all);
    const float64 a3_vec = v_f32_ld_tnsr_b((int5){0, chunk_local + 3, 0, 0, 0}, alpha_all);
    const float64 a01_vec   = a0_vec * a1_vec;
    const float64 a012_vec  = a01_vec * a2_vec;
    const float64 a0123_vec = a012_vec * a3_vec;

    int idx = begin[0];
    while (idx < lim) {
        const int h = idx >> 7;
        const int r_start = idx & 127;
        const int h_lim = (h + 1) << 7;
        const int seg_end = (lim < h_lim) ? lim : h_lim;
        const int r_end = r_start + (seg_end - idx);

        const float64 v_a0    = d_bcast_lane32(a0_vec, h);
        const float64 v_a01   = d_bcast_lane32(a01_vec, h);
        const float64 v_a012  = d_bcast_lane32(a012_vec, h);
        const float64 v_a0123 = d_bcast_lane32(a0123_vec, h);

        #pragma loop_unroll(1)
        for (int r = r_start; r < r_end; ++r) {
            float64 s0e = v_f32_ld_tnsr_b((int5){0,  r, h, 0, 0}, s_f32);
            float64 s0o = v_f32_ld_tnsr_b((int5){64, r, h, 0, 0}, s_f32);

            bfloat128 sr0b = v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, SR4_in);
            bfloat128 m0b  = v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, M4_in);
            bfloat128 sr1b = v_bf16_ld_tnsr_b((int5){0, r, h, 1, 0}, SR4_in);
            bfloat128 m1b  = v_bf16_ld_tnsr_b((int5){0, r, h, 1, 0}, M4_in);

            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, s_bf_prev4,
                           v_convert_f32_to_bf16_all_b((float128){s0e, s0o}, SW_RHNE, z_bf, 1, 0));

            bfloat128 sr2b = v_bf16_ld_tnsr_b((int5){0, r, h, 2, 0}, SR4_in);
            bfloat128 m2b  = v_bf16_ld_tnsr_b((int5){0, r, h, 2, 0}, M4_in);
            bfloat128 sr3b = v_bf16_ld_tnsr_b((int5){0, r, h, 3, 0}, SR4_in);
            bfloat128 m3b  = v_bf16_ld_tnsr_b((int5){0, r, h, 3, 0}, M4_in);

            float128 sr0 = v_convert_bf16_to_f32_all_b(sr0b, 0, (float128){0}, 1, 0);
            float128 m0  = v_convert_bf16_to_f32_all_b(m0b,  0, (float128){0}, 1, 0);
            float128 sr1 = v_convert_bf16_to_f32_all_b(sr1b, 0, (float128){0}, 1, 0);
            float128 m1  = v_convert_bf16_to_f32_all_b(m1b,  0, (float128){0}, 1, 0);

            float64 s1e = v_f32_mac_b(v_a0,  s0e, m0.v1 - sr0.v1, 0, 1, 0);
            float64 s1o = v_f32_mac_b(v_a0,  s0o, m0.v2 - sr0.v2, 0, 1, 0);
            float64 s2e = v_f32_mac_b(v_a01, s0e, m1.v1 - sr1.v1, 0, 1, 0);
            float64 s2o = v_f32_mac_b(v_a01, s0o, m1.v2 - sr1.v2, 0, 1, 0);

            v_bf16_st_tnsr((int5){0, r, h, 1, 0}, s_bf_prev4,
                           v_convert_f32_to_bf16_all_b((float128){s1e, s1o}, SW_RHNE, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r, h, 2, 0}, s_bf_prev4,
                           v_convert_f32_to_bf16_all_b((float128){s2e, s2o}, SW_RHNE, z_bf, 1, 0));

            float128 sr2 = v_convert_bf16_to_f32_all_b(sr2b, 0, (float128){0}, 1, 0);
            float128 m2  = v_convert_bf16_to_f32_all_b(m2b,  0, (float128){0}, 1, 0);
            float128 sr3 = v_convert_bf16_to_f32_all_b(sr3b, 0, (float128){0}, 1, 0);
            float128 m3  = v_convert_bf16_to_f32_all_b(m3b,  0, (float128){0}, 1, 0);

            float64 s3e = v_f32_mac_b(v_a012,  s0e, m2.v1 - sr2.v1, 0, 1, 0);
            float64 s3o = v_f32_mac_b(v_a012,  s0o, m2.v2 - sr2.v2, 0, 1, 0);
            float64 s4e = v_f32_mac_b(v_a0123, s0e, m3.v1 - sr3.v1, 0, 1, 0);
            float64 s4o = v_f32_mac_b(v_a0123, s0o, m3.v2 - sr3.v2, 0, 1, 0);

            v_bf16_st_tnsr((int5){0, r, h, 3, 0}, s_bf_prev4,
                           v_convert_f32_to_bf16_all_b((float128){s3e, s3o}, SW_RHNE, z_bf, 1, 0));
            v_f32_st_tnsr((int5){0,  r, h, 0, 0}, s_f32, s4e);
            v_f32_st_tnsr((int5){64, r, h, 0, 0}, s_f32, s4o);
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, s_bf_next,
                           v_convert_f32_to_bf16_all_b((float128){s4e, s4o}, SW_RHNE, z_bf, 1, 0));
        }
        idx = seg_end;
    }
}
