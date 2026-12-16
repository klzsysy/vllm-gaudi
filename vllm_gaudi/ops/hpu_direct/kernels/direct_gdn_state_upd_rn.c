// SPDX-License-Identifier: Apache-2.0
// 24-TPC Phase 2 Zero-Branch Outer-Head Native Even/Odd FP32 State Update + Fused S_prev Save!
// Uses full-width 256B BF16 loads (v_convert_bf16_to_f32_all_b(0)) & ZERO SW_LINEAR packing:
//   S_bf_prev     = v_convert_f32_to_bf16_all_b({S_f32_old.ev, S_f32_old.od}, SW_RHNE) (ZERO EDMA!)
//   S_f32.{ev,od} = alpha * S_f32.{ev,od} + (N_t.{ev,od} - SR.{ev,od})
//   S_bf_next     = v_convert_f32_to_bf16_all_b({ns_ev, ns_od}, SW_RHNE)
// Grid: [32 * 128 = 4096, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

void main(tensor s_f32, tensor s_bf_next, tensor s_bf_prev,
          tensor SR_in, tensor Nt_in,
          tensor alpha_all, int chunk_local) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = 32 * 128;
    const int lim = (end[0] < total) ? end[0] : total;
    const bfloat128 z_bf = {0};

    const float64 alpha_vec = v_f32_ld_tnsr_b((int5){0, chunk_local, 0, 0, 0}, alpha_all);

    int idx = begin[0];
    while (idx < lim) {
        const int h = idx >> 7;
        const int r_start = idx & 127;
        const int h_lim = (h + 1) << 7;
        const int seg_end = (lim < h_lim) ? lim : h_lim;
        const int n_rows = seg_end - idx;
        const int n_quads = n_rows >> 2;
        const float64 v_alpha = d_bcast_lane32(alpha_vec, h);

        int r = r_start;
        #pragma loop_unroll(1)
        for (int q = 0; q < n_quads; ++q) {
            const int r0 = r;
            const int r1 = r + 1;
            const int r2 = r + 2;
            const int r3 = r + 3;
            r += 4;

            // Group A: rows r0, r1 loads + old state save
            float64 s0e = v_f32_ld_tnsr_b((int5){0, r0, h, 0, 0}, s_f32);
            float64 s0o = v_f32_ld_tnsr_b((int5){64, r0, h, 0, 0}, s_f32);
            bfloat128 sr0b = v_bf16_ld_tnsr_b((int5){0, r0, h, 0, 0}, SR_in);
            bfloat128 nt0b = v_bf16_ld_tnsr_b((int5){0, r0, h, 0, 0}, Nt_in);

            float64 s1e = v_f32_ld_tnsr_b((int5){0, r1, h, 0, 0}, s_f32);
            float64 s1o = v_f32_ld_tnsr_b((int5){64, r1, h, 0, 0}, s_f32);
            bfloat128 sr1b = v_bf16_ld_tnsr_b((int5){0, r1, h, 0, 0}, SR_in);
            bfloat128 nt1b = v_bf16_ld_tnsr_b((int5){0, r1, h, 0, 0}, Nt_in);

            // Group B: rows r2, r3 loads interleaved while Group A converts!
            float64 s2e = v_f32_ld_tnsr_b((int5){0, r2, h, 0, 0}, s_f32);
            float64 s2o = v_f32_ld_tnsr_b((int5){64, r2, h, 0, 0}, s_f32);
            bfloat128 sr2b = v_bf16_ld_tnsr_b((int5){0, r2, h, 0, 0}, SR_in);
            bfloat128 nt2b = v_bf16_ld_tnsr_b((int5){0, r2, h, 0, 0}, Nt_in);

            bfloat128 old0b = v_convert_f32_to_bf16_all_b((float128){s0e, s0o}, SW_RHNE, z_bf, 1, 0);
            bfloat128 old1b = v_convert_f32_to_bf16_all_b((float128){s1e, s1o}, SW_RHNE, z_bf, 1, 0);
            bfloat128 old2b = v_convert_f32_to_bf16_all_b((float128){s2e, s2o}, SW_RHNE, z_bf, 1, 0);
            v_bf16_st_tnsr((int5){0, r0, h, 0, 0}, s_bf_prev, old0b);
            v_bf16_st_tnsr((int5){0, r1, h, 0, 0}, s_bf_prev, old1b);
            v_bf16_st_tnsr((int5){0, r2, h, 0, 0}, s_bf_prev, old2b);

            float64 s3e = v_f32_ld_tnsr_b((int5){0, r3, h, 0, 0}, s_f32);
            float64 s3o = v_f32_ld_tnsr_b((int5){64, r3, h, 0, 0}, s_f32);
            bfloat128 sr3b = v_bf16_ld_tnsr_b((int5){0, r3, h, 0, 0}, SR_in);
            bfloat128 nt3b = v_bf16_ld_tnsr_b((int5){0, r3, h, 0, 0}, Nt_in);
            bfloat128 old3b = v_convert_f32_to_bf16_all_b((float128){s3e, s3o}, SW_RHNE, z_bf, 1, 0);
            v_bf16_st_tnsr((int5){0, r3, h, 0, 0}, s_bf_prev, old3b);

            float128 sr0 = v_convert_bf16_to_f32_all_b(sr0b, 0, (float128){0}, 1, 0);
            float128 nt0 = v_convert_bf16_to_f32_all_b(nt0b, 0, (float128){0}, 1, 0);
            float128 sr1 = v_convert_bf16_to_f32_all_b(sr1b, 0, (float128){0}, 1, 0);
            float128 nt1 = v_convert_bf16_to_f32_all_b(nt1b, 0, (float128){0}, 1, 0);

            float64 ns0e = v_f32_mac_b(v_alpha, s0e, nt0.v1 - sr0.v1, 0, 1, 0);
            float64 ns0o = v_f32_mac_b(v_alpha, s0o, nt0.v2 - sr0.v2, 0, 1, 0);
            float64 ns1e = v_f32_mac_b(v_alpha, s1e, nt1.v1 - sr1.v1, 0, 1, 0);
            float64 ns1o = v_f32_mac_b(v_alpha, s1o, nt1.v2 - sr1.v2, 0, 1, 0);

            v_f32_st_tnsr((int5){0,  r0, h, 0, 0}, s_f32, ns0e);
            v_f32_st_tnsr((int5){64, r0, h, 0, 0}, s_f32, ns0o);
            v_f32_st_tnsr((int5){0,  r1, h, 0, 0}, s_f32, ns1e);
            v_f32_st_tnsr((int5){64, r1, h, 0, 0}, s_f32, ns1o);
            v_bf16_st_tnsr((int5){0, r0, h, 0, 0}, s_bf_next,
                           v_convert_f32_to_bf16_all_b((float128){ns0e, ns0o}, SW_RHNE, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r1, h, 0, 0}, s_bf_next,
                           v_convert_f32_to_bf16_all_b((float128){ns1e, ns1o}, SW_RHNE, z_bf, 1, 0));

            float128 sr2 = v_convert_bf16_to_f32_all_b(sr2b, 0, (float128){0}, 1, 0);
            float128 nt2 = v_convert_bf16_to_f32_all_b(nt2b, 0, (float128){0}, 1, 0);
            float128 sr3 = v_convert_bf16_to_f32_all_b(sr3b, 0, (float128){0}, 1, 0);
            float128 nt3 = v_convert_bf16_to_f32_all_b(nt3b, 0, (float128){0}, 1, 0);

            float64 ns2e = v_f32_mac_b(v_alpha, s2e, nt2.v1 - sr2.v1, 0, 1, 0);
            float64 ns2o = v_f32_mac_b(v_alpha, s2o, nt2.v2 - sr2.v2, 0, 1, 0);
            float64 ns3e = v_f32_mac_b(v_alpha, s3e, nt3.v1 - sr3.v1, 0, 1, 0);
            float64 ns3o = v_f32_mac_b(v_alpha, s3o, nt3.v2 - sr3.v2, 0, 1, 0);

            v_f32_st_tnsr((int5){0,  r2, h, 0, 0}, s_f32, ns2e);
            v_f32_st_tnsr((int5){64, r2, h, 0, 0}, s_f32, ns2o);
            v_f32_st_tnsr((int5){0,  r3, h, 0, 0}, s_f32, ns3e);
            v_f32_st_tnsr((int5){64, r3, h, 0, 0}, s_f32, ns3o);
            v_bf16_st_tnsr((int5){0, r2, h, 0, 0}, s_bf_next,
                           v_convert_f32_to_bf16_all_b((float128){ns2e, ns2o}, SW_RHNE, z_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r3, h, 0, 0}, s_bf_next,
                           v_convert_f32_to_bf16_all_b((float128){ns3e, ns3o}, SW_RHNE, z_bf, 1, 0));
        }
        const int r_end = r_start + n_rows;
        #pragma loop_unroll(1)
        for (; r < r_end; ++r) {
            float64 s0e = v_f32_ld_tnsr_b((int5){0, r, h, 0, 0}, s_f32);
            float64 s0o = v_f32_ld_tnsr_b((int5){64, r, h, 0, 0}, s_f32);
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, s_bf_prev,
                           v_convert_f32_to_bf16_all_b((float128){s0e, s0o}, SW_RHNE, z_bf, 1, 0));
            float128 sr0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, SR_in), 0, (float128){0}, 1, 0);
            float128 nt0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, Nt_in), 0, (float128){0}, 1, 0);
            float64 ns0e = v_f32_mac_b(v_alpha, s0e, nt0.v1 - sr0.v1, 0, 1, 0);
            float64 ns0o = v_f32_mac_b(v_alpha, s0o, nt0.v2 - sr0.v2, 0, 1, 0);
            v_f32_st_tnsr((int5){0, r, h, 0, 0}, s_f32, ns0e);
            v_f32_st_tnsr((int5){64, r, h, 0, 0}, s_f32, ns0o);
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, s_bf_next,
                           v_convert_f32_to_bf16_all_b((float128){ns0e, ns0o}, SW_RHNE, z_bf, 1, 0));
        }
        idx = seg_end;
    }
}
