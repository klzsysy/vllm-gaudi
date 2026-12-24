// SPDX-License-Identifier: Apache-2.0
// 24-TPC Paged Path-1 Hybrid (Lossless BF16 Active-Tail Ring + Unified Sealed FP8 Main KV) Gather
// into SRAM BF16 for Batched BF16 2xMME QSA Decode Attention!
//   - Sealed history blocks (kv_blk_sc[4, phys_blk] == 0): 8-deep pipelined 1B FP8 HBM loads + per-block
//     4-channel FP32 scale multiply (2x LESS HBM BANDWIDTH vs BF16 KV!).
//   - Open active tail blocks (kv_blk_sc[4, phys_blk] == tail_slot > 0): direct lossless BF16 loads
//     from kv_tail_bf16 [512, 2, 128, num_tail_slots] (ZERO quantization / rescaling error on local tail!).
// Grid: [M_sub * (Nk / 32), 1, 1, 1, 1], num_cores = 24, split_dim = 0.
// NOTE: kv_blk_sc [8, num_blks_p1] is read-only here (after SOF-fenced scatter + 0x0A D-cache inv) -> bind l0cd = false!
// VLM footprint: 0 B, strictly 0 VPU LUTs!
#include "direct_common.h"

void main(tensor sel_gids_t, tensor bt_t, tensor lpos_t,
          tensor k_cache_fp8, tensor v_cache_fp8, tensor kv_blk_sc, tensor kv_tail_bf16,
          tensor s_k_t, tensor s_v_t, tensor s_mask_t,
          int B, int V, int max_blks, int m_start, int M_sub,
          int g_start, int Nk, int n_groups_cap, int is_dense, int num_tail_slots) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n_blk32 = Nk >> 5;
    const int total = M_sub * n_blk32;
    const int lim = (end[0] < total) ? end[0] : total;
    if (begin[0] >= lim) return;

    const bfloat128 z_bf = {0};
    const bfloat256 z_bf2 = {0};
    const int64 lid = as_int64(read_lane_id_4b_b());
    const int64 bit_lo = v_convert_f32_to_i32_b(as_float64(((lid & 15) + 127) << 23), 0, 0, 1, 0);
    const bool64 is_hi = v_i32_cmp_geq_b(lid, 16, 0, (bool64){0}, 1, 0);

    int lm = begin[0] / n_blk32;
    int blk32 = begin[0] - lm * n_blk32;
    int prev_lm = -1;
    int cur_lpos = -1;
    int cur_visg = 0;
    int cur_sealed_blk_lim = 0;
    int cur_b = 0;
    int cached_phys_blk = -1;
    int cached_tail_slot = 0;
    bfloat128 ksc0 = z_bf, ksc1 = z_bf, vsc0 = z_bf, vsc1 = z_bf;

    #pragma loop_unroll(1)
    for (int wid = begin[0]; wid < lim; ++wid) {
        const int m = m_start + lm;
        if (lm != prev_lm) {
            cur_lpos = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, lpos_t));
            cur_visg = (cur_lpos >= 0) ? ((cur_lpos + 1) >> 2) : 0;
            // All blocks with blk_idx < (cur_lpos >> 7) - 1 are <= (lpos_0 >> 7) - 1 (since V <= 4 << 128)
            // and are invariant-sealed (tail_slot == 0), skipping the scalar col-4 load completely!
            cur_sealed_blk_lim = (cur_lpos >= 256) ? ((cur_lpos >> 7) - 1) : 0;
            cur_b = m / V;
            prev_lm = lm;
        }
        const int k_base = blk32 << 5;
        const int g_base = g_start + (blk32 << 3);
        int valid_lo = 0;
        int valid_hi = 0;

        #pragma loop_unroll(1)
        for (int g = 0; g < 8; ++g) {
            const int gi = g_base + g;
            int gid = -1;
            if (cur_lpos >= 0) {
                if (is_dense != 0) {
                    if (gi < n_groups_cap && (gi << 2) <= cur_lpos) gid = gi;
                } else {
                    if (gi < 512) {
                        int cand = s_i32_ld_g((__global__ int*)gen_addr((int5){gi, m, 0, 0, 0}, sel_gids_t));
                        if (cand >= 0 && cand < cur_visg) gid = cand;
                    }
                }
            }
            int blk_idx = -1;
            int phys_blk = -1;
            if (gid >= 0) {
                blk_idx = gid >> 5;
                if (blk_idx < max_blks) {
                    phys_blk = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_idx, cur_b, 0, 0, 0}, bt_t));
                }
            }

            if (phys_blk >= 0) {
                if (phys_blk != cached_phys_blk) {
                    cached_phys_blk = phys_blk;
                    if (blk_idx < cur_sealed_blk_lim) {
                        cached_tail_slot = 0;
                    } else {
                        const int ts = s_i32_ld_g((__global__ int*)gen_addr((int5){4, phys_blk, 0, 0, 0}, kv_blk_sc));
                        cached_tail_slot = (ts > 0 && ts < num_tail_slots) ? ts : 0;
                    }
                    if (cached_tail_slot == 0) {
                        float64 sc_v = v_f32_ld_tnsr_b((int5){0, phys_blk, 0, 0, 0}, kv_blk_sc);
                        float64 f0 = d_bcast_lane64(sc_v, 0);
                        float64 f1 = d_bcast_lane64(sc_v, 1);
                        float64 f2 = d_bcast_lane64(sc_v, 2);
                        float64 f3 = d_bcast_lane64(sc_v, 3);
                        ksc0 = v_convert_f32_to_bf16_all_b((float128){f0, f0}, SW_RHNE, z_bf, 1, 0);
                        ksc1 = v_convert_f32_to_bf16_all_b((float128){f1, f1}, SW_RHNE, z_bf, 1, 0);
                        vsc0 = v_convert_f32_to_bf16_all_b((float128){f2, f2}, SW_RHNE, z_bf, 1, 0);
                        vsc1 = v_convert_f32_to_bf16_all_b((float128){f3, f3}, SW_RHNE, z_bf, 1, 0);
                    }
                }
                const int tok0_log = gid << 2;
                const int off0 = (gid & 31) << 2;
                const int tok0_phys = (phys_blk << 7) + off0;
                const int ki0 = g << 2;
                const int k_idx0 = k_base + ki0;

                if (tok0_log + 3 <= cur_lpos) {
                    if (cached_tail_slot > 0) {
                        const int ts = cached_tail_slot;
                        #pragma loop_unroll(1)
                        for (int r = 0; r < 4; ++r) {
                            const int o = off0 + r;
                            const int k_idx = k_idx0 + r;
                            bfloat128 kb00 = v_bf16_ld_tnsr_b((int5){0,   0, o, ts, 0}, kv_tail_bf16);
                            bfloat128 kb01 = v_bf16_ld_tnsr_b((int5){128, 0, o, ts, 0}, kv_tail_bf16);
                            bfloat128 kb10 = v_bf16_ld_tnsr_b((int5){256, 0, o, ts, 0}, kv_tail_bf16);
                            bfloat128 kb11 = v_bf16_ld_tnsr_b((int5){384, 0, o, ts, 0}, kv_tail_bf16);
                            bfloat128 vb00 = v_bf16_ld_tnsr_b((int5){0,   1, o, ts, 0}, kv_tail_bf16);
                            bfloat128 vb01 = v_bf16_ld_tnsr_b((int5){128, 1, o, ts, 0}, kv_tail_bf16);
                            bfloat128 vb10 = v_bf16_ld_tnsr_b((int5){256, 1, o, ts, 0}, kv_tail_bf16);
                            bfloat128 vb11 = v_bf16_ld_tnsr_b((int5){384, 1, o, ts, 0}, kv_tail_bf16);
                            v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_k_t, kb00);
                            v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_k_t, kb01);
                            v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_k_t, kb10);
                            v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_k_t, kb11);
                            v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_v_t, vb00);
                            v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_v_t, vb01);
                            v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_v_t, vb10);
                            v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_v_t, vb11);
                        }
                    } else {
                        // Full 4-token sealed FP8 group fast path: 8-deep pipelined HBM bursts for K then V!
                        minifloat256 k00 = v_f8_ld_tnsr_b((int5){0, 0, tok0_phys + 0, 0, 0}, k_cache_fp8);
                        minifloat256 k10 = v_f8_ld_tnsr_b((int5){0, 1, tok0_phys + 0, 0, 0}, k_cache_fp8);
                        minifloat256 k01 = v_f8_ld_tnsr_b((int5){0, 0, tok0_phys + 1, 0, 0}, k_cache_fp8);
                        minifloat256 k11 = v_f8_ld_tnsr_b((int5){0, 1, tok0_phys + 1, 0, 0}, k_cache_fp8);
                        minifloat256 k02 = v_f8_ld_tnsr_b((int5){0, 0, tok0_phys + 2, 0, 0}, k_cache_fp8);
                        minifloat256 k12 = v_f8_ld_tnsr_b((int5){0, 1, tok0_phys + 2, 0, 0}, k_cache_fp8);
                        minifloat256 k03 = v_f8_ld_tnsr_b((int5){0, 0, tok0_phys + 3, 0, 0}, k_cache_fp8);
                        minifloat256 k13 = v_f8_ld_tnsr_b((int5){0, 1, tok0_phys + 3, 0, 0}, k_cache_fp8);

                        minifloat256 v00 = v_f8_ld_tnsr_b((int5){0, 0, tok0_phys + 0, 0, 0}, v_cache_fp8);
                        minifloat256 v10 = v_f8_ld_tnsr_b((int5){0, 1, tok0_phys + 0, 0, 0}, v_cache_fp8);
                        minifloat256 v01 = v_f8_ld_tnsr_b((int5){0, 0, tok0_phys + 1, 0, 0}, v_cache_fp8);
                        minifloat256 v11 = v_f8_ld_tnsr_b((int5){0, 1, tok0_phys + 1, 0, 0}, v_cache_fp8);
                        minifloat256 v02 = v_f8_ld_tnsr_b((int5){0, 0, tok0_phys + 2, 0, 0}, v_cache_fp8);
                        minifloat256 v12 = v_f8_ld_tnsr_b((int5){0, 1, tok0_phys + 2, 0, 0}, v_cache_fp8);
                        minifloat256 v03 = v_f8_ld_tnsr_b((int5){0, 0, tok0_phys + 3, 0, 0}, v_cache_fp8);
                        minifloat256 v13 = v_f8_ld_tnsr_b((int5){0, 1, tok0_phys + 3, 0, 0}, v_cache_fp8);

                        bfloat256 b00 = v_convert_f8_to_bf16_all_b(k00, SW_LINEAR, z_bf2, 1, 0);
                        bfloat256 b10 = v_convert_f8_to_bf16_all_b(k10, SW_LINEAR, z_bf2, 1, 0);
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 0, 0, lm, 0}, s_k_t, v_bf16_mul_b(b00.v1, ksc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 0, 0, lm, 0}, s_k_t, v_bf16_mul_b(b00.v2, ksc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 0, 1, lm, 0}, s_k_t, v_bf16_mul_b(b10.v1, ksc1, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 0, 1, lm, 0}, s_k_t, v_bf16_mul_b(b10.v2, ksc1, 0, z_bf, 1, 0));

                        bfloat256 b01 = v_convert_f8_to_bf16_all_b(k01, SW_LINEAR, z_bf2, 1, 0);
                        bfloat256 b11 = v_convert_f8_to_bf16_all_b(k11, SW_LINEAR, z_bf2, 1, 0);
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 1, 0, lm, 0}, s_k_t, v_bf16_mul_b(b01.v1, ksc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 1, 0, lm, 0}, s_k_t, v_bf16_mul_b(b01.v2, ksc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 1, 1, lm, 0}, s_k_t, v_bf16_mul_b(b11.v1, ksc1, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 1, 1, lm, 0}, s_k_t, v_bf16_mul_b(b11.v2, ksc1, 0, z_bf, 1, 0));

                        bfloat256 b02 = v_convert_f8_to_bf16_all_b(k02, SW_LINEAR, z_bf2, 1, 0);
                        bfloat256 b12 = v_convert_f8_to_bf16_all_b(k12, SW_LINEAR, z_bf2, 1, 0);
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 2, 0, lm, 0}, s_k_t, v_bf16_mul_b(b02.v1, ksc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 2, 0, lm, 0}, s_k_t, v_bf16_mul_b(b02.v2, ksc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 2, 1, lm, 0}, s_k_t, v_bf16_mul_b(b12.v1, ksc1, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 2, 1, lm, 0}, s_k_t, v_bf16_mul_b(b12.v2, ksc1, 0, z_bf, 1, 0));

                        bfloat256 b03 = v_convert_f8_to_bf16_all_b(k03, SW_LINEAR, z_bf2, 1, 0);
                        bfloat256 b13 = v_convert_f8_to_bf16_all_b(k13, SW_LINEAR, z_bf2, 1, 0);
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 3, 0, lm, 0}, s_k_t, v_bf16_mul_b(b03.v1, ksc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 3, 0, lm, 0}, s_k_t, v_bf16_mul_b(b03.v2, ksc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 3, 1, lm, 0}, s_k_t, v_bf16_mul_b(b13.v1, ksc1, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 3, 1, lm, 0}, s_k_t, v_bf16_mul_b(b13.v2, ksc1, 0, z_bf, 1, 0));

                        bfloat256 c00 = v_convert_f8_to_bf16_all_b(v00, SW_LINEAR, z_bf2, 1, 0);
                        bfloat256 c10 = v_convert_f8_to_bf16_all_b(v10, SW_LINEAR, z_bf2, 1, 0);
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 0, 0, lm, 0}, s_v_t, v_bf16_mul_b(c00.v1, vsc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 0, 0, lm, 0}, s_v_t, v_bf16_mul_b(c00.v2, vsc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 0, 1, lm, 0}, s_v_t, v_bf16_mul_b(c10.v1, vsc1, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 0, 1, lm, 0}, s_v_t, v_bf16_mul_b(c10.v2, vsc1, 0, z_bf, 1, 0));

                        bfloat256 c01 = v_convert_f8_to_bf16_all_b(v01, SW_LINEAR, z_bf2, 1, 0);
                        bfloat256 c11 = v_convert_f8_to_bf16_all_b(v11, SW_LINEAR, z_bf2, 1, 0);
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 1, 0, lm, 0}, s_v_t, v_bf16_mul_b(c01.v1, vsc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 1, 0, lm, 0}, s_v_t, v_bf16_mul_b(c01.v2, vsc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 1, 1, lm, 0}, s_v_t, v_bf16_mul_b(c11.v1, vsc1, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 1, 1, lm, 0}, s_v_t, v_bf16_mul_b(c11.v2, vsc1, 0, z_bf, 1, 0));

                        bfloat256 c02 = v_convert_f8_to_bf16_all_b(v02, SW_LINEAR, z_bf2, 1, 0);
                        bfloat256 c12 = v_convert_f8_to_bf16_all_b(v12, SW_LINEAR, z_bf2, 1, 0);
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 2, 0, lm, 0}, s_v_t, v_bf16_mul_b(c02.v1, vsc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 2, 0, lm, 0}, s_v_t, v_bf16_mul_b(c02.v2, vsc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 2, 1, lm, 0}, s_v_t, v_bf16_mul_b(c12.v1, vsc1, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 2, 1, lm, 0}, s_v_t, v_bf16_mul_b(c12.v2, vsc1, 0, z_bf, 1, 0));

                        bfloat256 c03 = v_convert_f8_to_bf16_all_b(v03, SW_LINEAR, z_bf2, 1, 0);
                        bfloat256 c13 = v_convert_f8_to_bf16_all_b(v13, SW_LINEAR, z_bf2, 1, 0);
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 3, 0, lm, 0}, s_v_t, v_bf16_mul_b(c03.v1, vsc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 3, 0, lm, 0}, s_v_t, v_bf16_mul_b(c03.v2, vsc0, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){0,   k_idx0 + 3, 1, lm, 0}, s_v_t, v_bf16_mul_b(c13.v1, vsc1, 0, z_bf, 1, 0));
                        v_bf16_st_tnsr((int5){128, k_idx0 + 3, 1, lm, 0}, s_v_t, v_bf16_mul_b(c13.v2, vsc1, 0, z_bf, 1, 0));
                    }

                    if (ki0 < 16) {
                        valid_lo |= (0xF << ki0);
                    } else {
                        valid_hi |= (0xF << (ki0 - 16));
                    }
                } else {
                    #pragma loop_unroll(1)
                    for (int r = 0; r < 4; ++r) {
                        const int ki = ki0 + r;
                        const int k_idx = k_idx0 + r;
                        if (tok0_log + r <= cur_lpos) {
                            if (cached_tail_slot > 0) {
                                const int o = off0 + r;
                                const int ts = cached_tail_slot;
                                v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_k_t, v_bf16_ld_tnsr_b((int5){0,   0, o, ts, 0}, kv_tail_bf16));
                                v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_k_t, v_bf16_ld_tnsr_b((int5){128, 0, o, ts, 0}, kv_tail_bf16));
                                v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_k_t, v_bf16_ld_tnsr_b((int5){256, 0, o, ts, 0}, kv_tail_bf16));
                                v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_k_t, v_bf16_ld_tnsr_b((int5){384, 0, o, ts, 0}, kv_tail_bf16));
                                v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_v_t, v_bf16_ld_tnsr_b((int5){0,   1, o, ts, 0}, kv_tail_bf16));
                                v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_v_t, v_bf16_ld_tnsr_b((int5){128, 1, o, ts, 0}, kv_tail_bf16));
                                v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_v_t, v_bf16_ld_tnsr_b((int5){256, 1, o, ts, 0}, kv_tail_bf16));
                                v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_v_t, v_bf16_ld_tnsr_b((int5){384, 1, o, ts, 0}, kv_tail_bf16));
                            } else {
                                const int slot = tok0_phys + r;
                                bfloat256 kb0 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){0, 0, slot, 0, 0}, k_cache_fp8), SW_LINEAR, z_bf2, 1, 0);
                                bfloat256 kb1 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){0, 1, slot, 0, 0}, k_cache_fp8), SW_LINEAR, z_bf2, 1, 0);
                                bfloat256 vb0 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){0, 0, slot, 0, 0}, v_cache_fp8), SW_LINEAR, z_bf2, 1, 0);
                                bfloat256 vb1 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){0, 1, slot, 0, 0}, v_cache_fp8), SW_LINEAR, z_bf2, 1, 0);
                                v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_k_t, v_bf16_mul_b(kb0.v1, ksc0, 0, z_bf, 1, 0));
                                v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_k_t, v_bf16_mul_b(kb0.v2, ksc0, 0, z_bf, 1, 0));
                                v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_k_t, v_bf16_mul_b(kb1.v1, ksc1, 0, z_bf, 1, 0));
                                v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_k_t, v_bf16_mul_b(kb1.v2, ksc1, 0, z_bf, 1, 0));
                                v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_v_t, v_bf16_mul_b(vb0.v1, vsc0, 0, z_bf, 1, 0));
                                v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_v_t, v_bf16_mul_b(vb0.v2, vsc0, 0, z_bf, 1, 0));
                                v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_v_t, v_bf16_mul_b(vb1.v1, vsc1, 0, z_bf, 1, 0));
                                v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_v_t, v_bf16_mul_b(vb1.v2, vsc1, 0, z_bf, 1, 0));
                            }
                            if (ki < 16) valid_lo |= (1 << ki);
                            else valid_hi |= (1 << (ki - 16));
                        } else {
                            v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_k_t, z_bf);
                            v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_k_t, z_bf);
                            v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_k_t, z_bf);
                            v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_k_t, z_bf);
                            v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_v_t, z_bf);
                            v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_v_t, z_bf);
                            v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_v_t, z_bf);
                            v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_v_t, z_bf);
                        }
                    }
                }
            } else {
                #pragma loop_unroll(1)
                for (int r = 0; r < 4; ++r) {
                    const int k_idx = k_base + (g << 2) + r;
                    v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_k_t, z_bf);
                    v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_k_t, z_bf);
                    v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_k_t, z_bf);
                    v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_k_t, z_bf);
                    v_bf16_st_tnsr((int5){0,   k_idx, 0, lm, 0}, s_v_t, z_bf);
                    v_bf16_st_tnsr((int5){128, k_idx, 0, lm, 0}, s_v_t, z_bf);
                    v_bf16_st_tnsr((int5){0,   k_idx, 1, lm, 0}, s_v_t, z_bf);
                    v_bf16_st_tnsr((int5){128, k_idx, 1, lm, 0}, s_v_t, z_bf);
                }
            }
        }

        int64 vbits = v_i32_mov_vb((int64)valid_hi, 0, (int64)valid_lo, is_hi, 0);
        bool64 is_val = v_i32_cmp_neq_b(vbits & bit_lo, 0, 0, (bool64){0}, 1, 0);
        float64 mf = v_f32_mov_vb((float64)0.0f, 0, (float64)(-1e30f), is_val, 0);
        bfloat128 mv = v_convert_f32_to_bf16_all_b((float128){mf, mf}, SW_RHNE | SW_LINEAR, z_bf, 1, 0);
        v_bf16_st_tnsr_partial((int5){k_base, lm, 0, 0, 0}, s_mask_t, mv, 31, 0);

        ++blk32;
        if (blk32 == n_blk32) {
            blk32 = 0;
            ++lm;
        }
    }
}
