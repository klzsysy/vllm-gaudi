// SPDX-License-Identifier: Apache-2.0
// 24-TPC Path-1 Lossless BF16 Active-Tail Ring + Per-Block (128-tok) Exact FP8 Main KV Writer for Direct QSA Prefill!
//   - Full 128-tok blocks quantize directly to unified FP8 Main KV [512, num_kv_slots] at exact 1.0/fp8_max
//     and seal kv_blk_sc[4, phys_blk] = 0 (int32 tail_slot = 0).
//   - Partial / chunk-continued open blocks store lossless BF16 into kv_tail_bf16 [512, 2, 128, num_tail_slots]
//     at tail_slot = 1 + (req_tail_id << 1) + (blk_idx & 1), tag kv_blk_sc[4, phys_blk] = tail_slot (until off_hi == 128,
//     at which point col 4 is sealed to 0!), AND write exact 1.0/fp8_max FP8 [0..off_hi) from lossless BF16 prefix
//     + new chunk tokens for the current Prefill step's FP8 MME SDPA (zero FP8->BF16->FP8 cascading rescale error!).
//   - Also seals bt_row[first_blk - 1] from kv_tail_bf16 if a prior Decode turn left it unsealed at exact 128-tok boundary,
//     and strictly filters null block 0 and _PAD_BLOCK_ID ((num_kv_slots >> 7) - 1).
// Grid: [n_touched_blks, 1, 1, 1, 1], num_cores = min(24, n_touched_blks), split_dim = 0.
// NOTE: kv_blk_sc [8, num_blks_p1] MUST be bound with l0cd = true so col 4 s_i32_ld_g/s_i32_st_g is 100% coherent!
// VLM footprint: 0 B, strictly 0 VPU LUTs!
#include "direct_common.h"

static inline float64 qpk_bf128_amax_v(bfloat128 a) {
    float128 mf = v_convert_bf16_to_f32_all_b(a, 0, (float128){0}, 1, 0);
    return v_f32_reduce_nolut_max(v_f32_max_b(mf.v1, mf.v2, 0, mf.v1, 1, 0));
}

static inline void qpk_archive_tail_slot(
    tensor kv_tail_bf16, tensor k_cache_fp8, tensor v_cache_fp8, tensor kv_blk_sc,
    int phys_blk, int tail_slot, float fp8_max, int64 lane_i) {
    const bfloat128 zbf = {0};
    const minifloat256 zf8 = {0};
    const float inv_fmax = 1.0f / fp8_max;
    const bfloat fmax_b = (bfloat)fp8_max;
    const bfloat nfmax_b = (bfloat)(-fp8_max);
    const float64 v_min_sc = (float64)1e-6f;
    const int base_slot = phys_blk << 7;

    bfloat128 ak0 = zbf, ak1 = zbf, av0 = zbf, av1 = zbf;
    #pragma loop_unroll(1)
    for (int o = 0; o < 128; ++o) {
        bfloat128 k0a = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){0,   0, o, tail_slot, 0}, kv_tail_bf16), 0, zbf, 1, 0);
        bfloat128 k0b = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){128, 0, o, tail_slot, 0}, kv_tail_bf16), 0, zbf, 1, 0);
        bfloat128 k1a = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){256, 0, o, tail_slot, 0}, kv_tail_bf16), 0, zbf, 1, 0);
        bfloat128 k1b = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){384, 0, o, tail_slot, 0}, kv_tail_bf16), 0, zbf, 1, 0);
        ak0 = v_bf16_max_b(ak0, v_bf16_max_b(k0a, k0b, 0, zbf, 1, 0), 0, zbf, 1, 0);
        ak1 = v_bf16_max_b(ak1, v_bf16_max_b(k1a, k1b, 0, zbf, 1, 0), 0, zbf, 1, 0);

        bfloat128 v0a = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){0,   1, o, tail_slot, 0}, kv_tail_bf16), 0, zbf, 1, 0);
        bfloat128 v0b = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){128, 1, o, tail_slot, 0}, kv_tail_bf16), 0, zbf, 1, 0);
        bfloat128 v1a = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){256, 1, o, tail_slot, 0}, kv_tail_bf16), 0, zbf, 1, 0);
        bfloat128 v1b = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){384, 1, o, tail_slot, 0}, kv_tail_bf16), 0, zbf, 1, 0);
        av0 = v_bf16_max_b(av0, v_bf16_max_b(v0a, v0b, 0, zbf, 1, 0), 0, zbf, 1, 0);
        av1 = v_bf16_max_b(av1, v_bf16_max_b(v1a, v1b, 0, zbf, 1, 0), 0, zbf, 1, 0);
    }

    float64 am_v = qpk_bf128_amax_v(ak0);
    am_v = v_f32_sel_eq_i32_b(lane_i, 1, qpk_bf128_amax_v(ak1), am_v, 0, am_v, 1, 0);
    am_v = v_f32_sel_eq_i32_b(lane_i, 2, qpk_bf128_amax_v(av0), am_v, 0, am_v, 1, 0);
    am_v = v_f32_sel_eq_i32_b(lane_i, 3, qpk_bf128_amax_v(av1), am_v, 0, am_v, 1, 0);
    float64 sc_v = v_f32_max_b(am_v * (float64)inv_fmax, v_min_sc, 0, v_min_sc, 1, 0);

    const float64 inv_v = d_recip_nolut(sc_v);
    const float64 ik0_f = d_bcast_lane64(inv_v, 0);
    const float64 ik1_f = d_bcast_lane64(inv_v, 1);
    const float64 iv0_f = d_bcast_lane64(inv_v, 2);
    const float64 iv1_f = d_bcast_lane64(inv_v, 3);
    const bfloat128 ik0 = v_convert_f32_to_bf16_all_b((float128){ik0_f, ik0_f}, SW_RHNE, zbf, 1, 0);
    const bfloat128 ik1 = v_convert_f32_to_bf16_all_b((float128){ik1_f, ik1_f}, SW_RHNE, zbf, 1, 0);
    const bfloat128 iv0 = v_convert_f32_to_bf16_all_b((float128){iv0_f, iv0_f}, SW_RHNE, zbf, 1, 0);
    const bfloat128 iv1 = v_convert_f32_to_bf16_all_b((float128){iv1_f, iv1_f}, SW_RHNE, zbf, 1, 0);

    #pragma loop_unroll(1)
    for (int o = 0; o < 128; ++o) {
        const int slot = base_slot + o;
        bfloat128 k0a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0,   0, o, tail_slot, 0}, kv_tail_bf16), ik0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
        bfloat128 k0b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, 0, o, tail_slot, 0}, kv_tail_bf16), ik0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
        bfloat128 k1a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){256, 0, o, tail_slot, 0}, kv_tail_bf16), ik1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
        bfloat128 k1b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){384, 0, o, tail_slot, 0}, kv_tail_bf16), ik1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
        v_f8_st_tnsr((int5){0,   slot, 0, 0, 0}, k_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){k0a, k0b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));
        v_f8_st_tnsr((int5){256, slot, 0, 0, 0}, k_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){k1a, k1b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));

        bfloat128 v0a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0,   1, o, tail_slot, 0}, kv_tail_bf16), iv0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
        bfloat128 v0b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, 1, o, tail_slot, 0}, kv_tail_bf16), iv0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
        bfloat128 v1a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){256, 1, o, tail_slot, 0}, kv_tail_bf16), iv1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
        bfloat128 v1b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){384, 1, o, tail_slot, 0}, kv_tail_bf16), iv1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
        v_f8_st_tnsr((int5){0,   slot, 0, 0, 0}, v_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){v0a, v0b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));
        v_f8_st_tnsr((int5){256, slot, 0, 0, 0}, v_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){v1a, v1b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));
    }

    v_f32_st_tnsr_partial((int5){0, phys_blk, 0, 0, 0}, kv_blk_sc, sc_v, 3, 0);
    s_i32_st_g((__global__ int*)gen_addr((int5){4, phys_blk, 0, 0, 0}, kv_blk_sc), 0);
}

void main(tensor k_rope, tensor qkv_idx, tensor bt_row,
          tensor k_cache_fp8, tensor v_cache_fp8,
          tensor kv_tail_bf16, tensor kv_blk_sc,
          int tok_offset, int tok_len, int lpos_start,
          int max_blks, int num_blks_p1, int num_kv_slots,
          int req_tail_id, int num_tail_slots, int v_col_off, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    if (tok_len < 0) {
        // Seal-only mode (zero D2H syncs): bt_row holds [-tok_len] candidate completed physical block IDs.
        const int n_seal = -tok_len;
        const int slim = (end[0] < n_seal) ? end[0] : n_seal;
        if (begin[0] >= slim) return;
        const int64 lane_s = (int64)read_lane_id_4b_b();
        const int pad_s = (num_kv_slots >> 7) - 1;
        #pragma loop_unroll(1)
        for (int si = begin[0]; si < slim; ++si) {
            if (si >= max_blks) break;
            const int pblk = s_i32_ld_g((__global__ int*)gen_addr((int5){si, 0, 0, 0, 0}, bt_row));
            if (pblk > 0 && pblk < pad_s && pblk < num_blks_p1 && ((pblk << 7) + 127 < num_kv_slots)) {
                const int ts = s_i32_ld_g((__global__ int*)gen_addr((int5){4, pblk, 0, 0, 0}, kv_blk_sc));
                if (ts > 0 && ts < num_tail_slots) {
                    qpk_archive_tail_slot(kv_tail_bf16, k_cache_fp8, v_cache_fp8, kv_blk_sc,
                                          pblk, ts, fp8_max, lane_s);
                }
            }
        }
        return;
    }
    if (tok_len == 0) return;

    const int first_blk = lpos_start >> 7;
    const int last_blk = (lpos_start + tok_len - 1) >> 7;
    const int n_blks = last_blk - first_blk + 1;
    // Prevent cross-core R/W race on kv_tail_bf16 when an odd-block-count continuation (n_blks >= 3)
    // simultaneously completes first_blk (off_lo > 0, reading src_tail) and opens last_blk (off_hi < 128,
    // writing tail_slot) of the SAME block parity ((first_blk & 1) == (last_blk & 1)):
    // exclude bi = n_blks - 1 from non-zero cores and execute it on core 0 (begin[0] == 0) AFTER bi = 0!
    const int same_parity_ends = (n_blks >= 3) && (((first_blk ^ last_blk) & 1) == 0);
    const int eff_n_blks = (same_parity_ends && begin[0] > 0) ? (n_blks - 1) : n_blks;
    const int lim = (end[0] < eff_n_blks) ? end[0] : eff_n_blks;
    if (begin[0] >= lim) return;

    const bfloat128 zbf = {0};
    const bfloat256 zbf2 = {0};
    const minifloat256 zf8 = {0};
    const float inv_fmax = 1.0f / fp8_max;
    const bfloat fmax_b = (bfloat)fp8_max;
    const bfloat nfmax_b = (bfloat)(-fp8_max);
    const int64 lane_i = (int64)read_lane_id_4b_b();
    const float64 v_min_sc = (float64)1e-6f;
    const float64 v_zero = (float64)0.0f;
    const int pad_blk = (num_kv_slots >> 7) - 1;

    // If a multi-turn continuation starts right at a 128-token boundary (lpos_start % 128 == 0, first_blk >= 1)
    // and the preceding Decode turn finished on token 127 without archiving first_blk - 1 yet, seal it now!
    if (begin[0] == 0 && first_blk >= 1 && (first_blk - 1) < max_blks) {
        const int phys_prev = s_i32_ld_g((__global__ int*)gen_addr((int5){first_blk - 1, 0, 0, 0, 0}, bt_row));
        if (phys_prev > 0 && phys_prev < pad_blk && phys_prev < num_blks_p1 &&
            ((phys_prev << 7) + 127 < num_kv_slots)) {
            const int prev_tail = s_i32_ld_g((__global__ int*)gen_addr((int5){4, phys_prev, 0, 0, 0}, kv_blk_sc));
            if (prev_tail > 0 && prev_tail < num_tail_slots) {
                qpk_archive_tail_slot(kv_tail_bf16, k_cache_fp8, v_cache_fp8, kv_blk_sc,
                                      phys_prev, prev_tail, fp8_max, lane_i);
            }
        }
    }

    const int run_deferred_last = (same_parity_ends && begin[0] == 0 && lim < n_blks);
    const int n_iters = (lim - begin[0]) + (run_deferred_last ? 1 : 0);

    #pragma loop_unroll(1)
    for (int it = 0; it < n_iters; ++it) {
        const int bi = (begin[0] + it < lim) ? (begin[0] + it) : (n_blks - 1);
        const int blk_idx = first_blk + bi;
        if (blk_idx < 0 || blk_idx >= max_blks) continue;
        const int phys_blk = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_idx, 0, 0, 0, 0}, bt_row));
        // Strictly filter vLLM null block 0 and _PAD_BLOCK_ID (pad_blk)!
        if (phys_blk <= 0 || phys_blk >= pad_blk || phys_blk >= num_blks_p1) continue;
        const int base_slot = phys_blk << 7;
        if (base_slot + 127 >= num_kv_slots) continue;

        const int blk_pos0 = blk_idx << 7;
        const int p_lo = (lpos_start > blk_pos0) ? lpos_start : blk_pos0;
        const int p_hi = (lpos_start + tok_len < blk_pos0 + 128) ? (lpos_start + tok_len) : (blk_pos0 + 128);
        const int off_lo = p_lo - blk_pos0;
        const int off_hi = p_hi - blk_pos0;
        const int cnt = off_hi - off_lo;
        if (cnt <= 0) continue;
        const int r_lo = tok_offset + (p_lo - lpos_start);

        const int tail_slot = (req_tail_id >= 0) ? (1 + (req_tail_id << 1) + (blk_idx & 1)) : 0;
        const int has_tail = (tail_slot > 0 && tail_slot < num_tail_slots);

        if (off_lo == 0 && off_hi == 128) {
            // Fast path: complete 128-token block -> exact 1.0/fp8_max FP8 Main KV, sealed (col 4 = 0)!
            bfloat128 ak0 = zbf, ak1 = zbf, av0 = zbf, av1 = zbf;
            #pragma loop_unroll(1)
            for (int j = 0; j < 128; ++j) {
                const int r = r_lo + j;
                bfloat128 k0a = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, k_rope), 0, zbf, 1, 0);
                bfloat128 k0b = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, k_rope), 0, zbf, 1, 0);
                bfloat128 k1a = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, k_rope), 0, zbf, 1, 0);
                bfloat128 k1b = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, k_rope), 0, zbf, 1, 0);
                ak0 = v_bf16_max_b(ak0, v_bf16_max_b(k0a, k0b, 0, zbf, 1, 0), 0, zbf, 1, 0);
                ak1 = v_bf16_max_b(ak1, v_bf16_max_b(k1a, k1b, 0, zbf, 1, 0), 0, zbf, 1, 0);

                bfloat128 v0a = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){v_col_off,       r, 0, 0, 0}, qkv_idx), 0, zbf, 1, 0);
                bfloat128 v0b = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){v_col_off + 128, r, 0, 0, 0}, qkv_idx), 0, zbf, 1, 0);
                bfloat128 v1a = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){v_col_off + 256, r, 0, 0, 0}, qkv_idx), 0, zbf, 1, 0);
                bfloat128 v1b = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){v_col_off + 384, r, 0, 0, 0}, qkv_idx), 0, zbf, 1, 0);
                av0 = v_bf16_max_b(av0, v_bf16_max_b(v0a, v0b, 0, zbf, 1, 0), 0, zbf, 1, 0);
                av1 = v_bf16_max_b(av1, v_bf16_max_b(v1a, v1b, 0, zbf, 1, 0), 0, zbf, 1, 0);
            }

            float64 am_v = qpk_bf128_amax_v(ak0);
            am_v = v_f32_sel_eq_i32_b(lane_i, 1, qpk_bf128_amax_v(ak1), am_v, 0, am_v, 1, 0);
            am_v = v_f32_sel_eq_i32_b(lane_i, 2, qpk_bf128_amax_v(av0), am_v, 0, am_v, 1, 0);
            am_v = v_f32_sel_eq_i32_b(lane_i, 3, qpk_bf128_amax_v(av1), am_v, 0, am_v, 1, 0);
            float64 sc_v = v_f32_max_b(am_v * (float64)inv_fmax, v_min_sc, 0, v_min_sc, 1, 0);
            v_f32_st_tnsr_partial((int5){0, phys_blk, 0, 0, 0}, kv_blk_sc, sc_v, 3, 0);
            s_i32_st_g((__global__ int*)gen_addr((int5){4, phys_blk, 0, 0, 0}, kv_blk_sc), 0);

            const float64 inv_v = d_recip_nolut(sc_v);
            const float64 ik0_f = d_bcast_lane64(inv_v, 0);
            const float64 ik1_f = d_bcast_lane64(inv_v, 1);
            const float64 iv0_f = d_bcast_lane64(inv_v, 2);
            const float64 iv1_f = d_bcast_lane64(inv_v, 3);
            const bfloat128 ik0 = v_convert_f32_to_bf16_all_b((float128){ik0_f, ik0_f}, SW_RHNE, zbf, 1, 0);
            const bfloat128 ik1 = v_convert_f32_to_bf16_all_b((float128){ik1_f, ik1_f}, SW_RHNE, zbf, 1, 0);
            const bfloat128 iv0 = v_convert_f32_to_bf16_all_b((float128){iv0_f, iv0_f}, SW_RHNE, zbf, 1, 0);
            const bfloat128 iv1 = v_convert_f32_to_bf16_all_b((float128){iv1_f, iv1_f}, SW_RHNE, zbf, 1, 0);

            #pragma loop_unroll(1)
            for (int j = 0; j < 128; ++j) {
                const int r = r_lo + j;
                const int slot = base_slot + j;
                bfloat128 k0a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, k_rope), ik0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
                bfloat128 k0b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, k_rope), ik0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
                bfloat128 k1a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, k_rope), ik1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
                bfloat128 k1b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, k_rope), ik1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
                v_f8_st_tnsr((int5){0,   slot, 0, 0, 0}, k_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){k0a, k0b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));
                v_f8_st_tnsr((int5){256, slot, 0, 0, 0}, k_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){k1a, k1b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));

                bfloat128 v0a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){v_col_off,       r, 0, 0, 0}, qkv_idx), iv0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
                bfloat128 v0b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){v_col_off + 128, r, 0, 0, 0}, qkv_idx), iv0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
                bfloat128 v1a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){v_col_off + 256, r, 0, 0, 0}, qkv_idx), iv1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
                bfloat128 v1b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){v_col_off + 384, r, 0, 0, 0}, qkv_idx), iv1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
                v_f8_st_tnsr((int5){0,   slot, 0, 0, 0}, v_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){v0a, v0b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));
                v_f8_st_tnsr((int5){256, slot, 0, 0, 0}, v_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){v1a, v1b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));
            }
            continue;
        }

        // Partial / continuation block (off_lo > 0 or off_hi < 128):
        int src_tail = 0;
        bfloat128 old_ksc0 = zbf, old_ksc1 = zbf, old_vsc0 = zbf, old_vsc1 = zbf;
        if (off_lo > 0) {
            const int old_ts = s_i32_ld_g((__global__ int*)gen_addr((int5){4, phys_blk, 0, 0, 0}, kv_blk_sc));
            if (old_ts > 0 && old_ts < num_tail_slots) {
                src_tail = old_ts;
            } else {
                float64 old_sc_v = v_f32_ld_tnsr_b((int5){0, phys_blk, 0, 0, 0}, kv_blk_sc, SW_L0CS);
                old_sc_v = v_f32_sel_leq_f32_b(old_sc_v, v_zero, (float64)1.0f, old_sc_v, 0, old_sc_v, 1, 0);
                const float64 ok0 = d_bcast_lane64(old_sc_v, 0);
                const float64 ok1 = d_bcast_lane64(old_sc_v, 1);
                const float64 ov0 = d_bcast_lane64(old_sc_v, 2);
                const float64 ov1 = d_bcast_lane64(old_sc_v, 3);
                old_ksc0 = v_convert_f32_to_bf16_all_b((float128){ok0, ok0}, SW_RHNE, zbf, 1, 0);
                old_ksc1 = v_convert_f32_to_bf16_all_b((float128){ok1, ok1}, SW_RHNE, zbf, 1, 0);
                old_vsc0 = v_convert_f32_to_bf16_all_b((float128){ov0, ov0}, SW_RHNE, zbf, 1, 0);
                old_vsc1 = v_convert_f32_to_bf16_all_b((float128){ov1, ov1}, SW_RHNE, zbf, 1, 0);
            }
        }

        bfloat128 ak0 = zbf, ak1 = zbf, av0 = zbf, av1 = zbf;
        // 1. Prefix [0 .. off_lo) written in a previous kernel launch (lossless BF16 when src_tail > 0)
        #pragma loop_unroll(1)
        for (int o = 0; o < off_lo; ++o) {
            bfloat128 k0a, k0b, k1a, k1b, v0a, v0b, v1a, v1b;
            if (src_tail > 0) {
                k0a = v_bf16_ld_tnsr_b((int5){0,   0, o, src_tail, 0}, kv_tail_bf16);
                k0b = v_bf16_ld_tnsr_b((int5){128, 0, o, src_tail, 0}, kv_tail_bf16);
                k1a = v_bf16_ld_tnsr_b((int5){256, 0, o, src_tail, 0}, kv_tail_bf16);
                k1b = v_bf16_ld_tnsr_b((int5){384, 0, o, src_tail, 0}, kv_tail_bf16);
                v0a = v_bf16_ld_tnsr_b((int5){0,   1, o, src_tail, 0}, kv_tail_bf16);
                v0b = v_bf16_ld_tnsr_b((int5){128, 1, o, src_tail, 0}, kv_tail_bf16);
                v1a = v_bf16_ld_tnsr_b((int5){256, 1, o, src_tail, 0}, kv_tail_bf16);
                v1b = v_bf16_ld_tnsr_b((int5){384, 1, o, src_tail, 0}, kv_tail_bf16);
            } else {
                const int slot = base_slot + o;
                bfloat256 bk0 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){0,   slot, 0, 0, 0}, k_cache_fp8, SW_L0CS, zf8, 1, 0), SW_LINEAR, zbf2, 1, 0);
                bfloat256 bk1 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){256, slot, 0, 0, 0}, k_cache_fp8, SW_L0CS, zf8, 1, 0), SW_LINEAR, zbf2, 1, 0);
                bfloat256 bv0 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){0,   slot, 0, 0, 0}, v_cache_fp8, SW_L0CS, zf8, 1, 0), SW_LINEAR, zbf2, 1, 0);
                bfloat256 bv1 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){256, slot, 0, 0, 0}, v_cache_fp8, SW_L0CS, zf8, 1, 0), SW_LINEAR, zbf2, 1, 0);
                k0a = v_bf16_mul_b(bk0.v1, old_ksc0, 0, zbf, 1, 0);
                k0b = v_bf16_mul_b(bk0.v2, old_ksc0, 0, zbf, 1, 0);
                k1a = v_bf16_mul_b(bk1.v1, old_ksc1, 0, zbf, 1, 0);
                k1b = v_bf16_mul_b(bk1.v2, old_ksc1, 0, zbf, 1, 0);
                v0a = v_bf16_mul_b(bv0.v1, old_vsc0, 0, zbf, 1, 0);
                v0b = v_bf16_mul_b(bv0.v2, old_vsc0, 0, zbf, 1, 0);
                v1a = v_bf16_mul_b(bv1.v1, old_vsc1, 0, zbf, 1, 0);
                v1b = v_bf16_mul_b(bv1.v2, old_vsc1, 0, zbf, 1, 0);
            }
            if (off_hi < 128 && has_tail && src_tail != tail_slot) {
                v_bf16_st_tnsr((int5){0,   0, o, tail_slot, 0}, kv_tail_bf16, k0a);
                v_bf16_st_tnsr((int5){128, 0, o, tail_slot, 0}, kv_tail_bf16, k0b);
                v_bf16_st_tnsr((int5){256, 0, o, tail_slot, 0}, kv_tail_bf16, k1a);
                v_bf16_st_tnsr((int5){384, 0, o, tail_slot, 0}, kv_tail_bf16, k1b);
                v_bf16_st_tnsr((int5){0,   1, o, tail_slot, 0}, kv_tail_bf16, v0a);
                v_bf16_st_tnsr((int5){128, 1, o, tail_slot, 0}, kv_tail_bf16, v0b);
                v_bf16_st_tnsr((int5){256, 1, o, tail_slot, 0}, kv_tail_bf16, v1a);
                v_bf16_st_tnsr((int5){384, 1, o, tail_slot, 0}, kv_tail_bf16, v1b);
            }
            ak0 = v_bf16_max_b(ak0, v_bf16_max_b(v_bf16_abs_b(k0a, 0, zbf, 1, 0), v_bf16_abs_b(k0b, 0, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
            ak1 = v_bf16_max_b(ak1, v_bf16_max_b(v_bf16_abs_b(k1a, 0, zbf, 1, 0), v_bf16_abs_b(k1b, 0, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
            av0 = v_bf16_max_b(av0, v_bf16_max_b(v_bf16_abs_b(v0a, 0, zbf, 1, 0), v_bf16_abs_b(v0b, 0, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
            av1 = v_bf16_max_b(av1, v_bf16_max_b(v_bf16_abs_b(v1a, 0, zbf, 1, 0), v_bf16_abs_b(v1b, 0, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
        }

        // 2. New tokens [off_lo .. off_hi): accumulate amax AND save lossless BF16 when block remains open!
        #pragma loop_unroll(1)
        for (int j = 0; j < cnt; ++j) {
            const int r = r_lo + j;
            const int o = off_lo + j;
            bfloat128 k0a = v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, k_rope);
            bfloat128 k0b = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, k_rope);
            bfloat128 k1a = v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, k_rope);
            bfloat128 k1b = v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, k_rope);
            bfloat128 v0a = v_bf16_ld_tnsr_b((int5){v_col_off,       r, 0, 0, 0}, qkv_idx);
            bfloat128 v0b = v_bf16_ld_tnsr_b((int5){v_col_off + 128, r, 0, 0, 0}, qkv_idx);
            bfloat128 v1a = v_bf16_ld_tnsr_b((int5){v_col_off + 256, r, 0, 0, 0}, qkv_idx);
            bfloat128 v1b = v_bf16_ld_tnsr_b((int5){v_col_off + 384, r, 0, 0, 0}, qkv_idx);

            if (off_hi < 128 && has_tail) {
                v_bf16_st_tnsr((int5){0,   0, o, tail_slot, 0}, kv_tail_bf16, k0a);
                v_bf16_st_tnsr((int5){128, 0, o, tail_slot, 0}, kv_tail_bf16, k0b);
                v_bf16_st_tnsr((int5){256, 0, o, tail_slot, 0}, kv_tail_bf16, k1a);
                v_bf16_st_tnsr((int5){384, 0, o, tail_slot, 0}, kv_tail_bf16, k1b);
                v_bf16_st_tnsr((int5){0,   1, o, tail_slot, 0}, kv_tail_bf16, v0a);
                v_bf16_st_tnsr((int5){128, 1, o, tail_slot, 0}, kv_tail_bf16, v0b);
                v_bf16_st_tnsr((int5){256, 1, o, tail_slot, 0}, kv_tail_bf16, v1a);
                v_bf16_st_tnsr((int5){384, 1, o, tail_slot, 0}, kv_tail_bf16, v1b);
            }
            ak0 = v_bf16_max_b(ak0, v_bf16_max_b(v_bf16_abs_b(k0a, 0, zbf, 1, 0), v_bf16_abs_b(k0b, 0, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
            ak1 = v_bf16_max_b(ak1, v_bf16_max_b(v_bf16_abs_b(k1a, 0, zbf, 1, 0), v_bf16_abs_b(k1b, 0, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
            av0 = v_bf16_max_b(av0, v_bf16_max_b(v_bf16_abs_b(v0a, 0, zbf, 1, 0), v_bf16_abs_b(v0b, 0, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
            av1 = v_bf16_max_b(av1, v_bf16_max_b(v_bf16_abs_b(v1a, 0, zbf, 1, 0), v_bf16_abs_b(v1b, 0, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
        }

        float64 am_v = qpk_bf128_amax_v(ak0);
        am_v = v_f32_sel_eq_i32_b(lane_i, 1, qpk_bf128_amax_v(ak1), am_v, 0, am_v, 1, 0);
        am_v = v_f32_sel_eq_i32_b(lane_i, 2, qpk_bf128_amax_v(av0), am_v, 0, am_v, 1, 0);
        am_v = v_f32_sel_eq_i32_b(lane_i, 3, qpk_bf128_amax_v(av1), am_v, 0, am_v, 1, 0);

        const float sc_mult = (off_hi == 128 || has_tail) ? inv_fmax : (1.5f * inv_fmax);
        float64 sc_v = v_f32_max_b(am_v * (float64)sc_mult, v_min_sc, 0, v_min_sc, 1, 0);
        const int out_tail = (off_hi < 128 && has_tail) ? tail_slot : 0;
        v_f32_st_tnsr_partial((int5){0, phys_blk, 0, 0, 0}, kv_blk_sc, sc_v, 3, 0);
        s_i32_st_g((__global__ int*)gen_addr((int5){4, phys_blk, 0, 0, 0}, kv_blk_sc), out_tail);

        const float64 inv_v = d_recip_nolut(sc_v);
        const float64 ik0_f = d_bcast_lane64(inv_v, 0);
        const float64 ik1_f = d_bcast_lane64(inv_v, 1);
        const float64 iv0_f = d_bcast_lane64(inv_v, 2);
        const float64 iv1_f = d_bcast_lane64(inv_v, 3);
        const bfloat128 ik0 = v_convert_f32_to_bf16_all_b((float128){ik0_f, ik0_f}, SW_RHNE, zbf, 1, 0);
        const bfloat128 ik1 = v_convert_f32_to_bf16_all_b((float128){ik1_f, ik1_f}, SW_RHNE, zbf, 1, 0);
        const bfloat128 iv0 = v_convert_f32_to_bf16_all_b((float128){iv0_f, iv0_f}, SW_RHNE, zbf, 1, 0);
        const bfloat128 iv1 = v_convert_f32_to_bf16_all_b((float128){iv1_f, iv1_f}, SW_RHNE, zbf, 1, 0);

        // 3. Quantize [0 .. off_lo) from lossless src_tail (or dequanted fallback) + [off_lo .. off_hi) from k_rope/qkv_idx!
        #pragma loop_unroll(1)
        for (int o = 0; o < off_lo; ++o) {
            const int slot = base_slot + o;
            bfloat128 k0a, k0b, k1a, k1b, v0a, v0b, v1a, v1b;
            if (src_tail > 0) {
                k0a = v_bf16_ld_tnsr_b((int5){0,   0, o, src_tail, 0}, kv_tail_bf16);
                k0b = v_bf16_ld_tnsr_b((int5){128, 0, o, src_tail, 0}, kv_tail_bf16);
                k1a = v_bf16_ld_tnsr_b((int5){256, 0, o, src_tail, 0}, kv_tail_bf16);
                k1b = v_bf16_ld_tnsr_b((int5){384, 0, o, src_tail, 0}, kv_tail_bf16);
                v0a = v_bf16_ld_tnsr_b((int5){0,   1, o, src_tail, 0}, kv_tail_bf16);
                v0b = v_bf16_ld_tnsr_b((int5){128, 1, o, src_tail, 0}, kv_tail_bf16);
                v1a = v_bf16_ld_tnsr_b((int5){256, 1, o, src_tail, 0}, kv_tail_bf16);
                v1b = v_bf16_ld_tnsr_b((int5){384, 1, o, src_tail, 0}, kv_tail_bf16);
            } else {
                bfloat256 bk0 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){0,   slot, 0, 0, 0}, k_cache_fp8, SW_L0CS, zf8, 1, 0), SW_LINEAR, zbf2, 1, 0);
                bfloat256 bk1 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){256, slot, 0, 0, 0}, k_cache_fp8, SW_L0CS, zf8, 1, 0), SW_LINEAR, zbf2, 1, 0);
                bfloat256 bv0 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){0,   slot, 0, 0, 0}, v_cache_fp8, SW_L0CS, zf8, 1, 0), SW_LINEAR, zbf2, 1, 0);
                bfloat256 bv1 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b((int5){256, slot, 0, 0, 0}, v_cache_fp8, SW_L0CS, zf8, 1, 0), SW_LINEAR, zbf2, 1, 0);
                k0a = v_bf16_mul_b(bk0.v1, old_ksc0, 0, zbf, 1, 0);
                k0b = v_bf16_mul_b(bk0.v2, old_ksc0, 0, zbf, 1, 0);
                k1a = v_bf16_mul_b(bk1.v1, old_ksc1, 0, zbf, 1, 0);
                k1b = v_bf16_mul_b(bk1.v2, old_ksc1, 0, zbf, 1, 0);
                v0a = v_bf16_mul_b(bv0.v1, old_vsc0, 0, zbf, 1, 0);
                v0b = v_bf16_mul_b(bv0.v2, old_vsc0, 0, zbf, 1, 0);
                v1a = v_bf16_mul_b(bv1.v1, old_vsc1, 0, zbf, 1, 0);
                v1b = v_bf16_mul_b(bv1.v2, old_vsc1, 0, zbf, 1, 0);
            }
            k0a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(k0a, ik0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            k0b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(k0b, ik0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            k1a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(k1a, ik1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            k1b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(k1b, ik1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            v_f8_st_tnsr((int5){0,   slot, 0, 0, 0}, k_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){k0a, k0b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));
            v_f8_st_tnsr((int5){256, slot, 0, 0, 0}, k_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){k1a, k1b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));

            v0a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v0a, iv0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            v0b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v0b, iv0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            v1a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v1a, iv1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            v1b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v1b, iv1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            v_f8_st_tnsr((int5){0,   slot, 0, 0, 0}, v_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){v0a, v0b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));
            v_f8_st_tnsr((int5){256, slot, 0, 0, 0}, v_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){v1a, v1b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));
        }

        #pragma loop_unroll(1)
        for (int j = 0; j < cnt; ++j) {
            const int r = r_lo + j;
            const int slot = base_slot + off_lo + j;
            bfloat128 k0a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, k_rope), ik0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            bfloat128 k0b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, k_rope), ik0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            bfloat128 k1a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, k_rope), ik1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            bfloat128 k1b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, k_rope), ik1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            v_f8_st_tnsr((int5){0,   slot, 0, 0, 0}, k_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){k0a, k0b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));
            v_f8_st_tnsr((int5){256, slot, 0, 0, 0}, k_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){k1a, k1b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));

            bfloat128 v0a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){v_col_off,       r, 0, 0, 0}, qkv_idx), iv0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            bfloat128 v0b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){v_col_off + 128, r, 0, 0, 0}, qkv_idx), iv0, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            bfloat128 v1a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){v_col_off + 256, r, 0, 0, 0}, qkv_idx), iv1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            bfloat128 v1b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){v_col_off + 384, r, 0, 0, 0}, qkv_idx), iv1, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
            v_f8_st_tnsr((int5){0,   slot, 0, 0, 0}, v_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){v0a, v0b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));
            v_f8_st_tnsr((int5){256, slot, 0, 0, 0}, v_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){v1a, v1b}, SW_RHNE | SW_LINEAR, zf8, 1, 0));
        }
    }
}
