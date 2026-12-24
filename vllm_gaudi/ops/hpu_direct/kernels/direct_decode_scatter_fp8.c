// SPDX-License-Identifier: Apache-2.0
// Fused 24-TPC Path-1 Lossless BF16 Active-Tail Scatter + Boundary-Only Exact FP8 Archival
// + 4-Head Interleaved Idx Q GemmaRMSNorm+mRoPE + Idx K Slice for Direct Decode!
//   - Replaces k_mrope_kv_ (mode 1) + SOF + k_mrope_kv_fp8_ with ONE 24-core launch (grid = [M, 1, 1, 1, 1])!
//   - Eliminates 100% of unconditional dsf_rescale_all HBM RMW loops on 99.2% of Decode steps:
//     open tail blocks are written losslessly in BF16 to kv_tail_bf16 [512, 2, 128, num_tail_slots]
//     at collision-free tail_slot = 1 + (req_tail_id << 1) + ((lpos >> 7) & 1), tagged in col 4 of kv_blk_sc.
//   - Once per 128 committed tokens (when is_commit_step != 0 && v == 0 && lpos >= 128 and the previous
//     committed block still has col 4 > 0), archives all 128 BF16 tokens of prev_blk into unified FP8 Main KV
//     at exact 1.0/fp8_max per-block per-head scale and seals col 4 = 0!
//   - Strictly filters vLLM null block 0 and _PAD_BLOCK_ID ((num_kv_slots >> 7) - 1) across padded batch rows.
//   - Uses 14 tensors (<= -max-tensors 16), 0 B VLM, strictly 0 VPU LUTs!
// NOTE: kv_blk_sc [8, num_blks_p1] and req_tail_i32 [B] MUST be bound with l0cd = true!
#include "direct_common.h"

static inline float64 dsf_bf128_amax_v(bfloat128 a) {
    float128 mf = v_convert_bf16_to_f32_all_b(a, 0, (float128){0}, 1, 0);
    return v_f32_reduce_nolut_max(v_f32_max_b(mf.v1, mf.v2, 0, mf.v1, 1, 0));
}

static inline void dsf_archive_tail_slot(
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

    float64 am_v = dsf_bf128_amax_v(ak0);
    am_v = v_f32_sel_eq_i32_b(lane_i, 1, dsf_bf128_amax_v(ak1), am_v, 0, am_v, 1, 0);
    am_v = v_f32_sel_eq_i32_b(lane_i, 2, dsf_bf128_amax_v(av0), am_v, 0, am_v, 1, 0);
    am_v = v_f32_sel_eq_i32_b(lane_i, 3, dsf_bf128_amax_v(av1), am_v, 0, am_v, 1, 0);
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

void main(tensor qsa_bt_i32, tensor req_tail_i32,
          tensor cs_out_f32, tensor lpos_i32,
          tensor k_rope_bf16, tensor qkv_idx_bf16, tensor slot_map_i32,
          tensor idx_qn_w_bf16,
          tensor k_cache_fp8, tensor v_cache_fp8,
          tensor kv_tail_bf16, tensor kv_blk_sc,
          tensor idx_q_out_bf16, tensor idx_k_out_bf16,
          int B, int V, int M, int max_blks,
          int num_blks_p1, int num_kv_slots, int num_tail_slots,
          int is_commit_step, float eps, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < M) ? end[0] : M;
    if (begin[0] >= lim) return;

    const bfloat128 z_bf = {0};
    const minifloat256 z_f8 = {0};
    const int64 lane_i = (int64)read_lane_id_4b_b();
    const float64 v_inv_128 = (float64)(1.0f / 128.0f);
    const float64 v_eps = (float64)eps;
    const float64 w_lo = d_ld_bf16_linear_f32((int5){0,  0, 0, 0, 0}, idx_qn_w_bf16) + (float64)1.0f;
    const float64 w_hi = d_ld_bf16_linear_f32((int5){64, 0, 0, 0, 0}, idx_qn_w_bf16) + (float64)1.0f;
    const uint64 lid = as_uint64(lane_i);
    const uint64 l8 = lid & 7u;
    const uint64 grp = (lid & 8u) << 2;
    const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
    const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);
    const int pad_blk = (num_kv_slots >> 7) - 1;

    #pragma loop_unroll(1)
    for (int m = begin[0]; m < lim; ++m) {
        // 1. Idx K slice + 4-Head Interleaved Idx Q GemmaRMSNorm + mRoPE
        bfloat128 ik = v_bf16_ld_tnsr_b((int5){9728, m, 0, 0, 0}, qkv_idx_bf16);
        v_bf16_st_tnsr((int5){0, m, 0, 0, 0}, idx_k_out_bf16, ik);

        bfloat128 iq0 = v_bf16_ld_tnsr_b((int5){9216,       m, 0, 0, 0}, qkv_idx_bf16);
        bfloat128 iq1 = v_bf16_ld_tnsr_b((int5){9216 + 128, m, 0, 0, 0}, qkv_idx_bf16);
        bfloat128 iq2 = v_bf16_ld_tnsr_b((int5){9216 + 256, m, 0, 0, 0}, qkv_idx_bf16);
        bfloat128 iq3 = v_bf16_ld_tnsr_b((int5){9216 + 384, m, 0, 0, 0}, qkv_idx_bf16);
        float128 s0f = v_bf16_mac_acc32_b(iq0, iq0, (float128){0}, 0, 1, 0);
        float128 s1f = v_bf16_mac_acc32_b(iq1, iq1, (float128){0}, 0, 1, 0);
        float128 s2f = v_bf16_mac_acc32_b(iq2, iq2, (float128){0}, 0, 1, 0);
        float128 s3f = v_bf16_mac_acc32_b(iq3, iq3, (float128){0}, 0, 1, 0);
        float64 ss0 = s0f.v1 + s0f.v2, ss1 = s1f.v1 + s1f.v2;
        float64 ss2 = s2f.v1 + s2f.v2, ss3 = s3f.v1 + s3f.v2;
        D_SUM64_X4(ss0, ss1, ss2, ss3, ms8, ms4, ms2, ms1);
        ss0 = v_f32_mac_b(ss0, v_inv_128, v_eps, 0, 1, 0);
        ss1 = v_f32_mac_b(ss1, v_inv_128, v_eps, 0, 1, 0);
        ss2 = v_f32_mac_b(ss2, v_inv_128, v_eps, 0, 1, 0);
        ss3 = v_f32_mac_b(ss3, v_inv_128, v_eps, 0, 1, 0);
        float64 rs0, rs1, rs2, rs3;
        D_RSQRT_FAST_X4(ss0, ss1, ss2, ss3, rs0, rs1, rs2, rs3);

        float64 cos64 = v_f32_ld_tnsr_b((int5){0,  m, 0, 0, 0}, cs_out_f32);
        float64 sin64 = v_f32_ld_tnsr_b((int5){64, m, 0, 0, 0}, cs_out_f32);
        #define DSF_EMIT_IQ(HI_, RS_) do { \
            const int c0 = 9216 + ((HI_) << 7); \
            float64 q0 = d_ld_bf16_linear_f32((int5){c0,      m, 0, 0, 0}, qkv_idx_bf16); \
            float64 q1 = d_ld_bf16_linear_f32((int5){c0 + 64, m, 0, 0, 0}, qkv_idx_bf16); \
            float64 n0 = q0 * (RS_) * w_lo; \
            float64 n1 = q1 * (RS_) * w_hi; \
            float64 n0_swap = v_f32_mov_dual_group_all_b(n0, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
            float64 rot0 = v_f32_mac_b(n0_swap, sin64, n0 * cos64, 0, 1, 0); \
            bfloat128 ob = v_convert_f32_to_bf16_all_b((float128){rot0, n1}, SW_RHNE | SW_LINEAR, z_bf, 1, 0); \
            v_bf16_st_tnsr((int5){0, (HI_), m, 0, 0}, idx_q_out_bf16, ob); \
        } while (0)
        DSF_EMIT_IQ(0, rs0);
        DSF_EMIT_IQ(1, rs1);
        DSF_EMIT_IQ(2, rs2);
        DSF_EMIT_IQ(3, rs3);
        #undef DSF_EMIT_IQ

        // 2. Lossless BF16 Active-Tail Scatter + Boundary-Only Committed Block FP8 Archival!
        const int b = m / V;
        const int v = m - b * V;
        if (b >= B) continue;
        const int lpos = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, lpos_i32));
        const int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, slot_map_i32));
        const int req_tid = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, req_tail_i32));

        // Commit-point archival: v == 0 in Target (and MTP Step 0) is strictly committed, so all 128 tokens
        // of prev_col = (lpos >> 7) - 1 were written & committed in prior steps (zero speculative rollback risk!).
        if (is_commit_step != 0 && v == 0 && lpos >= 128) {
            const int prev_col = (lpos >> 7) - 1;
            if (prev_col >= 0 && prev_col < max_blks) {
                const int phys_prev = s_i32_ld_g((__global__ int*)gen_addr((int5){prev_col, b, 0, 0, 0}, qsa_bt_i32));
                if (phys_prev > 0 && phys_prev < pad_blk && phys_prev < num_blks_p1 &&
                    ((phys_prev << 7) + 127 < num_kv_slots)) {
                    const int prev_tail = s_i32_ld_g((__global__ int*)gen_addr((int5){4, phys_prev, 0, 0, 0}, kv_blk_sc));
                    if (prev_tail > 0 && prev_tail < num_tail_slots) {
                        dsf_archive_tail_slot(kv_tail_bf16, k_cache_fp8, v_cache_fp8, kv_blk_sc,
                                              phys_prev, prev_tail, fp8_max, lane_i);
                    }
                }
            }
        }

        // Strictly filter invalid/OOB tokens, vLLM null block 0, and _PAD_BLOCK_ID (pad_blk)!
        if (lpos < 0 || slot < 128 || slot >= num_kv_slots) continue;
        const int phys_blk = slot >> 7;
        if (phys_blk <= 0 || phys_blk >= pad_blk || phys_blk >= num_blks_p1) continue;
        const int off = slot & 127;
        const int blk_col = lpos >> 7;
        const int tail_slot = (req_tid >= 0) ? (1 + (req_tid << 1) + (blk_col & 1)) : 0;

        bfloat128 k0 = v_bf16_ld_tnsr_b((int5){0,   m, 0, 0, 0}, k_rope_bf16);
        bfloat128 k1 = v_bf16_ld_tnsr_b((int5){128, m, 0, 0, 0}, k_rope_bf16);
        bfloat128 k2 = v_bf16_ld_tnsr_b((int5){256, m, 0, 0, 0}, k_rope_bf16);
        bfloat128 k3 = v_bf16_ld_tnsr_b((int5){384, m, 0, 0, 0}, k_rope_bf16);
        bfloat128 v0 = v_bf16_ld_tnsr_b((int5){8704,       m, 0, 0, 0}, qkv_idx_bf16);
        bfloat128 v1 = v_bf16_ld_tnsr_b((int5){8704 + 128, m, 0, 0, 0}, qkv_idx_bf16);
        bfloat128 v2 = v_bf16_ld_tnsr_b((int5){8704 + 256, m, 0, 0, 0}, qkv_idx_bf16);
        bfloat128 v3 = v_bf16_ld_tnsr_b((int5){8704 + 384, m, 0, 0, 0}, qkv_idx_bf16);

        if (tail_slot > 0 && tail_slot < num_tail_slots) {
            v_bf16_st_tnsr((int5){0,   0, off, tail_slot, 0}, kv_tail_bf16, k0);
            v_bf16_st_tnsr((int5){128, 0, off, tail_slot, 0}, kv_tail_bf16, k1);
            v_bf16_st_tnsr((int5){256, 0, off, tail_slot, 0}, kv_tail_bf16, k2);
            v_bf16_st_tnsr((int5){384, 0, off, tail_slot, 0}, kv_tail_bf16, k3);
            v_bf16_st_tnsr((int5){0,   1, off, tail_slot, 0}, kv_tail_bf16, v0);
            v_bf16_st_tnsr((int5){128, 1, off, tail_slot, 0}, kv_tail_bf16, v1);
            v_bf16_st_tnsr((int5){256, 1, off, tail_slot, 0}, kv_tail_bf16, v2);
            v_bf16_st_tnsr((int5){384, 1, off, tail_slot, 0}, kv_tail_bf16, v3);
            // At most ONE work item per (b, phys_blk) executes col 4 tag write (v == 0 or off == 0)!
            if (off == 0 || v == 0) {
                s_i32_st_g((__global__ int*)gen_addr((int5){4, phys_blk, 0, 0, 0}, kv_blk_sc), tail_slot);
            }
        } else {
            // Defensive direct-FP8 fallback only when req_tail_id is unset (< 0) or num_tail_slots == 0
            const float inv_fmax = 1.0f / fp8_max;
            const bfloat fmax_b = (bfloat)fp8_max;
            const bfloat nfmax_b = (bfloat)(-fp8_max);
            float64 sc_v = v_f32_ld_tnsr_b((int5){0, phys_blk, 0, 0, 0}, kv_blk_sc, SW_L0CS);
            if (off == 0) {
                float64 am0 = dsf_bf128_amax_v(v_bf16_max_b(v_bf16_abs_b(k0, 0, z_bf, 1, 0), v_bf16_abs_b(k1, 0, z_bf, 1, 0), 0, z_bf, 1, 0));
                float64 am1 = dsf_bf128_amax_v(v_bf16_max_b(v_bf16_abs_b(k2, 0, z_bf, 1, 0), v_bf16_abs_b(k3, 0, z_bf, 1, 0), 0, z_bf, 1, 0));
                float64 am2 = dsf_bf128_amax_v(v_bf16_max_b(v_bf16_abs_b(v0, 0, z_bf, 1, 0), v_bf16_abs_b(v1, 0, z_bf, 1, 0), 0, z_bf, 1, 0));
                float64 am3 = dsf_bf128_amax_v(v_bf16_max_b(v_bf16_abs_b(v2, 0, z_bf, 1, 0), v_bf16_abs_b(v3, 0, z_bf, 1, 0), 0, z_bf, 1, 0));
                float64 am_v = am0;
                am_v = v_f32_sel_eq_i32_b(lane_i, 1, am1, am_v, 0, am_v, 1, 0);
                am_v = v_f32_sel_eq_i32_b(lane_i, 2, am2, am_v, 0, am_v, 1, 0);
                am_v = v_f32_sel_eq_i32_b(lane_i, 3, am3, am_v, 0, am_v, 1, 0);
                sc_v = v_f32_max_b(am_v * (float64)(2.0f * inv_fmax), (float64)1e-6f, 0, (float64)1e-6f, 1, 0);
                v_f32_st_tnsr_partial((int5){0, phys_blk, 0, 0, 0}, kv_blk_sc, sc_v, 3, 0);
                s_i32_st_g((__global__ int*)gen_addr((int5){4, phys_blk, 0, 0, 0}, kv_blk_sc), 0);
            }
            sc_v = v_f32_max_b(sc_v, (float64)1e-6f, 0, (float64)1e-6f, 1, 0);
            const float64 inv_v = d_recip_nolut(sc_v);
            const float64 ik0_f = d_bcast_lane64(inv_v, 0);
            const float64 ik1_f = d_bcast_lane64(inv_v, 1);
            const float64 iv0_f = d_bcast_lane64(inv_v, 2);
            const float64 iv1_f = d_bcast_lane64(inv_v, 3);
            const bfloat128 ik0 = v_convert_f32_to_bf16_all_b((float128){ik0_f, ik0_f}, SW_RHNE, z_bf, 1, 0);
            const bfloat128 ik1 = v_convert_f32_to_bf16_all_b((float128){ik1_f, ik1_f}, SW_RHNE, z_bf, 1, 0);
            const bfloat128 iv0 = v_convert_f32_to_bf16_all_b((float128){iv0_f, iv0_f}, SW_RHNE, z_bf, 1, 0);
            const bfloat128 iv1 = v_convert_f32_to_bf16_all_b((float128){iv1_f, iv1_f}, SW_RHNE, z_bf, 1, 0);
            bfloat128 qk0a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(k0, ik0, 0, z_bf, 1, 0), nfmax_b, 0, z_bf, 1, 0), fmax_b, 0, z_bf, 1, 0);
            bfloat128 qk0b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(k1, ik0, 0, z_bf, 1, 0), nfmax_b, 0, z_bf, 1, 0), fmax_b, 0, z_bf, 1, 0);
            bfloat128 qk1a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(k2, ik1, 0, z_bf, 1, 0), nfmax_b, 0, z_bf, 1, 0), fmax_b, 0, z_bf, 1, 0);
            bfloat128 qk1b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(k3, ik1, 0, z_bf, 1, 0), nfmax_b, 0, z_bf, 1, 0), fmax_b, 0, z_bf, 1, 0);
            v_f8_st_tnsr((int5){0,   slot, 0, 0, 0}, k_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){qk0a, qk0b}, SW_RHNE | SW_LINEAR, z_f8, 1, 0));
            v_f8_st_tnsr((int5){256, slot, 0, 0, 0}, k_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){qk1a, qk1b}, SW_RHNE | SW_LINEAR, z_f8, 1, 0));
            bfloat128 qv0a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v0, iv0, 0, z_bf, 1, 0), nfmax_b, 0, z_bf, 1, 0), fmax_b, 0, z_bf, 1, 0);
            bfloat128 qv0b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v1, iv0, 0, z_bf, 1, 0), nfmax_b, 0, z_bf, 1, 0), fmax_b, 0, z_bf, 1, 0);
            bfloat128 qv1a = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v2, iv1, 0, z_bf, 1, 0), nfmax_b, 0, z_bf, 1, 0), fmax_b, 0, z_bf, 1, 0);
            bfloat128 qv1b = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v3, iv1, 0, z_bf, 1, 0), nfmax_b, 0, z_bf, 1, 0), fmax_b, 0, z_bf, 1, 0);
            v_f8_st_tnsr((int5){0,   slot, 0, 0, 0}, v_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){qv0a, qv0b}, SW_RHNE | SW_LINEAR, z_f8, 1, 0));
            v_f8_st_tnsr((int5){256, slot, 0, 0, 0}, v_cache_fp8, v_convert_bf16_to_f8_all_b((bfloat256){qv1a, qv1b}, SW_RHNE | SW_LINEAR, z_f8, 1, 0));
        }
    }
}
