// SPDX-License-Identifier: Apache-2.0
// Strictly 0-LUT Direct QSA Decode 4-Token Raw-Key Ring Update + Mean + GemmaRMSNorm +
// NeoX RoPE64 + In-Place Layout-B comp_cache & raw_ring/pos_ring Update (+ P3-A comp_summary)!
// Eliminates BOTH hardware LUT usage AND the separate 10x QSA state scatter TPC launch!
// VLM footprint: 8 KiB (<= 80 KiB), strictly 0 VPU LUTs!
#include "direct_common.h"

__local__ uint64 qc_blk_vlm[32];  // 8 KiB VLM: zero-hazard g_in_blk==31 Layout-B unpack -> comp_summary

static inline float64 qc_swap64(float64 x) {
    return v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);
}

static inline void qc_store_pos3(int5 pos, tensor dst, int p0, int p1, int p2, int64 lane_i) {
    int64 pv = (int64)p0;
    pv = v_i32_mov_vb(p1, 0, pv, v_i32_cmp_eq_b(lane_i, 1, 0, (bool64){0}, 1, 0), 0);
    pv = v_i32_mov_vb(p2, 0, pv, v_i32_cmp_eq_b(lane_i, 2, 0, (bool64){0}, 1, 0), 0);
    v_i32_st_tnsr_partial(pos, dst, pv, 2, 0);
}

static inline void qc_patch_dg8_inplace(
    uint64 dg_vec, int c_base, int target_phys,
    bool64 m_lo, bool64 m_hi, tensor comp_cache) {
    for (int j = 0; j < 8; ++j) {
        const int c = c_base + j;
        const int i0 = 2 * j;
        const int i1 = 2 * j + 1;
        unsigned int b0 = (unsigned int)((i0 & 7) | ((i0 & 8) << 2) | 0x80);
        unsigned int b1 = (unsigned int)((i1 & 7) | ((i1 & 8) << 2) | 0x80);
        uint64 p01 = (uint64)v_f32_shuffle_b((float64)dg_vec, (uchar256)(uint64)(b0 * 0x01010101u), 0, 0);
        uint64 p23 = (uint64)v_f32_shuffle_b((float64)dg_vec, (uchar256)(uint64)(b1 * 0x01010101u), 0, 0);
        uint64 blk_u = (uint64)v_bf16_ld_tnsr_b((int5){0, c, target_phys, 0, 0}, comp_cache);
        blk_u = v_u32_mov_vb(p01, 0, blk_u, m_lo, 0);
        blk_u = v_u32_mov_vb(p23, 0, blk_u, m_hi, 0);
        v_bf16_st_tnsr((int5){0, c, target_phys, 0, 0}, comp_cache, (bfloat128)blk_u);
    }
}

static inline void qc_patch_dg8_vlm_and_store(
    uint64 dg_vec, int c_base, int target_phys,
    bool64 m_lo, bool64 m_hi, tensor comp_cache) {
    #pragma loop_unroll(1)
    for (int j = 0; j < 8; ++j) {
        const int c = c_base + j;
        const int i0 = 2 * j;
        const int i1 = 2 * j + 1;
        unsigned int b0 = (unsigned int)((i0 & 7) | ((i0 & 8) << 2) | 0x80);
        unsigned int b1 = (unsigned int)((i1 & 7) | ((i1 & 8) << 2) | 0x80);
        uint64 p01 = (uint64)v_f32_shuffle_b((float64)dg_vec, (uchar256)(uint64)(b0 * 0x01010101u), 0, 0);
        uint64 p23 = (uint64)v_f32_shuffle_b((float64)dg_vec, (uchar256)(uint64)(b1 * 0x01010101u), 0, 0);
        uint64 blk_u = (uint64)v_bf16_ld_tnsr_b((int5){0, c, target_phys, 0, 0}, comp_cache);
        blk_u = v_u32_mov_vb(p01, 0, blk_u, m_lo, 0);
        blk_u = v_u32_mov_vb(p23, 0, blk_u, m_hi, 0);
        qc_blk_vlm[c] = blk_u;
        v_bf16_st_tnsr((int5){0, c, target_phys, 0, 0}, comp_cache, (bfloat128)blk_u);
    }
}

static inline void qc_unpack_and_write_summary(
    tensor comp_summary, int phys, int n_subs, uint64 lane_u) {
    const uint64 l8 = lane_u & 7u;
    const uint64 grp_bit = (lane_u & 8u) << 2;
    const uchar256 m_x1 = (uchar256)((((l8 ^ 1u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x2 = (uchar256)((((l8 ^ 2u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x4 = (uchar256)((((l8 ^ 4u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x8 = (uchar256)(((l8 | (grp_bit ^ 0x20u) | 0x80u)) * 0x01010101u);
    const uint64 l16 = lane_u & 15u;
    const uchar256 m_il_lo = (uchar256)((((l16 >> 1) | 0x80u)) * 0x01010101u);
    const uchar256 m_il_hi = (uchar256)((((l16 >> 1) | 0xA0u)) * 0x01010101u);

    const bool64 b_odd1  = v_u32_cmp_neq_b(lane_u & 1u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd2  = v_u32_cmp_neq_b(lane_u & 2u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd4  = v_u32_cmp_neq_b(lane_u & 4u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd8  = v_u32_cmp_neq_b(lane_u & 8u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd16 = v_u32_cmp_neq_b(lane_u & 16u, 0u, 0, (bool64){0}, 1, 0);

    // Stage 1 (stride 1): 2x2 transpose
    #pragma loop_unroll(1)
    for (int i = 0; i < 32; i += 2) {
        float64 a = (float64)qc_blk_vlm[i];
        float64 b = (float64)qc_blk_vlm[i + 1];
        float64 ax = v_f32_shuffle_b(a, m_x1, 0, 0);
        float64 bx = v_f32_shuffle_b(b, m_x1, 0, 0);
        qc_blk_vlm[i]     = (uint64)v_f32_mov_vb(bx, 0, a, b_odd1, 0);
        qc_blk_vlm[i + 1] = (uint64)v_f32_mov_vb(b,  0, ax, b_odd1, 0);
    }
    // Stage 2 (stride 2): 4x4 transpose
    #pragma loop_unroll(1)
    for (int i = 0; i < 32; i += 4) {
        for (int j = 0; j < 2; ++j) {
            float64 a = (float64)qc_blk_vlm[i + j];
            float64 b = (float64)qc_blk_vlm[i + j + 2];
            float64 ax = v_f32_shuffle_b(a, m_x2, 0, 0);
            float64 bx = v_f32_shuffle_b(b, m_x2, 0, 0);
            qc_blk_vlm[i + j]     = (uint64)v_f32_mov_vb(bx, 0, a, b_odd2, 0);
            qc_blk_vlm[i + j + 2] = (uint64)v_f32_mov_vb(b,  0, ax, b_odd2, 0);
        }
    }
    // Stage 3 (stride 4): 8x8 transpose
    #pragma loop_unroll(1)
    for (int i = 0; i < 32; i += 8) {
        #pragma loop_unroll(1)
        for (int j = 0; j < 4; ++j) {
            float64 a = (float64)qc_blk_vlm[i + j];
            float64 b = (float64)qc_blk_vlm[i + j + 4];
            float64 ax = v_f32_shuffle_b(a, m_x4, 0, 0);
            float64 bx = v_f32_shuffle_b(b, m_x4, 0, 0);
            qc_blk_vlm[i + j]     = (uint64)v_f32_mov_vb(bx, 0, a, b_odd4, 0);
            qc_blk_vlm[i + j + 4] = (uint64)v_f32_mov_vb(b,  0, ax, b_odd4, 0);
        }
    }
    // Stage 4 (stride 8): 16x16 transpose
    #pragma loop_unroll(1)
    for (int i = 0; i < 32; i += 16) {
        #pragma loop_unroll(1)
        for (int j = 0; j < 8; ++j) {
            float64 a = (float64)qc_blk_vlm[i + j];
            float64 b = (float64)qc_blk_vlm[i + j + 8];
            float64 ax = v_f32_shuffle_b(a, m_x8, 0, 0);
            float64 bx = v_f32_shuffle_b(b, m_x8, 0, 0);
            qc_blk_vlm[i + j]     = (uint64)v_f32_mov_vb(bx, 0, a, b_odd8, 0);
            qc_blk_vlm[i + j + 8] = (uint64)v_f32_mov_vb(b,  0, ax, b_odd8, 0);
        }
    }
    // Stage 5 (stride 16): 32x32 transpose + [lo0..31, hi0..31] interleave -> flat bfloat128 rows
    #pragma loop_unroll(1)
    for (int j = 0; j < 16; ++j) {
        float64 a = (float64)qc_blk_vlm[j];
        float64 b = (float64)qc_blk_vlm[j + 16];
        float64 ax = v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
        float64 bx = v_f32_mov_dual_group_all_b(b, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
        float64 r0 = v_f32_mov_vb(bx, 0, a,  b_odd16, 0);  // g = j
        float64 r1 = v_f32_mov_vb(b,  0, ax, b_odd16, 0);  // g = j + 16
        {
            float64 ev = v_f32_mov_dual_group_all_b(r0, 0xffffffff, 0, 0, 1, 1, D_W_ALL_DG, 0);
            float64 od = v_f32_mov_dual_group_all_b(r0, 0xffffffff, 2, 2, 3, 3, D_W_ALL_DG, 0);
            float64 ev_sw = v_f32_shuffle_b(ev, m_x8, 0, 0);
            float64 od_sw = v_f32_shuffle_b(od, m_x8, 0, 0);
            float64 ca = v_f32_mov_vb(od_sw, 0, ev, b_odd8, 0);
            float64 cb = v_f32_mov_vb(od,    0, ev_sw, b_odd8, 0);
            float64 comb = v_f32_mov_vb(cb, 0, ca, b_odd16, 0);
            float64 out_lo = v_f32_shuffle_b(comb, m_il_lo, 0, 0);
            float64 out_hi = v_f32_shuffle_b(comb, m_il_hi, 0, 0);
            qc_blk_vlm[j] = (uint64)v_f32_mov_vb(out_hi, 0, out_lo, b_odd1, 0);
        }
        {
            float64 ev = v_f32_mov_dual_group_all_b(r1, 0xffffffff, 0, 0, 1, 1, D_W_ALL_DG, 0);
            float64 od = v_f32_mov_dual_group_all_b(r1, 0xffffffff, 2, 2, 3, 3, D_W_ALL_DG, 0);
            float64 ev_sw = v_f32_shuffle_b(ev, m_x8, 0, 0);
            float64 od_sw = v_f32_shuffle_b(od, m_x8, 0, 0);
            float64 ca = v_f32_mov_vb(od_sw, 0, ev, b_odd8, 0);
            float64 cb = v_f32_mov_vb(od,    0, ev_sw, b_odd8, 0);
            float64 comb = v_f32_mov_vb(cb, 0, ca, b_odd16, 0);
            float64 out_lo = v_f32_shuffle_b(comb, m_il_lo, 0, 0);
            float64 out_hi = v_f32_shuffle_b(comb, m_il_hi, 0, 0);
            qc_blk_vlm[j + 16] = (uint64)v_f32_mov_vb(out_hi, 0, out_lo, b_odd1, 0);
        }
    }

    const int g_per_sub = (n_subs == 2) ? 16 : 8;
    const float64 v_inv = (n_subs == 2) ? (float64)0.0625f : (float64)0.125f;
    const bfloat128 zbf = {0};
    #pragma loop_unroll(1)
    for (int s = 0; s < n_subs; ++s) {
        const int g0 = s * g_per_sub;
        float64 sum_lo = (float64)0.0f;
        float64 sum_hi = (float64)0.0f;
        #pragma loop_unroll(1)
        for (int k = 0; k < g_per_sub; ++k) {
            float128 vf = v_convert_bf16_to_f32_all_b(
                (bfloat128)qc_blk_vlm[g0 + k], 0, (float128){0}, 1, 0);
            sum_lo = sum_lo + vf.v1;
            sum_hi = sum_hi + vf.v2;
        }
        bfloat128 out_bf = v_convert_f32_to_bf16_all_b(
            (float128){sum_lo * v_inv, sum_hi * v_inv}, SW_RHNE, zbf, 1, 0);
        v_bf16_st_tnsr((int5){0, s, phys, 0, 0}, comp_summary, out_bf);
    }
}

void main(tensor raw_k, tensor logical_pos, tensor mrope_pos, tensor qsa_bt,
          tensor load_slots, tensor store_slots,
          tensor raw_ring, tensor pos_ring, tensor k_norm_w, tensor cos_sin_cache,
          tensor comp_cache, tensor comp_summary,
          int bsz, int seq_len, int max_blks, int num_slots, int num_blks_p1, int max_pos,
          int mrope_sec_h, int mrope_sec_w, float eps, int n_subs) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int dead_blk = num_blks_p1 - 1;
    const float inv_128 = 1.0f / 128.0f;
    const int64 lane_i = (int64)read_lane_id_4b_b();

    float64 nw0 = d_ld_bf16_linear_f32((int5){0,  0, 0, 0, 0}, k_norm_w) + (float64)1.0f;
    float64 nw1 = d_ld_bf16_linear_f32((int5){64, 0, 0, 0, 0}, k_norm_w) + (float64)1.0f;

    for (int b = begin[0]; b < end[0] && b < bsz; ++b) {
        const int load_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, load_slots));
        const int keep = (load_raw > 0) && (load_raw < num_slots);

        bfloat128 rk0 = (bfloat128){0}, rk1 = (bfloat128){0}, rk2 = (bfloat128){0}, rk3 = (bfloat128){0};
        float64 f00 = (float64)0.0f, f01 = (float64)0.0f, f10 = (float64)0.0f, f11 = (float64)0.0f;
        float64 f20 = (float64)0.0f, f21 = (float64)0.0f, f30 = (float64)0.0f, f31 = (float64)0.0f;
        int rp00 = 0, rp01 = 0, rp02 = 0;
        int rp10 = 0, rp11 = 0, rp12 = 0;
        int rp20 = 0, rp21 = 0, rp22 = 0;
        int rp30 = 0, rp31 = 0, rp32 = 0;

        if (keep) {
            rk0 = v_bf16_ld_tnsr_b((int5){0, 0, load_raw, 0, 0}, raw_ring);
            rk1 = v_bf16_ld_tnsr_b((int5){0, 1, load_raw, 0, 0}, raw_ring);
            rk2 = v_bf16_ld_tnsr_b((int5){0, 2, load_raw, 0, 0}, raw_ring);
            rk3 = v_bf16_ld_tnsr_b((int5){0, 3, load_raw, 0, 0}, raw_ring);
            f00 = d_ld_bf16_linear_f32((int5){0,  0, load_raw, 0, 0}, raw_ring);
            f01 = d_ld_bf16_linear_f32((int5){64, 0, load_raw, 0, 0}, raw_ring);
            f10 = d_ld_bf16_linear_f32((int5){0,  1, load_raw, 0, 0}, raw_ring);
            f11 = d_ld_bf16_linear_f32((int5){64, 1, load_raw, 0, 0}, raw_ring);
            f20 = d_ld_bf16_linear_f32((int5){0,  2, load_raw, 0, 0}, raw_ring);
            f21 = d_ld_bf16_linear_f32((int5){64, 2, load_raw, 0, 0}, raw_ring);
            f30 = d_ld_bf16_linear_f32((int5){0,  3, load_raw, 0, 0}, raw_ring);
            f31 = d_ld_bf16_linear_f32((int5){64, 3, load_raw, 0, 0}, raw_ring);
            rp00 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, load_raw, 0, 0}, pos_ring));
            rp01 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 0, load_raw, 0, 0}, pos_ring));
            rp02 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, 0, load_raw, 0, 0}, pos_ring));
            rp10 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 1, load_raw, 0, 0}, pos_ring));
            rp11 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 1, load_raw, 0, 0}, pos_ring));
            rp12 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, 1, load_raw, 0, 0}, pos_ring));
            rp20 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 2, load_raw, 0, 0}, pos_ring));
            rp21 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 2, load_raw, 0, 0}, pos_ring));
            rp22 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, 2, load_raw, 0, 0}, pos_ring));
            rp30 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 3, load_raw, 0, 0}, pos_ring));
            rp31 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 3, load_raw, 0, 0}, pos_ring));
            rp32 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, 3, load_raw, 0, 0}, pos_ring));
        }

        const int row_base = b * seq_len;
        for (int t = 0; t < seq_len; ++t) {
            const int p = s_i32_ld_g((__global__ int*)gen_addr((int5){t, b, 0, 0, 0}, logical_pos));
            if (p >= 0) {
                const int s_in = p & 3;
                bfloat128 rk_t = v_bf16_ld_tnsr_b((int5){0, t, b, 0, 0}, raw_k);
                float64 ft0 = d_ld_bf16_linear_f32((int5){0,  t, b, 0, 0}, raw_k);
                float64 ft1 = d_ld_bf16_linear_f32((int5){64, t, b, 0, 0}, raw_k);
                int mp0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, t, b, 0, 0}, mrope_pos));
                int mp1 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, t, b, 0, 0}, mrope_pos));
                int mp2 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, t, b, 0, 0}, mrope_pos));
                if (s_in == 0) {
                    rk0 = rk_t; f00 = ft0; f01 = ft1; rp00 = mp0; rp01 = mp1; rp02 = mp2;
                } else if (s_in == 1) {
                    rk1 = rk_t; f10 = ft0; f11 = ft1; rp10 = mp0; rp11 = mp1; rp12 = mp2;
                } else if (s_in == 2) {
                    rk2 = rk_t; f20 = ft0; f21 = ft1; rp20 = mp0; rp21 = mp1; rp22 = mp2;
                } else {
                    rk3 = rk_t; f30 = ft0; f31 = ft1; rp30 = mp0; rp31 = mp1; rp32 = mp2;
                    const int grp_idx = p >> 2;
                    int blk_col = grp_idx >> 5;
                    if (blk_col >= max_blks) blk_col = max_blks - 1;
                    const int g_in_blk = grp_idx & 31;
                    const int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_col, b, 0, 0, 0}, qsa_bt));

                    if (phys > 0 && phys < dead_blk) {
                        float64 pf0 = ((f00 + f10) + (f20 + f30)) * 0.25f;
                        float64 pf1 = ((f01 + f11) + (f21 + f31)) * 0.25f;
                        float64 ss = v_f32_reduce_nolut_add(pf0 * pf0 + pf1 * pf1);
                        float64 rstd = d_rsqrt_nolut(ss * inv_128 + eps);
                        float64 n0 = pf0 * rstd * nw0;
                        float64 n1 = pf1 * rstd * nw1;

                        int p0 = rp00; if (p0 < 0) p0 = 0; if (p0 >= max_pos) p0 = max_pos - 1;
                        int p1 = rp01; if (p1 < 0) p1 = 0; if (p1 >= max_pos) p1 = max_pos - 1;
                        int p2 = rp02; if (p2 < 0) p2 = 0; if (p2 >= max_pos) p2 = max_pos - 1;

                        float64 cs = v_f32_ld_tnsr_b((int5){0, p0, 0, 0, 0}, cos_sin_cache);
                        if (p1 != p0 || p2 != p0) {
                            float64 cs1 = v_f32_ld_tnsr_b((int5){0, p1, 0, 0, 0}, cos_sin_cache);
                            float64 cs2 = v_f32_ld_tnsr_b((int5){0, p2, 0, 0, 0}, cos_sin_cache);
                            const int64 ch = lane_i & 31;
                            int64 q3 = (ch * 11) >> 5;
                            int64 r3 = ch - (q3 + q3 + q3);
                            bool64 is_h = v_i32_cmp_less_vb(ch, mrope_sec_h * 3, 0, (bool64){0},
                                                            v_i32_cmp_eq_b(r3, 1, 0, (bool64){0}, 1, 0), 0);
                            bool64 is_w = v_i32_cmp_less_vb(ch, mrope_sec_w * 3, 0, (bool64){0},
                                                            v_i32_cmp_eq_b(r3, 2, 0, (bool64){0}, 1, 0), 0);
                            cs = v_f32_mov_vb(cs1, 0, cs, is_h, 0);
                            cs = v_f32_mov_vb(cs2, 0, cs, is_w, 0);
                        }
                        float64 cos64 = v_f32_mov_dual_group_all_b(cs, 0xffffffff, 0, 1, 0, 1, D_W_ALL_DG, 0);
                        float64 sin_dup = v_f32_mov_dual_group_all_b(cs, 0xffffffff, 2, 3, 2, 3, D_W_ALL_DG, 0);
                        bool64 lo32 = v_i32_cmp_less_b(lane_i, 32, 0, (bool64){0}, 1, 0);
                        float64 sin64 = v_f32_mov_vb(-sin_dup, 0, sin_dup, lo32, 0);

                        float64 n0_rot = n0 * cos64 + qc_swap64(n0) * sin64;
                        bfloat128 comp_k_bf = v_convert_f32_to_bf16_all_b(
                            (float128){n0_rot, n1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
                        uint64 comp_u = (uint64)comp_k_bf;
                        bool64 m_lo = v_i32_cmp_eq_b(lane_i, g_in_blk,      0, (bool64){0}, 1, 0);
                        bool64 m_hi = v_i32_cmp_eq_b(lane_i, g_in_blk + 32, 0, (bool64){0}, 1, 0);
                        uint64 dg0 = v_u32_mov_dual_group_all_b(comp_u, 0xffffffff, 0, 0, 0, 0, D_W_ALL_DG, 0);
                        uint64 dg1 = v_u32_mov_dual_group_all_b(comp_u, 0xffffffff, 1, 1, 1, 1, D_W_ALL_DG, 0);
                        uint64 dg2 = v_u32_mov_dual_group_all_b(comp_u, 0xffffffff, 2, 2, 2, 2, D_W_ALL_DG, 0);
                        uint64 dg3 = v_u32_mov_dual_group_all_b(comp_u, 0xffffffff, 3, 3, 3, 3, D_W_ALL_DG, 0);
                        if (g_in_blk == 31 && (n_subs == 2 || n_subs == 4)) {
                            // Zero-hazard single-pass load-patch-store into VLM + comp_cache,
                            // then unpack all 32 completed groups in-place -> comp_summary!
                            qc_patch_dg8_vlm_and_store(dg0,  0, phys, m_lo, m_hi, comp_cache);
                            qc_patch_dg8_vlm_and_store(dg1,  8, phys, m_lo, m_hi, comp_cache);
                            qc_patch_dg8_vlm_and_store(dg2, 16, phys, m_lo, m_hi, comp_cache);
                            qc_patch_dg8_vlm_and_store(dg3, 24, phys, m_lo, m_hi, comp_cache);
                            qc_unpack_and_write_summary(comp_summary, phys, n_subs, as_uint64(lane_i));
                        } else {
                            qc_patch_dg8_inplace(dg0,  0, phys, m_lo, m_hi, comp_cache);
                            qc_patch_dg8_inplace(dg1,  8, phys, m_lo, m_hi, comp_cache);
                            qc_patch_dg8_inplace(dg2, 16, phys, m_lo, m_hi, comp_cache);
                            qc_patch_dg8_inplace(dg3, 24, phys, m_lo, m_hi, comp_cache);
                        }
                    }
                }
            }

            int st_slot = s_i32_ld_g((__global__ int*)gen_addr((int5){row_base + t, 0, 0, 0, 0}, store_slots));
            if (st_slot > 0 && st_slot < num_slots) {
                v_bf16_st_tnsr((int5){0, 0, st_slot, 0, 0}, raw_ring, rk0);
                v_bf16_st_tnsr((int5){0, 1, st_slot, 0, 0}, raw_ring, rk1);
                v_bf16_st_tnsr((int5){0, 2, st_slot, 0, 0}, raw_ring, rk2);
                v_bf16_st_tnsr((int5){0, 3, st_slot, 0, 0}, raw_ring, rk3);
                qc_store_pos3((int5){0, 0, st_slot, 0, 0}, pos_ring, rp00, rp01, rp02, lane_i);
                qc_store_pos3((int5){0, 1, st_slot, 0, 0}, pos_ring, rp10, rp11, rp12, lane_i);
                qc_store_pos3((int5){0, 2, st_slot, 0, 0}, pos_ring, rp20, rp21, rp22, lane_i);
                qc_store_pos3((int5){0, 3, st_slot, 0, 0}, pos_ring, rp30, rp31, rp32, lane_i);
            }
        }
    }
}
