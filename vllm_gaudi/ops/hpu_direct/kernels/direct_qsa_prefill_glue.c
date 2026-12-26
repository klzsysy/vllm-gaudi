// SPDX-License-Identifier: Apache-2.0
// 24-TPC Strictly 0-LUT Direct QSA Prefill Glue Kernels (7 modes)!
//   mode == 0: 24-core partial amax of k_rope [512, T] & v=qkv_idx[8704..9215, T] -> part_amax [2, 24] FP32
//   mode == 1: 1-core calibrate d_scale_k [1] & d_scale_v [1] if <= 0.0f (3.0 / 240.0 headroom!)
//   mode == 2: 24-core quantize & scatter k_rope & v into FP8 KV shadow [256, 2, sh_slots]
//   mode == 3: 24-core QSA Sigmoid Gate: attn_out [4096, T] = sdpa_out [4096, seq_len] * sigmoid(gate [4096, t0+r])
//   mode == 4: 24-core Per-Block Parallel QSA Layout-B comp_cache Compression (+ optional raw/pos ring Update!)
//   mode == 5: 24-core Virtual Shadow Slot Resolver (maps out_gids [m_sel, n_tiles] via shadow_bt -> out_slots)
//   mode == 6: 1-core SOF-fenced Trailing Partial-Group raw_ring/pos_ring Update (used when store_slot == load_slot!)
// VLM footprint: 8 KiB, strictly 0 VPU LUTs!
#include "direct_common.h"

__local__ uint64 qpg_blk[32];  // 8 KiB VLM: 32 rows x 64 UINT32 Layout-B physical block

static inline float64 qpg_swap64(float64 x) {
    return v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);
}

static inline void qpg_store_pos3(int5 pos, tensor dst, int p0, int p1, int p2, int64 lane_i) {
    int64 pv = (int64)p0;
    pv = v_i32_mov_vb(p1, 0, pv, v_i32_cmp_eq_b(lane_i, 1, 0, (bool64){0}, 1, 0), 0);
    pv = v_i32_mov_vb(p2, 0, pv, v_i32_cmp_eq_b(lane_i, 2, 0, (bool64){0}, 1, 0), 0);
    v_i32_st_tnsr_partial(pos, dst, pv, 2, 0);
}

static inline void qpg_patch_vlm_dg8(
    uint64 dg_vec, int c_base, bool64 m_lo, bool64 m_hi) {
    for (int j = 0; j < 8; ++j) {
        const int c = c_base + j;
        const int i0 = 2 * j;
        const int i1 = 2 * j + 1;
        unsigned int b0 = (unsigned int)((i0 & 7) | ((i0 & 8) << 2) | 0x80);
        unsigned int b1 = (unsigned int)((i1 & 7) | ((i1 & 8) << 2) | 0x80);
        uint64 p01 = (uint64)v_f32_shuffle_b((float64)dg_vec, (uchar256)(uint64)(b0 * 0x01010101u), 0, 0);
        uint64 p23 = (uint64)v_f32_shuffle_b((float64)dg_vec, (uchar256)(uint64)(b1 * 0x01010101u), 0, 0);
        uint64 blk_u = qpg_blk[c];
        blk_u = v_u32_mov_vb(p01, 0, blk_u, m_lo, 0);
        blk_u = v_u32_mov_vb(p23, 0, blk_u, m_hi, 0);
        qpg_blk[c] = blk_u;
    }
}

static inline void qpg_write_trailing_ring(
    tensor t0, tensor t1, tensor t3, tensor t4,
    int tok_off, int lpos0, int lpos_end,
    int load_slot, int store_slot, int num_ring_slots, int valid_load,
    int64 lane_i, bfloat128 zbf) {
    if (store_slot < 0 || store_slot >= num_ring_slots) return;
    const int last_g = (lpos_end - 1) >> 2;
    const int g_p0 = last_g << 2;
    for (int r = 0; r < 4; ++r) {
        const int lp = g_p0 + r;
        if (lp < lpos_end) {
            if (lp >= lpos0) {
                const int row = tok_off + (lp - lpos0);
                bfloat128 rk = v_bf16_ld_tnsr_b((int5){0, row, 0, 0, 0}, t0);
                v_bf16_st_tnsr((int5){0, r, store_slot, 0, 0}, t3, rk);
                int mp0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, row, 0, 0, 0}, t1));
                int mp1 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, row, 0, 0, 0}, t1));
                int mp2 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, row, 0, 0, 0}, t1));
                qpg_store_pos3((int5){0, r, store_slot, 0, 0}, t4, mp0, mp1, mp2, lane_i);
            } else if (valid_load != 0 && store_slot != load_slot) {
                bfloat128 rk = v_bf16_ld_tnsr_b((int5){0, r, load_slot, 0, 0}, t3);
                v_bf16_st_tnsr((int5){0, r, store_slot, 0, 0}, t3, rk);
                int mp0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, load_slot, 0, 0}, t4));
                int mp1 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, load_slot, 0, 0}, t4));
                int mp2 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, r, load_slot, 0, 0}, t4));
                qpg_store_pos3((int5){0, r, store_slot, 0, 0}, t4, mp0, mp1, mp2, lane_i);
            }
        } else if (store_slot != load_slot || valid_load == 0 || g_p0 >= lpos0) {
            v_bf16_st_tnsr((int5){0, r, store_slot, 0, 0}, t3, zbf);
            qpg_store_pos3((int5){0, r, store_slot, 0, 0}, t4, 0, 0, 0, lane_i);
        }
    }
}

static inline void qpg_unpack_and_write_summary(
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
        float64 a = (float64)qpg_blk[i];
        float64 b = (float64)qpg_blk[i + 1];
        float64 ax = v_f32_shuffle_b(a, m_x1, 0, 0);
        float64 bx = v_f32_shuffle_b(b, m_x1, 0, 0);
        qpg_blk[i]     = (uint64)v_f32_mov_vb(bx, 0, a, b_odd1, 0);
        qpg_blk[i + 1] = (uint64)v_f32_mov_vb(b,  0, ax, b_odd1, 0);
    }
    // Stage 2 (stride 2): 4x4 transpose
    #pragma loop_unroll(1)
    for (int i = 0; i < 32; i += 4) {
        for (int j = 0; j < 2; ++j) {
            float64 a = (float64)qpg_blk[i + j];
            float64 b = (float64)qpg_blk[i + j + 2];
            float64 ax = v_f32_shuffle_b(a, m_x2, 0, 0);
            float64 bx = v_f32_shuffle_b(b, m_x2, 0, 0);
            qpg_blk[i + j]     = (uint64)v_f32_mov_vb(bx, 0, a, b_odd2, 0);
            qpg_blk[i + j + 2] = (uint64)v_f32_mov_vb(b,  0, ax, b_odd2, 0);
        }
    }
    // Stage 3 (stride 4): 8x8 transpose
    #pragma loop_unroll(1)
    for (int i = 0; i < 32; i += 8) {
        #pragma loop_unroll(1)
        for (int j = 0; j < 4; ++j) {
            float64 a = (float64)qpg_blk[i + j];
            float64 b = (float64)qpg_blk[i + j + 4];
            float64 ax = v_f32_shuffle_b(a, m_x4, 0, 0);
            float64 bx = v_f32_shuffle_b(b, m_x4, 0, 0);
            qpg_blk[i + j]     = (uint64)v_f32_mov_vb(bx, 0, a, b_odd4, 0);
            qpg_blk[i + j + 4] = (uint64)v_f32_mov_vb(b,  0, ax, b_odd4, 0);
        }
    }
    // Stage 4 (stride 8): 16x16 transpose
    #pragma loop_unroll(1)
    for (int i = 0; i < 32; i += 16) {
        #pragma loop_unroll(1)
        for (int j = 0; j < 8; ++j) {
            float64 a = (float64)qpg_blk[i + j];
            float64 b = (float64)qpg_blk[i + j + 8];
            float64 ax = v_f32_shuffle_b(a, m_x8, 0, 0);
            float64 bx = v_f32_shuffle_b(b, m_x8, 0, 0);
            qpg_blk[i + j]     = (uint64)v_f32_mov_vb(bx, 0, a, b_odd8, 0);
            qpg_blk[i + j + 8] = (uint64)v_f32_mov_vb(b,  0, ax, b_odd8, 0);
        }
    }
    // Stage 5 (stride 16): 32x32 transpose + [lo0..31, hi0..31] interleave -> flat bfloat128 rows
    #pragma loop_unroll(1)
    for (int j = 0; j < 16; ++j) {
        float64 a = (float64)qpg_blk[j];
        float64 b = (float64)qpg_blk[j + 16];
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
            qpg_blk[j] = (uint64)v_f32_mov_vb(out_hi, 0, out_lo, b_odd1, 0);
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
            qpg_blk[j + 16] = (uint64)v_f32_mov_vb(out_hi, 0, out_lo, b_odd1, 0);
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
                (bfloat128)qpg_blk[g0 + k], 0, (float128){0}, 1, 0);
            sum_lo = sum_lo + vf.v1;
            sum_hi = sum_hi + vf.v2;
        }
        bfloat128 out_bf = v_convert_f32_to_bf16_all_b(
            (float128){sum_lo * v_inv, sum_hi * v_inv}, SW_RHNE, zbf, 1, 0);
        v_bf16_st_tnsr((int5){0, s, phys, 0, 0}, comp_summary, out_bf);
    }
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5,
          tensor t6, tensor t7, tensor t8, tensor t9, tensor t10,
          tensor comp_summary,
          int p0, int p1, int p2, int p3, int p4, int p5, int p6, int p7,
          int mode, float fp_arg, int p8, int n_subs) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const bfloat128 zbf = {0};
    const minifloat256 zf8 = {0};

    // =========================================================================
    // MODE 0: 24-core partial amax of k_rope [512, T] (t0) & v=qkv_idx[8704..9215, T] (t1)
    //   -> part_amax [2, 24] FP32 (t2). p0 = T.
    //   Grid: [24, 1, 1, 1, 1], num_cores = 24, split_dim = 0.
    // =========================================================================
    if (mode == 0) {
        const int c = begin[0];
        if (c >= 24) return;
        // Fast exit if already calibrated (0 bytes HBM scan on chunks 1..N!).
        float cur_k = s_f32_ld_g((__global__ float*)gen_addr((int5){0, 0, 0, 0, 0}, t3));
        float cur_v = s_f32_ld_g((__global__ float*)gen_addr((int5){0, 0, 0, 0, 0}, t4));
        if (cur_k > 0.0f && cur_v > 0.0f) return;
        const int T = p0;
        const int r0 = (T * c) / 24;
        const int r1 = (T * (c + 1)) / 24;
        bfloat128 ak = zbf, av = zbf;
        #pragma loop_unroll(1)
        for (int r = r0; r < r1; ++r) {
            for (int j = 0; j < 4; ++j) {
                bfloat128 kv = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){j << 7, r, 0, 0, 0}, t0), 0, zbf, 1, 0);
                bfloat128 vv = v_bf16_abs_b(v_bf16_ld_tnsr_b((int5){8704 + (j << 7), r, 0, 0, 0}, t1), 0, zbf, 1, 0);
                ak = v_bf16_max_b(ak, kv, 0, ak, 1, 0);
                av = v_bf16_max_b(av, vv, 0, av, 1, 0);
            }
        }
        float128 fk = v_convert_bf16_to_f32_all_b(ak, 0, (float128){0}, 1, 0);
        float128 fv = v_convert_bf16_to_f32_all_b(av, 0, (float128){0}, 1, 0);
        float64 mk = v_f32_reduce_nolut_max(v_f32_max_b(fk.v1, fk.v2, 0, fk.v1, 1, 0));
        float64 mv = v_f32_reduce_nolut_max(v_f32_max_b(fv.v1, fv.v2, 0, fv.v1, 1, 0));
        const int64 lane_i = (int64)read_lane_id_4b_b();
        float64 pair = v_f32_mov_vb(mv, 0, mk, v_i32_cmp_eq_b(lane_i, 1, 0, (bool64){0}, 1, 0), 0);
        v_f32_st_tnsr_partial((int5){0, c, 0, 0, 0}, t2, pair, 1, 0);
        return;
    }

    // =========================================================================
    // MODE 1: 1-core calibrate d_scale_k [1] (t3) & d_scale_v [1] (t4) from part_amax [2, 24] (t2)
    //   fp_arg = 3.0f / 240.0f. Grid: [1, 1, 1, 1, 1], num_cores = 1.
    // =========================================================================
    if (mode == 1) {
        if (begin[0] != 0) return;
        float cur_k = s_f32_ld_g((__global__ float*)gen_addr((int5){0, 0, 0, 0, 0}, t3));
        float cur_v = s_f32_ld_g((__global__ float*)gen_addr((int5){0, 0, 0, 0, 0}, t4));
        if (cur_k <= 0.0f || cur_v <= 0.0f) {
            float mk = 1e-6f;
            float mv = 1e-6f;
            for (int c = 0; c < 24; ++c) {
                float ak = s_f32_ld_g((__global__ float*)gen_addr((int5){0, c, 0, 0, 0}, t2));
                float av = s_f32_ld_g((__global__ float*)gen_addr((int5){1, c, 0, 0, 0}, t2));
                if (ak > mk) mk = ak;
                if (av > mv) mv = av;
            }
            if (cur_k <= 0.0f) {
                float64 sk = (float64)(mk * fp_arg);
                v_f32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, t3, sk, 0, 0);
            }
            if (cur_v <= 0.0f) {
                float64 sv = (float64)(mv * fp_arg);
                v_f32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, t4, sv, 0, 0);
            }
        }
        return;
    }

    // =========================================================================
    // MODE 2: 24-core quantize & scatter k_rope [512, T] (t0) & v=qkv_idx[8704..9215, T] (t1)
    //   into fp8_k [512, sh_slots] (t5) & fp8_v [512, sh_slots] (t6) at sh_slots_t [T] (t2),
    //   using d_scale_k [1] (t3) & d_scale_v [1] (t4). p0 = T, p1 = sh_trash (sh_slots - 1), fp_arg = fp8_max.
    //   Grid: [T, 1, 1, 1, 1], num_cores = 24, split_dim = 0.
    // =========================================================================
    if (mode == 2) {
        const int lim = (end[0] < p0) ? end[0] : p0;
        if (begin[0] >= lim) return;
        const int sh_trash = p1;
        float64 sk = v_f32_max_b(d_bcast_lane64(v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, t3), 0), (float64)1e-6f, 0, (float64)1e-6f, 1, 0);
        float64 sv = v_f32_max_b(d_bcast_lane64(v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, t4), 0), (float64)1e-6f, 0, (float64)1e-6f, 1, 0);
        float64 ik = d_recip_nolut(sk);
        float64 iv = d_recip_nolut(sv);
        bfloat128 ik_b = v_convert_f32_to_bf16_all_b((float128){ik, ik}, SW_RHNE, zbf, 1, 0);
        bfloat128 iv_b = v_convert_f32_to_bf16_all_b((float128){iv, iv}, SW_RHNE, zbf, 1, 0);
        const bfloat fmax_b = (bfloat)fp_arg;
        const bfloat nfmax_b = (bfloat)(-fp_arg);

        #pragma loop_unroll(1)
        for (int r = begin[0]; r < lim; ++r) {
            int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, t2));
            if (slot < 0 || slot >= sh_trash) continue;
            for (int h = 0; h < 2; ++h) {
                const int off = h << 8;
                bfloat128 k0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){off,       r, 0, 0, 0}, t0), ik_b, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
                bfloat128 k1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){off + 128, r, 0, 0, 0}, t0), ik_b, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
                minifloat256 kf8 = v_convert_bf16_to_f8_all_b((bfloat256){k0, k1}, SW_RHNE | SW_LINEAR, zf8, 1, 0);
                v_f8_st_tnsr((int5){off, slot, 0, 0, 0}, t5, kf8);

                bfloat128 v0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){8704 + off,       r, 0, 0, 0}, t1), iv_b, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
                bfloat128 v1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){8704 + off + 128, r, 0, 0, 0}, t1), iv_b, 0, zbf, 1, 0), nfmax_b, 0, zbf, 1, 0), fmax_b, 0, zbf, 1, 0);
                minifloat256 vf8 = v_convert_bf16_to_f8_all_b((bfloat256){v0, v1}, SW_RHNE | SW_LINEAR, zf8, 1, 0);
                v_f8_st_tnsr((int5){off, slot, 0, 0, 0}, t6, vf8);
            }
        }
        return;
    }

    // =========================================================================
    // MODE 3: 24-core 4-Way Interleaved BF16 Schraudolph QSA Sigmoid Gate:
    //   p2 == 0: grid=[seq_len*8], writes attn_out [4096, T] BF16 (t2)
    //   p2 == 1: grid=[seq_len], writes attn_fp8 [4096, T] FP8 (t3) + attn_sc [T] FP32 (t4) (fp_arg = fp8_max)
    // =========================================================================
    if (mode == 3) {
        if (p2 != 0) {
            const int lim = (end[0] < p1) ? end[0] : p1;
            if (begin[0] >= lim) return;
            const float inv_fp8_max = 1.0f / (fp_arg * 0.99f);
            const uint64 lid = as_uint64(read_lane_id_4b_b());
            const uint64 l8 = lid & 7u;
            const uint64 grp = (lid & 8u) << 2;
            const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
            const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
            const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
            const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);
            #pragma loop_unroll(1)
            for (int r = begin[0]; r < lim; ++r) {
                const int row = p0 + r;
                bfloat128 am0 = zbf, am1 = zbf, am2 = zbf, am3 = zbf;
                #pragma loop_unroll(1)
                for (int c = 0; c < 8; ++c) {
                    const int c0 = c << 9;
                    const int vb = c << 2;
                    bfloat128 o0 = v_bf16_ld_tnsr_b((int5){c0,       r,   0, 0, 0}, t0);
                    bfloat128 o1 = v_bf16_ld_tnsr_b((int5){c0 + 128, r,   0, 0, 0}, t0);
                    bfloat128 o2 = v_bf16_ld_tnsr_b((int5){c0 + 256, r,   0, 0, 0}, t0);
                    bfloat128 o3 = v_bf16_ld_tnsr_b((int5){c0 + 384, r,   0, 0, 0}, t0);
                    bfloat128 g0 = v_bf16_ld_tnsr_b((int5){c0,       row, 0, 0, 0}, t1);
                    bfloat128 g1 = v_bf16_ld_tnsr_b((int5){c0 + 128, row, 0, 0, 0}, t1);
                    bfloat128 g2 = v_bf16_ld_tnsr_b((int5){c0 + 256, row, 0, 0, 0}, t1);
                    bfloat128 g3 = v_bf16_ld_tnsr_b((int5){c0 + 384, row, 0, 0, 0}, t1);
                    bfloat128 s0, s1, s2, s3;
                    D_SIGMOID_BF128_X4(g0, g1, g2, g3, s0, s1, s2, s3);
                    bfloat128 y0 = v_bf16_mul_b(o0, s0, 0, zbf, 1, 0);
                    bfloat128 y1 = v_bf16_mul_b(o1, s1, 0, zbf, 1, 0);
                    bfloat128 y2 = v_bf16_mul_b(o2, s2, 0, zbf, 1, 0);
                    bfloat128 y3 = v_bf16_mul_b(o3, s3, 0, zbf, 1, 0);
                    qpg_blk[vb + 0] = (uint64)y0;
                    qpg_blk[vb + 1] = (uint64)y1;
                    qpg_blk[vb + 2] = (uint64)y2;
                    qpg_blk[vb + 3] = (uint64)y3;
                    am0 = v_bf16_max_b(am0, v_bf16_abs_b(y0, 0, zbf, 1, 0), 0, am0, 1, 0);
                    am1 = v_bf16_max_b(am1, v_bf16_abs_b(y1, 0, zbf, 1, 0), 0, am1, 1, 0);
                    am2 = v_bf16_max_b(am2, v_bf16_abs_b(y2, 0, zbf, 1, 0), 0, am2, 1, 0);
                    am3 = v_bf16_max_b(am3, v_bf16_abs_b(y3, 0, zbf, 1, 0), 0, am3, 1, 0);
                }
                bfloat128 amax_b = v_bf16_max_b(v_bf16_max_b(am0, am1, 0, am0, 1, 0),
                                                v_bf16_max_b(am2, am3, 0, am2, 1, 0), 0, am0, 1, 0);
                float128 af = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
                float64 amax = v_f32_max_b(af.v1, af.v2, 0, af.v1, 1, 0);
                amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms8, 0, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms4, 0, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms2, 0, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms1, 0, 0), 0, amax, 1, 0);
                float64 sc = (amax + (float64)1e-8f) * (float64)inv_fp8_max;
                v_f32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, t4, sc, 0, 0);
                float64 inv_s = d_recip_fast(sc);
                bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, zbf, 1, 0);
                #pragma loop_unroll(1)
                for (int j = 0; j < 32; j += 4) {
                    bfloat128 q0 = v_bf16_mul_b((bfloat128)qpg_blk[j],     inv_b, 0, zbf, 1, 0);
                    bfloat128 q1 = v_bf16_mul_b((bfloat128)qpg_blk[j + 1], inv_b, 0, zbf, 1, 0);
                    bfloat128 q2 = v_bf16_mul_b((bfloat128)qpg_blk[j + 2], inv_b, 0, zbf, 1, 0);
                    bfloat128 q3 = v_bf16_mul_b((bfloat128)qpg_blk[j + 3], inv_b, 0, zbf, 1, 0);
                    v_f8_st_tnsr((int5){j << 7,       row, 0, 0, 0}, t3,
                                 v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE, zf8, 1, 0));
                    v_f8_st_tnsr((int5){(j + 2) << 7, row, 0, 0, 0}, t3,
                                 v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE, zf8, 1, 0));
                }
            }
            return;
        }
        const int total = p1 << 3;  // seq_len * 8 (512-elem chunks of 4096)
        const int lim = (end[0] < total) ? end[0] : total;
        if (begin[0] >= lim) return;
        #pragma loop_unroll(1)
        for (int wid = begin[0]; wid < lim; ++wid) {
            const int r = wid >> 3;
            const int c0 = (wid & 7) << 9;
            const int row = p0 + r;
            bfloat128 o0 = v_bf16_ld_tnsr_b((int5){c0,       r,   0, 0, 0}, t0);
            bfloat128 o1 = v_bf16_ld_tnsr_b((int5){c0 + 128, r,   0, 0, 0}, t0);
            bfloat128 o2 = v_bf16_ld_tnsr_b((int5){c0 + 256, r,   0, 0, 0}, t0);
            bfloat128 o3 = v_bf16_ld_tnsr_b((int5){c0 + 384, r,   0, 0, 0}, t0);
            bfloat128 g0 = v_bf16_ld_tnsr_b((int5){c0,       row, 0, 0, 0}, t1);
            bfloat128 g1 = v_bf16_ld_tnsr_b((int5){c0 + 128, row, 0, 0, 0}, t1);
            bfloat128 g2 = v_bf16_ld_tnsr_b((int5){c0 + 256, row, 0, 0, 0}, t1);
            bfloat128 g3 = v_bf16_ld_tnsr_b((int5){c0 + 384, row, 0, 0, 0}, t1);
            bfloat128 s0, s1, s2, s3;
            D_SIGMOID_BF128_X4(g0, g1, g2, g3, s0, s1, s2, s3);
            v_bf16_st_tnsr((int5){c0,       row, 0, 0, 0}, t2, v_bf16_mul_b(o0, s0, 0, zbf, 1, 0));
            v_bf16_st_tnsr((int5){c0 + 128, row, 0, 0, 0}, t2, v_bf16_mul_b(o1, s1, 0, zbf, 1, 0));
            v_bf16_st_tnsr((int5){c0 + 256, row, 0, 0, 0}, t2, v_bf16_mul_b(o2, s2, 0, zbf, 1, 0));
            v_bf16_st_tnsr((int5){c0 + 384, row, 0, 0, 0}, t2, v_bf16_mul_b(o3, s3, 0, zbf, 1, 0));
        }
        return;
    }

    // =========================================================================
    // MODE 4: 24-core Per-Block Parallel QSA Layout-B comp_cache Compression + raw/pos ring!
    //   t0: idx_k [128, T] BF16
    //   t1: mrope_pos [3, T] INT32
    //   t2: qsa_bt_row [max_blks] INT32
    //   t3: raw_ring [128, 4, num_ring_slots] BF16
    //   t4: pos_ring [3, 4, num_ring_slots] INT32
    //   t5: idx_kn_w [128] BF16
    //   t6: cos_sin_cache [64, max_pos] FP32
    //   t7: comp_cache [128, 32, num_blks_p1] BF16 (Layout-B)
    //   comp_summary (tensor #12): [128, n_subs, num_blks_p1] BF16 flat sub-block means (when n_subs in {2, 4})
    //   p0 = tok_off, p1 = seq_len, p2 = lpos0, p3 = max_blks,
    //   p4 = load_slot | (has_init << 16), p5 = store_slot | (num_ring_slots << 16),
    //   p6 = num_blks_p1, p7 = max_pos (full 32-bit; supports >=4M RoPE tables!),
    //   p8 = (mrope_sec_h & 0xFF) | ((mrope_sec_w & 0xFF) << 8) | (defer_st << 16), fp_arg = eps,
    //   n_subs = 0 (disabled) or 2 / 4 (enabled).
    //   Grid: [defer_st ? n_blks : n_blks + 1, 1, 1, 1, 1], num_cores = min(24, grid), split_dim = 0.
    // =========================================================================
    if (mode == 4) {
        const int tok_off = p0;
        const int seq_len = p1;
        const int lpos0 = p2;
        const int max_blks = p3;
        const int load_slot = p4 & 0xFFFF;
        const int has_init = (p4 >> 16) & 0xFFFF;
        const int store_slot = p5 & 0xFFFF;
        const int num_ring_slots = (p5 >> 16) & 0xFFFF;
        const int num_blks_p1 = p6;
        const int dead_blk = num_blks_p1 - 1;
        const int max_pos = (p7 > 0) ? p7 : 1;
        const int mrope_sec_h = p8 & 0xFF;
        const int mrope_sec_w = (p8 >> 8) & 0xFF;
        const int defer_st = (p8 >> 16) & 1;
        const int lpos_end = lpos0 + seq_len;  // exclusive
        if (seq_len <= 0) return;

        const int first_blk = lpos0 >> 7;
        const int last_blk = (lpos_end - 1) >> 7;
        const int n_blks = last_blk - first_blk + 1;
        const int work_items = (defer_st != 0) ? n_blks : (n_blks + 1);
        const int lim = (end[0] < work_items) ? end[0] : work_items;
        if (begin[0] >= lim) return;

        const int64 lane_i = (int64)read_lane_id_4b_b();
        const uint64 lid4 = as_uint64(lane_i);
        const uint64 l8_4 = lid4 & 7u;
        const uint64 grp4 = (lid4 & 8u) << 2;
        const uchar256 ms8_4 = (uchar256)((l8_4 | (grp4 ^ 0x20u) | 0x80u) * 0x01010101u);
        const uchar256 ms4_4 = (uchar256)(((l8_4 ^ 4u) | grp4 | 0x80u) * 0x01010101u);
        const uchar256 ms2_4 = (uchar256)(((l8_4 ^ 2u) | grp4 | 0x80u) * 0x01010101u);
        const uchar256 ms1_4 = (uchar256)(((l8_4 ^ 1u) | grp4 | 0x80u) * 0x01010101u);
        const float inv_128 = 1.0f / 128.0f;
        const int valid_load = (has_init != 0) && (load_slot > 0) && (load_slot < num_ring_slots);
        const int do_summary = (n_subs == 2 || n_subs == 4);
        const int g_per_sub = (n_subs == 2) ? 16 : 8;
        const float64 v_inv_sub = (n_subs == 2) ? (float64)0.0625f : (float64)0.125f;
        float64 nw0 = d_ld_bf16_linear_f32((int5){0,  0, 0, 0, 0}, t5) + (float64)1.0f;
        float64 nw1 = d_ld_bf16_linear_f32((int5){64, 0, 0, 0, 0}, t5) + (float64)1.0f;

        #pragma loop_unroll(1)
        for (int bi = begin[0]; bi < lim; ++bi) {
            if (bi == n_blks) {
                qpg_write_trailing_ring(
                    t0, t1, t3, t4, tok_off, lpos0, lpos_end,
                    load_slot, store_slot, num_ring_slots, valid_load, lane_i, zbf);
                continue;
            }

            const int blk = first_blk + bi;
            if (blk >= max_blks) continue;
            const int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){blk, 0, 0, 0, 0}, t2));
            if (phys <= 0 || phys >= dead_blk) continue;

            const int blk_p0 = blk << 7;
            const int full_blk = (lpos0 <= blk_p0) && ((blk_p0 + 128) <= lpos_end);
            if (full_blk != 0) {
                for (int c = 0; c < 32; ++c) qpg_blk[c] = (uint64)0u;
            } else {
                for (int c = 0; c < 32; ++c) {
                    qpg_blk[c] = (uint64)v_bf16_ld_tnsr_b((int5){0, c, phys, 0, 0}, t7);
                }
            }

            int touched = 0;
            float64 sum_lo = (float64)0.0f;
            float64 sum_hi = (float64)0.0f;
            #pragma loop_unroll(1)
            for (int g_in = 0; g_in < 32; ++g_in) {
                const int gp0 = blk_p0 + (g_in << 2);
                const int gp3 = gp0 + 3;
                if (gp3 < lpos0 || gp3 >= lpos_end) continue;
                touched = 1;

                float64 sum0 = (float64)0.0f;
                float64 sum1 = (float64)0.0f;
                int rp0 = 0, rp1 = 0, rp2 = 0;
                for (int r = 0; r < 4; ++r) {
                    const int lp = gp0 + r;
                    if (lp >= lpos0) {
                        const int row = tok_off + (lp - lpos0);
                        sum0 = sum0 + d_ld_bf16_linear_f32((int5){0,  row, 0, 0, 0}, t0);
                        sum1 = sum1 + d_ld_bf16_linear_f32((int5){64, row, 0, 0, 0}, t0);
                        if (r == 0) {
                            rp0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, row, 0, 0, 0}, t1));
                            rp1 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, row, 0, 0, 0}, t1));
                            rp2 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, row, 0, 0, 0}, t1));
                        }
                    } else if (valid_load != 0) {
                        sum0 = sum0 + d_ld_bf16_linear_f32((int5){0,  r, load_slot, 0, 0}, t3);
                        sum1 = sum1 + d_ld_bf16_linear_f32((int5){64, r, load_slot, 0, 0}, t3);
                        if (r == 0) {
                            rp0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, load_slot, 0, 0}, t4));
                            rp1 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, load_slot, 0, 0}, t4));
                            rp2 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, r, load_slot, 0, 0}, t4));
                        }
                    }
                }
                float64 pf0 = sum0 * (float64)0.25f;
                float64 pf1 = sum1 * (float64)0.25f;
                float64 ss = pf0 * pf0 + pf1 * pf1;
                ss = ss + v_f32_mov_dual_group_all_b(ss, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
                ss = ss + v_f32_mov_dual_group_all_b(ss, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);
                ss = ss + v_f32_shuffle_b(ss, ms8_4, 0, 0);
                ss = ss + v_f32_shuffle_b(ss, ms4_4, 0, 0);
                ss = ss + v_f32_shuffle_b(ss, ms2_4, 0, 0);
                ss = ss + v_f32_shuffle_b(ss, ms1_4, 0, 0);
                float64 rstd = d_rsqrt_nolut(ss * inv_128 + (float64)fp_arg);
                float64 n0 = pf0 * rstd * nw0;
                float64 n1 = pf1 * rstd * nw1;

                if (rp0 < 0) rp0 = 0; if (rp0 >= max_pos) rp0 = max_pos - 1;
                if (rp1 < 0) rp1 = 0; if (rp1 >= max_pos) rp1 = max_pos - 1;
                if (rp2 < 0) rp2 = 0; if (rp2 >= max_pos) rp2 = max_pos - 1;

                float64 cs = v_f32_ld_tnsr_b((int5){0, rp0, 0, 0, 0}, t6);
                if (rp1 != rp0 || rp2 != rp0) {
                    float64 cs1 = v_f32_ld_tnsr_b((int5){0, rp1, 0, 0, 0}, t6);
                    float64 cs2 = v_f32_ld_tnsr_b((int5){0, rp2, 0, 0, 0}, t6);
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

                float64 n0_rot = n0 * cos64 + qpg_swap64(n0) * sin64;
                bfloat128 comp_k_bf = v_convert_f32_to_bf16_all_b(
                    (float128){n0_rot, n1}, SW_RHNE | SW_LINEAR, zbf, 1, 0);
                if (do_summary && full_blk != 0) {
                    float128 cf = v_convert_bf16_to_f32_all_b(comp_k_bf, 0, (float128){0}, 1, 0);
                    sum_lo = sum_lo + cf.v1;
                    sum_hi = sum_hi + cf.v2;
                    if (((g_in + 1) & (g_per_sub - 1)) == 0) {
                        const int sub_idx = (n_subs == 2) ? (g_in >> 4) : (g_in >> 3);
                        bfloat128 s_bf = v_convert_f32_to_bf16_all_b(
                            (float128){sum_lo * v_inv_sub, sum_hi * v_inv_sub}, SW_RHNE, zbf, 1, 0);
                        v_bf16_st_tnsr((int5){0, sub_idx, phys, 0, 0}, comp_summary, s_bf);
                        sum_lo = (float64)0.0f;
                        sum_hi = (float64)0.0f;
                    }
                }
                uint64 comp_u = (uint64)comp_k_bf;
                bool64 m_lo = v_i32_cmp_eq_b(lane_i, g_in,      0, (bool64){0}, 1, 0);
                bool64 m_hi = v_i32_cmp_eq_b(lane_i, g_in + 32, 0, (bool64){0}, 1, 0);
                uint64 dg0 = v_u32_mov_dual_group_all_b(comp_u, 0xffffffff, 0, 0, 0, 0, D_W_ALL_DG, 0);
                uint64 dg1 = v_u32_mov_dual_group_all_b(comp_u, 0xffffffff, 1, 1, 1, 1, D_W_ALL_DG, 0);
                uint64 dg2 = v_u32_mov_dual_group_all_b(comp_u, 0xffffffff, 2, 2, 2, 2, D_W_ALL_DG, 0);
                uint64 dg3 = v_u32_mov_dual_group_all_b(comp_u, 0xffffffff, 3, 3, 3, 3, D_W_ALL_DG, 0);
                qpg_patch_vlm_dg8(dg0,  0, m_lo, m_hi);
                qpg_patch_vlm_dg8(dg1,  8, m_lo, m_hi);
                qpg_patch_vlm_dg8(dg2, 16, m_lo, m_hi);
                qpg_patch_vlm_dg8(dg3, 24, m_lo, m_hi);
            }

            if (touched != 0) {
                for (int c = 0; c < 32; ++c) {
                    v_bf16_st_tnsr((int5){0, c, phys, 0, 0}, t7, (bfloat128)qpg_blk[c]);
                }
                if (do_summary && full_blk == 0 && (blk_p0 + 128) <= lpos_end) {
                    qpg_unpack_and_write_summary(comp_summary, phys, n_subs, lid4);
                }
            }
        }
        return;
    }

    // =========================================================================
    // MODE 5: 24-core Virtual Shadow Slot Resolver:
    //   out_gids [m_sel, n_tiles] (t0), shadow_bt [max_blks] (t1) -> out_slots [m_sel, n_tiles] (t2)
    //   p0 = n_tiles, p1 = m_sel, p2 = max_blks, p3 = sh_grps.
    //   Grid: [n_tiles, 1, 1, 1, 1], num_cores = min(24, n_tiles), split_dim = 0.
    // =========================================================================
    if (mode == 5) {
        const int lim = (end[0] < p0) ? end[0] : p0;
        if (begin[0] >= lim) return;
        const int m_sel = p1;
        const int max_blks = p2;
        const int sh_grps = p3;
        #pragma loop_unroll(1)
        for (int ti = begin[0]; ti < lim; ++ti) {
            for (int gi = 0; gi < m_sel; ++gi) {
                int gid = s_i32_ld_g((__global__ int*)gen_addr((int5){gi, ti, 0, 0, 0}, t0));
                int slot = 0;
                if (gid >= 0) {
                    int bidx = gid >> 5;
                    if (bidx >= max_blks) bidx = max_blks - 1;
                    int sb = s_i32_ld_g((__global__ int*)gen_addr((int5){bidx, 0, 0, 0, 0}, t1));
                    if (sb < 0) sb = 0;
                    slot = (sb << 5) + (gid & 31);
                    if (slot >= sh_grps) slot = sh_grps - 1;
                }
                s_i32_st_g((__global__ int*)gen_addr((int5){gi, ti, 0, 0, 0}, t2), slot);
            }
        }
        return;
    }

    // =========================================================================
    // MODE 6: 1-core SOF-fenced Trailing Partial-Group raw_ring/pos_ring Update!
    //   Used after Mode 4 (with defer_st=1) whenever store_slot == load_slot and
    //   (lpos0 & 3) != 0, eliminating cross-core read/write races on raw_ring/pos_ring!
    //   Grid: [1, 1, 1, 1, 1], num_cores = 1.
    // =========================================================================
    if (mode == 6) {
        if (begin[0] != 0) return;
        const int tok_off = p0;
        const int seq_len = p1;
        const int lpos0 = p2;
        if (seq_len <= 0) return;
        const int load_slot = p4 & 0xFFFF;
        const int has_init = (p4 >> 16) & 0xFFFF;
        const int store_slot = p5 & 0xFFFF;
        const int num_ring_slots = (p5 >> 16) & 0xFFFF;
        const int valid_load = (has_init != 0) && (load_slot > 0) && (load_slot < num_ring_slots);
        const int64 lane_i = (int64)read_lane_id_4b_b();
        qpg_write_trailing_ring(
            t0, t1, t3, t4, tok_off, lpos0, lpos0 + seq_len,
            load_slot, store_slot, num_ring_slots, valid_load, lane_i, zbf);
        return;
    }
}
