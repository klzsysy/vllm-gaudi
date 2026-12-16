// SPDX-License-Identifier: Apache-2.0
// 24-TPC QSA Prefill Indexer Paged Compressed-Key Gather (+ 5-Stage 32x32 SIMD Butterfly Layout-B Unpack!).
// Supports BOTH plain BF16 comp_3d [128, gpb, num_blks] (is_packed==0) AND Layout-B packed
// comp_3d [64, 32, num_blks] UINT32 (is_packed==1, exact match to unpack_qsa_comp_cache!).
// Grid: [n_blks_chunk * 2, 1, 1, 1, 1] (32 items -> ALL 24 TPC cores active!), split_dim=0.
#include "direct_common.h"

__local__ float64 kc_blk_vlm[32];  // 8 KiB VLM for 5-stage 32x32 dual-half SIMD butterfly transpose!

void main(tensor comp_bf16, tensor comp_u32, tensor block_table, tensor s_kc_bf16, tensor s_kc_u32,
          int batch_idx, int blk_start, int n_blks_chunk, int active_blks,
          int num_blks_cap, int gpb, int is_packed) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_items = n_blks_chunk << 1;
    const bfloat128 z_bf = {0};
    const uint64 z_u32 = {0};

    if (is_packed == 0) {
        const int half_g = gpb >> 1;
        for (int wid = begin[0]; wid < end[0]; ++wid) {
            if (wid >= total_items) break;
            const int bi = wid >> 1;
            const int h_idx = wid & 1;
            const int blk = blk_start + bi;
            const int g0 = h_idx * half_g;
            const int g1 = (h_idx == 0) ? half_g : gpb;
            const int g_base = bi * gpb;
            if (blk >= active_blks) {
                for (int g = g0; g < g1; ++g) {
                    v_bf16_st_tnsr((int5){0, g_base + g, 0, 0, 0}, s_kc_bf16, z_bf);
                }
                continue;
            }
            int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){blk, batch_idx, 0, 0, 0}, block_table));
            if (phys < 0) phys = 0;
            if (phys >= num_blks_cap) phys = num_blks_cap - 1;
            for (int g = g0; g < g1; g += 2) {
                bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, g,     phys, 0, 0}, comp_bf16);
                bfloat128 v1 = v_bf16_ld_tnsr_b((int5){0, g + 1, phys, 0, 0}, comp_bf16);
                v_bf16_st_tnsr((int5){0, g_base + g,     0, 0, 0}, s_kc_bf16, v0);
                v_bf16_st_tnsr((int5){0, g_base + g + 1, 0, 0, 0}, s_kc_bf16, v1);
            }
        }
        return;
    }

    // is_packed == 1 (gpb == 32, Layout B: comp_u32 [64, 32, num_blks_cap] UINT32):
    // Row c (0..31): lanes [0..31] = K[g=0..31, 2c], lanes [32..63] = K[g=0..31, 2c+1].
    // 5-stage 32x32 SIMD butterfly transpose in BOTH 32-lane halves simultaneously, then 6-cycle interleave!
    // Each even wid = 2*bi processes all 32 groups of block bi (16 blocks across 24 cores; odd wid skips
    // after 0 work unless n_blks_chunk > 12; wait: we want all 24 cores active -> wid < n_blks_chunk does full blk,
    // wid >= n_blks_chunk exits immediately so all 24 cores still sync cleanly on the TPC grid!).
    const uint64 lane_u = read_lane_id_4b_b();
    const uint64 l8 = lane_u & 7u;
    const uint64 grp_bit = (lane_u & 8u) << 2;
    const uchar256 m_x1 = (uchar256)((((l8 ^ 1u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x2 = (uchar256)((((l8 ^ 2u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x4 = (uchar256)((((l8 ^ 4u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m_x8 = (uchar256)(((l8 | (grp_bit ^ 0x20u) | 0x80u)) * 0x01010101u);
    // Final interleave masks inside 16-lane dual-group (uniform bit-5 per shuffle!):
    //   m_il_lo reads lower-8 [lo0, lo0, lo1, lo1, ..., lo7, lo7]
    //   m_il_hi reads upper-8 [hi0, hi0, hi1, hi1, ..., hi7, hi7]
    const uint64 l16 = lane_u & 15u;
    const uchar256 m_il_lo = (uchar256)((((l16 >> 1) | 0x80u)) * 0x01010101u);
    const uchar256 m_il_hi = (uchar256)((((l16 >> 1) | 0xA0u)) * 0x01010101u);

    const bool64 b_odd1  = v_u32_cmp_neq_b(lane_u & 1u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd2  = v_u32_cmp_neq_b(lane_u & 2u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd4  = v_u32_cmp_neq_b(lane_u & 4u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd8  = v_u32_cmp_neq_b(lane_u & 8u,  0u, 0, (bool64){0}, 1, 0);
    const bool64 b_odd16 = v_u32_cmp_neq_b(lane_u & 16u, 0u, 0, (bool64){0}, 1, 0);

    for (int wid = begin[0]; wid < end[0]; ++wid) {
        if (wid >= n_blks_chunk) break;
        const int bi = wid;
        const int blk = blk_start + bi;
        const int g_base = bi << 5;
        if (blk >= active_blks) {
            for (int g = 0; g < 32; ++g) {
                v_u32_st_tnsr((int5){0, g_base + g, 0, 0, 0}, s_kc_u32, z_u32);
            }
            continue;
        }
        int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){blk, batch_idx, 0, 0, 0}, block_table));
        if (phys < 0) phys = 0;
        if (phys >= num_blks_cap) phys = num_blks_cap - 1;

        for (int c = 0; c < 32; ++c) {
            kc_blk_vlm[c] = (float64)v_u32_ld_tnsr_b((int5){0, c, phys, 0, 0}, comp_u32);
        }

        // Stage 1 (stride 1): 2x2 transpose
        for (int i = 0; i < 32; i += 2) {
            float64 a = kc_blk_vlm[i];
            float64 b = kc_blk_vlm[i + 1];
            float64 ax = v_f32_shuffle_b(a, m_x1, 0, 0);
            float64 bx = v_f32_shuffle_b(b, m_x1, 0, 0);
            kc_blk_vlm[i]     = v_f32_mov_vb(bx, 0, a, b_odd1, 0);
            kc_blk_vlm[i + 1] = v_f32_mov_vb(b,  0, ax, b_odd1, 0);
        }
        // Stage 2 (stride 2): 4x4 transpose
        for (int i = 0; i < 32; i += 4) {
            for (int j = 0; j < 2; ++j) {
                float64 a = kc_blk_vlm[i + j];
                float64 b = kc_blk_vlm[i + j + 2];
                float64 ax = v_f32_shuffle_b(a, m_x2, 0, 0);
                float64 bx = v_f32_shuffle_b(b, m_x2, 0, 0);
                kc_blk_vlm[i + j]     = v_f32_mov_vb(bx, 0, a, b_odd2, 0);
                kc_blk_vlm[i + j + 2] = v_f32_mov_vb(b,  0, ax, b_odd2, 0);
            }
        }
        // Stage 3 (stride 4): 8x8 transpose
        for (int i = 0; i < 32; i += 8) {
            for (int j = 0; j < 4; ++j) {
                float64 a = kc_blk_vlm[i + j];
                float64 b = kc_blk_vlm[i + j + 4];
                float64 ax = v_f32_shuffle_b(a, m_x4, 0, 0);
                float64 bx = v_f32_shuffle_b(b, m_x4, 0, 0);
                kc_blk_vlm[i + j]     = v_f32_mov_vb(bx, 0, a, b_odd4, 0);
                kc_blk_vlm[i + j + 4] = v_f32_mov_vb(b,  0, ax, b_odd4, 0);
            }
        }
        // Stage 4 (stride 8): 16x16 transpose (1-cycle bidirectional lower8 <-> upper8 shuffle!)
        for (int i = 0; i < 32; i += 16) {
            for (int j = 0; j < 8; ++j) {
                float64 a = kc_blk_vlm[i + j];
                float64 b = kc_blk_vlm[i + j + 8];
                float64 ax = v_f32_shuffle_b(a, m_x8, 0, 0);
                float64 bx = v_f32_shuffle_b(b, m_x8, 0, 0);
                kc_blk_vlm[i + j]     = v_f32_mov_vb(bx, 0, a, b_odd8, 0);
                kc_blk_vlm[i + j + 8] = v_f32_mov_vb(b,  0, ax, b_odd8, 0);
            }
        }
        // Stage 5 (stride 16): 32x32 transpose + fuse final [lo0..31, hi0..31] interleave + store!
        for (int j = 0; j < 16; ++j) {
            float64 a = kc_blk_vlm[j];
            float64 b = kc_blk_vlm[j + 16];
            float64 ax = v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
            float64 bx = v_f32_mov_dual_group_all_b(b, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
            float64 r0 = v_f32_mov_vb(bx, 0, a,  b_odd16, 0);  // g = j
            float64 r1 = v_f32_mov_vb(b,  0, ax, b_odd16, 0);  // g = j + 16

            // Interleave r0: [lo0..31, hi0..31] -> [lo0, hi0, lo1, hi1, ..., lo31, hi31]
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
                float64 out = v_f32_mov_vb(out_hi, 0, out_lo, b_odd1, 0);
                v_u32_st_tnsr((int5){0, g_base + j, 0, 0, 0}, s_kc_u32, (uint64)out);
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
                float64 out = v_f32_mov_vb(out_hi, 0, out_lo, b_odd1, 0);
                v_u32_st_tnsr((int5){0, g_base + j + 16, 0, 0, 0}, s_kc_u32, (uint64)out);
            }
        }
    }
}
