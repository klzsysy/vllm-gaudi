// SPDX-License-Identifier: Apache-2.0
// 24-TPC QSA Prefill Indexer 256-Wide Zero-SW_LINEAR FP8 ReLU + 4-Head BF16 Sum + Tile-Max Pooling!
// Reads 1-byte FP8_143 s_sc [K_CHUNK, 512, nt_s] from BF16->FP8 MME:
//   - Accumulates 100% in Gaudi2 native {even, odd} BF16 layout inside the 128-token loop (2.2x faster!)
//   - De-interleaves {even, odd} -> linear {0..127, 128..255} ONCE at store time (16 cycles total!).
// Grid: [max(24, n_tiles_slice * (K_CHUNK / 256)), 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

void main(tensor s_sc, tensor tile_scores,
          int tile_base, int n_tiles_slice, int q_tile, int g_start, int n_cols_256) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_wids = n_tiles_slice * n_cols_256;
    const bfloat128 z_bf = {0};
    const bfloat256 z_bf2 = {0};
    const minifloat256 z_f8 = {0};

    const uint64 lane_u = read_lane_id_4b_b();
    const uint64 l16 = lane_u & 15u;
    const uchar256 m_il_lo = (uchar256)((((l16 >> 1) | 0x80u)) * 0x01010101u);
    const uchar256 m_il_hi = (uchar256)((((l16 >> 1) | 0xA0u)) * 0x01010101u);
    const bool64 is_hi_dg = v_u32_cmp_neq_b(lane_u & 16u, 0u, 0, (bool64){0}, 1, 0);
    const bool64 is_odd_l = v_u32_cmp_neq_b(lane_u & 1u,  0u, 0, (bool64){0}, 1, 0);

    #pragma loop_unroll(1)
    for (int wid = begin[0]; wid < end[0]; ++wid) {
        if (wid >= total_wids) break;
        const int ti = wid / n_cols_256;
        const int cb = wid - ti * n_cols_256;
        const int col0 = cb << 8;  // 256 groups per work item!

        bfloat128 ve0 = z_bf, vo0 = z_bf;
        bfloat128 ve1 = z_bf, vo1 = z_bf;
        #pragma loop_unroll(1)
        for (int t = 0; t < q_tile; t += 2) {
            const int r0 = t << 2;
            const int r1 = r0 + 4;

            minifloat256 a0 = v_f8_max_b(v_f8_ld_tnsr_b((int5){col0, r0,     ti, 0, 0}, s_sc), z_f8, 0, z_f8, 1, 0);
            minifloat256 a1 = v_f8_max_b(v_f8_ld_tnsr_b((int5){col0, r0 + 1, ti, 0, 0}, s_sc), z_f8, 0, z_f8, 1, 0);
            minifloat256 a2 = v_f8_max_b(v_f8_ld_tnsr_b((int5){col0, r0 + 2, ti, 0, 0}, s_sc), z_f8, 0, z_f8, 1, 0);
            minifloat256 a3 = v_f8_max_b(v_f8_ld_tnsr_b((int5){col0, r0 + 3, ti, 0, 0}, s_sc), z_f8, 0, z_f8, 1, 0);

            minifloat256 b0 = v_f8_max_b(v_f8_ld_tnsr_b((int5){col0, r1,     ti, 0, 0}, s_sc), z_f8, 0, z_f8, 1, 0);
            minifloat256 b1 = v_f8_max_b(v_f8_ld_tnsr_b((int5){col0, r1 + 1, ti, 0, 0}, s_sc), z_f8, 0, z_f8, 1, 0);
            minifloat256 b2 = v_f8_max_b(v_f8_ld_tnsr_b((int5){col0, r1 + 2, ti, 0, 0}, s_sc), z_f8, 0, z_f8, 1, 0);
            minifloat256 b3 = v_f8_max_b(v_f8_ld_tnsr_b((int5){col0, r1 + 3, ti, 0, 0}, s_sc), z_f8, 0, z_f8, 1, 0);

            // Native {even, odd} convert (0 SW_LINEAR -> 2.2x faster than SW_LINEAR!)
            bfloat256 fa0 = v_convert_f8_to_bf16_all_b(a0, 0, z_bf2, 1, 0);
            bfloat256 fa1 = v_convert_f8_to_bf16_all_b(a1, 0, z_bf2, 1, 0);
            bfloat256 fa2 = v_convert_f8_to_bf16_all_b(a2, 0, z_bf2, 1, 0);
            bfloat256 fa3 = v_convert_f8_to_bf16_all_b(a3, 0, z_bf2, 1, 0);

            bfloat128 sae = v_bf16_add_b(v_bf16_add_b(fa0.v1, fa1.v1, 0, z_bf, 1, 0),
                                         v_bf16_add_b(fa2.v1, fa3.v1, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
            bfloat128 sao = v_bf16_add_b(v_bf16_add_b(fa0.v2, fa1.v2, 0, z_bf, 1, 0),
                                         v_bf16_add_b(fa2.v2, fa3.v2, 0, z_bf, 1, 0), 0, z_bf, 1, 0);

            bfloat256 fb0 = v_convert_f8_to_bf16_all_b(b0, 0, z_bf2, 1, 0);
            bfloat256 fb1 = v_convert_f8_to_bf16_all_b(b1, 0, z_bf2, 1, 0);
            bfloat256 fb2 = v_convert_f8_to_bf16_all_b(b2, 0, z_bf2, 1, 0);
            bfloat256 fb3 = v_convert_f8_to_bf16_all_b(b3, 0, z_bf2, 1, 0);

            bfloat128 sbe = v_bf16_add_b(v_bf16_add_b(fb0.v1, fb1.v1, 0, z_bf, 1, 0),
                                         v_bf16_add_b(fb2.v1, fb3.v1, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
            bfloat128 sbo = v_bf16_add_b(v_bf16_add_b(fb0.v2, fb1.v2, 0, z_bf, 1, 0),
                                         v_bf16_add_b(fb2.v2, fb3.v2, 0, z_bf, 1, 0), 0, z_bf, 1, 0);

            ve0 = v_bf16_max_b(ve0, sae, 0, z_bf, 1, 0);
            vo0 = v_bf16_max_b(vo0, sao, 0, z_bf, 1, 0);
            ve1 = v_bf16_max_b(ve1, sbe, 0, z_bf, 1, 0);
            vo1 = v_bf16_max_b(vo1, sbo, 0, z_bf, 1, 0);
        }
        bfloat128 vme = v_bf16_max_b(ve0, ve1, 0, z_bf, 1, 0);
        bfloat128 vmo = v_bf16_max_b(vo0, vo1, 0, z_bf, 1, 0);

        // One-shot de-interleave {e0,e2,e4..e254} & {e1,e3,e5..e255} -> linear {e0..e127} & {e128..e255}:
        uint64 u_ev = as_uint64(vme);
        uint64 u_od = as_uint64(vmo);
        float64 p_ev = as_float64((u_ev & 0xFFFFu) | (u_od << 16));
        float64 p_od = as_float64((u_ev >> 16) | (u_od & 0xFFFF0000u));

        // Low 128 elements (old DG0 -> DG0,1; old DG1 -> DG2,3):
        float64 pe_lo = v_f32_mov_dual_group_all_b(p_ev, 0xffffffff, 0, 0, 1, 1, D_W_ALL_DG, 0);
        float64 po_lo = v_f32_mov_dual_group_all_b(p_od, 0xffffffff, 0, 0, 1, 1, D_W_ALL_DG, 0);
        float64 pe_lm = v_f32_mov_vb(v_f32_shuffle_b(pe_lo, m_il_hi, 0, 0), 0,
                                     v_f32_shuffle_b(pe_lo, m_il_lo, 0, 0), is_hi_dg, 0);
        float64 po_lm = v_f32_mov_vb(v_f32_shuffle_b(po_lo, m_il_hi, 0, 0), 0,
                                     v_f32_shuffle_b(po_lo, m_il_lo, 0, 0), is_hi_dg, 0);
        bfloat128 out_lo = as_bfloat128(v_f32_mov_vb(po_lm, 0, pe_lm, is_odd_l, 0));

        // High 128 elements (old DG2 -> DG0,1; old DG3 -> DG2,3):
        float64 pe_hi = v_f32_mov_dual_group_all_b(p_ev, 0xffffffff, 2, 2, 3, 3, D_W_ALL_DG, 0);
        float64 po_hi = v_f32_mov_dual_group_all_b(p_od, 0xffffffff, 2, 2, 3, 3, D_W_ALL_DG, 0);
        float64 pe_hm = v_f32_mov_vb(v_f32_shuffle_b(pe_hi, m_il_hi, 0, 0), 0,
                                     v_f32_shuffle_b(pe_hi, m_il_lo, 0, 0), is_hi_dg, 0);
        float64 po_hm = v_f32_mov_vb(v_f32_shuffle_b(po_hi, m_il_hi, 0, 0), 0,
                                     v_f32_shuffle_b(po_hi, m_il_lo, 0, 0), is_hi_dg, 0);
        bfloat128 out_hi = as_bfloat128(v_f32_mov_vb(po_hm, 0, pe_hm, is_odd_l, 0));

        v_bf16_st_tnsr((int5){g_start + col0,       tile_base + ti, 0, 0, 0}, tile_scores, out_lo);
        v_bf16_st_tnsr((int5){g_start + col0 + 128, tile_base + ti, 0, 0, 0}, tile_scores, out_hi);
    }
}
