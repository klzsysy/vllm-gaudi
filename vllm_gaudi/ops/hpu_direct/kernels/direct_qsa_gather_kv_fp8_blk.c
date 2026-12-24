// SPDX-License-Identifier: Apache-2.0
// 24-TPC QSA Sparse FlashAttention Unified Per-Block FP8 Main KV Gather into SRAM!
//   - Identical to direct_qsa_gather_kv_fp8.c, PLUS emits per-token BF16 block scales:
//       s_k_sc [1024, B_t*2] BF16 (linear order matching s_S_bf16)
//       s_v_sc [1024, B_t*2] BF16 (linear order matching sm_bf_vlm before non-SW_LINEAR FP8 store)
//     read from packed kv_blk_sc [4, num_blks_p1] FP32 at phys_blk = slot >> 5!
// Grid: [B_t * 256, 1, 1, 1, 1], 24 cores, split_dim = 0.
// VLM footprint: 0 B, strictly 0 VPU LUTs!
#include "direct_common.h"

void main(tensor fp8_k, tensor fp8_v, tensor kv_blk_sc,
          tensor tile_slots, tensor tile_gids, tensor q_pos_hbm,
          tensor s_K_fp8, tensor s_V_fp8, tensor s_rel_pos,
          tensor s_k_sc, tensor s_v_sc,
          int tile_base, int grp_base, int m_sel, int B_t) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = B_t << 8;  // B_t * 256 groups
    const int lim = (end[0] < total) ? end[0] : total;
    const minifloat256 z_f8 = {0};
    const bfloat128 z_bf = {0};

    int cached_ti = -1;
    int cached_base_qp = 0;
    int cached_phys_blk = -1;
    bfloat128 bk0_v = z_bf, bk1_v = z_bf, bv0_v = z_bf, bv1_v = z_bf;

    for (int idx = begin[0]; idx < lim; ++idx) {
        const int ti = idx >> 8;
        const int gi = idx & 255;
        const int g_idx = grp_base + gi;
        const int t_glob = tile_base + ti;
        const int tok0 = gi << 2;
        const int blk256 = tok0 & ~255;
        const int bh0 = ti << 1;
        const int bh1 = bh0 + 1;

        if (ti != cached_ti) {
            cached_ti = ti;
            cached_base_qp = s_i32_ld_g((__global__ int*)gen_addr((int5){0, t_glob, 0, 0, 0}, q_pos_hbm));
        }

        int gid = -1;
        int slot = 0;
        if (g_idx < m_sel) {
            gid = s_i32_ld_g((__global__ int*)gen_addr((int5){g_idx, t_glob, 0, 0, 0}, tile_gids));
            if (gid >= 0) {
                slot = s_i32_ld_g((__global__ int*)gen_addr((int5){g_idx, t_glob, 0, 0, 0}, tile_slots));
            }
        }

        const int loc0 = tok0 & 255;
        const int vr0 = blk256 + ((loc0 & 127) << 1) + (loc0 >> 7);
        const int vr1 = vr0 + 2;
        const int vr2 = vr0 + 4;
        const int vr3 = vr0 + 6;

        if (gid < 0) {
            v_f8_st_tnsr((int5){0, tok0 + 0, bh0, 0, 0}, s_K_fp8, z_f8);
            v_f8_st_tnsr((int5){0, tok0 + 0, bh1, 0, 0}, s_K_fp8, z_f8);
            v_f8_st_tnsr((int5){0, tok0 + 1, bh0, 0, 0}, s_K_fp8, z_f8);
            v_f8_st_tnsr((int5){0, tok0 + 1, bh1, 0, 0}, s_K_fp8, z_f8);
            v_f8_st_tnsr((int5){0, tok0 + 2, bh0, 0, 0}, s_K_fp8, z_f8);
            v_f8_st_tnsr((int5){0, tok0 + 2, bh1, 0, 0}, s_K_fp8, z_f8);
            v_f8_st_tnsr((int5){0, tok0 + 3, bh0, 0, 0}, s_K_fp8, z_f8);
            v_f8_st_tnsr((int5){0, tok0 + 3, bh1, 0, 0}, s_K_fp8, z_f8);
            v_f8_st_tnsr((int5){0, vr0,      bh0, 0, 0}, s_V_fp8, z_f8);
            v_f8_st_tnsr((int5){0, vr0,      bh1, 0, 0}, s_V_fp8, z_f8);
            v_f8_st_tnsr((int5){0, vr1,      bh0, 0, 0}, s_V_fp8, z_f8);
            v_f8_st_tnsr((int5){0, vr1,      bh1, 0, 0}, s_V_fp8, z_f8);
            v_f8_st_tnsr((int5){0, vr2,      bh0, 0, 0}, s_V_fp8, z_f8);
            v_f8_st_tnsr((int5){0, vr2,      bh1, 0, 0}, s_V_fp8, z_f8);
            v_f8_st_tnsr((int5){0, vr3,      bh0, 0, 0}, s_V_fp8, z_f8);
            v_f8_st_tnsr((int5){0, vr3,      bh1, 0, 0}, s_V_fp8, z_f8);
            for (int r = 0; r < 4; ++r) {
                s_i16_st_g((__global__ short*)gen_addr((int5){tok0 + r, ti,  0, 0, 0}, s_rel_pos), (short)32767);
            }
            v_bf16_st_tnsr_partial((int5){tok0, bh0, 0, 0, 0}, s_k_sc, z_bf, 3, 0);
            v_bf16_st_tnsr_partial((int5){tok0, bh1, 0, 0, 0}, s_k_sc, z_bf, 3, 0);
            v_bf16_st_tnsr_partial((int5){tok0, bh0, 0, 0, 0}, s_v_sc, z_bf, 3, 0);
            v_bf16_st_tnsr_partial((int5){tok0, bh1, 0, 0, 0}, s_v_sc, z_bf, 3, 0);
            continue;
        }

        // Issue ALL 16 FP8 HBM loads upfront + L0D/VRF-cached load of per-block scales (phys_blk = slot >> 5)!
        const int phys_blk = slot >> 5;
        if (phys_blk != cached_phys_blk) {
            cached_phys_blk = phys_blk;
            const float64 sc_v = v_f32_ld_tnsr_b((int5){0, phys_blk, 0, 0, 0}, kv_blk_sc);
            const float64 kf0 = d_bcast_lane64(sc_v, 0);
            const float64 kf1 = d_bcast_lane64(sc_v, 1);
            const float64 vf0 = d_bcast_lane64(sc_v, 2);
            const float64 vf1 = d_bcast_lane64(sc_v, 3);
            bk0_v = v_convert_f32_to_bf16_all_b((float128){kf0, kf0}, SW_RHNE, z_bf, 1, 0);
            bk1_v = v_convert_f32_to_bf16_all_b((float128){kf1, kf1}, SW_RHNE, z_bf, 1, 0);
            bv0_v = v_convert_f32_to_bf16_all_b((float128){vf0, vf0}, SW_RHNE, z_bf, 1, 0);
            bv1_v = v_convert_f32_to_bf16_all_b((float128){vf1, vf1}, SW_RHNE, z_bf, 1, 0);
        }

        minifloat256 k00 = v_f8_ld_tnsr_b((int5){0, 0, 0, slot, 0}, fp8_k);
        minifloat256 k10 = v_f8_ld_tnsr_b((int5){0, 1, 0, slot, 0}, fp8_k);
        minifloat256 k01 = v_f8_ld_tnsr_b((int5){0, 0, 1, slot, 0}, fp8_k);
        minifloat256 k11 = v_f8_ld_tnsr_b((int5){0, 1, 1, slot, 0}, fp8_k);
        minifloat256 k02 = v_f8_ld_tnsr_b((int5){0, 0, 2, slot, 0}, fp8_k);
        minifloat256 k12 = v_f8_ld_tnsr_b((int5){0, 1, 2, slot, 0}, fp8_k);
        minifloat256 k03 = v_f8_ld_tnsr_b((int5){0, 0, 3, slot, 0}, fp8_k);
        minifloat256 k13 = v_f8_ld_tnsr_b((int5){0, 1, 3, slot, 0}, fp8_k);

        minifloat256 v00 = v_f8_ld_tnsr_b((int5){0, 0, 0, slot, 0}, fp8_v);
        minifloat256 v10 = v_f8_ld_tnsr_b((int5){0, 1, 0, slot, 0}, fp8_v);
        minifloat256 v01 = v_f8_ld_tnsr_b((int5){0, 0, 1, slot, 0}, fp8_v);
        minifloat256 v11 = v_f8_ld_tnsr_b((int5){0, 1, 1, slot, 0}, fp8_v);
        minifloat256 v02 = v_f8_ld_tnsr_b((int5){0, 0, 2, slot, 0}, fp8_v);
        minifloat256 v12 = v_f8_ld_tnsr_b((int5){0, 1, 2, slot, 0}, fp8_v);
        minifloat256 v03 = v_f8_ld_tnsr_b((int5){0, 0, 3, slot, 0}, fp8_v);
        minifloat256 v13 = v_f8_ld_tnsr_b((int5){0, 1, 3, slot, 0}, fp8_v);

        const int d0 = (gid << 2) - cached_base_qp;
        const short r0 = (d0 < -32767) ? (short)(-32767) : ((d0 > 32766) ? (short)32767 : (short)d0);
        const short r1 = (d0 + 1 < -32767) ? (short)(-32767) : ((d0 + 1 > 32766) ? (short)32767 : (short)(d0 + 1));
        const short r2 = (d0 + 2 < -32767) ? (short)(-32767) : ((d0 + 2 > 32766) ? (short)32767 : (short)(d0 + 2));
        const short r3 = (d0 + 3 < -32767) ? (short)(-32767) : ((d0 + 3 > 32766) ? (short)32767 : (short)(d0 + 3));

        v_f8_st_tnsr((int5){0, tok0 + 0, bh0, 0, 0}, s_K_fp8, k00);
        v_f8_st_tnsr((int5){0, tok0 + 0, bh1, 0, 0}, s_K_fp8, k10);
        v_f8_st_tnsr((int5){0, tok0 + 1, bh0, 0, 0}, s_K_fp8, k01);
        v_f8_st_tnsr((int5){0, tok0 + 1, bh1, 0, 0}, s_K_fp8, k11);
        v_f8_st_tnsr((int5){0, tok0 + 2, bh0, 0, 0}, s_K_fp8, k02);
        v_f8_st_tnsr((int5){0, tok0 + 2, bh1, 0, 0}, s_K_fp8, k12);
        v_f8_st_tnsr((int5){0, tok0 + 3, bh0, 0, 0}, s_K_fp8, k03);
        v_f8_st_tnsr((int5){0, tok0 + 3, bh1, 0, 0}, s_K_fp8, k13);

        v_f8_st_tnsr((int5){0, vr0, bh0, 0, 0}, s_V_fp8, v00);
        v_f8_st_tnsr((int5){0, vr0, bh1, 0, 0}, s_V_fp8, v10);
        v_f8_st_tnsr((int5){0, vr1, bh0, 0, 0}, s_V_fp8, v01);
        v_f8_st_tnsr((int5){0, vr1, bh1, 0, 0}, s_V_fp8, v11);
        v_f8_st_tnsr((int5){0, vr2, bh0, 0, 0}, s_V_fp8, v02);
        v_f8_st_tnsr((int5){0, vr2, bh1, 0, 0}, s_V_fp8, v12);
        v_f8_st_tnsr((int5){0, vr3, bh0, 0, 0}, s_V_fp8, v03);
        v_f8_st_tnsr((int5){0, vr3, bh1, 0, 0}, s_V_fp8, v13);

        s_i16_st_g((__global__ short*)gen_addr((int5){tok0 + 0, ti, 0, 0, 0}, s_rel_pos), r0);
        s_i16_st_g((__global__ short*)gen_addr((int5){tok0 + 1, ti, 0, 0, 0}, s_rel_pos), r1);
        s_i16_st_g((__global__ short*)gen_addr((int5){tok0 + 2, ti, 0, 0, 0}, s_rel_pos), r2);
        s_i16_st_g((__global__ short*)gen_addr((int5){tok0 + 3, ti, 0, 0, 0}, s_rel_pos), r3);

        v_bf16_st_tnsr_partial((int5){tok0, bh0, 0, 0, 0}, s_k_sc, bk0_v, 3, 0);
        v_bf16_st_tnsr_partial((int5){tok0, bh1, 0, 0, 0}, s_k_sc, bk1_v, 3, 0);
        v_bf16_st_tnsr_partial((int5){tok0, bh0, 0, 0, 0}, s_v_sc, bv0_v, 3, 0);
        v_bf16_st_tnsr_partial((int5){tok0, bh1, 0, 0, 0}, s_v_sc, bv1_v, 3, 0);
    }
}
