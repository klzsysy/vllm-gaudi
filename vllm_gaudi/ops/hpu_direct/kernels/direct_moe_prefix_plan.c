// SPDX-License-Identifier: Apache-2.0
// 1-TPC Fully-Vectorized 64-Lane SRAM Prefix Sum & Bucketed Row-Offset Planner (~1 us!).
// Strictly ZERO intra-kernel SRAM read-after-write hazards: all intermediate prefix sums
// stay in 6 KiB VLM (pp_co[24]) and VRF registers — cnt, row_off, core_off are write-only!
//
// Tensors (all in SRAM):
//   hist:     [256, 24] INT32   (input: per-core counts)
//   cnt:      [256] INT32       (output: total tokens per expert)
//   core_off: [256, 24] INT32   (output: global starting row per (expert, core))
//   row_off:  [256] INT32       (output: global starting row per expert)
#include "direct_common.h"

__local__ int64 pp_co[24];  // 6 KiB VLM: per-core prefix offsets for current 64-expert group

static inline uchar256 pp_g8_shift_mask(uint64 l8, uint64 grp, unsigned int step) {
    uint64 src = (l8 - step) & 7u;
    return (uchar256)((src | grp | 0x80u) * 0x01010101u);
}

void main(tensor hist, tensor cnt, tensor core_off, tensor row_off,
          int E, int n_cores, int tile_step, int max_tile) {
    (void)max_tile;  // max_tile is always a multiple of power-of-2 tile_step (e.g. 512, 32)
    const int64 lid_i = (int64)read_lane_id_4b_b();
    const uint64 lid = as_uint64(lid_i);
    const uint64 l8 = lid & 7u;
    const uint64 grp = (lid & 8u) << 2;
    const int64 l8_i = (int64)l8;
    const int64 l16_i = (int64)(lid & 15u);

    // Strictly within-8-lane-group shifts (bit5 = grp constant per 8-lane group!)
    const uchar256 m1 = pp_g8_shift_mask(l8, grp, 1u);
    const uchar256 m2 = pp_g8_shift_mask(l8, grp, 2u);
    const uchar256 m4 = pp_g8_shift_mask(l8, grp, 4u);
    const uchar256 m_l7  = (uchar256)(uint64)0x87878787u;  // lane 7 (end of grp 0) of each DG
    const uchar256 m_l15 = (uchar256)(uint64)0xA7A7A7A7u;  // lane 15 (end of grp 1) of each DG

    const bool64 p1 = v_i32_cmp_geq_b(l8_i, 1, 0, (bool64){0}, 1, 0);
    const bool64 p2 = v_i32_cmp_geq_b(l8_i, 2, 0, (bool64){0}, 1, 0);
    const bool64 p4 = v_i32_cmp_geq_b(l8_i, 4, 0, (bool64){0}, 1, 0);
    const bool64 p8 = v_i32_cmp_geq_b(l16_i, 8, 0, (bool64){0}, 1, 0);
    const bool64 is_dg1 = v_i32_cmp_geq_b(lid_i, 16, 0, (bool64){0}, 1, 0) &
                          v_i32_cmp_less_b(lid_i, 32, 0, (bool64){0}, 1, 0);
    const bool64 is_dg2 = v_i32_cmp_geq_b(lid_i, 32, 0, (bool64){0}, 1, 0) &
                          v_i32_cmp_less_b(lid_i, 48, 0, (bool64){0}, 1, 0);
    const bool64 is_dg3 = v_i32_cmp_geq_b(lid_i, 48, 0, (bool64){0}, 1, 0);

    const int ts_m1 = tile_step - 1;
    const int ts_mask = ~ts_m1;
    int64 cur_vec = 0;

    for (int e0 = 0; e0 < E; e0 += 64) {
        // 1. Vectorized prefix sum across cores in VLM (read-only from hist).
        int64 acc = 0;
        for (int c = 0; c < n_cores; ++c) {
            pp_co[c] = acc;
            int64 h = v_i32_ld_tnsr_b((int5){e0, c, 0, 0, 0}, hist);
            acc = acc + h;
        }
        v_i32_st_tnsr((int5){e0, 0, 0, 0, 0}, cnt, acc);

        // 2. Vectorized 64-lane exclusive prefix sum of padded bucket rows (0 SRAM reads!).
        int64 pos_acc = v_i32_max_b(acc, 0, 0, 0, 1, 0);
        int64 pad = (pos_acc + ts_m1) & ts_mask;
        int64 ps = pad;
        ps = v_i32_add_vb(ps, as_int64(v_f32_shuffle_b(as_float64(ps), m1, 0, 0)), 0, ps, p1, 0);
        ps = v_i32_add_vb(ps, as_int64(v_f32_shuffle_b(as_float64(ps), m2, 0, 0)), 0, ps, p2, 0);
        ps = v_i32_add_vb(ps, as_int64(v_f32_shuffle_b(as_float64(ps), m4, 0, 0)), 0, ps, p4, 0);
        int64 g0_sum = as_int64(v_f32_shuffle_b(as_float64(ps), m_l7, 0, 0));
        ps = v_i32_add_vb(ps, g0_sum, 0, ps, p8, 0);

        uint64 dg_sum = as_uint64(v_f32_shuffle_b(as_float64(ps), m_l15, 0, 0));
        int64 s0 = as_int64(v_u32_mov_dual_group_all_b(dg_sum, 0xffffffff, 0, 0, 0, 0, D_W_ALL_DG, 0));
        int64 s1 = as_int64(v_u32_mov_dual_group_all_b(dg_sum, 0xffffffff, 1, 1, 1, 1, D_W_ALL_DG, 0));
        int64 s2 = as_int64(v_u32_mov_dual_group_all_b(dg_sum, 0xffffffff, 2, 2, 2, 2, D_W_ALL_DG, 0));
        int64 s3 = as_int64(v_u32_mov_dual_group_all_b(dg_sum, 0xffffffff, 3, 3, 3, 3, D_W_ALL_DG, 0));

        int64 dg_off = 0;
        int64 s01 = s0 + s1;
        int64 s012 = s01 + s2;
        dg_off = v_i32_mov_vb(s0,   0, dg_off, is_dg1, 0);
        dg_off = v_i32_mov_vb(s01,  0, dg_off, is_dg2, 0);
        dg_off = v_i32_mov_vb(s012, 0, dg_off, is_dg3, 0);

        int64 ro = cur_vec + (ps + dg_off - pad);
        cur_vec = cur_vec + (s012 + s3);
        v_i32_st_tnsr((int5){e0, 0, 0, 0, 0}, row_off, ro);

        // 3. Add row_off to per-core offsets directly from VLM & write core_off once!
        for (int c = 0; c < n_cores; ++c) {
            v_i32_st_tnsr((int5){e0, c, 0, 0, 0}, core_off, pp_co[c] + ro);
        }
    }
}
