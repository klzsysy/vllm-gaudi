// SPDX-License-Identifier: Apache-2.0
// 24-TPC Direct Decode State Scatter (GDN conv/ssm, PLE conv/hist, QSA compress blk/ring)!
// Strictly single-dtype per tensor argument!
//   mode == 0: Generic 256B-chunk row scatter (BF16/FP32 viewed as BF16):
//              src_bf16 [n128*128, M] -> dst_bf16 [n128*128, num_slots] at (store_slots[m] % num_slots)!
//   mode == 1: QSA Compress Block + Ring Scatter:
//              comp_blk_bf16 [128, 32, B] -> comp_cache_bf16 [128, 32, num_blks_p1] at phys_blk_i32[b],
//              ring_k_bf16 [512, M] -> raw_ring_bf16 [512, num_slots] & ring_p_i32 [12, M] -> pos_ring_i32 [12, num_slots] at store_slots[m]!
//   mode == 2: PLE history scatter: ring_p_i32 [2, M] -> pos_ring_i32 [2, num_slots] at store_slots[m]!
#include "direct_common.h"

void main(tensor src_bf16, tensor dst_bf16, tensor store_slots_i32,
          tensor comp_blk_bf16, tensor phys_blk_i32, tensor comp_cache_bf16,
          tensor ring_p_i32, tensor pos_ring_i32,
          int mode, int M, int num_slots, int n128, int B, int num_blks_p1) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();

    if (mode == 0) {
        const int total = M * n128;
        const int lim = (end[0] < total) ? end[0] : total;
        for (int wid = begin[0]; wid < lim; ++wid) {
            const int m = wid / n128;
            const int j = wid - m * n128;
            int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, store_slots_i32));
            if (slot < 0) slot = 0;
            while (slot >= num_slots) slot -= num_slots;
            bfloat128 v = v_bf16_ld_tnsr_b((int5){j << 7, m, 0, 0, 0}, src_bf16);
            v_bf16_st_tnsr((int5){j << 7, slot, 0, 0, 0}, dst_bf16, v);
        }
        return;
    }

    if (mode == 1) {
        const int b32 = B * 32;
        const int total = b32 + M;
        const int lim = (end[0] < total) ? end[0] : total;
        for (int wid = begin[0]; wid < lim; ++wid) {
            if (wid < b32) {
                const int b = wid >> 5;
                const int g = wid & 31;
                int pb = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, phys_blk_i32));
                if (pb >= 0 && pb < num_blks_p1) {
                    bfloat128 v = v_bf16_ld_tnsr_b((int5){0, g, b, 0, 0}, comp_blk_bf16);
                    v_bf16_st_tnsr((int5){0, g, pb, 0, 0}, comp_cache_bf16, v);
                }
            } else {
                const int m = wid - b32;
                int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, store_slots_i32));
                if (slot < 0) slot = 0;
                while (slot >= num_slots) slot -= num_slots;
                for (int j = 0; j < 4; ++j) {
                    bfloat128 rk = v_bf16_ld_tnsr_b((int5){j << 7, m, 0, 0, 0}, src_bf16);
                    v_bf16_st_tnsr((int5){j << 7, slot, 0, 0, 0}, dst_bf16, rk);
                }
                int64 rp = v_i32_ld_tnsr_b((int5){0, m, 0, 0, 0}, ring_p_i32);
                v_i32_st_tnsr_partial((int5){0, slot, 0, 0, 0}, pos_ring_i32, rp, 11, 0);
            }
        }
        return;
    }

    // mode == 2: PLE history [2, M] -> [2, num_slots]
    const int lim = (end[0] < M) ? end[0] : M;
    for (int m = begin[0]; m < lim; ++m) {
        int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, store_slots_i32));
        if (slot < 0) slot = 0;
        while (slot >= num_slots) slot -= num_slots;
        int64 hv = v_i32_ld_tnsr_b((int5){0, m, 0, 0, 0}, ring_p_i32);
        v_i32_st_tnsr_partial((int5){0, slot, 0, 0, 0}, pos_ring_i32, hv, 1, 0);
    }
}
