// 24-core slice-parallel Gaudi2 TPC-C pigeonhole tile packer + inverse slot mapper (0-LUT, 0-sqz).
//
// Partitions `topk_flat [N]` across `num_workers = 24` disjoint input slices `[s_lo, s_hi)` (~2,731
// items/core at T=8192) using precomputed exact per-(worker, expert) write offsets `worker_starts`
// stored in 1-cycle Scalar Local Memory (SLM), issuing 8x pipelined global loads per iteration.
// Every output slot in both `grid_flat_p1` and `orig_slot_flat` has a strictly unique owner core.
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   topk_flat:      [N] INT32
//   worker_starts:  [num_experts, num_workers] INT32  (PyTorch [num_workers, num_experts])
//   counts:         [num_experts] INT32
//   tile_starts:    [num_experts] INT32
//   tiles_per_e:    [num_experts] INT32
//
// Outputs:
//   grid_flat_p1:   [m_tiles * tile_sz] INT32
//   orig_slot_flat: [N] INT32

#define EMIT_ITEM(IDX, EID_RAW) do { \
    int _e = (EID_RAW); \
    if (_e < 0) _e = 0; \
    if (_e >= num_experts) _e = num_experts - 1; \
    const unsigned int _slm = (unsigned int)(_e << 2); \
    const int _pos = s_i32_ld_l(_slm, 0, 0, 1, 0); \
    s_i32_st_l(_slm, _pos + 1, 0, 1, 0); \
    s_i32_st_g((__global__ int*)gen_addr((int5){_pos, 0, 0, 0, 0}, grid_flat_p1), (IDX) + 1, 0, 1, 0); \
    s_i32_st_g((__global__ int*)gen_addr((int5){(IDX), 0, 0, 0, 0}, orig_slot_flat), _pos, 0, 1, 0); \
} while (0)

void main(tensor topk_flat, tensor worker_starts, tensor counts,
          tensor tile_starts, tensor tiles_per_e,
          tensor grid_flat_p1, tensor orig_slot_flat,
          int total_items, int num_experts, int num_workers,
          int slice_len, int tile_sz, int m_tiles) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();

    for (int w = begin[0]; w < end[0] && w < num_workers; ++w) {
        // 1. Zero disjoint per-expert tile padding slots owned by worker w.
        for (int e = w; e < num_experts; e += num_workers) {
            const int ts = s_i32_ld_g((__global__ int*)gen_addr((int5){e, 0, 0, 0, 0}, tile_starts));
            const int te = s_i32_ld_g((__global__ int*)gen_addr((int5){e, 0, 0, 0, 0}, tiles_per_e));
            const int ce = s_i32_ld_g((__global__ int*)gen_addr((int5){e, 0, 0, 0, 0}, counts));
            const int pad_lo = ts * tile_sz + ce;
            const int pad_hi = (ts + te) * tile_sz;
            for (int p = pad_lo; p < pad_hi; ++p) {
                s_i32_st_g((__global__ int*)gen_addr((int5){p, 0, 0, 0, 0}, grid_flat_p1), 0, 0, 1, 0);
            }
        }

        // 2. Worker 0 zeroes unused tail tiles [used_tiles * tile_sz, m_tiles * tile_sz) via 64-wide VPU.
        if (w == 0) {
            const int last_e = num_experts - 1;
            const int used_tiles =
                s_i32_ld_g((__global__ int*)gen_addr((int5){last_e, 0, 0, 0, 0}, tile_starts)) +
                s_i32_ld_g((__global__ int*)gen_addr((int5){last_e, 0, 0, 0, 0}, tiles_per_e));
            for (int p = used_tiles * tile_sz; p < m_tiles * tile_sz; p += 64) {
                v_i32_st_tnsr((int5){p, 0, 0, 0, 0}, grid_flat_p1, 0);
            }
        }

        const int s_lo = w * slice_len;
        if (s_lo >= total_items) {
            continue;
        }
        int s_hi = s_lo + slice_len;
        if (s_hi > total_items) {
            s_hi = total_items;
        }

        // 3. Stage per-expert write pointers for worker w in 1-cycle SLM.
        for (int e = 0; e < num_experts; ++e) {
            const int ws = s_i32_ld_g((__global__ int*)gen_addr((int5){e, w, 0, 0, 0}, worker_starts));
            s_i32_st_l((unsigned int)(e << 2), ws, 0, 1, 0);
        }

        // 4. 8x pipelined scan over worker w's disjoint input slice [s_lo, s_hi).
        int idx = s_lo;
        for (; idx + 7 < s_hi; idx += 8) {
            const int e0 = s_i32_ld_g((__global__ int*)gen_addr((int5){idx + 0, 0, 0, 0, 0}, topk_flat));
            const int e1 = s_i32_ld_g((__global__ int*)gen_addr((int5){idx + 1, 0, 0, 0, 0}, topk_flat));
            const int e2 = s_i32_ld_g((__global__ int*)gen_addr((int5){idx + 2, 0, 0, 0, 0}, topk_flat));
            const int e3 = s_i32_ld_g((__global__ int*)gen_addr((int5){idx + 3, 0, 0, 0, 0}, topk_flat));
            const int e4 = s_i32_ld_g((__global__ int*)gen_addr((int5){idx + 4, 0, 0, 0, 0}, topk_flat));
            const int e5 = s_i32_ld_g((__global__ int*)gen_addr((int5){idx + 5, 0, 0, 0, 0}, topk_flat));
            const int e6 = s_i32_ld_g((__global__ int*)gen_addr((int5){idx + 6, 0, 0, 0, 0}, topk_flat));
            const int e7 = s_i32_ld_g((__global__ int*)gen_addr((int5){idx + 7, 0, 0, 0, 0}, topk_flat));
            EMIT_ITEM(idx + 0, e0);
            EMIT_ITEM(idx + 1, e1);
            EMIT_ITEM(idx + 2, e2);
            EMIT_ITEM(idx + 3, e3);
            EMIT_ITEM(idx + 4, e4);
            EMIT_ITEM(idx + 5, e5);
            EMIT_ITEM(idx + 6, e6);
            EMIT_ITEM(idx + 7, e7);
        }
        for (; idx < s_hi; ++idx) {
            const int e0 = s_i32_ld_g((__global__ int*)gen_addr((int5){idx, 0, 0, 0, 0}, topk_flat));
            EMIT_ITEM(idx, e0);
        }
    }
}
