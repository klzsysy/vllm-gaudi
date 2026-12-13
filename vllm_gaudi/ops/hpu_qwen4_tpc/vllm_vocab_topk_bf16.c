// 24-core Gaudi2 TPC-C Exact Top-K (k=64 or 256) over large BF16 vocabulary logits [R, V].
// Replaces slow generic torch.topk(k=64) on [BS*(1+K), 248320] (0.52-2.62 ms) AND eliminates the
// logits.index_select(0, row_indices) HBM copy by indexing rows directly on-chip.
// Uses 0 B VLM and 0 VPU LUT instructions via 6-pass signed-order short128 3-bit radix +
// exact-k hardware stream compaction (v_f32_st_tnsr_sqz / v_i32_st_tnsr_sqz).
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   logits:      [V, num_rows_in] BF16  (PyTorch [num_rows_in, V], V % 128 == 0, V <= 524288)
//   row_indices: [R] INT32              (PyTorch [R], row index in [0, num_rows_in-1])
//
// Outputs (unsorted exact Top-K set; caller sorts tiny [R, k_cap] in ~10 us):
//   top_vals:    [k_cap, R] FP32        (PyTorch [R, k_cap])
//   top_idx:     [k_cap, R] INT32       (PyTorch [R, k_cap])

// Exact 64-lane inclusive prefix sum of int32 vector x in pure VPU registers (0-LUT).
static inline int64 prefix_sum_64(
    int64 x, uint64 lane_u, uint64 l8, uint64 l16,
    uchar256 m1, uchar256 m2, uchar256 m4, uchar256 m7) {
    const int W_ALL = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x = v_i32_add_vb(x, (int64)v_f32_shuffle_b((float64)x, m1, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 1u, 0, (bool64){0}, 1, 0), 0);
    x = v_i32_add_vb(x, (int64)v_f32_shuffle_b((float64)x, m2, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 2u, 0, (bool64){0}, 1, 0), 0);
    x = v_i32_add_vb(x, (int64)v_f32_shuffle_b((float64)x, m4, 0, 0), 0, x, v_u32_cmp_geq_b(l8, 4u, 0, (bool64){0}, 1, 0), 0);
    int64 g8_tot = (int64)v_f32_shuffle_b((float64)x, m7, 0, 0);
    int64 swap8 = v_i32_mov_group_b(g8_tot, 0xffffffff, 0x3f, g8_tot, 1, 0);
    x = v_i32_add_vb(x, swap8, 0, x, v_u32_cmp_geq_b(l16, 8u, 0, (bool64){0}, 1, 0), 0);
    int64 dg_tot = g8_tot + swap8;
    int64 t0 = v_i32_mov_dual_group_all_b(dg_tot, 0xffffffff, 0, 0, 0, 0, W_ALL, 0);
    int64 t1 = v_i32_mov_dual_group_all_b(dg_tot, 0xffffffff, 1, 1, 1, 1, W_ALL, 0);
    int64 t2 = v_i32_mov_dual_group_all_b(dg_tot, 0xffffffff, 2, 2, 2, 2, W_ALL, 0);
    x = v_i32_add_vb(x, t0, 0, x, v_u32_cmp_geq_b(lane_u, 16u, 0, (bool64){0}, 1, 0), 0);
    x = v_i32_add_vb(x, t1, 0, x, v_u32_cmp_geq_b(lane_u, 32u, 0, (bool64){0}, 1, 0), 0);
    x = v_i32_add_vb(x, t2, 0, x, v_u32_cmp_geq_b(lane_u, 48u, 0, (bool64){0}, 1, 0), 0);
    return x;
}

// Monotonic bijection: BF16 bit pattern -> signed int16 (with -0.0 normalized to +0.0).
static inline short128 bf16_to_ord16(bfloat128 x) {
    short128 raw = (short128)x;
    bool128 is_neg0 = v_i16_cmp_eq_b(raw, (short)0x8000, 0, (bool128){0}, 1, 0);
    raw = v_i16_mov_vb((short)0, 0, raw, is_neg0, 0);
    bool128 neg = v_i16_cmp_less_b(raw, (short)0, 0, (bool128){0}, 1, 0);
    short128 flipped = raw ^ (short)0x7FFF;
    return v_i16_mov_vb(flipped, 0, raw, neg, 0);
}

// Inverse bijection: signed int16 order -> BF16 bit pattern -> FP32 float64 (broadcast).
static inline float64 ord16_to_f32(short128 ord) {
    bool128 neg = v_i16_cmp_less_b(ord, (short)0, 0, (bool128){0}, 1, 0);
    short128 raw = v_i16_mov_vb(ord ^ (short)0x7FFF, 0, ord, neg, 0);
    float128 fp = v_convert_bf16_to_f32_all_b((bfloat128)raw, 0, (float128){0}, 1, 0);
    return fp.v1;
}

void main(tensor logits, tensor row_indices, tensor top_vals, tensor top_idx,
          int num_rows_out, int num_rows_in, int vocab_size, int k_cap) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const uint64 lane_u = read_lane_id_4b_b();
    const int64 lane_i = (int64)lane_u;
    const uint64 l8 = lane_u & 7u;
    const uint64 l16 = lane_u & 15u;
    const uint64 grp_bit = (lane_u & 8u) << 2;
    const uint64 s1 = v_u32_sub_vb(l8, 1u, 0, 0u, v_u32_cmp_geq_b(l8, 1u, 0, (bool64){0}, 1, 0), 0);
    const uint64 s2 = v_u32_sub_vb(l8, 2u, 0, 0u, v_u32_cmp_geq_b(l8, 2u, 0, (bool64){0}, 1, 0), 0);
    const uint64 s4 = v_u32_sub_vb(l8, 4u, 0, 0u, v_u32_cmp_geq_b(l8, 4u, 0, (bool64){0}, 1, 0), 0);
    const uchar256 m1 = (uchar256)(((s1 | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m2 = (uchar256)(((s2 | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m4 = (uchar256)(((s4 | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m7 = (uchar256)(((7u | grp_bit | 0x80u)) * 0x01010101u);

    // Exact lane index map matching v_bf16_ld_tnsr_b -> v_convert_bf16_to_f32_all_b(..., 0).
    const float64 lf0 = v_convert_i32_to_f32_b(lane_i, 0, 0, 1, 0);
    const float64 lf1 = v_convert_i32_to_f32_b(lane_i + 64, 0, 0, 1, 0);
    const bfloat128 lin_id_bf = v_convert_f32_to_bf16_all_b(
        (float128){lf0, lf1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
    const float128 perm_id_f = v_convert_bf16_to_f32_all_b(lin_id_bf, 0, (float128){0}, 1, 0);
    const int64 off_v1 = v_convert_f32_to_i32_b(perm_id_f.v1, SW_RHNE, 0, 1, 0);
    const int64 off_v2 = v_convert_f32_to_i32_b(perm_id_f.v2, SW_RHNE, 0, 1, 0);

    const int nvec128 = vocab_size >> 7;
    const int k_bytes = k_cap * 4;
    const short k_cap_s = (short)k_cap;

    for (int r = begin[0]; r < end[0] && r < num_rows_out; ++r) {
        int src_r = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, row_indices));
        if (src_r < 0) src_r = 0;
        if (src_r >= num_rows_in) src_r = num_rows_in - 1;

        // Pass 0: sign bit (bit 15) -> decide whether k-th largest is >= 0 or < 0.
        // Use 4-way unrolled short128 accumulators (nvec128 <= 4096 -> max per-lane count <= 4096 < 32767).
        short128 thresh = (short)(-32768);
        {
            short128 p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            int v = 0;
            for (; v + 3 < nvec128; v += 4) {
                short128 o0 = bf16_to_ord16(v_bf16_ld_tnsr_b((int5){(v + 0) << 7, src_r, 0, 0, 0}, logits));
                short128 o1 = bf16_to_ord16(v_bf16_ld_tnsr_b((int5){(v + 1) << 7, src_r, 0, 0, 0}, logits));
                short128 o2 = bf16_to_ord16(v_bf16_ld_tnsr_b((int5){(v + 2) << 7, src_r, 0, 0, 0}, logits));
                short128 o3 = bf16_to_ord16(v_bf16_ld_tnsr_b((int5){(v + 3) << 7, src_r, 0, 0, 0}, logits));
                p0 = v_i16_add_vb(p0, (short)1, 0, p0, v_i16_cmp_geq_b(o0, (short)0, 0, (bool128){0}, 1, 0), 0);
                p1 = v_i16_add_vb(p1, (short)1, 0, p1, v_i16_cmp_geq_b(o1, (short)0, 0, (bool128){0}, 1, 0), 0);
                p2 = v_i16_add_vb(p2, (short)1, 0, p2, v_i16_cmp_geq_b(o2, (short)0, 0, (bool128){0}, 1, 0), 0);
                p3 = v_i16_add_vb(p3, (short)1, 0, p3, v_i16_cmp_geq_b(o3, (short)0, 0, (bool128){0}, 1, 0), 0);
            }
            for (; v < nvec128; ++v) {
                short128 o0 = bf16_to_ord16(v_bf16_ld_tnsr_b((int5){v << 7, src_r, 0, 0, 0}, logits));
                p0 = v_i16_add_vb(p0, (short)1, 0, p0, v_i16_cmp_geq_b(o0, (short)0, 0, (bool128){0}, 1, 0), 0);
            }
            int128 t = v_convert_i16_to_i32_all_b((p0 + p1) + (p2 + p3), 0, (int128){0}, 1, 0);
            int64 cnt = v_i32_reduce_nolut_add(t.v1 + t.v2);
            thresh = v_i16_mov_vb((short)0, 0, thresh,
                                  v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){cnt, cnt}, 0, (short128){0}, 1, 0),
                                                  k_cap_s, 0, (bool128){0}, 1, 0), 0);
        }

        // Passes 1..5: 3-bit radix over remaining 15 bits (shifts 12, 9, 6, 3, 0).
        for (int shift = 12; shift >= 0; shift -= 3) {
            short128 c1 = thresh | (short)(1 << shift);
            short128 c2 = thresh | (short)(2 << shift);
            short128 c3 = thresh | (short)(3 << shift);
            short128 c4 = thresh | (short)(4 << shift);
            short128 c5 = thresh | (short)(5 << shift);
            short128 c6 = thresh | (short)(6 << shift);
            short128 c7 = thresh | (short)(7 << shift);
            short128 n1 = 0, n2 = 0, n3 = 0, n4 = 0, n5 = 0, n6 = 0, n7 = 0;
            for (int v = 0; v < nvec128; ++v) {
                short128 sv = bf16_to_ord16(v_bf16_ld_tnsr_b((int5){v << 7, src_r, 0, 0, 0}, logits));
                n1 = v_i16_add_vb(n1, (short)1, 0, n1, v_i16_cmp_geq_b(sv, c1, 0, (bool128){0}, 1, 0), 0);
                n2 = v_i16_add_vb(n2, (short)1, 0, n2, v_i16_cmp_geq_b(sv, c2, 0, (bool128){0}, 1, 0), 0);
                n3 = v_i16_add_vb(n3, (short)1, 0, n3, v_i16_cmp_geq_b(sv, c3, 0, (bool128){0}, 1, 0), 0);
                n4 = v_i16_add_vb(n4, (short)1, 0, n4, v_i16_cmp_geq_b(sv, c4, 0, (bool128){0}, 1, 0), 0);
                n5 = v_i16_add_vb(n5, (short)1, 0, n5, v_i16_cmp_geq_b(sv, c5, 0, (bool128){0}, 1, 0), 0);
                n6 = v_i16_add_vb(n6, (short)1, 0, n6, v_i16_cmp_geq_b(sv, c6, 0, (bool128){0}, 1, 0), 0);
                n7 = v_i16_add_vb(n7, (short)1, 0, n7, v_i16_cmp_geq_b(sv, c7, 0, (bool128){0}, 1, 0), 0);
            }
            int128 t1 = v_convert_i16_to_i32_all_b(n1, 0, (int128){0}, 1, 0);
            int128 t2 = v_convert_i16_to_i32_all_b(n2, 0, (int128){0}, 1, 0);
            int128 t3 = v_convert_i16_to_i32_all_b(n3, 0, (int128){0}, 1, 0);
            int128 t4 = v_convert_i16_to_i32_all_b(n4, 0, (int128){0}, 1, 0);
            int128 t5 = v_convert_i16_to_i32_all_b(n5, 0, (int128){0}, 1, 0);
            int128 t6 = v_convert_i16_to_i32_all_b(n6, 0, (int128){0}, 1, 0);
            int128 t7 = v_convert_i16_to_i32_all_b(n7, 0, (int128){0}, 1, 0);
            int64 r1 = v_i32_reduce_nolut_add(t1.v1 + t1.v2);
            int64 r2 = v_i32_reduce_nolut_add(t2.v1 + t2.v2);
            int64 r3 = v_i32_reduce_nolut_add(t3.v1 + t3.v2);
            int64 r4 = v_i32_reduce_nolut_add(t4.v1 + t4.v2);
            int64 r5 = v_i32_reduce_nolut_add(t5.v1 + t5.v2);
            int64 r6 = v_i32_reduce_nolut_add(t6.v1 + t6.v2);
            int64 r7 = v_i32_reduce_nolut_add(t7.v1 + t7.v2);
            thresh = v_i16_mov_vb(c1, 0, thresh, v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){r1, r1}, 0, (short128){0}, 1, 0), k_cap_s, 0, (bool128){0}, 1, 0), 0);
            thresh = v_i16_mov_vb(c2, 0, thresh, v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){r2, r2}, 0, (short128){0}, 1, 0), k_cap_s, 0, (bool128){0}, 1, 0), 0);
            thresh = v_i16_mov_vb(c3, 0, thresh, v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){r3, r3}, 0, (short128){0}, 1, 0), k_cap_s, 0, (bool128){0}, 1, 0), 0);
            thresh = v_i16_mov_vb(c4, 0, thresh, v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){r4, r4}, 0, (short128){0}, 1, 0), k_cap_s, 0, (bool128){0}, 1, 0), 0);
            thresh = v_i16_mov_vb(c5, 0, thresh, v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){r5, r5}, 0, (short128){0}, 1, 0), k_cap_s, 0, (bool128){0}, 1, 0), 0);
            thresh = v_i16_mov_vb(c6, 0, thresh, v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){r6, r6}, 0, (short128){0}, 1, 0), k_cap_s, 0, (bool128){0}, 1, 0), 0);
            thresh = v_i16_mov_vb(c7, 0, thresh, v_i16_cmp_geq_b(v_convert_i32_to_i16_all_b((int128){r7, r7}, 0, (short128){0}, 1, 0), k_cap_s, 0, (bool128){0}, 1, 0), 0);
        }

        const float64 thresh_f = ord16_to_f32(thresh);

        // Dual hardware stream compaction: strictly k_cap elements emitted!
        reset_sqz_cntr((char)0, 0);
        reset_sqz_cntr((char)1, 0);
        int64 gt_cnt = 0;
        for (int v = 0; v < nvec128; ++v) {
            const int base = v << 7;
            bfloat128 bx = v_bf16_ld_tnsr_b((int5){base, src_r, 0, 0, 0}, logits);
            float128 sf = v_convert_bf16_to_f32_all_b(bx, 0, (float128){0}, 1, 0);
            bool64 gt0 = v_f32_cmp_grt_b(sf.v1, thresh_f, 0, (bool64){0}, 1, 0);
            bool64 gt1 = v_f32_cmp_grt_b(sf.v2, thresh_f, 0, (bool64){0}, 1, 0);
            gt_cnt = v_i32_add_vb(gt_cnt, 1, 0, gt_cnt, gt0, 0);
            gt_cnt = v_i32_add_vb(gt_cnt, 1, 0, gt_cnt, gt1, 0);
            v_f32_st_tnsr_sqz((int5){0, r, 0, 0, 0}, top_vals, (char)0, sf.v1,       0, from_bool64(gt0), 0);
            v_i32_st_tnsr_sqz((int5){0, r, 0, 0, 0}, top_idx,  (char)1, off_v1 + base, 0, from_bool64(gt0), 0);
            v_f32_st_tnsr_sqz((int5){0, r, 0, 0, 0}, top_vals, (char)0, sf.v2,       0, from_bool64(gt1), 0);
            v_i32_st_tnsr_sqz((int5){0, r, 0, 0, 0}, top_idx,  (char)1, off_v2 + base, 0, from_bool64(gt1), 0);
        }

        int64 rem_vec = k_cap - v_i32_reduce_nolut_add(gt_cnt);
        for (int v = 0; v < nvec128; ++v) {
            if (s_i32_mov_sqz_lo(0) >= k_bytes) break;
            const int base = v << 7;
            bfloat128 bx = v_bf16_ld_tnsr_b((int5){base, src_r, 0, 0, 0}, logits);
            float128 sf = v_convert_bf16_to_f32_all_b(bx, 0, (float128){0}, 1, 0);

            bool64 eq0 = v_f32_cmp_eq_b(sf.v1, thresh_f, 0, (bool64){0}, 1, 0);
            int64 ones0 = v_i32_mov_vb(1, 0, 0, eq0, 0);
            int64 ps0 = prefix_sum_64(ones0, lane_u, l8, l16, m1, m2, m4, m7);
            bool64 tk0 = v_i32_cmp_leq_vb(ps0, rem_vec, 0, (bool64){0}, eq0, 0);
            v_f32_st_tnsr_sqz((int5){0, r, 0, 0, 0}, top_vals, (char)0, sf.v1,         0, from_bool64(tk0), 0);
            v_i32_st_tnsr_sqz((int5){0, r, 0, 0, 0}, top_idx,  (char)1, off_v1 + base, 0, from_bool64(tk0), 0);
            rem_vec = rem_vec - v_i32_reduce_nolut_add(ones0);

            if (s_i32_mov_sqz_lo(0) >= k_bytes) break;
            bool64 eq1 = v_f32_cmp_eq_b(sf.v2, thresh_f, 0, (bool64){0}, 1, 0);
            int64 ones1 = v_i32_mov_vb(1, 0, 0, eq1, 0);
            int64 ps1 = prefix_sum_64(ones1, lane_u, l8, l16, m1, m2, m4, m7);
            bool64 tk1 = v_i32_cmp_leq_vb(ps1, rem_vec, 0, (bool64){0}, eq1, 0);
            v_f32_st_tnsr_sqz((int5){0, r, 0, 0, 0}, top_vals, (char)0, sf.v2,         0, from_bool64(tk1), 0);
            v_i32_st_tnsr_sqz((int5){0, r, 0, 0, 0}, top_idx,  (char)1, off_v2 + base, 0, from_bool64(tk1), 0);
            rem_vec = rem_vec - v_i32_reduce_nolut_add(ones1);
        }
        v_f32_st_tnsr_sqz((int5){0, r, 0, 0, 0}, top_vals, (char)0, (float64)0, SW_FLUSH, (bool256){0}, 0);
        v_i32_st_tnsr_sqz((int5){0, r, 0, 0, 0}, top_idx,  (char)1, (int64)0,   SW_FLUSH, (bool256){0}, 0);
    }
}
