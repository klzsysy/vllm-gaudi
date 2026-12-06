// Zero-copy, zero-stall Gaudi2 FP8 MoE down projection + fused weighted expert reduction.
// Reads w2_fp8[eid, row, :] directly from [E, H, I] and reduces all K experts into [T, H] BF16.
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   act_fp8:      [I, K, T] FP8 E4M3  (PyTorch [T, K, I], I % 256 == 0, I <= 2048)
//   act_scale:    [1, K, T] FP32      (PyTorch [T, K, 1])
//   w2_fp8:       [I, H, E] FP8 E4M3  (PyTorch [E, H, I], H % 64 == 0)
//   w2_scale:     [H, E] FP32         (PyTorch [E, H])
//   topk_ids:     [K, T] INT32        (PyTorch [T, K])
//   topk_weights: [K, T] FP32         (PyTorch [T, K])
//
// Output:
//   out:          [H, T] BF16         (PyTorch [T, H])
__local__ minifloat256 act_k_vlm[8]; // up to I=2048 (2 KiB)

static inline float64 pack4_to_dg(float64 v0, float64 v1, float64 v2, float64 v3) {
    const int W01 = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1;
    const int W23 = SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    float64 p01a = v_f32_mov_dual_group_all_b(v0, 0xffffffff, 0, 1, 0, 0, W01, 0);
    float64 p23a = v_f32_mov_dual_group_all_b(v2, 0xffffffff, 0, 1, 0, 0, W01, 0);
    float64 p01b = v_f32_mov_dual_group_all_b(v0, 0xffffffff, 2, 3, 0, 0, W01, 0);
    float64 p23b = v_f32_mov_dual_group_all_b(v2, 0xffffffff, 2, 3, 0, 0, W01, 0);
    p01a = v_f32_mov_dual_group_all_b(v1, 0xffffffff, 0, 0, 0, 1, W23, p01a);
    p23a = v_f32_mov_dual_group_all_b(v3, 0xffffffff, 0, 0, 0, 1, W23, p23a);
    p01b = v_f32_mov_dual_group_all_b(v1, 0xffffffff, 0, 0, 2, 3, W23, p01b);
    p23b = v_f32_mov_dual_group_all_b(v3, 0xffffffff, 0, 0, 2, 3, W23, p23b);
    float64 p01 = p01a + p01b;
    float64 p23 = p23a + p23b;

    float64 qa = v_f32_mov_dual_group_all_b(p01, 0xffffffff, 0, 2, 0, 0, W01, 0);
    float64 qb = v_f32_mov_dual_group_all_b(p01, 0xffffffff, 1, 3, 0, 0, W01, 0);
    qa = v_f32_mov_dual_group_all_b(p23, 0xffffffff, 0, 0, 0, 2, W23, qa);
    qb = v_f32_mov_dual_group_all_b(p23, 0xffffffff, 0, 0, 1, 3, W23, qb);
    return qa + qb;
}

static inline float64 dot512_4rows_pack(minifloat256 a0, minifloat256 a1, int row_base, int eid, tensor w2_fp8) {
    minifloat256 w00 = v_f8_ld_tnsr_b((int5){0,   row_base,      eid, 0, 0}, w2_fp8);
    minifloat256 w01 = v_f8_ld_tnsr_b((int5){256, row_base,      eid, 0, 0}, w2_fp8);
    minifloat256 w10 = v_f8_ld_tnsr_b((int5){0,   row_base + 16, eid, 0, 0}, w2_fp8);
    minifloat256 w11 = v_f8_ld_tnsr_b((int5){256, row_base + 16, eid, 0, 0}, w2_fp8);
    float256 p0 = v_f8_mul_acc32_b(a0, w00, 0, (float256){0}, 1, 0);
    float256 p1 = v_f8_mul_acc32_b(a0, w10, 0, (float256){0}, 1, 0);
    p0 = v_f8_mac_acc32_b(a1, w01, p0, 0, 1, 0);
    p1 = v_f8_mac_acc32_b(a1, w11, p1, 0, 1, 0);
    float64 s0 = (p0.v1 + p0.v2) + (p0.v3 + p0.v4);
    float64 s1 = (p1.v1 + p1.v2) + (p1.v3 + p1.v4);

    minifloat256 w20 = v_f8_ld_tnsr_b((int5){0,   row_base + 32, eid, 0, 0}, w2_fp8);
    minifloat256 w21 = v_f8_ld_tnsr_b((int5){256, row_base + 32, eid, 0, 0}, w2_fp8);
    minifloat256 w30 = v_f8_ld_tnsr_b((int5){0,   row_base + 48, eid, 0, 0}, w2_fp8);
    minifloat256 w31 = v_f8_ld_tnsr_b((int5){256, row_base + 48, eid, 0, 0}, w2_fp8);
    float256 p2 = v_f8_mul_acc32_b(a0, w20, 0, (float256){0}, 1, 0);
    float256 p3 = v_f8_mul_acc32_b(a0, w30, 0, (float256){0}, 1, 0);
    p2 = v_f8_mac_acc32_b(a1, w21, p2, 0, 1, 0);
    p3 = v_f8_mac_acc32_b(a1, w31, p3, 0, 1, 0);
    float64 s2 = (p2.v1 + p2.v2) + (p2.v3 + p2.v4);
    float64 s3 = (p3.v1 + p3.v2) + (p3.v3 + p3.v4);
    return pack4_to_dg(s0, s1, s2, s3);
}

static inline float128 dot_gen_2rows(int row0, int row1, int eid, int n256, tensor w2_fp8) {
    minifloat256 w00 = v_f8_ld_tnsr_b((int5){0, row0, eid, 0, 0}, w2_fp8);
    minifloat256 w10 = v_f8_ld_tnsr_b((int5){0, row1, eid, 0, 0}, w2_fp8);
    minifloat256 a0 = act_k_vlm[0];
    float256 p0 = v_f8_mul_acc32_b(a0, w00, 0, (float256){0}, 1, 0);
    float256 p1 = v_f8_mul_acc32_b(a0, w10, 0, (float256){0}, 1, 0);
    for (int j = 1; j < n256; ++j) {
        minifloat256 aj = act_k_vlm[j];
        minifloat256 wa = v_f8_ld_tnsr_b((int5){j * 256, row0, eid, 0, 0}, w2_fp8);
        minifloat256 wb = v_f8_ld_tnsr_b((int5){j * 256, row1, eid, 0, 0}, w2_fp8);
        p0 = v_f8_mac_acc32_b(aj, wa, p0, 0, 1, 0);
        p1 = v_f8_mac_acc32_b(aj, wb, p1, 0, 1, 0);
    }
    return (float128){(p0.v1 + p0.v2) + (p0.v3 + p0.v4), (p1.v1 + p1.v2) + (p1.v3 + p1.v4)};
}

static inline float64 dot_gen_4rows_pack(int row_base, int eid, int n256, tensor w2_fp8) {
    float128 d01 = dot_gen_2rows(row_base,      row_base + 16, eid, n256, w2_fp8);
    float128 d23 = dot_gen_2rows(row_base + 32, row_base + 48, eid, n256, w2_fp8);
    return pack4_to_dg(d01.v1, d01.v2, d23.v1, d23.v2);
}

void main(tensor act_fp8, tensor act_scale, tensor w2_fp8, tensor w2_scale,
          tensor topk_ids, tensor topk_weights, tensor out,
          int tokens, int topk, int inter_dim, int hidden_size, int num_experts) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n256 = inter_dim >> 8;

    const uint64 lane_u = read_lane_id_4b_b();
    const int64 lane_mod16 = (int64)(lane_u & 15u);
    const uint64 base_idx = (lane_u & 7u) | ((lane_u & 8u) << 2) | 0x80u;
    const uchar256 shuf4 = (uchar256)((base_idx ^ 4u) * 0x01010101u);
    const uchar256 shuf2 = (uchar256)((base_idx ^ 2u) * 0x01010101u);
    const uchar256 shuf1 = (uchar256)((base_idx ^ 1u) * 0x01010101u);

    for (int t = begin[1]; t < end[1] && t < tokens; ++t) {
        for (int cg = begin[0]; cg < end[0]; ++cg) {
            const int col_base = cg * 64;
            if (col_base >= hidden_size) continue;

            float64 acc = 0.0f;
            for (int k = 0; k < topk; ++k) {
                int eid = s_i32_ld_g((__global__ int*)gen_addr((int5){k, t, 0, 0, 0}, topk_ids));
                if (eid < 0) eid = 0;
                if (eid >= num_experts) eid = num_experts - 1;
                const float w_k = s_f32_ld_g((__global__ float*)gen_addr((int5){k, t, 0, 0, 0}, topk_weights));
                const float a_s = s_f32_ld_g((__global__ float*)gen_addr((int5){0, k, t, 0, 0}, act_scale));
                const float comb_s = w_k * a_s;

                float64 sc = v_f32_ld_tnsr_b((int5){col_base, eid, 0, 0, 0}, w2_scale) * comb_s;
                float64 d_vec = 0.0f;

                if (n256 == 2) {
                    minifloat256 a0 = v_f8_ld_tnsr_b((int5){0,   k, t, 0, 0}, act_fp8);
                    minifloat256 a1 = v_f8_ld_tnsr_b((int5){256, k, t, 0, 0}, act_fp8);
                    for (int r = 0; r < 16; r += 4) {
                        float64 q0 = dot512_4rows_pack(a0, a1, col_base + r,     eid, w2_fp8);
                        float64 q1 = dot512_4rows_pack(a0, a1, col_base + r + 1, eid, w2_fp8);
                        float64 q2 = dot512_4rows_pack(a0, a1, col_base + r + 2, eid, w2_fp8);
                        float64 q3 = dot512_4rows_pack(a0, a1, col_base + r + 3, eid, w2_fp8);

                        float64 t0 = v_f32_mov_group_b(q0, 0xffffffff, 0x3f, q0, 1, 0);
                        float64 t1 = v_f32_mov_group_b(q1, 0xffffffff, 0x3f, q1, 1, 0);
                        float64 t2 = v_f32_mov_group_b(q2, 0xffffffff, 0x3f, q2, 1, 0);
                        float64 t3 = v_f32_mov_group_b(q3, 0xffffffff, 0x3f, q3, 1, 0);
                        q0 += t0; q1 += t1; q2 += t2; q3 += t3;

                        t0 = v_f32_shuffle_b(q0, shuf4, 0, 0); t1 = v_f32_shuffle_b(q1, shuf4, 0, 0);
                        t2 = v_f32_shuffle_b(q2, shuf4, 0, 0); t3 = v_f32_shuffle_b(q3, shuf4, 0, 0);
                        q0 += t0; q1 += t1; q2 += t2; q3 += t3;

                        t0 = v_f32_shuffle_b(q0, shuf2, 0, 0); t1 = v_f32_shuffle_b(q1, shuf2, 0, 0);
                        t2 = v_f32_shuffle_b(q2, shuf2, 0, 0); t3 = v_f32_shuffle_b(q3, shuf2, 0, 0);
                        q0 += t0; q1 += t1; q2 += t2; q3 += t3;

                        t0 = v_f32_shuffle_b(q0, shuf1, 0, 0); t1 = v_f32_shuffle_b(q1, shuf1, 0, 0);
                        t2 = v_f32_shuffle_b(q2, shuf1, 0, 0); t3 = v_f32_shuffle_b(q3, shuf1, 0, 0);
                        q0 += t0; q1 += t1; q2 += t2; q3 += t3;

                        d_vec = v_f32_mov_vb(q0, 0, d_vec, v_i32_cmp_eq_b(lane_mod16, r,     0, (bool64){0}, 1, 0), 0);
                        d_vec = v_f32_mov_vb(q1, 0, d_vec, v_i32_cmp_eq_b(lane_mod16, r + 1, 0, (bool64){0}, 1, 0), 0);
                        d_vec = v_f32_mov_vb(q2, 0, d_vec, v_i32_cmp_eq_b(lane_mod16, r + 2, 0, (bool64){0}, 1, 0), 0);
                        d_vec = v_f32_mov_vb(q3, 0, d_vec, v_i32_cmp_eq_b(lane_mod16, r + 3, 0, (bool64){0}, 1, 0), 0);
                    }
                } else {
                    for (int j = 0; j < n256; ++j) {
                        act_k_vlm[j] = v_f8_ld_tnsr_b((int5){j * 256, k, t, 0, 0}, act_fp8);
                    }
                    for (int r = 0; r < 16; r += 4) {
                        float64 q0 = dot_gen_4rows_pack(col_base + r,     eid, n256, w2_fp8);
                        float64 q1 = dot_gen_4rows_pack(col_base + r + 1, eid, n256, w2_fp8);
                        float64 q2 = dot_gen_4rows_pack(col_base + r + 2, eid, n256, w2_fp8);
                        float64 q3 = dot_gen_4rows_pack(col_base + r + 3, eid, n256, w2_fp8);

                        float64 t0 = v_f32_mov_group_b(q0, 0xffffffff, 0x3f, q0, 1, 0);
                        float64 t1 = v_f32_mov_group_b(q1, 0xffffffff, 0x3f, q1, 1, 0);
                        float64 t2 = v_f32_mov_group_b(q2, 0xffffffff, 0x3f, q2, 1, 0);
                        float64 t3 = v_f32_mov_group_b(q3, 0xffffffff, 0x3f, q3, 1, 0);
                        q0 += t0; q1 += t1; q2 += t2; q3 += t3;

                        t0 = v_f32_shuffle_b(q0, shuf4, 0, 0); t1 = v_f32_shuffle_b(q1, shuf4, 0, 0);
                        t2 = v_f32_shuffle_b(q2, shuf4, 0, 0); t3 = v_f32_shuffle_b(q3, shuf4, 0, 0);
                        q0 += t0; q1 += t1; q2 += t2; q3 += t3;

                        t0 = v_f32_shuffle_b(q0, shuf2, 0, 0); t1 = v_f32_shuffle_b(q1, shuf2, 0, 0);
                        t2 = v_f32_shuffle_b(q2, shuf2, 0, 0); t3 = v_f32_shuffle_b(q3, shuf2, 0, 0);
                        q0 += t0; q1 += t1; q2 += t2; q3 += t3;

                        t0 = v_f32_shuffle_b(q0, shuf1, 0, 0); t1 = v_f32_shuffle_b(q1, shuf1, 0, 0);
                        t2 = v_f32_shuffle_b(q2, shuf1, 0, 0); t3 = v_f32_shuffle_b(q3, shuf1, 0, 0);
                        q0 += t0; q1 += t1; q2 += t2; q3 += t3;

                        d_vec = v_f32_mov_vb(q0, 0, d_vec, v_i32_cmp_eq_b(lane_mod16, r,     0, (bool64){0}, 1, 0), 0);
                        d_vec = v_f32_mov_vb(q1, 0, d_vec, v_i32_cmp_eq_b(lane_mod16, r + 1, 0, (bool64){0}, 1, 0), 0);
                        d_vec = v_f32_mov_vb(q2, 0, d_vec, v_i32_cmp_eq_b(lane_mod16, r + 2, 0, (bool64){0}, 1, 0), 0);
                        d_vec = v_f32_mov_vb(q3, 0, d_vec, v_i32_cmp_eq_b(lane_mod16, r + 3, 0, (bool64){0}, 1, 0), 0);
                    }
                }
                acc = v_f32_mac_b(d_vec, sc, acc, 0, 1, 0);
            }
            bfloat128 ob = v_convert_f32_to_bf16_all_b(
                (float128){acc, 0.0f}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
            v_bf16_st_tnsr_partial((int5){col_base, t, 0, 0, 0}, out, ob, 63, 0);
        }
    }
}
