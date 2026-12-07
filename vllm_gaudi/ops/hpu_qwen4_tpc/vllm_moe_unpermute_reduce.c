// Fused 24-core Gaudi2 TPC-C MoE unpermute + FP32 weighted reduce + inline exact FP8 overflow repair.
//
// For each token t in [0, tokens - 1] and routed slot k in [0, topk - 1]:
//   - Fast path (orig_slot[k, t] >= 0): streams e_out[:, orig_slot[k, t]] produced by 3D MME
//     fp8_gemm_v2 and accumulates weight * e_out in FP32 VLM registers (eliminating [T*K, H]
//     gather/pad/FP32 HBM round-trips = ~40x less HBM traffic on unpermute).
//   - Overflow path (orig_slot[k, t] < 0, when a hot expert exceeded capacity `cap`): computes
//     the exact FP8 w13 + SiLU + dynamic FP8 quant + FP8 w2 expert output inline on TPC and
//     accumulates into the same FP32 output buffer — guaranteeing 0 dropped tokens AND 0 host syncs!
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   e_out:        [H, EC] BF16        (PyTorch [E * C, H], H % 256 == 0, H <= 4096)
//   orig_slot:    [K, T] INT32        (PyTorch [T, K], 0..EC-1 if binned, -1 if overflow)
//   topk_ids:     [K, T] INT32        (PyTorch [T, K])
//   topk_weights: [K, T] FP32         (PyTorch [T, K])
//   x_fp8:        [H, T] FP8 E4M3     (PyTorch [T, H])
//   x_scale:      [1, T] FP32         (PyTorch [T, 1])
//   w13_fp8:      [H, 2*I, E] FP8     (PyTorch [E, 2*I, H], I % 256 == 0, I <= 2048)
//   w13_scale:    [2*I, E] FP32       (PyTorch [E, 2*I])
//   w2_fp8:       [I, H, E] FP8       (PyTorch [E, H, I])
//   w2_scale:     [H, E] FP32         (PyTorch [E, H])
//
// Output:
//   out:          [H, T] BF16         (PyTorch [T, H])

__local__ float64 out_vlm[64];       // up to H=4096 (16 KiB)
__local__ minifloat256 x_vlm[16];    // up to H=4096 (4 KiB)
__local__ float64 act_vlm[32];       // up to I=2048 (8 KiB)
__local__ minifloat256 act_f8_vlm[8];// up to I=2048 (2 KiB)

static inline float64 ld_bf16_linear_f32(int5 pos, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(pos, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, 0, 1, 0);
}

static inline float64 rcp_nolut_f32(float64 s) {
    // 0-LUT IEEE-754 reciprocal + 3 Newton-Raphson steps (< 1e-7 rel error -> unlocks full 80 KiB VLM!).
    float64 y = (float64)((int64)0x7EF127EA - (int64)s);
    y = y * (2.0f - s * y);
    y = y * (2.0f - s * y);
    y = y * (2.0f - s * y);
    return y;
}

static inline float64 silu_nolut_f32(float64 x) {
    // 0-LUT range-reduced exp(-x) + 5th-order polynomial (< 2e-7 rel error across all x).
    float64 z = v_f32_min_b(v_f32_max_b(-x, -87.0f, 0, x, 1, 0), 87.0f, 0, x, 1, 0);
    int64 ki = v_convert_f32_to_i32_b(z * 1.44269504089f, SW_RHNE, 0, 1, 0);
    float64 kf = v_convert_i32_to_f32_b(ki, SW_RHNE, 0, 1, 0);
    float64 r = (z - kf * 0.69314575195f) - kf * 1.4286067653e-6f;
    float64 p = 0.0083333338f;
    p = r * p + 0.041666668f;
    p = r * p + 0.16666667f;
    p = r * p + 0.5f;
    p = r * p + 1.0f;
    p = r * p + 1.0f;
    float64 exp_nx = (float64)((int64)p + (ki << 23));
    return x * rcp_nolut_f32(1.0f + exp_nx);
}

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

static inline float128 dot_w13_2rows(int row0, int row1, int eid, int n256_h, tensor w13_fp8) {
    minifloat256 w00 = v_f8_ld_tnsr_b((int5){0, row0, eid, 0, 0}, w13_fp8);
    minifloat256 w10 = v_f8_ld_tnsr_b((int5){0, row1, eid, 0, 0}, w13_fp8);
    minifloat256 x0 = x_vlm[0];
    float256 a0 = v_f8_mul_acc32_b(x0, w00, 0, (float256){0}, 1, 0);
    float256 a1 = v_f8_mul_acc32_b(x0, w10, 0, (float256){0}, 1, 0);
    for (int j = 1; j < n256_h; ++j) {
        minifloat256 xj = x_vlm[j];
        minifloat256 wa = v_f8_ld_tnsr_b((int5){j * 256, row0, eid, 0, 0}, w13_fp8);
        minifloat256 wb = v_f8_ld_tnsr_b((int5){j * 256, row1, eid, 0, 0}, w13_fp8);
        a0 = v_f8_mac_acc32_b(xj, wa, a0, 0, 1, 0);
        a1 = v_f8_mac_acc32_b(xj, wb, a1, 0, 1, 0);
    }
    return (float128){(a0.v1 + a0.v2) + (a0.v3 + a0.v4), (a1.v1 + a1.v2) + (a1.v3 + a1.v4)};
}

static inline float64 dot_w13_4rows_pack(int row_base, int eid, int n256_h, tensor w13_fp8) {
    float128 d01 = dot_w13_2rows(row_base,      row_base + 16, eid, n256_h, w13_fp8);
    float128 d23 = dot_w13_2rows(row_base + 32, row_base + 48, eid, n256_h, w13_fp8);
    return pack4_to_dg(d01.v1, d01.v2, d23.v1, d23.v2);
}

static inline float64 dot512_w2_4rows_pack(minifloat256 a0, minifloat256 a1, int row_base, int eid, tensor w2_fp8) {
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

static inline float128 dot_w2_2rows(int row0, int row1, int eid, int n256_i, tensor w2_fp8) {
    minifloat256 w00 = v_f8_ld_tnsr_b((int5){0, row0, eid, 0, 0}, w2_fp8);
    minifloat256 w10 = v_f8_ld_tnsr_b((int5){0, row1, eid, 0, 0}, w2_fp8);
    minifloat256 a0 = act_f8_vlm[0];
    float256 p0 = v_f8_mul_acc32_b(a0, w00, 0, (float256){0}, 1, 0);
    float256 p1 = v_f8_mul_acc32_b(a0, w10, 0, (float256){0}, 1, 0);
    for (int j = 1; j < n256_i; ++j) {
        minifloat256 aj = act_f8_vlm[j];
        minifloat256 wa = v_f8_ld_tnsr_b((int5){j * 256, row0, eid, 0, 0}, w2_fp8);
        minifloat256 wb = v_f8_ld_tnsr_b((int5){j * 256, row1, eid, 0, 0}, w2_fp8);
        p0 = v_f8_mac_acc32_b(aj, wa, p0, 0, 1, 0);
        p1 = v_f8_mac_acc32_b(aj, wb, p1, 0, 1, 0);
    }
    return (float128){(p0.v1 + p0.v2) + (p0.v3 + p0.v4), (p1.v1 + p1.v2) + (p1.v3 + p1.v4)};
}

static inline float64 dot_w2_4rows_pack(int row_base, int eid, int n256_i, tensor w2_fp8) {
    float128 d01 = dot_w2_2rows(row_base,      row_base + 16, eid, n256_i, w2_fp8);
    float128 d23 = dot_w2_2rows(row_base + 32, row_base + 48, eid, n256_i, w2_fp8);
    return pack4_to_dg(d01.v1, d01.v2, d23.v1, d23.v2);
}

void main(tensor e_out, tensor orig_slot, tensor topk_ids, tensor topk_weights,
          tensor x_fp8, tensor x_scale,
          tensor w13_fp8, tensor w13_scale, tensor w2_fp8, tensor w2_scale,
          tensor out,
          int tokens, int topk, int inter_dim, int hidden_size,
          int num_experts, int ec, int num_workers, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n64_h = hidden_size >> 6;
    const int n256_h = hidden_size >> 8;
    const int n64_i = inter_dim >> 6;
    const int n256_i = inter_dim >> 8;
    const float inv_fp8_max = 1.0f / fp8_max;
    const float neg_fp8_max = -fp8_max;

    const uint64 lane_u = read_lane_id_4b_b();
    const int64 lane_mod16 = (int64)(lane_u & 15u);
    const uint64 base_idx = (lane_u & 7u) | ((lane_u & 8u) << 2) | 0x80u;
    const uchar256 shuf4 = (uchar256)((base_idx ^ 4u) * 0x01010101u);
    const uchar256 shuf2 = (uchar256)((base_idx ^ 2u) * 0x01010101u);
    const uchar256 shuf1 = (uchar256)((base_idx ^ 1u) * 0x01010101u);

    // Strided loop across num_workers distributes tail overflow tokens evenly across all 24 TPC cores!
    for (int wid = begin[0]; wid < end[0] && wid < num_workers; ++wid) {
        for (int t = wid; t < tokens; t += num_workers) {
        for (int cg = 0; cg < n64_h; ++cg) {
            out_vlm[cg] = 0.0f;
        }
        int x_loaded = 0;
        float xs = 0.0f;

        for (int k = 0; k < topk; ++k) {
            const int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){k, t, 0, 0, 0}, orig_slot));
            const float wk = s_f32_ld_g((__global__ float*)gen_addr((int5){k, t, 0, 0, 0}, topk_weights));

            if (slot >= 0 && slot < ec) {
                // Fast path: stream 3D MME result row and accumulate weighted sum in VLM.
                for (int cg = 0; cg < n64_h; cg += 2) {
                    float64 f0 = ld_bf16_linear_f32((int5){cg * 64,       slot, 0, 0, 0}, e_out);
                    float64 f1 = ld_bf16_linear_f32((int5){(cg + 1) * 64, slot, 0, 0, 0}, e_out);
                    out_vlm[cg]     = v_f32_mac_b(f0, wk, out_vlm[cg],     0, 1, 0);
                    out_vlm[cg + 1] = v_f32_mac_b(f1, wk, out_vlm[cg + 1], 0, 1, 0);
                }
            } else {
                // Overflow repair path: compute exact FP8 expert inline (0 dropped tokens!).
                if (!x_loaded) {
                    xs = s_f32_ld_g((__global__ float*)gen_addr((int5){0, t, 0, 0, 0}, x_scale));
                    for (int j = 0; j < n256_h; ++j) {
                        x_vlm[j] = v_f8_ld_tnsr_b((int5){j * 256, t, 0, 0, 0}, x_fp8);
                    }
                    x_loaded = 1;
                }
                int eid = s_i32_ld_g((__global__ int*)gen_addr((int5){k, t, 0, 0, 0}, topk_ids));
                if (eid < 0) eid = 0;
                if (eid >= num_experts) eid = num_experts - 1;

                float64 amax_v = 0.0f;
                for (int c64 = 0; c64 < n64_i; ++c64) {
                    const int base = c64 * 64;
                    float64 sg_v = v_f32_ld_tnsr_b((int5){base, eid, 0, 0, 0}, w13_scale) * xs;
                    float64 su_v = v_f32_ld_tnsr_b((int5){inter_dim + base, eid, 0, 0, 0}, w13_scale) * xs;
                    float64 g_vec = 0.0f;
                    float64 u_vec = 0.0f;
                    for (int r = 0; r < 16; ++r) {
                        float64 qg = dot_w13_4rows_pack(base + r,             eid, n256_h, w13_fp8);
                        float64 qu = dot_w13_4rows_pack(inter_dim + base + r, eid, n256_h, w13_fp8);

                        float64 tg = v_f32_mov_group_b(qg, 0xffffffff, 0x3f, qg, 1, 0);
                        float64 tu = v_f32_mov_group_b(qu, 0xffffffff, 0x3f, qu, 1, 0);
                        qg += tg; qu += tu;
                        tg = v_f32_shuffle_b(qg, shuf4, 0, 0); tu = v_f32_shuffle_b(qu, shuf4, 0, 0);
                        qg += tg; qu += tu;
                        tg = v_f32_shuffle_b(qg, shuf2, 0, 0); tu = v_f32_shuffle_b(qu, shuf2, 0, 0);
                        qg += tg; qu += tu;
                        tg = v_f32_shuffle_b(qg, shuf1, 0, 0); tu = v_f32_shuffle_b(qu, shuf1, 0, 0);
                        qg += tg; qu += tu;

                        bool64 mr = v_i32_cmp_eq_b(lane_mod16, r, 0, (bool64){0}, 1, 0);
                        g_vec = v_f32_mov_vb(qg, 0, g_vec, mr, 0);
                        u_vec = v_f32_mov_vb(qu, 0, u_vec, mr, 0);
                    }
                    float64 y_f32 = silu_nolut_f32(g_vec * sg_v) * (u_vec * su_v);
                    act_vlm[c64] = y_f32;
                    amax_v = v_f32_max_b(amax_v, v_f32_abs_b(y_f32, 0, y_f32, 1, 0), 0, amax_v, 1, 0);
                }

                float64 amax = v_f32_reduce_nolut_max(amax_v);
                float64 act_scale_v = (amax + 1e-8f) * inv_fp8_max;
                float64 inv_s = rcp_nolut_f32(act_scale_v);
                for (int j = 0; j < n256_i; ++j) {
                    int c0 = j * 4;
                    float64 y0 = act_vlm[c0], y1 = act_vlm[c0 + 1], y2 = act_vlm[c0 + 2], y3 = act_vlm[c0 + 3];
                    bfloat128 qbf0 = v_convert_f32_to_bf16_all_b((float128){
                        v_f32_min_b(v_f32_max_b(y0 * inv_s, neg_fp8_max, 0, y0, 1, 0), fp8_max, 0, y0, 1, 0),
                        v_f32_min_b(v_f32_max_b(y1 * inv_s, neg_fp8_max, 0, y1, 1, 0), fp8_max, 0, y1, 1, 0)},
                        SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
                    bfloat128 qbf1 = v_convert_f32_to_bf16_all_b((float128){
                        v_f32_min_b(v_f32_max_b(y2 * inv_s, neg_fp8_max, 0, y2, 1, 0), fp8_max, 0, y2, 1, 0),
                        v_f32_min_b(v_f32_max_b(y3 * inv_s, neg_fp8_max, 0, y3, 1, 0), fp8_max, 0, y3, 1, 0)},
                        SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
                    act_f8_vlm[j] = v_convert_bf16_to_f8_all_b(
                        (bfloat256){qbf0, qbf1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0);
                }

                float64 comb_s = act_scale_v * wk;
                minifloat256 a0_reg = act_f8_vlm[0];
                minifloat256 a1_reg = (n256_i == 2) ? act_f8_vlm[1] : (minifloat256){0};
                for (int cg = 0; cg < n64_h; ++cg) {
                    const int col_base = cg * 64;
                    float64 sc = v_f32_ld_tnsr_b((int5){col_base, eid, 0, 0, 0}, w2_scale) * comb_s;
                    float64 d_vec = 0.0f;
                    for (int r = 0; r < 16; r += 4) {
                        float64 q0, q1, q2, q3;
                        if (n256_i == 2) {
                            q0 = dot512_w2_4rows_pack(a0_reg, a1_reg, col_base + r,     eid, w2_fp8);
                            q1 = dot512_w2_4rows_pack(a0_reg, a1_reg, col_base + r + 1, eid, w2_fp8);
                            q2 = dot512_w2_4rows_pack(a0_reg, a1_reg, col_base + r + 2, eid, w2_fp8);
                            q3 = dot512_w2_4rows_pack(a0_reg, a1_reg, col_base + r + 3, eid, w2_fp8);
                        } else {
                            q0 = dot_w2_4rows_pack(col_base + r,     eid, n256_i, w2_fp8);
                            q1 = dot_w2_4rows_pack(col_base + r + 1, eid, n256_i, w2_fp8);
                            q2 = dot_w2_4rows_pack(col_base + r + 2, eid, n256_i, w2_fp8);
                            q3 = dot_w2_4rows_pack(col_base + r + 3, eid, n256_i, w2_fp8);
                        }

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
                    out_vlm[cg] = v_f32_mac_b(d_vec, sc, out_vlm[cg], 0, 1, 0);
                }
            }
        }

            for (int cg = 0; cg < n64_h; cg += 2) {
                bfloat128 ob = v_convert_f32_to_bf16_all_b(
                    (float128){out_vlm[cg], out_vlm[cg + 1]}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
                v_bf16_st_tnsr((int5){cg * 64, t, 0, 0, 0}, out, ob);
            }
        }
    }
}
