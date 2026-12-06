// Zero-copy, zero-stall Gaudi2 FP8 MoE up/gate projection + fused SiLU(gate)*up + Gaudi2-Safe FP8 quant.
// Reads w13_fp8[eid, row, :] directly from [E, 2*I, H] without index_select weight copies (3x less HBM traffic!).
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   x_fp8:     [H, T] FP8 E4M3      (PyTorch [T, H], H % 256 == 0, H <= 4096)
//   x_scale:   [1, T] FP32          (PyTorch [T, 1])
//   w13_fp8:   [H, 2*I, E] FP8 E4M3 (PyTorch [E, 2*I, H], I % 256 == 0, I <= 2048)
//   w13_scale: [2*I, E] FP32        (PyTorch [E, 2*I])
//   topk_ids:  [K, T] INT32         (PyTorch [T, K])
//
// Outputs:
//   act_fp8:   [I, K, T] FP8 E4M3   (PyTorch [T, K, I], clamped strictly to [-fp8_max, +fp8_max])
//   act_scale: [1, K, T] FP32       (PyTorch [T, K, 1])
__local__ minifloat256 x_vlm[16]; // up to H=4096 (4 KiB)
__local__ float64 act_vlm[32];    // up to I=2048 (8 KiB)

static inline float64 silu_f32(float64 x) {
    return (0.5f * x) * (1.0f + tanh_f32(0.5f * x));
}

// Pack 4 float64 partial sums into 1 float64 [sum4(v0), sum4(v1), sum4(v2), sum4(v3)] in dual-groups 0..3.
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

static inline float128 dot_2rows_f8(int row0, int row1, int eid, int n256, tensor w_fp8) {
    minifloat256 w00 = v_f8_ld_tnsr_b((int5){0, row0, eid, 0, 0}, w_fp8);
    minifloat256 w10 = v_f8_ld_tnsr_b((int5){0, row1, eid, 0, 0}, w_fp8);
    minifloat256 x0 = x_vlm[0];
    float256 a0 = v_f8_mul_acc32_b(x0, w00, 0, (float256){0}, 1, 0);
    float256 a1 = v_f8_mul_acc32_b(x0, w10, 0, (float256){0}, 1, 0);
    for (int j = 1; j < n256; ++j) {
        minifloat256 xj = x_vlm[j];
        minifloat256 wa = v_f8_ld_tnsr_b((int5){j * 256, row0, eid, 0, 0}, w_fp8);
        minifloat256 wb = v_f8_ld_tnsr_b((int5){j * 256, row1, eid, 0, 0}, w_fp8);
        a0 = v_f8_mac_acc32_b(xj, wa, a0, 0, 1, 0);
        a1 = v_f8_mac_acc32_b(xj, wb, a1, 0, 1, 0);
    }
    float64 s0 = (a0.v1 + a0.v2) + (a0.v3 + a0.v4);
    float64 s1 = (a1.v1 + a1.v2) + (a1.v3 + a1.v4);
    return (float128){s0, s1};
}

static inline float64 dot_4rows_pack(int row_base, int eid, int n256, tensor w_fp8) {
    float128 d01 = dot_2rows_f8(row_base,      row_base + 16, eid, n256, w_fp8);
    float128 d23 = dot_2rows_f8(row_base + 32, row_base + 48, eid, n256, w_fp8);
    return pack4_to_dg(d01.v1, d01.v2, d23.v1, d23.v2);
}

void main(tensor x_fp8, tensor x_scale, tensor w13_fp8, tensor w13_scale, tensor topk_ids,
          tensor act_fp8, tensor act_scale,
          int tokens, int topk, int inter_dim, int hidden_size, int num_experts, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int tk = tokens * topk;
    const int n256 = hidden_size >> 8;
    const int n64 = inter_dim >> 6;
    const float inv_fp8_max = 1.0f / fp8_max;
    const float neg_fp8_max = -fp8_max;

    const uint64 lane_u = read_lane_id_4b_b();
    const int64 lane_mod16 = (int64)(lane_u & 15u);
    const uint64 base_idx = (lane_u & 7u) | ((lane_u & 8u) << 2) | 0x80u;
    const uchar256 shuf4 = (uchar256)((base_idx ^ 4u) * 0x01010101u);
    const uchar256 shuf2 = (uchar256)((base_idx ^ 2u) * 0x01010101u);
    const uchar256 shuf1 = (uchar256)((base_idx ^ 1u) * 0x01010101u);

    for (int idx = begin[0]; idx < end[0] && idx < tk; ++idx) {
        const int t = idx / topk;
        const int k = idx - t * topk;
        int eid = s_i32_ld_g((__global__ int*)gen_addr((int5){k, t, 0, 0, 0}, topk_ids));
        if (eid < 0) eid = 0;
        if (eid >= num_experts) eid = num_experts - 1;
        const float xs = s_f32_ld_g((__global__ float*)gen_addr((int5){0, t, 0, 0, 0}, x_scale));

        for (int j = 0; j < n256; ++j) {
            x_vlm[j] = v_f8_ld_tnsr_b((int5){j * 256, t, 0, 0, 0}, x_fp8);
        }

        float64 amax_v = 0.0f;
        for (int c64 = 0; c64 < n64; ++c64) {
            const int base = c64 * 64;
            float64 sg_v = v_f32_ld_tnsr_b((int5){base, eid, 0, 0, 0}, w13_scale) * xs;
            float64 su_v = v_f32_ld_tnsr_b((int5){inter_dim + base, eid, 0, 0, 0}, w13_scale) * xs;

            float64 g_vec = 0.0f;
            float64 u_vec = 0.0f;
            for (int r = 0; r < 16; ++r) {
                float64 qg = dot_4rows_pack(base + r,             eid, n256, w13_fp8);
                float64 qu = dot_4rows_pack(inter_dim + base + r, eid, n256, w13_fp8);

                // 2-way interleaved 16->8->4->2->1 fold (zero stalls, zero vector spills!)
                float64 tg = v_f32_mov_group_b(qg, 0xffffffff, 0x3f, qg, 1, 0);
                float64 tu = v_f32_mov_group_b(qu, 0xffffffff, 0x3f, qu, 1, 0);
                qg += tg; qu += tu;

                tg = v_f32_shuffle_b(qg, shuf4, 0, 0);
                tu = v_f32_shuffle_b(qu, shuf4, 0, 0);
                qg += tg; qu += tu;

                tg = v_f32_shuffle_b(qg, shuf2, 0, 0);
                tu = v_f32_shuffle_b(qu, shuf2, 0, 0);
                qg += tg; qu += tu;

                tg = v_f32_shuffle_b(qg, shuf1, 0, 0);
                tu = v_f32_shuffle_b(qu, shuf1, 0, 0);
                qg += tg; qu += tu;

                bool64 mr = v_i32_cmp_eq_b(lane_mod16, r, 0, (bool64){0}, 1, 0);
                g_vec = v_f32_mov_vb(qg, 0, g_vec, mr, 0);
                u_vec = v_f32_mov_vb(qu, 0, u_vec, mr, 0);
            }
            float64 y_f32 = silu_f32(g_vec * sg_v) * (u_vec * su_v);
            act_vlm[c64] = y_f32;
            amax_v = v_f32_max_b(amax_v, v_f32_abs_b(y_f32, 0, y_f32, 1, 0), 0, amax_v, 1, 0);
        }

        float64 amax = v_f32_reduce_nolut_max(amax_v);
        float64 scale = (amax + 1e-8f) * inv_fp8_max;
        v_f32_st_tnsr_partial((int5){0, k, t, 0, 0}, act_scale, scale, 0, 0);
        float64 inv_s = rsqrt_f32(scale * scale);

        for (int j = 0; j < (inter_dim >> 8); ++j) {
            int c0 = j * 4;
            float64 y0 = act_vlm[c0];
            float64 y1 = act_vlm[c0 + 1];
            float64 y2 = act_vlm[c0 + 2];
            float64 y3 = act_vlm[c0 + 3];
            bfloat128 qbf0 = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(y0 * inv_s, neg_fp8_max, 0, y0, 1, 0), fp8_max, 0, y0, 1, 0),
                v_f32_min_b(v_f32_max_b(y1 * inv_s, neg_fp8_max, 0, y1, 1, 0), fp8_max, 0, y1, 1, 0)},
                SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
            bfloat128 qbf1 = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(y2 * inv_s, neg_fp8_max, 0, y2, 1, 0), fp8_max, 0, y2, 1, 0),
                v_f32_min_b(v_f32_max_b(y3 * inv_s, neg_fp8_max, 0, y3, 1, 0), fp8_max, 0, y3, 1, 0)},
                SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
            minifloat256 q8 = v_convert_bf16_to_f8_all_b(
                (bfloat256){qbf0, qbf1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0);
            v_f8_st_tnsr((int5){j * 256, k, t, 0, 0}, act_fp8, q8);
        }
    }
}
