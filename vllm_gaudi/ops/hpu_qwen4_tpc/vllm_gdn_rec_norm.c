// Fused 0-LUT VLM-Cached vLLM Gated DeltaNet: Gating (A_log/dt_bias) + Q/K L2Norm +
// S-step FP32 Recurrence (4x16 packed VLM state, SW_L0CS streaming loads) + per-token
// post-state extraction + per-head Gated RMSNorm(out, z).
//
// S0.2 upgrades:
//   - Strictly 0 VPU LUTs (polynomial/NR3 rsqrt, exp, log, sigmoid -> eliminates LUT cache
//     thrashing warnings and unlocks 80 KiB VLM).
//   - Pre-shuffled VLM-cached normalized Q/K (for seq_len <= 4, all 32 shuffled k_sh & q_sh
//     vectors per step are computed ONCE per head outside the 8x sub-block loop -> eliminates
//     100% of inner-loop Q/K shuffles and 87.5% of mixed_qkv global loads; seq_len 5..8 reuses
//     the same VLM buffer for raw normalized q0/q1/k0/k1).
//   - Native 1-cycle hardware BF16 state load/store (SW_L0CS + v_convert_bf16_to_f32_all_b and
//     fused paired v_convert_f32_to_bf16_all_b(..., SW_RHNE) inside the recurrence loop ->
//     eliminates 34-op SW_LINEAR expansion and second VLM read pass).
//
// Packed state layout: PyTorch [num_slots, vh * 8, 32, 64] FP32 or [num_slots, vh * 8, 16, 128] BF16.
// For (slot, h, vb), st_idx = h * 8 + vb, kg = khalf * 16 + j, lane = grp * 16 + vl:
//   S[kg][lane] = state_vk[slot, h, v = vb * 16 + vl, k = khalf * 64 + grp * 16 + j].
//
// Local VLM footprint: 32 + 16 + 128 + 128 = 304 vectors = 76 KiB (strictly 0 LUTs -> 80 KiB VLM!).
__local__ float64 S_vlm[32];
__local__ float64 out_lo[8];
__local__ float64 out_hi[8];
__local__ float64 k_sh_vlm[128]; // seq_len <= 4: [r*32 + kg]; seq_len > 4: [0..7]=q0, [8..15]=q1, [16..23]=k0, [24..31]=k1
__local__ float64 q_sh_vlm[128]; // seq_len <= 4: [r*32 + kg]

static inline float64 first_group(float64 x) {
    const int writes = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    return v_f32_mov_dual_group_all_b(x, 0xffffffff, 0, 0, 0, 0, writes, 0);
}

static inline float64 bcast_lane0(float64 x) {
    return v_f32_shuffle_b(first_group(x), (unsigned char)128, 0, 0);
}

static inline float64 sum_4_groups(float64 x) {
    const int writes = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    float64 s1 = x + v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, writes, 0);
    return s1 + v_f32_mov_dual_group_all_b(s1, 0xffffffff, 2, 2, 0, 0, writes, 0);
}

static inline float64 ld_bf16_linear_f32(int5 pos, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(pos, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, 0, 1, 0);
}

static inline float128 bf16_to_f32_linear_128(bfloat128 raw) {
    // Convert 128 linear BF16s from a single 256B load into two linear float64s ([0..63], [64..127]).
    const int sw_u0 = ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10);
    const int sw_u1 = ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10);
    const bfloat128 u0 = v_bf16_unpack_b(raw, sw_u0, (bfloat128){0}, 1, 0);
    const bfloat128 u1 = v_bf16_unpack_b(raw, sw_u1, (bfloat128){0}, 1, 0);
    const int wr_02 = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2;
    const int wr_13 = SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    bfloat128 lo = v_bf16_mov_dual_group_all_b(u0, 0xffffffff, 0, 0, 1, 0, wr_02, (bfloat128){0});
    lo = v_bf16_mov_dual_group_all_b(u1, 0xffffffff, 0, 0, 0, 1, wr_13, lo);
    bfloat128 hi = v_bf16_mov_dual_group_all_b(u0, 0xffffffff, 2, 0, 3, 0, wr_02, (bfloat128){0});
    hi = v_bf16_mov_dual_group_all_b(u1, 0xffffffff, 0, 2, 0, 3, wr_13, hi);
    float128 out;
    out.v1 = v_convert_bf16_to_f32_b(lo, 0, 0, 1, 0);
    out.v2 = v_convert_bf16_to_f32_b(hi, 0, 0, 1, 0);
    return out;
}

static inline float128 ld_bf16_128_f32(int5 pos, tensor t) {
    return bf16_to_f32_linear_128(v_bf16_ld_tnsr_b(pos, t, 0, (bfloat128){0}, 1, 0));
}

static inline float128 ld_bf16_128_f32_l0cs(int5 pos, tensor t) {
    return bf16_to_f32_linear_128(v_bf16_ld_tnsr_b(pos, t, SW_L0CS, (bfloat128){0}, 1, 0));
}

static inline float64 gdn_recip_nolut(float64 d) {
    const float64 nd = -d;
    const float64 two = (float64)2.0f;
    float64 r = as_float64((int64)0x7ef311c3 - as_int64(d));
    r = r * v_f32_mac_b(nd, r, two, 0, 1, 0);
    r = r * v_f32_mac_b(nd, r, two, 0, 1, 0);
    r = r * v_f32_mac_b(nd, r, two, 0, 1, 0);
    return r;
}

static inline float64 gdn_rsqrt_nolut(float64 x) {
    const float64 nhx = x * (-0.5f);
    const float64 th = (float64)1.5f;
    float64 y = as_float64((int64)0x5f375a86 - (as_int64(x) >> 1));
    y = y * v_f32_mac_b(nhx, y * y, th, 0, 1, 0);
    y = y * v_f32_mac_b(nhx, y * y, th, 0, 1, 0);
    y = y * v_f32_mac_b(nhx, y * y, th, 0, 1, 0);
    return y;
}

static inline float64 gdn_exp_nolut(float64 x) {
    const float64 c = v_f32_min_b(v_f32_max_b(x, -87.0f, 0, x, 1, 0), 87.0f, 0, x, 1, 0);
    const float64 t = c * 1.4426950408889634f;
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE, 0, 1, 0);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0, 0, 1, 0);
    float64 p = v_f32_mac_b((float64)0.0013333558f, f, (float64)0.0096181291f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)0.0555041087f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)0.2402265070f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)0.6931471806f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)1.0f, 0, 1, 0);
    return p * as_float64((n + 127) << 23);
}

static inline float64 gdn_log_nolut(float64 x) {
    const int64 xi = as_int64(x);
    const int64 e = ((xi + 0x004afb0d) >> 23) - 127;
    const float64 m = as_float64(xi - (e << 23));
    const float64 z = (m - 1.0f) * gdn_recip_nolut(m + 1.0f);
    const float64 z2 = z * z;
    float64 p = v_f32_mac_b((float64)0.28571429f, z2, (float64)0.40000001f, 0, 1, 0);
    p = v_f32_mac_b(p, z2, (float64)0.66666669f, 0, 1, 0);
    p = v_f32_mac_b(p, z2, (float64)2.0f, 0, 1, 0);
    return v_f32_mac_b(v_convert_i32_to_f32_b(e, 0, 0, 1, 0), (float64)0.6931471806f, z * p, 0, 1, 0);
}

static inline float64 gdn_sigmoid_nolut(float64 g) {
    const float64 e = gdn_exp_nolut(-v_f32_abs_b(g, 0, g, 1, 0));
    const float64 r = gdn_recip_nolut(1.0f + e);
    return v_f32_sel_less_f32_b(g, 0.0f, e * r, r, 0, r, 1, 0);
}

void main(tensor ssm_state, tensor mixed_qkv, tensor ba, tensor z,
          tensor g_decay, tensor dt_bias, tensor gdn_nw, tensor load_indices,
          tensor post_states, tensor normed_out,
          int batches, int seq_len, int kh, int vh, int num_slots, float eps, int gate_is_sigmoid) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int groups = vh / kh;
    const int key_dim = kh * 128;
    const float q_scale = 0.08838834764831845f; // 128 ** -0.5
    const float l2_eps = 1e-6f;
    const float inv_128 = 1.0f / 128.0f;

    const int64 lane_i = (int64)read_lane_id_4b_b();

    for (int b = begin[1]; b < end[1] && b < batches; ++b) {
        const int load_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, load_indices));
        const int valid_load = (load_raw > 0) && (load_raw < num_slots);
        const int row_base = b * seq_len;

        for (int h = begin[0]; h < end[0] && h < vh; ++h) {
            const int kh_i = h / groups;
            const int q_off = kh_i * 128;
            const int k_off = key_dim + kh_i * 128;
            const int v_off = 2 * key_dim + h * 128;
            const int out_h_off = h * 128;

            const float gd_s = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 0, 0, 0, 0}, g_decay));
            const float dt_s = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 0, 0, 0, 0}, dt_bias));

            // Pass 1: Gather per-token a, b and cache normalized Q, K ONCE in VLM (0 LUTs!).
            float64 c_a = 0.0f, c_b = 0.0f, qk_vec = 0.0f;
            #pragma loop_unroll(1)
            for (int r = 0; r < seq_len; ++r) {
                const int row = row_base + r;
                bool64 mr = v_i32_cmp_eq_b(lane_i, r, 0, (bool64){0}, 1, 0);
                float64 bv = bcast_lane0(ld_bf16_linear_f32((int5){h, row, 0, 0, 0}, ba));
                float64 av = bcast_lane0(ld_bf16_linear_f32((int5){vh + h, row, 0, 0, 0}, ba));
                c_b = v_f32_mov_vb(bv, 0, c_b, mr, 0);
                c_a = v_f32_mov_vb(av, 0, c_a, mr, 0);

                float128 qp = ld_bf16_128_f32((int5){q_off, row, 0, 0, 0}, mixed_qkv);
                float128 kp = ld_bf16_128_f32((int5){k_off, row, 0, 0, 0}, mixed_qkv);
                float64 qss = v_f32_reduce_nolut_add(qp.v1 * qp.v1 + qp.v2 * qp.v2);
                float64 kss = v_f32_reduce_nolut_add(kp.v1 * kp.v1 + kp.v2 * kp.v2);
                float64 invq = gdn_rsqrt_nolut(qss + l2_eps) * q_scale;
                float64 invk = gdn_rsqrt_nolut(kss + l2_eps);

                float64 qn0 = qp.v1 * invq, qn1 = qp.v2 * invq;
                float64 kn0 = kp.v1 * invk, kn1 = kp.v2 * invk;
                if (seq_len <= 4) {
                    const int rb = r * 32;
                    #pragma loop_unroll(1)
                    for (int j = 0; j < 8; ++j) {
                        const unsigned char sh0 = (unsigned char)(0x80 | j);
                        const unsigned char sh1 = (unsigned char)(0xA0 | j);
                        k_sh_vlm[rb + j]      = v_f32_shuffle_b(kn0, sh0, 0, 0);
                        k_sh_vlm[rb + 8 + j]  = v_f32_shuffle_b(kn0, sh1, 0, 0);
                        k_sh_vlm[rb + 16 + j] = v_f32_shuffle_b(kn1, sh0, 0, 0);
                        k_sh_vlm[rb + 24 + j] = v_f32_shuffle_b(kn1, sh1, 0, 0);
                        q_sh_vlm[rb + j]      = v_f32_shuffle_b(qn0, sh0, 0, 0);
                        q_sh_vlm[rb + 8 + j]  = v_f32_shuffle_b(qn0, sh1, 0, 0);
                        q_sh_vlm[rb + 16 + j] = v_f32_shuffle_b(qn1, sh0, 0, 0);
                        q_sh_vlm[rb + 24 + j] = v_f32_shuffle_b(qn1, sh1, 0, 0);
                    }
                } else {
                    k_sh_vlm[r]      = qn0;
                    k_sh_vlm[8 + r]  = qn1;
                    k_sh_vlm[16 + r] = kn0;
                    k_sh_vlm[24 + r] = kn1;
                }

                float64 qkd = v_f32_reduce_nolut_add(qn0 * kn0 + qn1 * kn1);
                qk_vec = v_f32_mov_vb(qkd, 0, qk_vec, mr, 0);
                out_lo[r] = 0.0f;
                out_hi[r] = 0.0f;
            }
            float64 cx = c_a + dt_s;
            float64 csp = v_f32_sel_grt_f32_b(cx, 20.0f, cx, gdn_log_nolut(1.0f + gdn_exp_nolut(cx)), 0, cx, 1, 0);
            float64 c_dec_v = first_group(gdn_exp_nolut(gd_s * csp));
            float64 c_bet_v = first_group(gdn_sigmoid_nolut(c_b));
            qk_vec = first_group(qk_vec);

            // Pass 2: Recurrent delta update across all 8 x 16 = 128 V columns (0 Q/K global loads!).
            #pragma loop_unroll(1)
            for (int sub = 0; sub < 8; ++sub) {
                const int st_idx = h * 8 + sub;
                const int vcol = sub * 16;
                const int grp_idx = sub & 3;
                const bool64 sub_mask = v_i32_cmp_eq_b(lane_i >> 4, grp_idx, 0, (bool64){0}, 1, 0);

                if (valid_load) {
#ifdef GDN_STATE_BF16
                    #pragma unroll 2
                    for (int p = 0; p < 16; ++p) {
                        bfloat128 raw = v_bf16_ld_tnsr_b((int5){0, p, st_idx, load_raw, 0}, ssm_state, SW_L0CS, (bfloat128){0}, 1, 0);
                        float128 sp = v_convert_bf16_to_f32_all_b(raw, 0, (float128){0}, 1, 0);
                        S_vlm[2 * p]     = sp.v1;
                        S_vlm[2 * p + 1] = sp.v2;
                    }
#else
                    #pragma unroll 2
                    for (int kg = 0; kg < 32; ++kg) {
                        S_vlm[kg] = v_f32_ld_tnsr_b((int5){0, kg, st_idx, load_raw, 0}, ssm_state, SW_L0CS);
                    }
#endif
                } else {
                    #pragma unroll 2
                    for (int kg = 0; kg < 32; ++kg) {
                        S_vlm[kg] = 0.0f;
                    }
                }

                #pragma loop_unroll(1)
                for (int r = 0; r < seq_len; ++r) {
                    const int row = row_base + r;
                    const unsigned char rsh = (unsigned char)(128 + r);
                    const float64 d   = v_f32_shuffle_b(c_dec_v, rsh, 0, 0);
                    const float64 bt  = v_f32_shuffle_b(c_bet_v, rsh, 0, 0);
                    const float64 qkd = v_f32_shuffle_b(qk_vec,  rsh, 0, 0);
                    const float64 v16 = first_group(ld_bf16_linear_f32((int5){v_off + vcol, row, 0, 0, 0}, mixed_qkv));

                    float64 p_acc0 = 0.0f, p_acc1 = 0.0f, o_acc0 = 0.0f, o_acc1 = 0.0f;
                    if (seq_len <= 4) {
                        // Zero-shuffle VLM fast path: 4 independent accumulators hide 4-cycle FMA latency!
                        const int rb = r * 32;
                        #pragma unroll 2
                        for (int kg = 0; kg < 32; kg += 4) {
                            const float64 s0 = S_vlm[kg];
                            const float64 s1 = S_vlm[kg + 1];
                            const float64 s2 = S_vlm[kg + 2];
                            const float64 s3 = S_vlm[kg + 3];
                            p_acc0 = v_f32_mac_b(s0, k_sh_vlm[rb + kg],     p_acc0, 0, 1, 0);
                            p_acc1 = v_f32_mac_b(s1, k_sh_vlm[rb + kg + 1], p_acc1, 0, 1, 0);
                            o_acc0 = v_f32_mac_b(s0, q_sh_vlm[rb + kg],     o_acc0, 0, 1, 0);
                            o_acc1 = v_f32_mac_b(s1, q_sh_vlm[rb + kg + 1], o_acc1, 0, 1, 0);
                            p_acc0 = v_f32_mac_b(s2, k_sh_vlm[rb + kg + 2], p_acc0, 0, 1, 0);
                            p_acc1 = v_f32_mac_b(s3, k_sh_vlm[rb + kg + 3], p_acc1, 0, 1, 0);
                            o_acc0 = v_f32_mac_b(s2, q_sh_vlm[rb + kg + 2], o_acc0, 0, 1, 0);
                            o_acc1 = v_f32_mac_b(s3, q_sh_vlm[rb + kg + 3], o_acc1, 0, 1, 0);
                        }
                    } else {
                        const float64 q0 = k_sh_vlm[r];
                        const float64 q1 = k_sh_vlm[8 + r];
                        const float64 k0 = k_sh_vlm[16 + r];
                        const float64 k1 = k_sh_vlm[24 + r];
                        #pragma loop_unroll(1)
                        for (int j = 0; j < 8; ++j) {
                            const unsigned char sh0 = (unsigned char)(0x80 | j);
                            const unsigned char sh1 = (unsigned char)(0xA0 | j);
                            const float64 s0 = S_vlm[j];
                            p_acc0 = v_f32_mac_b(s0, v_f32_shuffle_b(k0, sh0, 0, 0), p_acc0, 0, 1, 0);
                            o_acc0 = v_f32_mac_b(s0, v_f32_shuffle_b(q0, sh0, 0, 0), o_acc0, 0, 1, 0);
                            const float64 s1 = S_vlm[8 + j];
                            p_acc1 = v_f32_mac_b(s1, v_f32_shuffle_b(k0, sh1, 0, 0), p_acc1, 0, 1, 0);
                            o_acc1 = v_f32_mac_b(s1, v_f32_shuffle_b(q0, sh1, 0, 0), o_acc1, 0, 1, 0);
                            const float64 s2 = S_vlm[16 + j];
                            p_acc0 = v_f32_mac_b(s2, v_f32_shuffle_b(k1, sh0, 0, 0), p_acc0, 0, 1, 0);
                            o_acc0 = v_f32_mac_b(s2, v_f32_shuffle_b(q1, sh0, 0, 0), o_acc0, 0, 1, 0);
                            const float64 s3 = S_vlm[24 + j];
                            p_acc1 = v_f32_mac_b(s3, v_f32_shuffle_b(k1, sh1, 0, 0), p_acc1, 0, 1, 0);
                            o_acc1 = v_f32_mac_b(s3, v_f32_shuffle_b(q1, sh1, 0, 0), o_acc1, 0, 1, 0);
                        }
                    }
                    const float64 pred  = sum_4_groups(p_acc0 + p_acc1);
                    const float64 out_s = sum_4_groups(o_acc0 + o_acc1);
                    const float64 upd   = (v16 - pred * d) * bt;
                    const float64 out16 = out_s * d + qkd * upd;

                    if (sub < 4) {
                        out_lo[r] = v_f32_mov_vb(out16, 0, out_lo[r], sub_mask, 0);
                    } else {
                        out_hi[r] = v_f32_mov_vb(out16, 0, out_hi[r], sub_mask, 0);
                    }

                    if (seq_len <= 4) {
                        const int rb = r * 32;
#ifdef GDN_STATE_BF16
                        // Zero-shuffle 4-way pipelined BF16 update + native 1-cycle convert & store!
                        #pragma unroll 2
                        for (int p = 0; p < 16; p += 2) {
                            const int k0i = p * 2;
                            const float64 d0 = S_vlm[k0i]     * d;
                            const float64 d1 = S_vlm[k0i + 1] * d;
                            const float64 d2 = S_vlm[k0i + 2] * d;
                            const float64 d3 = S_vlm[k0i + 3] * d;
                            const float64 n0 = v_f32_mac_b(k_sh_vlm[rb + k0i],     upd, d0, 0, 1, 0);
                            const float64 n1 = v_f32_mac_b(k_sh_vlm[rb + k0i + 1], upd, d1, 0, 1, 0);
                            const float64 n2 = v_f32_mac_b(k_sh_vlm[rb + k0i + 2], upd, d2, 0, 1, 0);
                            const float64 n3 = v_f32_mac_b(k_sh_vlm[rb + k0i + 3], upd, d3, 0, 1, 0);
                            S_vlm[k0i]     = n0; S_vlm[k0i + 1] = n1;
                            S_vlm[k0i + 2] = n2; S_vlm[k0i + 3] = n3;
                            const bfloat128 b0 = v_convert_f32_to_bf16_all_b((float128){n0, n1}, SW_RHNE, (bfloat128){0}, 1, 0);
                            const bfloat128 b1 = v_convert_f32_to_bf16_all_b((float128){n2, n3}, SW_RHNE, (bfloat128){0}, 1, 0);
                            v_bf16_st_tnsr((int5){0, p,     st_idx, row, 0}, post_states, b0);
                            v_bf16_st_tnsr((int5){0, p + 1, st_idx, row, 0}, post_states, b1);
                        }
#else
                        // Zero-shuffle 4-way pipelined FP32 update + store!
                        #pragma unroll 2
                        for (int kg = 0; kg < 32; kg += 4) {
                            const float64 d0 = S_vlm[kg]     * d;
                            const float64 d1 = S_vlm[kg + 1] * d;
                            const float64 d2 = S_vlm[kg + 2] * d;
                            const float64 d3 = S_vlm[kg + 3] * d;
                            const float64 n0 = v_f32_mac_b(k_sh_vlm[rb + kg],     upd, d0, 0, 1, 0);
                            const float64 n1 = v_f32_mac_b(k_sh_vlm[rb + kg + 1], upd, d1, 0, 1, 0);
                            const float64 n2 = v_f32_mac_b(k_sh_vlm[rb + kg + 2], upd, d2, 0, 1, 0);
                            const float64 n3 = v_f32_mac_b(k_sh_vlm[rb + kg + 3], upd, d3, 0, 1, 0);
                            S_vlm[kg]     = n0; S_vlm[kg + 1] = n1;
                            S_vlm[kg + 2] = n2; S_vlm[kg + 3] = n3;
                            v_f32_st_tnsr((int5){0, kg,     st_idx, row, 0}, post_states, n0);
                            v_f32_st_tnsr((int5){0, kg + 1, st_idx, row, 0}, post_states, n1);
                            v_f32_st_tnsr((int5){0, kg + 2, st_idx, row, 0}, post_states, n2);
                            v_f32_st_tnsr((int5){0, kg + 3, st_idx, row, 0}, post_states, n3);
                        }
#endif
                    } else {
                        const float64 k0 = k_sh_vlm[16 + r];
                        const float64 k1 = k_sh_vlm[24 + r];
#ifdef GDN_STATE_BF16
                        #pragma loop_unroll(1)
                        for (int p = 0; p < 4; ++p) {
                            const int j0 = p << 1;
                            const int j1 = j0 + 1;
                            const unsigned char sh0a = (unsigned char)(0x80 | j0), sh0b = (unsigned char)(0x80 | j1);
                            const unsigned char sh1a = (unsigned char)(0xA0 | j0), sh1b = (unsigned char)(0xA0 | j1);
                            const float64 n0a = v_f32_mac_b(v_f32_shuffle_b(k0, sh0a, 0, 0), upd, S_vlm[j0] * d, 0, 1, 0);
                            const float64 n0b = v_f32_mac_b(v_f32_shuffle_b(k0, sh0b, 0, 0), upd, S_vlm[j1] * d, 0, 1, 0);
                            S_vlm[j0] = n0a; S_vlm[j1] = n0b;
                            v_bf16_st_tnsr((int5){0, p, st_idx, row, 0}, post_states,
                                v_convert_f32_to_bf16_all_b((float128){n0a, n0b}, SW_RHNE, (bfloat128){0}, 1, 0));
                            const float64 n1a = v_f32_mac_b(v_f32_shuffle_b(k0, sh1a, 0, 0), upd, S_vlm[8 + j0] * d, 0, 1, 0);
                            const float64 n1b = v_f32_mac_b(v_f32_shuffle_b(k0, sh1b, 0, 0), upd, S_vlm[8 + j1] * d, 0, 1, 0);
                            S_vlm[8 + j0] = n1a; S_vlm[8 + j1] = n1b;
                            v_bf16_st_tnsr((int5){0, 4 + p, st_idx, row, 0}, post_states,
                                v_convert_f32_to_bf16_all_b((float128){n1a, n1b}, SW_RHNE, (bfloat128){0}, 1, 0));
                            const float64 n2a = v_f32_mac_b(v_f32_shuffle_b(k1, sh0a, 0, 0), upd, S_vlm[16 + j0] * d, 0, 1, 0);
                            const float64 n2b = v_f32_mac_b(v_f32_shuffle_b(k1, sh0b, 0, 0), upd, S_vlm[16 + j1] * d, 0, 1, 0);
                            S_vlm[16 + j0] = n2a; S_vlm[16 + j1] = n2b;
                            v_bf16_st_tnsr((int5){0, 8 + p, st_idx, row, 0}, post_states,
                                v_convert_f32_to_bf16_all_b((float128){n2a, n2b}, SW_RHNE, (bfloat128){0}, 1, 0));
                            const float64 n3a = v_f32_mac_b(v_f32_shuffle_b(k1, sh1a, 0, 0), upd, S_vlm[24 + j0] * d, 0, 1, 0);
                            const float64 n3b = v_f32_mac_b(v_f32_shuffle_b(k1, sh1b, 0, 0), upd, S_vlm[24 + j1] * d, 0, 1, 0);
                            S_vlm[24 + j0] = n3a; S_vlm[24 + j1] = n3b;
                            v_bf16_st_tnsr((int5){0, 12 + p, st_idx, row, 0}, post_states,
                                v_convert_f32_to_bf16_all_b((float128){n3a, n3b}, SW_RHNE, (bfloat128){0}, 1, 0));
                        }
#else
                        #pragma loop_unroll(1)
                        for (int j = 0; j < 8; ++j) {
                            const unsigned char sh0 = (unsigned char)(0x80 | j);
                            const unsigned char sh1 = (unsigned char)(0xA0 | j);
                            const float64 n0 = v_f32_mac_b(v_f32_shuffle_b(k0, sh0, 0, 0), upd, S_vlm[j] * d, 0, 1, 0);
                            const float64 n1 = v_f32_mac_b(v_f32_shuffle_b(k0, sh1, 0, 0), upd, S_vlm[8 + j] * d, 0, 1, 0);
                            const float64 n2 = v_f32_mac_b(v_f32_shuffle_b(k1, sh0, 0, 0), upd, S_vlm[16 + j] * d, 0, 1, 0);
                            const float64 n3 = v_f32_mac_b(v_f32_shuffle_b(k1, sh1, 0, 0), upd, S_vlm[24 + j] * d, 0, 1, 0);
                            S_vlm[j]      = n0; S_vlm[8 + j]  = n1;
                            S_vlm[16 + j] = n2; S_vlm[24 + j] = n3;
                            v_f32_st_tnsr((int5){0, j,      st_idx, row, 0}, post_states, n0);
                            v_f32_st_tnsr((int5){0, 8 + j,  st_idx, row, 0}, post_states, n1);
                            v_f32_st_tnsr((int5){0, 16 + j, st_idx, row, 0}, post_states, n2);
                            v_f32_st_tnsr((int5){0, 24 + j, st_idx, row, 0}, post_states, n3);
                        }
#endif
                    }
                }
            }

            // Pass 3: Single fused per-head RMSNorm + SiLU/Sigmoid(z) gate + BF16 store (0 LUTs!).
            const float64 nw0 = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, gdn_nw);
            const float64 nw1 = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, gdn_nw);
            #pragma loop_unroll(1)
            for (int r = 0; r < seq_len; ++r) {
                const int row = row_base + r;
                const float64 o0 = out_lo[r];
                const float64 o1 = out_hi[r];
                const float64 ss = v_f32_reduce_nolut_add(o0 * o0 + o1 * o1);
                const float64 rstd = gdn_rsqrt_nolut(ss * inv_128 + eps);
                float128 zp = ld_bf16_128_f32_l0cs((int5){out_h_off, row, 0, 0, 0}, z);
                float64 g0 = gdn_sigmoid_nolut(zp.v1);
                float64 g1 = gdn_sigmoid_nolut(zp.v2);
                if (!gate_is_sigmoid) {
                    g0 = g0 * zp.v1;
                    g1 = g1 * zp.v2;
                }
                const float64 y0 = (o0 * rstd * nw0) * g0;
                const float64 y1 = (o1 * rstd * nw1) * g1;
                bfloat128 yb = v_convert_f32_to_bf16_all_b(
                    (float128){y0, y1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
                v_bf16_st_tnsr((int5){out_h_off, row, 0, 0, 0}, normed_out, yb);
            }
        }
    }
}
