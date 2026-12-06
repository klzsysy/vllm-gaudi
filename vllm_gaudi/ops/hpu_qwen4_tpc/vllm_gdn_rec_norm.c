// Fused vLLM Gated DeltaNet: Gating (A_log/dt_bias) + Q/K L2Norm + S-step FP32 Recurrence
// (4x16 packed VLM state) + per-token post-state extraction + per-head Gated RMSNorm(out, z).
//
// Packed state layout: PyTorch [num_slots, vh * 8, 32, 64] FP32 (exact same storage as [num_slots, 32, 128, 128]).
// For (slot, h, vb), st_idx = h * 8 + vb, kg = khalf * 16 + j, lane = grp * 16 + vl:
//   S[kg][lane] = state_vk[slot, h, v = vb * 16 + vl, k = khalf * 64 + grp * 16 + j].
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   ssm_state:    [64, 32, vh * 8, num_slots] FP32
//   mixed_qkv:    [2*kh*128 + vh*128, B * S] BF16    (direct output of vllm_gdn_conv_silu)
//   ba:           [2 * vh, B * S] BF16               (ba[0..vh-1] = b/beta, ba[vh..2*vh-1] = a/alpha)
//   z:            [vh * 128, B * S] BF16             (gate tensor for RMSNormGated)
//   g_decay:      [vh] FP32                          (-exp(A_log))
//   dt_bias:      [vh] FP32
//   gdn_nw:       [128] FP32                         (RMSNormGated weight)
//   load_indices: [B] int32                          (<= 0 means zero initial state)
//
// Outputs:
//   post_states:  [64, 32, vh * 8, B * S] FP32       (post-token-r packed state for each (b, r))
//   normed_out:   [vh * 128, B * S] BF16             (ready directly for out_proj)
//
// Local VLM footprint: 32 + 8 + 8 = 48 vectors = 12 KiB (safely below 16 KiB limit; S <= 8).
__local__ float64 S_vlm[32];
__local__ float64 out_lo[8];
__local__ float64 out_hi[8];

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

static inline float64 silu_f32(float64 x) {
    return (0.5f * x) * (1.0f + tanh_f32(0.5f * x));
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

            // Pass 1: Gather per-token a, b and Q/K L2 norms (rsqrt_f32 LUT only).
            float64 c_a = 0.0f, c_b = 0.0f;
            float64 c_invq_v = 1.0f, c_invk_v = 1.0f, qk_vec = 0.0f;
            for (int r = 0; r < seq_len; ++r) {
                const int row = row_base + r;
                bool64 mr = v_i32_cmp_eq_b(lane_i, r, 0, (bool64){0}, 1, 0);
                // Qwen4 ba layout: [b (0..vh-1), a (vh..2*vh-1)]
                float64 bv = bcast_lane0(ld_bf16_linear_f32((int5){h, row, 0, 0, 0}, ba));
                float64 av = bcast_lane0(ld_bf16_linear_f32((int5){vh + h, row, 0, 0, 0}, ba));
                c_b = v_f32_mov_vb(bv, 0, c_b, mr, 0);
                c_a = v_f32_mov_vb(av, 0, c_a, mr, 0);

                float64 qf0 = ld_bf16_linear_f32((int5){q_off, row, 0, 0, 0}, mixed_qkv);
                float64 qf1 = ld_bf16_linear_f32((int5){q_off + 64, row, 0, 0, 0}, mixed_qkv);
                float64 kf0 = ld_bf16_linear_f32((int5){k_off, row, 0, 0, 0}, mixed_qkv);
                float64 kf1 = ld_bf16_linear_f32((int5){k_off + 64, row, 0, 0, 0}, mixed_qkv);
                float128 ssqk = v_f32_reduce_x2_add(qf0 * qf0 + qf1 * qf1, kf0 * kf0 + kf1 * kf1);
                float64 invq = rsqrt_f32(ssqk.v1 + l2_eps) * q_scale;
                float64 invk = rsqrt_f32(ssqk.v2 + l2_eps);
                c_invq_v = v_f32_mov_vb(invq, 0, c_invq_v, mr, 0);
                c_invk_v = v_f32_mov_vb(invk, 0, c_invk_v, mr, 0);

                float64 qkd = v_f32_reduce_nolut_add((qf0 * kf0 + qf1 * kf1) * (invq * invk));
                qk_vec = v_f32_mov_vb(qkd, 0, qk_vec, mr, 0);
            }
            float64 cx = c_a + dt_s;
            float64 csp = v_f32_sel_grt_f32_b(cx, 20.0f, cx, log_f32(1.0f + exp_f32(cx)), 0, cx, 1, 0);
            float64 c_dec_v = first_group(exp_f32(gd_s * csp));
            float64 c_bet_v = first_group(0.5f * (1.0f + tanh_f32(0.5f * c_b)));
            c_invq_v = first_group(c_invq_v);
            c_invk_v = first_group(c_invk_v);
            qk_vec = first_group(qk_vec);

            for (int r = 0; r < seq_len; ++r) {
                out_lo[r] = 0.0f;
                out_hi[r] = 0.0f;
            }

            // Pass 2: Recurrent delta update across all 8 x 16 = 128 V columns (no LUT calls!).
            for (int sub = 0; sub < 8; ++sub) {
                const int st_idx = h * 8 + sub;
                const int vcol = sub * 16;
                const int grp_idx = sub & 3;
                const bool64 sub_mask = v_i32_cmp_eq_b(lane_i >> 4, grp_idx, 0, (bool64){0}, 1, 0);

                if (valid_load) {
#ifdef GDN_STATE_BF16
                    #pragma unroll 1
                    for (int p = 0; p < 16; ++p) {
                        S_vlm[2 * p] = ld_bf16_linear_f32((int5){0, p, st_idx, load_raw, 0}, ssm_state);
                        S_vlm[2 * p + 1] = ld_bf16_linear_f32((int5){64, p, st_idx, load_raw, 0}, ssm_state);
                    }
#else
                    for (int kg = 0; kg < 32; ++kg) {
                        S_vlm[kg] = v_f32_ld_tnsr_b((int5){0, kg, st_idx, load_raw, 0}, ssm_state);
                    }
#endif
                } else {
                    for (int kg = 0; kg < 32; ++kg) {
                        S_vlm[kg] = 0.0f;
                    }
                }

                for (int r = 0; r < seq_len; ++r) {
                    const int row = row_base + r;
                    const unsigned char rsh = (unsigned char)(128 + r);
                    float64 d = v_f32_shuffle_b(c_dec_v, rsh, 0, 0);
                    float64 bt = v_f32_shuffle_b(c_bet_v, rsh, 0, 0);
                    float64 invk = v_f32_shuffle_b(c_invk_v, rsh, 0, 0);
                    float64 invq = v_f32_shuffle_b(c_invq_v, rsh, 0, 0);
                    float64 qkd = v_f32_shuffle_b(qk_vec, rsh, 0, 0);

                    float64 k0l = ld_bf16_linear_f32((int5){k_off, row, 0, 0, 0}, mixed_qkv) * invk;
                    float64 k0h = ld_bf16_linear_f32((int5){k_off + 8, row, 0, 0, 0}, mixed_qkv) * invk;
                    float64 k1l = ld_bf16_linear_f32((int5){k_off + 64, row, 0, 0, 0}, mixed_qkv) * invk;
                    float64 k1h = ld_bf16_linear_f32((int5){k_off + 72, row, 0, 0, 0}, mixed_qkv) * invk;
                    float64 q0l = ld_bf16_linear_f32((int5){q_off, row, 0, 0, 0}, mixed_qkv) * invq;
                    float64 q0h = ld_bf16_linear_f32((int5){q_off + 8, row, 0, 0, 0}, mixed_qkv) * invq;
                    float64 q1l = ld_bf16_linear_f32((int5){q_off + 64, row, 0, 0, 0}, mixed_qkv) * invq;
                    float64 q1h = ld_bf16_linear_f32((int5){q_off + 72, row, 0, 0, 0}, mixed_qkv) * invq;
                    float64 v16 = first_group(ld_bf16_linear_f32((int5){v_off + vcol, row, 0, 0, 0}, mixed_qkv));

                    float64 p_acc = 0.0f, o_acc = 0.0f;
                    #pragma unroll 4
                    for (int j = 0; j < 8; ++j) {
                        unsigned char sh = (unsigned char)(128 + j);
                        float64 s0 = S_vlm[j];
                        p_acc = v_f32_mac_b(s0, v_f32_shuffle_b(k0l, sh, 0, 0), p_acc, 0, 1, 0);
                        o_acc = v_f32_mac_b(s0, v_f32_shuffle_b(q0l, sh, 0, 0), o_acc, 0, 1, 0);
                        float64 s1 = S_vlm[8 + j];
                        p_acc = v_f32_mac_b(s1, v_f32_shuffle_b(k0h, sh, 0, 0), p_acc, 0, 1, 0);
                        o_acc = v_f32_mac_b(s1, v_f32_shuffle_b(q0h, sh, 0, 0), o_acc, 0, 1, 0);
                        float64 s2 = S_vlm[16 + j];
                        p_acc = v_f32_mac_b(s2, v_f32_shuffle_b(k1l, sh, 0, 0), p_acc, 0, 1, 0);
                        o_acc = v_f32_mac_b(s2, v_f32_shuffle_b(q1l, sh, 0, 0), o_acc, 0, 1, 0);
                        float64 s3 = S_vlm[24 + j];
                        p_acc = v_f32_mac_b(s3, v_f32_shuffle_b(k1h, sh, 0, 0), p_acc, 0, 1, 0);
                        o_acc = v_f32_mac_b(s3, v_f32_shuffle_b(q1h, sh, 0, 0), o_acc, 0, 1, 0);
                    }
                    float64 pred = sum_4_groups(p_acc);
                    float64 out_s = sum_4_groups(o_acc);
                    float64 upd = (v16 - pred * d) * bt;
                    float64 out16 = out_s * d + qkd * upd;

                    if (sub < 4) {
                        out_lo[r] = v_f32_mov_vb(out16, 0, out_lo[r], sub_mask, 0);
                    } else {
                        out_hi[r] = v_f32_mov_vb(out16, 0, out_hi[r], sub_mask, 0);
                    }

                    #pragma unroll 4
                    for (int j = 0; j < 8; ++j) {
                        unsigned char sh = (unsigned char)(128 + j);
                        float64 n0 = v_f32_mac_b(v_f32_shuffle_b(k0l, sh, 0, 0), upd, S_vlm[j] * d, 0, 1, 0);
                        float64 n1 = v_f32_mac_b(v_f32_shuffle_b(k0h, sh, 0, 0), upd, S_vlm[8 + j] * d, 0, 1, 0);
                        float64 n2 = v_f32_mac_b(v_f32_shuffle_b(k1l, sh, 0, 0), upd, S_vlm[16 + j] * d, 0, 1, 0);
                        float64 n3 = v_f32_mac_b(v_f32_shuffle_b(k1h, sh, 0, 0), upd, S_vlm[24 + j] * d, 0, 1, 0);
                        S_vlm[j]      = n0;
                        S_vlm[8 + j]  = n1;
                        S_vlm[16 + j] = n2;
                        S_vlm[24 + j] = n3;
#ifndef GDN_STATE_BF16
                        v_f32_st_tnsr((int5){0, j,      st_idx, row, 0}, post_states, n0);
                        v_f32_st_tnsr((int5){0, 8 + j,  st_idx, row, 0}, post_states, n1);
                        v_f32_st_tnsr((int5){0, 16 + j, st_idx, row, 0}, post_states, n2);
                        v_f32_st_tnsr((int5){0, 24 + j, st_idx, row, 0}, post_states, n3);
#endif
                    }
#ifdef GDN_STATE_BF16
                    #pragma unroll 1
                    for (int p = 0; p < 16; ++p) {
                        bfloat128 ob = v_convert_f32_to_bf16_all_b(
                            (float128){S_vlm[2 * p], S_vlm[2 * p + 1]}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
                        v_bf16_st_tnsr((int5){0, p, st_idx, row, 0}, post_states, ob);
                    }
#endif
                }
            }

            // Pass 3a: Per-head RMSNorm (rsqrt_f32 LUT only).
            {
                float64 nw0 = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, gdn_nw);
                float64 nw1 = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, gdn_nw);
                for (int r = 0; r < seq_len; ++r) {
                    float64 o0 = out_lo[r];
                    float64 o1 = out_hi[r];
                    float64 ss = v_f32_reduce_nolut_add(o0 * o0 + o1 * o1);
                    float64 rstd = rsqrt_f32(ss * inv_128 + eps);
                    out_lo[r] = o0 * rstd * nw0;
                    out_hi[r] = o1 * rstd * nw1;
                }
            }

            // Pass 3b: SiLU/Sigmoid(z) gate + BF16 store (tanh_f32 LUT only - zero LUT thrashing).
            for (int r = 0; r < seq_len; ++r) {
                const int row = row_base + r;
                float64 z0 = ld_bf16_linear_f32((int5){out_h_off, row, 0, 0, 0}, z);
                float64 z1 = ld_bf16_linear_f32((int5){out_h_off + 64, row, 0, 0, 0}, z);
                float64 g0 = 0.5f * (1.0f + tanh_f32(0.5f * z0));
                float64 g1 = 0.5f * (1.0f + tanh_f32(0.5f * z1));
                if (!gate_is_sigmoid) {
                    g0 = g0 * z0;
                    g1 = g1 * z1;
                }
                float64 y0 = out_lo[r] * g0;
                float64 y1 = out_hi[r] * g1;
                bfloat128 yb = v_convert_f32_to_bf16_all_b(
                    (float128){y0, y1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
                v_bf16_st_tnsr((int5){out_h_off, row, 0, 0, 0}, normed_out, yb);
            }
        }
    }
}
