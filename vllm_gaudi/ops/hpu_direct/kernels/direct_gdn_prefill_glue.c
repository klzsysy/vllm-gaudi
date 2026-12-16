// SPDX-License-Identifier: Apache-2.0
// 24-TPC Strictly 0-LUT Direct GDN & PLE Prefill Glue Kernels (7 modes)!
//   mode == 0: 2D-tiled GDN Causal Conv1d (K=4, st_base=st_len-3) + SiLU + Split Q/K/V + conv_state!
//              1-load native even/odd FP32, chunk_t=256. Grid: [64 * n_tb, 1, 1, 1, 1], 24 cores.
//   mode == 1: GDN ba = qkvz_ba[12288..12351, t0+r] -> g [32, seq_len] & beta [32, seq_len] FP32!
//              Grid: [seq_len, 1, 1, 1, 1], 24 cores.
//   mode == 2: 1-load native even/odd GDN Per-Head Gated RMSNorm on gdn_out + z -> attn_out!
//              Grid: [seq_len * 32, 1, 1, 1, 1], 24 cores.
//   mode == 3: 2D-tiled PLE Streaming Dilated Conv1d (K=4, dilation=3, st_len=9) + SiLU + ple_conv_state!
//              1-load native even/odd FP32, chunk_t=256. Grid: [64 * n_tb, 1, 1, 1, 1], 24 cores.
//   mode == 4: Exact 24-TPC Unpack of 4x16 TPC-packed GDN ssm_state [64,32,256] FP32 or [128,16,256] BF16
//              -> linear [128, 128, 32] FP32/BF16 (bit-exact with unpack_gdn_state_vk!). Grid: [256].
//   mode == 5: Exact 24-TPC Pack of linear [128, 128, 32] FP32/BF16 -> 4x16 TPC-packed GDN ssm_state
//              [64,32,256] FP32 or [128,16,256] BF16 (bit-exact with pack_gdn_state_vk!). Grid: [256].
//   mode == 6: Race-free conv_state tail store for in-place load_slot == store_slot when seq_len > 256.
//              Grid: [64], 24 cores.
// VLM footprint: 14.75 KiB, strictly 0 VPU LUTs!
#include "direct_common.h"

__local__ bfloat128 pgl_ring_b[9];
__local__ float64   pgl_ring_ev[9];
__local__ float64   pgl_ring_od[9];
__local__ float64   pgl_w[10];      // [we0, wo0, we1, wo1, we2, wo2, we3, wo3, be, bo]
__local__ bfloat128 pgl_gdn_vlm[32]; // 8 KiB VLM: fused mode 2 per-row FP8 quant buffer [4096]
__local__ float64   pgl_t16[16];
__local__ float64   pgl_t16_lo[16];

static inline float64 pgl_log_nolut(float64 x) {
    const int64 xi = as_int64(x);
    const int64 e = ((xi + 0x004afb0d) >> 23) - 127;
    const float64 m = as_float64(xi - (e << 23));
    const float64 z = (m - 1.0f) * d_recip_nolut(m + 1.0f);
    const float64 z2 = z * z;
    float64 p = v_f32_mac_b((float64)0.28571429f, z2, (float64)0.40000001f, 0, 1, 0);
    p = v_f32_mac_b(p, z2, (float64)0.66666669f, 0, 1, 0);
    p = v_f32_mac_b(p, z2, (float64)2.0f, 0, 1, 0);
    return v_f32_mac_b(v_convert_i32_to_f32_b(e, 0, 0, 1, 0), (float64)0.6931471806f, z * p, 0, 1, 0);
}

static inline float64 pgl_sigmoid_nolut(float64 g) {
    const float64 e = d_exp_nolut(-v_f32_abs_b(g, 0, g, 1, 0));
    const float64 r = d_recip_nolut((float64)1.0f + e);
    return v_f32_sel_less_f32_b(g, 0.0f, e * r, r, 0, r, 1, 0);
}

// Bit-exact FP32 linear {f0=[0..63], f1=[64..127]} -> Gaudi2 native {ev=[0,2..126], od=[1,3..127]}!
static inline float128 pgl_deinterleave_evod(
    float64 f0, float64 f1, int64 v_lane, int64 v_l16, int64 v_l8) {
    const float64 zf = (float64)0.0f;
    float64 e0 = zf, e1 = zf, o0 = zf, o1 = zf;
    for (int k = 0; k < 8; ++k) {
        const int se = k << 1;
        const int so = se + 1;
        const unsigned int be = (unsigned int)((se & 7) | ((se & 8) << 2) | 0x80);
        const unsigned int bo = (unsigned int)((so & 7) | ((so & 8) << 2) | 0x80);
        const uchar256 me = (uchar256)(uint64)(be * 0x01010101u);
        const uchar256 mo = (uchar256)(uint64)(bo * 0x01010101u);
        e0 = v_f32_sel_eq_i32_b(v_l8, k, v_f32_shuffle_b(f0, me, 0, 0), e0, 0, zf, 1, 0);
        e1 = v_f32_sel_eq_i32_b(v_l8, k, v_f32_shuffle_b(f1, me, 0, 0), e1, 0, zf, 1, 0);
        o0 = v_f32_sel_eq_i32_b(v_l8, k, v_f32_shuffle_b(f0, mo, 0, 0), o0, 0, zf, 1, 0);
        o1 = v_f32_sel_eq_i32_b(v_l8, k, v_f32_shuffle_b(f1, mo, 0, 0), o1, 0, zf, 1, 0);
    }
    float64 ev_lo = v_f32_sel_less_i32_b(v_lane, 32,
        v_f32_mov_dual_group_all_b(e0, 0xffffffff, 0, 2, 0, 0, D_W_ALL_DG, 0),
        v_f32_mov_dual_group_all_b(e1, 0xffffffff, 0, 0, 0, 2, D_W_ALL_DG, 0), 0, zf, 1, 0);
    float64 ev_hi = v_f32_sel_less_i32_b(v_lane, 32,
        v_f32_mov_dual_group_all_b(e0, 0xffffffff, 1, 3, 0, 0, D_W_ALL_DG, 0),
        v_f32_mov_dual_group_all_b(e1, 0xffffffff, 0, 0, 1, 3, D_W_ALL_DG, 0), 0, zf, 1, 0);
    float64 ev = v_f32_sel_less_i32_b(v_l16, 8, ev_lo, ev_hi, 0, zf, 1, 0);

    float64 od_lo = v_f32_sel_less_i32_b(v_lane, 32,
        v_f32_mov_dual_group_all_b(o0, 0xffffffff, 0, 2, 0, 0, D_W_ALL_DG, 0),
        v_f32_mov_dual_group_all_b(o1, 0xffffffff, 0, 0, 0, 2, D_W_ALL_DG, 0), 0, zf, 1, 0);
    float64 od_hi = v_f32_sel_less_i32_b(v_lane, 32,
        v_f32_mov_dual_group_all_b(o0, 0xffffffff, 1, 3, 0, 0, D_W_ALL_DG, 0),
        v_f32_mov_dual_group_all_b(o1, 0xffffffff, 0, 0, 1, 3, D_W_ALL_DG, 0), 0, zf, 1, 0);
    float64 od = v_f32_sel_less_i32_b(v_l16, 8, od_lo, od_hi, 0, zf, 1, 0);
    return (float128){ev, od};
}

// Self-inverse 4-stage butterfly 16x16 transpose inside EVERY 16-lane dual-group simultaneously!
static inline void pgl_transpose_16x16_dg(
    int64 l16, uchar256 ms1, uchar256 ms2, uchar256 ms4, uchar256 ms8) {
    bool64 b1 = v_i32_cmp_neq_b(l16 & 1, 0, 0, (bool64){0}, 1, 0);
    for (int k = 0; k < 16; k += 2) {
        float64 x = pgl_t16[k], y = pgl_t16[k + 1];
        float64 ys = v_f32_shuffle_b(y, ms1, 0, 0);
        float64 xs = v_f32_shuffle_b(x, ms1, 0, 0);
        pgl_t16[k]     = v_f32_mov_vb(ys, 0, x,  b1, 0);
        pgl_t16[k + 1] = v_f32_mov_vb(y,  0, xs, b1, 0);
    }
    bool64 b2 = v_i32_cmp_neq_b(l16 & 2, 0, 0, (bool64){0}, 1, 0);
    for (int k = 0; k < 16; k += 4) {
        for (int j = 0; j < 2; ++j) {
            float64 x = pgl_t16[k + j], y = pgl_t16[k + j + 2];
            float64 ys = v_f32_shuffle_b(y, ms2, 0, 0);
            float64 xs = v_f32_shuffle_b(x, ms2, 0, 0);
            pgl_t16[k + j]     = v_f32_mov_vb(ys, 0, x,  b2, 0);
            pgl_t16[k + j + 2] = v_f32_mov_vb(y,  0, xs, b2, 0);
        }
    }
    bool64 b4 = v_i32_cmp_neq_b(l16 & 4, 0, 0, (bool64){0}, 1, 0);
    for (int k = 0; k < 16; k += 8) {
        for (int j = 0; j < 4; ++j) {
            float64 x = pgl_t16[k + j], y = pgl_t16[k + j + 4];
            float64 ys = v_f32_shuffle_b(y, ms4, 0, 0);
            float64 xs = v_f32_shuffle_b(x, ms4, 0, 0);
            pgl_t16[k + j]     = v_f32_mov_vb(ys, 0, x,  b4, 0);
            pgl_t16[k + j + 4] = v_f32_mov_vb(y,  0, xs, b4, 0);
        }
    }
    bool64 b8 = v_i32_cmp_neq_b(l16 & 8, 0, 0, (bool64){0}, 1, 0);
    for (int j = 0; j < 8; ++j) {
        float64 x = pgl_t16[j], y = pgl_t16[j + 8];
        float64 ys = v_f32_shuffle_b(y, ms8, 0, 0);
        float64 xs = v_f32_shuffle_b(x, ms8, 0, 0);
        pgl_t16[j]     = v_f32_mov_vb(ys, 0, x,  b8, 0);
        pgl_t16[j + 8] = v_f32_mov_vb(y,  0, xs, b8, 0);
    }
}

void main(tensor t0_in, tensor t1_state, tensor t2_w, tensor t3_bias,
          tensor t4_aux0, tensor t5_aux1, tensor t6_out0, tensor t7_out1, tensor t8_out2,
          int tok_off, int seq_len, int st_len, int num_slots,
          int has_init, int load_slot, int store_slot, int flags, int mode, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const bfloat128 zbf = {0};

    // =========================================================================
    // MODE 0: 2D-Tiled 1-Load Native Even/Odd GDN Conv1d (K=4, st_base=st_len-3) + SiLU + Split!
    //   Grid: [64 * n_tb, 1, 1, 1, 1], chunk_t = 256, n_tb = (seq_len + 255) >> 8.
    //   flags bit0 = has_bias, bit1 = skip_store (used when valid_load && load==store && n_tb>1)
    // =========================================================================
    if (mode == 0) {
        if (seq_len <= 0) return;
        const int n_tb = (seq_len + 255) >> 8;
        const int total = 64 * n_tb;
        const int lim = (end[0] < total) ? end[0] : total;
        if (begin[0] >= lim) return;
        const int st_base = st_len - 3;
        const int valid_load = (has_init != 0) && (load_slot > 0) && (load_slot < num_slots);
        const int valid_store = (store_slot >= 0) && (store_slot < num_slots) && ((flags & 2) == 0);
        const int has_bias = flags & 1;

        const int64 v_lane = (int64)read_lane_id_4b_b();
        const int64 v_l16 = v_lane & 15;
        const int64 v_l8 = v_lane & 7;

        int prev_cg = -1;
        int cg = begin[0] / n_tb;
        int tb = begin[0] - cg * n_tb;
        bfloat128 w0_bf = zbf, w1_bf = zbf, w2_bf = zbf, w3_bf = zbf;
        float128 b_init = {0};

        #pragma loop_unroll(1)
        for (int wid = begin[0]; wid < lim; ++wid) {
            const int ch = cg << 7;
            if (cg != prev_cg) {
                w0_bf = v_convert_f32_to_bf16_all_b(
                    (float128){v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, t2_w),
                               v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, t2_w)},
                    SW_RHNE | SW_LINEAR, zbf, 1, 0);
                w1_bf = v_convert_f32_to_bf16_all_b(
                    (float128){v_f32_ld_tnsr_b((int5){ch,      1, 0, 0, 0}, t2_w),
                               v_f32_ld_tnsr_b((int5){ch + 64, 1, 0, 0, 0}, t2_w)},
                    SW_RHNE | SW_LINEAR, zbf, 1, 0);
                w2_bf = v_convert_f32_to_bf16_all_b(
                    (float128){v_f32_ld_tnsr_b((int5){ch,      2, 0, 0, 0}, t2_w),
                               v_f32_ld_tnsr_b((int5){ch + 64, 2, 0, 0, 0}, t2_w)},
                    SW_RHNE | SW_LINEAR, zbf, 1, 0);
                w3_bf = v_convert_f32_to_bf16_all_b(
                    (float128){v_f32_ld_tnsr_b((int5){ch,      3, 0, 0, 0}, t2_w),
                               v_f32_ld_tnsr_b((int5){ch + 64, 3, 0, 0, 0}, t2_w)},
                    SW_RHNE | SW_LINEAR, zbf, 1, 0);
                if (has_bias != 0) {
                    b_init = pgl_deinterleave_evod(
                        v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, t3_bias),
                        v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, t3_bias),
                        v_lane, v_l16, v_l8);
                } else {
                    b_init = (float128){0};
                }
                prev_cg = cg;
            }

            const int r_start = tb << 8;
            int r_end = r_start + 256;
            if (r_end > seq_len) r_end = seq_len;

            bfloat128 rb0 = zbf, rb1 = zbf, rb2 = zbf;
            if (r_start >= 3) {
                rb0 = v_bf16_ld_tnsr_b((int5){ch, tok_off + r_start - 3, 0, 0, 0}, t0_in);
                rb1 = v_bf16_ld_tnsr_b((int5){ch, tok_off + r_start - 2, 0, 0, 0}, t0_in);
                rb2 = v_bf16_ld_tnsr_b((int5){ch, tok_off + r_start - 1, 0, 0, 0}, t0_in);
            } else if (valid_load != 0) {
                rb0 = v_bf16_ld_tnsr_b((int5){ch, st_base + 0, load_slot, 0, 0}, t1_state);
                rb1 = v_bf16_ld_tnsr_b((int5){ch, st_base + 1, load_slot, 0, 0}, t1_state);
                rb2 = v_bf16_ld_tnsr_b((int5){ch, st_base + 2, load_slot, 0, 0}, t1_state);
            }

            const int is_q = (cg < 16);
            const int is_k = (cg >= 16 && cg < 32);
            const int out_ch = is_q ? ch : (is_k ? (ch - 2048) : (ch - 4096));

            int r = r_start;
            // Zero-spill 4-token unroll using native Gaudi2 v_bf16_mac_acc32_b (exact FP32 accum, -14 VRF regs!)
            #pragma loop_unroll(1)
            for (; r + 3 < r_end; r += 4) {
                const int row = tok_off + r;
                bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){ch, row + 0, 0, 0, 0}, t0_in);
                bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){ch, row + 1, 0, 0, 0}, t0_in);
                bfloat128 xb2 = v_bf16_ld_tnsr_b((int5){ch, row + 2, 0, 0, 0}, t0_in);
                bfloat128 xb3 = v_bf16_ld_tnsr_b((int5){ch, row + 3, 0, 0, 0}, t0_in);

                float128 a0 = v_bf16_mac_acc32_b(rb0, w0_bf, b_init, 0, 1, 0);
                float128 a1 = v_bf16_mac_acc32_b(rb1, w0_bf, b_init, 0, 1, 0);
                float128 a2 = v_bf16_mac_acc32_b(rb2, w0_bf, b_init, 0, 1, 0);
                float128 a3 = v_bf16_mac_acc32_b(xb0, w0_bf, b_init, 0, 1, 0);

                a0 = v_bf16_mac_acc32_b(rb1, w1_bf, a0, 0, 1, 0);
                a1 = v_bf16_mac_acc32_b(rb2, w1_bf, a1, 0, 1, 0);
                a2 = v_bf16_mac_acc32_b(xb0, w1_bf, a2, 0, 1, 0);
                a3 = v_bf16_mac_acc32_b(xb1, w1_bf, a3, 0, 1, 0);

                a0 = v_bf16_mac_acc32_b(rb2, w2_bf, a0, 0, 1, 0);
                a1 = v_bf16_mac_acc32_b(xb0, w2_bf, a1, 0, 1, 0);
                a2 = v_bf16_mac_acc32_b(xb1, w2_bf, a2, 0, 1, 0);
                a3 = v_bf16_mac_acc32_b(xb2, w2_bf, a3, 0, 1, 0);

                a0 = v_bf16_mac_acc32_b(xb0, w3_bf, a0, 0, 1, 0);
                a1 = v_bf16_mac_acc32_b(xb1, w3_bf, a1, 0, 1, 0);
                a2 = v_bf16_mac_acc32_b(xb2, w3_bf, a2, 0, 1, 0);
                a3 = v_bf16_mac_acc32_b(xb3, w3_bf, a3, 0, 1, 0);

                bfloat128 yb0 = v_convert_f32_to_bf16_all_b(a0, SW_RHNE, zbf, 1, 0);
                bfloat128 yb1 = v_convert_f32_to_bf16_all_b(a1, SW_RHNE, zbf, 1, 0);
                bfloat128 yb2 = v_convert_f32_to_bf16_all_b(a2, SW_RHNE, zbf, 1, 0);
                bfloat128 yb3 = v_convert_f32_to_bf16_all_b(a3, SW_RHNE, zbf, 1, 0);
                bfloat128 ob0, ob1, ob2, ob3;
                D_SILU_BF128_X4(yb0, yb1, yb2, yb3, ob0, ob1, ob2, ob3);

                if (is_q) {
                    v_bf16_st_tnsr((int5){out_ch, r + 0, 0, 0, 0}, t6_out0, ob0);
                    v_bf16_st_tnsr((int5){out_ch, r + 1, 0, 0, 0}, t6_out0, ob1);
                    v_bf16_st_tnsr((int5){out_ch, r + 2, 0, 0, 0}, t6_out0, ob2);
                    v_bf16_st_tnsr((int5){out_ch, r + 3, 0, 0, 0}, t6_out0, ob3);
                } else if (is_k) {
                    v_bf16_st_tnsr((int5){out_ch, r + 0, 0, 0, 0}, t7_out1, ob0);
                    v_bf16_st_tnsr((int5){out_ch, r + 1, 0, 0, 0}, t7_out1, ob1);
                    v_bf16_st_tnsr((int5){out_ch, r + 2, 0, 0, 0}, t7_out1, ob2);
                    v_bf16_st_tnsr((int5){out_ch, r + 3, 0, 0, 0}, t7_out1, ob3);
                } else {
                    v_bf16_st_tnsr((int5){out_ch, r + 0, 0, 0, 0}, t8_out2, ob0);
                    v_bf16_st_tnsr((int5){out_ch, r + 1, 0, 0, 0}, t8_out2, ob1);
                    v_bf16_st_tnsr((int5){out_ch, r + 2, 0, 0, 0}, t8_out2, ob2);
                    v_bf16_st_tnsr((int5){out_ch, r + 3, 0, 0, 0}, t8_out2, ob3);
                }

                rb0 = xb1; rb1 = xb2; rb2 = xb3;
            }
            #pragma loop_unroll(1)
            for (; r < r_end; ++r) {
                const int row = tok_off + r;
                bfloat128 x_bf = v_bf16_ld_tnsr_b((int5){ch, row, 0, 0, 0}, t0_in);
                float128 a0 = v_bf16_mac_acc32_b(rb0, w0_bf, b_init, 0, 1, 0);
                a0 = v_bf16_mac_acc32_b(rb1, w1_bf, a0, 0, 1, 0);
                a0 = v_bf16_mac_acc32_b(rb2, w2_bf, a0, 0, 1, 0);
                a0 = v_bf16_mac_acc32_b(x_bf, w3_bf, a0, 0, 1, 0);

                bfloat128 yb = v_convert_f32_to_bf16_all_b(a0, SW_RHNE, zbf, 1, 0);
                bfloat128 out_bf, _d1, _d2, _d3;
                D_SILU_BF128_X4(yb, zbf, zbf, zbf, out_bf, _d1, _d2, _d3);
                (void)_d1; (void)_d2; (void)_d3;

                if (is_q) {
                    v_bf16_st_tnsr((int5){out_ch, r, 0, 0, 0}, t6_out0, out_bf);
                } else if (is_k) {
                    v_bf16_st_tnsr((int5){out_ch, r, 0, 0, 0}, t7_out1, out_bf);
                } else {
                    v_bf16_st_tnsr((int5){out_ch, r, 0, 0, 0}, t8_out2, out_bf);
                }

                rb0 = rb1; rb1 = rb2; rb2 = x_bf;
            }

            if ((tb == n_tb - 1) && (valid_store != 0)) {
                for (int p = 0; p < st_base; ++p) {
                    v_bf16_st_tnsr((int5){ch, p, store_slot, 0, 0}, t1_state, zbf);
                }
                v_bf16_st_tnsr((int5){ch, st_base + 0, store_slot, 0, 0}, t1_state, rb0);
                v_bf16_st_tnsr((int5){ch, st_base + 1, store_slot, 0, 0}, t1_state, rb1);
                v_bf16_st_tnsr((int5){ch, st_base + 2, store_slot, 0, 0}, t1_state, rb2);
            }

            ++tb;
            if (tb == n_tb) {
                tb = 0;
                ++cg;
            }
        }
        return;
    }

    // =========================================================================
    // MODE 1: GDN ba = qkvz_ba[12288..12351, t0+r] -> g [32, seq_len] & beta [32, seq_len] FP32
    // =========================================================================
    if (mode == 1) {
        const int lim = (end[0] < seq_len) ? end[0] : seq_len;
        if (begin[0] >= lim) return;
        float64 gd = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, t4_aux0);
        float64 dt = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, t5_aux1);

        #pragma loop_unroll(1)
        for (int r = begin[0]; r < lim; ++r) {
            const int row = tok_off + r;
            float64 ba = d_ld_bf16_linear_f32((int5){12288, row, 0, 0, 0}, t0_in);
            float64 a_v = v_f32_mov_dual_group_all_b(ba, 0xffffffff, 2, 3, 2, 3, D_W_ALL_DG, 0);
            float64 x = a_v + dt;
            float64 sp = v_f32_sel_grt_f32_b(x, 20.0f, x, pgl_log_nolut((float64)1.0f + d_exp_nolut(x)), 0, x, 1, 0);
            float64 g_v = gd * sp;
            float64 beta_v = pgl_sigmoid_nolut(ba);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t6_out0, g_v, 31, 0);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t7_out1, beta_v, 31, 0);
        }
        return;
    }

    // =========================================================================
    // MODE 2: 4-Head Interleaved GDN Per-Head Gated RMSNorm on gdn_out + z!
    //   flags bit0 = gate_is_sig
    //   flags bit1 = do_fp8_quant (grid=[seq_len]: writes t7_out1=FP8[4096,T] + t8_out2=FP32[T], skips t6_out0!)
    //     When do_fp8_quant==0: grid=[seq_len*8], writes t6_out0=BF16[4096,T]
    //     When do_fp8_quant==1: grid=[seq_len], st_len=as_uint(fp8_max), writes t7_out1+t8_out2!
    // =========================================================================
    if (mode == 2) {
        const int gate_is_sig = flags & 1;
        const int do_quant = (flags >> 1) & 1;
        const float inv_128 = 1.0f / 128.0f;
        const float64 v_eps = (float64)eps;
        const uint64 lid = as_uint64(read_lane_id_4b_b());
        const uint64 l8 = lid & 7u;
        const uint64 grp = (lid & 8u) << 2;
        const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
        const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
        const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
        const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);

        bfloat128 nw_bf = v_convert_f32_to_bf16_all_b(
            (float128){v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, t2_w),
                       v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, t2_w)},
            SW_RHNE | SW_LINEAR, zbf, 1, 0);

        if (do_quant != 0) {
            const int lim = (end[0] < seq_len) ? end[0] : seq_len;
            if (begin[0] >= lim) return;
            const float fp8_max = as_float(st_len);
            const float inv_fp8_max = 1.0f / (fp8_max * 0.99f);
            const minifloat256 zf8 = {0};

            #pragma loop_unroll(1)
            for (int r = begin[0]; r < lim; ++r) {
                const int row = tok_off + r;
                bfloat128 am0 = zbf, am1 = zbf, am2 = zbf, am3 = zbf;
                #pragma loop_unroll(1)
                for (int g = 0; g < 8; ++g) {
                    const int h0 = g << 2;
                    const int h_off = h0 << 7;
                    bfloat128 ob0 = v_bf16_ld_tnsr_b((int5){0, h0 + 0, r, 0, 0}, t4_aux0);
                    bfloat128 ob1 = v_bf16_ld_tnsr_b((int5){0, h0 + 1, r, 0, 0}, t4_aux0);
                    bfloat128 ob2 = v_bf16_ld_tnsr_b((int5){0, h0 + 2, r, 0, 0}, t4_aux0);
                    bfloat128 ob3 = v_bf16_ld_tnsr_b((int5){0, h0 + 3, r, 0, 0}, t4_aux0);
                    float128 s0f = v_bf16_mac_acc32_b(ob0, ob0, (float128){0}, 0, 1, 0);
                    float128 s1f = v_bf16_mac_acc32_b(ob1, ob1, (float128){0}, 0, 1, 0);
                    float128 s2f = v_bf16_mac_acc32_b(ob2, ob2, (float128){0}, 0, 1, 0);
                    float128 s3f = v_bf16_mac_acc32_b(ob3, ob3, (float128){0}, 0, 1, 0);
                    float64 ss0 = s0f.v1 + s0f.v2, ss1 = s1f.v1 + s1f.v2;
                    float64 ss2 = s2f.v1 + s2f.v2, ss3 = s3f.v1 + s3f.v2;
                    D_SUM64_X4(ss0, ss1, ss2, ss3, ms8, ms4, ms2, ms1);
                    ss0 = ss0 * inv_128 + v_eps; ss1 = ss1 * inv_128 + v_eps;
                    ss2 = ss2 * inv_128 + v_eps; ss3 = ss3 * inv_128 + v_eps;
                    float64 rs0, rs1, rs2, rs3;
                    D_RSQRT_FAST_X4(ss0, ss1, ss2, ss3, rs0, rs1, rs2, rs3);
                    bfloat128 nb0 = v_bf16_mul_b(ob0, v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs0, rs0}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 nb1 = v_bf16_mul_b(ob1, v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs1, rs1}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 nb2 = v_bf16_mul_b(ob2, v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs2, rs2}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 nb3 = v_bf16_mul_b(ob3, v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs3, rs3}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
                    bfloat128 zb0 = v_bf16_ld_tnsr_b((int5){8192 + h_off,       row, 0, 0, 0}, t0_in);
                    bfloat128 zb1 = v_bf16_ld_tnsr_b((int5){8192 + h_off + 128, row, 0, 0, 0}, t0_in);
                    bfloat128 zb2 = v_bf16_ld_tnsr_b((int5){8192 + h_off + 256, row, 0, 0, 0}, t0_in);
                    bfloat128 zb3 = v_bf16_ld_tnsr_b((int5){8192 + h_off + 384, row, 0, 0, 0}, t0_in);
                    bfloat128 gb0, gb1, gb2, gb3;
                    if (gate_is_sig != 0) {
                        D_SIGMOID_BF128_X4(zb0, zb1, zb2, zb3, gb0, gb1, gb2, gb3);
                    } else {
                        D_SILU_BF128_X4(zb0, zb1, zb2, zb3, gb0, gb1, gb2, gb3);
                    }
                    bfloat128 y0 = v_bf16_mul_b(nb0, gb0, 0, zbf, 1, 0);
                    bfloat128 y1 = v_bf16_mul_b(nb1, gb1, 0, zbf, 1, 0);
                    bfloat128 y2 = v_bf16_mul_b(nb2, gb2, 0, zbf, 1, 0);
                    bfloat128 y3 = v_bf16_mul_b(nb3, gb3, 0, zbf, 1, 0);
                    pgl_gdn_vlm[h0 + 0] = y0;
                    pgl_gdn_vlm[h0 + 1] = y1;
                    pgl_gdn_vlm[h0 + 2] = y2;
                    pgl_gdn_vlm[h0 + 3] = y3;
                    am0 = v_bf16_max_b(am0, v_bf16_abs_b(y0, 0, zbf, 1, 0), 0, am0, 1, 0);
                    am1 = v_bf16_max_b(am1, v_bf16_abs_b(y1, 0, zbf, 1, 0), 0, am1, 1, 0);
                    am2 = v_bf16_max_b(am2, v_bf16_abs_b(y2, 0, zbf, 1, 0), 0, am2, 1, 0);
                    am3 = v_bf16_max_b(am3, v_bf16_abs_b(y3, 0, zbf, 1, 0), 0, am3, 1, 0);
                }
                bfloat128 amax_b = v_bf16_max_b(v_bf16_max_b(am0, am1, 0, am0, 1, 0),
                                                v_bf16_max_b(am2, am3, 0, am2, 1, 0), 0, am0, 1, 0);
                float128 af = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
                float64 amax = v_f32_max_b(af.v1, af.v2, 0, af.v1, 1, 0);
                amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_mov_dual_group_all_b(amax, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms8, 0, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms4, 0, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms2, 0, 0), 0, amax, 1, 0);
                amax = v_f32_max_b(amax, v_f32_shuffle_b(amax, ms1, 0, 0), 0, amax, 1, 0);
                float64 sc = (amax + (float64)1e-8f) * (float64)inv_fp8_max;
                v_f32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, t8_out2, sc, 0, 0);
                float64 inv_s = d_recip_fast(sc);
                bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, zbf, 1, 0);
                #pragma loop_unroll(1)
                for (int j = 0; j < 32; j += 4) {
                    bfloat128 q0 = v_bf16_mul_b(pgl_gdn_vlm[j],     inv_b, 0, zbf, 1, 0);
                    bfloat128 q1 = v_bf16_mul_b(pgl_gdn_vlm[j + 1], inv_b, 0, zbf, 1, 0);
                    bfloat128 q2 = v_bf16_mul_b(pgl_gdn_vlm[j + 2], inv_b, 0, zbf, 1, 0);
                    bfloat128 q3 = v_bf16_mul_b(pgl_gdn_vlm[j + 3], inv_b, 0, zbf, 1, 0);
                    v_f8_st_tnsr((int5){j << 7,       row, 0, 0, 0}, t7_out1,
                                 v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE, zf8, 1, 0));
                    v_f8_st_tnsr((int5){(j + 2) << 7, row, 0, 0, 0}, t7_out1,
                                 v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE, zf8, 1, 0));
                }
            }
            return;
        }

        const int total = seq_len << 3;
        const int lim = (end[0] < total) ? end[0] : total;
        if (begin[0] >= lim) return;

        #pragma loop_unroll(1)
        for (int wid = begin[0]; wid < lim; ++wid) {
            const int r = wid >> 3;
            const int h0 = (wid & 7) << 2;
            const int row = tok_off + r;
            const int h_off = h0 << 7;

            bfloat128 ob0 = v_bf16_ld_tnsr_b((int5){0, h0 + 0, r, 0, 0}, t4_aux0);
            bfloat128 ob1 = v_bf16_ld_tnsr_b((int5){0, h0 + 1, r, 0, 0}, t4_aux0);
            bfloat128 ob2 = v_bf16_ld_tnsr_b((int5){0, h0 + 2, r, 0, 0}, t4_aux0);
            bfloat128 ob3 = v_bf16_ld_tnsr_b((int5){0, h0 + 3, r, 0, 0}, t4_aux0);
            float128 s0f = v_bf16_mac_acc32_b(ob0, ob0, (float128){0}, 0, 1, 0);
            float128 s1f = v_bf16_mac_acc32_b(ob1, ob1, (float128){0}, 0, 1, 0);
            float128 s2f = v_bf16_mac_acc32_b(ob2, ob2, (float128){0}, 0, 1, 0);
            float128 s3f = v_bf16_mac_acc32_b(ob3, ob3, (float128){0}, 0, 1, 0);
            float64 ss0 = s0f.v1 + s0f.v2, ss1 = s1f.v1 + s1f.v2;
            float64 ss2 = s2f.v1 + s2f.v2, ss3 = s3f.v1 + s3f.v2;

            D_SUM64_X4(ss0, ss1, ss2, ss3, ms8, ms4, ms2, ms1);
            ss0 = ss0 * inv_128 + v_eps;
            ss1 = ss1 * inv_128 + v_eps;
            ss2 = ss2 * inv_128 + v_eps;
            ss3 = ss3 * inv_128 + v_eps;
            float64 rs0, rs1, rs2, rs3;
            D_RSQRT_FAST_X4(ss0, ss1, ss2, ss3, rs0, rs1, rs2, rs3);

            bfloat128 nb0 = v_bf16_mul_b(ob0, v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs0, rs0}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
            bfloat128 nb1 = v_bf16_mul_b(ob1, v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs1, rs1}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
            bfloat128 nb2 = v_bf16_mul_b(ob2, v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs2, rs2}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
            bfloat128 nb3 = v_bf16_mul_b(ob3, v_bf16_mul_b(nw_bf, v_convert_f32_to_bf16_all_b((float128){rs3, rs3}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);

            bfloat128 zb0 = v_bf16_ld_tnsr_b((int5){8192 + h_off,       row, 0, 0, 0}, t0_in);
            bfloat128 zb1 = v_bf16_ld_tnsr_b((int5){8192 + h_off + 128, row, 0, 0, 0}, t0_in);
            bfloat128 zb2 = v_bf16_ld_tnsr_b((int5){8192 + h_off + 256, row, 0, 0, 0}, t0_in);
            bfloat128 zb3 = v_bf16_ld_tnsr_b((int5){8192 + h_off + 384, row, 0, 0, 0}, t0_in);

            bfloat128 gb0, gb1, gb2, gb3;
            if (gate_is_sig != 0) {
                D_SIGMOID_BF128_X4(zb0, zb1, zb2, zb3, gb0, gb1, gb2, gb3);
            } else {
                D_SILU_BF128_X4(zb0, zb1, zb2, zb3, gb0, gb1, gb2, gb3);
            }

            v_bf16_st_tnsr((int5){h_off,       row, 0, 0, 0}, t6_out0, v_bf16_mul_b(nb0, gb0, 0, zbf, 1, 0));
            v_bf16_st_tnsr((int5){h_off + 128, row, 0, 0, 0}, t6_out0, v_bf16_mul_b(nb1, gb1, 0, zbf, 1, 0));
            v_bf16_st_tnsr((int5){h_off + 256, row, 0, 0, 0}, t6_out0, v_bf16_mul_b(nb2, gb2, 0, zbf, 1, 0));
            v_bf16_st_tnsr((int5){h_off + 384, row, 0, 0, 0}, t6_out0, v_bf16_mul_b(nb3, gb3, 0, zbf, 1, 0));
        }
        return;
    }

    // =========================================================================
    // MODE 3: 2D-Tiled 1-Load Native Even/Odd PLE Dilated Conv1d (K=4, dilation=3, st_len=9)!
    //   Grid: [64 * n_tb, 1, 1, 1, 1], chunk_t = 256, n_tb = (seq_len + 255) >> 8.
    //   flags bit1 = skip_store
    // =========================================================================
    if (mode == 3) {
        if (seq_len <= 0) return;
        const int n_tb = (seq_len + 255) >> 8;
        const int total = 64 * n_tb;
        const int lim = (end[0] < total) ? end[0] : total;
        if (begin[0] >= lim) return;
        const int valid_load = (has_init != 0) && (load_slot > 0) && (load_slot < num_slots);
        const int valid_store = (store_slot >= 0) && (store_slot < num_slots) && ((flags & 2) == 0);

        const int64 v_lane = (int64)read_lane_id_4b_b();
        const int64 v_l16 = v_lane & 15;
        const int64 v_l8 = v_lane & 7;

        int prev_cg = -1;
        int cg = begin[0] / n_tb;
        int tb = begin[0] - cg * n_tb;

        #pragma loop_unroll(1)
        for (int wid = begin[0]; wid < lim; ++wid) {
            const int ch = cg << 7;
            if (cg != prev_cg) {
                float128 w0p = pgl_deinterleave_evod(
                    v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, t2_w),
                    v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, t2_w),
                    v_lane, v_l16, v_l8);
                pgl_w[0] = w0p.v1; pgl_w[1] = w0p.v2;
                float128 w1p = pgl_deinterleave_evod(
                    v_f32_ld_tnsr_b((int5){ch,      1, 0, 0, 0}, t2_w),
                    v_f32_ld_tnsr_b((int5){ch + 64, 1, 0, 0, 0}, t2_w),
                    v_lane, v_l16, v_l8);
                pgl_w[2] = w1p.v1; pgl_w[3] = w1p.v2;
                float128 w2p = pgl_deinterleave_evod(
                    v_f32_ld_tnsr_b((int5){ch,      2, 0, 0, 0}, t2_w),
                    v_f32_ld_tnsr_b((int5){ch + 64, 2, 0, 0, 0}, t2_w),
                    v_lane, v_l16, v_l8);
                pgl_w[4] = w2p.v1; pgl_w[5] = w2p.v2;
                float128 w3p = pgl_deinterleave_evod(
                    v_f32_ld_tnsr_b((int5){ch,      3, 0, 0, 0}, t2_w),
                    v_f32_ld_tnsr_b((int5){ch + 64, 3, 0, 0, 0}, t2_w),
                    v_lane, v_l16, v_l8);
                pgl_w[6] = w3p.v1; pgl_w[7] = w3p.v2;
                prev_cg = cg;
            }

            const int r_start = tb << 8;
            int r_end = r_start + 256;
            if (r_end > seq_len) r_end = seq_len;

            for (int k = 0; k < 9; ++k) {
                const int ir = r_start - 9 + k;
                bfloat128 rb = zbf;
                if (ir >= 0) {
                    rb = v_bf16_ld_tnsr_b((int5){ch, tok_off + ir, 0, 0, 0}, t0_in);
                } else if (valid_load != 0) {
                    rb = v_bf16_ld_tnsr_b((int5){ch, 9 + ir, load_slot, 0, 0}, t1_state);
                }
                pgl_ring_b[k] = rb;
                float128 rf = v_convert_bf16_to_f32_all_b(rb, 0, (float128){0}, 1, 0);
                pgl_ring_ev[k] = rf.v1;
                pgl_ring_od[k] = rf.v2;
            }

            int rp = 0;
            int r = r_start;
            #pragma loop_unroll(1)
            for (; r + 3 < r_end; r += 4) {
                const int row = tok_off + r;
                bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){ch, row + 0, 0, 0, 0}, t0_in);
                bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){ch, row + 1, 0, 0, 0}, t0_in);
                bfloat128 xb2 = v_bf16_ld_tnsr_b((int5){ch, row + 2, 0, 0, 0}, t0_in);
                bfloat128 xb3 = v_bf16_ld_tnsr_b((int5){ch, row + 3, 0, 0, 0}, t0_in);
                float128 xf0 = v_convert_bf16_to_f32_all_b(xb0, 0, (float128){0}, 1, 0);
                float128 xf1 = v_convert_bf16_to_f32_all_b(xb1, 0, (float128){0}, 1, 0);
                float128 xf2 = v_convert_bf16_to_f32_all_b(xb2, 0, (float128){0}, 1, 0);
                float128 xf3 = v_convert_bf16_to_f32_all_b(xb3, 0, (float128){0}, 1, 0);

                const int i0 = rp;
                int i1 = rp + 1; if (i1 >= 9) i1 -= 9;
                int i2 = rp + 2; if (i2 >= 9) i2 -= 9;
                int i3 = rp + 3; if (i3 >= 9) i3 -= 9;
                int i4 = rp + 4; if (i4 >= 9) i4 -= 9;
                int i5 = rp + 5; if (i5 >= 9) i5 -= 9;
                int i6 = rp + 6; if (i6 >= 9) i6 -= 9;
                int i7 = rp + 7; if (i7 >= 9) i7 -= 9;
                int i8 = rp + 8; if (i8 >= 9) i8 -= 9;

                float64 we0 = pgl_w[0], wo0 = pgl_w[1];
                float64 a0e = pgl_ring_ev[i0] * we0, a0o = pgl_ring_od[i0] * wo0;
                float64 a1e = pgl_ring_ev[i1] * we0, a1o = pgl_ring_od[i1] * wo0;
                float64 a2e = pgl_ring_ev[i2] * we0, a2o = pgl_ring_od[i2] * wo0;
                float64 a3e = pgl_ring_ev[i3] * we0, a3o = pgl_ring_od[i3] * wo0;

                float64 we1 = pgl_w[2], wo1 = pgl_w[3];
                a0e = v_f32_mac_b(pgl_ring_ev[i3], we1, a0e, 0, 1, 0);
                a0o = v_f32_mac_b(pgl_ring_od[i3], wo1, a0o, 0, 1, 0);
                a1e = v_f32_mac_b(pgl_ring_ev[i4], we1, a1e, 0, 1, 0);
                a1o = v_f32_mac_b(pgl_ring_od[i4], wo1, a1o, 0, 1, 0);
                a2e = v_f32_mac_b(pgl_ring_ev[i5], we1, a2e, 0, 1, 0);
                a2o = v_f32_mac_b(pgl_ring_od[i5], wo1, a2o, 0, 1, 0);
                a3e = v_f32_mac_b(pgl_ring_ev[i6], we1, a3e, 0, 1, 0);
                a3o = v_f32_mac_b(pgl_ring_od[i6], wo1, a3o, 0, 1, 0);

                float64 we2 = pgl_w[4], wo2 = pgl_w[5];
                a0e = v_f32_mac_b(pgl_ring_ev[i6], we2, a0e, 0, 1, 0);
                a0o = v_f32_mac_b(pgl_ring_od[i6], wo2, a0o, 0, 1, 0);
                a1e = v_f32_mac_b(pgl_ring_ev[i7], we2, a1e, 0, 1, 0);
                a1o = v_f32_mac_b(pgl_ring_od[i7], wo2, a1o, 0, 1, 0);
                a2e = v_f32_mac_b(pgl_ring_ev[i8], we2, a2e, 0, 1, 0);
                a2o = v_f32_mac_b(pgl_ring_od[i8], wo2, a2o, 0, 1, 0);
                a3e = v_f32_mac_b(xf0.v1,          we2, a3e, 0, 1, 0);
                a3o = v_f32_mac_b(xf0.v2,          wo2, a3o, 0, 1, 0);

                float64 we3 = pgl_w[6], wo3 = pgl_w[7];
                a0e = v_f32_mac_b(xf0.v1, we3, a0e, 0, 1, 0);
                a0o = v_f32_mac_b(xf0.v2, wo3, a0o, 0, 1, 0);
                a1e = v_f32_mac_b(xf1.v1, we3, a1e, 0, 1, 0);
                a1o = v_f32_mac_b(xf1.v2, wo3, a1o, 0, 1, 0);
                a2e = v_f32_mac_b(xf2.v1, we3, a2e, 0, 1, 0);
                a2o = v_f32_mac_b(xf2.v2, wo3, a2o, 0, 1, 0);
                a3e = v_f32_mac_b(xf3.v1, we3, a3e, 0, 1, 0);
                a3o = v_f32_mac_b(xf3.v2, wo3, a3o, 0, 1, 0);

                bfloat128 yb0 = v_convert_f32_to_bf16_all_b((float128){a0e, a0o}, SW_RHNE, zbf, 1, 0);
                bfloat128 yb1 = v_convert_f32_to_bf16_all_b((float128){a1e, a1o}, SW_RHNE, zbf, 1, 0);
                bfloat128 yb2 = v_convert_f32_to_bf16_all_b((float128){a2e, a2o}, SW_RHNE, zbf, 1, 0);
                bfloat128 yb3 = v_convert_f32_to_bf16_all_b((float128){a3e, a3o}, SW_RHNE, zbf, 1, 0);
                bfloat128 ob0, ob1, ob2, ob3;
                D_SILU_BF128_X4(yb0, yb1, yb2, yb3, ob0, ob1, ob2, ob3);

                v_bf16_st_tnsr((int5){ch, row + 0, 0, 0, 0}, t6_out0, ob0);
                v_bf16_st_tnsr((int5){ch, row + 1, 0, 0, 0}, t6_out0, ob1);
                v_bf16_st_tnsr((int5){ch, row + 2, 0, 0, 0}, t6_out0, ob2);
                v_bf16_st_tnsr((int5){ch, row + 3, 0, 0, 0}, t6_out0, ob3);

                pgl_ring_b[i0] = xb0; pgl_ring_ev[i0] = xf0.v1; pgl_ring_od[i0] = xf0.v2;
                pgl_ring_b[i1] = xb1; pgl_ring_ev[i1] = xf1.v1; pgl_ring_od[i1] = xf1.v2;
                pgl_ring_b[i2] = xb2; pgl_ring_ev[i2] = xf2.v1; pgl_ring_od[i2] = xf2.v2;
                pgl_ring_b[i3] = xb3; pgl_ring_ev[i3] = xf3.v1; pgl_ring_od[i3] = xf3.v2;
                rp = i4;
            }
            #pragma loop_unroll(1)
            for (; r < r_end; ++r) {
                const int row = tok_off + r;
                bfloat128 x_bf = v_bf16_ld_tnsr_b((int5){ch, row, 0, 0, 0}, t0_in);
                float128 xf = v_convert_bf16_to_f32_all_b(x_bf, 0, (float128){0}, 1, 0);

                const int i0 = rp;
                int i1 = rp + 3; if (i1 >= 9) i1 -= 9;
                int i2 = rp + 6; if (i2 >= 9) i2 -= 9;

                float64 ae = pgl_ring_ev[i0] * pgl_w[0];
                float64 ao = pgl_ring_od[i0] * pgl_w[1];
                ae = v_f32_mac_b(pgl_ring_ev[i1], pgl_w[2], ae, 0, 1, 0);
                ao = v_f32_mac_b(pgl_ring_od[i1], pgl_w[3], ao, 0, 1, 0);
                ae = v_f32_mac_b(pgl_ring_ev[i2], pgl_w[4], ae, 0, 1, 0);
                ao = v_f32_mac_b(pgl_ring_od[i2], pgl_w[5], ao, 0, 1, 0);
                ae = v_f32_mac_b(xf.v1,           pgl_w[6], ae, 0, 1, 0);
                ao = v_f32_mac_b(xf.v2,           pgl_w[7], ao, 0, 1, 0);

                bfloat128 yb = v_convert_f32_to_bf16_all_b((float128){ae, ao}, SW_RHNE, zbf, 1, 0);
                bfloat128 out_bf, _d1, _d2, _d3;
                D_SILU_BF128_X4(yb, zbf, zbf, zbf, out_bf, _d1, _d2, _d3);
                (void)_d1; (void)_d2; (void)_d3;
                v_bf16_st_tnsr((int5){ch, row, 0, 0, 0}, t6_out0, out_bf);

                pgl_ring_b[rp]  = x_bf;
                pgl_ring_ev[rp] = xf.v1;
                pgl_ring_od[rp] = xf.v2;
                ++rp;
                if (rp == 9) rp = 0;
            }

            if ((tb == n_tb - 1) && (valid_store != 0)) {
                for (int k = 0; k < 9; ++k) {
                    int idx = rp + k;
                    if (idx >= 9) idx -= 9;
                    v_bf16_st_tnsr((int5){ch, k, store_slot, 0, 0}, t1_state, pgl_ring_b[idx]);
                }
            }

            ++tb;
            if (tb == n_tb) {
                tb = 0;
                ++cg;
            }
        }
        return;
    }

    // =========================================================================
    // MODE 4: Unpack 4x16 TPC-packed GDN ssm_state -> linear [128, 128, 32] (FP32 or BF16)!
    //   t1_state: packed slot [64, 32, 256] FP32 (flags bit0==0) or [128, 16, 256] BF16 (flags bit0==1)
    //   t6_out0:  linear [128, 128, 32] FP32 or BF16
    //   Grid: [256, 1, 1, 1, 1], 24 cores, split_dim = 0.
    // =========================================================================
    if (mode == 4) {
        const int lim = (end[0] < 256) ? end[0] : 256;
        if (begin[0] >= lim) return;
        const int is_bf16 = flags & 1;

        const uint64 lid = as_uint64(read_lane_id_4b_b());
        const int64 l16 = (int64)(lid & 15u);
        const uint64 l8 = lid & 7u;
        const uint64 grp = (lid & 8u) << 2;
        const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
        const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
        const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
        const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);

        #pragma loop_unroll(1)
        for (int h_sub = begin[0]; h_sub < lim; ++h_sub) {
            const int h = h_sub >> 3;
            const int v_base = (h_sub & 7) << 4;

            if (is_bf16 == 0) {
                for (int kh = 0; kh < 2; ++kh) {
                    const int kg_base = kh << 4;
                    const int k_base = kh << 6;
                    for (int koff = 0; koff < 16; ++koff) {
                        pgl_t16[koff] = v_f32_ld_tnsr_b((int5){0, kg_base + koff, h_sub, 0, 0}, t1_state);
                    }
                    pgl_transpose_16x16_dg(l16, ms1, ms2, ms4, ms8);
                    for (int vo = 0; vo < 16; ++vo) {
                        v_f32_st_tnsr((int5){k_base, v_base + vo, h, 0, 0}, t6_out0, pgl_t16[vo]);
                    }
                }
            } else {
                // kh == 0
                for (int p = 0; p < 8; ++p) {
                    float128 evod = v_convert_bf16_to_f32_all_b(
                        v_bf16_ld_tnsr_b((int5){0, p, h_sub, 0, 0}, t1_state), 0, (float128){0}, 1, 0);
                    pgl_t16[2 * p]     = evod.v1;
                    pgl_t16[2 * p + 1] = evod.v2;
                }
                pgl_transpose_16x16_dg(l16, ms1, ms2, ms4, ms8);
                for (int vo = 0; vo < 16; ++vo) {
                    pgl_t16_lo[vo] = pgl_t16[vo];
                }
                // kh == 1
                for (int p = 0; p < 8; ++p) {
                    float128 evod = v_convert_bf16_to_f32_all_b(
                        v_bf16_ld_tnsr_b((int5){0, 8 + p, h_sub, 0, 0}, t1_state), 0, (float128){0}, 1, 0);
                    pgl_t16[2 * p]     = evod.v1;
                    pgl_t16[2 * p + 1] = evod.v2;
                }
                pgl_transpose_16x16_dg(l16, ms1, ms2, ms4, ms8);
                for (int vo = 0; vo < 16; ++vo) {
                    bfloat128 row_bf = v_convert_f32_to_bf16_all_b(
                        (float128){pgl_t16_lo[vo], pgl_t16[vo]}, SW_RHNE | SW_LINEAR, zbf, 1, 0);
                    v_bf16_st_tnsr((int5){0, v_base + vo, h, 0, 0}, t6_out0, row_bf);
                }
            }
        }
        return;
    }

    // =========================================================================
    // MODE 5: Pack linear [128, 128, 32] (FP32 or BF16) -> 4x16 TPC-packed GDN ssm_state!
    //   t0_in:    linear [128, 128, 32] FP32 (flags bit0==0) or BF16 (flags bit0==1)
    //   t1_state: packed slot [64, 32, 256] FP32 or [128, 16, 256] BF16
    //   Grid: [256, 1, 1, 1, 1], 24 cores, split_dim = 0.
    // =========================================================================
    if (mode == 5) {
        const int lim = (end[0] < 256) ? end[0] : 256;
        if (begin[0] >= lim) return;
        const int is_bf16 = flags & 1;

        const uint64 lid = as_uint64(read_lane_id_4b_b());
        const int64 l16 = (int64)(lid & 15u);
        const uint64 l8 = lid & 7u;
        const uint64 grp = (lid & 8u) << 2;
        const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
        const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
        const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
        const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);

        #pragma loop_unroll(1)
        for (int h_sub = begin[0]; h_sub < lim; ++h_sub) {
            const int h = h_sub >> 3;
            const int v_base = (h_sub & 7) << 4;

            for (int kh = 0; kh < 2; ++kh) {
                const int k_base = kh << 6;
                if (is_bf16 == 0) {
                    for (int vo = 0; vo < 16; ++vo) {
                        pgl_t16[vo] = v_f32_ld_tnsr_b((int5){k_base, v_base + vo, h, 0, 0}, t0_in);
                    }
                    pgl_transpose_16x16_dg(l16, ms1, ms2, ms4, ms8);
                    const int kg_base = kh << 4;
                    for (int koff = 0; koff < 16; ++koff) {
                        v_f32_st_tnsr((int5){0, kg_base + koff, h_sub, 0, 0}, t1_state, pgl_t16[koff]);
                    }
                } else {
                    for (int vo = 0; vo < 16; ++vo) {
                        pgl_t16[vo] = d_ld_bf16_linear_f32((int5){k_base, v_base + vo, h, 0, 0}, t0_in);
                    }
                    pgl_transpose_16x16_dg(l16, ms1, ms2, ms4, ms8);
                    const int p_base = kh << 3;
                    for (int p = 0; p < 8; ++p) {
                        bfloat128 pk = v_convert_f32_to_bf16_all_b(
                            (float128){pgl_t16[2 * p], pgl_t16[2 * p + 1]}, SW_RHNE, zbf, 1, 0);
                        v_bf16_st_tnsr((int5){0, p_base + p, h_sub, 0, 0}, t1_state, pk);
                    }
                }
            }
        }
        return;
    }

    // =========================================================================
    // MODE 6: Race-free conv_state tail store (for load_slot == store_slot when seq_len > 256).
    //   flags bit0 == 0: GDN (zero 0..st_base-1, copy last 3 rows -> st_base..st_base+2)
    //   flags bit0 == 1: PLE (copy last 9 rows -> 0..8)
    //   Grid: [64, 1, 1, 1, 1], 24 cores, split_dim = 0.
    // =========================================================================
    if (mode == 6) {
        const int lim = (end[0] < 64) ? end[0] : 64;
        if (begin[0] >= lim) return;
        if (store_slot < 0 || store_slot >= num_slots) return;
        const int is_ple = flags & 1;
        const int n_taps = (is_ple != 0) ? 9 : 3;
        const int st_base = (is_ple != 0) ? 0 : (st_len - 3);
        const int r0 = tok_off + seq_len - n_taps;
        #pragma loop_unroll(1)
        for (int cg = begin[0]; cg < lim; ++cg) {
            const int ch = cg << 7;
            for (int p = 0; p < st_base; ++p) {
                v_bf16_st_tnsr((int5){ch, p, store_slot, 0, 0}, t1_state, zbf);
            }
            for (int k = 0; k < n_taps; ++k) {
                bfloat128 x = v_bf16_ld_tnsr_b((int5){ch, r0 + k, 0, 0, 0}, t0_in);
                v_bf16_st_tnsr((int5){ch, st_base + k, store_slot, 0, 0}, t1_state, x);
            }
        }
        return;
    }
}
