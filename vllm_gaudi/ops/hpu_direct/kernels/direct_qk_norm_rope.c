// SPDX-License-Identifier: Apache-2.0
// 24-TPC Strictly 0-LUT 4-Token Interleaved Qwen4 QSA Q/Gate Split + Q/K GemmaRMSNorm + Partial-RoPE64!
// Uses native v_bf16_mac_acc32_b + D_SUM64_X4 + D_RSQRT_FAST_X4 (eliminates 82.5M NOPs of reduce_nolut_add!).
// Supports q_v_stride <= 1 (legacy q_out {256, 16, M}) AND q_v_stride = V > 1 (P4'-B1 Shared-V
// q_out {256, 8*V, 2, B} directly matching batched MME [batch=2*B, 8*V, 256] with zero extra transpose!).
#include "direct_common.h"

static inline float64 qkn_swap64(float64 x) {
    return v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);
}

static inline void qkn_st_q(tensor q_out, int col, int h, int ri, int q_v_stride, bfloat128 val) {
    if (q_v_stride > 1) {
        int b, v;
        if (q_v_stride == 2) {
            b = ri >> 1;
            v = ri & 1;
        } else if (q_v_stride == 4) {
            b = ri >> 2;
            v = ri & 3;
        } else if (q_v_stride == 3) {
            b = (ri * 21846) >> 16;
            v = ri - b * 3;
        } else {
            b = ri / q_v_stride;
            v = ri - b * q_v_stride;
        }
        v_bf16_st_tnsr((int5){col, (v << 3) | (h & 7), h >> 3, b, 0}, q_out, val);
    } else {
        v_bf16_st_tnsr((int5){col, h, ri, 0, 0}, q_out, val);
    }
}

void main(tensor qkv, tensor qn_w, tensor kn_w, tensor cs,
          tensor q_out, tensor k_out, tensor gate_out,
          int num_heads, int num_kv_heads, int rows, int add_one, float eps, int q_v_stride) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_heads = num_heads + num_kv_heads;
    const int k_base_col = num_heads * 512;
    const float inv_256 = 1.0f / 256.0f;
    const float64 v_eps = (float64)eps;
    const bfloat128 zbf = {0};
    const uint64 lid = as_uint64(read_lane_id_4b_b());
    const uint64 l8 = lid & 7u;
    const uint64 grp = (lid & 8u) << 2;
    const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
    const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);

    for (int wid = begin[0]; wid < end[0] && wid < total_heads; ++wid) {
        const int is_q = (wid < num_heads);
        const int h = is_q ? wid : (wid - num_heads);
        const int src_col = is_q ? (h * 512) : (k_base_col + h * 256);

        float64 wf0 = d_ld_bf16_linear_f32((int5){0,   0, 0, 0, 0}, is_q ? qn_w : kn_w);
        float64 wf1 = d_ld_bf16_linear_f32((int5){64,  0, 0, 0, 0}, is_q ? qn_w : kn_w);
        float64 wf2 = d_ld_bf16_linear_f32((int5){128, 0, 0, 0, 0}, is_q ? qn_w : kn_w);
        float64 wf3 = d_ld_bf16_linear_f32((int5){192, 0, 0, 0, 0}, is_q ? qn_w : kn_w);
        if (add_one) {
            wf0 = wf0 + (float64)1.0f;
            wf1 = wf1 + (float64)1.0f;
            wf2 = wf2 + (float64)1.0f;
            wf3 = wf3 + (float64)1.0f;
        }
        bfloat128 wb23 = v_convert_f32_to_bf16_all_b((float128){wf2, wf3}, SW_RHNE | SW_LINEAR, zbf, 1, 0);

        for (int rb = begin[1]; rb < end[1]; ++rb) {
            const int r_start = rb * 64;
            int r_end = r_start + 64;
            if (r_end > rows) r_end = rows;
            int r = r_start;
            #pragma loop_unroll(1)
            for (; r + 3 < r_end; r += 4) {
                if (is_q) {
                    v_bf16_st_tnsr((int5){0,   h, r + 0, 0, 0}, gate_out, v_bf16_ld_tnsr_b((int5){src_col + 256, r + 0, 0, 0, 0}, qkv));
                    v_bf16_st_tnsr((int5){128, h, r + 0, 0, 0}, gate_out, v_bf16_ld_tnsr_b((int5){src_col + 384, r + 0, 0, 0, 0}, qkv));
                    v_bf16_st_tnsr((int5){0,   h, r + 1, 0, 0}, gate_out, v_bf16_ld_tnsr_b((int5){src_col + 256, r + 1, 0, 0, 0}, qkv));
                    v_bf16_st_tnsr((int5){128, h, r + 1, 0, 0}, gate_out, v_bf16_ld_tnsr_b((int5){src_col + 384, r + 1, 0, 0, 0}, qkv));
                    v_bf16_st_tnsr((int5){0,   h, r + 2, 0, 0}, gate_out, v_bf16_ld_tnsr_b((int5){src_col + 256, r + 2, 0, 0, 0}, qkv));
                    v_bf16_st_tnsr((int5){128, h, r + 2, 0, 0}, gate_out, v_bf16_ld_tnsr_b((int5){src_col + 384, r + 2, 0, 0, 0}, qkv));
                    v_bf16_st_tnsr((int5){0,   h, r + 3, 0, 0}, gate_out, v_bf16_ld_tnsr_b((int5){src_col + 256, r + 3, 0, 0, 0}, qkv));
                    v_bf16_st_tnsr((int5){128, h, r + 3, 0, 0}, gate_out, v_bf16_ld_tnsr_b((int5){src_col + 384, r + 3, 0, 0, 0}, qkv));
                }
                bfloat128 b00 = v_bf16_ld_tnsr_b((int5){src_col,       r + 0, 0, 0, 0}, qkv);
                bfloat128 b01 = v_bf16_ld_tnsr_b((int5){src_col + 128, r + 0, 0, 0, 0}, qkv);
                bfloat128 b10 = v_bf16_ld_tnsr_b((int5){src_col,       r + 1, 0, 0, 0}, qkv);
                bfloat128 b11 = v_bf16_ld_tnsr_b((int5){src_col + 128, r + 1, 0, 0, 0}, qkv);
                bfloat128 b20 = v_bf16_ld_tnsr_b((int5){src_col,       r + 2, 0, 0, 0}, qkv);
                bfloat128 b21 = v_bf16_ld_tnsr_b((int5){src_col + 128, r + 2, 0, 0, 0}, qkv);
                bfloat128 b30 = v_bf16_ld_tnsr_b((int5){src_col,       r + 3, 0, 0, 0}, qkv);
                bfloat128 b31 = v_bf16_ld_tnsr_b((int5){src_col + 128, r + 3, 0, 0, 0}, qkv);

                float128 s0f = v_bf16_mac_acc32_b(b01, b01, v_bf16_mac_acc32_b(b00, b00, (float128){0}, 0, 1, 0), 0, 1, 0);
                float128 s1f = v_bf16_mac_acc32_b(b11, b11, v_bf16_mac_acc32_b(b10, b10, (float128){0}, 0, 1, 0), 0, 1, 0);
                float128 s2f = v_bf16_mac_acc32_b(b21, b21, v_bf16_mac_acc32_b(b20, b20, (float128){0}, 0, 1, 0), 0, 1, 0);
                float128 s3f = v_bf16_mac_acc32_b(b31, b31, v_bf16_mac_acc32_b(b30, b30, (float128){0}, 0, 1, 0), 0, 1, 0);
                float64 ss0 = s0f.v1 + s0f.v2, ss1 = s1f.v1 + s1f.v2;
                float64 ss2 = s2f.v1 + s2f.v2, ss3 = s3f.v1 + s3f.v2;
                D_SUM64_X4(ss0, ss1, ss2, ss3, ms8, ms4, ms2, ms1);
                ss0 = ss0 * inv_256 + v_eps; ss1 = ss1 * inv_256 + v_eps;
                ss2 = ss2 * inv_256 + v_eps; ss3 = ss3 * inv_256 + v_eps;
                float64 rs0, rs1, rs2, rs3;
                D_RSQRT_FAST_X4(ss0, ss1, ss2, ss3, rs0, rs1, rs2, rs3);

                bfloat128 out23_0 = v_bf16_mul_b(b01, v_bf16_mul_b(wb23, v_convert_f32_to_bf16_all_b((float128){rs0, rs0}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
                bfloat128 out23_1 = v_bf16_mul_b(b11, v_bf16_mul_b(wb23, v_convert_f32_to_bf16_all_b((float128){rs1, rs1}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
                bfloat128 out23_2 = v_bf16_mul_b(b21, v_bf16_mul_b(wb23, v_convert_f32_to_bf16_all_b((float128){rs2, rs2}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
                bfloat128 out23_3 = v_bf16_mul_b(b31, v_bf16_mul_b(wb23, v_convert_f32_to_bf16_all_b((float128){rs3, rs3}, SW_RHNE, zbf, 1, 0), 0, zbf, 1, 0), 0, zbf, 1, 0);
                if (is_q) {
                    qkn_st_q(q_out, 128, h, r + 0, q_v_stride, out23_0);
                    qkn_st_q(q_out, 128, h, r + 1, q_v_stride, out23_1);
                    qkn_st_q(q_out, 128, h, r + 2, q_v_stride, out23_2);
                    qkn_st_q(q_out, 128, h, r + 3, q_v_stride, out23_3);
                } else {
                    v_bf16_st_tnsr((int5){128, h, r + 0, 0, 0}, k_out, out23_0);
                    v_bf16_st_tnsr((int5){128, h, r + 1, 0, 0}, k_out, out23_1);
                    v_bf16_st_tnsr((int5){128, h, r + 2, 0, 0}, k_out, out23_2);
                    v_bf16_st_tnsr((int5){128, h, r + 3, 0, 0}, k_out, out23_3);
                }

                #define QKN_EMIT_LO(RI_, RS_) do { \
                    float64 x0 = d_ld_bf16_linear_f32((int5){src_col,      (RI_), 0, 0, 0}, qkv); \
                    float64 x1 = d_ld_bf16_linear_f32((int5){src_col + 64, (RI_), 0, 0, 0}, qkv); \
                    float64 cos64 = v_f32_ld_tnsr_b((int5){0,  (RI_), 0, 0, 0}, cs); \
                    float64 sin64 = v_f32_ld_tnsr_b((int5){64, (RI_), 0, 0, 0}, cs); \
                    float64 n0 = x0 * (RS_) * wf0; \
                    float64 n1 = x1 * (RS_) * wf1; \
                    float64 n0_rot = v_f32_mac_b(qkn_swap64(n0), sin64, n0 * cos64, 0, 1, 0); \
                    bfloat128 out01 = v_convert_f32_to_bf16_all_b((float128){n0_rot, n1}, SW_RHNE | SW_LINEAR, zbf, 1, 0); \
                    if (is_q) qkn_st_q(q_out, 0, h, (RI_), q_v_stride, out01); \
                    else      v_bf16_st_tnsr((int5){0, h, (RI_), 0, 0}, k_out, out01); \
                } while (0)
                QKN_EMIT_LO(r + 0, rs0);
                QKN_EMIT_LO(r + 1, rs1);
                QKN_EMIT_LO(r + 2, rs2);
                QKN_EMIT_LO(r + 3, rs3);
                #undef QKN_EMIT_LO
            }
            for (; r < r_end; ++r) {
                if (is_q) {
                    bfloat128 g0 = v_bf16_ld_tnsr_b((int5){src_col + 256, r, 0, 0, 0}, qkv);
                    bfloat128 g1 = v_bf16_ld_tnsr_b((int5){src_col + 384, r, 0, 0, 0}, qkv);
                    v_bf16_st_tnsr((int5){0,   h, r, 0, 0}, gate_out, g0);
                    v_bf16_st_tnsr((int5){128, h, r, 0, 0}, gate_out, g1);
                }

                float64 x0 = d_ld_bf16_linear_f32((int5){src_col,       r, 0, 0, 0}, qkv);
                float64 x1 = d_ld_bf16_linear_f32((int5){src_col + 64,  r, 0, 0, 0}, qkv);
                float64 x2 = d_ld_bf16_linear_f32((int5){src_col + 128, r, 0, 0, 0}, qkv);
                float64 x3 = d_ld_bf16_linear_f32((int5){src_col + 192, r, 0, 0, 0}, qkv);

                float64 ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
                ss = ss + v_f32_mov_dual_group_all_b(ss, 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0);
                ss = ss + v_f32_mov_dual_group_all_b(ss, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0);
                ss = ss + v_f32_shuffle_b(ss, ms8, 0, 0);
                ss = ss + v_f32_shuffle_b(ss, ms4, 0, 0);
                ss = ss + v_f32_shuffle_b(ss, ms2, 0, 0);
                ss = ss + v_f32_shuffle_b(ss, ms1, 0, 0);
                float64 rstd = d_rsqrt_nolut(ss * inv_256 + v_eps);

                float64 cos64 = v_f32_ld_tnsr_b((int5){0,  r, 0, 0, 0}, cs);
                float64 sin64 = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, cs);
                float64 n0 = x0 * rstd * wf0;
                float64 n1 = x1 * rstd * wf1;
                float64 n2 = x2 * rstd * wf2;
                float64 n3 = x3 * rstd * wf3;
                float64 n0_rot = n0 * cos64 + qkn_swap64(n0) * sin64;

                bfloat128 out01 = v_convert_f32_to_bf16_all_b((float128){n0_rot, n1}, SW_RHNE | SW_LINEAR, zbf, 1, 0);
                bfloat128 out23 = v_convert_f32_to_bf16_all_b((float128){n2, n3},     SW_RHNE | SW_LINEAR, zbf, 1, 0);

                if (is_q) {
                    qkn_st_q(q_out, 0,   h, r, q_v_stride, out01);
                    qkn_st_q(q_out, 128, h, r, q_v_stride, out23);
                } else {
                    v_bf16_st_tnsr((int5){0,   h, r, 0, 0}, k_out, out01);
                    v_bf16_st_tnsr((int5){128, h, r, 0, 0}, k_out, out23);
                }
            }
        }
    }
}
