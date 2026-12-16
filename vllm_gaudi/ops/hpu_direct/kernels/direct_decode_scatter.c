// SPDX-License-Identifier: Apache-2.0
// 24-TPC Direct Decode QSA Post-RoPE KV Scatter + Idx Q Norm+mRoPE + Idx K Slice + mRoPE CS Gather!
// Strictly single-dtype per tensor argument!
//   mode == 0: mRoPE cos_sin gather (pos_t -> cs_out_t) + vis_groups compute (lpos_t -> vis_t)
//   mode == 1: QSA Post-RoPE KV scatter + Idx Q GemmaRMSNorm+mRoPE + Idx K slice!
#include "direct_common.h"

void main(tensor pos_i32, tensor cos_sin_f32, tensor cs_out_f32,
          tensor lpos_i32, tensor vis_out_i32, tensor mrope_out_i32,
          tensor k_rope_bf16, tensor qkv_idx_bf16, tensor slot_map_i32,
          tensor idx_qn_w_bf16, tensor k_cache_bf16, tensor v_cache_bf16,
          tensor idx_q_out_bf16, tensor idx_k_out_bf16,
          int mode, int M, int max_pos, int is_mrope, int sec_h, int sec_w,
          int num_kv_slots, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int lim = (end[0] < M) ? end[0] : M;
    const bfloat128 z_bf = {0};
    const int64 lane_i = (int64)read_lane_id_4b_b();

    if (mode == 0) {
        const int64 f32_idx = lane_i & 31;
        const int lim_h = sec_h * 3;
        const int lim_w = sec_w * 3;
        const int64 q3 = (f32_idx * 171) >> 9;
        const int64 r3 = f32_idx - q3 * 3;
        const bool64 use_h = v_i32_cmp_eq_b(r3, 1, 0, (bool64){0}, 1, 0) &
                             v_i32_cmp_less_b(f32_idx, lim_h, 0, (bool64){0}, 1, 0);
        const bool64 use_w = v_i32_cmp_eq_b(r3, 2, 0, (bool64){0}, 1, 0) &
                             v_i32_cmp_less_b(f32_idx, lim_w, 0, (bool64){0}, 1, 0);

        for (int m = begin[0]; m < lim; ++m) {
            int pt = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, pos_i32));
            if (pt < 0) pt = 0;
            if (pt >= max_pos) pt = max_pos - 1;
            int ph = pt, pw = pt;
            float64 cs = v_f32_ld_tnsr_b((int5){0, pt, 0, 0, 0}, cos_sin_f32);
            if (is_mrope != 0) {
                ph = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 1, 0, 0, 0}, pos_i32));
                pw = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 2, 0, 0, 0}, pos_i32));
                if (ph < 0) ph = 0; if (ph >= max_pos) ph = max_pos - 1;
                if (pw < 0) pw = 0; if (pw >= max_pos) pw = max_pos - 1;
                if (ph != pt) {
                    float64 csh = v_f32_ld_tnsr_b((int5){0, ph, 0, 0, 0}, cos_sin_f32);
                    cs = v_f32_mov_vb(csh, 0, cs, use_h, 0);
                }
                if (pw != pt) {
                    float64 csw = v_f32_ld_tnsr_b((int5){0, pw, 0, 0, 0}, cos_sin_f32);
                    cs = v_f32_mov_vb(csw, 0, cs, use_w, 0);
                }
            }
            // Store cs128 [cos32, cos32, -sin32, +sin32] for vllm_qk_norm_rope AND mode-1 idx_q RoPE!
            float64 cos64 = v_f32_mov_dual_group_all_b(cs, 0xffffffff, 0, 1, 0, 1, D_W_ALL_DG, 0);
            float64 sin64 = v_f32_mov_dual_group_all_b(cs, 0xffffffff, 2, 3, 2, 3, D_W_ALL_DG, 0);
            bool64 is_lo32_m0 = v_i32_cmp_less_b(lane_i, 32, 0, (bool64){0}, 1, 0);
            float64 sin64_signed = v_f32_mov_vb(-sin64, 0, sin64, is_lo32_m0, 0);
            v_f32_st_tnsr((int5){0,  m, 0, 0, 0}, cs_out_f32, cos64);
            v_f32_st_tnsr((int5){64, m, 0, 0, 0}, cs_out_f32, sin64_signed);
            // Also write transposed mrope_out [3, M] (PyTorch [B, V, 3]) for vllm_qsa_compress!
            int64 mp = (int64)pt;
            mp = v_i32_mov_vb((int64)ph, 0, mp, v_i32_cmp_eq_b(lane_i, 1, 0, (bool64){0}, 1, 0), 0);
            mp = v_i32_mov_vb((int64)pw, 0, mp, v_i32_cmp_eq_b(lane_i, 2, 0, (bool64){0}, 1, 0), 0);
            v_i32_st_tnsr_partial((int5){0, m, 0, 0, 0}, mrope_out_i32, mp, 2, 0);

            int lp = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, lpos_i32)) + 1;
            int vg = (lp > 0) ? (lp >> 2) : 0;
            v_i32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, vis_out_i32, (int64)vg, 0, 0);
        }
        return;
    }

    // mode == 1: QSA Post-RoPE KV scatter + 4-Head Interleaved Idx Q GemmaRMSNorm+mRoPE + Idx K slice
    const float64 v_inv_128 = (float64)(1.0f / 128.0f);
    const float64 v_eps = (float64)eps;
    const float64 w_lo = d_ld_bf16_linear_f32((int5){0,  0, 0, 0, 0}, idx_qn_w_bf16) + (float64)1.0f;
    const float64 w_hi = d_ld_bf16_linear_f32((int5){64, 0, 0, 0, 0}, idx_qn_w_bf16) + (float64)1.0f;
    const uint64 lid = as_uint64(lane_i);
    const uint64 l8 = lid & 7u;
    const uint64 grp = (lid & 8u) << 2;
    const uchar256 ms8 = (uchar256)((l8 | (grp ^ 0x20u) | 0x80u) * 0x01010101u);
    const uchar256 ms4 = (uchar256)(((l8 ^ 4u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms2 = (uchar256)(((l8 ^ 2u) | grp | 0x80u) * 0x01010101u);
    const uchar256 ms1 = (uchar256)(((l8 ^ 1u) | grp | 0x80u) * 0x01010101u);

    #pragma loop_unroll(1)
    for (int m = begin[0]; m < lim; ++m) {
        int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, slot_map_i32));
        if (slot >= 0 && slot < num_kv_slots) {
            bfloat128 k0 = v_bf16_ld_tnsr_b((int5){0,   m, 0, 0, 0}, k_rope_bf16);
            bfloat128 k1 = v_bf16_ld_tnsr_b((int5){128, m, 0, 0, 0}, k_rope_bf16);
            bfloat128 k2 = v_bf16_ld_tnsr_b((int5){256, m, 0, 0, 0}, k_rope_bf16);
            bfloat128 k3 = v_bf16_ld_tnsr_b((int5){384, m, 0, 0, 0}, k_rope_bf16);
            bfloat128 v0 = v_bf16_ld_tnsr_b((int5){8704,       m, 0, 0, 0}, qkv_idx_bf16);
            bfloat128 v1 = v_bf16_ld_tnsr_b((int5){8704 + 128, m, 0, 0, 0}, qkv_idx_bf16);
            bfloat128 v2 = v_bf16_ld_tnsr_b((int5){8704 + 256, m, 0, 0, 0}, qkv_idx_bf16);
            bfloat128 v3 = v_bf16_ld_tnsr_b((int5){8704 + 384, m, 0, 0, 0}, qkv_idx_bf16);
            v_bf16_st_tnsr((int5){0,   slot, 0, 0, 0}, k_cache_bf16, k0);
            v_bf16_st_tnsr((int5){128, slot, 0, 0, 0}, k_cache_bf16, k1);
            v_bf16_st_tnsr((int5){256, slot, 0, 0, 0}, k_cache_bf16, k2);
            v_bf16_st_tnsr((int5){384, slot, 0, 0, 0}, k_cache_bf16, k3);
            v_bf16_st_tnsr((int5){0,   slot, 0, 0, 0}, v_cache_bf16, v0);
            v_bf16_st_tnsr((int5){128, slot, 0, 0, 0}, v_cache_bf16, v1);
            v_bf16_st_tnsr((int5){256, slot, 0, 0, 0}, v_cache_bf16, v2);
            v_bf16_st_tnsr((int5){384, slot, 0, 0, 0}, v_cache_bf16, v3);
        }
        bfloat128 ik = v_bf16_ld_tnsr_b((int5){9728, m, 0, 0, 0}, qkv_idx_bf16);
        v_bf16_st_tnsr((int5){0, m, 0, 0, 0}, idx_k_out_bf16, ik);

        // 4-head interleaved sum-of-squares + D_SUM64_X4 + D_RSQRT_FAST_X4 (eliminates 4x56=224 NOPs/token!)
        bfloat128 iq0 = v_bf16_ld_tnsr_b((int5){9216,       m, 0, 0, 0}, qkv_idx_bf16);
        bfloat128 iq1 = v_bf16_ld_tnsr_b((int5){9216 + 128, m, 0, 0, 0}, qkv_idx_bf16);
        bfloat128 iq2 = v_bf16_ld_tnsr_b((int5){9216 + 256, m, 0, 0, 0}, qkv_idx_bf16);
        bfloat128 iq3 = v_bf16_ld_tnsr_b((int5){9216 + 384, m, 0, 0, 0}, qkv_idx_bf16);
        float128 s0f = v_bf16_mac_acc32_b(iq0, iq0, (float128){0}, 0, 1, 0);
        float128 s1f = v_bf16_mac_acc32_b(iq1, iq1, (float128){0}, 0, 1, 0);
        float128 s2f = v_bf16_mac_acc32_b(iq2, iq2, (float128){0}, 0, 1, 0);
        float128 s3f = v_bf16_mac_acc32_b(iq3, iq3, (float128){0}, 0, 1, 0);
        float64 ss0 = s0f.v1 + s0f.v2, ss1 = s1f.v1 + s1f.v2;
        float64 ss2 = s2f.v1 + s2f.v2, ss3 = s3f.v1 + s3f.v2;
        D_SUM64_X4(ss0, ss1, ss2, ss3, ms8, ms4, ms2, ms1);
        ss0 = v_f32_mac_b(ss0, v_inv_128, v_eps, 0, 1, 0);
        ss1 = v_f32_mac_b(ss1, v_inv_128, v_eps, 0, 1, 0);
        ss2 = v_f32_mac_b(ss2, v_inv_128, v_eps, 0, 1, 0);
        ss3 = v_f32_mac_b(ss3, v_inv_128, v_eps, 0, 1, 0);
        float64 rs0, rs1, rs2, rs3;
        D_RSQRT_FAST_X4(ss0, ss1, ss2, ss3, rs0, rs1, rs2, rs3);

        float64 cos64 = v_f32_ld_tnsr_b((int5){0,  m, 0, 0, 0}, cs_out_f32);
        float64 sin64 = v_f32_ld_tnsr_b((int5){64, m, 0, 0, 0}, cs_out_f32);
        #define DSC_EMIT_IQ(HI_, RS_) do { \
            const int c0 = 9216 + ((HI_) << 7); \
            float64 q0 = d_ld_bf16_linear_f32((int5){c0,      m, 0, 0, 0}, qkv_idx_bf16); \
            float64 q1 = d_ld_bf16_linear_f32((int5){c0 + 64, m, 0, 0, 0}, qkv_idx_bf16); \
            float64 n0 = q0 * (RS_) * w_lo; \
            float64 n1 = q1 * (RS_) * w_hi; \
            float64 n0_swap = v_f32_mov_dual_group_all_b(n0, 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
            float64 rot0 = v_f32_mac_b(n0_swap, sin64, n0 * cos64, 0, 1, 0); \
            bfloat128 ob = v_convert_f32_to_bf16_all_b((float128){rot0, n1}, SW_RHNE | SW_LINEAR, z_bf, 1, 0); \
            v_bf16_st_tnsr((int5){0, (HI_), m, 0, 0}, idx_q_out_bf16, ob); \
        } while (0)
        DSC_EMIT_IQ(0, rs0);
        DSC_EMIT_IQ(1, rs1);
        DSC_EMIT_IQ(2, rs2);
        DSC_EMIT_IQ(3, rs3);
        #undef DSC_EMIT_IQ
    }
}
