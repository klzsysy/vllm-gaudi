// SPDX-License-Identifier: Apache-2.0
// 24-TPC QSA Sparse FlashAttention Online Softmax + Per-Block Per-Head K/V Dequant Scaling!
//   - Pass 1 multiplies raw MME QK scores by per-token s_k_sc [1024, B_t*2] BF16 (cached in VLM per bh!).
//   - Pass 2 computes exact un-weighted softmax denominator l = sum(P), then multiplies P by normalized
//     s_v_sc / v_max (guaranteed in [0, 1] -> ZERO FP8 overflow!) before storing s_P_fp8, and records
//     v_max per bh into 256B-isolated s_v_max [64, B_t*2] (and s_v_max0 on is_first == 1) for online_acc_blk!
// Grid: [B_t * 2 * 256, 1, 1, 1, 1] (= B_t * 512 4-head groups), 24 cores, split_dim = 0.
// VLM footprint: 14 KiB <= 80 KiB, strictly 0 VPU LUTs!
#include "direct_common.h"

__local__ bfloat128 sm_bf_vlm[32];   // 8 KiB VLM: 4 heads x 8 vectors (1,024 BF16 scores each)
__local__ short128  sm_rp_vlm[8];    // 2 KiB VLM: shared 1,024 INT16 relative positions per tile
__local__ bfloat128 sm_ksc_vlm[8];   // 2 KiB VLM: 1,024 per-block K scales per (ti, hkv)
__local__ bfloat128 sm_vsc_vlm[8];   // 2 KiB VLM: 1,024 normalized V scales (v_sc / v_max in [0, 1])

#define D_REDUCE_MAX4(v0, v1, v2, v3, m1, m2, m4, m8) do { \
    float64 _t0 = v_f32_mov_dual_group_all_b((v0), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    float64 _t1 = v_f32_mov_dual_group_all_b((v1), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    float64 _t2 = v_f32_mov_dual_group_all_b((v2), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    float64 _t3 = v_f32_mov_dual_group_all_b((v3), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    (v0) = v_f32_max_b((v0), _t0, 0, (v0), 1, 0); (v1) = v_f32_max_b((v1), _t1, 0, (v1), 1, 0); \
    (v2) = v_f32_max_b((v2), _t2, 0, (v2), 1, 0); (v3) = v_f32_max_b((v3), _t3, 0, (v3), 1, 0); \
    _t0 = v_f32_mov_dual_group_all_b((v0), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    _t1 = v_f32_mov_dual_group_all_b((v1), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    _t2 = v_f32_mov_dual_group_all_b((v2), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    _t3 = v_f32_mov_dual_group_all_b((v3), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    (v0) = v_f32_max_b((v0), _t0, 0, (v0), 1, 0); (v1) = v_f32_max_b((v1), _t1, 0, (v1), 1, 0); \
    (v2) = v_f32_max_b((v2), _t2, 0, (v2), 1, 0); (v3) = v_f32_max_b((v3), _t3, 0, (v3), 1, 0); \
    _t0 = v_f32_shuffle_b((v0), (m8), 0, 0); _t1 = v_f32_shuffle_b((v1), (m8), 0, 0); \
    _t2 = v_f32_shuffle_b((v2), (m8), 0, 0); _t3 = v_f32_shuffle_b((v3), (m8), 0, 0); \
    (v0) = v_f32_max_b((v0), _t0, 0, (v0), 1, 0); (v1) = v_f32_max_b((v1), _t1, 0, (v1), 1, 0); \
    (v2) = v_f32_max_b((v2), _t2, 0, (v2), 1, 0); (v3) = v_f32_max_b((v3), _t3, 0, (v3), 1, 0); \
    _t0 = v_f32_shuffle_b((v0), (m4), 0, 0); _t1 = v_f32_shuffle_b((v1), (m4), 0, 0); \
    _t2 = v_f32_shuffle_b((v2), (m4), 0, 0); _t3 = v_f32_shuffle_b((v3), (m4), 0, 0); \
    (v0) = v_f32_max_b((v0), _t0, 0, (v0), 1, 0); (v1) = v_f32_max_b((v1), _t1, 0, (v1), 1, 0); \
    (v2) = v_f32_max_b((v2), _t2, 0, (v2), 1, 0); (v3) = v_f32_max_b((v3), _t3, 0, (v3), 1, 0); \
    _t0 = v_f32_shuffle_b((v0), (m2), 0, 0); _t1 = v_f32_shuffle_b((v1), (m2), 0, 0); \
    _t2 = v_f32_shuffle_b((v2), (m2), 0, 0); _t3 = v_f32_shuffle_b((v3), (m2), 0, 0); \
    (v0) = v_f32_max_b((v0), _t0, 0, (v0), 1, 0); (v1) = v_f32_max_b((v1), _t1, 0, (v1), 1, 0); \
    (v2) = v_f32_max_b((v2), _t2, 0, (v2), 1, 0); (v3) = v_f32_max_b((v3), _t3, 0, (v3), 1, 0); \
    _t0 = v_f32_shuffle_b((v0), (m1), 0, 0); _t1 = v_f32_shuffle_b((v1), (m1), 0, 0); \
    _t2 = v_f32_shuffle_b((v2), (m1), 0, 0); _t3 = v_f32_shuffle_b((v3), (m1), 0, 0); \
    (v0) = v_f32_max_b((v0), _t0, 0, (v0), 1, 0); (v1) = v_f32_max_b((v1), _t1, 0, (v1), 1, 0); \
    (v2) = v_f32_max_b((v2), _t2, 0, (v2), 1, 0); (v3) = v_f32_max_b((v3), _t3, 0, (v3), 1, 0); \
} while (0)

#define D_REDUCE_ADD4(v0, v1, v2, v3, m1, m2, m4, m8) do { \
    float64 _t0 = v_f32_mov_dual_group_all_b((v0), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    float64 _t1 = v_f32_mov_dual_group_all_b((v1), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    float64 _t2 = v_f32_mov_dual_group_all_b((v2), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    float64 _t3 = v_f32_mov_dual_group_all_b((v3), 0xffffffff, 1, 0, 3, 2, D_W_ALL_DG, 0); \
    (v0) = (v0) + _t0; (v1) = (v1) + _t1; (v2) = (v2) + _t2; (v3) = (v3) + _t3; \
    _t0 = v_f32_mov_dual_group_all_b((v0), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    _t1 = v_f32_mov_dual_group_all_b((v1), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    _t2 = v_f32_mov_dual_group_all_b((v2), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    _t3 = v_f32_mov_dual_group_all_b((v3), 0xffffffff, 2, 3, 0, 1, D_W_ALL_DG, 0); \
    (v0) = (v0) + _t0; (v1) = (v1) + _t1; (v2) = (v2) + _t2; (v3) = (v3) + _t3; \
    _t0 = v_f32_shuffle_b((v0), (m8), 0, 0); _t1 = v_f32_shuffle_b((v1), (m8), 0, 0); \
    _t2 = v_f32_shuffle_b((v2), (m8), 0, 0); _t3 = v_f32_shuffle_b((v3), (m8), 0, 0); \
    (v0) = (v0) + _t0; (v1) = (v1) + _t1; (v2) = (v2) + _t2; (v3) = (v3) + _t3; \
    _t0 = v_f32_shuffle_b((v0), (m4), 0, 0); _t1 = v_f32_shuffle_b((v1), (m4), 0, 0); \
    _t2 = v_f32_shuffle_b((v2), (m4), 0, 0); _t3 = v_f32_shuffle_b((v3), (m4), 0, 0); \
    (v0) = (v0) + _t0; (v1) = (v1) + _t1; (v2) = (v2) + _t2; (v3) = (v3) + _t3; \
    _t0 = v_f32_shuffle_b((v0), (m2), 0, 0); _t1 = v_f32_shuffle_b((v1), (m2), 0, 0); \
    _t2 = v_f32_shuffle_b((v2), (m2), 0, 0); _t3 = v_f32_shuffle_b((v3), (m2), 0, 0); \
    (v0) = (v0) + _t0; (v1) = (v1) + _t1; (v2) = (v2) + _t2; (v3) = (v3) + _t3; \
    _t0 = v_f32_shuffle_b((v0), (m1), 0, 0); _t1 = v_f32_shuffle_b((v1), (m1), 0, 0); \
    _t2 = v_f32_shuffle_b((v2), (m1), 0, 0); _t3 = v_f32_shuffle_b((v3), (m1), 0, 0); \
    (v0) = (v0) + _t0; (v1) = (v1) + _t1; (v2) = (v2) + _t2; (v3) = (v3) + _t3; \
} while (0)

#define D_EXP2_S128_BF128_X4(t0, t1, t2, t3, o0, o1, o2, o3) do { \
    const bfloat _neg15360 = (bfloat)(-15360.0f); \
    const short _bias = (short)16252; \
    const short128 _zs = {0}; \
    bfloat128 _x0 = v_bf16_max_b((t0), _neg15360, 0, (t0), 1, 0); \
    bfloat128 _x1 = v_bf16_max_b((t1), _neg15360, 0, (t1), 1, 0); \
    bfloat128 _x2 = v_bf16_max_b((t2), _neg15360, 0, (t2), 1, 0); \
    bfloat128 _x3 = v_bf16_max_b((t3), _neg15360, 0, (t3), 1, 0); \
    short128 _i0 = v_convert_bf16_to_i16_b(_x0, SW_RHNE, _zs, 1, 0); \
    short128 _i1 = v_convert_bf16_to_i16_b(_x1, SW_RHNE, _zs, 1, 0); \
    short128 _i2 = v_convert_bf16_to_i16_b(_x2, SW_RHNE, _zs, 1, 0); \
    short128 _i3 = v_convert_bf16_to_i16_b(_x3, SW_RHNE, _zs, 1, 0); \
    (o0) = (bfloat128)(_i0 + _bias); \
    (o1) = (bfloat128)(_i1 + _bias); \
    (o2) = (bfloat128)(_i2 + _bias); \
    (o3) = (bfloat128)(_i3 + _bias); \
} while (0)

void main(tensor s_S_bf16, tensor s_Q_scale,
          tensor s_k_sc, tensor s_v_sc, tensor s_v_max, tensor s_v_max0,
          tensor q_pos_hbm, tensor s_rel_pos,
          tensor s_m_run, tensor s_l_run, tensor s_alpha, tensor s_P_fp8,
          int tile_base, int B_t, float attn_scale, int is_first) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = B_t << 9;
    const int lim = (end[0] < total) ? end[0] : total;

    const bfloat128 v_neg_inf_bf = (bfloat128)(bfloat)(-1e9f);
    const float64 v_neg_inf = (float64)(-1e9f);
    const float64 v_zero = (float64)0.0f;
    const bfloat128 z_bf = {0};
    const minifloat256 z_f8 = {0};

    const uint64 lane_u = read_lane_id_4b_b();
    const int64 lane_i = (int64)lane_u;
    const uint64 l8 = lane_u & 7u;
    const uint64 grp = (lane_u & 8u) << 2;
    const uchar256 m1 = (uchar256)((((l8 ^ 1u) | grp | 0x80u)) * 0x01010101u);
    const uchar256 m2 = (uchar256)((((l8 ^ 2u) | grp | 0x80u)) * 0x01010101u);
    const uchar256 m4 = (uchar256)((((l8 ^ 4u) | grp | 0x80u)) * 0x01010101u);
    const uchar256 m8 = (uchar256)(((l8 | (grp ^ 0x20u) | 0x80u)) * 0x01010101u);

    const float64 v_s128 = (float64)(attn_scale * 128.0f * 1.4426950408889634f);

    int cached_ti = -1;
    int cached_bh = -1;
    int cached_base_qp = 0;

    for (int gidx = begin[0]; gidx < lim; ++gidx) {
        const int bh = gidx >> 8;
        const int row0 = (gidx & 255) << 2;
        const int ti = bh >> 1;
        const int tok = row0 >> 3;
        const int t_glob = tile_base + ti;

        if (ti != cached_ti) {
            cached_ti = ti;
            cached_base_qp = s_i32_ld_g((__global__ int*)gen_addr((int5){0, t_glob, 0, 0, 0}, q_pos_hbm));
            for (int b = 0; b < 8; ++b) {
                sm_rp_vlm[b] = v_i16_ld_tnsr_b((int5){b << 7, ti, 0, 0, 0}, s_rel_pos);
            }
        }
        if (bh != cached_bh) {
            cached_bh = bh;
            bfloat128 vmax_bf = z_bf;
            for (int b = 0; b < 8; ++b) {
                sm_ksc_vlm[b] = v_bf16_ld_tnsr_b((int5){b << 7, bh, 0, 0, 0}, s_k_sc);
                bfloat128 vs = v_bf16_ld_tnsr_b((int5){b << 7, bh, 0, 0, 0}, s_v_sc);
                sm_vsc_vlm[b] = vs;
                vmax_bf = v_bf16_max_b(vmax_bf, vs, 0, z_bf, 1, 0);
            }
            float128 vmf = v_convert_bf16_to_f32_all_b(vmax_bf, 0, (float128){0}, 1, 0);
            float64 vm64 = v_f32_max_b(v_f32_reduce_nolut_max(v_f32_max_b(vmf.v1, vmf.v2, 0, vmf.v1, 1, 0)),
                                       (float64)1e-6f, 0, (float64)1e-6f, 1, 0);
            float64 inv_vm = d_recip_nolut(vm64);
            bfloat128 inv_vm_b = v_convert_f32_to_bf16_all_b((float128){inv_vm, inv_vm}, SW_RHNE, z_bf, 1, 0);
            for (int b = 0; b < 8; ++b) {
                sm_vsc_vlm[b] = v_bf16_mul_b(sm_vsc_vlm[b], inv_vm_b, 0, z_bf, 1, 0);
            }
            if ((gidx & 255) == 0) {
                v_f32_st_tnsr_partial((int5){0, bh, 0, 0, 0}, s_v_max, vm64, 0, 0);
                if (is_first != 0) {
                    v_f32_st_tnsr_partial((int5){0, bh, 0, 0, 0}, s_v_max0, vm64, 0, 0);
                }
            }
        }
        const int cur_qp = s_i32_ld_g((__global__ int*)gen_addr((int5){tok, t_glob, 0, 0, 0}, q_pos_hbm));
        const short128 v_qrel = (short128)(short)(cur_qp - cached_base_qp);

        float64 qsc_4 = v_f32_ld_tnsr_b((int5){row0, bh, 0, 0, 0}, s_Q_scale) * v_s128;
        float64 sc0_f = d_bcast_dg(d_bcast_in_dg16(qsc_4, 0), 0);
        float64 sc1_f = d_bcast_dg(d_bcast_in_dg16(qsc_4, 1), 0);
        float64 sc2_f = d_bcast_dg(d_bcast_in_dg16(qsc_4, 2), 0);
        float64 sc3_f = d_bcast_dg(d_bcast_in_dg16(qsc_4, 3), 0);
        bfloat128 sc0 = v_convert_f32_to_bf16_all_b((float128){sc0_f, sc0_f}, SW_RHNE, z_bf, 1, 0);
        bfloat128 sc1 = v_convert_f32_to_bf16_all_b((float128){sc1_f, sc1_f}, SW_RHNE, z_bf, 1, 0);
        bfloat128 sc2 = v_convert_f32_to_bf16_all_b((float128){sc2_f, sc2_f}, SW_RHNE, z_bf, 1, 0);
        bfloat128 sc3 = v_convert_f32_to_bf16_all_b((float128){sc3_f, sc3_f}, SW_RHNE, z_bf, 1, 0);

        // Pass 1: multiply raw MME scores by per-block k_sc * q_sc * attn_scale * 128*log2(e)
        bfloat128 rm0 = v_neg_inf_bf, rm1 = v_neg_inf_bf, rm2 = v_neg_inf_bf, rm3 = v_neg_inf_bf;
        for (int b = 0; b < 8; ++b) {
            const int col = b << 7;
            short128 rp = sm_rp_vlm[b];
            bfloat128 ks = sm_ksc_vlm[b];
            bfloat128 s0 = v_bf16_mul_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, row0 + 0, bh, 0, 0}, s_S_bf16), ks, 0, z_bf, 1, 0), sc0, 0, z_bf, 1, 0);
            bfloat128 s1 = v_bf16_mul_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, row0 + 1, bh, 0, 0}, s_S_bf16), ks, 0, z_bf, 1, 0), sc1, 0, z_bf, 1, 0);
            bfloat128 s2 = v_bf16_mul_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, row0 + 2, bh, 0, 0}, s_S_bf16), ks, 0, z_bf, 1, 0), sc2, 0, z_bf, 1, 0);
            bfloat128 s3 = v_bf16_mul_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, row0 + 3, bh, 0, 0}, s_S_bf16), ks, 0, z_bf, 1, 0), sc3, 0, z_bf, 1, 0);
            s0 = v_bf16_sel_grt_i16_b(rp, v_qrel, v_neg_inf_bf, s0, 0, v_neg_inf_bf, 1, 0);
            s1 = v_bf16_sel_grt_i16_b(rp, v_qrel, v_neg_inf_bf, s1, 0, v_neg_inf_bf, 1, 0);
            s2 = v_bf16_sel_grt_i16_b(rp, v_qrel, v_neg_inf_bf, s2, 0, v_neg_inf_bf, 1, 0);
            s3 = v_bf16_sel_grt_i16_b(rp, v_qrel, v_neg_inf_bf, s3, 0, v_neg_inf_bf, 1, 0);
            sm_bf_vlm[b]      = s0;
            sm_bf_vlm[8 + b]  = s1;
            sm_bf_vlm[16 + b] = s2;
            sm_bf_vlm[24 + b] = s3;
            rm0 = v_bf16_max_b(rm0, s0, 0, rm0, 1, 0);
            rm1 = v_bf16_max_b(rm1, s1, 0, rm1, 1, 0);
            rm2 = v_bf16_max_b(rm2, s2, 0, rm2, 1, 0);
            rm3 = v_bf16_max_b(rm3, s3, 0, rm3, 1, 0);
        }

        float128 f0 = v_convert_bf16_to_f32_all_b(rm0, 0, (float128){0}, 1, 0);
        float128 f1 = v_convert_bf16_to_f32_all_b(rm1, 0, (float128){0}, 1, 0);
        float128 f2 = v_convert_bf16_to_f32_all_b(rm2, 0, (float128){0}, 1, 0);
        float128 f3 = v_convert_bf16_to_f32_all_b(rm3, 0, (float128){0}, 1, 0);
        float64 r0 = v_f32_max_b(f0.v1, f0.v2, 0, f0.v1, 1, 0);
        float64 r1 = v_f32_max_b(f1.v1, f1.v2, 0, f1.v1, 1, 0);
        float64 r2 = v_f32_max_b(f2.v1, f2.v2, 0, f2.v1, 1, 0);
        float64 r3 = v_f32_max_b(f3.v1, f3.v2, 0, f3.v1, 1, 0);
        D_REDUCE_MAX4(r0, r1, r2, r3, m1, m2, m4, m8);

        float64 r_4 = r0;
        r_4 = v_f32_sel_eq_i32_b(lane_i, 1, r1, r_4, 0, r_4, 1, 0);
        r_4 = v_f32_sel_eq_i32_b(lane_i, 2, r2, r_4, 0, r_4, 1, 0);
        r_4 = v_f32_sel_eq_i32_b(lane_i, 3, r3, r_4, 0, r_4, 1, 0);

        float64 m_old_4 = v_neg_inf;
        float64 l_old_4 = v_zero;
        if (is_first == 0) {
            m_old_4 = v_f32_ld_tnsr_b((int5){row0, bh, 0, 0, 0}, s_m_run);
            l_old_4 = v_f32_ld_tnsr_b((int5){row0, bh, 0, 0, 0}, s_l_run);
        }
        float64 m_new_4 = (is_first != 0) ? r_4 : v_f32_max_b(m_old_4, r_4, 0, m_old_4, 1, 0);
        float64 alpha_4 = v_zero;
        if (is_first == 0) {
            alpha_4 = v_f32_sel_leq_f32_b(m_old_4, (float64)(-1e8f), v_zero,
                                          d_exp2_le8_fast((m_old_4 - m_new_4) * (float64)(1.0f / 128.0f)), 0, v_zero, 1, 0);
        }
        v_f32_st_tnsr_partial((int5){row0, bh, 0, 0, 0}, s_m_run, m_new_4, 3, 0);
        v_f32_st_tnsr_partial((int5){row0, bh, 0, 0, 0}, s_alpha, alpha_4, 3, 0);
        float64 m_sub_4 = v_f32_sel_leq_f32_b(r_4, (float64)(-1e8f), v_zero, m_new_4 - (float64)976.0f, 0, v_zero, 1, 0);

        float64 ms0_f = d_bcast_dg(d_bcast_in_dg16(m_sub_4, 0), 0);
        float64 ms1_f = d_bcast_dg(d_bcast_in_dg16(m_sub_4, 1), 0);
        float64 ms2_f = d_bcast_dg(d_bcast_in_dg16(m_sub_4, 2), 0);
        float64 ms3_f = d_bcast_dg(d_bcast_in_dg16(m_sub_4, 3), 0);
        bfloat128 ms0 = v_convert_f32_to_bf16_all_b((float128){ms0_f, ms0_f}, SW_RHNE, z_bf, 1, 0);
        bfloat128 ms1 = v_convert_f32_to_bf16_all_b((float128){ms1_f, ms1_f}, SW_RHNE, z_bf, 1, 0);
        bfloat128 ms2 = v_convert_f32_to_bf16_all_b((float128){ms2_f, ms2_f}, SW_RHNE, z_bf, 1, 0);
        bfloat128 ms3 = v_convert_f32_to_bf16_all_b((float128){ms3_f, ms3_f}, SW_RHNE, z_bf, 1, 0);

        // Pass 2: accumulate exact l = sum(P), then scale P by normalized (v_sc / v_max) before FP8 store!
        bfloat128 sbf0 = z_bf, sbf1 = z_bf, sbf2 = z_bf, sbf3 = z_bf;
        #pragma loop_unroll(1)
        for (int b = 0; b < 8; b += 2) {
            const int col = b << 7;
            bfloat128 vsa = sm_vsc_vlm[b];
            bfloat128 vsb = sm_vsc_vlm[b + 1];

            bfloat128 ta0 = v_bf16_sub_b(sm_bf_vlm[b],      ms0, 0, z_bf, 1, 0);
            bfloat128 tb0 = v_bf16_sub_b(sm_bf_vlm[b + 1],  ms0, 0, z_bf, 1, 0);
            bfloat128 ta1 = v_bf16_sub_b(sm_bf_vlm[8 + b],  ms1, 0, z_bf, 1, 0);
            bfloat128 tb1 = v_bf16_sub_b(sm_bf_vlm[9 + b],  ms1, 0, z_bf, 1, 0);
            bfloat128 pa0, pb0, pa1, pb1;
            D_EXP2_S128_BF128_X4(ta0, tb0, ta1, tb1, pa0, pb0, pa1, pb1);
            sbf0 = v_bf16_add_b(sbf0, v_bf16_add_b(pa0, pb0, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
            sbf1 = v_bf16_add_b(sbf1, v_bf16_add_b(pa1, pb1, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
            v_f8_st_tnsr((int5){col, row0 + 0, bh, 0, 0}, s_P_fp8,
                         v_convert_bf16_to_f8_all_b((bfloat256){v_bf16_mul_b(pa0, vsa, 0, z_bf, 1, 0),
                                                                v_bf16_mul_b(pb0, vsb, 0, z_bf, 1, 0)}, SW_RHNE, z_f8, 1, 0));
            v_f8_st_tnsr((int5){col, row0 + 1, bh, 0, 0}, s_P_fp8,
                         v_convert_bf16_to_f8_all_b((bfloat256){v_bf16_mul_b(pa1, vsa, 0, z_bf, 1, 0),
                                                                v_bf16_mul_b(pb1, vsb, 0, z_bf, 1, 0)}, SW_RHNE, z_f8, 1, 0));

            bfloat128 ta2 = v_bf16_sub_b(sm_bf_vlm[16 + b], ms2, 0, z_bf, 1, 0);
            bfloat128 tb2 = v_bf16_sub_b(sm_bf_vlm[17 + b], ms2, 0, z_bf, 1, 0);
            bfloat128 ta3 = v_bf16_sub_b(sm_bf_vlm[24 + b], ms3, 0, z_bf, 1, 0);
            bfloat128 tb3 = v_bf16_sub_b(sm_bf_vlm[25 + b], ms3, 0, z_bf, 1, 0);
            bfloat128 pa2, pb2, pa3, pb3;
            D_EXP2_S128_BF128_X4(ta2, tb2, ta3, tb3, pa2, pb2, pa3, pb3);
            sbf2 = v_bf16_add_b(sbf2, v_bf16_add_b(pa2, pb2, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
            sbf3 = v_bf16_add_b(sbf3, v_bf16_add_b(pa3, pb3, 0, z_bf, 1, 0), 0, z_bf, 1, 0);
            v_f8_st_tnsr((int5){col, row0 + 2, bh, 0, 0}, s_P_fp8,
                         v_convert_bf16_to_f8_all_b((bfloat256){v_bf16_mul_b(pa2, vsa, 0, z_bf, 1, 0),
                                                                v_bf16_mul_b(pb2, vsb, 0, z_bf, 1, 0)}, SW_RHNE, z_f8, 1, 0));
            v_f8_st_tnsr((int5){col, row0 + 3, bh, 0, 0}, s_P_fp8,
                         v_convert_bf16_to_f8_all_b((bfloat256){v_bf16_mul_b(pa3, vsa, 0, z_bf, 1, 0),
                                                                v_bf16_mul_b(pb3, vsb, 0, z_bf, 1, 0)}, SW_RHNE, z_f8, 1, 0));
        }

        float128 fa0 = v_convert_bf16_to_f32_all_b(sbf0, 0, (float128){0}, 1, 0);
        float128 fa1 = v_convert_bf16_to_f32_all_b(sbf1, 0, (float128){0}, 1, 0);
        float128 fa2 = v_convert_bf16_to_f32_all_b(sbf2, 0, (float128){0}, 1, 0);
        float128 fa3 = v_convert_bf16_to_f32_all_b(sbf3, 0, (float128){0}, 1, 0);
        float64 sum0 = fa0.v1 + fa0.v2;
        float64 sum1 = fa1.v1 + fa1.v2;
        float64 sum2 = fa2.v1 + fa2.v2;
        float64 sum3 = fa3.v1 + fa3.v2;
        D_REDUCE_ADD4(sum0, sum1, sum2, sum3, m1, m2, m4, m8);

        float64 sp_4 = sum0;
        sp_4 = v_f32_sel_eq_i32_b(lane_i, 1, sum1, sp_4, 0, sp_4, 1, 0);
        sp_4 = v_f32_sel_eq_i32_b(lane_i, 2, sum2, sp_4, 0, sp_4, 1, 0);
        sp_4 = v_f32_sel_eq_i32_b(lane_i, 3, sum3, sp_4, 0, sp_4, 1, 0);
        float64 l_new_4 = (is_first != 0) ? sp_4 : v_f32_mac_b(alpha_4, l_old_4, sp_4, 0, 1, 0);

        v_f32_st_tnsr_partial((int5){row0, bh, 0, 0, 0}, s_l_run, l_new_4, 3, 0);
    }
}
