// SPDX-License-Identifier: Apache-2.0
// 24-TPC Pure-VPU Exact Even/Odd-Native FP32 State IO for Gaudi2 GDN Prefill!
// Uses strictly uniform scalar shuffle masks (0x80..0x87, 0xA0..0xA7) for 100% bit-exactness.
//   mode == 0: zero s_f32 & s_bf
//   mode == 1: load linear FP32 state_hbm [128,128,32] -> native even/odd s_f32 + linear s_bf
//   mode == 2: store native even/odd s_f32 -> linear FP32 state_hbm [128,128,32]
//   mode == 3: load linear BF16 state_hbm [128,128,32] -> native even/odd s_f32 + linear s_bf
//   mode == 4: store native even/odd s_f32 -> linear BF16 state_hbm [128,128,32]
// Grid: [32 * 128 = 4096, 1, 1, 1, 1], 24 cores, split_dim=0.
#include "direct_common.h"

void main(tensor state_hbm, tensor s_f32, tensor s_bf, int mode) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total = 32 * 128;
    const int lim = (end[0] < total) ? end[0] : total;
    const float64 zf = (float64)0.0f;
    const bfloat128 zb = {0};

    if (mode == 0) {
        for (int idx = begin[0]; idx < lim; ++idx) {
            const int h = idx >> 7, r = idx & 127;
            v_f32_st_tnsr((int5){0, r, h, 0, 0}, s_f32, zf);
            v_f32_st_tnsr((int5){64, r, h, 0, 0}, s_f32, zf);
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, s_bf, zb);
        }
        return;
    }

    if (mode == 3) {
        for (int idx = begin[0]; idx < lim; ++idx) {
            const int h = idx >> 7, r = idx & 127;
            bfloat128 b = v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, state_hbm);
            float128 evod = v_convert_bf16_to_f32_all_b(b, 0, (float128){0}, 1, 0);
            v_f32_st_tnsr((int5){0, r, h, 0, 0}, s_f32, evod.v1);
            v_f32_st_tnsr((int5){64, r, h, 0, 0}, s_f32, evod.v2);
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, s_bf, b);
        }
        return;
    }

    if (mode == 4) {
        for (int idx = begin[0]; idx < lim; ++idx) {
            const int h = idx >> 7, r = idx & 127;
            float64 ev = v_f32_ld_tnsr_b((int5){0, r, h, 0, 0}, s_f32);
            float64 od = v_f32_ld_tnsr_b((int5){64, r, h, 0, 0}, s_f32);
            bfloat128 b = v_convert_f32_to_bf16_all_b((float128){ev, od}, SW_RHNE, zb, 1, 0);
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, state_hbm, b);
        }
        return;
    }

    const int64 v_lane = (int64)read_lane_id_4b_b();
    const int64 v_l16 = v_lane & 15;
    const int64 v_l8 = v_lane & 7;
    const int64 v_dg = v_lane >> 4;

    if (mode == 1) {
        // Linear {f0=[0..63], f1=[64..127]} -> native {ev=[0,2..126], od=[1,3..127]}
        for (int idx = begin[0]; idx < lim; ++idx) {
            const int h = idx >> 7, r = idx & 127;
            float64 f0 = v_f32_ld_tnsr_b((int5){0, r, h, 0, 0}, state_hbm);
            float64 f1 = v_f32_ld_tnsr_b((int5){64, r, h, 0, 0}, state_hbm);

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

            v_f32_st_tnsr((int5){0, r, h, 0, 0}, s_f32, ev);
            v_f32_st_tnsr((int5){64, r, h, 0, 0}, s_f32, od);
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, s_bf,
                           v_convert_f32_to_bf16_all_b((float128){ev, od}, SW_RHNE, zb, 1, 0));
        }
    } else {
        // mode == 2: Native {ev=[0,2..126], od=[1,3..127]} -> linear {f0=[0..63], f1=[64..127]}
        const int64 v_pair = v_l16 >> 1;
        const int64 v_dg_odd = v_dg & 1;
        const int64 v_lane_odd = v_lane & 1;

        for (int idx = begin[0]; idx < lim; ++idx) {
            const int h = idx >> 7, r = idx & 127;
            float64 ev = v_f32_ld_tnsr_b((int5){0, r, h, 0, 0}, s_f32);
            float64 od = v_f32_ld_tnsr_b((int5){64, r, h, 0, 0}, s_f32);

            float64 e01 = v_f32_mov_dual_group_all_b(ev, 0xffffffff, 0, 0, 1, 1, D_W_ALL_DG, 0);
            float64 o01 = v_f32_mov_dual_group_all_b(od, 0xffffffff, 0, 0, 1, 1, D_W_ALL_DG, 0);
            float64 e23 = v_f32_mov_dual_group_all_b(ev, 0xffffffff, 2, 2, 3, 3, D_W_ALL_DG, 0);
            float64 o23 = v_f32_mov_dual_group_all_b(od, 0xffffffff, 2, 2, 3, 3, D_W_ALL_DG, 0);

            float64 ef0 = zf, of0 = zf, ef1 = zf, of1 = zf;
            for (int k = 0; k < 8; ++k) {
                const uchar256 ml = (uchar256)(uint64)((0x80u + (unsigned int)k) * 0x01010101u);
                const uchar256 mh = (uchar256)(uint64)((0xA0u + (unsigned int)k) * 0x01010101u);
                float64 te0 = v_f32_sel_eq_i32_b(v_dg_odd, 0, v_f32_shuffle_b(e01, ml, 0, 0), v_f32_shuffle_b(e01, mh, 0, 0), 0, zf, 1, 0);
                float64 to0 = v_f32_sel_eq_i32_b(v_dg_odd, 0, v_f32_shuffle_b(o01, ml, 0, 0), v_f32_shuffle_b(o01, mh, 0, 0), 0, zf, 1, 0);
                float64 te1 = v_f32_sel_eq_i32_b(v_dg_odd, 0, v_f32_shuffle_b(e23, ml, 0, 0), v_f32_shuffle_b(e23, mh, 0, 0), 0, zf, 1, 0);
                float64 to1 = v_f32_sel_eq_i32_b(v_dg_odd, 0, v_f32_shuffle_b(o23, ml, 0, 0), v_f32_shuffle_b(o23, mh, 0, 0), 0, zf, 1, 0);
                ef0 = v_f32_sel_eq_i32_b(v_pair, k, te0, ef0, 0, zf, 1, 0);
                of0 = v_f32_sel_eq_i32_b(v_pair, k, to0, of0, 0, zf, 1, 0);
                ef1 = v_f32_sel_eq_i32_b(v_pair, k, te1, ef1, 0, zf, 1, 0);
                of1 = v_f32_sel_eq_i32_b(v_pair, k, to1, of1, 0, zf, 1, 0);
            }

            float64 f0 = v_f32_sel_eq_i32_b(v_lane_odd, 0, ef0, of0, 0, zf, 1, 0);
            float64 f1 = v_f32_sel_eq_i32_b(v_lane_odd, 0, ef1, of1, 0, zf, 1, 0);
            v_f32_st_tnsr((int5){0, r, h, 0, 0}, state_hbm, f0);
            v_f32_st_tnsr((int5){64, r, h, 0, 0}, state_hbm, f1);
        }
    }
}
