// Single-wave fused Qwen4 QSA decode 4-token raw-key ring update + mean + GemmaRMSNorm +
// NeoX RoPE64 (1D text or interleaved 3D MRoPE) + direct packed Layout-B block patch.
// Replaces HpuQSAIndexer.prepare_compression_writes on decode (210 us/L -> <5 us/L!).
//
// Inputs (TPC dim order = reversed PyTorch dim order; 10 inputs + 4 outputs = 14 <= 16):
//   raw_k:         [128, S, B] BF16             (PyTorch [B, S, 128], S <= 4)
//   logical_pos:   [S, B] INT32                 (PyTorch [B, S], -1 = pad)
//   mrope_pos:     [3, S, B] INT32              (PyTorch [B, S, 3])
//   qsa_bt:        [max_blks, B] INT32          (PyTorch [B, max_blks])
//   load_slots:    [B] INT32                    (PyTorch [B])
//   raw_ring:      [128, 4, num_slots] BF16     (PyTorch [num_slots, 4, 128])
//   pos_ring:      [3, 4, num_slots] INT32      (PyTorch [num_slots, 4, 3])
//   k_norm_w:      [128] BF16                   (PyTorch [128])
//   cos_sin_cache: [64, max_pos] FP32           (PyTorch [max_pos, 64], [cos0..31, sin0..31])
//   comp_cache:    [128, 32, num_blks_p1] BF16  (PyTorch [num_blocks+1, 32, 128], packed Layout B)
//
// Outputs:
//   out_comp_blk:  [128, 32, B] BF16            (PyTorch [B, 32, 128], patched Layout B block)
//   out_phys_blk:  [B] INT32                    (PyTorch [B], target phys block or dead_blk)
//   new_ring_k:    [128, 4, S, B] BF16          (PyTorch [B, S, 4, 128])
//   new_ring_p:    [3, 4, S, B] INT32           (PyTorch [B, S, 4, 3])
static inline float64 ld_bf16_linear_f32(int5 pos, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(pos, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, 0, 1, 0);
}

static inline float64 swap_halves_64(float64 x) {
    const int writes = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    return v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, writes, 0);
}

static inline void store_pos3(int5 pos, tensor dst, int p0, int p1, int p2, int64 lane_i) {
    int64 pv = (int64)p0;
    pv = v_i32_mov_vb(p1, 0, pv, v_i32_cmp_eq_b(lane_i, 1, 0, (bool64){0}, 1, 0), 0);
    pv = v_i32_mov_vb(p2, 0, pv, v_i32_cmp_eq_b(lane_i, 2, 0, (bool64){0}, 1, 0), 0);
    v_i32_st_tnsr_partial(pos, dst, pv, 2, 0);
}

static inline void patch_dg8(
    uint64 dg_vec, int c_base, int target_phys, int b,
    bool64 m_lo, bool64 m_hi, tensor comp_cache, tensor out_comp_blk) {
    for (int j = 0; j < 8; ++j) {
        const int c = c_base + j;
        const int i0 = 2 * j;
        const int i1 = 2 * j + 1;
        unsigned int b0 = (unsigned int)((i0 & 7) | ((i0 & 8) << 2) | 0x80);
        unsigned int b1 = (unsigned int)((i1 & 7) | ((i1 & 8) << 2) | 0x80);
        uint64 p01 = (uint64)v_f32_shuffle_b((float64)dg_vec, (uchar256)(uint64)(b0 * 0x01010101u), 0, 0);
        uint64 p23 = (uint64)v_f32_shuffle_b((float64)dg_vec, (uchar256)(uint64)(b1 * 0x01010101u), 0, 0);
        uint64 blk_u = (uint64)v_bf16_ld_tnsr_b((int5){0, c, target_phys, 0, 0}, comp_cache);
        blk_u = v_u32_mov_vb(p01, 0, blk_u, m_lo, 0);
        blk_u = v_u32_mov_vb(p23, 0, blk_u, m_hi, 0);
        v_bf16_st_tnsr((int5){0, c, b, 0, 0}, out_comp_blk, (bfloat128)blk_u);
    }
}

void main(tensor raw_k, tensor logical_pos, tensor mrope_pos, tensor qsa_bt, tensor load_slots,
          tensor raw_ring, tensor pos_ring, tensor k_norm_w, tensor cos_sin_cache, tensor comp_cache,
          tensor out_comp_blk, tensor out_phys_blk, tensor new_ring_k, tensor new_ring_p,
          int bsz, int seq_len, int max_blks, int num_slots, int num_blks_p1, int max_pos,
          int mrope_sec_h, int mrope_sec_w, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int dead_blk = num_blks_p1 - 1;
    const float inv_128 = 1.0f / 128.0f;
    const int64 lane_i = (int64)read_lane_id_4b_b();
    const int W_ALL = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;

    float64 nw0 = ld_bf16_linear_f32((int5){0,  0, 0, 0, 0}, k_norm_w) + 1.0f;
    float64 nw1 = ld_bf16_linear_f32((int5){64, 0, 0, 0, 0}, k_norm_w) + 1.0f;

    for (int b = begin[0]; b < end[0] && b < bsz; ++b) {
        const int load_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, load_slots));
        const int keep = (load_raw > 0) && (load_raw < num_slots);

        bfloat128 rk0 = (bfloat128){0}, rk1 = (bfloat128){0}, rk2 = (bfloat128){0}, rk3 = (bfloat128){0};
        float64 f00 = 0.0f, f01 = 0.0f, f10 = 0.0f, f11 = 0.0f;
        float64 f20 = 0.0f, f21 = 0.0f, f30 = 0.0f, f31 = 0.0f;
        int rp00 = 0, rp01 = 0, rp02 = 0;
        int rp10 = 0, rp11 = 0, rp12 = 0;
        int rp20 = 0, rp21 = 0, rp22 = 0;
        int rp30 = 0, rp31 = 0, rp32 = 0;

        if (keep) {
            rk0 = v_bf16_ld_tnsr_b((int5){0, 0, load_raw, 0, 0}, raw_ring);
            rk1 = v_bf16_ld_tnsr_b((int5){0, 1, load_raw, 0, 0}, raw_ring);
            rk2 = v_bf16_ld_tnsr_b((int5){0, 2, load_raw, 0, 0}, raw_ring);
            rk3 = v_bf16_ld_tnsr_b((int5){0, 3, load_raw, 0, 0}, raw_ring);
            f00 = ld_bf16_linear_f32((int5){0,  0, load_raw, 0, 0}, raw_ring);
            f01 = ld_bf16_linear_f32((int5){64, 0, load_raw, 0, 0}, raw_ring);
            f10 = ld_bf16_linear_f32((int5){0,  1, load_raw, 0, 0}, raw_ring);
            f11 = ld_bf16_linear_f32((int5){64, 1, load_raw, 0, 0}, raw_ring);
            f20 = ld_bf16_linear_f32((int5){0,  2, load_raw, 0, 0}, raw_ring);
            f21 = ld_bf16_linear_f32((int5){64, 2, load_raw, 0, 0}, raw_ring);
            f30 = ld_bf16_linear_f32((int5){0,  3, load_raw, 0, 0}, raw_ring);
            f31 = ld_bf16_linear_f32((int5){64, 3, load_raw, 0, 0}, raw_ring);
            rp00 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, load_raw, 0, 0}, pos_ring));
            rp01 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 0, load_raw, 0, 0}, pos_ring));
            rp02 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, 0, load_raw, 0, 0}, pos_ring));
            rp10 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 1, load_raw, 0, 0}, pos_ring));
            rp11 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 1, load_raw, 0, 0}, pos_ring));
            rp12 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, 1, load_raw, 0, 0}, pos_ring));
            rp20 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 2, load_raw, 0, 0}, pos_ring));
            rp21 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 2, load_raw, 0, 0}, pos_ring));
            rp22 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, 2, load_raw, 0, 0}, pos_ring));
            rp30 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 3, load_raw, 0, 0}, pos_ring));
            rp31 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 3, load_raw, 0, 0}, pos_ring));
            rp32 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, 3, load_raw, 0, 0}, pos_ring));
        }

        int wrote_blk = 0;
        int target_phys = dead_blk;
        int target_g = 0;
        bfloat128 comp_k_bf = (bfloat128){0};

        for (int t = 0; t < seq_len; ++t) {
            const int p = s_i32_ld_g((__global__ int*)gen_addr((int5){t, b, 0, 0, 0}, logical_pos));
            if (p >= 0) {
                const int s_in = p & 3;
                bfloat128 rk_t = v_bf16_ld_tnsr_b((int5){0, t, b, 0, 0}, raw_k);
                float64 ft0 = ld_bf16_linear_f32((int5){0,  t, b, 0, 0}, raw_k);
                float64 ft1 = ld_bf16_linear_f32((int5){64, t, b, 0, 0}, raw_k);
                int mp0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, t, b, 0, 0}, mrope_pos));
                int mp1 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, t, b, 0, 0}, mrope_pos));
                int mp2 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, t, b, 0, 0}, mrope_pos));
                if (s_in == 0) {
                    rk0 = rk_t; f00 = ft0; f01 = ft1; rp00 = mp0; rp01 = mp1; rp02 = mp2;
                } else if (s_in == 1) {
                    rk1 = rk_t; f10 = ft0; f11 = ft1; rp10 = mp0; rp11 = mp1; rp12 = mp2;
                } else if (s_in == 2) {
                    rk2 = rk_t; f20 = ft0; f21 = ft1; rp20 = mp0; rp21 = mp1; rp22 = mp2;
                } else {
                    rk3 = rk_t; f30 = ft0; f31 = ft1; rp30 = mp0; rp31 = mp1; rp32 = mp2;
                    const int grp_idx = p >> 2;
                    int blk_col = grp_idx >> 5;
                    if (blk_col >= max_blks) blk_col = max_blks - 1;
                    const int g_in_blk = grp_idx & 31;
                    const int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_col, b, 0, 0, 0}, qsa_bt));

                    if (phys > 0 && phys < dead_blk) {
                        float64 pf0 = ((f00 + f10) + (f20 + f30)) * 0.25f;
                        float64 pf1 = ((f01 + f11) + (f21 + f31)) * 0.25f;
                        float64 ss = v_f32_reduce_nolut_add(pf0 * pf0 + pf1 * pf1);
                        float64 rstd = rsqrt_f32(ss * inv_128 + eps);
                        float64 n0 = pf0 * rstd * nw0;
                        float64 n1 = pf1 * rstd * nw1;

                        int p0 = rp00; if (p0 < 0) p0 = 0; if (p0 >= max_pos) p0 = max_pos - 1;
                        int p1 = rp01; if (p1 < 0) p1 = 0; if (p1 >= max_pos) p1 = max_pos - 1;
                        int p2 = rp02; if (p2 < 0) p2 = 0; if (p2 >= max_pos) p2 = max_pos - 1;

                        float64 cs = v_f32_ld_tnsr_b((int5){0, p0, 0, 0, 0}, cos_sin_cache);
                        if (p1 != p0 || p2 != p0) {
                            float64 cs1 = v_f32_ld_tnsr_b((int5){0, p1, 0, 0, 0}, cos_sin_cache);
                            float64 cs2 = v_f32_ld_tnsr_b((int5){0, p2, 0, 0, 0}, cos_sin_cache);
                            const int64 ch = lane_i & 31;
                            int64 q3 = (ch * 11) >> 5;
                            int64 r3 = ch - (q3 + q3 + q3);
                            bool64 is_h = v_i32_cmp_less_vb(ch, mrope_sec_h * 3, 0, (bool64){0},
                                                            v_i32_cmp_eq_b(r3, 1, 0, (bool64){0}, 1, 0), 0);
                            bool64 is_w = v_i32_cmp_less_vb(ch, mrope_sec_w * 3, 0, (bool64){0},
                                                            v_i32_cmp_eq_b(r3, 2, 0, (bool64){0}, 1, 0), 0);
                            cs = v_f32_mov_vb(cs1, 0, cs, is_h, 0);
                            cs = v_f32_mov_vb(cs2, 0, cs, is_w, 0);
                        }
                        float64 cos64 = v_f32_mov_dual_group_all_b(cs, 0xffffffff, 0, 1, 0, 1, W_ALL, 0);
                        float64 sin_dup = v_f32_mov_dual_group_all_b(cs, 0xffffffff, 2, 3, 2, 3, W_ALL, 0);
                        bool64 lo32 = v_i32_cmp_less_b(lane_i, 32, 0, (bool64){0}, 1, 0);
                        float64 sin64 = v_f32_mov_vb(-sin_dup, 0, sin_dup, lo32, 0);

                        float64 n0_rot = n0 * cos64 + swap_halves_64(n0) * sin64;
                        comp_k_bf = v_convert_f32_to_bf16_all_b(
                            (float128){n0_rot, n1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
                        wrote_blk = 1;
                        target_phys = phys;
                        target_g = g_in_blk;
                    }
                }
            }

            v_bf16_st_tnsr((int5){0, 0, t, b, 0}, new_ring_k, rk0);
            v_bf16_st_tnsr((int5){0, 1, t, b, 0}, new_ring_k, rk1);
            v_bf16_st_tnsr((int5){0, 2, t, b, 0}, new_ring_k, rk2);
            v_bf16_st_tnsr((int5){0, 3, t, b, 0}, new_ring_k, rk3);
            store_pos3((int5){0, 0, t, b, 0}, new_ring_p, rp00, rp01, rp02, lane_i);
            store_pos3((int5){0, 1, t, b, 0}, new_ring_p, rp10, rp11, rp12, lane_i);
            store_pos3((int5){0, 2, t, b, 0}, new_ring_p, rp20, rp21, rp22, lane_i);
            store_pos3((int5){0, 3, t, b, 0}, new_ring_p, rp30, rp31, rp32, lane_i);
        }

        v_i32_st_tnsr_partial((int5){b, 0, 0, 0, 0}, out_phys_blk, (int64)target_phys, 0, 0);

        if (wrote_blk) {
            uint64 comp_u = (uint64)comp_k_bf;
            bool64 m_lo = v_i32_cmp_eq_b(lane_i, target_g,      0, (bool64){0}, 1, 0);
            bool64 m_hi = v_i32_cmp_eq_b(lane_i, target_g + 32, 0, (bool64){0}, 1, 0);
            uint64 dg0 = v_u32_mov_dual_group_all_b(comp_u, 0xffffffff, 0, 0, 0, 0, W_ALL, 0);
            uint64 dg1 = v_u32_mov_dual_group_all_b(comp_u, 0xffffffff, 1, 1, 1, 1, W_ALL, 0);
            uint64 dg2 = v_u32_mov_dual_group_all_b(comp_u, 0xffffffff, 2, 2, 2, 2, W_ALL, 0);
            uint64 dg3 = v_u32_mov_dual_group_all_b(comp_u, 0xffffffff, 3, 3, 3, 3, W_ALL, 0);
            patch_dg8(dg0,  0, target_phys, b, m_lo, m_hi, comp_cache, out_comp_blk);
            patch_dg8(dg1,  8, target_phys, b, m_lo, m_hi, comp_cache, out_comp_blk);
            patch_dg8(dg2, 16, target_phys, b, m_lo, m_hi, comp_cache, out_comp_blk);
            patch_dg8(dg3, 24, target_phys, b, m_lo, m_hi, comp_cache, out_comp_blk);
        } else {
            const bfloat128 zbf = (bfloat128){0};
            for (int c = 0; c < 32; ++c) {
                v_bf16_st_tnsr((int5){0, c, b, 0, 0}, out_comp_blk, zbf);
            }
        }
    }
}
