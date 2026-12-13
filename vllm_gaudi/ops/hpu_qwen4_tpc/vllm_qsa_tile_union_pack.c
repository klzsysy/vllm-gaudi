// 24-Core 0-LUT 100%-Vector Gaudi2 TPC-C Tile-Union Run-Length Dedup & Mask Kernel (v3).
//
// Replaces PyTorch _qsa_scatter_tile_union (~39 ms/10L uncoalesced 1-byte bool scatter_)
// and eliminates int64 s_idx + int32 cumsum from _qsa_tile_sort_and_rank.
//
// Architecture (0 LUT, 0 VLM, 0 SLM, 0 scalar ld_g/st_g):
//   Pass 1 (64-wide SIMD segmented bitwise-OR + hardware SQZ compaction):
//     - Streams s_packed[N, nt] via 256B v_i32_ld_tnsr_b (software-pipelined v_cur/v_next).
//     - 6-step Hillis-Steele segmented bitwise-OR (d = 1, 2, 4, 8, 16, 32) merges query
//       bitmasks across identical ascending gids within each 64-lane vector + cross-chunk
//       carry (prev_last_g, prev_last_m), exact for arbitrary run lengths.
//     - Hardware stream compaction (v_i32_st_tnsr_sqz ch0/ch1) compacts unique gids into
//       u_gids[u_cap, nt] and their 32-bit query bitmasks into u_masks_u32[u_cap, nt],
//       capped and padded to exact u_cap via VPU prefix_sum_64 + rem_v (zero SQZ lag).
//   Pass 2 (256-wide coalesced bit-plane unpack):
//     - Reads 4x64 = 256 bitmasks via v_u32_ld_tnsr_b, extracts bit q in [0, t_q),
//       packs 4x int64 -> uchar256 via SW_LINEAR convert, and stores 256 contiguous bool
//       bytes in a single v_u8_st_tnsr to u_mask[u_cap, t_q, nt].
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   s_packed    [N, nt] int32         (PyTorch [nt, N]): sorted ascending per tile,
//               valid entries = (gid << 5) | q_id (q_id in [0, 31]), sentinel = 0x7FFFFFFF.
// Outputs:
//   u_gids      [nt * u_cap] int32    (flat 1D; reshaped to [nt, u_cap] zero-copy in Python).
//   u_masks_u32 [nt * u_cap] int32    (flat 1D; reshaped to [nt, u_cap] for Kernel #23 unpack).

static inline uint64 sh_r8_u32(uint64 x, bool64 ge_l16_8) {
    const int W_ALL = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    uint64 sw = v_u32_mov_group_b(x, 0xffffffff, 0x3f, x, 1, 0);
    uint64 dg_prev = v_u32_mov_dual_group_all_b(sw, 0xffffffff, 0, 0, 1, 2, W_ALL, 0);
    return v_u32_mov_vb(sw, 0, dg_prev, ge_l16_8, 0);
}

static inline uint64 sh_l8_u32(uint64 x, bool64 lt_l16_8) {
    const int W_ALL = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    uint64 sw = v_u32_mov_group_b(x, 0xffffffff, 0x3f, x, 1, 0);
    uint64 dg_next = v_u32_mov_dual_group_all_b(sw, 0xffffffff, 1, 2, 3, 3, W_ALL, 0);
    return v_u32_mov_vb(sw, 0, dg_next, lt_l16_8, 0);
}

static inline uint64 sh_r_small(uint64 x, uint64 x_p8, uchar256 m_in, uchar256 m_cr, bool64 ge_l8_d) {
    uint64 a = (uint64)v_f32_shuffle_b((float64)x, m_in, 0, 0);
    uint64 b = (uint64)v_f32_shuffle_b((float64)x_p8, m_cr, 0, 0);
    return v_u32_mov_vb(a, 0, b, ge_l8_d, 0);
}

static inline uint64 sh_r16_u32(uint64 x) {
    const int W_ALL = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    return v_u32_mov_dual_group_all_b(x, 0xffffffff, 0, 0, 1, 2, W_ALL, 0);
}

static inline uint64 sh_r32_u32(uint64 x) {
    const int W_ALL = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    return v_u32_mov_dual_group_all_b(x, 0xffffffff, 0, 0, 0, 1, W_ALL, 0);
}

static inline uint64 bcast_lane63_u32(uint64 x, uchar256 m7, bool64 ge_l16_8) {
    const int W_ALL = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    uint64 x7 = (uint64)v_f32_shuffle_b((float64)x, m7, 0, 0);
    uint64 xhi = v_u32_mov_dual_group_all_b(x7, 0xffffffff, 3, 3, 3, 3, W_ALL, 0);
    uint64 xlo = v_u32_mov_group_b(xhi, 0xffffffff, 0x3f, xhi, 1, 0);
    return v_u32_mov_vb(xhi, 0, xlo, ge_l16_8, 0);
}

static inline int128 prefix_sum_64_tot(
    int64 x,
    bool64 ge_l8_1, bool64 ge_l8_2, bool64 ge_l8_4, bool64 ge_l16_8,
    bool64 ge_lane_16, bool64 ge_lane_32, bool64 ge_lane_48,
    uchar256 mr1, uchar256 mr2, uchar256 mr4, uchar256 m7) {
    const int W_ALL = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x = v_i32_add_vb(x, (int64)v_f32_shuffle_b((float64)x, mr1, 0, 0), 0, x, ge_l8_1, 0);
    x = v_i32_add_vb(x, (int64)v_f32_shuffle_b((float64)x, mr2, 0, 0), 0, x, ge_l8_2, 0);
    x = v_i32_add_vb(x, (int64)v_f32_shuffle_b((float64)x, mr4, 0, 0), 0, x, ge_l8_4, 0);
    int64 g8_tot = (int64)v_f32_shuffle_b((float64)x, m7, 0, 0);
    int64 swap8 = v_i32_mov_group_b(g8_tot, 0xffffffff, 0x3f, g8_tot, 1, 0);
    x = v_i32_add_vb(x, swap8, 0, x, ge_l16_8, 0);
    int64 dg_tot = g8_tot + swap8;
    int64 t0 = v_i32_mov_dual_group_all_b(dg_tot, 0xffffffff, 0, 0, 0, 0, W_ALL, 0);
    int64 t1 = v_i32_mov_dual_group_all_b(dg_tot, 0xffffffff, 1, 1, 1, 1, W_ALL, 0);
    int64 t2 = v_i32_mov_dual_group_all_b(dg_tot, 0xffffffff, 2, 2, 2, 2, W_ALL, 0);
    int64 t3 = v_i32_mov_dual_group_all_b(dg_tot, 0xffffffff, 3, 3, 3, 3, W_ALL, 0);
    x = v_i32_add_vb(x, t0, 0, x, ge_lane_16, 0);
    x = v_i32_add_vb(x, t1, 0, x, ge_lane_32, 0);
    x = v_i32_add_vb(x, t2, 0, x, ge_lane_48, 0);
    int64 tot = (t0 + t1) + (t2 + t3);
    return (int128){x, tot};
}

void main(tensor s_packed, tensor u_gids, tensor u_masks_u32,
          int nt, int N, int t_q, int u_cap) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    if (begin[0] >= end[0] || begin[0] >= nt) return;
    const int W_ALL = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    const int SENT_IN = 0x7FFFFFFF;
    const int SENT_OUT = 0x3FFFFFFF;

    const uint64 lane_u = read_lane_id_4b_b();
    const int64 lane_i = (int64)lane_u;
    const uint64 l8 = lane_u & 7u;
    const uint64 l16 = lane_u & 15u;
    const uint64 grp_bit = (lane_u & 8u) << 2;

    const bool64 ge_l8_1 = v_u32_cmp_geq_b(l8, 1u, 0, (bool64){0}, 1, 0);
    const bool64 ge_l8_2 = v_u32_cmp_geq_b(l8, 2u, 0, (bool64){0}, 1, 0);
    const bool64 ge_l8_4 = v_u32_cmp_geq_b(l8, 4u, 0, (bool64){0}, 1, 0);
    const bool64 lt_l8_7 = v_u32_cmp_less_b(l8, 7u, 0, (bool64){0}, 1, 0);
    const bool64 ge_l16_8 = v_u32_cmp_geq_b(l16, 8u, 0, (bool64){0}, 1, 0);
    const bool64 lt_l16_8 = v_u32_cmp_less_b(l16, 8u, 0, (bool64){0}, 1, 0);
    const bool64 ge_lane_1 = v_u32_cmp_geq_b(lane_u, 1u, 0, (bool64){0}, 1, 0);
    const bool64 ge_lane_2 = v_u32_cmp_geq_b(lane_u, 2u, 0, (bool64){0}, 1, 0);
    const bool64 ge_lane_4 = v_u32_cmp_geq_b(lane_u, 4u, 0, (bool64){0}, 1, 0);
    const bool64 ge_lane_8 = v_u32_cmp_geq_b(lane_u, 8u, 0, (bool64){0}, 1, 0);
    const bool64 ge_lane_16 = v_u32_cmp_geq_b(lane_u, 16u, 0, (bool64){0}, 1, 0);
    const bool64 ge_lane_32 = v_u32_cmp_geq_b(lane_u, 32u, 0, (bool64){0}, 1, 0);
    const bool64 ge_lane_48 = v_u32_cmp_geq_b(lane_u, 48u, 0, (bool64){0}, 1, 0);
    const bool64 lt_lane_63 = v_u32_cmp_less_b(lane_u, 63u, 0, (bool64){0}, 1, 0);

    // Shuffle masks within 8-lane groups (right shifts 1/2/4 + left shift 1 + broadcast 0/7).
    const uint64 sr1 = v_u32_sub_vb(l8, 1u, 0, 0u, ge_l8_1, 0);
    const uint64 sr2 = v_u32_sub_vb(l8, 2u, 0, 0u, ge_l8_2, 0);
    const uint64 sr4 = v_u32_sub_vb(l8, 4u, 0, 0u, ge_l8_4, 0);
    const uint64 sl1 = v_u32_add_vb(l8, 1u, 0, 7u, lt_l8_7, 0);
    const uchar256 mr1   = (uchar256)(((sr1 | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 mr2   = (uchar256)(((sr2 | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 mr4   = (uchar256)(((sr4 | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 mr2_c = (uchar256)(((((l8 + 6u) & 7u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 mr4_c = (uchar256)(((((l8 + 4u) & 7u) | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 ml1   = (uchar256)(((sl1 | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m0    = (uchar256)(((0u  | grp_bit | 0x80u)) * 0x01010101u);
    const uchar256 m7    = (uchar256)(((7u  | grp_bit | 0x80u)) * 0x01010101u);

    const int64 sent_in_v = (int64)SENT_IN;
    const int64 sent_out_v = (int64)SENT_OUT;
    const int64 zero_v = (int64)0;
    const int64 neg2_v = (int64)(-2);

    // Stream ALL tiles assigned to this core contiguously into flat 1D [nt * u_cap]
    // with ONE reset_sqz_cntr at start and ONE SW_FLUSH at end (every tile emits exact u_cap
    // elements via VPU rem_v -> zero per-tile reset_sqz_cntr race, zero flush bubbles!).
    const int5 base_out = (int5){begin[0] * u_cap, 0, 0, 0, 0};
    reset_sqz_cntr((char)0, 0);
    reset_sqz_cntr((char)1, 0);

    for (int t = begin[0]; t < end[0] && t < nt; ++t) {
        int64 v_cur = v_i32_ld_tnsr_b((int5){0, t, 0, 0, 0}, s_packed);
        if (N < 64) {
            bool64 ok = v_i32_cmp_less_b(lane_i, N, 0, (bool64){0}, 1, 0);
            v_cur = v_i32_mov_vb(v_cur, 0, sent_in_v, ok, 0);
        }

        int64 prev_last_g = (int64)(-1);
        uint64 prev_last_m = (uint64)0u;
        int64 rem_v = (int64)u_cap;

        // Pass 1: 64-lane SIMD segmented bitwise-OR + hardware SQZ compaction.
        for (int i = 0; i < N; i += 64) {
            int64 v_next = sent_in_v;
            if (i + 64 < N) {
                v_next = v_i32_ld_tnsr_b((int5){i + 64, t, 0, 0, 0}, s_packed);
                if (i + 128 > N) {
                    bool64 ok = v_i32_cmp_less_b(lane_i, N - (i + 64), 0, (bool64){0}, 1, 0);
                    v_next = v_i32_mov_vb(v_next, 0, sent_in_v, ok, 0);
                }
            }

            bool64 is_valid = v_i32_cmp_neq_b(v_cur, sent_in_v, 0, (bool64){0}, 1, 0);
            int64 g = v_i32_shr_b(v_cur, 5, 0, 0, 1, 0);
            g = v_i32_mov_vb(g, 0, neg2_v, is_valid, 0);
            uint64 m = v_u32_shl_b((uint64)1u, v_cur & 31, 0, 0, 1, 0);
            m = v_u32_mov_vb(m, 0, (uint64)0u, is_valid, 0);

            // Segmented inclusive bitwise-OR across equal sorted gids (distances 1, 2, 4, 8, 16, 32).
            uint64 g_p8 = sh_r8_u32((uint64)g, ge_l16_8);
            {
                int64 gp1 = (int64)sh_r_small((uint64)g, g_p8, mr1, m7, ge_l8_1);
                uint64 mp1 = sh_r_small(m, sh_r8_u32(m, ge_l16_8), mr1, m7, ge_l8_1);
                bool64 eq1 = v_i32_cmp_eq_vb(g, gp1, 0, (bool64){0}, ge_lane_1, 0);
                m = v_u32_or_vb(m, mp1, 0, m, eq1, 0);
            }
            {
                int64 gp2 = (int64)sh_r_small((uint64)g, g_p8, mr2, mr2_c, ge_l8_2);
                uint64 mp2 = sh_r_small(m, sh_r8_u32(m, ge_l16_8), mr2, mr2_c, ge_l8_2);
                bool64 eq2 = v_i32_cmp_eq_vb(g, gp2, 0, (bool64){0}, ge_lane_2, 0);
                m = v_u32_or_vb(m, mp2, 0, m, eq2, 0);
            }
            {
                int64 gp4 = (int64)sh_r_small((uint64)g, g_p8, mr4, mr4_c, ge_l8_4);
                uint64 mp4 = sh_r_small(m, sh_r8_u32(m, ge_l16_8), mr4, mr4_c, ge_l8_4);
                bool64 eq4 = v_i32_cmp_eq_vb(g, gp4, 0, (bool64){0}, ge_lane_4, 0);
                m = v_u32_or_vb(m, mp4, 0, m, eq4, 0);
            }
            {
                uint64 mp8 = sh_r8_u32(m, ge_l16_8);
                bool64 eq8 = v_i32_cmp_eq_vb(g, (int64)g_p8, 0, (bool64){0}, ge_lane_8, 0);
                m = v_u32_or_vb(m, mp8, 0, m, eq8, 0);
            }
            {
                int64 gp16 = (int64)sh_r16_u32((uint64)g);
                uint64 mp16 = sh_r16_u32(m);
                bool64 eq16 = v_i32_cmp_eq_vb(g, gp16, 0, (bool64){0}, ge_lane_16, 0);
                m = v_u32_or_vb(m, mp16, 0, m, eq16, 0);
            }
            {
                int64 gp32 = (int64)sh_r32_u32((uint64)g);
                uint64 mp32 = sh_r32_u32(m);
                bool64 eq32 = v_i32_cmp_eq_vb(g, gp32, 0, (bool64){0}, ge_lane_32, 0);
                m = v_u32_or_vb(m, mp32, 0, m, eq32, 0);
            }

            // Merge carry from previous chunk's last gid (handles runs crossing 64-lane boundaries).
            bool64 eq_prev = v_i32_cmp_eq_b(g, prev_last_g, 0, (bool64){0}, 1, 0);
            m = v_u32_or_vb(m, prev_last_m, 0, m, eq_prev, 0);

            // Detect run ends: valid lane whose gid differs from next lane (or v_next[0] at lane 63).
            bool64 vn_valid = v_i32_cmp_neq_b(v_next, sent_in_v, 0, (bool64){0}, 1, 0);
            int64 gn_raw = v_i32_shr_b(v_next, 5, 0, 0, 1, 0);
            gn_raw = v_i32_mov_vb(gn_raw, 0, neg2_v, vn_valid, 0);
            int64 gn0_g0 = (int64)v_f32_shuffle_b((float64)gn_raw, m0, 0, 0);
            int64 gn0_g1 = v_i32_mov_group_b(gn0_g0, 0xffffffff, 0x3f, gn0_g0, 1, 0);
            int64 gn0_63 = v_i32_mov_dual_group_all_b(gn0_g1, 0xffffffff, 0, 0, 0, 0, W_ALL, 0);

            uint64 g_n8 = sh_l8_u32((uint64)g, lt_l16_8);
            int64 g_l1 = (int64)v_u32_mov_vb(
                (uint64)v_f32_shuffle_b((float64)g, ml1, 0, 0), 0,
                (uint64)v_f32_shuffle_b((float64)g_n8, m0, 0, 0), lt_l8_7, 0);
            int64 g_next = v_i32_mov_vb(g_l1, 0, gn0_63, lt_lane_63, 0);
            bool64 is_end = v_i32_cmp_neq_vb(g, g_next, 0, (bool64){0}, is_valid, 0);

            // Exact u_cap clipping via VPU prefix_sum_64 + rem_v (zero SQZ counter lag).
            int64 ones = v_i32_mov_vb((int64)1, 0, zero_v, is_end, 0);
            int128 ps_tot = prefix_sum_64_tot(
                ones, ge_l8_1, ge_l8_2, ge_l8_4, ge_l16_8,
                ge_lane_16, ge_lane_32, ge_lane_48,
                mr1, mr2, mr4, m7);
            int64 ps = ps_tot.v1;
            int64 tot_v = ps_tot.v2;
            bool64 emit_p = v_i32_cmp_leq_vb(ps, rem_v, 0, (bool64){0}, is_end, 0);
            rem_v = v_i32_max_b(rem_v - tot_v, zero_v, 0, zero_v, 1, 0);

            v_i32_st_tnsr_sqz(base_out, u_gids,      (char)0, g,        0, from_bool64(emit_p), 0);
            v_i32_st_tnsr_sqz(base_out, u_masks_u32, (char)1, (int64)m, 0, from_bool64(emit_p), 0);

            prev_last_g = (int64)bcast_lane63_u32((uint64)g, m7, ge_l16_8);
            prev_last_m = bcast_lane63_u32(m, m7, ge_l16_8);
            v_cur = v_next;
        }

        // Pad remaining [n_uniq, u_cap) entries with SENT_OUT / 0 through SQZ channels 0 & 1.
        // Driven purely by exact VPU rem_v -> guarantees exact u_cap elements per tile!
        for (int p = 0; p < u_cap; p += 64) {
            bool64 take = v_i32_cmp_less_b(lane_i, rem_v, 0, (bool64){0}, 1, 0);
            v_i32_st_tnsr_sqz(base_out, u_gids,      (char)0, sent_out_v, 0, from_bool64(take), 0);
            v_i32_st_tnsr_sqz(base_out, u_masks_u32, (char)1, zero_v,     0, from_bool64(take), 0);
            rem_v = v_i32_max_b(rem_v - 64, zero_v, 0, zero_v, 1, 0);
        }
    }
    v_i32_st_tnsr_sqz(base_out, u_gids,      (char)0, zero_v, SW_FLUSH, (bool256){0}, 0);
    v_i32_st_tnsr_sqz(base_out, u_masks_u32, (char)1, zero_v, SW_FLUSH, (bool256){0}, 0);
    cache_flush(0, 1, 0);
}
