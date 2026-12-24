// 24-core Fused Multi-Query QSA Decode Indexer Stage 1 (Score Phase):
//   - Fuses up to 3 speculative tokens (L <= 3, e.g. MTP K=2) into ONE single HBM sweep of
//     comp_packed (3x less comp_packed HBM traffic) using 2-half q_vlm[192] (48 KiB) + packed
//     2-head partials aux_vlm[96] (24 KiB, B_TILE=16 blocks) + 3 KiB q_slm + 64 B phys_slm.
//     Total VLM = 72 KiB <= 80 KiB, strictly 0 VPU LUT instructions.
//   - Writes exact FP32 ReLU-summed 4-head scores to scratch_scores ONLY (zero intra-kernel
//     read-after-write on HBM!). Hardware SOF/FENCE3 drains all st_tnsr_partial AXI writes
//     before vllm_qsa_idx_s1r compacts each chunk to Top-512.
//
// comp_packed layout (Layout B): [num_blks_p1, 32, 128] BF16
//   For chunk c in 0..31 (dims 4c..4c+3), group g in 0..31:
//     lane 2*g + 0      = K[g, 4c+0]
//     lane 2*g + 1      = K[g, 4c+1]
//     lane 64 + 2*g + 0 = K[g, 4c+2]
//     lane 64 + 2*g + 1 = K[g, 4c+3]
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   q_idx:       [128, 4, L, B] BF16          (PyTorch [B, L, 4, 128])
//   comp_packed: [128, 32, num_blks_p1] BF16  (PyTorch [num_blocks+1, 32, 128])
//   bt:          [max_blks, B] INT32          (PyTorch [B, max_blks])
//   vis_groups:  [L, B] INT32                 (PyTorch [B, L])
//
// Output:
//   scratch_scores: [max_blks*32, L, B] FP32

__local__ bfloat128 q_vlm[192];            // 48 KiB VLM: 3 tokens * 4 heads * 16 chunks (or 1 tok * 4 * 32)
__local__ float64   aux_vlm[96];           // 24 KiB VLM: B_TILE=16 * 3 * 2 partials
__local__ unsigned int q_slm[3 * 4 * 64];  // 3 KiB SLM: raw packed BF16 pairs for up to 3 tokens
__local__ int phys_slm[16];                // 64 B SLM: cached block-table physical IDs for current B_TILE

static inline float64 swap_halves_64(float64 x) {
    const int writes = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    return v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, writes, 0);
}

static inline float64 fold_pair_pack(float128 a0, float128 a1, bool64 hi_half) {
    float64 s0 = a0.v1 + a0.v2;
    float64 s1 = a1.v1 + a1.v2;
    s0 += swap_halves_64(s0);
    s1 += swap_halves_64(s1);
    return v_f32_mov_vb(s1, 0, s0, hi_half, 0);
}

static inline float64 finish_packed_relu_sum(float64 p01, float64 p23) {
    float64 r01 = v_f32_max_b(p01, 0.0f, 0, p01, 1, 0);
    float64 r23 = v_f32_max_b(p23, 0.0f, 0, p23, 1, 0);
    float64 s01 = r01 + swap_halves_64(r01);
    float64 s23 = r23 + swap_halves_64(r23);
    return s01 + s23;
}

static inline void load_q_slm_range(tensor q_idx, int b, int l0, int lt) {
    for (int li = 0; li < lt; ++li) {
        const int l = l0 + li;
        for (int h = 0; h < 4; ++h) {
            const int base = (li * 4 + h) * 64;
            for (int c = 0; c < 32; ++c) {
                unsigned int p01 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     h, l, b, 0}, q_idx));
                unsigned int p23 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, h, l, b, 0}, q_idx));
                q_slm[base + c * 2]     = p01;
                q_slm[base + c * 2 + 1] = p23;
            }
        }
    }
}

static inline void broadcast_q_half_from_slm(int lt, int c_half, bool64 hi_half) {
    for (int li = 0; li < lt; ++li) {
        for (int h = 0; h < 4; ++h) {
            const int s_base = (li * 4 + h) * 64 + c_half * 2;
            const int v_base = (li * 4 + h) * 16;
            for (int cl = 0; cl < 16; ++cl) {
                unsigned int p01 = q_slm[s_base + cl * 2];
                unsigned int p23 = q_slm[s_base + cl * 2 + 1];
                uint64 qv = v_u32_mov_b(p01, 0, (uint64){0}, 1, 0);
                qv = v_u32_mov_vb(p23, 0, qv, hi_half, 0);
                q_vlm[v_base + cl] = (bfloat128)qv;
            }
        }
    }
}

static inline void emit_block_score(
    float64 tot, int g_base, int vis_l, int l, int b, int64 lane_i,
    tensor scratch_scores) {
    int64 gids = lane_i + g_base;
    bool64 oob = v_i32_cmp_geq_b(gids, vis_l, 0, (bool64){0}, 1, 0);
    tot = v_f32_mov_vb(-1e9f, 0, tot, oob, 0);
    v_f32_st_tnsr_partial((int5){g_base, l, b, 0, 0}, scratch_scores, tot, 31, 0);
}

void main(tensor q_idx, tensor comp_packed, tensor bt, tensor vis_groups,
          tensor scratch_scores,
          int bsz, int seq_len, int max_blks, int num_blks_p1, int num_chunks) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const uint64 lane_u = read_lane_id_4b_b();
    const int64 lane_i = (int64)lane_u;
    const bool64 hi_half = v_i32_cmp_geq_b(lane_i, 32, 0, (bool64){0}, 1, 0);
    const int max_grps = max_blks * 32;

    // 2D index space: [num_chunks, bsz]. Tiles L in groups of up to 3 tokens sharing one comp_packed sweep.
    for (int b = begin[1]; b < end[1] && b < bsz; ++b) {
        for (int l0 = 0; l0 < seq_len; l0 += 3) {
            const int lt = (seq_len - l0 < 3) ? (seq_len - l0) : 3;

            int vis_arr[3] = {0, 0, 0};
            int active_mask = 0;
            int vis_max = 0;
            for (int li = 0; li < lt; ++li) {
                int vl = s_i32_ld_g((__global__ int*)gen_addr((int5){l0 + li, b, 0, 0, 0}, vis_groups));
                if (vl > max_grps) vl = max_grps;
                vis_arr[li] = vl;
                if (vl > 512) {
                    active_mask |= (1 << li);
                    if (vl > vis_max) vis_max = vl;
                }
            }
            if (active_mask == 0) continue;

            int active_blks = (vis_max + 31) >> 5;
            if (active_blks > max_blks) active_blks = max_blks;
            int blks_per_chunk = (active_blks + num_chunks - 1) / num_chunks;
            if (blks_per_chunk < 1) blks_per_chunk = 1;

            int q_slm_loaded = 0;
            int q1_vlm_loaded = 0;

            for (int cid = begin[0]; cid < end[0] && cid < num_chunks; ++cid) {
                const int b_start = cid * blks_per_chunk;
                int b_end = b_start + blks_per_chunk;
                if (b_end > active_blks) b_end = active_blks;
                const int g_start = b_start * 32;

                int n_local_arr[3] = {0, 0, 0};
                int any_work = 0;
                for (int li = 0; li < lt; ++li) {
                    if (!(active_mask & (1 << li))) continue;
                    int g_end_l = b_end * 32;
                    if (g_end_l > vis_arr[li]) g_end_l = vis_arr[li];
                    if (b_start < b_end && g_start < g_end_l) {
                        n_local_arr[li] = g_end_l - g_start;
                        any_work = 1;
                    }
                }
                if (!any_work) continue;

                int single_li = -1;
                int act_cnt = 0;
                for (int li = 0; li < lt; ++li) {
                    if (n_local_arr[li] > 0) {
                        single_li = li;
                        ++act_cnt;
                    }
                }

                if (act_cnt == 1) {
                    const int l = l0 + single_li;
                    const int vis_l = vis_arr[single_li];
                    int b_end_l = (vis_l + 31) >> 5;
                    if (b_end_l > b_end) b_end_l = b_end;

                    if (!q1_vlm_loaded || lt > 1) {
                        for (int h = 0; h < 4; ++h) {
                            for (int c = 0; c < 32; ++c) {
                                unsigned int p01 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4,     h, l, b, 0}, q_idx));
                                unsigned int p23 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){c * 4 + 2, h, l, b, 0}, q_idx));
                                uint64 qv = v_u32_mov_b(p01, 0, (uint64){0}, 1, 0);
                                qv = v_u32_mov_vb(p23, 0, qv, hi_half, 0);
                                q_vlm[h * 32 + c] = (bfloat128)qv;
                            }
                        }
                        q1_vlm_loaded = 1;
                    }

                    for (int blk = b_start; blk < b_end_l; ++blk) {
                        int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){blk, b, 0, 0, 0}, bt));
                        if (phys < 0 || phys >= num_blks_p1) phys = 0;
                        bfloat128 kv0 = v_bf16_ld_tnsr_b((int5){0, 0, phys, 0, 0}, comp_packed);
                        float128 a0 = v_bf16_mul_acc32_b(q_vlm[0],  kv0, 0, (float128){0}, 1, 0);
                        float128 a1 = v_bf16_mul_acc32_b(q_vlm[32], kv0, 0, (float128){0}, 1, 0);
                        float128 a2 = v_bf16_mul_acc32_b(q_vlm[64], kv0, 0, (float128){0}, 1, 0);
                        float128 a3 = v_bf16_mul_acc32_b(q_vlm[96], kv0, 0, (float128){0}, 1, 0);
                        for (int c = 1; c < 32; ++c) {
                            bfloat128 kv = v_bf16_ld_tnsr_b((int5){0, c, phys, 0, 0}, comp_packed);
                            a0 = v_bf16_mac_acc32_b(q_vlm[c],      kv, a0, 0, 1, 0);
                            a1 = v_bf16_mac_acc32_b(q_vlm[32 + c], kv, a1, 0, 1, 0);
                            a2 = v_bf16_mac_acc32_b(q_vlm[64 + c], kv, a2, 0, 1, 0);
                            a3 = v_bf16_mac_acc32_b(q_vlm[96 + c], kv, a3, 0, 1, 0);
                        }
                        float64 p01 = fold_pair_pack(a0, a1, hi_half);
                        float64 p23 = fold_pair_pack(a2, a3, hi_half);
                        float64 tot = finish_packed_relu_sum(p01, p23);
                        emit_block_score(tot, blk * 32, vis_l, l, b, lane_i, scratch_scores);
                    }
                    continue;
                }

                if (!q_slm_loaded) {
                    load_q_slm_range(q_idx, b, l0, lt);
                    q_slm_loaded = 1;
                }

                for (int tb0 = b_start; tb0 < b_end; tb0 += 16) {
                    int tb1 = tb0 + 16;
                    if (tb1 > b_end) tb1 = b_end;
                    const int n_tb = tb1 - tb0;

                    // --- Pass 1: chunks c = 0..15 (cache bt phys IDs in SLM for Pass 2) ---
                    broadcast_q_half_from_slm(lt, 0, hi_half);
                    for (int tbi = 0; tbi < n_tb; ++tbi) {
                        int phys = s_i32_ld_g((__global__ int*)gen_addr((int5){tb0 + tbi, b, 0, 0, 0}, bt));
                        if (phys < 0 || phys >= num_blks_p1) phys = 0;
                        phys_slm[tbi] = phys;

                        bfloat128 kv0 = v_bf16_ld_tnsr_b((int5){0, 0, phys, 0, 0}, comp_packed);
                        float128 a00 = v_bf16_mul_acc32_b(q_vlm[0],   kv0, 0, (float128){0}, 1, 0);
                        float128 a01 = v_bf16_mul_acc32_b(q_vlm[16],  kv0, 0, (float128){0}, 1, 0);
                        float128 a02 = v_bf16_mul_acc32_b(q_vlm[32],  kv0, 0, (float128){0}, 1, 0);
                        float128 a03 = v_bf16_mul_acc32_b(q_vlm[48],  kv0, 0, (float128){0}, 1, 0);
                        float128 a10 = v_bf16_mul_acc32_b(q_vlm[64],  kv0, 0, (float128){0}, 1, 0);
                        float128 a11 = v_bf16_mul_acc32_b(q_vlm[80],  kv0, 0, (float128){0}, 1, 0);
                        float128 a12 = v_bf16_mul_acc32_b(q_vlm[96],  kv0, 0, (float128){0}, 1, 0);
                        float128 a13 = v_bf16_mul_acc32_b(q_vlm[112], kv0, 0, (float128){0}, 1, 0);
                        if (lt == 3) {
                            float128 a20 = v_bf16_mul_acc32_b(q_vlm[128], kv0, 0, (float128){0}, 1, 0);
                            float128 a21 = v_bf16_mul_acc32_b(q_vlm[144], kv0, 0, (float128){0}, 1, 0);
                            float128 a22 = v_bf16_mul_acc32_b(q_vlm[160], kv0, 0, (float128){0}, 1, 0);
                            float128 a23 = v_bf16_mul_acc32_b(q_vlm[176], kv0, 0, (float128){0}, 1, 0);
                            for (int c = 1; c < 16; ++c) {
                                bfloat128 kv = v_bf16_ld_tnsr_b((int5){0, c, phys, 0, 0}, comp_packed);
                                a00 = v_bf16_mac_acc32_b(q_vlm[c],       kv, a00, 0, 1, 0);
                                a01 = v_bf16_mac_acc32_b(q_vlm[16 + c],  kv, a01, 0, 1, 0);
                                a02 = v_bf16_mac_acc32_b(q_vlm[32 + c],  kv, a02, 0, 1, 0);
                                a03 = v_bf16_mac_acc32_b(q_vlm[48 + c],  kv, a03, 0, 1, 0);
                                a10 = v_bf16_mac_acc32_b(q_vlm[64 + c],  kv, a10, 0, 1, 0);
                                a11 = v_bf16_mac_acc32_b(q_vlm[80 + c],  kv, a11, 0, 1, 0);
                                a12 = v_bf16_mac_acc32_b(q_vlm[96 + c],  kv, a12, 0, 1, 0);
                                a13 = v_bf16_mac_acc32_b(q_vlm[112 + c], kv, a13, 0, 1, 0);
                                a20 = v_bf16_mac_acc32_b(q_vlm[128 + c], kv, a20, 0, 1, 0);
                                a21 = v_bf16_mac_acc32_b(q_vlm[144 + c], kv, a21, 0, 1, 0);
                                a22 = v_bf16_mac_acc32_b(q_vlm[160 + c], kv, a22, 0, 1, 0);
                                a23 = v_bf16_mac_acc32_b(q_vlm[176 + c], kv, a23, 0, 1, 0);
                            }
                            aux_vlm[tbi * 6 + 0] = fold_pair_pack(a00, a01, hi_half);
                            aux_vlm[tbi * 6 + 1] = fold_pair_pack(a02, a03, hi_half);
                            aux_vlm[tbi * 6 + 2] = fold_pair_pack(a10, a11, hi_half);
                            aux_vlm[tbi * 6 + 3] = fold_pair_pack(a12, a13, hi_half);
                            aux_vlm[tbi * 6 + 4] = fold_pair_pack(a20, a21, hi_half);
                            aux_vlm[tbi * 6 + 5] = fold_pair_pack(a22, a23, hi_half);
                        } else {
                            for (int c = 1; c < 16; ++c) {
                                bfloat128 kv = v_bf16_ld_tnsr_b((int5){0, c, phys, 0, 0}, comp_packed);
                                a00 = v_bf16_mac_acc32_b(q_vlm[c],       kv, a00, 0, 1, 0);
                                a01 = v_bf16_mac_acc32_b(q_vlm[16 + c],  kv, a01, 0, 1, 0);
                                a02 = v_bf16_mac_acc32_b(q_vlm[32 + c],  kv, a02, 0, 1, 0);
                                a03 = v_bf16_mac_acc32_b(q_vlm[48 + c],  kv, a03, 0, 1, 0);
                                a10 = v_bf16_mac_acc32_b(q_vlm[64 + c],  kv, a10, 0, 1, 0);
                                a11 = v_bf16_mac_acc32_b(q_vlm[80 + c],  kv, a11, 0, 1, 0);
                                a12 = v_bf16_mac_acc32_b(q_vlm[96 + c],  kv, a12, 0, 1, 0);
                                a13 = v_bf16_mac_acc32_b(q_vlm[112 + c], kv, a13, 0, 1, 0);
                            }
                            aux_vlm[tbi * 6 + 0] = fold_pair_pack(a00, a01, hi_half);
                            aux_vlm[tbi * 6 + 1] = fold_pair_pack(a02, a03, hi_half);
                            aux_vlm[tbi * 6 + 2] = fold_pair_pack(a10, a11, hi_half);
                            aux_vlm[tbi * 6 + 3] = fold_pair_pack(a12, a13, hi_half);
                        }
                    }

                    // --- Pass 2: chunks c = 16..31 (reads phys from 1-cycle SLM!) ---
                    broadcast_q_half_from_slm(lt, 16, hi_half);
                    for (int tbi = 0; tbi < n_tb; ++tbi) {
                        const int blk = tb0 + tbi;
                        const int phys = phys_slm[tbi];
                        const int g_base = blk * 32;

                        bfloat128 kv0 = v_bf16_ld_tnsr_b((int5){0, 16, phys, 0, 0}, comp_packed);
                        float128 a00 = v_bf16_mul_acc32_b(q_vlm[0],   kv0, 0, (float128){0}, 1, 0);
                        float128 a01 = v_bf16_mul_acc32_b(q_vlm[16],  kv0, 0, (float128){0}, 1, 0);
                        float128 a02 = v_bf16_mul_acc32_b(q_vlm[32],  kv0, 0, (float128){0}, 1, 0);
                        float128 a03 = v_bf16_mul_acc32_b(q_vlm[48],  kv0, 0, (float128){0}, 1, 0);
                        float128 a10 = v_bf16_mul_acc32_b(q_vlm[64],  kv0, 0, (float128){0}, 1, 0);
                        float128 a11 = v_bf16_mul_acc32_b(q_vlm[80],  kv0, 0, (float128){0}, 1, 0);
                        float128 a12 = v_bf16_mul_acc32_b(q_vlm[96],  kv0, 0, (float128){0}, 1, 0);
                        float128 a13 = v_bf16_mul_acc32_b(q_vlm[112], kv0, 0, (float128){0}, 1, 0);
                        if (lt == 3) {
                            float128 a20 = v_bf16_mul_acc32_b(q_vlm[128], kv0, 0, (float128){0}, 1, 0);
                            float128 a21 = v_bf16_mul_acc32_b(q_vlm[144], kv0, 0, (float128){0}, 1, 0);
                            float128 a22 = v_bf16_mul_acc32_b(q_vlm[160], kv0, 0, (float128){0}, 1, 0);
                            float128 a23 = v_bf16_mul_acc32_b(q_vlm[176], kv0, 0, (float128){0}, 1, 0);
                            for (int c = 1; c < 16; ++c) {
                                bfloat128 kv = v_bf16_ld_tnsr_b((int5){0, 16 + c, phys, 0, 0}, comp_packed);
                                a00 = v_bf16_mac_acc32_b(q_vlm[c],       kv, a00, 0, 1, 0);
                                a01 = v_bf16_mac_acc32_b(q_vlm[16 + c],  kv, a01, 0, 1, 0);
                                a02 = v_bf16_mac_acc32_b(q_vlm[32 + c],  kv, a02, 0, 1, 0);
                                a03 = v_bf16_mac_acc32_b(q_vlm[48 + c],  kv, a03, 0, 1, 0);
                                a10 = v_bf16_mac_acc32_b(q_vlm[64 + c],  kv, a10, 0, 1, 0);
                                a11 = v_bf16_mac_acc32_b(q_vlm[80 + c],  kv, a11, 0, 1, 0);
                                a12 = v_bf16_mac_acc32_b(q_vlm[96 + c],  kv, a12, 0, 1, 0);
                                a13 = v_bf16_mac_acc32_b(q_vlm[112 + c], kv, a13, 0, 1, 0);
                                a20 = v_bf16_mac_acc32_b(q_vlm[128 + c], kv, a20, 0, 1, 0);
                                a21 = v_bf16_mac_acc32_b(q_vlm[144 + c], kv, a21, 0, 1, 0);
                                a22 = v_bf16_mac_acc32_b(q_vlm[160 + c], kv, a22, 0, 1, 0);
                                a23 = v_bf16_mac_acc32_b(q_vlm[176 + c], kv, a23, 0, 1, 0);
                            }
                            if (n_local_arr[0] > 0 && g_base < vis_arr[0]) {
                                float64 tot0 = finish_packed_relu_sum(
                                    aux_vlm[tbi * 6 + 0] + fold_pair_pack(a00, a01, hi_half),
                                    aux_vlm[tbi * 6 + 1] + fold_pair_pack(a02, a03, hi_half));
                                emit_block_score(tot0, g_base, vis_arr[0], l0, b, lane_i, scratch_scores);
                            }
                            if (n_local_arr[1] > 0 && g_base < vis_arr[1]) {
                                float64 tot1 = finish_packed_relu_sum(
                                    aux_vlm[tbi * 6 + 2] + fold_pair_pack(a10, a11, hi_half),
                                    aux_vlm[tbi * 6 + 3] + fold_pair_pack(a12, a13, hi_half));
                                emit_block_score(tot1, g_base, vis_arr[1], l0 + 1, b, lane_i, scratch_scores);
                            }
                            if (n_local_arr[2] > 0 && g_base < vis_arr[2]) {
                                float64 tot2 = finish_packed_relu_sum(
                                    aux_vlm[tbi * 6 + 4] + fold_pair_pack(a20, a21, hi_half),
                                    aux_vlm[tbi * 6 + 5] + fold_pair_pack(a22, a23, hi_half));
                                emit_block_score(tot2, g_base, vis_arr[2], l0 + 2, b, lane_i, scratch_scores);
                            }
                        } else {
                            for (int c = 1; c < 16; ++c) {
                                bfloat128 kv = v_bf16_ld_tnsr_b((int5){0, 16 + c, phys, 0, 0}, comp_packed);
                                a00 = v_bf16_mac_acc32_b(q_vlm[c],       kv, a00, 0, 1, 0);
                                a01 = v_bf16_mac_acc32_b(q_vlm[16 + c],  kv, a01, 0, 1, 0);
                                a02 = v_bf16_mac_acc32_b(q_vlm[32 + c],  kv, a02, 0, 1, 0);
                                a03 = v_bf16_mac_acc32_b(q_vlm[48 + c],  kv, a03, 0, 1, 0);
                                a10 = v_bf16_mac_acc32_b(q_vlm[64 + c],  kv, a10, 0, 1, 0);
                                a11 = v_bf16_mac_acc32_b(q_vlm[80 + c],  kv, a11, 0, 1, 0);
                                a12 = v_bf16_mac_acc32_b(q_vlm[96 + c],  kv, a12, 0, 1, 0);
                                a13 = v_bf16_mac_acc32_b(q_vlm[112 + c], kv, a13, 0, 1, 0);
                            }
                            if (n_local_arr[0] > 0 && g_base < vis_arr[0]) {
                                float64 tot0 = finish_packed_relu_sum(
                                    aux_vlm[tbi * 6 + 0] + fold_pair_pack(a00, a01, hi_half),
                                    aux_vlm[tbi * 6 + 1] + fold_pair_pack(a02, a03, hi_half));
                                emit_block_score(tot0, g_base, vis_arr[0], l0, b, lane_i, scratch_scores);
                            }
                            if (n_local_arr[1] > 0 && g_base < vis_arr[1]) {
                                float64 tot1 = finish_packed_relu_sum(
                                    aux_vlm[tbi * 6 + 2] + fold_pair_pack(a10, a11, hi_half),
                                    aux_vlm[tbi * 6 + 3] + fold_pair_pack(a12, a13, hi_half));
                                emit_block_score(tot1, g_base, vis_arr[1], l0 + 1, b, lane_i, scratch_scores);
                            }
                        }
                    }
                }
            }
        }
    }
}
