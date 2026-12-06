// Single-wave fused MoE Router Softmax + Top-K + Renormalize for up to 512 experts.
// Qwen4-35B-A3B has E = 256 (4 float64 vectors -> fits entirely in registers, zero VLM!).
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   logits:       [num_experts, rows] BF16   (PyTorch [rows, 256])
//
// Outputs:
//   topk_weights: [topk, rows] FP32          (PyTorch [rows, 8], ready directly for FP32 MoE combine)
//   topk_ids:     [topk, rows] int32         (PyTorch [rows, 8])
__local__ float64 exp_buf[8];

static inline float64 ld_bf16_linear_f32(int5 pos, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(pos, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, 0, 1, 0);
}

static inline int64 bcast_i32_0(int64 x) {
    const int writes = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    int64 g = v_i32_mov_dual_group_all_b(x, 0xffffffff, 0, 0, 0, 0, writes, 0);
    return v_i32_shuffle_b(g, (unsigned char)128, 0, 0);
}

void main(tensor logits, tensor topk_weights, tensor topk_ids,
          int num_experts, int rows, int topk, int renormalize) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float neg_inf = -3.4028234e38f;
    const int num_vecs = (num_experts + 63) >> 6;
    const uint64 lane_u = read_lane_id_4b_b();
    const int64 lane_i = (int64)lane_u;

    for (int r = begin[0]; r < end[0] && r < rows; ++r) {
        // Load logits and compute row max + softmax weights (exact FP32).
        float64 vmax = neg_inf;
        for (int j = 0; j < num_vecs; ++j) {
            const int col = j * 64;
            float64 v = ld_bf16_linear_f32((int5){col, r, 0, 0, 0}, logits);
            if (col + 64 > num_experts) {
                bool64 oob = v_i32_cmp_geq_b(lane_i + col, num_experts, 0, (bool64){0}, 1, 0);
                v = v_f32_mov_vb(neg_inf, 0, v, oob, 0);
            }
            exp_buf[j] = v;
            vmax = v_f32_max_b(vmax, v, 0, vmax, 1, 0);
        }
        float64 row_max = v_f32_reduce_nolut_max(vmax);

        float64 sum_exp = 0.0f;
        float64 cur_max = neg_inf;
        int64 cur_vidx = 0;
        for (int j = 0; j < num_vecs; ++j) {
            const int col = j * 64;
            float64 e = exp_f32(exp_buf[j] - row_max);
            if (col + 64 > num_experts) {
                bool64 oob = v_i32_cmp_geq_b(lane_i + col, num_experts, 0, (bool64){0}, 1, 0);
                e = v_f32_mov_vb(0.0f, 0, e, oob, 0);
            }
            sum_exp = sum_exp + e;
            // Mask OOB to neg_inf for argmax selection.
            if (col + 64 > num_experts) {
                bool64 oob = v_i32_cmp_geq_b(lane_i + col, num_experts, 0, (bool64){0}, 1, 0);
                e = v_f32_mov_vb(neg_inf, 0, e, oob, 0);
            }
            exp_buf[j] = e;
            bool64 gt = v_f32_cmp_grt_b(e, cur_max, 0, (bool64){0}, 1, 0);
            cur_max = v_f32_mov_vb(e, 0, cur_max, gt, 0);
            cur_vidx = v_i32_mov_vb(j, 0, cur_vidx, gt, 0);
        }
        float64 total_sum = v_f32_reduce_nolut_add(sum_exp);

        float64 win_vals = 0.0f;
        float64 topk_sum = 0.0f;
        for (int t = 0; t < topk; ++t) {
            uint64_float64_pair_t am = v_f32_reduce_argmax(cur_max);
            uint64 win_lane = am.v1;
            float64 win_val = am.v2;
            bool64 is_win = v_u32_cmp_eq_b(lane_u, win_lane, 0, (bool64){0}, 1, 0);
            int64 win_vidx = bcast_i32_0(v_i32_reduce_nolut_add(v_i32_mov_vb(cur_vidx, 0, 0, is_win, 0)));
            int64 eid = (win_vidx << 6) + (int64)win_lane;
            v_i32_st_tnsr_partial((int5){t, r, 0, 0, 0}, topk_ids, eid, 0, 0);

            bool64 mt = v_i32_cmp_eq_b(lane_i, t, 0, (bool64){0}, 1, 0);
            win_vals = v_f32_mov_vb(win_val, 0, win_vals, mt, 0);
            topk_sum = topk_sum + win_val;

            if (t + 1 < topk) {
                float64 new_max = neg_inf;
                int64 new_vidx = 0;
                for (int j = 0; j < num_vecs; ++j) {
                    float64 vj = exp_buf[j];
                    bool64 is_hit = v_i32_cmp_eq_vb(win_vidx, j, 0, (bool64){0}, is_win, 0);
                    vj = v_f32_mov_vb(neg_inf, 0, vj, is_hit, 0);
                    exp_buf[j] = vj;
                    bool64 gt = v_f32_cmp_grt_b(vj, new_max, 0, (bool64){0}, 1, 0);
                    new_max = v_f32_mov_vb(vj, 0, new_max, gt, 0);
                    new_vidx = v_i32_mov_vb(j, 0, new_vidx, gt, 0);
                }
                cur_max = v_f32_mov_vb(new_max, 0, cur_max, is_win, 0);
                cur_vidx = v_i32_mov_vb(new_vidx, 0, cur_vidx, is_win, 0);
            }
        }

        float64 denom = renormalize ? topk_sum : total_sum;
        float64 inv_d = rsqrt_f32(denom * denom);
        float64 norm_w = win_vals * inv_d;
        // Hardware tensor descriptor masks lanes >= topk safely.
        v_f32_st_tnsr((int5){0, r, 0, 0, 0}, topk_weights, norm_w);
    }
}
