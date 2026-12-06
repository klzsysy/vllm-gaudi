// Fused Qwen4 QSA Q/Gate split + Q-GemmaRMSNorm + K-GemmaRMSNorm + Partial-RoPE64 (NeoX split-half).
// Reads directly from qkv_proj output [T, num_heads*512 + 2*num_kv_heads*256] BF16 (no pre-split copy!).
// Outputs token-major [T, num_heads, 256], [T, num_kv_heads, 256], [T, num_heads, 256] matching vLLM QSA.
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   qkv:  [num_heads*512 + 2*num_kv_heads*256, rows] BF16  (PyTorch [T, 9216])
//   qn_w: [256] BF16
//   kn_w: [256] BF16
//   cs:   [128, rows] FP32  (cs[0..63, r] = [cos0..31, cos0..31], cs[64..127, r] = [-sin0..31, +sin0..31])
//
// Outputs:
//   q_out:    [256, num_heads, rows] BF16      (PyTorch [T, num_heads, 256])
//   k_out:    [256, num_kv_heads, rows] BF16   (PyTorch [T, num_kv_heads, 256])
//   gate_out: [256, num_heads, rows] BF16      (PyTorch [T, num_heads, 256])
static inline float64 ld_bf16_linear_f32(int5 pos, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(pos, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, 0, 1, 0);
}

static inline float64 swap_halves_64(float64 x) {
    const int writes = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    return v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, writes, 0);
}

void main(tensor qkv, tensor qn_w, tensor kn_w, tensor cs,
          tensor q_out, tensor k_out, tensor gate_out,
          int num_heads, int num_kv_heads, int rows, int add_one, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_heads = num_heads + num_kv_heads;
    const int k_base_col = num_heads * 512;
    const float inv_256 = 1.0f / 256.0f;

    for (int wid = begin[0]; wid < end[0] && wid < total_heads; ++wid) {
        const int is_q = (wid < num_heads);
        const int h = is_q ? wid : (wid - num_heads);
        const int src_col = is_q ? (h * 512) : (k_base_col + h * 256);

        float64 wf0 = ld_bf16_linear_f32((int5){0, 0, 0, 0, 0}, is_q ? qn_w : kn_w);
        float64 wf1 = ld_bf16_linear_f32((int5){64, 0, 0, 0, 0}, is_q ? qn_w : kn_w);
        float64 wf2 = ld_bf16_linear_f32((int5){128, 0, 0, 0, 0}, is_q ? qn_w : kn_w);
        float64 wf3 = ld_bf16_linear_f32((int5){192, 0, 0, 0, 0}, is_q ? qn_w : kn_w);
        if (add_one) {
            wf0 = wf0 + 1.0f;
            wf1 = wf1 + 1.0f;
            wf2 = wf2 + 1.0f;
            wf3 = wf3 + 1.0f;
        }

        for (int rb = begin[1]; rb < end[1]; ++rb) {
            const int r_start = rb * 64;
            int r_end = r_start + 64;
            if (r_end > rows) r_end = rows;
            for (int r = r_start; r < r_end; ++r) {
                if (is_q) {
                    bfloat128 g0 = v_bf16_ld_tnsr_b((int5){src_col + 256, r, 0, 0, 0}, qkv);
                    bfloat128 g1 = v_bf16_ld_tnsr_b((int5){src_col + 384, r, 0, 0, 0}, qkv);
                    v_bf16_st_tnsr((int5){0, h, r, 0, 0}, gate_out, g0);
                    v_bf16_st_tnsr((int5){128, h, r, 0, 0}, gate_out, g1);
                }

                float64 x0 = ld_bf16_linear_f32((int5){src_col, r, 0, 0, 0}, qkv);
                float64 x1 = ld_bf16_linear_f32((int5){src_col + 64, r, 0, 0, 0}, qkv);
                float64 x2 = ld_bf16_linear_f32((int5){src_col + 128, r, 0, 0, 0}, qkv);
                float64 x3 = ld_bf16_linear_f32((int5){src_col + 192, r, 0, 0, 0}, qkv);

                float64 ss = v_f32_reduce_nolut_add(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
                float64 rstd = rsqrt_f32(ss * inv_256 + eps);

                float64 cos64 = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, cs);
                float64 sin64 = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, cs);
                float64 n0 = x0 * rstd * wf0;
                float64 n1 = x1 * rstd * wf1;
                float64 n2 = x2 * rstd * wf2;
                float64 n3 = x3 * rstd * wf3;
                float64 n0_rot = n0 * cos64 + swap_halves_64(n0) * sin64;

                bfloat128 out01 = v_convert_f32_to_bf16_all_b(
                    (float128){n0_rot, n1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
                bfloat128 out23 = v_convert_f32_to_bf16_all_b(
                    (float128){n2, n3}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);

                if (is_q) {
                    v_bf16_st_tnsr((int5){0, h, r, 0, 0}, q_out, out01);
                    v_bf16_st_tnsr((int5){128, h, r, 0, 0}, q_out, out23);
                } else {
                    v_bf16_st_tnsr((int5){0, h, r, 0, 0}, k_out, out01);
                    v_bf16_st_tnsr((int5){128, h, r, 0, 0}, k_out, out23);
                }
            }
        }
    }
}
