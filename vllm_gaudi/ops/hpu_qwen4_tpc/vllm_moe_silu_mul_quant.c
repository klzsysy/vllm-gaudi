// Single-stage fused SiLU(gate) * up + Gaudi2-Safe per-row dynamic FP8 E4M3 quantization.
// Tailored for MoE intermediate_size <= 2048 (Qwen4-35B-A3B has I = 512 -> 4 bfloat128 vectors = 1 KiB VLM).
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   gate_up:   [2 * I, rows] BF16  (PyTorch [rows, 2 * I], gate = [0..I-1], up = [I..2*I-1])
//
// Outputs:
//   act_fp8:   [I, rows] FP8 E4M3  (PyTorch [rows, I], clamped strictly to [-fp8_max, +fp8_max])
//   act_scale: [1, rows] FP32      (PyTorch [rows, 1], scale_inv = (amax + 1e-8) / fp8_max)
//
// Supports I % 256 == 0 and I <= 2048 (16 bfloat128 = 4 KiB VLM).
__local__ bfloat128 act_vlm[16];

static inline float64 silu_f32(float64 x) {
    return (0.5f * x) * (1.0f + tanh_f32(0.5f * x));
}

void main(tensor gate_up, tensor act_fp8, tensor act_scale,
          int inter_dim, int rows, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = inter_dim >> 7;
    const float inv_fp8_max = 1.0f / fp8_max;
    const float neg_fp8_max = -fp8_max;

    for (int r = begin[0]; r < end[0] && r < rows; ++r) {
        // Pass 1: SiLU(gate) * up + row amax (tanh_f32 LUT only).
        float64 amax0 = 0.0f, amax1 = 0.0f;
        for (int j = 0; j < n128; ++j) {
            const int col = j * 128;
            bfloat128 gb = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, gate_up);
            bfloat128 ub = v_bf16_ld_tnsr_b((int5){inter_dim + col, r, 0, 0, 0}, gate_up);
            float128 gf = v_convert_bf16_to_f32_all_b(gb, 0, (float128){0}, 1, 0);
            float128 uf = v_convert_bf16_to_f32_all_b(ub, 0, (float128){0}, 1, 0);
            float64 y0 = silu_f32(gf.v1) * uf.v1;
            float64 y1 = silu_f32(gf.v2) * uf.v2;
            bfloat128 yb = v_convert_f32_to_bf16_all_b((float128){y0, y1}, SW_RHNE, (bfloat128){0}, 1, 0);
            act_vlm[j] = yb;
            float128 yf = v_convert_bf16_to_f32_all_b(yb, 0, (float128){0}, 1, 0);
            amax0 = v_f32_max_b(amax0, v_f32_abs_b(yf.v1, 0, yf.v1, 1, 0), 0, amax0, 1, 0);
            amax1 = v_f32_max_b(amax1, v_f32_abs_b(yf.v2, 0, yf.v2, 1, 0), 0, amax1, 1, 0);
        }

        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax0, amax1, 0, amax0, 1, 0));
        float64 scale = (amax + 1e-8f) * inv_fp8_max;
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, act_scale, scale, 0, 0);
        // Use rsqrt_f32(scale * scale) for inv_s (clean separation from tanh_f32 pass).
        float64 inv_s = rsqrt_f32(scale * scale);

        // Pass 2: Scale, clamp to [-fp8_max, fp8_max], and store FP8 E4M3.
        for (int j = 0; j < n128; j += 2) {
            float128 y0 = v_convert_bf16_to_f32_all_b(act_vlm[j], 0, (float128){0}, 1, 0);
            float128 y1 = v_convert_bf16_to_f32_all_b(act_vlm[j + 1], 0, (float128){0}, 1, 0);
            bfloat128 qbf0 = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(y0.v1 * inv_s, neg_fp8_max, 0, y0.v1, 1, 0), fp8_max, 0, y0.v1, 1, 0),
                v_f32_min_b(v_f32_max_b(y0.v2 * inv_s, neg_fp8_max, 0, y0.v2, 1, 0), fp8_max, 0, y0.v2, 1, 0)},
                SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 qbf1 = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(y1.v1 * inv_s, neg_fp8_max, 0, y1.v1, 1, 0), fp8_max, 0, y1.v1, 1, 0),
                v_f32_min_b(v_f32_max_b(y1.v2 * inv_s, neg_fp8_max, 0, y1.v2, 1, 0), fp8_max, 0, y1.v2, 1, 0)},
                SW_RHNE, (bfloat128){0}, 1, 0);
            minifloat256 q8 = v_convert_bf16_to_f8_all_b(
                (bfloat256){qbf0, qbf1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0);
            v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, act_fp8, q8);
        }
    }
}
