// Single-wave Gaudi2-Safe per-row dynamic BF16 -> FP8 E4M3 quantization.
// Clamps strictly to [-fp8_max, +fp8_max] (default 224.0 -> <= 0x76 magnitude byte, zero NaN/Inf).
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   x:       [cols, rows] BF16   (PyTorch [rows, cols], cols % 256 == 0, cols >= 256)
//
// Outputs:
//   x_fp8:   [cols, rows] FP8    (PyTorch [rows, cols])
//   x_scale: [1, rows] FP32      (PyTorch [rows, 1], scale_inv = (amax + 1e-8) / fp8_max)
//
// Buffers rows up to cols <= 4096 (32 bfloat128 = 8 KiB) in VLM for single-read HBM traffic;
// falls back cleanly to a 2-pass L1/SRAM read for wider rows (e.g. cols = 8192).
__local__ bfloat128 row_vlm[32];

void main(tensor x, tensor x_fp8, tensor x_scale,
          int cols, int rows, float fp8_max) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = cols >> 7;
    const float inv_fp8_max = 1.0f / fp8_max;
    const float neg_fp8_max = -fp8_max;
    const int use_vlm = (n128 <= 32);

    for (int r = begin[0]; r < end[0] && r < rows; ++r) {
        // Pass 1: Row amax (and VLM cache for cols <= 4096).
        float64 amax0 = 0.0f, amax1 = 0.0f;
        for (int j = 0; j < n128; ++j) {
            bfloat128 xb = v_bf16_ld_tnsr_b((int5){j * 128, r, 0, 0, 0}, x);
            if (use_vlm) {
                row_vlm[j] = xb;
            }
            float128 xf = v_convert_bf16_to_f32_all_b(xb, 0, (float128){0}, 1, 0);
            amax0 = v_f32_max_b(amax0, v_f32_abs_b(xf.v1, 0, xf.v1, 1, 0), 0, amax0, 1, 0);
            amax1 = v_f32_max_b(amax1, v_f32_abs_b(xf.v2, 0, xf.v2, 1, 0), 0, amax1, 1, 0);
        }

        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax0, amax1, 0, amax0, 1, 0));
        float64 scale = (amax + 1e-8f) * inv_fp8_max;
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, x_scale, scale, 0, 0);
        float64 inv_s = rsqrt_f32(scale * scale);

        // Pass 2: Scale, clamp to [-fp8_max, +fp8_max], convert and store FP8 E4M3.
        for (int j = 0; j < n128; j += 2) {
            bfloat128 xb0 = use_vlm ? row_vlm[j] : v_bf16_ld_tnsr_b((int5){j * 128, r, 0, 0, 0}, x);
            bfloat128 xb1 = use_vlm ? row_vlm[j + 1] : v_bf16_ld_tnsr_b((int5){(j + 1) * 128, r, 0, 0, 0}, x);
            float128 x0 = v_convert_bf16_to_f32_all_b(xb0, 0, (float128){0}, 1, 0);
            float128 x1 = v_convert_bf16_to_f32_all_b(xb1, 0, (float128){0}, 1, 0);
            bfloat128 qbf0 = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(x0.v1 * inv_s, neg_fp8_max, 0, x0.v1, 1, 0), fp8_max, 0, x0.v1, 1, 0),
                v_f32_min_b(v_f32_max_b(x0.v2 * inv_s, neg_fp8_max, 0, x0.v2, 1, 0), fp8_max, 0, x0.v2, 1, 0)},
                SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 qbf1 = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(x1.v1 * inv_s, neg_fp8_max, 0, x1.v1, 1, 0), fp8_max, 0, x1.v1, 1, 0),
                v_f32_min_b(v_f32_max_b(x1.v2 * inv_s, neg_fp8_max, 0, x1.v2, 1, 0), fp8_max, 0, x1.v2, 1, 0)},
                SW_RHNE, (bfloat128){0}, 1, 0);
            minifloat256 q8 = v_convert_bf16_to_f8_all_b(
                (bfloat256){qbf0, qbf1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0);
            v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, x_fp8, q8);
        }
    }
}
