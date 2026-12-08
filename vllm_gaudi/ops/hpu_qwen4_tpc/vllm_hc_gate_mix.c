// Fused HyperConnection gated stream reduction:
//   mixed[r, c] = (1 / hc_count) * sum_{s=0..hc_count-1} sigmoid(up_out[r, s*H + c]) * xn[r, s*H + c]
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   up_out: [hc_count * H, T] BF16  (PyTorch [T, 4 * 2048])
//   xn:     [hc_count * H, T] BF16  (PyTorch [T, 4 * 2048])
//
// Output:
//   mixed:  [H, T] BF16             (PyTorch [T, 2048])
//
// Optimized for Gaudi2 24-core scaling:
//   - Prefill (mode_per_row == 1): 1D grid [rows] splits across all 24 cores cleanly.
//   - Decode  (mode_per_row == 0): 1D grid [rows * (H / 128)] saturates all 24 cores even at BS=1.
//   - Specialized unrolled hc_count == 4 path overlaps HBM loads and uses:
//       (0.5 / 4) * (sum_s x_s + sum_s tanh(0.5 * u_s) * x_s).
static inline void mix_128_hc4(tensor up_out, tensor xn, tensor mixed,
                               int r, int col, int hidden_size) {
    const int c0 = col;
    const int c1 = hidden_size + col;
    const int c2 = (hidden_size << 1) + col;
    const int c3 = hidden_size * 3 + col;

    bfloat128 ub0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, up_out);
    bfloat128 ub1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, up_out);
    bfloat128 ub2 = v_bf16_ld_tnsr_b((int5){c2, r, 0, 0, 0}, up_out);
    bfloat128 ub3 = v_bf16_ld_tnsr_b((int5){c3, r, 0, 0, 0}, up_out);

    bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, xn);
    bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, xn);
    bfloat128 xb2 = v_bf16_ld_tnsr_b((int5){c2, r, 0, 0, 0}, xn);
    bfloat128 xb3 = v_bf16_ld_tnsr_b((int5){c3, r, 0, 0, 0}, xn);

    float128 uf0 = v_convert_bf16_to_f32_all_b(ub0, 0, (float128){0}, 1, 0);
    float128 uf1 = v_convert_bf16_to_f32_all_b(ub1, 0, (float128){0}, 1, 0);
    float128 uf2 = v_convert_bf16_to_f32_all_b(ub2, 0, (float128){0}, 1, 0);
    float128 uf3 = v_convert_bf16_to_f32_all_b(ub3, 0, (float128){0}, 1, 0);

    float128 xf0 = v_convert_bf16_to_f32_all_b(xb0, 0, (float128){0}, 1, 0);
    float128 xf1 = v_convert_bf16_to_f32_all_b(xb1, 0, (float128){0}, 1, 0);
    float128 xf2 = v_convert_bf16_to_f32_all_b(xb2, 0, (float128){0}, 1, 0);
    float128 xf3 = v_convert_bf16_to_f32_all_b(xb3, 0, (float128){0}, 1, 0);

    float64 acc0 = (xf0.v1 + xf1.v1) + (xf2.v1 + xf3.v1);
    float64 acc1 = (xf0.v2 + xf1.v2) + (xf2.v2 + xf3.v2);

    acc0 = v_f32_mac_b(tanh_f32(0.5f * uf0.v1), xf0.v1, acc0, 0, 1, 0);
    acc1 = v_f32_mac_b(tanh_f32(0.5f * uf0.v2), xf0.v2, acc1, 0, 1, 0);
    acc0 = v_f32_mac_b(tanh_f32(0.5f * uf1.v1), xf1.v1, acc0, 0, 1, 0);
    acc1 = v_f32_mac_b(tanh_f32(0.5f * uf1.v2), xf1.v2, acc1, 0, 1, 0);
    acc0 = v_f32_mac_b(tanh_f32(0.5f * uf2.v1), xf2.v1, acc0, 0, 1, 0);
    acc1 = v_f32_mac_b(tanh_f32(0.5f * uf2.v2), xf2.v2, acc1, 0, 1, 0);
    acc0 = v_f32_mac_b(tanh_f32(0.5f * uf3.v1), xf3.v1, acc0, 0, 1, 0);
    acc1 = v_f32_mac_b(tanh_f32(0.5f * uf3.v2), xf3.v2, acc1, 0, 1, 0);

    bfloat128 out_bf = v_convert_f32_to_bf16_all_b(
        (float128){acc0 * 0.125f, acc1 * 0.125f}, SW_RHNE, (bfloat128){0}, 1, 0);
    v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, mixed, out_bf);
}

void main(tensor up_out, tensor xn, tensor mixed,
          int hidden_size, int hc_count, int rows, int mode_per_row) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = hidden_size >> 7;

    if (mode_per_row) {
        for (int r = begin[0]; r < end[0] && r < rows; ++r) {
            for (int cg = 0; cg < n128; ++cg) {
                mix_128_hc4(up_out, xn, mixed, r, cg * 128, hidden_size);
            }
        }
        return;
    }

    const int total_items = rows * n128;
    for (int wid = begin[0]; wid < end[0] && wid < total_items; ++wid) {
        const int r = wid / n128;
        const int cg = wid - r * n128;
        mix_128_hc4(up_out, xn, mixed, r, cg * 128, hidden_size);
    }
}
