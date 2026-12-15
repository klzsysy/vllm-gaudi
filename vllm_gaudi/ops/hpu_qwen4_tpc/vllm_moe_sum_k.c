// 24-TPC FP32-accumulated BF16 K-expert reducer: out[t, h] = sum_{k=0..K-1} ys[t, k, h].
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   ys:  [H, K, T] BF16  (PyTorch [T, K, H], H % 128 == 0)
// Output:
//   out: [H, T] BF16     (PyTorch [T, H])

void main(tensor ys, tensor out, int tokens, int topk, int hidden_size) {
    const int5 begin = get_index_space_offset();
    const int5 end   = begin + get_index_space_size();
    const int n128   = hidden_size >> 7;
    const int total  = tokens * n128;

    for (int idx = begin[0]; idx < end[0] && idx < total; ++idx) {
        const int t = idx / n128;
        const int c = (idx - t * n128) << 7;
        float128 acc = {0};
        #pragma loop_unroll(1)
        for (int k = 0; k < topk; ++k) {
            bfloat128 yb = v_bf16_ld_tnsr_b((int5){c, k, t, 0, 0}, ys, SW_L0CS);
            float128 yf = v_convert_bf16_to_f32_all_b(yb, 0, (float128){0}, 1, 0);
            acc.v1 += yf.v1;
            acc.v2 += yf.v2;
        }
        bfloat128 ob = v_convert_f32_to_bf16_all_b(acc, SW_RHNE, (bfloat128){0}, 1, 0);
        v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, out, ob);
    }
}
