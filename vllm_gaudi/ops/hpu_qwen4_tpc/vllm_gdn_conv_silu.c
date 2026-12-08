// Fused vLLM slot-indexed 4-tap depthwise causal Conv1d + SiLU + per-token post-state extraction.
// Supports both non-speculative (seq_len == 1) and speculative verify (seq_len == 1..8) decode.
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   x:            [channels, B * S] BF16              (PyTorch [B * S, channels])
//   conv_state:   [channels, st_len, num_slots] BF16  (PyTorch [num_slots, st_len, channels], st_len >= 3)
//   conv_w_t:     [channels, 4] FP32                  (PyTorch [4, channels], tap 0=lag3 .. tap 3=cur)
//   conv_bias:    [channels] FP32                     (PyTorch [channels] or [1] when has_bias==0)
//   load_indices: [B] int32                           (PyTorch [B], <= 0 means zero initial state)
//
// Outputs:
//   conv_out:     [channels, B * S] BF16              (PyTorch [B * S, channels])
//   post_states:  [channels, st_len, B * S] BF16      (PyTorch [B * S, st_len, channels])
static inline float64 ld_bf16_linear_f32(int5 pos, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(pos, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, 0, 1, 0);
}

static inline float64 silu_f32(float64 x) {
    return (0.5f * x) * (1.0f + tanh_f32(0.5f * x));
}

void main(tensor x, tensor conv_state, tensor conv_w_t, tensor conv_bias, tensor load_indices,
          tensor conv_out, tensor post_states,
          int channels, int batches, int seq_len, int st_len, int num_slots, int has_bias) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int st_base = st_len - 3;

    for (int cg = begin[0]; cg < end[0]; ++cg) {
        const int ch = cg * 128;
        if (ch >= channels) continue;

        float64 w0[4], w1[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            w0[t] = v_f32_ld_tnsr_b((int5){ch, t, 0, 0, 0}, conv_w_t);
            w1[t] = v_f32_ld_tnsr_b((int5){ch + 64, t, 0, 0, 0}, conv_w_t);
        }
        float64 b0 = has_bias ? v_f32_ld_tnsr_b((int5){ch, 0, 0, 0, 0}, conv_bias) : (float64)0.0f;
        float64 b1 = has_bias ? v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, conv_bias) : (float64)0.0f;

        for (int b = begin[1]; b < end[1] && b < batches; ++b) {
            const int load_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, load_indices));
            const int valid_load = (load_raw > 0) && (load_raw < num_slots);
            const int row_base = b * seq_len;

            bfloat128 win_bf[11];
            float64 wf0[11], wf1[11];

            if (valid_load) {
                #pragma unroll
                for (int t = 0; t < 3; ++t) {
                    int5 sp = {ch, st_base + t, load_raw, 0, 0};
                    win_bf[t] = v_bf16_ld_tnsr_b(sp, conv_state);
                    wf0[t] = ld_bf16_linear_f32(sp, conv_state);
                    wf1[t] = ld_bf16_linear_f32((int5){ch + 64, st_base + t, load_raw, 0, 0}, conv_state);
                }
            } else {
                const bfloat128 zbf = (bfloat128){0};
                #pragma unroll
                for (int t = 0; t < 3; ++t) {
                    win_bf[t] = zbf;
                    wf0[t] = 0.0f;
                    wf1[t] = 0.0f;
                }
            }

            for (int r = 0; r < seq_len; ++r) {
                int5 xp = {ch, row_base + r, 0, 0, 0};
                win_bf[3 + r] = v_bf16_ld_tnsr_b(xp, x);
                wf0[3 + r] = ld_bf16_linear_f32(xp, x);
                wf1[3 + r] = ld_bf16_linear_f32((int5){ch + 64, row_base + r, 0, 0, 0}, x);
            }

            const bfloat128 zbf_out = (bfloat128){0};
            for (int r = 0; r < seq_len; ++r) {
                // Save exact post-token-r state directly at full st_len width (zero prefix + 3-tap history).
                for (int p = 0; p < st_base; ++p) {
                    v_bf16_st_tnsr((int5){ch, p, row_base + r, 0, 0}, post_states, zbf_out);
                }
                #pragma unroll
                for (int t = 0; t < 3; ++t) {
                    v_bf16_st_tnsr((int5){ch, st_base + t, row_base + r, 0, 0}, post_states, win_bf[r + 1 + t]);
                }
                float64 a0 = b0;
                float64 a1 = b1;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    a0 = v_f32_mac_b(wf0[r + t], w0[t], a0, 0, 1, 0);
                    a1 = v_f32_mac_b(wf1[r + t], w1[t], a1, 0, 1, 0);
                }
                bfloat128 y_bf = v_convert_f32_to_bf16_all_b(
                    (float128){a0, a1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
                float128 y = v_convert_bf16_to_f32_all_b(y_bf, 0, (float128){0}, 1, 0);
                bfloat128 out_bf = v_convert_f32_to_bf16_all_b(
                    (float128){silu_f32(y.v1), silu_f32(y.v2)}, SW_RHNE, (bfloat128){0}, 1, 0);
                v_bf16_st_tnsr((int5){ch, row_base + r, 0, 0, 0}, conv_out, out_bf);
            }
        }
    }
}
