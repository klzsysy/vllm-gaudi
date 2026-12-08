// Fused Gaudi2 Qwen4 PLE dilated causal depthwise Conv1d (K=4, dilation=3, state_len=9) + SiLU
// + per-token post-state extraction (replaces 175 us F.conv1d(groups=8192, dilation=3) with ~10 us!).
//
// Inputs (TPC dim order = reversed PyTorch dim order):
//   x:            [channels, B * S] BF16        (PyTorch [B * S, channels], channels % 128 == 0)
//   conv_state:   [channels, 9, num_slots] BF16 (PyTorch [num_slots, 9, channels])
//   conv_w_t:     [channels, 4] FP32            (PyTorch [4, channels], tap 0=lag9, 1=lag6, 2=lag3, 3=cur)
//   load_indices: [B] INT32                     (PyTorch [B], <= 0 means zero initial state)
//
// Outputs:
//   conv_out:     [channels, B * S] BF16        (PyTorch [B * S, channels])
//   post_states:  [channels, 9, B * S] BF16     (PyTorch [B * S, 9, channels])
__local__ bfloat128 win_vlm[17]; // 9 history taps + up to 8 tokens = 4.25 KiB VLM
__local__ float64 wf0_vlm[17];   // 4.25 KiB VLM (linear channels ch..ch+63)
__local__ float64 wf1_vlm[17];   // 4.25 KiB VLM (linear channels ch+64..ch+127)

static inline float64 ld_bf16_linear_f32(int5 pos, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(pos, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, 0, 1, 0);
}

static inline float64 silu_f32(float64 x) {
    return (0.5f * x) * (1.0f + tanh_f32(0.5f * x));
}

void main(tensor x, tensor conv_state, tensor conv_w_t, tensor load_indices,
          tensor conv_out, tensor post_states,
          int channels, int batches, int seq_len, int num_slots) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const bfloat128 zbf = (bfloat128){0};

    for (int cg = begin[0]; cg < end[0]; ++cg) {
        const int ch = cg * 128;
        if (ch >= channels) continue;

        float64 w0[4], w1[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            w0[t] = v_f32_ld_tnsr_b((int5){ch, t, 0, 0, 0}, conv_w_t);
            w1[t] = v_f32_ld_tnsr_b((int5){ch + 64, t, 0, 0, 0}, conv_w_t);
        }

        for (int b = begin[1]; b < end[1] && b < batches; ++b) {
            const int load_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, load_indices));
            const int valid_load = (load_raw > 0) && (load_raw < num_slots);
            const int row_base = b * seq_len;

            if (valid_load) {
                #pragma unroll
                for (int t = 0; t < 9; ++t) {
                    int5 sp = {ch, t, load_raw, 0, 0};
                    win_vlm[t] = v_bf16_ld_tnsr_b(sp, conv_state);
                    wf0_vlm[t] = ld_bf16_linear_f32(sp, conv_state);
                    wf1_vlm[t] = ld_bf16_linear_f32((int5){ch + 64, t, load_raw, 0, 0}, conv_state);
                }
            } else {
                #pragma unroll
                for (int t = 0; t < 9; ++t) {
                    win_vlm[t] = zbf;
                    wf0_vlm[t] = 0.0f;
                    wf1_vlm[t] = 0.0f;
                }
            }
            for (int r = 0; r < seq_len; ++r) {
                int5 xp = {ch, row_base + r, 0, 0, 0};
                win_vlm[9 + r] = v_bf16_ld_tnsr_b(xp, x);
                wf0_vlm[9 + r] = ld_bf16_linear_f32(xp, x);
                wf1_vlm[9 + r] = ld_bf16_linear_f32((int5){ch + 64, row_base + r, 0, 0, 0}, x);
            }

            for (int r = 0; r < seq_len; ++r) {
                #pragma unroll
                for (int t = 0; t < 9; ++t) {
                    v_bf16_st_tnsr((int5){ch, t, row_base + r, 0, 0}, post_states, win_vlm[r + 1 + t]);
                }

                float64 a0 = wf0_vlm[r] * w0[0];
                float64 a1 = wf1_vlm[r] * w1[0];
                a0 = v_f32_mac_b(wf0_vlm[r + 3], w0[1], a0, 0, 1, 0);
                a1 = v_f32_mac_b(wf1_vlm[r + 3], w1[1], a1, 0, 1, 0);
                a0 = v_f32_mac_b(wf0_vlm[r + 6], w0[2], a0, 0, 1, 0);
                a1 = v_f32_mac_b(wf1_vlm[r + 6], w1[2], a1, 0, 1, 0);
                a0 = v_f32_mac_b(wf0_vlm[r + 9], w0[3], a0, 0, 1, 0);
                a1 = v_f32_mac_b(wf1_vlm[r + 9], w1[3], a1, 0, 1, 0);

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
