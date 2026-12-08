// On-device Gaudi2 Qwen4 PLE (Engram) N-gram hashing + 20.5 GiB HBM FP8 direct gather + shard dequant.
// Eliminates CPU n-gram hashing, D2H/H2D token transfers, and @torch._dynamo.disable graph breaks,
// enabling full async_scheduling + async speculative decode on Qwen4-35B-A3B!
//
// Exact parity with HpuQwen4MoeNGramEmbedding.compute_ngram_ids_cpu + FP8 shard dequant:
//   - 64-bit signed wrapping token*multiplier + XOR + EOS boundary clamping
//   - Exact 8-byte Barrett Euclidean modulo (zero 64-bit division instructions, valid for all sizes < 2^24)
//   - Exact Barrett floor division for shard_id = row_id // shard_size
//   - Supports both decode (per_tok_hist=1, per-token speculative rollback snapshots)
//     and prefill (per_tok_hist=0, final-window snapshot at actual_lens[b]).
//
// Inputs (TPC dim order = reversed PyTorch dim order; 11 inputs + 2 outputs = 13 <= 16):
//   token_ids:    [L, B] INT32                 (PyTorch [B, L], negative clamped to eos_token_id)
//   history:      [2, num_slots] INT32         (PyTorch [num_slots, 2], context_len=2)
//   load_slots:   [B] INT32                    (PyTorch [B])
//   has_init:     [B] INT32                    (PyTorch [B], non-zero = use history[load_slot])
//   actual_lens:  [B] INT32                    (PyTorch [B], used when per_tok_hist == 0)
//   hbm_weight:   [128, org_vocab_size] FP8    (PyTorch [org_vocab_size, 128])
//   shard_scales: [num_shards] FP32            (PyTorch [num_shards])
//   mult_u32:     [2, ngram_size] INT32        (PyTorch [ngram_size, 2], [lo32, hi32] of int64 multipliers)
//   sizes_i32:    [ngram_heads] INT32          (PyTorch [ngram_heads], primes < 2^24)
//   recips_u32:   [ngram_heads] INT32          (PyTorch [ngram_heads], uint32 floor(2^32 / sizes[h]))
//   offsets_i32:  [ngram_heads] INT32          (PyTorch [ngram_heads])
//
// Outputs:
//   ple_emb:      [ngram_heads*128, B*L] BF16  (PyTorch [B*L, ngram_heads*128])
//   out_hist:     [2, out_hist_rows] INT32     (PyTorch [B*L, 2] if per_tok_hist else [B, 2])
static inline unsigned long mul_u32_u64(unsigned int a, unsigned int m_lo, unsigned int m_hi) {
    unsigned long prod_lo = (unsigned long)a * (unsigned long)m_lo;
    unsigned long prod_hi = (unsigned long)a * (unsigned long)m_hi;
    return prod_lo + (prod_hi << 32);
}

static inline unsigned int mod64_barrett_u(unsigned long u, unsigned int m, unsigned int recip) {
    if (m <= 1u) return 0u;
    unsigned int rem = 0u;
    #pragma unroll
    for (int shift = 56; shift >= 0; shift -= 8) {
        unsigned int byte = (unsigned int)((u >> shift) & 0xFFul);
        unsigned int val = (rem << 8) | byte;
        unsigned int q = (unsigned int)(((unsigned long)val * (unsigned long)recip) >> 32);
        rem = val - q * m;
        if (rem >= m) rem -= m;
    }
    return rem;
}

static inline unsigned int mod64_barrett_euclid(unsigned long u, unsigned int m, unsigned int recip) {
    if (m <= 1u) return 0u;
    if ((u >> 63) != 0ul) {
        unsigned long neg_u = (~u) + 1ul;
        unsigned int r_neg = mod64_barrett_u(neg_u, m, recip);
        return (r_neg == 0u) ? 0u : (m - r_neg);
    }
    return mod64_barrett_u(u, m, recip);
}

static inline int get_seq_tok(int idx, int b, int h0, int h1, int eos, tensor token_ids) {
    if (idx <= 0) return h0;
    if (idx == 1) return h1;
    int tok = s_i32_ld_g((__global__ int*)gen_addr((int5){idx - 2, b, 0, 0, 0}, token_ids));
    return (tok < 0) ? eos : tok;
}

void main(tensor token_ids, tensor history, tensor load_slots, tensor has_init, tensor actual_lens,
          tensor hbm_weight, tensor shard_scales, tensor mult_u32, tensor sizes_i32,
          tensor recips_u32, tensor offsets_i32,
          tensor ple_emb, tensor out_hist,
          int bsz, int seq_len, int num_slots, int org_vocab_size,
          int shard_size, int shard_recip_i, int num_shards,
          int ngram_heads, int heads_per_ngram, int eos_token_id, int per_tok_hist) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int64 lane_i = (int64)read_lane_id_4b_b();
    const bool64 lane_eq_1 = v_i32_cmp_eq_b(lane_i, 1, 0, (bool64){0}, 1, 0);
    const unsigned int shard_recip = (unsigned int)shard_recip_i;
    const unsigned int shard_sz_u = (unsigned int)shard_size;

    const unsigned int m0_lo = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){0, 0, 0, 0, 0}, mult_u32));
    const unsigned int m0_hi = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){1, 0, 0, 0, 0}, mult_u32));
    const unsigned int m1_lo = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){0, 1, 0, 0, 0}, mult_u32));
    const unsigned int m1_hi = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){1, 1, 0, 0, 0}, mult_u32));
    const unsigned int m2_lo = (ngram_heads > heads_per_ngram)
        ? s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){0, 2, 0, 0, 0}, mult_u32)) : 0u;
    const unsigned int m2_hi = (ngram_heads > heads_per_ngram)
        ? s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){1, 2, 0, 0, 0}, mult_u32)) : 0u;

    for (int b = begin[2]; b < end[2] && b < bsz; ++b) {
        const int load_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, load_slots));
        const int hi_flag = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, has_init));
        const int valid_load = (hi_flag != 0) && (load_raw > 0) && (load_raw < num_slots);
        const int h0 = valid_load
            ? s_i32_ld_g((__global__ int*)gen_addr((int5){0, load_raw, 0, 0, 0}, history))
            : eos_token_id;
        const int h1 = valid_load
            ? s_i32_ld_g((__global__ int*)gen_addr((int5){1, load_raw, 0, 0, 0}, history))
            : eos_token_id;

        for (int h = begin[0]; h < end[0] && h < ngram_heads; ++h) {
            const unsigned int size_h = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){h, 0, 0, 0, 0}, sizes_i32));
            const unsigned int recip_h = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){h, 0, 0, 0, 0}, recips_u32));
            const int off_h = s_i32_ld_g((__global__ int*)gen_addr((int5){h, 0, 0, 0, 0}, offsets_i32));
            const int use_order3 = (h >= heads_per_ngram);
            const int col_off = h * 128;

            for (int t = begin[1]; t < end[1] && t < seq_len; ++t) {
                const int tok_curr = get_seq_tok(t + 2, b, h0, h1, eos_token_id, token_ids);
                const int tok_prev1 = get_seq_tok(t + 1, b, h0, h1, eos_token_id, token_ids);
                const int row_out = b * seq_len + t;

                if (h == 0) {
                    if (per_tok_hist) {
                        int64 hv = (int64)tok_prev1;
                        hv = v_i32_mov_vb(tok_curr, 0, hv, lane_eq_1, 0);
                        v_i32_st_tnsr_partial((int5){0, row_out, 0, 0, 0}, out_hist, hv, 1, 0);
                    } else if (t == 0) {
                        int ql = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, actual_lens));
                        if (ql < 0) ql = 0;
                        if (ql > seq_len) ql = seq_len;
                        const int f0 = get_seq_tok(ql,     b, h0, h1, eos_token_id, token_ids);
                        const int f1 = get_seq_tok(ql + 1, b, h0, h1, eos_token_id, token_ids);
                        int64 hv = (int64)f0;
                        hv = v_i32_mov_vb(f1, 0, hv, lane_eq_1, 0);
                        v_i32_st_tnsr_partial((int5){0, b, 0, 0, 0}, out_hist, hv, 1, 0);
                    }
                }

                unsigned long mixed = mul_u32_u64((unsigned int)tok_curr, m0_lo, m0_hi)
                                    ^ mul_u32_u64((unsigned int)tok_prev1, m1_lo, m1_hi);
                if (use_order3) {
                    const int tok_prev2 = (tok_prev1 == eos_token_id)
                        ? eos_token_id
                        : get_seq_tok(t, b, h0, h1, eos_token_id, token_ids);
                    mixed ^= mul_u32_u64((unsigned int)tok_prev2, m2_lo, m2_hi);
                }

                const unsigned int rem = mod64_barrett_euclid(mixed, size_h, recip_h);
                int row_id = off_h + (int)rem;
                if (row_id < 0) row_id = 0;
                if (row_id >= org_vocab_size) row_id = org_vocab_size - 1;

                unsigned int sh_id;
                if (shard_sz_u <= 1u) {
                    sh_id = (unsigned int)row_id;
                } else {
                    sh_id = (unsigned int)(((unsigned long)(unsigned int)row_id * (unsigned long)shard_recip) >> 32);
                    if ((sh_id + 1u) * shard_sz_u <= (unsigned int)row_id) ++sh_id;
                }
                if ((int)sh_id >= num_shards) sh_id = (unsigned int)(num_shards - 1);
                const float sc = s_f32_ld_g((__global__ float*)gen_addr((int5){(int)sh_id, 0, 0, 0, 0}, shard_scales));

                minifloat256 u8 = v_f8_ld_tnsr_b(
                    (int5){0, row_id, 0, 0, 0}, hbm_weight, SW_UNPACK | SW_UNPCK_8_TO_16, (minifloat256){0}, 1, 0);
                bfloat128 wbf = v_convert_f8_to_bf16_b(u8, 0, (bfloat128){0}, 1, 0);
                float128 wf = v_convert_bf16_to_f32_all_b(wbf, 0, (float128){0}, 1, 0);
                bfloat128 out_bf = v_convert_f32_to_bf16_all_b(
                    (float128){wf.v1 * sc, wf.v2 * sc}, SW_RHNE, (bfloat128){0}, 1, 0);
                v_bf16_st_tnsr((int5){col_off, row_out, 0, 0, 0}, ple_emb, out_bf);
            }
        }
    }
}
