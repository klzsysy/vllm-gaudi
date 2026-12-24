#include <torch/library.h>
#include <ATen/ATen.h>
#include <hpu_custom_op_pt2.h>
#include "params.h"

// ---- 1. vllm_gdn_conv_silu ----
static habana::PartialOutputMetaDataVector meta_gdn_conv(const at::Stack& s) {
    auto x = s.at(0).toTensor();
    auto cs = s.at(1).toTensor();
    return {
        {at::kBFloat16, x.sizes().vec()},
        {at::kBFloat16, {x.size(0), cs.size(1), x.size(1)}},
    };
}
static std::shared_ptr<void> fill_gdn_conv(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmGdnConvParams);
    params->seq_len = static_cast<int32_t>(s.at(5).toInt());
    params->has_bias = static_cast<int32_t>(s.at(6).toInt());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_gdn_conv(
    const at::Tensor& x, const at::Tensor& conv_state, const at::Tensor& conv_w_t,
    const at::Tensor& conv_bias, const at::Tensor& load_indices,
    int64_t seq_len, int64_t has_bias) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_gdn_conv_silu");
    auto r = op.execute({x, conv_state, conv_w_t, conv_bias, load_indices, seq_len, has_bias});
    return {r[0], r[1]};
}

// ---- 2. vllm_gdn_rec_norm ----
static habana::PartialOutputMetaDataVector meta_gdn_rec_norm(const at::Stack& s) {
    auto st = s.at(0).toTensor();
    auto z = s.at(3).toTensor();
    return {
        {at::kFloat, {z.size(0), st.size(1), st.size(2), st.size(3)}},
        {at::kBFloat16, z.sizes().vec()},
    };
}
static std::shared_ptr<void> fill_gdn_rec_norm(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmGdnRecNormParams);
    params->seq_len = static_cast<int32_t>(s.at(8).toInt());
    params->kh = static_cast<int32_t>(s.at(9).toInt());
    params->vh = static_cast<int32_t>(s.at(10).toInt());
    params->v_hd = static_cast<int32_t>(s.at(11).toInt());
    params->eps = static_cast<float>(s.at(12).toDouble());
    params->gate_is_sigmoid = static_cast<int32_t>(s.at(13).toInt());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_gdn_rec_norm(
    const at::Tensor& ssm_state, const at::Tensor& mixed_qkv, const at::Tensor& ba, const at::Tensor& z,
    const at::Tensor& g_decay, const at::Tensor& dt_bias, const at::Tensor& gdn_nw, const at::Tensor& load_indices,
    int64_t seq_len, int64_t kh, int64_t vh, int64_t v_hd, double eps, int64_t gate_is_sigmoid) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_gdn_rec_norm");
    auto r = op.execute({ssm_state, mixed_qkv, ba, z, g_decay, dt_bias, gdn_nw, load_indices,
                         seq_len, kh, vh, v_hd, eps, gate_is_sigmoid});
    return {r[0], r[1]};
}

static habana::PartialOutputMetaDataVector meta_gdn_rec_norm_bf16(const at::Stack& s) {
    auto st = s.at(0).toTensor();
    auto z = s.at(3).toTensor();
    return {
        {at::kBFloat16, {z.size(0), st.size(1), st.size(2), st.size(3)}},
        {at::kBFloat16, z.sizes().vec()},
    };
}
static std::tuple<at::Tensor, at::Tensor> exec_gdn_rec_norm_bf16(
    const at::Tensor& ssm_state, const at::Tensor& mixed_qkv, const at::Tensor& ba, const at::Tensor& z,
    const at::Tensor& g_decay, const at::Tensor& dt_bias, const at::Tensor& gdn_nw, const at::Tensor& load_indices,
    int64_t seq_len, int64_t kh, int64_t vh, int64_t v_hd, double eps, int64_t gate_is_sigmoid) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_gdn_rec_norm_bf16");
    auto r = op.execute({ssm_state, mixed_qkv, ba, z, g_decay, dt_bias, gdn_nw, load_indices,
                         seq_len, kh, vh, v_hd, eps, gate_is_sigmoid});
    return {r[0], r[1]};
}

// ---- 3. vllm_hc_combine_rmsnorm ----
static habana::PartialOutputMetaDataVector meta_hc_combine_norm(const at::Stack& s) {
    auto h = s.at(0).toTensor();
    return {
        {at::kBFloat16, h.sizes().vec()},
        {at::kBFloat16, h.sizes().vec()},
    };
}
static std::shared_ptr<void> fill_hc_combine_norm(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmHcCombineNormParams);
    params->has_prev = static_cast<int32_t>(s.at(4).toInt());
    params->has_inj = static_cast<int32_t>(s.at(5).toInt());
    params->eps = static_cast<float>(s.at(6).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_hc_combine_norm(
    const at::Tensor& hyper_in, const at::Tensor& prev_out, const at::Tensor& prev_inj, const at::Tensor& w_p1,
    int64_t has_prev, int64_t has_inj, double eps) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_hc_combine_rmsnorm");
    auto r = op.execute({hyper_in, prev_out, prev_inj, w_p1, has_prev, has_inj, eps});
    return {r[0], r[1]};
}

// ---- 4. vllm_hc_gate_mix ----
static habana::PartialOutputMetaDataVector meta_hc_gate_mix(const at::Stack& s) {
    auto u = s.at(0).toTensor();
    return {{at::kBFloat16, {u.size(0), u.size(1) / 4}}};
}
static at::Tensor exec_hc_gate_mix(const at::Tensor& up_out, const at::Tensor& xn) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_hc_gate_mix");
    return op.execute({up_out, xn})[0];
}

// ---- 5. vllm_moe_silu_mul_quant ----
static habana::PartialOutputMetaDataVector meta_moe_silu_quant(const at::Stack& s) {
    auto gu = s.at(0).toTensor();
    return {
        {at::kFloat8_e4m3fn, {gu.size(0), gu.size(1) / 2}},
        {at::kFloat, {gu.size(0), 1}},
    };
}
static std::shared_ptr<void> fill_moe_silu_quant(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmMoeSiluQuantParams);
    params->fp8_max = static_cast<float>(s.at(1).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_moe_silu_quant(const at::Tensor& gate_up, double fp8_max) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_moe_silu_mul_quant");
    auto r = op.execute({gate_up, fp8_max});
    return {r[0], r[1]};
}

// ---- 6. vllm_moe_router_topk8 ----
static habana::PartialOutputMetaDataVector meta_moe_router_topk(const at::Stack& s) {
    auto lg = s.at(0).toTensor();
    int64_t k = s.at(1).toInt();
    return {
        {at::kFloat, {lg.size(0), k}},
        {at::kInt, {lg.size(0), k}},
    };
}
static std::shared_ptr<void> fill_moe_router_topk(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmMoeRouterTopkParams);
    params->topk = static_cast<int32_t>(s.at(1).toInt());
    params->renormalize = static_cast<int32_t>(s.at(2).toInt());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_moe_router_topk(
    const at::Tensor& logits, int64_t topk, int64_t renormalize) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_moe_router_topk");
    auto r = op.execute({logits, topk, renormalize});
    return {r[0], r[1]};
}

// ---- 7. vllm_qk_norm_rope ----
static habana::PartialOutputMetaDataVector meta_qk_norm_rope(const at::Stack& s) {
    auto qkv = s.at(0).toTensor();
    int64_t nh = s.at(4).toInt();
    int64_t nkh = s.at(5).toInt();
    int64_t rows = qkv.size(0);
    return {
        {at::kBFloat16, {rows, nh, 256}},
        {at::kBFloat16, {rows, nkh, 256}},
        {at::kBFloat16, {rows, nh, 256}},
    };
}
static std::shared_ptr<void> fill_qk_norm_rope(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmQkNormRopeParams);
    params->num_heads = static_cast<int32_t>(s.at(4).toInt());
    params->num_kv_heads = static_cast<int32_t>(s.at(5).toInt());
    params->add_one = static_cast<int32_t>(s.at(6).toInt());
    params->eps = static_cast<float>(s.at(7).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor> exec_qk_norm_rope(
    const at::Tensor& qkv, const at::Tensor& qn_w, const at::Tensor& kn_w, const at::Tensor& cs,
    int64_t num_heads, int64_t num_kv_heads, int64_t add_one, double eps) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_qk_norm_rope");
    auto r = op.execute({qkv, qn_w, kn_w, cs, num_heads, num_kv_heads, add_one, eps});
    return {r[0], r[1], r[2]};
}

// ---- 8. vllm_quant_fp8 ----
static habana::PartialOutputMetaDataVector meta_quant_fp8(const at::Stack& s) {
    auto x = s.at(0).toTensor();
    return {
        {at::kFloat8_e4m3fn, x.sizes().vec()},
        {at::kFloat, {x.size(0), 1}},
    };
}
static std::shared_ptr<void> fill_quant_fp8(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmQuantFp8Params);
    params->fp8_max = static_cast<float>(s.at(1).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_quant_fp8(const at::Tensor& x, double fp8_max) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_quant_fp8");
    auto r = op.execute({x, fp8_max});
    return {r[0], r[1]};
}

// ---- 9. vllm_moe_fp8_w13_silu ----
static habana::PartialOutputMetaDataVector meta_moe_fp8_w13(const at::Stack& s) {
    auto x = s.at(0).toTensor();
    auto w13 = s.at(2).toTensor();
    auto tids = s.at(4).toTensor();
    int64_t tokens = x.size(0);
    int64_t topk = tids.size(1);
    int64_t inter_dim = w13.size(1) / 2;
    return {
        {at::kFloat8_e4m3fn, {tokens, topk, inter_dim}},
        {at::kFloat, {tokens, topk, 1}},
    };
}
static std::shared_ptr<void> fill_moe_fp8_w13(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmMoeFp8W13Params);
    params->fp8_max = static_cast<float>(s.at(5).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_moe_fp8_w13(
    const at::Tensor& x_fp8, const at::Tensor& x_scale, const at::Tensor& w13_fp8,
    const at::Tensor& w13_scale, const at::Tensor& topk_ids, double fp8_max) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_moe_fp8_w13_silu");
    auto r = op.execute({x_fp8, x_scale, w13_fp8, w13_scale, topk_ids, fp8_max});
    return {r[0], r[1]};
}

// ---- 10. vllm_moe_fp8_w2_reduce ----
static habana::PartialOutputMetaDataVector meta_moe_fp8_w2(const at::Stack& s) {
    auto act = s.at(0).toTensor();
    auto w2 = s.at(2).toTensor();
    return {{at::kBFloat16, {act.size(0), w2.size(1)}}};
}
static at::Tensor exec_moe_fp8_w2(
    const at::Tensor& act_fp8, const at::Tensor& act_scale, const at::Tensor& w2_fp8,
    const at::Tensor& w2_scale, const at::Tensor& topk_ids, const at::Tensor& topk_weights) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_moe_fp8_w2_reduce");
    return op.execute({act_fp8, act_scale, w2_fp8, w2_scale, topk_ids, topk_weights})[0];
}

// ---- 11. vllm_qsa_compress ----
static habana::PartialOutputMetaDataVector meta_qsa_compress(const at::Stack& s) {
    auto rk = s.at(0).toTensor(); // [B, S, 128]
    int64_t bsz = rk.size(0);
    int64_t seq_len = rk.size(1);
    return {
        {at::kBFloat16, {bsz, 32, 128}},
        {at::kInt, {bsz}},
        {at::kBFloat16, {bsz, seq_len, 4, 128}},
        {at::kInt, {bsz, seq_len, 4, 3}},
    };
}
static std::shared_ptr<void> fill_qsa_compress(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmQsaCompressParams);
    params->mrope_sec_h = static_cast<int32_t>(s.at(10).toInt());
    params->mrope_sec_w = static_cast<int32_t>(s.at(11).toInt());
    params->eps = static_cast<float>(s.at(12).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> exec_qsa_compress(
    const at::Tensor& raw_k, const at::Tensor& logical_pos, const at::Tensor& mrope_pos,
    const at::Tensor& qsa_bt, const at::Tensor& load_slots, const at::Tensor& raw_ring,
    const at::Tensor& pos_ring, const at::Tensor& k_norm_w, const at::Tensor& cos_sin_cache,
    const at::Tensor& comp_cache, int64_t mrope_sec_h, int64_t mrope_sec_w, double eps) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_qsa_compress");
    auto r = op.execute({raw_k, logical_pos, mrope_pos, qsa_bt, load_slots, raw_ring, pos_ring,
                         k_norm_w, cos_sin_cache, comp_cache, mrope_sec_h, mrope_sec_w, eps});
    return {r[0], r[1], r[2], r[3]};
}

// ---- 12. vllm_qsa_idx_s1 (score phase) & vllm_qsa_idx_s1r (chunk radix phase) ----
static habana::PartialOutputMetaDataVector meta_qsa_idx_s1(const at::Stack& s) {
    auto q = s.at(0).toTensor();   // [B, L, 4, 128]
    auto bt = s.at(2).toTensor();  // [B, max_blks]
    int64_t bsz = q.size(0);
    int64_t seq_len = q.size(1);
    int64_t max_blks = bt.size(1);
    return {
        {at::kFloat, {bsz, seq_len, max_blks * 32}},
    };
}
static std::shared_ptr<void> fill_qsa_idx_s1(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmQsaIdxS1Params);
    params->num_chunks = static_cast<int32_t>(s.at(4).toInt());
    return params;
}
static at::Tensor exec_qsa_idx_s1(
    const at::Tensor& q_idx, const at::Tensor& comp_packed, const at::Tensor& bt,
    const at::Tensor& vis_groups, int64_t num_chunks) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_qsa_idx_s1");
    return op.execute({q_idx, comp_packed, bt, vis_groups, num_chunks})[0];
}

static habana::PartialOutputMetaDataVector meta_qsa_idx_s1r(const at::Stack& s) {
    auto sc = s.at(0).toTensor();  // [B, L, max_blks * 32]
    int64_t nchunks = s.at(2).toInt();
    int64_t bsz = sc.size(0);
    int64_t seq_len = sc.size(1);
    return {
        {at::kFloat, {bsz, seq_len, nchunks, 512}},
        {at::kInt, {bsz, seq_len, nchunks, 512}},
    };
}
static std::shared_ptr<void> fill_qsa_idx_s1r(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmQsaIdxS1Params);
    params->num_chunks = static_cast<int32_t>(s.at(2).toInt());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_qsa_idx_s1r(
    const at::Tensor& scratch_scores, const at::Tensor& vis_groups, int64_t num_chunks) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_qsa_idx_s1r");
    auto r = op.execute({scratch_scores, vis_groups, num_chunks});
    return {r[0], r[1]};
}

// ---- 13. vllm_qsa_idx_s2 ----
static habana::PartialOutputMetaDataVector meta_qsa_idx_s2(const at::Stack& s) {
    auto cs = s.at(0).toTensor(); // [B, L, total_cand]
    return {{at::kInt, {cs.size(0), cs.size(1), 512}}};
}
static at::Tensor exec_qsa_idx_s2(
    const at::Tensor& cand_scores, const at::Tensor& cand_gids, const at::Tensor& vis_groups) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_qsa_idx_s2");
    return op.execute({cand_scores, cand_gids, vis_groups})[0];
}

// ---- 14. vllm_ple_lookup_fp8 ----
static habana::PartialOutputMetaDataVector meta_ple_lookup_fp8(const at::Stack& s) {
    auto toks = s.at(0).toTensor(); // [B, L]
    auto sz = s.at(8).toTensor();   // [ngram_heads]
    int64_t per_tok_hist = s.at(15).toInt();
    int64_t bsz = toks.size(0);
    int64_t seq_len = toks.size(1);
    int64_t nheads = sz.size(0);
    return {
        {at::kBFloat16, {bsz * seq_len, nheads * 128}},
        {at::kInt, {per_tok_hist ? (bsz * seq_len) : bsz, 2}},
    };
}
static std::shared_ptr<void> fill_ple_lookup_fp8(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmPleLookupFp8Params);
    params->shard_size = static_cast<int32_t>(s.at(11).toInt());
    params->shard_recip = static_cast<int32_t>(s.at(12).toInt());
    params->heads_per_ngram = static_cast<int32_t>(s.at(13).toInt());
    params->eos_token_id = static_cast<int32_t>(s.at(14).toInt());
    params->per_tok_hist = static_cast<int32_t>(s.at(15).toInt());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_ple_lookup_fp8(
    const at::Tensor& token_ids, const at::Tensor& history, const at::Tensor& load_slots,
    const at::Tensor& has_init, const at::Tensor& actual_lens, const at::Tensor& hbm_weight,
    const at::Tensor& shard_scales, const at::Tensor& mult_u32, const at::Tensor& sizes_i32,
    const at::Tensor& recips_u32, const at::Tensor& offsets_i32,
    int64_t shard_size, int64_t shard_recip, int64_t heads_per_ngram,
    int64_t eos_token_id, int64_t per_tok_hist) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_ple_lookup_fp8");
    auto r = op.execute({token_ids, history, load_slots, has_init, actual_lens, hbm_weight,
                         shard_scales, mult_u32, sizes_i32, recips_u32, offsets_i32,
                         shard_size, shard_recip, heads_per_ngram, eos_token_id, per_tok_hist});
    return {r[0], r[1]};
}

// ---- 15. vllm_ple_dilated_conv_silu ----
static habana::PartialOutputMetaDataVector meta_ple_dilated_conv(const at::Stack& s) {
    auto x = s.at(0).toTensor();
    return {
        {at::kBFloat16, x.sizes().vec()},
        {at::kBFloat16, {x.size(0), 9, x.size(1)}},
    };
}
static std::shared_ptr<void> fill_ple_dilated_conv(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmPleDilatedConvParams);
    params->seq_len = static_cast<int32_t>(s.at(4).toInt());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_ple_dilated_conv(
    const at::Tensor& x, const at::Tensor& conv_state, const at::Tensor& conv_w_t,
    const at::Tensor& load_indices, int64_t seq_len) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_ple_dilated_conv_silu");
    auto r = op.execute({x, conv_state, conv_w_t, load_indices, seq_len});
    return {r[0], r[1]};
}

// ---- 16. vllm_qsa_prefill_score_topk ----
static habana::PartialOutputMetaDataVector meta_qsa_prefill_topk(const at::Stack& s) {
    auto lg = s.at(0).toTensor(); // [B, L, 4, n_grps]
    int64_t bsz = lg.size(0);
    int64_t seq_len = lg.size(1);
    return {
        {at::kFloat, {bsz, seq_len, 512}},
        {at::kInt, {bsz, seq_len, 512}},
    };
}
static std::shared_ptr<void> fill_qsa_prefill_topk(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmQsaPrefillTopkParams);
    params->has_prev = static_cast<int32_t>(s.at(5).toInt());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_qsa_prefill_topk(
    const at::Tensor& logits, const at::Tensor& vis_groups, const at::Tensor& g_start_t,
    const at::Tensor& prev_scores, const at::Tensor& prev_gids, int64_t has_prev) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_qsa_prefill_topk");
    auto r = op.execute({logits, vis_groups, g_start_t, prev_scores, prev_gids, has_prev});
    return {r[0], r[1]};
}

// ---- 17. vllm_moe_bin_pack ----
static habana::PartialOutputMetaDataVector meta_moe_bin_pack(const at::Stack& s) {
    auto topk_flat = s.at(0).toTensor();
    int64_t tile_sz = s.at(6).toInt();
    int64_t m_tiles = s.at(7).toInt();
    return {
        {at::kInt, {m_tiles * tile_sz}},
        {at::kInt, {topk_flat.size(0)}},
    };
}
static std::shared_ptr<void> fill_moe_bin_pack(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmMoeBinPackParams);
    params->slice_len = static_cast<int32_t>(s.at(5).toInt());
    params->tile_sz = static_cast<int32_t>(s.at(6).toInt());
    params->m_tiles = static_cast<int32_t>(s.at(7).toInt());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_moe_bin_pack(
    const at::Tensor& topk_flat, const at::Tensor& worker_starts,
    const at::Tensor& counts, const at::Tensor& tile_starts,
    const at::Tensor& tiles_per_e, int64_t slice_len, int64_t tile_sz, int64_t m_tiles) {
    TORCH_CHECK(
        topk_flat.scalar_type() == at::kInt &&
        worker_starts.scalar_type() == at::kInt &&
        counts.scalar_type() == at::kInt &&
        tile_starts.scalar_type() == at::kInt &&
        tiles_per_e.scalar_type() == at::kInt,
        "vllm_qwen4_moe_bin_pack expects int32 tensors");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_moe_bin_pack");
    auto r = op.execute({topk_flat, worker_starts, counts, tile_starts, tiles_per_e,
                         slice_len, tile_sz, m_tiles});
    return {r[0], r[1]};
}

// ---- 18. vllm_moe_unpermute_reduce ----
static habana::PartialOutputMetaDataVector meta_moe_unpermute_reduce(const at::Stack& s) {
    auto orig_slot = s.at(1).toTensor(); // [T, K]
    auto e_out = s.at(0).toTensor();     // [EC, H]
    return {{at::kBFloat16, {orig_slot.size(0), e_out.size(1)}}};
}
static std::shared_ptr<void> fill_moe_unpermute_reduce(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmMoeUnpermuteReduceParams);
    params->fp8_max = static_cast<float>(s.at(10).toDouble());
    return params;
}
static at::Tensor exec_moe_unpermute_reduce(
    const at::Tensor& e_out, const at::Tensor& orig_slot, const at::Tensor& topk_ids,
    const at::Tensor& topk_weights, const at::Tensor& x_fp8, const at::Tensor& x_scale,
    const at::Tensor& w13_fp8, const at::Tensor& w13_scale,
    const at::Tensor& w2_fp8, const at::Tensor& w2_scale, double fp8_max) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_moe_unpermute_reduce");
    return op.execute({e_out, orig_slot, topk_ids, topk_weights, x_fp8, x_scale,
                       w13_fp8, w13_scale, w2_fp8, w2_scale, fp8_max})[0];
}

// ---- 20. vllm_qsa_prefill_topk_summed ----
static habana::PartialOutputMetaDataVector meta_qsa_prefill_topk_summed(const at::Stack& s) {
    auto summed = s.at(0).toTensor(); // [B, L, n_grps]
    return {
        {at::kFloat, {summed.size(0), summed.size(1), 512}},
        {at::kInt, {summed.size(0), summed.size(1), 512}},
    };
}
static std::shared_ptr<void> fill_qsa_prefill_topk_summed(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmQsaPrefillTopkParams);
    params->has_prev = static_cast<int32_t>(s.at(7).toInt());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_qsa_prefill_topk_summed(
    const at::Tensor& summed, const at::Tensor& vis_groups, const at::Tensor& g_start_t,
    const at::Tensor& prev_scores, const at::Tensor& prev_gids,
    const at::Tensor& vec_mask, const at::Tensor& row_bounds, int64_t has_prev) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_qsa_prefill_topk_summed");
    auto r = op.execute({summed, vis_groups, g_start_t, prev_scores, prev_gids, vec_mask, row_bounds, has_prev});
    return {r[0], r[1]};
}

// ---- 21. vllm_vocab_topk_bf16 ----
static habana::PartialOutputMetaDataVector meta_vocab_topk_bf16(const at::Stack& s) {
    auto row_indices = s.at(1).toTensor(); // [R]
    int64_t k_cap = s.at(2).toInt();
    return {
        {at::kFloat, {row_indices.size(0), k_cap}},
        {at::kInt, {row_indices.size(0), k_cap}},
    };
}
static std::shared_ptr<void> fill_vocab_topk_bf16(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmVocabTopkParams);
    params->k_cap = static_cast<int32_t>(s.at(2).toInt());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_vocab_topk_bf16(
    const at::Tensor& logits, const at::Tensor& row_indices, int64_t k_cap) {
    TORCH_CHECK(row_indices.scalar_type() == at::kInt, "vllm_qwen4_vocab_topk_bf16 expects int32 row_indices");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_vocab_topk_bf16");
    auto r = op.execute({logits, row_indices, k_cap});
    return {r[0], r[1]};
}

// ---- 22. vllm_qsa_tile_union_pack ----
static habana::PartialOutputMetaDataVector meta_qsa_tile_union_pack(const at::Stack& s) {
    auto sp = s.at(0).toTensor(); // [nt, N] int32
    int64_t nt = sp.size(0);
    int64_t u_cap = s.at(2).toInt();
    return {
        {at::kInt, {nt * u_cap}},
        {at::kInt, {nt * u_cap}},
    };
}
static std::shared_ptr<void> fill_qsa_tile_union_pack(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmQsaTileUnionPackParams);
    params->t_q = static_cast<int32_t>(s.at(1).toInt());
    params->u_cap = static_cast<int32_t>(s.at(2).toInt());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_qsa_tile_union_pack(
    const at::Tensor& s_packed, int64_t t_q, int64_t u_cap) {
    TORCH_CHECK(s_packed.scalar_type() == at::kInt, "vllm_qwen4_qsa_tile_union_pack expects int32 s_packed");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_qsa_tile_union_pack");
    auto r = op.execute({s_packed, t_q, u_cap});
    return {r[0], r[1]};
}

// ---- 23. vllm_qsa_mask_unpack ----
static habana::PartialOutputMetaDataVector meta_qsa_mask_unpack(const at::Stack& s) {
    auto um = s.at(0).toTensor(); // [nt, u_cap] int32
    int64_t nt = um.size(0);
    int64_t u_cap = um.size(1);
    int64_t t_q = s.at(1).toInt();
    return {
        {at::kByte, {nt, t_q, u_cap}},
    };
}
static std::shared_ptr<void> fill_qsa_mask_unpack(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmQsaMaskUnpackParams);
    params->t_q = static_cast<int32_t>(s.at(1).toInt());
    return params;
}
static at::Tensor exec_qsa_mask_unpack(const at::Tensor& u_masks_u32, int64_t t_q) {
    TORCH_CHECK(u_masks_u32.scalar_type() == at::kInt, "vllm_qwen4_qsa_mask_unpack expects int32 u_masks_u32");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_qsa_mask_unpack");
    auto r = op.execute({u_masks_u32, t_q});
    return r[0];
}

// ---- 24. vllm_moe_plan256 ----
static habana::PartialOutputMetaDataVector meta_moe_plan256(const at::Stack& s) {
    auto tids = s.at(0).toTensor(); // [T, K]
    int64_t tokens = tids.size(0);
    int64_t topk = tids.size(1);
    int64_t n_halves = s.at(2).toInt();
    int64_t n_chunks = s.at(3).toInt();
    int64_t total_tk = tokens * topk;
    int64_t max_u = std::min<int64_t>(256, std::max<int64_t>(8, total_tk));
    int64_t max_m = std::min<int64_t>(128, std::max<int64_t>(16, tokens));
    int64_t max_groups = std::min<int64_t>(total_tk, (total_tk / 2) + max_u);
    int64_t max_q1 = std::max<int64_t>(8, (max_groups * n_halves + 23) / 24 + 8);
    int64_t q2a = (max_groups * ((n_chunks + 7) / 8) + 23) / 24 + 16;
    int64_t q2b = (64 * n_chunks + 23) / 24 + 8;
    int64_t max_q2 = std::max<int64_t>(16, std::max<int64_t>(q2a, q2b));
    return {
        {at::kInt, {max_u + 1}},
        {at::kInt, {max_u, max_m}},
        {at::kInt, {24, max_q1 + 1}},
        {at::kInt, {24, max_q2 + 1}},
    };
}
static std::shared_ptr<void> fill_moe_plan256(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmMoePlan256Params);
    params->num_experts = static_cast<int32_t>(s.at(1).toInt());
    params->n_halves = static_cast<int32_t>(s.at(2).toInt());
    params->n_chunks = static_cast<int32_t>(s.at(3).toInt());
    return params;
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> exec_moe_plan256(
    const at::Tensor& topk_ids, int64_t num_experts, int64_t n_halves, int64_t n_chunks) {
    TORCH_CHECK(topk_ids.scalar_type() == at::kInt, "vllm_qwen4_moe_plan256 expects int32 topk_ids");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_moe_plan256");
    auto r = op.execute({topk_ids, num_experts, n_halves, n_chunks});
    return {r[0], r[1], r[2], r[3]};
}

// ---- 25. vllm_moe_fp8_w13_trans ----
static habana::PartialOutputMetaDataVector meta_moe_fp8_w13_trans(const at::Stack& s) {
    auto x = s.at(0).toTensor();     // [T, H]
    auto w13_t = s.at(2).toTensor(); // [E, H, 2*I]
    int64_t tokens = x.size(0);
    int64_t topk = s.at(7).toInt();
    int64_t inter_dim = w13_t.size(2) / 2;
    return {
        {at::kFloat8_e4m3fn, {tokens, topk, inter_dim}},
        {at::kFloat, {tokens, topk, inter_dim / 256}},
    };
}
static std::shared_ptr<void> fill_moe_fp8_w13_trans(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VllmMoeFp8W13TransParams);
    params->topk = static_cast<int32_t>(s.at(7).toInt());
    params->fp8_max = static_cast<float>(s.at(8).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_moe_fp8_w13_trans(
    const at::Tensor& x_fp8, const at::Tensor& x_scale, const at::Tensor& w13_fp8_t,
    const at::Tensor& w13_scale, const at::Tensor& u_exp, const at::Tensor& u_tok,
    const at::Tensor& w13_q, int64_t topk, double fp8_max) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_moe_fp8_w13_trans");
    auto r = op.execute({x_fp8, x_scale, w13_fp8_t, w13_scale, u_exp, u_tok, w13_q, topk, fp8_max});
    return {r[0], r[1]};
}

// ---- 26. vllm_moe_fp8_w2_trans ----
static habana::PartialOutputMetaDataVector meta_moe_fp8_w2_trans(const at::Stack& s) {
    auto act = s.at(0).toTensor();  // [T, K, I]
    auto w2_t = s.at(2).toTensor(); // [E, I, H]
    return {{at::kBFloat16, {act.size(0), act.size(1), w2_t.size(2)}}};
}
static at::Tensor exec_moe_fp8_w2_trans(
    const at::Tensor& act_fp8, const at::Tensor& act_scale, const at::Tensor& w2_fp8_t,
    const at::Tensor& w2_scale, const at::Tensor& topk_weights, const at::Tensor& u_exp,
    const at::Tensor& u_tok, const at::Tensor& w2_q) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_moe_fp8_w2_trans");
    return op.execute({act_fp8, act_scale, w2_fp8_t, w2_scale, topk_weights, u_exp, u_tok, w2_q})[0];
}

// ---- 27. vllm_moe_sum_k_bf16 ----
static habana::PartialOutputMetaDataVector meta_moe_sum_k(const at::Stack& s) {
    auto ys = s.at(0).toTensor(); // [T, K, H]
    return {{at::kBFloat16, {ys.size(0), ys.size(2)}}};
}
static at::Tensor exec_moe_sum_k(const at::Tensor& ys) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::vllm_qwen4_moe_sum_k");
    return op.execute({ys})[0];
}

TORCH_LIBRARY_FRAGMENT(custom_op, lib) {
    lib.def("vllm_qwen4_gdn_conv_silu(Tensor x, Tensor conv_state, Tensor conv_w_t, Tensor conv_bias, Tensor load_indices, int seq_len, int has_bias) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_gdn_conv_silu", "vllm_qwen4_gdn_conv_bf16", meta_gdn_conv, fill_gdn_conv);

    lib.def("vllm_qwen4_gdn_rec_norm(Tensor ssm_state, Tensor mixed_qkv, Tensor ba, Tensor z, Tensor g_decay, Tensor dt_bias, Tensor gdn_nw, Tensor load_indices, int seq_len, int kh, int vh, int v_hd, float eps, int gate_is_sigmoid) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_gdn_rec_norm", "vllm_qwen4_gdn_rec_norm_f32", meta_gdn_rec_norm, fill_gdn_rec_norm);

    lib.def("vllm_qwen4_gdn_rec_norm_bf16(Tensor ssm_state, Tensor mixed_qkv, Tensor ba, Tensor z, Tensor g_decay, Tensor dt_bias, Tensor gdn_nw, Tensor load_indices, int seq_len, int kh, int vh, int v_hd, float eps, int gate_is_sigmoid) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_gdn_rec_norm_bf16", "vllm_qwen4_gdn_rec_norm_bf16", meta_gdn_rec_norm_bf16, fill_gdn_rec_norm);

    lib.def("vllm_qwen4_hc_combine_rmsnorm(Tensor hyper_in, Tensor prev_out, Tensor prev_inj, Tensor w_p1, int has_prev, int has_inj, float eps) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_hc_combine_rmsnorm", "vllm_qwen4_hc_combine_norm_bf16", meta_hc_combine_norm, fill_hc_combine_norm);

    lib.def("vllm_qwen4_hc_gate_mix(Tensor up_out, Tensor xn) -> Tensor");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_hc_gate_mix", "vllm_qwen4_hc_gate_mix_bf16", meta_hc_gate_mix, nullptr);

    lib.def("vllm_qwen4_moe_silu_mul_quant(Tensor gate_up, float fp8_max) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_moe_silu_mul_quant", "vllm_qwen4_moe_silu_quant_fp8", meta_moe_silu_quant, fill_moe_silu_quant);

    lib.def("vllm_qwen4_moe_router_topk(Tensor logits, int topk, int renormalize) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_moe_router_topk", "vllm_qwen4_moe_router_topk_f32", meta_moe_router_topk, fill_moe_router_topk);

    lib.def("vllm_qwen4_qk_norm_rope(Tensor qkv, Tensor qn_w, Tensor kn_w, Tensor cs, int num_heads, int num_kv_heads, int add_one, float eps) -> (Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_qk_norm_rope", "vllm_qwen4_qk_norm_rope_bf16", meta_qk_norm_rope, fill_qk_norm_rope);

    lib.def("vllm_qwen4_quant_fp8(Tensor x, float fp8_max) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_quant_fp8", "vllm_qwen4_quant_fp8", meta_quant_fp8, fill_quant_fp8);

    lib.def("vllm_qwen4_moe_fp8_w13_silu(Tensor x_fp8, Tensor x_scale, Tensor w13_fp8, Tensor w13_scale, Tensor topk_ids, float fp8_max) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_moe_fp8_w13_silu", "vllm_qwen4_moe_fp8_w13_silu", meta_moe_fp8_w13, fill_moe_fp8_w13);

    lib.def("vllm_qwen4_moe_fp8_w2_reduce(Tensor act_fp8, Tensor act_scale, Tensor w2_fp8, Tensor w2_scale, Tensor topk_ids, Tensor topk_weights) -> Tensor");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_moe_fp8_w2_reduce", "vllm_qwen4_moe_fp8_w2_reduce", meta_moe_fp8_w2, nullptr);

    lib.def("vllm_qwen4_qsa_compress(Tensor raw_k, Tensor logical_pos, Tensor mrope_pos, Tensor qsa_bt, Tensor load_slots, Tensor raw_ring, Tensor pos_ring, Tensor k_norm_w, Tensor cos_sin_cache, Tensor comp_cache, int mrope_sec_h, int mrope_sec_w, float eps) -> (Tensor, Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_qsa_compress", "vllm_qwen4_qsa_compress_bf16", meta_qsa_compress, fill_qsa_compress);

    lib.def("vllm_qwen4_qsa_idx_s1(Tensor q_idx, Tensor comp_packed, Tensor bt, Tensor vis_groups, int num_chunks) -> Tensor");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_qsa_idx_s1", "vllm_qwen4_qsa_idx_s1_bf16", meta_qsa_idx_s1, fill_qsa_idx_s1);

    lib.def("vllm_qwen4_qsa_idx_s1r(Tensor scratch_scores, Tensor vis_groups, int num_chunks) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_qsa_idx_s1r", "vllm_qwen4_qsa_idx_s1r_f32", meta_qsa_idx_s1r, fill_qsa_idx_s1r);

    lib.def("vllm_qwen4_qsa_idx_s2(Tensor cand_scores, Tensor cand_gids, Tensor vis_groups) -> Tensor");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_qsa_idx_s2", "vllm_qwen4_qsa_idx_s2_f32", meta_qsa_idx_s2, nullptr);

    lib.def("vllm_qwen4_ple_lookup_fp8(Tensor token_ids, Tensor history, Tensor load_slots, Tensor has_init, Tensor actual_lens, Tensor hbm_weight, Tensor shard_scales, Tensor mult_u32, Tensor sizes_i32, Tensor recips_u32, Tensor offsets_i32, int shard_size, int shard_recip, int heads_per_ngram, int eos_token_id, int per_tok_hist) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_ple_lookup_fp8", "vllm_qwen4_ple_lookup_fp8", meta_ple_lookup_fp8, fill_ple_lookup_fp8);

    lib.def("vllm_qwen4_ple_dilated_conv_silu(Tensor x, Tensor conv_state, Tensor conv_w_t, Tensor load_indices, int seq_len) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_ple_dilated_conv_silu", "vllm_qwen4_ple_dilated_conv_bf16", meta_ple_dilated_conv, fill_ple_dilated_conv);

    lib.def("vllm_qwen4_qsa_prefill_topk(Tensor logits, Tensor vis_groups, Tensor g_start_t, Tensor prev_scores, Tensor prev_gids, int has_prev) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_qsa_prefill_topk", "vllm_qwen4_qsa_prefill_topk_bf16", meta_qsa_prefill_topk, fill_qsa_prefill_topk);

    lib.def("vllm_qwen4_moe_bin_pack(Tensor topk_flat, Tensor worker_starts, Tensor counts, Tensor tile_starts, Tensor tiles_per_e, int slice_len, int tile_sz, int m_tiles) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_moe_bin_pack", "vllm_qwen4_moe_bin_pack_i32", meta_moe_bin_pack, fill_moe_bin_pack);

    lib.def("vllm_qwen4_moe_unpermute_reduce(Tensor e_out, Tensor orig_slot, Tensor topk_ids, Tensor topk_weights, Tensor x_fp8, Tensor x_scale, Tensor w13_fp8, Tensor w13_scale, Tensor w2_fp8, Tensor w2_scale, float fp8_max) -> Tensor");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_moe_unpermute_reduce", "vllm_qwen4_moe_unpermute_reduce_bf16", meta_moe_unpermute_reduce, fill_moe_unpermute_reduce);

    lib.def("vllm_qwen4_qsa_prefill_topk_summed(Tensor summed, Tensor vis_groups, Tensor g_start_t, Tensor prev_scores, Tensor prev_gids, Tensor vec_mask, Tensor row_bounds, int has_prev) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_qsa_prefill_topk_summed", "vllm_qwen4_qsa_prefill_topk_summed_bf16", meta_qsa_prefill_topk_summed, fill_qsa_prefill_topk_summed);

    lib.def("vllm_qwen4_vocab_topk_bf16(Tensor logits, Tensor row_indices, int k_cap) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_vocab_topk_bf16", "vllm_qwen4_vocab_topk_bf16", meta_vocab_topk_bf16, fill_vocab_topk_bf16);

    lib.def("vllm_qwen4_qsa_tile_union_pack(Tensor s_packed, int t_q, int u_cap) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_qsa_tile_union_pack", "vllm_qwen4_qsa_tile_union_pack_i32", meta_qsa_tile_union_pack, fill_qsa_tile_union_pack);

    lib.def("vllm_qwen4_qsa_mask_unpack(Tensor u_masks_u32, int t_q) -> Tensor");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_qsa_mask_unpack", "vllm_qwen4_qsa_mask_unpack_u8", meta_qsa_mask_unpack, fill_qsa_mask_unpack);

    lib.def("vllm_qwen4_moe_plan256(Tensor topk_ids, int num_experts, int n_halves, int n_chunks) -> (Tensor, Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_moe_plan256", "vllm_qwen4_moe_plan256_i32", meta_moe_plan256, fill_moe_plan256);

    lib.def("vllm_qwen4_moe_fp8_w13_trans(Tensor x_fp8, Tensor x_scale, Tensor w13_fp8_t, Tensor w13_scale, Tensor u_exp, Tensor u_tok, Tensor w13_q, int topk, float fp8_max) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_moe_fp8_w13_trans", "vllm_qwen4_moe_fp8_w13_trans", meta_moe_fp8_w13_trans, fill_moe_fp8_w13_trans);

    lib.def("vllm_qwen4_moe_fp8_w2_trans(Tensor act_fp8, Tensor act_scale, Tensor w2_fp8_t, Tensor w2_scale, Tensor topk_weights, Tensor u_exp, Tensor u_tok, Tensor w2_q) -> Tensor");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_moe_fp8_w2_trans", "vllm_qwen4_moe_fp8_w2_trans", meta_moe_fp8_w2_trans, nullptr);

    lib.def("vllm_qwen4_moe_sum_k(Tensor ys) -> Tensor");
    habana::custom_op::registerUserCustomOp("custom_op::vllm_qwen4_moe_sum_k", "vllm_qwen4_moe_sum_k_bf16", meta_moe_sum_k, nullptr);
}

TORCH_LIBRARY_IMPL(custom_op, HPU, lib) {
    lib.impl("vllm_qwen4_gdn_conv_silu", exec_gdn_conv);
    lib.impl("vllm_qwen4_gdn_rec_norm", exec_gdn_rec_norm);
    lib.impl("vllm_qwen4_gdn_rec_norm_bf16", exec_gdn_rec_norm_bf16);
    lib.impl("vllm_qwen4_hc_combine_rmsnorm", exec_hc_combine_norm);
    lib.impl("vllm_qwen4_hc_gate_mix", exec_hc_gate_mix);
    lib.impl("vllm_qwen4_moe_silu_mul_quant", exec_moe_silu_quant);
    lib.impl("vllm_qwen4_moe_router_topk", exec_moe_router_topk);
    lib.impl("vllm_qwen4_qk_norm_rope", exec_qk_norm_rope);
    lib.impl("vllm_qwen4_quant_fp8", exec_quant_fp8);
    lib.impl("vllm_qwen4_moe_fp8_w13_silu", exec_moe_fp8_w13);
    lib.impl("vllm_qwen4_moe_fp8_w2_reduce", exec_moe_fp8_w2);
    lib.impl("vllm_qwen4_qsa_compress", exec_qsa_compress);
    lib.impl("vllm_qwen4_qsa_idx_s1", exec_qsa_idx_s1);
    lib.impl("vllm_qwen4_qsa_idx_s1r", exec_qsa_idx_s1r);
    lib.impl("vllm_qwen4_qsa_idx_s2", exec_qsa_idx_s2);
    lib.impl("vllm_qwen4_ple_lookup_fp8", exec_ple_lookup_fp8);
    lib.impl("vllm_qwen4_ple_dilated_conv_silu", exec_ple_dilated_conv);
    lib.impl("vllm_qwen4_qsa_prefill_topk", exec_qsa_prefill_topk);
    lib.impl("vllm_qwen4_moe_bin_pack", exec_moe_bin_pack);
    lib.impl("vllm_qwen4_moe_unpermute_reduce", exec_moe_unpermute_reduce);
    lib.impl("vllm_qwen4_qsa_prefill_topk_summed", exec_qsa_prefill_topk_summed);
    lib.impl("vllm_qwen4_vocab_topk_bf16", exec_vocab_topk_bf16);
    lib.impl("vllm_qwen4_qsa_tile_union_pack", exec_qsa_tile_union_pack);
    lib.impl("vllm_qwen4_qsa_mask_unpack", exec_qsa_mask_unpack);
    lib.impl("vllm_qwen4_moe_plan256", exec_moe_plan256);
    lib.impl("vllm_qwen4_moe_fp8_w13_trans", exec_moe_fp8_w13_trans);
    lib.impl("vllm_qwen4_moe_fp8_w2_trans", exec_moe_fp8_w2_trans);
    lib.impl("vllm_qwen4_moe_sum_k", exec_moe_sum_k);
}
