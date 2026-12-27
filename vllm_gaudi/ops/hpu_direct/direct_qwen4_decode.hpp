// SPDX-License-Identifier: Apache-2.0
// Direct 3-Engine (5xEDMA || 2xMME FP8 || 24xTPC) 40-Layer Continuous-Batched Qwen4-35B-A3B Decode Engine
// + Built-In Official 1-Layer MTP (L40) + 12.5 MiB Pinned SRAM Small Weights + 2 MiB THP Host PMMU PLE!
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "direct_runtime.hpp"

namespace vllm_direct {

struct DirectHcWeights {
  uint64_t norm_w_p1 = 0;       // [8192] BF16 (pinned in SRAM during decode!)
  uint64_t w_di_fp8 = 0;        // [320, 8192] FP8 ([W_down(256); W_inject(4); pad(60)])
  uint64_t w_di_sc = 0;         // [320] FP32
  uint64_t w_up_fp8 = 0;        // [8192, 256] FP8
  uint64_t w_up_sc = 0;         // [8192] FP32
  uint64_t w_up_sc_negk_bf = 0; // [8192] BF16 pre-baked (-128*log2(e)*w_up_sc)
};

struct DirectLayerWeights {
  bool is_qsa = false;
  DirectHcWeights attn_hc{};
  DirectHcWeights mlp_hc{};

  // GDN (30 layers)
  uint64_t gdn_w_qkvz_ba_fp8 = 0;  // [12416, 2048] FP8 ([Q;K;V;Z;BA(64);pad(64)])
  uint64_t gdn_w_qkvz_ba_sc = 0;   // [12416] FP32
  uint64_t gdn_w_out_fp8 = 0;      // [2048, 4096] FP8
  uint64_t gdn_w_out_sc = 0;       // [2048] FP32
  uint64_t gdn_conv_w_t = 0;       // [4, 8192] FP32 (pinned in SRAM!)
  uint64_t gdn_conv_bias = 0;      // [1] FP32
  uint64_t gdn_g_decay = 0;        // [32] FP32
  uint64_t gdn_dt_bias = 0;        // [32] FP32
  uint64_t gdn_norm_w = 0;         // [128] FP32
  uint64_t gdn_conv_state = 0;     // [num_slots, st_len, 8192] BF16 (zero-copy PyTorch HBM!)
  uint64_t gdn_ssm_state = 0;      // [num_slots, 32, 128, 128] BF16 or FP32 (zero-copy PyTorch HBM!)
  uint32_t gdn_st_len = 3;
  uint32_t gdn_num_slots = 64;
  uint32_t gdn_gid = 0;            // vLLM hybrid KV cache group ID (0..3)!
  bool gdn_has_bias = false;
  bool gdn_ssm_is_bf16 = true;
  bool gdn_gate_is_sigmoid = true;

  // QSA (10 layers + MTP L40)
  uint64_t qsa_w_qkv_idx_fp8 = 0;  // [9856, 2048] FP8 ([Q_gate(8192); K(512); V(512); idx_Q(512); idx_K(128)])
  uint64_t qsa_w_qkv_idx_sc = 0;   // [9856] FP32
  uint64_t qsa_w_o_fp8 = 0;        // [2048, 4096] FP8
  uint64_t qsa_w_o_sc = 0;         // [2048] FP32
  uint64_t qsa_q_norm_w = 0;       // [256] BF16 (raw weight; vllm_qk_norm_rope adds 1.0 when add_one=1!)
  uint64_t qsa_k_norm_w = 0;       // [256] BF16
  uint64_t qsa_idx_qn_w = 0;       // [128] BF16 (raw weight; +1 inside kernel)
  uint64_t qsa_idx_kn_w = 0;       // [128] BF16 (raw weight; +1 inside vllm_qsa_compress)
  uint64_t qsa_key_cache = 0;      // [num_kv_blocks * block_size, 2, 256] BF16 (zero-copy PyTorch HBM!)
  uint64_t qsa_value_cache = 0;    // [num_kv_blocks * block_size, 2, 256] BF16
  uint64_t qsa_comp_cache = 0;     // [num_kv_blocks + 1, 32, 128] BF16 (Layout-B packed!)
  uint64_t qsa_comp_summary = 0;   // [qsa_num_blks_p1, qsa_hier_subs, 128] BF16 flat sub-block means (0 = disabled)
  uint64_t qsa_raw_ring = 0;       // [num_slots, 4, 128] BF16
  uint64_t qsa_pos_ring = 0;       // [num_slots, 4, 3] INT32
  uint32_t qsa_num_kv_slots = 0;   // num_kv_blocks * block_size
  uint32_t qsa_num_blks_p1 = 0;    // num_kv_blocks + 1
  uint32_t qsa_num_ring_slots = 64;
  // Optional QSA FP8 KV shadow cache (used by legacy DirectQwen4PrefillEngine when qsa_kv_is_fp8 == false)
  uint64_t qsa_fp8_k = 0;          // [qsa_fp8_sh_blks * 128 + 1, 2, 256] FP8
  uint64_t qsa_fp8_v = 0;          // [qsa_fp8_sh_blks * 128 + 1, 2, 256] FP8
  uint64_t qsa_fp8_k_sc = 0;       // [1] FP32
  uint64_t qsa_fp8_v_sc = 0;       // [1] FP32
  uint32_t qsa_fp8_sh_blks = 0;    // number of blocks in FP8 shadow pool (e.g. 4096)
  // Unified Native Per-Block (128-tok) Per-Head Safe FP8 Main KV + Path-1 Lossless BF16 Active-Tail Ring
  bool qsa_kv_is_fp8 = false;      // true when qsa_key_cache / qsa_value_cache are float8_e4m3fn!
  uint64_t qsa_kv_blk_sc = 0;      // [qsa_num_blks_p1, 8] FP32 ([k0, k1, v0, v1, as_f32(int32 tail_slot), 0, 0, 0])
  uint64_t qsa_kv_def_sc = 0;      // [4] FP32 optional legacy placeholder
  uint64_t qsa_kv_tail_bf16 = 0;   // [qsa_num_tail_slots, 128, 2, 512] BF16 active-tail ring pool
  uint32_t qsa_num_tail_slots = 0; // 1 + 2 * max_tail_reqs (e.g. 65)

  // MoE + SharedExpert (all 40 layers + MTP L40)
  uint64_t moe_w_rt_se_fp8 = 0;    // [1408, 2048] FP8 ([router(256); se_gu(1024); se_gate(1); pad(127)])
  uint64_t moe_w_rt_se_sc = 0;     // [1408] FP32
  uint64_t moe_w_se_dn_fp8 = 0;    // [2048, 512] FP8
  uint64_t moe_w_se_dn_sc = 0;     // [2048] FP32
  uint64_t moe_w13_fp8_t = 0;      // [256, 2048, 1024] FP8 transposed [E, K, 2*I] (zero-copy PyTorch HBM!)
  uint64_t moe_w13_sc = 0;         // [256, 1024] FP32
  uint64_t moe_w13_sc_bf = 0;      // [256, 1024] BF16 pre-packed for 5xEDMA -> SRAM!
  uint64_t moe_w2_fp8_t = 0;       // [256, 512, 2048] FP8 transposed [E, I, H] (zero-copy PyTorch HBM!)
  uint64_t moe_w2_sc = 0;          // [256, 2048] FP32
  uint64_t moe_w2_sc_bf = 0;       // [256, 2048] BF16 pre-packed for 5xEDMA -> SRAM!
};

struct DirectPleWeights {
  bool enabled = false;
  uint32_t layer_idx = 1;
  uint64_t table_dev_va = 0;       // 19.07 GiB FP8 PLE (2 MiB THP Host PMMU VA or HBM VA!)
  uint64_t shard_scales = 0;       // [128] FP32
  uint64_t mult_u32 = 0;           // [ngram_heads] UINT32
  uint64_t sizes_i32 = 0;          // [ngram_heads] INT32
  uint64_t recips_u32 = 0;         // [ngram_heads] UINT32
  uint64_t offsets_i32 = 0;        // [ngram_heads] INT32
  uint64_t history = 0;            // [num_slots, 2] INT32
  uint64_t conv_state = 0;         // [num_slots, 9, 8192] BF16
  uint64_t conv_w_t = 0;           // [4, 8192] FP32
  uint64_t w_kv_fp8 = 0;           // [10240, 1280] FP8 ([key_proj(8192); value_proj(2048)])
  uint64_t w_kv_sc = 0;            // [10240] FP32
  uint64_t norm_k_w_p1 = 0;        // [8192] BF16
  uint64_t norm_q_w_p1 = 0;        // [8192] BF16
  uint64_t norm_c_w_p1 = 0;        // [8192] BF16
  uint32_t org_vocab_size = 0;
  uint32_t shard_size = 0;
  uint32_t shard_recip = 0;
  uint32_t num_shards = 128;
  uint32_t ngram_heads = 10;
  uint32_t heads_per_ngram = 5;
  uint32_t eos_token_id = 0;
  uint32_t num_slots = 64;
};

struct DirectMtpWeights {
  bool enabled = false;
  uint64_t enorm_w_p1 = 0;         // [2048] BF16
  uint64_t hnorm_w_p1 = 0;         // [8192] BF16
  uint64_t fc_emb_fp8 = 0;         // [2048, 2048] FP8
  uint64_t fc_emb_sc = 0;          // [2048] FP32
  uint64_t fc_hid_fp8 = 0;         // [2048, 2048] FP8 (applied per HC stream -> 4*M rows of 2048!)
  uint64_t fc_hid_sc = 0;          // [2048] FP32
  DirectLayerWeights layer{};      // L40 QSA + MoE
  DirectHcWeights final_hc{};      // use_combine=false
};

struct DirectQwen4ModelConfig {
  uint32_t num_layers = 40;
  uint32_t vocab_size = 248320;
  uint32_t max_pos = 1048576;
  uint32_t mrope_sec_h = 11;
  uint32_t mrope_sec_w = 10;
  float rms_norm_eps = 1e-6f;
  float fp8_max = 224.0f;
  bool qsa_hier_index = false;
  uint32_t qsa_hier_subs = 2;
  uint32_t qsa_hier_cand_blks = 256;
  uint32_t qsa_hier_min_blks = 1024;
  bool qsa_shared_v_topk = false;

  uint64_t embed_tokens = 0;       // [vocab_size, 2048] BF16
  uint64_t cos_sin_cache = 0;      // [max_pos, 64] FP32
  DirectHcWeights final_hc{};      // target model hyper_connection_mixer (use_combine=false)
  uint64_t lm_head_fp8 = 0;        // [vocab_size, 2048] FP8
  uint64_t lm_head_sc = 0;         // [vocab_size] FP32

  DirectPleWeights ple{};
  std::vector<DirectLayerWeights> layers;
  DirectMtpWeights mtp{};
};

struct DirectDecodeStepArgs {
  uint32_t B = 1;                  // 1..12 concurrent requests
  uint32_t V = 1;                  // 1..4 tokens/request (M = B * V <= 48)
  uint32_t max_blks = 16;          // active block columns to read per row (<= 8192 for 1M ctx)
  uint32_t qsa_bt_stride = 0;      // row stride of qsa_bt in int32 cols (0 => max_blks)
  uint32_t num_gdn_groups = 1;     // 1..4 distinct GDN hybrid cache groups (gdn_load/store [G, B]/[G, M])
  bool is_mrope3 = true;           // true if positions is [3, M], false if [M]
  bool use_inputs_embeds = false;  // true for VLM inputs_embeds
  bool return_multi_hidden = true; // true when MTP is active

  // Live PyTorch HPU device addresses for this step:
  uint64_t input_ids = 0;          // [M] INT32
  uint64_t inputs_embeds = 0;      // [M, 2048] BF16 (when use_inputs_embeds)
  uint64_t positions = 0;          // [3, M] or [M] INT32
  uint64_t slot_mapping = 0;       // [M] INT32
  uint64_t qsa_bt = 0;             // [B, max_blks] INT32
  uint64_t qsa_lpos = 0;           // [B, V] INT32
  uint64_t gdn_load_slots = 0;     // [B] INT32
  uint64_t gdn_store_slots = 0;    // [M] INT32
  uint64_t qsa_load_slots = 0;     // [B] INT32
  uint64_t qsa_store_slots = 0;    // [M] INT32
  uint64_t ple_load_slots = 0;     // [B] INT32
  uint64_t ple_store_slots = 0;    // [M] INT32
  uint64_t ple_has_init = 0;       // [B] INT32
  uint64_t ple_actual_lens = 0;    // [B] INT32

  // Output PyTorch HPU device addresses:
  uint64_t sample_hidden_out = 0;  // [M, 2048] BF16
  uint64_t multi_hidden_out = 0;   // [M, 8192] BF16
  uint64_t logits_out = 0;         // Optional [M, vocab_size] BF16 (fuses FP8 lm_head into target chain!)
  std::vector<int32_t> req_tail_ids; // Optional [B] persistent Path-1 tail request IDs (-1 for padded rows)
};

struct DirectMtpMultiStepArgs {
  uint32_t B = 1;
  uint32_t V = 1;
  uint32_t num_spec_tokens = 2;    // K = 1..3
  uint32_t max_blks = 16;          // active_blks + lookahead clamped to qsa_bt_stride
  uint32_t qsa_bt_stride = 0;      // row stride of qsa_bt in int32 cols (0 => max_blks)
  uint32_t block_size = 128;
  uint32_t max_model_len = 1048576;
  int32_t pad_slot_id = -1;
  bool is_mrope3 = false;
  bool skip_extra_drafts = false;

  uint64_t input_ids = 0;          // [M] INT32
  uint64_t positions = 0;          // [3, M] or [M] INT32
  uint64_t prev_multi_hidden = 0;  // [M, 8192] BF16
  uint64_t last_token_indices = 0; // [B] INT32
  uint64_t qsa_bt = 0;             // [B, qsa_bt_stride] INT32
  uint64_t qsa_lpos = 0;           // [B, V] INT32
  uint64_t slot_mapping = 0;       // [M] INT32
  uint64_t qsa_load_slots = 0;     // [B] INT32
  uint64_t qsa_store_slots = 0;    // [M] INT32
  uint64_t draft_scratch_slots = 0;// [B] INT32
  uint64_t draft_ids_out = 0;      // [B, K] INT32
  std::vector<int32_t> req_tail_ids; // Optional [B] persistent Path-1 tail request IDs (-1 for padded rows)
};

struct DirectFusedGreedyDecodeArgs {
  uint32_t B = 1;
  uint32_t V = 3;                  // S = K + 1
  uint32_t K = 2;                  // num_spec_tokens (1..3)
  uint32_t G = 1;                  // num_gdn_groups (1..4)
  uint32_t max_blks = 16;          // active_blks for target
  uint32_t mtp_eff_blks = 16;      // active_blks + lookahead for MTP
  uint32_t qsa_bt_stride = 0;      // row stride of qsa_bt in int32 cols (0 => max_blks)
  uint32_t block_size = 128;
  uint32_t max_model_len = 1048576;
  int32_t pad_slot_id = -1;
  uint32_t qsa_gid = 0;
  uint32_t ple_gid = 0;
  uint32_t mtp_gid = 0;
  bool run_prep = true;
  bool run_mtp = true;
  bool skip_extra_drafts = false;
  bool is_mrope3 = false;

  // When run_prep == true: host packed int32 + live HPU prev-step tensors
  uint64_t packed_cpu_ptr = 0;
  uint32_t packed_num_i32 = 0;
  uint64_t prev_sampled = 0;       // [prev_rows_cap, prev_cols] INT32 HPU
  uint64_t prev_nv = 0;            // [prev_rows_cap] INT32 HPU
  uint64_t prev_rv = 0;            // [prev_rows_cap] INT32 HPU
  uint64_t prev_drafts = 0;        // [prev_drafts_rows, K] INT32 HPU
  uint32_t prev_rows_cap = 1;
  uint32_t prev_cols = 1;
  uint32_t prev_drafts_rows = 1;
  bool has_drafts = false;

  // When run_prep == false: direct HPU input pointers
  uint64_t input_ids = 0;
  uint64_t positions = 0;
  uint64_t slot_mapping = 0;
  uint64_t qsa_lpos = 0;
  uint64_t gdn_load_slots = 0;
  uint64_t gdn_store_slots = 0;
  uint64_t qsa_load_slots = 0;
  uint64_t qsa_store_slots = 0;
  uint64_t ple_load_slots = 0;
  uint64_t ple_store_slots = 0;
  uint64_t mtp_qsa_load_slots = 0;
  uint64_t mtp_qsa_store_slots = 0;

  // Shared block table & scratch & per-row draft counts
  uint64_t qsa_bt = 0;             // [B, qsa_bt_stride] INT32 HPU
  uint64_t draft_scratch_slots = 0;// Optional [B] INT32 HPU
  uint32_t draft_scratch_base = 0; // If > 0, fills scratch slots [base..base+B-1] in host_meta!
  std::vector<int32_t> num_draft_tokens;
  std::vector<int32_t> req_tail_ids; // Optional [B] persistent Path-1 tail request IDs (-1 for padded rows)

  // Optional non-greedy Top-K / Top-P + stochastic rejection (0-sync Direct!)
  bool use_topkp = false;
  std::vector<float> temp;         // [B] (< 1e-5 => greedy)
  std::vector<int32_t> top_k;      // [B] (1..64)
  std::vector<float> top_p;        // [B] ((0, 1])
  std::vector<float> rand_u_acc;   // [B * V] uniform in [1e-7, 1 - 1e-7]
  std::vector<float> rand_u_samp;  // [B * V] uniform in [1e-7, 1 - 1e-7]

  // Outputs (HPU device addresses)
  uint64_t sampled_out = 0;        // [B, V] INT32
  uint64_t num_valid_out = 0;      // [B] INT32
  uint64_t draft_ids_out = 0;      // [B, K] INT32 (when run_mtp)
  uint64_t delta_out = 0;          // Optional [B] INT32
};

struct DirectDecodeStats {
  double copy_us = 0.0;
  double exec_us = 0.0;
  double total_us = 0.0;
  bool cache_hit = false;
  bool restored_sram_weights = false;
  uint32_t num_plans = 0;
};

struct DirectAsyncFusedTicket {
  uint64_t hfc_target = 0;
  uint32_t slot = 0;
  uint32_t B = 0;
  uint32_t V = 0;
  uint32_t K = 0;
  uint32_t num_plans = 0;
  bool cache_hit = false;
  double submit_us = 0.0;
};

struct DirectAsyncFusedResult {
  std::vector<int32_t> sampled;    // [B * V] row-major
  std::vector<int32_t> num_valid;  // [B]
  double wait_us = 0.0;
};

struct DirectDecodeBlockProfile {
  double hc_us = 0.0;
  double gdn_us = 0.0;
  double qsa_us = 0.0;
  double moe_us = 0.0;
  double ple_us = 0.0;
  double total_40l_us = 0.0;
  uint32_t num_plans = 0;
  uint32_t total_monitors = 0;
};

class DirectQwen4DecodeEngine {
 public:
  DirectQwen4DecodeEngine(DirectRuntime& rt, const std::string& kernel_dir,
                          const DirectQwen4ModelConfig& cfg);

  // Prewarm all MME shapes needed for B=1..12, V=1..4 (exact M_mme buckets).
  void prewarm_decode_mme_shapes();

  // Call whenever Prefill (or any other caller) overwrote scratch SRAM!
  void mark_sram_weights_dirty() { sram_weights_dirty_ = true; }

  // Execute ALL 40 layers + Layer 1 PLE + final HC in ONE zero-host-sync hardware chain!
  DirectDecodeStats run_target_step(const DirectDecodeStepArgs& args);

  // Execute Official 1-Layer MTP (L40) + optional cached FP8 lm_head in ONE hardware chain!
  DirectDecodeStats run_mtp_step(const DirectDecodeStepArgs& args,
                                 uint64_t prev_multi_hidden_addr,
                                 uint64_t logits_out_addr = 0);

  // Execute persistent cached FP8 lm_head [M, 2048] -> [M, vocab_size] (M <= 64, 0 CPU rebuild!)
  DirectDecodeStats run_lm_head(uint64_t hidden_addr, uint64_t logits_addr,
                                uint32_t M);

  // Execute ALL K=1..3 Official MTP steps (Step 0 gather + lm_head(B) + argmax + advance + Steps 1..K-1)
  // in ONE single C++ Direct hardware chain (ZERO PyTorch ops, ZERO intermediate hpu.synchronize!)
  DirectDecodeStats run_mtp_multi_step(const DirectMtpMultiStepArgs& args);

  // Execute END-TO-END Pure Direct Greedy Speculative Decode Step:
  // [optional direct_decode_prep] -> 40L Target -> lm_head(M) -> vocab_argmax(M) ->
  // direct_greedy_reject + safe_idx gather -> [optional K-step MTP] -> sampled/num_valid/draft_ids
  // in ONE single C++ Direct hardware chain (ZERO PyTorch Synapse compute ops!)
  DirectDecodeStats run_fused_greedy_decode(const DirectFusedGreedyDecodeArgs& args);

  // Asynchronous double-buffered pipelined variant of run_fused_greedy_decode:
  // Submits pre-PDMA + 40L Target + Greedy Reject + K-step MTP + post-PDMA(Host PMMU)
  // and returns immediately (~0.04 ms CPU) so vLLM EngineCore/Scheduler/prepare_inputs
  // overlap 100% with Gaudi2 silicon execution!
  DirectAsyncFusedTicket run_fused_greedy_decode_async(const DirectFusedGreedyDecodeArgs& args);
  DirectAsyncFusedResult wait_fused_greedy_async(const DirectAsyncFusedTicket& ticket);
  void wait_all_async(uint64_t timeout_us = 10000000ull) { rt_.wait_all_async(timeout_us); }

  // Microsecond per-block profiler (HC / GDN / QSA / MoE / PLE / 40L) for optimization!
  DirectDecodeBlockProfile profile_blocks(const DirectDecodeStepArgs& args,
                                          uint32_t iters = 10);

  uint64_t pinned_sram_bytes() const { return pinned_bytes_; }
  bool qsa_shared_v_topk() const { return cfg_.qsa_shared_v_topk; }
  void set_qsa_shared_v_topk(bool enabled) {
    if (cfg_.qsa_shared_v_topk != enabled) {
      cfg_.qsa_shared_v_topk = enabled;
      clear_plan_cache();
    }
  }
  void clear_plan_cache() {
    rt_.wait_all_async();
    target_cache_.clear();
    mtp_cache_.clear();
    lm_head_cache_.clear();
    lm_head_argmax_cache_.clear();
    argmax_cache_.clear();
    fgd_mid_cache_.clear();
    const char* fused_moe_env = std::getenv("VLLM_QWEN4_FUSED_MOE_W13_W2");
    use_fused_moe_w13_w2_ = (fused_moe_env == nullptr || std::strcmp(fused_moe_env, "0") != 0);
    fused_moe_min_m_ = 2u;
    if (const char* fm_min_env = std::getenv("VLLM_QWEN4_FUSED_MOE_MIN_M")) {
      int v = std::atoi(fm_min_env);
      if (v >= 1 && v <= 64) fused_moe_min_m_ = static_cast<uint32_t>(v);
    }
    fused_moe_max_cnt_ = 3u;
    if (const char* fm_mc_env = std::getenv("VLLM_QWEN4_FUSED_MOE_MAX_CNT")) {
      int v = std::atoi(fm_mc_env);
      if (v == 2 || v == 3) fused_moe_max_cnt_ = static_cast<uint32_t>(v);
    }
    moe_direct_tk_ = 24u;
    if (const char* dt_env = std::getenv("VLLM_QWEN4_DIRECT_MOE_DIRECT_TK")) {
      int v = std::atoi(dt_env);
      if (v >= 0 && v <= 64) moe_direct_tk_ = static_cast<uint32_t>(v);
    }
    const char* fused_lm_am_env = std::getenv("VLLM_QWEN4_FUSED_LM_ARGMAX");
    use_fused_lm_argmax_ = (fused_lm_am_env == nullptr || std::strcmp(fused_lm_am_env, "0") != 0);
    shared_v_nk_ = 2048u;
    if (const char* sv_nk_env = std::getenv("VLLM_QWEN4_QSA_SHARED_V_NK")) {
      int v = std::atoi(sv_nk_env);
      if (v == 1024 || v == 2048) shared_v_nk_ = static_cast<uint32_t>(v);
    }
  }

 private:
  struct BucketKey {
    uint32_t B;
    uint32_t V;
    uint32_t max_blks;
    uint8_t flags;  // bit0=is_mrope3, bit1=use_inputs_embeds, bit2=return_multi_hidden, bit3=with_lm_head, bit4=mtp_uncommitted_draft
    bool operator==(const BucketKey& o) const {
      return B == o.B && V == o.V && max_blks == o.max_blks && flags == o.flags;
    }
  };
  struct BucketHash {
    size_t operator()(const BucketKey& k) const {
      uint64_t h = uint64_t(k.B) | (uint64_t(k.V) << 8) |
                   (uint64_t(k.max_blks) << 16) | (uint64_t(k.flags) << 40);
      return std::hash<uint64_t>{}(h);
    }
  };

  struct CachedChain {
    std::vector<std::unique_ptr<DirectPlan>> plans;
    std::vector<const DirectPlan*> ptrs;
  };

  struct SramLayout {
    uint64_t s_hyper = 0;
    uint64_t s_block_out = 0;
    uint64_t s_inj = 0;
    uint64_t s_xn_bf16 = 0;
    uint64_t s_xn_fp8 = 0;
    uint64_t s_xn_sc = 0;
    uint64_t s_di_raw = 0;
    uint64_t s_down_fp8 = 0;
    uint64_t s_down_sc = 0;
    uint64_t s_up_raw = 0;
    uint64_t s_x = 0;
    uint64_t s_x_fp8 = 0;
    uint64_t s_x_sc = 0;
    uint64_t s_cs = 0;
    uint64_t s_vis = 0;
    uint64_t s_mrope_pos = 0;

    // Shared Attention / PLE scratch
    uint64_t s_qkvz_raw = 0;    // [64, 12416] BF16 (also hosts qsa qkv_idx_raw & ple kv_raw!)
    uint64_t s_qkv = 0;         // [64, 8192] BF16 (also hosts qsa qkv_idx[0..8191]!)
    uint64_t s_qkv_conv = 0;    // [64, 8192] BF16
    uint64_t s_z = 0;           // [64, 4096] BF16
    uint64_t s_ba = 0;          // [64, 64] BF16
    uint64_t s_conv_post = 0;   // [64, 3, 8192] BF16
    uint64_t s_attn_out = 0;    // [64, 4096] BF16
    uint64_t s_attn_fp8 = 0;    // [64, 4096] FP8
    uint64_t s_attn_sc = 0;     // [64] FP32
    uint64_t s_o_raw = 0;       // [64, 2048] BF16

    // QSA buffers (aliased safely over GDN scratch)
    uint64_t s_qkv_idx = 0;     // [64, 9856] BF16
    uint64_t s_q_rope = 0;      // [64, 16, 256] BF16
    uint64_t s_k_rope = 0;      // [64, 2, 256] BF16
    uint64_t s_gate = 0;        // [64, 16, 256] BF16
    uint64_t s_idx_q = 0;       // [64, 4, 128] BF16
    uint64_t s_idx_k = 0;       // [64, 128] BF16
    uint64_t s_comp_blk = 0;    // [16, 32, 128] BF16
    uint64_t s_phys_blk = 0;    // [16] INT32
    uint64_t s_ring_k = 0;      // [64, 4, 128] BF16
    uint64_t s_ring_p = 0;      // [64, 4, 3] INT32
    uint64_t s_sel_gids = 0;    // [64, 512] INT32
    uint64_t s_part_o = 0;      // [8, 16, 12, 256] FP32 (1.5 MiB for sdpa_v2)
    uint64_t s_part_ml = 0;     // [8, 16, 12, 2] FP32

    // Batched BF16 2xMME QSA Decode Attention ping-pong arena (~24.7 MiB, disjoint from q/gate/sel_gids!)
    uint64_t s_qsa_k[2] = {0, 0};     // 2 x [24, 512, 256] BF16 (6 MiB each)
    uint64_t s_qsa_v[2] = {0, 0};     // 2 x [24, 512, 256] BF16 (6 MiB each)
    uint64_t s_qsa_s_raw = 0;         // [24, 8, 512] BF16 (192 KiB)
    uint64_t s_qsa_p_bf16 = 0;        // [24, 8, 512] BF16 (192 KiB)
    uint64_t s_qsa_o_tile = 0;        // [24, 8, 256] BF16 (96 KiB)
    uint64_t s_qsa_o_acc = 0;         // [24, 8, 256] FP32 (192 KiB)
    uint64_t s_qsa_mask[2] = {0, 0};  // 2 x [12, 512] BF16 (12 KiB each)
    uint64_t s_qsa_ml = 0;            // [24, 8, 2] FP32 (1.5 KiB)
    uint64_t s_qsa_alpha = 0;         // [24, 8] FP32 (768 B)

    // 2-level hierarchical QSA Decode Indexer scratch (safely aliased over s_qsa_v[0], 6 MiB,
    // starting at qsa_sdpa_base + 6 MiB -> strictly disjoint from s_idx_q and all pre-SDPA
    // scratch at qsa_sdpa_base + [0..1.54 MiB), s_q_rope/s_gate/s_sel_gids, and strictly before SDPA!)
    uint64_t s_hier_coarse_scores = 0;  // [12, 8192] FP32 (384 KiB)
    uint64_t s_hier_cand_blks = 0;      // [12, 512] INT32 (24 KiB)
    uint64_t s_hier_fine_scores = 0;    // [12, 4, 16384] FP32 (3.0 MiB)

    // Cached lm_head ping-pong scratch (2 x [64, 32768] BF16 = 8 MiB + 32 KiB fused argmax partials, aliased over blk_base)
    uint64_t s_lm_y[2] = {0, 0};
    uint64_t s_lm_part_v = 0;   // [64, 64] FP32 (16 KiB)
    uint64_t s_lm_part_i = 0;   // [64, 64] INT32 (16 KiB)

    // PLE buffers (aliased safely over Attention scratch)
    uint64_t s_ple_emb = 0;     // [64, 1280] BF16
    uint64_t s_ple_emb_fp8 = 0; // [64, 1280] FP8
    uint64_t s_ple_emb_sc = 0;  // [64] FP32
    uint64_t s_ple_kv = 0;      // [64, 10240] BF16
    uint64_t s_ple_gated = 0;   // [64, 8192] BF16
    uint64_t s_ple_conv_in = 0; // [64, 8192] BF16
    uint64_t s_ple_conv_out = 0;// [64, 8192] BF16
    uint64_t s_ple_hist = 0;    // [64, 2] INT32

    // MoE buffers
    uint64_t s_rt_se_raw = 0;   // [64, 1408] BF16
    uint64_t s_router_f32 = 0;  // [64, 256] FP32
    uint64_t s_topk_ids = 0;    // [64, 8] INT32
    uint64_t s_topk_wt = 0;     // [64, 8] FP32
    uint64_t s_se_act_fp8 = 0;  // [64, 512] FP8
    uint64_t s_se_act_sc = 0;   // [64] FP32
    uint64_t s_se_gate = 0;     // [64, 1] BF16
    uint64_t s_se_dn_raw = 0;   // [64, 2048] BF16
    uint64_t s_u_exp = 0;       // [257] INT32
    uint64_t s_u_tok = 0;       // [256, 128] INT32
    uint64_t s_w13_q = 0;       // [24, 128] INT32
    uint64_t s_w2_q = 0;        // [24, 128] INT32
    uint64_t s_moe_act_fp8 = 0; // [64, 8, 512] FP8
    uint64_t s_moe_act_sc = 0;  // [64, 8, 2] FP32
    uint64_t s_moe_ys = 0;      // [64, 8, 2048] BF16
    uint64_t s_routed_out = 0;  // [64, 2048] BF16

    // MTP pre-FC buffers (aliased over Attention scratch)
    uint64_t s_mtp_enorm = 0;   // [64, 2048] BF16
    uint64_t s_mtp_hnorm = 0;   // [64, 8192] BF16
    uint64_t s_mtp_fc_fp8 = 0;  // [256, 2048] FP8 (4*M rows of 2048 for fc_hidden!)
    uint64_t s_mtp_fc_sc = 0;   // [256] FP32
    uint64_t s_mtp_fc_raw = 0;  // [256, 2048] BF16

    uint64_t s_dummy = 0;
  };

  struct FixedIoBuf {
    uint64_t base = 0;
    uint64_t input_ids = 0;       // [64, 2] I32: row0=input_ids, row1=mtp_tok (+256B)
    uint64_t mtp_tok = 0;         // = input_ids + 256
    uint64_t inputs_embeds = 0;   // [64, 2048] BF16
    uint64_t positions = 0;       // [3, 64] I32
    uint64_t slot_mapping = 0;    // [64] I32
    uint64_t qsa_bt = 0;          // [16, 8192] I32 (up to 1M ctx!)
    uint64_t qsa_lpos = 0;        // [64] I32
    uint64_t gdn_load = 0;        // [16, 4] I32 (4 GDN groups x 16 seqs, stride 64B/group!)
    uint64_t gdn_store = 0;       // [64, 4] I32 (4 GDN groups x 64 toks, stride 256B/group!)
    // Contiguous [16, 4] load block: row0=qsa_load, row1=ple_load, row2=mtp_qsa_load, row3=prep_delta
    uint64_t qsa_load = 0;        // [16] I32
    uint64_t ple_load = 0;        // = qsa_load + 64
    uint64_t mtp_qsa_load = 0;    // = qsa_load + 128
    uint64_t prep_delta = 0;      // = qsa_load + 192
    // Contiguous [64, 4] store block: row0=qsa_store, row1=ple_store, row2=mtp_qsa_store, row3=prep_draft_toks
    uint64_t qsa_store = 0;       // [64] I32
    uint64_t ple_store = 0;       // = qsa_store + 256
    uint64_t mtp_qsa_store = 0;   // = qsa_store + 512
    uint64_t prep_draft_toks = 0; // = qsa_store + 768
    // Contiguous host-written meta block (1024B -> ONE H2D copy!):
    uint64_t host_meta_base = 0;  // +0..63 core meta; +64..239 optional top-k/top-p; +240..255 req_tail_ids
    uint64_t rej_num_drafts = 0;  // [16] I32
    uint64_t ple_has_init = 0;    // [16] I32
    uint64_t ple_act_lens = 0;    // [16] I32
    uint64_t mtp_scratch_slots = 0; // [16] I32
    uint64_t req_tail_ids = 0;    // [16] I32 (= host_meta_base + 240 * 4)
    uint64_t row_id_0_63 = 0;     // [64] I32 constant {0, 1, ..., 63}
    uint64_t topkp_row_out = 0;   // [4, 64] I32 (argmax, sample, recov, as_i32(draft_prob))
    uint64_t prev_multi_h = 0;    // [64, 8192] BF16 (for MTP)
    uint64_t sample_out = 0;      // [64, 2048] BF16
    uint64_t sample_b = 0;        // [16, 2048] BF16 (gathered B rows for MTP Step 0 lm_head)
    uint64_t multi_out = 0;       // [64, 8192] BF16
    uint64_t prep_packed = 0;     // [8192] I32 (32 KiB host-packed decode prep buffer)
    uint64_t target_argmax = 0;   // [64] I32
    uint64_t argmax_part_v = 0;   // [64, 64] FP32
    uint64_t argmax_part_i = 0;   // [64, 64] I32
    uint64_t last_idx = 0;        // [64] I32
    uint64_t mtp_cur_pos = 0;     // [64] I32
    uint64_t mtp_cur_qsa_pos = 0; // [64] I32
    uint64_t mtp_draft_out = 0;   // [64] I32 ([K, B])
    uint64_t rej_sampled = 0;     // [64] I32 ([V, B])
    uint64_t rej_num_valid = 0;   // [64] I32 ([B])
    uint64_t rej_safe_idx = 0;    // [64] I32 ([M])
    uint64_t mtp_ids_tmp = 0;     // [64] I32 ([M])
    uint64_t mtp_pos_tmp = 0;     // [3, 64] I32
    // Large HBM scratch (from rt_.ensure_data_scratch_hbm)
    uint64_t h_ssm_post = 0;      // [64, 32, 128, 128] FP32 = 128 MiB max (64 MiB BF16)
    uint64_t h_ple_conv_post = 0; // [64, 9, 8192] BF16 = 9 MiB (aliased with h_ssm_post!)
    uint64_t h_idx_scratch = 0;   // [64, 131072] FP32 = 32 MiB (aliased with h_ssm_post!)
    uint64_t h_idx_cand_s = 0;    // [64, 24, 512] FP32 = 3 MiB
    uint64_t h_idx_cand_g = 0;    // [64, 24, 512] I32 = 3 MiB
  };

  struct PrevSource {
    uint32_t mode = 0;  // 0=none, 1=o_proj_mme, 2=moe_plus_se_dn, 3=ple_pre_combine, 4=plain_bf16
    uint64_t raw_o = 0;
    uint64_t x_sc = 0;
    uint64_t w_sc = 0;
    std::vector<SyncToken> waits;
  };

  void pin_small_weights_to_sram();
  void setup_sram_and_io_layout();

  SyncToken emit_hc(DirectPlan& plan, const DirectHcWeights& hc, uint32_t M,
                    uint32_t M_mme, const PrevSource& prev, bool use_combine,
                    bool do_quant, uint64_t out_mixed_addr,
                    uint64_t out_inj_addr, uint64_t out_hyper_copy_addr,
                    uint32_t first_flags,
                    SyncToken* out_extra_term = nullptr,
                    bool native_f8 = true);
  SyncToken emit_ple_layer(DirectPlan& plan, uint32_t B, uint32_t V,
                           uint32_t M_mme, const PrevSource& prev);
  SyncToken emit_gdn_layer(DirectPlan& plan, const DirectLayerWeights& lw,
                           uint32_t B, uint32_t V, uint32_t M_mme,
                           const std::vector<SyncToken>& waits);
  bool should_use_hier_qsa(const DirectLayerWeights& lw, uint32_t B, uint32_t V,
                           uint32_t max_blks) const;
  bool should_use_shared_v_qsa(const DirectLayerWeights& lw, uint32_t B, uint32_t V,
                               uint32_t max_blks) const;
  SyncToken emit_qsa_sdpa_mme(DirectPlan& plan, const DirectLayerWeights& lw,
                              uint32_t B, uint32_t V, uint32_t max_blks,
                              bool is_dense,
                              const std::vector<SyncToken>& waits);
  SyncToken emit_qsa_sdpa_mme_shared_v(DirectPlan& plan, const DirectLayerWeights& lw,
                                       uint32_t B, uint32_t V, uint32_t max_blks,
                                       const std::vector<SyncToken>& waits);
  SyncToken emit_qsa_layer(DirectPlan& plan, const DirectLayerWeights& lw,
                           uint32_t B, uint32_t V, uint32_t M_mme,
                           uint32_t max_blks,
                           const std::vector<SyncToken>& waits,
                           bool is_commit_step = true);
  bool should_use_fused_moe(uint32_t M) const {
    return use_fused_moe_w13_w2_ && use_fast_plan256_ &&
           k_moe_w13_w2_fused_ != 0 && M >= fused_moe_min_m_;
  }
  std::vector<SyncToken> emit_moe_layer(DirectPlan& plan,
                                        const DirectLayerWeights& lw,
                                        uint32_t M, uint32_t M_mme,
                                        const std::vector<SyncToken>& waits);

  struct FgdMidKey {
    uint32_t B;
    uint32_t V;
    uint32_t K;
    uint32_t bucket_blks;
    uint32_t eff_blks;
    uint32_t block_size;
    uint32_t max_model_len;
    int32_t pad_slot_id;
    uint8_t flags;  // bit0=is_mrope3, bit1=run_mtp, bit2=skip_extra_drafts, bit3=use_topkp
    bool operator==(const FgdMidKey& o) const {
      return B == o.B && V == o.V && K == o.K && bucket_blks == o.bucket_blks &&
             eff_blks == o.eff_blks && block_size == o.block_size &&
             max_model_len == o.max_model_len && pad_slot_id == o.pad_slot_id &&
             flags == o.flags;
    }
  };
  struct FgdMidHash {
    size_t operator()(const FgdMidKey& k) const {
      uint64_t h = uint64_t(k.B) | (uint64_t(k.V) << 6) | (uint64_t(k.K) << 12) |
                   (uint64_t(k.flags) << 16) | (uint64_t(k.bucket_blks) << 24) |
                   (uint64_t(k.eff_blks) << 40);
      h ^= uint64_t(k.block_size) * 0x9e3779b97f4a7c15ull;
      h ^= uint64_t(k.max_model_len) * 0xbf58476d1ce4e5b9ull;
      return std::hash<uint64_t>{}(h);
    }
  };
  struct CachedFgdMid {
    std::unique_ptr<DirectPlan> p_rej;
    std::unique_ptr<DirectPlan> p_g0;
    std::vector<std::unique_ptr<DirectPlan>> adv_plans;
  };
  CachedFgdMid& get_or_build_fgd_mid(const FgdMidKey& key);

  void sync_cache_gen();
  CachedChain& get_or_build_target_chain(const BucketKey& key);
  CachedChain& get_or_build_mtp_chain(const BucketKey& key);
  DirectPlan& get_or_build_lm_head_plan(uint32_t M);
  DirectPlan& get_or_build_lm_head_argmax_plan(uint32_t M, bool is_target);
  DirectPlan& get_or_build_argmax_plan(uint32_t M, bool is_target);

  DirectRuntime& rt_;
  DirectQwen4ModelConfig cfg_;
  SramLayout sm_{};
  FixedIoBuf io_{};
  uint64_t cache_gen_ = 0;

  // Pinned SRAM small weights + HBM backup for ~11 us 5xEDMA restore after prefill!
  uint64_t pinned_sram_base_ = 0;
  uint64_t pinned_hbm_backup_ = 0;
  uint64_t pinned_bytes_ = 0;
  bool sram_weights_dirty_ = true;

  // Direct kernels (direct_kernels/*.o)
  uint64_t k_embed_init_ = 0;
  uint64_t k_quant_rows_ = 0;
  uint64_t k_epilogue_ = 0;
  uint64_t k_rt_se_epi_ = 0;
  uint64_t k_hc_comb_ = 0;
  uint64_t k_hc_fuse_ = 0;
  uint64_t k_hc_down_ = 0;
  uint64_t k_hc_mix_ = 0;
  uint64_t k_hc_mix_quant_ = 0;
  uint64_t k_ple_gate_ = 0;
  uint64_t k_mrope_kv_ = 0;
  uint64_t k_mrope_kv_fp8_ = 0;
  uint64_t k_state_scat_ = 0;
  uint64_t k_qsa_sdpa_ = 0;
  uint64_t k_qsa_sdpa_v2_ = 0;
  uint64_t k_qsa_sdpa_v2_fp8_ = 0;
  uint64_t k_qsa_gather_kv_ = 0;
  uint64_t k_qsa_gather_kv_fp8_ = 0;
  uint64_t k_qsa_gather_kv_fp8_sv_ = 0;
  uint64_t k_qsa_mme_sm_ = 0;
  uint64_t k_qsa_mme_sm_fp8_ = 0;
  uint64_t k_qsa_mme_sm_sv_ = 0;

  // Direct in-place + Stage 0 reused 0-LUT TPC kernels
  uint64_t k_gdn_conv_ = 0;
  uint64_t k_gdn_rec_f32_ = 0;
  uint64_t k_gdn_rec_bf16_ = 0;
  uint64_t k_qk_norm_rope_ = 0;
  uint64_t k_qsa_compress_ = 0;
  uint64_t k_qsa_idx_s1_ = 0;
  uint64_t k_qsa_idx_s1r_ = 0;
  uint64_t k_qsa_idx_s2_ = 0;
  uint64_t k_qsa_hier_s1_ = 0;
  uint64_t k_qsa_hier_s1_topk_ = 0;
  uint64_t k_qsa_hier_s2_ = 0;
  uint64_t k_qsa_hier_s2_topk_ = 0;
  uint64_t k_moe_router_ = 0;
  uint64_t k_moe_plan256_ = 0;
  uint64_t k_moe_w13_t_ = 0;
  uint64_t k_moe_w2_t_ = 0;
  uint64_t k_moe_w13_w2_fused_ = 0;
  uint64_t k_moe_sum_k_ = 0;
  uint64_t k_ple_lookup_ = 0;
  uint64_t k_ple_conv_ = 0;
  uint64_t k_vocab_argmax_ = 0;
  uint64_t k_lm_epilogue_argmax_ = 0;
  uint64_t k_vocab_topk_ = 0;
  uint64_t k_mtp_advance_ = 0;
  uint64_t k_greedy_reject_ = 0;
  uint64_t k_topkp_reject_ = 0;
  uint64_t k_decode_prep_ = 0;
  uint32_t moe_direct_tk_ = 24u;
  bool use_fused_lm_argmax_ = true;
  uint32_t fused_moe_min_m_ = 2u;
  uint32_t fused_moe_max_cnt_ = 3u;
  bool use_fast_plan256_ = true;
  bool use_fused_moe_w13_w2_ = true;
  uint32_t shared_v_nk_ = 2048u;

  std::unordered_map<BucketKey, CachedChain, BucketHash> target_cache_;
  std::unordered_map<BucketKey, CachedChain, BucketHash> mtp_cache_;
  std::unordered_map<uint32_t, std::unique_ptr<DirectPlan>> lm_head_cache_;
  std::unordered_map<uint32_t, std::unique_ptr<DirectPlan>> lm_head_argmax_cache_;
  std::unordered_map<uint32_t, std::unique_ptr<DirectPlan>> argmax_cache_;
  std::unordered_map<FgdMidKey, CachedFgdMid, FgdMidHash> fgd_mid_cache_;

  // Double-buffered async staging slots (2 x 256 KiB pinned Host PMMU + 2 x 256 KiB persistent HBM)
  static constexpr uint32_t kAsyncSlots = 2;
  static constexpr uint32_t kAsyncHostSlotBytes = 256u * 1024u;
  static constexpr uint32_t kAsyncHostMetaOff = 0u;           // 1024 B (256 x i32)
  static constexpr uint32_t kAsyncPrepOff = 1024u;            // 32 KiB
  static constexpr uint32_t kAsyncHostOutOff = 33792u;        // 512 B (rej_sampled + rej_num_valid)
  static constexpr uint32_t kAsyncQmanStageOff = 34560u;      // ~221 KiB
  DirectHostBlock async_host_ring_{};
  DirectHbmBlock async_plan_hbm_[kAsyncSlots]{};
  uint64_t async_slot_ticket_[kAsyncSlots] = {0, 0};
  uint64_t async_step_seq_ = 0;
};

}  // namespace vllm_direct
