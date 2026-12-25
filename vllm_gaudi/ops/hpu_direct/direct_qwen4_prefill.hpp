// SPDX-License-Identifier: Apache-2.0
// Direct 3-Engine (5xEDMA || 2xMME FP8/BF16 || 24xTPC) 40-Layer Qwen4-35B-A3B Prefill Engine!
// Zero-copy weight sharing with DirectQwen4DecodeEngine, 44-46 MiB SRAM ping-pong per stage,
// 2 MiB THP Host PMMU Layer 1 PLE support, and 0 ms cold compile across 1..512K context!
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "direct_fp8_dense.hpp"
#include "direct_gdn_prefill.hpp"
#include "direct_moe_prefill.hpp"
#include "direct_qsa_prefill.hpp"
#include "direct_qwen4_decode.hpp"
#include "direct_runtime.hpp"

namespace vllm_direct {

inline bool prefill_chain_enabled() {
  const char* e = std::getenv("VLLM_QWEN4_PREFILL_CHAIN");
  if (!e || e[0] == '\0') return true;
  return !(e[0] == '0' || e[0] == 'f' || e[0] == 'F');
}

struct DirectPrefillSeq {
  uint32_t tok_offset = 0;         // start index in packed [T, ...] batch
  uint32_t tok_len = 0;            // number of tokens in this sequence's chunk
  uint32_t lpos_start = 0;         // logical start position (0 for fresh prompt, >0 for chunked prefill)
  bool has_init = false;           // true if resuming state from load slots (chunked prefill)
  uint32_t max_blks = 0;           // width of qsa_bt_row / shadow_bt_row
  uint32_t active_blks = 0;        // (lpos_start + tok_len + 127) / 128
  uint64_t qsa_bt_row = 0;         // [max_blks] INT32 (HBM address of this sequence's block table row)
  uint64_t shadow_bt_row = 0;      // [max_blks] INT32 (0 or == qsa_bt_row if physical blocks map directly!)
  std::array<uint32_t, 4> gdn_load_slots = {0, 0, 0, 0};   // per GDN hybrid cache group (0..3)
  std::array<uint32_t, 4> gdn_store_slots = {0, 0, 0, 0};  // per GDN hybrid cache group (0..3)
  uint32_t qsa_load_slot = 0;
  uint32_t qsa_store_slot = 0;
  uint32_t ple_load_slot = 0;
  uint32_t ple_store_slot = 0;
  bool ple_has_init = false;
  int32_t req_tail_id = -1;        // Path-1 active-tail request slot (-1 => auto si fallback, <= -2 => direct FP8 without tail ring)
  // Optional mid-chunk 128-aligned recurrent state snapshot (eliminates 2-step tail splitting!):
  // When 128 <= snap_tok_len < tok_len and (snap_tok_len % 128) == 0 and snap_ckpt_base != 0,
  // captures all 84 recurrent slices at snap_tok_len directly into snap_ckpt_base in-flight.
  uint32_t snap_tok_len = 0;
  uint64_t snap_ckpt_base = 0;
};

struct DirectPrefillStepArgs {
  uint32_t T = 0;                  // total tokens in packed batch (1..8192)
  bool is_mrope3 = true;           // true if positions is [3, T], false if [T]
  bool use_inputs_embeds = false;  // true for VLM inputs_embeds
  bool return_multi_hidden = true; // true when MTP needs final 4-stream multi_hidden

  uint64_t input_ids = 0;          // [T] INT32
  uint64_t inputs_embeds = 0;      // [T, 2048] BF16 (when use_inputs_embeds)
  uint64_t positions = 0;          // [3, T] or [T] INT32
  uint64_t slot_mapping = 0;       // [T] INT32 (BF16 paged KV cache slots)
  uint64_t fp8_slot_mapping = 0;   // [T] INT32 (0 => reuse slot_mapping directly!)

  uint64_t sample_hidden_out = 0;  // [T, 2048] BF16
  uint64_t multi_hidden_out = 0;   // [T, 8192] BF16 (optional)

  std::vector<DirectPrefillSeq> seqs;
};

struct DirectPrefillStats {
  double total_ms = 0.0;
  double hc_ms = 0.0;
  double gdn_ms = 0.0;
  double qsa_ms = 0.0;
  double moe_ms = 0.0;
  double ple_ms = 0.0;
  double other_ms = 0.0;
};

class DirectQwen4PrefillEngine {
 public:
  // scratch_addr / scratch_bytes: reusable PyTorch HPU scratch pool (>= 1024 MiB for T_max = 8192).
  DirectQwen4PrefillEngine(DirectRuntime& rt, const std::string& kernel_dir,
                           const DirectQwen4ModelConfig& cfg,
                           uint64_t scratch_addr, uint64_t scratch_bytes,
                           uint32_t max_tokens = 8192);

  // Prewarm ALL MME shapes needed for 0 ms cold compile across Dense/HC/GDN/QSA/MoE!
  void prewarm_prefill_mme_shapes();

  // Execute full 40-layer + Layer 1 PLE + Final HC prefill pass!
  DirectPrefillStats run_prefill_step(const DirectPrefillStepArgs& args);

  // Total 64B-aligned byte size of a mid-chunk recurrent checkpoint snapshot slot.
  uint64_t snap_ckpt_total_bytes() const { return snap_ckpt_total_bytes_; }

  static uint64_t required_scratch_bytes(uint32_t max_tokens = 8192);

 private:
  struct HbmLayout {
    // Persistent across layers (~199 MiB for T_max = 8192)
    uint64_t h_hyper = 0;          // [T_max, 8192] BF16
    uint64_t h_x = 0;              // [T_max, 2048] BF16 (debug / fallback)
    uint64_t h_x_fp8 = 0;          // [T_max, 2048] FP8 (fused HC output -> direct 5xEDMA to MME / MoE!)
    uint64_t h_x_sc = 0;           // [T_max] FP32 (fused HC per-row FP8 scale)
    uint64_t h_prev_out = 0;       // [T_max, 2048] BF16
    uint64_t h_prev_inj = 0;       // [T_max, 4] BF16
    uint64_t h_cs = 0;             // [T_max, 128] FP32
    uint64_t h_vis = 0;            // [T_max] INT32
    uint64_t h_mrope_pos = 0;      // [T_max, 3] INT32
    uint64_t h_gdn_st_io = 0;      // [32, 128, 128] FP32 (2 MiB fixed-addr GDN state IO!)
    uint64_t h_gdn_st_snap = 0;    // [32, 128, 128] FP32 (2 MiB mid-chunk GDN snapshot IO!)
    uint64_t h_qsa_part_amax = 0;  // [24, 2] FP32
    uint64_t h_qsa_tile_loc0 = 0;  // [64] INT32
    uint64_t h_qsa_tile_endg = 0;  // [64] INT32
    uint64_t h_qsa_q_pos = 0;      // [T_max + 128] INT32
    uint64_t h_qsa_out_gids = 0;   // [64, 768] INT32
    uint64_t h_qsa_out_slots = 0;  // [64, 768] INT32
    uint64_t h_ple_aux = 0;        // [64] INT32 (load_slot / has_init / act_len / out_hist)
    uint64_t h_dummy = 0;          // 4 KiB

    // Union Block Scratch (GDN / QSA / PLE / MoE)
    // GDN
    uint64_t h_qkvz_ba = 0;        // [T_max, 12416] BF16
    uint64_t h_gdn_q = 0;          // [T_max, 2048] BF16
    uint64_t h_gdn_k = 0;          // [T_max, 2048] BF16
    uint64_t h_gdn_v = 0;          // [T_max, 4096] BF16
    uint64_t h_gdn_g = 0;          // [T_max, 32] FP32
    uint64_t h_gdn_beta = 0;       // [T_max, 32] FP32
    uint64_t h_gdn_out = 0;        // [T_max, 4096] BF16
    uint64_t h_attn_out = 0;       // [T_max, 4096] BF16

    // QSA
    uint64_t h_qkv_idx = 0;        // [T_max, 9856] BF16
    uint64_t h_q_rope = 0;         // [T_max + 128, 16, 256] BF16
    uint64_t h_k_rope = 0;         // [T_max, 2, 256] BF16
    uint64_t h_gate = 0;           // [T_max, 16, 256] BF16
    uint64_t h_idx_q = 0;          // [T_max + 128, 4, 128] BF16
    uint64_t h_idx_k = 0;          // [T_max, 128] BF16
    uint64_t h_qsa_sdpa_out = 0;   // [T_max + 128, 16, 256] BF16
    uint64_t h_qsa_attn_out = 0;   // [T_max, 16, 256] BF16
    uint64_t h_q_rope_tmp = 0;     // [T_max + 128, 16, 256] BF16 (multi-seq unaligned zero-pad)
    uint64_t h_idx_q_tmp = 0;      // [T_max + 128, 4, 128] BF16 (multi-seq unaligned zero-pad)

    // PLE
    uint64_t h_ple_emb = 0;        // [T_max, 2048] BF16
    uint64_t h_ple_kv = 0;         // [T_max, 10240] BF16
    uint64_t h_ple_gated = 0;      // [T_max, 8192] BF16
    uint64_t h_ple_conv_in = 0;    // [T_max, 8192] BF16
    uint64_t h_ple_conv_out = 0;   // [T_max, 8192] BF16

    // MoE
    uint64_t h_rt_se = 0;          // [T_max, 1408] BF16
    uint64_t h_topk_ids = 0;       // [T_max, 8] INT32
    uint64_t h_topk_wt = 0;        // [T_max, 8] BF16
    uint64_t h_se_act = 0;         // [T_max, 512] BF16
    uint64_t h_se_gate = 0;        // [T_max, 1] BF16
    uint64_t h_routed_out = 0;     // [T_max, 2048] BF16
    DirectMoeScratchAddrs moe_sc{};
  };

  struct QsaSeqMeta {
    uint32_t tile_off = 0;
    uint32_t n_tiles = 0;
    uint32_t qpos_off = 0;
    uint32_t T_pad = 0;
  };
  struct SubTimings {
    double gdn_qkvz = 0, gdn_pre = 0, gdn_core = 0, gdn_post = 0, gdn_out = 0;
    double qsa_qkv = 0, qsa_pre = 0, qsa_idx = 0, qsa_sdpa = 0, qsa_gate = 0, qsa_o = 0;
    double moe_rt = 0, moe_rse = 0, moe_core = 0, moe_se = 0;
    double moe_prep = 0, moe_d2h = 0, moe_build = 0, moe_exec = 0;
  };

  void setup_hbm_layout(uint64_t base, uint64_t bytes);
  void init_snap_ckpt_layout();
  void run_prologue(const DirectPrefillStepArgs& args,
                    std::vector<QsaSeqMeta>& qsa_meta,
                    DirectChainSink* sink = nullptr);
  void run_ple_layer(const DirectPrefillStepArgs& args,
                     DirectChainSink* sink = nullptr);
  void run_gdn_layer(uint32_t li, const DirectLayerWeights& lw,
                     const DirectPrefillStepArgs& args, SubTimings* sub,
                     DirectChainSink* sink = nullptr);
  void run_qsa_layer(uint32_t li, const DirectLayerWeights& lw,
                     const DirectPrefillStepArgs& args,
                     const std::vector<QsaSeqMeta>& qsa_meta, SubTimings* sub,
                     DirectChainSink* sink = nullptr);
  void run_moe_layer(const DirectLayerWeights& lw, uint32_t T, SubTimings* sub,
                     DirectChainSink* sink = nullptr);

  DirectRuntime& rt_;
  DirectQwen4ModelConfig cfg_;
  uint32_t max_tokens_ = 8192;
  HbmLayout hm_{};

  DirectFp8Dense fp8_dense_;
  DirectSramGdnPrefill gdn_prefill_;
  DirectSramQsaPrefill qsa_prefill_;
  DirectRollingSramMoE moe_prefill_;

  uint64_t k_embed_init_ = 0;
  uint64_t k_mrope_kv_ = 0;
  uint64_t k_hc_fuse_ = 0;
  uint64_t k_qk_norm_rope_ = 0;
  uint64_t k_ple_gate_ = 0;
  uint64_t k_ple_lookup_ = 0;
  uint64_t k_state_scat_ = 0;
  uint64_t k_gdn_glue_ = 0;
  uint64_t k_gdn_conv1d_ = 0;
  uint64_t k_gdn_ba_ = 0;
  uint64_t k_gdn_norm_fp8_ = 0;
  uint64_t k_qsa_glue_ = 0;
  uint64_t k_qsa_kv_fp8_blk_ = 0;
  uint64_t k_router_se_ = 0;

  struct GlueCacheKey {
    uint64_t k0 = 0, k1 = 0, k2 = 0, k3 = 0;
    bool operator==(const GlueCacheKey& o) const {
      return k0 == o.k0 && k1 == o.k1 && k2 == o.k2 && k3 == o.k3;
    }
  };
  struct GlueCacheKeyHash {
    size_t operator()(const GlueCacheKey& k) const {
      uint64_t h = 0x2545f4914f6cdd1dull;
      auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
      mix(k.k0); mix(k.k1); mix(k.k2); mix(k.k3);
      return static_cast<size_t>(h);
    }
  };
  void sync_glue_cache_gen();

  uint64_t cache_gen_ = 0;
  std::unordered_map<uint32_t, std::unique_ptr<DirectPlan>> router_se_cache_;
  std::unordered_map<GlueCacheKey, std::unique_ptr<DirectPlan>, GlueCacheKeyHash> glue_cache_;
  bool verbose_ = false;

  // Byte offsets within a contiguous recurrent checkpoint slot (matching Qwen4SparsePrefixConnector):
  std::vector<uint64_t> snap_gdn_conv_off_;
  std::vector<uint64_t> snap_gdn_ssm_off_;
  std::vector<uint64_t> snap_qsa_raw_off_;
  std::vector<uint64_t> snap_qsa_pos_off_;
  uint64_t snap_ple_conv_off_ = 0;
  uint64_t snap_ple_hist_off_ = 0;
  uint64_t snap_mtp_ring_off_ = 0;
  uint32_t snap_mtp_ring_bytes_ = 0;
  uint64_t snap_ckpt_total_bytes_ = 0;
};

}  // namespace vllm_direct
