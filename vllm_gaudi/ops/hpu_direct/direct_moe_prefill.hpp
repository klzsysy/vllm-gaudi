// SPDX-License-Identifier: Apache-2.0
// Direct 3-Engine (5xEDMA || 2xMME || 24xTPC) 44 MiB Rolling-SRAM FP8 MoE engine.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>

#include "direct_runtime.hpp"

namespace vllm_direct {

struct DirectMoeScratchAddrs {
  uint64_t x_fp8 = 0;         // [T, H] FP8
  uint64_t x_scale = 0;       // [T] FP32
  uint64_t x_perm_fp8 = 0;    // [TK_pad, H] FP8
  uint64_t x_perm_scale = 0;  // [TK_pad] FP32 (HBM fallback if TK_pad > SRAM meta budget)
  uint64_t act_fp8 = 0;       // [TK_pad, I] FP8
  uint64_t wt_perm = 0;       // [TK_pad] FP32 (HBM fallback)
  uint64_t src_tk = 0;        // [TK_pad] INT32 (HBM fallback)
  uint64_t y2_bf16 = 0;       // [TK_pad, H] BF16 (holds gu_bf16 in Phase 1, y2_bf16 in Phase 2!)
  uint64_t y_partials = 0;    // [T*K, H] BF16 (destination for overlapped posted scatter -> sum_k!)
  uint32_t tk_pad_cap = 0;
};

struct DirectMoeRunStats {
  double prep_us = 0.0;
  double d2h_us = 0.0;
  double build_us = 0.0;
  double exec_us = 0.0;
  double total_us = 0.0;
  uint32_t active_experts = 0;
  uint32_t total_slices = 0;
  uint32_t total_waves = 0;
  uint32_t total_padded_rows = 0;
};

struct DirectSeOverlay {
  uint64_t se_act_fp8 = 0;    // [T, I] FP8 (pre-quantized SharedExpert SwiGLU activation)
  uint64_t se_act_sc = 0;     // [T] FP32
  uint64_t w_se_dn_fp8 = 0;   // [H, I] FP8 (row-major transposed weight)
  uint64_t w_se_dn_sc = 0;    // [H] FP32
  uint64_t se_gate = 0;       // [T, 1] BF16 (pre-sigmoid gate)
};

class DirectRollingSramMoE {
 public:
  DirectRollingSramMoE(DirectRuntime& rt, const std::string& kernel_dir);

  // Pre-warm MME descriptor cache for all bucket heights {32, 64, ..., 512}
  // for (H, I) so runtime execution has 0 ms compile overhead!
  void prewarm_mme_buckets(uint32_t H = 2048, uint32_t I = 512,
                           uint32_t tile_step = 32, uint32_t max_tile = 512);

  // Execute one 256-expert FP8 MoE layer (transposed weights [E, H, 2I] & [E, I, H])
  // using 5xEDMA || 2xMME || 24xTPC across 44 MiB Rolling-SRAM!
  DirectMoeRunStats run(uint64_t x_bf16_addr, uint64_t topk_ids_addr,
                        uint64_t topk_wt_addr, uint64_t w13_fp8_addr,
                        uint64_t w13_scale_addr, uint64_t w2_fp8_addr,
                        uint64_t w2_scale_addr, uint64_t out_bf16_addr,
                        const DirectMoeScratchAddrs& scratch, uint32_t T,
                        uint32_t H = 2048, uint32_t I = 512, uint32_t E = 256,
                        uint32_t K = 8, float fp8_max = 224.0f,
                        uint32_t tile_step = 32, uint32_t max_tile = 512,
                        bool x_is_prequant = false,
                        uint64_t w13_scale_bf_addr = 0,
                        uint64_t w2_scale_bf_addr = 0);

  // Same as run(), additionally overlapping SharedExpert down_proj (in idle
  // sram_half[1]) with async gather_x + CPU moe_plan_ build and accumulating
  // routed experts directly onto SharedExpert output inside direct_moe_sum_k!
  DirectMoeRunStats run_with_se(
      uint64_t x_bf16_addr, uint64_t topk_ids_addr, uint64_t topk_wt_addr,
      uint64_t w13_fp8_addr, uint64_t w13_scale_addr, uint64_t w2_fp8_addr,
      uint64_t w2_scale_addr, uint64_t out_bf16_addr,
      const DirectMoeScratchAddrs& scratch, uint32_t T,
      const DirectSeOverlay& se, uint32_t H = 2048, uint32_t I = 512,
      uint32_t E = 256, uint32_t K = 8, float fp8_max = 224.0f,
      uint32_t tile_step = 32, uint32_t max_tile = 512,
      bool x_is_prequant = false, uint64_t w13_scale_bf_addr = 0,
      uint64_t w2_scale_bf_addr = 0);

 private:
  DirectMoeRunStats run_impl(
      uint64_t x_bf16_addr, uint64_t topk_ids_addr, uint64_t topk_wt_addr,
      uint64_t w13_fp8_addr, uint64_t w13_scale_addr, uint64_t w2_fp8_addr,
      uint64_t w2_scale_addr, uint64_t out_bf16_addr,
      const DirectMoeScratchAddrs& scratch, uint32_t T,
      const DirectSeOverlay& se, uint32_t H, uint32_t I, uint32_t E,
      uint32_t K, float fp8_max, uint32_t tile_step, uint32_t max_tile,
      bool x_is_prequant, uint64_t w13_scale_bf_addr,
      uint64_t w2_scale_bf_addr);

  DirectRuntime& rt_;
  uint64_t k_quant_hist_ = 0;
  uint64_t k_prefix_plan_ = 0;
  uint64_t k_gather_x_ = 0;
  uint64_t k_swiglu_flat_ = 0;
  uint64_t k_w2_scatter_flat_ = 0;
  uint64_t k_sum_k_ = 0;
  uint64_t k_fp8_epi_ = 0;
  // O(1) pre-cached MME program pointers for buckets m = 32..512 step 32 (index 1..16).
  const MmeGemmProgram* w13_progs_[17] = {};
  const MmeGemmProgram* w2_progs_[17] = {};
  uint32_t cached_H_ = 0;
  uint32_t cached_I_ = 0;

  struct PrepCacheKey {
    uint64_t x, ids, wt, x_fp8, x_sc, x_perm, w13_sc, w2_sc;
    uint64_t se_act_fp8, se_act_sc, se_w_fp8, se_w_sc, se_gate, out_bf;
    uint32_t T, H, I, E, K, fp8_u32, tile_step, max_tile, tk_pad_bound, flags;
    bool operator==(const PrepCacheKey& o) const {
      return x == o.x && ids == o.ids && wt == o.wt && x_fp8 == o.x_fp8 &&
             x_sc == o.x_sc && x_perm == o.x_perm && w13_sc == o.w13_sc &&
             w2_sc == o.w2_sc && se_act_fp8 == o.se_act_fp8 &&
             se_act_sc == o.se_act_sc && se_w_fp8 == o.se_w_fp8 &&
             se_w_sc == o.se_w_sc && se_gate == o.se_gate &&
             out_bf == o.out_bf && T == o.T && H == o.H && I == o.I &&
             E == o.E && K == o.K && fp8_u32 == o.fp8_u32 &&
             tile_step == o.tile_step && max_tile == o.max_tile &&
             tk_pad_bound == o.tk_pad_bound && flags == o.flags;
    }
  };
  struct PrepCacheKeyHash {
    size_t operator()(const PrepCacheKey& k) const {
      uint64_t h = 0x2545f4914f6cdd1dull;
      auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
      mix(k.x); mix(k.ids); mix(k.wt); mix(k.x_fp8); mix(k.x_sc);
      mix(k.x_perm); mix(k.w13_sc); mix(k.w2_sc);
      mix(k.se_act_fp8); mix(k.se_act_sc); mix(k.se_w_fp8); mix(k.se_w_sc);
      mix(k.se_gate); mix(k.out_bf);
      mix((uint64_t(k.T) << 32) | k.tk_pad_bound);
      mix((uint64_t(k.fp8_u32) << 32) | (k.tile_step << 16) | k.max_tile);
      mix(k.flags);
      return static_cast<size_t>(h);
    }
  };
  uint64_t cache_gen_ = 0;
  std::unordered_map<PrepCacheKey, std::unique_ptr<DirectPlan>, PrepCacheKeyHash> prep_hist_cache_;
  std::unordered_map<PrepCacheKey, std::unique_ptr<DirectPlan>, PrepCacheKeyHash> prep_gather_cache_;

  // Persistent reusable plan & scratch vectors (0 heap allocs/frees across all 40 MoE layers!).
  DirectPlan moe_plan_;
  struct ExpertSlice {
    uint32_t eid;
    uint32_t src_row_off;
    uint32_t m_real;
    uint32_t m_pad;
  };
  struct ExpRange {
    uint32_t e0;
    uint32_t e1;
    uint32_t sl_beg;
    uint32_t sl_end;
  };
  std::vector<ExpertSlice> slices_;
  std::vector<ExpRange> r13_;
  std::vector<ExpRange> r2_;
  std::vector<SyncToken> tk_w13_;
  std::vector<SyncToken> tk_w2_;
  std::vector<std::pair<uint32_t, SyncToken>> sw_chunks_;
  std::vector<uint32_t> sort_idx_;
  std::vector<SyncToken> edma_waits_;
  std::vector<SyncToken> mme_waits_;
  std::vector<DirectPlan::MmeGemmProgItem> gemms_;
};

}  // namespace vllm_direct
