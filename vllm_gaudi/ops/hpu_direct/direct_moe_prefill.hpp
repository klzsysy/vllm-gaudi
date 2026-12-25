// SPDX-License-Identifier: Apache-2.0
// Direct 3-Engine (5xEDMA || 2xMME || 24xTPC) FP8 MoE Prefill Engine:
//   - Default (VLLM_QWEN4_MOE_SINGLE_STAGE=0): Two-Stage 44 MiB Rolling-SRAM FP8 MoE (~8.7-9.1 ms faster/8K).
//   - P2.3 Optional (VLLM_QWEN4_MOE_SINGLE_STAGE=1): Single-Stage 48 MiB SRAM Fused MoE
//     (2 x 12.0 MiB shared active-only 5-EDMA balanced weight banks [kB13=6 W13 / kB2=12 W2]
//      + 2 x 2304-row in-place aliased SuperWave activation sub-slots;
//      0 HBM gu_bf16/act_fp8/y2_bf16 traffic, >1.16 GiB HBM scratch saved at 32K!).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "direct_runtime.hpp"

namespace vllm_direct {

inline bool moe_single_stage_enabled() {
  const char* e = std::getenv("VLLM_QWEN4_MOE_SINGLE_STAGE");
  if (!e || e[0] == '\0') return false;
  return (e[0] == '1' || e[0] == 't' || e[0] == 'T');
}

struct DirectMoeScratchAddrs {
  uint64_t x_fp8 = 0;         // [T, H] FP8
  uint64_t x_scale = 0;       // [T] FP32
  uint64_t x_perm_fp8 = 0;    // [TK_pad, H] FP8
  uint64_t x_perm_scale = 0;  // [TK_pad] FP32 (HBM fallback if TK_pad > SRAM meta budget)
  uint64_t act_fp8 = 0;       // [TK_pad, I] FP8 (0 when VLLM_QWEN4_MOE_SINGLE_STAGE=1!)
  uint64_t wt_perm = 0;       // [TK_pad] FP32 (HBM fallback)
  uint64_t src_tk = 0;        // [TK_pad] INT32 (HBM fallback)
  uint64_t y2_bf16 = 0;       // [TK_pad, H] BF16 (0 when VLLM_QWEN4_MOE_SINGLE_STAGE=1!)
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

struct DirectMoeStepContext {
  bool single_stage = true;
  bool x_is_prequant = false;
  bool has_bf_scales = false;
  bool stage_meta_sram = false;
  bool has_se = false;
  uint32_t T = 0, H = 2048, I = 512, E = 256, K = 8;
  uint32_t tile_step = 32, max_tile = 512, kB = 6, kB2 = 12, M_sub = 2304;
  uint32_t tk_pad_bound = 0;
  float fp8_max = 224.0f;

  uint64_t x_bf16_addr = 0, topk_ids_addr = 0, topk_wt_addr = 0;
  uint64_t w13_fp8_addr = 0, w13_scale_addr = 0;
  uint64_t w2_fp8_addr = 0, w2_scale_addr = 0;
  uint64_t w13_scale_bf_addr = 0, w2_scale_bf_addr = 0;
  uint64_t out_bf16_addr = 0;
  DirectMoeScratchAddrs sc{};
  DirectSeOverlay se{};

  // SRAM layout addresses
  uint64_t sram_half[2] = {0, 0};
  uint64_t s_w_bank[3] = {0, 0, 0};
  uint64_t s_w13[2] = {0, 0};
  uint64_t s_w2[2] = {0, 0};
  uint64_t s_hist = 0;
  uint64_t s_cnt = 0;
  uint64_t s_core_off = 0;
  uint64_t s_row_off = 0;
  uint64_t s_w13_sc_bf = 0;
  uint64_t s_w2_sc_bf = 0;
  uint64_t s_buf_bf16[2] = {0, 0};
  uint64_t s_act_fp8[2] = {0, 0};
  uint64_t s_act_sc[2] = {0, 0};
  uint64_t s_se_dummy = 0;
  uint64_t gx_ids_addr = 0, gx_wt_addr = 0, gx_xsc_addr = 0;
  uint64_t x_perm_sc_addr = 0, wt_perm_addr = 0, src_tk_addr = 0, act_sc_addr = 0;
};

class DirectRollingSramMoE {
 public:
  DirectRollingSramMoE(DirectRuntime& rt, const std::string& kernel_dir);

  // Pre-warm MME descriptor cache for all bucket heights {32, 64, ..., 512}
  // for (H, I) so runtime execution has 0 ms compile overhead!
  void prewarm_mme_buckets(uint32_t H = 2048, uint32_t I = 512,
                           uint32_t tile_step = 32, uint32_t max_tile = 512);

  // Execute one 256-expert FP8 MoE layer (transposed weights [E, H, 2I] & [E, I, H])
  // using 5xEDMA || 2xMME || 24xTPC across 48 MiB Single-Stage (or 44 MiB 2-Stage) SRAM!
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

  // Same as run(), additionally overlapping SharedExpert down_proj (in idle weight bank 1)
  // with async gather_x + CPU moe_plan_ build and accumulating routed experts directly onto
  // SharedExpert output inside direct_moe_sum_k!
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

  // Split chainable Phase 0A + Phase 0B/Core entrypoints for P2.2 zero-drain prefill chaining:
  //   1) enqueue_prep_hist() sets up the 48 MiB SRAM layout and appends (or runs if sink==nullptr)
  //      `moe_prep_hist` (quant_hist + prefix_plan + scale/meta SRAM staging), returning `s_cnt`.
  //   2) finish_after_cnt_d2h() takes the D2H'd `cnt_host[256]`, launches `moe_prep_gather[_se]`
  //      asynchronously on hardware, builds the Single-Stage (or 2-Stage) MoE plan(s) on CPU in
  //      parallel, and stages them into `sink` (`pre_h2d` + `plans`) for chaining into Layer li+1!
  DirectMoeStepContext enqueue_prep_hist(
      uint64_t x_bf16_addr, uint64_t topk_ids_addr, uint64_t topk_wt_addr,
      uint64_t w13_fp8_addr, uint64_t w13_scale_addr, uint64_t w2_fp8_addr,
      uint64_t w2_scale_addr, uint64_t out_bf16_addr,
      const DirectMoeScratchAddrs& scratch, uint32_t T,
      const DirectSeOverlay& se, uint32_t H, uint32_t I, uint32_t E,
      uint32_t K, float fp8_max, uint32_t tile_step, uint32_t max_tile,
      bool x_is_prequant, uint64_t w13_scale_bf_addr,
      uint64_t w2_scale_bf_addr, DirectChainSink* sink);

  void finish_after_cnt_d2h(
      const DirectMoeStepContext& ctx, const int32_t* cnt_host,
      DirectChainSink* sink, DirectMoeRunStats* stats = nullptr);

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

  uint32_t build_single_stage_plans(
      const DirectMoeStepContext& ctx, const uint32_t* exp_slice_beg,
      uint32_t cur_row);
  void build_two_stage_plan(
      const DirectMoeStepContext& ctx, const uint32_t* exp_slice_beg,
      const uint32_t* exp_row_beg, uint32_t cur_row, DirectPlan& plan);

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

  // Persistent reusable plan pool & scratch vectors (0 heap allocs/frees across all 40 MoE layers!).
  DirectPlan moe_plan_;
  std::vector<std::unique_ptr<DirectPlan>> moe_wave_plans_;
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
  struct WeightChunk {
    uint32_t sl_beg = 0;
    uint32_t sl_end = 0;
    uint32_t m_pad = 0;
    uint32_t n_exp = 0;
    uint16_t last_eid = 0;
  };
  struct ActWave {
    uint32_t sl_beg = 0;
    uint32_t sl_end = 0;
    uint32_t row_beg = 0;
    uint32_t row_end = 0;
    uint32_t e_beg = 0;
    uint32_t e_end = 0;
  };
  struct WaveSubBatch {
    uint32_t wave_idx = 0;
    uint32_t sl_beg = 0;
    uint32_t sl_end = 0;
    uint32_t n_exp = 0;
    uint32_t bank_id = 0;  // 0,1 = s_w13[0..1]; 2,3 = s_w2[0..1]
    uint16_t e_list[12] = {};
    bool is_w2 = false;
    bool is_wave_first = false;
    bool is_wave_last = false;
  };
  std::vector<ExpertSlice> slices_;
  std::vector<ExpRange> r13_;
  std::vector<ExpRange> r2_;
  std::vector<WeightChunk> chunks_;
  std::vector<ActWave> waves_;
  std::vector<WaveSubBatch> sbs_;
  std::vector<uint32_t> pair_sb_beg_;
  std::vector<EdmaCopyItem> raw_edma_segs_;
  std::array<std::vector<EdmaCopyItem>, kNumEdmaEngines> per_eng_edma_;
  std::vector<SyncToken> tk_w13_;
  std::vector<SyncToken> tk_w2_;
  std::vector<SyncToken> tk_edma_sb_;
  std::vector<SyncToken> tk_m1_wave_;
  std::vector<SyncToken> tk_t1_wave_;
  std::vector<SyncToken> tk_m2_wave_;
  std::vector<SyncToken> tk_t2_wave_;
  std::vector<std::pair<uint32_t, SyncToken>> sw_chunks_;
  std::vector<uint32_t> sort_idx_;
  std::vector<SyncToken> edma_waits_;
  std::vector<SyncToken> mme_waits_;
  std::vector<DirectPlan::MmeGemmProgItem> gemms_;
};

}  // namespace vllm_direct
