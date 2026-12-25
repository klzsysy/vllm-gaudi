// SPDX-License-Identifier: Apache-2.0
// Direct 3-Engine (5xEDMA || 2xMME Hardware 3D batch_gemm || 24xTPC) Hybrid SRAM-Hot GDN Prefill!
// B_c=16 Batched WY + Nilpotent-4 64x64 Inverse (100% SRAM) + Factored R_t/N_t Pinned-SRAM
// Recurrence (native even/odd FP32 state) + Native BF16 Add/Sub + Overlapped EDMA S_saved!
#pragma once

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "direct_runtime.hpp"

namespace vllm_direct {

inline bool gdn_sram4_enabled() {
  const char* e = std::getenv("VLLM_QWEN4_GDN_SRAM4");
  if (!e || e[0] == '\0') return false;
  return (e[0] == '1' || e[0] == 't' || e[0] == 'T');
}

inline bool gdn_scan4_enabled() {
  const char* e = std::getenv("VLLM_QWEN4_GDN_SCAN4");
  if (!e || e[0] == '\0') return false;
  return (e[0] == '1' || e[0] == 't' || e[0] == 'T');
}

struct DirectGdnRunStats {
  double build_us = 0.0;
  double exec_us = 0.0;
  double total_us = 0.0;
  uint32_t num_chunks = 0;
  uint32_t num_waves = 0;
  bool cache_hit = false;
};

class DirectSramGdnPrefill {
 public:
  DirectSramGdnPrefill(DirectRuntime& rt, const std::string& kernel_dir);

  void prewarm_mme_shapes();

  DirectGdnRunStats run(uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
                        uint64_t g_addr, uint64_t beta_addr,
                        uint64_t init_st_addr, uint64_t final_st_addr,
                        uint64_t out_addr, uint32_t T, bool has_init = false,
                        float q_scale = 0.08838834764831845f,
                        uint32_t Hk = 16, uint32_t HV = 32,
                        bool state_is_bf16 = false,
                        uint32_t snap_chunk = 0,
                        uint64_t snap_st_addr = 0) {
    return run_chained(q_addr, k_addr, v_addr, g_addr, beta_addr, init_st_addr,
                       final_st_addr, out_addr, T, has_init, q_scale, Hk, HV,
                       state_is_bf16, snap_chunk, snap_st_addr, nullptr);
  }

  DirectGdnRunStats run_chained(
      uint64_t q_addr, uint64_t k_addr, uint64_t v_addr, uint64_t g_addr,
      uint64_t beta_addr, uint64_t init_st_addr, uint64_t final_st_addr,
      uint64_t out_addr, uint32_t T, bool has_init, float q_scale, uint32_t Hk,
      uint32_t HV, bool state_is_bf16, uint32_t snap_chunk,
      uint64_t snap_st_addr, DirectChainSink* sink);

 private:
  struct CachedPlan {
    std::vector<std::unique_ptr<DirectPlan>> waves;
    std::vector<const DirectPlan*> wave_ptrs;
  };

  struct CacheKey {
    uint64_t q, k, v, g, beta, init_st, final_st, out, snap_st;
    uint32_t T;
    uint32_t flags;  // bit0=has_init, bit1=state_is_bf16, bit2=sram4, bit3=scan4
    uint32_t snap_chunk;
    bool operator==(const CacheKey& o) const {
      return q == o.q && k == o.k && v == o.v && g == o.g && beta == o.beta &&
             init_st == o.init_st && final_st == o.final_st && out == o.out &&
             snap_st == o.snap_st && T == o.T && flags == o.flags &&
             snap_chunk == o.snap_chunk;
    }
  };
  struct CacheKeyHash {
    size_t operator()(const CacheKey& x) const {
      uint64_t h = 14695981039346656037ull;
      auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
      mix(x.q); mix(x.k); mix(x.v); mix(x.g); mix(x.beta);
      mix(x.init_st); mix(x.final_st); mix(x.out); mix(x.snap_st);
      mix((uint64_t(x.T) << 4) | x.flags);
      mix(x.snap_chunk);
      return static_cast<size_t>(h);
    }
  };

  DirectRuntime& rt_;
  uint64_t k_pre_gb_ = 0;
  uint64_t k_load_norm_ = 0;
  uint64_t k_wy_inv16_a_ = 0;
  uint64_t k_diag1_poke_ = 0;
  uint64_t k_sub_bf16_ = 0;
  uint64_t k_pack_uw_ = 0;
  uint64_t k_state_upd_rn_ = 0;
  uint64_t k_tree_upd_ = 0;
  uint64_t k_state_upd_scan4_ = 0;
  uint64_t k_out_sum_ = 0;
  uint64_t k_state_io_ = 0;

  // Power-of-2 batch_gemm shapes for nb in {1, 2, 4, 8, 16} (index 0..4 = log2(nb))
  const MmeGemmProgram* p_qk_[5] = {};       // B=nb*16 [256,128]@[128,128]^T
  const MmeGemmProgram* p_inv64_[5] = {};    // B=nb*64 [64,64]@[64,64]
  const MmeGemmProgram* p_wy64_[5] = {};     // B=nb*32 [64,64]@[64,256]
  const MmeGemmProgram* p_sq_nn_[5] = {};    // B=nb*32 [128,128]@[128,128]
  const MmeGemmProgram* p_sq_tn_[5] = {};    // B=nb*32 [128,128]^T@[128,128]
  const MmeGemmProgram* p_sq_nt_[5] = {};    // B=nb*32 [128,128]@[128,128]^T

  uint64_t cache_gen_ = 0;
  std::unordered_map<CacheKey, CachedPlan, CacheKeyHash> plan_cache_;
};

}  // namespace vllm_direct
