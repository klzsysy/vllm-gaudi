// SPDX-License-Identifier: Apache-2.0
// Direct 3-Engine (2xMME FP8 || 24xTPC) 48 MiB SRAM Dense Linear, SharedExpert, and HyperConnection!
// Shared foundation for BOTH M2.4 (40L Direct Prefill) AND Step 4 (40L Direct Continuous-Batched Decode).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "direct_runtime.hpp"

namespace vllm_direct {

struct DirectDenseRunStats {
  double build_us = 0.0;
  double exec_us = 0.0;
  double total_us = 0.0;
  uint32_t num_waves = 0;
};

class DirectFp8Dense {
 public:
  DirectFp8Dense(DirectRuntime& rt, const std::string& kernel_dir);

  void prewarm_qwen4_prefill_shapes();

  // On-device per-channel FP8 E4M3 quantization of BF16 weight [N, K] -> W_fp8 [N, K] + W_scale [N].
  // K must be a multiple of 256.
  DirectDenseRunStats quantize_weight_fp8(
      uint64_t w_bf16_addr, uint64_t w_fp8_addr, uint64_t w_scale_addr,
      uint32_t N, uint32_t K, float fp8_max = 224.0f, bool native_f8 = true);

  // 2-Slot SRAM Ping-Pong FP8 Dense Linear: out[M, N] = bf16((x[M, K] @ W[N, K]^T) * extra_scale).
  // K % 256 == 0, N % 128 == 0. Supports arbitrary M >= 1 (pads M_mme cleanly inside SRAM!).
  DirectDenseRunStats run_linear_fp8(
      uint64_t x_bf16_addr, uint64_t w_fp8_addr, uint64_t w_scale_addr,
      uint64_t out_bf16_addr, uint32_t M, uint32_t K, uint32_t N,
      float extra_scale = 1.0f, float fp8_max = 224.0f, bool linear_f8 = false) {
    return run_linear_fp8_chained(x_bf16_addr, w_fp8_addr, w_scale_addr,
                                  out_bf16_addr, M, K, N, extra_scale, fp8_max,
                                  linear_f8, nullptr);
  }
  DirectDenseRunStats run_linear_fp8_chained(
      uint64_t x_bf16_addr, uint64_t w_fp8_addr, uint64_t w_scale_addr,
      uint64_t out_bf16_addr, uint32_t M, uint32_t K, uint32_t N,
      float extra_scale, float fp8_max, bool linear_f8,
      DirectChainSink* sink);

  // 3-Engine (5xEDMA || 2xMME || 24xTPC) Ping-Pong FP8 Dense Linear from pre-quantized HBM FP8 input!
  // Eliminates quant_rows TPC kernel completely when upstream op (e.g. fused HC) already wrote x_fp8 + x_sc!
  DirectDenseRunStats run_linear_fp8_prequant(
      uint64_t x_fp8_addr, uint64_t x_sc_addr,
      uint64_t w_fp8_addr, uint64_t w_scale_addr,
      uint64_t out_bf16_addr, uint32_t M, uint32_t K, uint32_t N,
      float extra_scale = 1.0f, float fp8_max = 224.0f) {
    return run_linear_fp8_prequant_chained(x_fp8_addr, x_sc_addr, w_fp8_addr,
                                           w_scale_addr, out_bf16_addr, M, K, N,
                                           extra_scale, fp8_max, nullptr);
  }
  DirectDenseRunStats run_linear_fp8_prequant_chained(
      uint64_t x_fp8_addr, uint64_t x_sc_addr,
      uint64_t w_fp8_addr, uint64_t w_scale_addr,
      uint64_t out_bf16_addr, uint32_t M, uint32_t K, uint32_t N,
      float extra_scale, float fp8_max, DirectChainSink* sink);

  // 2-Slot SRAM Ping-Pong FP8 Dense Linear + SharedExpert Sigmoid-Gated Residual Add!
  //   out[M, N] = routed_out[M, N] + sigmoid(se_gate[M, 1]) * (x[M, K] @ W[N, K]^T)
  DirectDenseRunStats run_linear_fp8_se_add(
      uint64_t x_bf16_addr, uint64_t w_fp8_addr, uint64_t w_scale_addr,
      uint64_t se_gate_addr, uint64_t routed_out_addr, uint64_t out_bf16_addr,
      uint32_t M, uint32_t K, uint32_t N, float fp8_max = 224.0f);

  // 3-Engine (5xEDMA || 2xMME || 24xTPC) Ping-Pong SharedExpert Down + Sigmoid Gate + Residual Add
  // from pre-quantized HBM FP8 input (skips quant_rows completely when router_se fused FP8 quant!).
  DirectDenseRunStats run_linear_fp8_se_add_prequant(
      uint64_t x_fp8_addr, uint64_t x_sc_addr,
      uint64_t w_fp8_addr, uint64_t w_scale_addr,
      uint64_t se_gate_addr, uint64_t routed_out_addr, uint64_t out_bf16_addr,
      uint32_t M, uint32_t K, uint32_t N, float fp8_max = 224.0f);
  //   out[M, H] = routed_out[M, H] + sigmoid(se_gate[M, 1]) * ((silu(gate) * up) @ W_down^T)
  DirectDenseRunStats run_shared_expert_fp8(
      uint64_t x_bf16_addr, uint64_t w_gu_fp8_addr, uint64_t w_gu_scale_addr,
      uint64_t w_dn_fp8_addr, uint64_t w_dn_scale_addr,
      uint64_t se_gate_addr, uint64_t routed_out_addr, uint64_t out_addr,
      uint32_t M, uint32_t H = 2048, uint32_t I = 512, float fp8_max = 224.0f);

  // 100% In-SRAM Tiled HyperConnection combine_and_mix (hc_count=4, H=2048, lowrank=256)!
  //   w_di_fp8: [320, 8192] FP8 (rows 0..255 = W_down, rows 256..259 = W_inject, rows 260..319 = 0)
  //   w_di_sc:  [320] FP32
  //   w_up_fp8: [8192, 256] FP8, w_up_sc: [8192] FP32
  //   Updates hyper_addr [T, 8192] in-place when has_prev=true, writes mixed_out [T, 2048] & inj_out [T, 4]!
  DirectDenseRunStats run_hc_combine_and_mix(
      uint64_t hyper_addr, uint64_t prev_out_addr, uint64_t prev_inj_addr,
      uint64_t hc_norm_w_p1_addr,
      uint64_t w_di_fp8_addr, uint64_t w_di_sc_addr,
      uint64_t w_up_fp8_addr, uint64_t w_up_sc_addr,
      uint64_t mixed_out_addr, uint64_t inj_out_addr,
      uint32_t T, bool has_prev, bool use_combine,
      float eps = 1e-6f, float fp8_max = 224.0f,
      uint64_t out_fp8_addr = 0, uint64_t out_sc_addr = 0,
      bool write_bf16 = true, bool native_f8 = true,
      bool w_up_sc_is_bf16 = false) {
    return run_hc_combine_and_mix_chained(
        hyper_addr, prev_out_addr, prev_inj_addr, hc_norm_w_p1_addr,
        w_di_fp8_addr, w_di_sc_addr, w_up_fp8_addr, w_up_sc_addr,
        mixed_out_addr, inj_out_addr, T, has_prev, use_combine, eps, fp8_max,
        out_fp8_addr, out_sc_addr, write_bf16, native_f8, w_up_sc_is_bf16,
        nullptr);
  }
  DirectDenseRunStats run_hc_combine_and_mix_chained(
      uint64_t hyper_addr, uint64_t prev_out_addr, uint64_t prev_inj_addr,
      uint64_t hc_norm_w_p1_addr,
      uint64_t w_di_fp8_addr, uint64_t w_di_sc_addr,
      uint64_t w_up_fp8_addr, uint64_t w_up_sc_addr,
      uint64_t mixed_out_addr, uint64_t inj_out_addr,
      uint32_t T, bool has_prev, bool use_combine,
      float eps, float fp8_max,
      uint64_t out_fp8_addr, uint64_t out_sc_addr,
      bool write_bf16, bool native_f8,
      bool w_up_sc_is_bf16,
      DirectChainSink* sink);

  // Kernel address accessors for DirectQwen4DecodeEngine / DirectQwen4Prefill plan fusion
  uint64_t k_quant_rows() const { return k_quant_rows_; }
  uint64_t k_epilogue() const { return k_epilogue_; }
  uint64_t k_hc_comb_norm() const { return k_hc_comb_norm_; }
  uint64_t k_hc_down_act() const { return k_hc_down_act_; }
  uint64_t k_hc_gate_mix() const { return k_hc_gate_mix_; }

 private:
  struct DensePlanKey {
    uint64_t a0, a1, a2, a3, a4, a5, a6, a7;
    uint32_t d0, d1, d2, d3, d4;
    uint8_t kind;
    bool operator==(const DensePlanKey& o) const {
      return kind == o.kind && d0 == o.d0 && d1 == o.d1 && d2 == o.d2 &&
             d3 == o.d3 && d4 == o.d4 && a0 == o.a0 && a1 == o.a1 &&
             a2 == o.a2 && a3 == o.a3 && a4 == o.a4 && a5 == o.a5 &&
             a6 == o.a6 && a7 == o.a7;
    }
  };
  struct DensePlanKeyHash {
    size_t operator()(const DensePlanKey& k) const {
      uint64_t h = uint64_t(k.kind) * 0x9e3779b97f4a7c15ull;
      auto mix = [&](uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      };
      mix(k.a0); mix(k.a1); mix(k.a2); mix(k.a3);
      mix(k.a4); mix(k.a5); mix(k.a6); mix(k.a7);
      mix((uint64_t(k.d0) << 32) | k.d1);
      mix((uint64_t(k.d2) << 32) | k.d3);
      mix(k.d4);
      return static_cast<size_t>(h);
    }
  };
  void sync_cache_gen();

  DirectRuntime& rt_;
  uint64_t k_quant_weight_ = 0;
  uint64_t k_quant_rows_ = 0;
  uint64_t k_epilogue_ = 0;
  uint64_t k_hc_comb_norm_ = 0;
  uint64_t k_hc_down_act_ = 0;
  uint64_t k_hc_gate_mix_ = 0;
  uint64_t k_hc_gate_mix_q_ = 0;

  struct CachedDensePlan {
    std::vector<std::unique_ptr<DirectPlan>> waves;
    std::vector<const DirectPlan*> run_ptrs;
  };
  uint64_t cache_gen_ = 0;
  std::unordered_map<DensePlanKey, CachedDensePlan, DensePlanKeyHash> plan_cache_;
};

}  // namespace vllm_direct
