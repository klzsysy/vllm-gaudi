// SPDX-License-Identifier: Apache-2.0
// Direct 3-Engine (5xEDMA || 2xMME Hardware 3D FP8/BF16 batch_gemm || 24xTPC) 44 MiB SRAM QSA Prefill!
//
// Two 0-ms-cold-compile Direct engines matching Qwen4 QSA tilemax (q_tile=128, m_sel=768, Hq=16, Hkv=2, D=256):
//   1. run_indexer_tilemax(): 2-Slot Ping-Pong SRAM BF16 Q@K_comp^T || ReLU+4H-Sum+TileMax + 5-pass 128-lane Radix Top-K!
//   2. run_sparse_sdpa_fp8(): Dual-Slot Ping-Pong 42 MiB SRAM Online FP8 FlashAttention (600 TFLOPS FP8 MME || 24xTPC)!
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "direct_runtime.hpp"

namespace vllm_direct {

struct DirectQsaRunStats {
  double build_us = 0.0;
  double exec_us = 0.0;
  double total_us = 0.0;
  uint32_t num_waves = 0;
  bool cache_hit = false;
};

class DirectSramQsaPrefill {
 public:
  DirectSramQsaPrefill(DirectRuntime& rt, const std::string& kernel_dir);

  void prewarm_mme_shapes();

  // Direct In-SRAM TileMax QSA Indexer (arbitrary context up to 1M+ tokens, 0 ms cold compile!):
  //   q_idx_addr:      [B, n_tiles, q_tile, H_idx=4, D_idx=128] BF16 (HBM)
  //   comp_addr:       [num_blks_cap, gpb=32, 128] BF16 (plain or Layout-B packed) (HBM)
  //   bt_addr:         [B, max_blocks] INT32 (HBM)
  //   tile_loc0_addr:  [B, n_tiles] INT32 (HBM, start group of local tail per tile)
  //   tile_end_g_addr: [B, n_tiles] INT32 (HBM, exclusive end group per tile)
  //   out_gids_addr:   [B, n_tiles, m_sel] INT32 (HBM, output logical group IDs, -1 padded)
  //   out_slots_addr:  [B, n_tiles, m_sel] INT32 (HBM, output resolved physical group slots)
  DirectQsaRunStats run_indexer_tilemax(
      uint64_t q_idx_addr, uint64_t comp_addr, uint64_t bt_addr,
      uint64_t tile_loc0_addr, uint64_t tile_end_g_addr,
      uint64_t out_gids_addr, uint64_t out_slots_addr,
      uint32_t B, uint32_t n_tiles, uint32_t q_tile, uint32_t m_sel,
      uint32_t active_blks, uint32_t max_blocks, uint32_t num_blks_cap,
      uint32_t gpb, uint32_t total_grps_cap, bool is_packed) {
    return run_indexer_tilemax_chained(
        q_idx_addr, comp_addr, bt_addr, tile_loc0_addr, tile_end_g_addr,
        out_gids_addr, out_slots_addr, B, n_tiles, q_tile, m_sel, active_blks,
        max_blocks, num_blks_cap, gpb, total_grps_cap, is_packed, nullptr);
  }
  DirectQsaRunStats run_indexer_tilemax_chained(
      uint64_t q_idx_addr, uint64_t comp_addr, uint64_t bt_addr,
      uint64_t tile_loc0_addr, uint64_t tile_end_g_addr,
      uint64_t out_gids_addr, uint64_t out_slots_addr,
      uint32_t B, uint32_t n_tiles, uint32_t q_tile, uint32_t m_sel,
      uint32_t active_blks, uint32_t max_blocks, uint32_t num_blks_cap,
      uint32_t gpb, uint32_t total_grps_cap, bool is_packed,
      DirectChainSink* sink);

  // Direct In-SRAM Dual-Slot Ping-Pong Online FP8 Sparse FlashAttention (0 ms cold compile!):
  //   q_addr:          [total_tiles, q_tile=128, Hq=16, D=256] BF16 (HBM)
  //   tile_slots_addr: [total_tiles, m_sel] INT32 (HBM)
  //   tile_gids_addr:  [total_tiles, m_sel] INT32 (HBM)
  //   q_pos_addr:      [total_tiles, q_tile=128] INT32 (HBM)
  //   fp8_k_addr:      [sh_grps, ratio=4, Hkv=2, D=256] FP8_E4M3 (HBM)
  //   fp8_v_addr:      [sh_grps, ratio=4, Hkv=2, D=256] FP8_E4M3 (HBM)
  //   d_scale_k_addr:  [1] FP32 (HBM)
  //   d_scale_v_addr:  [1] FP32 (HBM)
  //   out_addr:        [total_tiles, q_tile=128, Hq=16, D=256] BF16 (HBM)
  DirectQsaRunStats run_sparse_sdpa_fp8(
      uint64_t q_addr, uint64_t tile_slots_addr, uint64_t tile_gids_addr,
      uint64_t q_pos_addr, uint64_t fp8_k_addr, uint64_t fp8_v_addr,
      uint64_t d_scale_k_addr, uint64_t d_scale_v_addr, uint64_t out_addr,
      uint32_t total_tiles, uint32_t q_tile, uint32_t m_sel,
      uint32_t sh_grps, float attn_scale,
      uint64_t kv_blk_sc_addr = 0, uint32_t num_blks_p1 = 0) {
    return run_sparse_sdpa_fp8_chained(
        q_addr, tile_slots_addr, tile_gids_addr, q_pos_addr, fp8_k_addr,
        fp8_v_addr, d_scale_k_addr, d_scale_v_addr, out_addr, total_tiles,
        q_tile, m_sel, sh_grps, attn_scale, kv_blk_sc_addr, num_blks_p1,
        nullptr);
  }
  DirectQsaRunStats run_sparse_sdpa_fp8_chained(
      uint64_t q_addr, uint64_t tile_slots_addr, uint64_t tile_gids_addr,
      uint64_t q_pos_addr, uint64_t fp8_k_addr, uint64_t fp8_v_addr,
      uint64_t d_scale_k_addr, uint64_t d_scale_v_addr, uint64_t out_addr,
      uint32_t total_tiles, uint32_t q_tile, uint32_t m_sel,
      uint32_t sh_grps, float attn_scale,
      uint64_t kv_blk_sc_addr, uint32_t num_blks_p1,
      DirectChainSink* sink);

  // 24-TPC Path-1 Lossless BF16 Active-Tail Ring + Per-Block Exact FP8 Main KV Writer
  // (also usable directly from Python MTP L40 Prefill with standalone [T_tot, 2, 256] BF16 K & V!).
  void write_kv_fp8_blk(
      uint64_t k_bf16_addr, uint64_t v_bf16_addr, uint64_t bt_row_addr,
      uint64_t k_cache_fp8_addr, uint64_t v_cache_fp8_addr,
      uint64_t kv_tail_bf16_addr, uint64_t kv_blk_sc_addr,
      uint32_t T_tot, uint32_t tok_offset, uint32_t tok_len, uint32_t lpos_start,
      uint32_t max_blks, uint32_t num_blks_p1, uint32_t num_kv_slots,
      int32_t req_tail_id, uint32_t num_tail_slots, float fp8_max = 224.0f);

  // Single-CCB 24-TPC multi-layer seal of completed Path-1 BF16 tail blocks (zero D2H .item() syncs!):
  //   layer_specs: per QSA layer {k_cache_fp8, v_cache_fp8, kv_tail_bf16, kv_blk_sc, num_blks_p1, num_kv_slots, num_tail_slots}
  void seal_open_tail_blocks(
      const std::vector<std::array<uint64_t, 7>>& layer_specs,
      const std::vector<int32_t>& phys_blks,
      float fp8_max = 224.0f);

  // Single-CCB 24-TPC multi-layer rebuild of _comp_summary_cache from Layout-B comp_cache.
  //   layer_specs: per QSA layer {comp_cache_addr, comp_summary_addr, num_blks_p1}
  void build_comp_summary_blocks(
      const std::vector<std::array<uint64_t, 3>>& layer_specs,
      const std::vector<int32_t>& phys_blks,
      uint32_t n_subs);

 private:
  DirectRuntime& rt_;
  uint64_t k_idx_gather_kc_ = 0;
  uint64_t k_idx_relu_tmax_ = 0;
  uint64_t k_idx_tile_topk_ = 0;
  uint64_t k_sdpa_quant_q_ = 0;
  uint64_t k_sdpa_gather_kv_ = 0;
  uint64_t k_sdpa_gather_kv_blk_ = 0;
  uint64_t k_sdpa_softmax_fp8_ = 0;
  uint64_t k_sdpa_softmax_fp8_blk_ = 0;
  uint64_t k_sdpa_online_acc_ = 0;
  uint64_t k_sdpa_online_acc_blk_ = 0;
  uint64_t k_qsa_kv_fp8_blk_ = 0;
  uint64_t k_qsa_build_summary_ = 0;

  // Cached MME programs (prewarmed once -> 0 ms cold compile!)
  const MmeGemmProgram* p_idx_16_ = nullptr;   // [8192, 128]  @ [768, 128]^T BF16->BF16
  const MmeGemmProgram* p_qk_b4_ = nullptr;    // B=4 [1024, 256] @ [1024, 256]^T FP8->BF16
  const MmeGemmProgram* p_pv_b4_ = nullptr;    // B=4 [1024, 1024] @ [1024, 256]  FP8->BF16
  const MmeGemmProgram* p_qk_b2_ = nullptr;    // B=2 [1024, 256] @ [1024, 256]^T FP8->BF16
  const MmeGemmProgram* p_pv_b2_ = nullptr;    // B=2 [1024, 1024] @ [1024, 256]  FP8->BF16

  struct IdxCacheKey {
    uint64_t q, comp, bt, loc0, endg, gids, slots;
    uint32_t B, n_tiles, m_sel, active_blks, max_blocks, num_blks_cap, total_grps_cap, flags;
    bool operator==(const IdxCacheKey& o) const {
      return q == o.q && comp == o.comp && bt == o.bt && loc0 == o.loc0 &&
             endg == o.endg && gids == o.gids && slots == o.slots &&
             B == o.B && n_tiles == o.n_tiles && m_sel == o.m_sel &&
             active_blks == o.active_blks && max_blocks == o.max_blocks &&
             num_blks_cap == o.num_blks_cap && total_grps_cap == o.total_grps_cap &&
             flags == o.flags;
    }
  };
  struct IdxCacheKeyHash {
    size_t operator()(const IdxCacheKey& k) const {
      uint64_t h = 0x94d049bb133111ebull;
      auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
      mix(k.q); mix(k.comp); mix(k.bt); mix(k.loc0); mix(k.endg); mix(k.gids); mix(k.slots);
      mix((uint64_t(k.B) << 32) | k.n_tiles);
      mix((uint64_t(k.m_sel) << 32) | k.active_blks);
      mix((uint64_t(k.max_blocks) << 32) | k.num_blks_cap);
      mix((uint64_t(k.total_grps_cap) << 32) | k.flags);
      return static_cast<size_t>(h);
    }
  };

  struct SdpaCacheKey {
    uint64_t q, slots, gids, qpos, fk, fv, sk, sv, out;
    uint32_t total_tiles, m_sel, sh_grps, attn_scale_u32, is_blk_sc;
    bool operator==(const SdpaCacheKey& o) const {
      return q == o.q && slots == o.slots && gids == o.gids && qpos == o.qpos &&
             fk == o.fk && fv == o.fv && sk == o.sk && sv == o.sv && out == o.out &&
             total_tiles == o.total_tiles && m_sel == o.m_sel &&
             sh_grps == o.sh_grps && attn_scale_u32 == o.attn_scale_u32 &&
             is_blk_sc == o.is_blk_sc;
    }
  };
  struct SdpaCacheKeyHash {
    size_t operator()(const SdpaCacheKey& k) const {
      uint64_t h = 0x517cc1b727220a95ull;
      auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
      mix(k.q); mix(k.slots); mix(k.gids); mix(k.qpos);
      mix(k.fk); mix(k.fv); mix(k.sk); mix(k.sv); mix(k.out);
      mix((uint64_t(k.total_tiles) << 32) | k.m_sel);
      mix((uint64_t(k.sh_grps) << 32) | k.attn_scale_u32);
      mix(k.is_blk_sc);
      return static_cast<size_t>(h);
    }
  };
  struct CachedSdpaPlan {
    std::vector<std::unique_ptr<DirectPlan>> waves;
    std::vector<const DirectPlan*> run_ptrs;
  };
  uint64_t cache_gen_ = 0;
  std::unordered_map<IdxCacheKey, CachedSdpaPlan, IdxCacheKeyHash> idx_cache_;
  std::unordered_map<SdpaCacheKey, CachedSdpaPlan, SdpaCacheKeyHash> sdpa_cache_;
};

}  // namespace vllm_direct
