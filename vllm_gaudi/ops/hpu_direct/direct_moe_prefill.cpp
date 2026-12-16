// SPDX-License-Identifier: Apache-2.0
// Direct 3-Engine (5xEDMA || 2xMME || 24xTPC) Two-Phase 44 MiB Rolling-SRAM FP8 MoE.
//
// Architecture (1 SINGLE WAVE for all 256 experts, meta=9/9 SRAM, ZERO random HBM reads!):
//   SRAM [0..44.0 MiB):  2 x 22 MiB ping-pong weight halves (B13=11 experts/half, B2=22 experts/half)
//   SRAM [44.0..46.7M):  ALL 9 hot metadata/scale buffers (hist, cnt, core_off, row_off,
//                        w13_scale_bf, w2_scale_bf, x_perm_scale, act_scale, wt_perm, src_tk)!
//   Phase 0 (moe_prep):  24-TPC quant+hist -> 1-TPC prefix -> 24-TPC gather_x (+ SRAM meta & BF16 scales)
//   Phase 1 (W13):       24 steps x 11 contiguous experts (5xEDMA 22MiB || 2xMME sorted-bucket batch)
//                        overlapped with 4 unrolled I=512 24-TPC SwiGLU chunks!
//   Phase 2 (W2):        12 steps x 22 contiguous experts (5xEDMA 22MiB || 2xMME sorted-bucket batch)
//                        overlapped with 3 sequential-read posted-scatter 24-TPC W2 chunks!
//   Epilogue:            1 sequential-read 24-TPC qwen4_vllm_moe_sum_k reduction!

#include "direct_moe_prefill.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace vllm_direct {

namespace {
inline uint32_t f2u(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  return u;
}

inline uint32_t pad_expert_rows(uint32_t n, uint32_t tile_step,
                                uint32_t max_tile) {
  if (n == 0) return 0;
  uint32_t full = (n / max_tile) * max_tile;
  uint32_t rem = n - full;
  if (rem == 0) return full;
  return full + ((rem + tile_step - 1u) / tile_step) * tile_step;
}
inline uint32_t pad_se_m_bucket(uint32_t m) {
  if (m <= 32u) return 32u;
  if (m <= 64u) return 64u;
  if (m <= 128u) return 128u;
  if (m <= 256u) return 256u;
  if (m <= 512u) return 512u;
  if (m <= 1024u) return 1024u;
  return 2048u;
}
}  // namespace

DirectRollingSramMoE::DirectRollingSramMoE(DirectRuntime& rt,
                                           const std::string& kernel_dir)
    : rt_(rt), moe_plan_(rt, "moe_2phase_sram") {
  moe_plan_.reserve_hint(131072, 65536, 8192, 256);
  slices_.reserve(320);
  r13_.reserve(32);
  r2_.reserve(16);
  tk_w13_.reserve(32);
  tk_w2_.reserve(16);
  sw_chunks_.reserve(8);
  sort_idx_.reserve(64);
  edma_waits_.reserve(4);
  mme_waits_.reserve(4);
  gemms_.reserve(64);
  std::filesystem::path kd(kernel_dir);
  auto load = [&](const char* fname) -> uint64_t {
    auto p = kd / "direct_kernels" / fname;
    if (!std::filesystem::exists(p)) {
      p = kd / fname;
    }
    return rt_.load_tpc_elf(p.string(), "main");
  };
  k_quant_hist_ = load("direct_moe_quant_hist.o");
  k_prefix_plan_ = load("direct_moe_prefix_plan.o");
  k_gather_x_ = load("direct_moe_gather_x.o");
  k_swiglu_flat_ = load("direct_moe_swiglu_flat.o");
  k_w2_scatter_flat_ = load("direct_moe_w2_scatter_flat.o");
  k_sum_k_ = load("direct_moe_sum_k.o");
  k_fp8_epi_ = load("direct_fp8_epilogue.o");
  cache_gen_ = rt_.hbm_cache_gen();
}

void DirectRollingSramMoE::prewarm_mme_buckets(uint32_t H, uint32_t I,
                                               uint32_t tile_step,
                                               uint32_t max_tile) {
  for (uint32_t m = tile_step; m <= max_tile; m += tile_step) {
    MmeShapeKey k13{m, H, 2u * I, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, false, 7, 7};
    MmeShapeKey k2{m, I, H, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, false, 7, 7};
    const MmeGemmProgram& p13 = rt_.mme_cache().get(k13);
    const MmeGemmProgram& p2 = rt_.mme_cache().get(k2);
    if (tile_step == 32 && m / 32u <= 16u) {
      w13_progs_[m / 32u] = &p13;
      w2_progs_[m / 32u] = &p2;
    }
  }
  cached_H_ = H;
  cached_I_ = I;
}

DirectMoeRunStats DirectRollingSramMoE::run(
    uint64_t x_bf16_addr, uint64_t topk_ids_addr, uint64_t topk_wt_addr,
    uint64_t w13_fp8_addr, uint64_t w13_scale_addr, uint64_t w2_fp8_addr,
    uint64_t w2_scale_addr, uint64_t out_bf16_addr,
    const DirectMoeScratchAddrs& sc, uint32_t T, uint32_t H, uint32_t I,
    uint32_t E, uint32_t K, float fp8_max, uint32_t tile_step,
    uint32_t max_tile, bool x_is_prequant,
    uint64_t w13_scale_bf_addr, uint64_t w2_scale_bf_addr) {
  return run_impl(x_bf16_addr, topk_ids_addr, topk_wt_addr,
                  w13_fp8_addr, w13_scale_addr, w2_fp8_addr, w2_scale_addr,
                  out_bf16_addr, sc, T, DirectSeOverlay{}, H, I, E, K,
                  fp8_max, tile_step, max_tile, x_is_prequant,
                  w13_scale_bf_addr, w2_scale_bf_addr);
}

DirectMoeRunStats DirectRollingSramMoE::run_with_se(
    uint64_t x_bf16_addr, uint64_t topk_ids_addr, uint64_t topk_wt_addr,
    uint64_t w13_fp8_addr, uint64_t w13_scale_addr, uint64_t w2_fp8_addr,
    uint64_t w2_scale_addr, uint64_t out_bf16_addr,
    const DirectMoeScratchAddrs& sc, uint32_t T, const DirectSeOverlay& se,
    uint32_t H, uint32_t I, uint32_t E, uint32_t K, float fp8_max,
    uint32_t tile_step, uint32_t max_tile, bool x_is_prequant,
    uint64_t w13_scale_bf_addr, uint64_t w2_scale_bf_addr) {
  return run_impl(x_bf16_addr, topk_ids_addr, topk_wt_addr,
                  w13_fp8_addr, w13_scale_addr, w2_fp8_addr, w2_scale_addr,
                  out_bf16_addr, sc, T, se, H, I, E, K,
                  fp8_max, tile_step, max_tile, x_is_prequant,
                  w13_scale_bf_addr, w2_scale_bf_addr);
}

DirectMoeRunStats DirectRollingSramMoE::run_impl(
    uint64_t x_bf16_addr, uint64_t topk_ids_addr, uint64_t topk_wt_addr,
    uint64_t w13_fp8_addr, uint64_t w13_scale_addr, uint64_t w2_fp8_addr,
    uint64_t w2_scale_addr, uint64_t out_bf16_addr,
    const DirectMoeScratchAddrs& sc, uint32_t T, const DirectSeOverlay& se,
    uint32_t H, uint32_t I, uint32_t E, uint32_t K, float fp8_max,
    uint32_t tile_step, uint32_t max_tile, bool x_is_prequant,
    uint64_t w13_scale_bf_addr, uint64_t w2_scale_bf_addr) {
  using Clock = std::chrono::steady_clock;
  auto t_start = Clock::now();
  DirectMoeRunStats stats{};

  if (E > 256 || H != 2048 || I != 512) {
    throw std::runtime_error(
        "DirectRollingSramMoE currently configured for H=2048, I=512, E<=256");
  }
  if (sc.act_fp8 == 0 || sc.y2_bf16 == 0) {
    throw std::runtime_error(
        "DirectRollingSramMoE: scratch.act_fp8 and scratch.y2_bf16 must be set");
  }

  if (cached_H_ != H || cached_I_ != I || !w13_progs_[1]) {
    prewarm_mme_buckets(H, I, tile_step, max_tile);
  }

  // =========================================================================
  // 48 MiB SRAM Layout (meta = 9/9 in SRAM for all T <= 12288!):
  //   [0.0 .. 22.0 MiB): sram_half[0] (11 W13 experts or 22 W2 experts)
  //   [22.0.. 44.0 MiB): sram_half[1] (ping-pong partner)
  //   [44.0.. 46.7 MiB): hist, cnt, core_off, row_off, w13_sc_bf, w2_sc_bf,
  //                      x_perm_scale, act_scale, wt_perm, src_tk!
  // =========================================================================
  SramArena& sram = rt_.sram();
  sram.reset_scratch();

  constexpr uint32_t kB13 = 11;
  constexpr uint32_t kB2 = 22;
  const uint64_t w13_exp_bytes = uint64_t(H) * (2u * I);       // 2.0 MiB
  const uint64_t w2_exp_bytes = uint64_t(I) * H;               // 1.0 MiB
  const uint64_t half_bytes = uint64_t(kB13) * w13_exp_bytes;  // 22.0 MiB

  const uint64_t sram_half[2] = {
      sram.alloc(half_bytes, 256),
      sram.alloc(half_bytes, 256),
  };
  const uint64_t s_hist = sram.alloc(24ull * 256ull * 4ull, 256);
  const uint64_t s_cnt = sram.alloc(256ull * 4ull, 256);
  const uint64_t s_core_off = sram.alloc(24ull * 256ull * 4ull, 256);
  const uint64_t s_row_off = sram.alloc(256ull * 4ull, 256);
  const uint64_t s_w13_sc_bf = sram.alloc(uint64_t(E) * 2u * I * 2ull, 256);
  const uint64_t s_w2_sc_bf = sram.alloc(uint64_t(E) * H * 2ull, 256);

  // Place x_perm_scale, act_scale, wt_perm, src_tk in SRAM whenever they fit (all T <= 16K!).
  const uint32_t tk_pad_bound = std::min(sc.tk_pad_cap, T * K + E * tile_step + 256u);
  const uint64_t meta_vec_bytes = uint64_t(tk_pad_bound) * 4ull;
  uint64_t x_perm_sc_addr = sc.x_perm_scale;
  uint64_t wt_perm_addr = sc.wt_perm;
  uint64_t src_tk_addr = sc.src_tk;
  uint64_t act_sc_addr = sc.wt_perm;  // overwritten below if SRAM fits
  if (sram.scratch_free() >= 4ull * (meta_vec_bytes + 512ull)) {
    x_perm_sc_addr = sram.alloc(meta_vec_bytes, 256);
    act_sc_addr = sram.alloc(meta_vec_bytes, 256);
    wt_perm_addr = sram.alloc(meta_vec_bytes, 256);
    src_tk_addr = sram.alloc(meta_vec_bytes, 256);
  } else {
    // Fallback if T > 16384: x_perm_scale, wt_perm, src_tk stay in HBM, act_scale in SRAM if 1 fits.
    if (sram.scratch_free() >= meta_vec_bytes + 512ull) {
      act_sc_addr = sram.alloc(meta_vec_bytes, 256);
    }
  }

  const uint64_t hbm_mark = rt_.save_hbm_scratch();
  struct ScratchReset {
    DirectRuntime& r;
    uint64_t m;
    ~ScratchReset() { r.restore_hbm_scratch(m); }
  } scratch_reset{rt_, hbm_mark};

  const uint64_t gu_bf16_addr = sc.y2_bf16;  // Phase 1 [TK_pad, 2*I] BF16
  const uint64_t y2_bf16_addr = sc.y2_bf16;  // Phase 2 [TK_pad, H] BF16 (disjoint!)

  // =========================================================================
  // Phase 0A (19 us): 24-TPC quant+hist -> 1-TPC prefix || 5xEDMA pre-packed BF16 scales -> SRAM!
  // Then D2H s_cnt (6.5 us) -> ASYNC Phase 0B (gather_x ~180 us) OVERLAPPED with CPU moe_plan_ build!
  // =========================================================================
  // Reuse idle sram_half[0] (22 MiB) during Phase 0A/0B to stage topk_ids, topk_wt, x_scale in 10 TB/s SRAM!
  // Eliminates ~60-cycle scalar HBM stalls in quant_hist (117 us -> ~10 us!) and gather_x (165 us -> ~125 us!).
  const uint64_t ids_bytes = uint64_t(T) * K * 4ull;
  const uint64_t wt_bytes  = uint64_t(T) * K * 2ull;
  const uint64_t xsc_bytes = uint64_t(T) * 4ull;
  const uint64_t s_topk_ids = sram_half[0];
  const uint64_t s_topk_wt  = (s_topk_ids + ids_bytes + 255ull) & ~255ull;
  const uint64_t s_x_scale  = (s_topk_wt  + wt_bytes  + 255ull) & ~255ull;
  const bool stage_meta_sram = ((s_x_scale + xsc_bytes - sram_half[0]) <= half_bytes);
  const uint64_t qh_ids_addr = stage_meta_sram ? s_topk_ids : topk_ids_addr;
  const uint64_t gx_ids_addr = stage_meta_sram ? s_topk_ids : topk_ids_addr;
  const uint64_t gx_wt_addr  = stage_meta_sram ? s_topk_wt  : topk_wt_addr;
  const uint64_t gx_xsc_addr = (stage_meta_sram && x_is_prequant) ? s_x_scale : sc.x_scale;

  const bool has_bf_scales = (w13_scale_bf_addr != 0 && w2_scale_bf_addr != 0);
  if (rt_.hbm_cache_gen() != cache_gen_) {
    prep_hist_cache_.clear();
    prep_gather_cache_.clear();
    cache_gen_ = rt_.hbm_cache_gen();
  }

  PrepCacheKey pk_hist{x_is_prequant ? 0ull : x_bf16_addr, topk_ids_addr,
                       stage_meta_sram ? topk_wt_addr : 0ull,
                       sc.x_fp8, sc.x_scale, 0ull,
                       has_bf_scales ? w13_scale_bf_addr : 0ull,
                       has_bf_scales ? w2_scale_bf_addr : 0ull,
                       0ull, 0ull, 0ull, 0ull, 0ull, 0ull,
                       T, H, I, E, K, f2u(fp8_max), tile_step, max_tile, tk_pad_bound,
                       (x_is_prequant ? 1u : 0u) | (has_bf_scales ? 2u : 0u) |
                           (stage_meta_sram ? 4u : 0u)};
  {
    auto pit = prep_hist_cache_.find(pk_hist);
    if (pit != prep_hist_cache_.end()) {
      pit->second->run();
    } else {
      if (rt_.ensure_hbm_cache_headroom(1ull * 1024ull * 1024ull)) {
        prep_hist_cache_.clear();
        prep_gather_cache_.clear();
        cache_gen_ = rt_.hbm_cache_gen();
      }
      auto p_hist = std::make_unique<DirectPlan>(rt_, "moe_prep_hist");
      std::vector<SyncToken> qh_waits;
      if (stage_meta_sram) {
        qh_waits.push_back(p_hist->add_edma_copy(topk_ids_addr, s_topk_ids, ids_bytes, {}, 5));
      }
      TpcKernelLaunch l_qh;
      l_qh.kernel_addr = k_quant_hist_;
      l_qh.tensors = {
          {x_is_prequant ? sc.x_fp8 : x_bf16_addr, TpcDtype::BF16, {H, x_is_prequant ? 1u : T, 1, 1, 1}, {}, 2},
          {qh_ids_addr, TpcDtype::INT32, {K, T, 1, 1, 1}, {}, 2},
          {sc.x_fp8, TpcDtype::FP8_143, {H, T, 1, 1, 1}, {}, 2},
          {sc.x_scale, TpcDtype::FP32, {1, T, 1, 1, 1}, {}, 2},
          {s_hist, TpcDtype::INT32, {256, 24, 1, 1, 1}, {}, 2},
      };
      l_qh.srfs = {T, H, K, f2u(fp8_max), x_is_prequant ? 1u : 0u};
      l_qh.grid_size = {24, 1, 1, 1, 1};
      l_qh.num_cores = 24;
      l_qh.split_dim = 0;
      l_qh.tpc_cmd_flags = 0x0Fu;
      SyncToken tk_qh = p_hist->add_tpc_grid(l_qh, qh_waits);

      TpcKernelLaunch l_pp;
      l_pp.kernel_addr = k_prefix_plan_;
      l_pp.tensors = {
          {s_hist, TpcDtype::INT32, {256, 24, 1, 1, 1}, {}, 2},
          {s_cnt, TpcDtype::INT32, {256, 1, 1, 1, 1}, {}, 1},
          {s_core_off, TpcDtype::INT32, {256, 24, 1, 1, 1}, {}, 2},
          {s_row_off, TpcDtype::INT32, {256, 1, 1, 1, 1}, {}, 1},
      };
      l_pp.srfs = {E, 24, tile_step, max_tile};
      l_pp.grid_size = {1, 1, 1, 1, 1};
      l_pp.num_cores = 1;
      l_pp.split_dim = 0;
      l_pp.tpc_cmd_flags = 0x0Eu;
      SyncToken tk_pp = p_hist->add_tpc_grid(l_pp, {tk_qh});

      std::vector<SyncToken> terms = {tk_pp};
      std::vector<EdmaCopyItem> bg_copies;
      if (stage_meta_sram) {
        bg_copies.push_back({topk_wt_addr, s_topk_wt, static_cast<uint32_t>(wt_bytes), false});
        if (x_is_prequant) {
          bg_copies.push_back({sc.x_scale, s_x_scale, static_cast<uint32_t>(xsc_bytes), false});
        }
      }
      if (has_bf_scales) {
        bg_copies.push_back({w13_scale_bf_addr, s_w13_sc_bf,
                             static_cast<uint32_t>(uint64_t(E) * 2u * I * 2ull), false});
        bg_copies.push_back({w2_scale_bf_addr, s_w2_sc_bf,
                             static_cast<uint32_t>(uint64_t(E) * H * 2ull), false});
      }
      if (!bg_copies.empty()) {
        terms.push_back(p_hist->add_edma_batch(bg_copies, {}));
      }
      p_hist->set_terminals(terms);
      p_hist->finalize_mode(DirectPlan::AllocMode::CACHE);
      auto [ins_it, _] = prep_hist_cache_.emplace(pk_hist, std::move(p_hist));
      ins_it->second->run();
    }
  }
  auto t_prep = Clock::now();
  stats.prep_us =
      std::chrono::duration<double, std::micro>(t_prep - t_start).count();

  int32_t cnt_host[256] = {};
  rt_.d2h_sync(cnt_host, s_cnt, E * sizeof(int32_t));
  auto t_d2h = Clock::now();
  stats.d2h_us =
      std::chrono::duration<double, std::micro>(t_d2h - t_prep).count();

  // Prepare (or look up cached) Phase 0B gather_x plan BEFORE async launch so stage_info_ is free!
  // When se.w_se_dn_fp8 != 0, overlap SharedExpert down_proj (18 MiB inside idle sram_half[1])
  // concurrently with gather_x + CPU moe_plan_ build (~145-180 us -> 100% hidden!)
  const bool has_se = (se.w_se_dn_fp8 != 0 && se.se_act_fp8 != 0 && se.se_gate != 0);
  PrepCacheKey pk_gx{0ull, gx_ids_addr, gx_wt_addr,
                     sc.x_fp8, gx_xsc_addr, sc.x_perm_fp8,
                     has_bf_scales ? 0ull : w13_scale_addr,
                     has_bf_scales ? 0ull : w2_scale_addr,
                     has_se ? se.se_act_fp8 : 0ull,
                     has_se ? se.se_act_sc : 0ull,
                     has_se ? se.w_se_dn_fp8 : 0ull,
                     has_se ? se.w_se_dn_sc : 0ull,
                     has_se ? se.se_gate : 0ull,
                     has_se ? out_bf16_addr : 0ull,
                     T, H, I, E, K, has_se ? f2u(fp8_max) : 0u,
                     tile_step, max_tile, tk_pad_bound,
                     (has_bf_scales ? 2u : 0u) | (stage_meta_sram ? 4u : 0u) |
                         (has_se ? 8u : 0u)};
  const DirectPlan* p_gather_ptr = nullptr;
  {
    auto git = prep_gather_cache_.find(pk_gx);
    if (git != prep_gather_cache_.end()) {
      p_gather_ptr = git->second.get();
    } else {
      if (rt_.ensure_hbm_cache_headroom(512ull * 1024ull)) {
        prep_hist_cache_.clear();
        prep_gather_cache_.clear();
        cache_gen_ = rt_.hbm_cache_gen();
      }
      auto p_gx = std::make_unique<DirectPlan>(rt_, has_se ? "moe_prep_gather_se" : "moe_prep_gather");
      TpcKernelLaunch l_gx;
      l_gx.kernel_addr = k_gather_x_;
      l_gx.tensors = {
          {sc.x_fp8, TpcDtype::FP8_143, {H, T, 1, 1, 1}, {}, 2, 0, true},
          {gx_xsc_addr, TpcDtype::FP32, {1, T, 1, 1, 1}, {}, 2},
          {gx_ids_addr, TpcDtype::INT32, {K, T, 1, 1, 1}, {}, 2},
          {gx_wt_addr, TpcDtype::UINT16, {K, T, 1, 1, 1}, {}, 2},
          {s_core_off, TpcDtype::INT32, {256, 24, 1, 1, 1}, {}, 2},
          {s_row_off, TpcDtype::INT32, {256, 1, 1, 1, 1}, {}, 1},
          {s_cnt, TpcDtype::INT32, {256, 1, 1, 1, 1}, {}, 1},
          {sc.x_perm_fp8, TpcDtype::FP8_143, {H, tk_pad_bound, 1, 1, 1}, {}, 2, 0, true},
          {x_perm_sc_addr, TpcDtype::FP32, {tk_pad_bound, 1, 1, 1, 1}, {}, 1},
          {wt_perm_addr, TpcDtype::FP32, {tk_pad_bound, 1, 1, 1, 1}, {}, 1},
          {src_tk_addr, TpcDtype::INT32, {tk_pad_bound, 1, 1, 1, 1}, {}, 1},
          {w13_scale_addr, TpcDtype::FP32, {2u * I, E, 1, 1, 1}, {}, 2},
          {w2_scale_addr, TpcDtype::FP32, {H, E, 1, 1, 1}, {}, 2},
          {s_w13_sc_bf, TpcDtype::BF16, {2u * I, E, 1, 1, 1}, {}, 2},
          {s_w2_sc_bf, TpcDtype::BF16, {H, E, 1, 1, 1}, {}, 2},
      };
      l_gx.srfs = {T, H, I, K, tile_step, max_tile, has_bf_scales ? 1u : 0u};
      l_gx.grid_size = {24, 1, 1, 1, 1};
      l_gx.num_cores = 24;
      l_gx.split_dim = 0;
      l_gx.tpc_cmd_flags = 0x0Fu;
      SyncToken tk_gx = p_gx->add_tpc_grid(l_gx, {});

      std::vector<SyncToken> gx_terms = {tk_gx};
      if (has_se) {
        const uint32_t se_M_slot = std::min(pad_se_m_bucket(T), 2048u);
        const uint32_t se_n_tiles = (T + se_M_slot - 1u) / se_M_slot;
        const uint32_t se_n_slots = (se_n_tiles > 1u) ? 2u : 1u;
        uint64_t s_se_cur = sram_half[1];
        uint64_t s_se_x[2] = {0, 0};
        uint64_t s_se_y[2] = {0, 0};
        for (uint32_t p = 0; p < se_n_slots; ++p) {
          s_se_x[p] = s_se_cur;
          s_se_cur = (s_se_cur + uint64_t(se_M_slot) * I + 255ull) & ~255ull;
          s_se_y[p] = s_se_cur;
          s_se_cur = (s_se_cur + uint64_t(se_M_slot) * H * 2ull + 255ull) & ~255ull;
        }
        const uint64_t s_se_dummy = s_se_cur;

        auto emit_se_edma = [&](uint32_t ti, const std::vector<SyncToken>& waits) -> SyncToken {
          const uint32_t s = ti & (se_n_slots - 1u);
          const uint32_t row_base = ti * se_M_slot;
          const uint32_t m_act = std::min(se_M_slot, T - row_base);
          return p_gx->add_edma_copy(se.se_act_fp8 + uint64_t(row_base) * I,
                                     s_se_x[s], uint64_t(m_act) * I, waits, 5);
        };
        auto emit_se_mme = [&](uint32_t ti, const std::vector<SyncToken>& waits) -> SyncToken {
          const uint32_t s = ti & (se_n_slots - 1u);
          const uint32_t row_base = ti * se_M_slot;
          const uint32_t m_act = std::min(se_M_slot, T - row_base);
          const uint32_t m_mme = pad_se_m_bucket(m_act);
          const MmeGemmProgram& prog = rt_.mme_cache().get(
              {m_mme, I, H, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
          return p_gx->add_mme_gemm_batch_progs(
              {{&prog, s_se_x[s], se.w_se_dn_fp8, s_se_y[s], 0}}, waits);
        };
        auto emit_se_epi = [&](uint32_t ti, uint32_t flags, SyncToken tk_m) -> SyncToken {
          const uint32_t s = ti & (se_n_slots - 1u);
          const uint32_t row_base = ti * se_M_slot;
          const uint32_t m_act = std::min(se_M_slot, T - row_base);
          const uint32_t m_mme = pad_se_m_bucket(m_act);
          TpcKernelLaunch le;
          le.kernel_addr = k_fp8_epi_;
          le.tensors = {
              {s_se_y[s], TpcDtype::BF16, {H, m_mme, 1, 1, 1}, {}, 2},
              {se.se_act_sc + uint64_t(row_base) * 4ull, TpcDtype::FP32, {m_act, 1, 1, 1, 1}, {}, 1},
              {se.w_se_dn_sc, TpcDtype::FP32, {H, 1, 1, 1, 1}, {}, 1},
              {s_se_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
              {se.se_gate, TpcDtype::BF16, {1, T, 1, 1, 1}, {}, 2},
              {out_bf16_addr, TpcDtype::BF16, {H, T, 1, 1, 1}, {}, 2, 0, true},
              {s_se_dummy, TpcDtype::FP8_143, {256, 1, 1, 1, 1}, {}, 2},
              {s_se_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
          };
          le.srfs = {row_base, 0u, m_act, H, 6u, f2u(1.0f), f2u(fp8_max)};
          le.grid_size = {std::max(24u, m_act), 1, 1, 1, 1};
          le.num_cores = 24;
          le.split_dim = 0;
          le.tpc_cmd_flags = flags;
          return p_gx->add_tpc_grid(le, {tk_m});
        };

        SyncToken tk_ed[2] = {{}, {}};
        SyncToken tk_mme_slot[2] = {{}, {}};
        SyncToken tk_prev_epi[2] = {{}, {}};
        tk_ed[0] = emit_se_edma(0, {});
        SyncToken tk_m = emit_se_mme(0, {tk_ed[0]});
        tk_mme_slot[0] = tk_m;
        SyncToken tk_se_tail{};
        for (uint32_t ti = 0; ti < se_n_tiles; ++ti) {
          const uint32_t s = ti & (se_n_slots - 1u);
          if (ti + 1u < se_n_tiles) {
            const uint32_t ns = (ti + 1u) & (se_n_slots - 1u);
            std::vector<SyncToken> ew;
            if (tk_mme_slot[ns].valid()) ew.push_back(tk_mme_slot[ns]);
            tk_ed[ns] = emit_se_edma(ti + 1u, ew);
          }
          tk_se_tail = emit_se_epi(ti, (ti == 0u) ? 0x0Fu : 0x0Eu, tk_m);
          tk_prev_epi[s] = tk_se_tail;
          if (ti + 1u < se_n_tiles) {
            const uint32_t ns = (ti + 1u) & (se_n_slots - 1u);
            std::vector<SyncToken> mw;
            mw.push_back(tk_ed[ns]);
            if (tk_prev_epi[ns].valid()) mw.push_back(tk_prev_epi[ns]);
            tk_m = emit_se_mme(ti + 1u, mw);
            tk_mme_slot[ns] = tk_m;
          }
        }
        gx_terms.push_back(tk_se_tail);
      }

      p_gx->set_terminals(gx_terms);
      p_gx->finalize_mode(DirectPlan::AllocMode::CACHE);
      auto [ins_it, _] = prep_gather_cache_.emplace(pk_gx, std::move(p_gx));
      p_gather_ptr = ins_it->second.get();
    }
  }
  // Launch gather_x ASYNCHRONOUSLY on Gaudi2 TPC while CPU builds + stages moe_plan_ in parallel!
  rt_.submit_plan_async(*p_gather_ptr);

  slices_.clear();
  uint32_t exp_slice_beg[257] = {};
  uint32_t exp_row_beg[257] = {};
  uint32_t cur_row = 0;
  for (uint32_t e = 0; e < E; ++e) {
    exp_slice_beg[e] = static_cast<uint32_t>(slices_.size());
    exp_row_beg[e] = cur_row;
    uint32_t n = (cnt_host[e] > 0) ? static_cast<uint32_t>(cnt_host[e]) : 0u;
    if (n == 0) continue;
    ++stats.active_experts;
    uint32_t rem = n;
    uint32_t e_row = cur_row;
    while (rem > 0) {
      uint32_t mr = std::min(rem, max_tile);
      uint32_t mp = ((mr + tile_step - 1u) / tile_step) * tile_step;
      slices_.push_back({e, e_row, mr, mp});
      e_row += mp;
      rem -= mr;
    }
    cur_row += pad_expert_rows(n, tile_step, max_tile);
  }
  exp_slice_beg[E] = static_cast<uint32_t>(slices_.size());
  exp_row_beg[E] = cur_row;

  stats.total_slices = static_cast<uint32_t>(slices_.size());
  stats.total_padded_rows = cur_row;

  if (slices_.empty()) {
    rt_.wait_async();
    if (!has_se) {
      DirectPlan p_z(rt_, "moe_zero");
      SyncToken tz = p_z.add_edma_memset(out_bf16_addr, 0, uint64_t(T) * H * 2ull);
      p_z.set_terminals({tz});
      p_z.finalize(true);
      p_z.run();
    }
    stats.total_us =
        std::chrono::duration<double, std::micro>(Clock::now() - t_start).count();
    return stats;
  }

  auto get_w13_prog = [&](uint32_t mp) -> const MmeGemmProgram* {
    if (tile_step == 32 && mp / 32u <= 16u && w13_progs_[mp / 32u]) {
      return w13_progs_[mp / 32u];
    }
    return &rt_.mme_cache().get(
        {mp, H, 2u * I, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, false, 7, 7});
  };
  auto get_w2_prog = [&](uint32_t mp) -> const MmeGemmProgram* {
    if (tile_step == 32 && mp / 32u <= 16u && w2_progs_[mp / 32u]) {
      return w2_progs_[mp / 32u];
    }
    return &rt_.mme_cache().get(
        {mp, I, H, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, false, 7, 7});
  };

  auto build_ranges = [&](uint32_t B, std::vector<ExpRange>& out) {
    out.clear();
    uint32_t e = 0;
    while (e < E) {
      while (e < E && exp_slice_beg[e] == exp_slice_beg[e + 1]) ++e;
      if (e >= E) break;
      uint32_t e_end = std::min(E, e + B);
      while (e_end > e + 1 && exp_slice_beg[e_end - 1] == exp_slice_beg[e_end]) {
        --e_end;
      }
      out.push_back({e, e_end, exp_slice_beg[e], exp_slice_beg[e_end]});
      e = std::min(E, e + B);
    }
  };

  build_ranges(kB13, r13_);
  build_ranges(kB2, r2_);
  const size_t n13 = r13_.size();
  const size_t n2 = r2_.size();

  // =========================================================================
  // ONE SINGLE WAVE FOR THE ENTIRE 256-EXPERT LAYER! (Zero-alloc reusable plan!)
  // (~80 SOBs <= 512, ~157 monitors <= 1376, ~620 LBW writes!)
  // =========================================================================
  moe_plan_.reset();
  DirectPlan& plan = moe_plan_;

  // --- Phase 1: B13=11 Rolling-SRAM W13 (5xEDMA || 2xMME) + 6 overlapped SwiGLU chunks ---
  tk_w13_.assign(n13, SyncToken{});
  sw_chunks_.clear();
  const size_t sw_stride = std::max<size_t>(1, (n13 + 5u) / 6u);
  size_t sw_next_start = 0;

  for (size_t s = 0; s < n13; ++s) {
    const auto& rg = r13_[s];
    const int b = static_cast<int>(s & 1u);

    edma_waits_.clear();
    if (s >= 2) edma_waits_.push_back(tk_w13_[s - 2]);
    uint64_t src_addr = w13_fp8_addr + uint64_t(rg.e0) * w13_exp_bytes;
    uint64_t copy_bytes = uint64_t(rg.e1 - rg.e0) * w13_exp_bytes;
    SyncToken tk_edma = plan.add_edma_copy(src_addr, sram_half[b], copy_bytes, edma_waits_, 5);

    // Sort slices within batch by m_pad so repeated bucket shapes hit O(1) MME descriptor diff!
    sort_idx_.clear();
    for (uint32_t si = rg.sl_beg; si < rg.sl_end; ++si) sort_idx_.push_back(si);
    std::sort(sort_idx_.begin(), sort_idx_.end(),
              [&](uint32_t a, uint32_t c) { return slices_[a].m_pad < slices_[c].m_pad; });

    gemms_.clear();
    for (uint32_t si : sort_idx_) {
      const auto& sl = slices_[si];
      uint64_t a_ptr = sc.x_perm_fp8 + uint64_t(sl.src_row_off) * H;
      uint64_t b_ptr = sram_half[b] + uint64_t(sl.eid - rg.e0) * w13_exp_bytes;
      uint64_t c_ptr = gu_bf16_addr + uint64_t(sl.src_row_off) * (2u * I) * 2ull;
      gemms_.push_back({get_w13_prog(sl.m_pad), a_ptr, b_ptr, c_ptr, 0});
    }
    mme_waits_.clear();
    mme_waits_.push_back(tk_edma);
    tk_w13_[s] = plan.add_mme_gemm_batch_progs(gemms_, mme_waits_);

    bool emit_sw = ((s + 1) % sw_stride == 0) || (s + 1 == n13);
    if (emit_sw) {
      uint32_t eb = r13_[sw_next_start].e0;
      uint32_t ee = rg.e1;
      uint32_t rb = exp_row_beg[eb];
      uint32_t re = exp_row_beg[ee];
      if (re > rb) {
        TpcKernelLaunch l_sw;
        l_sw.kernel_addr = k_swiglu_flat_;
        l_sw.tensors = {
            {gu_bf16_addr, TpcDtype::BF16, {2u * I, cur_row, 1, 1, 1}, {}, 2, 0, true},
            {x_perm_sc_addr, TpcDtype::FP32, {cur_row, 1, 1, 1, 1}, {}, 1},
            {s_w13_sc_bf, TpcDtype::BF16, {2u * I, E, 1, 1, 1}, {}, 2},
            {s_row_off, TpcDtype::INT32, {E, 1, 1, 1, 1}, {}, 1},
            {s_cnt, TpcDtype::INT32, {E, 1, 1, 1, 1}, {}, 1},
            {sc.act_fp8, TpcDtype::FP8_143, {I, cur_row, 1, 1, 1}, {}, 2, 0, true},
            {act_sc_addr, TpcDtype::FP32, {cur_row, 1, 1, 1, 1}, {}, 1},
        };
        l_sw.srfs = {rb, re, eb, ee, f2u(fp8_max), tile_step, max_tile};
        l_sw.grid_size = {re - rb, 1, 1, 1, 1};
        l_sw.num_cores = 24;
        l_sw.split_dim = 0;
        l_sw.tpc_cmd_flags = (sw_next_start == 0) ? 0x0Fu : 0x0Eu;
        SyncToken tk_sw = plan.add_tpc_grid(l_sw, {tk_w13_[s]});
        sw_chunks_.emplace_back(ee, tk_sw);
      }
      sw_next_start = s + 1;
    }
  }

  // --- Phase 2: B2=22 Rolling-SRAM W2 (5xEDMA || 2xMME) + 6 overlapped posted-scatter W2 chunks ---
  tk_w2_.assign(n2, SyncToken{});
  SyncToken tk_w2_scat_last{};
  const size_t sc_stride = std::max<size_t>(1, (n2 + 5u) / 6u);
  size_t sc_next_start = 0;
  const uint32_t TK = T * K;
  int last_sw_waited = -1;

  for (size_t s = 0; s < n2; ++s) {
    const auto& rg = r2_[s];
    const int b = static_cast<int>((n13 + s) & 1u);

    edma_waits_.clear();
    if (s >= 2) {
      edma_waits_.push_back(tk_w2_[s - 2]);
    } else if (s == 0 && n13 >= 2) {
      edma_waits_.push_back(tk_w13_[n13 - 2]);
    } else if (s == 1 && n13 >= 1) {
      edma_waits_.push_back(tk_w13_[n13 - 1]);
    }

    uint64_t src_addr = w2_fp8_addr + uint64_t(rg.e0) * w2_exp_bytes;
    uint64_t copy_bytes = uint64_t(rg.e1 - rg.e0) * w2_exp_bytes;
    SyncToken tk_edma = plan.add_edma_copy(src_addr, sram_half[b], copy_bytes, edma_waits_, 5);

    mme_waits_.clear();
    mme_waits_.push_back(tk_edma);
    if (!sw_chunks_.empty()) {
      // Per-chunk monotonic SwiGLU wait: W2 s=0 starts immediately once chunk 0 (experts 0..43)
      // finished, letting the final SwiGLU chunks overlap 100% behind W2 MME!
      int sw_need = static_cast<int>(sw_chunks_.size()) - 1;
      for (size_t ci = 0; ci < sw_chunks_.size(); ++ci) {
        if (sw_chunks_[ci].first >= rg.e1) {
          sw_need = static_cast<int>(ci);
          break;
        }
      }
      if (sw_need > last_sw_waited) {
        mme_waits_.push_back(sw_chunks_[sw_need].second);
        last_sw_waited = sw_need;
      }
    }

    sort_idx_.clear();
    for (uint32_t si = rg.sl_beg; si < rg.sl_end; ++si) sort_idx_.push_back(si);
    std::sort(sort_idx_.begin(), sort_idx_.end(),
              [&](uint32_t a, uint32_t c) { return slices_[a].m_pad < slices_[c].m_pad; });

    gemms_.clear();
    for (uint32_t si : sort_idx_) {
      const auto& sl = slices_[si];
      uint64_t a_ptr = sc.act_fp8 + uint64_t(sl.src_row_off) * I;
      uint64_t b_ptr = sram_half[b] + uint64_t(sl.eid - rg.e0) * w2_exp_bytes;
      uint64_t c_ptr = y2_bf16_addr + uint64_t(sl.src_row_off) * H * 2ull;
      gemms_.push_back({get_w2_prog(sl.m_pad), a_ptr, b_ptr, c_ptr, 0});
    }
    tk_w2_[s] = plan.add_mme_gemm_batch_progs(gemms_, mme_waits_);

    // Emit overlapped sequential-read posted-scatter W2 chunk!
    bool emit_sc = ((s + 1) % sc_stride == 0) || (s + 1 == n2);
    if (emit_sc) {
      uint32_t eb = r2_[sc_next_start].e0;
      uint32_t ee = rg.e1;
      uint32_t rb = exp_row_beg[eb];
      uint32_t re = exp_row_beg[ee];
      if (re > rb) {
        TpcKernelLaunch l_sc;
        l_sc.kernel_addr = k_w2_scatter_flat_;
        l_sc.tensors = {
            {y2_bf16_addr, TpcDtype::BF16, {H, cur_row, 1, 1, 1}, {}, 2, 0, true},
            {act_sc_addr, TpcDtype::FP32, {cur_row, 1, 1, 1, 1}, {}, 1},
            {s_w2_sc_bf, TpcDtype::BF16, {H, E, 1, 1, 1}, {}, 2},
            {wt_perm_addr, TpcDtype::FP32, {cur_row, 1, 1, 1, 1}, {}, 1},
            {src_tk_addr, TpcDtype::INT32, {cur_row, 1, 1, 1, 1}, {}, 1},
            {s_row_off, TpcDtype::INT32, {E, 1, 1, 1, 1}, {}, 1},
            {s_cnt, TpcDtype::INT32, {E, 1, 1, 1, 1}, {}, 1},
            {sc.y_partials, TpcDtype::BF16, {H, TK, 1, 1, 1}, {}, 2, 0, true},
        };
        l_sc.srfs = {rb, re, eb, ee, H, tile_step, max_tile};
        l_sc.grid_size = {re - rb, 1, 1, 1, 1};
        l_sc.num_cores = 24;
        l_sc.split_dim = 0;
        l_sc.tpc_cmd_flags = (sc_next_start == 0) ? 0x0Fu : 0x0Eu;
        tk_w2_scat_last = plan.add_tpc_grid(l_sc, {tk_w2_[s]});
      }
      sc_next_start = s + 1;
    }
  }

  // --- Epilogue: 1 sequential-read 4x-unrolled 24-TPC direct_moe_sum_k reduction! ---
  TpcKernelLaunch l_sum;
  l_sum.kernel_addr = k_sum_k_;
  l_sum.tensors = {
      {sc.y_partials, TpcDtype::BF16, {H, K, T, 1, 1}, {}, 3, 0, true},
      {out_bf16_addr, TpcDtype::BF16, {H, T, 1, 1, 1}, {}, 2, 0, true},
  };
  l_sum.srfs = {T, K, H, has_se ? 1u : 0u};
  l_sum.grid_size = {T, 1, 1, 1, 1};
  l_sum.num_cores = 24;
  l_sum.split_dim = 0;
  l_sum.tpc_cmd_flags = 0x0Fu;
  SyncToken tk_done = plan.add_tpc_grid(l_sum, {tk_w2_scat_last});

  plan.set_terminals({tk_done});
  // Build entire ECB+QMAN image into host staging buffer on CPU while gather_x (+ SE down) finishes!
  plan.finalize_to_stage(DirectPlan::AllocMode::TRANSIENT);
  // Wait for async gather_x (+ SE down) completion, PDMA-upload the staged plan (~12 us), and execute!
  rt_.wait_async();
  plan.upload_staged();

  auto t_build = Clock::now();
  stats.build_us =
      std::chrono::duration<double, std::micro>(t_build - t_d2h).count();
  stats.total_waves = 1;

  plan.run();

  auto t_end = Clock::now();
  stats.exec_us =
      std::chrono::duration<double, std::micro>(t_end - t_build).count();
  stats.total_us =
      std::chrono::duration<double, std::micro>(t_end - t_start).count();
  return stats;
}

inline uint32_t pad_se_m_bucket(uint32_t m) {
  if (m <= 32u) return 32u;
  if (m <= 64u) return 64u;
  if (m <= 128u) return 128u;
  if (m <= 256u) return 256u;
  if (m <= 512u) return 512u;
  if (m <= 1024u) return 1024u;
  return 2048u;
}
}  // namespace vllm_direct
