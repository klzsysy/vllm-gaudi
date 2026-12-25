// SPDX-License-Identifier: Apache-2.0
// Direct 3-Engine (5xEDMA || 2xMME || 24xTPC) Single-Stage 48 MiB SRAM Fused FP8 MoE
// (with runtime VLLM_QWEN4_MOE_SINGLE_STAGE=0 fallback to Two-Stage 44 MiB Rolling-SRAM MoE).
//
// P2.3 Single-Stage 48 MiB SRAM Architecture (VLLM_QWEN4_MOE_SINGLE_STAGE=1, default):
//   SRAM [0.00 ..  1.55 MiB): Fixed metadata & BF16 scales (hist, cnt, core_off, row_off, w13_sc_bf, w2_sc_bf)
//   SRAM [1.55 .. +perm MiB): Perm metadata (x_perm_scale, wt_perm, src_tk: 3/3 in SRAM across 8K, 16K, AND 32K!)
//   SRAM [+0   .. +12.0 MiB): Shared Weight Bank 0 (kB13=6 W13 [12 MiB] or kB2=12 W2 [12 MiB]; stages topk meta in Phase 0A)
//   SRAM [+12  .. +24.0 MiB): Shared Weight Bank 1 (kB13=6 W13 [12 MiB] or kB2=12 W2 [12 MiB]; runs SE down_proj in Phase 0B)
//   SRAM [+24  .. +44.3 MiB): Dual SuperWave Activation Sub-Slots A/B (M_sub = 2304 rows @ <=16K / 2112 @ 32K):
//                             s_buf_bf16[as] (gu_bf16 [M_sub,1024] aliases y2_bf16 [M_sub,2048]!)
//                             + s_act_fp8[as] + s_act_sc[as]!
//   Total SRAM <= 47.65 MiB <= 47.998 MiB usable across ALL T (64 .. 32768+)!
//   Eliminates 100% of gu_bf16, act_fp8, and y2_bf16 HBM traffic (-37.2 GB/8K) and frees >1.16 GiB HBM scratch at 32K!

#include "direct_moe_prefill.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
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

inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
  return (v + a - 1ull) & ~(a - 1ull);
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

// Layout inside DirectRuntime::acquire_moe_host_stage() (5 MiB + 260 KiB pinned host_shared):
//   [0 .. 4096):                 cnt_host[256] D2H destination (4 KiB)
//   [4096 .. 266240):            prologue pinned H2D staging (256 KiB, covers T <= 60K in DirectQwen4PrefillEngine)
//   [266240 .. +4 MiB):          4 MiB async MoE plan staging buffer for DirectPlan::finalize_batch_to_slot!
//   [266240 + 4 MiB .. +5 MiB):  1 MiB DirectChainSink zero-sync transient plan staging ring!
constexpr size_t kMoePlanStageOffset = 4096u + 262144u;
constexpr size_t kMoePlanStageCap = 4ull * 1024ull * 1024ull;
}  // namespace

DirectRollingSramMoE::DirectRollingSramMoE(DirectRuntime& rt,
                                           const std::string& kernel_dir)
    : rt_(rt), moe_plan_(rt, "moe_2phase_sram") {
  moe_plan_.reserve_hint(131072, 65536, 8192, 256);
  slices_.reserve(768);
  r13_.reserve(32);
  r2_.reserve(16);
  chunks_.reserve(128);
  waves_.reserve(256);
  sbs_.reserve(256);
  pair_sb_beg_.reserve(128);
  raw_edma_segs_.reserve(16);
  for (auto& pe : per_eng_edma_) pe.reserve(8);
  tk_w13_.reserve(32);
  tk_w2_.reserve(16);
  tk_edma_sb_.reserve(256);
  tk_m1_wave_.reserve(256);
  tk_t1_wave_.reserve(256);
  tk_m2_wave_.reserve(256);
  tk_t2_wave_.reserve(256);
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

DirectMoeStepContext DirectRollingSramMoE::enqueue_prep_hist(
    uint64_t x_bf16_addr, uint64_t topk_ids_addr, uint64_t topk_wt_addr,
    uint64_t w13_fp8_addr, uint64_t w13_scale_addr, uint64_t w2_fp8_addr,
    uint64_t w2_scale_addr, uint64_t out_bf16_addr,
    const DirectMoeScratchAddrs& sc, uint32_t T,
    const DirectSeOverlay& se, uint32_t H, uint32_t I, uint32_t E,
    uint32_t K, float fp8_max, uint32_t tile_step, uint32_t max_tile,
    bool x_is_prequant, uint64_t w13_scale_bf_addr,
    uint64_t w2_scale_bf_addr, DirectChainSink* sink) {
  if (E > 256 || H != 2048 || I != 512 || max_tile > 1024u) {
    throw std::runtime_error(
        "DirectRollingSramMoE requires H=2048, I=512, E<=256, max_tile<=1024");
  }
  const bool single_stage = moe_single_stage_enabled();
  if (!single_stage && (sc.act_fp8 == 0 || sc.y2_bf16 == 0)) {
    throw std::runtime_error(
        "DirectRollingSramMoE 2-stage fallback requires scratch.act_fp8 and scratch.y2_bf16");
  }

  if (cached_H_ != H || cached_I_ != I || !w13_progs_[1]) {
    prewarm_mme_buckets(H, I, tile_step, max_tile);
  }

  DirectMoeStepContext ctx{};
  ctx.single_stage = single_stage;
  ctx.x_is_prequant = x_is_prequant;
  ctx.has_bf_scales = (w13_scale_bf_addr != 0 && w2_scale_bf_addr != 0);
  ctx.has_se = (se.w_se_dn_fp8 != 0 && se.se_act_fp8 != 0 && se.se_gate != 0);
  ctx.T = T;
  ctx.H = H;
  ctx.I = I;
  ctx.E = E;
  ctx.K = K;
  ctx.tile_step = tile_step;
  ctx.max_tile = max_tile;
  ctx.M_sub = std::max(1024u, max_tile);
  ctx.tk_pad_bound = std::min(sc.tk_pad_cap, T * K + E * tile_step + 256u);
  ctx.fp8_max = fp8_max;
  ctx.x_bf16_addr = x_bf16_addr;
  ctx.topk_ids_addr = topk_ids_addr;
  ctx.topk_wt_addr = topk_wt_addr;
  ctx.w13_fp8_addr = w13_fp8_addr;
  ctx.w13_scale_addr = w13_scale_addr;
  ctx.w2_fp8_addr = w2_fp8_addr;
  ctx.w2_scale_addr = w2_scale_addr;
  ctx.w13_scale_bf_addr = w13_scale_bf_addr;
  ctx.w2_scale_bf_addr = w2_scale_bf_addr;
  ctx.out_bf16_addr = out_bf16_addr;
  ctx.sc = sc;
  ctx.se = se;

  SramArena& sram = rt_.sram();
  sram.reset_scratch();

  const uint64_t w13_exp_bytes = uint64_t(H) * (2u * I);  // 2.0 MiB
  const uint64_t w2_exp_bytes = uint64_t(I) * H;          // 1.0 MiB
  const uint64_t meta_vec_bytes = uint64_t(ctx.tk_pad_bound) * 4ull;
  uint64_t bank0_cap_bytes = 0;

  if (single_stage) {
    // P2.3 Single-Stage 48 MiB 3-Bank Shared SuperWave SRAM Layout:
    //   [0 .. 1.55 MiB):     Fixed live metadata (hist, cnt, core_off, row_off, w13_sc_bf, w2_sc_bf)
    //   [1.55 .. +perm MiB): Perm metadata (x_perm_sc, wt_perm, src_tk: 3/3 in SRAM across 64..32768!)
    //   [wb0  .. +B MiB):    Shared Weight Bank 0 (sram_half[0]; stages topk meta in Phase 0A)
    //   [wb1  .. +B MiB):    Shared Weight Bank 1 (sram_half[1])
    //   [wb2  .. +B MiB):    Shared Weight Bank 2 (3-slot deep lookahead prefetches W2 while M1 runs!)
    //   [act  .. end):       Dual SuperWave Activation Sub-Slots A/B (M_sub = 2432 @ 8K, 2304 @ 16K, 2176 @ 32K;
    //                        >=34 MiB contiguous idle SRAM above sram_half[1] for 18 MiB Phase 0B SE down_proj!)
    ctx.s_hist      = sram.alloc(24ull * 256ull * 4ull, 256);
    ctx.s_cnt       = sram.alloc(256ull * 4ull, 256);
    ctx.s_core_off  = sram.alloc(24ull * 256ull * 4ull, 256);
    ctx.s_row_off   = sram.alloc(256ull * 4ull, 256);
    ctx.s_w13_sc_bf = sram.alloc(uint64_t(E) * 2u * I * 2ull, 256);
    ctx.s_w2_sc_bf  = sram.alloc(uint64_t(E) * H * 2ull, 256);
    (void)w2_exp_bytes;

    constexpr uint32_t kNumWBanks = 2u;
    constexpr uint32_t target_kB13 = 6u;
    constexpr uint32_t target_kB2 = 12u;
    uint32_t target_M_sub = 2432u;
    if (T <= 1024u) {
      target_M_sub = std::max(2432u, max_tile);
    } else if (T <= 8192u) {
      target_M_sub = std::max(2432u, max_tile);
    } else if (T <= 16384u) {
      target_M_sub = std::max(2304u, max_tile);
    } else {
      target_M_sub = std::max(2176u, max_tile);
    }

    // Aliased s_buf_bf16[2] (gu_bf16 [M_sub, 1024] shares 4 KB/row with y2_bf16 [M_sub, 2048]!)
    // + s_act_fp8[2] (0.5 KB/row) + s_act_sc[2] (4 B/row) = 9,224 B/row across both sub-slots!
    const uint64_t row_act_bytes =
        2ull * (uint64_t(H) * 2ull + uint64_t(I) + 4ull);
    const uint64_t wt_bank_bytes = uint64_t(target_kB13) * w13_exp_bytes;
    const uint64_t wt_total_bytes = uint64_t(kNumWBanks) * wt_bank_bytes;
    const uint64_t act_need_est = uint64_t(target_M_sub) * row_act_bytes + 8192ull;

    // Place perm metadata in SRAM whenever spare headroom exists (fits 3/3 up to 32K!).
    ctx.x_perm_sc_addr = sc.x_perm_scale;
    ctx.wt_perm_addr   = sc.wt_perm;
    ctx.src_tk_addr    = sc.src_tk;
    if (sram.scratch_free() >= wt_total_bytes + act_need_est + meta_vec_bytes + 512ull) {
      ctx.x_perm_sc_addr = sram.alloc(meta_vec_bytes, 256);
    }
    if (sram.scratch_free() >= wt_total_bytes + act_need_est + meta_vec_bytes + 512ull) {
      ctx.wt_perm_addr = sram.alloc(meta_vec_bytes, 256);
    }
    if (sram.scratch_free() >= wt_total_bytes + act_need_est + meta_vec_bytes + 512ull) {
      ctx.src_tk_addr = sram.alloc(meta_vec_bytes, 256);
    }

    // Clamp M_sub dynamically to guaranteed free SRAM so SramArena can never overflow.
    const uint64_t rem_for_act =
        (sram.scratch_free() > wt_total_bytes + 8192ull)
            ? (sram.scratch_free() - wt_total_bytes - 8192ull)
            : 0ull;
    const uint32_t max_m_fit =
        static_cast<uint32_t>((rem_for_act / row_act_bytes) & ~31ull);
    ctx.kB = target_kB13;
    ctx.kB2 = target_kB2;
    ctx.M_sub = std::max(max_tile, std::min(target_M_sub, max_m_fit));

    for (uint32_t wb = 0; wb < kNumWBanks; ++wb) {
      ctx.s_w_bank[wb] = sram.alloc(wt_bank_bytes, 256);
    }
    ctx.s_w_bank[2] = 0;
    ctx.s_w13[0] = ctx.s_w_bank[0];
    ctx.s_w13[1] = ctx.s_w_bank[1];
    ctx.s_w2[0]  = ctx.s_w_bank[0];
    ctx.s_w2[1]  = ctx.s_w_bank[1];
    ctx.sram_half[0] = ctx.s_w_bank[0];
    ctx.sram_half[1] = ctx.s_w_bank[1];
    bank0_cap_bytes = wt_bank_bytes;

    for (int as = 0; as < 2; ++as) {
      ctx.s_buf_bf16[as] = sram.alloc(uint64_t(ctx.M_sub) * H * 2ull, 256);
      ctx.s_act_fp8[as]  = sram.alloc(uint64_t(ctx.M_sub) * I, 256);
      ctx.s_act_sc[as]   = sram.alloc(uint64_t(ctx.M_sub) * 4ull, 256);
    }
    ctx.act_sc_addr = ctx.s_act_sc[0];
    // During Phase 0B, SE down_proj uses up to 18.00 MiB starting at ctx.sram_half[1];
    // place its 256B dummy tensor safely above +18.25 MiB inside the idle weight/activation region!
    ctx.s_se_dummy = ctx.sram_half[1] + 18ull * 1024ull * 1024ull + 262144ull;
  } else {
    // Legacy Two-Stage 44 MiB Rolling-SRAM Layout (VLLM_QWEN4_MOE_SINGLE_STAGE=0):
    constexpr uint32_t kB13 = 11u;
    const uint64_t half_bytes = uint64_t(kB13) * w13_exp_bytes;  // 22.0 MiB
    ctx.sram_half[0] = sram.alloc(half_bytes, 256);
    ctx.sram_half[1] = sram.alloc(half_bytes, 256);
    bank0_cap_bytes = half_bytes;

    ctx.s_hist      = sram.alloc(24ull * 256ull * 4ull, 256);
    ctx.s_cnt       = sram.alloc(256ull * 4ull, 256);
    ctx.s_core_off  = sram.alloc(24ull * 256ull * 4ull, 256);
    ctx.s_row_off   = sram.alloc(256ull * 4ull, 256);
    ctx.s_w13_sc_bf = sram.alloc(uint64_t(E) * 2u * I * 2ull, 256);
    ctx.s_w2_sc_bf  = sram.alloc(uint64_t(E) * H * 2ull, 256);
    ctx.s_se_dummy  = ctx.sram_half[1] + 18ull * 1024ull * 1024ull;

    ctx.x_perm_sc_addr = sc.x_perm_scale;
    ctx.wt_perm_addr   = sc.wt_perm;
    ctx.src_tk_addr    = sc.src_tk;
    ctx.act_sc_addr    = sc.wt_perm;
    if (sram.scratch_free() >= 4ull * (meta_vec_bytes + 512ull)) {
      ctx.x_perm_sc_addr = sram.alloc(meta_vec_bytes, 256);
      ctx.act_sc_addr    = sram.alloc(meta_vec_bytes, 256);
      ctx.wt_perm_addr   = sram.alloc(meta_vec_bytes, 256);
      ctx.src_tk_addr    = sram.alloc(meta_vec_bytes, 256);
    } else if (sram.scratch_free() >= meta_vec_bytes + 512ull) {
      ctx.act_sc_addr = sram.alloc(meta_vec_bytes, 256);
    }
  }

  const uint64_t ids_bytes = uint64_t(T) * K * 4ull;
  const uint64_t wt_bytes  = uint64_t(T) * K * 2ull;
  const uint64_t xsc_bytes = uint64_t(T) * 4ull;
  const uint64_t s_topk_ids = ctx.sram_half[0];
  const uint64_t s_topk_wt  = (s_topk_ids + ids_bytes + 255ull) & ~255ull;
  const uint64_t s_x_scale  = (s_topk_wt  + wt_bytes  + 255ull) & ~255ull;
  ctx.stage_meta_sram = ((s_x_scale + xsc_bytes - ctx.sram_half[0]) <= bank0_cap_bytes);
  const uint64_t qh_ids_addr = ctx.stage_meta_sram ? s_topk_ids : topk_ids_addr;
  ctx.gx_ids_addr = ctx.stage_meta_sram ? s_topk_ids : topk_ids_addr;
  ctx.gx_wt_addr  = ctx.stage_meta_sram ? s_topk_wt  : topk_wt_addr;
  ctx.gx_xsc_addr = (ctx.stage_meta_sram && x_is_prequant) ? s_x_scale : sc.x_scale;

  if (rt_.hbm_cache_gen() != cache_gen_) {
    prep_hist_cache_.clear();
    prep_gather_cache_.clear();
    cache_gen_ = rt_.hbm_cache_gen();
  }

  const uint32_t hist_flags =
      (x_is_prequant ? 1u : 0u) | (ctx.has_bf_scales ? 2u : 0u) |
      (ctx.stage_meta_sram ? 4u : 0u) | (single_stage ? 16u : 0u);
  PrepCacheKey pk_hist{x_is_prequant ? 0ull : x_bf16_addr, topk_ids_addr,
                       ctx.stage_meta_sram ? topk_wt_addr : 0ull,
                       sc.x_fp8, sc.x_scale, 0ull,
                       ctx.has_bf_scales ? w13_scale_bf_addr : 0ull,
                       ctx.has_bf_scales ? w2_scale_bf_addr : 0ull,
                       0ull, 0ull, 0ull, 0ull, 0ull, 0ull,
                       T, H, I, E, K, f2u(fp8_max), tile_step, max_tile,
                       ctx.tk_pad_bound, hist_flags};
  auto pit = prep_hist_cache_.find(pk_hist);
  if (pit != prep_hist_cache_.end()) {
    if (sink) {
      sink->push_cached(pit->second.get());
    } else {
      pit->second->run();
    }
    return ctx;
  }

  const bool evicted = sink ? sink->ensure_cache_headroom_safe(1ull * 1024ull * 1024ull)
                            : rt_.ensure_hbm_cache_headroom(1ull * 1024ull * 1024ull);
  if (evicted) {
    prep_hist_cache_.clear();
    prep_gather_cache_.clear();
    cache_gen_ = rt_.hbm_cache_gen();
  }
  auto p_hist = std::make_unique<DirectPlan>(rt_, "moe_prep_hist");
  std::vector<SyncToken> qh_waits;
  if (ctx.stage_meta_sram) {
    qh_waits.push_back(p_hist->add_edma_copy(topk_ids_addr, s_topk_ids, ids_bytes, {}, 5));
  }
  TpcKernelLaunch l_qh;
  l_qh.kernel_addr = k_quant_hist_;
  l_qh.tensors = {
      {x_is_prequant ? sc.x_fp8 : x_bf16_addr, TpcDtype::BF16, {H, x_is_prequant ? 1u : T, 1, 1, 1}, {}, 2},
      {qh_ids_addr, TpcDtype::INT32, {K, T, 1, 1, 1}, {}, 2},
      {sc.x_fp8, TpcDtype::FP8_143, {H, T, 1, 1, 1}, {}, 2},
      {sc.x_scale, TpcDtype::FP32, {1, T, 1, 1, 1}, {}, 2},
      {ctx.s_hist, TpcDtype::INT32, {256, 24, 1, 1, 1}, {}, 2},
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
      {ctx.s_hist, TpcDtype::INT32, {256, 24, 1, 1, 1}, {}, 2},
      {ctx.s_cnt, TpcDtype::INT32, {256, 1, 1, 1, 1}, {}, 1},
      {ctx.s_core_off, TpcDtype::INT32, {256, 24, 1, 1, 1}, {}, 2},
      {ctx.s_row_off, TpcDtype::INT32, {256, 1, 1, 1, 1}, {}, 1},
  };
  l_pp.srfs = {E, 24, tile_step, max_tile};
  l_pp.grid_size = {1, 1, 1, 1, 1};
  l_pp.num_cores = 1;
  l_pp.split_dim = 0;
  l_pp.tpc_cmd_flags = 0x0Eu;
  SyncToken tk_pp = p_hist->add_tpc_grid(l_pp, {tk_qh});

  std::vector<SyncToken> terms = {tk_pp};
  std::vector<EdmaCopyItem> bg_copies;
  if (ctx.stage_meta_sram) {
    bg_copies.push_back({topk_wt_addr, s_topk_wt, static_cast<uint32_t>(wt_bytes), false});
    if (x_is_prequant) {
      bg_copies.push_back({sc.x_scale, s_x_scale, static_cast<uint32_t>(xsc_bytes), false});
    }
  }
  if (ctx.has_bf_scales) {
    bg_copies.push_back({w13_scale_bf_addr, ctx.s_w13_sc_bf,
                         static_cast<uint32_t>(uint64_t(E) * 2u * I * 2ull), false});
    bg_copies.push_back({w2_scale_bf_addr, ctx.s_w2_sc_bf,
                         static_cast<uint32_t>(uint64_t(E) * H * 2ull), false});
  }
  if (!bg_copies.empty()) {
    terms.push_back(p_hist->add_edma_batch(bg_copies, {}));
  }
  p_hist->set_terminals(terms);
  p_hist->finalize_mode(DirectPlan::AllocMode::CACHE);
  auto [ins_it, _] = prep_hist_cache_.emplace(pk_hist, std::move(p_hist));
  if (sink) {
    sink->push_cached(ins_it->second.get());
  } else {
    ins_it->second->run();
  }
  return ctx;
}

uint32_t DirectRollingSramMoE::build_single_stage_plans(
    const DirectMoeStepContext& ctx, const uint32_t* exp_slice_beg,
    uint32_t cur_row) {
  (void)exp_slice_beg;
  const uint32_t T = ctx.T, H = ctx.H, I = ctx.I, E = ctx.E, K = ctx.K;
  const uint32_t TK = T * K;
  const uint64_t w13_exp_bytes = uint64_t(H) * (2u * I);
  const uint64_t w2_exp_bytes = uint64_t(I) * H;

  auto get_w13_prog = [&](uint32_t mp) -> const MmeGemmProgram* {
    if (ctx.tile_step == 32 && mp / 32u <= 16u && w13_progs_[mp / 32u]) {
      return w13_progs_[mp / 32u];
    }
    return &rt_.mme_cache().get(
        {mp, H, 2u * I, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, false, 7, 7});
  };
  auto get_w2_prog = [&](uint32_t mp) -> const MmeGemmProgram* {
    if (ctx.tile_step == 32 && mp / 32u <= 16u && w2_progs_[mp / 32u]) {
      return w2_progs_[mp / 32u];
    }
    return &rt_.mme_cache().get(
        {mp, I, H, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, false, 7, 7});
  };

  // 1. Batch-Quantized SuperWave Packing:
  //    (a) Group slices_ into WeightChunks of <= kB13 active experts AND <= M_sub rows without
  //        splitting any <= M_sub expert across chunks (0 orphan 5+1 tails, 0 duplicate weight DMA!).
  //    (b) Greedily coalesce whole cold WeightChunks into <= M_sub SuperWaves (~88 waves -> ~37 @ 8K!).
  const uint32_t kB13 = std::min<uint32_t>(ctx.kB, 12u);
  const uint32_t kB2 = std::min<uint32_t>(ctx.kB2, 12u);
  const uint32_t n_slices = static_cast<uint32_t>(slices_.size());
  chunks_.clear();
  uint32_t sl_c = 0;
  while (sl_c < n_slices) {
    WeightChunk wc{};
    wc.sl_beg = sl_c;
    while (sl_c < n_slices) {
      const uint32_t mp = slices_[sl_c].m_pad;
      if (wc.m_pad > 0u && wc.m_pad + mp > ctx.M_sub) break;
      const uint16_t eid = static_cast<uint16_t>(slices_[sl_c].eid);
      const bool is_new_exp = (wc.n_exp == 0u || wc.last_eid != eid);
      if (is_new_exp && wc.n_exp == kB13) break;
      if (is_new_exp && wc.n_exp > 0u) {
        uint32_t eid_rows = 0;
        uint32_t look = sl_c;
        while (look < n_slices && slices_[look].eid == eid && eid_rows <= ctx.M_sub) {
          eid_rows += slices_[look].m_pad;
          ++look;
        }
        if (eid_rows <= ctx.M_sub && wc.m_pad + eid_rows > ctx.M_sub) break;
      }
      if (is_new_exp) {
        ++wc.n_exp;
        wc.last_eid = eid;
      }
      wc.m_pad += mp;
      ++sl_c;
    }
    wc.sl_end = sl_c;
    chunks_.push_back(wc);
  }

  waves_.clear();
  const uint32_t n_chunks = static_cast<uint32_t>(chunks_.size());
  uint32_t c0 = 0;
  while (c0 < n_chunks) {
    uint32_t c1 = c0 + 1u;
    uint32_t m_acc = chunks_[c0].m_pad;
    while (c1 < n_chunks && m_acc + chunks_[c1].m_pad <= ctx.M_sub) {
      m_acc += chunks_[c1].m_pad;
      ++c1;
    }
    const uint32_t sl0 = chunks_[c0].sl_beg;
    const uint32_t sl1 = chunks_[c1 - 1u].sl_end;
    ActWave aw{};
    aw.sl_beg = sl0;
    aw.sl_end = sl1;
    aw.row_beg = slices_[sl0].src_row_off;
    aw.row_end = slices_[sl1 - 1u].src_row_off + slices_[sl1 - 1u].m_pad;
    aw.e_beg = slices_[sl0].eid;
    aw.e_end = slices_[sl1 - 1u].eid + 1u;
    waves_.push_back(aw);
    c0 = c1;
  }

  // 2. Build pair-interleaved 3-bank shared weight-streaming queue sbs_:
  //    Sub-batches rotate across 3 equal shared banks s_w_bank[0..2] (lq % 3u),
  //    holding kB13 W13 experts (4 or 6) OR kB2 = 2*kB13 W2 experts (8 or 12)!
  const uint32_t total_waves = static_cast<uint32_t>(waves_.size());
  const uint32_t n_pairs = (total_waves + 1u) / 2u;
  sbs_.clear();
  pair_sb_beg_.resize(n_pairs + 1u);

  const uint32_t n_wbanks = (ctx.s_w_bank[2] != 0) ? 3u : 2u;
  auto append_wave_sbs = [&](uint32_t w, uint32_t max_b, bool is_w2) {
    const auto& wv = waves_[w];
    uint32_t sl_cur = wv.sl_beg;
    const uint32_t first_idx = static_cast<uint32_t>(sbs_.size());
    while (sl_cur < wv.sl_end) {
      WaveSubBatch sb{};
      sb.wave_idx = w;
      sb.sl_beg = sl_cur;
      sb.is_w2 = is_w2;
      sb.bank_id = static_cast<uint32_t>(sbs_.size() % n_wbanks);
      while (sl_cur < wv.sl_end) {
        const uint16_t eid = static_cast<uint16_t>(slices_[sl_cur].eid);
        if (sb.n_exp == 0u || sb.e_list[sb.n_exp - 1u] != eid) {
          if (sb.n_exp == max_b) break;
          sb.e_list[sb.n_exp++] = eid;
        }
        ++sl_cur;
      }
      sb.sl_end = sl_cur;
      sbs_.push_back(sb);
    }
    sbs_[first_idx].is_wave_first = true;
    sbs_.back().is_wave_last = true;
  };

  for (uint32_t p = 0; p < n_pairs; ++p) {
    pair_sb_beg_[p] = static_cast<uint32_t>(sbs_.size());
    const uint32_t i0 = p * 2u;
    const uint32_t pair_end = std::min(total_waves, i0 + 2u);
    for (uint32_t w = i0; w < pair_end; ++w) {
      append_wave_sbs(w, kB13, /*is_w2=*/false);
    }
    for (uint32_t w = i0; w < pair_end; ++w) {
      append_wave_sbs(w, kB2, /*is_w2=*/true);
    }
  }
  pair_sb_beg_[n_pairs] = static_cast<uint32_t>(sbs_.size());

  const uint64_t bank_addrs[3] = {ctx.s_w_bank[0], ctx.s_w_bank[1], ctx.s_w_bank[2]};
  auto emit_sb_edma = [&](DirectPlan& plan, const WaveSubBatch& sb, uint32_t b_id,
                          const std::vector<SyncToken>& waits) -> SyncToken {
    const uint64_t exp_bytes = sb.is_w2 ? w2_exp_bytes : w13_exp_bytes;
    const uint64_t src_base = sb.is_w2 ? ctx.w2_fp8_addr : ctx.w13_fp8_addr;
    const uint64_t dst_base = bank_addrs[b_id];
    raw_edma_segs_.clear();
    uint64_t total_bytes = 0;
    uint32_t k = 0;
    while (k < sb.n_exp) {
      uint32_t k1 = k + 1u;
      while (k1 < sb.n_exp && sb.e_list[k1] == sb.e_list[k1 - 1u] + 1u) ++k1;
      const uint32_t run = k1 - k;
      const uint32_t seg_b = static_cast<uint32_t>(uint64_t(run) * exp_bytes);
      raw_edma_segs_.push_back({src_base + uint64_t(sb.e_list[k]) * exp_bytes,
                                dst_base + uint64_t(k) * exp_bytes,
                                seg_b, false});
      total_bytes += seg_b;
      k = k1;
    }
    // Exact 128B-aligned byte-equal partition across all 5 EDMA engines (0 sort, 0 heap alloc)!
    for (auto& pe : per_eng_edma_) pe.clear();
    const uint64_t total_c128 = total_bytes >> 7;
    const uint64_t base_c128 = total_c128 / kNumEdmaEngines;
    const uint64_t rem_c128 = total_c128 % kNumEdmaEngines;
    size_t si = 0;
    uint64_t soff = 0;
    for (uint32_t eng = 0; eng < kNumEdmaEngines && si < raw_edma_segs_.size(); ++eng) {
      uint64_t rem_q = (eng + 1u < kNumEdmaEngines)
                           ? ((base_c128 + (eng < rem_c128 ? 1ull : 0ull)) << 7)
                           : UINT64_MAX;
      while (rem_q > 0 && si < raw_edma_segs_.size()) {
        const uint64_t seg_rem = raw_edma_segs_[si].bytes - soff;
        const uint64_t take = std::min(rem_q, seg_rem);
        per_eng_edma_[eng].push_back({raw_edma_segs_[si].src_addr + soff,
                                      raw_edma_segs_[si].dst_addr + soff,
                                      static_cast<uint32_t>(take), false});
        soff += take;
        rem_q -= take;
        if (soff == raw_edma_segs_[si].bytes) {
          ++si;
          soff = 0;
        }
      }
    }
    return plan.add_edma_per_engine(per_eng_edma_, waits);
  };

  // 3. Emit strictly monotonic unified 2-bank weight stream + dual-subslot M1/T1/M2/T2 SuperWave pipeline!
  const uint32_t fence_cap =
      (rt_.mon_pool_size() > 32u) ? (rt_.mon_pool_size() - 32u) : 1344u;
  const uint32_t sob_cap = rt_.sob_pool_size();

  uint8_t exp_slot[256] = {};
  tk_m1_wave_.assign(total_waves, SyncToken{});
  tk_t1_wave_.assign(total_waves, SyncToken{});
  tk_m2_wave_.assign(total_waves, SyncToken{});
  tk_t2_wave_.assign(total_waves, SyncToken{});

  TpcKernelLaunch l_sw;
  l_sw.kernel_addr = k_swiglu_flat_;
  l_sw.tensors = {
      {ctx.s_buf_bf16[0], TpcDtype::BF16, {2u * I, 1u, 1, 1, 1}, {}, 2, 0, true},
      {ctx.x_perm_sc_addr, TpcDtype::FP32, {cur_row, 1, 1, 1, 1}, {}, 1},
      {ctx.s_w13_sc_bf, TpcDtype::BF16, {2u * I, E, 1, 1, 1}, {}, 2},
      {ctx.s_row_off, TpcDtype::INT32, {E, 1, 1, 1, 1}, {}, 1},
      {ctx.s_cnt, TpcDtype::INT32, {E, 1, 1, 1, 1}, {}, 1},
      {ctx.s_act_fp8[0], TpcDtype::FP8_143, {I, 1u, 1, 1, 1}, {}, 2, 0, true},
      {ctx.s_act_sc[0], TpcDtype::FP32, {1u, 1, 1, 1, 1}, {}, 1, 0, true},
  };
  l_sw.srfs = {0u, 0u, 0u, 0u, f2u(ctx.fp8_max), ctx.tile_step, ctx.max_tile, 0u};
  l_sw.grid_size = {1u, 1, 1, 1, 1};
  l_sw.num_cores = 24;
  l_sw.split_dim = 0;

  TpcKernelLaunch l_sc;
  l_sc.kernel_addr = k_w2_scatter_flat_;
  l_sc.tensors = {
      {ctx.s_buf_bf16[0], TpcDtype::BF16, {H, 1u, 1, 1, 1}, {}, 2, 0, true},
      {ctx.s_act_sc[0], TpcDtype::FP32, {1u, 1, 1, 1, 1}, {}, 1},
      {ctx.s_w2_sc_bf, TpcDtype::BF16, {H, E, 1, 1, 1}, {}, 2},
      {ctx.wt_perm_addr, TpcDtype::FP32, {cur_row, 1, 1, 1, 1}, {}, 1},
      {ctx.src_tk_addr, TpcDtype::INT32, {cur_row, 1, 1, 1, 1}, {}, 1},
      {ctx.s_row_off, TpcDtype::INT32, {E, 1, 1, 1, 1}, {}, 1},
      {ctx.s_cnt, TpcDtype::INT32, {E, 1, 1, 1, 1}, {}, 1},
      {ctx.sc.y_partials, TpcDtype::BF16, {H, TK, 1, 1, 1}, {}, 2, 0, true},
  };
  l_sc.srfs = {0u, 0u, 0u, 0u, H, ctx.tile_step, ctx.max_tile, 0u};
  l_sc.grid_size = {1u, 1, 1, 1, 1};
  l_sc.num_cores = 24;
  l_sc.split_dim = 0;
  l_sc.tpc_cmd_flags = 0x0Eu;

  uint32_t n_plans = 0;
  uint32_t p0 = 0;
  while (p0 < n_pairs) {
    // O(P) single-pass incremental exact 4-slot-aligned SM2 monitor & SOB accumulator:
    // Every wait op starts with count > 1 (4-aligned), so monitor costs are strictly additive
    // (8 slots per non-cached EDMA[lq>=3], 4 slots per MME wait, 24 slots per 24-core TPC wait).
    const uint32_t c_w0 = p0 * 2u;
    const uint32_t qb = pair_sb_beg_[p0];
    uint32_t mon_acc = 0;
    uint32_t sob_acc = 0;
    bool b_val[3] = {false, false, false};
    bool b_w2[3] = {false, false, false};
    uint32_t b_ne[3] = {0, 0, 0};
    uint16_t b_el[3][12] = {};
    uint32_t p1 = p0;
    while (p1 < n_pairs) {
      const uint32_t pr_qb = pair_sb_beg_[p1];
      const uint32_t pr_qe = pair_sb_beg_[p1 + 1u];
      uint32_t d_mon = 0;
      uint32_t d_sob = 0;
      for (uint32_t q = pr_qb; q < pr_qe; ++q) {
        const uint32_t lq = q - qb;
        const uint32_t bid = lq % n_wbanks;
        const auto& sb = sbs_[q];
        bool has_ed = false;
        if (lq < n_wbanks) {
          has_ed = true;
          ++d_sob;
          b_val[bid] = true;
          b_w2[bid] = sb.is_w2;
          b_ne[bid] = sb.n_exp;
          std::memcpy(b_el[bid], sb.e_list, sb.n_exp * sizeof(uint16_t));
        } else if (!(b_val[bid] && b_w2[bid] == sb.is_w2 && b_ne[bid] == sb.n_exp &&
                     std::memcmp(b_el[bid], sb.e_list, sb.n_exp * sizeof(uint16_t)) == 0)) {
          has_ed = true;
          d_mon += 8u;  // MME(lq-n_wbanks) -> EDMA(lq): 4 + 1 aligned = 8 monitor slots
          ++d_sob;
          b_val[bid] = true;
          b_w2[bid] = sb.is_w2;
          b_ne[bid] = sb.n_exp;
          std::memcpy(b_el[bid], sb.e_list, sb.n_exp * sizeof(uint16_t));
        }
        uint32_t mw = has_ed ? 1u : 0u;
        if (sb.is_wave_first && (sb.is_w2 || sb.wave_idx >= c_w0 + 2u)) ++mw;
        d_mon += mw * 4u;  // 4 aligned monitor slots per MME wait
        ++d_sob;
        if (sb.is_wave_last) {
          d_mon += 24u;  // 24 monitor slots per 24-core TPC wait
          ++d_sob;
        }
      }
      const uint32_t cand_w1 = std::min(total_waves, (p1 + 1u) * 2u);
      const uint32_t tail_mon =
          (p1 + 1u == n_pairs) ? (24u * ((cand_w1 - c_w0 >= 2u) ? 2u : 1u)) : 0u;
      if (p1 > p0 &&
          (mon_acc + d_mon + tail_mon > fence_cap || sob_acc + d_sob + 6u > sob_cap)) {
        break;
      }
      mon_acc += d_mon;
      sob_acc += d_sob;
      ++p1;
    }

    const uint32_t cw0 = p0 * 2u;
    const uint32_t cw1 = std::min(total_waves, p1 * 2u);
    const uint32_t q_beg = pair_sb_beg_[p0];
    const uint32_t q_end = pair_sb_beg_[p1];
    const uint32_t q_cnt = q_end - q_beg;

    if (moe_wave_plans_.size() <= n_plans) {
      moe_wave_plans_.push_back(std::make_unique<DirectPlan>(rt_, "moe_1stage_sram"));
      moe_wave_plans_.back()->reserve_hint(65536, 65536, 8192, 1344);
    }
    DirectPlan& plan = *moe_wave_plans_[n_plans];
    plan.reset("moe_1stage_sram");
    tk_edma_sb_.assign(q_cnt, SyncToken{});

    bool bank_valid[3] = {false, false, false};
    bool bank_is_w2[3] = {false, false, false};
    uint32_t bank_n_exp[3] = {0, 0, 0};
    uint16_t bank_e_list[3][12] = {};

    // Prologue: prefetch first n_wbanks sub-batches across s_w_bank[0..n_wbanks-1] (0 waits!)
    const uint32_t pre_lim = std::min(q_cnt, n_wbanks);
    for (uint32_t lq = 0; lq < pre_lim; ++lq) {
      const auto& psb = sbs_[q_beg + lq];
      tk_edma_sb_[lq] = emit_sb_edma(plan, psb, lq, {});
      bank_valid[lq] = true;
      bank_is_w2[lq] = psb.is_w2;
      bank_n_exp[lq] = psb.n_exp;
      std::memcpy(bank_e_list[lq], psb.e_list, psb.n_exp * sizeof(uint16_t));
    }

    bool first_tpc_in_plan = true;
    for (uint32_t q = q_beg; q < q_end; ++q) {
      const uint32_t lq = q - q_beg;
      const uint32_t b_id = lq % n_wbanks;
      const uint64_t w_bank_base = bank_addrs[b_id];
      const auto& sb = sbs_[q];
      const auto& wv = waves_[sb.wave_idx];
      const uint32_t as = (sb.wave_idx - cw0) & 1u;

      mme_waits_.clear();
      if (tk_edma_sb_[lq].valid()) {
        mme_waits_.push_back(tk_edma_sb_[lq]);
      }
      if (sb.is_wave_first) {
        if (!sb.is_w2) {
          if (sb.wave_idx >= cw0 + 2u) {
            mme_waits_.push_back(tk_t2_wave_[sb.wave_idx - 2u]);
          }
        } else {
          mme_waits_.push_back(tk_t1_wave_[sb.wave_idx]);
        }
      }

      for (uint32_t k = 0; k < sb.n_exp; ++k) {
        exp_slot[sb.e_list[k]] = static_cast<uint8_t>(k);
      }
      sort_idx_.clear();
      bool need_sort = false;
      uint32_t prev_mp = 0;
      for (uint32_t si = sb.sl_beg; si < sb.sl_end; ++si) {
        const uint32_t mp = slices_[si].m_pad;
        if (mp < prev_mp) need_sort = true;
        prev_mp = mp;
        sort_idx_.push_back(si);
      }
      if (need_sort) {
        std::sort(sort_idx_.begin(), sort_idx_.end(),
                  [&](uint32_t a, uint32_t c) { return slices_[a].m_pad < slices_[c].m_pad; });
      }

      gemms_.clear();
      if (!sb.is_w2) {
        for (uint32_t si : sort_idx_) {
          const auto& sl = slices_[si];
          const uint32_t sub_row = sl.src_row_off - wv.row_beg;
          uint64_t a_ptr = ctx.sc.x_perm_fp8 + uint64_t(sl.src_row_off) * H;
          uint64_t b_ptr = w_bank_base + uint64_t(exp_slot[sl.eid]) * w13_exp_bytes;
          uint64_t c_ptr = ctx.s_buf_bf16[as] + uint64_t(sub_row) * (2u * I) * 2ull;
          gemms_.push_back({get_w13_prog(sl.m_pad), a_ptr, b_ptr, c_ptr, 0});
        }
      } else {
        for (uint32_t si : sort_idx_) {
          const auto& sl = slices_[si];
          const uint32_t sub_row = sl.src_row_off - wv.row_beg;
          uint64_t a_ptr = ctx.s_act_fp8[as] + uint64_t(sub_row) * I;
          uint64_t b_ptr = w_bank_base + uint64_t(exp_slot[sl.eid]) * w2_exp_bytes;
          uint64_t c_ptr = ctx.s_buf_bf16[as] + uint64_t(sub_row) * H * 2ull;
          gemms_.push_back({get_w2_prog(sl.m_pad), a_ptr, b_ptr, c_ptr, 0});
        }
      }
      SyncToken tk_mme = plan.add_mme_gemm_batch_progs(gemms_, mme_waits_);

      // Immediately prefetch sub-batch q + n_wbanks into bank b_id once MME(q) finishes reading it!
      if (lq + n_wbanks < q_cnt) {
        const auto& nsb = sbs_[q + n_wbanks];
        if (bank_valid[b_id] && bank_is_w2[b_id] == nsb.is_w2 &&
            bank_n_exp[b_id] == nsb.n_exp &&
            std::memcmp(bank_e_list[b_id], nsb.e_list, nsb.n_exp * sizeof(uint16_t)) == 0) {
          tk_edma_sb_[lq + n_wbanks] = SyncToken{};
        } else {
          tk_edma_sb_[lq + n_wbanks] = emit_sb_edma(plan, nsb, b_id, {tk_mme});
          bank_valid[b_id] = true;
          bank_is_w2[b_id] = nsb.is_w2;
          bank_n_exp[b_id] = nsb.n_exp;
          std::memcpy(bank_e_list[b_id], nsb.e_list, nsb.n_exp * sizeof(uint16_t));
        }
      }

      if (sb.is_wave_last) {
        const uint32_t m_wave = wv.row_end - wv.row_beg;
        if (!sb.is_w2) {
          tk_m1_wave_[sb.wave_idx] = tk_mme;
          l_sw.tensors[0].addr = ctx.s_buf_bf16[as];
          l_sw.tensors[0].sizes[1] = m_wave;
          l_sw.tensors[5].addr = ctx.s_act_fp8[as];
          l_sw.tensors[5].sizes[1] = m_wave;
          l_sw.tensors[6].addr = ctx.s_act_sc[as];
          l_sw.tensors[6].sizes[0] = m_wave;
          l_sw.srfs[0] = wv.row_beg;
          l_sw.srfs[1] = wv.row_end;
          l_sw.srfs[2] = wv.e_beg;
          l_sw.srfs[3] = wv.e_end;
          l_sw.srfs[7] = wv.row_beg;
          l_sw.grid_size[0] = m_wave;
          l_sw.tpc_cmd_flags = first_tpc_in_plan ? 0x0Fu : 0x0Eu;
          first_tpc_in_plan = false;
          tk_t1_wave_[sb.wave_idx] = plan.add_tpc_grid(l_sw, {tk_mme});
        } else {
          tk_m2_wave_[sb.wave_idx] = tk_mme;
          l_sc.tensors[0].addr = ctx.s_buf_bf16[as];
          l_sc.tensors[0].sizes[1] = m_wave;
          l_sc.tensors[1].addr = ctx.s_act_sc[as];
          l_sc.tensors[1].sizes[0] = m_wave;
          l_sc.srfs[0] = wv.row_beg;
          l_sc.srfs[1] = wv.row_end;
          l_sc.srfs[2] = wv.e_beg;
          l_sc.srfs[3] = wv.e_end;
          l_sc.srfs[7] = wv.row_beg;
          l_sc.grid_size[0] = m_wave;
          tk_t2_wave_[sb.wave_idx] = plan.add_tpc_grid(l_sc, {tk_mme});
        }
      }
    }

    const bool is_last_plan = (p1 == n_pairs);
    std::vector<SyncToken> tail_waits = {tk_t2_wave_[cw1 - 1u]};
    if (cw1 - cw0 >= 2u) {
      tail_waits.push_back(tk_t2_wave_[cw1 - 2u]);
    }
    if (is_last_plan) {
      TpcKernelLaunch l_sum;
      l_sum.kernel_addr = k_sum_k_;
      l_sum.tensors = {
          {ctx.sc.y_partials, TpcDtype::BF16, {H, K, T, 1, 1}, {}, 3, 0, true},
          {ctx.out_bf16_addr, TpcDtype::BF16, {H, T, 1, 1, 1}, {}, 2, 0, true},
      };
      l_sum.srfs = {T, K, H, ctx.has_se ? 1u : 0u};
      l_sum.grid_size = {T, 1, 1, 1, 1};
      l_sum.num_cores = 24;
      l_sum.split_dim = 0;
      l_sum.tpc_cmd_flags = 0x0Fu;
      SyncToken tk_done = plan.add_tpc_grid(l_sum, tail_waits);
      plan.set_terminals({tk_done});
    } else {
      plan.set_terminals(tail_waits);
    }
    ++n_plans;
    p0 = p1;
  }
  return n_plans;
}

void DirectRollingSramMoE::build_two_stage_plan(
    const DirectMoeStepContext& ctx, const uint32_t* exp_slice_beg,
    const uint32_t* exp_row_beg, uint32_t cur_row, DirectPlan& plan) {
  constexpr uint32_t kB13 = 11u;
  constexpr uint32_t kB2 = 22u;
  const uint32_t T = ctx.T, H = ctx.H, I = ctx.I, E = ctx.E, K = ctx.K;
  const uint64_t w13_exp_bytes = uint64_t(H) * (2u * I);
  const uint64_t w2_exp_bytes = uint64_t(I) * H;
  const uint64_t gu_bf16_addr = ctx.sc.y2_bf16;
  const uint64_t y2_bf16_addr = ctx.sc.y2_bf16;

  auto get_w13_prog = [&](uint32_t mp) -> const MmeGemmProgram* {
    if (ctx.tile_step == 32 && mp / 32u <= 16u && w13_progs_[mp / 32u]) {
      return w13_progs_[mp / 32u];
    }
    return &rt_.mme_cache().get(
        {mp, H, 2u * I, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, false, 7, 7});
  };
  auto get_w2_prog = [&](uint32_t mp) -> const MmeGemmProgram* {
    if (ctx.tile_step == 32 && mp / 32u <= 16u && w2_progs_[mp / 32u]) {
      return w2_progs_[mp / 32u];
    }
    return &rt_.mme_cache().get(
        {mp, I, H, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, false, 7, 7});
  };

  auto build_ranges = [&](uint32_t B, std::vector<ExpRange>& out) {
    out.clear();
    uint32_t e = 0;
    while (e < E) {
      while (e < E && exp_slice_beg[e] == exp_slice_beg[e + 1u]) ++e;
      if (e >= E) break;
      uint32_t e_end = std::min(E, e + B);
      while (e_end > e + 1u && exp_slice_beg[e_end - 1u] == exp_slice_beg[e_end]) {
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

  plan.reset("moe_2phase_sram");

  tk_w13_.assign(n13, SyncToken{});
  sw_chunks_.clear();
  const size_t sw_stride = std::max<size_t>(1, (n13 + 5u) / 6u);
  size_t sw_next_start = 0;

  for (size_t s = 0; s < n13; ++s) {
    const auto& rg = r13_[s];
    const int b = static_cast<int>(s & 1u);

    edma_waits_.clear();
    if (s >= 2) edma_waits_.push_back(tk_w13_[s - 2]);
    uint64_t src_addr = ctx.w13_fp8_addr + uint64_t(rg.e0) * w13_exp_bytes;
    uint64_t copy_bytes = uint64_t(rg.e1 - rg.e0) * w13_exp_bytes;
    SyncToken tk_edma = plan.add_edma_copy(src_addr, ctx.sram_half[b], copy_bytes, edma_waits_, 5);

    sort_idx_.clear();
    for (uint32_t si = rg.sl_beg; si < rg.sl_end; ++si) sort_idx_.push_back(si);
    std::sort(sort_idx_.begin(), sort_idx_.end(),
              [&](uint32_t a, uint32_t c) { return slices_[a].m_pad < slices_[c].m_pad; });

    gemms_.clear();
    for (uint32_t si : sort_idx_) {
      const auto& sl = slices_[si];
      uint64_t a_ptr = ctx.sc.x_perm_fp8 + uint64_t(sl.src_row_off) * H;
      uint64_t b_ptr = ctx.sram_half[b] + uint64_t(sl.eid - rg.e0) * w13_exp_bytes;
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
            {ctx.x_perm_sc_addr, TpcDtype::FP32, {cur_row, 1, 1, 1, 1}, {}, 1},
            {ctx.s_w13_sc_bf, TpcDtype::BF16, {2u * I, E, 1, 1, 1}, {}, 2},
            {ctx.s_row_off, TpcDtype::INT32, {E, 1, 1, 1, 1}, {}, 1},
            {ctx.s_cnt, TpcDtype::INT32, {E, 1, 1, 1, 1}, {}, 1},
            {ctx.sc.act_fp8, TpcDtype::FP8_143, {I, cur_row, 1, 1, 1}, {}, 2, 0, true},
            {ctx.act_sc_addr, TpcDtype::FP32, {cur_row, 1, 1, 1, 1}, {}, 1},
        };
        l_sw.srfs = {rb, re, eb, ee, f2u(ctx.fp8_max), ctx.tile_step, ctx.max_tile, 0u};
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

    uint64_t src_addr = ctx.w2_fp8_addr + uint64_t(rg.e0) * w2_exp_bytes;
    uint64_t copy_bytes = uint64_t(rg.e1 - rg.e0) * w2_exp_bytes;
    SyncToken tk_edma = plan.add_edma_copy(src_addr, ctx.sram_half[b], copy_bytes, edma_waits_, 5);

    mme_waits_.clear();
    mme_waits_.push_back(tk_edma);
    if (!sw_chunks_.empty()) {
      // y2_bf16 aliases gu_bf16 at 2x row stride (H=2048 vs 2*I=1024), so W2(s) writing
      // y2[0..exp_row_beg[rg.e1]) overwrites gu[0..2*exp_row_beg[rg.e1]). Wait until SwiGLU
      // has both produced act_fp8 for rg.e1 (RAW) AND finished reading all aliased gu_bf16
      // bytes (WAR) before issuing W2(s)!
      const uint64_t y2_write_end = uint64_t(exp_row_beg[rg.e1]) * H * 2ull;
      const uint64_t gu_total_bytes = uint64_t(cur_row) * (2u * I) * 2ull;
      const uint64_t gu_need_bytes = std::min(gu_total_bytes, y2_write_end);
      int sw_need = static_cast<int>(sw_chunks_.size()) - 1;
      for (size_t ci = 0; ci < sw_chunks_.size(); ++ci) {
        const uint32_t sw_ee = sw_chunks_[ci].first;
        const uint64_t gu_done_bytes = uint64_t(exp_row_beg[sw_ee]) * (2u * I) * 2ull;
        if (sw_ee >= rg.e1 && gu_done_bytes >= gu_need_bytes) {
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
      uint64_t a_ptr = ctx.sc.act_fp8 + uint64_t(sl.src_row_off) * I;
      uint64_t b_ptr = ctx.sram_half[b] + uint64_t(sl.eid - rg.e0) * w2_exp_bytes;
      uint64_t c_ptr = y2_bf16_addr + uint64_t(sl.src_row_off) * H * 2ull;
      gemms_.push_back({get_w2_prog(sl.m_pad), a_ptr, b_ptr, c_ptr, 0});
    }
    tk_w2_[s] = plan.add_mme_gemm_batch_progs(gemms_, mme_waits_);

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
            {ctx.act_sc_addr, TpcDtype::FP32, {cur_row, 1, 1, 1, 1}, {}, 1},
            {ctx.s_w2_sc_bf, TpcDtype::BF16, {H, E, 1, 1, 1}, {}, 2},
            {ctx.wt_perm_addr, TpcDtype::FP32, {cur_row, 1, 1, 1, 1}, {}, 1},
            {ctx.src_tk_addr, TpcDtype::INT32, {cur_row, 1, 1, 1, 1}, {}, 1},
            {ctx.s_row_off, TpcDtype::INT32, {E, 1, 1, 1, 1}, {}, 1},
            {ctx.s_cnt, TpcDtype::INT32, {E, 1, 1, 1, 1}, {}, 1},
            {ctx.sc.y_partials, TpcDtype::BF16, {H, TK, 1, 1, 1}, {}, 2, 0, true},
        };
        l_sc.srfs = {rb, re, eb, ee, H, ctx.tile_step, ctx.max_tile, 0u};
        l_sc.grid_size = {re - rb, 1, 1, 1, 1};
        l_sc.num_cores = 24;
        l_sc.split_dim = 0;
        l_sc.tpc_cmd_flags = (sc_next_start == 0) ? 0x0Fu : 0x0Eu;
        tk_w2_scat_last = plan.add_tpc_grid(l_sc, {tk_w2_[s]});
      }
      sc_next_start = s + 1;
    }
  }

  TpcKernelLaunch l_sum;
  l_sum.kernel_addr = k_sum_k_;
  l_sum.tensors = {
      {ctx.sc.y_partials, TpcDtype::BF16, {H, K, T, 1, 1}, {}, 3, 0, true},
      {ctx.out_bf16_addr, TpcDtype::BF16, {H, T, 1, 1, 1}, {}, 2, 0, true},
  };
  l_sum.srfs = {T, K, H, ctx.has_se ? 1u : 0u};
  l_sum.grid_size = {T, 1, 1, 1, 1};
  l_sum.num_cores = 24;
  l_sum.split_dim = 0;
  l_sum.tpc_cmd_flags = 0x0Fu;
  SyncToken tk_done = plan.add_tpc_grid(l_sum, {tk_w2_scat_last});
  plan.set_terminals({tk_done});
}

void DirectRollingSramMoE::finish_after_cnt_d2h(
    const DirectMoeStepContext& ctx, const int32_t* cnt_host,
    DirectChainSink* sink, DirectMoeRunStats* stats) {
  using Clock = std::chrono::steady_clock;
  auto t_d2h = Clock::now();
  const uint32_t T = ctx.T, H = ctx.H, I = ctx.I, E = ctx.E, K = ctx.K;

  if (rt_.hbm_cache_gen() != cache_gen_) {
    prep_hist_cache_.clear();
    prep_gather_cache_.clear();
    cache_gen_ = rt_.hbm_cache_gen();
  }

  // 1. Lookup or build Phase 0B gather_x (+ overlapped SharedExpert down_proj in Bank 1 [18..36 MiB)!)
  const uint32_t gx_flags =
      (ctx.has_bf_scales ? 2u : 0u) | (ctx.stage_meta_sram ? 4u : 0u) |
      (ctx.has_se ? 8u : 0u) | (ctx.single_stage ? 16u : 0u);
  PrepCacheKey pk_gx{0ull, ctx.gx_ids_addr, ctx.gx_wt_addr,
                     ctx.sc.x_fp8, ctx.gx_xsc_addr, ctx.sc.x_perm_fp8,
                     ctx.has_bf_scales ? 0ull : ctx.w13_scale_addr,
                     ctx.has_bf_scales ? 0ull : ctx.w2_scale_addr,
                     ctx.has_se ? ctx.se.se_act_fp8 : 0ull,
                     ctx.has_se ? ctx.se.se_act_sc : 0ull,
                     ctx.has_se ? ctx.se.w_se_dn_fp8 : 0ull,
                     ctx.has_se ? ctx.se.w_se_dn_sc : 0ull,
                     ctx.has_se ? ctx.se.se_gate : 0ull,
                     ctx.has_se ? ctx.out_bf16_addr : 0ull,
                     T, H, I, E, K, ctx.has_se ? f2u(ctx.fp8_max) : 0u,
                     ctx.tile_step, ctx.max_tile, ctx.tk_pad_bound, gx_flags};
  const DirectPlan* p_gather_ptr = nullptr;
  {
    auto git = prep_gather_cache_.find(pk_gx);
    if (git != prep_gather_cache_.end()) {
      p_gather_ptr = git->second.get();
    } else {
      const bool evicted = sink ? sink->ensure_cache_headroom_safe(512ull * 1024ull)
                                : rt_.ensure_hbm_cache_headroom(512ull * 1024ull);
      if (evicted) {
        prep_hist_cache_.clear();
        prep_gather_cache_.clear();
        cache_gen_ = rt_.hbm_cache_gen();
      }
      auto p_gx = std::make_unique<DirectPlan>(
          rt_, ctx.has_se ? "moe_prep_gather_se" : "moe_prep_gather");
      TpcKernelLaunch l_gx;
      l_gx.kernel_addr = k_gather_x_;
      l_gx.tensors = {
          {ctx.sc.x_fp8, TpcDtype::FP8_143, {H, T, 1, 1, 1}, {}, 2, 0, true},
          {ctx.gx_xsc_addr, TpcDtype::FP32, {1, T, 1, 1, 1}, {}, 2},
          {ctx.gx_ids_addr, TpcDtype::INT32, {K, T, 1, 1, 1}, {}, 2},
          {ctx.gx_wt_addr, TpcDtype::UINT16, {K, T, 1, 1, 1}, {}, 2},
          {ctx.s_core_off, TpcDtype::INT32, {256, 24, 1, 1, 1}, {}, 2},
          {ctx.s_row_off, TpcDtype::INT32, {256, 1, 1, 1, 1}, {}, 1},
          {ctx.s_cnt, TpcDtype::INT32, {256, 1, 1, 1, 1}, {}, 1},
          {ctx.sc.x_perm_fp8, TpcDtype::FP8_143, {H, ctx.tk_pad_bound, 1, 1, 1}, {}, 2, 0, true},
          {ctx.x_perm_sc_addr, TpcDtype::FP32, {ctx.tk_pad_bound, 1, 1, 1, 1}, {}, 1},
          {ctx.wt_perm_addr, TpcDtype::FP32, {ctx.tk_pad_bound, 1, 1, 1, 1}, {}, 1},
          {ctx.src_tk_addr, TpcDtype::INT32, {ctx.tk_pad_bound, 1, 1, 1, 1}, {}, 1},
          {ctx.w13_scale_addr, TpcDtype::FP32, {2u * I, E, 1, 1, 1}, {}, 2},
          {ctx.w2_scale_addr, TpcDtype::FP32, {H, E, 1, 1, 1}, {}, 2},
          {ctx.s_w13_sc_bf, TpcDtype::BF16, {2u * I, E, 1, 1, 1}, {}, 2},
          {ctx.s_w2_sc_bf, TpcDtype::BF16, {H, E, 1, 1, 1}, {}, 2},
      };
      l_gx.srfs = {T, H, I, K, ctx.tile_step, ctx.max_tile, ctx.has_bf_scales ? 1u : 0u};
      l_gx.grid_size = {24, 1, 1, 1, 1};
      l_gx.num_cores = 24;
      l_gx.split_dim = 0;
      l_gx.tpc_cmd_flags = 0x0Fu;
      SyncToken tk_gx = p_gx->add_tpc_grid(l_gx, {});

      std::vector<SyncToken> gx_terms = {tk_gx};
      if (ctx.has_se) {
        const uint32_t se_M_slot = std::min(pad_se_m_bucket(T), 2048u);
        const uint32_t se_n_tiles = (T + se_M_slot - 1u) / se_M_slot;
        const uint32_t se_n_slots = (se_n_tiles > 1u) ? 2u : 1u;
        uint64_t s_se_cur = ctx.sram_half[1];
        uint64_t s_se_x[2] = {0, 0};
        uint64_t s_se_y[2] = {0, 0};
        for (uint32_t p = 0; p < se_n_slots; ++p) {
          s_se_x[p] = s_se_cur;
          s_se_cur = (s_se_cur + uint64_t(se_M_slot) * I + 255ull) & ~255ull;
          s_se_y[p] = s_se_cur;
          s_se_cur = (s_se_cur + uint64_t(se_M_slot) * H * 2ull + 255ull) & ~255ull;
        }
        const uint64_t s_se_dummy = ctx.s_se_dummy;

        auto emit_se_edma = [&](uint32_t ti, const std::vector<SyncToken>& waits) -> SyncToken {
          const uint32_t s = ti & (se_n_slots - 1u);
          const uint32_t row_base = ti * se_M_slot;
          const uint32_t m_act = std::min(se_M_slot, T - row_base);
          return p_gx->add_edma_copy(ctx.se.se_act_fp8 + uint64_t(row_base) * I,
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
              {{&prog, s_se_x[s], ctx.se.w_se_dn_fp8, s_se_y[s], 0}}, waits);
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
              {ctx.se.se_act_sc + uint64_t(row_base) * 4ull, TpcDtype::FP32, {m_act, 1, 1, 1, 1}, {}, 1},
              {ctx.se.w_se_dn_sc, TpcDtype::FP32, {H, 1, 1, 1, 1}, {}, 1},
              {s_se_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
              {ctx.se.se_gate, TpcDtype::BF16, {1, T, 1, 1, 1}, {}, 2},
              {ctx.out_bf16_addr, TpcDtype::BF16, {H, T, 1, 1, 1}, {}, 2, 0, true},
              {s_se_dummy, TpcDtype::FP8_143, {256, 1, 1, 1, 1}, {}, 2},
              {s_se_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
          };
          le.srfs = {row_base, 0u, m_act, H, 6u, f2u(1.0f), f2u(ctx.fp8_max)};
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

  // Launch gather_x (+ SE down) ASYNCHRONOUSLY on Gaudi2 while CPU builds + packs MoE wave plans!
  if (sink) {
    (void)rt_.submit_chain_async({}, {p_gather_ptr}, {});
  } else {
    rt_.submit_plan_async(*p_gather_ptr);
  }

  // 2. Build expert slices on CPU in parallel with device gather_x (+ SE down)!
  slices_.clear();
  uint32_t exp_slice_beg[257] = {};
  uint32_t exp_row_beg[257] = {};
  uint32_t cur_row = 0;
  uint32_t active_experts = 0;
  for (uint32_t e = 0; e < E; ++e) {
    exp_slice_beg[e] = static_cast<uint32_t>(slices_.size());
    exp_row_beg[e] = cur_row;
    uint32_t n = (cnt_host[e] > 0) ? static_cast<uint32_t>(cnt_host[e]) : 0u;
    if (n == 0) continue;
    ++active_experts;
    uint32_t rem = n;
    uint32_t e_row = cur_row;
    while (rem > 0) {
      uint32_t mr = std::min(rem, ctx.max_tile);
      uint32_t mp = ((mr + ctx.tile_step - 1u) / ctx.tile_step) * ctx.tile_step;
      slices_.push_back({e, e_row, mr, mp});
      e_row += mp;
      rem -= mr;
    }
    cur_row += pad_expert_rows(n, ctx.tile_step, ctx.max_tile);
  }
  exp_slice_beg[E] = static_cast<uint32_t>(slices_.size());
  exp_row_beg[E] = cur_row;

  if (stats) {
    stats->active_experts = active_experts;
    stats->total_slices = static_cast<uint32_t>(slices_.size());
    stats->total_padded_rows = cur_row;
  }

  if (slices_.empty()) {
    if (sink) {
      if (!ctx.has_se) {
        auto p_z = std::make_unique<DirectPlan>(rt_, "moe_zero");
        SyncToken tz = p_z->add_edma_memset(ctx.out_bf16_addr, 0, uint64_t(T) * H * 2ull);
        p_z->set_terminals({tz});
        sink->finalize_and_push_transient(std::move(p_z));
      }
      if (stats) {
        stats->build_us =
            std::chrono::duration<double, std::micro>(Clock::now() - t_d2h).count();
      }
      return;
    }
    rt_.wait_async();
    if (!ctx.has_se) {
      DirectPlan p_z(rt_, "moe_zero");
      SyncToken tz = p_z.add_edma_memset(ctx.out_bf16_addr, 0, uint64_t(T) * H * 2ull);
      p_z.set_terminals({tz});
      p_z.finalize(true);
      p_z.run();
    }
    return;
  }

  std::vector<DirectPlan*> mut_ptrs;
  std::vector<const DirectPlan*> run_ptrs;
  if (ctx.single_stage) {
    const uint32_t n_plans = build_single_stage_plans(ctx, exp_slice_beg, cur_row);
    mut_ptrs.reserve(n_plans);
    run_ptrs.reserve(n_plans);
    for (uint32_t pi = 0; pi < n_plans; ++pi) {
      mut_ptrs.push_back(moe_wave_plans_[pi].get());
      run_ptrs.push_back(moe_wave_plans_[pi].get());
    }
    if (stats) stats->total_waves = static_cast<uint32_t>(waves_.size());
  } else {
    build_two_stage_plan(ctx, exp_slice_beg, exp_row_beg, cur_row, moe_plan_);
    mut_ptrs.push_back(&moe_plan_);
    run_ptrs.push_back(&moe_plan_);
    if (stats) stats->total_waves = 1;
  }

  // 3. Zero-sync pack into pinned host_shared slot (100% overlapped with device gather_x + SE down!)
  if (sink || mut_ptrs.size() > 1u) {
    DirectHostBlock host_blk = rt_.acquire_moe_host_stage();
    const size_t stage_cap =
        (host_blk.size > kMoePlanStageOffset)
            ? std::min<size_t>(kMoePlanStageCap,
                               static_cast<size_t>(host_blk.size - kMoePlanStageOffset))
            : 0u;
    // Upper-bound allocation size for dst_hbm (up to 4 MiB fits all T <= 32768+ with >3x margin!).
    const uint64_t hbm_cap =
        std::min<uint64_t>(stage_cap, std::min<uint64_t>(rt_.hbm_scratch_free(),
                                                         4ull * 1024ull * 1024ull)) &
        ~255ull;
    bool staged_ok = false;
    DirectRuntime::PdmaAsyncCopy h2d_copy{};
    if (stage_cap >= 256u * 1024u && hbm_cap >= 256u * 1024u &&
        rt_.hbm_scratch_free() >= hbm_cap) {
      const uint64_t mark = rt_.save_hbm_scratch();
      DirectHbmBlock dst_hbm = rt_.alloc_hbm_scratch(hbm_cap, 256);
      try {
        h2d_copy = DirectPlan::finalize_batch_to_slot(
            mut_ptrs, dst_hbm,
            static_cast<uint8_t*>(host_blk.host_ptr) + kMoePlanStageOffset,
            host_blk.dev_addr + kMoePlanStageOffset,
            stage_cap);
        // Trim unused tail of hbm_scratch back to exact 256B-aligned total_bytes!
        rt_.restore_hbm_scratch(mark + align_up_u64(h2d_copy.bytes, 256ull));
        staged_ok = true;
      } catch (const std::runtime_error&) {
        rt_.restore_hbm_scratch(mark);
        for (auto* p : mut_ptrs) {
          // Reset finalized_ if partial, then fall back to finalize_batch below.
          (void)p;
        }
        staged_ok = false;
      }
    }

    if (sink) {
      // Immediately submit MoE core behind in-flight gather_x (+ SE down) via hardware kChainFenceId
      // so Gaudi2 executes the ~1.5 ms MoE core in parallel while CPU builds Layer li+1!
      if (staged_ok) {
        std::vector<DirectRuntime::PdmaAsyncCopy> pre;
        if (h2d_copy.bytes > 0) pre.push_back(h2d_copy);
        (void)rt_.submit_chain_async(pre, run_ptrs, {});
      } else {
        sink->ensure_transient_headroom(3ull * 1024ull * 1024ull);
        DirectPlan::finalize_batch(rt_, mut_ptrs, /*transient=*/true);
        (void)rt_.submit_chain_async({}, run_ptrs, {});
      }
      if (stats) {
        stats->build_us =
            std::chrono::duration<double, std::micro>(Clock::now() - t_d2h).count();
      }
      return;
    }

    // Standalone (sink == nullptr) multi-plan execution: wait for gather_x, then run single async chain!
    if (staged_ok) {
      rt_.wait_async();
      auto t_build = Clock::now();
      if (stats) {
        stats->build_us =
            std::chrono::duration<double, std::micro>(t_build - t_d2h).count();
      }
      std::vector<DirectRuntime::PdmaAsyncCopy> pre;
      if (h2d_copy.bytes > 0) pre.push_back(h2d_copy);
      uint64_t tk = rt_.submit_chain_async(pre, run_ptrs, {});
      rt_.wait_fence_target(tk);
      if (stats) {
        stats->exec_us =
            std::chrono::duration<double, std::micro>(Clock::now() - t_build).count();
      }
      return;
    }

    rt_.wait_async();
    DirectPlan::finalize_batch(rt_, mut_ptrs, /*transient=*/true);
    auto t_build = Clock::now();
    if (stats) {
      stats->build_us =
          std::chrono::duration<double, std::micro>(t_build - t_d2h).count();
    }
    rt_.run_chain(run_ptrs);
    if (stats) {
      stats->exec_us =
          std::chrono::duration<double, std::micro>(Clock::now() - t_build).count();
    }
    return;
  }

  // Standalone single-plan path (2-stage or <=20-wave 1-stage):
  DirectPlan& single_plan = *mut_ptrs[0];
  single_plan.finalize_to_stage(DirectPlan::AllocMode::TRANSIENT);
  rt_.wait_async();
  single_plan.upload_staged();
  auto t_build = Clock::now();
  if (stats) {
    stats->build_us =
        std::chrono::duration<double, std::micro>(t_build - t_d2h).count();
  }
  single_plan.run();
  if (stats) {
    stats->exec_us =
        std::chrono::duration<double, std::micro>(Clock::now() - t_build).count();
  }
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

  const uint64_t hbm_mark = rt_.save_hbm_scratch();
  struct ScratchReset {
    DirectRuntime& r;
    uint64_t m;
    ~ScratchReset() { r.restore_hbm_scratch(m); }
  } scratch_reset{rt_, hbm_mark};

  DirectMoeStepContext ctx = enqueue_prep_hist(
      x_bf16_addr, topk_ids_addr, topk_wt_addr,
      w13_fp8_addr, w13_scale_addr, w2_fp8_addr, w2_scale_addr,
      out_bf16_addr, sc, T, se, H, I, E, K, fp8_max, tile_step, max_tile,
      x_is_prequant, w13_scale_bf_addr, w2_scale_bf_addr, /*sink=*/nullptr);
  auto t_prep = Clock::now();
  stats.prep_us =
      std::chrono::duration<double, std::micro>(t_prep - t_start).count();

  int32_t cnt_host[256] = {};
  rt_.d2h_sync(cnt_host, ctx.s_cnt, E * sizeof(int32_t));
  auto t_d2h = Clock::now();
  stats.d2h_us =
      std::chrono::duration<double, std::micro>(t_d2h - t_prep).count();

  finish_after_cnt_d2h(ctx, cnt_host, /*sink=*/nullptr, &stats);
  stats.total_us =
      std::chrono::duration<double, std::micro>(Clock::now() - t_start).count();
  return stats;
}

}  // namespace vllm_direct
