// SPDX-License-Identifier: Apache-2.0
// Direct 3-Engine (2xMME FP8 || 24xTPC) 48 MiB SRAM Dense Linear, SharedExpert, and HyperConnection!

#include "direct_fp8_dense.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

namespace vllm_direct {

namespace {
inline uint32_t f2u(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  return u;
}

inline uint32_t pad_m_bucket(uint32_t m) {
  // Pad small M to a compact set of MME-friendly multiples so zero cold compile!
  if (m <= 32u) return 32u;
  if (m <= 64u) return 64u;
  if (m <= 128u) return 128u;
  if (m <= 256u) return 256u;
  if (m <= 512u) return 512u;
  if (m <= 1024u) return 1024u;
  return 2048u;
}

inline uint32_t pad_hc_bucket(uint32_t m) {
  if (m <= 32u) return 32u;
  if (m <= 64u) return 64u;
  if (m <= 128u) return 128u;
  if (m <= 256u) return 256u;
  if (m <= 288u) return 288u;
  if (m <= 384u) return 384u;
  if (m <= 512u) return 512u;
  if (m <= 576u) return 576u;
  if (m <= 640u) return 640u;
  if (m <= 704u) return 704u;
  return 720u;
}
}  // namespace

DirectFp8Dense::DirectFp8Dense(DirectRuntime& rt, const std::string& kernel_dir)
    : rt_(rt) {
  std::filesystem::path kd(kernel_dir);
  auto load = [&](const char* fname) -> uint64_t {
    auto p = kd / "direct_kernels" / fname;
    if (!std::filesystem::exists(p)) p = kd / fname;
    return rt_.load_tpc_elf(p.string(), "main");
  };
  k_quant_weight_ = load("direct_fp8_quant_weight.o");
  k_quant_rows_   = load("direct_fp8_quant_rows.o");
  k_epilogue_     = load("direct_fp8_epilogue.o");
  k_hc_comb_norm_ = load("direct_hc_combine_norm_quant.o");
  k_hc_down_act_  = load("direct_hc_down_act.o");
  k_hc_gate_mix_  = load("direct_hc_gate_mix.o");
  k_hc_gate_mix_q_ = load("direct_hc_gate_mix_quant.o");
  cache_gen_ = rt_.hbm_cache_gen();
}

void DirectFp8Dense::sync_cache_gen() {
  uint64_t g = rt_.hbm_cache_gen();
  if (g != cache_gen_) {
    plan_cache_.clear();
    cache_gen_ = g;
  }
}

void DirectFp8Dense::prewarm_qwen4_prefill_shapes() {
  auto warm = [&](uint32_t M, uint32_t K, uint32_t N) {
    (void)rt_.mme_cache().get({M, K, N, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
  };
  // HC tiles (M <= 720 48-aligned dual-slot aliased, plus tail buckets & 1024)
  for (uint32_t m : {32u, 64u, 128u, 256u, 288u, 384u, 512u, 576u, 640u, 704u, 720u, 1024u}) {
    warm(m, 8192u, 320u);   // HC down + inject
    warm(m, 256u, 8192u);   // HC up
  }
  // Attention, SharedExpert, PLE & LM Head tiles (M <= 2048)
  for (uint32_t m : {32u, 64u, 128u, 256u, 512u, 1024u, 2048u}) {
    warm(m, 2048u, 4096u);  // PLE kv (2x4096), lm_head
    warm(m, 2048u, 4992u);  // P2.2 GDN qkvz_ba (2x4992 + 2432: 3 tiles vs 4!) & QSA qkv_idx (4992 + 4864: 2 tiles vs 3!)
    warm(m, 2048u, 2432u);  // P2.2 GDN qkvz_ba tail (12416 - 2*4992 = 2432, kills N=128 micro-tile!)
    warm(m, 2048u, 4864u);  // P2.2 QSA qkv_idx tail (9856 - 4992 = 4864)
    warm(m, 2048u, 2048u);  // Layer 1 PLE kv_proj tail tile (ngram_heads=16 -> K=2048, 10240%4096=2048)
    warm(m, 2048u, 128u);   // GDN ba legacy tail
    warm(m, 2048u, 1664u);  // QSA idx legacy tail
    warm(m, 2048u, 1408u);  // MoE fused router + se_gate_up + se_gate
    warm(m, 4096u, 2048u);  // GDN out_proj & QSA o_proj
    warm(m, 512u, 2048u);   // SharedExpert down_proj
    warm(m, 1280u, 4096u);  // PLE kv_proj alt (ngram_heads=10)
    warm(m, 1280u, 2048u);  // PLE kv_proj alt tail
    warm(m, 2048u, 2560u);  // lm_head tail
  }
}

DirectDenseRunStats DirectFp8Dense::quantize_weight_fp8(
    uint64_t w_bf16_addr, uint64_t w_fp8_addr, uint64_t w_scale_addr,
    uint32_t N, uint32_t K, float fp8_max, bool native_f8) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectDenseRunStats stats{};
  if ((K & 255u) != 0u) {
    throw std::runtime_error("DirectFp8Dense::quantize_weight_fp8 expects K % 256 == 0");
  }
  rt_.reset_hbm_scratch();
  DirectPlan plan(rt_, "fp8_quant_weight");
  TpcKernelLaunch l;
  l.kernel_addr = k_quant_weight_;
  l.tensors = {
      {w_bf16_addr, TpcDtype::BF16, {K, N, 1, 1, 1}, {}, 2, 0, true},
      {w_fp8_addr, TpcDtype::FP8_143, {K, N, 1, 1, 1}, {}, 2, 0, true},
      {w_scale_addr, TpcDtype::FP32, {N, 1, 1, 1, 1}, {}, 1, 0, true},
  };
  l.srfs = {N, K, f2u(fp8_max), native_f8 ? 1u : 0u};
  l.grid_size = {N, 1, 1, 1, 1};
  l.num_cores = 24;
  l.split_dim = 0;
  l.tpc_cmd_flags = 0x0Fu;
  SyncToken tk = plan.add_tpc_grid(l, {});
  plan.set_terminals({tk});
  plan.finalize(/*transient=*/true);
  auto t1 = Clock::now();
  plan.run();
  auto t2 = Clock::now();
  stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  stats.num_waves = 1;
  return stats;
}

DirectDenseRunStats DirectFp8Dense::run_linear_fp8_chained(
    uint64_t x_bf16_addr, uint64_t w_fp8_addr, uint64_t w_scale_addr,
    uint64_t out_bf16_addr, uint32_t M, uint32_t K, uint32_t N,
    float extra_scale, float fp8_max, bool linear_f8,
    DirectChainSink* sink) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectDenseRunStats stats{};
  if ((K & 255u) != 0u || (N & 127u) != 0u) {
    throw std::runtime_error("DirectFp8Dense::run_linear_fp8 expects K % 256 == 0 and N % 128 == 0");
  }

  constexpr uint32_t kNTileMax = 4096u;
  const uint32_t N_slot = std::min(N, kNTileMax);
  // Pick largest M_slot <= min(pad_m_bucket(M), 2048u) so 2*s_x + 2*s_y <= 44 MiB SRAM!
  uint32_t M_slot = std::min(pad_m_bucket(M), 2048u);
  while (M_slot > 512u &&
         (2ull * M_slot * K + 2ull * M_slot * N_slot * 2ull) > 44ull * 1024ull * 1024ull) {
    M_slot >>= 1;
  }
  const uint32_t n_m_tiles = (M + M_slot - 1u) / M_slot;
  const uint32_t n_n_tiles = (N + kNTileMax - 1u) / kNTileMax;

  // Fast Path: Cached Multi-Wave Dual-Slot (s_x[2] + s_y[2]) Ping-Pong!
  // Covers 100% of Transformer/GDN/QSA/MoE/PLE dense projections (n_n_tiles <= 32) across
  // arbitrary M (8K, 16K, 32K+), slicing M into balanced sub-waves only when a single DirectPlan
  // would exceed total_tiles <= 40 or SM2 fence monitor pool headroom (<= 1280 < 1376)!
  if (n_n_tiles <= 32u) {
    sync_cache_gen();
    DensePlanKey key{x_bf16_addr, w_fp8_addr, w_scale_addr, out_bf16_addr,
                     0, 0, 0, 0, M, K, N, f2u(extra_scale), f2u(fp8_max),
                     static_cast<uint8_t>(linear_f8 ? 11u : 1u)};
    auto dispatch_cached = [&](const CachedDensePlan& cp) -> uint32_t {
      const uint32_t nw = static_cast<uint32_t>(cp.run_ptrs.size());
      if (nw == 1u) {
        if (sink) sink->push_cached(cp.run_ptrs[0]);
        else cp.run_ptrs[0]->run();
      } else {
        if (sink) sink->push_cached_chain(cp.run_ptrs);
        else rt_.run_chain(cp.run_ptrs);
      }
      return nw;
    };
    auto it = plan_cache_.find(key);
    if (it != plan_cache_.end()) {
      auto t1 = Clock::now();
      const uint32_t nw = dispatch_cached(it->second);
      auto t2 = Clock::now();
      stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
      stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
      stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
      stats.num_waves = nw;
      return stats;
    }

    const uint32_t max_m_per_wave =
        std::max(1u, std::min(40u / n_n_tiles, 1280u / (28u * n_n_tiles + 24u)));
    const uint32_t n_waves = (n_m_tiles + max_m_per_wave - 1u) / max_m_per_wave;
    const uint32_t wave_m_tiles = (n_m_tiles + n_waves - 1u) / n_waves;
    const uint32_t M_wave_cap = wave_m_tiles * M_slot;

    const uint64_t need_cache = uint64_t(n_waves) * 2ull * 1024ull * 1024ull;
    const bool evicted = sink ? sink->ensure_cache_headroom_safe(need_cache)
                              : rt_.ensure_hbm_cache_headroom(need_cache);
    if (evicted) {
      sync_cache_gen();
    }

    SramArena& sram = rt_.sram();
    sram.reset_scratch();
    const uint32_t nx_slots = (wave_m_tiles > 1u) ? 2u : 1u;
    const uint32_t ny_slots = (wave_m_tiles * n_n_tiles > 1u) ? 2u : 1u;
    uint64_t s_x_fp8[2] = {0, 0};
    uint64_t s_x_sc[2]  = {0, 0};
    uint64_t s_y[2]     = {0, 0};
    for (uint32_t p = 0; p < nx_slots; ++p) {
      s_x_fp8[p] = sram.alloc(uint64_t(M_slot) * K, 256);
      s_x_sc[p]  = sram.alloc(uint64_t(M_slot) * 4ull, 256);
    }
    const uint64_t y_bytes = uint64_t(M_slot) * N_slot * 2ull;
    for (uint32_t p = 0; p < ny_slots; ++p) {
      s_y[p] = sram.alloc(y_bytes, 256);
    }
    const uint64_t dummy_addr = sram.alloc(256, 256);

    CachedDensePlan cp;
    std::vector<DirectPlan*> mut_ptrs;
    cp.waves.reserve(n_waves);
    cp.run_ptrs.reserve(n_waves);
    mut_ptrs.reserve(n_waves);

    for (uint32_t wi = 0; wi < n_waves; ++wi) {
      const uint32_t row_off = wi * M_wave_cap;
      if (row_off >= M) break;
      const uint32_t M_w = std::min(M_wave_cap, M - row_off);
      const uint32_t w_m_tiles = (M_w + M_slot - 1u) / M_slot;
      const uint32_t w_total_tiles = w_m_tiles * n_n_tiles;
      const uint32_t w_nx_slots = (w_m_tiles > 1u) ? 2u : 1u;
      const uint32_t w_ny_slots = (w_total_tiles > 1u) ? 2u : 1u;
      const uint64_t x_w_addr = x_bf16_addr + uint64_t(row_off) * K * 2ull;
      const uint64_t out_w_addr = out_bf16_addr + uint64_t(row_off) * N * 2ull;

      auto wp = std::make_unique<DirectPlan>(rt_, "fp8_dense_1w_pp");
      DirectPlan& plan = *wp;

      auto emit_q = [&](uint32_t mi, uint32_t flags,
                        const std::vector<SyncToken>& waits = {}) -> SyncToken {
        const uint32_t xs = mi & (w_nx_slots - 1u);
        const uint32_t row_base = mi * M_slot;
        const uint32_t m_act = std::min(M_slot, M_w - row_base);
        const uint32_t m_mme = pad_m_bucket(m_act);
        TpcKernelLaunch lq;
        lq.kernel_addr = k_quant_rows_;
        lq.tensors = {
            {x_w_addr, TpcDtype::BF16, {K, M_w, 1, 1, 1}, {}, 2, 0, true},
            {s_x_fp8[xs], TpcDtype::FP8_143, {K, m_mme, 1, 1, 1}, {}, 2},
            {s_x_sc[xs], TpcDtype::FP32, {m_mme, 1, 1, 1, 1}, {}, 1},
        };
        lq.srfs = {row_base, m_act, K, f2u(fp8_max), linear_f8 ? 1u : 0u};
        lq.grid_size = {std::max(24u, m_act), 1, 1, 1, 1};
        lq.num_cores = 24;
        lq.split_dim = 0;
        lq.tpc_cmd_flags = flags;
        return plan.add_tpc_grid(lq, waits);
      };

      auto emit_mme = [&](uint32_t mi, uint32_t ni, uint32_t ys,
                          const std::vector<SyncToken>& waits) -> SyncToken {
        const uint32_t xs = mi & (w_nx_slots - 1u);
        const uint32_t row_base = mi * M_slot;
        const uint32_t m_act = std::min(M_slot, M_w - row_base);
        const uint32_t m_mme = pad_m_bucket(m_act);
        const uint32_t col_base = ni * kNTileMax;
        const uint32_t n_act = std::min(kNTileMax, N - col_base);
        const MmeGemmProgram& prog = rt_.mme_cache().get(
            {m_mme, K, n_act, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
        const uint64_t w_sub_addr = w_fp8_addr + uint64_t(col_base) * K;
        return plan.add_mme_gemm_batch_progs(
            {{&prog, s_x_fp8[xs], w_sub_addr, s_y[ys], 0}}, waits);
      };

      auto emit_epi = [&](uint32_t mi, uint32_t ni, uint32_t ys,
                          SyncToken tk_mme) -> SyncToken {
        const uint32_t xs = mi & (w_nx_slots - 1u);
        const uint32_t row_base = mi * M_slot;
        const uint32_t m_act = std::min(M_slot, M_w - row_base);
        const uint32_t m_mme = pad_m_bucket(m_act);
        const uint32_t col_base = ni * kNTileMax;
        const uint32_t n_act = std::min(kNTileMax, N - col_base);
        TpcKernelLaunch le;
        le.kernel_addr = k_epilogue_;
        le.tensors = {
            {s_y[ys], TpcDtype::BF16, {n_act, m_mme, 1, 1, 1}, {}, 2},
            {s_x_sc[xs], TpcDtype::FP32, {m_mme, 1, 1, 1, 1}, {}, 1},
            {w_scale_addr, TpcDtype::FP32, {N, 1, 1, 1, 1}, {}, 1},
            {dummy_addr, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {dummy_addr, TpcDtype::BF16, {1, 1, 1, 1, 1}, {}, 2},
            {out_w_addr, TpcDtype::BF16, {N, M_w, 1, 1, 1}, {}, 2, 0, true},
            {dummy_addr, TpcDtype::FP8_143, {256, 1, 1, 1, 1}, {}, 2},
            {dummy_addr, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
        };
        le.srfs = {row_base, col_base, m_act, n_act, 0u, f2u(extra_scale), f2u(fp8_max)};
        le.grid_size = {std::max(24u, m_act), 1, 1, 1, 1};
        le.num_cores = 24;
        le.split_dim = 0;
        le.tpc_cmd_flags = 0x0Eu;
        return plan.add_tpc_grid(le, {tk_mme});
      };

      // Monotonic 1-Wave Ping-Pong: quant(mi+1) || MME(k) || epi(k-1)!
      SyncToken tk_q = emit_q(0, 0x0Fu);
      SyncToken tk_mme = emit_mme(0, 0, 0, {tk_q});
      SyncToken tk_prev_epi[2] = {{}, {}};
      SyncToken tk_x_last_epi[2] = {{}, {}};
      SyncToken tk_tail{};
      for (uint32_t k = 0; k < w_total_tiles; ++k) {
        const uint32_t mi = k / n_n_tiles;
        const uint32_t ni = k % n_n_tiles;
        const uint32_t xs = mi & (w_nx_slots - 1u);
        const uint32_t ys = k & (w_ny_slots - 1u);
        if (k + 1u < w_total_tiles) {
          const uint32_t nmi = (k + 1u) / n_n_tiles;
          const uint32_t nni = (k + 1u) % n_n_tiles;
          const uint32_t nxs = nmi & (w_nx_slots - 1u);
          const uint32_t nys = (k + 1u) & (w_ny_slots - 1u);
          const bool new_m = (nni == 0u);
          if (new_m) {
            std::vector<SyncToken> qw;
            if (tk_x_last_epi[nxs].valid()) qw.push_back(tk_x_last_epi[nxs]);
            tk_q = emit_q(nmi, 0x0Eu, qw);
          }
          tk_tail = emit_epi(mi, ni, ys, tk_mme);
          tk_prev_epi[ys] = tk_tail;
          tk_x_last_epi[xs] = tk_tail;
          std::vector<SyncToken> mw;
          if (new_m) {
            mw.push_back(tk_q);
          } else if (tk_prev_epi[nys].valid()) {
            mw.push_back(tk_prev_epi[nys]);
          }
          tk_mme = emit_mme(nmi, nni, nys, mw);
        } else {
          tk_tail = emit_epi(mi, ni, ys, tk_mme);
        }
      }

      plan.set_terminals({tk_tail});
      mut_ptrs.push_back(wp.get());
      cp.run_ptrs.push_back(wp.get());
      cp.waves.push_back(std::move(wp));
    }

    if (mut_ptrs.size() == 1u) {
      mut_ptrs[0]->finalize_mode(DirectPlan::AllocMode::CACHE);
    } else {
      DirectPlan::finalize_batch_mode(rt_, mut_ptrs, DirectPlan::AllocMode::CACHE);
    }
    auto t1 = Clock::now();
    auto [ins_it, _] = plan_cache_.emplace(key, std::move(cp));
    const uint32_t nw = dispatch_cached(ins_it->second);
    auto t2 = Clock::now();
    stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
    stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
    stats.num_waves = nw;
    return stats;
  }

  // Fallback multi-wave transient path for very large N (e.g. full-seq lm_head N=248320).
  const uint32_t M_tile_max = (K <= 4096u) ? 2048u : 1024u;
  const uint32_t M_slot_fb = std::min(pad_m_bucket(M), M_tile_max);
  SramArena& sram = rt_.sram();
  sram.reset_scratch();
  if (sink) {
    sink->ensure_transient_headroom(2ull * 1024ull * 1024ull);
  } else {
    rt_.reset_hbm_scratch();
  }

  const uint64_t s_x_fp8 = sram.alloc(uint64_t(M_slot_fb) * K, 256);
  const uint64_t s_x_sc  = sram.alloc(uint64_t(M_slot_fb) * 4ull, 256);
  const uint64_t y_bytes = uint64_t(M_slot_fb) * N_slot * 2ull;
  const uint64_t s_y[2]  = {sram.alloc(y_bytes, 256), sram.alloc(y_bytes, 256)};
  const uint64_t dummy_addr = sram.alloc(256, 256);

  const uint32_t n_m_fb = (M + M_slot_fb - 1u) / M_slot_fb;
  const uint32_t n_per_wave = 44u;
  std::vector<std::unique_ptr<DirectPlan>> waves;
  std::vector<DirectPlan*> mut_ptrs;
  std::vector<const DirectPlan*> run_ptrs;

  for (uint32_t mi = 0; mi < n_m_fb; ++mi) {
    const uint32_t row_base = mi * M_slot_fb;
    const uint32_t m_act = std::min(M_slot_fb, M - row_base);
    const uint32_t m_mme = pad_m_bucket(m_act);

    for (uint32_t ni0 = 0; ni0 < n_n_tiles; ni0 += n_per_wave) {
      const uint32_t ni1 = std::min(n_n_tiles, ni0 + n_per_wave);
      auto wp = std::make_unique<DirectPlan>(rt_, "fp8_dense_wave");
      DirectPlan& plan = *wp;

      SyncToken tk_qx{};
      if (ni0 == 0u) {
        TpcKernelLaunch lq;
        lq.kernel_addr = k_quant_rows_;
        lq.tensors = {
            {x_bf16_addr, TpcDtype::BF16, {K, M, 1, 1, 1}, {}, 2, 0, true},
            {s_x_fp8, TpcDtype::FP8_143, {K, m_mme, 1, 1, 1}, {}, 2},
            {s_x_sc, TpcDtype::FP32, {m_mme, 1, 1, 1, 1}, {}, 1},
        };
        lq.srfs = {row_base, m_act, K, f2u(fp8_max), linear_f8 ? 1u : 0u};
        lq.grid_size = {std::max(24u, m_act), 1, 1, 1, 1};
        lq.num_cores = 24;
        lq.split_dim = 0;
        lq.tpc_cmd_flags = 0x0Fu;
        tk_qx = plan.add_tpc_grid(lq, {});
      }

      SyncToken tk_prev_epi[2] = {{}, {}};
      SyncToken tk_last_epi{};
      for (uint32_t ni = ni0; ni < ni1; ++ni) {
        const uint32_t slot = ni & 1u;
        const uint32_t col_base = ni * kNTileMax;
        const uint32_t n_act = std::min(kNTileMax, N - col_base);
        const MmeGemmProgram& prog = rt_.mme_cache().get(
            {m_mme, K, n_act, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});

        std::vector<SyncToken> mme_w;
        if (ni == ni0 && tk_qx.valid()) {
          mme_w.push_back(tk_qx);
        } else if (tk_prev_epi[slot].valid()) {
          mme_w.push_back(tk_prev_epi[slot]);
        }
        const uint64_t w_sub_addr = w_fp8_addr + uint64_t(col_base) * K;
        SyncToken tk_mme = plan.add_mme_gemm_batch_progs(
            {{&prog, s_x_fp8, w_sub_addr, s_y[slot], 0}}, mme_w);

        TpcKernelLaunch le;
        le.kernel_addr = k_epilogue_;
        le.tensors = {
            {s_y[slot], TpcDtype::BF16, {n_act, m_mme, 1, 1, 1}, {}, 2},
            {s_x_sc, TpcDtype::FP32, {m_mme, 1, 1, 1, 1}, {}, 1},
            {w_scale_addr, TpcDtype::FP32, {N, 1, 1, 1, 1}, {}, 1},
            {dummy_addr, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {dummy_addr, TpcDtype::BF16, {1, 1, 1, 1, 1}, {}, 2},
            {out_bf16_addr, TpcDtype::BF16, {N, M, 1, 1, 1}, {}, 2, 0, true},
            {dummy_addr, TpcDtype::FP8_143, {256, 1, 1, 1, 1}, {}, 2},
            {dummy_addr, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
        };
        le.srfs = {row_base, col_base, m_act, n_act, 0u, f2u(extra_scale), f2u(fp8_max)};
        le.grid_size = {std::max(24u, m_act), 1, 1, 1, 1};
        le.num_cores = 24;
        le.split_dim = 0;
        le.tpc_cmd_flags = 0x0Eu;
        tk_last_epi = plan.add_tpc_grid(le, {tk_mme});
        tk_prev_epi[slot] = tk_last_epi;
      }

      plan.set_terminals({tk_last_epi});
      mut_ptrs.push_back(wp.get());
      run_ptrs.push_back(wp.get());
      waves.push_back(std::move(wp));
    }
  }

  DirectPlan::finalize_batch(rt_, mut_ptrs, /*transient=*/true);
  auto t1 = Clock::now();
  const uint32_t n_waves = static_cast<uint32_t>(waves.size());
  if (sink) {
    for (auto& w : waves) sink->push_transient(std::move(w));
  } else {
    rt_.run_chain(run_ptrs);
  }
  auto t2 = Clock::now();
  stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  stats.num_waves = n_waves;
  return stats;
}

DirectDenseRunStats DirectFp8Dense::run_linear_fp8_prequant_chained(
    uint64_t x_fp8_addr, uint64_t x_sc_addr,
    uint64_t w_fp8_addr, uint64_t w_scale_addr,
    uint64_t out_bf16_addr, uint32_t M, uint32_t K, uint32_t N,
    float extra_scale, float fp8_max, DirectChainSink* sink) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectDenseRunStats stats{};
  if ((K & 255u) != 0u || (N & 127u) != 0u) {
    throw std::runtime_error("DirectFp8Dense::run_linear_fp8_prequant expects K % 256 == 0 and N % 128 == 0");
  }

  // P2.2: kNTileMax = 4992 (39 x 128, 47.00 MiB SRAM @ M_slot=2048, K=2048) collapses
  // GDN W_qkvz_ba (N=12416) from 4 -> 3 N-tiles (killing all 120 tiny N=128 scattered-write
  // micro-tiles!) and QSA W_qkv_idx (N=9856) from 3 -> 2 N-tiles (-160 MME & -160 TPC launches/step!).
  constexpr uint32_t kNTileMax = 4992u;
  const uint32_t N_slot = std::min(N, kNTileMax);
  uint32_t M_slot = std::min(pad_m_bucket(M), 2048u);
  while (M_slot > 512u &&
         (2ull * M_slot * K + 2ull * M_slot * N_slot * 2ull) > 47ull * 1024ull * 1024ull) {
    M_slot >>= 1;
  }
  const uint32_t n_m_tiles = (M + M_slot - 1u) / M_slot;
  const uint32_t n_n_tiles = (N + kNTileMax - 1u) / kNTileMax;

  sync_cache_gen();
  DensePlanKey key{x_fp8_addr, x_sc_addr, w_fp8_addr, w_scale_addr,
                   out_bf16_addr, 0, 0, 0, M, K, N, f2u(extra_scale), f2u(fp8_max), 4u};
  auto dispatch_pq = [&](const CachedDensePlan& cp) -> uint32_t {
    const uint32_t nw = static_cast<uint32_t>(cp.run_ptrs.size());
    if (nw == 1u) {
      if (sink) sink->push_cached(cp.run_ptrs[0]);
      else cp.run_ptrs[0]->run();
    } else {
      if (sink) sink->push_cached_chain(cp.run_ptrs);
      else rt_.run_chain(cp.run_ptrs);
    }
    return nw;
  };
  auto it = plan_cache_.find(key);
  if (it != plan_cache_.end()) {
    auto t1 = Clock::now();
    const uint32_t nw = dispatch_pq(it->second);
    auto t2 = Clock::now();
    stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
    stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
    stats.num_waves = nw;
    return stats;
  }

  // Exact SM2 monitor bound per wave of m_tiles M-tiles x n_w_tiles N-tiles:
  //   28 * (m_tiles * n_w_tiles) + 12 * m_tiles - 20 <= 1280 (< 1376 fence_cap)
  //   AND m_tiles * n_w_tiles <= 40.
  // Keeps M <= 26,624 on GDN W_qkvz_ba (n_n_tiles=3) and M <= 36,864+ on QSA/MoE/Out
  // as a single zero-overhead DirectPlan, while cleanly splitting 32K W_qkvz_ba into
  // 2 balanced 16,384-row cached sub-waves!
  const uint32_t n_per_wave = std::min(n_n_tiles, 40u);
  const uint32_t max_m_per_wave =
      (n_n_tiles > 40u)
          ? 1u
          : std::max(1u, std::min(40u / n_n_tiles, 1280u / (28u * n_n_tiles + 12u)));
  const uint32_t n_m_waves = (n_m_tiles + max_m_per_wave - 1u) / max_m_per_wave;
  const uint32_t wave_m_tiles = (n_m_tiles + n_m_waves - 1u) / n_m_waves;
  const uint32_t M_wave_cap = wave_m_tiles * M_slot;
  const uint32_t n_n_waves = (n_n_tiles + n_per_wave - 1u) / n_per_wave;
  const uint32_t est_waves = n_m_waves * n_n_waves;

  const uint64_t need_cache_pq = uint64_t(est_waves) * 2ull * 1024ull * 1024ull;
  const bool evicted_pq = sink ? sink->ensure_cache_headroom_safe(need_cache_pq)
                               : rt_.ensure_hbm_cache_headroom(need_cache_pq);
  if (evicted_pq) {
    sync_cache_gen();
  }

  SramArena& sram = rt_.sram();
  sram.reset_scratch();
  const uint32_t nx_slots = (wave_m_tiles > 1u) ? 2u : 1u;
  const uint32_t ny_slots = (wave_m_tiles * n_per_wave > 1u) ? 2u : 1u;
  uint64_t s_x_fp8[2] = {0, 0};
  uint64_t s_y[2]     = {0, 0};
  for (uint32_t p = 0; p < nx_slots; ++p) {
    s_x_fp8[p] = sram.alloc(uint64_t(M_slot) * K, 256);
  }
  const uint64_t y_bytes = uint64_t(M_slot) * N_slot * 2ull;
  for (uint32_t p = 0; p < ny_slots; ++p) {
    s_y[p] = sram.alloc(y_bytes, 256);
  }
  const uint64_t dummy_addr = sram.alloc(256, 256);

  CachedDensePlan cp;
  std::vector<DirectPlan*> mut_ptrs;
  cp.waves.reserve(est_waves);
  cp.run_ptrs.reserve(est_waves);
  mut_ptrs.reserve(est_waves);

  for (uint32_t wi = 0; wi < n_m_waves; ++wi) {
    const uint32_t row_off = wi * M_wave_cap;
    if (row_off >= M) break;
    const uint32_t M_w = std::min(M_wave_cap, M - row_off);
    const uint32_t w_m_tiles = (M_w + M_slot - 1u) / M_slot;
    const uint32_t w_nx_slots = (w_m_tiles > 1u) ? 2u : 1u;
    const uint64_t x_fp8_w = x_fp8_addr + uint64_t(row_off) * K;
    const uint64_t x_sc_w = x_sc_addr + uint64_t(row_off) * 4ull;
    const uint64_t out_w = out_bf16_addr + uint64_t(row_off) * N * 2ull;

    for (uint32_t ni0 = 0; ni0 < n_n_tiles; ni0 += n_per_wave) {
      const uint32_t w_n_tiles = std::min(n_per_wave, n_n_tiles - ni0);
      const uint32_t w_total_tiles = w_m_tiles * w_n_tiles;
      const uint32_t w_ny_slots = (w_total_tiles > 1u) ? 2u : 1u;

      auto wp = std::make_unique<DirectPlan>(rt_, "fp8_dense_preq_3eng");
      DirectPlan& plan = *wp;

      auto emit_edma_x = [&](uint32_t mi, const std::vector<SyncToken>& waits) -> SyncToken {
        const uint32_t xs = mi & (w_nx_slots - 1u);
        const uint32_t row_base = mi * M_slot;
        const uint32_t m_act = std::min(M_slot, M_w - row_base);
        return plan.add_edma_copy(
            x_fp8_w + uint64_t(row_base) * K,
            s_x_fp8[xs],
            uint64_t(m_act) * K,
            waits, 5);
      };

      auto emit_mme = [&](uint32_t mi, uint32_t lni, uint32_t ys,
                          const std::vector<SyncToken>& waits) -> SyncToken {
        const uint32_t xs = mi & (w_nx_slots - 1u);
        const uint32_t row_base = mi * M_slot;
        const uint32_t m_act = std::min(M_slot, M_w - row_base);
        const uint32_t m_mme = pad_m_bucket(m_act);
        const uint32_t col_base = (ni0 + lni) * kNTileMax;
        const uint32_t n_act = std::min(kNTileMax, N - col_base);
        const MmeGemmProgram& prog = rt_.mme_cache().get(
            {m_mme, K, n_act, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
        const uint64_t w_sub_addr = w_fp8_addr + uint64_t(col_base) * K;
        return plan.add_mme_gemm_batch_progs(
            {{&prog, s_x_fp8[xs], w_sub_addr, s_y[ys], 0}}, waits);
      };

      auto emit_epi = [&](uint32_t mi, uint32_t lni, uint32_t ys,
                          uint32_t flags, SyncToken tk_mme) -> SyncToken {
        const uint32_t row_base = mi * M_slot;
        const uint32_t m_act = std::min(M_slot, M_w - row_base);
        const uint32_t m_mme = pad_m_bucket(m_act);
        const uint32_t col_base = (ni0 + lni) * kNTileMax;
        const uint32_t n_act = std::min(kNTileMax, N - col_base);
        TpcKernelLaunch le;
        le.kernel_addr = k_epilogue_;
        le.tensors = {
            {s_y[ys], TpcDtype::BF16, {n_act, m_mme, 1, 1, 1}, {}, 2},
            {x_sc_w + uint64_t(row_base) * 4ull, TpcDtype::FP32, {m_act, 1, 1, 1, 1}, {}, 1},
            {w_scale_addr, TpcDtype::FP32, {N, 1, 1, 1, 1}, {}, 1},
            {dummy_addr, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {dummy_addr, TpcDtype::BF16, {1, 1, 1, 1, 1}, {}, 2},
            {out_w, TpcDtype::BF16, {N, M_w, 1, 1, 1}, {}, 2, 0, true},
            {dummy_addr, TpcDtype::FP8_143, {256, 1, 1, 1, 1}, {}, 2},
            {dummy_addr, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
        };
        le.srfs = {row_base, col_base, m_act, n_act, 0u, f2u(extra_scale), f2u(fp8_max)};
        le.grid_size = {std::max(24u, m_act), 1, 1, 1, 1};
        le.num_cores = 24;
        le.split_dim = 0;
        le.tpc_cmd_flags = flags;
        return plan.add_tpc_grid(le, {tk_mme});
      };

      // True 3-Engine Ping-Pong (5xEDMA x_fp8 prefetch || 2xMME || 24xTPC epilogue)!
      SyncToken tk_ed[2] = {{}, {}};
      SyncToken tk_mme_xs_last[2] = {{}, {}};
      SyncToken tk_prev_epi[2] = {{}, {}};
      tk_ed[0] = emit_edma_x(0, {});
      SyncToken tk_mme = emit_mme(0, 0, 0, {tk_ed[0]});
      if (w_n_tiles == 1u) tk_mme_xs_last[0] = tk_mme;
      SyncToken tk_tail{};

      for (uint32_t k = 0; k < w_total_tiles; ++k) {
        const uint32_t mi = k / w_n_tiles;
        const uint32_t lni = k % w_n_tiles;
        const uint32_t ys = k & (w_ny_slots - 1u);

        if (lni == 0u && mi + 1u < w_m_tiles) {
          const uint32_t nxs = (mi + 1u) & (w_nx_slots - 1u);
          std::vector<SyncToken> ew;
          if (tk_mme_xs_last[nxs].valid()) ew.push_back(tk_mme_xs_last[nxs]);
          tk_ed[nxs] = emit_edma_x(mi + 1u, ew);
        }

        tk_tail = emit_epi(mi, lni, ys, (k == 0u) ? 0x0Fu : 0x0Eu, tk_mme);
        tk_prev_epi[ys] = tk_tail;

        if (k + 1u < w_total_tiles) {
          const uint32_t nmi = (k + 1u) / w_n_tiles;
          const uint32_t nlni = (k + 1u) % w_n_tiles;
          const uint32_t nxs = nmi & (w_nx_slots - 1u);
          const uint32_t nys = (k + 1u) & (w_ny_slots - 1u);
          std::vector<SyncToken> mw;
          if (nlni == 0u) mw.push_back(tk_ed[nxs]);                     // EDMA -> MME FENCE2
          if (tk_prev_epi[nys].valid()) mw.push_back(tk_prev_epi[nys]); // TPC -> MME FENCE3
          tk_mme = emit_mme(nmi, nlni, nys, mw);
          if (nlni + 1u == w_n_tiles) tk_mme_xs_last[nxs] = tk_mme;
        }
      }

      plan.set_terminals({tk_tail});
      mut_ptrs.push_back(wp.get());
      cp.run_ptrs.push_back(wp.get());
      cp.waves.push_back(std::move(wp));
    }
  }

  if (mut_ptrs.size() == 1u) {
    mut_ptrs[0]->finalize_mode(DirectPlan::AllocMode::CACHE);
  } else {
    DirectPlan::finalize_batch_mode(rt_, mut_ptrs, DirectPlan::AllocMode::CACHE);
  }
  auto t1 = Clock::now();
  auto [ins_it, _] = plan_cache_.emplace(key, std::move(cp));
  const uint32_t nw = dispatch_pq(ins_it->second);
  auto t2 = Clock::now();
  stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  stats.num_waves = nw;
  return stats;
}

DirectDenseRunStats DirectFp8Dense::run_linear_fp8_se_add(
    uint64_t x_bf16_addr, uint64_t w_fp8_addr, uint64_t w_scale_addr,
    uint64_t se_gate_addr, uint64_t routed_out_addr, uint64_t out_bf16_addr,
    uint32_t M, uint32_t K, uint32_t N, float fp8_max) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectDenseRunStats stats{};
  if ((K & 255u) != 0u || (N & 127u) != 0u || N > 4096u) {
    throw std::runtime_error("DirectFp8Dense::run_linear_fp8_se_add expects K%256==0, N%128==0, N<=4096");
  }

  sync_cache_gen();
  DensePlanKey key{x_bf16_addr, w_fp8_addr, w_scale_addr, se_gate_addr,
                   routed_out_addr, out_bf16_addr, 0, 0, M, K, N, f2u(fp8_max), 0u, 2u};
  auto it = plan_cache_.find(key);
  if (it != plan_cache_.end()) {
    auto t1 = Clock::now();
    if (it->second.run_ptrs.size() == 1u) {
      it->second.run_ptrs[0]->run();
    } else {
      rt_.run_chain(it->second.run_ptrs);
    }
    auto t2 = Clock::now();
    stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
    stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
    stats.num_waves = static_cast<uint32_t>(it->second.run_ptrs.size());
    return stats;
  }

  if (rt_.ensure_hbm_cache_headroom(1ull * 1024ull * 1024ull)) {
    sync_cache_gen();
  }

  uint32_t M_slot = std::min(pad_m_bucket(M), 2048u);
  while (M_slot > 512u &&
         (2ull * M_slot * K + 2ull * M_slot * N * 2ull) > 44ull * 1024ull * 1024ull) {
    M_slot >>= 1;
  }
  const uint32_t n_tiles = (M + M_slot - 1u) / M_slot;
  const uint32_t n_slots = (n_tiles > 1u) ? 2u : 1u;

  SramArena& sram = rt_.sram();
  sram.reset_scratch();
  uint64_t s_x_fp8[2] = {0, 0};
  uint64_t s_x_sc[2]  = {0, 0};
  uint64_t s_y_raw[2] = {0, 0};
  for (uint32_t p = 0; p < n_slots; ++p) {
    s_x_fp8[p] = sram.alloc(uint64_t(M_slot) * K, 256);
    s_x_sc[p]  = sram.alloc(uint64_t(M_slot) * 4ull, 256);
    s_y_raw[p] = sram.alloc(uint64_t(M_slot) * N * 2ull, 256);
  }
  const uint64_t dummy = sram.alloc(256, 256);

  auto wp = std::make_unique<DirectPlan>(rt_, "fp8_se_down_add_pp");
  DirectPlan& plan = *wp;

  auto emit_q = [&](uint32_t ti, uint32_t flags) -> SyncToken {
    const uint32_t s = ti & (n_slots - 1u);
    const uint32_t row_base = ti * M_slot;
    const uint32_t m_act = std::min(M_slot, M - row_base);
    const uint32_t m_mme = pad_m_bucket(m_act);
    TpcKernelLaunch lq;
    lq.kernel_addr = k_quant_rows_;
    lq.tensors = {
        {x_bf16_addr, TpcDtype::BF16, {K, M, 1, 1, 1}, {}, 2, 0, true},
        {s_x_fp8[s], TpcDtype::FP8_143, {K, m_mme, 1, 1, 1}, {}, 2},
        {s_x_sc[s], TpcDtype::FP32, {m_mme, 1, 1, 1, 1}, {}, 1},
    };
    lq.srfs = {row_base, m_act, K, f2u(fp8_max), 0u};
    lq.grid_size = {std::max(24u, m_act), 1, 1, 1, 1};
    lq.num_cores = 24;
    lq.split_dim = 0;
    lq.tpc_cmd_flags = flags;
    return plan.add_tpc_grid(lq, {});
  };

  auto emit_mme = [&](uint32_t ti, SyncToken tk_q) -> SyncToken {
    const uint32_t s = ti & (n_slots - 1u);
    const uint32_t row_base = ti * M_slot;
    const uint32_t m_act = std::min(M_slot, M - row_base);
    const uint32_t m_mme = pad_m_bucket(m_act);
    const MmeGemmProgram& prog = rt_.mme_cache().get(
        {m_mme, K, N, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
    return plan.add_mme_gemm_batch_progs(
        {{&prog, s_x_fp8[s], w_fp8_addr, s_y_raw[s], 0}}, {tk_q});
  };

  auto emit_epi = [&](uint32_t ti, SyncToken tk_m) -> SyncToken {
    const uint32_t s = ti & (n_slots - 1u);
    const uint32_t row_base = ti * M_slot;
    const uint32_t m_act = std::min(M_slot, M - row_base);
    const uint32_t m_mme = pad_m_bucket(m_act);
    TpcKernelLaunch le;
    le.kernel_addr = k_epilogue_;
    le.tensors = {
        {s_y_raw[s], TpcDtype::BF16, {N, m_mme, 1, 1, 1}, {}, 2},
        {s_x_sc[s], TpcDtype::FP32, {m_mme, 1, 1, 1, 1}, {}, 1},
        {w_scale_addr, TpcDtype::FP32, {N, 1, 1, 1, 1}, {}, 1},
        {routed_out_addr, TpcDtype::BF16, {N, M, 1, 1, 1}, {}, 2, 0, true},
        {se_gate_addr, TpcDtype::BF16, {1, M, 1, 1, 1}, {}, 2},
        {out_bf16_addr, TpcDtype::BF16, {N, M, 1, 1, 1}, {}, 2, 0, true},
        {dummy, TpcDtype::FP8_143, {256, 1, 1, 1, 1}, {}, 2},
        {dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
    };
    le.srfs = {row_base, 0u, m_act, N, 2u, f2u(1.0f), f2u(fp8_max)};
    le.grid_size = {std::max(24u, m_act), 1, 1, 1, 1};
    le.num_cores = 24;
    le.split_dim = 0;
    le.tpc_cmd_flags = 0x0Eu;
    return plan.add_tpc_grid(le, {tk_m});
  };

  SyncToken tk_q = emit_q(0, 0x0Fu);
  SyncToken tk_m = emit_mme(0, tk_q);
  SyncToken tk_tail{};
  for (uint32_t ti = 0; ti < n_tiles; ++ti) {
    if (ti + 1u < n_tiles) {
      tk_q = emit_q(ti + 1u, 0x0Eu);  // || MME(ti)
      tk_tail = emit_epi(ti, tk_m);
      tk_m = emit_mme(ti + 1u, tk_q); // || epi(ti)
    } else {
      tk_tail = emit_epi(ti, tk_m);
    }
  }
  plan.set_terminals({tk_tail});
  plan.finalize_mode(DirectPlan::AllocMode::CACHE);
  auto t1 = Clock::now();
  CachedDensePlan cp;
  cp.run_ptrs.push_back(wp.get());
  cp.waves.push_back(std::move(wp));
  auto [ins_it, _] = plan_cache_.emplace(key, std::move(cp));
  ins_it->second.run_ptrs[0]->run();
  auto t2 = Clock::now();
  stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  stats.num_waves = 1;
  return stats;
}

DirectDenseRunStats DirectFp8Dense::run_linear_fp8_se_add_prequant(
    uint64_t x_fp8_addr, uint64_t x_sc_addr,
    uint64_t w_fp8_addr, uint64_t w_scale_addr,
    uint64_t se_gate_addr, uint64_t routed_out_addr, uint64_t out_bf16_addr,
    uint32_t M, uint32_t K, uint32_t N, float fp8_max) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectDenseRunStats stats{};
  if ((K & 255u) != 0u || (N & 127u) != 0u || N > 4096u) {
    throw std::runtime_error("DirectFp8Dense::run_linear_fp8_se_add_prequant expects K%256==0, N%128==0, N<=4096");
  }

  sync_cache_gen();
  DensePlanKey key{x_fp8_addr, x_sc_addr, w_fp8_addr, w_scale_addr,
                   se_gate_addr, routed_out_addr, out_bf16_addr, 0,
                   M, K, N, f2u(fp8_max), 0u, 5u};
  auto it = plan_cache_.find(key);
  if (it != plan_cache_.end()) {
    auto t1 = Clock::now();
    if (it->second.run_ptrs.size() == 1u) {
      it->second.run_ptrs[0]->run();
    } else {
      rt_.run_chain(it->second.run_ptrs);
    }
    auto t2 = Clock::now();
    stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
    stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
    stats.num_waves = static_cast<uint32_t>(it->second.run_ptrs.size());
    return stats;
  }

  if (rt_.ensure_hbm_cache_headroom(1ull * 1024ull * 1024ull)) {
    sync_cache_gen();
  }

  uint32_t M_slot = std::min(pad_m_bucket(M), 2048u);
  while (M_slot > 512u &&
         (2ull * M_slot * K + 2ull * M_slot * N * 2ull) > 44ull * 1024ull * 1024ull) {
    M_slot >>= 1;
  }
  const uint32_t n_tiles = (M + M_slot - 1u) / M_slot;
  const uint32_t n_slots = (n_tiles > 1u) ? 2u : 1u;

  SramArena& sram = rt_.sram();
  sram.reset_scratch();
  uint64_t s_x_fp8[2] = {0, 0};
  uint64_t s_y_raw[2] = {0, 0};
  for (uint32_t p = 0; p < n_slots; ++p) {
    s_x_fp8[p] = sram.alloc(uint64_t(M_slot) * K, 256);
    s_y_raw[p] = sram.alloc(uint64_t(M_slot) * N * 2ull, 256);
  }
  const uint64_t dummy = sram.alloc(256, 256);

  auto wp = std::make_unique<DirectPlan>(rt_, "fp8_se_add_pq");
  DirectPlan& plan = *wp;

  auto emit_edma = [&](uint32_t ti, const std::vector<SyncToken>& waits) -> SyncToken {
    const uint32_t s = ti & (n_slots - 1u);
    const uint32_t row_base = ti * M_slot;
    const uint32_t m_act = std::min(M_slot, M - row_base);
    return plan.add_edma_copy(x_fp8_addr + uint64_t(row_base) * K,
                              s_x_fp8[s], uint64_t(m_act) * K, waits, 5);
  };

  auto emit_mme = [&](uint32_t ti, const std::vector<SyncToken>& waits) -> SyncToken {
    const uint32_t s = ti & (n_slots - 1u);
    const uint32_t row_base = ti * M_slot;
    const uint32_t m_act = std::min(M_slot, M - row_base);
    const uint32_t m_mme = pad_m_bucket(m_act);
    const MmeGemmProgram& prog = rt_.mme_cache().get(
        {m_mme, K, N, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
    return plan.add_mme_gemm_batch_progs(
        {{&prog, s_x_fp8[s], w_fp8_addr, s_y_raw[s], 0}}, waits);
  };

  auto emit_epi = [&](uint32_t ti, uint32_t flags, SyncToken tk_m) -> SyncToken {
    const uint32_t s = ti & (n_slots - 1u);
    const uint32_t row_base = ti * M_slot;
    const uint32_t m_act = std::min(M_slot, M - row_base);
    const uint32_t m_mme = pad_m_bucket(m_act);
    TpcKernelLaunch le;
    le.kernel_addr = k_epilogue_;
    le.tensors = {
        {s_y_raw[s], TpcDtype::BF16, {N, m_mme, 1, 1, 1}, {}, 2},
        {x_sc_addr + uint64_t(row_base) * 4ull, TpcDtype::FP32, {m_act, 1, 1, 1, 1}, {}, 1},
        {w_scale_addr, TpcDtype::FP32, {N, 1, 1, 1, 1}, {}, 1},
        {routed_out_addr, TpcDtype::BF16, {N, M, 1, 1, 1}, {}, 2, 0, true},
        {se_gate_addr, TpcDtype::BF16, {1, M, 1, 1, 1}, {}, 2},
        {out_bf16_addr, TpcDtype::BF16, {N, M, 1, 1, 1}, {}, 2, 0, true},
        {dummy, TpcDtype::FP8_143, {256, 1, 1, 1, 1}, {}, 2},
        {dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
    };
    le.srfs = {row_base, 0u, m_act, N, 2u, f2u(1.0f), f2u(fp8_max)};
    le.grid_size = {std::max(24u, m_act), 1, 1, 1, 1};
    le.num_cores = 24;
    le.split_dim = 0;
    le.tpc_cmd_flags = flags;
    return plan.add_tpc_grid(le, {tk_m});
  };

  SyncToken tk_ed[2] = {{}, {}};
  SyncToken tk_mme_slot[2] = {{}, {}};
  SyncToken tk_prev_epi[2] = {{}, {}};
  tk_ed[0] = emit_edma(0, {});
  SyncToken tk_m = emit_mme(0, {tk_ed[0]});
  tk_mme_slot[0] = tk_m;
  SyncToken tk_tail{};

  for (uint32_t ti = 0; ti < n_tiles; ++ti) {
    const uint32_t s = ti & (n_slots - 1u);
    if (ti + 1u < n_tiles) {
      const uint32_t ns = (ti + 1u) & (n_slots - 1u);
      std::vector<SyncToken> ew;
      if (tk_mme_slot[ns].valid()) ew.push_back(tk_mme_slot[ns]);
      tk_ed[ns] = emit_edma(ti + 1u, ew);
    }
    tk_tail = emit_epi(ti, (ti == 0u) ? 0x0Fu : 0x0Eu, tk_m);
    tk_prev_epi[s] = tk_tail;
    if (ti + 1u < n_tiles) {
      const uint32_t ns = (ti + 1u) & (n_slots - 1u);
      std::vector<SyncToken> mw;
      mw.push_back(tk_ed[ns]);
      if (tk_prev_epi[ns].valid()) mw.push_back(tk_prev_epi[ns]);
      tk_m = emit_mme(ti + 1u, mw);
      tk_mme_slot[ns] = tk_m;
    }
  }

  plan.set_terminals({tk_tail});
  plan.finalize_mode(DirectPlan::AllocMode::CACHE);
  auto t1 = Clock::now();
  CachedDensePlan cp;
  cp.run_ptrs.push_back(wp.get());
  cp.waves.push_back(std::move(wp));
  auto [ins_it, _] = plan_cache_.emplace(key, std::move(cp));
  ins_it->second.run_ptrs[0]->run();
  auto t2 = Clock::now();
  stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  stats.num_waves = 1;
  return stats;
}

DirectDenseRunStats DirectFp8Dense::run_shared_expert_fp8(
    uint64_t x_bf16_addr, uint64_t w_gu_fp8_addr, uint64_t w_gu_scale_addr,
    uint64_t w_dn_fp8_addr, uint64_t w_dn_scale_addr,
    uint64_t se_gate_addr, uint64_t routed_out_addr, uint64_t out_addr,
    uint32_t M, uint32_t H, uint32_t I, float fp8_max) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectDenseRunStats stats{};

  const uint32_t M_slot = std::min(pad_m_bucket(M), 2048u);
  SramArena& sram = rt_.sram();
  sram.reset_scratch();
  rt_.reset_hbm_scratch();

  // Fits 100% inside 17 MiB SRAM for M_slot=2048!
  const uint64_t s_x_fp8   = sram.alloc(uint64_t(M_slot) * H, 256);           // 4 MiB
  const uint64_t s_x_sc    = sram.alloc(uint64_t(M_slot) * 4ull, 256);        // 8 KiB
  const uint64_t s_gu_raw  = sram.alloc(uint64_t(M_slot) * (2u * I) * 2ull, 256); // 4 MiB
  const uint64_t s_act_fp8 = sram.alloc(uint64_t(M_slot) * I, 256);           // 1 MiB
  const uint64_t s_act_sc  = sram.alloc(uint64_t(M_slot) * 4ull, 256);        // 8 KiB
  const uint64_t s_dn_raw  = sram.alloc(uint64_t(M_slot) * H * 2ull, 256);    // 8 MiB
  const uint64_t dummy     = sram.alloc(256, 256);

  DirectPlan plan(rt_, "fp8_shared_expert");
  const uint32_t n_tiles = (M + M_slot - 1u) / M_slot;
  SyncToken tk_tail{};

  for (uint32_t ti = 0; ti < n_tiles; ++ti) {
    const uint32_t row_base = ti * M_slot;
    const uint32_t m_act = std::min(M_slot, M - row_base);
    const uint32_t m_mme = pad_m_bucket(m_act);

    // 1. Quantize x -> s_x_fp8
    TpcKernelLaunch lq;
    lq.kernel_addr = k_quant_rows_;
    lq.tensors = {
        {x_bf16_addr, TpcDtype::BF16, {H, M, 1, 1, 1}, {}, 2, 0, true},
        {s_x_fp8, TpcDtype::FP8_143, {H, m_mme, 1, 1, 1}, {}, 2},
        {s_x_sc, TpcDtype::FP32, {m_mme, 1, 1, 1, 1}, {}, 1},
    };
    lq.srfs = {row_base, m_act, H, f2u(fp8_max), 0u};
    lq.grid_size = {std::max(24u, m_act), 1, 1, 1, 1};
    lq.num_cores = 24;
    lq.split_dim = 0;
    lq.tpc_cmd_flags = (ti == 0u) ? 0x0Fu : 0x0Eu;
    std::vector<SyncToken> q_waits;
    if (tk_tail.valid()) q_waits.push_back(tk_tail);
    SyncToken tk_q = plan.add_tpc_grid(lq, q_waits);

    // 2. MME FP8 gate_up_proj [m_mme, H] @ [2*I, H]^T -> s_gu_raw
    const MmeGemmProgram& p_gu = rt_.mme_cache().get(
        {m_mme, H, 2u * I, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
    SyncToken tk_gu = plan.add_mme_gemm_batch_progs(
        {{&p_gu, s_x_fp8, w_gu_fp8_addr, s_gu_raw, 0}}, {tk_q});

    // 3. TPC SwiGLU + FP8 quant -> s_act_fp8 + s_act_sc
    TpcKernelLaunch la;
    la.kernel_addr = k_epilogue_;
    la.tensors = {
        {s_gu_raw, TpcDtype::BF16, {2u * I, m_mme, 1, 1, 1}, {}, 2},
        {s_x_sc, TpcDtype::FP32, {m_mme, 1, 1, 1, 1}, {}, 1},
        {w_gu_scale_addr, TpcDtype::FP32, {2u * I, 1, 1, 1, 1}, {}, 1},
        {dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
        {dummy, TpcDtype::BF16, {1, 1, 1, 1, 1}, {}, 2},
        {dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
        {s_act_fp8, TpcDtype::FP8_143, {I, m_mme, 1, 1, 1}, {}, 2},
        {s_act_sc, TpcDtype::FP32, {m_mme, 1, 1, 1, 1}, {}, 1},
    };
    la.srfs = {row_base, 0u, m_act, 2u * I, 1u, f2u(1.0f), f2u(fp8_max)};
    la.grid_size = {std::max(24u, m_act), 1, 1, 1, 1};
    la.num_cores = 24;
    la.split_dim = 0;
    la.tpc_cmd_flags = 0x0Eu;
    SyncToken tk_a = plan.add_tpc_grid(la, {tk_gu});

    // 4. MME FP8 down_proj [m_mme, I] @ [H, I]^T -> s_dn_raw
    const MmeGemmProgram& p_dn = rt_.mme_cache().get(
        {m_mme, I, H, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
    SyncToken tk_dn = plan.add_mme_gemm_batch_progs(
        {{&p_dn, s_act_fp8, w_dn_fp8_addr, s_dn_raw, 0}}, {tk_a});

    // 5. TPC sigmoid(se_gate) * down + routed_out -> out_addr!
    TpcKernelLaunch lo;
    lo.kernel_addr = k_epilogue_;
    lo.tensors = {
        {s_dn_raw, TpcDtype::BF16, {H, m_mme, 1, 1, 1}, {}, 2},
        {s_act_sc, TpcDtype::FP32, {m_mme, 1, 1, 1, 1}, {}, 1},
        {w_dn_scale_addr, TpcDtype::FP32, {H, 1, 1, 1, 1}, {}, 1},
        {routed_out_addr, TpcDtype::BF16, {H, M, 1, 1, 1}, {}, 2, 0, true},
        {se_gate_addr, TpcDtype::BF16, {1, M, 1, 1, 1}, {}, 2},
        {out_addr, TpcDtype::BF16, {H, M, 1, 1, 1}, {}, 2, 0, true},
        {dummy, TpcDtype::FP8_143, {256, 1, 1, 1, 1}, {}, 2},
        {dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
    };
    lo.srfs = {row_base, 0u, m_act, H, 2u, f2u(1.0f), f2u(fp8_max)};
    lo.grid_size = {std::max(24u, m_act), 1, 1, 1, 1};
    lo.num_cores = 24;
    lo.split_dim = 0;
    lo.tpc_cmd_flags = 0x0Eu;
    tk_tail = plan.add_tpc_grid(lo, {tk_dn});
  }

  plan.set_terminals({tk_tail});
  plan.finalize(/*transient=*/true);
  auto t1 = Clock::now();
  plan.run();
  auto t2 = Clock::now();
  stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  stats.num_waves = 1;
  return stats;
}

DirectDenseRunStats DirectFp8Dense::run_hc_combine_and_mix_chained(
    uint64_t hyper_addr, uint64_t prev_out_addr, uint64_t prev_inj_addr,
    uint64_t hc_norm_w_p1_addr,
    uint64_t w_di_fp8_addr, uint64_t w_di_sc_addr,
    uint64_t w_up_fp8_addr, uint64_t w_up_sc_addr,
    uint64_t mixed_out_addr, uint64_t inj_out_addr,
    uint32_t T, bool has_prev, bool use_combine,
    float eps, float fp8_max,
    uint64_t out_fp8_addr, uint64_t out_sc_addr,
    bool write_bf16, bool native_f8, bool w_up_sc_is_bf16,
    DirectChainSink* sink) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectDenseRunStats stats{};
  const bool do_quant = (out_fp8_addr != 0 && out_sc_addr != 0);

  sync_cache_gen();
  const uint32_t hc_flags = (has_prev ? 1u : 0u) | (use_combine ? 2u : 0u) |
                            (do_quant ? 4u : 0u) | (write_bf16 ? 8u : 0u) |
                            (native_f8 ? 16u : 0u) | (w_up_sc_is_bf16 ? 32u : 0u);
  DensePlanKey key{hyper_addr, has_prev ? prev_out_addr : 0ull,
                   has_prev ? prev_inj_addr : 0ull, hc_norm_w_p1_addr,
                   w_di_fp8_addr, w_up_fp8_addr,
                   do_quant ? out_fp8_addr : mixed_out_addr,
                   do_quant ? out_sc_addr : (use_combine ? inj_out_addr : 0ull),
                   T, hc_flags,
                   f2u(eps), f2u(fp8_max),
                   static_cast<uint32_t>(w_di_sc_addr ^ (w_up_sc_addr >> 12) ^
                                         (mixed_out_addr >> 8) ^ (inj_out_addr >> 16)),
                   3u};
  auto dispatch_hc = [&](const CachedDensePlan& cp) -> uint32_t {
    const uint32_t nw = static_cast<uint32_t>(cp.run_ptrs.size());
    if (nw == 1u) {
      if (sink) sink->push_cached(cp.run_ptrs[0]);
      else cp.run_ptrs[0]->run();
    } else {
      if (sink) sink->push_cached_chain(cp.run_ptrs);
      else rt_.run_chain(cp.run_ptrs);
    }
    return nw;
  };
  auto it = plan_cache_.find(key);
  if (it != plan_cache_.end()) {
    auto t1 = Clock::now();
    const uint32_t nw = dispatch_hc(it->second);
    auto t2 = Clock::now();
    stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
    stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
    stats.num_waves = nw;
    return stats;
  }

  constexpr uint32_t kHyperH = 8192u;
  constexpr uint32_t kH = 2048u;
  constexpr uint32_t kDiN = 320u;     // 256 down + 4 inject + 60 pad
  constexpr uint32_t kLowRank = 256u;
  // Dual-Slot 45.36 MiB Aliased SRAM Ping-Pong:
  //   - T_slot = 720 (15 x 48: exact 30 even rows/core across all 24 TPCs -> 0 odd-row tails &
  //     342 rows/core at T=8192 = exact ceil(8192/24) lower bound!).
  //   - Each tile uses 80 SM2 monitors (80 * n_tiles - 48 <= 1376 fence_cap for n_tiles <= 17).
  //   - Cap each DirectPlan sub-wave at kMaxHcTilesPerWave = 16 tiles = 11,520 rows (= 45 x 256:
  //     1,232 SM2 monitors <= 1,376 AND 256B-aligned base offsets on ALL 1B/2B/4B/8B/4KB/16KB tensors!).
  //     T <= 11,520 (including 8,192) builds 1 DirectPlan with zero extra overhead;
  //     T = 16,384 builds 2 waves; T = 32,768 builds 3 waves!
  constexpr uint32_t kMaxHcTilesPerWave = 16u;
  constexpr uint32_t kMaxHcWaveRows = kMaxHcTilesPerWave * 720u;  // 11,520 rows
  const uint32_t n_waves = std::max(1u, (T + kMaxHcWaveRows - 1u) / kMaxHcWaveRows);

  const uint64_t need_cache_hc = uint64_t(n_waves) * 1ull * 1024ull * 1024ull;
  const bool evicted_hc = sink ? sink->ensure_cache_headroom_safe(need_cache_hc)
                               : rt_.ensure_hbm_cache_headroom(need_cache_hc);
  if (evicted_hc) {
    sync_cache_gen();
  }

  const bool use_dual = (T > 720u);
  const uint32_t T_slot = use_dual ? 720u : pad_hc_bucket(T);
  const uint32_t n_slots = use_dual ? 2u : 1u;

  SramArena& sram = rt_.sram();
  sram.reset_scratch();

  struct HcSlot {
    uint64_t s_xn_bf16 = 0;
    uint64_t s_xn_fp8 = 0;
    uint64_t s_xn_sc = 0;
    uint64_t s_di_raw = 0;
    uint64_t s_down_fp8 = 0;
    uint64_t s_down_sc = 0;
    uint64_t s_up_raw = 0;
  } slots[2];
  for (uint32_t p = 0; p < n_slots; ++p) {
    slots[p].s_xn_bf16  = sram.alloc(uint64_t(T_slot) * kHyperH * 2ull, 256);  // 11.25 MiB
    slots[p].s_up_raw   = sram.alloc(uint64_t(T_slot) * kHyperH * 2ull, 256);  // 11.25 MiB
    slots[p].s_xn_fp8   = slots[p].s_up_raw;  // Lower half [0..5.625M): read by di before up!
    slots[p].s_di_raw   = slots[p].s_up_raw + uint64_t(T_slot) * kHyperH;  // Upper half [5.625..6.065M): written by di, read by l3 before up!
    slots[p].s_xn_sc    = sram.alloc(uint64_t(T_slot) * 4ull, 256);            // 3.0 KiB
    slots[p].s_down_fp8 = sram.alloc(uint64_t(T_slot) * kLowRank, 256);        // 0.18 MiB
    slots[p].s_down_sc  = sram.alloc(uint64_t(T_slot) * 4ull, 256);            // 3.0 KiB
  }
  const uint64_t dummy = sram.alloc(256, 256);

  CachedDensePlan cp;
  std::vector<DirectPlan*> mut_ptrs;
  cp.waves.reserve(n_waves);
  cp.run_ptrs.reserve(n_waves);
  mut_ptrs.reserve(n_waves);

  for (uint32_t wi = 0; wi < n_waves; ++wi) {
    const uint32_t row_off = wi * kMaxHcWaveRows;
    if (row_off >= T) break;
    const uint32_t T_w = std::min(kMaxHcWaveRows, T - row_off);
    const bool wave_dual = (T_w > 720u);
    const uint32_t w_slot = wave_dual ? 720u : pad_hc_bucket(T_w);
    const uint32_t n_tiles = (T_w + w_slot - 1u) / w_slot;

    const uint64_t hyper_w = hyper_addr + uint64_t(row_off) * kHyperH * 2ull;
    const uint64_t prev_o  = has_prev ? (prev_out_addr + uint64_t(row_off) * kH * 2ull) : dummy;
    const uint64_t prev_i  = has_prev ? (prev_inj_addr + uint64_t(row_off) * 4ull * 2ull) : dummy;
    const uint64_t inj_o   = use_combine ? (inj_out_addr + uint64_t(row_off) * 4ull * 2ull) : dummy;
    const uint64_t mixed_w = (write_bf16 || !do_quant)
                                 ? (mixed_out_addr + uint64_t(row_off) * kH * 2ull)
                                 : dummy;
    const uint64_t fp8_w   = do_quant ? (out_fp8_addr + uint64_t(row_off) * kH) : 0ull;
    const uint64_t sc_w    = do_quant ? (out_sc_addr + uint64_t(row_off) * 4ull) : 0ull;

    auto wp = std::make_unique<DirectPlan>(rt_, "hc_sram_fp8");
    DirectPlan& plan = *wp;

    auto emit_l1 = [&](uint32_t p, uint32_t ti, uint32_t flags,
                       const std::vector<SyncToken>& waits = {}) -> SyncToken {
      const uint32_t tok_base = ti * w_slot;
      const uint32_t t_act = std::min(w_slot, T_w - tok_base);
      const uint32_t t_mme = pad_hc_bucket(t_act);
      const HcSlot& s = slots[p];
      TpcKernelLaunch l1;
      l1.kernel_addr = k_hc_comb_norm_;
      l1.tensors = {
          {hyper_w, TpcDtype::BF16, {kHyperH, T_w, 1, 1, 1}, {}, 2, 0, true},
          {prev_o, TpcDtype::BF16, {kH, has_prev ? T_w : 1u, 1, 1, 1}, {}, 2, 0, true},
          {prev_i, TpcDtype::BF16, {4u, has_prev ? T_w : 1u, 1, 1, 1}, {}, 2},
          {hc_norm_w_p1_addr, TpcDtype::BF16, {kHyperH, 1, 1, 1, 1}, {}, 1},
          {s.s_xn_bf16, TpcDtype::BF16, {kHyperH, t_mme, 1, 1, 1}, {}, 2},
          {s.s_xn_fp8, TpcDtype::FP8_143, {kHyperH, t_mme, 1, 1, 1}, {}, 2},
          {s.s_xn_sc, TpcDtype::FP32, {t_mme, 1, 1, 1, 1}, {}, 1},
      };
      l1.srfs = {tok_base, t_act, has_prev ? 1u : 0u, f2u(eps), f2u(fp8_max)};
      l1.grid_size = {std::max(24u, t_act), 1, 1, 1, 1};
      l1.num_cores = 24;
      l1.split_dim = 0;
      l1.tpc_cmd_flags = flags;
      return plan.add_tpc_grid(l1, waits);
    };

    auto emit_di = [&](uint32_t p, uint32_t ti, SyncToken tk_l1) -> SyncToken {
      const uint32_t tok_base = ti * w_slot;
      const uint32_t t_mme = pad_hc_bucket(std::min(w_slot, T_w - tok_base));
      const HcSlot& s = slots[p];
      const MmeGemmProgram& p_di = rt_.mme_cache().get(
          {t_mme, kHyperH, kDiN, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
      return plan.add_mme_gemm_batch_progs(
          {{&p_di, s.s_xn_fp8, w_di_fp8_addr, s.s_di_raw, 0}}, {tk_l1});
    };

    auto emit_l3 = [&](uint32_t p, uint32_t ti, SyncToken tk_di) -> SyncToken {
      const uint32_t tok_base = ti * w_slot;
      const uint32_t t_act = std::min(w_slot, T_w - tok_base);
      const uint32_t t_mme = pad_hc_bucket(t_act);
      const HcSlot& s = slots[p];
      TpcKernelLaunch l3;
      l3.kernel_addr = k_hc_down_act_;
      l3.tensors = {
          {s.s_di_raw, TpcDtype::BF16, {kDiN, t_mme, 1, 1, 1}, {}, 2},
          {s.s_xn_sc, TpcDtype::FP32, {t_mme, 1, 1, 1, 1}, {}, 1},
          {w_di_sc_addr, TpcDtype::FP32, {kDiN, 1, 1, 1, 1}, {}, 1},
          {s.s_down_fp8, TpcDtype::FP8_143, {kLowRank, t_mme, 1, 1, 1}, {}, 2},
          {s.s_down_sc, TpcDtype::FP32, {t_mme, 1, 1, 1, 1}, {}, 1},
          {inj_o, TpcDtype::BF16, {4u, use_combine ? T_w : 1u, 1, 1, 1}, {}, 2, 0, true},
      };
      l3.srfs = {tok_base, t_act, use_combine ? 1u : 0u, f2u(0.25f), f2u(fp8_max)};
      l3.grid_size = {std::max(24u, t_act), 1, 1, 1, 1};
      l3.num_cores = 24;
      l3.split_dim = 0;
      l3.tpc_cmd_flags = 0x0Eu;
      return plan.add_tpc_grid(l3, {tk_di});
    };

    auto emit_up = [&](uint32_t p, uint32_t ti, SyncToken tk_l3) -> SyncToken {
      const uint32_t tok_base = ti * w_slot;
      const uint32_t t_mme = pad_hc_bucket(std::min(w_slot, T_w - tok_base));
      const HcSlot& s = slots[p];
      const MmeGemmProgram& p_up = rt_.mme_cache().get(
          {t_mme, kLowRank, kHyperH, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
      return plan.add_mme_gemm_batch_progs(
          {{&p_up, s.s_down_fp8, w_up_fp8_addr, s.s_up_raw, 0}}, {tk_l3});
    };

    auto emit_l5 = [&](uint32_t p, uint32_t ti, SyncToken tk_up) -> SyncToken {
      const uint32_t tok_base = ti * w_slot;
      const uint32_t t_act = std::min(w_slot, T_w - tok_base);
      const uint32_t t_mme = pad_hc_bucket(t_act);
      const HcSlot& s = slots[p];
      TpcKernelLaunch l5;
      const TpcDtype w_up_sc_dt = w_up_sc_is_bf16 ? TpcDtype::BF16 : TpcDtype::FP32;
      if (do_quant) {
        const uint32_t q_flags = 1u | (native_f8 ? 2u : 0u) | (w_up_sc_is_bf16 ? 4u : 0u);
        l5.kernel_addr = k_hc_gate_mix_q_;
        l5.tensors = {
            {s.s_up_raw, TpcDtype::BF16, {kHyperH, t_mme, 1, 1, 1}, {}, 2},
            {s.s_down_sc, TpcDtype::FP32, {t_mme, 1, 1, 1, 1}, {}, 1},
            {w_up_sc_addr, w_up_sc_dt, {kHyperH, 1, 1, 1, 1}, {}, 1},
            {s.s_xn_bf16, TpcDtype::BF16, {kHyperH, t_mme, 1, 1, 1}, {}, 2},
            {mixed_w, TpcDtype::BF16, {kH, write_bf16 ? T_w : 1u, 1, 1, 1}, {}, 2, 0, true},
            {fp8_w, TpcDtype::FP8_143, {kH, T_w, 1, 1, 1}, {}, 2, 0, true},
            {sc_w, TpcDtype::FP32, {T_w, 1, 1, 1, 1}, {}, 1},
        };
        l5.srfs = {tok_base, t_act, q_flags, write_bf16 ? 1u : 0u, f2u(fp8_max)};
      } else {
        l5.kernel_addr = k_hc_gate_mix_;
        l5.tensors = {
            {s.s_up_raw, TpcDtype::BF16, {kHyperH, t_mme, 1, 1, 1}, {}, 2},
            {s.s_down_sc, TpcDtype::FP32, {t_mme, 1, 1, 1, 1}, {}, 1},
            {w_up_sc_addr, w_up_sc_dt, {kHyperH, 1, 1, 1, 1}, {}, 1},
            {s.s_xn_bf16, TpcDtype::BF16, {kHyperH, t_mme, 1, 1, 1}, {}, 2},
            {mixed_w, TpcDtype::BF16, {kH, T_w, 1, 1, 1}, {}, 2, 0, true},
        };
        l5.srfs = {tok_base, t_act, w_up_sc_is_bf16 ? 1u : 0u};
      }
      l5.grid_size = {std::max(24u, t_act), 1, 1, 1, 1};
      l5.num_cores = 24;
      l5.split_dim = 0;
      l5.tpc_cmd_flags = 0x0Eu;
      return plan.add_tpc_grid(l5, {tk_up});
    };

    SyncToken tk_tail{};
    if (!wave_dual) {
      SyncToken tk1 = emit_l1(0, 0, 0x0Fu);
      SyncToken tk2 = emit_di(0, 0, tk1);
      SyncToken tk3 = emit_l3(0, 0, tk2);
      SyncToken tk4 = emit_up(0, 0, tk3);
      tk_tail = emit_l5(0, 0, tk4);
    } else {
      // True-Alternating Dual-Slot Ping-Pong (strict 1-in-flight MME<->TPC credit!):
      SyncToken tk_l1 = emit_l1(0, 0, 0x0Fu);
      SyncToken tk_di = emit_di(0, 0, tk_l1);
      SyncToken tk_l5_slot[2] = {{}, {}};
      for (uint32_t ti = 0; ti < n_tiles; ++ti) {
        const uint32_t p = ti & 1u;
        const uint32_t q = p ^ 1u;
        SyncToken tk_l3 = emit_l3(p, ti, tk_di);
        SyncToken tk_up = emit_up(p, ti, tk_l3);
        if (ti + 1u < n_tiles) {
          std::vector<SyncToken> l1_w;
          if (tk_l5_slot[q].valid()) l1_w.push_back(tk_l5_slot[q]);
          tk_l1 = emit_l1(q, ti + 1u, 0x0Eu, l1_w);  // || MME up(p)!
          tk_tail = emit_l5(p, ti, tk_up);           // consumes up(p) FENCE3!
          tk_l5_slot[p] = tk_tail;
          tk_di = emit_di(q, ti + 1u, tk_l1);        // || TPC l5(p)!
        } else {
          tk_tail = emit_l5(p, ti, tk_up);
          tk_l5_slot[p] = tk_tail;
        }
      }
    }

    plan.set_terminals({tk_tail});
    mut_ptrs.push_back(wp.get());
    cp.run_ptrs.push_back(wp.get());
    cp.waves.push_back(std::move(wp));
  }

  if (mut_ptrs.size() == 1u) {
    mut_ptrs[0]->finalize_mode(DirectPlan::AllocMode::CACHE);
  } else {
    DirectPlan::finalize_batch_mode(rt_, mut_ptrs, DirectPlan::AllocMode::CACHE);
  }
  auto t1 = Clock::now();
  auto [ins_it, _] = plan_cache_.emplace(key, std::move(cp));
  const uint32_t nw = dispatch_hc(ins_it->second);
  auto t2 = Clock::now();
  stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  stats.num_waves = nw;
  return stats;
}

}  // namespace vllm_direct
