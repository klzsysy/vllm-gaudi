// SPDX-License-Identifier: Apache-2.0
// Direct 3-Engine (5xEDMA || 2xMME Hardware 3D FP8/BF16 batch_gemm || 24xTPC) 44 MiB SRAM QSA Prefill!

#include "direct_qsa_prefill.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace vllm_direct {

namespace {
inline uint32_t f2u(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  return u;
}

struct SdpaSlot {
  uint64_t s_Q_fp8;     // 1.0 MiB  [256, 1024, B_t*2] FP8
  uint64_t s_K_fp8;     // 1.0 MiB  [256, 1024, B_t*2] FP8
  uint64_t s_V_fp8;     // 1.0 MiB  [256, 1024, B_t*2] FP8
  uint64_t s_S_bf16;    // 8.0 MiB  [1024, 1024, B_t*2] BF16
  uint64_t s_P_fp8;     // 4.0 MiB  [1024, 1024, B_t*2] FP8
  uint64_t s_PV_bf16;   // 2.0 MiB  [256, 1024, B_t*2] BF16
  uint64_t s_O_bf16;    // 2.0 MiB  [256, 1024, B_t*2] BF16 (kb==0 direct PV output -> skips kb==0 acc!)
  uint64_t s_O_f32;     // 4.0 MiB  [256, 1024, B_t*2] FP32
  uint64_t s_Q_scale;   // 16 KiB   [1024, B_t*2] FP32
  uint64_t s_m_run;     // 16 KiB   [1024, B_t*2] FP32
  uint64_t s_l_run;     // 16 KiB   [1024, B_t*2] FP32
  uint64_t s_alpha;     // 16 KiB   [1024, B_t*2] FP32
  uint64_t s_tok_pos;   // 8 KiB    [1024, B_t] INT32/INT16
  uint64_t s_k_sc;      // 8 KiB    [1024, B_t*2] BF16 (per-block FP8 K scales)
  uint64_t s_v_sc;      // 8 KiB    [1024, B_t*2] BF16 (per-block FP8 V scales)
  uint64_t s_v_max;     // 1 KiB    [64, B_t*2] FP32 (256B-isolated per bh)
  uint64_t s_v_max0;    // 1 KiB    [64, B_t*2] FP32 (256B-isolated per bh)
};

SdpaSlot alloc_sdpa_slot(SramArena& sram) {
  constexpr uint64_t KiB = 1024ull;
  constexpr uint64_t MiB = 1024ull * 1024ull;
  SdpaSlot a{};
  a.s_Q_fp8   = sram.alloc(1ull * MiB, 256);
  a.s_K_fp8   = sram.alloc(1ull * MiB, 256);
  a.s_V_fp8   = sram.alloc(1ull * MiB, 256);
  a.s_S_bf16  = sram.alloc(8ull * MiB, 256);
  a.s_P_fp8   = sram.alloc(4ull * MiB, 256);
  a.s_PV_bf16 = sram.alloc(2ull * MiB, 256);
  a.s_O_bf16  = sram.alloc(2ull * MiB, 256);
  a.s_O_f32   = sram.alloc(4ull * MiB, 256);
  a.s_Q_scale = sram.alloc(16ull * KiB, 256);
  a.s_m_run   = sram.alloc(16ull * KiB, 256);
  a.s_l_run   = sram.alloc(16ull * KiB, 256);
  a.s_alpha   = sram.alloc(16ull * KiB, 256);
  a.s_tok_pos = sram.alloc(8ull * KiB, 256);
  a.s_k_sc    = sram.alloc(8ull * KiB, 256);
  a.s_v_sc    = sram.alloc(8ull * KiB, 256);
  a.s_v_max   = sram.alloc(1ull * KiB, 256);
  a.s_v_max0  = sram.alloc(1ull * KiB, 256);
  return a;  // Total = 23.09 MiB -> 2 slots = 46.18 MiB <= 47.99 MiB SRAM!
}
}  // namespace

DirectSramQsaPrefill::DirectSramQsaPrefill(DirectRuntime& rt,
                                           const std::string& kernel_dir)
    : rt_(rt) {
  std::filesystem::path kd(kernel_dir);
  auto load = [&](const char* fname) -> uint64_t {
    auto p = kd / "direct_kernels" / fname;
    if (!std::filesystem::exists(p)) p = kd / fname;
    return rt_.load_tpc_elf(p.string(), "main");
  };
  k_idx_gather_kc_    = load("direct_qsa_idx_gather_kc.o");
  k_idx_relu_tmax_    = load("direct_qsa_idx_relu_tilemax.o");
  k_idx_tile_topk_    = load("direct_qsa_idx_tile_topk.o");
  k_sdpa_quant_q_         = load("direct_qsa_quant_q.o");
  k_sdpa_gather_kv_       = load("direct_qsa_gather_kv_fp8.o");
  k_sdpa_gather_kv_blk_   = load("direct_qsa_gather_kv_fp8_blk.o");
  k_sdpa_softmax_fp8_     = load("direct_qsa_online_softmax_fp8.o");
  k_sdpa_softmax_fp8_blk_ = load("direct_qsa_online_softmax_fp8_blk.o");
  k_sdpa_online_acc_      = load("direct_qsa_online_acc.o");
  k_sdpa_online_acc_blk_  = load("direct_qsa_online_acc_blk.o");
  k_qsa_kv_fp8_blk_       = load("direct_qsa_prefill_kv_fp8_blk.o");
  k_qsa_build_summary_    = load("direct_qsa_build_summary.o");
  cache_gen_ = rt_.hbm_cache_gen();
}

void DirectSramQsaPrefill::prewarm_mme_shapes() {
  // Prewarm ALL nt = 1..16 (q_rows = 512..8192 step 512) so arbitrary unaligned tail chunks
  // (e.g. 8060 tokens -> nt=15 -> M=7680) never trigger a ~6s runtime vllm_mme_desc_gen fork!
  for (uint32_t nt = 1u; nt <= 16u; ++nt) {
    const auto* p = &rt_.mme_cache().get({nt * 512u, 128u, 2048u, MmeDtype::BF16, MmeDtype::FP8_E4M3, false, true, 7, 7, 1});
    if (nt == 16u) p_idx_16_ = p;
  }
  p_qk_b4_  = &rt_.mme_cache().get({1024, 256, 1024, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 4});
  p_pv_b4_  = &rt_.mme_cache().get({1024, 1024, 256, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, false, 7, 7, 4});
  p_qk_b2_  = &rt_.mme_cache().get({1024, 256, 1024, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 2});
  p_pv_b2_  = &rt_.mme_cache().get({1024, 1024, 256, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, false, 7, 7, 2});
}

DirectQsaRunStats DirectSramQsaPrefill::run_indexer_tilemax_chained(
    uint64_t q_idx_addr, uint64_t comp_addr, uint64_t bt_addr,
    uint64_t tile_loc0_addr, uint64_t tile_end_g_addr,
    uint64_t out_gids_addr, uint64_t out_slots_addr,
    uint32_t B, uint32_t n_tiles, uint32_t q_tile, uint32_t m_sel,
    uint32_t active_blks, uint32_t max_blocks, uint32_t num_blks_cap,
    uint32_t gpb, uint32_t total_grps_cap, bool is_packed,
    DirectChainSink* sink) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectQsaRunStats stats{};

  if (q_tile != 128u || gpb != 32u) {
    throw std::runtime_error("DirectSramQsaPrefill::run_indexer_tilemax expects q_tile=128, gpb=32");
  }
  if (!p_idx_16_) prewarm_mme_shapes();

  if (rt_.hbm_cache_gen() != cache_gen_) {
    idx_cache_.clear();
    sdpa_cache_.clear();
    cache_gen_ = rt_.hbm_cache_gen();
  }
  IdxCacheKey ik{q_idx_addr, comp_addr, bt_addr, tile_loc0_addr, tile_end_g_addr,
                 out_gids_addr, out_slots_addr, B, n_tiles, m_sel, active_blks,
                 max_blocks, num_blks_cap, total_grps_cap, is_packed ? 1u : 0u};
  auto iit = idx_cache_.find(ik);
  if (iit != idx_cache_.end()) {
    auto t1 = Clock::now();
    stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    stats.num_waves = static_cast<uint32_t>(iit->second.waves.size());
    stats.cache_hit = true;
    if (sink) {
      sink->push_cached_chain(iit->second.run_ptrs);
    } else {
      rt_.run_chain(iit->second.run_ptrs);
    }
    auto t2 = Clock::now();
    stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
    stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
    return stats;
  }

  constexpr uint64_t KiB = 1024ull;
  constexpr uint64_t MiB = 1024ull * 1024ull;
  // 64 blocks/chunk = 2048 groups/chunk (pow2!) with BF16->FP8_E4M3 MME output:
  //   - MME [8192,128,2048] cuts total 256K MME calls from 172 -> 128 (27.9ms -> 24.1ms, -3.8ms exact!)
  //   - Adaptive q_res_tiles keeps ALL 64 tiles resident for <=208K and 32 tiles for 256K..336K so
  //     tile_scores (<=10.5 MiB) stays 100% in 10 TB/s SRAM (<= 47.5 MiB <= 47.99 MiB)!
  constexpr uint32_t kBlksPerChunk = 64u;
  constexpr uint32_t kGrpsPerChunk = 2048u;
  constexpr uint32_t kMaxTilesSlice = 16u;

  const uint32_t n_kchunks = (active_blks + kBlksPerChunk - 1u) / kBlksPerChunk;
  const uint32_t n_grps_pad = n_kchunks * kGrpsPerChunk;
  const uint64_t q_tile_bytes = uint64_t(q_tile) * 4u * 128u * 2ull;  // 128 KiB per tile
  const uint64_t tscores_bytes = uint64_t(n_tiles) * n_grps_pad * 2ull;
  // Always keep up to 64 tiles resident (n_qs=4 hides gather_kc completely!). If tile_scores > 6.8 MiB
  // (e.g. 256K = 8 MiB), spill tile_scores to HBM (only 8 us/L) rather than halving n_qs to 2 (+3.5 ms!).
  constexpr uint32_t kMaxTilesResident = 64u;
  const uint32_t q_res_tiles = std::min(n_tiles, kMaxTilesResident);
  const uint32_t max_nt_s = std::min(q_res_tiles, kMaxTilesSlice);

  SramArena& sram = rt_.sram();
  sram.reset_scratch();
  const uint64_t s_Q_all   = sram.alloc(uint64_t(q_res_tiles) * q_tile_bytes, 256);         // 4.0 or 8.0 MiB
  const uint64_t s_kc[2]   = {sram.alloc(uint64_t(kGrpsPerChunk) * 128u * 2ull, 256),       // 512 KiB
                              sram.alloc(uint64_t(kGrpsPerChunk) * 128u * 2ull, 256)};      // 512 KiB
  const uint64_t s_sc_sz   = uint64_t(max_nt_s) * q_tile * 4u * kGrpsPerChunk * 1ull;       // <= 16.0 MiB FP8!
  const uint64_t s_sc[2]   = {sram.alloc(s_sc_sz, 256), sram.alloc(s_sc_sz, 256)};          // <= 32.0 MiB FP8!
  uint64_t tile_scores_addr = 0;
  if (tscores_bytes <= 12ull * MiB && sram.scratch_free() >= tscores_bytes + 512ull) {
    tile_scores_addr = sram.alloc(tscores_bytes, 256);
  } else {
    tile_scores_addr = rt_.ensure_data_scratch_hbm(std::max<uint64_t>(tscores_bytes, 112ull * MiB));
  }

  CachedSdpaPlan cp;
  std::vector<DirectPlan*> mut_ptrs;

  for (uint32_t b = 0; b < B; ++b) {
    const uint64_t q_b_addr = q_idx_addr + uint64_t(b) * n_tiles * q_tile_bytes;
    const uint64_t loc0_b   = tile_loc0_addr + uint64_t(b) * n_tiles * 4ull;
    const uint64_t endg_b   = tile_end_g_addr + uint64_t(b) * n_tiles * 4ull;
    const uint64_t gids_b   = out_gids_addr + uint64_t(b) * n_tiles * m_sel * 4ull;
    const uint64_t slots_b  = out_slots_addr + uint64_t(b) * n_tiles * m_sel * 4ull;

    for (uint32_t q_blk = 0; q_blk < n_tiles; q_blk += kMaxTilesResident) {
      const uint32_t nt_blk = std::min(kMaxTilesResident, n_tiles - q_blk);
      const uint32_t n_qs = (nt_blk + kMaxTilesSlice - 1u) / kMaxTilesSlice;
      // Reserve >=48 SM2 fence monitors for the 2-stage SOF-fenced tile_topk (mode 0 + mode 1).
      const uint32_t kChunksPerWave = std::max(1u, 1180u / std::max(26u, n_qs * 26u));

      // Pre-resolve MME programs and SRAM offsets for each Q-slice in [q_blk, q_blk + nt_blk).
      std::array<uint32_t, 4> qs_tbase{};
      std::array<uint32_t, 4> qs_nt{};
      std::array<uint64_t, 4> qs_sram_q{};
      std::array<const MmeGemmProgram*, 4> qs_prog{};
      for (uint32_t si = 0; si < n_qs; ++si) {
        const uint32_t lo = si * kMaxTilesSlice;
        const uint32_t nt_s = std::min(kMaxTilesSlice, nt_blk - lo);
        const uint32_t q_rows = nt_s * q_tile * 4u;
        qs_tbase[si] = q_blk + lo;
        qs_nt[si] = nt_s;
        qs_sram_q[si] = s_Q_all + uint64_t(lo) * q_tile_bytes;
        qs_prog[si] = (q_rows == 8192u)
            ? p_idx_16_
            : &rt_.mme_cache().get({q_rows, 128u, kGrpsPerChunk, MmeDtype::BF16, MmeDtype::FP8_E4M3, false, true, 7, 7, 1});
      }

      for (uint32_t c_start = 0; c_start < n_kchunks; c_start += kChunksPerWave) {
        const uint32_t c_end = std::min(n_kchunks, c_start + kChunksPerWave);
        const bool need_q_load = (c_start == 0);
        const bool do_topk_here = (q_blk + nt_blk == n_tiles && c_end == n_kchunks);

        auto wp = std::make_unique<DirectPlan>(rt_, "qsa_idx_tm_wave");
        DirectPlan& plan = *wp;
        plan.reserve_hint(32768, 131072, 2048, 1300);

        SyncToken tk_q{};
        if (need_q_load) {
          tk_q = plan.add_edma_copy(
              q_b_addr + uint64_t(q_blk) * q_tile_bytes,
              s_Q_all,
              uint64_t(nt_blk) * q_tile_bytes,
              {}, 5);
        }

        auto emit_gather = [&](uint32_t ci, uint32_t flags) -> SyncToken {
          const uint32_t slot = ci & 1u;
          TpcKernelLaunch l;
          l.kernel_addr = k_idx_gather_kc_;
          l.tensors = {
              {comp_addr, TpcDtype::BF16, {128, gpb, num_blks_cap, 1, 1}, {}, 3, 0, true},
              {comp_addr, TpcDtype::UINT32, {64, 32, num_blks_cap, 1, 1}, {}, 3, 0, true},
              {bt_addr, TpcDtype::INT32, {max_blocks, B, 1, 1, 1}, {}, 2},
              {s_kc[slot], TpcDtype::BF16, {128, kGrpsPerChunk, 1, 1, 1}, {}, 2},
              {s_kc[slot], TpcDtype::UINT32, {64, kGrpsPerChunk, 1, 1, 1}, {}, 2},
          };
          l.srfs = {b, ci * kBlksPerChunk, kBlksPerChunk, active_blks, num_blks_cap, gpb, is_packed ? 1u : 0u};
          l.grid_size = {is_packed ? kBlksPerChunk : (kBlksPerChunk * 2u), 1, 1, 1, 1};
          l.num_cores = 24;
          l.split_dim = 0;
          l.tpc_cmd_flags = flags;
          return plan.add_tpc_grid(l, {});
        };

        auto emit_rmax = [&](uint32_t ci, uint32_t si, uint32_t sc_slot, SyncToken tk_mme) -> SyncToken {
          const uint32_t nt_s = qs_nt[si];
          TpcKernelLaunch l;
          l.kernel_addr = k_idx_relu_tmax_;
          l.tensors = {
              {s_sc[sc_slot], TpcDtype::FP8_143, {kGrpsPerChunk, q_tile * 4u, nt_s, 1, 1}, {}, 3},
              {tile_scores_addr, TpcDtype::BF16, {n_grps_pad, n_tiles, 1, 1, 1}, {}, 2},
          };
          l.srfs = {qs_tbase[si], nt_s, q_tile, ci * kGrpsPerChunk, kGrpsPerChunk / 256u};
          l.grid_size = {std::max(24u, nt_s * (kGrpsPerChunk / 256u)), 1, 1, 1, 1};
          l.num_cores = 24;
          l.split_dim = 0;
          l.tpc_cmd_flags = 0x0Eu;
          return plan.add_tpc_grid(l, {tk_mme});
        };

        SyncToken tk_last_rmax{};
        if (n_qs == 1u) {
          SyncToken tk_kc_cur = emit_gather(c_start, 0x0Fu);
          for (uint32_t ci = c_start; ci < c_end; ++ci) {
            const uint32_t slot = ci & 1u;
            std::vector<SyncToken> mme_w = {tk_kc_cur};
            if (ci == c_start && tk_q.valid()) mme_w.push_back(tk_q);
            SyncToken tk_mme = plan.add_mme_gemm_batch_progs(
                {{qs_prog[0], qs_sram_q[0], s_kc[slot], s_sc[slot], 0}}, mme_w);
            if (ci + 1u < c_end) {
              tk_kc_cur = emit_gather(ci + 1u, 0x0Eu);
            }
            tk_last_rmax = emit_rmax(ci, 0u, slot, tk_mme);
          }
        } else {
          // OUTER = K-chunk (1 gather_kc/chunk), INNER = Q-slice (2..4 slices/chunk):
          // Strict monotonic 2-slot ping-pong on BOTH s_kc[2] and s_sc[2]:
          // Emit gather_kc(ci+1) AFTER rmax(ci, n_qs-2) on the last Q-slice (si == n_qs-1)
          // so ALL TPC->MME FENCE3 waits remain strictly monotonic in TPC issue order
          // (no out-of-order FENCE3 wake of MME(ci, 3) by gather(ci+1)!) AND waiting on
          // tk_kc_cur at (ci+1, si=0) guarantees BOTH s_kc[(ci+1)&1] is loaded AND
          // rmax(ci, n_qs-2) has finished reading s_sc[step&1] (all 24 TPC cores execute
          // both kernels with per-core EB+MB!). Still 100% hidden behind MME(ci, n_qs-1).
          SyncToken tk_kc_cur = emit_gather(c_start, 0x0Fu);
          SyncToken tk_mme_prev{};
          uint32_t prev_ci = 0, prev_si = 0, prev_sc_slot = 0;
          uint32_t step = 0;
          for (uint32_t ci = c_start; ci < c_end; ++ci) {
            const uint32_t kc_slot = ci & 1u;
            for (uint32_t si = 0; si < n_qs; ++si, ++step) {
              const uint32_t sc_slot = step & 1u;
              std::vector<SyncToken> mme_w;
              if (si == 0u) {
                mme_w.push_back(tk_kc_cur);
                if (ci == c_start && tk_q.valid()) mme_w.push_back(tk_q);
              } else if (step >= 2u) {
                mme_w.push_back(tk_last_rmax);
              }
              SyncToken tk_mme = plan.add_mme_gemm_batch_progs(
                  {{qs_prog[si], qs_sram_q[si], s_kc[kc_slot], s_sc[sc_slot], 0}}, mme_w);
              if (step >= 1u) {
                tk_last_rmax = emit_rmax(prev_ci, prev_si, prev_sc_slot, tk_mme_prev);
              }
              if (si + 1u == n_qs && ci + 1u < c_end) {
                tk_kc_cur = emit_gather(ci + 1u, 0x0Eu);
              }
              tk_mme_prev = tk_mme;
              prev_ci = ci;
              prev_si = si;
              prev_sc_slot = sc_slot;
            }
          }
          tk_last_rmax = emit_rmax(prev_ci, prev_si, prev_sc_slot, tk_mme_prev);
        }

        SyncToken tk_term = tk_last_rmax;
        if (do_topk_here) {
          TpcKernelLaunch l_tk;
          l_tk.kernel_addr = k_idx_tile_topk_;
          l_tk.tensors = {
              {tile_scores_addr, TpcDtype::BF16, {n_grps_pad, n_tiles, 1, 1, 1}, {}, 2},
              {loc0_b, TpcDtype::INT32, {n_tiles, 1, 1, 1, 1}, {}, 1},
              {endg_b, TpcDtype::INT32, {n_tiles, 1, 1, 1, 1}, {}, 1},
              {bt_addr, TpcDtype::INT32, {max_blocks, B, 1, 1, 1}, {}, 2},
              {gids_b, TpcDtype::INT32, {m_sel, n_tiles, 1, 1, 1}, {}, 2},
              {slots_b, TpcDtype::INT32, {m_sel, n_tiles, 1, 1, 1}, {}, 2},
          };
          l_tk.srfs = {b, n_tiles, m_sel, gpb, max_blocks, total_grps_cap, 0u};
          l_tk.grid_size = {n_tiles, 1, 1, 1, 1};
          l_tk.num_cores = 24;
          l_tk.split_dim = 0;
          l_tk.tpc_cmd_flags = 0x0Eu;
          SyncToken tk_topk = plan.add_tpc_grid(l_tk, {tk_last_rmax});

          TpcKernelLaunch l_res = l_tk;
          l_res.srfs[6] = 1u;
          tk_term = plan.add_tpc_grid(l_res, {tk_topk});
        }

        plan.set_terminals({tk_term});
        mut_ptrs.push_back(wp.get());
        cp.run_ptrs.push_back(wp.get());
        cp.waves.push_back(std::move(wp));
      }
    }
  }

  // Cache plans up to ~4 MiB (covers all <= 512K single-batch calls!) in AllocMode::CACHE,
  // ONLY when hbm_cache has enough free bytes so idx_cache_ NEVER triggers a global cache flush
  // that would evict the 40-layer static HC/GDN/Dense plans!
  const uint64_t idx_need = std::max<uint64_t>(2ull * MiB, uint64_t(mut_ptrs.size()) * 256ull * KiB);
  const bool use_cache = (mut_ptrs.size() <= 16u) && (rt_.hbm_cache_free() >= idx_need);
  if (use_cache) {
    DirectPlan::finalize_batch_mode(rt_, mut_ptrs, DirectPlan::AllocMode::CACHE);
  } else if (!sink) {
    rt_.reset_hbm_scratch();
    DirectPlan::finalize_batch(rt_, mut_ptrs, /*transient=*/true);
  }

  auto t1 = Clock::now();
  stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.num_waves = static_cast<uint32_t>(cp.waves.size());

  if (use_cache) {
    auto [ins_it, _] = idx_cache_.emplace(ik, std::move(cp));
    if (sink) {
      sink->push_cached_chain(ins_it->second.run_ptrs);
    } else {
      rt_.run_chain(ins_it->second.run_ptrs);
    }
  } else {
    if (sink) {
      sink->finalize_and_push_transient_batch(cp.waves);
    } else {
      rt_.run_chain(cp.run_ptrs);
    }
  }

  auto t2 = Clock::now();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  return stats;
}

DirectQsaRunStats DirectSramQsaPrefill::run_sparse_sdpa_fp8_chained(
    uint64_t q_addr, uint64_t tile_slots_addr, uint64_t tile_gids_addr,
    uint64_t q_pos_addr, uint64_t fp8_k_addr, uint64_t fp8_v_addr,
    uint64_t d_scale_k_addr, uint64_t d_scale_v_addr, uint64_t out_addr,
    uint32_t total_tiles, uint32_t q_tile, uint32_t m_sel,
    uint32_t sh_grps, float attn_scale,
    uint64_t kv_blk_sc_addr, uint32_t num_blks_p1,
    DirectChainSink* sink) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectQsaRunStats stats{};

  if (q_tile != 128u) {
    throw std::runtime_error("DirectSramQsaPrefill::run_sparse_sdpa_fp8 expects q_tile=128");
  }
  const bool use_blk_sc = (kv_blk_sc_addr != 0 && num_blks_p1 > 0);
  if (!p_qk_b4_) prewarm_mme_shapes();

  if (rt_.hbm_cache_gen() != cache_gen_) {
    idx_cache_.clear();
    sdpa_cache_.clear();
    cache_gen_ = rt_.hbm_cache_gen();
  }
  SdpaCacheKey ck{q_addr, tile_slots_addr, tile_gids_addr, q_pos_addr,
                  fp8_k_addr, fp8_v_addr,
                  use_blk_sc ? kv_blk_sc_addr : d_scale_k_addr,
                  use_blk_sc ? uint64_t(num_blks_p1) : d_scale_v_addr,
                  out_addr,
                  total_tiles, m_sel, sh_grps, f2u(attn_scale),
                  use_blk_sc ? 1u : 0u};
  auto it = sdpa_cache_.find(ck);
  if (it != sdpa_cache_.end()) {
    auto t1 = Clock::now();
    stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    stats.num_waves = static_cast<uint32_t>(it->second.waves.size());
    stats.cache_hit = true;
    if (sink) {
      sink->push_cached_chain(it->second.run_ptrs);
    } else {
      rt_.run_chain(it->second.run_ptrs);
    }
    auto t2 = Clock::now();
    stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
    stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
    return stats;
  }

  const bool evicted_sdpa = sink ? sink->ensure_cache_headroom_safe(4ull * 1024ull * 1024ull)
                                 : rt_.ensure_hbm_cache_headroom(4ull * 1024ull * 1024ull);
  if (evicted_sdpa) {
    idx_cache_.clear();
    sdpa_cache_.clear();
    cache_gen_ = rt_.hbm_cache_gen();
  }

  constexpr uint32_t kGrpsPerBlk = 256u;  // 256 groups * 4 = 1,024 tokens per FlashAttn KV chunk!
  const uint32_t n_kv_blks = (m_sel + kGrpsPerBlk - 1u) / kGrpsPerBlk;
  const uint32_t T_total = total_tiles * q_tile;

  // Allocate 2 physically disjoint 23.07 MiB Ping-Pong SRAM slots (46.14 MiB <= 47.99 MiB!):
  SramArena& sram = rt_.sram();
  sram.reset_scratch();
  const SdpaSlot slots[2] = {alloc_sdpa_slot(sram), alloc_sdpa_slot(sram)};

  // Partition total_tiles into rounds of up to 4 tiles (Slot 0: up to 2 tiles, Slot 1: up to 2 tiles).
  // Monitors per round (true dual-slot overlap: QK0||kv1, sm0||QK1, PV0||sm1, PV1||acc0+kv0'):
  //   24 (quant_q wait if r>r0) + n_kv_blks * 112 (4 TPC waits * 24 + 4 MME waits * 4).
  const uint32_t mons_per_round = 24u + n_kv_blks * 112u;
  const uint32_t rounds_per_wave = std::max(1u, 1300u / std::max(1u, mons_per_round));
  const uint32_t total_rounds = (total_tiles + 3u) / 4u;

  std::vector<std::unique_ptr<DirectPlan>> waves;
  std::vector<DirectPlan*> mut_ptrs;
  std::vector<const DirectPlan*> run_ptrs;

  for (uint32_t r0 = 0; r0 < total_rounds; r0 += rounds_per_wave) {
    const uint32_t r1 = std::min(total_rounds, r0 + rounds_per_wave);
    auto wp = std::make_unique<DirectPlan>(rt_, "qsa_fp8_sdpa_wave");
    DirectPlan& plan = *wp;

    SyncToken tk_wave_tail{};

    for (uint32_t r = r0; r < r1; ++r) {
      const uint32_t t_base0 = r * 4u;
      const uint32_t rem = total_tiles - t_base0;
      const uint32_t bt0 = std::min(2u, rem);
      const uint32_t bt1 = (rem > 2u) ? std::min(2u, rem - 2u) : 0u;
      const uint32_t t_base1 = t_base0 + bt0;
      const MmeGemmProgram* p_qk0 = (bt0 == 2u) ? p_qk_b4_ : p_qk_b2_;
      const MmeGemmProgram* p_pv0 = (bt0 == 2u) ? p_pv_b4_ : p_pv_b2_;
      const MmeGemmProgram* p_qk1 = (bt1 == 2u) ? p_qk_b4_ : p_qk_b2_;
      const MmeGemmProgram* p_pv1 = (bt1 == 2u) ? p_pv_b4_ : p_pv_b2_;

      auto emit_quant_q = [&](uint32_t p, uint32_t tb, uint32_t bt, uint32_t flags,
                              const std::vector<SyncToken>& waits) -> SyncToken {
        const SdpaSlot& s = slots[p];
        TpcKernelLaunch l;
        l.kernel_addr = k_sdpa_quant_q_;
        l.tensors = {
            {q_addr, TpcDtype::BF16, {256, 16, T_total, 1, 1}, {}, 3, 0, true},
            {s.s_Q_fp8, TpcDtype::FP8_143, {256, 1024, bt * 2u, 1, 1}, {}, 3},
            {s.s_Q_scale, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
            {s.s_m_run, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
            {s.s_l_run, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
        };
        l.srfs = {tb * q_tile, bt};
        l.grid_size = {bt * 512u, 1, 1, 1, 1};  // 4-head interleaved work items!
        l.num_cores = 24;
        l.split_dim = 0;
        l.tpc_cmd_flags = flags;
        return plan.add_tpc_grid(l, waits);
      };

      auto emit_gather_kv = [&](uint32_t p, uint32_t tb, uint32_t bt, uint32_t kb,
                                const std::vector<SyncToken>& waits) -> SyncToken {
        const SdpaSlot& s = slots[p];
        TpcKernelLaunch l;
        if (use_blk_sc) {
          l.kernel_addr = k_sdpa_gather_kv_blk_;
          l.tensors = {
              {fp8_k_addr, TpcDtype::FP8_143, {256, 2, 4, sh_grps, 1}, {}, 4, 0, true},
              {fp8_v_addr, TpcDtype::FP8_143, {256, 2, 4, sh_grps, 1}, {}, 4, 0, true},
              {kv_blk_sc_addr, TpcDtype::FP32, {8, num_blks_p1, 1, 1, 1}, {}, 2},
              {tile_slots_addr, TpcDtype::INT32, {m_sel, total_tiles, 1, 1, 1}, {}, 2},
              {tile_gids_addr, TpcDtype::INT32, {m_sel, total_tiles, 1, 1, 1}, {}, 2},
              {q_pos_addr, TpcDtype::INT32, {q_tile, total_tiles, 1, 1, 1}, {}, 2},
              {s.s_K_fp8, TpcDtype::FP8_143, {256, 1024, bt * 2u, 1, 1}, {}, 3},
              {s.s_V_fp8, TpcDtype::FP8_143, {256, 1024, bt * 2u, 1, 1}, {}, 3},
              {s.s_tok_pos, TpcDtype::INT16, {1024, bt, 1, 1, 1}, {}, 2},
              {s.s_k_sc, TpcDtype::BF16, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_v_sc, TpcDtype::BF16, {1024, bt * 2u, 1, 1, 1}, {}, 2},
          };
        } else {
          l.kernel_addr = k_sdpa_gather_kv_;
          l.tensors = {
              {fp8_k_addr, TpcDtype::FP8_143, {256, 2, 4, sh_grps, 1}, {}, 4, 0, true},
              {fp8_v_addr, TpcDtype::FP8_143, {256, 2, 4, sh_grps, 1}, {}, 4, 0, true},
              {tile_slots_addr, TpcDtype::INT32, {m_sel, total_tiles, 1, 1, 1}, {}, 2},
              {tile_gids_addr, TpcDtype::INT32, {m_sel, total_tiles, 1, 1, 1}, {}, 2},
              {q_pos_addr, TpcDtype::INT32, {q_tile, total_tiles, 1, 1, 1}, {}, 2},
              {s.s_K_fp8, TpcDtype::FP8_143, {256, 1024, bt * 2u, 1, 1}, {}, 3},
              {s.s_V_fp8, TpcDtype::FP8_143, {256, 1024, bt * 2u, 1, 1}, {}, 3},
              {s.s_tok_pos, TpcDtype::INT16, {1024, bt, 1, 1, 1}, {}, 2},
          };
        }
        l.srfs = {tb, kb * kGrpsPerBlk, m_sel, bt};
        l.grid_size = {bt * kGrpsPerBlk, 1, 1, 1, 1};
        l.num_cores = 24;
        l.split_dim = 0;
        l.tpc_cmd_flags = 0x0Eu;
        return plan.add_tpc_grid(l, waits);
      };

      auto emit_softmax = [&](uint32_t p, uint32_t tb, uint32_t bt, uint32_t kb, SyncToken tk_qk) -> SyncToken {
        const SdpaSlot& s = slots[p];
        TpcKernelLaunch l;
        if (use_blk_sc) {
          l.kernel_addr = k_sdpa_softmax_fp8_blk_;
          l.tensors = {
              {s.s_S_bf16, TpcDtype::BF16, {1024, 1024, bt * 2u, 1, 1}, {}, 3},
              {s.s_Q_scale, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_k_sc, TpcDtype::BF16, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_v_sc, TpcDtype::BF16, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_v_max, TpcDtype::FP32, {64, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_v_max0, TpcDtype::FP32, {64, bt * 2u, 1, 1, 1}, {}, 2},
              {q_pos_addr, TpcDtype::INT32, {q_tile, total_tiles, 1, 1, 1}, {}, 2},
              {s.s_tok_pos, TpcDtype::INT16, {1024, bt, 1, 1, 1}, {}, 2},
              {s.s_m_run, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_l_run, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_alpha, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_P_fp8, TpcDtype::FP8_143, {1024, 1024, bt * 2u, 1, 1}, {}, 3},
          };
        } else {
          l.kernel_addr = k_sdpa_softmax_fp8_;
          l.tensors = {
              {s.s_S_bf16, TpcDtype::BF16, {1024, 1024, bt * 2u, 1, 1}, {}, 3},
              {s.s_Q_scale, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {d_scale_k_addr, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
              {q_pos_addr, TpcDtype::INT32, {q_tile, total_tiles, 1, 1, 1}, {}, 2},
              {s.s_tok_pos, TpcDtype::INT16, {1024, bt, 1, 1, 1}, {}, 2},
              {s.s_m_run, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_l_run, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_alpha, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_P_fp8, TpcDtype::FP8_143, {1024, 1024, bt * 2u, 1, 1}, {}, 3},
          };
        }
        l.srfs = {tb, bt, f2u(attn_scale), (kb == 0u) ? 1u : 0u};
        l.grid_size = {bt * 512u, 1, 1, 1, 1};  // 4-head interleaved work items!
        l.num_cores = 24;
        l.split_dim = 0;
        l.tpc_cmd_flags = 0x0Eu;
        return plan.add_tpc_grid(l, {tk_qk});
      };

      auto emit_acc = [&](uint32_t p, uint32_t tb, uint32_t bt, uint32_t kb,
                          uint32_t prev_mode, SyncToken tk_pv) -> SyncToken {
        const SdpaSlot& s = slots[p];
        TpcKernelLaunch l;
        if (use_blk_sc) {
          l.kernel_addr = k_sdpa_online_acc_blk_;
          l.tensors = {
              {s.s_O_f32, TpcDtype::FP32, {256, 1024, bt * 2u, 1, 1}, {}, 3},
              {s.s_O_bf16, TpcDtype::BF16, {256, 1024, bt * 2u, 1, 1}, {}, 3},
              {s.s_PV_bf16, TpcDtype::BF16, {256, 1024, bt * 2u, 1, 1}, {}, 3},
              {s.s_alpha, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_l_run, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_v_max, TpcDtype::FP32, {64, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_v_max0, TpcDtype::FP32, {64, bt * 2u, 1, 1, 1}, {}, 2},
              {out_addr, TpcDtype::BF16, {256, 16, T_total, 1, 1}, {}, 3, 0, true},
          };
        } else {
          l.kernel_addr = k_sdpa_online_acc_;
          l.tensors = {
              {s.s_O_f32, TpcDtype::FP32, {256, 1024, bt * 2u, 1, 1}, {}, 3},
              {s.s_O_bf16, TpcDtype::BF16, {256, 1024, bt * 2u, 1, 1}, {}, 3},
              {s.s_PV_bf16, TpcDtype::BF16, {256, 1024, bt * 2u, 1, 1}, {}, 3},
              {s.s_alpha, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {s.s_l_run, TpcDtype::FP32, {1024, bt * 2u, 1, 1, 1}, {}, 2},
              {d_scale_v_addr, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
              {out_addr, TpcDtype::BF16, {256, 16, T_total, 1, 1}, {}, 3, 0, true},
          };
        }
        l.srfs = {tb * q_tile, bt, prev_mode, (kb + 1u == n_kv_blks) ? 1u : 0u};
        l.grid_size = {bt * 512u, 1, 1, 1, 1};  // 4-head interleaved work items!
        l.num_cores = 24;
        l.split_dim = 0;
        l.tpc_cmd_flags = 0x0Eu;
        return plan.add_tpc_grid(l, {tk_pv});
      };

      // Quantize Q for Slot 0 (and Slot 1 if active). Wait on prior round's acc tail (strict monotonic FIFO!)
      // so both slots' s_l_run/s_m_run are 100% drained even if bt0 changes on a tail round.
      std::vector<SyncToken> q0_waits;
      if (tk_wave_tail.valid()) q0_waits.push_back(tk_wave_tail);
      (void)emit_quant_q(0, t_base0, bt0, (r == r0) ? 0x0Fu : 0x0Eu, q0_waits);
      if (bt1 > 0) {
        (void)emit_quant_q(1, t_base1, bt1, 0x0Eu, {});
      }

      if (bt1 == 0) {
        // Single-slot tail round (prev_mode = 0 on kb==0, else 2 -> reads s_O_f32)
        for (uint32_t kb = 0; kb < n_kv_blks; ++kb) {
          SyncToken tk_kv0 = emit_gather_kv(0, t_base0, bt0, kb, {});
          SyncToken tk_qk0 = plan.add_mme_gemm_batch_progs(
              {{p_qk0, slots[0].s_Q_fp8, slots[0].s_K_fp8, slots[0].s_S_bf16, 0}}, {tk_kv0});
          SyncToken tk_sm0 = emit_softmax(0, t_base0, bt0, kb, tk_qk0);
          SyncToken tk_pv0 = plan.add_mme_gemm_batch_progs(
              {{p_pv0, slots[0].s_P_fp8, slots[0].s_V_fp8, slots[0].s_PV_bf16, 0}}, {tk_sm0});
          tk_wave_tail = emit_acc(0, t_base0, bt0, kb, (kb == 0u) ? 0u : 2u, tk_pv0);
        }
      } else {
        // Full-Overlap Dual-Slot Ping-Pong (100% of MME QK & PV hidden behind TPC!):
        //   TPC order: kv0, kv1, sm0, sm1, [acc0+]kv0', [acc1+]kv1', sm0', sm1', acc0', acc1'
        //   MME order: QK0, QK1, PV0, PV1, QK0', QK1', PV0', PV1'
        //   Strictly monotonic cross-engine fences: QK0||kv1, sm0||QK1, sm1||PV0, kv0'||PV1, kv1'||QK0'!
        SyncToken tk_kv0 = emit_gather_kv(0, t_base0, bt0, 0, {});
        SyncToken tk_qk0 = plan.add_mme_gemm_batch_progs(
            {{p_qk0, slots[0].s_Q_fp8, slots[0].s_K_fp8, slots[0].s_S_bf16, 0}}, {tk_kv0});
        SyncToken tk_kv1 = emit_gather_kv(1, t_base1, bt1, 0, {});  // || MME QK(0, 0)!
        SyncToken tk_qk1 = plan.add_mme_gemm_batch_progs(
            {{p_qk1, slots[1].s_Q_fp8, slots[1].s_K_fp8, slots[1].s_S_bf16, 0}}, {tk_kv1});

        for (uint32_t kb = 0; kb < n_kv_blks; ++kb) {
          const bool skip_acc = (kb == 0u && n_kv_blks > 1u);
          const uint32_t pmode = (kb == 0u) ? 0u : ((kb == 1u) ? 1u : 2u);

          SyncToken tk_sm0 = emit_softmax(0, t_base0, bt0, kb, tk_qk0);  // || MME QK(1, kb)!
          SyncToken tk_pv0 = plan.add_mme_gemm_batch_progs(
              {{p_pv0, slots[0].s_P_fp8, slots[0].s_V_fp8,
                skip_acc ? slots[0].s_O_bf16 : slots[0].s_PV_bf16, 0}}, {tk_sm0});
          SyncToken tk_sm1 = emit_softmax(1, t_base1, bt1, kb, tk_qk1);  // || MME PV(0, kb)!
          SyncToken tk_pv1 = plan.add_mme_gemm_batch_progs(
              {{p_pv1, slots[1].s_P_fp8, slots[1].s_V_fp8,
                skip_acc ? slots[1].s_O_bf16 : slots[1].s_PV_bf16, 0}}, {tk_sm1});

          if (kb + 1u < n_kv_blks) {
            if (!skip_acc) {
              (void)emit_acc(0, t_base0, bt0, kb, pmode, tk_pv0);          // || MME PV(1, kb)!
              tk_kv0 = emit_gather_kv(0, t_base0, bt0, kb + 1u, {});
            } else {
              tk_kv0 = emit_gather_kv(0, t_base0, bt0, kb + 1u, {tk_pv0}); // || MME PV(1, kb)!
            }
            tk_qk0 = plan.add_mme_gemm_batch_progs(
                {{p_qk0, slots[0].s_Q_fp8, slots[0].s_K_fp8, slots[0].s_S_bf16, 0}}, {tk_kv0});

            if (!skip_acc) {
              (void)emit_acc(1, t_base1, bt1, kb, pmode, tk_pv1);          // || MME QK(0, kb+1)!
              tk_kv1 = emit_gather_kv(1, t_base1, bt1, kb + 1u, {});
            } else {
              tk_kv1 = emit_gather_kv(1, t_base1, bt1, kb + 1u, {tk_pv1}); // || MME QK(0, kb+1)!
            }
            tk_qk1 = plan.add_mme_gemm_batch_progs(
                {{p_qk1, slots[1].s_Q_fp8, slots[1].s_K_fp8, slots[1].s_S_bf16, 0}}, {tk_kv1});
          } else {
            (void)emit_acc(0, t_base0, bt0, kb, pmode, tk_pv0);            // || MME PV(1, kb)!
            tk_wave_tail = emit_acc(1, t_base1, bt1, kb, pmode, tk_pv1);
          }
        }
      }
    }

    plan.set_terminals({tk_wave_tail});
    mut_ptrs.push_back(wp.get());
    run_ptrs.push_back(wp.get());
    waves.push_back(std::move(wp));
  }

  DirectPlan::finalize_batch_mode(rt_, mut_ptrs, DirectPlan::AllocMode::CACHE);

  auto t1 = Clock::now();
  stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.num_waves = static_cast<uint32_t>(waves.size());

  CachedSdpaPlan cp{std::move(waves), std::move(run_ptrs)};
  auto [ins_it, _] = sdpa_cache_.emplace(ck, std::move(cp));
  if (sink) {
    sink->push_cached_chain(ins_it->second.run_ptrs);
  } else {
    rt_.run_chain(ins_it->second.run_ptrs);
  }

  auto t2 = Clock::now();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  return stats;
}

void DirectSramQsaPrefill::write_kv_fp8_blk(
    uint64_t k_bf16_addr, uint64_t v_bf16_addr, uint64_t bt_row_addr,
    uint64_t k_cache_fp8_addr, uint64_t v_cache_fp8_addr,
    uint64_t kv_tail_bf16_addr, uint64_t kv_blk_sc_addr,
    uint32_t T_tot, uint32_t tok_offset, uint32_t tok_len, uint32_t lpos_start,
    uint32_t max_blks, uint32_t num_blks_p1, uint32_t num_kv_slots,
    int32_t req_tail_id, uint32_t num_tail_slots, float fp8_max) {
  if (tok_len == 0u || T_tot == 0u) return;
  const uint32_t first_blk = lpos_start >> 7;
  const uint32_t last_blk = (lpos_start + tok_len - 1u) >> 7;
  const uint32_t n_blks = last_blk - first_blk + 1u;
  const uint64_t tail_addr = kv_tail_bf16_addr ? kv_tail_bf16_addr : k_bf16_addr;
  const uint32_t tail_cap = std::max(1u, num_tail_slots);

  rt_.reset_hbm_scratch();
  DirectPlan p(rt_, "qsa_write_kv_fp8_blk");
  TpcKernelLaunch lf8;
  lf8.kernel_addr = k_qsa_kv_fp8_blk_;
  lf8.tensors = {
      {k_bf16_addr, TpcDtype::BF16, {512, T_tot, 1, 1, 1}, {}, 2, 0, true},
      {v_bf16_addr, TpcDtype::BF16, {512, T_tot, 1, 1, 1}, {}, 2, 0, true},
      {bt_row_addr, TpcDtype::INT32, {max_blks, 1, 1, 1, 1}, {}, 1, 0, true},
      {k_cache_fp8_addr, TpcDtype::FP8_143, {512, num_kv_slots, 1, 1, 1}, {}, 2, 0, true},
      {v_cache_fp8_addr, TpcDtype::FP8_143, {512, num_kv_slots, 1, 1, 1}, {}, 2, 0, true},
      {tail_addr, TpcDtype::BF16, {512, 2, 128, tail_cap, 1}, {}, 4, 0, true},
      {kv_blk_sc_addr, TpcDtype::FP32, {8, num_blks_p1, 1, 1, 1}, {}, 2, 0, true},
  };
  lf8.srfs = {tok_offset, tok_len, lpos_start, max_blks, num_blks_p1, num_kv_slots,
              static_cast<uint32_t>(req_tail_id), num_tail_slots, 0u, f2u(fp8_max)};
  lf8.grid_size = {n_blks, 1, 1, 1, 1};
  lf8.num_cores = std::min(24u, n_blks);
  lf8.split_dim = 0;
  lf8.tpc_cmd_flags = 0x0Fu;
  SyncToken tk = p.add_tpc_grid(lf8, {});
  p.set_terminals({tk});
  p.finalize(/*transient=*/true);
  p.run();
}

void DirectSramQsaPrefill::seal_open_tail_blocks(
    const std::vector<std::array<uint64_t, 7>>& layer_specs,
    const std::vector<int32_t>& phys_blks,
    float fp8_max) {
  if (layer_specs.empty() || phys_blks.empty()) return;
  const uint32_t n_seal = static_cast<uint32_t>(phys_blks.size());
  rt_.reset_hbm_scratch();
  const DirectHbmBlock bt_blk =
      rt_.alloc_hbm_scratch(static_cast<uint64_t>(n_seal) * sizeof(int32_t), 256);
  rt_.h2d_sync(bt_blk.dev_addr, phys_blks.data(),
               static_cast<uint64_t>(n_seal) * sizeof(int32_t));

  DirectPlan p(rt_, "qsa_seal_open_tail_blks");
  SyncToken tk_prev{};
  bool any_launched = false;
  for (const auto& sp : layer_specs) {
    const uint64_t kc_addr = sp[0];
    const uint64_t vc_addr = sp[1];
    const uint64_t tail_addr = sp[2];
    const uint64_t sc_addr = sp[3];
    const uint32_t n_blks_p1 = static_cast<uint32_t>(sp[4]);
    const uint32_t n_kv_slots = static_cast<uint32_t>(sp[5]);
    const uint32_t n_tail_slots = static_cast<uint32_t>(sp[6]);
    if (!kc_addr || !vc_addr || !tail_addr || !sc_addr || n_tail_slots == 0u) {
      continue;
    }
    TpcKernelLaunch lf8;
    lf8.kernel_addr = k_qsa_kv_fp8_blk_;
    lf8.tensors = {
        {tail_addr, TpcDtype::BF16, {512, 1, 1, 1, 1}, {}, 2, 0, true},
        {tail_addr, TpcDtype::BF16, {512, 1, 1, 1, 1}, {}, 2, 0, true},
        {bt_blk.dev_addr, TpcDtype::INT32, {n_seal, 1, 1, 1, 1}, {}, 1, 0, true},
        {kc_addr, TpcDtype::FP8_143, {512, n_kv_slots, 1, 1, 1}, {}, 2, 0, true},
        {vc_addr, TpcDtype::FP8_143, {512, n_kv_slots, 1, 1, 1}, {}, 2, 0, true},
        {tail_addr, TpcDtype::BF16, {512, 2, 128, n_tail_slots, 1}, {}, 4, 0, true},
        {sc_addr, TpcDtype::FP32, {8, n_blks_p1, 1, 1, 1}, {}, 2, 0, true},
    };
    const int32_t neg_len = -static_cast<int32_t>(n_seal);
    lf8.srfs = {0u, static_cast<uint32_t>(neg_len), 0u, n_seal,
                n_blks_p1, n_kv_slots, 0u, n_tail_slots, 0u, f2u(fp8_max)};
    lf8.grid_size = {n_seal, 1, 1, 1, 1};
    lf8.num_cores = std::min(24u, n_seal);
    lf8.split_dim = 0;
    lf8.tpc_cmd_flags = any_launched ? 0x0Au : 0x0Bu;
    std::vector<SyncToken> waits;
    if (tk_prev.valid()) waits.push_back(tk_prev);
    tk_prev = p.add_tpc_grid(lf8, waits);
    any_launched = true;
  }
  if (!any_launched) return;
  p.set_terminals({tk_prev});
  p.finalize(/*transient=*/true);
  p.run();
}

void DirectSramQsaPrefill::build_comp_summary_blocks(
    const std::vector<std::array<uint64_t, 3>>& layer_specs,
    const std::vector<int32_t>& phys_blks,
    uint32_t n_subs) {
  if (layer_specs.empty() || phys_blks.empty() ||
      (n_subs != 2u && n_subs != 4u)) {
    return;
  }
  const uint32_t n_blks = static_cast<uint32_t>(phys_blks.size());
  rt_.reset_hbm_scratch();
  const DirectHbmBlock bt_blk =
      rt_.alloc_hbm_scratch(static_cast<uint64_t>(n_blks) * sizeof(int32_t), 256);
  rt_.h2d_sync(bt_blk.dev_addr, phys_blks.data(),
               static_cast<uint64_t>(n_blks) * sizeof(int32_t));

  DirectPlan p(rt_, "qsa_build_comp_summary_blks");
  SyncToken tk_prev{};
  bool any_launched = false;
  for (const auto& sp : layer_specs) {
    const uint64_t comp_addr = sp[0];
    const uint64_t sum_addr = sp[1];
    const uint32_t n_blks_p1 = static_cast<uint32_t>(sp[2]);
    if (!comp_addr || !sum_addr || n_blks_p1 == 0u) {
      continue;
    }
    TpcKernelLaunch lb;
    lb.kernel_addr = k_qsa_build_summary_;
    lb.tensors = {
        {comp_addr, TpcDtype::UINT32, {64, 32, n_blks_p1, 1, 1}, {}, 3, 0, true},
        {bt_blk.dev_addr, TpcDtype::INT32, {n_blks, 1, 1, 1, 1}, {}, 1, 0, true},
        {sum_addr, TpcDtype::BF16, {128, n_subs, n_blks_p1, 1, 1}, {}, 3, 0, true},
    };
    lb.srfs = {n_blks, n_blks_p1, n_subs};
    lb.grid_size = {n_blks, 1, 1, 1, 1};
    lb.num_cores = std::min(24u, n_blks);
    lb.split_dim = 0;
    lb.tpc_cmd_flags = any_launched ? 0x0Au : 0x0Bu;
    std::vector<SyncToken> waits;
    if (tk_prev.valid()) waits.push_back(tk_prev);
    tk_prev = p.add_tpc_grid(lb, waits);
    any_launched = true;
  }
  if (!any_launched) return;
  p.set_terminals({tk_prev});
  p.finalize(/*transient=*/true);
  p.run();
}

}  // namespace vllm_direct
