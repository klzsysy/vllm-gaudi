// SPDX-License-Identifier: Apache-2.0
// Direct 3-Engine (EDMA || 2xMME Hardware 3D batch_gemm || 24xTPC) 3-Slot Streaming Ping-Pong GDN Prefill (v10)!
//
// Architecture:
//   - Groups up to 24 chunks (3 slots x 8 chunks, perfect 24-core balance in pre_gb!) into a single
//     continuous DirectPlan (only 3 waves for T=8192; 42.88 MiB SRAM <= 47.998 MiB; 1284 monitors <= 1376).
//   - Eliminates ALL h_S_saved HBM traffic (-3.84 GB across 30L!): after each Phase 2 RS = S @ R_t[s],
//     1-engine EDMA copies S_bf (1 MiB) in-place into dead s_R_t[s] inside 10 TB/s SRAM (~1.5 us, hidden
//     inside state_upd_rn), so Phase 3 out_inter reads [S_0..S_7] directly from 10 TB/s SRAM!
//   - Overlaps Slot 0 & Slot 1 Phase 1 (zero prologue penalty), launches Slot 0 Phase 2 immediately upon
//     Rt(0) overlapping Slot 1 ops_mme/ch, and streams Slot 2 Phase 1 || Slot 1 Phase 2+3 in strict
//     monotonic FIFO order across MME, TPC, and EDMA!

#include "direct_gdn_prefill.hpp"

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
inline int log2_pow2(uint32_t n) {
  int k = 0;
  while ((1u << k) < n) ++k;
  return k;
}

struct SlotAddrs {
  // SRAM (18.0 MiB per B_c<=8 slot: 16 MiB N_t/R_t + 2 MiB L10)
  uint64_t s_qk_in, s_k_only;
  uint64_t s_X16, s_E_neg, s_T64, s_Y, s_Y2, s_inv01, s_L10;
  uint64_t s_N_t, s_R_t;
  // HBM (56.0 MiB per B_c<=8 slot — ZERO h_S_saved HBM buffer!)
  uint64_t h_q_exp, h_k_dec, h_rhs_uw0, h_sub1, h_u_full, h_out_inter;
  uint64_t h_rhs_uw1, h_w_full, h_kk_qk, h_uw0, h_core, h_A_mat, h_uw1, h_Aw;
};

SlotAddrs make_slot(uint64_t s_base, uint64_t h_base, bool sram4 = false) {
  constexpr uint64_t MiB = 1024ull * 1024ull;
  SlotAddrs a{};
  if (sram4) {
    // 21 MiB SRAM per B_c<=4 slot ([0..9 MiB) base overlay + [9..21 MiB) promoted h2/h3/h4):
    a.s_qk_in  = s_base + 0ull * MiB;   // 4M
    a.s_k_only = s_base + 4ull * MiB;   // 2M
    a.s_X16    = s_base + 0ull * MiB;   // 2M
    a.s_E_neg  = s_base + 2ull * MiB;   // 2M
    a.s_T64    = s_base + 2ull * MiB;   // 2M
    a.s_Y      = s_base + 4ull * MiB;   // 2M
    a.s_Y2     = s_base + 6ull * MiB;   // 2M
    a.s_inv01  = s_base + 4ull * MiB;   // 4M (inv0 [4..5M), inv1 [5..6M) within [4..8M))
    a.s_N_t    = s_base + 0ull * MiB;   // 4M
    a.s_R_t    = s_base + 4ull * MiB;   // 4M (overwritten in-place by S_0..S_3!)
    a.s_L10    = s_base + 8ull * MiB;   // 1M

    const uint64_t s_h2 = s_base + 9ull * MiB;   // 4M: rhs_uw0 / sub1 / u_full / out_inter
    const uint64_t s_h3 = s_base + 13ull * MiB;  // 4M: rhs_uw1 / w_full
    const uint64_t s_h4 = s_base + 17ull * MiB;  // 4M: kk_qk / uw0 / core

    // 4 x 4 MiB = 16 MiB HBM per slot:
    const uint64_t h0 = h_base + 0ull * 4ull * MiB;
    const uint64_t h1 = h_base + 1ull * 4ull * MiB;
    const uint64_t h5 = h_base + 2ull * 4ull * MiB;
    const uint64_t h6 = h_base + 3ull * 4ull * MiB;

    a.h_q_exp     = h0;
    a.h_k_dec     = h1;
    a.h_rhs_uw0   = s_h2;
    a.h_sub1      = s_h2;
    a.h_u_full    = s_h2;
    a.h_out_inter = s_h2;
    a.h_rhs_uw1   = s_h3;
    a.h_w_full    = s_h3;
    a.h_kk_qk     = s_h4;
    a.h_uw0       = s_h4;
    a.h_core      = s_h4;
    a.h_A_mat     = h5;
    a.h_uw1       = h6;
    a.h_Aw        = h6;
    return a;
  }
  // 18 MiB SRAM overlay per slot:
  a.s_qk_in  = s_base + 0ull * MiB;   // 8M
  a.s_k_only = s_base + 8ull * MiB;   // 4M
  a.s_X16    = s_base + 0ull * MiB;   // 4M
  a.s_E_neg  = s_base + 4ull * MiB;   // 4M
  a.s_T64    = s_base + 4ull * MiB;   // 4M
  a.s_Y      = s_base + 8ull * MiB;   // 4M
  a.s_Y2     = s_base + 12ull * MiB;  // 4M
  a.s_inv01  = s_base + 8ull * MiB;   // 8M (inv0 [8..12M), inv1 [12..16M))
  a.s_N_t    = s_base + 0ull * MiB;   // 8M
  a.s_R_t    = s_base + 8ull * MiB;   // 8M (overwritten in-place by S_0..S_7 via SRAM EDMA!)
  a.s_L10    = s_base + 16ull * MiB;  // 2M

  // 7 x 8 MiB = 56 MiB HBM:
  const uint64_t h0 = h_base + 0ull * 8ull * MiB;
  const uint64_t h1 = h_base + 1ull * 8ull * MiB;
  const uint64_t h2 = h_base + 2ull * 8ull * MiB;
  const uint64_t h3 = h_base + 3ull * 8ull * MiB;
  const uint64_t h4 = h_base + 4ull * 8ull * MiB;
  const uint64_t h5 = h_base + 5ull * 8ull * MiB;
  const uint64_t h6 = h_base + 6ull * 8ull * MiB;

  a.h_q_exp     = h0;
  a.h_k_dec     = h1;
  a.h_rhs_uw0   = h2;
  a.h_sub1      = h2;
  a.h_u_full    = h2;
  a.h_out_inter = h2;
  a.h_rhs_uw1   = h3;
  a.h_w_full    = h3;
  a.h_kk_qk     = h4;
  a.h_uw0       = h4;
  a.h_core      = h4;
  a.h_A_mat     = h5;
  a.h_uw1       = h6;
  a.h_Aw        = h6;
  return a;
}
}  // namespace

DirectSramGdnPrefill::DirectSramGdnPrefill(DirectRuntime& rt,
                                           const std::string& kernel_dir)
    : rt_(rt) {
  std::filesystem::path kd(kernel_dir);
  auto load = [&](const char* fname) -> uint64_t {
    auto p = kd / "direct_kernels" / fname;
    if (!std::filesystem::exists(p)) p = kd / fname;
    return rt_.load_tpc_elf(p.string(), "main");
  };
  k_pre_gb_ = load("direct_gdn_pre_gb.o");
  k_load_norm_ = load("direct_gdn_chunk_load_norm.o");
  k_wy_inv16_a_ = load("direct_gdn_wy_inv16_a.o");
  k_diag1_poke_ = load("direct_gdn_diag1_poke.o");
  k_sub_bf16_ = load("direct_gdn_sub_bf16.o");
  k_pack_uw_ = load("direct_gdn_pack_uw.o");
  k_state_upd_rn_ = load("direct_gdn_state_upd_rn.o");
  k_tree_upd_ = load("direct_gdn_tree_upd.o");
  k_state_upd_scan4_ = load("direct_gdn_state_upd_scan4.o");
  k_out_sum_ = load("direct_gdn_out_sum.o");
  k_state_io_ = load("direct_gdn_state_io.o");
  cache_gen_ = rt_.hbm_cache_gen();
}

void DirectSramGdnPrefill::prewarm_mme_shapes() {
  for (int li = 0; li < 4; ++li) {
    uint32_t nb = 1u << li;  // 1, 2, 4, 8
    p_qk_[li]    = &rt_.mme_cache().get({256, 128, 128, MmeDtype::BF16, MmeDtype::BF16, false, true,  7, 7, nb * 16u});
    p_inv64_[li] = &rt_.mme_cache().get({64,  64,  64,  MmeDtype::BF16, MmeDtype::BF16, false, false, 7, 7, nb * 64u});
    p_wy64_[li]  = &rt_.mme_cache().get({64,  64,  256, MmeDtype::BF16, MmeDtype::BF16, false, false, 7, 7, nb * 32u});
    p_sq_nn_[li] = &rt_.mme_cache().get({128, 128, 128, MmeDtype::BF16, MmeDtype::BF16, false, false, 7, 7, nb * 32u});
    p_sq_tn_[li] = &rt_.mme_cache().get({128, 128, 128, MmeDtype::BF16, MmeDtype::BF16, true,  false, 7, 7, nb * 32u});
    p_sq_nt_[li] = &rt_.mme_cache().get({128, 128, 128, MmeDtype::BF16, MmeDtype::BF16, false, true,  7, 7, nb * 32u});
  }
}

DirectGdnRunStats DirectSramGdnPrefill::run_chained(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr, uint64_t g_addr,
    uint64_t beta_addr, uint64_t init_st_addr, uint64_t final_st_addr,
    uint64_t out_addr, uint32_t T, bool has_init, float q_scale, uint32_t Hk,
    uint32_t HV, bool state_is_bf16, uint32_t snap_chunk,
    uint64_t snap_st_addr, DirectChainSink* sink) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectGdnRunStats stats{};

  if (HV != 32 || Hk != 16) {
    throw std::runtime_error("DirectSramGdnPrefill requires Hk=16, HV=32");
  }
  if (!p_qk_[0]) prewarm_mme_shapes();

  const uint32_t num_chunks = (T + 127u) / 128u;
  stats.num_chunks = num_chunks;
  const uint32_t gqa_rep = HV / Hk;
  const uint32_t eff_snap =
      (snap_chunk > 0u && snap_chunk < num_chunks && snap_st_addr != 0ull)
          ? snap_chunk
          : 0u;
  const uint64_t eff_snap_addr = eff_snap ? snap_st_addr : 0ull;

  constexpr uint64_t MiB = 1024ull * 1024ull;
  auto align256 = [](uint64_t b) -> uint64_t { return (b + 255ull) & ~255ull; };
  bool sram4 = gdn_sram4_enabled();
  if (sram4) {
    const uint32_t sc4 = std::min(num_chunks, 12u);
    const uint64_t need4 =
        5ull * MiB +
        5ull * align256(uint64_t(sc4) * HV * 128u * 4ull) +
        align256(uint64_t(sc4) * HV * 4ull) +
        2ull * 21ull * MiB;
    const uint64_t sram_avail = rt_.sram().usable() - rt_.sram().pinned_bytes();
    if (sram_avail < need4) {
      sram4 = false;
    }
  }
  bool scan4 = !sram4 && (num_chunks >= 4u) && gdn_scan4_enabled();
  if (scan4) {
    const uint32_t sc8 = std::min(num_chunks, 24u);
    const uint64_t need_scan4 =
        10ull * MiB +
        5ull * align256(uint64_t(sc8) * HV * 128u * 4ull) +
        align256(uint64_t(sc8) * HV * 4ull) +
        2ull * 18ull * MiB;
    const uint64_t sram_avail = rt_.sram().usable() - rt_.sram().pinned_bytes();
    if (sram_avail < need_scan4) {
      scan4 = false;
    }
  }

  if (rt_.hbm_cache_gen() != cache_gen_) {
    plan_cache_.clear();
    cache_gen_ = rt_.hbm_cache_gen();
  }
  CacheKey ck{q_addr, k_addr, v_addr, g_addr, beta_addr,
              init_st_addr, final_st_addr, out_addr, eff_snap_addr, T,
              (has_init ? 1u : 0u) | (state_is_bf16 ? 2u : 0u) |
                  (sram4 ? 4u : 0u) | (scan4 ? 8u : 0u),
              eff_snap};
  auto it = plan_cache_.find(ck);
  if (it != plan_cache_.end()) {
    stats.cache_hit = true;
    stats.num_waves = static_cast<uint32_t>(it->second.waves.size());
    auto t1 = Clock::now();
    stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    if (sink) {
      sink->push_cached_chain(it->second.wave_ptrs);
    } else {
      rt_.run_chain(it->second.wave_ptrs);
    }
    auto t2 = Clock::now();
    stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
    stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
    return stats;
  }

  const uint32_t kChunksPerSuper = sram4 ? 12u : 24u;
  const uint32_t kSlotMax = sram4 ? 4u : 8u;
  const uint64_t est_waves = (num_chunks + kChunksPerSuper - 1u) / kChunksPerSuper + 1u;
  const uint64_t cache_headroom = std::max<uint64_t>(3ull * MiB, est_waves * 256ull * 1024ull);
  const bool evicted = sink ? sink->ensure_cache_headroom_safe(cache_headroom)
                            : rt_.ensure_hbm_cache_headroom(cache_headroom);
  if (evicted) {
    plan_cache_.clear();
    cache_gen_ = rt_.hbm_cache_gen();
  }

  // HBM Data Scratch: 2 x 16 MiB = 32 MiB (sram4) or 2 x 56 MiB = 112 MiB (nw=8):
  const uint64_t hbm_slot_bytes = (sram4 ? 16ull : 56ull) * MiB;
  const uint64_t hbm_base = rt_.ensure_data_scratch_hbm(2ull * hbm_slot_bytes);

  // SRAM:
  //   sram4=0, scan4=0: 5.0 MiB state + 1.88 MiB pre_gb + 2 x 18.0 MiB = 42.88 MiB <= 47.998 MiB
  //   sram4=0, scan4=1: 10.0 MiB state+RS4+V1 + 1.88 MiB pre_gb + 2 x 18.0 MiB = 47.88 MiB <= 47.998 MiB
  //   sram4=1, scan4=0: 5.0 MiB state + 0.94 MiB pre_gb + 2 x 21.0 MiB = 47.94 MiB <= 47.998 MiB
  SramArena& sram = rt_.sram();
  sram.reset_scratch();
  const uint32_t super_cap = std::min(num_chunks, kChunksPerSuper);
  const uint64_t sram_slot_bytes = (sram4 ? 21ull : 18ull) * MiB;
  const uint64_t rs_bytes = scan4 ? (4ull * MiB) : (1ull * MiB);
  const uint64_t tree_v1_bytes = scan4 ? (2ull * MiB) : 0ull;
  const uint64_t needed_sram =
      4ull * MiB + rs_bytes + tree_v1_bytes +
      5ull * align256(uint64_t(super_cap) * HV * 128u * 4ull) +
      align256(uint64_t(super_cap) * HV * 4ull) +
      2ull * sram_slot_bytes;
  if (sram.scratch_free() < needed_sram) {
    throw std::runtime_error("DirectSramGdnPrefill: insufficient free SRAM scratch");
  }
  const uint64_t s_st_f32   = sram.alloc(2ull * MiB, 256);
  const uint64_t s_st_bf[2] = {sram.alloc(1ull * MiB, 256), sram.alloc(1ull * MiB, 256)};
  const uint64_t s_RS       = sram.alloc(rs_bytes, 256);
  const uint64_t s_tree_v1  = scan4 ? sram.alloc(tree_v1_bytes, 256) : 0ull;

  const uint64_t s_g_cs_all  = sram.alloc(uint64_t(super_cap) * HV * 128u * 4ull, 256);
  const uint64_t s_beta_all  = sram.alloc(uint64_t(super_cap) * HV * 128u * 4ull, 256);
  const uint64_t s_exp_g_T   = sram.alloc(uint64_t(super_cap) * 128u * HV * 4ull, 256);
  const uint64_t s_exp_dec_T = sram.alloc(uint64_t(super_cap) * 128u * HV * 4ull, 256);
  const uint64_t s_beta_T    = sram.alloc(uint64_t(super_cap) * 128u * HV * 4ull, 256);
  const uint64_t s_alpha_all = sram.alloc(uint64_t(super_cap) * HV * 4ull, 256);

  const uint64_t s_slot0_base = sram.alloc(sram_slot_bytes, 256);
  const uint64_t s_slot1_base = sram.alloc(sram_slot_bytes, 256);
  const SlotAddrs slots[2] = {
      make_slot(s_slot0_base, hbm_base, sram4),
      make_slot(s_slot1_base, hbm_base + hbm_slot_bytes, sram4),
  };
  const bool h234_l0cd = !sram4;

  const uint64_t kChunk128Bytes = uint64_t(HV) * 128u * 128u * 2ull;  // 1.0M

  CachedPlan cp;
  std::vector<DirectPlan*> mut_ptrs;
  uint32_t cur_st_slot = 0;

  for (uint32_t super_base = 0; super_base < num_chunks; super_base += kChunksPerSuper) {
    uint32_t super_end = std::min(num_chunks, super_base + kChunksPerSuper);
    uint32_t super_n = super_end - super_base;

    // Partition [super_base, super_end) into power-of-2 slots <= 8 (at most 3 slots if super_n <= 24,
    // except e.g. 23 = 8+8+4+2+1 -> chunk into groups of at most 3 slots per DirectPlan wave!).
    struct Grp { uint32_t c0; uint32_t nw; int li; };
    std::vector<Grp> grps;
    for (uint32_t c = super_base; c < super_end;) {
      uint32_t rem = super_end - c;
      uint32_t nw = kSlotMax;
      while (nw > rem) nw >>= 1;
      grps.push_back({c, nw, log2_pow2(nw)});
      c += nw;
    }

    enum class OpKind : uint8_t { SINGLE = 0, TREE_L1 = 1, TREE_L2 = 2, SCAN4 = 3 };
    struct MicroOp {
      OpKind kind = OpKind::SINGLE;
      uint8_t s = 0;       // local chunk offset (0..7) for SINGLE/SCAN4, or grp0_base for TREE
      uint8_t n_grp4 = 0;  // 1 or 2 for TREE_L1/TREE_L2
    };
    auto build_slot_ops = [&](const Grp& gr) -> std::vector<MicroOp> {
      std::vector<MicroOp> ops;
      if (!scan4 || gr.nw < 4u) {
        ops.reserve(gr.nw);
        for (uint32_t s = 0; s < gr.nw; ++s) {
          ops.push_back({OpKind::SINGLE, static_cast<uint8_t>(s), 0});
        }
        return ops;
      }
      const uint32_t n4 = gr.nw >> 2;
      bool use4[2] = {false, false};
      uint8_t n_tree = 0;
      uint8_t first_base = 0;
      for (uint32_t m = 0; m < n4; ++m) {
        const uint32_t gc = gr.c0 + (m << 2);
        if (!(eff_snap > gc && eff_snap < gc + 4u)) {
          use4[m] = true;
          if (n_tree == 0) first_base = static_cast<uint8_t>(m << 2);
          ++n_tree;
        }
      }
      if (n_tree > 0) {
        ops.push_back({OpKind::TREE_L1, first_base, n_tree});
        ops.push_back({OpKind::TREE_L2, first_base, n_tree});
      }
      for (uint32_t m = 0; m < n4; ++m) {
        const uint32_t s0 = m << 2;
        if (use4[m]) {
          ops.push_back({OpKind::SCAN4, static_cast<uint8_t>(s0), 1});
        } else {
          for (uint32_t j = 0; j < 4u; ++j) {
            ops.push_back({OpKind::SINGLE, static_cast<uint8_t>(s0 + j), 0});
          }
        }
      }
      return ops;
    };

    for (size_t wi = 0; wi < grps.size();) {
      uint32_t G = static_cast<uint32_t>(std::min<size_t>(3, grps.size() - wi));
      // Full kSlotMax + kSlotMax + kSlotMax super-waves run the 3-slot streaming pipeline
      // (strictly monotonic TPC<->MME FENCE3 ordering for both 8-op and 4-op Slot 1),
      // while tail waves or unaligned interior-snap Slot 1 waves fall back to G in {1, 2}.
      if (G == 3u) {
        const size_t n1_ops = build_slot_ops(grps[wi + 1]).size();
        if (grps[wi + 0].nw < kSlotMax || grps[wi + 1].nw < kSlotMax ||
            grps[wi + 2].nw < kSlotMax || (n1_ops != 4u && n1_ops != 8u)) {
          G = 2u;
        }
      }
      const bool is_first_wave = (super_base == 0 && wi == 0);
      const bool is_last_wave = (super_end == num_chunks && wi + G == grps.size());
      const bool need_pre_gb = (wi == 0);

      auto wp = std::make_unique<DirectPlan>(rt_, "gdn_v10_stream_pp_wave");
      DirectPlan& plan = *wp;

      SyncToken tk_init{};
      if (is_first_wave) {
        TpcKernelLaunch l_init;
        l_init.kernel_addr = k_state_io_;
        l_init.tensors = {
            {has_init ? init_st_addr : final_st_addr,
             state_is_bf16 ? TpcDtype::BF16 : TpcDtype::FP32,
             {128, 128, HV, 1, 1}, {}, 3},
            {s_st_f32, TpcDtype::FP32, {128, 128, HV, 1, 1}, {}, 3},
            {s_st_bf[cur_st_slot], TpcDtype::BF16, {128, 128, HV, 1, 1}, {}, 3},
        };
        l_init.srfs = {has_init ? (state_is_bf16 ? 3u : 1u) : 0u};
        l_init.grid_size = {HV * 128u, 1, 1, 1, 1};
        l_init.num_cores = 24;
        l_init.split_dim = 0;
        l_init.tpc_cmd_flags = 0x0Fu;
        tk_init = plan.add_tpc_grid(l_init);
      }

      SyncToken tk_pre = tk_init;
      if (need_pre_gb) {
        TpcKernelLaunch l_gb;
        l_gb.kernel_addr = k_pre_gb_;
        l_gb.tensors = {
            {g_addr, TpcDtype::FP32, {HV, T, 1, 1, 1}, {}, 2, 0, true},
            {beta_addr, TpcDtype::FP32, {HV, T, 1, 1, 1}, {}, 2, 0, true},
            {s_g_cs_all, TpcDtype::FP32, {128, HV, super_n, 1, 1}, {}, 3},
            {s_beta_all, TpcDtype::FP32, {128, HV, super_n, 1, 1}, {}, 3},
            {s_exp_g_T, TpcDtype::FP32, {HV, 128, super_n, 1, 1}, {}, 3},
            {s_exp_dec_T, TpcDtype::FP32, {HV, 128, super_n, 1, 1}, {}, 3},
            {s_beta_T, TpcDtype::FP32, {HV, 128, super_n, 1, 1}, {}, 3},
            {s_alpha_all, TpcDtype::FP32, {HV, super_n, 1, 1, 1}, {}, 2},
        };
        l_gb.srfs = {T, super_base, super_n};
        l_gb.grid_size = {super_n, 1, 1, 1, 1};
        l_gb.num_cores = 24;
        l_gb.split_dim = 0;
        l_gb.small_vlm = false;
        l_gb.tpc_cmd_flags = is_first_wave ? 0x0Eu : 0x0Fu;
        std::vector<SyncToken> gb_w;
        // When super_n == 24 (all 24 TPC cores run l_gb), each core's QMAN completes l_init
        // before incrementing tk_pre -> 0 extra monitors needed! Only fence when super_n < 24.
        if (tk_init.valid() && super_n < 24u) gb_w.push_back(tk_init);
        tk_pre = plan.add_tpc_grid(l_gb, gb_w);
      }

      // Per-slot helpers (g in [0, G), physical bank p = g & 1):
      auto grp_of = [&](uint32_t g) -> const Grp& { return grps[wi + g]; };
      auto bank_of = [&](uint32_t g) -> const SlotAddrs& { return slots[g & 1u]; };

      auto emit_load_norm = [&](uint32_t g, const std::vector<SyncToken>& waits, uint32_t flags) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        TpcKernelLaunch l;
        l.kernel_addr = k_load_norm_;
        l.tensors = {
            {q_addr, TpcDtype::BF16, {128, Hk, T, 1, 1}, {}, 3, 0, true},
            {k_addr, TpcDtype::BF16, {128, Hk, T, 1, 1}, {}, 3, 0, true},
            {v_addr, TpcDtype::BF16, {128, HV, T, 1, 1}, {}, 3, 0, true},
            {s_exp_g_T, TpcDtype::FP32, {HV, 128, super_n, 1, 1}, {}, 3},
            {s_exp_dec_T, TpcDtype::FP32, {HV, 128, super_n, 1, 1}, {}, 3},
            {s_beta_T, TpcDtype::FP32, {HV, 128, super_n, 1, 1}, {}, 3},
            {a.s_qk_in, TpcDtype::BF16, {128, 256, gr.nw * Hk, 1, 1}, {}, 3},
            {a.s_k_only, TpcDtype::BF16, {128, 128, gr.nw * Hk, 1, 1}, {}, 3},
            {a.h_rhs_uw0, TpcDtype::BF16, {256, 64, gr.nw * HV, 1, 1}, {}, 3, 0, h234_l0cd},
            {a.h_rhs_uw1, TpcDtype::BF16, {256, 64, gr.nw * HV, 1, 1}, {}, 3, 0, h234_l0cd},
            {a.h_q_exp, TpcDtype::BF16, {128, 128, gr.nw * HV, 1, 1}, {}, 3, 0, true},
            {a.h_k_dec, TpcDtype::BF16, {128, 128, gr.nw * HV, 1, 1}, {}, 3, 0, true},
        };
        l.srfs = {T, gr.c0 * 128u, gr.c0 - super_base, gr.nw, f2u(q_scale), gqa_rep};
        l.grid_size = {gr.nw * Hk * 8u, 1, 1, 1, 1};
        l.num_cores = 24;
        l.split_dim = 0;
        l.tpc_cmd_flags = flags;
        return plan.add_tpc_grid(l, waits);
      };

      auto emit_qk = [&](uint32_t g, SyncToken tk_ln) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        return plan.add_mme_gemm_batch_progs(
            {{p_qk_[gr.li], a.s_qk_in, a.s_k_only, a.h_kk_qk, 0}}, {tk_ln});
      };

      auto emit_wy_inv16 = [&](uint32_t g, SyncToken tk_qk) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        TpcKernelLaunch l;
        l.kernel_addr = k_wy_inv16_a_;
        l.tensors = {
            {a.h_kk_qk, TpcDtype::BF16, {128, 256, gr.nw * Hk, 1, 1}, {}, 3, 0, h234_l0cd},
            {s_g_cs_all, TpcDtype::FP32, {128, HV, super_n, 1, 1}, {}, 3},
            {s_beta_all, TpcDtype::FP32, {128, HV, super_n, 1, 1}, {}, 3},
            {a.s_X16, TpcDtype::BF16, {128, 32, gr.nw * 64u, 1, 1}, {}, 3},
            {a.s_E_neg, TpcDtype::BF16, {128, 32, gr.nw * 64u, 1, 1}, {}, 3},
            {a.s_L10, TpcDtype::BF16, {128, 32, gr.nw * HV, 1, 1}, {}, 3},
            {a.h_A_mat, TpcDtype::BF16, {128, 128, gr.nw * HV, 1, 1}, {}, 3, 0, true},
        };
        l.srfs = {gr.c0 - super_base, gr.nw, f2u(q_scale), gqa_rep};
        l.grid_size = {gr.nw * 64u, 1, 1, 1, 1};
        l.num_cores = 24;
        l.split_dim = 0;
        l.tpc_cmd_flags = 0x0Eu;
        return plan.add_tpc_grid(l, {tk_qk});
      };

      auto emit_Y_Y2 = [&](uint32_t g, SyncToken tk_inv) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        SyncToken tk_Y = plan.add_mme_gemm_batch_progs(
            {{p_inv64_[gr.li], a.s_X16, a.s_E_neg, a.s_Y, 0}}, {tk_inv});
        return plan.add_mme_gemm_batch_progs(
            {{p_inv64_[gr.li], a.s_Y, a.s_Y, a.s_Y2, 0}}, {tk_Y});
      };

      auto emit_diag1 = [&](uint32_t g, SyncToken tk_Y2) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        TpcKernelLaunch l;
        l.kernel_addr = k_diag1_poke_;
        l.tensors = {
            {a.s_Y, TpcDtype::BF16, {128, 32, gr.nw * 64u, 1, 1}, {}, 3},
            {a.s_Y2, TpcDtype::BF16, {128, 32, gr.nw * 64u, 1, 1}, {}, 3},
        };
        l.srfs = {gr.nw * 64u};
        l.grid_size = {gr.nw * 64u * 32u, 1, 1, 1, 1};
        l.num_cores = 24;
        l.split_dim = 0;
        l.tpc_cmd_flags = 0x0Eu;
        return plan.add_tpc_grid(l, {tk_Y2});
      };

      auto emit_T_i64 = [&](uint32_t g, SyncToken tk_d1) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        SyncToken tk_T = plan.add_mme_gemm_batch_progs(
            {{p_inv64_[gr.li], a.s_Y2, a.s_Y, a.s_T64, 0}}, {tk_d1});
        return plan.add_mme_gemm_batch_progs(
            {{p_inv64_[gr.li], a.s_T64, a.s_X16, a.s_inv01, 0}}, {tk_T});
      };

      auto emit_uw0 = [&](uint32_t g, SyncToken tk_i64) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        // i64 (batch=nw*64) -> uw0 (batch=nw*32): MME1 reads MME0's inv0 output -> MUST fence!
        return plan.add_mme_gemm_batch_progs(
            {{p_wy64_[gr.li], a.s_inv01, a.h_rhs_uw0, a.h_uw0, 0}}, {tk_i64});
      };

      auto emit_sub1 = [&](uint32_t g, SyncToken tk_uw0) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        return plan.add_mme_gemm_batch_progs(
            {{p_wy64_[gr.li], a.s_L10, a.h_uw0, a.h_sub1, 0}}, {tk_uw0});
      };

      auto emit_sub_rhs1 = [&](uint32_t g, SyncToken tk_sub1) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        TpcKernelLaunch l;
        l.kernel_addr = k_sub_bf16_;
        l.tensors = {
            {a.h_rhs_uw1, TpcDtype::BF16, {256, 64, gr.nw * HV, 1, 1}, {}, 3, 0, h234_l0cd},
            {a.h_sub1, TpcDtype::BF16, {256, 64, gr.nw * HV, 1, 1}, {}, 3, 0, h234_l0cd},
            {a.h_rhs_uw1, TpcDtype::BF16, {256, 64, gr.nw * HV, 1, 1}, {}, 3, 0, h234_l0cd},
        };
        l.srfs = {256u, 6u, gr.nw * HV};
        l.grid_size = {gr.nw * HV * 64u, 1, 1, 1, 1};
        l.num_cores = 24;
        l.split_dim = 0;
        l.tpc_cmd_flags = 0x0Eu;
        return plan.add_tpc_grid(l, {tk_sub1});
      };

      auto emit_uw1 = [&](uint32_t g, SyncToken tk_s1) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        const uint64_t s_inv1 = a.s_inv01 + uint64_t(gr.nw) * HV * 64u * 64u * 2ull;
        return plan.add_mme_gemm_batch_progs(
            {{p_wy64_[gr.li], s_inv1, a.h_rhs_uw1, a.h_uw1, 0}}, {tk_s1});
      };

      auto emit_pack_uw = [&](uint32_t g, SyncToken tk_uw1) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        TpcKernelLaunch l;
        l.kernel_addr = k_pack_uw_;
        l.tensors = {
            {a.h_uw0, TpcDtype::BF16, {256, 64, gr.nw * HV, 1, 1}, {}, 3, 0, h234_l0cd},
            {a.h_uw1, TpcDtype::BF16, {256, 64, gr.nw * HV, 1, 1}, {}, 3, 0, true},
            {a.h_u_full, TpcDtype::BF16, {128, 128, gr.nw * HV, 1, 1}, {}, 3, 0, h234_l0cd},
            {a.h_w_full, TpcDtype::BF16, {128, 128, gr.nw * HV, 1, 1}, {}, 3, 0, h234_l0cd},
        };
        l.srfs = {gr.nw * HV};
        l.grid_size = {gr.nw * HV * 64u, 1, 1, 1, 1};
        l.num_cores = 24;
        l.split_dim = 0;
        l.tpc_cmd_flags = 0x0Eu;
        return plan.add_tpc_grid(l, {tk_uw1});
      };

      auto emit_Aw = [&](uint32_t g, SyncToken tk_pk) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        return plan.add_mme_gemm_batch_progs(
            {{p_sq_nn_[gr.li], a.h_A_mat, a.h_w_full, a.h_Aw, 0}}, {tk_pk});
      };
      auto emit_core = [&](uint32_t g) -> void {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        (void)plan.add_mme_gemm_batch_progs(
            {{p_sq_nn_[gr.li], a.h_A_mat, a.h_u_full, a.h_core, 0}}, {});
      };
      auto emit_Nt = [&](uint32_t g) -> void {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        (void)plan.add_mme_gemm_batch_progs(
            {{p_sq_tn_[gr.li], a.h_u_full, a.h_k_dec, a.s_N_t, 0}}, {});
      };
      auto emit_Rt = [&](uint32_t g) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        return plan.add_mme_gemm_batch_progs(
            {{p_sq_tn_[gr.li], a.h_w_full, a.h_k_dec, a.s_R_t, 0}}, {});
      };

      auto emit_ch = [&](uint32_t g, SyncToken tk_Aw) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        TpcKernelLaunch l;
        l.kernel_addr = k_sub_bf16_;
        l.tensors = {
            {a.h_q_exp, TpcDtype::BF16, {128, 128, gr.nw * HV, 1, 1}, {}, 3, 0, true},
            {a.h_Aw, TpcDtype::BF16, {128, 128, gr.nw * HV, 1, 1}, {}, 3, 0, true},
            {a.h_q_exp, TpcDtype::BF16, {128, 128, gr.nw * HV, 1, 1}, {}, 3, 0, true},
        };
        l.srfs = {128u, 7u, gr.nw * HV};
        l.grid_size = {gr.nw * HV * 128u, 1, 1, 1, 1};
        l.num_cores = 24;
        l.split_dim = 0;
        l.tpc_cmd_flags = 0x0Eu;
        return plan.add_tpc_grid(l, {tk_Aw});
      };

      // Phase 2 (and optional 2-level Associative Scan4 Binary-Tree) micro-step helpers
      // (ZERO EDMA & ZERO HBM! Tree U/V + RS4 + S_prev save all stay inside 10 TB/s SRAM!):
      SyncToken tk_prev_su{};
      SyncToken tk_snap_wave{};
      std::vector<MicroOp> slot_ops[3];
      for (uint32_t g = 0; g < G; ++g) {
        slot_ops[g] = build_slot_ops(grp_of(g));
      }

      auto emit_snap_io = [&]() {
        TpcKernelLaunch l_snap;
        l_snap.kernel_addr = k_state_io_;
        l_snap.tensors = {
            {eff_snap_addr, state_is_bf16 ? TpcDtype::BF16 : TpcDtype::FP32,
             {128, 128, HV, 1, 1}, {}, 3},
            {s_st_f32, TpcDtype::FP32, {128, 128, HV, 1, 1}, {}, 3},
            {s_st_bf[cur_st_slot], TpcDtype::BF16, {128, 128, HV, 1, 1}, {}, 3},
        };
        l_snap.srfs = {state_is_bf16 ? 4u : 2u};
        l_snap.grid_size = {HV * 128u, 1, 1, 1, 1};
        l_snap.num_cores = 24;
        l_snap.split_dim = 0;
        l_snap.tpc_cmd_flags = 0x0Eu;
        tk_snap_wave = plan.add_tpc_grid(l_snap, {});
      };

      auto emit_op_mme = [&](uint32_t g, uint32_t k, bool wait_prev,
                             SyncToken tk_rt_wait = SyncToken{}) -> SyncToken {
        const SlotAddrs& a = bank_of(g);
        const MicroOp& op = slot_ops[g][k];
        std::vector<SyncToken> w;
        if (tk_rt_wait.valid()) w.push_back(tk_rt_wait);      // MME -> MME FENCE2 (cross-engine Rt->op0!)
        if (wait_prev && tk_prev_su.valid()) {
          w.push_back(tk_prev_su);                            // TPC -> MME FENCE3
        }
        if (op.kind == OpKind::SINGLE) {
          const uint64_t rt_s = a.s_R_t + uint64_t(op.s) * kChunk128Bytes;
          return plan.add_mme_gemm_batch_progs(
              {{p_sq_nn_[0], s_st_bf[cur_st_slot], rt_s, s_RS, 0}}, w);
        }
        if (op.kind == OpKind::SCAN4) {
          std::vector<DirectPlan::MmeGemmProgItem> items;
          items.reserve(4);
          for (uint32_t j = 0; j < 4u; ++j) {
            items.push_back({p_sq_nn_[0], s_st_bf[cur_st_slot],
                             a.s_R_t + uint64_t(uint32_t(op.s) + j) * kChunk128Bytes,
                             s_RS + uint64_t(j) * kChunk128Bytes, 0});
          }
          return plan.add_mme_gemm_batch_progs(items, w);
        }
        // TREE_L1 or TREE_L2:
        const bool is_l2 = (op.kind == OpKind::TREE_L2);
        std::vector<DirectPlan::MmeGemmProgItem> items;
        items.reserve(uint32_t(op.n_grp4) * 4u);
        for (uint32_t gi = 0; gi < uint32_t(op.n_grp4); ++gi) {
          const uint32_t base_s = uint32_t(op.s) + (gi << 2);
          const uint32_t sA0 = is_l2 ? (base_s + 1u) : (base_s + 0u);
          const uint32_t sB0 = is_l2 ? (base_s + 2u) : (base_s + 1u);
          const uint32_t sA1 = is_l2 ? (base_s + 1u) : (base_s + 2u);
          const uint32_t sB1 = base_s + 3u;
          const uint64_t u0 = s_RS + uint64_t(2u * gi + 0u) * kChunk128Bytes;
          const uint64_t u1 = s_RS + uint64_t(2u * gi + 1u) * kChunk128Bytes;
          const uint64_t vb = (gi == 0u) ? a.s_L10 : s_tree_v1;
          const uint64_t v0 = vb + 0ull * kChunk128Bytes;
          const uint64_t v1 = vb + 1ull * kChunk128Bytes;
          items.push_back({p_sq_nn_[0], a.s_R_t + uint64_t(sA0) * kChunk128Bytes,
                           a.s_R_t + uint64_t(sB0) * kChunk128Bytes, u0, 0});
          items.push_back({p_sq_nn_[0], a.s_N_t + uint64_t(sA0) * kChunk128Bytes,
                           a.s_R_t + uint64_t(sB0) * kChunk128Bytes, v0, 0});
          items.push_back({p_sq_nn_[0], a.s_R_t + uint64_t(sA1) * kChunk128Bytes,
                           a.s_R_t + uint64_t(sB1) * kChunk128Bytes, u1, 0});
          items.push_back({p_sq_nn_[0], a.s_N_t + uint64_t(sA1) * kChunk128Bytes,
                           a.s_R_t + uint64_t(sB1) * kChunk128Bytes, v1, 0});
        }
        return plan.add_mme_gemm_batch_progs(items, w);
      };

      auto emit_op_tpc = [&](uint32_t g, uint32_t k, SyncToken tk_sr) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        const MicroOp& op = slot_ops[g][k];
        if (op.kind == OpKind::SINGLE) {
          const uint32_t s = op.s;
          const uint32_t nxt = cur_st_slot ^ 1u;
          const uint64_t nt_s = a.s_N_t + uint64_t(s) * kChunk128Bytes;
          const uint64_t rt_s = a.s_R_t + uint64_t(s) * kChunk128Bytes;
          TpcKernelLaunch l_su;
          l_su.kernel_addr = k_state_upd_rn_;
          l_su.tensors = {
              {s_st_f32, TpcDtype::FP32, {128, 128, HV, 1, 1}, {}, 3},
              {s_st_bf[nxt], TpcDtype::BF16, {128, 128, HV, 1, 1}, {}, 3},
              {rt_s, TpcDtype::BF16, {128, 128, HV, 1, 1}, {}, 3},
              {s_RS, TpcDtype::BF16, {128, 128, HV, 1, 1}, {}, 3},
              {nt_s, TpcDtype::BF16, {128, 128, HV, 1, 1}, {}, 3},
              {s_alpha_all, TpcDtype::FP32, {HV, super_n, 1, 1, 1}, {}, 2},
          };
          l_su.srfs = {(gr.c0 + s) - super_base};
          l_su.grid_size = {HV * 128u, 1, 1, 1, 1};
          l_su.num_cores = 24;
          l_su.split_dim = 0;
          l_su.tpc_cmd_flags = 0x0Eu;
          tk_prev_su = plan.add_tpc_grid(l_su, {tk_sr});
          cur_st_slot = nxt;
          if (eff_snap > 0u && (gr.c0 + s + 1u) == eff_snap) {
            emit_snap_io();
          }
          return tk_prev_su;
        }
        if (op.kind == OpKind::SCAN4) {
          const uint32_t s = op.s;
          const uint32_t nxt = cur_st_slot ^ 1u;
          const uint64_t nt_s = a.s_N_t + uint64_t(s) * kChunk128Bytes;
          const uint64_t rt_s = a.s_R_t + uint64_t(s) * kChunk128Bytes;
          TpcKernelLaunch l_s4;
          l_s4.kernel_addr = k_state_upd_scan4_;
          l_s4.tensors = {
              {s_st_f32, TpcDtype::FP32, {128, 128, HV, 1, 1}, {}, 3},
              {s_st_bf[nxt], TpcDtype::BF16, {128, 128, HV, 1, 1}, {}, 3},
              {rt_s, TpcDtype::BF16, {128, 128, HV, 4, 1}, {}, 4},
              {s_RS, TpcDtype::BF16, {128, 128, HV, 4, 1}, {}, 4},
              {nt_s, TpcDtype::BF16, {128, 128, HV, 4, 1}, {}, 4},
              {s_alpha_all, TpcDtype::FP32, {HV, super_n, 1, 1, 1}, {}, 2},
          };
          l_s4.srfs = {(gr.c0 + s) - super_base};
          l_s4.grid_size = {HV * 128u, 1, 1, 1, 1};
          l_s4.num_cores = 24;
          l_s4.split_dim = 0;
          l_s4.tpc_cmd_flags = 0x0Eu;
          tk_prev_su = plan.add_tpc_grid(l_s4, {tk_sr});
          cur_st_slot = nxt;
          if (eff_snap > 0u && (gr.c0 + s + 4u) == eff_snap) {
            emit_snap_io();
          }
          return tk_prev_su;
        }
        // TREE_L1 or TREE_L2:
        const uint32_t level = (op.kind == OpKind::TREE_L2) ? 2u : 1u;
        TpcKernelLaunch l_tr;
        l_tr.kernel_addr = k_tree_upd_;
        l_tr.tensors = {
            {a.s_R_t, TpcDtype::BF16, {128, 128, HV, gr.nw, 1}, {}, 4},
            {a.s_N_t, TpcDtype::BF16, {128, 128, HV, gr.nw, 1}, {}, 4},
            {s_RS, TpcDtype::BF16, {128, 128, HV, 4, 1}, {}, 4},
            {a.s_L10, TpcDtype::BF16, {128, 128, HV, 2, 1}, {}, 4},
            {s_tree_v1, TpcDtype::BF16, {128, 128, HV, 2, 1}, {}, 4},
            {s_alpha_all, TpcDtype::FP32, {HV, super_n, 1, 1, 1}, {}, 2},
        };
        l_tr.srfs = {level, uint32_t(op.n_grp4), uint32_t(op.s), gr.c0 - super_base};
        l_tr.grid_size = {uint32_t(op.n_grp4) * HV * 128u, 1, 1, 1, 1};
        l_tr.num_cores = 24;
        l_tr.split_dim = 0;
        l_tr.tpc_cmd_flags = 0x0Eu;
        tk_prev_su = plan.add_tpc_grid(l_tr, {tk_sr});
        return tk_prev_su;
      };

      auto emit_out_inter = [&](uint32_t g, const std::vector<SyncToken>& waits) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        // Reads [S_0..S_{nw-1}] directly from 10 TB/s SRAM a.s_R_t (0 HBM h_S_saved traffic!)
        return plan.add_mme_gemm_batch_progs(
            {{p_sq_nt_[gr.li], a.h_q_exp, a.s_R_t, a.h_out_inter, 0}}, waits);
      };

      auto emit_out_sum = [&](uint32_t g, SyncToken tk_oi) -> SyncToken {
        const Grp& gr = grp_of(g);
        const SlotAddrs& a = bank_of(g);
        TpcKernelLaunch l;
        l.kernel_addr = k_out_sum_;
        l.tensors = {
            {a.h_core, TpcDtype::BF16, {128, 128, gr.nw * HV, 1, 1}, {}, 3, 0, h234_l0cd},
            {a.h_out_inter, TpcDtype::BF16, {128, 128, gr.nw * HV, 1, 1}, {}, 3, 0, h234_l0cd},
            {out_addr, TpcDtype::BF16, {128, HV, T, 1, 1}, {}, 3, 0, true},
        };
        l.srfs = {T, gr.c0 * 128u, gr.nw};
        l.grid_size = {gr.nw * 128u, 1, 1, 1, 1};
        l.num_cores = 24;
        l.split_dim = 0;
        l.tpc_cmd_flags = 0x0Eu;
        return plan.add_tpc_grid(l, {tk_oi});
      };

      const uint32_t f_ln0 = (!is_first_wave && !need_pre_gb) ? 0x0Fu : 0x0Eu;
      std::vector<SyncToken> ln0_w;
      if (tk_pre.valid()) ln0_w.push_back(tk_pre);
      SyncToken tk_last{};

      if (G == 1u) {
        // Single-slot wave (e.g. T <= 1024 or final lone tail slot):
        SyncToken tk_ln0   = emit_load_norm(0, ln0_w, f_ln0);
        SyncToken tk_qk0   = emit_qk(0, tk_ln0);
        SyncToken tk_inv0  = emit_wy_inv16(0, tk_qk0);
        SyncToken tk_Y2_0  = emit_Y_Y2(0, tk_inv0);
        SyncToken tk_d1_0  = emit_diag1(0, tk_Y2_0);
        SyncToken tk_i64_0 = emit_T_i64(0, tk_d1_0);
        SyncToken tk_uw0_0 = emit_uw0(0, tk_i64_0);
        SyncToken tk_sub10 = emit_sub1(0, tk_uw0_0);
        SyncToken tk_s1_0  = emit_sub_rhs1(0, tk_sub10);
        SyncToken tk_uw1_0 = emit_uw1(0, tk_s1_0);
        SyncToken tk_pk0   = emit_pack_uw(0, tk_uw1_0);
        SyncToken tk_Aw0   = emit_Aw(0, tk_pk0);
        emit_core(0);
        emit_Nt(0);
        SyncToken tk_Rt0   = emit_Rt(0);
        SyncToken tk_ch0 = emit_ch(0, tk_Aw0);
        (void)tk_ch0;
        const uint32_t n0_ops = static_cast<uint32_t>(slot_ops[0].size());
        for (uint32_t k = 0; k < n0_ops; ++k) {
          SyncToken tk_sr = emit_op_mme(0, k, k > 0, (k == 0u) ? tk_Rt0 : SyncToken{});
          (void)emit_op_tpc(0, k, tk_sr);
        }
        SyncToken tk_oi0 = emit_out_inter(0, {tk_prev_su});
        tk_last = emit_out_sum(0, tk_oi0);
      } else {
        // G in {2, 3}: Schedule B — Interleaved P1(0)||P1(1) -> Immediate P2+3(0) || ops(1) ->
        //              [if G==3: Full Streaming P1(2) || P2+3(1)] -> Epilogue P2+3(G-1)!
        // Stage 1: Interleaved P1(0) || P1(1) up to Rt(0) + pk(1) (0 prologue penalty!)
        SyncToken tk_ln0   = emit_load_norm(0, ln0_w, f_ln0);
        SyncToken tk_qk0   = emit_qk(0, tk_ln0);
        SyncToken tk_ln1   = emit_load_norm(1, {}, 0x0Eu);      // || qk(0)

        SyncToken tk_qk1   = emit_qk(1, tk_ln1);
        SyncToken tk_inv0  = emit_wy_inv16(0, tk_qk0);          // || qk(1)

        SyncToken tk_Y2_0  = emit_Y_Y2(0, tk_inv0);
        SyncToken tk_inv1  = emit_wy_inv16(1, tk_qk1);          // || Y/Y2(0)

        SyncToken tk_Y2_1  = emit_Y_Y2(1, tk_inv1);
        SyncToken tk_d1_0  = emit_diag1(0, tk_Y2_0);            // || Y/Y2(1)

        SyncToken tk_i64_0 = emit_T_i64(0, tk_d1_0);
        SyncToken tk_uw0_0 = emit_uw0(0, tk_i64_0);
        SyncToken tk_sub10 = emit_sub1(0, tk_uw0_0);
        SyncToken tk_d1_1  = emit_diag1(1, tk_Y2_1);            // || T/i64/uw0/sub1(0)

        SyncToken tk_i64_1 = emit_T_i64(1, tk_d1_1);
        SyncToken tk_uw0_1 = emit_uw0(1, tk_i64_1);
        SyncToken tk_sub11 = emit_sub1(1, tk_uw0_1);
        SyncToken tk_s1_0  = emit_sub_rhs1(0, tk_sub10);        // || T/i64/uw0/sub1(1)

        SyncToken tk_uw1_0 = emit_uw1(0, tk_s1_0);
        SyncToken tk_s1_1  = emit_sub_rhs1(1, tk_sub11);        // || uw1(0)

        SyncToken tk_uw1_1 = emit_uw1(1, tk_s1_1);
        SyncToken tk_pk0   = emit_pack_uw(0, tk_uw1_0);         // || uw1(1)

        SyncToken tk_Aw0   = emit_Aw(0, tk_pk0);
        emit_core(0);
        emit_Nt(0);
        SyncToken tk_Rt0   = emit_Rt(0);
        SyncToken tk_pk1   = emit_pack_uw(1, tk_uw1_1);         // || Aw/core/Nt/Rt(0)

        // Stage 2: Start Tree+P2(0) IMMEDIATELY overlapping ch(0) + Aw/core/Nt/Rt(1) + ch(1)!
        const uint32_t n0_ops = static_cast<uint32_t>(slot_ops[0].size());
        // k=0: op_mme(0,0) waits tk_Rt0 (cross-MME fence!) || ch(0) on TPC (waits Aw(0))!
        SyncToken tk_sr00{};
        if (0u < n0_ops) tk_sr00 = emit_op_mme(0, 0, /*wait_prev=*/false, tk_Rt0);
        (void)emit_ch(0, tk_Aw0);

        SyncToken tk_Aw1 = emit_Aw(1, tk_pk1);                  // MME || op_tpc(0,0)!
        if (0u < n0_ops) (void)emit_op_tpc(0, 0, tk_sr00);

        SyncToken tk_sr01{};
        if (1u < n0_ops) tk_sr01 = emit_op_mme(0, 1, /*wait_prev=*/true);
        (void)emit_ch(1, tk_Aw1);                               // TPC || op_mme(0,1) + core(1)!

        emit_core(1);
        if (1u < n0_ops) (void)emit_op_tpc(0, 1, tk_sr01);      // TPC || core(1)!

        SyncToken tk_sr02{};
        if (2u < n0_ops) tk_sr02 = emit_op_mme(0, 2, /*wait_prev=*/true);
        emit_Nt(1);
        if (2u < n0_ops) (void)emit_op_tpc(0, 2, tk_sr02);      // TPC || Nt(1)!

        SyncToken tk_sr03{};
        if (3u < n0_ops) tk_sr03 = emit_op_mme(0, 3, /*wait_prev=*/true);
        SyncToken tk_Rt1 = emit_Rt(1);
        if (3u < n0_ops) (void)emit_op_tpc(0, 3, tk_sr03);      // TPC || Rt(1)!

        for (uint32_t k = 4u; k < n0_ops; ++k) {
          SyncToken tk_sr = emit_op_mme(0, k, /*wait_prev=*/true);
          (void)emit_op_tpc(0, k, tk_sr);
        }

        // Complete Slot 0 Phase 3 (frees Bank 0 for Slot 2!):
        SyncToken tk_oi0 = emit_out_inter(0, {tk_prev_su});
        SyncToken tk_os0 = emit_out_sum(0, tk_oi0);

        if (G == 2u) {
          // Epilogue: Tree+P2+3(1)
          const uint32_t n1_ops = static_cast<uint32_t>(slot_ops[1].size());
          for (uint32_t k = 0u; k < n1_ops; ++k) {
            SyncToken tk_sr = emit_op_mme(1, k, /*wait_prev=*/true,
                                          (k == 0u) ? tk_Rt1 : SyncToken{});
            (void)emit_op_tpc(1, k, tk_sr);
          }
          SyncToken tk_oi1 = emit_out_inter(1, {tk_prev_su});
          tk_last = emit_out_sum(1, tk_oi1);
        } else if (slot_ops[1].size() == 4u) {
          // Stage 3 (G == 3, 4-pair mode — BOTH scan4 nw==8 [2 Tree + 2 Scan4] AND sram4 nw==4!):
          // Strictly monotonic FENCE2/FENCE3 streaming schedule overlapping P1(2) on Bank 0
          // || (Tree+)P2+3(1) (4 micro-pairs + oi1/os1) on Bank 1!
          SyncToken tk_ln2  = emit_load_norm(2, {tk_os0}, 0x0Eu);                 // Step 1: TPC || op_mme(1,0)
          SyncToken tk_sr10 = emit_op_mme(1, 0, /*wait_prev=*/true, tk_Rt1);

          SyncToken tk_qk2  = emit_qk(2, tk_ln2);                                 // Step 2: MME || op_tpc(1,0)
          (void)emit_op_tpc(1, 0, tk_sr10);

          SyncToken tk_inv2 = emit_wy_inv16(2, tk_qk2);                           // Step 3: TPC || op_mme(1,1)
          SyncToken tk_sr11 = emit_op_mme(1, 1, /*wait_prev=*/true);

          SyncToken tk_Y2_2 = emit_Y_Y2(2, tk_inv2);                              // Step 4: MME || op_tpc(1,1)
          (void)emit_op_tpc(1, 1, tk_sr11);

          SyncToken tk_d1_2 = emit_diag1(2, tk_Y2_2);                             // Step 5: TPC || op_mme(1,2)
          SyncToken tk_sr12 = emit_op_mme(1, 2, /*wait_prev=*/true);

          SyncToken tk_i64_2 = emit_T_i64(2, tk_d1_2);                            // Step 6: MME || op_tpc(1,2)
          (void)emit_op_tpc(1, 2, tk_sr12);

          SyncToken tk_uw0_2 = emit_uw0(2, tk_i64_2);                             // Step 7: uw0 -> op_mme(1,3) -> sub1 || op_tpc(1,3)
          SyncToken tk_sr13  = emit_op_mme(1, 3, /*wait_prev=*/true);
          SyncToken tk_sub12 = emit_sub1(2, tk_uw0_2);
          (void)emit_op_tpc(1, 3, tk_sr13);

          SyncToken tk_s1_2 = emit_sub_rhs1(2, tk_sub12);                         // Step 8: s1(2) TPC || oi(1) MME!
          SyncToken tk_oi1  = emit_out_inter(1, {tk_prev_su});

          SyncToken tk_uw1_2 = emit_uw1(2, tk_s1_2);                              // Step 9: uw1(2) MME || os(1) TPC!
          SyncToken tk_os1   = emit_out_sum(1, tk_oi1);
          (void)tk_os1;

          SyncToken tk_pk2 = emit_pack_uw(2, tk_uw1_2);                           // Step 10: pk(2) TPC

          SyncToken tk_Aw2 = emit_Aw(2, tk_pk2);                                  // Step 11: Aw/core/Nt/Rt(2) MME || ch(2) TPC!
          emit_core(2);
          emit_Nt(2);
          SyncToken tk_Rt2 = emit_Rt(2);
          (void)emit_ch(2, tk_Aw2);

          // Stage 4 (Epilogue): (Tree+)P2+3(2)
          // Note: k=0 passes wait_prev=false because tk_pk2 (waited by tk_Aw2 -> tk_Rt2) ran on
          // all 24 TPC cores strictly after op_tpc(1,3), preserving strict MME FENCE3 monotonicity!
          const uint32_t n2_ops = static_cast<uint32_t>(slot_ops[2].size());
          for (uint32_t k = 0u; k < n2_ops; ++k) {
            SyncToken tk_sr = emit_op_mme(2, k, /*wait_prev=*/(k > 0u),
                                          (k == 0u) ? tk_Rt2 : SyncToken{});
            (void)emit_op_tpc(2, k, tk_sr);
          }
          SyncToken tk_oi2 = emit_out_inter(2, {tk_prev_su});
          tk_last = emit_out_sum(2, tk_oi2);
        } else {
          // Stage 3 (G == 3, 8-pair scan4=0 mode): Full 14-step Streaming Ping-Pong: P1(2) on Bank 0 || P2+3(1) on Bank 1!
          // Wait tk_os0 so all 24 TPC cores finish reading Bank 0 (h_core/h_out_inter) before ln(2)!
          const uint32_t n1_ops = static_cast<uint32_t>(slot_ops[1].size());
          auto step_rs = [&](uint32_t k) -> SyncToken {
            return (k < n1_ops) ? emit_op_mme(1, k, /*wait_prev=*/true,
                                              (k == 0u) ? tk_Rt1 : SyncToken{})
                                : SyncToken{};
          };
          auto step_su = [&](uint32_t k, SyncToken tk_sr) -> void {
            if (k < n1_ops) (void)emit_op_tpc(1, k, tk_sr);
          };

          SyncToken tk_ln2  = emit_load_norm(2, {tk_os0}, 0x0Eu); // Step 1: TPC || RS(1,0)
          SyncToken tk_sr10 = step_rs(0);

          SyncToken tk_qk2  = emit_qk(2, tk_ln2);               // Step 2: MME || su(1,0)
          step_su(0, tk_sr10);

          SyncToken tk_inv2 = emit_wy_inv16(2, tk_qk2);         // Step 3: TPC || RS(1,1)
          SyncToken tk_sr11 = step_rs(1);

          SyncToken tk_Y2_2 = emit_Y_Y2(2, tk_inv2);            // Step 4: MME || su(1,1)
          step_su(1, tk_sr11);

          SyncToken tk_d1_2 = emit_diag1(2, tk_Y2_2);           // Step 5: TPC || RS(1,2)
          SyncToken tk_sr12 = step_rs(2);

          SyncToken tk_i64_2 = emit_T_i64(2, tk_d1_2);          // Step 6: MME || su(1,2)
          step_su(2, tk_sr12);

          SyncToken tk_uw0_2 = emit_uw0(2, tk_i64_2);           // Step 7: MME uw0 -> RS(1,3) -> sub1 || su(1,3)
          SyncToken tk_sr13 = step_rs(3);
          SyncToken tk_sub12 = emit_sub1(2, tk_uw0_2);
          step_su(3, tk_sr13);

          SyncToken tk_s1_2 = emit_sub_rhs1(2, tk_sub12);       // Step 8: TPC || RS(1,4)
          SyncToken tk_sr14 = step_rs(4);

          SyncToken tk_uw1_2 = emit_uw1(2, tk_s1_2);            // Step 9: MME || su(1,4)
          step_su(4, tk_sr14);

          SyncToken tk_pk2  = emit_pack_uw(2, tk_uw1_2);        // Step 10: TPC || RS(1,5)
          SyncToken tk_sr15 = step_rs(5);

          SyncToken tk_Aw2  = emit_Aw(2, tk_pk2);               // Step 11: MME || su(1,5)
          step_su(5, tk_sr15);

          (void)emit_ch(2, tk_Aw2);                             // Step 12: TPC || RS(1,6) -> core(2) || su(1,6)
          SyncToken tk_sr16 = step_rs(6);
          emit_core(2);
          step_su(6, tk_sr16);

          SyncToken tk_sr17 = step_rs(7);                       // Step 13: RS(1,7) -> Nt(2) || su(1,7)
          emit_Nt(2);
          step_su(7, tk_sr17);

          SyncToken tk_oi1 = emit_out_inter(1, {tk_prev_su});   // Step 14: oi(1) -> Rt(2) || os(1)!
          SyncToken tk_Rt2 = emit_Rt(2);
          SyncToken tk_os1 = emit_out_sum(1, tk_oi1);
          (void)tk_os1;

          // Stage 4 (Epilogue): P2+3(2)
          const uint32_t n2_ops = static_cast<uint32_t>(slot_ops[2].size());
          for (uint32_t k = 0u; k < n2_ops; ++k) {
            SyncToken tk_sr = emit_op_mme(2, k, /*wait_prev=*/true,
                                          (k == 0u) ? tk_Rt2 : SyncToken{});
            (void)emit_op_tpc(2, k, tk_sr);
          }
          SyncToken tk_oi2 = emit_out_inter(2, {tk_prev_su});
          tk_last = emit_out_sum(2, tk_oi2);
        }
      }

      std::vector<SyncToken> terms = {tk_last};
      if (is_last_wave && final_st_addr != 0) {
        TpcKernelLaunch l_fini;
        l_fini.kernel_addr = k_state_io_;
        l_fini.tensors = {
            {final_st_addr, state_is_bf16 ? TpcDtype::BF16 : TpcDtype::FP32,
             {128, 128, HV, 1, 1}, {}, 3},
            {s_st_f32, TpcDtype::FP32, {128, 128, HV, 1, 1}, {}, 3},
            {s_st_bf[cur_st_slot], TpcDtype::BF16, {128, 128, HV, 1, 1}, {}, 3},
        };
        l_fini.srfs = {state_is_bf16 ? 4u : 2u};
        l_fini.grid_size = {HV * 128u, 1, 1, 1, 1};
        l_fini.num_cores = 24;
        l_fini.split_dim = 0;
        l_fini.tpc_cmd_flags = 0x0Eu;
        SyncToken tk_fini = plan.add_tpc_grid(l_fini);
        terms = {tk_fini};
      }
      if (tk_snap_wave.valid()) {
        terms.push_back(tk_snap_wave);
      }

      plan.set_terminals(terms);
      mut_ptrs.push_back(wp.get());
      cp.wave_ptrs.push_back(wp.get());
      cp.waves.push_back(std::move(wp));
      wi += G;
    }
  }

  DirectPlan::finalize_batch_mode(rt_, mut_ptrs, DirectPlan::AllocMode::CACHE);

  auto t1 = Clock::now();
  stats.build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.num_waves = static_cast<uint32_t>(cp.waves.size());

  auto [ins_it, _] = plan_cache_.emplace(ck, std::move(cp));
  if (sink) {
    sink->push_cached_chain(ins_it->second.wave_ptrs);
  } else {
    rt_.run_chain(ins_it->second.wave_ptrs);
  }

  auto t2 = Clock::now();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  return stats;
}

}  // namespace vllm_direct
