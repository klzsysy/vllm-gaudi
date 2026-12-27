// SPDX-License-Identifier: Apache-2.0
// Direct 3-Engine (5xEDMA || 2xMME FP8/BF16 || 24xTPC) 40-Layer Qwen4-35B-A3B Prefill Engine!
// Reuses 100% of weights from DirectQwen4ModelConfig (zero duplicate weights!) and executes:
//   - DirectFp8Dense (HC + Attention/MoE/PLE dense projections + SE-add)
//   - DirectSramGdnPrefill (30L dual-slot 43.5 MiB SRAM GDN, 1 shared cached plan across all 30L!)
//   - DirectSramQsaPrefill (10L 46.1 MiB SRAM TileMax Indexer + FP8 Sparse FlashAttention!)
//   - DirectRollingSramMoE (40L 44 MiB Rolling-SRAM 256E FP8 MoE!)
//   - Layer 1 PLE (zero-copy 2 MiB THP Host PMMU / HBM lookup + streaming dilated conv!)

#include "direct_qwen4_prefill.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

inline uint64_t align256_u64(uint64_t v) { return (v + 255ull) & ~255ull; }

constexpr uint32_t kTpcFlagsFast = 0x0Au;
constexpr uint32_t kTpcFlagsFirst = 0x0Bu;
}  // namespace

uint64_t DirectQwen4PrefillEngine::required_scratch_bytes(uint32_t max_tokens) {
  const uint64_t T = std::max<uint64_t>(128ull, max_tokens);
  const uint64_t T_pad = T + 128ull;
  const uint64_t tk_pad = T * 8ull + 256ull * 32ull + 512ull;

  uint64_t persist = 0;
  auto add_p = [&](uint64_t b) { persist = align256_u64(persist) + align256_u64(b); };
  add_p(T * 8192ull * 2ull);  // h_hyper
  add_p(T * 2048ull * 2ull);  // h_x
  add_p(T * 2048ull);         // h_x_fp8
  add_p(T * 4ull);            // h_x_sc
  add_p(T * 2048ull * 2ull);  // h_prev_out
  add_p(T * 4ull * 2ull);     // h_prev_inj
  add_p(T * 128ull * 4ull);   // h_cs
  add_p(T * 4ull);            // h_vis
  add_p(T * 3ull * 4ull);     // h_mrope_pos
  add_p(32ull * 128ull * 128ull * 4ull);  // h_gdn_st_io (2 MiB)
  add_p(32ull * 128ull * 128ull * 4ull);  // h_gdn_st_snap (2 MiB)
  const uint64_t max_tiles = std::max<uint64_t>(128ull, (T + 127ull) / 128ull + 64ull);
  add_p(8192ull);             // small meta (amax, 64-seq ple_aux)
  add_p(max_tiles * 4ull * 2ull);            // h_qsa_tile_loc0 + h_qsa_tile_endg
  add_p((T + 64ull * 128ull) * 4ull);        // h_qsa_q_pos (multi-seq padded)
  add_p(max_tiles * 768ull * 4ull);          // h_qsa_out_gids
  add_p(max_tiles * 768ull * 4ull);          // h_qsa_out_slots
  add_p(8192ull);             // h_dummy (8 KiB, also covers 1-tok PLE emb scratch)

  // Union block sizes
  // GDN: h_attn_out is allocated disjointly from h_gdn_v (* 3ull instead of * 2ull) so multi-seq
  // conv1d on seq >= 1 never clobbers prior sequences' normalized FP8 attn_out!
  uint64_t gdn_b = align256_u64(T * 12416ull * 2ull) +
                   align256_u64(T * 2048ull * 2ull) * 2ull +
                   align256_u64(T * 4096ull * 2ull) * 3ull +
                   align256_u64(T * 32ull * 4ull) * 2ull;
  // QSA: Phase-A pre-SDPA scratch (h_qkv_idx, h_k_rope, h_idx_k) is dead once q4_pf_qsa_pre
  // drains at kChainFenceId, so Phase-B SDPA/gate scratch aliases that region cleanly.
  const uint64_t qsa_live = align256_u64(T_pad * 4096ull * 2ull) +
                            align256_u64(T * 4096ull * 2ull) +
                            align256_u64(T_pad * 512ull * 2ull);
  const uint64_t qsa_phase_a = align256_u64(T * 9856ull * 2ull) +
                               align256_u64(T * 512ull * 2ull) +
                               align256_u64(T * 128ull * 2ull);
  const uint64_t qsa_phase_b = align256_u64(T_pad * 4096ull * 2ull) * 2ull +
                               align256_u64(T * 4096ull * 2ull) +
                               align256_u64(T_pad * 512ull * 2ull);
  uint64_t qsa_b = qsa_live + std::max(qsa_phase_a, qsa_phase_b);
  uint64_t ple_b = align256_u64(T * 2048ull * 2ull) +
                   align256_u64(T * 10240ull * 2ull) +
                   align256_u64(T * 8192ull * 2ull) * 2ull;
  // P2.3: When VLLM_QWEN4_MOE_SINGLE_STAGE=1, gu_bf16/act_fp8/y2_bf16 stay 100% inside 48 MiB SRAM,
  // saving ~329 MiB at T=8K and ~1.19 GiB at T=32K!
  const bool single_stage_moe = moe_single_stage_enabled();
  uint64_t moe_b = align256_u64(T * 1408ull * 2ull) +
                   align256_u64(T * 8ull * 4ull) +
                   align256_u64(T * 8ull * 2ull) +
                   align256_u64(T * 512ull * 2ull) +
                   align256_u64(T * 2ull) +
                   align256_u64(T * 2048ull * 2ull) +
                   align256_u64(tk_pad * 2048ull) +
                   (single_stage_moe ? 0ull
                                     : (align256_u64(tk_pad * 512ull) +
                                        align256_u64(tk_pad * 2048ull * 2ull))) +
                   align256_u64(T * 8ull * 2048ull * 2ull) +
                   align256_u64(tk_pad * 4ull) * 3ull;

  uint64_t blk_max = std::max({gdn_b, qsa_b, ple_b, moe_b});
  return align256_u64(persist + blk_max + 4ull * 1024ull * 1024ull);
}

DirectQwen4PrefillEngine::DirectQwen4PrefillEngine(
    DirectRuntime& rt, const std::string& kernel_dir,
    const DirectQwen4ModelConfig& cfg, uint64_t scratch_addr,
    uint64_t scratch_bytes, uint32_t max_tokens)
    : rt_(rt),
      cfg_(cfg),
      max_tokens_(max_tokens),
      fp8_dense_(rt, kernel_dir),
      gdn_prefill_(rt, kernel_dir),
      qsa_prefill_(rt, kernel_dir),
      moe_prefill_(rt, kernel_dir) {
  std::filesystem::path kd(kernel_dir);
  auto load_dir = [&](const char* fname) -> uint64_t {
    auto p = kd / "direct_kernels" / fname;
    if (!std::filesystem::exists(p)) p = kd / fname;
    return rt_.load_tpc_elf(p.string(), "main");
  };
  auto load_s0 = [&](const char* fname) -> uint64_t {
    auto p = kd / fname;
    if (!std::filesystem::exists(p)) p = kd / "tpc_objs" / fname;
    return rt_.load_tpc_elf(p.string(), "main");
  };

  k_embed_init_   = load_dir("direct_embed_hc_init.o");
  k_mrope_kv_     = load_dir("direct_decode_scatter.o");
  k_hc_fuse_      = load_dir("direct_hc_fuse_norm_quant.o");
  k_qk_norm_rope_ = load_dir("direct_qk_norm_rope.o");
  k_ple_gate_     = load_dir("direct_ple_gate_add.o");
  k_state_scat_   = load_dir("direct_decode_state_scatter.o");
  k_gdn_glue_     = load_dir("direct_gdn_prefill_glue.o");
  k_gdn_conv1d_   = load_dir("direct_gdn_conv1d_silu.o");
  k_gdn_ba_       = load_dir("direct_gdn_ba_prep.o");
  k_gdn_norm_fp8_   = load_dir("direct_gdn_gated_norm_fp8.o");
  k_qsa_glue_       = load_dir("direct_qsa_prefill_glue.o");
  k_qsa_kv_fp8_blk_ = load_dir("direct_qsa_prefill_kv_fp8_blk.o");
  k_router_se_      = load_dir("direct_prefill_router_se.o");
  k_ple_lookup_   = load_s0("qwen4_vllm_ple_lookup_fp8.o");
  cache_gen_      = rt_.hbm_cache_gen();
  if (const char* v = std::getenv("VLLM_QWEN4_DIRECT_VERBOSE")) {
    verbose_ = (v[0] == '1');
  }

  setup_hbm_layout(scratch_addr, scratch_bytes);
  init_snap_ckpt_layout();
}

void DirectQwen4PrefillEngine::init_snap_ckpt_layout() {
  const size_t n_layers = cfg_.layers.size();
  snap_gdn_conv_off_.assign(n_layers, 0ull);
  snap_gdn_ssm_off_.assign(n_layers, 0ull);
  snap_qsa_raw_off_.assign(n_layers, 0ull);
  snap_qsa_pos_off_.assign(n_layers, 0ull);
  uint64_t off = 0ull;

  for (size_t li = 0; li < n_layers; ++li) {
    const auto& lw = cfg_.layers[li];
    if (!lw.is_qsa) {
      snap_gdn_conv_off_[li] = off;
      off = align256_u64(off + uint64_t(lw.gdn_st_len) * 8192ull * 2ull);
      snap_gdn_ssm_off_[li] = off;
      off = align256_u64(off + 32ull * 128ull * 128ull * (lw.gdn_ssm_is_bf16 ? 2ull : 4ull));
    }
    if (cfg_.ple.enabled && li == cfg_.ple.layer_idx) {
      snap_ple_conv_off_ = off;
      off = align256_u64(off + 9ull * 8192ull * 2ull);
      snap_ple_hist_off_ = off;
      off = align256_u64(off + 2ull * 4ull);
    }
  }
  for (size_t li = 0; li < n_layers; ++li) {
    const auto& lw = cfg_.layers[li];
    if (lw.is_qsa) {
      snap_qsa_raw_off_[li] = off;
      off = align256_u64(off + 4ull * 128ull * 2ull);
      snap_qsa_pos_off_[li] = off;
      off = align256_u64(off + 4ull * 3ull * 4ull);
    }
  }
  if (cfg_.mtp.enabled && cfg_.mtp.layer.is_qsa) {
    snap_mtp_ring_off_ = off;
    const uint64_t raw_end = align256_u64(off + 4ull * 128ull * 2ull);
    const uint64_t pos_end = align256_u64(raw_end + 4ull * 3ull * 4ull);
    snap_mtp_ring_bytes_ = static_cast<uint32_t>(pos_end - off);
    off = pos_end;
  } else {
    snap_mtp_ring_off_ = 0ull;
    snap_mtp_ring_bytes_ = 0u;
  }
  snap_ckpt_total_bytes_ = align256_u64(off);
}

void DirectQwen4PrefillEngine::setup_hbm_layout(uint64_t base, uint64_t bytes) {
  const uint64_t end_addr = base + bytes;
  uint64_t cur = base;
  auto alloc = [&](uint64_t sz) -> uint64_t {
    uint64_t p = align256_u64(cur);
    cur = p + sz;
    if (cur > end_addr) {
      throw std::runtime_error(
          "DirectQwen4PrefillEngine: HBM scratch pool too small (" +
          std::to_string(bytes >> 20) + " MiB, need >= " +
          std::to_string((required_scratch_bytes(max_tokens_) >> 20) + 1) + " MiB)");
    }
    return p;
  };

  const uint64_t T = max_tokens_;
  const uint64_t T_pad = T + 128ull;
  const uint64_t tk_pad = T * 8ull + 256ull * 32ull + 512ull;

  // Persistent across layers
  hm_.h_hyper         = alloc(T * 8192ull * 2ull);
  hm_.h_x             = alloc(T * 2048ull * 2ull);
  hm_.h_x_fp8         = alloc(T * 2048ull);
  hm_.h_x_sc          = alloc(T * 4ull);
  hm_.h_prev_out      = alloc(T * 2048ull * 2ull);
  hm_.h_prev_inj      = alloc(T * 4ull * 2ull);
  hm_.h_cs            = alloc(T * 128ull * 4ull);
  hm_.h_vis           = alloc(T * 4ull);
  hm_.h_mrope_pos     = alloc(T * 3ull * 4ull);
  hm_.h_gdn_st_io     = alloc(32ull * 128ull * 128ull * 4ull);
  hm_.h_gdn_st_snap   = alloc(32ull * 128ull * 128ull * 4ull);
  const uint64_t max_tiles = std::max<uint64_t>(128ull, (T + 127ull) / 128ull + 64ull);
  hm_.h_qsa_part_amax = alloc(24ull * 2ull * 4ull);
  hm_.h_qsa_tile_loc0 = alloc(max_tiles * 4ull);
  hm_.h_qsa_tile_endg = alloc(max_tiles * 4ull);
  hm_.h_qsa_q_pos     = alloc((T + 64ull * 128ull) * 4ull);
  hm_.h_qsa_out_gids  = alloc(max_tiles * 768ull * 4ull);
  hm_.h_qsa_out_slots = alloc(max_tiles * 768ull * 4ull);
  hm_.h_ple_aux       = alloc(64ull * 64ull);  // 64 B per sequence (up to 64 packed sequences!)
  hm_.h_dummy         = alloc(8192ull);

  const uint64_t blk_base = cur;

  // --- GDN Union ---
  cur = blk_base;
  hm_.h_qkvz_ba  = alloc(T * 12416ull * 2ull);
  hm_.h_gdn_q    = alloc(T * 2048ull * 2ull);
  hm_.h_gdn_k    = alloc(T * 2048ull * 2ull);
  hm_.h_gdn_v    = alloc(T * 4096ull * 2ull);
  hm_.h_gdn_g    = alloc(T * 32ull * 4ull);
  hm_.h_gdn_beta = alloc(T * 32ull * 4ull);
  hm_.h_gdn_out  = alloc(T * 4096ull * 2ull);
  hm_.h_attn_out = alloc(T * 4096ull * 2ull);  // Disjoint from h_gdn_v for multi-seq safety!

  // --- QSA Union ---
  cur = blk_base;
  hm_.h_q_rope       = alloc(T_pad * 16ull * 256ull * 2ull);
  hm_.h_gate         = alloc(T * 16ull * 256ull * 2ull);
  hm_.h_idx_q        = alloc(T_pad * 4ull * 128ull * 2ull);
  const uint64_t qsa_phase_base = cur;
  hm_.h_qkv_idx      = alloc(T * 9856ull * 2ull);
  hm_.h_k_rope       = alloc(T * 2ull * 256ull * 2ull);
  hm_.h_idx_k        = alloc(T * 128ull * 2ull);
  const uint64_t qsa_phase_a_end = cur;
  cur = qsa_phase_base;
  hm_.h_qsa_sdpa_out = alloc(T_pad * 16ull * 256ull * 2ull);
  hm_.h_qsa_attn_out = alloc(T * 16ull * 256ull * 2ull);
  hm_.h_q_rope_tmp   = alloc(T_pad * 16ull * 256ull * 2ull);
  hm_.h_idx_q_tmp    = alloc(T_pad * 4ull * 128ull * 2ull);
  cur = std::max(qsa_phase_a_end, cur);

  // --- PLE Union ---
  cur = blk_base;
  hm_.h_ple_emb      = alloc(T * 2048ull * 2ull);
  hm_.h_ple_kv       = alloc(T * 10240ull * 2ull);
  hm_.h_ple_gated    = alloc(T * 8192ull * 2ull);
  hm_.h_ple_conv_in  = alloc(T * 8192ull * 2ull);
  hm_.h_ple_conv_out = hm_.h_ple_kv;  // h_ple_kv is dead after ple_gate (mode 0)!

  // --- MoE Union ---
  cur = blk_base;
  hm_.h_rt_se              = alloc(T * 1408ull * 2ull);
  hm_.h_topk_ids           = alloc(T * 8ull * 4ull);
  hm_.h_topk_wt            = alloc(T * 8ull * 2ull);
  hm_.h_se_act             = alloc(T * 512ull * 2ull);
  hm_.h_se_gate            = alloc(T * 2ull);
  hm_.h_routed_out         = alloc(T * 2048ull * 2ull);
  hm_.moe_sc.x_fp8         = hm_.h_x_fp8;
  hm_.moe_sc.x_scale       = hm_.h_x_sc;
  hm_.moe_sc.x_perm_fp8    = alloc(tk_pad * 2048ull);
  if (moe_single_stage_enabled()) {
    hm_.moe_sc.act_fp8     = 0;
    hm_.moe_sc.y2_bf16     = 0;
  } else {
    hm_.moe_sc.act_fp8     = alloc(tk_pad * 512ull);
    hm_.moe_sc.y2_bf16     = alloc(tk_pad * 2048ull * 2ull);
  }
  hm_.moe_sc.y_partials    = alloc(T * 8ull * 2048ull * 2ull);
  hm_.moe_sc.x_perm_scale  = alloc(tk_pad * 4ull);
  hm_.moe_sc.wt_perm       = alloc(tk_pad * 4ull);
  hm_.moe_sc.src_tk        = alloc(tk_pad * 4ull);
  hm_.moe_sc.tk_pad_cap    = static_cast<uint32_t>(tk_pad);
}

void DirectQwen4PrefillEngine::prewarm_prefill_mme_shapes() {
  fp8_dense_.prewarm_qwen4_prefill_shapes();
  gdn_prefill_.prewarm_mme_shapes();
  qsa_prefill_.prewarm_mme_shapes();
  moe_prefill_.prewarm_mme_buckets(2048, 512, 32, 512);
}

void DirectQwen4PrefillEngine::run_prologue(
    const DirectPrefillStepArgs& args, std::vector<QsaSeqMeta>& qsa_meta,
    DirectChainSink* sink) {
  const uint32_t T = args.T;
  // Hoist QSA per-tile loc0/endg, per-token q_pos & PLE per-seq aux H2D ONCE per step!
  qsa_meta.resize(args.seqs.size());
  std::vector<int32_t> loc0_all, endg_all, qpos_all;
  const size_t n_ple_seqs = cfg_.ple.enabled ? std::min<size_t>(args.seqs.size(), 64u) : 0u;
  std::vector<int32_t> ple_aux_all(n_ple_seqs * 16u, 0);
  for (size_t si = 0; si < args.seqs.size(); ++si) {
    const auto& seq = args.seqs[si];
    if (si < n_ple_seqs && seq.tok_len > 0) {
      ple_aux_all[si * 16u + 0u] = static_cast<int32_t>(seq.ple_load_slot);
      ple_aux_all[si * 16u + 1u] = seq.ple_has_init ? 1 : 0;
      ple_aux_all[si * 16u + 2u] = static_cast<int32_t>(seq.tok_len);
      ple_aux_all[si * 16u + 3u] = static_cast<int32_t>(seq.ple_store_slot);
    }
    if (seq.tok_len == 0) continue;
    const uint32_t n_tiles = (seq.tok_len + 127u) / 128u;
    const uint32_t T_pad = n_tiles * 128u;
    qsa_meta[si].tile_off = static_cast<uint32_t>(loc0_all.size());
    qsa_meta[si].n_tiles = n_tiles;
    qsa_meta[si].qpos_off = static_cast<uint32_t>(qpos_all.size());
    qsa_meta[si].T_pad = T_pad;
    for (uint32_t ti = 0; ti < n_tiles; ++ti) {
      const uint32_t r0 = ti * 128u;
      const uint32_t r1 = std::min(seq.tok_len, r0 + 128u);
      const uint32_t lp0 = seq.lpos_start + r0;
      const uint32_t lp_last = seq.lpos_start + (r1 - 1u);
      loc0_all.push_back(static_cast<int32_t>(lp0 >> 2));
      endg_all.push_back(static_cast<int32_t>((lp_last >> 2) + 1u));
      for (uint32_t r = 0; r < 128u; ++r) {
        qpos_all.push_back(static_cast<int32_t>(
            (r0 + r < seq.tok_len) ? (seq.lpos_start + r0 + r) : lp0));
      }
    }
  }
  const size_t loc0_b = loc0_all.size() * sizeof(int32_t);
  const size_t endg_b = endg_all.size() * sizeof(int32_t);
  const size_t qpos_b = qpos_all.size() * sizeof(int32_t);
  const size_t plea_b = ple_aux_all.size() * sizeof(int32_t);
  auto align64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
  const size_t tot_meta_b = align64(loc0_b) + align64(endg_b) + align64(qpos_b) + align64(plea_b);

  if (sink && tot_meta_b > 0u && tot_meta_b <= 262144u) {
    DirectHostBlock host_blk = rt_.acquire_moe_host_stage();
    auto* base_h = static_cast<uint8_t*>(host_blk.host_ptr) + 4096u;
    const uint64_t base_d = host_blk.dev_addr + 4096ull;
    size_t cur_off = 0u;
    auto stage_slice = [&](const void* src, size_t nbytes, uint64_t dst_dev) {
      if (nbytes == 0u) return;
      std::memcpy(base_h + cur_off, src, nbytes);
      sink->pre_h2d.push_back({base_d + cur_off, dst_dev, static_cast<uint32_t>(nbytes)});
      cur_off += align64(nbytes);
    };
    stage_slice(loc0_all.data(), loc0_b, hm_.h_qsa_tile_loc0);
    stage_slice(endg_all.data(), endg_b, hm_.h_qsa_tile_endg);
    stage_slice(qpos_all.data(), qpos_b, hm_.h_qsa_q_pos);
    stage_slice(ple_aux_all.data(), plea_b, hm_.h_ple_aux);
  } else {
    if (!loc0_all.empty()) {
      rt_.h2d_sync(hm_.h_qsa_tile_loc0, loc0_all.data(), loc0_b);
      rt_.h2d_sync(hm_.h_qsa_tile_endg, endg_all.data(), endg_b);
      rt_.h2d_sync(hm_.h_qsa_q_pos, qpos_all.data(), qpos_b);
    }
    if (!ple_aux_all.empty()) {
      rt_.h2d_sync(hm_.h_ple_aux, ple_aux_all.data(), plea_b);
    }
  }

  if (sink) {
    sink->ensure_transient_headroom(65536ull);
  } else {
    rt_.reset_hbm_scratch();
  }
  auto plan_up = std::make_unique<DirectPlan>(rt_, "q4_pf_prologue");
  DirectPlan& plan = *plan_up;

  TpcKernelLaunch lem;
  lem.kernel_addr = k_embed_init_;
  lem.tensors = {
      {args.input_ids ? args.input_ids : hm_.h_dummy, TpcDtype::INT32, {T, 1, 1, 1, 1}, {}, 1},
      {cfg_.embed_tokens, TpcDtype::BF16, {2048, cfg_.vocab_size, 1, 1, 1}, {}, 2},
      {args.use_inputs_embeds && args.inputs_embeds ? args.inputs_embeds : hm_.h_dummy,
       TpcDtype::BF16, {2048, args.use_inputs_embeds ? T : 1u, 1, 1, 1}, {}, 2},
      {hm_.h_dummy, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 2},
      {hm_.h_dummy, TpcDtype::BF16, {2048, 1, 1, 1, 1}, {}, 1},
      {hm_.h_dummy, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
      {hm_.h_hyper, TpcDtype::BF16, {8192, T, 1, 1, 1}, {}, 2},
      {hm_.h_dummy, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 2},
  };
  lem.srfs = {T, cfg_.vocab_size, args.use_inputs_embeds ? 1u : 0u,
              args.use_inputs_embeds ? 1u : 0u, f2u(cfg_.rms_norm_eps)};
  lem.grid_size = {T * 16u, 1, 1, 1, 1};
  lem.num_cores = 24;
  lem.split_dim = 0;
  lem.tpc_cmd_flags = kTpcFlagsFirst;
  SyncToken tk_em = plan.add_tpc_grid(lem, {});

  TpcKernelLaunch lcs;
  lcs.kernel_addr = k_mrope_kv_;
  lcs.tensors = {
      {args.positions, TpcDtype::INT32, {T, args.is_mrope3 ? 3u : 1u, 1, 1, 1}, {}, 2},
      {cfg_.cos_sin_cache, TpcDtype::FP32, {64, cfg_.max_pos, 1, 1, 1}, {}, 2},
      {hm_.h_cs, TpcDtype::FP32, {128, T, 1, 1, 1}, {}, 2},
      {hm_.h_vis, TpcDtype::INT32, {T, 1, 1, 1, 1}, {}, 1},
      {hm_.h_vis, TpcDtype::INT32, {T, 1, 1, 1, 1}, {}, 1},
      {hm_.h_mrope_pos, TpcDtype::INT32, {3, T, 1, 1, 1}, {}, 2},
      {hm_.h_dummy, TpcDtype::BF16, {512, 1, 1, 1, 1}, {}, 2},
      {hm_.h_dummy, TpcDtype::BF16, {9856, 1, 1, 1, 1}, {}, 2},
      {hm_.h_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 1},
      {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 1},
      {hm_.h_dummy, TpcDtype::BF16, {512, 1, 1, 1, 1}, {}, 2},
      {hm_.h_dummy, TpcDtype::BF16, {512, 1, 1, 1, 1}, {}, 2},
      {hm_.h_dummy, TpcDtype::BF16, {128, 4, 1, 1, 1}, {}, 3},
      {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
  };
  lcs.srfs = {0u, T, cfg_.max_pos, args.is_mrope3 ? 1u : 0u,
              cfg_.mrope_sec_h, cfg_.mrope_sec_w, 1u, f2u(cfg_.rms_norm_eps)};
  lcs.grid_size = {std::max(24u, T), 1, 1, 1, 1};
  lcs.num_cores = 24;
  lcs.split_dim = 0;
  lcs.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_cs = plan.add_tpc_grid(lcs, {});

  plan.set_terminals({tk_em, tk_cs});
  if (sink) {
    sink->finalize_and_push_transient(std::move(plan_up));
  } else {
    plan.finalize(/*transient=*/true);
    plan.run();
  }
}

void DirectQwen4PrefillEngine::run_ple_layer(const DirectPrefillStepArgs& args,
                                             DirectChainSink* sink) {
  const uint32_t T = args.T;
  const DirectPleWeights& pw = cfg_.ple;
  const uint32_t ple_dim = pw.ngram_heads * 128u;

  // 1. Standalone combine of Layer 0 MoE output (plain BF16 hm_.h_prev_out) into hm_.h_hyper (mode 5)!
  {
    if (sink) {
      sink->ensure_transient_headroom(65536ull);
    } else {
      rt_.reset_hbm_scratch();
    }
    auto p_up = std::make_unique<DirectPlan>(rt_, "q4_pf_ple_comb");
    DirectPlan& p = *p_up;
    TpcKernelLaunch lc;
    lc.kernel_addr = k_hc_fuse_;
    lc.tensors = {
        {hm_.h_hyper, TpcDtype::BF16, {8192, T, 1, 1, 1}, {}, 2},
        {hm_.h_prev_inj, TpcDtype::BF16, {4, T, 1, 1, 1}, {}, 2},
        {pw.norm_k_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
        {hm_.h_prev_out, TpcDtype::BF16, {2048, T, 1, 1, 1}, {}, 2},
        {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
        {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
        {hm_.h_dummy, TpcDtype::BF16, {2048, 1, 1, 1, 1}, {}, 3},
        {hm_.h_dummy, TpcDtype::BF16, {1, 1, 1, 1, 1}, {}, 2},
        {hm_.h_dummy, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 2},
        {hm_.h_dummy, TpcDtype::FP8_143, {8192, 1, 1, 1, 1}, {}, 2},
        {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
    };
    lc.srfs = {T, 5u, f2u(cfg_.rms_norm_eps), f2u(cfg_.fp8_max)};
    lc.grid_size = {std::max(24u, T), 1, 1, 1, 1};
    lc.num_cores = 24;
    lc.split_dim = 0;
    lc.tpc_cmd_flags = kTpcFlagsFirst;
    SyncToken tk = p.add_tpc_grid(lc, {});
    p.set_terminals({tk});
    if (sink) {
      sink->finalize_and_push_transient(std::move(p_up));
    } else {
      p.finalize(/*transient=*/true);
      p.run();
    }
  }

  // 2. Per-sequence 24-TPC PLE N-gram lookup (reads 2 MiB THP Host PMMU VA or HBM VA!) + history update!
  for (size_t si = 0; si < args.seqs.size(); ++si) {
    const auto& seq = args.seqs[si];
    if (seq.tok_len == 0) continue;
    const bool has_snap = (seq.snap_ckpt_base != 0ull && seq.snap_tok_len >= 128u &&
                           seq.snap_tok_len < seq.tok_len && (seq.snap_tok_len & 127u) == 0u);
    uint64_t aux_base = hm_.h_ple_aux + uint64_t(si) * 64ull;
    if (si >= 64u) {
      if (sink) sink->flush_and_wait();
      int32_t aux[8] = {
          static_cast<int32_t>(seq.ple_load_slot),
          seq.ple_has_init ? 1 : 0,
          static_cast<int32_t>(seq.tok_len),
          static_cast<int32_t>(seq.ple_store_slot),
          0, 0, 0, 0};
      rt_.h2d_sync(hm_.h_ple_aux, aux, sizeof(aux));
      aux_base = hm_.h_ple_aux;
    }
    const uint64_t ld_a  = aux_base + 0ull;
    const uint64_t hi_a  = aux_base + 4ull;
    const uint64_t al_a  = aux_base + 8ull;
    const uint64_t st_a  = aux_base + 12ull;
    const uint64_t oh_a  = aux_base + 32ull;

    if (sink) {
      sink->ensure_transient_headroom(65536ull);
    } else {
      rt_.reset_hbm_scratch();
    }
    auto p_up = std::make_unique<DirectPlan>(rt_, "q4_pf_ple_lookup");
    DirectPlan& p = *p_up;
    TpcKernelLaunch lp;
    lp.kernel_addr = k_ple_lookup_;
    lp.tensors = {
        {args.input_ids + uint64_t(seq.tok_offset) * 4ull, TpcDtype::INT32, {seq.tok_len, 1, 1, 1, 1}, {}, 2},
        {pw.history, TpcDtype::INT32, {2, pw.num_slots, 1, 1, 1}, {}, 2},
        {ld_a, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 1},
        {hi_a, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 1},
        {al_a, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 1},
        {pw.table_dev_va, TpcDtype::FP8_143, {128, pw.org_vocab_size, 1, 1, 1}, {}, 2},
        {pw.shard_scales, TpcDtype::FP32, {pw.num_shards, 1, 1, 1, 1}, {}, 1},
        {pw.mult_u32, TpcDtype::UINT32, {2, 3, 1, 1, 1}, {}, 2},
        {pw.sizes_i32, TpcDtype::INT32, {pw.ngram_heads, 1, 1, 1, 1}, {}, 1},
        {pw.recips_u32, TpcDtype::UINT32, {pw.ngram_heads, 1, 1, 1, 1}, {}, 1},
        {pw.offsets_i32, TpcDtype::INT32, {pw.ngram_heads, 1, 1, 1, 1}, {}, 1},
        {hm_.h_ple_emb + uint64_t(seq.tok_offset) * ple_dim * 2ull,
         TpcDtype::BF16, {ple_dim, seq.tok_len, 1, 1, 1}, {}, 2},
        {oh_a, TpcDtype::INT32, {2, 1, 1, 1, 1}, {}, 2},
    };
    lp.srfs = {1u, seq.tok_len, pw.num_slots, pw.org_vocab_size, pw.shard_size,
               pw.shard_recip, pw.num_shards, pw.ngram_heads,
               pw.heads_per_ngram, pw.eos_token_id, 0u};
    lp.grid_size = {pw.ngram_heads, seq.tok_len, 1, 1, 1};
    lp.num_cores = std::min(24u, seq.tok_len);
    lp.split_dim = 1;
    lp.tpc_cmd_flags = kTpcFlagsFirst;
    SyncToken tk_lp = p.add_tpc_grid(lp, {});

    TpcKernelLaunch lh;
    lh.kernel_addr = k_state_scat_;
    lh.tensors = {
        {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
        {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
        {st_a, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 1},
        {hm_.h_dummy, TpcDtype::BF16, {128, 32, 1, 1, 1}, {}, 3},
        {hm_.h_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 1},
        {hm_.h_dummy, TpcDtype::BF16, {128, 32, 1, 1, 1}, {}, 3},
        {oh_a, TpcDtype::INT32, {2, 1, 1, 1, 1}, {}, 2},
        {pw.history, TpcDtype::INT32, {2, pw.num_slots, 1, 1, 1}, {}, 2},
    };
    lh.srfs = {2u, 1u, pw.num_slots, 0u, 1u, 1u};
    lh.grid_size = {1u, 1, 1, 1, 1};
    lh.num_cores = 1;
    lh.split_dim = 0;
    lh.tpc_cmd_flags = kTpcFlagsFast;
    SyncToken tk_lh = p.add_tpc_grid(lh, {tk_lp});
    std::vector<SyncToken> ple_terms = {tk_lh};
    if (has_snap) {
      const uint64_t hist_src =
          args.input_ids +
          (uint64_t(seq.tok_offset) + uint64_t(seq.snap_tok_len) - 2ull) * 4ull;
      const uint64_t hist_dst = seq.snap_ckpt_base + snap_ple_hist_off_;
      ple_terms.push_back(p.add_edma_copy(hist_src, hist_dst, 8ull, {}, 1u));
    }
    p.set_terminals(ple_terms);
    if (sink) {
      sink->finalize_and_push_transient(std::move(p_up));
    } else {
      p.finalize(/*transient=*/true);
      p.run();
    }
  }

  // 3. Fused FP8 W_kv [10240, ple_dim] -> hm_.h_ple_kv
  (void)fp8_dense_.run_linear_fp8_chained(hm_.h_ple_emb, pw.w_kv_fp8, pw.w_kv_sc,
                                          hm_.h_ple_kv, T, ple_dim, 10240u, 1.0f,
                                          cfg_.fp8_max, false, sink);

  // 4. PLE gate (mode 0) -> streaming dilated conv (mode 3 per seq) -> residual add (mode 1)!
  {
    if (sink) {
      sink->ensure_transient_headroom(131072ull);
    } else {
      rt_.reset_hbm_scratch();
    }
    auto p_up = std::make_unique<DirectPlan>(rt_, "q4_pf_ple_gate_conv");
    DirectPlan& p = *p_up;
    TpcKernelLaunch lg;
    lg.kernel_addr = k_ple_gate_;
    lg.tensors = {
        {hm_.h_hyper, TpcDtype::BF16, {8192, T, 1, 1, 1}, {}, 2},
        {hm_.h_ple_kv, TpcDtype::BF16, {10240, T, 1, 1, 1}, {}, 2},
        {hm_.h_dummy, TpcDtype::BF16, {4, 1, 1, 1, 1}, {}, 2},
        {pw.norm_k_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
        {pw.norm_q_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
        {pw.norm_c_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
        {hm_.h_ple_gated, TpcDtype::BF16, {8192, T, 1, 1, 1}, {}, 2},
        {hm_.h_ple_conv_in, TpcDtype::BF16, {8192, T, 1, 1, 1}, {}, 2},
    };
    lg.srfs = {T, 0u, f2u(cfg_.rms_norm_eps)};
    lg.grid_size = {T * 4u, 1, 1, 1, 1};
    lg.num_cores = 24;
    lg.split_dim = 0;
    lg.tpc_cmd_flags = kTpcFlagsFirst;
    SyncToken tk_prev = p.add_tpc_grid(lg, {});

    for (const auto& seq : args.seqs) {
      if (seq.tok_len == 0) continue;
      const uint32_t n_tb = (seq.tok_len + 255u) >> 8;
      const bool valid_ld = seq.ple_has_init && (seq.ple_load_slot > 0u) && (seq.ple_load_slot < pw.num_slots);
      const bool valid_st = (seq.ple_store_slot < pw.num_slots);
      const bool defer_st = valid_ld && valid_st && (seq.ple_load_slot == seq.ple_store_slot) && (n_tb > 1u);

      TpcKernelLaunch lcv;
      lcv.kernel_addr = k_gdn_glue_;
      lcv.tensors = {
          {hm_.h_ple_conv_in, TpcDtype::BF16, {8192, T, 1, 1, 1}, {}, 2},
          {pw.conv_state, TpcDtype::BF16, {8192, 9, pw.num_slots, 1, 1}, {}, 3},
          {pw.conv_w_t, TpcDtype::FP32, {8192, 4, 1, 1, 1}, {}, 2},
          {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
          {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
          {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
          {hm_.h_ple_conv_out, TpcDtype::BF16, {8192, T, 1, 1, 1}, {}, 2},
          {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
          {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
      };
      lcv.srfs = {seq.tok_offset, seq.tok_len, 9u, pw.num_slots,
                  seq.ple_has_init ? 1u : 0u, seq.ple_load_slot,
                  seq.ple_store_slot, defer_st ? 2u : 0u, 3u, f2u(cfg_.rms_norm_eps)};
      lcv.grid_size = {64u * n_tb, 1, 1, 1, 1};
      lcv.num_cores = 24;
      lcv.split_dim = 0;
      lcv.tpc_cmd_flags = kTpcFlagsFast;
      tk_prev = p.add_tpc_grid(lcv, {tk_prev});

      if (defer_st) {
        TpcKernelLaunch lcs = lcv;
        lcs.srfs[7] = 1u;  // is_ple = 1
        lcs.srfs[8] = 6u;  // mode 6: race-free tail store
        lcs.grid_size = {64u, 1, 1, 1, 1};
        tk_prev = p.add_tpc_grid(lcs, {tk_prev});
      }
      if (seq.snap_ckpt_base != 0ull && seq.snap_tok_len >= 128u &&
          seq.snap_tok_len < seq.tok_len && (seq.snap_tok_len & 127u) == 0u) {
        TpcKernelLaunch lsnap = lcv;
        lsnap.tensors[1] = {seq.snap_ckpt_base + snap_ple_conv_off_,
                            TpcDtype::BF16, {8192, 9, 1, 1, 1}, {}, 3, 0, true};
        lsnap.srfs = {seq.tok_offset, seq.snap_tok_len, 9u, 1u,
                      0u, 0u, 0u, 1u, 6u, f2u(cfg_.rms_norm_eps)};
        lsnap.grid_size = {64u, 1, 1, 1, 1};
        tk_prev = p.add_tpc_grid(lsnap, {tk_prev});
      }
    }

    TpcKernelLaunch la;
    la.kernel_addr = k_ple_gate_;
    la.tensors = {
        {hm_.h_hyper, TpcDtype::BF16, {8192, T, 1, 1, 1}, {}, 2},
        {hm_.h_ple_gated, TpcDtype::BF16, {8192, T, 1, 1, 1}, {}, 2},
        {hm_.h_ple_conv_out, TpcDtype::BF16, {8192, T, 1, 1, 1}, {}, 2},
        {pw.norm_k_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
        {pw.norm_q_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
        {pw.norm_c_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
        {hm_.h_dummy, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 2},
        {hm_.h_dummy, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 2},
    };
    la.srfs = {T, 1u, f2u(cfg_.rms_norm_eps)};
    la.grid_size = {T * 64u, 1, 1, 1, 1};
    la.num_cores = 24;
    la.split_dim = 0;
    la.tpc_cmd_flags = kTpcFlagsFast;
    SyncToken tk_a = p.add_tpc_grid(la, {tk_prev});
    p.set_terminals({tk_a});
    if (sink) {
      sink->finalize_and_push_transient(std::move(p_up));
    } else {
      p.finalize(/*transient=*/true);
      p.run();
    }
  }
}

void DirectQwen4PrefillEngine::sync_glue_cache_gen() {
  uint64_t g = rt_.hbm_cache_gen();
  if (g != cache_gen_) {
    router_se_cache_.clear();
    glue_cache_.clear();
    cache_gen_ = g;
  }
}

void DirectQwen4PrefillEngine::run_gdn_layer(uint32_t li,
                                             const DirectLayerWeights& lw,
                                             const DirectPrefillStepArgs& args,
                                             SubTimings* sub,
                                             DirectChainSink* sink) {
  using Clock = std::chrono::steady_clock;
  const uint32_t T = args.T;
  const uint32_t gid = lw.gdn_gid & 3u;
  const uint64_t st_slot_bytes = 32ull * 128ull * 128ull * (lw.gdn_ssm_is_bf16 ? 2ull : 4ull);

  // 1. ONE fused FP8 W_qkvz_ba [12416, 2048] -> hm_.h_qkvz_ba (3-engine prequant from HC!)
  auto t0 = Clock::now();
  (void)fp8_dense_.run_linear_fp8_prequant_chained(
      hm_.h_x_fp8, hm_.h_x_sc, lw.gdn_w_qkvz_ba_fp8, lw.gdn_w_qkvz_ba_sc,
      hm_.h_qkvz_ba, T, 2048u, 12416u, 1.0f, cfg_.fp8_max, sink);
  if (sub) sub->gdn_qkvz += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

  // 2. Per-sequence: 2D-tiled conv1d+SiLU+split + ba->g/beta + 4x16 unpack -> DirectSramGdnPrefill -> 4x16 pack + gated RMSNorm!
  for (const auto& seq : args.seqs) {
    if (seq.tok_len == 0) continue;
    const uint32_t ld_slot = seq.gdn_load_slots[gid];
    const uint32_t st_slot = seq.gdn_store_slots[gid];
    const bool valid_init = seq.has_init && (ld_slot > 0u) && (ld_slot < lw.gdn_num_slots);
    const bool valid_store = (st_slot < lw.gdn_num_slots);
    const uint32_t n_tb = (seq.tok_len + 255u) >> 8;
    const bool defer_st = valid_init && valid_store && (ld_slot == st_slot) && (n_tb > 1u);

    auto tp0 = Clock::now();
    {
      sync_glue_cache_gen();
      const uint32_t fl_pre = (valid_init ? 1u : 0u) | (valid_store ? 2u : 0u) |
                              (defer_st ? 4u : 0u) | (lw.gdn_has_bias ? 8u : 0u) |
                              (lw.gdn_ssm_is_bf16 ? 16u : 0u);
      GlueCacheKey gk_pre{
          1ull | (uint64_t(T) << 4) | (uint64_t(seq.tok_offset) << 24) | (uint64_t(seq.tok_len) << 44),
          lw.gdn_conv_w_t,
          lw.gdn_ssm_state,
          uint64_t(ld_slot) | (uint64_t(st_slot) << 16) | (uint64_t(fl_pre) << 32),
      };
      auto git = glue_cache_.find(gk_pre);
      if (git != glue_cache_.end()) {
        if (sink) {
          sink->push_cached(git->second.get());
        } else {
          git->second->run();
        }
      } else {
        const bool evicted = sink ? sink->ensure_cache_headroom_safe(512ull * 1024ull)
                                  : rt_.ensure_hbm_cache_headroom(512ull * 1024ull);
        if (evicted) {
          sync_glue_cache_gen();
        }
        auto p_up = std::make_unique<DirectPlan>(rt_, "q4_pf_gdn_pre");
        DirectPlan& p = *p_up;
        TpcKernelLaunch lcv;
        lcv.kernel_addr = k_gdn_conv1d_;
        lcv.tensors = {
            {hm_.h_qkvz_ba, TpcDtype::BF16, {12416, T, 1, 1, 1}, {}, 2, 0, true},
            {lw.gdn_conv_state, TpcDtype::BF16, {8192, lw.gdn_st_len, lw.gdn_num_slots, 1, 1}, {}, 3},
            {lw.gdn_conv_w_t, TpcDtype::FP32, {8192, 4, 1, 1, 1}, {}, 2},
            {lw.gdn_conv_bias, TpcDtype::FP32, {lw.gdn_has_bias ? 8192u : 1u, 1, 1, 1, 1}, {}, 1},
            {hm_.h_gdn_q, TpcDtype::BF16, {2048, seq.tok_len, 1, 1, 1}, {}, 2, 0, true},
            {hm_.h_gdn_k, TpcDtype::BF16, {2048, seq.tok_len, 1, 1, 1}, {}, 2, 0, true},
            {hm_.h_gdn_v, TpcDtype::BF16, {4096, seq.tok_len, 1, 1, 1}, {}, 2, 0, true},
        };
        const uint32_t cv_flags = (lw.gdn_has_bias ? 1u : 0u) | (defer_st ? 2u : 0u);
        lcv.srfs = {seq.tok_offset, seq.tok_len, lw.gdn_st_len, lw.gdn_num_slots,
                    valid_init ? 1u : 0u, ld_slot, st_slot, cv_flags};
        lcv.grid_size = {64u * n_tb, 1, 1, 1, 1};
        lcv.num_cores = 24;
        lcv.split_dim = 0;
        lcv.tpc_cmd_flags = kTpcFlagsFirst;
        SyncToken tk_cv = p.add_tpc_grid(lcv, {});

        if (defer_st) {
          TpcKernelLaunch lcs;
          lcs.kernel_addr = k_gdn_glue_;
          lcs.tensors = {
              {hm_.h_qkvz_ba, TpcDtype::BF16, {12416, T, 1, 1, 1}, {}, 2, 0, true},
              {lw.gdn_conv_state, TpcDtype::BF16, {8192, lw.gdn_st_len, lw.gdn_num_slots, 1, 1}, {}, 3},
              {lw.gdn_conv_w_t, TpcDtype::FP32, {8192, 4, 1, 1, 1}, {}, 2},
              {lw.gdn_conv_bias, TpcDtype::FP32, {lw.gdn_has_bias ? 8192u : 1u, 1, 1, 1, 1}, {}, 1},
              {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
              {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
              {hm_.h_gdn_q, TpcDtype::BF16, {2048, seq.tok_len, 1, 1, 1}, {}, 2, 0, true},
              {hm_.h_gdn_k, TpcDtype::BF16, {2048, seq.tok_len, 1, 1, 1}, {}, 2, 0, true},
              {hm_.h_gdn_v, TpcDtype::BF16, {4096, seq.tok_len, 1, 1, 1}, {}, 2, 0, true},
          };
          lcs.srfs = {seq.tok_offset, seq.tok_len, lw.gdn_st_len, lw.gdn_num_slots,
                      valid_init ? 1u : 0u, ld_slot, st_slot,
                      0u, 6u, f2u(cfg_.rms_norm_eps)};
          lcs.grid_size = {64u, 1, 1, 1, 1};
          lcs.num_cores = 24;
          lcs.split_dim = 0;
          lcs.tpc_cmd_flags = kTpcFlagsFast;
          tk_cv = p.add_tpc_grid(lcs, {tk_cv});
        }

        TpcKernelLaunch lba;
        lba.kernel_addr = k_gdn_ba_;
        lba.tensors = {
            {hm_.h_qkvz_ba, TpcDtype::BF16, {12416, T, 1, 1, 1}, {}, 2, 0, true},
            {lw.gdn_g_decay, TpcDtype::FP32, {32, 1, 1, 1, 1}, {}, 1},
            {lw.gdn_dt_bias, TpcDtype::FP32, {32, 1, 1, 1, 1}, {}, 1},
            {hm_.h_gdn_g, TpcDtype::FP32, {32, seq.tok_len, 1, 1, 1}, {}, 2, 0, true},
            {hm_.h_gdn_beta, TpcDtype::FP32, {32, seq.tok_len, 1, 1, 1}, {}, 2, 0, true},
        };
        lba.srfs = {seq.tok_offset, seq.tok_len};
        lba.grid_size = {std::max(24u, seq.tok_len), 1, 1, 1, 1};
        lba.num_cores = 24;
        lba.split_dim = 0;
        lba.tpc_cmd_flags = kTpcFlagsFast;
        SyncToken tk_ba = p.add_tpc_grid(lba, {});
        std::vector<SyncToken> pre_terms = {tk_cv, tk_ba};

        if (valid_init) {
          const uint64_t pk_src = lw.gdn_ssm_state + uint64_t(ld_slot) * st_slot_bytes;
          TpcKernelLaunch lup;
          lup.kernel_addr = k_gdn_glue_;
          lup.tensors = {
              {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
              {pk_src,
               lw.gdn_ssm_is_bf16 ? TpcDtype::BF16 : TpcDtype::FP32,
               lw.gdn_ssm_is_bf16 ? std::array<uint32_t, 5>{128, 16, 256, 1, 1}
                                  : std::array<uint32_t, 5>{64, 32, 256, 1, 1},
               {}, 3, 0, true},
              {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 2},
              {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
              {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
              {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
              {hm_.h_gdn_st_io,
               lw.gdn_ssm_is_bf16 ? TpcDtype::BF16 : TpcDtype::FP32,
               {128, 128, 32, 1, 1}, {}, 3, 0, true},
              {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
              {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
          };
          lup.srfs = {0u, 0u, 0u, 0u, 0u, 0u, 0u, lw.gdn_ssm_is_bf16 ? 1u : 0u, 4u, 0u};
          lup.grid_size = {256u, 1, 1, 1, 1};
          lup.num_cores = 24;
          lup.split_dim = 0;
          lup.tpc_cmd_flags = kTpcFlagsFast;
          pre_terms.push_back(p.add_tpc_grid(lup, {}));
        }
        p.set_terminals(pre_terms);
        p.finalize_mode(DirectPlan::AllocMode::CACHE);
        auto [ins, _] = glue_cache_.emplace(gk_pre, std::move(p_up));
        if (sink) {
          sink->push_cached(ins->second.get());
        } else {
          ins->second->run();
        }
      }
    }
    if (sub) sub->gdn_pre += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();

    // Core 43.5 MiB Dual-Slot Ping-Pong SRAM GDN Prefill (1 shared cached plan across ALL 30 GDN layers!)
    const bool has_snap = (seq.snap_ckpt_base != 0ull && seq.snap_tok_len >= 128u &&
                           seq.snap_tok_len < seq.tok_len && (seq.snap_tok_len & 127u) == 0u);
    auto tc0 = Clock::now();
    (void)gdn_prefill_.run_chained(
        hm_.h_gdn_q, hm_.h_gdn_k, hm_.h_gdn_v, hm_.h_gdn_g, hm_.h_gdn_beta,
        hm_.h_gdn_st_io, hm_.h_gdn_st_io, hm_.h_gdn_out, seq.tok_len,
        valid_init, 0.08838834764831845f, 16u, 32u, lw.gdn_ssm_is_bf16,
        has_snap ? (seq.snap_tok_len >> 7) : 0u,
        has_snap ? hm_.h_gdn_st_snap : 0ull, sink);
    if (sub) sub->gdn_core += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();

    // Post-GDN plan: 4-Head Interleaved Gated RMSNorm + Fused Per-Row FP8 Quant -> attn_fp8/attn_sc + 4x16 pack -> lw.gdn_ssm_state[st_slot]! (CACHED!)
    const uint64_t attn_fp8 = hm_.h_attn_out;
    const uint64_t attn_sc = align256_u64(hm_.h_attn_out + uint64_t(T) * 4096ull);
    auto tpo0 = Clock::now();
    {
      sync_glue_cache_gen();
      const uint32_t fl_post = (valid_store ? 1u : 0u) |
                               (lw.gdn_gate_is_sigmoid ? 2u : 0u) |
                               (lw.gdn_ssm_is_bf16 ? 4u : 0u) | 8u;
      GlueCacheKey gk_post{
          2ull | (uint64_t(T) << 4) | (uint64_t(seq.tok_offset) << 24) | (uint64_t(seq.tok_len) << 44),
          lw.gdn_norm_w,
          lw.gdn_ssm_state,
          uint64_t(st_slot) | (uint64_t(fl_post) << 32),
      };
      auto git = glue_cache_.find(gk_post);
      if (git != glue_cache_.end()) {
        if (sink) {
          sink->push_cached(git->second.get());
        } else {
          git->second->run();
        }
      } else {
        const bool evicted_po = sink ? sink->ensure_cache_headroom_safe(512ull * 1024ull)
                                     : rt_.ensure_hbm_cache_headroom(512ull * 1024ull);
        if (evicted_po) {
          sync_glue_cache_gen();
        }
        auto p_up = std::make_unique<DirectPlan>(rt_, "q4_pf_gdn_post");
        DirectPlan& p = *p_up;
        TpcKernelLaunch ln;
        ln.kernel_addr = k_gdn_norm_fp8_;
        ln.tensors = {
            {hm_.h_qkvz_ba, TpcDtype::BF16, {12416, T, 1, 1, 1}, {}, 2, 0, true},
            {lw.gdn_norm_w, TpcDtype::FP32, {128, 1, 1, 1, 1}, {}, 1},
            {hm_.h_gdn_out, TpcDtype::BF16, {128, 32, seq.tok_len, 1, 1}, {}, 3, 0, true},
            {attn_fp8, TpcDtype::FP8_143, {4096, T, 1, 1, 1}, {}, 2, 0, true},
            {attn_sc, TpcDtype::FP32, {T, 1, 1, 1, 1}, {}, 1},
        };
        ln.srfs = {seq.tok_offset, seq.tok_len, lw.gdn_gate_is_sigmoid ? 1u : 0u,
                   f2u(cfg_.rms_norm_eps), f2u(cfg_.fp8_max)};
        ln.grid_size = {seq.tok_len, 1, 1, 1, 1};
        ln.num_cores = 24;
        ln.split_dim = 0;
        ln.tpc_cmd_flags = kTpcFlagsFirst;
        SyncToken tk_ln = p.add_tpc_grid(ln, {});
        std::vector<SyncToken> post_terms = {tk_ln};

        if (valid_store) {
          const uint64_t pk_dst = lw.gdn_ssm_state + uint64_t(st_slot) * st_slot_bytes;
          TpcKernelLaunch lpk;
          lpk.kernel_addr = k_gdn_glue_;
          lpk.tensors = {
              {hm_.h_gdn_st_io,
               lw.gdn_ssm_is_bf16 ? TpcDtype::BF16 : TpcDtype::FP32,
               {128, 128, 32, 1, 1}, {}, 3, 0, true},
              {pk_dst,
               lw.gdn_ssm_is_bf16 ? TpcDtype::BF16 : TpcDtype::FP32,
               lw.gdn_ssm_is_bf16 ? std::array<uint32_t, 5>{128, 16, 256, 1, 1}
                                  : std::array<uint32_t, 5>{64, 32, 256, 1, 1},
               {}, 3, 0, true},
              {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 2},
              {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
              {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
              {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
              {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
              {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
              {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
          };
          lpk.srfs = {0u, 0u, 0u, 0u, 0u, 0u, 0u, lw.gdn_ssm_is_bf16 ? 1u : 0u, 5u, 0u};
          lpk.grid_size = {256u, 1, 1, 1, 1};
          lpk.num_cores = 24;
          lpk.split_dim = 0;
          lpk.tpc_cmd_flags = kTpcFlagsFast;
          post_terms.push_back(p.add_tpc_grid(lpk, {}));
        }
        p.set_terminals(post_terms);
        p.finalize_mode(DirectPlan::AllocMode::CACHE);
        auto [ins, _] = glue_cache_.emplace(gk_post, std::move(p_up));
        if (sink) {
          sink->push_cached(ins->second.get());
        } else {
          ins->second->run();
        }
      }
      if (has_snap) {
        if (sink) {
          sink->ensure_transient_headroom(65536ull);
        } else {
          rt_.reset_hbm_scratch();
        }
        auto ps_up = std::make_unique<DirectPlan>(rt_, "q4_pf_gdn_snap");
        DirectPlan& ps = *ps_up;
        TpcKernelLaunch lcs;
        lcs.kernel_addr = k_gdn_glue_;
        lcs.tensors = {
            {hm_.h_qkvz_ba, TpcDtype::BF16, {12416, T, 1, 1, 1}, {}, 2, 0, true},
            {seq.snap_ckpt_base + snap_gdn_conv_off_[li],
             TpcDtype::BF16, {8192, lw.gdn_st_len, 1, 1, 1}, {}, 3, 0, true},
            {lw.gdn_conv_w_t, TpcDtype::FP32, {8192, 4, 1, 1, 1}, {}, 2},
            {lw.gdn_conv_bias, TpcDtype::FP32, {lw.gdn_has_bias ? 8192u : 1u, 1, 1, 1, 1}, {}, 1},
            {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
            {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
        };
        lcs.srfs = {seq.tok_offset, seq.snap_tok_len, lw.gdn_st_len, 1u,
                    0u, 0u, 0u, 0u, 6u, f2u(cfg_.rms_norm_eps)};
        lcs.grid_size = {64u, 1, 1, 1, 1};
        lcs.num_cores = 24;
        lcs.split_dim = 0;
        lcs.tpc_cmd_flags = kTpcFlagsFirst;
        SyncToken tk_cs = ps.add_tpc_grid(lcs, {});

        TpcKernelLaunch lpk;
        lpk.kernel_addr = k_gdn_glue_;
        lpk.tensors = {
            {hm_.h_gdn_st_snap,
             lw.gdn_ssm_is_bf16 ? TpcDtype::BF16 : TpcDtype::FP32,
             {128, 128, 32, 1, 1}, {}, 3, 0, true},
            {seq.snap_ckpt_base + snap_gdn_ssm_off_[li],
             lw.gdn_ssm_is_bf16 ? TpcDtype::BF16 : TpcDtype::FP32,
             lw.gdn_ssm_is_bf16 ? std::array<uint32_t, 5>{128, 16, 256, 1, 1}
                                : std::array<uint32_t, 5>{64, 32, 256, 1, 1},
             {}, 3, 0, true},
            {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
            {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
            {hm_.h_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
        };
        lpk.srfs = {0u, 0u, 0u, 0u, 0u, 0u, 0u, lw.gdn_ssm_is_bf16 ? 1u : 0u, 5u, 0u};
        lpk.grid_size = {256u, 1, 1, 1, 1};
        lpk.num_cores = 24;
        lpk.split_dim = 0;
        lpk.tpc_cmd_flags = kTpcFlagsFast;
        SyncToken tk_pk = ps.add_tpc_grid(lpk, {});

        ps.set_terminals({tk_cs, tk_pk});
        if (sink) {
          sink->finalize_and_push_transient(std::move(ps_up));
        } else {
          ps.finalize(/*transient=*/true);
          ps.run();
        }
      }
    }
    if (sub) sub->gdn_post += std::chrono::duration<double, std::milli>(Clock::now() - tpo0).count();
  }

  // 3. GDN out_proj [2048, 4096] -> hm_.h_prev_out (3-engine prequant from fused gdn_post!)
  const uint64_t attn_fp8 = hm_.h_attn_out;
  const uint64_t attn_sc = align256_u64(hm_.h_attn_out + uint64_t(T) * 4096ull);
  auto to0 = Clock::now();
  (void)fp8_dense_.run_linear_fp8_prequant_chained(
      attn_fp8, attn_sc, lw.gdn_w_out_fp8, lw.gdn_w_out_sc, hm_.h_prev_out, T,
      4096u, 2048u, 1.0f, cfg_.fp8_max, sink);
  if (sub) sub->gdn_out += std::chrono::duration<double, std::milli>(Clock::now() - to0).count();
}

void DirectQwen4PrefillEngine::run_qsa_layer(
    uint32_t li, const DirectLayerWeights& lw, const DirectPrefillStepArgs& args,
    const std::vector<QsaSeqMeta>& qsa_meta, SubTimings* sub,
    DirectChainSink* sink) {
  using Clock = std::chrono::steady_clock;
  const uint32_t T = args.T;
  const bool unified_fp8 = lw.qsa_kv_is_fp8;
  if (unified_fp8) {
    if (lw.qsa_key_cache == 0 || lw.qsa_value_cache == 0 ||
        lw.qsa_kv_blk_sc == 0 || lw.qsa_num_kv_slots == 0) {
      throw std::runtime_error(
          "DirectQwen4PrefillEngine unified FP8 KV requires qsa_key_cache/value_cache/kv_blk_sc");
    }
  } else {
    if (lw.qsa_fp8_k == 0 || lw.qsa_fp8_v == 0 || lw.qsa_fp8_sh_blks == 0) {
      throw std::runtime_error(
          "DirectQwen4PrefillEngine requires QSA FP8 KV shadow cache (qsa_fp8_k/v)");
    }
  }
  const uint32_t sh_slots = unified_fp8 ? 0u : (lw.qsa_fp8_sh_blks * 128u + 1u);
  const uint32_t sh_trash = unified_fp8 ? 0u : (sh_slots - 1u);
  const uint32_t kv_grps = unified_fp8 ? (lw.qsa_num_kv_slots / 4u) : (lw.qsa_fp8_sh_blks * 32u);
  const uint64_t fp8_slots_addr =
      args.fp8_slot_mapping ? args.fp8_slot_mapping : args.slot_mapping;

  // 1. ONE fused FP8 W_qkv_idx [9856, 2048] -> hm_.h_qkv_idx (3-engine prequant from HC!)
  auto t0 = Clock::now();
  (void)fp8_dense_.run_linear_fp8_prequant_chained(
      hm_.h_x_fp8, hm_.h_x_sc, lw.qsa_w_qkv_idx_fp8, lw.qsa_w_qkv_idx_sc,
      hm_.h_qkv_idx, T, 2048u, 9856u, 1.0f, cfg_.fp8_max, sink);
  if (sub) sub->qsa_qkv += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

  // 2. Combined pre-SDPA plan: 24-core qk_norm_rope -> idx_q/idx_k + KV scatter (Unified FP8 or Legacy BF16+Shadow) + comp_cache!
  //    Executed as a transient scratch plan (~8 us build << 35 ms layer) so rotating 32-FIFO req_tail_id,
  //    chunked lpos_start, and transient PyTorch HPU addresses never bloat glue_cache_ / flush hbm_cache_gen_
  //    or risk 64-bit XOR key collisions!
  auto tp0 = Clock::now();
  {
    {
      if (sink) {
        sink->ensure_transient_headroom(524288ull);
      } else {
        rt_.reset_hbm_scratch();
      }
      auto p_up = std::make_unique<DirectPlan>(rt_, "q4_pf_qsa_pre");
      DirectPlan& p = *p_up;

      const uint32_t n_rb = (T + 63u) / 64u;
      TpcKernelLaunch lr;
      lr.kernel_addr = k_qk_norm_rope_;
      lr.tensors = {
          {hm_.h_qkv_idx, TpcDtype::BF16, {9856, T, 1, 1, 1}, {}, 2, 0, true},
          {lw.qsa_q_norm_w, TpcDtype::BF16, {256, 1, 1, 1, 1}, {}, 1},
          {lw.qsa_k_norm_w, TpcDtype::BF16, {256, 1, 1, 1, 1}, {}, 1},
          {hm_.h_cs, TpcDtype::FP32, {128, T, 1, 1, 1}, {}, 2},
          {hm_.h_q_rope, TpcDtype::BF16, {256, 16, T, 1, 1}, {}, 3, 0, true},
          {hm_.h_k_rope, TpcDtype::BF16, {256, 2, T, 1, 1}, {}, 3, 0, true},
          {hm_.h_gate, TpcDtype::BF16, {256, 16, T, 1, 1}, {}, 3, 0, true},
      };
      lr.srfs = {16u, 2u, T, 1u, f2u(cfg_.rms_norm_eps), 0u};
      lr.grid_size = {18u, n_rb, 1, 1, 1};
      if (n_rb >= 24u) {
        lr.num_cores = 24;
        lr.split_dim = 1;
      } else {
        lr.num_cores = 18;
        lr.split_dim = 0;
      }
      lr.tpc_cmd_flags = kTpcFlagsFirst;
      SyncToken tk_lr = p.add_tpc_grid(lr, {});

      TpcKernelLaunch lkv;
      lkv.kernel_addr = k_mrope_kv_;
      lkv.tensors = {
          {args.positions, TpcDtype::INT32, {T, args.is_mrope3 ? 3u : 1u, 1, 1, 1}, {}, 2},
          {cfg_.cos_sin_cache, TpcDtype::FP32, {64, cfg_.max_pos, 1, 1, 1}, {}, 2},
          {hm_.h_cs, TpcDtype::FP32, {128, T, 1, 1, 1}, {}, 2},
          {hm_.h_vis, TpcDtype::INT32, {T, 1, 1, 1, 1}, {}, 1},
          {hm_.h_vis, TpcDtype::INT32, {T, 1, 1, 1, 1}, {}, 1},
          {hm_.h_mrope_pos, TpcDtype::INT32, {3, T, 1, 1, 1}, {}, 2},
          {hm_.h_k_rope, TpcDtype::BF16, {512, T, 1, 1, 1}, {}, 2, 0, true},
          {hm_.h_qkv_idx, TpcDtype::BF16, {9856, T, 1, 1, 1}, {}, 2, 0, true},
          {args.slot_mapping, TpcDtype::INT32, {T, 1, 1, 1, 1}, {}, 1},
          {lw.qsa_idx_qn_w, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 1},
          {unified_fp8 ? hm_.h_dummy : lw.qsa_key_cache, TpcDtype::BF16,
           {512, unified_fp8 ? 1u : lw.qsa_num_kv_slots, 1, 1, 1}, {}, 2, 0, true},
          {unified_fp8 ? hm_.h_dummy : lw.qsa_value_cache, TpcDtype::BF16,
           {512, unified_fp8 ? 1u : lw.qsa_num_kv_slots, 1, 1, 1}, {}, 2, 0, true},
          {hm_.h_idx_q, TpcDtype::BF16, {128, 4, T, 1, 1}, {}, 3, 0, true},
          {hm_.h_idx_k, TpcDtype::BF16, {128, T, 1, 1, 1}, {}, 2, 0, true},
      };
      lkv.srfs = {1u, T, cfg_.max_pos, 1u, cfg_.mrope_sec_h, cfg_.mrope_sec_w,
                  unified_fp8 ? 0u : lw.qsa_num_kv_slots, f2u(cfg_.rms_norm_eps)};
      lkv.grid_size = {std::max(24u, T), 1, 1, 1, 1};
      lkv.num_cores = 24;
      lkv.split_dim = 0;
      lkv.tpc_cmd_flags = kTpcFlagsFast;
      SyncToken tk_kv = p.add_tpc_grid(lkv, {tk_lr});

      SyncToken tk_prev = tk_kv;
      if (unified_fp8) {
        // Unified Path-1 Lossless BF16 Active-Tail Ring + Per-Block Exact FP8 Main KV writer!
        const uint64_t tail_addr = lw.qsa_kv_tail_bf16 ? lw.qsa_kv_tail_bf16 : hm_.h_dummy;
        const uint32_t tail_cap = std::max(1u, lw.qsa_num_tail_slots);
        for (size_t si = 0; si < args.seqs.size(); ++si) {
          const auto& seq = args.seqs[si];
          if (seq.tok_len == 0) continue;
          const int32_t eff_tid = (seq.req_tail_id == -1) ? static_cast<int32_t>(si) : seq.req_tail_id;
          const uint32_t first_blk = seq.lpos_start >> 7;
          const uint32_t last_blk = (seq.lpos_start + seq.tok_len - 1u) >> 7;
          const uint32_t n_blks = last_blk - first_blk + 1u;
          TpcKernelLaunch lf8;
          lf8.kernel_addr = k_qsa_kv_fp8_blk_;
          lf8.tensors = {
              {hm_.h_k_rope, TpcDtype::BF16, {512, T, 1, 1, 1}, {}, 2, 0, true},
              {hm_.h_qkv_idx, TpcDtype::BF16, {9856, T, 1, 1, 1}, {}, 2, 0, true},
              {seq.qsa_bt_row, TpcDtype::INT32, {seq.max_blks, 1, 1, 1, 1}, {}, 1},
              {lw.qsa_key_cache, TpcDtype::FP8_143, {512, lw.qsa_num_kv_slots, 1, 1, 1}, {}, 2, 0, true},
              {lw.qsa_value_cache, TpcDtype::FP8_143, {512, lw.qsa_num_kv_slots, 1, 1, 1}, {}, 2, 0, true},
              {tail_addr, TpcDtype::BF16, {512, 2, 128, tail_cap, 1}, {}, 4, 0, true},
              {lw.qsa_kv_blk_sc, TpcDtype::FP32, {8, lw.qsa_num_blks_p1, 1, 1, 1}, {}, 2, 0, true},
          };
          lf8.srfs = {seq.tok_offset, seq.tok_len, seq.lpos_start,
                      seq.max_blks, lw.qsa_num_blks_p1, lw.qsa_num_kv_slots,
                      static_cast<uint32_t>(eff_tid), lw.qsa_num_tail_slots,
                      8704u, f2u(cfg_.fp8_max)};
          lf8.grid_size = {n_blks, 1, 1, 1, 1};
          lf8.num_cores = std::min(24u, n_blks);
          lf8.split_dim = 0;
          lf8.tpc_cmd_flags = kTpcFlagsFast;
          tk_prev = p.add_tpc_grid(lf8, {tk_prev});
        }
      } else {
        TpcKernelLaunch la0;
        la0.kernel_addr = k_qsa_glue_;
        la0.tensors = {
            {hm_.h_k_rope, TpcDtype::BF16, {512, T, 1, 1, 1}, {}, 2, 0, true},
            {hm_.h_qkv_idx, TpcDtype::BF16, {9856, T, 1, 1, 1}, {}, 2, 0, true},
            {hm_.h_qsa_part_amax, TpcDtype::FP32, {2, 24, 1, 1, 1}, {}, 2},
            {lw.qsa_fp8_k_sc, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
            {lw.qsa_fp8_v_sc, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
            {lw.qsa_fp8_k, TpcDtype::FP8_143, {512, sh_slots, 1, 1, 1}, {}, 2, 0, true},
            {lw.qsa_fp8_v, TpcDtype::FP8_143, {512, sh_slots, 1, 1, 1}, {}, 2, 0, true},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
        };
        la0.srfs = {T, sh_trash, 0u, 0u, 0u, 0u, 0u, 0u, 0u, f2u(3.0f / 240.0f), 0u, 0u};
        la0.grid_size = {24u, 1, 1, 1, 1};
        la0.num_cores = 24;
        la0.split_dim = 0;
        la0.tpc_cmd_flags = kTpcFlagsFast;
        SyncToken tk_a0 = p.add_tpc_grid(la0, {tk_kv});

        TpcKernelLaunch la1 = la0;
        la1.srfs[8] = 1u;
        la1.grid_size = {1u, 1, 1, 1, 1};
        la1.num_cores = 1;
        SyncToken tk_a1 = p.add_tpc_grid(la1, {tk_a0});

        TpcKernelLaunch la2 = la0;
        la2.tensors[2] = {fp8_slots_addr, TpcDtype::INT32, {T, 1, 1, 1, 1}, {}, 1};
        la2.srfs[8] = 2u;
        la2.srfs[9] = f2u(240.0f);
        la2.grid_size = {std::max(24u, T), 1, 1, 1, 1};
        la2.num_cores = 24;
        tk_prev = p.add_tpc_grid(la2, {tk_a1});
      }

      for (const auto& seq : args.seqs) {
        if (seq.tok_len == 0) continue;
        const uint32_t first_blk = seq.lpos_start >> 7;
        const uint32_t last_blk = (seq.lpos_start + seq.tok_len - 1u) >> 7;
        const uint32_t n_blks = last_blk - first_blk + 1u;

        const uint32_t sum_subs =
            (cfg_.qsa_hier_index && lw.qsa_comp_summary != 0ull &&
             (cfg_.qsa_hier_subs == 2u || cfg_.qsa_hier_subs == 4u))
                ? cfg_.qsa_hier_subs
                : 0u;
        const uint64_t sum_addr = sum_subs ? lw.qsa_comp_summary : lw.qsa_comp_cache;
        const uint32_t sum_dim1 = sum_subs ? sum_subs : 1u;

        TpcKernelLaunch lcp;
        lcp.kernel_addr = k_qsa_glue_;
        lcp.tensors = {
            {hm_.h_idx_k, TpcDtype::BF16, {128, T, 1, 1, 1}, {}, 2, 0, true},
            {hm_.h_mrope_pos, TpcDtype::INT32, {3, T, 1, 1, 1}, {}, 2},
            {seq.qsa_bt_row, TpcDtype::INT32, {seq.max_blks, 1, 1, 1, 1}, {}, 1},
            {lw.qsa_raw_ring, TpcDtype::BF16, {128, 4, lw.qsa_num_ring_slots, 1, 1}, {}, 3},
            {lw.qsa_pos_ring, TpcDtype::INT32, {3, 4, lw.qsa_num_ring_slots, 1, 1}, {}, 3},
            {lw.qsa_idx_kn_w, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 1},
            {cfg_.cos_sin_cache, TpcDtype::FP32, {64, cfg_.max_pos, 1, 1, 1}, {}, 2},
            {lw.qsa_comp_cache, TpcDtype::BF16, {128, 32, lw.qsa_num_blks_p1, 1, 1}, {}, 3, 0, true},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {sum_addr, TpcDtype::BF16, {128, sum_dim1, lw.qsa_num_blks_p1, 1, 1}, {}, 3, 0, true},
        };
        const bool defer_st = (seq.has_init && seq.qsa_load_slot > 0u &&
                               seq.qsa_load_slot == seq.qsa_store_slot &&
                               (seq.lpos_start & 3u) != 0u);
        const uint32_t p4 = (seq.qsa_load_slot & 0xFFFFu) | ((seq.has_init ? 1u : 0u) << 16);
        const uint32_t p5 = (seq.qsa_store_slot & 0xFFFFu) | ((lw.qsa_num_ring_slots & 0xFFFFu) << 16);
        const uint32_t p7 = cfg_.max_pos;  // Full 32-bit max_pos (handles >=4M RoPE tables!)
        const uint32_t p8 = (cfg_.mrope_sec_h & 0xFFu) | ((cfg_.mrope_sec_w & 0xFFu) << 8) |
                            (defer_st ? (1u << 16) : 0u);
        lcp.srfs = {seq.tok_offset, seq.tok_len, seq.lpos_start, seq.max_blks,
                    p4, p5, lw.qsa_num_blks_p1, p7, 4u, f2u(cfg_.rms_norm_eps), p8, sum_subs};
        const uint32_t m4_grid = defer_st ? n_blks : (n_blks + 1u);
        lcp.grid_size = {m4_grid, 1, 1, 1, 1};
        lcp.num_cores = std::min(24u, m4_grid);
        lcp.split_dim = 0;
        lcp.tpc_cmd_flags = kTpcFlagsFast;
        tk_prev = p.add_tpc_grid(lcp, {tk_prev});
        if (defer_st) {
          TpcKernelLaunch lst = lcp;
          lst.srfs[8] = 6u;
          lst.srfs[11] = 0u;
          lst.grid_size = {1u, 1, 1, 1, 1};
          lst.num_cores = 1;
          tk_prev = p.add_tpc_grid(lst, {tk_prev});
        }
        if (seq.snap_ckpt_base != 0ull && seq.snap_tok_len >= 128u &&
            seq.snap_tok_len < seq.tok_len && (seq.snap_tok_len & 127u) == 0u) {
          TpcKernelLaunch lqs = lcp;
          lqs.tensors[3] = {seq.snap_ckpt_base + snap_qsa_raw_off_[li],
                            TpcDtype::BF16, {128, 4, 1, 1, 1}, {}, 3, 0, true};
          lqs.tensors[4] = {seq.snap_ckpt_base + snap_qsa_pos_off_[li],
                            TpcDtype::INT32, {3, 4, 1, 1, 1}, {}, 3, 0, true};
          lqs.srfs[1] = seq.snap_tok_len;
          lqs.srfs[4] = 0u;
          lqs.srfs[5] = 0u | (1u << 16);  // store_slot=0, num_ring_slots=1
          lqs.srfs[8] = 6u;
          lqs.srfs[11] = 0u;
          lqs.grid_size = {1u, 1, 1, 1, 1};
          lqs.num_cores = 1;
          tk_prev = p.add_tpc_grid(lqs, {tk_prev});
        }
      }

      p.set_terminals({tk_prev});
      if (sink) {
        sink->finalize_and_push_transient(std::move(p_up));
      } else {
        p.finalize(/*transient=*/true);
        p.run();
      }
    }
  }
  if (sub) sub->qsa_pre += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();

  // 3. Per-sequence: DirectSramQsaPrefill TileMax Indexer + Cached FP8 Sparse FlashAttention + Fused Sigmoid Gate+FP8 Quant!
  const uint64_t qsa_fp8 = hm_.h_qsa_attn_out;
  const uint64_t qsa_sc = align256_u64(hm_.h_qsa_attn_out + uint64_t(T) * 4096ull);
  for (size_t si = 0; si < args.seqs.size(); ++si) {
    const auto& seq = args.seqs[si];
    if (seq.tok_len == 0) continue;
    const QsaSeqMeta& qm = qsa_meta[si];
    const uint32_t n_tiles = qm.n_tiles;
    const uint32_t T_pad = qm.T_pad;
    const uint32_t total_grps = (seq.lpos_start + seq.tok_len + 3u) / 4u;
    const uint32_t m_sel = (total_grps <= 256u) ? 256u : ((total_grps <= 512u) ? 512u : 768u);
    const uint32_t act_blks = std::max(1u, std::min(seq.max_blks,
        seq.active_blks ? seq.active_blks : ((seq.lpos_start + seq.tok_len + 127u) / 128u)));

    const uint64_t loc0_seq = hm_.h_qsa_tile_loc0 + uint64_t(qm.tile_off) * 4ull;
    const uint64_t endg_seq = hm_.h_qsa_tile_endg + uint64_t(qm.tile_off) * 4ull;
    const uint64_t qpos_seq = hm_.h_qsa_q_pos     + uint64_t(qm.qpos_off) * 4ull;

    uint64_t q_rope_seq = hm_.h_q_rope + uint64_t(seq.tok_offset) * 4096ull * 2ull;
    uint64_t idx_q_seq = hm_.h_idx_q + uint64_t(seq.tok_offset) * 512ull * 2ull;
    if (seq.tok_len < T_pad) {
      const uint32_t pad_rows = T_pad - seq.tok_len;
      if (sink) {
        sink->ensure_transient_headroom(65536ull);
      } else {
        rt_.reset_hbm_scratch();
      }
      auto pz_up = std::make_unique<DirectPlan>(rt_, "q4_pf_qsa_zpad");
      DirectPlan& pz = *pz_up;
      if (si + 1 == args.seqs.size()) {
        SyncToken t1 = pz.add_edma_memset(q_rope_seq + uint64_t(seq.tok_len) * 4096ull * 2ull,
                                          0ull, uint64_t(pad_rows) * 4096ull * 2ull, {}, 5);
        SyncToken t2 = pz.add_edma_memset(idx_q_seq + uint64_t(seq.tok_len) * 512ull * 2ull,
                                          0ull, uint64_t(pad_rows) * 512ull * 2ull, {}, 5);
        pz.set_terminals({t1, t2});
      } else {
        SyncToken c1 = pz.add_edma_copy(q_rope_seq, hm_.h_q_rope_tmp,
                                        uint64_t(seq.tok_len) * 4096ull * 2ull, {}, 5);
        SyncToken c2 = pz.add_edma_copy(idx_q_seq, hm_.h_idx_q_tmp,
                                        uint64_t(seq.tok_len) * 512ull * 2ull, {}, 5);
        SyncToken z1 = pz.add_edma_memset(hm_.h_q_rope_tmp + uint64_t(seq.tok_len) * 4096ull * 2ull,
                                          0ull, uint64_t(pad_rows) * 4096ull * 2ull, {}, 5);
        SyncToken z2 = pz.add_edma_memset(hm_.h_idx_q_tmp + uint64_t(seq.tok_len) * 512ull * 2ull,
                                          0ull, uint64_t(pad_rows) * 512ull * 2ull, {}, 5);
        pz.set_terminals({c1, c2, z1, z2});
        q_rope_seq = hm_.h_q_rope_tmp;
        idx_q_seq = hm_.h_idx_q_tmp;
      }
      if (sink) {
        sink->finalize_and_push_transient(std::move(pz_up));
      } else {
        pz.finalize(/*transient=*/true);
        pz.run();
      }
    }

    // Direct 44 MiB SRAM TileMax Indexer
    auto ti0 = Clock::now();
    (void)qsa_prefill_.run_indexer_tilemax_chained(
        idx_q_seq, lw.qsa_comp_cache, seq.qsa_bt_row,
        loc0_seq, endg_seq,
        hm_.h_qsa_out_gids, hm_.h_qsa_out_slots,
        1u, n_tiles, 128u, m_sel, act_blks, seq.max_blks,
        lw.qsa_num_blks_p1, 32u, kv_grps, /*is_packed=*/true, sink);

    if (!unified_fp8 && seq.shadow_bt_row != 0 && seq.shadow_bt_row != seq.qsa_bt_row) {
      if (sink) {
        sink->ensure_transient_headroom(65536ull);
      } else {
        rt_.reset_hbm_scratch();
      }
      auto ps_up = std::make_unique<DirectPlan>(rt_, "q4_pf_qsa_shmap");
      DirectPlan& ps = *ps_up;
      TpcKernelLaunch lm;
      lm.kernel_addr = k_qsa_glue_;
      lm.tensors = {
          {hm_.h_qsa_out_gids, TpcDtype::INT32, {m_sel, n_tiles, 1, 1, 1}, {}, 2},
          {seq.shadow_bt_row, TpcDtype::INT32, {seq.max_blks, 1, 1, 1, 1}, {}, 1},
          {hm_.h_qsa_out_slots, TpcDtype::INT32, {m_sel, n_tiles, 1, 1, 1}, {}, 2},
          {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
          {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
          {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
          {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
          {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
          {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
          {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
          {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
          {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
      };
      lm.srfs = {n_tiles, m_sel, seq.max_blks, kv_grps, 0u, 0u, 0u, 0u, 5u, 0u, 0u, 0u};
      lm.grid_size = {n_tiles, 1, 1, 1, 1};
      lm.num_cores = std::min(24u, n_tiles);
      lm.split_dim = 0;
      lm.tpc_cmd_flags = kTpcFlagsFirst;
      SyncToken tk = ps.add_tpc_grid(lm, {});
      ps.set_terminals({tk});
      if (sink) {
        sink->finalize_and_push_transient(std::move(ps_up));
      } else {
        ps.finalize(/*transient=*/true);
        ps.run();
      }
    }
    if (sub) sub->qsa_idx += std::chrono::duration<double, std::milli>(Clock::now() - ti0).count();

    // Direct 46.2 MiB Dual-Slot Ping-Pong SRAM FP8 Sparse FlashAttention (Cached!)
    auto ts0 = Clock::now();
    if (unified_fp8) {
      (void)qsa_prefill_.run_sparse_sdpa_fp8_chained(
          q_rope_seq, hm_.h_qsa_out_slots, hm_.h_qsa_out_gids, qpos_seq,
          lw.qsa_key_cache, lw.qsa_value_cache, 0ull, 0ull,
          hm_.h_qsa_sdpa_out, n_tiles, 128u, m_sel, kv_grps, 0.0625f,
          lw.qsa_kv_blk_sc, lw.qsa_num_blks_p1, sink);
    } else {
      (void)qsa_prefill_.run_sparse_sdpa_fp8_chained(
          q_rope_seq, hm_.h_qsa_out_slots, hm_.h_qsa_out_gids, qpos_seq,
          lw.qsa_fp8_k, lw.qsa_fp8_v, lw.qsa_fp8_k_sc, lw.qsa_fp8_v_sc,
          hm_.h_qsa_sdpa_out, n_tiles, 128u, m_sel, kv_grps, 0.0625f,
          0ull, 0u, sink);
    }
    if (sub) sub->qsa_sdpa += std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();

    // Apply QSA Sigmoid Gate + Fused Per-Row FP8 Quant -> qsa_fp8/qsa_sc (1 cached plan shared by ALL 10 QSA layers!)
    auto tg0 = Clock::now();
    {
      sync_glue_cache_gen();
      GlueCacheKey gk_gate{
          3ull | (uint64_t(T) << 4) | (uint64_t(T_pad) << 24) | (uint64_t(seq.tok_offset) << 44),
          seq.tok_len,
          1ull, 0ull,
      };
      auto git = glue_cache_.find(gk_gate);
      if (git != glue_cache_.end()) {
        if (sink) {
          sink->push_cached(git->second.get());
        } else {
          git->second->run();
        }
      } else {
        const bool evicted_g = sink ? sink->ensure_cache_headroom_safe(256ull * 1024ull)
                                    : rt_.ensure_hbm_cache_headroom(256ull * 1024ull);
        if (evicted_g) {
          sync_glue_cache_gen();
        }
        auto pg = std::make_unique<DirectPlan>(rt_, "q4_pf_qsa_gate");
        TpcKernelLaunch lg;
        lg.kernel_addr = k_qsa_glue_;
        lg.tensors = {
            {hm_.h_qsa_sdpa_out, TpcDtype::BF16, {4096, T_pad, 1, 1, 1}, {}, 2, 0, true},
            {hm_.h_gate, TpcDtype::BF16, {4096, T, 1, 1, 1}, {}, 2, 0, true},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {qsa_fp8, TpcDtype::FP8_143, {4096, T, 1, 1, 1}, {}, 2, 0, true},
            {qsa_sc, TpcDtype::FP32, {T, 1, 1, 1, 1}, {}, 1},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
            {hm_.h_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
        };
        lg.srfs = {seq.tok_offset, seq.tok_len, 1u, 0u, 0u, 0u, 0u, 0u, 3u, f2u(cfg_.fp8_max), 0u, 0u};
        lg.grid_size = {seq.tok_len, 1, 1, 1, 1};
        lg.num_cores = 24;
        lg.split_dim = 0;
        lg.tpc_cmd_flags = kTpcFlagsFirst;
        SyncToken tk = pg->add_tpc_grid(lg, {});
        pg->set_terminals({tk});
        pg->finalize_mode(DirectPlan::AllocMode::CACHE);
        auto [ins, _] = glue_cache_.emplace(gk_gate, std::move(pg));
        if (sink) {
          sink->push_cached(ins->second.get());
        } else {
          ins->second->run();
        }
      }
    }
    if (sub) sub->qsa_gate += std::chrono::duration<double, std::milli>(Clock::now() - tg0).count();
  }

  // 4. QSA o_proj [2048, 4096] -> hm_.h_prev_out (3-engine prequant from fused qsa_gate!)
  auto to0 = Clock::now();
  (void)fp8_dense_.run_linear_fp8_prequant_chained(
      qsa_fp8, qsa_sc, lw.qsa_w_o_fp8, lw.qsa_w_o_sc, hm_.h_prev_out, T,
      4096u, 2048u, 1.0f, cfg_.fp8_max, sink);
  if (sub) sub->qsa_o += std::chrono::duration<double, std::milli>(Clock::now() - to0).count();
}

void DirectQwen4PrefillEngine::run_moe_layer(const DirectLayerWeights& lw,
                                             uint32_t T, SubTimings* sub,
                                             DirectChainSink* sink) {
  using Clock = std::chrono::steady_clock;
  // 1. Fused FP8 W_rt_se [1408, 2048] -> hm_.h_rt_se (3-engine prequant from HC!)
  auto t0 = Clock::now();
  (void)fp8_dense_.run_linear_fp8_prequant_chained(
      hm_.h_x_fp8, hm_.h_x_sc, lw.moe_w_rt_se_fp8, lw.moe_w_rt_se_sc,
      hm_.h_rt_se, T, 2048u, 1408u, 1.0f, cfg_.fp8_max, sink);
  if (sub) sub->moe_rt += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

  // 2. 24-TPC 4-Token Packed-Uint32 Router Top-8 + 8-Way SiLU + Native-FP8 SharedExpert Quant!
  const uint64_t se_act_fp8 = hm_.h_se_act;
  const uint64_t se_act_sc = align256_u64(hm_.h_se_act + uint64_t(T) * 512ull);
  auto tr0 = Clock::now();
  {
    sync_glue_cache_gen();
    auto rit = router_se_cache_.find(T);
    if (rit != router_se_cache_.end()) {
      if (sink) {
        sink->push_cached(rit->second.get());
      } else {
        rit->second->run();
      }
    } else {
      const bool evicted = sink ? sink->ensure_cache_headroom_safe(512ull * 1024ull)
                                : rt_.ensure_hbm_cache_headroom(512ull * 1024ull);
      if (evicted) {
        sync_glue_cache_gen();
      }
      auto p = std::make_unique<DirectPlan>(rt_, "q4_pf_router_se");
      TpcKernelLaunch lr;
      lr.kernel_addr = k_router_se_;
      lr.tensors = {
          {hm_.h_rt_se, TpcDtype::BF16, {1408, T, 1, 1, 1}, {}, 2, 0, true},
          {hm_.h_topk_ids, TpcDtype::INT32, {8, T, 1, 1, 1}, {}, 2, 0, true},
          {hm_.h_topk_wt, TpcDtype::BF16, {8, T, 1, 1, 1}, {}, 2, 0, true},
          {se_act_fp8, TpcDtype::FP8_143, {512, T, 1, 1, 1}, {}, 2, 0, true},
          {se_act_sc, TpcDtype::FP32, {T, 1, 1, 1, 1}, {}, 1},
          {hm_.h_se_gate, TpcDtype::BF16, {1, T, 1, 1, 1}, {}, 2},
      };
      lr.srfs = {T, f2u(cfg_.fp8_max)};
      lr.grid_size = {std::max(24u, T), 1, 1, 1, 1};
      lr.num_cores = 24;
      lr.split_dim = 0;
      lr.tpc_cmd_flags = kTpcFlagsFirst;
      SyncToken tk = p->add_tpc_grid(lr, {});
      p->set_terminals({tk});
      p->finalize_mode(DirectPlan::AllocMode::CACHE);
      auto [ins_it, _] = router_se_cache_.emplace(T, std::move(p));
      if (sink) {
        sink->push_cached(ins_it->second.get());
      } else {
        ins_it->second->run();
      }
    }
  }
  if (sub) sub->moe_rse += std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();

  // 3+4. P2.3 Single-Stage 48 MiB SRAM Fused MoE (or 2-Stage fallback) + Overlapped SharedExpert down_proj!
  auto tm0 = Clock::now();
  const DirectSeOverlay se_ov{
      se_act_fp8, se_act_sc, lw.moe_w_se_dn_fp8, lw.moe_w_se_dn_sc, hm_.h_se_gate};
  DirectMoeRunStats mst{};
  if (sink) {
    auto tp0 = Clock::now();
    DirectMoeStepContext mctx = moe_prefill_.enqueue_prep_hist(
        hm_.h_x, hm_.h_topk_ids, hm_.h_topk_wt,
        lw.moe_w13_fp8_t, lw.moe_w13_sc,
        lw.moe_w2_fp8_t, lw.moe_w2_sc,
        hm_.h_prev_out, hm_.moe_sc, T, se_ov,
        2048u, 512u, 256u, 8u, cfg_.fp8_max, 32u, 512u,
        /*x_is_prequant=*/true,
        lw.moe_w13_sc_bf, lw.moe_w2_sc_bf, sink);
    mst.prep_us = std::chrono::duration<double, std::micro>(Clock::now() - tp0).count();

    auto td0 = Clock::now();
    DirectHostBlock moe_host = rt_.acquire_moe_host_stage();
    DirectRuntime::PdmaAsyncCopy cnt_d2h{
        mctx.s_cnt, moe_host.dev_addr, 256u * static_cast<uint32_t>(sizeof(int32_t))};
    uint64_t tk = rt_.submit_chain_async(sink->pre_h2d, sink->plans, {cnt_d2h});
    rt_.wait_fence_target(tk);
    __sync_synchronize();
    sink->reset_after_drain();
    mst.exec_us = std::chrono::duration<double, std::micro>(Clock::now() - td0).count();

    moe_prefill_.finish_after_cnt_d2h(
        mctx, static_cast<const int32_t*>(moe_host.host_ptr), sink, &mst);
  } else {
    mst = moe_prefill_.run_with_se(
        hm_.h_x, hm_.h_topk_ids, hm_.h_topk_wt,
        lw.moe_w13_fp8_t, lw.moe_w13_sc,
        lw.moe_w2_fp8_t, lw.moe_w2_sc,
        hm_.h_prev_out, hm_.moe_sc, T, se_ov,
        2048u, 512u, 256u, 8u, cfg_.fp8_max, 32u, 512u,
        /*x_is_prequant=*/true,
        lw.moe_w13_sc_bf, lw.moe_w2_sc_bf);
  }
  if (sub) {
    sub->moe_core += std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
    sub->moe_prep += mst.prep_us * 1e-3;
    sub->moe_d2h += mst.d2h_us * 1e-3;
    sub->moe_build += mst.build_us * 1e-3;
    sub->moe_exec += mst.exec_us * 1e-3;
  }
}

DirectPrefillStats DirectQwen4PrefillEngine::run_prefill_step(
    const DirectPrefillStepArgs& args) {
  using Clock = std::chrono::steady_clock;
  auto t_all0 = Clock::now();
  DirectPrefillStats st{};
  SubTimings sub{};
  SubTimings* sub_p = verbose_ ? &sub : nullptr;
  const uint32_t T = args.T;
  if (T == 0 || T > max_tokens_) {
    throw std::runtime_error("DirectQwen4PrefillEngine: T must be in 1.." +
                             std::to_string(max_tokens_));
  }

  const bool use_chain = prefill_chain_enabled();
  const uint64_t step_hbm_mark = rt_.save_hbm_scratch();
  struct StepGuard {
    DirectRuntime& r;
    uint64_t mark;
    ~StepGuard() {
      try {
        r.wait_all_async();
      } catch (...) {
      }
      r.restore_hbm_scratch(mark);
    }
  } step_guard{rt_, step_hbm_mark};

  DirectChainSink chain_sink;
  chain_sink.rt = &rt_;
  chain_sink.hbm_scratch_mark = step_hbm_mark;
  DirectChainSink* sink = use_chain ? &chain_sink : nullptr;

  std::vector<QsaSeqMeta> qsa_meta;
  auto t0 = Clock::now();
  run_prologue(args, qsa_meta, sink);
  st.other_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

  bool has_prev = false;
  const uint32_t n_layers = static_cast<uint32_t>(cfg_.layers.size());
  for (uint32_t li = 0; li < n_layers; ++li) {
    const DirectLayerWeights& lw = cfg_.layers[li];

    // Layer 1 PLE (combines L0 MoE output first!)
    if (cfg_.ple.enabled && li == cfg_.ple.layer_idx) {
      auto tp0 = Clock::now();
      run_ple_layer(args, sink);
      st.ple_ms += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
      has_prev = false;
    }

    // Attn HC (fused native-FP8 quant -> hm_.h_x_fp8 + hm_.h_x_sc, skips BF16 write!)
    {
      auto th0 = Clock::now();
      const bool use_bf_sc = (lw.attn_hc.w_up_sc_negk_bf != 0);
      (void)fp8_dense_.run_hc_combine_and_mix_chained(
          hm_.h_hyper, hm_.h_prev_out, hm_.h_prev_inj,
          lw.attn_hc.norm_w_p1, lw.attn_hc.w_di_fp8, lw.attn_hc.w_di_sc,
          lw.attn_hc.w_up_fp8, use_bf_sc ? lw.attn_hc.w_up_sc_negk_bf : lw.attn_hc.w_up_sc,
          hm_.h_x, hm_.h_prev_inj, T, has_prev, /*use_combine=*/true,
          cfg_.rms_norm_eps, cfg_.fp8_max,
          hm_.h_x_fp8, hm_.h_x_sc, /*write_bf16=*/false,
          /*native_f8=*/true, /*w_up_sc_is_bf16=*/use_bf_sc, sink);
      st.hc_ms += std::chrono::duration<double, std::milli>(Clock::now() - th0).count();
    }

    // Attention (GDN or QSA)
    if (!lw.is_qsa) {
      auto tg0 = Clock::now();
      run_gdn_layer(li, lw, args, sub_p, sink);
      st.gdn_ms += std::chrono::duration<double, std::milli>(Clock::now() - tg0).count();
    } else {
      auto tq0 = Clock::now();
      run_qsa_layer(li, lw, args, qsa_meta, sub_p, sink);
      st.qsa_ms += std::chrono::duration<double, std::milli>(Clock::now() - tq0).count();
    }

    // MLP HC (fused linear-FP8 quant -> hm_.h_x_fp8 + hm_.h_x_sc matching checkpoint MoE w13_fp8!)
    {
      auto th0 = Clock::now();
      const bool use_bf_sc = (lw.mlp_hc.w_up_sc_negk_bf != 0);
      (void)fp8_dense_.run_hc_combine_and_mix_chained(
          hm_.h_hyper, hm_.h_prev_out, hm_.h_prev_inj,
          lw.mlp_hc.norm_w_p1, lw.mlp_hc.w_di_fp8, lw.mlp_hc.w_di_sc,
          lw.mlp_hc.w_up_fp8, use_bf_sc ? lw.mlp_hc.w_up_sc_negk_bf : lw.mlp_hc.w_up_sc,
          hm_.h_x, hm_.h_prev_inj, T, /*has_prev=*/true, /*use_combine=*/true,
          cfg_.rms_norm_eps, cfg_.fp8_max,
          hm_.h_x_fp8, hm_.h_x_sc, /*write_bf16=*/false,
          /*native_f8=*/false, /*w_up_sc_is_bf16=*/use_bf_sc, sink);
      st.hc_ms += std::chrono::duration<double, std::milli>(Clock::now() - th0).count();
    }

    // MoE + SharedExpert
    {
      auto tm0 = Clock::now();
      run_moe_layer(lw, T, sub_p, sink);
      st.moe_ms += std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
    }
    has_prev = true;
  }

  // Final HC (combines last MoE output into hm_.h_hyper, outputs sample_hidden_out!)
  {
    auto th0 = Clock::now();
    const bool use_bf_sc = (cfg_.final_hc.w_up_sc_negk_bf != 0);
    (void)fp8_dense_.run_hc_combine_and_mix_chained(
        hm_.h_hyper, hm_.h_prev_out, hm_.h_prev_inj,
        cfg_.final_hc.norm_w_p1, cfg_.final_hc.w_di_fp8, cfg_.final_hc.w_di_sc,
        cfg_.final_hc.w_up_fp8, use_bf_sc ? cfg_.final_hc.w_up_sc_negk_bf : cfg_.final_hc.w_up_sc,
        args.sample_hidden_out, hm_.h_prev_inj, T, /*has_prev=*/true,
        /*use_combine=*/false, cfg_.rms_norm_eps, cfg_.fp8_max,
        0ull, 0ull, true, true, use_bf_sc, sink);
    st.hc_ms += std::chrono::duration<double, std::milli>(Clock::now() - th0).count();
  }

  // Optional 5xEDMA copy of updated hm_.h_hyper -> args.multi_hidden_out (for MTP!)
  // + zeroing of MTP trailing ring bytes in any mid-chunk checkpoint snapshots.
  const bool need_multi = (args.return_multi_hidden && args.multi_hidden_out != 0);
  bool need_mtp_snap_zero = false;
  if (snap_mtp_ring_bytes_ > 0u) {
    for (const auto& seq : args.seqs) {
      if (seq.snap_ckpt_base != 0ull && seq.snap_tok_len >= 128u &&
          seq.snap_tok_len < seq.tok_len && (seq.snap_tok_len & 127u) == 0u) {
        need_mtp_snap_zero = true;
        break;
      }
    }
  }
  if (need_multi || need_mtp_snap_zero) {
    auto te0 = Clock::now();
    if (sink) {
      sink->ensure_transient_headroom(65536ull);
    } else {
      rt_.reset_hbm_scratch();
    }
    auto pe_up = std::make_unique<DirectPlan>(rt_, "q4_pf_multi_copy");
    DirectPlan& pe = *pe_up;
    std::vector<SyncToken> terms;
    if (need_multi) {
      terms.push_back(pe.add_edma_copy(hm_.h_hyper, args.multi_hidden_out,
                                       uint64_t(T) * 8192ull * 2ull, {}, 5));
    }
    if (need_mtp_snap_zero) {
      for (const auto& seq : args.seqs) {
        if (seq.snap_ckpt_base != 0ull && seq.snap_tok_len >= 128u &&
            seq.snap_tok_len < seq.tok_len && (seq.snap_tok_len & 127u) == 0u) {
          terms.push_back(pe.add_edma_memset(
              seq.snap_ckpt_base + snap_mtp_ring_off_, 0ull, snap_mtp_ring_bytes_, {}, 1));
        }
      }
    }
    pe.set_terminals(terms);
    if (sink) {
      sink->finalize_and_push_transient(std::move(pe_up));
    } else {
      pe.finalize(/*transient=*/true);
      pe.run();
    }
    st.other_ms += std::chrono::duration<double, std::milli>(Clock::now() - te0).count();
  }

  // Final step drain (#41): executes [L39.moe_wave_plans_, Final_HC, multi_copy]!
  if (sink) {
    auto tf0 = Clock::now();
    sink->flush_and_wait();
    const double tail_ms = std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
    st.moe_ms += tail_ms;
    if (sub_p) {
      sub_p->moe_core += tail_ms;
      sub_p->moe_exec += tail_ms;
    }
  }

  st.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_all0).count();
  if (verbose_) {
    std::fprintf(
        stderr,
        "[Prefill T=%u] tot=%.1f | hc=%.1f ple=%.1f oth=%.1f | "
        "GDN=%.1f (qkvz=%.1f pre=%.1f core=%.1f post=%.1f out=%.1f) | "
        "QSA=%.1f (qkv=%.1f pre=%.1f idx=%.1f sdpa=%.1f gate=%.1f o=%.1f) | "
        "MoE=%.1f (rt=%.1f rse=%.1f core=%.1f [p=%.1f d=%.1f b=%.1f e=%.1f] se=%.1f)\n",
        T, st.total_ms, st.hc_ms, st.ple_ms, st.other_ms,
        st.gdn_ms, sub.gdn_qkvz, sub.gdn_pre, sub.gdn_core, sub.gdn_post, sub.gdn_out,
        st.qsa_ms, sub.qsa_qkv, sub.qsa_pre, sub.qsa_idx, sub.qsa_sdpa, sub.qsa_gate, sub.qsa_o,
        st.moe_ms, sub.moe_rt, sub.moe_rse, sub.moe_core,
        sub.moe_prep, sub.moe_d2h, sub.moe_build, sub.moe_exec, sub.moe_se);
  }
  return st;
}

}  // namespace vllm_direct
