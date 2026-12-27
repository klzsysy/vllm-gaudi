// SPDX-License-Identifier: Apache-2.0
// Direct 3-Engine (5xEDMA || 2xMME FP8 || 24xTPC) 40-Layer Continuous-Batched Qwen4-35B-A3B Decode Engine
// + Built-In Official 1-Layer MTP (L40) + ~10.7 MiB Pinned SRAM Small Weights & Scales + In-Place GDN/PLE/QSA!

#include "direct_qwen4_decode.hpp"

#include <algorithm>
#include <chrono>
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

inline uint32_t decode_m_bucket(uint32_t M) {
  for (uint32_t b : {1u, 2u, 4u, 8u, 12u, 16u, 24u, 32u, 48u, 64u}) {
    if (M <= b) return b;
  }
  return 64u;
}

inline uint32_t decode_m4_bucket(uint32_t M4) {
  for (uint32_t b : {4u, 8u, 16u, 32u, 48u, 64u, 96u, 128u, 192u, 256u}) {
    if (M4 <= b) return b;
  }
  return 256u;
}

inline uint32_t decode_blks_bucket(uint32_t max_blks) {
  for (uint32_t b : {16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u}) {
    if (max_blks <= b) return b;
  }
  return 8192u;
}

inline uint32_t align256(uint32_t v) { return (v + 255u) & ~255u; }

inline uint32_t choose_sdpa_v2_splits(uint32_t B, uint32_t max_groups, bool is_dense) {
  if (is_dense && max_groups <= 64u) return 1u;
  return std::max(1u, std::min(12u, 24u / std::max(1u, 2u * B)));
}

constexpr uint32_t kLmHeadTileN = 32768u;

// 0x0A = D-cache + T-cache invalidate (strictly 0 VPU LUTs across all Direct kernels -> skip L-cache inv!).
constexpr uint32_t kTpcFlagsFast = 0x0Au;
constexpr uint32_t kTpcFlagsFirst = 0x0Bu;
}  // namespace

DirectQwen4DecodeEngine::DirectQwen4DecodeEngine(
    DirectRuntime& rt, const std::string& kernel_dir,
    const DirectQwen4ModelConfig& cfg)
    : rt_(rt), cfg_(cfg) {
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

  // Load Direct 0-LUT kernels (100% zero hardware VPU LUTs -> full 80 KiB VLM, zero LUT ECC!)
  k_embed_init_   = load_dir("direct_embed_hc_init.o");
  k_quant_rows_   = load_dir("direct_fp8_quant_rows.o");
  k_epilogue_     = load_dir("direct_fp8_epilogue.o");
  k_rt_se_epi_    = load_dir("direct_fp8_rt_se_epilogue.o");
  k_hc_comb_      = load_dir("direct_hc_combine_norm_quant.o");
  k_hc_fuse_      = load_dir("direct_hc_fuse_norm_quant.o");
  k_hc_down_      = load_dir("direct_hc_down_act.o");
  k_hc_mix_       = load_dir("direct_hc_gate_mix.o");
  k_hc_mix_quant_ = load_dir("direct_hc_gate_mix_quant.o");
  k_ple_gate_     = load_dir("direct_ple_gate_add.o");
  k_mrope_kv_          = load_dir("direct_decode_scatter.o");
  k_mrope_kv_fp8_      = load_dir("direct_decode_scatter_fp8.o");
  k_state_scat_        = load_dir("direct_decode_state_scatter.o");
  k_qsa_sdpa_          = load_dir("direct_qsa_decode_sdpa.o");
  k_qsa_sdpa_v2_       = load_dir("direct_qsa_decode_sdpa_v2.o");
  k_qsa_sdpa_v2_fp8_   = load_dir("direct_qsa_decode_sdpa_v2_fp8.o");
  k_qsa_gather_kv_     = load_dir("direct_qsa_decode_gather_kv.o");
  k_qsa_gather_kv_fp8_    = load_dir("direct_qsa_decode_gather_kv_fp8.o");
  k_qsa_gather_kv_fp8_sv_ = load_dir("direct_qsa_decode_gather_kv_fp8_shared_v.o");
  k_qsa_mme_sm_           = load_dir("direct_qsa_decode_mme_softmax.o");
  k_qsa_mme_sm_fp8_       = load_dir("direct_qsa_decode_mme_softmax_fp8.o");
  k_qsa_mme_sm_sv_        = load_dir("direct_qsa_decode_mme_softmax_shared_v.o");
  k_gdn_conv_     = load_dir("direct_gdn_decode_conv.o");
  k_gdn_rec_f32_  = load_dir("direct_gdn_decode_rec_inplace.o");
  k_gdn_rec_bf16_ = load_dir("direct_gdn_decode_rec_inplace_bf16.o");
  k_qk_norm_rope_ = load_dir("direct_qk_norm_rope.o");
  k_qsa_compress_     = load_dir("direct_qsa_compress.o");
  k_qsa_hier_s1_      = load_dir("direct_qsa_hier_s1.o");
  k_qsa_hier_s1_topk_ = load_dir("direct_qsa_hier_s1_topk.o");
  k_qsa_hier_s2_      = load_dir("direct_qsa_hier_s2.o");
  k_qsa_hier_s2_topk_ = load_dir("direct_qsa_hier_s2_topk.o");
  k_ple_conv_     = load_dir("direct_ple_conv.o");
  k_vocab_argmax_ = load_dir("direct_vocab_argmax.o");
  k_lm_epilogue_argmax_ = load_dir("direct_lm_epilogue_argmax.o");
  k_mtp_advance_  = load_dir("direct_mtp_advance.o");
  k_greedy_reject_= load_dir("direct_greedy_reject.o");
  k_topkp_reject_ = load_dir("direct_topkp_reject.o");
  k_decode_prep_  = load_dir("direct_decode_prep.o");

  // Load reused verified 0-LUT Stage 0 TPC kernels (+ fast Direct plan256 toggle)
  k_qsa_idx_s1_   = load_s0("qwen4_vllm_qsa_idx_s1.o");
  k_qsa_idx_s1r_  = load_s0("qwen4_vllm_qsa_idx_s1r.o");
  k_qsa_idx_s2_   = load_s0("qwen4_vllm_qsa_idx_s2.o");
  const char* fast_p256_env = std::getenv("VLLM_QWEN4_DIRECT_FAST_PLAN256");
  use_fast_plan256_ = (fast_p256_env == nullptr || std::strcmp(fast_p256_env, "0") != 0);
  const char* fused_moe_env = std::getenv("VLLM_QWEN4_FUSED_MOE_W13_W2");
  use_fused_moe_w13_w2_ = (fused_moe_env == nullptr || std::strcmp(fused_moe_env, "0") != 0);
  if (const char* fm_min_env = std::getenv("VLLM_QWEN4_FUSED_MOE_MIN_M")) {
    int v = std::atoi(fm_min_env);
    if (v >= 1 && v <= 64) fused_moe_min_m_ = static_cast<uint32_t>(v);
  }
  if (const char* fm_mc_env = std::getenv("VLLM_QWEN4_FUSED_MOE_MAX_CNT")) {
    int v = std::atoi(fm_mc_env);
    if (v == 2 || v == 3) fused_moe_max_cnt_ = static_cast<uint32_t>(v);
  }
  k_moe_plan256_      = use_fast_plan256_ ? load_dir("direct_moe_plan256_fast.o")
                                          : load_s0("qwen4_vllm_moe_plan256.o");
  k_moe_w13_t_        = load_s0("qwen4_vllm_moe_fp8_w13_trans.o");
  k_moe_w2_t_         = load_s0("qwen4_vllm_moe_fp8_w2_trans.o");
  k_moe_w13_w2_fused_ = load_dir("direct_moe_fp8_w13_w2_fused.o");
  k_moe_sum_k_        = load_s0("qwen4_vllm_moe_sum_k.o");
  k_ple_lookup_       = load_s0("qwen4_vllm_ple_lookup_fp8.o");
  k_vocab_topk_       = load_s0("qwen4_vllm_vocab_topk_bf16.o");
  if (const char* dt_env = std::getenv("VLLM_QWEN4_DIRECT_MOE_DIRECT_TK")) {
    int v = std::atoi(dt_env);
    if (v >= 0 && v <= 64) moe_direct_tk_ = static_cast<uint32_t>(v);
  }
  const char* fused_lm_am_env = std::getenv("VLLM_QWEN4_FUSED_LM_ARGMAX");
  use_fused_lm_argmax_ = (fused_lm_am_env == nullptr || std::strcmp(fused_lm_am_env, "0") != 0);
  if (const char* sv_nk_env = std::getenv("VLLM_QWEN4_QSA_SHARED_V_NK")) {
    int v = std::atoi(sv_nk_env);
    if (v == 1024 || v == 2048) shared_v_nk_ = static_cast<uint32_t>(v);
  }

  pin_small_weights_to_sram();
  setup_sram_and_io_layout();
  cache_gen_ = rt_.hbm_cache_gen();
}

void DirectQwen4DecodeEngine::sync_cache_gen() {
  uint64_t g = rt_.hbm_cache_gen();
  if (g != cache_gen_) {
    clear_plan_cache();
    cache_gen_ = g;
  }
}

void DirectQwen4DecodeEngine::prewarm_decode_mme_shapes() {
  auto warm = [&](uint32_t M, uint32_t K, uint32_t N) {
    (void)rt_.mme_cache().get(
        {M, K, N, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
  };
  const uint32_t ple_dim = (cfg_.ple.enabled && cfg_.ple.ngram_heads > 0u)
                               ? (cfg_.ple.ngram_heads * 128u)
                               : 2048u;
  // Prewarm ALL decode_m_bucket, decode_m4_bucket, and QSA batched MME shapes so zero runtime
  // descriptor generation occurs across any batch size B=1..16 / verify width V=1..4.
  for (uint32_t m : {1u, 2u, 4u, 8u, 12u, 16u, 24u, 32u, 48u, 64u}) {
    warm(m, 8192u, 320u);    // HC down + inject
    warm(m, 256u, 8192u);    // HC up
    warm(m, 2048u, 12416u);  // GDN fused qkvz + ba
    warm(m, 2048u, 9856u);   // QSA fused qkv + idx_qk
    warm(m, 4096u, 2048u);   // GDN out_proj & QSA o_proj
    warm(m, 2048u, 1408u);   // MoE fused router + se_gate_up + se_gate
    warm(m, 512u, 2048u);    // SharedExpert down_proj
    warm(m, ple_dim, 10240u);// Layer 1 PLE fused key_proj + value_proj
    warm(m, 2048u, 2048u);   // MTP fc_embedding
    if (cfg_.lm_head_fp8 != 0) {
      warm(m, 2048u, std::min(kLmHeadTileN, cfg_.vocab_size));
      uint32_t tail_n = cfg_.vocab_size % kLmHeadTileN;
      if (tail_n != 0) warm(m, 2048u, tail_n);
    }
  }
  for (uint32_t m4 : {4u, 8u, 16u, 32u, 48u, 64u, 96u, 128u, 192u, 256u}) {
    warm(m4, 2048u, 2048u);  // MTP fc_hidden
  }
  // Prewarm Batched BF16 2xMME QSA Decode Attention shapes (Nk = 512, batch = 2 * M_sub for M_sub=2..12)!
  for (uint32_t batch : {4u, 6u, 8u, 10u, 12u, 14u, 16u, 18u, 20u, 22u, 24u}) {
    (void)rt_.mme_cache().get(
        {8u, 256u, 512u, MmeDtype::BF16, MmeDtype::BF16, false, true, 7, 7, batch});
    (void)rt_.mme_cache().get(
        {8u, 512u, 256u, MmeDtype::BF16, MmeDtype::BF16, false, false, 7, 7, batch});
  }
  // Prewarm P4'-B1 Shared-V Batched BF16 2xMME QSA shapes (M = 8*V in {16,24,32}, Nk = shared_v_nk_)!
  if (cfg_.qsa_shared_v_topk) {
    const uint32_t sv_nk = (shared_v_nk_ == 1024u) ? 1024u : 2048u;
    for (uint32_t mq : {16u, 24u, 32u}) {
      for (uint32_t batch : {2u, 4u, 6u, 8u, 10u}) {
        if (sv_nk == 1024u && batch > 8u) continue;
        (void)rt_.mme_cache().get(
            {mq, 256u, sv_nk, MmeDtype::BF16, MmeDtype::BF16, false, true, 7, 7, batch});
        (void)rt_.mme_cache().get(
            {mq, sv_nk, 256u, MmeDtype::BF16, MmeDtype::BF16, false, false, 7, 7, batch});
      }
    }
  }
}

void DirectQwen4DecodeEngine::pin_small_weights_to_sram() {
  // Pack ALL norms, conv weights, small tables, AND all ~377 dense FP8 w_scale vectors
  // (~10.7 MiB total) into top SRAM ([37.2..47.9 MiB)) -> ZERO HBM scale reads during decode!
  // After Prefill overwrites scratch SRAM, a single ~11 us 5xEDMA copy restores all pinned weights!
  struct PinItem {
    uint64_t* field;
    uint32_t bytes;
    uint64_t src_addr;
    uint64_t offset;
  };
  std::vector<PinItem> items;
  uint64_t off = 0;
  auto add = [&](uint64_t* field, uint32_t bytes) {
    if (!field || *field == 0 || bytes == 0) return;
    items.push_back({field, bytes, *field, off});
    off += align256(bytes);
  };
  auto pin_hc = [&](DirectHcWeights& hc) {
    add(&hc.norm_w_p1, 8192u * 2u);
    add(&hc.w_di_sc, 320u * 4u);
    if (hc.w_up_sc_negk_bf != 0) {
      add(&hc.w_up_sc_negk_bf, 8192u * 2u);
    } else {
      add(&hc.w_up_sc, 8192u * 4u);
    }
  };

  for (auto& lw : cfg_.layers) {
    pin_hc(lw.attn_hc);
    pin_hc(lw.mlp_hc);
    if (!lw.is_qsa) {
      add(&lw.gdn_w_qkvz_ba_sc, 12416u * 4u);
      add(&lw.gdn_w_out_sc, 2048u * 4u);
      add(&lw.gdn_conv_w_t, 4u * 8192u * 4u);
      add(&lw.gdn_conv_bias, lw.gdn_has_bias ? (8192u * 4u) : 4u);
      add(&lw.gdn_g_decay, 32u * 4u);
      add(&lw.gdn_dt_bias, 32u * 4u);
      add(&lw.gdn_norm_w, 128u * 4u);
    } else {
      add(&lw.qsa_w_qkv_idx_sc, 9856u * 4u);
      add(&lw.qsa_w_o_sc, 2048u * 4u);
      add(&lw.qsa_q_norm_w, 256u * 2u);
      add(&lw.qsa_k_norm_w, 256u * 2u);
      add(&lw.qsa_idx_qn_w, 128u * 2u);
      add(&lw.qsa_idx_kn_w, 128u * 2u);
    }
    add(&lw.moe_w_rt_se_sc, 1408u * 4u);
    add(&lw.moe_w_se_dn_sc, 2048u * 4u);
  }
  pin_hc(cfg_.final_hc);
  if (cfg_.ple.enabled) {
    add(&cfg_.ple.w_kv_sc, 10240u * 4u);
    add(&cfg_.ple.norm_k_w_p1, 8192u * 2u);
    add(&cfg_.ple.norm_q_w_p1, 8192u * 2u);
    add(&cfg_.ple.norm_c_w_p1, 8192u * 2u);
    add(&cfg_.ple.conv_w_t, 4u * 8192u * 4u);
    add(&cfg_.ple.shard_scales, cfg_.ple.num_shards * 4u);
    add(&cfg_.ple.mult_u32, 3u * 2u * 4u);
    add(&cfg_.ple.sizes_i32, cfg_.ple.ngram_heads * 4u);
    add(&cfg_.ple.recips_u32, cfg_.ple.ngram_heads * 4u);
    add(&cfg_.ple.offsets_i32, cfg_.ple.ngram_heads * 4u);
  }
  if (cfg_.mtp.enabled) {
    add(&cfg_.mtp.enorm_w_p1, 2048u * 2u);
    add(&cfg_.mtp.hnorm_w_p1, 8192u * 2u);
    add(&cfg_.mtp.fc_emb_sc, 2048u * 4u);
    add(&cfg_.mtp.fc_hid_sc, 2048u * 4u);
    pin_hc(cfg_.mtp.layer.attn_hc);
    pin_hc(cfg_.mtp.layer.mlp_hc);
    add(&cfg_.mtp.layer.qsa_w_qkv_idx_sc, 9856u * 4u);
    add(&cfg_.mtp.layer.qsa_w_o_sc, 2048u * 4u);
    add(&cfg_.mtp.layer.qsa_q_norm_w, 256u * 2u);
    add(&cfg_.mtp.layer.qsa_k_norm_w, 256u * 2u);
    add(&cfg_.mtp.layer.qsa_idx_qn_w, 128u * 2u);
    add(&cfg_.mtp.layer.qsa_idx_kn_w, 128u * 2u);
    add(&cfg_.mtp.layer.moe_w_rt_se_sc, 1408u * 4u);
    add(&cfg_.mtp.layer.moe_w_se_dn_sc, 2048u * 4u);
    pin_hc(cfg_.mtp.final_hc);
  }

  pinned_bytes_ = align256(static_cast<uint32_t>(off));
  if (pinned_bytes_ == 0) return;

  DirectHbmBlock hbm_bk = rt_.alloc_hbm(pinned_bytes_, 256);
  pinned_hbm_backup_ = hbm_bk.dev_addr;
  pinned_sram_base_ = (rt_.sram_base() + rt_.sram_usable() - pinned_bytes_) & ~255ull;

  rt_.reset_hbm_scratch();
  DirectPlan p(rt_, "pin_small_weights");
  std::vector<EdmaCopyItem> gather_items;
  gather_items.reserve(items.size());
  for (auto& it : items) {
    gather_items.push_back({it.src_addr, pinned_hbm_backup_ + it.offset, it.bytes, false});
    *it.field = pinned_sram_base_ + it.offset;
  }
  SyncToken tk_g = p.add_edma_batch(gather_items, {});
  SyncToken tk_s = p.add_edma_copy(pinned_hbm_backup_, pinned_sram_base_, pinned_bytes_, {tk_g}, 5);
  p.set_terminals({tk_s});
  p.finalize(/*transient=*/true);
  p.run();
  sram_weights_dirty_ = false;
}

void DirectQwen4DecodeEngine::setup_sram_and_io_layout() {
  constexpr uint64_t MiB = 1024ull * 1024ull;
  uint64_t cur = rt_.sram_base();
  auto salloc = [&](uint64_t bytes) -> uint64_t {
    uint64_t p = (cur + 255ull) & ~255ull;
    cur = p + bytes;
    if (cur > pinned_sram_base_) {
      throw std::runtime_error("DirectQwen4DecodeEngine: SRAM layout overflow into pinned weights");
    }
    return p;
  };

  // Persistent across layers inside a decode chain (~5 MiB total!)
  sm_.s_hyper     = salloc(64ull * 8192ull * 2ull);   // 1.0 MiB
  sm_.s_block_out = salloc(64ull * 2048ull * 2ull);   // 0.25 MiB (MTP fc_emb)
  sm_.s_inj       = salloc(64ull * 4ull * 2ull);      // 512 B
  sm_.s_xn_bf16   = salloc(64ull * 8192ull * 2ull);   // 1.0 MiB
  sm_.s_xn_fp8    = salloc(64ull * 8192ull);          // 0.5 MiB
  sm_.s_xn_sc     = salloc(64ull * 4ull);             // 256 B
  sm_.s_di_raw    = salloc(64ull * 320ull * 2ull);    // 40 KiB
  sm_.s_down_fp8  = salloc(64ull * 256ull);           // 16 KiB
  sm_.s_down_sc   = salloc(64ull * 4ull);             // 256 B
  sm_.s_up_raw    = salloc(64ull * 8192ull * 2ull);   // 1.0 MiB
  sm_.s_x         = salloc(64ull * 2048ull * 2ull);   // 0.25 MiB
  sm_.s_x_fp8     = salloc(64ull * 2048ull);          // 0.125 MiB
  sm_.s_x_sc      = salloc(64ull * 4ull);             // 256 B
  sm_.s_cs        = salloc(64ull * 128ull * 4ull);    // 32 KiB
  sm_.s_vis       = salloc(64ull * 4ull);             // 256 B
  sm_.s_mrope_pos = salloc(64ull * 3ull * 4ull);      // 768 B
  sm_.s_attn_out  = salloc(64ull * 4096ull * 2ull);   // 0.5 MiB
  sm_.s_attn_fp8  = salloc(64ull * 4096ull);          // 0.25 MiB
  sm_.s_attn_sc   = salloc(64ull * 4ull);             // 256 B
  sm_.s_o_raw     = salloc(64ull * 2048ull * 2ull);   // 0.25 MiB
  sm_.s_dummy     = salloc(4096ull);

  // Union scratch arena for GDN / QSA / PLE / MoE / MTP (disjoint within each block!)
  // Keep MoE outputs (s_se_act_sc, s_se_gate, s_se_dn_raw, s_moe_ys) disjoint from
  // PLE scratch only until PLE's first combine finishes — actually MoE sits at blk_base [0..3.5 MiB)
  // and PLE sits at blk_base + 4.0 MiB so lc (mode 3) + lp can even overlap safely!
  const uint64_t blk_base = cur;

  // --- GDN Scratch (~4.0 MiB, no conv_post needed!) ---
  cur = blk_base;
  sm_.s_qkvz_raw  = salloc(64ull * 12416ull * 2ull);  // 1.52 MiB
  sm_.s_qkv       = salloc(64ull * 8192ull * 2ull);   // 1.0 MiB
  sm_.s_qkv_conv  = salloc(64ull * 8192ull * 2ull);   // 1.0 MiB
  sm_.s_z         = salloc(64ull * 4096ull * 2ull);   // 0.5 MiB
  sm_.s_ba        = salloc(64ull * 64ull * 2ull);     // 8 KiB

  // --- QSA Scratch (live inputs first, then disjoint pre-SDPA scratch / 24.7 MiB 2xMME SDPA arena!) ---
  // s_qkvz_raw ends at blk_base + 1.52 MiB, so placing live SDPA inputs at blk_base + 1.6 MiB
  // leaves ~29.1 MiB contiguous SRAM for ping-pong 2xMME K/V tiles!
  cur = blk_base + 1638400ull;  // blk_base + 1.5625 MiB (> 64 * 12416 * 2 = 1589248 B)
  sm_.s_q_rope    = salloc(64ull * 16ull * 256ull * 2ull);  // 0.50 MiB (live during SDPA)
  sm_.s_gate      = salloc(64ull * 16ull * 256ull * 2ull);  // 0.50 MiB (live during SDPA)
  sm_.s_sel_gids  = salloc(64ull * 512ull * 4ull);          // 0.125 MiB (live during SDPA)
  const uint64_t qsa_sdpa_base = cur;  // ~blk_base + 2.69 MiB

  // Pre-SDPA QSA scratch (dead before SDPA starts -> safely aliased with SDPA arena!)
  cur = qsa_sdpa_base;
  sm_.s_qkv_idx   = salloc(64ull * 9856ull * 2ull);
  sm_.s_k_rope    = salloc(64ull * 2ull * 256ull * 2ull);
  sm_.s_idx_q     = salloc(64ull * 4ull * 128ull * 2ull);
  sm_.s_idx_k     = salloc(64ull * 128ull * 2ull);
  sm_.s_comp_blk  = salloc(16ull * 32ull * 128ull * 2ull);
  sm_.s_phys_blk  = salloc(16ull * 4ull);
  sm_.s_ring_k    = salloc(64ull * 4ull * 128ull * 2ull);
  sm_.s_ring_p    = salloc(64ull * 4ull * 3ull * 4ull);

  // SDPA v2 scratch (M == 1 or dense M <= 8, aliased at qsa_sdpa_base)
  cur = qsa_sdpa_base;
  sm_.s_part_o    = salloc(8ull * 16ull * 12ull * 256ull * 4ull);  // 1.50 MiB
  sm_.s_part_ml   = salloc(8ull * 16ull * 12ull * 2ull * 4ull);

  // Batched BF16 2xMME QSA Decode Attention ping-pong arena (M_sub <= 12, batch <= 24, Nk = 512 -> 24.7 MiB!)
  cur = qsa_sdpa_base;
  sm_.s_qsa_k[0]    = salloc(24ull * 512ull * 256ull * 2ull);  // 6.00 MiB
  sm_.s_qsa_v[0]    = salloc(24ull * 512ull * 256ull * 2ull);  // 6.00 MiB
  sm_.s_qsa_k[1]    = salloc(24ull * 512ull * 256ull * 2ull);  // 6.00 MiB
  sm_.s_qsa_v[1]    = salloc(24ull * 512ull * 256ull * 2ull);  // 6.00 MiB
  sm_.s_qsa_s_raw   = salloc(24ull * 8ull * 512ull * 2ull);    // 192 KiB
  sm_.s_qsa_p_bf16  = salloc(24ull * 8ull * 512ull * 2ull);    // 192 KiB
  sm_.s_qsa_o_tile  = salloc(24ull * 8ull * 256ull * 2ull);    // 96 KiB
  sm_.s_qsa_o_acc   = salloc(24ull * 8ull * 256ull * 4ull);    // 192 KiB
  sm_.s_qsa_mask[0] = salloc(12ull * 512ull * 2ull);           // 12 KiB
  sm_.s_qsa_mask[1] = salloc(12ull * 512ull * 2ull);           // 12 KiB
  sm_.s_qsa_ml      = salloc(24ull * 8ull * 2ull * 4ull);      // 1.5 KiB
  sm_.s_qsa_alpha   = salloc(24ull * 8ull * 4ull);             // 768 B

  // 2-level hierarchical QSA Decode Indexer scratch aliased cleanly inside s_qsa_v[0] (6 MiB arena,
  // starting at qsa_sdpa_base + 6 MiB -> strictly disjoint from s_idx_q and all pre-SDPA scratch
  // at qsa_sdpa_base + [0..1.54 MiB), s_q_rope/s_gate/s_sel_gids, and unused until Step 7 SDPA!):
  // 384 KiB + 24 KiB (padded to 64 KiB) + 3.0 MiB = 3.44 MiB <= 6.0 MiB.
  sm_.s_hier_coarse_scores = sm_.s_qsa_v[0];
  sm_.s_hier_cand_blks     = sm_.s_qsa_v[0] + 384ull * 1024ull;
  sm_.s_hier_fine_scores   = sm_.s_qsa_v[0] + 448ull * 1024ull;

  // Cached lm_head ping-pong scratch (2 x [64, 32768] BF16 = 8 MiB + 32 KiB fused argmax partials, aliased over blk_base)
  cur = blk_base;
  sm_.s_lm_y[0]   = salloc(64ull * uint64_t(kLmHeadTileN) * 2ull);
  sm_.s_lm_y[1]   = salloc(64ull * uint64_t(kLmHeadTileN) * 2ull);
  sm_.s_lm_part_v = salloc(64ull * 64ull * 4ull);
  sm_.s_lm_part_i = salloc(64ull * 64ull * 4ull);

  // --- MoE Scratch (~3.5 MiB, at blk_base) ---
  cur = blk_base;
  sm_.s_rt_se_raw   = salloc(64ull * 1408ull * 2ull);
  sm_.s_router_f32  = salloc(64ull * 256ull * 4ull);
  sm_.s_topk_ids    = salloc(64ull * 8ull * 4ull);
  sm_.s_topk_wt     = salloc(64ull * 8ull * 4ull);
  sm_.s_se_act_fp8  = salloc(64ull * 512ull);
  sm_.s_se_act_sc   = salloc(64ull * 4ull);
  sm_.s_se_gate     = salloc(64ull * 2ull);
  sm_.s_se_dn_raw   = salloc(64ull * 2048ull * 2ull);
  sm_.s_u_exp       = salloc(257ull * 4ull);
  sm_.s_u_tok       = salloc(256ull * 128ull * 4ull);
  sm_.s_w13_q       = salloc(24ull * 128ull * 4ull);
  sm_.s_w2_q        = salloc(24ull * 128ull * 4ull);
  sm_.s_moe_act_fp8 = salloc(64ull * 8ull * 512ull);
  sm_.s_moe_act_sc  = salloc(64ull * 8ull * 2ull * 4ull);
  sm_.s_moe_ys      = salloc(64ull * 8ull * 2048ull * 2ull); // 2.0 MiB
  sm_.s_routed_out  = salloc(64ull * 2048ull * 2ull);
  const uint64_t moe_end = cur;

  // --- PLE Scratch (~6.0 MiB, strictly past moe_end so L0 MoE outputs & PLE lookup NEVER alias!) ---
  cur = std::max<uint64_t>(blk_base + uint64_t(4) * MiB, moe_end);
  sm_.s_ple_emb      = salloc(64ull * 2048ull * 2ull);  // 256 KiB
  sm_.s_ple_emb_fp8  = salloc(64ull * 2048ull);         // 128 KiB
  sm_.s_ple_emb_sc   = salloc(64ull * 4ull);
  sm_.s_ple_kv       = salloc(64ull * 10240ull * 2ull); // 1.25 MiB
  sm_.s_ple_gated    = salloc(64ull * 8192ull * 2ull);  // 1.0 MiB
  sm_.s_ple_conv_in  = salloc(64ull * 8192ull * 2ull);  // 1.0 MiB
  sm_.s_ple_conv_out = salloc(64ull * 8192ull * 2ull);  // 1.0 MiB
  sm_.s_ple_hist     = salloc(64ull * 2ull * 4ull);     // 512 B

  // --- MTP Pre-FC Scratch (~3.5 MiB, aliased over blk_base) ---
  cur = blk_base;
  sm_.s_mtp_enorm  = salloc(64ull * 2048ull * 2ull);
  sm_.s_mtp_hnorm  = salloc(64ull * 8192ull * 2ull);
  sm_.s_mtp_fc_fp8 = salloc(256ull * 2048ull);
  sm_.s_mtp_fc_sc  = salloc(256ull * 4ull);
  sm_.s_mtp_fc_raw = salloc(256ull * 2048ull * 2ull);

  // Fixed-address HBM I/O block (~3.6 MiB, cached in DirectRuntime persistent hbm_shared!)
  DirectHbmBlock iob = rt_.acquire_decode_io_block(6ull * MiB);
  uint64_t ic = iob.dev_addr;
  auto ialloc = [&](uint64_t bytes) -> uint64_t {
    uint64_t p = (ic + 255ull) & ~255ull;
    ic = p + bytes;
    return p;
  };
  io_.base            = iob.dev_addr;
  io_.input_ids       = ialloc(2ull * 64ull * 4ull);     // row0=input_ids[64], row1=mtp_tok[64] (+256B)
  io_.mtp_tok         = io_.input_ids + 64ull * 4ull;
  io_.inputs_embeds   = ialloc(64ull * 2048ull * 2ull);
  io_.positions       = ialloc(3ull * 64ull * 4ull);
  io_.slot_mapping    = ialloc(64ull * 4ull);
  io_.qsa_bt          = ialloc(16ull * 8192ull * 4ull);  // 512 KiB (up to 1M ctx x 16 seqs!)
  io_.qsa_lpos        = ialloc(64ull * 4ull);
  io_.gdn_load        = ialloc(4ull * 16ull * 4ull);     // 4 GDN groups x 16 seqs (stride 64B/group!)
  io_.gdn_store       = ialloc(4ull * 64ull * 4ull);     // 4 GDN groups x 64 toks (stride 256B/group!)
  // Contiguous [16, 4] load block: row0=qsa_load, row1=ple_load, row2=mtp_qsa_load, row3=prep_delta
  io_.qsa_load        = ialloc(4ull * 16ull * 4ull);
  io_.ple_load        = io_.qsa_load + 16ull * 4ull;
  io_.mtp_qsa_load    = io_.qsa_load + 32ull * 4ull;
  io_.prep_delta      = io_.qsa_load + 48ull * 4ull;
  // Contiguous [64, 4] store block: row0=qsa_store, row1=ple_store, row2=mtp_qsa_store, row3=prep_draft_toks
  io_.qsa_store       = ialloc(4ull * 64ull * 4ull);
  io_.ple_store       = io_.qsa_store + 64ull * 4ull;
  io_.mtp_qsa_store   = io_.qsa_store + 128ull * 4ull;
  io_.prep_draft_toks = io_.qsa_store + 192ull * 4ull;
  // Contiguous 1024B host-written meta block -> ONE H2D copy!
  io_.host_meta_base    = ialloc(256ull * 4ull);
  io_.rej_num_drafts    = io_.host_meta_base;
  io_.ple_has_init      = io_.host_meta_base + 16ull * 4ull;
  io_.ple_act_lens      = io_.host_meta_base + 32ull * 4ull;
  io_.mtp_scratch_slots = io_.host_meta_base + 48ull * 4ull;
  io_.req_tail_ids      = io_.host_meta_base + 240ull * 4ull;
  io_.row_id_0_63       = ialloc(64ull * 4ull);
  io_.topkp_row_out     = ialloc(4ull * 64ull * 4ull);
  {
    int32_t row_ids[64];
    for (int32_t i = 0; i < 64; ++i) row_ids[i] = i;
    rt_.h2d_sync(io_.row_id_0_63, row_ids, sizeof(row_ids));
  }
  io_.prev_multi_h    = ialloc(64ull * 8192ull * 2ull);
  io_.sample_out      = ialloc(64ull * 2048ull * 2ull);
  io_.sample_b        = ialloc(16ull * 2048ull * 2ull);
  io_.multi_out       = ialloc(64ull * 8192ull * 2ull);
  io_.prep_packed     = ialloc(8192ull * 4ull);
  io_.target_argmax   = ialloc(64ull * 4ull);
  io_.argmax_part_v   = ialloc(64ull * 64ull * 4ull);
  io_.argmax_part_i   = ialloc(64ull * 64ull * 4ull);
  io_.last_idx        = ialloc(64ull * 4ull);
  io_.mtp_cur_pos     = ialloc(64ull * 4ull);
  io_.mtp_cur_qsa_pos = ialloc(64ull * 4ull);
  io_.mtp_draft_out   = ialloc(64ull * 4ull);
  io_.rej_sampled     = ialloc(64ull * 4ull);
  io_.rej_num_valid   = ialloc(64ull * 4ull);
  io_.rej_safe_idx    = ialloc(64ull * 4ull);
  io_.mtp_ids_tmp     = ialloc(64ull * 4ull);
  io_.mtp_pos_tmp     = ialloc(3ull * 64ull * 4ull);

  // Large HBM scratch (QSA indexer scratch up to 1M ctx: [64, 262144] FP32 = 64 MiB + 32 MiB cand)
  uint64_t hsc = rt_.ensure_data_scratch_hbm(96ull * MiB);
  io_.h_ssm_post      = hsc;
  io_.h_ple_conv_post = hsc;
  io_.h_idx_scratch   = hsc;                     // up to 64 MiB ([64, 262144] FP32)
  io_.h_idx_cand_s    = hsc + 64ull * MiB;       // 16 MiB ([64, 24, 512] FP32 = 3 MiB)
  io_.h_idx_cand_g    = hsc + 80ull * MiB;       // 16 MiB ([64, 24, 512] I32 = 3 MiB)

  // Double-buffered async staging slots (2 x 256 KiB Host PMMU + 2 x 256 KiB persistent HBM, cached!)
  async_host_ring_ = rt_.acquire_decode_async_host_ring(uint64_t(kAsyncSlots) * kAsyncHostSlotBytes);
  std::memset(async_host_ring_.host_ptr, 0, uint64_t(kAsyncSlots) * kAsyncHostSlotBytes);
  auto [async_slot0, async_slot1] = rt_.acquire_decode_async_slots(256ull * 1024ull);
  async_plan_hbm_[0] = async_slot0;
  async_plan_hbm_[1] = async_slot1;
  for (uint32_t s = 0; s < kAsyncSlots; ++s) {
    async_slot_ticket_[s] = 0;
  }
}

SyncToken DirectQwen4DecodeEngine::emit_hc(
    DirectPlan& plan, const DirectHcWeights& hc, uint32_t M, uint32_t M_mme,
    const PrevSource& prev, bool use_combine, bool do_quant,
    uint64_t out_mixed_addr, uint64_t out_inj_addr, uint64_t out_hyper_copy_addr,
    uint32_t first_flags, SyncToken* out_extra_term, bool native_f8) {
  const uint32_t row_cores = std::min(24u, M);

  // 1. Super-Fused [prev epilogue / MoE sum_k+SE] + HC Combine + Grouped Gemma RMSNorm + FP8 quant!
  TpcKernelLaunch l1;
  l1.kernel_addr = k_hc_fuse_;
  const bool has_o = (prev.mode == 1u || prev.mode == 2u || prev.mode == 4u);
  const bool has_sc = (prev.mode == 1u || prev.mode == 2u);
  const bool has_moe = (prev.mode == 2u);
  l1.tensors = {
      {sm_.s_hyper, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
      {prev.mode != 0u ? sm_.s_inj : sm_.s_dummy, TpcDtype::BF16, {4, prev.mode != 0u ? M : 1u, 1, 1, 1}, {}, 2},
      {hc.norm_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
      {has_o ? prev.raw_o : sm_.s_dummy, TpcDtype::BF16, {2048, has_o ? M_mme : 1u, 1, 1, 1}, {}, 2},
      {has_sc ? prev.x_sc : sm_.s_dummy, TpcDtype::FP32, {has_sc ? M_mme : 1u, 1, 1, 1, 1}, {}, 1},
      {has_sc ? prev.w_sc : sm_.s_dummy, TpcDtype::FP32, {has_sc ? 2048u : 1u, 1, 1, 1, 1}, {}, 1},
      {has_moe ? sm_.s_moe_ys : sm_.s_dummy, TpcDtype::BF16, {2048, has_moe ? 8u : 1u, has_moe ? M : 1u, 1, 1}, {}, 3},
      {has_moe ? sm_.s_se_gate : sm_.s_dummy, TpcDtype::BF16, {1, has_moe ? M : 1u, 1, 1, 1}, {}, 2},
      {sm_.s_xn_bf16, TpcDtype::BF16, {8192, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_xn_fp8, TpcDtype::FP8_143, {8192, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_xn_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
  };
  l1.srfs = {M, prev.mode, f2u(cfg_.rms_norm_eps), f2u(cfg_.fp8_max)};
  l1.grid_size = {M, 1, 1, 1, 1};
  l1.num_cores = row_cores;
  l1.split_dim = 0;
  l1.tpc_cmd_flags = first_flags;
  SyncToken tk1 = plan.add_tpc_grid(l1, prev.waits);

  // Optional parallel 5xEDMA copy of updated s_hyper -> multi_hidden_out (for final HC MTP output!)
  SyncToken tk_hcopy{};
  if (out_hyper_copy_addr != 0) {
    tk_hcopy = plan.add_edma_copy(sm_.s_hyper, out_hyper_copy_addr,
                                  uint64_t(M) * 8192ull * 2ull, {tk1}, 5);
  }

  // 2. MME FP8 W_di [320, 8192]
  const MmeGemmProgram& p_di = rt_.mme_cache().get(
      {M_mme, 8192u, 320u, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
  SyncToken tk2 = plan.add_mme_gemm_batch_progs(
      {{&p_di, sm_.s_xn_fp8, hc.w_di_fp8, sm_.s_di_raw, 0}}, {tk1});

  // 3. TPC down SiLU+FP8 + inject 2*sigmoid (exact M active cores -> ZERO idle cores!)
  TpcKernelLaunch l3;
  l3.kernel_addr = k_hc_down_;
  l3.tensors = {
      {sm_.s_di_raw, TpcDtype::BF16, {320, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_xn_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
      {hc.w_di_sc, TpcDtype::FP32, {320, 1, 1, 1, 1}, {}, 1},
      {sm_.s_down_fp8, TpcDtype::FP8_143, {256, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_down_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
      {use_combine ? out_inj_addr : sm_.s_dummy, TpcDtype::BF16, {4, use_combine ? M : 1u, 1, 1, 1}, {}, 2},
  };
  l3.srfs = {0u, M, use_combine ? 1u : 0u, f2u(0.25f), f2u(cfg_.fp8_max)};
  l3.grid_size = {M, 1, 1, 1, 1};
  l3.num_cores = row_cores;
  l3.split_dim = 0;
  l3.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk3 = plan.add_tpc_grid(l3, {tk2});

  // 4. MME FP8 W_up [8192, 256]
  const MmeGemmProgram& p_up = rt_.mme_cache().get(
      {M_mme, 256u, 8192u, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
  SyncToken tk4 = plan.add_mme_gemm_batch_progs(
      {{&p_up, sm_.s_down_fp8, hc.w_up_fp8, sm_.s_up_raw, 0}}, {tk3});

  // 5. Fused TPC Sigmoid Gate + 4-Stream Mean Mix + Per-Row FP8 Quant (eliminates 80x quant_rows!)
  TpcKernelLaunch l5;
  l5.kernel_addr = k_hc_mix_quant_;
  const bool write_bf16 = (!do_quant && out_mixed_addr != 0);
  const bool use_bf_sc = (hc.w_up_sc_negk_bf != 0);
  const uint32_t l5_flags = (do_quant ? 1u : 0u) | (native_f8 ? 2u : 0u) | (use_bf_sc ? 4u : 0u);
  l5.tensors = {
      {sm_.s_up_raw, TpcDtype::BF16, {8192, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_down_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
      {use_bf_sc ? hc.w_up_sc_negk_bf : hc.w_up_sc,
       use_bf_sc ? TpcDtype::BF16 : TpcDtype::FP32, {8192, 1, 1, 1, 1}, {}, 1},
      {sm_.s_xn_bf16, TpcDtype::BF16, {8192, M_mme, 1, 1, 1}, {}, 2},
      {write_bf16 ? out_mixed_addr : sm_.s_dummy, TpcDtype::BF16, {2048, write_bf16 ? M : 1u, 1, 1, 1}, {}, 2},
      {do_quant ? sm_.s_x_fp8 : sm_.s_dummy, TpcDtype::FP8_143, {2048, do_quant ? M_mme : 1u, 1, 1, 1}, {}, 2},
      {do_quant ? sm_.s_x_sc : sm_.s_dummy, TpcDtype::FP32, {do_quant ? M_mme : 1u, 1, 1, 1, 1}, {}, 1},
  };
  l5.srfs = {0u, M, l5_flags, write_bf16 ? 1u : 0u, f2u(cfg_.fp8_max)};
  l5.grid_size = {M, 1, 1, 1, 1};
  l5.num_cores = row_cores;
  l5.split_dim = 0;
  l5.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk5 = plan.add_tpc_grid(l5, {tk4});
  if (out_extra_term && tk_hcopy.valid()) {
    *out_extra_term = tk_hcopy;
  }
  return tk5;
}

SyncToken DirectQwen4DecodeEngine::emit_ple_layer(
    DirectPlan& plan, uint32_t B, uint32_t V, uint32_t M_mme,
    const PrevSource& prev) {
  const uint32_t M = B * V;
  const uint32_t row_cores = std::min(24u, M);
  const DirectPleWeights& pw = cfg_.ple;

  // 1. Fused Layer 0 MoE SumK + SharedExpert Gate + HC combine into s_hyper (prev_mode = 3)!
  TpcKernelLaunch lc;
  lc.kernel_addr = k_hc_fuse_;
  lc.tensors = {
      {sm_.s_hyper, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
      {sm_.s_inj, TpcDtype::BF16, {4, M, 1, 1, 1}, {}, 2},
      {pw.norm_k_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},  // unused in mode 3
      {prev.raw_o, TpcDtype::BF16, {2048, M_mme, 1, 1, 1}, {}, 2},
      {prev.x_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
      {prev.w_sc, TpcDtype::FP32, {2048, 1, 1, 1, 1}, {}, 1},
      {sm_.s_moe_ys, TpcDtype::BF16, {2048, 8, M, 1, 1}, {}, 3},
      {sm_.s_se_gate, TpcDtype::BF16, {1, M, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::FP8_143, {8192, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
  };
  lc.srfs = {M, 3u, f2u(cfg_.rms_norm_eps), f2u(cfg_.fp8_max)};
  lc.grid_size = {M, 1, 1, 1, 1};
  lc.num_cores = row_cores;
  lc.split_dim = 0;
  lc.tpc_cmd_flags = kTpcFlagsFast;
  (void)plan.add_tpc_grid(lc, prev.waits);

  // 2. Zero-copy 2 MiB THP Host PMMU / HBM FP8 PLE Lookup (vllm_ple_lookup_fp8.o)!
  const uint32_t per_tok_hist = (V > 1u) ? 1u : 0u;
  const uint32_t hist_rows = per_tok_hist ? M : B;
  TpcKernelLaunch lp;
  lp.kernel_addr = k_ple_lookup_;
  lp.tensors = {
      {io_.input_ids, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
      {pw.history, TpcDtype::INT32, {2, pw.num_slots, 1, 1, 1}, {}, 2},
      {io_.ple_load, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1},
      {io_.ple_has_init, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1},
      {io_.ple_act_lens, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1},
      {pw.table_dev_va, TpcDtype::FP8_143, {128, pw.org_vocab_size, 1, 1, 1}, {}, 2},
      {pw.shard_scales, TpcDtype::FP32, {pw.num_shards, 1, 1, 1, 1}, {}, 1},
      {pw.mult_u32, TpcDtype::UINT32, {2, 3, 1, 1, 1}, {}, 2},
      {pw.sizes_i32, TpcDtype::INT32, {pw.ngram_heads, 1, 1, 1, 1}, {}, 1},
      {pw.recips_u32, TpcDtype::UINT32, {pw.ngram_heads, 1, 1, 1, 1}, {}, 1},
      {pw.offsets_i32, TpcDtype::INT32, {pw.ngram_heads, 1, 1, 1, 1}, {}, 1},
      {sm_.s_ple_emb, TpcDtype::BF16, {pw.ngram_heads * 128u, M, 1, 1, 1}, {}, 2},
      {sm_.s_ple_hist, TpcDtype::INT32, {2, hist_rows, 1, 1, 1}, {}, 2},
  };
  lp.srfs = {B, V, pw.num_slots, pw.org_vocab_size, pw.shard_size,
             pw.shard_recip, pw.num_shards, pw.ngram_heads,
             pw.heads_per_ngram, pw.eos_token_id, per_tok_hist};
  lp.grid_size = {pw.ngram_heads, V, B, 1, 1};
  lp.num_cores = std::min(24u, pw.ngram_heads);
  lp.split_dim = 0;
  lp.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_lp = plan.add_tpc_grid(lp, {});

  // 3. Scatter PLE history back into pw.history + quantize ple_emb [M, ple_dim] -> FP8
  TpcKernelLaunch lh;
  lh.kernel_addr = k_state_scat_;
  lh.tensors = {
      {sm_.s_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
      {io_.ple_store, TpcDtype::INT32, {hist_rows, 1, 1, 1, 1}, {}, 1},
      {sm_.s_dummy, TpcDtype::BF16, {128, 32, 1, 1, 1}, {}, 3},
      {sm_.s_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 1},
      {sm_.s_dummy, TpcDtype::BF16, {128, 32, 1, 1, 1}, {}, 3},
      {sm_.s_ple_hist, TpcDtype::INT32, {2, hist_rows, 1, 1, 1}, {}, 2},
      {pw.history, TpcDtype::INT32, {2, pw.num_slots, 1, 1, 1}, {}, 2},
  };
  lh.srfs = {2u, hist_rows, pw.num_slots, 0u, B, 1u};
  lh.grid_size = {hist_rows, 1, 1, 1, 1};
  lh.num_cores = std::min(24u, hist_rows);
  lh.split_dim = 0;
  lh.tpc_cmd_flags = kTpcFlagsFast;
  (void)plan.add_tpc_grid(lh, {tk_lp});

  const uint32_t ple_dim = pw.ngram_heads * 128u;
  TpcKernelLaunch lq;
  lq.kernel_addr = k_quant_rows_;
  lq.tensors = {
      {sm_.s_ple_emb, TpcDtype::BF16, {ple_dim, M, 1, 1, 1}, {}, 2},
      {sm_.s_ple_emb_fp8, TpcDtype::FP8_143, {ple_dim, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_ple_emb_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
  };
  lq.srfs = {0u, M, ple_dim, f2u(cfg_.fp8_max), 0u};
  lq.grid_size = {M, 1, 1, 1, 1};
  lq.num_cores = row_cores;
  lq.split_dim = 0;
  lq.tpc_cmd_flags = kTpcFlagsFast;
  // hist_rows == M (both V==1 -> B==M and V>1 -> per_tok_hist==1 -> hist_rows==M) so same M cores after lh!
  SyncToken tk_q = plan.add_tpc_grid(lq, {});

  // 4. Fused MME FP8 W_kv [10240, ple_dim] -> s_qkvz_raw -> 1-pass 24-core mode-5 dequant -> s_ple_kv!
  const MmeGemmProgram& p_kv = rt_.mme_cache().get(
      {M_mme, ple_dim, 10240u, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
  SyncToken tk_kv = plan.add_mme_gemm_batch_progs(
      {{&p_kv, sm_.s_ple_emb_fp8, pw.w_kv_fp8, sm_.s_qkvz_raw, 0}}, {tk_q});

  TpcKernelLaunch le;
  le.kernel_addr = k_epilogue_;
  le.tensors = {
      {sm_.s_qkvz_raw, TpcDtype::BF16, {10240, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_ple_emb_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
      {pw.w_kv_sc, TpcDtype::FP32, {10240, 1, 1, 1, 1}, {}, 1},
      {sm_.s_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::BF16, {1, 1, 1, 1, 1}, {}, 2},
      {sm_.s_ple_kv, TpcDtype::BF16, {10240, M, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::FP8_143, {256, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
  };
  le.srfs = {0u, 0u, M, 10240u, 5u, f2u(1.0f), f2u(cfg_.fp8_max)};
  le.grid_size = {M * 80u, 1, 1, 1, 1};
  le.num_cores = 24;
  le.split_dim = 0;
  le.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_le = plan.add_tpc_grid(le, {tk_kv});

  // 5. Fused _ple_gate (mode 0) -> s_ple_gated + s_ple_conv_in
  TpcKernelLaunch lg;
  lg.kernel_addr = k_ple_gate_;
  lg.tensors = {
      {sm_.s_hyper, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
      {sm_.s_ple_kv, TpcDtype::BF16, {10240, M, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::BF16, {4, 1, 1, 1, 1}, {}, 2},
      {pw.norm_k_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
      {pw.norm_q_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
      {pw.norm_c_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
      {sm_.s_ple_gated, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
      {sm_.s_ple_conv_in, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
  };
  lg.srfs = {M, 0u, f2u(cfg_.rms_norm_eps)};
  lg.grid_size = {M * 4u, 1, 1, 1, 1};
  lg.num_cores = std::min(24u, M * 4u);
  lg.split_dim = 0;
  lg.tpc_cmd_flags = kTpcFlagsFast;
  // tk_le strictly happens-after tk_lc (via core 0..row_cores-1 FIFO lc->lh->lq->p_kv->le);
  // waiting ONLY on {tk_le} avoids early tk_lc FENCE2 increment racing with lh's tk_lp wait!
  SyncToken tk_lg = plan.add_tpc_grid(lg, {tk_le});

  // 6. 0-LUT Direct PLE dilated conv + in-place conv_state update!
  TpcKernelLaunch lcv;
  lcv.kernel_addr = k_ple_conv_;
  lcv.tensors = {
      {sm_.s_ple_conv_in, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
      {pw.conv_state, TpcDtype::BF16, {8192, 9, pw.num_slots, 1, 1}, {}, 3},
      {pw.conv_w_t, TpcDtype::FP32, {8192, 4, 1, 1, 1}, {}, 2},
      {io_.ple_load, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1},
      {io_.ple_store, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
      {sm_.s_ple_conv_out, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
  };
  lcv.srfs = {8192u, B, V, pw.num_slots};
  lcv.grid_size = {64u, B, 1, 1, 1};
  lcv.num_cores = 24;
  lcv.split_dim = 0;
  lcv.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_lcv = plan.add_tpc_grid(lcv, {tk_lg});

  // 7. PLE residual add (mode 1): hyper += gated + conv_out
  TpcKernelLaunch la;
  la.kernel_addr = k_ple_gate_;
  la.tensors = {
      {sm_.s_hyper, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
      {sm_.s_ple_gated, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
      {sm_.s_ple_conv_out, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
      {pw.norm_k_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
      {pw.norm_q_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
      {pw.norm_c_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
      {sm_.s_dummy, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 2},
  };
  la.srfs = {M, 1u, f2u(cfg_.rms_norm_eps)};
  la.grid_size = {M * 64u, 1, 1, 1, 1};
  la.num_cores = 24;
  la.split_dim = 0;
  la.tpc_cmd_flags = kTpcFlagsFast;
  return plan.add_tpc_grid(la, {tk_lcv});
}

SyncToken DirectQwen4DecodeEngine::emit_gdn_layer(
    DirectPlan& plan, const DirectLayerWeights& lw, uint32_t B, uint32_t V,
    uint32_t M_mme, const std::vector<SyncToken>& waits) {
  const uint32_t M = B * V;
  const uint32_t row_cores = std::min(24u, M);
  const uint64_t gdn_ld_addr = io_.gdn_load + uint64_t(lw.gdn_gid & 3u) * 64ull;
  const uint64_t gdn_st_addr = io_.gdn_store + uint64_t(lw.gdn_gid & 3u) * 256ull;

  // 1. ONE fused MME FP8 W_qkvz_ba [12416, 2048] -> s_qkvz_raw (s_x_fp8 already quantized by HC!)
  const MmeGemmProgram& p_qkvz = rt_.mme_cache().get(
      {M_mme, 2048u, 12416u, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
  SyncToken tk_m1 = plan.add_mme_gemm_batch_progs(
      {{&p_qkvz, sm_.s_x_fp8, lw.gdn_w_qkvz_ba_fp8, sm_.s_qkvz_raw, 0}}, waits);

  // 2. Fused epilogue mode 4 -> s_qkv [8192, M], s_z [4096, M], s_ba [64, M]!
  TpcKernelLaunch le1;
  le1.kernel_addr = k_epilogue_;
  le1.tensors = {
      {sm_.s_qkvz_raw, TpcDtype::BF16, {12416, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_x_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
      {lw.gdn_w_qkvz_ba_sc, TpcDtype::FP32, {12416, 1, 1, 1, 1}, {}, 1},
      {sm_.s_z, TpcDtype::BF16, {4096, M, 1, 1, 1}, {}, 2},
      {sm_.s_ba, TpcDtype::BF16, {64, M, 1, 1, 1}, {}, 2},
      {sm_.s_qkv, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::FP8_143, {256, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
  };
  le1.srfs = {0u, 0u, M, 12416u, 4u, f2u(1.0f), f2u(cfg_.fp8_max)};
  le1.grid_size = {M * 97u, 1, 1, 1, 1};
  le1.num_cores = 24;
  le1.split_dim = 0;
  le1.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_le1 = plan.add_tpc_grid(le1, {tk_m1});

  // 3. 0-LUT Direct GDN Conv1d + SiLU + In-Place conv_state Update!
  TpcKernelLaunch lcv;
  lcv.kernel_addr = k_gdn_conv_;
  lcv.tensors = {
      {sm_.s_qkv, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
      {lw.gdn_conv_state, TpcDtype::BF16, {8192, lw.gdn_st_len, lw.gdn_num_slots, 1, 1}, {}, 3},
      {lw.gdn_conv_w_t, TpcDtype::FP32, {8192, 4, 1, 1, 1}, {}, 2},
      {lw.gdn_conv_bias, TpcDtype::FP32, {lw.gdn_has_bias ? 8192u : 1u, 1, 1, 1, 1}, {}, 1},
      {gdn_ld_addr, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1},
      {gdn_st_addr, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
      {sm_.s_qkv_conv, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
  };
  lcv.srfs = {8192u, B, V, lw.gdn_st_len, lw.gdn_num_slots, lw.gdn_has_bias ? 1u : 0u};
  lcv.grid_size = {64u, B, 1, 1, 1};
  lcv.num_cores = 24;
  lcv.split_dim = 0;
  lcv.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_lcv = plan.add_tpc_grid(lcv, {tk_le1});

  // 4. 0-LUT Direct In-Place GDN Recurrence + Per-Head Gated RMSNorm (ZERO h_ssm_post, ZERO lss scatter!)
  TpcKernelLaunch lr;
  lr.kernel_addr = lw.gdn_ssm_is_bf16 ? k_gdn_rec_bf16_ : k_gdn_rec_f32_;
  const TpcDtype st_dt = lw.gdn_ssm_is_bf16 ? TpcDtype::BF16 : TpcDtype::FP32;
  const std::array<uint32_t, 5> st_sz = lw.gdn_ssm_is_bf16
                                            ? std::array<uint32_t, 5>{128, 16, 256, lw.gdn_num_slots, 1}
                                            : std::array<uint32_t, 5>{64, 32, 256, lw.gdn_num_slots, 1};
  lr.tensors = {
      {lw.gdn_ssm_state, st_dt, st_sz, {}, 4},
      {sm_.s_qkv_conv, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
      {sm_.s_ba, TpcDtype::BF16, {64, M, 1, 1, 1}, {}, 2},
      {sm_.s_z, TpcDtype::BF16, {4096, M, 1, 1, 1}, {}, 2},
      {lw.gdn_g_decay, TpcDtype::FP32, {32, 1, 1, 1, 1}, {}, 1},
      {lw.gdn_dt_bias, TpcDtype::FP32, {32, 1, 1, 1, 1}, {}, 1},
      {lw.gdn_norm_w, TpcDtype::FP32, {128, 1, 1, 1, 1}, {}, 1},
      {gdn_ld_addr, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1},
      {gdn_st_addr, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
      {sm_.s_attn_out, TpcDtype::BF16, {4096, M, 1, 1, 1}, {}, 2},
  };
  lr.srfs = {B, V, 16u, 32u, lw.gdn_num_slots, f2u(cfg_.rms_norm_eps),
             lw.gdn_gate_is_sigmoid ? 1u : 0u};
  lr.grid_size = {B * 32u, 1, 1, 1, 1};
  lr.num_cores = 24;
  lr.split_dim = 0;
  lr.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_lr = plan.add_tpc_grid(lr, {tk_lcv});

  // 5. Quantize s_attn_out [M, 4096] -> MME gdn_out_proj -> s_o_raw (dequant fused into next MLP HC!)
  TpcKernelLaunch lqo;
  lqo.kernel_addr = k_quant_rows_;
  lqo.tensors = {
      {sm_.s_attn_out, TpcDtype::BF16, {4096, M, 1, 1, 1}, {}, 2},
      {sm_.s_attn_fp8, TpcDtype::FP8_143, {4096, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_attn_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
  };
  lqo.srfs = {0u, M, 4096u, f2u(cfg_.fp8_max), 0u};
  lqo.grid_size = {M, 1, 1, 1, 1};
  lqo.num_cores = row_cores;
  lqo.split_dim = 0;
  lqo.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_qo = plan.add_tpc_grid(lqo, {tk_lr});

  const MmeGemmProgram& p_out = rt_.mme_cache().get(
      {M_mme, 4096u, 2048u, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
  return plan.add_mme_gemm_batch_progs(
      {{&p_out, sm_.s_attn_fp8, lw.gdn_w_out_fp8, sm_.s_o_raw, 0}}, {tk_qo});
}

bool DirectQwen4DecodeEngine::should_use_hier_qsa(
    const DirectLayerWeights& lw, uint32_t B, uint32_t V, uint32_t max_blks) const {
  if (max_blks * 32u <= 512u) return false;
  const uint32_t hier_subs =
      (cfg_.qsa_hier_index && lw.qsa_comp_summary != 0u &&
       (cfg_.qsa_hier_subs == 2u || cfg_.qsa_hier_subs == 4u))
          ? cfg_.qsa_hier_subs
          : 0u;
  if (hier_subs == 0u) return false;
  const uint32_t cand_k = std::max(
      64u, std::min(512u, ((cfg_.qsa_hier_cand_blks + 63u) / 64u) * 64u));
  const uint32_t min_blks = std::max(cand_k + 64u, cfg_.qsa_hier_min_blks);
  return (max_blks >= min_blks) && (B <= 12u) && (V <= 4u) && (max_blks <= 8192u);
}

bool DirectQwen4DecodeEngine::should_use_shared_v_qsa(
    const DirectLayerWeights& lw, uint32_t B, uint32_t V, uint32_t max_blks) const {
  return cfg_.qsa_shared_v_topk && (V > 1u) && (V <= 4u) && lw.qsa_kv_is_fp8 &&
         should_use_hier_qsa(lw, B, V, max_blks);
}

SyncToken DirectQwen4DecodeEngine::emit_qsa_sdpa_mme_shared_v(
    DirectPlan& plan, const DirectLayerWeights& lw, uint32_t B, uint32_t V,
    uint32_t max_blks, const std::vector<SyncToken>& waits) {
  const uint32_t M = B * V;
  const uint32_t Nk = (shared_v_nk_ == 1024u) ? 1024u : 2048u;
  const uint32_t n_tiles = 2048u / Nk;  // 1 for Nk=2048 (single-shot!), 2 for Nk=1024 (ping-pong)
  const uint32_t b_max = (n_tiles == 1u) ? 5u : 4u;
  const uint32_t n_chunks = (B + b_max - 1u) / b_max;
  const uint64_t arena_base = sm_.s_qsa_k[0];
  const uint64_t arena_end = sm_.s_qsa_v[1] + 24ull * 512ull * 256ull * 2ull;  // exact 24.0 MiB QSA arena

  const uint64_t tail_addr = lw.qsa_kv_tail_bf16 ? lw.qsa_kv_tail_bf16 : sm_.s_dummy;
  const uint32_t tail_cap = std::max(1u, lw.qsa_num_tail_slots);

  SyncToken tk_last_acc{};
  uint32_t b_start = 0u;
  for (uint32_t chunk_idx = 0u; chunk_idx < n_chunks; ++chunk_idx) {
    const uint32_t rem_b = B - b_start;
    const uint32_t rem_c = n_chunks - chunk_idx;
    const uint32_t B_sub = (rem_b + rem_c - 1u) / rem_c;
    const uint32_t batch = 2u * B_sub;
    const uint32_t mq = 8u * V;
    const uint64_t q_sub_addr =
        sm_.s_q_rope + uint64_t(b_start) * 16ull * uint64_t(V) * 256ull * 2ull;

    uint64_t cur = arena_base;
    auto sub_alloc = [&](uint64_t bytes) -> uint64_t {
      uint64_t p = (cur + 255ull) & ~255ull;
      cur = p + bytes;
      if (cur > arena_end) {
        throw std::runtime_error("emit_qsa_sdpa_mme_shared_v: 24 MiB QSA SRAM arena overflow");
      }
      return p;
    };
    const uint64_t kv_bytes  = uint64_t(B_sub) * 2ull * uint64_t(Nk) * 256ull * 2ull;
    const uint64_t sp_bytes  = uint64_t(B_sub) * 2ull * uint64_t(mq) * uint64_t(Nk) * 2ull;
    const uint64_t o_bytes   = uint64_t(B_sub) * 2ull * uint64_t(mq) * 256ull * 2ull;
    const uint64_t msk_bytes = uint64_t(B_sub) * uint64_t(V) * uint64_t(Nk) * 2ull;
    const uint64_t ml_bytes  = uint64_t(B_sub) * 2ull * uint64_t(mq) * 2ull * 4ull;

    uint64_t s_k[2] = {sub_alloc(kv_bytes), 0ull};
    uint64_t s_v[2] = {sub_alloc(kv_bytes), 0ull};
    uint64_t s_mask[2] = {sub_alloc(msk_bytes), 0ull};
    uint64_t s_o_acc = sm_.s_dummy;
    uint64_t s_alpha = sm_.s_dummy;
    if (n_tiles > 1u) {
      s_k[1] = sub_alloc(kv_bytes);
      s_v[1] = sub_alloc(kv_bytes);
      s_mask[1] = sub_alloc(msk_bytes);
      s_o_acc = sub_alloc(o_bytes * 2ull);
      s_alpha = sub_alloc(uint64_t(B_sub) * 2ull * uint64_t(mq) * 4ull);
    }
    const uint64_t s_s_raw  = sub_alloc(sp_bytes);
    const uint64_t s_p_bf16 = sub_alloc(sp_bytes);
    const uint64_t s_o_tile = sub_alloc(o_bytes);
    const uint64_t s_ml     = sub_alloc(ml_bytes);

    const MmeGemmProgram& p_qk = rt_.mme_cache().get(
        {mq, 256u, Nk, MmeDtype::BF16, MmeDtype::BF16, false, true, 7, 7, batch});
    const MmeGemmProgram& p_pv = rt_.mme_cache().get(
        {mq, Nk, 256u, MmeDtype::BF16, MmeDtype::BF16, false, false, 7, 7, batch});

    auto make_gather = [&](uint32_t ti) {
      const uint32_t slot = (n_tiles > 1u) ? (ti & 1u) : 0u;
      const uint32_t g_start = ti * (Nk / 4u);
      TpcKernelLaunch lg;
      lg.kernel_addr = k_qsa_gather_kv_fp8_sv_;
      lg.tensors = {
          {sm_.s_sel_gids, TpcDtype::INT32, {512, B, 1, 1, 1}, {}, 2},
          {io_.qsa_bt, TpcDtype::INT32, {max_blks, B, 1, 1, 1}, {}, 2},
          {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
          {lw.qsa_key_cache, TpcDtype::FP8_143, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
          {lw.qsa_value_cache, TpcDtype::FP8_143, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
          {lw.qsa_kv_blk_sc, TpcDtype::FP32, {8, lw.qsa_num_blks_p1, 1, 1, 1}, {}, 2},
          {tail_addr, TpcDtype::BF16, {512, 2, 128, tail_cap, 1}, {}, 4},
          {s_k[slot], TpcDtype::BF16, {256, Nk, 2, B_sub, 1}, {}, 4},
          {s_v[slot], TpcDtype::BF16, {256, Nk, 2, B_sub, 1}, {}, 4},
          {s_mask[slot], TpcDtype::BF16, {Nk, V, B_sub, 1, 1}, {}, 3},
      };
      lg.srfs = {B, V, max_blks, b_start, B_sub, g_start, Nk, lw.qsa_num_tail_slots};
      lg.grid_size = {B_sub * (Nk / 32u), 1, 1, 1, 1};
      lg.num_cores = 24;
      lg.split_dim = 0;
      lg.tpc_cmd_flags = kTpcFlagsFast;
      return lg;
    };

    auto make_sm = [&](uint32_t ti, uint32_t mode) {
      const uint32_t slot = (n_tiles > 1u) ? (ti & 1u) : 0u;
      const uint32_t is_first = (ti == 0u) ? 1u : 0u;
      const uint32_t is_last = (ti + 1u == n_tiles) ? 1u : 0u;
      TpcKernelLaunch lsm;
      lsm.kernel_addr = k_qsa_mme_sm_sv_;
      lsm.tensors = {
          {s_s_raw, TpcDtype::BF16, {Nk, mq, 2, B_sub, 1}, {}, 4},
          {s_mask[slot], TpcDtype::BF16, {Nk, V, B_sub, 1, 1}, {}, 3},
          {s_p_bf16, TpcDtype::BF16, {Nk, mq, 2, B_sub, 1}, {}, 4},
          {s_ml, TpcDtype::FP32, {2, mq, 2, B_sub, 1}, {}, 4},
          {s_alpha, TpcDtype::FP32, (n_tiles > 1u) ? std::array<uint32_t, 5>{mq, 2, B_sub, 1, 1} : std::array<uint32_t, 5>{1, 1, 1, 1, 1}, {}, 3},
          {s_o_tile, TpcDtype::BF16, {256, mq, 2, B_sub, 1}, {}, 4},
          {s_o_acc, TpcDtype::FP32, (n_tiles > 1u) ? std::array<uint32_t, 5>{256, mq, 2, B_sub, 1} : std::array<uint32_t, 5>{1, 1, 1, 1, 1}, {}, 4},
          {sm_.s_q_rope, TpcDtype::BF16, {256, mq, 2, B, 1}, {}, 4},
          {sm_.s_gate, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
          {io_.qsa_bt, TpcDtype::INT32, {max_blks, B, 1, 1, 1}, {}, 2},
          {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
          {lw.qsa_key_cache, TpcDtype::FP8_143, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
          {lw.qsa_value_cache, TpcDtype::FP8_143, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
          {lw.qsa_kv_blk_sc, TpcDtype::FP32, {8, lw.qsa_num_blks_p1, 1, 1, 1}, {}, 2},
          {tail_addr, TpcDtype::BF16, {512, 2, 128, tail_cap, 1}, {}, 4},
          {sm_.s_attn_out, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
      };
      lsm.srfs = {B, V, max_blks, b_start, B_sub, Nk, is_first, is_last,
                  mode, lw.qsa_num_tail_slots, f2u(0.0625f)};
      lsm.grid_size = {B_sub * V * 16u, 1, 1, 1, 1};
      lsm.num_cores = 24;
      lsm.split_dim = 0;
      lsm.tpc_cmd_flags = kTpcFlagsFast;
      return lsm;
    };

    SyncToken tk_g[2] = {{}, {}};
    tk_g[0] = plan.add_tpc_grid(
        make_gather(0u),
        (chunk_idx == 0u) ? waits : std::vector<SyncToken>{tk_last_acc});
    for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
      const uint32_t slot = (n_tiles > 1u) ? (ti & 1u) : 0u;
      SyncToken tk_qk = plan.add_mme_gemm_batch_progs(
          {{&p_qk, q_sub_addr, s_k[slot], s_s_raw, 0}},
          {tk_g[slot]});
      SyncToken tk_sm = plan.add_tpc_grid(make_sm(ti, 0u), {tk_qk});
      SyncToken tk_pv = plan.add_mme_gemm_batch_progs(
          {{&p_pv, s_p_bf16, s_v[slot], s_o_tile, 0}},
          {tk_sm});
      if (ti + 1u < n_tiles) {
        tk_g[(ti + 1u) & 1u] = plan.add_tpc_grid(make_gather(ti + 1u), {});
      }
      tk_last_acc = plan.add_tpc_grid(make_sm(ti, 1u), {tk_pv});
    }

    b_start += B_sub;
  }
  return tk_last_acc;
}

SyncToken DirectQwen4DecodeEngine::emit_qsa_sdpa_mme(
    DirectPlan& plan, const DirectLayerWeights& lw, uint32_t B, uint32_t V,
    uint32_t max_blks, bool is_dense, const std::vector<SyncToken>& waits) {
  const uint32_t M = B * V;
  const uint32_t max_groups = max_blks * 32u;
  const uint32_t n_groups_cap = is_dense ? max_groups : 512u;
  constexpr uint32_t Nk = 512u;
  const uint32_t n_tiles = is_dense
                               ? std::max(1u, (max_groups * 4u + Nk - 1u) / Nk)
                               : 4u;

  SyncToken tk_last_acc{};
  uint32_t m_start = 0u;
  uint32_t chunk_idx = 0u;
  while (m_start < M) {
    const uint32_t rem = M - m_start;
    uint32_t M_sub = 12u;
    if (rem <= 12u) {
      M_sub = rem;
    } else if (rem == 16u) {
      M_sub = 8u;
    } else if (rem == 13u) {
      M_sub = 7u;
    }
    const uint32_t batch = 2u * M_sub;
    const uint64_t q_sub_addr =
        sm_.s_q_rope + uint64_t(m_start) * 16ull * 256ull * 2ull;

    const MmeGemmProgram& p_qk = rt_.mme_cache().get(
        {8u, 256u, Nk, MmeDtype::BF16, MmeDtype::BF16, false, true, 7, 7, batch});
    const MmeGemmProgram& p_pv = rt_.mme_cache().get(
        {8u, Nk, 256u, MmeDtype::BF16, MmeDtype::BF16, false, false, 7, 7, batch});

    auto make_gather = [&](uint32_t ti) {
      const uint32_t slot = ti & 1u;
      const uint32_t g_start = ti * (Nk / 4u);
      TpcKernelLaunch lg;
      if (lw.qsa_kv_is_fp8) {
        const uint64_t tail_addr = lw.qsa_kv_tail_bf16 ? lw.qsa_kv_tail_bf16 : sm_.s_dummy;
        const uint32_t tail_cap = std::max(1u, lw.qsa_num_tail_slots);
        lg.kernel_addr = k_qsa_gather_kv_fp8_;
        lg.tensors = {
            {sm_.s_sel_gids, TpcDtype::INT32, {512, M, 1, 1, 1}, {}, 2},
            {io_.qsa_bt, TpcDtype::INT32, {max_blks, B, 1, 1, 1}, {}, 2},
            {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
            {lw.qsa_key_cache, TpcDtype::FP8_143, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
            {lw.qsa_value_cache, TpcDtype::FP8_143, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
            {lw.qsa_kv_blk_sc, TpcDtype::FP32, {8, lw.qsa_num_blks_p1, 1, 1, 1}, {}, 2},
            {tail_addr, TpcDtype::BF16, {512, 2, 128, tail_cap, 1}, {}, 4},
            {sm_.s_qsa_k[slot], TpcDtype::BF16, {256, Nk, 2, M_sub, 1}, {}, 4},
            {sm_.s_qsa_v[slot], TpcDtype::BF16, {256, Nk, 2, M_sub, 1}, {}, 4},
            {sm_.s_qsa_mask[slot], TpcDtype::BF16, {Nk, M_sub, 1, 1, 1}, {}, 2},
        };
        lg.srfs = {B, V, max_blks, m_start, M_sub, g_start, Nk, n_groups_cap,
                   is_dense ? 1u : 0u, lw.qsa_num_tail_slots};
      } else {
        lg.kernel_addr = k_qsa_gather_kv_;
        lg.tensors = {
            {sm_.s_sel_gids, TpcDtype::INT32, {512, M, 1, 1, 1}, {}, 2},
            {io_.qsa_bt, TpcDtype::INT32, {max_blks, B, 1, 1, 1}, {}, 2},
            {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
            {lw.qsa_key_cache, TpcDtype::BF16, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
            {lw.qsa_value_cache, TpcDtype::BF16, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
            {sm_.s_qsa_k[slot], TpcDtype::BF16, {256, Nk, 2, M_sub, 1}, {}, 4},
            {sm_.s_qsa_v[slot], TpcDtype::BF16, {256, Nk, 2, M_sub, 1}, {}, 4},
            {sm_.s_qsa_mask[slot], TpcDtype::BF16, {Nk, M_sub, 1, 1, 1}, {}, 2},
        };
        lg.srfs = {B, V, max_blks, m_start, M_sub, g_start, Nk, n_groups_cap,
                   is_dense ? 1u : 0u};
      }
      lg.grid_size = {M_sub * (Nk / 32u), 1, 1, 1, 1};
      lg.num_cores = 24;
      lg.split_dim = 0;
      lg.tpc_cmd_flags = kTpcFlagsFast;
      return lg;
    };

    auto make_sm = [&](uint32_t ti, uint32_t mode) {
      const uint32_t slot = ti & 1u;
      const uint32_t is_first = (ti == 0u) ? 1u : 0u;
      const uint32_t is_last = (ti + 1u == n_tiles) ? 1u : 0u;
      TpcKernelLaunch lsm;
      if (lw.qsa_kv_is_fp8) {
        const uint64_t tail_addr = lw.qsa_kv_tail_bf16 ? lw.qsa_kv_tail_bf16 : sm_.s_dummy;
        const uint32_t tail_cap = std::max(1u, lw.qsa_num_tail_slots);
        lsm.kernel_addr = k_qsa_mme_sm_fp8_;
        lsm.tensors = {
            {sm_.s_qsa_s_raw, TpcDtype::BF16, {Nk, 8, 2, M_sub, 1}, {}, 4},
            {sm_.s_qsa_mask[slot], TpcDtype::BF16, {Nk, M_sub, 1, 1, 1}, {}, 2},
            {sm_.s_qsa_p_bf16, TpcDtype::BF16, {Nk, 8, 2, M_sub, 1}, {}, 4},
            {sm_.s_qsa_ml, TpcDtype::FP32, {2, 8, 2, M_sub, 1}, {}, 4},
            {sm_.s_qsa_alpha, TpcDtype::FP32, {8, 2, M_sub, 1, 1}, {}, 3},
            {sm_.s_qsa_o_tile, TpcDtype::BF16, {256, 8, 2, M_sub, 1}, {}, 4},
            {sm_.s_qsa_o_acc, TpcDtype::FP32, {256, 8, 2, M_sub, 1}, {}, 4},
            {sm_.s_q_rope, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
            {sm_.s_gate, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
            {io_.qsa_bt, TpcDtype::INT32, {max_blks, B, 1, 1, 1}, {}, 2},
            {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
            {lw.qsa_key_cache, TpcDtype::FP8_143, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
            {lw.qsa_value_cache, TpcDtype::FP8_143, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
            {lw.qsa_kv_blk_sc, TpcDtype::FP32, {8, lw.qsa_num_blks_p1, 1, 1, 1}, {}, 2},
            {tail_addr, TpcDtype::BF16, {512, 2, 128, tail_cap, 1}, {}, 4},
            {sm_.s_attn_out, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
        };
        lsm.srfs = {B, V, max_blks, m_start, M_sub, Nk, is_first, is_last,
                    is_dense ? 1u : 0u, mode, lw.qsa_num_tail_slots, f2u(0.0625f)};
      } else {
        lsm.kernel_addr = k_qsa_mme_sm_;
        lsm.tensors = {
            {sm_.s_qsa_s_raw, TpcDtype::BF16, {Nk, 8, 2, M_sub, 1}, {}, 4},
            {sm_.s_qsa_mask[slot], TpcDtype::BF16, {Nk, M_sub, 1, 1, 1}, {}, 2},
            {sm_.s_qsa_p_bf16, TpcDtype::BF16, {Nk, 8, 2, M_sub, 1}, {}, 4},
            {sm_.s_qsa_ml, TpcDtype::FP32, {2, 8, 2, M_sub, 1}, {}, 4},
            {sm_.s_qsa_alpha, TpcDtype::FP32, {8, 2, M_sub, 1, 1}, {}, 3},
            {sm_.s_qsa_o_tile, TpcDtype::BF16, {256, 8, 2, M_sub, 1}, {}, 4},
            {sm_.s_qsa_o_acc, TpcDtype::FP32, {256, 8, 2, M_sub, 1}, {}, 4},
            {sm_.s_q_rope, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
            {sm_.s_gate, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
            {io_.qsa_bt, TpcDtype::INT32, {max_blks, B, 1, 1, 1}, {}, 2},
            {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
            {lw.qsa_key_cache, TpcDtype::BF16, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
            {lw.qsa_value_cache, TpcDtype::BF16, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
            {sm_.s_attn_out, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
        };
        lsm.srfs = {B, V, max_blks, m_start, M_sub, Nk, is_first, is_last,
                    is_dense ? 1u : 0u, mode, f2u(0.0625f)};
      }
      lsm.grid_size = {M_sub * 16u, 1, 1, 1, 1};
      lsm.num_cores = 24;
      lsm.split_dim = 0;
      lsm.tpc_cmd_flags = kTpcFlagsFast;
      return lsm;
    };

    // Double-buffered ping-pong pipeline with strictly monotonic MME & TPC FENCE3 order:
    //   gather(ti+1) runs in parallel with MME PV(ti), and MME QK(ti+1) runs in parallel with TPC acc(ti)!
    SyncToken tk_g[2] = {{}, {}};
    tk_g[0] = plan.add_tpc_grid(
        make_gather(0u),
        (chunk_idx == 0u) ? waits : std::vector<SyncToken>{tk_last_acc});
    for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
      const uint32_t slot = ti & 1u;
      SyncToken tk_qk = plan.add_mme_gemm_batch_progs(
          {{&p_qk, q_sub_addr, sm_.s_qsa_k[slot], sm_.s_qsa_s_raw, 0}},
          {tk_g[slot]});
      SyncToken tk_sm = plan.add_tpc_grid(make_sm(ti, 0u), {tk_qk});
      SyncToken tk_pv = plan.add_mme_gemm_batch_progs(
          {{&p_pv, sm_.s_qsa_p_bf16, sm_.s_qsa_v[slot], sm_.s_qsa_o_tile, 0}},
          {tk_sm});
      if (ti + 1u < n_tiles) {
        tk_g[(ti + 1u) & 1u] = plan.add_tpc_grid(make_gather(ti + 1u), {});
      }
      tk_last_acc = plan.add_tpc_grid(make_sm(ti, 1u), {tk_pv});
    }

    m_start += M_sub;
    ++chunk_idx;
  }
  return tk_last_acc;
}

SyncToken DirectQwen4DecodeEngine::emit_qsa_layer(
    DirectPlan& plan, const DirectLayerWeights& lw, uint32_t B, uint32_t V,
    uint32_t M_mme, uint32_t max_blks, const std::vector<SyncToken>& waits,
    bool is_commit_step) {
  const uint32_t M = B * V;
  const uint32_t row_cores = std::min(24u, M);
  const uint32_t max_groups = max_blks * 32u;
  const bool is_dense = (max_groups <= 512u);
  const bool use_hier = should_use_hier_qsa(lw, B, V, max_blks);
  const bool use_shared_v = should_use_shared_v_qsa(lw, B, V, max_blks);

  // 1. ONE fused MME FP8 W_qkv_idx [9856, 2048] -> s_qkvz_raw (s_x_fp8 already quantized by HC!)
  const MmeGemmProgram& p_qkv = rt_.mme_cache().get(
      {M_mme, 2048u, 9856u, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
  SyncToken tk_m1 = plan.add_mme_gemm_batch_progs(
      {{&p_qkv, sm_.s_x_fp8, lw.qsa_w_qkv_idx_fp8, sm_.s_qkvz_raw, 0}}, waits);

  // 2. 1-pass 24-core mode-5 dequant 9856 cols (77 x 128) -> s_qkv_idx [9856, M]!
  TpcKernelLaunch le;
  le.kernel_addr = k_epilogue_;
  le.tensors = {
      {sm_.s_qkvz_raw, TpcDtype::BF16, {9856, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_x_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
      {lw.qsa_w_qkv_idx_sc, TpcDtype::FP32, {9856, 1, 1, 1, 1}, {}, 1},
      {sm_.s_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::BF16, {1, 1, 1, 1, 1}, {}, 2},
      {sm_.s_qkv_idx, TpcDtype::BF16, {9856, M, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::FP8_143, {256, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
  };
  le.srfs = {0u, 0u, M, 9856u, 5u, f2u(1.0f), f2u(cfg_.fp8_max)};
  le.grid_size = {M * 77u, 1, 1, 1, 1};
  le.num_cores = 24;
  le.split_dim = 0;
  le.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_le = plan.add_tpc_grid(le, {tk_m1});

  // 3. 0-LUT Direct qk_norm_rope (18 cores)
  TpcKernelLaunch lr;
  lr.kernel_addr = k_qk_norm_rope_;
  lr.tensors = {
      {sm_.s_qkv_idx, TpcDtype::BF16, {9856, M, 1, 1, 1}, {}, 2},
      {lw.qsa_q_norm_w, TpcDtype::BF16, {256, 1, 1, 1, 1}, {}, 1},
      {lw.qsa_k_norm_w, TpcDtype::BF16, {256, 1, 1, 1, 1}, {}, 1},
      {sm_.s_cs, TpcDtype::FP32, {128, M, 1, 1, 1}, {}, 2},
      use_shared_v
          ? TpcTensorSpec{sm_.s_q_rope, TpcDtype::BF16, {256, 8u * V, 2u, B, 1}, {}, 4}
          : TpcTensorSpec{sm_.s_q_rope, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
      {sm_.s_k_rope, TpcDtype::BF16, {256, 2, M, 1, 1}, {}, 3},
      {sm_.s_gate, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
  };
  lr.srfs = {16u, 2u, M, 1u, f2u(cfg_.rms_norm_eps), use_shared_v ? V : 0u};
  lr.grid_size = {18u, (M + 63u) / 64u, 1, 1, 1};
  lr.num_cores = 18;
  lr.split_dim = 0;
  lr.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_lr = plan.add_tpc_grid(lr, {tk_le});

  // 4. Fused KV scatter + Idx Q GemmaRMSNorm+mRoPE + Idx K slice!
  //    When qsa_kv_is_fp8, ONE single 24-core launch (k_mrope_kv_fp8_) computes Idx Q + Idx K,
  //    writes lossless BF16 active tail into qsa_kv_tail_bf16, and seals committed 128-tok boundaries!
  SyncToken tk_lkv{};
  if (lw.qsa_kv_is_fp8) {
    const uint64_t tail_addr = lw.qsa_kv_tail_bf16 ? lw.qsa_kv_tail_bf16 : sm_.s_dummy;
    const uint32_t tail_cap = std::max(1u, lw.qsa_num_tail_slots);
    TpcKernelLaunch lkvf;
    lkvf.kernel_addr = k_mrope_kv_fp8_;
    lkvf.tensors = {
        {io_.qsa_bt, TpcDtype::INT32, {max_blks, B, 1, 1, 1}, {}, 2},
        {io_.req_tail_ids, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
        {sm_.s_cs, TpcDtype::FP32, {128, M, 1, 1, 1}, {}, 2},
        {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {sm_.s_k_rope, TpcDtype::BF16, {512, M, 1, 1, 1}, {}, 2},
        {sm_.s_qkv_idx, TpcDtype::BF16, {9856, M, 1, 1, 1}, {}, 2},
        {io_.slot_mapping, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {lw.qsa_idx_qn_w, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 1},
        {lw.qsa_key_cache, TpcDtype::FP8_143, {512, lw.qsa_num_kv_slots, 1, 1, 1}, {}, 2},
        {lw.qsa_value_cache, TpcDtype::FP8_143, {512, lw.qsa_num_kv_slots, 1, 1, 1}, {}, 2},
        {tail_addr, TpcDtype::BF16, {512, 2, 128, tail_cap, 1}, {}, 4},
        {lw.qsa_kv_blk_sc, TpcDtype::FP32, {8, lw.qsa_num_blks_p1, 1, 1, 1}, {}, 2, 0, true},
        {sm_.s_idx_q, TpcDtype::BF16, {128, 4, M, 1, 1}, {}, 3},
        {sm_.s_idx_k, TpcDtype::BF16, {128, M, 1, 1, 1}, {}, 2},
    };
    lkvf.srfs = {B, V, M, max_blks, lw.qsa_num_blks_p1, lw.qsa_num_kv_slots,
                 lw.qsa_num_tail_slots, is_commit_step ? 1u : 0u,
                 f2u(cfg_.rms_norm_eps), f2u(cfg_.fp8_max)};
    lkvf.grid_size = {M, 1, 1, 1, 1};
    lkvf.num_cores = row_cores;
    lkvf.split_dim = 0;
    lkvf.tpc_cmd_flags = kTpcFlagsFast;
    tk_lkv = plan.add_tpc_grid(lkvf, {tk_lr});
  } else {
    TpcKernelLaunch lkv;
    lkv.kernel_addr = k_mrope_kv_;
    lkv.tensors = {
        {io_.positions, TpcDtype::INT32, {M, 3, 1, 1, 1}, {}, 2},
        {cfg_.cos_sin_cache, TpcDtype::FP32, {64, cfg_.max_pos, 1, 1, 1}, {}, 2},
        {sm_.s_cs, TpcDtype::FP32, {128, M, 1, 1, 1}, {}, 2},
        {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
        {sm_.s_vis, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
        {sm_.s_mrope_pos, TpcDtype::INT32, {3, M, 1, 1, 1}, {}, 2},
        {sm_.s_k_rope, TpcDtype::BF16, {512, M, 1, 1, 1}, {}, 2},
        {sm_.s_qkv_idx, TpcDtype::BF16, {9856, M, 1, 1, 1}, {}, 2},
        {io_.slot_mapping, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
        {lw.qsa_idx_qn_w, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 1},
        {lw.qsa_key_cache, TpcDtype::BF16, {512, lw.qsa_num_kv_slots, 1, 1, 1}, {}, 2},
        {lw.qsa_value_cache, TpcDtype::BF16, {512, lw.qsa_num_kv_slots, 1, 1, 1}, {}, 2},
        {sm_.s_idx_q, TpcDtype::BF16, {128, 4, M, 1, 1}, {}, 3},
        {sm_.s_idx_k, TpcDtype::BF16, {128, M, 1, 1, 1}, {}, 2},
    };
    lkv.srfs = {1u, M, cfg_.max_pos, 1u, cfg_.mrope_sec_h, cfg_.mrope_sec_w,
                lw.qsa_num_kv_slots, f2u(cfg_.rms_norm_eps)};
    lkv.grid_size = {M, 1, 1, 1, 1};
    lkv.num_cores = row_cores;
    lkv.split_dim = 0;
    lkv.tpc_cmd_flags = kTpcFlagsFast;
    tk_lkv = plan.add_tpc_grid(lkv, {tk_lr});
  }

  // 5. 0-LUT Direct QSA Compress + In-Place comp_cache (+ optional comp_summary) & raw/pos ring update!
  const uint32_t hier_subs =
      (cfg_.qsa_hier_index && lw.qsa_comp_summary != 0u &&
       (cfg_.qsa_hier_subs == 2u || cfg_.qsa_hier_subs == 4u))
          ? cfg_.qsa_hier_subs
          : 0u;
  TpcKernelLaunch lcp;
  lcp.kernel_addr = k_qsa_compress_;
  lcp.tensors = {
      {sm_.s_idx_k, TpcDtype::BF16, {128, V, B, 1, 1}, {}, 3},
      {io_.qsa_lpos, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
      {sm_.s_mrope_pos, TpcDtype::INT32, {3, V, B, 1, 1}, {}, 3},
      {io_.qsa_bt, TpcDtype::INT32, {max_blks, B, 1, 1, 1}, {}, 2},
      {io_.qsa_load, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1},
      {io_.qsa_store, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
      {lw.qsa_raw_ring, TpcDtype::BF16, {128, 4, lw.qsa_num_ring_slots, 1, 1}, {}, 3},
      {lw.qsa_pos_ring, TpcDtype::INT32, {3, 4, lw.qsa_num_ring_slots, 1, 1}, {}, 3},
      {lw.qsa_idx_kn_w, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 1},
      {cfg_.cos_sin_cache, TpcDtype::FP32, {64, cfg_.max_pos, 1, 1, 1}, {}, 2},
      {lw.qsa_comp_cache, TpcDtype::BF16, {128, 32, lw.qsa_num_blks_p1, 1, 1}, {}, 3},
      {hier_subs ? lw.qsa_comp_summary : lw.qsa_comp_cache, TpcDtype::BF16,
       {128, hier_subs ? hier_subs : 1u, lw.qsa_num_blks_p1, 1, 1}, {}, 3, 0, hier_subs != 0u},
  };
  lcp.srfs = {B, V, max_blks, lw.qsa_num_ring_slots, lw.qsa_num_blks_p1,
              cfg_.max_pos, cfg_.mrope_sec_h, cfg_.mrope_sec_w,
              f2u(cfg_.rms_norm_eps), hier_subs};
  lcp.grid_size = {B, 1, 1, 1, 1};
  lcp.num_cores = std::min(24u, B);
  lcp.split_dim = 0;
  lcp.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_lcp = plan.add_tpc_grid(lcp, {tk_lkv});

  // 6. Sparse Indexer (2-level Hierarchical or 1-level s1+s1r+s2) when max_groups > 512, else Dense!
  //    24-core 2D scheduling across (num_chunks x B) + L0D enabled (aso_evict_l0 + 0x0A dcache_inv)!
  SyncToken tk_pre_sdpa = tk_lcp;
  if (!is_dense) {
    const uint32_t cand_k = std::max(
        64u, std::min(512u, ((cfg_.qsa_hier_cand_blks + 63u) / 64u) * 64u));
    if (use_hier) {
      const uint32_t num_chunks_s1 = std::max(
          1u, std::min({(max_blks + 63u) / 64u, 24u / std::min(24u, B)}));
      const uint32_t num_chunks_s2 = std::max(
          1u, std::min({cand_k / 2u, 24u / std::min(24u, B)}));

      TpcKernelLaunch lhs1;
      lhs1.kernel_addr = k_qsa_hier_s1_;
      lhs1.tensors = {
          {sm_.s_idx_q, TpcDtype::BF16, {128, 4, V, B, 1}, {}, 4},
          {lw.qsa_comp_summary, TpcDtype::UINT32, {64, hier_subs, lw.qsa_num_blks_p1, 1, 1}, {}, 3},
          {io_.qsa_bt, TpcDtype::INT32, {max_blks, B, 1, 1, 1}, {}, 2},
          {sm_.s_vis, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
          {sm_.s_hier_coarse_scores, TpcDtype::FP32, {max_blks, B, 1, 1, 1}, {}, 2},
      };
      lhs1.srfs = {B, V, max_blks, lw.qsa_num_blks_p1, num_chunks_s1, hier_subs};
      lhs1.grid_size = {num_chunks_s1, B, 1, 1, 1};
      for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t cid = 0; cid < num_chunks_s1; ++cid) {
          lhs1.core_tid_base.push_back({cid, b, 0u, 0u, 0u});
          lhs1.core_tid_size.push_back({1u, 1u, 1u, 1u, 1u});
        }
      }
      lhs1.num_cores = static_cast<uint32_t>(lhs1.core_tid_base.size());
      lhs1.tpc_cmd_flags = kTpcFlagsFast;
      SyncToken tk_hs1 = plan.add_tpc_grid(lhs1, {tk_lcp});

      TpcKernelLaunch lhs1t;
      lhs1t.kernel_addr = k_qsa_hier_s1_topk_;
      lhs1t.tensors = {
          {sm_.s_hier_coarse_scores, TpcDtype::FP32, {max_blks, B, 1, 1, 1}, {}, 2},
          {sm_.s_vis, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
          {sm_.s_hier_cand_blks, TpcDtype::INT32, {cand_k, B, 1, 1, 1}, {}, 2},
      };
      lhs1t.srfs = {B, V, max_blks, cand_k};
      lhs1t.grid_size = {B, 1, 1, 1, 1};
      lhs1t.num_cores = std::min(24u, B);
      lhs1t.split_dim = 0;
      lhs1t.tpc_cmd_flags = kTpcFlagsFast;
      SyncToken tk_hs1t = plan.add_tpc_grid(lhs1t, {tk_hs1});

      TpcKernelLaunch lhs2;
      lhs2.kernel_addr = k_qsa_hier_s2_;
      lhs2.tensors = {
          {sm_.s_idx_q, TpcDtype::BF16, {128, 4, V, B, 1}, {}, 4},
          {lw.qsa_comp_cache, TpcDtype::BF16, {128, 32, lw.qsa_num_blks_p1, 1, 1}, {}, 3},
          {io_.qsa_bt, TpcDtype::INT32, {max_blks, B, 1, 1, 1}, {}, 2},
          {sm_.s_vis, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
          {sm_.s_hier_cand_blks, TpcDtype::INT32, {cand_k, B, 1, 1, 1}, {}, 2},
          {sm_.s_hier_fine_scores, TpcDtype::FP32, {cand_k * 32u, use_shared_v ? 1u : V, B, 1, 1}, {}, 3},
      };
      lhs2.srfs = {B, V, max_blks, lw.qsa_num_blks_p1, cand_k, num_chunks_s2,
                   use_shared_v ? 1u : 0u};
      lhs2.grid_size = {num_chunks_s2, B, 1, 1, 1};
      for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t cid = 0; cid < num_chunks_s2; ++cid) {
          lhs2.core_tid_base.push_back({cid, b, 0u, 0u, 0u});
          lhs2.core_tid_size.push_back({1u, 1u, 1u, 1u, 1u});
        }
      }
      lhs2.num_cores = static_cast<uint32_t>(lhs2.core_tid_base.size());
      lhs2.tpc_cmd_flags = kTpcFlagsFast;
      SyncToken tk_hs2 = plan.add_tpc_grid(lhs2, {tk_hs1t});

      TpcKernelLaunch lhs2t;
      lhs2t.kernel_addr = k_qsa_hier_s2_topk_;
      lhs2t.tensors = {
          {sm_.s_hier_fine_scores, TpcDtype::FP32, {cand_k * 32u, use_shared_v ? 1u : V, B, 1, 1}, {}, 3},
          {sm_.s_hier_cand_blks, TpcDtype::INT32, {cand_k, B, 1, 1, 1}, {}, 2},
          {sm_.s_vis, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
          {sm_.s_sel_gids, TpcDtype::INT32, {512, use_shared_v ? 1u : V, B, 1, 1}, {}, 3},
      };
      lhs2t.srfs = {B, V, cand_k, use_shared_v ? 1u : 0u};
      if (use_shared_v) {
        lhs2t.grid_size = {1u, B, 1, 1, 1};
        for (uint32_t b = 0; b < B; ++b) {
          lhs2t.core_tid_base.push_back({0u, b, 0u, 0u, 0u});
          lhs2t.core_tid_size.push_back({1u, 1u, 1u, 1u, 1u});
        }
        lhs2t.num_cores = B;
      } else {
        lhs2t.grid_size = {V, B, 1, 1, 1};
        if (B * V <= 24u) {
          for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t v = 0; v < V; ++v) {
              lhs2t.core_tid_base.push_back({v, b, 0u, 0u, 0u});
              lhs2t.core_tid_size.push_back({1u, 1u, 1u, 1u, 1u});
            }
          }
          lhs2t.num_cores = B * V;
        } else if (B <= 12u && V >= 2u) {
          const uint32_t v0 = V / 2u;
          const uint32_t v1 = V - v0;
          for (uint32_t b = 0; b < B; ++b) {
            lhs2t.core_tid_base.push_back({0u, b, 0u, 0u, 0u});
            lhs2t.core_tid_size.push_back({v0, 1u, 1u, 1u, 1u});
            lhs2t.core_tid_base.push_back({v0, b, 0u, 0u, 0u});
            lhs2t.core_tid_size.push_back({v1, 1u, 1u, 1u, 1u});
          }
          lhs2t.num_cores = B * 2u;
        } else {
          lhs2t.split_dim = (B >= V) ? 1 : 0;
          lhs2t.num_cores = std::min(24u, (B >= V) ? B : V);
        }
      }
      lhs2t.tpc_cmd_flags = kTpcFlagsFast;
      tk_pre_sdpa = plan.add_tpc_grid(lhs2t, {tk_hs2});
    } else {
      const uint32_t max_useful = std::max(1u, (max_blks + 15u) / 16u);
      const uint32_t num_chunks = std::max(
          1u, std::min({max_blks, max_useful, 24u / std::min(24u, B)}));
      const uint32_t total_cand = num_chunks * 512u;

      TpcKernelLaunch ls1;
      ls1.kernel_addr = k_qsa_idx_s1_;
      ls1.tensors = {
          {sm_.s_idx_q, TpcDtype::BF16, {128, 4, V, B, 1}, {}, 4},
          {lw.qsa_comp_cache, TpcDtype::BF16, {128, 32, lw.qsa_num_blks_p1, 1, 1}, {}, 3},
          {io_.qsa_bt, TpcDtype::INT32, {max_blks, B, 1, 1, 1}, {}, 2},
          {sm_.s_vis, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
          {io_.h_idx_scratch, TpcDtype::FP32, {max_groups, V, B, 1, 1}, {}, 3},
      };
      ls1.srfs = {B, V, max_blks, lw.qsa_num_blks_p1, num_chunks};
      ls1.grid_size = {num_chunks, B, 1, 1, 1};
      for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t cid = 0; cid < num_chunks; ++cid) {
          ls1.core_tid_base.push_back({cid, b, 0u, 0u, 0u});
          ls1.core_tid_size.push_back({1u, 1u, 1u, 1u, 1u});
        }
      }
      ls1.num_cores = static_cast<uint32_t>(ls1.core_tid_base.size());
      ls1.tpc_cmd_flags = kTpcFlagsFast;
      SyncToken tk_ls1 = plan.add_tpc_grid(ls1, {tk_lcp});

      // Separate SOF-fenced chunk radix pass guarantees all s1 scratch_scores AXI writes have
      // committed to HBM before any chunk reads scratch_scores (zero Gaudi2 ST->LD RAW hazard!).
      TpcKernelLaunch ls1r;
      ls1r.kernel_addr = k_qsa_idx_s1r_;
      ls1r.tensors = {
          {io_.h_idx_scratch, TpcDtype::FP32, {max_groups, V, B, 1, 1}, {}, 3},
          {sm_.s_vis, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
          {io_.h_idx_cand_s, TpcDtype::FP32, {512, num_chunks, V, B, 1}, {}, 4},
          {io_.h_idx_cand_g, TpcDtype::INT32, {512, num_chunks, V, B, 1}, {}, 4},
      };
      ls1r.srfs = {B, V, max_blks, num_chunks};
      ls1r.grid_size = {num_chunks, B, 1, 1, 1};
      ls1r.core_tid_base = ls1.core_tid_base;
      ls1r.core_tid_size = ls1.core_tid_size;
      ls1r.num_cores = ls1.num_cores;
      ls1r.tpc_cmd_flags = kTpcFlagsFast;
      SyncToken tk_ls1r = plan.add_tpc_grid(ls1r, {tk_ls1});

      TpcKernelLaunch ls2;
      ls2.kernel_addr = k_qsa_idx_s2_;
      ls2.tensors = {
          {io_.h_idx_cand_s, TpcDtype::FP32, {total_cand, V, B, 1, 1}, {}, 3},
          {io_.h_idx_cand_g, TpcDtype::INT32, {total_cand, V, B, 1, 1}, {}, 3},
          {sm_.s_vis, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
          {sm_.s_sel_gids, TpcDtype::INT32, {512, V, B, 1, 1}, {}, 3},
      };
      ls2.srfs = {B, V, total_cand};
      ls2.grid_size = {V, B, 1, 1, 1};
      if (B * V <= 24u) {
        for (uint32_t b = 0; b < B; ++b) {
          for (uint32_t v = 0; v < V; ++v) {
            ls2.core_tid_base.push_back({v, b, 0u, 0u, 0u});
            ls2.core_tid_size.push_back({1u, 1u, 1u, 1u, 1u});
          }
        }
        ls2.num_cores = B * V;
      } else if (B <= 12u && V >= 2u) {
        const uint32_t v0 = V / 2u;
        const uint32_t v1 = V - v0;
        for (uint32_t b = 0; b < B; ++b) {
          ls2.core_tid_base.push_back({0u, b, 0u, 0u, 0u});
          ls2.core_tid_size.push_back({v0, 1u, 1u, 1u, 1u});
          ls2.core_tid_base.push_back({v0, b, 0u, 0u, 0u});
          ls2.core_tid_size.push_back({v1, 1u, 1u, 1u, 1u});
        }
        ls2.num_cores = B * 2u;
      } else {
        ls2.split_dim = (B >= V) ? 1 : 0;
        ls2.num_cores = std::min(24u, (B >= V) ? B : V);
      }
      ls2.tpc_cmd_flags = kTpcFlagsFast;
      tk_pre_sdpa = plan.add_tpc_grid(ls2, {tk_ls1r});
    }
  }

  // 7. QSA Decode Attention + Sigmoid Gate -> s_attn_out!
  //    - M == 1 or (is_dense && M <= 8): 24-TPC Blocked BF16-MAC sdpa_v2 (~23-54 us!)
  //    - M >= 2 (sparse OR dense M > 8): Batched BF16 2xMME in-SRAM ping-pong (~65-320 us, 5-15x faster!)
  SyncToken tk_sdpa{};
  if (M == 1u || (is_dense && M <= 8u)) {
    const uint32_t n_groups_cap = is_dense ? max_groups : 513u;
    const uint32_t n_splits = choose_sdpa_v2_splits(B, max_groups, is_dense);
    TpcKernelLaunch lsd;
    if (lw.qsa_kv_is_fp8) {
      const uint64_t tail_addr = lw.qsa_kv_tail_bf16 ? lw.qsa_kv_tail_bf16 : sm_.s_dummy;
      const uint32_t tail_cap = std::max(1u, lw.qsa_num_tail_slots);
      lsd.kernel_addr = k_qsa_sdpa_v2_fp8_;
      lsd.tensors = {
          {sm_.s_q_rope, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
          {sm_.s_gate, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
          {sm_.s_sel_gids, TpcDtype::INT32, {512, M, 1, 1, 1}, {}, 2},
          {io_.qsa_bt, TpcDtype::INT32, {max_blks, B, 1, 1, 1}, {}, 2},
          {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
          {lw.qsa_key_cache, TpcDtype::FP8_143, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
          {lw.qsa_value_cache, TpcDtype::FP8_143, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
          {lw.qsa_kv_blk_sc, TpcDtype::FP32, {8, lw.qsa_num_blks_p1, 1, 1, 1}, {}, 2},
          {tail_addr, TpcDtype::BF16, {512, 2, 128, tail_cap, 1}, {}, 4},
          {sm_.s_part_o, TpcDtype::FP32, {256, n_splits, 16, M, 1}, {}, 4},
          {sm_.s_part_ml, TpcDtype::FP32, {2, n_splits, 16, M, 1}, {}, 4},
          {sm_.s_attn_out, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
      };
      lsd.srfs = {B, V, max_blks, n_groups_cap, n_splits,
                  is_dense ? 1u : 0u, 0u, lw.qsa_num_tail_slots, f2u(0.0625f)};
    } else {
      lsd.kernel_addr = k_qsa_sdpa_v2_;
      lsd.tensors = {
          {sm_.s_q_rope, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
          {sm_.s_gate, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
          {sm_.s_sel_gids, TpcDtype::INT32, {512, M, 1, 1, 1}, {}, 2},
          {io_.qsa_bt, TpcDtype::INT32, {max_blks, B, 1, 1, 1}, {}, 2},
          {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
          {lw.qsa_key_cache, TpcDtype::BF16, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
          {lw.qsa_value_cache, TpcDtype::BF16, {256, 2, lw.qsa_num_kv_slots, 1, 1}, {}, 3},
          {sm_.s_part_o, TpcDtype::FP32, {256, n_splits, 16, M, 1}, {}, 4},
          {sm_.s_part_ml, TpcDtype::FP32, {2, n_splits, 16, M, 1}, {}, 4},
          {sm_.s_attn_out, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
          {sm_.s_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 2},
          {sm_.s_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 2},
          {sm_.s_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 1},
          {sm_.s_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 2},
          {sm_.s_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 2},
      };
      lsd.srfs = {B, V, max_blks, n_groups_cap, n_splits,
                  is_dense ? 1u : 0u, 0u, f2u(0.0625f)};
    }
    lsd.grid_size = {B * 2u * n_splits, 1, 1, 1, 1};
    lsd.num_cores = std::min(24u, B * 2u * n_splits);
    lsd.split_dim = 0;
    lsd.tpc_cmd_flags = kTpcFlagsFast;
    tk_sdpa = plan.add_tpc_grid(lsd, {tk_pre_sdpa});
    if (n_splits > 1u) {
      TpcKernelLaunch lsm = lsd;
      lsm.srfs[6] = 1u;
      lsm.grid_size = {M * 16u, 1, 1, 1, 1};
      lsm.num_cores = std::min(24u, M * 16u);
      tk_sdpa = plan.add_tpc_grid(lsm, {tk_sdpa});
    }
  } else if (use_shared_v) {
    tk_sdpa = emit_qsa_sdpa_mme_shared_v(plan, lw, B, V, max_blks, {tk_pre_sdpa});
  } else {
    tk_sdpa = emit_qsa_sdpa_mme(plan, lw, B, V, max_blks, is_dense, {tk_pre_sdpa});
  }

  // 8. Quantize s_attn_out [M, 4096] -> MME qsa_o_proj -> s_o_raw (dequant fused into next MLP HC!)
  TpcKernelLaunch lqo;
  lqo.kernel_addr = k_quant_rows_;
  lqo.tensors = {
      {sm_.s_attn_out, TpcDtype::BF16, {4096, M, 1, 1, 1}, {}, 2},
      {sm_.s_attn_fp8, TpcDtype::FP8_143, {4096, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_attn_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
  };
  lqo.srfs = {0u, M, 4096u, f2u(cfg_.fp8_max), 0u};
  lqo.grid_size = {M, 1, 1, 1, 1};
  lqo.num_cores = row_cores;
  lqo.split_dim = 0;
  lqo.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_qo = plan.add_tpc_grid(lqo, {tk_sdpa});

  const MmeGemmProgram& p_out = rt_.mme_cache().get(
      {M_mme, 4096u, 2048u, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
  return plan.add_mme_gemm_batch_progs(
      {{&p_out, sm_.s_attn_fp8, lw.qsa_w_o_fp8, sm_.s_o_raw, 0}}, {tk_qo});
}

std::vector<SyncToken> DirectQwen4DecodeEngine::emit_moe_layer(
    DirectPlan& plan, const DirectLayerWeights& lw, uint32_t M,
    uint32_t M_mme, const std::vector<SyncToken>& waits) {
  const uint32_t row_cores = std::min(24u, M);

  // 1. ONE fused MME FP8 W_rt_se [1408, 2048] -> s_rt_se_raw (s_x_fp8 already quantized by MLP HC!)
  const MmeGemmProgram& p_rs = rt_.mme_cache().get(
      {M_mme, 2048u, 1408u, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
  SyncToken tk_rs = plan.add_mme_gemm_batch_progs(
      {{&p_rs, sm_.s_x_fp8, lw.moe_w_rt_se_fp8, sm_.s_rt_se_raw, 0}}, waits);

  // 2. Fused epilogue + 0-LUT FP32 Router Softmax+Top8+Renorm (exact M active cores!)
  TpcKernelLaunch le;
  le.kernel_addr = k_rt_se_epi_;
  le.tensors = {
      {sm_.s_rt_se_raw, TpcDtype::BF16, {1408, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_x_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
      {lw.moe_w_rt_se_sc, TpcDtype::FP32, {1408, 1, 1, 1, 1}, {}, 1},
      {sm_.s_topk_wt, TpcDtype::FP32, {8, M, 1, 1, 1}, {}, 2},
      {sm_.s_topk_ids, TpcDtype::INT32, {8, M, 1, 1, 1}, {}, 2},
      {sm_.s_se_act_fp8, TpcDtype::FP8_143, {512, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_se_act_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
      {sm_.s_se_gate, TpcDtype::BF16, {1, M, 1, 1, 1}, {}, 2},
  };
  le.srfs = {M, f2u(cfg_.fp8_max)};
  le.grid_size = {M, 1, 1, 1, 1};
  le.num_cores = row_cores;
  le.split_dim = 0;
  le.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_le = plan.add_tpc_grid(le, {tk_rs});

  // 3. OVERLAP!! MME SharedExpert down_proj [M_mme, 512 -> 2048] runs IN PARALLEL WITH ALL Routed MoE TPC kernels!!
  const MmeGemmProgram& p_dn = rt_.mme_cache().get(
      {M_mme, 512u, 2048u, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
  SyncToken tk_se_dn = plan.add_mme_gemm_batch_progs(
      {{&p_dn, sm_.s_se_act_fp8, lw.moe_w_se_dn_fp8, sm_.s_se_dn_raw, 0}}, {tk_le});

  // 4. Plan256 (1 core!) + Transposed Deduplicated FP8 W13+W2 (sum_k & SE combine fused into next HC!)
  const uint32_t total_tk = M * 8u;
  const bool moe_is_direct = (total_tk <= moe_direct_tk_);
  const bool use_fused = should_use_fused_moe(M);
  const uint32_t max_u = std::min(256u, std::max(8u, total_tk));
  const uint32_t max_m = std::min(128u, std::max(16u, M));
  const uint32_t max_groups = std::min(total_tk, (total_tk / 2u) + max_u);
  const uint32_t max_q1 = use_fused
      ? std::max(8u, (max_groups + 23u) / 24u + 4u)
      : std::max(8u, (max_groups * 2u + 23u) / 24u + 8u);
  const uint32_t max_q2 = std::max(16u, std::max((max_groups + 23u) / 24u + 16u, (64u * 8u + 23u) / 24u + 8u));

  SyncToken tk_pre_w13 = tk_le;
  if (!moe_is_direct) {
    TpcKernelLaunch lpl;
    lpl.kernel_addr = k_moe_plan256_;
    lpl.tensors = {
        {sm_.s_topk_ids, TpcDtype::INT32, {8, M, 1, 1, 1}, {}, 2},
        {sm_.s_u_exp, TpcDtype::INT32, {max_u + 1u, 1, 1, 1, 1}, {}, 1},
        {sm_.s_u_tok, TpcDtype::INT32, {max_m, max_u, 1, 1, 1}, {}, 2},
        {sm_.s_w13_q, TpcDtype::INT32, {max_q1 + 1u, 24, 1, 1, 1}, {}, 2},
        {sm_.s_w2_q, TpcDtype::INT32, {max_q2 + 1u, 24, 1, 1, 1}, {}, 2},
    };
    if (use_fast_plan256_) {
      lpl.srfs = {M, 8u, 256u, 2u, 8u, use_fused ? fused_moe_max_cnt_ : 0u};
    } else {
      lpl.srfs = {M, 8u, 256u, 2u, 8u};
    }
    lpl.grid_size = {1u, 1, 1, 1, 1};
    lpl.num_cores = 1;  // Strictly 1 active core -> saves 23 monitors/layer!
    lpl.split_dim = 0;
    lpl.tpc_cmd_flags = kTpcFlagsFast;
    tk_pre_w13 = plan.add_tpc_grid(lpl, {tk_le});
  }

  const TpcTensorSpec u_exp_spec = moe_is_direct
      ? TpcTensorSpec{sm_.s_topk_ids, TpcDtype::INT32, {8, M, 1, 1, 1}, {}, 2}
      : TpcTensorSpec{sm_.s_u_exp, TpcDtype::INT32, {max_u + 1u, 1, 1, 1, 1}, {}, 1};

  if (use_fused) {
    // Single 24-TPC fused W13+W2 launch -> saves 24 monitors + 1 SOB/layer (960 monitors/40L)
    // and keeps act_fp8/act_scale strictly in local VLM (zero SRAM writes/reads!).
    TpcKernelLaunch lwf;
    lwf.kernel_addr = k_moe_w13_w2_fused_;
    lwf.tensors = {
        {sm_.s_x_fp8, TpcDtype::FP8_143, {2048, M, 1, 1, 1}, {}, 2},
        {sm_.s_x_sc, TpcDtype::FP32, {1, M, 1, 1, 1}, {}, 2},
        {lw.moe_w13_fp8_t, TpcDtype::FP8_143, {1024, 2048, 256, 1, 1}, {}, 3},
        {lw.moe_w13_sc, TpcDtype::FP32, {1024, 256, 1, 1, 1}, {}, 2},
        {lw.moe_w2_fp8_t, TpcDtype::FP8_143, {2048, 512, 256, 1, 1}, {}, 3},
        {lw.moe_w2_sc, TpcDtype::FP32, {2048, 256, 1, 1, 1}, {}, 2},
        {sm_.s_topk_wt, TpcDtype::FP32, {8, M, 1, 1, 1}, {}, 2},
        u_exp_spec,
        {sm_.s_u_tok, TpcDtype::INT32, {max_m, max_u, 1, 1, 1}, {}, 2},
        {sm_.s_w13_q, TpcDtype::INT32, {max_q1 + 1u, 24, 1, 1, 1}, {}, 2},
        {sm_.s_moe_ys, TpcDtype::BF16, {2048, 8, M, 1, 1}, {}, 3},
    };
    lwf.srfs = {M, 8u, 512u, 2048u, 256u, f2u(cfg_.fp8_max), moe_is_direct ? 1u : 0u};
    lwf.grid_size = {24u, 1, 1, 1, 1};
    lwf.num_cores = 24;
    lwf.split_dim = 0;
    lwf.tpc_cmd_flags = kTpcFlagsFast;
    SyncToken tk_lwf = plan.add_tpc_grid(lwf, {tk_pre_w13});
    return {tk_lwf, tk_se_dn};
  }

  TpcKernelLaunch lw13;
  lw13.kernel_addr = k_moe_w13_t_;
  lw13.tensors = {
      {sm_.s_x_fp8, TpcDtype::FP8_143, {2048, M, 1, 1, 1}, {}, 2},
      {sm_.s_x_sc, TpcDtype::FP32, {1, M, 1, 1, 1}, {}, 2},
      {lw.moe_w13_fp8_t, TpcDtype::FP8_143, {1024, 2048, 256, 1, 1}, {}, 3},
      {lw.moe_w13_sc, TpcDtype::FP32, {1024, 256, 1, 1, 1}, {}, 2},
      u_exp_spec,
      {sm_.s_u_tok, TpcDtype::INT32, {max_m, max_u, 1, 1, 1}, {}, 2},
      {sm_.s_w13_q, TpcDtype::INT32, {max_q1 + 1u, 24, 1, 1, 1}, {}, 2},
      {sm_.s_moe_act_fp8, TpcDtype::FP8_143, {512, 8, M, 1, 1}, {}, 3},
      {sm_.s_moe_act_sc, TpcDtype::FP32, {2, 8, M, 1, 1}, {}, 3},
  };
  lw13.srfs = {M, 8u, 512u, 2048u, 256u, f2u(cfg_.fp8_max)};
  lw13.grid_size = {24u, 1, 1, 1, 1};
  lw13.num_cores = 24;
  lw13.split_dim = 0;
  lw13.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_lw13 = plan.add_tpc_grid(lw13, {tk_pre_w13});

  TpcKernelLaunch lw2;
  lw2.kernel_addr = k_moe_w2_t_;
  lw2.tensors = {
      {sm_.s_moe_act_fp8, TpcDtype::FP8_143, {512, 8, M, 1, 1}, {}, 3},
      {sm_.s_moe_act_sc, TpcDtype::FP32, {2, 8, M, 1, 1}, {}, 3},
      {lw.moe_w2_fp8_t, TpcDtype::FP8_143, {2048, 512, 256, 1, 1}, {}, 3},
      {lw.moe_w2_sc, TpcDtype::FP32, {2048, 256, 1, 1, 1}, {}, 2},
      {sm_.s_topk_wt, TpcDtype::FP32, {8, M, 1, 1, 1}, {}, 2},
      u_exp_spec,
      {sm_.s_u_tok, TpcDtype::INT32, {max_m, max_u, 1, 1, 1}, {}, 2},
      {sm_.s_w2_q, TpcDtype::INT32, {max_q2 + 1u, 24, 1, 1, 1}, {}, 2},
      {sm_.s_moe_ys, TpcDtype::BF16, {2048, 8, M, 1, 1}, {}, 3},
  };
  lw2.srfs = {M, 8u, 512u, 2048u, 256u};
  lw2.grid_size = {24u, 1, 1, 1, 1};
  lw2.num_cores = 24;
  lw2.split_dim = 0;
  lw2.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_lw2 = plan.add_tpc_grid(lw2, {tk_lw13});

  // Return BOTH {tk_lw2 (TPC), tk_se_dn (MME)} -> consumed directly by next layer's fused HC combine!
  return {tk_lw2, tk_se_dn};
}

DirectQwen4DecodeEngine::CachedChain&
DirectQwen4DecodeEngine::get_or_build_target_chain(const BucketKey& key) {
  sync_cache_gen();
  auto it = target_cache_.find(key);
  if (it != target_cache_.end()) return it->second;

  const uint32_t B = key.B;
  const uint32_t V = key.V;
  const uint32_t M = B * V;
  const uint32_t M_mme = decode_m_bucket(M);
  const bool is_mrope3 = (key.flags & 1u) != 0;
  const bool use_embeds = (key.flags & 2u) != 0;
  const bool ret_multi = (key.flags & 4u) != 0;
  const uint32_t row_cores = std::min(24u, M);

  CachedChain cc;
  std::vector<DirectPlan*> mut_ptrs;

  const uint32_t n_layers = static_cast<uint32_t>(cfg_.layers.size());
  const uint32_t mon_limit = (rt_.mon_pool_size() > 64u) ? (rt_.mon_pool_size() - 64u) : rt_.mon_pool_size();
  const uint32_t sob_limit = (rt_.sob_pool_size() > 32u) ? (rt_.sob_pool_size() - 32u) : rt_.sob_pool_size();
  const bool qsa_is_dense = (key.max_blks * 32u <= 512u);
  bool qsa_use_hier = false;
  bool qsa_use_shared_v = false;
  for (const auto& lw_chk : cfg_.layers) {
    if (lw_chk.is_qsa) {
      qsa_use_hier = should_use_hier_qsa(lw_chk, B, V, key.max_blks);
      qsa_use_shared_v = should_use_shared_v_qsa(lw_chk, B, V, key.max_blks);
      break;
    }
  }
  const uint32_t sv_n_tiles = (shared_v_nk_ == 1024u) ? 2u : 1u;
  const uint32_t sv_b_max = (sv_n_tiles == 1u) ? 5u : 4u;
  const uint32_t qsa_mme_chunks =
      (M == 1u || (qsa_is_dense && M <= 8u))
          ? 0u
          : (qsa_use_shared_v ? ((B + sv_b_max - 1u) / sv_b_max) : ((M + 11u) / 12u));
  const uint32_t qsa_tiles_per_chunk =
      qsa_is_dense
          ? std::max(1u, (key.max_blks * 128u + 511u) / 512u)
          : (qsa_use_shared_v ? sv_n_tiles : 4u);
  const bool use_fused_moe = should_use_fused_moe(M);
  // Exact monitor counts:
  //   MLP HC + MoE: fused = 4*row_cores + 33 (+15 margin), unfused = legacy 200u
  //   Full GDN Lyr: fused = 9*row_cores + 113 (+15 margin), unfused = legacy 260u
  const uint32_t est_gdn_mons = use_fused_moe ? (9u * row_cores + 128u) : 260u;
  const uint32_t est_gdn_sobs = use_fused_moe ? 24u : 32u;
  const uint32_t est_qsa_attn_mons =
      280u + (qsa_use_hier ? 28u : 0u) + qsa_mme_chunks * qsa_tiles_per_chunk * 56u;
  const uint32_t est_qsa_attn_sobs =
      34u + (qsa_use_hier ? 2u : 0u) + qsa_mme_chunks * qsa_tiles_per_chunk * 6u;
  const uint32_t est_mlp_moe_mons = use_fused_moe ? (4u * row_cores + 48u) : 200u;
  const uint32_t est_mlp_moe_sobs = use_fused_moe ? 14u : 24u;

  std::unique_ptr<DirectPlan> wp;
  uint32_t plan_idx = 0;
  auto start_new_plan = [&](uint32_t first_li) {
    wp = std::make_unique<DirectPlan>(rt_, "q4_dec_p" + std::to_string(plan_idx++) + "_L" + std::to_string(first_li));
  };
  auto flush_plan = [&](const std::vector<SyncToken>& terms) {
    wp->set_terminals(terms);
    mut_ptrs.push_back(wp.get());
    cc.ptrs.push_back(wp.get());
    cc.plans.push_back(std::move(wp));
  };

  start_new_plan(0u);
  PrevSource prev_src{};

  // Prologue: embed_tokens -> s_hyper [M, 8192] + mRoPE cos_sin + vis_groups!
  {
    DirectPlan& plan = *wp;
    TpcKernelLaunch lem;
    lem.kernel_addr = k_embed_init_;
    lem.tensors = {
        {io_.input_ids, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {cfg_.embed_tokens, TpcDtype::BF16, {2048, cfg_.vocab_size, 1, 1, 1}, {}, 2},
        {io_.inputs_embeds, TpcDtype::BF16, {2048, M, 1, 1, 1}, {}, 2},
        {sm_.s_dummy, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 2},
        {sm_.s_dummy, TpcDtype::BF16, {2048, 1, 1, 1, 1}, {}, 1},
        {sm_.s_dummy, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
        {sm_.s_hyper, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
        {sm_.s_dummy, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 2},
    };
    lem.srfs = {M, cfg_.vocab_size, use_embeds ? 1u : 0u, use_embeds ? 1u : 0u, f2u(cfg_.rms_norm_eps)};
    lem.grid_size = {M * 16u, 1, 1, 1, 1};
    lem.num_cores = std::min(24u, M * 16u);
    lem.split_dim = 0;
    lem.tpc_cmd_flags = kTpcFlagsFirst;
    SyncToken tk_lem = plan.add_tpc_grid(lem, {});

    TpcKernelLaunch lcs;
    lcs.kernel_addr = k_mrope_kv_;
    lcs.tensors = {
        {io_.positions, TpcDtype::INT32, {M, is_mrope3 ? 3u : 1u, 1, 1, 1}, {}, 2, 0, true},
        {cfg_.cos_sin_cache, TpcDtype::FP32, {64, cfg_.max_pos, 1, 1, 1}, {}, 2},
        {sm_.s_cs, TpcDtype::FP32, {128, M, 1, 1, 1}, {}, 2},
        {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {sm_.s_vis, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
        {sm_.s_mrope_pos, TpcDtype::INT32, {3, M, 1, 1, 1}, {}, 2},
        {sm_.s_dummy, TpcDtype::BF16, {512, 1, 1, 1, 1}, {}, 2},
        {sm_.s_dummy, TpcDtype::BF16, {9856, 1, 1, 1, 1}, {}, 2},
        {sm_.s_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 1},
        {sm_.s_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 1},
        {sm_.s_dummy, TpcDtype::BF16, {512, 1, 1, 1, 1}, {}, 2},
        {sm_.s_dummy, TpcDtype::BF16, {512, 1, 1, 1, 1}, {}, 2},
        {sm_.s_dummy, TpcDtype::BF16, {128, 4, 1, 1, 1}, {}, 3},
        {sm_.s_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
    };
    lcs.srfs = {0u, M, cfg_.max_pos, is_mrope3 ? 1u : 0u,
                cfg_.mrope_sec_h, cfg_.mrope_sec_w, 1u, f2u(cfg_.rms_norm_eps)};
    lcs.grid_size = {M, 1, 1, 1, 1};
    lcs.num_cores = row_cores;
    lcs.split_dim = 0;
    lcs.tpc_cmd_flags = kTpcFlagsFast;
    SyncToken tk_lcs = plan.add_tpc_grid(lcs, {});
    prev_src = {0u, 0ull, 0ull, 0ull, {tk_lem, tk_lcs}};
  }

  for (uint32_t li = 0; li < n_layers; ++li) {
    const DirectLayerWeights& lw = cfg_.layers[li];
    const uint32_t need_mons =
        lw.is_qsa ? (est_qsa_attn_mons + est_mlp_moe_mons) : est_gdn_mons;
    const uint32_t need_sobs =
        lw.is_qsa ? (est_qsa_attn_sobs + est_mlp_moe_sobs) : est_gdn_sobs;
    const uint32_t ple_mons = (cfg_.ple.enabled && li == cfg_.ple.layer_idx) ? 140u : 0u;
    if (li > 0u && (wp->num_monitors_used() + need_mons + ple_mons > mon_limit ||
                    wp->num_sobs_used() + need_sobs + 16u > sob_limit)) {
      flush_plan(prev_src.waits);
      start_new_plan(li);
      prev_src.waits.clear();  // Previous plan finished via ARCFARM_0 fence!
    }

    // Layer 1 PLE (fuses L0 MoE combine into lc mode 3!)
    if (cfg_.ple.enabled && li == cfg_.ple.layer_idx) {
      SyncToken tk_ple = emit_ple_layer(*wp, B, V, M_mme, prev_src);
      prev_src = {0u, 0ull, 0ull, 0ull, {tk_ple}};
    }

    // Attn HC (fuses prev MoE combine+SE+SumK + HC + FP8 quant!) -> s_x_fp8, s_x_sc, s_inj
    SyncToken tk_ahc = emit_hc(*wp, lw.attn_hc, M, M_mme, prev_src, true, true,
                               0ull, sm_.s_inj, 0ull, kTpcFlagsFast);

    // Attention (GDN or QSA) -> s_o_raw (MME output token!)
    SyncToken tk_attn{};
    if (!lw.is_qsa) {
      tk_attn = emit_gdn_layer(*wp, lw, B, V, M_mme, {tk_ahc});
    } else {
      tk_attn = emit_qsa_layer(*wp, lw, B, V, M_mme, key.max_blks, {tk_ahc});
    }

    // Safety split between QSA attention and MLP+MoE when monitor budget is tight (e.g., M=48..64).
    std::vector<SyncToken> attn_waits = {tk_attn};
    if (wp->num_monitors_used() + est_mlp_moe_mons > mon_limit ||
        wp->num_sobs_used() + est_mlp_moe_sobs > sob_limit) {
      flush_plan(attn_waits);
      start_new_plan(li);
      attn_waits.clear();
    }

    // MLP HC (fuses attn o_proj dequant + HC + FP8 quant!) -> s_x_fp8, s_x_sc, s_inj
    PrevSource attn_prev{
        1u, sm_.s_o_raw, sm_.s_attn_sc,
        lw.is_qsa ? lw.qsa_w_o_sc : lw.gdn_w_out_sc,
        std::move(attn_waits)};
    SyncToken tk_mhc = emit_hc(*wp, lw.mlp_hc, M, M_mme, attn_prev, true, true,
                               0ull, sm_.s_inj, 0ull, kTpcFlagsFast, nullptr, false);

    // MoE + SharedExpert -> {tk_lw2, tk_se_dn}
    std::vector<SyncToken> moe_tks = emit_moe_layer(*wp, lw, M, M_mme, {tk_mhc});
    prev_src = {2u, sm_.s_se_dn_raw, sm_.s_se_act_sc, lw.moe_w_se_dn_sc, std::move(moe_tks)};
  }

  // Final HC (fuses last layer's MoE combine+SE+SumK!) -> io_.sample_out & io_.multi_out!
  if (wp->num_monitors_used() + 80u > rt_.mon_pool_size() - 64u ||
      wp->num_sobs_used() + 20u > rt_.sob_pool_size() - 32u) {
    flush_plan(prev_src.waits);
    start_new_plan(n_layers);
    prev_src.waits.clear();
  }
  {
    SyncToken tk_extra{};
    SyncToken tk_fin = emit_hc(*wp, cfg_.final_hc, M, M_mme, prev_src, false, false,
                               io_.sample_out, sm_.s_dummy,
                               ret_multi ? io_.multi_out : 0ull,
                               kTpcFlagsFast, &tk_extra);
    if (tk_extra.valid()) {
      flush_plan({tk_fin, tk_extra});
    } else {
      flush_plan({tk_fin});
    }
  }

  if (rt_.ensure_hbm_cache_headroom(16ull * 1024ull * 1024ull)) {
    sync_cache_gen();
  }
  DirectPlan::finalize_batch_mode(rt_, mut_ptrs, DirectPlan::AllocMode::CACHE);
  auto [ins, _] = target_cache_.emplace(key, std::move(cc));
  return ins->second;
}

DirectQwen4DecodeEngine::CachedChain&
DirectQwen4DecodeEngine::get_or_build_mtp_chain(const BucketKey& key) {
  sync_cache_gen();
  auto it = mtp_cache_.find(key);
  if (it != mtp_cache_.end()) return it->second;
  if (!cfg_.mtp.enabled) {
    throw std::runtime_error("DirectQwen4DecodeEngine: MTP weights not configured");
  }

  const uint32_t B = key.B;
  const uint32_t V = key.V;
  const uint32_t M = B * V;
  const uint32_t M_mme = decode_m_bucket(M);
  const uint32_t M4_mme = decode_m4_bucket(4u * M);
  const bool is_mrope3 = (key.flags & 1u) != 0;
  const bool use_embeds = (key.flags & 2u) != 0;
  const uint32_t row_cores = std::min(24u, M);
  const uint32_t row4_cores = std::min(24u, 4u * M);

  CachedChain cc;
  auto wp = std::make_unique<DirectPlan>(rt_, "q4_mtp_1L");
  DirectPlan& plan = *wp;

  // 1. mRoPE cs + vis_groups
  TpcKernelLaunch lcs;
  lcs.kernel_addr = k_mrope_kv_;
  lcs.tensors = {
      {io_.positions, TpcDtype::INT32, {M, is_mrope3 ? 3u : 1u, 1, 1, 1}, {}, 2, 0, true},
      {cfg_.cos_sin_cache, TpcDtype::FP32, {64, cfg_.max_pos, 1, 1, 1}, {}, 2},
      {sm_.s_cs, TpcDtype::FP32, {128, M, 1, 1, 1}, {}, 2},
      {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
      {sm_.s_vis, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
      {sm_.s_mrope_pos, TpcDtype::INT32, {3, M, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::BF16, {512, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::BF16, {9856, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 1},
      {sm_.s_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 1},
      {sm_.s_dummy, TpcDtype::BF16, {512, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::BF16, {512, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::BF16, {128, 4, 1, 1, 1}, {}, 3},
      {sm_.s_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
  };
  lcs.srfs = {0u, M, cfg_.max_pos, is_mrope3 ? 1u : 0u,
              cfg_.mrope_sec_h, cfg_.mrope_sec_w, 1u, f2u(cfg_.rms_norm_eps)};
  lcs.grid_size = {M, 1, 1, 1, 1};
  lcs.num_cores = row_cores;
  lcs.split_dim = 0;
  lcs.tpc_cmd_flags = kTpcFlagsFirst;
  (void)plan.add_tpc_grid(lcs, {});

  // 2. MTP _project_inputs: Gemma RMSNorm on embed (2048) & prev_multi_h (8192)
  TpcKernelLaunch ln;
  ln.kernel_addr = k_embed_init_;
  ln.tensors = {
      {io_.input_ids, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
      {cfg_.embed_tokens, TpcDtype::BF16, {2048, cfg_.vocab_size, 1, 1, 1}, {}, 2},
      {io_.inputs_embeds, TpcDtype::BF16, {2048, M, 1, 1, 1}, {}, 2},
      {io_.prev_multi_h, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
      {cfg_.mtp.enorm_w_p1, TpcDtype::BF16, {2048, 1, 1, 1, 1}, {}, 1},
      {cfg_.mtp.hnorm_w_p1, TpcDtype::BF16, {8192, 1, 1, 1, 1}, {}, 1},
      {sm_.s_mtp_enorm, TpcDtype::BF16, {2048, M, 1, 1, 1}, {}, 2},
      {sm_.s_mtp_hnorm, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
  };
  ln.srfs = {M, cfg_.vocab_size, 2u, use_embeds ? 1u : 0u, f2u(cfg_.rms_norm_eps)};
  ln.grid_size = {M, 1, 1, 1, 1};
  ln.num_cores = row_cores;
  ln.split_dim = 0;
  ln.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_ln = plan.add_tpc_grid(ln, {});

  // 3. Overlapped fc_embedding [M, 2048 -> 2048] -> s_block_out || fc_hidden [4*M, 2048 -> 2048] -> s_hyper!
  //    Disjoint scratch: fc_emb uses (s_mtp_enorm, s_x_fp8, s_x_sc, s_o_raw, s_block_out);
  //    fc_hid uses (s_mtp_hnorm, s_mtp_fc_fp8, s_mtp_fc_sc, s_mtp_fc_raw, s_hyper) + EDMA s_inj.
  //    Emit lqh + tk_inj1 + p_fch BEFORE lee so TPC runs lqh under p_fce, MME runs p_fce -> p_fch
  //    back-to-back, and TPC runs lee under p_fch!
  TpcKernelLaunch lqe;
  lqe.kernel_addr = k_quant_rows_;
  lqe.tensors = {
      {sm_.s_mtp_enorm, TpcDtype::BF16, {2048, M, 1, 1, 1}, {}, 2},
      {sm_.s_x_fp8, TpcDtype::FP8_143, {2048, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_x_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
  };
  lqe.srfs = {0u, M, 2048u, f2u(cfg_.fp8_max), 0u};
  lqe.grid_size = {M, 1, 1, 1, 1};
  lqe.num_cores = row_cores;
  lqe.split_dim = 0;
  lqe.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_qe = plan.add_tpc_grid(lqe, {});

  const MmeGemmProgram& p_fce = rt_.mme_cache().get(
      {M_mme, 2048u, 2048u, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
  SyncToken tk_fe = plan.add_mme_gemm_batch_progs(
      {{&p_fce, sm_.s_x_fp8, cfg_.mtp.fc_emb_fp8, sm_.s_o_raw, 0}}, {tk_qe});

  // 4. fc_hidden [4*M, 2048 -> 2048] quant + EDMA memset s_inj = 1.0 + MME (queued under p_fce!)
  TpcKernelLaunch lqh;
  lqh.kernel_addr = k_quant_rows_;
  lqh.tensors = {
      {sm_.s_mtp_hnorm, TpcDtype::BF16, {2048, 4u * M, 1, 1, 1}, {}, 2},
      {sm_.s_mtp_fc_fp8, TpcDtype::FP8_143, {2048, M4_mme, 1, 1, 1}, {}, 2},
      {sm_.s_mtp_fc_sc, TpcDtype::FP32, {M4_mme, 1, 1, 1, 1}, {}, 1},
  };
  lqh.srfs = {0u, 4u * M, 2048u, f2u(cfg_.fp8_max), 0u};
  lqh.grid_size = {4u * M, 1, 1, 1, 1};
  lqh.num_cores = row4_cores;
  lqh.split_dim = 0;
  lqh.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_qh = plan.add_tpc_grid(lqh, {tk_ln});

  // Wait tk_qh so EDMA memset runs strictly under p_fch and CANNOT fire FENCE2 before lqh consumes tk_ln!
  SyncToken tk_inj1 = plan.add_edma_memset(sm_.s_inj, 0x3F803F803F803F80ull, uint64_t(M) * 8ull, {tk_qh}, 1);

  const MmeGemmProgram& p_fch = rt_.mme_cache().get(
      {M4_mme, 2048u, 2048u, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
  SyncToken tk_fh = plan.add_mme_gemm_batch_progs(
      {{&p_fch, sm_.s_mtp_fc_fp8, cfg_.mtp.fc_hid_fp8, sm_.s_mtp_fc_raw, 0}}, {tk_qh});

  // Run fc_embedding epilogue under p_fch (FENCE3 <- tk_fe), then fc_hidden epilogue (FENCE3 <- tk_fh).
  TpcKernelLaunch lee;
  lee.kernel_addr = k_epilogue_;
  lee.tensors = {
      {sm_.s_o_raw, TpcDtype::BF16, {2048, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_x_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
      {cfg_.mtp.fc_emb_sc, TpcDtype::FP32, {2048, 1, 1, 1, 1}, {}, 1},
      {sm_.s_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::BF16, {1, 1, 1, 1, 1}, {}, 2},
      {sm_.s_block_out, TpcDtype::BF16, {2048, M, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::FP8_143, {256, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
  };
  lee.srfs = {0u, 0u, M, 2048u, 0u, f2u(1.0f), f2u(cfg_.fp8_max)};
  lee.grid_size = {M, 1, 1, 1, 1};
  lee.num_cores = row_cores;
  lee.split_dim = 0;
  lee.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_lee = plan.add_tpc_grid(lee, {tk_fe});

  TpcKernelLaunch leh;
  leh.kernel_addr = k_epilogue_;
  leh.tensors = {
      {sm_.s_mtp_fc_raw, TpcDtype::BF16, {2048, M4_mme, 1, 1, 1}, {}, 2},
      {sm_.s_mtp_fc_sc, TpcDtype::FP32, {M4_mme, 1, 1, 1, 1}, {}, 1},
      {cfg_.mtp.fc_hid_sc, TpcDtype::FP32, {2048, 1, 1, 1, 1}, {}, 1},
      {sm_.s_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::BF16, {1, 1, 1, 1, 1}, {}, 2},
      {sm_.s_hyper, TpcDtype::BF16, {2048, 4u * M, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::FP8_143, {256, 1, 1, 1, 1}, {}, 2},
      {sm_.s_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
  };
  leh.srfs = {0u, 0u, 4u * M, 2048u, 0u, f2u(1.0f), f2u(cfg_.fp8_max)};
  leh.grid_size = {4u * M, 1, 1, 1, 1};
  leh.num_cores = row4_cores;
  leh.split_dim = 0;
  leh.tpc_cmd_flags = kTpcFlagsFast;
  SyncToken tk_leh = plan.add_tpc_grid(leh, {tk_fh});

  // 5. MTP Layer L40 (QSA + MoE) + Final HC!
  //    Wait explicitly on tk_lee (s_block_out), tk_leh (s_hyper), and tk_inj1 (s_inj).
  //    All three fire FENCE2 strictly after lqh has consumed tk_ln (FENCE2)!
  const DirectLayerWeights& lw = cfg_.mtp.layer;
  PrevSource mtp_in{4u, sm_.s_block_out, 0ull, 0ull, {tk_lee, tk_leh, tk_inj1}};
  SyncToken tk_ahc = emit_hc(plan, lw.attn_hc, M, M_mme, mtp_in, true, true, 0ull, sm_.s_inj, 0ull, kTpcFlagsFast);

  std::vector<DirectPlan*> mut_ptrs;
  DirectPlan* cur_plan = wp.get();
  const uint32_t mon_limit = (rt_.mon_pool_size() > 64u) ? (rt_.mon_pool_size() - 64u) : rt_.mon_pool_size();
  const uint32_t sob_limit = (rt_.sob_pool_size() > 32u) ? (rt_.sob_pool_size() - 32u) : rt_.sob_pool_size();
  const bool qsa_is_dense = (key.max_blks * 32u <= 512u);
  const bool qsa_use_hier = should_use_hier_qsa(lw, B, V, key.max_blks);
  const bool qsa_use_shared_v = should_use_shared_v_qsa(lw, B, V, key.max_blks);
  const uint32_t sv_n_tiles = (shared_v_nk_ == 1024u) ? 2u : 1u;
  const uint32_t sv_b_max = (sv_n_tiles == 1u) ? 5u : 4u;
  const uint32_t qsa_mme_chunks =
      (M == 1u || (qsa_is_dense && M <= 8u))
          ? 0u
          : (qsa_use_shared_v ? ((B + sv_b_max - 1u) / sv_b_max) : ((M + 11u) / 12u));
  const uint32_t qsa_tiles_per_chunk =
      qsa_is_dense
          ? std::max(1u, (key.max_blks * 128u + 511u) / 512u)
          : (qsa_use_shared_v ? sv_n_tiles : 4u);
  const uint32_t est_qsa_attn_mons =
      280u + (qsa_use_hier ? 28u : 0u) + qsa_mme_chunks * qsa_tiles_per_chunk * 56u;
  const uint32_t est_qsa_attn_sobs =
      34u + (qsa_use_hier ? 2u : 0u) + qsa_mme_chunks * qsa_tiles_per_chunk * 6u;
  const bool use_fused_moe = should_use_fused_moe(M);
  // MLP HC + MoE + Final HC: fused exact max = 8*row_cores + 42 (+18 margin), unfused legacy 280u
  const uint32_t est_mlp_moe_mons = use_fused_moe ? (8u * row_cores + 60u) : 280u;
  const uint32_t est_mlp_moe_sobs = use_fused_moe ? 20u : 32u;

  std::vector<SyncToken> ahc_waits = {tk_ahc};
  // Safety split before QSA attention when projection + QSA would exceed SM2 monitor pool (e.g., B=12, V=4 -> M=48).
  if (cur_plan->num_monitors_used() + est_qsa_attn_mons > mon_limit ||
      cur_plan->num_sobs_used() + est_qsa_attn_sobs > sob_limit) {
    cur_plan->set_terminals(ahc_waits);
    mut_ptrs.push_back(cur_plan);
    cc.ptrs.push_back(cur_plan);
    cc.plans.push_back(std::move(wp));
    wp = std::make_unique<DirectPlan>(rt_, "q4_mtp_1L_qsa");
    cur_plan = wp.get();
    ahc_waits.clear();
  }

  const bool is_commit_step = (key.flags & 16u) == 0;
  SyncToken tk_qsa = emit_qsa_layer(*cur_plan, lw, B, V, M_mme, key.max_blks, ahc_waits, is_commit_step);

  std::vector<SyncToken> qsa_waits = {tk_qsa};
  // Safety split between QSA attention and MLP+MoE+FinalHC when monitor budget is tight.
  if (cur_plan->num_monitors_used() + est_mlp_moe_mons > mon_limit ||
      cur_plan->num_sobs_used() + est_mlp_moe_sobs > sob_limit) {
    cur_plan->set_terminals(qsa_waits);
    mut_ptrs.push_back(cur_plan);
    cc.ptrs.push_back(cur_plan);
    cc.plans.push_back(std::move(wp));
    wp = std::make_unique<DirectPlan>(rt_, "q4_mtp_1L_moe");
    cur_plan = wp.get();
    qsa_waits.clear();
  }

  SyncToken tk_extra{};
  PrevSource qsa_prev{1u, sm_.s_o_raw, sm_.s_attn_sc, lw.qsa_w_o_sc, std::move(qsa_waits)};
  SyncToken tk_mhc = emit_hc(*cur_plan, lw.mlp_hc, M, M_mme, qsa_prev, true, true, 0ull, sm_.s_inj, 0ull, kTpcFlagsFast, nullptr, false);
  std::vector<SyncToken> moe_tks = emit_moe_layer(*cur_plan, lw, M, M_mme, {tk_mhc});
  PrevSource moe_prev{2u, sm_.s_se_dn_raw, sm_.s_se_act_sc, lw.moe_w_se_dn_sc, std::move(moe_tks)};
  SyncToken tk_fin = emit_hc(*cur_plan, cfg_.mtp.final_hc, M, M_mme, moe_prev, false, false,
                             io_.sample_out, sm_.s_dummy, io_.multi_out, kTpcFlagsFast, &tk_extra);

  if (tk_extra.valid()) {
    cur_plan->set_terminals({tk_fin, tk_extra});
  } else {
    cur_plan->set_terminals({tk_fin});
  }
  mut_ptrs.push_back(cur_plan);
  cc.ptrs.push_back(cur_plan);
  cc.plans.push_back(std::move(wp));
  if (rt_.ensure_hbm_cache_headroom(4ull * 1024ull * 1024ull)) {
    sync_cache_gen();
  }
  DirectPlan::finalize_batch_mode(rt_, mut_ptrs, DirectPlan::AllocMode::CACHE);
  auto [ins, _] = mtp_cache_.emplace(key, std::move(cc));
  return ins->second;
}

DirectPlan& DirectQwen4DecodeEngine::get_or_build_lm_head_plan(uint32_t M) {
  sync_cache_gen();
  auto it = lm_head_cache_.find(M);
  if (it != lm_head_cache_.end()) return *it->second;
  if (cfg_.lm_head_fp8 == 0 || cfg_.lm_head_sc == 0) {
    throw std::runtime_error("DirectQwen4DecodeEngine: lm_head weights not configured");
  }
  const uint32_t M_mme = decode_m_bucket(M);
  const uint32_t row_cores = std::min(24u, M);
  const uint32_t V_vocab = cfg_.vocab_size;

  auto wp = std::make_unique<DirectPlan>(rt_, "q4_lm_head_M" + std::to_string(M));
  DirectPlan& plan = *wp;

  // 1. Quantize io_.sample_out [M, 2048] BF16 -> s_x_fp8 [M_mme, 2048] + s_x_sc [M_mme]
  TpcKernelLaunch lq;
  lq.kernel_addr = k_quant_rows_;
  lq.tensors = {
      {io_.sample_out, TpcDtype::BF16, {2048, M, 1, 1, 1}, {}, 2},
      {sm_.s_x_fp8, TpcDtype::FP8_143, {2048, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_x_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
  };
  lq.srfs = {0u, M, 2048u, f2u(cfg_.fp8_max), 1u};  // lm_head.weight is checkpoint linear FP8!
  lq.grid_size = {M, 1, 1, 1, 1};
  lq.num_cores = row_cores;
  lq.split_dim = 0;
  lq.tpc_cmd_flags = kTpcFlagsFirst;
  SyncToken tk_qx = plan.add_tpc_grid(lq, {});

  // 2. Ping-pong 2xMME FP8 [M_mme, 2048] x [n_act, 2048]^T (N_tile = 32768 -> ONLY 8 tiles!)
  //    overlapped with 24-core mode-5 BF16 epilogue -> io_.h_idx_scratch [V_vocab, M]!
  const uint32_t n_tiles = (V_vocab + kLmHeadTileN - 1u) / kLmHeadTileN;
  SyncToken tk_prev_epi[2] = {{}, {}};
  SyncToken tk_last_epi{};
  for (uint32_t ni = 0u; ni < n_tiles; ++ni) {
    const uint32_t slot = ni & 1u;
    const uint32_t col_base = ni * kLmHeadTileN;
    const uint32_t n_act = std::min(kLmHeadTileN, V_vocab - col_base);
    const MmeGemmProgram& prog = rt_.mme_cache().get(
        {M_mme, 2048u, n_act, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
    std::vector<SyncToken> mme_w;
    if (ni == 0u) {
      mme_w.push_back(tk_qx);
    } else if (tk_prev_epi[slot].valid()) {
      mme_w.push_back(tk_prev_epi[slot]);
    }
    const uint64_t w_sub = cfg_.lm_head_fp8 + uint64_t(col_base) * 2048ull;
    SyncToken tk_mme = plan.add_mme_gemm_batch_progs(
        {{&prog, sm_.s_x_fp8, w_sub, sm_.s_lm_y[slot], 0}}, mme_w);

    TpcKernelLaunch le;
    le.kernel_addr = k_epilogue_;
    le.tensors = {
        {sm_.s_lm_y[slot], TpcDtype::BF16, {n_act, M_mme, 1, 1, 1}, {}, 2},
        {sm_.s_x_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
        {cfg_.lm_head_sc, TpcDtype::FP32, {V_vocab, 1, 1, 1, 1}, {}, 1},
        {sm_.s_dummy, TpcDtype::BF16, {128, 1, 1, 1, 1}, {}, 2},
        {sm_.s_dummy, TpcDtype::BF16, {1, 1, 1, 1, 1}, {}, 2},
        {io_.h_idx_scratch, TpcDtype::BF16, {V_vocab, M, 1, 1, 1}, {}, 2},
        {sm_.s_dummy, TpcDtype::FP8_143, {256, 1, 1, 1, 1}, {}, 2},
        {sm_.s_dummy, TpcDtype::FP32, {1, 1, 1, 1, 1}, {}, 1},
    };
    le.srfs = {0u, col_base, M, n_act, 5u, f2u(1.0f), f2u(cfg_.fp8_max)};
    le.grid_size = {M * (n_act >> 7), 1, 1, 1, 1};
    le.num_cores = 24;
    le.split_dim = 0;
    le.tpc_cmd_flags = kTpcFlagsFast;
    tk_last_epi = plan.add_tpc_grid(le, {tk_mme});
    tk_prev_epi[slot] = tk_last_epi;
  }

  plan.set_terminals({tk_last_epi});
  if (rt_.ensure_hbm_cache_headroom(1ull * 1024ull * 1024ull)) {
    sync_cache_gen();
  }
  plan.finalize_mode(DirectPlan::AllocMode::CACHE);
  auto [ins, _] = lm_head_cache_.emplace(M, std::move(wp));
  return *ins->second;
}

DirectPlan& DirectQwen4DecodeEngine::get_or_build_lm_head_argmax_plan(
    uint32_t M, bool is_target) {
  sync_cache_gen();
  const uint32_t ckey = (M << 1) | (is_target ? 1u : 0u);
  auto it = lm_head_argmax_cache_.find(ckey);
  if (it != lm_head_argmax_cache_.end()) return *it->second;
  if (cfg_.lm_head_fp8 == 0 || cfg_.lm_head_sc == 0) {
    throw std::runtime_error("DirectQwen4DecodeEngine: lm_head weights not configured");
  }
  const uint32_t M_mme = decode_m_bucket(M);
  const uint32_t row_cores = std::min(24u, M);
  const uint32_t V_vocab = cfg_.vocab_size;
  const uint32_t n_chunks = (M <= 12u) ? std::max(1u, 24u / M) : 1u;
  const uint32_t epi_cores = std::min(24u, M * n_chunks);
  const uint64_t out_addr = is_target ? io_.target_argmax : io_.mtp_tok;

  auto wp = std::make_unique<DirectPlan>(
      rt_, std::string(is_target ? "q4_tgt_lm_am_M" : "q4_mtp_lm_am_M") + std::to_string(M));
  DirectPlan& plan = *wp;

  // 1. Quantize io_.sample_out [M, 2048] BF16 -> s_x_fp8 [M_mme, 2048] + s_x_sc [M_mme]
  TpcKernelLaunch lq;
  lq.kernel_addr = k_quant_rows_;
  lq.tensors = {
      {io_.sample_out, TpcDtype::BF16, {2048, M, 1, 1, 1}, {}, 2},
      {sm_.s_x_fp8, TpcDtype::FP8_143, {2048, M_mme, 1, 1, 1}, {}, 2},
      {sm_.s_x_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
  };
  lq.srfs = {0u, M, 2048u, f2u(cfg_.fp8_max), 1u};  // lm_head.weight is checkpoint linear FP8!
  lq.grid_size = {M, 1, 1, 1, 1};
  lq.num_cores = row_cores;
  lq.split_dim = 0;
  lq.tpc_cmd_flags = kTpcFlagsFirst;
  SyncToken tk_qx = plan.add_tpc_grid(lq, {});

  // 2. Ping-pong 2xMME FP8 [M_mme, 2048] x [n_act, 2048]^T (N_tile = 32768 -> 8 tiles)
  //    overlapped with 24-core fused BF16 dequant + argmax (ZERO writes to io_.h_idx_scratch!).
  const uint32_t n_tiles = (V_vocab + kLmHeadTileN - 1u) / kLmHeadTileN;
  SyncToken tk_prev_epi[2] = {{}, {}};
  SyncToken tk_last_epi{};
  for (uint32_t ni = 0u; ni < n_tiles; ++ni) {
    const uint32_t slot = ni & 1u;
    const uint32_t col_base = ni * kLmHeadTileN;
    const uint32_t n_act = std::min(kLmHeadTileN, V_vocab - col_base);
    const uint32_t tile_flags =
        ((ni == 0u) ? 1u : 0u) | ((ni + 1u == n_tiles) ? 2u : 0u);
    const MmeGemmProgram& prog = rt_.mme_cache().get(
        {M_mme, 2048u, n_act, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
    std::vector<SyncToken> mme_w;
    if (ni == 0u) {
      mme_w.push_back(tk_qx);
    } else if (tk_prev_epi[slot].valid()) {
      mme_w.push_back(tk_prev_epi[slot]);
    }
    const uint64_t w_sub = cfg_.lm_head_fp8 + uint64_t(col_base) * 2048ull;
    SyncToken tk_mme = plan.add_mme_gemm_batch_progs(
        {{&prog, sm_.s_x_fp8, w_sub, sm_.s_lm_y[slot], 0}}, mme_w);

    TpcKernelLaunch le;
    le.kernel_addr = k_lm_epilogue_argmax_;
    le.tensors = {
        {sm_.s_lm_y[slot], TpcDtype::BF16, {n_act, M_mme, 1, 1, 1}, {}, 2},
        {sm_.s_x_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
        {cfg_.lm_head_sc, TpcDtype::FP32, {V_vocab, 1, 1, 1, 1}, {}, 1},
        {sm_.s_lm_part_v, TpcDtype::FP32, {64u, M, 1, 1, 1}, {}, 2, 0, true},
        {sm_.s_lm_part_i, TpcDtype::INT32, {64u, M, 1, 1, 1}, {}, 2, 0, true},
        {out_addr, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
    };
    le.srfs = {0u, M, V_vocab, col_base, n_act, n_chunks, tile_flags};
    le.grid_size = {M * n_chunks, 1, 1, 1, 1};
    le.num_cores = epi_cores;
    le.split_dim = 0;
    le.tpc_cmd_flags = (ni == 0u) ? kTpcFlagsFirst : kTpcFlagsFast;
    tk_last_epi = plan.add_tpc_grid(le, {tk_mme});
    tk_prev_epi[slot] = tk_last_epi;
  }

  // 3. Stage-2 reduction over n_chunks (<= 24) per row when n_chunks > 1 (M <= 12).
  //    When n_chunks == 1 (M >= 13), the final tile wrote out_argmax directly!
  SyncToken tk_term = tk_last_epi;
  if (n_chunks > 1u) {
    TpcKernelLaunch l1;
    l1.kernel_addr = k_lm_epilogue_argmax_;
    l1.tensors = {
        {sm_.s_lm_y[0], TpcDtype::BF16, {128u, 1u, 1, 1, 1}, {}, 2},
        {sm_.s_x_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
        {cfg_.lm_head_sc, TpcDtype::FP32, {V_vocab, 1, 1, 1, 1}, {}, 1},
        {sm_.s_lm_part_v, TpcDtype::FP32, {64u, M, 1, 1, 1}, {}, 2, 0, true},
        {sm_.s_lm_part_i, TpcDtype::INT32, {64u, M, 1, 1, 1}, {}, 2, 0, true},
        {out_addr, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
    };
    l1.srfs = {1u, M, V_vocab, 0u, 0u, n_chunks, 0u};
    l1.grid_size = {M, 1, 1, 1, 1};
    l1.num_cores = row_cores;
    l1.split_dim = 0;
    l1.tpc_cmd_flags = kTpcFlagsFast;
    tk_term = plan.add_tpc_grid(l1, {tk_last_epi});
  }

  plan.set_terminals({tk_term});
  if (rt_.ensure_hbm_cache_headroom(1ull * 1024ull * 1024ull)) {
    sync_cache_gen();
  }
  plan.finalize_mode(DirectPlan::AllocMode::CACHE);
  auto [ins, _] = lm_head_argmax_cache_.emplace(ckey, std::move(wp));
  return *ins->second;
}

DirectDecodeStats DirectQwen4DecodeEngine::run_lm_head(
    uint64_t hidden_addr, uint64_t logits_addr, uint32_t M) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectDecodeStats stats{};
  if (M == 0 || M > 64u) {
    throw std::runtime_error("DirectQwen4DecodeEngine::run_lm_head expects 1 <= M <= 64");
  }
  sync_cache_gen();
  stats.cache_hit = (lm_head_cache_.find(M) != lm_head_cache_.end());
  DirectPlan& lm_plan = get_or_build_lm_head_plan(M);

  rt_.reset_hbm_scratch();
  auto pro = std::make_unique<DirectPlan>(rt_, "q4_lm_pro");
  SyncToken tk_p = pro->add_edma_copy(hidden_addr, io_.sample_out, uint64_t(M) * 2048ull * 2ull, {}, 5);
  pro->set_terminals({tk_p});

  auto epi = std::make_unique<DirectPlan>(rt_, "q4_lm_epi");
  SyncToken tk_e = epi->add_edma_copy(io_.h_idx_scratch, logits_addr, uint64_t(M) * uint64_t(cfg_.vocab_size) * 2ull, {}, 5);
  epi->set_terminals({tk_e});

  std::vector<DirectPlan*> trans_ptrs = {pro.get(), epi.get()};
  DirectPlan::finalize_batch(rt_, trans_ptrs, /*transient=*/true);

  std::vector<const DirectPlan*> run_list = {pro.get(), &lm_plan, epi.get()};
  auto t1 = Clock::now();
  rt_.run_chain(run_list);
  auto t2 = Clock::now();

  stats.copy_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  stats.num_plans = 3u;
  return stats;
}

DirectDecodeStats DirectQwen4DecodeEngine::run_target_step(
    const DirectDecodeStepArgs& args) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectDecodeStats stats{};
  const uint32_t B = args.B;
  const uint32_t V = args.V;
  const uint32_t M = B * V;
  if (M == 0 || M > 64u || B > 16u || args.max_blks > 8192u) {
    throw std::runtime_error("DirectQwen4DecodeEngine: step dims exceed B<=16, M<=64, max_blks<=8192");
  }

  sync_cache_gen();
  const bool with_lm_head = (args.logits_out != 0 && cfg_.lm_head_fp8 != 0);
  DirectPlan* lm_plan_ptr = with_lm_head ? &get_or_build_lm_head_plan(M) : nullptr;
  const uint32_t bucket_blks = decode_blks_bucket(args.max_blks);
  BucketKey key{
      B, V, bucket_blks,
      static_cast<uint8_t>((args.is_mrope3 ? 1u : 0u) |
                           (args.use_inputs_embeds ? 2u : 0u) |
                           (args.return_multi_hidden ? 4u : 0u))};
  stats.cache_hit = (target_cache_.find(key) != target_cache_.end());
  CachedChain& chain = get_or_build_target_chain(key);
  if (with_lm_head) {
    // Re-fetch lm_head plan pointer in case get_or_build_target_chain triggered cache eviction.
    lm_plan_ptr = &get_or_build_lm_head_plan(M);
  }

  {
    int32_t tail_ids[16] = {};
    for (uint32_t b = 0; b < B; ++b) {
      tail_ids[b] = (b < args.req_tail_ids.size()) ? args.req_tail_ids[b] : static_cast<int32_t>(b);
    }
    rt_.h2d_sync(io_.req_tail_ids, tail_ids, B * sizeof(int32_t));
  }
  rt_.reset_hbm_scratch();
  auto pro = std::make_unique<DirectPlan>(rt_, "q4_dec_pro");
  std::vector<EdmaCopyItem> cp_in;
  cp_in.reserve(24 + B);
  if (sram_weights_dirty_ && pinned_bytes_ > 0) {
    cp_in.push_back({pinned_hbm_backup_, pinned_sram_base_, static_cast<uint32_t>(pinned_bytes_), false});
    stats.restored_sram_weights = true;
  }
  if (args.input_ids) cp_in.push_back({args.input_ids, io_.input_ids, M * 4u, false});
  if (args.use_inputs_embeds && args.inputs_embeds) {
    cp_in.push_back({args.inputs_embeds, io_.inputs_embeds, M * 2048u * 2u, false});
  }
  if (args.positions) {
    cp_in.push_back({args.positions, io_.positions, (args.is_mrope3 ? 3u : 1u) * M * 4u, false});
  }
  if (args.slot_mapping) cp_in.push_back({args.slot_mapping, io_.slot_mapping, M * 4u, false});
  if (args.qsa_bt) {
    const uint32_t src_stride = args.qsa_bt_stride ? args.qsa_bt_stride : args.max_blks;
    if (args.max_blks == bucket_blks && src_stride == bucket_blks) {
      cp_in.push_back({args.qsa_bt, io_.qsa_bt, B * bucket_blks * 4u, false});
    } else {
      for (uint32_t b = 0; b < B; ++b) {
        cp_in.push_back({args.qsa_bt + uint64_t(b) * src_stride * 4u,
                         io_.qsa_bt + uint64_t(b) * bucket_blks * 4u,
                         args.max_blks * 4u, false});
      }
    }
  }
  if (args.qsa_lpos) cp_in.push_back({args.qsa_lpos, io_.qsa_lpos, M * 4u, false});
  const uint32_t ng = std::clamp(args.num_gdn_groups, 1u, 4u);
  if (args.gdn_load_slots) {
    for (uint32_t g = 0; g < 4u; ++g) {
      const uint32_t src_g = (g < ng) ? g : 0u;
      cp_in.push_back({args.gdn_load_slots + uint64_t(src_g) * B * 4ull,
                       io_.gdn_load + uint64_t(g) * 64ull, B * 4u, false});
    }
  }
  if (args.gdn_store_slots) {
    for (uint32_t g = 0; g < 4u; ++g) {
      const uint32_t src_g = (g < ng) ? g : 0u;
      cp_in.push_back({args.gdn_store_slots + uint64_t(src_g) * M * 4ull,
                       io_.gdn_store + uint64_t(g) * 256ull, M * 4u, false});
    }
  }
  if (args.qsa_load_slots) cp_in.push_back({args.qsa_load_slots, io_.qsa_load, B * 4u, false});
  if (args.qsa_store_slots) cp_in.push_back({args.qsa_store_slots, io_.qsa_store, M * 4u, false});
  if (cfg_.ple.enabled) {
    if (args.ple_load_slots) cp_in.push_back({args.ple_load_slots, io_.ple_load, B * 4u, false});
    if (args.ple_store_slots) cp_in.push_back({args.ple_store_slots, io_.ple_store, M * 4u, false});
    if (args.ple_has_init) cp_in.push_back({args.ple_has_init, io_.ple_has_init, B * 4u, false});
    if (args.ple_actual_lens) cp_in.push_back({args.ple_actual_lens, io_.ple_act_lens, B * 4u, false});
  }
  SyncToken tk_pro = pro->add_edma_batch(cp_in, {});
  pro->set_terminals({tk_pro});

  auto epi = std::make_unique<DirectPlan>(rt_, "q4_dec_epi");
  std::vector<EdmaCopyItem> cp_out;
  if (args.sample_hidden_out) {
    cp_out.push_back({io_.sample_out, args.sample_hidden_out, M * 2048u * 2u, false});
  }
  if (args.return_multi_hidden && args.multi_hidden_out) {
    cp_out.push_back({io_.multi_out, args.multi_hidden_out, M * 8192u * 2u, false});
  }
  if (with_lm_head) {
    cp_out.push_back({io_.h_idx_scratch, args.logits_out, M * cfg_.vocab_size * 2u, false});
  }
  SyncToken tk_epi = epi->add_edma_batch(cp_out, {});
  epi->set_terminals({tk_epi});

  std::vector<DirectPlan*> trans_ptrs = {pro.get(), epi.get()};
  DirectPlan::finalize_batch(rt_, trans_ptrs, /*transient=*/true);

  std::vector<const DirectPlan*> run_list;
  run_list.reserve(chain.ptrs.size() + 3u);
  run_list.push_back(pro.get());
  for (const auto* p : chain.ptrs) run_list.push_back(p);
  if (lm_plan_ptr) run_list.push_back(lm_plan_ptr);
  run_list.push_back(epi.get());

  auto t1 = Clock::now();
  rt_.run_chain(run_list);
  auto t2 = Clock::now();

  sram_weights_dirty_ = false;
  stats.copy_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  stats.num_plans = static_cast<uint32_t>(run_list.size());
  return stats;
}

DirectDecodeStats DirectQwen4DecodeEngine::run_mtp_step(
    const DirectDecodeStepArgs& args, uint64_t prev_multi_hidden_addr,
    uint64_t logits_out_addr) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectDecodeStats stats{};
  const uint32_t B = args.B;
  const uint32_t V = args.V;
  const uint32_t M = B * V;
  if (M == 0 || M > 64u || B > 16u || args.max_blks > 8192u) {
    throw std::runtime_error("DirectQwen4DecodeEngine::run_mtp_step: dims exceed B<=16, M<=64, max_blks<=8192");
  }

  sync_cache_gen();
  if (rt_.ensure_hbm_cache_headroom(6ull * 1024ull * 1024ull)) {
    sync_cache_gen();
  }
  const uint32_t bucket_blks = decode_blks_bucket(args.max_blks);
  BucketKey key{
      B, V, bucket_blks,
      static_cast<uint8_t>((args.is_mrope3 ? 1u : 0u) |
                           (args.use_inputs_embeds ? 2u : 0u) | 4u)};
  stats.cache_hit = (mtp_cache_.find(key) != mtp_cache_.end());
  const bool with_lm_head = (logits_out_addr != 0 && cfg_.lm_head_fp8 != 0);
  DirectPlan* lm_plan_ptr = with_lm_head ? &get_or_build_lm_head_plan(M) : nullptr;
  CachedChain& chain = get_or_build_mtp_chain(key);

  {
    int32_t tail_ids[16] = {};
    for (uint32_t b = 0; b < B; ++b) {
      tail_ids[b] = (b < args.req_tail_ids.size()) ? args.req_tail_ids[b] : static_cast<int32_t>(b);
    }
    rt_.h2d_sync(io_.req_tail_ids, tail_ids, B * sizeof(int32_t));
  }
  rt_.reset_hbm_scratch();
  auto pro = std::make_unique<DirectPlan>(rt_, "q4_mtp_pro");
  std::vector<EdmaCopyItem> cp_in;
  cp_in.reserve(16 + B);
  if (sram_weights_dirty_ && pinned_bytes_ > 0) {
    cp_in.push_back({pinned_hbm_backup_, pinned_sram_base_, static_cast<uint32_t>(pinned_bytes_), false});
    stats.restored_sram_weights = true;
  }
  if (args.input_ids) cp_in.push_back({args.input_ids, io_.input_ids, M * 4u, false});
  if (args.use_inputs_embeds && args.inputs_embeds) {
    cp_in.push_back({args.inputs_embeds, io_.inputs_embeds, M * 2048u * 2u, false});
  }
  if (prev_multi_hidden_addr) {
    cp_in.push_back({prev_multi_hidden_addr, io_.prev_multi_h, M * 8192u * 2u, false});
  }
  if (args.positions) {
    cp_in.push_back({args.positions, io_.positions, (args.is_mrope3 ? 3u : 1u) * M * 4u, false});
  }
  if (args.slot_mapping) cp_in.push_back({args.slot_mapping, io_.slot_mapping, M * 4u, false});
  if (args.qsa_bt) {
    const uint32_t src_stride = args.qsa_bt_stride ? args.qsa_bt_stride : args.max_blks;
    if (args.max_blks == bucket_blks && src_stride == bucket_blks) {
      cp_in.push_back({args.qsa_bt, io_.qsa_bt, B * bucket_blks * 4u, false});
    } else {
      for (uint32_t b = 0; b < B; ++b) {
        cp_in.push_back({args.qsa_bt + uint64_t(b) * src_stride * 4u,
                         io_.qsa_bt + uint64_t(b) * bucket_blks * 4u,
                         args.max_blks * 4u, false});
      }
    }
  }
  if (args.qsa_lpos) cp_in.push_back({args.qsa_lpos, io_.qsa_lpos, M * 4u, false});
  if (args.qsa_load_slots) cp_in.push_back({args.qsa_load_slots, io_.qsa_load, B * 4u, false});
  if (args.qsa_store_slots) cp_in.push_back({args.qsa_store_slots, io_.qsa_store, M * 4u, false});
  SyncToken tk_pro = pro->add_edma_batch(cp_in, {});
  pro->set_terminals({tk_pro});

  auto epi = std::make_unique<DirectPlan>(rt_, "q4_mtp_epi");
  std::vector<EdmaCopyItem> cp_out;
  if (args.sample_hidden_out) {
    cp_out.push_back({io_.sample_out, args.sample_hidden_out, M * 2048u * 2u, false});
  }
  if (args.multi_hidden_out) {
    cp_out.push_back({io_.multi_out, args.multi_hidden_out, M * 8192u * 2u, false});
  }
  if (with_lm_head) {
    cp_out.push_back({io_.h_idx_scratch, logits_out_addr, M * cfg_.vocab_size * 2u, false});
  }
  SyncToken tk_epi = epi->add_edma_batch(cp_out, {});
  epi->set_terminals({tk_epi});

  std::vector<DirectPlan*> trans_ptrs = {pro.get(), epi.get()};
  DirectPlan::finalize_batch(rt_, trans_ptrs, /*transient=*/true);

  std::vector<const DirectPlan*> run_list;
  run_list.reserve(chain.ptrs.size() + 3u);
  run_list.push_back(pro.get());
  for (const auto* p : chain.ptrs) run_list.push_back(p);
  if (lm_plan_ptr) run_list.push_back(lm_plan_ptr);
  run_list.push_back(epi.get());
  auto t1 = Clock::now();
  rt_.run_chain(run_list);
  auto t2 = Clock::now();

  sram_weights_dirty_ = false;
  stats.copy_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  stats.num_plans = static_cast<uint32_t>(run_list.size());
  return stats;
}

DirectPlan& DirectQwen4DecodeEngine::get_or_build_argmax_plan(uint32_t M,
                                                              bool is_target) {
  sync_cache_gen();
  const uint32_t ckey = (M << 1) | (is_target ? 1u : 0u);
  auto it = argmax_cache_.find(ckey);
  if (it != argmax_cache_.end()) return *it->second;

  const uint32_t V_vocab = cfg_.vocab_size;
  const uint32_t n_chunks = (M <= 12u) ? std::max(1u, 24u / M) : 1u;
  const uint64_t out_addr = is_target ? io_.target_argmax : io_.mtp_tok;

  auto wp = std::make_unique<DirectPlan>(
      rt_, std::string(is_target ? "q4_tgt_argmax_M" : "q4_mtp_argmax_M") + std::to_string(M));
  DirectPlan& plan = *wp;

  TpcKernelLaunch l0;
  l0.kernel_addr = k_vocab_argmax_;
  l0.tensors = {
      {io_.h_idx_scratch, TpcDtype::BF16, {V_vocab, M, 1, 1, 1}, {}, 2},
      {io_.argmax_part_v, TpcDtype::FP32, {64, M, 1, 1, 1}, {}, 2, 0, true},
      {io_.argmax_part_i, TpcDtype::INT32, {64, M, 1, 1, 1}, {}, 2, 0, true},
      {out_addr, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
  };
  l0.srfs = {0u, M, V_vocab, n_chunks};
  l0.grid_size = {M * n_chunks, 1, 1, 1, 1};
  l0.num_cores = std::min(24u, M * n_chunks);
  l0.split_dim = 0;
  l0.tpc_cmd_flags = kTpcFlagsFirst;
  SyncToken tk0 = plan.add_tpc_grid(l0, {});

  SyncToken tk_term = tk0;
  if (n_chunks > 1u) {
    TpcKernelLaunch l1 = l0;
    l1.srfs[0] = 1u;
    l1.grid_size = {M, 1, 1, 1, 1};
    l1.num_cores = std::min(24u, M);
    l1.tpc_cmd_flags = kTpcFlagsFast;
    tk_term = plan.add_tpc_grid(l1, {tk0});
  }
  plan.set_terminals({tk_term});
  if (rt_.ensure_hbm_cache_headroom(512ull * 1024ull)) {
    sync_cache_gen();
  }
  plan.finalize_mode(DirectPlan::AllocMode::CACHE);
  auto [ins, _] = argmax_cache_.emplace(ckey, std::move(wp));
  return *ins->second;
}

DirectDecodeStats DirectQwen4DecodeEngine::run_mtp_multi_step(
    const DirectMtpMultiStepArgs& args) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectDecodeStats stats{};
  const uint32_t B = args.B;
  const uint32_t V = args.V;
  const uint32_t M = B * V;
  const uint32_t K = args.num_spec_tokens;
  if (M == 0 || M > 64u || B > 16u || K == 0 || K > 4u || args.max_blks > 8192u) {
    throw std::runtime_error("DirectQwen4DecodeEngine::run_mtp_multi_step: invalid dims");
  }
  if (!cfg_.mtp.enabled || cfg_.lm_head_fp8 == 0) {
    throw std::runtime_error("DirectQwen4DecodeEngine::run_mtp_multi_step requires MTP + lm_head");
  }

  sync_cache_gen();
  if (rt_.ensure_hbm_cache_headroom(12ull * 1024ull * 1024ull)) {
    sync_cache_gen();
  }
  const uint32_t src_stride = args.qsa_bt_stride ? args.qsa_bt_stride : args.max_blks;
  const uint32_t copy_blks = std::min(args.max_blks, src_stride);
  const uint32_t bucket_blks = decode_blks_bucket(copy_blks);

  BucketKey key0{B, V, bucket_blks, static_cast<uint8_t>((args.is_mrope3 ? 1u : 0u) | 4u)};
  BucketKey key1{B, 1u, bucket_blks, static_cast<uint8_t>(4u | 16u)};
  stats.cache_hit = (mtp_cache_.find(key0) != mtp_cache_.end());

  CachedChain& chain0 = get_or_build_mtp_chain(key0);
  CachedChain* chain1_ptr = (!args.skip_extra_drafts && K > 1u) ? &get_or_build_mtp_chain(key1) : nullptr;
  DirectPlan* lm_b = use_fused_lm_argmax_
                         ? &get_or_build_lm_head_argmax_plan(B, /*is_target=*/false)
                         : &get_or_build_lm_head_plan(B);
  DirectPlan* am_b = use_fused_lm_argmax_
                         ? nullptr
                         : &get_or_build_argmax_plan(B, /*is_target=*/false);

  {
    int32_t tail_ids[16] = {};
    for (uint32_t b = 0; b < B; ++b) {
      tail_ids[b] = (b < args.req_tail_ids.size()) ? args.req_tail_ids[b] : static_cast<int32_t>(b);
    }
    rt_.h2d_sync(io_.req_tail_ids, tail_ids, B * sizeof(int32_t));
  }
  rt_.reset_hbm_scratch();
  std::vector<std::unique_ptr<DirectPlan>> trans_owned;
  std::vector<DirectPlan*> trans_ptrs;
  auto add_trans = [&](const std::string& name) -> DirectPlan* {
    trans_owned.push_back(std::make_unique<DirectPlan>(rt_, name));
    DirectPlan* p = trans_owned.back().get();
    trans_ptrs.push_back(p);
    return p;
  };

  // 1. Prologue EDMA copy into io_
  DirectPlan* pro = add_trans("q4_mtpm_pro");
  std::vector<EdmaCopyItem> cp_in;
  cp_in.reserve(16 + B);
  if (sram_weights_dirty_ && pinned_bytes_ > 0) {
    cp_in.push_back({pinned_hbm_backup_, pinned_sram_base_, static_cast<uint32_t>(pinned_bytes_), false});
    stats.restored_sram_weights = true;
  }
  if (args.input_ids) cp_in.push_back({args.input_ids, io_.input_ids, M * 4u, false});
  if (args.prev_multi_hidden) cp_in.push_back({args.prev_multi_hidden, io_.prev_multi_h, M * 8192u * 2u, false});
  if (args.positions) cp_in.push_back({args.positions, io_.positions, (args.is_mrope3 ? 3u : 1u) * M * 4u, false});
  if (args.slot_mapping) cp_in.push_back({args.slot_mapping, io_.slot_mapping, M * 4u, false});
  if (args.qsa_bt) {
    if (copy_blks == bucket_blks && src_stride == bucket_blks) {
      cp_in.push_back({args.qsa_bt, io_.qsa_bt, B * bucket_blks * 4u, false});
    } else {
      for (uint32_t b = 0; b < B; ++b) {
        cp_in.push_back({args.qsa_bt + uint64_t(b) * src_stride * 4u,
                         io_.qsa_bt + uint64_t(b) * bucket_blks * 4u,
                         copy_blks * 4u, false});
      }
    }
  }
  if (args.qsa_lpos) cp_in.push_back({args.qsa_lpos, io_.qsa_lpos, M * 4u, false});
  if (args.qsa_load_slots) cp_in.push_back({args.qsa_load_slots, io_.qsa_load, B * 4u, false});
  if (args.qsa_store_slots) cp_in.push_back({args.qsa_store_slots, io_.qsa_store, M * 4u, false});
  if (args.last_token_indices) cp_in.push_back({args.last_token_indices, io_.last_idx, B * 4u, false});
  if (args.draft_scratch_slots) cp_in.push_back({args.draft_scratch_slots, io_.mtp_scratch_slots, B * 4u, false});
  SyncToken tk_pro = pro->add_edma_batch(cp_in, {});
  pro->set_terminals({tk_pro});

  // Helper to build a direct_mtp_advance launch
  auto make_adv_launch = [&](uint32_t mode, uint32_t step_i, bool has_next, uint32_t pos_rows_m, uint32_t pos_dim0) {
    TpcKernelLaunch la;
    la.kernel_addr = k_mtp_advance_;
    la.tensors = {
        {io_.sample_out, TpcDtype::BF16, {2048, M, 1, 1, 1}, {}, 2},
        {io_.sample_b, TpcDtype::BF16, {2048, B, 1, 1, 1}, {}, 2},
        {io_.multi_out, TpcDtype::BF16, {8192, (mode == 0u) ? M : B, 1, 1, 1}, {}, 2},
        {io_.prev_multi_h, TpcDtype::BF16, {8192, B, 1, 1, 1}, {}, 2},
        {io_.last_idx, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.positions, TpcDtype::INT32, {pos_dim0, pos_rows_m, 1, 1, 1}, {}, 2, 0, true},
        {io_.qsa_lpos, TpcDtype::INT32, {(mode == 0u) ? M : B, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.slot_mapping, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.qsa_bt, TpcDtype::INT32, {bucket_blks, B, 1, 1, 1}, {}, 2, 0, true},
        {io_.qsa_load, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.qsa_store, TpcDtype::INT32, {(mode == 0u) ? M : B, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.mtp_scratch_slots, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.mtp_cur_pos, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.mtp_cur_qsa_pos, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.input_ids, TpcDtype::INT32, {64, 2, 1, 1, 1}, {}, 2, 0, true},
        {io_.mtp_draft_out, TpcDtype::INT32, {K, B, 1, 1, 1}, {}, 2, 0, true},
    };
    la.srfs = {mode, B, M, step_i, K, has_next ? 1u : 0u, args.skip_extra_drafts ? 1u : 0u,
               copy_blks, args.block_size, args.max_model_len,
               static_cast<uint32_t>(args.pad_slot_id)};
    if (mode == 0u) {
      la.grid_size = {B * 64u, 1, 1, 1, 1};
      la.num_cores = std::min(24u, B * 64u);
    } else {
      la.grid_size = {B, 1, 1, 1, 1};
      la.num_cores = std::min(24u, B);
    }
    la.split_dim = 0;
    la.tpc_cmd_flags = kTpcFlagsFirst;
    return la;
  };

  // 2. Post-Step-0 Gather plan (sample_out[last_idx] -> sample_b -> sample_out; multi_out[last_idx] -> prev_multi_h; cur_pos/cur_qsa_pos/qsa_load)
  DirectPlan* p_g0 = add_trans("q4_mtpm_g0");
  SyncToken tk_g0 = p_g0->add_tpc_grid(
      make_adv_launch(0u, 0u, false, args.is_mrope3 ? 3u : 1u, M), {});
  SyncToken tk_sb = p_g0->add_edma_copy(
      io_.sample_b, io_.sample_out, uint64_t(B) * 2048ull * 2ull, {tk_g0}, 5);
  p_g0->set_terminals({tk_sb});

  // 3. Per-step advance plans (step 0 .. n_steps-1)
  const uint32_t n_steps = args.skip_extra_drafts ? 1u : K;
  std::vector<DirectPlan*> adv_plans(n_steps, nullptr);
  for (uint32_t s = 0u; s < n_steps; ++s) {
    DirectPlan* pa = add_trans("q4_mtpm_adv" + std::to_string(s));
    const bool has_next = (!args.skip_extra_drafts && (s + 1u < K));
    SyncToken tk_a = pa->add_tpc_grid(make_adv_launch(1u, s, has_next, 1u, B), {});
    pa->set_terminals({tk_a});
    adv_plans[s] = pa;
  }

  // 4. Epilogue EDMA copy draft_out -> args.draft_ids_out
  DirectPlan* epi = add_trans("q4_mtpm_epi");
  SyncToken tk_e = epi->add_edma_copy(io_.mtp_draft_out, args.draft_ids_out, uint64_t(B) * K * 4ull, {}, 5);
  epi->set_terminals({tk_e});

  DirectPlan::finalize_batch(rt_, trans_ptrs, /*transient=*/true);

  std::vector<const DirectPlan*> run_list;
  run_list.reserve(chain0.ptrs.size() + n_steps * 6u + 4u);
  run_list.push_back(pro);
  for (const auto* p : chain0.ptrs) run_list.push_back(p);
  run_list.push_back(p_g0);
  run_list.push_back(lm_b);
  if (am_b) run_list.push_back(am_b);
  run_list.push_back(adv_plans[0]);
  for (uint32_t s = 1u; s < n_steps; ++s) {
    for (const auto* p : chain1_ptr->ptrs) run_list.push_back(p);
    run_list.push_back(lm_b);
    if (am_b) run_list.push_back(am_b);
    run_list.push_back(adv_plans[s]);
  }
  run_list.push_back(epi);

  auto t1 = Clock::now();
  rt_.run_chain(run_list);
  auto t2 = Clock::now();

  sram_weights_dirty_ = false;
  stats.copy_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  stats.num_plans = static_cast<uint32_t>(run_list.size());
  return stats;
}

DirectDecodeStats DirectQwen4DecodeEngine::run_fused_greedy_decode(
    const DirectFusedGreedyDecodeArgs& args) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  DirectDecodeStats stats{};
  const uint32_t B = args.B;
  const uint32_t V = args.V;
  const uint32_t M = B * V;
  const uint32_t K = args.K;
  const uint32_t G = std::clamp(args.G, 1u, 4u);
  if (M == 0 || M > 64u || B > 16u || K == 0 || K > 4u || args.max_blks > 8192u) {
    throw std::runtime_error("DirectQwen4DecodeEngine::run_fused_greedy_decode: invalid dims");
  }
  if (cfg_.lm_head_fp8 == 0) {
    throw std::runtime_error("DirectQwen4DecodeEngine::run_fused_greedy_decode requires FP8 lm_head");
  }
  if (args.run_mtp && !cfg_.mtp.enabled) {
    throw std::runtime_error("DirectQwen4DecodeEngine::run_fused_greedy_decode: run_mtp requires MTP weights");
  }

  // 1. Host H2D of tiny metadata (1 call for 1024B host_meta incl. req_tail_ids + 1 call for prep_packed when run_prep)
  int32_t host_meta[256] = {};
  for (uint32_t b = 0; b < B; ++b) {
    host_meta[b] = (b < args.num_draft_tokens.size()) ? args.num_draft_tokens[b] : static_cast<int32_t>(K);
    host_meta[16u + b] = 1;
    host_meta[32u + b] = static_cast<int32_t>(V);
    host_meta[48u + b] = (args.draft_scratch_base > 0u) ? static_cast<int32_t>(args.draft_scratch_base + b) : 0;
    host_meta[240u + b] = (b < args.req_tail_ids.size()) ? args.req_tail_ids[b] : static_cast<int32_t>(b);
  }
  if (args.use_topkp) {
    for (uint32_t b = 0; b < B; ++b) {
      float t = (b < args.temp.size()) ? args.temp[b] : 0.0f;
      int32_t k = (b < args.top_k.size()) ? args.top_k[b] : 64;
      float p = (b < args.top_p.size()) ? args.top_p[b] : 1.0f;
      host_meta[64u + b] = static_cast<int32_t>(f2u(t));
      host_meta[80u + b] = k;
      host_meta[96u + b] = static_cast<int32_t>(f2u(p));
    }
    for (uint32_t m = 0; m < M; ++m) {
      float ua = (m < args.rand_u_acc.size()) ? args.rand_u_acc[m] : 0.5f;
      float us = (m < args.rand_u_samp.size()) ? args.rand_u_samp[m] : 0.5f;
      host_meta[112u + m] = static_cast<int32_t>(f2u(ua));
      host_meta[176u + m] = static_cast<int32_t>(f2u(us));
    }
  }
  rt_.h2d_sync(io_.host_meta_base, host_meta, 256u * 4u);
  if (args.run_prep) {
    if (args.packed_cpu_ptr == 0 || args.packed_num_i32 == 0 || args.packed_num_i32 > 8192u) {
      throw std::runtime_error("DirectQwen4DecodeEngine::run_fused_greedy_decode: invalid packed_cpu_ptr");
    }
    rt_.h2d_sync(io_.prep_packed, reinterpret_cast<const void*>(args.packed_cpu_ptr),
                 uint64_t(args.packed_num_i32) * 4ull);
  }

  sync_cache_gen();
  if (rt_.ensure_hbm_cache_headroom(24ull * 1024ull * 1024ull)) {
    sync_cache_gen();
  }
  const uint32_t src_stride = args.qsa_bt_stride ? args.qsa_bt_stride : std::max(args.max_blks, args.mtp_eff_blks);
  const uint32_t eff_blks = std::max(1u, std::min(std::max(args.max_blks, args.mtp_eff_blks), src_stride));
  const uint32_t bucket_blks = decode_blks_bucket(eff_blks);
  const bool is_mrope3 = (!args.run_prep) && args.is_mrope3;

  BucketKey tkey{B, V, bucket_blks,
                 static_cast<uint8_t>((is_mrope3 ? 1u : 0u) | (args.run_mtp ? 4u : 0u))};
  stats.cache_hit = (target_cache_.find(tkey) != target_cache_.end());
  CachedChain& tchain = get_or_build_target_chain(tkey);
  DirectPlan* lm_m = nullptr;
  DirectPlan* am_m = nullptr;
  if (args.use_topkp) {
    lm_m = &get_or_build_lm_head_plan(M);
  } else if (use_fused_lm_argmax_) {
    lm_m = &get_or_build_lm_head_argmax_plan(M, /*is_target=*/true);
  } else {
    lm_m = &get_or_build_lm_head_plan(M);
    am_m = &get_or_build_argmax_plan(M, /*is_target=*/true);
  }

  CachedChain* mchain0 = nullptr;
  CachedChain* mchain1 = nullptr;
  DirectPlan* lm_b = nullptr;
  DirectPlan* am_b = nullptr;
  if (args.run_mtp) {
    BucketKey mkey0{B, V, bucket_blks, static_cast<uint8_t>((is_mrope3 ? 1u : 0u) | 4u)};
    BucketKey mkey1{B, 1u, bucket_blks, static_cast<uint8_t>(4u | 16u)};
    mchain0 = &get_or_build_mtp_chain(mkey0);
    if (!args.skip_extra_drafts && K > 1u) {
      mchain1 = &get_or_build_mtp_chain(mkey1);
    }
    if (use_fused_lm_argmax_) {
      lm_b = &get_or_build_lm_head_argmax_plan(B, /*is_target=*/false);
    } else {
      lm_b = &get_or_build_lm_head_plan(B);
      am_b = &get_or_build_argmax_plan(B, /*is_target=*/false);
    }
  }

  FgdMidKey mid_key{
      B, V, K, bucket_blks, eff_blks, args.block_size, args.max_model_len, args.pad_slot_id,
      static_cast<uint8_t>((is_mrope3 ? 1u : 0u) | (args.run_mtp ? 2u : 0u) |
                           (args.skip_extra_drafts ? 4u : 0u) | (args.use_topkp ? 8u : 0u))};
  CachedFgdMid& mid = get_or_build_fgd_mid(mid_key);

  rt_.reset_hbm_scratch();
  std::vector<std::unique_ptr<DirectPlan>> trans_owned;
  std::vector<DirectPlan*> trans_ptrs;
  auto add_trans = [&](const std::string& name) -> DirectPlan* {
    trans_owned.push_back(std::make_unique<DirectPlan>(rt_, name));
    DirectPlan* p = trans_owned.back().get();
    trans_ptrs.push_back(p);
    return p;
  };

  // 2. Prologue EDMA (+ optional direct_decode_prep TPC)
  DirectPlan* pro = add_trans("q4_fgd_pro");
  std::vector<EdmaCopyItem> cp_in;
  cp_in.reserve(24 + B);
  if (sram_weights_dirty_ && pinned_bytes_ > 0) {
    cp_in.push_back({pinned_hbm_backup_, pinned_sram_base_, static_cast<uint32_t>(pinned_bytes_), false});
    stats.restored_sram_weights = true;
  }
  if (args.qsa_bt) {
    if (eff_blks == bucket_blks && src_stride == bucket_blks) {
      cp_in.push_back({args.qsa_bt, io_.qsa_bt, B * bucket_blks * 4u, false});
    } else {
      for (uint32_t b = 0; b < B; ++b) {
        cp_in.push_back({args.qsa_bt + uint64_t(b) * src_stride * 4u,
                         io_.qsa_bt + uint64_t(b) * bucket_blks * 4u,
                         eff_blks * 4u, false});
      }
    }
  }
  if (args.draft_scratch_base == 0u && args.draft_scratch_slots != 0) {
    cp_in.push_back({args.draft_scratch_slots, io_.mtp_scratch_slots, B * 4u, false});
  }
  if (!args.run_prep) {
    if (args.input_ids) cp_in.push_back({args.input_ids, io_.input_ids, M * 4u, false});
    if (args.positions) cp_in.push_back({args.positions, io_.positions, (is_mrope3 ? 3u : 1u) * M * 4u, false});
    if (args.slot_mapping) cp_in.push_back({args.slot_mapping, io_.slot_mapping, M * 4u, false});
    if (args.qsa_lpos) cp_in.push_back({args.qsa_lpos, io_.qsa_lpos, M * 4u, false});
    if (args.gdn_load_slots) {
      for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t sg = (g < G) ? g : 0u;
        cp_in.push_back({args.gdn_load_slots + uint64_t(sg) * B * 4ull, io_.gdn_load + uint64_t(g) * 64ull, B * 4u, false});
      }
    }
    if (args.gdn_store_slots) {
      for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t sg = (g < G) ? g : 0u;
        cp_in.push_back({args.gdn_store_slots + uint64_t(sg) * M * 4ull, io_.gdn_store + uint64_t(g) * 256ull, M * 4u, false});
      }
    }
    if (args.qsa_load_slots) cp_in.push_back({args.qsa_load_slots, io_.qsa_load, B * 4u, false});
    if (args.qsa_store_slots) cp_in.push_back({args.qsa_store_slots, io_.qsa_store, M * 4u, false});
    if (cfg_.ple.enabled) {
      if (args.ple_load_slots) cp_in.push_back({args.ple_load_slots, io_.ple_load, B * 4u, false});
      if (args.ple_store_slots) cp_in.push_back({args.ple_store_slots, io_.ple_store, M * 4u, false});
    }
    if (args.run_mtp) {
      if (args.mtp_qsa_load_slots) cp_in.push_back({args.mtp_qsa_load_slots, io_.mtp_qsa_load, B * 4u, false});
      if (args.mtp_qsa_store_slots) cp_in.push_back({args.mtp_qsa_store_slots, io_.mtp_qsa_store, M * 4u, false});
    }
  }
  std::vector<SyncToken> pro_terms;
  if (!cp_in.empty()) {
    pro_terms.push_back(pro->add_edma_batch(cp_in, {}));
  }
  if (args.run_prep) {
    TpcKernelLaunch lp;
    lp.kernel_addr = k_decode_prep_;
    lp.tensors = {
        {io_.prep_packed, TpcDtype::INT32, {args.packed_num_i32, 1, 1, 1, 1}, {}, 1, 0, true},
        {args.prev_sampled, TpcDtype::INT32, {args.prev_cols, args.prev_rows_cap, 1, 1, 1}, {}, 2, 0, true},
        {args.prev_nv, TpcDtype::INT32, {args.prev_rows_cap, 1, 1, 1, 1}, {}, 1, 0, true},
        {args.prev_rv, TpcDtype::INT32, {args.prev_rows_cap, 1, 1, 1, 1}, {}, 1, 0, true},
        {args.has_drafts && args.prev_drafts ? args.prev_drafts : io_.prep_packed,
         TpcDtype::INT32, {K, std::max(1u, args.prev_drafts_rows), 1, 1, 1}, {}, 2, 0, true},
        {io_.input_ids, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.positions, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.slot_mapping, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.gdn_load, TpcDtype::INT32, {16, 4, 1, 1, 1}, {}, 2, 0, true},
        {io_.gdn_store, TpcDtype::INT32, {64, 4, 1, 1, 1}, {}, 2, 0, true},
        {io_.qsa_load, TpcDtype::INT32, {16, 4, 1, 1, 1}, {}, 2, 0, true},
        {io_.qsa_store, TpcDtype::INT32, {64, 4, 1, 1, 1}, {}, 2, 0, true},
    };
    lp.srfs = {B, V, K, G, args.prev_rows_cap, args.prev_cols,
               std::max(1u, args.prev_drafts_rows), args.has_drafts ? 1u : 0u,
               args.qsa_gid, args.ple_gid, args.mtp_gid};
    lp.grid_size = {1u, 1, 1, 1, 1};
    lp.num_cores = 1;
    lp.split_dim = 0;
    lp.tpc_cmd_flags = kTpcFlagsFirst;
    pro_terms.push_back(pro->add_tpc_grid(lp, {}));
  }
  pro->set_terminals(pro_terms);

  // 3. Epilogue EDMA: copy sampled_out, num_valid_out, draft_ids_out, optional delta_out!
  DirectPlan* epi = add_trans("q4_fgd_epi");
  std::vector<EdmaCopyItem> cp_out;
  if (args.sampled_out) cp_out.push_back({io_.rej_sampled, args.sampled_out, M * 4u, false});
  if (args.num_valid_out) cp_out.push_back({io_.rej_num_valid, args.num_valid_out, B * 4u, false});
  if (args.run_mtp && args.draft_ids_out) {
    cp_out.push_back({io_.mtp_draft_out, args.draft_ids_out, B * K * 4u, false});
  }
  if (args.run_prep && args.delta_out) {
    cp_out.push_back({io_.prep_delta, args.delta_out, B * 4u, false});
  }
  SyncToken tk_epi = epi->add_edma_batch(cp_out, {});
  epi->set_terminals({tk_epi});

  DirectPlan::finalize_batch(rt_, trans_ptrs, /*transient=*/true);

  const uint32_t n_mtp_steps = args.run_mtp ? (args.skip_extra_drafts ? 1u : K) : 0u;
  std::vector<const DirectPlan*> run_list;
  run_list.reserve(tchain.ptrs.size() + 24u);
  run_list.push_back(pro);
  for (const auto* p : tchain.ptrs) run_list.push_back(p);
  run_list.push_back(lm_m);
  if (am_m) {
    run_list.push_back(am_m);
  }
  run_list.push_back(mid.p_rej.get());
  if (args.run_mtp) {
    for (const auto* p : mchain0->ptrs) run_list.push_back(p);
    run_list.push_back(mid.p_g0.get());
    run_list.push_back(lm_b);
    if (am_b) run_list.push_back(am_b);
    run_list.push_back(mid.adv_plans[0].get());
    for (uint32_t s = 1u; s < n_mtp_steps; ++s) {
      for (const auto* p : mchain1->ptrs) run_list.push_back(p);
      run_list.push_back(lm_b);
      if (am_b) run_list.push_back(am_b);
      run_list.push_back(mid.adv_plans[s].get());
    }
  }
  run_list.push_back(epi);

  auto t1 = Clock::now();
  rt_.run_chain(run_list);
  auto t2 = Clock::now();

  sram_weights_dirty_ = false;
  stats.copy_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  stats.exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
  stats.total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  stats.num_plans = static_cast<uint32_t>(run_list.size());
  return stats;
}

DirectQwen4DecodeEngine::CachedFgdMid&
DirectQwen4DecodeEngine::get_or_build_fgd_mid(const FgdMidKey& key) {
  sync_cache_gen();
  auto it = fgd_mid_cache_.find(key);
  if (it != fgd_mid_cache_.end()) return it->second;

  const uint32_t B = key.B;
  const uint32_t V = key.V;
  const uint32_t M = B * V;
  const uint32_t K = key.K;
  const uint32_t bucket_blks = key.bucket_blks;
  const uint32_t eff_blks = key.eff_blks;
  const bool is_mrope3 = (key.flags & 1u) != 0;
  const bool run_mtp = (key.flags & 2u) != 0;
  const bool skip_extra_drafts = (key.flags & 4u) != 0;
  const bool use_topkp = (key.flags & 8u) != 0;
  const uint32_t n_pos_rows = is_mrope3 ? 3u : 1u;

  CachedFgdMid mid{};
  std::vector<DirectPlan*> mut_ptrs;

  mid.p_rej = std::make_unique<DirectPlan>(rt_, use_topkp ? "q4_fgd_topkp_c" : "q4_fgd_rej_c");
  mut_ptrs.push_back(mid.p_rej.get());
  TpcKernelLaunch lr0;
  lr0.kernel_addr = k_greedy_reject_;
  lr0.tensors = {
      {io_.target_argmax, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
      {io_.input_ids, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
      {io_.rej_num_drafts, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
      {io_.rej_sampled, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2, 0, true},
      {io_.rej_num_valid, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
      {io_.last_idx, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
      {io_.rej_safe_idx, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
      {io_.mtp_ids_tmp, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
      {io_.positions, TpcDtype::INT32, {M, n_pos_rows, 1, 1, 1}, {}, 2, 0, true},
      {io_.mtp_pos_tmp, TpcDtype::INT32, {M, n_pos_rows, 1, 1, 1}, {}, 2, 0, true},
      {io_.multi_out, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
      {io_.prev_multi_h, TpcDtype::BF16, {8192, M, 1, 1, 1}, {}, 2},
  };
  lr0.srfs = {0u, B, V, n_pos_rows, run_mtp ? 1u : 0u};
  lr0.grid_size = {1u, 1, 1, 1, 1};
  lr0.num_cores = 1;
  lr0.split_dim = 0;
  lr0.tpc_cmd_flags = kTpcFlagsFirst;

  SyncToken tk_r0{};
  if (!use_topkp) {
    tk_r0 = mid.p_rej->add_tpc_grid(lr0, {});
  } else {
    // 1. 24-core 0-LUT exact Top-64 over [vocab_size, M] BF16 logits in io_.h_idx_scratch
    TpcKernelLaunch ltk;
    ltk.kernel_addr = k_vocab_topk_;
    ltk.tensors = {
        {io_.h_idx_scratch, TpcDtype::BF16, {cfg_.vocab_size, M, 1, 1, 1}, {}, 2},
        {io_.row_id_0_63, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.argmax_part_v, TpcDtype::FP32, {64u, M, 1, 1, 1}, {}, 2},
        {io_.argmax_part_i, TpcDtype::INT32, {64u, M, 1, 1, 1}, {}, 2},
    };
    ltk.srfs = {M, M, cfg_.vocab_size, 64u};
    ltk.grid_size = {M, 1, 1, 1, 1};
    ltk.num_cores = std::min(24u, M);
    ltk.split_dim = 0;
    ltk.tpc_cmd_flags = kTpcFlagsFirst;
    SyncToken tk_tk = mid.p_rej->add_tpc_grid(ltk, {});

    // 2. Parallel M-core Top-K / Top-P sort + softmax + inverse-CDF sample & residual recovery
    TpcKernelLaunch ltr0;
    ltr0.kernel_addr = k_topkp_reject_;
    ltr0.tensors = {
        {io_.argmax_part_v, TpcDtype::FP32, {64u, M, 1, 1, 1}, {}, 2, 0, true},
        {io_.argmax_part_i, TpcDtype::INT32, {64u, M, 1, 1, 1}, {}, 2, 0, true},
        {io_.host_meta_base, TpcDtype::INT32, {240u, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.input_ids, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.topkp_row_out, TpcDtype::INT32, {4u, M, 1, 1, 1}, {}, 2, 0, true},
        {io_.rej_sampled, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2, 0, true},
        {io_.rej_num_valid, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.last_idx, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.rej_safe_idx, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.mtp_ids_tmp, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.positions, TpcDtype::INT32, {M, n_pos_rows, 1, 1, 1}, {}, 2, 0, true},
        {io_.mtp_pos_tmp, TpcDtype::INT32, {M, n_pos_rows, 1, 1, 1}, {}, 2, 0, true},
    };
    ltr0.srfs = {0u, B, V, n_pos_rows, run_mtp ? 1u : 0u, 64u};
    ltr0.grid_size = {M, 1, 1, 1, 1};
    ltr0.num_cores = std::min(24u, M);
    ltr0.split_dim = 0;
    ltr0.tpc_cmd_flags = kTpcFlagsFast;
    SyncToken tk_tr0 = mid.p_rej->add_tpc_grid(ltr0, {tk_tk});

    // 3. 1-core exact stochastic/greedy rejection loop + MTP Step-0 staging
    TpcKernelLaunch ltr1 = ltr0;
    ltr1.srfs[0] = 1u;
    ltr1.grid_size = {1u, 1, 1, 1, 1};
    ltr1.num_cores = 1;
    ltr1.tpc_cmd_flags = kTpcFlagsFast;
    tk_r0 = mid.p_rej->add_tpc_grid(ltr1, {tk_tr0});
  }

  std::vector<SyncToken> rej_terms;
  if (run_mtp) {
    TpcKernelLaunch lr1 = lr0;
    lr1.srfs[0] = 1u;
    lr1.grid_size = {M * 64u, 1, 1, 1, 1};
    lr1.num_cores = std::min(24u, M * 64u);
    lr1.tpc_cmd_flags = kTpcFlagsFast;
    rej_terms.push_back(mid.p_rej->add_tpc_grid(lr1, {tk_r0}));
    std::vector<EdmaCopyItem> cp_mq = {
        {io_.mtp_qsa_load, io_.qsa_load, B * 4u, false},
        {io_.mtp_qsa_store, io_.qsa_store, M * 4u, false},
    };
    rej_terms.push_back(mid.p_rej->add_edma_batch(cp_mq, {}));
  } else {
    rej_terms.push_back(tk_r0);
  }
  mid.p_rej->set_terminals(rej_terms);

  const uint32_t n_mtp_steps = run_mtp ? (skip_extra_drafts ? 1u : K) : 0u;
  if (run_mtp) {
    auto make_adv_launch = [&](uint32_t mode, uint32_t step_i, bool has_next,
                               uint32_t pos_rows_m, uint32_t pos_dim0) {
      TpcKernelLaunch la;
      la.kernel_addr = k_mtp_advance_;
      la.tensors = {
          {io_.sample_out, TpcDtype::BF16, {2048, M, 1, 1, 1}, {}, 2},
          {io_.sample_b, TpcDtype::BF16, {2048, B, 1, 1, 1}, {}, 2},
          {io_.multi_out, TpcDtype::BF16, {8192, (mode == 0u) ? M : B, 1, 1, 1}, {}, 2},
          {io_.prev_multi_h, TpcDtype::BF16, {8192, B, 1, 1, 1}, {}, 2},
          {io_.last_idx, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
          {io_.positions, TpcDtype::INT32, {pos_dim0, pos_rows_m, 1, 1, 1}, {}, 2, 0, true},
          {io_.qsa_lpos, TpcDtype::INT32, {(mode == 0u) ? M : B, 1, 1, 1, 1}, {}, 1, 0, true},
          {io_.slot_mapping, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
          {io_.qsa_bt, TpcDtype::INT32, {bucket_blks, B, 1, 1, 1}, {}, 2, 0, true},
          {io_.qsa_load, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
          {io_.qsa_store, TpcDtype::INT32, {(mode == 0u) ? M : B, 1, 1, 1, 1}, {}, 1, 0, true},
          {io_.mtp_scratch_slots, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
          {io_.mtp_cur_pos, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
          {io_.mtp_cur_qsa_pos, TpcDtype::INT32, {B, 1, 1, 1, 1}, {}, 1, 0, true},
          {io_.input_ids, TpcDtype::INT32, {64, 2, 1, 1, 1}, {}, 2, 0, true},
          {io_.mtp_draft_out, TpcDtype::INT32, {K, B, 1, 1, 1}, {}, 2, 0, true},
      };
      la.srfs = {mode, B, M, step_i, K, has_next ? 1u : 0u, skip_extra_drafts ? 1u : 0u,
                 eff_blks, key.block_size, key.max_model_len,
                 static_cast<uint32_t>(key.pad_slot_id)};
      if (mode == 0u) {
        la.grid_size = {B * 64u, 1, 1, 1, 1};
        la.num_cores = std::min(24u, B * 64u);
      } else {
        la.grid_size = {B, 1, 1, 1, 1};
        la.num_cores = std::min(24u, B);
      }
      la.split_dim = 0;
      la.tpc_cmd_flags = kTpcFlagsFirst;
      return la;
    };

    mid.p_g0 = std::make_unique<DirectPlan>(rt_, "q4_fgd_g0_c");
    mut_ptrs.push_back(mid.p_g0.get());
    SyncToken tk_g0 = mid.p_g0->add_tpc_grid(make_adv_launch(0u, 0u, false, n_pos_rows, M), {});
    SyncToken tk_sb = mid.p_g0->add_edma_copy(
        io_.sample_b, io_.sample_out, uint64_t(B) * 2048ull * 2ull, {tk_g0}, 5);
    mid.p_g0->set_terminals({tk_sb});

    mid.adv_plans.reserve(n_mtp_steps);
    for (uint32_t s = 0u; s < n_mtp_steps; ++s) {
      auto pa = std::make_unique<DirectPlan>(rt_, "q4_fgd_adv" + std::to_string(s) + "_c");
      const bool has_next = (!skip_extra_drafts && (s + 1u < K));
      SyncToken tk_a = pa->add_tpc_grid(make_adv_launch(1u, s, has_next, 1u, B), {});
      pa->set_terminals({tk_a});
      mut_ptrs.push_back(pa.get());
      mid.adv_plans.push_back(std::move(pa));
    }
  }

  if (rt_.ensure_hbm_cache_headroom(8ull * 1024ull * 1024ull)) {
    sync_cache_gen();
  }
  DirectPlan::finalize_batch_mode(rt_, mut_ptrs, DirectPlan::AllocMode::CACHE);
  auto [ins, _] = fgd_mid_cache_.emplace(key, std::move(mid));
  return ins->second;
}

DirectAsyncFusedTicket DirectQwen4DecodeEngine::run_fused_greedy_decode_async(
    const DirectFusedGreedyDecodeArgs& args) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();

  const uint32_t B = args.B;
  const uint32_t V = args.V;
  const uint32_t M = B * V;
  const uint32_t K = args.K;
  const uint32_t G = std::clamp(args.G, 1u, 4u);
  if (M == 0 || M > 64u || B > 16u || K == 0 || K > 4u || args.max_blks > 8192u) {
    throw std::runtime_error("DirectQwen4DecodeEngine::run_fused_greedy_decode_async: invalid dims");
  }
  if (cfg_.lm_head_fp8 == 0) {
    throw std::runtime_error("DirectQwen4DecodeEngine::run_fused_greedy_decode_async requires FP8 lm_head");
  }
  if (args.run_mtp && !cfg_.mtp.enabled) {
    throw std::runtime_error("DirectQwen4DecodeEngine::run_fused_greedy_decode_async: run_mtp requires MTP weights");
  }
  if (args.run_prep && (args.packed_cpu_ptr == 0 || args.packed_num_i32 == 0 || args.packed_num_i32 > 8192u)) {
    throw std::runtime_error("DirectQwen4DecodeEngine::run_fused_greedy_decode_async: invalid packed_cpu_ptr");
  }

  // 1. Acquire double-buffered async slot (wait ONLY if this slot from 2 steps ago is still busy -> ~0 us!)
  const uint32_t slot = static_cast<uint32_t>(async_step_seq_ & 1ull);
  ++async_step_seq_;
  if (async_slot_ticket_[slot] > 0) {
    rt_.wait_fence_target(async_slot_ticket_[slot]);
  }

  sync_cache_gen();
  if (rt_.hbm_cache_free() < 24ull * 1024ull * 1024ull) {
    if (rt_.ensure_hbm_cache_headroom(24ull * 1024ull * 1024ull)) {
      sync_cache_gen();
    }
  }
  const uint32_t src_stride = args.qsa_bt_stride ? args.qsa_bt_stride : std::max(args.max_blks, args.mtp_eff_blks);
  const uint32_t eff_blks = std::max(1u, std::min(std::max(args.max_blks, args.mtp_eff_blks), src_stride));
  const uint32_t bucket_blks = decode_blks_bucket(eff_blks);
  const bool is_mrope3 = (!args.run_prep) && args.is_mrope3;

  BucketKey tkey{B, V, bucket_blks,
                 static_cast<uint8_t>((is_mrope3 ? 1u : 0u) | (args.run_mtp ? 4u : 0u))};
  const bool cache_hit = (target_cache_.find(tkey) != target_cache_.end());
  CachedChain& tchain = get_or_build_target_chain(tkey);
  DirectPlan* lm_m = nullptr;
  DirectPlan* am_m = nullptr;
  if (args.use_topkp) {
    lm_m = &get_or_build_lm_head_plan(M);
  } else if (use_fused_lm_argmax_) {
    lm_m = &get_or_build_lm_head_argmax_plan(M, /*is_target=*/true);
  } else {
    lm_m = &get_or_build_lm_head_plan(M);
    am_m = &get_or_build_argmax_plan(M, /*is_target=*/true);
  }

  CachedChain* mchain0 = nullptr;
  CachedChain* mchain1 = nullptr;
  DirectPlan* lm_b = nullptr;
  DirectPlan* am_b = nullptr;
  if (args.run_mtp) {
    BucketKey mkey0{B, V, bucket_blks, static_cast<uint8_t>((is_mrope3 ? 1u : 0u) | 4u)};
    BucketKey mkey1{B, 1u, bucket_blks, static_cast<uint8_t>(4u | 16u)};
    mchain0 = &get_or_build_mtp_chain(mkey0);
    if (!args.skip_extra_drafts && K > 1u) {
      mchain1 = &get_or_build_mtp_chain(mkey1);
    }
    if (use_fused_lm_argmax_) {
      lm_b = &get_or_build_lm_head_argmax_plan(B, /*is_target=*/false);
    } else {
      lm_b = &get_or_build_lm_head_plan(B);
      am_b = &get_or_build_argmax_plan(B, /*is_target=*/false);
    }
  }

  FgdMidKey mid_key{
      B, V, K, bucket_blks, eff_blks, args.block_size, args.max_model_len, args.pad_slot_id,
      static_cast<uint8_t>((is_mrope3 ? 1u : 0u) | (args.run_mtp ? 2u : 0u) |
                           (args.skip_extra_drafts ? 4u : 0u) | (args.use_topkp ? 8u : 0u))};
  CachedFgdMid& mid = get_or_build_fgd_mid(mid_key);

  // 2. Stage host_meta & prep_packed directly into pinned Host PMMU slot (ZERO h2d_sync!)
  auto* slot_host_base =
      static_cast<uint8_t*>(async_host_ring_.host_ptr) + uint64_t(slot) * kAsyncHostSlotBytes;
  const uint64_t slot_dev_base =
      async_host_ring_.dev_addr + uint64_t(slot) * kAsyncHostSlotBytes;

  auto* host_meta = reinterpret_cast<int32_t*>(slot_host_base + kAsyncHostMetaOff);
  constexpr uint32_t meta_words = 256u;
  std::memset(host_meta, 0, meta_words * sizeof(int32_t));
  for (uint32_t b = 0; b < B; ++b) {
    host_meta[b] = (b < args.num_draft_tokens.size()) ? args.num_draft_tokens[b] : static_cast<int32_t>(K);
    host_meta[16u + b] = 1;
    host_meta[32u + b] = static_cast<int32_t>(V);
    host_meta[48u + b] = (args.draft_scratch_base > 0u) ? static_cast<int32_t>(args.draft_scratch_base + b) : 0;
    host_meta[240u + b] = (b < args.req_tail_ids.size()) ? args.req_tail_ids[b] : static_cast<int32_t>(b);
  }
  if (args.use_topkp) {
    for (uint32_t b = 0; b < B; ++b) {
      float t = (b < args.temp.size()) ? args.temp[b] : 0.0f;
      int32_t k = (b < args.top_k.size()) ? args.top_k[b] : 64;
      float p = (b < args.top_p.size()) ? args.top_p[b] : 1.0f;
      host_meta[64u + b] = static_cast<int32_t>(f2u(t));
      host_meta[80u + b] = k;
      host_meta[96u + b] = static_cast<int32_t>(f2u(p));
    }
    for (uint32_t m = 0; m < M; ++m) {
      float ua = (m < args.rand_u_acc.size()) ? args.rand_u_acc[m] : 0.5f;
      float us = (m < args.rand_u_samp.size()) ? args.rand_u_samp[m] : 0.5f;
      host_meta[112u + m] = static_cast<int32_t>(f2u(ua));
      host_meta[176u + m] = static_cast<int32_t>(f2u(us));
    }
  }

  std::vector<DirectRuntime::PdmaAsyncCopy> pre_h2d;
  pre_h2d.reserve(3);
  pre_h2d.push_back({slot_dev_base + kAsyncHostMetaOff, io_.host_meta_base, meta_words * 4u});
  if (args.run_prep) {
    const uint32_t prep_bytes = args.packed_num_i32 * 4u;
    std::memcpy(slot_host_base + kAsyncPrepOff,
                reinterpret_cast<const void*>(args.packed_cpu_ptr), prep_bytes);
    pre_h2d.push_back({slot_dev_base + kAsyncPrepOff, io_.prep_packed, prep_bytes});
  }

  // 3. Build ONLY the 2 tiny dynamic plans (pro + epi, ~5 KiB total!) into slot's Host PMMU stage!
  DirectPlan pro(rt_, "q4_fgda_pro");
  std::vector<EdmaCopyItem> cp_in;
  cp_in.reserve(24 + B);
  if (sram_weights_dirty_ && pinned_bytes_ > 0) {
    cp_in.push_back({pinned_hbm_backup_, pinned_sram_base_, static_cast<uint32_t>(pinned_bytes_), false});
  }
  if (args.qsa_bt) {
    if (eff_blks == bucket_blks && src_stride == bucket_blks) {
      cp_in.push_back({args.qsa_bt, io_.qsa_bt, B * bucket_blks * 4u, false});
    } else {
      for (uint32_t b = 0; b < B; ++b) {
        cp_in.push_back({args.qsa_bt + uint64_t(b) * src_stride * 4u,
                         io_.qsa_bt + uint64_t(b) * bucket_blks * 4u,
                         eff_blks * 4u, false});
      }
    }
  }
  if (args.draft_scratch_base == 0u && args.draft_scratch_slots != 0) {
    cp_in.push_back({args.draft_scratch_slots, io_.mtp_scratch_slots, B * 4u, false});
  }
  if (!args.run_prep) {
    if (args.input_ids) cp_in.push_back({args.input_ids, io_.input_ids, M * 4u, false});
    if (args.positions) cp_in.push_back({args.positions, io_.positions, (is_mrope3 ? 3u : 1u) * M * 4u, false});
    if (args.slot_mapping) cp_in.push_back({args.slot_mapping, io_.slot_mapping, M * 4u, false});
    if (args.qsa_lpos) cp_in.push_back({args.qsa_lpos, io_.qsa_lpos, M * 4u, false});
    if (args.gdn_load_slots) {
      for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t sg = (g < G) ? g : 0u;
        cp_in.push_back({args.gdn_load_slots + uint64_t(sg) * B * 4ull, io_.gdn_load + uint64_t(g) * 64ull, B * 4u, false});
      }
    }
    if (args.gdn_store_slots) {
      for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t sg = (g < G) ? g : 0u;
        cp_in.push_back({args.gdn_store_slots + uint64_t(sg) * M * 4ull, io_.gdn_store + uint64_t(g) * 256ull, M * 4u, false});
      }
    }
    if (args.qsa_load_slots) cp_in.push_back({args.qsa_load_slots, io_.qsa_load, B * 4u, false});
    if (args.qsa_store_slots) cp_in.push_back({args.qsa_store_slots, io_.qsa_store, M * 4u, false});
    if (cfg_.ple.enabled) {
      if (args.ple_load_slots) cp_in.push_back({args.ple_load_slots, io_.ple_load, B * 4u, false});
      if (args.ple_store_slots) cp_in.push_back({args.ple_store_slots, io_.ple_store, M * 4u, false});
    }
    if (args.run_mtp) {
      if (args.mtp_qsa_load_slots) cp_in.push_back({args.mtp_qsa_load_slots, io_.mtp_qsa_load, B * 4u, false});
      if (args.mtp_qsa_store_slots) cp_in.push_back({args.mtp_qsa_store_slots, io_.mtp_qsa_store, M * 4u, false});
    }
  }
  std::vector<SyncToken> pro_terms;
  if (!cp_in.empty()) {
    pro_terms.push_back(pro.add_edma_batch(cp_in, {}));
  }
  if (args.run_prep) {
    TpcKernelLaunch lp;
    lp.kernel_addr = k_decode_prep_;
    lp.tensors = {
        {io_.prep_packed, TpcDtype::INT32, {args.packed_num_i32, 1, 1, 1, 1}, {}, 1, 0, true},
        {args.prev_sampled, TpcDtype::INT32, {args.prev_cols, args.prev_rows_cap, 1, 1, 1}, {}, 2, 0, true},
        {args.prev_nv, TpcDtype::INT32, {args.prev_rows_cap, 1, 1, 1, 1}, {}, 1, 0, true},
        {args.prev_rv, TpcDtype::INT32, {args.prev_rows_cap, 1, 1, 1, 1}, {}, 1, 0, true},
        {args.has_drafts && args.prev_drafts ? args.prev_drafts : io_.prep_packed,
         TpcDtype::INT32, {K, std::max(1u, args.prev_drafts_rows), 1, 1, 1}, {}, 2, 0, true},
        {io_.input_ids, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.positions, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.slot_mapping, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1, 0, true},
        {io_.gdn_load, TpcDtype::INT32, {16, 4, 1, 1, 1}, {}, 2, 0, true},
        {io_.gdn_store, TpcDtype::INT32, {64, 4, 1, 1, 1}, {}, 2, 0, true},
        {io_.qsa_load, TpcDtype::INT32, {16, 4, 1, 1, 1}, {}, 2, 0, true},
        {io_.qsa_store, TpcDtype::INT32, {64, 4, 1, 1, 1}, {}, 2, 0, true},
    };
    lp.srfs = {B, V, K, G, args.prev_rows_cap, args.prev_cols,
               std::max(1u, args.prev_drafts_rows), args.has_drafts ? 1u : 0u,
               args.qsa_gid, args.ple_gid, args.mtp_gid};
    lp.grid_size = {1u, 1, 1, 1, 1};
    lp.num_cores = 1;
    lp.split_dim = 0;
    lp.tpc_cmd_flags = kTpcFlagsFirst;
    pro_terms.push_back(pro.add_tpc_grid(lp, {}));
  }
  pro.set_terminals(pro_terms);

  DirectPlan epi(rt_, "q4_fgda_epi");
  std::vector<EdmaCopyItem> cp_out;
  if (args.sampled_out) cp_out.push_back({io_.rej_sampled, args.sampled_out, M * 4u, false});
  if (args.num_valid_out) cp_out.push_back({io_.rej_num_valid, args.num_valid_out, B * 4u, false});
  if (args.run_mtp && args.draft_ids_out) {
    cp_out.push_back({io_.mtp_draft_out, args.draft_ids_out, B * K * 4u, false});
  }
  if (args.run_prep && args.delta_out) {
    cp_out.push_back({io_.prep_delta, args.delta_out, B * 4u, false});
  }
  SyncToken tk_epi = epi.add_edma_batch(cp_out, {});
  epi.set_terminals({tk_epi});

  DirectRuntime::PdmaAsyncCopy qman_copy = DirectPlan::finalize_batch_to_slot(
      {&pro, &epi}, async_plan_hbm_[slot],
      slot_host_base + kAsyncQmanStageOff,
      slot_dev_base + kAsyncQmanStageOff,
      kAsyncHostSlotBytes - kAsyncQmanStageOff);
  if (qman_copy.bytes > 0) {
    pre_h2d.push_back(qman_copy);
  }

  std::vector<const DirectPlan*> run_list;
  run_list.reserve(tchain.ptrs.size() + 24u);
  run_list.push_back(&pro);
  for (const auto* p : tchain.ptrs) run_list.push_back(p);
  run_list.push_back(lm_m);
  if (am_m) {
    run_list.push_back(am_m);
  }
  run_list.push_back(mid.p_rej.get());
  if (args.run_mtp) {
    const uint32_t n_mtp_steps = args.skip_extra_drafts ? 1u : K;
    for (const auto* p : mchain0->ptrs) run_list.push_back(p);
    run_list.push_back(mid.p_g0.get());
    run_list.push_back(lm_b);
    if (am_b) run_list.push_back(am_b);
    run_list.push_back(mid.adv_plans[0].get());
    for (uint32_t s = 1u; s < n_mtp_steps; ++s) {
      for (const auto* p : mchain1->ptrs) run_list.push_back(p);
      run_list.push_back(lm_b);
      if (am_b) run_list.push_back(am_b);
      run_list.push_back(mid.adv_plans[s].get());
    }
  }
  run_list.push_back(&epi);

  // Post-chain 512B PDMA RX copies contiguous io_.rej_sampled[64] + io_.rej_num_valid[64] directly to Host PMMU!
  std::vector<DirectRuntime::PdmaAsyncCopy> post_d2h = {
      {io_.rej_sampled, slot_dev_base + kAsyncHostOutOff, 512u},
  };

  uint64_t hfc_target = rt_.submit_chain_async(pre_h2d, run_list, post_d2h);
  async_slot_ticket_[slot] = hfc_target;
  sram_weights_dirty_ = false;

  auto t1 = Clock::now();
  DirectAsyncFusedTicket tk{};
  tk.hfc_target = hfc_target;
  tk.slot = slot;
  tk.B = B;
  tk.V = V;
  tk.K = K;
  tk.num_plans = static_cast<uint32_t>(run_list.size());
  tk.cache_hit = cache_hit;
  tk.submit_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  return tk;
}

DirectAsyncFusedResult DirectQwen4DecodeEngine::wait_fused_greedy_async(
    const DirectAsyncFusedTicket& ticket) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  rt_.wait_fence_target(ticket.hfc_target);
  __sync_synchronize();
  const auto* slot_host_base =
      static_cast<const uint8_t*>(async_host_ring_.host_ptr) +
      uint64_t(ticket.slot) * kAsyncHostSlotBytes;
  const auto* out_i32 =
      reinterpret_cast<const int32_t*>(slot_host_base + kAsyncHostOutOff);

  DirectAsyncFusedResult res{};
  const uint32_t M = ticket.B * ticket.V;
  res.sampled.assign(out_i32, out_i32 + M);
  res.num_valid.assign(out_i32 + 64u, out_i32 + 64u + ticket.B);
  auto t1 = Clock::now();
  res.wait_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  return res;
}

DirectDecodeBlockProfile DirectQwen4DecodeEngine::profile_blocks(
    const DirectDecodeStepArgs& args, uint32_t iters) {
  using Clock = std::chrono::steady_clock;
  DirectDecodeBlockProfile prof{};
  // Run full 40L once first to populate io_ buffers, SRAM weights, and cached chain!
  (void)run_target_step(args);
  double t40_sum = 0.0;
  for (uint32_t i = 0; i < iters; ++i) {
    auto st = run_target_step(args);
    t40_sum += st.exec_us;
  }
  prof.total_40l_us = t40_sum / double(std::max(1u, iters));

  const uint32_t B = args.B;
  const uint32_t V = args.V;
  const uint32_t M = B * V;
  const uint32_t M_mme = decode_m_bucket(M);
  const uint32_t bucket_blks = decode_blks_bucket(args.max_blks);
  BucketKey key{
      B, V, bucket_blks,
      static_cast<uint8_t>((args.is_mrope3 ? 1u : 0u) |
                           (args.use_inputs_embeds ? 2u : 0u) |
                           (args.return_multi_hidden ? 4u : 0u))};
  const auto& cc = get_or_build_target_chain(key);
  prof.num_plans = static_cast<uint32_t>(cc.plans.size());
  for (const auto& p : cc.plans) prof.total_monitors += p->num_monitors_used();

  auto time_single = [&](auto build_fn) -> double {
    rt_.reset_hbm_scratch();
    DirectPlan p(rt_, "prof_blk");
    build_fn(p);
    p.finalize(/*transient=*/true);
    p.run();
    p.run();
    auto t0 = Clock::now();
    for (uint32_t i = 0; i < iters; ++i) p.run();
    auto t1 = Clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / double(std::max(1u, iters));
  };

  const DirectLayerWeights* gdn_lw = nullptr;
  const DirectLayerWeights* qsa_lw = nullptr;
  for (const auto& lw : cfg_.layers) {
    if (!lw.is_qsa && !gdn_lw) gdn_lw = &lw;
    if (lw.is_qsa && !qsa_lw) qsa_lw = &lw;
  }

  if (gdn_lw) {
    prof.hc_us = time_single([&](DirectPlan& p) {
      PrevSource ps{1u, sm_.s_o_raw, sm_.s_attn_sc, gdn_lw->gdn_w_out_sc, {}};
      SyncToken tk = emit_hc(p, gdn_lw->mlp_hc, M, M_mme, ps, true, true, 0ull, sm_.s_inj, 0ull, kTpcFlagsFast, nullptr, false);
      p.set_terminals({tk});
    });
    prof.gdn_us = time_single([&](DirectPlan& p) {
      SyncToken tk = emit_gdn_layer(p, *gdn_lw, B, V, M_mme, {});
      p.set_terminals({tk});
    });
    prof.moe_us = time_single([&](DirectPlan& p) {
      auto tks = emit_moe_layer(p, *gdn_lw, M, M_mme, {});
      p.set_terminals(tks);
    });
    // Detailed MoE sub-op breakdown
    const uint32_t row_cores = std::min(24u, M);
    const uint32_t total_tk = M * 8u;
    const bool moe_is_direct = (total_tk <= moe_direct_tk_);
    const bool use_fused = should_use_fused_moe(M);
    const uint32_t max_u = std::min(256u, std::max(8u, total_tk));
    const uint32_t max_m = std::min(128u, std::max(16u, M));
    const uint32_t max_groups = std::min(total_tk, (total_tk / 2u) + max_u);
    const uint32_t max_q1 = use_fused
        ? std::max(8u, (max_groups + 23u) / 24u + 4u)
        : std::max(8u, (max_groups * 2u + 23u) / 24u + 8u);
    const uint32_t max_q2 = std::max(16u, std::max((max_groups + 23u) / 24u + 16u, (64u * 8u + 23u) / 24u + 8u));
    const TpcTensorSpec u_exp_spec_l0cd = moe_is_direct
        ? TpcTensorSpec{sm_.s_topk_ids, TpcDtype::INT32, {8, M, 1, 1, 1}, {}, 2, 0, true}
        : TpcTensorSpec{sm_.s_u_exp, TpcDtype::INT32, {max_u + 1u, 1, 1, 1, 1}, {}, 1, 0, true};
    const TpcTensorSpec u_exp_spec_cached = moe_is_direct
        ? TpcTensorSpec{sm_.s_topk_ids, TpcDtype::INT32, {8, M, 1, 1, 1}, {}, 2, 0, false}
        : TpcTensorSpec{sm_.s_u_exp, TpcDtype::INT32, {max_u + 1u, 1, 1, 1, 1}, {}, 1, 0, false};
    double t_rs = time_single([&](DirectPlan& p) {
      const auto& pr = rt_.mme_cache().get({M_mme, 2048u, 1408u, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
      p.set_terminals({p.add_mme_gemm_batch_progs({{&pr, sm_.s_x_fp8, gdn_lw->moe_w_rt_se_fp8, sm_.s_rt_se_raw, 0}}, {})});
    });
    double t_epi = time_single([&](DirectPlan& p) {
      TpcKernelLaunch le;
      le.kernel_addr = k_rt_se_epi_;
      le.tensors = {
          {sm_.s_rt_se_raw, TpcDtype::BF16, {1408, M_mme, 1, 1, 1}, {}, 2},
          {sm_.s_x_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
          {gdn_lw->moe_w_rt_se_sc, TpcDtype::FP32, {1408, 1, 1, 1, 1}, {}, 1},
          {sm_.s_topk_wt, TpcDtype::FP32, {8, M, 1, 1, 1}, {}, 2},
          {sm_.s_topk_ids, TpcDtype::INT32, {8, M, 1, 1, 1}, {}, 2},
          {sm_.s_se_act_fp8, TpcDtype::FP8_143, {512, M_mme, 1, 1, 1}, {}, 2},
          {sm_.s_se_act_sc, TpcDtype::FP32, {M_mme, 1, 1, 1, 1}, {}, 1},
          {sm_.s_se_gate, TpcDtype::BF16, {1, M, 1, 1, 1}, {}, 2},
      };
      le.srfs = {M, f2u(cfg_.fp8_max)};
      le.grid_size = {M, 1, 1, 1, 1};
      le.num_cores = row_cores;
      le.split_dim = 0;
      le.tpc_cmd_flags = kTpcFlagsFast;
      p.set_terminals({p.add_tpc_grid(le, {})});
    });
    double t_plan = moe_is_direct ? 0.0 : time_single([&](DirectPlan& p) {
      TpcKernelLaunch lpl;
      lpl.kernel_addr = k_moe_plan256_;
      lpl.tensors = {
          {sm_.s_topk_ids, TpcDtype::INT32, {8, M, 1, 1, 1}, {}, 2},
          {sm_.s_u_exp, TpcDtype::INT32, {max_u + 1u, 1, 1, 1, 1}, {}, 1},
          {sm_.s_u_tok, TpcDtype::INT32, {max_m, max_u, 1, 1, 1}, {}, 2},
          {sm_.s_w13_q, TpcDtype::INT32, {max_q1 + 1u, 24, 1, 1, 1}, {}, 2},
          {sm_.s_w2_q, TpcDtype::INT32, {max_q2 + 1u, 24, 1, 1, 1}, {}, 2},
      };
      if (use_fast_plan256_) {
        lpl.srfs = {M, 8u, 256u, 2u, 8u, use_fused ? fused_moe_max_cnt_ : 0u};
      } else {
        lpl.srfs = {M, 8u, 256u, 2u, 8u};
      }
      lpl.grid_size = {1u, 1, 1, 1, 1};
      lpl.num_cores = 1;
      lpl.split_dim = 0;
      lpl.tpc_cmd_flags = kTpcFlagsFast;
      p.set_terminals({p.add_tpc_grid(lpl, {})});
    });
    double t_sedn = time_single([&](DirectPlan& p) {
      const auto& pd = rt_.mme_cache().get({M_mme, 512u, 2048u, MmeDtype::FP8_E4M3, MmeDtype::BF16, false, true, 7, 7, 1});
      p.set_terminals({p.add_mme_gemm_batch_progs({{&pd, sm_.s_se_act_fp8, gdn_lw->moe_w_se_dn_fp8, sm_.s_se_dn_raw, 0}}, {})});
    });
    if (use_fused) {
      double t_fused_cached = time_single([&](DirectPlan& p) {
        TpcKernelLaunch lwf;
        lwf.kernel_addr = k_moe_w13_w2_fused_;
        lwf.tensors = {
            {sm_.s_x_fp8, TpcDtype::FP8_143, {2048, M, 1, 1, 1}, {}, 2, 0, false},
            {sm_.s_x_sc, TpcDtype::FP32, {1, M, 1, 1, 1}, {}, 2, 0, false},
            {gdn_lw->moe_w13_fp8_t, TpcDtype::FP8_143, {1024, 2048, 256, 1, 1}, {}, 3},
            {gdn_lw->moe_w13_sc, TpcDtype::FP32, {1024, 256, 1, 1, 1}, {}, 2},
            {gdn_lw->moe_w2_fp8_t, TpcDtype::FP8_143, {2048, 512, 256, 1, 1}, {}, 3},
            {gdn_lw->moe_w2_sc, TpcDtype::FP32, {2048, 256, 1, 1, 1}, {}, 2},
            {sm_.s_topk_wt, TpcDtype::FP32, {8, M, 1, 1, 1}, {}, 2, 0, false},
            u_exp_spec_cached,
            {sm_.s_u_tok, TpcDtype::INT32, {max_m, max_u, 1, 1, 1}, {}, 2, 0, false},
            {sm_.s_w13_q, TpcDtype::INT32, {max_q1 + 1u, 24, 1, 1, 1}, {}, 2, 0, false},
            {sm_.s_moe_ys, TpcDtype::BF16, {2048, 8, M, 1, 1}, {}, 3},
        };
        lwf.srfs = {M, 8u, 512u, 2048u, 256u, f2u(cfg_.fp8_max), moe_is_direct ? 1u : 0u};
        lwf.grid_size = {24u, 1, 1, 1, 1};
        lwf.num_cores = 24;
        lwf.split_dim = 0;
        lwf.tpc_cmd_flags = kTpcFlagsFast;
        p.set_terminals({p.add_tpc_grid(lwf, {})});
      });
      if (const char* v = std::getenv("VLLM_QWEN4_DIRECT_VERBOSE"); v && v[0] == '1') {
        fprintf(stderr,
                "    [MoE sub M=%u FUSED(mc=%u)] rs=%.1fus epi=%.1fus plan=%.1fus | fused=%.1fus | sedn=%.1fus\n",
                M, fused_moe_max_cnt_, t_rs, t_epi, t_plan, t_fused_cached, t_sedn);
      }
    } else {
      double t_w13_l0cd = time_single([&](DirectPlan& p) {
        TpcKernelLaunch lw13;
        lw13.kernel_addr = k_moe_w13_t_;
        lw13.tensors = {
            {sm_.s_x_fp8, TpcDtype::FP8_143, {2048, M, 1, 1, 1}, {}, 2, 0, true},
            {sm_.s_x_sc, TpcDtype::FP32, {1, M, 1, 1, 1}, {}, 2, 0, true},
            {gdn_lw->moe_w13_fp8_t, TpcDtype::FP8_143, {1024, 2048, 256, 1, 1}, {}, 3},
            {gdn_lw->moe_w13_sc, TpcDtype::FP32, {1024, 256, 1, 1, 1}, {}, 2},
            u_exp_spec_l0cd,
            {sm_.s_u_tok, TpcDtype::INT32, {max_m, max_u, 1, 1, 1}, {}, 2, 0, true},
            {sm_.s_w13_q, TpcDtype::INT32, {max_q1 + 1u, 24, 1, 1, 1}, {}, 2, 0, true},
            {sm_.s_moe_act_fp8, TpcDtype::FP8_143, {512, 8, M, 1, 1}, {}, 3},
            {sm_.s_moe_act_sc, TpcDtype::FP32, {2, 8, M, 1, 1}, {}, 3},
        };
        lw13.srfs = {M, 8u, 512u, 2048u, 256u, f2u(cfg_.fp8_max)};
        lw13.grid_size = {24u, 1, 1, 1, 1};
        lw13.num_cores = 24;
        lw13.split_dim = 0;
        lw13.tpc_cmd_flags = kTpcFlagsFast;
        p.set_terminals({p.add_tpc_grid(lw13, {})});
      });
      double t_w13_cached = time_single([&](DirectPlan& p) {
        TpcKernelLaunch lw13;
        lw13.kernel_addr = k_moe_w13_t_;
        lw13.tensors = {
            {sm_.s_x_fp8, TpcDtype::FP8_143, {2048, M, 1, 1, 1}, {}, 2, 0, false},
            {sm_.s_x_sc, TpcDtype::FP32, {1, M, 1, 1, 1}, {}, 2, 0, false},
            {gdn_lw->moe_w13_fp8_t, TpcDtype::FP8_143, {1024, 2048, 256, 1, 1}, {}, 3},
            {gdn_lw->moe_w13_sc, TpcDtype::FP32, {1024, 256, 1, 1, 1}, {}, 2},
            u_exp_spec_cached,
            {sm_.s_u_tok, TpcDtype::INT32, {max_m, max_u, 1, 1, 1}, {}, 2, 0, false},
            {sm_.s_w13_q, TpcDtype::INT32, {max_q1 + 1u, 24, 1, 1, 1}, {}, 2, 0, false},
            {sm_.s_moe_act_fp8, TpcDtype::FP8_143, {512, 8, M, 1, 1}, {}, 3},
            {sm_.s_moe_act_sc, TpcDtype::FP32, {2, 8, M, 1, 1}, {}, 3},
        };
        lw13.srfs = {M, 8u, 512u, 2048u, 256u, f2u(cfg_.fp8_max)};
        lw13.grid_size = {24u, 1, 1, 1, 1};
        lw13.num_cores = 24;
        lw13.split_dim = 0;
        lw13.tpc_cmd_flags = kTpcFlagsFast;
        p.set_terminals({p.add_tpc_grid(lw13, {})});
      });
      double t_w2_l0cd = time_single([&](DirectPlan& p) {
        TpcKernelLaunch lw2;
        lw2.kernel_addr = k_moe_w2_t_;
        lw2.tensors = {
            {sm_.s_moe_act_fp8, TpcDtype::FP8_143, {512, 8, M, 1, 1}, {}, 3, 0, true},
            {sm_.s_moe_act_sc, TpcDtype::FP32, {2, 8, M, 1, 1}, {}, 3, 0, true},
            {gdn_lw->moe_w2_fp8_t, TpcDtype::FP8_143, {2048, 512, 256, 1, 1}, {}, 3},
            {gdn_lw->moe_w2_sc, TpcDtype::FP32, {2048, 256, 1, 1, 1}, {}, 2},
            {sm_.s_topk_wt, TpcDtype::FP32, {8, M, 1, 1, 1}, {}, 2, 0, true},
            u_exp_spec_l0cd,
            {sm_.s_u_tok, TpcDtype::INT32, {max_m, max_u, 1, 1, 1}, {}, 2, 0, true},
            {sm_.s_w2_q, TpcDtype::INT32, {max_q2 + 1u, 24, 1, 1, 1}, {}, 2, 0, true},
            {sm_.s_moe_ys, TpcDtype::BF16, {2048, 8, M, 1, 1}, {}, 3},
        };
        lw2.srfs = {M, 8u, 512u, 2048u, 256u};
        lw2.grid_size = {24u, 1, 1, 1, 1};
        lw2.num_cores = 24;
        lw2.split_dim = 0;
        lw2.tpc_cmd_flags = kTpcFlagsFast;
        p.set_terminals({p.add_tpc_grid(lw2, {})});
      });
      double t_w2_cached = time_single([&](DirectPlan& p) {
        TpcKernelLaunch lw2;
        lw2.kernel_addr = k_moe_w2_t_;
        lw2.tensors = {
            {sm_.s_moe_act_fp8, TpcDtype::FP8_143, {512, 8, M, 1, 1}, {}, 3, 0, false},
            {sm_.s_moe_act_sc, TpcDtype::FP32, {2, 8, M, 1, 1}, {}, 3, 0, false},
            {gdn_lw->moe_w2_fp8_t, TpcDtype::FP8_143, {2048, 512, 256, 1, 1}, {}, 3},
            {gdn_lw->moe_w2_sc, TpcDtype::FP32, {2048, 256, 1, 1, 1}, {}, 2},
            {sm_.s_topk_wt, TpcDtype::FP32, {8, M, 1, 1, 1}, {}, 2, 0, false},
            u_exp_spec_cached,
            {sm_.s_u_tok, TpcDtype::INT32, {max_m, max_u, 1, 1, 1}, {}, 2, 0, false},
            {sm_.s_w2_q, TpcDtype::INT32, {max_q2 + 1u, 24, 1, 1, 1}, {}, 2, 0, false},
            {sm_.s_moe_ys, TpcDtype::BF16, {2048, 8, M, 1, 1}, {}, 3},
        };
        lw2.srfs = {M, 8u, 512u, 2048u, 256u};
        lw2.grid_size = {24u, 1, 1, 1, 1};
        lw2.num_cores = 24;
        lw2.split_dim = 0;
        lw2.tpc_cmd_flags = kTpcFlagsFast;
        p.set_terminals({p.add_tpc_grid(lw2, {})});
      });
      if (const char* v = std::getenv("VLLM_QWEN4_DIRECT_VERBOSE"); v && v[0] == '1') {
        fprintf(stderr,
                "    [MoE sub M=%u] rs=%.1fus epi=%.1fus plan=%.1fus | w13(l0cd=%.1f cached=%.1f) | w2(l0cd=%.1f cached=%.1f) | sedn=%.1fus\n",
                M, t_rs, t_epi, t_plan, t_w13_l0cd, t_w13_cached, t_w2_l0cd, t_w2_cached, t_sedn);
      }
    }
  }
  if (qsa_lw) {
    prof.qsa_us = time_single([&](DirectPlan& p) {
      SyncToken tk = emit_qsa_layer(p, *qsa_lw, B, V, M_mme, bucket_blks, {});
      p.set_terminals({tk});
    });
    const uint32_t max_groups = bucket_blks * 32u;
    const bool is_dense_p = (max_groups <= 512u);
    const uint32_t hier_subs_p =
        (cfg_.qsa_hier_index && qsa_lw->qsa_comp_summary != 0u &&
         (cfg_.qsa_hier_subs == 2u || cfg_.qsa_hier_subs == 4u))
            ? cfg_.qsa_hier_subs
            : 0u;
    const uint32_t cand_k_p = std::max(
        64u, std::min(512u, ((cfg_.qsa_hier_cand_blks + 63u) / 64u) * 64u));
    const bool use_hier_p = should_use_hier_qsa(*qsa_lw, B, V, bucket_blks);
    const bool use_shared_v_p = should_use_shared_v_qsa(*qsa_lw, B, V, bucket_blks);
    double t_s1 = 0.0;
    double t_s2 = 0.0;
    if (use_hier_p) {
      const uint32_t num_chunks_s1 = std::max(
          1u, std::min({(bucket_blks + 63u) / 64u, 24u / std::min(24u, B)}));
      const uint32_t num_chunks_s2 = std::max(
          1u, std::min({cand_k_p / 2u, 24u / std::min(24u, B)}));
      t_s1 = time_single([&](DirectPlan& p) {
        TpcKernelLaunch lhs1;
        lhs1.kernel_addr = k_qsa_hier_s1_;
        lhs1.tensors = {
            {sm_.s_idx_q, TpcDtype::BF16, {128, 4, V, B, 1}, {}, 4},
            {qsa_lw->qsa_comp_summary, TpcDtype::UINT32,
             {64, hier_subs_p, qsa_lw->qsa_num_blks_p1, 1, 1}, {}, 3},
            {io_.qsa_bt, TpcDtype::INT32, {bucket_blks, B, 1, 1, 1}, {}, 2},
            {sm_.s_vis, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
            {sm_.s_hier_coarse_scores, TpcDtype::FP32, {bucket_blks, B, 1, 1, 1}, {}, 2},
        };
        lhs1.srfs = {B, V, bucket_blks, qsa_lw->qsa_num_blks_p1, num_chunks_s1, hier_subs_p};
        lhs1.grid_size = {num_chunks_s1, B, 1, 1, 1};
        for (uint32_t b = 0; b < B; ++b) {
          for (uint32_t cid = 0; cid < num_chunks_s1; ++cid) {
            lhs1.core_tid_base.push_back({cid, b, 0u, 0u, 0u});
            lhs1.core_tid_size.push_back({1u, 1u, 1u, 1u, 1u});
          }
        }
        lhs1.num_cores = static_cast<uint32_t>(lhs1.core_tid_base.size());
        lhs1.tpc_cmd_flags = kTpcFlagsFast;
        SyncToken tk1 = p.add_tpc_grid(lhs1, {});

        TpcKernelLaunch lhs1t;
        lhs1t.kernel_addr = k_qsa_hier_s1_topk_;
        lhs1t.tensors = {
            {sm_.s_hier_coarse_scores, TpcDtype::FP32, {bucket_blks, B, 1, 1, 1}, {}, 2},
            {sm_.s_vis, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
            {sm_.s_hier_cand_blks, TpcDtype::INT32, {cand_k_p, B, 1, 1, 1}, {}, 2},
        };
        lhs1t.srfs = {B, V, bucket_blks, cand_k_p};
        lhs1t.grid_size = {B, 1, 1, 1, 1};
        lhs1t.num_cores = std::min(24u, B);
        lhs1t.split_dim = 0;
        lhs1t.tpc_cmd_flags = kTpcFlagsFast;
        p.set_terminals({p.add_tpc_grid(lhs1t, {tk1})});
      });
      t_s2 = time_single([&](DirectPlan& p) {
        TpcKernelLaunch lhs2;
        lhs2.kernel_addr = k_qsa_hier_s2_;
        lhs2.tensors = {
            {sm_.s_idx_q, TpcDtype::BF16, {128, 4, V, B, 1}, {}, 4},
            {qsa_lw->qsa_comp_cache, TpcDtype::BF16,
             {128, 32, qsa_lw->qsa_num_blks_p1, 1, 1}, {}, 3},
            {io_.qsa_bt, TpcDtype::INT32, {bucket_blks, B, 1, 1, 1}, {}, 2},
            {sm_.s_vis, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
            {sm_.s_hier_cand_blks, TpcDtype::INT32, {cand_k_p, B, 1, 1, 1}, {}, 2},
            {sm_.s_hier_fine_scores, TpcDtype::FP32, {cand_k_p * 32u, use_shared_v_p ? 1u : V, B, 1, 1}, {}, 3},
        };
        lhs2.srfs = {B, V, bucket_blks, qsa_lw->qsa_num_blks_p1, cand_k_p, num_chunks_s2,
                     use_shared_v_p ? 1u : 0u};
        lhs2.grid_size = {num_chunks_s2, B, 1, 1, 1};
        for (uint32_t b = 0; b < B; ++b) {
          for (uint32_t cid = 0; cid < num_chunks_s2; ++cid) {
            lhs2.core_tid_base.push_back({cid, b, 0u, 0u, 0u});
            lhs2.core_tid_size.push_back({1u, 1u, 1u, 1u, 1u});
          }
        }
        lhs2.num_cores = static_cast<uint32_t>(lhs2.core_tid_base.size());
        lhs2.tpc_cmd_flags = kTpcFlagsFast;
        SyncToken tk2 = p.add_tpc_grid(lhs2, {});

        TpcKernelLaunch lhs2t;
        lhs2t.kernel_addr = k_qsa_hier_s2_topk_;
        lhs2t.tensors = {
            {sm_.s_hier_fine_scores, TpcDtype::FP32, {cand_k_p * 32u, use_shared_v_p ? 1u : V, B, 1, 1}, {}, 3},
            {sm_.s_hier_cand_blks, TpcDtype::INT32, {cand_k_p, B, 1, 1, 1}, {}, 2},
            {sm_.s_vis, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
            {sm_.s_sel_gids, TpcDtype::INT32, {512, use_shared_v_p ? 1u : V, B, 1, 1}, {}, 3},
        };
        lhs2t.srfs = {B, V, cand_k_p, use_shared_v_p ? 1u : 0u};
        if (use_shared_v_p) {
          lhs2t.grid_size = {1u, B, 1, 1, 1};
          for (uint32_t b = 0; b < B; ++b) {
            lhs2t.core_tid_base.push_back({0u, b, 0u, 0u, 0u});
            lhs2t.core_tid_size.push_back({1u, 1u, 1u, 1u, 1u});
          }
          lhs2t.num_cores = B;
        } else {
          lhs2t.grid_size = {V, B, 1, 1, 1};
          if (B * V <= 24u) {
            for (uint32_t b = 0; b < B; ++b) {
              for (uint32_t v = 0; v < V; ++v) {
                lhs2t.core_tid_base.push_back({v, b, 0u, 0u, 0u});
                lhs2t.core_tid_size.push_back({1u, 1u, 1u, 1u, 1u});
              }
            }
            lhs2t.num_cores = B * V;
          } else if (B <= 12u && V >= 2u) {
            const uint32_t v0 = V / 2u;
            const uint32_t v1 = V - v0;
            for (uint32_t b = 0; b < B; ++b) {
              lhs2t.core_tid_base.push_back({0u, b, 0u, 0u, 0u});
              lhs2t.core_tid_size.push_back({v0, 1u, 1u, 1u, 1u});
              lhs2t.core_tid_base.push_back({v0, b, 0u, 0u, 0u});
              lhs2t.core_tid_size.push_back({v1, 1u, 1u, 1u, 1u});
            }
            lhs2t.num_cores = B * 2u;
          } else {
            lhs2t.split_dim = (B >= V) ? 1 : 0;
            lhs2t.num_cores = std::min(24u, (B >= V) ? B : V);
          }
        }
        lhs2t.tpc_cmd_flags = kTpcFlagsFast;
        p.set_terminals({p.add_tpc_grid(lhs2t, {tk2})});
      });
    } else {
      const uint32_t max_useful = std::max(1u, (bucket_blks + 15u) / 16u);
      const uint32_t num_chunks = std::max(
          1u, std::min({bucket_blks, max_useful, 24u / std::min(24u, B)}));
      const uint32_t total_cand = num_chunks * 512u;
      t_s1 = time_single([&](DirectPlan& p) {
        TpcKernelLaunch ls1;
        ls1.kernel_addr = k_qsa_idx_s1_;
        ls1.tensors = {
            {sm_.s_idx_q, TpcDtype::BF16, {128, 4, V, B, 1}, {}, 4},
            {qsa_lw->qsa_comp_cache, TpcDtype::BF16, {128, 32, qsa_lw->qsa_num_blks_p1, 1, 1}, {}, 3},
            {io_.qsa_bt, TpcDtype::INT32, {bucket_blks, B, 1, 1, 1}, {}, 2},
            {sm_.s_vis, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
            {io_.h_idx_scratch, TpcDtype::FP32, {max_groups, V, B, 1, 1}, {}, 3},
        };
        ls1.srfs = {B, V, bucket_blks, qsa_lw->qsa_num_blks_p1, num_chunks};
        ls1.grid_size = {num_chunks, B, 1, 1, 1};
        for (uint32_t b = 0; b < B; ++b) {
          for (uint32_t cid = 0; cid < num_chunks; ++cid) {
            ls1.core_tid_base.push_back({cid, b, 0u, 0u, 0u});
            ls1.core_tid_size.push_back({1u, 1u, 1u, 1u, 1u});
          }
        }
        ls1.num_cores = static_cast<uint32_t>(ls1.core_tid_base.size());
        ls1.tpc_cmd_flags = kTpcFlagsFast;
        SyncToken tk1 = p.add_tpc_grid(ls1, {});
        TpcKernelLaunch ls1r;
        ls1r.kernel_addr = k_qsa_idx_s1r_;
        ls1r.tensors = {
            {io_.h_idx_scratch, TpcDtype::FP32, {max_groups, V, B, 1, 1}, {}, 3},
            {sm_.s_vis, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
            {io_.h_idx_cand_s, TpcDtype::FP32, {512, num_chunks, V, B, 1}, {}, 4},
            {io_.h_idx_cand_g, TpcDtype::INT32, {512, num_chunks, V, B, 1}, {}, 4},
        };
        ls1r.srfs = {B, V, bucket_blks, num_chunks};
        ls1r.grid_size = {num_chunks, B, 1, 1, 1};
        ls1r.core_tid_base = ls1.core_tid_base;
        ls1r.core_tid_size = ls1.core_tid_size;
        ls1r.num_cores = ls1.num_cores;
        ls1r.tpc_cmd_flags = kTpcFlagsFast;
        p.set_terminals({p.add_tpc_grid(ls1r, {tk1})});
      });
      t_s2 = time_single([&](DirectPlan& p) {
        TpcKernelLaunch ls2;
        ls2.kernel_addr = k_qsa_idx_s2_;
        ls2.tensors = {
            {io_.h_idx_cand_s, TpcDtype::FP32, {total_cand, V, B, 1, 1}, {}, 3},
            {io_.h_idx_cand_g, TpcDtype::INT32, {total_cand, V, B, 1, 1}, {}, 3},
            {sm_.s_vis, TpcDtype::INT32, {V, B, 1, 1, 1}, {}, 2},
            {sm_.s_sel_gids, TpcDtype::INT32, {512, V, B, 1, 1}, {}, 3},
        };
        ls2.srfs = {B, V, total_cand};
        ls2.grid_size = {V, B, 1, 1, 1};
        if (B * V <= 24u) {
          for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t v = 0; v < V; ++v) {
              ls2.core_tid_base.push_back({v, b, 0u, 0u, 0u});
              ls2.core_tid_size.push_back({1u, 1u, 1u, 1u, 1u});
            }
          }
          ls2.num_cores = B * V;
        } else if (B <= 12u && V >= 2u) {
          const uint32_t v0 = V / 2u;
          const uint32_t v1 = V - v0;
          for (uint32_t b = 0; b < B; ++b) {
            ls2.core_tid_base.push_back({0u, b, 0u, 0u, 0u});
            ls2.core_tid_size.push_back({v0, 1u, 1u, 1u, 1u});
            ls2.core_tid_base.push_back({v0, b, 0u, 0u, 0u});
            ls2.core_tid_size.push_back({v1, 1u, 1u, 1u, 1u});
          }
          ls2.num_cores = B * 2u;
        } else {
          ls2.split_dim = (B >= V) ? 1 : 0;
          ls2.num_cores = std::min(24u, (B >= V) ? B : V);
        }
        ls2.tpc_cmd_flags = kTpcFlagsFast;
        p.set_terminals({p.add_tpc_grid(ls2, {})});
      });
    }
    double t_sdpa = time_single([&](DirectPlan& p) {
      if (M == 1u || (is_dense_p && M <= 8u)) {
        const uint32_t n_groups_cap = is_dense_p ? max_groups : 513u;
        const uint32_t n_splits = choose_sdpa_v2_splits(B, max_groups, is_dense_p);
        TpcKernelLaunch lsd;
        if (qsa_lw->qsa_kv_is_fp8) {
          const uint64_t tail_addr = qsa_lw->qsa_kv_tail_bf16 ? qsa_lw->qsa_kv_tail_bf16 : sm_.s_dummy;
          const uint32_t tail_cap = std::max(1u, qsa_lw->qsa_num_tail_slots);
          lsd.kernel_addr = k_qsa_sdpa_v2_fp8_;
          lsd.tensors = {
              {sm_.s_q_rope, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
              {sm_.s_gate, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
              {sm_.s_sel_gids, TpcDtype::INT32, {512, M, 1, 1, 1}, {}, 2},
              {io_.qsa_bt, TpcDtype::INT32, {bucket_blks, B, 1, 1, 1}, {}, 2},
              {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
              {qsa_lw->qsa_key_cache, TpcDtype::FP8_143, {256, 2, qsa_lw->qsa_num_kv_slots, 1, 1}, {}, 3},
              {qsa_lw->qsa_value_cache, TpcDtype::FP8_143, {256, 2, qsa_lw->qsa_num_kv_slots, 1, 1}, {}, 3},
              {qsa_lw->qsa_kv_blk_sc, TpcDtype::FP32, {8, qsa_lw->qsa_num_blks_p1, 1, 1, 1}, {}, 2},
              {tail_addr, TpcDtype::BF16, {512, 2, 128, tail_cap, 1}, {}, 4},
              {sm_.s_part_o, TpcDtype::FP32, {256, n_splits, 16, M, 1}, {}, 4},
              {sm_.s_part_ml, TpcDtype::FP32, {2, n_splits, 16, M, 1}, {}, 4},
              {sm_.s_attn_out, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
          };
          lsd.srfs = {B, V, bucket_blks, n_groups_cap, n_splits, is_dense_p ? 1u : 0u, 0u,
                      qsa_lw->qsa_num_tail_slots, f2u(0.0625f)};
        } else {
          lsd.kernel_addr = k_qsa_sdpa_v2_;
          lsd.tensors = {
              {sm_.s_q_rope, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
              {sm_.s_gate, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
              {sm_.s_sel_gids, TpcDtype::INT32, {512, M, 1, 1, 1}, {}, 2},
              {io_.qsa_bt, TpcDtype::INT32, {bucket_blks, B, 1, 1, 1}, {}, 2},
              {io_.qsa_lpos, TpcDtype::INT32, {M, 1, 1, 1, 1}, {}, 1},
              {qsa_lw->qsa_key_cache, TpcDtype::BF16, {256, 2, qsa_lw->qsa_num_kv_slots, 1, 1}, {}, 3},
              {qsa_lw->qsa_value_cache, TpcDtype::BF16, {256, 2, qsa_lw->qsa_num_kv_slots, 1, 1}, {}, 3},
              {sm_.s_part_o, TpcDtype::FP32, {256, n_splits, 16, M, 1}, {}, 4},
              {sm_.s_part_ml, TpcDtype::FP32, {2, n_splits, 16, M, 1}, {}, 4},
              {sm_.s_attn_out, TpcDtype::BF16, {256, 16, M, 1, 1}, {}, 3},
              {sm_.s_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 2},
              {sm_.s_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 2},
              {sm_.s_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 1},
              {sm_.s_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 2},
              {sm_.s_dummy, TpcDtype::INT32, {1, 1, 1, 1, 1}, {}, 2},
          };
          lsd.srfs = {B, V, bucket_blks, n_groups_cap, n_splits, is_dense_p ? 1u : 0u, 0u, f2u(0.0625f)};
        }
        lsd.grid_size = {B * 2u * n_splits, 1, 1, 1, 1};
        lsd.num_cores = std::min(24u, B * 2u * n_splits);
        lsd.split_dim = 0;
        lsd.tpc_cmd_flags = kTpcFlagsFast;
        SyncToken tk = p.add_tpc_grid(lsd, {});
        if (n_splits > 1u) {
          TpcKernelLaunch lsm = lsd;
          lsm.srfs[6] = 1u;
          lsm.grid_size = {M * 16u, 1, 1, 1, 1};
          lsm.num_cores = std::min(24u, M * 16u);
          tk = p.add_tpc_grid(lsm, {tk});
        }
        p.set_terminals({tk});
      } else if (use_shared_v_p) {
        SyncToken tk = emit_qsa_sdpa_mme_shared_v(p, *qsa_lw, B, V, bucket_blks, {});
        p.set_terminals({tk});
      } else {
        SyncToken tk = emit_qsa_sdpa_mme(p, *qsa_lw, B, V, bucket_blks, is_dense_p, {});
        p.set_terminals({tk});
      }
    });
    if (const char* v = std::getenv("VLLM_QWEN4_DIRECT_VERBOSE"); v && v[0] == '1') {
      fprintf(stderr,
              "    [QSA sub M=%u blks=%u] idx_s1=%.1fus idx_s2=%.1fus sdpa=%.1fus other=%.1fus\n",
              M, bucket_blks, t_s1, t_s2, t_sdpa, prof.qsa_us - t_s1 - t_s2 - t_sdpa);
    }
  }
  if (cfg_.ple.enabled && gdn_lw) {
    prof.ple_us = time_single([&](DirectPlan& p) {
      PrevSource ps{3u, sm_.s_se_dn_raw, sm_.s_se_act_sc, gdn_lw->moe_w_se_dn_sc, {}};
      SyncToken tk = emit_ple_layer(p, B, V, M_mme, ps);
      p.set_terminals({tk});
    });
  }
  return prof;
}

}  // namespace vllm_direct
