# SPDX-License-Identifier: Apache-2.0

import os
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    VLLM_USE_HPU_CONTIGUOUS_CACHE_FETCH: bool = True
    VLLM_HPU_FORCE_CHANNEL_FP8: bool = True
    VLLM_HPU_HETERO_KV_LAYOUT: bool = False
    VLLM_HPU_MULTI_MODEL_CONFIG: Optional[str] = None
    VLLM_NIXL_ABORT_REQUEST_TIMEOUT: float = 300.0
    VLLM_NIXL_SIDE_CHANNEL_HOST: str = "localhost"
    VLLM_NIXL_SIDE_CHANNEL_PORT: int = 5600
    VLLM_HPU_NIXL_JOINT_KV: bool = False
    VLLM_HPU_NIXL_STAGING_SLOTS: int = 0
    VLLM_MINIMAX_M3_MOE_TOKEN_TILE: int = 512
    VLLM_MINIMAX_M3_MOE_DECODE_GATHER: bool = True
    VLLM_MINIMAX_M3_MOE_GATHER_MAX_TOKENS: int = 16
    VLLM_MM_WARMUP_OUTSIDE_COMPILE_ONLY: bool = False
    VLLM_HPU_MOE_GATHER: bool = False
    VLLM_HPU_MOE_GATHER_RATIO: float = 0.4
    VLLM_HPU_MOE_GATHER_VERIFY: bool = False
    VLLM_COMPACT_GDN: bool = False
    HPU_KIMI_SITU_IMPL: str = "exact"
    HPU_KIMI_VIT_DP: bool = False
    HPU_KIMI_PREFILL_MERGE: bool = False
    HPU_KIMI_KDA_PREFILL_CHUNK: str = "64,16"
    HPU_KIMI_KDA_INTRA_SUB_CHUNK: str = "0"
    VLLM_HPU_TWO_STAGE_TOPK: bool = True
    VLLM_HPU_MIN_PREFILL_CHUNK: str = ""
    VLLM_HPU_MAX_PREFILLS_PER_STEP: str = ""
    VLLM_HPU_PREFILL_SCHEDULE_INTERVAL: str = ""
    VLLM_HPU_PREFILL_CHUNK_ALIGN: str = ""
    VLLM_HPU_PREFILL_CHUNK_CAP: str = ""
    VLLM_HPU_IDLE_PREFILL_BATCHING: bool = False
    VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET: str = "0"
    VLLM_HPU_IDLE_MAX_PREFILLS_PER_STEP: str = "0"
    VLLM_HPU_IDLE_SINGLE_PREFILL_CHUNK_CAP: str = "0"
    VLLM_QWEN4_QSA_PREFILL_MODE: str = "tilemax"
    VLLM_QWEN4_QSA_TILEMAX_QTILE: int = 128
    VLLM_QWEN4_QSA_TILEMAX_MSEL: int = 768
    VLLM_QWEN4_QSA_HIER_INDEX: bool = False
    VLLM_QWEN4_QSA_HIER_MODE: str = "sub4_mean"
    VLLM_QWEN4_QSA_HIER_CAND_BLKS: int = 384
    VLLM_QWEN4_QSA_HIER_MIN_BLKS: int = 1024
    VLLM_QWEN4_QSA_SHARED_V_TOPK: bool = False
    VLLM_QWEN4_MOE_TRANSPOSED: bool = True
    VLLM_QWEN4_MOE_SINGLE_STAGE: bool = False
    VLLM_QWEN4_PREFILL_CHAIN: bool = True
    VLLM_QWEN4_MULTI_PREFILL: bool = True
    VLLM_QWEN4_PREFIX_L2_THP: bool = False

# The begin-* and end* here are used by the documentation generator
# to extract the used env vars.
# begin-env-vars-definition
environment_variables: dict[str, Callable[[], Any]] = {
    # Contiguous cache fetching to avoid using costly gather operation on
    # Gaudi3. This is only applicable to HPU contiguous cache. If set to true,
    # contiguous cache fetch will be used.
    "VLLM_USE_HPU_CONTIGUOUS_CACHE_FETCH":
    lambda: os.environ.get("VLLM_CONTIGUOUS_PA", "true").lower() in ("1", "true"),

    # Convert block fp8 to channel fp8 for HPU
    # If `QUANT_CONFIG` is set, this will be forced to false.
    "VLLM_HPU_FORCE_CHANNEL_FP8":
    lambda: os.environ.get("VLLM_HPU_FORCE_CHANNEL_FP8", "true").lower() in
    ("1", "true") and os.environ.get("QUANT_CONFIG", None) is None,

    # Enable prefill side kv_layout and block_size for heterogeneous run.
    "VLLM_HPU_HETERO_KV_LAYOUT":
    lambda: os.environ.get("VLLM_HPU_HETERO_KV_LAYOUT", "false").lower() in ("0", "false"),

    # Path to a YAML config file describing the multi-model setup
    # (model names, weights, tensor-parallel config, etc.).
    # When unset, multi-model mode is disabled.
    "VLLM_HPU_MULTI_MODEL_CONFIG":
    lambda: os.environ.get("VLLM_HPU_MULTI_MODEL_CONFIG", None),

    # Timeout in seconds for NIXL abort request handling
    "VLLM_NIXL_ABORT_REQUEST_TIMEOUT":
    lambda: float(os.environ.get("VLLM_NIXL_ABORT_REQUEST_TIMEOUT", "300")),

    # NIXL side channel host and port for KV transfer
    "VLLM_NIXL_SIDE_CHANNEL_HOST":
    lambda: os.environ.get("VLLM_NIXL_SIDE_CHANNEL_HOST", "localhost"),
    "VLLM_NIXL_SIDE_CHANNEL_PORT":
    lambda: int(os.environ.get("VLLM_NIXL_SIDE_CHANNEL_PORT", "5600")),

    # Enable joint-KV staging so an HPU prefill instance can serve a GPU
    # (FLASH_ATTN, blocks-first) decode instance over NIXL. When the remote
    # decode registers ONE joint [K|V] region per layer (block_len covering
    # both K and V, V at block_len // 2), the HPU must advertise the same
    # region model. Leave false for HPU<->HPU disagg (separate K/V regions).
    "VLLM_HPU_NIXL_JOINT_KV":
    lambda: os.environ.get("VLLM_HPU_NIXL_JOINT_KV", "false").lower() in ("1", "true"),

    # Number of joint-KV staging slots for heterogeneous (HPU prefill ->
    # GPU decode) NIXL transfer. Each slot holds one on-save block for all
    # layers laid out blocks-first [2, n_kv_heads, block_size_on_save,
    # head_size] so the GPU can read K and V from one contiguous region
    # (V at block_len // 2). 0 (default) auto-sizes to the full concurrent
    # workload: max_num_seqs * ceil(max_model_len / block_size_on_save), which
    # guarantees every schedulable request gets a reservation. Registration
    # fails fast if that pool does not fit device memory. Only set a smaller
    # value if you are certain peak concurrent transfer demand stays under it.
    "VLLM_HPU_NIXL_STAGING_SLOTS":
    lambda: int(os.environ.get("VLLM_HPU_NIXL_STAGING_SLOTS", "0")),

    # MiniMax-M3 SwiGLU-OAI expert execution tuning.
    "VLLM_MINIMAX_M3_MOE_TOKEN_TILE":
    lambda: int(os.environ.get("VLLM_MINIMAX_M3_MOE_TOKEN_TILE", "512")),
    "VLLM_MINIMAX_M3_MOE_DECODE_GATHER":
    lambda: os.environ.get("VLLM_MINIMAX_M3_MOE_DECODE_GATHER", "1").lower() in ("1", "true"),
    "VLLM_MINIMAX_M3_MOE_GATHER_MAX_TOKENS":
    lambda: int(os.environ.get("VLLM_MINIMAX_M3_MOE_GATHER_MAX_TOKENS", "16")),

    # Run multimodal warmup outside PT_COMPILE_ONLY_MODE for models with
    # data-dependent output shapes that must be materialized during warmup.
    "VLLM_MM_WARMUP_OUTSIDE_COMPILE_ONLY":
    lambda: os.environ.get("VLLM_MM_WARMUP_OUTSIDE_COMPILE_ONLY", "false").strip().lower() in ("1", "true"),

    # EXPERIMENTAL custom gathered-expert FP8 MoE combine (silu only).
    # Off by default; falls back to the stock Habana fused op when disabled or
    # when the number of gathered experts (min(local_experts, tokens*top_k))
    # would exceed this fraction of this rank's local_experts. Parameterizing on
    # the ratio to local_experts (rather than an absolute count) keeps the gate
    # sane across EP configs, which change local_experts.
    #
    # Default rationale (0.4): this optimization has only been observed to help
    # the Qwen 3.5 MoE family. A crossover sweep across Qwen3.5 35B/122B/397B at
    # several EP levels shows the custom-gather win/loss cutoff tracks
    # g/local_experts most closely, and it lands around this ratio.
    "VLLM_HPU_MOE_GATHER":
    lambda: os.environ.get("VLLM_HPU_MOE_GATHER", "0").lower() in ("1", "true"),
    "VLLM_HPU_MOE_GATHER_RATIO":
    lambda: float(os.environ.get("VLLM_HPU_MOE_GATHER_RATIO", "0.4")),
    "VLLM_HPU_MOE_GATHER_VERIFY":
    lambda: os.environ.get("VLLM_HPU_MOE_GATHER_VERIFY", "0").lower() in ("1", "true"),

    # Use the compact recurrent-state (conv/ssm) layout for gated delta net
    # models. The model runner auto-detects and sets this during init, so read
    # it lazily rather than caching it at import time.
    "VLLM_COMPACT_GDN":
    lambda: os.environ.get("VLLM_COMPACT_GDN", "0").strip().lower() in ("1", "true"),

    # Kimi-K3 routed experts use the SiTU activation (beta*tanh(gate/beta)*sigmoid(gate)*up, soft-clipped up), which
    # the Habana fused MoE op does not have. "exact" computes the experts unfused with the real activation (MXFP4
    # weights dequantized per expert chunk); "silu" maps SiTU to silu in the fused kernel (fast, APPROXIMATE).
    "HPU_KIMI_SITU_IMPL":
    lambda: os.environ.get("HPU_KIMI_SITU_IMPL", "exact").strip().lower(),

    # Kimi-K3 video: shard the video chunks of the vision tower across the TP ranks
    "HPU_KIMI_VIT_DP":
    lambda: os.environ.get("HPU_KIMI_VIT_DP", "0").strip().lower() in ("1", "true", "on", "yes"),

    # Kimi-K3 KDA prefill "<chunk_size>,<vec_chunks>" (see kda_chunked_steps_vec)
    "HPU_KIMI_KDA_PREFILL_CHUNK":
    lambda: os.environ.get("HPU_KIMI_KDA_PREFILL_CHUNK", "64,16"),

    # Kimi-K3 KDA prefill: rows per block of the blockwise intra-chunk A / Aqk ("0" = full pairwise decay)
    "HPU_KIMI_KDA_INTRA_SUB_CHUNK":
    lambda: os.environ.get("HPU_KIMI_KDA_INTRA_SUB_CHUNK", "0"),

    # Kimi-K3 (no prefix caching): let several fresh prompts share one padded prefill batch
    "HPU_KIMI_PREFILL_MERGE":
    lambda: os.environ.get("HPU_KIMI_PREFILL_MERGE", "0").strip().lower() in ("1", "true"),

    # Grouped top-k router: top-k of wide expert rows (>= 512 experts) as a top-k per 128 experts, then over the winners
    "VLLM_HPU_TWO_STAGE_TOPK":
    lambda: os.environ.get("VLLM_HPU_TWO_STAGE_TOPK", "1").strip().lower() in ("1", "true"),

    # Async scheduler: smallest first chunk of a new prefill that may join a step already carrying another prefill
    # (integer, empty or 0 = off)
    "VLLM_HPU_MIN_PREFILL_CHUNK":
    lambda: os.environ.get("VLLM_HPU_MIN_PREFILL_CHUNK", ""),

    # Async scheduler: maximum number of distinct prefill requests scheduled in a single step
    # (integer, empty or 0 = unlimited; 1 avoids serializing multiple hybrid prefill passes in one step)
    "VLLM_HPU_MAX_PREFILLS_PER_STEP":
    lambda: os.environ.get("VLLM_HPU_MAX_PREFILLS_PER_STEP", ""),

    # Async scheduler: when active decodes exist alongside pending prefills, run up to (N - 1)
    # decode-only steps per prefill chunk step (integer; empty/0/1 = off; -1 = strict decode-first).
    # Unlike upstream --prefill-schedule-interval, stays active even when the waiting queue is
    # non-empty (C >= 3), preventing concurrent long-context prefill chunks from collapsing decode TPOT.
    "VLLM_HPU_PREFILL_SCHEDULE_INTERVAL":
    lambda: os.environ.get("VLLM_HPU_PREFILL_SCHEDULE_INTERVAL", ""),

    # Async scheduler: align partial prefill chunks (strictly smaller than remaining prompt tokens)
    # down to a multiple of this token granularity (integer, empty or 0/1 = off; e.g. 128 for GDN/QSA).
    "VLLM_HPU_PREFILL_CHUNK_ALIGN":
    lambda: os.environ.get("VLLM_HPU_PREFILL_CHUNK_ALIGN", ""),

    # Async scheduler: hard per-request prefill chunk cap independent of max_num_batched_tokens
    # (integer, empty or 0 = off). Setting max_num_batched_tokens = cap + decode_headroom (e.g. 8320
    # with cap=8192) lets mixed decode+prefill steps schedule full 8192-token chunks without
    # truncating to 8064 or creating extra tail chunks.
    "VLLM_HPU_PREFILL_CHUNK_CAP":
    lambda: os.environ.get("VLLM_HPU_PREFILL_CHUNK_CAP", ""),

    # Decode-aware dynamic idle prefill batching (Phase 13 P2):
    # When enabled ("1") and no active decode requests exist, expand per-step prefill token
    # budget and request concurrency (e.g. 16384 total: 1x16K for C=1, 2x8K or 4x4K for C>=2)
    # with lockstep least-computed-first progression. Immediately reverts to active-decode caps
    # (chunk_cap + 128, VLLM_HPU_MAX_PREFILLS_PER_STEP, VLLM_HPU_PREFILL_SCHEDULE_INTERVAL)
    # as soon as any active decode request exists. Set "0" (default) to keep pure P1 behavior.
    "VLLM_HPU_IDLE_PREFILL_BATCHING":
    lambda: os.environ.get("VLLM_HPU_IDLE_PREFILL_BATCHING", "0").strip().lower() in ("1", "true", "on", "yes"),
    # Per-step token budget when idle prefill batching is active (integer, "0" = do not override).
    "VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET":
    lambda: os.environ.get("VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET", "0"),
    # Max distinct prefill requests per step when idle prefill batching is active ("0" = inherit).
    "VLLM_HPU_IDLE_MAX_PREFILLS_PER_STEP":
    lambda: os.environ.get("VLLM_HPU_IDLE_MAX_PREFILLS_PER_STEP", "0"),
    # Single-request prefill chunk cap when exactly 1 pending prefill exists and no active decodes
    # exist ("0" = inherit VLLM_HPU_PREFILL_CHUNK_CAP; multi-prefill steps still use CHUNK_CAP).
    "VLLM_HPU_IDLE_SINGLE_PREFILL_CHUNK_CAP":
    lambda: os.environ.get("VLLM_HPU_IDLE_SINGLE_PREFILL_CHUNK_CAP", "0"),

    # Qwen4 QSA long-context (>16K) prefill selection mode:
    # - "tilemax" (default, calibrated on Gaudi2 64K-256K: 1.44-1.64x faster, 9/9 3-NIAH,
    #   40% lower KL than Q_TILE=256/M_sel=640) pools indexer scores per query tile and attends
    #   to shared top-M_sel blocks with exact causal + local-tail masking on FP8 FusedSDPA.
    # - "exact" runs strict per-token Top-512 + Tile-Union (lossless bit-exact reference).
    "VLLM_QWEN4_QSA_PREFILL_MODE":
    lambda: os.environ.get("VLLM_QWEN4_QSA_PREFILL_MODE", "tilemax").strip().lower(),
    "VLLM_QWEN4_QSA_TILEMAX_QTILE":
    lambda: int(os.environ.get("VLLM_QWEN4_QSA_TILEMAX_QTILE", "128")),
    "VLLM_QWEN4_QSA_TILEMAX_MSEL":
    lambda: int(os.environ.get("VLLM_QWEN4_QSA_TILEMAX_MSEL", "768")),

    # Opt-in 2-level hierarchical QSA indexer (P3): maintains flat sub-block mean
    # summaries ("sub4_mean": 4x8 compressed groups = 1024 B/blk; "sub2_mean":
    # 2x16 = 512 B/blk) for coarse-to-fine long-context block screening.
    "VLLM_QWEN4_QSA_HIER_INDEX":
    lambda: os.environ.get("VLLM_QWEN4_QSA_HIER_INDEX", "0").strip().lower() in ("1", "true"),
    "VLLM_QWEN4_QSA_HIER_MODE":
    lambda: (
        m if (m := os.environ.get("VLLM_QWEN4_QSA_HIER_MODE", "sub2_mean").strip().lower())
        in ("sub4_mean", "sub2_mean") else "sub2_mean"
    ),
    "VLLM_QWEN4_QSA_HIER_CAND_BLKS":
    lambda: int(os.environ.get("VLLM_QWEN4_QSA_HIER_CAND_BLKS", "256")),
    "VLLM_QWEN4_QSA_HIER_MIN_BLKS":
    lambda: int(os.environ.get("VLLM_QWEN4_QSA_HIER_MIN_BLKS", "1024")),
    # Opt-in Phase 13 P4'-B1 Request-Shared Top-512 & Shared-V Nk=2048 MME SDPA
    # for speculative decode (V=2..4) when 2-level hierarchical QSA (>64K) and
    # Unified FP8 Main KV are active.
    "VLLM_QWEN4_QSA_SHARED_V_TOPK":
    lambda: os.environ.get("VLLM_QWEN4_QSA_SHARED_V_TOPK", "0").strip().lower() in ("1", "true"),

    # Transpose Qwen4 FP8 routed MoE weights in-place to [E, K, N] at load (0 extra HBM)
    # for 24-TPC outer-product SW_L0CS deduplicated decode kernels and trans_B=False prefill.
    "VLLM_QWEN4_MOE_TRANSPOSED":
    lambda: os.environ.get("VLLM_QWEN4_MOE_TRANSPOSED", "1").strip().lower() not in ("0", "false"),

    # Opt-in zero-sync 16-gram exact suffix draft override layered over Qwen4 built-in 1L MTP.
    # Default disabled ("0") per Gaudi2 silicon A/B gating: built-in 1L MTP already achieves ~99.5%
    # acceptance on verbatim copy-edit while eager HPU suffix overrides add per-step dispatch overhead.
    "VLLM_QWEN4_SUFFIX_DRAFT":
    lambda: os.environ.get("VLLM_QWEN4_SUFFIX_DRAFT", "0").strip().lower() in ("1", "true"),

    # Intel Gaudi2 Direct 3-Engine (5xEDMA || 2xMME || 24xTPC + 48 MiB SRAM + 2 MiB THP Host PMMU PLE)
    # backend for Qwen4-35B-A3B. Auto-enabled when `_vllm_qwen4_direct.so` is built; set to "0" to
    # fall back cleanly to the Stage 0 PyTorch/TPC-C path.
    "VLLM_QWEN4_DIRECT_ENGINE":
    lambda: os.environ.get("VLLM_QWEN4_DIRECT_ENGINE", "1").strip().lower() not in ("0", "false"),
    "VLLM_QWEN4_DIRECT_PREFILL":
    lambda: os.environ.get("VLLM_QWEN4_DIRECT_PREFILL", "1").strip().lower() not in ("0", "false"),
    # Phase 13 P2: Merge multiple co-scheduled Qwen4 Direct Prefill requests (including
    # continuation chunks and sparse-prefix-cache resumed requests) into one [bs, seq] batch.
    "VLLM_QWEN4_MULTI_PREFILL":
    lambda: os.environ.get("VLLM_QWEN4_MULTI_PREFILL", "1").strip().lower() not in ("0", "false"),
    # Phase 13 P2.3: Optional single-stage 48 MiB SRAM fused MoE (2x12MiB active-expert weight banks +
    # 2x2304-row aliased activation sub-slots; eliminates gu_bf16/act_fp8/y2_bf16 HBM traffic and saves
    # >1.16 GiB HBM scratch at T=32K). Defaults to "0" (2-stage 44 MiB Rolling-SRAM MoE, ~8.7-9.1 ms faster
    # per 8K chunk across 8K..256K); set to "1" as a lossless HBM scratch-saving option.
    "VLLM_QWEN4_MOE_SINGLE_STAGE":
    lambda: os.environ.get("VLLM_QWEN4_MOE_SINGLE_STAGE", "0").strip().lower() in ("1", "true"),
    # Phase 13 P2.2: Zero-drain submit_chain_async prefill chaining across layers (~581 -> 41 Host syncs/step).
    # Set to "0" to fall back to per-module synchronous execution.
    "VLLM_QWEN4_PREFILL_CHAIN":
    lambda: os.environ.get("VLLM_QWEN4_PREFILL_CHAIN", "1").strip().lower() not in ("0", "false"),
    # Optional 0-LUT 4-chunk associative parallel prefix scan for DirectSramGdnPrefill
    # (cuts T=8192 Phase 2 serial MME<->FENCE3<->TPC recurrence depth 4x from 64 -> 16 steps
    # and speeds up Phase 2 recurrence 2.11x in 10 TB/s SRAM with cos_out=0.99999997; defaults
    # to "0" per Gaudi2 silicon A/B gating because v10 3-slot streaming overlap hides 1-step
    # recurrence without the 2-level binary-tree precompute work, ~0.7 ms faster across 30L).
    "VLLM_QWEN4_GDN_SCAN4":
    lambda: os.environ.get("VLLM_QWEN4_GDN_SCAN4", "0").strip().lower() in ("1", "true"),

    # Opt-in 2 MiB THP (MADV_HUGEPAGE) for Qwen4 L2 Host RAM prefix slabs.
    # Defaults to "0" (MADV_NOHUGEPAGE + 4 KiB page touch) to prevent multi-second
    # synchronous kernel compaction stalls (compact_stall) under fragmented host
    # page cache when transparent_hugepage/defrag=madvise; set to "1" to restore
    # legacy MADV_HUGEPAGE allocation for comparison/fallback.
    "VLLM_QWEN4_PREFIX_L2_THP":
    lambda: os.environ.get("VLLM_QWEN4_PREFIX_L2_THP", "0").strip().lower() in ("1", "true", "on", "yes"),
}

# end-env-vars-definition


def parse_qwen4_qsa_hier_config() -> tuple[bool, str, int, int, int]:
    """Return ``(enabled, mode, hier_subs, cand_blks, min_blks)`` for Qwen4 QSA hierarchical indexing."""
    enabled = bool(environment_variables["VLLM_QWEN4_QSA_HIER_INDEX"]())
    mode = str(environment_variables["VLLM_QWEN4_QSA_HIER_MODE"]())
    hier_subs = 2 if mode == "sub2_mean" else 4
    raw_cand = int(environment_variables["VLLM_QWEN4_QSA_HIER_CAND_BLKS"]())
    cand_blks = max(64, min(512, ((raw_cand + 63) // 64) * 64))
    raw_min = int(environment_variables["VLLM_QWEN4_QSA_HIER_MIN_BLKS"]())
    min_blks = max(64, raw_min)
    return enabled, mode, hier_subs, cand_blks, min_blks


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(environment_variables.keys())
