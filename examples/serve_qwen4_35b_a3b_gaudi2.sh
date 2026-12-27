#!/usr/bin/env bash
# Portable single-card Intel Gaudi2 launcher for Qwen/Qwen4-35B-A3B
# (Direct 3-Engine 5xEDMA || 2xMME || 24xTPC + 48 MiB SRAM + 2 MiB THP Host PMMU PLE +
#  Double-Buffered Async Pipelined Direct Decode with Zero-Sync Greedy & Top-K/Top-P
#  Stochastic Rejection + Official 1L MTP K=2 + Direct Streaming Prefill up to 512K+ +
#  27 Stage 0 fallback TPC-C kernels + Unified Paged FP8 KV with Path-1 Lossless BF16
#  Active-Tail Ring & Direct-Native FP8 Weights + Native 1M Context).
#
# Convert checkpoint once before serving with Selective FP8 + HBM FP8 PLE (native 1M context):
#   python examples/convert_qwen4_gaudi2_fp8.py \
#     --input-dir /path/to/Qwen4-35B-A3B \
#     --output-dir /path/to/Qwen4-35B-A3B-Gaudi2-FP8 \
#     --scheme moe_lmhead \
#     --quantize-ple
#
# Override defaults via environment variables before running, e.g.:
#   MODEL_PATH=/path/to/Qwen4-35B-A3B-Gaudi2-FP8 MAX_MODEL_LEN=1048576 MTP_TOKENS=2 \
#     ./examples/serve_qwen4_35b_a3b_gaudi2.sh
#   MTP_TOKENS=0  # Disable MTP for maximum KV capacity & high-batch concurrency
#   MTP_TOKENS=1  # High-batch speculative sweet spot
#   MTP_TOKENS=2  # Default: peak single-user & concurrent latency across 8K-262K
set -euo pipefail

# On bare-metal single-card launches (world_size=1), Habana HCCL skips HABANA_VISIBLE_MODULES;
# auto-mirror a single numeric module ID to HLS_MODULE_ID unless already explicitly set.
if [[ -z "${HLS_MODULE_ID:-}" && "${HABANA_VISIBLE_MODULES:-}" =~ ^[0-9]+$ ]]; then
    export HLS_MODULE_ID="${HABANA_VISIBLE_MODULES}"
fi

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen4-35B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen4-35B-A3B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
ALLOWED_ORIGINS="${ALLOWED_ORIGINS:-[\"*\"]}"
ALLOWED_METHODS="${ALLOWED_METHODS:-[\"*\"]}"
ALLOWED_HEADERS="${ALLOWED_HEADERS:-[\"*\"]}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-12}"
# Phase 13 P2: Decode-aware dynamic idle prefill batching.
# When no active decodes exist, expand per-step prefill budget to 16384 (1x16K for C=1,
# 2x8K or 4x4K for C>=2 on single-card Gaudi2) with lockstep least-computed-first fairness.
# As soon as any active decode exists, immediately revert to active-decode P1 limits
# (budget=8320, max_prefills=1, chunk_cap=8192, interval=4).
# Set VLLM_HPU_IDLE_PREFILL_BATCHING=0 to revert 100% to pure P1 scheduling (8320 / 1 / 8192).
VLLM_HPU_IDLE_PREFILL_BATCHING="${VLLM_HPU_IDLE_PREFILL_BATCHING:-1}"
VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET="${VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET:-16384}"
VLLM_HPU_IDLE_MAX_PREFILLS_PER_STEP="${VLLM_HPU_IDLE_MAX_PREFILLS_PER_STEP:-4}"
VLLM_HPU_IDLE_SINGLE_PREFILL_CHUNK_CAP="${VLLM_HPU_IDLE_SINGLE_PREFILL_CHUNK_CAP:-16384}"
if [[ -z "${MAX_NUM_BATCHED_TOKENS:-}" ]]; then
  if [[ "${VLLM_HPU_IDLE_PREFILL_BATCHING}" != "0" && "${VLLM_HPU_IDLE_PREFILL_BATCHING}" != "false" ]]; then
    MAX_NUM_BATCHED_TOKENS="${VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET:-16384}"
  else
    # Reserve +128 decode-token headroom above the 8192 prefill chunk cap (65*128=8320) so mixed
    # decode+prefill steps under MTP=2 (<=36 decode tokens at MAX_NUM_SEQS=12) always schedule full
    # 8192-token prefill chunks instead of truncating to 8064 and spawning extra tail chunks.
    MAX_NUM_BATCHED_TOKENS="8320"
  fi
fi
VLLM_HPU_PREFILL_CHUNK_CAP="${VLLM_HPU_PREFILL_CHUNK_CAP:-8192}"
# Prevent tiny leftover-budget head slivers (e.g. 15 tokens after an 8177-token prompt) from
# burning a full extra 40-layer hybrid prefill pass under high concurrency (Conc=2..8).
VLLM_HPU_MIN_PREFILL_CHUNK="${VLLM_HPU_MIN_PREFILL_CHUNK:-2048}"
# Hybrid models run each prefill as a separate pass; cap at 1 prefill per step to eliminate
# double-prefill stalls and 2x TTFT spikes when two prompts share a token budget.
VLLM_HPU_MAX_PREFILLS_PER_STEP="${VLLM_HPU_MAX_PREFILLS_PER_STEP:-1}"
# Amortize hybrid prefill chunks over (N - 1) consecutive decode steps whenever active decodes
# coexist with pending prefills (stays active at C>=3; continuation remainders scale proportionally;
# 0=off, -1=strict decode-first). Calibrated to 4 for Direct 3-Engine (~350 ms per 8K chunk) so
# concurrent C=2/C=4 long-context prefill reaches ~20-22K tok/s with maximal decode overlap while
# still streaming 3 decode steps (~6-7 tokens, ~17 tok/s) between chunks.
VLLM_HPU_PREFILL_SCHEDULE_INTERVAL="${VLLM_HPU_PREFILL_SCHEDULE_INTERVAL:-4}"
# Align partial prefill chunks on mixed decode+prefill steps to 128 tokens (GDN tc=128 / QSA block_size=128).
VLLM_HPU_PREFILL_CHUNK_ALIGN="${VLLM_HPU_PREFILL_CHUNK_ALIGN:-128}"
LONG_PREFILL_TOKEN_THRESHOLD="${LONG_PREFILL_TOKEN_THRESHOLD:-0}"
export VLLM_QWEN4_DIRECT_ENGINE="${VLLM_QWEN4_DIRECT_ENGINE:-1}"
export VLLM_QWEN4_DIRECT_PREFILL="${VLLM_QWEN4_DIRECT_PREFILL:-1}"
export VLLM_QWEN4_MULTI_PREFILL="${VLLM_QWEN4_MULTI_PREFILL:-1}"
export VLLM_QWEN4_MOE_SINGLE_STAGE="${VLLM_QWEN4_MOE_SINGLE_STAGE:-0}"
export VLLM_QWEN4_PREFILL_CHAIN="${VLLM_QWEN4_PREFILL_CHAIN:-1}"
export VLLM_QWEN4_GDN_SCAN4="${VLLM_QWEN4_GDN_SCAN4:-0}"
# Phase 13 P3-A: 2-level sub-block mean QSA Decode Indexer (>64K; 0=100% 1-level fallback).
export VLLM_QWEN4_QSA_HIER_INDEX="${VLLM_QWEN4_QSA_HIER_INDEX:-1}"
export VLLM_QWEN4_QSA_HIER_MODE="${VLLM_QWEN4_QSA_HIER_MODE:-sub2_mean}"
export VLLM_QWEN4_QSA_HIER_CAND_BLKS="${VLLM_QWEN4_QSA_HIER_CAND_BLKS:-256}"
export VLLM_QWEN4_QSA_HIER_MIN_BLKS="${VLLM_QWEN4_QSA_HIER_MIN_BLKS:-1024}"
# Phase 13 P4'-B1: Request-Shared Top-512 & Shared-V Nk=2048 MME SDPA (>64K, V>1, FP8 KV; 0=per-token).
export VLLM_QWEN4_QSA_SHARED_V_TOPK="${VLLM_QWEN4_QSA_SHARED_V_TOPK:-1}"
# Phase 13 P4'-A/C1: Bit-exact fused FP8 MoE w13+w2 (cnt<=3 LPT) & fused lm_head epilogue-argmax (0=fallback).
export VLLM_QWEN4_FUSED_MOE_W13_W2="${VLLM_QWEN4_FUSED_MOE_W13_W2:-1}"
export VLLM_QWEN4_FUSED_MOE_MAX_CNT="${VLLM_QWEN4_FUSED_MOE_MAX_CNT:-3}"
export VLLM_QWEN4_FUSED_LM_ARGMAX="${VLLM_QWEN4_FUSED_LM_ARGMAX:-1}"
export VLLM_QWEN4_UNIFIED_FP8_KV="${VLLM_QWEN4_UNIFIED_FP8_KV:-1}"
export VLLM_QWEN4_DIRECT_NATIVE_WEIGHTS="${VLLM_QWEN4_DIRECT_NATIVE_WEIGHTS:-1}"
# Phase 13 P1: Configurable L1 HBM + L2 Host RAM Sparse-Checkpoint Prefix Cache
# (L3 NVMe SSD cold tier is deferred / TODO).
# VLLM_QWEN4_PREFIX_RAM_LIMIT accepts a percentage/ratio of available Host RAM (default: 50%)
# or an explicit absolute capacity (e.g. 48G, 32768M, 48), or 0 to disable L2.
export VLLM_QWEN4_PREFIX_CACHE="${VLLM_QWEN4_PREFIX_CACHE:-1}"
export VLLM_QWEN4_PREFIX_CKPT_STRIDE="${VLLM_QWEN4_PREFIX_CKPT_STRIDE:-32768}"
export VLLM_QWEN4_PREFIX_L1_CKPTS="${VLLM_QWEN4_PREFIX_L1_CKPTS:-16}"
export VLLM_QWEN4_PREFIX_RAM_LIMIT="${VLLM_QWEN4_PREFIX_RAM_LIMIT:-50%}"
# Default MADV_NOHUGEPAGE (0) for L2 Host RAM slabs to avoid multi-second kernel compaction
# stalls under host transparent_hugepage/defrag=madvise; set 1 to opt back into 2 MiB THP.
export VLLM_QWEN4_PREFIX_L2_THP="${VLLM_QWEN4_PREFIX_L2_THP:-0}"
# TODO(Phase13-P1-L3): NVMe SSD L3 cold tier deferred; placeholders reserved.
export VLLM_QWEN4_PREFIX_SSD_GB="${VLLM_QWEN4_PREFIX_SSD_GB:-0}"
export VLLM_QWEN4_PREFIX_SSD_DIR="${VLLM_QWEN4_PREFIX_SSD_DIR:-}"
# In Direct-Native + Unified FP8 mode, all FP8 weights & recipe workspaces are pre-allocated
# before free_hpu_memory is queried and Direct prefill/decode use static pre-reserved scratch;
# 0.94 of free_hpu_memory (~58.5 GiB) still leaves ~4.6-5.0 GiB free HBM safety headroom for
# multimodal Vision Tower bursts & Synapse/HCCL while lifting single-card KV capacity to ~4.5M+ tokens.
if [[ -z "${GPU_MEMORY_UTILIZATION:-}" ]]; then
  if [[ "${VLLM_QWEN4_DIRECT_ENGINE}" != "0" && "${VLLM_QWEN4_DIRECT_PREFILL}" != "0" && "${VLLM_QWEN4_UNIFIED_FP8_KV}" != "0" && "${VLLM_QWEN4_DIRECT_NATIVE_WEIGHTS}" != "0" ]]; then
    GPU_MEMORY_UTILIZATION="0.94"
  else
    GPU_MEMORY_UTILIZATION="0.88"
  fi
fi
VLLM_GRAPH_RESERVED_MEM="${VLLM_GRAPH_RESERVED_MEM:-0.02}"
MTP_TOKENS="${MTP_TOKENS:-2}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
# Default to compact GDN (--no-enable-prefix-caching) whenever Qwen4 Sparse-Checkpoint Prefix
# Cache (L1 HBM + L2 Host RAM) is enabled or MAX_MODEL_LEN > 256K, keeping full 4.35M-token KV
# capacity alongside FP8 PLE + 1L MTP. Set ENABLE_PREFIX_CACHING=1 explicitly to force upstream APC.
if [[ -z "${ENABLE_PREFIX_CACHING+x}" ]]; then
  if [[ "${VLLM_QWEN4_PREFIX_CACHE}" != "0" && "${VLLM_QWEN4_PREFIX_CACHE}" != "false" && "${VLLM_QWEN4_DIRECT_ENGINE}" != "0" && "${VLLM_QWEN4_UNIFIED_FP8_KV}" != "0" ]]; then
    ENABLE_PREFIX_CACHING=0
  elif (( MAX_MODEL_LEN > 262144 )); then
    ENABLE_PREFIX_CACHING=0
  else
    ENABLE_PREFIX_CACHING=1
  fi
fi
CACHE_BASE="${CACHE_BASE:-${HOME}/.cache/vllm-gaudi-qwen4}"
RECIPE_CACHE_MB="${RECIPE_CACHE_MB:-4096}"
VLLM_SKIP_WARMUP="${VLLM_SKIP_WARMUP:-true}"
DISABLE_ACCESS_LOG_FOR_ENDPOINTS="${DISABLE_ACCESS_LOG_FOR_ENDPOINTS:-/health,/metrics}"

mkdir -p "${CACHE_BASE}/vllm" "${CACHE_BASE}/recipes" "${CACHE_BASE}/mme_descs"

# Required Gaudi2 runtime & Qwen4 optimization environment variables.
export PT_HPU_LAZY_MODE=0
export PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE=0
# Use blocking condition_variable AccThreadPool instead of default v0 busy-spin loop (avoids 100% idle CPU core).
export PT_HPU_ACC_THREAD_VERSION="${PT_HPU_ACC_THREAD_VERSION:-1}"
export PT_HPU_RECIPE_CACHE_CONFIG="${PT_HPU_RECIPE_CACHE_CONFIG:-${CACHE_BASE}/recipes,false,${RECIPE_CACHE_MB},false}"
export GC_KERNEL_PATH="${GC_KERNEL_PATH:-/usr/lib/habanalabs/libtpc_kernels.so}"
# Use single-file delegating TPC-C bundle when built (keeps GC_KERNEL_PATH a single
# regular file so PT_HPU_RECIPE_CACHE_CONFIG persistent disk caching works cleanly).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TPC_BUILD_DIR="${VLLM_QWEN4_TPC_BUILD_DIR:-${SCRIPT_DIR}/../build/hpu}"
TPC_BUNDLE_LIB="${TPC_BUILD_DIR}/libvllm_qwen4_tpc_bundle.so"
TPC_KERNEL_LIB="${TPC_BUILD_DIR}/libvllm_qwen4_tpc.so"
if [[ "${VLLM_QWEN4_DISABLE_TPC:-0}" != "1" ]]; then
  if [[ -f "${TPC_BUNDLE_LIB}" ]]; then
    export GC_KERNEL_PATH="${TPC_BUNDLE_LIB}"
  elif [[ -f "${TPC_KERNEL_LIB}" && ":${GC_KERNEL_PATH}:" != *":${TPC_KERNEL_LIB}:"* ]]; then
    export GC_KERNEL_PATH="${GC_KERNEL_PATH}:${TPC_KERNEL_LIB}"
  fi
fi
DIRECT_SO="${VLLM_QWEN4_DIRECT_SO:-${TPC_BUILD_DIR}/_vllm_qwen4_direct.so}"
DIRECT_SCAL_CFG="${SCRIPT_DIR}/../vllm_gaudi/ops/hpu_direct/scal_vllm_direct.json"
if [[ "${VLLM_QWEN4_DIRECT_ENGINE}" != "0" && "${VLLM_QWEN4_DIRECT_ENGINE}" != "false" && -f "${DIRECT_SO}" && -f "${DIRECT_SCAL_CFG}" ]]; then
  export SCAL_CFG_FILE_PATH="${SCAL_CFG_FILE_PATH:-${DIRECT_SCAL_CFG}}"
  export SCAL_CONFIG_FILE_PATH="${SCAL_CONFIG_FILE_PATH:-${SCAL_CFG_FILE_PATH}}"
fi
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${CACHE_BASE}/vllm}"
export VLLM_QWEN4_MME_DESC_CACHE="${VLLM_QWEN4_MME_DESC_CACHE:-${CACHE_BASE}/mme_descs}"
export VLLM_QWEN4_PLE_MODE="${VLLM_QWEN4_PLE_MODE:-auto}"
export VLLM_QWEN4_MOE_TRANSPOSED="${VLLM_QWEN4_MOE_TRANSPOSED:-1}"
export VLLM_QWEN4_QSA_PREFILL_MODE="${VLLM_QWEN4_QSA_PREFILL_MODE:-tilemax}"
export VLLM_QWEN4_QSA_TILEMAX_QTILE="${VLLM_QWEN4_QSA_TILEMAX_QTILE:-128}"
export VLLM_QWEN4_QSA_TILEMAX_MSEL="${VLLM_QWEN4_QSA_TILEMAX_MSEL:-768}"
export VLLM_QWEN4_SUFFIX_DRAFT="${VLLM_QWEN4_SUFFIX_DRAFT:-0}"
export VLLM_GRAPH_RESERVED_MEM
export VLLM_GDN_COMPUTE_FP32="${VLLM_GDN_COMPUTE_FP32:-1}"
export VLLM_HPU_FSDPA_Q_TILE_ENABLE="${VLLM_HPU_FSDPA_Q_TILE_ENABLE:-1}"
export VLLM_HPU_BF16_MOE_GATHER="${VLLM_HPU_BF16_MOE_GATHER:-1}"
export VLLM_HPU_DROP_WEIGHT_PAGE_CACHE="${VLLM_HPU_DROP_WEIGHT_PAGE_CACHE:-1}"
export VLLM_HPU_MIN_PREFILL_CHUNK
export VLLM_HPU_MAX_PREFILLS_PER_STEP
export VLLM_HPU_PREFILL_SCHEDULE_INTERVAL
export VLLM_HPU_PREFILL_CHUNK_ALIGN
export VLLM_HPU_PREFILL_CHUNK_CAP
export VLLM_HPU_IDLE_PREFILL_BATCHING
export VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET
export VLLM_HPU_IDLE_MAX_PREFILLS_PER_STEP
export VLLM_HPU_IDLE_SINGLE_PREFILL_CHUNK_CAP
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export VLLM_SKIP_WARMUP

EXTRA_ARGS=()
if [[ "${LANGUAGE_MODEL_ONLY}" == "1" || "${LANGUAGE_MODEL_ONLY}" == "true" ]]; then
  EXTRA_ARGS+=(--language-model-only)
fi
if [[ "${ENABLE_PREFIX_CACHING}" == "1" || "${ENABLE_PREFIX_CACHING}" == "true" ]]; then
  EXTRA_ARGS+=(--enable-prefix-caching)
else
  EXTRA_ARGS+=(--no-enable-prefix-caching)
fi
if [[ "${MTP_TOKENS}" =~ ^[1-9][0-9]*$ ]]; then
  EXTRA_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}")
fi
if [[ "${LONG_PREFILL_TOKEN_THRESHOLD}" =~ ^[1-9][0-9]*$ ]]; then
  EXTRA_ARGS+=(--long-prefill-token-threshold "${LONG_PREFILL_TOKEN_THRESHOLD}")
fi
if [[ -n "${DISABLE_ACCESS_LOG_FOR_ENDPOINTS}" ]]; then
  EXTRA_ARGS+=(--disable-access-log-for-endpoints "${DISABLE_ACCESS_LOG_FOR_ENDPOINTS}")
fi

# Avoid Python treating a bare `vllm/` repo checkout in $PWD as an implicit
# namespace package shadowing an editable `vllm` install in spawned subprocesses.
if [[ -d "${PWD}/vllm" && ! -f "${PWD}/vllm/__init__.py" ]]; then
  if [[ -e "${MODEL_PATH}" && "${MODEL_PATH}" != /* ]]; then
    MODEL_PATH="$(cd "${MODEL_PATH}" 2>/dev/null && pwd -P || printf '%s' "${MODEL_PATH}")"
  fi
  cd "${SCRIPT_DIR}/.."
fi

# Ignore SIGPIPE so disconnected SSE clients never terminate the server process.
trap '' PIPE

exec vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --allowed-origins "${ALLOWED_ORIGINS}" \
  --allowed-methods "${ALLOWED_METHODS}" \
  --allowed-headers "${ALLOWED_HEADERS}" \
  --dtype bfloat16 \
  --trust-remote-code \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  "${EXTRA_ARGS[@]}" \
  "$@"
