#!/usr/bin/env bash
# Portable single-card Intel Gaudi2 launcher for Qwen/Qwen4-35B-A3B
# (27 Gaudi2 TPC-C Kernels including 2 TB/s transposed [E,K,N] outer-product SW_L0CS
#  deduplicated FP8 decode MoE (plan256/w13_trans/w2_trans/sum_k),
#  0-LUT 76 KiB VLM pre-shuffled native-BF16 GDN recurrence+RMSNorm,
#  fused 3-query QSA decode indexer, 24-core vocab Top-K sampler,
#  calibrated tilemax (q_tile=128, m_sel=768) & lossless exact QSA long-context prefill,
#  Zero-Sync Sort-Pigeonhole 3D FP8 Prefill MoE up to T=16384 +
#  Incremental Paged FP8 KV Shadow (<=512K, ~5 GiB, lossless BF16 persistent KV >= 1M) +
#  Dual-Precision Scalar-FP8 Prefill Projections + Decode-Priority Concurrent Chunked Prefill +
#  Fast MTP Prefill + Fused Single-Graph K=2/K=3 MTP Draft + Fixed-Capacity Async Spec Decode Prep +
#  Per-Shape Compiled Non-Greedy Top-K Rejection Sampler + On-Device HBM FP8 PLE + Native 1M Context).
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

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen4-35B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen4-35B-A3B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
ALLOWED_ORIGINS="${ALLOWED_ORIGINS:-[\"*\"]}"
ALLOWED_METHODS="${ALLOWED_METHODS:-[\"*\"]}"
ALLOWED_HEADERS="${ALLOWED_HEADERS:-[\"*\"]}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-12}"
# Reserve +128 decode-token headroom above the 8192 prefill chunk cap (65*128=8320) so mixed
# decode+prefill steps under MTP=2 (<=36 decode tokens at MAX_NUM_SEQS=12) always schedule full
# 8192-token prefill chunks instead of truncating to 8064 and spawning extra tail chunks.
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8320}"
VLLM_HPU_PREFILL_CHUNK_CAP="${VLLM_HPU_PREFILL_CHUNK_CAP:-8192}"
# Prevent tiny leftover-budget head slivers (e.g. 15 tokens after an 8177-token prompt) from
# burning a full extra 40-layer hybrid prefill pass under high concurrency (Conc=2..8).
VLLM_HPU_MIN_PREFILL_CHUNK="${VLLM_HPU_MIN_PREFILL_CHUNK:-2048}"
# Hybrid models run each prefill as a separate pass; cap at 1 prefill per step to eliminate
# double-prefill stalls and 2x TTFT spikes when two prompts share a token budget.
VLLM_HPU_MAX_PREFILLS_PER_STEP="${VLLM_HPU_MAX_PREFILLS_PER_STEP:-1}"
# Amortize hybrid prefill chunks over (N - 1) consecutive decode steps whenever active decodes
# coexist with pending prefills (stays active at C>=3; continuation remainders scale proportionally;
# 0=off, -1=strict decode-first).
VLLM_HPU_PREFILL_SCHEDULE_INTERVAL="${VLLM_HPU_PREFILL_SCHEDULE_INTERVAL:-48}"
# Align partial prefill chunks on mixed decode+prefill steps to 128 tokens (GDN tc=128 / QSA block_size=128).
VLLM_HPU_PREFILL_CHUNK_ALIGN="${VLLM_HPU_PREFILL_CHUNK_ALIGN:-128}"
LONG_PREFILL_TOKEN_THRESHOLD="${LONG_PREFILL_TOKEN_THRESHOLD:-0}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.88}"
VLLM_GRAPH_RESERVED_MEM="${VLLM_GRAPH_RESERVED_MEM:-0.05}"
MTP_TOKENS="${MTP_TOKENS:-2}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
# Default to compact GDN (prefix caching off) above 256K so 1M native context fits in 96 GiB HBM
# alongside FP8 PLE in HBM + 1L MTP. Set ENABLE_PREFIX_CACHING=1 explicitly for <=256K multi-turn caching.
if [[ -z "${ENABLE_PREFIX_CACHING+x}" ]]; then
  if (( MAX_MODEL_LEN > 262144 )); then
    ENABLE_PREFIX_CACHING=0
  else
    ENABLE_PREFIX_CACHING=1
  fi
fi
CACHE_BASE="${CACHE_BASE:-${HOME}/.cache/vllm-gaudi-qwen4}"
RECIPE_CACHE_MB="${RECIPE_CACHE_MB:-4096}"
VLLM_SKIP_WARMUP="${VLLM_SKIP_WARMUP:-true}"
DISABLE_ACCESS_LOG_FOR_ENDPOINTS="${DISABLE_ACCESS_LOG_FOR_ENDPOINTS:-/health,/metrics}"

mkdir -p "${CACHE_BASE}/vllm" "${CACHE_BASE}/recipes"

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
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${CACHE_BASE}/vllm}"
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
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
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
