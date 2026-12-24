# SPDX-License-Identifier: Apache-2.0
"""Configuration and Host RAM budget resolver for Qwen4 Sparse-Checkpoint Prefix Cache (Phase 13 P1).

Supports:
  - L1 HBM hot tier: dynamic BlockPool-backed KV blocks (zero rigid HBM reservation)
    + compact HBM recurrent-state checkpoint pool (`VLLM_QWEN4_PREFIX_L1_CKPTS`, default 16).
  - L2 Host RAM warm tier: double-buffered pinned SCAL PDMA + lazy slab storage,
    configured via `VLLM_QWEN4_PREFIX_RAM_LIMIT` as either:
      * A percentage / ratio of currently available Host RAM (e.g. ``50%`` or ``0.5``; default ``50%``), OR
      * An explicit absolute capacity (e.g. ``48G``, ``48GiB``, ``32768M``, ``1073741824B``, or plain GiB ``48``), OR
      * ``0`` / ``off`` / ``false`` to disable L2.
    Backward-compatible alias: ``VLLM_QWEN4_PREFIX_RAM_GB``.
  - L3 NVMe SSD cold tier: TODO(Phase13-P1-L3) — deferred for now; env placeholders reserved.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vllm_gaudi.extension.logger import logger as init_logger

logger = init_logger()

QWEN4_SPARSE_PREFIX_CONNECTOR_NAME = "Qwen4SparsePrefixConnector"
QWEN4_SPARSE_PREFIX_CONNECTOR_MODULE = "vllm_gaudi.v1.kv_offload.qwen4_prefix_connector"

_DEFAULT_RAM_LIMIT_SPEC = "50%"
_DEFAULT_CKPT_STRIDE = 32768
_DEFAULT_MIN_PREFIX_TOKENS = 256
_DEFAULT_L1_CKPTS = 16
_DEFAULT_MSG_BOUNDARY_ENABLED = True
_DEFAULT_TAIL_SUBSTRIDE = 0
_DEFAULT_TAIL_WINDOW = 8192
_DEFAULT_MIN_HOST_HEADROOM_BYTES = 2 * (1024**3)  # Keep >= 2 GiB free for OS/Python/runtime

_DISABLE_TOKENS = frozenset({"0", "off", "false", "no", "none", "disable", "disabled"})
_ABS_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")
_UNIT_MULTIPLIERS: dict[str, int] = {
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
    "tib": 1024**4,
}


@dataclass(frozen=True)
class ParsedRamBudget:
    raw_spec: str
    mode: str  # "disabled" | "percent" | "ratio" | "absolute"
    requested_bytes: int
    effective_bytes: int
    available_bytes: int
    clamped: bool
    ratio: float | None = None


@dataclass(frozen=True)
class Qwen4PrefixCacheConfig:
    enabled: bool = True
    ckpt_stride: int = _DEFAULT_CKPT_STRIDE
    min_prefix_tokens: int = _DEFAULT_MIN_PREFIX_TOKENS
    l1_ckpts: int = _DEFAULT_L1_CKPTS
    ram_limit_spec: str = _DEFAULT_RAM_LIMIT_SPEC
    ram_legacy_gb_spec: str | None = None
    # TODO(Phase13-P1-L3): L3 NVMe O_DIRECT cold tier is deferred and marked TODO.
    # Keep these config fields as clean extension hooks for future L3 integration.
    ssd_gb_todo: float = 0.0
    ssd_dir_todo: str = ""
    hbm_stage_mb: int = 16
    msg_boundary_enabled: bool = _DEFAULT_MSG_BOUNDARY_ENABLED
    tail_substride: int = _DEFAULT_TAIL_SUBSTRIDE
    tail_window: int = _DEFAULT_TAIL_WINDOW


def _read_cgroup_available_memory_bytes() -> int | None:
    """Return remaining cgroup memory headroom in bytes if running under a capped cgroup."""
    # cgroup v2
    try:
        max_path = Path("/sys/fs/cgroup/memory.max")
        cur_path = Path("/sys/fs/cgroup/memory.current")
        if max_path.is_file() and cur_path.is_file():
            raw_max = max_path.read_text().strip()
            if raw_max.isdigit():
                limit = int(raw_max)
                current = int(cur_path.read_text().strip())
                # Also credit inactive_file if present in memory.stat (reclaimable page cache)
                reclaimable = 0
                stat_path = Path("/sys/fs/cgroup/memory.stat")
                if stat_path.is_file():
                    for line in stat_path.read_text().splitlines():
                        parts = line.split()
                        if len(parts) == 2 and parts[0] == "inactive_file" and parts[1].isdigit():
                            reclaimable = int(parts[1])
                            break
                if limit > 0 and limit < (1 << 60):
                    return max(0, limit - max(0, current - reclaimable))
    except Exception:
        pass

    # cgroup v1
    try:
        lim_path = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        use_path = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
        if lim_path.is_file() and use_path.is_file():
            limit = int(lim_path.read_text().strip())
            usage = int(use_path.read_text().strip())
            if 0 < limit < (1 << 60):
                return max(0, limit - usage)
    except Exception:
        pass
    return None


def get_host_available_memory_bytes() -> int:
    """Query currently available Host RAM in bytes (cgroup-aware on Linux)."""
    avail: int | None = None

    # 1. Linux /proc/meminfo MemAvailable (most accurate, accounts for reclaimable caches).
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            mem_avail_kb: int | None = None
            mem_free_kb: int | None = None
            for line in meminfo.read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        mem_avail_kb = int(parts[1])
                        break
                elif line.startswith("MemFree:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        mem_free_kb = int(parts[1])
            kb = mem_avail_kb if mem_avail_kb is not None else mem_free_kb
            if kb is not None:
                avail = kb * 1024
        except Exception:
            avail = None

    # 2. Fallback: psutil (works on macOS / non-Linux test hosts).
    if avail is None:
        try:
            import psutil  # type: ignore

            avail = int(psutil.virtual_memory().available)
        except Exception:
            avail = None

    # 3. Fallback: POSIX sysconf.
    if avail is None:
        try:
            pages = int(os.sysconf("SC_AVPHYS_PAGES"))
            page_sz = int(os.sysconf("SC_PAGE_SIZE"))
            if pages > 0 and page_sz > 0:
                avail = pages * page_sz
        except Exception:
            avail = 0

    avail = max(0, int(avail or 0))
    cg_avail = _read_cgroup_available_memory_bytes()
    if cg_avail is not None:
        avail = min(avail, cg_avail)
    return avail


def parse_ram_limit_bytes(
    spec: str | None,
    available_bytes: int,
    *,
    legacy_gb_spec: str | None = None,
    min_free_headroom_bytes: int = _DEFAULT_MIN_HOST_HEADROOM_BYTES,
) -> ParsedRamBudget:
    """Resolve L2 Host RAM prefix-cache budget from absolute size or available-memory ratio.

    Supported formats for ``spec`` (``VLLM_QWEN4_PREFIX_RAM_LIMIT``):
      - ``None`` / ``""``: falls back to ``legacy_gb_spec`` (``VLLM_QWEN4_PREFIX_RAM_GB``) if set,
        otherwise defaults to ``"50%"`` of ``available_bytes``.
      - ``"0"``, ``"0%"``, ``"0G"``, ``"off"``, ``"false"``, ``"none"``: disables L2 (0 bytes).
      - ``"<N>%"`` (e.g. ``"50%"``, ``"37.5%"``): percentage of ``available_bytes`` (0..100%).
      - ``"0.<N>"`` or ``"1.0"`` (plain float in ``(0, 1]``): fraction of ``available_bytes``.
      - ``"<N><unit>"`` (``B``, ``K/KB/KiB``, ``M/MB/MiB``, ``G/GB/GiB``, ``T/TB/TiB``):
        explicit absolute byte limit (binary IEC multiples).
      - ``"<N>"`` (plain number ``> 1``): explicit absolute size in GiB (e.g. ``"48"`` -> 48 GiB).
    """
    avail = max(0, int(available_bytes))
    headroom = max(0, int(min_free_headroom_bytes))
    max_safe = max(0, avail - headroom) if avail > headroom else 0

    raw = (spec or "").strip()
    from_legacy = False
    if not raw and legacy_gb_spec is not None and legacy_gb_spec.strip():
        raw = legacy_gb_spec.strip()
        from_legacy = True
    if not raw:
        raw = _DEFAULT_RAM_LIMIT_SPEC

    low = raw.lower().strip()
    if low in _DISABLE_TOKENS:
        return ParsedRamBudget(
            raw_spec=raw,
            mode="disabled",
            requested_bytes=0,
            effective_bytes=0,
            available_bytes=avail,
            clamped=False,
            ratio=0.0,
        )

    # 1. Percentage of available memory (e.g. "50%", "35.5%").
    if low.endswith("%"):
        num_str = low[:-1].strip()
        try:
            pct = float(num_str)
        except ValueError as exc:
            raise ValueError(f"Invalid VLLM_QWEN4_PREFIX_RAM_LIMIT percentage: {raw!r}") from exc
        if pct < 0.0 or pct > 100.0:
            raise ValueError(
                f"VLLM_QWEN4_PREFIX_RAM_LIMIT percentage must be within [0%, 100%], got {raw!r}"
            )
        if pct == 0.0:
            return ParsedRamBudget(raw, "disabled", 0, 0, avail, False, 0.0)
        ratio = pct / 100.0
        req_bytes = int(avail * ratio)
        eff_bytes = min(req_bytes, max_safe)
        return ParsedRamBudget(
            raw_spec=raw,
            mode="percent",
            requested_bytes=req_bytes,
            effective_bytes=max(0, eff_bytes),
            available_bytes=avail,
            clamped=(eff_bytes < req_bytes),
            ratio=ratio,
        )

    # 2. Match numeric value + optional unit.
    m = _ABS_SIZE_RE.match(raw)
    if not m:
        raise ValueError(
            f"Invalid VLLM_QWEN4_PREFIX_RAM_LIMIT value {raw!r}. Expected a percentage "
            "(e.g. '50%'), ratio in (0, 1] (e.g. '0.5'), absolute size (e.g. '48G', '32768M'), "
            "plain GiB number (e.g. '48'), or '0' to disable."
        )
    val = float(m.group(1))
    unit = m.group(2).lower()
    if val < 0.0:
        raise ValueError(f"VLLM_QWEN4_PREFIX_RAM_LIMIT must be non-negative, got {raw!r}")
    if val == 0.0:
        return ParsedRamBudget(raw, "disabled", 0, 0, avail, False, 0.0)

    if not unit:
        # Legacy VLLM_QWEN4_PREFIX_RAM_GB is always GiB (even for values like 0.5 GiB).
        if from_legacy:
            req_bytes = int(val * (1024**3))
            mode = "absolute"
            ratio_out: float | None = None
        elif val <= 1.0:
            # Plain number in (0, 1] -> fraction of available Host RAM.
            req_bytes = int(avail * val)
            mode = "ratio"
            ratio_out = val
        else:
            # Plain number > 1 -> absolute GiB.
            req_bytes = int(val * (1024**3))
            mode = "absolute"
            ratio_out = None
    else:
        mult = _UNIT_MULTIPLIERS.get(unit)
        if mult is None:
            raise ValueError(
                f"Unknown memory unit {unit!r} in VLLM_QWEN4_PREFIX_RAM_LIMIT={raw!r}. "
                "Supported units: B, K/KB/KiB, M/MB/MiB, G/GB/GiB, T/TB/TiB, or %."
            )
        req_bytes = int(val * mult)
        mode = "absolute"
        ratio_out = None

    eff_bytes = min(req_bytes, max_safe)
    return ParsedRamBudget(
        raw_spec=raw,
        mode=mode,
        requested_bytes=req_bytes,
        effective_bytes=max(0, eff_bytes),
        available_bytes=avail,
        clamped=(eff_bytes < req_bytes),
        ratio=ratio_out,
    )


def load_qwen4_prefix_config_from_env() -> Qwen4PrefixCacheConfig:
    raw_en = os.environ.get("VLLM_QWEN4_PREFIX_CACHE", "1").strip().lower()
    enabled = raw_en not in ("0", "false", "off", "no")

    raw_stride = os.environ.get("VLLM_QWEN4_PREFIX_CKPT_STRIDE", str(_DEFAULT_CKPT_STRIDE)).strip()
    try:
        stride = max(128, (int(raw_stride) // 128) * 128)
    except ValueError:
        stride = _DEFAULT_CKPT_STRIDE

    raw_min_tok = os.environ.get("VLLM_QWEN4_PREFIX_MIN_TOKENS", str(_DEFAULT_MIN_PREFIX_TOKENS)).strip()
    try:
        min_tok = max(128, (int(raw_min_tok) // 128) * 128)
    except ValueError:
        min_tok = _DEFAULT_MIN_PREFIX_TOKENS

    raw_l1_ckpts = os.environ.get("VLLM_QWEN4_PREFIX_L1_CKPTS", str(_DEFAULT_L1_CKPTS)).strip()
    try:
        l1_ckpts = max(0, int(raw_l1_ckpts))
    except ValueError:
        l1_ckpts = _DEFAULT_L1_CKPTS

    raw_stage_mb = os.environ.get("VLLM_QWEN4_PREFIX_STAGE_MB", "16").strip()
    try:
        stage_mb = max(4, min(64, int(raw_stage_mb)))
    except ValueError:
        stage_mb = 16

    raw_msg_bnd = os.environ.get("VLLM_QWEN4_PREFIX_MSG_BOUNDARY", "1").strip().lower()
    msg_boundary_enabled = raw_msg_bnd not in ("0", "false", "off", "no")

    raw_tail_sub = os.environ.get(
        "VLLM_QWEN4_PREFIX_TAIL_SUBSTRIDE", str(_DEFAULT_TAIL_SUBSTRIDE)
    ).strip()
    if raw_tail_sub.lower() in _DISABLE_TOKENS:
        tail_substride = 0
    else:
        try:
            v_sub = int(raw_tail_sub)
            tail_substride = 0 if v_sub <= 0 else max(128, (v_sub // 128) * 128)
        except ValueError:
            tail_substride = _DEFAULT_TAIL_SUBSTRIDE

    raw_tail_win = os.environ.get(
        "VLLM_QWEN4_PREFIX_TAIL_WINDOW", str(_DEFAULT_TAIL_WINDOW)
    ).strip()
    if raw_tail_win.lower() in _DISABLE_TOKENS:
        tail_window = 0
    else:
        try:
            v_win = int(raw_tail_win)
            tail_window = 0 if v_win <= 0 else max(128, (v_win // 128) * 128)
        except ValueError:
            tail_window = _DEFAULT_TAIL_WINDOW

    ram_limit = os.environ.get("VLLM_QWEN4_PREFIX_RAM_LIMIT", "").strip()
    ram_legacy = os.environ.get("VLLM_QWEN4_PREFIX_RAM_GB", "").strip() or None

    # TODO(Phase13-P1-L3): L3 NVMe SSD cache is intentionally deferred; keep env read for clear warning.
    raw_ssd = os.environ.get("VLLM_QWEN4_PREFIX_SSD_GB", "0").strip()
    try:
        ssd_gb = max(0.0, float(raw_ssd)) if raw_ssd else 0.0
    except ValueError:
        ssd_gb = 0.0
    ssd_dir = os.environ.get("VLLM_QWEN4_PREFIX_SSD_DIR", "").strip()
    if enabled and ssd_gb > 0.0:
        logger.warning_once(
            "VLLM_QWEN4_PREFIX_SSD_GB=%s requested, but L3 NVMe SSD prefix cache is currently "
            "marked TODO (deferred in Phase 13 P1); running with L1 HBM + L2 Host RAM tiers only.",
            raw_ssd,
        )

    return Qwen4PrefixCacheConfig(
        enabled=enabled,
        ckpt_stride=stride,
        min_prefix_tokens=min_tok,
        l1_ckpts=l1_ckpts,
        ram_limit_spec=ram_limit or ("" if ram_legacy else _DEFAULT_RAM_LIMIT_SPEC),
        ram_legacy_gb_spec=ram_legacy,
        ssd_gb_todo=ssd_gb,
        ssd_dir_todo=ssd_dir,
        hbm_stage_mb=stage_mb,
        msg_boundary_enabled=msg_boundary_enabled,
        tail_substride=tail_substride,
        tail_window=tail_window,
    )


def is_qwen4_sparse_prefix_connector(kv_transfer_config: Any) -> bool:
    if kv_transfer_config is None:
        return False
    return getattr(kv_transfer_config, "kv_connector", None) == QWEN4_SPARSE_PREFIX_CONNECTOR_NAME


def get_qwen4_direct_max_prefill_tokens(scheduler_config: Any) -> int:
    batched = int(getattr(scheduler_config, "max_num_batched_tokens", 8192) or 8192)
    env_cap = os.environ.get("VLLM_HPU_PREFILL_CHUNK_CAP", "").strip()
    if env_cap:
        try:
            cap = int(env_cap)
        except ValueError:
            cap = batched
        if batched <= 32768:
            cap = max(cap, batched)
        return max(128, min(32768, cap))
    return max(8192, min(32768, batched))


def can_enable_qwen4_direct_runtime_from_config(
    vllm_config: Any,
    *,
    max_model_len_override: int | None = None,
    max_num_seqs_override: int | None = None,
    is_qwen4_override: bool | None = None,
) -> bool:
    """Single source-of-truth eligibility gate for Qwen4 Direct 3-Engine Decode + Prefill runtime."""
    if vllm_config is None:
        return False
    model_cfg = getattr(vllm_config, "model_config", None)
    if is_qwen4_override is not None:
        if not is_qwen4_override:
            return False
    else:
        from vllm_gaudi.platform import is_qwen4_model

        if not is_qwen4_model(model_cfg):
            return False
    if (
        os.environ.get("VLLM_QWEN4_DIRECT_ENGINE", "1").strip().lower() in ("0", "false", "off", "no")
        or os.environ.get("VLLM_QWEN4_DIRECT_PREFILL", "1").strip().lower() in ("0", "false", "off", "no")
        or os.environ.get("VLLM_QWEN4_PLE_MODE", "auto").strip().lower() in ("cpu", "disk")
        or os.environ.get("VLLM_QWEN4_DISABLE_TPC", "0").strip().lower() in ("1", "true", "on", "yes")
    ):
        return False
    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    if parallel_cfg is not None and (
        getattr(parallel_cfg, "tensor_parallel_size", 1) != 1
        or getattr(parallel_cfg, "pipeline_parallel_size", 1) != 1
    ):
        return False
    if getattr(vllm_config, "lora_config", None) is not None:
        return False

    hf_cfg = getattr(model_cfg, "hf_config", None)
    vis_cfg = getattr(hf_cfg, "vision_config", None)
    has_deepstack = bool(getattr(vis_cfg, "deepstack_visual_indexes", None))
    if has_deepstack:
        return False

    max_model_len = int(
        max_model_len_override
        if max_model_len_override is not None
        else (getattr(model_cfg, "max_model_len", 0) or 0)
    )
    if max_model_len > 1048576:
        return False

    sched_cfg = getattr(vllm_config, "scheduler_config", None)
    if sched_cfg is not None:
        max_pf_toks = get_qwen4_direct_max_prefill_tokens(sched_cfg)
        max_batched = int(getattr(sched_cfg, "max_num_batched_tokens", 8192) or 8192)
        max_seqs = int(
            max_num_seqs_override
            if max_num_seqs_override is not None
            else (getattr(sched_cfg, "max_num_seqs", 1) or 1)
        )
        if max_batched > max_pf_toks or max_seqs > 16:
            return False

    spec_cfg = getattr(vllm_config, "speculative_config", None)
    num_spec = (
        int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0)
        if spec_cfg is not None
        else 0
    )
    if num_spec > 3:
        return False

    try:
        from vllm_gaudi.ops import hpu_direct as _hpu_direct

        return bool(_hpu_direct.is_available())
    except Exception:
        return False


def can_enable_qwen4_sparse_prefix_cache(vllm_config: Any) -> bool:
    """Single source-of-truth eligibility gate for auto-attaching Qwen4SparsePrefixConnector."""
    cfg = load_qwen4_prefix_config_from_env()
    if not cfg.enabled:
        return False
    if vllm_config is None:
        return False
    cache_cfg = getattr(vllm_config, "cache_config", None)
    if cache_cfg is None or getattr(cache_cfg, "enable_prefix_caching", False):
        # Do not collide with upstream native APC if user explicitly requested --enable-prefix-caching.
        return False
    cache_dtype = str(getattr(cache_cfg, "cache_dtype", "auto") or "auto").lower()
    if cache_dtype not in ("auto", "fp8", "fp8_e4m3"):
        return False
    if os.environ.get("VLLM_QWEN4_UNIFIED_FP8_KV", "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        if not is_qwen4_sparse_prefix_connector(vllm_config.kv_transfer_config):
            return False
    return can_enable_qwen4_direct_runtime_from_config(vllm_config)
