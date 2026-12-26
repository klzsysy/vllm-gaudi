# SPDX-License-Identifier: Apache-2.0
"""Qwen4 Sparse-Checkpoint Multi-Tier Prefix Cache Connector (Phase 13 P1).

Implements a zero-vLLM-fork ``KVConnectorBase_V1`` + ``SupportsHMA`` connector
tailored to Qwen4-35B-A3B hybrid GDN + QSA + PLE (+ optional 1L MTP) on Gaudi2:

  - **Tier 1 (L1 HBM Hot Pool)**:
      * KV + QSA compressed index + block scales live directly in vLLM's unified
        ``BlockPool`` (0 MiB rigid KV reservation) via per-block ownership +
        tail-first ``BlockPool.unpin_blocks`` (0.0% idle occupancy, non-cascade
        tail-first eviction, and seamless ``reset_prefix_cache``).
      * Recurrent state checkpoints (30L GDN conv+ssm, 10L QSA rings, 1L PLE
        conv+history, 1L MTP QSA ring = ~61.6 MiB constant regardless of length,
        256B-aligned per slice) live in a compact HBM checkpoint pool (default
        16 slots = ~0.96 GiB), captured either in-flight at 0.00 ms via
        ``DirectQwen4PrefillEngine`` mid-chunk snapshotting or via 0.08 ms 5xEDMA.
      * Restores run through Direct 5xEDMA at ~813 GiB/s (~7 ms for 512K).
  - **Tier 2 (L2 Host RAM Warm Pool)**:
      * Configurable via ``VLLM_QWEN4_PREFIX_RAM_LIMIT`` as a percentage/ratio
        of post-load available Host RAM (default ``50%``) or an explicit absolute
        capacity (e.g. ``48G``, ``32768M``, ``48``), or ``0`` to disable L2.
      * Block-granular content-addressed deduplication at 128-token granularity
        with active-prefix eviction protection (zero multi-stride self-eviction).
      * Cold saves stream asynchronously on a dedicated C++ background worker
        thread over independent SCAL PDMA RX stream ``vllm_direct1`` (zero
        foreground Prefill stall); loads use a 3-stage ``2 x 8 MiB`` HBM +
        pinned ``host_shared`` pipeline (~10-12 GiB/s) with lazy 2 MiB slabs.
  - **Tier 3 (L3 NVMe SSD Cold Pool)**:
      * TODO(Phase13-P1-L3): Deferred for now; tier interface hooks are preserved
        so an O_DIRECT NVMe tier can be plugged in cleanly later.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import time
import weakref
from collections import Counter, OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorWorkerMetadata,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm_gaudi.extension.logger import logger as init_logger

from vllm_gaudi.v1.kv_offload.qwen4_prefix_config import (
    Qwen4PrefixCacheConfig,
    get_host_available_memory_bytes,
    load_qwen4_prefix_config_from_env,
    parse_ram_limit_bytes,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

logger = init_logger()

KERNEL_BLOCK_SIZE = 128
_MAX_SEEN_BLOCK_HASHES = 131_072  # 16M tokens of bounded LRU block-hash memory

# Process-local weak reference to the active Worker connector so Inproc LLM
# callers (where Scheduler and Worker share one process and EngineCore returns
# as soon as has_unfinished_requests() is False) can drain in-flight background
# L2 saves synchronously on explicit reset_cache() / forced L1 eviction probes.
_LOCAL_WORKER_CONNECTOR: weakref.ReferenceType["Qwen4SparsePrefixConnector"] | None = None


def _resolve_chatml_boundary_token_ids(
    vllm_config: Any,
) -> tuple[frozenset[int], frozenset[int]]:
    """Resolve <|im_start|> and <|im_end|> token IDs with <1 ms startup I/O.

    Priority:
      1. Optional env override ``VLLM_QWEN4_PREFIX_BOUNDARY_TOKEN_IDS`` (comma-separated ints).
      2. ``<model_path>/tokenizer_config.json`` (``added_tokens_decoder``).
      3. ``<model_path>/tokenizer.json`` (``added_tokens``).
      4. Fallback ``({151644}, {151645})`` when model path is synthetic/missing.
    """
    raw_override = os.environ.get("VLLM_QWEN4_PREFIX_BOUNDARY_TOKEN_IDS", "").strip()
    if raw_override:
        if raw_override.lower() in ("0", "off", "false", "no", "none"):
            return frozenset(), frozenset()
        parsed: list[int] = []
        for part in raw_override.split(","):
            part = part.strip()
            if not part:
                continue
            try:
                tid = int(part)
                if tid >= 0:
                    parsed.append(tid)
            except ValueError:
                continue
        if parsed:
            return frozenset(), frozenset(parsed)

    im_start: set[int] = set()
    im_end: set[int] = set()

    model_cfg = getattr(vllm_config, "model_config", None)
    cand_dirs: list[Path] = []
    for attr in ("tokenizer", "model"):
        val = getattr(model_cfg, attr, None)
        if isinstance(val, (str, Path)) and str(val):
            p = Path(val)
            if p.is_dir() and p not in cand_dirs:
                cand_dirs.append(p)

    for model_dir in cand_dirs:
        tc_path = model_dir / "tokenizer_config.json"
        if tc_path.is_file():
            try:
                data = json.loads(tc_path.read_text(encoding="utf-8"))
                decoder = data.get("added_tokens_decoder")
                if isinstance(decoder, dict):
                    for k, v in decoder.items():
                        if not isinstance(v, dict):
                            continue
                        content = v.get("content")
                        if content == "<|im_start|>":
                            im_start.add(int(k))
                        elif content == "<|im_end|>":
                            im_end.add(int(k))
            except Exception:
                pass
        if im_start or im_end:
            break

        tj_path = model_dir / "tokenizer.json"
        if tj_path.is_file():
            try:
                data = json.loads(tj_path.read_text(encoding="utf-8"))
                added = data.get("added_tokens")
                if isinstance(added, list):
                    for item in added:
                        if not isinstance(item, dict):
                            continue
                        content = item.get("content")
                        tid = item.get("id")
                        if tid is None:
                            continue
                        if content == "<|im_start|>":
                            im_start.add(int(tid))
                        elif content == "<|im_end|>":
                            im_end.add(int(tid))
            except Exception:
                pass
        if im_start or im_end:
            break

    if not im_start and not im_end:
        return frozenset({151644}), frozenset({151645})
    return frozenset(im_start), frozenset(im_end)


# ---------------------------------------------------------------------------
# Fast 128-token chained prefix hasher (multimodal-safe)
# ---------------------------------------------------------------------------

def _extract_mm_spans(request: Any) -> list[tuple[int, int, str]]:
    """Extract sorted (start_pos, end_pos, identifier) tuples for multimodal features."""
    mm_features = getattr(request, "mm_features", None)
    if not mm_features:
        return []
    spans: list[tuple[int, int, str]] = []
    for feat in mm_features:
        pos = getattr(feat, "mm_position", None)
        if pos is None:
            continue
        offset = int(getattr(pos, "offset", 0))
        length = int(getattr(pos, "length", 0))
        if length <= 0:
            continue
        ident = str(getattr(feat, "identifier", "") or getattr(feat, "mm_hash", "") or "")
        spans.append((offset, offset + length, ident))
    spans.sort()
    return spans


def _splits_mm_span(pos_tokens: int, mm_spans: list[tuple[int, int, str]]) -> bool:
    """Return True if ``pos_tokens`` lands strictly inside any multimodal feature span."""
    for start, end, _ in mm_spans:
        if start < pos_tokens < end:
            return True
        if start >= pos_tokens:
            break
    return False


def compute_prefix_block_hashes(
    token_ids: Any,
    num_full_blocks: int,
    salt: bytes,
    mm_spans: list[tuple[int, int, str]] | None = None,
    *,
    existing_hashes: list[bytes] | None = None,
    block_size: int = KERNEL_BLOCK_SIZE,
) -> list[bytes]:
    """Compute chained 128-bit BLAKE2b hashes for blocks ``0 .. num_full_blocks - 1``.

    If ``existing_hashes`` is provided, resumes incrementally from ``len(existing_hashes)``.
    Multimodal features overlapping a block are mixed into that block's digest so prompts
    with identical placeholder token IDs but different images never collide.
    """
    if num_full_blocks <= 0:
        return []
    hashes = list(existing_hashes) if existing_hashes else []
    start_blk = len(hashes)
    if start_blk >= num_full_blocks:
        return hashes[:num_full_blocks]

    prev = hashes[-1] if hashes else hashlib.blake2b(salt, digest_size=16).digest()
    n_tok = num_full_blocks * block_size
    arr = np.asarray(token_ids[start_blk * block_size : n_tok], dtype=np.int32)
    raw_view = memoryview(arr).cast("B")
    blk_bytes = block_size * 4
    spans = mm_spans or []

    span_idx = 0
    num_spans = len(spans)
    for local_i, blk_idx in enumerate(range(start_blk, num_full_blocks)):
        b_start = blk_idx * block_size
        b_end = b_start + block_size
        h = hashlib.blake2b(prev, digest_size=16)
        h.update(raw_view[local_i * blk_bytes : (local_i + 1) * blk_bytes])
        if num_spans:
            while span_idx < num_spans and spans[span_idx][1] <= b_start:
                span_idx += 1
            j = span_idx
            while j < num_spans and spans[j][0] < b_end:
                s_lo, s_hi, ident = spans[j]
                ov_lo = max(s_lo, b_start) - b_start
                ov_hi = min(s_hi, b_end) - b_start
                h.update(struct.pack("<II", ov_lo, ov_hi))
                h.update(ident.encode("utf-8"))
                j += 1
        prev = h.digest()
        hashes.append(prev)
    return hashes


# ---------------------------------------------------------------------------
# Serialized metadata & telemetry dataclasses
# ---------------------------------------------------------------------------

@dataclass
class Qwen4PrefixHandshakeMetadata(KVConnectorHandshakeMetadata):
    ready: bool = False
    sched_block_size: int = 128
    kernel_block_size: int = KERNEL_BLOCK_SIZE
    kblks_per_sblk: int = 1
    l1_num_ckpt_slots: int = 0
    l2_num_kv_slots: int = 0
    l2_num_ckpt_slots: int = 0
    l2_budget_bytes: int = 0
    packed_kv_block_bytes: int = 0
    ckpt_total_bytes: int = 0
    has_mtp: bool = False
    hash_salt: bytes = b"qwen4_p13_v2"


@dataclass
class PrefixLoadOp:
    req_id: str
    entry_id: int
    num_kblks: int
    kv_tier: str  # "L1" | "L2"
    dst_sblk_ids: list[int]
    src_sblk_ids: list[int] | None = None
    l2_kv_slots: list[int] | None = None
    ckpt_tier: str = "L1"  # "L1" | "L2"
    ckpt_slot: int = -1
    promote_l1_ckpt_slot: int = -1


@dataclass
class PrefixSaveOp:
    req_id: str
    entry_id: int
    num_kblks: int
    src_sblk_ids: list[int]
    l1_ckpt_slot: int = -1
    l2_ckpt_slot: int = -1
    # Only blocks not already deduplicated in L2: list of (kblk_index_in_req, l2_kv_slot_id)
    new_l2_blocks: list[tuple[int, int]] = field(default_factory=list)
    # Non-zero when capturing a mid-chunk recurrent snapshot at an exact 128-token boundary
    # inside an unsplit non-128-multiple final prefill pass.
    snap_lpos: int = 0


@dataclass
class Qwen4PrefixConnectorMetadata(KVConnectorMetadata):
    loads: list[PrefixLoadOp] = field(default_factory=list)
    saves: list[PrefixSaveOp] = field(default_factory=list)


@dataclass
class Qwen4PrefixWorkerMetadata(KVConnectorWorkerMetadata):
    saved_entry_ids: list[int] = field(default_factory=list)
    completed_load_req_ids: list[str] = field(default_factory=list)
    load_ms: float = 0.0
    save_ms: float = 0.0
    l1_ready_entry_ids: list[int] = field(default_factory=list)
    aborted_entry_ids: list[int] = field(default_factory=list)
    failed_l2_entry_ids: list[int] = field(default_factory=list)

    def aggregate(self, other: KVConnectorWorkerMetadata) -> KVConnectorWorkerMetadata:
        if not isinstance(other, Qwen4PrefixWorkerMetadata):
            return self
        return Qwen4PrefixWorkerMetadata(
            saved_entry_ids=self.saved_entry_ids + other.saved_entry_ids,
            completed_load_req_ids=self.completed_load_req_ids + other.completed_load_req_ids,
            load_ms=self.load_ms + other.load_ms,
            save_ms=self.save_ms + other.save_ms,
            l1_ready_entry_ids=self.l1_ready_entry_ids + other.l1_ready_entry_ids,
            aborted_entry_ids=self.aborted_entry_ids + other.aborted_entry_ids,
            failed_l2_entry_ids=self.failed_l2_entry_ids + other.failed_l2_entry_ids,
        )


@dataclass
class Qwen4PrefixStats(KVConnectorStats):
    def __post_init__(self) -> None:
        if not self.data:
            self.reset()

    def reset(self) -> None:
        self.data = {
            "l1_hits": 0,
            "l2_hits": 0,
            "hit_tokens": 0,
            "saved_checkpoints": 0,
            "l1_evictions": 0,
            "l2_evictions": 0,
            "load_ms": 0.0,
            "save_ms": 0.0,
        }

    def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
        if not isinstance(other, Qwen4PrefixStats):
            return self
        for k, v in other.data.items():
            if k in self.data:
                self.data[k] += v
            else:
                self.data[k] = v
        return self

    def reduce(self) -> dict[str, int | float]:
        return dict(self.data)

    def is_empty(self) -> bool:
        return (
            self.data.get("l1_hits", 0) == 0
            and self.data.get("l2_hits", 0) == 0
            and self.data.get("saved_checkpoints", 0) == 0
        )


@dataclass
class _CheckpointRecord:
    entry_id: int
    prefix_hash: bytes
    num_kblks: int
    block_hashes: tuple[bytes, ...]
    # Tier 1 (L1 HBM)
    l1_sblks: list[Any] | None = None  # list[KVCacheBlock]
    l1_ckpt_slot: int | None = None
    # Tier 2 (L2 Host RAM — published once D2H completes)
    l2_kv_slots: list[int] | None = None
    l2_ckpt_slot: int | None = None
    # Pending async L2 backing (transferred to l2_kv_slots/l2_ckpt_slot on saved_entry_ids)
    pending_l2_kv_slots: list[int] | None = None
    pending_l2_ckpt_slot: int | None = None
    # TODO(Phase13-P1-L3): Optional L3 NVMe descriptor field goes here.
    ready: bool = False


@dataclass
class _ActiveReqState:
    req_id: str
    prompt_len: int
    mm_spans: list[tuple[int, int, str]]
    block_hashes: list[bytes]
    hit_kblks: int = 0
    saved_kblks: int = 0
    ckpt_targets: tuple[int, ...] = ()
    ckpt_targets_computed: bool = False
    msg_boundary_targets: tuple[int, ...] = ()
    msg_boundary_computed: bool = False


# ---------------------------------------------------------------------------
# Main Connector Class (Scheduler Role + Worker Role)
# ---------------------------------------------------------------------------

class Qwen4SparsePrefixConnector(KVConnectorBase_V1, SupportsHMA):
    """Two-tier (L1 HBM + L2 Host RAM; L3 NVMe TODO) sparse-checkpoint prefix cache."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig | None" = None,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        self.cfg: Qwen4PrefixCacheConfig = load_qwen4_prefix_config_from_env()
        self._role = role

        # Shared / scheduler-side state
        self._kv_cache_manager: KVCacheManager | None = None
        self._attn_group_idx: int = 0
        self._sched_block_size: int = KERNEL_BLOCK_SIZE
        self._kblks_per_sblk: int = 1
        self._hash_salt: bytes = b"qwen4_p13_v2"
        self._sched_ready: bool = False
        self._im_start_ids, self._im_end_ids = (
            _resolve_chatml_boundary_token_ids(vllm_config)
            if role == KVConnectorRole.SCHEDULER
            else (frozenset(), frozenset())
        )

        self._next_entry_id: int = 1
        self._checkpoints: dict[bytes, _CheckpointRecord] = {}
        self._entries_by_id: dict[int, _CheckpointRecord] = {}
        self._pending_saves: dict[int, _CheckpointRecord] = {}
        self._async_l2_inflight_entries: set[int] = set()
        self._seen_block_hashes: OrderedDict[bytes, None] = OrderedDict()

        # L1 HBM management:
        # Per-block ownership (at most 1 BlockPool pin per unique block_id, demoted
        # tail-first via BlockPool.unpin_blocks as soon as active request + DMAs finish).
        self._l1_kv_lru: OrderedDict[int, _CheckpointRecord] = OrderedDict()
        self._l1_ckpt_lru: OrderedDict[int, _CheckpointRecord] = OrderedDict()
        self._l1_ckpt_free: list[int] = []
        self._l1_num_ckpt_slots: int = 0
        self._l1_max_pinned_sblks: int = 0
        self._l1_block_entries: dict[int, set[int]] = {}
        self._l1_block_obj: dict[int, Any] = {}
        self._l1_block_pinned: set[int] = set()
        self._l1_block_pinned_order: OrderedDict[int, Any] = OrderedDict()
        self._l1_block_watched: set[int] = set()
        self._inflight_sblk_pins: Counter[int] = Counter()

        # L2 Host RAM management (content-addressed block dedup + ckpt pool)
        self._l2_num_kv_slots: int = 0
        self._l2_num_ckpt_slots: int = 0
        self._l2_kv_free: list[int] = []
        self._l2_kv_hash_to_slot: dict[bytes, int] = {}
        self._l2_kv_slot_to_hash: dict[int, bytes] = {}
        self._l2_kv_slot_refcnt: Counter[int] = Counter()
        self._l2_ckpt_free: list[int] = []
        self._l2_ckpt_lru: OrderedDict[int, _CheckpointRecord] = OrderedDict()

        # In-flight pins (never evicted until Worker acks step / async-D2H completion)
        self._inflight_load_l1_sblks: dict[str, list[Any]] = {}
        self._inflight_load_l1_ckpts: dict[str, int] = {}
        self._inflight_load_l2_kv: dict[str, list[int]] = {}
        self._inflight_load_l2_ckpts: dict[str, int] = {}
        self._pending_l1_promote_kv: dict[str, tuple[int, list[Any]]] = {}
        self._pending_l1_promote_ckpt: dict[str, tuple[int, int]] = {}
        self._pinned_l1_ckpt_counts: Counter[int] = Counter()
        self._pinned_l2_kv_counts: Counter[int] = Counter()
        self._pinned_l2_ckpt_counts: Counter[int] = Counter()
        self._save_inflight_l1_sblks: dict[int, list[Any]] = {}
        self._save_inflight_l1_ckpts: dict[int, int] = {}
        self._save_inflight_l2_kv: dict[int, list[int]] = {}
        self._save_inflight_l2_ckpts: dict[int, int] = {}
        self._deferred_free_l1_ckpts: set[int] = set()
        self._deferred_free_l2_ckpts: set[int] = set()
        self._deferred_free_l2_kv: set[int] = set()

        # Per-request scheduler state
        self._active_reqs: dict[str, _ActiveReqState] = {}
        self._matched_entry: dict[str, _CheckpointRecord] = {}
        self._queued_loads: list[PrefixLoadOp] = []
        self._sched_stats = Qwen4PrefixStats()
        self._total_stats = {
            "l1_hits": 0,
            "l2_hits": 0,
            "hit_tokens": 0,
            "saved_checkpoints": 0,
            "l1_evictions": 0,
            "l2_evictions": 0,
            "load_ms": 0.0,
            "save_ms": 0.0,
        }

        # Worker-side state
        self._runner: Any = None
        self._target_lm: Any = None
        self._xfer: Any = None  # DirectPrefixTransfer
        self._hbm_stage_tensor: torch.Tensor | None = None
        self._l1_ckpt_pool: torch.Tensor | None = None
        self._l1_ckpt_base_ptr: int = 0
        self._snap_stage_tensors: list[torch.Tensor] = []
        self._snap_stage_ptrs: list[int] = []
        self._snap_stage_max_slots: int = 4
        self._stage_slot_inflight: dict[int, int] = {}
        self._worker_entry_stage_slot: dict[int, int] = {}
        self._zero_mtp_ring_buf: torch.Tensor | None = None
        self._zero_mtp_ring_ptr: int = 0
        self._has_mtp: bool = False
        self._mtp_ring_start_off: int = 0
        self._mtp_ring_end_off: int = 0
        self._rec_specs: list[tuple[int, int, int, int]] = []  # (base_ptr, row_stride, row_bytes, gid)
        self._rec_offsets: list[int] = []
        self._ckpt_total_bytes: int = 0
        self._comp_summary_layer_specs: list[tuple[int, int, int]] = []
        self._comp_summary_subs: int = 0
        self._worker_kblks_per_sblk: int = 1
        self._worker_handshake: Qwen4PrefixHandshakeMetadata | None = None
        self._pending_worker_meta: Qwen4PrefixWorkerMetadata | None = None
        self._worker_load_ms: float = 0.0
        self._worker_save_ms: float = 0.0
        self._worker_completed_loads: list[str] = []
        self._worker_completed_saves: list[int] = []
        self._worker_l1_ready_saves: list[int] = []
        self._worker_polled_l2_saves: list[int] = []
        self._worker_failed_l2_saves: list[int] = []
        self._worker_skipped_mid_snap_entries: set[int] = set()

        if kv_cache_config is not None:
            self._init_group_geometry(kv_cache_config)

    # ------------------------------------------------------------------
    # Capabilities & Factory Classmethods
    # ------------------------------------------------------------------

    @classmethod
    def supports_lookahead_block_hashes(cls, kv_transfer_config: Any) -> bool:
        return True

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return Qwen4PrefixStats(data=dict(data) if data else {})

    @property
    def ckpt_stride(self) -> int:
        return self.cfg.ckpt_stride

    @property
    def min_prefix_tokens(self) -> int:
        return self.cfg.min_prefix_tokens

    @property
    def is_scheduler_ready(self) -> bool:
        return self._sched_ready

    def has_pending_push_work(self) -> bool:
        """Keep EngineCore stepping briefly when idle until background L2 D2H saves drain."""
        return bool(self._async_l2_inflight_entries)

    def get_summary_stats(self) -> dict[str, Any]:
        """Diagnostic snapshot for probes, tests, and observability."""
        out: dict[str, Any] = dict(self._total_stats)
        out.update({
            "num_checkpoints": len(self._checkpoints),
            "l1_kv_entries": len(self._l1_kv_lru),
            "l1_pinned_sblks": len(self._l1_block_entries),
            "l1_hard_pinned_sblks": len(self._l1_block_pinned),
            "l1_watched_sblks": len(self._l1_block_watched),
            "l1_ckpt_used": self._l1_num_ckpt_slots - len(self._l1_ckpt_free),
            "l1_ckpt_total": self._l1_num_ckpt_slots,
            "l2_kv_slots_used": len(self._l2_kv_hash_to_slot),
            "l2_kv_slots_total": self._l2_num_kv_slots,
            "l2_ckpt_used": self._l2_num_ckpt_slots - len(self._l2_ckpt_free),
            "l2_ckpt_total": self._l2_num_ckpt_slots,
            "async_l2_inflight": len(self._async_l2_inflight_entries),
            "seen_block_hashes": len(self._seen_block_hashes),
        })
        if self._xfer is not None:
            st = self._xfer.stats()
            out["worker_l2_budget_bytes"] = int(st.l2_budget_bytes)
            out["worker_l2_alloc_bytes"] = int(st.l2_alloc_bytes)
            out["worker_total_edma_bytes"] = int(st.total_edma_bytes)
            out["worker_total_h2d_bytes"] = int(st.total_h2d_bytes)
            out["worker_total_d2h_bytes"] = int(st.total_d2h_bytes)
            out["worker_total_load_ms"] = float(st.total_load_ms)
            out["worker_total_save_ms"] = float(st.total_save_ms)
        return out

    def _init_group_geometry(self, kv_cache_config: "KVCacheConfig") -> None:
        for gid, grp in enumerate(kv_cache_config.kv_cache_groups):
            if any(isinstance(sp, AttentionSpec) for sp in grp.kv_cache_specs.values()):
                self._attn_group_idx = gid
                self._sched_block_size = int(grp.block_size)
                self._kblks_per_sblk = max(1, self._sched_block_size // KERNEL_BLOCK_SIZE)
                self._worker_kblks_per_sblk = self._kblks_per_sblk
                break

    # ------------------------------------------------------------------
    # Worker Side: Initialization & Hardware Binding
    # ------------------------------------------------------------------

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        return

    def bind_hpu_model_runner(self, runner: Any) -> bool:
        """Bind Qwen4 Direct tensors & initialize L1/L2 transfer pools post-model-load."""
        global _LOCAL_WORKER_CONNECTOR
        self._runner = runner
        adapter = getattr(runner, "_qwen4_direct_adapter", None)
        if adapter is None or not getattr(adapter, "unified_fp8_kv", False):
            logger.warning(
                "Qwen4SparsePrefixConnector: Direct 3-Engine or Unified FP8 KV unavailable; "
                "disabling sparse prefix cache."
            )
            self._worker_handshake = Qwen4PrefixHandshakeMetadata(ready=False)
            return False

        from vllm_gaudi.models.qwen4_moe import (
            HpuQwen4MoeForCausalLM,
            HpuQwen4MoeForConditionalGeneration,
            HpuQwen4MoeMTP,
            HpuQwen4MoeModel,
            HpuQwen4MoeQSAAttention,
        )
        from vllm_gaudi.ops.hpu_direct import tensor_device_ptr
        from vllm_gaudi.v1.worker.hpu_model_runner import HpuModelAdapter

        root = runner.model.model if isinstance(runner.model, HpuModelAdapter) else runner.model
        causal_lm = (
            root.language_model
            if isinstance(root, HpuQwen4MoeForConditionalGeneration)
            else (root if isinstance(root, HpuQwen4MoeForCausalLM) else None)
        )
        if causal_lm is None or not isinstance(getattr(causal_lm, "model", None), HpuQwen4MoeModel):
            self._worker_handshake = Qwen4PrefixHandshakeMetadata(ready=False)
            return False
        target_lm: HpuQwen4MoeModel = causal_lm.model
        self._target_lm = target_lm

        drafter_mtp = None
        if hasattr(runner, "drafter") and hasattr(runner.drafter, "model"):
            d_root = (
                runner.drafter.model.model
                if isinstance(runner.drafter.model, HpuModelAdapter)
                else runner.drafter.model
            )
            if isinstance(d_root, HpuQwen4MoeMTP):
                drafter_mtp = d_root

        ext = adapter.ext
        if not hasattr(ext, "DirectPrefixTransfer"):
            logger.warning(
                "Qwen4SparsePrefixConnector: _vllm_qwen4_direct.so lacks DirectPrefixTransfer; "
                "rebuild with tools/build_qwen4_direct.py. Disabling sparse prefix cache."
            )
            self._worker_handshake = Qwen4PrefixHandshakeMetadata(ready=False)
            return False

        # 1. Collect all QSA KV tensors (10 Target + optional 1 MTP = 40 or 44 tensors).
        kv_descs = []
        qsa_layers: list[tuple[HpuQwen4MoeQSAAttention, int]] = []
        for layer in target_lm.layers:
            orig = getattr(layer, "_orig_mod", layer)
            sa = getattr(orig, "self_attn", None)
            if isinstance(sa, HpuQwen4MoeQSAAttention):
                qsa_layers.append((sa, int(sa.gdn_cache_group_id_cpu)))

        has_mtp = False
        if drafter_mtp is not None and hasattr(drafter_mtp, "model"):
            mtp_inner = drafter_mtp.model
            mtp_gid = int(getattr(mtp_inner, "_gdn_cache_group_id_cpu", 0))
            for layer in getattr(mtp_inner, "layers", []):
                orig = getattr(layer, "_orig_mod", layer)
                sa = getattr(orig, "self_attn", None)
                if isinstance(sa, HpuQwen4MoeQSAAttention):
                    qsa_layers.append((sa, mtp_gid))
                    has_mtp = True
        self._has_mtp = has_mtp

        def _make_kv_desc(t: torch.Tensor, is_slot_indexed: bool) -> Any:
            if not t.is_contiguous():
                raise RuntimeError("Qwen4SparsePrefixConnector: non-contiguous KV tensor")
            d = ext.PrefixTensorDesc()
            d.base_addr = int(tensor_device_ptr(t))
            if is_slot_indexed and t.ndim == 3:
                # [num_slots, num_kv_heads, head_dim] -> 128 slots per kernel block
                slot_bytes = int(t.stride(0)) * int(t.element_size())
                d.row_stride_bytes = KERNEL_BLOCK_SIZE * slot_bytes
                d.row_bytes = KERNEL_BLOCK_SIZE * slot_bytes
                if hasattr(d, "num_rows"):
                    d.num_rows = int(t.shape[0]) // KERNEL_BLOCK_SIZE
            else:
                # [num_blks+1, ...] -> 1 row per kernel block
                row_bytes = int(t.stride(0)) * int(t.element_size())
                d.row_stride_bytes = row_bytes
                d.row_bytes = row_bytes
                if hasattr(d, "num_rows"):
                    d.num_rows = int(t.shape[0])
            return d

        comp_summary_layer_specs: list[tuple[int, int, int]] = []
        comp_summary_subs = 0
        for sa, _ in qsa_layers:
            if (
                sa._key_cache is None
                or sa._value_cache is None
                or sa._kv_block_scales is None
                or sa.indexer._compressed_key_cache is None
            ):
                logger.warning("Qwen4SparsePrefixConnector: incomplete QSA cache bindings; disabling.")
                self._worker_handshake = Qwen4PrefixHandshakeMetadata(ready=False)
                return False
            kv_descs.append(_make_kv_desc(sa._key_cache, is_slot_indexed=True))
            kv_descs.append(_make_kv_desc(sa._value_cache, is_slot_indexed=True))
            kv_descs.append(_make_kv_desc(sa.indexer._compressed_key_cache, is_slot_indexed=False))
            kv_descs.append(_make_kv_desc(sa._kv_block_scales, is_slot_indexed=False))
            comp_sum = getattr(sa.indexer, "_comp_summary_cache", None)
            subs_i = int(getattr(sa.indexer, "_comp_summary_subs", 0))
            if comp_sum is not None and subs_i in (2, 4):
                if not comp_sum.is_contiguous():
                    raise RuntimeError("Qwen4SparsePrefixConnector: non-contiguous _comp_summary_cache")
                comp_summary_layer_specs.append((
                    int(tensor_device_ptr(sa.indexer._compressed_key_cache)),
                    int(tensor_device_ptr(comp_sum)),
                    int(sa.indexer._compressed_key_cache.shape[0]),
                ))
                if comp_summary_subs == 0:
                    comp_summary_subs = subs_i
                elif comp_summary_subs != subs_i:
                    raise RuntimeError(
                        f"Qwen4SparsePrefixConnector: mismatched _comp_summary_subs "
                        f"({comp_summary_subs} vs {subs_i})"
                    )
        self._comp_summary_layer_specs = comp_summary_layer_specs
        self._comp_summary_subs = comp_summary_subs

        # 2. Collect all recurrent state slices (30L GDN conv+ssm + 1L PLE conv+hist + 10L/11L QSA rings),
        #    256B-aligned per slice so DirectQwen4PrefillEngine TPC vector stores write directly in-flight!
        rec_specs: list[tuple[int, int, int, int]] = []
        rec_offsets: list[int] = []
        rec_off = 0

        def _add_rec(t: torch.Tensor | None, gid: int) -> None:
            nonlocal rec_off
            if t is None:
                raise RuntimeError("Qwen4SparsePrefixConnector: missing recurrent state tensor")
            if not t.is_contiguous():
                raise RuntimeError("Qwen4SparsePrefixConnector: non-contiguous recurrent tensor")
            rec_off = ((rec_off + 255) // 256) * 256
            base_ptr = int(tensor_device_ptr(t))
            row_stride = int(t.stride(0)) * int(t.element_size())
            row_bytes = (int(t.numel()) // int(t.shape[0])) * int(t.element_size())
            rec_specs.append((base_ptr, row_stride, row_bytes, gid))
            rec_offsets.append(rec_off)
            rec_off += row_bytes

        for layer in target_lm.layers:
            orig = getattr(layer, "_orig_mod", layer)
            if hasattr(orig, "linear_attn"):
                gdn = orig.linear_attn
                gid = int(gdn.cache_group_id_cpu)
                _add_rec(gdn.kv_cache[0], gid)
                _add_rec(gdn.kv_cache[1], gid)
            ple = getattr(orig, "ple", None)
            if ple is not None:
                pgid = int(ple.gdn_cache_group_id_cpu)
                _add_rec(ple._conv_state, pgid)
                _add_rec(ple.ple_embedding._history_hpu, pgid)

        for sa, qgid in qsa_layers:
            _add_rec(sa.indexer._raw_key_ring, qgid)
            _add_rec(sa.indexer._rope_pos_ring, qgid)

        self._rec_specs = rec_specs
        self._rec_offsets = rec_offsets
        self._ckpt_total_bytes = ((rec_off + 255) // 256) * 256
        if has_mtp and len(rec_offsets) >= 2:
            self._mtp_ring_start_off = int(rec_offsets[-2])
            self._mtp_ring_end_off = int(self._ckpt_total_bytes)

        if (
            adapter.prefill_engine is not None
            and hasattr(adapter.prefill_engine, "snap_ckpt_total_bytes")
        ):
            cpp_snap_bytes = int(adapter.prefill_engine.snap_ckpt_total_bytes())
            if cpp_snap_bytes != self._ckpt_total_bytes:
                raise RuntimeError(
                    f"Qwen4SparsePrefixConnector: C++/Python recurrent snapshot layout mismatch "
                    f"({cpp_snap_bytes} vs {self._ckpt_total_bytes} bytes)"
                )

        # 3. Allocate compact HBM staging buffer (16 MiB = 2 x 8 MiB ping-pong) + L1 recurrent ckpt pool.
        stage_bytes = self.cfg.hbm_stage_mb * 1024 * 1024
        self._hbm_stage_tensor = torch.empty((stage_bytes,), dtype=torch.uint8, device=runner.device)
        hbm_stage_ptr = int(tensor_device_ptr(self._hbm_stage_tensor))

        l1_ckpts = int(getattr(runner, "_qwen4_prefix_l1_ckpts_budget", self.cfg.l1_ckpts))
        if l1_ckpts > 0:
            self._l1_ckpt_pool = torch.empty(
                (l1_ckpts, self._ckpt_total_bytes),
                dtype=torch.uint8,
                device=runner.device,
            )
            self._l1_ckpt_base_ptr = int(tensor_device_ptr(self._l1_ckpt_pool))
        else:
            self._l1_ckpt_pool = None
            self._l1_ckpt_base_ptr = 0

        # 4. Measure real post-load available Host RAM & resolve L2 budget (default 50% MemAvailable).
        avail_host_bytes = get_host_available_memory_bytes()
        ram_budget = parse_ram_limit_bytes(
            self.cfg.ram_limit_spec,
            avail_host_bytes,
            legacy_gb_spec=self.cfg.ram_legacy_gb_spec,
        )
        if ram_budget.clamped:
            logger.warning(
                "Qwen4SparsePrefixConnector: requested L2 RAM limit %s (%.2f GiB) exceeds safe "
                "host headroom (MemAvailable=%.2f GiB); clamped to %.2f GiB.",
                ram_budget.raw_spec,
                ram_budget.requested_bytes / (1024**3),
                ram_budget.available_bytes / (1024**3),
                ram_budget.effective_bytes / (1024**3),
            )

        packed_kv_blk_bytes = sum(((d.row_bytes + 31) // 32) * 32 for d in kv_descs)
        packed_kv_blk_bytes = ((packed_kv_blk_bytes + 63) // 64) * 64

        l2_eff = ram_budget.effective_bytes
        if l2_eff >= packed_kv_blk_bytes + self._ckpt_total_bytes:
            ckpt_budget = max(
                int(l2_eff * 0.15),
                min(4 * self._ckpt_total_bytes, int(l2_eff * 0.4)),
            )
            l2_ckpt_slots = min(512, max(1, ckpt_budget // self._ckpt_total_bytes))
            kv_budget = max(0, l2_eff - l2_ckpt_slots * self._ckpt_total_bytes)
            l2_kv_slots = kv_budget // packed_kv_blk_bytes
        else:
            l2_kv_slots = 0
            l2_ckpt_slots = 0

        self._xfer = ext.DirectPrefixTransfer(
            adapter.rt,
            hbm_stage_ptr,
            stage_bytes,
            kv_descs,
            int(l2_kv_slots),
            int(l2_ckpt_slots),
            int(self._ckpt_total_bytes),
        )
        _LOCAL_WORKER_CONNECTOR = weakref.ref(self)

        # Build salt identifying exact model + 256B-aligned cache layout.
        model_id = str(getattr(self._vllm_config.model_config, "model", "qwen4"))
        salt_str = f"qwen4_p13_v2|{model_id}|qsa={len(qsa_layers)}|mtp={int(has_mtp)}|fp8=1"
        self._hash_salt = salt_str.encode("utf-8")

        self._worker_handshake = Qwen4PrefixHandshakeMetadata(
            ready=True,
            sched_block_size=self._sched_block_size,
            kernel_block_size=KERNEL_BLOCK_SIZE,
            kblks_per_sblk=self._worker_kblks_per_sblk,
            l1_num_ckpt_slots=l1_ckpts,
            l2_num_kv_slots=int(l2_kv_slots),
            l2_num_ckpt_slots=int(l2_ckpt_slots),
            l2_budget_bytes=int(l2_kv_slots) * packed_kv_blk_bytes + int(l2_ckpt_slots) * self._ckpt_total_bytes,
            packed_kv_block_bytes=int(self._xfer.packed_kv_block_bytes()),
            ckpt_total_bytes=int(self._ckpt_total_bytes),
            has_mtp=has_mtp,
            hash_salt=self._hash_salt,
        )

        logger.info(
            "Qwen4SparsePrefixConnector ready (stride=%d, min_tok=%d, sblk=%d=%dx128): "
            "L1 dynamic BlockPool KV (unpin_blocks) + %d HBM ckpts (%.2f MiB); "
            "L2 RAM limit=%s [%s] (MemAvailable=%.2f GiB -> %.2f GiB: %d KV blks [%.2fM tok] + %d ckpts, "
            "lazy slabs, %d blks/PDMA wave, async bg D2H); L3 NVMe=TODO.",
            self.cfg.ckpt_stride,
            self.cfg.min_prefix_tokens,
            self._sched_block_size,
            self._worker_kblks_per_sblk,
            l1_ckpts,
            (l1_ckpts * self._ckpt_total_bytes) / (1024**2),
            ram_budget.raw_spec,
            ram_budget.mode,
            avail_host_bytes / (1024**3),
            self._worker_handshake.l2_budget_bytes / (1024**3),
            l2_kv_slots,
            (l2_kv_slots * KERNEL_BLOCK_SIZE) / 1e6,
            l2_ckpt_slots,
            int(self._xfer.blocks_per_wave()),
        )
        return True

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        return self._worker_handshake

    def set_xfer_handshake_metadata(
        self, metadata: dict[int, KVConnectorHandshakeMetadata]
    ) -> None:
        for meta in metadata.values():
            if isinstance(meta, Qwen4PrefixHandshakeMetadata):
                self._apply_handshake(meta)
                break

    def set_xfer_handshake_metadata_pp_aware(
        self, metadata: dict[tuple[int, int], KVConnectorHandshakeMetadata]
    ) -> None:
        for meta in metadata.values():
            if isinstance(meta, Qwen4PrefixHandshakeMetadata):
                self._apply_handshake(meta)
                break

    def _apply_handshake(self, meta: Qwen4PrefixHandshakeMetadata) -> None:
        self._sched_ready = bool(meta.ready)
        if not self._sched_ready:
            return
        self._sched_block_size = int(meta.sched_block_size)
        self._kblks_per_sblk = int(meta.kblks_per_sblk)
        self._hash_salt = bytes(meta.hash_salt)
        self._l1_num_ckpt_slots = int(meta.l1_num_ckpt_slots)
        self._l1_ckpt_free = list(range(self._l1_num_ckpt_slots - 1, -1, -1))
        self._l2_num_kv_slots = int(meta.l2_num_kv_slots)
        self._l2_kv_free = list(range(self._l2_num_kv_slots - 1, -1, -1))
        self._l2_num_ckpt_slots = int(meta.l2_num_ckpt_slots)
        self._l2_ckpt_free = list(range(self._l2_num_ckpt_slots - 1, -1, -1))
        logger.info(
            "Qwen4SparsePrefixConnector scheduler bound: sblk=%d (%dx128), "
            "L1_ckpts=%d, L2_kv_slots=%d (%.2fM tok), L2_ckpts=%d (%.2f GiB).",
            self._sched_block_size,
            self._kblks_per_sblk,
            self._l1_num_ckpt_slots,
            self._l2_num_kv_slots,
            (self._l2_num_kv_slots * KERNEL_BLOCK_SIZE) / 1e6,
            self._l2_num_ckpt_slots,
            meta.l2_budget_bytes / (1024**3),
        )

    # ------------------------------------------------------------------
    # Scheduler Side: BlockPool Binding, unpin_blocks & Dynamic Eviction
    # ------------------------------------------------------------------

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        self._kv_cache_manager = kv_cache_manager
        kv_cfg = getattr(kv_cache_manager, "kv_cache_config", None)
        if kv_cfg is not None:
            self._init_group_geometry(kv_cfg)
        num_gpu_blks = int(getattr(kv_cache_manager.block_pool, "num_gpu_blocks", 0) or 0)
        # Soft ceiling on unique L1-tracked scheduler blocks.
        self._l1_max_pinned_sblks = max(0, int(num_gpu_blks * 0.80))
        prev_reclaim = getattr(kv_cache_manager, "reclaim_blocks", None)

        def _reclaim_l1_blocks(
            request_id: str, deficit: int, free_after_wm: int
        ) -> bool:
            if self._reclaim_l1_sblks(deficit, request_id=request_id):
                return True
            if prev_reclaim is not None:
                return bool(prev_reclaim(request_id, deficit, free_after_wm))
            return False

        kv_cache_manager.reclaim_blocks = _reclaim_l1_blocks

        # Wrap free / free_req so active request blocks transitioned from ref_cnt 2 -> 1
        # are immediately demoted tail-first via BlockPool.unpin_blocks (0.0% idle usage!).
        for free_attr in ("free", "free_req"):
            orig_fn = getattr(kv_cache_manager, free_attr, None)
            if callable(orig_fn) and not getattr(orig_fn, "_qwen4_prefix_wrapped", False):

                def _make_wrapped(fn: Any) -> Any:
                    def _wrapped(*args: Any, **kwargs: Any) -> Any:
                        res = fn(*args, **kwargs)
                        self._demote_all_idle_l1_blocks()
                        return res

                    _wrapped._qwen4_prefix_wrapped = True  # type: ignore[attr-defined]
                    return _wrapped

                setattr(kv_cache_manager, free_attr, _make_wrapped(orig_fn))

    def _entry_is_valid(self, entry: _CheckpointRecord) -> bool:
        has_kv = (entry.l1_sblks is not None) or (entry.l2_kv_slots is not None)
        has_ckpt = (entry.l1_ckpt_slot is not None) or (entry.l2_ckpt_slot is not None)
        return entry.ready and has_kv and has_ckpt

    def _ensure_block_hard_pinned(self, blk: "KVCacheBlock") -> None:
        assert self._kv_cache_manager is not None
        pool = self._kv_cache_manager.block_pool
        bid = int(blk.block_id)
        if bid in self._l1_block_pinned:
            return
        if bid in self._l1_block_watched:
            self._l1_block_watched.discard(bid)
            watchers = getattr(pool, "_reuse_watchers", None)
            if isinstance(watchers, dict):
                watchers.pop(bid, None)
        pool.touch([blk])
        self._l1_block_pinned.add(bid)
        self._l1_block_pinned_order[bid] = blk

    def _register_entry_l1_sblks(
        self, entry_id: int, sblks: list["KVCacheBlock"]
    ) -> None:
        for blk in sblks:
            bid = int(blk.block_id)
            self._l1_block_obj[bid] = blk
            owners = self._l1_block_entries.get(bid)
            if owners is None:
                owners = set()
                self._l1_block_entries[bid] = owners
            owners.add(entry_id)
            self._ensure_block_hard_pinned(blk)

    def _acquire_inflight_sblk_pins(self, sblks: list["KVCacheBlock"]) -> None:
        for blk in sblks:
            bid = int(blk.block_id)
            self._l1_block_obj.setdefault(bid, blk)
            self._inflight_sblk_pins[bid] += 1
            self._ensure_block_hard_pinned(blk)

    def _release_inflight_sblk_pins(self, sblks: list["KVCacheBlock"]) -> None:
        assert self._kv_cache_manager is not None
        pool = self._kv_cache_manager.block_pool
        orphan_to_free: list[Any] = []
        for blk in sblks:
            bid = int(blk.block_id)
            rem = self._inflight_sblk_pins[bid] - 1
            if rem <= 0:
                self._inflight_sblk_pins.pop(bid, None)
                if bid not in self._l1_block_entries:
                    self._l1_block_obj.pop(bid, None)
                    if bid in self._l1_block_pinned:
                        self._l1_block_pinned.discard(bid)
                        self._l1_block_pinned_order.pop(bid, None)
                        orphan_to_free.append(blk)
            else:
                self._inflight_sblk_pins[bid] = rem
        if orphan_to_free:
            pool.free_blocks(orphan_to_free)

    def _demote_all_idle_l1_blocks(self) -> None:
        """Demote any hard-pinned L1 block whose active request & in-flight DMAs have finished."""
        if not self._l1_block_pinned_order or self._kv_cache_manager is None:
            return
        pool = self._kv_cache_manager.block_pool
        unpin_fn = getattr(pool, "unpin_blocks", None)
        if not callable(unpin_fn):
            return

        protected_bids: set[int] = set()
        for m_entry in self._matched_entry.values():
            if m_entry.l1_sblks:
                for b in m_entry.l1_sblks:
                    protected_bids.add(int(b.block_id))

        to_demote: list[Any] = []
        for bid, blk in list(self._l1_block_pinned_order.items()):
            if bid in protected_bids or self._inflight_sblk_pins[bid] > 0:
                continue
            if bid not in self._l1_block_entries:
                self._l1_block_pinned.discard(bid)
                self._l1_block_pinned_order.pop(bid, None)
                pool.free_blocks([blk])
                continue
            # Only demote once no active request holds a reference (ref_cnt == 1 is our connector pin).
            if int(getattr(blk, "ref_cnt", 0)) == 1:
                self._l1_block_pinned.discard(bid)
                self._l1_block_pinned_order.pop(bid, None)
                self._l1_block_watched.add(bid)
                to_demote.append(blk)

        if to_demote:
            # Reverse order so tail blocks sit ahead of head blocks at the end of free_block_queue:
            # popping 1 block evicts only the outermost stride checkpoint (e.g. 512K) while
            # keeping 32K..480K valid in L1!
            unpin_fn(list(reversed(to_demote)), self._on_l1_block_reused)

    def _on_l1_block_reused(self, block: Any) -> None:
        """Callback fired by BlockPool when an unpinned L1 block is reallocated or reset."""
        bid = int(block.block_id) if hasattr(block, "block_id") else int(block)
        self._l1_block_watched.discard(bid)
        self._l1_block_pinned.discard(bid)
        self._l1_block_pinned_order.pop(bid, None)
        eids = list(self._l1_block_entries.pop(bid, ()))
        self._l1_block_obj.pop(bid, None)
        for eid in eids:
            entry = self._entries_by_id.get(eid) or self._pending_saves.get(eid)
            if entry is None or entry.l1_sblks is None:
                continue
            self._release_entry_l1_kv(entry, skip_reused_bid=bid, count_eviction=True)
            self._prune_if_orphan(entry)

    def _release_entry_l1_kv(
        self,
        entry: _CheckpointRecord,
        *,
        skip_reused_bid: int | None = None,
        count_eviction: bool = True,
    ) -> None:
        if entry.l1_sblks is None:
            return
        pool = self._kv_cache_manager.block_pool if self._kv_cache_manager is not None else None
        watchers = getattr(pool, "_reuse_watchers", None) if pool is not None else None
        to_free: list[Any] = []
        sblks = entry.l1_sblks
        entry.l1_sblks = None
        self._l1_kv_lru.pop(entry.entry_id, None)

        for blk in reversed(sblks):
            bid = int(blk.block_id)
            if bid == skip_reused_bid:
                continue
            owners = self._l1_block_entries.get(bid)
            if owners is not None:
                owners.discard(entry.entry_id)
                if not owners:
                    self._l1_block_entries.pop(bid, None)
                else:
                    continue
            # No remaining L1 entry owns `bid`.
            if self._inflight_sblk_pins[bid] > 0:
                # In-flight DMA still reading `bid`; _release_inflight_sblk_pins will free it.
                continue
            self._l1_block_obj.pop(bid, None)
            if bid in self._l1_block_watched:
                self._l1_block_watched.discard(bid)
                if isinstance(watchers, dict):
                    watchers.pop(bid, None)
            elif bid in self._l1_block_pinned:
                self._l1_block_pinned.discard(bid)
                self._l1_block_pinned_order.pop(bid, None)
                to_free.append(blk)

        if to_free and pool is not None:
            pool.free_blocks(to_free)
        if count_eviction:
            self._sched_stats.data["l1_evictions"] += 1
            self._total_stats["l1_evictions"] += 1

    def _evict_entry_l1_kv(self, entry: _CheckpointRecord) -> None:
        if entry.l1_sblks is None:
            return
        self._release_entry_l1_kv(entry, count_eviction=True)
        self._prune_if_orphan(entry)

    def _entry_unique_freeable_sblks(self, entry: _CheckpointRecord) -> int:
        if entry.l1_sblks is None:
            return 0
        count = 0
        for blk in entry.l1_sblks:
            bid = int(blk.block_id)
            owners = self._l1_block_entries.get(bid)
            if (
                (owners is None or len(owners) <= 1)
                and self._inflight_sblk_pins[bid] == 0
                and bid in self._l1_block_pinned
                and int(getattr(blk, "ref_cnt", 1)) <= 1
            ):
                count += 1
        return count

    def _pick_next_l1_evict_candidate(
        self,
        protected_ids: set[int],
        *,
        require_pool_free: bool = False,
    ) -> _CheckpointRecord | None:
        """Select oldest L1 entry with unique block ownership (never cascade shared ancestors).

        When ``require_pool_free=True``, only returns an entry that immediately frees ``>= 1``
        BlockPool block.
        """
        fallback: _CheckpointRecord | None = None
        for eid, entry in self._l1_kv_lru.items():
            if eid in protected_ids or eid in self._async_l2_inflight_entries:
                continue
            if entry.l1_sblks is None:
                continue
            has_unique_ownership = any(
                len(self._l1_block_entries.get(int(b.block_id), ())) <= 1
                for b in entry.l1_sblks
            )
            if not has_unique_ownership:
                continue
            if self._entry_unique_freeable_sblks(entry) > 0:
                return entry
            if not require_pool_free and fallback is None:
                fallback = entry
        return None if require_pool_free else fallback

    def _drain_local_worker_saves_if_inproc(self) -> None:
        """If running in-process (LLM) and async L2 saves are in flight, drain them now."""
        if not self._async_l2_inflight_entries or _LOCAL_WORKER_CONNECTOR is None:
            return
        worker_conn = _LOCAL_WORKER_CONNECTOR()
        if worker_conn is None:
            return
        wmeta = worker_conn.drain_background_saves()
        if wmeta is not None:
            from vllm.v1.outputs import KVConnectorOutput

            self.update_connector_output(
                KVConnectorOutput(kv_connector_worker_meta=wmeta)
            )

    def _reclaim_l1_sblks(
        self, deficit: int, *, request_id: str | None = None
    ) -> bool:
        """Evict L1-cached entries until ``deficit`` BlockPool blocks become free."""
        if deficit <= 0 or self._kv_cache_manager is None:
            return False
        if deficit >= 10**8:
            # Explicit full-L1 flush (e.g. hardware L2-fallback probe): drain local async L2 first.
            self._drain_local_worker_saves_if_inproc()
            for entry in list(self._l1_kv_lru.values()):
                if entry.entry_id not in self._async_l2_inflight_entries:
                    self._evict_entry_l1_kv(entry)
            return True

        if not self._l1_kv_lru:
            return False

        pool = self._kv_cache_manager.block_pool
        before_free = pool.get_num_free_blocks()
        protected_ids = {e.entry_id for e in self._matched_entry.values()}

        while self._l1_kv_lru:
            cand = self._pick_next_l1_evict_candidate(protected_ids, require_pool_free=True)
            if cand is None:
                break
            self._evict_entry_l1_kv(cand)
            if pool.get_num_free_blocks() - before_free >= deficit:
                return True

        already_freed = pool.get_num_free_blocks() - before_free
        if already_freed >= deficit:
            return True

        # Self-downgrade L1 -> L2 resolution:
        # Even when other unrelated requests are running or ancestor checkpoints co-own prefix
        # blocks 0..480K, if no other request matched the exact same entry AND `matched` has
        # complete ready L2 backup, drop `matched`'s L1 KV copy (and demote now-unprotected
        # ancestor-shared blocks back to watched free pool) so allocate_slots succeeds cleanly
        # and restores from L2 instead of deadlocking.
        if request_id is not None:
            req_key: str | None = request_id
            matched = self._matched_entry.get(request_id)
        elif len(self._matched_entry) == 1:
            req_key, matched = next(iter(self._matched_entry.items()))
        else:
            req_key, matched = None, None

        if (
            matched is not None
            and matched.l1_sblks is not None
            and matched.entry_id not in self._async_l2_inflight_entries
            and matched.l2_kv_slots is not None
            and matched.l2_ckpt_slot is not None
        ):
            other_same_entry = any(
                k != req_key and e.entry_id == matched.entry_id
                for k, e in self._matched_entry.items()
            )
            if not other_same_entry:
                other_matched_bids = {
                    int(b.block_id)
                    for k, e in self._matched_entry.items()
                    if k != req_key and e.l1_sblks
                    for b in e.l1_sblks
                }
                if callable(getattr(pool, "unpin_blocks", None)):
                    freeable = sum(
                        1
                        for blk in matched.l1_sblks
                        if int(blk.block_id) not in other_matched_bids
                        and self._inflight_sblk_pins.get(int(blk.block_id), 0) == 0
                        and int(blk.block_id) in self._l1_block_pinned
                        and int(getattr(blk, "ref_cnt", 1)) <= 1
                    )
                    if (already_freed + freeable) >= deficit:
                        self._evict_entry_l1_kv(matched)
                        self._demote_all_idle_l1_blocks()
                else:
                    blocked_eids = (
                        (protected_ids - {matched.entry_id})
                        | self._async_l2_inflight_entries
                    )
                    freeable = 0
                    co_owners: list[_CheckpointRecord] = []
                    co_seen: set[int] = set()
                    for blk in matched.l1_sblks:
                        bid = int(blk.block_id)
                        if (
                            bid in other_matched_bids
                            or self._inflight_sblk_pins.get(bid, 0) != 0
                            or bid not in self._l1_block_pinned
                            or int(getattr(blk, "ref_cnt", 1)) > 1
                        ):
                            continue
                        owners = self._l1_block_entries.get(bid, ())
                        if any(eid in blocked_eids for eid in owners):
                            continue
                        freeable += 1
                        for eid in owners:
                            if eid != matched.entry_id and eid not in co_seen:
                                co_rec = self._entries_by_id.get(eid)
                                if co_rec is not None:
                                    co_seen.add(eid)
                                    co_owners.append(co_rec)
                    if (already_freed + freeable) >= deficit:
                        self._evict_entry_l1_kv(matched)
                        if (pool.get_num_free_blocks() - before_free) < deficit:
                            co_owners.sort(key=lambda r: r.num_kblks, reverse=True)
                            for anc in co_owners:
                                if (pool.get_num_free_blocks() - before_free) >= deficit:
                                    break
                                self._evict_entry_l1_kv(anc)

        return (pool.get_num_free_blocks() - before_free) >= deficit

    def _evict_for_l1_soft_cap(
        self, sblks: list["KVCacheBlock"], exclude_entry_ids: set[int]
    ) -> bool:
        """Ensure ``sblks`` fits within ``_l1_max_pinned_sblks`` without wiping L1 on oversize reqs."""
        if self._l1_max_pinned_sblks <= 0 or len(sblks) > self._l1_max_pinned_sblks:
            return False
        sblk_bids = {int(b.block_id) for b in sblks}
        new_unique = sum(1 for bid in sblk_bids if bid not in self._l1_block_entries)
        while (
            len(self._l1_block_entries) + new_unique > self._l1_max_pinned_sblks
            and self._l1_kv_lru
        ):
            cand = self._pick_next_l1_evict_candidate(
                exclude_entry_ids, require_pool_free=False
            )
            if cand is None:
                break
            self._evict_entry_l1_kv(cand)
            new_unique = sum(1 for bid in sblk_bids if bid not in self._l1_block_entries)
        return (len(self._l1_block_entries) + new_unique) <= self._l1_max_pinned_sblks

    def _alloc_l1_ckpt_slot(self) -> int | None:
        if self._l1_num_ckpt_slots <= 0:
            return None
        if self._l1_ckpt_free:
            return self._l1_ckpt_free.pop()
        for eid, entry in list(self._l1_ckpt_lru.items()):
            slot = entry.l1_ckpt_slot
            if (
                slot is None
                or self._pinned_l1_ckpt_counts[slot] > 0
                or eid in self._async_l2_inflight_entries
            ):
                continue
            self._l1_ckpt_lru.pop(eid, None)
            entry.l1_ckpt_slot = None
            self._prune_if_orphan(entry)
            return slot
        return None

    def _release_l1_ckpt_pin(self, slot: int) -> None:
        rem = max(0, self._pinned_l1_ckpt_counts[slot] - 1)
        if rem == 0:
            self._pinned_l1_ckpt_counts.pop(slot, None)
            if slot in self._deferred_free_l1_ckpts:
                self._deferred_free_l1_ckpts.discard(slot)
                self._l1_ckpt_free.append(slot)
        else:
            self._pinned_l1_ckpt_counts[slot] = rem

    def _release_l2_ckpt_pin(self, slot: int) -> None:
        rem = max(0, self._pinned_l2_ckpt_counts[slot] - 1)
        if rem == 0:
            self._pinned_l2_ckpt_counts.pop(slot, None)
            if slot in self._deferred_free_l2_ckpts:
                self._deferred_free_l2_ckpts.discard(slot)
                self._l2_ckpt_free.append(slot)
        else:
            self._pinned_l2_ckpt_counts[slot] = rem

    def _release_l2_kv_pin(self, slot: int) -> None:
        rem = max(0, self._pinned_l2_kv_counts[slot] - 1)
        if rem == 0:
            self._pinned_l2_kv_counts.pop(slot, None)
            if slot in self._deferred_free_l2_kv:
                self._deferred_free_l2_kv.discard(slot)
                self._l2_kv_free.append(slot)
        else:
            self._pinned_l2_kv_counts[slot] = rem

    def _free_one_l2_kv_ref(self, slot: int) -> None:
        rem = self._l2_kv_slot_refcnt[slot] - 1
        if rem <= 0:
            self._l2_kv_slot_refcnt.pop(slot, None)
            h_old = self._l2_kv_slot_to_hash.pop(slot, None)
            if h_old is not None and self._l2_kv_hash_to_slot.get(h_old) == slot:
                self._l2_kv_hash_to_slot.pop(h_old, None)
            if self._pinned_l2_kv_counts[slot] == 0:
                self._deferred_free_l2_kv.discard(slot)
                self._l2_kv_free.append(slot)
            else:
                self._deferred_free_l2_kv.add(slot)
        else:
            self._l2_kv_slot_refcnt[slot] = rem

    def _evict_one_l2_checkpoint(
        self,
        protected_hashes: set[bytes] | None = None,
        *,
        need_kv_blocks: bool = False,
    ) -> bool:
        """Evict oldest unpinned L2 checkpoint while protecting active prefix-chain blocks."""
        passes = (0, 1) if protected_hashes else (1,)
        for pass_idx in passes:
            for eid, entry in list(self._l2_ckpt_lru.items()):
                if eid in self._async_l2_inflight_entries:
                    continue
                c_slot = entry.l2_ckpt_slot
                if c_slot is not None and self._pinned_l2_ckpt_counts[c_slot] > 0:
                    continue
                if pass_idx == 0 and protected_hashes and entry.prefix_hash in protected_hashes:
                    continue
                kv_slots = entry.l2_kv_slots or []
                blocked = False
                freeable_kv = 0
                for s in kv_slots:
                    rc = self._l2_kv_slot_refcnt[s]
                    if rc <= 1:
                        if self._pinned_l2_kv_counts[s] > 0:
                            blocked = True
                            break
                        freeable_kv += 1
                if blocked:
                    continue
                if need_kv_blocks and freeable_kv == 0:
                    continue

                self._l2_ckpt_lru.pop(eid, None)
                if c_slot is not None:
                    entry.l2_ckpt_slot = None
                    self._l2_ckpt_free.append(c_slot)
                if entry.l2_kv_slots is not None:
                    for s in entry.l2_kv_slots:
                        self._free_one_l2_kv_ref(s)
                    entry.l2_kv_slots = None
                self._sched_stats.data["l2_evictions"] += 1
                self._total_stats["l2_evictions"] += 1
                self._prune_if_orphan(entry)
                return True
        return False

    def _prune_if_orphan(self, entry: _CheckpointRecord) -> None:
        """Remove an entry from index if it no longer has BOTH KV and checkpoint backing."""
        if (
            entry.entry_id in self._pending_saves
            or entry.entry_id in self._async_l2_inflight_entries
        ):
            return
        if not self._entry_is_valid(entry):
            if entry.l1_sblks is not None:
                self._release_entry_l1_kv(entry, count_eviction=True)
            if entry.l1_ckpt_slot is not None:
                slot = entry.l1_ckpt_slot
                entry.l1_ckpt_slot = None
                self._l1_ckpt_lru.pop(entry.entry_id, None)
                if self._pinned_l1_ckpt_counts[slot] == 0:
                    self._deferred_free_l1_ckpts.discard(slot)
                    self._l1_ckpt_free.append(slot)
                else:
                    self._deferred_free_l1_ckpts.add(slot)
            if entry.l2_ckpt_slot is not None or entry.l2_kv_slots is not None:
                self._l2_ckpt_lru.pop(entry.entry_id, None)
                if entry.l2_ckpt_slot is not None:
                    c_slot = entry.l2_ckpt_slot
                    entry.l2_ckpt_slot = None
                    if self._pinned_l2_ckpt_counts[c_slot] == 0:
                        self._deferred_free_l2_ckpts.discard(c_slot)
                        self._l2_ckpt_free.append(c_slot)
                    else:
                        self._deferred_free_l2_ckpts.add(c_slot)
                if entry.l2_kv_slots is not None:
                    for s in entry.l2_kv_slots:
                        self._free_one_l2_kv_ref(s)
                    entry.l2_kv_slots = None
            if self._checkpoints.get(entry.prefix_hash) is entry:
                self._checkpoints.pop(entry.prefix_hash, None)
            self._entries_by_id.pop(entry.entry_id, None)

    def _alloc_l2_for_checkpoint(
        self, block_hashes: tuple[bytes, ...]
    ) -> tuple[int, list[int], list[tuple[int, int]]] | None:
        """Allocate deduplicated L2 KV slots + 1 L2 ckpt slot with active-session protection."""
        num_kblks = len(block_hashes)
        if self._l2_num_ckpt_slots <= 0 or self._l2_num_kv_slots < num_kblks:
            return None

        protected_hashes = set(block_hashes)
        # Retain existing deduplicated blocks of the active prefix chain during eviction
        # so ancestor checkpoints never cannibalize blocks needed by this checkpoint.
        retained_slots: list[int] = []
        for h in protected_hashes:
            s = self._l2_kv_hash_to_slot.get(h)
            if s is not None:
                self._l2_kv_slot_refcnt[s] += 1
                retained_slots.append(s)

        try:
            while not self._l2_ckpt_free:
                if not self._evict_one_l2_checkpoint(protected_hashes, need_kv_blocks=False):
                    return None

            missing_count = sum(1 for h in block_hashes if h not in self._l2_kv_hash_to_slot)
            while len(self._l2_kv_free) < missing_count:
                if not self._evict_one_l2_checkpoint(protected_hashes, need_kv_blocks=True):
                    return None

            if not self._l2_ckpt_free or len(self._l2_kv_free) < missing_count:
                return None

            l2_ckpt_slot = self._l2_ckpt_free.pop()
            l2_kv_slots: list[int] = []
            new_l2_blocks: list[tuple[int, int]] = []
            for idx, h in enumerate(block_hashes):
                existing = self._l2_kv_hash_to_slot.get(h)
                if existing is not None:
                    self._l2_kv_slot_refcnt[existing] += 1
                    l2_kv_slots.append(existing)
                else:
                    slot = self._l2_kv_free.pop()
                    self._l2_kv_hash_to_slot[h] = slot
                    self._l2_kv_slot_to_hash[slot] = h
                    self._l2_kv_slot_refcnt[slot] = 1
                    l2_kv_slots.append(slot)
                    new_l2_blocks.append((idx, slot))
            return l2_ckpt_slot, l2_kv_slots, new_l2_blocks
        finally:
            for s in retained_slots:
                self._free_one_l2_kv_ref(s)

    def _free_l2_ckpt_slot(self, slot: int) -> None:
        if self._pinned_l2_ckpt_counts[slot] == 0:
            self._deferred_free_l2_ckpts.discard(slot)
            self._l2_ckpt_free.append(slot)
        else:
            self._deferred_free_l2_ckpts.add(slot)

    def _invalidate_entry_l2_tier(self, entry: _CheckpointRecord) -> None:
        """Drop an entry's published and/or pending L2 tier without touching its valid L1 tier."""
        self._l2_ckpt_lru.pop(entry.entry_id, None)
        if entry.l2_ckpt_slot is not None:
            c_slot = entry.l2_ckpt_slot
            entry.l2_ckpt_slot = None
            self._free_l2_ckpt_slot(c_slot)
        if entry.l2_kv_slots is not None:
            slots = entry.l2_kv_slots
            entry.l2_kv_slots = None
            for s in slots:
                self._free_one_l2_kv_ref(s)
        if entry.pending_l2_ckpt_slot is not None:
            c_slot = entry.pending_l2_ckpt_slot
            entry.pending_l2_ckpt_slot = None
            self._free_l2_ckpt_slot(c_slot)
        if entry.pending_l2_kv_slots is not None:
            slots = entry.pending_l2_kv_slots
            entry.pending_l2_kv_slots = None
            for s in slots:
                self._free_one_l2_kv_ref(s)

    def _cleanup_failed_l2_slots(
        self,
        bad_slots: list[int],
        *,
        skip_entry_id: int | None = None,
    ) -> None:
        """Unpublish failed/unwritten L2 KV slots and invalidate dependent entries' L2 tiers."""
        if not bad_slots:
            return
        bad_set = set(bad_slots)
        for s in bad_set:
            h_bad = self._l2_kv_slot_to_hash.pop(s, None)
            if h_bad is not None and self._l2_kv_hash_to_slot.get(h_bad) == s:
                self._l2_kv_hash_to_slot.pop(h_bad, None)

        seen: set[int] = set()
        all_entries = list(self._entries_by_id.values()) + list(self._pending_saves.values())
        for other in all_entries:
            oid = other.entry_id
            if oid == skip_entry_id or oid in seen:
                continue
            seen.add(oid)
            refs_bad = (
                (other.l2_kv_slots is not None and any(s in bad_set for s in other.l2_kv_slots))
                or (
                    other.pending_l2_kv_slots is not None
                    and any(s in bad_set for s in other.pending_l2_kv_slots)
                )
            )
            if not refs_bad:
                continue
            self._invalidate_entry_l2_tier(other)
            self._prune_if_orphan(other)

    def _record_seen_block_hashes(self, block_hashes: Sequence[bytes]) -> None:
        """Record prefix block hashes into a bounded LRU set, preserving prefix monotonicity.

        Inserting in reverse order keeps head blocks (index 0, 1, ...) as MRU and tail
        blocks as LRU, so eviction via ``popitem(last=False)`` always removes tails before
        heads and preserves strict prefix monotonicity for O(log(L/128)) binary search.
        """
        if not block_hashes:
            return
        seen = self._seen_block_hashes
        cap = _MAX_SEEN_BLOCK_HASHES
        limit = min(len(block_hashes), cap)
        for idx in range(limit - 1, -1, -1):
            h = block_hashes[idx]
            if h in seen:
                seen.move_to_end(h)
            else:
                seen[h] = None
        while len(seen) > cap:
            seen.popitem(last=False)

    def _find_divergence_target(self, req_st: _ActiveReqState) -> int | None:
        """Find exact 128-token prefix-divergence boundary in O(log(prompt_len / 128))."""
        hashes = req_st.block_hashes
        last_128 = (int(req_st.prompt_len) // KERNEL_BLOCK_SIZE) * KERNEL_BLOCK_SIZE
        min_pos = max(KERNEL_BLOCK_SIZE, int(self.cfg.min_prefix_tokens))
        max_blks = min(len(hashes), last_128 // KERNEL_BLOCK_SIZE)
        if max_blks < 2:
            return None

        seen = self._seen_block_hashes
        l2_map = self._l2_kv_hash_to_slot
        if not seen and not l2_map:
            return None

        def _is_seen(idx: int) -> bool:
            h = hashes[idx]
            return (h in seen) or (h in l2_map)

        # Fast O(1) endpoint checks: 100% cold prompt or fully-seen prefix -> no divergence < last_128.
        if not _is_seen(0) or _is_seen(max_blks - 1):
            return None

        lo, hi = 0, max_blks - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if _is_seen(mid):
                lo = mid
            else:
                hi = mid

        k_div = hi  # hashes[k_div - 1] is seen; hashes[k_div] is unseen.
        diverge_pos = k_div * KERNEL_BLOCK_SIZE
        if diverge_pos < min_pos or diverge_pos >= last_128:
            return None
        if diverge_pos <= req_st.hit_kblks * KERNEL_BLOCK_SIZE:
            return None
        if _splits_mm_span(diverge_pos, req_st.mm_spans):
            return None

        div_hash = hashes[k_div - 1]
        existing = self._checkpoints.get(div_hash)
        if existing is not None and self._entry_is_valid(existing):
            return None
        if any(p.prefix_hash == div_hash for p in self._pending_saves.values()):
            return None
        return diverge_pos

    def _compute_msg_boundary_targets(
        self, prompt_len: int, prompt_tokens: Any | None, min_pos: int
    ) -> tuple[int, ...]:
        if (
            not self.cfg.msg_boundary_enabled
            or prompt_tokens is None
            or not (self._im_start_ids or self._im_end_ids)
        ):
            return ()
        limit_idx = min(len(prompt_tokens), prompt_len - 8)
        if limit_idx <= 0:
            return ()
        out: set[int] = set()
        arr = np.asarray(prompt_tokens[:limit_idx], dtype=np.int64)
        if self._im_start_ids:
            mask = np.zeros(len(arr), dtype=bool)
            for tid in self._im_start_ids:
                mask |= arr == tid
            for idx in np.flatnonzero(mask):
                i = int(idx)
                if i >= KERNEL_BLOCK_SIZE:
                    p = (i // KERNEL_BLOCK_SIZE) * KERNEL_BLOCK_SIZE
                    if p >= min_pos:
                        out.add(p)
        if self._im_end_ids:
            mask = np.zeros(len(arr), dtype=bool)
            for tid in self._im_end_ids:
                mask |= arr == tid
            for idx in np.flatnonzero(mask):
                i = int(idx)
                if i + 1 >= KERNEL_BLOCK_SIZE:
                    p = ((i + 1) // KERNEL_BLOCK_SIZE) * KERNEL_BLOCK_SIZE
                    if p >= min_pos:
                        out.add(p)
        return tuple(sorted(out))

    def _compute_ckpt_targets(
        self, req_st: _ActiveReqState, prompt_tokens: Any | None
    ) -> tuple[int, ...]:
        """Compute sorted 128-aligned candidate checkpoint positions for a prompt."""
        prompt_len = int(req_st.prompt_len)
        last_128 = (prompt_len // KERNEL_BLOCK_SIZE) * KERNEL_BLOCK_SIZE
        min_pos = max(KERNEL_BLOCK_SIZE, int(self.cfg.min_prefix_tokens))
        if last_128 < min_pos:
            return ()

        candidates: set[int] = set()
        mm_spans = req_st.mm_spans

        # 1. Major strides: k * ckpt_stride (e.g. 32768, 65536, ...)
        stride = max(KERNEL_BLOCK_SIZE, int(self.cfg.ckpt_stride))
        pos = stride
        while pos <= last_128:
            if pos >= min_pos:
                candidates.add(pos)
            pos += stride
        last_stride = (last_128 // stride) * stride

        # 2. ChatML message boundaries (<|im_start|>, <|im_end|>), skipping trailing
        #    generation header tags (idx >= prompt_len - 8) that collapse to last_128.
        if not req_st.msg_boundary_computed and prompt_tokens is not None:
            req_st.msg_boundary_targets = self._compute_msg_boundary_targets(
                prompt_len, prompt_tokens, min_pos
            )
            req_st.msg_boundary_computed = True
        candidates.update(req_st.msg_boundary_targets)

        tail_sub = int(self.cfg.tail_substride)
        tail_win = int(self.cfg.tail_window)
        if tail_sub > 0:
            # Opt-in explicit tail sub-stride mode (Wave 1 behavior preserved unchanged):
            # - Never inject synthetic sub-strides on <= 4608 prompts (zero 4K cold split!).
            # - 4096-aligned in (max(last_stride, last_128 - ckpt_stride), near_lo] pair
            #   with 8192 chunks (1 mid-chunk + 1 chunk-end) at zero extra splits.
            # - tail_substride-aligned in (near_lo, last_128) bound worst-case RAG tail
            #   recompute to <= tail_substride tokens with at most 1 tail split.
            if prompt_len > 4608:
                lo_bound = max(last_stride, last_128 - stride)
                near_lo = max(0, last_128 - max(4096, tail_win // 2))

                coarse_step = 4096
                p = ((lo_bound // coarse_step) + 1) * coarse_step
                while p <= near_lo and p < last_128:
                    if p >= min_pos:
                        candidates.add(p)
                    p += coarse_step

                p = ((near_lo // tail_sub) + 1) * tail_sub
                while p < last_128:
                    if p >= min_pos:
                        candidates.add(p)
                    p += tail_sub

            # 4. Prompt tail (last_128)
            candidates.add(last_128)
        else:
            # Default zero-split mode (tail_substride == 0):
            # 3. 1 Penultimate Natural Chunk-End Anchor (penult_end): exact raw_end of the
            #    penultimate natural prefill chunk (saves via snap_lpos = 0 with ZERO splits).
            raw_chunk_cap = os.environ.get("VLLM_HPU_PREFILL_CHUNK_CAP", "8192").strip()
            try:
                chunk_cap_val = int(raw_chunk_cap) if raw_chunk_cap else 8192
            except ValueError:
                chunk_cap_val = 8192
            chunk_cap = max(
                1024, (chunk_cap_val // KERNEL_BLOCK_SIZE) * KERNEL_BLOCK_SIZE
            )
            penult_end = (
                ((prompt_len - 1) // chunk_cap) * chunk_cap
                if prompt_len > chunk_cap
                else 0
            )
            if (
                penult_end > last_stride
                and (penult_end % KERNEL_BLOCK_SIZE) == 0
                and not _splits_mm_span(penult_end, mm_spans)
            ):
                candidates.add(penult_end)

            # 4. Learned Exact Hash-Divergence Boundary (diverge_pos) vs last_128:
            diverge_pos = self._find_divergence_target(req_st)
            final_chunk_start = max(last_stride, penult_end)
            if diverge_pos is not None:
                candidates.add(diverge_pos)
                # When diverge_pos falls inside the final chunk (final_chunk_start, last_128),
                # omit last_128 on this warm RAG request so the final chunk runs with ZERO
                # extra splits while capturing the exact 128-token SharedDoc boundary!
                if diverge_pos <= final_chunk_start:
                    candidates.add(last_128)
            else:
                candidates.add(last_128)

        filtered = [
            p
            for p in candidates
            if min_pos <= p <= last_128
            and (p % KERNEL_BLOCK_SIZE) == 0
            and not _splits_mm_span(p, mm_spans)
        ]
        filtered.sort()
        return tuple(filtered)

    def _get_unsaved_targets_in_range(
        self, req_st: _ActiveReqState, lo: int, hi: int
    ) -> list[int]:
        if lo >= hi or not req_st.ckpt_targets:
            return []
        pending_hashes = (
            {p.prefix_hash for p in self._pending_saves.values()}
            if self._pending_saves
            else None
        )
        out: list[int] = []
        n_hashes = len(req_st.block_hashes)
        for t in req_st.ckpt_targets:
            if t <= lo:
                continue
            if t > hi:
                break
            k = t // KERNEL_BLOCK_SIZE
            if k <= req_st.saved_kblks:
                continue
            if k <= n_hashes:
                h = req_st.block_hashes[k - 1]
                existing = self._checkpoints.get(h)
                if existing is not None and self._entry_is_valid(existing):
                    continue
                if pending_hashes is not None and h in pending_hashes:
                    continue
            out.append(t)
        return out

    def next_prefill_chunk_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
        num_new_tokens: int,
    ) -> int:
        """Align a prefill chunk so each step captures at most 1 mid-chunk + 1 chunk-end ckpt."""
        if not self._sched_ready or num_new_tokens <= 0:
            return num_new_tokens
        req_st = self._get_or_update_req_state(request)
        if num_computed_tokens >= req_st.prompt_len:
            return num_new_tokens
        end = num_computed_tokens + num_new_tokens
        unsaved = self._get_unsaved_targets_in_range(req_st, num_computed_tokens, end)
        if not unsaved:
            return num_new_tokens
        strict_targets = [t for t in unsaved if t < end]
        if (num_computed_tokens % KERNEL_BLOCK_SIZE) == 0:
            if len(strict_targets) >= 2:
                return strict_targets[1] - num_computed_tokens
        else:
            if len(strict_targets) >= 1:
                return strict_targets[0] - num_computed_tokens
        return num_new_tokens

    # ------------------------------------------------------------------
    # Scheduler Side: vLLM KVConnectorBase_V1 Hooks
    # ------------------------------------------------------------------

    def _get_or_update_req_state(self, request: "Request") -> _ActiveReqState:
        req_id = request.request_id
        toks = request.all_token_ids
        prompt_len = int(request.num_prompt_tokens)
        full_blks = len(toks) // KERNEL_BLOCK_SIZE

        st = self._active_reqs.get(req_id)
        if st is None:
            mm_spans = _extract_mm_spans(request)
            hashes = compute_prefix_block_hashes(
                toks, full_blks, self._hash_salt, mm_spans
            )
            st = _ActiveReqState(
                req_id=req_id,
                prompt_len=prompt_len,
                mm_spans=mm_spans,
                block_hashes=hashes,
            )
            st.ckpt_targets = self._compute_ckpt_targets(st, toks)
            st.ckpt_targets_computed = True
            self._active_reqs[req_id] = st
        else:
            prompt_changed = st.prompt_len != prompt_len
            st.prompt_len = prompt_len
            if prompt_changed:
                st.msg_boundary_computed = False
                st.msg_boundary_targets = ()
            if len(st.block_hashes) < full_blks:
                st.block_hashes = compute_prefix_block_hashes(
                    toks,
                    full_blks,
                    self._hash_salt,
                    st.mm_spans,
                    existing_hashes=st.block_hashes,
                )
            if not st.ckpt_targets_computed or prompt_changed:
                st.ckpt_targets = self._compute_ckpt_targets(st, toks)
                st.ckpt_targets_computed = True
        return st

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        if not self._sched_ready or num_computed_tokens > 0:
            return 0, False
        prev_st = self._active_reqs.get(request.request_id)
        if prev_st is not None:
            prev_st.hit_kblks = 0
            prev_st.saved_kblks = 0
        prev_matched = self._matched_entry.pop(request.request_id, None)
        if prev_matched is not None:
            self._demote_all_idle_l1_blocks()

        if getattr(request, "skip_reading_external_kv", False):
            return 0, False
        sp = getattr(request, "sampling_params", None)
        if sp is not None and getattr(sp, "prompt_logprobs", None) is not None:
            return 0, False
        if request.num_tokens <= KERNEL_BLOCK_SIZE:
            return 0, False

        req_st = self._get_or_update_req_state(request)
        req_st.hit_kblks = 0
        req_st.saved_kblks = 0
        # Refresh targets against the latest seen block hashes before prefill starts.
        req_st.ckpt_targets = self._compute_ckpt_targets(req_st, request.all_token_ids)
        req_st.ckpt_targets_computed = True

        hashes = req_st.block_hashes
        if not hashes or not self._checkpoints:
            return 0, False

        # Strictly shorter than request.num_tokens so >= 1 token always runs forward & samples.
        max_match_blks = min(len(hashes), (request.num_tokens - 1) // KERNEL_BLOCK_SIZE)
        for k in range(max_match_blks, 0, -1):
            pos_tok = k * KERNEL_BLOCK_SIZE
            if _splits_mm_span(pos_tok, req_st.mm_spans):
                continue
            entry = self._checkpoints.get(hashes[k - 1])
            if entry is None or not self._entry_is_valid(entry):
                continue
            # Touch LRU ordering so active hits stay hot.
            if entry.entry_id in self._l1_kv_lru:
                self._l1_kv_lru.move_to_end(entry.entry_id)
            if entry.entry_id in self._l1_ckpt_lru:
                self._l1_ckpt_lru.move_to_end(entry.entry_id)
            if entry.entry_id in self._l2_ckpt_lru:
                self._l2_ckpt_lru.move_to_end(entry.entry_id)
            # Temporarily hard-pin watched L1 blocks before allocate_slots runs so
            # get_new_blocks allocates destination blocks from uncached / older L1 blocks first.
            if entry.l1_sblks is not None and self._kv_cache_manager is not None:
                for blk in entry.l1_sblks:
                    self._ensure_block_hard_pinned(blk)
            self._matched_entry[request.request_id] = entry
            return pos_tok, False

        return 0, False

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        req_id = request.request_id
        if not self._sched_ready:
            return
        req_st = self._get_or_update_req_state(request)

        entry = self._matched_entry.pop(req_id, None)
        if num_external_tokens <= 0 or entry is None:
            if entry is not None:
                self._demote_all_idle_l1_blocks()
            return
        if (entry.l1_sblks is None and entry.l2_kv_slots is None) or (
            entry.l1_ckpt_slot is None and entry.l2_ckpt_slot is None
        ):
            logger.warning("Qwen4SparsePrefixConnector: matched entry %d lost backing!", entry.entry_id)
            self._demote_all_idle_l1_blocks()
            return

        num_kblks = entry.num_kblks
        attn_blocks = blocks.blocks[self._attn_group_idx]
        n_sblks_needed = math.ceil(num_kblks / self._kblks_per_sblk)
        dst_sblk_ids = [b.block_id for b in attn_blocks[:n_sblks_needed]]

        if entry.l1_sblks is not None:
            kv_tier = "L1"
            src_sblk_ids = [b.block_id for b in entry.l1_sblks[:n_sblks_needed]]
            l2_kv_slots = None
            pinned_sblks = list(entry.l1_sblks[:n_sblks_needed])
            self._acquire_inflight_sblk_pins(pinned_sblks)
            self._inflight_load_l1_sblks[req_id] = pinned_sblks
            self._sched_stats.data["l1_hits"] += 1
            self._total_stats["l1_hits"] += 1
        else:
            assert entry.l2_kv_slots is not None
            kv_tier = "L2"
            src_sblk_ids = None
            l2_kv_slots = list(entry.l2_kv_slots[:num_kblks])
            for s in l2_kv_slots:
                self._pinned_l2_kv_counts[s] += 1
            self._inflight_load_l2_kv[req_id] = l2_kv_slots
            # Auto-promote L2 KV hit into L1 HBM once Worker finishes restoring into dst_sblks.
            already_promoting_kv = any(
                eid == entry.entry_id for eid, _ in self._pending_l1_promote_kv.values()
            )
            dst_sblks = list(attn_blocks[:n_sblks_needed])
            exclude_ids = {entry.entry_id} | {e.entry_id for e in self._matched_entry.values()}
            if not already_promoting_kv and self._evict_for_l1_soft_cap(dst_sblks, exclude_ids):
                self._acquire_inflight_sblk_pins(dst_sblks)
                self._pending_l1_promote_kv[req_id] = (entry.entry_id, dst_sblks)
            self._sched_stats.data["l2_hits"] += 1
            self._total_stats["l2_hits"] += 1

        promote_l1_ckpt_slot = -1
        if entry.l1_ckpt_slot is not None:
            ckpt_tier = "L1"
            ckpt_slot = entry.l1_ckpt_slot
            self._pinned_l1_ckpt_counts[ckpt_slot] += 1
            self._inflight_load_l1_ckpts[req_id] = ckpt_slot
        else:
            assert entry.l2_ckpt_slot is not None
            ckpt_tier = "L2"
            ckpt_slot = entry.l2_ckpt_slot
            self._pinned_l2_ckpt_counts[ckpt_slot] += 1
            self._inflight_load_l2_ckpts[req_id] = ckpt_slot
            already_promoting_ckpt = any(
                eid == entry.entry_id for eid, _ in self._pending_l1_promote_ckpt.values()
            )
            if not already_promoting_ckpt:
                p_slot = self._alloc_l1_ckpt_slot()
                if p_slot is not None:
                    promote_l1_ckpt_slot = p_slot
                    self._pinned_l1_ckpt_counts[p_slot] += 1
                    self._pending_l1_promote_ckpt[req_id] = (entry.entry_id, p_slot)

        req_st.hit_kblks = num_kblks
        req_st.saved_kblks = num_kblks
        req_st.ckpt_targets = self._compute_ckpt_targets(req_st, request.all_token_ids)
        req_st.ckpt_targets_computed = True
        self._sched_stats.data["hit_tokens"] += num_external_tokens
        self._total_stats["hit_tokens"] += num_external_tokens

        self._queued_loads.append(
            PrefixLoadOp(
                req_id=req_id,
                entry_id=entry.entry_id,
                num_kblks=num_kblks,
                kv_tier=kv_tier,
                dst_sblk_ids=dst_sblk_ids,
                src_sblk_ids=src_sblk_ids,
                l2_kv_slots=l2_kv_slots,
                ckpt_tier=ckpt_tier,
                ckpt_slot=ckpt_slot,
                promote_l1_ckpt_slot=promote_l1_ckpt_slot,
            )
        )

    def _should_checkpoint(self, req_st: _ActiveReqState, end_tokens: int) -> bool:
        if end_tokens < max(KERNEL_BLOCK_SIZE, int(self.cfg.min_prefix_tokens)):
            return False
        if (end_tokens % KERNEL_BLOCK_SIZE) != 0 or end_tokens > req_st.prompt_len:
            return False
        end_kblks = end_tokens // KERNEL_BLOCK_SIZE
        if end_kblks <= req_st.saved_kblks:
            return False
        if _splits_mm_span(end_tokens, req_st.mm_spans):
            return False
        if req_st.ckpt_targets_computed:
            return end_tokens in req_st.ckpt_targets
        is_stride = (end_tokens % self.cfg.ckpt_stride) == 0
        is_prompt_tail = end_tokens == (req_st.prompt_len // KERNEL_BLOCK_SIZE) * KERNEL_BLOCK_SIZE
        return is_stride or is_prompt_tail

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> KVConnectorMetadata:
        meta = Qwen4PrefixConnectorMetadata()
        # Any entry remaining in _matched_entry belonged to a request whose allocate_slots()
        # failed this step; clear and demote its temporary hard-pins back to watched tail.
        if self._matched_entry:
            self._matched_entry.clear()
            self._demote_all_idle_l1_blocks()
        if not self._sched_ready or self._kv_cache_manager is None:
            self._queued_loads.clear()
            return meta

        if self._queued_loads:
            meta.loads.extend(self._queued_loads)
            self._queued_loads.clear()

        prev_computed_map: dict[str, int] = {}
        new_req_toks: dict[str, list[int]] = {}
        for nr in scheduler_output.scheduled_new_reqs:
            prev_computed_map[nr.req_id] = int(nr.num_computed_tokens)
            if nr.prompt_token_ids:
                new_req_toks[nr.req_id] = nr.prompt_token_ids
        cached = scheduler_output.scheduled_cached_reqs
        for req_id, n_comp in zip(cached.req_ids, cached.num_computed_tokens):
            prev_computed_map[req_id] = int(n_comp)

        hashes_to_record: list[list[bytes]] = []

        for req_id, num_sched in scheduler_output.num_scheduled_tokens.items():
            req_st = self._active_reqs.get(req_id)
            if req_st is None:
                continue
            prev_comp = prev_computed_map.get(req_id, -1)
            if prev_comp < 0 or prev_comp >= req_st.prompt_len:
                continue
            raw_end = prev_comp + int(num_sched)
            if not req_st.ckpt_targets_computed:
                req_st.ckpt_targets = self._compute_ckpt_targets(
                    req_st, new_req_toks.get(req_id)
                )
                req_st.ckpt_targets_computed = True

            max_blks_needed = min(raw_end, req_st.prompt_len) // KERNEL_BLOCK_SIZE
            if len(req_st.block_hashes) < max_blks_needed:
                toks = new_req_toks.get(req_id)
                if toks is not None:
                    req_st.block_hashes = compute_prefix_block_hashes(
                        toks,
                        max_blks_needed,
                        self._hash_salt,
                        req_st.mm_spans,
                        existing_hashes=req_st.block_hashes,
                    )

            prompt_finishing = raw_end >= req_st.prompt_len
            if prompt_finishing and max_blks_needed > 0 and len(req_st.block_hashes) >= max_blks_needed:
                hashes_to_record.append(list(req_st.block_hashes[:max_blks_needed]))

            unsaved = self._get_unsaved_targets_in_range(req_st, prev_comp, raw_end)
            if not unsaved:
                continue

            # Emit up to 2 save ops per step in ascending order:
            #   1) At most 1 mid-chunk snap_lpos (prev_comp % 128 == 0, prev_comp + 128 <= t_mid < raw_end)
            #   2) At most 1 chunk-end save (t_end == raw_end, raw_end % 128 == 0, snap_lpos = 0)
            step_targets: list[tuple[int, int]] = []
            if (prev_comp % KERNEL_BLOCK_SIZE) == 0:
                valid_mids = [
                    t
                    for t in unsaved
                    if (prev_comp + KERNEL_BLOCK_SIZE) <= t < raw_end
                ]
                if valid_mids:
                    t_mid = valid_mids[-1]
                    step_targets.append((t_mid, t_mid))
            if (raw_end % KERNEL_BLOCK_SIZE) == 0 and raw_end in unsaved:
                step_targets.append((raw_end, 0))

            if not step_targets:
                continue

            kv_blocks = self._kv_cache_manager.get_blocks(req_id)
            attn_blocks = kv_blocks.blocks[self._attn_group_idx]

            for ckpt_tokens, snap_lpos in step_targets:
                end_kblks = ckpt_tokens // KERNEL_BLOCK_SIZE
                if end_kblks <= req_st.saved_kblks or len(req_st.block_hashes) < end_kblks:
                    continue

                prefix_hash = req_st.block_hashes[end_kblks - 1]
                existing = self._checkpoints.get(prefix_hash)
                if existing is not None and self._entry_is_valid(existing):
                    req_st.saved_kblks = max(req_st.saved_kblks, end_kblks)
                    continue
                if any(p.prefix_hash == prefix_hash for p in self._pending_saves.values()):
                    req_st.saved_kblks = max(req_st.saved_kblks, end_kblks)
                    continue

                n_sblks = math.ceil(end_kblks / self._kblks_per_sblk)
                if len(attn_blocks) < n_sblks:
                    continue
                src_sblks = list(attn_blocks[:n_sblks])
                src_sblk_ids = [b.block_id for b in src_sblks]
                block_hashes_tup = tuple(req_st.block_hashes[:end_kblks])

                l1_ckpt_slot = self._alloc_l1_ckpt_slot()
                l2_alloc = self._alloc_l2_for_checkpoint(block_hashes_tup)
                if l1_ckpt_slot is None and l2_alloc is None:
                    continue

                entry_id = self._next_entry_id
                self._next_entry_id += 1

                # Pin L1 KV blocks dynamically (pre-checked against soft cap; never wipes L1 on oversize).
                l1_sblks_pinned: list[Any] | None = None
                if self._evict_for_l1_soft_cap(src_sblks, set(self._pending_saves.keys())):
                    self._register_entry_l1_sblks(entry_id, src_sblks)
                    l1_sblks_pinned = src_sblks

                # If we neither have L1 KV+ckpt nor L2 alloc, abort cleanly without leaking slots.
                if (l1_sblks_pinned is None or l1_ckpt_slot is None) and l2_alloc is None:
                    if l1_sblks_pinned is not None:
                        tmp_rec = _CheckpointRecord(
                            entry_id=entry_id,
                            prefix_hash=prefix_hash,
                            num_kblks=end_kblks,
                            block_hashes=block_hashes_tup,
                            l1_sblks=l1_sblks_pinned,
                        )
                        self._release_entry_l1_kv(tmp_rec, count_eviction=False)
                    if l1_ckpt_slot is not None:
                        self._l1_ckpt_free.append(l1_ckpt_slot)
                    continue

                l2_ckpt_slot = -1
                l2_kv_slots: list[int] | None = None
                new_l2_blocks: list[tuple[int, int]] = []
                has_l2_work = False
                if l2_alloc is not None:
                    l2_ckpt_slot, l2_kv_slots, new_l2_blocks = l2_alloc
                    has_l2_work = (l2_ckpt_slot >= 0) or bool(new_l2_blocks)
                    self._pinned_l2_ckpt_counts[l2_ckpt_slot] += 1
                    self._save_inflight_l2_ckpts[entry_id] = l2_ckpt_slot
                    for _, s in new_l2_blocks:
                        self._pinned_l2_kv_counts[s] += 1
                    self._save_inflight_l2_kv[entry_id] = [s for _, s in new_l2_blocks]

                # Hold in-flight DMA pins on source sblks until Worker finishes reading them
                # (including background L2 D2H streaming!).
                if has_l2_work or l1_sblks_pinned is not None:
                    self._acquire_inflight_sblk_pins(src_sblks)
                    self._save_inflight_l1_sblks[entry_id] = src_sblks

                if l1_ckpt_slot is not None:
                    self._pinned_l1_ckpt_counts[l1_ckpt_slot] += 1
                    self._save_inflight_l1_ckpts[entry_id] = l1_ckpt_slot

                rec = _CheckpointRecord(
                    entry_id=entry_id,
                    prefix_hash=prefix_hash,
                    num_kblks=end_kblks,
                    block_hashes=block_hashes_tup,
                    l1_sblks=l1_sblks_pinned,
                    l1_ckpt_slot=l1_ckpt_slot,
                    l2_kv_slots=None,
                    l2_ckpt_slot=None,
                    pending_l2_kv_slots=l2_kv_slots,
                    pending_l2_ckpt_slot=(l2_ckpt_slot if l2_ckpt_slot >= 0 else None),
                    ready=False,
                )
                self._pending_saves[entry_id] = rec
                if has_l2_work:
                    self._async_l2_inflight_entries.add(entry_id)
                req_st.saved_kblks = max(req_st.saved_kblks, end_kblks)

                meta.saves.append(
                    PrefixSaveOp(
                        req_id=req_id,
                        entry_id=entry_id,
                        num_kblks=end_kblks,
                        src_sblk_ids=src_sblk_ids,
                        l1_ckpt_slot=(l1_ckpt_slot if l1_ckpt_slot is not None else -1),
                        l2_ckpt_slot=l2_ckpt_slot,
                        new_l2_blocks=new_l2_blocks,
                        snap_lpos=snap_lpos,
                    )
                )
                if not prompt_finishing:
                    hashes_to_record.append(list(block_hashes_tup))

        for bh in hashes_to_record:
            self._record_seen_block_hashes(bh)

        return meta

    def on_new_request(self, request: "Request") -> None:
        if self._sched_ready:
            req_id = request.request_id
            toks = request.all_token_ids
            prompt_len = int(request.num_prompt_tokens)
            full_prompt_blks = prompt_len // KERNEL_BLOCK_SIZE
            mm_spans = _extract_mm_spans(request)
            hashes = compute_prefix_block_hashes(
                toks, full_prompt_blks, self._hash_salt, mm_spans
            )
            st = _ActiveReqState(
                req_id=req_id,
                prompt_len=prompt_len,
                mm_spans=mm_spans,
                block_hashes=hashes,
            )
            st.ckpt_targets = self._compute_ckpt_targets(st, toks)
            st.ckpt_targets_computed = True
            self._active_reqs[req_id] = st

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        wmeta = getattr(connector_output, "kv_connector_worker_meta", None)
        if not isinstance(wmeta, Qwen4PrefixWorkerMetadata):
            return

        # 1. Release temporary load pins & finalize L2 -> L1 promotions.
        for req_id in wmeta.completed_load_req_ids:
            sblks = self._inflight_load_l1_sblks.pop(req_id, None)
            if sblks is not None:
                self._release_inflight_sblk_pins(sblks)
            l1_c = self._inflight_load_l1_ckpts.pop(req_id, None)
            if l1_c is not None:
                self._release_l1_ckpt_pin(l1_c)
            l2_kv = self._inflight_load_l2_kv.pop(req_id, None)
            if l2_kv is not None:
                for s in l2_kv:
                    self._release_l2_kv_pin(s)
            l2_c = self._inflight_load_l2_ckpts.pop(req_id, None)
            if l2_c is not None:
                self._release_l2_ckpt_pin(l2_c)

            prom_kv = self._pending_l1_promote_kv.pop(req_id, None)
            if prom_kv is not None:
                p_eid, p_sblks = prom_kv
                rec = self._entries_by_id.get(p_eid)
                if rec is not None and rec.l1_sblks is None:
                    self._register_entry_l1_sblks(p_eid, p_sblks)
                    rec.l1_sblks = p_sblks
                    self._l1_kv_lru[p_eid] = rec
                self._release_inflight_sblk_pins(p_sblks)

            prom_ck = self._pending_l1_promote_ckpt.pop(req_id, None)
            if prom_ck is not None:
                p_eid, p_slot = prom_ck
                self._release_l1_ckpt_pin(p_slot)
                rec = self._entries_by_id.get(p_eid)
                if rec is not None and rec.l1_ckpt_slot is None:
                    rec.l1_ckpt_slot = p_slot
                    self._l1_ckpt_lru[p_eid] = rec
                else:
                    if self._pinned_l1_ckpt_counts[p_slot] == 0:
                        self._deferred_free_l1_ckpts.discard(p_slot)
                        self._l1_ckpt_free.append(p_slot)
                    else:
                        self._deferred_free_l1_ckpts.add(p_slot)

        # 2a. Early L1 publication: L1 HBM recurrent snapshot finished synchronously on the
        #     Prefill step (0.00-0.08 ms), so immediate Turn-2 requests can hit L1 while L2 D2H
        #     streams in the background!
        for entry_id in wmeta.l1_ready_entry_ids:
            rec = self._pending_saves.get(entry_id)
            if rec is None or rec.ready:
                continue
            if rec.l1_sblks is not None and rec.l1_ckpt_slot is not None:
                rec.ready = True
                self._checkpoints[rec.prefix_hash] = rec
                self._entries_by_id[entry_id] = rec
                self._l1_kv_lru[entry_id] = rec
                self._l1_ckpt_lru[entry_id] = rec
                self._sched_stats.data["saved_checkpoints"] += 1
                self._total_stats["saved_checkpoints"] += 1

        # 2b. Full save completion (all tiers including async L2 D2H complete).
        for entry_id in wmeta.saved_entry_ids:
            self._async_l2_inflight_entries.discard(entry_id)
            sblks = self._save_inflight_l1_sblks.pop(entry_id, None)
            if sblks is not None:
                self._release_inflight_sblk_pins(sblks)
            l1_c = self._save_inflight_l1_ckpts.pop(entry_id, None)
            if l1_c is not None:
                self._release_l1_ckpt_pin(l1_c)
            l2_kv = self._save_inflight_l2_kv.pop(entry_id, None)
            if l2_kv is not None:
                for s in l2_kv:
                    self._release_l2_kv_pin(s)
            l2_c = self._save_inflight_l2_ckpts.pop(entry_id, None)
            if l2_c is not None:
                self._release_l2_ckpt_pin(l2_c)

            rec = self._pending_saves.pop(entry_id, None)
            if rec is None:
                continue
            if rec.pending_l2_kv_slots is not None:
                rec.l2_kv_slots = rec.pending_l2_kv_slots
                rec.pending_l2_kv_slots = None
            if rec.pending_l2_ckpt_slot is not None:
                rec.l2_ckpt_slot = rec.pending_l2_ckpt_slot
                rec.pending_l2_ckpt_slot = None

            was_ready = rec.ready
            rec.ready = True
            if self._entry_is_valid(rec):
                self._checkpoints[rec.prefix_hash] = rec
                self._entries_by_id[entry_id] = rec
                if rec.l1_sblks is not None and entry_id not in self._l1_kv_lru:
                    self._l1_kv_lru[entry_id] = rec
                if rec.l1_ckpt_slot is not None and entry_id not in self._l1_ckpt_lru:
                    self._l1_ckpt_lru[entry_id] = rec
                if rec.l2_ckpt_slot is not None:
                    self._l2_ckpt_lru[entry_id] = rec
                if not was_ready:
                    self._sched_stats.data["saved_checkpoints"] += 1
                    self._total_stats["saved_checkpoints"] += 1
            else:
                self._prune_if_orphan(rec)

        # 2c. Cleanly discard any aborted saves (e.g. non-Direct fallback on mid-chunk snap).
        for entry_id in wmeta.aborted_entry_ids:
            self._async_l2_inflight_entries.discard(entry_id)
            sblks = self._save_inflight_l1_sblks.pop(entry_id, None)
            if sblks is not None:
                self._release_inflight_sblk_pins(sblks)
            l1_c = self._save_inflight_l1_ckpts.pop(entry_id, None)
            if l1_c is not None:
                self._release_l1_ckpt_pin(l1_c)
            aborted_new_slots = self._save_inflight_l2_kv.pop(entry_id, [])
            for s in aborted_new_slots:
                self._release_l2_kv_pin(s)
            l2_c = self._save_inflight_l2_ckpts.pop(entry_id, None)
            if l2_c is not None:
                self._release_l2_ckpt_pin(l2_c)
            rec = self._pending_saves.pop(entry_id, None)
            if rec is not None:
                self._invalidate_entry_l2_tier(rec)
                rec.ready = False
                self._prune_if_orphan(rec)
            if aborted_new_slots:
                self._cleanup_failed_l2_slots(aborted_new_slots, skip_entry_id=entry_id)

        # 2d. Handle background async L2 D2H save failures without destroying valid L1 entries.
        for entry_id in wmeta.failed_l2_entry_ids:
            self._async_l2_inflight_entries.discard(entry_id)
            sblks = self._save_inflight_l1_sblks.pop(entry_id, None)
            if sblks is not None:
                self._release_inflight_sblk_pins(sblks)
            l1_c = self._save_inflight_l1_ckpts.pop(entry_id, None)
            if l1_c is not None:
                self._release_l1_ckpt_pin(l1_c)
            failed_new_slots = self._save_inflight_l2_kv.pop(entry_id, [])
            for s in failed_new_slots:
                self._release_l2_kv_pin(s)
            l2_c = self._save_inflight_l2_ckpts.pop(entry_id, None)
            if l2_c is not None:
                self._release_l2_ckpt_pin(l2_c)

            rec = self._pending_saves.pop(entry_id, None)
            if rec is None:
                rec = self._entries_by_id.get(entry_id)
            if rec is not None:
                self._invalidate_entry_l2_tier(rec)
                # Preserve rec.ready = True if valid L1 KV & L1 ckpt already exist.
                if rec.l1_sblks is not None and rec.l1_ckpt_slot is not None and rec.ready:
                    rec.ready = True
                self._prune_if_orphan(rec)
            if failed_new_slots:
                self._cleanup_failed_l2_slots(failed_new_slots, skip_entry_id=entry_id)

        self._demote_all_idle_l1_blocks()

        if wmeta.load_ms > 0.0:
            self._sched_stats.data["load_ms"] += wmeta.load_ms
            self._total_stats["load_ms"] += wmeta.load_ms
        if wmeta.save_ms > 0.0:
            self._sched_stats.data["save_ms"] += wmeta.save_ms
            self._total_stats["save_ms"] += wmeta.save_ms

    def request_finished(
        self, request: "Request", block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        req_id = request.request_id
        self._active_reqs.pop(req_id, None)
        if self._matched_entry.pop(req_id, None) is not None:
            self._demote_all_idle_l1_blocks()
        return False, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        req_id = request.request_id
        self._active_reqs.pop(req_id, None)
        if self._matched_entry.pop(req_id, None) is not None:
            self._demote_all_idle_l1_blocks()
        return False, None

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if self._sched_stats.is_empty():
            return None
        out = Qwen4PrefixStats(data=dict(self._sched_stats.data))
        self._sched_stats.reset()
        return out

    def reset_cache(self) -> bool | None:
        # Drain any in-process async L2 background saves first (e.g. LLM.reset_prefix_cache()).
        self._drain_local_worker_saves_if_inproc()

        if (
            self._pending_saves
            or self._async_l2_inflight_entries
            or self._queued_loads
            or self._inflight_load_l1_sblks
            or self._inflight_load_l1_ckpts
            or self._inflight_load_l2_kv
            or self._inflight_load_l2_ckpts
            or self._pending_l1_promote_kv
            or self._pending_l1_promote_ckpt
        ):
            logger.warning(
                "Qwen4SparsePrefixConnector: cannot reset_cache while transfers are in flight."
            )
            return False

        self._matched_entry.clear()
        for rec in list(self._entries_by_id.values()):
            if rec.l1_sblks is not None:
                self._release_entry_l1_kv(rec, count_eviction=False)
        if self._kv_cache_manager is not None:
            pool = self._kv_cache_manager.block_pool
            watchers = getattr(pool, "_reuse_watchers", None)
            for bid in list(self._l1_block_watched):
                if isinstance(watchers, dict):
                    watchers.pop(bid, None)
            if self._l1_block_pinned_order:
                pool.free_blocks(list(self._l1_block_pinned_order.values()))

        self._l1_block_entries.clear()
        self._l1_block_obj.clear()
        self._l1_block_pinned.clear()
        self._l1_block_pinned_order.clear()
        self._l1_block_watched.clear()
        self._checkpoints.clear()
        self._entries_by_id.clear()
        self._l1_kv_lru.clear()
        self._l1_ckpt_lru.clear()
        self._deferred_free_l1_ckpts.clear()
        self._deferred_free_l2_ckpts.clear()
        self._deferred_free_l2_kv.clear()
        self._l1_ckpt_free = list(range(self._l1_num_ckpt_slots - 1, -1, -1))
        self._l2_ckpt_lru.clear()
        self._l2_kv_hash_to_slot.clear()
        self._l2_kv_slot_to_hash.clear()
        self._l2_kv_slot_refcnt.clear()
        self._l2_kv_free = list(range(self._l2_num_kv_slots - 1, -1, -1))
        self._l2_ckpt_free = list(range(self._l2_num_ckpt_slots - 1, -1, -1))
        self._seen_block_hashes.clear()
        return True

    # ------------------------------------------------------------------
    # Worker Side: Fast Direct 5xEDMA, Mid-Chunk Snapshot & Async L2 D2H
    # ------------------------------------------------------------------

    def _expand_sblks_to_kblks(self, sblk_ids: list[int], num_kblks: int) -> list[int]:
        kps = self._worker_kblks_per_sblk
        out: list[int] = []
        for sb in sblk_ids:
            base = int(sb) * kps
            for off in range(kps):
                out.append(base + off)
                if len(out) >= num_kblks:
                    return out
        return out

    def _active_rec_addrs_for_req(self, req_id: str) -> tuple[list[int], list[int]]:
        runner = self._runner
        assert runner is not None
        base_slot = runner._gdn_req_to_base_slot.get(req_id)
        if base_slot is None:
            raise KeyError(f"Qwen4SparsePrefixConnector: missing compact GDN base_slot for {req_id}")
        spec_w = int(runner._compact_gdn_spec_width)
        n_gdn_g = int(runner._num_gdn_groups)
        g_off_map = runner._compact_gdn_group_offset

        addrs: list[int] = []
        sizes: list[int] = []
        for base_ptr, row_stride, row_bytes, gid in self._rec_specs:
            g_off = int(g_off_map[gid])
            slot = (
                (int(base_slot) * spec_w) * n_gdn_g + g_off + 1
                if spec_w > 1
                else int(base_slot) * n_gdn_g + g_off + 1
            )
            addrs.append(base_ptr + slot * row_stride)
            sizes.append(row_bytes)
        return addrs, sizes

    def _l1_ckpt_addrs_for_slot(self, ckpt_slot: int) -> list[int]:
        slot_base = self._l1_ckpt_base_ptr + int(ckpt_slot) * self._ckpt_total_bytes
        return [slot_base + off for off in self._rec_offsets]

    def _release_snap_stage_slot_for_entry(self, entry_id: int) -> None:
        slot_idx = self._worker_entry_stage_slot.pop(entry_id, None)
        if slot_idx is not None and self._stage_slot_inflight.get(slot_idx) == entry_id:
            self._stage_slot_inflight.pop(slot_idx, None)

    def _acquire_snap_stage_slot(self, entry_id: int) -> tuple[int, int] | None:
        """Acquire a dedicated HBM mid-chunk snapshot staging slot safe across async L2 D2H.

        Never blocks EngineCore on wait_all_async_saves(): if all stage slots remain
        pinned after one non-blocking poll, returns None so the caller gracefully skips
        this best-effort mid-chunk snapshot and releases pending L2 slots via
        failed_l2_entry_ids.
        """
        for slot_idx in range(len(self._snap_stage_tensors)):
            if slot_idx not in self._stage_slot_inflight:
                self._stage_slot_inflight[slot_idx] = entry_id
                self._worker_entry_stage_slot[entry_id] = slot_idx
                return slot_idx, self._snap_stage_ptrs[slot_idx]

        if len(self._snap_stage_tensors) < self._snap_stage_max_slots:
            return self._alloc_new_snap_stage_slot(entry_id)

        # All allocated stage slots are held by in-flight async saves; poll once
        # non-blockingly to reclaim completed slots.
        p_ids, p_ms, f_ids = self._poll_bg_l2_saves()
        self._worker_polled_l2_saves.extend(p_ids)
        self._worker_failed_l2_saves.extend(f_ids)
        self._worker_save_ms += p_ms
        for slot_idx in range(len(self._snap_stage_tensors)):
            if slot_idx not in self._stage_slot_inflight:
                self._stage_slot_inflight[slot_idx] = entry_id
                self._worker_entry_stage_slot[entry_id] = slot_idx
                return slot_idx, self._snap_stage_ptrs[slot_idx]

        return None

    def _alloc_new_snap_stage_slot(self, entry_id: int) -> tuple[int, int]:
        assert self._runner is not None
        from vllm_gaudi.ops.hpu_direct import tensor_device_ptr

        t = torch.empty(
            (self._ckpt_total_bytes,),
            dtype=torch.uint8,
            device=self._runner.device,
        )
        ptr = int(tensor_device_ptr(t))
        slot_idx = len(self._snap_stage_tensors)
        self._snap_stage_tensors.append(t)
        self._snap_stage_ptrs.append(ptr)
        self._stage_slot_inflight[slot_idx] = entry_id
        self._worker_entry_stage_slot[entry_id] = slot_idx
        return slot_idx, ptr

    def _ensure_zero_mtp_ring_ptr(self) -> int:
        nbytes = int(self._mtp_ring_end_off - self._mtp_ring_start_off)
        if nbytes <= 0:
            return 0
        if self._zero_mtp_ring_buf is None or self._zero_mtp_ring_buf.numel() < nbytes:
            assert self._runner is not None
            from vllm_gaudi.ops.hpu_direct import tensor_device_ptr

            self._zero_mtp_ring_buf = torch.zeros(
                (nbytes,), dtype=torch.uint8, device=self._runner.device
            )
            torch.hpu.synchronize()
            self._zero_mtp_ring_ptr = int(tensor_device_ptr(self._zero_mtp_ring_buf))
        return self._zero_mtp_ring_ptr

    def _poll_bg_l2_saves(self) -> tuple[list[int], float, list[int]]:
        if self._xfer is None:
            return [], 0.0, []
        done_ids: list[int] = []
        bg_ms = 0.0
        if hasattr(self._xfer, "poll_completed_l2_saves"):
            raw = self._xfer.poll_completed_l2_saves()
            if isinstance(raw, tuple) and len(raw) == 2:
                ids, ms = raw
                done_ids = [int(x) for x in ids]
                bg_ms = float(ms)
            else:
                done_ids = [int(x) for x in raw]
        poll_failed = getattr(self._xfer, "poll_failed_l2_saves", None)
        failed_ids = [int(x) for x in poll_failed()] if callable(poll_failed) else []
        for eid in done_ids:
            self._release_snap_stage_slot_for_entry(eid)
        for eid in failed_ids:
            self._release_snap_stage_slot_for_entry(eid)
        return done_ids, bg_ms, failed_ids

    def poll_background_saves(self) -> Qwen4PrefixWorkerMetadata | None:
        """Non-blocking poll of background L2 D2H saves for idle engine steps."""
        if self._xfer is None:
            return None
        done_ids, bg_ms, failed_ids = self._poll_bg_l2_saves()
        if not done_ids and not failed_ids:
            return None
        return Qwen4PrefixWorkerMetadata(
            saved_entry_ids=done_ids,
            failed_l2_entry_ids=failed_ids,
            save_ms=bg_ms,
        )

    def drain_background_saves(self) -> Qwen4PrefixWorkerMetadata | None:
        """Wait for all background L2 D2H saves and return completions/failures."""
        if self._xfer is None:
            return None
        if hasattr(self._xfer, "wait_all_async_saves"):
            self._xfer.wait_all_async_saves()
        done_ids, bg_ms, failed_ids = self._poll_bg_l2_saves()
        if not done_ids and not failed_ids:
            return None
        return Qwen4PrefixWorkerMetadata(
            saved_entry_ids=done_ids,
            failed_l2_entry_ids=failed_ids,
            save_ms=bg_ms,
        )

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        self._worker_completed_loads = []
        self._worker_completed_saves = []
        self._worker_l1_ready_saves = []
        self._worker_polled_l2_saves = []
        self._worker_failed_l2_saves = []
        self._worker_skipped_mid_snap_entries = set()
        self._worker_load_ms = 0.0
        self._worker_save_ms = 0.0
        self._pending_worker_meta = None

        if self._target_lm is not None:
            self._target_lm._direct_mid_snaps = None
            self._target_lm._direct_mid_snaps_done = None

        if self._xfer is None:
            return

        p_ids, p_ms, f_ids = self._poll_bg_l2_saves()
        self._worker_polled_l2_saves.extend(p_ids)
        self._worker_failed_l2_saves.extend(f_ids)
        self._worker_save_ms += p_ms

        if not self.has_connector_metadata():
            return
        meta = self._get_connector_metadata()
        if not isinstance(meta, Qwen4PrefixConnectorMetadata):
            return

        # Stage any mid-chunk recurrent snapshots BEFORE Target prefill forward runs!
        if meta.saves and self._target_lm is not None:
            mid_snaps: dict[str, tuple[int, int, int]] = {}
            for sop in meta.saves:
                if sop.snap_lpos > 0:
                    if sop.l1_ckpt_slot >= 0 and self._l1_ckpt_pool is not None:
                        snap_base = (
                            self._l1_ckpt_base_ptr
                            + int(sop.l1_ckpt_slot) * self._ckpt_total_bytes
                        )
                    else:
                        acquired = self._acquire_snap_stage_slot(int(sop.entry_id))
                        if acquired is None:
                            self._worker_skipped_mid_snap_entries.add(int(sop.entry_id))
                            continue
                        _, snap_base = acquired
                    mid_snaps[sop.req_id] = (int(sop.entry_id), int(sop.snap_lpos), int(snap_base))
            if mid_snaps:
                self._target_lm._direct_mid_snaps = mid_snaps
                self._target_lm._direct_mid_snaps_done = set()

        if not meta.loads:
            return

        adapter = getattr(self._runner, "_qwen4_direct_adapter", None)
        if adapter is not None:
            adapter.decode_engine.wait_all_async()
        torch.hpu.synchronize()

        qsa_prefill = (
            getattr(adapter, "qsa_prefill", None)
            if (
                adapter is not None
                and self._comp_summary_layer_specs
                and self._comp_summary_subs in (2, 4)
            )
            else None
        )
        can_build_summary = (
            qsa_prefill is not None
            and hasattr(qsa_prefill, "build_comp_summary_blocks")
        )

        t0 = time.perf_counter()
        restored_kblks: list[int] = []
        restored_seen: set[int] = set()
        for op in meta.loads:
            dst_kblks = self._expand_sblks_to_kblks(op.dst_sblk_ids, op.num_kblks)
            kv_restored = False
            if op.kv_tier == "L1" and op.src_sblk_ids is not None:
                src_kblks = self._expand_sblks_to_kblks(op.src_sblk_ids, op.num_kblks)
                self._xfer.edma_copy_kv_blocks(src_kblks, dst_kblks)
                kv_restored = True
            elif op.kv_tier == "L2" and op.l2_kv_slots is not None:
                self._xfer.l2_load_kv_blocks(op.l2_kv_slots, dst_kblks)
                kv_restored = True

            if kv_restored and can_build_summary:
                for kb in dst_kblks:
                    if kb >= 0 and kb not in restored_seen:
                        restored_seen.add(kb)
                        restored_kblks.append(kb)

            dst_rec_addrs, rec_sizes = self._active_rec_addrs_for_req(op.req_id)
            if op.ckpt_tier == "L1" and op.ckpt_slot >= 0 and self._l1_ckpt_pool is not None:
                src_rec_addrs = self._l1_ckpt_addrs_for_slot(op.ckpt_slot)
                self._xfer.edma_copy_slices(src_rec_addrs, dst_rec_addrs, rec_sizes)
            elif op.ckpt_tier == "L2" and op.ckpt_slot >= 0:
                self._xfer.l2_load_recurrent(op.ckpt_slot, dst_rec_addrs, rec_sizes)
                if op.promote_l1_ckpt_slot >= 0 and self._l1_ckpt_pool is not None:
                    prom_rec_addrs = self._l1_ckpt_addrs_for_slot(op.promote_l1_ckpt_slot)
                    self._xfer.edma_copy_slices(dst_rec_addrs, prom_rec_addrs, rec_sizes)

            self._worker_completed_loads.append(op.req_id)

        if restored_kblks and can_build_summary:
            qsa_prefill.build_comp_summary_blocks(
                self._comp_summary_layer_specs,
                restored_kblks,
                self._comp_summary_subs,
            )

        self._worker_load_ms = (time.perf_counter() - t0) * 1000.0

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        return

    def wait_for_save(self) -> None:
        if self._xfer is None:
            return
        meta = self._get_connector_metadata() if self.has_connector_metadata() else None

        mid_done: set[int] = set()
        if self._target_lm is not None:
            done_set = getattr(self._target_lm, "_direct_mid_snaps_done", None)
            if isinstance(done_set, set):
                mid_done = set(done_set)
            self._target_lm._direct_mid_snaps = None
            self._target_lm._direct_mid_snaps_done = None

        skipped_mid_snaps = set(self._worker_skipped_mid_snap_entries)
        self._worker_skipped_mid_snap_entries.clear()

        saves = meta.saves if isinstance(meta, Qwen4PrefixConnectorMetadata) else []
        if not saves:
            p_ids, p_ms, f_ids = self._poll_bg_l2_saves()
            self._worker_polled_l2_saves.extend(p_ids)
            self._worker_failed_l2_saves.extend(f_ids)
            self._worker_save_ms += p_ms
            if (
                self._worker_completed_loads
                or self._worker_polled_l2_saves
                or self._worker_failed_l2_saves
            ):
                self._pending_worker_meta = Qwen4PrefixWorkerMetadata(
                    saved_entry_ids=list(self._worker_polled_l2_saves),
                    completed_load_req_ids=list(self._worker_completed_loads),
                    load_ms=self._worker_load_ms,
                    save_ms=self._worker_save_ms,
                    failed_l2_entry_ids=list(self._worker_failed_l2_saves),
                )
            return

        adapter = getattr(self._runner, "_qwen4_direct_adapter", None)
        if adapter is not None:
            adapter.decode_engine.wait_all_async()
        torch.hpu.synchronize()

        has_async_save = hasattr(self._xfer, "enqueue_l2_save_async")
        aborted_saves: list[int] = []
        t0 = time.perf_counter()
        for op in saves:
            if int(op.entry_id) in skipped_mid_snaps:
                # Mid-chunk stage slots were saturated by in-flight async D2H; skip
                # cleanly without blocking EngineCore and release pending L2 slots.
                self._worker_failed_l2_saves.append(int(op.entry_id))
                continue
            used_mid_snap = (op.snap_lpos > 0) and (op.entry_id in mid_done)
            if op.snap_lpos > 0 and not used_mid_snap:
                # Direct prefill engine was bypassed on a non-128-aligned tail; abort save
                # rather than capturing post-tail recurrent state at the wrong token offset.
                self._release_snap_stage_slot_for_entry(int(op.entry_id))
                aborted_saves.append(op.entry_id)
                continue
            active_rec_addrs, rec_sizes = self._active_rec_addrs_for_req(op.req_id)

            uses_stage_slot = False
            if op.l1_ckpt_slot >= 0 and self._l1_ckpt_pool is not None:
                l1_slot_addrs = self._l1_ckpt_addrs_for_slot(op.l1_ckpt_slot)
                if not used_mid_snap:
                    self._xfer.edma_copy_slices(active_rec_addrs, l1_slot_addrs, rec_sizes)
                    # At any 128-multiple boundary, MTP's 4-token compression rings are
                    # mathematically zero (128 % 4 == 0); zero them explicitly in case
                    # propose_eagle_prefill ran an extra draft decode step at prompt_len.
                    if self._has_mtp and self._mtp_ring_end_off > self._mtp_ring_start_off:
                        self._l1_ckpt_pool[
                            op.l1_ckpt_slot,
                            self._mtp_ring_start_off : self._mtp_ring_end_off,
                        ].zero_()
                        torch.hpu.synchronize()
                rec_src_for_l2 = l1_slot_addrs
            else:
                s_idx = (
                    self._worker_entry_stage_slot.get(int(op.entry_id))
                    if used_mid_snap
                    else None
                )
                if s_idx is not None:
                    stage_ptr = self._snap_stage_ptrs[s_idx]
                    rec_src_for_l2 = [stage_ptr + off for off in self._rec_offsets]
                    uses_stage_slot = True
                else:
                    rec_src_for_l2 = list(active_rec_addrs)
                    if (
                        not used_mid_snap
                        and self._has_mtp
                        and self._mtp_ring_end_off > self._mtp_ring_start_off
                    ):
                        zero_ptr = self._ensure_zero_mtp_ring_ptr()
                        if zero_ptr != 0:
                            for s_i, s_off in enumerate(self._rec_offsets):
                                if s_off >= self._mtp_ring_start_off:
                                    rel_off = s_off - self._mtp_ring_start_off
                                    rec_src_for_l2[s_i] = zero_ptr + rel_off

            src_kblks_new: list[int] = []
            dst_l2_slots: list[int] = []
            if op.new_l2_blocks:
                src_kblks_all = self._expand_sblks_to_kblks(op.src_sblk_ids, op.num_kblks)
                src_kblks_new = [src_kblks_all[idx] for idx, _ in op.new_l2_blocks]
                dst_l2_slots = [slot for _, slot in op.new_l2_blocks]

            has_l2_work = (op.l2_ckpt_slot >= 0) or bool(src_kblks_new)
            if not has_l2_work:
                if uses_stage_slot:
                    self._release_snap_stage_slot_for_entry(int(op.entry_id))
                self._worker_completed_saves.append(op.entry_id)
            elif has_async_save:
                if op.l1_ckpt_slot >= 0 and self._l1_ckpt_pool is not None:
                    # L1 recurrent slot + sealed KV blocks are both pinned & immutable in HBM,
                    # so stream BOTH to L2 asynchronously on background vllm_direct1 thread!
                    self._worker_l1_ready_saves.append(op.entry_id)
                    self._xfer.enqueue_l2_save_async(
                        int(op.entry_id),
                        rec_src_for_l2,
                        rec_sizes,
                        int(op.l2_ckpt_slot),
                        src_kblks_new,
                        dst_l2_slots,
                    )
                elif uses_stage_slot:
                    # Dedicated inflight-pinned mid-chunk stage slot stays immutable until
                    # done_ids/failed_ids releases it: stream BOTH recurrent + KV async!
                    self._xfer.enqueue_l2_save_async(
                        int(op.entry_id),
                        rec_src_for_l2 if op.l2_ckpt_slot >= 0 else [],
                        rec_sizes if op.l2_ckpt_slot >= 0 else [],
                        int(op.l2_ckpt_slot),
                        src_kblks_new,
                        dst_l2_slots,
                    )
                else:
                    # L1 ckpt unavailable (chunk-end). If async background D2H saves are
                    # already in flight (e.g. backlog pinning all L1 ckpt slots), never
                    # block EngineCore with a synchronous l2_save_recurrent() — skip this
                    # best-effort L2 save and let the scheduler free pending_l2_* slots.
                    bg_inflight_fn = getattr(self._xfer, "num_inflight_async_saves", None)
                    bg_inflight = int(bg_inflight_fn()) if callable(bg_inflight_fn) else 0
                    if bg_inflight > 0:
                        self._worker_failed_l2_saves.append(int(op.entry_id))
                    else:
                        # Explicit 0-L1 or idle background queue: copy compact 61.6 MiB
                        # recurrent state before the request's active GDN slot mutates
                        # next step, then stream KV blocks asynchronously in background.
                        if op.l2_ckpt_slot >= 0:
                            self._xfer.l2_save_recurrent(rec_src_for_l2, rec_sizes, op.l2_ckpt_slot)
                        if src_kblks_new:
                            self._xfer.enqueue_l2_save_async(
                                int(op.entry_id),
                                [],
                                [],
                                -1,
                                src_kblks_new,
                                dst_l2_slots,
                            )
                        else:
                            self._worker_completed_saves.append(op.entry_id)
            else:
                if op.l2_ckpt_slot >= 0:
                    self._xfer.l2_save_recurrent(rec_src_for_l2, rec_sizes, op.l2_ckpt_slot)
                if uses_stage_slot:
                    self._release_snap_stage_slot_for_entry(int(op.entry_id))
                if src_kblks_new:
                    self._xfer.l2_save_kv_blocks(src_kblks_new, dst_l2_slots)
                self._worker_completed_saves.append(op.entry_id)

        p_ids, p_ms, f_ids = self._poll_bg_l2_saves()
        self._worker_polled_l2_saves.extend(p_ids)
        self._worker_failed_l2_saves.extend(f_ids)
        self._worker_save_ms += p_ms

        self._worker_save_ms += (time.perf_counter() - t0) * 1000.0
        all_saved = list(self._worker_polled_l2_saves) + list(self._worker_completed_saves)
        self._pending_worker_meta = Qwen4PrefixWorkerMetadata(
            saved_entry_ids=all_saved,
            completed_load_req_ids=list(self._worker_completed_loads),
            load_ms=self._worker_load_ms,
            save_ms=self._worker_save_ms,
            l1_ready_entry_ids=list(self._worker_l1_ready_saves),
            aborted_entry_ids=aborted_saves,
            failed_l2_entry_ids=list(self._worker_failed_l2_saves),
        )

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        out = self._pending_worker_meta
        self._pending_worker_meta = None
        return out

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        return None, None
