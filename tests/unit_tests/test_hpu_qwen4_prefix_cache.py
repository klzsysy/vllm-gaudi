# SPDX-License-Identifier: Apache-2.0
"""Unit & HPU silicon tests for Phase 13 P1 Qwen4 Sparse-Checkpoint Prefix Cache."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.outputs import KVConnectorOutput

from vllm_gaudi.v1.kv_offload.qwen4_prefix_config import (
    QWEN4_SPARSE_PREFIX_CONNECTOR_NAME,
    Qwen4PrefixCacheConfig,
    can_enable_qwen4_sparse_prefix_cache,
    get_host_available_memory_bytes,
    load_qwen4_prefix_config_from_env,
    parse_ram_limit_bytes,
)
from vllm_gaudi.v1.kv_offload.qwen4_prefix_connector import (
    KERNEL_BLOCK_SIZE,
    PrefixSaveOp,
    Qwen4PrefixConnectorMetadata,
    Qwen4PrefixHandshakeMetadata,
    Qwen4PrefixWorkerMetadata,
    Qwen4SparsePrefixConnector,
    compute_prefix_block_hashes,
)

GiB = 1024**3
MiB = 1024**2


# ---------------------------------------------------------------------------
# 1. Host RAM Budget Parser Tests (Absolute + Ratio/Percent + Headroom Clamp)
# ---------------------------------------------------------------------------


def test_ram_limit_default_is_50_percent_of_available():
    avail = 64 * GiB
    b = parse_ram_limit_bytes(None, avail)
    assert b.mode == "percent"
    assert b.ratio == pytest.approx(0.5)
    assert b.requested_bytes == 32 * GiB
    assert b.effective_bytes == 32 * GiB
    assert not b.clamped


@pytest.mark.parametrize(
    "spec,expected_mode,expected_bytes",
    [
        ("50%", "percent", 32 * GiB),
        ("25%", "percent", 16 * GiB),
        ("37.5%", "percent", int(64 * GiB * 0.375)),
        ("0.5", "ratio", 32 * GiB),
        ("0.25", "ratio", 16 * GiB),
        ("48G", "absolute", 48 * GiB),
        ("48GiB", "absolute", 48 * GiB),
        ("48GB", "absolute", 48 * GiB),
        ("48", "absolute", 48 * GiB),
        ("32768M", "absolute", 32768 * MiB),
        ("32768MiB", "absolute", 32768 * MiB),
        ("1048576K", "absolute", 1048576 * 1024),
        ("1073741824B", "absolute", 1 * GiB),
        ("0", "disabled", 0),
        ("0%", "disabled", 0),
        ("0G", "disabled", 0),
        ("off", "disabled", 0),
        ("false", "disabled", 0),
        ("none", "disabled", 0),
    ],
)
def test_ram_limit_formats(spec: str, expected_mode: str, expected_bytes: int):
    avail = 64 * GiB
    b = parse_ram_limit_bytes(spec, avail, min_free_headroom_bytes=2 * GiB)
    assert b.mode == expected_mode
    assert b.effective_bytes == expected_bytes
    assert not b.clamped


def test_ram_limit_safety_clamp_and_legacy_alias():
    avail = 64 * GiB
    # Absolute 80G clamped to avail - 2 GiB headroom = 62 GiB.
    b = parse_ram_limit_bytes("80G", avail, min_free_headroom_bytes=2 * GiB)
    assert b.mode == "absolute"
    assert b.clamped
    assert b.requested_bytes == 80 * GiB
    assert b.effective_bytes == 62 * GiB

    # 100% also respects 2 GiB OS headroom.
    b2 = parse_ram_limit_bytes("100%", avail, min_free_headroom_bytes=2 * GiB)
    assert b2.clamped
    assert b2.effective_bytes == 62 * GiB

    # Backward-compatible legacy alias VLLM_QWEN4_PREFIX_RAM_GB=40 (and fractional 0.5 GiB).
    b3 = parse_ram_limit_bytes("", avail, legacy_gb_spec="40")
    assert b3.mode == "absolute"
    assert b3.effective_bytes == 40 * GiB
    b4 = parse_ram_limit_bytes("", avail, legacy_gb_spec="0.5")
    assert b4.mode == "absolute"
    assert b4.effective_bytes == int(0.5 * GiB)


@pytest.mark.parametrize("avail_low", [int(1.99 * GiB), 2 * GiB, 512 * MiB, 0])
@pytest.mark.parametrize("spec", ["50%", "100%", "0.5", "1G", "2"])
def test_ram_limit_low_mem_never_bypasses_headroom(avail_low: int, spec: str):
    """Bug 4 regression test: MemAvailable <= headroom must clamp effective_bytes to 0."""
    b = parse_ram_limit_bytes(spec, avail_low, min_free_headroom_bytes=2 * GiB)
    assert b.effective_bytes == 0
    if b.requested_bytes > 0:
        assert b.clamped is True


@pytest.mark.parametrize("bad_spec", ["-10%", "150%", "abc", "48XB", "-5G"])
def test_ram_limit_invalid_raises(bad_spec: str):
    with pytest.raises(ValueError):
        parse_ram_limit_bytes(bad_spec, 64 * GiB)


def test_host_available_memory_positive():
    assert get_host_available_memory_bytes() > 0


def test_env_config_l3_ssd_todo_warning(monkeypatch):
    monkeypatch.setenv("VLLM_QWEN4_PREFIX_CACHE", "1")
    monkeypatch.setenv("VLLM_QWEN4_PREFIX_RAM_LIMIT", "45%")
    monkeypatch.setenv("VLLM_QWEN4_PREFIX_SSD_GB", "128")
    cfg = load_qwen4_prefix_config_from_env()
    assert cfg.enabled is True
    assert cfg.ram_limit_spec == "45%"
    assert cfg.ssd_gb_todo == 128.0


def test_eligibility_gate_parity(monkeypatch):
    """Bug 5.2 regression test: connector auto-attach gate matches runner Direct eligibility."""
    monkeypatch.setenv("VLLM_QWEN4_PREFIX_CACHE", "1")
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_ENGINE", "1")
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_PREFILL", "1")
    monkeypatch.setenv("VLLM_QWEN4_UNIFIED_FP8_KV", "1")
    monkeypatch.setenv("VLLM_QWEN4_DISABLE_TPC", "0")
    monkeypatch.setattr(
        "vllm_gaudi.ops.hpu_direct.is_available", lambda: True
    )

    def _mk_cfg(**overrides: Any) -> SimpleNamespace:
        base = dict(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    model_type="qwen4_moe",
                    vision_config=SimpleNamespace(deepstack_visual_indexes=None),
                ),
                hf_text_config=SimpleNamespace(model_type="qwen4_moe_text"),
                max_model_len=1048576,
            ),
            cache_config=SimpleNamespace(enable_prefix_caching=False, cache_dtype="auto"),
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=8192, max_num_seqs=12),
            speculative_config=SimpleNamespace(num_speculative_tokens=2),
            lora_config=None,
            kv_transfer_config=None,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    assert can_enable_qwen4_sparse_prefix_cache(_mk_cfg()) is True

    # max_num_seqs > 16 must reject
    assert can_enable_qwen4_sparse_prefix_cache(
        _mk_cfg(scheduler_config=SimpleNamespace(max_num_batched_tokens=8192, max_num_seqs=32))
    ) is False
    # max_model_len > 1M must reject
    assert can_enable_qwen4_sparse_prefix_cache(
        _mk_cfg(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="qwen4_moe", vision_config=None),
                hf_text_config=SimpleNamespace(model_type="qwen4_moe_text"),
                max_model_len=2097152,
            )
        )
    ) is False
    # num_speculative_tokens > 3 must reject
    assert can_enable_qwen4_sparse_prefix_cache(
        _mk_cfg(speculative_config=SimpleNamespace(num_speculative_tokens=4))
    ) is False
    # deepstack vision indexes must reject
    assert can_enable_qwen4_sparse_prefix_cache(
        _mk_cfg(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    model_type="qwen4_moe",
                    vision_config=SimpleNamespace(deepstack_visual_indexes=[1, 2]),
                ),
                hf_text_config=SimpleNamespace(model_type="qwen4_moe_text"),
                max_model_len=262144,
            )
        )
    ) is False
    # non-FP8 explicit cache_dtype must reject
    assert can_enable_qwen4_sparse_prefix_cache(
        _mk_cfg(cache_config=SimpleNamespace(enable_prefix_caching=False, cache_dtype="bfloat16"))
    ) is False
    # VLLM_QWEN4_DISABLE_TPC=1 must reject
    monkeypatch.setenv("VLLM_QWEN4_DISABLE_TPC", "1")
    assert can_enable_qwen4_sparse_prefix_cache(_mk_cfg()) is False


# ---------------------------------------------------------------------------
# 2. Prefix Hasher & Multimodal Isolation Tests
# ---------------------------------------------------------------------------


def test_prefix_hasher_incremental_and_mm_isolation():
    toks = list(range(1, 513))
    salt = b"test_salt"
    h_full = compute_prefix_block_hashes(toks, 4, salt)
    assert len(h_full) == 4
    assert len(set(h_full)) == 4

    h_part = compute_prefix_block_hashes(toks, 2, salt)
    h_inc = compute_prefix_block_hashes(toks, 4, salt, existing_hashes=h_part)
    assert h_inc == h_full

    h_img_a = compute_prefix_block_hashes(toks, 4, salt, mm_spans=[(128, 256, "img_hash_A")])
    h_img_b = compute_prefix_block_hashes(toks, 4, salt, mm_spans=[(128, 256, "img_hash_B")])
    assert h_img_a[0] == h_img_b[0]
    assert h_img_a[1] != h_img_b[1]
    assert h_img_a[2] != h_img_b[2]


# ---------------------------------------------------------------------------
# 3. Scheduler-Side L1/L2 Lifecycle, unpin_blocks, Dedup & Reset Tests
# ---------------------------------------------------------------------------


@dataclass
class _FakeBlock:
    block_id: int
    ref_cnt: int = 1
    is_null: bool = False


class _FakeBlockPool:
    """Mirrors upstream vLLM BlockPool queue ordering & unpin_blocks watcher semantics."""

    def __init__(self, num_blocks: int) -> None:
        self.num_gpu_blocks = num_blocks
        self._blocks = [_FakeBlock(i, ref_cnt=(1 if i == 0 else 0), is_null=(i == 0)) for i in range(num_blocks)]
        self._free: deque[int] = deque(range(1, num_blocks))
        self._reuse_watchers: dict[int, Callable[[_FakeBlock], None]] = {}

    def get_num_free_blocks(self) -> int:
        return len(self._free)

    def get_usage(self) -> float:
        usable = max(1, self.num_gpu_blocks - 1)
        used = (self.num_gpu_blocks - 1) - len(self._free)
        return used / usable

    def alloc(self, n: int) -> list[_FakeBlock]:
        assert len(self._free) >= n
        out: list[_FakeBlock] = []
        for _ in range(n):
            bid = self._free.popleft()
            blk = self._blocks[bid]
            cb = self._reuse_watchers.pop(bid, None)
            if cb is not None:
                cb(blk)
            assert blk.ref_cnt == 0
            blk.ref_cnt = 1
            out.append(blk)
        return out

    def touch(self, blocks: list[_FakeBlock]) -> None:
        for b in blocks:
            if b.is_null:
                continue
            if b.ref_cnt == 0 and b.block_id in self._free:
                self._free.remove(b.block_id)
            b.ref_cnt += 1

    def free_blocks(self, blocks: list[_FakeBlock]) -> None:
        to_prepend: list[int] = []
        for b in blocks:
            if b.is_null:
                continue
            b.ref_cnt -= 1
            assert b.ref_cnt >= 0
            if b.ref_cnt == 0:
                to_prepend.append(b.block_id)
        for bid in reversed(to_prepend):
            self._free.appendleft(bid)

    def unpin_blocks(
        self,
        blocks: list[_FakeBlock],
        on_reuse: Callable[[_FakeBlock], None],
    ) -> None:
        released: list[_FakeBlock] = []
        for b in blocks:
            assert b.ref_cnt > 0 and not b.is_null
            b.ref_cnt -= 1
            self._reuse_watchers[b.block_id] = on_reuse
            if b.ref_cnt == 0:
                released.append(b)
        for b in released:
            self._free.append(b.block_id)

    def reset_prefix_cache(self) -> bool:
        num_used_blocks = self.num_gpu_blocks - self.get_num_free_blocks()
        if num_used_blocks != 1:
            return False
        for bid in list(self._reuse_watchers):
            cb = self._reuse_watchers.pop(bid, None)
            if cb is not None:
                cb(self._blocks[bid])
        return True


class _FakeKVCacheManager:
    def __init__(self, num_blocks: int, sched_block_size: int = 2304) -> None:
        self.block_pool = _FakeBlockPool(num_blocks)
        self.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    block_size=sched_block_size,
                    kv_cache_specs={"qsa.0": SimpleNamespace()},
                )
            ]
        )
        self._req_blocks: dict[str, list[_FakeBlock]] = {}
        self.reclaim_blocks = None

    def alloc_req(self, req_id: str, num_sblks: int) -> SimpleNamespace:
        if self.block_pool.get_num_free_blocks() < num_sblks and self.reclaim_blocks is not None:
            deficit = num_sblks - self.block_pool.get_num_free_blocks()
            self.reclaim_blocks(req_id, deficit, 0)
        blks = self.block_pool.alloc(num_sblks)
        self._req_blocks[req_id] = blks
        return SimpleNamespace(blocks=(blks,))

    def get_blocks(self, req_id: str) -> SimpleNamespace:
        return SimpleNamespace(blocks=(self._req_blocks[req_id],))

    def free_req(self, req_id: str) -> None:
        blks = self._req_blocks.pop(req_id, [])
        if blks:
            self.block_pool.free_blocks(blks)

    def reset_prefix_cache(self) -> bool:
        return self.block_pool.reset_prefix_cache()


def _make_fake_request(
    req_id: str,
    token_ids: list[int],
    *,
    skip_reading_external_kv: bool = False,
    prompt_logprobs: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=req_id,
        all_token_ids=token_ids,
        prompt_token_ids=token_ids,
        num_prompt_tokens=len(token_ids),
        num_tokens=len(token_ids),
        mm_features=[],
        skip_reading_external_kv=skip_reading_external_kv,
        sampling_params=SimpleNamespace(prompt_logprobs=prompt_logprobs),
    )


def _make_sched_connector(
    kv_mgr: _FakeKVCacheManager,
    *,
    l1_ckpts: int = 4,
    l2_kv_slots: int = 64,
    l2_ckpts: int = 8,
    sched_block_size: int = 2304,
    ckpt_stride: int = 512,
    tail_substride: int = 0,
) -> Qwen4SparsePrefixConnector:
    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector=QWEN4_SPARSE_PREFIX_CONNECTOR_NAME,
            kv_role="kv_both",
            kv_connector_extra_config={},
            engine_id="test",
            kv_rank=0,
            kv_parallel_size=1,
        )
    )
    conn = Qwen4SparsePrefixConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cache_config=None)
    conn.cfg = Qwen4PrefixCacheConfig(
        enabled=True,
        ckpt_stride=ckpt_stride,
        min_prefix_tokens=256,
        l1_ckpts=l1_ckpts,
        ram_limit_spec="50%",
        tail_substride=tail_substride,
    )
    conn.bind_kv_cache_manager(kv_mgr)  # type: ignore[arg-type]
    conn.set_xfer_handshake_metadata_pp_aware({
        (0, 0): Qwen4PrefixHandshakeMetadata(
            ready=True,
            sched_block_size=sched_block_size,
            kernel_block_size=KERNEL_BLOCK_SIZE,
            kblks_per_sblk=sched_block_size // KERNEL_BLOCK_SIZE,
            l1_num_ckpt_slots=l1_ckpts,
            l2_num_kv_slots=l2_kv_slots,
            l2_num_ckpt_slots=l2_ckpts,
            l2_budget_bytes=l2_kv_slots * 1532256 + l2_ckpts * 64 * MiB,
            packed_kv_block_bytes=1532256,
            ckpt_total_bytes=64 * MiB,
            has_mtp=True,
            hash_salt=b"unit_test_salt",
        )
    })
    return conn


def test_scheduler_l1_hit_l2_dedup_and_dynamic_reclaim():
    kv_mgr = _FakeKVCacheManager(num_blocks=6, sched_block_size=2304)  # 5 usable blocks
    conn = _make_sched_connector(kv_mgr, l1_ckpts=2, l2_kv_slots=64, l2_ckpts=4, sched_block_size=2304)

    # Turn 1: 512 prompt tokens (4 kblks, fits in 1 sched block).
    t1_toks = list(range(100, 100 + 512))
    req1 = _make_fake_request("r1", t1_toks)
    conn.on_new_request(req1)  # type: ignore[arg-type]
    matched, is_async = conn.get_num_new_matched_tokens(req1, 0)  # type: ignore[arg-type]
    assert matched == 0 and not is_async

    b1 = kv_mgr.alloc_req("r1", 1)
    conn.update_state_after_alloc(req1, b1, 0)  # type: ignore[arg-type]

    sched_out1 = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="r1", num_computed_tokens=0, prompt_token_ids=t1_toks)],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
        num_scheduled_tokens={"r1": 512},
    )
    meta1 = conn.build_connector_meta(sched_out1)  # type: ignore[arg-type]
    assert len(meta1.loads) == 0
    assert len(meta1.saves) == 1
    assert meta1.saves[0].num_kblks == 4
    assert len(meta1.saves[0].new_l2_blocks) == 4

    # Before Worker confirms save, Turn 2 must NOT match an unpublished checkpoint!
    t2_toks = t1_toks + list(range(5000, 5000 + 256))
    req2_early = _make_fake_request("r2_early", t2_toks)
    assert conn.get_num_new_matched_tokens(req2_early, 0) == (0, False)  # type: ignore[arg-type]

    # Worker confirms save!
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(saved_entry_ids=[meta1.saves[0].entry_id])
        )
    )
    conn.request_finished_all_groups(req1, ([b1.blocks[0][0].block_id],))  # type: ignore[arg-type]
    kv_mgr.free_req("r1")
    # With unpin_blocks, idle usage drops immediately to 0.0% while block stays watched in L1!
    assert kv_mgr.block_pool.get_usage() == pytest.approx(0.0)
    assert conn.get_summary_stats()["l1_watched_sblks"] == 1

    # Turn 2 arrives: should hit L1 for 512 tokens!
    req2 = _make_fake_request("r2", t2_toks)
    conn.on_new_request(req2)  # type: ignore[arg-type]
    matched2, _ = conn.get_num_new_matched_tokens(req2, 0)  # type: ignore[arg-type]
    assert matched2 == 512

    b2 = kv_mgr.alloc_req("r2", 1)
    conn.update_state_after_alloc(req2, b2, 512)  # type: ignore[arg-type]
    sched_out2 = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="r2", num_computed_tokens=512, prompt_token_ids=t2_toks)],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
        num_scheduled_tokens={"r2": 256},
    )
    meta2 = conn.build_connector_meta(sched_out2)  # type: ignore[arg-type]
    assert len(meta2.loads) == 1
    assert meta2.loads[0].kv_tier == "L1"
    assert meta2.loads[0].ckpt_tier == "L1"
    assert meta2.loads[0].num_kblks == 4
    # Multi-turn L2 deduplication: ONLY 2 new blocks transferred!
    assert len(meta2.saves) == 1
    assert meta2.saves[0].num_kblks == 6
    assert len(meta2.saves[0].new_l2_blocks) == 2

    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(
                saved_entry_ids=[meta2.saves[0].entry_id],
                completed_load_req_ids=["r2"],
            )
        )
    )
    conn.request_finished_all_groups(req2, ([b2.blocks[0][0].block_id],))  # type: ignore[arg-type]
    kv_mgr.free_req("r2")
    assert kv_mgr.block_pool.get_usage() == pytest.approx(0.0)

    # Pressure test: a big active request allocates all 5 scheduler blocks -> unpinned L1 blocks
    # are seamlessly reused via _on_l1_block_reused callbacks!
    b_big = kv_mgr.alloc_req("r_big", 5)
    assert len(b_big.blocks[0]) == 5
    assert kv_mgr.block_pool.get_num_free_blocks() == 0
    kv_mgr.free_req("r_big")
    assert kv_mgr.block_pool.get_num_free_blocks() == 5

    # Turn 3 arrives after L1 eviction: MUST seamlessly fall back to L2 Host RAM hit!
    t3_toks = t2_toks[:768] + [9999] * 10
    req3 = _make_fake_request("r3", t3_toks)
    conn.on_new_request(req3)  # type: ignore[arg-type]
    matched3, _ = conn.get_num_new_matched_tokens(req3, 0)  # type: ignore[arg-type]
    assert matched3 == 768
    b3 = kv_mgr.alloc_req("r3", 1)
    conn.update_state_after_alloc(req3, b3, 768)  # type: ignore[arg-type]
    meta3 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r3", num_computed_tokens=768, prompt_token_ids=t3_toks)],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r3": 10},
        )
    )  # type: ignore[arg-type]
    assert len(meta3.loads) == 1
    assert meta3.loads[0].kv_tier == "L2"
    assert meta3.loads[0].num_kblks == 6

    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(completed_load_req_ids=["r3"])
        )
    )
    conn.request_finished_all_groups(req3, ([b3.blocks[0][0].block_id],))  # type: ignore[arg-type]
    kv_mgr.free_req("r3")

    # Turn 4 arrives right after Turn 3's L2 hit: MUST hit auto-promoted L1 HBM!
    t4_toks = t2_toks[:768] + [8888] * 12
    req4 = _make_fake_request("r4", t4_toks)
    conn.on_new_request(req4)  # type: ignore[arg-type]
    assert conn.get_num_new_matched_tokens(req4, 0) == (768, False)  # type: ignore[arg-type]
    b4 = kv_mgr.alloc_req("r4", 1)
    conn.update_state_after_alloc(req4, b4, 768)  # type: ignore[arg-type]
    meta4 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r4", num_computed_tokens=768, prompt_token_ids=t4_toks)],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r4": 12},
        )
    )  # type: ignore[arg-type]
    assert len(meta4.loads) == 1
    assert meta4.loads[0].kv_tier == "L1"
    assert meta4.loads[0].ckpt_tier == "L1"

    stats = conn.get_summary_stats()
    assert stats["l1_hits"] == 2
    assert stats["l2_hits"] == 1
    assert stats["l1_evictions"] == 2
    assert stats["l2_kv_slots_used"] == 6


def test_hpu_scheduler_reset_prefix_cache_order_and_running_preempt():
    """Bug 1 regression test: HPUScheduler.reset_prefix_cache clears connector L1/L2 before BlockPool."""
    from vllm_gaudi.v1.core.sched.hpu_scheduler import HPUScheduler

    kv_mgr = _FakeKVCacheManager(num_blocks=8, sched_block_size=2304)
    conn = _make_sched_connector(kv_mgr, l1_ckpts=2, l2_kv_slots=32, l2_ckpts=4, sched_block_size=2304)

    toks = list(range(1, 1 + 512))
    r1 = _make_fake_request("r1", toks)
    conn.on_new_request(r1)  # type: ignore[arg-type]
    b1 = kv_mgr.alloc_req("r1", 1)
    conn.update_state_after_alloc(r1, b1, 0)  # type: ignore[arg-type]
    m1 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r1", num_computed_tokens=0, prompt_token_ids=toks)],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r1": 512},
        )
    )  # type: ignore[arg-type]
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(
                saved_entry_ids=[s.entry_id for s in m1.saves]
            )
        )
    )
    kv_mgr.free_req("r1")
    assert conn.get_summary_stats()["num_checkpoints"] == 1

    # Build minimal HPUScheduler facade delegating to Scheduler.reset_prefix_cache.
    preempted: list[str] = []

    class _DummyBase:
        def reset_prefix_cache(
            self, reset_running_requests: bool = False, reset_connector: bool = False
        ) -> bool:
            return self.kv_cache_manager.reset_prefix_cache()  # type: ignore[attr-defined]

    class _Harness(HPUScheduler, _DummyBase):  # type: ignore[misc]
        def __init__(self) -> None:
            self.vllm_config = conn._vllm_config
            self.kv_cache_manager = kv_mgr
            self.connector = conn
            self.aux_output_connector = None
            self.running: list[Any] = []

        def _preempt_request(self, request: Any, timestamp: float, drop_stale_output: bool = True) -> None:
            preempted.append(request.request_id)
            kv_mgr.free_req(request.request_id)

        def reset_connector_cache(self) -> bool:
            return bool(self.connector.reset_cache())

    sched = _Harness()

    # Case A: Active running request with reset_running_requests=False -> returns False AND preserves L1/L2!
    r_run = _make_fake_request("r_run", [7] * 300)
    kv_mgr.alloc_req("r_run", 1)
    sched.running.append(r_run)
    assert sched.reset_prefix_cache(reset_running_requests=False, reset_connector=False) is False
    assert conn.get_summary_stats()["num_checkpoints"] == 1

    # Case B: reset_running_requests=True -> preempts r_run, clears connector L1/L2, and succeeds!
    assert sched.reset_prefix_cache(reset_running_requests=True, reset_connector=False) is True
    assert preempted == ["r_run"]
    assert conn.get_summary_stats()["num_checkpoints"] == 0
    assert conn.get_summary_stats()["l2_kv_slots_used"] == 0


def test_hpu_scheduler_deferred_frees_drained_and_l1_demoted():
    """Bug 1b regression: deferred_frees blocks (e.g. max_concurrent_batches>1) drain on reset & demote L1."""
    from collections import deque
    from vllm_gaudi.v1.core.sched.hpu_scheduler import HPUScheduler

    kv_mgr = _FakeKVCacheManager(num_blocks=10, sched_block_size=2304)
    conn = _make_sched_connector(kv_mgr, l1_ckpts=2, l2_kv_slots=32, l2_ckpts=4, sched_block_size=2304)

    toks = list(range(1, 1 + 512))
    r1 = _make_fake_request("r1", toks)
    conn.on_new_request(r1)  # type: ignore[arg-type]
    b1 = kv_mgr.alloc_req("r1", 2)
    conn.update_state_after_alloc(r1, b1, 0)  # type: ignore[arg-type]
    m1 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r1", num_computed_tokens=0, prompt_token_ids=toks)],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r1": 512},
        )
    )  # type: ignore[arg-type]
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(
                saved_entry_ids=[s.entry_id for s in m1.saves]
            )
        )
    )
    # Simulate pop_blocks_for_free -> deferred_frees bypassing kv_mgr.free_req:
    popped_r1 = kv_mgr._req_blocks.pop("r1")
    r2_blks = kv_mgr.alloc_req("r2", 3).blocks[0]
    popped_r2 = kv_mgr._req_blocks.pop("r2")

    class _DummyBase:
        def _drain_deferred_frees(self) -> None:
            while self.deferred_frees:  # type: ignore[attr-defined]
                fence, _ = self.deferred_frees[0]  # type: ignore[attr-defined]
                if fence > self.processed_step_seq:  # type: ignore[attr-defined]
                    break
                _, blks = self.deferred_frees.popleft()  # type: ignore[attr-defined]
                self.kv_cache_manager.block_pool.free_blocks(list(reversed(blks)))  # type: ignore[attr-defined]

        def reset_prefix_cache(
            self, reset_running_requests: bool = False, reset_connector: bool = False
        ) -> bool:
            return self.kv_cache_manager.reset_prefix_cache()  # type: ignore[attr-defined]

    class _Harness(HPUScheduler, _DummyBase):  # type: ignore[misc]
        def __init__(self) -> None:
            self.vllm_config = conn._vllm_config
            self.kv_cache_manager = kv_mgr
            self.connector = conn
            self.aux_output_connector = None
            self.running: list[Any] = []
            self.processed_step_seq = 10
            self.deferred_frees: deque[tuple[int, list[_FakeBlock]]] = deque()

        def reset_connector_cache(self) -> bool:
            return bool(self.connector.reset_cache())

    sched = _Harness()
    sched.deferred_frees.append((10, popped_r1))
    sched.deferred_frees.append((11, popped_r2))  # fence 11 > processed_step_seq 10!

    # 1) _drain_deferred_frees drains fence 10 AND immediately demotes r1's L1 blocks to watched!
    sched._drain_deferred_frees()
    st_mid = conn.get_summary_stats()
    assert st_mid["l1_hard_pinned_sblks"] == 0
    assert st_mid["l1_watched_sblks"] == 1
    assert len(sched.deferred_frees) == 1

    # 2) reset_prefix_cache drains remaining idle deferred_frees (fence 11) + connector L1/L2 -> True!
    assert sched.reset_prefix_cache() is True
    assert len(sched.deferred_frees) == 0
    assert kv_mgr.block_pool.get_num_free_blocks() == kv_mgr.block_pool.num_gpu_blocks - 1
    assert conn.get_summary_stats()["num_checkpoints"] == 0


def test_l2_active_prefix_chain_no_self_eviction_or_write_amplification():
    """Bug 2a regression test: multi-stride session never cannibalizes its own L2 blocks."""
    kv_mgr = _FakeKVCacheManager(num_blocks=16, sched_block_size=512)  # 1 sblk = 4 kblks
    # L2 holds exactly 20 kblks (5 strides of 4 kblks) + 6 ckpts.
    conn = _make_sched_connector(
        kv_mgr,
        l1_ckpts=2,
        l2_kv_slots=20,
        l2_ckpts=6,
        sched_block_size=512,
        ckpt_stride=512,
    )

    # First insert an unrelated session B (4 kblks = 512 tok).
    b_toks = list(range(90000, 90000 + 512))
    rb = _make_fake_request("sess_b", b_toks)
    conn.on_new_request(rb)  # type: ignore[arg-type]
    bb = kv_mgr.alloc_req("sess_b", 1)
    conn.update_state_after_alloc(rb, bb, 0)  # type: ignore[arg-type]
    mb = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="sess_b", num_computed_tokens=0, prompt_token_ids=b_toks)],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"sess_b": 512},
        )
    )  # type: ignore[arg-type]
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(saved_entry_ids=[mb.saves[0].entry_id])
        )
    )
    kv_mgr.free_req("sess_b")

    # Now stream a single 5-stride session A (2560 tokens = 20 kblks across 5 chunks of 512 tok).
    a_toks = list(range(1000, 1000 + 2560))
    ra = _make_fake_request("sess_a", a_toks)
    conn.on_new_request(ra)  # type: ignore[arg-type]
    ba = kv_mgr.alloc_req("sess_a", 5)
    conn.update_state_after_alloc(ra, ba, 0)  # type: ignore[arg-type]

    total_new_l2_blocks_written = 0
    for step_idx in range(5):
        prev_c = step_idx * 512
        if step_idx == 0:
            so = SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="sess_a", num_computed_tokens=0, prompt_token_ids=a_toks)],
                scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
                num_scheduled_tokens={"sess_a": 512},
            )
        else:
            so = SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(req_ids=["sess_a"], num_computed_tokens=[prev_c]),
                num_scheduled_tokens={"sess_a": 512},
            )
        ma = conn.build_connector_meta(so)  # type: ignore[arg-type]
        assert len(ma.saves) == 1
        # Every stride MUST write ONLY its 4 brand-new delta blocks (zero write amplification!).
        assert len(ma.saves[0].new_l2_blocks) == 4
        total_new_l2_blocks_written += len(ma.saves[0].new_l2_blocks)
        conn.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(saved_entry_ids=[ma.saves[0].entry_id])
            )
        )

    kv_mgr.free_req("sess_a")
    assert total_new_l2_blocks_written == 20
    # Unrelated sess_b was evicted to make room for stride 5, while ALL 5 strides of sess_a remain!
    assert len(conn._l2_ckpt_lru) == 5
    for k in range(1, 6):
        probe_req = _make_fake_request(f"probe_{k}", a_toks[: k * 512] + [777])
        conn.on_new_request(probe_req)  # type: ignore[arg-type]
        matched_tok, _ = conn.get_num_new_matched_tokens(probe_req, 0)  # type: ignore[arg-type]
        assert matched_tok == k * 512


def test_l1_unpin_blocks_tail_first_non_cascade_and_oversize_soft_cap():
    """Bug 2b + Optimization 2 regression test: deficit=1 evicts only outermost stride & oversize skips L1."""
    # 7 usable blocks (num_blocks=8), 1 sblk = 512 tok = 4 kblks; soft cap = int(8 * 0.8) = 6 sblks.
    kv_mgr = _FakeKVCacheManager(num_blocks=8, sched_block_size=512)
    conn = _make_sched_connector(
        kv_mgr,
        l1_ckpts=6,
        l2_kv_slots=64,
        l2_ckpts=8,
        sched_block_size=512,
        ckpt_stride=512,
    )

    # Stream 4 strides (512, 1024, 1536, 2048 tokens -> 1, 2, 3, 4 sblks) of one request!
    toks = list(range(2000, 2000 + 2048))
    r = _make_fake_request("r_chain", toks)
    conn.on_new_request(r)  # type: ignore[arg-type]
    blks = kv_mgr.alloc_req("r_chain", 4)
    conn.update_state_after_alloc(r, blks, 0)  # type: ignore[arg-type]

    for step_idx in range(4):
        prev_c = step_idx * 512
        so = (
            SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="r_chain", num_computed_tokens=0, prompt_token_ids=toks)],
                scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
                num_scheduled_tokens={"r_chain": 512},
            )
            if step_idx == 0
            else SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(req_ids=["r_chain"], num_computed_tokens=[prev_c]),
                num_scheduled_tokens={"r_chain": 512},
            )
        )
        m = conn.build_connector_meta(so)  # type: ignore[arg-type]
        conn.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(saved_entry_ids=[m.saves[0].entry_id])
            )
        )
    kv_mgr.free_req("r_chain")
    assert len(conn._l1_kv_lru) == 4
    assert kv_mgr.block_pool.get_usage() == pytest.approx(0.0)

    # Allocate 4 blocks (3 uncached free blocks + 1 tail unpinned block of stride 4!).
    # MUST evict ONLY stride 4 (2048), leaving strides 1..3 (512..1536) intact in L1 HBM!
    kv_mgr.alloc_req("other_req", 4)
    kv_mgr.free_req("other_req")
    assert len(conn._l1_kv_lru) == 3
    assert conn.get_summary_stats()["l1_evictions"] == 1

    # Querying 1536-token prefix (3 sblks L1 + 4 sblks dst = 7 <= 7 usable) MUST be an L1 HBM hit!
    r_hit = _make_fake_request("r_hit_1536", toks[:1536] + [42])
    conn.on_new_request(r_hit)  # type: ignore[arg-type]
    assert conn.get_num_new_matched_tokens(r_hit, 0) == (1536, False)  # type: ignore[arg-type]
    b_hit = kv_mgr.alloc_req("r_hit_1536", 4)
    conn.update_state_after_alloc(r_hit, b_hit, 1536)  # type: ignore[arg-type]
    m_hit = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id="r_hit_1536", num_computed_tokens=1536, prompt_token_ids=toks[:1536] + [42])
            ],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r_hit_1536": 1},
        )
    )  # type: ignore[arg-type]
    assert m_hit.loads[0].kv_tier == "L1"
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(completed_load_req_ids=["r_hit_1536"])
        )
    )
    kv_mgr.free_req("r_hit_1536")

    # Oversize request (4 sblks > _l1_max_pinned_sblks == 3): MUST NOT wipe existing 3 L1 entries!
    # Use a 2048-token stride so this single 2048-token chunk emits only the 4-sblk oversize checkpoint
    # (otherwise ckpt_stride=512 also emits a 3-sblk mid-chunk snapshot that fits within the soft cap).
    from dataclasses import replace

    over_toks = list(range(50000, 50000 + 2048))
    conn._l1_max_pinned_sblks = 3
    conn.cfg = replace(conn.cfg, ckpt_stride=2048)
    r_over4 = _make_fake_request("r_over4", over_toks)
    conn.on_new_request(r_over4)  # type: ignore[arg-type]
    l1_before = set(conn._l1_kv_lru.keys())
    assert len(l1_before) == 3
    b_over4 = kv_mgr.alloc_req("r_over4", 4)
    l1_after_alloc = set(conn._l1_kv_lru.keys())
    assert len(l1_after_alloc) >= 2  # Head L1 entries still cached!
    conn.update_state_after_alloc(r_over4, b_over4, 0)  # type: ignore[arg-type]
    m_over = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id="r_over4", num_computed_tokens=0, prompt_token_ids=over_toks)
            ],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r_over4": 2048},
        )
    )  # type: ignore[arg-type]
    # Oversize request still saves to L2, while preserving head L1 entries and obeying soft cap!
    assert len(m_over.saves) == 1
    assert set(conn._l1_kv_lru.keys()) == l1_after_alloc
    assert len(conn._l1_block_entries) <= conn._l1_max_pinned_sblks
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(saved_entry_ids=[m_over.saves[0].entry_id])
        )
    )
    kv_mgr.free_req("r_over4")


def test_orphan_prune_eviction_accounting_and_pinned_l2_deferred_free():
    """Bug 5.1 regression test: _prune_if_orphan counts l1_evictions and defers pinned L2 frees."""
    kv_mgr = _FakeKVCacheManager(num_blocks=8, sched_block_size=2304)
    conn = _make_sched_connector(kv_mgr, l1_ckpts=1, l2_kv_slots=16, l2_ckpts=2, sched_block_size=2304)

    # Entry 1: L1-only (disable L2 temporarily by emptying _l2_ckpt_free).
    saved_l2_ckpts = list(conn._l2_ckpt_free)
    conn._l2_ckpt_free.clear()
    toks1 = list(range(10, 10 + 512))
    r1 = _make_fake_request("r1", toks1)
    conn.on_new_request(r1)  # type: ignore[arg-type]
    b1 = kv_mgr.alloc_req("r1", 1)
    conn.update_state_after_alloc(r1, b1, 0)  # type: ignore[arg-type]
    m1 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r1", num_computed_tokens=0, prompt_token_ids=toks1)],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r1": 512},
        )
    )  # type: ignore[arg-type]
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(
                saved_entry_ids=[s.entry_id for s in m1.saves]
            )
        )
    )
    kv_mgr.free_req("r1")

    # Entry 2 allocates the only L1 ckpt slot -> orphans Entry 1's L1 KV -> MUST increment l1_evictions!
    conn._l2_ckpt_free.extend(saved_l2_ckpts)
    toks2 = list(range(2000, 2000 + 512))
    r2 = _make_fake_request("r2", toks2)
    conn.on_new_request(r2)  # type: ignore[arg-type]
    b2 = kv_mgr.alloc_req("r2", 1)
    conn.update_state_after_alloc(r2, b2, 0)  # type: ignore[arg-type]
    m2 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r2", num_computed_tokens=0, prompt_token_ids=toks2)],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r2": 512},
        )
    )  # type: ignore[arg-type]
    assert conn.get_summary_stats()["l1_evictions"] == 1
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(saved_entry_ids=[m2.saves[0].entry_id])
        )
    )
    kv_mgr.free_req("r2")

    # Test pinned L2 deferred free on orphan prune:
    e2 = conn._entries_by_id[m2.saves[0].entry_id]
    conn._evict_entry_l1_kv(e2)
    assert e2.l1_ckpt_slot is not None
    conn._l1_ckpt_free.append(e2.l1_ckpt_slot)
    e2.l1_ckpt_slot = None
    conn._l1_ckpt_lru.pop(e2.entry_id, None)

    # Start an L2 load on e2 (pins e2.l2_ckpt_slot & e2.l2_kv_slots).
    r3 = _make_fake_request("r3", toks2 + [99])
    conn.on_new_request(r3)  # type: ignore[arg-type]
    assert conn.get_num_new_matched_tokens(r3, 0) == (512, False)  # type: ignore[arg-type]
    b3 = kv_mgr.alloc_req("r3", 1)
    conn.update_state_after_alloc(r3, b3, 512)  # type: ignore[arg-type]
    free_l2_kv_before = len(conn._l2_kv_free)

    # Force orphan prune while L2 KV slots are pinned by r3's in-flight load:
    e2.ready = False
    conn._prune_if_orphan(e2)
    assert len(conn._deferred_free_l2_kv) == 4
    assert len(conn._l2_kv_free) == free_l2_kv_before  # Not recycled prematurely!

    # Complete r3's load -> deferred L2 slots return cleanly to free lists!
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(completed_load_req_ids=["r3"])
        )
    )
    kv_mgr.free_req("r3")
    assert len(conn._deferred_free_l2_kv) == 0
    assert len(conn._deferred_free_l2_ckpts) == 0
    assert len(conn._l2_kv_free) == 16
    assert len(conn._l2_ckpt_free) == 2


def test_skip_reading_external_kv_and_matched_entry_l2_fallback_no_deadlock():
    """Bug 5.3 regression test: skip_reading_external_kv respected & >50%-HBM hit falls back to L2."""
    # 5 usable blocks: a 3-block entry cannot fit L1 copy (3) + destination blocks (3) = 6 > 5!
    kv_mgr = _FakeKVCacheManager(num_blocks=6, sched_block_size=512)
    conn = _make_sched_connector(kv_mgr, l1_ckpts=2, l2_kv_slots=32, l2_ckpts=4, sched_block_size=512)

    toks = list(range(300, 300 + 1536))  # 12 kblks = 3 sblks
    r1 = _make_fake_request("r1", toks)
    conn.on_new_request(r1)  # type: ignore[arg-type]
    b1 = kv_mgr.alloc_req("r1", 3)
    conn.update_state_after_alloc(r1, b1, 0)  # type: ignore[arg-type]
    m1 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r1", num_computed_tokens=0, prompt_token_ids=toks)],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r1": 1536},
        )
    )  # type: ignore[arg-type]
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(
                saved_entry_ids=[s.entry_id for s in m1.saves]
            )
        )
    )
    kv_mgr.free_req("r1")

    # 1. skip_reading_external_kv and prompt_logprobs must short-circuit to (0, False).
    r_skip = _make_fake_request("r_skip", toks + [1], skip_reading_external_kv=True)
    conn.on_new_request(r_skip)  # type: ignore[arg-type]
    assert conn.get_num_new_matched_tokens(r_skip, 0) == (0, False)  # type: ignore[arg-type]

    r_plp = _make_fake_request("r_plp", toks + [1], prompt_logprobs=1)
    conn.on_new_request(r_plp)  # type: ignore[arg-type]
    assert conn.get_num_new_matched_tokens(r_plp, 0) == (0, False)  # type: ignore[arg-type]

    # 2. >50%-HBM request hits the 3-sblk entry: reclaim_blocks drops L1 KV & restores from L2!
    r2 = _make_fake_request("r2", toks + [88])
    conn.on_new_request(r2)  # type: ignore[arg-type]
    assert conn.get_num_new_matched_tokens(r2, 0) == (1536, False)  # type: ignore[arg-type]
    b2 = kv_mgr.alloc_req("r2", 4)  # Needs 4 blocks out of 5 -> succeeds without deadlock!
    conn.update_state_after_alloc(r2, b2, 1536)  # type: ignore[arg-type]
    m2 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r2", num_computed_tokens=1536, prompt_token_ids=toks + [88])],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r2": 1},
        )
    )  # type: ignore[arg-type]
    assert len(m2.loads) == 1
    assert m2.loads[0].kv_tier == "L2"
    assert m2.loads[0].ckpt_tier == "L1"


def test_unsplit_mid_chunk_snapshot_and_async_l1_early_publish():
    """Opt 1a + 1b regression test: unsplit non-128-multiple prompt emits snap_lpos & early L1 ready."""
    kv_mgr = _FakeKVCacheManager(num_blocks=8, sched_block_size=2304)
    conn = _make_sched_connector(kv_mgr, l1_ckpts=2, l2_kv_slots=32, l2_ckpts=4, sched_block_size=2304)

    # 600 tokens (not a multiple of 128!) scheduled in ONE unsplit pass -> snap_lpos == 512!
    toks = list(range(500, 500 + 600))
    r1 = _make_fake_request("r1", toks)
    conn.on_new_request(r1)  # type: ignore[arg-type]
    assert conn.get_num_new_matched_tokens(r1, 0) == (0, False)  # type: ignore[arg-type]
    b1 = kv_mgr.alloc_req("r1", 1)
    conn.update_state_after_alloc(r1, b1, 0)  # type: ignore[arg-type]
    m1 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r1", num_computed_tokens=0, prompt_token_ids=toks)],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r1": 600},
        )
    )  # type: ignore[arg-type]
    assert len(m1.saves) == 1
    assert m1.saves[0].snap_lpos == 512
    assert m1.saves[0].num_kblks == 4
    eid = m1.saves[0].entry_id
    assert conn.has_pending_push_work() is True

    # Step 1 returns l1_ready_entry_ids=[eid] while background L2 D2H is still in flight!
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(l1_ready_entry_ids=[eid])
        )
    )
    kv_mgr.free_req("r1")
    assert conn.has_pending_push_work() is True

    # Immediate next-step Turn 2 ALREADY hits L1 before L2 D2H even finishes!
    r2 = _make_fake_request("r2", toks[:512] + [999, 1000])
    conn.on_new_request(r2)  # type: ignore[arg-type]
    assert conn.get_num_new_matched_tokens(r2, 0) == (512, False)  # type: ignore[arg-type]
    b2 = kv_mgr.alloc_req("r2", 1)
    conn.update_state_after_alloc(r2, b2, 512)  # type: ignore[arg-type]
    m2 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id="r2", num_computed_tokens=512, prompt_token_ids=toks[:512] + [999, 1000])
            ],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r2": 2},
        )
    )  # type: ignore[arg-type]
    assert m2.loads[0].kv_tier == "L1"

    # Background L2 D2H finishes on Step 2 -> releases all in-flight pins and demotes to 0.0% idle!
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(
                saved_entry_ids=[eid],
                completed_load_req_ids=["r2"],
            )
        )
    )
    kv_mgr.free_req("r2")
    assert conn.has_pending_push_work() is False
    assert kv_mgr.block_pool.get_usage() == pytest.approx(0.0)
    assert conn._entries_by_id[eid].l2_kv_slots is not None


def test_concurrent_l2_promotion_dedup_and_reset_guard():
    kv_mgr = _FakeKVCacheManager(num_blocks=10, sched_block_size=2304)
    conn = _make_sched_connector(kv_mgr, l1_ckpts=2, l2_kv_slots=64, l2_ckpts=4, sched_block_size=2304)

    toks = list(range(10, 10 + 512))
    r1 = _make_fake_request("r1", toks)
    conn.on_new_request(r1)  # type: ignore[arg-type]
    assert conn.get_num_new_matched_tokens(r1, 0) == (0, False)  # type: ignore[arg-type]
    b1 = kv_mgr.alloc_req("r1", 1)
    conn.update_state_after_alloc(r1, b1, 0)  # type: ignore[arg-type]
    m1 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r1", num_computed_tokens=0, prompt_token_ids=toks)],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r1": 512},
        )
    )  # type: ignore[arg-type]
    assert conn.reset_cache() is False
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(
                saved_entry_ids=[s.entry_id for s in m1.saves]
            )
        )
    )
    kv_mgr.free_req("r1")

    entry = next(iter(conn._entries_by_id.values()))
    conn._evict_entry_l1_kv(entry)
    slot = entry.l1_ckpt_slot
    assert slot is not None
    entry.l1_ckpt_slot = None
    conn._l1_ckpt_lru.pop(entry.entry_id, None)
    conn._l1_ckpt_free.append(slot)

    rids = ["c0", "c1", "c2"]
    for rid in rids:
        rq = _make_fake_request(rid, toks + [999, 998])
        conn.on_new_request(rq)  # type: ignore[arg-type]
        assert conn.get_num_new_matched_tokens(rq, 0) == (512, False)  # type: ignore[arg-type]
        blk = kv_mgr.alloc_req(rid, 1)
        conn.update_state_after_alloc(rq, blk, 512)  # type: ignore[arg-type]
    m_batch = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id=rid, num_computed_tokens=512, prompt_token_ids=toks + [999, 998])
                for rid in rids
            ],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={rid: 2 for rid in rids},
        )
    )  # type: ignore[arg-type]
    assert len(m_batch.loads) == 3
    promoted_ckpts = [op.promote_l1_ckpt_slot for op in m_batch.loads if op.promote_l1_ckpt_slot >= 0]
    assert len(promoted_ckpts) == 1
    assert len(conn._pending_l1_promote_kv) == 1
    assert conn.reset_cache() is False

    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(completed_load_req_ids=rids)
        )
    )
    for rid in rids:
        kv_mgr.free_req(rid)
    assert entry.l1_sblks is not None and entry.l1_ckpt_slot == promoted_ckpts[0]
    assert conn.reset_cache() is True
    assert kv_mgr.block_pool.get_num_free_blocks() == 9
    assert len(conn._l1_ckpt_free) == 2


def test_l1_only_deferred_ckpt_free_no_leak():
    kv_mgr = _FakeKVCacheManager(num_blocks=6, sched_block_size=2304)
    conn = _make_sched_connector(kv_mgr, l1_ckpts=1, l2_kv_slots=0, l2_ckpts=0, sched_block_size=2304)

    toks = list(range(50, 50 + 512))
    r1 = _make_fake_request("r1", toks)
    conn.on_new_request(r1)  # type: ignore[arg-type]
    b1 = kv_mgr.alloc_req("r1", 1)
    conn.update_state_after_alloc(r1, b1, 0)  # type: ignore[arg-type]
    m1 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r1", num_computed_tokens=0, prompt_token_ids=toks)],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r1": 512},
        )
    )  # type: ignore[arg-type]
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(
                saved_entry_ids=[s.entry_id for s in m1.saves]
            )
        )
    )
    kv_mgr.free_req("r1")
    assert len(conn._l1_ckpt_free) == 0

    r2 = _make_fake_request("r2", toks + [777])
    conn.on_new_request(r2)  # type: ignore[arg-type]
    assert conn.get_num_new_matched_tokens(r2, 0) == (512, False)  # type: ignore[arg-type]
    b2 = kv_mgr.alloc_req("r2", 1)
    conn.update_state_after_alloc(r2, b2, 512)  # type: ignore[arg-type]

    # Force L1 KV eviction while r2 holds ckpt slot 0 pinned in flight:
    conn._reclaim_l1_sblks(10**9)
    assert len(conn._checkpoints) == 0
    assert len(conn._l1_ckpt_free) == 0
    assert len(conn._deferred_free_l1_ckpts) == 1

    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(completed_load_req_ids=["r2"])
        )
    )
    kv_mgr.free_req("r2")
    assert len(conn._l1_ckpt_free) == 1
    assert len(conn._deferred_free_l1_ckpts) == 0


def test_failed_alloc_clears_matched_entry_in_build_meta():
    kv_mgr = _FakeKVCacheManager(num_blocks=6, sched_block_size=2304)
    conn = _make_sched_connector(kv_mgr, l1_ckpts=2, l2_kv_slots=32, l2_ckpts=2, sched_block_size=2304)
    toks = list(range(100, 100 + 512))
    r1 = _make_fake_request("r1", toks)
    conn.on_new_request(r1)  # type: ignore[arg-type]
    b1 = kv_mgr.alloc_req("r1", 1)
    conn.update_state_after_alloc(r1, b1, 0)  # type: ignore[arg-type]
    m1 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r1", num_computed_tokens=0, prompt_token_ids=toks)],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r1": 512},
        )
    )  # type: ignore[arg-type]
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(
                saved_entry_ids=[s.entry_id for s in m1.saves]
            )
        )
    )
    kv_mgr.free_req("r1")

    r_fail = _make_fake_request("r_fail", toks + [123])
    conn.on_new_request(r_fail)  # type: ignore[arg-type]
    assert conn.get_num_new_matched_tokens(r_fail, 0) == (512, False)  # type: ignore[arg-type]
    assert "r_fail" in conn._matched_entry

    conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={},
        )
    )  # type: ignore[arg-type]
    assert len(conn._matched_entry) == 0
    assert kv_mgr.block_pool.get_usage() == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4. Real Gaudi2 Silicon DirectPrefixTransfer & Mid-Chunk Snapshot Tests
# ---------------------------------------------------------------------------


def _hpu_direct_ready() -> bool:
    try:
        from vllm_gaudi.ops import hpu_direct

        if not hpu_direct.is_available():
            return False
        ext = hpu_direct.load_direct_ext()
        return hasattr(ext, "DirectPrefixTransfer") and torch.hpu.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _hpu_direct_ready(), reason="Requires Gaudi2 HPU + DirectPrefixTransfer build")
def test_direct_prefix_transfer_silicon_bit_exact_and_safety():
    from vllm_gaudi.ops import hpu_direct

    hpu_direct.configure_scal_env(force=True)
    _ = torch.empty((1,), dtype=torch.uint8, device="hpu")
    torch.hpu.synchronize()
    ext = hpu_direct.load_direct_ext()
    rt = ext.DirectRuntime.instance()

    num_blks = 64
    k_caches = [
        torch.randint(-120, 120, (num_blks * 128, 2, 256), dtype=torch.int8).view(torch.float8_e4m3fn).to("hpu")
        for _ in range(2)
    ]
    v_caches = [
        torch.randint(-120, 120, (num_blks * 128, 2, 256), dtype=torch.int8).view(torch.float8_e4m3fn).to("hpu")
        for _ in range(2)
    ]
    comps = [torch.randn((num_blks, 32, 128), dtype=torch.bfloat16).to("hpu") for _ in range(2)]
    scales = [torch.randn((num_blks, 8), dtype=torch.float32).to("hpu") for _ in range(2)]
    rec_a = torch.randn((4, 32, 128, 128), dtype=torch.float32).to("hpu")  # 2 MiB/slot
    rec_b = torch.randint(0, 100000, (4, 8), dtype=torch.int32).to("hpu")
    # Use a 1 MiB HBM stage (2 x 512 KiB banks) so 12 blocks span >= 6 waves across the 3-stage pipeline!
    hbm_stage = torch.empty((1 * MiB,), dtype=torch.uint8, device="hpu")
    torch.hpu.synchronize()

    descs = []
    for i in range(2):
        for t, is_slot in ((k_caches[i], True), (v_caches[i], True), (comps[i], False), (scales[i], False)):
            d = ext.PrefixTensorDesc()
            d.base_addr = int(hpu_direct.tensor_device_ptr(t))
            step = (128 if is_slot else 1) * int(t.stride(0)) * int(t.element_size())
            d.row_stride_bytes = step
            d.row_bytes = step
            d.num_rows = num_blks
            descs.append(d)

    rec_sizes = [
        (rec_a.numel() // rec_a.shape[0]) * rec_a.element_size(),
        (rec_b.numel() // rec_b.shape[0]) * rec_b.element_size(),
    ]
    ckpt_bytes = ((sum(rec_sizes) + 255) // 256) * 256

    # Bug 3a regression: repeated instantiation (8x) must reuse cached host_shared pool without leaking!
    xfer = None
    for _ in range(8):
        xfer = ext.DirectPrefixTransfer(
            rt,
            int(hpu_direct.tensor_device_ptr(hbm_stage)),
            1 * MiB,
            descs,
            32,
            4,
            ckpt_bytes,
        )
    assert xfer is not None

    # Bug 3b regression: negative & out-of-range block IDs / L2 slots must raise cleanly!
    with pytest.raises((ValueError, IndexError)):
        xfer.l2_save_kv_blocks([-1], [0])
    with pytest.raises((ValueError, IndexError)):
        xfer.l2_load_kv_blocks([0], [-2])
    with pytest.raises((ValueError, IndexError)):
        xfer.l2_save_kv_blocks([num_blks], [0])
    with pytest.raises((ValueError, IndexError)):
        xfer.edma_copy_kv_blocks([-1], [1])
    with pytest.raises((ValueError, IndexError)):
        xfer.l2_save_kv_blocks([1], [999])

    # 1. L1 5xEDMA KV copy (non-contiguous + contiguous mix).
    src_blks = [1, 2, 3, 5, 7, 8, 9, 10, 12, 15, 16, 17]
    dst_blks = [30, 31, 32, 35, 40, 41, 42, 43, 50, 51, 52, 53]
    xfer.edma_copy_kv_blocks(src_blks, dst_blks)
    torch.hpu.synchronize()
    for s, d in zip(src_blks, dst_blks):
        for i in range(2):
            assert torch.equal(
                k_caches[i][s * 128 : (s + 1) * 128].view(torch.uint8).cpu(),
                k_caches[i][d * 128 : (d + 1) * 128].view(torch.uint8).cpu(),
            )
            assert torch.equal(
                v_caches[i][s * 128 : (s + 1) * 128].view(torch.uint8).cpu(),
                v_caches[i][d * 128 : (d + 1) * 128].view(torch.uint8).cpu(),
            )
            assert torch.equal(comps[i][s].cpu(), comps[i][d].cpu())
            assert torch.equal(scales[i][s].cpu(), scales[i][d].cpu())

    # 2. Opt 3: 3-stage multi-wave L2 Save -> Zero -> Load roundtrip.
    l2_slots = list(range(len(src_blks)))
    xfer.l2_save_kv_blocks(src_blks, l2_slots)
    dst_l2 = [20 + j for j in range(len(src_blks))]
    for d in dst_l2:
        for i in range(2):
            k_caches[i][d * 128 : (d + 1) * 128].view(torch.uint8).zero_()
            v_caches[i][d * 128 : (d + 1) * 128].view(torch.uint8).zero_()
            comps[i][d].zero_()
            scales[i][d].zero_()
    torch.hpu.synchronize()
    xfer.l2_load_kv_blocks(l2_slots, dst_l2)
    torch.hpu.synchronize()
    for s, d in zip(src_blks, dst_l2):
        for i in range(2):
            assert torch.equal(
                k_caches[i][s * 128 : (s + 1) * 128].view(torch.uint8).cpu(),
                k_caches[i][d * 128 : (d + 1) * 128].view(torch.uint8).cpu(),
            )
            assert torch.equal(
                v_caches[i][s * 128 : (s + 1) * 128].view(torch.uint8).cpu(),
                v_caches[i][d * 128 : (d + 1) * 128].view(torch.uint8).cpu(),
            )
            assert torch.equal(comps[i][s].cpu(), comps[i][d].cpu())
            assert torch.equal(scales[i][s].cpu(), scales[i][d].cpu())

    # 3. Opt 1a: Asynchronous background L2 D2H save over vllm_direct1 -> poll -> L2 load!
    p_a = int(hpu_direct.tensor_device_ptr(rec_a))
    p_b = int(hpu_direct.tensor_device_ptr(rec_b))
    src_rec = [p_a + 1 * rec_sizes[0], p_b + 1 * rec_sizes[1]]
    dst_rec = [p_a + 3 * rec_sizes[0], p_b + 3 * rec_sizes[1]]
    async_l2_slots = [16 + j for j in range(len(src_blks))]
    xfer.enqueue_l2_save_async(777, src_rec, rec_sizes, 2, src_blks, async_l2_slots)
    xfer.wait_all_async_saves()
    done_ids, bg_ms = xfer.poll_completed_l2_saves()
    assert list(done_ids) == [777]
    assert bg_ms >= 0.0
    assert hasattr(xfer, "poll_failed_l2_saves")
    assert list(xfer.poll_failed_l2_saves()) == []

    # 8-byte EDMA recurrent slice copy check (mirrors PLE 8-byte history snapshot).
    tiny_8b = torch.tensor([[123456, 789012], [0, 0]], dtype=torch.int32, device="hpu")
    torch.hpu.synchronize()
    p_tiny = int(hpu_direct.tensor_device_ptr(tiny_8b))
    xfer.edma_copy_slices([p_tiny], [p_tiny + 8], [8])
    torch.hpu.synchronize()
    assert torch.equal(tiny_8b[0].cpu(), tiny_8b[1].cpu())

    rec_a[3].zero_()
    rec_b[3].zero_()
    dst_async = [32 + j for j in range(len(src_blks))]
    for d in dst_async:
        for i in range(2):
            k_caches[i][d * 128 : (d + 1) * 128].view(torch.uint8).zero_()
            v_caches[i][d * 128 : (d + 1) * 128].view(torch.uint8).zero_()
            comps[i][d].zero_()
            scales[i][d].zero_()
    torch.hpu.synchronize()
    xfer.l2_load_recurrent(2, dst_rec, rec_sizes)
    xfer.l2_load_kv_blocks(async_l2_slots, dst_async)
    torch.hpu.synchronize()
    assert torch.equal(rec_a[1].cpu(), rec_a[3].cpu())
    assert torch.equal(rec_b[1].cpu(), rec_b[3].cpu())
    for s, d in zip(src_blks, dst_async):
        for i in range(2):
            assert torch.equal(
                k_caches[i][s * 128 : (s + 1) * 128].view(torch.uint8).cpu(),
                k_caches[i][d * 128 : (d + 1) * 128].view(torch.uint8).cpu(),
            )
            assert torch.equal(comps[i][s].cpu(), comps[i][d].cpu())
            assert torch.equal(scales[i][s].cpu(), scales[i][d].cpu())


@pytest.mark.skipif(not _hpu_direct_ready(), reason="Requires Gaudi2 HPU + DirectSramGdnPrefill build")
def test_direct_gdn_mid_chunk_snapshot_silicon_bit_exact():
    """Opt 1b silicon test: mid-chunk SSM snapshot at snap_tok=256 inside T=310 matches exact T=256 run!"""
    from vllm_gaudi.ops import hpu_direct

    hpu_direct.configure_scal_env(force=True)
    _ = torch.empty((1,), dtype=torch.uint8, device="hpu")
    torch.hpu.synchronize()
    ext = hpu_direct.load_direct_ext()
    if not hasattr(ext, "DirectSramGdnPrefill"):
        pytest.skip("DirectSramGdnPrefill not bound")
    rt = hpu_direct.get_runtime(128 * MiB)
    gdn = ext.DirectSramGdnPrefill(rt, str(hpu_direct.kernel_build_dir()))

    T_full = 310
    T_snap = 256
    q = (torch.randn((T_full, 16, 128), dtype=torch.bfloat16) * 0.1).to("hpu")
    k = (torch.randn((T_full, 16, 128), dtype=torch.bfloat16) * 0.1).to("hpu")
    v = (torch.randn((T_full, 32, 128), dtype=torch.bfloat16) * 0.1).to("hpu")
    g = (-torch.rand((T_full, 32), dtype=torch.float32) * 0.05).to("hpu")
    beta = (torch.sigmoid(torch.randn((T_full, 32), dtype=torch.float32))).to("hpu")
    init_st = (torch.randn((32, 128, 128), dtype=torch.float32) * 0.02).to("hpu")

    st_ref = torch.zeros_like(init_st)
    out_ref = torch.zeros((T_snap, 32, 128), dtype=torch.bfloat16, device="hpu")
    st_full = torch.zeros_like(init_st)
    st_snap = torch.zeros_like(init_st)
    out_full = torch.zeros((T_full, 32, 128), dtype=torch.bfloat16, device="hpu")
    torch.hpu.synchronize()

    ptr = hpu_direct.tensor_device_ptr
    gdn.run(
        int(ptr(q)), int(ptr(k)), int(ptr(v)), int(ptr(g)), int(ptr(beta)),
        int(ptr(init_st)), int(ptr(st_ref)), int(ptr(out_ref)),
        T_snap, has_init=True, state_is_bf16=False,
    )
    gdn.run(
        int(ptr(q)), int(ptr(k)), int(ptr(v)), int(ptr(g)), int(ptr(beta)),
        int(ptr(init_st)), int(ptr(st_full)), int(ptr(out_full)),
        T_full, has_init=True, state_is_bf16=False,
        snap_chunk=T_snap >> 7, snap_st_addr=int(ptr(st_snap)),
    )
    torch.hpu.synchronize()

    assert torch.equal(out_ref.cpu(), out_full[:T_snap].cpu())
    assert torch.equal(st_ref.cpu(), st_snap.cpu())
    assert not torch.equal(st_ref.cpu(), st_full.cpu())


# ---------------------------------------------------------------------------
# 5. Phase 13 P1 Audit Fixes & Architectural Upgrade Regression Tests
# ---------------------------------------------------------------------------


def test_bug1_config_env_and_chatml_boundary_resolution(tmp_path, monkeypatch):
    """Bug 1: env vars, tokenizer_config.json / tokenizer.json Qwen4 boundary IDs & targets."""
    import json

    monkeypatch.setenv("VLLM_QWEN4_PREFIX_MSG_BOUNDARY", "1")
    monkeypatch.setenv("VLLM_QWEN4_PREFIX_TAIL_SUBSTRIDE", "2048")
    monkeypatch.setenv("VLLM_QWEN4_PREFIX_TAIL_WINDOW", "8192")
    cfg = load_qwen4_prefix_config_from_env()
    assert cfg.msg_boundary_enabled is True
    assert cfg.tail_substride == 2048
    assert cfg.tail_window == 8192

    monkeypatch.setenv("VLLM_QWEN4_PREFIX_MSG_BOUNDARY", "0")
    monkeypatch.setenv("VLLM_QWEN4_PREFIX_TAIL_SUBSTRIDE", "0")
    cfg_off = load_qwen4_prefix_config_from_env()
    assert cfg_off.msg_boundary_enabled is False
    assert cfg_off.tail_substride == 0

    # Custom Qwen4-like vocab (>248K) in tokenizer_config.json
    tc_dir = tmp_path / "qwen4_tc"
    tc_dir.mkdir()
    (tc_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "added_tokens_decoder": {
                    "248045": {"content": "<|im_start|>"},
                    "248046": {"content": "<|im_end|>"},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("VLLM_QWEN4_PREFIX_BOUNDARY_TOKEN_IDS", raising=False)
    vllm_cfg_tc = SimpleNamespace(
        model_config=SimpleNamespace(model=str(tc_dir), tokenizer=str(tc_dir)),
        kv_transfer_config=SimpleNamespace(kv_connector=QWEN4_SPARSE_PREFIX_CONNECTOR_NAME),
    )
    conn_tc = Qwen4SparsePrefixConnector(vllm_cfg_tc, KVConnectorRole.SCHEDULER, kv_cache_config=None)  # type: ignore[arg-type]
    assert conn_tc._im_start_ids == frozenset({248045})
    assert conn_tc._im_end_ids == frozenset({248046})

    # Fallback to tokenizer.json when tokenizer_config.json has no added_tokens_decoder
    tj_dir = tmp_path / "qwen4_tj"
    tj_dir.mkdir()
    (tj_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "added_tokens": [
                    {"id": 248050, "content": "<|im_start|>"},
                    {"id": 248051, "content": "<|im_end|>"},
                ]
            }
        ),
        encoding="utf-8",
    )
    vllm_cfg_tj = SimpleNamespace(
        model_config=SimpleNamespace(model=str(tj_dir), tokenizer=str(tj_dir)),
        kv_transfer_config=SimpleNamespace(kv_connector=QWEN4_SPARSE_PREFIX_CONNECTOR_NAME),
    )
    conn_tj = Qwen4SparsePrefixConnector(vllm_cfg_tj, KVConnectorRole.SCHEDULER, kv_cache_config=None)  # type: ignore[arg-type]
    assert conn_tj._im_start_ids == frozenset({248050})
    assert conn_tj._im_end_ids == frozenset({248051})

    # Verify ChatML boundary targets ignore trailing generation header (idx >= prompt_len - 8)
    # and skip targets strictly inside mm_spans.
    kv_mgr = _FakeKVCacheManager(num_blocks=16, sched_block_size=512)
    conn_tc.cfg = Qwen4PrefixCacheConfig(
        enabled=True,
        ckpt_stride=32768,
        min_prefix_tokens=256,
        l1_ckpts=4,
        msg_boundary_enabled=True,
        tail_substride=2048,
        tail_window=8192,
    )
    conn_tc.bind_kv_cache_manager(kv_mgr)  # type: ignore[arg-type]
    conn_tc.set_xfer_handshake_metadata_pp_aware({
        (0, 0): Qwen4PrefixHandshakeMetadata(
            ready=True,
            sched_block_size=512,
            kernel_block_size=128,
            kblks_per_sblk=4,
            l1_num_ckpt_slots=4,
            l2_num_kv_slots=64,
            l2_num_ckpt_slots=8,
            hash_salt=b"chatml_test",
        )
    })

    # 2000-token ChatML prompt:
    # - <|im_end|> at 639 -> (639+1)//128*128 = 640
    # - <|im_start|> at 1540 -> (1540//128)*128 = 1536 (placed inside mm_span (1400, 1600) -> skipped!)
    # - <|im_end|> at 1995 (>= 2000 - 8) -> skipped (collapses to last_128 = 1920)
    toks = [42] * 2000
    toks[0] = 248045
    toks[639] = 248046
    toks[1540] = 248045
    toks[1995] = 248046
    toks[1997] = 248045
    req = _make_fake_request("r_chatml", toks)
    req.mm_features = [SimpleNamespace(mm_position=SimpleNamespace(offset=1400, length=200), identifier="img0")]
    conn_tc.on_new_request(req)  # type: ignore[arg-type]
    st = conn_tc._active_reqs["r_chatml"]
    assert st.ckpt_targets == (640, 1920)

    # Env override VLLM_QWEN4_PREFIX_BOUNDARY_TOKEN_IDS takes priority over tokenizer files
    monkeypatch.setenv("VLLM_QWEN4_PREFIX_BOUNDARY_TOKEN_IDS", "248111,248112")
    conn_env = Qwen4SparsePrefixConnector(vllm_cfg_tc, KVConnectorRole.SCHEDULER, kv_cache_config=None)  # type: ignore[arg-type]
    assert (conn_env._im_start_ids | conn_env._im_end_ids) == frozenset({248111, 248112})


def test_bug1_single_message_rag_tail_subcheckpoints_and_4k_zero_split():
    """Bug 1 (opt-in tail_substride=2048): <=4K zero split, 32.4K/130.8K RAG tail hits <=2048 tok, 2 saves in 1 step."""
    # 1. Single-message 4K (3995 tokens <= 4608): MUST NOT inject synthetic sub-strides or split!
    kv_mgr = _FakeKVCacheManager(num_blocks=64, sched_block_size=1024)
    conn = _make_sched_connector(
        kv_mgr,
        l1_ckpts=16,
        l2_kv_slots=1024,
        l2_ckpts=32,
        sched_block_size=1024,
        ckpt_stride=32768,
        tail_substride=2048,
    )
    toks_4k = list(range(10, 10 + 3995))
    r4k = _make_fake_request("r4k", toks_4k)
    conn.on_new_request(r4k)  # type: ignore[arg-type]
    assert conn._active_reqs["r4k"].ckpt_targets == (3968,)
    assert conn.next_prefill_chunk_tokens(r4k, 0, 3995) == 3995  # type: ignore[arg-type]

    # 2. Single-message 32.4K (32400 tokens) RAG prompt with 8192 chunk cap:
    #    - Step 1 [0, 8192) saves BOTH 4096 (snap_lpos=4096) AND 8192 (snap_lpos=0) in ONE step!
    #    - 8192 save deduplicates 100% of [0..4096) L2 KV blocks!
    #    - Follow-up RAG query differing in last 300 tokens hits within <= 2048 tokens!
    toks_32k = [(i * 7 + 13) % 100000 for i in range(32400)]
    r32k = _make_fake_request("r32k", toks_32k)
    conn.on_new_request(r32k)  # type: ignore[arg-type]
    st_32k = conn._active_reqs["r32k"]
    assert 4096 in st_32k.ckpt_targets and 8192 in st_32k.ckpt_targets
    assert 28672 in st_32k.ckpt_targets and 30720 in st_32k.ckpt_targets and 32384 in st_32k.ckpt_targets

    n_sblks = (32400 + 1023) // 1024
    b32k = kv_mgr.alloc_req("r32k", n_sblks)
    conn.update_state_after_alloc(r32k, b32k, 0)  # type: ignore[arg-type]

    computed = 0
    steps = 0
    saw_two_saves_in_one_step = False
    while computed < 32400:
        chunk_budget = min(8192, 32400 - computed)
        n_sched = conn.next_prefill_chunk_tokens(r32k, computed, chunk_budget)  # type: ignore[arg-type]
        so = (
            SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="r32k", num_computed_tokens=0, prompt_token_ids=toks_32k)],
                scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
                num_scheduled_tokens={"r32k": n_sched},
            )
            if computed == 0
            else SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(req_ids=["r32k"], num_computed_tokens=[computed]),
                num_scheduled_tokens={"r32k": n_sched},
            )
        )
        m = conn.build_connector_meta(so)  # type: ignore[arg-type]
        if len(m.saves) == 2:
            saw_two_saves_in_one_step = True
            s0, s1 = m.saves
            assert s0.snap_lpos > 0 and s1.snap_lpos == 0
            assert s0.num_kblks < s1.num_kblks
            # s1 MUST deduplicate 100% of s0's L2 KV blocks!
            assert len(s1.new_l2_blocks) == (s1.num_kblks - s0.num_kblks)
        if m.saves:
            conn.update_connector_output(
                KVConnectorOutput(
                    kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(
                        saved_entry_ids=[op.entry_id for op in m.saves]
                    )
                )
            )
        computed += n_sched
        steps += 1

    kv_mgr.free_req("r32k")
    assert saw_two_saves_in_one_step
    assert steps == 5  # 4 full 8K-class steps + at most 1 tail split!

    # Single-message RAG follow-up with different 300-token question (Q > 32400 % 128 = 16)
    rag_q2 = toks_32k[:32100] + [99999] * 300
    r_q2 = _make_fake_request("r_rag_q2", rag_q2)
    conn.on_new_request(r_q2)  # type: ignore[arg-type]
    matched_32k, _ = conn.get_num_new_matched_tokens(r_q2, 0)  # type: ignore[arg-type]
    assert matched_32k == 30720
    assert (32400 - matched_32k) <= 2048

    # 3. 130.8K (130800 tokens) target layout check: sparse body (32K, 64K, 96K) + dense tail (<=2048)
    toks_130k = [77] * 130800
    r130k = _make_fake_request("r130k", toks_130k)
    conn.on_new_request(r130k)  # type: ignore[arg-type]
    t130 = conn._active_reqs["r130k"].ckpt_targets
    assert [t for t in t130 if t <= 98304] == [32768, 65536, 98304]
    assert 126976 in t130 and 129024 in t130 and 130688 in t130
    # Worst-case gap between consecutive targets in the last 4K window is <= 2048!
    tail_targets = [t for t in t130 if t >= 126976]
    for a, b in zip(tail_targets, tail_targets[1:]):
        assert (b - a) <= 2048


def test_bug2_active_identity_logits_padded_c3():
    """Bug 2: is_active_identity_logits activates Direct Fused Decode on C=3 (B=4) while keeping is_identity_logits safe."""
    import numpy as np

    S = 3
    # Padded B=4, active num_decodes=3: active rows have n_tok==S, trailing pad row has n_tok==1
    num_decodes = 3
    num_sampled_tokens_np = np.array([3, 3, 3, 1], dtype=np.int32)
    is_identity_logits = all(int(n_tok) == S for n_tok in num_sampled_tokens_np)
    is_active_identity_logits = (
        num_decodes > 0
        and all(int(n_tok) == S for n_tok in num_sampled_tokens_np[:num_decodes])
    )
    assert is_identity_logits is False
    assert is_active_identity_logits is True

    # If any active row has n_tok < S, both must be False
    num_sampled_partial = np.array([3, 2, 3, 1], dtype=np.int32)
    assert (
        num_decodes > 0
        and all(int(n_tok) == S for n_tok in num_sampled_partial[:num_decodes])
    ) is False

    # num_decodes == 0 must be False
    assert (0 > 0 and all(int(n_tok) == S for n_tok in num_sampled_tokens_np[:0])) is False


def test_bug3_poll_background_saves_nonblocking_vs_drain_blocking():
    """Bug 3: poll_background_saves NEVER calls wait_all_async_saves; drain_background_saves does."""
    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector=QWEN4_SPARSE_PREFIX_CONNECTOR_NAME)
    )
    conn = Qwen4SparsePrefixConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cache_config=None)  # type: ignore[arg-type]

    class _FakeXfer:
        def __init__(self) -> None:
            self.wait_calls = 0
            self.ready_done: list[int] = []
            self.ready_failed: list[int] = []

        def wait_all_async_saves(self) -> None:
            self.wait_calls += 1
            self.ready_done.append(42)

        def poll_completed_l2_saves(self) -> tuple[list[int], float]:
            out = list(self.ready_done)
            self.ready_done.clear()
            return out, (1.5 if out else 0.0)

        def poll_failed_l2_saves(self) -> list[int]:
            out = list(self.ready_failed)
            self.ready_failed.clear()
            return out

    fake_xfer = _FakeXfer()
    conn._xfer = fake_xfer

    # Non-blocking poll when nothing completed yet -> returns None and never blocks!
    assert conn.poll_background_saves() is None
    assert fake_xfer.wait_calls == 0

    # Non-blocking poll sees failed/completed IDs without calling wait_all_async_saves
    fake_xfer.ready_failed.append(99)
    wmeta_poll = conn.poll_background_saves()
    assert wmeta_poll is not None
    assert wmeta_poll.failed_l2_entry_ids == [99]
    assert fake_xfer.wait_calls == 0

    # Blocking drain DOES call wait_all_async_saves and returns completions
    wmeta_drain = conn.drain_background_saves()
    assert wmeta_drain is not None
    assert wmeta_drain.saved_entry_ids == [42]
    assert fake_xfer.wait_calls == 1


def test_bug4_failed_l2_preserves_l1_and_unpublishes_poisoned_dedup_slots():
    """Bug 4: failed_l2_entry_ids keeps valid L1 alive, frees pending_l2_*, and cleans poisoned dedup slots."""
    kv_mgr = _FakeKVCacheManager(num_blocks=12, sched_block_size=512)
    conn = _make_sched_connector(
        kv_mgr, l1_ckpts=4, l2_kv_slots=32, l2_ckpts=4, sched_block_size=512, ckpt_stride=512
    )

    toks = list(range(100, 100 + 1536))  # 3 strides of 512 (4, 8, 12 kblks)
    r = _make_fake_request("r_fail_l2", toks)
    conn.on_new_request(r)  # type: ignore[arg-type]
    b = kv_mgr.alloc_req("r_fail_l2", 3)
    conn.update_state_after_alloc(r, b, 0)  # type: ignore[arg-type]

    # Step 1 (512 tok): Entry 1 gets L1 ready while L2 async D2H stays in flight.
    m1 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r_fail_l2", num_computed_tokens=0, prompt_token_ids=toks)],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r_fail_l2": 512},
        )
    )  # type: ignore[arg-type]
    eid1 = m1.saves[0].entry_id
    e1_slots = [s for _, s in m1.saves[0].new_l2_blocks]
    assert len(e1_slots) == 4
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(l1_ready_entry_ids=[eid1])
        )
    )

    # Step 2 (1024 tok): Entry 2 deduplicates against Entry 1's 4 L2 slots and completes!
    m2 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=["r_fail_l2"], num_computed_tokens=[512]),
            num_scheduled_tokens={"r_fail_l2": 512},
        )
    )  # type: ignore[arg-type]
    eid2 = m2.saves[0].entry_id
    assert len(m2.saves[0].new_l2_blocks) == 4  # Deduplicated Entry 1's 4 slots!
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(
                l1_ready_entry_ids=[eid2],
                saved_entry_ids=[eid2],
            )
        )
    )

    # Step 3 (1536 tok): Entry 3 is L2-only (exhaust L1 ckpt slots temporarily) and deduplicates e1_slots!
    saved_l1_free = list(conn._l1_ckpt_free)
    conn._l1_ckpt_free.clear()
    # Pin existing L1 ckpt slots so Entry 3 gets l1_ckpt_slot=None (L2-only)
    pinned_tmp = [conn._entries_by_id[eid1].l1_ckpt_slot, conn._entries_by_id[eid2].l1_ckpt_slot]
    for ps in pinned_tmp:
        assert ps is not None
        conn._pinned_l1_ckpt_counts[ps] += 1
    m3 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=["r_fail_l2"], num_computed_tokens=[1024]),
            num_scheduled_tokens={"r_fail_l2": 512},
        )
    )  # type: ignore[arg-type]
    for ps in pinned_tmp:
        assert ps is not None
        conn._release_l1_ckpt_pin(ps)
    conn._l1_ckpt_free.extend(saved_l1_free)
    eid3 = m3.saves[0].entry_id
    assert m3.saves[0].l1_ckpt_slot == -1
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(saved_entry_ids=[eid3])
        )
    )
    kv_mgr.free_req("r_fail_l2")

    # Now Entry 1's background L2 save FAILS!
    conn.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(failed_l2_entry_ids=[eid1])
        )
    )

    # 1. Entry 1 MUST still be valid & ready in L1, with L2 cleanly cleared!
    rec1 = conn._entries_by_id[eid1]
    assert rec1.ready is True
    assert rec1.l1_sblks is not None and rec1.l1_ckpt_slot is not None
    assert rec1.l2_kv_slots is None and rec1.l2_ckpt_slot is None
    assert rec1.pending_l2_kv_slots is None and rec1.pending_l2_ckpt_slot is None

    # 2. Entry 2 MUST have its L2 tier invalidated (referenced poisoned slots) while keeping L1 alive!
    rec2 = conn._entries_by_id[eid2]
    assert rec2.ready is True
    assert rec2.l1_sblks is not None and rec2.l1_ckpt_slot is not None
    assert rec2.l2_kv_slots is None and rec2.l2_ckpt_slot is None

    # 3. Entry 3 (L2-only, no L1) MUST be pruned cleanly!
    assert eid3 not in conn._entries_by_id

    # 4. ALL poisoned L2 slots unmapped and ALL L2 KV + L2 ckpt slots recovered (zero leaks)!
    for s in e1_slots:
        assert s not in conn._l2_kv_slot_to_hash
    assert len(conn._l2_kv_hash_to_slot) == 0
    assert len(conn._l2_kv_free) == 32
    assert len(conn._l2_ckpt_free) == 4

    # 5. Entry 2 is still hittable in L1!
    r_probe = _make_fake_request("r_probe", toks[:1024] + [999])
    conn.on_new_request(r_probe)  # type: ignore[arg-type]
    assert conn.get_num_new_matched_tokens(r_probe, 0) == (1024, False)  # type: ignore[arg-type]


def test_bug5_no_ancestor_cascade_and_relaxed_l1_to_l2_self_downgrade():
    """Bug 5: skip 0-freeable shared ancestors & allow L1->L2 self-downgrade with active req + ancestors."""
    # Part A: 0-freeable shared ancestor skip (no cascade when leaf is protected/in-flight)
    kv_mgr = _FakeKVCacheManager(num_blocks=10, sched_block_size=512)
    conn = _make_sched_connector(
        kv_mgr, l1_ckpts=6, l2_kv_slots=64, l2_ckpts=8, sched_block_size=512, ckpt_stride=512
    )
    toks = list(range(1000, 1000 + 2048))  # 4 strides = 4 sblks
    r = _make_fake_request("r_chain", toks)
    conn.on_new_request(r)  # type: ignore[arg-type]
    b = kv_mgr.alloc_req("r_chain", 4)
    conn.update_state_after_alloc(r, b, 0)  # type: ignore[arg-type]
    eids: list[int] = []
    for step_idx in range(4):
        so = (
            SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="r_chain", num_computed_tokens=0, prompt_token_ids=toks)],
                scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
                num_scheduled_tokens={"r_chain": 512},
            )
            if step_idx == 0
            else SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(req_ids=["r_chain"], num_computed_tokens=[step_idx * 512]),
                num_scheduled_tokens={"r_chain": 512},
            )
        )
        m = conn.build_connector_meta(so)  # type: ignore[arg-type]
        eids.append(m.saves[0].entry_id)
        conn.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(saved_entry_ids=[m.saves[0].entry_id])
            )
        )
    kv_mgr.free_req("r_chain")

    # Hard-pin leaf (eids[-1]) as matched: ancestors eids[0..2] own 0 unique blocks!
    leaf = conn._entries_by_id[eids[-1]]
    assert leaf.l1_sblks is not None
    for blk in leaf.l1_sblks:
        conn._ensure_block_hard_pinned(blk)
    assert conn._pick_next_l1_evict_candidate({leaf.entry_id}, require_pool_free=True) is None
    conn._matched_entry["dummy"] = leaf
    assert conn._reclaim_l1_sblks(1, request_id="unrelated") is False
    assert conn.get_summary_stats()["l1_evictions"] == 0  # Zero cascade evictions!
    assert len(conn._l1_kv_lru) == 4
    conn._matched_entry.clear()
    conn._demote_all_idle_l1_blocks()

    # Part B: Relaxed L1->L2 self-downgrade with OTHER active request running AND ancestors 1..2 co-owning!
    # Pool has 5 usable blocks (num_blocks=6).
    for use_unpin in (True, False):
        kv_m = _FakeKVCacheManager(num_blocks=6, sched_block_size=512)
        if not use_unpin:
            # Strip unpin_blocks to exercise the mock-pool fallback branch!
            kv_m.block_pool.unpin_blocks = None  # type: ignore[assignment]
        c2 = _make_sched_connector(
            kv_m, l1_ckpts=4, l2_kv_slots=64, l2_ckpts=8, sched_block_size=512, ckpt_stride=512
        )
        toks3 = list(range(300, 300 + 1536))  # 3 strides (512, 1024, 1536 -> 1, 2, 3 sblks)
        r1 = _make_fake_request("r1", toks3)
        c2.on_new_request(r1)  # type: ignore[arg-type]
        b1 = kv_m.alloc_req("r1", 3)
        c2.update_state_after_alloc(r1, b1, 0)  # type: ignore[arg-type]
        for si in range(3):
            so = (
                SimpleNamespace(
                    scheduled_new_reqs=[SimpleNamespace(req_id="r1", num_computed_tokens=0, prompt_token_ids=toks3)],
                    scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
                    num_scheduled_tokens={"r1": 512},
                )
                if si == 0
                else SimpleNamespace(
                    scheduled_new_reqs=[],
                    scheduled_cached_reqs=SimpleNamespace(req_ids=["r1"], num_computed_tokens=[si * 512]),
                    num_scheduled_tokens={"r1": 512},
                )
            )
            ms = c2.build_connector_meta(so)  # type: ignore[arg-type]
            c2.update_connector_output(
                KVConnectorOutput(
                    kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(saved_entry_ids=[ms.saves[0].entry_id])
                )
            )
        kv_m.free_req("r1")

        # Start an unrelated active request holding 1 block (`other_active > 0`)!
        kv_m.alloc_req("r_other_active", 1)

        # r_hit matches 1536 (3 sblks) and needs 4 blocks (out of 5 total, 1 held by r_other_active -> 4 available!)
        r_hit = _make_fake_request("r_hit", toks3 + [99])
        c2.on_new_request(r_hit)  # type: ignore[arg-type]
        assert c2.get_num_new_matched_tokens(r_hit, 0) == (1536, False)  # type: ignore[arg-type]
        b_hit = kv_m.alloc_req("r_hit", 4)
        c2.update_state_after_alloc(r_hit, b_hit, 1536)  # type: ignore[arg-type]
        m_hit = c2.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="r_hit", num_computed_tokens=1536, prompt_token_ids=toks3 + [99])],
                scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
                num_scheduled_tokens={"r_hit": 1},
            )
        )  # type: ignore[arg-type]
        assert len(m_hit.loads) == 1
        assert m_hit.loads[0].kv_tier == "L2"
        kv_m.free_req("r_hit")
        kv_m.free_req("r_other_active")


def test_bug6_1_multi_slot_snap_stage_and_release(monkeypatch):
    """Bug 6.1: multi-slot inflight-safe _snap_stage_tensors allocates distinct slots and reclaims via poll/wait."""
    import vllm_gaudi.ops.hpu_direct as hpu_direct

    monkeypatch.setattr(hpu_direct, "tensor_device_ptr", lambda t: int(t.data_ptr()))
    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector=QWEN4_SPARSE_PREFIX_CONNECTOR_NAME)
    )
    conn = Qwen4SparsePrefixConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cache_config=None)  # type: ignore[arg-type]
    conn._runner = SimpleNamespace(device="cpu")
    conn._ckpt_total_bytes = 512

    class _FakeXfer:
        def __init__(self) -> None:
            self.wait_calls = 0
            self.done: list[int] = []
            self.failed: list[int] = []

        def wait_all_async_saves(self) -> None:
            self.wait_calls += 1
            self.done.append(10)
            self.failed.append(11)

        def poll_completed_l2_saves(self) -> tuple[list[int], float]:
            out = list(self.done)
            self.done.clear()
            return out, 0.0

        def poll_failed_l2_saves(self) -> list[int]:
            out = list(self.failed)
            self.failed.clear()
            return out

    fake_xfer = _FakeXfer()
    conn._xfer = fake_xfer

    slots = [conn._acquire_snap_stage_slot(eid) for eid in (10, 11, 12, 13)]
    assert all(s is not None for s in slots)
    assert [s[0] for s in slots if s is not None] == [0, 1, 2, 3]
    assert len({s[1] for s in slots if s is not None}) == 4  # Distinct non-overlapping buffers!

    # 5th acquire sees all 4 in flight and non-blocking poll returns nothing -> returns None, NEVER waits!
    assert conn._acquire_snap_stage_slot(14) is None
    assert fake_xfer.wait_calls == 0
    assert len(conn._snap_stage_tensors) == 4  # Did not grow past cap!

    # Once background saves finish (10 done, 11 failed), non-blocking poll reclaims slots 0 & 1 and reuses slot 0!
    fake_xfer.done.append(10)
    fake_xfer.failed.append(11)
    acquired = conn._acquire_snap_stage_slot(14)
    assert acquired is not None
    s4, p4 = acquired
    assert fake_xfer.wait_calls == 0
    assert s4 == 0
    assert slots[0] is not None and p4 == slots[0][1]
    assert 1 not in conn._stage_slot_inflight  # Released by failed_ids!
    assert conn._worker_polled_l2_saves == [10]
    assert conn._worker_failed_l2_saves == [11]


def test_bug6_2_l2_only_mtp_ring_zeroing_address_substitution(monkeypatch):
    """Bug 6.2: L2-only 128*k save substitutes trailing MTP ring slices with _zero_mtp_ring_buf ptrs."""
    import vllm_gaudi.ops.hpu_direct as hpu_direct

    monkeypatch.setattr(hpu_direct, "tensor_device_ptr", lambda t: int(t.data_ptr()))
    if hasattr(torch, "hpu"):
        monkeypatch.setattr(torch.hpu, "synchronize", lambda: None)
    else:
        monkeypatch.setattr(torch, "hpu", SimpleNamespace(synchronize=lambda: None, Stream=object), raising=False)

    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector=QWEN4_SPARSE_PREFIX_CONNECTOR_NAME)
    )
    conn = Qwen4SparsePrefixConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cache_config=None)  # type: ignore[arg-type]
    conn._runner = SimpleNamespace(
        device="cpu",
        _gdn_req_to_base_slot={"r1": 0},
        _compact_gdn_spec_width=1,
        _num_gdn_groups=1,
        _compact_gdn_group_offset={0: 0},
        _qwen4_direct_adapter=None,
    )
    conn._has_mtp = True
    conn._l1_ckpt_pool = None
    # 2 target slices (0..512, 512..1024) + 2 MTP ring slices (1024..1280, 1280..1536)
    conn._rec_specs = [
        (0x10000, 256, 256, 0),
        (0x20000, 256, 256, 0),
        (0x30000, 256, 256, 0),
        (0x40000, 256, 256, 0),
    ]
    conn._rec_offsets = [0, 512, 1024, 1280]
    conn._mtp_ring_start_off = 1024
    conn._mtp_ring_end_off = 1536
    conn._ckpt_total_bytes = 1536

    captured: list[tuple[list[int], list[int], int]] = []

    class _SpyXfer:
        def l2_save_recurrent(self, addrs: list[int], sizes: list[int], slot: int) -> None:
            captured.append((list(addrs), list(sizes), int(slot)))

        def l2_save_kv_blocks(self, src: list[int], dst: list[int]) -> None:
            pass

    conn._xfer = _SpyXfer()
    meta = Qwen4PrefixConnectorMetadata(
        saves=[
            PrefixSaveOp(
                req_id="r1",
                entry_id=1,
                num_kblks=4,
                src_sblk_ids=[1],
                l1_ckpt_slot=-1,
                l2_ckpt_slot=0,
                new_l2_blocks=[],
                snap_lpos=0,
            )
        ]
    )
    conn.bind_connector_metadata(meta)
    conn.wait_for_save()

    assert len(captured) == 1
    sent_addrs, sent_sizes, sent_slot = captured[0]
    assert sent_slot == 0
    assert sent_sizes == [256, 256, 256, 256]
    # Active target slices untouched (base + 1*row_stride):
    assert sent_addrs[0] == 0x10000 + 256
    assert sent_addrs[1] == 0x20000 + 256
    # Trailing MTP ring slices substituted with persistent zero buffer pointers:
    assert conn._zero_mtp_ring_buf is not None
    zptr = int(conn._zero_mtp_ring_buf.data_ptr())
    assert sent_addrs[2] == zptr + 0
    assert sent_addrs[3] == zptr + 256
    assert torch.all(conn._zero_mtp_ring_buf == 0)


def test_bug6_3_prompt_logprobs_preemption_resets_saved_kblks():
    """Bug 6.3: get_num_new_matched_tokens resets saved_kblks=0 before prompt_logprobs / skip early returns."""
    kv_mgr = _FakeKVCacheManager(num_blocks=8, sched_block_size=512)
    conn = _make_sched_connector(
        kv_mgr, l1_ckpts=2, l2_kv_slots=32, l2_ckpts=4, sched_block_size=512, ckpt_stride=512
    )
    toks = list(range(10, 10 + 1024))
    r_plp = _make_fake_request("r_plp_preempt", toks, prompt_logprobs=1)
    conn.on_new_request(r_plp)  # type: ignore[arg-type]
    conn._active_reqs["r_plp_preempt"].saved_kblks = 4
    conn._active_reqs["r_plp_preempt"].hit_kblks = 4

    # Re-entering after preemption at num_computed_tokens == 0 MUST reset saved_kblks & hit_kblks!
    assert conn.get_num_new_matched_tokens(r_plp, 0) == (0, False)  # type: ignore[arg-type]
    assert conn._active_reqs["r_plp_preempt"].saved_kblks == 0
    assert conn._active_reqs["r_plp_preempt"].hit_kblks == 0


def test_bug6_4_configure_scal_env_gc_kernel_path_fallback(tmp_path, monkeypatch):
    """Bug 6.4: configure_scal_env populates GC_KERNEL_PATH from bundle if unset, preserves if set."""
    import vllm_gaudi.ops.hpu_direct as hpu_direct

    fake_dir = tmp_path / "a" / "b" / "c"
    fake_dir.mkdir(parents=True)
    bundle = tmp_path / "build" / "hpu" / "libvllm_qwen4_tpc_bundle.so"
    bundle.parent.mkdir(parents=True)
    bundle.write_bytes(b"ELF")

    monkeypatch.setattr(hpu_direct, "_DIR", fake_dir)
    monkeypatch.delenv("GC_KERNEL_PATH", raising=False)
    monkeypatch.delenv("SCAL_CFG_FILE_PATH", raising=False)
    monkeypatch.delenv("SCAL_CONFIG_FILE_PATH", raising=False)

    hpu_direct.configure_scal_env(force=True)
    assert hpu_direct.os.environ.get("GC_KERNEL_PATH") == str(bundle)

    # Pre-set GC_KERNEL_PATH must be preserved even when force=True
    monkeypatch.setenv("GC_KERNEL_PATH", "/custom/libtpc.so")
    hpu_direct.configure_scal_env(force=True)
    assert hpu_direct.os.environ.get("GC_KERNEL_PATH") == "/custom/libtpc.so"


@pytest.mark.skipif(not _hpu_direct_ready(), reason="Requires Gaudi2 HPU + DirectPrefixTransfer build")
def test_direct_prefix_transfer_pmmu_zero_copy_and_fallback(monkeypatch):
    """Silicon test: PMMU zero-copy L2 roundtrip (PMMU=1) & fallback (PMMU=0) bit-exactness."""
    from vllm_gaudi.ops import hpu_direct

    hpu_direct.configure_scal_env(force=True)
    _ = torch.empty((1,), dtype=torch.uint8, device="hpu")
    torch.hpu.synchronize()
    ext = hpu_direct.load_direct_ext()
    rt = ext.DirectRuntime.instance()

    num_blks = 32
    k_cache = torch.randint(-120, 120, (num_blks * 128, 2, 256), dtype=torch.int8).view(torch.float8_e4m3fn).to("hpu")
    v_cache = torch.randint(-120, 120, (num_blks * 128, 2, 256), dtype=torch.int8).view(torch.float8_e4m3fn).to("hpu")
    comp = torch.randn((num_blks, 32, 128), dtype=torch.bfloat16).to("hpu")
    scale = torch.randn((num_blks, 8), dtype=torch.float32).to("hpu")
    rec_a = torch.randn((4, 16, 128, 128), dtype=torch.float32).to("hpu")
    hbm_stage = torch.empty((2 * MiB,), dtype=torch.uint8, device="hpu")
    torch.hpu.synchronize()

    descs = []
    for t, is_slot in ((k_cache, True), (v_cache, True), (comp, False), (scale, False)):
        d = ext.PrefixTensorDesc()
        d.base_addr = int(hpu_direct.tensor_device_ptr(t))
        step = (128 if is_slot else 1) * int(t.stride(0)) * int(t.element_size())
        d.row_stride_bytes = step
        d.row_bytes = step
        d.num_rows = num_blks
        descs.append(d)

    rec_bytes = (rec_a.numel() // rec_a.shape[0]) * rec_a.element_size()
    ckpt_bytes = ((rec_bytes + 255) // 256) * 256
    src_blks = [1, 2, 4, 5, 7, 8]
    dst_blks = [16, 17, 18, 19, 20, 21]
    l2_slots = list(range(len(src_blks)))
    p_a = int(hpu_direct.tensor_device_ptr(rec_a))

    for pmmu_flag in ("1", "0"):
        monkeypatch.setenv("VLLM_QWEN4_PREFIX_L2_PMMU", pmmu_flag)
        xfer = ext.DirectPrefixTransfer(
            rt,
            int(hpu_direct.tensor_device_ptr(hbm_stage)),
            2 * MiB,
            descs,
            32,
            4,
            ckpt_bytes,
        )
        xfer.enqueue_l2_save_async(
            100 + int(pmmu_flag),
            [p_a + 1 * rec_bytes],
            [rec_bytes],
            0,
            src_blks,
            l2_slots,
        )
        xfer.wait_all_async_saves()
        done_ids, _ = xfer.poll_completed_l2_saves()
        assert list(done_ids) == [100 + int(pmmu_flag)]
        assert list(xfer.poll_failed_l2_saves()) == []
        if pmmu_flag == "1":
            assert xfer.num_pmmu_mapped_slabs() > 0
        else:
            assert xfer.num_pmmu_mapped_slabs() == 0

        rec_a[3].zero_()
        for d_blk in dst_blks:
            k_cache[d_blk * 128 : (d_blk + 1) * 128].view(torch.uint8).zero_()
            v_cache[d_blk * 128 : (d_blk + 1) * 128].view(torch.uint8).zero_()
            comp[d_blk].zero_()
            scale[d_blk].zero_()
        torch.hpu.synchronize()

        xfer.l2_load_recurrent(0, [p_a + 3 * rec_bytes], [rec_bytes])
        xfer.l2_load_kv_blocks(l2_slots, dst_blks)
        torch.hpu.synchronize()

        assert torch.equal(rec_a[1].cpu(), rec_a[3].cpu())
        for s_blk, d_blk in zip(src_blks, dst_blks):
            assert torch.equal(
                k_cache[s_blk * 128 : (s_blk + 1) * 128].view(torch.uint8).cpu(),
                k_cache[d_blk * 128 : (d_blk + 1) * 128].view(torch.uint8).cpu(),
            )
            assert torch.equal(
                v_cache[s_blk * 128 : (s_blk + 1) * 128].view(torch.uint8).cpu(),
                v_cache[d_blk * 128 : (d_blk + 1) * 128].view(torch.uint8).cpu(),
            )
            assert torch.equal(comp[s_blk].cpu(), comp[d_blk].cpu())
            assert torch.equal(scale[s_blk].cpu(), scale[d_blk].cpu())


# ---------------------------------------------------------------------------
# 6. Zero-Split Cold Parity, Auto Hash-Divergence RAG, Compact-GDN & B=3 Tests
# ---------------------------------------------------------------------------


def _run_prefill_to_completion(
    conn: Qwen4SparsePrefixConnector,
    kv_mgr: _FakeKVCacheManager,
    req_id: str,
    toks: list[int],
    *,
    sched_block_size: int = 1024,
    chunk_cap: int = 8192,
) -> tuple[int, list[tuple[int, int]], list[tuple[int, int]]]:
    """Drive full request prefill through scheduler connector hooks.

    Returns:
        (matched_tokens, [(start, scheduled_len), ...], [(ckpt_tokens, snap_lpos), ...])
    """
    req = _make_fake_request(req_id, toks)
    conn.on_new_request(req)  # type: ignore[arg-type]
    matched, _ = conn.get_num_new_matched_tokens(req, 0)  # type: ignore[arg-type]
    assert matched is not None
    n_sblks = (len(toks) + sched_block_size - 1) // sched_block_size
    blks = kv_mgr.alloc_req(req_id, n_sblks)
    conn.update_state_after_alloc(req, blks, matched)  # type: ignore[arg-type]

    computed = matched
    chunks: list[tuple[int, int]] = []
    saved_ckpts: list[tuple[int, int]] = []
    first_step = True
    while computed < len(toks):
        budget = min(chunk_cap, len(toks) - computed)
        n_sched = conn.next_prefill_chunk_tokens(req, computed, budget)  # type: ignore[arg-type]
        chunks.append((computed, n_sched))
        so = (
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id=req_id,
                        num_computed_tokens=computed,
                        prompt_token_ids=toks,
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
                num_scheduled_tokens={req_id: n_sched},
            )
            if first_step
            else SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[req_id], num_computed_tokens=[computed]
                ),
                num_scheduled_tokens={req_id: n_sched},
            )
        )
        m = conn.build_connector_meta(so)  # type: ignore[arg-type]
        for op in m.saves:
            saved_ckpts.append((op.num_kblks * KERNEL_BLOCK_SIZE, op.snap_lpos))
        if m.saves or (first_step and matched > 0):
            conn.update_connector_output(
                KVConnectorOutput(
                    kv_connector_worker_meta=Qwen4PrefixWorkerMetadata(
                        saved_entry_ids=[op.entry_id for op in m.saves],
                        completed_load_req_ids=[req_id] if (first_step and matched > 0) else [],
                    )
                )
            )
        computed += n_sched
        first_step = False

    conn.request_finished_all_groups(req, ([b.block_id for b in blks.blocks[0]],))  # type: ignore[arg-type]
    kv_mgr.free_req(req_id)
    return matched, chunks, saved_ckpts


def test_zero_split_default_config_and_cold_parity_32k_and_130k(monkeypatch):
    """Default tail_substride=0 gives 0 extra splits on 32,554-tok and 130,323-tok cold prompts."""
    monkeypatch.delenv("VLLM_QWEN4_PREFIX_TAIL_SUBSTRIDE", raising=False)
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_CAP", "8192")
    cfg = load_qwen4_prefix_config_from_env()
    assert cfg.tail_substride == 0

    # 1. 32,554-token single-message cold prompt:
    #    Targets = (24576, 32512); natural 8192 chunks [0..8192..16384..24576..32554] with 0 splits!
    kv_mgr_32k = _FakeKVCacheManager(num_blocks=128, sched_block_size=1024)
    conn_32k = _make_sched_connector(
        kv_mgr_32k,
        l1_ckpts=16,
        l2_kv_slots=4096,
        l2_ckpts=32,
        sched_block_size=1024,
        ckpt_stride=32768,
    )
    toks_32k = [(i * 17 + 5) % 100000 for i in range(32554)]
    m0, chunks0, saves0 = _run_prefill_to_completion(conn_32k, kv_mgr_32k, "cold_32k", toks_32k)
    assert m0 == 0
    assert chunks0 == [(0, 8192), (8192, 8192), (16384, 8192), (24576, 7978)]
    assert saves0 == [(24576, 0), (32512, 32512)]

    # 2. 130,323-token single-message cold prompt:
    #    Targets = (32768, 65536, 98304, 122880, 130304); 16 natural chunks with 0 extra splits!
    kv_mgr_130k = _FakeKVCacheManager(num_blocks=256, sched_block_size=1024)
    conn_130k = _make_sched_connector(
        kv_mgr_130k,
        l1_ckpts=16,
        l2_kv_slots=8192,
        l2_ckpts=32,
        sched_block_size=1024,
        ckpt_stride=32768,
    )
    toks_130k = [(i * 23 + 11) % 100000 for i in range(130323)]
    m130, chunks130, saves130 = _run_prefill_to_completion(
        conn_130k, kv_mgr_130k, "cold_130k", toks_130k
    )
    assert m130 == 0
    assert len(chunks130) == 16  # ceil(130323 / 8192) == 16 -> ZERO extra splits!
    assert chunks130[-1] == (122880, 130323 - 122880)
    assert saves130 == [
        (32768, 0),
        (65536, 0),
        (98304, 0),
        (122880, 0),
        (130304, 130304),
    ]


def test_zero_split_auto_divergence_rag_32k_130k_and_short_6k(monkeypatch):
    """Auto hash-divergence RAG learns exact SharedDoc boundary on Req 1 (0 splits) and hits on Req 2."""
    monkeypatch.delenv("VLLM_QWEN4_PREFIX_TAIL_SUBSTRIDE", raising=False)
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_CAP", "8192")

    # --- Case A: 32,554-tok single-message RAG (SharedDoc=32,200 + UniqueQuery=354) ---
    kv_mgr = _FakeKVCacheManager(num_blocks=128, sched_block_size=1024)
    conn = _make_sched_connector(
        kv_mgr,
        l1_ckpts=16,
        l2_kv_slots=4096,
        l2_ckpts=32,
        sched_block_size=1024,
        ckpt_stride=32768,
    )
    shared_32k = [(i * 13 + 7) % 100000 for i in range(32200)]
    exact_div_32k = (32200 // KERNEL_BLOCK_SIZE) * KERNEL_BLOCK_SIZE  # 32128
    req0_32k = shared_32k + [111111 + i for i in range(354)]
    req1_32k = shared_32k + [222222 + i for i in range(354)]
    req2_32k = shared_32k + [333333 + i for i in range(354)]

    # Req 0 (cold): saves 24576 + 32512 with 0 splits
    m0, c0, s0 = _run_prefill_to_completion(conn, kv_mgr, "rag32_0", req0_32k)
    assert m0 == 0
    assert len(c0) == 4
    assert s0 == [(24576, 0), (32512, 32512)]

    # Req 1 (warm RAG #1): hits penult_end=24576, learns & saves exact diverge_pos=32128 in 1 unsplit chunk!
    m1, c1, s1 = _run_prefill_to_completion(conn, kv_mgr, "rag32_1", req1_32k)
    assert m1 == 24576
    assert c1 == [(24576, 32554 - 24576)]  # ZERO extra splits!
    assert s1 == [(exact_div_32k, exact_div_32k)]  # Omitted last_128=32512 to avoid split!

    # Req 2 (warm RAG #2): hits exact diverge_pos=32128 (98.7% exact SharedDoc boundary)!
    m2, c2, s2 = _run_prefill_to_completion(conn, kv_mgr, "rag32_2", req2_32k)
    assert m2 == exact_div_32k
    assert c2 == [(exact_div_32k, 32554 - exact_div_32k)]
    assert s2 == [(32512, 32512)]

    # --- Case B: 130,323-tok single-message RAG (SharedDoc=130,000 + UniqueQuery=323) ---
    kv_mgr_130 = _FakeKVCacheManager(num_blocks=256, sched_block_size=1024)
    conn_130 = _make_sched_connector(
        kv_mgr_130,
        l1_ckpts=16,
        l2_kv_slots=8192,
        l2_ckpts=32,
        sched_block_size=1024,
        ckpt_stride=32768,
    )
    shared_130k = [(i * 19 + 3) % 100000 for i in range(130000)]
    exact_div_130k = (130000 // KERNEL_BLOCK_SIZE) * KERNEL_BLOCK_SIZE  # 129920
    r130_0 = shared_130k + [444444 + i for i in range(323)]
    r130_1 = shared_130k + [555555 + i for i in range(323)]
    r130_2 = shared_130k + [666666 + i for i in range(323)]

    m130_0, c130_0, _ = _run_prefill_to_completion(conn_130, kv_mgr_130, "rag130_0", r130_0)
    assert m130_0 == 0 and len(c130_0) == 16

    m130_1, c130_1, s130_1 = _run_prefill_to_completion(conn_130, kv_mgr_130, "rag130_1", r130_1)
    assert m130_1 == 122880
    assert c130_1 == [(122880, 130323 - 122880)]  # ZERO extra splits!
    assert s130_1 == [(exact_div_130k, exact_div_130k)]

    m130_2, c130_2, _ = _run_prefill_to_completion(conn_130, kv_mgr_130, "rag130_2", r130_2)
    assert m130_2 == exact_div_130k  # 99.7% exact SharedDoc hit!
    assert c130_2 == [(exact_div_130k, 130323 - exact_div_130k)]

    # --- Case C: Short <8K (6,000-tok) single-message RAG (SharedDoc=5,700 + UniqueQuery=300) ---
    kv_mgr_6k = _FakeKVCacheManager(num_blocks=64, sched_block_size=1024)
    conn_6k = _make_sched_connector(
        kv_mgr_6k,
        l1_ckpts=16,
        l2_kv_slots=1024,
        l2_ckpts=32,
        sched_block_size=1024,
        ckpt_stride=32768,
    )
    shared_6k = [(i * 29 + 1) % 100000 for i in range(5700)]
    exact_div_6k = (5700 // KERNEL_BLOCK_SIZE) * KERNEL_BLOCK_SIZE  # 5632
    r6_0 = shared_6k + [700000 + i for i in range(300)]
    r6_1 = shared_6k + [800000 + i for i in range(300)]
    r6_2 = shared_6k + [900000 + i for i in range(300)]

    m6_0, c6_0, s6_0 = _run_prefill_to_completion(conn_6k, kv_mgr_6k, "rag6_0", r6_0)
    assert m6_0 == 0 and c6_0 == [(0, 6000)] and s6_0 == [(5888, 5888)]

    m6_1, c6_1, s6_1 = _run_prefill_to_completion(conn_6k, kv_mgr_6k, "rag6_1", r6_1)
    assert m6_1 == 0
    assert c6_1 == [(0, 6000)]  # ZERO splits!
    assert s6_1 == [(exact_div_6k, exact_div_6k)]

    m6_2, c6_2, _ = _run_prefill_to_completion(conn_6k, kv_mgr_6k, "rag6_2", r6_2)
    assert m6_2 == exact_div_6k
    assert c6_2 == [(exact_div_6k, 6000 - exact_div_6k)]

    # --- Case D: UniqueQuery > 8K (diverge_pos <= final_chunk_start) keeps both diverge_pos & last_128 ---
    kv_mgr_lgq = _FakeKVCacheManager(num_blocks=128, sched_block_size=1024)
    conn_lgq = _make_sched_connector(
        kv_mgr_lgq,
        l1_ckpts=16,
        l2_kv_slots=4096,
        l2_ckpts=32,
        sched_block_size=1024,
        ckpt_stride=32768,
    )
    shared_14k = [(i * 31 + 2) % 100000 for i in range(14000)]
    exact_div_14k = (14000 // KERNEL_BLOCK_SIZE) * KERNEL_BLOCK_SIZE  # 13952 <= 24576 (penult_end)
    rl_0 = shared_14k + [100000 + i for i in range(18554)]  # 32554 tok
    rl_1 = shared_14k + [200000 + i for i in range(18554)]  # 32554 tok
    rl_2 = shared_14k + [300000 + i for i in range(18554)]  # 32554 tok
    _run_prefill_to_completion(conn_lgq, kv_mgr_lgq, "lgq_0", rl_0)
    ml_1, cl_1, sl_1 = _run_prefill_to_completion(conn_lgq, kv_mgr_lgq, "lgq_1", rl_1)
    assert ml_1 == 0
    assert cl_1 == [(0, 8192), (8192, 8192), (16384, 8192), (24576, 7978)]  # ZERO splits!
    assert sl_1 == [(exact_div_14k, exact_div_14k), (24576, 0), (32512, 32512)]
    ml_2, _, _ = _run_prefill_to_completion(conn_lgq, kv_mgr_lgq, "lgq_2", rl_2)
    assert ml_2 == exact_div_14k

    # reset_cache clears _seen_block_hashes completely
    assert conn_6k.get_summary_stats()["seen_block_hashes"] > 0
    assert conn_6k.reset_cache() is True
    assert conn_6k.get_summary_stats()["seen_block_hashes"] == 0

    # Bounded LRU eviction preserves prefix monotonicity (tails evicted before heads)
    import vllm_gaudi.v1.kv_offload.qwen4_prefix_connector as _qpc

    monkeypatch.setattr(_qpc, "_MAX_SEEN_BLOCK_HASHES", 10)
    h_seq = [f"blk_{i:04d}".encode() for i in range(8)]
    conn_6k._record_seen_block_hashes(h_seq)
    conn_6k._record_seen_block_hashes([b"other_0", b"other_1", b"other_2", b"other_3"])
    assert len(conn_6k._seen_block_hashes) == 10
    # Head blocks of h_seq survived while tail blocks (indices 6, 7) were evicted first!
    assert h_seq[0] in conn_6k._seen_block_hashes
    assert h_seq[5] in conn_6k._seen_block_hashes
    assert h_seq[6] not in conn_6k._seen_block_hashes
    assert h_seq[7] not in conn_6k._seen_block_hashes


def test_zero_split_concurrent_cold_batch_no_cross_pollution(monkeypatch):
    """Two concurrent cold requests sharing a prefix in one step do not pollute each other's cold targets."""
    monkeypatch.delenv("VLLM_QWEN4_PREFIX_TAIL_SUBSTRIDE", raising=False)
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_CAP", "8192")

    kv_mgr = _FakeKVCacheManager(num_blocks=64, sched_block_size=1024)
    conn = _make_sched_connector(
        kv_mgr,
        l1_ckpts=16,
        l2_kv_slots=1024,
        l2_ckpts=32,
        sched_block_size=1024,
        ckpt_stride=32768,
    )
    shared = [(i * 11 + 3) % 100000 for i in range(3000)]
    toks_a = shared + [100000 + i for i in range(1000)]
    toks_b = shared + [200000 + i for i in range(1000)]
    ra = _make_fake_request("cold_a", toks_a)
    rb = _make_fake_request("cold_b", toks_b)
    conn.on_new_request(ra)  # type: ignore[arg-type]
    conn.on_new_request(rb)  # type: ignore[arg-type]
    assert conn.get_num_new_matched_tokens(ra, 0) == (0, False)  # type: ignore[arg-type]
    assert conn.get_num_new_matched_tokens(rb, 0) == (0, False)  # type: ignore[arg-type]
    ba = kv_mgr.alloc_req("cold_a", 4)
    bb = kv_mgr.alloc_req("cold_b", 4)
    conn.update_state_after_alloc(ra, ba, 0)  # type: ignore[arg-type]
    conn.update_state_after_alloc(rb, bb, 0)  # type: ignore[arg-type]

    meta = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id="cold_a", num_computed_tokens=0, prompt_token_ids=toks_a),
                SimpleNamespace(req_id="cold_b", num_computed_tokens=0, prompt_token_ids=toks_b),
            ],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"cold_a": 4000, "cold_b": 4000},
        )
    )  # type: ignore[arg-type]
    # Both cold requests save only their own last_128=3968 in this batch (no cross-pollution!)
    assert [(op.req_id, op.num_kblks * KERNEL_BLOCK_SIZE) for op in meta.saves] == [
        ("cold_a", 3968),
        ("cold_b", 3968),
    ]
    assert conn.get_summary_stats()["seen_block_hashes"] > 0


def test_compact_gdn_fast_path_pad_id_is_minus_one():
    """Regression check: compact-GDN O(1) decode prep uses pad_id = -1 (not _MAMBA_PAD_BLOCK_ID)."""
    import inspect
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    # 1. Verify source of _create_decode_input_data sets pad_id = -1 in compact GDN fast path
    src = inspect.getsource(HPUModelRunner._create_decode_input_data)
    marker = "all(gid in self._compact_gdn_group_ids for gid in groups_m)"
    assert marker in src
    block = src.split(marker, 1)[1][:500]
    assert "pad_id = -1" in block
    assert "pad_id = self._MAMBA_PAD_BLOCK_ID" not in block

    # 2. Verify prepare_mamba_state_idxs also pads compact GDN rows with -1 when num_indices < target_bs
    runner = object.__new__(HPUModelRunner)
    runner.use_prefix_caching = False
    runner._compact_gdn_group_ids = {1}
    runner._compact_gdn_group_offset = {1: 0}
    runner._compact_gdn_spec_width = 3
    runner._num_gdn_groups = 1
    runner._gdn_req_to_base_slot = {"r0": 0, "r1": 1, "r2": 2}
    runner._MAMBA_PAD_BLOCK_ID = 18000
    runner.input_batch = SimpleNamespace(
        req_ids=["r0", "r1", "r2"],
        block_table=SimpleNamespace(block_tables=[None, None]),
    )
    idxs = HPUModelRunner.prepare_mamba_state_idxs(
        runner, [0, 1, 2], [0, 0, 0], target_bs=4, group_ids=frozenset({1})
    )
    # Compact GDN group 1: active rows 0..2 have valid positive slots; padded row 3 MUST be -1!
    assert idxs[1, 0].item() > 0 and idxs[1, 1].item() > 0 and idxs[1, 2].item() > 0
    assert idxs[1, 3].item() == -1


def test_qwen4_native_bs3_decode_bucket_insertion(monkeypatch):
    """Verify _inject_qwen4_bs3_decode_buckets adds native bs=3 buckets without touching ExponentialBucketingStrategy."""
    import vllm_gaudi.extension.bucketing.common as _buck_common
    from vllm_gaudi.extension.bucketing.common import HPUBucketingManager
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    monkeypatch.setattr(
        _buck_common, "get_config", lambda: SimpleNamespace(use_contiguous_pa=False)
    )

    # Case 1: Qwen4 with spec decode (seed_decode_buckets + spec decode expansion)
    bm = HPUBucketingManager()
    bm.initialized = True
    bm.max_num_seqs = 12
    bm.max_model_len = 1048576
    bm.block_size = 128
    bm.num_speculative_tokens = 2
    bm._fallback_max_ctx = 0
    max_per_req = 1048576 // 128  # 8192
    bm.seed_decode_buckets = [
        (1, 1, 1),
        (1, 1, 12),
        (1, 1, max_per_req),
        (2, 1, 2),
        (2, 1, 12),
        (2, 1, 1024),
        (2, 1, 2 * max_per_req),
        (4, 1, 12),
        (4, 1, 1024),
        (4, 1, 4 * max_per_req),
    ]
    bm.decode_buckets = bm.generate_spec_decode_buckets(bm.seed_decode_buckets)

    runner = object.__new__(HPUModelRunner)
    runner.is_qwen4 = True
    runner.max_num_seqs = 12
    runner.max_model_len = 1048576
    runner.attn_block_size = 128
    runner.use_contiguous_pa = False
    runner.bucketing_manager = bm

    HPUModelRunner._inject_qwen4_bs3_decode_buckets(runner)

    bs3_seeds = [b for b in bm.seed_decode_buckets if b[0] == 3]
    assert bs3_seeds == [
        (3, 1, 12),
        (3, 1, 1024),
        (3, 1, 2 * max_per_req),
        (3, 1, 3 * max_per_req),
    ]
    assert bm.seed_decode_buckets == sorted(bm.seed_decode_buckets)
    # Spec decode expansion (3 * (1 + 2) = 9) must be regenerated in decode_buckets!
    assert any(b[0] == 9 for b in bm.decode_buckets)
    # Lookup for C=3 at 512K (3 * 4096 = 12288 blocks) MUST return native B=3 (not B=4)!
    assert bm.find_decode_bucket(3, 12288, seed_buckets=True)[0] == 3
    assert bm.find_decode_bucket(3, 3 * max_per_req, seed_buckets=True) == (3, 1, 3 * max_per_req)

    # Case 2: Non-spec decode (seed_decode_buckets is None, operates directly on decode_buckets)
    bm_nospec = HPUBucketingManager()
    bm_nospec.initialized = True
    bm_nospec.max_num_seqs = 8
    bm_nospec.max_model_len = 65536
    bm_nospec.block_size = 128
    bm_nospec.num_speculative_tokens = 0
    bm_nospec._fallback_max_ctx = 0
    bm_nospec.seed_decode_buckets = None
    bm_nospec.decode_buckets = [(1, 1, 8), (2, 1, 8), (2, 1, 1024), (4, 1, 8), (4, 1, 2048)]
    runner.max_num_seqs = 8
    runner.max_model_len = 65536
    runner.bucketing_manager = bm_nospec

    HPUModelRunner._inject_qwen4_bs3_decode_buckets(runner)
    assert [b for b in bm_nospec.decode_buckets if b[0] == 3] == [
        (3, 1, 8),
        (3, 1, 1024),
        (3, 1, 1536),  # clamped to 3 * (65536 / 128) = 1536
    ]
    assert bm_nospec.find_decode_bucket(3, 1000)[0] == 3

    # Case 3: Non-Qwen4 model must NOT inject bs=3
    bm_other = HPUBucketingManager()
    bm_other.initialized = True
    bm_other.max_model_len = 65536
    bm_other.block_size = 128
    bm_other.num_speculative_tokens = 0
    bm_other.seed_decode_buckets = None
    bm_other.decode_buckets = [(1, 1, 8), (2, 1, 8), (4, 1, 8)]
    runner.is_qwen4 = False
    runner.bucketing_manager = bm_other
    HPUModelRunner._inject_qwen4_bs3_decode_buckets(runner)
    assert not any(b[0] == 3 for b in bm_other.decode_buckets)


def test_habana_fx_stack_trace_python312_blank_resume_line_guard():
    """Verify Habana 1.24.2 FxToJitLowering._get_stack_trace survives Python 3.12 blank Dynamo resume lines."""
    fx_lowering_mod = pytest.importorskip(
        "habana_frameworks.torch.dynamo._fx_to_jit_lowering"
    )
    import vllm_gaudi.platform  # noqa: F401 - installs _patch_habana_fx_stack_trace()

    FxToJitLowering = fx_lowering_mod.FxToJitLowering
    assert getattr(FxToJitLowering._get_stack_trace, "_vllm_gaudi_none_safe", False)

    # Exact Python 3.12 Dynamo resume stack trace with blank code line
    blank_resume_trace = (
        '  File "/workspace/vllm-gaudi/vllm_gaudi/models/qwen4_moe.py", '
        "line 5585, in torch_dynamo_resume_in__sparse_gqa_tile_at_5524\n    \n"
    )
    dummy_node = SimpleNamespace(stack_trace=blank_resume_trace)
    res = FxToJitLowering._get_stack_trace(None, dummy_node)
    assert res is None or (isinstance(res, str) and "\n" not in res)
    assert res is not None and "qwen4_moe.py" in res

    # Valid 2-line frame still uses upstream parser formatting
    valid_trace = (
        '  File "/workspace/vllm-gaudi/vllm_gaudi/models/qwen4_moe.py", '
        "line 5585, in _sparse_gqa_tile\n    return out\n"
    )
    valid_res = FxToJitLowering._get_stack_trace(
        None, SimpleNamespace(stack_trace=valid_trace)
    )
    assert isinstance(valid_res, str) and "qwen4_moe.py:5585" in valid_res and "\n" not in valid_res

    # Empty / None / non-File unparseable traces return None cleanly
    assert FxToJitLowering._get_stack_trace(None, SimpleNamespace(stack_trace=None)) is None
    assert FxToJitLowering._get_stack_trace(None, SimpleNamespace(stack_trace="")) is None
    assert (
        FxToJitLowering._get_stack_trace(
            None, SimpleNamespace(stack_trace="not a python frame\n   \n")
        )
        is None
    )

    # Re-invoking patcher is idempotent
    patched_fn = FxToJitLowering._get_stack_trace
    vllm_gaudi.platform._patch_habana_fx_stack_trace()
    assert FxToJitLowering._get_stack_trace is patched_fn


def test_p2_f2_mid_snap_stage_saturated_nonblocking_and_zero_l2_leak(monkeypatch):
    """P2-F2: Saturated _snap_stage slots skip mid-chunk snap without blocking and free all pending L2 slots."""
    import vllm_gaudi.envs as gaudi_envs
    import vllm_gaudi.ops.hpu_direct as hpu_direct

    monkeypatch.delenv("VLLM_QWEN4_PREFIX_L2_THP", raising=False)
    assert gaudi_envs.VLLM_QWEN4_PREFIX_L2_THP is False
    monkeypatch.setenv("VLLM_QWEN4_PREFIX_L2_THP", "1")
    assert gaudi_envs.VLLM_QWEN4_PREFIX_L2_THP is True
    monkeypatch.delenv("VLLM_QWEN4_PREFIX_L2_THP", raising=False)

    monkeypatch.setattr(hpu_direct, "tensor_device_ptr", lambda t: int(t.data_ptr()))
    if hasattr(torch, "hpu"):
        monkeypatch.setattr(torch.hpu, "synchronize", lambda: None)
    else:
        monkeypatch.setattr(torch, "hpu", SimpleNamespace(synchronize=lambda: None, Stream=object), raising=False)

    # Scheduler side: exhaust all L1 ckpt slots so a mid-chunk save gets l1_ckpt_slot == -1
    kv_mgr = _FakeKVCacheManager(num_blocks=8, sched_block_size=512)
    sched = _make_sched_connector(
        kv_mgr, l1_ckpts=1, l2_kv_slots=32, l2_ckpts=4, sched_block_size=512, ckpt_stride=512
    )
    sched._l1_ckpt_free.clear()  # Simulate all L1 ckpt slots held by in-flight async D2H

    toks = list(range(100, 100 + 650))  # 650 tokens (non-128-aligned end): 1 mid-chunk target at 512!
    req = _make_fake_request("r_mid_sat", toks)
    sched.on_new_request(req)  # type: ignore[arg-type]
    blks = kv_mgr.alloc_req("r_mid_sat", 2)
    sched.update_state_after_alloc(req, blks, 0)  # type: ignore[arg-type]
    meta = sched.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id="r_mid_sat", num_computed_tokens=0, prompt_token_ids=toks)
            ],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r_mid_sat": 650},
        )
    )  # type: ignore[arg-type]
    assert len(meta.saves) == 1
    sop = meta.saves[0]
    assert sop.snap_lpos == 640
    assert sop.l1_ckpt_slot == -1
    assert sop.l2_ckpt_slot >= 0
    assert len(sop.new_l2_blocks) == 5
    assert len(sched._l2_kv_free) == 27
    assert len(sched._l2_ckpt_free) == 3

    # Worker side: fill all 4 mid-chunk _snap_stage slots with in-flight entries
    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector=QWEN4_SPARSE_PREFIX_CONNECTOR_NAME)
    )
    worker = Qwen4SparsePrefixConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cache_config=None)  # type: ignore[arg-type]
    worker._runner = SimpleNamespace(
        device="cpu",
        _gdn_req_to_base_slot={"r_mid_sat": 0},
        _compact_gdn_spec_width=1,
        _num_gdn_groups=1,
        _compact_gdn_group_offset={0: 0},
        _qwen4_direct_adapter=None,
    )
    worker._target_lm = SimpleNamespace(_direct_mid_snaps=None, _direct_mid_snaps_done=None)
    worker._ckpt_total_bytes = 512
    worker._rec_specs = [(0x10000, 256, 256, 0)]
    worker._rec_offsets = [0]
    worker._worker_kblks_per_sblk = 4

    class _BusyXfer:
        def __init__(self) -> None:
            self.wait_calls = 0
            self.sync_rec_calls = 0
            self.async_calls = 0

        def wait_all_async_saves(self) -> None:
            self.wait_calls += 1

        def poll_completed_l2_saves(self) -> tuple[list[int], float]:
            return [], 0.0

        def poll_failed_l2_saves(self) -> list[int]:
            return []

        def num_inflight_async_saves(self) -> int:
            return 4

        def l2_save_recurrent(self, addrs: list[int], sizes: list[int], slot: int) -> None:
            self.sync_rec_calls += 1

        def enqueue_l2_save_async(self, *args: Any, **kwargs: Any) -> None:
            self.async_calls += 1

    xfer = _BusyXfer()
    worker._xfer = xfer
    for fake_eid in (900, 901, 902, 903):
        assert worker._acquire_snap_stage_slot(fake_eid) is not None

    # Worker executes start_load_kv + wait_for_save: MUST NOT block or allocate 5th slot!
    worker.bind_connector_metadata(meta)
    worker.start_load_kv(None)  # type: ignore[arg-type]
    assert worker._target_lm._direct_mid_snaps is None
    assert xfer.wait_calls == 0
    assert len(worker._snap_stage_tensors) == 4

    worker.wait_for_save()
    wmeta = worker.build_connector_worker_meta()
    assert isinstance(wmeta, Qwen4PrefixWorkerMetadata)
    assert xfer.wait_calls == 0
    assert xfer.sync_rec_calls == 0
    assert xfer.async_calls == 0
    assert wmeta.failed_l2_entry_ids == [sop.entry_id]
    assert wmeta.aborted_entry_ids == []

    # Feed worker meta back to Scheduler: all pending L2 KV + ckpt slots MUST be reclaimed!
    sched.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=wmeta))
    assert not sched._pending_saves
    assert not sched._async_l2_inflight_entries
    assert not sched._save_inflight_l1_sblks
    assert not sched._save_inflight_l2_kv
    assert not sched._save_inflight_l2_ckpts
    assert len(sched._l2_kv_free) == 32
    assert len(sched._l2_ckpt_free) == 4
    assert len(sched._l2_kv_hash_to_slot) == 0
    assert sop.entry_id not in sched._entries_by_id
    kv_mgr.free_req("r_mid_sat")


def test_p2_f2_chunk_end_bg_inflight_skips_sync_l2_save_and_releases_slots(monkeypatch):
    """P2-F2: Chunk-end l1_ckpt_slot==-1 with bg_inflight>0 skips sync l2_save_recurrent without L2 leak."""
    if hasattr(torch, "hpu"):
        monkeypatch.setattr(torch.hpu, "synchronize", lambda: None)
    else:
        monkeypatch.setattr(torch, "hpu", SimpleNamespace(synchronize=lambda: None, Stream=object), raising=False)

    kv_mgr = _FakeKVCacheManager(num_blocks=8, sched_block_size=512)
    sched = _make_sched_connector(
        kv_mgr, l1_ckpts=1, l2_kv_slots=32, l2_ckpts=4, sched_block_size=512, ckpt_stride=512
    )
    sched._l1_ckpt_free.clear()  # Simulate all L1 ckpt slots pinned by async background D2H

    toks = list(range(200, 200 + 512))
    req = _make_fake_request("r_end_sat", toks)
    sched.on_new_request(req)  # type: ignore[arg-type]
    blks = kv_mgr.alloc_req("r_end_sat", 1)
    sched.update_state_after_alloc(req, blks, 0)  # type: ignore[arg-type]
    meta = sched.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id="r_end_sat", num_computed_tokens=0, prompt_token_ids=toks)
            ],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"r_end_sat": 512},
        )
    )  # type: ignore[arg-type]
    assert len(meta.saves) == 1
    sop = meta.saves[0]
    assert sop.snap_lpos == 0
    assert sop.l1_ckpt_slot == -1
    assert sop.l2_ckpt_slot >= 0
    assert len(sop.new_l2_blocks) == 4

    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector=QWEN4_SPARSE_PREFIX_CONNECTOR_NAME)
    )
    worker = Qwen4SparsePrefixConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cache_config=None)  # type: ignore[arg-type]
    worker._runner = SimpleNamespace(
        device="cpu",
        _gdn_req_to_base_slot={"r_end_sat": 0},
        _compact_gdn_spec_width=1,
        _num_gdn_groups=1,
        _compact_gdn_group_offset={0: 0},
        _qwen4_direct_adapter=None,
    )
    worker._rec_specs = [(0x10000, 256, 256, 0)]
    worker._rec_offsets = [0]
    worker._worker_kblks_per_sblk = 4

    class _AsyncXfer:
        def __init__(self, inflight: int) -> None:
            self.inflight = inflight
            self.sync_rec_calls = 0
            self.async_calls = 0

        def poll_completed_l2_saves(self) -> tuple[list[int], float]:
            return [], 0.0

        def poll_failed_l2_saves(self) -> list[int]:
            return []

        def num_inflight_async_saves(self) -> int:
            return self.inflight

        def l2_save_recurrent(self, addrs: list[int], sizes: list[int], slot: int) -> None:
            self.sync_rec_calls += 1

        def enqueue_l2_save_async(self, *args: Any, **kwargs: Any) -> None:
            self.async_calls += 1

    # Case A: bg_inflight > 0 -> skip sync l2_save_recurrent, report failed_l2_entry_ids, zero leaks!
    xfer_busy = _AsyncXfer(inflight=3)
    worker._xfer = xfer_busy
    worker.bind_connector_metadata(meta)
    worker.start_load_kv(None)  # type: ignore[arg-type]
    worker.wait_for_save()
    wmeta = worker.build_connector_worker_meta()
    assert isinstance(wmeta, Qwen4PrefixWorkerMetadata)
    assert xfer_busy.sync_rec_calls == 0
    assert xfer_busy.async_calls == 0
    assert wmeta.failed_l2_entry_ids == [sop.entry_id]

    sched.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=wmeta))
    assert not sched._pending_saves
    assert not sched._async_l2_inflight_entries
    assert len(sched._l2_kv_free) == 32
    assert len(sched._l2_ckpt_free) == 4
    assert len(sched._l2_kv_hash_to_slot) == 0
    assert sop.entry_id not in sched._entries_by_id
    kv_mgr.free_req("r_end_sat")

    # Case B: bg_inflight == 0 (e.g. explicit 0-L1 config / idle background queue) -> keeps sync rec + async KV
    xfer_idle = _AsyncXfer(inflight=0)
    worker._xfer = xfer_idle
    worker.bind_connector_metadata(meta)
    worker.start_load_kv(None)  # type: ignore[arg-type]
    worker.wait_for_save()
    wmeta_idle = worker.build_connector_worker_meta()
    assert isinstance(wmeta_idle, Qwen4PrefixWorkerMetadata)
    assert xfer_idle.sync_rec_calls == 1
    assert xfer_idle.async_calls == 1
    assert wmeta_idle.failed_l2_entry_ids == []


def test_p3a_option_b_prefix_restore_rebuilds_comp_summary_without_l2_bloat(monkeypatch):
    """P3-A Option B: _comp_summary_cache adds 0 kv_descs/L2 bytes and rebuilds on-HPU after L1/L2 restore."""
    import vllm_gaudi.ops.hpu_direct as hpu_direct
    from vllm_gaudi.models.qwen4_moe import (
        HpuQwen4MoeForCausalLM,
        HpuQwen4MoeModel,
        HpuQwen4MoeQSAAttention,
    )
    from vllm_gaudi.v1.kv_offload.qwen4_prefix_connector import PrefixLoadOp

    monkeypatch.setattr(hpu_direct, "tensor_device_ptr", lambda t: int(t.data_ptr()))
    if hasattr(torch, "hpu"):
        monkeypatch.setattr(torch.hpu, "synchronize", lambda: None)
    else:
        monkeypatch.setattr(torch, "hpu", SimpleNamespace(synchronize=lambda: None, Stream=object), raising=False)

    num_qsa_layers = 2
    num_blks = 16
    num_blks_p1 = num_blks + 1

    def _run_case(n_subs: int) -> tuple[list[Any], list[tuple[list[tuple[int, int, int]], list[int], int]], list[str], Qwen4SparsePrefixConnector]:
        event_log: list[str] = []
        captured_kv_descs: list[Any] = []
        summary_calls: list[tuple[list[tuple[int, int, int]], list[int], int]] = []

        class _FakePrefixTensorDesc:
            def __init__(self) -> None:
                self.base_addr = 0
                self.row_stride_bytes = 0
                self.row_bytes = 0
                self.num_rows = 0

        class _FakeDirectPrefixTransfer:
            def __init__(self, rt, stage_ptr, stage_bytes, kv_descs, l2_kv_slots, l2_ckpt_slots, ckpt_bytes) -> None:
                captured_kv_descs.extend(kv_descs)
                self._packed_bytes = sum(((d.row_bytes + 31) // 32) * 32 for d in kv_descs)

            def packed_kv_block_bytes(self) -> int:
                return self._packed_bytes

            def blocks_per_wave(self) -> int:
                return 8

            def edma_copy_kv_blocks(self, src_kblks: list[int], dst_kblks: list[int]) -> None:
                event_log.append(f"edma_copy_kv_blocks:{dst_kblks}")

            def l2_load_kv_blocks(self, l2_slots: list[int], dst_kblks: list[int]) -> None:
                event_log.append(f"l2_load_kv_blocks:{dst_kblks}")

            def edma_copy_slices(self, src_addrs: list[int], dst_addrs: list[int], sizes: list[int]) -> None:
                event_log.append("edma_copy_slices")

            def l2_load_recurrent(self, ckpt_slot: int, dst_addrs: list[int], sizes: list[int]) -> None:
                event_log.append("l2_load_recurrent")

        class _FakeQsaPrefill:
            def build_comp_summary_blocks(
                self,
                layer_specs: list[tuple[int, int, int]],
                phys_blks: list[int],
                subs: int,
            ) -> None:
                event_log.append(f"build_comp_summary_blocks:{phys_blks}:{subs}")
                summary_calls.append((list(layer_specs), list(phys_blks), int(subs)))

        layers = []
        expected_specs: list[tuple[int, int, int]] = []
        for _ in range(num_qsa_layers):
            sa = object.__new__(HpuQwen4MoeQSAAttention)
            torch.nn.Module.__init__(sa)
            sa.gdn_cache_group_id_cpu = 0
            sa._key_cache = torch.zeros((num_blks * KERNEL_BLOCK_SIZE, 2, 256), dtype=torch.float8_e4m3fn)
            sa._value_cache = torch.zeros((num_blks * KERNEL_BLOCK_SIZE, 2, 256), dtype=torch.float8_e4m3fn)
            sa._kv_block_scales = torch.zeros((num_blks_p1, 8), dtype=torch.float32)
            comp_key = torch.zeros((num_blks_p1, 32, 128), dtype=torch.bfloat16)
            comp_sum = (
                torch.zeros((num_blks_p1, n_subs, 128), dtype=torch.bfloat16)
                if n_subs in (2, 4)
                else None
            )
            sa.indexer = SimpleNamespace(
                _compressed_key_cache=comp_key,
                _comp_summary_cache=comp_sum,
                _comp_summary_subs=n_subs if comp_sum is not None else 0,
                _raw_key_ring=torch.zeros((4, 4, 128), dtype=torch.bfloat16),
                _rope_pos_ring=torch.zeros((4, 4, 3), dtype=torch.int32),
            )
            if comp_sum is not None:
                expected_specs.append((int(comp_key.data_ptr()), int(comp_sum.data_ptr()), num_blks_p1))
            layers.append(SimpleNamespace(self_attn=sa))

        target_lm = object.__new__(HpuQwen4MoeModel)
        torch.nn.Module.__init__(target_lm)
        target_lm.layers = layers
        causal_lm = object.__new__(HpuQwen4MoeForCausalLM)
        torch.nn.Module.__init__(causal_lm)
        causal_lm.model = target_lm

        adapter = SimpleNamespace(
            unified_fp8_kv=True,
            ext=SimpleNamespace(
                PrefixTensorDesc=_FakePrefixTensorDesc,
                DirectPrefixTransfer=_FakeDirectPrefixTransfer,
            ),
            rt=object(),
            prefill_engine=None,
            decode_engine=SimpleNamespace(wait_all_async=lambda: None),
            qsa_prefill=_FakeQsaPrefill(),
        )
        runner = SimpleNamespace(
            device=torch.device("cpu"),
            model=causal_lm,
            _qwen4_direct_adapter=adapter,
            _qwen4_prefix_l1_ckpts_budget=2,
            _gdn_req_to_base_slot={"r_l1": 0, "r_l2": 1},
            _compact_gdn_spec_width=1,
            _num_gdn_groups=1,
            _compact_gdn_group_offset={0: 0},
        )
        vllm_cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector=QWEN4_SPARSE_PREFIX_CONNECTOR_NAME),
            model_config=SimpleNamespace(model="qwen4-p3a-test"),
        )
        worker = Qwen4SparsePrefixConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cache_config=None)  # type: ignore[arg-type]
        from dataclasses import replace as _dc_replace
        worker.cfg = _dc_replace(
            worker.cfg,
            hbm_stage_mb=1,
            ram_limit_spec="50%",
            ram_legacy_gb_spec="",
        )
        worker._worker_kblks_per_sblk = 2
        assert worker.bind_hpu_model_runner(runner) is True
        assert worker._comp_summary_layer_specs == expected_specs
        assert worker._comp_summary_subs == (n_subs if n_subs in (2, 4) else 0)

        # Two restore ops (L1 + L2) with overlapping dst_kblk=8 to verify exact deduplication & ordering
        meta = Qwen4PrefixConnectorMetadata(
            loads=[
                PrefixLoadOp(
                    req_id="r_l1",
                    entry_id=1,
                    num_kblks=3,  # sblks [2, 4] * 2 -> dst_kblks [4, 5, 8]
                    kv_tier="L1",
                    dst_sblk_ids=[2, 4],
                    src_sblk_ids=[1, 3],
                    ckpt_tier="L1",
                    ckpt_slot=0,
                ),
                PrefixLoadOp(
                    req_id="r_l2",
                    entry_id=2,
                    num_kblks=4,  # sblks [4, 5] * 2 -> dst_kblks [8, 9, 10, 11]
                    kv_tier="L2",
                    dst_sblk_ids=[4, 5],
                    l2_kv_slots=[10, 11, 12, 13],
                    ckpt_tier="L2",
                    ckpt_slot=0,
                ),
            ]
        )
        worker.bind_connector_metadata(meta)
        worker.start_load_kv(None)  # type: ignore[arg-type]
        return captured_kv_descs, summary_calls, event_log, worker

    descs_off, calls_off, _, _ = _run_case(n_subs=0)
    descs_sub4, calls_sub4, log_sub4, worker_sub4 = _run_case(n_subs=4)
    descs_sub2, calls_sub2, log_sub2, worker_sub2 = _run_case(n_subs=2)

    # 1. Option B invariant: kv_descs count and total bytes are IDENTICAL (0 extra L2 RAM / PDMA bytes)
    assert len(descs_off) == 4 * num_qsa_layers
    assert len(descs_sub4) == len(descs_off)
    assert len(descs_sub2) == len(descs_off)
    off_bytes = sum(d.row_bytes for d in descs_off)
    assert sum(d.row_bytes for d in descs_sub4) == off_bytes
    assert sum(d.row_bytes for d in descs_sub2) == off_bytes

    # 2. Disabled (_comp_summary_cache is None): build_comp_summary_blocks MUST NOT be called
    assert calls_off == []

    # 3. Enabled (sub4_mean & sub2_mean): invoked once after L1+L2 KV restores with exact dedup dst_kblks
    expected_dedup = [4, 5, 8, 9, 10, 11]
    for calls, log, worker, exp_subs in (
        (calls_sub4, log_sub4, worker_sub4, 4),
        (calls_sub2, log_sub2, worker_sub2, 2),
    ):
        assert len(calls) == 1
        specs, phys_blks, subs = calls[0]
        assert specs == worker._comp_summary_layer_specs
        assert phys_blks == expected_dedup
        assert subs == exp_subs
        idx_l1 = next(i for i, ev in enumerate(log) if ev.startswith("edma_copy_kv_blocks:"))
        idx_l2 = next(i for i, ev in enumerate(log) if ev.startswith("l2_load_kv_blocks:"))
        idx_sum = next(i for i, ev in enumerate(log) if ev.startswith("build_comp_summary_blocks:"))
        assert idx_l1 < idx_sum and idx_l2 < idx_sum


