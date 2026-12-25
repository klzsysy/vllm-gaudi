# SPDX-License-Identifier: Apache-2.0
"""Unit tests for HPUAsyncScheduler concurrent decode-priority and prefill controls.

Uses a local temporary HuggingFace config.json so all tests run 100% offline.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_gaudi.v1.core.sched.hpu_async_scheduler import HPUAsyncScheduler

BLOCK_SIZE = 16
MNBT = 1024


@pytest.fixture(scope="module")
def offline_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a tiny local OPT config so ModelConfig works completely offline."""
    model_dir = tmp_path_factory.mktemp("offline_opt")
    cfg = {
        "architectures": ["OPTForCausalLM"],
        "model_type": "opt",
        "vocab_size": 1024,
        "hidden_size": 64,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "ffn_dim": 128,
        "max_position_embeddings": 4096,
        "word_embed_proj_dim": 64,
        "do_layer_norm_before": True,
        "eos_token_id": 2,
        "bos_token_id": 2,
        "pad_token_id": 1,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return model_dir


@pytest.fixture(scope="module")
def offline_long_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a tiny local OPT config supporting 64K context for idle prefill batching tests."""
    model_dir = tmp_path_factory.mktemp("offline_opt_long")
    cfg = {
        "architectures": ["OPTForCausalLM"],
        "model_type": "opt",
        "vocab_size": 1024,
        "hidden_size": 64,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "ffn_dim": 128,
        "max_position_embeddings": 65536,
        "word_embed_proj_dim": 64,
        "do_layer_norm_before": True,
        "eos_token_id": 2,
        "bos_token_id": 2,
        "pad_token_id": 1,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return model_dir


def _make_scheduler(
    cls,
    model_dir: Path,
    *,
    max_num_batched_tokens: int = MNBT,
    max_model_len: int = 4096,
    max_num_seqs: int = 16,
    block_size: int = BLOCK_SIZE,
    num_blocks: int = 2048,
):
    model_config = ModelConfig(
        model=str(model_dir),
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=max_model_len,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        enable_chunked_prefill=True,
        async_scheduling=True,
        is_encoder_decoder=False,
        watermark=0.0,
    )
    cache_config = CacheConfig(
        block_size=block_size,
        cache_dtype="auto",
        enable_prefix_caching=False,
    )
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        device_config=DeviceConfig("cpu"),
        parallel_config=ParallelConfig(),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({
                "layer": FullAttentionManager.layer_config(
                    AttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    )
                )
            })
        ],
    )
    cache_config.num_gpu_blocks = num_blocks
    return cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=block_size,
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


def _make_requests(
    *prompt_lens: int, max_tokens: int = 16, prefix: str = "r", block_size: int = BLOCK_SIZE
) -> list[Request]:
    init_none_hash(sha256)
    hasher = get_request_block_hasher(block_size, sha256)
    reqs: list[Request] = []
    for i, length in enumerate(prompt_lens):
        params = SamplingParams(ignore_eos=True, max_tokens=max_tokens)
        params.update_from_generation_config({}, 2)
        reqs.append(
            Request(
                request_id=f"{prefix}{i}",
                prompt_token_ids=[(i + 3) % 100 + 3] * length,
                sampling_params=params,
                pooling_params=None,
                block_hasher=hasher,
            )
        )
    return reqs


@pytest.fixture(autouse=True)
def _clear_hpu_sched_envs(monkeypatch):
    for name in (
        "VLLM_HPU_MIN_PREFILL_CHUNK",
        "VLLM_HPU_MAX_PREFILLS_PER_STEP",
        "VLLM_HPU_PREFILL_SCHEDULE_INTERVAL",
        "VLLM_HPU_PREFILL_CHUNK_ALIGN",
        "VLLM_HPU_PREFILL_CHUNK_CAP",
        "VLLM_HPU_IDLE_PREFILL_BATCHING",
        "VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET",
        "VLLM_HPU_IDLE_MAX_PREFILLS_PER_STEP",
        "VLLM_HPU_IDLE_SINGLE_PREFILL_CHUNK_CAP",
    ):
        monkeypatch.delenv(name, raising=False)


def test_defaults_match_upstream_async_scheduler(offline_model_dir: Path):
    hpu = _make_scheduler(HPUAsyncScheduler, offline_model_dir)
    base = _make_scheduler(AsyncScheduler, offline_model_dir)
    for req in _make_requests(600, 600, 1500):
        hpu.add_request(req)
    for req in _make_requests(600, 600, 1500):
        base.add_request(req)
    hpu_steps = [dict(hpu.schedule().num_scheduled_tokens) for _ in range(6)]
    base_steps = [dict(base.schedule().num_scheduled_tokens) for _ in range(6)]
    assert hpu_steps == base_steps


def test_max_prefills_per_step_prevents_double_prefill(
    monkeypatch: pytest.MonkeyPatch, offline_model_dir: Path
):
    monkeypatch.setenv("VLLM_HPU_MAX_PREFILLS_PER_STEP", "1")
    sched = _make_scheduler(HPUAsyncScheduler, offline_model_dir)
    for req in _make_requests(600, 600):
        sched.add_request(req)

    # Without the cap, r0 (600) + r1 (424) would share step 0 and run two hybrid passes.
    s0 = dict(sched.schedule().num_scheduled_tokens)
    s1 = dict(sched.schedule().num_scheduled_tokens)
    s2 = dict(sched.schedule().num_scheduled_tokens)
    assert s0 == {"r0": 600}
    assert s1 == {"r0": 1, "r1": 600}
    assert s2 == {"r0": 1, "r1": 1}


def test_prefill_chunk_align_rounds_partial_chunks_only(
    monkeypatch: pytest.MonkeyPatch, offline_model_dir: Path
):
    monkeypatch.setenv("VLLM_HPU_MAX_PREFILLS_PER_STEP", "1")
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_ALIGN", "128")
    sched = _make_scheduler(HPUAsyncScheduler, offline_model_dir)
    for req in _make_requests(600, 2000):
        sched.add_request(req)

    # Step 0: r0 finishes whole 600-token prompt (final chunk is NOT truncated to 512).
    s0 = dict(sched.schedule().num_scheduled_tokens)
    assert s0 == {"r0": 600}

    # Step 1: r0 decodes (1) + r1 gets partial chunk from leftover 1023 -> aligned down to 896 (7*128).
    s1 = dict(sched.schedule().num_scheduled_tokens)
    assert s1 == {"r0": 1, "r1": 896}

    # Step 2: r1 still has 1104 remaining > 1023 -> aligned down to 896 again.
    s2 = dict(sched.schedule().num_scheduled_tokens)
    assert s2 == {"r0": 1, "r1": 896}

    # Step 3: r1 final remainder = 2000 - 1792 = 208 (NOT truncated).
    s3 = dict(sched.schedule().num_scheduled_tokens)
    assert s3 == {"r0": 1, "r1": 208}


def test_prefill_schedule_interval_c2_and_c4_bypass_capacity_bound(
    monkeypatch: pytest.MonkeyPatch, offline_model_dir: Path
):
    """At C=4 (num_waiting > 0 -> prefill_capacity_bound=True), HPU cadence must still hold."""
    monkeypatch.setenv("VLLM_HPU_MAX_PREFILLS_PER_STEP", "1")
    monkeypatch.setenv("VLLM_HPU_PREFILL_SCHEDULE_INTERVAL", "4")
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_ALIGN", "128")

    sched = _make_scheduler(HPUAsyncScheduler, offline_model_dir)
    # r0 pure prefill: 1024 + 1024 (no active decode yet -> zero deferral).
    # Using exact 2048-token prompt leaves token_budget=0 on both steps so upstream
    # leaves r1/r2/r3 unvisited in waiting and marks prefill_capacity_bound=True.
    for req in _make_requests(2048, 1500, 1500, 1500, max_tokens=20):
        sched.add_request(req)

    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1024}
    assert getattr(sched, "prefill_capacity_bound", False) is True
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1024}
    # Verify upstream marked capacity_bound=True because r1/r2/r3 are waiting with 0 budget left.
    assert getattr(sched, "prefill_capacity_bound", False) is True

    # Next 3 steps (interval - 1 = 3): pure decode bursts for r0 even though
    # prefill_capacity_bound=True and 3 requests are waiting!
    for _ in range(3):
        assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1}

    # Step 4 of cycle: release ONE 128-aligned prefill chunk for r1 alongside r0 decode.
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 896}

    # Force prefill_capacity_bound=True again (as occurs when chunk exhausts budget).
    # r1 has 604 remaining out of 1024 -> proportional wait = ceil(3 * 604 / 1024) = 2 decode steps.
    sched.prefill_capacity_bound = True
    for _ in range(2):
        assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1}

    # Step 3 of cycle: r1 finishes its remaining 604 tokens (r2 still blocked by MAX_PREFILLS=1).
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 604}

    # Next 3 steps: BOTH r0 and r1 decode together at BS=2 while r2/r3 wait (r2 has 1500 >= 1024 -> full wait 3)!
    for _ in range(3):
        assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 1}

    # Release r2 chunk 1 alongside BS=2 decode (1024 - 2 = 1022 -> 896 aligned).
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 1, "r2": 896}


def test_short_prompts_ramp_concurrency_without_serializing(
    monkeypatch: pytest.MonkeyPatch, offline_model_dir: Path
):
    """Short prompts (< max_batched / interval) scale wait proportionally so BS=4 chat
    ramps in 4 steps (1 prefill/step) instead of serializing one request at a time."""
    monkeypatch.setenv("VLLM_HPU_MAX_PREFILLS_PER_STEP", "1")
    monkeypatch.setenv("VLLM_HPU_PREFILL_SCHEDULE_INTERVAL", "64")
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_ALIGN", "128")

    sched = _make_scheduler(
        HPUAsyncScheduler, offline_model_dir, max_num_batched_tokens=8192, max_num_seqs=12
    )
    for req in _make_requests(100, 100, 100, 100, max_tokens=20):
        sched.add_request(req)

    # 63 * 100 // 8192 == 0 -> admits 1 short prompt per step alongside active decodes.
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 100}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 100}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 1, "r2": 100}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 1, "r2": 1, "r3": 100}
    # Step 4: all 4 decode together at BS=4.
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 1, "r2": 1, "r3": 1}


def test_prefill_schedule_interval_credit_immediate_admission_for_late_arrival(
    monkeypatch: pytest.MonkeyPatch, offline_model_dir: Path
):
    """If an existing request has already decoded >= interval-1 idle steps, a new prompt prefills immediately."""
    monkeypatch.setenv("VLLM_HPU_MAX_PREFILLS_PER_STEP", "1")
    monkeypatch.setenv("VLLM_HPU_PREFILL_SCHEDULE_INTERVAL", "4")

    sched = _make_scheduler(HPUAsyncScheduler, offline_model_dir)
    r0 = _make_requests(500, max_tokens=20, prefix="a")[0]
    sched.add_request(r0)

    # r0 prefills, then decodes alone for 3 steps (accrues full credit = interval - 1).
    assert dict(sched.schedule().num_scheduled_tokens) == {"a0": 500}
    for _ in range(3):
        assert dict(sched.schedule().num_scheduled_tokens) == {"a0": 1}

    # Late-arriving interactive prompt b0 arrives: admitted IMMEDIATELY with 0-step wait!
    b0 = _make_requests(1500, max_tokens=20, prefix="b")[0]
    sched.add_request(b0)
    s_admit = dict(sched.schedule().num_scheduled_tokens)
    assert "a0" in s_admit and "b0" in s_admit and s_admit["b0"] > 1

    # Credit reset to 0 after b0's first chunk (1023 -> cost 3).
    # b0 has 477 remaining out of 1024 -> proportional wait = ceil(3 * 477 / 1024) = 2 decode steps.
    for _ in range(2):
        assert dict(sched.schedule().num_scheduled_tokens) == {"a0": 1}
    assert dict(sched.schedule().num_scheduled_tokens) == {"a0": 1, "b0": 477}


def test_strict_decode_first_mode_negative_one(
    monkeypatch: pytest.MonkeyPatch, offline_model_dir: Path
):
    monkeypatch.setenv("VLLM_HPU_MAX_PREFILLS_PER_STEP", "1")
    monkeypatch.setenv("VLLM_HPU_PREFILL_SCHEDULE_INTERVAL", "-1")

    sched = _make_scheduler(HPUAsyncScheduler, offline_model_dir)
    for req in _make_requests(500, 500, max_tokens=4):
        sched.add_request(req)

    # r0 prefills whole 500 tokens.
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 500}
    # r0 has max_tokens=4: prefill produced placeholder 1, so 3 more decode steps before _needs_no_more_steps.
    for _ in range(3):
        assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1}
    # Once r0 needs no more decode steps, r1 immediately prefills with zero stall!
    assert dict(sched.schedule().num_scheduled_tokens) == {"r1": 500}


def test_sync_hpu_scheduler_enforces_p0_controls_and_platform_selection(
    monkeypatch: pytest.MonkeyPatch, offline_model_dir: Path
):
    """Synchronous HPUScheduler shares P0 controls and HpuPlatform selects it when env vars are set."""
    from types import SimpleNamespace
    from vllm_gaudi.platform import HpuPlatform
    from vllm_gaudi.v1.core.sched.hpu_scheduler import HPUScheduler

    # Default env (all unset) must NOT alter scheduler_cls for non-hybrid sync configs.
    for var in (
        "VLLM_HPU_MIN_PREFILL_CHUNK",
        "VLLM_HPU_MAX_PREFILLS_PER_STEP",
        "VLLM_HPU_PREFILL_SCHEDULE_INTERVAL",
        "VLLM_HPU_PREFILL_CHUNK_ALIGN",
    ):
        monkeypatch.delenv(var, raising=False)
    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=False, scheduler_cls=None),
        speculative_config=None,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        model_config=SimpleNamespace(is_hybrid=False),
    )
    HpuPlatform._maybe_use_hpu_scheduler(cfg)
    assert cfg.scheduler_config.scheduler_cls is None

    # Setting VLLM_HPU_PREFILL_SCHEDULE_INTERVAL selects HPUScheduler for sync configs.
    monkeypatch.setenv("VLLM_HPU_MAX_PREFILLS_PER_STEP", "1")
    monkeypatch.setenv("VLLM_HPU_PREFILL_SCHEDULE_INTERVAL", "4")
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_ALIGN", "128")
    HpuPlatform._maybe_use_hpu_scheduler(cfg)
    assert cfg.scheduler_config.scheduler_cls == "vllm_gaudi.v1.core.sched.hpu_scheduler.HPUScheduler"

    # Synchronous HPUScheduler enforces MAX_PREFILLS=1, INTERVAL=4, and CHUNK_ALIGN=128.
    # Synchronous Scheduler (unlike AsyncScheduler) advances output tokens on update_from_output.
    sched = _make_scheduler(HPUScheduler, offline_model_dir)
    r0, r1 = _make_requests(1024, 1500, max_tokens=20)
    sched.add_request(r0)
    sched.add_request(r1)
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1024}
    for tok in (10, 11, 12):
        r0.append_output_token_ids(tok)
        assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1}
    r0.append_output_token_ids(13)
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 896}


def test_prefill_chunk_cap_prevents_mixed_step_truncation(
    monkeypatch: pytest.MonkeyPatch, offline_model_dir: Path
):
    """Setting max_num_batched_tokens = cap + decode_headroom avoids 8192 -> 8064 truncation."""
    monkeypatch.setenv("VLLM_HPU_MAX_PREFILLS_PER_STEP", "1")
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_ALIGN", "128")
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_CAP", "1024")

    sched = _make_scheduler(
        HPUAsyncScheduler,
        offline_model_dir,
        max_num_batched_tokens=1024 + 128,
        max_model_len=4096,
        max_num_seqs=12,
    )
    for req in _make_requests(600, 2048, max_tokens=20):
        sched.add_request(req)

    # r0 finishes 600-token prompt.
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 600}
    # Mixed step: r0 decodes (1) + r1 gets FULL 1024 chunk (not truncated to 896!).
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 1024}
    # Second mixed step: r1 finishes the exact remaining 1024 tokens in 2 chunks total (not 3!).
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 1024}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 1}


def test_tiny_continuation_tail_waits_proportionally_not_full_interval(
    monkeypatch: pytest.MonkeyPatch, offline_model_dir: Path
):
    """A tiny continuation remainder (e.g. 9 tokens after an 8192 chunk) must wait 1 decode step,
    not full interval-1=31 steps, and must only deduct proportional credit."""
    monkeypatch.setenv("VLLM_HPU_MAX_PREFILLS_PER_STEP", "1")
    monkeypatch.setenv("VLLM_HPU_PREFILL_SCHEDULE_INTERVAL", "32")
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_ALIGN", "128")
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_CAP", "1024")

    sched = _make_scheduler(
        HPUAsyncScheduler,
        offline_model_dir,
        max_num_batched_tokens=1024 + 128,
        max_model_len=4096,
        max_num_seqs=12,
    )
    # r0 decodes while r1 has 1024 + 9 = 1033 tokens.
    for req in _make_requests(1024, 1033, max_tokens=64):
        sched.add_request(req)

    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1024}
    # Full wait (31 decode steps) before r1's full 1024 chunk.
    for _ in range(31):
        assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 1024}

    # Remaining 9 tokens: ceil(31 * 9 / 1024) == 1 decode step (NOT 31!).
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 9}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 1}


def _set_qwen4_idle_prefill_envs(
    monkeypatch: pytest.MonkeyPatch, *, enabled: str = "1"
) -> None:
    monkeypatch.setenv("VLLM_HPU_IDLE_PREFILL_BATCHING", enabled)
    monkeypatch.setenv("VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET", "16384")
    monkeypatch.setenv("VLLM_HPU_IDLE_MAX_PREFILLS_PER_STEP", "4")
    monkeypatch.setenv("VLLM_HPU_IDLE_SINGLE_PREFILL_CHUNK_CAP", "16384")
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_CAP", "8192")
    monkeypatch.setenv("VLLM_HPU_MAX_PREFILLS_PER_STEP", "1")
    monkeypatch.setenv("VLLM_HPU_PREFILL_SCHEDULE_INTERVAL", "4")
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_ALIGN", "128")
    monkeypatch.setenv("VLLM_HPU_MIN_PREFILL_CHUNK", "2048")


def test_idle_prefill_batching_c1_runs_16384_chunks(
    monkeypatch: pytest.MonkeyPatch, offline_long_model_dir: Path
):
    """Single idle prefill expands to 1x16384 when no active decodes exist."""
    _set_qwen4_idle_prefill_envs(monkeypatch, enabled="1")
    sched = _make_scheduler(
        HPUAsyncScheduler,
        offline_long_model_dir,
        max_num_batched_tokens=16384,
        max_model_len=65536,
        max_num_seqs=12,
        block_size=128,
        num_blocks=2048,
    )
    for req in _make_requests(32768, max_tokens=20, block_size=128):
        sched.add_request(req)

    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 16384}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 16384}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1}
    assert sched.max_num_scheduled_tokens == 16384


def test_idle_prefill_batching_c2_runs_2x8192_in_lockstep(
    monkeypatch: pytest.MonkeyPatch, offline_long_model_dir: Path
):
    """C=2 idle prefills share the 16384 budget as optimal 2x8192 chunks and enter decode together."""
    _set_qwen4_idle_prefill_envs(monkeypatch, enabled="1")
    sched = _make_scheduler(
        HPUAsyncScheduler,
        offline_long_model_dir,
        max_num_batched_tokens=16384,
        max_model_len=65536,
        max_num_seqs=12,
        block_size=128,
        num_blocks=2048,
    )
    for req in _make_requests(32768, 32768, max_tokens=20, block_size=128):
        sched.add_request(req)

    for _ in range(4):
        assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 8192, "r1": 8192}
    # Both finish simultaneously -> immediate BS=2 decode with zero INTERVAL=4 stall.
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 1}


def test_idle_prefill_batching_c4_4k_and_short_tails_single_step(
    monkeypatch: pytest.MonkeyPatch, offline_long_model_dir: Path
):
    """C=4x4096 completes in a single 16384-token step; short tails (< min_chunk) are never rejected."""
    _set_qwen4_idle_prefill_envs(monkeypatch, enabled="1")
    sched = _make_scheduler(
        HPUAsyncScheduler,
        offline_long_model_dir,
        max_num_batched_tokens=16384,
        max_model_len=65536,
        max_num_seqs=12,
        block_size=128,
        num_blocks=2048,
    )
    for req in _make_requests(4096, 4096, 4096, 4096, max_tokens=20, block_size=128):
        sched.add_request(req)

    assert dict(sched.schedule().num_scheduled_tokens) == {
        "r0": 4096,
        "r1": 4096,
        "r2": 4096,
        "r3": 4096,
    }
    assert dict(sched.schedule().num_scheduled_tokens) == {
        "r0": 1,
        "r1": 1,
        "r2": 1,
        "r3": 1,
    }

    # Verify short requests/tails (< min_prefill_chunk=2048) all join cleanly in 1 step.
    sched_tail = _make_scheduler(
        HPUAsyncScheduler,
        offline_long_model_dir,
        max_num_batched_tokens=16384,
        max_model_len=65536,
        max_num_seqs=12,
        block_size=128,
        num_blocks=2048,
    )
    for req in _make_requests(1300, 1300, 1300, 1300, max_tokens=20, block_size=128):
        sched_tail.add_request(req)
    assert dict(sched_tail.schedule().num_scheduled_tokens) == {
        "r0": 1300,
        "r1": 1300,
        "r2": 1300,
        "r3": 1300,
    }


def test_idle_prefill_batching_c4_32k_lockstep_alternation(
    monkeypatch: pytest.MonkeyPatch, offline_long_model_dir: Path
):
    """C=4x32K alternates [r0,r1] -> [r2,r3] -> [r0,r1] -> [r2,r3] in lockstep to the end."""
    _set_qwen4_idle_prefill_envs(monkeypatch, enabled="1")
    sched = _make_scheduler(
        HPUAsyncScheduler,
        offline_long_model_dir,
        max_num_batched_tokens=16384,
        max_model_len=65536,
        max_num_seqs=12,
        block_size=128,
        num_blocks=2048,
    )
    for req in _make_requests(32768, 32768, 32768, 32768, max_tokens=20, block_size=128):
        sched.add_request(req)

    # Lockstep 2x8K waves: all 4 requests advance 0 -> 8K -> 16K -> 24K before any enters decode.
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 8192, "r1": 8192}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r2": 8192, "r3": 8192}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 8192, "r1": 8192}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r2": 8192, "r3": 8192}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 8192, "r1": 8192}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r2": 8192, "r3": 8192}
    # Step 6: r0 & r1 finish their final 8192 chunk and transition to active decode.
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 8192, "r1": 8192}

    # Immediately upon active decode, INTERVAL=4 + max_prefills=1 + budget=8320 takes over.
    for _ in range(3):
        assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 1}
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 1, "r2": 8192}
    for _ in range(3):
        assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 1, "r1": 1, "r2": 1}
    assert dict(sched.schedule().num_scheduled_tokens) == {
        "r0": 1,
        "r1": 1,
        "r2": 1,
        "r3": 8192,
    }
    assert dict(sched.schedule().num_scheduled_tokens) == {
        "r0": 1,
        "r1": 1,
        "r2": 1,
        "r3": 1,
    }


def test_idle_prefill_batching_active_decode_reverts_to_p1_caps(
    monkeypatch: pytest.MonkeyPatch, offline_long_model_dir: Path
):
    """Any active decode immediately reverts budget=8320, max_prefills=1, chunk_cap=8192, INTERVAL=4."""
    _set_qwen4_idle_prefill_envs(monkeypatch, enabled="1")
    sched = _make_scheduler(
        HPUAsyncScheduler,
        offline_long_model_dir,
        max_num_batched_tokens=16384,
        max_model_len=65536,
        max_num_seqs=12,
        block_size=128,
        num_blocks=2048,
    )
    r0 = _make_requests(4096, max_tokens=40, prefix="a", block_size=128)[0]
    sched.add_request(r0)

    # r0 prefills while idle, then accrues 3 decode steps (full INTERVAL=4 credit).
    assert dict(sched.schedule().num_scheduled_tokens) == {"a0": 4096}
    for _ in range(3):
        assert dict(sched.schedule().num_scheduled_tokens) == {"a0": 1}

    # Two new 16K prompts arrive while a0 is actively decoding.
    b0, b1 = _make_requests(16384, 16384, max_tokens=40, prefix="b", block_size=128)
    sched.add_request(b0)
    sched.add_request(b1)

    # Release step: MUST cap to single 8192 chunk (not 16384, not b0+b1) and restore base budget.
    s_rel = dict(sched.schedule().num_scheduled_tokens)
    assert s_rel == {"a0": 1, "b0": 8192}
    assert sched.max_num_scheduled_tokens == 16384

    # INTERVAL=4 strictly enforces 3 decode-only steps before b0's second 8192 chunk.
    for _ in range(3):
        assert dict(sched.schedule().num_scheduled_tokens) == {"a0": 1}
    assert dict(sched.schedule().num_scheduled_tokens) == {"a0": 1, "b0": 8192}

    # Even with two short waiting prompts, max_prefills=1 admits only 1 per release step.
    for _ in range(3):
        assert dict(sched.schedule().num_scheduled_tokens) == {"a0": 1, "b0": 1}
    assert dict(sched.schedule().num_scheduled_tokens) == {"a0": 1, "b0": 1, "b1": 8192}


def test_idle_prefill_batching_waiting_unadmittable_zero_deadlock_fallback(
    monkeypatch: pytest.MonkeyPatch, offline_long_model_dir: Path
):
    """When KV pressure blocks admitting waiting requests, retry clears waiting_reserve with zero deadlock."""
    _set_qwen4_idle_prefill_envs(monkeypatch, enabled="1")
    # block_size=128: r0(9216) and r1(9216) take 64 blocks each on step 0 (128 blocks total).
    # With num_blocks=160, only 32 blocks (4096 tokens) remain free:
    # waiting r2(16384) & r3(16384) need 64 blocks (8192 tokens) each and cannot be admitted,
    # while running r0 & r1 only need 8 blocks (1024 tokens) each to finish!
    sched = _make_scheduler(
        HPUAsyncScheduler,
        offline_long_model_dir,
        max_num_batched_tokens=16384,
        max_model_len=65536,
        max_num_seqs=12,
        block_size=128,
        num_blocks=160,
    )
    for req in _make_requests(9216, 9216, 16384, 16384, max_tokens=20, block_size=128):
        sched.add_request(req)

    # Step 0: r0(8192) + r1(8192) allocated (128 blocks used, 32 blocks free).
    assert dict(sched.schedule().num_scheduled_tokens) == {"r0": 8192, "r1": 8192}

    # Step 1: waiting_reserve=16384 initially defers r0/r1, waiting r2 fails KV allocation
    # (needs 64 blocks > 32 free), fallback clears waiting_reserve and retries -> r0 & r1 finish!
    s1 = sched.schedule()
    assert s1.total_num_scheduled_tokens > 0
    assert dict(s1.num_scheduled_tokens) == {"r0": 1024, "r1": 1024}
    assert sched.max_num_scheduled_tokens == 16384


def test_idle_prefill_batching_disabled_matches_pure_p1(
    monkeypatch: pytest.MonkeyPatch, offline_long_model_dir: Path
):
    """VLLM_HPU_IDLE_PREFILL_BATCHING=0 reverts 100% identically to pure P1 scheduling."""
    # Baseline pure P1 (no IDLE_* env vars set)
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_CAP", "8192")
    monkeypatch.setenv("VLLM_HPU_MAX_PREFILLS_PER_STEP", "1")
    monkeypatch.setenv("VLLM_HPU_PREFILL_SCHEDULE_INTERVAL", "4")
    monkeypatch.setenv("VLLM_HPU_PREFILL_CHUNK_ALIGN", "128")
    monkeypatch.setenv("VLLM_HPU_MIN_PREFILL_CHUNK", "2048")
    p1_sched = _make_scheduler(
        HPUAsyncScheduler,
        offline_long_model_dir,
        max_num_batched_tokens=8320,
        max_model_len=65536,
        max_num_seqs=12,
        block_size=128,
        num_blocks=2048,
    )
    for req in _make_requests(16384, 16384, 16384, max_tokens=20, block_size=128):
        p1_sched.add_request(req)
    p1_trace = [dict(p1_sched.schedule().num_scheduled_tokens) for _ in range(12)]

    # Explicitly disabled IDLE_PREFILL_BATCHING=0 with idle budgets populated
    _set_qwen4_idle_prefill_envs(monkeypatch, enabled="0")
    off_sched = _make_scheduler(
        HPUAsyncScheduler,
        offline_long_model_dir,
        max_num_batched_tokens=8320,
        max_model_len=65536,
        max_num_seqs=12,
        block_size=128,
        num_blocks=2048,
    )
    for req in _make_requests(16384, 16384, 16384, max_tokens=20, block_size=128):
        off_sched.add_request(req)
    off_trace = [dict(off_sched.schedule().num_scheduled_tokens) for _ in range(12)]

    assert off_trace == p1_trace
    assert off_trace[0] == {"r0": 8192}
    assert off_trace[1] == {"r0": 8192}
    assert off_trace[2] == {"r0": 1}
