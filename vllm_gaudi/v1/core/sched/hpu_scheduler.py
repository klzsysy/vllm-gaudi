# SPDX-License-Identifier: Apache-2.0
import time
from functools import cached_property

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus
from vllm_gaudi.extension.logger import logger as init_logger

import vllm_gaudi.envs as gaudi_envs

logger = init_logger()


class HPUScheduler(Scheduler):
    """HPU scheduler base with hybrid chunk splits and concurrent decode-priority controls.

    ``HPUAsyncScheduler`` derives from this class so both synchronous and async
    scheduling share identical Mamba/GDN chunk alignment, single-prefill-per-step
    capping (``VLLM_HPU_MAX_PREFILLS_PER_STEP``), decode-burst prefill cadence
    (``VLLM_HPU_PREFILL_SCHEDULE_INTERVAL``), partial-chunk alignment
    (``VLLM_HPU_PREFILL_CHUNK_ALIGN``), and sliver filtering
    (``VLLM_HPU_MIN_PREFILL_CHUNK``).
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from vllm_gaudi.v1.kv_offload.qwen4_prefix_config import (
            is_qwen4_sparse_prefix_connector,
        )

        if is_qwen4_sparse_prefix_connector(
            getattr(self.vllm_config, "kv_transfer_config", None)
        ) and not getattr(self, "defer_async_loads", False):
            # Qwen4SparsePrefixConnector restores KV synchronously inside Worker
            # execute_model() -> start_load_kv(), strictly stream-ordered after
            # prior steps (never out-of-band from the Scheduler). Disabling
            # defer_block_free prevents stranding freed blocks in deferred_frees
            # across idle batch_queue boundaries and guarantees immediate 0.0%
            # idle L1 unpin demotion on kv_cache_manager.free().
            self.defer_block_free = False
        self._hpu_last_prefill_step: dict[str, int] = {}
        self._hpu_sched_step_seq: int = 0
        logger.info(
            "[HPU] Scheduler %s initialized (async=%s, max_prefills_per_step=%d, "
            "prefill_schedule_interval=%d, prefill_chunk_align=%d, "
            "prefill_chunk_cap=%d, min_prefill_chunk=%d, "
            "idle_prefill_batching=%s, idle_token_budget=%d, "
            "idle_max_prefills=%d, idle_single_chunk_cap=%d)",
            type(self).__name__,
            bool(getattr(self.scheduler_config, "async_scheduling", False)),
            self._max_prefills_per_step,
            self._prefill_schedule_interval,
            self._prefill_chunk_align,
            self._prefill_chunk_cap,
            self._min_prefill_chunk,
            self._idle_prefill_batching_enabled,
            self._idle_prefill_token_budget,
            self._idle_max_prefills_per_step,
            self._idle_single_prefill_chunk_cap,
        )

    @staticmethod
    def _parse_int_env(raw: str, *, allow_negative: bool = False) -> int:
        value = raw.strip()
        if not value:
            return 0
        try:
            parsed = int(value)
        except ValueError:
            return 0
        return parsed if allow_negative else max(parsed, 0)

    @cached_property
    def _min_prefill_chunk(self) -> int:
        """``VLLM_HPU_MIN_PREFILL_CHUNK``: smallest first chunk of a new prefill
        that may join a step already carrying another prefill (0 = off)."""
        return self._parse_int_env(gaudi_envs.VLLM_HPU_MIN_PREFILL_CHUNK)

    @cached_property
    def _max_prefills_per_step(self) -> int:
        """``VLLM_HPU_MAX_PREFILLS_PER_STEP``: max distinct prefill requests per
        step (0 = unlimited)."""
        return self._parse_int_env(gaudi_envs.VLLM_HPU_MAX_PREFILLS_PER_STEP)

    @cached_property
    def _prefill_schedule_interval(self) -> int:
        """``VLLM_HPU_PREFILL_SCHEDULE_INTERVAL``: decode-burst cadence when
        active decodes coexist with pending prefills (0/1 = off, >=2 = run up to
        N-1 decode-only steps per prefill step, -1 = strict decode-first)."""
        return self._parse_int_env(
            gaudi_envs.VLLM_HPU_PREFILL_SCHEDULE_INTERVAL, allow_negative=True
        )

    @cached_property
    def _prefill_chunk_align(self) -> int:
        """``VLLM_HPU_PREFILL_CHUNK_ALIGN``: granularity to align partial prefill
        chunks down to (0/1 = off, e.g. 128 for hybrid GDN/QSA models)."""
        return self._parse_int_env(gaudi_envs.VLLM_HPU_PREFILL_CHUNK_ALIGN)

    @cached_property
    def _prefill_chunk_cap(self) -> int:
        """``VLLM_HPU_PREFILL_CHUNK_CAP``: hard token cap per prefill chunk
        independent of ``max_num_batched_tokens`` (0 = off). Lets mixed steps
        carry decode headroom without truncating prefill chunks."""
        return self._parse_int_env(gaudi_envs.VLLM_HPU_PREFILL_CHUNK_CAP)

    @cached_property
    def _idle_prefill_batching_enabled(self) -> bool:
        """``VLLM_HPU_IDLE_PREFILL_BATCHING``: dynamically expand per-step
        prefill token budget and concurrency when no active decodes exist."""
        return bool(gaudi_envs.VLLM_HPU_IDLE_PREFILL_BATCHING)

    @cached_property
    def _idle_prefill_token_budget(self) -> int:
        """``VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET``: per-step token budget when
        no active decodes exist (0 = do not override base max_num_scheduled_tokens)."""
        return self._parse_int_env(str(gaudi_envs.VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET))

    @cached_property
    def _idle_max_prefills_per_step(self) -> int:
        """``VLLM_HPU_IDLE_MAX_PREFILLS_PER_STEP``: max distinct prefill
        requests per step when no active decodes exist (0 = inherit)."""
        return self._parse_int_env(str(gaudi_envs.VLLM_HPU_IDLE_MAX_PREFILLS_PER_STEP))

    @cached_property
    def _idle_single_prefill_chunk_cap(self) -> int:
        """``VLLM_HPU_IDLE_SINGLE_PREFILL_CHUNK_CAP``: single-request chunk cap
        when exactly 1 pending prefill exists and no active decodes exist
        (0 = inherit ``VLLM_HPU_PREFILL_CHUNK_CAP``)."""
        return self._parse_int_env(str(gaudi_envs.VLLM_HPU_IDLE_SINGLE_PREFILL_CHUNK_CAP))

    def _estimate_idle_waiting_reserve(
        self, admit_slots: int, chunk_cap: int, idle_budget: int
    ) -> int:
        """Estimate first-chunk token demand for up to ``admit_slots`` eligible waiting requests."""
        if admit_slots <= 0 or idle_budget <= 0:
            return 0
        eff_cap = chunk_cap if chunk_cap > 0 else idle_budget
        reserve = 0
        counted = 0
        ec_pending_fn = getattr(self, "_ec_transfer_pending", None)
        for req in self.waiting:
            if counted >= admit_slots or reserve >= idle_budget:
                break
            if req.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                continue
            if getattr(req, "num_stale_output_tokens", 0) and not getattr(
                req, "drop_stale_output", False
            ):
                continue
            if callable(ec_pending_fn) and ec_pending_fn(
                req, int(req.num_computed_tokens)
            ):
                continue
            rem = max(int(req.num_tokens - req.num_computed_tokens), 0)
            if rem <= 0:
                continue
            reserve += min(rem, eff_cap)
            counted += 1
        return min(reserve, idle_budget)

    def _prefill_budget_unit(self) -> int:
        max_batched = max(int(getattr(self, "max_num_scheduled_tokens", 0) or 0), 1)
        cap = self._prefill_chunk_cap
        return min(cap, max_batched) if cap > 0 else max_batched

    def _required_decode_steps_for_pending_prefill(self, interval: int) -> int:
        """Compute decode-burst steps required before admitting the next pending prefill.

        Both new prompts and continuation chunks scale proportionally with
        ``min(remaining, prefill_unit) / prefill_unit``. Continuation chunks use
        ceiling division (minimum 1 decode step when ``remaining > 0``) so tiny
        tail remainders (e.g. 9-233 tokens) never wait a full ``interval - 1``
        cycle while still flushing at least 1 decode step between chunks. Short
        new waiting prompts use floor division so interactive chat batches still
        ramp to ``BS=4..12`` rapidly without serializing at ``BS=1``.
        """
        if interval < 0:
            return 1 << 30
        full_wait = interval - 1
        prefill_unit = self._prefill_budget_unit()
        for r in self.running:
            if r.is_prefill_chunk:
                rem = max(int(r.num_tokens - r.num_computed_tokens), 0)
                if rem == 0:
                    return 0
                scaled = (full_wait * min(rem, prefill_unit) + prefill_unit - 1) // prefill_unit
                return min(max(scaled, 1), full_wait)
        if not self.waiting:
            return full_wait
        next_req = self.waiting.peek_request()
        next_rem = max(int(next_req.num_tokens - next_req.num_computed_tokens), 0)
        return (full_wait * min(next_rem, prefill_unit)) // prefill_unit

    def schedule(self, throttle_prefills: bool = False):
        self._step_prefill_req_ids: set[str] = set()
        self._step_running_prefill_toks_by_id: dict[str, int] = {}
        self._hpu_sched_step_seq = getattr(self, "_hpu_sched_step_seq", 0) + 1
        last_prefill_step = getattr(self, "_hpu_last_prefill_step", None)
        if last_prefill_step is None:
            last_prefill_step = {}
            self._hpu_last_prefill_step = last_prefill_step

        interval = self._prefill_schedule_interval
        decode_steps = getattr(self, "_hpu_decode_only_steps", 0)
        force_release = getattr(self, "_hpu_force_release_prefill", False)
        self._hpu_force_release_prefill = False
        hpu_defer = False
        prev_cap_bound = None

        has_active_decode = any(
            (not r.is_prefill_chunk) and (not self._needs_no_more_steps(r))
            for r in self.running
        )
        running_prefills = [r for r in self.running if r.is_prefill_chunk]
        waiting_count = len(self.waiting)
        pending_prefills = len(running_prefills) + waiting_count
        idle_prefill_active = bool(
            self._idle_prefill_batching_enabled
            and (not has_active_decode)
            and pending_prefills > 0
        )

        base_max_scheduled = self.max_num_scheduled_tokens
        self._step_max_prefills = self._max_prefills_per_step
        self._step_chunk_cap = self._prefill_chunk_cap
        self._step_idle_budget = 0
        self._step_idle_waiting_reserve = 0

        was_chunked_ids = (
            {r.request_id for r in running_prefills}
            if interval != 0 and interval != 1
            else ()
        )

        try:
            if idle_prefill_active:
                idle_budget = (
                    min(base_max_scheduled, self._idle_prefill_token_budget)
                    if self._idle_prefill_token_budget > 0
                    else base_max_scheduled
                )
                self.max_num_scheduled_tokens = idle_budget
                self._step_idle_budget = idle_budget
                self._step_max_prefills = (
                    self._idle_max_prefills_per_step
                    if self._idle_max_prefills_per_step > 0
                    else self._max_prefills_per_step
                )
                if pending_prefills == 1 and self._idle_single_prefill_chunk_cap > 0:
                    self._step_chunk_cap = min(
                        self._idle_single_prefill_chunk_cap, idle_budget
                    )
                else:
                    self._step_chunk_cap = self._prefill_chunk_cap

                # Lockstep least-computed-first ordering: keep co-running prefills
                # marching in lockstep (breaking ties by least-recently-scheduled)
                # so no pair races into decode early and triggers INTERVAL throttling.
                if len(running_prefills) > 1:
                    self.running = [
                        r
                        for _, r in sorted(
                            enumerate(self.running),
                            key=lambda item: (
                                0 if not item[1].is_prefill_chunk else 1,
                                int(item[1].num_computed_tokens),
                                last_prefill_step.get(item[1].request_id, 0),
                                item[0],
                            ),
                        )
                    ]

                max_active = min(
                    self.max_num_running_reqs,
                    getattr(self, "max_num_active_reqs", self.max_num_running_reqs),
                )
                cur_active = len(self.running) + getattr(
                    self, "num_waiting_for_streaming_input", 0
                )
                if (
                    waiting_count > 0
                    and cur_active < max_active
                    and len(running_prefills) > 0
                ):
                    req_slot_cap = (
                        self._step_max_prefills
                        if self._step_max_prefills > 0
                        else waiting_count
                    )
                    admit_slots = min(
                        waiting_count, max_active - cur_active, req_slot_cap
                    )
                    self._step_idle_waiting_reserve = (
                        self._estimate_idle_waiting_reserve(
                            admit_slots, self._step_chunk_cap, idle_budget
                        )
                    )
            elif has_active_decode and self._idle_prefill_batching_enabled:
                # Immediately revert to active-decode P1 limits to protect decode TPOT.
                active_budget = (
                    (self._prefill_chunk_cap + 128)
                    if self._prefill_chunk_cap > 0
                    else base_max_scheduled
                )
                self.max_num_scheduled_tokens = min(base_max_scheduled, active_budget)

            if interval != 0 and interval != 1 and not force_release:
                has_pending_prefill = bool(self.waiting) or bool(was_chunked_ids)
                if has_active_decode and has_pending_prefill:
                    req_wait = self._required_decode_steps_for_pending_prefill(interval)
                    if interval < 0 or decode_steps < req_wait:
                        hpu_defer = True
                        throttle_prefills = True
                        if hasattr(self, "prefill_capacity_bound"):
                            prev_cap_bound = self.prefill_capacity_bound
                            self.prefill_capacity_bound = False

            prev_kv_xfer_count = len(getattr(self, "_kv_transfer_req_ids", ()))
            output = super().schedule(throttle_prefills)
            if (
                self._step_idle_waiting_reserve > 0
                and output.total_num_scheduled_tokens == 0
                and len(getattr(self, "_kv_transfer_req_ids", ())) == prev_kv_xfer_count
            ):
                # Zero-deadlock fallback: waiting requests could not be admitted
                # (e.g. KV cache pressure), so clear the waiting reserve and let
                # running prefills make forward progress immediately.
                if output.finished_req_ids:
                    self.finished_req_ids |= set(output.finished_req_ids)
                if hasattr(self, "_idle_step"):
                    self._idle_step = None
                self._step_idle_waiting_reserve = 0
                self._step_prefill_req_ids.clear()
                self._step_running_prefill_toks_by_id.clear()
                output = super().schedule(throttle_prefills)
        finally:
            self.max_num_scheduled_tokens = base_max_scheduled
            if hpu_defer and prev_cap_bound is not None:
                self.prefill_capacity_bound = prev_cap_bound

        if self._step_prefill_req_ids:
            for rid in self._step_prefill_req_ids:
                if rid in output.num_scheduled_tokens:
                    last_prefill_step[rid] = self._hpu_sched_step_seq
        if last_prefill_step:
            active_ids = {r.request_id for r in self.running}
            for stale_id in list(last_prefill_step.keys()):
                if stale_id not in active_ids:
                    del last_prefill_step[stale_id]

        if interval != 0 and interval != 1:
            prefill_toks = 0
            did_chunked = False
            if self._step_prefill_req_ids:
                for r in self.running:
                    rid = r.request_id
                    if rid in self._step_prefill_req_ids and rid in output.num_scheduled_tokens:
                        prefill_toks += int(output.num_scheduled_tokens[rid])
                        if r.is_prefill_chunk or rid in was_chunked_ids:
                            did_chunked = True
            if prefill_toks > 0:
                if interval > 1:
                    full_wait = interval - 1
                    prefill_unit = self._prefill_budget_unit()
                    if did_chunked:
                        cost = (full_wait * min(prefill_toks, prefill_unit) + prefill_unit - 1) // prefill_unit
                        cost = min(max(cost, 1), full_wait)
                    else:
                        cost = (full_wait * min(prefill_toks, prefill_unit)) // prefill_unit
                    self._hpu_decode_only_steps = max(decode_steps - cost, 0)
                else:
                    self._hpu_decode_only_steps = 0
            elif output.total_num_scheduled_tokens > 0:
                if interval > 1:
                    self._hpu_decode_only_steps = min(decode_steps + 1, interval - 1)
                else:
                    self._hpu_decode_only_steps = decode_steps + 1
            elif hpu_defer:
                # Guard against edge cases where no decode tokens could be scheduled
                # despite active decodes: release prefill immediately next step.
                self._hpu_force_release_prefill = True
                self._hpu_decode_only_steps = max(interval - 1, 0)
            else:
                self._hpu_decode_only_steps = 0

        return output

    def _reserve_prefill_lookahead(self, request: Request, num_computed_tokens: int, num_new_tokens: int) -> int:
        """HPU override: enforce prefill concurrency, chunk alignment, and minimum
        chunk rules on HPU hybrid models.

        The HPU runner executes each prefill of a hybrid model as a separate
        pass, so scheduling a second prefill (or a small head sliver) in leftover
        budget burns a full extra pass and doubles decode stall latency.
        Returning 0 makes the base scheduler defer/requeue the request cleanly.
        """
        num_new_tokens = super()._reserve_prefill_lookahead(request, num_computed_tokens, num_new_tokens)
        if num_new_tokens == 0:
            return 0

        remaining = request.num_tokens - num_computed_tokens
        is_prefill = (num_computed_tokens < request.num_prompt_tokens) or (remaining > 1)
        if not is_prefill:
            return num_new_tokens

        # Count prefills actually committed to this step so far (only requests
        # still in self.running — failed/preempted allocations are excluded).
        scheduled_prefills = sum(
            1 for r in self.running if r.request_id in self._step_prefill_req_ids
        )

        # 1. Cap distinct prefill requests per step (e.g. 1 with active decode,
        #    up to idle_max_prefills when idle prefill batching is active).
        max_prefills = getattr(self, "_step_max_prefills", self._max_prefills_per_step)
        if max_prefills > 0 and scheduled_prefills >= max_prefills:
            return 0

        # 1b. Cap per-request prefill chunk size independently of decode headroom
        #     (e.g. max_num_batched_tokens=8320, prefill_chunk_cap=8192 -> mixed
        #     decode+prefill steps still get full 8192-token chunks; single idle
        #     prefill can expand to idle_single_prefill_chunk_cap=16384).
        chunk_cap = getattr(self, "_step_chunk_cap", self._prefill_chunk_cap)
        if chunk_cap > 0 and num_new_tokens > chunk_cap:
            num_new_tokens = chunk_cap

        # 2. Align strictly partial prefill chunks (e.g. 8189 -> 8064 on mixed
        #    decode+prefill steps) without ever truncating final chunks or short prompts.
        chunk_align = self._prefill_chunk_align
        if chunk_align > 1 and num_new_tokens < remaining:
            aligned = (num_new_tokens // chunk_align) * chunk_align
            if aligned == 0:
                return 0
            num_new_tokens = aligned

        # 3. Defer waiting head slivers smaller than VLLM_HPU_MIN_PREFILL_CHUNK
        #    when another prefill is already in the step.
        min_chunk = self._min_prefill_chunk
        if (min_chunk > 0 and request.status != RequestStatus.RUNNING
                and num_new_tokens < min(min_chunk, remaining)
                and scheduled_prefills > 0):
            return 0

        # 4. Qwen4 Sparse-Checkpoint Prefix Cache boundary alignment:
        #    - Support up to 2 checkpoints per prefill step (1 mid-chunk snap_lpos +
        #      1 chunk-end save) across major strides, ChatML message boundaries,
        #      and tail sub-checkpoints without splitting <=4K single-message prompts.
        #    - Never split strictly inside a multimodal feature span.
        conn = getattr(self, "connector", None)
        if conn is not None and getattr(conn, "is_scheduler_ready", False):
            next_chunk_fn = getattr(conn, "next_prefill_chunk_tokens", None)
            if callable(next_chunk_fn):
                num_new_tokens = int(
                    next_chunk_fn(request, num_computed_tokens, num_new_tokens)
                )
            else:
                stride = int(getattr(conn, "ckpt_stride", 0) or 0)
                prompt_len = int(request.num_prompt_tokens)
                mm_feats = getattr(request, "mm_features", None) or ()

                def _inside_mm(pos: int) -> bool:
                    for f in mm_feats:
                        mp = getattr(f, "mm_position", None)
                        if mp is not None and mp.offset < pos < (mp.offset + mp.length):
                            return True
                    return False

                end = num_computed_tokens + num_new_tokens
                if stride >= 128 and num_computed_tokens < prompt_len:
                    next_stride = ((num_computed_tokens // stride) + 1) * stride
                    if (
                        num_computed_tokens < next_stride < end
                        and next_stride <= prompt_len
                        and not _inside_mm(next_stride)
                    ):
                        num_new_tokens = next_stride - num_computed_tokens

        # 5. Idle lockstep waiting-queue reservation: when running prefills have
        #    already advanced past 0 tokens and waiting requests can be admitted
        #    this step, defer running prefills that would consume budget reserved
        #    for waiting head chunks so waiting requests catch up in lockstep.
        waiting_reserve = getattr(self, "_step_idle_waiting_reserve", 0)
        if (
            waiting_reserve > 0
            and request.status == RequestStatus.RUNNING
            and num_computed_tokens > 0
        ):
            running_toks_map = getattr(self, "_step_running_prefill_toks_by_id", {})
            committed_running_toks = sum(
                running_toks_map.get(r.request_id, 0) for r in self.running
            )
            idle_budget = getattr(self, "_step_idle_budget", self.max_num_scheduled_tokens)
            if idle_budget - committed_running_toks - num_new_tokens < waiting_reserve:
                return 0

        self._step_prefill_req_ids.add(request.request_id)
        if request.status == RequestStatus.RUNNING:
            running_toks_map = getattr(self, "_step_running_prefill_toks_by_id", None)
            if running_toks_map is not None:
                running_toks_map[request.request_id] = num_new_tokens
        return num_new_tokens

    def _drain_deferred_frees(self) -> None:
        had_deferred = bool(getattr(self, "deferred_frees", None))
        super()._drain_deferred_frees()
        if had_deferred and getattr(self, "connector", None) is not None:
            demote_fn = getattr(self.connector, "_demote_all_idle_l1_blocks", None)
            if callable(demote_fn):
                demote_fn()

    def reset_prefix_cache(
        self,
        reset_running_requests: bool = False,
        reset_connector: bool = False,
    ) -> bool:
        """Reset KV prefix cache AND Qwen4SparsePrefixConnector L1/L2 tiers in proper order.

        Upstream ``Scheduler.reset_prefix_cache`` invokes ``kv_cache_manager.reset_prefix_cache()``
        before ``reset_connector_cache()`` (and defaults ``reset_connector=False``), which fails
        whenever ``Qwen4SparsePrefixConnector`` holds pinned L1 blocks or leaves L2 populated.
        """
        from vllm_gaudi.v1.kv_offload.qwen4_prefix_config import (
            is_qwen4_sparse_prefix_connector,
        )

        if not is_qwen4_sparse_prefix_connector(
            getattr(self.vllm_config, "kv_transfer_config", None)
        ):
            return super().reset_prefix_cache(
                reset_running_requests=reset_running_requests,
                reset_connector=reset_connector,
            )

        if reset_running_requests:
            timestamp = time.monotonic()
            while self.running:
                request = self.running.pop()
                self._preempt_request(request, timestamp, drop_stale_output=True)
        elif self.running:
            # Active running requests hold KV blocks: fail cleanly without wiping L1/L2 cache.
            return super().reset_prefix_cache(
                reset_running_requests=False,
                reset_connector=False,
            )

        deferred_frees = getattr(self, "deferred_frees", None)
        if deferred_frees:
            while deferred_frees:
                _, blocks = deferred_frees.popleft()
                self.kv_cache_manager.block_pool.free_blocks(list(reversed(blocks)))
            if getattr(self, "connector", None) is not None:
                demote_fn = getattr(self.connector, "_demote_all_idle_l1_blocks", None)
                if callable(demote_fn):
                    demote_fn()

        conn_ok = self.reset_connector_cache()
        if not conn_ok:
            if reset_running_requests:
                raise RuntimeError(
                    "Failed to reset Qwen4SparsePrefixConnector cache while transfers are in flight."
                )
            return False

        return super().reset_prefix_cache(
            reset_running_requests=False,
            reset_connector=False,
        )

    @cached_property
    def _num_mamba_like_layers(self) -> int:
        """Count of mamba-like layers, computed exactly as the model runner
        does (see ``num_mamba_like_layers`` in hpu_model_runner.py).

        Hybrid GDN / linear-attention models (e.g. Qwen3.5, Qwen3-Next) type
        their layers "gdn_attention"/"linear_attention", so a "mamba"-only query
        returns 0. Summing all three keeps this scheduler override in lock-step
        with the runner; otherwise the override self-disables and the runner
        asserts ``context_lens[0] % mamba_chunk_size == 0`` on an unaligned
        value, killing every TP worker. Layer typing is fixed for the model's
        lifetime, so this is cached (computed once per scheduler instance).
        """
        model_config = self.vllm_config.model_config
        return sum(
            model_config.get_num_layers_by_block_type(self.vllm_config.parallel_config, block_type)
            for block_type in ("mamba", "gdn_attention", "linear_attention"))

    @cached_property
    def _align_to_mamba_block(self) -> bool:
        """Qwen3.5 hybrid with prefix caching: in "align" mode an SSM state is
        only checkpointed when a step ends on a state-block boundary.

        Applies to both compact and non-compact GDN: a chunked-prefill split
        that ends mid-state-block would leave the load row holding an
        incomplete boundary state that the next chunk resumes from, so every
        split must land on a mamba state-grid multiple.
        """
        from vllm_gaudi.platform import is_qwen3_5_hybrid_model
        if not self.vllm_config.cache_config.enable_prefix_caching:
            return False
        return is_qwen3_5_hybrid_model(self.vllm_config.model_config)

    @cached_property
    def _mamba_state_block_size(self) -> int:
        """Tokens per mamba state slot, from the mamba groups of the KV cache config.

        Not cache_config.block_size: for these models that is reset to the 128-token HPU
        kernel block, so it is not the state grid (upstream's splitter uses it and would
        align to 128 here). 0 if the mamba groups disagree.
        """
        from vllm.v1.core.kv_cache_utils import is_mamba_group
        sizes = {g.block_size for g in self.kv_cache_config.kv_cache_groups if is_mamba_group(g)}
        return sizes.pop() if len(sizes) == 1 else 0

    @cached_property
    def _mamba_align_chunk_size(self) -> int:
        """Chunk size to align chunked-prefill splits to, mirroring the runner's
        fallback (see ``mamba_chunk_size`` in hpu_model_runner.py).

        ``get_mamba_chunk_size()`` returns the Mamba1 default (2048) when the HF
        config declares neither ``mamba_chunk_size`` nor ``chunk_size``, but the
        runner falls back to 128 in that case. Aligning to 2048 would round
        every sub-2048 partial prefill chunk down to 0.
        """
        model_config = self.vllm_config.model_config
        hf_text_config = model_config.hf_text_config
        chunk_size_is_explicit = (getattr(hf_text_config, "mamba_chunk_size", None) is not None
                                  or getattr(hf_text_config, "chunk_size", None) is not None)
        return model_config.get_mamba_chunk_size() if chunk_size_is_explicit else 128

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        """HPU override: align chunked-prefill splits to mamba_chunk_size.

        The upstream implementation aligns to block_size (e.g. 768).  On HPU
        the model runner requires context_lens to be a multiple of
        mamba_chunk_size.  Since block_size must stay large for memory-layout
        reasons, we substitute mamba_chunk_size here.

        Both the layer count and the chunk size must match the model runner's
        own logic exactly (see the cached properties above); a mismatch makes
        the runner assert on an unaligned context_lens.

        For Qwen3.5 hybrids with prefix caching (``_align_to_mamba_block``,
        both compact and non-compact GDN), chunk ends are additionally placed
        on the mamba state grid (``_mamba_state_block_size``), so the state
        row a chunk reads from holds exactly the tokens its block hash claims.
        """
        chunk_size = self._mamba_align_chunk_size
        num_mamba_layers = self._num_mamba_like_layers
        if num_mamba_layers == 0 or not self.vllm_config.cache_config.enable_prefix_caching:
            return super()._mamba_block_aligned_split(request, num_new_tokens, num_new_local_computed_tokens,
                                                      num_external_computed_tokens)

        num_computed_tokens = (request.num_computed_tokens + num_new_local_computed_tokens +
                               num_external_computed_tokens)
        prompt_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        block_size = self._mamba_state_block_size
        if self._align_to_mamba_block and block_size > 0 and block_size % chunk_size == 0:
            # Round the chunk end down to the state grid, so one chunk may cover several
            # blocks, and stop at the prompt's last full block so its state stays cacheable.
            end = num_computed_tokens + num_new_tokens
            if end < prompt_end:
                aligned = end // block_size * block_size
                if aligned > num_computed_tokens:
                    end = aligned
                else:
                    end = num_computed_tokens + num_new_tokens // chunk_size * chunk_size
            # A chunk starting mid-block (after a sub-block chunk) must stop at the next
            # boundary: running past it leaves that block holding the sub-block state,
            # which is then hashed as covering the full block.
            if num_computed_tokens < prompt_end and num_computed_tokens % block_size:
                end = min(end, (num_computed_tokens // block_size + 1) * block_size)
            last_cacheable = request.num_tokens - request.num_tokens % block_size
            if num_computed_tokens < last_cacheable < end:
                end = last_cacheable
            return max(end - num_computed_tokens, 0)
        if num_computed_tokens < prompt_end:
            remaining = prompt_end - num_computed_tokens
            if num_new_tokens < remaining:
                # Partial prefill: round down so context_lens stays
                # chunk_size-aligned after this step.
                num_new_tokens = (num_new_tokens // chunk_size * chunk_size)
        return num_new_tokens
