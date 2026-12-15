# SPDX-License-Identifier: Apache-2.0
"""Zero-sync 16-gram exact suffix draft cache for Intel Gaudi2 speculative decoding.

Maintains a bounded per-request token history with an O(1) 4-gram inverted index
on CPU so speculative decode steps can override built-in MTP drafts whenever an
exact suffix of length 4..16 matches earlier in the prompt or generated output.

Under async speculative decoding (``use_async_spec_decode=True``), CPU history
naturally lags the in-flight HPU step by one step. Instead of inserting a
blocking HPU->CPU sync, ``match_async_window`` returns the continuation window
``C[0..2K]`` following the longest exact suffix in the confirmed history, and
``apply_async_suffix_override`` verifies all ``n_valid`` tokens produced on HPU
in the current step against ``C[:n_valid]`` purely on-device via ``torch.where``.
When no request in the batch has a suffix match, zero HPU ops or H2D copies are
enqueued.
"""
from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence

import torch

from vllm_gaudi.utils import async_h2d_copy

_INVALID_VERIFY_TOKEN = -2


class _ReqSuffixState:
    """Bounded token ring + 4-gram end-position index for a single request."""

    __slots__ = ("tokens", "index", "max_history", "max_postings")

    def __init__(
        self,
        initial_tokens: Sequence[int],
        max_history: int = 32768,
        max_postings: int = 8,
    ) -> None:
        self.max_history = max_history
        self.max_postings = max_postings
        if len(initial_tokens) > max_history:
            self.tokens: list[int] = [int(t) for t in initial_tokens[-max_history:] if t >= 0]
        else:
            self.tokens = [int(t) for t in initial_tokens if t >= 0]
        self.index: dict[tuple[int, int, int, int], list[int]] = {}
        self._index_range(3, len(self.tokens))

    def _index_range(self, start_end_pos: int, stop_end_pos: int) -> None:
        toks = self.tokens
        idx = self.index
        cap = self.max_postings
        s = max(3, start_end_pos)
        for end_pos in range(s, stop_end_pos):
            key = (toks[end_pos - 3], toks[end_pos - 2], toks[end_pos - 1], toks[end_pos])
            postings = idx.get(key)
            if postings is None:
                idx[key] = [end_pos]
            else:
                postings.append(end_pos)
                if len(postings) > cap:
                    del postings[0]

    def extend(self, new_tokens: Sequence[int]) -> None:
        if not new_tokens:
            return
        valid = [int(t) for t in new_tokens if t >= 0]
        if not valid:
            return
        prev_len = len(self.tokens)
        self.tokens.extend(valid)
        if len(self.tokens) > self.max_history + (self.max_history >> 2):
            # Periodic compaction: retain the most recent max_history tokens and rebuild index.
            self.tokens = self.tokens[-self.max_history:]
            self.index.clear()
            self._index_range(3, len(self.tokens))
        else:
            self._index_range(prev_len, len(self.tokens))

    def match_continuation(
        self,
        min_ngram: int,
        max_ngram: int,
        min_future: int,
        max_future: int,
    ) -> list[int] | None:
        """Return up to ``max_future`` tokens following the best exact suffix match.

        Prefers the longest match length in ``[min_ngram, max_ngram]`` and breaks
        ties by choosing the most recent occurrence in ``self.tokens``.
        """
        toks = self.tokens
        n = len(toks)
        if n < min_ngram + min_future:
            return None
        last_pos = n - 1
        key = (toks[last_pos - 3], toks[last_pos - 2], toks[last_pos - 1], toks[last_pos])
        postings = self.index.get(key)
        if not postings:
            return None

        best_len = 0
        best_end = -1
        max_end_allowed = n - 1 - min_future
        # Iterate postings from most recent to oldest so ties keep the newest match.
        for cand_end in reversed(postings):
            if cand_end >= last_pos or cand_end > max_end_allowed:
                continue
            # All 4 trailing tokens (offsets 0..3) already matched via the 4-gram key.
            max_possible = min(max_ngram, cand_end + 1, n)
            if max_possible <= best_len:
                continue
            mlen = 4
            while mlen < max_possible and toks[cand_end - mlen] == toks[last_pos - mlen]:
                mlen += 1
            if mlen > best_len:
                best_len = mlen
                best_end = cand_end
                if best_len == max_ngram:
                    break

        if best_len < min_ngram or best_end < 0:
            return None
        start = best_end + 1
        stop = min(n, start + max_future)
        if stop - start < min_future:
            return None
        return toks[start:stop]


class SuffixDraftCache:
    """Thread-safe exact suffix drafter shared between main runner and async output thread."""

    def __init__(
        self,
        min_ngram: int = 4,
        max_ngram: int = 16,
        max_history: int = 32768,
        max_postings: int = 8,
    ) -> None:
        assert 4 <= min_ngram <= max_ngram
        self.min_ngram = min_ngram
        self.max_ngram = max_ngram
        self.max_history = max_history
        self.max_postings = max_postings
        self._lock = threading.Lock()
        self._states: dict[str, _ReqSuffixState] = {}
        self._last_confirmed_step_id: int = 0

    @property
    def last_confirmed_step_id(self) -> int:
        with self._lock:
            return self._last_confirmed_step_id

    def clear(self) -> None:
        with self._lock:
            self._states.clear()
            self._last_confirmed_step_id = 0

    def add_request(self, req_id: str, token_ids: Sequence[int]) -> None:
        state = _ReqSuffixState(
            token_ids,
            max_history=self.max_history,
            max_postings=self.max_postings,
        )
        with self._lock:
            self._states[req_id] = state

    def drop_requests(self, req_ids: Iterable[str]) -> None:
        with self._lock:
            for req_id in req_ids:
                self._states.pop(req_id, None)

    def confirm_step(
        self,
        step_id: int,
        req_rows: Sequence[tuple[str, int]],
        valid_rows: Sequence[Sequence[int]],
    ) -> bool:
        """Idempotently append confirmed sampled tokens for ``step_id``."""
        with self._lock:
            if step_id <= self._last_confirmed_step_id:
                return False
            self._last_confirmed_step_id = step_id
            states = self._states
            for req_id, row in req_rows:
                state = states.get(req_id)
                if state is not None and 0 <= row < len(valid_rows):
                    toks = valid_rows[row]
                    if toks:
                        state.extend(toks)
            return True

    def match_exact_sync(
        self,
        req_ids: Sequence[str],
        num_spec: int,
    ) -> tuple[bool, list[list[int]], list[bool]]:
        """Match exact next ``num_spec`` draft tokens when CPU history is up to date."""
        any_hit = False
        cand_rows: list[list[int]] = []
        hit_mask: list[bool] = []
        with self._lock:
            states = self._states
            for req_id in req_ids:
                state = states.get(req_id)
                cont = (
                    state.match_continuation(self.min_ngram, self.max_ngram, num_spec, num_spec)
                    if state is not None
                    else None
                )
                if cont is not None and len(cont) == num_spec:
                    any_hit = True
                    cand_rows.append(cont)
                    hit_mask.append(True)
                else:
                    cand_rows.append([0] * num_spec)
                    hit_mask.append(False)
        return any_hit, cand_rows, hit_mask

    def match_async_window(
        self,
        req_ids: Sequence[str],
        num_spec: int,
    ) -> tuple[bool, list[list[int]], list[list[list[int]]], list[bool]]:
        """Build on-device verification windows for 1-step-lagged async speculative decoding.

        For each request whose confirmed history (through step ``t - 1``) has an
        exact suffix match with continuation ``C`` of length ``>= num_spec + 1``:
        - ``cand_verify[i, m] = C[m]`` if ``m + 1 + num_spec <= len(C)`` else ``-2``
          (invalid sentinel so ``n_valid == m + 1`` fails verification safely when
          fewer than ``num_spec`` continuation tokens remain past ``C[m]``).
        - ``cand_next[i, m, :] = C[m + 1 : m + 1 + num_spec]`` for each valid ``m``.
        """
        width = num_spec + 1
        max_future = 2 * num_spec + 1
        min_future = num_spec + 1
        any_hit = False
        cand_verify: list[list[int]] = []
        cand_next: list[list[list[int]]] = []
        hit_mask: list[bool] = []
        zero_next = [[0] * num_spec for _ in range(width)]
        invalid_verify = [_INVALID_VERIFY_TOKEN] * width

        with self._lock:
            states = self._states
            for req_id in req_ids:
                state = states.get(req_id)
                cont = (
                    state.match_continuation(self.min_ngram, self.max_ngram, min_future, max_future)
                    if state is not None
                    else None
                )
                if cont is None:
                    cand_verify.append(invalid_verify)
                    cand_next.append(zero_next)
                    hit_mask.append(False)
                    continue

                any_hit = True
                clen = len(cont)
                v_row: list[int] = []
                n_rows: list[list[int]] = []
                for m in range(width):
                    if m + 1 + num_spec <= clen:
                        v_row.append(cont[m])
                        n_rows.append(cont[m + 1 : m + 1 + num_spec])
                    else:
                        v_row.append(_INVALID_VERIFY_TOKEN)
                        n_rows.append([0] * num_spec)
                cand_verify.append(v_row)
                cand_next.append(n_rows)
                hit_mask.append(True)

        return any_hit, cand_verify, cand_next, hit_mask


def apply_sync_suffix_override(
    draft_token_ids: torch.Tensor,
    cand_rows: list[list[int]],
    hit_mask: list[bool],
) -> torch.Tensor:
    """Override MTP draft tokens on device for sync-mode suffix matches."""
    device = draft_token_ids.device
    cand_dev = async_h2d_copy(cand_rows, dtype=draft_token_ids.dtype, device=device)
    mask_dev = async_h2d_copy(hit_mask, dtype=torch.bool, device=device).view(-1, 1)
    return torch.where(mask_dev, cand_dev, draft_token_ids)


def _async_suffix_override_core(
    draft_token_ids: torch.Tensor,
    sampled: torch.Tensor,
    cand_verify_dev: torch.Tensor,
    cand_next_dev: torch.Tensor,
    hit_mask_dev: torch.Tensor,
    placeholder_token_id: int,
) -> torch.Tensor:
    width = cand_verify_dev.shape[1]
    num_spec = draft_token_ids.shape[1]
    device = draft_token_ids.device
    n_valid = (sampled != placeholder_token_id).to(torch.int32).sum(dim=1)
    pos = torch.arange(width, dtype=torch.int32, device=device).view(1, -1)
    active = pos < n_valid.view(-1, 1)
    eq = (sampled == cand_verify_dev) | (~active)
    matched = hit_mask_dev & (n_valid >= 1) & (eq.to(torch.int32).sum(dim=1) == width)
    m_idx = (n_valid - 1).clamp(min=0, max=num_spec)
    oh = (pos == m_idx.view(-1, 1)).to(torch.int32).unsqueeze(-1)
    suffix_drafts = (cand_next_dev * oh).sum(dim=1).to(draft_token_ids.dtype)
    return torch.where(matched.view(-1, 1), suffix_drafts, draft_token_ids)


def apply_async_suffix_override(
    draft_token_ids: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    cand_verify: list[list[int]],
    cand_next: list[list[list[int]]],
    hit_mask: list[bool],
    placeholder_token_id: int = -1,
) -> torch.Tensor:
    """Verify in-flight step ``t`` tokens on-device and override matched MTP drafts.

    Requires zero HPU->CPU synchronization: verifies every valid sampled token
    ``sampled_token_ids[b, :n_valid[b]]`` against ``cand_verify[b, :n_valid[b]]``
    and replaces ``draft_token_ids[b]`` with ``cand_next[b, n_valid[b] - 1]``
    iff every verified token matched exactly.
    """
    device = draft_token_ids.device
    num_decodes, num_spec = draft_token_ids.shape
    width = num_spec + 1
    sampled = sampled_token_ids[:num_decodes, :width].to(torch.int32)

    cand_verify_dev = async_h2d_copy(cand_verify, dtype=torch.int32, device=device)
    cand_next_dev = async_h2d_copy(cand_next, dtype=torch.int32, device=device)
    hit_mask_dev = async_h2d_copy(hit_mask, dtype=torch.bool, device=device)

    return _async_suffix_override_core(
        draft_token_ids,
        sampled,
        cand_verify_dev,
        cand_next_dev,
        hit_mask_dev,
        int(placeholder_token_id),
    )
