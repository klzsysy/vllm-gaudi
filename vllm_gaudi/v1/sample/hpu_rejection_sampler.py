# SPDX-License-Identifier: Apache-2.0

from vllm_gaudi.v1._vendored.sample import rejection_sampler
import torch
import types
from typing import Callable, Optional
from vllm.v1.outputs import LogprobsTensors, SamplerOutput
from vllm_gaudi.v1._vendored.sample.logits_processor.builtin import (
    LogitBiasLogitsProcessor,
    MinTokensLogitsProcessor,
)
from vllm_gaudi.v1._vendored.sample.metadata import SamplingMetadata
from vllm_gaudi.v1._vendored.sample.ops.bad_words import apply_bad_words_with_drafts
from vllm_gaudi.v1._vendored.sample.ops.topk_topp_sampler import apply_top_k_top_p
from vllm_gaudi.v1._vendored.spec_decode.metadata import SpecDecodeMetadata

PLACEHOLDER_TOKEN_ID = rejection_sampler.PLACEHOLDER_TOKEN_ID
# Requests with a temperature below this are greedy, as in vllm.v1.sample.sampler.
# The HPU input batch gives them -1, the upstream one 0 (GREEDY_TEMPERATURE).
_SAMPLING_EPS = 1e-5


def _padded_drafts(draft_token_ids: torch.Tensor, num_draft_tokens: list[int]):
    """[batch_size, max_num_draft_tokens] int32 drafts and [batch_size, 1] draft counts.

    The HPU runner pads every request to the same number of draft rows; the
    rows after a request's own drafts hold arbitrary tokens.
    """
    num_seqs = len(num_draft_tokens)
    # int32 throughout: the ids fit, and Gaudi falls back to the CPU for some
    # int64 ops.
    draft_token_ids = draft_token_ids.view(num_seqs, -1).to(torch.int32)
    num_drafts = torch.tensor(num_draft_tokens, dtype=torch.int32).view(num_seqs, 1).to(draft_token_ids.device,
                                                                                        non_blocking=True)
    return draft_token_ids, num_drafts


def _assemble_output(draft_token_ids: torch.Tensor, kept: torch.Tensor, replacement_token_ids: torch.Tensor,
                     bonus_token_ids: torch.Tensor, num_drafts: torch.Tensor) -> torch.Tensor:
    """Output rows from the per-draft decisions, with static shapes.

    A request keeps its drafts up to the first one that is not kept, then the
    replacement token at that position, or the bonus token after its last
    draft if it keeps all of them.

    Returns:
        [batch_size, max_num_draft_tokens + 1] token ids, PLACEHOLDER_TOKEN_ID
        after each request's last valid token (see RejectionSampler.parse_output).
    """
    num_seqs, max_num_draft_tokens = draft_token_ids.shape
    device = draft_token_ids.device
    bonus_token_ids = bonus_token_ids.view(num_seqs, 1).to(torch.int32)
    positions = torch.arange(max_num_draft_tokens + 1, dtype=torch.int32, device=device).view(1, -1)
    kept = kept & (positions[:, :-1] < num_drafts)
    # Drafts kept before the first rejection.
    num_accepted = torch.cumprod(kept.to(torch.int32), dim=1).sum(dim=1, keepdim=True, dtype=torch.int32)
    token_ids = torch.cat([torch.where(kept, draft_token_ids, replacement_token_ids.to(torch.int32)), bonus_token_ids],
                          dim=1)
    # The bonus token goes right after the request's last draft.
    token_ids = torch.where(positions == num_drafts, bonus_token_ids, token_ids)
    return torch.where(positions <= num_accepted, token_ids, torch.full_like(token_ids, PLACEHOLDER_TOKEN_ID))


def rejection_sample_greedy(
    # [batch_size * max_num_draft_tokens]
    draft_token_ids: torch.Tensor,
    # [batch_size * max_num_draft_tokens]
    target_token_ids: torch.Tensor,
    # [batch_size, 1]
    bonus_token_ids: torch.Tensor,
    # [batch_size]
    num_draft_tokens: list[int],
) -> torch.Tensor:
    """Greedy rejection sampling with static shapes, on the inputs' device.

    A request keeps its drafts up to the first one that differs from the
    target's token there and then the target's token at that position, or the
    bonus token after its last draft if all of them match. The output never
    leaves the device, so speculative decoding needs no host sync here.
    """
    draft_token_ids, num_drafts = _padded_drafts(draft_token_ids, num_draft_tokens)
    target_token_ids = target_token_ids.view(draft_token_ids.shape).to(torch.int32)
    return _assemble_output(draft_token_ids, draft_token_ids == target_token_ids, target_token_ids, bonus_token_ids,
                            num_drafts)


def rejection_sample_random(
    # [batch_size * max_num_draft_tokens]
    draft_token_ids: torch.Tensor,
    # [batch_size * max_num_draft_tokens, vocab_size]
    target_probs: torch.Tensor,
    # [batch_size, 1]
    bonus_token_ids: torch.Tensor,
    # [batch_size]
    num_draft_tokens: list[int],
    # [batch_size] bool
    is_greedy: torch.Tensor,
    # [batch_size, max_num_draft_tokens]
    uniform_probs: torch.Tensor,
    # [batch_size, vocab_size]
    inv_q: torch.Tensor,
) -> torch.Tensor:
    """Rejection sampling for batches with sampled requests, on the inputs' device.

    The drafter proposes its most likely token, so its probability of a draft
    is 1 and a draft is kept with the target's probability of it: when the
    uniform sample is at most that. The first rejected draft is replaced by a
    token from the target's distribution without the draft, chosen as the
    largest probability * inv_q, where inv_q holds reciprocals of exponential
    samples, one row per request (as upstream's recovered tokens). Rows of
    greedy requests keep the greedy rule.
    """
    draft_token_ids, num_drafts = _padded_drafts(draft_token_ids, num_draft_tokens)
    num_seqs, max_num_draft_tokens = draft_token_ids.shape
    target_probs = target_probs.view(num_seqs, max_num_draft_tokens, -1)
    target_token_ids = target_probs.argmax(dim=-1).to(torch.int32)

    draft_index = draft_token_ids.clamp(min=0).to(torch.int64).unsqueeze(-1)
    draft_probs = target_probs.gather(2, draft_index).squeeze(-1)
    # Negative ids mark drafts to reject, as upstream.
    accepted = (draft_probs >= uniform_probs.view(num_seqs, -1)) & (draft_token_ids >= 0)
    vocab_ids = torch.arange(target_probs.shape[-1], dtype=torch.int32, device=target_probs.device).view(1, 1, -1)
    scores = torch.where(vocab_ids == draft_token_ids.unsqueeze(-1), 0.0, target_probs * inv_q.unsqueeze(1))
    recovered_token_ids = scores.argmax(dim=-1).to(torch.int32)

    is_greedy = is_greedy.view(num_seqs, 1)
    kept = torch.where(is_greedy, draft_token_ids == target_token_ids, accepted)
    replacement_token_ids = torch.where(is_greedy, target_token_ids, recovered_token_ids)
    return _assemble_output(draft_token_ids, kept, replacement_token_ids, bonus_token_ids, num_drafts)


def _random_inputs(num_draft_tokens: list[int], max_num_draft_tokens: int, vocab_size: int,
                   generators: dict[int, torch.Generator], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniform samples for the drafts and inv_q for the recovered tokens.

    Drawn as upstream does: for every request, then again from the generator
    of each seeded request that has drafts (requests without drafts draw
    nothing from it, for reproducibility). float32 instead of upstream's
    float64, which Gaudi lacks. Uniform samples are kept above 0: one of 0
    would keep a draft the target gives probability 0.

    The exponential samples behind inv_q are -log of uniform ones. Gaudi's
    exponential_() draws samples that are correlated across a row, which
    skews the recovered tokens towards the most likely one.
    """
    num_seqs = len(num_draft_tokens)
    uniform_probs = torch.rand((num_seqs, max_num_draft_tokens), dtype=torch.float32, device=device)
    q = torch.rand((num_seqs, vocab_size), dtype=torch.float32, device=device)
    for i, generator in generators.items():
        if num_draft_tokens[i] > 0:
            uniform_probs[i, :num_draft_tokens[i]].uniform_(generator=generator)
            q[i].uniform_(generator=generator)
    tiny = torch.finfo(torch.float32).tiny
    # A uniform sample below 1 gives a positive, finite exponential one.
    return uniform_probs.clamp_(min=tiny), q.clamp_(min=tiny).log_().neg_().reciprocal_()


def rejection_sample(
    # [num_tokens]
    draft_token_ids: torch.Tensor,
    # [batch_size]
    num_draft_tokens: list[int],
    max_spec_len: int,
    # [batch_size]
    cu_num_draft_tokens: torch.Tensor,
    # [num_tokens, vocab_size]
    draft_probs: Optional[torch.Tensor],
    # [num_tokens, vocab_size]
    target_logits: torch.Tensor,
    # [batch_size, 1]
    bonus_token_ids: torch.Tensor,
    sampling_metadata: SamplingMetadata,
    synthetic_mode: bool = False,
    synthetic_conditional_rates: Optional[torch.Tensor] = None,
    use_fp64_gumbel: bool = False,
    fly_window_size: Optional[int] = None,
    fly_entropy_threshold: Optional[float] = None,
    fly_entropy_top_k: int = 3,
) -> torch.Tensor:
    # NOTE: `use_fp64_gumbel` is accepted for signature parity; Gaudi samples
    # in float32 (see _random_inputs). The FLy deferred-verification knobs are
    # likewise accepted for parity; FLy itself is not supported on HPU.
    assert fly_window_size is None, "FLy speculative decoding is not supported on HPU."
    assert draft_probs is None, "HPU speculative decoding proposes drafts without probabilities."
    assert not synthetic_mode, "Synthetic acceptance rates are not supported on HPU."
    if sampling_metadata.all_greedy:
        return rejection_sample_greedy(draft_token_ids, target_logits.argmax(dim=-1), bonus_token_ids, num_draft_tokens)

    num_seqs = len(num_draft_tokens)
    assert sampling_metadata.temperature.shape[0] == num_seqs, \
        "Sampling metadata needs one row per request in the decode batch."
    target_probs = target_logits.softmax(dim=-1, dtype=torch.float32)
    uniform_probs, inv_q = _random_inputs(num_draft_tokens,
                                          draft_token_ids.numel() // num_seqs, target_probs.shape[-1],
                                          sampling_metadata.generators, target_probs.device)
    return rejection_sample_random(draft_token_ids, target_probs, bonus_token_ids, num_draft_tokens,
                                   sampling_metadata.temperature < _SAMPLING_EPS, uniform_probs, inv_q)


def _draft_row_histories(output_token_ids: list[list[int]], spec_token_ids: Optional[list[list[int]]],
                         rows_per_request: int) -> list[list[int]]:
    """The output token history of every draft row, request by request.

    Row j of a request verifies its draft j, so it sees the request's outputs
    followed by its drafts before j. Rows after a request's own drafts are
    padding and get all of them.
    """
    histories = []
    for i, outputs in enumerate(output_token_ids):
        histories.append(outputs)
        drafts = spec_token_ids[i] if spec_token_ids else []
        histories.extend([*outputs, *drafts[:j]] for j in range(1, rows_per_request))
    return histories


def apply_logits_processors(
    self: rejection_sampler.RejectionSampler,
    # [batch_size * max_num_draft_tokens, vocab_size]
    logits: torch.Tensor,
    sampling_metadata: SamplingMetadata,
    metadata: SpecDecodeMetadata,
) -> torch.Tensor:
    """Penalties, allowed token ids, bad words, min tokens and the thinking budget for the draft rows.

    Upstream's RejectionSampler.apply_logits_processors, for the HPU layout:
    every request has max_num_draft_tokens rows, so the shapes stay static, and
    the rows after its own drafts are padding. Upstream expects one row per
    draft instead, sum(num_draft_tokens) in all, so a request with fewer drafts
    (any padded one) shifted the rows of the next ones, and penalties failed on
    the shape mismatch. Here request i owns rows i * max_num_draft_tokens on.
    """
    num_seqs = len(metadata.num_draft_tokens)
    rows_per_request = logits.shape[0] // num_seqs
    assert logits.shape[0] == rows_per_request * num_seqs, \
        "Speculative decoding needs max_num_draft_tokens rows per request."
    rows_per_seq = [rows_per_request] * num_seqs
    has_penalties = not sampling_metadata.no_penalties
    bad_words_token_ids = sampling_metadata.bad_words_token_ids
    output_token_ids = sampling_metadata.output_token_ids
    if has_penalties or bad_words_token_ids:
        output_token_ids = _draft_row_histories(output_token_ids, sampling_metadata.spec_token_ids, rows_per_request)

    if has_penalties or sampling_metadata.allowed_token_ids_mask is not None:
        repeat_indices = torch.arange(num_seqs, device=logits.device).repeat_interleave(rows_per_request)
        if has_penalties:
            logits = self.apply_penalties(logits, sampling_metadata, metadata, repeat_indices, output_token_ids)
        if sampling_metadata.allowed_token_ids_mask is not None:
            logits.masked_fill_(sampling_metadata.allowed_token_ids_mask[repeat_indices], float("-inf"))

    if bad_words_token_ids:
        apply_bad_words_with_drafts(logits, bad_words_token_ids, output_token_ids, rows_per_seq)

    for processor in sampling_metadata.logitsprocs.non_argmax_invariant:
        # Wrapped by the input batch to map its batch rows to this call's rows.
        if isinstance(getattr(processor, "processor", processor), MinTokensLogitsProcessor):
            logits = processor.apply_with_spec_decode(logits, rows_per_seq)

    holder = sampling_metadata.thinking_budget_state_holder
    if holder is not None and holder.has_tracked_requests():
        # The holder reads only the length of each layout row: its first logits row is the sum before it. Its
        # state was updated by the bonus token's sampler call, and has the real drafts.
        layout = [[PLACEHOLDER_TOKEN_ID] * rows_per_request] * num_seqs
        logits = holder.apply_to_logits(logits, predict_bonus_token=False, spec_token_ids=layout)
    return logits


def _get_logprobs_tensors(
    self: rejection_sampler.RejectionSampler,
    max_num_logprobs: int,
    metadata: SpecDecodeMetadata,
    # [batch_size * (max_num_draft_tokens + 1), vocab_size]
    logits: torch.Tensor,
    target_logits: torch.Tensor,
    bonus_logits: torch.Tensor,
    # [batch_size, max_num_draft_tokens + 1]
    sampled_token_ids: torch.Tensor,
) -> LogprobsTensors:
    """Logprobs of every output position, one row per position.

    Upstream's RejectionSampler._get_logprobs_tensors for the HPU layout, where
    request i's logits rows start at i * (max_num_draft_tokens + 1). Upstream
    starts them after the rows of the requests before it, which is the same
    only while all of those have max_num_draft_tokens drafts. Rows at rejected
    positions get token 0; parse_output and the runner drop them.
    """
    num_seqs, width = sampled_token_ids.shape
    assert logits.shape[0] == num_seqs * width, "Speculative decoding needs max_num_draft_tokens + 1 rows per request."
    final_logits = torch.zeros_like(logits, dtype=torch.float32)
    final_logits[metadata.target_logits_indices] = target_logits.to(torch.float32)
    final_logits[metadata.bonus_logits_indices] = bonus_logits.to(torch.float32)
    token_ids = sampled_token_ids.flatten().to(torch.int64)
    token_ids = torch.where(token_ids == PLACEHOLDER_TOKEN_ID, 0, token_ids)
    logprobs = final_logits if self.is_logits_logprobs_mode else self.sampler.compute_logprobs(final_logits)
    return self.sampler.gather_logprobs(logprobs, max_num_logprobs, token_ids)


def apply_sampling_constraints(
    # [num_tokens, vocab_size]
    logits: torch.Tensor,
    # [batch_size]
    cu_num_draft_tokens: torch.Tensor,
    sampling_metadata: SamplingMetadata,
) -> torch.Tensor:
    """Temperature, top-k and top-p for the target's logits at the draft rows.

    As upstream, but without its Triton kernel: the HPU runner gives every
    request the same number of rows, so per-request values expand with
    repeat_interleave. Greedy rows are divided by 1.
    """
    if sampling_metadata.all_greedy:
        return logits
    temperature = sampling_metadata.temperature
    rows_per_request = logits.shape[0] // temperature.shape[0]
    assert logits.shape[0] == rows_per_request * temperature.shape[0], \
        "Sampling metadata needs one row per request in the decode batch."
    temperature = torch.where(temperature < _SAMPLING_EPS, 1.0, temperature)
    logits.div_(temperature.repeat_interleave(rows_per_request).unsqueeze(-1))
    top_k = None if sampling_metadata.top_k is None else sampling_metadata.top_k.repeat_interleave(rows_per_request)
    top_p = None if sampling_metadata.top_p is None else sampling_metadata.top_p.repeat_interleave(rows_per_request)
    return apply_top_k_top_p(logits, top_k, top_p)


def _greedy_rejection_sample_fused(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_drafts: torch.Tensor,
) -> torch.Tensor:
    """Single-graph greedy rejection sampling directly on model logits.

    Avoids BF16->FP32 cast, full-vocab clone, separate bonus/target gathers,
    and eager per-op launches on HPU.
    """
    all_tokens = logits.argmax(dim=-1).to(torch.int32)
    num_seqs = bonus_logits_indices.shape[0]
    bonus_token_ids = all_tokens.index_select(0, bonus_logits_indices.long()).view(num_seqs, 1)
    target_token_ids = all_tokens.index_select(0, target_logits_indices.clamp_min(0).long()).view(num_seqs, -1)
    draft_ids = draft_token_ids.view(num_seqs, -1).to(torch.int32)
    return _assemble_output(draft_ids, draft_ids == target_token_ids, target_token_ids, bonus_token_ids, num_drafts)


def _random_rejection_sample_topk_fused(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_drafts: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    k_cap: int,
    has_top_p: bool,
    use_tpc_topk: bool = False,
) -> torch.Tensor:
    """Single-graph non-greedy rejection sampling when all random rows have top_k <= k_cap.

    Replaces TWO full-vocabulary (248K) sorts + eager full-vocab softmax + eager
    248K RNG + eager 248K recovery argmax with ONE fused ``topk(k=k_cap)`` (or
    24-core Gaudi2 TPC-C ``vocab_topk_bf16`` directly on raw logits without
    ``index_select`` copy) followed by exact temperature / top-k / top-p /
    rejection sampling purely in the ``k_cap``-element subspace (64 or 256).
    """
    device = logits.device
    num_seqs = bonus_logits_indices.shape[0]
    k_drafts = target_logits_indices.shape[0] // num_seqs
    if use_tpc_topk:
        from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

        all_row_indices_i32 = torch.cat(
            [bonus_logits_indices.to(torch.int32), target_logits_indices.clamp_min(0).to(torch.int32)],
            dim=0,
        )
        unsorted_vals, unsorted_idx = qtpc.vocab_topk_bf16(logits, all_row_indices_i32, k_cap)
        top_vals, sort_ord = torch.sort(unsorted_vals, dim=-1, descending=True)
        top_idx_i32 = unsorted_idx.gather(-1, sort_ord)
    else:
        all_row_indices = torch.cat(
            [bonus_logits_indices.long(), target_logits_indices.clamp_min(0).long()],
            dim=0,
        )
        rows = logits.index_select(0, all_row_indices)  # [BS * (1 + K), V]
        top_vals, top_idx = torch.topk(rows, k=k_cap, dim=-1, largest=True, sorted=True)
        top_vals = top_vals.to(torch.float32)
        top_idx_i32 = top_idx.to(torch.int32)

    is_greedy_seq = temperature < _SAMPLING_EPS
    safe_temp = torch.where(is_greedy_seq, torch.ones_like(temperature), temperature).to(torch.float32)
    temp_rows = torch.cat([safe_temp, safe_temp.repeat_interleave(k_drafts)], dim=0)
    top_vals = top_vals / temp_rows.unsqueeze(-1)

    # Exact per-row top-k mask (preserving ties at the k-th value as upstream).
    k_seq = torch.where(is_greedy_seq, torch.ones_like(top_k), top_k).clamp(1, k_cap).to(torch.long)
    k_rows = torch.cat([k_seq, k_seq.repeat_interleave(k_drafts)], dim=0)
    kth_vals = top_vals.gather(1, (k_rows - 1).unsqueeze(-1))
    top_vals = top_vals.masked_fill(top_vals < kth_vals, -float("inf"))

    # Exact per-row top-p mask on already-sorted descending top_vals:
    # upstream masks ascending cumsum_asc <= 1 - p (keeping largest), which is
    # identical to masking descending exclusive cumsum >= p (keeping index 0).
    if has_top_p:
        p_seq = torch.where(is_greedy_seq, torch.ones_like(top_p), top_p).to(torch.float32)
        p_rows = torch.cat([p_seq, p_seq.repeat_interleave(k_drafts)], dim=0).unsqueeze(-1)
        probs_desc = top_vals.softmax(dim=-1)
        cum_incl = torch.cumsum(probs_desc, dim=-1)
        cum_excl = cum_incl - probs_desc
        top_p_mask = (cum_excl >= p_rows) & (p_rows < 1.0)
        col_pos = torch.arange(k_cap, device=device).view(1, k_cap)
        top_p_mask = top_p_mask & (col_pos > 0)
        top_vals = top_vals.masked_fill(top_p_mask, -float("inf"))

    probs = top_vals.softmax(dim=-1)
    bonus_probs = probs[:num_seqs]                                      # [BS, k_cap]
    bonus_idx = top_idx_i32[:num_seqs]                                  # [BS, k_cap] int32
    target_probs = probs[num_seqs:].view(num_seqs, k_drafts, k_cap)     # [BS, K, k_cap]
    target_idx_i32 = top_idx_i32[num_seqs:].view(num_seqs, k_drafts, k_cap)  # [BS, K, k_cap] int32

    tiny = torch.finfo(torch.float32).tiny
    is_greedy = is_greedy_seq.view(num_seqs, 1)

    # Bonus token sampling (exponential noise via -log(U) as in _random_inputs).
    u_bonus = torch.rand((num_seqs, k_cap), dtype=torch.float32, device=device).clamp(min=tiny)
    inv_q_bonus = u_bonus.log().neg().reciprocal()
    bonus_rand_local = (bonus_probs * inv_q_bonus).argmax(dim=-1, keepdim=True)
    bonus_rand = bonus_idx.gather(-1, bonus_rand_local)
    bonus_greedy = bonus_idx[:, :1]
    bonus_token_ids = torch.where(is_greedy, bonus_greedy, bonus_rand)

    # Draft verification & exact residual recovery in the k_cap subspace.
    draft_ids = draft_token_ids.view(num_seqs, k_drafts).to(torch.int32)
    matches = target_idx_i32 == draft_ids.unsqueeze(-1)                 # [BS, K, k_cap]
    draft_probs = (target_probs * matches.to(torch.float32)).sum(dim=-1)
    u_acc = torch.rand((num_seqs, k_drafts), dtype=torch.float32, device=device).clamp(min=tiny)
    accepted = (draft_probs >= u_acc) & (draft_ids >= 0)

    u_rec = torch.rand((num_seqs, 1, k_cap), dtype=torch.float32, device=device).clamp(min=tiny)
    inv_q_rec = u_rec.log().neg().reciprocal()
    rec_scores = torch.where(matches, torch.zeros((), dtype=torch.float32, device=device), target_probs * inv_q_rec)
    rec_local = rec_scores.argmax(dim=-1, keepdim=True)
    recovered_ids = target_idx_i32.gather(-1, rec_local).squeeze(-1)

    target_greedy = target_idx_i32[:, :, 0]
    kept = torch.where(is_greedy, draft_ids == target_greedy, accepted)
    replacement_ids = torch.where(is_greedy, target_greedy, recovered_ids)
    return _assemble_output(draft_ids, kept, replacement_ids, bonus_token_ids, num_drafts)


_compile_fn_ref: Optional[Callable[[Callable], Callable]] = None
_compiled_greedy_cache: dict[tuple, Callable] = {}
_compiled_random_topk_cache: dict[tuple, Callable] = {}
_num_drafts_tensor_cache: dict[tuple[str, tuple[int, ...]], torch.Tensor] = {}


def _clone_fn_with_unique_code(fn: Callable, unique_name: str) -> Callable:
    """Clone ``fn`` with a distinct ``PyCodeObject`` so TorchDynamo tracks its
    ``recompile_limit`` independently per bucket key instead of sharing the
    same bytecode ``co_extra`` slot across closures."""
    new_code = fn.__code__.replace(co_name=unique_name)
    return types.FunctionType(
        new_code,
        fn.__globals__,
        name=unique_name,
        argdefs=fn.__defaults__,
        closure=fn.__closure__,
    )


def _get_compiled_greedy_fn(logits: torch.Tensor, num_seqs: int, target_len: int) -> Callable:
    """Return a per-shape compiled greedy rejection sampler (avoids Dynamo recompile_limit=8)."""
    if _compile_fn_ref is None:
        return _greedy_rejection_sample_fused
    key = (int(logits.shape[0]), int(logits.shape[1]), str(logits.dtype), num_seqs, target_len)
    fn = _compiled_greedy_cache.get(key)
    if fn is None:
        def _impl(l, bi, ti, di, nd):
            return _greedy_rejection_sample_fused(l, bi, ti, di, nd)
        unique_impl = _clone_fn_with_unique_code(
            _impl, f"_hpu_greedy_rej_b{num_seqs}_r{int(logits.shape[0])}_t{target_len}"
        )
        fn = _compile_fn_ref(unique_impl)
        _compiled_greedy_cache[key] = fn
    return fn


def _get_compiled_random_topk_fn(
    logits: torch.Tensor,
    num_seqs: int,
    target_len: int,
    k_cap: int,
    has_top_p: bool,
    use_tpc_topk: bool,
) -> Callable:
    """Return a per-shape compiled non-greedy Top-K rejection sampler (avoids Dynamo recompile_limit=8)."""
    if _compile_fn_ref is None:
        return lambda l, bi, ti, di, nd, t, tk, tp: _random_rejection_sample_topk_fused(
            l, bi, ti, di, nd, t, tk, tp, k_cap, has_top_p, use_tpc_topk
        )
    key = (
        int(logits.shape[0]),
        int(logits.shape[1]),
        str(logits.dtype),
        num_seqs,
        target_len,
        k_cap,
        has_top_p,
        use_tpc_topk,
    )
    fn = _compiled_random_topk_cache.get(key)
    if fn is None:
        def _impl(l, bi, ti, di, nd, t, tk, tp):
            return _random_rejection_sample_topk_fused(
                l, bi, ti, di, nd, t, tk, tp, k_cap, has_top_p, use_tpc_topk
            )
        unique_impl = _clone_fn_with_unique_code(
            _impl,
            f"_hpu_rand_rej_b{num_seqs}_r{int(logits.shape[0])}_k{k_cap}_p{int(has_top_p)}_t{int(use_tpc_topk)}",
        )
        fn = _compile_fn_ref(unique_impl)
        _compiled_random_topk_cache[key] = fn
    return fn


def _get_num_drafts_tensor(num_draft_tokens: list[int], device: torch.device) -> torch.Tensor:
    key = (str(device), tuple(int(x) for x in num_draft_tokens))
    cached = _num_drafts_tensor_cache.get(key)
    if cached is not None:
        return cached
    t = torch.tensor(num_draft_tokens, dtype=torch.int32).view(len(num_draft_tokens), 1).to(device, non_blocking=True)
    if len(_num_drafts_tensor_cache) < 64:
        _num_drafts_tensor_cache[key] = t
    return t


_orig_rejection_sampler_forward = rejection_sampler.RejectionSampler.forward


def has_active_non_argmax_logitsprocs(logitsprocs) -> bool:
    """Return True if any non-argmax-invariant logits processor has active per-request state."""
    for proc in getattr(logitsprocs, "non_argmax_invariant", ()):
        raw = getattr(proc, "processor", proc)
        if isinstance(raw, MinTokensLogitsProcessor):
            if getattr(raw, "min_toks", None):
                return True
        elif isinstance(raw, LogitBiasLogitsProcessor):
            if getattr(raw, "biases", None):
                return True
        else:
            return True
    return False


def _hpu_rejection_sampler_forward(
    self: rejection_sampler.RejectionSampler,
    metadata: SpecDecodeMetadata,
    draft_probs: Optional[torch.Tensor],
    logits: torch.Tensor,
    sampling_metadata: SamplingMetadata,
) -> SamplerOutput:
    common_fast = (
        draft_probs is None
        and not self.use_fly
        and not self.synthetic_mode
        and sampling_metadata.no_penalties
        and not sampling_metadata.bad_words_token_ids
        and sampling_metadata.allowed_token_ids_mask is None
        and sampling_metadata.max_num_logprobs is None
        and not has_active_non_argmax_logitsprocs(sampling_metadata.logitsprocs)
        and (
            sampling_metadata.thinking_budget_state_holder is None
            or not sampling_metadata.thinking_budget_state_holder.has_tracked_requests()
        )
    )
    if common_fast and sampling_metadata.all_greedy:
        num_drafts = _get_num_drafts_tensor(metadata.num_draft_tokens, logits.device)
        greedy_fn = _get_compiled_greedy_fn(
            logits, int(metadata.bonus_logits_indices.shape[0]), int(metadata.target_logits_indices.shape[0])
        )
        output_token_ids = greedy_fn(
            logits,
            metadata.bonus_logits_indices,
            metadata.target_logits_indices,
            metadata.draft_token_ids,
            num_drafts,
        )
        return SamplerOutput(sampled_token_ids=output_token_ids, logprobs_tensors=None)
    max_top_k_cpu = getattr(sampling_metadata, "max_top_k_cpu", None)
    if (
        common_fast
        and not sampling_metadata.all_greedy
        and sampling_metadata.temperature is not None
        and sampling_metadata.top_k is not None
        and not sampling_metadata.generators
        and max_top_k_cpu is not None
        and 1 <= max_top_k_cpu <= 256
        and logits.shape[-1] >= 256
        and metadata.target_logits_indices.shape[0] > 0
        and sampling_metadata.temperature.shape[0] == metadata.bonus_logits_indices.shape[0]
        and (metadata.target_logits_indices.shape[0] % metadata.bonus_logits_indices.shape[0]) == 0
    ):
        import os

        from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

        k_cap = 64 if max_top_k_cpu <= 64 else 256
        num_drafts = _get_num_drafts_tensor(metadata.num_draft_tokens, logits.device)
        has_top_p = sampling_metadata.top_p is not None
        top_p_t = sampling_metadata.top_p if has_top_p else sampling_metadata.temperature
        use_tpc_topk = (
            logits.device.type == "hpu"
            and logits.dtype == torch.bfloat16
            and logits.ndim == 2
            and (logits.shape[-1] % 128) == 0
            and logits.shape[-1] <= 524288
            and qtpc.available
            and os.environ.get("VLLM_QWEN4_DISABLE_TPC_SAMPLER", "0") != "1"
        )
        rand_fn = _get_compiled_random_topk_fn(
            logits,
            int(metadata.bonus_logits_indices.shape[0]),
            int(metadata.target_logits_indices.shape[0]),
            k_cap,
            has_top_p,
            use_tpc_topk,
        )
        output_token_ids = rand_fn(
            logits,
            metadata.bonus_logits_indices,
            metadata.target_logits_indices,
            metadata.draft_token_ids,
            num_drafts,
            sampling_metadata.temperature,
            sampling_metadata.top_k,
            top_p_t,
        )
        return SamplerOutput(sampled_token_ids=output_token_ids, logprobs_tensors=None)
    return _orig_rejection_sampler_forward(self, metadata, draft_probs, logits, sampling_metadata)


def compile_sampling_constraints(compile_fn: Callable[[Callable], Callable]) -> None:
    """Compile the draft rows' sampling constraints, as the runner compiles its sampler.

    RejectionSampler.forward calls the module-level function, so the
    compiled one replaces it there. Eager, its full-vocabulary top-p sort
    costs about as much as the sampler's own one, again for every step.
    """
    global _compile_fn_ref
    rejection_sampler.apply_sampling_constraints = compile_fn(apply_sampling_constraints)
    _compile_fn_ref = compile_fn
    _compiled_greedy_cache.clear()
    _compiled_random_topk_cache.clear()


def warmup_sampling_constraints(logits: torch.Tensor, sampling_metadata: SamplingMetadata) -> None:
    """Run the draft rows' sampling constraints once for this batch and configuration.

    logits is [batch_size * max_num_draft_tokens, vocab_size] float32, as
    RejectionSampler.forward passes them.
    """
    num_seqs = sampling_metadata.temperature.shape[0] if sampling_metadata.temperature is not None else 1
    rejection_sampler.apply_sampling_constraints(logits, torch.zeros(num_seqs, dtype=torch.int32, device=logits.device),
                                                 sampling_metadata)


rejection_sampler.rejection_sample = rejection_sample
rejection_sampler.apply_sampling_constraints = apply_sampling_constraints
rejection_sampler.RejectionSampler.forward = _hpu_rejection_sampler_forward
rejection_sampler.RejectionSampler.apply_logits_processors = apply_logits_processors
rejection_sampler.RejectionSampler._get_logprobs_tensors = _get_logprobs_tensors
