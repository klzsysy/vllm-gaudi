# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch gathered-expert MoE combine for silu + FP8-per-channel weights.

Replaces the Habana ``mixture_of_experts`` combine (a fixed per-layer launch
pipeline) with a leaner active-expert gather + GEMM + weighted-reduce path,
mirroring ``vllm_gaudi.ops.hpu_fused_moe._gather_swigluoai_moe`` but for a silu
gated activation and the FP8 per-channel weight layout
(``extension/ops.py:fp8_channel_moe_prepare_weights``).

Only ``g = min(E_local, tokens * K)`` distinct routed experts are read from HBM
and computed (<= 8 at BS=1 for K=8), instead of the Habana op's fixed stage
pipeline. The gathered count is static (no ``torch.nonzero``/host branch), so the
path captures cleanly into a compiled HPU graph.

The UP/GATE projection runs in native FP8 via ``torch.ops.hpu.fp8_gemm_v2``
(fp32 internal accumulation): ``x`` is shared across all routed experts, so the G
per-expert GEMMs collapse into ONE wide fp8 GEMM over concatenated expert weights
``[T,H] x [H, G*2I] -> [T, G*2I]`` (expert ``g`` at columns
``[g*2I:(g+1)*2I]`` via ``permute(2,0,1)``), and the gathered ``w13`` weights are
NEVER dequantized to fp32.

The DOWN projection keeps ``act`` high-precision (fp32): ``act`` is the silu
output with a wide dynamic range, so fp8-quantizing it would lose ~2-6% precision
(3 mantissa bits) and blow the 2-ULP bar. HPU's fp8 GEMM ops accept only fp8
activations, so ``w2`` is dequantized to fp32 for a plain fp32 bmm (as the
baseline did). Only the up/gate GEMM benefits from native fp8.

Numeric fidelity: ``x``/``w13`` are FP8 with per-channel scales folded into
``fp8_gemm_v2`` (fp32 internal accumulation); the silu and weighted sum run in
fp32, rounding to the output dtype only at the end. Exact bit-equality with the
black-box op is NOT expected; correctness is assessed via an FP8-ULP bar.
"""
from __future__ import annotations

import torch


def _dynamic_quant(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # import lazily to avoid pulling heavy deps at module import
    from vllm_gaudi.extension.ops import dynamic_quant
    return dynamic_quant(data)


def gather_silu_fp8_moe(
    layer,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Compute the rank-local FP8 silu MoE partial for routed experts only.

    topk_ids [T,K] int64 (global expert ids), topk_weights [T,K] bf16.
    Mirrors the Habana op's data flow: fp8-quantize x, per-token weighted sum
    over the routed experts, each expert computed as silu(w13 x) w2.
    """
    tokens, hidden_size = x.shape
    num_topk = topk_ids.shape[-1]
    w13 = layer.w13_weight  # [E, 2I, H] fp8
    w2 = layer.w2_weight  # [E, H, I] fp8
    scale13 = layer.w13_weight_scale_inv  # [E, 2I]
    scale2 = layer.w2_weight_scale_inv  # [E, H]
    local_experts = w13.shape[0]
    intermediate_size = w13.shape[1] // 2

    # ---- FP8-quantize x per token (match the op's input quantization) ----
    # x_scale is kept as [T,1] (NOT squeezed): fp8_gemm_v2 requires the row
    # scale in 2-D form; squeezing only works at T=1 and silently mis-scales at
    # larger T.
    x_fp8, x_scale = _dynamic_quant(x)  # x_fp8 [T,H], x_scale [T,1] f32

    # ---- per-token expert combine weights (scatter over E) ----
    # topk_ids are GLOBAL expert ids; remap to this rank's local ids and mask
    # experts owned by other EP ranks (they contribute +0.0 to this rank's
    # partial, which is then reduce-scattered by the runner). At TP=1
    # ep_rank=0 -> experts_min=0, identical to the unremapped path.
    experts_min = int(layer.moe_config.ep_rank * layer.local_num_experts)
    local_ids = topk_ids - experts_min  # [T,K]
    in_range = (local_ids >= 0) & (local_ids < local_experts)
    safe_ids = torch.where(in_range, local_ids, torch.zeros_like(local_ids))
    safe_weights = torch.where(in_range, topk_weights, torch.zeros_like(topk_weights)).float()
    gate_weights = x.new_zeros(tokens, local_experts, dtype=torch.float32)
    gate_weights.scatter_add_(1, safe_ids, safe_weights)  # [T,E] f32

    # ---- static gathered-expert count (>= # distinct hit experts) ----
    # The number of distinct routed experts is provably <= tokens * K, so with
    # g = min(E, tokens*K) every real hit is included and the extra (zero-weight)
    # padding experts contribute exactly +0.0 to the weighted sum. Keeping `g`
    # static (no torch.nonzero, no `if G == 0`) lets this capture cleanly into a
    # compiled HPU graph (mirrors _gather_swigluoai_moe).
    gathered_experts = min(local_experts, tokens * num_topk)
    hit_counts = (gate_weights != 0).float().sum(0)  # [E]
    gather_ids = torch.topk(hit_counts, gathered_experts, sorted=False).indices  # [G]
    gather_ids, _ = torch.sort(gather_ids)  # ascending ids

    # ---- gather only the active experts' weights + per-channel scales ----
    w13_gathered = w13.index_select(0, gather_ids)  # [G, 2I, H] fp8
    w2_gathered = w2.index_select(0, gather_ids)  # [G, H, I] fp8
    scale13_gathered = scale13.index_select(0, gather_ids)  # [G, 2I]
    scale2_gathered = scale2.index_select(0, gather_ids)  # [G, H]

    # ---- per-expert MLP, all in FP8 (no dequant to fp32) ----
    #
    # UP/GATE projection: x is shared across all routed experts, so the G
    # per-expert GEMMs `x @ w13[g]` collapse into ONE wide fp8 GEMM over the
    # concatenated expert weights [T,H] x [H, G*2I] -> [T, G*2I]. Expert g's
    # block lands on columns [g*2I:(g+1)*2I] via the permute(2,0,1) ordering
    # (NOT permute(1,0,2), which interleaves experts and is wrong). The
    # per-channel B_scale_inv is concatenated to match, with B_scale_shape
    # declaring per-channel (not per-block) scaling. fp8_gemm_v2 accumulates in
    # fp32 internally and returns out_dtype; A_scale_inv MUST be passed as [T,1].
    w13_columns = w13_gathered.permute(2, 0, 1).reshape(hidden_size, -1)  # [H, G*2I] fp8
    scale13_columns = scale13_gathered.reshape(-1)  # [G*2I]
    projected = torch.ops.hpu.fp8_gemm_v2(
        A=x_fp8,
        trans_A=False,
        B=w13_columns,
        trans_B=False,
        D=None,
        out_dtype=torch.float32,
        A_scale_inv=x_scale,
        B_scale_inv=scale13_columns,
        B_scale_shape=[gathered_experts * 2 * intermediate_size],
        bias=None,
        accumulate=False,
    )  # [T, G*2I] f32
    projected = projected.reshape(tokens, gathered_experts, 2 * intermediate_size).permute(1, 0, 2)  # [G, T, 2I] f32
    gate, up = projected[..., :intermediate_size], projected[..., intermediate_size:]
    activations = gate * torch.sigmoid(gate) * up  # silu(gate)*up, [G,T,I] f32

    # DOWN projection: act has a wide dynamic range (silu output), so it CANNOT
    # be fp8-quantized without losing ~2-6% precision (fp8 has only 3 mantissa
    # bits), which would blow the 2-ULP bar. The stock op keeps act high-precision
    # here, and HPU's fp8 GEMM ops (fp8_gemm_v2 / fp8_gemm) only accept fp8
    # activations. So the down projection dequantizes w2 to fp32 and runs a plain
    # fp32 bmm (same as the baseline); only the UP/GATE projection runs in native
    # fp8.
    w2_float = w2_gathered.float() * scale2_gathered.unsqueeze(-1)  # [G, H, I] f32
    expert_outputs = torch.bmm(activations, w2_float.transpose(1, 2))  # [G, T, H] f32

    # ---- weighted sum over experts -> [T, H] ----
    gathered_weights = gate_weights.index_select(1, gather_ids).t()  # [G, T]
    out = (expert_outputs * gathered_weights.unsqueeze(-1)).sum(0)  # [T, H] f32
    return out.to(x.dtype)


def gather_silu_bf16_moe(
    layer,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Active-expert gathered BF16 SiLU MoE for low-concurrency decode.

    For large-expert-count MoE models (e.g. 256 experts, top-8) at small token
    counts (BS <= 8), reads only ``G = min(E_local, T * K)`` expert weights from
    HBM (<= 8 experts at BS=1 -> 32x less HBM traffic than scanning all 256
    experts) and executes two fused MME GEMMs with static shapes suitable for
    both eager mode and ``torch.compile``.
    """
    import torch.nn.functional as F

    tokens, hidden_size = x.shape
    num_topk = topk_ids.shape[-1]
    w13 = layer.w13_weight  # [E_local, 2I, H] bf16
    w2 = layer.w2_weight  # [E_local, H, I] bf16
    local_experts = w13.shape[0]
    intermediate_size = w13.shape[1] // 2
    experts_min = int(layer.moe_config.ep_rank * layer.local_num_experts)

    if tokens == 1:
        # Ultra-lean BS=1 decode path: gather exactly the K routed experts
        # directly without scatter_add / topk-over-E / sort overhead.
        local_ids = topk_ids[0] - experts_min  # [K]
        in_range = (local_ids >= 0) & (local_ids < local_experts)
        safe_ids = torch.where(in_range, local_ids, torch.zeros_like(local_ids)).long()
        safe_weights = torch.where(in_range, topk_weights[0], torch.zeros_like(topk_weights[0])).float()

        w13_g = w13.index_select(0, safe_ids)  # [K, 2I, H]
        w2_g = w2.index_select(0, safe_ids)  # [K, H, I]

        # Single wide zero-copy BF16 MME GEMM: [1, H] @ [K*2I, H]^T -> [K, 2I].
        # Avoids materializing a [H, K*2I] transposed weight copy (~1.3 GiB/tok across 40L).
        projected = F.linear(x, w13_g.reshape(-1, hidden_size)).view(num_topk, 2 * intermediate_size)
        gate, up = projected[:, :intermediate_size], projected[:, intermediate_size:]
        act = (F.silu(gate.float()) * up.float()).to(x.dtype)  # [K, I]

        # Single batched BF16 MME GEMM: [K, 1, I] @ [K, I, H] -> [K, H]
        expert_out = torch.bmm(act.unsqueeze(1), w2_g.transpose(1, 2)).squeeze(1)
        out = (expert_out.float() * safe_weights.unsqueeze(-1)).sum(dim=0, keepdim=True)
        return out.to(x.dtype)

    # Multi-token low-concurrency decode path (2 <= T <= max_tokens): static G = min(E, T*K).
    local_ids = topk_ids - experts_min  # [T, K]
    in_range = (local_ids >= 0) & (local_ids < local_experts)
    safe_ids = torch.where(in_range, local_ids, torch.zeros_like(local_ids)).long()
    safe_weights = torch.where(in_range, topk_weights, torch.zeros_like(topk_weights)).float()
    gate_weights = x.new_zeros(tokens, local_experts, dtype=torch.float32)
    gate_weights.scatter_add_(1, safe_ids, safe_weights)  # [T, E_local]

    gathered_experts = min(local_experts, tokens * num_topk)
    hit_counts = (gate_weights != 0).float().sum(0)  # [E_local]
    gather_ids = torch.topk(hit_counts, gathered_experts, sorted=False).indices  # [G]

    w13_g = w13.index_select(0, gather_ids)  # [G, 2I, H]
    w2_g = w2.index_select(0, gather_ids)  # [G, H, I]

    projected = (
        F.linear(x, w13_g.reshape(-1, hidden_size))
        .view(tokens, gathered_experts, 2 * intermediate_size)
        .permute(1, 0, 2)
    )
    gate, up = projected[..., :intermediate_size], projected[..., intermediate_size:]
    act = (F.silu(gate.float()) * up.float()).to(x.dtype)  # [G, T, I]

    expert_out = torch.bmm(act, w2_g.transpose(1, 2))  # [G, T, H]
    gathered_weights = gate_weights.index_select(1, gather_ids).t()  # [G, T]
    out = (expert_out.float() * gathered_weights.unsqueeze(-1)).sum(0)  # [T, H]
    return out.to(x.dtype)


GAUDI2_FP8_MAX = 224.0


def gaudi2_dynamic_fp8_quant(
    x: torch.Tensor,
    fp8_max: float = GAUDI2_FP8_MAX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row dynamic FP8 quantization clamped to Gaudi2-safe ``fp8_max`` (224.0).

    Returns ``(x_fp8, x_scale_inv)`` where ``x_scale_inv`` has shape
    ``(*x.shape[:-1], 1)`` in ``float32`` so ``x ≈ x_fp8 * x_scale_inv``.
    """
    if x.device.type == "hpu":
        from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

        if (
            qtpc.available
            and x.dtype == torch.bfloat16
            and x.shape[-1] >= 256
            and (x.shape[-1] % 256) == 0
        ):
            orig_shape = x.shape
            x2d = x.reshape(-1, orig_shape[-1]).contiguous()
            x_fp8, x_scale = qtpc.quant_fp8(x2d, fp8_max)
            return x_fp8.view(*orig_shape), x_scale.view(*orig_shape[:-1], 1)
        scale = (x.abs().amax(dim=-1, keepdim=True) + 1e-8) / fp8_max
        x_fp8 = torch.ops.hpu.cast_to_fp8_v2(
            x, 1.0 / scale, False, False, torch.float8_e4m3fn
        )[0]
        return x_fp8, scale.float()

    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) + 1e-8) / fp8_max
    x_fp8 = (xf / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return x_fp8, scale


def gaudi2_fp8_linear(
    x: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: torch.Tensor | None = None,
    fp8_max: float = GAUDI2_FP8_MAX,
) -> torch.Tensor:
    """Native Gaudi2 per-channel FP8 linear (``x @ weight^T``) with CPU fallback."""
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    x_fp8, x_scale = gaudi2_dynamic_fp8_quant(x2d, fp8_max=fp8_max)

    if x2d.device.type == "hpu":
        out = torch.ops.hpu.fp8_gemm_v2(
            A=x_fp8,
            trans_A=False,
            B=weight_fp8,
            trans_B=True,
            D=None,
            out_dtype=x.dtype,
            A_scale_inv=x_scale,
            B_scale_inv=weight_scale_inv,
            bias=bias,
            accumulate=False,
        )
    else:
        import torch.nn.functional as F

        x_dq = x_fp8.float() * x_scale
        w_dq = weight_fp8.float() * weight_scale_inv.float().unsqueeze(-1)
        out = F.linear(
            x_dq,
            w_dq,
            bias.float() if bias is not None else None,
        ).to(x.dtype)

    return out.reshape(*orig_shape[:-1], weight_fp8.shape[0])


def gather_silu_gaudi2_fp8_moe(
    w13_fp8: torch.Tensor,
    w13_scale_inv: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale_inv: torch.Tensor,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    ep_rank: int = 0,
    fp8_max: float = GAUDI2_FP8_MAX,
    weights_transposed: bool = False,
) -> torch.Tensor:
    """Both-GEMM native Gaudi2 FP8 gathered-expert SiLU MoE for ``T <= 128``.

    Unlike :func:`gather_silu_fp8_moe` (which dequantizes ``w2`` to FP32), this
    kernel executes BOTH the up/gate GEMM and the down GEMM in native Gaudi2
    FP8 with FP32 accumulation and weighted reduce:

    - When ``weights_transposed=True`` (``[E, K, N]`` layout): dispatches to the
      24-TPC outer-product ``moe_fp8_trans_dedup`` pipeline (zero-planner direct
      path for ``T * K <= 24``; 1-TPC SLM deduplication + 16-weight 1024B/512B
      pipelines for larger batches).
    - When ``weights_transposed=False`` (``[E, N, K]`` layout): uses the legacy
      zero-copy ``moe_fp8_w13_silu`` + ``moe_fp8_w2_reduce`` TPC-C kernels or
      3D batched ``fp8_gemm_v2`` fallback.
    """
    import os
    import torch.nn.functional as F

    from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

    tokens, hidden_size = x.shape
    num_topk = topk_ids.shape[-1]
    local_experts = w13_fp8.shape[0]
    intermediate_size = (w13_fp8.shape[2] // 2) if weights_transposed else (w13_fp8.shape[1] // 2)
    experts_min = int(ep_rank * local_experts)
    is_hpu = x.device.type == "hpu"
    use_tpc_silu_q = (
        is_hpu
        and qtpc.available
        and x.dtype == torch.bfloat16
        and (intermediate_size % 256) == 0
        and intermediate_size <= 2048
    )

    direct_3d_max = int(os.environ.get("VLLM_QWEN4_MOE_DIRECT3D_MAX_TOKENS", "128"))
    if (
        is_hpu
        and tokens <= direct_3d_max
        and qtpc.available
        and ep_rank == 0
        and x.dtype == torch.bfloat16
        and (hidden_size % 256) == 0
        and hidden_size <= 4096
        and (intermediate_size % 256) == 0
        and intermediate_size <= 2048
        and os.environ.get("VLLM_QWEN4_DISABLE_TPC_MOE", "0") != "1"
    ):
        x_fp8, x_scale = gaudi2_dynamic_fp8_quant(x, fp8_max=fp8_max)
        ids_i32 = topk_ids.to(torch.int32).contiguous()
        w_f32 = topk_weights.to(torch.float32).contiguous()
        if weights_transposed and local_experts <= 256 and (tokens * num_topk) <= 1024:
            return qtpc.moe_fp8_trans_dedup(
                x_fp8, x_scale, w13_fp8, w13_scale_inv, w2_fp8, w2_scale_inv, ids_i32, w_f32, fp8_max
            )
        if not weights_transposed:
            act_fp8, act_scale = qtpc.moe_fp8_w13_silu(
                x_fp8, x_scale, w13_fp8, w13_scale_inv, ids_i32, fp8_max
            )
            return qtpc.moe_fp8_w2_reduce(
                act_fp8, act_scale, w2_fp8, w2_scale_inv, ids_i32, w_f32
            )

    if tokens == 1:
        if ep_rank == 0:
            safe_ids = topk_ids[0].clamp(0, local_experts - 1).long()
            safe_weights = topk_weights[0].float()
        else:
            local_ids = topk_ids[0] - experts_min  # [K]
            in_range = (local_ids >= 0) & (local_ids < local_experts)
            safe_ids = torch.where(in_range, local_ids, torch.zeros_like(local_ids)).long()
            safe_weights = torch.where(
                in_range, topk_weights[0], torch.zeros_like(topk_weights[0])
            ).float()

        w13_g = w13_fp8.index_select(0, safe_ids)
        s13_g = w13_scale_inv.index_select(0, safe_ids)  # [K, 2I] f32
        w2_g = w2_fp8.index_select(0, safe_ids)
        s2_g = w2_scale_inv.index_select(0, safe_ids)  # [K, H] f32

        if weights_transposed:
            if is_hpu:
                x_fp8, x_scale = gaudi2_dynamic_fp8_quant(x, fp8_max=fp8_max)
                projected = torch.ops.hpu.fp8_gemm_v2(
                    A=x_fp8.unsqueeze(0).expand(num_topk, 1, hidden_size),
                    trans_A=False,
                    B=w13_g,
                    trans_B=False,
                    D=None,
                    out_dtype=x.dtype,
                    A_scale_inv=x_scale.unsqueeze(0).expand(num_topk, 1, 1),
                    B_scale_inv=s13_g.unsqueeze(1),
                    bias=None,
                    accumulate=False,
                ).squeeze(1)
            else:
                x_fp8, x_scale = gaudi2_dynamic_fp8_quant(x, fp8_max=fp8_max)
                x_dq = (x_fp8.float() * x_scale).unsqueeze(0).expand(num_topk, 1, hidden_size)
                w13_dq = w13_g.float() * s13_g.float().unsqueeze(1)
                projected = torch.bmm(x_dq, w13_dq).squeeze(1).to(x.dtype)
        else:
            projected = gaudi2_fp8_linear(
                x,
                w13_g.reshape(-1, hidden_size),
                s13_g.reshape(-1),
                fp8_max=fp8_max,
            ).view(num_topk, 2 * intermediate_size)
        if use_tpc_silu_q:
            act_fp8, act_scale = qtpc.moe_silu_mul_quant(projected, fp8_max)
        else:
            gate = projected[:, :intermediate_size]
            up = projected[:, intermediate_size:]
            act = (F.silu(gate.float()) * up.float()).to(x.dtype)  # [K, I]
            act_fp8, act_scale = gaudi2_dynamic_fp8_quant(act, fp8_max=fp8_max)

        if is_hpu:
            expert_out = torch.ops.hpu.fp8_gemm_v2(
                A=act_fp8.unsqueeze(1),
                trans_A=False,
                B=w2_g,
                trans_B=not weights_transposed,
                D=None,
                out_dtype=x.dtype,
                A_scale_inv=act_scale.unsqueeze(1),
                B_scale_inv=s2_g.unsqueeze(1),
                bias=None,
                accumulate=False,
            ).squeeze(1)  # [K, H]
        else:
            act_dq = (act_fp8.float() * act_scale).unsqueeze(1)  # [K, 1, I]
            if weights_transposed:
                w2_dq = w2_g.float() * s2_g.float().unsqueeze(1)  # [K, I, H]
                expert_out = torch.bmm(act_dq, w2_dq).squeeze(1)
            else:
                w2_dq = w2_g.float() * s2_g.float().unsqueeze(-1)  # [K, H, I]
                expert_out = torch.bmm(act_dq, w2_dq.transpose(1, 2)).squeeze(1)

        out = (expert_out.float() * safe_weights.unsqueeze(-1)).sum(dim=0, keepdim=True)
        return out.to(x.dtype)

    if is_hpu and tokens <= direct_3d_max and (tokens * num_topk) <= local_experts:
        if ep_rank == 0:
            safe_ids = topk_ids.clamp(0, local_experts - 1).reshape(-1).long()  # [T*K]
            safe_weights = topk_weights.float()  # [T, K]
        else:
            local_ids = topk_ids - experts_min
            in_range = (local_ids >= 0) & (local_ids < local_experts)
            safe_ids = torch.where(in_range, local_ids, torch.zeros_like(local_ids)).reshape(-1).long()
            safe_weights = torch.where(
                in_range, topk_weights, torch.zeros_like(topk_weights)
            ).float()

        tk = tokens * num_topk
        w13_d = w13_fp8.index_select(0, safe_ids)
        s13_d = w13_scale_inv.index_select(0, safe_ids)  # [TK, 2I]
        w2_d = w2_fp8.index_select(0, safe_ids)
        s2_d = w2_scale_inv.index_select(0, safe_ids)  # [TK, H]

        x_fp8, x_scale = gaudi2_dynamic_fp8_quant(x, fp8_max=fp8_max)  # [T, H], [T, 1]
        x_fp8_e = x_fp8.unsqueeze(1).expand(tokens, num_topk, hidden_size).reshape(tk, 1, hidden_size)
        x_scale_e = x_scale.unsqueeze(1).expand(tokens, num_topk, 1).reshape(tk, 1, 1)
        projected = torch.ops.hpu.fp8_gemm_v2(
            A=x_fp8_e,
            trans_A=False,
            B=w13_d,
            trans_B=not weights_transposed,
            D=None,
            out_dtype=x.dtype,
            A_scale_inv=x_scale_e,
            B_scale_inv=s13_d.unsqueeze(1),
            bias=None,
            accumulate=False,
        ).squeeze(1)  # [TK, 2I]

        if use_tpc_silu_q:
            act_fp8, act_scale = qtpc.moe_silu_mul_quant(projected, fp8_max)
        else:
            gate = projected[:, :intermediate_size]
            up = projected[:, intermediate_size:]
            act = (F.silu(gate.float()) * up.float()).to(x.dtype)
            act_fp8, act_scale = gaudi2_dynamic_fp8_quant(act, fp8_max=fp8_max)

        expert_out = torch.ops.hpu.fp8_gemm_v2(
            A=act_fp8.unsqueeze(1),
            trans_A=False,
            B=w2_d,
            trans_B=not weights_transposed,
            D=None,
            out_dtype=x.dtype,
            A_scale_inv=act_scale.unsqueeze(1),
            B_scale_inv=s2_d.unsqueeze(1),
            bias=None,
            accumulate=False,
        ).squeeze(1).view(tokens, num_topk, hidden_size)

        out = (expert_out.float() * safe_weights.unsqueeze(-1)).sum(dim=1)  # [T, H]
        return out.to(x.dtype)

    # Multi-token deduplicated decode fallback: static G = min(E, T * K).
    local_ids = topk_ids - experts_min  # [T, K]
    in_range = (local_ids >= 0) & (local_ids < local_experts)
    safe_ids = torch.where(in_range, local_ids, torch.zeros_like(local_ids)).long()
    safe_weights = torch.where(
        in_range, topk_weights, torch.zeros_like(topk_weights)
    ).float()
    gate_weights = x.new_zeros(tokens, local_experts, dtype=torch.float32)
    gate_weights.scatter_add_(1, safe_ids, safe_weights)  # [T, E_local]

    gathered_experts = min(local_experts, tokens * num_topk)
    hit_counts = (gate_weights != 0).float().sum(0)  # [E_local]
    gather_ids = torch.topk(hit_counts, gathered_experts, sorted=False).indices  # [G]

    w13_g = w13_fp8.index_select(0, gather_ids)
    s13_g = w13_scale_inv.index_select(0, gather_ids)  # [G, 2I]
    w2_g = w2_fp8.index_select(0, gather_ids)
    s2_g = w2_scale_inv.index_select(0, gather_ids)  # [G, H]

    if weights_transposed:
        x_fp8, x_scale = gaudi2_dynamic_fp8_quant(x, fp8_max=fp8_max)
        if is_hpu:
            projected = torch.ops.hpu.fp8_gemm_v2(
                A=x_fp8.unsqueeze(0).expand(gathered_experts, tokens, hidden_size),
                trans_A=False,
                B=w13_g,
                trans_B=False,
                D=None,
                out_dtype=x.dtype,
                A_scale_inv=x_scale.unsqueeze(0).expand(gathered_experts, tokens, 1),
                B_scale_inv=s13_g.unsqueeze(1),
                bias=None,
                accumulate=False,
            )  # [G, T, 2I]
        else:
            x_dq = (x_fp8.float() * x_scale).unsqueeze(0).expand(gathered_experts, tokens, hidden_size)
            w13_dq = w13_g.float() * s13_g.float().unsqueeze(1)
            projected = torch.bmm(x_dq, w13_dq).to(x.dtype)
    else:
        projected = (
            gaudi2_fp8_linear(
                x,
                w13_g.reshape(-1, hidden_size),
                s13_g.reshape(-1),
                fp8_max=fp8_max,
            )
            .view(tokens, gathered_experts, 2 * intermediate_size)
            .permute(1, 0, 2)
        )  # [G, T, 2I]
    if use_tpc_silu_q:
        act_fp8, act_scale = qtpc.moe_silu_mul_quant(
            projected.contiguous().reshape(gathered_experts * tokens, 2 * intermediate_size),
            fp8_max,
        )
        act_fp8 = act_fp8.view(gathered_experts, tokens, intermediate_size)
        act_scale = act_scale.view(gathered_experts, tokens, 1)
    else:
        gate = projected[..., :intermediate_size]
        up = projected[..., intermediate_size:]
        act = (F.silu(gate.float()) * up.float()).to(x.dtype)  # [G, T, I]
        act_fp8, act_scale = gaudi2_dynamic_fp8_quant(act, fp8_max=fp8_max)  # [G, T, I], [G, T, 1]

    if is_hpu:
        expert_out = torch.ops.hpu.fp8_gemm_v2(
            A=act_fp8,
            trans_A=False,
            B=w2_g,
            trans_B=not weights_transposed,
            D=None,
            out_dtype=x.dtype,
            A_scale_inv=act_scale,
            B_scale_inv=s2_g.unsqueeze(1),
            bias=None,
            accumulate=False,
        )  # [G, T, H]
    else:
        act_dq = act_fp8.float() * act_scale  # [G, T, I]
        if weights_transposed:
            w2_dq = w2_g.float() * s2_g.float().unsqueeze(1)  # [G, I, H]
            expert_out = torch.bmm(act_dq, w2_dq)
        else:
            w2_dq = w2_g.float() * s2_g.float().unsqueeze(-1)  # [G, H, I]
            expert_out = torch.bmm(act_dq, w2_dq.transpose(1, 2))  # [G, T, H]

    gathered_weights = gate_weights.index_select(1, gather_ids).t()  # [G, T]
    out = (expert_out.float() * gathered_weights.unsqueeze(-1)).sum(0)  # [T, H]
    return out.to(x.dtype)


def _sort_pigeonhole_gaudi2_fp8_moe(
    w13_fp8: torch.Tensor,
    w13_scale_inv: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale_inv: torch.Tensor,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    fp8_max: float = GAUDI2_FP8_MAX,
    weights_transposed: bool = False,
) -> torch.Tensor:
    """Zero-sync sort-based pigeonhole 3D batched FP8 prefill MoE on Gaudi2.

    Replaces custom TPC ``moe_bin_pack`` (4.66 ms), ``moe_silu_mul_quant`` (breaks
    Synapse MME<->TPC SRAM bundling), and ``moe_unpermute_reduce`` (1.13 ms) with:
      - ``torch.sort(eid.to(int16))`` (0.12 ms) + ``searchsorted`` tile mapping (0 overflow),
      - sub-chunked 3D ``fp8_gemm_v2`` (caps temporary gathered weight HBM < 0.9 GiB),
      - SRAM-bundled ``F.silu(gate) * up`` + per-row dynamic ``cast_to_fp8_v2``,
      - ``torch.sort(order.to(int32))`` inverse map (0.13 ms) + MME ``torch.bmm`` combine.
    Retains 100% lossless per-channel ``w13_scale_inv`` and ``w2_scale_inv`` scales.
    """
    import os

    tokens, hidden_size = x.shape
    num_topk = topk_ids.shape[-1]
    local_experts = w13_fp8.shape[0]
    intermediate_size = (w13_fp8.shape[2] // 2) if weights_transposed else (w13_fp8.shape[1] // 2)
    device = x.device
    dtype = x.dtype

    tile_sz = 64 if tokens <= 1024 else 128
    total_items = tokens * num_topk
    m_raw = (total_items + local_experts * (tile_sz - 1)) // tile_sz
    m_tiles = max(16, ((m_raw + 15) // 16) * 16)
    ec = m_tiles * tile_sz

    in_range = (topk_ids >= 0) & (topk_ids < local_experts)
    safe_ids = topk_ids.clamp(0, local_experts - 1)
    safe_weights = torch.where(in_range, topk_weights, torch.zeros_like(topk_weights)).to(dtype)

    ids_flat = safe_ids.reshape(-1)
    sort_key = ids_flat.to(torch.int16) if local_experts <= 32767 else ids_flat.to(torch.int32)
    sorted_eid, order = torch.sort(sort_key)
    sorted_eid_i32 = sorted_eid.to(torch.int32)

    expert_range = torch.arange(local_experts, dtype=torch.int32, device=device)
    e_ends = torch.searchsorted(sorted_eid_i32, expert_range, right=True).to(torch.int32)
    zero_1 = torch.zeros(1, dtype=torch.int32, device=device)
    e_starts = torch.cat([zero_1, e_ends[:-1]], dim=0)
    counts = e_ends - e_starts

    tiles_per_e = torch.div(counts + (tile_sz - 1), tile_sz, rounding_mode="floor").to(torch.int32)
    tile_ends = torch.cumsum(tiles_per_e, dim=0, dtype=torch.int32)
    tile_starts = tile_ends - tiles_per_e

    tile_idx = torch.arange(m_tiles, dtype=torch.int32, device=device)
    tile_eid = (
        torch.searchsorted(tile_ends, tile_idx, right=True)
        .clamp(0, local_experts - 1)
        .long()
    )
    tile_local_t = tile_idx - tile_starts.index_select(0, tile_eid)
    slot_in_tile = torch.arange(tile_sz, dtype=torch.int32, device=device)
    pos_in_e = tile_local_t.unsqueeze(1) * tile_sz + slot_in_tile.unsqueeze(0)
    sorted_pos = (
        (e_starts.index_select(0, tile_eid).unsqueeze(1) + pos_in_e)
        .reshape(-1)
        .clamp(0, total_items - 1)
        .long()
    )
    slot_orig = order.index_select(0, sorted_pos)
    grid_tok = torch.div(slot_orig, num_topk, rounding_mode="floor").long()

    # Exact bijection from original flat (t, k) index -> packed tile slot [0, ec - 1]
    # via single-pass scatter_ (faster than a 2nd 65K int32 torch.sort on Gaudi2).
    sorted_idx = torch.arange(total_items, dtype=torch.int32, device=device)
    sorted_eid_l = sorted_eid_i32.long()
    dst_for_sorted = (
        tile_starts.index_select(0, sorted_eid_l) * tile_sz
        + (sorted_idx - e_starts.index_select(0, sorted_eid_l))
    ).clamp(0, ec - 1)
    if os.environ.get("VLLM_QWEN4_MOE_SCATTER_INV", "1") != "0":
        orig_slot_i32 = torch.zeros(total_items, dtype=torch.int32, device=device)
        orig_slot_i32.scatter_(0, order.long(), dst_for_sorted)
        orig_slot = orig_slot_i32.long()
    else:
        _, inv_order = torch.sort(order.to(torch.int32))
        orig_slot = dst_for_sorted.index_select(0, inv_order).long()

    inv_fp8 = 1.0 / float(fp8_max)
    x_scale = x.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) * inv_fp8
    x_fp8 = torch.ops.hpu.cast_to_fp8_v2(
        x, 1.0 / x_scale, False, False, torch.float8_e4m3fn
    )[0]

    chunk_tiles = int(os.environ.get("VLLM_QWEN4_MOE_TILE_CHUNK", "768"))
    if chunk_tiles <= 0 or chunk_tiles >= m_tiles:
        chunk_tiles = m_tiles

    grid_tok_2d = grid_tok.view(m_tiles, tile_sz)
    eo_parts: list[torch.Tensor] = []
    for t0 in range(0, m_tiles, chunk_tiles):
        t1 = min(t0 + chunk_tiles, m_tiles)
        ct = t1 - t0
        tok_c = grid_tok_2d[t0:t1].reshape(-1)
        eid_c = tile_eid[t0:t1]
        a_fp8 = x_fp8.index_select(0, tok_c).view(ct, tile_sz, hidden_size)
        a_scale = x_scale.index_select(0, tok_c).view(ct, tile_sz, 1)
        w13_c = w13_fp8.index_select(0, eid_c)
        s13_c = w13_scale_inv.index_select(0, eid_c)
        proj = torch.ops.hpu.fp8_gemm_v2(
            A=a_fp8,
            trans_A=False,
            B=w13_c,
            trans_B=not weights_transposed,
            D=None,
            out_dtype=dtype,
            A_scale_inv=a_scale,
            B_scale_inv=s13_c.unsqueeze(1),
            bias=None,
            accumulate=False,
        )
        gate, up = proj.split(intermediate_size, dim=-1)
        act = torch.nn.functional.silu(gate) * up
        act_scale = act.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) * inv_fp8
        act_fp8 = torch.ops.hpu.cast_to_fp8_v2(
            act, 1.0 / act_scale, False, False, torch.float8_e4m3fn
        )[0]
        w2_c = w2_fp8.index_select(0, eid_c)
        s2_c = w2_scale_inv.index_select(0, eid_c)
        eo_c = torch.ops.hpu.fp8_gemm_v2(
            A=act_fp8,
            trans_A=False,
            B=w2_c,
            trans_B=not weights_transposed,
            D=None,
            out_dtype=dtype,
            A_scale_inv=act_scale,
            B_scale_inv=s2_c.unsqueeze(1),
            bias=None,
            accumulate=False,
        )
        eo_parts.append(eo_c.view(ct * tile_sz, hidden_size))

    e_out = eo_parts[0] if len(eo_parts) == 1 else torch.cat(eo_parts, dim=0)
    gathered = e_out.index_select(0, orig_slot).view(tokens, num_topk, hidden_size)
    return torch.bmm(safe_weights.unsqueeze(1), gathered).squeeze(1)


def pigeonhole_batched_gaudi2_fp8_moe(
    w13_fp8: torch.Tensor,
    w13_scale_inv: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale_inv: torch.Tensor,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    ep_rank: int = 0,
    fp8_max: float = GAUDI2_FP8_MAX,
    weights_transposed: bool = False,
) -> torch.Tensor | None:
    """Zero-sync, pigeonhole-overflow-free 3D batched FP8 prefill MoE on Gaudi2.

    Packs routed ``(token, k)`` assignments per expert into fixed-width MME tiles
    (``tile_sz = 64`` for ``T <= 1024``, ``128`` for ``T > 1024``) bounded by the
    exact pigeonhole upper bound ``m_tiles >= floor((N + E*(tile_sz - 1)) / tile_sz)``
    so NO routing distribution (even power-law ``8000+`` tokens on one expert) can
    ever overflow. Defaults to the fast pure-PyTorch sort-based path
    (``VLLM_QWEN4_MOE_SORT_PIGEONHOLE=1``) which enables Synapse MME<->TPC SRAM
    bundling; set ``=0`` to use the legacy TPC-C bin-pack/unpermute path.
    """
    import os

    tokens, hidden_size = x.shape
    num_topk = topk_ids.shape[-1]
    local_experts = w13_fp8.shape[0]
    intermediate_size = (w13_fp8.shape[2] // 2) if weights_transposed else (w13_fp8.shape[1] // 2)
    if (
        x.device.type != "hpu"
        or ep_rank != 0
        or x.dtype != torch.bfloat16
        or tokens < 1
        or num_topk < 1
        or local_experts < 1
        or os.environ.get("VLLM_QWEN4_DISABLE_BATCHED_PREFILL_MOE", "0") == "1"
    ):
        return None

    if weights_transposed or os.environ.get("VLLM_QWEN4_MOE_SORT_PIGEONHOLE", "1") != "0":
        return _sort_pigeonhole_gaudi2_fp8_moe(
            w13_fp8=w13_fp8,
            w13_scale_inv=w13_scale_inv,
            w2_fp8=w2_fp8,
            w2_scale_inv=w2_scale_inv,
            x=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            fp8_max=fp8_max,
            weights_transposed=weights_transposed,
        )

    from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

    if (
        not qtpc.available
        or (hidden_size % 256) != 0
        or hidden_size > 4096
        or (intermediate_size % 256) != 0
        or intermediate_size > 2048
        or os.environ.get("VLLM_QWEN4_DISABLE_TPC_MOE", "0") == "1"
    ):
        return None

    tile_sz = 64 if tokens <= 1024 else 128
    total_items = tokens * num_topk
    m_raw = (total_items + local_experts * (tile_sz - 1)) // tile_sz
    m_tiles = max(16, ((m_raw + 15) // 16) * 16)
    ec = m_tiles * tile_sz

    ids_i32 = topk_ids.clamp(0, local_experts - 1).to(torch.int32).contiguous()
    ids_flat = ids_i32.view(-1)
    w_f32 = topk_weights.to(torch.float32).contiguous()
    x_fp8, x_scale = qtpc.quant_fp8(x.contiguous(), fp8_max)

    num_workers = 24
    slice_len = (total_items + num_workers - 1) // num_workers
    pad_items = num_workers * slice_len
    if pad_items == total_items:
        ids_2d = ids_flat.view(num_workers, slice_len)
    else:
        pad_tail = torch.full(
            (pad_items - total_items,), local_experts, dtype=torch.int32, device=x.device
        )
        ids_2d = torch.cat([ids_flat, pad_tail], dim=0).view(num_workers, slice_len)
    ones_2d = torch.ones_like(ids_2d)
    slice_cnt_pad = torch.zeros(
        (num_workers, local_experts + 1), dtype=torch.int32, device=x.device
    ).scatter_add_(1, ids_2d.long(), ones_2d)
    slice_cnt = slice_cnt_pad[:, :local_experts]  # [24, E]
    counts = slice_cnt.sum(dim=0, dtype=torch.int32).contiguous()  # [E]
    tiles_per_e = torch.div(counts + (tile_sz - 1), tile_sz, rounding_mode="floor").to(torch.int32).contiguous()
    tile_ends = torch.cumsum(tiles_per_e, dim=0, dtype=torch.int32)
    tile_starts = (tile_ends - tiles_per_e).to(torch.int32).contiguous()
    worker_starts = (
        tile_starts.unsqueeze(0) * tile_sz
        + (torch.cumsum(slice_cnt, dim=0, dtype=torch.int32) - slice_cnt)
    ).to(torch.int32).contiguous()

    tile_idx = torch.arange(m_tiles, dtype=torch.int32, device=x.device)
    tile_eid = torch.searchsorted(tile_ends, tile_idx, right=True).clamp(0, local_experts - 1).long()

    grid_flat_p1, orig_slot_flat = qtpc.moe_bin_pack(
        ids_flat, worker_starts, counts, tile_starts, tiles_per_e, slice_len, tile_sz, m_tiles
    )
    grid_tok = torch.div((grid_flat_p1 - 1).clamp_min(0), num_topk, rounding_mode="floor").long()
    orig_slot = orig_slot_flat.view(tokens, num_topk).contiguous()

    a_fp8 = x_fp8.index_select(0, grid_tok).view(m_tiles, tile_sz, hidden_size)
    a_scale = x_scale.index_select(0, grid_tok).view(m_tiles, tile_sz, 1)
    w13_t = w13_fp8.index_select(0, tile_eid)
    s13_t = w13_scale_inv.index_select(0, tile_eid)
    w2_t = w2_fp8.index_select(0, tile_eid)
    s2_t = w2_scale_inv.index_select(0, tile_eid)

    proj = torch.ops.hpu.fp8_gemm_v2(
        A=a_fp8,
        trans_A=False,
        B=w13_t,
        trans_B=True,
        D=None,
        out_dtype=x.dtype,
        A_scale_inv=a_scale,
        B_scale_inv=s13_t.unsqueeze(1),
        bias=None,
        accumulate=False,
    )
    act_fp8, act_scale = qtpc.moe_silu_mul_quant(proj.view(ec, 2 * intermediate_size), fp8_max)
    e_out = torch.ops.hpu.fp8_gemm_v2(
        A=act_fp8.view(m_tiles, tile_sz, intermediate_size),
        trans_A=False,
        B=w2_t,
        trans_B=True,
        D=None,
        out_dtype=x.dtype,
        A_scale_inv=act_scale.view(m_tiles, tile_sz, 1),
        B_scale_inv=s2_t.unsqueeze(1),
        bias=None,
        accumulate=False,
    ).view(ec, hidden_size)

    return qtpc.moe_unpermute_reduce(
        e_out,
        orig_slot,
        ids_i32,
        w_f32,
        x_fp8,
        x_scale,
        w13_fp8,
        w13_scale_inv,
        w2_fp8,
        w2_scale_inv,
        fp8_max,
    )
