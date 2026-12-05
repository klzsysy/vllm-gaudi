# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native Intel Gaudi (HPU) implementation of Qwen4 MoE (Qwen4-35B-A3B).

Why this module exists
----------------------
Upstream ``vllm.models.qwen4_exp`` dispatches to ``nvidia/`` (CUDA Triton /
CuTe-DSL / FlashInfer) or ``amd/`` (ROCm Triton) branches and imports CUDA-only
custom ops that do not exist in the HPU ``+empty`` build.

This self-contained HPU implementation provides exact mathematical parity with
Qwen4-35B-A3B while targeting Gaudi2 / Gaudi3 hardware strengths:

* **HyperConnections (GatedResidual)**: 4-stream multi-branch residual mixing
  and injection (``hc_count=4, hc_lowrank=256``) with per-branch GemmaRMSNorm.
* **PLE (Position-Learning Enhancement / Engram)** on Layer 1:
  - Supports ``VLLM_QWEN4_PLE_MODE=cpu|hbm|disk`` (default ``cpu``: holds the
    38.15 GiB BF16 128-shard n-gram table in Host RAM, performs CPU n-gram
    hashing + multi-threaded ``index_select`` in a background worker thread
    overlapped with Layer 0, and transfers only ``[T, 2048]`` BF16 per step).
  - Exact PLE gating (``sign(d) * sqrt(max(|d|, 1e-6))``) and dilated causal
    depthwise ``conv1d`` (``kernel=4, dilation=3, state_len=9``) sharing Layer 0
    GDN's recurrent state slot lifecycle.
* **GDN (Gated DeltaNet)** on 30 linear-attention layers: reuses
  ``HPUGatedDeltaNetAttention`` (``gqa_interleaved_layout=False``).
* **QSA (Qwen Sparse Attention)** on 10 full-attention layers:
  - Owns standard paged BF16 KV cache via vLLM ``Attention`` (``HPUAttentionBackendV1``).
  - Maintains a compact paged compressed key cache
    ``[num_blocks, block_size // 4, 128]`` BF16 indexed by the same physical
    block table (3.1% of main KV size) plus a tiny per-slot 4-token raw key ring.
  - Runs chunked BF16 MME ``torch.bmm`` indexer scoring
    (``relu(Q @ K_comp^T).sum(head)``, no ``1/sqrt(d)`` scaling) + 1D gather
    Top-512 selection, followed by sparse K/V gather + native HPU SDPA +
    sigmoid output gate.
* **256-Expert MoE**: reuses HPU-patched ``Qwen3NextSparseMoeBlock`` (supports
  both BF16 stacked 3D ``experts.gate_up_proj``/``down_proj`` and FP8 per-expert
  2D checkpoints).
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice
import math
import os
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import CacheConfig, VllmConfig, replace, set_current_vllm_config
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateCopyFuncsByType,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MambaStateShapes,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsMRoPE,
    SupportsPP,
    SupportsReplaySSM,
    _require_is_multimodal,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
)
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextSparseMoeBlock,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    StageMissingLayer,
    WeightsMapper,
    _merge_multimodal_embeddings,
    extract_layer_index,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

import vllm_gaudi.extension.kernels as hpu_kernels
from vllm_gaudi.extension.logger import logger as init_logger
from vllm_gaudi.models.qwen3_5 import HPUGatedDeltaNetAttention
from vllm_gaudi.ops.hpu_moe_combine import (
    GAUDI2_FP8_MAX,
    gaudi2_fp8_linear,
    gather_silu_gaudi2_fp8_moe,
)

logger = init_logger()

_QSA_LAYER_TYPES = ("full_attention", "qwen_sparse_attention", "indexed_attention")

_QWEN4_IGNORED_MISSING_SUFFIXES = [
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    "_weight_scale",
    "_input_scale",
]


# ---------------------------------------------------------------------------
# Native Intel Gaudi2 Safe Per-Channel FP8 (E4M3 <= 224.0) building blocks
# ---------------------------------------------------------------------------
def _get_gaudi2_fp8_config(vllm_config: VllmConfig) -> dict[str, Any] | None:
    """Return ``gaudi2_fp8_config`` dict if checkpoint uses Gaudi2 Safe FP8."""
    if vllm_config.quant_config is not None:
        return None
    mc = getattr(vllm_config, "model_config", None)
    if mc is None:
        return None
    hf_text = getattr(mc, "hf_text_config", None)
    cfg = getattr(hf_text, "gaudi2_fp8_config", None) if hf_text is not None else None
    if not isinstance(cfg, dict):
        hf_cfg = getattr(mc, "hf_config", None)
        cfg = getattr(hf_cfg, "gaudi2_fp8_config", None) if hf_cfg is not None else None
    if not isinstance(cfg, dict):
        return None
    tp_size = get_tensor_model_parallel_world_size()
    if tp_size != 1:
        raise ValueError(
            f"Native Gaudi2 Safe FP8 Qwen4 currently supports tp_size=1, got tp_size={tp_size}"
        )
    return cfg


class HpuGaudi2FP8Linear(nn.Module):
    """Per-channel Gaudi2 Safe FP8 linear supporting plain and stacked checkpoints."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        shard_offsets: dict[Any, tuple[int, int]] | None = None,
        fp8_max: float = GAUDI2_FP8_MAX,
        return_bias: bool = True,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.fp8_max = float(fp8_max)
        self.return_bias = bool(return_bias)
        self._shard_offsets = shard_offsets

        self.weight = nn.Parameter(
            torch.empty(self.output_size, self.input_size, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        self.weight_scale_inv = nn.Parameter(
            torch.ones(self.output_size, dtype=torch.float32),
            requires_grad=False,
        )
        self.weight.weight_loader = self._load_shard  # type: ignore[attr-defined]
        self.weight_scale_inv.weight_loader = self._load_shard  # type: ignore[attr-defined]

    def _load_shard(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: Any = None,
    ) -> None:
        shard_id = (
            loaded_shard_id
            if loaded_shard_id is not None
            else getattr(loaded_weight, "shard_id", None)
        )
        with torch.no_grad():
            if shard_id is not None and self._shard_offsets is not None:
                if shard_id not in self._shard_offsets:
                    raise KeyError(
                        f"Unexpected shard_id {shard_id!r}; expected one of "
                        f"{list(self._shard_offsets.keys())}"
                    )
                offset, size = self._shard_offsets[shard_id]
                if loaded_weight.shape[0] != size:
                    raise ValueError(
                        f"Shard {shard_id!r} row count mismatch: expected {size}, "
                        f"got {loaded_weight.shape[0]}"
                    )
                param.data.narrow(0, offset, size).copy_(
                    loaded_weight.to(device=param.device, dtype=param.dtype)
                )
            else:
                if param.shape != loaded_weight.shape:
                    raise ValueError(
                        f"Weight shape mismatch: expected {tuple(param.shape)}, "
                        f"got {tuple(loaded_weight.shape)}"
                    )
                param.data.copy_(loaded_weight.to(device=param.device, dtype=param.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, None]:
        out = gaudi2_fp8_linear(
            x,
            self.weight,
            self.weight_scale_inv,
            fp8_max=self.fp8_max,
        )
        if self.return_bias:
            return out, None
        return out


class _HpuGaudi2FP8LMHeadMethod:
    """Minimal quant_method adapter for vLLM LogitsProcessor._apply_head."""

    def __init__(self, fp8_max: float = GAUDI2_FP8_MAX) -> None:
        self.fp8_max = float(fp8_max)

    def apply(
        self,
        layer: "HpuGaudi2FP8LMHead",
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return gaudi2_fp8_linear(
            x,
            layer.weight,
            layer.weight_scale_inv,
            bias=bias,
            fp8_max=self.fp8_max,
        )


class HpuGaudi2FP8LMHead(nn.Module):
    """Per-channel Gaudi2 Safe FP8 LM head compatible with vLLM LogitsProcessor."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        *,
        fp8_max: float = GAUDI2_FP8_MAX,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(vocab_size)
        self.org_vocab_size = int(vocab_size)
        self.embedding_dim = int(hidden_size)
        self.tp_size = 1
        self.bias = None
        self.fp8_max = float(fp8_max)
        self.quant_method = _HpuGaudi2FP8LMHeadMethod(fp8_max=self.fp8_max)

        self.weight = nn.Parameter(
            torch.empty(self.num_embeddings, self.embedding_dim, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        self.weight_scale_inv = nn.Parameter(
            torch.ones(self.num_embeddings, dtype=torch.float32),
            requires_grad=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.quant_method.apply(self, hidden_states, bias=self.bias)


def _gaudi2_fp8_flag(cfg: dict[str, Any] | None, key: str, default: bool = True) -> bool:
    if cfg is None:
        return False
    return bool(cfg.get(key, default))


class HpuBF16SharedExpertMLP(nn.Module):
    """Lossless BF16 shared expert SwiGLU MLP (zero dynamic-quant overhead)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        params_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_up_proj = nn.Linear(
            self.hidden_size,
            2 * self.intermediate_size,
            bias=False,
            dtype=params_dtype,
        )
        self._shard_offsets = {
            0: (0, self.intermediate_size),
            1: (self.intermediate_size, self.intermediate_size),
        }
        self.gate_up_proj.weight.weight_loader = self._load_gate_up_shard  # type: ignore[attr-defined]
        self.down_proj = nn.Linear(
            self.intermediate_size,
            self.hidden_size,
            bias=False,
            dtype=params_dtype,
        )

    def _load_gate_up_shard(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: Any = None,
    ) -> None:
        shard_id = (
            loaded_shard_id
            if loaded_shard_id is not None
            else getattr(loaded_weight, "shard_id", None)
        )
        with torch.no_grad():
            if shard_id is not None:
                offset, size = self._shard_offsets[shard_id]
                param.data.narrow(0, offset, size).copy_(
                    loaded_weight.to(device=param.device, dtype=param.dtype)
                )
            else:
                param.data.copy_(loaded_weight.to(device=param.device, dtype=param.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = F.linear(x, self.gate_up_proj.weight)
        gate, up = gu.chunk(2, dim=-1)
        act = (F.silu(gate.float()) * up.float()).to(x.dtype)
        return F.linear(act, self.down_proj.weight)


class HpuGaudi2FP8SharedExpertMLP(nn.Module):
    """Per-channel Gaudi2 Safe FP8 shared expert SwiGLU MLP."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        fp8_max: float = GAUDI2_FP8_MAX,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_up_proj = HpuGaudi2FP8Linear(
            self.hidden_size,
            2 * self.intermediate_size,
            shard_offsets={
                0: (0, self.intermediate_size),
                1: (self.intermediate_size, self.intermediate_size),
            },
            fp8_max=fp8_max,
            return_bias=False,
        )
        self.down_proj = HpuGaudi2FP8Linear(
            self.intermediate_size,
            self.hidden_size,
            fp8_max=fp8_max,
            return_bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.gate_up_proj(x)
        gate, up = gu.chunk(2, dim=-1)
        act = (F.silu(gate.float()) * up.float()).to(x.dtype)
        return self.down_proj(act)


class HpuGaudi2FP8Experts(nn.Module):
    """256-expert Gaudi2 Safe FP8 routed MoE with decode/prefill hybrid dispatch.

    - ``T <= gather_max_tokens`` (default 32): executes BOTH up/gate and down
      GEMMs in native Gaudi2 FP8 via :func:`gather_silu_gaudi2_fp8_moe`.
    - ``T > gather_max_tokens`` (prefill on HPU): dispatches to Habana's fused
      ``VllmMixtureOfExpertsOpFP8PerChannel`` kernel.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        *,
        fp8_max: float = GAUDI2_FP8_MAX,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.fp8_max = float(fp8_max)
        self.gather_max_tokens = int(
            os.environ.get("VLLM_QWEN4_FP8_MOE_GATHER_MAX_TOKENS", "32")
        )

        # Parameter names match checkpoint keys directly (zero copy / zero rename).
        self.gate_up_proj = nn.Parameter(
            torch.empty(
                self.num_experts,
                2 * self.intermediate_size,
                self.hidden_size,
                dtype=torch.float8_e4m3fn,
            ),
            requires_grad=False,
        )
        self.gate_up_proj_scale_inv = nn.Parameter(
            torch.ones(self.num_experts, 2 * self.intermediate_size, dtype=torch.float32),
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            torch.empty(
                self.num_experts,
                self.hidden_size,
                self.intermediate_size,
                dtype=torch.float8_e4m3fn,
            ),
            requires_grad=False,
        )
        self.down_proj_scale_inv = nn.Parameter(
            torch.ones(self.num_experts, self.hidden_size, dtype=torch.float32),
            requires_grad=False,
        )

        # Stored in a 1-element list (not a child nn.Module) so .to() does not
        # traverse/re-copy per-expert views; bound after .to("hpu") by
        # prepare_fp8_moe_op().
        self._moe_op_box: list[Any] | None = None

    def prepare_fp8_moe_op(self) -> bool:
        """Bind Habana VllmMixtureOfExpertsOpFP8PerChannel views on HPU for prefill."""
        if self.gate_up_proj.device.type != "hpu":
            self._moe_op_box = None
            return False
        from vllm_gaudi.extension.ops import VllmMixtureOfExpertsOpFP8PerChannel

        moe_op = VllmMixtureOfExpertsOpFP8PerChannel(
            global_num_experts=self.num_experts,
            num_experts=self.num_experts,
            experts_min=0,
            experts_max=self.num_experts - 1,
        )
        for i in range(self.num_experts):
            moe_op.w13_list[i].set_weight(self.gate_up_proj.data[i])
            moe_op.w13_list[i].set_scale_inv_fp8(self.gate_up_proj_scale_inv.data[i])
            moe_op.w2_list[i].set_weight(self.down_proj.data[i])
            moe_op.w2_list[i].set_scale_inv_fp8(self.down_proj_scale_inv.data[i])
        moe_op._cache_weight_lists()
        self._moe_op_box = [moe_op]
        return True

    def update_expert_map(self) -> None:
        return None

    def forward(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        if (
            x.shape[0] <= self.gather_max_tokens
            or x.device.type != "hpu"
            or self._moe_op_box is None
        ):
            return gather_silu_gaudi2_fp8_moe(
                w13_fp8=self.gate_up_proj,
                w13_scale_inv=self.gate_up_proj_scale_inv,
                w2_fp8=self.down_proj,
                w2_scale_inv=self.down_proj_scale_inv,
                x=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                ep_rank=0,
                fp8_max=self.fp8_max,
            )
        return self._moe_op_box[0](
            x,
            topk_ids,
            topk_weights,
            permuted_weights=True,
            activation="silu",
        )


class HpuGaudi2FP8SparseMoeBlock(nn.Module):
    """Qwen4 256E routed + 1 shared expert MoE block in Gaudi2 Safe Per-Channel FP8."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        fp8_max: float = GAUDI2_FP8_MAX,
        use_fp8_shared_expert: bool = False,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        params_dtype = vllm_config.model_config.dtype

        self.hidden_size = int(config.hidden_size)
        self.n_routed_experts = int(config.num_experts)
        self.n_logical_experts = self.n_routed_experts
        self.n_redundant_experts = 0
        self.n_physical_experts = self.n_routed_experts
        self.n_local_physical_experts = self.n_routed_experts
        self.top_k = int(config.num_experts_per_tok)
        self.renormalize = bool(getattr(config, "norm_topk_prob", True))
        self.fp8_max = float(fp8_max)

        # Router & shared expert gate stay lossless BF16.
        self.gate = ReplicatedLinear(
            self.hidden_size,
            self.n_routed_experts,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
        self.shared_expert_gate = ReplicatedLinear(
            self.hidden_size,
            1,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=f"{prefix}.shared_expert_gate",
        )
        shared_inter = int(getattr(config, "shared_expert_intermediate_size", 0) or 0)
        if shared_inter <= 0:
            self.shared_expert: nn.Module | None = None
        elif use_fp8_shared_expert:
            self.shared_expert = HpuGaudi2FP8SharedExpertMLP(
                hidden_size=self.hidden_size,
                intermediate_size=shared_inter,
                fp8_max=self.fp8_max,
            )
        else:
            self.shared_expert = HpuBF16SharedExpertMLP(
                hidden_size=self.hidden_size,
                intermediate_size=shared_inter,
                params_dtype=params_dtype,
            )
        self.experts = HpuGaudi2FP8Experts(
            num_experts=self.n_routed_experts,
            hidden_size=self.hidden_size,
            intermediate_size=int(config.moe_intermediate_size),
            fp8_max=self.fp8_max,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, orig_shape[-1])

        router_logits, _ = self.gate(x)
        routing_weights = F.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids = torch.topk(routing_weights, k=self.top_k, dim=-1)
        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        topk_weights = topk_weights.to(x.dtype)

        routed_out = self.experts(x, topk_ids, topk_weights)

        if self.shared_expert is not None:
            shared_out = self.shared_expert(x)
            se_gate, _ = self.shared_expert_gate(x)
            shared_out = (shared_out.float() * torch.sigmoid(se_gate.float())).to(x.dtype)
            out = routed_out + shared_out
        else:
            out = routed_out

        return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Pure-torch / HPU-safe building blocks
# ---------------------------------------------------------------------------
class HpuGemmaRMSNorm(nn.Module):
    """Pure-torch Gemma-style RMSNorm: ``x_norm * (1 + weight)`` in FP32."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.variance_epsilon = float(eps)
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        var = xf.square().mean(dim=-1, keepdim=True)
        normed = xf * torch.rsqrt(var + self.variance_epsilon)
        return (normed * (1.0 + self.weight.float())).to(orig_dtype)


class HpuGroupedGemmaRMSNorm(nn.Module):
    """Per-group Gemma-style RMSNorm over ``[..., G * D]``."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        group_size: int | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by "
                f"group_size ({group_size})"
            )
        self.variance_epsilon = float(eps)
        self.eps = float(eps)
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        xf = hidden_states.float()
        if self.group_size is None:
            variance = xf.square().mean(dim=-1, keepdim=True)
            normalized = xf * torch.rsqrt(variance + self.variance_epsilon)
        else:
            num_groups = xf.shape[-1] // self.group_size
            grouped = xf.unflatten(-1, (num_groups, self.group_size))
            variance = grouped.square().mean(dim=-1, keepdim=True)
            normalized = (grouped * torch.rsqrt(variance + self.variance_epsilon)).flatten(-2)
        return (normalized * (1.0 + self.weight.float())).to(input_dtype)


class HpuGatedResidual(nn.Module):
    """Learnable low-rank Gated HyperConnection matching Qwen4Exp checkpoints."""

    def __init__(
        self,
        hc_count: int,
        hidden_size: int,
        hc_lowrank: int,
        rms_norm_eps: float = 1e-6,
        params_dtype: torch.dtype = torch.bfloat16,
        use_mix: bool = True,
        use_combine: bool = True,
        use_gaudi2_fp8: bool = False,
        fp8_max: float = GAUDI2_FP8_MAX,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.hc_lowrank = int(hc_lowrank)
        self.hyper_hidden_size = self.hc_count * self.hidden_size
        self.use_mix = use_mix
        self.use_combine = use_combine
        self.use_gaudi2_fp8 = bool(use_gaudi2_fp8)

        self.hc_norm = HpuGroupedGemmaRMSNorm(
            self.hyper_hidden_size,
            eps=rms_norm_eps,
            group_size=self.hidden_size,
            dtype=params_dtype,
        )
        if use_mix:
            if self.use_gaudi2_fp8:
                self.input_mix_weight_down: nn.Module = HpuGaudi2FP8Linear(
                    self.hyper_hidden_size,
                    self.hc_lowrank,
                    fp8_max=fp8_max,
                    return_bias=False,
                )
                self.input_mix_weight_up: nn.Module = HpuGaudi2FP8Linear(
                    self.hc_lowrank,
                    self.hyper_hidden_size,
                    fp8_max=fp8_max,
                    return_bias=False,
                )
            else:
                self.input_mix_weight_down = nn.Linear(
                    self.hyper_hidden_size,
                    self.hc_lowrank,
                    bias=False,
                    dtype=params_dtype,
                )
                self.input_mix_weight_up = nn.Linear(
                    self.hc_lowrank,
                    self.hyper_hidden_size,
                    bias=False,
                    dtype=params_dtype,
                )
        if use_combine:
            self.block_inject_weight = nn.Linear(
                self.hyper_hidden_size,
                self.hc_count,
                bias=False,
                dtype=params_dtype,
            )

        # Non-persistent post-load caches populated by prepare_fused_weights().
        self.register_buffer("_hc_norm_w_p1", None, persistent=False)
        self.register_buffer("_w_down_inject", None, persistent=False)

    def _apply_mix_down(self, xn: torch.Tensor) -> torch.Tensor:
        if self.use_gaudi2_fp8:
            return self.input_mix_weight_down(xn)
        return F.linear(xn, self.input_mix_weight_down.weight)

    def _apply_mix_up(self, down: torch.Tensor) -> torch.Tensor:
        if self.use_gaudi2_fp8:
            return self.input_mix_weight_up(down)
        return F.linear(down, self.input_mix_weight_up.weight)

    def prepare_fused_weights(self) -> None:
        """Fuse down+inject projections and cache FP32 (1 + hc_norm.weight) after weight load."""
        with torch.no_grad():
            self._hc_norm_w_p1 = (
                1.0 + self.hc_norm.weight.detach().float()
            ).view(1, self.hc_count, self.hidden_size).contiguous()
            if self.use_mix and self.use_combine and not self.use_gaudi2_fp8:
                self._w_down_inject = torch.cat(
                    [
                        self.input_mix_weight_down.weight.detach(),
                        self.block_inject_weight.weight.detach(),
                    ],
                    dim=0,
                ).contiguous()
            else:
                self._w_down_inject = None

    def mix(
        self, hyper_input: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Mix HC streams -> ``(hyper_input, block_input, injection)``."""
        xn = self.hc_norm(hyper_input)
        down = F.silu(self._apply_mix_down(xn) / self.hc_count)
        gate = torch.sigmoid(self._apply_mix_up(down)).unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        mixed = (gate * xn.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
        mixed = mixed.to(hyper_input.dtype)
        injection = None
        if self.use_combine:
            injection = 2.0 * torch.sigmoid(
                F.linear(xn, self.block_inject_weight.weight) / self.hc_count
            )
        return hyper_input, mixed, injection

    def combine(
        self,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        """Inject ``block_output [..., H]`` back into ``hyper_input [..., HC*H]``."""
        residual = hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
        if injection is None:
            combined = residual + block_output.unsqueeze(-2)
        else:
            combined = residual + block_output.unsqueeze(-2) * injection.unsqueeze(-1)
        return combined.flatten(-2).to(hyper_input.dtype)

    def combine_and_mix(
        self,
        hyper_input: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self._hc_norm_w_p1 is not None and self.use_mix:
            orig_dtype = hyper_input.dtype
            lead_shape = hyper_input.shape[:-1]
            x_grp = hyper_input.reshape(-1, self.hc_count, self.hidden_size)
            if prev_block_output is not None:
                bo = prev_block_output.reshape(-1, 1, self.hidden_size)
                if prev_injection is None:
                    x_grp = (x_grp + bo).to(orig_dtype)
                else:
                    inj = prev_injection.reshape(-1, self.hc_count, 1)
                    x_grp = (x_grp + bo * inj).to(orig_dtype)
            xf = x_grp.float()
            var = xf.square().mean(dim=-1, keepdim=True)
            xn_grp = (
                xf * torch.rsqrt(var + self.hc_norm.variance_epsilon) * self._hc_norm_w_p1
            ).to(orig_dtype)
            xn = xn_grp.reshape(-1, self.hyper_hidden_size)
            inv_hc = 1.0 / self.hc_count
            if self._w_down_inject is not None:
                di = F.linear(xn, self._w_down_inject) * inv_hc
                down = F.silu(di[:, : self.hc_lowrank])
                inj_out: torch.Tensor | None = 2.0 * torch.sigmoid(di[:, self.hc_lowrank :])
            else:
                down = F.silu(self._apply_mix_down(xn) * inv_hc)
                inj_out = (
                    2.0 * torch.sigmoid(F.linear(xn, self.block_inject_weight.weight) * inv_hc)
                    if self.use_combine
                    else None
                )
            gate = torch.sigmoid(self._apply_mix_up(down)).view(
                -1, self.hc_count, self.hidden_size
            )
            mixed = (gate * xn_grp).mean(dim=1).to(orig_dtype)
            return (
                x_grp.reshape(*lead_shape, self.hyper_hidden_size),
                mixed.reshape(*lead_shape, self.hidden_size),
                inj_out.reshape(*lead_shape, self.hc_count) if inj_out is not None else None,
            )
        if prev_block_output is not None:
            hyper_input = self.combine(hyper_input, prev_block_output, prev_injection)
        return self.mix(hyper_input)

    def forward(
        self,
        hyper_input: torch.Tensor,
        prev_block_output: torch.Tensor | None = None,
        prev_injection: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        return self.combine_and_mix(hyper_input, prev_block_output, prev_injection)


def prepare_qwen4_hc_weights(model: nn.Module) -> int:
    """Post-load Qwen4 prep: fuse HyperConnections and bind FP8 MoE prefill ops."""
    count = 0
    fp8_moe_count = 0
    for module in model.modules():
        if isinstance(module, HpuGatedResidual):
            module.prepare_fused_weights()
            count += 1
        elif isinstance(module, HpuGaudi2FP8Experts):
            if module.prepare_fp8_moe_op():
                fp8_moe_count += 1
    if fp8_moe_count > 0:
        logger.info(
            "Prepared Qwen4 Gaudi2 Safe FP8: %d HC mixers, %d FP8 MoE prefill ops bound",
            count,
            fp8_moe_count,
        )
    return count


def _apply_neox_rotary_native(
    x_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Pure-torch NeoX rotary rotation on ``x_rot [..., H, rot_dim]``."""
    x1, x2 = torch.chunk(x_rot, 2, dim=-1)
    # Broadcast cos/sin [..., 1, rot_dim/2] across heads.
    if cos.ndim == x1.ndim - 1:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return torch.cat((o1, o2), dim=-1)


def apply_hpu_mrope(
    rotary_emb: nn.Module,
    positions: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Apply exact 1D or interleaved 3D MRoPE to ``tensor [T, H, D]`` on HPU/CPU.

    Safe against ``-1`` padded positions and usable for both main attention
    (``head_dim=256``) and QSA indexer (``head_dim=128``) sharing the same
    ``rotary_dim=64`` cos/sin table.
    """
    rotary_dim = int(rotary_emb.rotary_dim)
    safe_pos = positions.clamp_min(0).long()
    is_mrope_3d = (
        safe_pos.ndim == 2
        and safe_pos.shape[0] == 3
        and safe_pos.shape[1] == tensor.shape[0]
    )
    if not is_mrope_3d:
        safe_pos = safe_pos.reshape(-1)
    cache = rotary_emb._match_cos_sin_cache_dtype(tensor)
    cos_sin = cache[safe_pos]
    cos, sin = cos_sin.chunk(2, dim=-1)
    if is_mrope_3d:
        mrope_section = getattr(rotary_emb, "mrope_section", None)
        if mrope_section:
            if getattr(rotary_emb, "mrope_interleaved", False):
                cos = apply_interleaved_rope(cos, mrope_section)
                sin = apply_interleaved_rope(sin, mrope_section)
            else:
                cos = torch.cat(
                    [m[i] for i, m in enumerate(cos.split(mrope_section, dim=-1))],
                    dim=-1,
                )
                sin = torch.cat(
                    [m[i] for i, m in enumerate(sin.split(mrope_section, dim=-1))],
                    dim=-1,
                )
        else:
            cos = cos[0]
            sin = sin[0]

    x_rot = tensor[..., :rotary_dim]
    x_pass = tensor[..., rotary_dim:]
    rotated = _apply_neox_rotary_native(x_rot, cos, sin)
    if x_pass.shape[-1] == 0:
        return rotated
    return torch.cat((rotated, x_pass), dim=-1)


# ---------------------------------------------------------------------------
# Dynamo-disabled in-place state helpers (HPU torch.compile drops in-place
# index_copy_ on aliased state tensors unless wrapped outside compiled graphs)
# ---------------------------------------------------------------------------
@torch._dynamo.disable
def _save_state_rows(
    passthrough: torch.Tensor,
    state_buf: torch.Tensor,
    store_indices: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    safe_idx = torch.remainder(store_indices, state_buf.shape[0]).long()
    state_buf.index_copy_(0, safe_idx, values.to(device=state_buf.device, dtype=state_buf.dtype))
    return passthrough


@torch._dynamo.disable
def _save_cache_slots(
    passthrough: torch.Tensor,
    cache_buf: torch.Tensor,
    slots: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    cache_buf.index_copy_(0, slots.long(), values.to(device=cache_buf.device, dtype=cache_buf.dtype))
    return passthrough


def _save_qsa_state_bundle(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_slots: torch.Tensor,
    k_val: torch.Tensor,
    v_val: torch.Tensor,
    comp_cache: torch.Tensor,
    comp_slots: torch.Tensor | None,
    comp_val: torch.Tensor | None,
    raw_ring: torch.Tensor,
    pos_ring: torch.Tensor,
    store_slots: torch.Tensor,
    new_ring_k: torch.Tensor,
    new_ring_p: torch.Tensor,
) -> None:
    """Persist all 5 QSA paged/ring cache updates inside the compiled graph.

    Running ``index_copy_`` inside ``torch.compile`` (on cache tensors passed
    from ``_extract_qsa_context``) compiles to true in-place HPU scatter
    (~0.08 ms/layer vs ~2.6 ms/layer full-cache copy in eager mode).
    """
    slots_l = kv_slots.long()
    key_cache.index_copy_(0, slots_l, k_val.to(device=key_cache.device, dtype=key_cache.dtype))
    value_cache.index_copy_(0, slots_l, v_val.to(device=value_cache.device, dtype=value_cache.dtype))
    if comp_slots is not None and comp_val is not None:
        comp_cache.index_copy_(
            0, comp_slots.long(), comp_val.to(device=comp_cache.device, dtype=comp_cache.dtype)
        )
    safe_store = torch.remainder(store_slots.reshape(-1), raw_ring.shape[0]).long()
    raw_ring.index_copy_(
        0,
        safe_store,
        new_ring_k.reshape(-1, raw_ring.shape[1], raw_ring.shape[2]).to(
            device=raw_ring.device, dtype=raw_ring.dtype
        ),
    )
    pos_ring.index_copy_(
        0,
        safe_store,
        new_ring_p.reshape(-1, pos_ring.shape[1], pos_ring.shape[2]).to(
            device=pos_ring.device, dtype=pos_ring.dtype
        ),
    )


# ---------------------------------------------------------------------------
# PLE (Position-Learning Enhancement / Engram) with Host RAM Async Prefetch
# ---------------------------------------------------------------------------
class HpuQwen4MoeNGramEmbedding(nn.Module):
    """N-gram embedding table for Qwen4 PLE with Host RAM / HBM storage.

    Default ``VLLM_QWEN4_PLE_MODE=cpu`` keeps the 128-shard BF16 table
    (``~38.15 GiB``) in Host RAM as an unregistered CPU tensor (so moving the
    model to HPU never allocates 38 GiB in HBM), hashes tokens on CPU, runs
    multi-threaded ``torch.index_select`` in a background thread overlapped
    with Layer 0, and transfers only ``[T, 2048]`` BF16 per step to HPU.
    """

    _MASK64 = (1 << 64) - 1
    _SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
    _SPLITMIX_M1 = 0xBF58476D1CE4E5B9
    _SPLITMIX_M2 = 0x94D049BB133111EB
    _PLE_LAYER_PRIME = 10007

    @classmethod
    def _splitmix64(cls, value: int) -> int:
        value = (value + cls._SPLITMIX_GAMMA) & cls._MASK64
        value = ((value ^ (value >> 30)) * cls._SPLITMIX_M1) & cls._MASK64
        value = ((value ^ (value >> 27)) * cls._SPLITMIX_M2) & cls._MASK64
        return (value ^ (value >> 31)) & cls._MASK64

    @staticmethod
    def _is_prime_64(value: int) -> bool:
        if value < 2:
            return False
        for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            if value % prime == 0:
                return value == prime
        exponent = value - 1
        shifts = 0
        while exponent % 2 == 0:
            exponent //= 2
            shifts += 1
        for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
            if base % value == 0:
                continue
            witness = pow(base, exponent, value)
            if witness in (1, value - 1):
                continue
            for _ in range(shifts - 1):
                witness = pow(witness, 2, value)
                if witness == value - 1:
                    break
            else:
                return False
        return True

    @classmethod
    def _nth_prime_after(cls, start: int, count: int) -> int:
        prime = int(start)
        for _ in range(count):
            candidate = prime + 1
            if candidate <= 2:
                prime = 2
                continue
            if candidate % 2 == 0:
                candidate += 1
            while not cls._is_prime_64(candidate):
                candidate += 2
            prime = candidate
        return prime

    @classmethod
    def _make_layer_multipliers(
        cls,
        *,
        ngram_size: int,
        unigram_vocab_size: int,
        seed: int,
        ple_dense_layer_id: int,
    ) -> list[int]:
        max_multiplier = ((1 << 63) - 1) // unigram_vocab_size
        half_bound = max(1, max_multiplier // 2)
        base_seed = seed + cls._PLE_LAYER_PRIME * ple_dense_layer_id
        multipliers = []
        for index in range(ngram_size):
            value = base_seed + cls._SPLITMIX_GAMMA * (index + 1)
            multipliers.append(2 * (cls._splitmix64(value) % half_bound) + 1)
        return multipliers

    @classmethod
    def _make_vocab_layout(
        cls,
        *,
        ngram_vocab_size_base: int,
        ngram_heads: int,
        ple_dense_layer_id: int,
    ) -> tuple[list[int], list[int], int]:
        sizes: list[int] = []
        offsets: list[int] = []
        offset = 0
        for local_head in range(ngram_heads):
            global_head = ple_dense_layer_id * ngram_heads + local_head
            size = cls._nth_prime_after(ngram_vocab_size_base - 1, global_head + 1)
            sizes.append(size)
            offsets.append(offset)
            offset += size
        return sizes, offsets, offset

    def __init__(
        self,
        config: Any,
        embedding_dim: int,
        ple_dense_layer_id: int,
        params_dtype: torch.dtype = torch.bfloat16,
        ple_mode: str | None = None,
        use_gaudi2_fp8_ple: bool = False,
    ) -> None:
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.ngram_size = int(config.ngram_size)
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.embedding_dim % self.ngram_heads != 0:
            raise ValueError(
                f"ple_embed_dim ({self.embedding_dim}) must be divisible by "
                f"ngram_heads ({self.ngram_heads})"
            )
        self.head_dim = self.embedding_dim // self.ngram_heads
        self.eos_token_id = int(
            getattr(config, "eos_token_id", 0)
            if not isinstance(getattr(config, "eos_token_id", 0), (list, tuple))
            else config.eos_token_id[0]
        )
        self.unigram_vocab_size = int(config.vocab_size)
        self.split_ngram_parts = int(getattr(config, "split_ngram_parts", 128))
        self.params_dtype = params_dtype
        self.use_gaudi2_fp8_ple = bool(use_gaudi2_fp8_ple)
        self._table_dtype = torch.float8_e4m3fn if self.use_gaudi2_fp8_ple else params_dtype
        raw_mode = (ple_mode or os.environ.get("VLLM_QWEN4_PLE_MODE", "auto")).strip().lower()
        if raw_mode in ("", "auto"):
            self.ple_mode = "hbm" if self.use_gaudi2_fp8_ple else "cpu"
        elif raw_mode in ("cpu", "hbm"):
            self.ple_mode = raw_mode
        else:
            logger.warning(
                "Unsupported VLLM_QWEN4_PLE_MODE=%s; falling back to %s",
                raw_mode,
                "hbm" if self.use_gaudi2_fp8_ple else "cpu",
            )
            self.ple_mode = "hbm" if self.use_gaudi2_fp8_ple else "cpu"

        multipliers = self._make_layer_multipliers(
            ngram_size=self.ngram_size,
            unigram_vocab_size=self.unigram_vocab_size,
            seed=int(getattr(config, "seed", 1234)),
            ple_dense_layer_id=ple_dense_layer_id,
        )
        sizes, offsets, total_vocab_size = self._make_vocab_layout(
            ngram_vocab_size_base=int(config.ngram_vocab_size_base),
            ngram_heads=self.ngram_heads,
            ple_dense_layer_id=ple_dense_layer_id,
        )
        divisor = int(getattr(config, "make_ngram_vocab_size_divisible_by", 512))
        self.org_vocab_size = ((total_vocab_size + divisor - 1) // divisor) * divisor
        self.shard_size = (
            self.org_vocab_size + self.split_ngram_parts - 1
        ) // self.split_ngram_parts

        self.register_buffer(
            "layer_multipliers",
            torch.tensor(multipliers, dtype=torch.int64),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(sizes, dtype=torch.int64),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(offsets, dtype=torch.int64),
            persistent=True,
        )

        # CPU copies for zero-D2H host hashing.
        self._multipliers_cpu = torch.tensor(multipliers, dtype=torch.int64, device="cpu")
        self._sizes_cpu = torch.tensor(sizes, dtype=torch.int64, device="cpu")
        self._offsets_cpu = torch.tensor(offsets, dtype=torch.int64, device="cpu")
        self._ngram_orders_cpu = (
            torch.arange(self.ngram_heads, dtype=torch.int64, device="cpu")
            // self.heads_per_ngram
            + 2
        )

        # Unregistered CPU table (never moved to HPU by .to()) or HBM parameter.
        self._cpu_weight: torch.Tensor | None = None
        self.hbm_weight: nn.Parameter | None = None
        self.register_buffer(
            "shard_scales",
            torch.ones(self.split_ngram_parts, dtype=torch.float32),
            persistent=True,
        )
        self._shard_scales_cpu = torch.ones(
            self.split_ngram_parts, dtype=torch.float32, device="cpu"
        )
        if self.ple_mode == "hbm":
            logger.info(
                "Allocating Qwen4 PLE table in HBM: shape=(%d, %d), dtype=%s (%.2f GiB)",
                self.org_vocab_size,
                self.head_dim,
                self._table_dtype,
                self.org_vocab_size * self.head_dim * self._table_dtype.itemsize / (1024**3),
            )
            self.hbm_weight = nn.Parameter(
                torch.empty(self.org_vocab_size, self.head_dim, dtype=self._table_dtype),
                requires_grad=False,
            )

        # Per-slot n-gram token history on CPU: [num_slots, context_len] int64.
        self._history_cpu: torch.Tensor | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._pending_future: Future[torch.Tensor] | None = None

    def _ensure_cpu_table(self) -> torch.Tensor:
        if self._cpu_weight is None:
            logger.info(
                "Allocating Qwen4 PLE table in Host RAM: shape=(%d, %d), dtype=%s (%.2f GiB)",
                self.org_vocab_size,
                self.head_dim,
                self._table_dtype,
                self.org_vocab_size * self.head_dim * self._table_dtype.itemsize / (1024**3),
            )
            self._cpu_weight = torch.zeros(
                self.org_vocab_size,
                self.head_dim,
                dtype=self._table_dtype,
                device="cpu",
            )
        return self._cpu_weight

    def _ensure_history(self, num_slots: int) -> torch.Tensor:
        min_slots = max(int(num_slots), 16)
        if self._history_cpu is None or self._history_cpu.shape[0] < min_slots:
            new_hist = torch.full(
                (min_slots, self.context_len),
                self.eos_token_id,
                dtype=torch.int64,
                device="cpu",
            )
            if self._history_cpu is not None:
                new_hist[: self._history_cpu.shape[0]].copy_(self._history_cpu)
            self._history_cpu = new_hist
        return self._history_cpu

    def _sync_hash_buffers_cpu(self) -> None:
        self._multipliers_cpu = self.layer_multipliers.detach().to(device="cpu", dtype=torch.int64)
        self._sizes_cpu = self.ngram_heads_vocab_sizes.detach().to(device="cpu", dtype=torch.int64)
        self._offsets_cpu = self.ngram_heads_offsets.detach().to(device="cpu", dtype=torch.int64)

    def compute_ngram_ids_cpu(
        self,
        token_ids_cpu: torch.Tensor,
        query_lens_cpu: torch.Tensor | None,
        load_slots_cpu: torch.Tensor | None,
        store_slots_cpu: torch.Tensor | None,
        has_init_cpu: torch.Tensor | None,
        num_slots: int,
    ) -> torch.Tensor:
        """Compute exact Qwen4 n-gram IDs ``[T, ngram_heads]`` on CPU and update history.

        Matches ``vllm.models.qwen4_exp.common.ops.ple._ple_ngram_ids_kernel``:
        ``offset[h] + ((xor_i(token[t-i] * multiplier[i])) % size[h])`` using
        signed int64 wrapping products and Euclidean ``torch.remainder``.
        """
        if token_ids_cpu.ndim == 1:
            token_ids_2d = token_ids_cpu.unsqueeze(0)
        else:
            token_ids_2d = token_ids_cpu
        bsz, seq_len = token_ids_2d.shape
        total_tokens = bsz * seq_len

        history = self._ensure_history(num_slots)
        hist_cap = history.shape[0]
        eos = self.eos_token_id
        ctx_len = self.context_len

        # Snapshot incoming contexts before writing any store slot (avoid RAW hazard).
        contexts = torch.full((bsz, ctx_len), eos, dtype=torch.int64, device="cpu")
        if load_slots_cpu is not None:
            load_list = load_slots_cpu.reshape(-1).tolist()
            has_init_list = (
                has_init_cpu.reshape(-1).tolist()
                if has_init_cpu is not None
                else [True] * bsz
            )
            for b in range(bsz):
                slot = int(load_list[b]) if b < len(load_list) else -1
                use_init = bool(has_init_list[b]) if b < len(has_init_list) else False
                if use_init and 0 < slot < hist_cap:
                    contexts[b].copy_(history[slot])

        q_lens = (
            query_lens_cpu.reshape(-1).tolist()
            if query_lens_cpu is not None
            else [seq_len] * bsz
        )

        # Build [B, ctx_len + seq_len] sequence tensor with safe non-negative token IDs.
        tok_clamped = torch.where(
            token_ids_2d >= 0,
            token_ids_2d.to(torch.int64),
            torch.full_like(token_ids_2d, eos, dtype=torch.int64),
        )
        full_seq = torch.cat([contexts, tok_clamped], dim=1)  # [B, ctx_len + L]

        # Update per-slot history from each real request's actual tail.
        # In speculative decode mode, store_slots_cpu has shape [B, S] and each
        # token position t receives its own snapshot for exact rollback.
        if store_slots_cpu is not None:
            if store_slots_cpu.ndim == 2 and store_slots_cpu.shape[0] == bsz:
                store_2d = store_slots_cpu.tolist()
                for b in range(bsz):
                    ql = int(q_lens[b]) if b < len(q_lens) else seq_len
                    lim = min(ql, seq_len, len(store_2d[b]))
                    for t in range(lim):
                        slot = int(store_2d[b][t])
                        if 0 < slot < hist_cap:
                            end_idx = ctx_len + t + 1
                            history[slot].copy_(full_seq[b, end_idx - ctx_len : end_idx])
            else:
                store_list = store_slots_cpu.reshape(-1).tolist()
                for b in range(bsz):
                    ql = int(q_lens[b]) if b < len(q_lens) else seq_len
                    slot = int(store_list[b]) if b < len(store_list) else -1
                    if ql > 0 and 0 < slot < hist_cap:
                        end_idx = ctx_len + min(ql, seq_len)
                        history[slot].copy_(full_seq[b, end_idx - ctx_len : end_idx])

        # Vectorized n-gram hash across [B, L] with EOS boundary clamping.
        mult = self._multipliers_cpu
        sizes = self._sizes_cpu
        offsets = self._offsets_cpu
        orders = self._ngram_orders_cpu  # [H] in {2, 3, ...}

        curr = full_seq[:, ctx_len:]  # [B, L]
        # [B, L, 1] -> broadcast over [H]
        mixed = (curr * mult[0]).unsqueeze(-1).expand(bsz, seq_len, self.ngram_heads).clone()
        crossed = torch.zeros((bsz, seq_len), dtype=torch.bool, device="cpu")
        eos_tensor = torch.tensor(eos, dtype=torch.int64, device="cpu")
        for shift in range(1, self.ngram_size):
            cand = full_seq[:, ctx_len - shift : ctx_len + seq_len - shift]
            cand = torch.where(crossed, eos_tensor, cand)
            crossed = crossed | (cand == eos)
            term = (cand * mult[shift]).unsqueeze(-1)
            active_heads = (orders > shift).view(1, 1, self.ngram_heads)
            mixed = torch.bitwise_xor(mixed, torch.where(active_heads, term, 0))

        # Euclidean remainder matching Triton/PyTorch semantics on signed int64 overflow.
        ids = torch.remainder(mixed, sizes.view(1, 1, -1)) + offsets.view(1, 1, -1)
        return ids.reshape(total_tokens, self.ngram_heads)

    def _gather_cpu(self, ngram_ids_cpu: torch.Tensor) -> torch.Tensor:
        table = self._ensure_cpu_table()
        flat_ids = ngram_ids_cpu.reshape(-1).clamp(0, table.shape[0] - 1)
        rows = torch.index_select(table, 0, flat_ids)
        if self.use_gaudi2_fp8_ple:
            shard_ids = torch.div(flat_ids, self.shard_size, rounding_mode="floor").clamp(
                0, self._shard_scales_cpu.shape[0] - 1
            )
            scales = self._shard_scales_cpu.index_select(0, shard_ids).unsqueeze(-1)
            rows = (rows.to(torch.float32) * scales).to(self.params_dtype)
        return rows.reshape(ngram_ids_cpu.shape[0], self.embedding_dim)

    @torch._dynamo.disable
    def start_prefetch(
        self,
        token_ids_cpu: torch.Tensor,
        query_lens_cpu: torch.Tensor | None,
        load_slots_cpu: torch.Tensor | None,
        store_slots_cpu: torch.Tensor | None,
        has_init_cpu: torch.Tensor | None,
        num_slots: int,
    ) -> None:
        """Launch CPU hashing + table gather on background thread (overlaps Layer 0)."""
        if self.ple_mode != "cpu":
            return
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="qwen4_ple"
            )

        def _work() -> torch.Tensor:
            ids = self.compute_ngram_ids_cpu(
                token_ids_cpu=token_ids_cpu,
                query_lens_cpu=query_lens_cpu,
                load_slots_cpu=load_slots_cpu,
                store_slots_cpu=store_slots_cpu,
                has_init_cpu=has_init_cpu,
                num_slots=num_slots,
            )
            return self._gather_cpu(ids)

        self._pending_future = self._executor.submit(_work)

    @torch._dynamo.disable
    def lookup(
        self,
        target_device: torch.device,
        target_dtype: torch.dtype,
        token_ids_cpu: torch.Tensor,
        query_lens_cpu: torch.Tensor | None,
        load_slots_cpu: torch.Tensor | None,
        store_slots_cpu: torch.Tensor | None,
        has_init_cpu: torch.Tensor | None,
        num_slots: int,
    ) -> torch.Tensor:
        """Return ``[T, embedding_dim]`` embeddings on ``target_device``."""
        if self.ple_mode == "cpu":
            if self._pending_future is not None:
                emb_cpu = self._pending_future.result()
                self._pending_future = None
            else:
                ids = self.compute_ngram_ids_cpu(
                    token_ids_cpu=token_ids_cpu,
                    query_lens_cpu=query_lens_cpu,
                    load_slots_cpu=load_slots_cpu,
                    store_slots_cpu=store_slots_cpu,
                    has_init_cpu=has_init_cpu,
                    num_slots=num_slots,
                )
                emb_cpu = self._gather_cpu(ids)
            return emb_cpu.to(device=target_device, dtype=target_dtype, non_blocking=True)

        # HBM mode (direct 2.45 TB/s HBM gather; supports both BF16 and Gaudi2 Safe FP8 PLE).
        assert self.hbm_weight is not None
        ids = self.compute_ngram_ids_cpu(
            token_ids_cpu=token_ids_cpu,
            query_lens_cpu=query_lens_cpu,
            load_slots_cpu=load_slots_cpu,
            store_slots_cpu=store_slots_cpu,
            has_init_cpu=has_init_cpu,
            num_slots=num_slots,
        ).to(device=target_device, non_blocking=True)
        flat_ids = ids.reshape(-1).clamp(0, self.hbm_weight.shape[0] - 1)
        rows = torch.index_select(self.hbm_weight, 0, flat_ids)
        if self.use_gaudi2_fp8_ple:
            shard_ids = torch.div(flat_ids, self.shard_size, rounding_mode="floor").clamp(
                0, self.shard_scales.shape[0] - 1
            )
            scales = self.shard_scales.index_select(0, shard_ids).unsqueeze(-1)
            rows = (rows.to(torch.float32) * scales).to(dtype=target_dtype)
        else:
            rows = rows.to(dtype=target_dtype)
        return rows.reshape(ids.shape[0], self.embedding_dim)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        persistent_buffers = {
            "layer_multipliers": self.layer_multipliers,
            "ngram_heads_offsets": self.ngram_heads_offsets,
            "ngram_heads_vocab_sizes": self.ngram_heads_vocab_sizes,
        }
        loaded: set[str] = set()
        shard_prefix = "ngram_embedding.shard_"

        for name, loaded_weight in weights:
            leaf = name.rsplit(".", 1)[-1]
            if leaf.startswith("hashstats_") or leaf == "token_lookup":
                continue
            if name in persistent_buffers:
                buf = persistent_buffers[name]
                if buf.shape != loaded_weight.shape:
                    raise ValueError(
                        f"PLE buffer {name} shape mismatch: expected "
                        f"{tuple(buf.shape)}, got {tuple(loaded_weight.shape)}"
                    )
                with torch.no_grad():
                    buf.copy_(loaded_weight.to(device=buf.device, dtype=buf.dtype))
                loaded.add(name)
                continue
            if name.startswith(shard_prefix) and name.endswith(".weight_scale"):
                shard_text = name[len(shard_prefix) : -len(".weight_scale")]
                if not shard_text.isdigit():
                    continue
                shard_idx = int(shard_text)
                if 0 <= shard_idx < self.shard_scales.shape[0]:
                    s_val = float(loaded_weight.reshape(-1)[0].item())
                    with torch.no_grad():
                        self.shard_scales[shard_idx].fill_(s_val)
                        self._shard_scales_cpu[shard_idx] = s_val
                loaded.add(name)
                loaded.add("shard_scales")
                continue
            if name.startswith(shard_prefix) and name.endswith(".weight"):
                shard_text = name[len(shard_prefix) : -len(".weight")]
                if not shard_text.isdigit():
                    continue
                shard_idx = int(shard_text)
                start = shard_idx * self.shard_size
                rows = loaded_weight.shape[0]
                end = start + rows
                if self.ple_mode == "cpu":
                    table = self._ensure_cpu_table()
                    if end > table.shape[0]:
                        # Grow table if checkpoint shard count rounds slightly above estimate.
                        grown = torch.zeros(
                            end, self.head_dim, dtype=table.dtype, device="cpu"
                        )
                        grown[: table.shape[0]].copy_(table)
                        self._cpu_weight = grown
                        table = grown
                    with torch.no_grad():
                        table[start:end].copy_(
                            loaded_weight.to(device="cpu", dtype=table.dtype)
                        )
                else:
                    assert self.hbm_weight is not None
                    clamped_end = min(end, self.hbm_weight.shape[0])
                    copy_rows = clamped_end - start
                    if copy_rows > 0:
                        with torch.no_grad():
                            self.hbm_weight.data[start:clamped_end].copy_(
                                loaded_weight[:copy_rows].to(
                                    device=self.hbm_weight.device,
                                    dtype=self.hbm_weight.dtype,
                                )
                            )
                    loaded.add("hbm_weight")
                loaded.add(name)
                continue
            if name == "ngram_embedding.weight":
                if self.ple_mode == "cpu":
                    table = self._ensure_cpu_table()
                    with torch.no_grad():
                        table[: loaded_weight.shape[0]].copy_(
                            loaded_weight.to(device="cpu", dtype=table.dtype)
                        )
                else:
                    assert self.hbm_weight is not None
                    with torch.no_grad():
                        self.hbm_weight.data[: loaded_weight.shape[0]].copy_(
                            loaded_weight.to(
                                device=self.hbm_weight.device,
                                dtype=self.hbm_weight.dtype,
                            )
                        )
                    loaded.add("hbm_weight")
                loaded.add(name)

        self._sync_hash_buffers_cpu()
        return loaded


class HpuQwen4MoePLELayer(nn.Module):
    """Position-Learning Enhancement (Engram) layer on Layer 1."""

    def __init__(
        self,
        config: Any,
        vllm_config: VllmConfig,
        layer_idx: int,
        ple_dense_layer_id: int = 0,
        prefix: str = "",
        ple_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.ple_dense_layer_id = int(ple_dense_layer_id)
        self.prefix = prefix
        self.hidden_size = int(config.hidden_size)
        self.hc_count = int(config.hc_count)
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embed_dim = int(config.ple_embed_dim)
        self.conv_kernel_size = int(config.ple_conv_kernel_size)
        self.short_conv_dilation = int(config.ngram_size)
        self.conv_state_len = (self.conv_kernel_size - 1) * self.short_conv_dilation
        params_dtype = vllm_config.model_config.dtype
        quant_config = vllm_config.quant_config

        gaudi2_fp8_cfg = _get_gaudi2_fp8_config(vllm_config)
        use_fp8_ple = _gaudi2_fp8_flag(gaudi2_fp8_cfg, "fp8_ple", default=False)

        self.ple_embedding = HpuQwen4MoeNGramEmbedding(
            config=config,
            embedding_dim=self.ple_embed_dim,
            ple_dense_layer_id=self.ple_dense_layer_id,
            params_dtype=params_dtype,
            ple_mode=ple_mode,
            use_gaudi2_fp8_ple=use_fp8_ple,
        )
        # Keep key_proj and value_proj with checkpoint-native names.
        self.key_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.hc_hidden_size,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=f"{prefix}.key_proj",
        )
        self.value_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.hidden_size,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=f"{prefix}.value_proj",
        )
        self.norm_key = HpuGroupedGemmaRMSNorm(
            self.hc_hidden_size,
            eps=config.rms_norm_eps,
            group_size=self.hidden_size,
            dtype=params_dtype,
        )
        self.norm_query = HpuGroupedGemmaRMSNorm(
            self.hc_hidden_size,
            eps=config.rms_norm_eps,
            group_size=self.hidden_size,
            dtype=params_dtype,
        )
        self.norm_conv = HpuGroupedGemmaRMSNorm(
            self.hc_hidden_size,
            eps=config.rms_norm_eps,
            group_size=self.hidden_size,
            dtype=params_dtype,
        )
        self.conv1d = nn.Conv1d(
            self.hc_hidden_size,
            self.hc_hidden_size,
            self.conv_kernel_size,
            groups=self.hc_hidden_size,
            padding=0,
            dilation=self.short_conv_dilation,
            bias=False,
            dtype=params_dtype,
        )
        nn.init.zeros_(self.conv1d.weight)

        # Populated by maybe_set_mamba_kv_cache_groups_ids in hpu_model_runner.
        self.gdn_cache_group_idx: torch.Tensor | None = None
        self.gdn_cache_group_id_cpu: int = 0
        self._gdn_ref_layer: nn.Module | None = None
        self._conv_state: torch.Tensor | None = None

    def _get_num_slots(self) -> int:
        ref = self._gdn_ref_layer
        if ref is not None and hasattr(ref, "kv_cache") and len(ref.kv_cache) > 0:
            t = ref.kv_cache[0]
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                return int(t.shape[0])
        return 64

    @torch._dynamo.disable
    def _ensure_conv_state(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        num_slots = self._get_num_slots()
        if (
            self._conv_state is None
            or self._conv_state.shape[0] < num_slots
            or self._conv_state.device != device
        ):
            self._conv_state = torch.zeros(
                (num_slots, self.hc_hidden_size, self.conv_state_len),
                dtype=dtype,
                device=device,
            )
        return self._conv_state

    def _select_group_cpu(self, slots_cpu: torch.Tensor | None) -> torch.Tensor | None:
        if slots_cpu is None:
            return None
        if slots_cpu.ndim > 1:
            return slots_cpu[self.gdn_cache_group_id_cpu]
        return slots_cpu

    def _select_group_hpu(self, slots_hpu: torch.Tensor | None) -> torch.Tensor | None:
        if slots_hpu is None:
            return None
        if slots_hpu.ndim > 1:
            cg = self.gdn_cache_group_idx
            if cg is None:
                return slots_hpu[0]
            return slots_hpu.index_select(0, cg.view(1)).squeeze(0)
        return slots_hpu

    @torch._dynamo.disable
    def start_prefetch(
        self,
        attn_metadata: Any,
        fallback_input_ids: torch.Tensor | None = None,
    ) -> None:
        if attn_metadata is None:
            return
        tok_cpu = getattr(attn_metadata, "ple_token_ids_cpu", None)
        if tok_cpu is None:
            if fallback_input_ids is None:
                return
            tok_cpu = fallback_input_ids.detach().to(device="cpu", dtype=torch.int32)
        qlen_cpu = getattr(attn_metadata, "ple_query_lens_cpu", None)
        load_cpu = self._select_group_cpu(getattr(attn_metadata, "ple_load_slots_cpu", None))
        store_cpu = self._select_group_cpu(getattr(attn_metadata, "ple_store_slots_cpu", None))
        has_init_cpu = getattr(attn_metadata, "ple_has_init_cpu", None)
        self.ple_embedding.start_prefetch(
            token_ids_cpu=tok_cpu,
            query_lens_cpu=qlen_cpu,
            load_slots_cpu=load_cpu,
            store_slots_cpu=store_cpu,
            has_init_cpu=has_init_cpu,
            num_slots=self._get_num_slots(),
        )

    def _ple_gate(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Qwen4 PLE gate + norm_conv."""
        dtype = hidden_states.dtype
        k_n = self.norm_key(key).unflatten(-1, (self.hc_count, self.hidden_size))
        q_n = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
        # Match upstream dot / sqrt(H) -> sign * sqrt(max(|d|, 1e-6)) -> sigmoid.
        dot = (k_n.float() * q_n.float()).sum(dim=-1, keepdim=True)
        d = dot * (1.0 / math.sqrt(float(self.hidden_size)))
        g = torch.sigmoid(torch.sign(d) * torch.sqrt(d.abs().clamp_min(1e-6)))
        gated = (g * value.float().unsqueeze(-2)).flatten(-2).to(dtype)
        conv_input = self.norm_conv(gated)
        return gated, conv_input

    def _run_dilated_conv(
        self,
        conv_input: torch.Tensor,
        attn_metadata: Any,
        ple_step_meta: tuple | None = None,
    ) -> torch.Tensor:
        """Dilated causal depthwise conv1d (K=4, dilation=3, state_len=9)."""
        if ple_step_meta is not None and self._conv_state is not None:
            is_prompt, load_slots, store_slots, has_init, actual_lens, pad_mask = ple_step_meta
            conv_state = self._conv_state
            if store_slots is None:
                store_slots = load_slots
            if load_slots is None:
                return torch.zeros_like(conv_input)
        else:
            if attn_metadata is None:
                return torch.zeros_like(conv_input)
            conv_state = self._ensure_conv_state(conv_input.device, conv_input.dtype)
            load_slots = self._select_group_hpu(getattr(attn_metadata, "load_indices_tensor", None))
            store_slots = self._select_group_hpu(getattr(attn_metadata, "store_indices_tensor", None))
            if store_slots is None:
                store_slots = load_slots
            if load_slots is None:
                return torch.zeros_like(conv_input)
            is_prompt = bool(getattr(attn_metadata, "is_prompt", False))
            has_init = getattr(attn_metadata, "has_initial_states_p", None)
            actual_lens = getattr(attn_metadata, "seq_lens_tensor", None)
            pad_mask = getattr(attn_metadata, "padding_mask_flat", None)

        w = self.conv1d.weight.squeeze(1).to(dtype=conv_input.dtype)  # [C, K]
        d = self.short_conv_dilation
        sl = self.conv_state_len
        K = self.conv_kernel_size

        safe_load = torch.remainder(load_slots, conv_state.shape[0]).long()
        bsz = safe_load.numel()
        num_tokens = conv_input.shape[0]

        if not is_prompt and num_tokens == bsz:
            # Decode path: [B, C], single step per request.
            st = conv_state.index_select(0, safe_load)  # [B, C, 9]
            valid_load = (load_slots > 0).view(bsz, 1, 1)
            st = torch.where(valid_load, st, torch.zeros_like(st))

            # acc = w[:, 0]*st[..., 0] + w[:, 1]*st[..., 3] + w[:, 2]*st[..., 6] + w[:, 3]*x
            acc = conv_input.float() * w[:, K - 1].float().unsqueeze(0)
            for k in range(K - 1):
                acc = acc + st[:, :, k * d].float() * w[:, k].float().unsqueeze(0)
            conv_y = F.silu(acc.to(conv_input.dtype).float()).to(conv_input.dtype)
            conv_y = torch.where((load_slots > 0).view(bsz, 1), conv_y, torch.zeros_like(conv_y))

            new_st = torch.cat([st[:, :, 1:], conv_input.unsqueeze(-1)], dim=-1)
            safe_store = torch.remainder(store_slots, conv_state.shape[0]).long()
            conv_state.index_copy_(0, safe_store, new_st.to(device=conv_state.device, dtype=conv_state.dtype))
            return conv_y

        # Prefill path (or multi-token batch): [B, L, C] -> [B, C, L].
        seq_len = num_tokens // bsz
        x_bcl = conv_input.view(bsz, seq_len, self.hc_hidden_size).transpose(1, 2).contiguous()

        st = conv_state.index_select(0, safe_load)  # [B, C, 9]
        if has_init is not None:
            keep = has_init.bool().view(bsz) & (load_slots.reshape(bsz) > 0)
        else:
            keep = load_slots.reshape(bsz) > 0
        st = torch.where(keep.view(bsz, 1, 1), st, torch.zeros_like(st))

        seq_in = torch.cat([st, x_bcl], dim=-1)  # [B, C, 9 + L]
        conv_raw = F.conv1d(
            seq_in,
            self.conv1d.weight.to(dtype=seq_in.dtype),
            bias=None,
            stride=1,
            padding=0,
            dilation=d,
            groups=self.hc_hidden_size,
        )  # [B, C, L]
        conv_y = F.silu(conv_raw.float()).to(conv_input.dtype)
        conv_y = conv_y.transpose(1, 2).reshape(num_tokens, self.hc_hidden_size)

        # Save final 9 tokens ending at each sequence's actual query_len (not padded tail).
        # In speculative decode mode, store_slots has shape [B, S] and each
        # token position t writes its own post-token-t 9-step window.
        if not is_prompt and store_slots.ndim == 2 and store_slots.shape[0] == bsz and store_slots.shape[1] == seq_len:
            post_sts = [seq_in[:, :, t + 1 : t + 1 + sl] for t in range(seq_len)]
            all_sts = torch.stack(post_sts, dim=1).reshape(bsz * seq_len, self.hc_hidden_size, sl)
            safe_store = torch.remainder(store_slots.reshape(bsz * seq_len), conv_state.shape[0]).long()
            conv_state.index_copy_(0, safe_store, all_sts.to(device=conv_state.device, dtype=conv_state.dtype))
            return conv_y

        if actual_lens is not None and actual_lens.numel() == bsz:
            end_lens = actual_lens.long().clamp(0, seq_len)  # [B]
        else:
            end_lens = torch.full((bsz,), seq_len, dtype=torch.long, device=conv_input.device)
        # Window indices inside seq_in [0 .. 9+L-1]: [end_len .. end_len + 8]
        win_offs = torch.arange(sl, dtype=torch.long, device=conv_input.device).unsqueeze(0)
        gather_idx = (end_lens.unsqueeze(1) + win_offs).unsqueeze(1).expand(
            bsz, self.hc_hidden_size, sl
        )
        new_st = seq_in.gather(2, gather_idx)
        safe_store = torch.remainder(store_slots.reshape(-1), conv_state.shape[0]).long()
        conv_state.index_copy_(0, safe_store, new_st.to(device=conv_state.device, dtype=conv_state.dtype))

        # Mask out padded positions if padding_mask_flat is provided.
        if pad_mask is not None and pad_mask.numel() == num_tokens:
            conv_y = conv_y * pad_mask.view(num_tokens, 1).to(dtype=conv_y.dtype)
        return conv_y

    @torch._dynamo.disable
    def lookup_for_step(
        self,
        attn_metadata: Any,
        target_device: torch.device,
        target_dtype: torch.dtype,
        num_tokens: int,
        fallback_input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tok_cpu = getattr(attn_metadata, "ple_token_ids_cpu", None) if attn_metadata is not None else None
        if tok_cpu is None:
            if fallback_input_ids is not None:
                tok_cpu = fallback_input_ids.detach().to(device="cpu", dtype=torch.int32)
            else:
                tok_cpu = torch.full(
                    (num_tokens,),
                    self.ple_embedding.eos_token_id,
                    dtype=torch.int32,
                    device="cpu",
                )
        qlen_cpu = getattr(attn_metadata, "ple_query_lens_cpu", None) if attn_metadata is not None else None
        load_cpu = (
            self._select_group_cpu(getattr(attn_metadata, "ple_load_slots_cpu", None))
            if attn_metadata is not None
            else None
        )
        store_cpu = (
            self._select_group_cpu(getattr(attn_metadata, "ple_store_slots_cpu", None))
            if attn_metadata is not None
            else None
        )
        has_init_cpu = getattr(attn_metadata, "ple_has_init_cpu", None) if attn_metadata is not None else None
        return self.ple_embedding.lookup(
            target_device=target_device,
            target_dtype=target_dtype,
            token_ids_cpu=tok_cpu,
            query_lens_cpu=qlen_cpu,
            load_slots_cpu=load_cpu,
            store_slots_cpu=store_cpu,
            has_init_cpu=has_init_cpu,
            num_slots=self._get_num_slots(),
        )

    @torch._dynamo.disable
    def _lookup_ple_embeddings(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, Any]:
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        emb = self.lookup_for_step(
            attn_metadata=attn_metadata,
            target_device=hidden_states.device,
            target_dtype=hidden_states.dtype,
            num_tokens=hidden_states.shape[0],
            fallback_input_ids=input_ids,
        )
        return emb, attn_metadata

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        ple_emb: torch.Tensor | None = None,
        ple_step_meta: tuple | None = None,
    ) -> torch.Tensor:
        if ple_emb is not None:
            emb = ple_emb
            attn_metadata = None
        else:
            emb, attn_metadata = self._lookup_ple_embeddings(hidden_states, input_ids)
        key, _ = self.key_proj(emb)
        value, _ = self.value_proj(emb)
        gated, conv_input = self._ple_gate(key, value, hidden_states)
        conv_out = self._run_dilated_conv(conv_input, attn_metadata, ple_step_meta=ple_step_meta)
        ple_delta = (gated + conv_out).to(hidden_states.dtype)
        return (hidden_states.float() + ple_delta.float()).to(hidden_states.dtype)


# ---------------------------------------------------------------------------
# QSA (Qwen Sparse Attention) Indexer + Sparse GQA for HPU
# ---------------------------------------------------------------------------
class HpuQSAIndexer(nn.Module):
    """Paged QSA compressor and chunked BF16 MME Top-K indexer.

    Checkpoint parameter names under ``layers.{i}.self_attn.indexer``:
    - ``index_qk_proj.weight``: ``[(index_n_heads + index_kv_heads) * index_head_dim, hidden_size]``
    - ``q_layernorm.weight``: ``[index_head_dim]``
    - ``k_layernorm.weight``: ``[index_head_dim]``
    """

    def __init__(
        self,
        config: Any,
        rotary_emb: nn.Module,
        params_dtype: torch.dtype = torch.bfloat16,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.block_topk = self.token_topk // self.compress_ratio
        self.rotary_emb = rotary_emb

        self.q_proj_dim = self.index_n_heads * self.index_head_dim
        self.k_proj_dim = self.index_kv_heads * self.index_head_dim
        self.index_qk_proj = ReplicatedLinear(
            self.hidden_size,
            self.q_proj_dim + self.k_proj_dim,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj",
        )
        self.q_layernorm = HpuGemmaRMSNorm(
            self.index_head_dim, eps=config.rms_norm_eps, dtype=params_dtype
        )
        self.k_layernorm = HpuGemmaRMSNorm(
            self.index_head_dim, eps=config.rms_norm_eps, dtype=params_dtype
        )

        # Lazily allocated once KV cache & GDN state sizes are known.
        self._compressed_key_cache: torch.Tensor | None = None  # [num_blocks * gpb, D]
        self._raw_key_ring: torch.Tensor | None = None          # [num_slots, ratio, D]
        self._rope_pos_ring: torch.Tensor | None = None         # [num_slots, ratio, 3]
        self._groups_per_block: int = 32
        self._compiled_topk_chunk: Any = None

    @torch._dynamo.disable
    def ensure_caches(
        self,
        num_kv_blocks: int,
        block_size: int,
        num_state_slots: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gpb = block_size // self.compress_ratio
        self._groups_per_block = gpb
        # Extra terminal block acts as dead sink for incomplete/pad writes.
        total_group_slots = (num_kv_blocks + 1) * gpb
        if (
            self._compressed_key_cache is None
            or self._compressed_key_cache.shape[0] < total_group_slots
            or self._compressed_key_cache.device != device
        ):
            self._compressed_key_cache = torch.zeros(
                (total_group_slots, self.index_head_dim),
                dtype=dtype,
                device=device,
            )
        min_slots = max(int(num_state_slots), 16)
        if (
            self._raw_key_ring is None
            or self._raw_key_ring.shape[0] < min_slots
            or self._raw_key_ring.device != device
        ):
            self._raw_key_ring = torch.zeros(
                (min_slots, self.compress_ratio, self.index_head_dim),
                dtype=dtype,
                device=device,
            )
            self._rope_pos_ring = torch.zeros(
                (min_slots, self.compress_ratio, 3),
                dtype=torch.int32,
                device=device,
            )
        assert self._rope_pos_ring is not None
        return self._compressed_key_cache, self._raw_key_ring, self._rope_pos_ring

    def prepare_compression_writes(
        self,
        raw_k: torch.Tensor,            # [B, L, D]
        logical_pos: torch.Tensor,      # [B, L] int32 (-1 for pad)
        mrope_pos: torch.Tensor,        # [3, B * L] or [B * L] int32
        qsa_block_table: torch.Tensor,  # [B, max_blocks] int32
        load_slots: torch.Tensor,       # [B] int32
        has_init: torch.Tensor | None,  # [B] bool/int or None
        is_prompt: bool,
        block_size: int,
        caches: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        spec_per_token_rings: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Pure-tensor computation of compressed-key and ring updates (zero graph breaks).

        Returns ``(comp_target_slots, comp_k, new_ring_k, new_ring_p)`` so the caller
        can persist K/V + compressed keys + rings in one batched write.
        When ``spec_per_token_rings=True`` (speculative decode over ``L = 1 + K``),
        ``new_ring_k`` / ``new_ring_p`` have shape ``[B, L, ratio, D/3]`` so each
        verified token position stores its own rollback ring snapshot.
        """
        bsz, seq_len, dim = raw_k.shape
        device = raw_k.device
        dtype = raw_k.dtype
        ratio = self.compress_ratio
        gpb = block_size // ratio

        comp_cache, raw_ring, pos_ring = caches
        dead_comp_slot = comp_cache.shape[0] - 1

        # Canonical 3-axis positions [B, L, 3].
        if mrope_pos.ndim == 2 and mrope_pos.shape[0] == 3 and mrope_pos.shape[1] == bsz * seq_len:
            pos3 = mrope_pos.transpose(0, 1).reshape(bsz, seq_len, 3).to(torch.int32)
        else:
            pos3 = mrope_pos.reshape(bsz, seq_len, 1).expand(bsz, seq_len, 3).to(torch.int32)

        safe_load = torch.remainder(load_slots.reshape(bsz), raw_ring.shape[0]).long()
        ring_k = raw_ring.index_select(0, safe_load)  # [B, ratio, D]
        ring_p = pos_ring.index_select(0, safe_load)  # [B, ratio, 3]

        if has_init is not None:
            keep = has_init.bool().view(bsz) & (load_slots.reshape(bsz) > 0)
        else:
            keep = load_slots.reshape(bsz) > 0
        ring_k = torch.where(keep.view(bsz, 1, 1), ring_k, torch.zeros_like(ring_k))
        ring_p = torch.where(keep.view(bsz, 1, 1), ring_p, torch.zeros_like(ring_p))

        if not is_prompt and (seq_len == 1 or spec_per_token_rings):
            # Decode / speculative verify step: static unroll over seq_len (1..4).
            r_offs = torch.arange(ratio, device=device, dtype=torch.long).unsqueeze(0)  # [1, ratio]
            comp_slots_list: list[torch.Tensor] = []
            comp_k_list: list[torch.Tensor] = []
            ring_k_snaps: list[torch.Tensor] = []
            ring_p_snaps: list[torch.Tensor] = []
            cur_rk = ring_k
            cur_rp = ring_p
            for t in range(seq_len):
                p = logical_pos[:, t].long()  # [B]
                valid = p >= 0
                slot_in_grp = torch.remainder(p.clamp_min(0), ratio)  # [B]
                grp_idx = torch.div(p.clamp_min(0), ratio, rounding_mode="floor")  # [B]

                write_mask = (r_offs == slot_in_grp.unsqueeze(1)) & valid.unsqueeze(1)
                cur_rk = torch.where(write_mask.unsqueeze(-1), raw_k[:, t : t + 1, :], cur_rk)
                cur_rp = torch.where(write_mask.unsqueeze(-1), pos3[:, t : t + 1, :], cur_rp)

                pooled = cur_rk.float().mean(dim=1).to(dtype)  # [B, D]
                comp_k_t = self.k_layernorm(pooled).unsqueeze(1)  # [B, 1, D]
                first_pos = cur_rp[:, 0, :].transpose(0, 1).contiguous()  # [3, B]
                comp_k_t = apply_hpu_mrope(self.rotary_emb, first_pos, comp_k_t).squeeze(1)  # [B, D]

                is_complete = valid & (torch.remainder(p + 1, ratio) == 0)
                blk_col = torch.div(grp_idx, gpb, rounding_mode="floor").clamp(
                    0, qsa_block_table.shape[1] - 1
                )
                phys_blk = qsa_block_table.gather(1, blk_col.unsqueeze(1)).squeeze(1).long()
                comp_slot = phys_blk * gpb + torch.remainder(grp_idx, gpb)
                target_slot_t = torch.where(
                    is_complete & (phys_blk > 0),
                    comp_slot,
                    torch.full_like(comp_slot, dead_comp_slot),
                )
                comp_slots_list.append(target_slot_t)
                comp_k_list.append(comp_k_t)
                ring_k_snaps.append(cur_rk)
                ring_p_snaps.append(cur_rp)

            if seq_len == 1 and not spec_per_token_rings:
                return comp_slots_list[0], comp_k_list[0], ring_k_snaps[0], ring_p_snaps[0]
            return (
                torch.cat(comp_slots_list, dim=0),
                torch.cat(comp_k_list, dim=0),
                torch.stack(ring_k_snaps, dim=1),  # [B, S, ratio, D]
                torch.stack(ring_p_snaps, dim=1),  # [B, S, ratio, 3]
            )

        # Prefill / multi-token step (handles arbitrary non-4-aligned chunk starts).
        start_pos = logical_pos[:, 0].clamp_min(0).long()  # [B]
        prefix_rem = torch.remainder(start_pos, ratio)      # [B] in 0..ratio-1
        max_total = (ratio - 1) + seq_len
        num_full_groups = max_total // ratio
        padded_len = (num_full_groups + 1) * ratio

        buf_k = torch.zeros((bsz, padded_len, dim), dtype=dtype, device=device)
        buf_p = torch.zeros((bsz, padded_len, 3), dtype=torch.int32, device=device)
        buf_valid = torch.zeros((bsz, padded_len), dtype=torch.bool, device=device)

        r_idx = torch.arange(ratio - 1, device=device, dtype=torch.long).unsqueeze(0)
        pre_mask = r_idx < prefix_rem.unsqueeze(1)
        buf_k[:, : ratio - 1, :] = torch.where(
            pre_mask.unsqueeze(-1), ring_k[:, : ratio - 1, :], buf_k[:, : ratio - 1, :]
        )
        buf_p[:, : ratio - 1, :] = torch.where(
            pre_mask.unsqueeze(-1), ring_p[:, : ratio - 1, :], buf_p[:, : ratio - 1, :]
        )
        buf_valid[:, : ratio - 1] = pre_mask

        tok_valid = logical_pos >= 0  # [B, L]
        dst_pos = prefix_rem.unsqueeze(1) + torch.arange(
            seq_len, device=device, dtype=torch.long
        ).unsqueeze(0)  # [B, L]
        buf_k.scatter_(1, dst_pos.unsqueeze(-1).expand(bsz, seq_len, dim), raw_k)
        buf_p.scatter_(1, dst_pos.unsqueeze(-1).expand(bsz, seq_len, 3), pos3)
        buf_valid.scatter_(1, dst_pos, tok_valid)

        comp_target_slot: torch.Tensor | None = None
        comp_k_out: torch.Tensor | None = None
        if num_full_groups > 0:
            grp_k = buf_k[:, : num_full_groups * ratio, :].view(bsz, num_full_groups, ratio, dim)
            grp_p = buf_p[:, : num_full_groups * ratio, :].view(bsz, num_full_groups, ratio, 3)
            grp_ok = buf_valid[:, : num_full_groups * ratio].view(bsz, num_full_groups, ratio).all(dim=-1)

            pooled = grp_k.float().mean(dim=2).to(dtype)  # [B, G, D]
            comp_k = self.k_layernorm(pooled.reshape(-1, dim)).view(bsz * num_full_groups, 1, dim)
            first_pos = grp_p[:, :, 0, :].reshape(-1, 3).transpose(0, 1).contiguous()  # [3, B*G]
            comp_k_out = apply_hpu_mrope(self.rotary_emb, first_pos, comp_k).squeeze(1)  # [B*G, D]

            base_grp = torch.div(start_pos, ratio, rounding_mode="floor")  # [B]
            g_ids = base_grp.unsqueeze(1) + torch.arange(
                num_full_groups, device=device, dtype=torch.long
            ).unsqueeze(0)  # [B, G]
            blk_col = torch.div(g_ids, gpb, rounding_mode="floor").clamp(
                0, qsa_block_table.shape[1] - 1
            )
            phys_blk = qsa_block_table.gather(1, blk_col).long()
            comp_slot = phys_blk * gpb + torch.remainder(g_ids, gpb)
            comp_target_slot = torch.where(
                grp_ok & (phys_blk > 0),
                comp_slot,
                torch.full_like(comp_slot, dead_comp_slot),
            ).reshape(-1)

        real_toks = tok_valid.long().sum(dim=1)  # [B]
        total_valid = prefix_rem + real_toks
        tail_start = torch.div(total_valid, ratio, rounding_mode="floor") * ratio  # [B]
        tail_len = total_valid - tail_start  # [B] in 0..ratio-1
        t_offs = torch.arange(ratio, device=device, dtype=torch.long).unsqueeze(0)
        t_idx = (tail_start.unsqueeze(1) + t_offs).clamp(0, padded_len - 1)
        tail_mask = t_offs < tail_len.unsqueeze(1)
        new_ring_k = torch.where(
            tail_mask.unsqueeze(-1),
            buf_k.gather(1, t_idx.unsqueeze(-1).expand(bsz, ratio, dim)),
            torch.zeros((bsz, ratio, dim), dtype=dtype, device=device),
        )
        new_ring_p = torch.where(
            tail_mask.unsqueeze(-1),
            buf_p.gather(1, t_idx.unsqueeze(-1).expand(bsz, ratio, 3)),
            torch.zeros((bsz, ratio, 3), dtype=torch.int32, device=device),
        )
        return comp_target_slot, comp_k_out, new_ring_k, new_ring_p

    def compress_and_update(
        self,
        raw_k: torch.Tensor,            # [B, L, D]
        logical_pos: torch.Tensor,      # [B, L] int32 (-1 for pad)
        mrope_pos: torch.Tensor,        # [3, B * L] int32
        qsa_block_table: torch.Tensor,  # [B, max_blocks] int32
        load_slots: torch.Tensor,       # [B] int32
        store_slots: torch.Tensor,      # [B] int32
        has_init: torch.Tensor | None,  # [B] bool/int or None
        is_prompt: bool,
        num_kv_blocks: int,
        block_size: int,
        num_state_slots: int,
        caches: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Update raw-key ring and write completed 4-token compressed keys."""
        if caches is None:
            caches = self.ensure_caches(
                num_kv_blocks=num_kv_blocks,
                block_size=block_size,
                num_state_slots=num_state_slots,
                device=raw_k.device,
                dtype=raw_k.dtype,
            )
        comp_cache, raw_ring, pos_ring = caches
        target_slot, comp_k, new_ring_k, new_ring_p = self.prepare_compression_writes(
            raw_k=raw_k,
            logical_pos=logical_pos,
            mrope_pos=mrope_pos,
            qsa_block_table=qsa_block_table,
            load_slots=load_slots,
            has_init=has_init,
            is_prompt=is_prompt,
            block_size=block_size,
            caches=caches,
        )
        if target_slot is not None and comp_k is not None:
            new_ring_k = _save_cache_slots(new_ring_k, comp_cache, target_slot, comp_k)
        new_ring_k = _save_state_rows(new_ring_k, raw_ring, store_slots, new_ring_k)
        _save_state_rows(new_ring_k, pos_ring, store_slots, new_ring_p)
        return comp_cache

    def _score_and_topk_chunk(
        self,
        q_flat: torch.Tensor,          # [B, L*4, D]
        comp_3d: torch.Tensor,         # [num_blocks+1, gpb, D]
        blk_slice: torch.Tensor,       # [B, n_blks] int32
        visible_groups: torch.Tensor,  # [B, L] int32
        g_start: int,
        seq_len: int,
        n_heads: int,
        gpb: int,
        k_budget: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = q_flat.shape[0]
        dim = q_flat.shape[-1]
        n_blks = blk_slice.shape[1]
        n_grps = n_blks * gpb
        device = q_flat.device

        blk_ids = blk_slice.reshape(-1).clamp(0, comp_3d.shape[0] - 1).long()
        k_chunk = comp_3d.index_select(0, blk_ids).view(bsz, n_grps, dim)
        logits = torch.bmm(q_flat, k_chunk.transpose(1, 2)).view(
            bsz, seq_len, n_heads, n_grps
        )
        chunk_scores = F.relu(logits).sum(dim=2, dtype=torch.float32)
        chunk_gids = torch.arange(
            g_start, g_start + n_grps, dtype=torch.int32, device=device
        ).view(1, 1, n_grps).expand(bsz, seq_len, n_grps)
        valid = chunk_gids < visible_groups.unsqueeze(-1)
        neg_inf = torch.tensor(-1e9, dtype=torch.float32, device=device)
        chunk_scores = torch.where(valid, chunk_scores, neg_inf)
        if n_grps > k_budget:
            top_s, top_i = torch.topk(chunk_scores, k=k_budget, dim=-1, sorted=False)
            return top_s, chunk_gids.gather(-1, top_i)
        return chunk_scores, chunk_gids

    @torch._dynamo.disable
    def _select_topk_long_prefill(
        self,
        q_flat: torch.Tensor,
        comp_3d: torch.Tensor,
        qsa_block_table: torch.Tensor,
        visible_groups: torch.Tensor,
        seq_len: int,
        n_heads: int,
        gpb: int,
        k_budget: int,
        chunk_blocks: int,
    ) -> torch.Tensor:
        """Scan >256 KV blocks outside Dynamo so 128K-1M prefill compiles one chunk.

        Clamps the scan to the highest actually-visible group (skipping padded
        tail blocks beyond ``visible_groups.max()``) and drains the HPU eager
        execution pipeline every 2 chunks so intermediate chunk tensors never
        pile up across 64-128 iterations on 512K-1M contexts.
        """
        max_blocks = qsa_block_table.shape[1]
        is_hpu = q_flat.device.type == "hpu"
        max_vis_grp = int(visible_groups.max().item()) if visible_groups.numel() > 0 else 0
        active_blocks = min(max_blocks, max(1, (max_vis_grp + gpb - 1) // gpb))
        best_scores: torch.Tensor | None = None
        best_gids: torch.Tensor | None = None
        for chunk_idx, blk_start in enumerate(range(0, active_blocks, chunk_blocks)):
            blk_end = min(blk_start + chunk_blocks, active_blocks)
            s_c, g_c = self._score_and_topk_chunk(
                q_flat=q_flat,
                comp_3d=comp_3d,
                blk_slice=qsa_block_table[:, blk_start:blk_end],
                visible_groups=visible_groups,
                g_start=blk_start * gpb,
                seq_len=seq_len,
                n_heads=n_heads,
                gpb=gpb,
                k_budget=k_budget,
            )
            if best_scores is None:
                best_scores, best_gids = s_c, g_c
            else:
                assert best_gids is not None
                cat_s = torch.cat([best_scores, s_c], dim=-1)
                cat_g = torch.cat([best_gids, g_c], dim=-1)
                k_take = min(k_budget, cat_s.shape[-1])
                top_s, top_i = torch.topk(cat_s, k=k_take, dim=-1, sorted=False)
                best_scores = top_s
                best_gids = cat_g.gather(-1, top_i)
            # Drain HPU eager pipeline every 2 chunks to bound peak HBM < 1 GiB at 1M ctx.
            if is_hpu and (chunk_idx & 1) == 1:
                torch.hpu.synchronize()
        assert best_gids is not None
        if best_gids.shape[-1] < k_budget:
            best_gids = F.pad(best_gids, (0, k_budget - best_gids.shape[-1]), value=0)
        return best_gids

    def select_topk_groups(
        self,
        q_idx: torch.Tensor,            # [B, L, 4, 128] BF16 (normed + RoPEd)
        comp_cache: torch.Tensor,       # [num_blocks * gpb, 128] BF16
        qsa_block_table: torch.Tensor,  # [B, max_blocks] int32
        visible_groups: torch.Tensor,   # [B, L] int32
        block_size: int,
    ) -> torch.Tensor:
        """Chunked BF16 MME Top-K selection over paged compressed keys.

        Returns ``selected_gids [B, L, block_topk]`` (int32), using exact
        ``relu(Q @ K_comp^T).sum(dim=head)`` (no ``1/sqrt(d)`` scaling), zero
        ``einsum``, and zero 2D advanced indexing.
        """
        bsz, seq_len, n_heads, dim = q_idx.shape
        gpb = block_size // self.compress_ratio
        max_blocks = qsa_block_table.shape[1]
        k_budget = self.block_topk
        # On decode (L<=8), 512 blocks = 16384 groups per chunk -> only 16 steps at 1M ctx.
        # On long prefill (L>8, >256 blocks), scan outside Dynamo with compact chunks (64 blocks
        # at L>2048) so 128K-1M prefill compiles fast and keeps HBM scratch small.
        chunk_blocks = 512 if seq_len <= 8 else (64 if seq_len > 2048 else 128)

        q_flat = q_idx.reshape(bsz, seq_len * n_heads, dim)
        comp_3d = comp_cache.view(-1, gpb, dim)  # [num_blocks+1, gpb, D]

        if seq_len > 8 and max_blocks > 256:
            return self._select_topk_long_prefill(
                q_flat=q_flat,
                comp_3d=comp_3d,
                qsa_block_table=qsa_block_table,
                visible_groups=visible_groups,
                seq_len=seq_len,
                n_heads=n_heads,
                gpb=gpb,
                k_budget=k_budget,
                chunk_blocks=chunk_blocks,
            )

        best_scores: torch.Tensor | None = None
        best_gids: torch.Tensor | None = None

        for blk_start in range(0, max_blocks, chunk_blocks):
            blk_end = min(blk_start + chunk_blocks, max_blocks)
            s_c, g_c = self._score_and_topk_chunk(
                q_flat=q_flat,
                comp_3d=comp_3d,
                blk_slice=qsa_block_table[:, blk_start:blk_end],
                visible_groups=visible_groups,
                g_start=blk_start * gpb,
                seq_len=seq_len,
                n_heads=n_heads,
                gpb=gpb,
                k_budget=k_budget,
            )
            if best_scores is None:
                best_scores, best_gids = s_c, g_c
            else:
                assert best_gids is not None
                cat_s = torch.cat([best_scores, s_c], dim=-1)
                cat_g = torch.cat([best_gids, g_c], dim=-1)
                k_take = min(k_budget, cat_s.shape[-1])
                top_s, top_i = torch.topk(cat_s, k=k_take, dim=-1, sorted=False)
                best_scores = top_s
                best_gids = cat_g.gather(-1, top_i)

        assert best_gids is not None
        if best_gids.shape[-1] < k_budget:
            pad_n = k_budget - best_gids.shape[-1]
            best_gids = F.pad(best_gids, (0, pad_n), value=0)
        return best_gids


class HpuQwen4MoeQSAAttention(nn.Module):
    """Qwen4 QSA full-attention layer with standard HPU KV cache + sparse indexer."""

    def __init__(
        self,
        config: Any,
        vllm_config: VllmConfig,
        layer_idx: int,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(config.hidden_size)
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = int(config.num_key_value_heads)
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.head_dim = int(config.head_dim or (self.hidden_size // self.total_num_heads))
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = float(self.head_dim**-0.5)
        self.attn_output_gate = True

        quant_config = vllm_config.quant_config
        cache_config = vllm_config.cache_config
        params_dtype = vllm_config.model_config.dtype
        gaudi2_fp8_cfg = _get_gaudi2_fp8_config(vllm_config)

        if _gaudi2_fp8_flag(gaudi2_fp8_cfg, "fp8_attn", default=True):
            assert gaudi2_fp8_cfg is not None
            fp8_max = float(gaudi2_fp8_cfg.get("fp8_max", GAUDI2_FP8_MAX))
            q_out = self.q_size * 2
            self.qkv_proj: nn.Module = HpuGaudi2FP8Linear(
                self.hidden_size,
                q_out + 2 * self.kv_size,
                shard_offsets={
                    "q": (0, q_out),
                    "k": (q_out, self.kv_size),
                    "v": (q_out + self.kv_size, self.kv_size),
                },
                fp8_max=fp8_max,
                return_bias=True,
            )
            self.o_proj: nn.Module = HpuGaudi2FP8Linear(
                self.total_num_heads * self.head_dim,
                self.hidden_size,
                fp8_max=fp8_max,
                return_bias=True,
            )
        else:
            self.qkv_proj = QKVParallelLinear(
                self.hidden_size,
                self.head_dim,
                self.total_num_heads * 2,
                self.total_num_kv_heads,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
            self.o_proj = RowParallelLinear(
                self.total_num_heads * self.head_dim,
                self.hidden_size,
                bias=False,
                reduce_results=reduce_results,
                quant_config=quant_config,
                prefix=f"{prefix}.o_proj",
            )
        self.q_norm = HpuGemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps, dtype=params_dtype)
        self.k_norm = HpuGemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps, dtype=params_dtype)
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
        )
        # Standard vLLM Attention registers this layer in static_forward_context
        # so HPUModelRunner allocates and binds paged (key_cache, value_cache).
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        self.indexer = HpuQSAIndexer(
            config=config,
            rotary_emb=self.rotary_emb,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )

        self._fsdpa = hpu_kernels.fsdpa()
        self._allow_tile_compile = not bool(vllm_config.model_config.enforce_eager)
        self._compiled_sparse_gqa_tile: Any = None
        self.gdn_cache_group_idx: torch.Tensor | None = None
        self.gdn_cache_group_id_cpu: int = 0
        self._gdn_ref_layer: nn.Module | None = None
        # Pre-bound KV cache references populated by prepare_qwen4_caches() for
        # zero-graph-break compiled decode.
        self._key_cache: torch.Tensor | None = None
        self._value_cache: torch.Tensor | None = None
        self._cached_block_size: int = 128

    def bind_qsa_caches(self, block_size: int) -> bool:
        """Bind paged KV cache and pre-allocate indexer caches before compilation."""
        raw_kv_cache = getattr(self.attn, "kv_cache", None)
        if isinstance(raw_kv_cache, list) and len(raw_kv_cache) > 0:
            kv_cache = raw_kv_cache[0]
        else:
            kv_cache = raw_kv_cache
        if (
            kv_cache is None
            or not isinstance(kv_cache, (tuple, list))
            or len(kv_cache) < 2
            or kv_cache[0] is None
            or kv_cache[0].numel() == 0
        ):
            return False
        key_cache, value_cache = kv_cache[0], kv_cache[1]
        self._key_cache = key_cache
        self._value_cache = value_cache
        self._cached_block_size = int(block_size)
        num_kv_blocks = key_cache.shape[0] // self._cached_block_size
        self.indexer.ensure_caches(
            num_kv_blocks=num_kv_blocks,
            block_size=self._cached_block_size,
            num_state_slots=self._get_num_gdn_slots(),
            device=key_cache.device,
            dtype=key_cache.dtype,
        )
        return True

    def set_gdn_state_group(
        self,
        group_idx_tensor: torch.Tensor,
        group_idx_int: int,
        gdn_ref_layer: nn.Module,
    ) -> None:
        self.gdn_cache_group_idx = group_idx_tensor
        self.gdn_cache_group_id_cpu = group_idx_int
        self._gdn_ref_layer = gdn_ref_layer

    def _get_num_gdn_slots(self) -> int:
        ref = self._gdn_ref_layer
        if ref is not None and hasattr(ref, "kv_cache") and len(ref.kv_cache) > 0:
            t = ref.kv_cache[0]
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                return int(t.shape[0])
        return 64

    def _select_gdn_slots(self, slots: torch.Tensor | None, bsz: int, device: torch.device) -> torch.Tensor:
        if slots is None:
            return torch.arange(1, bsz + 1, dtype=torch.int32, device=device)
        if slots.ndim > 1:
            cg = self.gdn_cache_group_idx
            if cg is None:
                return slots[0]
            return slots.index_select(0, cg.view(1)).squeeze(0)
        return slots

    def _sdpa(
        self,
        q: torch.Tensor,         # [B, H, Q, D]
        k: torch.Tensor,         # [B, H_kv, K, D]
        v: torch.Tensor,         # [B, H_kv, K, D]
        attn_bias: torch.Tensor, # [B, 1, Q, K] additive mask (0 or -inf)
    ) -> torch.Tensor:
        """Run native HPU FusedSDPA (fp32 softmax, explicit additive mask) or CPU fallback."""
        if self._fsdpa is not None and q.device.type == "hpu":
            # Never pass valid_seq_len (known Gaudi2 bug); always use explicit attn_bias.
            return self._fsdpa.apply(
                q,
                k,
                v,
                attn_bias.to(dtype=q.dtype),
                0.0,
                False,
                self.scaling,
                "fp32",
                False,
            )
        # CPU / fallback exact GQA SDPA in FP32 softmax.
        if k.shape[1] != q.shape[1]:
            rep = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scaling
        scores = scores + attn_bias.float()
        probs = torch.softmax(scores, dim=-1).to(dtype=v.dtype)
        return torch.matmul(probs, v)

    def _dense_causal_from_paged_kv(
        self,
        q: torch.Tensor,                # [B, L, H, D]
        key_cache: torch.Tensor,        # [total_slots, H_kv, D]
        value_cache: torch.Tensor,      # [total_slots, H_kv, D]
        qsa_block_table: torch.Tensor,  # [B, max_blocks] int32
        logical_pos: torch.Tensor,      # [B, L] int32
        block_size: int,
    ) -> torch.Tensor:
        """Exact short-context path (``max_blocks * 32 <= 512``, i.e. ``<= 2048`` tokens)."""
        bsz, seq_len, _, dim = q.shape
        max_blocks = qsa_block_table.shape[1]
        kv_len = max_blocks * block_size
        num_total_blocks = key_cache.shape[0] // block_size

        kc_blk = key_cache[: num_total_blocks * block_size].view(
            num_total_blocks, block_size, self.num_kv_heads, dim
        )
        vc_blk = value_cache[: num_total_blocks * block_size].view(
            num_total_blocks, block_size, self.num_kv_heads, dim
        )
        flat_blks = qsa_block_table.reshape(-1).clamp(0, num_total_blocks - 1).long()
        k_seq = kc_blk.index_select(0, flat_blks).view(bsz, kv_len, self.num_kv_heads, dim)
        v_seq = vc_blk.index_select(0, flat_blks).view(bsz, kv_len, self.num_kv_heads, dim)

        kv_pos = torch.arange(kv_len, device=q.device, dtype=torch.int32).view(1, 1, kv_len)
        q_pos = logical_pos.view(bsz, seq_len, 1)
        # Padded queries (q_pos < 0) attend to slot 0 to avoid all-(-inf) NaN in softmax.
        safe_q_pos = torch.where(q_pos >= 0, q_pos, torch.zeros_like(q_pos))
        allowed = kv_pos <= safe_q_pos  # [B, L, kv_len]
        attn_bias = torch.where(
            allowed,
            torch.zeros((), dtype=q.dtype, device=q.device),
            torch.full((), -1e9, dtype=q.dtype, device=q.device),
        ).unsqueeze(1)  # [B, 1, L, kv_len]

        out = self._sdpa(
            q.transpose(1, 2).contiguous(),
            k_seq.transpose(1, 2).contiguous(),
            v_seq.transpose(1, 2).contiguous(),
            attn_bias,
        )  # [B, H, L, D]
        return out.transpose(1, 2).contiguous()

    def _sparse_gqa_tile(
        self,
        q_t: torch.Tensor,              # [B, ql, H, D]
        gids_t: torch.Tensor,           # [B, ql, k_blk] int32
        vis_t: torch.Tensor,            # [B, ql] int32
        pos_t: torch.Tensor,            # [B, ql] int32
        key_cache: torch.Tensor,        # [total_slots, H_kv, D]
        value_cache: torch.Tensor,      # [total_slots, H_kv, D]
        qsa_block_table: torch.Tensor,  # [B, max_blocks] int32
        block_size: int,
        r_offs: torch.Tensor,
        tail_offs: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact QSA sparse attention for one query tile ``[B, ql, H, D]``."""
        bsz, ql, n_heads, dim = q_t.shape
        device = q_t.device
        dtype = q_t.dtype
        ratio = self.indexer.compress_ratio
        gpb = block_size // ratio
        k_blk = gids_t.shape[-1]
        sel_tokens = k_blk * ratio  # 512 * 4 = 2048
        tail_width = ratio          # 4 (at most ratio-1 = 3 open-group tokens)
        cand_raw = sel_tokens + tail_width  # 2052
        # Pad candidate KV width to 128-multiple (2176) for MME alignment on decode.
        cand_aligned = ((cand_raw + 127) // 128) * 128
        total_slots = key_cache.shape[0]
        max_blocks = qsa_block_table.shape[1]
        bt = bsz * ql

        # 1. Expand selected compressed group IDs -> [B, ql, 2048] logical token positions.
        g_valid = (gids_t >= 0) & (gids_t < vis_t.unsqueeze(-1)) & (pos_t.unsqueeze(-1) >= 0)
        safe_gids = torch.where(g_valid, gids_t, torch.zeros_like(gids_t))
        blk_col = torch.div(safe_gids, gpb, rounding_mode="floor").clamp(0, max_blocks - 1).long()
        bt_flat = qsa_block_table.unsqueeze(1).expand(bsz, ql, max_blocks)
        phys_blk = bt_flat.gather(2, blk_col).to(torch.int32)  # [B, ql, k_blk]
        in_blk_tok = torch.remainder(safe_gids, gpb) * ratio   # [B, ql, k_blk]
        sel_slots = (
            (phys_blk * block_size + in_blk_tok).unsqueeze(-1) + r_offs.view(1, 1, 1, ratio)
        ).reshape(bsz, ql, sel_tokens)
        sel_valid = g_valid.unsqueeze(-1).expand(bsz, ql, k_blk, ratio).reshape(
            bsz, ql, sel_tokens
        )

        # 2. Open-group causal tail: [visible * ratio .. pos] (<= 3 tokens).
        tail_start = vis_t * ratio  # [B, ql]
        tail_pos = tail_start.unsqueeze(-1) + tail_offs.view(1, 1, tail_width)
        tail_valid = (tail_pos <= pos_t.unsqueeze(-1)) & (pos_t.unsqueeze(-1) >= 0)
        safe_tail_pos = torch.where(tail_valid, tail_pos, torch.zeros_like(tail_pos))
        tail_blk_col = torch.div(safe_tail_pos, block_size, rounding_mode="floor").clamp(
            0, max_blocks - 1
        ).long()
        tail_phys_blk = bt_flat.gather(2, tail_blk_col).to(torch.int32)
        tail_slots = tail_phys_blk * block_size + torch.remainder(safe_tail_pos, block_size)

        # 3. Combine selected + tail slots and pad to 128-aligned width for FusedSDPA.
        cand_slots = torch.cat([sel_slots, tail_slots], dim=-1)    # [B, ql, 2052]
        cand_valid = torch.cat([sel_valid, tail_valid], dim=-1)    # [B, ql, 2052]
        if cand_aligned > cand_raw:
            pad_n = cand_aligned - cand_raw
            cand_slots = F.pad(cand_slots, (0, pad_n), value=0)
            cand_valid = F.pad(cand_valid, (0, pad_n), value=False)

        # Ensure every row has at least slot 0 unmasked to avoid softmax NaN on pad rows.
        any_valid = cand_valid.any(dim=-1, keepdim=True)
        first_col = torch.arange(cand_aligned, device=device).view(1, 1, cand_aligned) == 0
        cand_valid = cand_valid | (~any_valid & first_col)

        safe_slots = cand_slots.reshape(-1).clamp(0, total_slots - 1).long()
        k_sel = key_cache.index_select(0, safe_slots).view(
            bt, cand_aligned, self.num_kv_heads, dim
        )
        v_sel = value_cache.index_select(0, safe_slots).view(
            bt, cand_aligned, self.num_kv_heads, dim
        )

        attn_bias = torch.where(
            cand_valid.reshape(bt, 1, 1, cand_aligned),
            torch.zeros((), dtype=dtype, device=device),
            torch.full((), -1e9, dtype=dtype, device=device),
        )
        q_bt = q_t.reshape(bt, n_heads, 1, dim)
        out_bt = self._sdpa(
            q_bt,
            k_sel.transpose(1, 2).contiguous(),
            v_sel.transpose(1, 2).contiguous(),
            attn_bias,
        )  # [bt, H, 1, D]
        return out_bt.squeeze(2).view(bsz, ql, n_heads, dim)

    @torch._dynamo.disable
    def _sparse_gqa_prefill_loop(
        self,
        q: torch.Tensor,
        selected_gids: torch.Tensor,
        visible_groups: torch.Tensor,
        logical_pos: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        qsa_block_table: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        """Tiled long-prefill loop outside Dynamo so long sequences compile ONE tile once."""
        bsz, seq_len, _, _ = q.shape
        device = q.device
        ratio = self.indexer.compress_ratio
        r_offs = torch.arange(ratio, device=device, dtype=torch.int32)
        tail_offs = torch.arange(ratio, device=device, dtype=torch.int32)
        q_tile = min(seq_len, 64 if bsz == 1 else 32)

        tile_fn = self._sparse_gqa_tile
        if (
            self._allow_tile_compile
            and device.type == "hpu"
            and seq_len > q_tile
        ):
            if self._compiled_sparse_gqa_tile is None:
                self._compiled_sparse_gqa_tile = torch.compile(
                    self._sparse_gqa_tile, backend="hpu_backend", dynamic=False
                )
            compiled_tile_fn = self._compiled_sparse_gqa_tile
        else:
            compiled_tile_fn = None

        out_chunks: list[torch.Tensor] = []
        for q_start in range(0, seq_len, q_tile):
            q_end = min(q_start + q_tile, seq_len)
            ql = q_end - q_start
            fn = compiled_tile_fn if (compiled_tile_fn is not None and ql == q_tile) else tile_fn
            out_chunks.append(
                fn(
                    q[:, q_start:q_end],
                    selected_gids[:, q_start:q_end],
                    visible_groups[:, q_start:q_end],
                    logical_pos[:, q_start:q_end],
                    key_cache,
                    value_cache,
                    qsa_block_table,
                    block_size,
                    r_offs,
                    tail_offs,
                )
            )
        return torch.cat(out_chunks, dim=1) if len(out_chunks) > 1 else out_chunks[0]

    def _sparse_gqa_from_selected_groups(
        self,
        q: torch.Tensor,                # [B, L, H, D]
        selected_gids: torch.Tensor,    # [B, L, K_blk] int32
        visible_groups: torch.Tensor,   # [B, L] int32
        logical_pos: torch.Tensor,      # [B, L] int32
        key_cache: torch.Tensor,        # [total_slots, H_kv, D]
        value_cache: torch.Tensor,      # [total_slots, H_kv, D]
        qsa_block_table: torch.Tensor,  # [B, max_blocks] int32
        block_size: int,
    ) -> torch.Tensor:
        """Exact QSA sparse attention over Top-512 groups + open-group causal tail."""
        seq_len = q.shape[1]
        if seq_len <= 8:
            # Decode / spec-verify hot path: single tile inline inside compiled decoder layer (zero graph break).
            device = q.device
            ratio = self.indexer.compress_ratio
            r_offs = torch.arange(ratio, device=device, dtype=torch.int32)
            tail_offs = torch.arange(ratio, device=device, dtype=torch.int32)
            return self._sparse_gqa_tile(
                q,
                selected_gids,
                visible_groups,
                logical_pos,
                key_cache,
                value_cache,
                qsa_block_table,
                block_size,
                r_offs,
                tail_offs,
            )
        return self._sparse_gqa_prefill_loop(
            q,
            selected_gids,
            visible_groups,
            logical_pos,
            key_cache,
            value_cache,
            qsa_block_table,
            block_size,
        )

    @torch._dynamo.disable
    def _extract_qsa_context(self, device: torch.device, dtype: torch.dtype):
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        raw_kv_cache = getattr(self.attn, "kv_cache", None)
        if isinstance(raw_kv_cache, list) and len(raw_kv_cache) > 0:
            kv_cache = raw_kv_cache[0]
        else:
            kv_cache = raw_kv_cache

        if (
            attn_metadata is None
            or kv_cache is None
            or not isinstance(kv_cache, (tuple, list))
            or len(kv_cache) < 2
            or kv_cache[0] is None
            or kv_cache[0].numel() == 0
            or getattr(attn_metadata, "qsa_block_table", None) is None
        ):
            if attn_metadata is not None:
                logger.warning_once(
                    "QSA layer %d fell back to zeros (kv_cache_type=%s, has_bt=%s)",
                    self.layer_idx,
                    type(kv_cache).__name__,
                    getattr(attn_metadata, "qsa_block_table", None) is not None,
                )
            return None

        key_cache, value_cache = kv_cache[0], kv_cache[1]
        block_size = int(attn_metadata.block_size)
        num_kv_blocks = key_cache.shape[0] // block_size
        qsa_block_table = attn_metadata.qsa_block_table
        logical_pos = attn_metadata.qsa_logical_positions
        bsz = logical_pos.shape[0]
        is_prompt = bool(getattr(attn_metadata, "is_prompt", False))
        slot_mapping = attn_metadata.slot_mapping.reshape(-1)
        load_slots = self._select_gdn_slots(
            getattr(attn_metadata, "load_indices_tensor", None), bsz, device
        )
        store_slots = self._select_gdn_slots(
            getattr(attn_metadata, "store_indices_tensor", None), bsz, device
        )
        has_init = getattr(attn_metadata, "has_initial_states_p", None) if is_prompt else None
        num_state_slots = self._get_num_gdn_slots()
        caches = self.indexer.ensure_caches(
            num_kv_blocks=num_kv_blocks,
            block_size=block_size,
            num_state_slots=num_state_slots,
            device=device,
            dtype=dtype,
        )
        return (
            key_cache,
            value_cache,
            caches,
            qsa_block_table,
            logical_pos,
            slot_mapping,
            load_slots,
            store_slots,
            has_init,
            is_prompt,
            block_size,
            num_kv_blocks,
            num_state_slots,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        qsa_step_meta: tuple | None = None,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x2d = hidden_states.reshape(-1, orig_shape[-1])
        num_tokens = x2d.shape[0]

        qkv, _ = self.qkv_proj(x2d)
        q_gate, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
        q_gate = q_gate.view(num_tokens, self.num_heads, 2 * self.head_dim)
        q, gate = torch.chunk(q_gate, 2, dim=-1)  # each [T, H, D]
        k = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        v = v.view(num_tokens, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q = apply_hpu_mrope(self.rotary_emb, positions, q)
        k = apply_hpu_mrope(self.rotary_emb, positions, k)

        idx_qk, _ = self.indexer.index_qk_proj(x2d)
        idx_q_raw, idx_k_raw = idx_qk.split(
            [self.indexer.q_proj_dim, self.indexer.k_proj_dim], dim=-1
        )

        if (
            qsa_step_meta is not None
            and self._key_cache is not None
            and self._value_cache is not None
            and self.indexer._compressed_key_cache is not None
            and self.indexer._raw_key_ring is not None
            and self.indexer._rope_pos_ring is not None
        ):
            # Zero-graph-break compiled path: caches pre-bound, metadata pre-extracted.
            key_cache = self._key_cache
            value_cache = self._value_cache
            caches = (
                self.indexer._compressed_key_cache,
                self.indexer._raw_key_ring,
                self.indexer._rope_pos_ring,
            )
            (
                qsa_block_table,
                logical_pos,
                slot_mapping,
                load_slots,
                store_slots,
                has_init,
                is_prompt,
                block_size,
            ) = qsa_step_meta
            ctx_ok = True
        else:
            ctx = self._extract_qsa_context(x2d.device, x2d.dtype)
            if ctx is None:
                ctx_ok = False
            else:
                (
                    key_cache,
                    value_cache,
                    caches,
                    qsa_block_table,
                    logical_pos,
                    slot_mapping,
                    load_slots,
                    store_slots,
                    has_init,
                    is_prompt,
                    block_size,
                    _num_kv_blocks,
                    _num_state_slots,
                ) = ctx
                ctx_ok = True

        if not ctx_ok:
            attn_out = torch.zeros_like(q)
        else:
            bsz, seq_len = logical_pos.shape

            # 1+2. Compute compressed keys & ring updates in compiled graph, then
            #      persist K/V + compressed cache + rings in ONE dynamo-disabled call.
            dead_kv_slot = key_cache.shape[0] - 1
            safe_kv_slots = torch.where(
                slot_mapping >= 0,
                slot_mapping.long(),
                torch.full_like(slot_mapping, dead_kv_slot, dtype=torch.long),
            )
            comp_cache, raw_ring, pos_ring = caches
            spec_per_token_rings = (
                not is_prompt
                and store_slots.ndim == 2
                and store_slots.shape[0] == bsz
                and store_slots.shape[1] == seq_len
            )
            comp_target_slot, comp_k, new_ring_k, new_ring_p = (
                self.indexer.prepare_compression_writes(
                    raw_k=idx_k_raw.view(bsz, seq_len, self.indexer.index_head_dim),
                    logical_pos=logical_pos,
                    mrope_pos=positions,
                    qsa_block_table=qsa_block_table,
                    load_slots=load_slots,
                    has_init=has_init,
                    is_prompt=is_prompt,
                    block_size=block_size,
                    caches=caches,
                    spec_per_token_rings=spec_per_token_rings,
                )
            )
            _save_qsa_state_bundle(
                key_cache,
                value_cache,
                safe_kv_slots,
                k,
                v,
                comp_cache,
                comp_target_slot,
                comp_k,
                raw_ring,
                pos_ring,
                store_slots,
                new_ring_k,
                new_ring_p,
            )

            # 3. Short context (<= 2048 tokens): all groups fit inside Top-512 budget,
            #    so exact QSA is identical to dense causal attention over paged KV.
            gpb = block_size // self.indexer.compress_ratio
            max_groups = qsa_block_table.shape[1] * gpb
            if max_groups <= self.indexer.block_topk:
                attn_out = self._dense_causal_from_paged_kv(
                    q=q.view(bsz, seq_len, self.num_heads, self.head_dim),
                    key_cache=key_cache,
                    value_cache=value_cache,
                    qsa_block_table=qsa_block_table,
                    logical_pos=logical_pos,
                    block_size=block_size,
                ).reshape(num_tokens, self.num_heads, self.head_dim)
            else:
                # 4. Long context (> 2048 tokens): chunked BF16 MME Top-512 + sparse GQA.
                idx_q = idx_q_raw.view(
                    num_tokens, self.indexer.index_n_heads, self.indexer.index_head_dim
                )
                idx_q = self.indexer.q_layernorm(idx_q)
                idx_q = apply_hpu_mrope(self.rotary_emb, positions, idx_q)
                idx_q = idx_q.view(
                    bsz, seq_len, self.indexer.index_n_heads, self.indexer.index_head_dim
                )
                visible_groups = torch.div(
                    (logical_pos + 1).clamp_min(0),
                    self.indexer.compress_ratio,
                    rounding_mode="floor",
                ).to(torch.int32)
                selected_gids = self.indexer.select_topk_groups(
                    q_idx=idx_q,
                    comp_cache=comp_cache,
                    qsa_block_table=qsa_block_table,
                    visible_groups=visible_groups,
                    block_size=block_size,
                )
                attn_out = self._sparse_gqa_from_selected_groups(
                    q=q.view(bsz, seq_len, self.num_heads, self.head_dim),
                    selected_gids=selected_gids,
                    visible_groups=visible_groups,
                    logical_pos=logical_pos,
                    key_cache=key_cache,
                    value_cache=value_cache,
                    qsa_block_table=qsa_block_table,
                    block_size=block_size,
                ).reshape(num_tokens, self.num_heads, self.head_dim)

        # Output sigmoid gate epilogue -> o_proj.
        gated_out = (attn_out.float() * torch.sigmoid(gate.float())).to(x2d.dtype)
        out, _ = self.o_proj(gated_out.reshape(num_tokens, -1))
        return out.view(orig_shape)


# ---------------------------------------------------------------------------
# Decoder Layer, Backbone Model, CausalLM, and Multimodal ConditionalGeneration
# ---------------------------------------------------------------------------
class HpuQwen4MoeDecoderLayer(nn.Module):
    """Single Qwen4 MoE decoder layer (GDN or QSA + 256E MoE + 2x HC + optional PLE)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        params_dtype = vllm_config.model_config.dtype
        gaudi2_fp8_cfg = _get_gaudi2_fp8_config(vllm_config)
        use_fp8_moe = _gaudi2_fp8_flag(gaudi2_fp8_cfg, "fp8_moe", default=True)
        use_fp8_attn = _gaudi2_fp8_flag(gaudi2_fp8_cfg, "fp8_attn", default=True)
        use_fp8_hc = _gaudi2_fp8_flag(gaudi2_fp8_cfg, "fp8_hc", default=True)
        use_fp8_shared = _gaudi2_fp8_flag(gaudi2_fp8_cfg, "fp8_shared_expert", default=True)
        fp8_max = (
            float(gaudi2_fp8_cfg.get("fp8_max", GAUDI2_FP8_MAX))
            if gaudi2_fp8_cfg is not None
            else GAUDI2_FP8_MAX
        )

        self.config = config
        self.layer_type = layer_type
        self.layer_idx = extract_layer_index(prefix)

        self.ple: HpuQwen4MoePLELayer | None = None
        ple_layer_ids = getattr(config, "ple_layer_ids", None) or []
        if (self.layer_idx + 1) in ple_layer_ids:
            ple_sorted = sorted(set(ple_layer_ids))
            ple_dense_id = ple_sorted.index(self.layer_idx + 1)
            self.ple = HpuQwen4MoePLELayer(
                config=config,
                vllm_config=vllm_config,
                layer_idx=self.layer_idx,
                ple_dense_layer_id=ple_dense_id,
                prefix=f"{prefix}.ple",
            )

        if layer_type == "linear_attention":
            self.linear_attn = HPUGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
                reduce_results=True,
            )
            if use_fp8_attn:
                qkv_size = self.linear_attn.qkv_size
                z_size = self.linear_attn.z_size
                self.linear_attn.in_proj_qkvz = HpuGaudi2FP8Linear(
                    config.hidden_size,
                    qkv_size + z_size,
                    shard_offsets={(0, 1, 2): (0, qkv_size), 3: (qkv_size, z_size)},
                    fp8_max=fp8_max,
                    return_bias=True,
                )
                self.linear_attn.out_proj = HpuGaudi2FP8Linear(
                    self.linear_attn.value_dim,
                    config.hidden_size,
                    fp8_max=fp8_max,
                    return_bias=True,
                )
        elif layer_type in _QSA_LAYER_TYPES:
            if getattr(config, "indexer_n_heads", None) is not None:
                self.self_attn = HpuQwen4MoeQSAAttention(
                    config=config,
                    vllm_config=vllm_config,
                    layer_idx=self.layer_idx,
                    prefix=f"{prefix}.self_attn",
                    reduce_results=True,
                )
            else:
                self.self_attn = Qwen3NextAttention(
                    config,
                    model_config=vllm_config.model_config,
                    cache_config=vllm_config.cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    reduce_results=True,
                )
        else:
            raise ValueError(f"Unsupported Qwen4 layer_type: {layer_type!r}")

        if use_fp8_moe:
            self.mlp: nn.Module = HpuGaudi2FP8SparseMoeBlock(
                vllm_config=vllm_config,
                prefix=f"{prefix}.mlp",
                fp8_max=fp8_max,
                use_fp8_shared_expert=use_fp8_shared,
            )
        else:
            self.mlp = Qwen3NextSparseMoeBlock(
                vllm_config=vllm_config,
                prefix=f"{prefix}.mlp",
                reduce_results=True,
            )

        self.attn_hyper_connection = HpuGatedResidual(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            params_dtype=params_dtype,
            use_mix=True,
            use_combine=True,
            use_gaudi2_fp8=use_fp8_hc,
            fp8_max=fp8_max,
        )
        self.mlp_hyper_connection = HpuGatedResidual(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            params_dtype=params_dtype,
            use_mix=True,
            use_combine=True,
            use_gaudi2_fp8=use_fp8_hc,
            fp8_max=fp8_max,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        attn_step_meta: tuple | None = None,
        ple_emb: torch.Tensor | None = None,
        ple_step_meta: tuple | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:
            if prev_block_output is not None:
                assert prev_injection is not None
                hidden_states = attn_hc.combine(
                    hidden_states, prev_block_output, prev_injection
                )
                prev_block_output = None
                prev_injection = None
            hidden_states = self.ple(
                hidden_states,
                input_ids=input_ids,
                ple_emb=ple_emb,
                ple_step_meta=ple_step_meta,
            )

        hidden_states, block_input, injection = attn_hc.combine_and_mix(
            hidden_states, prev_block_output, prev_injection
        )
        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(
                hidden_states=block_input,
                gdn_step_meta=attn_step_meta,
            )
        elif isinstance(self.self_attn, HpuQwen4MoeQSAAttention):
            attn_out = self.self_attn(
                positions=positions,
                hidden_states=block_input,
                qsa_step_meta=attn_step_meta,
            )
        else:
            attn_out = self.self_attn(positions=positions, hidden_states=block_input)

        hidden_states, block_input, injection = self.mlp_hyper_connection.combine_and_mix(
            hidden_states, attn_out, injection
        )
        mlp_out = self.mlp(block_input)
        return hidden_states, mlp_out, injection


class HpuQwen4MoeMixtureOfExperts(MixtureOfExperts):
    """Expose Qwen4 routed experts through vLLM's MoE protocol."""

    def set_moe_parameters(self, layers: Iterable[nn.Module]) -> None:
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in layers:
            if isinstance(layer, HpuQwen4MoeDecoderLayer) and isinstance(
                layer.mlp, (Qwen3NextSparseMoeBlock, HpuGaudi2FP8SparseMoeBlock)
            ):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.num_moe_layers = len(self.moe_layers)
        if example_moe is None:
            self.num_expert_groups = 0
            self.num_shared_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_redundant_experts = 0
            return

        self.num_expert_groups = 1
        self.num_shared_experts = int(getattr(self.config, "shared_expert_intermediate_size", 0) > 0)
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


class HpuQwen4MoeModel(nn.Module):
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.vocab_size = config.vocab_size
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(self.vocab_size, config.hidden_size)
        else:
            self.embed_tokens = PPMissingLayer()

        def get_layer(prefix: str) -> HpuQwen4MoeDecoderLayer:
            layer_idx = extract_layer_index(prefix)
            return HpuQwen4MoeDecoderLayer(
                vllm_config=vllm_config,
                layer_type=config.layer_types[layer_idx],
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            Qwen3NextSparseMoeBlock,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size * config.hc_count
        )

        gaudi2_fp8_cfg = _get_gaudi2_fp8_config(vllm_config)
        use_fp8_hc = _gaudi2_fp8_flag(gaudi2_fp8_cfg, "fp8_hc", default=True)
        fp8_max = (
            float(gaudi2_fp8_cfg.get("fp8_max", GAUDI2_FP8_MAX))
            if gaudi2_fp8_cfg is not None
            else GAUDI2_FP8_MAX
        )

        if get_pp_group().is_last_rank:
            self.hyper_connection_mixer = HpuGatedResidual(
                hc_count=config.hc_count,
                hidden_size=config.hidden_size,
                hc_lowrank=config.hc_lowrank,
                rms_norm_eps=config.rms_norm_eps,
                params_dtype=vllm_config.model_config.dtype,
                use_mix=True,
                use_combine=False,
                use_gaudi2_fp8=use_fp8_hc,
                fp8_max=fp8_max,
            )
        else:
            self.hyper_connection_mixer = None

        # Populated by prepare_qwen4_caches() once KV caches are bound so every
        # compiled decoder layer runs with zero graph breaks on decode.
        self._caches_prepared: bool = False
        self._return_mtp_multi_hidden: bool = False
        self._mamba_block_size: int = int(vllm_config.cache_config.mamba_block_size or 0)
        self._layer_is_gdn: list[bool] = [
            (config.layer_types[i] == "linear_attention") for i in range(config.num_hidden_layers)
        ]
        self._layer_gdn_gid: list[int] = [0] * config.num_hidden_layers
        self._ple_refs: dict[int, HpuQwen4MoePLELayer] = {}

    def enable_mtp_multi_hidden(self, enable: bool = True) -> None:
        self._return_mtp_multi_hidden = bool(enable)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _build_step_metas(
        self,
        attn_metadata: Any,
        num_tokens: int,
        device: torch.device,
    ) -> tuple[dict[int, tuple], tuple | None, dict[int, tuple]]:
        """Extract all GDN, QSA, and PLE step metadata once outside compiled layers."""
        if not self._caches_prepared or attn_metadata is None:
            return {}, None, {}

        is_prompt = bool(getattr(attn_metadata, "is_prompt", False))
        load_all = getattr(attn_metadata, "load_indices_tensor", None)
        store_all = getattr(attn_metadata, "store_indices_tensor", None)
        if store_all is None:
            store_all = load_all
        spec_load_all = None if is_prompt else getattr(attn_metadata, "mamba_spec_load_indices", None)
        spec_store_all = None if is_prompt else getattr(attn_metadata, "mamba_spec_store_indices", None)
        query_start_loc = getattr(attn_metadata, "query_start_loc_p", None)
        has_init_p = getattr(attn_metadata, "has_initial_states_p", None) if is_prompt else None
        pad_mask = getattr(attn_metadata, "padding_mask_flat", None) if is_prompt else None
        seq_lens_t = getattr(attn_metadata, "seq_lens_tensor", None) if is_prompt else None
        mamba_blk_sz = self._mamba_block_size if is_prompt else 0

        def _slice_gid(t: torch.Tensor | None, gid: int) -> torch.Tensor | None:
            if t is None:
                return None
            if t.ndim > 1:
                return t[gid]
            return t

        def _slice_gid_2d(t: torch.Tensor | None, gid: int) -> torch.Tensor | None:
            if t is None:
                return None
            if t.ndim > 2:
                return t[gid]
            return t

        gdn_metas: dict[int, tuple] = {}
        for gid in set(self._layer_gdn_gid):
            ld = _slice_gid(load_all, gid)
            st = _slice_gid(store_all, gid)
            sp_ld = _slice_gid(spec_load_all, gid)
            sp_st = _slice_gid_2d(spec_store_all, gid)
            if is_prompt and ld is not None:
                prefill_num_seqs = int(ld.numel())
                prefill_seq_len = num_tokens // prefill_num_seqs if prefill_num_seqs > 0 else 0
            else:
                prefill_num_seqs = 0
                prefill_seq_len = 0
            gdn_metas[gid] = (
                is_prompt,
                ld,
                st,
                query_start_loc,
                has_init_p,
                pad_mask,
                mamba_blk_sz,
                prefill_num_seqs,
                prefill_seq_len,
                sp_ld,
                sp_st,
            )

        qsa_meta: tuple | None = None
        qsa_bt = getattr(attn_metadata, "qsa_block_table", None)
        qsa_pos = getattr(attn_metadata, "qsa_logical_positions", None)
        if qsa_bt is not None and qsa_pos is not None:
            bsz = qsa_pos.shape[0]
            qsa_gid = self._layer_gdn_gid[0] if len(self._layer_gdn_gid) > 0 else 0
            q_load = _slice_gid(spec_load_all, qsa_gid) if spec_load_all is not None else _slice_gid(load_all, qsa_gid)
            q_store = _slice_gid_2d(spec_store_all, qsa_gid) if spec_store_all is not None else _slice_gid(store_all, qsa_gid)
            if q_load is None:
                q_load = torch.arange(1, bsz + 1, dtype=torch.int32, device=device)
            if q_store is None:
                q_store = q_load
            qsa_meta = (
                qsa_bt,
                qsa_pos,
                attn_metadata.slot_mapping.reshape(-1),
                q_load,
                q_store,
                has_init_p,
                is_prompt,
                int(attn_metadata.block_size),
            )

        ple_metas: dict[int, tuple] = {}
        for lidx, ple_mod in self._ple_refs.items():
            pgid = ple_mod.gdn_cache_group_id_cpu
            p_load = _slice_gid(spec_load_all, pgid) if spec_load_all is not None else _slice_gid(load_all, pgid)
            p_store = _slice_gid_2d(spec_store_all, pgid) if spec_store_all is not None else _slice_gid(store_all, pgid)
            ple_metas[lidx] = (
                is_prompt,
                p_load,
                p_store,
                has_init_p,
                seq_lens_t,
                pad_mask,
            )

        return gdn_metas, qsa_meta, ple_metas

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            hidden_states = torch.cat([hidden_states] * self.config.hc_count, dim=-1)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate_tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        attn_metadata = get_forward_context().attn_metadata
        num_tokens = hidden_states.shape[0]
        gdn_metas, qsa_meta, ple_metas = self._build_step_metas(
            attn_metadata, num_tokens, hidden_states.device
        )

        # Initialize pending HC tensors as zeros (not None) so Layer 0 shares the
        # exact same torch.compile Dynamo signature as Layers 1..N-1.
        block_output: torch.Tensor | None = torch.zeros(
            (num_tokens, self.config.hidden_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        injection: torch.Tensor | None = torch.zeros(
            (num_tokens, self.config.hc_count),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        last_layer: HpuQwen4MoeDecoderLayer | None = None

        # Kick off PLE prefetch on CPU (for prefill overlap) or direct lookup.
        is_prompt = bool(getattr(attn_metadata, "is_prompt", False)) if attn_metadata is not None else False
        pre_ple_embs: dict[int, torch.Tensor] = {}
        if self._caches_prepared and self._ple_refs:
            if not is_prompt:
                # Decode (T <= 32): CPU lookup takes ~2.3 us -> transfer async H2D immediately.
                for lidx, ple_mod in self._ple_refs.items():
                    pre_ple_embs[lidx] = ple_mod.lookup_for_step(
                        attn_metadata=attn_metadata,
                        target_device=hidden_states.device,
                        target_dtype=hidden_states.dtype,
                        num_tokens=num_tokens,
                        fallback_input_ids=input_ids,
                    )
            else:
                for lidx, ple_mod in self._ple_refs.items():
                    ple_mod.start_prefetch(attn_metadata, fallback_input_ids=input_ids)
        elif self.start_layer < self.end_layer:
            first_ple = getattr(self.layers[self.start_layer], "ple", None)
            if first_ple is not None:
                first_ple.start_prefetch(attn_metadata, fallback_input_ids=input_ids)

        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            if not self._caches_prepared and layer_idx + 1 < self.end_layer:
                next_ple = getattr(self.layers[layer_idx + 1], "ple", None)
                if next_ple is not None:
                    next_ple.start_prefetch(attn_metadata, fallback_input_ids=input_ids)

            if self._caches_prepared:
                attn_meta = (
                    gdn_metas.get(self._layer_gdn_gid[layer_idx])
                    if self._layer_is_gdn[layer_idx]
                    else qsa_meta
                )
                ple_meta = ple_metas.get(layer_idx)
                ple_emb = pre_ple_embs.get(layer_idx)
                if ple_emb is None and layer_idx in self._ple_refs:
                    ple_emb = self._ple_refs[layer_idx].lookup_for_step(
                        attn_metadata=attn_metadata,
                        target_device=hidden_states.device,
                        target_dtype=hidden_states.dtype,
                        num_tokens=num_tokens,
                        fallback_input_ids=input_ids,
                    )
                hidden_states, block_output, injection = layer(
                    hidden_states=hidden_states,
                    prev_block_output=block_output,
                    prev_injection=injection,
                    positions=positions,
                    input_ids=None,
                    attn_step_meta=attn_meta,
                    ple_emb=ple_emb,
                    ple_step_meta=ple_meta,
                )
            else:
                hidden_states, block_output, injection = layer(
                    hidden_states=hidden_states,
                    prev_block_output=block_output,
                    prev_injection=injection,
                    positions=positions,
                    input_ids=input_ids,
                )

            if deepstack_input_embeds is not None and layer_idx < len(deepstack_input_embeds):
                ds = deepstack_input_embeds[f"deepstack_input_embeds_{layer_idx}"]
                ds = ds.unsqueeze(-2).expand(
                    *ds.shape[:-1], self.config.hc_count, self.config.hidden_size
                ).flatten(-2)
                if block_output is not None:
                    assert injection is not None
                    hidden_states = layer.mlp_hyper_connection.combine(
                        hidden_states, block_output, injection
                    )
                    block_output = None
                    injection = None
                hidden_states = hidden_states + ds

        if not get_pp_group().is_last_rank:
            if last_layer is not None and block_output is not None:
                assert injection is not None
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors({"hidden_states": hidden_states})

        assert self.hyper_connection_mixer is not None
        multi_hidden, sample_hidden_states, _ = self.hyper_connection_mixer(
            hidden_states, block_output, injection
        )
        if self._return_mtp_multi_hidden:
            return sample_hidden_states, (multi_hidden,)
        return sample_hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = maybe_fuse_shared_experts(
            weights,
            fused_shared_expert_layers=self.fused_shared_expert_layers,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        skip_substrs = (
            "hashstats_",
            "token_lookup",
            "hyper_connection_mixer.block_inject_weight",
        )
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={substr: None for substr in skip_substrs}
        )
        ignore_prefixes = (
            None
            if self.hyper_connection_mixer is not None
            else ["hyper_connection_mixer."]
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_prefixes=ignore_prefixes,
            ignore_unexpected_suffixes=_QWEN4_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)


class HpuQwen4MoeForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsMRoPE,
    SupportsPP,
    HpuQwen4MoeMixtureOfExperts,
    IsHybrid,
    SupportsReplaySSM,
):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model.", "mtp.": None}
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.scheduler_config = vllm_config.scheduler_config

        self.model = HpuQwen4MoeModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        gaudi2_fp8_cfg = _get_gaudi2_fp8_config(vllm_config)
        if get_pp_group().is_last_rank:
            if _gaudi2_fp8_flag(gaudi2_fp8_cfg, "fp8_lm_head", default=True) and bool(
                gaudi2_fp8_cfg is not None and gaudi2_fp8_cfg.get("quantize_lm_head", True)
            ):
                self.lm_head: nn.Module = HpuGaudi2FP8LMHead(
                    config.vocab_size,
                    config.hidden_size,
                    fp8_max=float(gaudi2_fp8_cfg.get("fp8_max", GAUDI2_FP8_MAX)),
                )
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
        self.set_moe_parameters(self.model.layers)

    def enable_mtp_multi_hidden(self, enable: bool = True) -> None:
        self.model.enable_mtp_multi_hidden(enable)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
            vllm_config.cache_config.use_replayssm,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> MambaStateShapes:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        cache_config = vllm_config.cache_config
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
            cache_config.replayssm_buffer_len if cache_config.use_replayssm else None,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        return {
            mamba_type: cls.get_mamba_state_copy_func()
            for mamba_type in mamba_types
        }

    @classmethod
    def get_mamba_specs_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[MambaSpec, ...]:
        return (
            MambaSpec(
                shapes=cls.get_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
            ),
        )


class HpuQwen4MoeProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Any:
        return self.ctx.model_config.hf_config


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=HpuQwen4MoeProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class HpuQwen4MoeForConditionalGeneration(
    Qwen3_5ForConditionalGeneration,
    HasInnerState,
    HpuQwen4MoeMixtureOfExperts,
    SupportsReplaySSM,
):
    """Qwen3-VL vision tower backed by the HPU Qwen4 MoE language model."""

    requires_raw_input_tokens = True

    packed_modules_mapping = Qwen3_5ForConditionalGeneration.packed_modules_mapping | {
        "qkv_proj": HpuQwen4MoeForCausalLM.packed_modules_mapping["qkv_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is None:
            raise ValueError(
                "HpuQwen4MoeForConditionalGeneration requires multimodal_config"
            )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = multimodal_config.language_model_only

        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.video_pruning_method = None
            self.video_pruning_rate = 0.0
            self._tokenizer = None
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names = ()
        else:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._init_video_pruning(multimodal_config)
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=config.text_config.rms_norm_eps,
                    quant_config=quant_config,
                    input_norm=build_mm_input_norm(self.model_config),
                    prefix=maybe_prefix(prefix, "visual"),
                )

        self.use_deepstack = (
            not self.language_model_only
            and bool(getattr(config.vision_config, "deepstack_visual_indexes", None))
            and not isinstance(self.visual, StageMissingLayer)
        )
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                )
                for _ in range(self.deepstack_num_level)
            ]
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_language_model(vllm_config):
            self.language_model = HpuQwen4MoeForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.language_model.model.layers)

    def enable_mtp_multi_hidden(self, enable: bool = True) -> None:
        self.language_model.enable_mtp_multi_hidden(enable)

    def process_weights_after_loading(self) -> None:
        if self.use_deepstack and self.deepstack_input_embeds[0].is_meta:
            self.deepstack_input_embeds = [
                torch.zeros_like(embed, device=self.visual.device)
                for embed in self.deepstack_input_embeds
            ]

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        if self.language_model_only:
            raise ValueError(
                "HpuQwen4Moe language_model_only does not accept multimodal embeddings"
            )
        is_multimodal = _require_is_multimodal(is_multimodal)
        if self.use_deepstack:
            deepstack_input_embeds, multimodal_embeddings = self._compute_deepstack_embeds(
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=multimodal_embeddings,
                is_multimodal=is_multimodal,
            )
        else:
            deepstack_input_embeds = None
        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
        if deepstack_input_embeds is not None:
            self._set_deepstack_input_embeds(deepstack_input_embeds)
        return inputs_embeds

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        if inputs_embeds is not None and get_pp_group().is_first_rank and self.use_deepstack:
            deepstack_input_embeds = self._get_deepstack_input_embeds(inputs_embeds.size(0))
        else:
            deepstack_input_embeds = None

        hidden_states = self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            deepstack_input_embeds=deepstack_input_embeds,
        )
        if inputs_embeds is not None and get_pp_group().is_first_rank and self.use_deepstack:
            self._clear_deepstack_input_embeds(inputs_embeds.size(0))
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None},
            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        return HpuQwen4MoeForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> MambaStateShapes:
        return HpuQwen4MoeForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return HpuQwen4MoeForCausalLM.get_mamba_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        return HpuQwen4MoeForCausalLM.get_mamba_state_copy_funcs(mamba_types)

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        return HpuQwen4MoeForCausalLM.get_mamba_specs_from_config(vllm_config)


def _remap_mtp_weight_name(name: str) -> str | None:
    """Map Qwen4Exp checkpoint weight paths into HpuQwen4MoeMTP."""
    for ckpt_prefix in ("model.language_model.", "language_model."):
        if name.startswith(ckpt_prefix):
            name = name.removeprefix(ckpt_prefix)
            break
    if name.startswith("model.mtp."):
        name = name.removeprefix("model.")
    if name.startswith("mtp."):
        return name.replace("mtp.", "model.", 1)
    # embed_tokens and lm_head are shared from the target model by EagleProposer.
    return None


class HpuQwen4MoeMultiTokenPredictor(nn.Module):
    """Native HPU 1-layer Qwen4 Multi-Token Predictor (Scheme A dual hidden stream)."""

    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        params_dtype = vllm_config.model_config.dtype
        self.config = config
        self.vocab_size = int(config.vocab_size)
        self.hidden_size = int(config.hidden_size)
        self.hc_count = int(config.hc_count)
        self.mtp_start_layer_idx = int(config.num_hidden_layers)
        self.num_mtp_layers = int(getattr(config, "mtp_num_hidden_layers", 1) or 1)

        gaudi2_fp8_cfg = _get_gaudi2_fp8_config(vllm_config)
        use_fp8_hc = _gaudi2_fp8_flag(gaudi2_fp8_cfg, "fp8_hc", default=True)
        fp8_max = (
            float(gaudi2_fp8_cfg.get("fp8_max", GAUDI2_FP8_MAX))
            if gaudi2_fp8_cfg is not None
            else GAUDI2_FP8_MAX
        )

        # Replaced by EagleProposer._maybe_share_embeddings with target's embed_tokens.
        self.embed_tokens: nn.Module = VocabParallelEmbedding(self.vocab_size, self.hidden_size)

        spec_cfg = vllm_config.speculative_config
        if spec_cfg is not None and spec_cfg.draft_model_config is not None:
            draft_vllm_config = replace(vllm_config, model_config=spec_cfg.draft_model_config)
            draft_vllm_config.quant_config = None
        else:
            draft_vllm_config = vllm_config

        with set_current_vllm_config(draft_vllm_config, prefix=prefix):
            self.fc_embedding = nn.Linear(
                self.hidden_size,
                self.hidden_size,
                bias=False,
                dtype=params_dtype,
            )
            self.fc_hidden = nn.Linear(
                self.hidden_size,
                self.hidden_size,
                bias=False,
                dtype=params_dtype,
            )
            self.layers = nn.ModuleList(
                [
                    HpuQwen4MoeDecoderLayer(
                        vllm_config=draft_vllm_config,
                        layer_type="qwen_sparse_attention",
                        prefix=f"{prefix}.layers.{self.mtp_start_layer_idx + idx}",
                    )
                    for idx in range(self.num_mtp_layers)
                ]
            )

        self.pre_fc_norm_embedding = HpuGemmaRMSNorm(
            self.hidden_size, eps=config.rms_norm_eps, dtype=params_dtype
        )
        self.pre_fc_norm_hidden = HpuGemmaRMSNorm(
            self.hidden_size * self.hc_count, eps=config.rms_norm_eps, dtype=params_dtype
        )
        self.hyper_connection_mixer = HpuGatedResidual(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            params_dtype=params_dtype,
            use_mix=True,
            use_combine=False,
            use_gaudi2_fp8=use_fp8_hc,
            fp8_max=fp8_max,
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], self.hidden_size * self.hc_count
        )
        self._caches_prepared: bool = False
        self._gdn_cache_group_id_cpu: int = 0
        self._draft_ring_scratch_base: int = 0

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _project_inputs(
        self,
        inputs_embeds: torch.Tensor,
        h_2d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-FC norms + embedding/hidden projections (compiled as one region)."""
        emb_norm = self.pre_fc_norm_embedding(inputs_embeds)
        hid_norm = self.pre_fc_norm_hidden(h_2d)
        prev_block_output = self.fc_embedding(emb_norm)
        h_proj = self.fc_hidden(
            hid_norm.view(h_2d.shape[0], self.hc_count, self.hidden_size)
        ).flatten(-2)
        return prev_block_output, h_proj

    def _build_qsa_step_meta(
        self,
        attn_metadata: Any,
        device: torch.device,
    ) -> tuple | None:
        if not self._caches_prepared or attn_metadata is None:
            return None
        qsa_bt = getattr(attn_metadata, "qsa_block_table", None)
        qsa_pos = getattr(attn_metadata, "qsa_logical_positions", None)
        if qsa_bt is None or qsa_pos is None:
            return None
        bsz = qsa_pos.shape[0]
        is_prompt = bool(getattr(attn_metadata, "is_prompt", False))
        load_all = getattr(attn_metadata, "load_indices_tensor", None)
        store_all = getattr(attn_metadata, "store_indices_tensor", None)
        spec_load = None if is_prompt else getattr(attn_metadata, "mamba_spec_load_indices", None)
        spec_store = None if is_prompt else getattr(attn_metadata, "mamba_spec_store_indices", None)
        gid = self._gdn_cache_group_id_cpu

        def _select_group(t: torch.Tensor | None, min_ndim: int) -> torch.Tensor | None:
            if t is None:
                return None
            return t[gid] if t.ndim > min_ndim else t

        q_load = _select_group(spec_load, 1) if spec_load is not None else _select_group(load_all, 1)
        q_store = _select_group(spec_store, 2) if spec_store is not None else _select_group(store_all, 1)
        if q_load is None:
            q_load = torch.arange(1, bsz + 1, dtype=torch.int32, device=device)
        if q_store is None:
            q_store = q_load
        has_init_p = getattr(attn_metadata, "has_initial_states_p", None) if is_prompt else None
        return (
            qsa_bt,
            qsa_pos,
            attn_metadata.slot_mapping.reshape(-1),
            q_load,
            q_store,
            has_init_p,
            is_prompt,
            int(attn_metadata.block_size),
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attn_metadata: Any = None,
        spec_step_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert hidden_states is not None
        hc_count = self.hc_count
        hidden_size = self.hidden_size
        h_2d = hidden_states.reshape(-1, hc_count * hidden_size)
        num_tokens = h_2d.shape[0]

        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids.reshape(-1).clamp_min(0))
        else:
            inputs_embeds = inputs_embeds.reshape(-1, hidden_size)

        if positions.ndim == 2 and positions.shape[0] == 3 and positions.shape[1] == num_tokens:
            pos_arg = positions
        else:
            pos_arg = positions.reshape(-1)

        if attn_metadata is None:
            try:
                attn_metadata = get_forward_context().attn_metadata
            except Exception:
                attn_metadata = None
        qsa_meta = self._build_qsa_step_meta(attn_metadata, h_2d.device)

        prev_block_output, h_proj = self._project_inputs(inputs_embeds, h_2d)

        layer = self.layers[spec_step_idx % self.num_mtp_layers]
        h_out, block_output, injection = layer(
            hidden_states=h_proj,
            prev_block_output=prev_block_output,
            prev_injection=None,
            positions=pos_arg,
            input_ids=None,
            attn_step_meta=qsa_meta,
        )
        multi_hidden, sample_hidden_states, _ = self.hyper_connection_mixer(
            h_out, block_output, injection
        )
        return sample_hidden_states, multi_hidden

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"hyper_connection_mixer.block_inject_weight": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)


class HpuQwen4MoeMTP(nn.Module, SupportsPP, HpuQwen4MoeMixtureOfExperts):
    """Standalone HPU Qwen4 1-Layer MTP draft model (supports BF16 and Gaudi2 FP8)."""

    packed_modules_mapping = HpuQwen4MoeForCausalLM.packed_modules_mapping

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.config = config
        self.quant_config = vllm_config.quant_config

        self.model = HpuQwen4MoeMultiTokenPredictor(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "mtp"),
        )
        # Replaced by EagleProposer._maybe_share_lm_head with target's lm_head.
        self.lm_head: nn.Module = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
        self.set_moe_parameters(self.model.layers)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attn_metadata: Any = None,
        spec_step_idx: int = 0,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(
            input_ids=input_ids,
            positions=positions,
            hidden_states=hidden_states,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            attn_metadata=attn_metadata,
            spec_step_idx=spec_step_idx,
        )

    def compute_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def _remapped():
            for name, weight in weights:
                mapped = _remap_mtp_weight_name(name)
                if mapped is not None:
                    yield mapped, weight

        mapper = WeightsMapper(
            orig_to_new_substr={"hyper_connection_mixer.block_inject_weight": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(_remapped(), mapper=mapper)


def prepare_qwen4_caches(model: nn.Module, block_size: int) -> int:
    """Pre-bind QSA/PLE caches and cache group IDs after initialize_kv_cache.

    Enables zero-graph-break static compilation across all 40 Qwen4 target layers
    and any attached Qwen4 MTP draft layers.
    """
    if hasattr(model, "model") and not isinstance(
        model, (HpuQwen4MoeModel, HpuQwen4MoeMultiTokenPredictor)
    ):
        inner = model.model
        if hasattr(inner, "language_model") or isinstance(
            inner, (HpuQwen4MoeModel, HpuQwen4MoeMultiTokenPredictor)
        ):
            model = inner

    total_bound = 0
    for m in model.modules():
        if isinstance(m, HpuQwen4MoeModel):
            bound = 0
            gids = [0] * len(m.layers)
            ple_refs: dict[int, HpuQwen4MoePLELayer] = {}
            for idx, layer in enumerate(m.layers):
                orig = getattr(layer, "_orig_mod", layer)
                if getattr(orig, "layer_type", "") == "linear_attention" and hasattr(orig, "linear_attn"):
                    gid = int(getattr(orig.linear_attn, "cache_group_id_cpu", 0))
                    gids[idx] = gid
                if hasattr(orig, "self_attn") and isinstance(orig.self_attn, HpuQwen4MoeQSAAttention):
                    if orig.self_attn.bind_qsa_caches(block_size=block_size):
                        bound += 1
                ple = getattr(orig, "ple", None)
                if ple is not None:
                    dev = ple.conv1d.weight.device
                    dtype = ple.conv1d.weight.dtype
                    ple._ensure_conv_state(dev, dtype)
                    ple_refs[idx] = ple

            m._layer_gdn_gid = gids
            m._ple_refs = ple_refs
            m._caches_prepared = bound > 0
            total_bound += bound
            logger.info(
                "Prepared Qwen4 zero-break caches: %d QSA layers bound, %d PLE layers ready",
                bound,
                len(ple_refs),
            )
        elif isinstance(m, HpuQwen4MoeMultiTokenPredictor):
            mtp_bound = 0
            scratch_reserve = 64
            for layer in m.layers:
                orig = getattr(layer, "_orig_mod", layer)
                if hasattr(orig, "self_attn") and isinstance(orig.self_attn, HpuQwen4MoeQSAAttention):
                    sa = orig.self_attn
                    if sa.bind_qsa_caches(block_size=block_size):
                        base_slots = sa._get_num_gdn_slots()
                        if sa._key_cache is not None:
                            num_kv_blks = sa._key_cache.shape[0] // int(block_size)
                            sa.indexer.ensure_caches(
                                num_kv_blocks=num_kv_blks,
                                block_size=int(block_size),
                                num_state_slots=base_slots + scratch_reserve,
                                device=sa._key_cache.device,
                                dtype=sa._key_cache.dtype,
                            )
                        m._gdn_cache_group_id_cpu = int(sa.gdn_cache_group_id_cpu)
                        m._draft_ring_scratch_base = base_slots
                        mtp_bound += 1
            m._caches_prepared = mtp_bound > 0
            total_bound += mtp_bound
            logger.info(
                "Prepared Qwen4 MTP zero-break caches: %d QSA draft layers bound (gid=%d, scratch_base=%d)",
                mtp_bound,
                m._gdn_cache_group_id_cpu,
                m._draft_ring_scratch_base,
            )
    return total_bound


__all__ = [
    "HpuBF16SharedExpertMLP",
    "HpuGaudi2FP8Experts",
    "HpuGaudi2FP8LMHead",
    "HpuGaudi2FP8Linear",
    "HpuGaudi2FP8SharedExpertMLP",
    "HpuGaudi2FP8SparseMoeBlock",
    "HpuGatedResidual",
    "HpuGemmaRMSNorm",
    "HpuGroupedGemmaRMSNorm",
    "HpuQSAIndexer",
    "HpuQwen4MoeDecoderLayer",
    "HpuQwen4MoeForCausalLM",
    "HpuQwen4MoeForConditionalGeneration",
    "HpuQwen4MoeMTP",
    "HpuQwen4MoeModel",
    "HpuQwen4MoeMultiTokenPredictor",
    "HpuQwen4MoeNGramEmbedding",
    "HpuQwen4MoePLELayer",
    "HpuQwen4MoeQSAAttention",
    "apply_hpu_mrope",
    "prepare_qwen4_caches",
    "prepare_qwen4_hc_weights",
]
