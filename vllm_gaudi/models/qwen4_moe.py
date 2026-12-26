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
import types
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
from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc
from vllm_gaudi.ops.hpu_moe_combine import (
    GAUDI2_FP8_MAX,
    gaudi2_fp8_linear,
    gather_silu_gaudi2_fp8_moe,
    pigeonhole_batched_gaudi2_fp8_moe,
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
            os.environ.get("VLLM_QWEN4_FP8_MOE_GATHER_MAX_TOKENS", "128")
        )
        self.batched_prefill_max_tokens = int(
            os.environ.get("VLLM_QWEN4_BATCHED_PREFILL_MOE_MAX_TOKENS", "16384")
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
        self.weights_transposed: bool = False

    def prepare_fp8_moe_op(self) -> bool:
        """Optionally transpose expert weights to [E, K, N] for S0.1 TPC MoE and bind Habana MoE views."""
        if self.gate_up_proj.device.type != "hpu":
            self._moe_op_box = None
            return False

        from vllm_gaudi import envs as hpu_envs
        from vllm_gaudi.extension.ops import VllmMixtureOfExpertsOpFP8PerChannel
        from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

        want_trans = (
            bool(hpu_envs.VLLM_QWEN4_MOE_TRANSPOSED)
            and qtpc.available
            and os.environ.get("VLLM_QWEN4_DISABLE_TPC_MOE", "0") != "1"
            and self.num_experts <= 256
            and (self.hidden_size % 256) == 0
            and self.hidden_size <= 4096
            and (self.intermediate_size % 256) == 0
            and self.intermediate_size <= 2048
        )
        if want_trans and not self.weights_transposed:
            dev = self.gate_up_proj.device
            with torch.no_grad():
                w13_t = torch.empty(
                    (self.num_experts, self.hidden_size, 2 * self.intermediate_size),
                    dtype=torch.uint8,
                    device=dev,
                )
                for e0 in range(0, self.num_experts, 32):
                    e1 = min(e0 + 32, self.num_experts)
                    w13_t[e0:e1].copy_(
                        self.gate_up_proj.data[e0:e1]
                        .view(torch.uint8)
                        .transpose(1, 2)
                        .contiguous()
                    )
                self.gate_up_proj.data = w13_t.view(torch.float8_e4m3fn)
                del w13_t

                w2_t = torch.empty(
                    (self.num_experts, self.intermediate_size, self.hidden_size),
                    dtype=torch.uint8,
                    device=dev,
                )
                for e0 in range(0, self.num_experts, 32):
                    e1 = min(e0 + 32, self.num_experts)
                    w2_t[e0:e1].copy_(
                        self.down_proj.data[e0:e1]
                        .view(torch.uint8)
                        .transpose(1, 2)
                        .contiguous()
                    )
                self.down_proj.data = w2_t.view(torch.float8_e4m3fn)
                del w2_t
            self.weights_transposed = True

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
                weights_transposed=self.weights_transposed,
            )
        if x.shape[0] <= self.batched_prefill_max_tokens:
            batched_out = pigeonhole_batched_gaudi2_fp8_moe(
                w13_fp8=self.gate_up_proj,
                w13_scale_inv=self.gate_up_proj_scale_inv,
                w2_fp8=self.down_proj,
                w2_scale_inv=self.down_proj_scale_inv,
                x=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                ep_rank=0,
                fp8_max=self.fp8_max,
                weights_transposed=self.weights_transposed,
            )
            if batched_out is not None:
                return batched_out
        return self._moe_op_box[0](
            x,
            topk_ids,
            topk_weights,
            permuted_weights=not self.weights_transposed,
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
        # Optional post-load fused BF16 projection: [gate, shared_expert_gate, shared_expert.gate_up_proj].
        self.register_buffer("_fused_gate_se_w", None, persistent=False)
        self._fused_has_se_gu: bool = False

    def prepare_fused_weights(self) -> bool:
        """Fuse BF16 router + shared_expert_gate (+ shared_expert gate_up) into one GEMM (zero extra HBM)."""
        w_gate = getattr(self.gate, "weight", None)
        w_seg = getattr(self.shared_expert_gate, "weight", None)
        if (
            not isinstance(w_gate, torch.Tensor)
            or not isinstance(w_seg, torch.Tensor)
            or w_gate.dtype != torch.bfloat16
            or w_seg.dtype != torch.bfloat16
            or w_gate.shape != (self.n_routed_experts, self.hidden_size)
            or w_seg.shape != (1, self.hidden_size)
            or getattr(self.gate, "bias", None) is not None
            or getattr(self.shared_expert_gate, "bias", None) is not None
            or w_gate.device != w_seg.device
        ):
            self._fused_gate_se_w = None
            self._fused_has_se_gu = False
            return False
        with torch.no_grad():
            if (
                isinstance(self.shared_expert, HpuBF16SharedExpertMLP)
                and self.shared_expert.gate_up_proj.weight.dtype == torch.bfloat16
                and self.shared_expert.gate_up_proj.bias is None
                and self.shared_expert.gate_up_proj.weight.device == w_gate.device
            ):
                w_gu = self.shared_expert.gate_up_proj.weight
                fused = torch.cat([w_gate.detach(), w_seg.detach(), w_gu.detach()], dim=0).contiguous()
                self._fused_gate_se_w = fused
                self._fused_has_se_gu = True
                w_gate.data = fused[: self.n_routed_experts]
                w_seg.data = fused[self.n_routed_experts : self.n_routed_experts + 1]
                w_gu.data = fused[self.n_routed_experts + 1 :]
                return True
            if self.shared_expert is not None:
                fused = torch.cat([w_gate.detach(), w_seg.detach()], dim=0).contiguous()
                self._fused_gate_se_w = fused
                self._fused_has_se_gu = False
                w_gate.data = fused[: self.n_routed_experts]
                w_seg.data = fused[self.n_routed_experts : self.n_routed_experts + 1]
                return True
        self._fused_gate_se_w = None
        self._fused_has_se_gu = False
        return False

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, orig_shape[-1])

        se_gate: torch.Tensor | None = None
        se_gu: torch.Tensor | None = None
        if self._fused_gate_se_w is not None:
            fused_out = F.linear(x, self._fused_gate_se_w)
            router_logits = fused_out[:, : self.n_routed_experts]
            se_gate = fused_out[:, self.n_routed_experts : self.n_routed_experts + 1]
            if self._fused_has_se_gu:
                se_gu = fused_out[:, self.n_routed_experts + 1 :]
        else:
            router_logits, _ = self.gate(x)
        if (
            qtpc.available
            and x.device.type == "hpu"
            and x.dtype == torch.bfloat16
            and x.shape[0] <= self.experts.gather_max_tokens
            and self.n_routed_experts <= 512
            and self.top_k <= 64
        ):
            topk_weights, topk_ids = qtpc.moe_router_topk(
                router_logits.contiguous(), self.top_k, 1 if self.renormalize else 0
            )
        elif self.renormalize:
            # Softmax is strictly monotone: topk(logits) + softmax(topk_logits)
            # is mathematically identical to topk(softmax(logits)) renormalized,
            # while shrinking the softmax width by E/K (32x for E=256, K=8).
            topk_logits, topk_ids = torch.topk(router_logits, k=self.top_k, dim=-1)
            topk_weights = F.softmax(topk_logits.float(), dim=-1).to(x.dtype)
        else:
            routing_weights = F.softmax(router_logits.float(), dim=-1)
            topk_weights, topk_ids = torch.topk(routing_weights, k=self.top_k, dim=-1)
            topk_weights = topk_weights.to(x.dtype)

        routed_out = self.experts(x, topk_ids, topk_weights)

        if self.shared_expert is not None:
            if se_gate is None:
                se_gate, _ = self.shared_expert_gate(x)
            if se_gu is not None and isinstance(self.shared_expert, HpuBF16SharedExpertMLP):
                g_h, u_h = se_gu.chunk(2, dim=-1)
                se_act = (F.silu(g_h.float()) * u_h.float()).to(x.dtype)
                shared_out = F.linear(se_act, self.shared_expert.down_proj.weight)
                shared_out = (shared_out.float() * torch.sigmoid(se_gate.float())).to(x.dtype)
            else:
                shared_out = self.shared_expert(x)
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
        self._hc_tpc_max_tokens = int(
            os.environ.get("VLLM_QWEN4_HC_TPC_MAX_TOKENS", "256")
        )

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
        self.register_buffer("_hc_norm_w_p1_bf16", None, persistent=False)
        self.register_buffer("_hc_norm_ones_bf16", None, persistent=False)
        self.register_buffer("_hc_norm_w_p1_flat", None, persistent=False)
        self.register_buffer("_w_down_inject", None, persistent=False)
        self.register_buffer("_w_down_inject_scaled", None, persistent=False)
        self.register_buffer("_w_down_scaled", None, persistent=False)
        self.register_buffer("_tpc_dummy_bf16", None, persistent=False)

    def _apply_mix_down(self, xn: torch.Tensor) -> torch.Tensor:
        if self.use_gaudi2_fp8:
            return self.input_mix_weight_down(xn)
        return F.linear(xn, self.input_mix_weight_down.weight)

    def _apply_mix_up(self, down: torch.Tensor) -> torch.Tensor:
        if self.use_gaudi2_fp8:
            return self.input_mix_weight_up(down)
        return F.linear(down, self.input_mix_weight_up.weight)

    def prepare_fused_weights(self, skip_bf16_dups: bool = False) -> None:
        """Fuse down+inject projections and cache FP32 (1 + hc_norm.weight) after weight load."""
        with torch.no_grad():
            self._hc_norm_w_p1 = (
                1.0 + self.hc_norm.weight.detach().float()
            ).view(1, self.hc_count, self.hidden_size).contiguous()
            self._hc_norm_w_p1_bf16 = self._hc_norm_w_p1.to(torch.bfloat16).contiguous()
            self._hc_norm_ones_bf16 = torch.ones(
                (self.hidden_size,), dtype=torch.bfloat16, device=self.hc_norm.weight.device
            )
            self._hc_norm_w_p1_flat = self._hc_norm_w_p1.reshape(-1).contiguous()
            self._tpc_dummy_bf16 = torch.zeros(
                (1, 1), dtype=torch.bfloat16, device=self.hc_norm.weight.device
            )
            inv_hc = 1.0 / self.hc_count
            if skip_bf16_dups:
                self._w_down_inject = None
                self._w_down_inject_scaled = None
                self._w_down_scaled = None
            elif self.use_mix and self.use_combine and not self.use_gaudi2_fp8:
                self._w_down_inject = torch.cat(
                    [
                        self.input_mix_weight_down.weight.detach(),
                        self.block_inject_weight.weight.detach(),
                    ],
                    dim=0,
                ).contiguous()
                self._w_down_inject_scaled = (self._w_down_inject * inv_hc).contiguous()
                self._w_down_scaled = None
            elif self.use_mix and not self.use_gaudi2_fp8:
                self._w_down_inject = None
                self._w_down_inject_scaled = None
                self._w_down_scaled = (
                    self.input_mix_weight_down.weight.detach() * inv_hc
                ).contiguous()
            else:
                self._w_down_inject = None
                self._w_down_inject_scaled = None
                self._w_down_scaled = None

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
        num_rows = hyper_input.numel() // self.hyper_hidden_size
        if (
            qtpc.available
            and num_rows <= self._hc_tpc_max_tokens
            and hyper_input.device.type == "hpu"
            and hyper_input.dtype == torch.bfloat16
            and self.hc_count == 4
            and (self.hidden_size % 128) == 0
            and self.hidden_size <= 3072
            and self._hc_norm_w_p1_flat is not None
            and self.use_mix
            and (
                self.use_gaudi2_fp8
                or self._w_down_inject_scaled is not None
                or self._w_down_scaled is not None
            )
        ):
            lead_shape = hyper_input.shape[:-1]
            h_2d = hyper_input.reshape(-1, self.hyper_hidden_size).contiguous()
            has_prev = 1 if prev_block_output is not None else 0
            has_inj = 1 if (prev_block_output is not None and prev_injection is not None) else 0
            po_2d = (
                prev_block_output.reshape(-1, self.hidden_size).contiguous()
                if has_prev
                else self._tpc_dummy_bf16
            )
            pi_2d = (
                prev_injection.reshape(-1, self.hc_count).contiguous()
                if has_inj
                else self._tpc_dummy_bf16
            )
            h_out, xn = qtpc.hc_combine_rmsnorm(
                h_2d,
                po_2d,
                pi_2d,
                self._hc_norm_w_p1_flat,
                has_prev,
                has_inj,
                self.hc_norm.variance_epsilon,
            )
            if self._w_down_inject_scaled is not None:
                di = F.linear(xn, self._w_down_inject_scaled)
                down = F.silu(di[:, : self.hc_lowrank])
                inj_out: torch.Tensor | None = 2.0 * torch.sigmoid(di[:, self.hc_lowrank :])
            elif self._w_down_scaled is not None:
                down = F.silu(F.linear(xn, self._w_down_scaled))
                inj_out = None
            else:
                inv_hc = 1.0 / self.hc_count
                down = F.silu(self._apply_mix_down(xn) * inv_hc)
                inj_out = (
                    2.0 * torch.sigmoid(F.linear(xn, self.block_inject_weight.weight) * inv_hc)
                    if self.use_combine
                    else None
                )
            up_out = self._apply_mix_up(down)
            mixed = qtpc.hc_gate_mix(up_out, xn)
            return (
                h_out.reshape(*lead_shape, self.hyper_hidden_size),
                mixed.reshape(*lead_shape, self.hidden_size),
                inj_out.reshape(*lead_shape, self.hc_count) if inj_out is not None else None,
            )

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
            # Note: torch.ops.hpu.rms_norm_fast requires a 1D [H] weight (so per-stream
            # w_p1_bf16 must be multiplied separately), which breaks Synapse SRAM fusion
            # with `x_grp + bo * inj` inside the full compiled decoder layer (+33-50 ms/chunk
            # regression at T=8192 vs fused pure-PyTorch RMSNorm). Keep opt-in only.
            if (
                os.environ.get("VLLM_QWEN4_HC_FAST_NORM", "0") == "1"
                and x_grp.device.type == "hpu"
                and orig_dtype == torch.bfloat16
                and self._hc_norm_w_p1_bf16 is not None
                and self._hc_norm_ones_bf16 is not None
            ):
                xn_unit, _ = torch.ops.hpu.rms_norm_fast(
                    x_grp, self._hc_norm_ones_bf16, float(self.hc_norm.variance_epsilon)
                )
                xn_grp = xn_unit * self._hc_norm_w_p1_bf16
            else:
                xf = x_grp.float()
                var = xf.square().mean(dim=-1, keepdim=True)
                xn_grp = (
                    xf * torch.rsqrt(var + self.hc_norm.variance_epsilon) * self._hc_norm_w_p1
                ).to(orig_dtype)
            xn = xn_grp.reshape(-1, self.hyper_hidden_size)
            inv_hc = 1.0 / self.hc_count
            if self._w_down_inject_scaled is not None:
                di = F.linear(xn, self._w_down_inject_scaled)
                down = F.silu(di[:, : self.hc_lowrank])
                inj_out: torch.Tensor | None = 2.0 * torch.sigmoid(di[:, self.hc_lowrank :])
            elif self._w_down_scaled is not None:
                down = F.silu(F.linear(xn, self._w_down_scaled))
                inj_out = None
            elif self._w_down_inject is not None:
                di = F.linear(xn, self._w_down_inject) * inv_hc
                down = F.silu(di[:, : self.hc_lowrank])
                inj_out = 2.0 * torch.sigmoid(di[:, self.hc_lowrank :])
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


QWEN4_QSA_MAX_TAIL_REQS = 32
QWEN4_QSA_TAIL_SLOTS = 1 + 2 * QWEN4_QSA_MAX_TAIL_REQS  # 65 (slot 0 = sealed sentinel)


def _qwen4_direct_native_requested() -> bool:
    if (
        os.environ.get("VLLM_QWEN4_DIRECT_ENGINE", "1").strip().lower() in ("0", "false")
        or os.environ.get("VLLM_QWEN4_DIRECT_PREFILL", "1").strip().lower() in ("0", "false")
        or os.environ.get("VLLM_QWEN4_DIRECT_NATIVE_WEIGHTS", "1").strip().lower() in ("0", "false")
    ):
        return False
    try:
        from vllm_gaudi.ops import hpu_direct as _hpu_direct
        return bool(_hpu_direct.is_available())
    except Exception:
        return False


def prepare_qwen4_hc_weights(model: nn.Module, skip_stage0_dups: bool | None = None) -> int:
    """Post-load Qwen4 prep: fuse HyperConnections, MoE gate+SE projections, and FP8 MoE ops."""
    count = 0
    fp8_moe_count = 0
    fused_moe_proj = 0
    prefill_fp8_proj = 0
    raw_model = model.model if type(model).__name__ == "HpuModelAdapter" else model
    is_mtp = isinstance(raw_model, (HpuQwen4MoeMultiTokenPredictor, HpuQwen4MoeMTP))
    if skip_stage0_dups is None:
        vis_cfg = getattr(getattr(raw_model, "config", None), "vision_config", None)
        has_deepstack = bool(getattr(vis_cfg, "deepstack_visual_indexes", None))
        eff_skip_dups = (
            not is_mtp
            and not has_deepstack
            and get_tensor_model_parallel_world_size() == 1
            and _qwen4_direct_native_requested()
        )
    else:
        eff_skip_dups = (not is_mtp) and bool(skip_stage0_dups)
    for module in model.modules():
        if isinstance(module, HpuGatedResidual):
            module.prepare_fused_weights(skip_bf16_dups=eff_skip_dups)
            count += 1
        elif isinstance(module, HpuGaudi2FP8Experts):
            if module.prepare_fp8_moe_op():
                fp8_moe_count += 1
        elif isinstance(module, HpuGaudi2FP8SparseMoeBlock):
            if not eff_skip_dups and module.prepare_fused_weights():
                fused_moe_proj += 1
        elif not is_mtp and not eff_skip_dups and hasattr(module, "prepare_prefill_fp8_proj"):
            if module.prepare_prefill_fp8_proj():
                prefill_fp8_proj += 1
    if fp8_moe_count > 0 or fused_moe_proj > 0 or prefill_fp8_proj > 0:
        logger.info(
            "Prepared Qwen4 post-load fusions: %d HC mixers, %d FP8 MoE ops, %d MoE gate+SE, "
            "%d prefill scalar-FP8 projs (skip_stage0_dups=%s)",
            count,
            fp8_moe_count,
            fused_moe_proj,
            prefill_fp8_proj,
            eff_skip_dups,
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


def compute_qwen4_rope_cs128(
    rotary_emb: nn.Module,
    positions: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Compute ``[T, 128]`` FP32 ``[cos32, cos32, -sin32, +sin32]`` for TPC RoPE64."""
    safe_pos = positions.clamp_min(0).long()
    is_mrope_3d = (
        safe_pos.ndim == 2
        and safe_pos.shape[0] == 3
        and safe_pos.shape[1] == num_tokens
    )
    if not is_mrope_3d:
        safe_pos = safe_pos.reshape(-1)
    cache = rotary_emb.cos_sin_cache
    if cache.device != positions.device:
        cache = cache.to(device=positions.device)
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
    cf = cos.float()
    sf = sin.float()
    return torch.cat((cf, cf, -sf, sf), dim=-1).contiguous()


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


@torch._dynamo.disable
def _archive_single_qsa_tail_block(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_block_scales: torch.Tensor,
    kv_tail_bf16: torch.Tensor,
    phys_blk: int,
    tail_slot: int,
    block_size: int = 128,
) -> None:
    """Archive all 128 lossless BF16 rows of ``kv_tail_bf16[tail_slot]`` into FP8 Main KV and seal ``col 4 = 0``."""
    num_kv_heads = int(key_cache.shape[1])
    head_dim = int(key_cache.shape[2])
    tk = kv_tail_bf16[tail_slot, :block_size, 0, :].view(block_size, num_kv_heads, head_dim)
    tv = kv_tail_bf16[tail_slot, :block_size, 1, :].view(block_size, num_kv_heads, head_dim)
    k_am = tk.abs().amax(dim=(0, 2)).float()
    v_am = tv.abs().amax(dim=(0, 2)).float()
    sc = (torch.cat([k_am, v_am], dim=0) * (1.0 / 224.0)).clamp_min(1e-6)
    inv_k = (1.0 / sc[:2]).view(1, num_kv_heads, 1)
    inv_v = (1.0 / sc[2:]).view(1, num_kv_heads, 1)
    base = phys_blk * block_size
    key_cache[base : base + block_size].copy_(
        (tk.float() * inv_k).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)
    )
    value_cache[base : base + block_size].copy_(
        (tv.float() * inv_v).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)
    )
    kv_block_scales[phys_blk, :4].copy_(sc)
    if kv_block_scales.shape[1] >= 5:
        kv_block_scales.view(torch.int32)[phys_blk, 4] = 0


@torch._dynamo.disable
def seal_qsa_open_tail_blocks(model: nn.Module, phys_blks: list[int]) -> None:
    """Seal any still-open Path-1 BF16 tail blocks across QSA layers before freeing a finished APC request."""
    if not phys_blks:
        return
    for m in model.modules():
        if isinstance(m, HpuQwen4MoeQSAAttention):
            kc = getattr(m, "_key_cache", None)
            vc = getattr(m, "_value_cache", None)
            bsc = getattr(m, "_kv_block_scales", None)
            tail = getattr(m, "_kv_tail_bf16", None)
            if (
                kc is None
                or vc is None
                or bsc is None
                or tail is None
                or kc.dtype != torch.float8_e4m3fn
                or bsc.shape[1] < 5
            ):
                continue
            bs = int(getattr(m, "_cached_block_size", 128))
            sc_i32 = bsc.view(torch.int32)
            for pb in phys_blks:
                pbi = int(pb)
                if 0 < pbi < bsc.shape[0] and (pbi + 1) * bs <= kc.shape[0]:
                    ts = int(sc_i32[pbi, 4].item())
                    if 0 < ts < tail.shape[0]:
                        _archive_single_qsa_tail_block(kc, vc, bsc, tail, pbi, ts, bs)


@torch._dynamo.disable
def _save_qsa_unified_fp8_kv_path1(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slots_l: torch.Tensor,
    k_val: torch.Tensor,
    v_val: torch.Tensor,
    kv_block_scales: torch.Tensor,
    kv_tail_bf16: torch.Tensor | None = None,
    kv_default_scales: torch.Tensor | None = None,
    qsa_block_table: torch.Tensor | None = None,
    logical_pos: torch.Tensor | None = None,
    req_tail_ids: list[int] | torch.Tensor | None = None,
    block_size: int = 128,
) -> None:
    """Physical-block-aligned Path-1 Unified FP8 Main KV + Lossless BF16 Active-Tail Ring writer.

    Fixes cross-block offset misalignment on unaligned continuations (``lpos_start % 128 != 0``),
    strictly filters null block ``0`` and all 128 ``_PAD_BLOCK_ID`` slots, vectorizes complete
    128-token blocks at exact ``1.0 / 224.0``, and maintains ``kv_tail_bf16`` + ``col 4`` ``int32``
    ``tail_slot`` tags on open partial blocks.
    """
    total_slots = int(key_cache.shape[0])
    num_total_blks = total_slots // block_size
    num_kv_heads = int(key_cache.shape[1])
    head_dim = int(key_cache.shape[2])
    flat_dim = num_kv_heads * head_dim

    # Filter vLLM null block 0 [0..block_size) and _PAD_BLOCK_ID [total_slots-block_size..total_slots)
    # whenever cache has >= 3 blocks (synthetic 1-2 block unit tests retain full slot range).
    min_slot = block_size if num_total_blks >= 3 else 0
    max_slot = (num_total_blks - 1) * block_size if num_total_blks >= 3 else total_slots
    valid_tok = (slots_l >= min_slot) & (slots_l < max_slot)
    v_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1)
    if v_idx.numel() == 0:
        return

    has_col4 = kv_block_scales.shape[1] >= 5
    has_tail_ring = (
        kv_tail_bf16 is not None
        and kv_tail_bf16.numel() > 0
        and has_col4
    )
    num_tail_slots = int(kv_tail_bf16.shape[0]) if has_tail_ring and kv_tail_bf16 is not None else 0

    # Map physical blocks -> (req_tail_id, blk_col) when qsa_block_table or logical_pos is provided,
    # and seal bt[b, first_col - 1] if a prior Decode turn left an exact-128-boundary block open.
    blk_to_tail_slot: dict[int, int] = {}
    if has_tail_ring and kv_tail_bf16 is not None:
        if req_tail_ids is None:
            try:
                fc_meta = get_forward_context().attn_metadata
                if fc_meta is not None:
                    req_tail_ids = getattr(fc_meta, "qsa_req_tail_ids_cpu", None)
            except Exception:
                pass
        tids_list: list[int] | None = None
        if isinstance(req_tail_ids, torch.Tensor):
            tids_list = [int(x) for x in req_tail_ids.reshape(-1).tolist()]
        elif isinstance(req_tail_ids, (list, tuple)):
            tids_list = [int(x) for x in req_tail_ids]

        if qsa_block_table is not None:
            bt_cpu = qsa_block_table.detach().cpu()
            lpos_cpu = logical_pos.detach().cpu() if logical_pos is not None else None
            bsz_bt = int(bt_cpu.shape[0])
            for bi in range(bsz_bt):
                tid = tids_list[bi] if (tids_list is not None and bi < len(tids_list)) else bi
                if tid < 0:
                    continue
                if lpos_cpu is not None and bi < lpos_cpu.shape[0]:
                    row_lp = lpos_cpu[bi].reshape(-1)
                    val_lp = row_lp[row_lp >= 0]
                    if val_lp.numel() > 0:
                        first_col = int(val_lp.min().item()) // block_size
                        last_col = int(val_lp.max().item()) // block_size
                        if first_col >= 1 and (first_col - 1) < bt_cpu.shape[1]:
                            prev_pb = int(bt_cpu[bi, first_col - 1].item())
                            if (min_slot // block_size) <= prev_pb < (max_slot // block_size) and prev_pb < kv_block_scales.shape[0]:
                                prev_ts = int(kv_block_scales.view(torch.int32)[prev_pb, 4].item())
                                if 0 < prev_ts < num_tail_slots:
                                    _archive_single_qsa_tail_block(
                                        key_cache, value_cache, kv_block_scales, kv_tail_bf16,
                                        prev_pb, prev_ts, block_size,
                                    )
                        for col in range(max(0, first_col), min(int(bt_cpu.shape[1]), last_col + 1)):
                            pb = int(bt_cpu[bi, col].item())
                            if pb >= 0:
                                ts = 1 + (tid << 1) + (col & 1)
                                if 0 < ts < num_tail_slots:
                                    blk_to_tail_slot[pb] = ts
                        continue
                for col in range(int(bt_cpu.shape[1])):
                    pb = int(bt_cpu[bi, col].item())
                    if pb > 0:
                        ts = 1 + (tid << 1) + (col & 1)
                        if 0 < ts < num_tail_slots:
                            blk_to_tail_slot[pb] = ts

    v_slots = slots_l.index_select(0, v_idx)
    # Deduplicate any repeated slot indices by keeping the last occurrence (chronological overwrite).
    order = torch.argsort(v_slots, stable=True)
    s_slots = v_slots.index_select(0, order)
    if s_slots.numel() > 1:
        keep = torch.ones_like(s_slots, dtype=torch.bool)
        keep[:-1] = s_slots[:-1] != s_slots[1:]
        if not bool(keep.all().item()):
            order = order.index_select(0, torch.nonzero(keep, as_tuple=False).squeeze(-1))
            s_slots = v_slots.index_select(0, order)

    src_idx = v_idx.index_select(0, order)
    s_k = k_val.index_select(0, src_idx)
    s_v = v_val.index_select(0, src_idx)
    s_blks = torch.div(s_slots, block_size, rounding_mode="floor")
    s_offs = torch.remainder(s_slots, block_size)

    uniq_blks, counts = torch.unique_consecutive(s_blks, return_counts=True)
    n_u = int(uniq_blks.numel())
    counts_cpu = counts.detach().cpu().tolist()
    ublks_cpu = uniq_blks.detach().cpu().tolist()

    # 1. Vectorized batch path for all complete 128-token blocks [0..block_size-1]!
    full_ranges: list[tuple[int, int]] = []
    partial_specs: list[tuple[int, int, int]] = []
    cur = 0
    for ui in range(n_u):
        c = int(counts_cpu[ui])
        pb = int(ublks_cpu[ui])
        if c == block_size and pb < kv_block_scales.shape[0]:
            full_ranges.append((cur, pb))
        elif c > 0 and pb < kv_block_scales.shape[0]:
            partial_specs.append((cur, c, pb))
        cur += c

    if full_ranges:
        f_idx_chunks = [
            torch.arange(st, st + block_size, device=s_slots.device, dtype=torch.long)
            for st, _ in full_ranges
        ]
        f_tok_idx = torch.cat(f_idx_chunks, dim=0)
        n_f = len(full_ranges)
        fk = s_k.index_select(0, f_tok_idx).view(n_f, block_size, num_kv_heads, head_dim)
        fv = s_v.index_select(0, f_tok_idx).view(n_f, block_size, num_kv_heads, head_dim)
        f_slots = s_slots.index_select(0, f_tok_idx)
        fk_am = fk.abs().amax(dim=(1, 3)).float()
        fv_am = fv.abs().amax(dim=(1, 3)).float()
        f_sc = (torch.cat([fk_am, fv_am], dim=-1) * (1.0 / 224.0)).clamp_min(1e-6)  # [n_f, 4]

        inv_fk = (1.0 / f_sc[:, :2]).view(n_f, 1, num_kv_heads, 1)
        inv_fv = (1.0 / f_sc[:, 2:]).view(n_f, 1, num_kv_heads, 1)
        fk_f8 = (fk.float() * inv_fk).clamp(-224.0, 224.0).to(torch.float8_e4m3fn).reshape(-1, num_kv_heads, head_dim)
        fv_f8 = (fv.float() * inv_fv).clamp(-224.0, 224.0).to(torch.float8_e4m3fn).reshape(-1, num_kv_heads, head_dim)
        if key_cache.device.type == "cpu":
            key_cache.view(torch.uint8).index_copy_(0, f_slots, fk_f8.view(torch.uint8))
            value_cache.view(torch.uint8).index_copy_(0, f_slots, fv_f8.view(torch.uint8))
        else:
            key_cache.index_copy_(0, f_slots, fk_f8)
            value_cache.index_copy_(0, f_slots, fv_f8)

        f_blks_t = torch.tensor([pb for _, pb in full_ranges], device=kv_block_scales.device, dtype=torch.long)
        if kv_block_scales.shape[1] > 4:
            padded_sc = torch.zeros((n_f, kv_block_scales.shape[1]), dtype=torch.float32, device=kv_block_scales.device)
            padded_sc[:, :4] = f_sc
            kv_block_scales.index_copy_(0, f_blks_t, padded_sc)
        else:
            kv_block_scales.index_copy_(0, f_blks_t, f_sc)
        if kv_default_scales is not None:
            def_src = f_sc[1:] if n_f > 1 else f_sc
            def_cand = (def_src.mean(dim=0) * 1.5).clamp_min(1e-6)
            kv_default_scales.copy_(torch.where(kv_default_scales > 0.0, kv_default_scales, def_cand))

    # 2. Boundary / partial blocks (at most 1-2 per sequence): combine lossless BF16 prefix + new tokens!
    # Process continuation blocks (off_lo > 0) BEFORE newly opened blocks (off_lo == 0) so an odd-block-count
    # continuation whose physical last_blk < first_blk never overwrites kv_tail_bf16[tail_slot] before reading src_ts!
    if len(partial_specs) > 1:
        partial_specs.sort(key=lambda sp: -int(s_offs[sp[0]].item()))
    for idx_p, (st, c, pb) in enumerate(partial_specs):
        p_offs = s_offs[st : st + c]
        p_k = s_k[st : st + c].to(torch.bfloat16)
        p_v = s_v[st : st + c].to(torch.bfloat16)
        off_lo = int(p_offs[0].item())
        off_hi = int(p_offs[-1].item()) + 1
        base_slot = pb * block_size

        old_ts = int(kv_block_scales.view(torch.int32)[pb, 4].item()) if has_col4 else 0
        src_ts = old_ts if (has_tail_ring and 0 < old_ts < num_tail_slots) else 0
        default_ts = (1 + ((idx_p & 1))) if num_tail_slots >= 3 else 0
        out_ts = blk_to_tail_slot.get(pb, src_ts if src_ts > 0 else default_ts)
        if not (has_tail_ring and 0 < out_ts < num_tail_slots):
            out_ts = 0

        if off_lo > 0:
            if src_ts > 0 and kv_tail_bf16 is not None:
                pre_k = kv_tail_bf16[src_ts, :off_lo, 0, :].view(off_lo, num_kv_heads, head_dim)
                pre_v = kv_tail_bf16[src_ts, :off_lo, 1, :].view(off_lo, num_kv_heads, head_dim)
            else:
                old_sc4 = kv_block_scales[pb, :4].clamp_min(1e-6)
                pre_k = (
                    key_cache[base_slot : base_slot + off_lo].to(torch.bfloat16)
                    * old_sc4[:2].to(torch.bfloat16).view(1, num_kv_heads, 1)
                )
                pre_v = (
                    value_cache[base_slot : base_slot + off_lo].to(torch.bfloat16)
                    * old_sc4[2:].to(torch.bfloat16).view(1, num_kv_heads, 1)
                )
            comb_k = torch.zeros((off_hi, num_kv_heads, head_dim), dtype=torch.bfloat16, device=key_cache.device)
            comb_v = torch.zeros((off_hi, num_kv_heads, head_dim), dtype=torch.bfloat16, device=value_cache.device)
            comb_k[:off_lo].copy_(pre_k)
            comb_v[:off_lo].copy_(pre_v)
            comb_k.index_copy_(0, p_offs, p_k)
            comb_v.index_copy_(0, p_offs, p_v)
            write_lo = 0
        else:
            if c == off_hi:
                comb_k = p_k
                comb_v = p_v
            else:
                comb_k = torch.zeros((off_hi, num_kv_heads, head_dim), dtype=torch.bfloat16, device=key_cache.device)
                comb_v = torch.zeros((off_hi, num_kv_heads, head_dim), dtype=torch.bfloat16, device=value_cache.device)
                comb_k.index_copy_(0, p_offs, p_k)
                comb_v.index_copy_(0, p_offs, p_v)
            write_lo = 0

        is_sealed_now = (off_hi == block_size) and (off_lo > 0 or c == block_size)
        if not is_sealed_now and out_ts > 0 and kv_tail_bf16 is not None:
            kv_tail_bf16[out_ts, write_lo:off_hi, 0, :].copy_(comb_k.reshape(off_hi - write_lo, flat_dim))
            kv_tail_bf16[out_ts, write_lo:off_hi, 1, :].copy_(comb_v.reshape(off_hi - write_lo, flat_dim))

        sc_mult = (1.0 / 224.0) if (is_sealed_now or out_ts > 0) else (1.5 / 224.0)
        pk_am = comb_k.abs().amax(dim=(0, 2)).float()
        pv_am = comb_v.abs().amax(dim=(0, 2)).float()
        p_sc = (torch.cat([pk_am, pv_am], dim=0) * sc_mult).clamp_min(1e-6)

        inv_pk = (1.0 / p_sc[:2]).view(1, num_kv_heads, 1)
        inv_pv = (1.0 / p_sc[2:]).view(1, num_kv_heads, 1)
        key_cache[base_slot + write_lo : base_slot + off_hi].copy_(
            (comb_k.float() * inv_pk).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)
        )
        value_cache[base_slot + write_lo : base_slot + off_hi].copy_(
            (comb_v.float() * inv_pv).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)
        )
        kv_block_scales[pb, :4].copy_(p_sc)
        if has_col4:
            kv_block_scales.view(torch.int32)[pb, 4] = 0 if is_sealed_now else out_ts
        if kv_default_scales is not None:
            kv_default_scales.copy_(torch.where(kv_default_scales > 0.0, kv_default_scales, p_sc * 1.5))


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
    fp8_key_cache: torch.Tensor | None = None,
    fp8_value_cache: torch.Tensor | None = None,
    fp8_d_scale_k: torch.Tensor | None = None,
    fp8_d_scale_v: torch.Tensor | None = None,
    is_prompt: bool = False,
    fp8_kv_slots: torch.Tensor | None = None,
    kv_block_scales: torch.Tensor | None = None,
    kv_default_scales: torch.Tensor | None = None,
    kv_tail_bf16: torch.Tensor | None = None,
    qsa_block_table: torch.Tensor | None = None,
    logical_pos: torch.Tensor | None = None,
    req_tail_ids: list[int] | torch.Tensor | None = None,
    skip_kv_write: bool = False,
    block_size: int = 128,
) -> None:
    """Persist all QSA paged/ring cache updates (+ Unified FP8 or optional legacy FP8 shadow) inside the compiled graph.

    Running ``index_copy_`` inside ``torch.compile`` (on cache tensors passed
    from ``_extract_qsa_context``) compiles to true in-place HPU scatter
    (~0.08 ms/layer vs ~2.6 ms/layer full-cache copy in eager mode).
    """
    slots_l = kv_slots.long()
    if not skip_kv_write:
        if key_cache.dtype == torch.float8_e4m3fn and kv_block_scales is not None:
            _save_qsa_unified_fp8_kv_path1(
                key_cache=key_cache,
                value_cache=value_cache,
                slots_l=slots_l,
                k_val=k_val,
                v_val=v_val,
                kv_block_scales=kv_block_scales,
                kv_tail_bf16=kv_tail_bf16,
                kv_default_scales=kv_default_scales,
                qsa_block_table=qsa_block_table,
                logical_pos=logical_pos,
                req_tail_ids=req_tail_ids,
                block_size=block_size,
            )
        else:
            key_cache.index_copy_(0, slots_l, k_val.to(device=key_cache.device, dtype=key_cache.dtype))
            value_cache.index_copy_(0, slots_l, v_val.to(device=value_cache.device, dtype=value_cache.dtype))
    if (
        is_prompt
        and key_cache.dtype != torch.float8_e4m3fn
        and fp8_key_cache is not None
        and fp8_value_cache is not None
        and fp8_d_scale_k is not None
        and fp8_d_scale_v is not None
        and key_cache.device.type == "hpu"
    ):
        # Calibrate uniform per-layer FP8 scale once on first prefill write with 3.0x outlier
        # headroom (on-device torch.where -> zero HPU-to-CPU sync and zero graph breaks).
        # Only executed during prefill (is_prompt=True) -> zero Decode overhead!
        headroom_inv = 3.0 / float(GAUDI2_FP8_MAX)
        cur_sk = (k_val.abs().amax().float().clamp_min(1e-6) * headroom_inv).reshape(1)
        cur_sv = (v_val.abs().amax().float().clamp_min(1e-6) * headroom_inv).reshape(1)
        fp8_d_scale_k.copy_(torch.where(fp8_d_scale_k > 0.0, fp8_d_scale_k, cur_sk))
        fp8_d_scale_v.copy_(torch.where(fp8_d_scale_v > 0.0, fp8_d_scale_v, cur_sv))
        sk_safe = fp8_d_scale_k.clamp_min(1e-6)
        sv_safe = fp8_d_scale_v.clamp_min(1e-6)
        sh_trash = fp8_key_cache.shape[0] - 1
        sh_src = fp8_kv_slots.long() if fp8_kv_slots is not None else slots_l
        sh_slots = torch.where((sh_src >= 0) & (sh_src < sh_trash), sh_src, sh_trash)
        k_f8 = torch.ops.hpu.cast_to_fp8_v2(
            k_val.to(device=fp8_key_cache.device), 1.0 / sk_safe, False, False, torch.float8_e4m3fn
        )[0]
        v_f8 = torch.ops.hpu.cast_to_fp8_v2(
            v_val.to(device=fp8_value_cache.device), 1.0 / sv_safe, False, False, torch.float8_e4m3fn
        )[0]
        fp8_key_cache.index_copy_(0, sh_slots, k_f8)
        fp8_value_cache.index_copy_(0, sh_slots, v_f8)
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
        direct_enabled = os.environ.get("VLLM_QWEN4_DIRECT_ENGINE", "1").strip().lower() not in (
            "0",
            "false",
        )
        direct_avail = False
        if direct_enabled and self.use_gaudi2_fp8_ple:
            try:
                from vllm_gaudi.ops import hpu_direct as _hpu_direct
                direct_avail = bool(_hpu_direct.is_available())
            except Exception:
                direct_avail = False
        raw_mode = (ple_mode or os.environ.get("VLLM_QWEN4_PLE_MODE", "auto")).strip().lower()
        if raw_mode in ("", "auto"):
            if self.use_gaudi2_fp8_ple and direct_avail:
                self.ple_mode = "thp"
            else:
                self.ple_mode = "hbm" if self.use_gaudi2_fp8_ple else "cpu"
        elif raw_mode == "thp":
            if self.use_gaudi2_fp8_ple and direct_avail:
                self.ple_mode = "thp"
            else:
                fb = "hbm" if self.use_gaudi2_fp8_ple else "cpu"
                logger.warning(
                    "VLLM_QWEN4_PLE_MODE=thp requested without Direct 3-Engine FP8 PLE; falling back to %s",
                    fb,
                )
                self.ple_mode = fb
        elif raw_mode in ("cpu", "hbm"):
            self.ple_mode = raw_mode
        else:
            fb = "thp" if (self.use_gaudi2_fp8_ple and direct_avail) else ("hbm" if self.use_gaudi2_fp8_ple else "cpu")
            logger.warning(
                "Unsupported VLLM_QWEN4_PLE_MODE=%s; falling back to %s",
                raw_mode,
                fb,
            )
            self.ple_mode = fb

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

        # Unregistered CPU / 2 MiB THP Host PMMU table (0 HBM) or HBM parameter.
        self._cpu_weight: torch.Tensor | None = None
        self._thp_ple_buf: Any = None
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

        # On-device Gaudi2 TPC-C HBM FP8 PLE state (zero CPU hashing/H2D/sync).
        self._use_hpu_tpc_ple: bool = False
        self._history_hpu: torch.Tensor | None = None
        self._mult_u32_hpu: torch.Tensor | None = None
        self._sizes_i32_hpu: torch.Tensor | None = None
        self._recips_u32_hpu: torch.Tensor | None = None
        self._offsets_i32_hpu: torch.Tensor | None = None
        self._shard_recip_i32: int = 0

    @staticmethod
    def _u32_to_i32(val: int) -> int:
        v = int(val) & 0xFFFFFFFF
        return v if v < 0x80000000 else v - 0x100000000

    def prepare_hpu_ple(self, num_slots: int, device: torch.device) -> bool:
        """Prepare on-device Gaudi2 TPC-C / Direct 2 MiB THP FP8 PLE buffers (enables async_scheduling)."""
        self._sync_hash_buffers_cpu()
        if (
            self.ple_mode not in ("hbm", "thp")
            or not self.use_gaudi2_fp8_ple
            or device.type != "hpu"
            or self.ngram_size != 3
            or self.head_dim != 128
            or int(self._sizes_cpu.max().item()) >= (1 << 24)
            or os.environ.get("VLLM_QWEN4_DISABLE_TPC_PLE", "0") == "1"
        ):
            self._use_hpu_tpc_ple = False
            return False
        if self.ple_mode == "hbm" and (
            self.hbm_weight is None
            or self.hbm_weight.device.type != "hpu"
            or not qtpc.available
        ):
            self._use_hpu_tpc_ple = False
            return False
        if self.ple_mode == "thp" and (
            self._thp_ple_buf is None or not getattr(self._thp_ple_buf, "dev_va", 0)
        ):
            self._use_hpu_tpc_ple = False
            return False

        min_slots = max(int(num_slots), 16)
        if (
            self._history_hpu is None
            or self._history_hpu.shape[0] < min_slots
            or self._history_hpu.device != device
        ):
            new_hist = torch.full(
                (min_slots, self.context_len),
                self.eos_token_id,
                dtype=torch.int32,
                device=device,
            )
            if self._history_hpu is not None and self._history_hpu.device == device:
                new_hist[: self._history_hpu.shape[0]].copy_(self._history_hpu)
            self._history_hpu = new_hist

        mult_rows = []
        for m in self._multipliers_cpu.tolist():
            mu = int(m) & self._MASK64
            mult_rows.append([self._u32_to_i32(mu & 0xFFFFFFFF), self._u32_to_i32(mu >> 32)])
        sizes_list = [int(s) for s in self._sizes_cpu.tolist()]
        recips_list = [self._u32_to_i32((1 << 32) // s) if s > 1 else 0 for s in sizes_list]
        offsets_list = [int(o) for o in self._offsets_cpu.tolist()]

        self._mult_u32_hpu = torch.tensor(mult_rows, dtype=torch.int32, device=device).contiguous()
        self._sizes_i32_hpu = torch.tensor(sizes_list, dtype=torch.int32, device=device).contiguous()
        self._recips_u32_hpu = torch.tensor(recips_list, dtype=torch.int32, device=device).contiguous()
        self._offsets_i32_hpu = torch.tensor(offsets_list, dtype=torch.int32, device=device).contiguous()
        self._shard_recip_i32 = (
            self._u32_to_i32((1 << 32) // self.shard_size) if self.shard_size > 1 else 0
        )
        # In "thp" mode, Direct 3-Engine reads _thp_ple_buf.dev_va directly over PCIe PMMU,
        # while rare PyTorch fallback steps (e.g. VLM deepstack) gather zero-copy from _cpu_weight.
        self._use_hpu_tpc_ple = (self.ple_mode == "hbm")
        return True

    def lookup_hpu_tpc(
        self,
        token_ids_2d: torch.Tensor,
        load_slots: torch.Tensor,
        store_slots: torch.Tensor,
        has_init: torch.Tensor | None,
        actual_lens: torch.Tensor | None,
        is_prompt: bool,
    ) -> torch.Tensor:
        """Pure-tensor in-graph on-device Gaudi2 TPC-C PLE hashing + HBM FP8 gather."""
        assert self.hbm_weight is not None
        assert self._history_hpu is not None
        assert self._mult_u32_hpu is not None
        assert self._sizes_i32_hpu is not None
        assert self._recips_u32_hpu is not None
        assert self._offsets_i32_hpu is not None

        bsz, seq_len = token_ids_2d.shape
        device = token_ids_2d.device
        per_tok_hist = (
            1
            if (
                not is_prompt
                and (
                    seq_len == 1
                    or (
                        store_slots.ndim == 2
                        and store_slots.shape[0] == bsz
                        and store_slots.shape[1] == seq_len
                    )
                )
            )
            else 0
        )
        if has_init is None:
            has_init_i32 = torch.ones((bsz,), dtype=torch.int32, device=device)
        else:
            has_init_i32 = has_init.reshape(bsz).to(torch.int32).contiguous()
        if actual_lens is None:
            actual_lens_i32 = torch.full((bsz,), seq_len, dtype=torch.int32, device=device)
        else:
            actual_lens_i32 = actual_lens.reshape(bsz).to(torch.int32).contiguous()

        emb, new_hist = qtpc.ple_lookup_fp8(
            token_ids_2d.to(torch.int32).contiguous(),
            self._history_hpu,
            load_slots.reshape(bsz).to(torch.int32).contiguous(),
            has_init_i32,
            actual_lens_i32,
            self.hbm_weight,
            self.shard_scales,
            self._mult_u32_hpu,
            self._sizes_i32_hpu,
            self._recips_u32_hpu,
            self._offsets_i32_hpu,
            self.shard_size,
            self._shard_recip_i32,
            self.heads_per_ngram,
            self.eos_token_id,
            per_tok_hist,
        )
        safe_store = torch.remainder(store_slots.reshape(-1), self._history_hpu.shape[0]).long()
        self._history_hpu.index_copy_(0, safe_store, new_hist)
        return emb

    def _ensure_thp_table(self) -> torch.Tensor:
        if self._thp_ple_buf is None:
            from vllm_gaudi.ops import hpu_direct as _hpu_direct

            # Ensure PyTorch HPU has acquired the device before DirectRuntime attaches.
            if hasattr(torch, "hpu") and torch.hpu.is_available():
                _ = torch.empty((1,), device="hpu")
                torch.hpu.synchronize()
            rt = _hpu_direct.get_runtime(scratch_bytes=0)
            logger.info(
                "Allocating Qwen4 PLE table in 2 MiB THP Host PMMU (0 HBM): shape=(%d, %d), dtype=%s (%.2f GiB)",
                self.org_vocab_size,
                self.head_dim,
                self._table_dtype,
                self.org_vocab_size * self.head_dim * self._table_dtype.itemsize / (1024**3),
            )
            self._thp_ple_buf = _hpu_direct.ThpHostBuffer(
                rt, (self.org_vocab_size, self.head_dim), self._table_dtype
            )
            self._cpu_weight = self._thp_ple_buf.tensor
        assert self._cpu_weight is not None
        return self._cpu_weight

    def _ensure_cpu_table(self) -> torch.Tensor:
        if self.ple_mode == "thp":
            return self._ensure_thp_table()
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
        if self.ple_mode in ("cpu", "thp"):
            if self.ple_mode == "thp" and self._history_hpu is not None:
                # Sync live HPU PLE history <-> CPU before/after fallback so VLM/fallback
                # steps hand off bit-exact n-gram history to Direct Decode!
                n_h = int(self._history_hpu.shape[0])
                h_cpu = self._ensure_history(max(num_slots, n_h))
                h_cpu[:n_h].copy_(self._history_hpu.detach().to(device="cpu", dtype=torch.int64))
                ids = self.compute_ngram_ids_cpu(
                    token_ids_cpu=token_ids_cpu,
                    query_lens_cpu=query_lens_cpu,
                    load_slots_cpu=load_slots_cpu,
                    store_slots_cpu=store_slots_cpu,
                    has_init_cpu=has_init_cpu,
                    num_slots=max(num_slots, n_h),
                )
                self._history_hpu.copy_(
                    h_cpu[:n_h].to(device=self._history_hpu.device, dtype=torch.int32)
                )
                emb_cpu = self._gather_cpu(ids)
            elif self._pending_future is not None:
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
                if self.ple_mode == "thp":
                    table = self._ensure_thp_table()
                    clamped_end = min(end, table.shape[0])
                    copy_rows = clamped_end - start
                    if copy_rows > 0:
                        with torch.no_grad():
                            table[start:clamped_end].copy_(
                                loaded_weight[:copy_rows].to(device="cpu", dtype=table.dtype)
                            )
                elif self.ple_mode == "cpu":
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
                if self.ple_mode in ("cpu", "thp"):
                    table = self._ensure_cpu_table()
                    copy_rows = min(loaded_weight.shape[0], table.shape[0])
                    with torch.no_grad():
                        table[:copy_rows].copy_(
                            loaded_weight[:copy_rows].to(device="cpu", dtype=table.dtype)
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
        # Channel-last [num_slots, conv_state_len, hc_hidden_size] for contiguous 128-BF16 TPC loads.
        self._conv_state: torch.Tensor | None = None
        self._conv_w_t_f32: torch.Tensor | None = None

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
                (num_slots, self.conv_state_len, self.hc_hidden_size),
                dtype=dtype,
                device=device,
            )
        return self._conv_state

    def prepare_tpc_ple(self, device: torch.device, dtype: torch.dtype) -> tuple[bool, bool]:
        """Pre-allocate channel-last PLE conv state, FP32 conv weights, and HPU PLE hash buffers."""
        self._ensure_conv_state(device, dtype)
        self._conv_w_t_f32 = (
            self.conv1d.weight.detach()
            .squeeze(1)
            .transpose(0, 1)
            .to(device=device, dtype=torch.float32)
            .contiguous()
        )
        ple_hpu = self.ple_embedding.prepare_hpu_ple(self._get_num_slots(), device)
        conv_tpc = bool(
            qtpc.available
            and device.type == "hpu"
            and dtype == torch.bfloat16
            and self.conv_kernel_size == 4
            and self.short_conv_dilation == 3
            and (self.hc_hidden_size % 128) == 0
        )
        return ple_hpu, conv_tpc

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
            is_prompt, load_slots, store_slots, has_init, actual_lens, pad_mask = ple_step_meta[:6]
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

        d = self.short_conv_dilation
        sl = self.conv_state_len
        K = self.conv_kernel_size

        safe_load = torch.remainder(load_slots, conv_state.shape[0]).long()
        bsz = safe_load.numel()
        num_tokens = conv_input.shape[0]
        seq_len = num_tokens // bsz

        if (
            not is_prompt
            and qtpc.available
            and conv_input.device.type == "hpu"
            and conv_input.dtype == torch.bfloat16
            and self._conv_w_t_f32 is not None
            and 1 <= seq_len <= 8
            and K == 4
            and d == 3
            and sl == 9
            and (self.hc_hidden_size % 128) == 0
        ):
            conv_y, post_sts = qtpc.ple_dilated_conv_silu(
                conv_input.contiguous(),
                conv_state,
                self._conv_w_t_f32,
                load_slots.reshape(bsz).to(torch.int32).contiguous(),
                seq_len,
            )
            if store_slots.ndim == 2 and store_slots.shape[0] == bsz and store_slots.shape[1] == seq_len:
                safe_store = torch.remainder(store_slots.reshape(bsz * seq_len), conv_state.shape[0]).long()
                conv_state.index_copy_(0, safe_store, post_sts)
            else:
                last_sts = post_sts.view(bsz, seq_len, sl, self.hc_hidden_size)[:, -1]
                safe_store = torch.remainder(store_slots.reshape(bsz), conv_state.shape[0]).long()
                conv_state.index_copy_(0, safe_store, last_sts)
            if seq_len == 1:
                conv_y = torch.where((load_slots.reshape(bsz) > 0).view(bsz, 1), conv_y, torch.zeros_like(conv_y))
            return conv_y

        w = self.conv1d.weight.squeeze(1).to(dtype=conv_input.dtype)  # [C, K]

        if not is_prompt and num_tokens == bsz:
            # Decode fallback path: [B, C], single step per request.
            st = conv_state.index_select(0, safe_load).transpose(1, 2)  # [B, C, 9]
            valid_load = (load_slots > 0).view(bsz, 1, 1)
            st = torch.where(valid_load, st, torch.zeros_like(st))

            # acc = w[:, 0]*st[..., 0] + w[:, 1]*st[..., 3] + w[:, 2]*st[..., 6] + w[:, 3]*x
            acc = conv_input.float() * w[:, K - 1].float().unsqueeze(0)
            for k in range(K - 1):
                acc = acc + st[:, :, k * d].float() * w[:, k].float().unsqueeze(0)
            conv_y = F.silu(acc.to(conv_input.dtype).float()).to(conv_input.dtype)
            conv_y = torch.where((load_slots > 0).view(bsz, 1), conv_y, torch.zeros_like(conv_y))

            new_st = torch.cat([st[:, :, 1:], conv_input.unsqueeze(-1)], dim=-1).transpose(1, 2).contiguous()
            safe_store = torch.remainder(store_slots, conv_state.shape[0]).long()
            conv_state.index_copy_(0, safe_store, new_st.to(device=conv_state.device, dtype=conv_state.dtype))
            return conv_y

        # Prefill path (or multi-token fallback): [B, L, C] -> [B, C, L].
        x_bcl = conv_input.view(bsz, seq_len, self.hc_hidden_size).transpose(1, 2).contiguous()

        st = conv_state.index_select(0, safe_load).transpose(1, 2)  # [B, C, 9]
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
            all_sts = (
                torch.stack(post_sts, dim=1)
                .transpose(2, 3)
                .reshape(bsz * seq_len, sl, self.hc_hidden_size)
                .contiguous()
            )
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
        new_st = seq_in.gather(2, gather_idx).transpose(1, 2).contiguous()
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
        elif (
            ple_step_meta is not None
            and len(ple_step_meta) >= 7
            and ple_step_meta[6] is not None
            and self.ple_embedding._use_hpu_tpc_ple
        ):
            is_prompt, load_slots, store_slots, has_init, actual_lens, _pad_mask, ple_tok_2d = (
                ple_step_meta[:7]
            )
            if store_slots is None:
                store_slots = load_slots
            emb = self.ple_embedding.lookup_hpu_tpc(
                token_ids_2d=ple_tok_2d,
                load_slots=load_slots,
                store_slots=store_slots,
                has_init=has_init,
                actual_lens=actual_lens,
                is_prompt=is_prompt,
            )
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
_COMPILED_QSA_PREFILL_TPC_BY_KEY: dict[tuple[int, int, int, bool], tuple[Any, Any]] = {}
_COMPILED_QSA_REGIME1_BY_KEY: dict[tuple[int, int, int, int, bool], Any] = {}
_COMPILED_QSA_SORT_BY_KEY: dict[tuple[int, int], Any] = {}
_COMPILED_QSA_SORT_PACKED_BY_KEY: dict[tuple[int, int], Any] = {}
_COMPILED_QSA_SCATTER_BY_KEY: dict[tuple[int, int, int], Any] = {}
_COMPILED_QSA_RESOLVE_SLOTS_BY_KEY: dict[tuple[int, int, int, int, int, int], Any] = {}
_COMPILED_QSA_FSDPA_BY_KEY: dict[tuple[int, int, int, bool, int], Any] = {}
_COMPILED_QSA_SPARSE_TILE_BY_KEY: dict[tuple[int, int, int, bool, bool], Any] = {}
_COMPILED_QSA_KV_QUANT_BY_KEY: dict[tuple[int, int, int, int, int, int], Any] = {}
_COMPILED_QSA_TILEMAX_SCORE_BY_KEY: dict[tuple[int, int, int, int, int], Any] = {}
_COMPILED_QSA_TILEMAX_MERGE_BY_KEY: dict[tuple[int, int, int], Any] = {}
_COMPILED_QSA_TILEMAX_FSDPA_BY_KEY: dict[tuple[int, int, int, bool, int], Any] = {}
_QSA_DEDUP_SENTINEL: int = 0x3FFFFFFF
_QSA_FP8_KV_BUCKETS: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 5120, 6144, 8192)


def _clone_fn_with_unique_code(fn: Any, unique_name: str) -> Any:
    """Clone a Python function with a unique PyCodeObject name so each
    bucketed ``torch.compile`` cache entry gets an isolated Dynamo frame cache
    and never trips ``recompile_limit=8`` across shape buckets."""
    new_code = fn.__code__.replace(co_name=unique_name)
    return types.FunctionType(
        new_code,
        fn.__globals__,
        name=unique_name,
        argdefs=fn.__defaults__,
        closure=fn.__closure__,
    )


def _qsa_prefill_fp8_enabled() -> bool:
    return os.environ.get("VLLM_QWEN4_PREFILL_FP8_QSA", "1") != "0"


def _qsa_prefill_tilemax_config() -> tuple[str, int, int]:
    mode = os.environ.get("VLLM_QWEN4_QSA_PREFILL_MODE", "tilemax").strip().lower()
    if mode not in ("exact", "tilemax"):
        mode = "tilemax"
    q_tile = int(os.environ.get("VLLM_QWEN4_QSA_TILEMAX_QTILE", "128"))
    m_sel = int(os.environ.get("VLLM_QWEN4_QSA_TILEMAX_MSEL", "768"))
    return mode, q_tile, m_sel


def _qsa_tilemax_score_chunk(
    q_flat: torch.Tensor,          # [B, L*4, D]
    comp_3d: torch.Tensor,         # [num_blocks+1, gpb, D]
    blk_slice: torch.Tensor,       # [B, n_blks] int32
    tile_loc0: torch.Tensor,       # [B, n_tiles, 1] int32
    g_start_t: torch.Tensor,       # [1] int32
    n_tiles: int,
    q_tile: int,
    n_heads: int,
    gpb: int,
    use_packed: bool,
    k_hist: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score one paged compressed-key chunk and pool max over each ``q_tile`` query block."""
    bsz = q_flat.shape[0]
    dim = q_flat.shape[-1]
    n_grps = blk_slice.shape[1] * gpb
    blk_ids = blk_slice.reshape(-1).clamp(0, comp_3d.shape[0] - 1).long()
    k_blk = comp_3d.index_select(0, blk_ids)
    if use_packed:
        k_blk = qtpc.unpack_qsa_comp_cache(k_blk)
    k_chunk = k_blk.view(bsz, n_grps, dim)
    t_sc = F.relu(
        torch.bmm(q_flat, k_chunk.transpose(1, 2)).view(bsz, n_tiles, q_tile, n_heads, n_grps)
    ).sum(dim=3).amax(dim=2)
    gids = g_start_t.view(1, 1, 1) + torch.arange(
        n_grps, dtype=torch.int32, device=q_flat.device
    ).view(1, 1, n_grps)
    valid = gids < tile_loc0
    neg = torch.full((), -1e9, dtype=torch.float32, device=q_flat.device)
    t_sc_masked = torch.where(valid, t_sc.float(), neg)
    k_take = min(k_hist, n_grps)
    top_s, top_i = torch.topk(t_sc_masked, k=k_take, dim=-1, sorted=False)
    top_g = g_start_t.view(1, 1, 1) + top_i.to(torch.int32)
    if k_take < k_hist:
        pad_n = k_hist - k_take
        top_s = F.pad(top_s, (0, pad_n), value=-1e9)
        top_g = F.pad(top_g, (0, pad_n), value=-1)
    return top_s, top_g


def _qsa_tilemax_merge_topk(
    best_s: torch.Tensor,
    best_g: torch.Tensor,
    cur_s: torch.Tensor,
    cur_g: torch.Tensor,
    k_hist: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    cat_s = torch.cat([best_s, cur_s], dim=-1)
    cat_g = torch.cat([best_g, cur_g], dim=-1)
    top_s, top_i = torch.topk(cat_s, k=k_hist, dim=-1, sorted=False)
    return top_s, cat_g.gather(-1, top_i)


def _qsa_tilemax_fsdpa_macro(
    q_m: torch.Tensor,      # [M, q_tile, H, D]
    slots_m: torch.Tensor,  # [M, m_sel] int32
    gids_m: torch.Tensor,   # [M, m_sel] int32
    pos_m: torch.Tensor,    # [M, q_tile] int32
    kc_grp: torch.Tensor,   # [total_groups, ratio, H_kv, D]
    vc_grp: torch.Tensor,   # [total_groups, ratio, H_kv, D]
    ratio: int,
    num_kv_heads: int,
    head_dim: int,
    scaling: float,
    fsdpa_cls: Any,
    d_scale_k: torch.Tensor | None = None,
    d_scale_v: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pooled tile-max sparse GQA with exact causal + local-tail masking on FP8/BF16 FusedSDPA."""
    m_tiles, q_tile, _, _ = q_m.shape
    m_sel = slots_m.shape[1]
    u_tok = m_sel * ratio
    device = q_m.device
    dtype = q_m.dtype

    flat_slots = slots_m.reshape(-1).long()
    k_m = kc_grp.index_select(0, flat_slots).view(m_tiles, u_tok, num_kv_heads, head_dim).transpose(1, 2)
    v_m = vc_grp.index_select(0, flat_slots).view(m_tiles, u_tok, num_kv_heads, head_dim).transpose(1, 2)

    r_offs = torch.arange(ratio, device=device, dtype=torch.int32)
    tok_pos = (gids_m.unsqueeze(-1) * ratio + r_offs).reshape(m_tiles, 1, u_tok)
    gids_valid = gids_m.unsqueeze(-1).expand(m_tiles, m_sel, ratio).reshape(m_tiles, 1, u_tok) >= 0
    tok_valid = gids_valid & (tok_pos <= pos_m.unsqueeze(-1))
    any_valid = tok_valid.any(dim=-1, keepdim=True)
    first_col = torch.arange(u_tok, device=device, dtype=torch.int32).view(1, 1, u_tok) == 0
    tok_valid = tok_valid | (~any_valid & first_col)

    attn_bias = torch.where(
        tok_valid.unsqueeze(1),
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), -1e9, dtype=dtype, device=device),
    )
    q_t = q_m.transpose(1, 2)
    if d_scale_k is not None and d_scale_v is not None and device.type == "hpu":
        softmax_mode = os.environ.get("VLLM_QWEN4_FSDPA_MODE", "fast")
        out = _hpu_fp8_sdpa_apply(q_t, k_m, v_m, d_scale_k, d_scale_v, attn_bias, scaling, softmax_mode)
    elif fsdpa_cls is not None and device.type == "hpu":
        softmax_mode = os.environ.get("VLLM_QWEN4_FSDPA_MODE", "fast")
        out = fsdpa_cls.apply(q_t, k_m, v_m, attn_bias, 0.0, False, scaling, softmax_mode, False)
    else:
        rep = q_t.shape[1] // num_kv_heads
        if rep > 1:
            k_m = k_m.repeat_interleave(rep, dim=1)
            v_m = v_m.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q_t.float(), k_m.float().transpose(-2, -1)) * scaling + attn_bias.float()
        out = torch.matmul(torch.softmax(scores, dim=-1).to(dtype), v_m)
    return out.transpose(1, 2)


def _get_compiled_qsa_tilemax_score_fn(
    bsz: int, seq_len: int, chunk_bkt: int, q_tile: int, k_hist: int
) -> Any:
    key = (bsz, seq_len, chunk_bkt, q_tile, k_hist)
    fn = _COMPILED_QSA_TILEMAX_SCORE_BY_KEY.get(key)
    if fn is None:
        def _wrapped(*args: Any, **kwargs: Any):
            return _qsa_tilemax_score_chunk(*args, **kwargs)

        unique_fn = _clone_fn_with_unique_code(
            _wrapped, f"_qsa_tm_sc_{bsz}_{seq_len}_{chunk_bkt}_{q_tile}_{k_hist}"
        )
        fn = torch.compile(unique_fn, backend="hpu_backend", dynamic=False)
        _COMPILED_QSA_TILEMAX_SCORE_BY_KEY[key] = fn
    return fn


def _get_compiled_qsa_tilemax_merge_fn(bsz: int, n_tiles: int, k_hist: int) -> Any:
    key = (bsz, n_tiles, k_hist)
    fn = _COMPILED_QSA_TILEMAX_MERGE_BY_KEY.get(key)
    if fn is None:
        def _wrapped(*args: Any, **kwargs: Any):
            return _qsa_tilemax_merge_topk(*args, **kwargs)

        unique_fn = _clone_fn_with_unique_code(
            _wrapped, f"_qsa_tm_mg_{bsz}_{n_tiles}_{k_hist}"
        )
        fn = torch.compile(unique_fn, backend="hpu_backend", dynamic=False)
        _COMPILED_QSA_TILEMAX_MERGE_BY_KEY[key] = fn
    return fn


def _get_compiled_qsa_tilemax_fsdpa_fn(
    q_tile: int, m_sel: int, macro_m: int, use_fp8: bool = False, kv_bucket_blks: int = 0
) -> Any:
    key = (q_tile, m_sel, macro_m, use_fp8, kv_bucket_blks)
    fn = _COMPILED_QSA_TILEMAX_FSDPA_BY_KEY.get(key)
    if fn is None:
        def _wrapped(*args: Any, **kwargs: Any):
            return _qsa_tilemax_fsdpa_macro(*args, **kwargs)

        kv_tag = f"sh{-kv_bucket_blks}" if kv_bucket_blks < 0 else str(kv_bucket_blks)
        unique_fn = _clone_fn_with_unique_code(
            _wrapped, f"_qsa_tm_sdpa_{q_tile}_{m_sel}_{macro_m}_{int(use_fp8)}_{kv_tag}"
        )
        fn = torch.compile(unique_fn, backend="hpu_backend", dynamic=False)
        _COMPILED_QSA_TILEMAX_FSDPA_BY_KEY[key] = fn
    return fn


def _hpu_fp8_sdpa_apply(
    q_bf: torch.Tensor,       # [B, Hq, Lq, D] BF16
    k_f8: torch.Tensor,       # [B, Hkv, Lk, D] float8_e4m3fn
    v_f8: torch.Tensor,       # [B, Hkv, Lk, D] float8_e4m3fn
    d_scale_k: torch.Tensor,  # [1] float32
    d_scale_v: torch.Tensor,  # [1] float32
    attn_bias: torch.Tensor,  # [B, 1, Lq, Lk] BF16
    scaling: float,
    softmax_mode: str,
) -> torch.Tensor:
    """Native Gaudi2 FP8 FusedSDPA (BF16 output) with exact power-of-two softmax scale.

    In Gaudi2 ``softmax_mode="fast"``, hardware rounds ``q_scale_s``/``d_scale_s`` to the
    nearest power-of-two exponent (e.g. 224.0 causes ~14% output norm error), so we use
    exact ``128.0`` / ``1/128.0`` for ``norm_ratio ~ 0.997, cos ~ 0.9966``.
    """
    inv_fp8 = 1.0 / float(GAUDI2_FP8_MAX)
    d_scale_q = (q_bf.abs().amax().float().clamp_min(1e-8) * inv_fp8).reshape(1)
    q_f8 = torch.ops.hpu.cast_to_fp8_v2(
        q_bf, 1.0 / d_scale_q, False, False, torch.float8_e4m3fn
    )[0]
    q_scale_s = q_bf.new_full((1,), 128.0, dtype=torch.float32)
    d_scale_s = q_bf.new_full((1,), 1.0 / 128.0, dtype=torch.float32)
    is_gqa = q_f8.shape[1] != k_f8.shape[1]
    if is_gqa:
        from habana_frameworks.torch.hpex.kernels.Fp8FusedSDPA import (
            gqa_input_reshape_fwd,
            gqa_output_reshape,
        )
        qr, kr, vr, br = gqa_input_reshape_fwd(q_f8, k_f8, v_f8, attn_bias)
    else:
        qr, kr, vr, br = q_f8, k_f8, v_f8, attn_bias
    out = torch.ops.hpu.fp8_sdpa_recomp_fwd.default(
        qr,
        kr,
        vr,
        br,
        0.0,
        scaling,
        False,
        False,
        softmax_mode,
        d_scale_q,
        d_scale_k,
        d_scale_v,
        q_scale_s,
        None,
        d_scale_s,
        False,
        False,
        None,
        "none",
        (-1, -1),
        None,
    )[0]
    return gqa_output_reshape(out) if is_gqa else out


def _qsa_quant_single_kv_bucket_kernel(
    kv_cache: torch.Tensor,
    blk_ids_pad: torch.Tensor,
    num_kv_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize one paged KV cache (K or V) into FP8 using half the BF16 scratch of joint K+V."""
    blk_ids = blk_ids_pad.clamp(0, num_kv_blocks - 1).long()
    blks = kv_cache[: num_kv_blocks * block_size].view(
        num_kv_blocks, block_size, num_kv_heads, head_dim
    )
    act = blks.index_select(0, blk_ids)
    inv_fp8 = 1.0 / float(GAUDI2_FP8_MAX)
    d_scale = (act.abs().amax().float().clamp_min(1e-8) * inv_fp8).reshape(1)
    kv_f8 = torch.ops.hpu.cast_to_fp8_v2(
        act, 1.0 / d_scale, False, False, torch.float8_e4m3fn
    )[0]
    return kv_f8, d_scale


def _get_compiled_qsa_kv_quant_fn(
    total_blks_pad: int,
    total_slots: int,
    num_kv_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
) -> Any:
    """Cache compiled single-tensor FP8 KV bucket quantizer across K, V, and all QSA layers."""
    key = (total_blks_pad, total_slots, num_kv_blocks, block_size, num_kv_heads, head_dim)
    fn = _COMPILED_QSA_KV_QUANT_BY_KEY.get(key)
    if fn is None:
        def _wrapped(
            cache: torch.Tensor, bids: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _qsa_quant_single_kv_bucket_kernel(
                cache, bids, num_kv_blocks, block_size, num_kv_heads, head_dim
            )

        unique_fn = _clone_fn_with_unique_code(
            _wrapped,
            f"_qsa_kv_quant_{total_blks_pad}_{total_slots}_{num_kv_blocks}_{block_size}_{num_kv_heads}_{head_dim}",
        )
        fn = torch.compile(unique_fn, backend="hpu_backend", dynamic=False)
        _COMPILED_QSA_KV_QUANT_BY_KEY[key] = fn
    return fn


def _quant_active_kv_to_fp8_bucket(
    key_cache: torch.Tensor,        # [total_slots, H_kv, D] BF16
    value_cache: torch.Tensor,      # [total_slots, H_kv, D] BF16
    qsa_block_table: torch.Tensor,  # [B, max_blocks] int32
    active_blks: int,
    block_size: int,
    ratio: int,
    num_kv_heads: int,
    head_dim: int,
    allow_compile: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    """Quantize only active paged KV blocks into a compact bucketed transient FP8 scratch.

    Tail bucket slots ``[active_blks, kv_blks_bucket)`` duplicate each row's first
    active block ``qsa_block_table[:, :1]``, leaving ``abs().amax()`` mathematically
    identical without an extra ``torch.where`` pass or post-quant ``copy_`` while
    allowing static compiled execution (~5x faster than eager at 256K-512K).
    K and V are quantized sequentially via one shared compiled graph to halve peak
    BF16 gather scratch HBM at 512K-1M contexts.
    """
    if key_cache.device.type != "hpu" or key_cache.dtype != torch.bfloat16:
        return None
    if (block_size % ratio) != 0 or active_blks < 1:
        return None
    max_fp8_blks = int(os.environ.get("VLLM_QWEN4_PREFILL_FP8_QSA_MAX_BLOCKS", "6144"))
    if active_blks > max_fp8_blks:
        return None
    kv_blks_bucket = 0
    for bkt in _QSA_FP8_KV_BUCKETS:
        if active_blks <= bkt:
            kv_blks_bucket = bkt
            break
    if kv_blks_bucket == 0:
        return None
    bsz = qsa_block_table.shape[0]
    if bsz * kv_blks_bucket > max_fp8_blks:
        return None

    num_kv_blocks = key_cache.shape[0] // block_size
    if num_kv_blocks <= 0:
        return None
    blk_act = qsa_block_table[:, :active_blks]
    if active_blks < kv_blks_bucket:
        pad = blk_act[:, :1].expand(bsz, kv_blks_bucket - active_blks)
        blk_ids_pad = torch.cat([blk_act, pad], dim=1).reshape(-1).contiguous()
    else:
        blk_ids_pad = blk_act.reshape(-1).contiguous()

    if allow_compile:
        qfn = _get_compiled_qsa_kv_quant_fn(
            bsz * kv_blks_bucket,
            key_cache.shape[0],
            num_kv_blocks,
            block_size,
            num_kv_heads,
            head_dim,
        )
        k_f8, d_scale_k = qfn(key_cache, blk_ids_pad)
        v_f8, d_scale_v = qfn(value_cache, blk_ids_pad)
    else:
        k_f8, d_scale_k = _qsa_quant_single_kv_bucket_kernel(
            key_cache, blk_ids_pad, num_kv_blocks, block_size, num_kv_heads, head_dim
        )
        v_f8, d_scale_v = _qsa_quant_single_kv_bucket_kernel(
            value_cache, blk_ids_pad, num_kv_blocks, block_size, num_kv_heads, head_dim
        )
    gpb = block_size // ratio
    total_bkt_grps = bsz * kv_blks_bucket * gpb
    return (
        k_f8.reshape(total_bkt_grps, ratio, num_kv_heads, head_dim),
        v_f8.reshape(total_bkt_grps, ratio, num_kv_heads, head_dim),
        d_scale_k,
        d_scale_v,
        kv_blks_bucket,
    )


def _qsa_regime1_sparse_fsdpa(
    q: torch.Tensor,              # [B, L, H, D]
    selected_gids: torch.Tensor,  # [B, L, K_blk] int32
    visible_groups: torch.Tensor, # [B, L] int32
    logical_pos: torch.Tensor,    # [B, L] int32
    blk_slice: torch.Tensor,      # [B, n_blks] int32
    key_cache: torch.Tensor,      # [total_slots, H_kv, D]
    value_cache: torch.Tensor,    # [total_slots, H_kv, D]
    block_size: int,
    ratio: int,
    num_kv_heads: int,
    head_dim: int,
    scaling: float,
    q_tile: int,
    fsdpa_cls: Any,
    use_fp8: bool = False,
) -> torch.Tensor:
    """Exact QSA sparse attention via single-gather sparse-masked FusedSDPA (<=16K ctx).

    Gathers all active paged KV blocks ONCE per sequence (eliminating sort/dedup and
    cutting HBM traffic >100x vs per-token gather), builds exact Top-512 + open-tail
    causal masks per ``q_tile`` slice, and runs MME FusedSDPA.
    """
    bsz, seq_len, _, _ = q.shape
    n_blks = blk_slice.shape[1]
    kv_len = n_blks * block_size
    active_grps = kv_len // ratio
    num_kv_blocks = key_cache.shape[0] // block_size
    device = q.device
    dtype = q.dtype

    blk_ids = blk_slice.reshape(-1).clamp(0, num_kv_blocks - 1).long()
    k_blks = key_cache[: num_kv_blocks * block_size].view(
        num_kv_blocks, block_size, num_kv_heads, head_dim
    )
    v_blks = value_cache[: num_kv_blocks * block_size].view(
        num_kv_blocks, block_size, num_kv_heads, head_dim
    )
    k_all = k_blks.index_select(0, blk_ids).view(bsz, kv_len, num_kv_heads, head_dim).transpose(1, 2)
    v_all = v_blks.index_select(0, blk_ids).view(bsz, kv_len, num_kv_heads, head_dim).transpose(1, 2)

    tok_pos = torch.arange(kv_len, device=device, dtype=torch.int32).view(1, 1, kv_len)
    first_col = tok_pos == 0
    zero_bf = torch.zeros((), dtype=dtype, device=device)
    neg_inf_bf = torch.full((), -1e9, dtype=dtype, device=device)
    softmax_mode = os.environ.get("VLLM_QWEN4_FSDPA_MODE", "fast")
    run_fp8 = use_fp8 and device.type == "hpu" and dtype == torch.bfloat16
    if run_fp8:
        inv_fp8 = 1.0 / float(GAUDI2_FP8_MAX)
        d_scale_k = (k_all.abs().amax().float().clamp_min(1e-8) * inv_fp8).reshape(1)
        d_scale_v = (v_all.abs().amax().float().clamp_min(1e-8) * inv_fp8).reshape(1)
        k_all_f8 = torch.ops.hpu.cast_to_fp8_v2(
            k_all, 1.0 / d_scale_k, False, False, torch.float8_e4m3fn
        )[0]
        v_all_f8 = torch.ops.hpu.cast_to_fp8_v2(
            v_all, 1.0 / d_scale_v, False, False, torch.float8_e4m3fn
        )[0]
    else:
        d_scale_k = d_scale_v = k_all_f8 = v_all_f8 = None

    outs: list[torch.Tensor] = []
    for qs in range(0, seq_len, q_tile):
        qe = qs + q_tile
        qt = q[:, qs:qe].transpose(1, 2)  # [B, H, q_tile, D]
        gt = selected_gids[:, qs:qe]      # [B, q_tile, K_blk]
        vt = visible_groups[:, qs:qe]     # [B, q_tile]
        pt = logical_pos[:, qs:qe]        # [B, q_tile]

        g_valid = (
            (gt >= 0)
            & (gt < vt.unsqueeze(-1))
            & (pt.unsqueeze(-1) >= 0)
            & (gt < active_grps)
        )
        g_safe = torch.where(g_valid, gt, torch.zeros_like(gt)).clamp(0, active_grps - 1).long()
        idx_sc = torch.where(
            g_valid,
            g_safe,
            torch.full_like(g_safe, active_grps),
        )
        mask_g = torch.zeros((bsz, q_tile, active_grps + 1), dtype=torch.bool, device=device)
        mask_g.scatter_(2, idx_sc, g_valid)

        has_tail = ((vt * ratio) <= pt) & (pt >= 0) & (vt < active_grps)
        t_idx = torch.where(
            has_tail,
            vt.clamp(0, active_grps - 1).long(),
            torch.full_like(vt, active_grps, dtype=torch.long),
        ).unsqueeze(-1)
        mask_g.scatter_(2, t_idx, has_tail.unsqueeze(-1))

        mask_tok = (
            mask_g[:, :, :active_grps]
            .unsqueeze(-1)
            .expand(bsz, q_tile, active_grps, ratio)
            .reshape(bsz, q_tile, kv_len)
            & (tok_pos <= pt.unsqueeze(-1))
        )
        any_valid = mask_tok.any(dim=-1, keepdim=True)
        mask_tok = mask_tok | (~any_valid & first_col)

        attn_bias = torch.where(mask_tok.unsqueeze(1), zero_bf, neg_inf_bf)
        if run_fp8:
            assert k_all_f8 is not None and v_all_f8 is not None
            assert d_scale_k is not None and d_scale_v is not None
            out_t = _hpu_fp8_sdpa_apply(
                qt, k_all_f8, v_all_f8, d_scale_k, d_scale_v, attn_bias, scaling, softmax_mode
            )
        elif fsdpa_cls is not None and device.type == "hpu":
            out_t = fsdpa_cls.apply(
                qt, k_all, v_all, attn_bias, 0.0, False, scaling, softmax_mode, False
            )
        else:
            k_use = k_all
            v_use = v_all
            if num_kv_heads != qt.shape[1]:
                rep = qt.shape[1] // num_kv_heads
                k_use = k_all.repeat_interleave(rep, dim=1)
                v_use = v_all.repeat_interleave(rep, dim=1)
            scores = torch.matmul(qt.float(), k_use.float().transpose(-2, -1)) * scaling + attn_bias.float()
            probs = torch.softmax(scores, dim=-1).to(dtype=dtype)
            out_t = torch.matmul(probs, v_use)
        outs.append(out_t.transpose(1, 2))
    return torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]


def _get_compiled_qsa_regime1_fn(
    bsz: int, seq_len: int, n_blks_bucket: int, q_tile: int, use_fp8: bool = False
) -> Any:
    """Cache compiled Regime 1 sparse-masked FusedSDPA per ``(B, L, n_blks, q_tile, use_fp8)``."""
    key = (bsz, seq_len, n_blks_bucket, q_tile, use_fp8)
    fn = _COMPILED_QSA_REGIME1_BY_KEY.get(key)
    if fn is None:
        def _wrapped(*args: Any, **kwargs: Any) -> torch.Tensor:
            return _qsa_regime1_sparse_fsdpa(*args, **kwargs)

        unique_fn = _clone_fn_with_unique_code(
            _wrapped,
            f"_qsa_regime1_{bsz}_{seq_len}_{n_blks_bucket}_{q_tile}_{int(use_fp8)}",
        )
        fn = torch.compile(unique_fn, backend="hpu_backend", dynamic=False)
        _COMPILED_QSA_REGIME1_BY_KEY[key] = fn
    return fn


def _qsa_tile_sort_and_rank(
    gids_tiled: torch.Tensor,  # [nt, t_q, K_blk] int32
    vis_tiled: torch.Tensor,   # [nt, t_q] int32
    pos_tiled: torch.Tensor,   # [nt, t_q] int32
    ratio: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort & deduplicate Top-K + open-tail groups across tiles of ``t_q`` queries."""
    n_tiles, t_q, k_blk = gids_tiled.shape
    device = gids_tiled.device
    sentinel = torch.full((), _QSA_DEDUP_SENTINEL, dtype=torch.int32, device=device)

    g_valid = (
        (gids_tiled >= 0)
        & (gids_tiled < vis_tiled.unsqueeze(-1))
        & (pos_tiled.unsqueeze(-1) >= 0)
    )
    g_clean = torch.where(g_valid, gids_tiled, sentinel)

    has_tail = ((vis_tiled * ratio) <= pos_tiled) & (pos_tiled >= 0)
    tail_g = torch.where(has_tail, vis_tiled, sentinel).unsqueeze(-1)

    all_g = torch.cat([g_clean, tail_g], dim=-1)  # [nt, t_q, K_blk + 1]
    flat_g = all_g.reshape(n_tiles, t_q * (k_blk + 1))

    s_val, s_idx = torch.sort(flat_g, dim=-1)
    valid_s = s_val < _QSA_DEDUP_SENTINEL
    is_new = torch.zeros_like(valid_s)
    is_new[:, 0] = valid_s[:, 0]
    is_new[:, 1:] = (s_val[:, 1:] != s_val[:, :-1]) & valid_s[:, 1:]
    uid_s = torch.cumsum(is_new.to(torch.int32), dim=-1) - 1
    n_uniq = uid_s[:, -1] + 1
    return s_val, s_idx, valid_s, uid_s, n_uniq


def _qsa_scatter_tile_union(
    s_val: torch.Tensor,   # [nt, t_q * k_all] int32
    s_idx: torch.Tensor,   # [nt, t_q * k_all] int64
    valid_s: torch.Tensor, # [nt, t_q * k_all] bool
    uid_s: torch.Tensor,   # [nt, t_q * k_all] int32
    t_q: int,
    k_all: int,
    u_cap: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter unique group IDs and per-token attendance mask into fixed ``u_cap`` pool.

    Independent of ``qsa_block_table`` width so one compiled graph serves all context
    lengths from 4K to 1M with zero recompiles.
    """
    nt = s_val.shape[0]
    device = s_val.device
    uid_safe = uid_s.clamp(0, u_cap - 1).long()
    uid_scatter = torch.where(valid_s, uid_safe, torch.full_like(uid_safe, u_cap))

    u_gids_ext = torch.full((nt, u_cap + 1), _QSA_DEDUP_SENTINEL, dtype=torch.int32, device=device)
    u_gids_ext.scatter_(1, uid_scatter, s_val)
    u_gids = u_gids_ext[:, :u_cap]

    q_orig = torch.div(s_idx, k_all, rounding_mode="floor")
    flat_m_idx = q_orig * (u_cap + 1) + uid_scatter
    u_mask_ext = torch.zeros((nt, t_q * (u_cap + 1)), dtype=torch.bool, device=device)
    u_mask_ext.scatter_(1, flat_m_idx, valid_s)
    u_mask = u_mask_ext.view(nt, t_q, u_cap + 1)[:, :, :u_cap]
    return u_gids, u_mask


def _qsa_tile_union_fsdpa_macro(
    q_m: torch.Tensor,      # [M, t_q, H, D]
    slots_m: torch.Tensor,  # [M, u_cap] int32
    ugids_m: torch.Tensor,  # [M, u_cap] int32
    umask_m: torch.Tensor,  # [M, t_q, u_cap] bool
    pos_m: torch.Tensor,    # [M, t_q] int32
    kc_grp: torch.Tensor,   # [total_groups, ratio, H_kv, D]
    vc_grp: torch.Tensor,   # [total_groups, ratio, H_kv, D]
    ratio: int,
    num_kv_heads: int,
    head_dim: int,
    scaling: float,
    fsdpa_cls: Any,
    d_scale_k: torch.Tensor | None = None,
    d_scale_v: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather shared KV pool once per tile and run exact FP32-softmax or FP8 GQA SDPA."""
    m_tiles, t_q, _, _ = q_m.shape
    u_cap = slots_m.shape[1]
    u_tok = u_cap * ratio
    device = q_m.device
    dtype = q_m.dtype

    flat_slots = slots_m.reshape(-1).long()
    k_m = kc_grp.index_select(0, flat_slots).view(m_tiles, u_tok, num_kv_heads, head_dim).transpose(1, 2)
    v_m = vc_grp.index_select(0, flat_slots).view(m_tiles, u_tok, num_kv_heads, head_dim).transpose(1, 2)

    r_offs = torch.arange(ratio, device=device, dtype=torch.int32)
    tok_pos = (ugids_m.unsqueeze(-1) * ratio + r_offs).reshape(m_tiles, 1, u_tok)
    tok_valid = umask_m.unsqueeze(-1).expand(m_tiles, t_q, u_cap, ratio).reshape(
        m_tiles, t_q, u_tok
    ) & (tok_pos <= pos_m.unsqueeze(-1))

    any_valid = tok_valid.any(dim=-1, keepdim=True)
    first_col = torch.arange(u_tok, device=device, dtype=torch.int32).view(1, 1, u_tok) == 0
    tok_valid = tok_valid | (~any_valid & first_col)

    attn_bias = torch.where(
        tok_valid.unsqueeze(1),
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), -1e9, dtype=dtype, device=device),
    )
    q_t = q_m.transpose(1, 2)
    if d_scale_k is not None and d_scale_v is not None and device.type == "hpu":
        softmax_mode = os.environ.get("VLLM_QWEN4_FSDPA_MODE", "fast")
        out = _hpu_fp8_sdpa_apply(
            q_t, k_m, v_m, d_scale_k, d_scale_v, attn_bias, scaling, softmax_mode
        )
    elif fsdpa_cls is not None and device.type == "hpu":
        softmax_mode = os.environ.get("VLLM_QWEN4_FSDPA_MODE", "fast")
        out = fsdpa_cls.apply(q_t, k_m, v_m, attn_bias, 0.0, False, scaling, softmax_mode, False)
    else:
        if num_kv_heads != q_t.shape[1]:
            rep = q_t.shape[1] // num_kv_heads
            k_m = k_m.repeat_interleave(rep, dim=1)
            v_m = v_m.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q_t.float(), k_m.float().transpose(-2, -1)) * scaling + attn_bias.float()
        probs = torch.softmax(scores, dim=-1).to(dtype=dtype)
        out = torch.matmul(probs, v_m)
    return out.transpose(1, 2)


def _qsa_tile_sort_packed(
    gids_tiled: torch.Tensor,  # [nt, t_q, K_blk] int32
    vis_tiled: torch.Tensor,   # [nt, t_q] int32
    pos_tiled: torch.Tensor,   # [nt, t_q] int32
    ratio: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``(gid << 5) | q_id`` into one int32, sort values only (no s_idx/cumsum), count uniques."""
    n_tiles, t_q, k_blk = gids_tiled.shape
    device = gids_tiled.device
    sentinel = torch.full((), 0x7FFFFFFF, dtype=torch.int32, device=device)
    q_ids = torch.arange(t_q, dtype=torch.int32, device=device).view(1, t_q, 1)

    g_valid = (
        (gids_tiled >= 0)
        & (gids_tiled < vis_tiled.unsqueeze(-1))
        & (pos_tiled.unsqueeze(-1) >= 0)
    )
    g_clean = torch.where(g_valid, (gids_tiled << 5) | q_ids, sentinel)

    has_tail = ((vis_tiled * ratio) <= pos_tiled) & (pos_tiled >= 0)
    tail_g = torch.where(has_tail, (vis_tiled << 5) | q_ids.squeeze(-1), sentinel).unsqueeze(-1)

    flat_p = torch.cat([g_clean, tail_g], dim=-1).reshape(n_tiles, t_q * (k_blk + 1))
    s_packed = torch.sort(flat_p, dim=-1).values
    gid_s = s_packed >> 5
    valid_s = s_packed < 0x7FFFFFFF
    n_uniq = valid_s[:, 0].to(torch.int32) + (
        ((gid_s[:, 1:] != gid_s[:, :-1]) & valid_s[:, 1:]).sum(dim=-1, dtype=torch.int32)
    )
    return s_packed, n_uniq


def _get_compiled_qsa_sort_packed_fn(t_q: int, n_tiles: int) -> Any:
    """Cache compiled packed Tile-Union sort+count per ``(t_q, n_tiles)``."""
    key = (t_q, n_tiles)
    fn = _COMPILED_QSA_SORT_PACKED_BY_KEY.get(key)
    if fn is None:
        def _wrapped(*args: Any, **kwargs: Any):
            return _qsa_tile_sort_packed(*args, **kwargs)

        unique_fn = _clone_fn_with_unique_code(
            _wrapped, f"_qsa_sort_packed_{t_q}_{n_tiles}"
        )
        fn = torch.compile(unique_fn, backend="hpu_backend", dynamic=False)
        _COMPILED_QSA_SORT_PACKED_BY_KEY[key] = fn
    return fn


def _get_compiled_qsa_sort_fn(t_q: int, n_tiles: int) -> Any:
    """Cache compiled Tile-Union sort+rank per ``(t_q, n_tiles)`` (prevents Dynamo recompile_limit)."""
    key = (t_q, n_tiles)
    fn = _COMPILED_QSA_SORT_BY_KEY.get(key)
    if fn is None:
        def _wrapped(*args: Any, **kwargs: Any):
            return _qsa_tile_sort_and_rank(*args, **kwargs)

        unique_fn = _clone_fn_with_unique_code(
            _wrapped, f"_qsa_sort_{t_q}_{n_tiles}"
        )
        fn = torch.compile(unique_fn, backend="hpu_backend", dynamic=False)
        _COMPILED_QSA_SORT_BY_KEY[key] = fn
    return fn


def _get_compiled_qsa_scatter_fn(t_q: int, u_cap: int, n_tiles: int) -> Any:
    """Cache compiled Tile-Union scatter per ``(t_q, u_cap, n_tiles)`` across all 10 QSA layers."""
    key = (t_q, u_cap, n_tiles)
    fn = _COMPILED_QSA_SCATTER_BY_KEY.get(key)
    if fn is None:
        def _wrapped(*args: Any, **kwargs: Any):
            return _qsa_scatter_tile_union(*args, **kwargs)

        unique_fn = _clone_fn_with_unique_code(
            _wrapped, f"_qsa_scatter_{t_q}_{u_cap}_{n_tiles}"
        )
        fn = torch.compile(unique_fn, backend="hpu_backend", dynamic=False)
        _COMPILED_QSA_SCATTER_BY_KEY[key] = fn
    return fn


def _qsa_resolve_bt_slots(
    u_gids: torch.Tensor,
    qsa_block_table: torch.Tensor,
    bsz: int,
    tiles_per_b: int,
    max_blocks: int,
    gpb: int,
    max_grps: int,
) -> torch.Tensor:
    """Resolve logical group IDs ``[n_tiles, u_cap]`` to physical/shadow group slots."""
    z = torch.zeros((), dtype=u_gids.dtype, device=u_gids.device)
    u_g_safe = torch.where(u_gids < _QSA_DEDUP_SENTINEL, u_gids, z)
    bt_t = (
        qsa_block_table.unsqueeze(1)
        .expand(bsz, tiles_per_b, max_blocks)
        .reshape(bsz * tiles_per_b, max_blocks)
    )
    if gpb == 32:
        blk_col = (u_g_safe >> 5).clamp(0, max_blocks - 1).long()
        phys_blk = bt_t.gather(1, blk_col).to(torch.int32)
        return ((phys_blk << 5) + (u_g_safe & 31)).clamp(0, max_grps - 1)
    blk_col = torch.div(u_g_safe, gpb, rounding_mode="floor").clamp(0, max_blocks - 1).long()
    phys_blk = bt_t.gather(1, blk_col).to(torch.int32)
    return (phys_blk * gpb + torch.remainder(u_g_safe, gpb)).clamp(0, max_grps - 1)


def _get_compiled_qsa_resolve_slots_fn(
    bsz: int,
    tiles_per_b: int,
    u_cap: int,
    max_blocks: int,
    gpb: int,
    max_grps: int,
) -> Any:
    """Cache compiled QSA block-table slot resolution (8.5x faster than eager 2D gather)."""
    key = (bsz, tiles_per_b, u_cap, max_blocks, gpb, max_grps)
    fn = _COMPILED_QSA_RESOLVE_SLOTS_BY_KEY.get(key)
    if fn is None:
        def _wrapped(u_gids: torch.Tensor, qsa_block_table: torch.Tensor):
            return _qsa_resolve_bt_slots(
                u_gids, qsa_block_table, bsz, tiles_per_b, max_blocks, gpb, max_grps
            )

        unique_fn = _clone_fn_with_unique_code(
            _wrapped,
            f"_qsa_resolve_slots_{bsz}_{tiles_per_b}_{u_cap}_{max_blocks}_{gpb}_{max_grps}",
        )
        fn = torch.compile(unique_fn, backend="hpu_backend", dynamic=False)
        _COMPILED_QSA_RESOLVE_SLOTS_BY_KEY[key] = fn
    return fn


def _get_compiled_qsa_fsdpa_fn(
    t_q: int, u_cap: int, macro_m: int, use_fp8: bool = False, kv_bucket_blks: int = 0
) -> Any:
    """Cache compiled Tile-Union FusedSDPA per ``(t_q, u_cap, macro_m, use_fp8, kv_bucket_blks)``."""
    key = (t_q, u_cap, macro_m, use_fp8, kv_bucket_blks)
    fn = _COMPILED_QSA_FSDPA_BY_KEY.get(key)
    if fn is None:
        def _wrapped(*args: Any, **kwargs: Any):
            return _qsa_tile_union_fsdpa_macro(*args, **kwargs)

        kv_tag = f"sh{-kv_bucket_blks}" if kv_bucket_blks < 0 else str(kv_bucket_blks)
        unique_fn = _clone_fn_with_unique_code(
            _wrapped,
            f"_qsa_fsdpa_{t_q}_{u_cap}_{macro_m}_{int(use_fp8)}_{kv_tag}",
        )
        fn = torch.compile(unique_fn, backend="hpu_backend", dynamic=False)
        _COMPILED_QSA_FSDPA_BY_KEY[key] = fn
    return fn


def _qsa_sparse_tile_static(
    q_t: torch.Tensor,              # [B, ql, H, D]
    gids_t: torch.Tensor,           # [B, ql, k_blk] int32
    vis_t: torch.Tensor,            # [B, ql] int32
    pos_t: torch.Tensor,            # [B, ql] int32
    key_cache: torch.Tensor,        # [total_slots, H_kv, D] BF16 or [B*bkt*gpb, ratio, H_kv, D] FP8
    value_cache: torch.Tensor,      # matching key_cache
    qsa_block_table: torch.Tensor,  # [B, max_blocks] int32
    block_size: int,
    ratio: int,
    num_kv_heads: int,
    scaling: float,
    fsdpa_cls: Any,
    r_offs: torch.Tensor,
    tail_offs: torch.Tensor,
    d_scale_k: torch.Tensor | None = None,
    d_scale_v: torch.Tensor | None = None,
    kv_blks_bucket: int = 0,
) -> torch.Tensor:
    """Shared stateless per-token exact QSA sparse attention tile (compiled ONCE across all layers)."""
    bsz, ql, n_heads, dim = q_t.shape
    device = q_t.device
    dtype = q_t.dtype
    gpb = block_size // ratio
    k_blk = gids_t.shape[-1]
    sel_tokens = k_blk * ratio
    tail_width = ratio
    cand_raw = sel_tokens + tail_width
    max_blocks = qsa_block_table.shape[1]
    bt = bsz * ql

    g_valid = (gids_t >= 0) & (gids_t < vis_t.unsqueeze(-1)) & (pos_t.unsqueeze(-1) >= 0)
    safe_gids = torch.where(g_valid, gids_t, torch.zeros_like(gids_t))
    sel_valid = g_valid.unsqueeze(-1).expand(bsz, ql, k_blk, ratio).reshape(bsz, ql, sel_tokens)

    tail_start = vis_t * ratio
    tail_pos = tail_start.unsqueeze(-1) + tail_offs.view(1, 1, tail_width)
    tail_valid = (tail_pos <= pos_t.unsqueeze(-1)) & (pos_t.unsqueeze(-1) >= 0)

    use_fp8_kv = d_scale_k is not None and d_scale_v is not None and kv_blks_bucket != 0
    if use_fp8_kv and kv_blks_bucket > 0:
        has_tail = (tail_start <= pos_t) & (pos_t >= 0)
        safe_tail_gid = torch.where(has_tail, vis_t, torch.zeros_like(vis_t)).unsqueeze(-1)
        all_gids = torch.cat([safe_gids, safe_tail_gid], dim=-1)
        g_per_b = kv_blks_bucket * gpb
        b_offs = (torch.arange(bsz, device=device, dtype=torch.int32) * g_per_b).view(bsz, 1, 1)
        grp_slots = (b_offs + all_gids.clamp(0, g_per_b - 1)).reshape(-1).long()
        k_sel = key_cache.index_select(0, grp_slots).view(bt, cand_raw, num_kv_heads, dim)
        v_sel = value_cache.index_select(0, grp_slots).view(bt, cand_raw, num_kv_heads, dim)
        cand_valid = torch.cat([sel_valid, tail_valid], dim=-1)
        cand_width = cand_raw
    elif use_fp8_kv and kv_blks_bucket < 0:
        # Direct physical-block-indexed FP8 shadow (key_cache/value_cache already [shadow_grps, ratio, H_kv, D]).
        total_groups = key_cache.shape[0]
        bt_flat = qsa_block_table.unsqueeze(1).expand(bsz, ql, max_blocks)
        has_tail = (tail_start <= pos_t) & (pos_t >= 0)
        safe_tail_gid = torch.where(has_tail, vis_t, torch.zeros_like(vis_t)).unsqueeze(-1)
        all_gids = torch.cat([safe_gids, safe_tail_gid], dim=-1)
        blk_col = torch.div(all_gids, gpb, rounding_mode="floor").clamp(0, max_blocks - 1).long()
        phys_blk = bt_flat.gather(2, blk_col).to(torch.int32)
        grp_slots = (
            (phys_blk * gpb + torch.remainder(all_gids, gpb))
            .reshape(-1)
            .clamp(0, total_groups - 1)
            .long()
        )
        k_sel = key_cache.index_select(0, grp_slots).view(bt, cand_raw, num_kv_heads, dim)
        v_sel = value_cache.index_select(0, grp_slots).view(bt, cand_raw, num_kv_heads, dim)
        cand_valid = torch.cat([sel_valid, tail_valid], dim=-1)
        cand_width = cand_raw
    else:
        total_slots = key_cache.shape[0]
        total_groups = total_slots // ratio
        bt_flat = qsa_block_table.unsqueeze(1).expand(bsz, ql, max_blocks)
        if (block_size % ratio) == 0 and total_groups > 0:
            has_tail = (tail_start <= pos_t) & (pos_t >= 0)
            safe_tail_gid = torch.where(has_tail, vis_t, torch.zeros_like(vis_t)).unsqueeze(-1)
            all_gids = torch.cat([safe_gids, safe_tail_gid], dim=-1)
            blk_col = torch.div(all_gids, gpb, rounding_mode="floor").clamp(0, max_blocks - 1).long()
            phys_blk = bt_flat.gather(2, blk_col).to(torch.int32)
            grp_slots = (
                (phys_blk * gpb + torch.remainder(all_gids, gpb))
                .reshape(-1)
                .clamp(0, total_groups - 1)
                .long()
            )
            kc_grp = key_cache[: total_groups * ratio].view(total_groups, ratio, num_kv_heads, dim)
            vc_grp = value_cache[: total_groups * ratio].view(total_groups, ratio, num_kv_heads, dim)
            k_sel = kc_grp.index_select(0, grp_slots).view(bt, cand_raw, num_kv_heads, dim)
            v_sel = vc_grp.index_select(0, grp_slots).view(bt, cand_raw, num_kv_heads, dim)
            cand_valid = torch.cat([sel_valid, tail_valid], dim=-1)
            cand_width = cand_raw
        else:
            blk_col = torch.div(safe_gids, gpb, rounding_mode="floor").clamp(0, max_blocks - 1).long()
            phys_blk = bt_flat.gather(2, blk_col).to(torch.int32)
            in_blk_tok = torch.remainder(safe_gids, gpb) * ratio
            sel_slots = (
                (phys_blk * block_size + in_blk_tok).unsqueeze(-1) + r_offs.view(1, 1, 1, ratio)
            ).reshape(bsz, ql, sel_tokens)
            safe_tail_pos = torch.where(tail_valid, tail_pos, torch.zeros_like(tail_pos))
            tail_blk_col = torch.div(safe_tail_pos, block_size, rounding_mode="floor").clamp(0, max_blocks - 1).long()
            tail_phys_blk = bt_flat.gather(2, tail_blk_col).to(torch.int32)
            tail_slots = tail_phys_blk * block_size + torch.remainder(safe_tail_pos, block_size)
            cand_slots = torch.cat([sel_slots, tail_slots], dim=-1)
            cand_valid = torch.cat([sel_valid, tail_valid], dim=-1)
            cand_width = cand_raw
            safe_slots = cand_slots.reshape(-1).clamp(0, total_slots - 1).long()
            k_sel = key_cache.index_select(0, safe_slots).view(bt, cand_width, num_kv_heads, dim)
            v_sel = value_cache.index_select(0, safe_slots).view(bt, cand_width, num_kv_heads, dim)

    any_valid = cand_valid.any(dim=-1, keepdim=True)
    first_col = torch.arange(cand_width, device=device).view(1, 1, cand_width) == 0
    cand_valid = cand_valid | (~any_valid & first_col)

    attn_bias = torch.where(
        cand_valid.reshape(bt, 1, 1, cand_width),
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), -1e9, dtype=dtype, device=device),
    )
    q_bt = q_t.reshape(bt, n_heads, 1, dim)
    if use_fp8_kv and device.type == "hpu":
        assert d_scale_k is not None and d_scale_v is not None
        softmax_mode = os.environ.get("VLLM_QWEN4_FSDPA_MODE", "fast")
        out_bt = _hpu_fp8_sdpa_apply(
            q_bt,
            k_sel.transpose(1, 2).contiguous(),
            v_sel.transpose(1, 2).contiguous(),
            d_scale_k,
            d_scale_v,
            attn_bias,
            scaling,
            softmax_mode,
        )
    elif fsdpa_cls is not None and device.type == "hpu":
        softmax_mode = os.environ.get("VLLM_QWEN4_FSDPA_MODE", "fast")
        out_bt = fsdpa_cls.apply(
            q_bt,
            k_sel.transpose(1, 2).contiguous(),
            v_sel.transpose(1, 2).contiguous(),
            attn_bias,
            0.0,
            False,
            scaling,
            softmax_mode,
            False,
        )
    else:
        k_use = k_sel.transpose(1, 2)
        v_use = v_sel.transpose(1, 2)
        if num_kv_heads != n_heads:
            rep = n_heads // num_kv_heads
            k_use = k_use.repeat_interleave(rep, dim=1)
            v_use = v_use.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q_bt.float(), k_use.float().transpose(-2, -1)) * scaling + attn_bias.float()
        probs = torch.softmax(scores, dim=-1).to(dtype=dtype)
        out_bt = torch.matmul(probs, v_use)
    return out_bt.squeeze(2).view(bsz, ql, n_heads, dim)


def _get_compiled_qsa_sparse_tile_fn(
    bsz: int, ql: int, max_blocks_or_bkt: int, is_repair: bool = False, use_fp8: bool = False
) -> Any:
    """Cache ONE compiled per-token sparse GQA tile per shape/mode across all layers."""
    key = (bsz, ql, max_blocks_or_bkt, is_repair, use_fp8)
    fn = _COMPILED_QSA_SPARSE_TILE_BY_KEY.get(key)
    if fn is None:
        def _wrapped(*args: Any, **kwargs: Any):
            return _qsa_sparse_tile_static(*args, **kwargs)

        unique_fn = _clone_fn_with_unique_code(
            _wrapped,
            f"_qsa_sparse_tile_{bsz}_{ql}_{max_blocks_or_bkt}_{int(is_repair)}_{int(use_fp8)}",
        )
        fn = torch.compile(unique_fn, backend="hpu_backend", dynamic=False)
        _COMPILED_QSA_SPARSE_TILE_BY_KEY[key] = fn
    return fn


def _get_compiled_qsa_prefill_tpc_fns(
    bsz: int, seq_len: int, eff_chunk_blocks: int, use_summed: bool = False
) -> tuple[Any, Any]:
    """Share one compiled pair of TPC prefill top-k chunk functions per shape bucket across all QSA layers."""
    key = (bsz, seq_len, eff_chunk_blocks, use_summed)
    pair = _COMPILED_QSA_PREFILL_TPC_BY_KEY.get(key)
    if pair is None:
        if use_summed:
            def _first(*args: Any, **kwargs: Any):
                return HpuQSAIndexer._score_and_topk_chunk_tpc_summed_first(*args, **kwargs)

            def _merge(*args: Any, **kwargs: Any):
                return HpuQSAIndexer._score_and_topk_chunk_tpc_summed_merge(*args, **kwargs)
        else:
            def _first(*args: Any, **kwargs: Any):
                return HpuQSAIndexer._score_and_topk_chunk_tpc_first(*args, **kwargs)

            def _merge(*args: Any, **kwargs: Any):
                return HpuQSAIndexer._score_and_topk_chunk_tpc_merge(*args, **kwargs)

        suffix = f"{bsz}_{seq_len}_{eff_chunk_blocks}_{int(use_summed)}"
        pair = (
            torch.compile(
                _clone_fn_with_unique_code(_first, f"_qsa_prefill_tpc_first_{suffix}"),
                backend="hpu_backend",
                dynamic=False,
            ),
            torch.compile(
                _clone_fn_with_unique_code(_merge, f"_qsa_prefill_tpc_merge_{suffix}"),
                backend="hpu_backend",
                dynamic=False,
            ),
        )
        _COMPILED_QSA_PREFILL_TPC_BY_KEY[key] = pair
    return pair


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
        self._compressed_key_cache: torch.Tensor | None = None  # [num_blocks+1, gpb, D] (Layout B) or [(num_blocks+1)*gpb, D]
        self._comp_summary_cache: torch.Tensor | None = None    # [num_blocks+1, hier_subs, D] BF16 flat sub-block means
        self._comp_summary_subs: int = 0
        self._raw_key_ring: torch.Tensor | None = None          # [num_slots, ratio, D]
        self._rope_pos_ring: torch.Tensor | None = None         # [num_slots, ratio, 3]
        self._groups_per_block: int = 32
        self._compiled_topk_chunk: Any = None
        self._compiled_merge_topk: Any = None
        self._allow_topk_compile: bool = True
        self._use_packed_layout: bool = False
        self._cos_sin_cache_f32: torch.Tensor | None = None
        self._mrope_sec_h: int = 11
        self._mrope_sec_w: int = 10

    def _prepare_cos_sin_f32(self, device: torch.device) -> torch.Tensor:
        """Share one FP32 [max_pos, 64] cos/sin table across all QSA indexers (zero extra HBM)."""
        mrope_section = getattr(self.rotary_emb, "mrope_section", None)
        if mrope_section and len(mrope_section) >= 3:
            self._mrope_sec_h = int(mrope_section[1])
            self._mrope_sec_w = int(mrope_section[2])
        raw = self.rotary_emb.cos_sin_cache
        if raw.dtype == torch.float32 and raw.device == device and raw.is_contiguous():
            self._cos_sin_cache_f32 = raw
            return raw
        cached = getattr(self.rotary_emb, "_qwen4_tpc_cs64_f32", None)
        if cached is None or cached.device != device or cached.shape != raw.shape:
            cached = raw.detach().to(device=device, dtype=torch.float32).contiguous()
            self.rotary_emb._qwen4_tpc_cs64_f32 = cached
        self._cos_sin_cache_f32 = cached
        return cached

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
        use_packed = bool(
            qtpc.available
            and device.type == "hpu"
            and dtype == torch.bfloat16
            and gpb == 32
            and self.index_head_dim == 128
            and self.compress_ratio == 4
            and int(self.rotary_emb.rotary_dim) == 64
            and os.environ.get("VLLM_QWEN4_DISABLE_TPC_QSA", "0") != "1"
        )
        self._use_packed_layout = use_packed
        if use_packed:
            self._prepare_cos_sin_f32(device)
            # Extra terminal block acts as dead sink for incomplete/pad writes.
            need_blocks = num_kv_blocks + 1
            if (
                self._compressed_key_cache is None
                or self._compressed_key_cache.ndim != 3
                or self._compressed_key_cache.shape[0] < need_blocks
                or self._compressed_key_cache.shape[1] != gpb
                or self._compressed_key_cache.device != device
            ):
                self._compressed_key_cache = torch.zeros(
                    (need_blocks, gpb, self.index_head_dim),
                    dtype=dtype,
                    device=device,
                )
            from vllm_gaudi import envs as hpu_envs

            hier_on, _, n_subs, _, _ = hpu_envs.parse_qwen4_qsa_hier_config()
            direct_enabled = bool(hpu_envs.VLLM_QWEN4_DIRECT_ENGINE)
            if direct_enabled and hier_on:
                try:
                    from vllm_gaudi.ops import hpu_direct as _hpu_direct
                    direct_enabled = bool(_hpu_direct.is_available())
                except Exception:
                    direct_enabled = False
            if hier_on and direct_enabled:
                if (
                    self._comp_summary_cache is None
                    or self._comp_summary_cache.ndim != 3
                    or self._comp_summary_cache.shape[0] < need_blocks
                    or self._comp_summary_cache.shape[1] != n_subs
                    or self._comp_summary_cache.shape[2] != self.index_head_dim
                    or self._comp_summary_cache.dtype != torch.bfloat16
                    or self._comp_summary_cache.device != device
                ):
                    self._comp_summary_cache = torch.zeros(
                        (need_blocks, n_subs, self.index_head_dim),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                self._comp_summary_subs = n_subs
            else:
                self._comp_summary_cache = None
                self._comp_summary_subs = 0
        else:
            self._comp_summary_cache = None
            self._comp_summary_subs = 0
            # Extra terminal block acts as dead sink for incomplete/pad writes.
            total_group_slots = (num_kv_blocks + 1) * gpb
            if (
                self._compressed_key_cache is None
                or self._compressed_key_cache.ndim != 2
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

        # Canonical 3-axis positions [B, L, 3].
        if mrope_pos.ndim == 2 and mrope_pos.shape[0] == 3 and mrope_pos.shape[1] == bsz * seq_len:
            pos3 = mrope_pos.transpose(0, 1).reshape(bsz, seq_len, 3).to(torch.int32)
        else:
            pos3 = mrope_pos.reshape(bsz, seq_len, 1).expand(bsz, seq_len, 3).to(torch.int32)

        # Single-wave Gaudi2 TPC-C decode compression directly into packed Layout-B block.
        if (
            not is_prompt
            and self._use_packed_layout
            and 1 <= seq_len <= 4
            and device.type == "hpu"
            and dtype == torch.bfloat16
            and self._cos_sin_cache_f32 is not None
        ):
            eff_load = load_slots.reshape(bsz).to(torch.int32)
            if has_init is not None:
                eff_load = torch.where(has_init.bool().view(bsz), eff_load, torch.zeros_like(eff_load))
            out_comp_blk, out_phys_blk, new_ring_k, new_ring_p = qtpc.qsa_compress(
                raw_k.contiguous(),
                logical_pos.to(torch.int32).contiguous(),
                pos3.contiguous(),
                qsa_block_table.to(torch.int32).contiguous(),
                eff_load.contiguous(),
                raw_ring,
                pos_ring,
                self.k_layernorm.weight,
                self._cos_sin_cache_f32,
                comp_cache,
                self._mrope_sec_h,
                self._mrope_sec_w,
                self.k_layernorm.variance_epsilon,
            )
            if seq_len == 1 and not spec_per_token_rings:
                return out_phys_blk, out_comp_blk, new_ring_k[:, 0], new_ring_p[:, 0]
            return out_phys_blk, out_comp_blk, new_ring_k, new_ring_p

        dead_comp_slot = comp_cache.shape[0] - 1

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
            # Decode / speculative verify fallback path: static unroll over seq_len (1..4).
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
            comp_k_flat = apply_hpu_mrope(self.rotary_emb, first_pos, comp_k).squeeze(1)  # [B*G, D]

            base_grp = torch.div(start_pos, ratio, rounding_mode="floor")  # [B]
            g_ids = base_grp.unsqueeze(1) + torch.arange(
                num_full_groups, device=device, dtype=torch.long
            ).unsqueeze(0)  # [B, G]
            blk_col = torch.div(g_ids, gpb, rounding_mode="floor").clamp(
                0, qsa_block_table.shape[1] - 1
            )
            phys_blk = qsa_block_table.gather(1, blk_col).long()

            if self._use_packed_layout:
                # Static-shape block-level scatter into Layout-B comp_cache [num_blocks+1, 32, 128]
                # (handles arbitrary non-4/non-128-aligned chunked prefill with zero torch.unique).
                dead_blk = comp_cache.shape[0] - 1
                base_blk = torch.div(base_grp, gpb, rounding_mode="floor")  # [B]
                n_blk_cols = (num_full_groups + gpb - 1) // gpb + 1
                blk_offs = torch.arange(n_blk_cols, device=device, dtype=torch.long).unsqueeze(0)
                raw_cols = base_blk.unsqueeze(1) + blk_offs  # [B, C]
                in_bounds_col = raw_cols < qsa_block_table.shape[1]
                touched_cols = raw_cols.clamp(0, qsa_block_table.shape[1] - 1)
                touched_phys = qsa_block_table.gather(1, touched_cols).long()
                valid_blk = in_bounds_col & (touched_phys > 0) & (touched_phys < dead_blk)
                safe_phys = torch.where(valid_blk, touched_phys, torch.full_like(touched_phys, dead_blk))

                cur_unpacked = qtpc.unpack_qsa_comp_cache(
                    comp_cache.index_select(0, safe_phys.reshape(-1))
                ).view(bsz, n_blk_cols * gpb, dim)
                local_g = (g_ids - base_blk.unsqueeze(1) * gpb).clamp(0, n_blk_cols * gpb - 1)
                local_g_exp = local_g.unsqueeze(-1).expand(bsz, num_full_groups, dim)
                existing_g = cur_unpacked.gather(1, local_g_exp)
                vals_to_write = torch.where(
                    (grp_ok & (phys_blk > 0)).unsqueeze(-1),
                    comp_k_flat.view(bsz, num_full_groups, dim),
                    existing_g,
                )
                updated_unpacked = cur_unpacked.scatter(1, local_g_exp, vals_to_write)
                comp_k_out = qtpc.pack_qsa_comp_cache(
                    updated_unpacked.view(bsz * n_blk_cols, gpb, dim)
                )
                comp_target_slot = safe_phys.reshape(-1)
            else:
                comp_k_out = comp_k_flat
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

    def _score_and_topk_chunk_static(
        self,
        q_flat: torch.Tensor,          # [B, L*4, D]
        comp_3d: torch.Tensor,         # [num_blocks+1, gpb, D]
        blk_slice: torch.Tensor,       # [B, n_blks] int32
        visible_groups: torch.Tensor,  # [B, L] int32
        g_start_t: torch.Tensor,       # [1, 1, 1] int32 on device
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
        k_blk = comp_3d.index_select(0, blk_ids)
        if self._use_packed_layout:
            k_blk = qtpc.unpack_qsa_comp_cache(k_blk)
        k_chunk = k_blk.view(bsz, n_grps, dim)
        logits = torch.bmm(q_flat, k_chunk.transpose(1, 2)).view(
            bsz, seq_len, n_heads, n_grps
        )
        chunk_scores = F.relu(logits).sum(dim=2, dtype=torch.float32)
        chunk_gids = (
            torch.arange(0, n_grps, dtype=torch.int32, device=device).view(1, 1, n_grps)
            + g_start_t
        ).expand(bsz, seq_len, n_grps)
        valid = chunk_gids < visible_groups.unsqueeze(-1)
        neg_inf = torch.tensor(-1e9, dtype=torch.float32, device=device)
        chunk_scores = torch.where(valid, chunk_scores, neg_inf)
        if n_grps > k_budget:
            top_s, top_i = torch.topk(chunk_scores, k=k_budget, dim=-1, sorted=False)
            return top_s, chunk_gids.gather(-1, top_i)
        return chunk_scores, chunk_gids

    @staticmethod
    def _merge_topk_pair(
        best_scores: torch.Tensor,
        best_gids: torch.Tensor,
        s_c: torch.Tensor,
        g_c: torch.Tensor,
        k_budget: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cat_s = torch.cat([best_scores, s_c], dim=-1)
        cat_g = torch.cat([best_gids, g_c], dim=-1)
        k_take = min(k_budget, cat_s.shape[-1])
        top_s, top_i = torch.topk(cat_s, k=k_take, dim=-1, sorted=False)
        return top_s, cat_g.gather(-1, top_i)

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
        g_start_t = torch.tensor([[[g_start]]], dtype=torch.int32, device=q_flat.device)
        return self._score_and_topk_chunk_static(
            q_flat, comp_3d, blk_slice, visible_groups, g_start_t, seq_len, n_heads, gpb, k_budget
        )

    @staticmethod
    def _score_and_topk_chunk_tpc_summed_first(
        q_flat: torch.Tensor,          # [B, L*4, D]
        comp_3d: torch.Tensor,         # [num_blocks+1, gpb, D]
        blk_slice: torch.Tensor,       # [B, n_blks] int32
        visible_groups: torch.Tensor,  # [B, L] int32
        g_start_t: torch.Tensor,       # [1] int32 on device
        dummy_prev_s: torch.Tensor,    # [1, 1, 512] float32
        dummy_prev_g: torch.Tensor,    # [1, 1, 512] int32
        bit16_w: torch.Tensor,         # [1, 1, 1, 16] int32 (unused in first chunk)
        seq_len: int,
        n_heads: int,
        gpb: int,
        use_packed: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del bit16_w
        bsz = q_flat.shape[0]
        dim = q_flat.shape[-1]
        n_grps = blk_slice.shape[1] * gpb
        blk_ids = blk_slice.reshape(-1).clamp(0, comp_3d.shape[0] - 1).long()
        k_blk = comp_3d.index_select(0, blk_ids)
        if use_packed:
            k_blk = qtpc.unpack_qsa_comp_cache(k_blk)
        k_chunk = k_blk.view(bsz, n_grps, dim)
        # Synapse SRAM-fuses bmm + relu + sum(dim=2) -> 4x smaller HBM traffic than raw logits!
        summed = F.relu(
            torch.bmm(q_flat, k_chunk.transpose(1, 2)).view(bsz, seq_len, n_heads, n_grps)
        ).sum(dim=2)
        rmax = summed.amax(dim=-1).clamp(min=0.0)
        dummy_mask = summed.new_empty((1, 1, 8), dtype=torch.int32)
        lo = torch.zeros((bsz, seq_len), dtype=torch.int32, device=summed.device)
        hi = rmax.view(torch.int16).to(torch.int32).clamp(0, 0x7F80)
        row_bounds = torch.stack([lo, hi], dim=-1)
        return qtpc.qsa_prefill_topk_summed(
            summed, visible_groups, g_start_t, dummy_prev_s, dummy_prev_g, dummy_mask, row_bounds, 0
        )

    @staticmethod
    def _score_and_topk_chunk_tpc_summed_merge(
        q_flat: torch.Tensor,          # [B, L*4, D]
        comp_3d: torch.Tensor,         # [num_blocks+1, gpb, D]
        blk_slice: torch.Tensor,       # [B, n_blks] int32
        visible_groups: torch.Tensor,  # [B, L] int32
        g_start_t: torch.Tensor,       # [1] int32 on device
        prev_scores: torch.Tensor,     # [B, L, 512] float32
        prev_gids: torch.Tensor,       # [B, L, 512] int32
        bit16_w: torch.Tensor,         # [1, 1, 1, 16] int32
        seq_len: int,
        n_heads: int,
        gpb: int,
        use_packed: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = q_flat.shape[0]
        dim = q_flat.shape[-1]
        n_grps = blk_slice.shape[1] * gpb
        n_vec = n_grps // 128
        n_words = (n_vec + 15) // 16
        blk_ids = blk_slice.reshape(-1).clamp(0, comp_3d.shape[0] - 1).long()
        k_blk = comp_3d.index_select(0, blk_ids)
        if use_packed:
            k_blk = qtpc.unpack_qsa_comp_cache(k_blk)
        k_chunk = k_blk.view(bsz, n_grps, dim)
        summed = F.relu(
            torch.bmm(q_flat, k_chunk.transpose(1, 2)).view(bsz, seq_len, n_heads, n_grps)
        ).sum(dim=2)
        gmax = summed.view(bsz, seq_len, n_vec, 128).amax(dim=-1)
        rmax = gmax.amax(dim=-1).clamp(min=0.0)
        pmin_bf = prev_scores.amin(dim=-1).clamp(min=-1.0).to(torch.bfloat16)
        pmax_bf = prev_scores.amax(dim=-1).clamp(min=0.0).to(torch.bfloat16)
        hit = (gmax > pmin_bf.unsqueeze(-1)).to(torch.int32)
        if n_words * 16 > n_vec:
            hit = F.pad(hit, (0, n_words * 16 - n_vec), value=0)
        vec_mask = (hit.view(bsz, seq_len, n_words, 16) * bit16_w).sum(dim=-1, dtype=torch.int32)
        if n_words < 8:
            vec_mask = F.pad(vec_mask, (0, 8 - n_words), value=0)
        lo = pmin_bf.view(torch.int16).to(torch.int32)
        hi = torch.maximum(pmax_bf, rmax).view(torch.int16).to(torch.int32).clamp(0, 0x7F80)
        row_bounds = torch.stack([lo, hi], dim=-1)
        return qtpc.qsa_prefill_topk_summed(
            summed, visible_groups, g_start_t, prev_scores, prev_gids, vec_mask, row_bounds, 1
        )

    @staticmethod
    def _score_and_topk_chunk_tpc_first(
        q_flat: torch.Tensor,          # [B, L*4, D]
        comp_3d: torch.Tensor,         # [num_blocks+1, gpb, D]
        blk_slice: torch.Tensor,       # [B, n_blks] int32
        visible_groups: torch.Tensor,  # [B, L] int32
        g_start_t: torch.Tensor,       # [1] int32 on device
        dummy_prev_s: torch.Tensor,    # [1, 1, 512] float32
        dummy_prev_g: torch.Tensor,    # [1, 1, 512] int32
        seq_len: int,
        n_heads: int,
        gpb: int,
        use_packed: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = q_flat.shape[0]
        dim = q_flat.shape[-1]
        n_grps = blk_slice.shape[1] * gpb
        blk_ids = blk_slice.reshape(-1).clamp(0, comp_3d.shape[0] - 1).long()
        k_blk = comp_3d.index_select(0, blk_ids)
        if use_packed:
            k_blk = qtpc.unpack_qsa_comp_cache(k_blk)
        k_chunk = k_blk.view(bsz, n_grps, dim)
        logits = torch.bmm(q_flat, k_chunk.transpose(1, 2)).view(
            bsz, seq_len, n_heads, n_grps
        )
        return qtpc.qsa_prefill_score_topk(
            logits, visible_groups, g_start_t, dummy_prev_s, dummy_prev_g, 0
        )

    @staticmethod
    def _score_and_topk_chunk_tpc_merge(
        q_flat: torch.Tensor,          # [B, L*4, D]
        comp_3d: torch.Tensor,         # [num_blocks+1, gpb, D]
        blk_slice: torch.Tensor,       # [B, n_blks] int32
        visible_groups: torch.Tensor,  # [B, L] int32
        g_start_t: torch.Tensor,       # [1] int32 on device
        prev_scores: torch.Tensor,     # [B, L, 512] float32
        prev_gids: torch.Tensor,       # [B, L, 512] int32
        seq_len: int,
        n_heads: int,
        gpb: int,
        use_packed: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = q_flat.shape[0]
        dim = q_flat.shape[-1]
        n_grps = blk_slice.shape[1] * gpb
        blk_ids = blk_slice.reshape(-1).clamp(0, comp_3d.shape[0] - 1).long()
        k_blk = comp_3d.index_select(0, blk_ids)
        if use_packed:
            k_blk = qtpc.unpack_qsa_comp_cache(k_blk)
        k_chunk = k_blk.view(bsz, n_grps, dim)
        logits = torch.bmm(q_flat, k_chunk.transpose(1, 2)).view(
            bsz, seq_len, n_heads, n_grps
        )
        return qtpc.qsa_prefill_score_topk(
            logits, visible_groups, g_start_t, prev_scores, prev_gids, 1
        )

    @staticmethod
    def _plan_qsa_tpc_chunks(
        active_blocks: int,
        max_chunk_blocks: int,
        *,
        exact_tail: bool = True,
        recency_first: bool = True,
    ) -> list[tuple[int, int, int]]:
        """Plan ``(blk_start, blk_end, chunk_bucket)`` schedule for TPC prefill Top-K.

        - ``exact_tail=True``: fits the final partial chunk to the tightest bucket in
          ``{64, 128, 256, 512}`` (bounded by ``max_chunk_blocks``), eliminating up to
          87.5% wasted tail BMM/Top-K work across 72K..512K contexts.
        - ``recency_first=True``: scans the newest full/large chunk (>=128 blocks) first
          to establish a high ``prev_min`` threshold, then any newer small tail chunk,
          then chunk 0 (attention sinks), then remaining middle chunks newest-to-oldest
          so Kernel #20 vector-mask pruning skips non-competitive middle history.
        """
        if active_blocks <= 0:
            return []

        def _ceil_bkt(n_blks: int) -> int:
            for cand in (64, 128, 256, 512):
                if cand >= max_chunk_blocks:
                    return max_chunk_blocks
                if n_blks <= cand:
                    return cand
            return max_chunk_blocks

        if active_blocks <= max_chunk_blocks:
            return [(0, active_blocks, _ceil_bkt(active_blocks))]

        raw: list[tuple[int, int, int]] = []
        for blk_start in range(0, active_blocks, max_chunk_blocks):
            blk_end = min(blk_start + max_chunk_blocks, active_blocks)
            bkt = _ceil_bkt(blk_end - blk_start) if exact_tail else max_chunk_blocks
            raw.append((blk_start, blk_end, bkt))

        if not recency_first or len(raw) <= 1:
            return raw

        # Seed with newest chunk having >= 128 blocks so every token in an 8K (64-blk)
        # prefill chunk has >= 2048 >= 512 valid groups on chunk 0 (avoiding -1.0 pmin).
        seed_idx = len(raw) - 1
        for i in range(len(raw) - 1, -1, -1):
            if (raw[i][1] - raw[i][0]) >= 128:
                seed_idx = i
                break

        order: list[int] = [seed_idx]
        seen = {seed_idx}
        # Immediately merge any newer small tail chunk so current-window recency raises pmin.
        last_idx = len(raw) - 1
        if last_idx not in seen:
            order.append(last_idx)
            seen.add(last_idx)
        # Merge chunk 0 (attention sinks) next before scanning middle chunks.
        if 0 not in seen:
            order.append(0)
            seen.add(0)
        # Scan remaining middle chunks newest -> oldest.
        for i in range(len(raw) - 1, -1, -1):
            if i not in seen:
                order.append(i)
                seen.add(i)
        return [raw[i] for i in order]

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
        max_vis_grp_cpu: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Scan prefill KV blocks outside Dynamo with compiled fixed-shape chunks and zero HPU sync.

        Reads ``max_vis_grp_cpu`` on CPU (eliminating HPU-to-CPU ``.item()`` stalls across all
        10 QSA layers), sizes each chunk to a fixed bucket width ``{64, 128, 256, 512}`` so
        chunks share compiled graphs without excessive tail padding, scans newest+sink chunks
        first to maximize Kernel #20 vector-mask pruning, and uses fused 24-core Gaudi2 TPC-C
        ``qsa_prefill_topk_summed`` when available.
        """
        max_blocks = qsa_block_table.shape[1]
        bsz = q_flat.shape[0]
        device = q_flat.device
        is_hpu = device.type == "hpu"
        if max_vis_grp_cpu is not None and max_vis_grp_cpu.device.type == "cpu":
            max_vis_grp = int(max_vis_grp_cpu.item())
        else:
            max_vis_grp = int(visible_groups.max().item()) if visible_groups.numel() > 0 else 0
        active_blocks = min(max_blocks, max(1, (max_vis_grp + gpb - 1) // gpb))

        # S0.3: Pooled Tile-Max long-context (>16K) prefill selection (default q_tile=128, m_sel=768).
        # Keeps <=16K (max_vis_grp <= 4096) and small tail chunks (<1024) strictly exact.
        pf_mode, tm_q_tile, tm_m_sel = _qsa_prefill_tilemax_config()
        ratio = self.compress_ratio
        tm_max_n_loc = (tm_q_tile // ratio) + 2 if tm_q_tile > 0 else 0
        tm_k_hist = tm_m_sel - tm_max_n_loc
        if (
            pf_mode == "tilemax"
            and tm_q_tile >= 16
            and (tm_q_tile % ratio) == 0
            and tm_k_hist >= 256
            and seq_len >= max(1024, tm_q_tile)
            and (seq_len % tm_q_tile) == 0
            and max_vis_grp > 4096
        ):
            n_tiles = seq_len // tm_q_tile
            vis_tiled = visible_groups.reshape(bsz, n_tiles, tm_q_tile).to(torch.int32)
            # Subtract 1 safely so every p0 % ratio alignment includes its local + open-tail groups.
            tile_loc0 = (vis_tiled[:, :, 0] - 1).clamp_min(0).unsqueeze(-1)  # [B, n_tiles, 1]
            max_chunk_blks = 128 if (bsz * seq_len) > 8192 else 512
            chunk_plan = self._plan_qsa_tpc_chunks(
                active_blocks, max_chunk_blks, exact_tail=True, recency_first=False
            )
            use_compile = is_hpu and self._allow_topk_compile
            best_s: torch.Tensor | None = None
            best_g: torch.Tensor | None = None
            for chunk_idx, (blk_start, blk_end, chunk_bkt) in enumerate(chunk_plan):
                blk_slice = qsa_block_table[:, blk_start:blk_end]
                if blk_slice.shape[1] < chunk_bkt:
                    blk_slice = F.pad(blk_slice, (0, chunk_bkt - blk_slice.shape[1]), value=0)
                g_start_t = torch.tensor([blk_start * gpb], dtype=torch.int32, device=device)
                sc_fn = (
                    _get_compiled_qsa_tilemax_score_fn(bsz, seq_len, chunk_bkt, tm_q_tile, tm_k_hist)
                    if use_compile
                    else _qsa_tilemax_score_chunk
                )
                cs, cg = sc_fn(
                    q_flat,
                    comp_3d,
                    blk_slice,
                    tile_loc0,
                    g_start_t,
                    n_tiles,
                    tm_q_tile,
                    n_heads,
                    gpb,
                    self._use_packed_layout,
                    tm_k_hist,
                )
                if best_s is None:
                    best_s, best_g = cs, cg
                else:
                    assert best_g is not None
                    mg_fn = (
                        _get_compiled_qsa_tilemax_merge_fn(bsz, n_tiles, tm_k_hist)
                        if use_compile
                        else _qsa_tilemax_merge_topk
                    )
                    best_s, best_g = mg_fn(best_s, best_g, cs, cg, tm_k_hist)
                if is_hpu and active_blocks > 4096 and (chunk_idx & 7) == 7:
                    torch.hpu.synchronize()
            assert best_s is not None and best_g is not None
            loc_offs = torch.arange(tm_max_n_loc, dtype=torch.int32, device=device).view(
                1, 1, tm_max_n_loc
            )
            loc_gids = tile_loc0 + loc_offs
            hist_gids = torch.where(best_s > -1e8, best_g, torch.full_like(best_g, -1))
            # Shape [B, n_tiles, tm_m_sel] (n_tiles < seq_len) signals tilemax path downstream.
            return torch.cat([hist_gids, loc_gids], dim=-1)

        use_tpc_prefill = (
            qtpc.available
            and is_hpu
            and q_flat.dtype == torch.bfloat16
            and n_heads == 4
            and k_budget == 512
            and gpb == 32
            and os.environ.get("VLLM_QWEN4_DISABLE_TPC_QSA", "0") != "1"
        )
        if use_tpc_prefill:
            use_summed = os.environ.get("VLLM_QWEN4_QSA_SUMMED_TOPK", "1") != "0"
            if use_summed:
                max_chunk_blocks = 128 if (bsz * seq_len) > 8192 else 512
            else:
                max_chunk_blocks = 128 if (bsz * seq_len) > 8192 else 256

            exact_tail = os.environ.get("VLLM_QWEN4_QSA_EXACT_TAIL", "1") != "0"
            recency_first = use_summed and (
                os.environ.get("VLLM_QWEN4_QSA_RECENCY_SCAN", "1") != "0"
            )
            chunk_plan = self._plan_qsa_tpc_chunks(
                active_blocks,
                max_chunk_blocks,
                exact_tail=exact_tail,
                recency_first=recency_first,
            )

            vis_i32 = visible_groups.to(torch.int32).contiguous()
            dummy_s = q_flat.new_empty((1, 1, 512), dtype=torch.float32)
            dummy_g = q_flat.new_empty((1, 1, 512), dtype=torch.int32)
            bit16_w = (
                (1 << torch.arange(16, dtype=torch.int32, device=device)).view(1, 1, 1, 16)
                if use_summed
                else None
            )
            best_scores: torch.Tensor | None = None
            best_gids: torch.Tensor | None = None
            for chunk_idx, (blk_start, blk_end, chunk_bkt) in enumerate(chunk_plan):
                if self._allow_topk_compile:
                    first_fn, merge_fn = _get_compiled_qsa_prefill_tpc_fns(
                        bsz, seq_len, chunk_bkt, use_summed=use_summed
                    )
                elif use_summed:
                    first_fn = self._score_and_topk_chunk_tpc_summed_first
                    merge_fn = self._score_and_topk_chunk_tpc_summed_merge
                else:
                    first_fn = self._score_and_topk_chunk_tpc_first
                    merge_fn = self._score_and_topk_chunk_tpc_merge

                blk_slice = qsa_block_table[:, blk_start:blk_end]
                if blk_slice.shape[1] < chunk_bkt:
                    blk_slice = F.pad(blk_slice, (0, chunk_bkt - blk_slice.shape[1]), value=0)
                g_start_t = torch.tensor([blk_start * gpb], dtype=torch.int32, device=device)
                if best_scores is None:
                    if use_summed:
                        assert bit16_w is not None
                        best_scores, best_gids = first_fn(
                            q_flat, comp_3d, blk_slice, vis_i32, g_start_t,
                            dummy_s, dummy_g, bit16_w,
                            seq_len, n_heads, gpb, self._use_packed_layout,
                        )
                    else:
                        best_scores, best_gids = first_fn(
                            q_flat, comp_3d, blk_slice, vis_i32, g_start_t,
                            dummy_s, dummy_g,
                            seq_len, n_heads, gpb, self._use_packed_layout,
                        )
                else:
                    assert best_gids is not None
                    if use_summed:
                        assert bit16_w is not None
                        best_scores, best_gids = merge_fn(
                            q_flat, comp_3d, blk_slice, vis_i32, g_start_t,
                            best_scores, best_gids, bit16_w,
                            seq_len, n_heads, gpb, self._use_packed_layout,
                        )
                    else:
                        best_scores, best_gids = merge_fn(
                            q_flat, comp_3d, blk_slice, vis_i32, g_start_t,
                            best_scores, best_gids,
                            seq_len, n_heads, gpb, self._use_packed_layout,
                        )
                # Drain HPU pipeline every 8 chunks beyond 262K ctx (512K for 512-blk summed mode).
                drain_thresh = 4096 if use_summed else 2048
                if active_blocks > drain_thresh and (chunk_idx & 7) == 7:
                    torch.hpu.synchronize()
            assert best_gids is not None
            return best_gids

        # PyTorch fallback path (CPU unit tests or VLLM_QWEN4_DISABLE_TPC_QSA=1).
        eff_chunk_blocks = 64 if active_blocks <= 64 else max(chunk_blocks, 128)

        score_fn = self._score_and_topk_chunk_static
        merge_fn = self._merge_topk_pair
        if is_hpu and self._allow_topk_compile:
            if self._compiled_topk_chunk is None:
                self._compiled_topk_chunk = torch.compile(
                    self._score_and_topk_chunk_static, backend="hpu_backend", dynamic=False
                )
            if self._compiled_merge_topk is None:
                self._compiled_merge_topk = torch.compile(
                    self._merge_topk_pair, backend="hpu_backend", dynamic=False
                )
            score_fn = self._compiled_topk_chunk
            merge_fn = self._compiled_merge_topk

        best_scores = None
        best_gids = None
        for chunk_idx, blk_start in enumerate(range(0, active_blocks, eff_chunk_blocks)):
            blk_end = min(blk_start + eff_chunk_blocks, active_blocks)
            blk_slice = qsa_block_table[:, blk_start:blk_end]
            if blk_slice.shape[1] < eff_chunk_blocks:
                # Pad tail blocks with 0; their group ids are >= active_blocks * gpb >= max_vis_grp
                # so `chunk_gids < visible_groups` masks them out cleanly with zero recompiles.
                blk_slice = F.pad(blk_slice, (0, eff_chunk_blocks - blk_slice.shape[1]), value=0)
            g_start_t = torch.tensor([[[blk_start * gpb]]], dtype=torch.int32, device=device)
            s_c, g_c = score_fn(
                q_flat,
                comp_3d,
                blk_slice,
                visible_groups,
                g_start_t,
                seq_len,
                n_heads,
                gpb,
                k_budget,
            )
            if best_scores is None:
                best_scores, best_gids = s_c, g_c
            else:
                assert best_gids is not None
                best_scores, best_gids = merge_fn(best_scores, best_gids, s_c, g_c, k_budget)
            # Drain HPU pipeline every 4 chunks only beyond 65K ctx to bound peak HBM < 1.2 GiB at 1M.
            if is_hpu and active_blocks > 512 and (chunk_idx & 3) == 3:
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
        max_vis_grp_cpu: torch.Tensor | None = None,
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

        # 24-core VLM-resident Gaudi2 TPC-C 2-stage indexer on decode (fixed bt width, zero recompiles!).
        if (
            self._use_packed_layout
            and seq_len <= 8
            and n_heads == 4
            and dim == 128
            and gpb == 32
            and k_budget == 512
            and q_idx.device.type == "hpu"
            and q_idx.dtype == torch.bfloat16
        ):
            return qtpc.qsa_idx_topk512(
                q_idx.contiguous(),
                comp_cache,
                qsa_block_table.to(torch.int32).contiguous(),
                visible_groups.to(torch.int32).contiguous(),
                num_chunks=24,
            )

        # On decode (L<=8), 512 blocks = 16384 groups per chunk -> only 16 steps at 1M ctx.
        # On prefill (L>8), route through _select_topk_long_prefill whenever Gaudi2 TPC-C
        # prefill top-k is eligible or max_blocks > 256 so all 10 layers share compiled
        # fixed-width chunks with zero decoder-graph recompiles.
        chunk_blocks = 512 if seq_len <= 8 else (64 if seq_len > 2048 else 128)

        q_flat = q_idx.reshape(bsz, seq_len * n_heads, dim)
        comp_3d = comp_cache.view(-1, gpb, dim)  # [num_blocks+1, gpb, D]

        use_tpc_prefill = (
            qtpc.available
            and q_idx.device.type == "hpu"
            and q_idx.dtype == torch.bfloat16
            and n_heads == 4
            and k_budget == 512
            and gpb == 32
            and os.environ.get("VLLM_QWEN4_DISABLE_TPC_QSA", "0") != "1"
        )
        if seq_len > 8 and (max_blocks > 256 or use_tpc_prefill):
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
                max_vis_grp_cpu=max_vis_grp_cpu,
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
        self.indexer._allow_topk_compile = self._allow_tile_compile
        self._compiled_sparse_gqa_tile: Any = None
        self.gdn_cache_group_idx: torch.Tensor | None = None
        self.gdn_cache_group_id_cpu: int = 0
        self._gdn_ref_layer: nn.Module | None = None
        # Pre-bound KV cache references populated by prepare_qwen4_caches() for
        # zero-graph-break compiled decode.
        self._key_cache: torch.Tensor | None = None
        self._value_cache: torch.Tensor | None = None
        self._cached_block_size: int = 128
        self._fp8_kv_shadow_k: torch.Tensor | None = None
        self._fp8_kv_shadow_v: torch.Tensor | None = None
        self._fp8_kv_shadow_blks: int = 0
        self._fp8_d_scale_k: torch.Tensor | None = None
        self._fp8_d_scale_v: torch.Tensor | None = None
        self._kv_block_scales: torch.Tensor | None = None
        self._kv_default_scales: torch.Tensor | None = None
        self._kv_tail_bf16: torch.Tensor | None = None
        self.register_buffer("_prefill_fp8_qkv_w", None, persistent=False)
        self.register_buffer("_prefill_fp8_qkv_s", None, persistent=False)

    def prepare_prefill_fp8_proj(self) -> bool:
        """Populate dual-precision Gaudi2-safe scalar-FP8 prefill buffer for qkv_proj."""
        if getattr(self, "_prefill_fp8_qkv_w", None) is not None:
            return True
        if (
            os.environ.get("VLLM_QWEN4_PREFILL_FP8_PROJ", "1") == "0"
            or not hasattr(self, "qkv_proj")
            or not hasattr(self.qkv_proj, "weight")
            or self.qkv_proj.weight.device.type != "hpu"
            or self.qkv_proj.weight.dtype != torch.bfloat16
            or getattr(self.qkv_proj, "bias", None) is not None
            or hasattr(self.qkv_proj, "lora_a_stacked")
            or self.num_heads != getattr(self, "total_num_heads", self.num_heads)
        ):
            return False
        dev = self.qkv_proj.weight.device
        with torch.no_grad():
            w_f32 = self.qkv_proj.weight.detach().float()
            w_s = ((w_f32.abs().max() + 1e-8) * (1.0 / 224.0)).reshape(1).to(
                dtype=torch.float32, device=dev
            )
            self._prefill_fp8_qkv_w = (
                (w_f32 / w_s.to(w_f32.device))
                .clamp(-224.0, 224.0)
                .to(dtype=torch.float8_e4m3fn, device=dev)
                .contiguous()
            )
            self._prefill_fp8_qkv_s = w_s.contiguous()
        return True

    def bind_qsa_caches(
        self,
        block_size: int,
        enable_fp8_shadow: bool = True,
        max_shadow_blks: int | None = None,
    ) -> bool:
        """Bind paged KV cache and pre-allocate indexer (+ optional FP8 KV shadow) caches before compilation."""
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
            dtype=torch.bfloat16 if key_cache.dtype == torch.float8_e4m3fn else key_cache.dtype,
        )
        if key_cache.dtype == torch.float8_e4m3fn:
            # Unified Native Per-Block Per-Head Safe FP8 Main KV + Path-1 Lossless BF16 Active-Tail Ring:
            #   - _kv_block_scales [num_blks+1, 8] FP32: cols 0..3 = [k0,k1,v0,v1], col 4 = int32 tail_slot
            #   - _kv_tail_bf16 [65, block_size, 2, 512] BF16 (~16.25 MiB/layer)
            self._kv_block_scales = torch.zeros(
                (num_kv_blocks + 1, 8), dtype=torch.float32, device=key_cache.device
            )
            self._kv_default_scales = torch.zeros(
                (4,), dtype=torch.float32, device=key_cache.device
            )
            self._kv_tail_bf16 = torch.zeros(
                (QWEN4_QSA_TAIL_SLOTS, self._cached_block_size, 2, self.num_kv_heads * self.head_dim),
                dtype=torch.bfloat16,
                device=key_cache.device,
            )
            self._fp8_kv_shadow_k = None
            self._fp8_kv_shadow_v = None
            self._fp8_kv_shadow_blks = 0
            self._fp8_d_scale_k = None
            self._fp8_d_scale_v = None
        elif (
            enable_fp8_shadow
            and os.environ.get("VLLM_QWEN4_FP8_KV_SHADOW", "1") != "0"
            and _qsa_prefill_fp8_enabled()
            and key_cache.device.type == "hpu"
            and key_cache.dtype == torch.bfloat16
            and key_cache.ndim == 3
        ):
            if max_shadow_blks is not None:
                req_blks = int(max_shadow_blks)
            else:
                req_blks = int(os.environ.get("VLLM_QWEN4_FP8_KV_SHADOW_BLOCKS", "8192"))
            shadow_blks = min(num_kv_blocks, req_blks)
            if shadow_blks >= 256:
                sh_slots = shadow_blks * self._cached_block_size + 1
                self._fp8_kv_shadow_k = torch.zeros(
                    (sh_slots, key_cache.shape[1], key_cache.shape[2]),
                    dtype=torch.float8_e4m3fn,
                    device=key_cache.device,
                )
                self._fp8_kv_shadow_v = torch.zeros(
                    (sh_slots, value_cache.shape[1], value_cache.shape[2]),
                    dtype=torch.float8_e4m3fn,
                    device=value_cache.device,
                )
                self._fp8_kv_shadow_blks = shadow_blks
                self._fp8_d_scale_k = torch.zeros((1,), dtype=torch.float32, device=key_cache.device)
                self._fp8_d_scale_v = torch.zeros((1,), dtype=torch.float32, device=value_cache.device)
        if not (
            key_cache.dtype == torch.float8_e4m3fn
            or (
                get_tensor_model_parallel_world_size() == 1
                and _qwen4_direct_native_requested()
            )
        ):
            self.prepare_prefill_fp8_proj()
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
            softmax_mode = os.environ.get("VLLM_QWEN4_FSDPA_MODE", "fast")
            return self._fsdpa.apply(
                q,
                k,
                v,
                attn_bias.to(dtype=q.dtype),
                0.0,
                False,
                self.scaling,
                softmax_mode,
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
        if key_cache.dtype == torch.float8_e4m3fn and getattr(self, "_kv_block_scales", None) is not None:
            safe_fblks = flat_blks.clamp(0, self._kv_block_scales.shape[0] - 1)
            blk_sc_full = self._kv_block_scales.index_select(0, safe_fblks)
            blk_sc = blk_sc_full[:, :4].view(bsz, max_blocks, 1, 4)
            k_sc = blk_sc[..., :2].to(q.dtype).expand(
                bsz, max_blocks, block_size, self.num_kv_heads
            ).reshape(bsz, kv_len, self.num_kv_heads, 1)
            v_sc = blk_sc[..., 2:].to(q.dtype).expand(
                bsz, max_blocks, block_size, self.num_kv_heads
            ).reshape(bsz, kv_len, self.num_kv_heads, 1)
            k_seq = k_seq.to(q.dtype) * k_sc
            v_seq = v_seq.to(q.dtype) * v_sc
            if getattr(self, "_kv_tail_bf16", None) is not None and blk_sc_full.shape[1] >= 5:
                k_seq, v_seq = self._overlay_dense_bf16_tail(
                    k_seq, v_seq, blk_sc_full, bsz, max_blocks, block_size, dim, q.dtype
                )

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

    @torch._dynamo.disable
    def _overlay_dense_bf16_tail(
        self,
        k_seq: torch.Tensor,
        v_seq: torch.Tensor,
        blk_sc_full: torch.Tensor,
        bsz: int,
        max_blocks: int,
        block_size: int,
        dim: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kv_tail = self._kv_tail_bf16
        if kv_tail is None:
            return k_seq, v_seq
        ts_flat = blk_sc_full.contiguous().view(torch.int32)[:, 4]
        open_mask = (ts_flat > 0) & (ts_flat < kv_tail.shape[0])
        if not bool(open_mask.any().item()):
            return k_seq, v_seq
        kv_len = max_blocks * block_size
        safe_ts = torch.where(open_mask, ts_flat, torch.zeros_like(ts_flat)).long()
        tail_kv = kv_tail.index_select(0, safe_ts)
        tk = tail_kv[:, :, 0, :].view(bsz, kv_len, self.num_kv_heads, dim).to(dtype)
        tv = tail_kv[:, :, 1, :].view(bsz, kv_len, self.num_kv_heads, dim).to(dtype)
        om = open_mask.view(bsz, max_blocks, 1, 1, 1).expand(
            bsz, max_blocks, block_size, self.num_kv_heads, dim
        ).reshape(bsz, kv_len, self.num_kv_heads, dim)
        return torch.where(om, tk, k_seq), torch.where(om, tv, v_seq)

    @torch._dynamo.disable
    def _overlay_sparse_grp_bf16_tail(
        self,
        k_sel: torch.Tensor,
        v_sel: torch.Tensor,
        g_sc_full: torch.Tensor,
        all_gids: torch.Tensor,
        bt: int,
        n_grps_q: int,
        gpb: int,
        ratio: int,
        dim: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kv_tail = self._kv_tail_bf16
        if kv_tail is None:
            return k_sel, v_sel
        ts_flat = g_sc_full.contiguous().view(torch.int32)[:, 4]
        open_mask = (ts_flat > 0) & (ts_flat < kv_tail.shape[0])
        if not bool(open_mask.any().item()):
            return k_sel, v_sel
        safe_ts = torch.where(open_mask, ts_flat, torch.zeros_like(ts_flat)).long()
        rem_g = torch.remainder(all_gids.reshape(-1).clamp_min(0).long(), gpb)
        tail_gidx = safe_ts * gpb + rem_g
        flat_tail = kv_tail.view(kv_tail.shape[0] * gpb, ratio, 2, self.num_kv_heads, dim)
        t_sel = flat_tail.index_select(0, tail_gidx)
        cand_raw = n_grps_q * ratio
        tk = t_sel[:, :, 0, :, :].reshape(bt, cand_raw, self.num_kv_heads, dim).to(dtype)
        tv = t_sel[:, :, 1, :, :].reshape(bt, cand_raw, self.num_kv_heads, dim).to(dtype)
        om = open_mask.view(bt, n_grps_q, 1, 1, 1).expand(
            bt, n_grps_q, ratio, self.num_kv_heads, dim
        ).reshape(bt, cand_raw, self.num_kv_heads, dim)
        return torch.where(om, tk, k_sel), torch.where(om, tv, v_sel)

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
        total_slots = key_cache.shape[0]
        max_blocks = qsa_block_table.shape[1]
        bt = bsz * ql

        # 1. Group-aligned sparse KV gather: every compressed group + the open tail
        #    group are 4-token aligned inside a single physical KV block, so viewing
        #    key/value caches as [total_groups, ratio, H_kv, D] gathers 513 contiguous
        #    4-KiB chunks in ONE index_select (no 4x slot expansion, no dummy pad rows).
        total_groups = total_slots // ratio
        g_valid = (gids_t >= 0) & (gids_t < vis_t.unsqueeze(-1)) & (pos_t.unsqueeze(-1) >= 0)
        safe_gids = torch.where(g_valid, gids_t, torch.zeros_like(gids_t))
        sel_valid = g_valid.unsqueeze(-1).expand(bsz, ql, k_blk, ratio).reshape(
            bsz, ql, sel_tokens
        )

        tail_start = vis_t * ratio  # [B, ql]
        tail_pos = tail_start.unsqueeze(-1) + tail_offs.view(1, 1, tail_width)
        tail_valid = (tail_pos <= pos_t.unsqueeze(-1)) & (pos_t.unsqueeze(-1) >= 0)

        bt_flat = qsa_block_table.unsqueeze(1).expand(bsz, ql, max_blocks)
        if (block_size % ratio) == 0 and total_groups > 0:
            has_tail = (tail_start <= pos_t) & (pos_t >= 0)
            safe_tail_gid = torch.where(has_tail, vis_t, torch.zeros_like(vis_t)).unsqueeze(-1)
            all_gids = torch.cat([safe_gids, safe_tail_gid], dim=-1)  # [B, ql, k_blk + 1]
            blk_col = torch.div(all_gids, gpb, rounding_mode="floor").clamp(0, max_blocks - 1).long()
            phys_blk = bt_flat.gather(2, blk_col).to(torch.int32)
            grp_slots = (
                (phys_blk * gpb + torch.remainder(all_gids, gpb))
                .reshape(-1)
                .clamp(0, total_groups - 1)
                .long()
            )
            kc_grp = key_cache[: total_groups * ratio].view(
                total_groups, ratio, self.num_kv_heads, dim
            )
            vc_grp = value_cache[: total_groups * ratio].view(
                total_groups, ratio, self.num_kv_heads, dim
            )
            k_sel = kc_grp.index_select(0, grp_slots).view(
                bt, cand_raw, self.num_kv_heads, dim
            )
            v_sel = vc_grp.index_select(0, grp_slots).view(
                bt, cand_raw, self.num_kv_heads, dim
            )
            if key_cache.dtype == torch.float8_e4m3fn and getattr(self, "_kv_block_scales", None) is not None:
                pblk_flat = phys_blk.reshape(-1).clamp(0, self._kv_block_scales.shape[0] - 1).long()
                g_sc_full = self._kv_block_scales.index_select(0, pblk_flat)
                g_sc = g_sc_full[:, :4].view(bt, k_blk + 1, 1, 4)
                k_sc = g_sc[..., :2].to(dtype).expand(
                    bt, k_blk + 1, ratio, self.num_kv_heads
                ).reshape(bt, cand_raw, self.num_kv_heads, 1)
                v_sc = g_sc[..., 2:].to(dtype).expand(
                    bt, k_blk + 1, ratio, self.num_kv_heads
                ).reshape(bt, cand_raw, self.num_kv_heads, 1)
                k_sel = k_sel.to(dtype) * k_sc
                v_sel = v_sel.to(dtype) * v_sc
                if getattr(self, "_kv_tail_bf16", None) is not None and g_sc_full.shape[1] >= 5:
                    k_sel, v_sel = self._overlay_sparse_grp_bf16_tail(
                        k_sel, v_sel, g_sc_full, all_gids, bt, k_blk + 1, gpb, ratio, dim, dtype
                    )
            cand_valid = torch.cat([sel_valid, tail_valid], dim=-1)  # [B, ql, 2052]
            cand_width = cand_raw
        else:
            blk_col = torch.div(safe_gids, gpb, rounding_mode="floor").clamp(0, max_blocks - 1).long()
            phys_blk = bt_flat.gather(2, blk_col).to(torch.int32)  # [B, ql, k_blk]
            in_blk_tok = torch.remainder(safe_gids, gpb) * ratio   # [B, ql, k_blk]
            sel_slots = (
                (phys_blk * block_size + in_blk_tok).unsqueeze(-1) + r_offs.view(1, 1, 1, ratio)
            ).reshape(bsz, ql, sel_tokens)

            safe_tail_pos = torch.where(tail_valid, tail_pos, torch.zeros_like(tail_pos))
            tail_blk_col = torch.div(safe_tail_pos, block_size, rounding_mode="floor").clamp(
                0, max_blocks - 1
            ).long()
            tail_phys_blk = bt_flat.gather(2, tail_blk_col).to(torch.int32)
            tail_slots = tail_phys_blk * block_size + torch.remainder(safe_tail_pos, block_size)

            cand_slots = torch.cat([sel_slots, tail_slots], dim=-1)    # [B, ql, 2052]
            cand_valid = torch.cat([sel_valid, tail_valid], dim=-1)    # [B, ql, 2052]
            cand_width = cand_raw

            safe_slots = cand_slots.reshape(-1).clamp(0, total_slots - 1).long()
            k_sel = key_cache.index_select(0, safe_slots).view(
                bt, cand_width, self.num_kv_heads, dim
            )
            v_sel = value_cache.index_select(0, safe_slots).view(
                bt, cand_width, self.num_kv_heads, dim
            )
            if key_cache.dtype == torch.float8_e4m3fn and getattr(self, "_kv_block_scales", None) is not None:
                s_blks = torch.div(safe_slots, block_size, rounding_mode="floor").clamp(
                    0, self._kv_block_scales.shape[0] - 1
                )
                g_sc_full = self._kv_block_scales.index_select(0, s_blks)
                s_sc = g_sc_full[:, :4].view(bt, cand_width, 4)
                k_sel = k_sel.to(dtype) * s_sc[..., :2].to(dtype).unsqueeze(-1)
                v_sel = v_sel.to(dtype) * s_sc[..., 2:].to(dtype).unsqueeze(-1)
                kv_tail = getattr(self, "_kv_tail_bf16", None)
                if kv_tail is not None and g_sc_full.shape[1] >= 5:
                    ts_flat = g_sc_full.contiguous().view(torch.int32)[:, 4]
                    open_mask = (ts_flat > 0) & (ts_flat < kv_tail.shape[0])
                    if bool(open_mask.any().item()):
                        safe_ts = torch.where(open_mask, ts_flat, torch.zeros_like(ts_flat)).long()
                        s_offs = torch.remainder(safe_slots, block_size).clamp(0, kv_tail.shape[1] - 1)
                        tail_tidx = safe_ts * kv_tail.shape[1] + s_offs
                        flat_tail = kv_tail.view(
                            kv_tail.shape[0] * kv_tail.shape[1], 2, self.num_kv_heads, dim
                        )
                        t_sel = flat_tail.index_select(0, tail_tidx)
                        tk = t_sel[:, 0, :, :].view(bt, cand_width, self.num_kv_heads, dim).to(dtype)
                        tv = t_sel[:, 1, :, :].view(bt, cand_width, self.num_kv_heads, dim).to(dtype)
                        om = open_mask.view(bt, cand_width, 1, 1)
                        k_sel = torch.where(om, tk, k_sel)
                        v_sel = torch.where(om, tv, v_sel)

        # Ensure every row has at least slot 0 unmasked to avoid softmax NaN on pad rows.
        any_valid = cand_valid.any(dim=-1, keepdim=True)
        first_col = torch.arange(cand_width, device=device).view(1, 1, cand_width) == 0
        cand_valid = cand_valid | (~any_valid & first_col)

        attn_bias = torch.where(
            cand_valid.reshape(bt, 1, 1, cand_width),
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
    def _sparse_gqa_prefill_regime1(
        self,
        q: torch.Tensor,
        selected_gids: torch.Tensor,
        visible_groups: torch.Tensor,
        logical_pos: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        qsa_block_table: torch.Tensor,
        block_size: int,
        max_vis_grp_cpu: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Regime 1 exact sparse-masked FusedSDPA when active context <= 16K (128 blocks)."""
        bsz, seq_len, _, dim = q.shape
        device = q.device
        ratio = self.indexer.compress_ratio
        if (block_size % ratio) != 0 or bsz > 4 or seq_len < 128:
            return None
        gpb = block_size // ratio
        max_blocks = qsa_block_table.shape[1]
        if max_vis_grp_cpu is not None and max_vis_grp_cpu.device.type == "cpu":
            # qsa_max_vis_grp_cpu stores cdiv(max_seq_len, 4), which already includes any open-tail group.
            max_ref_grp = int(max_vis_grp_cpu.item())
            active_blocks = min(max_blocks, max(1, (max_ref_grp + gpb - 1) // gpb))
        else:
            active_blocks = max_blocks
        if active_blocks > 128:
            return None

        if active_blocks <= 32:
            n_blks_bucket = 32
        elif active_blocks <= 64:
            n_blks_bucket = 64
        else:
            n_blks_bucket = 128

        # Choose q_tile dividing seq_len so bsz * q_tile <= 2048 (bias scratch <= 64 MiB).
        max_qt = max(128, 2048 // bsz)
        if seq_len <= max_qt:
            q_tile = seq_len
        else:
            q_tile = 0
            cand = max_qt
            while cand >= 128:
                if (seq_len % cand) == 0:
                    q_tile = cand
                    break
                cand //= 2
            if q_tile == 0:
                return None

        if max_blocks >= n_blks_bucket:
            blk_slice = qsa_block_table[:, :n_blks_bucket]
        else:
            pad_cols = n_blks_bucket - max_blocks
            blk_slice = torch.cat(
                [qsa_block_table, torch.zeros((bsz, pad_cols), dtype=qsa_block_table.dtype, device=device)],
                dim=1,
            )

        use_compile = self._allow_tile_compile and device.type == "hpu"
        use_fp8 = _qsa_prefill_fp8_enabled() and device.type == "hpu" and q.dtype == torch.bfloat16
        fn = (
            _get_compiled_qsa_regime1_fn(bsz, seq_len, n_blks_bucket, q_tile, use_fp8=use_fp8)
            if use_compile
            else _qsa_regime1_sparse_fsdpa
        )
        return fn(
            q,
            selected_gids,
            visible_groups,
            logical_pos,
            blk_slice,
            key_cache,
            value_cache,
            block_size,
            ratio,
            self.num_kv_heads,
            dim,
            self.scaling,
            q_tile,
            self._fsdpa,
            use_fp8,
        )

    @torch._dynamo.disable
    def _sparse_gqa_prefill_tilemax(
        self,
        q: torch.Tensor,                # [B, L, H, D]
        tile_gids: torch.Tensor,        # [B, n_tiles, m_sel] int32
        logical_pos: torch.Tensor,      # [B, L] int32
        key_cache: torch.Tensor,        # [total_slots, H_kv, D]
        value_cache: torch.Tensor,      # [total_slots, H_kv, D]
        qsa_block_table: torch.Tensor,  # [B, max_blocks] int32
        block_size: int,
        max_vis_grp_cpu: torch.Tensor | None = None,
        fp8_kv_bundle: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None,
    ) -> torch.Tensor:
        """Execute pooled tile-max sparse GQA over shared ``[B, n_tiles, m_sel]`` block lists."""
        bsz, seq_len, n_heads, dim = q.shape
        n_tiles = tile_gids.shape[1]
        m_sel = tile_gids.shape[2]
        q_tile = seq_len // n_tiles
        device = q.device
        ratio = self.indexer.compress_ratio
        gpb = block_size // ratio
        max_blocks = qsa_block_table.shape[1]
        total_tiles = bsz * n_tiles
        use_compile = self._allow_tile_compile and device.type == "hpu"
        use_fp8_kv = fp8_kv_bundle is not None

        sel_2d = tile_gids.reshape(total_tiles, m_sel)
        sel_safe = sel_2d.clamp_min(0)
        if use_fp8_kv:
            assert fp8_kv_bundle is not None
            kc_grp, vc_grp, d_scale_k, d_scale_v, kv_blks_bucket = fp8_kv_bundle
            if kv_blks_bucket < 0:
                shadow_grps = kc_grp.shape[0]
                if use_compile:
                    resolve_fn = _get_compiled_qsa_resolve_slots_fn(
                        bsz, n_tiles, m_sel, max_blocks, gpb, shadow_grps
                    )
                    u_slots = resolve_fn(sel_safe, qsa_block_table)
                else:
                    u_slots = _qsa_resolve_bt_slots(
                        sel_safe, qsa_block_table, bsz, n_tiles, max_blocks, gpb, shadow_grps
                    )
                fsdpa_kv_key = kv_blks_bucket
            else:
                if max_vis_grp_cpu is not None and max_vis_grp_cpu.device.type == "cpu":
                    active_blks = min(max_blocks, max(1, (int(max_vis_grp_cpu.item()) + gpb - 1) // gpb))
                else:
                    active_blks = max_blocks
                g_per_b = kv_blks_bucket * gpb
                active_grps_cap = max(1, active_blks * gpb)
                b_tile_offs = (
                    torch.arange(bsz, device=device, dtype=torch.int32) * g_per_b
                ).unsqueeze(1).expand(bsz, n_tiles).reshape(total_tiles, 1)
                u_slots = b_tile_offs + sel_safe.clamp(0, active_grps_cap - 1)
                fsdpa_kv_key = bsz * kv_blks_bucket
        else:
            total_groups = key_cache.shape[0] // ratio
            if use_compile:
                resolve_fn = _get_compiled_qsa_resolve_slots_fn(
                    bsz, n_tiles, m_sel, max_blocks, gpb, total_groups
                )
                u_slots = resolve_fn(sel_safe, qsa_block_table)
            else:
                u_slots = _qsa_resolve_bt_slots(
                    sel_safe, qsa_block_table, bsz, n_tiles, max_blocks, gpb, total_groups
                )
            kc_grp = key_cache[: total_groups * ratio].view(total_groups, ratio, self.num_kv_heads, dim)
            vc_grp = value_cache[: total_groups * ratio].view(total_groups, ratio, self.num_kv_heads, dim)
            d_scale_k = d_scale_v = None
            fsdpa_kv_key = 0

        q_tiled = q.reshape(total_tiles, q_tile, n_heads, dim)
        pos_2d = logical_pos.reshape(total_tiles, q_tile).to(torch.int32)
        macro_m = min(total_tiles, max(1, 8192 // q_tile))
        attn_fn = (
            _get_compiled_qsa_tilemax_fsdpa_fn(
                q_tile, m_sel, macro_m, use_fp8=use_fp8_kv, kv_bucket_blks=fsdpa_kv_key
            )
            if use_compile
            else _qsa_tilemax_fsdpa_macro
        )
        outs: list[torch.Tensor] = []
        for s in range(0, total_tiles, macro_m):
            e = min(s + macro_m, total_tiles)
            fn = attn_fn if (e - s == macro_m) else _qsa_tilemax_fsdpa_macro
            outs.append(
                fn(
                    q_tiled[s:e],
                    u_slots[s:e],
                    sel_2d[s:e],
                    pos_2d[s:e],
                    kc_grp,
                    vc_grp,
                    ratio,
                    self.num_kv_heads,
                    dim,
                    self.scaling,
                    self._fsdpa,
                    d_scale_k,
                    d_scale_v,
                )
            )
        out_tiled = torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]
        return out_tiled.reshape(bsz, seq_len, n_heads, dim)

    @torch._dynamo.disable
    def _sparse_gqa_prefill_tile_union(
        self,
        q: torch.Tensor,
        selected_gids: torch.Tensor,
        visible_groups: torch.Tensor,
        logical_pos: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        qsa_block_table: torch.Tensor,
        block_size: int,
        max_vis_grp_cpu: torch.Tensor | None = None,
        fp8_kv_bundle: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None,
    ) -> torch.Tensor | None:
        """Two-tier adaptive exact Tile-Union MME sparse GQA for QSA prefill (16K-1M ctx).

        - Up to 64K ctx (``active_blks <= 512``): tries ``t_q=32`` (``u_cap`` up to 5120);
          falls back to ``t_q=16`` if >25% of tiles exceed ``u_cap``.
        - Beyond 64K up to 1M ctx (``512 < active_blks <= 8192``): jumps directly to
          ``t_q=16`` with native head-shared GQA ``FusedSDPA`` (``16*8=128`` full MME tile
          internally without 16x ``attn_bias`` HBM expansion, reducing 128K-262K QSA from
          ~507 ms/10L down to ~250-355 ms/10L).
        - Any residual overflowing tiles (``|U| > u_cap``) are repaired via exact
          batched compiled ``_qsa_sparse_tile_static``.
        """
        bsz, seq_len, n_heads, dim = q.shape
        device = q.device
        ratio = self.indexer.compress_ratio
        total_slots = key_cache.shape[0]
        total_groups = total_slots // ratio
        if (block_size % ratio) != 0 or total_groups <= 0:
            return None

        gpb = block_size // ratio
        max_blocks = qsa_block_table.shape[1]
        if max_vis_grp_cpu is not None and max_vis_grp_cpu.device.type == "cpu":
            active_blks = min(max_blocks, max(1, (int(max_vis_grp_cpu.item()) + gpb - 1) // gpb))
        else:
            active_blks = max_blocks

        max_dedup_blocks = int(os.environ.get("VLLM_QWEN4_QSA_DEDUP_MAX_BLOCKS", "8192"))
        if max_dedup_blocks > 0 and active_blks > max_dedup_blocks:
            return None

        use_compile = self._allow_tile_compile and device.type == "hpu"
        use_fp8_kv = fp8_kv_bundle is not None and device.type == "hpu" and q.dtype == torch.bfloat16
        use_tpc_pack = (
            qtpc.available
            and device.type == "hpu"
            and os.environ.get("VLLM_QWEN4_TPC_TILE_UNION_PACK", "1") != "0"
        )
        raw_tq_env = os.environ.get("VLLM_QWEN4_QSA_DEDUP_TQ", "auto").strip().lower()
        if raw_tq_env not in ("", "auto", "0"):
            cand_tqs = [int(raw_tq_env)]
        elif active_blks <= 512:
            cand_tqs = [32, 16]
        else:
            cand_tqs = [16, 8]

        chosen_tq = 0
        u_cap = 0
        s_val = s_idx = valid_s = uid_s = s_packed = None
        n_uniq_list: list[int] = []
        best_ovf_cnt = 0
        best_overall_est = 1e9
        repair_base_ms = 31.5 if use_fp8_kv else 51.0

        for cand_tq in cand_tqs:
            if cand_tq < 8 or seq_len < cand_tq or (seq_len % cand_tq) != 0:
                continue
            tiles_per_b_c = seq_len // cand_tq
            n_tiles_c = bsz * tiles_per_b_c
            if use_tpc_pack and cand_tq <= 32:
                sort_pack_fn = (
                    _get_compiled_qsa_sort_packed_fn(cand_tq, n_tiles_c)
                    if use_compile
                    else _qsa_tile_sort_packed
                )
                sp_c, nu_c = sort_pack_fn(
                    selected_gids.reshape(n_tiles_c, cand_tq, selected_gids.shape[-1]),
                    visible_groups.reshape(n_tiles_c, cand_tq),
                    logical_pos.reshape(n_tiles_c, cand_tq),
                    ratio,
                )
                sv_c = si_c = vs_c = us_c = None
            else:
                sort_fn = (
                    _get_compiled_qsa_sort_fn(cand_tq, n_tiles_c)
                    if use_compile
                    else _qsa_tile_sort_and_rank
                )
                sv_c, si_c, vs_c, us_c, nu_c = sort_fn(
                    selected_gids.reshape(n_tiles_c, cand_tq, selected_gids.shape[-1]),
                    visible_groups.reshape(n_tiles_c, cand_tq),
                    logical_pos.reshape(n_tiles_c, cand_tq),
                    ratio,
                )
                sp_c = None
            nu_list_c = nu_c.to("cpu").tolist()
            if not nu_list_c:
                continue

            if use_fp8_kv:
                if cand_tq >= 32:
                    cap_costs = (
                        (1024, 7.5),
                        (1536, 9.0),
                        (2048, 10.5),
                        (3072, 14.5),
                        (4096, 18.5),
                        (5120, 24.0),
                    )
                    max_est_ms = 22.0 if len(cand_tqs) > 1 else 28.0
                    fast_accept_ms = max_est_ms
                    max_ovf_num, max_ovf_den = 1, 4
                elif cand_tq >= 16:
                    # Calibrated to Gaudi2 W3.1 macro_m=128 (u_cap<=3584) / macro_m=64 (u_cap=4096).
                    cap_costs = (
                        (1536, 9.5),
                        (2048, 12.1),
                        (2560, 15.8),
                        (3072, 20.1),
                        (3584, 23.0),
                        (4096, 29.8),
                    )
                    max_est_ms = 32.0
                    fast_accept_ms = 26.5
                    max_ovf_num, max_ovf_den = 1, 3
                else:
                    cap_costs = (
                        (1536, 15.5),
                        (2048, 19.5),
                        (2560, 23.3),
                        (3072, 28.5),
                    )
                    max_est_ms = 32.0
                    fast_accept_ms = 32.0
                    max_ovf_num, max_ovf_den = 1, 3
            elif cand_tq >= 32:
                cap_costs = (
                    (1024, 15.2),
                    (1536, 18.4),
                    (2048, 22.0),
                    (3072, 24.5),
                    (4096, 27.5),
                    (5120, 36.5),
                )
                max_est_ms = 36.5 if len(cand_tqs) > 1 else 46.5
                fast_accept_ms = max_est_ms
                max_ovf_num, max_ovf_den = 1, 4
            elif cand_tq >= 16:
                cap_costs = (
                    (1536, 18.0),
                    (2048, 26.0),
                    (2560, 27.5),
                    (3072, 33.5),
                    (3584, 38.0),
                    (4096, 46.5),
                )
                max_est_ms = 47.5
                fast_accept_ms = 40.0
                max_ovf_num, max_ovf_den = 1, 3
            else:
                cap_costs = (
                    (1536, 28.0),
                    (2048, 36.0),
                    (2560, 44.0),
                )
                max_est_ms = 47.5
                fast_accept_ms = 47.5
                max_ovf_num, max_ovf_den = 1, 3

            best_cap_c = cap_costs[-1][0]
            best_est_c = 1e9
            best_ovf_c = n_tiles_c
            for cand_cap, base_ms in cap_costs:
                ovf_cnt = sum(1 for c in nu_list_c if c > cand_cap)
                est_ms = base_ms + repair_base_ms * (ovf_cnt / n_tiles_c) + (1.6 if ovf_cnt > 0 else 0.0)
                if est_ms < best_est_c:
                    best_est_c = est_ms
                    best_cap_c = cand_cap
                    best_ovf_c = ovf_cnt

            if (
                best_est_c <= max_est_ms
                and best_ovf_c * max_ovf_den <= n_tiles_c * max_ovf_num
                and best_est_c < best_overall_est
            ):
                best_overall_est = best_est_c
                chosen_tq = cand_tq
                u_cap = best_cap_c
                s_val, s_idx, valid_s, uid_s, s_packed = sv_c, si_c, vs_c, us_c, sp_c
                n_uniq_list = nu_list_c
                best_ovf_cnt = best_ovf_c
                if best_est_c <= fast_accept_ms:
                    break

        if chosen_tq == 0 or (s_packed is None and (s_val is None or s_idx is None or valid_s is None or uid_s is None)):
            return None

        t_q = chosen_tq
        tiles_per_b = seq_len // t_q
        n_tiles = bsz * tiles_per_b
        pos_tiled = logical_pos.reshape(n_tiles, t_q)
        ovf_tiles = (
            [idx for idx, cnt in enumerate(n_uniq_list) if cnt > u_cap]
            if best_ovf_cnt > 0
            else []
        )

        if s_packed is not None:
            u_gids, u_mask_u8 = qtpc.qsa_tile_union_pack(s_packed.contiguous(), t_q, u_cap)
            u_mask = u_mask_u8.view(torch.bool)
        else:
            k_all = selected_gids.shape[-1] + 1
            scatter_fn = (
                _get_compiled_qsa_scatter_fn(t_q, u_cap, n_tiles)
                if use_compile
                else _qsa_scatter_tile_union
            )
            u_gids, u_mask = scatter_fn(s_val, s_idx, valid_s, uid_s, t_q, k_all, u_cap)

        # Resolve KV group slots via compiled bitshift gather (8.5x faster than eager 2D gather;
        # zero recompiles across ctx widths because max_blocks & shadow_grps are fixed).
        if use_fp8_kv:
            assert fp8_kv_bundle is not None
            kc_grp, vc_grp, d_scale_k, d_scale_v, kv_blks_bucket = fp8_kv_bundle
            if kv_blks_bucket < 0:
                # Direct physical/shadow-block-indexed FP8 shadow (fixed shape across 16K..512K!).
                shadow_grps = kc_grp.shape[0]
                if use_compile:
                    resolve_fn = _get_compiled_qsa_resolve_slots_fn(
                        bsz, tiles_per_b, u_cap, max_blocks, gpb, shadow_grps
                    )
                    u_slots = resolve_fn(u_gids, qsa_block_table)
                else:
                    u_slots = _qsa_resolve_bt_slots(
                        u_gids, qsa_block_table, bsz, tiles_per_b, max_blocks, gpb, shadow_grps
                    )
                fsdpa_kv_key = kv_blks_bucket
            else:
                u_g_safe = torch.where(u_gids < _QSA_DEDUP_SENTINEL, u_gids, torch.zeros_like(u_gids))
                g_per_b = kv_blks_bucket * gpb
                active_grps_cap = max(1, active_blks * gpb)
                b_tile_offs = (
                    torch.arange(bsz, device=device, dtype=torch.int32) * g_per_b
                ).unsqueeze(1).expand(bsz, tiles_per_b).reshape(n_tiles, 1)
                u_slots = b_tile_offs + u_g_safe.clamp(0, active_grps_cap - 1)
                fsdpa_kv_key = bsz * kv_blks_bucket
        else:
            if use_compile:
                resolve_fn = _get_compiled_qsa_resolve_slots_fn(
                    bsz, tiles_per_b, u_cap, max_blocks, gpb, total_groups
                )
                u_slots = resolve_fn(u_gids, qsa_block_table)
            else:
                u_slots = _qsa_resolve_bt_slots(
                    u_gids, qsa_block_table, bsz, tiles_per_b, max_blocks, gpb, total_groups
                )
            kc_grp = key_cache[: total_groups * ratio].view(total_groups, ratio, self.num_kv_heads, dim)
            vc_grp = value_cache[: total_groups * ratio].view(total_groups, ratio, self.num_kv_heads, dim)
            d_scale_k = d_scale_v = None
            kv_blks_bucket = 0
            fsdpa_kv_key = 0
        q_tiled = q.reshape(n_tiles, t_q, n_heads, dim)

        # Macro-batch tiles to bound KV + bias scratch while saturating MME.
        # W3.1: on Gaudi2 FP8, M=128 cuts bias+FSDPA overhead ~40-50ms/10L up to u_cap=3584,
        # while M=64 avoids scratch spilling at u_cap=4096 (measured 298ms vs 409ms at M=128).
        macro_m_opt = use_fp8_kv and (os.environ.get("VLLM_QWEN4_QSA_MACRO_M_OPT", "1") != "0")
        if macro_m_opt and t_q <= 8:
            macro_m = min(n_tiles, 128 if u_cap <= 3072 else 64)
        elif macro_m_opt and t_q <= 16:
            macro_m = min(n_tiles, 128 if u_cap <= 3584 else 64)
        elif t_q <= 8:
            macro_m = min(n_tiles, 128 if u_cap <= 2048 else 64)
        elif t_q <= 16:
            macro_m = min(n_tiles, 64 if u_cap <= 2560 else 32)
        elif u_cap <= 1536:
            macro_m = min(n_tiles, 64)
        elif u_cap <= 3072:
            macro_m = min(n_tiles, 32)
        else:
            macro_m = min(n_tiles, 16)
        raw_macro_fn = _qsa_tile_union_fsdpa_macro
        attn_fn = (
            _get_compiled_qsa_fsdpa_fn(
                t_q, u_cap, macro_m, use_fp8=use_fp8_kv, kv_bucket_blks=fsdpa_kv_key
            )
            if use_compile
            else _qsa_tile_union_fsdpa_macro
        )
        out_chunks: list[torch.Tensor] = []
        for s in range(0, n_tiles, macro_m):
            e = min(s + macro_m, n_tiles)
            fn = attn_fn if (e - s == macro_m) else raw_macro_fn
            out_chunks.append(
                fn(
                    q_tiled[s:e],
                    u_slots[s:e],
                    u_gids[s:e],
                    u_mask[s:e],
                    pos_tiled[s:e],
                    kc_grp,
                    vc_grp,
                    ratio,
                    self.num_kv_heads,
                    dim,
                    self.scaling,
                    self._fsdpa,
                    d_scale_k,
                    d_scale_v,
                )
            )
        out_tiled = torch.cat(out_chunks, dim=0) if len(out_chunks) > 1 else out_chunks[0]

        if ovf_tiles:
            # Batched compiled exact repair for overflowing tiles (|U| > u_cap):
            # packs all overflowing tiles per batch row into q_tile=256 chunks and reuses
            # the shared compiled sparse tile (40x faster than per-tile eager calls!).
            out_tiled = out_tiled.clone()
            r_offs = torch.arange(ratio, device=device, dtype=torch.int32)
            tail_offs = torch.arange(ratio, device=device, dtype=torch.int32)
            rep_q_tile = 256
            rep_key_blks = kv_blks_bucket if use_fp8_kv else max_blocks
            rep_fn = (
                _get_compiled_qsa_sparse_tile_fn(
                    1, rep_q_tile, rep_key_blks, is_repair=True, use_fp8=use_fp8_kv
                )
                if use_compile
                else _qsa_sparse_tile_static
            )
            ovf_by_b: dict[int, list[int]] = {}
            for ti in ovf_tiles:
                ovf_by_b.setdefault(ti // tiles_per_b, []).append(ti)
            gids_all_t = selected_gids.reshape(n_tiles, t_q, -1)
            vis_all_t = visible_groups.reshape(n_tiles, t_q)
            pos_all_t = logical_pos.reshape(n_tiles, t_q)
            for b_i, tis in ovf_by_b.items():
                idx_t = torch.tensor(tis, dtype=torch.long, device=device)
                n_o = len(tis)
                n_toks = n_o * t_q
                q_o = q_tiled.index_select(0, idx_t).reshape(1, n_toks, n_heads, dim)
                g_o = gids_all_t.index_select(0, idx_t).reshape(1, n_toks, -1)
                v_o = vis_all_t.index_select(0, idx_t).reshape(1, n_toks)
                p_o = pos_all_t.index_select(0, idx_t).reshape(1, n_toks)
                bt_b = qsa_block_table[b_i : b_i + 1].contiguous()
                if use_fp8_kv and kv_blks_bucket > 0:
                    g_per_b = kv_blks_bucket * gpb
                    kc_rep = kc_grp[b_i * g_per_b : (b_i + 1) * g_per_b]
                    vc_rep = vc_grp[b_i * g_per_b : (b_i + 1) * g_per_b]
                elif use_fp8_kv and kv_blks_bucket < 0:
                    kc_rep = kc_grp
                    vc_rep = vc_grp
                else:
                    kc_rep = key_cache
                    vc_rep = value_cache
                pad_n = (rep_q_tile - (n_toks % rep_q_tile)) % rep_q_tile
                if pad_n > 0:
                    q_o = F.pad(q_o, (0, 0, 0, 0, 0, pad_n))
                    g_o = F.pad(g_o, (0, 0, 0, pad_n))
                    v_o = F.pad(v_o, (0, pad_n))
                    p_o = F.pad(p_o, (0, pad_n), value=-1)
                n_rep = (n_toks + pad_n) // rep_q_tile
                # Reshape into fixed-stride [n_rep, 1, rep_q_tile, ...] views so varying
                # n_rep across layers never changes input strides or triggers Dynamo recompiles.
                q_chunks = q_o.reshape(n_rep, 1, rep_q_tile, n_heads, dim)
                g_chunks = g_o.reshape(n_rep, 1, rep_q_tile, -1)
                v_chunks = v_o.reshape(n_rep, 1, rep_q_tile)
                p_chunks = p_o.reshape(n_rep, 1, rep_q_tile)
                rep_parts: list[torch.Tensor] = []
                for ci in range(n_rep):
                    rep_parts.append(
                        rep_fn(
                            q_chunks[ci],
                            g_chunks[ci],
                            v_chunks[ci],
                            p_chunks[ci],
                            kc_rep,
                            vc_rep,
                            bt_b,
                            block_size,
                            ratio,
                            self.num_kv_heads,
                            self.scaling,
                            self._fsdpa,
                            r_offs,
                            tail_offs,
                            d_scale_k,
                            d_scale_v,
                            kv_blks_bucket,
                        )
                    )
                rep_full = torch.cat(rep_parts, dim=1) if len(rep_parts) > 1 else rep_parts[0]
                rep_valid = rep_full[0, :n_toks].view(n_o, t_q, n_heads, dim)
                out_tiled.index_copy_(0, idx_t, rep_valid)

        return out_tiled.reshape(bsz, seq_len, n_heads, dim)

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
        max_vis_grp_cpu: torch.Tensor | None = None,
        max_phys_blk_cpu: torch.Tensor | None = None,
        shadow_block_table: torch.Tensor | None = None,
        shadow_valid_cpu: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Tiled long-prefill loop outside Dynamo so long sequences compile ONE tile once."""
        bsz, seq_len, _, _ = q.shape
        device = q.device
        if os.environ.get("VLLM_QWEN4_DISABLE_QSA_REGIME1", "0") != "1":
            r1_out = self._sparse_gqa_prefill_regime1(
                q=q,
                selected_gids=selected_gids,
                visible_groups=visible_groups,
                logical_pos=logical_pos,
                key_cache=key_cache,
                value_cache=value_cache,
                qsa_block_table=qsa_block_table,
                block_size=block_size,
                max_vis_grp_cpu=max_vis_grp_cpu,
            )
            if r1_out is not None:
                return r1_out
        ratio = self.indexer.compress_ratio
        max_blocks = qsa_block_table.shape[1]
        # Small tail chunks (e.g. seq_len=128 or 512 from prompts barely crossing
        # an 8K boundary) bypass full-history FP8 KV quantization and Tile-Union
        # dedup, routing instead to ONE shared BF16 per-token sparse tile graph
        # (q_tile=128, max_blocks=constant across 16K..1M -> zero cold compiles).
        dedup_min_seq = int(os.environ.get("VLLM_QWEN4_QSA_DEDUP_MIN_SEQ", "1024"))
        small_tail_bypass = dedup_min_seq > 0 and seq_len < dedup_min_seq
        fp8_kv_bundle = None
        active_kv_bt = qsa_block_table
        if (
            not small_tail_bypass
            and _qsa_prefill_fp8_enabled()
            and device.type == "hpu"
            and q.dtype == torch.bfloat16
            and seq_len >= 64
        ):
            gpb = block_size // ratio
            if max_vis_grp_cpu is not None and max_vis_grp_cpu.device.type == "cpu":
                active_blks = min(max_blocks, max(1, (int(max_vis_grp_cpu.item()) + gpb - 1) // gpb))
            else:
                active_blks = max_blocks

            # W3.2 fast path: reuse incremental paged FP8 KV shadow directly (0 quant cost,
            # fixed shape -> zero kv_bucket_blks recompiles across 16K..512K!) whenever all
            # active blocks are mapped in the virtual shadow pool (or < shadow_blks in unit tests).
            sh_k = getattr(self, "_fp8_kv_shadow_k", None)
            sh_v = getattr(self, "_fp8_kv_shadow_v", None)
            sh_blks = int(getattr(self, "_fp8_kv_shadow_blks", 0))
            sh_sk = getattr(self, "_fp8_d_scale_k", None)
            sh_sv = getattr(self, "_fp8_d_scale_v", None)
            if (
                sh_k is not None
                and sh_v is not None
                and sh_sk is not None
                and sh_sv is not None
                and sh_blks > 0
                and (block_size % ratio) == 0
                and os.environ.get("VLLM_QWEN4_FP8_KV_SHADOW", "1") != "0"
            ):
                if shadow_valid_cpu is not None and shadow_block_table is not None:
                    use_sh = int(shadow_valid_cpu.item()) != 0
                    sh_bt = shadow_block_table
                else:
                    if max_phys_blk_cpu is not None and max_phys_blk_cpu.device.type == "cpu":
                        max_phys_blk = int(max_phys_blk_cpu.item())
                    else:
                        max_phys_blk = int(qsa_block_table[:, :active_blks].max().item())
                    use_sh = max_phys_blk < sh_blks
                    sh_bt = qsa_block_table
                if use_sh:
                    sh_grps = sh_blks * gpb
                    fp8_kv_bundle = (
                        sh_k[: sh_grps * ratio].view(sh_grps, ratio, self.num_kv_heads, q.shape[-1]),
                        sh_v[: sh_grps * ratio].view(sh_grps, ratio, self.num_kv_heads, q.shape[-1]),
                        sh_sk,
                        sh_sv,
                        -sh_blks,
                    )
                    active_kv_bt = sh_bt

            if fp8_kv_bundle is None:
                fp8_kv_bundle = _quant_active_kv_to_fp8_bucket(
                    key_cache=key_cache,
                    value_cache=value_cache,
                    qsa_block_table=qsa_block_table,
                    active_blks=active_blks,
                    block_size=block_size,
                    ratio=ratio,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=q.shape[-1],
                    allow_compile=bool(getattr(self, "_allow_tile_compile", True)),
                )

        if (
            selected_gids.shape[1] != seq_len
            and selected_gids.shape[1] > 0
            and (seq_len % selected_gids.shape[1]) == 0
        ):
            return self._sparse_gqa_prefill_tilemax(
                q=q,
                tile_gids=selected_gids,
                logical_pos=logical_pos,
                key_cache=key_cache,
                value_cache=value_cache,
                qsa_block_table=active_kv_bt,
                block_size=block_size,
                max_vis_grp_cpu=max_vis_grp_cpu,
                fp8_kv_bundle=fp8_kv_bundle,
            )

        if (
            not small_tail_bypass
            and os.environ.get("VLLM_QWEN4_DISABLE_QSA_DEDUP", "0") != "1"
            and seq_len >= 16
        ):
            dedup_out = self._sparse_gqa_prefill_tile_union(
                q=q,
                selected_gids=selected_gids,
                visible_groups=visible_groups,
                logical_pos=logical_pos,
                key_cache=key_cache,
                value_cache=value_cache,
                qsa_block_table=active_kv_bt,
                block_size=block_size,
                max_vis_grp_cpu=max_vis_grp_cpu,
                fp8_kv_bundle=fp8_kv_bundle,
            )
            if dedup_out is not None:
                return dedup_out

        r_offs = torch.arange(ratio, device=device, dtype=torch.int32)
        tail_offs = torch.arange(ratio, device=device, dtype=torch.int32)
        if bsz == 1 and small_tail_bypass and seq_len <= 512:
            q_tile = min(seq_len, 128)
        else:
            q_tile = min(seq_len, 256 if bsz == 1 else 64)
        use_fp8_fb = fp8_kv_bundle is not None
        if use_fp8_fb:
            assert fp8_kv_bundle is not None
            kc_fb, vc_fb, d_scale_k, d_scale_v, kv_blks_bucket = fp8_kv_bundle
            fb_key_blks = kv_blks_bucket
        else:
            kc_fb, vc_fb = key_cache, value_cache
            d_scale_k = d_scale_v = None
            kv_blks_bucket = 0
            fb_key_blks = max_blocks

        compiled_tile_fn = (
            _get_compiled_qsa_sparse_tile_fn(bsz, q_tile, fb_key_blks, use_fp8=use_fp8_fb)
            if (self._allow_tile_compile and device.type == "hpu" and seq_len >= q_tile)
            else None
        )

        out_chunks: list[torch.Tensor] = []
        for q_start in range(0, seq_len, q_tile):
            q_end = min(q_start + q_tile, seq_len)
            ql = q_end - q_start
            fn = compiled_tile_fn if (compiled_tile_fn is not None and ql == q_tile) else _qsa_sparse_tile_static
            out_chunks.append(
                fn(
                    q[:, q_start:q_end],
                    selected_gids[:, q_start:q_end],
                    visible_groups[:, q_start:q_end],
                    logical_pos[:, q_start:q_end],
                    kc_fb,
                    vc_fb,
                    active_kv_bt,
                    block_size,
                    ratio,
                    self.num_kv_heads,
                    self.scaling,
                    self._fsdpa,
                    r_offs,
                    tail_offs,
                    d_scale_k,
                    d_scale_v,
                    kv_blks_bucket,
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
        max_vis_grp_cpu: torch.Tensor | None = None,
        max_phys_blk_cpu: torch.Tensor | None = None,
        shadow_block_table: torch.Tensor | None = None,
        shadow_valid_cpu: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact QSA sparse attention over Top-512 groups + open-group causal tail."""
        seq_len = q.shape[1]
        if seq_len <= 8 or (
            key_cache.dtype == torch.float8_e4m3fn
            and getattr(self, "_kv_block_scales", None) is not None
        ):
            device = q.device
            ratio = self.indexer.compress_ratio
            r_offs = torch.arange(ratio, device=device, dtype=torch.int32)
            tail_offs = torch.arange(ratio, device=device, dtype=torch.int32)
            if seq_len <= 8:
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
            q_tile = 256 if q.shape[0] == 1 else 64
            chunks: list[torch.Tensor] = []
            for qs in range(0, seq_len, q_tile):
                qe = min(seq_len, qs + q_tile)
                g_sub = (
                    selected_gids[:, qs:qe]
                    if selected_gids.shape[1] == seq_len
                    else selected_gids
                )
                chunks.append(
                    self._sparse_gqa_tile(
                        q[:, qs:qe],
                        g_sub,
                        visible_groups[:, qs:qe],
                        logical_pos[:, qs:qe],
                        key_cache,
                        value_cache,
                        qsa_block_table,
                        block_size,
                        r_offs,
                        tail_offs,
                    )
                )
            return torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]
        return self._sparse_gqa_prefill_loop(
            q,
            selected_gids,
            visible_groups,
            logical_pos,
            key_cache,
            value_cache,
            qsa_block_table,
            block_size,
            max_vis_grp_cpu=max_vis_grp_cpu,
            max_phys_blk_cpu=max_phys_blk_cpu,
            shadow_block_table=shadow_block_table,
            shadow_valid_cpu=shadow_valid_cpu,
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

        prefill_fp8_w = getattr(self, "_prefill_fp8_qkv_w", None)
        prefill_fp8_s = getattr(self, "_prefill_fp8_qkv_s", None)
        if (
            num_tokens >= 1024
            and prefill_fp8_w is not None
            and prefill_fp8_s is not None
            and x2d.device.type == "hpu"
            and not hasattr(self.qkv_proj, "lora_a_stacked")
        ):
            x_s = ((x2d.abs().max() + 1e-8) * (1.0 / 224.0)).float().reshape(1)
            x_f8 = torch.ops.hpu.cast_to_fp8_v2(
                x2d, 1.0 / x_s, False, False, torch.float8_e4m3fn
            )[0]
            qkv = torch.ops.hpu.fp8_gemm_v2(
                A=x_f8,
                trans_A=False,
                B=prefill_fp8_w,
                trans_B=True,
                D=None,
                out_dtype=x2d.dtype,
                A_scale_inv=x_s,
                B_scale_inv=prefill_fp8_s,
                bias=None,
                accumulate=False,
            )
        else:
            qkv, _ = self.qkv_proj(x2d)
        rope_cs128 = (
            qsa_step_meta[8]
            if (qsa_step_meta is not None and len(qsa_step_meta) >= 9)
            else None
        )
        max_vis_grp_cpu = (
            qsa_step_meta[9]
            if (qsa_step_meta is not None and len(qsa_step_meta) >= 10)
            else None
        )
        max_phys_blk_cpu = (
            qsa_step_meta[10]
            if (qsa_step_meta is not None and len(qsa_step_meta) >= 11)
            else None
        )
        shadow_block_table = (
            qsa_step_meta[11]
            if (qsa_step_meta is not None and len(qsa_step_meta) >= 12)
            else None
        )
        shadow_slot_mapping = (
            qsa_step_meta[12]
            if (qsa_step_meta is not None and len(qsa_step_meta) >= 13)
            else None
        )
        shadow_valid_cpu = (
            qsa_step_meta[13]
            if (qsa_step_meta is not None and len(qsa_step_meta) >= 14)
            else None
        )
        if (
            qtpc.available
            and qkv.device.type == "hpu"
            and qkv.dtype == torch.bfloat16
            and self.head_dim == 256
            and int(self.rotary_emb.rotary_dim) == 64
        ):
            cs128 = (
                rope_cs128
                if rope_cs128 is not None
                else compute_qwen4_rope_cs128(self.rotary_emb, positions, num_tokens)
            )
            q, k, gate = qtpc.qk_norm_rope(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                cs128,
                self.num_heads,
                self.num_kv_heads,
                1,
                self.q_norm.variance_epsilon,
            )
            v = qkv[:, self.q_size * 2 + self.kv_size :].view(
                num_tokens, self.num_kv_heads, self.head_dim
            )
        else:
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
            ) = qsa_step_meta[:8]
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
                fp8_key_cache=getattr(self, "_fp8_kv_shadow_k", None),
                fp8_value_cache=getattr(self, "_fp8_kv_shadow_v", None),
                fp8_d_scale_k=getattr(self, "_fp8_d_scale_k", None),
                fp8_d_scale_v=getattr(self, "_fp8_d_scale_v", None),
                is_prompt=is_prompt,
                fp8_kv_slots=shadow_slot_mapping,
                kv_block_scales=getattr(self, "_kv_block_scales", None),
                kv_default_scales=getattr(self, "_kv_default_scales", None),
                kv_tail_bf16=getattr(self, "_kv_tail_bf16", None),
                qsa_block_table=qsa_block_table,
                logical_pos=logical_pos,
                block_size=int(block_size),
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
                    max_vis_grp_cpu=max_vis_grp_cpu,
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
                    max_vis_grp_cpu=max_vis_grp_cpu,
                    max_phys_blk_cpu=max_phys_blk_cpu,
                    shadow_block_table=shadow_block_table,
                    shadow_valid_cpu=shadow_valid_cpu,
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
        self._qsa_rotary_ref: nn.Module | None = None
        self._compiled_rope_cs128: Any = None
        self._direct_adapter: Any = None
        self._direct_ple_const_cache: dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self._last_direct_decode_logits: tuple[torch.Tensor, torch.Tensor] | None = None

    def _compute_rope_cs128(self, positions: torch.Tensor, num_tokens: int) -> torch.Tensor | None:
        rotary_ref = self._qsa_rotary_ref
        if not qtpc.available or rotary_ref is None or positions.device.type != "hpu":
            return None
        if self._compiled_rope_cs128 is None:
            if len(self.layers) > 0 and hasattr(self.layers[0], "_orig_mod"):
                def _rope_fn(pos: torch.Tensor) -> torch.Tensor:
                    n = pos.shape[1] if (pos.ndim == 2 and pos.shape[0] == 3) else pos.numel()
                    return compute_qwen4_rope_cs128(rotary_ref, pos, n)

                self._compiled_rope_cs128 = torch.compile(
                    _rope_fn, backend="hpu_backend", dynamic=False
                )
            else:
                return compute_qwen4_rope_cs128(rotary_ref, positions, num_tokens)
        return self._compiled_rope_cs128(positions)

    def enable_mtp_multi_hidden(self, enable: bool = True) -> None:
        self._return_mtp_multi_hidden = bool(enable)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _build_step_metas(
        self,
        attn_metadata: Any,
        num_tokens: int,
        device: torch.device,
        positions: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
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
            rope_cs128 = (
                self._compute_rope_cs128(positions, num_tokens)
                if (positions is not None and device.type == "hpu")
                else None
            )
            qsa_meta = (
                qsa_bt,
                qsa_pos,
                attn_metadata.slot_mapping.reshape(-1),
                q_load,
                q_store,
                has_init_p,
                is_prompt,
                int(attn_metadata.block_size),
                rope_cs128,
                getattr(attn_metadata, "qsa_max_vis_grp_cpu", None) if is_prompt else None,
                getattr(attn_metadata, "qsa_max_phys_blk_cpu", None) if is_prompt else None,
                getattr(attn_metadata, "qsa_shadow_block_table", None) if is_prompt else None,
                (
                    attn_metadata.qsa_shadow_slot_mapping.reshape(-1)
                    if getattr(attn_metadata, "qsa_shadow_slot_mapping", None) is not None
                    else None
                )
                if is_prompt
                else None,
                getattr(attn_metadata, "qsa_shadow_valid_cpu", None) if is_prompt else None,
            )

        ple_metas: dict[int, tuple] = {}
        ple_tok_hpu = input_ids if input_ids is not None else getattr(attn_metadata, "ple_token_ids_hpu", None)
        for lidx, ple_mod in self._ple_refs.items():
            pgid = ple_mod.gdn_cache_group_id_cpu
            p_load = _slice_gid(spec_load_all, pgid) if spec_load_all is not None else _slice_gid(load_all, pgid)
            p_store = _slice_gid_2d(spec_store_all, pgid) if spec_store_all is not None else _slice_gid(store_all, pgid)
            ple_tok_2d: torch.Tensor | None = None
            if (
                ple_mod.ple_embedding._use_hpu_tpc_ple
                and p_load is not None
                and ple_tok_hpu is not None
                and ple_tok_hpu.device == device
                and ple_tok_hpu.numel() == num_tokens
            ):
                p_bsz = int(p_load.numel())
                if p_bsz > 0 and (num_tokens % p_bsz) == 0:
                    ple_tok_2d = ple_tok_hpu.reshape(p_bsz, num_tokens // p_bsz).to(torch.int32)
            ple_metas[lidx] = (
                is_prompt,
                p_load,
                p_store,
                has_init_p,
                seq_lens_t,
                pad_mask,
                ple_tok_2d,
            )

        return gdn_metas, qsa_meta, ple_metas

    @torch._dynamo.disable
    def _try_direct_forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        deepstack_input_embeds: IntermediateTensors | None,
        attn_metadata: Any,
        num_tokens: int,
        device: torch.device,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, ...]] | None:
        """Fast 3-engine (5xEDMA || 2xMME || 24xTPC + 48 MiB SRAM) path for Decode & Prefill."""
        self._last_direct_decode_logits = None
        adapter = self._direct_adapter
        if (
            adapter is None
            or deepstack_input_embeds is not None
            or attn_metadata is None
            or device.type != "hpu"
            or not (get_pp_group().is_first_rank and get_pp_group().is_last_rank)
        ):
            return None

        qsa_bt = getattr(attn_metadata, "qsa_block_table", None)
        qsa_pos = getattr(attn_metadata, "qsa_logical_positions", None)
        slot_map = getattr(attn_metadata, "slot_mapping", None)
        if qsa_bt is None or qsa_pos is None or slot_map is None:
            return None

        from vllm_gaudi.ops.hpu_direct import tensor_device_ptr as _hpu_ptr

        is_prompt = bool(getattr(attn_metadata, "is_prompt", False))
        use_embeds = inputs_embeds is not None
        ids_src = input_ids if input_ids is not None else getattr(attn_metadata, "ple_token_ids_hpu", None)
        if ids_src is None:
            # Direct PLE hashing requires int32 token_ids on HPU; fall back cleanly if absent.
            if self._ple_refs:
                return None
            ids_src = torch.zeros((num_tokens,), dtype=torch.int32, device=device)

        is_mrope3 = (
            positions.ndim == 2
            and positions.shape[0] == 3
            and positions.shape[1] == num_tokens
        )

        # ---- 1. Direct 40L Decode fast path (B=1..16, V=1..4, M<=64, ctx<=1M) ----
        if not is_prompt:
            bsz, v_toks = int(qsa_pos.shape[0]), int(qsa_pos.shape[1])
            m_tot = bsz * v_toks
            if not (1 <= bsz <= 16 and 1 <= v_toks <= 4 and 1 <= m_tot <= 64 and num_tokens == m_tot):
                return None
            bt_stride = int(qsa_bt.shape[1])
            act_blks_t = getattr(attn_metadata, "qsa_max_active_blks_cpu", None)
            active_blks = int(act_blks_t.item()) if act_blks_t is not None else bt_stride
            active_blks = max(1, min(active_blks, bt_stride))
            if active_blks > 8192:
                return None

            spec_load = getattr(attn_metadata, "mamba_spec_load_indices", None)
            load_all = spec_load if spec_load is not None else getattr(attn_metadata, "load_indices_tensor", None)
            spec_store = getattr(attn_metadata, "mamba_spec_store_indices", None)
            store_all = (
                spec_store
                if spec_store is not None
                else getattr(attn_metadata, "store_indices_tensor", None)
            )
            if store_all is None:
                store_all = load_all
            if load_all is None or store_all is None:
                return None

            def _i32c(t: torch.Tensor) -> torch.Tensor:
                if t.dtype != torch.int32:
                    t = t.to(torch.int32)
                return t if t.is_contiguous() else t.contiguous()

            if load_all.ndim == 1:
                ng = 1
                gdn_load_t = _i32c(load_all[:bsz].reshape(1, bsz))
            else:
                ng = max(1, min(4, int(load_all.shape[0])))
                gdn_load_t = _i32c(load_all[:ng, :bsz])

            if store_all.ndim == 3:
                gdn_store_t = _i32c(store_all[:ng, :bsz, :v_toks].reshape(ng, m_tot))
            elif store_all.ndim == 2:
                if v_toks == 1:
                    gdn_store_t = _i32c(store_all[:ng, :bsz].reshape(ng, m_tot))
                else:
                    gdn_store_t = _i32c(store_all[:bsz, :v_toks].reshape(1, m_tot))
            else:
                gdn_store_t = _i32c(store_all[:m_tot].reshape(1, m_tot))

            qsa_gid = self._layer_gdn_gid[0] if self._layer_gdn_gid else 0
            qsa_gid = min(qsa_gid, ng - 1)
            qsa_load_t = _i32c(gdn_load_t[qsa_gid])
            qsa_store_t = _i32c(gdn_store_t[min(qsa_gid, int(gdn_store_t.shape[0]) - 1)])

            ple_gid = (
                next(iter(self._ple_refs.values())).gdn_cache_group_id_cpu
                if self._ple_refs
                else qsa_gid
            )
            ple_gid = min(ple_gid, ng - 1)
            ple_load_t = _i32c(gdn_load_t[ple_gid])
            ple_store_t = _i32c(gdn_store_t[min(ple_gid, int(gdn_store_t.shape[0]) - 1)])

            const_key = (bsz, v_toks, device)
            const_pair = self._direct_ple_const_cache.get(const_key)
            if const_pair is None:
                const_pair = (
                    torch.ones((bsz,), dtype=torch.int32, device=device),
                    torch.full((bsz,), v_toks, dtype=torch.int32, device=device),
                )
                self._direct_ple_const_cache[const_key] = const_pair
            ple_has_init_t, ple_act_lens_t = const_pair

            ids_i32 = _i32c(ids_src.reshape(m_tot))
            pos_pre = getattr(attn_metadata, "qwen4_positions_i32", None)
            if pos_pre is not None and not is_mrope3:
                pos_i32 = _i32c(pos_pre.reshape(m_tot))
            else:
                pos_i32 = _i32c(positions if is_mrope3 else positions.reshape(m_tot))
            slot_pre = getattr(attn_metadata, "qwen4_slot_mapping_i32", None)
            slot_i32 = _i32c(slot_pre.reshape(m_tot)) if slot_pre is not None else _i32c(slot_map.reshape(m_tot))
            bt_i32 = _i32c(qsa_bt)
            lpos_i32 = _i32c(qsa_pos.reshape(m_tot))
            emb_bf16 = (
                (inputs_embeds if (inputs_embeds.dtype == torch.bfloat16 and inputs_embeds.is_contiguous())
                 else inputs_embeds.to(torch.bfloat16).contiguous())
                if use_embeds
                else None
            )

            sample_out = torch.empty((m_tot, self.config.hidden_size), dtype=torch.bfloat16, device=device)
            multi_out = (
                torch.empty(
                    (m_tot, self.config.hc_count * self.config.hidden_size),
                    dtype=torch.bfloat16,
                    device=device,
                )
                if self._return_mtp_multi_hidden
                else None
            )
            fuse_lm_head = (
                adapter._lm_head_f8 is not None
                and get_tensor_model_parallel_world_size() == 1
                and os.environ.get("VLLM_QWEN4_DIRECT_NO_FUSE_LM_HEAD", "0") != "1"
            )
            logits_out = (
                torch.empty((m_tot, int(adapter._lm_head_f8.shape[0])), dtype=torch.bfloat16, device=device)
                if fuse_lm_head
                else None
            )

            dargs = adapter.ext.DirectDecodeStepArgs()
            dargs.B = bsz
            dargs.V = v_toks
            dargs.max_blks = active_blks
            dargs.qsa_bt_stride = bt_stride
            dargs.num_gdn_groups = int(gdn_store_t.shape[0])
            dargs.is_mrope3 = is_mrope3
            dargs.use_inputs_embeds = use_embeds
            dargs.return_multi_hidden = self._return_mtp_multi_hidden
            dargs.input_ids = int(_hpu_ptr(ids_i32))
            dargs.inputs_embeds = int(_hpu_ptr(emb_bf16)) if emb_bf16 is not None else 0
            dargs.positions = int(_hpu_ptr(pos_i32))
            dargs.slot_mapping = int(_hpu_ptr(slot_i32))
            dargs.qsa_bt = int(_hpu_ptr(bt_i32))
            dargs.qsa_lpos = int(_hpu_ptr(lpos_i32))
            dargs.gdn_load_slots = int(_hpu_ptr(gdn_load_t))
            dargs.gdn_store_slots = int(_hpu_ptr(gdn_store_t))
            dargs.qsa_load_slots = int(_hpu_ptr(qsa_load_t))
            dargs.qsa_store_slots = int(_hpu_ptr(qsa_store_t))
            dargs.ple_load_slots = int(_hpu_ptr(ple_load_t))
            dargs.ple_store_slots = int(_hpu_ptr(ple_store_t))
            dargs.ple_has_init = int(_hpu_ptr(ple_has_init_t))
            dargs.ple_actual_lens = int(_hpu_ptr(ple_act_lens_t))
            dargs.sample_hidden_out = int(_hpu_ptr(sample_out))
            dargs.multi_hidden_out = int(_hpu_ptr(multi_out)) if multi_out is not None else 0
            dargs.logits_out = int(_hpu_ptr(logits_out)) if logits_out is not None else 0
            tail_cpu = getattr(attn_metadata, "qsa_req_tail_ids_cpu", None)
            if tail_cpu is not None:
                dargs.req_tail_ids = [int(x) for x in tail_cpu.reshape(-1).tolist()[:bsz]]

            torch.hpu.synchronize()
            adapter.decode_engine.run_target_step(dargs)
            if logits_out is not None:
                self._last_direct_decode_logits = (sample_out, logits_out)
            if self._return_mtp_multi_hidden:
                assert multi_out is not None
                return sample_out, (multi_out,)
            return sample_out

        # ---- 2. Direct 40L Prefill fast path (Unified FP8 KV or legacy shadow) ----
        if adapter.prefill_engine is None or num_tokens < 1:
            return None
        bsz, target_seq = int(qsa_pos.shape[0]), int(qsa_pos.shape[1])
        q_lens_cpu = getattr(attn_metadata, "ple_query_lens_cpu", None)
        ctx_lens_cpu = getattr(attn_metadata, "qsa_context_lens_cpu", None)
        q_lens_list = q_lens_cpu.reshape(-1).tolist() if q_lens_cpu is not None else None
        real_tokens = (
            sum(max(0, int(x)) for x in q_lens_list[:bsz])
            if (q_lens_list is not None and len(q_lens_list) >= bsz)
            else int(num_tokens)
        )
        if real_tokens > adapter.max_prefill_tokens:
            logger.warning_once(
                "Qwen4 Direct Prefill skipped: run_t=%d (padded num_tokens=%d) exceeds "
                "adapter.max_prefill_tokens=%d (set VLLM_HPU_PREFILL_CHUNK_CAP >= max_num_batched_tokens "
                "to avoid Stage 0 fallback).",
                real_tokens,
                num_tokens,
                adapter.max_prefill_tokens,
            )
            return None
        unified_fp8 = bool(getattr(adapter, "unified_fp8_kv", False))
        if q_lens_list is None or ctx_lens_cpu is None:
            return None
        if not unified_fp8:
            sh_valid_cpu = getattr(attn_metadata, "qsa_shadow_valid_cpu", None)
            sh_bt = getattr(attn_metadata, "qsa_shadow_block_table", None)
            sh_slots = getattr(attn_metadata, "qsa_shadow_slot_mapping", None)
            if (
                sh_valid_cpu is None
                or int(sh_valid_cpu.item()) != 1
                or sh_bt is None
                or sh_slots is None
            ):
                return None
        else:
            sh_bt = None
            sh_slots = None

        if bsz * target_seq != num_tokens:
            return None
        ctx_lens_list = ctx_lens_cpu.reshape(-1).tolist()
        if len(q_lens_list) < bsz or len(ctx_lens_list) < bsz:
            return None

        ld_cpu = getattr(attn_metadata, "ple_load_slots_cpu", None)
        st_cpu = getattr(attn_metadata, "ple_store_slots_cpu", None)
        hi_cpu = getattr(attn_metadata, "ple_has_init_cpu", None)
        if ld_cpu is None:
            return None
        if st_cpu is None:
            st_cpu = ld_cpu

        bt_i32 = qsa_bt.to(torch.int32).contiguous()
        bt_ptr = int(_hpu_ptr(bt_i32))
        if not unified_fp8 and sh_bt is not None:
            sh_bt_i32 = sh_bt.to(torch.int32).contiguous()
            sh_bt_ptr = int(_hpu_ptr(sh_bt_i32))
        else:
            sh_bt_i32 = None
            sh_bt_ptr = 0
        max_blks = int(bt_i32.shape[1])
        qsa_gid = self._layer_gdn_gid[0] if self._layer_gdn_gid else 0
        ple_gid = (
            next(iter(self._ple_refs.values())).gdn_cache_group_id_cpu
            if self._ple_refs
            else qsa_gid
        )

        def _get_slot(arr: torch.Tensor, g: int, bi: int) -> int:
            if arr.ndim > 1:
                gg = g if g < arr.shape[0] else 0
                v = int(arr[gg, bi].item())
            else:
                v = int(arr[bi].item())
            return v if v > 0 else 0

        tail_cpu = getattr(attn_metadata, "qsa_req_tail_ids_cpu", None)
        tail_list = tail_cpu.reshape(-1).tolist() if tail_cpu is not None else None
        mid_snaps = getattr(self, "_direct_mid_snaps", None)
        pf_req_ids = getattr(adapter, "current_prefill_req_ids", None) or getattr(
            attn_metadata, "_qwen4_prefill_req_ids", None
        )
        matched_snap_entries: list[int] = []
        seqs = []
        seq_spans: list[tuple[int, int]] = []
        for bi in range(bsz):
            ql = int(q_lens_list[bi])
            if ql <= 0:
                continue
            if ql > target_seq:
                return None
            cl = int(ctx_lens_list[bi])
            row_start = bi * target_seq
            s = adapter.ext.DirectPrefillSeq()
            s.tok_offset = row_start
            s.tok_len = ql
            s.lpos_start = cl
            s.has_init = (
                bool(hi_cpu[bi].item())
                if (hi_cpu is not None and bi < hi_cpu.numel())
                else (cl > 0)
            )
            s.max_blks = max_blks
            s.active_blks = max(1, (cl + ql + 127) // 128)
            s.qsa_bt_row = bt_ptr + bi * max_blks * 4
            s.shadow_bt_row = (sh_bt_ptr + bi * max_blks * 4) if sh_bt_ptr != 0 else 0
            gdn_ld = [_get_slot(ld_cpu, g, bi) for g in range(4)]
            gdn_st = [_get_slot(st_cpu, g, bi) for g in range(4)]
            s.gdn_load_slots = gdn_ld
            s.gdn_store_slots = gdn_st
            s.qsa_load_slot = gdn_ld[min(qsa_gid, 3)]
            s.qsa_store_slot = gdn_st[min(qsa_gid, 3)]
            s.ple_load_slot = gdn_ld[min(ple_gid, 3)]
            s.ple_store_slot = gdn_st[min(ple_gid, 3)]
            s.ple_has_init = s.has_init
            s.req_tail_id = int(tail_list[bi]) if (tail_list is not None and bi < len(tail_list)) else bi
            if mid_snaps and pf_req_ids and bi < len(pf_req_ids):
                snap_info = mid_snaps.get(pf_req_ids[bi])
                if snap_info is not None:
                    snap_eid, snap_lpos, snap_addr = snap_info
                    snap_rel = int(snap_lpos) - cl
                    if 128 <= snap_rel < ql and (snap_rel & 127) == 0 and int(snap_addr) != 0:
                        s.snap_tok_len = snap_rel
                        s.snap_ckpt_base = int(snap_addr)
                        matched_snap_entries.append(int(snap_eid))
            seqs.append(s)
            seq_spans.append((row_start, ql))

        if not seqs:
            return None

        total_ql = sum(ql for _, ql in seq_spans)
        if total_ql > adapter.max_prefill_tokens:
            logger.warning_once(
                "Qwen4 Direct Prefill skipped: run_t=%d (padded num_tokens=%d) exceeds "
                "adapter.max_prefill_tokens=%d (set VLLM_HPU_PREFILL_CHUNK_CAP >= max_num_batched_tokens "
                "to avoid Stage 0 fallback).",
                total_ql,
                num_tokens,
                adapter.max_prefill_tokens,
            )
            return None

        # Fast zero-copy path when single active sequence starts at row 0 or all rows are full;
        # otherwise compact multi-sequence uneven spans into [run_t, ...] and scatter outputs back.
        run_t = int(total_ql)
        zero_copy = (total_ql == num_tokens) or (len(seqs) == 1 and seq_spans[0][0] == 0)
        if zero_copy:
            ids_i32 = ids_src.reshape(-1)[:run_t].to(torch.int32).contiguous()
            pos_i32 = (
                positions[:, :run_t] if is_mrope3 else positions.reshape(-1)[:run_t]
            ).to(torch.int32).contiguous()
            slot_i32 = slot_map.reshape(-1)[:run_t].to(torch.int32).contiguous()
            sh_slot_i32 = (
                sh_slots.reshape(-1)[:run_t].to(torch.int32).contiguous()
                if (not unified_fp8 and sh_slots is not None)
                else None
            )
            emb_bf16 = inputs_embeds[:run_t].to(torch.bfloat16).contiguous() if use_embeds else None

            alloc_fn = torch.zeros if run_t < num_tokens else torch.empty
            sample_out = alloc_fn(
                (num_tokens, self.config.hidden_size), dtype=torch.bfloat16, device=device
            )
            multi_out = (
                alloc_fn(
                    (num_tokens, self.config.hc_count * self.config.hidden_size),
                    dtype=torch.bfloat16,
                    device=device,
                )
                if self._return_mtp_multi_hidden
                else None
            )
            sample_target = sample_out
            multi_target = multi_out
        else:
            compact_off = 0
            for s, (_, ql) in zip(seqs, seq_spans):
                s.tok_offset = compact_off
                compact_off += ql
            ids_flat = ids_src.reshape(-1)
            ids_i32 = (
                torch.cat([ids_flat[rs : rs + ql] for rs, ql in seq_spans], dim=0)
                .to(torch.int32)
                .contiguous()
            )
            if is_mrope3:
                pos_i32 = (
                    torch.cat([positions[:, rs : rs + ql] for rs, ql in seq_spans], dim=1)
                    .to(torch.int32)
                    .contiguous()
                )
            else:
                pos_flat = positions.reshape(-1)
                pos_i32 = (
                    torch.cat([pos_flat[rs : rs + ql] for rs, ql in seq_spans], dim=0)
                    .to(torch.int32)
                    .contiguous()
                )
            slot_flat = slot_map.reshape(-1)
            slot_i32 = (
                torch.cat([slot_flat[rs : rs + ql] for rs, ql in seq_spans], dim=0)
                .to(torch.int32)
                .contiguous()
            )
            if not unified_fp8 and sh_slots is not None:
                sh_flat = sh_slots.reshape(-1)
                sh_slot_i32 = (
                    torch.cat([sh_flat[rs : rs + ql] for rs, ql in seq_spans], dim=0)
                    .to(torch.int32)
                    .contiguous()
                )
            else:
                sh_slot_i32 = None
            emb_bf16 = (
                torch.cat([inputs_embeds[rs : rs + ql] for rs, ql in seq_spans], dim=0)
                .to(torch.bfloat16)
                .contiguous()
                if use_embeds
                else None
            )

            sample_target = torch.empty(
                (run_t, self.config.hidden_size), dtype=torch.bfloat16, device=device
            )
            multi_target = (
                torch.empty(
                    (run_t, self.config.hc_count * self.config.hidden_size),
                    dtype=torch.bfloat16,
                    device=device,
                )
                if self._return_mtp_multi_hidden
                else None
            )
            sample_out = None
            multi_out = None

        pargs = adapter.ext.DirectPrefillStepArgs()
        pargs.T = run_t
        pargs.is_mrope3 = is_mrope3
        pargs.use_inputs_embeds = use_embeds
        pargs.return_multi_hidden = self._return_mtp_multi_hidden
        pargs.input_ids = int(_hpu_ptr(ids_i32))
        pargs.inputs_embeds = int(_hpu_ptr(emb_bf16)) if emb_bf16 is not None else 0
        pargs.positions = int(_hpu_ptr(pos_i32))
        pargs.slot_mapping = int(_hpu_ptr(slot_i32))
        pargs.fp8_slot_mapping = int(_hpu_ptr(sh_slot_i32)) if sh_slot_i32 is not None else 0
        pargs.sample_hidden_out = int(_hpu_ptr(sample_target))
        pargs.multi_hidden_out = int(_hpu_ptr(multi_target)) if multi_target is not None else 0
        pargs.seqs = seqs

        torch.hpu.synchronize()
        adapter.run_prefill_step(pargs)
        if not zero_copy:
            sample_out = torch.zeros(
                (num_tokens, self.config.hidden_size), dtype=torch.bfloat16, device=device
            )
            multi_out = (
                torch.zeros(
                    (num_tokens, self.config.hc_count * self.config.hidden_size),
                    dtype=torch.bfloat16,
                    device=device,
                )
                if self._return_mtp_multi_hidden
                else None
            )
            for s, (rs, ql) in zip(seqs, seq_spans):
                co = int(s.tok_offset)
                sample_out[rs : rs + ql].copy_(sample_target[co : co + ql])
                if multi_out is not None and multi_target is not None:
                    multi_out[rs : rs + ql].copy_(multi_target[co : co + ql])
        if matched_snap_entries:
            done_set = getattr(self, "_direct_mid_snaps_done", None)
            if isinstance(done_set, set):
                done_set.update(matched_snap_entries)
        assert sample_out is not None
        if self._return_mtp_multi_hidden:
            assert multi_out is not None
            return sample_out, (multi_out,)
        return sample_out

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        attn_metadata = get_forward_context().attn_metadata
        if (
            self._direct_adapter is not None
            and intermediate_tensors is None
            and deepstack_input_embeds is None
            and attn_metadata is not None
        ):
            if inputs_embeds is not None:
                nt_direct = int(inputs_embeds.shape[0])
                dev_direct = inputs_embeds.device
            elif input_ids is not None:
                nt_direct = int(input_ids.numel())
                dev_direct = input_ids.device
            else:
                nt_direct = 0
                dev_direct = positions.device
            if nt_direct > 0:
                direct_out = self._try_direct_forward(
                    input_ids=input_ids,
                    positions=positions,
                    inputs_embeds=inputs_embeds,
                    deepstack_input_embeds=deepstack_input_embeds,
                    attn_metadata=attn_metadata,
                    num_tokens=nt_direct,
                    device=dev_direct,
                )
                if direct_out is not None:
                    return direct_out
        if self._direct_adapter is not None:
            if getattr(self._direct_adapter, "direct_native_weights", False):
                nt_err = (
                    int(inputs_embeds.shape[0])
                    if inputs_embeds is not None
                    else (int(input_ids.numel()) if input_ids is not None else 0)
                )
                raise RuntimeError(
                    f"Qwen4 Direct-Native weights are active (redundant BF16 weights released), so Stage 0 "
                    f"PyTorch fallback is unavailable (is_prompt={getattr(attn_metadata, 'is_prompt', None)}, "
                    f"num_tokens={nt_err}, max_prefill_tokens="
                    f"{getattr(self._direct_adapter, 'max_prefill_tokens', None)}, "
                    f"has_deepstack={deepstack_input_embeds is not None}). "
                    f"Set VLLM_QWEN4_DIRECT_NATIVE_WEIGHTS=0 if Stage 0 fallback is required."
                )
            # PyTorch fallback overwrites scratch SRAM; mark Decode pinned SRAM weights dirty.
            self._direct_adapter.decode_engine.mark_sram_weights_dirty()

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

        num_tokens = hidden_states.shape[0]
        gdn_metas, qsa_meta, ple_metas = self._build_step_metas(
            attn_metadata, num_tokens, hidden_states.device, positions=positions, input_ids=input_ids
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

        # Kick off CPU PLE prefetch/lookup ONLY for layers not running on-device HPU TPC PLE.
        is_prompt = bool(getattr(attn_metadata, "is_prompt", False)) if attn_metadata is not None else False
        pre_ple_embs: dict[int, torch.Tensor] = {}
        hpu_ple_active: set[int] = {
            lidx for lidx, pm in ple_metas.items() if len(pm) >= 7 and pm[6] is not None
        }
        if self._caches_prepared and self._ple_refs:
            if not is_prompt:
                # Decode (T <= 32): CPU lookup takes ~2.3 us -> transfer async H2D immediately.
                for lidx, ple_mod in self._ple_refs.items():
                    if lidx in hpu_ple_active:
                        continue
                    pre_ple_embs[lidx] = ple_mod.lookup_for_step(
                        attn_metadata=attn_metadata,
                        target_device=hidden_states.device,
                        target_dtype=hidden_states.dtype,
                        num_tokens=num_tokens,
                        fallback_input_ids=input_ids,
                    )
            else:
                for lidx, ple_mod in self._ple_refs.items():
                    if lidx in hpu_ple_active:
                        continue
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
                if ple_emb is None and layer_idx in self._ple_refs and layer_idx not in hpu_ple_active:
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

    @torch._dynamo.disable
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        cached = getattr(self.model, "_last_direct_decode_logits", None)
        self.model._last_direct_decode_logits = None
        if (
            cached is not None
            and cached[0].shape == hidden_states.shape
            and hidden_states.is_contiguous()
            and (cached[0] is hidden_states or cached[0].data_ptr() == hidden_states.data_ptr())
            and getattr(self.logits_processor, "soft_cap", None) is None
            and float(getattr(self.logits_processor, "scale", 1.0)) == 1.0
        ):
            return cached[1]
        adapter = getattr(self, "_direct_adapter", None)
        if (
            adapter is not None
            and adapter._lm_head_f8 is not None
            and hidden_states.device.type == "hpu"
            and hidden_states.ndim == 2
            and 1 <= int(hidden_states.shape[0]) <= 64
            and get_tensor_model_parallel_world_size() == 1
            and getattr(self.logits_processor, "soft_cap", None) is None
            and float(getattr(self.logits_processor, "scale", 1.0)) == 1.0
        ):
            h_bf = (
                hidden_states
                if (hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous())
                else hidden_states.to(torch.bfloat16).contiguous()
            )
            torch.hpu.synchronize()
            return adapter.run_lm_head(h_bf)
        if adapter is not None:
            adapter.decode_engine.mark_sram_weights_dirty()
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
        adapter = getattr(self, "_direct_adapter", None)
        if adapter is not None:
            adapter.decode_engine.mark_sram_weights_dirty()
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
            import copy

            # Isolate scheduler_config so constructing the draft VllmConfig does not
            # mutate the target engine's shared scheduler_config (which would silently
            # disable async_scheduling and bypass HPUAsyncScheduler).
            draft_vllm_config = replace(
                vllm_config,
                model_config=spec_cfg.draft_model_config,
                scheduler_config=copy.copy(vllm_config.scheduler_config),
            )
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
        self._qsa_rotary_ref: nn.Module | None = None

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
        self._fused_step0_fn: Any = None
        self._fused_step_next_hpu_fn: Any = None
        self._fused_k2_draft_fn: Any = None
        self._fused_k3_draft_fn: Any = None
        self._prefill_kv_only_impl: Any = None
        self._prefill_kv_only_by_key: dict[tuple[int, int, int, bool], Any] = {}
        self._scratch_slots_cache: dict[tuple[str, int], torch.Tensor] = {}

    def _get_scratch_slots(self, batch_size: int, device: torch.device) -> torch.Tensor:
        key = (str(device), int(batch_size))
        t = self._scratch_slots_cache.get(key)
        if t is None:
            t = int(self.model._draft_ring_scratch_base) + torch.arange(
                batch_size, dtype=torch.int32, device=device
            )
            self._scratch_slots_cache[key] = t
        return t

    def _ensure_fused_draft_graphs(self) -> bool:
        """Build single-graph compiled Qwen4 MTP decode step functions.

        Fuses embed_tokens + _project_inputs + layer[0] (QSA+MoE) +
        hyper_connection_mixer + lm_head + argmax (+ RoPE cos/sin) into ONE
        compiled HPU graph per draft step, eliminating 5+ regional graph
        boundaries and ~25 eager glue launches per step.
        """
        if self._fused_step0_fn is not None:
            return True
        mtp_model = self.model
        if (
            not mtp_model._caches_prepared
            or mtp_model.num_mtp_layers != 1
            or len(mtp_model.layers) != 1
            or not hasattr(mtp_model.layers[0], "_orig_mod")
        ):
            return False

        orig_embed = getattr(mtp_model.embed_tokens, "_orig_mod", mtp_model.embed_tokens)
        orig_layer0 = getattr(mtp_model.layers[0], "_orig_mod", mtp_model.layers[0])
        orig_hc_mixer = getattr(mtp_model.hyper_connection_mixer, "_orig_mod", mtp_model.hyper_connection_mixer)
        orig_lm_head = getattr(self.lm_head, "_orig_mod", self.lm_head)
        orig_logits_proc = getattr(self.logits_processor, "_orig_mod", self.logits_processor)
        rotary_ref = mtp_model._qsa_rotary_ref
        use_tpc_rope = bool(qtpc.available and rotary_ref is not None)
        hc_count = int(mtp_model.hc_count)
        hidden_size = int(mtp_model.hidden_size)
        raw_project_inputs = HpuQwen4MoeMultiTokenPredictor._project_inputs

        def _step0_fn(
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            last_token_indices: torch.Tensor,
            qsa_bt: torch.Tensor,
            qsa_pos: torch.Tensor,
            slot_mapping: torch.Tensor,
            q_load: torch.Tensor,
            q_store: torch.Tensor,
            block_size: int,
        ):
            h_2d = hidden_states.reshape(-1, hc_count * hidden_size)
            num_tokens = h_2d.shape[0]
            inputs_embeds = orig_embed(input_ids.reshape(-1).clamp_min(0))
            is_mrope = positions.ndim == 2 and positions.shape[0] == 3 and positions.shape[1] == num_tokens
            pos_arg = positions if is_mrope else positions.reshape(-1)
            rope_cs128 = (
                compute_qwen4_rope_cs128(rotary_ref, pos_arg, num_tokens)
                if use_tpc_rope
                else None
            )
            qsa_meta = (qsa_bt, qsa_pos, slot_mapping, q_load, q_store, None, False, block_size, rope_cs128)
            prev_block_output, h_proj = raw_project_inputs(mtp_model, inputs_embeds, h_2d)
            h_out, block_output, injection = orig_layer0(
                hidden_states=h_proj,
                prev_block_output=prev_block_output,
                prev_injection=None,
                positions=pos_arg,
                input_ids=None,
                attn_step_meta=qsa_meta,
            )
            multi_hidden, sample_hidden_states, _ = orig_hc_mixer(h_out, block_output, injection)
            last_sample = sample_hidden_states.index_select(0, last_token_indices)
            logits = orig_logits_proc(orig_lm_head, last_sample)
            draft_tok = logits.argmax(dim=-1).to(torch.int32)
            next_hidden = multi_hidden.index_select(0, last_token_indices)
            pos_1d = positions[0].reshape(-1) if is_mrope else positions.reshape(-1)
            next_pos = pos_1d.index_select(0, last_token_indices)
            last_qsa_pos = qsa_pos.reshape(-1).index_select(0, last_token_indices)
            q_store_flat = q_store.reshape(-1)
            last_qsa_slot = q_store_flat.index_select(
                0, last_token_indices.clamp(0, q_store_flat.shape[0] - 1)
            ).to(torch.int32)
            return draft_tok, next_hidden, next_pos, last_qsa_pos, last_qsa_slot

        def _step_next_hpu_fn(
            draft_tok: torch.Tensor,
            prev_pos: torch.Tensor,
            prev_hidden: torch.Tensor,
            prev_qsa_pos: torch.Tensor,
            qsa_bt: torch.Tensor,
            q_load: torch.Tensor,
            q_store: torch.Tensor,
            block_size: int,
            max_model_len: int,
            pad_slot_id: int,
        ):
            next_pos = prev_pos + 1
            clamped_pos = torch.where(next_pos >= max_model_len, torch.zeros_like(next_pos), next_pos)
            valid_row = prev_qsa_pos >= 0
            next_qsa_pos = torch.where(valid_row, prev_qsa_pos + 1, prev_qsa_pos)
            in_range = valid_row & (next_qsa_pos < max_model_len)
            safe_qsa_p = torch.where(in_range, next_qsa_pos.clamp_min(0), torch.zeros_like(next_qsa_pos))
            blk_col = torch.div(safe_qsa_p, block_size, rounding_mode="floor").clamp(
                0, qsa_bt.shape[1] - 1
            ).long()
            phys_blk = qsa_bt.gather(1, blk_col.view(-1, 1)).squeeze(1)
            has_blk = in_range & (phys_blk > 0)
            slot_mapping = torch.where(
                has_blk,
                (phys_blk * block_size + torch.remainder(safe_qsa_p, block_size)).long(),
                torch.full_like(safe_qsa_p, pad_slot_id, dtype=torch.long),
            )
            qsa_pos_2d = torch.where(
                has_blk,
                next_qsa_pos,
                torch.full_like(next_qsa_pos, -1),
            ).view(-1, 1).to(torch.int32)
            rope_cs128 = (
                compute_qwen4_rope_cs128(rotary_ref, clamped_pos, clamped_pos.shape[0])
                if use_tpc_rope
                else None
            )
            qsa_meta = (qsa_bt, qsa_pos_2d, slot_mapping, q_load, q_store, None, False, block_size, rope_cs128)
            inputs_embeds = orig_embed(draft_tok.reshape(-1).clamp_min(0))
            prev_block_output, h_proj = raw_project_inputs(mtp_model, inputs_embeds, prev_hidden)
            h_out, block_output, injection = orig_layer0(
                hidden_states=h_proj,
                prev_block_output=prev_block_output,
                prev_injection=None,
                positions=clamped_pos,
                input_ids=None,
                attn_step_meta=qsa_meta,
            )
            multi_hidden, sample_hidden_states, _ = orig_hc_mixer(h_out, block_output, injection)
            logits = orig_logits_proc(orig_lm_head, sample_hidden_states)
            draft_tok_next = logits.argmax(dim=-1).to(torch.int32)
            pair_toks = torch.stack([draft_tok, draft_tok_next], dim=1).to(torch.int64)
            return draft_tok_next, multi_hidden, next_pos, next_qsa_pos, pair_toks

        def _k2_draft_fn(
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            last_token_indices: torch.Tensor,
            qsa_bt: torch.Tensor,
            qsa_pos: torch.Tensor,
            slot_mapping: torch.Tensor,
            q_load: torch.Tensor,
            q_store: torch.Tensor,
            draft_qsa_scratch: torch.Tensor,
            block_size: int,
            max_model_len: int,
            pad_slot_id: int,
        ):
            draft_tok0, next_hidden, next_pos, last_qsa_pos, draft_qsa_load = _step0_fn(
                input_ids,
                positions,
                hidden_states,
                last_token_indices,
                qsa_bt,
                qsa_pos,
                slot_mapping,
                q_load,
                q_store,
                block_size,
            )
            _, _, _, _, pair_toks = _step_next_hpu_fn(
                draft_tok0,
                next_pos,
                next_hidden,
                last_qsa_pos,
                qsa_bt,
                draft_qsa_load,
                draft_qsa_scratch,
                block_size,
                max_model_len,
                pad_slot_id,
            )
            return pair_toks

        def _k3_draft_fn(
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            last_token_indices: torch.Tensor,
            qsa_bt: torch.Tensor,
            qsa_pos: torch.Tensor,
            slot_mapping: torch.Tensor,
            q_load: torch.Tensor,
            q_store: torch.Tensor,
            draft_qsa_scratch: torch.Tensor,
            block_size: int,
            max_model_len: int,
            pad_slot_id: int,
        ):
            draft_tok0, next_hidden0, next_pos0, last_qsa_pos0, draft_qsa_load = _step0_fn(
                input_ids,
                positions,
                hidden_states,
                last_token_indices,
                qsa_bt,
                qsa_pos,
                slot_mapping,
                q_load,
                q_store,
                block_size,
            )
            draft_tok1, next_hidden1, next_pos1, last_qsa_pos1, _ = _step_next_hpu_fn(
                draft_tok0,
                next_pos0,
                next_hidden0,
                last_qsa_pos0,
                qsa_bt,
                draft_qsa_load,
                draft_qsa_scratch,
                block_size,
                max_model_len,
                pad_slot_id,
            )
            draft_tok2, _, _, _, _ = _step_next_hpu_fn(
                draft_tok1,
                next_pos1,
                next_hidden1,
                last_qsa_pos1,
                qsa_bt,
                draft_qsa_scratch,
                draft_qsa_scratch,
                block_size,
                max_model_len,
                pad_slot_id,
            )
            return torch.stack([draft_tok0, draft_tok1, draft_tok2], dim=1).to(torch.int64)

        self._fused_step0_fn = torch.compile(_step0_fn, backend="hpu_backend", dynamic=False)
        self._fused_step_next_hpu_fn = torch.compile(_step_next_hpu_fn, backend="hpu_backend", dynamic=False)
        self._fused_k2_draft_fn = torch.compile(_k2_draft_fn, backend="hpu_backend", dynamic=False)
        self._fused_k3_draft_fn = torch.compile(_k3_draft_fn, backend="hpu_backend", dynamic=False)
        logger.info("Enabled single-graph fused Qwen4 MTP decode drafter (100%% on-device HPU, fused K=2/K=3)")
        return True

    def _ensure_prefill_kv_only_fn(
        self, cache_key: tuple[int, int, int, bool] | None = None
    ) -> Any | None:
        """Build compiled prefill KV-cache-only graph for 1-layer Qwen4 MTP.

        Populates L40's paged KV cache, compressed key cache, and raw/pos rings for all
        prefill tokens in ~2.5 ms, then slices ONLY ``last_token_indices`` for downstream
        1-token attention + MoE (or skips them completely on non-final prefill chunks).
        """
        if cache_key is not None and cache_key in self._prefill_kv_only_by_key:
            return self._prefill_kv_only_by_key[cache_key]
        mtp_model = self.model
        if (
            not mtp_model._caches_prepared
            or mtp_model.num_mtp_layers != 1
            or len(mtp_model.layers) != 1
        ):
            return None
        orig_layer0 = getattr(mtp_model.layers[0], "_orig_mod", mtp_model.layers[0])
        self_attn = getattr(orig_layer0, "self_attn", None)
        if not isinstance(self_attn, HpuQwen4MoeQSAAttention):
            return None
        if (
            self_attn._key_cache is None
            or self_attn._value_cache is None
            or self_attn.indexer._compressed_key_cache is None
            or self_attn.indexer._raw_key_ring is None
            or self_attn.indexer._rope_pos_ring is None
        ):
            return None

        if self._prefill_kv_only_impl is None:
            orig_embed = getattr(mtp_model.embed_tokens, "_orig_mod", mtp_model.embed_tokens)
            hc_count = int(mtp_model.hc_count)
            hidden_size = int(mtp_model.hidden_size)
            raw_project_inputs = HpuQwen4MoeMultiTokenPredictor._project_inputs
            key_cache = self_attn._key_cache
            value_cache = self_attn._value_cache
            comp_cache = self_attn.indexer._compressed_key_cache
            raw_ring = self_attn.indexer._raw_key_ring
            pos_ring = self_attn.indexer._rope_pos_ring
            caches = (comp_cache, raw_ring, pos_ring)

            def _prefill_kv_only_impl(
                input_ids: torch.Tensor,
                positions: torch.Tensor,
                hidden_states: torch.Tensor,
                last_token_indices: torch.Tensor,
                qsa_bt: torch.Tensor,
                qsa_pos: torch.Tensor,
                slot_mapping: torch.Tensor,
                q_load: torch.Tensor,
                q_store: torch.Tensor,
                has_init_t: torch.Tensor,
                block_size: int,
            ):
                h_2d = hidden_states.reshape(-1, hc_count * hidden_size)
                num_tokens = h_2d.shape[0]
                bsz, seq_len = qsa_pos.shape
                inputs_embeds = orig_embed(input_ids.reshape(-1).clamp_min(0))
                is_mrope = (
                    positions.ndim == 2
                    and positions.shape[0] == 3
                    and positions.shape[1] == num_tokens
                )
                pos_arg = positions if is_mrope else positions.reshape(-1)
                prev_block_output, h_proj = raw_project_inputs(mtp_model, inputs_embeds, h_2d)
                h_after_hc, block_input, injection = (
                    orig_layer0.attn_hyper_connection.combine_and_mix(
                        h_proj, prev_block_output, None
                    )
                )
                qkv, _ = self_attn.qkv_proj(block_input)
                if (
                    qtpc.available
                    and qkv.device.type == "hpu"
                    and qkv.dtype == torch.bfloat16
                    and self_attn.head_dim == 256
                    and int(self_attn.rotary_emb.rotary_dim) == 64
                ):
                    cs128 = compute_qwen4_rope_cs128(self_attn.rotary_emb, pos_arg, num_tokens)
                    q, k, gate = qtpc.qk_norm_rope(
                        qkv,
                        self_attn.q_norm.weight,
                        self_attn.k_norm.weight,
                        cs128,
                        self_attn.num_heads,
                        self_attn.num_kv_heads,
                        1,
                        self_attn.q_norm.variance_epsilon,
                    )
                    v = qkv[:, self_attn.q_size * 2 + self_attn.kv_size :].view(
                        num_tokens, self_attn.num_kv_heads, self_attn.head_dim
                    )
                else:
                    q_gate, k, v = qkv.split(
                        [self_attn.q_size * 2, self_attn.kv_size, self_attn.kv_size], dim=-1
                    )
                    q_gate = q_gate.view(num_tokens, self_attn.num_heads, 2 * self_attn.head_dim)
                    q, gate = torch.chunk(q_gate, 2, dim=-1)
                    k = k.view(num_tokens, self_attn.num_kv_heads, self_attn.head_dim)
                    v = v.view(num_tokens, self_attn.num_kv_heads, self_attn.head_dim)
                    q = self_attn.q_norm(q)
                    k = self_attn.k_norm(k)
                    q = apply_hpu_mrope(self_attn.rotary_emb, pos_arg, q)
                    k = apply_hpu_mrope(self_attn.rotary_emb, pos_arg, k)

                idx_qk, _ = self_attn.indexer.index_qk_proj(block_input)
                idx_q_raw, idx_k_raw = idx_qk.split(
                    [self_attn.indexer.q_proj_dim, self_attn.indexer.k_proj_dim], dim=-1
                )
                dead_kv_slot = key_cache.shape[0] - 1
                safe_kv_slots = torch.where(
                    slot_mapping >= 0,
                    slot_mapping.long(),
                    torch.full_like(slot_mapping, dead_kv_slot, dtype=torch.long),
                )
                comp_target_slot, comp_k, new_ring_k, new_ring_p = (
                    self_attn.indexer.prepare_compression_writes(
                        raw_k=idx_k_raw.view(bsz, seq_len, self_attn.indexer.index_head_dim),
                        logical_pos=qsa_pos,
                        mrope_pos=pos_arg,
                        qsa_block_table=qsa_bt,
                        load_slots=q_load,
                        has_init=has_init_t,
                        is_prompt=True,
                        block_size=block_size,
                        caches=caches,
                        spec_per_token_rings=False,
                    )
                )
                defer_fp8_kv = (key_cache.dtype == torch.float8_e4m3fn)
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
                    q_store,
                    new_ring_k,
                    new_ring_p,
                    is_prompt=True,
                    kv_block_scales=getattr(self_attn, "_kv_block_scales", None),
                    kv_default_scales=getattr(self_attn, "_kv_default_scales", None),
                    kv_tail_bf16=getattr(self_attn, "_kv_tail_bf16", None),
                    qsa_block_table=qsa_bt,
                    logical_pos=qsa_pos,
                    skip_kv_write=defer_fp8_kv,
                    block_size=int(block_size),
                )

                last_idx = last_token_indices.clamp(0, num_tokens - 1).long()
                h_last = h_after_hc.index_select(0, last_idx)
                inj_last = injection.index_select(0, last_idx)
                q_last = q.index_select(0, last_idx)
                gate_last = gate.index_select(0, last_idx)
                idx_q_last = idx_q_raw.index_select(0, last_idx)
                pos_last = (
                    pos_arg.index_select(1, last_idx)
                    if is_mrope
                    else pos_arg.index_select(0, last_idx)
                )
                lpos_last = qsa_pos.reshape(-1).index_select(0, last_idx)
                bt_row = torch.div(last_idx, seq_len, rounding_mode="floor").clamp(0, bsz - 1)
                bt_last = qsa_bt.index_select(0, bt_row)
                k_out = k if defer_fp8_kv else q_last
                v_out = v.contiguous() if defer_fp8_kv else q_last
                return h_last, inj_last, q_last, gate_last, idx_q_last, pos_last, lpos_last, bt_last, k_out, v_out

            self._prefill_kv_only_impl = _prefill_kv_only_impl

        impl = self._prefill_kv_only_impl
        if hasattr(mtp_model.layers[0], "_orig_mod") and self_attn._key_cache.device.type == "hpu":
            key_tag = (
                "_".join(str(int(x) if isinstance(x, bool) else x) for x in cache_key)
                if cache_key is not None
                else "default"
            )
            unique_impl = _clone_fn_with_unique_code(impl, f"_mtp_prefill_kv_only_{key_tag}")
            fn = torch.compile(unique_impl, backend="hpu_backend", dynamic=False)
        else:
            fn = impl
        if cache_key is not None:
            self._prefill_kv_only_by_key[cache_key] = fn
        return fn

    _MTP_PREFILL_SINGLE_SEQ_BUCKETS: tuple[int, ...] = (
        128,
        256,
        384,
        512,
        768,
        1024,
        1536,
        2048,
        2944,
        4096,
        5888,
        8192,
    )

    def forward_qwen4_prefill_fast(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        last_token_indices: torch.Tensor,
        attn_metadata: Any,
        skip_extra_drafts: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Fast bit-exact 1-layer Qwen4 MTP prefill: full KV populate + last-token-only tail.

        Populates L40 KV/compressed/ring caches for all prefill tokens. When
        ``bsz > 1`` or ``seq_len > 8192``, slices each active request into ``[1, <=8192]``
        single-sequence buckets so peak dynamic HBM workspace never exceeds ``[1, 8192]``
        and zero ``bsz > 1`` / ``>8192`` Synapse graphs are compiled.
        When ``skip_extra_drafts=True`` (non-final chunked prefill chunks), skips all QSA
        attention, MoE, and HC mixer compute completely (~2.5 ms vs ~115 ms). When
        ``skip_extra_drafts=False`` (final chunk), runs attention + MoE + HC mixer ONLY
        on ``last_token_indices`` ([B] tokens instead of [8192]).
        Returns ``(sample_hidden_last [B, H], multi_hidden_last [B, hc*H])`` (or dummy
        zero tensors when ``skip_extra_drafts=True``), or ``None`` if unavailable.
        """
        if os.environ.get("VLLM_QWEN4_DISABLE_FAST_MTP_PREFILL", "0") == "1":
            return None
        if not getattr(attn_metadata, "is_prompt", False):
            return None
        if last_token_indices.numel() == 0:
            return None
        device = hidden_states.device
        qsa_meta = self.model._build_qsa_step_meta(attn_metadata, device)
        if qsa_meta is None:
            return None
        qsa_bt, qsa_pos, slot_map, q_load, q_store, has_init_p, _is_p, block_size = qsa_meta
        bsz, seq_len = int(qsa_pos.shape[0]), int(qsa_pos.shape[1])
        num_tokens_tot = bsz * seq_len
        is_mrope = (
            positions.ndim == 2
            and positions.shape[0] == 3
            and positions.shape[1] == num_tokens_tot
        )
        has_init_t = (
            has_init_p.bool()
            if has_init_p is not None
            else torch.ones((bsz,), dtype=torch.bool, device=device)
        )
        adapter = getattr(self, "_direct_adapter", None)
        mtp_model = self.model
        orig_layer0 = getattr(mtp_model.layers[0], "_orig_mod", mtp_model.layers[0])
        self_attn_pf = orig_layer0.self_attn

        if bsz == 1 and seq_len <= 8192:
            kv_fn = self._ensure_prefill_kv_only_fn(
                (int(bsz), int(seq_len), int(qsa_bt.shape[1]), bool(is_mrope))
            )
            if kv_fn is None:
                return None
            (
                h_last,
                inj_last,
                q_last,
                gate_last,
                idx_q_last,
                pos_last,
                lpos_last,
                bt_last,
                k_pf,
                v_pf,
            ) = kv_fn(
                input_ids,
                positions,
                hidden_states,
                last_token_indices,
                qsa_bt,
                qsa_pos,
                slot_map,
                q_load,
                q_store,
                has_init_t,
                int(block_size),
            )
            num_reqs = h_last.shape[0]
            if (
                isinstance(self_attn_pf, HpuQwen4MoeQSAAttention)
                and self_attn_pf._key_cache is not None
                and self_attn_pf._key_cache.dtype == torch.float8_e4m3fn
                and self_attn_pf._kv_block_scales is not None
            ):
                tail_cpu = getattr(attn_metadata, "qsa_req_tail_ids_cpu", None)
                tail_list = tail_cpu.reshape(-1).tolist() if tail_cpu is not None else None
                q_lens_cpu = getattr(attn_metadata, "ple_query_lens_cpu", None)
                ctx_lens_cpu = getattr(attn_metadata, "qsa_context_lens_cpu", None)
                if (
                    adapter is not None
                    and hasattr(adapter, "qsa_prefill")
                    and self_attn_pf._key_cache.device.type == "hpu"
                    and q_lens_cpu is not None
                    and ctx_lens_cpu is not None
                ):
                    from vllm_gaudi.ops.hpu_direct import tensor_device_ptr as _hpu_ptr

                    k_c = k_pf.contiguous() if not k_pf.is_contiguous() else k_pf
                    v_c = v_pf.contiguous() if not v_pf.is_contiguous() else v_pf
                    bt_i32 = qsa_bt.to(torch.int32).contiguous()
                    bt_ptr = int(_hpu_ptr(bt_i32))
                    max_blks_bt = int(bt_i32.shape[1])
                    t_tot = int(k_c.shape[0])
                    kc_ptr = int(_hpu_ptr(self_attn_pf._key_cache))
                    vc_ptr = int(_hpu_ptr(self_attn_pf._value_cache))
                    tail_t = self_attn_pf._kv_tail_bf16
                    tail_ptr = int(_hpu_ptr(tail_t)) if tail_t is not None else 0
                    n_tail = int(tail_t.shape[0]) if tail_t is not None else 0
                    bsc_ptr = int(_hpu_ptr(self_attn_pf._kv_block_scales))
                    n_blks_p1 = int(self_attn_pf._kv_block_scales.shape[0])
                    n_kv_slots = int(self_attn_pf._key_cache.shape[0])
                    ql_list = q_lens_cpu.reshape(-1).tolist()
                    cl_list = ctx_lens_cpu.reshape(-1).tolist()
                    idx_pf = self_attn_pf.indexer
                    comp_cache_t = getattr(idx_pf, "_compressed_key_cache", None)
                    comp_summary_t = getattr(idx_pf, "_comp_summary_cache", None)
                    comp_subs = int(getattr(idx_pf, "_comp_summary_subs", 0))
                    can_build_summary = (
                        comp_cache_t is not None
                        and comp_summary_t is not None
                        and comp_subs in (2, 4)
                        and hasattr(adapter.qsa_prefill, "build_comp_summary_blocks")
                    )
                    comp_n_blks_p1 = int(comp_cache_t.shape[0]) if can_build_summary else 0
                    torch.hpu.synchronize()
                    bt_cpu_rows = bt_i32.detach().cpu().tolist() if can_build_summary else None
                    summary_phys_blks: list[int] = []
                    summary_seen: set[int] = set()
                    for bi in range(min(int(bsz), len(ql_list), len(cl_list))):
                        ql_i = int(ql_list[bi])
                        if ql_i <= 0:
                            continue
                        cl_i = int(cl_list[bi])
                        tid_i = (
                            int(tail_list[bi])
                            if (tail_list is not None and bi < len(tail_list))
                            else bi
                        )
                        adapter.qsa_prefill.write_kv_fp8_blk(
                            int(_hpu_ptr(k_c)),
                            int(_hpu_ptr(v_c)),
                            bt_ptr + bi * max_blks_bt * 4,
                            kc_ptr,
                            vc_ptr,
                            tail_ptr,
                            bsc_ptr,
                            t_tot,
                            bi * int(seq_len),
                            ql_i,
                            cl_i,
                            max_blks_bt,
                            n_blks_p1,
                            n_kv_slots,
                            tid_i,
                            n_tail,
                            224.0,
                        )
                        if can_build_summary and bt_cpu_rows is not None and bi < len(bt_cpu_rows):
                            blk_lo = cl_i // int(block_size)
                            blk_hi = min((cl_i + ql_i) // int(block_size), max_blks_bt)
                            if blk_lo < blk_hi:
                                row_bt = bt_cpu_rows[bi]
                                for b_col in range(blk_lo, blk_hi):
                                    pblk = int(row_bt[b_col])
                                    if 0 < pblk < comp_n_blks_p1 - 1 and pblk not in summary_seen:
                                        summary_seen.add(pblk)
                                        summary_phys_blks.append(pblk)
                    if can_build_summary and summary_phys_blks:
                        adapter.qsa_prefill.build_comp_summary_blocks(
                            [
                                (
                                    int(_hpu_ptr(comp_cache_t)),
                                    int(_hpu_ptr(comp_summary_t)),
                                    comp_n_blks_p1,
                                )
                            ],
                            summary_phys_blks,
                            comp_subs,
                        )
                else:
                    dead_slot = self_attn_pf._key_cache.shape[0] - 1
                    safe_slots = torch.where(
                        slot_map >= 0,
                        slot_map.long(),
                        torch.full_like(slot_map, dead_slot, dtype=torch.long),
                    )
                    _save_qsa_unified_fp8_kv_path1(
                        key_cache=self_attn_pf._key_cache,
                        value_cache=self_attn_pf._value_cache,
                        slots_l=safe_slots,
                        k_val=k_pf,
                        v_val=v_pf,
                        kv_block_scales=self_attn_pf._kv_block_scales,
                        kv_tail_bf16=self_attn_pf._kv_tail_bf16,
                        kv_default_scales=self_attn_pf._kv_default_scales,
                        qsa_block_table=qsa_bt,
                        logical_pos=qsa_pos,
                        req_tail_ids=tail_list,
                        block_size=int(block_size),
                    )
        else:
            # Slice bsz > 1 and/or seq_len > 8192 into [1, <=8192] single-request buckets.
            q_lens_cpu = getattr(attn_metadata, "ple_query_lens_cpu", None)
            if q_lens_cpu is not None:
                ql_list = [int(x) for x in q_lens_cpu.reshape(-1).tolist()]
            else:
                ql_list = [int(x) for x in (qsa_pos >= 0).sum(dim=1).detach().cpu().tolist()]
            ctx_lens_cpu = getattr(attn_metadata, "qsa_context_lens_cpu", None)
            if ctx_lens_cpu is not None:
                cl_list = [int(x) for x in ctx_lens_cpu.reshape(-1).tolist()]
            else:
                cl_list = [max(0, int(x)) for x in qsa_pos[:, 0].detach().cpu().tolist()]
            tail_cpu = getattr(attn_metadata, "qsa_req_tail_ids_cpu", None)
            tail_list = tail_cpu.reshape(-1).tolist() if tail_cpu is not None else None

            num_reqs = int(last_token_indices.shape[0])
            last_idx_list = [
                int(x) for x in last_token_indices.detach().cpu().reshape(-1).tolist()
            ]
            chunk_targets: dict[tuple[int, int], list[tuple[int, int]]] = {}
            for ri, idx_val in enumerate(last_idx_list):
                if 0 <= idx_val < num_tokens_tot:
                    bi_t = idx_val // seq_len
                    col_t = idx_val % seq_len
                    ql_t = int(ql_list[bi_t]) if bi_t < len(ql_list) else 0
                    if 0 <= col_t < ql_t:
                        c_off_t = (col_t // 8192) * 8192
                        chunk_targets.setdefault((bi_t, c_off_t), []).append(
                            (ri, col_t - c_off_t)
                        )

            use_unified_fp8_kv = (
                isinstance(self_attn_pf, HpuQwen4MoeQSAAttention)
                and self_attn_pf._key_cache is not None
                and self_attn_pf._key_cache.dtype == torch.float8_e4m3fn
                and self_attn_pf._kv_block_scales is not None
            )
            use_direct_kv_writer = (
                use_unified_fp8_kv
                and adapter is not None
                and hasattr(adapter, "qsa_prefill")
                and self_attn_pf._key_cache.device.type == "hpu"
            )
            if use_direct_kv_writer:
                from vllm_gaudi.ops.hpu_direct import tensor_device_ptr as _hpu_ptr

                bt_i32 = qsa_bt.to(torch.int32).contiguous()
                bt_ptr = int(_hpu_ptr(bt_i32))
                max_blks_bt = int(bt_i32.shape[1])
                kc_ptr = int(_hpu_ptr(self_attn_pf._key_cache))
                vc_ptr = int(_hpu_ptr(self_attn_pf._value_cache))
                tail_t = self_attn_pf._kv_tail_bf16
                tail_ptr = int(_hpu_ptr(tail_t)) if tail_t is not None else 0
                n_tail = int(tail_t.shape[0]) if tail_t is not None else 0
                bsc_ptr = int(_hpu_ptr(self_attn_pf._kv_block_scales))
                n_blks_p1 = int(self_attn_pf._kv_block_scales.shape[0])
                n_kv_slots = int(self_attn_pf._key_cache.shape[0])
                idx_pf = self_attn_pf.indexer
                comp_cache_t = getattr(idx_pf, "_compressed_key_cache", None)
                comp_summary_t = getattr(idx_pf, "_comp_summary_cache", None)
                comp_subs = int(getattr(idx_pf, "_comp_summary_subs", 0))
                can_build_summary = (
                    comp_cache_t is not None
                    and comp_summary_t is not None
                    and comp_subs in (2, 4)
                    and hasattr(adapter.qsa_prefill, "build_comp_summary_blocks")
                )
                comp_ptr = int(_hpu_ptr(comp_cache_t)) if can_build_summary else 0
                sum_ptr = int(_hpu_ptr(comp_summary_t)) if can_build_summary else 0
                comp_n_blks_p1 = int(comp_cache_t.shape[0]) if can_build_summary else 0
                bt_cpu_rows: list[list[int]] | None = None

            hc_dim = int(mtp_model.hc_count) * int(mtp_model.hidden_size)
            ids_flat = input_ids.reshape(-1)
            h_flat = hidden_states.reshape(num_tokens_tot, hc_dim)
            pos_flat = positions if is_mrope else positions.reshape(-1)
            slot_flat = slot_map.reshape(-1)
            true_1_bool = torch.ones((1,), dtype=torch.bool, device=device)

            tail_per_req: list[tuple[torch.Tensor, ...] | None] = [None] * num_reqs
            first_chunk_tail: tuple[torch.Tensor, ...] | None = None

            for bi in range(bsz):
                ql_i = min(int(ql_list[bi]), seq_len) if bi < len(ql_list) else 0
                if ql_i <= 0:
                    continue
                cl_i = int(cl_list[bi]) if bi < len(cl_list) else 0
                tid_i = (
                    int(tail_list[bi])
                    if (tail_list is not None and bi < len(tail_list))
                    else bi
                )
                qsa_bt_sub = qsa_bt[bi : bi + 1].contiguous()
                q_store_sub = q_store[bi : bi + 1].contiguous()

                for c_off in range(0, ql_i, 8192):
                    c_len = min(8192, ql_i - c_off)
                    bkt_len = 8192
                    for cand_bkt in self._MTP_PREFILL_SINGLE_SEQ_BUCKETS:
                        if cand_bkt >= c_len:
                            bkt_len = cand_bkt
                            break
                    kv_fn = self._ensure_prefill_kv_only_fn(
                        (1, int(bkt_len), int(qsa_bt.shape[1]), bool(is_mrope))
                    )
                    if kv_fn is None:
                        return None

                    s0 = bi * seq_len + c_off
                    s1 = s0 + c_len
                    pad_len = bkt_len - c_len

                    ids_chunk = ids_flat[s0:s1]
                    ids_1d = (
                        F.pad(ids_chunk, (0, pad_len), value=0).contiguous()
                        if pad_len > 0
                        else ids_chunk.contiguous()
                    )
                    input_ids_sub = (
                        ids_1d.view(1, bkt_len) if input_ids.ndim >= 2 else ids_1d
                    )

                    if is_mrope:
                        pos_chunk = pos_flat[:, s0:s1]
                        positions_sub = (
                            F.pad(pos_chunk, (0, pad_len), value=-1).contiguous()
                            if pad_len > 0
                            else pos_chunk.contiguous()
                        )
                    else:
                        pos_chunk = pos_flat[s0:s1]
                        pos_1d = (
                            F.pad(pos_chunk, (0, pad_len), value=-1).contiguous()
                            if pad_len > 0
                            else pos_chunk.contiguous()
                        )
                        positions_sub = (
                            pos_1d.view(1, bkt_len) if positions.ndim == 2 else pos_1d
                        )

                    h_chunk = h_flat[s0:s1]
                    if pad_len > 0:
                        h_2d = torch.zeros(
                            (bkt_len, hc_dim), dtype=hidden_states.dtype, device=device
                        )
                        h_2d[:c_len].copy_(h_chunk)
                    else:
                        h_2d = h_chunk.contiguous()
                    hidden_states_sub = (
                        h_2d.view(1, bkt_len, hc_dim)
                        if hidden_states.ndim == 3
                        else h_2d
                    )

                    qp_chunk = qsa_pos[bi, c_off : c_off + c_len]
                    qsa_pos_sub = (
                        F.pad(qp_chunk, (0, pad_len), value=-1)
                        .view(1, bkt_len)
                        .contiguous()
                        if pad_len > 0
                        else qp_chunk.view(1, bkt_len).contiguous()
                    )

                    sm_chunk = slot_flat[s0:s1]
                    slot_map_sub = (
                        F.pad(sm_chunk, (0, pad_len), value=-1).contiguous()
                        if pad_len > 0
                        else sm_chunk.contiguous()
                    )

                    if c_off == 0:
                        q_load_sub = q_load[bi : bi + 1].contiguous()
                        has_init_sub = has_init_t[bi : bi + 1].contiguous()
                    else:
                        q_load_sub = q_store_sub
                        has_init_sub = true_1_bool

                    targets = chunk_targets.get((bi, c_off), ())
                    sub_idx_val = targets[0][1] if targets else (c_len - 1)
                    last_sub = torch.full(
                        (1,),
                        sub_idx_val,
                        dtype=last_token_indices.dtype,
                        device=device,
                    )

                    (
                        h_s,
                        inj_s,
                        q_s,
                        gate_s,
                        idx_q_s,
                        pos_s,
                        lpos_s,
                        bt_s,
                        k_pf,
                        v_pf,
                    ) = kv_fn(
                        input_ids_sub,
                        positions_sub,
                        hidden_states_sub,
                        last_sub,
                        qsa_bt_sub,
                        qsa_pos_sub,
                        slot_map_sub,
                        q_load_sub,
                        q_store_sub,
                        has_init_sub,
                        int(block_size),
                    )

                    if use_direct_kv_writer:
                        k_c = k_pf.contiguous() if not k_pf.is_contiguous() else k_pf
                        v_c = v_pf.contiguous() if not v_pf.is_contiguous() else v_pf
                        t_tot = int(k_c.shape[0])
                        torch.hpu.synchronize()
                        adapter.qsa_prefill.write_kv_fp8_blk(
                            int(_hpu_ptr(k_c)),
                            int(_hpu_ptr(v_c)),
                            bt_ptr + bi * max_blks_bt * 4,
                            kc_ptr,
                            vc_ptr,
                            tail_ptr,
                            bsc_ptr,
                            t_tot,
                            0,
                            c_len,
                            cl_i + c_off,
                            max_blks_bt,
                            n_blks_p1,
                            n_kv_slots,
                            tid_i,
                            n_tail,
                            224.0,
                        )
                        if can_build_summary:
                            if bt_cpu_rows is None:
                                bt_cpu_rows = bt_i32.detach().cpu().tolist()
                            lpos_c = cl_i + c_off
                            blk_lo = lpos_c // int(block_size)
                            blk_hi = min((lpos_c + c_len) // int(block_size), max_blks_bt)
                            if blk_lo < blk_hi and bi < len(bt_cpu_rows):
                                row_bt = bt_cpu_rows[bi]
                                chunk_phys: list[int] = []
                                chunk_seen: set[int] = set()
                                for b_col in range(blk_lo, blk_hi):
                                    pblk = int(row_bt[b_col])
                                    if 0 < pblk < comp_n_blks_p1 - 1 and pblk not in chunk_seen:
                                        chunk_seen.add(pblk)
                                        chunk_phys.append(pblk)
                                if chunk_phys:
                                    adapter.qsa_prefill.build_comp_summary_blocks(
                                        [(comp_ptr, sum_ptr, comp_n_blks_p1)],
                                        chunk_phys,
                                        comp_subs,
                                    )
                        del k_c, v_c
                    elif use_unified_fp8_kv:
                        dead_slot = self_attn_pf._key_cache.shape[0] - 1
                        safe_slots_sub = torch.where(
                            slot_map_sub >= 0,
                            slot_map_sub.long(),
                            torch.full_like(slot_map_sub, dead_slot, dtype=torch.long),
                        )
                        _save_qsa_unified_fp8_kv_path1(
                            key_cache=self_attn_pf._key_cache,
                            value_cache=self_attn_pf._value_cache,
                            slots_l=safe_slots_sub,
                            k_val=k_pf,
                            v_val=v_pf,
                            kv_block_scales=self_attn_pf._kv_block_scales,
                            kv_tail_bf16=self_attn_pf._kv_tail_bf16,
                            kv_default_scales=self_attn_pf._kv_default_scales,
                            qsa_block_table=qsa_bt_sub,
                            logical_pos=qsa_pos_sub,
                            req_tail_ids=[tid_i],
                            block_size=int(block_size),
                        )
                    del k_pf, v_pf

                    tail_tuple = (
                        h_s,
                        inj_s,
                        q_s,
                        gate_s,
                        idx_q_s,
                        pos_s,
                        lpos_s,
                        bt_s,
                    )
                    if first_chunk_tail is None:
                        first_chunk_tail = tail_tuple
                    for ri_t, sc_t in targets:
                        if sc_t == sub_idx_val:
                            tail_per_req[ri_t] = tail_tuple

            fallback_tail = next(
                (t for t in tail_per_req if t is not None), first_chunk_tail
            )
            if fallback_tail is None:
                return None
            resolved_tails: list[tuple[torch.Tensor, ...]] = [
                t if t is not None else fallback_tail for t in tail_per_req
            ]
            if num_reqs == 1:
                (
                    h_last,
                    inj_last,
                    q_last,
                    gate_last,
                    idx_q_last,
                    pos_last,
                    lpos_last,
                    bt_last,
                ) = resolved_tails[0]
            else:
                h_last = torch.cat([t[0] for t in resolved_tails], dim=0)
                inj_last = torch.cat([t[1] for t in resolved_tails], dim=0)
                q_last = torch.cat([t[2] for t in resolved_tails], dim=0)
                gate_last = torch.cat([t[3] for t in resolved_tails], dim=0)
                idx_q_last = torch.cat([t[4] for t in resolved_tails], dim=0)
                pos_last = torch.cat(
                    [t[5] for t in resolved_tails], dim=1 if is_mrope else 0
                )
                lpos_last = torch.cat([t[6] for t in resolved_tails], dim=0)
                bt_last = torch.cat([t[7] for t in resolved_tails], dim=0)
        if adapter is not None:
            adapter.decode_engine.mark_sram_weights_dirty()
        if skip_extra_drafts:
            return (
                torch.zeros(
                    (num_reqs, self.model.hidden_size),
                    dtype=h_last.dtype,
                    device=h_last.device,
                ),
                h_last,
            )

        mtp_model = self.model
        orig_layer0 = getattr(mtp_model.layers[0], "_orig_mod", mtp_model.layers[0])
        orig_hc_mixer = getattr(
            mtp_model.hyper_connection_mixer, "_orig_mod", mtp_model.hyper_connection_mixer
        )
        self_attn = orig_layer0.self_attn
        assert isinstance(self_attn, HpuQwen4MoeQSAAttention)
        key_cache = self_attn._key_cache
        value_cache = self_attn._value_cache
        comp_cache = self_attn.indexer._compressed_key_cache
        assert key_cache is not None and value_cache is not None and comp_cache is not None

        lpos_2d = lpos_last.view(num_reqs, 1).to(torch.int32)
        gpb = int(block_size) // self_attn.indexer.compress_ratio
        max_groups = bt_last.shape[1] * gpb
        if max_groups <= self_attn.indexer.block_topk:
            attn_out = self_attn._dense_causal_from_paged_kv(
                q=q_last.view(num_reqs, 1, self_attn.num_heads, self_attn.head_dim),
                key_cache=key_cache,
                value_cache=value_cache,
                qsa_block_table=bt_last,
                logical_pos=lpos_2d,
                block_size=int(block_size),
            ).reshape(num_reqs, self_attn.num_heads, self_attn.head_dim)
        else:
            idx_q = self_attn.indexer.q_layernorm(
                idx_q_last.view(
                    num_reqs, self_attn.indexer.index_n_heads, self_attn.indexer.index_head_dim
                )
            )
            idx_q = apply_hpu_mrope(self_attn.rotary_emb, pos_last, idx_q).view(
                num_reqs, 1, self_attn.indexer.index_n_heads, self_attn.indexer.index_head_dim
            )
            vis_last = torch.div(
                (lpos_2d + 1).clamp_min(0),
                self_attn.indexer.compress_ratio,
                rounding_mode="floor",
            ).to(torch.int32)
            sel_gids = self_attn.indexer.select_topk_groups(
                q_idx=idx_q,
                comp_cache=comp_cache,
                qsa_block_table=bt_last,
                visible_groups=vis_last,
                block_size=int(block_size),
            )
            attn_out = self_attn._sparse_gqa_from_selected_groups(
                q=q_last.view(num_reqs, 1, self_attn.num_heads, self_attn.head_dim),
                selected_gids=sel_gids,
                visible_groups=vis_last,
                logical_pos=lpos_2d,
                key_cache=key_cache,
                value_cache=value_cache,
                qsa_block_table=bt_last,
                block_size=int(block_size),
            ).reshape(num_reqs, self_attn.num_heads, self_attn.head_dim)

        gated_out = (attn_out.float() * torch.sigmoid(gate_last.float())).to(q_last.dtype)
        o_out, _ = self_attn.o_proj(gated_out.reshape(num_reqs, -1))
        h_mlp, mlp_in, mlp_inj = orig_layer0.mlp_hyper_connection.combine_and_mix(
            h_last, o_out, inj_last
        )
        mlp_out = orig_layer0.mlp(mlp_in)
        multi_hidden_last, sample_hidden_last, _ = orig_hc_mixer(h_mlp, mlp_out, mlp_inj)
        if adapter is not None:
            adapter.decode_engine.mark_sram_weights_dirty()
        return sample_hidden_last, multi_hidden_last

    @torch._dynamo.disable
    def _try_direct_mtp_step(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        prev_multi_hidden: torch.Tensor,
        qsa_bt: torch.Tensor,
        qsa_pos: torch.Tensor,
        slot_mapping: torch.Tensor,
        q_load: torch.Tensor,
        q_store: torch.Tensor,
        active_blks: int,
        logits_out: torch.Tensor | None = None,
        ids_nonneg: bool = False,
        req_tail_ids: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        adapter = getattr(self, "_direct_adapter", None)
        if adapter is None or not adapter.cfg.mtp.enabled:
            return None
        device = prev_multi_hidden.device
        if device.type != "hpu":
            return None
        bsz, v_toks = int(qsa_pos.shape[0]), int(qsa_pos.shape[1])
        m_tot = bsz * v_toks
        bt_stride = int(qsa_bt.shape[1])
        eff_blks = max(1, min(int(active_blks), bt_stride))
        if not (1 <= bsz <= 16 and 1 <= v_toks <= 4 and 1 <= m_tot <= 64 and eff_blks <= 8192):
            return None

        from vllm_gaudi.ops.hpu_direct import tensor_device_ptr as _hpu_ptr

        def _i32c(t: torch.Tensor) -> torch.Tensor:
            if t.dtype != torch.int32:
                t = t.to(torch.int32)
            return t if t.is_contiguous() else t.contiguous()

        is_mrope3 = (
            positions.ndim == 2
            and positions.shape[0] == 3
            and positions.shape[1] == m_tot
        )
        ids_flat = input_ids.reshape(m_tot)
        ids_i32 = _i32c(ids_flat if ids_nonneg else ids_flat.clamp_min(0))
        pos_i32 = _i32c(positions if is_mrope3 else positions.reshape(m_tot))
        slot_i32 = _i32c(slot_mapping.reshape(m_tot))
        bt_i32 = _i32c(qsa_bt)
        lpos_i32 = _i32c(qsa_pos.reshape(m_tot))
        ql_i32 = _i32c(q_load.reshape(bsz))
        qs_i32 = _i32c(q_store.reshape(m_tot))
        prev_h = prev_multi_hidden.reshape(m_tot, -1)
        if prev_h.dtype != torch.bfloat16:
            prev_h = prev_h.to(torch.bfloat16)
        if not prev_h.is_contiguous():
            prev_h = prev_h.contiguous()

        sample_out = torch.empty((m_tot, self.model.hidden_size), dtype=torch.bfloat16, device=device)
        multi_out = torch.empty(
            (m_tot, self.model.hc_count * self.model.hidden_size),
            dtype=torch.bfloat16,
            device=device,
        )

        margs = adapter.ext.DirectDecodeStepArgs()
        margs.B = bsz
        margs.V = v_toks
        margs.max_blks = eff_blks
        margs.qsa_bt_stride = bt_stride
        margs.is_mrope3 = is_mrope3
        margs.use_inputs_embeds = False
        margs.return_multi_hidden = True
        margs.input_ids = int(_hpu_ptr(ids_i32))
        margs.positions = int(_hpu_ptr(pos_i32))
        margs.slot_mapping = int(_hpu_ptr(slot_i32))
        margs.qsa_bt = int(_hpu_ptr(bt_i32))
        margs.qsa_lpos = int(_hpu_ptr(lpos_i32))
        margs.qsa_load_slots = int(_hpu_ptr(ql_i32))
        margs.qsa_store_slots = int(_hpu_ptr(qs_i32))
        margs.sample_hidden_out = int(_hpu_ptr(sample_out))
        margs.multi_hidden_out = int(_hpu_ptr(multi_out))
        if req_tail_ids is not None:
            margs.req_tail_ids = req_tail_ids

        torch.hpu.synchronize()
        adapter.decode_engine.run_mtp_step(
            margs,
            int(_hpu_ptr(prev_h)),
            int(_hpu_ptr(logits_out)) if logits_out is not None else 0,
        )
        return sample_out, multi_out

    def _get_direct_mtp_advance_fn(
        self,
        bsz: int,
        bt_cols: int,
        block_size: int,
        max_model_len: int,
        pad_slot_id: int,
        device: torch.device,
    ):
        """Compiled single-graph MTP step advance (argmax + next pos/slot/qsa_pos)."""
        cache = getattr(self, "_direct_mtp_adv_cache", None)
        if cache is None:
            cache = {}
            self._direct_mtp_adv_cache = cache
        key = (bsz, bt_cols, block_size, max_model_len, pad_slot_id)
        fn = cache.get(key)
        if fn is not None:
            return fn

        def _adv_impl(
            logits_b: torch.Tensor,
            cur_pos: torch.Tensor,
            cur_qsa_pos: torch.Tensor,
            qsa_bt0: torch.Tensor,
        ):
            cur_tok = logits_b.argmax(dim=-1).to(torch.int32)
            next_pos = cur_pos + 1
            clamped_pos = torch.where(next_pos >= max_model_len, torch.zeros_like(next_pos), next_pos)
            valid_row = cur_qsa_pos >= 0
            next_qsa_pos = torch.where(valid_row, cur_qsa_pos + 1, cur_qsa_pos)
            in_range = valid_row & (next_qsa_pos < max_model_len)
            safe_qsa_p = torch.where(in_range, next_qsa_pos.clamp_min(0), torch.zeros_like(next_qsa_pos))
            blk_col = torch.div(safe_qsa_p, block_size, rounding_mode="floor").clamp(0, bt_cols - 1).long()
            phys_blk = qsa_bt0.gather(1, blk_col.view(bsz, 1)).squeeze(1)
            has_blk = in_range & (phys_blk > 0)
            slot_map_i = torch.where(
                has_blk,
                (phys_blk * block_size + torch.remainder(safe_qsa_p, block_size)).to(torch.int32),
                torch.full_like(safe_qsa_p, pad_slot_id, dtype=torch.int32),
            )
            qsa_pos_2d = torch.where(
                has_blk,
                next_qsa_pos,
                torch.full_like(next_qsa_pos, -1),
            ).view(bsz, 1).to(torch.int32)
            return cur_tok, next_pos, clamped_pos, next_qsa_pos, qsa_pos_2d, slot_map_i

        if device.type == "hpu":
            import types

            uname = f"_q4_dmtp_adv_b{bsz}_c{bt_cols}"
            uimpl = types.FunctionType(
                _adv_impl.__code__.replace(co_name=uname),
                _adv_impl.__globals__,
                name=uname,
                argdefs=_adv_impl.__defaults__,
                closure=_adv_impl.__closure__,
            )
            fn = torch.compile(uimpl, backend="hpu_backend", dynamic=False)
        else:
            fn = _adv_impl
        cache[key] = fn
        return fn

    @torch._dynamo.disable
    def propose_qwen4_decode_fused(
        self,
        target_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        last_token_indices: torch.Tensor,
        common_attn_metadata: Any,
        block_table_cpu_tensor: torch.Tensor,
        model_runner: Any,
        num_speculative_tokens: int,
        max_model_len: int,
        prepare_attn_metadata_fn: Any,
        skip_extra_drafts: bool = False,
    ) -> torch.Tensor | None:
        """Fast single-graph-per-step (or Direct 3-Engine zero-compile) Qwen4 MTP decode proposal."""
        if getattr(common_attn_metadata, "is_prompt", False):
            return None
        qsa_meta0 = self.model._build_qsa_step_meta(common_attn_metadata, target_hidden_states.device)
        if qsa_meta0 is None:
            return None
        qsa_bt0, qsa_pos0, slot_map0, q_load0, q_store0, _has_init0, _is_p0, block_size = qsa_meta0

        # Direct 3-Engine zero-compile MTP K=1..3 fast path!
        adapter = getattr(self, "_direct_adapter", None)
        if (
            adapter is not None
            and adapter.cfg.mtp.enabled
            and adapter._lm_head_f8 is not None
            and get_tensor_model_parallel_world_size() == 1
        ):
            bsz, v_toks = int(qsa_pos0.shape[0]), int(qsa_pos0.shape[1])
            m_tot = bsz * v_toks
            bt_cols = int(qsa_bt0.shape[1])
            act_blks_t = getattr(common_attn_metadata, "qsa_max_active_blks_cpu", None)
            active_blks = int(act_blks_t.item()) if act_blks_t is not None else bt_cols
            # Include +1 block lookahead margin so K=2..3 crossing a 128-token boundary is covered.
            eff_blks = max(1, min(active_blks + 1, bt_cols))
            if 1 <= bsz <= 16 and 1 <= v_toks <= 4 and 1 <= m_tot <= 64 and eff_blks <= 8192:
                device = target_hidden_states.device
                if (
                    1 <= num_speculative_tokens <= 4
                    and os.environ.get("VLLM_QWEN4_DIRECT_MTP_MULTI", "1") != "0"
                    and hasattr(adapter.decode_engine, "run_mtp_multi_step")
                ):
                    from vllm_gaudi.ops.hpu_direct import tensor_device_ptr as _hpu_ptr

                    def _i32c(t: torch.Tensor) -> torch.Tensor:
                        if t.dtype != torch.int32:
                            t = t.to(torch.int32)
                        return t if t.is_contiguous() else t.contiguous()

                    is_mrope3 = (
                        target_positions.ndim == 2
                        and target_positions.shape[0] == 3
                        and target_positions.shape[1] == m_tot
                    )
                    ids_i32 = _i32c(target_token_ids.reshape(m_tot))
                    pos_i32 = _i32c(target_positions if is_mrope3 else target_positions.reshape(m_tot))
                    slot_pre = getattr(common_attn_metadata, "qwen4_slot_mapping_i32", None)
                    slot_i32 = _i32c(slot_pre.reshape(m_tot)) if slot_pre is not None else _i32c(slot_map0.reshape(m_tot))
                    bt_i32 = _i32c(qsa_bt0)
                    lpos_i32 = _i32c(qsa_pos0.reshape(m_tot))
                    ql_i32 = _i32c(q_load0.reshape(bsz))
                    qs_i32 = _i32c(q_store0.reshape(m_tot))
                    li_i32 = _i32c(last_token_indices.reshape(bsz))
                    prev_h = target_hidden_states.reshape(m_tot, -1)
                    if prev_h.dtype != torch.bfloat16:
                        prev_h = prev_h.to(torch.bfloat16)
                    if not prev_h.is_contiguous():
                        prev_h = prev_h.contiguous()

                    scratch_base = int(self.model._draft_ring_scratch_base)
                    draft_qsa_scratch = (
                        self._get_scratch_slots(bsz, device)
                        if scratch_base > 0
                        else ql_i32
                    )
                    sc_i32 = _i32c(draft_qsa_scratch.reshape(bsz))
                    draft_out = torch.empty(
                        (bsz, num_speculative_tokens), dtype=torch.int32, device=device
                    )

                    mm = adapter.ext.DirectMtpMultiStepArgs()
                    mm.B = bsz
                    mm.V = v_toks
                    mm.num_spec_tokens = int(num_speculative_tokens)
                    mm.max_blks = eff_blks
                    mm.qsa_bt_stride = bt_cols
                    mm.block_size = int(block_size)
                    mm.max_model_len = int(max_model_len)
                    mm.pad_slot_id = int(model_runner._PAD_SLOT_ID)
                    mm.is_mrope3 = is_mrope3
                    mm.skip_extra_drafts = bool(skip_extra_drafts)
                    mm.input_ids = int(_hpu_ptr(ids_i32))
                    mm.positions = int(_hpu_ptr(pos_i32))
                    mm.prev_multi_hidden = int(_hpu_ptr(prev_h))
                    mm.last_token_indices = int(_hpu_ptr(li_i32))
                    mm.qsa_bt = int(_hpu_ptr(bt_i32))
                    mm.qsa_lpos = int(_hpu_ptr(lpos_i32))
                    mm.slot_mapping = int(_hpu_ptr(slot_i32))
                    mm.qsa_load_slots = int(_hpu_ptr(ql_i32))
                    mm.qsa_store_slots = int(_hpu_ptr(qs_i32))
                    mm.draft_scratch_slots = int(_hpu_ptr(sc_i32))
                    mm.draft_ids_out = int(_hpu_ptr(draft_out))
                    tail_cpu = getattr(common_attn_metadata, "qsa_req_tail_ids_cpu", None)
                    if tail_cpu is not None:
                        mm.req_tail_ids = [int(x) for x in tail_cpu.reshape(-1).tolist()[:bsz]]

                    prof_m = (os.environ.get("VLLM_QWEN4_DIRECT_PROFILE", "0") == "1")
                    if prof_m:
                        import time as _time
                        t_m0 = _time.perf_counter()
                    else:
                        t_m0 = 0.0
                    torch.hpu.synchronize()
                    t_m1 = _time.perf_counter() if prof_m else 0.0
                    m_st = adapter.decode_engine.run_mtp_multi_step(mm)
                    if prof_m:
                        mcnt = getattr(self, "_qwen4_mtp_prof_cnt", 0) + 1
                        self._qwen4_mtp_prof_cnt = mcnt
                        if mcnt <= 3 or (mcnt % 50) == 0:
                            logger.info(
                                "[DIRECT_PROF] MtpMulti #%d B=%d V=%d K=%d sync=%.2fms copy=%.2fms exec=%.2fms nplans=%d",
                                mcnt, bsz, v_toks, num_speculative_tokens,
                                (t_m1 - t_m0) * 1000.0, m_st.copy_us / 1000.0, m_st.exec_us / 1000.0, m_st.num_plans,
                            )
                    return draft_out

                vocab_size = int(adapter._lm_head_f8.shape[0])
                fuse_step0_lm = (m_tot <= 8)
                logits0_all = (
                    torch.empty((m_tot, vocab_size), dtype=torch.bfloat16, device=device)
                    if fuse_step0_lm
                    else None
                )
                step0_res = self._try_direct_mtp_step(
                    target_token_ids,
                    target_positions,
                    target_hidden_states,
                    qsa_bt0,
                    qsa_pos0,
                    slot_map0,
                    q_load0,
                    q_store0,
                    eff_blks,
                    logits_out=logits0_all,
                )
                if step0_res is not None:
                    sample_h0, multi_h0 = step0_res
                    last_idx = last_token_indices.clamp(0, m_tot - 1).long()
                    if logits0_all is not None:
                        logits0 = logits0_all.index_select(0, last_idx)
                    else:
                        sample_last = sample_h0.index_select(0, last_idx).contiguous()
                        torch.hpu.synchronize()
                        logits0 = adapter.run_lm_head(sample_last)
                    if num_speculative_tokens == 1:
                        return logits0.argmax(dim=-1).to(torch.int64).view(-1, 1)
                    if skip_extra_drafts:
                        return logits0.argmax(dim=-1).to(torch.int64).view(-1, 1).expand(-1, num_speculative_tokens).contiguous()

                    cur_hidden = multi_h0.index_select(0, last_idx).contiguous()
                    is_mrope3 = (
                        target_positions.ndim == 2
                        and target_positions.shape[0] == 3
                        and target_positions.shape[1] == m_tot
                    )
                    pos_1d = target_positions[0].reshape(-1) if is_mrope3 else target_positions.reshape(-1)
                    cur_pos = pos_1d.index_select(0, last_idx).to(torch.int32)
                    cur_qsa_pos = qsa_pos0.reshape(-1).index_select(0, last_idx).to(torch.int32)
                    q_store_flat = q_store0.reshape(-1)
                    draft_qsa_load = q_store_flat.index_select(
                        0, last_idx.clamp(0, q_store_flat.shape[0] - 1)
                    ).to(torch.int32)
                    batch_size = int(last_token_indices.shape[0])
                    scratch_base = int(self.model._draft_ring_scratch_base)
                    draft_qsa_scratch = (
                        self._get_scratch_slots(batch_size, device)
                        if scratch_base > 0
                        else q_load0
                    )
                    pad_slot_id = int(model_runner._PAD_SLOT_ID)
                    adv_fn = self._get_direct_mtp_advance_fn(
                        batch_size, bt_cols, int(block_size), int(max_model_len), pad_slot_id, device
                    )
                    cur_tok, cur_pos, clamped_pos, cur_qsa_pos, qsa_pos_2d, slot_map_i = adv_fn(
                        logits0, cur_pos, cur_qsa_pos, qsa_bt0
                    )
                    draft_list = [cur_tok]
                    logits_buf = torch.empty((batch_size, vocab_size), dtype=torch.bfloat16, device=device)

                    for step_i in range(num_speculative_tokens - 1):
                        step_load = draft_qsa_load if step_i == 0 else draft_qsa_scratch
                        step_res = self._try_direct_mtp_step(
                            cur_tok,
                            clamped_pos,
                            cur_hidden,
                            qsa_bt0,
                            qsa_pos_2d,
                            slot_map_i,
                            step_load,
                            draft_qsa_scratch,
                            eff_blks,
                            logits_out=logits_buf,
                            ids_nonneg=True,
                        )
                        assert step_res is not None
                        _, cur_hidden = step_res
                        if step_i + 1 < num_speculative_tokens - 1:
                            cur_tok, cur_pos, clamped_pos, cur_qsa_pos, qsa_pos_2d, slot_map_i = adv_fn(
                                logits_buf, cur_pos, cur_qsa_pos, qsa_bt0
                            )
                        else:
                            cur_tok = logits_buf.argmax(dim=-1).to(torch.int32)
                        draft_list.append(cur_tok)
                    return torch.stack(draft_list, dim=1).to(torch.int64)

        if not self._ensure_fused_draft_graphs():
            return None

        if (
            num_speculative_tokens in (2, 3)
            and not skip_extra_drafts
            and (
                (num_speculative_tokens == 2 and self._fused_k2_draft_fn is not None)
                or (num_speculative_tokens == 3 and self._fused_k3_draft_fn is not None)
            )
        ):
            batch_size = int(last_token_indices.shape[0])
            scratch_base = int(self.model._draft_ring_scratch_base)
            draft_qsa_scratch = (
                self._get_scratch_slots(batch_size, target_hidden_states.device)
                if scratch_base > 0
                else q_load0
            )
            fused_k_fn = self._fused_k2_draft_fn if num_speculative_tokens == 2 else self._fused_k3_draft_fn
            return fused_k_fn(
                target_token_ids,
                target_positions,
                target_hidden_states,
                last_token_indices,
                qsa_bt0,
                qsa_pos0,
                slot_map0,
                q_load0,
                q_store0,
                draft_qsa_scratch,
                int(block_size),
                int(max_model_len),
                int(model_runner._PAD_SLOT_ID),
            )

        draft_tok0, next_hidden, next_pos, last_qsa_pos, draft_qsa_load = self._fused_step0_fn(
            target_token_ids,
            target_positions,
            target_hidden_states,
            last_token_indices,
            qsa_bt0,
            qsa_pos0,
            slot_map0,
            q_load0,
            q_store0,
            int(block_size),
        )
        if num_speculative_tokens == 1:
            return draft_tok0.to(torch.int64).view(-1, 1)
        if skip_extra_drafts:
            return draft_tok0.to(torch.int64).view(-1, 1).expand(-1, num_speculative_tokens).contiguous()

        batch_size = int(last_token_indices.shape[0])
        scratch_base = int(self.model._draft_ring_scratch_base)
        draft_qsa_scratch = self._get_scratch_slots(batch_size, target_hidden_states.device) if scratch_base > 0 else q_load0

        # With fixed-width qsa_bt0 containing all allocated blocks (including lookahead across
        # block boundaries) and the on-device `phys_blk > 0` safety guard, 100% of extra draft
        # steps execute via _fused_step_next_hpu_fn with zero CPU sync and zero fallback graph.
        pad_slot_id = int(model_runner._PAD_SLOT_ID)
        cur_tok = draft_tok0
        cur_pos = next_pos
        cur_hidden = next_hidden
        cur_qsa_pos = last_qsa_pos
        draft_list = [draft_tok0]
        for step_i in range(num_speculative_tokens - 1):
            step_load = draft_qsa_load if step_i == 0 else draft_qsa_scratch
            cur_tok, cur_hidden, cur_pos, cur_qsa_pos, pair_toks = self._fused_step_next_hpu_fn(
                cur_tok,
                cur_pos,
                cur_hidden,
                cur_qsa_pos,
                qsa_bt0,
                step_load,
                draft_qsa_scratch,
                int(block_size),
                int(max_model_len),
                pad_slot_id,
            )
            if num_speculative_tokens == 2:
                return pair_toks
            draft_list.append(cur_tok)
        return torch.stack(draft_list, dim=1).to(torch.int64)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    @torch._dynamo.disable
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
        adapter = getattr(self, "_direct_adapter", None)
        if (
            adapter is not None
            and adapter.cfg.mtp.enabled
            and input_ids is not None
            and hidden_states is not None
            and inputs_embeds is None
            and intermediate_tensors is None
            and attn_metadata is not None
            and not getattr(attn_metadata, "is_prompt", False)
        ):
            qsa_meta = self.model._build_qsa_step_meta(attn_metadata, hidden_states.device)
            if qsa_meta is not None:
                qsa_bt, qsa_pos, slot_map, q_load, q_store, _hi, _ip, _bs = qsa_meta
                act_blks_t = getattr(attn_metadata, "qsa_max_active_blks_cpu", None)
                active_blks = int(act_blks_t.item()) if act_blks_t is not None else int(qsa_bt.shape[1])
                res = self._try_direct_mtp_step(
                    input_ids,
                    positions,
                    hidden_states,
                    qsa_bt,
                    qsa_pos,
                    slot_map,
                    q_load,
                    q_store,
                    active_blks,
                    logits_out=None,
                )
                if res is not None:
                    return res
        if adapter is not None:
            adapter.decode_engine.mark_sram_weights_dirty()
        return self.model(
            input_ids=input_ids,
            positions=positions,
            hidden_states=hidden_states,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            attn_metadata=attn_metadata,
            spec_step_idx=spec_step_idx,
        )

    @torch._dynamo.disable
    def compute_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor | None:
        adapter = getattr(self, "_direct_adapter", None)
        if (
            adapter is not None
            and adapter._lm_head_f8 is not None
            and hidden_states.device.type == "hpu"
            and hidden_states.ndim == 2
            and 1 <= int(hidden_states.shape[0]) <= 64
            and get_tensor_model_parallel_world_size() == 1
            and getattr(self.logits_processor, "soft_cap", None) is None
            and float(getattr(self.logits_processor, "scale", 1.0)) == 1.0
        ):
            h_bf = hidden_states.to(torch.bfloat16).contiguous()
            torch.hpu.synchronize()
            return adapter.run_lm_head(h_bf)
        if adapter is not None:
            adapter.decode_engine.mark_sram_weights_dirty()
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


def prepare_qwen4_caches(
    model: nn.Module,
    block_size: int = 128,
    max_shadow_blks: int | None = None,
) -> int:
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
            tpc_gdn_enabled = 0
            gids = [0] * len(m.layers)
            ple_refs: dict[int, HpuQwen4MoePLELayer] = {}
            qsa_rotary_ref: nn.Module | None = None
            for idx, layer in enumerate(m.layers):
                orig = getattr(layer, "_orig_mod", layer)
                if getattr(orig, "layer_type", "") == "linear_attention" and hasattr(orig, "linear_attn"):
                    gid = int(getattr(orig.linear_attn, "cache_group_id_cpu", 0))
                    gids[idx] = gid
                    if hasattr(orig.linear_attn, "prepare_tpc_gdn") and orig.linear_attn.prepare_tpc_gdn():
                        tpc_gdn_enabled += 1
                if hasattr(orig, "self_attn") and isinstance(orig.self_attn, HpuQwen4MoeQSAAttention):
                    if orig.self_attn.bind_qsa_caches(block_size=block_size, max_shadow_blks=max_shadow_blks):
                        bound += 1
                    if qsa_rotary_ref is None:
                        qsa_rotary_ref = orig.self_attn.rotary_emb
                ple = getattr(orig, "ple", None)
                if ple is not None:
                    dev = ple.conv1d.weight.device
                    dtype = ple.conv1d.weight.dtype
                    ple_hpu, ple_conv_tpc = ple.prepare_tpc_ple(dev, dtype)
                    ple_refs[idx] = ple
                    if ple_hpu or ple_conv_tpc:
                        logger.info(
                            "Prepared Qwen4 Layer %d TPC PLE: on_device_hpu_ple=%s, tpc_dilated_conv=%s",
                            idx,
                            ple_hpu,
                            ple_conv_tpc,
                        )

            m._layer_gdn_gid = gids
            m._ple_refs = ple_refs
            m._qsa_rotary_ref = qsa_rotary_ref
            m._caches_prepared = bound > 0
            total_bound += bound
            tpc_qsa_count = sum(
                1
                for layer in m.layers
                if isinstance(getattr(getattr(layer, "_orig_mod", layer), "self_attn", None), HpuQwen4MoeQSAAttention)
                and getattr(layer, "_orig_mod", layer).self_attn.indexer._use_packed_layout
            )
            logger.info(
                "Prepared Qwen4 zero-break caches: %d QSA layers bound (%d TPC Layout-B), %d PLE layers ready, %d GDN TPC-C layers active",
                bound,
                tpc_qsa_count,
                len(ple_refs),
                tpc_gdn_enabled,
            )
        elif isinstance(m, HpuQwen4MoeMultiTokenPredictor):
            mtp_bound = 0
            scratch_reserve = 64
            for layer in m.layers:
                orig = getattr(layer, "_orig_mod", layer)
                if hasattr(orig, "self_attn") and isinstance(orig.self_attn, HpuQwen4MoeQSAAttention):
                    sa = orig.self_attn
                    if sa.bind_qsa_caches(block_size=block_size, enable_fp8_shadow=False):
                        base_slots = sa._get_num_gdn_slots()
                        if sa._key_cache is not None:
                            num_kv_blks = sa._key_cache.shape[0] // int(block_size)
                            sa.indexer.ensure_caches(
                                num_kv_blocks=num_kv_blks,
                                block_size=int(block_size),
                                num_state_slots=base_slots + scratch_reserve,
                                device=sa._key_cache.device,
                                dtype=torch.bfloat16 if sa._key_cache.dtype == torch.float8_e4m3fn else sa._key_cache.dtype,
                            )
                        m._gdn_cache_group_id_cpu = int(sa.gdn_cache_group_id_cpu)
                        m._draft_ring_scratch_base = base_slots
                        if m._qsa_rotary_ref is None:
                            m._qsa_rotary_ref = sa.rotary_emb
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
