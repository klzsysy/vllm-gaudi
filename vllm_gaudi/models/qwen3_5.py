import os
import torch
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.forward_context import get_forward_context

from vllm_gaudi.ops.causal_conv1d_pytorch import (
    hpu_causal_conv1d_fn,
    hpu_causal_conv1d_update,
    hpu_causal_conv1d_update_spec,
)
from vllm_gaudi.ops.hpu_gdn_pytorch import (
    hpu_chunk_gated_delta_rule,
    hpu_fused_gdn_gating,
    hpu_fused_recurrent_gated_delta_rule,
    hpu_fused_recurrent_gated_delta_rule_spec,
)
from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc
from vllm_gaudi.v1.attention.backends.hpu_attn import real_decode_request_count


def _save_ssm_state(core_attn_out, final_state, ssm_state, state_indices, pack_tpc_4x16: bool = False):
    """Persist GDN final_state into ssm_state cache for chunked prefill.

    Must be @torch._dynamo.disable because HPU torch.compile silently
    drops in-place index_copy_ to aliased state tensors.  Returns
    core_attn_out as a pass-through so the compiled graph consumes
    the call — HPU drops dynamo-disabled calls whose results are unused.
    """
    safe_si = torch.remainder(state_indices, ssm_state.shape[0]).long()
    to_save = final_state.to(device=ssm_state.device, dtype=ssm_state.dtype)
    if pack_tpc_4x16:
        vh = to_save.shape[1]
        to_save = qtpc.pack_gdn_state_vk(to_save).view(-1, vh, 128, 128)
    ssm_state.index_copy_(0, safe_si, to_save)
    return core_attn_out


class HPUGatedDeltaNetAttention(QwenGatedDeltaNetAttention):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # cache_group_idx: set later by model runner for hybrid cache
        # lookup.  Stored as tensor so torch.compile treats it as dynamic.
        self.cache_group_idx = None
        self.cache_group_id_cpu: int = 0

        # mamba_chunk_size: use explicit config value or default to 128
        # for HPU bucket alignment.
        hf_text_config = getattr(self.model_config, "hf_text_config", None)
        has_explicit = (hf_text_config is not None and (getattr(hf_text_config, "mamba_chunk_size", None) is not None
                                                        or getattr(hf_text_config, "chunk_size", None) is not None))
        self.mamba_chunk_size = (self.model_config.get_mamba_chunk_size() if has_explicit else 128)

        self.qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
        self.z_size = self.value_dim // self.tp_size

        # Optional Gaudi2 TPC-C fast decode buffers (populated by prepare_tpc_gdn()).
        self._use_tpc_gdn: bool = False
        self._tpc_kh: int = self.num_k_heads // self.tp_size
        self._tpc_vh: int = self.num_v_heads // self.tp_size
        self._tpc_has_bias: int = 0
        self._tpc_gate_is_sigmoid: int = 0
        self.register_buffer("_tpc_conv_w_t", None, persistent=False)
        self.register_buffer("_tpc_conv_bias", None, persistent=False)
        self.register_buffer("_tpc_g_decay", None, persistent=False)
        self.register_buffer("_tpc_dt_bias", None, persistent=False)
        self.register_buffer("_tpc_gdn_nw", None, persistent=False)
        self.register_buffer("_prefill_fp8_qkvz_w", None, persistent=False)
        self.register_buffer("_prefill_fp8_qkvz_s", None, persistent=False)

    def prepare_prefill_fp8_proj(self) -> bool:
        """Populate dual-precision Gaudi2-safe scalar-FP8 prefill buffer for in_proj_qkvz."""
        if getattr(self, "_prefill_fp8_qkvz_w", None) is not None:
            return True
        if (
            os.environ.get("VLLM_QWEN4_PREFILL_FP8_PROJ", "1") == "0"
            or not hasattr(self, "in_proj_qkvz")
            or not hasattr(self.in_proj_qkvz, "weight")
            or self.in_proj_qkvz.weight.device.type != "hpu"
            or self.in_proj_qkvz.weight.dtype != torch.bfloat16
            or getattr(self.in_proj_qkvz, "bias", None) is not None
            or hasattr(self.in_proj_qkvz, "lora_a_stacked")
            or self.tp_size != 1
        ):
            return False
        dev = self.in_proj_qkvz.weight.device
        with torch.no_grad():
            w_f32 = self.in_proj_qkvz.weight.detach().float()
            w_s = ((w_f32.abs().max() + 1e-8) * (1.0 / 224.0)).reshape(1).to(dtype=torch.float32, device=dev)
            self._prefill_fp8_qkvz_w = (
                (w_f32 / w_s.to(w_f32.device)).clamp(-224.0, 224.0).to(dtype=torch.float8_e4m3fn, device=dev).contiguous()
            )
            self._prefill_fp8_qkvz_s = w_s.contiguous()
        return True

    def prepare_tpc_gdn(self) -> bool:
        """Enable fused Gaudi2 TPC-C GDN decode kernels when shapes & dtypes match."""
        if not qtpc.available:
            self._use_tpc_gdn = False
            return False
        norm_act = getattr(self.norm, "activation", "swish")
        if (
            self.gqa_interleaved_layout
            or float(getattr(self, "beta_scale", 1.0)) != 1.0
            or self.head_k_dim != 128
            or self.head_v_dim != 128
            or (self.qkv_size % 128) != 0
            or self.conv1d.weight.shape[2] != 4
            or self.activation not in ("silu", "swish")
            or not getattr(self.norm, "norm_before_gate", True)
            or norm_act not in ("silu", "swish", "sigmoid")
            or getattr(self.norm, "group_size", None) not in (None, self.head_v_dim)
        ):
            self._use_tpc_gdn = False
            return False
        self._tpc_gate_is_sigmoid = 1 if norm_act == "sigmoid" else 0
        kv = getattr(self, "kv_cache", None)
        if not kv or len(kv) < 2 or kv[0] is None or kv[1] is None:
            self._use_tpc_gdn = False
            return False
        conv_st, ssm_st = kv[0], kv[1]
        if (
            conv_st.device.type != "hpu"
            or conv_st.dtype != torch.bfloat16
            or ssm_st.dtype not in (torch.bfloat16, torch.float32)
            or conv_st.shape[1] < 3
            or ssm_st.ndim != 4
            or ssm_st.shape[1] != self._tpc_vh
            or ssm_st.shape[2] != 128
            or ssm_st.shape[3] != 128
        ):
            self._use_tpc_gdn = False
            return False

        dev = conv_st.device
        with torch.no_grad():
            self._tpc_conv_w_t = (
                self.conv1d.weight.detach().view(self.qkv_size, 4).to(device=dev, dtype=torch.float32).transpose(0, 1).contiguous()
            )
            if self.conv1d.bias is not None:
                self._tpc_conv_bias = self.conv1d.bias.detach().to(device=dev, dtype=torch.float32).contiguous()
                self._tpc_has_bias = 1
            else:
                self._tpc_conv_bias = torch.zeros(1, dtype=torch.float32, device=dev)
                self._tpc_has_bias = 0
            self._tpc_g_decay = (-torch.exp(self.A_log.detach().to(device=dev, dtype=torch.float32))).contiguous()
            self._tpc_dt_bias = self.dt_bias.detach().to(device=dev, dtype=torch.float32).contiguous()
            self._tpc_gdn_nw = self.norm.weight.detach().to(device=dev, dtype=torch.float32).contiguous()
        self.prepare_prefill_fp8_proj()
        self._use_tpc_gdn = True
        return True

    def rearrange_mixed_qkv(self, mixed_qkv, *, contiguous: bool = True):
        """Pure-torch rearrange – avoids einops graph breaks on HPU."""
        if mixed_qkv is None:
            return None, None, None
        query, key, value = torch.split(
            mixed_qkv,
            [
                self.key_dim // self.tp_size,
                self.key_dim // self.tp_size,
                self.value_dim // self.tp_size,
            ],
            dim=-1,
        )
        query = query.reshape(1, query.size(0), -1, self.head_k_dim)
        key = key.reshape(1, key.size(0), -1, self.head_k_dim)
        value = value.reshape(1, value.size(0), -1, self.head_v_dim)
        if contiguous:
            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()
        return query, key, value

    def _select_cache_group(self, indices):
        if indices is not None and indices.dim() > 1:
            cg = self.cache_group_idx
            assert cg is not None
            indices = indices.index_select(0, cg.view(1)).squeeze(0)
        return indices

    def _resolve_state_indices(self, attn_metadata):
        """Slot to READ the incoming recurrent state from (last computed block)."""
        return self._select_cache_group(attn_metadata.load_indices_tensor)

    def _resolve_store_indices(self, attn_metadata):
        """Slot to WRITE the outgoing recurrent state to (last scheduled block).

        With prefix caching off the runner sets ``load_indices_tensor`` and
        ``store_indices_tensor`` to the same thing, so this used to be assumed
        identical to the load slot. With prefix caching on they differ: load is
        ``block_idx_last_computed_token`` while store is
        ``block_idx_last_scheduled_token``. Writing the final state to the load
        slot then leaves the block the next step reads from never written, which
        corrupts generation for any prompt spanning more than one mamba block.
        """
        store = getattr(attn_metadata, "store_indices_tensor", None)
        if store is None:
            return self._resolve_state_indices(attn_metadata)
        return self._select_cache_group(store)

    @torch._dynamo.disable
    def _extract_metadata(self, num_tokens):
        """Extract forward-context metadata into plain tensors in one clean break."""
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            return (False, None, None, None, None, None, None, 0, 0, 0, 0, None, None, None, None)

        is_prompt = bool(getattr(attn_metadata, "is_prompt", False))
        state_indices = self._resolve_state_indices(attn_metadata)
        store_indices = self._resolve_store_indices(attn_metadata)
        spec_store_indices = getattr(attn_metadata, "mamba_spec_store_indices", None)
        spec_load_indices = getattr(attn_metadata, "mamba_spec_load_indices", None)
        if spec_store_indices is not None:
            spec_store_indices = self._select_cache_group(spec_store_indices)
            spec_load_indices = self._select_cache_group(spec_load_indices)

        conv_state = self.kv_cache[0]
        ssm_state = self.kv_cache[1]

        query_start_loc = attn_metadata.query_start_loc_p
        has_initial_state = getattr(attn_metadata, "has_initial_states_p", None)
        padding_mask_flat = getattr(attn_metadata, "padding_mask_flat", None)

        if not is_prompt:
            # Real (non-padded) decode request count. HPU decode bucketing
            # pads the batch to the bucket size, so state_indices.numel()
            # (and query_start_loc.numel() - 1) count PADDED rows, not
            # requests, whenever the batch is not full. Prefer the exact
            # host count shipped on the attention metadata; the resolution
            # order and fallback semantics live in real_decode_request_count.
            num_decodes = real_decode_request_count(
                state_indices=state_indices,
                query_start_loc=query_start_loc,
                num_tokens=num_tokens,
                shipped_count=getattr(attn_metadata, "num_real_input_reqs", None),
            )
        else:
            num_decodes = 0

        mamba_block_size = (self.cache_config.mamba_block_size if is_prompt else 0)

        # Prefill-specific metadata (Python ints for torch.compile)
        prefill_num_seqs = 0
        prefill_seq_len = 0
        initial_state = None
        if is_prompt and state_indices is not None:
            prefill_num_seqs = int(state_indices.numel())
            prefill_seq_len = (num_tokens // prefill_num_seqs if prefill_num_seqs > 0 else 0)
            initial_state = ssm_state[state_indices].contiguous()
            if self._use_tpc_gdn:
                initial_state = qtpc.unpack_gdn_state_vk(initial_state, self._tpc_vh)
            if has_initial_state is not None:
                # Select instead of multiply: 0 * NaN/Inf cannot discard
                # non-finite cache rows for requests without initial state.
                # Block 0 is the reserved null block (BlockPool.null_block);
                # its state is never legitimate, so zero it even when
                # has_initial_state is True (prefix-cache-hit request whose
                # load index resolves to a null-filled block-table entry).
                keep = (has_initial_state.bool().view(-1) & (state_indices.reshape(-1) != 0))
                initial_state = torch.where(keep.view(-1, 1, 1, 1), initial_state, torch.zeros_like(initial_state))

        return (is_prompt, conv_state, ssm_state, state_indices, query_start_loc, has_initial_state, padding_mask_flat,
                num_decodes, mamba_block_size, prefill_num_seqs, prefill_seq_len, initial_state, store_indices,
                spec_load_indices, spec_store_indices)

    def forward(
        self,
        hidden_states: torch.Tensor,
        gdn_step_meta: tuple | None = None,
    ) -> torch.Tensor:
        """HPU compile-friendly GDN forward.

        Bypasses the upstream ``gdn_attention_core`` custom-op and
        drives the HPU conv1d + GDN kernels directly with
        ``HPUAttentionMetadataV1``.

        When ``gdn_step_meta`` is pre-extracted once at the model boundary,
        the entire decode layer runs with zero graph breaks inside
        ``torch.compile``.
        """
        orig_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        num_tokens = hidden_states.size(0)

        if gdn_step_meta is not None:
            if len(gdn_step_meta) >= 11:
                (is_prompt, state_indices, store_indices, query_start_loc, has_initial_state, padding_mask_flat,
                 mamba_block_size, prefill_num_seqs, prefill_seq_len, spec_load_indices,
                 spec_store_indices) = gdn_step_meta
            else:
                (is_prompt, state_indices, store_indices, query_start_loc, has_initial_state, padding_mask_flat,
                 mamba_block_size, prefill_num_seqs, prefill_seq_len) = gdn_step_meta
                spec_load_indices = None
                spec_store_indices = None
            conv_state = self.kv_cache[0]
            ssm_state = self.kv_cache[1]
            initial_state = None
            if is_prompt and state_indices is not None:
                initial_state = ssm_state.index_select(0, state_indices.long()).contiguous()
                if self._use_tpc_gdn:
                    initial_state = qtpc.unpack_gdn_state_vk(initial_state, self._tpc_vh)
                if has_initial_state is not None:
                    keep = (has_initial_state.bool().view(-1) & (state_indices.reshape(-1) != 0))
                    initial_state = torch.where(keep.view(-1, 1, 1, 1), initial_state, torch.zeros_like(initial_state))
        else:
            # Fallback metadata extraction (single dynamo-disabled break)
            (is_prompt, conv_state, ssm_state, state_indices, query_start_loc, has_initial_state, padding_mask_flat,
             _num_decodes, mamba_block_size, prefill_num_seqs, prefill_seq_len, initial_state,
             store_indices, spec_load_indices, spec_store_indices) = self._extract_metadata(num_tokens)

        # === Part 1: Input Projection ================================
        b: torch.Tensor | None = None
        a: torch.Tensor | None = None
        if hasattr(self, 'in_proj_qkv'):
            # LoRA path (Qwen3.5 only): separate in_proj_qkv and in_proj_z
            mixed_qkv, _ = self.in_proj_qkv(hidden_states)
            ba, _ = self.in_proj_ba(hidden_states)
            z, _ = self.in_proj_z(hidden_states)
            z = z.reshape(z.size(0), -1, self.head_v_dim)
        else:
            prefill_fp8_w = getattr(self, "_prefill_fp8_qkvz_w", None)
            prefill_fp8_s = getattr(self, "_prefill_fp8_qkvz_s", None)
            if (
                is_prompt
                and num_tokens >= 1024
                and prefill_fp8_w is not None
                and prefill_fp8_s is not None
                and hidden_states.device.type == "hpu"
                and not hasattr(self.in_proj_qkvz, "lora_a_stacked")
            ):
                x_s = ((hidden_states.abs().max() + 1e-8) * (1.0 / 224.0)).float().reshape(1)
                x_f8 = torch.ops.hpu.cast_to_fp8_v2(
                    hidden_states, 1.0 / x_s, False, False, torch.float8_e4m3fn
                )[0]
                mixed_qkvz = torch.ops.hpu.fp8_gemm_v2(
                    A=x_f8,
                    trans_A=False,
                    B=prefill_fp8_w,
                    trans_B=True,
                    D=None,
                    out_dtype=hidden_states.dtype,
                    A_scale_inv=x_s,
                    B_scale_inv=prefill_fp8_s,
                    bias=None,
                    accumulate=False,
                )
            else:
                mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
            ba, _ = self.in_proj_ba(hidden_states)

            if self.gqa_interleaved_layout:
                # Qwen3-Next: unpack the interleaved GQA layout
                query, key, value, z, b, a = self.fix_query_key_value_ordering(mixed_qkvz, ba)
                # Pure-torch flatten instead of einops rearrange (graph breaks)
                query = query.reshape(query.size(0), -1)
                key = key.reshape(key.size(0), -1)
                value = value.reshape(value.size(0), -1)
                mixed_qkv = torch.cat((query, key, value), dim=-1)
            else:
                # Qwen3.5: weights already in [q, k, v, z] and [b, a] order
                mixed_qkv, z = mixed_qkvz.split([self.qkv_size, self.z_size], dim=-1)
                z = z.reshape(z.size(0), -1, self.head_v_dim)

        if conv_state is None:
            # No attn_metadata — skip core attention (profile run)
            core_attn_out = torch.zeros(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
        elif is_prompt:
            # === Part 2a: Prefill ====================================
            if b is None or a is None:
                b, a = ba.chunk(2, dim=-1)
                b = b.contiguous()
                a = a.contiguous()
            if (padding_mask_flat is not None and padding_mask_flat.numel() == num_tokens):
                token_mask_flat = padding_mask_flat.view(-1, 1).to(dtype=mixed_qkv.dtype)
                mixed_qkv = mixed_qkv * token_mask_flat
            else:
                token_mask_flat = None

            g, beta = hpu_fused_gdn_gating(self.A_log, a, b, self.dt_bias)

            conv_weights = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
            mixed_qkv_conv = hpu_causal_conv1d_fn(
                x=mixed_qkv.transpose(0, 1),
                weight=conv_weights,
                bias=self.conv1d.bias,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=has_initial_state,
                cache_indices=store_indices,
                block_idx_first_scheduled_token=None,
                block_idx_last_scheduled_token=None,
                # Read the incoming state from the load slot while cache_indices
                # writes the outgoing state to the store slot.
                initial_state_idx=state_indices,
                query_start_loc=query_start_loc,
                block_size_to_align=mamba_block_size,
                num_computed_tokens=None,
                metadata=None,
                is_prompt=True,
            ).transpose(0, 1)

            if token_mask_flat is not None:
                mixed_qkv_conv = mixed_qkv_conv * token_mask_flat

            query, key, value = self.rearrange_mixed_qkv(
                mixed_qkv_conv,
                contiguous=(mixed_qkv_conv.device.type != "hpu"),
            )

            if token_mask_flat is not None:
                token_mask_h = token_mask_flat.view(1, -1, 1).to(dtype=g.dtype)
                g = g * token_mask_h
                beta = beta * token_mask_h

            core_attn_out_result, final_state = hpu_chunk_gated_delta_rule(
                q=query,
                k=key,
                v=value,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                chunk_size=self.mamba_chunk_size,
                prefill_num_seqs=prefill_num_seqs,
                prefill_seq_len=prefill_seq_len,
            )
            # State save in dynamo-disabled wrapper — index_copy_ is
            # silently dropped by HPU torch.compile on aliased tensors.
            core_attn_out_result = _save_ssm_state(
                core_attn_out_result,
                final_state,
                ssm_state,
                store_indices,
                pack_tpc_4x16=self._use_tpc_gdn,
            )

            non_spec_out = core_attn_out_result.squeeze(0)
            if non_spec_out.shape[0] == num_tokens:
                core_attn_out = non_spec_out
            else:
                core_attn_out = torch.zeros(
                    (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                core_attn_out[:non_spec_out.shape[0]] = non_spec_out

        else:
            # === Part 2b: Decode =====================================
            if (
                self._use_tpc_gdn
                and not hasattr(self, "in_proj_qkv")
                and hidden_states.dtype == torch.bfloat16
            ):
                num_slots = ssm_state.shape[0]
                if spec_store_indices is not None and spec_load_indices is not None:
                    bsz_tpc, seq_len_tpc = spec_store_indices.shape
                    load_idx_i32 = spec_load_indices.reshape(bsz_tpc).to(torch.int32)
                    store_idx_flat_l = torch.remainder(
                        spec_store_indices.reshape(bsz_tpc * seq_len_tpc).long(), num_slots
                    )
                else:
                    bsz_tpc = state_indices.numel()
                    seq_len_tpc = 1
                    load_idx_i32 = state_indices.reshape(bsz_tpc).to(torch.int32)
                    store_idx_flat_l = torch.remainder(store_indices.reshape(bsz_tpc).long(), num_slots)

                if 1 <= seq_len_tpc <= 8 and (bsz_tpc * seq_len_tpc) == num_tokens:
                    mixed_qkv_conv, conv_post = qtpc.gdn_conv_silu(
                        mixed_qkv.contiguous(),
                        conv_state,
                        self._tpc_conv_w_t,
                        self._tpc_conv_bias,
                        load_idx_i32,
                        seq_len_tpc,
                        self._tpc_has_bias,
                    )
                    conv_state.index_copy_(0, store_idx_flat_l, conv_post)

                    if ssm_state.dtype == torch.bfloat16:
                        ssm_packed = ssm_state.view(num_slots, self._tpc_vh * 8, 16, 128)
                    else:
                        ssm_packed = ssm_state.view(num_slots, self._tpc_vh * 8, 32, 64)
                    ssm_post, normed_out = qtpc.gdn_rec_norm(
                        ssm_packed,
                        mixed_qkv_conv,
                        ba.contiguous(),
                        z.reshape(num_tokens, self.z_size).contiguous(),
                        self._tpc_g_decay,
                        self._tpc_dt_bias,
                        self._tpc_gdn_nw,
                        load_idx_i32,
                        seq_len_tpc,
                        self._tpc_kh,
                        self._tpc_vh,
                        128,
                        float(self.norm.eps),
                        self._tpc_gate_is_sigmoid,
                    )
                    ssm_state.index_copy_(0, store_idx_flat_l, ssm_post.view(-1, self._tpc_vh, 128, 128))
                    output, _ = self.out_proj(normed_out)
                    return output.view(orig_shape)

            core_attn_out = torch.zeros(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            if b is None or a is None:
                b, a = ba.chunk(2, dim=-1)
                b = b.contiguous()
                a = a.contiguous()

            # NOTE: the conv/GDN decode kernels below are row-aligned: they
            # expect one cache index per PADDED batch row and route pad rows
            # to the reserved terminal cache row themselves (remainder
            # routing in ops/causal_conv1d_pytorch.py and
            # ops/hpu_gdn_pytorch.py); only pad-row outputs are discarded.
            # num_decodes is the real request count and deliberately does
            # not trim these kernel arguments -- slicing them to the real
            # count would break the kernels' row-alignment contract under
            # bucket padding.
            g, beta = hpu_fused_gdn_gating(self.A_log, a, b, self.dt_bias)

            conv_weights = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
            if spec_store_indices is not None and spec_load_indices is not None:
                mixed_qkv_conv = hpu_causal_conv1d_update_spec(
                    x=mixed_qkv,
                    conv_state=conv_state,
                    weight=conv_weights,
                    bias=self.conv1d.bias,
                    activation=self.activation,
                    spec_load_indices=spec_load_indices,
                    spec_store_indices=spec_store_indices,
                )
                query, key, value = self.rearrange_mixed_qkv(
                mixed_qkv_conv,
                contiguous=(mixed_qkv_conv.device.type != "hpu"),
            )
                core_attn_out_result, _ = hpu_fused_recurrent_gated_delta_rule_spec(
                    q=query,
                    k=key,
                    v=value,
                    g=g,
                    beta=beta,
                    initial_state=ssm_state,
                    spec_load_indices=spec_load_indices,
                    spec_store_indices=spec_store_indices,
                    use_qk_l2norm_in_kernel=True,
                )
            else:
                mixed_qkv_conv = hpu_causal_conv1d_update(
                    x=mixed_qkv,
                    conv_state=conv_state,
                    weight=conv_weights,
                    bias=self.conv1d.bias,
                    activation=self.activation,
                    conv_state_indices=state_indices,
                    block_idx_last_scheduled_token=None,
                    initial_state_idx=None,
                    query_start_loc=query_start_loc,
                    validate_data=False,
                    # Read from the load slot, write to the store slot: they differ on
                    # the step whose token opens a new mamba block.
                    # Row-aligned kernels: one cache index per padded batch row.
                    store_cache_indices=store_indices,
                )

                query, key, value = self.rearrange_mixed_qkv(
                mixed_qkv_conv,
                contiguous=(mixed_qkv_conv.device.type != "hpu"),
            )

                core_attn_out_result, _ = \
                    hpu_fused_recurrent_gated_delta_rule(
                        q=query, k=key, v=value, g=g, beta=beta,
                        initial_state=ssm_state,
                        inplace_final_state=True,
                        cu_seqlens=query_start_loc,
                        ssm_state_indices=state_indices,
                        use_qk_l2norm_in_kernel=True,
                        ssm_store_indices=store_indices,
                    )

            non_spec_out = core_attn_out_result.squeeze(0)
            if non_spec_out.shape[0] == core_attn_out.shape[0]:
                core_attn_out.copy_(non_spec_out)
            else:
                n = min(non_spec_out.shape[0], core_attn_out.shape[0])
                core_attn_out[:n] = non_spec_out[:n]

        # === Part 3: Output Projection ===============================
        z_shape_og = z.shape
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        norm_act = getattr(self.norm, "activation", "swish")
        if (
            core_attn_out.device.type == "hpu"
            and core_attn_out.dtype == torch.bfloat16
            and core_attn_out.shape[0] >= 4096
            and getattr(self.norm, "norm_before_gate", False)
            and getattr(self.norm, "group_size", None) is None
            and getattr(self.norm, "bias", None) is None
            and norm_act in ("swish", "silu", "sigmoid")
            and os.environ.get("VLLM_QWEN4_FAST_GDN_NORM", "1") != "0"
        ):
            nw = self.norm.weight.to(core_attn_out.dtype)
            yn = torch.ops.hpu.rms_norm_fast(core_attn_out, nw, float(self.norm.eps))[0]
            gate = torch.sigmoid(z) if norm_act == "sigmoid" else torch.nn.functional.silu(z)
            core_attn_out = yn * gate
        else:
            core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = core_attn_out.flatten(-2)

        output, _ = self.out_proj(core_attn_out)
        # Restore caller's original layout (2-D flat or 3-D [B, L, H]) so
        # the residual add in the decoder layer stays shape-consistent.
        return output.view(orig_shape)


# Replace the class in the upstream modules so that both Qwen3-Next and
# Qwen3.5 model definitions instantiate HPUGatedDeltaNetAttention.
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as _gdn_module  # noqa: E402
import vllm.model_executor.models.qwen3_next as _qwen3_next_module  # noqa: E402
import vllm.model_executor.models.qwen3_5 as _qwen3_5_module  # noqa: E402

_gdn_module.QwenGatedDeltaNetAttention = HPUGatedDeltaNetAttention
_qwen3_next_module.QwenGatedDeltaNetAttention = HPUGatedDeltaNetAttention
_qwen3_5_module.QwenGatedDeltaNetAttention = HPUGatedDeltaNetAttention
