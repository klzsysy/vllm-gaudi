# SPDX-License-Identifier: Apache-2.0
"""Bridge between live PyTorch HPU Qwen4-35B-A3B models and the Direct 3-Engine C++ runtime."""
from __future__ import annotations

import time
from typing import Any

import torch

from . import (
    get_runtime,
    kernel_build_dir,
    load_direct_ext,
    tensor_device_ptr,
)


def _hpu_ptr(t: torch.Tensor | None) -> int:
    if t is None:
        return 0
    return int(tensor_device_ptr(t))


def _extract_fp8_or_quant(
    mod: Any,
    fp8_dense: Any,
    keep_alive: list[torch.Tensor],
    fp8_max: float = 224.0,
    native_f8: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return contiguous (weight_fp8 [N, K], scale_f32 [N]) on HPU."""
    w = mod.weight.detach()
    if w.dtype == torch.float8_e4m3fn and hasattr(mod, "weight_scale_inv"):
        w_f8 = w.contiguous()
        w_sc = mod.weight_scale_inv.detach().to(dtype=torch.float32).contiguous()
        if w_f8 is not w:
            keep_alive.append(w_f8)
        if w_sc is not mod.weight_scale_inv:
            keep_alive.append(w_sc)
        return w_f8, w_sc

    w_bf16 = w.to(dtype=torch.bfloat16).contiguous()
    n, k = w_bf16.shape
    w_f8 = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=w_bf16.device)
    w_sc = torch.empty((n,), dtype=torch.float32, device=w_bf16.device)
    torch.hpu.synchronize()
    fp8_dense.quantize_weight_fp8(
        _hpu_ptr(w_bf16),
        _hpu_ptr(w_f8),
        _hpu_ptr(w_sc),
        n,
        k,
        fp8_max,
        native_f8,
    )
    keep_alive.append(w_f8)
    keep_alive.append(w_sc)
    return w_f8, w_sc


def _fuse_fp8_rows(
    parts: list[tuple[torch.Tensor, torch.Tensor]],
    pad_to_rows: int,
    keep_alive: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate per-row FP8 weights & scales along dim 0 and zero-pad rows if needed."""
    dev = parts[0][0].device
    k = parts[0][0].shape[1]
    total_n = sum(p[0].shape[0] for p in parts)
    out_n = max(total_n, pad_to_rows)
    w_cat = torch.zeros((out_n, k), dtype=torch.float8_e4m3fn, device=dev)
    sc_cat = torch.ones((out_n,), dtype=torch.float32, device=dev)
    off = 0
    for wf, ws in parts:
        n = wf.shape[0]
        w_cat[off : off + n].copy_(wf)
        sc_cat[off : off + n].copy_(ws)
        off += n
    if off < out_n:
        sc_cat[off:out_n].zero_()
    keep_alive.append(w_cat)
    keep_alive.append(sc_cat)
    return w_cat, sc_cat


def _release_bf16_weight(mod: Any) -> int:
    """Free a quantized BF16 linear module's redundant HPU weight storage; returns bytes freed."""
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor) and w.numel() > 0 and w.dtype == torch.bfloat16 and w.device.type == "hpu":
        freed = int(w.numel() * w.element_size())
        w.data = torch.empty(0, dtype=w.dtype, device=w.device)
        return freed
    return 0


def _clear_stage0_buffer(mod: Any, attr: str) -> int:
    t = getattr(mod, attr, None)
    if isinstance(t, torch.Tensor) and t.numel() > 0 and t.device.type == "hpu":
        freed = int(t.numel() * t.element_size())
        setattr(mod, attr, None)
        return freed
    return 0


def _prequant_hc(
    hc_mod: Any,
    fp8_dense: Any,
    cache: dict[tuple[int, str], Any],
    keep_alive: list[torch.Tensor],
    fp8_max: float,
    release_bf16: bool,
) -> int:
    """Pre-quantize one HpuGatedResidual mixer into Direct FP8 and optionally free BF16 weights."""
    freed = 0
    dev = hc_mod.hc_norm.weight.device
    norm_p1 = (1.0 + hc_mod.hc_norm.weight.detach().float()).to(
        dtype=torch.bfloat16, device=dev
    ).contiguous()
    tmp_ka: list[torch.Tensor] = []
    w_dn_f8, w_dn_sc = _extract_fp8_or_quant(hc_mod.input_mix_weight_down, fp8_dense, tmp_ka, fp8_max)
    parts: list[tuple[torch.Tensor, torch.Tensor]] = [(w_dn_f8, w_dn_sc)]
    has_inj = getattr(hc_mod, "use_combine", False) and hasattr(hc_mod, "block_inject_weight")
    if has_inj:
        w_inj_f8, w_inj_sc = _extract_fp8_or_quant(hc_mod.block_inject_weight, fp8_dense, tmp_ka, fp8_max)
        parts.append((w_inj_f8, w_inj_sc))
    w_di_f8, w_di_sc = _fuse_fp8_rows(parts, 320, keep_alive)
    del tmp_ka, parts, w_dn_f8, w_dn_sc
    w_up_f8, w_up_sc = _extract_fp8_or_quant(hc_mod.input_mix_weight_up, fp8_dense, keep_alive, fp8_max)
    w_up_sc_negk_bf = (w_up_sc.float() * -184.6649652337873).to(
        dtype=torch.bfloat16, device=dev
    ).contiguous()
    keep_alive.extend([norm_p1, w_up_sc_negk_bf])
    cache[(id(hc_mod), "hc")] = (norm_p1, w_di_f8, w_di_sc, w_up_f8, w_up_sc, w_up_sc_negk_bf)
    if release_bf16:
        freed += _release_bf16_weight(hc_mod.input_mix_weight_down)
        if has_inj:
            freed += _release_bf16_weight(hc_mod.block_inject_weight)
        freed += _release_bf16_weight(hc_mod.input_mix_weight_up)
        for attr in ("_w_down_inject", "_w_down_inject_scaled", "_w_down_scaled"):
            freed += _clear_stage0_buffer(hc_mod, attr)
    return freed


def prequantize_direct_native_weights(
    target_model: Any,
    *,
    release_bf16: bool = True,
    fp8_max: float = 224.0,
) -> dict[str, Any]:
    """Pre-quantize static dense LM weights of target_model into Direct FP8 before KV sizing.

    Quantizes layer-by-layer (HC, GDN, QSA, MoE router/SE, PLE) and optionally releases
    the redundant PyTorch BF16 linear weights + Stage 0 projection caches so that
    `torch.hpu.mem_get_info()[0]` immediately reflects the ~3+ GiB reclaimed HBM.
    Never touches Vision Tower (`visual.*`), `embed_tokens`, `lm_head`, or MTP.
    """
    existing = getattr(target_model, "_direct_prequant_cache", None)
    if existing is not None:
        return existing

    t0 = time.perf_counter()
    ext = load_direct_ext()
    rt = get_runtime()
    kdir = str(kernel_build_dir())
    fp8_dense = ext.DirectFp8Dense(rt, kdir)

    cache: dict[tuple[int, str], Any] = {}
    keep_alive: list[torch.Tensor] = []
    freed_bytes = 0

    freed_bytes += _prequant_hc(
        target_model.hyper_connection_mixer, fp8_dense, cache, keep_alive, fp8_max, release_bf16
    )

    for lmod in target_model.layers:
        layer = getattr(lmod, "_orig_mod", lmod)
        freed_bytes += _prequant_hc(layer.attn_hyper_connection, fp8_dense, cache, keep_alive, fp8_max, release_bf16)
        freed_bytes += _prequant_hc(layer.mlp_hyper_connection, fp8_dense, cache, keep_alive, fp8_max, release_bf16)

        ple_mod = getattr(layer, "ple", None)
        if ple_mod is not None:
            tmp_ka: list[torch.Tensor] = []
            w_k_f8, w_k_sc = _extract_fp8_or_quant(ple_mod.key_proj, fp8_dense, tmp_ka, fp8_max)
            w_v_f8, w_v_sc = _extract_fp8_or_quant(ple_mod.value_proj, fp8_dense, tmp_ka, fp8_max)
            w_kv_f8, w_kv_sc = _fuse_fp8_rows([(w_k_f8, w_k_sc), (w_v_f8, w_v_sc)], 10240, keep_alive)
            del tmp_ka, w_k_f8, w_k_sc, w_v_f8, w_v_sc
            dev = ple_mod.norm_key.weight.device
            nk = (1.0 + ple_mod.norm_key.weight.detach().float()).to(dtype=torch.bfloat16, device=dev).contiguous()
            nq = (1.0 + ple_mod.norm_query.weight.detach().float()).to(dtype=torch.bfloat16, device=dev).contiguous()
            nc = (1.0 + ple_mod.norm_conv.weight.detach().float()).to(dtype=torch.bfloat16, device=dev).contiguous()
            keep_alive.extend([nk, nq, nc])
            cache[(id(ple_mod), "ple")] = (w_kv_f8, w_kv_sc, nk, nq, nc)
            if release_bf16:
                freed_bytes += _release_bf16_weight(ple_mod.key_proj)
                freed_bytes += _release_bf16_weight(ple_mod.value_proj)

        if getattr(layer, "layer_type", "") == "linear_attention":
            gdn = layer.linear_attn
            tmp_ka = []
            w_qkvz_f8, w_qkvz_sc = _extract_fp8_or_quant(gdn.in_proj_qkvz, fp8_dense, tmp_ka, fp8_max)
            w_ba_f8, w_ba_sc = _extract_fp8_or_quant(gdn.in_proj_ba, fp8_dense, tmp_ka, fp8_max)
            w_qb_f8, w_qb_sc = _fuse_fp8_rows([(w_qkvz_f8, w_qkvz_sc), (w_ba_f8, w_ba_sc)], 12416, keep_alive)
            del tmp_ka, w_qkvz_f8, w_qkvz_sc, w_ba_f8, w_ba_sc
            w_out_f8, w_out_sc = _extract_fp8_or_quant(gdn.out_proj, fp8_dense, keep_alive, fp8_max)
            cache[(id(gdn), "gdn")] = (w_qb_f8, w_qb_sc, w_out_f8, w_out_sc)
            if release_bf16:
                freed_bytes += _release_bf16_weight(gdn.in_proj_qkvz)
                freed_bytes += _release_bf16_weight(gdn.in_proj_ba)
                freed_bytes += _release_bf16_weight(gdn.out_proj)
                freed_bytes += _clear_stage0_buffer(gdn, "_prefill_fp8_qkvz_w")
                freed_bytes += _clear_stage0_buffer(gdn, "_prefill_fp8_qkvz_s")
        else:
            qsa = layer.self_attn
            tmp_ka = []
            w_qkv_f8, w_qkv_sc = _extract_fp8_or_quant(qsa.qkv_proj, fp8_dense, tmp_ka, fp8_max)
            w_idx_f8, w_idx_sc = _extract_fp8_or_quant(qsa.indexer.index_qk_proj, fp8_dense, tmp_ka, fp8_max)
            w_qi_f8, w_qi_sc = _fuse_fp8_rows([(w_qkv_f8, w_qkv_sc), (w_idx_f8, w_idx_sc)], 9856, keep_alive)
            del tmp_ka, w_qkv_f8, w_qkv_sc, w_idx_f8, w_idx_sc
            w_o_f8, w_o_sc = _extract_fp8_or_quant(qsa.o_proj, fp8_dense, keep_alive, fp8_max)
            qn = qsa.q_norm.weight.detach().to(dtype=torch.bfloat16).contiguous()
            kn = qsa.k_norm.weight.detach().to(dtype=torch.bfloat16).contiguous()
            iqn = qsa.indexer.q_layernorm.weight.detach().to(dtype=torch.bfloat16).contiguous()
            ikn = qsa.indexer.k_layernorm.weight.detach().to(dtype=torch.bfloat16).contiguous()
            keep_alive.extend([qn, kn, iqn, ikn])
            cache[(id(qsa), "qsa")] = (w_qi_f8, w_qi_sc, w_o_f8, w_o_sc, qn, kn, iqn, ikn)
            if release_bf16:
                freed_bytes += _release_bf16_weight(qsa.qkv_proj)
                freed_bytes += _release_bf16_weight(qsa.indexer.index_qk_proj)
                freed_bytes += _release_bf16_weight(qsa.o_proj)
                freed_bytes += _clear_stage0_buffer(qsa, "_prefill_fp8_qkv_w")
                freed_bytes += _clear_stage0_buffer(qsa, "_prefill_fp8_qkv_s")

        mlp = layer.mlp
        tmp_ka = []
        w_rt_f8, w_rt_sc = _extract_fp8_or_quant(mlp.gate, fp8_dense, tmp_ka, fp8_max, native_f8=False)
        w_se_gu_f8, w_se_gu_sc = _extract_fp8_or_quant(
            mlp.shared_expert.gate_up_proj, fp8_dense, tmp_ka, fp8_max, native_f8=False
        )
        w_se_g_f8, w_se_g_sc = _extract_fp8_or_quant(
            mlp.shared_expert_gate, fp8_dense, tmp_ka, fp8_max, native_f8=False
        )
        w_rs_f8, w_rs_sc = _fuse_fp8_rows(
            [(w_rt_f8, w_rt_sc), (w_se_gu_f8, w_se_gu_sc), (w_se_g_f8, w_se_g_sc)],
            1408,
            keep_alive,
        )
        del tmp_ka, w_rt_f8, w_rt_sc, w_se_gu_f8, w_se_gu_sc, w_se_g_f8, w_se_g_sc
        w_se_dn_f8, w_se_dn_sc = _extract_fp8_or_quant(mlp.shared_expert.down_proj, fp8_dense, keep_alive, fp8_max)
        exp = mlp.experts
        if not getattr(exp, "weights_transposed", False) and hasattr(exp, "prepare_fp8_moe_op"):
            exp.prepare_fp8_moe_op()
        w13_sc_bf = exp.gate_up_proj_scale_inv.detach().to(torch.bfloat16).contiguous()
        w2_sc_bf = exp.down_proj_scale_inv.detach().to(torch.bfloat16).contiguous()
        keep_alive.extend([w13_sc_bf, w2_sc_bf])
        cache[(id(mlp), "moe")] = (w_rs_f8, w_rs_sc, w_se_dn_f8, w_se_dn_sc, w13_sc_bf, w2_sc_bf)
        if release_bf16:
            freed_bytes += _clear_stage0_buffer(mlp, "_fused_gate_se_w")
            freed_bytes += _release_bf16_weight(mlp.gate)
            freed_bytes += _release_bf16_weight(mlp.shared_expert.gate_up_proj)
            freed_bytes += _release_bf16_weight(mlp.shared_expert_gate)
            freed_bytes += _release_bf16_weight(mlp.shared_expert.down_proj)

    torch.hpu.synchronize()
    alloc_bytes = sum(int(t.numel() * t.element_size()) for t in keep_alive)
    bundle = {
        "cache": cache,
        "keep_alive": keep_alive,
        "release_bf16": bool(release_bf16),
        "freed_bytes": freed_bytes,
        "alloc_bytes": alloc_bytes,
        "elapsed_ms": (time.perf_counter() - t0) * 1e3,
    }
    target_model._direct_prequant_cache = bundle
    return bundle


def _build_hc_weights(
    hc_mod: Any,
    fp8_dense: Any,
    keep_alive: list[torch.Tensor],
    fp8_max: float,
    prequant_cache: dict[tuple[int, str], Any] | None = None,
) -> Any:
    """Build DirectHcWeights for an HpuGatedResidual module."""
    ext = load_direct_ext()
    hc = ext.DirectHcWeights()
    cached = prequant_cache.get((id(hc_mod), "hc")) if prequant_cache is not None else None
    if cached is not None:
        norm_p1, w_di_f8, w_di_sc, w_up_f8, w_up_sc, w_up_sc_negk_bf = cached
        hc.norm_w_p1 = _hpu_ptr(norm_p1)
        hc.w_di_fp8 = _hpu_ptr(w_di_f8)
        hc.w_di_sc = _hpu_ptr(w_di_sc)
        hc.w_up_fp8 = _hpu_ptr(w_up_f8)
        hc.w_up_sc = _hpu_ptr(w_up_sc)
        hc.w_up_sc_negk_bf = _hpu_ptr(w_up_sc_negk_bf)
        return hc

    dev = hc_mod.hc_norm.weight.device
    norm_p1 = (1.0 + hc_mod.hc_norm.weight.detach().float()).to(
        dtype=torch.bfloat16, device=dev
    ).contiguous()
    keep_alive.append(norm_p1)
    hc.norm_w_p1 = _hpu_ptr(norm_p1)

    w_dn_f8, w_dn_sc = _extract_fp8_or_quant(
        hc_mod.input_mix_weight_down, fp8_dense, keep_alive, fp8_max
    )
    parts: list[tuple[torch.Tensor, torch.Tensor]] = [(w_dn_f8, w_dn_sc)]
    if getattr(hc_mod, "use_combine", False) and hasattr(hc_mod, "block_inject_weight"):
        w_inj_f8, w_inj_sc = _extract_fp8_or_quant(
            hc_mod.block_inject_weight, fp8_dense, keep_alive, fp8_max
        )
        parts.append((w_inj_f8, w_inj_sc))
    w_di_f8, w_di_sc = _fuse_fp8_rows(parts, 320, keep_alive)
    hc.w_di_fp8 = _hpu_ptr(w_di_f8)
    hc.w_di_sc = _hpu_ptr(w_di_sc)

    w_up_f8, w_up_sc = _extract_fp8_or_quant(
        hc_mod.input_mix_weight_up, fp8_dense, keep_alive, fp8_max
    )
    w_up_sc_negk_bf = (w_up_sc.float() * -184.6649652337873).to(
        dtype=torch.bfloat16, device=dev
    ).contiguous()
    keep_alive.append(w_up_sc_negk_bf)
    hc.w_up_fp8 = _hpu_ptr(w_up_f8)
    hc.w_up_sc = _hpu_ptr(w_up_sc)
    hc.w_up_sc_negk_bf = _hpu_ptr(w_up_sc_negk_bf)
    return hc


def _build_layer_weights(
    layer_mod: Any,
    fp8_dense: Any,
    keep_alive: list[torch.Tensor],
    fp8_max: float,
    prequant_cache: dict[tuple[int, str], Any] | None = None,
) -> Any:
    """Build DirectLayerWeights for a single HpuQwen4MoeDecoderLayer (GDN or QSA + MoE)."""
    # Unwrap torch.compile _orig_mod if present
    ext = load_direct_ext()
    layer = getattr(layer_mod, "_orig_mod", layer_mod)
    lw = ext.DirectLayerWeights()
    lw.attn_hc = _build_hc_weights(
        layer.attn_hyper_connection, fp8_dense, keep_alive, fp8_max, prequant_cache
    )
    lw.mlp_hc = _build_hc_weights(
        layer.mlp_hyper_connection, fp8_dense, keep_alive, fp8_max, prequant_cache
    )

    if getattr(layer, "layer_type", "") == "linear_attention":
        lw.is_qsa = False
        gdn = layer.linear_attn
        if getattr(gdn, "_tpc_conv_w_t", None) is None:
            gdn.prepare_tpc_gdn()
        cached_gdn = prequant_cache.get((id(gdn), "gdn")) if prequant_cache is not None else None
        if cached_gdn is not None:
            w_qb_f8, w_qb_sc, w_out_f8, w_out_sc = cached_gdn
        else:
            w_qkvz_f8, w_qkvz_sc = _extract_fp8_or_quant(
                gdn.in_proj_qkvz, fp8_dense, keep_alive, fp8_max
            )
            w_ba_f8, w_ba_sc = _extract_fp8_or_quant(
                gdn.in_proj_ba, fp8_dense, keep_alive, fp8_max
            )
            w_qb_f8, w_qb_sc = _fuse_fp8_rows([(w_qkvz_f8, w_qkvz_sc), (w_ba_f8, w_ba_sc)], 12416, keep_alive)
            w_out_f8, w_out_sc = _extract_fp8_or_quant(gdn.out_proj, fp8_dense, keep_alive, fp8_max)
        lw.gdn_w_qkvz_ba_fp8 = _hpu_ptr(w_qb_f8)
        lw.gdn_w_qkvz_ba_sc = _hpu_ptr(w_qb_sc)
        lw.gdn_w_out_fp8 = _hpu_ptr(w_out_f8)
        lw.gdn_w_out_sc = _hpu_ptr(w_out_sc)

        lw.gdn_conv_w_t = _hpu_ptr(gdn._tpc_conv_w_t)
        lw.gdn_conv_bias = _hpu_ptr(gdn._tpc_conv_bias)
        lw.gdn_g_decay = _hpu_ptr(gdn._tpc_g_decay)
        lw.gdn_dt_bias = _hpu_ptr(gdn._tpc_dt_bias)
        lw.gdn_norm_w = _hpu_ptr(gdn._tpc_gdn_nw)
        lw.gdn_has_bias = bool(gdn._tpc_has_bias)
        lw.gdn_gate_is_sigmoid = bool(gdn._tpc_gate_is_sigmoid)

        conv_st, ssm_st = gdn.kv_cache[0], gdn.kv_cache[1]
        lw.gdn_conv_state = _hpu_ptr(conv_st)
        lw.gdn_ssm_state = _hpu_ptr(ssm_st)
        lw.gdn_num_slots = int(conv_st.shape[0])
        lw.gdn_st_len = int(conv_st.shape[1])
        lw.gdn_gid = int(getattr(gdn, "cache_group_id_cpu", 0))
        lw.gdn_ssm_is_bf16 = (ssm_st.dtype == torch.bfloat16)
    else:
        lw.is_qsa = True
        qsa = layer.self_attn
        cached_qsa = prequant_cache.get((id(qsa), "qsa")) if prequant_cache is not None else None
        if cached_qsa is not None:
            w_qi_f8, w_qi_sc, w_o_f8, w_o_sc, qn, kn, iqn, ikn = cached_qsa
        else:
            w_qkv_f8, w_qkv_sc = _extract_fp8_or_quant(qsa.qkv_proj, fp8_dense, keep_alive, fp8_max)
            w_idx_f8, w_idx_sc = _extract_fp8_or_quant(
                qsa.indexer.index_qk_proj, fp8_dense, keep_alive, fp8_max
            )
            w_qi_f8, w_qi_sc = _fuse_fp8_rows([(w_qkv_f8, w_qkv_sc), (w_idx_f8, w_idx_sc)], 9856, keep_alive)
            w_o_f8, w_o_sc = _extract_fp8_or_quant(qsa.o_proj, fp8_dense, keep_alive, fp8_max)
            qn = qsa.q_norm.weight.detach().to(dtype=torch.bfloat16).contiguous()
            kn = qsa.k_norm.weight.detach().to(dtype=torch.bfloat16).contiguous()
            iqn = qsa.indexer.q_layernorm.weight.detach().to(dtype=torch.bfloat16).contiguous()
            ikn = qsa.indexer.k_layernorm.weight.detach().to(dtype=torch.bfloat16).contiguous()
            keep_alive.extend([qn, kn, iqn, ikn])
        lw.qsa_w_qkv_idx_fp8 = _hpu_ptr(w_qi_f8)
        lw.qsa_w_qkv_idx_sc = _hpu_ptr(w_qi_sc)
        lw.qsa_w_o_fp8 = _hpu_ptr(w_o_f8)
        lw.qsa_w_o_sc = _hpu_ptr(w_o_sc)
        lw.qsa_q_norm_w = _hpu_ptr(qn)
        lw.qsa_k_norm_w = _hpu_ptr(kn)
        lw.qsa_idx_qn_w = _hpu_ptr(iqn)
        lw.qsa_idx_kn_w = _hpu_ptr(ikn)

        k_cache, v_cache = qsa._key_cache, qsa._value_cache
        comp_cache = qsa.indexer._compressed_key_cache
        comp_summary = getattr(qsa.indexer, "_comp_summary_cache", None)
        raw_ring = qsa.indexer._raw_key_ring
        pos_ring = qsa.indexer._rope_pos_ring
        assert k_cache is not None and v_cache is not None and comp_cache is not None
        lw.qsa_key_cache = _hpu_ptr(k_cache)
        lw.qsa_value_cache = _hpu_ptr(v_cache)
        lw.qsa_comp_cache = _hpu_ptr(comp_cache)
        lw.qsa_comp_summary = _hpu_ptr(comp_summary) if comp_summary is not None else 0
        lw.qsa_raw_ring = _hpu_ptr(raw_ring)
        lw.qsa_pos_ring = _hpu_ptr(pos_ring)
        lw.qsa_num_kv_slots = int(k_cache.shape[0])
        lw.qsa_num_blks_p1 = int(comp_cache.shape[0])
        lw.qsa_num_ring_slots = int(raw_ring.shape[0])

        if k_cache.dtype == torch.float8_e4m3fn:
            blk_sc = getattr(qsa, "_kv_block_scales", None)
            def_sc = getattr(qsa, "_kv_default_scales", None)
            tail_bf16 = getattr(qsa, "_kv_tail_bf16", None)
            assert blk_sc is not None, "Unified FP8 Main KV requires _kv_block_scales"
            lw.qsa_kv_is_fp8 = True
            lw.qsa_kv_blk_sc = _hpu_ptr(blk_sc)
            lw.qsa_kv_def_sc = _hpu_ptr(def_sc) if def_sc is not None else 0
            if tail_bf16 is not None and tail_bf16.numel() > 0:
                lw.qsa_kv_tail_bf16 = _hpu_ptr(tail_bf16)
                lw.qsa_num_tail_slots = int(tail_bf16.shape[0])
            else:
                lw.qsa_kv_tail_bf16 = 0
                lw.qsa_num_tail_slots = 0
        else:
            lw.qsa_kv_is_fp8 = False
            sh_k = getattr(qsa, "_fp8_kv_shadow_k", None)
            sh_v = getattr(qsa, "_fp8_kv_shadow_v", None)
            sh_sk = getattr(qsa, "_fp8_d_scale_k", None)
            sh_sv = getattr(qsa, "_fp8_d_scale_v", None)
            sh_blks = int(getattr(qsa, "_fp8_kv_shadow_blks", 0))
            if sh_k is not None and sh_v is not None and sh_sk is not None and sh_sv is not None and sh_blks > 0:
                lw.qsa_fp8_k = _hpu_ptr(sh_k)
                lw.qsa_fp8_v = _hpu_ptr(sh_v)
                lw.qsa_fp8_k_sc = _hpu_ptr(sh_sk)
                lw.qsa_fp8_v_sc = _hpu_ptr(sh_sv)
                lw.qsa_fp8_sh_blks = sh_blks

    # MoE + SharedExpert (w_rt_se stays linear FP8 because h_x_fp8 is shared with checkpoint MoE w13!)
    mlp = layer.mlp
    cached_moe = prequant_cache.get((id(mlp), "moe")) if prequant_cache is not None else None
    exp = mlp.experts
    if not getattr(exp, "weights_transposed", False):
        if hasattr(exp, "prepare_fp8_moe_op"):
            exp.prepare_fp8_moe_op()
    if not getattr(exp, "weights_transposed", False):
        raise RuntimeError(
            "DirectQwen4DecodeEngine requires transposed MoE expert weights "
            "(VLLM_QWEN4_MOE_TRANSPOSED=1 + prepare_fp8_moe_op())."
        )
    if cached_moe is not None:
        w_rs_f8, w_rs_sc, w_se_dn_f8, w_se_dn_sc, w13_sc_bf, w2_sc_bf = cached_moe
    else:
        w_rt_f8, w_rt_sc = _extract_fp8_or_quant(mlp.gate, fp8_dense, keep_alive, fp8_max, native_f8=False)
        w_se_gu_f8, w_se_gu_sc = _extract_fp8_or_quant(
            mlp.shared_expert.gate_up_proj, fp8_dense, keep_alive, fp8_max, native_f8=False
        )
        w_se_g_f8, w_se_g_sc = _extract_fp8_or_quant(
            mlp.shared_expert_gate, fp8_dense, keep_alive, fp8_max, native_f8=False
        )
        w_rs_f8, w_rs_sc = _fuse_fp8_rows(
            [(w_rt_f8, w_rt_sc), (w_se_gu_f8, w_se_gu_sc), (w_se_g_f8, w_se_g_sc)],
            1408,
            keep_alive,
        )
        w_se_dn_f8, w_se_dn_sc = _extract_fp8_or_quant(
            mlp.shared_expert.down_proj, fp8_dense, keep_alive, fp8_max
        )
        w13_sc_bf = exp.gate_up_proj_scale_inv.detach().to(torch.bfloat16).contiguous()
        w2_sc_bf = exp.down_proj_scale_inv.detach().to(torch.bfloat16).contiguous()
        keep_alive.extend([w13_sc_bf, w2_sc_bf])
    lw.moe_w_rt_se_fp8 = _hpu_ptr(w_rs_f8)
    lw.moe_w_rt_se_sc = _hpu_ptr(w_rs_sc)
    lw.moe_w_se_dn_fp8 = _hpu_ptr(w_se_dn_f8)
    lw.moe_w_se_dn_sc = _hpu_ptr(w_se_dn_sc)
    lw.moe_w13_fp8_t = _hpu_ptr(exp.gate_up_proj)
    lw.moe_w13_sc = _hpu_ptr(exp.gate_up_proj_scale_inv)
    lw.moe_w2_fp8_t = _hpu_ptr(exp.down_proj)
    lw.moe_w2_sc = _hpu_ptr(exp.down_proj_scale_inv)
    lw.moe_w13_sc_bf = _hpu_ptr(w13_sc_bf)
    lw.moe_w2_sc_bf = _hpu_ptr(w2_sc_bf)
    return lw


def _build_ple_weights(
    ple_mod: Any,
    layer_idx: int,
    fp8_dense: Any,
    keep_alive: list[torch.Tensor],
    fp8_max: float,
    override_table_va: int | None = None,
    prequant_cache: dict[tuple[int, str], Any] | None = None,
) -> Any:
    ext = load_direct_ext()
    pw = ext.DirectPleWeights()
    pw.enabled = True
    pw.layer_idx = int(layer_idx)
    emb = ple_mod.ple_embedding
    if override_table_va is not None and override_table_va != 0:
        pw.table_dev_va = int(override_table_va)
    else:
        assert emb.hbm_weight is not None
        pw.table_dev_va = _hpu_ptr(emb.hbm_weight)
    pw.shard_scales = _hpu_ptr(emb.shard_scales)
    pw.mult_u32 = _hpu_ptr(emb._mult_u32_hpu)
    pw.sizes_i32 = _hpu_ptr(emb._sizes_i32_hpu)
    pw.recips_u32 = _hpu_ptr(emb._recips_u32_hpu)
    pw.offsets_i32 = _hpu_ptr(emb._offsets_i32_hpu)
    pw.history = _hpu_ptr(emb._history_hpu)
    pw.conv_state = _hpu_ptr(ple_mod._conv_state)
    pw.conv_w_t = _hpu_ptr(ple_mod._conv_w_t_f32)

    cached_ple = prequant_cache.get((id(ple_mod), "ple")) if prequant_cache is not None else None
    if cached_ple is not None:
        w_kv_f8, w_kv_sc, nk, nq, nc = cached_ple
    else:
        w_k_f8, w_k_sc = _extract_fp8_or_quant(ple_mod.key_proj, fp8_dense, keep_alive, fp8_max)
        w_v_f8, w_v_sc = _extract_fp8_or_quant(ple_mod.value_proj, fp8_dense, keep_alive, fp8_max)
        w_kv_f8, w_kv_sc = _fuse_fp8_rows([(w_k_f8, w_k_sc), (w_v_f8, w_v_sc)], 10240, keep_alive)
        dev = ple_mod.norm_key.weight.device
        nk = (1.0 + ple_mod.norm_key.weight.detach().float()).to(dtype=torch.bfloat16, device=dev).contiguous()
        nq = (1.0 + ple_mod.norm_query.weight.detach().float()).to(dtype=torch.bfloat16, device=dev).contiguous()
        nc = (1.0 + ple_mod.norm_conv.weight.detach().float()).to(dtype=torch.bfloat16, device=dev).contiguous()
        keep_alive.extend([nk, nq, nc])
    pw.w_kv_fp8 = _hpu_ptr(w_kv_f8)
    pw.w_kv_sc = _hpu_ptr(w_kv_sc)
    pw.norm_k_w_p1 = _hpu_ptr(nk)
    pw.norm_q_w_p1 = _hpu_ptr(nq)
    pw.norm_c_w_p1 = _hpu_ptr(nc)

    pw.org_vocab_size = int(emb.org_vocab_size)
    pw.shard_size = int(emb.shard_size)
    pw.shard_recip = int(emb._shard_recip_i32) & 0xFFFFFFFF
    pw.num_shards = int(emb.split_ngram_parts)
    pw.ngram_heads = int(emb.ngram_heads)
    pw.heads_per_ngram = int(emb.heads_per_ngram)
    pw.eos_token_id = int(emb.eos_token_id)
    pw.num_slots = int(emb._history_hpu.shape[0])
    return pw


class Qwen4DirectAdapter:
    """Binds a prepared HpuQwen4MoeModel (+ optional lm_head & MTP) to Direct 3-Engine execution."""

    def __init__(
        self,
        target_model: Any,
        *,
        lm_head: Any | None = None,
        mtp_model: Any | None = None,
        ple_thp_va: int | None = None,
        fp8_max: float = 224.0,
        prewarm: bool = True,
        enable_prefill: bool = True,
        max_prefill_tokens: int = 8192,
    ) -> None:
        t0 = time.perf_counter()
        self.ext = load_direct_ext()
        self.rt = get_runtime()
        self.kdir = str(kernel_build_dir())
        self.fp8_dense = self.ext.DirectFp8Dense(self.rt, self.kdir)
        self.qsa_prefill = self.ext.DirectSramQsaPrefill(self.rt, self.kdir)
        self._keep_alive: list[torch.Tensor] = []
        self.fp8_max = float(fp8_max)
        prequant_bundle = getattr(target_model, "_direct_prequant_cache", None)
        prequant_cache = prequant_bundle["cache"] if prequant_bundle is not None else None
        if prequant_bundle is not None:
            self._keep_alive.extend(prequant_bundle["keep_alive"])
        self.direct_native_weights = bool(
            prequant_bundle is not None and prequant_bundle.get("release_bf16", False)
        )

        from vllm_gaudi import envs as gaudi_envs

        hier_index, _, hier_subs, hier_cand_blks, hier_min_blks = (
            gaudi_envs.parse_qwen4_qsa_hier_config()
        )
        cfg = self.ext.DirectQwen4ModelConfig()
        hf_cfg = target_model.config
        cfg.num_layers = len(target_model.layers)
        cfg.vocab_size = int(hf_cfg.vocab_size)
        cfg.rms_norm_eps = float(hf_cfg.rms_norm_eps)
        cfg.fp8_max = float(fp8_max)
        cfg.qsa_hier_index = bool(hier_index)
        cfg.qsa_hier_subs = int(hier_subs)
        cfg.qsa_hier_cand_blks = int(hier_cand_blks)
        cfg.qsa_hier_min_blks = int(hier_min_blks)
        cfg.qsa_shared_v_topk = bool(gaudi_envs.VLLM_QWEN4_QSA_SHARED_V_TOPK)

        embed_w = target_model.embed_tokens.weight.detach().contiguous()
        if embed_w is not target_model.embed_tokens.weight:
            self._keep_alive.append(embed_w)
        cfg.embed_tokens = _hpu_ptr(embed_w)

        # Find first QSA layer for cos_sin_cache_f32 and mRoPE sections!
        cos_sin_f32 = None
        for lmod in target_model.layers:
            l = getattr(lmod, "_orig_mod", lmod)
            if hasattr(l, "self_attn") and hasattr(l.self_attn, "indexer"):
                idx = l.self_attn.indexer
                cos_sin_f32 = idx._cos_sin_cache_f32
                cfg.mrope_sec_h = int(idx._mrope_sec_h)
                cfg.mrope_sec_w = int(idx._mrope_sec_w)
                break
        assert cos_sin_f32 is not None, "No QSA layer found to obtain _cos_sin_cache_f32"
        cos_sin_f32 = cos_sin_f32.contiguous()
        self._keep_alive.append(cos_sin_f32)
        cfg.cos_sin_cache = _hpu_ptr(cos_sin_f32)
        cfg.max_pos = int(cos_sin_f32.shape[0])

        # Target final HC
        cfg.final_hc = _build_hc_weights(
            target_model.hyper_connection_mixer,
            self.fp8_dense,
            self._keep_alive,
            fp8_max,
            prequant_cache,
        )

        # Optional FP8 lm_head
        self._lm_head_f8: torch.Tensor | None = None
        self._lm_head_sc: torch.Tensor | None = None
        if lm_head is not None:
            w_lm_f8, w_lm_sc = _extract_fp8_or_quant(
                lm_head, self.fp8_dense, self._keep_alive, fp8_max, native_f8=False
            )
            self._lm_head_f8 = w_lm_f8
            self._lm_head_sc = w_lm_sc
            cfg.lm_head_fp8 = _hpu_ptr(w_lm_f8)
            cfg.lm_head_sc = _hpu_ptr(w_lm_sc)

        # Layers + Layer 1 PLE
        layers_cfg = []
        for li, lmod in enumerate(target_model.layers):
            l = getattr(lmod, "_orig_mod", lmod)
            if getattr(l, "ple", None) is not None:
                cfg.ple = _build_ple_weights(
                    l.ple,
                    li,
                    self.fp8_dense,
                    self._keep_alive,
                    fp8_max,
                    override_table_va=ple_thp_va,
                    prequant_cache=prequant_cache,
                )
            layers_cfg.append(
                _build_layer_weights(l, self.fp8_dense, self._keep_alive, fp8_max, prequant_cache)
            )
        cfg.layers = layers_cfg

        # Optional Official 1-Layer MTP (L40)
        if mtp_model is not None:
            m = getattr(mtp_model, "model", mtp_model)
            mtp = self.ext.DirectMtpWeights()
            mtp.enabled = True
            dev = m.pre_fc_norm_embedding.weight.device
            en = (1.0 + m.pre_fc_norm_embedding.weight.detach().float()).to(
                dtype=torch.bfloat16, device=dev
            ).contiguous()
            hn = (1.0 + m.pre_fc_norm_hidden.weight.detach().float()).to(
                dtype=torch.bfloat16, device=dev
            ).contiguous()
            self._keep_alive.extend([en, hn])
            mtp.enorm_w_p1 = _hpu_ptr(en)
            mtp.hnorm_w_p1 = _hpu_ptr(hn)

            w_fe_f8, w_fe_sc = _extract_fp8_or_quant(
                m.fc_embedding, self.fp8_dense, self._keep_alive, fp8_max
            )
            w_fh_f8, w_fh_sc = _extract_fp8_or_quant(
                m.fc_hidden, self.fp8_dense, self._keep_alive, fp8_max
            )
            mtp.fc_emb_fp8 = _hpu_ptr(w_fe_f8)
            mtp.fc_emb_sc = _hpu_ptr(w_fe_sc)
            mtp.fc_hid_fp8 = _hpu_ptr(w_fh_f8)
            mtp.fc_hid_sc = _hpu_ptr(w_fh_sc)

            mtp.layer = _build_layer_weights(m.layers[0], self.fp8_dense, self._keep_alive, fp8_max)
            mtp.final_hc = _build_hc_weights(
                m.hyper_connection_mixer, self.fp8_dense, self._keep_alive, fp8_max
            )
            cfg.mtp = mtp

        torch.hpu.synchronize()
        self.cfg = cfg
        self.unified_fp8_kv = any(lw.is_qsa for lw in cfg.layers) and all(
            (not lw.is_qsa) or lw.qsa_kv_is_fp8 for lw in cfg.layers
        )
        self.decode_engine = self.ext.DirectQwen4DecodeEngine(self.rt, self.kdir, cfg)
        self.prefill_engine = None
        self._prefill_scratch: torch.Tensor | None = None
        self.max_prefill_tokens = int(max_prefill_tokens)
        if enable_prefill:
            all_qsa_fp8 = all(
                (not lw.is_qsa)
                or lw.qsa_kv_is_fp8
                or (lw.qsa_fp8_k != 0 and lw.qsa_fp8_v != 0 and lw.qsa_fp8_sh_blks > 0)
                for lw in cfg.layers
            )
            if all_qsa_fp8:
                need_bytes = int(self.ext.DirectQwen4PrefillEngine.required_scratch_bytes(self.max_prefill_tokens))
                self._prefill_scratch = torch.empty(
                    (need_bytes,), dtype=torch.uint8, device=embed_w.device
                )
                torch.hpu.synchronize()
                self.prefill_engine = self.ext.DirectQwen4PrefillEngine(
                    self.rt,
                    self.kdir,
                    cfg,
                    _hpu_ptr(self._prefill_scratch),
                    need_bytes,
                    self.max_prefill_tokens,
                )
        if prewarm:
            self.decode_engine.prewarm_decode_mme_shapes()
            if self.prefill_engine is not None:
                self.prefill_engine.prewarm_prefill_mme_shapes()
        self.init_ms = (time.perf_counter() - t0) * 1e3

    def run_prefill_step(self, args: Any) -> Any:
        """Execute full 40-layer Direct Prefill step and mark Decode pinned SRAM weights dirty."""
        assert self.prefill_engine is not None, "DirectQwen4PrefillEngine not initialized"
        torch.hpu.synchronize()
        stats = self.prefill_engine.run_prefill_step(args)
        self.decode_engine.mark_sram_weights_dirty()
        return stats

    def seal_open_tail_blocks(self, phys_blks: list[int]) -> None:
        """Seal completed Path-1 BF16 tail blocks across Target + MTP QSA layers in one 24-TPC CCB submit."""
        if not phys_blks or not self.unified_fp8_kv:
            return
        clean_blks = [int(b) for b in phys_blks if int(b) > 0]
        if not clean_blks:
            return
        specs: list[list[int]] = []
        for lw in self.cfg.layers:
            if lw.is_qsa and lw.qsa_kv_is_fp8 and lw.qsa_kv_tail_bf16 and lw.qsa_num_tail_slots > 0:
                specs.append([
                    int(lw.qsa_key_cache),
                    int(lw.qsa_value_cache),
                    int(lw.qsa_kv_tail_bf16),
                    int(lw.qsa_kv_blk_sc),
                    int(lw.qsa_num_blks_p1),
                    int(lw.qsa_num_kv_slots),
                    int(lw.qsa_num_tail_slots),
                ])
        if getattr(self.cfg.mtp, "enabled", False):
            mlw = self.cfg.mtp.layer
            if mlw.is_qsa and mlw.qsa_kv_is_fp8 and mlw.qsa_kv_tail_bf16 and mlw.qsa_num_tail_slots > 0:
                specs.append([
                    int(mlw.qsa_key_cache),
                    int(mlw.qsa_value_cache),
                    int(mlw.qsa_kv_tail_bf16),
                    int(mlw.qsa_kv_blk_sc),
                    int(mlw.qsa_num_blks_p1),
                    int(mlw.qsa_num_kv_slots),
                    int(mlw.qsa_num_tail_slots),
                ])
        if specs:
            self.qsa_prefill.seal_open_tail_blocks(specs, clean_blks, self.fp8_max)

    def run_lm_head(self, hidden: torch.Tensor, out_logits: torch.Tensor | None = None) -> torch.Tensor:
        """Compute FP8 lm_head [M, 2048] -> [M, vocab_size] via cached Decode plan (M<=64) or DirectFp8Dense."""
        assert self._lm_head_f8 is not None and self._lm_head_sc is not None
        m = int(hidden.shape[0])
        v = int(self._lm_head_f8.shape[0])
        if out_logits is None:
            out_logits = torch.empty((m, v), dtype=torch.bfloat16, device=hidden.device)
        torch.hpu.synchronize()
        if m <= 64:
            self.decode_engine.run_lm_head(
                _hpu_ptr(hidden),
                _hpu_ptr(out_logits),
                m,
            )
        else:
            self.fp8_dense.run_linear_fp8(
                _hpu_ptr(hidden),
                _hpu_ptr(self._lm_head_f8),
                _hpu_ptr(self._lm_head_sc),
                _hpu_ptr(out_logits),
                m,
                int(hidden.shape[1]),
                v,
                1.0,
                self.fp8_max,
                True,
            )
        return out_logits
