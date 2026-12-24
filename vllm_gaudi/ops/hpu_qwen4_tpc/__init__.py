# SPDX-License-Identifier: Apache-2.0
"""Optional Intel Gaudi2 TPC-C kernels for Qwen4-35B-A3B decode acceleration.

Built via ``python tools/build_qwen4_tpc.py --ensure`` and registered via
``GC_KERNEL_PATH`` (handled automatically by
``examples/serve_qwen4_35b_a3b_gaudi2.sh``). Falls back cleanly to compiled
PyTorch when unavailable or disabled via ``VLLM_QWEN4_DISABLE_TPC=1``.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
BUILD_DIR = Path(os.environ.get("VLLM_QWEN4_TPC_BUILD_DIR", str(_REPO_ROOT / "build" / "hpu")))
KERNEL_LIBRARY = BUILD_DIR / "libvllm_qwen4_tpc.so"
BUNDLE_LIBRARY = BUILD_DIR / "libvllm_qwen4_tpc_bundle.so"
BRIDGE_LIBRARY = BUILD_DIR / "vllm_qwen4_tpc_bridge.so"

_kernel_paths = [Path(p).resolve() for p in os.environ.get("GC_KERNEL_PATH", "").split(":") if p]
_valid_libs = [p.resolve() for p in (BUNDLE_LIBRARY, KERNEL_LIBRARY) if p.is_file()]
available = False

if (
    hasattr(torch, "hpu")
    and os.environ.get("VLLM_QWEN4_DISABLE_TPC", "0") != "1"
    and _valid_libs
    and BRIDGE_LIBRARY.is_file()
    and any(kp in _valid_libs for kp in _kernel_paths)
):
    try:
        torch.ops.load_library(str(BRIDGE_LIBRARY))
        available = True
        logger.info("Loaded Gaudi2 Qwen4 TPC-C kernels from %s", BUILD_DIR)
    except OSError as exc:
        logger.warning(
            "Failed to load Gaudi2 Qwen4 TPC-C bridge %s; rebuild via "
            "`python tools/build_qwen4_tpc.py --force`: %s",
            BRIDGE_LIBRARY,
            exc,
        )
elif hasattr(torch, "hpu") and os.environ.get("VLLM_QWEN4_DISABLE_TPC", "0") != "1":
    if KERNEL_LIBRARY.is_file() and BRIDGE_LIBRARY.is_file():
        logger.info(
            "Gaudi2 Qwen4 TPC-C kernels exist at %s but are not in GC_KERNEL_PATH; "
            "add %s to GC_KERNEL_PATH to enable them.",
            BUILD_DIR,
            KERNEL_LIBRARY,
        )


def pack_gdn_state_vk(state_vk: torch.Tensor) -> torch.Tensor:
    """Pack ``[N, vh, V=128, K=128]`` into 4x16 TPC layout (FP32: ``[N, vh*8, 32, 64]``, BF16: ``[N, vh*8, 16, 128]``).

    BF16 uses Gaudi2's native even/odd pair layout ``[even 64, odd 64]`` matching single-cycle
    ``v_convert_bf16_to_f32_all_b`` / ``v_convert_f32_to_bf16_all_b(..., SW_RHNE)``.
    Keeps every intermediate tensor strictly <=5D so Habana Synapse GC never rejects high-rank views.
    """
    n, vh, v_hd, k_hd = state_vk.shape
    assert v_hd == 128 and k_hd == 128, f"Expected (128, 128), got ({v_hd}, {k_hd})"
    permuted = state_vk.reshape(n * vh * 8, 16, 2, 4, 16).permute(0, 2, 4, 3, 1)
    if state_vk.dtype == torch.bfloat16:
        return (
            permuted.reshape(n * vh * 8, 16, 2, 64)
            .transpose(-2, -1)
            .reshape(n, vh * 8, 16, 128)
            .contiguous()
        )
    return permuted.reshape(n, vh * 8, 32, 64).contiguous()


def unpack_gdn_state_vk(packed: torch.Tensor, vh: int = 32) -> torch.Tensor:
    """Unpack 4x16 TPC layout (FP32 or BF16) back to ``[N, vh, 128, 128]`` (strictly <=5D intermediates)."""
    n = packed.shape[0]
    if packed.dtype == torch.bfloat16:
        packed = packed.reshape(n * vh * 8, 16, 64, 2).transpose(-2, -1)
    return (
        packed.reshape(n * vh * 8, 2, 16, 4, 16)
        .permute(0, 4, 1, 3, 2)
        .reshape(n, vh, 128, 128)
        .contiguous()
    )


def pack_qsa_comp_cache(unpacked: torch.Tensor) -> torch.Tensor:
    """Pack QSA compressed keys ``[..., 32, 128]`` into Gaudi2 TPC Layout B ``[..., 32, 128]``.

    Maps ``(g, 4*c + 2*hi + p) -> (c, hi*64 + 2*g + p)`` so ``v_bf16_mac_acc32_b``
    accumulates all 32 groups in parallel with zero horizontal reductions.
    Flattens leading dims so every intermediate stays strictly 5D on Synapse GC.
    """
    lead = unpacked.shape[:-2]
    return (
        unpacked.reshape(-1, 32, 32, 2, 2)
        .permute(0, 2, 3, 1, 4)
        .reshape(*lead, 32, 128)
        .contiguous()
    )


def unpack_qsa_comp_cache(packed: torch.Tensor) -> torch.Tensor:
    """Unpack Gaudi2 TPC Layout B ``[..., 32, 128]`` back to ``[..., 32, 128]`` (strictly 5D intermediates)."""
    lead = packed.shape[:-2]
    return (
        packed.reshape(-1, 32, 2, 32, 2)
        .permute(0, 3, 1, 2, 4)
        .reshape(*lead, 32, 128)
        .contiguous()
    )


if available:

    @torch.library.register_fake("custom_op::vllm_qwen4_gdn_conv_silu")
    def _fake_gdn_conv_silu(x, conv_state, conv_w_t, conv_bias, load_indices, seq_len, has_bias):
        return (
            torch.empty_like(x),
            x.new_empty((x.shape[0], conv_state.shape[1], x.shape[1]), dtype=torch.bfloat16),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_gdn_rec_norm")
    def _fake_gdn_rec_norm(
        ssm_state, mixed_qkv, ba, z, g_decay, dt_bias, gdn_nw, load_indices, seq_len, kh, vh, v_hd, eps, gate_is_sigmoid
    ):
        return (
            ssm_state.new_empty((z.shape[0], ssm_state.shape[1], ssm_state.shape[2], ssm_state.shape[3]), dtype=torch.float32),
            torch.empty_like(z),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_gdn_rec_norm_bf16")
    def _fake_gdn_rec_norm_bf16(
        ssm_state, mixed_qkv, ba, z, g_decay, dt_bias, gdn_nw, load_indices, seq_len, kh, vh, v_hd, eps, gate_is_sigmoid
    ):
        return (
            ssm_state.new_empty((z.shape[0], ssm_state.shape[1], ssm_state.shape[2], ssm_state.shape[3]), dtype=torch.bfloat16),
            torch.empty_like(z),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_hc_combine_rmsnorm")
    def _fake_hc_combine_rmsnorm(hyper_in, prev_out, prev_inj, w_p1, has_prev, has_inj, eps):
        return torch.empty_like(hyper_in), torch.empty_like(hyper_in)

    @torch.library.register_fake("custom_op::vllm_qwen4_hc_gate_mix")
    def _fake_hc_gate_mix(up_out, xn):
        return up_out.new_empty((up_out.shape[0], up_out.shape[1] // 4), dtype=torch.bfloat16)

    @torch.library.register_fake("custom_op::vllm_qwen4_moe_silu_mul_quant")
    def _fake_moe_silu_mul_quant(gate_up, fp8_max):
        return (
            gate_up.new_empty((gate_up.shape[0], gate_up.shape[1] // 2), dtype=torch.float8_e4m3fn),
            gate_up.new_empty((gate_up.shape[0], 1), dtype=torch.float32),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_moe_router_topk")
    def _fake_moe_router_topk(logits, topk, renormalize):
        return (
            logits.new_empty((logits.shape[0], topk), dtype=torch.float32),
            logits.new_empty((logits.shape[0], topk), dtype=torch.int32),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_qk_norm_rope")
    def _fake_qk_norm_rope(qkv, qn_w, kn_w, cs, num_heads, num_kv_heads, add_one, eps):
        rows = qkv.shape[0]
        return (
            qkv.new_empty((rows, num_heads, 256), dtype=torch.bfloat16),
            qkv.new_empty((rows, num_kv_heads, 256), dtype=torch.bfloat16),
            qkv.new_empty((rows, num_heads, 256), dtype=torch.bfloat16),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_quant_fp8")
    def _fake_quant_fp8(x, fp8_max):
        return (
            x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
            x.new_empty((x.shape[0], 1), dtype=torch.float32),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_moe_fp8_w13_silu")
    def _fake_moe_fp8_w13_silu(x_fp8, x_scale, w13_fp8, w13_scale, topk_ids, fp8_max):
        tokens = x_fp8.shape[0]
        topk = topk_ids.shape[1]
        inter_dim = w13_fp8.shape[1] // 2
        return (
            x_fp8.new_empty((tokens, topk, inter_dim), dtype=torch.float8_e4m3fn),
            x_fp8.new_empty((tokens, topk, 1), dtype=torch.float32),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_moe_fp8_w2_reduce")
    def _fake_moe_fp8_w2_reduce(act_fp8, act_scale, w2_fp8, w2_scale, topk_ids, topk_weights):
        return act_fp8.new_empty((act_fp8.shape[0], w2_fp8.shape[1]), dtype=torch.bfloat16)

    @torch.library.register_fake("custom_op::vllm_qwen4_qsa_compress")
    def _fake_qsa_compress(
        raw_k, logical_pos, mrope_pos, qsa_bt, load_slots, raw_ring, pos_ring,
        k_norm_w, cos_sin_cache, comp_cache, mrope_sec_h, mrope_sec_w, eps,
    ):
        bsz, seq_len = raw_k.shape[0], raw_k.shape[1]
        return (
            raw_k.new_empty((bsz, 32, 128), dtype=torch.bfloat16),
            raw_k.new_empty((bsz,), dtype=torch.int32),
            raw_k.new_empty((bsz, seq_len, 4, 128), dtype=torch.bfloat16),
            raw_k.new_empty((bsz, seq_len, 4, 3), dtype=torch.int32),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_qsa_idx_s1")
    def _fake_qsa_idx_s1(q_idx, comp_packed, bt, vis_groups, num_chunks):
        bsz, seq_len = q_idx.shape[0], q_idx.shape[1]
        max_blks = bt.shape[1]
        return q_idx.new_empty((bsz, seq_len, max_blks * 32), dtype=torch.float32)

    @torch.library.register_fake("custom_op::vllm_qwen4_qsa_idx_s1r")
    def _fake_qsa_idx_s1r(scratch_scores, vis_groups, num_chunks):
        bsz, seq_len = scratch_scores.shape[0], scratch_scores.shape[1]
        return (
            scratch_scores.new_empty((bsz, seq_len, num_chunks, 512), dtype=torch.float32),
            scratch_scores.new_empty((bsz, seq_len, num_chunks, 512), dtype=torch.int32),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_qsa_idx_s2")
    def _fake_qsa_idx_s2(cand_scores, cand_gids, vis_groups):
        return cand_gids.new_empty((cand_scores.shape[0], cand_scores.shape[1], 512), dtype=torch.int32)

    @torch.library.register_fake("custom_op::vllm_qwen4_ple_lookup_fp8")
    def _fake_ple_lookup_fp8(
        token_ids, history, load_slots, has_init, actual_lens, hbm_weight, shard_scales,
        mult_u32, sizes_i32, recips_u32, offsets_i32,
        shard_size, shard_recip, heads_per_ngram, eos_token_id, per_tok_hist,
    ):
        bsz, seq_len = token_ids.shape[0], token_ids.shape[1]
        nheads = sizes_i32.shape[0]
        hist_rows = bsz * seq_len if per_tok_hist else bsz
        return (
            token_ids.new_empty((bsz * seq_len, nheads * 128), dtype=torch.bfloat16),
            token_ids.new_empty((hist_rows, 2), dtype=torch.int32),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_ple_dilated_conv_silu")
    def _fake_ple_dilated_conv_silu(x, conv_state, conv_w_t, load_indices, seq_len):
        return (
            torch.empty_like(x),
            x.new_empty((x.shape[0], 9, x.shape[1]), dtype=torch.bfloat16),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_qsa_prefill_topk")
    def _fake_qsa_prefill_topk(logits, vis_groups, g_start_t, prev_scores, prev_gids, has_prev):
        bsz, seq_len = logits.shape[0], logits.shape[1]
        return (
            logits.new_empty((bsz, seq_len, 512), dtype=torch.float32),
            logits.new_empty((bsz, seq_len, 512), dtype=torch.int32),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_moe_bin_pack")
    def _fake_moe_bin_pack(
        topk_flat, worker_starts, counts, tile_starts, tiles_per_e, slice_len, tile_sz, m_tiles
    ):
        return (
            topk_flat.new_empty((m_tiles * tile_sz,), dtype=torch.int32),
            topk_flat.new_empty((topk_flat.shape[0],), dtype=torch.int32),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_moe_unpermute_reduce")
    def _fake_moe_unpermute_reduce(
        e_out, orig_slot, topk_ids, topk_weights, x_fp8, x_scale,
        w13_fp8, w13_scale, w2_fp8, w2_scale, fp8_max,
    ):
        return e_out.new_empty((orig_slot.shape[0], e_out.shape[1]), dtype=torch.bfloat16)

    @torch.library.register_fake("custom_op::vllm_qwen4_qsa_prefill_topk_summed")
    def _fake_qsa_prefill_topk_summed(
        summed, vis_groups, g_start_t, prev_scores, prev_gids, vec_mask, row_bounds, has_prev
    ):
        bsz, seq_len = summed.shape[0], summed.shape[1]
        return (
            summed.new_empty((bsz, seq_len, 512), dtype=torch.float32),
            summed.new_empty((bsz, seq_len, 512), dtype=torch.int32),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_vocab_topk_bf16")
    def _fake_vocab_topk_bf16(logits, row_indices, k_cap):
        r = row_indices.shape[0]
        return (
            logits.new_empty((r, int(k_cap)), dtype=torch.float32),
            row_indices.new_empty((r, int(k_cap)), dtype=torch.int32),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_qsa_tile_union_pack")
    def _fake_qsa_tile_union_pack(s_packed, t_q, u_cap):
        nt = s_packed.shape[0]
        return (
            s_packed.new_empty((nt * int(u_cap),), dtype=torch.int32),
            s_packed.new_empty((nt * int(u_cap),), dtype=torch.int32),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_qsa_mask_unpack")
    def _fake_qsa_mask_unpack(u_masks_u32, t_q):
        nt, u_cap = u_masks_u32.shape[0], u_masks_u32.shape[1]
        return u_masks_u32.new_empty((nt, int(t_q), u_cap), dtype=torch.uint8)

    @torch.library.register_fake("custom_op::vllm_qwen4_moe_plan256")
    def _fake_moe_plan256(topk_ids, num_experts, n_halves, n_chunks):
        tokens, topk = topk_ids.shape[0], topk_ids.shape[1]
        total_tk = tokens * topk
        max_u = min(256, max(8, total_tk))
        max_m = min(128, max(16, tokens))
        max_groups = min(total_tk, (total_tk // 2) + max_u)
        max_q1 = max(8, (max_groups * int(n_halves) + 23) // 24 + 8)
        q2a = (max_groups * ((int(n_chunks) + 7) // 8) + 23) // 24 + 16
        q2b = (64 * int(n_chunks) + 23) // 24 + 8
        max_q2 = max(16, q2a, q2b)
        return (
            topk_ids.new_empty((max_u + 1,), dtype=torch.int32),
            topk_ids.new_empty((max_u, max_m), dtype=torch.int32),
            topk_ids.new_empty((24, max_q1 + 1), dtype=torch.int32),
            topk_ids.new_empty((24, max_q2 + 1), dtype=torch.int32),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_moe_fp8_w13_trans")
    def _fake_moe_fp8_w13_trans(
        x_fp8, x_scale, w13_fp8_t, w13_scale, u_exp, u_tok, w13_q, topk, fp8_max
    ):
        tokens = x_fp8.shape[0]
        inter_dim = w13_fp8_t.shape[2] // 2
        return (
            x_fp8.new_empty((tokens, int(topk), inter_dim), dtype=torch.float8_e4m3fn),
            x_fp8.new_empty((tokens, int(topk), inter_dim // 256), dtype=torch.float32),
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_moe_fp8_w2_trans")
    def _fake_moe_fp8_w2_trans(
        act_fp8, act_scale, w2_fp8_t, w2_scale, topk_weights, u_exp, u_tok, w2_q
    ):
        return act_fp8.new_empty(
            (act_fp8.shape[0], act_fp8.shape[1], w2_fp8_t.shape[2]), dtype=torch.bfloat16
        )

    @torch.library.register_fake("custom_op::vllm_qwen4_moe_sum_k")
    def _fake_moe_sum_k(ys):
        return ys.new_empty((ys.shape[0], ys.shape[2]), dtype=torch.bfloat16)


def gdn_conv_silu(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w_t: torch.Tensor,
    conv_bias: torch.Tensor,
    load_indices: torch.Tensor,
    seq_len: int,
    has_bias: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.vllm_qwen4_gdn_conv_silu(
        x, conv_state, conv_w_t, conv_bias, load_indices, int(seq_len), int(has_bias)
    )


def gdn_rec_norm(
    ssm_state: torch.Tensor,
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    z: torch.Tensor,
    g_decay: torch.Tensor,
    dt_bias: torch.Tensor,
    gdn_nw: torch.Tensor,
    load_indices: torch.Tensor,
    seq_len: int,
    kh: int = 16,
    vh: int = 32,
    v_hd: int = 128,
    eps: float = 1e-6,
    gate_is_sigmoid: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if ssm_state.dtype == torch.bfloat16:
        return torch.ops.custom_op.vllm_qwen4_gdn_rec_norm_bf16(
            ssm_state,
            mixed_qkv,
            ba,
            z,
            g_decay,
            dt_bias,
            gdn_nw,
            load_indices,
            int(seq_len),
            int(kh),
            int(vh),
            int(v_hd),
            float(eps),
            int(gate_is_sigmoid),
        )
    return torch.ops.custom_op.vllm_qwen4_gdn_rec_norm(
        ssm_state,
        mixed_qkv,
        ba,
        z,
        g_decay,
        dt_bias,
        gdn_nw,
        load_indices,
        int(seq_len),
        int(kh),
        int(vh),
        int(v_hd),
        float(eps),
        int(gate_is_sigmoid),
    )


def hc_combine_rmsnorm(
    hyper_in: torch.Tensor,
    prev_out: torch.Tensor,
    prev_inj: torch.Tensor,
    w_p1: torch.Tensor,
    has_prev: int,
    has_inj: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.vllm_qwen4_hc_combine_rmsnorm(
        hyper_in, prev_out, prev_inj, w_p1, int(has_prev), int(has_inj), float(eps)
    )


def hc_gate_mix(up_out: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
    return torch.ops.custom_op.vllm_qwen4_hc_gate_mix(up_out, xn)


def moe_silu_mul_quant(
    gate_up: torch.Tensor,
    fp8_max: float = 224.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.vllm_qwen4_moe_silu_mul_quant(gate_up, float(fp8_max))


def moe_router_topk(
    logits: torch.Tensor,
    topk: int = 8,
    renormalize: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.vllm_qwen4_moe_router_topk(logits, int(topk), int(renormalize))


def qk_norm_rope(
    qkv: torch.Tensor,
    qn_w: torch.Tensor,
    kn_w: torch.Tensor,
    cs: torch.Tensor,
    num_heads: int = 16,
    num_kv_heads: int = 2,
    add_one: int = 1,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.vllm_qwen4_qk_norm_rope(
        qkv, qn_w, kn_w, cs, int(num_heads), int(num_kv_heads), int(add_one), float(eps)
    )


def quant_fp8(
    x: torch.Tensor,
    fp8_max: float = 224.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.vllm_qwen4_quant_fp8(x, float(fp8_max))


def moe_fp8_w13_silu(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    fp8_max: float = 224.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.vllm_qwen4_moe_fp8_w13_silu(
        x_fp8, x_scale, w13_fp8, w13_scale, topk_ids, float(fp8_max)
    )


def moe_fp8_w2_reduce(
    act_fp8: torch.Tensor,
    act_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.custom_op.vllm_qwen4_moe_fp8_w2_reduce(
        act_fp8, act_scale, w2_fp8, w2_scale, topk_ids, topk_weights
    )


def qsa_compress(
    raw_k: torch.Tensor,
    logical_pos: torch.Tensor,
    mrope_pos: torch.Tensor,
    qsa_bt: torch.Tensor,
    load_slots: torch.Tensor,
    raw_ring: torch.Tensor,
    pos_ring: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    comp_cache: torch.Tensor,
    mrope_sec_h: int = 11,
    mrope_sec_w: int = 11,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.vllm_qwen4_qsa_compress(
        raw_k,
        logical_pos,
        mrope_pos,
        qsa_bt,
        load_slots,
        raw_ring,
        pos_ring,
        k_norm_w,
        cos_sin_cache,
        comp_cache,
        int(mrope_sec_h),
        int(mrope_sec_w),
        float(eps),
    )


def qsa_idx_topk512(
    q_idx: torch.Tensor,
    comp_packed: torch.Tensor,
    bt: torch.Tensor,
    vis_groups: torch.Tensor,
    num_chunks: int = 24,
) -> torch.Tensor:
    scratch_scores = torch.ops.custom_op.vllm_qwen4_qsa_idx_s1(
        q_idx, comp_packed, bt, vis_groups, int(num_chunks)
    )
    cand_scores, cand_gids = torch.ops.custom_op.vllm_qwen4_qsa_idx_s1r(
        scratch_scores, vis_groups, int(num_chunks)
    )
    bsz, seq_len = q_idx.shape[0], q_idx.shape[1]
    return torch.ops.custom_op.vllm_qwen4_qsa_idx_s2(
        cand_scores.reshape(bsz, seq_len, int(num_chunks) * 512),
        cand_gids.reshape(bsz, seq_len, int(num_chunks) * 512),
        vis_groups,
    )


def ple_lookup_fp8(
    token_ids: torch.Tensor,
    history: torch.Tensor,
    load_slots: torch.Tensor,
    has_init: torch.Tensor,
    actual_lens: torch.Tensor,
    hbm_weight: torch.Tensor,
    shard_scales: torch.Tensor,
    mult_u32: torch.Tensor,
    sizes_i32: torch.Tensor,
    recips_u32: torch.Tensor,
    offsets_i32: torch.Tensor,
    shard_size: int,
    shard_recip: int,
    heads_per_ngram: int,
    eos_token_id: int,
    per_tok_hist: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.vllm_qwen4_ple_lookup_fp8(
        token_ids,
        history,
        load_slots,
        has_init,
        actual_lens,
        hbm_weight,
        shard_scales,
        mult_u32,
        sizes_i32,
        recips_u32,
        offsets_i32,
        int(shard_size),
        int(shard_recip),
        int(heads_per_ngram),
        int(eos_token_id),
        int(per_tok_hist),
    )


def ple_dilated_conv_silu(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w_t: torch.Tensor,
    load_indices: torch.Tensor,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.vllm_qwen4_ple_dilated_conv_silu(
        x, conv_state, conv_w_t, load_indices, int(seq_len)
    )


def qsa_prefill_score_topk(
    logits: torch.Tensor,
    vis_groups: torch.Tensor,
    g_start_t: torch.Tensor,
    prev_scores: torch.Tensor,
    prev_gids: torch.Tensor,
    has_prev: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.vllm_qwen4_qsa_prefill_topk(
        logits, vis_groups, g_start_t, prev_scores, prev_gids, int(has_prev)
    )


def moe_bin_pack(
    topk_flat: torch.Tensor,
    worker_starts: torch.Tensor,
    counts: torch.Tensor,
    tile_starts: torch.Tensor,
    tiles_per_e: torch.Tensor,
    slice_len: int,
    tile_sz: int,
    m_tiles: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.vllm_qwen4_moe_bin_pack(
        topk_flat,
        worker_starts,
        counts,
        tile_starts,
        tiles_per_e,
        int(slice_len),
        int(tile_sz),
        int(m_tiles),
    )


def moe_unpermute_reduce(
    e_out: torch.Tensor,
    orig_slot: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    fp8_max: float = 224.0,
) -> torch.Tensor:
    return torch.ops.custom_op.vllm_qwen4_moe_unpermute_reduce(
        e_out,
        orig_slot,
        topk_ids,
        topk_weights,
        x_fp8,
        x_scale,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        float(fp8_max),
    )


def qsa_prefill_topk_summed(
    summed: torch.Tensor,
    vis_groups: torch.Tensor,
    g_start_t: torch.Tensor,
    prev_scores: torch.Tensor,
    prev_gids: torch.Tensor,
    vec_mask: torch.Tensor,
    row_bounds: torch.Tensor,
    has_prev: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.vllm_qwen4_qsa_prefill_topk_summed(
        summed, vis_groups, g_start_t, prev_scores, prev_gids, vec_mask, row_bounds, int(has_prev)
    )


def vocab_topk_bf16(
    logits: torch.Tensor,
    row_indices: torch.Tensor,
    k_cap: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.vllm_qwen4_vocab_topk_bf16(logits, row_indices, int(k_cap))


def qsa_tile_union_pack(
    s_packed: torch.Tensor,
    t_q: int,
    u_cap: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    nt = s_packed.shape[0]
    uc = int(u_cap)
    u_gids_flat, u_masks_flat = torch.ops.custom_op.vllm_qwen4_qsa_tile_union_pack(s_packed, int(t_q), uc)
    u_gids = u_gids_flat.view(nt, uc)
    u_mask_u8 = torch.ops.custom_op.vllm_qwen4_qsa_mask_unpack(u_masks_flat.view(nt, uc), int(t_q))
    return u_gids, u_mask_u8


def moe_fp8_trans_dedup(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w13_fp8_t: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8_t: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    fp8_max: float = 224.0,
) -> torch.Tensor:
    """Deduplicated 24-TPC outer-product SW_L0CS FP8 MoE on transposed ``[E, K, N]`` weights.

    For ``T * K <= 24`` (BS=1 K=1/MTP=1/MTP=2), executes the zero-planner direct
    24-TPC fast path (no plan256 launch). For larger batches, deduplicates shared
    experts into balanced m=1..2 groups via 1-TPC SLM plan256.
    """
    tokens = int(x_fp8.shape[0])
    topk = int(topk_ids.shape[1])
    if tokens * topk <= 24:
        act_fp8, act_scale = torch.ops.custom_op.vllm_qwen4_moe_fp8_w13_trans(
            x_fp8, x_scale, w13_fp8_t, w13_scale, topk_ids, topk_ids, topk_ids, topk, float(fp8_max)
        )
        ys = torch.ops.custom_op.vllm_qwen4_moe_fp8_w2_trans(
            act_fp8, act_scale, w2_fp8_t, w2_scale, topk_weights, topk_ids, topk_ids, topk_ids
        )
        return torch.ops.custom_op.vllm_qwen4_moe_sum_k(ys)
    num_experts = int(w13_fp8_t.shape[0])
    inter_dim = int(w13_fp8_t.shape[2]) // 2
    hidden_size = int(w2_fp8_t.shape[2])
    u_exp, u_tok, w13_q, w2_q = torch.ops.custom_op.vllm_qwen4_moe_plan256(
        topk_ids, num_experts, inter_dim // 256, hidden_size // 256
    )
    act_fp8, act_scale = torch.ops.custom_op.vllm_qwen4_moe_fp8_w13_trans(
        x_fp8, x_scale, w13_fp8_t, w13_scale, u_exp, u_tok, w13_q, topk, float(fp8_max)
    )
    ys = torch.ops.custom_op.vllm_qwen4_moe_fp8_w2_trans(
        act_fp8, act_scale, w2_fp8_t, w2_scale, topk_weights, u_exp, u_tok, w2_q
    )
    return torch.ops.custom_op.vllm_qwen4_moe_sum_k(ys)
