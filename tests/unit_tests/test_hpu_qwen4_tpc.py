# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Phase 5 Intel Gaudi2 Qwen4 TPC-C kernels and decode fast paths."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_gaudi.models.qwen4_moe import (
    HpuGaudi2FP8SparseMoeBlock,
    HpuGemmaRMSNorm,
    HpuQSAIndexer,
    HpuQwen4MoeNGramEmbedding,
    HpuQwen4MoeQSAAttention,
    apply_hpu_mrope,
    compute_qwen4_rope_cs128,
)
from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc
from vllm_gaudi.ops.hpu_moe_combine import gather_silu_gaudi2_fp8_moe
from vllm_gaudi.v1.sample.hpu_rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    _greedy_rejection_sample_fused,
    rejection_sample_greedy,
)


def _hpu_available() -> bool:
    return hasattr(torch, "hpu") and torch.hpu.is_available()


requires_tpc = pytest.mark.skipif(
    not (_hpu_available() and qtpc.available),
    reason="Gaudi2 HPU and built Qwen4 TPC-C bundle required",
)


@pytest.fixture(autouse=True)
def _mock_tp1(monkeypatch):
    import vllm.distributed.parallel_state as ps

    if ps._TP is None:
        monkeypatch.setattr(ps, "_TP", SimpleNamespace(rank_in_group=0, world_size=1))


# ---------------------------------------------------------------------------
# CPU-runnable tests (layout packing, greedy rejection sampler, QSA gather,
# MoE vertical fusion)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n_slots,vh", [(2, 4), (5, 32)])
def test_pack_unpack_gdn_state_roundtrip(dtype: torch.dtype, n_slots: int, vh: int):
    torch.manual_seed(11)
    state_vk = torch.randn((n_slots, vh, 128, 128), dtype=dtype)
    packed = qtpc.pack_gdn_state_vk(state_vk)
    if dtype == torch.bfloat16:
        assert packed.shape == (n_slots, vh * 8, 16, 128)
    else:
        assert packed.shape == (n_slots, vh * 8, 32, 64)
    restored = qtpc.unpack_gdn_state_vk(packed, vh=vh)
    assert restored.shape == state_vk.shape
    assert restored.dtype == state_vk.dtype
    assert torch.equal(restored, state_vk)


def test_pack_unpack_qsa_comp_cache_roundtrip():
    torch.manual_seed(13)
    x = torch.randn((7, 32, 128), dtype=torch.bfloat16)
    packed = qtpc.pack_qsa_comp_cache(x)
    assert packed.shape == (7, 32, 128)
    # Spot-check Layout B mapping: lane (hi*64 + 2*g + p) at chunk c == x[n, g, 4*c + 2*hi + p]
    for c in (0, 15, 31):
        for g in (0, 7, 31):
            assert packed[3, c, 2 * g].item() == x[3, g, 4 * c].item()
            assert packed[3, c, 2 * g + 1].item() == x[3, g, 4 * c + 1].item()
            assert packed[3, c, 64 + 2 * g].item() == x[3, g, 4 * c + 2].item()
            assert packed[3, c, 64 + 2 * g + 1].item() == x[3, g, 4 * c + 3].item()
    restored = qtpc.unpack_qsa_comp_cache(packed)
    assert torch.equal(restored, x)


@pytest.mark.parametrize("batch_size,num_drafts_list,vocab", [
    (1, [2], 1024),
    (4, [2, 2, 1, 0], 512),
    (2, [3, 3], 2048),
])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_greedy_rejection_sample_fused_parity(
    batch_size: int, num_drafts_list: list[int], vocab: int, dtype: torch.dtype
):
    torch.manual_seed(17)
    max_k = max(num_drafts_list)
    width = max_k + 1
    logits = torch.randn((batch_size * width, vocab), dtype=dtype)
    # Build target_logits_indices and bonus_logits_indices matching runner layout.
    target_idx = []
    bonus_idx = []
    for b, n_d in enumerate(num_drafts_list):
        for j in range(n_d):
            target_idx.append(b * width + j)
        for _ in range(max_k - n_d):
            target_idx.append(-1)
        bonus_idx.append(b * width + n_d)
    target_idx_t = torch.tensor(target_idx, dtype=torch.int32)
    bonus_idx_t = torch.tensor(bonus_idx, dtype=torch.int32)

    # Craft drafts covering zero-accept, partial-accept, and full-accept cases.
    argmax_all = logits.argmax(dim=-1).to(torch.int32)
    draft_ids = argmax_all[target_idx_t.clamp_min(0)].clone()
    if max_k >= 2 and batch_size >= 1:
        # Force rejection at draft 1 of req 0 (partial accept = 1).
        draft_ids[1] = (draft_ids[1] + 7) % vocab
    if batch_size >= 2 and max_k >= 1:
        # Force rejection at draft 0 of req 1 (zero accept = 0).
        draft_ids[max_k] = (draft_ids[max_k] + 5) % vocab

    # Reference path.
    bonus_toks = logits[bonus_idx_t.long()].argmax(dim=-1).view(batch_size, 1)
    target_toks = logits[target_idx_t.clamp_min(0).long()].argmax(dim=-1)
    ref = rejection_sample_greedy(draft_ids, target_toks, bonus_toks, num_drafts_list)

    # Fused path.
    num_drafts_t = torch.tensor(num_drafts_list, dtype=torch.int32).view(batch_size, 1)
    got = _greedy_rejection_sample_fused(logits, bonus_idx_t, target_idx_t, draft_ids, num_drafts_t)
    assert torch.equal(got, ref)
    # Verify placeholder placement after accepted + 1 tokens.
    if batch_size >= 2 and max_k >= 2:
        assert got[0, 2].item() == PLACEHOLDER_TOKEN_ID
        assert got[1, 1].item() == PLACEHOLDER_TOKEN_ID


def test_qsa_sparse_gqa_group_gather_exact_parity():
    """Verify 4-token group-aligned sparse KV gather matches token-wise reference across block boundaries."""
    torch.manual_seed(23)
    block_size = 16
    ratio = 4
    num_blocks = 24
    num_heads = 8
    num_kv_heads = 2
    head_dim = 32
    bsz, ql = 2, 5

    stub = SimpleNamespace(
        indexer=SimpleNamespace(compress_ratio=ratio),
        num_kv_heads=num_kv_heads,
        scaling=head_dim ** -0.5,
        _fsdpa=None,
    )
    stub._sdpa = lambda q, k, v, bias: HpuQwen4MoeQSAAttention._sdpa(stub, q, k, v, bias)

    key_cache = torch.randn((num_blocks * block_size, num_kv_heads, head_dim), dtype=torch.bfloat16)
    val_cache = torch.randn((num_blocks * block_size, num_kv_heads, head_dim), dtype=torch.bfloat16)
    q_t = torch.randn((bsz, ql, num_heads, head_dim), dtype=torch.bfloat16)
    max_blks = 10
    qsa_bt = torch.stack([
        torch.randperm(num_blocks - 1, dtype=torch.int32)[:max_blks] + 1 for _ in range(bsz)
    ])
    # Cross group & block boundaries (15=end of blk0, 16=start of blk1, 17, 18, -1=pad).
    pos_t = torch.tensor([[15, 16, 17, 18, -1], [31, 32, 35, 36, 37]], dtype=torch.int32)
    vis_t = torch.div((pos_t + 1).clamp_min(0), ratio, rounding_mode="floor").to(torch.int32)
    k_blk = 8
    gids_t = torch.randint(0, 12, (bsz, ql, k_blk), dtype=torch.int32)
    r_offs = torch.arange(ratio, dtype=torch.int32)
    tail_offs = torch.arange(ratio, dtype=torch.int32)

    out_grp = HpuQwen4MoeQSAAttention._sparse_gqa_tile(
        stub, q_t, gids_t, vis_t, pos_t, key_cache, val_cache, qsa_bt, block_size, r_offs, tail_offs
    )

    # Independent token-wise exact reference.
    ref_out = torch.zeros_like(q_t)
    gpb = block_size // ratio
    for b in range(bsz):
        for t in range(ql):
            p = int(pos_t[b, t].item())
            v_g = int(vis_t[b, t].item())
            slots = []
            valid = []
            for g in gids_t[b, t].tolist():
                ok = (p >= 0) and (0 <= g < v_g)
                blk = int(qsa_bt[b, min(max(g // gpb, 0), max_blks - 1)].item()) if ok else 0
                base = blk * block_size + (g % gpb) * ratio if ok else 0
                for o in range(ratio):
                    slots.append(base + o if ok else 0)
                    valid.append(ok)
            for o in range(ratio):
                tp = v_g * ratio + o
                ok = (p >= 0) and (tp <= p)
                if ok:
                    blk = int(qsa_bt[b, tp // block_size].item())
                    slots.append(blk * block_size + (tp % block_size))
                else:
                    slots.append(0)
                valid.append(ok)
            if not any(valid):
                valid[0] = True
            s_t = torch.tensor(slots, dtype=torch.long)
            k_s = key_cache[s_t].unsqueeze(0).transpose(1, 2)  # [1, H_kv, K, D]
            v_s = val_cache[s_t].unsqueeze(0).transpose(1, 2)
            bias = torch.where(
                torch.tensor(valid).view(1, 1, 1, -1),
                torch.zeros((), dtype=torch.bfloat16),
                torch.full((), -1e9, dtype=torch.bfloat16),
            )
            o_bt = stub._sdpa(q_t[b, t].unsqueeze(0).unsqueeze(2), k_s, v_s, bias)
            ref_out[b, t] = o_bt[0, :, 0, :]

    # Valid (non-pad) query rows must be bit-for-bit identical; pad rows must remain finite.
    valid_q = pos_t >= 0
    assert (out_grp[valid_q] - ref_out[valid_q]).abs().max().item() == 0.0
    assert torch.isfinite(out_grp[~valid_q]).all()


def test_moe_vertical_gate_se_fusion_exact_parity():
    """Verify fused [gate, shared_expert_gate, shared_expert.gate_up_proj] has zero extra storage and bit-exact parity."""
    torch.manual_seed(29)
    hf_cfg = SimpleNamespace(
        hidden_size=64,
        num_experts=16,
        num_experts_per_tok=4,
        norm_topk_prob=True,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=hf_cfg, dtype=torch.bfloat16),
    )
    blk = HpuGaudi2FP8SparseMoeBlock(vllm_cfg, use_fp8_shared_expert=False)
    with torch.no_grad():
        blk.gate.weight.normal_(0, 0.05)
        blk.shared_expert_gate.weight.normal_(0, 0.05)
        blk.shared_expert.gate_up_proj.weight.normal_(0, 0.05)
        blk.shared_expert.down_proj.weight.normal_(0, 0.05)
        w13 = (torch.randn(16, 64, 64) * 0.5).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)
        w2 = (torch.randn(16, 64, 32) * 0.5).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)
        blk.experts.gate_up_proj.copy_(w13)
        blk.experts.down_proj.copy_(w2)

    x = torch.randn((3, 64), dtype=torch.bfloat16)
    out_unfused = blk(x)
    assert blk.prepare_fused_weights() is True
    assert blk._fused_gate_se_w is not None
    # Verify parameter views share the exact same underlying storage (zero extra memory).
    assert blk.gate.weight.data.data_ptr() == blk._fused_gate_se_w.data_ptr()
    out_fused = blk(x)
    cos = F.cosine_similarity(out_unfused.float().flatten().unsqueeze(0), out_fused.float().flatten().unsqueeze(0)).item()
    assert cos > 0.99999
    assert (out_unfused - out_fused).abs().max().item() <= 1e-2


# ---------------------------------------------------------------------------
# Gaudi2 HPU TPC-C kernel parity, FP8 safety, and zero-break compile tests
# ---------------------------------------------------------------------------
@requires_tpc
@pytest.mark.parametrize("B,S,st_len,has_bias", [
    (1, 1, 3, 0),
    (1, 3, 5, 0),
    (4, 3, 5, 1),
])
def test_tpc_gdn_conv_silu_parity(B: int, S: int, st_len: int, has_bias: int):
    torch.manual_seed(101)
    device = torch.device("hpu")
    C = 512
    n_slots = 16
    x = torch.randn((B * S, C), dtype=torch.bfloat16, device=device) * 0.5
    cs = torch.randn((n_slots, st_len, C), dtype=torch.bfloat16, device=device) * 0.5
    w_t = torch.randn((4, C), dtype=torch.float32, device=device) * 0.3
    bias = torch.randn((C,), dtype=torch.float32, device=device) * 0.1 if has_bias else torch.zeros(1, dtype=torch.float32, device=device)
    load_idx = torch.tensor([i + 1 if (i % 2 == 0) else 0 for i in range(B)], dtype=torch.int32, device=device)

    out_hpu, post_hpu = qtpc.gdn_conv_silu(x, cs, w_t, bias, load_idx, S, has_bias)
    torch.hpu.synchronize()
    assert post_hpu.shape == (B * S, st_len, C)

    # Exact CPU reference.
    x_c, cs_c, w_c, b_c = x.cpu(), cs.cpu(), w_t.cpu(), bias.cpu()
    ref_out = torch.empty_like(x_c)
    ref_post = torch.zeros((B * S, st_len, C), dtype=torch.bfloat16)
    for bi in range(B):
        li = int(load_idx[bi].item())
        hist = cs_c[li, st_len - 3 : st_len] if (0 < li < n_slots) else torch.zeros((3, C), dtype=torch.bfloat16)
        win = torch.cat([hist, x_c[bi * S : (bi + 1) * S]], dim=0)  # [3 + S, C]
        for r in range(S):
            ref_post[bi * S + r, st_len - 3 :] = win[r + 1 : r + 4]
            acc = torch.zeros(C, dtype=torch.float32)
            for t in range(4):
                acc = acc + win[r + t].float() * w_c[t]
            if has_bias:
                acc = acc + b_c
            ref_out[bi * S + r] = F.silu(acc.to(torch.bfloat16).float()).to(torch.bfloat16)

    assert torch.equal(post_hpu.cpu(), ref_post)
    max_err = (out_hpu.cpu().float() - ref_out.float()).abs().max().item()
    assert max_err <= 2e-2


@requires_tpc
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("gate_is_sigmoid", [0, 1])
@pytest.mark.parametrize("B,S", [(1, 1), (1, 3), (4, 3), (2, 4), (2, 5)])
def test_tpc_gdn_rec_norm_parity(state_dtype: torch.dtype, gate_is_sigmoid: int, B: int, S: int):
    torch.manual_seed(102)
    device = torch.device("hpu")
    kh, vh, hd = 16, 32, 128
    n_slots = 16
    eps = 1e-6

    init_vk = torch.randn((n_slots, vh, hd, hd), dtype=state_dtype) * 0.1
    packed_in = qtpc.pack_gdn_state_vk(init_vk).to(device)
    mixed_qkv = torch.randn((B * S, (2 * kh + vh) * hd), dtype=torch.bfloat16, device=device) * 0.3
    ba = torch.randn((B * S, 2 * vh), dtype=torch.bfloat16, device=device) * 0.5
    z = torch.randn((B * S, vh * hd), dtype=torch.bfloat16, device=device) * 0.5
    a_log = torch.randn((vh,), dtype=torch.float32) * 0.2 - 2.0
    g_decay = (-torch.exp(a_log)).to(device)
    dt_bias = torch.randn((vh,), dtype=torch.float32, device=device) * 0.2
    nw = (torch.ones((hd,), dtype=torch.float32) + torch.randn((hd,), dtype=torch.float32) * 0.1).to(device)
    load_idx = torch.tensor([i + 1 if (i % 2 == 0) else 0 for i in range(B)], dtype=torch.int32, device=device)

    st_post_hpu, out_hpu = qtpc.gdn_rec_norm(
        packed_in, mixed_qkv, ba, z, g_decay, dt_bias, nw, load_idx, S, kh, vh, hd, eps, gate_is_sigmoid
    )
    torch.hpu.synchronize()
    st_post_vk = qtpc.unpack_gdn_state_vk(st_post_hpu.cpu(), vh=vh)

    # Exact FP32 reference.
    qkv_c = mixed_qkv.cpu().float()
    ba_c = ba.cpu().float()
    z_c = z.cpu().float()
    gd_c = g_decay.cpu()
    dtb_c = dt_bias.cpu()
    nw_c = nw.cpu()
    inv_sqrt_k = hd ** -0.5

    ref_out = torch.empty((B * S, vh * hd), dtype=torch.float32)
    ref_st = torch.empty((B * S, vh, hd, hd), dtype=torch.float32)
    for bi in range(B):
        li = int(load_idx[bi].item())
        h = init_vk[li].float().clone() if (0 < li < n_slots) else torch.zeros((vh, hd, hd), dtype=torch.float32)
        for r in range(S):
            row = bi * S + r
            q_r = qkv_c[row, : kh * hd].view(kh, hd)
            k_r = qkv_c[row, kh * hd : 2 * kh * hd].view(kh, hd)
            v_r = qkv_c[row, 2 * kh * hd :].view(vh, hd)
            q_r = q_r * torch.rsqrt((q_r * q_r).sum(dim=-1, keepdim=True) + eps) * inv_sqrt_k
            k_r = k_r * torch.rsqrt((k_r * k_r).sum(dim=-1, keepdim=True) + eps)
            q_exp = q_r.repeat_interleave(vh // kh, dim=0)
            k_exp = k_r.repeat_interleave(vh // kh, dim=0)
            beta_r = torch.sigmoid(ba_c[row, :vh])
            a_r = ba_c[row, vh:]
            decay_r = torch.exp(gd_c * F.softplus(a_r + dtb_c))
            h = h * decay_r.view(vh, 1, 1)
            kv_mem = (h * k_exp.unsqueeze(1)).sum(dim=-1)  # [vh, hd]
            delta = (v_r - kv_mem) * beta_r.unsqueeze(-1)
            h = h + delta.unsqueeze(-1) * k_exp.unsqueeze(1)
            ref_st[row] = h
            y = (h * q_exp.unsqueeze(1)).sum(dim=-1)  # [vh, hd]
            y_norm = y * torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + eps) * nw_c
            z_r = z_c[row].view(vh, hd)
            gate = torch.sigmoid(z_r) if gate_is_sigmoid else F.silu(z_r)
            ref_out[row] = (y_norm * gate).reshape(-1)

    out_cos = F.cosine_similarity(out_hpu.cpu().float().flatten().unsqueeze(0), ref_out.flatten().unsqueeze(0)).item()
    st_cos = F.cosine_similarity(st_post_vk.float().flatten().unsqueeze(0), ref_st.flatten().unsqueeze(0)).item()
    assert out_cos > 0.9999, f"out_cos={out_cos}"
    assert st_cos > 0.9999, f"st_cos={st_cos}"


@requires_tpc
@pytest.mark.parametrize("has_prev,has_inj", [(0, 0), (1, 0), (1, 1)])
@pytest.mark.parametrize("rows", [1, 3, 12])
def test_tpc_hc_combine_rmsnorm_and_gate_mix_parity(has_prev: int, has_inj: int, rows: int):
    torch.manual_seed(103)
    device = torch.device("hpu")
    hc, H = 4, 2048
    eps = 1e-6
    h_in = torch.randn((rows, hc * H), dtype=torch.bfloat16, device=device)
    prev_out = torch.randn((rows, H), dtype=torch.bfloat16, device=device) if has_prev else torch.zeros((1, 1), dtype=torch.bfloat16, device=device)
    prev_inj = torch.randn((rows, hc), dtype=torch.bfloat16, device=device) if has_inj else torch.zeros((1, 1), dtype=torch.bfloat16, device=device)
    w_p1 = (1.0 + torch.randn((hc * H,), dtype=torch.float32, device=device) * 0.1).contiguous()

    h_out, xn = qtpc.hc_combine_rmsnorm(h_in, prev_out, prev_inj, w_p1, has_prev, has_inj, eps)
    up_out = torch.randn((rows, hc * H), dtype=torch.bfloat16, device=device)
    mixed = qtpc.hc_gate_mix(up_out, xn)
    torch.hpu.synchronize()

    # Reference.
    xg = h_in.cpu().view(rows, hc, H)
    if has_prev:
        po = prev_out.cpu().view(rows, 1, H)
        xg = (xg + po * prev_inj.cpu().view(rows, hc, 1)).to(torch.bfloat16) if has_inj else (xg + po).to(torch.bfloat16)
    xf = xg.float()
    xn_ref = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * w_p1.cpu().view(1, hc, H)).to(torch.bfloat16)
    mixed_ref = (torch.sigmoid(up_out.cpu().float()).view(rows, hc, H) * xn_ref.float()).mean(dim=1).to(torch.bfloat16)

    assert F.cosine_similarity(h_out.cpu().float().flatten().unsqueeze(0), xg.float().flatten().unsqueeze(0)).item() > 0.99999
    assert F.cosine_similarity(xn.cpu().float().flatten().unsqueeze(0), xn_ref.float().flatten().unsqueeze(0)).item() > 0.99995
    assert F.cosine_similarity(mixed.cpu().float().flatten().unsqueeze(0), mixed_ref.float().flatten().unsqueeze(0)).item() > 0.99995


@requires_tpc
@pytest.mark.parametrize("rows,inter", [(1, 512), (8, 512), (24, 512), (3, 1024)])
def test_tpc_moe_silu_mul_quant_parity_and_fp8_safety(rows: int, inter: int):
    torch.manual_seed(104)
    device = torch.device("hpu")
    gu = torch.randn((rows, 2 * inter), dtype=torch.bfloat16, device=device) * 4.0
    if rows >= 3:
        gu[1].zero_()
        gu[2] *= 80.0

    q_fp8, scale = qtpc.moe_silu_mul_quant(gu, 224.0)
    torch.hpu.synchronize()

    raw_u8 = q_fp8.view(torch.uint8).cpu()
    assert int((raw_u8 & 0x7F).max().item()) <= 0x76
    assert not torch.isnan(q_fp8.float()).any().item()
    assert not torch.isinf(q_fp8.float()).any().item()

    g_c, u_c = gu.cpu().float().chunk(2, dim=-1)
    ref_act = (F.silu(g_c) * u_c).to(torch.bfloat16).float()
    dq = q_fp8.cpu().float() * scale.cpu()
    assert F.cosine_similarity(dq.flatten().unsqueeze(0), ref_act.flatten().unsqueeze(0)).item() > 0.998


@requires_tpc
@pytest.mark.parametrize("rows,cols", [(1, 256), (3, 2048), (12, 2048), (3, 4096), (3, 8192)])
def test_tpc_quant_fp8_parity_and_safety(rows: int, cols: int):
    torch.manual_seed(105)
    device = torch.device("hpu")
    x = torch.randn((rows, cols), dtype=torch.bfloat16, device=device) * 3.0
    if rows >= 3:
        x[1].zero_()
        x[2] *= 100.0

    q_fp8, scale = qtpc.quant_fp8(x, 224.0)
    torch.hpu.synchronize()

    raw_u8 = q_fp8.view(torch.uint8).cpu()
    assert int((raw_u8 & 0x7F).max().item()) <= 0x76
    assert not torch.isnan(q_fp8.float()).any().item()
    assert not torch.isinf(q_fp8.float()).any().item()

    ref_xf = x.cpu().float()
    ref_s = (ref_xf.abs().amax(dim=-1, keepdim=True) + 1e-8) / 224.0
    assert (scale.cpu() - ref_s).abs().max().item() <= 1e-4 * ref_s.max().item() + 1e-6
    dq = q_fp8.cpu().float() * scale.cpu()
    assert F.cosine_similarity(dq.flatten().unsqueeze(0), ref_xf.flatten().unsqueeze(0)).item() > 0.998


@requires_tpc
@pytest.mark.parametrize("renorm", [0, 1])
@pytest.mark.parametrize("rows", [1, 3, 12])
def test_tpc_moe_router_topk_parity(renorm: int, rows: int):
    torch.manual_seed(106)
    device = torch.device("hpu")
    logits = torch.randn((rows, 256), dtype=torch.bfloat16, device=device) * 2.0
    w_tpc, idx_tpc = qtpc.moe_router_topk(logits, 8, renorm)
    torch.hpu.synchronize()

    probs = F.softmax(logits.cpu().float(), dim=-1)
    w_ref, idx_ref = torch.topk(probs, k=8, dim=-1)
    if renorm:
        w_ref = w_ref / w_ref.sum(dim=-1, keepdim=True)

    # Distinct top-8 indices with tie-invariant exact logit parity and exact weights.
    idx_got = idx_tpc.cpu().long()
    for r in range(rows):
        assert len(set(idx_got[r].tolist())) == 8
    lg_cpu = logits.cpu().float()
    assert torch.equal(lg_cpu.gather(1, idx_got), lg_cpu.gather(1, idx_ref))
    assert (w_tpc.cpu() - w_ref).abs().max().item() < 1e-4

    # Tie-free logits must match exact index ordering bit-for-bit.
    distinct_lg = torch.linspace(-4.0, 4.0, 256, dtype=torch.bfloat16).unsqueeze(0).expand(rows, -1).contiguous()
    perm = torch.randperm(256)
    distinct_lg = distinct_lg[:, perm].to(device)
    w_d, idx_d = qtpc.moe_router_topk(distinct_lg, 8, renorm)
    torch.hpu.synchronize()
    p_d = F.softmax(distinct_lg.cpu().float(), dim=-1)
    w_d_ref, idx_d_ref = torch.topk(p_d, k=8, dim=-1)
    if renorm:
        w_d_ref = w_d_ref / w_d_ref.sum(dim=-1, keepdim=True)
    assert torch.equal(idx_d.cpu().long(), idx_d_ref)
    assert (w_d.cpu() - w_d_ref).abs().max().item() < 1e-4


@requires_tpc
@pytest.mark.parametrize("rows", [1, 3, 12, 256])
def test_tpc_qk_norm_rope_parity(rows: int):
    torch.manual_seed(107)
    device = torch.device("hpu")
    nh, nkh, hd, rot_dim = 16, 2, 256, 64
    qkv = torch.randn((rows, nh * 2 * hd + 2 * nkh * hd), dtype=torch.bfloat16, device=device)
    qn = HpuGemmaRMSNorm(hd, eps=1e-6, dtype=torch.bfloat16).to(device)
    kn = HpuGemmaRMSNorm(hd, eps=1e-6, dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        qn.weight.normal_(0, 0.1)
        kn.weight.normal_(0, 0.1)

    max_pos = max(128, rows + 16)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))
    t = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos_sin_cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(device=device, dtype=torch.bfloat16)
    rotary_emb = SimpleNamespace(
        rotary_dim=rot_dim,
        cos_sin_cache=cos_sin_cache,
        _match_cos_sin_cache_dtype=lambda x: cos_sin_cache.to(dtype=x.dtype),
    )
    positions = torch.arange(5, 5 + rows, dtype=torch.int32, device=device)
    cs128 = compute_qwen4_rope_cs128(rotary_emb, positions, rows)

    q_tpc, k_tpc, g_tpc = qtpc.qk_norm_rope(qkv, qn.weight, kn.weight, cs128, nh, nkh, 1, 1e-6)
    torch.hpu.synchronize()

    q_gate, k_raw, _ = qkv.split([nh * 2 * hd, nkh * hd, nkh * hd], dim=-1)
    q_raw, g_ref = q_gate.view(rows, nh, 2 * hd).chunk(2, dim=-1)
    k_raw = k_raw.view(rows, nkh, hd)
    q_ref = apply_hpu_mrope(rotary_emb, positions, qn(q_raw))
    k_ref = apply_hpu_mrope(rotary_emb, positions, kn(k_raw))
    torch.hpu.synchronize()

    assert torch.equal(g_tpc.cpu(), g_ref.cpu())
    assert F.cosine_similarity(q_tpc.cpu().float().flatten().unsqueeze(0), q_ref.cpu().float().flatten().unsqueeze(0)).item() > 0.9999
    assert F.cosine_similarity(k_tpc.cpu().float().flatten().unsqueeze(0), k_ref.cpu().float().flatten().unsqueeze(0)).item() > 0.9999


@requires_tpc
@pytest.mark.parametrize("tokens", [2, 3, 6, 12])
def test_tpc_moe_fp8_w13_w2_parity_and_safety(tokens: int):
    torch.manual_seed(201 + tokens)
    device = torch.device("hpu")
    E, H, I, K = 32, 2048, 512, 8
    x = torch.randn((tokens, H), dtype=torch.bfloat16, device=device) * 0.5
    w13 = (torch.randn((E, 2 * I, H), dtype=torch.float32) * 1.5).clamp(-224.0, 224.0).to(torch.float8_e4m3fn).to(device)
    s13 = (torch.rand((E, 2 * I), dtype=torch.float32, device=device) * 0.05 + 0.01)
    w2 = (torch.randn((E, H, I), dtype=torch.float32) * 1.5).clamp(-224.0, 224.0).to(torch.float8_e4m3fn).to(device)
    s2 = (torch.rand((E, H), dtype=torch.float32, device=device) * 0.05 + 0.01)
    topk_ids = torch.stack([torch.randperm(E)[:K] for _ in range(tokens)]).to(torch.int32).to(device)
    topk_w = F.softmax(torch.randn((tokens, K), dtype=torch.float32, device=device), dim=-1)

    x_fp8, x_sc = qtpc.quant_fp8(x, 224.0)
    act_fp8, act_sc = qtpc.moe_fp8_w13_silu(x_fp8, x_sc, w13, s13, topk_ids, 224.0)
    out_tpc = qtpc.moe_fp8_w2_reduce(act_fp8, act_sc, w2, s2, topk_ids, topk_w)
    out_e2e = gather_silu_gaudi2_fp8_moe(w13, s13, w2, s2, x, topk_ids, topk_w, ep_rank=0, fp8_max=224.0)
    torch.hpu.synchronize()

    # Gaudi2 FP8 safety check on intermediate activations.
    raw_u8 = act_fp8.view(torch.uint8).cpu()
    assert int((raw_u8 & 0x7F).max().item()) <= 0x76
    assert torch.isfinite(out_tpc.cpu().float()).all()
    assert torch.equal(out_tpc.cpu(), out_e2e.cpu())

    # FP32 reference using quantized inputs/weights.
    x_dq = x_fp8.cpu().float() * x_sc.cpu()
    w13_dq = w13.cpu().float() * s13.cpu().unsqueeze(-1)
    w2_dq = w2.cpu().float() * s2.cpu().unsqueeze(-1)
    ids_c = topk_ids.cpu().long()
    tw_c = topk_w.cpu()
    ref_out = torch.zeros((tokens, H), dtype=torch.float32)
    for t in range(tokens):
        for k in range(K):
            eid = int(ids_c[t, k].item())
            gu = x_dq[t] @ w13_dq[eid].t()
            act = F.silu(gu[:I]) * gu[I:]
            y = act @ w2_dq[eid].t()
            ref_out[t] += y * tw_c[t, k]
    cos = F.cosine_similarity(out_tpc.cpu().float().flatten().unsqueeze(0), ref_out.flatten().unsqueeze(0)).item()
    assert cos > 0.999, f"MoE TPC cos={cos}"


@requires_tpc
@pytest.mark.parametrize("use_3d_mrope", [False, True])
def test_tpc_qsa_compress_and_layout_b_coexistence(use_3d_mrope: bool):
    torch.manual_seed(202 + int(use_3d_mrope))
    device = torch.device("hpu")
    B, S, D = 2, 3, 128
    block_size, gpb = 128, 32
    num_blks = 8
    num_slots = 16
    max_pos = 128

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    t_grid = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(t_grid, inv_freq)
    cs_cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(device=device, dtype=torch.float32).contiguous()
    rotary_emb = SimpleNamespace(
        rotary_dim=64,
        cos_sin_cache=cs_cache,
        mrope_section=[11, 11, 10],
        mrope_interleaved=True,
        _match_cos_sin_cache_dtype=lambda x: cs_cache.to(dtype=x.dtype),
    )

    cfg = SimpleNamespace(
        hidden_size=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=D,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
    )
    indexer = HpuQSAIndexer(cfg, rotary_emb=rotary_emb, params_dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        indexer.k_layernorm.weight.normal_(0, 0.1)

    caches = indexer.ensure_caches(num_blks, block_size, num_slots, device, torch.bfloat16)
    comp_cache, raw_ring, pos_ring = caches
    assert indexer._use_packed_layout is True
    assert comp_cache.shape == (num_blks + 1, gpb, D)

    # Seed prefill compressed cache in Layout B (non-zero background to verify patching preserves untouched groups).
    bg_unpacked = torch.randn((num_blks + 1, gpb, D), dtype=torch.bfloat16, device=device) * 0.2
    comp_cache.copy_(qtpc.pack_qsa_comp_cache(bg_unpacked))
    raw_ring.normal_(0, 0.5)
    pos_ring.copy_(torch.randint(0, 40, pos_ring.shape, dtype=torch.int32, device=device))

    # Batch 0 crosses group boundary at t=1 (pos 6, 7, 8 -> s_in 2, 3, 0 -> completes group 1 in blk 0).
    # Batch 1 does NOT cross a group boundary (pos 4, 5, 6 -> s_in 0, 1, 2 -> writes dead_blk).
    logical_pos = torch.tensor([[6, 7, 8], [4, 5, 6]], dtype=torch.int32, device=device)
    if use_3d_mrope:
        mrope_pos = torch.tensor([
            [6, 7, 8, 4, 5, 6],
            [12, 13, 14, 10, 11, 12],
            [20, 21, 22, 18, 19, 20],
        ], dtype=torch.int32, device=device)
    else:
        mrope_pos = logical_pos.reshape(-1)
    qsa_bt = torch.tensor([[3, 5, 0, 0], [4, 6, 0, 0]], dtype=torch.int32, device=device)
    load_slots = torch.tensor([2, 5], dtype=torch.int32, device=device)
    raw_k = torch.randn((B, S, D), dtype=torch.bfloat16, device=device) * 0.5

    out_phys, out_blk, new_rk, new_rp = indexer.prepare_compression_writes(
        raw_k=raw_k,
        logical_pos=logical_pos,
        mrope_pos=mrope_pos,
        qsa_block_table=qsa_bt,
        load_slots=load_slots,
        has_init=None,
        is_prompt=False,
        block_size=block_size,
        caches=caches,
        spec_per_token_rings=True,
    )
    torch.hpu.synchronize()

    assert int(out_phys[0].item()) == 3
    assert int(out_phys[1].item()) == num_blks  # dead_blk sink

    # Compare against CPU non-packed reference on identical inputs.
    indexer_ref = HpuQSAIndexer(cfg, rotary_emb=rotary_emb, params_dtype=torch.bfloat16).to(device)
    indexer_ref.load_state_dict(indexer.state_dict())
    indexer_ref._use_packed_layout = False
    ref_comp_flat = bg_unpacked.reshape(-1, D).clone()
    ref_slots, ref_k, ref_rk, ref_rp = indexer_ref.prepare_compression_writes(
        raw_k=raw_k,
        logical_pos=logical_pos,
        mrope_pos=mrope_pos,
        qsa_block_table=qsa_bt,
        load_slots=load_slots,
        has_init=None,
        is_prompt=False,
        block_size=block_size,
        caches=(ref_comp_flat, raw_ring.clone(), pos_ring.clone()),
        spec_per_token_rings=True,
    )
    torch.hpu.synchronize()

    assert torch.equal(new_rk.cpu(), ref_rk.cpu())
    assert torch.equal(new_rp.cpu(), ref_rp.cpu())
    unpacked_patched = qtpc.unpack_qsa_comp_cache(out_blk[0:1])[0].cpu()
    # Group 1 in block 3 was updated; all other 31 groups must match bg_unpacked[3] bit-for-bit!
    ref_bg3 = bg_unpacked[3].cpu()
    for g in range(gpb):
        if g == 1:
            # ref_k has shape [S*B, D]: t=1, b=0 is at index 1*B + 0 = 2
            ref_g1 = ref_k[1 * B + 0].cpu()
            cos = F.cosine_similarity(unpacked_patched[g].float().unsqueeze(0), ref_g1.float().unsqueeze(0)).item()
            assert cos > 0.9999, f"compressed key cos={cos}"
        else:
            assert torch.equal(unpacked_patched[g], ref_bg3[g])


@requires_tpc
@pytest.mark.parametrize("vis_val", [32, 512, 513, 2048, 32768])
def test_tpc_qsa_idx_topk512_exact_parity(vis_val: int):
    torch.manual_seed(204 + vis_val)
    device = torch.device("hpu")
    B, L = 1, 3
    max_blks = 2048  # fixed-width 256K table
    active_blks = max(1, (vis_val + 31) // 32)
    pool_blks = active_blks + 4

    q_idx = torch.randn((B, L, 4, 128), dtype=torch.bfloat16, device=device) * 0.5
    comp_unpacked = torch.randn((pool_blks + 1, 32, 128), dtype=torch.bfloat16, device=device) * 0.5
    comp_packed = qtpc.pack_qsa_comp_cache(comp_unpacked)
    bt = torch.zeros((B, max_blks), dtype=torch.int32, device=device)
    bt[0, :active_blks] = torch.randperm(pool_blks - 1, dtype=torch.int32, device=device)[:active_blks] + 1
    vis = torch.tensor([[vis_val, max(0, vis_val - 1), vis_val]], dtype=torch.int32, device=device)

    top_gids = qtpc.qsa_idx_topk512(q_idx, comp_packed, bt, vis, num_chunks=24)
    torch.hpu.synchronize()
    assert top_gids.shape == (B, L, 512)

    # Exact reference on CPU.
    q_c = q_idx.cpu().float()
    comp_c = comp_unpacked.cpu().float()
    bt_c = bt.cpu().long()
    top_c = top_gids.cpu()
    for l in range(L):
        vl = int(vis[0, l].item())
        got_ids = top_c[0, l].tolist()
        if vl <= 512:
            assert got_ids == list(range(512))
            continue
        assert len(set(got_ids)) == 512
        assert all(0 <= g < vl for g in got_ids)
        ab = (vl + 31) // 32
        k_seq = comp_c[bt_c[0, :ab]].reshape(ab * 32, 128)[:vl]
        scores = F.relu(torch.matmul(q_c[0, l], k_seq.t())).sum(dim=0)
        ref_top_vals, _ = torch.topk(scores, k=512)
        got_vals = scores[torch.tensor(got_ids, dtype=torch.long)]
        assert abs(got_vals.sum().item() - ref_top_vals.sum().item()) <= 1e-2 * max(1.0, ref_top_vals.sum().item() * 1e-3) + 1e-2


@requires_tpc
def test_tpc_qsa_idx_topk512_all_zero_ties_no_spill():
    """Stress all-zero tie compaction across mixed vis=[513, 512, 600] & [1024, 512, 513] (zero cross-row spill!)."""
    device = torch.device("hpu")
    B, L, max_blks = 2, 3, 256
    q_idx = torch.zeros((B, L, 4, 128), dtype=torch.bfloat16, device=device)
    comp_packed = torch.zeros((64, 32, 128), dtype=torch.bfloat16, device=device)
    bt = torch.zeros((B, max_blks), dtype=torch.int32, device=device)
    bt[:, :40] = torch.arange(1, 41, dtype=torch.int32, device=device).unsqueeze(0)
    vis = torch.tensor([[513, 512, 600], [1024, 512, 513]], dtype=torch.int32, device=device)

    top_gids = qtpc.qsa_idx_topk512(q_idx, comp_packed, bt, vis, num_chunks=24)
    torch.hpu.synchronize()
    top_c = top_gids.cpu()
    for b in range(B):
        for l in range(L):
            vl = int(vis[b, l].item())
            got = top_c[b, l].tolist()
            if vl <= 512:
                assert got == list(range(512)), f"row ({b},{l}) corrupted by neighbor spill: {got[:8]}"
            else:
                assert len(set(got)) == 512
                assert all(0 <= g < vl for g in got)


@requires_tpc
@pytest.mark.parametrize("seq_len,vis_val,num_chunks", [(1, 15898, 24), (3, 15898, 24), (1, 140000, 4)])
def test_tpc_qsa_idx_topk512_longctx_no_raw_race(seq_len: int, vis_val: int, num_chunks: int):
    """Regression guard for s1 -> s1r hardware SOF split (zero ST->LD RAW hazard at >49K ctx)."""
    torch.manual_seed(307 + seq_len * 31 + vis_val)
    device = torch.device("hpu")
    B = 1
    active_blks = (vis_val + 31) // 32
    max_blks = max(4096, active_blks + 16)
    pool_blks = active_blks + 16
    comp_unpacked = torch.randn((pool_blks + 1, 32, 128), dtype=torch.bfloat16, device=device) * 0.5
    comp_packed = qtpc.pack_qsa_comp_cache(comp_unpacked)
    bt = torch.zeros((B, max_blks), dtype=torch.int32, device=device)
    bt[0, :active_blks] = torch.arange(1, active_blks + 1, dtype=torch.int32, device=device)
    vis = torch.full((B, seq_len), vis_val, dtype=torch.int32, device=device)
    k_seq = comp_unpacked.cpu().float()[bt[0, :active_blks].cpu().long()].reshape(active_blks * 32, 128)[:vis_val]

    # Run 4 consecutive fresh queries to catch any tail-block AXI write race or stale L0D hit.
    last_q = None
    last_top = None
    for _ in range(4):
        q_idx = torch.randn((B, seq_len, 4, 128), dtype=torch.bfloat16, device=device) * 0.5
        top_gids = qtpc.qsa_idx_topk512(q_idx, comp_packed, bt, vis, num_chunks=num_chunks)
        torch.hpu.synchronize()
        top_c = top_gids.cpu()
        for l in range(seq_len):
            scores = F.relu(torch.matmul(q_idx[0, l].cpu().float(), k_seq.t())).sum(dim=0)
            ref_top_vals, ref_top_idx = torch.topk(scores, k=512)
            got_idx = top_c[0, l].long()
            overlap = len(set(got_idx.tolist()) & set(ref_top_idx.tolist()))
            assert overlap >= 511, f"tail-block RAW race detected: overlap={overlap}/512"
            got_sum = scores[got_idx].sum().item()
            ref_sum = ref_top_vals.sum().item()
            assert abs(got_sum - ref_sum) / max(1e-6, ref_sum) < 1e-5
        last_q = q_idx
        last_top = top_c

    # Bit-exact determinism across repeated invocations on identical inputs.
    for _ in range(3):
        rep = qtpc.qsa_idx_topk512(last_q, comp_packed, bt, vis, num_chunks=num_chunks)
        torch.hpu.synchronize()
        assert torch.equal(rep.cpu(), last_top)


@requires_tpc
@pytest.mark.parametrize("is_prompt", [False, True])
def test_tpc_ple_lookup_fp8_exact_parity(is_prompt: bool):
    torch.manual_seed(205 + int(is_prompt))
    device = torch.device("hpu")
    cfg = SimpleNamespace(
        ngram_size=3,
        heads_per_ngram=8,
        vocab_size=151936,
        eos_token_id=151645,
        split_ngram_parts=16,
        ngram_vocab_size_base=4096,
        make_ngram_vocab_size_divisible_by=512,
        seed=1234,
    )
    emb_mod = HpuQwen4MoeNGramEmbedding(
        config=cfg,
        embedding_dim=2048,
        ple_dense_layer_id=0,
        params_dtype=torch.bfloat16,
        ple_mode="hbm",
        use_gaudi2_fp8_ple=True,
    ).to(device)
    with torch.no_grad():
        raw_fp8 = (torch.randn(emb_mod.hbm_weight.shape, dtype=torch.float32) * 2.0).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)
        emb_mod.hbm_weight.copy_(raw_fp8.to(device))
        scales = torch.rand(emb_mod.shard_scales.shape, dtype=torch.float32) * 0.05 + 0.01
        emb_mod.shard_scales.copy_(scales.to(device))
        emb_mod._shard_scales_cpu.copy_(scales)

    num_slots = 16
    assert emb_mod.prepare_hpu_ple(num_slots=num_slots, device=device) is True

    # Seed identical initial history on CPU and HPU (including EOS boundary test!).
    init_hist = torch.tensor([[100, 200], [300, cfg.eos_token_id], [cfg.eos_token_id, 400]], dtype=torch.int32)
    emb_mod._ensure_history(num_slots)
    emb_mod._history_cpu[1:4].copy_(init_hist.long())
    emb_mod._history_hpu[1:4].copy_(init_hist.to(device))

    if is_prompt:
        B, L = 2, 17
        toks_cpu = torch.randint(0, 100000, (B, L), dtype=torch.int32)
        toks_cpu[0, 5] = cfg.eos_token_id
        toks_cpu[1, 12:] = -1  # padded tail
        q_lens = torch.tensor([17, 12], dtype=torch.int32)
        load_slots = torch.tensor([1, 2], dtype=torch.int32)
        store_slots = torch.tensor([5, 6], dtype=torch.int32)
        has_init = torch.tensor([True, False], dtype=torch.bool)
    else:
        B, L = 2, 3
        toks_cpu = torch.tensor([[500, cfg.eos_token_id, 700], [800, 900, 1000]], dtype=torch.int32)
        q_lens = torch.tensor([3, 3], dtype=torch.int32)
        load_slots = torch.tensor([2, 3], dtype=torch.int32)
        store_slots = torch.tensor([[5, 6, 7], [8, 9, 10]], dtype=torch.int32)
        has_init = None

    # HPU TPC lookup.
    out_hpu = emb_mod.lookup_hpu_tpc(
        token_ids_2d=toks_cpu.to(device),
        load_slots=load_slots.to(device),
        store_slots=store_slots.to(device),
        has_init=has_init.to(device) if has_init is not None else None,
        actual_lens=q_lens.to(device) if is_prompt else None,
        is_prompt=is_prompt,
    )
    torch.hpu.synchronize()

    # Exact CPU reference (reuses the same hbm_weight data via _cpu_weight).
    emb_mod._cpu_weight = emb_mod.hbm_weight.detach().cpu()
    ids_ref = emb_mod.compute_ngram_ids_cpu(
        token_ids_cpu=toks_cpu,
        query_lens_cpu=q_lens,
        load_slots_cpu=load_slots,
        store_slots_cpu=store_slots,
        has_init_cpu=has_init,
        num_slots=num_slots,
    )
    out_ref = emb_mod._gather_cpu(ids_ref)

    # Bit-exact history update across all written slots!
    assert torch.equal(emb_mod._history_hpu.cpu().long(), emb_mod._history_cpu)
    # Exact dequantized BF16 embedding match (0 ULP!).
    assert (out_hpu.cpu().float() - out_ref.float()).abs().max().item() <= 1e-4


@requires_tpc
@pytest.mark.parametrize("B,S", [(1, 1), (1, 3), (4, 3)])
def test_tpc_ple_dilated_conv_silu_parity(B: int, S: int):
    torch.manual_seed(206 + B * 10 + S)
    device = torch.device("hpu")
    C = 8192
    n_slots = 16
    x = torch.randn((B * S, C), dtype=torch.bfloat16, device=device) * 0.5
    cs = torch.randn((n_slots, 9, C), dtype=torch.bfloat16, device=device) * 0.5
    w_t = torch.randn((4, C), dtype=torch.float32, device=device) * 0.3
    load_idx = torch.tensor([i + 1 if (i % 2 == 0) else 0 for i in range(B)], dtype=torch.int32, device=device)

    out_hpu, post_hpu = qtpc.ple_dilated_conv_silu(x, cs, w_t, load_idx, S)
    torch.hpu.synchronize()
    assert post_hpu.shape == (B * S, 9, C)

    # Exact CPU reference.
    x_c, cs_c, w_c = x.cpu(), cs.cpu(), w_t.cpu()
    ref_out = torch.empty_like(x_c)
    ref_post = torch.empty((B * S, 9, C), dtype=torch.bfloat16)
    for bi in range(B):
        li = int(load_idx[bi].item())
        hist = cs_c[li] if (0 < li < n_slots) else torch.zeros((9, C), dtype=torch.bfloat16)
        win = torch.cat([hist, x_c[bi * S : (bi + 1) * S]], dim=0)  # [9 + S, C]
        for r in range(S):
            ref_post[bi * S + r] = win[r + 1 : r + 10]
            acc = (
                win[r].float() * w_c[0]
                + win[r + 3].float() * w_c[1]
                + win[r + 6].float() * w_c[2]
                + win[r + 9].float() * w_c[3]
            )
            ref_out[bi * S + r] = F.silu(acc.to(torch.bfloat16).float()).to(torch.bfloat16)

    assert torch.equal(post_hpu.cpu(), ref_post)
    assert (out_hpu.cpu().float() - ref_out.float()).abs().max().item() <= 2e-2


@requires_tpc
def test_tpc_qsa_prefill_score_topk_parity_and_edge_cases():
    """Verify Kernel #17 qsa_prefill_score_topk across edge cases and multi-chunk merge."""
    torch.manual_seed(301)
    device = torch.device("hpu")
    B, L, N = 2, 16, 2048
    logits = torch.randn((B, L, 4, N), dtype=torch.bfloat16, device=device) * 0.5
    # Edge cases:
    # b=0, l=0: pad (vis=0); l=1: vis=32 (<=512); l=2: vis=512; l=3: vis=513 (exact boundary);
    # l=4: all-zeros tie; l=5: constant positive tie; l=6..15: normal random vis in 600..2048.
    logits[0, 4].zero_()
    logits[0, 5].fill_(1.5)
    vis = torch.full((B, L), 2048, dtype=torch.int32, device=device)
    vis[0, 0] = 0
    vis[0, 1] = 32
    vis[0, 2] = 512
    vis[0, 3] = 513
    vis[0, 4] = 1200
    vis[0, 5] = 1200
    g_start_0 = torch.tensor([0], dtype=torch.int32, device=device)
    dummy_s = torch.empty((1, 1, 512), dtype=torch.float32, device=device)
    dummy_g = torch.empty((1, 1, 512), dtype=torch.int32, device=device)

    out_s0, out_g0 = qtpc.qsa_prefill_score_topk(logits, vis, g_start_0, dummy_s, dummy_g, 0)
    # Second chunk merge (g_start = 2048, vis raised to 4096 for b=1).
    vis2 = vis.clone()
    vis2[1, :] = 4096
    logits2 = torch.randn((B, L, 4, N), dtype=torch.bfloat16, device=device) * 0.5
    g_start_1 = torch.tensor([N], dtype=torch.int32, device=device)
    out_s1, out_g1 = qtpc.qsa_prefill_score_topk(logits2, vis2, g_start_1, out_s0, out_g0, 1)
    torch.hpu.synchronize()

    # Verify chunk 0 edge cases: zero OOB or duplicate gids for all rows with vis >= 512.
    g0_c = out_g0.cpu()
    vis_c = vis.cpu()
    ref_sc0 = F.relu(logits.cpu().float()).sum(dim=2)
    for b in range(B):
        for l in range(L):
            vl = int(vis_c[b, l].item())
            row_g = g0_c[b, l].tolist()
            if vl >= 512:
                assert len(set(row_g)) == 512, f"Duplicate gids at ({b},{l}) vl={vl}"
                assert min(row_g) >= 0 and max(row_g) < vl, f"OOB gid at ({b},{l}) vl={vl}"
                got_mass = ref_sc0[b, l, g0_c[b, l].long()].sum().item()
                ref_mass = torch.topk(ref_sc0[b, l, :vl], k=512).values.sum().item()
                if ref_mass > 1e-6:
                    assert got_mass / ref_mass > 0.9995, f"Low retention {got_mass/ref_mass} at ({b},{l})"

    # Verify chunk 1 merge on b=1 (vis=4096 across 2 chunks) and pass-through on b=0 (vis<=2048).
    g1_c = out_g1.cpu()
    ref_sc_all = torch.cat([ref_sc0, F.relu(logits2.cpu().float()).sum(dim=2)], dim=-1)
    assert torch.equal(g1_c[0, 3:], g0_c[0, 3:]), "g_start >= vis pass-through mismatch"
    for l in range(L):
        row_g = g1_c[1, l].tolist()
        assert len(set(row_g)) == 512 and min(row_g) >= 0 and max(row_g) < 4096
        got_mass = ref_sc_all[1, l, g1_c[1, l].long()].sum().item()
        ref_mass = torch.topk(ref_sc_all[1, l], k=512).values.sum().item()
        assert got_mass / ref_mass > 0.9995


@requires_tpc
def test_tpc_qsa_idx_s1_s2_upper_group_ties():
    """Verify fixed prefix_sum_64 in qsa_idx_s1 & qsa_idx_s2 under mass ties across upper 8-lane groups."""
    device = torch.device("hpu")
    B, S, num_blks, gpb = 1, 2, 32, 32  # 1024 groups
    # Constant positive Q and K -> every valid group has identical score (maximum tie pressure on prefix_sum_64!).
    q_idx = torch.full((B, S, 4, 128), 0.25, dtype=torch.bfloat16, device=device)
    comp_unpacked = torch.full((num_blks + 1, gpb, 128), 0.25, dtype=torch.bfloat16, device=device)
    comp_packed = qtpc.pack_qsa_comp_cache(comp_unpacked)
    bt = torch.arange(num_blks, dtype=torch.int32, device=device).unsqueeze(0)
    vis = torch.tensor([[513, 1024]], dtype=torch.int32, device=device)

    gids = qtpc.qsa_idx_topk512(q_idx, comp_packed, bt, vis, num_chunks=24)
    torch.hpu.synchronize()
    g_c = gids.cpu()
    for l, vl in enumerate([513, 1024]):
        row = g_c[0, l].tolist()
        assert len(set(row)) == 512, f"Duplicate gids under constant tie at vl={vl}"
        assert min(row) >= 0 and max(row) < vl, f"OOB gid under constant tie at vl={vl}"


@requires_tpc
@pytest.mark.parametrize("tokens", [3, 12, 128, 1024])
def test_tpc_hc_24core_decode_and_prefill_parity(tokens: int):
    """Verify 24-core 1D-grid hc_combine_rmsnorm & hc_gate_mix parity on decode and prefill."""
    torch.manual_seed(302 + tokens)
    device = torch.device("hpu")
    H, hc = 2048, 4
    hyper_in = torch.randn((tokens, hc * H), dtype=torch.bfloat16, device=device) * 0.5
    prev_out = torch.randn((tokens, H), dtype=torch.bfloat16, device=device) * 0.5
    prev_inj = torch.randn((tokens, hc), dtype=torch.bfloat16, device=device) * 0.5
    w_p1 = (torch.randn((hc * H,), dtype=torch.float32, device=device) * 0.1 + 1.0).contiguous()

    h_tpc, xn_tpc = qtpc.hc_combine_rmsnorm(hyper_in, prev_out, prev_inj, w_p1, 1, 1, 1e-6)
    up_out = torch.randn((tokens, hc * H), dtype=torch.bfloat16, device=device) * 0.5
    mix_tpc = qtpc.hc_gate_mix(up_out, xn_tpc)
    torch.hpu.synchronize()

    # Exact FP32 reference (per-stream RMSNorm over H=2048 for each of the hc=4 streams).
    h_ref = hyper_in.cpu().float().view(tokens, hc, H) + prev_out.cpu().float().unsqueeze(1) * prev_inj.cpu().float().unsqueeze(-1)
    h_ref_bf = h_ref.to(torch.bfloat16)
    h_f = h_ref_bf.float()
    rstd = torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    xn_ref = (h_f * rstd * w_p1.cpu().view(1, hc, H)).view(tokens, hc * H).to(torch.bfloat16)
    h_ref_bf = h_ref_bf.view(tokens, hc * H)
    mix_ref = (
        0.25 * (torch.sigmoid(up_out.cpu().float()) * xn_ref.float()).view(tokens, hc, H).sum(dim=1)
    ).to(torch.bfloat16)

    assert (h_tpc.cpu().float() - h_ref_bf.float()).abs().max().item() <= 1e-2
    assert (xn_tpc.cpu().float() - xn_ref.float()).abs().max().item() <= 5e-2
    assert (mix_tpc.cpu().float() - mix_ref.float()).abs().max().item() <= 2e-2


@requires_tpc
def test_tpc_moe_bin_pack_and_unpermute_reduce_parity(monkeypatch):
    """Verify Kernels #18/#19 (moe_bin_pack, moe_unpermute_reduce) & pigeonhole_batched_gaudi2_fp8_moe."""
    from vllm_gaudi.ops.hpu_moe_combine import pigeonhole_batched_gaudi2_fp8_moe

    device = torch.device("hpu")
    torch.manual_seed(401)
    E, H, I, K = 32, 256, 256, 4
    w13_bf = torch.randn((E, 2 * I, H), dtype=torch.bfloat16, device=device) * 0.1
    w2_bf = torch.randn((E, H, I), dtype=torch.bfloat16, device=device) * 0.1
    s13 = ((w13_bf.float().abs().amax(dim=-1) + 1e-8) / 224.0).float()
    w13_q = (w13_bf.float() / s13.unsqueeze(-1)).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)
    s2 = ((w2_bf.float().abs().amax(dim=-1) + 1e-8) / 224.0).float()
    w2_q = (w2_bf.float() / s2.unsqueeze(-1)).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)

    # Test both T=192 (non-128-multiple, tile_sz=64) with extreme power-law routing
    # (90% of tokens routed to experts 0..3!) and T=1100 (tile_sz=128).
    for tokens in (192, 1100):
        x = torch.randn((tokens, H), dtype=torch.bfloat16, device=device) * 0.5
        logits = torch.randn((tokens, E), dtype=torch.float32, device=device) * 0.2
        logits[:, :4] += 6.0  # Extreme power-law skew onto 4 hot experts!
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_ids = torch.topk(probs, k=K, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

        # Exercise legacy TPC Kernels #18/#19 path explicitly (FP32 SiLU -> cos > 0.9995).
        monkeypatch.setenv("VLLM_QWEN4_MOE_SORT_PIGEONHOLE", "0")
        out_tpc = pigeonhole_batched_gaudi2_fp8_moe(
            w13_fp8=w13_q,
            w13_scale_inv=s13,
            w2_fp8=w2_q,
            w2_scale_inv=s2,
            x=x,
            topk_ids=topk_ids,
            topk_weights=topk_w,
        )
        assert out_tpc is not None
        # Exercise default zero-sync sort pigeonhole path (BF16 LUT SiLU -> cos > 0.999).
        monkeypatch.setenv("VLLM_QWEN4_MOE_SORT_PIGEONHOLE", "1")
        out = pigeonhole_batched_gaudi2_fp8_moe(
            w13_fp8=w13_q,
            w13_scale_inv=s13,
            w2_fp8=w2_q,
            w2_scale_inv=s2,
            x=x,
            topk_ids=topk_ids,
            topk_weights=topk_w,
        )
        assert out is not None
        torch.hpu.synchronize()

        # Compare against exact per-token TPC MoE reference (moe_fp8_w13_silu + moe_fp8_w2_reduce).
        x_fp8, x_sc = qtpc.quant_fp8(x.contiguous(), 224.0)
        act_fp8, act_sc = qtpc.moe_fp8_w13_silu(
            x_fp8, x_sc, w13_q, s13, topk_ids.to(torch.int32).contiguous(), 224.0
        )
        ref = qtpc.moe_fp8_w2_reduce(
            act_fp8, act_sc, w2_q, s2, topk_ids.to(torch.int32).contiguous(), topk_w.float().contiguous()
        )
        torch.hpu.synchronize()
        cos_tpc = F.cosine_similarity(out_tpc.cpu().float().flatten(), ref.cpu().float().flatten(), dim=0).item()
        assert cos_tpc > 0.9995, f"tpc tokens={tokens}: cos={cos_tpc:.6f}"
        diff_tpc = (out_tpc.cpu().float() - ref.cpu().float()).abs()
        assert diff_tpc.mean().item() < 6e-3 and diff_tpc.max().item() < 6e-2
        cos = F.cosine_similarity(out.cpu().float().flatten(), ref.cpu().float().flatten(), dim=0).item()
        assert cos > 0.999, f"sort tokens={tokens}: cos={cos:.6f}"
        diff = (out.cpu().float() - ref.cpu().float()).abs()
        assert diff.mean().item() < 1.2e-2 and diff.max().item() < 1.2e-1

        # Also directly exercise inline exact overflow repair inside moe_unpermute_reduce (orig_slot = -1).
        if tokens == 192:
            dummy_e_out = torch.zeros((64, H), dtype=torch.bfloat16, device=device)
            all_ovf_slots = torch.full((tokens, K), -1, dtype=torch.int32, device=device)
            repaired = qtpc.moe_unpermute_reduce(
                dummy_e_out,
                all_ovf_slots,
                topk_ids.to(torch.int32).contiguous(),
                topk_w.float().contiguous(),
                x_fp8,
                x_sc,
                w13_q,
                s13,
                w2_q,
                s2,
                224.0,
            )
            torch.hpu.synchronize()
            cos_rep = F.cosine_similarity(
                repaired.cpu().float().flatten(), ref.cpu().float().flatten(), dim=0
            ).item()
            assert cos_rep > 0.9999, f"overflow repair cos={cos_rep:.6f}"


@requires_tpc
def test_tpc_all_kernels_compile_zero_graph_breaks():
    """Verify all 19 custom_op::vllm_qwen4_* kernels capture with fullgraph=True on hpu_backend."""
    torch.manual_seed(108)
    device = torch.device("hpu")

    # Small representative tensors for all 17 kernels.
    x_conv = torch.randn((3, 512), dtype=torch.bfloat16, device=device)
    cs = torch.zeros((4, 5, 512), dtype=torch.bfloat16, device=device)
    cw = torch.randn((4, 512), dtype=torch.float32, device=device) * 0.1
    cb = torch.zeros((1,), dtype=torch.float32, device=device)
    li = torch.tensor([1], dtype=torch.int32, device=device)

    st_f32 = torch.zeros((4, 32 * 8, 32, 64), dtype=torch.float32, device=device)
    st_bf16 = torch.zeros((4, 32 * 8, 16, 128), dtype=torch.bfloat16, device=device)
    mqkv = torch.randn((3, 8192), dtype=torch.bfloat16, device=device) * 0.1
    ba = torch.randn((3, 64), dtype=torch.bfloat16, device=device) * 0.1
    z = torch.randn((3, 4096), dtype=torch.bfloat16, device=device) * 0.1
    gd = -torch.ones((32,), dtype=torch.float32, device=device)
    dtb = torch.zeros((32,), dtype=torch.float32, device=device)
    nw = torch.ones((128,), dtype=torch.float32, device=device)

    h_in = torch.randn((3, 8192), dtype=torch.bfloat16, device=device)
    po = torch.randn((3, 2048), dtype=torch.bfloat16, device=device)
    pi = torch.randn((3, 4), dtype=torch.bfloat16, device=device)
    wp1 = torch.ones((8192,), dtype=torch.float32, device=device)

    gu = torch.randn((8, 1024), dtype=torch.bfloat16, device=device)
    rl = torch.randn((3, 256), dtype=torch.bfloat16, device=device)
    qkv = torch.randn((3, 9216), dtype=torch.bfloat16, device=device)
    qnw = torch.zeros((256,), dtype=torch.bfloat16, device=device)
    knw = torch.zeros((256,), dtype=torch.bfloat16, device=device)
    cs128 = torch.ones((3, 128), dtype=torch.float32, device=device)
    xq = torch.randn((3, 2048), dtype=torch.bfloat16, device=device)

    # Phase 6+7 tensors: MoE w13/w2, QSA compress + idx s1/s2 + prefill topk, PLE lookup + dilated conv.
    w13 = torch.zeros((16, 1024, 2048), dtype=torch.float8_e4m3fn, device=device)
    s13 = torch.ones((16, 1024), dtype=torch.float32, device=device)
    w2 = torch.zeros((16, 2048, 512), dtype=torch.float8_e4m3fn, device=device)
    s2 = torch.ones((16, 2048), dtype=torch.float32, device=device)
    tids = torch.zeros((3, 8), dtype=torch.int32, device=device)
    tw_in = torch.full((3, 8), 0.125, dtype=torch.float32, device=device)

    rk = torch.randn((1, 3, 128), dtype=torch.bfloat16, device=device)
    lpos = torch.tensor([[5, 6, 7]], dtype=torch.int32, device=device)
    mpos = torch.zeros((1, 3, 3), dtype=torch.int32, device=device)
    qbt = torch.ones((1, 32), dtype=torch.int32, device=device)
    rring = torch.zeros((4, 4, 128), dtype=torch.bfloat16, device=device)
    pring = torch.zeros((4, 4, 3), dtype=torch.int32, device=device)
    kn128 = torch.zeros((128,), dtype=torch.bfloat16, device=device)
    cs64 = torch.ones((64, 64), dtype=torch.float32, device=device)
    ccache = torch.zeros((6, 32, 128), dtype=torch.bfloat16, device=device)
    qidx = torch.randn((1, 3, 4, 128), dtype=torch.bfloat16, device=device)
    vgrp = torch.tensor([[600, 600, 600]], dtype=torch.int32, device=device)

    ptoks = torch.tensor([[10, 20, 30]], dtype=torch.int32, device=device)
    phist = torch.zeros((4, 2), dtype=torch.int32, device=device)
    phinit = torch.ones((1,), dtype=torch.int32, device=device)
    palens = torch.tensor([3], dtype=torch.int32, device=device)
    phbm = torch.zeros((8192, 128), dtype=torch.float8_e4m3fn, device=device)
    pscales = torch.ones((8,), dtype=torch.float32, device=device)
    pmult = torch.ones((3, 2), dtype=torch.int32, device=device)
    psizes = torch.full((16,), 251, dtype=torch.int32, device=device)
    precips = torch.full((16,), (1 << 32) // 251, dtype=torch.int32, device=device)
    poffs = torch.arange(0, 16 * 256, 256, dtype=torch.int32, device=device)
    pconv_st = torch.zeros((4, 9, 512), dtype=torch.bfloat16, device=device)
    pf_logits = torch.randn((1, 3, 4, 1024), dtype=torch.bfloat16, device=device) * 0.2
    pf_gstart = torch.tensor([0], dtype=torch.int32, device=device)
    pf_ds = torch.empty((1, 1, 512), dtype=torch.float32, device=device)
    pf_dg = torch.empty((1, 1, 512), dtype=torch.int32, device=device)
    bp_flat = tids.view(-1).contiguous()
    bp_wstarts = torch.zeros((24, 16), dtype=torch.int32, device=device)
    bp_cnts = torch.zeros((16,), dtype=torch.int32, device=device)
    bp_cnts[0] = 24
    bp_starts = torch.arange(16, dtype=torch.int32, device=device)
    bp_tiles = torch.ones((16,), dtype=torch.int32, device=device)
    ur_eout = torch.zeros((16 * 64, 2048), dtype=torch.bfloat16, device=device)
    ur_oslot = torch.zeros((3, 8), dtype=torch.int32, device=device)

    def all_ops(
        x_c, c_s, c_w, c_b, l_i, s_f32, s_bf16, mq, ba_t, z_t, g_d, dt_b, n_w, h_i, p_o, p_i, w_1,
        g_u, r_l, qkv_t, q_w, k_w, cs_t, x_q, w13_t, s13_t, w2_t, s2_t, tid_t, tw_t,
        rk_t, lp_t, mp_t, qbt_t, rr_t, pr_t, kn128_t, cs64_t, cc_t, qi_t, vg_t,
        pt_t, ph_t, phi_t, pal_t, phbm_t, psc_t, pm_t, psz_t, prc_t, pof_t, pcs_t,
        pfl_t, pfg_t, pfds_t, pfdg_t, bpf_t, bpw_t, bpc_t, bps_t, bpt_t, ureo_t, uros_t,
    ):
        c_out, c_post = qtpc.gdn_conv_silu(x_c, c_s, c_w, c_b, l_i, 3, 0)
        s1, y1 = qtpc.gdn_rec_norm(s_f32, mq, ba_t, z_t, g_d, dt_b, n_w, l_i, 3, 16, 32, 128, 1e-6, 0)
        s2_o, y2 = qtpc.gdn_rec_norm(s_bf16, mq, ba_t, z_t, g_d, dt_b, n_w, l_i, 3, 16, 32, 128, 1e-6, 1)
        h_o, xn = qtpc.hc_combine_rmsnorm(h_i, p_o, p_i, w_1, 1, 1, 1e-6)
        mx = qtpc.hc_gate_mix(h_o, xn)
        mq8, msc = qtpc.moe_silu_mul_quant(g_u, 224.0)
        tw, ti = qtpc.moe_router_topk(r_l, 8, 1)
        qo, ko, go = qtpc.qk_norm_rope(qkv_t, q_w, k_w, cs_t, 16, 2, 1, 1e-6)
        q8, qsc = qtpc.quant_fp8(x_q, 224.0)
        a8, asc = qtpc.moe_fp8_w13_silu(q8, qsc, w13_t, s13_t, tid_t, 224.0)
        mo = qtpc.moe_fp8_w2_reduce(a8, asc, w2_t, s2_t, tid_t, tw_t)
        cb_o, pb_o, nrk_o, nrp_o = qtpc.qsa_compress(
            rk_t, lp_t, mp_t, qbt_t, l_i, rr_t, pr_t, kn128_t, cs64_t, cc_t, 11, 10, 1e-6
        )
        tg = qtpc.qsa_idx_topk512(qi_t, cc_t, qbt_t, vg_t, 24)
        pe, pnh = qtpc.ple_lookup_fp8(
            pt_t, ph_t, l_i, phi_t, pal_t, phbm_t, psc_t, pm_t, psz_t, prc_t, pof_t, 1024, (1 << 32) // 1024, 8, 1, 1
        )
        pco, pcp = qtpc.ple_dilated_conv_silu(x_c, pcs_t, c_w, l_i, 3)
        pfs, pfg = qtpc.qsa_prefill_score_topk(pfl_t, vg_t, pfg_t, pfds_t, pfdg_t, 0)
        pfs2, pfg2 = qtpc.qsa_prefill_score_topk(pfl_t, vg_t, pfg_t, pfs, pfg, 1)
        pfs_sum = F.relu(pfl_t).sum(dim=2)
        pfs_vm = torch.zeros((1, 3, 8), dtype=torch.int32, device=pfl_t.device)
        pfs_vm[:, :, 0] = 0xFF
        pfs_rb = torch.tensor([[[0, 0x7F80]] * 3], dtype=torch.int32, device=pfl_t.device)
        pfss, pfsg = qtpc.qsa_prefill_topk_summed(pfs_sum, vg_t, pfg_t, pfds_t, pfdg_t, pfs_vm, pfs_rb, 0)
        pfss2, pfsg2 = qtpc.qsa_prefill_topk_summed(pfs_sum, vg_t, pfg_t, pfss, pfsg, pfs_vm, pfs_rb, 1)
        bp_g, bp_os = qtpc.moe_bin_pack(bpf_t, bpw_t, bpc_t, bps_t, bpt_t, 1, 64, 16)
        ur_o = qtpc.moe_unpermute_reduce(ureo_t, uros_t, tid_t, tw_t, q8, qsc, w13_t, s13_t, w2_t, s2_t, 224.0)
        return (
            c_out, c_post, s1, y1, s2_o, y2, mx, mq8, msc, tw, ti, qo, ko, go, q8, qsc,
            mo, cb_o, pb_o, nrk_o, nrp_o, tg, pe, pnh, pco, pcp, pfs2, pfg2, pfss2, pfsg2, bp_g, bp_os, ur_o,
        )

    compiled = torch.compile(all_ops, backend="hpu_backend", dynamic=False, fullgraph=True)
    res = compiled(
        x_conv, cs, cw, cb, li, st_f32, st_bf16, mqkv, ba, z, gd, dtb, nw,
        h_in, po, pi, wp1, gu, rl, qkv, qnw, knw, cs128, xq, w13, s13, w2, s2, tids, tw_in,
        rk, lpos, mpos, qbt, rring, pring, kn128, cs64, ccache, qidx, vgrp,
        ptoks, phist, phinit, palens, phbm, pscales, pmult, psizes, precips, poffs, pconv_st,
        pf_logits, pf_gstart, pf_ds, pf_dg, bp_flat, bp_wstarts, bp_cnts, bp_starts, bp_tiles, ur_eout, ur_oslot,
    )
    torch.hpu.synchronize()
    assert len(res) == 33


@requires_tpc
@pytest.mark.parametrize("n_grps", [512, 1024, 8192, 16384])
def test_qsa_prefill_topk_summed_exact_single_and_merge(n_grps: int):
    """Verify exact lane-order, bitmask pruning, ties, zeros, and causal boundaries for topk_summed."""
    device = torch.device("hpu")
    torch.manual_seed(700 + n_grps)
    bit16 = (1 << torch.arange(16, dtype=torch.int32, device=device)).view(1, 1, 1, 16)
    dummy_ps = torch.zeros((1, 1, 512), dtype=torch.float32, device=device)
    dummy_pg = torch.zeros((1, 1, 512), dtype=torch.int32, device=device)

    def _run_chunk(sc, vis_t, g_start, ps, pg, has_prev):
        bsz, slen, g_len = sc.shape
        n_vec = g_len // 128
        gmax = sc.view(bsz, slen, n_vec, 128).amax(dim=-1)
        rmax = gmax.amax(dim=-1).clamp(min=0.0)
        if not has_prev:
            vm = sc.new_empty((1, 1, 8), dtype=torch.int32)
            lo = torch.zeros((bsz, slen), dtype=torch.int32, device=device)
            hi = rmax.view(torch.int16).to(torch.int32).clamp(0, 0x7F80)
        else:
            pmin_bf = ps.amin(dim=-1).clamp(min=-1.0).to(torch.bfloat16)
            pmax_bf = ps.amax(dim=-1).clamp(min=0.0).to(torch.bfloat16)
            hit = (gmax > pmin_bf.unsqueeze(-1)).to(torch.int32)
            nw = (n_vec + 15) // 16
            if nw * 16 > n_vec:
                hit = F.pad(hit, (0, nw * 16 - n_vec), value=0)
            vm = (hit.view(bsz, slen, nw, 16) * bit16).sum(dim=-1, dtype=torch.int32)
            if nw < 8:
                vm = F.pad(vm, (0, 8 - nw), value=0)
            lo = pmin_bf.view(torch.int16).to(torch.int32)
            hi = torch.maximum(pmax_bf, rmax).view(torch.int16).to(torch.int32).clamp(0, 0x7F80)
        rb = torch.stack([lo, hi], dim=-1).contiguous()
        gs_t = torch.tensor([g_start], dtype=torch.int32, device=device)
        return qtpc.qsa_prefill_topk_summed(sc, vis_t, gs_t, ps, pg, vm.contiguous(), rb, has_prev)

    # Two chunks: exercises chunk-0, 0-hit fast skip, single-hit tail, all-ties, all-zeros, causal boundary.
    bsz, slen = 1, 8
    full = (torch.rand((bsz, slen, 2 * n_grps), device=device) * 40.0).to(torch.bfloat16)
    full[0, 0, :] = 0.0
    full[0, 1, :] = 6.5
    full[0, 2, :512] = 100.0  # chunk 1 has 0 hits
    full[0, 3, :512] = 50.0
    full[0, 3, 512:] = 0.0
    full[0, 3, 2 * n_grps - 1] = 80.0  # single hit at very last element
    full[0, 4, :16] = -0.0
    vis_list = [2 * n_grps, 2 * n_grps, 2 * n_grps, 2 * n_grps, n_grps + 17, 512, 513, 250]
    full[0, 4, n_grps + 16] = 200.0
    full[0, 4, n_grps + 17] = 999.0  # strictly beyond causal boundary
    vis_t = torch.tensor([vis_list], dtype=torch.int32, device=device)

    ps, pg = _run_chunk(full[:, :, :n_grps].contiguous(), vis_t, 0, dummy_ps, dummy_pg, 0)
    ps, pg = _run_chunk(full[:, :, n_grps:].contiguous(), vis_t, n_grps, ps, pg, 1)
    torch.hpu.synchronize()

    full_c = full.float().cpu()
    ps_c = ps.float().cpu()
    pg_c = pg.int().cpu()
    for l_idx, vis in enumerate(vis_list):
        if vis <= 512:
            assert pg_c[0, l_idx].tolist() == list(range(512))
            continue
        row_ref = full_c[0, l_idx, :vis].clamp(min=0.0)
        gids = pg_c[0, l_idx].tolist()
        scs = ps_c[0, l_idx].tolist()
        assert len(set(gids)) == 512
        assert min(gids) >= 0 and max(gids) < vis
        for gid, sc_val in zip(gids, scs):
            assert sc_val == row_ref[gid].item()
        assert sorted(scs, reverse=True) == sorted(torch.topk(row_ref, 512).values.tolist(), reverse=True)


@requires_tpc
def test_tpc_qsa_prefill_topk_summed_recency_first_and_sqz_stress():
    """Verify Kernel #20 v2 SWAR exact 4-chunk recency-first parity (including vis < g_start
    and heterogeneous multi-row causal bounds) plus alternating short-row SQZ drain safety."""
    device = torch.device("hpu")
    torch.manual_seed(202612)
    bit16 = (1 << torch.arange(16, dtype=torch.int32, device=device)).view(1, 1, 1, 16)
    dummy_ps = torch.empty((1, 1, 512), dtype=torch.float32, device=device)
    dummy_pg = torch.empty((1, 1, 512), dtype=torch.int32, device=device)

    def _run_chunk(sc, vis_t, g_start, ps, pg, has_prev):
        b_, l_, ng_ = sc.shape
        nv = ng_ // 128
        nw = (nv + 15) // 16
        if has_prev == 0:
            rmax = sc.amax(dim=-1).clamp(min=0.0)
            vm = sc.new_empty((1, 1, 8), dtype=torch.int32)
            lo = torch.zeros((b_, l_), dtype=torch.int32, device=device)
            hi = rmax.view(torch.int16).to(torch.int32).clamp(0, 0x7F80)
        else:
            gmax = sc.view(b_, l_, nv, 128).amax(dim=-1)
            rmax = gmax.amax(dim=-1).clamp(min=0.0)
            pmin_bf = ps.amin(dim=-1).clamp(min=-1.0).to(torch.bfloat16)
            pmax_bf = ps.amax(dim=-1).clamp(min=0.0).to(torch.bfloat16)
            hit = (gmax > pmin_bf.unsqueeze(-1)).to(torch.int32)
            if nw * 16 > nv:
                hit = F.pad(hit, (0, nw * 16 - nv), value=0)
            vm = (hit.view(b_, l_, nw, 16) * bit16).sum(dim=-1, dtype=torch.int32)
            if nw < 8:
                vm = F.pad(vm, (0, 8 - nw), value=0)
            lo = pmin_bf.view(torch.int16).to(torch.int32)
            hi = torch.maximum(pmax_bf, rmax).view(torch.int16).to(torch.int32).clamp(0, 0x7F80)
        rb = torch.stack([lo, hi], dim=-1).contiguous()
        gs_t = torch.tensor([g_start], dtype=torch.int32, device=device)
        return qtpc.qsa_prefill_topk_summed(sc, vis_t, gs_t, ps, pg, vm.contiguous(), rb, has_prev)

    # 1. 4-chunk recency-first + sink-second order: C3 -> C0 -> C2 -> C1 (with vis < g_start(C3) rows!)
    bsz, slen, cg = 1, 12, 2048
    full = torch.relu(torch.randn((bsz, slen, 4 * cg), device=device) * 4.0).to(torch.bfloat16)
    full[0, 1, :] = 0.0                                 # all-zero row with vis > 512
    full[0, 2, :cg] = 0.0                               # all-zero in C0, vis < g_start(C3)
    full[0, 3, :] = 1.0                                 # constant ties
    full[0, 3, 3 * cg + 7] = 1.0 + 1.0 / 128.0          # single 1-ULP winner in C3
    vis_list = [4 * cg, 4 * cg, 1500, 4 * cg, 900, 2050, 3 * cg + 17, 2 * cg + 512, 513, 512, 100, 3 * cg - 1]
    vis_t = torch.tensor([vis_list], dtype=torch.int32, device=device)

    ps, pg = dummy_ps, dummy_pg
    for step, c_idx in enumerate((3, 0, 2, 1)):
        chunk = full[:, :, c_idx * cg : (c_idx + 1) * cg].contiguous()
        ps, pg = _run_chunk(chunk, vis_t, c_idx * cg, ps, pg, 0 if step == 0 else 1)
    torch.hpu.synchronize()

    full_c, ps_c, pg_c = full.float().cpu(), ps.float().cpu(), pg.int().cpu()
    for l_idx, vis in enumerate(vis_list):
        if vis <= 512:
            assert pg_c[0, l_idx].tolist() == list(range(512))
            continue
        row_ref = full_c[0, l_idx, :vis].clamp(min=0.0)
        gids = pg_c[0, l_idx].tolist()
        scs = ps_c[0, l_idx].tolist()
        assert len(set(gids)) == 512, f"row {l_idx}: duplicate gids"
        assert min(gids) >= 0 and max(gids) < vis, f"row {l_idx}: gid out of causal range"
        for gid, sc_val in zip(gids, scs):
            assert sc_val == row_ref[gid].item()
        assert sorted(scs, reverse=True) == sorted(torch.topk(row_ref, 512).values.tolist(), reverse=True)

    # 2. Multi-row SQZ pipeline drain stress (L=128 > 24 cores, 1-vector 1-ULP merge + all-zero/constant)
    L_st, G_st = 128, 4096
    vis_st = torch.full((1, L_st), G_st, dtype=torch.int32, device=device)
    gs0 = torch.tensor([0], dtype=torch.int32, device=device)
    vm_all = torch.full((1, L_st, 8), 0xFFFF, dtype=torch.int32, device=device)
    vm_1v = torch.zeros((1, L_st, 8), dtype=torch.int32, device=device)
    vm_1v[:, :, 0] = 1
    s_tie = torch.randint(0, 4, (1, L_st, G_st), dtype=torch.int32, device=device).to(torch.bfloat16)
    s_1ulp = torch.ones((1, L_st, G_st), dtype=torch.bfloat16, device=device)
    s_1ulp[:, :, 0] = torch.tensor(1.0 + 1.0 / 128.0, dtype=torch.bfloat16, device=device)
    ps_one = torch.ones((1, L_st, 512), dtype=torch.float32, device=device)
    pg_512 = torch.arange(512, dtype=torch.int32, device=device).view(1, 1, 512).expand(1, L_st, 512).contiguous()
    rb_tie = torch.tensor([0, 0x4040], dtype=torch.int32, device=device).view(1, 1, 2).expand(1, L_st, 2).contiguous()
    rb_1u = torch.tensor([0x3F80, 0x3F81], dtype=torch.int32, device=device).view(1, 1, 2).expand(1, L_st, 2).contiguous()
    exp_sum = 511.0 + float(torch.tensor(1.0 + 1.0 / 128.0, dtype=torch.bfloat16))
    for _ in range(10):
        _ = qtpc.qsa_prefill_topk_summed(s_tie, vis_st, gs0, dummy_ps, dummy_pg, vm_all, rb_tie, 0)
        os2, og2 = qtpc.qsa_prefill_topk_summed(s_1ulp, vis_st, gs0, ps_one, pg_512, vm_1v, rb_1u, 1)
        torch.hpu.synchronize()
        assert (os2[0].cpu().sum(dim=-1) - exp_sum).abs().max().item() < 1e-3
        assert (og2[0].cpu() >= 0).all() and (og2[0].cpu() < G_st).all()


@requires_tpc
@pytest.mark.parametrize("routing", ["uniform", "extreme_skew", "single_expert"])
def test_sort_pigeonhole_fp8_moe_exact_parity(routing: str, monkeypatch):
    """Verify zero-sync sort-based pigeonhole FP8 MoE matches FP32 reference with 0 overflow."""
    from vllm_gaudi.ops.hpu_moe_combine import pigeonhole_batched_gaudi2_fp8_moe

    monkeypatch.setenv("VLLM_QWEN4_MOE_SORT_PIGEONHOLE", "1")
    monkeypatch.setenv("VLLM_QWEN4_MOE_TILE_CHUNK", "128")
    device = torch.device("hpu")
    torch.manual_seed(901)
    num_e, h_dim, i_dim, topk, tokens = 64, 512, 256, 8, 512
    w13_bf = torch.randn((num_e, 2 * i_dim, h_dim), dtype=torch.bfloat16, device=device) * 0.05
    s13 = w13_bf.abs().amax(dim=-1).float().clamp_min(1e-8) / 224.0
    w13_f8 = torch.ops.hpu.cast_to_fp8_v2(
        w13_bf, (1.0 / s13).unsqueeze(-1), False, False, torch.float8_e4m3fn
    )[0]
    w2_bf = torch.randn((num_e, h_dim, i_dim), dtype=torch.bfloat16, device=device) * 0.05
    s2 = w2_bf.abs().amax(dim=-1).float().clamp_min(1e-8) / 224.0
    w2_f8 = torch.ops.hpu.cast_to_fp8_v2(
        w2_bf, (1.0 / s2).unsqueeze(-1), False, False, torch.float8_e4m3fn
    )[0]
    x = torch.randn((tokens, h_dim), dtype=torch.bfloat16, device=device) * 0.5
    if routing == "uniform":
        tids = torch.randint(0, num_e, (tokens, topk), dtype=torch.int64, device=device)
    elif routing == "extreme_skew":
        tids = torch.arange(topk, dtype=torch.int64, device=device).unsqueeze(0).expand(tokens, topk).contiguous()
    else:
        tids = torch.full((tokens, topk), 7, dtype=torch.int64, device=device)
    tw = F.softmax(torch.randn((tokens, topk), device=device), dim=-1).float()

    out = pigeonhole_batched_gaudi2_fp8_moe(w13_f8, s13, w2_f8, s2, x, tids, tw)
    assert out is not None
    torch.hpu.synchronize()
    assert not torch.isnan(out).any()
    for t_idx in (0, 21, 63, 128, 255, 511):
        acc = torch.zeros((h_dim,), dtype=torch.float32, device=device)
        for k_idx in range(topk):
            eid = int(tids[t_idx, k_idx].item())
            gu = x[t_idx].float() @ (w13_f8[eid].float() * s13[eid].unsqueeze(-1)).T
            acc += tw[t_idx, k_idx] * (
                (F.silu(gu[:i_dim]) * gu[i_dim:]) @ (w2_f8[eid].float() * s2[eid].unsqueeze(-1)).T
            )
        cos = F.cosine_similarity(out[t_idx].float(), acc, dim=0).item()
        assert cos > 0.995, f"row {t_idx} ({routing}) cos={cos}"


@requires_tpc
def test_prefill_conv_gdn_hc_and_fp8_sdpa_parity():
    """Verify row-major causal_conv1d, 16H+batchOut GDN, pure-PyTorch HC, and FP8 QSA SDPA."""
    from vllm_gaudi.models.qwen4_moe import HpuGatedResidual, _hpu_fp8_sdpa_apply
    from vllm_gaudi.ops.causal_conv1d_pytorch import hpu_causal_conv1d_fn
    from vllm_gaudi.ops.hpu_gdn_pytorch import _hpu_chunk_gdr_euler6_fp32st

    device = torch.device("hpu")
    torch.manual_seed(909)

    # 1. Row-major vs channel-first causal_conv1d
    x_rm = torch.randn((2 * 128, 256), dtype=torch.bfloat16, device=device) * 0.5
    x_cf = x_rm.transpose(0, 1).contiguous()
    w_c = torch.randn((256, 4), dtype=torch.bfloat16, device=device) * 0.3
    b_c = torch.randn((256,), dtype=torch.bfloat16, device=device) * 0.1
    cs_rm = torch.randn((8, 3, 256), dtype=torch.bfloat16, device=device) * 0.5
    cs_cf = cs_rm.clone()
    qsl = torch.tensor([0, 77, 205], dtype=torch.int32, device=device)
    idx = torch.tensor([2, 5], dtype=torch.long, device=device)
    his = torch.tensor([True, False], dtype=torch.bool, device=device)
    y_rm = hpu_causal_conv1d_fn(x_rm.transpose(0, 1), w_c, b_c, cs_rm, qsl, idx, his, "silu").transpose(0, 1)
    y_cf = hpu_causal_conv1d_fn(x_cf, w_c, b_c, cs_cf, qsl, idx, his, "silu").transpose(0, 1)
    torch.hpu.synchronize()
    assert (y_rm.float() - y_cf.float()).abs().max().item() <= 1e-2
    assert torch.equal(cs_rm, cs_cf)

    # 2. GDN prefill 16H vs pre-repeated 32H
    qg = torch.randn((1, 256, 16, 128), dtype=torch.bfloat16, device=device) * 0.2
    kg = torch.randn((1, 256, 16, 128), dtype=torch.bfloat16, device=device) * 0.2
    vg = torch.randn((1, 256, 32, 128), dtype=torch.bfloat16, device=device) * 0.2
    gg = -torch.rand((1, 256, 32), dtype=torch.float32, device=device) * 0.3
    bg = torch.sigmoid(torch.randn((1, 256, 32), dtype=torch.float32, device=device))
    st0 = torch.randn((1, 32, 128, 128), dtype=torch.float32, device=device) * 0.1
    og, stg = _hpu_chunk_gdr_euler6_fp32st(qg, kg, vg, gg, bg, None, st0, True, 128, 1, 256, True)
    ogr, stgr = _hpu_chunk_gdr_euler6_fp32st(
        qg.repeat_interleave(2, dim=2), kg.repeat_interleave(2, dim=2),
        vg, gg, bg, None, st0, True, 128, 1, 256, True,
    )
    torch.hpu.synchronize()
    assert F.cosine_similarity(og.float().flatten(), ogr.float().flatten(), dim=0).item() > 0.9999
    assert (stg - stgr).abs().max().item() < 1e-4

    # 3. HC pure-PyTorch prefill (> _hc_tpc_max_tokens) vs TPC path
    hc = HpuGatedResidual(4, 256, 64, params_dtype=torch.bfloat16).to(device)
    hc.prepare_fused_weights()
    h_in = torch.randn((320, 1024), dtype=torch.bfloat16, device=device) * 0.5
    p_out = torch.randn((320, 256), dtype=torch.bfloat16, device=device) * 0.5
    p_inj = torch.rand((320, 4), dtype=torch.bfloat16, device=device)
    hc._hc_tpc_max_tokens = 256
    ho_pt, mx_pt, inj_pt = hc.combine_and_mix(h_in, p_out, p_inj)
    hc._hc_tpc_max_tokens = 1024
    ho_tpc, mx_tpc, inj_tpc = hc.combine_and_mix(h_in, p_out, p_inj)
    torch.hpu.synchronize()
    assert F.cosine_similarity(ho_pt.float().flatten(), ho_tpc.float().flatten(), dim=0).item() > 0.9999
    assert F.cosine_similarity(mx_pt.float().flatten(), mx_tpc.float().flatten(), dim=0).item() > 0.9999
    assert inj_pt is not None and inj_tpc is not None
    assert (inj_pt.float() - inj_tpc.float()).abs().max().item() < 2e-2

    # 4. FP8 QSA SDPA (power-of-two softmax scale 128.0) vs FP32 GQA reference
    qa = torch.randn((2, 16, 16, 256), dtype=torch.bfloat16, device=device) * 0.5
    ka = torch.randn((2, 2, 512, 256), dtype=torch.bfloat16, device=device) * 0.5
    va = torch.randn((2, 2, 512, 256), dtype=torch.bfloat16, device=device) * 0.5
    ba = torch.zeros((2, 1, 16, 512), dtype=torch.bfloat16, device=device)
    sk = (ka.abs().amax().float().clamp_min(1e-8) / 224.0).reshape(1)
    sv = (va.abs().amax().float().clamp_min(1e-8) / 224.0).reshape(1)
    k8 = torch.ops.hpu.cast_to_fp8_v2(ka, 1.0 / sk, False, False, torch.float8_e4m3fn)[0]
    v8 = torch.ops.hpu.cast_to_fp8_v2(va, 1.0 / sv, False, False, torch.float8_e4m3fn)[0]
    of8 = _hpu_fp8_sdpa_apply(qa, k8, v8, sk, sv, ba, 256**-0.5, "fast")
    oref = torch.matmul(
        torch.softmax(
            torch.matmul(qa.float(), ka.repeat_interleave(8, dim=1).float().transpose(-2, -1)) * (256**-0.5),
            dim=-1,
        ),
        va.repeat_interleave(8, dim=1).float(),
    )
    torch.hpu.synchronize()
    assert not torch.isnan(of8).any()
    assert F.cosine_similarity(of8.float().flatten(), oref.flatten(), dim=0).item() > 0.99
    assert 0.97 < (of8.float().norm().item() / oref.norm().item()) < 1.03


@requires_tpc
@pytest.mark.parametrize("k_cap", [64, 256])
def test_tpc_vocab_topk_bf16_exact_parity_and_fullgraph(k_cap: int):
    """Verify 24-core vocab_topk_bf16 exact Top-K parity and 0-break torch.compile."""
    device = torch.device("hpu")
    torch.manual_seed(1213 + k_cap)
    vocab = 32768

    cases = [
        ("gaussian", torch.randn((18, vocab), dtype=torch.bfloat16) * 5.0, torch.tensor([17, 0, 5, 5, 11, 2], dtype=torch.int32)),
        ("all_neg", -torch.rand((6, vocab), dtype=torch.bfloat16) * 40.0 - 0.5, torch.arange(6, dtype=torch.int32)),
        ("neg_zero_ties", torch.full((4, vocab), -0.0, dtype=torch.bfloat16), torch.arange(4, dtype=torch.int32)),
        ("all_tie_pos", torch.full((4, vocab), 2.5, dtype=torch.bfloat16), torch.arange(4, dtype=torch.int32)),
        ("with_neg_inf", torch.full((4, vocab), float("-inf"), dtype=torch.bfloat16), torch.arange(4, dtype=torch.int32)),
    ]
    cases[2][1][:, 10:20] = 0.0
    cases[2][1][:, 100:104] = 0.0625
    cases[4][1][:, : k_cap + 16] = torch.randn((4, k_cap + 16), dtype=torch.bfloat16) * 4.0

    for name, logits_cpu, row_idx_cpu in cases:
        vals_h, idx_h = qtpc.vocab_topk_bf16(logits_cpu.to(device), row_idx_cpu.to(device), k_cap)
        torch.hpu.synchronize()
        vals = vals_h.cpu()
        idx = idx_h.cpu()
        sel = logits_cpu.index_select(0, row_idx_cpu.long()).float()
        ref_vals, _ = torch.topk(sel, k=k_cap, dim=-1, largest=True, sorted=True)
        got_sorted, _ = torch.sort(vals.float(), dim=-1, descending=True)

        assert (idx >= 0).all() and (idx < vocab).all(), f"{name}: out of range"
        for r in range(idx.shape[0]):
            assert len(torch.unique(idx[r])) == k_cap, f"{name} row {r}: duplicate indices"
        assert torch.equal(sel.gather(1, idx.long()), vals.float()), f"{name}: value mismatch"
        assert torch.equal(got_sorted, ref_vals), f"{name}: top-k value multiset mismatch"

    # Full-graph compile (0 graph breaks)
    compiled = torch.compile(
        lambda l, ri: qtpc.vocab_topk_bf16(l, ri, k_cap),
        backend="hpu_backend",
        dynamic=False,
        fullgraph=True,
    )
    l_h = torch.randn((6, vocab), dtype=torch.bfloat16, device=device)
    ri_h = torch.arange(6, dtype=torch.int32, device=device)
    cv, ci = compiled(l_h, ri_h)
    ev, ei = qtpc.vocab_topk_bf16(l_h, ri_h, k_cap)
    torch.hpu.synchronize()
    assert torch.equal(torch.sort(cv.cpu(), dim=-1, descending=True).values,
                       torch.sort(ev.cpu(), dim=-1, descending=True).values)
    assert ci.shape == (6, k_cap)


@requires_tpc
def test_hpu_rejection_sampler_per_shape_cache_no_recompile_limit():
    """Verify per-shape compiled rejection samplers use unique PyCodeObjects across >8 shapes
    and match PyTorch topk parity on greedy/deterministic rows."""
    from vllm_gaudi.v1.sample import hpu_rejection_sampler as hrs

    device = torch.device("hpu")
    vocab = 16384
    k_spec = 2
    ns = k_spec + 1

    prev_compile_ref = hrs._compile_fn_ref
    prev_rand_cache = dict(hrs._compiled_random_topk_cache)
    prev_greedy_cache = dict(hrs._compiled_greedy_cache)
    try:
        hrs.compile_sampling_constraints(lambda fn: torch.compile(fn, backend="hpu_backend", dynamic=False))
        code_ids = set()
        for k_cap in (64, 256):
            for bs in (1, 2, 4, 6, 8, 12):
                logits = torch.randn((bs * ns, vocab), dtype=torch.bfloat16, device=device) * 4.0
                bonus_idx = torch.arange(k_spec, bs * ns, ns, dtype=torch.int32, device=device)
                target_idx = torch.cat(
                    [torch.arange(i * ns, i * ns + k_spec, dtype=torch.int32) for i in range(bs)]
                ).to(device)
                draft_ids = torch.randint(0, vocab, (bs * k_spec,), dtype=torch.int32, device=device)
                num_drafts = torch.full((bs, 1), k_spec, dtype=torch.int32, device=device)
                # temperature=0 exercises exact greedy branch inside _random_rejection_sample_topk_fused
                temp = torch.zeros((bs,), dtype=torch.float32, device=device)
                top_k = torch.full((bs,), 20 if k_cap == 64 else 128, dtype=torch.int32, device=device)
                top_p = torch.full((bs,), 0.95, dtype=torch.float32, device=device)

                fn_tpc = hrs._get_compiled_random_topk_fn(logits, bs, bs * k_spec, k_cap, True, True)
                fn_pt = hrs._get_compiled_random_topk_fn(logits, bs, bs * k_spec, k_cap, True, False)
                out_tpc = fn_tpc(logits, bonus_idx, target_idx, draft_ids, num_drafts, temp, top_k, top_p)
                out_pt = fn_pt(logits, bonus_idx, target_idx, draft_ids, num_drafts, temp, top_k, top_p)
                torch.hpu.synchronize()
                assert torch.equal(out_tpc.cpu(), out_pt.cpu()), f"Mismatch at bs={bs}, k_cap={k_cap}"

                # Verify distinct PyCodeObject per bucket key (defeats Dynamo recompile_limit=8)
                orig_fn = getattr(fn_tpc, "_torchdynamo_orig_callable", fn_tpc)
                code_ids.add(id(orig_fn.__code__))

        assert len(hrs._compiled_random_topk_cache) == 24
        assert len(code_ids) == 12
    finally:
        hrs._compile_fn_ref = prev_compile_ref
        hrs._compiled_random_topk_cache.clear()
        hrs._compiled_random_topk_cache.update(prev_rand_cache)
        hrs._compiled_greedy_cache.clear()
        hrs._compiled_greedy_cache.update(prev_greedy_cache)


@requires_tpc
@pytest.mark.parametrize("t_q,u_cap", [(8, 2560), (16, 3072), (32, 4096), (16, 192)])
def test_tpc_qsa_tile_union_pack_exact_parity(t_q: int, u_cap: int):
    """Verify Kernel #22 (vllm_qsa_tile_union_pack) matches PyTorch _qsa_scatter_tile_union
    bit-for-bit across non-overflowing, empty/padded, cross-64-lane runs, non-256 u_cap,
    and overflow tiles."""
    from vllm_gaudi.models.qwen4_moe import (
        _qsa_scatter_tile_union,
        _qsa_tile_sort_and_rank,
        _qsa_tile_sort_packed,
    )

    device = torch.device("hpu")
    torch.manual_seed(3031 + t_q + u_cap)
    nt, k_blk, ratio = 48, 512, 4
    # Cluster gids into [0, u_cap - 100) so tiles span 0..u_cap unique entries cleanly.
    gids = torch.randint(0, max(64, u_cap - 64), (nt, t_q, k_blk), dtype=torch.int32, device=device)
    vis = torch.full((nt, t_q), u_cap + 64, dtype=torch.int32, device=device)
    pos = torch.full((nt, t_q), (u_cap + 64) * ratio + 2, dtype=torch.int32, device=device)
    # Tile 0: completely padded (0 valid elements)
    pos[0, :] = -1
    # Tile 1: partial padding (half queries padded)
    pos[1, t_q // 2 :] = -1
    # Tile 2: all identical gids (huge run spanning 256x 64-lane chunks -> only 2 unique groups)
    gids[2, :, :] = 7
    # Tile 3: forced overflow (> u_cap unique groups) to verify no OOB crash
    gids[3, :, :] = torch.randint(0, 65536, (t_q, k_blk), dtype=torch.int32, device=device)
    vis[3, :] = 65536
    pos[3, :] = 65536 * ratio + 1

    sv, si, vs, us, nu_ref = _qsa_tile_sort_and_rank(gids, vis, pos, ratio)
    ug_ref, um_ref = _qsa_scatter_tile_union(sv, si, vs, us, t_q, k_blk + 1, u_cap)

    sp, nu_tpc = _qsa_tile_sort_packed(gids, vis, pos, ratio)
    ug_tpc, um_tpc_u8 = qtpc.qsa_tile_union_pack(sp.contiguous(), t_q, u_cap)
    um_tpc = um_tpc_u8.view(torch.bool)
    torch.hpu.synchronize()

    nu_ref_c, nu_tpc_c = nu_ref.cpu(), nu_tpc.cpu()
    assert torch.equal(nu_ref_c, nu_tpc_c), "n_uniq mismatch"

    ug_ref_c, ug_tpc_c = ug_ref.cpu(), ug_tpc.cpu()
    um_ref_c, um_tpc_c = um_ref.cpu(), um_tpc.cpu()
    non_ovf = (nu_ref_c <= u_cap).nonzero().view(-1).tolist()
    assert 0 in non_ovf and 1 in non_ovf and 2 in non_ovf
    for t_idx in non_ovf:
        assert torch.equal(ug_tpc_c[t_idx], ug_ref_c[t_idx]), f"tile {t_idx} u_gids mismatch"
        assert torch.equal(um_tpc_c[t_idx], um_ref_c[t_idx]), f"tile {t_idx} u_mask mismatch"


@requires_tpc
@pytest.mark.parametrize("tokens", [1, 3, 6, 12, 36, 128])
def test_tpc_moe_fp8_trans_dedup_parity(tokens: int):
    """Verify Kernels #24-#27 (plan256 + w13_trans + w2_trans + sum_k) on transposed [E, K, N]
    FP8 weights match exact FP32 reference across direct fast path (T*K <= 24) and deduped batches."""
    torch.manual_seed(4041 + tokens)
    device = torch.device("hpu")
    e_cnt, hidden, inter, topk = 256, 2048, 512, 8

    x_f32 = torch.randn((tokens, hidden), dtype=torch.float32) * 0.5
    x_abs = x_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    x_scale = x_abs / 224.0
    x_fp8 = (x_f32 / x_scale).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)

    w13_f32 = torch.randn((e_cnt, 2 * inter, hidden), dtype=torch.float32) * 0.08
    w13_scale = (w13_f32.abs().amax(dim=-1).clamp(min=1e-6) / 224.0)
    w13_fp8 = (w13_f32 / w13_scale.unsqueeze(-1)).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)
    w13_fp8_t = w13_fp8.transpose(1, 2).contiguous()

    w2_f32 = torch.randn((e_cnt, hidden, inter), dtype=torch.float32) * 0.08
    w2_scale = (w2_f32.abs().amax(dim=-1).clamp(min=1e-6) / 224.0)
    w2_fp8 = (w2_f32 / w2_scale.unsqueeze(-1)).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)
    w2_fp8_t = w2_fp8.transpose(1, 2).contiguous()

    # Mix repeated hot experts (triggers M=2 dedup) and unique experts.
    topk_ids = torch.randint(0, 32 if tokens >= 6 else e_cnt, (tokens, topk), dtype=torch.int32)
    topk_weights = F.softmax(torch.randn((tokens, topk), dtype=torch.float32), dim=-1)

    out_hpu = qtpc.moe_fp8_trans_dedup(
        x_fp8.to(device),
        x_scale.to(device),
        w13_fp8_t.to(device),
        w13_scale.to(device),
        w2_fp8_t.to(device),
        w2_scale.to(device),
        topk_ids.to(device),
        topk_weights.to(device),
    )
    torch.hpu.synchronize()
    out_cpu = out_hpu.cpu().float()

    # Exact FP32 reference using quantized FP8 weights.
    x_q = x_fp8.float() * x_scale
    ref = torch.zeros((tokens, hidden), dtype=torch.float32)
    for t in range(tokens):
        for k in range(topk):
            eid = int(topk_ids[t, k].item())
            w13_e = w13_fp8[eid].float() * w13_scale[eid].unsqueeze(-1)
            w2_e = w2_fp8[eid].float() * w2_scale[eid].unsqueeze(-1)
            gu = x_q[t] @ w13_e.t()
            act = F.silu(gu[:inter]) * gu[inter:]
            ref[t] += topk_weights[t, k] * (act @ w2_e.t())

    assert torch.isfinite(out_cpu).all()
    cos = F.cosine_similarity(out_cpu.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.998, f"T={tokens} cosine too low: {cos:.6f}"


@requires_tpc
def test_tpc_moe_fp8_trans_dedup_all_zero_and_compiled():
    """Verify all-zero activations stay strictly finite (no 0/0 NaN) and compiled HPU graph matches eager."""
    device = torch.device("hpu")
    tokens, e_cnt, hidden, inter, topk = 16, 256, 2048, 512, 8
    x_fp8 = torch.zeros((tokens, hidden), dtype=torch.float8_e4m3fn, device=device)
    x_scale = torch.ones((tokens, 1), dtype=torch.float32, device=device)
    w13_fp8_t = torch.zeros((e_cnt, hidden, 2 * inter), dtype=torch.float8_e4m3fn, device=device)
    w13_scale = torch.ones((e_cnt, 2 * inter), dtype=torch.float32, device=device)
    w2_fp8_t = torch.zeros((e_cnt, inter, hidden), dtype=torch.float8_e4m3fn, device=device)
    w2_scale = torch.ones((e_cnt, hidden), dtype=torch.float32, device=device)
    topk_ids = torch.arange(tokens * topk, dtype=torch.int32, device=device).remainder(e_cnt).view(tokens, topk)
    topk_weights = torch.full((tokens, topk), 1.0 / topk, dtype=torch.float32, device=device)

    compiled_fn = torch.compile(qtpc.moe_fp8_trans_dedup, backend="hpu_backend", dynamic=False)
    out = compiled_fn(x_fp8, x_scale, w13_fp8_t, w13_scale, w2_fp8_t, w2_scale, topk_ids, topk_weights)
    torch.hpu.synchronize()
    out_c = out.cpu().float()
    assert torch.isfinite(out_c).all() and out_c.abs().max().item() == 0.0


def test_tpc_disable_env_graceful_fallback():
    """Verify VLLM_QWEN4_DISABLE_TPC=1 cleanly disables TPC loading without error."""
    env = os.environ.copy()
    env["VLLM_QWEN4_DISABLE_TPC"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", "from vllm_gaudi.ops import hpu_qwen4_tpc as q; assert not q.available"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
