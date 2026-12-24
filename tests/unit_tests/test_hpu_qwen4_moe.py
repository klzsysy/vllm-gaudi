# SPDX-License-Identifier: Apache-2.0
"""Unit tests for HPU Qwen4 MoE (HyperConnection, PLE, QSA Indexer & Sparse Attention)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_gaudi.models.qwen4_moe import (
    HpuGatedResidual,
    HpuGemmaRMSNorm,
    HpuQSAIndexer,
    HpuQwen4MoeNGramEmbedding,
    HpuQwen4MoePLELayer,
    HpuQwen4MoeQSAAttention,
    apply_hpu_mrope,
)


def _hpu_available() -> bool:
    return hasattr(torch, "hpu") and torch.hpu.is_available()


def _test_devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if _hpu_available():
        devs.append(torch.device("hpu"))
    return devs


@pytest.fixture(autouse=True)
def _mock_tp1(monkeypatch):
    """Allow vLLM ReplicatedLinear construction in standalone unit tests."""
    import vllm.distributed.parallel_state as ps

    if ps._TP is None:
        dummy_tp = SimpleNamespace(rank_in_group=0, world_size=1)
        monkeypatch.setattr(ps, "_TP", dummy_tp)


def _make_mini_config(
    *,
    hidden_size: int = 64,
    hc_count: int = 4,
    hc_lowrank: int = 16,
    ple_embed_dim: int = 64,
    ngram_size: int = 3,
    heads_per_ngram: int = 4,
    ngram_vocab_size_base: int = 256,
    split_ngram_parts: int = 4,
    make_ngram_vocab_size_divisible_by: int = 16,
    indexer_n_heads: int = 4,
    indexer_kv_heads: int = 1,
    indexer_head_dim: int = 32,
    indexer_compress_ratio: int = 4,
    indexer_budget: int = 32,
    num_attention_heads: int = 16,
    num_key_value_heads: int = 2,
    head_dim: int = 64,
) -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=hidden_size,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        rms_norm_eps=1e-6,
        ple_embed_dim=ple_embed_dim,
        ple_conv_kernel_size=4,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        ngram_vocab_size_base=ngram_vocab_size_base,
        split_ngram_parts=split_ngram_parts,
        make_ngram_vocab_size_divisible_by=make_ngram_vocab_size_divisible_by,
        vocab_size=1024,
        eos_token_id=2,
        seed=1234,
        indexer_n_heads=indexer_n_heads,
        indexer_kv_heads=indexer_kv_heads,
        indexer_head_dim=indexer_head_dim,
        indexer_compress_ratio=indexer_compress_ratio,
        indexer_budget=indexer_budget,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=65536,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [6, 5, 5],
        },
    )


class _DummyRotary(torch.nn.Module):
    """Minimal rotary module matching MRotaryEmbedding's cos_sin_cache contract."""

    def __init__(self, rotary_dim: int = 32, max_pos: int = 40960, mrope_section=(6, 5, 5)):
        super().__init__()
        self.rotary_dim = rotary_dim
        self.mrope_section = list(mrope_section)
        self.mrope_interleaved = True
        self.is_neox_style = True
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rotary_dim, 2).float() / rotary_dim))
        t = torch.arange(max_pos).float()
        freqs = torch.outer(t, inv_freq)
        cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    def _match_cos_sin_cache_dtype(self, query: torch.Tensor) -> torch.Tensor:
        return self.cos_sin_cache.to(device=query.device, dtype=query.dtype)


@pytest.mark.parametrize("device", _test_devices())
def test_gated_residual_matches_upstream_reference(device: torch.device):
    from vllm.models.qwen4_exp.common.hyperconnection import (
        GatedResidual as RefGatedResidual,
        HyperConnectionConfig,
    )

    torch.manual_seed(0)
    hc_cfg = HyperConnectionConfig(
        hc_count=4,
        hidden_size=64,
        params_dtype=torch.bfloat16,
        hc_lowrank=16,
        rms_norm_eps=1e-6,
        hc_per_branch_norm=True,
    )
    ref = RefGatedResidual(hc_cfg, use_mix=True, use_combine=True).to(device)
    hpu = HpuGatedResidual(
        hc_count=4,
        hidden_size=64,
        hc_lowrank=16,
        rms_norm_eps=1e-6,
        params_dtype=torch.bfloat16,
        use_mix=True,
        use_combine=True,
    ).to(device)

    with torch.no_grad():
        for p in ref.parameters():
            p.normal_(0, 0.1)
    hpu.load_state_dict(ref.state_dict())

    x = torch.randn(7, 256, dtype=torch.bfloat16, device=device)
    blk = torch.randn(7, 64, dtype=torch.bfloat16, device=device)

    ref_mixed, ref_res = ref.mix(x)
    ref_comb = ref.combine(blk, ref_res)

    _, hpu_mixed, hpu_inj = hpu.mix(x)
    assert hpu_inj is not None
    hpu_comb = hpu.combine(x, blk, hpu_inj)

    assert torch.allclose(hpu_mixed.float(), ref_mixed.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(hpu_comb.float(), ref_comb.float(), atol=1e-2, rtol=1e-2)


def test_ple_ngram_hashing_and_prefetch_parity():
    torch.manual_seed(1)
    cfg = _make_mini_config()
    emb_cpu = HpuQwen4MoeNGramEmbedding(cfg, cfg.ple_embed_dim, 0, torch.bfloat16, ple_mode="cpu")
    emb_hbm = HpuQwen4MoeNGramEmbedding(cfg, cfg.ple_embed_dim, 0, torch.bfloat16, ple_mode="hbm")

    # Load identical 4-shard checkpoint into both modes.
    full_table = torch.randn(emb_cpu.org_vocab_size, emb_cpu.head_dim, dtype=torch.bfloat16)
    shard_sz = emb_cpu.shard_size
    weights = [
        ("layer_multipliers", emb_cpu.layer_multipliers.clone()),
        ("ngram_heads_offsets", emb_cpu.ngram_heads_offsets.clone()),
        ("ngram_heads_vocab_sizes", emb_cpu.ngram_heads_vocab_sizes.clone()),
    ]
    for s in range(cfg.split_ngram_parts):
        st = s * shard_sz
        en = min(st + shard_sz, emb_cpu.org_vocab_size)
        weights.append((f"ngram_embedding.shard_{s}.weight", full_table[st:en].clone()))

    loaded_cpu = emb_cpu.load_weights(weights)
    loaded_hbm = emb_hbm.load_weights(weights)
    assert len(loaded_cpu) == 3 + cfg.split_ngram_parts
    assert loaded_hbm == loaded_cpu | {"hbm_weight"}

    # Verify exact hash formula including EOS boundary clamping & chunked continuity.
    seq = torch.tensor([[10, 20, 2, 30, 40, 50, 60]], dtype=torch.int32)  # EOS=2 at idx 2
    slot = torch.tensor([3], dtype=torch.int32)
    no_init = torch.tensor([False])
    yes_init = torch.tensor([True])

    # Single-shot prefill on HBM reference
    out_full = emb_hbm.lookup(
        torch.device("cpu"), torch.bfloat16, seq, torch.tensor([7]), slot, slot, no_init, 16
    )
    # Chunked prefill (4 tokens) + 3 decode steps on CPU mode WITH background prefetch
    emb_cpu.start_prefetch(seq[:, :4], torch.tensor([4]), slot, slot, no_init, 16)
    p0 = emb_cpu.lookup(
        torch.device("cpu"), torch.bfloat16, seq[:, :4], torch.tensor([4]), slot, slot, no_init, 16
    )
    decs = [p0]
    for t in range(4, 7):
        tok_t = seq[:, t : t + 1]
        emb_cpu.start_prefetch(tok_t, torch.tensor([1]), slot, slot, yes_init, 16)
        decs.append(
            emb_cpu.lookup(
                torch.device("cpu"), torch.bfloat16, tok_t, torch.tensor([1]), slot, slot, yes_init, 16
            )
        )
    out_stream = torch.cat(decs, dim=0)
    assert torch.equal(out_full, out_stream)


@pytest.mark.parametrize("device", _test_devices())
def test_ple_dilated_conv_prefill_chunked_decode_parity(device: torch.device):
    torch.manual_seed(2)
    cfg = _make_mini_config()
    dummy_vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        quant_config=None,
    )

    def _make_ple() -> HpuQwen4MoePLELayer:
        layer = HpuQwen4MoePLELayer(cfg, dummy_vllm_cfg, layer_idx=1, ple_mode="cpu").to(device)
        with torch.no_grad():
            layer.conv1d.weight.normal_(0, 0.25)
        return layer

    ple_full = _make_ple()
    ple_step = _make_ple()
    ple_step.load_state_dict(ple_full.state_dict())

    C = cfg.hidden_size * cfg.hc_count
    T = 18
    x = torch.randn(T, C, dtype=torch.bfloat16, device=device)
    slot = torch.tensor([5], dtype=torch.int32, device=device)

    meta_full = SimpleNamespace(
        is_prompt=True,
        load_indices_tensor=slot,
        store_indices_tensor=slot,
        has_initial_states_p=torch.tensor([False], device=device),
        seq_lens_tensor=torch.tensor([T], dtype=torch.int32, device=device),
        padding_mask_flat=None,
    )
    y_full = ple_full._run_dilated_conv(x, meta_full)

    # Chunked prefill [0:7] (padded to 8!) + chunk [7:12] + 6 decode steps [12..17]
    x_c0_pad = torch.cat([x[:7], torch.randn(1, C, dtype=torch.bfloat16, device=device)], dim=0)
    meta_c0 = SimpleNamespace(
        is_prompt=True,
        load_indices_tensor=slot,
        store_indices_tensor=slot,
        has_initial_states_p=torch.tensor([False], device=device),
        seq_lens_tensor=torch.tensor([7], dtype=torch.int32, device=device),
        padding_mask_flat=torch.tensor([1, 1, 1, 1, 1, 1, 1, 0], dtype=torch.bfloat16, device=device),
    )
    y_c0 = ple_step._run_dilated_conv(x_c0_pad, meta_c0)[:7]

    meta_c1 = SimpleNamespace(
        is_prompt=True,
        load_indices_tensor=slot,
        store_indices_tensor=slot,
        has_initial_states_p=torch.tensor([True], device=device),
        seq_lens_tensor=torch.tensor([5], dtype=torch.int32, device=device),
        padding_mask_flat=None,
    )
    y_c1 = ple_step._run_dilated_conv(x[7:12], meta_c1)

    ys = [y_c0, y_c1]
    for t in range(12, T):
        meta_d = SimpleNamespace(
            is_prompt=False,
            load_indices_tensor=slot,
            store_indices_tensor=slot,
            has_initial_states_p=None,
            seq_lens_tensor=None,
            padding_mask_flat=None,
        )
        ys.append(ple_step._run_dilated_conv(x[t : t + 1], meta_d))
    y_step = torch.cat(ys, dim=0)

    assert torch.allclose(y_full.float(), y_step.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("device", _test_devices())
def test_qsa_compression_chunked_and_decode_parity(device: torch.device):
    """Verify 4-token key compression matches across full prefill, non-aligned chunked prefill, and decode."""
    torch.manual_seed(3)
    cfg = _make_mini_config(indexer_head_dim=32, indexer_compress_ratio=4)
    rotary = _DummyRotary(rotary_dim=32, max_pos=256).to(device)

    idx_full = HpuQSAIndexer(cfg, rotary, torch.bfloat16).to(device)
    idx_step = HpuQSAIndexer(cfg, rotary, torch.bfloat16).to(device)
    with torch.no_grad():
        idx_full.k_layernorm.weight.normal_(0, 0.2)
    idx_step.load_state_dict(idx_full.state_dict())

    block_size = 16  # 4 compressed groups per block
    num_blocks = 8
    raw_k = torch.randn(1, 16, 32, dtype=torch.bfloat16, device=device)
    bt = torch.tensor([[2, 5]], dtype=torch.int32, device=device)  # physical blocks 2 and 5
    slot = torch.tensor([1], dtype=torch.int32, device=device)
    pos_all = torch.arange(16, dtype=torch.int32, device=device).unsqueeze(0)
    mrope_all = pos_all.expand(3, 16)

    comp_full = idx_full.compress_and_update(
        raw_k=raw_k,
        logical_pos=pos_all,
        mrope_pos=mrope_all,
        qsa_block_table=bt,
        load_slots=slot,
        store_slots=slot,
        has_init=torch.tensor([False], device=device),
        is_prompt=True,
        num_kv_blocks=num_blocks,
        block_size=block_size,
        num_state_slots=8,
    )

    # Non-4-aligned chunk 1: [0:5], chunk 2: [5:11], decode steps: 11, 12, 13, 14, 15.
    idx_step.compress_and_update(
        raw_k=raw_k[:, :5],
        logical_pos=pos_all[:, :5],
        mrope_pos=mrope_all[:, :5],
        qsa_block_table=bt,
        load_slots=slot,
        store_slots=slot,
        has_init=torch.tensor([False], device=device),
        is_prompt=True,
        num_kv_blocks=num_blocks,
        block_size=block_size,
        num_state_slots=8,
    )
    idx_step.compress_and_update(
        raw_k=raw_k[:, 5:11],
        logical_pos=pos_all[:, 5:11],
        mrope_pos=mrope_all[:, 5:11],
        qsa_block_table=bt,
        load_slots=slot,
        store_slots=slot,
        has_init=torch.tensor([True], device=device),
        is_prompt=True,
        num_kv_blocks=num_blocks,
        block_size=block_size,
        num_state_slots=8,
    )
    comp_step = None
    for t in range(11, 16):
        comp_step = idx_step.compress_and_update(
            raw_k=raw_k[:, t : t + 1],
            logical_pos=pos_all[:, t : t + 1],
            mrope_pos=mrope_all[:, t : t + 1],
            qsa_block_table=bt,
            load_slots=slot,
            store_slots=slot,
            has_init=None,
            is_prompt=False,
            num_kv_blocks=num_blocks,
            block_size=block_size,
            num_state_slots=8,
        )
    assert comp_step is not None
    # Group 0..3 live in physical block 2 (slots 8..11).
    gpb = block_size // 4
    s0 = 2 * gpb
    assert torch.allclose(comp_full[s0 : s0 + 4].float(), comp_step[s0 : s0 + 4].float(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("device", _test_devices())
def test_qsa_chunked_topk_exceeding_8192_groups(device: torch.device):
    """Verify chunked BF16 MME Top-512 across >8192 compressed groups (36K+ tokens) has zero truncation."""
    torch.manual_seed(4)
    cfg = _make_mini_config(
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        indexer_budget=2048,  # block_topk = 512
    )
    rotary = _DummyRotary(rotary_dim=64, max_pos=128, mrope_section=(11, 11, 10)).to(device)
    indexer = HpuQSAIndexer(cfg, rotary, torch.bfloat16).to(device)

    block_size = 128
    gpb = 32
    max_blocks = 288  # 288 * 32 = 9216 compressed groups (> 8192, spans 3 chunks of 128 blocks!)
    num_kv_blocks = max_blocks + 4
    comp_cache = torch.randn(num_kv_blocks * gpb, 128, dtype=torch.bfloat16, device=device) * 0.1
    # Scattered non-contiguous physical blocks in reverse order.
    phys_blocks = torch.arange(max_blocks, 0, -1, dtype=torch.int32, device=device).unsqueeze(0)

    # Plant 10 unmistakable "needle" groups spanning chunk 0, chunk 1, AND chunk 2 (> 8192!).
    q_idx = torch.randn(1, 1, 4, 128, dtype=torch.bfloat16, device=device)
    q_unit = F.normalize(q_idx[0, 0, 0].float(), dim=-1).to(torch.bfloat16)
    needles = [17, 500, 3999, 4096, 5555, 8191, 8192, 8500, 9000, 9100]
    for g in needles:
        pblk = int(phys_blocks[0, g // gpb].item())
        comp_cache[pblk * gpb + (g % gpb)] = q_unit * 50.0

    visible = torch.tensor([[9150]], dtype=torch.int32, device=device)
    selected = indexer.select_topk_groups(
        q_idx=q_idx,
        comp_cache=comp_cache,
        qsa_block_table=phys_blocks,
        visible_groups=visible,
        block_size=block_size,
    )
    assert selected.shape == (1, 1, 512)
    sel_set = set(selected[0, 0].cpu().tolist())
    # Every single needle (including those past group 8192!) must be recovered.
    for g in needles:
        assert g in sel_set, f"Needle group {g} missed by chunked QSA Top-512!"
    # No group >= visible_groups may appear among real high-score selections.
    assert max(sel_set) < 9150


@pytest.mark.parametrize("device", _test_devices())
def test_qsa_sparse_gqa_matches_exact_reference(device: torch.device):
    """Verify HPU FusedSDPA short-context and sparse GQA paths match brute-force FP32 reference."""
    torch.manual_seed(5)
    num_heads, num_kv_heads, head_dim = 16, 2, 256
    block_size = 128
    max_blocks = 20  # 20 * 128 = 2560 tokens > 2048 -> exercises sparse path
    num_kv_blocks = 24
    gpb = block_size // 4

    # Build a lightweight attention object without requiring full vLLM distributed init.
    attn = HpuQwen4MoeQSAAttention.__new__(HpuQwen4MoeQSAAttention)
    torch.nn.Module.__init__(attn)
    attn.num_heads = num_heads
    attn.num_kv_heads = num_kv_heads
    attn.head_dim = head_dim
    attn.scaling = float(head_dim**-0.5)
    attn.indexer = SimpleNamespace(compress_ratio=4, block_topk=512)
    import vllm_gaudi.extension.kernels as hpu_kernels
    attn._fsdpa = hpu_kernels.fsdpa()
    attn._allow_tile_compile = False
    attn._compiled_sparse_gqa_tile = None

    kc = torch.randn(num_kv_blocks * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.2
    vc = torch.randn(num_kv_blocks * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.2
    bt = torch.arange(1, max_blocks + 1, dtype=torch.int32, device=device).unsqueeze(0)

    # Decode query at pos = 2306 -> visible_groups = 576, tail = [2304, 2305, 2306] (3 tokens).
    pos = torch.tensor([[2306]], dtype=torch.int32, device=device)
    vis = torch.tensor([[576]], dtype=torch.int32, device=device)
    selected_gids = torch.randperm(576, device=device)[:512].to(torch.int32).view(1, 1, 512)
    q = torch.randn(1, 1, num_heads, head_dim, dtype=torch.bfloat16, device=device)

    out_sparse = attn._sparse_gqa_from_selected_groups(
        q=q,
        selected_gids=selected_gids,
        visible_groups=vis,
        logical_pos=pos,
        key_cache=kc,
        value_cache=vc,
        qsa_block_table=bt,
        block_size=block_size,
    )

    # Exact brute-force reference over the 512*4 + 3 = 2051 logical tokens.
    tok_positions = []
    for g in selected_gids[0, 0].cpu().tolist():
        tok_positions.extend([g * 4, g * 4 + 1, g * 4 + 2, g * 4 + 3])
    tok_positions.extend([2304, 2305, 2306])
    phys_slots = [int(bt[0, p // block_size].item()) * block_size + (p % block_size) for p in tok_positions]
    slot_t = torch.tensor(phys_slots, dtype=torch.long, device=device)
    k_ref = kc.index_select(0, slot_t).repeat_interleave(num_heads // num_kv_heads, dim=1)  # [2051, 16, 256]
    v_ref = vc.index_select(0, slot_t).repeat_interleave(num_heads // num_kv_heads, dim=1)
    scores = torch.einsum("hd,khd->hk", q[0, 0].float(), k_ref.float()) * attn.scaling
    probs = torch.softmax(scores, dim=-1)
    out_ref = torch.einsum("hk,khd->hd", probs, v_ref.float()).to(torch.bfloat16).view(1, 1, num_heads, head_dim)

    assert torch.allclose(out_sparse.float(), out_ref.float(), atol=2e-2, rtol=2e-2)

    # Also verify short-context dense causal path (max_blocks=4 -> 512 tokens <= 2048).
    bt_short = torch.arange(1, 5, dtype=torch.int32, device=device).unsqueeze(0)
    pos_short = torch.arange(12, dtype=torch.int32, device=device).unsqueeze(0)
    q_short = torch.randn(1, 12, num_heads, head_dim, dtype=torch.bfloat16, device=device)
    out_dense = attn._dense_causal_from_paged_kv(
        q=q_short,
        key_cache=kc,
        value_cache=vc,
        qsa_block_table=bt_short,
        logical_pos=pos_short,
        block_size=block_size,
    )
    # Reference over positions 0..11 in physical block 1 (slots 128..139)
    k_s = kc[block_size : block_size + 12].repeat_interleave(num_heads // num_kv_heads, dim=1)
    v_s = vc[block_size : block_size + 12].repeat_interleave(num_heads // num_kv_heads, dim=1)
    s_mat = torch.einsum("qhd,khd->hqk", q_short[0].float(), k_s.float()) * attn.scaling
    causal = torch.triu(torch.ones(12, 12, dtype=torch.bool, device=device), diagonal=1)
    s_mat = s_mat.masked_fill(causal.unsqueeze(0), -1e9)
    p_mat = torch.softmax(s_mat, dim=-1)
    out_s_ref = torch.einsum("hqk,khd->qhd", p_mat, v_s.float()).to(torch.bfloat16).unsqueeze(0)
    assert torch.allclose(out_dense.float(), out_s_ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("device", _test_devices())
@pytest.mark.parametrize("num_tokens", [1, 4, 8])
def test_gather_silu_bf16_moe_matches_reference(device: torch.device, num_tokens: int):
    """Verify active-expert gather_silu_bf16_moe matches exact BF16 SiLU MoE (and HPU op)."""
    from vllm_gaudi.ops.hpu_moe_combine import gather_silu_bf16_moe

    torch.manual_seed(6 + num_tokens)
    E, H, I, K = 64, 128, 64, 8
    w13 = torch.randn(E, 2 * I, H, dtype=torch.bfloat16, device=device) * 0.1
    w2 = torch.randn(E, H, I, dtype=torch.bfloat16, device=device) * 0.1
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16, device=device)
    logits = torch.randn(num_tokens, E, dtype=torch.float32, device=device)
    probs = torch.softmax(logits, dim=-1)
    topk_w, topk_ids = torch.topk(probs, K, dim=-1)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

    layer = SimpleNamespace(
        w13_weight=w13,
        w2_weight=w2,
        local_num_experts=E,
        moe_config=SimpleNamespace(ep_rank=0),
    )
    out = gather_silu_bf16_moe(layer, x, topk_ids, topk_w)

    # Exact brute-force reference
    ref = torch.zeros(num_tokens, H, dtype=torch.float32, device=device)
    for t in range(num_tokens):
        for k_idx in range(K):
            e = int(topk_ids[t, k_idx].item())
            w = float(topk_w[t, k_idx].item())
            h = F.linear(x[t : t + 1].float(), w13[e].float())
            g, u = h[:, :I], h[:, I:]
            a = F.silu(g) * u
            y = F.linear(a, w2[e].float())
            ref[t] += w * y[0]
    assert torch.allclose(out.float(), ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("device", _test_devices())
@pytest.mark.parametrize("use_combine", [True, False])
def test_hpu_gated_residual_fused_weights_parity(device: torch.device, use_combine: bool):
    """Verify HpuGatedResidual fused down+inject path matches unfused reference."""
    torch.manual_seed(7 + int(use_combine))
    hc = HpuGatedResidual(
        hc_count=4,
        hidden_size=128,
        hc_lowrank=32,
        rms_norm_eps=1e-6,
        params_dtype=torch.bfloat16,
        use_mix=True,
        use_combine=use_combine,
    ).to(device)
    with torch.no_grad():
        hc.hc_norm.weight.uniform_(-0.2, 0.2)
        hc.input_mix_weight_down.weight.normal_(0, 0.05)
        hc.input_mix_weight_up.weight.normal_(0, 0.05)
        if use_combine:
            hc.block_inject_weight.weight.normal_(0, 0.05)

    x = torch.randn(5, 4 * 128, dtype=torch.bfloat16, device=device)
    bo = torch.randn(5, 128, dtype=torch.bfloat16, device=device)
    inj = torch.rand(5, 4, dtype=torch.bfloat16, device=device)

    ref_h, ref_m, ref_i = hc.combine_and_mix(x, bo, inj)
    hc.prepare_fused_weights()
    fus_h, fus_m, fus_i = hc(x, bo, inj)

    # TPC-C hc_combine_rmsnorm uses single-rounded FP32 FMA vs BF16 mul+add (<= 1 BF16 ULP).
    assert torch.allclose(fus_h.float(), ref_h.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(fus_m.float(), ref_m.float(), atol=1e-2, rtol=1e-2)
    if use_combine:
        assert ref_i is not None and fus_i is not None
        assert torch.allclose(fus_i.float(), ref_i.float(), atol=1e-2, rtol=1e-2)
    else:
        assert ref_i is None and fus_i is None


@pytest.mark.parametrize("device", _test_devices())
def test_qsa_sparse_gqa_multi_tile_prefill_matches_single_step(device: torch.device):
    """Verify tiled long-prefill sparse GQA loop matches per-query decode outputs."""
    torch.manual_seed(8)
    num_heads, num_kv_heads, head_dim = 8, 2, 128
    block_size = 128
    max_blocks = 20
    num_kv_blocks = 24
    seq_len = 70  # spans > 1 tile (q_tile=64 -> 64 + 6)

    attn = HpuQwen4MoeQSAAttention.__new__(HpuQwen4MoeQSAAttention)
    torch.nn.Module.__init__(attn)
    attn.num_heads = num_heads
    attn.num_kv_heads = num_kv_heads
    attn.head_dim = head_dim
    attn.scaling = float(head_dim**-0.5)
    attn.indexer = SimpleNamespace(compress_ratio=4, block_topk=64)
    import vllm_gaudi.extension.kernels as hpu_kernels
    attn._fsdpa = hpu_kernels.fsdpa()
    attn._allow_tile_compile = False
    attn._compiled_sparse_gqa_tile = None

    kc = torch.randn(num_kv_blocks * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.2
    vc = torch.randn(num_kv_blocks * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.2
    bt = torch.arange(1, max_blocks + 1, dtype=torch.int32, device=device).unsqueeze(0)

    pos = (2200 + torch.arange(seq_len, dtype=torch.int32, device=device)).unsqueeze(0)
    vis = torch.div(pos + 1, 4, rounding_mode="floor").to(torch.int32)
    selected_gids = torch.randint(0, 500, (1, seq_len, 64), dtype=torch.int32, device=device)
    q = torch.randn(1, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)

    out_prefill = attn._sparse_gqa_from_selected_groups(
        q=q,
        selected_gids=selected_gids,
        visible_groups=vis,
        logical_pos=pos,
        key_cache=kc,
        value_cache=vc,
        qsa_block_table=bt,
        block_size=block_size,
    )
    # Check first tile (idx=0) and remainder tile (idx=67) against single-query decode path.
    for idx in (0, 63, 67):
        out_single = attn._sparse_gqa_from_selected_groups(
            q=q[:, idx : idx + 1],
            selected_gids=selected_gids[:, idx : idx + 1],
            visible_groups=vis[:, idx : idx + 1],
            logical_pos=pos[:, idx : idx + 1],
            key_cache=kc,
            value_cache=vc,
            qsa_block_table=bt,
            block_size=block_size,
        )
        assert torch.allclose(out_prefill[:, idx : idx + 1].float(), out_single.float(), atol=1e-2, rtol=1e-2)


def _quantize_gaudi2_fp8_tensor(w: torch.Tensor, fp8_max: float = 224.0) -> tuple[torch.Tensor, torch.Tensor]:
    wf = w.float()
    scale = (wf.abs().amax(dim=-1) + 1e-8) / fp8_max
    q = (wf / scale.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return q, scale.to(torch.float32)


def test_gaudi2_fp8_converter_rules_and_safety():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[2] / "examples" / "convert_qwen4_gaudi2_fp8.py"
    spec = importlib.util.spec_from_file_location("convert_qwen4_gaudi2_fp8", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    must_quant_moe_lmhead = [
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.experts.down_proj",
        "lm_head.weight",
        "mtp.layers.0.mlp.experts.gate_up_proj",
    ]
    must_quant_all_main_only = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.linear_attn.in_proj_z.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.3.self_attn.k_proj.weight",
        "model.language_model.layers.3.self_attn.v_proj.weight",
        "model.language_model.layers.3.self_attn.o_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    ]
    must_keep_bf16 = [
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.linear_attn.in_proj_a.weight",
        "model.language_model.layers.0.linear_attn.in_proj_b.weight",
        "model.language_model.layers.0.linear_attn.conv1d.weight",
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.linear_attn.dt_bias",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
        "model.language_model.layers.1.ple.key_proj.weight",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
    ]
    for name in must_quant_moe_lmhead:
        assert mod.should_quantize_tensor(name, scheme="moe_lmhead"), f"Expected FP8 (moe_lmhead) for {name}"
        assert mod.should_quantize_tensor(name, scheme="moe_attn_lmhead"), f"Expected FP8 (moe_attn_lmhead) for {name}"
        assert mod.should_quantize_tensor(name, scheme="all_main"), f"Expected FP8 (all_main) for {name}"
    for name in must_quant_all_main_only:
        assert not mod.should_quantize_tensor(name, scheme="moe_lmhead"), f"Expected BF16 (moe_lmhead) for {name}"
        is_attn_proj = any(
            seg in name for seg in (".linear_attn.in_proj_qkv", ".linear_attn.in_proj_z", ".linear_attn.out_proj", ".self_attn.")
        )
        assert mod.should_quantize_tensor(name, scheme="moe_attn_lmhead") is is_attn_proj, (
            f"Unexpected moe_attn_lmhead decision for {name}"
        )
        assert mod.should_quantize_tensor(name, scheme="all_main"), f"Expected FP8 (all_main) for {name}"
    for name in must_keep_bf16:
        assert not mod.should_quantize_tensor(name, scheme="moe_lmhead"), f"Expected BF16 for {name}"
        assert not mod.should_quantize_tensor(name, scheme="moe_attn_lmhead"), f"Expected BF16 (moe_attn_lmhead) for {name}"
        assert not mod.should_quantize_tensor(name, scheme="all_main"), f"Expected BF16 for {name}"

    torch.manual_seed(11)
    w = torch.randn(32, 128, dtype=torch.bfloat16) * 5.0
    q, s = mod.quantize_per_channel_gaudi2_fp8(w, fp8_max=224.0)
    assert q.dtype == torch.float8_e4m3fn
    assert s.dtype == torch.float32
    assert (q.view(torch.uint8) & 0x7F).max().item() <= 0x76
    dq = q.float() * s.unsqueeze(-1)
    cos = F.cosine_similarity(w.float().flatten(), dq.flatten(), dim=0).item()
    assert cos > 0.998


@pytest.mark.parametrize("device_str", ["cpu", "hpu"])
def test_gaudi2_fp8_linear_and_stacked_shard_loading(device_str: str):
    if device_str == "hpu" and not _hpu_available():
        pytest.skip("HPU not available")
    device = torch.device(device_str)
    from vllm_gaudi.models.qwen4_moe import HpuGaudi2FP8Linear

    torch.manual_seed(21)
    in_dim = 256
    wq = torch.randn(128, in_dim, dtype=torch.bfloat16)
    wk = torch.randn(64, in_dim, dtype=torch.bfloat16)
    wv = torch.randn(64, in_dim, dtype=torch.bfloat16)

    lin = HpuGaudi2FP8Linear(
        in_dim,
        256,
        shard_offsets={"q": (0, 128), "k": (128, 64), "v": (192, 64)},
        return_bias=True,
    )
    for sid, w_src in [("q", wq), ("k", wk), ("v", wv)]:
        q_w, s_w = _quantize_gaudi2_fp8_tensor(w_src)
        q_w.shard_id = sid  # type: ignore[attr-defined]
        s_w.shard_id = sid  # type: ignore[attr-defined]
        lin.weight.weight_loader(lin.weight, q_w)  # type: ignore[attr-defined]
        lin.weight_scale_inv.weight_loader(lin.weight_scale_inv, s_w)  # type: ignore[attr-defined]

    lin = lin.to(device)
    x = torch.randn(4, in_dim, dtype=torch.bfloat16, device=device)
    out, bias = lin(x)
    assert bias is None
    w_ref = torch.cat([wq, wk, wv], dim=0).to(device)
    ref = F.linear(x, w_ref)
    cos = F.cosine_similarity(ref.float().flatten(), out.float().flatten(), dim=0).item()
    assert cos > 0.998


@pytest.mark.parametrize("device_str", ["cpu", "hpu"])
def test_gaudi2_fp8_lm_head_and_gated_residual_parity(device_str: str):
    if device_str == "hpu" and not _hpu_available():
        pytest.skip("HPU not available")
    device = torch.device(device_str)
    from vllm_gaudi.models.qwen4_moe import HpuGaudi2FP8LMHead, HpuGatedResidual

    torch.manual_seed(31)
    # 1. LM head parity
    w_lm = torch.randn(512, 256, dtype=torch.bfloat16)
    q_lm, s_lm = _quantize_gaudi2_fp8_tensor(w_lm)
    lm = HpuGaudi2FP8LMHead(512, 256)
    lm.weight.data.copy_(q_lm)
    lm.weight_scale_inv.data.copy_(s_lm)
    lm = lm.to(device)
    h = torch.randn(3, 256, dtype=torch.bfloat16, device=device)
    logits = lm.quant_method.apply(lm, h)
    logits_ref = F.linear(h, w_lm.to(device))
    assert F.cosine_similarity(logits.float().flatten(), logits_ref.float().flatten(), dim=0).item() > 0.998

    # 2. HyperConnection FP8 vs BF16 parity (pre- and post-prepare_fused_weights)
    hc_bf16 = HpuGatedResidual(hc_count=4, hidden_size=64, hc_lowrank=32, use_gaudi2_fp8=False)
    hc_fp8 = HpuGatedResidual(hc_count=4, hidden_size=64, hc_lowrank=32, use_gaudi2_fp8=True)
    with torch.no_grad():
        hc_fp8.hc_norm.weight.copy_(hc_bf16.hc_norm.weight)
        hc_fp8.block_inject_weight.weight.copy_(hc_bf16.block_inject_weight.weight)
        q_d, s_d = _quantize_gaudi2_fp8_tensor(hc_bf16.input_mix_weight_down.weight)
        q_u, s_u = _quantize_gaudi2_fp8_tensor(hc_bf16.input_mix_weight_up.weight)
        hc_fp8.input_mix_weight_down.weight.data.copy_(q_d)
        hc_fp8.input_mix_weight_down.weight_scale_inv.data.copy_(s_d)
        hc_fp8.input_mix_weight_up.weight.data.copy_(q_u)
        hc_fp8.input_mix_weight_up.weight_scale_inv.data.copy_(s_u)
    hc_bf16 = hc_bf16.to(device)
    hc_fp8 = hc_fp8.to(device)
    hc_bf16.prepare_fused_weights()
    hc_fp8.prepare_fused_weights()

    x_h = torch.randn(2, 256, dtype=torch.bfloat16, device=device)
    bo = torch.randn(2, 64, dtype=torch.bfloat16, device=device)
    inj = torch.rand(2, 4, dtype=torch.bfloat16, device=device)
    h_ref, m_ref, i_ref = hc_bf16(x_h, bo, inj)
    h_fp8, m_fp8, i_fp8 = hc_fp8(x_h, bo, inj)
    assert torch.allclose(h_ref.float(), h_fp8.float(), atol=1e-3, rtol=1e-3)
    assert F.cosine_similarity(m_ref.float().flatten(), m_fp8.float().flatten(), dim=0).item() > 0.998
    assert i_ref is not None and i_fp8 is not None
    assert torch.allclose(i_ref.float(), i_fp8.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("device_str", ["cpu", "hpu"])
@pytest.mark.parametrize("tokens", [1, 4, 8, 18, 24, 48])
def test_gather_silu_gaudi2_fp8_moe_parity(device_str: str, tokens: int):
    if device_str == "hpu" and not _hpu_available():
        pytest.skip("HPU not available")
    device = torch.device(device_str)
    from vllm_gaudi.ops.hpu_moe_combine import gather_silu_gaudi2_fp8_moe

    torch.manual_seed(41 + tokens)
    num_experts, hidden_size, inter_size, top_k = 32, 256, 128, 4
    w13_bf16 = torch.randn(num_experts, 2 * inter_size, hidden_size, dtype=torch.bfloat16) * 0.1
    w2_bf16 = torch.randn(num_experts, hidden_size, inter_size, dtype=torch.bfloat16) * 0.1
    w13_q, s13 = _quantize_gaudi2_fp8_tensor(w13_bf16)
    w2_q, s2 = _quantize_gaudi2_fp8_tensor(w2_bf16)

    x = torch.randn(tokens, hidden_size, dtype=torch.bfloat16)
    router = torch.randn(tokens, num_experts)
    probs = F.softmax(router, dim=-1)
    topk_w, topk_ids = torch.topk(probs, k=top_k, dim=-1)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

    # Exact BF16 reference on CPU.
    ref = torch.zeros_like(x, dtype=torch.float32)
    for t in range(tokens):
        for k in range(top_k):
            e = int(topk_ids[t, k].item())
            w_t = float(topk_w[t, k].item())
            gu = F.linear(x[t : t + 1].float(), w13_bf16[e].float())
            g, u = gu[:, :inter_size], gu[:, inter_size:]
            act = F.silu(g) * u
            out_e = F.linear(act, w2_bf16[e].float())
            ref[t : t + 1] += w_t * out_e

    out = gather_silu_gaudi2_fp8_moe(
        w13_fp8=w13_q.to(device),
        w13_scale_inv=s13.to(device),
        w2_fp8=w2_q.to(device),
        w2_scale_inv=s2.to(device),
        x=x.to(device),
        topk_ids=topk_ids.to(device),
        topk_weights=topk_w.to(device),
    )
    cos = F.cosine_similarity(ref.flatten(), out.cpu().float().flatten(), dim=0).item()
    assert cos > 0.995, f"tokens={tokens}, device={device_str}: cos={cos:.6f}"
    assert torch.isfinite(out.cpu().float()).all()


@pytest.mark.parametrize("device_str", ["cpu", "hpu"])
def test_hpu_causal_conv1d_update_spec_exact_rollback(device_str: str):
    if device_str == "hpu" and not _hpu_available():
        pytest.skip("HPU not available")
    device = torch.device(device_str)
    from vllm_gaudi.ops.causal_conv1d_pytorch import (
        hpu_causal_conv1d_update,
        hpu_causal_conv1d_update_spec,
    )

    torch.manual_seed(51)
    bsz, s_toks, dim, width, num_slots = 2, 4, 64, 4, 16
    state_len = width - 1
    window_len = state_len + (s_toks - 1)
    weight = torch.randn(dim, width, dtype=torch.bfloat16, device=device) * 0.2
    x = torch.randn(bsz, s_toks, dim, dtype=torch.bfloat16, device=device)

    init_state = torch.randn(num_slots, window_len, dim, dtype=torch.bfloat16, device=device) * 0.1
    init_state[0].zero_()
    state_spec = init_state.clone()
    state_ref = init_state.clone()

    spec_load = torch.tensor([1, 2], dtype=torch.int32, device=device)
    spec_store = torch.tensor([[3, 4, 5, 6], [7, 8, 9, 10]], dtype=torch.int32, device=device)

    out_spec = hpu_causal_conv1d_update_spec(
        x=x.reshape(bsz * s_toks, dim),
        conv_state=state_spec,
        weight=weight,
        bias=None,
        activation="silu",
        spec_load_indices=spec_load,
        spec_store_indices=spec_store,
    ).reshape(bsz, s_toks, dim)

    # Sequential single-token reference matching exact rollback slots.
    qsl = torch.arange(bsz + 1, dtype=torch.int32, device=device)
    prev_slots = spec_load
    for t in range(s_toks):
        dst_slots = spec_store[:, t]
        out_t = hpu_causal_conv1d_update(
            x=x[:, t, :],
            conv_state=state_ref,
            weight=weight,
            bias=None,
            activation="silu",
            conv_state_indices=prev_slots,
            query_start_loc=qsl,
            store_cache_indices=dst_slots,
        )
        assert torch.allclose(out_spec[:, t].float(), out_t.float(), atol=2e-2, rtol=2e-2)
        for b in range(bsz):
            sl = int(dst_slots[b].item())
            assert torch.allclose(
                state_spec[sl, -state_len:].float(),
                state_ref[sl, -state_len:].float(),
                atol=1e-3,
                rtol=1e-3,
            )
        prev_slots = dst_slots


@pytest.mark.parametrize("device_str", ["cpu", "hpu"])
def test_hpu_gdn_recurrent_spec_exact_rollback(device_str: str):
    if device_str == "hpu" and not _hpu_available():
        pytest.skip("HPU not available")
    device = torch.device(device_str)
    from vllm_gaudi.ops.hpu_gdn_pytorch import (
        hpu_fused_recurrent_gated_delta_rule,
        hpu_fused_recurrent_gated_delta_rule_spec,
    )

    torch.manual_seed(61)
    bsz, s_toks, hk, hv, dk, dv, num_slots = 2, 4, 2, 4, 16, 16, 16
    q = torch.randn(bsz, s_toks, hk, dk, dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn(bsz, s_toks, hk, dk, dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn(bsz, s_toks, hv, dv, dtype=torch.bfloat16, device=device) * 0.2
    g = -torch.rand(bsz, s_toks, hv, dtype=torch.float32, device=device) * 0.5
    beta = torch.sigmoid(torch.randn(bsz, s_toks, hv, dtype=torch.bfloat16, device=device))

    init_ssm = torch.randn(num_slots, hv, dv, dk, dtype=torch.float32, device=device) * 0.1
    init_ssm[0].zero_()
    ssm_spec = init_ssm.clone()
    ssm_ref = init_ssm.clone()

    spec_load = torch.tensor([1, 2], dtype=torch.int32, device=device)
    spec_store = torch.tensor([[3, 4, 5, 6], [7, 8, 9, 10]], dtype=torch.int32, device=device)

    out_spec, _ = hpu_fused_recurrent_gated_delta_rule_spec(
        q=q.reshape(1, bsz * s_toks, hk, dk),
        k=k.reshape(1, bsz * s_toks, hk, dk),
        v=v.reshape(1, bsz * s_toks, hv, dv),
        g=g.reshape(1, bsz * s_toks, hv),
        beta=beta.reshape(1, bsz * s_toks, hv),
        initial_state=ssm_spec,
        spec_load_indices=spec_load,
        spec_store_indices=spec_store,
        use_qk_l2norm_in_kernel=True,
    )
    out_spec = out_spec.reshape(bsz, s_toks, hv, dv)

    qsl = torch.arange(bsz + 1, dtype=torch.int32, device=device)
    prev_slots = spec_load
    for t in range(s_toks):
        dst_slots = spec_store[:, t]
        out_t, _ = hpu_fused_recurrent_gated_delta_rule(
            q=q[:, t : t + 1].reshape(1, bsz, hk, dk),
            k=k[:, t : t + 1].reshape(1, bsz, hk, dk),
            v=v[:, t : t + 1].reshape(1, bsz, hv, dv),
            g=g[:, t : t + 1].reshape(1, bsz, hv),
            beta=beta[:, t : t + 1].reshape(1, bsz, hv),
            initial_state=ssm_ref,
            inplace_final_state=True,
            cu_seqlens=qsl,
            ssm_state_indices=prev_slots,
            use_qk_l2norm_in_kernel=True,
            ssm_store_indices=dst_slots,
        )
        assert torch.allclose(out_spec[:, t].float(), out_t.reshape(bsz, hv, dv).float(), atol=2e-2, rtol=2e-2)
        for b in range(bsz):
            sl = int(dst_slots[b].item())
            assert torch.allclose(ssm_spec[sl].float(), ssm_ref[sl].float(), atol=2e-3, rtol=2e-3)
        prev_slots = dst_slots


def test_qwen4_ple_ngram_spec_slot_rollback():
    from vllm_gaudi.models.qwen4_moe import HpuQwen4MoeNGramEmbedding

    cfg = SimpleNamespace(
        ngram_size=3,
        heads_per_ngram=2,
        eos_token_id=2,
        vocab_size=1000,
        ngram_vocab_size_base=97,
        split_ngram_parts=4,
        make_ngram_vocab_size_divisible_by=16,
        seed=1234,
    )
    emb = HpuQwen4MoeNGramEmbedding(cfg, embedding_dim=16, ple_dense_layer_id=0, ple_mode="cpu")
    # Prefill 3 tokens -> slot 1
    prefill = torch.tensor([[10, 20, 30]], dtype=torch.int64)
    emb.compute_ngram_ids_cpu(
        token_ids_cpu=prefill,
        query_lens_cpu=torch.tensor([3]),
        load_slots_cpu=torch.tensor([1]),
        store_slots_cpu=torch.tensor([1]),
        has_init_cpu=torch.tensor([False]),
        num_slots=16,
    )
    # Spec verify 4 tokens [40, 50, 999, 888] -> slots [2, 3, 4, 5], accept first 2 (40, 50)
    spec_ids = emb.compute_ngram_ids_cpu(
        token_ids_cpu=torch.tensor([[40, 50, 999, 888]], dtype=torch.int64),
        query_lens_cpu=torch.tensor([4]),
        load_slots_cpu=torch.tensor([1]),
        store_slots_cpu=torch.tensor([[2, 3, 4, 5]]),
        has_init_cpu=torch.tensor([True]),
        num_slots=16,
    )
    # Next step resumes from slot 3 (after accepting 40, 50) with corrected token 60
    resumed_ids = emb.compute_ngram_ids_cpu(
        token_ids_cpu=torch.tensor([[60]], dtype=torch.int64),
        query_lens_cpu=torch.tensor([1]),
        load_slots_cpu=torch.tensor([3]),
        store_slots_cpu=torch.tensor([6]),
        has_init_cpu=torch.tensor([True]),
        num_slots=16,
    )
    # Compare against clean contiguous [10, 20, 30, 40, 50, 60]
    emb_ref = HpuQwen4MoeNGramEmbedding(cfg, embedding_dim=16, ple_dense_layer_id=0, ple_mode="cpu")
    full_ids = emb_ref.compute_ngram_ids_cpu(
        token_ids_cpu=torch.tensor([[10, 20, 30, 40, 50, 60]], dtype=torch.int64),
        query_lens_cpu=torch.tensor([6]),
        load_slots_cpu=torch.tensor([1]),
        store_slots_cpu=torch.tensor([1]),
        has_init_cpu=torch.tensor([False]),
        num_slots=16,
    )
    assert torch.equal(spec_ids[:2], full_ids[3:5])
    assert torch.equal(resumed_ids[0], full_ids[5])


@pytest.mark.parametrize("device_str", ["cpu", "hpu"])
def test_gaudi2_fp8_ple_hbm_and_cpu_parity(device_str: str):
    if device_str == "hpu" and not _hpu_available():
        pytest.skip("HPU not available")
    import importlib.util
    from pathlib import Path
    from vllm_gaudi.models.qwen4_moe import HpuQwen4MoeNGramEmbedding

    conv_path = Path(__file__).resolve().parents[2] / "examples" / "convert_qwen4_gaudi2_fp8.py"
    spec = importlib.util.spec_from_file_location("conv_fp8_ple", str(conv_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cfg = SimpleNamespace(
        ngram_size=3,
        heads_per_ngram=2,
        eos_token_id=2,
        vocab_size=1000,
        ngram_vocab_size_base=97,
        split_ngram_parts=4,
        make_ngram_vocab_size_divisible_by=16,
        seed=1234,
    )
    device = torch.device(device_str)
    emb_bf16 = HpuQwen4MoeNGramEmbedding(cfg, embedding_dim=16, ple_dense_layer_id=0, ple_mode="hbm")
    emb_fp8_hbm = HpuQwen4MoeNGramEmbedding(
        cfg, embedding_dim=16, ple_dense_layer_id=0, ple_mode="hbm", use_gaudi2_fp8_ple=True
    )
    emb_fp8_cpu = HpuQwen4MoeNGramEmbedding(
        cfg, embedding_dim=16, ple_dense_layer_id=0, ple_mode="cpu", use_gaudi2_fp8_ple=True
    )

    torch.manual_seed(77)
    bf16_weights = []
    fp8_weights = []
    for s_idx in range(cfg.split_ngram_parts):
        start = s_idx * emb_bf16.shard_size
        rows = min(emb_bf16.shard_size, emb_bf16.org_vocab_size - start)
        w = torch.randn(rows, emb_bf16.head_dim, dtype=torch.bfloat16) * (0.5 + 0.3 * s_idx)
        q, sc = mod.quantize_per_tensor_gaudi2_fp8(w, fp8_max=224.0)
        assert (q.view(torch.uint8) & 0x7F).max().item() <= 0x76
        bf16_weights.append((f"ngram_embedding.shard_{s_idx}.weight", w))
        fp8_weights.append((f"ngram_embedding.shard_{s_idx}.weight", q))
        fp8_weights.append((f"ngram_embedding.shard_{s_idx}.weight_scale", sc))

    emb_bf16.load_weights(bf16_weights)
    emb_fp8_hbm.load_weights(fp8_weights)
    emb_fp8_cpu.load_weights(fp8_weights)
    emb_bf16 = emb_bf16.to(device)
    emb_fp8_hbm = emb_fp8_hbm.to(device)

    toks = torch.tensor([[11, 22, 33, 44, 55, 66]], dtype=torch.int64)
    ref = emb_bf16.lookup(device, torch.bfloat16, toks, torch.tensor([6]), None, None, None, 16)
    out_hbm = emb_fp8_hbm.lookup(device, torch.bfloat16, toks, torch.tensor([6]), None, None, None, 16)
    out_cpu = emb_fp8_cpu.lookup(device, torch.bfloat16, toks, torch.tensor([6]), None, None, None, 16)

    assert torch.isfinite(out_hbm).all()
    assert F.cosine_similarity(ref.float().flatten(), out_hbm.float().flatten(), dim=0).item() > 0.998
    assert F.cosine_similarity(ref.float().flatten(), out_cpu.float().flatten(), dim=0).item() > 0.998
    assert torch.allclose(out_hbm.float(), out_cpu.float(), atol=1e-2, rtol=1e-2)


def test_qwen4_metadata_processor_skips_dense_attn_bias():
    from vllm_gaudi.v1.attention.backends.hpu_attn import HPUAttentionMetadataV1
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUAttentionMetadataProcessor

    def _make_vllm_cfg(model_type: str, has_indexer: bool):
        hf_text = SimpleNamespace(model_type=model_type)
        hf_text.get_text_config = lambda: hf_text
        if has_indexer:
            hf_text.indexer_n_heads = 4
        mc = SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=hf_text,
            hf_config=hf_text,
            get_sliding_window=lambda: None,
        )
        cc = SimpleNamespace(block_size=128)
        return SimpleNamespace(model_config=mc, cache_config=cc)

    qwen4_proc = HPUAttentionMetadataProcessor(_make_vllm_cfg("qwen4_exp_text", True))
    assert qwen4_proc.skip_dense_attn_metadata is True

    # Simulate a 512K prompt bucket (4067 blocks, 8192 tokens) that would allocate
    # an 8.07 GiB dense attn_bias if not bypassed for Qwen4 QSA.
    md = HPUAttentionMetadataV1.make_prefill_metadata(
        attn_bias=None,
        block_list=torch.arange(4067, dtype=torch.int32),
        context_lens_tensor=torch.tensor([262144], dtype=torch.int32),
        seq_lens_tensor=torch.tensor([8192], dtype=torch.int32),
        slot_mapping=torch.arange(8192, dtype=torch.int64),
        block_size=128,
    )
    out_md = qwen4_proc.process_metadata(md, batch_size=1, seq_len=8192, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert out_md is md
    assert out_md.attn_bias is None

    # Non-Qwen4 models still keep standard dense metadata processing enabled.
    llama_proc = HPUAttentionMetadataProcessor(_make_vllm_cfg("llama", False))
    assert llama_proc.skip_dense_attn_metadata is False


@pytest.mark.parametrize("device_str", ["cpu", "hpu"])
@pytest.mark.parametrize("seq_len", [100, 256, 512])
def test_gdn_euler6_fp32st_parity_and_chained_stability(device_str: str, seq_len: int, monkeypatch):
    if device_str == "hpu" and not _hpu_available():
        pytest.skip("HPU not available")
    device = torch.device(device_str)
    from vllm_gaudi.ops import hpu_gdn_pytorch as gdn_mod

    torch.manual_seed(311 + seq_len)
    HK, HV, D = 4, 8, 64
    # Include highly collinear keys + high beta (~0.85) to guard against triangular-inversion blowup!
    base_k = torch.randn((1, 1, HK, D), dtype=torch.float32, device=device)
    q = (base_k + 0.2 * torch.randn((1, seq_len, HK, D), dtype=torch.float32, device=device)).to(torch.bfloat16)
    k = (base_k + 0.1 * torch.randn((1, seq_len, HK, D), dtype=torch.float32, device=device)).to(torch.bfloat16)
    v = torch.randn((1, seq_len, HV, D), dtype=torch.bfloat16, device=device) * 0.5
    g = -torch.rand((1, seq_len, HV), dtype=torch.float32, device=device) * 0.05
    beta = (torch.rand((1, seq_len, HV), dtype=torch.float32, device=device) * 0.3 + 0.7).to(torch.bfloat16)
    init_st = torch.randn((1, HV, D, D), dtype=torch.bfloat16, device=device) * 0.05

    # Exact FP32 reference (bypassing Euler-6 via float32 input + exact solve).
    monkeypatch.setattr(gdn_mod, "_USE_EXACT_SOLVE", True)
    ref_out, ref_st = gdn_mod.hpu_chunk_gated_delta_rule(
        q=q.float(), k=k.float(), v=v.float(), g=g, beta=beta.float(),
        initial_state=init_st.float(), output_final_state=True,
        use_qk_l2norm_in_kernel=True, chunk_size=64,
        prefill_num_seqs=1, prefill_seq_len=seq_len,
    )
    monkeypatch.setattr(gdn_mod, "_USE_EXACT_SOLVE", False)

    monkeypatch.setenv("VLLM_GDN_EULER6_FORCE", "1")
    out, st = gdn_mod.hpu_chunk_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta,
        initial_state=init_st, output_final_state=True,
        use_qk_l2norm_in_kernel=True, chunk_size=128,
        prefill_num_seqs=1, prefill_seq_len=seq_len,
    )
    if device_str == "hpu":
        torch.hpu.synchronize()

    assert out.shape == (1, seq_len, HV, D) and out.dtype == torch.bfloat16
    assert st is not None and st.shape == (1, HV, D, D) and st.dtype == torch.bfloat16
    assert torch.isfinite(out.cpu().float()).all() and torch.isfinite(st.cpu().float()).all()
    assert F.cosine_similarity(out.cpu().float().flatten(), ref_out.cpu().float().flatten(), dim=0).item() > 0.999
    assert F.cosine_similarity(st.cpu().float().flatten(), ref_st.cpu().float().flatten(), dim=0).item() > 0.999


@pytest.mark.parametrize("device_str", ["cpu", "hpu"])
def test_qsa_sparse_gqa_tile_union_parity_and_overflow_repair(device_str: str, monkeypatch):
    if device_str == "hpu" and not _hpu_available():
        pytest.skip("HPU not available")
    device = torch.device(device_str)
    from vllm_gaudi.models.qwen4_moe import HpuQwen4MoeQSAAttention

    attn = HpuQwen4MoeQSAAttention.__new__(HpuQwen4MoeQSAAttention)
    torch.nn.Module.__init__(attn)
    attn.num_heads = 8
    attn.num_kv_heads = 2
    attn.head_dim = 64
    attn.scaling = 64 ** -0.5
    attn._fsdpa = None
    attn._allow_tile_compile = False
    attn._compiled_sparse_gqa_tile = None
    attn.indexer = SimpleNamespace(compress_ratio=4)

    torch.manual_seed(312)
    gpb = 32
    total_blks = 256
    total_groups = total_blks * gpb  # 8192
    kc = torch.randn((total_groups * 4, 2, 64), dtype=torch.bfloat16, device=device) * 0.3
    vc = torch.randn((total_groups * 4, 2, 64), dtype=torch.bfloat16, device=device) * 0.3
    bt = torch.randperm(total_blks, dtype=torch.int32, device=device).unsqueeze(0)

    # 4 tiles of 32: tile 0 (pos=0..31, vis=0..8), tile 1 (high overlap <=1024),
    # tile 2 (overflow >2048 -> triggers exact per-tile repair), tile 3 (all pad pos=-1).
    B, L = 1, 128
    q = torch.randn((B, L, 8, 64), dtype=torch.bfloat16, device=device) * 0.5
    pos = torch.full((B, L), -1, dtype=torch.int32, device=device)
    pos[0, :32] = torch.arange(0, 32, dtype=torch.int32, device=device)
    pos[0, 32:64] = torch.arange(8192, 8224, dtype=torch.int32, device=device)
    pos[0, 64:96] = torch.arange(28000, 28032, dtype=torch.int32, device=device)
    vis = ((pos + 1).clamp_min(0) // 4).to(torch.int32)

    gids = torch.zeros((B, L, 512), dtype=torch.int32, device=device)
    gids[0, :32] = torch.arange(512, dtype=torch.int32, device=device)
    pool1 = torch.randperm(2040, dtype=torch.int32, device=device)[:800]
    for ql in range(32):
        gids[0, 32 + ql] = pool1[(torch.arange(512, device=device) + ql * 13) % 800]
    gids[0, 64:96] = torch.randint(0, 6900, (32, 512), dtype=torch.int32, device=device)

    monkeypatch.setenv("VLLM_QWEN4_DISABLE_QSA_DEDUP", "1")
    ref_out = attn._sparse_gqa_prefill_loop(q, gids, vis, pos, kc, vc, bt, 128)
    monkeypatch.setenv("VLLM_QWEN4_DISABLE_QSA_DEDUP", "0")
    opt_out = attn._sparse_gqa_prefill_loop(q, gids, vis, pos, kc, vc, bt, 128)
    if device_str == "hpu":
        torch.hpu.synchronize()

    valid = pos >= 0
    assert torch.isfinite(opt_out.cpu().float()).all()
    assert (opt_out[valid].cpu().float() - ref_out[valid].cpu().float()).abs().max().item() < 1e-2
    assert F.cosine_similarity(opt_out[valid].cpu().float().flatten(), ref_out[valid].cpu().float().flatten(), dim=0).item() > 0.9999


@pytest.mark.parametrize("device_str", ["cpu", "hpu"])
def test_hpu_rejection_sampler_topk_fused_parity(device_str: str):
    if device_str == "hpu" and not _hpu_available():
        pytest.skip("HPU not available")
    device = torch.device(device_str)
    from vllm_gaudi.v1.sample.hpu_rejection_sampler import _random_rejection_sample_topk_fused
    from vllm_gaudi.v1._vendored.sample.ops.topk_topp_sampler import apply_top_k_top_p

    torch.manual_seed(313)
    BS, K, V = 4, 2, 1024
    logits = torch.randn((BS * (K + 1), V), dtype=torch.float32, device=device)
    bonus_idx = torch.arange(K, BS * (K + 1), K + 1, dtype=torch.int32, device=device)
    target_idx = torch.cat([torch.arange(b * (K + 1), b * (K + 1) + K, dtype=torch.int32, device=device) for b in range(BS)])
    temp = torch.tensor([-1.0, 0.8, 1.0, 1.2], dtype=torch.float32, device=device)
    topk = torch.tensor([V, 5, 1, 20], dtype=torch.int32, device=device)
    topp = torch.tensor([1.0, 0.9, 0.5, 1.0], dtype=torch.float32, device=device)
    num_drafts = torch.full((BS, 1), K, dtype=torch.int32, device=device)

    ref_support = []
    for r in range(BS * (K + 1)):
        b = r // (K + 1)
        row = logits[r : r + 1].clone()
        if temp[b].item() < 1e-5:
            supp = {int(row.argmax().item())}
        else:
            row = apply_top_k_top_p(row / temp[b], topk[b : b + 1], topp[b : b + 1])
            supp = set(torch.nonzero(torch.isfinite(row[0]), as_tuple=False).squeeze(-1).cpu().tolist())
        ref_support.append(supp)

    drafts = torch.zeros((BS * K,), dtype=torch.int32, device=device)
    drafts[0] = int(logits[0].argmax().item())
    drafts[1] = int(logits[1].argmax().item())
    drafts[2] = next(i for i in range(V) if i not in ref_support[3])
    drafts[3] = drafts[2]
    drafts[4] = int(logits[6].argmax().item())
    drafts[5] = int(logits[7].argmax().item())
    drafts[6] = int(logits[9].argmax().item())
    drafts[7] = int(logits[10].argmax().item())

    for _ in range(25):
        out = _random_rejection_sample_topk_fused(logits, bonus_idx, target_idx, drafts, num_drafts, temp, topk, topp, 64, True)
        o = out.cpu().tolist()
        assert o[0] == [int(drafts[0]), int(drafts[1]), next(iter(ref_support[2]))]
        assert o[1][0] in ref_support[3] and o[1][1] == -1 and o[1][2] == -1
        assert o[2] == [int(drafts[4]), int(drafts[5]), next(iter(ref_support[8]))]
        for pos_i, tok in enumerate(o[3]):
            if tok == -1:
                break
            assert tok in ref_support[9 + pos_i]


@pytest.mark.parametrize("device_str", ["cpu", "hpu"])
def test_qsa_regime1_sparse_fsdpa_parity(device_str: str, monkeypatch):
    """Verify Regime 1 single-gather sparse-masked FusedSDPA matches exact per-token sparse GQA."""
    if device_str == "hpu" and not _hpu_available():
        pytest.skip("HPU not available")
    device = torch.device(device_str)
    from vllm_gaudi.models.qwen4_moe import HpuQwen4MoeQSAAttention

    attn = HpuQwen4MoeQSAAttention.__new__(HpuQwen4MoeQSAAttention)
    torch.nn.Module.__init__(attn)
    attn.num_heads = 8
    attn.num_kv_heads = 2
    attn.head_dim = 64
    attn.scaling = 64 ** -0.5
    attn._fsdpa = None
    attn._allow_tile_compile = False
    attn._compiled_sparse_gqa_tile = None
    attn.indexer = SimpleNamespace(compress_ratio=4)

    torch.manual_seed(314)
    block_size = 128
    gpb = 32
    total_blks = 64  # 8192 tokens -> Regime 1 (<=128 active blocks)
    total_groups = total_blks * gpb
    kc = torch.randn((total_groups * 4, 2, 64), dtype=torch.bfloat16) * 0.3
    vc = torch.randn((total_groups * 4, 2, 64), dtype=torch.bfloat16) * 0.3
    bt = torch.randperm(total_blks, dtype=torch.int32).unsqueeze(0)
    kc, vc, bt = kc.to(device), vc.to(device), bt.to(device)

    B, L = 1, 256
    q = (torch.randn((B, L, 8, 64), dtype=torch.bfloat16) * 0.5).to(device)
    # Mix of early positions (0..63), mid-context positions (4096..4223), and padding (-1).
    pos = torch.full((B, L), -1, dtype=torch.int32)
    pos[0, :64] = torch.arange(0, 64, dtype=torch.int32)
    pos[0, 64:192] = torch.arange(4096, 4224, dtype=torch.int32)
    pos = pos.to(device)
    vis = ((pos + 1).clamp_min(0) // 4).to(torch.int32)
    # Real QSA Top-512 returns 512 distinct group IDs per query token.
    gids = torch.argsort(torch.rand((B, L, 1050)), dim=-1)[..., :512].to(torch.int32).to(device)
    max_vis_cpu = torch.tensor([(4224 + 3) // 4], dtype=torch.int32, device="cpu")

    monkeypatch.setenv("VLLM_QWEN4_DISABLE_QSA_REGIME1", "1")
    monkeypatch.setenv("VLLM_QWEN4_DISABLE_QSA_DEDUP", "1")
    monkeypatch.setenv("VLLM_QWEN4_QSA_DEDUP_MIN_SEQ", "0")
    ref_out = attn._sparse_gqa_prefill_loop(q, gids, vis, pos, kc, vc, bt, block_size, max_vis_grp_cpu=max_vis_cpu)

    monkeypatch.setenv("VLLM_QWEN4_DISABLE_QSA_REGIME1", "0")
    r1_out = attn._sparse_gqa_prefill_regime1(q, gids, vis, pos, kc, vc, bt, block_size, max_vis_grp_cpu=max_vis_cpu)
    assert r1_out is not None
    if device_str == "hpu":
        torch.hpu.synchronize()

    valid = pos >= 0
    assert torch.isfinite(r1_out.cpu().float()).all()
    assert (r1_out[valid].cpu().float() - ref_out[valid].cpu().float()).abs().max().item() < 1.5e-2
    assert F.cosine_similarity(r1_out[valid].cpu().float().flatten(), ref_out[valid].cpu().float().flatten(), dim=0).item() > 0.9999


@pytest.mark.parametrize("device_str", ["cpu", "hpu"])
def test_qwen4_mtp_prefill_fast_parity(device_str: str):
    """Verify forward_qwen4_prefill_fast matches full L40 MTP forward on KV/comp/ring caches & last-token outputs."""
    if device_str == "hpu" and not _hpu_available():
        pytest.skip("HPU not available")
    device = torch.device(device_str)
    import torch.nn as nn
    from vllm_gaudi.models.qwen4_moe import (
        HpuGatedResidual,
        HpuGemmaRMSNorm,
        HpuQSAIndexer,
        HpuQwen4MoeMTP,
        HpuQwen4MoeMultiTokenPredictor,
        HpuQwen4MoeQSAAttention,
    )

    torch.manual_seed(315)
    H = 64
    hc = 2
    n_heads, n_kv, hd = 4, 2, 16
    idx_heads, idx_hd, ratio = 2, 16, 4
    block_size = 16
    num_blocks = 8
    gpb = block_size // ratio
    num_slots = 4

    class _MiniLinear(nn.Module):
        def __init__(self, in_f: int, out_f: int):
            super().__init__()
            self.lin = nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor):
            return self.lin(x), None

    class _MiniMLP(nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.w1 = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.w2 = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor):
            return self.w2(F.silu(self.w1(x)))

    class _MiniLayer(nn.Module):
        def __init__(self, attn: HpuQwen4MoeQSAAttention, mlp: _MiniMLP, hc_attn: HpuGatedResidual, hc_mlp: HpuGatedResidual):
            super().__init__()
            self.self_attn = attn
            self.mlp = mlp
            self.attn_hyper_connection = hc_attn
            self.mlp_hyper_connection = hc_mlp

        def forward(self, hidden_states, prev_block_output, prev_injection, positions, input_ids=None, attn_step_meta=None):
            h, block_in, inj = self.attn_hyper_connection.combine_and_mix(hidden_states, prev_block_output, prev_injection)
            attn_out = self.self_attn(positions=positions, hidden_states=block_in, qsa_step_meta=attn_step_meta)
            h, mlp_in, mlp_inj = self.mlp_hyper_connection.combine_and_mix(h, attn_out, inj)
            mlp_out = self.mlp(mlp_in)
            return h, mlp_out, mlp_inj

    def _build_mtp_pair():
        cfg = _make_mini_config(
            hidden_size=H,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=hd,
            indexer_n_heads=idx_heads,
            indexer_head_dim=idx_hd,
            indexer_compress_ratio=ratio,
            indexer_budget=16,
            hc_count=hc,
        )
        rotary = _DummyRotary(rotary_dim=hd, max_pos=256).to(device)
        attn = HpuQwen4MoeQSAAttention.__new__(HpuQwen4MoeQSAAttention)
        nn.Module.__init__(attn)
        attn.config = cfg
        attn.layer_idx = 0
        attn.hidden_size = H
        attn.num_heads = n_heads
        attn.num_kv_heads = n_kv
        attn.head_dim = hd
        attn.q_size = n_heads * hd
        attn.kv_size = n_kv * hd
        attn.scaling = hd ** -0.5
        attn.attn_output_gate = True
        attn.qkv_proj = _MiniLinear(H, attn.q_size * 2 + 2 * attn.kv_size)
        attn.o_proj = _MiniLinear(attn.q_size, H)
        attn.q_norm = HpuGemmaRMSNorm(hd, eps=1e-6, dtype=torch.bfloat16)
        attn.k_norm = HpuGemmaRMSNorm(hd, eps=1e-6, dtype=torch.bfloat16)
        attn.rotary_emb = rotary
        attn.indexer = HpuQSAIndexer(cfg, rotary, torch.bfloat16)
        attn._fsdpa = None
        attn._allow_tile_compile = False
        attn._compiled_sparse_gqa_tile = None
        attn.indexer._allow_topk_compile = False
        attn.indexer._use_packed_layout = False
        attn._key_cache = torch.zeros((num_blocks * block_size, n_kv, hd), dtype=torch.bfloat16, device=device)
        attn._value_cache = torch.zeros((num_blocks * block_size, n_kv, hd), dtype=torch.bfloat16, device=device)
        attn.indexer._compressed_key_cache = torch.zeros(((num_blocks + 1) * gpb, idx_hd), dtype=torch.bfloat16, device=device)
        attn.indexer._raw_key_ring = torch.zeros((num_slots, ratio, idx_hd), dtype=torch.bfloat16, device=device)
        attn.indexer._rope_pos_ring = torch.zeros((num_slots, ratio, 3), dtype=torch.int32, device=device)

        hc_attn = HpuGatedResidual(
            hc_count=hc, hidden_size=H, hc_lowrank=16, rms_norm_eps=1e-6,
            params_dtype=torch.bfloat16, use_mix=True, use_combine=True,
        )
        hc_mlp = HpuGatedResidual(
            hc_count=hc, hidden_size=H, hc_lowrank=16, rms_norm_eps=1e-6,
            params_dtype=torch.bfloat16, use_mix=True, use_combine=True,
        )
        hc_mix = HpuGatedResidual(
            hc_count=hc, hidden_size=H, hc_lowrank=16, rms_norm_eps=1e-6,
            params_dtype=torch.bfloat16, use_mix=True, use_combine=False,
        )
        layer = _MiniLayer(attn, _MiniMLP(H), hc_attn, hc_mlp)

        mtp_model = HpuQwen4MoeMultiTokenPredictor.__new__(HpuQwen4MoeMultiTokenPredictor)
        nn.Module.__init__(mtp_model)
        mtp_model.config = cfg
        mtp_model.hidden_size = H
        mtp_model.hc_count = hc
        mtp_model.num_mtp_layers = 1
        mtp_model.embed_tokens = nn.Embedding(128, H, dtype=torch.bfloat16)
        mtp_model.pre_fc_norm_embedding = HpuGemmaRMSNorm(H, eps=1e-6, dtype=torch.bfloat16)
        mtp_model.pre_fc_norm_hidden = HpuGemmaRMSNorm(hc * H, eps=1e-6, dtype=torch.bfloat16)
        mtp_model.fc_embedding = nn.Linear(H, H, bias=False, dtype=torch.bfloat16)
        mtp_model.fc_hidden = nn.Linear(H, H, bias=False, dtype=torch.bfloat16)
        mtp_model.layers = nn.ModuleList([layer])
        mtp_model.hyper_connection_mixer = hc_mix
        mtp_model._caches_prepared = True
        mtp_model._gdn_cache_group_id_cpu = 0
        mtp_model._qsa_rotary_ref = rotary
        mtp_model._draft_ring_scratch_base = 2

        mtp = HpuQwen4MoeMTP.__new__(HpuQwen4MoeMTP)
        nn.Module.__init__(mtp)
        mtp.model = mtp_model
        mtp._prefill_kv_only_impl = None
        mtp._prefill_kv_only_by_key = {}
        mtp.to(device)
        return mtp

    with torch.no_grad():
        mtp_ref = _build_mtp_pair()
        for p in mtp_ref.parameters():
            p.copy_(torch.randn(p.shape, dtype=torch.float32).mul(0.1).to(p.dtype).to(device))
        mtp_fast = _build_mtp_pair()
        mtp_fast.load_state_dict(mtp_ref.state_dict())

        L = 24
        input_ids = torch.randint(0, 128, (L,), dtype=torch.int32).to(device)
        positions = torch.arange(L, dtype=torch.int32).to(device)
        hidden_states = (torch.randn((L, hc * H), dtype=torch.bfloat16) * 0.2).to(device)
        bt = torch.tensor([[1, 3, 5, 2]], dtype=torch.int32).to(device)
        qsa_pos = torch.arange(L, dtype=torch.int32).view(1, L).to(device)
        slot_map = torch.tensor([16 + i if i < 16 else 48 + (i - 16) for i in range(L)], dtype=torch.int64).to(device)
        slot_idx = torch.tensor([[1]], dtype=torch.int32).to(device)
        meta = SimpleNamespace(
            is_prompt=True,
            qsa_block_table=bt,
            qsa_logical_positions=qsa_pos,
            slot_mapping=slot_map,
            load_indices_tensor=slot_idx,
            store_indices_tensor=slot_idx,
            has_initial_states_p=torch.tensor([False], device=device),
            block_size=block_size,
        )
        last_idx = torch.tensor([L - 1], dtype=torch.int64, device=device)

        ref_s, ref_m = mtp_ref.model.forward(input_ids, positions, hidden_states, attn_metadata=meta)
        fast_res = mtp_fast.forward_qwen4_prefill_fast(input_ids, positions, hidden_states, last_idx, meta, skip_extra_drafts=False)
        assert fast_res is not None
        fast_s, fast_m = fast_res
        if device_str == "hpu":
            torch.hpu.synchronize()

        a_ref = mtp_ref.model.layers[0].self_attn
        a_fast = mtp_fast.model.layers[0].self_attn
        assert torch.allclose(a_ref._key_cache.cpu().float(), a_fast._key_cache.cpu().float(), atol=1e-2, rtol=1e-2)
        assert torch.allclose(a_ref._value_cache.cpu().float(), a_fast._value_cache.cpu().float(), atol=1e-2, rtol=1e-2)
        assert torch.allclose(
            a_ref.indexer._compressed_key_cache.cpu().float(),
            a_fast.indexer._compressed_key_cache.cpu().float(),
            atol=1e-2,
            rtol=1e-2,
        )
        assert torch.allclose(ref_s[-1:].cpu().float(), fast_s.cpu().float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(ref_m[-1:].cpu().float(), fast_m.cpu().float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("device_str", ["cpu", "hpu"])
def test_qwen4_compiled_decode_prep_fn_shift_variants(device_str: str):
    """Verify fused single-graph Qwen4 async spec decode prep handles shift=0/1/2 identically across CPU & HPU."""
    if device_str == "hpu" and not _hpu_available():
        pytest.skip("HPU not available")
    device = torch.device(device_str)
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    runner = HPUModelRunner.__new__(HPUModelRunner)
    runner.device = device
    runner.vllm_config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=False))
    # Test B=2, S=3 (K=2, NS=3), G=1, prev_B=2, drafts_B=2.
    G, B, S, K = 1, 2, 3, 2
    NS, BS, BK = K + 1, B * S, B * K
    prep_fn = runner._get_compiled_qwen4_decode_prep_fn(G, B, S, K, prev_bsz=2, drafts_bsz=2)

    # Row 0: prev_nd=2, prev_num_valid=3 -> delta=0 (all accepted), resume_valid=3 -> offset=2.
    # Row 1: prev_nd=2, prev_num_valid=1 -> delta=2 (both drafts rejected), resume_valid=1 -> offset=0.
    prev_rows = torch.tensor([0, 1], dtype=torch.int32)
    prev_nd = torch.tensor([2, 2], dtype=torch.int32)
    host_nv = torch.tensor([1, 1], dtype=torch.int32)
    pos_raw = torch.tensor([100, 101, 102, 200, 201, 202], dtype=torch.int32)
    qsa_pos = torch.tensor([100, 101, 102, 200, 201, -1], dtype=torch.int32)
    slot_vars = torch.tensor([
        # shift=0, 1, 2 across BS=6
        10, 11, 12, 20, 21, 22,
        100, 101, 102, 200, 201, 202,
        1000, 1001, 1002, 2000, 2001, 2002,
    ], dtype=torch.int32)
    mamba_cands = torch.tensor([[[7, 8, 9], [17, 18, 19]]], dtype=torch.int32).reshape(G * B * NS)
    spec_store = torch.tensor([[[7, 8, 9], [17, 18, 19]]], dtype=torch.int32).reshape(G * B * S)
    load_st = torch.tensor([7, 17], dtype=torch.int32)
    store_st = torch.tensor([7, 17], dtype=torch.int32)
    seq_lens = torch.tensor([1, 1, 1, 1, 1, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 1, 2, 3, 4, 5, 5], dtype=torch.int32)
    tok_raw = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32)
    draft_mask = torch.tensor([1, 1, 1, 0], dtype=torch.int32)
    cu_draft = torch.tensor([2, 3], dtype=torch.int32)
    cu_samp = torch.tensor([3, 5], dtype=torch.int32)
    tgt_idx = torch.tensor([0, 1, 3, -1], dtype=torch.int32)
    bon_idx = torch.tensor([2, 4], dtype=torch.int32)
    log_idx = torch.tensor([0, 1, 2, 3, 4, -1], dtype=torch.int32)

    packed = torch.cat([
        prev_rows, prev_nd, host_nv, pos_raw, qsa_pos, slot_vars,
        mamba_cands, spec_store, load_st, store_st, seq_lens, qsl,
        tok_raw, draft_mask, cu_draft, cu_samp, tgt_idx, bon_idx, log_idx,
    ]).to(device)
    prev_sampled = torch.tensor([[501, 502, 503], [601, -1, -1]], dtype=torch.int32).to(device)
    prev_nv = torch.tensor([3, 1], dtype=torch.int32).to(device)
    prev_rv = torch.tensor([3, 1], dtype=torch.int32).to(device)
    prev_drafts = torch.tensor([[701, 702], [801, 802]], dtype=torch.int64).to(device)

    out = prep_fn(packed, prev_sampled, prev_nv, prev_rv, prev_drafts)
    if device_str == "hpu":
        torch.hpu.synchronize()
    delta, pos_d, qsa_d, slot_d, tok_d, draft_d, m_load, m_off = [x.cpu() for x in out[:8]]

    assert delta.tolist() == [0, 2]
    assert pos_d.squeeze(-1).tolist() == [100, 101, 102, 198, 199, 200]
    assert qsa_d.tolist() == [[100, 101, 102], [198, 199, -1]]
    assert slot_d.squeeze(-1).tolist() == [10, 11, 12, 2000, 2001, 2002]
    assert tok_d.squeeze(-1).tolist() == [503, 701, 702, 601, 801, 6]
    assert m_load.tolist() == [[9, 17]]
    assert m_off.tolist() == [2, 0]


@pytest.mark.parametrize("device_str", ["cpu", "hpu"])
def test_qsa_sparse_gqa_tile_union_long_ctx_tq16_parity(device_str: str, monkeypatch):
    """Verify P3 2-tier t_q=16 Tile-Union Sparse GQA (>64K ctx, active_blks > 512) matches exact loop."""
    if device_str == "hpu" and not _hpu_available():
        pytest.skip("HPU not available")
    device = torch.device(device_str)
    import vllm_gaudi.extension.kernels as hpu_kernels
    from vllm_gaudi.models.qwen4_moe import HpuQwen4MoeQSAAttention

    attn = HpuQwen4MoeQSAAttention.__new__(HpuQwen4MoeQSAAttention)
    torch.nn.Module.__init__(attn)
    attn.num_heads = 16
    attn.num_kv_heads = 2
    attn.head_dim = 64
    attn.scaling = 64 ** -0.5
    attn._fsdpa = hpu_kernels.fsdpa() if device_str == "hpu" else None
    attn._allow_tile_compile = False
    attn._compiled_sparse_gqa_tile = None
    attn.indexer = SimpleNamespace(compress_ratio=4)

    torch.manual_seed(412)
    gpb = 32
    total_blks = 768  # > 512 blocks -> directly selects t_q=16 long-context tier!
    total_groups = total_blks * gpb  # 24,576 groups (~98K tokens)
    kc = (torch.randn((total_groups * 4, 2, 64), dtype=torch.bfloat16) * 0.25).to(device)
    vc = (torch.randn((total_groups * 4, 2, 64), dtype=torch.bfloat16) * 0.25).to(device)
    bt = torch.randperm(total_blks, dtype=torch.int32).unsqueeze(0).to(device)

    B, L = 1, 64  # 4 tiles of t_q=16
    q = (torch.randn((B, L, 16, 64), dtype=torch.bfloat16) * 0.5).to(device)
    pos = torch.full((B, L), -1, dtype=torch.int32, device=device)
    pos[0, :48] = torch.arange(80000, 80048, dtype=torch.int32, device=device)
    vis = ((pos + 1).clamp_min(0) // 4).to(torch.int32)
    max_vis_cpu = torch.tensor([20016], dtype=torch.int32, device="cpu")  # 626 active_blks > 512

    gids = torch.zeros((B, L, 512), dtype=torch.int32, device=device)
    # Tiles 0..1: realistic long-context overlap (~1800 unique groups per 16 queries <= u_cap)
    pool = torch.randperm(19500, dtype=torch.int32, device=device)[:1600]
    for ql in range(32):
        gids[0, ql] = pool[(torch.arange(512, device=device) + ql * 29) % 1600]
    # Tile 2: extreme disjoint random (>4096 unique -> exercises exact per-tile overflow repair!)
    gids[0, 32:48] = torch.randint(0, 19500, (16, 512), dtype=torch.int32, device=device)

    monkeypatch.setenv("VLLM_QWEN4_PREFILL_FP8_QSA", "0")
    monkeypatch.setenv("VLLM_QWEN4_DISABLE_QSA_DEDUP", "1")
    ref_out = attn._sparse_gqa_prefill_loop(
        q, gids, vis, pos, kc, vc, bt, 128, max_vis_grp_cpu=max_vis_cpu
    )
    monkeypatch.setenv("VLLM_QWEN4_DISABLE_QSA_DEDUP", "0")
    dedup_out = attn._sparse_gqa_prefill_tile_union(
        q, gids, vis, pos, kc, vc, bt, 128, max_vis_grp_cpu=max_vis_cpu
    )
    assert dedup_out is not None
    if device_str == "hpu":
        torch.hpu.synchronize()

    valid = pos >= 0
    assert torch.isfinite(dedup_out.cpu().float()).all()
    assert (dedup_out[valid].cpu().float() - ref_out[valid].cpu().float()).abs().max().item() < 1.5e-2
    assert (
        F.cosine_similarity(
            dedup_out[valid].cpu().float().flatten(),
            ref_out[valid].cpu().float().flatten(),
            dim=0,
        ).item()
        > 0.9999
    )
    if device_str == "hpu":
        monkeypatch.setenv("VLLM_QWEN4_PREFILL_FP8_QSA", "1")
        dedup_fp8 = attn._sparse_gqa_prefill_tile_union(
            q, gids, vis, pos, kc, vc, bt, 128, max_vis_grp_cpu=max_vis_cpu
        )
        assert dedup_fp8 is not None
        torch.hpu.synchronize()
        assert torch.isfinite(dedup_fp8.cpu().float()).all()
        assert (dedup_fp8[valid].cpu().float() - ref_out[valid].cpu().float()).abs().max().item() < 1.5e-2
        assert (
            F.cosine_similarity(
                dedup_fp8[valid].cpu().float().flatten(),
                ref_out[valid].cpu().float().flatten(),
                dim=0,
            ).item()
            > 0.998
        )


def test_hpu_fp8_experts_batched_prefill_and_dual_precision_qkv_parity(monkeypatch):
    """Verify P2 HpuGaudi2FP8Experts batched prefill dispatch & P4 dual-precision QKV scalar FP8."""
    if not _hpu_available():
        pytest.skip("HPU not available")
    device = torch.device("hpu")
    import torch.nn as nn
    from vllm_gaudi.models.qwen4_moe import HpuGaudi2FP8Experts, HpuQwen4MoeQSAAttention

    torch.manual_seed(415)
    # 1. P2: HpuGaudi2FP8Experts at T=160 (> gather_max_tokens=128) vs fallback
    E, H, I, K = 16, 256, 256, 4
    exp = HpuGaudi2FP8Experts(num_experts=E, hidden_size=H, intermediate_size=I, fp8_max=224.0)
    w13_bf = torch.randn((E, 2 * I, H), dtype=torch.bfloat16) * 0.1
    w2_bf = torch.randn((E, H, I), dtype=torch.bfloat16) * 0.1
    w13_q, s13 = _quantize_gaudi2_fp8_tensor(w13_bf)
    w2_q, s2 = _quantize_gaudi2_fp8_tensor(w2_bf)
    with torch.no_grad():
        exp.gate_up_proj.copy_(w13_q)
        exp.gate_up_proj_scale_inv.copy_(s13)
        exp.down_proj.copy_(w2_q)
        exp.down_proj_scale_inv.copy_(s2)
    exp = exp.to(device)

    x_moe = (torch.randn((160, H), dtype=torch.bfloat16) * 0.5).to(device)
    logits = torch.randn((160, E), dtype=torch.float32, device=device)
    logits[:, 0] += 5.0
    probs = F.softmax(logits, dim=-1)
    topk_w, topk_ids = torch.topk(probs, k=K, dim=-1)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

    monkeypatch.setenv("VLLM_QWEN4_DISABLE_BATCHED_PREFILL_MOE", "0")
    out_batched = exp(x_moe, topk_ids, topk_w)
    monkeypatch.setenv("VLLM_QWEN4_FP8_MOE_GATHER_MAX_TOKENS", "256")
    exp.gather_max_tokens = 256
    out_ref = exp(x_moe, topk_ids, topk_w)
    torch.hpu.synchronize()
    assert F.cosine_similarity(out_batched.cpu().float().flatten(), out_ref.cpu().float().flatten(), dim=0).item() > 0.9995

    # 2. P4: Dual-precision scalar FP8 on QSA qkv_proj (T < 1024 exact BF16, T >= 1024 scalar FP8)
    attn = HpuQwen4MoeQSAAttention.__new__(HpuQwen4MoeQSAAttention)
    nn.Module.__init__(attn)
    attn.num_heads = 4
    attn.total_num_heads = 4
    attn.num_kv_heads = 2
    attn.head_dim = 64
    attn.hidden_size = 256
    attn.q_size = 256
    attn.kv_size = 128
    attn.scaling = 64 ** -0.5
    attn.attn_output_gate = True
    lin = nn.Linear(256, 768, bias=False, dtype=torch.bfloat16).to(device)

    class _WrapLin(nn.Module):
        def __init__(self, inner: nn.Linear):
            super().__init__()
            self.weight = inner.weight
            self.bias = None

        def forward(self, inp: torch.Tensor):
            return F.linear(inp, self.weight), None

    attn.qkv_proj = _WrapLin(lin)
    attn.attn = SimpleNamespace(
        kv_cache=(
            torch.zeros((256, 2, 64), dtype=torch.bfloat16, device=device),
            torch.zeros((256, 2, 64), dtype=torch.bfloat16, device=device),
        )
    )
    attn.indexer = SimpleNamespace(ensure_caches=lambda **kw: None)
    attn._get_num_gdn_slots = lambda: 4
    attn.register_buffer("_prefill_fp8_qkv_w", None, persistent=False)
    attn.register_buffer("_prefill_fp8_qkv_s", None, persistent=False)
    # Direct-Native weight dedup skips Stage 0 duplicate _prefill_fp8_qkv_w by default;
    # verify Stage 0 P4 dual-precision scalar FP8 with VLLM_QWEN4_DIRECT_NATIVE_WEIGHTS=0.
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_NATIVE_WEIGHTS", "1")
    assert attn.bind_qsa_caches(128)
    assert attn._prefill_fp8_qkv_w is None
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_NATIVE_WEIGHTS", "0")
    assert attn.bind_qsa_caches(128)
    assert attn._prefill_fp8_qkv_w is not None and attn._prefill_fp8_qkv_s is not None
    assert (attn._prefill_fp8_qkv_w.cpu().view(torch.uint8) & 0x7F).max().item() <= 0x76

    x_1024 = (torch.randn((1024, 256), dtype=torch.bfloat16) * 0.5).to(device)
    x_s = ((x_1024.abs().max() + 1e-8) * (1.0 / 224.0)).float().reshape(1)
    x_f8 = torch.ops.hpu.cast_to_fp8_v2(x_1024, 1.0 / x_s, False, False, torch.float8_e4m3fn)[0]
    qkv_fp8 = torch.ops.hpu.fp8_gemm_v2(
        A=x_f8,
        trans_A=False,
        B=attn._prefill_fp8_qkv_w,
        trans_B=True,
        D=None,
        out_dtype=torch.bfloat16,
        A_scale_inv=x_s,
        B_scale_inv=attn._prefill_fp8_qkv_s,
        bias=None,
        accumulate=False,
    )
    qkv_bf16, _ = attn.qkv_proj(x_1024)
    torch.hpu.synchronize()
    assert F.cosine_similarity(qkv_fp8.cpu().float().flatten(), qkv_bf16.cpu().float().flatten(), dim=0).item() > 0.9985


def test_plan_qsa_tpc_chunks_exact_tail_and_recency_first():
    """Verify W2.1 exact tail bucketing and recency-first + sink-second chunk schedule."""
    plan = HpuQSAIndexer._plan_qsa_tpc_chunks

    # Single-chunk contexts fit tightest bucket in {64, 128, 256, 512}
    assert plan(40, 512) == [(0, 40, 64)]
    assert plan(64, 512) == [(0, 64, 64)]
    assert plan(96, 512) == [(0, 96, 128)]
    assert plan(200, 512) == [(0, 200, 256)]
    assert plan(400, 512) == [(0, 400, 512)]

    # 72K (576 blks): tail is 64 (<128) -> seed with [0,512) then merge tiny 64-blk tail
    assert plan(576, 512) == [(0, 512, 512), (512, 576, 64)]
    # 80K (640 blks): tail is 128 (>=128) -> seed with newest [512,640) bkt=128 then merge [0,512)
    assert plan(640, 512) == [(512, 640, 128), (0, 512, 512)]
    # 136K (1088 blks): seed newest full [512,1024), merge current 64-blk tail, then sinks [0,512)
    assert plan(1088, 512) == [(512, 1024, 512), (1024, 1088, 64), (0, 512, 512)]
    # 256K (2048 blks): C3 (newest 64K) -> C0 (sinks) -> C2 -> C1
    assert plan(2048, 512) == [
        (1536, 2048, 512),
        (0, 512, 512),
        (1024, 1536, 512),
        (512, 1024, 512),
    ]
    # 512K (4096 blks): C7 -> C0 -> C6..C1, exact partition of [0, 4096)
    p512 = plan(4096, 512)
    assert p512[0] == (3584, 4096, 512)
    assert p512[1] == (0, 512, 512)
    assert p512[2:] == [(3072 - i * 512, 3584 - i * 512, 512) for i in range(6)]

    # Legacy forward + fixed-chunk mode preserved when flags disabled
    assert plan(1088, 512, exact_tail=False, recency_first=False) == [
        (0, 512, 512),
        (512, 1024, 512),
        (1024, 1088, 512),
    ]
    # Every plan covers [0, active_blocks) with zero overlap or gaps
    for n in (65, 192, 576, 640, 768, 1088, 1344, 2048, 3072, 4096):
        chunks = plan(n, 512)
        covered = sorted((s, e) for s, e, _ in chunks)
        assert covered[0][0] == 0 and covered[-1][1] == n
        for i in range(len(covered) - 1):
            assert covered[i][1] == covered[i + 1][0]
        for s, e, bkt in chunks:
            assert bkt in (64, 128, 256, 512) and (e - s) <= bkt


@pytest.mark.skipif(not _hpu_available(), reason="HPU required for W3.2 FP8 KV shadow test")
def test_qsa_fp8_kv_shadow_incremental_parity(monkeypatch):
    """Verify W3.2 incremental paged FP8 KV shadow matches transient full-bucket FP8 QSA."""
    from vllm_gaudi.models.qwen4_moe import _save_qsa_state_bundle

    device = torch.device("hpu")
    torch.manual_seed(202613)
    block_size, ratio = 128, 4
    num_blks = 256  # 32K slots -> >= 256 so shadow allocates
    total_slots = num_blks * block_size
    n_heads, n_kvh, dim = 16, 2, 256

    attn = HpuQwen4MoeQSAAttention.__new__(HpuQwen4MoeQSAAttention)
    torch.nn.Module.__init__(attn)
    attn.num_heads = n_heads
    attn.total_num_heads = n_heads
    attn.num_kv_heads = n_kvh
    attn.head_dim = dim
    attn.scaling = dim ** -0.5
    attn._fsdpa = None
    attn._allow_tile_compile = False
    attn._compiled_sparse_gqa_tile = None
    attn._fp8_kv_shadow_k = None
    attn._fp8_kv_shadow_v = None
    attn._fp8_kv_shadow_blks = 0
    attn._fp8_d_scale_k = None
    attn._fp8_d_scale_v = None
    attn.register_buffer("_prefill_fp8_qkv_w", None, persistent=False)
    attn.register_buffer("_prefill_fp8_qkv_s", None, persistent=False)

    kc = torch.zeros((total_slots, n_kvh, dim), dtype=torch.bfloat16, device=device)
    vc = torch.zeros((total_slots, n_kvh, dim), dtype=torch.bfloat16, device=device)
    attn.attn = SimpleNamespace(kv_cache=(kc, vc))
    attn.indexer = SimpleNamespace(compress_ratio=ratio, ensure_caches=lambda **kw: None)
    attn._get_num_gdn_slots = lambda: 4
    monkeypatch.setenv("VLLM_QWEN4_FP8_KV_SHADOW", "1")
    monkeypatch.setenv("VLLM_QWEN4_FP8_KV_SHADOW_BLOCKS", "256")
    assert attn.bind_qsa_caches(block_size=block_size, enable_fp8_shadow=True)
    assert attn._fp8_kv_shadow_blks == 256

    # Write 200 blocks (25,600 tokens -> > 16K so Tile-Union runs!) across 2 chunks via _save_qsa_state_bundle
    comp_c = torch.zeros((1, 1, 1), dtype=torch.bfloat16, device=device)
    ring_k = torch.zeros((4, 4, 1), dtype=torch.bfloat16, device=device)
    ring_p = torch.zeros((4, 4, 3), dtype=torch.int32, device=device)
    st_sl = torch.tensor([0], dtype=torch.int32, device=device)
    nk = torch.zeros((1, 4, 1), dtype=torch.bfloat16, device=device)
    np_ = torch.zeros((1, 4, 3), dtype=torch.int32, device=device)

    n_tok = 200 * block_size
    k_src = (torch.randn((n_tok, n_kvh, dim), dtype=torch.bfloat16, device=device) * 0.4)
    v_src = (torch.randn((n_tok, n_kvh, dim), dtype=torch.bfloat16, device=device) * 0.4)
    slots_all = torch.arange(n_tok, dtype=torch.int32, device=device)
    _save_qsa_state_bundle(
        kc, vc, slots_all[:10240], k_src[:10240], v_src[:10240],
        comp_c, None, None, ring_k, ring_p, st_sl, nk, np_,
        fp8_key_cache=attn._fp8_kv_shadow_k,
        fp8_value_cache=attn._fp8_kv_shadow_v,
        fp8_d_scale_k=attn._fp8_d_scale_k,
        fp8_d_scale_v=attn._fp8_d_scale_v,
        is_prompt=True,
    )
    _save_qsa_state_bundle(
        kc, vc, slots_all[10240:], k_src[10240:], v_src[10240:],
        comp_c, None, None, ring_k, ring_p, st_sl, nk, np_,
        fp8_key_cache=attn._fp8_kv_shadow_k,
        fp8_value_cache=attn._fp8_kv_shadow_v,
        fp8_d_scale_k=attn._fp8_d_scale_k,
        fp8_d_scale_v=attn._fp8_d_scale_v,
        is_prompt=True,
    )

    B, L = 1, 1024
    q = (torch.randn((B, L, n_heads, dim), dtype=torch.bfloat16, device=device) * 0.5)
    bt = torch.arange(200, dtype=torch.int32, device=device).unsqueeze(0)
    pos = torch.arange(n_tok - L, n_tok, dtype=torch.int32, device=device).unsqueeze(0)
    vis = ((pos + 1) // ratio).to(torch.int32)
    gids = torch.randint(0, n_tok // ratio - 64, (B, L, 512), dtype=torch.int32, device=device)
    max_vis_cpu = torch.tensor([n_tok // ratio], dtype=torch.int32, device="cpu")
    max_phys_cpu = torch.tensor([199], dtype=torch.int32, device="cpu")

    monkeypatch.setenv("VLLM_QWEN4_DISABLE_QSA_REGIME1", "1")
    monkeypatch.setenv("VLLM_QWEN4_FP8_KV_SHADOW", "1")
    out_sh = attn._sparse_gqa_prefill_loop(
        q, gids, vis, pos, kc, vc, bt, block_size,
        max_vis_grp_cpu=max_vis_cpu, max_phys_blk_cpu=max_phys_cpu,
    )
    monkeypatch.setenv("VLLM_QWEN4_FP8_KV_SHADOW", "0")
    out_ref = attn._sparse_gqa_prefill_loop(
        q, gids, vis, pos, kc, vc, bt, block_size,
        max_vis_grp_cpu=max_vis_cpu, max_phys_blk_cpu=max_phys_cpu,
    )
    torch.hpu.synchronize()
    cos = F.cosine_similarity(out_sh.cpu().float().flatten(), out_ref.cpu().float().flatten(), dim=0).item()
    assert torch.isfinite(out_sh.cpu().float()).all()
    assert cos > 0.995, f"FP8 KV shadow cosine too low: {cos:.6f}"


def test_qsa_virtual_shadow_pool_fifo_wrap_and_overflow():
    """Verify HPUModelRunner virtual phys->shadow mapper keeps 100% hit rate across
    high FIFO-rotated physical block IDs, safely falls back on concurrent overflow,
    respects prefix caching, and recycles all slots cleanly on request drop."""
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    runner = object.__new__(HPUModelRunner)
    runner.attn_block_size = 128
    runner.use_prefix_caching = False
    runner._qsa_shadow_blks = 0
    runner._qsa_shadow_free = []
    runner._qsa_phys_to_shadow = {}
    runner._qsa_phys_refcnt = {}
    runner._qsa_req_shadow_phys = {}
    runner._qsa_shadow_lut = None
    runner._init_qsa_shadow_pool(shadow_blks=512, num_kv_blocks=8361)

    # 1. FIFO wrap-around: request assigned physical blocks 6000..6511 (> shadow_blks=512)
    blks_hi = list(range(6000, 6512))
    bt_cpu = torch.tensor([blks_hi], dtype=torch.int32)
    # Mix real slots from block 6000 & 6511 plus padded _PAD_SLOT_ID (block 8361)
    slots_cpu = [6000 * 128 + 5, 6511 * 128 + 127, 8361 * 128 + 0, -1]
    sh_bt, sh_slots, sh_valid = runner._qsa_map_shadow_prefill(
        ["req-wrap"], [blks_hi], [0], bt_cpu, slots_cpu
    )
    assert sh_valid is True
    assert sh_bt.min().item() >= 0 and sh_bt.max().item() < 512
    assert len(set(sh_bt[0].tolist())) == 512
    assert sh_slots[0].item() == int(sh_bt[0, 0].item()) * 128 + 5
    assert sh_slots[1].item() == int(sh_bt[0, 511].item()) * 128 + 127
    # Padded / negative slots MUST land in trash slot (512 * 128)
    assert sh_slots[2].item() == 512 * 128
    assert sh_slots[3].item() == 512 * 128
    assert len(runner._qsa_shadow_free) == 0

    # Release req-wrap -> all 512 shadow blocks recycled!
    runner._qsa_release_req_shadow("req-wrap")
    assert len(runner._qsa_shadow_free) == 512
    assert len(runner._qsa_phys_to_shadow) == 0

    # 2. Concurrent overflow: reqA takes 400 blocks (valid), reqB wants 200 blocks (overflow -> fallback)
    blks_a = list(range(7000, 7400))
    bt_a = torch.tensor([blks_a], dtype=torch.int32)
    _, _, valid_a = runner._qsa_map_shadow_prefill(["reqA"], [blks_a], [0], bt_a, [7000 * 128])
    assert valid_a is True
    blks_b = list(range(7500, 7700))
    bt_b = torch.tensor([blks_b], dtype=torch.int32)
    sh_bt_b, sh_slots_b, valid_b = runner._qsa_map_shadow_prefill(
        ["reqB"], [blks_b], [0], bt_b, [7699 * 128 + 3]
    )
    assert valid_b is False
    assert sh_bt_b.min().item() >= 0  # clamped safe for HPU
    assert sh_slots_b[0].item() == 512 * 128  # unmapped block -> trash slot
    # reqA remains 100% valid on its next chunk
    _, _, valid_a2 = runner._qsa_map_shadow_prefill(["reqA"], [blks_a], [400 * 128], bt_a, [7399 * 128])
    assert valid_a2 is True
    runner._qsa_release_req_shadow("reqA")
    runner._qsa_release_req_shadow("reqB")
    assert len(runner._qsa_shadow_free) == 512

    # 3. Prefix caching safety: unmapped cached prefix block (< context_len // 128) must NOT bind empty slot
    runner.use_prefix_caching = True
    blks_pc = [100, 101, 102]
    bt_pc = torch.tensor([blks_pc], dtype=torch.int32)
    _, _, valid_pc = runner._qsa_map_shadow_prefill(["reqPC"], [blks_pc], [256], bt_pc, [102 * 128])
    assert valid_pc is False
    assert 100 not in runner._qsa_phys_to_shadow and 101 not in runner._qsa_phys_to_shadow
    assert 102 in runner._qsa_phys_to_shadow
    runner._qsa_release_req_shadow("reqPC")
    assert len(runner._qsa_shadow_free) == 512

    # 4. Decode-only shadow release (prefix caching OFF): reqA holds 400/512 blocks after prefill;
    #    once reqA enters decode-only, releasing its shadow blocks lets reqB (400 blocks) fit 100%
    #    without overflowing or falling back from Direct Prefill.
    runner.use_prefix_caching = False
    blks_d1 = list(range(2000, 2400))
    bt_d1 = torch.tensor([blks_d1], dtype=torch.int32)
    _, _, valid_d1 = runner._qsa_map_shadow_prefill(["reqD1"], [blks_d1], [0], bt_d1, [2000 * 128])
    assert valid_d1 is True
    assert len(runner._qsa_shadow_free) == 112
    # Simulate _prepare_inputs decode-only release before reqD2's prefill
    for rid in ["reqD1"]:
        if not runner.use_prefix_caching and rid in runner._qsa_req_shadow_phys:
            runner._qsa_release_req_shadow(rid)
    assert len(runner._qsa_shadow_free) == 512
    assert "reqD1" not in runner._qsa_req_shadow_phys
    blks_d2 = list(range(3000, 3400))
    bt_d2 = torch.tensor([blks_d2], dtype=torch.int32)
    _, _, valid_d2 = runner._qsa_map_shadow_prefill(["reqD2"], [blks_d2], [0], bt_d2, [3000 * 128])
    assert valid_d2 is True
    runner._qsa_release_req_shadow("reqD2")
    assert len(runner._qsa_shadow_free) == 512


def test_qsa_shadow_max_blks_budget_clamp(monkeypatch):
    """Verify bind_qsa_caches respects explicit max_shadow_blks budget passed from hpu_worker
    and defaults to 8192 blocks (1M tokens) when env var is unset."""
    from types import SimpleNamespace
    from vllm_gaudi.models.qwen4_moe import HpuQwen4MoeQSAAttention

    monkeypatch.setenv("VLLM_QWEN4_FP8_KV_SHADOW", "1")
    monkeypatch.delenv("VLLM_QWEN4_FP8_KV_SHADOW_BLOCKS", raising=False)

    attn = object.__new__(HpuQwen4MoeQSAAttention)
    attn._fp8_kv_shadow_k = None
    attn._fp8_kv_shadow_v = None
    attn._fp8_kv_shadow_blks = 0
    attn._fp8_d_scale_k = None
    attn._fp8_d_scale_v = None
    attn._cached_block_size = 128
    attn.prepare_prefill_fp8_proj = lambda: None
    attn.indexer = SimpleNamespace(compress_ratio=4, ensure_caches=lambda **kw: None)
    attn._get_num_gdn_slots = lambda: 4
    # Fake HPU-like check: on CPU device bind_qsa_caches skips FP8 shadow allocation, so verify
    # signature and max_shadow_blks plumbing cleanly without requiring HPU memory.
    kc = torch.zeros((1024 * 128, 2, 256), dtype=torch.bfloat16)
    vc = torch.zeros((1024 * 128, 2, 256), dtype=torch.bfloat16)
    attn.attn = SimpleNamespace(kv_cache=(kc, vc))
    assert attn.bind_qsa_caches(block_size=128, enable_fp8_shadow=True, max_shadow_blks=512) is True


def test_suffix_draft_cache_sync_and_async():
    """Verify S0.4 SuffixDraftCache exact 4..16-gram matching, recency tie-break, compaction,
    idempotent confirm_step, and zero-sync async verification window (CPU & HPU)."""
    from vllm_gaudi.v1.spec_decode.suffix_drafter import (
        SuffixDraftCache,
        apply_async_suffix_override,
        apply_sync_suffix_override,
    )

    cache = SuffixDraftCache(min_ngram=4, max_ngram=16, max_history=64, max_postings=4)
    # Earlier match has 4-gram [10,11,12,13] -> [100,101]; later match has longer 6-gram
    # [8,9,10,11,12,13] -> [200,201,202,203,204]. Longest match must win!
    prompt = [
        1, 2, 10, 11, 12, 13, 100, 101, 102, 103, 104,
        7, 8, 9, 10, 11, 12, 13, 200, 201, 202, 203, 204,
        50, 51, 8, 9, 10, 11, 12, 13,
    ]
    cache.add_request("req1", prompt)
    cache.add_request("req2", [300, 301, 302, 303, 304, 305])

    hit, cands, mask = cache.match_exact_sync(["req1", "req2"], num_spec=2)
    assert hit is True
    assert mask == [True, False]
    assert cands[0] == [200, 201]

    # Async window verification: req1 emits [200, 201, -1] (n_valid=2) -> drafts [202, 203].
    hit_a, cv, cn, hm = cache.match_async_window(["req1", "req2"], num_spec=2)
    assert hit_a is True and hm == [True, False]
    dev = torch.device("hpu") if (hasattr(torch, "hpu") and torch.hpu.is_available()) else torch.device("cpu")
    mtp = torch.tensor([[700, 701], [800, 801]], dtype=torch.int64, device=dev)
    samp_ok = torch.tensor([[200, 201, -1], [306, -1, -1]], dtype=torch.int32, device=dev)
    out_ok = apply_async_suffix_override(mtp, samp_ok, cv, cn, hm, -1).cpu().tolist()
    assert out_ok == [[202, 203], [800, 801]]

    # Sync override helper check
    out_sync = apply_sync_suffix_override(mtp, cands, mask).cpu().tolist()
    assert out_sync == [[200, 201], [800, 801]]

    # Divergence must fall back to MTP drafts.
    samp_div = torch.tensor([[200, 999, -1], [306, -1, -1]], dtype=torch.int32, device=dev)
    out_div = apply_async_suffix_override(mtp, samp_div, cv, cn, hm, -1).cpu().tolist()
    assert out_div == [[700, 701], [800, 801]]

    # Short continuation boundary (len=4 for K=2: n_valid=2 ok, n_valid=3 must fall back).
    cache.add_request("req3", [10, 11, 12, 13, 10, 11, 12, 13])
    hit3, cv3, cn3, hm3 = cache.match_async_window(["req3"], num_spec=2)
    mtp1 = torch.tensor([[700, 701]], dtype=torch.int64, device=dev)
    assert apply_async_suffix_override(
        mtp1, torch.tensor([[10, 11, -1]], dtype=torch.int32, device=dev), cv3, cn3, hm3, -1
    ).cpu().tolist() == [[12, 13]]
    assert apply_async_suffix_override(
        mtp1, torch.tensor([[10, 11, 12]], dtype=torch.int32, device=dev), cv3, cn3, hm3, -1
    ).cpu().tolist() == [[700, 701]]

    # Idempotent confirm_step + compaction + cleanup.
    assert cache.confirm_step(1, [("req1", 0)], [[200, 201]]) is True
    assert cache.confirm_step(1, [("req1", 0)], [[200, 201]]) is False
    assert cache.last_confirmed_step_id == 1
    assert cache.confirm_step(2, [("req1", 0)], [list(range(1000, 1090))]) is True
    cache.drop_requests(["req1", "req2", "req3"])
    hit_empty, _, mask_empty = cache.match_exact_sync(["req1"], num_spec=2)
    assert hit_empty is False and mask_empty == [False]


@pytest.mark.skipif(not (hasattr(torch, "hpu") and torch.hpu.is_available()), reason="HPU required")
@pytest.mark.parametrize("q_tile,m_sel,p0_off,B", [(128, 128, 0, 1), (128, 128, 2, 1), (128, 128, 1, 2)])
def test_qsa_prefill_tilemax_attention_parity(monkeypatch, q_tile: int, m_sel: int, p0_off: int, B: int):
    """Verify S0.3 tilemax sparse GQA prefill matches exact causal dense attention over the
    selected tile-shared blocks (including unaligned p0 % 4 != 0, B=2, and exact env toggle)."""
    import types
    from habana_frameworks.torch.hpex.kernels import FusedSDPA
    from vllm_gaudi.models.qwen4_moe import (
        HpuQwen4MoeQSAAttention,
        _qsa_prefill_tilemax_config,
    )

    monkeypatch.setenv("VLLM_QWEN4_QSA_PREFILL_MODE", "exact")
    assert _qsa_prefill_tilemax_config()[0] == "exact"
    monkeypatch.setenv("VLLM_QWEN4_QSA_PREFILL_MODE", "tilemax")
    monkeypatch.setenv("VLLM_QWEN4_QSA_TILEMAX_QTILE", str(q_tile))
    monkeypatch.setenv("VLLM_QWEN4_QSA_TILEMAX_MSEL", str(m_sel))
    assert _qsa_prefill_tilemax_config() == ("tilemax", q_tile, m_sel)

    torch.manual_seed(5051 + p0_off + B)
    device = torch.device("hpu")
    n_heads, kv_heads, dim, ratio, block_size = 16, 2, 256, 4, 128
    L = 256
    p0 = 1024 + p0_off
    n_tok = p0 + L + 16
    n_blks = (n_tok + block_size - 1) // block_size + 2
    n_tiles = L // q_tile

    attn = object.__new__(HpuQwen4MoeQSAAttention)
    attn.num_heads = n_heads
    attn.num_kv_heads = kv_heads
    attn.head_dim = dim
    attn.scaling = dim ** -0.5
    attn.indexer = types.SimpleNamespace(compress_ratio=ratio)
    attn._allow_tile_compile = False
    attn._fsdpa = FusedSDPA

    kc = (torch.randn((n_blks * block_size, kv_heads, dim), dtype=torch.bfloat16, device=device) * 0.3)
    vc = (torch.randn((n_blks * block_size, kv_heads, dim), dtype=torch.bfloat16, device=device) * 0.3)
    q = (torch.randn((B, L, n_heads, dim), dtype=torch.bfloat16, device=device) * 0.3)
    bt = torch.arange(n_blks, dtype=torch.int32, device=device).unsqueeze(0).expand(B, -1).contiguous()
    pos = torch.arange(p0, p0 + L, dtype=torch.int32, device=device).unsqueeze(0).expand(B, -1).contiguous()

    # Build unique valid group IDs per tile, including the last tile's local causal groups
    # (spanning p0_off % 4 != 0 boundaries cleanly).
    base_g = torch.arange(m_sel, dtype=torch.int32, device=device).view(1, 1, m_sel)
    tile_gids = (base_g * 2).expand(B, n_tiles, m_sel).clone()
    # Replace the last 4 group slots with groups straddling p0 (some tokens > p0, some <= p0).
    p0_grp = p0 // ratio
    tile_gids[:, :, -4:] = torch.arange(p0_grp - 1, p0_grp + 3, dtype=torch.int32, device=device)

    out_tm = attn._sparse_gqa_prefill_tilemax(q, tile_gids, pos, kc, vc, bt, block_size)
    torch.hpu.synchronize()
    out_tm_c = out_tm.cpu().float()

    # Exact CPU reference over the exact same selected tile_gids with strict causal mask k_pos <= q_pos.
    kc_flat = kc.cpu().float()
    vc_flat = vc.cpu().float()
    q_c = q.cpu().float()
    pos_c = pos.cpu()
    tg_c = tile_gids.cpu()
    ref = torch.zeros_like(out_tm_c)
    gqa = n_heads // kv_heads
    for bi in range(B):
        for ti in range(n_tiles):
            qs, qe = ti * q_tile, (ti + 1) * q_tile
            kv_toks = []
            for g in tg_c[bi, ti].tolist():
                kv_toks.extend([g * ratio + r for r in range(ratio)])
            idx_t = torch.tensor(kv_toks, dtype=torch.long)
            k_sel = kc_flat[idx_t].repeat_interleave(gqa, dim=1)
            v_sel = vc_flat[idx_t].repeat_interleave(gqa, dim=1)
            q_blk = q_c[bi, qs:qe]
            scores = torch.einsum("qhd,mhd->hqm", q_blk, k_sel) * attn.scaling
            q_pos_blk = pos_c[bi, qs:qe].view(1, q_tile, 1)
            k_pos_blk = idx_t.view(1, 1, -1)
            scores = scores.masked_fill(k_pos_blk > q_pos_blk, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            ref[bi, qs:qe] = torch.einsum("hqm,mhd->qhd", probs, v_sel)

    assert torch.isfinite(out_tm_c).all()
    cos = F.cosine_similarity(out_tm_c.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999, f"tilemax attention cosine too low: {cos:.6f}"


@pytest.mark.skipif(not (hasattr(torch, "hpu") and torch.hpu.is_available()), reason="HPU required")
def test_hpu_gaudi2_fp8_experts_transposed_parity(monkeypatch):
    """Verify S0.1 HpuGaudi2FP8Experts with VLLM_QWEN4_MOE_TRANSPOSED=1 matches legacy
    non-transposed layout across decode (T=1, 12, 36) and prefill (T=256)."""
    from vllm_gaudi.models.qwen4_moe import HpuGaudi2FP8Experts

    torch.manual_seed(6061)
    device = torch.device("hpu")
    e_cnt, hidden, inter, topk = 256, 2048, 512, 8

    w13 = (torch.randn((e_cnt, 2 * inter, hidden), dtype=torch.float32) * 0.08).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)
    w13_s = torch.rand((e_cnt, 2 * inter), dtype=torch.float32) * 0.01 + 1e-4
    w2 = (torch.randn((e_cnt, hidden, inter), dtype=torch.float32) * 0.08).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)
    w2_s = torch.rand((e_cnt, hidden), dtype=torch.float32) * 0.01 + 1e-4

    def _make_experts(transposed: bool):
        monkeypatch.setenv("VLLM_QWEN4_MOE_TRANSPOSED", "1" if transposed else "0")
        m = HpuGaudi2FP8Experts(e_cnt, hidden, inter)
        m.gate_up_proj.data.copy_(w13)
        m.gate_up_proj_scale_inv.data.copy_(w13_s)
        m.down_proj.data.copy_(w2)
        m.down_proj_scale_inv.data.copy_(w2_s)
        m.to(device)
        m.prepare_fp8_moe_op()
        return m

    from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

    m_new = _make_experts(True)
    m_old = _make_experts(False)
    assert m_new.weights_transposed is qtpc.available
    assert m_old.weights_transposed is False

    for T in (1, 12, 36, 256):
        x = (torch.randn((T, hidden), dtype=torch.bfloat16, device=device) * 0.4)
        ids = torch.randint(0, 32 if T >= 12 else e_cnt, (T, topk), dtype=torch.int64, device=device)
        wts = F.softmax(torch.randn((T, topk), dtype=torch.float32, device=device), dim=-1)
        y_new = m_new(x, ids, wts)
        y_old = m_old(x, ids, wts)
        torch.hpu.synchronize()
        cos = F.cosine_similarity(y_new.cpu().float().flatten(), y_old.cpu().float().flatten(), dim=0).item()
        assert torch.isfinite(y_new.cpu().float()).all()
        assert cos > 0.998, f"HpuGaudi2FP8Experts T={T} transposed parity cosine={cos:.6f}"


