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

    assert torch.allclose(fus_h.float(), ref_h.float(), atol=1e-3, rtol=1e-3)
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
        assert mod.should_quantize_tensor(name, scheme="all_main"), f"Expected FP8 (all_main) for {name}"
    for name in must_quant_all_main_only:
        assert not mod.should_quantize_tensor(name, scheme="moe_lmhead"), f"Expected BF16 (moe_lmhead) for {name}"
        assert mod.should_quantize_tensor(name, scheme="all_main"), f"Expected FP8 (all_main) for {name}"
    for name in must_keep_bf16:
        assert not mod.should_quantize_tensor(name, scheme="moe_lmhead"), f"Expected BF16 for {name}"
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
@pytest.mark.parametrize("tokens", [1, 4, 8])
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


