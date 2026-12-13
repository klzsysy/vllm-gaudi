# SPDX-License-Identifier: Apache-2.0
"""Unit tests for fixed-capacity Qwen4 async spec-decode prep padding (zero mid-decode recompiles)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner


def _test_devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if hasattr(torch, "hpu") and torch.hpu.is_available():
        devs.append(torch.device("hpu"))
    return devs


def _build_packed(
    *,
    G: int,
    B: int,
    S: int,
    K: int,
    prev_rows: list[int],
    prev_nd: list[int],
    host_nv: list[int],
    device: torch.device,
) -> torch.Tensor:
    NS = K + 1
    BS = B * S
    BK = B * K
    prev_rows_t = torch.tensor(prev_rows, dtype=torch.int32)
    prev_nd_t = torch.tensor(prev_nd, dtype=torch.int32)
    host_nv_t = torch.tensor(host_nv, dtype=torch.int32)
    pos_t = torch.arange(10, 10 + BS, dtype=torch.int32)
    qsa_pos_t = torch.arange(10, 10 + BS, dtype=torch.int32)
    slot_vars_t = torch.arange(NS * BS, dtype=torch.int32)
    mamba_cands_t = torch.arange(G * B * NS, dtype=torch.int32)
    spec_store_t = torch.arange(G * B * S, dtype=torch.int32)
    load_st_t = torch.arange(G * B, dtype=torch.int32)
    store_st_t = torch.arange(G * B, dtype=torch.int32)
    seq_lens_t = torch.full((BS,), 16, dtype=torch.int32)
    qsl_t = torch.arange(BS + 1, dtype=torch.int32)
    tok_t = torch.arange(100, 100 + BS, dtype=torch.int32)
    draft_mask_t = torch.ones((BK,), dtype=torch.int32)
    cu_draft_t = torch.arange(1, B + 1, dtype=torch.int32) * K
    cu_samp_t = torch.arange(1, B + 1, dtype=torch.int32) * NS
    tgt_idx_t = torch.tensor([b * S + j for b in range(B) for j in range(K)], dtype=torch.int32)
    bon_idx_t = torch.tensor([b * S + K for b in range(B)], dtype=torch.int32)
    log_idx_t = torch.arange(BS, dtype=torch.int32)
    return torch.cat([
        prev_rows_t,
        prev_nd_t,
        host_nv_t,
        pos_t,
        qsa_pos_t,
        slot_vars_t,
        mamba_cands_t,
        spec_store_t,
        load_st_t,
        store_st_t,
        seq_lens_t,
        qsl_t,
        tok_t,
        draft_mask_t,
        cu_draft_t,
        cu_samp_t,
        tgt_idx_t,
        bon_idx_t,
        log_idx_t,
    ], dim=0).to(device)


@pytest.mark.parametrize("device", _test_devices())
def test_decode_prep_fixed_capacity_single_cache_entry_and_exact_parity(device: torch.device):
    """Varying prev_B, prev_sampled cols (1 vs K+1), drafts_bsz, and int64/int32 dtypes
    must reuse ONE compiled graph per (G, B, S, K, cap, NS) with exact outputs."""
    G, B, S, K = 2, 4, 3, 2
    NS = K + 1
    cap = 12

    runner = HPUModelRunner.__new__(HPUModelRunner)
    runner.device = device
    runner.max_num_seqs = cap
    runner.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=(device.type == "cpu"))
    )

    scenarios = [
        # (prev_B, prev_cols, prev_dtype, drafts_rows, drafts_dtype, prev_rows, prev_nd, prev_nv)
        (1, 1, torch.int64, 0, torch.int64, [0, -1, -1, -1], [0, 0, 0, 0], [1]),
        (2, NS, torch.int32, 2, torch.int64, [0, 1, -1, -1], [2, 2, 0, 0], [3, 1]),
        (3, NS, torch.int32, 3, torch.int32, [2, 0, 1, -1], [2, 2, 2, 0], [2, 3, 1]),
        (7, NS, torch.int64, 5, torch.int32, [4, 2, 0, 1], [2, 2, 2, 2], [1, 2, 3, 2, 3, 1, 2]),
        (12, NS, torch.int32, 12, torch.int32, [11, 5, 3, 0], [2, 2, 2, 2], [2] * 12),
    ]

    for idx, (prev_B, p_cols, p_dtype, d_rows, d_dtype, prev_rows, prev_nd, nv_list) in enumerate(scenarios):
        packed = _build_packed(
            G=G, B=B, S=S, K=K, prev_rows=prev_rows, prev_nd=prev_nd, host_nv=[1] * B, device=device
        )
        prev_sampled = (
            torch.arange(1000 + idx * 100, 1000 + idx * 100 + prev_B * p_cols, dtype=p_dtype, device=device)
            .view(prev_B, p_cols)
        )
        prev_nv = torch.tensor(nv_list, dtype=torch.int32, device=device)
        prev_rv = prev_nv.clone()
        if d_rows == 0:
            drafts_pad = torch.zeros((cap, K), dtype=torch.int32, device=device)
            drafts_raw = torch.zeros((max(prev_B, 1), K), dtype=torch.int32, device=device)
        else:
            drafts_raw = (
                torch.arange(2000 + idx * 100, 2000 + idx * 100 + d_rows * K, dtype=d_dtype, device=device)
                .view(d_rows, K)
            )
            drafts_pad = runner._pad_qwen4_decode_prep_tensor(drafts_raw, cap, K)

        prev_sampled_pad = runner._pad_qwen4_decode_prep_tensor(prev_sampled, cap, NS)
        prev_nv_pad = runner._pad_qwen4_decode_prep_tensor(prev_nv, cap)
        prev_rv_pad = runner._pad_qwen4_decode_prep_tensor(prev_rv, cap)

        assert prev_sampled_pad.shape == (cap, NS) and prev_sampled_pad.dtype == torch.int32
        assert prev_nv_pad.shape == (cap,) and prev_nv_pad.dtype == torch.int32
        assert drafts_pad.shape == (cap, K) and drafts_pad.dtype == torch.int32

        prep_fn = runner._get_compiled_qwen4_decode_prep_fn(G, B, S, K, cap, NS)
        out = prep_fn(packed, prev_sampled_pad, prev_nv_pad, prev_rv_pad, drafts_pad)
        if device.type == "hpu":
            torch.hpu.synchronize()

        delta, positions_dev, _, _, token_ids_dev = out[0].cpu(), out[1].cpu(), out[2], out[3], out[4].cpu()
        tok2d = token_ids_dev.view(B, S)
        prev_sampled_cpu = prev_sampled.cpu()
        drafts_cpu = drafts_raw.cpu()
        for b in range(B):
            pr = prev_rows[b]
            if pr >= 0:
                exp_delta = prev_nd[b] + 1 - nv_list[pr]
                assert int(delta[b].item()) == exp_delta
                exp_col0 = int(prev_sampled_cpu[pr, nv_list[pr] - 1].item())
                assert int(tok2d[b, 0].item()) == exp_col0
                if d_rows > pr:
                    assert tok2d[b, 1:].tolist() == drafts_cpu[pr].to(torch.int32).tolist()
            else:
                assert int(delta[b].item()) == 0
                assert int(tok2d[b, 0].item()) == 100 + b * S
            assert int(positions_dev[b * S, 0].item()) == max(0, 10 + b * S - int(delta[b].item()))

    # Critical guarantee: ALL 5 distinct transition scenarios share strictly ONE cache entry!
    assert len(runner._compiled_qwen4_decode_prep_cache) == 1
