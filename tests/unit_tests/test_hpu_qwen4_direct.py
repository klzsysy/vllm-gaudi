# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen4-35B-A3B Gaudi2 Direct 3-Engine + 2 MiB THP PLE integration."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_direct_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm_gaudi.envs as vg_envs

    monkeypatch.delenv("VLLM_QWEN4_DIRECT_ENGINE", raising=False)
    monkeypatch.delenv("VLLM_QWEN4_DIRECT_PREFILL", raising=False)
    assert vg_envs.VLLM_QWEN4_DIRECT_ENGINE is True
    assert vg_envs.VLLM_QWEN4_DIRECT_PREFILL is True

    monkeypatch.setenv("VLLM_QWEN4_DIRECT_ENGINE", "0")
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_PREFILL", "false")
    assert vg_envs.VLLM_QWEN4_DIRECT_ENGINE is False
    assert vg_envs.VLLM_QWEN4_DIRECT_PREFILL is False

    monkeypatch.setenv("VLLM_QWEN4_DIRECT_ENGINE", "1")
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_PREFILL", "true")
    assert vg_envs.VLLM_QWEN4_DIRECT_ENGINE is True
    assert vg_envs.VLLM_QWEN4_DIRECT_PREFILL is True


def test_scal_vllm_direct_json_schema_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gaudi.ops import hpu_direct

    cfg_path = Path(hpu_direct.SCAL_CONFIG_PATH)
    assert cfg_path.is_file(), f"Missing SCAL config: {cfg_path}"
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw = json.dumps(data)
    assert '"vllm_direct"' in raw
    assert '"vllm_direct_fence"' in raw
    assert '"vllm_direct_monitors"' in raw
    assert '"vllm_direct_sos"' in raw
    assert data.get("tpc_barrier_in_sram", True) is True

    monkeypatch.delenv("SCAL_CFG_FILE_PATH", raising=False)
    monkeypatch.delenv("SCAL_CONFIG_FILE_PATH", raising=False)
    res = hpu_direct.configure_scal_env()
    assert res == str(cfg_path)
    assert os.environ["SCAL_CFG_FILE_PATH"] == str(cfg_path)
    assert os.environ["SCAL_CONFIG_FILE_PATH"] == str(cfg_path)


def test_hpu_attn_metadata_direct_cpu_fields() -> None:
    from vllm_gaudi.v1.attention.backends.hpu_attn import HPUAttentionMetadataV1
    from vllm_gaudi.v1.worker.hpu_model_runner import trim_attn_metadata

    ctx_cpu = torch.tensor([0, 8192], dtype=torch.int32)
    pf_meta = HPUAttentionMetadataV1.make_prefill_metadata(
        attn_bias=None,
        block_list=None,
        context_lens_tensor=None,
        seq_lens_tensor=None,
        slot_mapping=torch.zeros(8, dtype=torch.int64),
        block_size=128,
        qsa_context_lens_cpu=ctx_cpu,
    )
    assert pf_meta.qsa_context_lens_cpu is ctx_cpu
    trimmed_pf = trim_attn_metadata(pf_meta)
    assert trimmed_pf.qsa_context_lens_cpu is ctx_cpu

    act_cpu = torch.tensor([64], dtype=torch.int32)
    dec_meta = HPUAttentionMetadataV1.make_decode_metadata(
        block_list=None,
        block_usage=None,
        block_groups=None,
        input_positions=None,
        slot_mapping=torch.zeros(4, dtype=torch.int64),
        block_size=128,
        window_block_list=None,
        window_block_usage=None,
        window_block_groups=None,
        chunked_block_list=None,
        chunked_block_usage=None,
        chunked_block_groups=None,
        qsa_max_active_blks_cpu=act_cpu,
    )
    assert dec_meta.qsa_max_active_blks_cpu is act_cpu
    trimmed_dec = trim_attn_metadata(dec_meta)
    assert trimmed_dec.qsa_max_active_blks_cpu is act_cpu


def test_ple_mode_resolution_thp_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gaudi.models.qwen4_moe import HpuQwen4MoeNGramEmbedding
    from vllm_gaudi.ops import hpu_direct

    cfg = SimpleNamespace(
        ngram_size=3,
        heads_per_ngram=5,
        ngram_head_dim=128,
        ngram_vocab_size_base=2048,
        vocab_size=4096,
        split_ngram_parts=4,
        make_ngram_vocab_size_divisible_by=512,
        eos_token_id=0,
        seed=1234,
    )

    # When Direct Engine is available + enabled + FP8 PLE: auto resolves to "thp" (0 HBM).
    monkeypatch.setattr(hpu_direct, "is_available", lambda: True)
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_ENGINE", "1")
    monkeypatch.setenv("VLLM_QWEN4_PLE_MODE", "auto")
    emb_thp = HpuQwen4MoeNGramEmbedding(
        config=cfg,
        embedding_dim=1280,
        ple_dense_layer_id=0,
        params_dtype=torch.bfloat16,
        use_gaudi2_fp8_ple=True,
    )
    assert emb_thp.ple_mode == "thp"
    assert emb_thp.hbm_weight is None

    # When Direct Engine is disabled: auto falls back cleanly to "hbm".
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_ENGINE", "0")
    emb_hbm = HpuQwen4MoeNGramEmbedding(
        config=cfg,
        embedding_dim=1280,
        ple_dense_layer_id=0,
        params_dtype=torch.bfloat16,
        use_gaudi2_fp8_ple=True,
    )
    assert emb_hbm.ple_mode == "hbm"
    assert emb_hbm.hbm_weight is not None

    # Explicit "thp" without Direct Engine gracefully falls back to "hbm".
    monkeypatch.setattr(hpu_direct, "is_available", lambda: False)
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_ENGINE", "1")
    monkeypatch.setenv("VLLM_QWEN4_PLE_MODE", "thp")
    emb_fb = HpuQwen4MoeNGramEmbedding(
        config=cfg,
        embedding_dim=1280,
        ple_dense_layer_id=0,
        params_dtype=torch.bfloat16,
        use_gaudi2_fp8_ple=True,
    )
    assert emb_fb.ple_mode == "hbm"


def test_platform_on_device_ple_supports_thp(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gaudi.ops import hpu_direct
    from vllm_gaudi.platform import HpuPlatform

    fake_mc = SimpleNamespace(
        hf_text_config=SimpleNamespace(
            model_type="qwen4_moe",
            gaudi2_fp8_config={"fp8_ple": True},
        ),
        hf_config=SimpleNamespace(
            model_type="qwen4_moe",
            gaudi2_fp8_config={"fp8_ple": True},
        ),
    )
    monkeypatch.setattr("vllm_gaudi.platform.is_qwen4_model", lambda _mc: True)
    monkeypatch.delenv("VLLM_QWEN4_DISABLE_TPC", raising=False)
    monkeypatch.delenv("VLLM_QWEN4_DISABLE_TPC_PLE", raising=False)
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_ENGINE", "1")
    monkeypatch.setenv("VLLM_QWEN4_PLE_MODE", "thp")

    monkeypatch.setattr(hpu_direct, "is_available", lambda: True)
    assert HpuPlatform._qwen4_on_device_ple_enabled(fake_mc) is True

    monkeypatch.setattr(hpu_direct, "is_available", lambda: False)
    assert HpuPlatform._qwen4_on_device_ple_enabled(fake_mc) is False

    monkeypatch.setenv("VLLM_QWEN4_PLE_MODE", "cpu")
    monkeypatch.setattr(hpu_direct, "is_available", lambda: True)
    assert HpuPlatform._qwen4_on_device_ple_enabled(fake_mc) is False


def test_direct_forward_safety_fallback_guards() -> None:
    from vllm_gaudi.models.qwen4_moe import HpuQwen4MoeModel

    dummy = object.__new__(HpuQwen4MoeModel)
    dummy._direct_adapter = SimpleNamespace(prefill_engine=object(), max_prefill_tokens=8192)
    dummy._ple_refs = {}

    # Non-HPU device always returns None (safe fallback)
    res = HpuQwen4MoeModel._try_direct_forward(
        dummy,
        input_ids=torch.zeros(4, dtype=torch.int32),
        positions=torch.zeros(4, dtype=torch.int32),
        inputs_embeds=None,
        deepstack_input_embeds=None,
        attn_metadata=SimpleNamespace(
            is_prompt=False,
            qsa_block_table=torch.zeros((1, 16), dtype=torch.int32),
            qsa_logical_positions=torch.zeros((1, 4), dtype=torch.int32),
            slot_mapping=torch.zeros(4, dtype=torch.int64),
        ),
        num_tokens=4,
        device=torch.device("cpu"),
    )
    assert res is None

    # VLM deepstack always returns None (safe fallback)
    res_ds = HpuQwen4MoeModel._try_direct_forward(
        dummy,
        input_ids=torch.zeros(4, dtype=torch.int32),
        positions=torch.zeros(4, dtype=torch.int32),
        inputs_embeds=None,
        deepstack_input_embeds={"deepstack_input_embeds_0": torch.zeros(4, 16)},
        attn_metadata=SimpleNamespace(is_prompt=True),
        num_tokens=4,
        device=torch.device("cpu"),
    )
    assert res_ds is None


def test_fused_decode_prep_no_stride0_expand_and_exact_parity() -> None:
    import inspect

    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    src = inspect.getsource(HPUModelRunner._get_compiled_qwen4_decode_prep_fn)
    # Regression guard for Gaudi2 Synapse B=1 stride-0 expand(1, S).reshape(S) miscompile.
    assert ".expand(B, S).reshape(BS)" not in src

    runner = object.__new__(HPUModelRunner)
    runner.device = torch.device("cpu")
    runner.vllm_config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True))

    for bsz in (1, 2, 4):
        for k in (1, 2, 3):
            seq_len = k + 1
            ns = k + 1
            g = 4
            prev_cap = max(4, bsz)
            prev_cols = ns
            bs = bsz * seq_len
            bk = bsz * k
            fn = runner._get_compiled_qwen4_decode_prep_fn(g, bsz, seq_len, k, prev_cap, prev_cols)
            for nv in range(1, ns + 1):
                prev_rows = torch.arange(bsz, dtype=torch.int32)
                prev_nd = torch.full((bsz,), k, dtype=torch.int32)
                host_nv = torch.ones((bsz,), dtype=torch.int32)
                pos_raw = torch.arange(bs, dtype=torch.int32) + 50
                qsa_pos_raw = pos_raw.clone()
                slot_vars = torch.arange(ns * bs, dtype=torch.int32) + 100
                mamba_cands = torch.arange(g * bsz * ns, dtype=torch.int32) + 1
                spec_store = torch.arange(g * bsz * seq_len, dtype=torch.int32) + 1
                load_st = torch.arange(g * bsz, dtype=torch.int32) + 1
                store_st = torch.arange(g * bsz, dtype=torch.int32) + 1
                seq_lens = torch.ones((bs,), dtype=torch.int32)
                qsl = torch.arange(bs + 1, dtype=torch.int32)
                tok_raw = torch.arange(bs, dtype=torch.int32) + 900
                draft_mask = torch.ones((bk,), dtype=torch.int32)
                cu_draft = torch.arange(1, bsz + 1, dtype=torch.int32) * k
                cu_samp = torch.arange(1, bsz + 1, dtype=torch.int32) * seq_len
                tgt_idx = torch.tensor([b * seq_len + j for b in range(bsz) for j in range(k)], dtype=torch.int32)
                bon_idx = torch.tensor([b * seq_len + k for b in range(bsz)], dtype=torch.int32)
                log_idx = torch.arange(bs, dtype=torch.int32)
                packed = torch.cat([
                    prev_rows, prev_nd, host_nv, pos_raw, qsa_pos_raw, slot_vars,
                    mamba_cands, spec_store, load_st, store_st, seq_lens, qsl,
                    tok_raw, draft_mask, cu_draft, cu_samp, tgt_idx, bon_idx, log_idx,
                ])
                prev_sampled = torch.arange(prev_cap * prev_cols, dtype=torch.int32).view(prev_cap, prev_cols) + 10
                prev_nv = torch.full((prev_cap,), nv, dtype=torch.int32)
                prev_rv = prev_nv.clone()
                prev_drafts = torch.arange(prev_cap * k, dtype=torch.int32).view(prev_cap, k) + 100

                out = fn(packed, prev_sampled, prev_nv, prev_rv, prev_drafts)
                delta, pos_dev, qsa_pos_dev, slot_dev, tok_dev, draft_dev, mamba_ld = out[:7]
                expected_delta = k + 1 - nv
                assert torch.equal(delta, torch.full((bsz,), expected_delta, dtype=torch.int32))
                expected_pos = (pos_raw - expected_delta).clamp(min=0).view(bs, 1).long()
                assert torch.equal(pos_dev, expected_pos)
                assert torch.equal(qsa_pos_dev, (qsa_pos_raw.view(bsz, seq_len) - expected_delta).clamp(min=0))
                expected_slots = slot_vars.view(ns, bs)[expected_delta].view(bs, 1).long()
                assert torch.equal(slot_dev, expected_slots)
                assert torch.equal(mamba_ld, mamba_cands.view(g, bsz, ns)[:, :, nv - 1])
                expected_tok0 = prev_sampled[:bsz, nv - 1]
                assert torch.equal(tok_dev.view(bsz, seq_len)[:, 0], expected_tok0)
                assert torch.equal(draft_dev.view(bsz, k), prev_drafts[:bsz])


def test_direct_compute_logits_fused_cache_reuse_and_fallback() -> None:
    from vllm_gaudi.models.qwen4_moe import HpuQwen4MoeForCausalLM

    sample_h = torch.randn(4, 16, dtype=torch.bfloat16)
    fused_logits = torch.randn(4, 32, dtype=torch.bfloat16)
    fallback_logits = torch.randn(2, 32, dtype=torch.bfloat16)

    called = {"fallback": 0}

    def _fake_lp(_lm_head, h):
        called["fallback"] += 1
        return fallback_logits[: h.shape[0]]

    causal = object.__new__(HpuQwen4MoeForCausalLM)
    causal.model = SimpleNamespace(_last_direct_decode_logits=(sample_h, fused_logits))
    causal._direct_adapter = None
    causal.lm_head = object()
    causal.logits_processor = _fake_lp

    # Exact identity or same-storage view hits fused cache with zero fallback calls.
    out_hit = HpuQwen4MoeForCausalLM.compute_logits(causal, sample_h.view(4, 16))
    assert out_hit is fused_logits
    assert causal.model._last_direct_decode_logits is None
    assert called["fallback"] == 0

    # Sliced hidden_states misses fused cache and cleanly falls back.
    causal.model._last_direct_decode_logits = (sample_h, fused_logits)
    out_miss = HpuQwen4MoeForCausalLM.compute_logits(causal, sample_h[:2].contiguous())
    assert out_miss.shape == (2, 32)
    assert causal.model._last_direct_decode_logits is None
    assert called["fallback"] == 1


def test_has_active_non_argmax_logitsprocs() -> None:
    from vllm_gaudi.v1._vendored.sample.logits_processor.builtin import (
        LogitBiasLogitsProcessor,
        MinTokensLogitsProcessor,
    )
    from vllm_gaudi.v1.sample.hpu_rejection_sampler import has_active_non_argmax_logitsprocs

    mt_empty = object.__new__(MinTokensLogitsProcessor)
    mt_empty.min_toks = {}
    lb_empty = object.__new__(LogitBiasLogitsProcessor)
    lb_empty.biases = {}
    # Permanently registered but empty builtin processors MUST NOT block fast paths.
    lp_idle = SimpleNamespace(non_argmax_invariant=[mt_empty, lb_empty])
    assert has_active_non_argmax_logitsprocs(lp_idle) is False

    # Wrapped processors (with `.processor` attribute) are inspected cleanly.
    lp_wrapped_idle = SimpleNamespace(non_argmax_invariant=[SimpleNamespace(processor=mt_empty)])
    assert has_active_non_argmax_logitsprocs(lp_wrapped_idle) is False

    # Active min_tokens or logit_bias MUST return True.
    mt_active = object.__new__(MinTokensLogitsProcessor)
    mt_active.min_toks = {0: (5, {1})}
    assert has_active_non_argmax_logitsprocs(SimpleNamespace(non_argmax_invariant=[mt_active])) is True

    lb_active = object.__new__(LogitBiasLogitsProcessor)
    lb_active.biases = {0: {42: 1.5}}
    assert has_active_non_argmax_logitsprocs(SimpleNamespace(non_argmax_invariant=[lb_active])) is True

    # Unknown custom processor conservatively returns True.
    assert has_active_non_argmax_logitsprocs(SimpleNamespace(non_argmax_invariant=[object()])) is True


def test_async_direct_model_runner_output_inference_mode_safe() -> None:
    from vllm_gaudi.v1.worker.hpu_model_runner import AsyncDirectModelRunnerOutput

    waits: list[object] = []

    class _FakeDecodeEngine:
        def wait_fused_greedy_async(self, ticket):
            waits.append(ticket)
            return SimpleNamespace(
                sampled=[101, 102, -1, 201, -1, -1, 301, 302, 303],
                num_valid=[2, 1, 3],
                wait_us=12.5,
            )

    seen_cb: list[tuple] = []
    mro = SimpleNamespace(sampled_token_ids=[[], [], []], kv_connector_output=None)
    sentinel_tensor = torch.zeros(4, dtype=torch.int32)

    # Construct inside inference_mode(True) (matching execute_model), then consume outside!
    with torch.inference_mode(True):
        async_out = AsyncDirectModelRunnerOutput(
            model_runner_output=mro,
            decode_engine=_FakeDecodeEngine(),
            ticket="tk_42",
            num_decodes=3,
            width=3,
            invalid_req_indices=[1],
            keep_alive_tensors=(sentinel_tensor,),
            on_output=lambda toks, nv: seen_cb.append((toks, nv)),
            want_resume=True,
        )

    assert async_out._async_copy_ready_event._keep_alive_tensors is not None
    out = async_out.get_output()
    assert waits == ["tk_42"]
    assert async_out._async_copy_ready_event._keep_alive_tensors is None
    assert out.sampled_token_ids == [[101, 102], [], [301, 302, 303]]
    assert seen_cb == [([[101, 102], [], [301, 302, 303]], [2, 1, 3])]
    # Idempotent synchronize does not re-wait.
    async_out._async_copy_ready_event.synchronize()
    assert waits == ["tk_42"]


def test_direct_gdn_prefill_wave_and_fence_invariants() -> None:
    repo = Path(__file__).resolve().parents[2]
    src = (repo / "vllm_gaudi" / "ops" / "hpu_direct" / "direct_gdn_prefill.cpp").read_text(encoding="utf-8")
    # G==3 14-step streaming pipeline MUST only run on full 8+8+8 waves (never partial nw1<8 or nw2<8).
    assert "grps[wi + 0].nw < 8u || grps[wi + 1].nw < 8u || grps[wi + 2].nw < 8u" in src
    assert "wi += G;" in src
    # MME->MME FENCE2 waits MUST be unconditional (never gated by `if (G < 3u)`).
    assert "if (G < 3u)" not in src


def test_direct_wave2_kernels_and_serve_defaults() -> None:
    repo = Path(__file__).resolve().parents[2]
    kdir = repo / "vllm_gaudi" / "ops" / "hpu_direct" / "kernels"
    assert (kdir / "direct_moe_plan256_fast.c").is_file()
    assert (kdir / "direct_topkp_reject.c").is_file()
    assert (kdir / "direct_vocab_argmax.c").is_file()
    assert (kdir / "direct_greedy_reject.c").is_file()
    assert (kdir / "direct_decode_prep.c").is_file()
    assert (kdir / "direct_mtp_advance.c").is_file()

    serve_sh = (repo / "examples" / "serve_qwen4_35b_a3b_gaudi2.sh").read_text(encoding="utf-8")
    assert 'MTP_TOKENS="${MTP_TOKENS:-2}"' in serve_sh
    assert 'VLLM_QWEN4_DIRECT_ENGINE="${VLLM_QWEN4_DIRECT_ENGINE:-1}"' in serve_sh
    assert 'VLLM_QWEN4_DIRECT_PREFILL="${VLLM_QWEN4_DIRECT_PREFILL:-1}"' in serve_sh
    assert 'VLLM_QWEN4_PLE_MODE="${VLLM_QWEN4_PLE_MODE:-auto}"' in serve_sh


def test_direct_fused_topkp_pybind_fields_present_in_source() -> None:
    repo = Path(__file__).resolve().parents[2]
    pyb = (repo / "vllm_gaudi" / "ops" / "hpu_direct" / "pybind_bridge.cpp").read_text(encoding="utf-8")
    for field in ("use_topkp", "temp", "top_k", "top_p", "rand_u_acc", "rand_u_samp"):
        assert f'"{field}"' in pyb, f"Missing pybind field {field}"
    assert "run_fused_greedy_decode_async" in pyb
    assert "wait_fused_greedy_async" in pyb
    assert "wait_all_async" in pyb

