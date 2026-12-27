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
    monkeypatch.delenv("VLLM_QWEN4_MULTI_PREFILL", raising=False)
    monkeypatch.delenv("VLLM_QWEN4_MOE_SINGLE_STAGE", raising=False)
    monkeypatch.delenv("VLLM_QWEN4_PREFILL_CHAIN", raising=False)
    monkeypatch.delenv("VLLM_QWEN4_GDN_SCAN4", raising=False)
    assert vg_envs.VLLM_QWEN4_DIRECT_ENGINE is True
    assert vg_envs.VLLM_QWEN4_DIRECT_PREFILL is True
    assert vg_envs.VLLM_QWEN4_MULTI_PREFILL is True
    assert vg_envs.VLLM_QWEN4_MOE_SINGLE_STAGE is False
    assert vg_envs.VLLM_QWEN4_PREFILL_CHAIN is True
    assert vg_envs.VLLM_QWEN4_GDN_SCAN4 is False

    monkeypatch.setenv("VLLM_QWEN4_DIRECT_ENGINE", "0")
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_PREFILL", "false")
    monkeypatch.setenv("VLLM_QWEN4_MULTI_PREFILL", "0")
    monkeypatch.setenv("VLLM_QWEN4_MOE_SINGLE_STAGE", "0")
    monkeypatch.setenv("VLLM_QWEN4_PREFILL_CHAIN", "false")
    monkeypatch.setenv("VLLM_QWEN4_GDN_SCAN4", "0")
    assert vg_envs.VLLM_QWEN4_DIRECT_ENGINE is False
    assert vg_envs.VLLM_QWEN4_DIRECT_PREFILL is False
    assert vg_envs.VLLM_QWEN4_MULTI_PREFILL is False
    assert vg_envs.VLLM_QWEN4_MOE_SINGLE_STAGE is False
    assert vg_envs.VLLM_QWEN4_PREFILL_CHAIN is False
    assert vg_envs.VLLM_QWEN4_GDN_SCAN4 is False

    monkeypatch.setenv("VLLM_QWEN4_DIRECT_ENGINE", "1")
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_PREFILL", "true")
    monkeypatch.setenv("VLLM_QWEN4_MULTI_PREFILL", "true")
    monkeypatch.setenv("VLLM_QWEN4_MOE_SINGLE_STAGE", "1")
    monkeypatch.setenv("VLLM_QWEN4_PREFILL_CHAIN", "true")
    monkeypatch.setenv("VLLM_QWEN4_GDN_SCAN4", "1")
    assert vg_envs.VLLM_QWEN4_DIRECT_ENGINE is True
    assert vg_envs.VLLM_QWEN4_DIRECT_PREFILL is True
    assert vg_envs.VLLM_QWEN4_MULTI_PREFILL is True
    assert vg_envs.VLLM_QWEN4_MOE_SINGLE_STAGE is True
    assert vg_envs.VLLM_QWEN4_PREFILL_CHAIN is True
    assert vg_envs.VLLM_QWEN4_GDN_SCAN4 is True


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
    pf_tids = torch.tensor([3, 7], dtype=torch.int32)
    pf_meta = HPUAttentionMetadataV1.make_prefill_metadata(
        attn_bias=None,
        block_list=None,
        context_lens_tensor=None,
        seq_lens_tensor=None,
        slot_mapping=torch.zeros(8, dtype=torch.int64),
        block_size=128,
        qsa_context_lens_cpu=ctx_cpu,
        qsa_req_tail_ids_cpu=pf_tids,
    )
    assert pf_meta.qsa_context_lens_cpu is ctx_cpu
    assert pf_meta.qsa_req_tail_ids_cpu is pf_tids
    trimmed_pf = trim_attn_metadata(pf_meta)
    assert trimmed_pf.qsa_context_lens_cpu is ctx_cpu
    assert trimmed_pf.qsa_req_tail_ids_cpu is pf_tids

    act_cpu = torch.tensor([64], dtype=torch.int32)
    dec_tids = torch.tensor([0, 1, -1, -1], dtype=torch.int32)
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
        qsa_req_tail_ids_cpu=dec_tids,
    )
    assert dec_meta.qsa_max_active_blks_cpu is act_cpu
    assert dec_meta.qsa_req_tail_ids_cpu is dec_tids
    trimmed_dec = trim_attn_metadata(dec_meta)
    assert trimmed_dec.qsa_max_active_blks_cpu is act_cpu
    assert trimmed_dec.qsa_req_tail_ids_cpu is dec_tids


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
    # G==3 streaming pipeline MUST only run on full kSlotMax+kSlotMax+kSlotMax waves with 4-op or 8-op Slot 1.
    assert "grps[wi + 0].nw < kSlotMax || grps[wi + 1].nw < kSlotMax ||" in src
    assert "grps[wi + 2].nw < kSlotMax || (n1_ops != 4u && n1_ops != 8u)" in src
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


def test_direct_prefill_qsa_and_hc_fence_invariants() -> None:
    """Guard against non-monotonic FENCE3 in QSA indexer and TPC->TPC SRAM aliasing in HC/Dense."""
    repo = Path(__file__).resolve().parents[2]
    qsa_src = (repo / "vllm_gaudi" / "ops" / "hpu_direct" / "direct_qsa_prefill.cpp").read_text(encoding="utf-8")
    # gather_kc(ci+1) MUST be emitted on the last Q-slice (si + 1u == n_qs) after rmax(ci, n_qs-2)
    # so all TPC->MME FENCE3 waits stay strictly monotonic across all n_qs in {2,3,4}.
    assert "if (si + 1u == n_qs && ci + 1u < c_end)" in qsa_src
    assert "if (si == 1u && ci + 1u < c_end)" not in qsa_src

    dense_src = (repo / "vllm_gaudi" / "ops" / "hpu_direct" / "direct_fp8_dense.cpp").read_text(encoding="utf-8")
    # Dual-slot HC aliases s_xn_fp8 (1B) with s_up_raw (2B): emit_l1(q, ti+1) MUST wait on tk_l5_slot[q]
    # (TPC->TPC FENCE2) so fast 29-row cores cannot clobber slow 30-row cores still reading s_up_raw.
    assert "SyncToken tk_l5_slot[2] = {{}, {}};" in dense_src
    assert "if (tk_l5_slot[q].valid()) l1_w.push_back(tk_l5_slot[q]);" in dense_src
    # Dual-slot linear FP8 quant(nmi) MUST wait on tk_x_last_epi[nxs] before overwriting s_x[nxs].
    assert "SyncToken tk_x_last_epi[2] = {{}, {}};" in dense_src
    assert "if (tk_x_last_epi[nxs].valid()) qw.push_back(tk_x_last_epi[nxs]);" in dense_src

    kv_src = (
        repo / "vllm_gaudi" / "ops" / "hpu_direct" / "kernels" / "direct_qsa_prefill_kv_fp8_blk.c"
    ).read_text(encoding="utf-8")
    assert "qpk_archive_tail_slot(" in kv_src
    assert "const int pad_blk = (num_kv_slots >> 7) - 1;" in kv_src
    assert "kv_tail_bf16" in kv_src
    assert "int v_col_off" in kv_src
    assert "same_parity_ends" in kv_src

    ds_src = (
        repo / "vllm_gaudi" / "ops" / "hpu_direct" / "kernels" / "direct_decode_scatter_fp8.c"
    ).read_text(encoding="utf-8")
    assert "dsf_archive_tail_slot(" in ds_src
    assert "const int pad_blk = (num_kv_slots >> 7) - 1;" in ds_src
    assert "kv_tail_bf16" in ds_src
    assert "dsf_rescale_all(" not in ds_src

    serve_sh = (repo / "examples" / "serve_qwen4_35b_a3b_gaudi2.sh").read_text(encoding="utf-8")
    assert 'VLLM_QWEN4_UNIFIED_FP8_KV="${VLLM_QWEN4_UNIFIED_FP8_KV:-1}"' in serve_sh
    assert 'VLLM_QWEN4_DIRECT_NATIVE_WEIGHTS="${VLLM_QWEN4_DIRECT_NATIVE_WEIGHTS:-1}"' in serve_sh


def test_direct_qsa_prefill_mode4_full32_max_pos_and_ring_race_invariants() -> None:
    """Guard against 21-bit max_pos truncation (0x400000 & 0x1FFFFF == 0) and raw_ring R/W races."""
    repo = Path(__file__).resolve().parents[2]
    pf_src = (repo / "vllm_gaudi" / "ops" / "hpu_direct" / "direct_qwen4_prefill.cpp").read_text(encoding="utf-8")
    glue_src = (
        repo / "vllm_gaudi" / "ops" / "hpu_direct" / "kernels" / "direct_qsa_prefill_glue.c"
    ).read_text(encoding="utf-8")

    # Full 32-bit max_pos MUST be passed in p7 without any 0x1FFFFF mask (Qwen4 RoPE cache has 4,194,304 rows!).
    assert "0x1FFFFF" not in pf_src
    assert "0x1FFFFF" not in glue_src
    assert "const uint32_t p7 = cfg_.max_pos;" in pf_src
    assert "const int max_pos = (p7 > 0) ? p7 : 1;" in glue_src

    # Cross-core raw_ring/pos_ring overwrite when store_slot == load_slot & (lpos_start & 3) != 0
    # MUST be deferred to SOF-fenced Mode 6!
    assert "const bool defer_st =" in pf_src
    assert "lst.srfs[8] = 6u;" in pf_src
    assert "if (mode == 6)" in glue_src


def test_direct_qsa_tile_topk_sof_split_and_kv_blk_sc_coherency() -> None:
    """Guard against intra-kernel out_gids RAW hazard and Path-1 kv_blk_sc / kv_tail_bf16 invariants."""
    repo = Path(__file__).resolve().parents[2]
    kdir = repo / "vllm_gaudi" / "ops" / "hpu_direct" / "kernels"

    # tile_topk MUST run in 2 SOF-fenced launches: mode=0 (out_gids) -> mode=1 (out_slots),
    # and mode=1 MUST resolve physical slots with shift/mask + 64-lane vector bursts (no software gid / gpb).
    topk_src = (kdir / "direct_qsa_idx_tile_topk.c").read_text(encoding="utf-8")
    qsa_pf_src = (repo / "vllm_gaudi" / "ops" / "hpu_direct" / "direct_qsa_prefill.cpp").read_text(encoding="utf-8")
    assert "if (mode == 1)" in topk_src
    assert "gid >> 5" in topk_src
    assert "v_i32_st_tnsr((int5){base, ti, 0, 0, 0}, out_slots, slot_v)" in topk_src
    assert "l_res.srfs[6] = 1u;" in qsa_pf_src
    assert "plan.add_tpc_grid(l_res, {tk_topk})" in qsa_pf_src

    # kv_blk_sc writers MUST NOT issue dirty SW_FLUSH or st_tnsr_sqz on kv_blk_sc,
    # MUST write cols 0..3 via VPU v_f32_st_tnsr_partial(..., 3, 0), and MUST write col 4 via s_i32_st_g.
    for wname in ("direct_decode_scatter_fp8.c", "direct_qsa_prefill_kv_fp8_blk.c"):
        wsrc = (kdir / wname).read_text(encoding="utf-8")
        assert "SW_FLUSH" not in wsrc, f"{wname} must not dirty-flush kv_blk_sc"
        assert "v_f32_st_tnsr_sqz(" not in wsrc, f"{wname} must not call v_f32_st_tnsr_sqz on kv_blk_sc"
        assert "kv_def_sc" not in wsrc, f"{wname} must not depend on legacy kv_def_sc floor"
        assert ", kv_blk_sc, sc_v, 3, 0)" in wsrc
        assert "{4, phys_blk, 0, 0, 0}, kv_blk_sc)" in wsrc

    # All kv_blk_sc readers run strictly after SOF-fenced writers + 0x0A/0x0E D-cache invalidation:
    # they MUST use L0D-cached vector loads on cols 0..3 (no SW_L0CS bypass, no scalar s_f32_ld_g),
    # MUST NOT use ternary d_bcast_lane64 (which tpc-clang miscompiles by dropping 0x81/0x83),
    # and Decode gather/sdpa_v2 MUST fast-skip col 4 scalar loads on invariant-sealed historical blocks!
    decode_readers = (
        "direct_qsa_decode_gather_kv_fp8.c",
        "direct_qsa_decode_mme_softmax_fp8.c",
        "direct_qsa_decode_sdpa_v2_fp8.c",
    )
    for rname in (*decode_readers, "direct_qsa_gather_kv_fp8_blk.c"):
        rsrc = (kdir / rname).read_text(encoding="utf-8")
        assert "v_f32_ld_tnsr_b(" in rsrc and "kv_blk_sc)" in rsrc, (
            f"{rname} must load kv_blk_sc via L0D-cached v_f32_ld_tnsr_b"
        )
        assert "kv_blk_sc, SW_L0CS" not in rsrc, f"{rname} must not bypass L0D with SW_L0CS on read-only kv_blk_sc"
        assert "? d_bcast_lane64" not in rsrc, f"{rname} must not use ternary d_bcast_lane64"
        assert "s_f32_ld_g" not in rsrc or "kv_blk_sc" not in "".join(
            ln for ln in rsrc.splitlines() if "s_f32_ld_g" in ln
        ), f"{rname} must not use scalar s_f32_ld_g on kv_blk_sc"
        if rname in decode_readers:
            assert "kv_tail_bf16" in rsrc, f"{rname} must read open blocks from kv_tail_bf16"
            assert "{4, phys_blk, 0, 0, 0}, kv_blk_sc))" in rsrc
    assert "blk_idx < cur_sealed_blk_lim" in (kdir / "direct_qsa_decode_gather_kv_fp8.c").read_text(encoding="utf-8")
    assert "blk_idx < sealed_blk_lim" in (kdir / "direct_qsa_decode_sdpa_v2_fp8.c").read_text(encoding="utf-8")

    # C++ TpcTensorSpec bindings on kv_blk_sc MUST bind width 8 with l0cd=true on writers (preventing 256B L0D
    # false-sharing across 32B block rows) and l0cd=false (default) on SOF-fenced read-only gather/SDPA launches,
    # and Direct Decode Unified FP8 MUST skip k_mrope_kv_ (mode 1) in favor of fused 24-core k_mrope_kv_fp8_.
    dec_cpp = (repo / "vllm_gaudi" / "ops" / "hpu_direct" / "direct_qwen4_decode.cpp").read_text(encoding="utf-8")
    pf_cpp = (repo / "vllm_gaudi" / "ops" / "hpu_direct" / "direct_qwen4_prefill.cpp").read_text(encoding="utf-8")
    assert "if (lw.qsa_kv_is_fp8) {\n    const uint64_t tail_addr" in dec_cpp
    assert "} else {\n    TpcKernelLaunch lkv;\n    lkv.kernel_addr = k_mrope_kv_;" in dec_cpp
    assert "{lw.qsa_kv_blk_sc, TpcDtype::FP32, {8, lw.qsa_num_blks_p1, 1, 1, 1}, {}, 2, 0, true}" in dec_cpp
    assert "{lw.qsa_kv_blk_sc, TpcDtype::FP32, {8, lw.qsa_num_blks_p1, 1, 1, 1}, {}, 2}" in dec_cpp
    assert "{8, lw.qsa_num_blks_p1, 1, 1, 1}, {}, 2, 0, true}" in pf_cpp or "{8, num_blks_p1, 1, 1, 1}, {}, 2, 0, true}" in pf_cpp
    assert "{kv_blk_sc_addr, TpcDtype::FP32, {8, num_blks_p1, 1, 1, 1}, {}, 2}" in qsa_pf_src
    assert "{sc_addr, TpcDtype::FP32, {8, n_blks_p1, 1, 1, 1}, {}, 2, 0, true}" in qsa_pf_src


def test_path1_python_fp8_kv_unaligned_multiturn_and_pad_isolation() -> None:
    """Verify Bug #1 fix & Path-1 lossless BF16 active-tail ring across unaligned multi-turn continuations."""
    import torch.nn as nn
    from vllm_gaudi.models.qwen4_moe import (
        HpuQwen4MoeQSAAttention,
        _save_qsa_unified_fp8_kv_path1,
        seal_qsa_open_tail_blocks,
    )

    torch.manual_seed(42)
    block_size = 128
    num_blks = 8  # block 0 = null, blocks 1..6 = usable, block 7 (slots 896..1023) = _PAD_BLOCK_ID
    total_slots = num_blks * block_size
    num_kvh = 2
    head_dim = 256
    num_q_heads = 4

    k_cache = torch.zeros((total_slots, num_kvh, head_dim), dtype=torch.float8_e4m3fn)
    v_cache = torch.zeros((total_slots, num_kvh, head_dim), dtype=torch.float8_e4m3fn)
    kv_blk_sc = torch.zeros((num_blks + 1, 8), dtype=torch.float32)
    kv_tail = torch.zeros((65, block_size, 2, num_kvh * head_dim), dtype=torch.bfloat16)

    # Full 326-token conversation KV ground truth (block 6: [0..127], block 5: [128..255], block 2: [256..325]).
    # Intentionally choose pb_last (2) < pb_first (6) with same block parity (col 0 & col 2 -> slot 7)
    # to verify continuation read of kv_tail[7] happens strictly before open-tail write of kv_tail[7]!
    k_all = torch.randn((326, num_kvh, head_dim), dtype=torch.bfloat16) * 1.5
    v_all = torch.randn((326, num_kvh, head_dim), dtype=torch.bfloat16) * 1.5
    # Inject a 12x outlier spike in Turn 2's [70..127] continuation of block 6!
    k_all[95, 0, 17] = torch.tensor(48.0, dtype=torch.bfloat16)
    v_all[111, 1, 63] = torch.tensor(-52.0, dtype=torch.bfloat16)

    bt = torch.tensor([[6, 5, 2, 0]], dtype=torch.int32)
    req_tids = [3]  # col 0 -> slot 7, col 1 -> slot 8, col 2 -> slot 7

    # Turn 1: write 70 real tokens [0..69] to block 6 + 1 null-block slot (0) + 57 _PAD_BLOCK_ID slots (896..952)
    # carrying huge 1e4 garbage that MUST be strictly ignored.
    t1_real_slots = torch.arange(6 * block_size, 6 * block_size + 70, dtype=torch.long)
    t1_pad_slots = torch.cat([
        torch.tensor([0], dtype=torch.long),
        torch.arange(7 * block_size, 7 * block_size + 57, dtype=torch.long),
    ])
    t1_slots = torch.cat([t1_real_slots, t1_pad_slots])
    t1_k = torch.cat([k_all[:70], torch.full((58, num_kvh, head_dim), 1e4, dtype=torch.bfloat16)], dim=0)
    t1_v = torch.cat([v_all[:70], torch.full((58, num_kvh, head_dim), -1e4, dtype=torch.bfloat16)], dim=0)
    t1_lpos = torch.cat([torch.arange(0, 70, dtype=torch.int32), torch.full((58,), -1, dtype=torch.int32)]).unsqueeze(0)

    _save_qsa_unified_fp8_kv_path1(
        k_cache, v_cache, t1_slots, t1_k, t1_v, kv_blk_sc,
        kv_tail_bf16=kv_tail, qsa_block_table=bt, logical_pos=t1_lpos,
        req_tail_ids=req_tids, block_size=block_size,
    )

    # Null block 0 and _PAD_BLOCK_ID (block 7) MUST remain completely untouched.
    assert float(k_cache[:block_size].float().abs().max().item()) == 0.0
    assert float(k_cache[7 * block_size:].float().abs().max().item()) == 0.0
    assert float(kv_blk_sc[0].abs().max().item()) == 0.0
    assert float(kv_blk_sc[7].abs().max().item()) == 0.0
    # Open block 6 MUST be tagged with tail_slot = 1 + (3 << 1) + 0 = 7 and hold bit-exact BF16 in kv_tail!
    assert int(kv_blk_sc.view(torch.int32)[6, 4].item()) == 7
    assert torch.equal(kv_tail[7, :70, 0].view(70, num_kvh, head_dim), k_all[:70])
    assert torch.equal(kv_tail[7, :70, 1].view(70, num_kvh, head_dim), v_all[:70])

    # Lightweight stub exercising _dense_causal_from_paged_kv lossless BF16 overlay on open block 2.
    attn_stub = HpuQwen4MoeQSAAttention.__new__(HpuQwen4MoeQSAAttention)
    nn.Module.__init__(attn_stub)
    attn_stub.num_kv_heads = num_kvh
    attn_stub._key_cache = k_cache
    attn_stub._value_cache = v_cache
    attn_stub._kv_block_scales = kv_blk_sc
    attn_stub._kv_tail_bf16 = kv_tail
    attn_stub._cached_block_size = block_size

    def _exact_ref_sdpa(q_t: torch.Tensor, k_t: torch.Tensor, v_t: torch.Tensor, bias_t: torch.Tensor) -> torch.Tensor:
        rep = q_t.shape[1] // k_t.shape[1]
        kr = k_t.repeat_interleave(rep, dim=1).float()
        vr = v_t.repeat_interleave(rep, dim=1).float()
        sc = (head_dim ** -0.5)
        scores = torch.matmul(q_t.float(), kr.transpose(-1, -2)) * sc + bias_t.float()
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, vr).to(q_t.dtype)

    attn_stub._sdpa = _exact_ref_sdpa
    q_t1 = torch.randn((1, 4, num_q_heads, head_dim), dtype=torch.bfloat16)
    lp_q1 = torch.tensor([[66, 67, 68, 69]], dtype=torch.int32)
    out_path1_t1 = attn_stub._dense_causal_from_paged_kv(
        q_t1, k_cache, v_cache, bt[:, :1], lp_q1, block_size,
    )
    # Compare against pure lossless BF16 KV cache (must match 100% bit-for-bit on open block!).
    k_bf16_ref = torch.zeros((total_slots, num_kvh, head_dim), dtype=torch.bfloat16)
    v_bf16_ref = torch.zeros((total_slots, num_kvh, head_dim), dtype=torch.bfloat16)
    k_bf16_ref[t1_real_slots] = k_all[:70]
    v_bf16_ref[t1_real_slots] = v_all[:70]
    out_bf16_t1 = attn_stub._dense_causal_from_paged_kv(
        q_t1, k_bf16_ref, v_bf16_ref, bt[:, :1], lp_q1, block_size,
    )
    assert torch.equal(out_path1_t1, out_bf16_t1)

    # Turn 2: unaligned continuation of 256 tokens starting at lpos_start = 70 ([70..325]),
    # completing block 6 ([70..127] with 12x outlier), filling block 5 ([128..255]), opening block 2 ([256..325]).
    t2_slots = torch.cat([
        torch.arange(6 * block_size + 70, 7 * block_size, dtype=torch.long),
        torch.arange(5 * block_size, 6 * block_size, dtype=torch.long),
        torch.arange(2 * block_size, 2 * block_size + 70, dtype=torch.long),
    ])
    t2_lpos = torch.arange(70, 326, dtype=torch.int32).unsqueeze(0)
    _save_qsa_unified_fp8_kv_path1(
        k_cache, v_cache, t2_slots, k_all[70:], v_all[70:], kv_blk_sc,
        kv_tail_bf16=kv_tail, qsa_block_table=bt, logical_pos=t2_lpos,
        req_tail_ids=req_tids, block_size=block_size,
    )

    # Sealed blocks 6 and 5 MUST have col 4 == 0; open block 2 (col 2, even parity) MUST have col 4 == 7.
    assert int(kv_blk_sc.view(torch.int32)[6, 4].item()) == 0
    assert int(kv_blk_sc.view(torch.int32)[5, 4].item()) == 0
    assert int(kv_blk_sc.view(torch.int32)[2, 4].item()) == 7

    # Reference single-shot 326-token prefill [0..325] MUST match sealed blocks 6 & 5 bit-for-bit!
    k_ref_f8 = torch.zeros_like(k_cache)
    v_ref_f8 = torch.zeros_like(v_cache)
    sc_ref = torch.zeros_like(kv_blk_sc)
    tail_ref = torch.zeros_like(kv_tail)
    all_slots = torch.cat([t1_real_slots, t2_slots])
    all_lpos = torch.arange(0, 326, dtype=torch.int32).unsqueeze(0)
    _save_qsa_unified_fp8_kv_path1(
        k_ref_f8, v_ref_f8, all_slots, k_all, v_all, sc_ref,
        kv_tail_bf16=tail_ref, qsa_block_table=bt, logical_pos=all_lpos,
        req_tail_ids=req_tids, block_size=block_size,
    )
    for sealed_pb in (6, 5):
        sl = slice(sealed_pb * block_size, (sealed_pb + 1) * block_size)
        assert torch.equal(k_cache[sl].view(torch.uint8), k_ref_f8[sl].view(torch.uint8))
        assert torch.equal(v_cache[sl].view(torch.uint8), v_ref_f8[sl].view(torch.uint8))
        assert torch.equal(kv_blk_sc[sealed_pb, :4], sc_ref[sealed_pb, :4])

    # Finally, seal_qsa_open_tail_blocks([2]) for APC release MUST seal block 2 (col 4 -> 0).
    wrap = nn.Module()
    wrap.add_module("qsa", attn_stub)
    seal_qsa_open_tail_blocks(wrap, [2])
    assert int(kv_blk_sc.view(torch.int32)[2, 4].item()) == 0
    assert bool((kv_blk_sc[2, :4] > 0).all().item())


def test_qwen4_tail_id_fifo_allocator_and_apc_seal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 32-slot FIFO recycling delays reuse by 32 lifetimes and APC release seals open blocks."""
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner
    import vllm_gaudi.models.qwen4_moe as q4_mod

    sealed_calls: list[list[int]] = []
    monkeypatch.setattr(q4_mod, "seal_qsa_open_tail_blocks", lambda _m, blks: sealed_calls.append(list(blks)))

    runner = HPUModelRunner.__new__(HPUModelRunner)
    runner._qwen4_tail_free_list = list(range(31, -1, -1))
    runner._qwen4_req_to_tail_id = {}
    runner._qwen4_req_tail_blks = {}
    runner._qwen4_unified_fp8_kv = True
    runner._qwen4_direct_adapter = None
    runner._PAD_BLOCK_ID = 999
    runner.model = SimpleNamespace()

    t0 = runner._get_or_alloc_qwen4_tail_id("req-0", [0, 12, 999, 15])
    t1 = runner._get_or_alloc_qwen4_tail_id("req-1", [20])
    assert (t0, t1) == (0, 1)
    # Null block 0 and _PAD_BLOCK_ID 999 are excluded from tracked tail blocks.
    assert runner._qwen4_req_tail_blks["req-0"] == [12, 15]

    runner._release_qwen4_tail_id("req-0", seal_for_apc=True)
    assert sealed_calls == [[12, 15]]
    # Next allocation MUST pop 2 (FIFO), NOT immediately reuse 0 (LIFO)!
    t2 = runner._get_or_alloc_qwen4_tail_id("req-2", [30])
    assert t2 == 2
    assert runner._qwen4_tail_free_list[0] == 0


def test_direct_native_eligibility_and_stage0_guardrail(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Bug #3 unified Direct-Native eligibility check and explicit Stage 0 RuntimeError guardrail."""
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner
    from vllm_gaudi.models.qwen4_moe import HpuQwen4MoeModel
    from vllm_gaudi.ops import hpu_direct

    monkeypatch.setattr(hpu_direct, "is_available", lambda: True)
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_ENGINE", "1")
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_PREFILL", "1")
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_NATIVE_WEIGHTS", "1")
    monkeypatch.delenv("VLLM_HPU_PREFILL_CHUNK_CAP", raising=False)

    def _make_runner(**overrides) -> HPUModelRunner:
        r = HPUModelRunner.__new__(HPUModelRunner)
        r.is_qwen4 = True
        r.parallel_config = SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1)
        r.lora_config = None
        r.max_model_len = 1048576
        r.model_config = SimpleNamespace(
            max_model_len=1048576,
            hf_config=SimpleNamespace(vision_config=SimpleNamespace(deepstack_visual_indexes=None)),
        )
        r.scheduler_config = SimpleNamespace(max_num_batched_tokens=8320, max_num_seqs=12)
        r.speculative_config = SimpleNamespace(num_speculative_tokens=2)
        for k, v in overrides.items():
            setattr(r, k, v)
        return r

    assert _make_runner()._can_enable_qwen4_direct_native() is True
    # Reject max_model_len > 1M
    assert _make_runner(max_model_len=2097152)._can_enable_qwen4_direct_native() is False
    # Reject max_num_seqs > 16
    assert _make_runner(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8320, max_num_seqs=24)
    )._can_enable_qwen4_direct_native() is False
    # Reject num_spec > 3
    assert _make_runner(
        speculative_config=SimpleNamespace(num_speculative_tokens=4)
    )._can_enable_qwen4_direct_native() is False
    # Reject deepstack visual indexes
    assert _make_runner(
        model_config=SimpleNamespace(
            max_model_len=524288,
            hf_config=SimpleNamespace(vision_config=SimpleNamespace(deepstack_visual_indexes=[8, 16])),
        )
    )._can_enable_qwen4_direct_native() is False
    # Reject max_num_batched_tokens > 32768
    assert _make_runner(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=65536, max_num_seqs=8)
    )._can_enable_qwen4_direct_native() is False
    # Reject PLE_MODE=cpu/disk across BOTH runtime & direct_native checks
    monkeypatch.setenv("VLLM_QWEN4_PLE_MODE", "cpu")
    assert _make_runner()._can_enable_qwen4_direct_runtime() is False
    assert _make_runner()._can_enable_qwen4_direct_native() is False
    monkeypatch.setenv("VLLM_QWEN4_PLE_MODE", "auto")
    assert _make_runner()._can_enable_qwen4_direct_runtime() is True

    # Verify explicit RuntimeError if direct_native_weights=True and _try_direct_forward returns None.
    import vllm_gaudi.models.qwen4_moe as q4_mod

    monkeypatch.setattr(q4_mod, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None))
    m = HpuQwen4MoeModel.__new__(HpuQwen4MoeModel)
    m._direct_adapter = SimpleNamespace(direct_native_weights=True)
    m._try_direct_forward = lambda **_kw: None
    with pytest.raises(RuntimeError, match="Direct-Native weights are active"):
        m.forward(
            input_ids=torch.zeros(4, dtype=torch.int32),
            positions=torch.zeros(4, dtype=torch.int32),
        )


def test_qwen4_tail_exhaustion_sentinel_and_boundary_only_apc_candidates() -> None:
    """Verify >32 active requests fall back to tid=-2 (never colliding with tid=0) and boundary-only APC seal tracking."""
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    runner = HPUModelRunner.__new__(HPUModelRunner)
    runner._qwen4_tail_free_list = list(range(31, -1, -1))
    runner._qwen4_req_to_tail_id = {}
    runner._qwen4_req_tail_blks = {}
    runner._qwen4_unified_fp8_kv = True
    runner._PAD_BLOCK_ID = 999

    tids = [runner._get_or_alloc_qwen4_tail_id(f"req-{i}") for i in range(32)]
    assert tids == list(range(32))
    assert runner._qwen4_tail_free_list == []

    # 33rd concurrent request MUST get -2 (direct FP8 sentinel), NEVER 0 (which is owned by req-0)!
    t_overflow = runner._get_or_alloc_qwen4_tail_id("req-32", [42], replace_blks=True)
    assert t_overflow == -2
    runner._release_qwen4_tail_id("req-32", seal_for_apc=True)
    assert runner._qwen4_tail_free_list == []

    # Verify boundary-only APC candidate selection including async-spec K=2 backshift:
    bt_row = torch.tensor([11, 22, 33], dtype=torch.int32)
    # Non-boundary step (124..126 with K=2 -> lo=122, hi=126 < 127): zero candidates!
    assert runner._qwen4_boundary_seal_cand_blks(bt_row, 3, 124, 126, 2, 128) == []
    # Straddling 127..128 (126..128 with K=2): captures completed block 0 (phys 11), NOT partial block 1 (phys 22)!
    assert runner._qwen4_boundary_seal_cand_blks(bt_row, 3, 126, 128, 2, 128) == [11]
    # Async-spec optimistic shift (129..131 with K=2 -> actual HPU lpos0 could be 127): still captures block 0 (phys 11)!
    assert runner._qwen4_boundary_seal_cand_blks(bt_row, 3, 129, 131, 2, 128) == [11]
    # Once past K-backshift window (130..132 with K=2 -> lo=128 >= 128, HPU v==0 already sealed block 0): zero candidates!
    assert runner._qwen4_boundary_seal_cand_blks(bt_row, 3, 130, 132, 2, 128) == []
    # replace_blks=True clears prior step's candidate once moved past boundary:
    runner._get_or_alloc_qwen4_tail_id("req-0", [11], replace_blks=True)
    assert runner._qwen4_req_tail_blks["req-0"] == [11]
    runner._get_or_alloc_qwen4_tail_id("req-0", [], replace_blks=True)
    assert runner._qwen4_req_tail_blks["req-0"] == []


def test_hpu_worker_hybrid_fp8_apc_post_unify_memory_sizing():
    """Verify hybrid APC FP8 KV sizing accounts for post-unification page scaling & fixed reserves."""
    from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec
    from vllm_gaudi.v1.worker.hpu_worker import _compute_post_unify_hybrid_real_attn_bytes

    worker_src = (
        Path(__file__).resolve().parents[2]
        / "vllm_gaudi"
        / "v1"
        / "worker"
        / "hpu_worker.py"
    ).read_text(encoding="utf-8")

    # 1. Fixed Qwen4 post-KV reserves (Direct runtime + 178.75 MiB BF16 tail ring) must be subtracted
    #    BEFORE the hybrid (padded_page / total_real) factor is applied.
    idx_tail_ring = worker_src.index("qsa_tail_ring_bytes = 11 * 65 * 128 * 2 * 512 * 2")
    idx_hybrid_factor = worker_src.index("gdn_scales_with_blocks = not compact_gdn or self.cache_config.enable_prefix_caching")
    assert idx_tail_ring < idx_hybrid_factor
    assert "total_real = real_attn + qsa_comp_per_page + real_mamba" in worker_src

    # 2. Execute `_compute_post_unify_hybrid_real_attn_bytes` directly against real AttentionSpec & MLAAttentionSpec:
    #    block_size=1152 (9x128), num_kv_heads=2, head_size=256, float8_e4m3fn -> 1.125 MiB pre-unify,
    #    scaled 2x to 2.25 MiB (2304 tok = 18x128) against Mamba padded_page=2.25 MiB.
    padded_page = int(2.25 * (1024**2))
    fp8_spec = AttentionSpec(
        block_size=1152,
        num_kv_heads=2,
        head_size=256,
        dtype=torch.float8_e4m3fn,
    )
    assert fp8_spec.real_page_size_bytes == int(1.125 * (1024**2))
    real_attn = _compute_post_unify_hybrid_real_attn_bytes(fp8_spec, padded_page, use_mla=False)
    assert real_attn == padded_page

    mla_spec = MLAAttentionSpec(
        block_size=1152,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8_e4m3",
    )
    assert _compute_post_unify_hybrid_real_attn_bytes(mla_spec, padded_page, use_mla=False) == mla_spec.real_page_size_bytes

    # 3. Verify arithmetic ensures actual HPU allocation fits safely inside post-reserve available HBM:
    avail_after_fixed = int(52.19 * (1024**3))
    real_mamba = int(2.078125 * (1024**2))   # 2.078 MiB GDN state
    qsa_comp = int(real_attn * 0.068)
    factor = padded_page / (real_attn + qsa_comp + real_mamba)
    adjusted_avail = int(avail_after_fixed * factor)
    num_blocks = adjusted_avail // (11 * padded_page)  # 11 Attention layers in widest group
    actual_hpu_bytes = (
        num_blocks * (11 * real_attn + 11 * qsa_comp)
        + (num_blocks + 1) * (10 * real_mamba)
    )
    assert actual_hpu_bytes < avail_after_fixed


def test_p2_single_stage_moe_chain_and_multiseq_gdn_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Phase 13 P2.3 single-stage MoE, P2.2 async prefill chaining, HC 720, and multi-seq GDN safety."""
    repo = Path(__file__).resolve().parents[2]
    hdir = repo / "vllm_gaudi" / "ops" / "hpu_direct"
    kdir = hdir / "kernels"

    # 1. Multi-seq GDN output buffer MUST NOT alias h_gdn_v, and h_ple_aux MUST allocate per-seq 64B slots.
    pf_cpp = (hdir / "direct_qwen4_prefill.cpp").read_text(encoding="utf-8")
    assert "hm_.h_attn_out = hm_.h_gdn_v" not in pf_cpp
    assert "hm_.h_attn_out = alloc(T * 4096ull * 2ull);" in pf_cpp
    assert "align256_u64(T * 4096ull * 2ull) * 3ull" in pf_cpp
    assert "hm_.h_ple_aux       = alloc(64ull * 64ull);" in pf_cpp

    # 2. P2.3 Single-Stage 48 MiB SRAM Fused MoE kernel sub_base + HBM scratch savings.
    sw_c = (kdir / "direct_moe_swiglu_flat.c").read_text(encoding="utf-8")
    w2_c = (kdir / "direct_moe_w2_scatter_flat.c").read_text(encoding="utf-8")
    assert "int sub_base)" in sw_c and "const int ar = r - sub_base;" in sw_c
    assert "int sub_base)" in w2_c and "const int ar = r - sub_base;" in w2_c

    moe_hpp = (hdir / "direct_moe_prefill.hpp").read_text(encoding="utf-8")
    moe_cpp = (hdir / "direct_moe_prefill.cpp").read_text(encoding="utf-8")
    assert 'std::getenv("VLLM_QWEN4_MOE_SINGLE_STAGE")' in moe_hpp
    assert "build_single_stage_plans(" in moe_cpp
    assert "build_two_stage_plan(" in moe_cpp

    # 3. P2.2 submit_chain_async zero-drain chaining + pdma_h2d_from_stage_unlocked async drain + HC T_slot=720.
    rt_hpp = (hdir / "direct_runtime.hpp").read_text(encoding="utf-8")
    rt_cpp = (hdir / "direct_runtime.cpp").read_text(encoding="utf-8")
    dense_cpp = (hdir / "direct_fp8_dense.cpp").read_text(encoding="utf-8")
    assert "struct DirectChainSink" in rt_hpp
    assert (
        "void DirectRuntime::pdma_h2d_from_stage_unlocked(uint64_t dst_dev, uint64_t bytes) {\n"
        "  wait_all_async_unlocked();"
    ) in rt_cpp
    assert "const bool use_dual = (T > 720u);" in dense_cpp
    assert "slots[p].s_di_raw   = slots[p].s_up_raw + uint64_t(T_slot) * kHyperH;" in dense_cpp

    serve_sh = (repo / "examples" / "serve_qwen4_35b_a3b_gaudi2.sh").read_text(encoding="utf-8")
    assert 'VLLM_QWEN4_MOE_SINGLE_STAGE="${VLLM_QWEN4_MOE_SINGLE_STAGE:-0}"' in serve_sh
    assert 'VLLM_QWEN4_PREFILL_CHAIN="${VLLM_QWEN4_PREFILL_CHAIN:-1}"' in serve_sh
    assert 'VLLM_QWEN4_GDN_SCAN4="${VLLM_QWEN4_GDN_SCAN4:-0}"' in serve_sh

    # 3b. P2-A3 0-LUT 4-chunk associative parallel prefix scan for DirectSramGdnPrefill.
    gdn_hpp = (hdir / "direct_gdn_prefill.hpp").read_text(encoding="utf-8")
    gdn_cpp = (hdir / "direct_gdn_prefill.cpp").read_text(encoding="utf-8")
    tr_c = (kdir / "direct_gdn_tree_upd.c").read_text(encoding="utf-8")
    s4_c = (kdir / "direct_gdn_state_upd_scan4.c").read_text(encoding="utf-8")
    assert 'std::getenv("VLLM_QWEN4_GDN_SCAN4")' in gdn_hpp
    assert "direct_gdn_tree_upd.o" in gdn_cpp and "direct_gdn_state_upd_scan4.o" in gdn_cpp
    assert "SW_LINEAR" not in (tr_c.split("void main", 1)[1])
    assert "SW_LINEAR" not in (s4_c.split("void main", 1)[1])

    # 4. If _vllm_qwen4_direct C++ extension is built, verify dynamic required_scratch_bytes reduction (>1 GiB @ 32K!).
    from vllm_gaudi.ops import hpu_direct

    ext = hpu_direct.load_direct_ext() if hpu_direct.is_available() else None
    if ext is not None:
        monkeypatch.delenv("VLLM_QWEN4_MOE_SINGLE_STAGE", raising=False)
        b8k_def = int(ext.DirectQwen4PrefillEngine.required_scratch_bytes(8192))
        monkeypatch.setenv("VLLM_QWEN4_MOE_SINGLE_STAGE", "0")
        b8k_2st = int(ext.DirectQwen4PrefillEngine.required_scratch_bytes(8192))
        b32k_2st = int(ext.DirectQwen4PrefillEngine.required_scratch_bytes(32768))
        assert b8k_def == b8k_2st
        monkeypatch.setenv("VLLM_QWEN4_MOE_SINGLE_STAGE", "1")
        b8k_1st = int(ext.DirectQwen4PrefillEngine.required_scratch_bytes(8192))
        b32k_1st = int(ext.DirectQwen4PrefillEngine.required_scratch_bytes(32768))
        assert (b8k_2st - b8k_1st) > 300 * 1024 * 1024
        assert (b32k_2st - b32k_1st) > 1024 * 1024 * 1024


def _hpu_silicon_available() -> bool:
    try:
        import habana_frameworks.torch.core as htcore  # noqa: F401
        return bool(hasattr(torch, "hpu") and torch.hpu.is_available())
    except Exception:
        return False


def test_direct_prefill_compaction_over_limit_warning_and_mock_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Direct Prefill 1D multi-seq compaction enters when sum(ql_i) <= cap and logs warning_once when sum(ql_i) > cap."""
    import vllm_gaudi.models.qwen4_moe as q4_mod
    from vllm_gaudi.models.qwen4_moe import HpuQwen4MoeModel
    from vllm_gaudi.ops import hpu_direct

    monkeypatch.setattr(q4_mod, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    monkeypatch.setattr(hpu_direct, "tensor_device_ptr", lambda t: int(t.data_ptr()))
    monkeypatch.setattr(torch, "hpu", SimpleNamespace(synchronize=lambda: None), raising=False)

    class _FakeDev:
        type = "hpu"

    class _FakeDirectPrefillSeq:
        def __init__(self) -> None:
            self.tok_offset = 0
            self.tok_len = 0
            self.lpos_start = 0
            self.has_init = False
            self.max_blks = 0
            self.active_blks = 0
            self.qsa_bt_row = 0
            self.shadow_bt_row = 0
            self.gdn_load_slots = [0, 0, 0, 0]
            self.gdn_store_slots = [0, 0, 0, 0]
            self.qsa_load_slot = 0
            self.qsa_store_slot = 0
            self.ple_load_slot = 0
            self.ple_store_slot = 0
            self.ple_has_init = False
            self.req_tail_id = -1
            self.snap_tok_len = 0
            self.snap_ckpt_base = 0

    class _FakeDirectPrefillStepArgs:
        def __init__(self) -> None:
            self.T = 0
            self.is_mrope3 = False
            self.use_inputs_embeds = False
            self.return_multi_hidden = True
            self.input_ids = 0
            self.inputs_embeds = 0
            self.positions = 0
            self.slot_mapping = 0
            self.fp8_slot_mapping = 0
            self.sample_hidden_out = 0
            self.multi_hidden_out = 0
            self.seqs = []

    captured: list[_FakeDirectPrefillStepArgs] = []
    warnings: list[tuple] = []
    monkeypatch.setattr(q4_mod.logger, "warning_once", lambda msg, *args: warnings.append((msg, *args)))

    H = 16
    hc = 4
    ptr_to_tensor: dict[int, torch.Tensor] = {}
    orig_empty = torch.empty
    orig_zeros = torch.zeros

    def _track_empty(*args, **kwargs):
        kwargs.pop("device", None)
        t = orig_empty(*args, **kwargs)
        ptr_to_tensor[int(t.data_ptr())] = t
        return t

    def _track_zeros(*args, **kwargs):
        kwargs.pop("device", None)
        t = orig_zeros(*args, **kwargs)
        ptr_to_tensor[int(t.data_ptr())] = t
        return t

    monkeypatch.setattr(torch, "empty", _track_empty)
    monkeypatch.setattr(torch, "zeros", _track_zeros)

    def _fake_run_prefill_step(pargs: _FakeDirectPrefillStepArgs) -> None:
        captured.append(pargs)
        s_t = ptr_to_tensor[pargs.sample_hidden_out]
        m_t = ptr_to_tensor[pargs.multi_hidden_out]
        for si, s in enumerate(pargs.seqs):
            val = float(si + 1)
            s_t[s.tok_offset : s.tok_offset + s.tok_len].fill_(val)
            m_t[s.tok_offset : s.tok_offset + s.tok_len].fill_(val * 10.0)

    model = HpuQwen4MoeModel.__new__(HpuQwen4MoeModel)
    model.config = SimpleNamespace(hidden_size=H, hc_count=hc)
    model._return_mtp_multi_hidden = True
    model._layer_gdn_gid = [0]
    model._ple_refs = {}
    model._direct_mid_snaps = None
    model._direct_adapter = SimpleNamespace(
        prefill_engine=object(),
        max_prefill_tokens=16384,
        unified_fp8_kv=True,
        ext=SimpleNamespace(
            DirectPrefillSeq=_FakeDirectPrefillSeq,
            DirectPrefillStepArgs=_FakeDirectPrefillStepArgs,
        ),
        run_prefill_step=_fake_run_prefill_step,
    )

    # 1. Padded 2D batch [2, 8192] = 16384 tokens > cap=12288, but real_tokens = 8192 + 2048 = 10240 <= 12288:
    #    MUST enter Direct Prefill with compacted T=10240 and scatter back to [0:8192] & [8192:10240]!
    model._direct_adapter.max_prefill_tokens = 12288
    bsz, target_seq = 2, 8192
    num_tokens = bsz * target_seq
    meta_ok = SimpleNamespace(
        is_prompt=True,
        qsa_block_table=orig_zeros((bsz, 64), dtype=torch.int32),
        qsa_logical_positions=orig_zeros((bsz, target_seq), dtype=torch.int32),
        slot_mapping=orig_zeros((num_tokens,), dtype=torch.int64),
        ple_query_lens_cpu=torch.tensor([8192, 2048], dtype=torch.int32),
        qsa_context_lens_cpu=torch.tensor([0, 0], dtype=torch.int32),
        ple_load_slots_cpu=torch.tensor([[1, 2]], dtype=torch.int32),
        ple_store_slots_cpu=torch.tensor([[1, 2]], dtype=torch.int32),
    )
    out = model._try_direct_forward(
        input_ids=torch.arange(num_tokens, dtype=torch.int32),
        positions=torch.arange(num_tokens * 3, dtype=torch.int32).view(3, num_tokens),
        inputs_embeds=None,
        deepstack_input_embeds=None,
        attn_metadata=meta_ok,
        num_tokens=num_tokens,
        device=_FakeDev(),
    )
    assert out is not None and len(warnings) == 0
    sample_out, (multi_out,) = out
    assert len(captured) == 1
    assert captured[0].T == 10240
    assert [s.tok_offset for s in captured[0].seqs] == [0, 8192]
    assert [s.tok_len for s in captured[0].seqs] == [8192, 2048]
    assert sample_out.shape == (16384, H) and multi_out.shape == (16384, hc * H)
    assert bool((sample_out[:8192] == 1.0).all().item())
    assert bool((sample_out[8192 : 8192 + 2048] == 2.0).all().item())
    assert bool((sample_out[8192 + 2048 :] == 0.0).all().item())
    assert bool((multi_out[8192 : 8192 + 2048] == 20.0).all().item())

    # 2. When real_tokens = 8192 + 6144 = 14336 > cap=12288: MUST log warning_once and return None!
    meta_over = SimpleNamespace(
        **{
            **meta_ok.__dict__,
            "ple_query_lens_cpu": torch.tensor([8192, 6144], dtype=torch.int32),
        }
    )
    out_over = model._try_direct_forward(
        input_ids=torch.arange(num_tokens, dtype=torch.int32),
        positions=torch.arange(num_tokens * 3, dtype=torch.int32).view(3, num_tokens),
        inputs_embeds=None,
        deepstack_input_embeds=None,
        attn_metadata=meta_over,
        num_tokens=num_tokens,
        device=_FakeDev(),
    )
    assert out_over is None
    assert len(warnings) == 1
    assert warnings[0][1:] == (14336, 16384, 12288)


def test_silicon_direct_prefill_multiseq_8192_2048_compaction_parity() -> None:
    """Silicon parity: Target Direct Prefill uneven [8192, 2048] (bsz=2, target_seq=8192) vs independent [1, 8192] + [1, 2048]."""
    if not _hpu_silicon_available():
        pytest.skip("HPU silicon not available")
    from vllm_gaudi.ops import hpu_direct

    if not hpu_direct.is_available():
        pytest.skip("hpu_direct C++ extension not available")
    ext = hpu_direct.load_direct_ext()
    if ext is None:
        pytest.skip("_vllm_qwen4_direct extension not built")

    import vllm_gaudi.models.qwen4_moe as q4_mod
    from vllm_gaudi.models.qwen4_moe import HpuQwen4MoeModel

    device = torch.device("hpu")
    torch.manual_seed(202612)
    ptr = lambda t: int(hpu_direct.tensor_device_ptr(t))

    vocab_size = 2048
    max_pos = 32768
    num_kv_blocks = 160  # block 0 null, blocks 1..158 usable (64 + 16 = 80 needed), block 159 pad
    block_size = 128
    num_slots = 16
    num_tail_slots = 17
    keep: list[torch.Tensor] = []

    def _alloc_f8(shape: tuple[int, ...], scale: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
        bf = (torch.randn(shape, dtype=torch.float32) * scale).clamp(-1.0, 1.0).to(device=device, dtype=torch.bfloat16)
        w_f8 = bf.to(torch.float8_e4m3fn).contiguous()
        w_sc = torch.full((shape[0],), 1.0 / 64.0, dtype=torch.float32, device=device)
        keep.extend([w_f8, w_sc])
        return w_f8, w_sc

    def _make_hc(has_inj: bool) -> object:
        hc_w = ext.DirectHcWeights()
        nw = torch.ones((8192,), dtype=torch.bfloat16, device=device)
        w_di, s_di = _alloc_f8((320, 8192), 0.02)
        if not has_inj:
            s_di[256:].zero_()
        else:
            s_di[260:].zero_()
        w_up, s_up = _alloc_f8((8192, 256), 0.02)
        negk = (s_up * -184.6649652337873).to(torch.bfloat16).contiguous()
        keep.extend([nw, negk])
        hc_w.norm_w_p1 = ptr(nw)
        hc_w.w_di_fp8 = ptr(w_di)
        hc_w.w_di_sc = ptr(s_di)
        hc_w.w_up_fp8 = ptr(w_up)
        hc_w.w_up_sc = ptr(s_up)
        hc_w.w_up_sc_negk_bf = ptr(negk)
        return hc_w

    def _fill_moe(lw: object) -> None:
        w_rs, s_rs = _alloc_f8((1408, 2048), 0.03)
        s_rs[1281:].zero_()
        w_dn, s_dn = _alloc_f8((2048, 512), 0.03)
        w13 = (torch.randn((256, 2048, 1024), dtype=torch.bfloat16, device=device) * 0.05).to(torch.float8_e4m3fn).contiguous()
        s13 = torch.full((256, 1024), 1.0 / 64.0, dtype=torch.float32, device=device)
        s13_bf = s13.to(torch.bfloat16).contiguous()
        w2 = (torch.randn((256, 512, 2048), dtype=torch.bfloat16, device=device) * 0.05).to(torch.float8_e4m3fn).contiguous()
        s2 = torch.full((256, 2048), 1.0 / 64.0, dtype=torch.float32, device=device)
        s2_bf = s2.to(torch.bfloat16).contiguous()
        keep.extend([w13, s13, s13_bf, w2, s2, s2_bf])
        lw.moe_w_rt_se_fp8 = ptr(w_rs)
        lw.moe_w_rt_se_sc = ptr(s_rs)
        lw.moe_w_se_dn_fp8 = ptr(w_dn)
        lw.moe_w_se_dn_sc = ptr(s_dn)
        lw.moe_w13_fp8_t = ptr(w13)
        lw.moe_w13_sc = ptr(s13)
        lw.moe_w13_sc_bf = ptr(s13_bf)
        lw.moe_w2_fp8_t = ptr(w2)
        lw.moe_w2_sc = ptr(s2)
        lw.moe_w2_sc_bf = ptr(s2_bf)

    # Mutable state caches (reset identically between batched run and independent reference runs)
    gdn_conv_st = torch.zeros((num_slots, 3, 8192), dtype=torch.bfloat16, device=device)
    gdn_ssm_st = torch.zeros((num_slots, 32, 128, 128), dtype=torch.bfloat16, device=device)
    qsa_kc = torch.zeros((num_kv_blocks * block_size, 2, 256), dtype=torch.float8_e4m3fn, device=device)
    qsa_vc = torch.zeros((num_kv_blocks * block_size, 2, 256), dtype=torch.float8_e4m3fn, device=device)
    qsa_bsc = torch.zeros((num_kv_blocks + 1, 8), dtype=torch.float32, device=device)
    qsa_tail = torch.zeros((num_tail_slots, block_size, 2, 512), dtype=torch.bfloat16, device=device)
    qsa_comp = torch.zeros((num_kv_blocks + 1, 32, 128), dtype=torch.bfloat16, device=device)
    qsa_rk = torch.zeros((num_slots, 4, 128), dtype=torch.bfloat16, device=device)
    qsa_rp = torch.zeros((num_slots, 4, 3), dtype=torch.int32, device=device)

    lw0 = ext.DirectLayerWeights()
    lw0.is_qsa = False
    lw0.attn_hc = _make_hc(True)
    lw0.mlp_hc = _make_hc(True)
    w_qb, s_qb = _alloc_f8((12416, 2048), 0.03)
    s_qb[12352:].zero_()
    w_go, s_go = _alloc_f8((2048, 4096), 0.03)
    g_cw = (torch.randn((4, 8192), dtype=torch.float32, device=device) * 0.05).contiguous()
    g_cb = torch.zeros((1,), dtype=torch.float32, device=device)
    g_dec = torch.full((32,), -0.25, dtype=torch.float32, device=device)
    g_dtb = torch.zeros((32,), dtype=torch.float32, device=device)
    g_nw = torch.ones((128,), dtype=torch.float32, device=device)
    keep.extend([g_cw, g_cb, g_dec, g_dtb, g_nw])
    lw0.gdn_w_qkvz_ba_fp8 = ptr(w_qb)
    lw0.gdn_w_qkvz_ba_sc = ptr(s_qb)
    lw0.gdn_w_out_fp8 = ptr(w_go)
    lw0.gdn_w_out_sc = ptr(s_go)
    lw0.gdn_conv_w_t = ptr(g_cw)
    lw0.gdn_conv_bias = ptr(g_cb)
    lw0.gdn_g_decay = ptr(g_dec)
    lw0.gdn_dt_bias = ptr(g_dtb)
    lw0.gdn_norm_w = ptr(g_nw)
    lw0.gdn_conv_state = ptr(gdn_conv_st)
    lw0.gdn_ssm_state = ptr(gdn_ssm_st)
    lw0.gdn_st_len = 3
    lw0.gdn_num_slots = num_slots
    lw0.gdn_gid = 0
    lw0.gdn_has_bias = False
    lw0.gdn_ssm_is_bf16 = True
    lw0.gdn_gate_is_sigmoid = True
    _fill_moe(lw0)

    lw1 = ext.DirectLayerWeights()
    lw1.is_qsa = True
    lw1.attn_hc = _make_hc(True)
    lw1.mlp_hc = _make_hc(True)
    w_qi, s_qi = _alloc_f8((9856, 2048), 0.03)
    w_qo, s_qo = _alloc_f8((2048, 4096), 0.03)
    qn = torch.zeros((256,), dtype=torch.bfloat16, device=device)
    kn = torch.zeros((256,), dtype=torch.bfloat16, device=device)
    iqn = torch.zeros((128,), dtype=torch.bfloat16, device=device)
    ikn = torch.zeros((128,), dtype=torch.bfloat16, device=device)
    keep.extend([qn, kn, iqn, ikn])
    lw1.qsa_w_qkv_idx_fp8 = ptr(w_qi)
    lw1.qsa_w_qkv_idx_sc = ptr(s_qi)
    lw1.qsa_w_o_fp8 = ptr(w_qo)
    lw1.qsa_w_o_sc = ptr(s_qo)
    lw1.qsa_q_norm_w = ptr(qn)
    lw1.qsa_k_norm_w = ptr(kn)
    lw1.qsa_idx_qn_w = ptr(iqn)
    lw1.qsa_idx_kn_w = ptr(ikn)
    lw1.qsa_key_cache = ptr(qsa_kc)
    lw1.qsa_value_cache = ptr(qsa_vc)
    lw1.qsa_comp_cache = ptr(qsa_comp)
    lw1.qsa_raw_ring = ptr(qsa_rk)
    lw1.qsa_pos_ring = ptr(qsa_rp)
    lw1.qsa_num_kv_slots = num_kv_blocks * block_size
    lw1.qsa_num_blks_p1 = num_kv_blocks + 1
    lw1.qsa_num_ring_slots = num_slots
    lw1.qsa_kv_is_fp8 = True
    lw1.qsa_kv_blk_sc = ptr(qsa_bsc)
    lw1.qsa_kv_tail_bf16 = ptr(qsa_tail)
    lw1.qsa_num_tail_slots = num_tail_slots
    _fill_moe(lw1)

    embed_w = (torch.randn((vocab_size, 2048), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
    theta = torch.arange(max_pos, dtype=torch.float32, device=device).unsqueeze(1) * 0.01
    freqs = theta.expand(max_pos, 32)
    cos_sin = torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1).contiguous()
    keep.extend([embed_w, cos_sin])

    cfg = ext.DirectQwen4ModelConfig()
    cfg.num_layers = 2
    cfg.vocab_size = vocab_size
    cfg.max_pos = max_pos
    cfg.mrope_sec_h = 11
    cfg.mrope_sec_w = 10
    cfg.rms_norm_eps = 1e-6
    cfg.fp8_max = 224.0
    cfg.embed_tokens = ptr(embed_w)
    cfg.cos_sin_cache = ptr(cos_sin)
    cfg.final_hc = _make_hc(False)
    cfg.layers = [lw0, lw1]

    rt = hpu_direct.get_runtime()
    kdir = str(hpu_direct.kernel_build_dir())
    # Set max_prefill_tokens = 12288 (< padded 2 * 8192 = 16384, >= compacted 8192 + 2048 = 10240!)
    max_pf_toks = 12288
    need_bytes = int(ext.DirectQwen4PrefillEngine.required_scratch_bytes(max_pf_toks))
    scratch = torch.empty((need_bytes,), dtype=torch.uint8, device=device)
    torch.hpu.synchronize()
    pf_eng = ext.DirectQwen4PrefillEngine(rt, kdir, cfg, ptr(scratch), need_bytes, max_pf_toks)
    pf_eng.prewarm_prefill_mme_shapes()

    orig_pp = q4_mod.get_pp_group
    q4_mod.get_pp_group = lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True)
    try:
        model = HpuQwen4MoeModel.__new__(HpuQwen4MoeModel)
        model.config = SimpleNamespace(hidden_size=2048, hc_count=4)
        model._return_mtp_multi_hidden = True
        model._layer_gdn_gid = [0]
        model._ple_refs = {}
        model._direct_mid_snaps = None
        model._direct_adapter = SimpleNamespace(
            ext=ext,
            prefill_engine=pf_eng,
            max_prefill_tokens=max_pf_toks,
            unified_fp8_kv=True,
            run_prefill_step=lambda pargs: pf_eng.run_prefill_step(pargs),
        )

        def _reset_caches() -> None:
            for t in (gdn_conv_st, gdn_ssm_st, qsa_bsc, qsa_tail, qsa_comp, qsa_rk, qsa_rp):
                t.zero_()
            qsa_kc.view(torch.uint8).zero_()
            qsa_vc.view(torch.uint8).zero_()
            torch.hpu.synchronize()

        ql0, ql1 = 8192, 2048
        ids0 = torch.randint(1, vocab_size, (ql0,), dtype=torch.int32, device=device)
        ids1 = torch.randint(1, vocab_size, (ql1,), dtype=torch.int32, device=device)
        ids_pad = torch.full((ql0 - ql1,), 777, dtype=torch.int32, device=device)
        pos0 = torch.arange(ql0, dtype=torch.int32, device=device).unsqueeze(0).repeat(3, 1)
        pos1 = torch.arange(ql1, dtype=torch.int32, device=device).unsqueeze(0).repeat(3, 1)
        pos_pad = torch.full((3, ql0 - ql1), -1, dtype=torch.int32, device=device)

        bt0 = torch.arange(1, 65, dtype=torch.int32, device=device)  # blocks 1..64
        bt1_full = torch.cat([
            torch.arange(65, 81, dtype=torch.int32, device=device),  # blocks 65..80
            torch.zeros((48,), dtype=torch.int32, device=device),
        ])
        slots0 = torch.arange(1 * block_size, 65 * block_size, dtype=torch.int64, device=device)
        slots1 = torch.arange(65 * block_size, 81 * block_size, dtype=torch.int64, device=device)
        slots_pad = torch.full((ql0 - ql1,), -1, dtype=torch.int64, device=device)

        # 1. Batched uneven [8192, 2048] inside [2, 8192] (num_tokens = 16384 > max_prefill_tokens = 12288)
        _reset_caches()
        ids_bat = torch.cat([ids0, ids1, ids_pad], dim=0)
        pos_bat = torch.cat([pos0, pos1, pos_pad], dim=1).contiguous()
        qsa_pos_bat = torch.stack([
            torch.arange(ql0, dtype=torch.int32, device=device),
            torch.cat([torch.arange(ql1, dtype=torch.int32, device=device), torch.full((ql0 - ql1,), -1, dtype=torch.int32, device=device)]),
        ], dim=0)
        bt_bat = torch.stack([bt0, bt1_full], dim=0)
        slots_bat = torch.cat([slots0, slots1, slots_pad], dim=0)
        meta_bat = SimpleNamespace(
            is_prompt=True,
            qsa_block_table=bt_bat,
            qsa_logical_positions=qsa_pos_bat,
            slot_mapping=slots_bat,
            ple_query_lens_cpu=torch.tensor([ql0, ql1], dtype=torch.int32),
            qsa_context_lens_cpu=torch.tensor([0, 0], dtype=torch.int32),
            ple_load_slots_cpu=torch.tensor([[1, 2]], dtype=torch.int32),
            ple_store_slots_cpu=torch.tensor([[1, 2]], dtype=torch.int32),
            qsa_req_tail_ids_cpu=torch.tensor([0, 1], dtype=torch.int32),
        )
        res_bat = model._try_direct_forward(
            input_ids=ids_bat,
            positions=pos_bat,
            inputs_embeds=None,
            deepstack_input_embeds=None,
            attn_metadata=meta_bat,
            num_tokens=2 * ql0,
            device=device,
        )
        assert res_bat is not None
        samp_bat, (mult_bat,) = res_bat
        torch.hpu.synchronize()
        kc_bat = qsa_kc.view(torch.uint8).cpu().clone()
        vc_bat = qsa_vc.view(torch.uint8).cpu().clone()
        comp_bat = qsa_comp.cpu().clone()
        ssm_bat = gdn_ssm_st[:3].cpu().clone()

        # 2. Independent single-sequence runs: [1, 8192] then [1, 2048]
        _reset_caches()
        meta_s0 = SimpleNamespace(
            is_prompt=True,
            qsa_block_table=bt0.unsqueeze(0),
            qsa_logical_positions=torch.arange(ql0, dtype=torch.int32, device=device).unsqueeze(0),
            slot_mapping=slots0,
            ple_query_lens_cpu=torch.tensor([ql0], dtype=torch.int32),
            qsa_context_lens_cpu=torch.tensor([0], dtype=torch.int32),
            ple_load_slots_cpu=torch.tensor([[1]], dtype=torch.int32),
            ple_store_slots_cpu=torch.tensor([[1]], dtype=torch.int32),
            qsa_req_tail_ids_cpu=torch.tensor([0], dtype=torch.int32),
        )
        res_s0 = model._try_direct_forward(
            input_ids=ids0,
            positions=pos0,
            inputs_embeds=None,
            deepstack_input_embeds=None,
            attn_metadata=meta_s0,
            num_tokens=ql0,
            device=device,
        )
        assert res_s0 is not None
        samp_s0, (mult_s0,) = res_s0

        meta_s1 = SimpleNamespace(
            is_prompt=True,
            qsa_block_table=bt1_full.unsqueeze(0),
            qsa_logical_positions=torch.arange(ql1, dtype=torch.int32, device=device).unsqueeze(0),
            slot_mapping=slots1,
            ple_query_lens_cpu=torch.tensor([ql1], dtype=torch.int32),
            qsa_context_lens_cpu=torch.tensor([0], dtype=torch.int32),
            ple_load_slots_cpu=torch.tensor([[2]], dtype=torch.int32),
            ple_store_slots_cpu=torch.tensor([[2]], dtype=torch.int32),
            qsa_req_tail_ids_cpu=torch.tensor([1], dtype=torch.int32),
        )
        res_s1 = model._try_direct_forward(
            input_ids=ids1,
            positions=pos1,
            inputs_embeds=None,
            deepstack_input_embeds=None,
            attn_metadata=meta_s1,
            num_tokens=ql1,
            device=device,
        )
        assert res_s1 is not None
        samp_s1, (mult_s1,) = res_s1
        torch.hpu.synchronize()

        # Bit-exact parity (max_diff == 0.0, cos == 1.0) across both sequences' active spans & states!
        for b_sl, r_t in (
            (samp_bat[:ql0], samp_s0[:ql0]),
            (samp_bat[ql0 : ql0 + ql1], samp_s1[:ql1]),
            (mult_bat[:ql0], mult_s0[:ql0]),
            (mult_bat[ql0 : ql0 + ql1], mult_s1[:ql1]),
        ):
            bf = b_sl.cpu().double()
            rf = r_t.cpu().double()
            max_diff = float((bf - rf).abs().max().item())
            cos = float(torch.nn.functional.cosine_similarity(bf.reshape(1, -1), rf.reshape(1, -1)).item())
            assert max_diff == 0.0 and abs(cos - 1.0) < 1e-11
            assert torch.equal(b_sl.cpu(), r_t.cpu())
        assert bool((samp_bat[ql0 + ql1 :].cpu().float().abs().max().item()) == 0.0)
        assert torch.equal(kc_bat[1 * block_size : 81 * block_size], qsa_kc.view(torch.uint8)[1 * block_size : 81 * block_size].cpu())
        assert torch.equal(vc_bat[1 * block_size : 81 * block_size], qsa_vc.view(torch.uint8)[1 * block_size : 81 * block_size].cpu())
        assert torch.equal(comp_bat[1:81], qsa_comp[1:81].cpu())
        assert torch.equal(ssm_bat[1:3], gdn_ssm_st[1:3].cpu())
    finally:
        q4_mod.get_pp_group = orig_pp


@pytest.mark.parametrize("device_str", ["cpu", "hpu"])
def test_mtp_prefill_fast_16k_slicing_and_multiseq_parity(
    device_str: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HpuQwen4MoeMTP.forward_qwen4_prefill_fast [1, <=8192] slicing parity on T=16384 and bsz=3 [8192, 2048, 512]."""
    if device_str == "hpu" and not _hpu_silicon_available():
        pytest.skip("HPU silicon not available")
    import vllm.distributed.parallel_state as ps

    if ps._TP is None:
        monkeypatch.setattr(ps, "_TP", SimpleNamespace(rank_in_group=0, world_size=1))
    device = torch.device(device_str)
    import torch.nn as nn
    import torch.nn.functional as F
    from vllm_gaudi.models.qwen4_moe import (
        HpuGatedResidual,
        HpuGemmaRMSNorm,
        HpuQSAIndexer,
        HpuQwen4MoeMTP,
        HpuQwen4MoeMultiTokenPredictor,
        HpuQwen4MoeQSAAttention,
    )
    from vllm_gaudi.ops import hpu_direct

    is_hpu = device_str == "hpu"
    torch.manual_seed(20261225)
    if is_hpu:
        H, hc, hc_lr = 2048, 4, 32
        n_heads, n_kv, hd = 8, 2, 256
        idx_heads, idx_hd, ratio, budget = 6, 128, 4, 2048
    else:
        H, hc, hc_lr = 32, 2, 8
        n_heads, n_kv, hd = 4, 2, 16
        idx_heads, idx_hd, ratio, budget = 1, 8, 4, 512
    block_size = 128
    num_blocks = 264  # block 0 null, blocks 1..262 usable, block 263 pad
    num_slots = 8
    num_tail_slots = 17

    class _DummyRotary(nn.Module):
        def __init__(self, rotary_dim: int, mrope_sec: list[int], max_pos: int = 32768) -> None:
            super().__init__()
            self.rotary_dim = rotary_dim
            self.head_size = hd
            self.is_neox_style = True
            self.mrope_interleaved = True
            self.mrope_section = list(mrope_sec)
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
            t = torch.arange(max_pos, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            self.register_buffer("cos_sin_cache", torch.cat([freqs.cos(), freqs.sin()], dim=-1), persistent=False)

        def _match_cos_sin_cache_dtype(self, query: torch.Tensor) -> torch.Tensor:
            return self.cos_sin_cache.to(device=query.device, dtype=query.dtype)

    class _MiniLinear(nn.Module):
        def __init__(self, in_f: int, out_f: int) -> None:
            super().__init__()
            self.lin = nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor):
            return self.lin(x), None

    class _MiniMLP(nn.Module):
        def __init__(self, hidden: int) -> None:
            super().__init__()
            self.w1 = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.w2 = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w2(F.silu(self.w1(x)))

    class _MiniLayer(nn.Module):
        def __init__(self, attn, mlp, hc_attn, hc_mlp) -> None:
            super().__init__()
            self.self_attn = attn
            self.mlp = mlp
            self.attn_hyper_connection = hc_attn
            self.mlp_hyper_connection = hc_mlp

    direct_qsa_adapter = None
    if is_hpu and hpu_direct.is_available() and hpu_direct.load_direct_ext() is not None:
        ext = hpu_direct.load_direct_ext()
        rt = hpu_direct.get_runtime()
        kdir = str(hpu_direct.kernel_build_dir())
        direct_qsa_adapter = SimpleNamespace(
            qsa_prefill=ext.DirectSramQsaPrefill(rt, kdir),
            decode_engine=SimpleNamespace(mark_sram_weights_dirty=lambda: None),
        )

    def _build_mtp() -> HpuQwen4MoeMTP:
        mrope_sec = [11, 11, 10] if is_hpu else [2, 1, 1]
        cfg = SimpleNamespace(
            hidden_size=H,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=hd,
            indexer_n_heads=idx_heads,
            indexer_kv_heads=1,
            indexer_head_dim=idx_hd,
            indexer_compress_ratio=ratio,
            indexer_budget=budget,
            hc_count=hc,
            hc_lowrank=hc_lr,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            rope_scaling={"mrope_section": mrope_sec, "mrope_interleaved": True},
        )
        rotary = _DummyRotary(rotary_dim=64 if is_hpu else idx_hd, mrope_sec=mrope_sec).to(device)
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
        if not is_hpu:
            attn.indexer._use_packed_layout = False
        attn._key_cache = torch.zeros((num_blocks * block_size, n_kv, hd), dtype=torch.float8_e4m3fn, device=device)
        attn._value_cache = torch.zeros((num_blocks * block_size, n_kv, hd), dtype=torch.float8_e4m3fn, device=device)
        attn._kv_block_scales = torch.zeros((num_blocks + 1, 8), dtype=torch.float32, device=device)
        attn._kv_default_scales = None
        attn._kv_tail_bf16 = torch.zeros((num_tail_slots, block_size, 2, n_kv * hd), dtype=torch.bfloat16, device=device)
        attn.indexer.ensure_caches(
            num_kv_blocks=num_blocks,
            block_size=block_size,
            num_state_slots=num_slots,
            device=device,
            dtype=torch.bfloat16,
        )

        hc_attn = HpuGatedResidual(
            hc_count=hc, hidden_size=H, hc_lowrank=hc_lr, rms_norm_eps=1e-6,
            params_dtype=torch.bfloat16, use_mix=True, use_combine=True,
        )
        hc_mlp = HpuGatedResidual(
            hc_count=hc, hidden_size=H, hc_lowrank=hc_lr, rms_norm_eps=1e-6,
            params_dtype=torch.bfloat16, use_mix=True, use_combine=True,
        )
        hc_mix = HpuGatedResidual(
            hc_count=hc, hidden_size=H, hc_lowrank=hc_lr, rms_norm_eps=1e-6,
            params_dtype=torch.bfloat16, use_mix=True, use_combine=False,
        )
        layer = _MiniLayer(attn, _MiniMLP(H), hc_attn, hc_mlp)

        mtp_model = HpuQwen4MoeMultiTokenPredictor.__new__(HpuQwen4MoeMultiTokenPredictor)
        nn.Module.__init__(mtp_model)
        mtp_model.config = cfg
        mtp_model.hidden_size = H
        mtp_model.hc_count = hc
        mtp_model.num_mtp_layers = 1
        mtp_model.embed_tokens = nn.Embedding(512, H, dtype=torch.bfloat16)
        mtp_model.pre_fc_norm_embedding = HpuGemmaRMSNorm(H, eps=1e-6, dtype=torch.bfloat16)
        mtp_model.pre_fc_norm_hidden = HpuGemmaRMSNorm(hc * H, eps=1e-6, dtype=torch.bfloat16)
        mtp_model.fc_embedding = nn.Linear(H, H, bias=False, dtype=torch.bfloat16)
        mtp_model.fc_hidden = nn.Linear(H, H, bias=False, dtype=torch.bfloat16)
        mtp_model.layers = nn.ModuleList([layer])
        mtp_model.hyper_connection_mixer = hc_mix
        mtp_model._caches_prepared = True
        mtp_model._gdn_cache_group_id_cpu = 0
        mtp_model._qsa_rotary_ref = rotary
        mtp_model._draft_ring_scratch_base = 4

        mtp = HpuQwen4MoeMTP.__new__(HpuQwen4MoeMTP)
        nn.Module.__init__(mtp)
        mtp.model = mtp_model
        mtp._direct_adapter = direct_qsa_adapter
        mtp._prefill_kv_only_impl = None
        mtp._prefill_kv_only_by_key = {}
        mtp.to(device)
        if is_hpu:
            # Enable torch.compile(backend="hpu_backend", dynamic=False) without cyclic child module!
            layer.__dict__["_orig_mod"] = layer
        return mtp

    with torch.no_grad():
        mtp_sliced = _build_mtp()
        for p in mtp_sliced.parameters():
            p.copy_(torch.randn(p.shape, dtype=torch.float32).mul(0.06).to(p.dtype).to(device))
        mtp_ref = _build_mtp()
        mtp_ref.load_state_dict(mtp_sliced.state_dict())

        def _reset_mtp_caches(m: HpuQwen4MoeMTP) -> None:
            a = m.model.layers[0].self_attn
            a._key_cache.view(torch.uint8).zero_()
            a._value_cache.view(torch.uint8).zero_()
            a._kv_block_scales.zero_()
            a._kv_tail_bf16.zero_()
            a.indexer._compressed_key_cache.zero_()
            a.indexer._raw_key_ring.zero_()
            a.indexer._rope_pos_ring.zero_()
            if is_hpu:
                torch.hpu.synchronize()

        # ---- Case 1: Single request T = 16384 (auto-sliced 8192 + 8192) vs two sequential 8192 runs ----
        _reset_mtp_caches(mtp_sliced)
        _reset_mtp_caches(mtp_ref)
        T16 = 16384
        # Use non-4-aligned and non-128-aligned continuation start cl_start = 70 to exercise BOTH
        # Path-1 BF16 active-tail ring continuation AND raw_ring/pos_ring state handoff across 8192 -> 8192!
        cl_start = 70
        n_blks_16 = (cl_start + T16 + block_size - 1) // block_size  # 129 blocks (1..129)
        bt_16 = torch.arange(1, 1 + n_blks_16, dtype=torch.int32, device=device).unsqueeze(0)
        ids_16 = torch.randint(0, 512, (1, T16), dtype=torch.int32, device=device)
        lpos_16 = torch.arange(cl_start, cl_start + T16, dtype=torch.int32, device=device)
        pos_16 = lpos_16.unsqueeze(0).repeat(3, 1).contiguous()
        hid_16 = (torch.randn((1, T16, hc * H), dtype=torch.bfloat16, device=device) * 0.15).contiguous()
        slots_16 = (1 * block_size + lpos_16.long()).contiguous()
        q_idx_1 = torch.tensor([[1]], dtype=torch.int32, device=device)

        # Seed initial [0..cl_start) prefix identically into both mtp_sliced & mtp_ref via [1, 128] bucket!
        ids_pre = F.pad(torch.randint(0, 512, (cl_start,), dtype=torch.int32, device=device), (0, 128 - cl_start), value=0).view(1, 128)
        lp_pre = F.pad(torch.arange(0, cl_start, dtype=torch.int32, device=device), (0, 128 - cl_start), value=-1)
        pos_pre = lp_pre.unsqueeze(0).repeat(3, 1).contiguous()
        hid_pre = F.pad((torch.randn((cl_start, hc * H), dtype=torch.bfloat16, device=device) * 0.15), (0, 0, 0, 128 - cl_start), value=0.0).view(1, 128, hc * H)
        sl_pre = F.pad(1 * block_size + torch.arange(0, cl_start, dtype=torch.int64, device=device), (0, 128 - cl_start), value=-1)
        for m_init in (mtp_sliced, mtp_ref):
            meta_pre = SimpleNamespace(
                is_prompt=True,
                qsa_block_table=bt_16,
                qsa_logical_positions=lp_pre.view(1, 128),
                slot_mapping=sl_pre,
                load_indices_tensor=q_idx_1,
                store_indices_tensor=q_idx_1,
                has_initial_states_p=torch.tensor([False], device=device),
                block_size=block_size,
                ple_query_lens_cpu=torch.tensor([cl_start], dtype=torch.int32),
                qsa_context_lens_cpu=torch.tensor([0], dtype=torch.int32),
                qsa_req_tail_ids_cpu=torch.tensor([2], dtype=torch.int32),
            )
            m_init.forward_qwen4_prefill_fast(
                ids_pre, pos_pre, hid_pre, torch.tensor([cl_start - 1], dtype=torch.long, device=device), meta_pre, skip_extra_drafts=True
            )
        mtp_sliced._prefill_kv_only_by_key.clear()

        # Run 16K in ONE call on mtp_sliced
        meta_16 = SimpleNamespace(
            is_prompt=True,
            qsa_block_table=bt_16,
            qsa_logical_positions=lpos_16.view(1, T16),
            slot_mapping=slots_16,
            load_indices_tensor=q_idx_1,
            store_indices_tensor=q_idx_1,
            has_initial_states_p=torch.tensor([True], device=device),
            block_size=block_size,
            ple_query_lens_cpu=torch.tensor([T16], dtype=torch.int32),
            qsa_context_lens_cpu=torch.tensor([cl_start], dtype=torch.int32),
            qsa_req_tail_ids_cpu=torch.tensor([2], dtype=torch.int32),
        )
        out_16 = mtp_sliced.forward_qwen4_prefill_fast(
            ids_16, pos_16, hid_16, torch.tensor([T16 - 1], dtype=torch.long, device=device), meta_16, skip_extra_drafts=False
        )
        assert out_16 is not None
        s_16, m_16 = out_16
        # Verify zero >8192 graph keys were compiled!
        assert all(k[0] == 1 and k[1] <= 8192 for k in mtp_sliced._prefill_kv_only_by_key)

        # Reference: two sequential [1, 8192] chunks on mtp_ref
        for c_idx, c_off in enumerate((0, 8192)):
            meta_c = SimpleNamespace(
                is_prompt=True,
                qsa_block_table=bt_16,
                qsa_logical_positions=lpos_16[c_off : c_off + 8192].view(1, 8192),
                slot_mapping=slots_16[c_off : c_off + 8192],
                load_indices_tensor=q_idx_1,
                store_indices_tensor=q_idx_1,
                has_initial_states_p=torch.tensor([True], device=device),
                block_size=block_size,
                ple_query_lens_cpu=torch.tensor([8192], dtype=torch.int32),
                qsa_context_lens_cpu=torch.tensor([cl_start + c_off], dtype=torch.int32),
                qsa_req_tail_ids_cpu=torch.tensor([2], dtype=torch.int32),
            )
            out_c = mtp_ref.forward_qwen4_prefill_fast(
                ids_16[:, c_off : c_off + 8192].contiguous(),
                pos_16[:, c_off : c_off + 8192].contiguous(),
                hid_16[:, c_off : c_off + 8192, :].contiguous(),
                torch.tensor([8191], dtype=torch.long, device=device),
                meta_c,
                skip_extra_drafts=(c_idx == 0),
            )
        assert out_c is not None
        s_ref16, m_ref16 = out_c
        if is_hpu:
            torch.hpu.synchronize()

        a_sl = mtp_sliced.model.layers[0].self_attn
        a_rf = mtp_ref.model.layers[0].self_attn
        assert torch.equal(a_sl._key_cache.view(torch.uint8).cpu(), a_rf._key_cache.view(torch.uint8).cpu())
        assert torch.equal(a_sl._value_cache.view(torch.uint8).cpu(), a_rf._value_cache.view(torch.uint8).cpu())
        assert torch.equal(a_sl._kv_block_scales.cpu(), a_rf._kv_block_scales.cpu())
        assert torch.equal(a_sl._kv_tail_bf16.cpu(), a_rf._kv_tail_bf16.cpu())
        assert torch.equal(a_sl.indexer._compressed_key_cache.cpu(), a_rf.indexer._compressed_key_cache.cpu())
        assert torch.equal(a_sl.indexer._raw_key_ring[1].cpu(), a_rf.indexer._raw_key_ring[1].cpu())
        assert torch.equal(a_sl.indexer._rope_pos_ring[1].cpu(), a_rf.indexer._rope_pos_ring[1].cpu())
        assert torch.equal(s_16.cpu(), s_ref16.cpu())
        assert torch.equal(m_16.cpu(), m_ref16.cpu())

        # ---- Case 2: Uneven multi-seq bsz=3 [8192, 2048, 512] + trailing -1 last_token_indices padding ----
        _reset_mtp_caches(mtp_sliced)
        _reset_mtp_caches(mtp_ref)
        mtp_sliced._prefill_kv_only_by_key.clear()

        qls = [8192, 2048, 512]
        seq_w = 8192
        max_blks_b3 = 64
        # Assign disjoint physical blocks: req 0 -> 1..64, req 1 -> 65..80, req 2 -> 81..84
        bt_rows = [
            torch.arange(1, 65, dtype=torch.int32, device=device),
            torch.cat([torch.arange(65, 81, dtype=torch.int32, device=device), torch.zeros((48,), dtype=torch.int32, device=device)]),
            torch.cat([torch.arange(81, 85, dtype=torch.int32, device=device), torch.zeros((60,), dtype=torch.int32, device=device)]),
        ]
        bt_b3 = torch.stack(bt_rows, dim=0)

        ids_rows, pos_cols, hid_rows, qp_rows, sl_rows = [], [], [], [], []
        single_inputs = []
        blk_bases = [1, 65, 81]
        for bi, ql in enumerate(qls):
            pad = seq_w - ql
            id_r = torch.randint(0, 512, (ql,), dtype=torch.int32, device=device)
            lp_r = torch.arange(ql, dtype=torch.int32, device=device)
            po_r = lp_r.unsqueeze(0).repeat(3, 1)
            hi_r = torch.randn((ql, hc * H), dtype=torch.bfloat16, device=device) * 0.15
            sl_r = blk_bases[bi] * block_size + lp_r.long()
            single_inputs.append((id_r, lp_r, po_r, hi_r, sl_r))

            ids_rows.append(F.pad(id_r, (0, pad), value=99))
            qp_rows.append(F.pad(lp_r, (0, pad), value=-1))
            pos_cols.append(F.pad(po_r, (0, pad), value=-1))
            hid_rows.append(F.pad(hi_r, (0, 0, 0, pad), value=7.0))
            sl_rows.append(F.pad(sl_r, (0, pad), value=-1))

        ids_b3 = torch.stack(ids_rows, dim=0).contiguous()
        pos_b3 = torch.cat(pos_cols, dim=1).contiguous()
        hid_b3 = torch.cat(hid_rows, dim=0).unsqueeze(0).contiguous()
        qp_b3 = torch.stack(qp_rows, dim=0).contiguous()
        sl_b3 = torch.cat(sl_rows, dim=0).contiguous()
        ld_b3 = torch.tensor([[1, 2, 3]], dtype=torch.int32, device=device)
        # Include trailing -1 padding from logits_rounding (4 slots for 3 active requests!)
        last_idx_b3 = torch.tensor([8191, seq_w + 2047, 2 * seq_w + 511, -1], dtype=torch.long, device=device)
        meta_b3 = SimpleNamespace(
            is_prompt=True,
            qsa_block_table=bt_b3,
            qsa_logical_positions=qp_b3,
            slot_mapping=sl_b3,
            load_indices_tensor=ld_b3,
            store_indices_tensor=ld_b3,
            has_initial_states_p=torch.tensor([False, False, False], device=device),
            block_size=block_size,
            ple_query_lens_cpu=torch.tensor(qls, dtype=torch.int32),
            qsa_context_lens_cpu=torch.tensor([0, 0, 0], dtype=torch.int32),
            qsa_req_tail_ids_cpu=torch.tensor([1, 2, 3], dtype=torch.int32),
        )
        out_b3 = mtp_sliced.forward_qwen4_prefill_fast(
            ids_b3, pos_b3, hid_b3, last_idx_b3, meta_b3, skip_extra_drafts=False
        )
        assert out_b3 is not None
        s_b3, m_b3 = out_b3
        assert s_b3.shape == (4, H) and m_b3.shape == (4, hc * H)
        assert not bool(torch.isnan(s_b3).any().item()) and not bool(torch.isnan(m_b3).any().item())
        # Verify zero bsz > 1 graph keys were compiled (only (1, 8192), (1, 2048), (1, 512))!
        compiled_shapes = {(k[0], k[1]) for k in mtp_sliced._prefill_kv_only_by_key}
        assert compiled_shapes == {(1, 8192), (1, 2048), (1, 512)}

        # Reference: 3 independent single-request runs [1, 8192], [1, 2048], [1, 512]
        ref_s_list, ref_m_list = [], []
        for bi, ql in enumerate(qls):
            id_r, lp_r, po_r, hi_r, sl_r = single_inputs[bi]
            st_1 = torch.tensor([[bi + 1]], dtype=torch.int32, device=device)
            meta_1 = SimpleNamespace(
                is_prompt=True,
                qsa_block_table=bt_rows[bi].unsqueeze(0),
                qsa_logical_positions=lp_r.view(1, ql),
                slot_mapping=sl_r,
                load_indices_tensor=st_1,
                store_indices_tensor=st_1,
                has_initial_states_p=torch.tensor([False], device=device),
                block_size=block_size,
                ple_query_lens_cpu=torch.tensor([ql], dtype=torch.int32),
                qsa_context_lens_cpu=torch.tensor([0], dtype=torch.int32),
                qsa_req_tail_ids_cpu=torch.tensor([bi + 1], dtype=torch.int32),
            )
            res_1 = mtp_ref.forward_qwen4_prefill_fast(
                id_r.view(1, ql),
                po_r.contiguous(),
                hi_r.view(1, ql, hc * H),
                torch.tensor([ql - 1], dtype=torch.long, device=device),
                meta_1,
                skip_extra_drafts=False,
            )
            assert res_1 is not None
            ref_s_list.append(res_1[0])
            ref_m_list.append(res_1[1])
        if is_hpu:
            torch.hpu.synchronize()

        # L40 KV cache, scales, tail ring, compressed key cache, and ring states MUST match 100% bit-for-bit!
        used_sl = slice(1 * block_size, 85 * block_size)
        assert torch.equal(a_sl._key_cache[used_sl].view(torch.uint8).cpu(), a_rf._key_cache[used_sl].view(torch.uint8).cpu())
        assert torch.equal(a_sl._value_cache[used_sl].view(torch.uint8).cpu(), a_rf._value_cache[used_sl].view(torch.uint8).cpu())
        assert torch.equal(a_sl._kv_block_scales[1:85].cpu(), a_rf._kv_block_scales[1:85].cpu())
        assert torch.equal(a_sl._kv_tail_bf16.cpu(), a_rf._kv_tail_bf16.cpu())
        if a_sl.indexer._compressed_key_cache.ndim == 3:
            assert torch.equal(a_sl.indexer._compressed_key_cache[1:85].cpu(), a_rf.indexer._compressed_key_cache[1:85].cpu())
        else:
            gpb = block_size // ratio
            assert torch.equal(
                a_sl.indexer._compressed_key_cache[1 * gpb : 85 * gpb].cpu(),
                a_rf.indexer._compressed_key_cache[1 * gpb : 85 * gpb].cpu(),
            )
        assert torch.equal(a_sl.indexer._raw_key_ring[1:4].cpu(), a_rf.indexer._raw_key_ring[1:4].cpu())
        assert torch.equal(a_sl.indexer._rope_pos_ring[1:4].cpu(), a_rf.indexer._rope_pos_ring[1:4].cpu())

        ref_s_cat = torch.cat(ref_s_list, dim=0).cpu()
        ref_m_cat = torch.cat(ref_m_list, dim=0).cpu()
        if is_hpu:
            assert torch.equal(s_b3[:3].cpu(), ref_s_cat)
            assert torch.equal(m_b3[:3].cpu(), ref_m_cat)
        else:
            assert torch.allclose(s_b3[:3].cpu().float(), ref_s_cat.float(), atol=1e-2, rtol=1e-2)
            assert torch.allclose(m_b3[:3].cpu().float(), ref_m_cat.float(), atol=1e-2, rtol=1e-2)


def test_hpu_model_runner_qwen4_multi_prefill_merge_and_bucketing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HPUModelRunner multi-request & >8K prefill merging, isolation, and bucketing."""
    import vllm_gaudi.v1.worker.hpu_model_runner as hmr
    from vllm_gaudi.v1.worker.hpu_model_runner import (
        BatchContents,
        BucketingFailedException,
        HPUModelRunner,
        merge_contents,
    )

    monkeypatch.setattr(
        hmr,
        "async_h2d_copy",
        lambda data, dtype=None, device=None, **kw: torch.as_tensor(
            data, dtype=dtype, device="cpu"
        ),
    )

    class _Strict8KBucketingManager:
        """Simulates default warmup bucketing manager limited to bs=1, max_query=8192."""

        def find_prompt_bucket(self, bs: int, seq: int, num_blocks: int) -> tuple[int, int, int]:
            if bs != 1 or seq > 8192:
                raise BucketingFailedException
            for bkt in (128, 512, 2048, 4096, 8192):
                if seq <= bkt:
                    return (1, bkt, num_blocks)
            raise BucketingFailedException

    def _make_bc(req_id: str, ql: int, cl: int = 0, finish: bool = True) -> BatchContents:
        n_blks = (cl + ql + 127) // 128
        return BatchContents(
            req_ids=[req_id],
            token_ids=[list(range(10, 10 + ql))],
            context_lens=[cl],
            prompt_lens=[cl + ql if finish else cl + ql + 4096],
            blocks=[list(range(1, 1 + n_blks))],
            logits_positions=[[ql - 1] if finish else []],
        )

    def _pack_batches(runner: HPUModelRunner, items: list[BatchContents]) -> list[BatchContents]:
        batches = [BatchContents()]
        for raw_bc in items:
            bc = BatchContents(
                req_ids=raw_bc.req_ids.copy(),
                token_ids=[t.copy() for t in raw_bc.token_ids],
                context_lens=raw_bc.context_lens.copy(),
                prompt_lens=raw_bc.prompt_lens.copy(),
                blocks=[b.copy() for b in raw_bc.blocks],
                logits_positions=[lp.copy() for lp in raw_bc.logits_positions],
            )
            if runner._can_merge_prefill_contents(batches[-1], bc):
                merge_contents(batches[-1], bc)
            else:
                batches.append(bc)
        return [b for b in batches if len(b.req_ids) > 0]

    runner = HPUModelRunner.__new__(HPUModelRunner)
    runner.is_qwen4 = True
    runner.is_kimi_k3 = False
    runner.use_prefix_caching = False
    runner.use_merged_prefill = False
    runner.num_mamba_like_layers = 30
    runner.max_num_seqs = 12
    runner.max_num_tokens = 32768
    runner.max_num_batched_tokens = 32768
    runner.prompt_max_batched_tokens = 32768
    runner.max_prefill_batch_size = 1
    runner.max_model_len = 262144
    runner.attn_block_size = 128
    runner.block_size = 128
    runner.interleaved_sliding_window = False
    runner.uses_mrope = False
    runner.logits_rounding = 1
    runner.pin_memory = False
    runner.mamba_split_prefill_graph = False
    runner.mamba_chunk_size = 128
    runner.cache_config = SimpleNamespace(mamba_block_size=128)
    runner.dtype = torch.bfloat16
    runner.device = torch.device("cpu")
    runner.profiler = SimpleNamespace(enabled=False)
    runner.bucketing_manager = _Strict8KBucketingManager()
    runner.get_dp_padding = lambda _x: 0
    runner._qsa_shadow_blks = 0
    runner._gemma4_mm_prefix = False
    runner._PAD_BLOCK_ID = 0
    runner._qwen4_tail_free_list = list(range(32))
    runner._qwen4_req_to_tail_id = {}
    runner._qwen4_req_tail_blks = {}
    runner._qwen4_direct_adapter = SimpleNamespace(
        prefill_engine=object(),
        max_prefill_tokens=32768,
    )
    runner.supports_mm_inputs = True
    monkeypatch.setattr(hmr, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))

    req_ids_all = [f"r{i}" for i in range(10)]
    runner.requests = {rid: SimpleNamespace(mm_features=[], mm_kwargs={}, mm_positions=[]) for rid in req_ids_all}
    runner._compact_gdn_group_ids = {0}
    runner._compact_gdn_group_offset = {0: 0}
    runner._compact_gdn_spec_width = 3
    runner._num_gdn_groups = 1
    runner._gdn_req_to_base_slot = {rid: i for i, rid in enumerate(req_ids_all)}
    runner.input_batch = SimpleNamespace(
        req_ids=req_ids_all,
        req_id_to_index={rid: i for i, rid in enumerate(req_ids_all)},
        num_computed_tokens_cpu=torch.zeros(len(req_ids_all), dtype=torch.int32),
        num_prompt_logprobs={},
        block_table=SimpleNamespace(block_tables=[object()]),
    )

    monkeypatch.setenv("VLLM_QWEN4_MULTI_PREFILL", "1")
    assert runner._qwen4_direct_prefill_merge_enabled() is True

    # 1. bs = 2, 3, 4 uneven lengths + context_lens > 0 (continuation / P1 sparse-prefix hit)
    runner.input_batch.num_computed_tokens_cpu[0] = 32768
    runner.input_batch.num_computed_tokens_cpu[1] = 0
    runner.input_batch.num_computed_tokens_cpu[2] = 8192
    runner.input_batch.num_computed_tokens_cpu[3] = 4096

    bcs_3 = [
        _make_bc("r0", ql=9000, cl=32768, finish=True),
        _make_bc("r1", ql=5000, cl=0, finish=False),
        _make_bc("r2", ql=2000, cl=8192, finish=True),
    ]
    packed_3 = _pack_batches(runner, bcs_3)
    assert len(packed_3) == 1
    assert packed_3[0].req_ids == ["r0", "r1", "r2"]

    pf_3 = runner._form_prefill_batch(packed_3[0])
    assert pf_3.request_ids == [["r0", "r1", "r2"]]
    # Exact target_bs=3 (non-power-of-2!), target_seq = round_up(9000, 128) = 9088
    assert tuple(pf_3.token_ids[0].shape) == (3, 9088)
    meta_3 = pf_3.attn_metadata[0]
    assert meta_3.qsa_context_lens_cpu.tolist() == [32768, 0, 8192]
    assert meta_3.ple_query_lens_cpu.tolist() == [9000, 5000, 2000]
    assert meta_3.has_initial_states_p.tolist() == [1, 0, 1]
    assert tuple(meta_3.qsa_block_table.shape)[0] == 3
    assert len(set(meta_3.qsa_req_tail_ids_cpu.tolist())) == 3
    # Finishing r0 (8999) and r2 (2*9088 + 1999); non-finishing r1 emits no logits
    assert pf_3.logits_requests == [["r0", "r2"]]
    assert pf_3.logits_indices[0].tolist() == [8999, 2 * 9088 + 1999]

    # Pure-text Direct Prefill skips PyTorch embed_input_ids even when padded 3*9088 or 4*9088 > max_num_tokens
    mm_in = runner._get_model_mm_inputs(
        pf_3.token_ids[0],
        pf_3.token_ids[0].shape[-1],
        SimpleNamespace(num_scheduled_tokens={"r0": 9000, "r1": 5000, "r2": 2000}),
        ["r0", "r1", "r2"],
    )
    assert mm_in == (None, None)

    bcs_4 = bcs_3 + [_make_bc("r3", ql=3000, cl=4096, finish=True)]
    packed_4 = _pack_batches(runner, bcs_4)
    assert len(packed_4) == 1 and len(packed_4[0].req_ids) == 4
    pf_4 = runner._form_prefill_batch(packed_4[0])
    assert tuple(pf_4.token_ids[0].shape) == (4, 9088)

    bcs_2 = bcs_3[:2]
    packed_2 = _pack_batches(runner, bcs_2)
    assert len(packed_2) == 1 and len(packed_2[0].req_ids) == 2
    pf_2 = runner._form_prefill_batch(packed_2[0])
    assert tuple(pf_2.token_ids[0].shape) == (2, 9088)

    # 2. Single request > 8192 (16384 and 32768) bypasses strict 8K bucketing_manager cleanly
    for big_ql in (16384, 32768):
        pf_big = runner._form_prefill_batch(_make_bc("r1", ql=big_ql, cl=0))
        assert tuple(pf_big.token_ids[0].shape) == (1, big_ql)

    # 3. Automatic split into 2nd batch when combined real tokens exceed max_prefill_tokens (32768)
    bcs_split = [
        _make_bc("r0", ql=16384, cl=0),
        _make_bc("r1", ql=12000, cl=0),  # 16384 + 12000 = 28384 <= 32768 -> merged!
        _make_bc("r2", ql=8192, cl=0),   # 28384 + 8192 = 36576 > 32768 -> 2nd batch!
        _make_bc("r3", ql=4096, cl=0),   # 8192 + 4096 = 12288 <= 32768 -> merged into 2nd batch!
    ]
    packed_split = _pack_batches(runner, bcs_split)
    assert [b.req_ids for b in packed_split] == [["r0", "r1"], ["r2", "r3"]]

    # 4. Multimodal & prompt_logprobs isolation while neighboring pure-text requests still merge
    runner.requests["r1"].mm_features = [object()]
    runner.input_batch.num_prompt_logprobs = {"r4": 5}
    bcs_iso = [
        _make_bc("r0", ql=1024),
        _make_bc("r1", ql=1024),  # multimodal -> isolated!
        _make_bc("r2", ql=1024),
        _make_bc("r3", ql=1024),  # merges with r2!
        _make_bc("r4", ql=1024),  # prompt_logprobs -> isolated!
        _make_bc("r5", ql=1024),
        _make_bc("r6", ql=1024),  # merges with r5!
    ]
    packed_iso = _pack_batches(runner, bcs_iso)
    assert [b.req_ids for b in packed_iso] == [["r0"], ["r1"], ["r2", "r3"], ["r4"], ["r5", "r6"]]
    runner.requests["r1"].mm_features = []
    runner.input_batch.num_prompt_logprobs = {}

    # 5. VLLM_QWEN4_MULTI_PREFILL=0 falls back to 1-request-per-batch serial splitting
    monkeypatch.setenv("VLLM_QWEN4_MULTI_PREFILL", "0")
    assert runner._qwen4_direct_prefill_merge_enabled() is False
    packed_off = _pack_batches(runner, bcs_3)
    assert [b.req_ids for b in packed_off] == [["r0"], ["r1"], ["r2"]]
    # Single >8K request still buckets cleanly even when VLLM_QWEN4_MULTI_PREFILL=0!
    pf_big_off = runner._form_prefill_batch(_make_bc("r0", ql=16384, cl=32768))
    assert tuple(pf_big_off.token_ids[0].shape) == (1, 16384)


def test_silicon_direct_fp8_dense_32k_multi_wave_parity() -> None:
    """Silicon parity: DirectFp8Dense multi-wave HC (3 waves @ 32K) and Dense/Prequant (2 waves @ 32K) match 4x8K bit-identically."""
    if not _hpu_silicon_available():
        pytest.skip("HPU silicon not available")
    from vllm_gaudi.ops import hpu_direct

    if not hpu_direct.is_available():
        pytest.skip("hpu_direct C++ extension not available")
    ext = hpu_direct.load_direct_ext()
    if ext is None:
        pytest.skip("_vllm_qwen4_direct extension not built")

    device = torch.device("hpu")
    torch.manual_seed(20261225)
    ptr = lambda t: int(hpu_direct.tensor_device_ptr(t))
    rt = hpu_direct.get_runtime()
    dense = ext.DirectFp8Dense(rt, str(hpu_direct.kernel_build_dir()))
    dense.prewarm_qwen4_prefill_shapes()

    T = 32768
    chunk = 8192

    # 1. HC combine_and_mix at T=32768 (3 waves: 11520 + 11520 + 9728) vs 4x8192 (1 wave each)
    hyper_init = (torch.randn((T, 8192), dtype=torch.bfloat16, device=device) * 0.2).contiguous()
    prev_out = (torch.randn((T, 2048), dtype=torch.bfloat16, device=device) * 0.2).contiguous()
    prev_inj = (torch.rand((T, 4), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    nw = torch.ones((8192,), dtype=torch.bfloat16, device=device)
    w_di = (torch.randn((320, 8192), dtype=torch.bfloat16, device=device) * 0.05).to(torch.float8_e4m3fn).contiguous()
    s_di = torch.full((320,), 1.0 / 64.0, dtype=torch.float32, device=device)
    s_di[260:].zero_()
    w_up = (torch.randn((8192, 256), dtype=torch.bfloat16, device=device) * 0.05).to(torch.float8_e4m3fn).contiguous()
    s_up = torch.full((8192,), 1.0 / 64.0, dtype=torch.float32, device=device)
    negk = (s_up * -184.6649652337873).to(torch.bfloat16).contiguous()

    hyper_32k = hyper_init.clone()
    inj_32k = prev_inj.clone()  # in-place prev_inj -> inj_out as in 40L prefill!
    mix_32k = torch.empty((T, 2048), dtype=torch.bfloat16, device=device)
    fp8_32k = torch.empty((T, 2048), dtype=torch.float8_e4m3fn, device=device)
    sc_32k = torch.empty((T,), dtype=torch.float32, device=device)
    torch.hpu.synchronize()

    st_hc = dense.run_hc_combine_and_mix(
        ptr(hyper_32k), ptr(prev_out), ptr(inj_32k), ptr(nw),
        ptr(w_di), ptr(s_di), ptr(w_up), ptr(negk),
        ptr(mix_32k), ptr(inj_32k), T, True, True,
        1e-6, 224.0, ptr(fp8_32k), ptr(sc_32k), False, True, True,
    )
    assert st_hc.num_waves == 3
    # Warm cached replay must also hit 3-wave cache cleanly
    hyper_32k.copy_(hyper_init)
    inj_32k.copy_(prev_inj)
    torch.hpu.synchronize()
    st_hc_warm = dense.run_hc_combine_and_mix(
        ptr(hyper_32k), ptr(prev_out), ptr(inj_32k), ptr(nw),
        ptr(w_di), ptr(s_di), ptr(w_up), ptr(negk),
        ptr(mix_32k), ptr(inj_32k), T, True, True,
        1e-6, 224.0, ptr(fp8_32k), ptr(sc_32k), False, True, True,
    )
    assert st_hc_warm.num_waves == 3

    hyper_ref = hyper_init.clone()
    inj_ref = prev_inj.clone()
    fp8_ref = torch.empty_like(fp8_32k)
    sc_ref = torch.empty_like(sc_32k)
    torch.hpu.synchronize()
    for i in range(4):
        s0, s1 = i * chunk, (i + 1) * chunk
        st_i = dense.run_hc_combine_and_mix(
            ptr(hyper_ref[s0:s1]), ptr(prev_out[s0:s1]), ptr(inj_ref[s0:s1]), ptr(nw),
            ptr(w_di), ptr(s_di), ptr(w_up), ptr(negk),
            ptr(mix_32k[s0:s1]), ptr(inj_ref[s0:s1]), chunk, True, True,
            1e-6, 224.0, ptr(fp8_ref[s0:s1]), ptr(sc_ref[s0:s1]), False, True, True,
        )
        assert st_i.num_waves == 1

    torch.hpu.synchronize()
    assert torch.equal(hyper_32k.cpu(), hyper_ref.cpu())
    assert torch.equal(inj_32k.cpu(), inj_ref.cpu())
    assert torch.equal(fp8_32k.view(torch.uint8).cpu(), fp8_ref.view(torch.uint8).cpu())
    assert torch.equal(sc_32k.cpu(), sc_ref.cpu())

    # 2. run_linear_fp8_prequant on GDN W_qkvz_ba (N=12416, K=2048) at M=32768 (2 waves) vs 4x8192
    w_qb = (torch.randn((12416, 2048), dtype=torch.bfloat16, device=device) * 0.05).to(torch.float8_e4m3fn).contiguous()
    s_qb = torch.full((12416,), 1.0 / 64.0, dtype=torch.float32, device=device)
    out_pq_32k = torch.empty((T, 12416), dtype=torch.bfloat16, device=device)
    out_pq_ref = torch.empty_like(out_pq_32k)
    torch.hpu.synchronize()
    st_pq = dense.run_linear_fp8_prequant(
        ptr(fp8_32k), ptr(sc_32k), ptr(w_qb), ptr(s_qb), ptr(out_pq_32k), T, 2048, 12416, 1.0, 224.0
    )
    assert st_pq.num_waves == 2
    for i in range(4):
        s0, s1 = i * chunk, (i + 1) * chunk
        st_i = dense.run_linear_fp8_prequant(
            ptr(fp8_32k[s0:s1]), ptr(sc_32k[s0:s1]), ptr(w_qb), ptr(s_qb), ptr(out_pq_ref[s0:s1]), chunk, 2048, 12416, 1.0, 224.0
        )
        assert st_i.num_waves == 1
    torch.hpu.synchronize()
    assert torch.equal(out_pq_32k.cpu(), out_pq_ref.cpu())

    # 3. run_linear_fp8 on Layer 1 PLE W_kv (N=10240, K=2048) at M=32768 (2 cached waves) vs 4x8192
    w_kv = (torch.randn((10240, 2048), dtype=torch.bfloat16, device=device) * 0.05).to(torch.float8_e4m3fn).contiguous()
    s_kv = torch.full((10240,), 1.0 / 64.0, dtype=torch.float32, device=device)
    out_lin_32k = torch.empty((T, 10240), dtype=torch.bfloat16, device=device)
    out_lin_ref = torch.empty_like(out_lin_32k)
    torch.hpu.synchronize()
    st_lin = dense.run_linear_fp8(
        ptr(prev_out), ptr(w_kv), ptr(s_kv), ptr(out_lin_32k), T, 2048, 10240, 1.0, 224.0, False
    )
    assert st_lin.num_waves == 2
    for i in range(4):
        s0, s1 = i * chunk, (i + 1) * chunk
        st_i = dense.run_linear_fp8(
            ptr(prev_out[s0:s1]), ptr(w_kv), ptr(s_kv), ptr(out_lin_ref[s0:s1]), chunk, 2048, 10240, 1.0, 224.0, False
        )
        assert st_i.num_waves == 1
    torch.hpu.synchronize()
    assert torch.equal(out_lin_32k.cpu(), out_lin_ref.cpu())


def test_direct_prefill_skips_rotary_prepare_and_warmup_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct Prefill skips eager mRoPE cos/sin prep and avoids bogus not-warmed-up warnings."""
    from vllm_gaudi.v1.core.sched import hpu_scheduler
    from vllm_gaudi.v1.worker import hpu_model_runner as hmr

    assert hpu_scheduler.logger.name == "vllm"

    class _FakeHpuTensor:
        def __init__(self, shape: tuple[int, ...], device_type: str = "hpu") -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.device = SimpleNamespace(type=device_type)

        def numel(self) -> int:
            n = 1
            for d in self.shape:
                n *= d
            return n

    fake_adapter = SimpleNamespace(
        prefill_engine=object(),
        max_prefill_tokens=32768,
        unified_fp8_kv=True,
    )
    fake_target_lm = SimpleNamespace(_try_direct_forward=lambda *a, **kw: None)
    fake_vlm = SimpleNamespace(
        _direct_adapter=fake_adapter,
        language_model=SimpleNamespace(model=fake_target_lm),
    )

    adapter_obj = hmr.HpuModelAdapter.__new__(hmr.HpuModelAdapter)
    adapter_obj.model = fake_vlm
    adapter_obj.use_merged_prefill = False
    adapter_obj.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=1)
    )

    def _mk_meta(bs: int = 4, seq: int = 4096, qls: list[int] | None = None, is_prompt: bool = True):
        if qls is None:
            qls = [seq] * bs
        return SimpleNamespace(
            is_prompt=is_prompt,
            qsa_block_table=_FakeHpuTensor((bs, 64)),
            qsa_logical_positions=_FakeHpuTensor((bs, seq)),
            slot_mapping=_FakeHpuTensor((bs, seq)),
            ple_query_lens_cpu=torch.tensor(qls, dtype=torch.int32),
            qsa_context_lens_cpu=torch.zeros((bs,), dtype=torch.int32),
            ple_load_slots_cpu=torch.zeros((4, bs), dtype=torch.int32),
            qsa_shadow_valid_cpu=None,
            qsa_shadow_block_table=None,
            qsa_shadow_slot_mapping=None,
        )

    ids = _FakeHpuTensor((4, 4096))
    meta = _mk_meta(4, 4096)

    monkeypatch.setenv("VLLM_QWEN4_DIRECT_PREFILL", "1")
    # 1. Pure-text Qwen4 Direct Prefill (dynamic bs=4, seq=4096) skips prepare_cos_sin
    assert adapter_obj._should_skip_rotary_prepare_cos_sin(meta, ids, {}) is True

    # 2. Fallback conditions MUST still call prepare_cos_sin (return False)
    assert adapter_obj._should_skip_rotary_prepare_cos_sin(_mk_meta(4, 4096, is_prompt=False), ids, {}) is False
    assert adapter_obj._should_skip_rotary_prepare_cos_sin(meta, _FakeHpuTensor((4, 4096), "cpu"), {}) is False
    assert adapter_obj._should_skip_rotary_prepare_cos_sin(meta, ids, {"inputs_embeds": object()}) is False
    assert adapter_obj._should_skip_rotary_prepare_cos_sin(meta, ids, {"model_mm_kwargs": {}}) is False
    assert adapter_obj._should_skip_rotary_prepare_cos_sin(_mk_meta(4, 4096, qls=[4096] * 4), ids, {}) is True
    # Exceeds max_prefill_tokens -> Stage-0 fallback
    fake_adapter.max_prefill_tokens = 8192
    assert adapter_obj._should_skip_rotary_prepare_cos_sin(meta, ids, {}) is False
    fake_adapter.max_prefill_tokens = 32768
    # Legacy shadow mode without valid shadow -> Stage-0 fallback
    fake_adapter.unified_fp8_kv = False
    assert adapter_obj._should_skip_rotary_prepare_cos_sin(meta, ids, {}) is False
    meta.qsa_shadow_valid_cpu = torch.tensor([1], dtype=torch.int32)
    meta.qsa_shadow_block_table = _FakeHpuTensor((4, 64))
    meta.qsa_shadow_slot_mapping = _FakeHpuTensor((4, 4096))
    assert adapter_obj._should_skip_rotary_prepare_cos_sin(meta, ids, {}) is True
    fake_adapter.unified_fp8_kv = True
    # Missing ple_load_slots_cpu -> Stage-0 fallback
    meta.ple_load_slots_cpu = None
    assert adapter_obj._should_skip_rotary_prepare_cos_sin(meta, ids, {}) is False
    meta.ple_load_slots_cpu = torch.zeros((4, 4), dtype=torch.int32)
    # VLLM_QWEN4_DIRECT_PREFILL=0 -> Stage-0 fallback
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_PREFILL", "0")
    assert adapter_obj._should_skip_rotary_prepare_cos_sin(meta, ids, {}) is False
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_PREFILL", "1")
    # MTP drafter (no _try_direct_forward) must NOT skip
    adapter_obj.model = SimpleNamespace(_direct_adapter=fake_adapter, model=SimpleNamespace())
    assert adapter_obj._should_skip_rotary_prepare_cos_sin(meta, ids, {}) is False
    adapter_obj.model = fake_vlm

    # 3. _check_config suppresses not-warmed-up only for Direct Prefill prompt batches
    warnings: list[tuple] = []
    monkeypatch.setattr(hmr.logger, "warning", lambda fmt, *args: warnings.append((fmt, args)))
    runner = hmr.HPUModelRunner.__new__(hmr.HPUModelRunner)
    runner.is_qwen4 = True
    runner.use_merged_prefill = False
    runner._qwen4_direct_adapter = fake_adapter
    runner.debug_fwd = None
    runner.seen_configs = set()
    monkeypatch.setattr(hmr.HPUModelRunner, "is_first_pp_rank", property(lambda self: True))
    monkeypatch.setattr(hmr.HPUModelRunner, "is_last_pp_rank", property(lambda self: True))

    # Direct Prefill dynamic shapes: 0 warnings
    runner._check_config(4, 4096, 0, _mk_meta(4, 4096), warmup_mode=False)
    runner._check_config(1, 16384, 0, _mk_meta(1, 16384), warmup_mode=False)
    assert warnings == []

    # Multimodal prompt, Decode bucket, and DIRECT_PREFILL=0 MUST still warn
    runner._check_config(1, 2048, 0, _mk_meta(1, 2048), warmup_mode=False, is_mm_prompt=True)
    runner._check_config(2, 1, 64, _mk_meta(2, 1, is_prompt=False), warmup_mode=False)
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_PREFILL", "0")
    runner._check_config(1, 4096, 0, _mk_meta(1, 4096), warmup_mode=False)
    assert len(warnings) == 3


def test_qwen4_qsa_hier_env_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU test: gaudi_envs.parse_qwen4_qsa_hier_config defaults, mode fallback, and clamping."""
    import vllm_gaudi.envs as gaudi_envs

    for var in (
        "VLLM_QWEN4_QSA_HIER_INDEX",
        "VLLM_QWEN4_QSA_HIER_MODE",
        "VLLM_QWEN4_QSA_HIER_CAND_BLKS",
        "VLLM_QWEN4_QSA_HIER_MIN_BLKS",
    ):
        monkeypatch.delenv(var, raising=False)

    assert gaudi_envs.parse_qwen4_qsa_hier_config() == (False, "sub2_mean", 2, 256, 1024)
    assert gaudi_envs.VLLM_QWEN4_QSA_HIER_INDEX is False
    assert gaudi_envs.VLLM_QWEN4_QSA_HIER_MODE == "sub2_mean"
    assert gaudi_envs.VLLM_QWEN4_QSA_HIER_CAND_BLKS == 256
    assert gaudi_envs.VLLM_QWEN4_QSA_HIER_MIN_BLKS == 1024

    # Enable + sub2_mean (case/whitespace insensitive)
    monkeypatch.setenv("VLLM_QWEN4_QSA_HIER_INDEX", "1")
    monkeypatch.setenv("VLLM_QWEN4_QSA_HIER_MODE", " SUB2_MEAN ")
    assert gaudi_envs.parse_qwen4_qsa_hier_config() == (True, "sub2_mean", 2, 256, 1024)

    monkeypatch.setenv("VLLM_QWEN4_QSA_HIER_INDEX", "true")
    monkeypatch.setenv("VLLM_QWEN4_QSA_HIER_MODE", "sub4_mean")
    assert gaudi_envs.parse_qwen4_qsa_hier_config() == (True, "sub4_mean", 4, 256, 1024)

    # Invalid mode falls back cleanly to sub2_mean (subs=2)
    for bad_mode in ("sub8_mean", "invalid", ""):
        monkeypatch.setenv("VLLM_QWEN4_QSA_HIER_MODE", bad_mode)
        enabled, mode, subs, _, _ = gaudi_envs.parse_qwen4_qsa_hier_config()
        assert enabled is True
        assert mode == "sub2_mean"
        assert subs == 2

    # cand_blks: ceil-aligned to multiple of 64 and clamped to [64, 512]
    for raw_cand, exp_cand in (
        (-32, 64),
        (0, 64),
        (1, 64),
        (64, 64),
        (65, 128),
        (250, 256),
        (256, 256),
        (384, 384),
        (400, 448),
        (512, 512),
        (513, 512),
        (1024, 512),
    ):
        monkeypatch.setenv("VLLM_QWEN4_QSA_HIER_CAND_BLKS", str(raw_cand))
        _, _, _, cand_blks, _ = gaudi_envs.parse_qwen4_qsa_hier_config()
        assert cand_blks == exp_cand
        assert cand_blks % 64 == 0
        assert 64 <= cand_blks <= 512

    # min_blks: clamped to >= 64
    for raw_min, exp_min in ((-10, 64), (0, 64), (32, 64), (64, 64), (512, 512), (2048, 2048)):
        monkeypatch.setenv("VLLM_QWEN4_QSA_HIER_MIN_BLKS", str(raw_min))
        _, _, _, _, min_blks = gaudi_envs.parse_qwen4_qsa_hier_config()
        assert min_blks == exp_min
        assert min_blks >= 64

    # Launch script & docker-compose expose matching P3-A defaults
    repo = Path(__file__).resolve().parents[2]
    serve_sh = (repo / "examples" / "serve_qwen4_35b_a3b_gaudi2.sh").read_text(encoding="utf-8")
    compose_yml = (repo / "docker-compose.yml").read_text(encoding="utf-8")
    for name, default_val in (
        ("VLLM_QWEN4_QSA_HIER_INDEX", "1"),
        ("VLLM_QWEN4_QSA_HIER_MODE", "sub2_mean"),
        ("VLLM_QWEN4_QSA_HIER_CAND_BLKS", "256"),
        ("VLLM_QWEN4_QSA_HIER_MIN_BLKS", "1024"),
    ):
        assert f'export {name}="${{{name}:-{default_val}}}"' in serve_sh
        assert f"- {name}=${{{name}:-{default_val}}}" in compose_yml


def test_qwen4_qsa_hier_summary_alloc_and_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU/mock test: HpuQSAIndexer.ensure_caches allocates _comp_summary_cache only when hier+direct+packed are active."""
    import torch.nn as nn
    import vllm.distributed.parallel_state as ps
    import vllm_gaudi.models.qwen4_moe as q4_mod
    from vllm_gaudi.models.qwen4_moe import HpuQSAIndexer
    from vllm_gaudi.ops import hpu_direct

    if ps._TP is None:
        monkeypatch.setattr(ps, "_TP", SimpleNamespace(rank_in_group=0, world_size=1))

    cfg = SimpleNamespace(
        hidden_size=128,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
    )

    class _FakeRotary(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rotary_dim = 64
            self.mrope_section = [11, 11, 10]
            self.register_buffer("cos_sin_cache", torch.zeros((16, 64), dtype=torch.float32), persistent=False)

    fake_hpu = SimpleNamespace(type="hpu")
    orig_zeros = torch.zeros

    def _patched_zeros(*args, **kwargs):
        if kwargs.get("device") is fake_hpu:
            kwargs = dict(kwargs)
            kwargs["device"] = torch.device("cpu")
        return orig_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", _patched_zeros)
    monkeypatch.setattr(q4_mod.qtpc, "available", True)
    monkeypatch.delenv("VLLM_QWEN4_DISABLE_TPC_QSA", raising=False)
    monkeypatch.setattr(hpu_direct, "is_available", lambda: True)

    idx = HpuQSAIndexer(cfg, _FakeRotary(), torch.bfloat16)
    monkeypatch.setattr(idx, "_prepare_cos_sin_f32", lambda _dev: idx.rotary_emb.cos_sin_cache)
    assert idx._comp_summary_cache is None
    assert idx._comp_summary_subs == 0

    num_blocks = 12
    need_blocks = num_blocks + 1

    # 1. Default (VLLM_QWEN4_QSA_HIER_INDEX unset) -> None
    monkeypatch.delenv("VLLM_QWEN4_QSA_HIER_INDEX", raising=False)
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_ENGINE", "1")
    idx.ensure_caches(num_blocks, 128, 16, fake_hpu, torch.bfloat16)  # type: ignore[arg-type]
    assert idx._use_packed_layout is True
    assert idx._comp_summary_cache is None
    assert idx._comp_summary_subs == 0

    # 2. HIER_INDEX=1 + DIRECT_ENGINE=1 + use_packed + sub4_mean -> (need_blocks, 4, 128) BF16
    monkeypatch.setenv("VLLM_QWEN4_QSA_HIER_INDEX", "1")
    monkeypatch.setenv("VLLM_QWEN4_QSA_HIER_MODE", "sub4_mean")
    idx.ensure_caches(num_blocks, 128, 16, fake_hpu, torch.bfloat16)  # type: ignore[arg-type]
    assert idx._use_packed_layout is True
    assert idx._comp_summary_cache is not None
    assert tuple(idx._comp_summary_cache.shape) == (need_blocks, 4, 128)
    assert idx._comp_summary_cache.dtype == torch.bfloat16
    assert idx._comp_summary_subs == 4

    # 3. Switch mode to sub2_mean -> (need_blocks, 2, 128) BF16
    monkeypatch.setenv("VLLM_QWEN4_QSA_HIER_MODE", "sub2_mean")
    idx.ensure_caches(num_blocks, 128, 16, fake_hpu, torch.bfloat16)  # type: ignore[arg-type]
    assert idx._comp_summary_cache is not None
    assert tuple(idx._comp_summary_cache.shape) == (need_blocks, 2, 128)
    assert idx._comp_summary_cache.dtype == torch.bfloat16
    assert idx._comp_summary_subs == 2

    # 4. HIER_INDEX=0 -> clears _comp_summary_cache to None
    monkeypatch.setenv("VLLM_QWEN4_QSA_HIER_INDEX", "0")
    idx.ensure_caches(num_blocks, 128, 16, fake_hpu, torch.bfloat16)  # type: ignore[arg-type]
    assert idx._comp_summary_cache is None
    assert idx._comp_summary_subs == 0

    # 5. DIRECT_ENGINE=0 -> leaves _comp_summary_cache None even when HIER_INDEX=1
    monkeypatch.setenv("VLLM_QWEN4_QSA_HIER_INDEX", "1")
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_ENGINE", "0")
    idx.ensure_caches(num_blocks, 128, 16, fake_hpu, torch.bfloat16)  # type: ignore[arg-type]
    assert idx._comp_summary_cache is None
    assert idx._comp_summary_subs == 0

    # 6. Direct extension unavailable -> leaves _comp_summary_cache None
    monkeypatch.setenv("VLLM_QWEN4_DIRECT_ENGINE", "1")
    monkeypatch.setattr(hpu_direct, "is_available", lambda: False)
    idx.ensure_caches(num_blocks, 128, 16, fake_hpu, torch.bfloat16)  # type: ignore[arg-type]
    assert idx._comp_summary_cache is None
    assert idx._comp_summary_subs == 0

    # 7. use_packed=False (non-HPU device or TPC QSA disabled) -> leaves _comp_summary_cache None
    monkeypatch.setattr(hpu_direct, "is_available", lambda: True)
    idx.ensure_caches(num_blocks, 128, 16, torch.device("cpu"), torch.bfloat16)
    assert idx._use_packed_layout is False
    assert idx._comp_summary_cache is None
    assert idx._comp_summary_subs == 0

    monkeypatch.setenv("VLLM_QWEN4_DISABLE_TPC_QSA", "1")
    idx.ensure_caches(num_blocks, 128, 16, fake_hpu, torch.bfloat16)  # type: ignore[arg-type]
    assert idx._use_packed_layout is False
    assert idx._comp_summary_cache is None
    assert idx._comp_summary_subs == 0


def test_direct_qsa_build_comp_summary_blocks_hpu() -> None:
    """HPU silicon test: DirectSramQsaPrefill.build_comp_summary_blocks matches PyTorch FP32 mean->BF16."""
    if not _hpu_silicon_available():
        pytest.skip("HPU silicon not available")
    from vllm_gaudi.ops import hpu_direct
    from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

    if not hpu_direct.is_available():
        pytest.skip("hpu_direct C++ extension not available")
    ext = hpu_direct.load_direct_ext()
    if ext is None:
        pytest.skip("_vllm_qwen4_direct extension not built")

    import torch.nn.functional as F

    device = torch.device("hpu")
    hpu_direct.configure_scal_env(force=False)
    _ = torch.empty((1,), dtype=torch.uint8, device=device)
    torch.manual_seed(20261226)
    ptr = lambda t: int(hpu_direct.tensor_device_ptr(t))
    rt = hpu_direct.get_runtime()
    qsa_pf = ext.DirectSramQsaPrefill(rt, str(hpu_direct.kernel_build_dir()))

    n_blks = 96
    n_blks_p1 = n_blks + 1
    # Non-contiguous physical blocks spanning > 24 TPC cores, leaving ~44 blocks untouched (incl. 0 and n_blks)
    phys_blks = [b for b in range(1, n_blks) if (b % 2 == 1) or (b in (4, 16, 40, 64, 88))]
    phys_set = set(phys_blks)
    untouched = [b for b in range(n_blks_p1) if b not in phys_set]

    raw_layers = [
        (torch.randn((n_blks_p1, 32, 128), dtype=torch.bfloat16) * 0.75).contiguous()
        for _ in range(2)
    ]
    packed_layers = [
        qtpc.pack_qsa_comp_cache(raw).to(device=device).contiguous()
        for raw in raw_layers
    ]

    for n_subs in (4, 2):
        sum_layers = [
            torch.zeros((n_blks_p1, n_subs, 128), dtype=torch.bfloat16, device=device)
            for _ in range(2)
        ]
        layer_specs = [
            (ptr(packed_layers[i]), ptr(sum_layers[i]), n_blks_p1)
            for i in range(2)
        ]
        torch.hpu.synchronize()

        # Empty phys_blks must be a clean no-op
        qsa_pf.build_comp_summary_blocks(layer_specs, [], n_subs)
        torch.hpu.synchronize()
        for sl in sum_layers:
            assert torch.all(sl.cpu() == 0)

        qsa_pf.build_comp_summary_blocks(layer_specs, phys_blks, n_subs)
        torch.hpu.synchronize()

        g_per_sub = 32 // n_subs
        for i in range(2):
            got = sum_layers[i].cpu()
            assert torch.isfinite(got).all()
            assert torch.all(got[untouched] == 0), f"Untouched blocks modified (layer={i}, n_subs={n_subs})"

            got_sel = got[phys_blks]
            ref_sel = (
                raw_layers[i][phys_blks]
                .float()
                .view(len(phys_blks), n_subs, g_per_sub, 128)
                .mean(dim=2)
                .to(torch.bfloat16)
            )
            max_abs = float((got_sel.float() - ref_sel.float()).abs().max().item())
            cos = float(
                F.cosine_similarity(
                    got_sel.float().reshape(-1), ref_sel.float().reshape(-1), dim=0
                ).item()
            )
            assert max_abs <= 1.5e-2, f"layer={i} n_subs={n_subs}: max_abs={max_abs}"
            assert cos > 0.99999, f"layer={i} n_subs={n_subs}: cos={cos}"


def test_direct_qsa_hier_decode_e2e_hpu() -> None:
    """HPU silicon E2E test for P3-A 2-level hierarchical QSA Decode Indexer + compress summary update."""
    if not _hpu_silicon_available():
        pytest.skip("HPU silicon not available")
    from vllm_gaudi.ops import hpu_direct
    from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

    if not hpu_direct.is_available():
        pytest.skip("hpu_direct C++ extension not available")
    ext = hpu_direct.load_direct_ext()
    if ext is None:
        pytest.skip("_vllm_qwen4_direct extension not built")

    import torch.nn.functional as F

    device = torch.device("hpu")
    hpu_direct.configure_scal_env(force=False)
    _ = torch.empty((1,), dtype=torch.uint8, device=device)
    torch.manual_seed(20261226)
    ptr = lambda t: int(hpu_direct.tensor_device_ptr(t))
    rt = hpu_direct.get_runtime()
    kdir = str(hpu_direct.kernel_build_dir())

    vocab_size = 256
    block_size = 128
    num_kv_blocks = 2100  # 0=null, 1..2048=bg, 2049=needle, 2050..2053=per-req tails, 2100=dead sink
    num_blks_p1 = num_kv_blocks + 1
    num_kv_slots = num_kv_blocks * block_size
    max_pos = 270336  # 2112 * 128 > 2048 * 128
    num_ring_slots = 32
    phys_needle = 2049
    b_needle = 1337
    tail_base = 2050
    keep: list[torch.Tensor] = []

    def _alloc_f8(
        shape: tuple[int, ...], scale: float = 0.05, w_scale: float = 1.0 / 64.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bf = (
            (torch.randn(shape, dtype=torch.float32) * scale)
            .clamp(-1.0, 1.0)
            .to(device=device, dtype=torch.bfloat16)
        )
        w_f8 = bf.to(torch.float8_e4m3fn).contiguous()
        w_sc = torch.full((shape[0],), w_scale, dtype=torch.float32, device=device)
        keep.extend([w_f8, w_sc])
        return w_f8, w_sc

    def _make_hc(has_inj: bool) -> object:
        hc_w = ext.DirectHcWeights()
        nw = torch.ones((8192,), dtype=torch.bfloat16, device=device)
        w_di, s_di = _alloc_f8((320, 8192), 0.02)
        if not has_inj:
            s_di[256:].zero_()
        else:
            s_di[260:].zero_()
        w_up, s_up = _alloc_f8((8192, 256), 0.02)
        negk = (s_up * -184.6649652337873).to(torch.bfloat16).contiguous()
        keep.extend([nw, negk])
        hc_w.norm_w_p1 = ptr(nw)
        hc_w.w_di_fp8 = ptr(w_di)
        hc_w.w_di_sc = ptr(s_di)
        hc_w.w_up_fp8 = ptr(w_up)
        hc_w.w_up_sc = ptr(s_up)
        hc_w.w_up_sc_negk_bf = ptr(negk)
        return hc_w

    # Synthesize 1-QSA-layer DirectQwen4DecodeEngine weights (BF16 KV for zero FP8 quantization noise)
    w_qi, s_qi = _alloc_f8((9856, 2048), 0.03)
    w_qo, s_qo = _alloc_f8((2048, 4096), 0.08, w_scale=1.0 / 8.0)
    qn = torch.zeros((256,), dtype=torch.bfloat16, device=device)
    kn = torch.zeros((256,), dtype=torch.bfloat16, device=device)
    iqn = torch.zeros((128,), dtype=torch.bfloat16, device=device)
    ikn = torch.zeros((128,), dtype=torch.bfloat16, device=device)
    w_rs, s_rs = _alloc_f8((1408, 2048), 0.02)
    s_rs[1281:].zero_()
    w_dn, s_dn = _alloc_f8((2048, 512), 0.02)
    w13 = (
        (torch.randn((16, 2048, 1024), dtype=torch.bfloat16, device=device) * 0.02)
        .repeat(16, 1, 1)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    s13 = torch.full((256, 1024), 1.0 / 64.0, dtype=torch.float32, device=device)
    s13_bf = s13.to(torch.bfloat16).contiguous()
    w2 = (
        (torch.randn((16, 512, 2048), dtype=torch.bfloat16, device=device) * 0.02)
        .repeat(16, 1, 1)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    s2 = torch.full((256, 2048), 1.0 / 64.0, dtype=torch.float32, device=device)
    s2_bf = s2.to(torch.bfloat16).contiguous()
    embed_w = (torch.randn((vocab_size, 2048), dtype=torch.bfloat16, device=device) * 0.1).contiguous()
    w_lm, s_lm = _alloc_f8((vocab_size, 2048), 0.03)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    freqs = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv_freq)
    cos_sin = torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1).to(device=device).contiguous()
    keep.extend([qn, kn, iqn, ikn, w13, s13, s13_bf, w2, s2, s2_bf, embed_w, cos_sin])

    # KV, Layout-B compressed keys, sub4/sub2 summaries, and raw/pos rings
    qsa_kc = (torch.randn((num_kv_slots, 2, 256), dtype=torch.bfloat16, device=device) * 0.1).contiguous()
    qsa_vc = (torch.randn((num_kv_slots, 2, 256), dtype=torch.bfloat16, device=device) * 0.05).contiguous()

    # Plant distinctive needle K/V in phys_needle (unrotated dims 64..255 ensure strong alignment regardless of sign)
    k_dir = torch.zeros((2, 256), dtype=torch.bfloat16)
    k_dir[:, 64::2] = 4.0
    k_dir[:, 65::2] = -4.0
    k_needle = torch.empty((block_size, 2, 256), dtype=torch.bfloat16)
    k_needle[0::2] = k_dir
    k_needle[1::2] = -k_dir
    qsa_kc[phys_needle * block_size : (phys_needle + 1) * block_size].copy_(k_needle.to(device))

    v_needle = torch.empty((block_size, 2, 256), dtype=torch.bfloat16)
    v_needle[:, :, 0::2] = 4.0
    v_needle[:, :, 1::2] = -4.0
    qsa_vc[phys_needle * block_size : (phys_needle + 1) * block_size].copy_(v_needle.to(device))

    # Align req 3's tail block (tail_base+3) with req 0's tail block (tail_base+0)
    qsa_kc[(tail_base + 3) * block_size : (tail_base + 4) * block_size].copy_(
        qsa_kc[tail_base * block_size : (tail_base + 1) * block_size]
    )
    qsa_vc[(tail_base + 3) * block_size : (tail_base + 4) * block_size].copy_(
        qsa_vc[tail_base * block_size : (tail_base + 1) * block_size]
    )

    comp_raw = (torch.randn((num_blks_p1, 32, 128), dtype=torch.bfloat16) * 0.05).contiguous()
    comp_raw[0].zero_()
    comp_raw[num_kv_blocks].zero_()
    # Plant needle compressed keys on unrotated dims 64..127 so BOTH sub4_mean and sub2_mean summaries
    # preserve +/-needle_dir with zero cancellation and rank #1 after pinned blocks for any q_idx sign.
    needle_idx_dir = torch.zeros((128,), dtype=torch.bfloat16)
    needle_idx_dir[64:96] = 6.0
    needle_idx_dir[96:128] = -6.0
    comp_raw[phys_needle, 0:16, :] = needle_idx_dir
    comp_raw[phys_needle, 16:32, :] = -needle_idx_dir
    comp_raw[tail_base + 3].copy_(comp_raw[tail_base])

    qsa_comp = qtpc.pack_qsa_comp_cache(comp_raw).to(device=device).contiguous()
    qsa_sum4 = torch.zeros((num_blks_p1, 4, 128), dtype=torch.bfloat16, device=device)
    qsa_sum2 = torch.zeros((num_blks_p1, 2, 128), dtype=torch.bfloat16, device=device)
    qsa_rk = (torch.randn((num_ring_slots, 4, 128), dtype=torch.bfloat16, device=device) * 0.1).contiguous()
    qsa_rp = torch.full((num_ring_slots, 4, 3), 2047 * block_size + 124, dtype=torch.int32, device=device)
    qsa_rk[4].copy_(qsa_rk[1])
    qsa_rp[4].copy_(qsa_rp[1])
    keep.extend([qsa_kc, qsa_vc, qsa_comp, qsa_sum4, qsa_sum2, qsa_rk, qsa_rp])

    # Build initial sub4_mean and sub2_mean summary caches on HPU across all active physical blocks
    qsa_pf = ext.DirectSramQsaPrefill(rt, kdir)
    all_valid_blks = list(range(1, num_kv_blocks))
    torch.hpu.synchronize()
    qsa_pf.build_comp_summary_blocks([(ptr(qsa_comp), ptr(qsa_sum4), num_blks_p1)], all_valid_blks, 4)
    qsa_pf.build_comp_summary_blocks([(ptr(qsa_comp), ptr(qsa_sum2), num_blks_p1)], all_valid_blks, 2)
    torch.hpu.synchronize()

    # Snapshot mutable tail blocks & ring slots so every comparison run starts bit-identically
    init_rk = qsa_rk.clone()
    init_rp = qsa_rp.clone()
    init_tail_kc = qsa_kc[tail_base * block_size : (tail_base + 4) * block_size].clone()
    init_tail_vc = qsa_vc[tail_base * block_size : (tail_base + 4) * block_size].clone()
    init_tail_comp = qsa_comp[tail_base : tail_base + 4].clone()
    init_tail_sum4 = qsa_sum4[tail_base : tail_base + 4].clone()
    init_tail_sum2 = qsa_sum2[tail_base : tail_base + 4].clone()

    def _restore_mutable() -> None:
        qsa_rk.copy_(init_rk)
        qsa_rp.copy_(init_rp)
        qsa_kc[tail_base * block_size : (tail_base + 4) * block_size].copy_(init_tail_kc)
        qsa_vc[tail_base * block_size : (tail_base + 4) * block_size].copy_(init_tail_vc)
        qsa_comp[tail_base : tail_base + 4].copy_(init_tail_comp)
        qsa_sum4[tail_base : tail_base + 4].copy_(init_tail_sum4)
        qsa_sum2[tail_base : tail_base + 4].copy_(init_tail_sum2)

    attn_hc = _make_hc(True)
    mlp_hc = _make_hc(True)
    final_hc = _make_hc(False)

    def _make_engine(
        hier_on: bool, subs: int, cand_blks: int, min_blks: int, sum_t: torch.Tensor | None
    ) -> object:
        lw = ext.DirectLayerWeights()
        lw.is_qsa = True
        lw.attn_hc = attn_hc
        lw.mlp_hc = mlp_hc
        lw.qsa_w_qkv_idx_fp8 = ptr(w_qi)
        lw.qsa_w_qkv_idx_sc = ptr(s_qi)
        lw.qsa_w_o_fp8 = ptr(w_qo)
        lw.qsa_w_o_sc = ptr(s_qo)
        lw.qsa_q_norm_w = ptr(qn)
        lw.qsa_k_norm_w = ptr(kn)
        lw.qsa_idx_qn_w = ptr(iqn)
        lw.qsa_idx_kn_w = ptr(ikn)
        lw.qsa_key_cache = ptr(qsa_kc)
        lw.qsa_value_cache = ptr(qsa_vc)
        lw.qsa_comp_cache = ptr(qsa_comp)
        lw.qsa_comp_summary = ptr(sum_t) if (hier_on and sum_t is not None) else 0
        lw.qsa_raw_ring = ptr(qsa_rk)
        lw.qsa_pos_ring = ptr(qsa_rp)
        lw.qsa_num_kv_slots = num_kv_slots
        lw.qsa_num_blks_p1 = num_blks_p1
        lw.qsa_num_ring_slots = num_ring_slots
        lw.qsa_kv_is_fp8 = False
        lw.moe_w_rt_se_fp8 = ptr(w_rs)
        lw.moe_w_rt_se_sc = ptr(s_rs)
        lw.moe_w_se_dn_fp8 = ptr(w_dn)
        lw.moe_w_se_dn_sc = ptr(s_dn)
        lw.moe_w13_fp8_t = ptr(w13)
        lw.moe_w13_sc = ptr(s13)
        lw.moe_w13_sc_bf = ptr(s13_bf)
        lw.moe_w2_fp8_t = ptr(w2)
        lw.moe_w2_sc = ptr(s2)
        lw.moe_w2_sc_bf = ptr(s2_bf)

        cfg = ext.DirectQwen4ModelConfig()
        cfg.num_layers = 1
        cfg.vocab_size = vocab_size
        cfg.max_pos = max_pos
        cfg.mrope_sec_h = 11
        cfg.mrope_sec_w = 10
        cfg.rms_norm_eps = 1e-6
        cfg.fp8_max = 224.0
        cfg.qsa_hier_index = hier_on
        cfg.qsa_hier_subs = subs
        cfg.qsa_hier_cand_blks = cand_blks
        cfg.qsa_hier_min_blks = min_blks
        cfg.embed_tokens = ptr(embed_w)
        cfg.cos_sin_cache = ptr(cos_sin)
        cfg.final_hc = final_hc
        cfg.lm_head_fp8 = ptr(w_lm)
        cfg.lm_head_sc = ptr(s_lm)
        cfg.layers = [lw]
        return ext.DirectQwen4DecodeEngine(rt, kdir, cfg)

    # 3 engines fit cleanly inside the 24 MiB DirectRuntime persistent hbm_shared arena (~19.9 MiB)
    # while covering 1-level baseline, sub4_mean (cand=384), and sub2_mean (cand=256) at min_blks=512.
    eng_1lvl = _make_engine(False, 4, 384, 512, None)
    eng_sub4 = _make_engine(True, 4, 384, 512, qsa_sum4)
    eng_sub2 = _make_engine(True, 2, 256, 512, qsa_sum2)

    def _run_step(
        eng: object,
        B: int,
        V: int,
        max_blks: int,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        qsa_bt: torch.Tensor,
        qsa_lpos: torch.Tensor,
        qsa_load_slots: torch.Tensor,
        qsa_store_slots: torch.Tensor,
        *,
        restore: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if restore:
            _restore_mutable()
        M = B * V
        sample_out = torch.empty((M, 2048), dtype=torch.bfloat16, device=device)
        logits_out = torch.empty((M, vocab_size), dtype=torch.bfloat16, device=device)
        args = ext.DirectDecodeStepArgs()
        args.B = B
        args.V = V
        args.max_blks = max_blks
        args.qsa_bt_stride = max_blks
        args.num_gdn_groups = 1
        args.is_mrope3 = False
        args.use_inputs_embeds = False
        args.return_multi_hidden = False
        args.input_ids = ptr(input_ids)
        args.positions = ptr(positions)
        args.slot_mapping = ptr(slot_mapping)
        args.qsa_bt = ptr(qsa_bt)
        args.qsa_lpos = ptr(qsa_lpos)
        args.qsa_load_slots = ptr(qsa_load_slots)
        args.qsa_store_slots = ptr(qsa_store_slots)
        args.sample_hidden_out = ptr(sample_out)
        args.logits_out = ptr(logits_out)
        eng.mark_sram_weights_dirty()
        torch.hpu.synchronize()
        eng.run_target_step(args)
        torch.hpu.synchronize()
        return sample_out.cpu(), logits_out.cpu()

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(
            F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()
        )

    # ------------------------------------------------------------------
    # 1. Below threshold (max_blks=128 < min_blks=512): BIT-EXACT parity
    # ------------------------------------------------------------------
    for B, V in ((1, 3), (4, 3)):
        M = B * V
        max_blks = 128
        bt_cpu = torch.zeros((B, max_blks), dtype=torch.int32)
        lpos_cpu = torch.zeros((B, V), dtype=torch.int32)
        slots_cpu = torch.zeros((B, V), dtype=torch.int32)
        for b in range(B):
            bt_cpu[b, : max_blks - 1] = torch.arange(1, max_blks, dtype=torch.int32)
            bt_cpu[b, max_blks - 1] = tail_base + b
            for v in range(V):
                lpos_cpu[b, v] = (max_blks - 1) * block_size + 10 + v
                slots_cpu[b, v] = (tail_base + b) * block_size + 10 + v
        ids_h = (torch.arange(M, dtype=torch.int32) % vocab_size).to(device).contiguous()
        pos_h = lpos_cpu.reshape(-1).to(device).contiguous()
        slot_h = slots_cpu.reshape(-1).to(device).contiguous()
        bt_h = bt_cpu.to(device).contiguous()
        lpos_h = lpos_cpu.to(device).contiguous()
        load_h = torch.arange(1, B + 1, dtype=torch.int32, device=device)
        store_h = torch.arange(5, 5 + M, dtype=torch.int32, device=device)

        h_ref, l_ref = _run_step(eng_1lvl, B, V, max_blks, ids_h, pos_h, slot_h, bt_h, lpos_h, load_h, store_h)
        h_s4, l_s4 = _run_step(eng_sub4, B, V, max_blks, ids_h, pos_h, slot_h, bt_h, lpos_h, load_h, store_h)
        h_s2, l_s2 = _run_step(eng_sub2, B, V, max_blks, ids_h, pos_h, slot_h, bt_h, lpos_h, load_h, store_h)

        assert torch.isfinite(h_ref).all() and torch.isfinite(l_ref).all()
        assert torch.equal(h_s4, h_ref), f"Below-threshold sub4 hidden mismatch (B={B}, V={V})"
        assert torch.equal(l_s4, l_ref), f"Below-threshold sub4 logits mismatch (B={B}, V={V})"
        assert torch.equal(h_s2, h_ref), f"Below-threshold sub2 hidden mismatch (B={B}, V={V})"
        assert torch.equal(l_s2, l_ref), f"Below-threshold sub2 logits mismatch (B={B}, V={V})"

    # ------------------------------------------------------------------
    # 2. Above threshold (max_blks=2048 >= 512): B=1, V=3 with needle
    # ------------------------------------------------------------------
    B, V, max_blks = 1, 3, 2048
    bt_cpu = torch.zeros((B, max_blks), dtype=torch.int32)
    bt_cpu[0, : max_blks - 1] = torch.arange(1, max_blks, dtype=torch.int32)
    bt_cpu[0, b_needle] = phys_needle
    bt_cpu[0, max_blks - 1] = tail_base
    lpos_cpu = torch.tensor([[2047 * block_size + 10 + v for v in range(V)]], dtype=torch.int32)
    slots_cpu = torch.tensor([[tail_base * block_size + 10 + v for v in range(V)]], dtype=torch.int32)
    ids_h = torch.tensor([11, 22, 33], dtype=torch.int32, device=device)
    pos_h = lpos_cpu.reshape(-1).to(device).contiguous()
    slot_h = slots_cpu.reshape(-1).to(device).contiguous()
    bt_h = bt_cpu.to(device).contiguous()
    lpos_h = lpos_cpu.to(device).contiguous()
    load_h = torch.tensor([1], dtype=torch.int32, device=device)
    store_h = torch.arange(5, 5 + V, dtype=torch.int32, device=device)

    h_ref, l_ref = _run_step(eng_1lvl, B, V, max_blks, ids_h, pos_h, slot_h, bt_h, lpos_h, load_h, store_h)
    for tag, eng in (("sub4_c384", eng_sub4), ("sub2_c256", eng_sub2)):
        h_hi, l_hi = _run_step(eng, B, V, max_blks, ids_h, pos_h, slot_h, bt_h, lpos_h, load_h, store_h)
        assert torch.isfinite(h_hi).all() and torch.isfinite(l_hi).all()
        assert _cos(h_hi, h_ref) > 0.99, f"B=1 V=3 {tag} hidden cos={_cos(h_hi, h_ref)}"
        assert _cos(l_hi, l_ref) > 0.99, f"B=1 V=3 {tag} logits cos={_cos(l_hi, l_ref)}"

    # ------------------------------------------------------------------
    # 3. Above threshold mixed-length B=4, V=3 & V=4:
    #    req 0: 2048 blks (act_blk > cand_k, background only)
    #    req 1:  128 blks (act_blk <= cand_k)
    #    req 2:    8 blks (vis_l <= 512 dense fast path)
    #    req 3: 2048 blks (same inputs/bg as req 0 + needle at b_needle=1337)
    # ------------------------------------------------------------------
    for V in (3, 4):
        B, max_blks = 4, 2048
        M = B * V
        req_blks = (2048, 128, 8, 2048)
        bt_cpu = torch.zeros((B, max_blks), dtype=torch.int32)
        lpos_cpu = torch.zeros((B, V), dtype=torch.int32)
        slots_cpu = torch.zeros((B, V), dtype=torch.int32)
        ids_cpu = torch.zeros((B, V), dtype=torch.int32)
        for b, n_b in enumerate(req_blks):
            bt_cpu[b, : n_b - 1] = torch.arange(1, n_b, dtype=torch.int32)
            bt_cpu[b, n_b - 1] = tail_base + b
            for v in range(V):
                lpos_cpu[b, v] = (n_b - 1) * block_size + 10 + v
                slots_cpu[b, v] = (tail_base + b) * block_size + 10 + v
                ids_cpu[b, v] = (17 * (0 if b == 3 else b) + 3 * v + 5) % vocab_size
        bt_cpu[3, b_needle] = phys_needle

        ids_h = ids_cpu.reshape(-1).to(device).contiguous()
        pos_h = lpos_cpu.reshape(-1).to(device).contiguous()
        slot_h = slots_cpu.reshape(-1).to(device).contiguous()
        bt_h = bt_cpu.to(device).contiguous()
        lpos_h = lpos_cpu.to(device).contiguous()
        load_h = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
        store_h = torch.arange(5, 5 + M, dtype=torch.int32, device=device)

        h_ref, l_ref = _run_step(eng_1lvl, B, V, max_blks, ids_h, pos_h, slot_h, bt_h, lpos_h, load_h, store_h)
        h_ref_v = h_ref.view(B, V, 2048)
        l_ref_v = l_ref.view(B, V, vocab_size)
        assert torch.isfinite(h_ref).all() and torch.isfinite(l_ref).all()
        # Non-vacuous check: planted needle at b_needle materially changes req 3 vs req 0 in 1-level exact
        ref_needle_delta = float((h_ref_v[3].float() - h_ref_v[0].float()).abs().max().item())
        assert ref_needle_delta > 0.1, f"Planted needle had negligible effect in 1-level ref: {ref_needle_delta}"

        for tag, eng in (("sub4_c384", eng_sub4), ("sub2_c256", eng_sub2)):
            h_hi, l_hi = _run_step(eng, B, V, max_blks, ids_h, pos_h, slot_h, bt_h, lpos_h, load_h, store_h)
            assert torch.isfinite(h_hi).all() and torch.isfinite(l_hi).all()
            h_hi_v = h_hi.view(B, V, 2048)
            l_hi_v = l_hi.view(B, V, vocab_size)

            # Req 2 (8 blks, vis_l <= 512 dense fast path)
            assert _cos(h_hi_v[2], h_ref_v[2]) > 0.9999, f"V={V} {tag} dense req2 cos={_cos(h_hi_v[2], h_ref_v[2])}"
            assert _cos(l_hi_v[2], l_ref_v[2]) > 0.9999, f"V={V} {tag} dense req2 logits cos"

            # Req 1 (128 blks <= cand_k: all active blocks passed to Stage 2)
            assert _cos(h_hi_v[1], h_ref_v[1]) > 0.999, f"V={V} {tag} req1 cos={_cos(h_hi_v[1], h_ref_v[1])}"
            assert _cos(l_hi_v[1], l_ref_v[1]) > 0.999, f"V={V} {tag} req1 logits cos"

            # Req 3 (2048 blks + needle at b_needle=1337): high parity vs 1-level AND strong needle retrieval
            assert _cos(h_hi_v[3], h_ref_v[3]) > 0.99, f"V={V} {tag} needle req3 cos={_cos(h_hi_v[3], h_ref_v[3])}"
            assert _cos(l_hi_v[3], l_ref_v[3]) > 0.99, f"V={V} {tag} needle req3 logits cos"
            hi_needle_delta = float((h_hi_v[3].float() - h_hi_v[0].float()).abs().max().item())
            assert hi_needle_delta > 0.1, f"V={V} {tag} missed needle block: delta={hi_needle_delta}"

    # ------------------------------------------------------------------
    # 4. direct_qsa_compress crossing p % 128 == 127 (g_in_blk == 31)
    #    accurately updates _comp_summary_cache[phys] vs PyTorch ref
    # ------------------------------------------------------------------
    bt_b_cpu = torch.zeros((1, 2048), dtype=torch.int32)
    bt_b_cpu[0, :2047] = torch.arange(1, 2048, dtype=torch.int32)
    bt_b_cpu[0, 2047] = tail_base
    bt_b_h = bt_b_cpu.to(device).contiguous()
    ids_b_h = torch.tensor([3, 7, 15], dtype=torch.int32, device=device)
    load_b_h = torch.tensor([1], dtype=torch.int32, device=device)
    store_b_h = torch.tensor([5, 6, 7], dtype=torch.int32, device=device)

    for n_subs, eng, sum_t in ((4, eng_sub4, qsa_sum4), (2, eng_sub2, qsa_sum2)):
        # 4a. Non-boundary step (ends at p % 128 == 126): summary must stay untouched
        _restore_mutable()
        sum_t[tail_base].fill_(-77.0)
        lpos_nb = torch.tensor([[2047 * block_size + 124, 2047 * block_size + 125, 2047 * block_size + 126]], dtype=torch.int32)
        slots_nb = torch.tensor([[tail_base * block_size + 124, tail_base * block_size + 125, tail_base * block_size + 126]], dtype=torch.int32)
        _run_step(
            eng, 1, 3, 2048, ids_b_h,
            lpos_nb.reshape(-1).to(device).contiguous(),
            slots_nb.reshape(-1).to(device).contiguous(),
            bt_b_h, lpos_nb.to(device).contiguous(), load_b_h, store_b_h,
            restore=False,
        )
        assert torch.all(sum_t[tail_base].cpu() == -77.0), f"n_subs={n_subs}: summary overwritten before g_in_blk==31"

        # 4b. Boundary step (crosses p % 128 == 127 -> g_in_blk == 31): summary must match PyTorch FP32 mean->BF16
        _restore_mutable()
        sum_t[tail_base].fill_(-77.0)
        lpos_bd = torch.tensor([[2047 * block_size + 125, 2047 * block_size + 126, 2047 * block_size + 127]], dtype=torch.int32)
        slots_bd = torch.tensor([[tail_base * block_size + 125, tail_base * block_size + 126, tail_base * block_size + 127]], dtype=torch.int32)
        h_bd, l_bd = _run_step(
            eng, 1, 3, 2048, ids_b_h,
            lpos_bd.reshape(-1).to(device).contiguous(),
            slots_bd.reshape(-1).to(device).contiguous(),
            bt_b_h, lpos_bd.to(device).contiguous(), load_b_h, store_b_h,
            restore=False,
        )
        assert torch.isfinite(h_bd).all() and torch.isfinite(l_bd).all()

        got_sum = sum_t[tail_base].cpu()
        assert torch.isfinite(got_sum).all()
        assert float((got_sum.float() + 77.0).abs().max().item()) > 1.0, (
            f"n_subs={n_subs}: summary not updated at p % 128 == 127"
        )
        unpacked_tail = qtpc.unpack_qsa_comp_cache(qsa_comp[tail_base : tail_base + 1].cpu())[0]
        ref_sum = (
            unpacked_tail.float()
            .view(n_subs, 32 // n_subs, 128)
            .mean(dim=1)
            .to(torch.bfloat16)
        )
        max_abs = float((got_sum.float() - ref_sum.float()).abs().max().item())
        cos = _cos(got_sum, ref_sum)
        assert max_abs <= 1.5e-2, f"compress boundary n_subs={n_subs}: max_abs={max_abs}"
        assert cos > 0.99999, f"compress boundary n_subs={n_subs}: cos={cos}"


def test_p4_prime_env_wiring_and_kernel_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU test: P4' kernel sources (0-LUT), envs.py default, launcher/compose defaults, and pybind field."""
    import vllm_gaudi.envs as gaudi_envs
    from vllm_gaudi.ops import hpu_direct

    repo = Path(__file__).resolve().parents[2]
    kdir = repo / "vllm_gaudi" / "ops" / "hpu_direct" / "kernels"
    for kname in (
        "direct_lm_epilogue_argmax.c",
        "direct_moe_fp8_w13_w2_fused.c",
        "direct_qsa_decode_gather_kv_fp8_shared_v.c",
        "direct_qsa_decode_mme_softmax_shared_v.c",
    ):
        kpath = kdir / kname
        assert kpath.is_file() and "lookup" not in kpath.read_text(encoding="utf-8"), kname

    monkeypatch.delenv("VLLM_QWEN4_QSA_SHARED_V_TOPK", raising=False)
    assert gaudi_envs.VLLM_QWEN4_QSA_SHARED_V_TOPK is False
    for val, exp in (("1", True), ("true", True), ("0", False), ("false", False)):
        monkeypatch.setenv("VLLM_QWEN4_QSA_SHARED_V_TOPK", val)
        assert gaudi_envs.VLLM_QWEN4_QSA_SHARED_V_TOPK is exp

    serve_sh = (repo / "examples" / "serve_qwen4_35b_a3b_gaudi2.sh").read_text(encoding="utf-8")
    compose_yml = (repo / "docker-compose.yml").read_text(encoding="utf-8")
    for name, val in (
        ("VLLM_QWEN4_QSA_SHARED_V_TOPK", "1"), ("VLLM_QWEN4_FUSED_MOE_W13_W2", "1"),
        ("VLLM_QWEN4_FUSED_MOE_MAX_CNT", "3"), ("VLLM_QWEN4_FUSED_LM_ARGMAX", "1"),
    ):
        assert f'export {name}="${{{name}:-{val}}}"' in serve_sh
        assert f"- {name}=${{{name}:-{val}}}" in compose_yml

    pyb_src = (repo / "vllm_gaudi" / "ops" / "hpu_direct" / "pybind_bridge.cpp").read_text(encoding="utf-8")
    assert '"qsa_shared_v_topk"' in pyb_src and '"set_qsa_shared_v_topk"' in pyb_src
    if hpu_direct.is_available():
        ext = hpu_direct.load_direct_ext()
        cfg = ext.DirectQwen4ModelConfig()
        assert cfg.qsa_shared_v_topk is False
        cfg.qsa_shared_v_topk = True
        assert cfg.qsa_shared_v_topk is True and hasattr(ext.DirectQwen4DecodeEngine, "set_qsa_shared_v_topk")


def test_silicon_p4_prime_fused_moe_cnt3_lm_argmax_and_shared_v_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HPU silicon E2E test for Phase 13 P4': fused MoE (cnt<=3), fused lm_head+argmax, and Shared-V QSA."""
    if not _hpu_silicon_available():
        pytest.skip("HPU silicon not available")
    from vllm_gaudi.ops import hpu_direct, hpu_qwen4_tpc as qtpc
    if not hpu_direct.is_available() or (ext := hpu_direct.load_direct_ext()) is None:
        pytest.skip("_vllm_qwen4_direct extension not available")
    import torch.nn.functional as F

    dev = torch.device("hpu")
    hpu_direct.configure_scal_env(force=False)
    _ = torch.empty((1,), dtype=torch.uint8, device=dev)
    torch.manual_seed(20261227)
    ptr = lambda t: int(hpu_direct.tensor_device_ptr(t))
    rt, kdir = hpu_direct.get_runtime(), str(hpu_direct.kernel_build_dir())
    B, V, K, M, vocab, blks, max_pos = 4, 3, 2, 12, 1024, 2100, 270336
    blks_p1, kv_slots, ring_n, tail_n, phys_n, b_n, t_base = blks + 1, blks * 128, 32, 65, 2049, 1337, 2050
    keep: list[torch.Tensor] = []

    def _keep(t: torch.Tensor) -> torch.Tensor:
        keep.append(t)
        return t

    def _f8(shape: tuple[int, ...], sd: float = 0.03, sc: float = 1.0 / 64.0) -> tuple[torch.Tensor, torch.Tensor]:
        w = _keep((torch.randn(shape) * sd).clamp(-1, 1).to(dev, torch.bfloat16).to(torch.float8_e4m3fn).contiguous())
        return w, _keep(torch.full((shape[0],), sc, dtype=torch.float32, device=dev))

    def _hc(inj: bool) -> object:
        hc = ext.DirectHcWeights()
        nw = _keep(torch.ones((8192,), dtype=torch.bfloat16, device=dev))
        w_di, s_di = _f8((320, 8192), 0.02); s_di[260 if inj else 256 :].zero_()
        w_up, s_up = _f8((8192, 256), 0.02)
        nk = _keep((s_up * -184.6649652337873).to(torch.bfloat16).contiguous())
        hc.norm_w_p1, hc.w_di_fp8, hc.w_di_sc, hc.w_up_fp8, hc.w_up_sc, hc.w_up_sc_negk_bf = (
            ptr(nw), ptr(w_di), ptr(s_di), ptr(w_up), ptr(s_up), ptr(nk))
        return hc

    w_rs, s_rs = _f8((1408, 2048), 0.02); s_rs[:24].mul_(3.0); s_rs[1281:].zero_()
    w_dn, s_dn = _f8((2048, 512), 0.02)
    w13 = _keep((torch.randn((16, 2048, 1024), dtype=torch.bfloat16, device=dev) * 0.02).repeat(16, 1, 1).to(torch.float8_e4m3fn).contiguous())
    s13 = _keep(torch.full((256, 1024), 1.0 / 64.0, dtype=torch.float32, device=dev)); s13_bf = _keep(s13.to(torch.bfloat16).contiguous())
    w2 = _keep((torch.randn((16, 512, 2048), dtype=torch.bfloat16, device=dev) * 0.02).repeat(16, 1, 1).to(torch.float8_e4m3fn).contiguous())
    s2 = _keep(torch.full((256, 2048), 1.0 / 64.0, dtype=torch.float32, device=dev)); s2_bf = _keep(s2.to(torch.bfloat16).contiguous())
    embed_w = _keep((torch.randn((vocab, 2048), dtype=torch.bfloat16, device=dev) * 0.1).contiguous())
    w_lm, s_lm = _f8((vocab, 2048), 0.04, 1.0 / 32.0)
    freqs = torch.outer(torch.arange(max_pos, dtype=torch.float32), 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0)))
    cos_sin = _keep(torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1).to(dev).contiguous())
    w_gq, s_gq = _f8((12416, 2048), 0.02); w_go, s_go = _f8((2048, 4096), 0.02)
    gdn_cw = _keep((torch.randn((4, 8192), dtype=torch.float32, device=dev) * 0.05).contiguous())
    gdn_cb, gdn_gd = _keep(torch.zeros((1,), dtype=torch.float32, device=dev)), _keep(torch.full((32,), -0.5, dtype=torch.float32, device=dev))
    gdn_dt, gdn_nw = _keep(torch.zeros((32,), dtype=torch.float32, device=dev)), _keep(torch.ones((128,), dtype=torch.float32, device=dev))
    gdn_cs = _keep((torch.randn((ring_n, 3, 8192), dtype=torch.bfloat16, device=dev) * 0.05).contiguous()); gdn_cs[4].copy_(gdn_cs[1])
    gdn_ss = _keep((torch.randn((ring_n, 32, 128, 128), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()); gdn_ss[4].copy_(gdn_ss[1])
    w_qi, s_qi = _f8((9856, 2048), 0.03); w_qo, s_qo = _f8((2048, 4096), 0.08, 1.0 / 8.0)
    qn, kn = _keep(torch.zeros((256,), dtype=torch.bfloat16, device=dev)), _keep(torch.zeros((256,), dtype=torch.bfloat16, device=dev))
    iqn, ikn = _keep(torch.zeros((128,), dtype=torch.bfloat16, device=dev)), _keep(torch.zeros((128,), dtype=torch.bfloat16, device=dev))
    qsa_kc = _keep((torch.randn((kv_slots, 2, 256), dtype=torch.bfloat16, device=dev) * 1.6).clamp(-224, 224).to(torch.float8_e4m3fn).contiguous())
    qsa_vc = _keep((torch.randn((kv_slots, 2, 256), dtype=torch.bfloat16, device=dev) * 0.8).clamp(-224, 224).to(torch.float8_e4m3fn).contiguous())
    qsa_bsc = _keep(torch.zeros((blks_p1, 8), dtype=torch.float32, device=dev)); qsa_bsc[:, :4] = 1.0 / 16.0; qsa_bsc[phys_n, :4] = 4.0 / 224.0
    kn_b, vn_b = torch.zeros((128, 2, 256), dtype=torch.bfloat16), torch.zeros((128, 2, 256), dtype=torch.bfloat16)
    kn_b[0::2, :, 64::2], kn_b[0::2, :, 65::2] = 224.0, -224.0; kn_b[1::2] = -kn_b[0::2]; vn_b[:, :, 0::2], vn_b[:, :, 1::2] = 224.0, -224.0
    qsa_kc[phys_n * 128 : (phys_n + 1) * 128].copy_(kn_b.to(dev, torch.float8_e4m3fn))
    qsa_vc[phys_n * 128 : (phys_n + 1) * 128].copy_(vn_b.to(dev, torch.float8_e4m3fn))
    qsa_dsc, qsa_tail = _keep(torch.full((4,), 1.0 / 16.0, dtype=torch.float32, device=dev)), _keep(torch.zeros((tail_n, 128, 2, 512), dtype=torch.bfloat16, device=dev))
    comp_raw = (torch.randn((blks_p1, 32, 128), dtype=torch.bfloat16) * 0.05).contiguous(); comp_raw[0].zero_(); comp_raw[blks].zero_()
    nd = torch.zeros((128,), dtype=torch.bfloat16); nd[64:96], nd[96:128] = 6.0, -6.0
    comp_raw[phys_n, :16], comp_raw[phys_n, 16:] = nd, -nd; comp_raw[t_base + 3].copy_(comp_raw[t_base])
    qsa_comp = _keep(qtpc.pack_qsa_comp_cache(comp_raw).to(dev).contiguous())
    qsa_sum2 = _keep(torch.zeros((blks_p1, 2, 128), dtype=torch.bfloat16, device=dev))
    qsa_rk = _keep((torch.randn((ring_n, 4, 128), dtype=torch.bfloat16, device=dev) * 0.1).contiguous()); qsa_rk[4].copy_(qsa_rk[1])
    qsa_rp = _keep(torch.full((ring_n, 4, 3), 511 * 128 + 8, dtype=torch.int32, device=dev)); qsa_rp[4].copy_(qsa_rp[1])
    ext.DirectSramQsaPrefill(rt, kdir).build_comp_summary_blocks([(ptr(qsa_comp), ptr(qsa_sum2), blks_p1)], list(range(1, blks)), 2)
    m_bsc, m_tail, m_comp, m_sum2, m_rk, m_rp = [_keep(t.clone()) for t in (qsa_bsc, qsa_tail, qsa_comp, qsa_sum2, qsa_rk, qsa_rp)]
    en_w, hn_w = _keep(torch.ones((2048,), dtype=torch.bfloat16, device=dev)), _keep(torch.ones((8192,), dtype=torch.bfloat16, device=dev))
    w_fe, s_fe = _f8((2048, 2048), 0.02); w_fh, s_fh = _f8((2048, 2048), 0.02)

    def _qsa_lw(bsc, tail, comp, sum2, rk, rp):
        lw = ext.DirectLayerWeights()
        for k, v in dict(is_qsa=True, attn_hc=_hc(True), mlp_hc=_hc(True), qsa_w_qkv_idx_fp8=ptr(w_qi), qsa_w_qkv_idx_sc=ptr(s_qi),
                         qsa_w_o_fp8=ptr(w_qo), qsa_w_o_sc=ptr(s_qo), qsa_q_norm_w=ptr(qn), qsa_k_norm_w=ptr(kn), qsa_idx_qn_w=ptr(iqn),
                         qsa_idx_kn_w=ptr(ikn), qsa_key_cache=ptr(qsa_kc), qsa_value_cache=ptr(qsa_vc), qsa_comp_cache=ptr(comp),
                         qsa_comp_summary=ptr(sum2), qsa_raw_ring=ptr(rk), qsa_pos_ring=ptr(rp), qsa_num_kv_slots=kv_slots,
                         qsa_num_blks_p1=blks_p1, qsa_num_ring_slots=ring_n, qsa_kv_is_fp8=True, qsa_kv_blk_sc=ptr(bsc),
                         qsa_kv_def_sc=ptr(qsa_dsc), qsa_kv_tail_bf16=ptr(tail), qsa_num_tail_slots=tail_n, moe_w_rt_se_fp8=ptr(w_rs),
                         moe_w_rt_se_sc=ptr(s_rs), moe_w_se_dn_fp8=ptr(w_dn), moe_w_se_dn_sc=ptr(s_dn), moe_w13_fp8_t=ptr(w13),
                         moe_w13_sc=ptr(s13), moe_w13_sc_bf=ptr(s13_bf), moe_w2_fp8_t=ptr(w2), moe_w2_sc=ptr(s2), moe_w2_sc_bf=ptr(s2_bf)).items():
            setattr(lw, k, v)
        return lw

    lw0 = ext.DirectLayerWeights()
    for k, v in dict(is_qsa=False, attn_hc=_hc(True), mlp_hc=_hc(True), gdn_w_qkvz_ba_fp8=ptr(w_gq), gdn_w_qkvz_ba_sc=ptr(s_gq),
                     gdn_w_out_fp8=ptr(w_go), gdn_w_out_sc=ptr(s_go), gdn_conv_w_t=ptr(gdn_cw), gdn_conv_bias=ptr(gdn_cb),
                     gdn_g_decay=ptr(gdn_gd), gdn_dt_bias=ptr(gdn_dt), gdn_norm_w=ptr(gdn_nw), gdn_conv_state=ptr(gdn_cs),
                     gdn_ssm_state=ptr(gdn_ss), gdn_st_len=3, gdn_num_slots=ring_n, gdn_gid=0, gdn_has_bias=False,
                     gdn_ssm_is_bf16=True, gdn_gate_is_sigmoid=True, moe_w_rt_se_fp8=ptr(w_rs), moe_w_rt_se_sc=ptr(s_rs),
                     moe_w_se_dn_fp8=ptr(w_dn), moe_w_se_dn_sc=ptr(s_dn), moe_w13_fp8_t=ptr(w13), moe_w13_sc=ptr(s13),
                     moe_w13_sc_bf=ptr(s13_bf), moe_w2_fp8_t=ptr(w2), moe_w2_sc=ptr(s2), moe_w2_sc_bf=ptr(s2_bf)).items():
        setattr(lw0, k, v)

    cfg = ext.DirectQwen4ModelConfig()
    for k, v in dict(num_layers=2, vocab_size=vocab, max_pos=max_pos, mrope_sec_h=11, mrope_sec_w=10, rms_norm_eps=1e-6, fp8_max=224.0,
                     qsa_hier_index=True, qsa_hier_subs=2, qsa_hier_cand_blks=256, qsa_hier_min_blks=1024, qsa_shared_v_topk=False,
                     embed_tokens=ptr(embed_w), cos_sin_cache=ptr(cos_sin), final_hc=_hc(False), lm_head_fp8=ptr(w_lm), lm_head_sc=ptr(s_lm),
                     layers=[lw0, _qsa_lw(qsa_bsc, qsa_tail, qsa_comp, qsa_sum2, qsa_rk, qsa_rp)]).items():
        setattr(cfg, k, v)
    cfg.mtp.enabled, cfg.mtp.enorm_w_p1, cfg.mtp.hnorm_w_p1 = True, ptr(en_w), ptr(hn_w)
    cfg.mtp.fc_emb_fp8, cfg.mtp.fc_emb_sc, cfg.mtp.fc_hid_fp8, cfg.mtp.fc_hid_sc = ptr(w_fe), ptr(s_fe), ptr(w_fh), ptr(s_fh)
    cfg.mtp.layer, cfg.mtp.final_hc = _qsa_lw(m_bsc, m_tail, m_comp, m_sum2, m_rk, m_rp), _hc(False)

    monkeypatch.setenv("VLLM_QWEN4_FUSED_MOE_W13_W2", "0")
    monkeypatch.setenv("VLLM_QWEN4_FUSED_MOE_MAX_CNT", "3")
    monkeypatch.setenv("VLLM_QWEN4_FUSED_LM_ARGMAX", "0")
    torch.hpu.synchronize()
    eng = ext.DirectQwen4DecodeEngine(rt, kdir, cfg)
    mut = (gdn_cs, gdn_ss, qsa_rk, qsa_rp, qsa_bsc[t_base : t_base + 4], qsa_comp[t_base : t_base + 4],
           qsa_sum2[t_base : t_base + 4], m_rk, m_rp, m_bsc[t_base : t_base + 4], m_comp[t_base : t_base + 4])
    snap = tuple(t.clone() for t in mut)

    def _mk_io(mb: int, needle: bool):
        for t, s in zip(mut, snap): t.copy_(s)
        qsa_tail.zero_(); m_tail.zero_()
        bt = torch.zeros((B, mb), dtype=torch.int32)
        lp, sl, ids = torch.zeros((B, V), dtype=torch.int32), torch.zeros((B, V), dtype=torch.int32), torch.zeros((B, V), dtype=torch.int32)
        for b in range(B):
            bt[b, : mb - 1], bt[b, mb - 1] = torch.arange(1, mb, dtype=torch.int32), t_base + b
            for v in range(V):
                lp[b, v], sl[b, v], ids[b, v] = (mb - 1) * 128 + 10 + v, (t_base + b) * 128 + 10 + v, (17 * (0 if b == 3 else b) + 3 * v + 5) % vocab
        if needle: bt[3, b_n] = phys_n
        return (ids.reshape(-1).to(dev).contiguous(), lp.reshape(-1).to(dev).contiguous(), sl.reshape(-1).to(dev).contiguous(),
                bt.to(dev).contiguous(), lp.to(dev).contiguous(), torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=dev),
                torch.arange(5, 5 + M, dtype=torch.int32, device=dev))

    def _run_tgt(mb: int, needle: bool = False):
        ids_h, pos_h, slot_h, bt_h, lp_h, ld, st = _mk_io(mb, needle)
        h_o, l_o = torch.empty((M, 2048), dtype=torch.bfloat16, device=dev), torch.empty((M, vocab), dtype=torch.bfloat16, device=dev)
        a = ext.DirectDecodeStepArgs()
        for k, v in dict(B=B, V=V, max_blks=mb, qsa_bt_stride=mb, num_gdn_groups=1, is_mrope3=False, use_inputs_embeds=False,
                         return_multi_hidden=False, input_ids=ptr(ids_h), positions=ptr(pos_h), slot_mapping=ptr(slot_h),
                         qsa_bt=ptr(bt_h), qsa_lpos=ptr(lp_h), gdn_load_slots=ptr(ld), gdn_store_slots=ptr(st),
                         qsa_load_slots=ptr(ld), qsa_store_slots=ptr(st), req_tail_ids=[0, 1, 2, 3],
                         sample_hidden_out=ptr(h_o), logits_out=ptr(l_o)).items():
            setattr(a, k, v)
        eng.mark_sram_weights_dirty(); torch.hpu.synchronize(); eng.run_target_step(a); torch.hpu.synchronize()
        return h_o.cpu(), l_o.cpu()

    def _run_fgd():
        ids_h, pos_h, slot_h, bt_h, lp_h, ld, st = _mk_io(512, False)
        samp, nv, dr = torch.empty((B, V), dtype=torch.int32, device=dev), torch.empty((B,), dtype=torch.int32, device=dev), torch.empty((B, K), dtype=torch.int32, device=dev)
        a = ext.DirectFusedGreedyDecodeArgs()
        for k, v in dict(B=B, V=V, K=K, G=1, max_blks=512, mtp_eff_blks=512, qsa_bt_stride=512, block_size=128, max_model_len=max_pos,
                         pad_slot_id=kv_slots - 1, run_prep=False, run_mtp=True, skip_extra_drafts=False, is_mrope3=False, use_topkp=False,
                         input_ids=ptr(ids_h), positions=ptr(pos_h), slot_mapping=ptr(slot_h), qsa_bt=ptr(bt_h), qsa_lpos=ptr(lp_h),
                         gdn_load_slots=ptr(ld), gdn_store_slots=ptr(st), qsa_load_slots=ptr(ld), qsa_store_slots=ptr(st),
                         mtp_qsa_load_slots=ptr(ld), mtp_qsa_store_slots=ptr(st), draft_scratch_base=24, num_draft_tokens=[K] * B,
                         req_tail_ids=[0, 1, 2, 3], sampled_out=ptr(samp), num_valid_out=ptr(nv), draft_ids_out=ptr(dr)).items():
            setattr(a, k, v)
        eng.mark_sram_weights_dirty(); torch.hpu.synchronize(); eng.run_fused_greedy_decode(a); torch.hpu.synchronize()
        return samp.cpu(), nv.cpu(), dr.cpu()

    # (a) Fused FP8 MoE w13+w2 (MAX_CNT=3) vs unfused (W13_W2=0) at (B=4, V=3, max_blks=512): 0.0 bit-exact
    h_ref, l_ref = _run_tgt(512)
    monkeypatch.setenv("VLLM_QWEN4_FUSED_MOE_W13_W2", "1")
    eng.clear_plan_cache()
    h_fus, l_fus = _run_tgt(512)
    assert torch.isfinite(h_fus).all() and torch.isfinite(l_fus).all()
    assert float((h_fus.float() - h_ref.float()).abs().max().item()) == 0.0
    assert float((l_fus.float() - l_ref.float()).abs().max().item()) == 0.0

    # (b) Fused lm_head epilogue+argmax (1 vs 0) in run_fused_greedy_decode: exact 0-mismatch
    s0, nv0, dr0 = _run_fgd()
    monkeypatch.setenv("VLLM_QWEN4_FUSED_LM_ARGMAX", "1")
    eng.clear_plan_cache()
    s1, nv1, dr1 = _run_fgd()
    assert torch.equal(s1, s0) and torch.equal(nv1, nv0) and torch.equal(dr1, dr0)
    assert bool(((nv1 >= 1) & (nv1 <= V)).all()) and bool(((dr1 >= 0) & (dr1 < vocab)).all())

    # (c) Shared-V QSA (True vs False): <=64K (512 blks) stays 0.0 bit-exact; >64K (2048 blks) preserves needle
    eng.set_qsa_shared_v_topk(True)
    h_sv512, l_sv512 = _run_tgt(512)
    assert float((h_sv512.float() - h_fus.float()).abs().max().item()) == 0.0
    assert float((l_sv512.float() - l_fus.float()).abs().max().item()) == 0.0
    eng.set_qsa_shared_v_topk(False)
    h_pt2k, l_pt2k = _run_tgt(2048, needle=True)
    eng.set_qsa_shared_v_topk(True)
    h_sv2k, l_sv2k = _run_tgt(2048, needle=True)
    _cos = lambda a, b: float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())
    assert torch.isfinite(h_sv2k).all() and torch.isfinite(l_sv2k).all()
    assert _cos(h_sv2k, h_pt2k) > 0.99 and _cos(l_sv2k, l_pt2k) > 0.99
    assert float((h_pt2k.view(B, V, 2048)[3].float() - h_pt2k.view(B, V, 2048)[0].float()).abs().max().item()) > 0.1
    assert float((h_sv2k.view(B, V, 2048)[3].float() - h_sv2k.view(B, V, 2048)[0].float()).abs().max().item()) > 0.1

