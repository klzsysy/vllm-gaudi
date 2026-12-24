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





