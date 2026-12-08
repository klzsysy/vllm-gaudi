#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline BF16 -> Intel Gaudi2 Safe Per-Channel FP8 converter for Qwen4-35B-A3B.

Converts main language-model and 1-layer MTP linear/MoE/HC/LM-head weights from
BF16 to Gaudi2-safe per-channel E4M3FN (clamped to ``FP8_MAX = 224.0``, strictly
below Gaudi2's E4M3 hardware limit of 240.0 so NaN codes ``0x78..0x7F`` and
``0xF8..0xFF`` never occur).

Kept in lossless BF16/FP32/I64:
- ``embed_tokens``
- All PLE / Engram n-gram shards (pure-PLE shards are hardlinked when possible,
  saving ~38 GiB of disk and speeding up conversion)
- ``visual.*`` Vision Encoder (~0.83 GiB)
- All RMSNorm / LayerNorm weights, biases, ``conv1d``, ``A_log``, ``dt_bias``,
  ``in_proj_a``, ``in_proj_b``, ``block_inject_weight``, ``mlp.gate``,
  ``shared_expert_gate``, ``indexer.*``, and ``mtp.fc_{embedding,hidden}``.

Usage:
    # Auto-detect BF16 model under ~/.cache/huggingface/ and convert to FP8:
    python examples/convert_qwen4_gaudi2_fp8.py --quantize-ple --verify

    # Explicit source and target paths (recommended for single-card 1M context, ~55.7 GiB):
    python examples/convert_qwen4_gaudi2_fp8.py \
        --input-dir /path/to/Qwen4-35B-A3B \
        --output-dir /path/to/Qwen4-35B-A3B-Gaudi2-FP8 \
        --scheme moe_lmhead \
        --quantize-ple \
        --verify

    # Verify an already-converted checkpoint:
    python examples/convert_qwen4_gaudi2_fp8.py \
        --output-dir /path/to/Qwen4-35B-A3B-Gaudi2-FP8 \
        --verify-only
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch

DEFAULT_SOURCE_REPO = "Qwen/Qwen4-35B-A3B"
GAUDI2_SAFE_FP8_MAX = 224.0
# IEEE E4M3FN byte encoding for 224.0 is 0x76 (118); 240.0 is 0x77 (119);
# 0x78..0x7F (and 0xF8..0xFF with sign bit) are NaN on Gaudi2 fp8_143 hardware.
_GAUDI2_MAX_SAFE_MAG_BYTE = 0x76

_MOE_QUANT_SUFFIXES = (
    # 256-expert MoE (40 main layers + MTP layer 0)
    ".mlp.experts.gate_up_proj",
    ".mlp.experts.down_proj",
)

_ATTN_QUANT_SUFFIXES = (
    # GDN linear attention projections (keep in_proj_a / in_proj_b BF16)
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    # QSA full attention projections (keep indexer.* BF16)
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
)

_EXTRA_ALL_MAIN_QUANT_SUFFIXES = _ATTN_QUANT_SUFFIXES + (
    # Shared expert MLP (keep mlp.gate & mlp.shared_expert_gate BF16)
    ".mlp.shared_expert.gate_proj.weight",
    ".mlp.shared_expert.up_proj.weight",
    ".mlp.shared_expert.down_proj.weight",
    # HyperConnection mixers (keep block_inject_weight BF16)
    ".input_mix_weight_down.weight",
    ".input_mix_weight_up.weight",
)

_MOE_ATTN_QUANT_SUFFIXES = _MOE_QUANT_SUFFIXES + _ATTN_QUANT_SUFFIXES
_QUANT_SUFFIXES = _MOE_QUANT_SUFFIXES + _EXTRA_ALL_MAIN_QUANT_SUFFIXES

_QUANT_EXACT = {
    "lm_head.weight",
}

_NEVER_QUANT_PREFIXES = (
    "model.visual.",
    "visual.",
)

_NEVER_QUANT_SUBSTRS = (
    ".ple.",
    ".indexer.",
    "embed_tokens",
    "norm",
    "conv1d",
    "block_inject_weight",
    "shared_expert_gate",
    ".mlp.gate.",
    "in_proj_a",
    "in_proj_b",
    "A_log",
    "dt_bias",
    "fc_embedding",
    "fc_hidden",
)


def is_ple_ngram_shard(name: str) -> bool:
    return ".ple_embedding.ngram_embedding.shard_" in name and name.endswith(".weight")


def should_quantize_tensor(
    name: str,
    quantize_lm_head: bool = True,
    scheme: str = "moe_lmhead",
    quantize_ple: bool = False,
) -> bool:
    """Return True if checkpoint tensor ``name`` belongs in Gaudi2 Safe FP8.

    Schemes:
    - ``moe_lmhead`` (default, fastest on Gaudi2): quantizes 256-expert MoE
      weights (90% of HBM weights) + ``lm_head`` (1.88x faster at BS=1), while
      keeping small attention/HC/shared-expert projections in BF16 to avoid
      per-call dynamic-quant TPC overhead (~10-13 ms/step saved).
    - ``all_main``: also quantizes GDN/QSA/HC/shared-expert projections.
    - ``quantize_ple=True``: also quantizes the 128 PLE n-gram table shards
      (38.15 -> 19.07 GiB) with per-shard Gaudi2 Safe FP8 scales so PLE fits
      entirely in HBM alongside native 1M-token KV cache.
    """
    if name.startswith(_NEVER_QUANT_PREFIXES):
        return False
    if quantize_ple and is_ple_ngram_shard(name):
        return True
    if any(sub in name for sub in _NEVER_QUANT_SUBSTRS):
        return False
    if name in _QUANT_EXACT:
        return quantize_lm_head
    if scheme == "moe_lmhead":
        return name.endswith(_MOE_QUANT_SUFFIXES)
    if scheme == "moe_attn_lmhead":
        return name.endswith(_MOE_ATTN_QUANT_SUFFIXES)
    if scheme == "all_main":
        return name.endswith(_QUANT_SUFFIXES)
    raise ValueError(
        f"Unsupported scheme {scheme!r}; expected 'moe_lmhead', 'moe_attn_lmhead', or 'all_main'"
    )


def quantize_per_tensor_gaudi2_fp8(
    tensor: torch.Tensor,
    fp8_max: float = GAUDI2_SAFE_FP8_MAX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a PLE embedding shard with one Gaudi2-safe FP32 scale."""
    w_f32 = tensor.float()
    if not torch.isfinite(w_f32).all():
        raise ValueError("Source PLE shard contains non-finite values (NaN/Inf)")
    amax = w_f32.abs().max()
    scale = ((amax + 1e-8) / fp8_max).to(torch.float32).reshape(1)
    q = (w_f32 / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    mag_bytes = q.view(torch.uint8) & 0x7F
    max_mag = int(mag_bytes.max().item()) if mag_bytes.numel() > 0 else 0
    if max_mag > _GAUDI2_MAX_SAFE_MAG_BYTE:
        raise RuntimeError(
            f"Quantized FP8 PLE shard produced unsafe magnitude byte 0x{max_mag:02x} "
            f"(limit 0x{_GAUDI2_MAX_SAFE_MAG_BYTE:02x} for Gaudi2)"
        )
    if not torch.isfinite(scale).all():
        raise RuntimeError("Quantized PLE scale contains non-finite values")
    return q.contiguous(), scale.contiguous()


def quantize_per_channel_gaudi2_fp8(
    tensor: torch.Tensor,
    fp8_max: float = GAUDI2_SAFE_FP8_MAX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D ``[N, K]`` or 3D ``[E, N, K]`` tensor along its last dim."""
    if tensor.ndim not in (2, 3):
        raise ValueError(
            f"Expected 2D or 3D weight tensor for per-channel FP8, got shape {tuple(tensor.shape)}"
        )
    w_f32 = tensor.float()
    if not torch.isfinite(w_f32).all():
        raise ValueError("Source weight contains non-finite values (NaN/Inf)")

    # Per-output-channel inverse scale: [N] or [E, N] in float32.
    amax = w_f32.abs().amax(dim=-1)
    scale_inv = ((amax + 1e-8) / fp8_max).to(torch.float32)
    q = (w_f32 / scale_inv.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)

    # Verify zero Gaudi2-NaN bit patterns (magnitude byte <= 0x76 for fp8_max <= 224).
    mag_bytes = q.view(torch.uint8) & 0x7F
    max_mag = int(mag_bytes.max().item()) if mag_bytes.numel() > 0 else 0
    if max_mag > _GAUDI2_MAX_SAFE_MAG_BYTE:
        raise RuntimeError(
            f"Quantized FP8 tensor produced unsafe magnitude byte 0x{max_mag:02x} "
            f"(limit 0x{_GAUDI2_MAX_SAFE_MAG_BYTE:02x} for Gaudi2)"
        )
    if not torch.isfinite(scale_inv).all():
        raise RuntimeError("Quantized scale_inv contains non-finite values")
    return q.contiguous(), scale_inv.contiguous()


def _default_hf_home() -> Path:
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home).expanduser()
    return Path.home() / ".cache" / "huggingface"


def _is_valid_bf16_checkpoint_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    cfg_path = path / "config.json"
    if not cfg_path.is_file():
        return False
    has_weights = (path / "model.safetensors.index.json").is_file() or (path / "model.safetensors").is_file()
    if not has_weights:
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("gaudi2_fp8_config") is not None:
            return False
    except (OSError, ValueError):
        return False
    return True


def discover_hf_cache_model(repo_id: str = DEFAULT_SOURCE_REPO) -> tuple[Path | None, list[str]]:
    """Locate a cached BF16 model snapshot under ``$HF_HOME`` / ``~/.cache/huggingface/``."""
    repo_clean = repo_id.strip().strip("/")
    parts = repo_clean.split("/", 1)
    model_name = parts[-1]
    hub_folder = f"models--{repo_clean.replace('/', '--')}"

    hf_roots: list[Path] = []
    for raw in (os.environ.get("HF_HOME", "").strip(), str(Path.home() / ".cache" / "huggingface")):
        if raw:
            p = Path(raw).expanduser()
            if p not in hf_roots:
                hf_roots.append(p)

    hub_roots: list[Path] = []
    for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            p = Path(raw).expanduser()
            if p not in hub_roots:
                hub_roots.append(p)
    for root in hf_roots:
        hub = root / "hub"
        if hub not in hub_roots:
            hub_roots.append(hub)

    checked: list[str] = []

    # 1. Standard HuggingFace Hub cache: <hub>/models--org--name/snapshots/<rev>
    for hub in hub_roots:
        repo_dir = hub / hub_folder
        snap_root = repo_dir / "snapshots"
        checked.append(str(snap_root / "*"))
        if snap_root.is_dir():
            candidates: list[Path] = []
            ref_main = repo_dir / "refs" / "main"
            if ref_main.is_file():
                rev = ref_main.read_text(encoding="utf-8").strip()
                if rev:
                    candidates.append(snap_root / rev)
            other_snaps = sorted(
                (p for p in snap_root.iterdir() if p.is_dir() and p not in candidates),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            candidates.extend(other_snaps)
            for cand in candidates:
                if _is_valid_bf16_checkpoint_dir(cand):
                    return cand, checked

    # 2. Direct local directories (e.g. hfd.sh --local-dir ~/.cache/huggingface/Qwen4-35B-A3B)
    for root in hf_roots:
        direct_cands = [root / model_name]
        if len(parts) == 2:
            direct_cands.append(root / parts[0] / parts[1])
        for cand in direct_cands:
            checked.append(str(cand))
            if _is_valid_bf16_checkpoint_dir(cand):
                return cand, checked

    return None, checked


def _format_missing_model_message(repo_id: str, checked: list[str], explicit_dir: Path | None = None) -> str:
    model_name = repo_id.strip().strip("/").split("/")[-1]
    lines: list[str] = []
    if explicit_dir is not None:
        lines.append(f"[ERROR] No valid safetensors checkpoint found in --input-dir: {explicit_dir}")
    else:
        lines.append(f"[ERROR] Could not find BF16 model '{repo_id}' in default HuggingFace cache.")
        lines.append("Checked locations:")
        for loc in checked:
            lines.append(f"  - {loc}")
    lines.extend([
        "",
        f"Please pass --input-dir /path/to/{model_name}, or download it first with hfd.sh:",
        "  wget https://hf-mirror.com/hfd/hfd.sh && chmod +x hfd.sh",
        f"  ./hfd.sh {repo_id} --local-dir ~/.cache/huggingface/{model_name}",
    ])
    return "\n".join(lines)


def _link_or_copy(src: Path, dst: Path, hardlink: bool) -> str:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    # Resolve symlinks (HuggingFace Hub snapshot files are relative symlinks to ../../blobs/*)
    # so output hardlinks/copies always refer to the real blob and remain valid standalone.
    src_real = src.resolve()
    if hardlink:
        try:
            os.link(src_real, dst)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(src_real, dst)
    return "copy"


def _process_shard(
    shard_name: str,
    tensor_names: list[str],
    input_dir: Path,
    output_dir: Path,
    fp8_max: float,
    quantize_lm_head: bool,
    scheme: str,
    quantize_ple: bool,
    hardlink_untouched: bool,
) -> dict[str, Any]:
    src_path = input_dir / shard_name
    dst_path = output_dir / shard_name
    quant_names = [
        n
        for n in tensor_names
        if should_quantize_tensor(
            n, quantize_lm_head, scheme=scheme, quantize_ple=quantize_ple
        )
    ]

    orig_bytes = src_path.stat().st_size
    if not quant_names:
        mode = _link_or_copy(src_path, dst_path, hardlink=hardlink_untouched)
        return {
            "shard": shard_name,
            "mode": mode,
            "quantized_count": 0,
            "orig_bytes": orig_bytes,
            "new_bytes": dst_path.stat().st_size,
            "weight_map_entries": {n: shard_name for n in tensor_names},
        }

    out_tensors: dict[str, torch.Tensor] = {}
    weight_map_entries: dict[str, str] = {}
    quant_set = set(quant_names)

    with safe_open(str(src_path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        for name in tensor_names:
            t = f.get_tensor(name)
            if name in quant_set:
                if is_ple_ngram_shard(name):
                    q, s = quantize_per_tensor_gaudi2_fp8(t, fp8_max=fp8_max)
                    scale_name = f"{name}_scale"
                else:
                    q, s = quantize_per_channel_gaudi2_fp8(t, fp8_max=fp8_max)
                    scale_name = f"{name}_scale_inv"
                out_tensors[name] = q
                out_tensors[scale_name] = s
                weight_map_entries[name] = shard_name
                weight_map_entries[scale_name] = shard_name
            else:
                out_tensors[name] = t
                weight_map_entries[name] = shard_name

    tmp_path = output_dir / f".{shard_name}.tmp.{os.getpid()}"
    try:
        save_file(out_tensors, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, dst_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return {
        "shard": shard_name,
        "mode": "quantized",
        "quantized_count": len(quant_names),
        "orig_bytes": orig_bytes,
        "new_bytes": dst_path.stat().st_size,
        "weight_map_entries": weight_map_entries,
    }


def _verify_shard(shard_path: Path, expected_tensors: list[str] | None) -> tuple[int, int]:
    fp8_count = 0
    scale_count = 0
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if expected_tensors is not None:
            missing = [k for k in expected_tensors if k not in keys]
            if missing:
                raise RuntimeError(f"{shard_path.name} missing {len(missing)} tensors (e.g. {missing[0]})")
        for name in keys:
            t = f.get_tensor(name)
            if t.dtype == torch.float8_e4m3fn:
                fp8_count += 1
                if t.numel() > 0:
                    max_mag = int((t.view(torch.uint8) & 0x7F).max().item())
                    if max_mag > _GAUDI2_MAX_SAFE_MAG_BYTE:
                        raise RuntimeError(
                            f"{shard_path.name}:{name} has unsafe Gaudi2 FP8 byte 0x{max_mag:02x} "
                            f"(limit 0x{_GAUDI2_MAX_SAFE_MAG_BYTE:02x})"
                        )
            elif name.endswith(("_scale_inv", "_scale")):
                scale_count += 1
                if not torch.isfinite(t.float()).all():
                    raise RuntimeError(f"{shard_path.name}:{name} contains non-finite scale values")
    return fp8_count, scale_count


def verify_checkpoint(output_dir: Path, workers: int = 8) -> dict[str, Any]:
    """Verify Gaudi2 FP8 byte safety (<=0x76), finite scales, and index integrity."""
    t0 = time.perf_counter()
    cfg_path = output_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if "gaudi2_fp8_config" not in cfg:
        raise RuntimeError(f"{cfg_path} is missing 'gaudi2_fp8_config' metadata")
    if cfg.get("quantization_config") is not None:
        raise RuntimeError(
            f"{cfg_path} sets 'quantization_config', which triggers stock Fp8Config instead of Gaudi2 Safe FP8"
        )

    index_path = output_dir / "model.safetensors.index.json"
    single_path = output_dir / "model.safetensors"
    shard_items: list[tuple[Path, list[str] | None]] = []
    if index_path.is_file():
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_to_tensors: dict[str, list[str]] = {}
        for tname, sname in weight_map.items():
            shard_to_tensors.setdefault(sname, []).append(tname)
        for sname, tnames in sorted(shard_to_tensors.items()):
            sp = output_dir / sname
            if not sp.is_file():
                raise FileNotFoundError(f"Indexed shard missing: {sp}")
            shard_items.append((sp, tnames))
    elif single_path.is_file():
        shard_items.append((single_path, None))
    else:
        raise FileNotFoundError(f"Neither {index_path} nor {single_path} found in {output_dir}")

    total_fp8 = 0
    total_scales = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_verify_shard, sp, tnames) for sp, tnames in shard_items]
        for fut in as_completed(futs):
            fc, sc = fut.result()
            total_fp8 += fc
            total_scales += sc

    elapsed = time.perf_counter() - t0
    print(
        f"Verified {len(shard_items)} shard(s) in {elapsed:.1f}s: "
        f"{total_fp8} FP8 tensors (all |byte| <= 0x{_GAUDI2_MAX_SAFE_MAG_BYTE:02x}), "
        f"{total_scales} finite scale tensors, config OK."
    )
    return {
        "shards": len(shard_items),
        "fp8_tensors": total_fp8,
        "scale_tensors": total_scales,
        "elapsed_sec": elapsed,
    }


def convert_checkpoint(
    input_dir: Path,
    output_dir: Path,
    fp8_max: float = GAUDI2_SAFE_FP8_MAX,
    quantize_lm_head: bool = True,
    scheme: str = "moe_lmhead",
    quantize_ple: bool = False,
    workers: int = 8,
    hardlink_untouched: bool = True,
    source_repo: str | None = None,
    source_revision: str | None = None,
    verify: bool = False,
) -> dict[str, Any]:
    if not (0.0 < fp8_max <= GAUDI2_SAFE_FP8_MAX):
        raise ValueError(
            f"fp8_max must be in (0, {GAUDI2_SAFE_FP8_MAX}] for Gaudi2 safety, got {fp8_max}"
        )

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = input_dir / "model.safetensors.index.json"
    single_path = input_dir / "model.safetensors"
    is_sharded = index_path.exists()
    if is_sharded:
        with index_path.open("r", encoding="utf-8") as f:
            index_data = json.load(f)
        weight_map: dict[str, str] = index_data["weight_map"]
        shard_to_tensors: dict[str, list[str]] = {}
        for tensor_name, shard_name in weight_map.items():
            shard_to_tensors.setdefault(shard_name, []).append(tensor_name)
    elif single_path.exists():
        index_data = {"metadata": {}}
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            shard_to_tensors = {"model.safetensors": list(f.keys())}
    else:
        raise FileNotFoundError(
            f"Expected sharded index {index_path} or single file {single_path}"
        )

    # Copy non-safetensors metadata/tokenizer files first (resolve HF snapshot symlinks,
    # skip transient download/VCS directories like .cache and .git).
    for entry in sorted(input_dir.iterdir()):
        if entry.name.endswith(".safetensors") or entry.name in (
            "model.safetensors.index.json",
            "config.json",
            ".cache",
            ".git",
        ):
            continue
        dst = output_dir / entry.name
        src_entry = entry.resolve()
        if src_entry.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src_entry, dst)
        else:
            shutil.copy2(src_entry, dst)

    new_weight_map: dict[str, str] = {}
    total_quantized = 0
    total_orig_bytes = 0
    total_new_bytes = 0
    hardlinked_shards = 0
    quantized_shards = 0

    shards_sorted = sorted(shard_to_tensors.items())
    print(
        f"Converting {len(shards_sorted)} shards from {input_dir} -> {output_dir} "
        f"(scheme={scheme}, quantize_ple={quantize_ple}, fp8_max={fp8_max}, workers={workers}, "
        f"hardlink_untouched={hardlink_untouched})"
    )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = {
            ex.submit(
                _process_shard,
                shard_name,
                tensor_names,
                input_dir,
                output_dir,
                fp8_max,
                quantize_lm_head,
                scheme,
                quantize_ple,
                hardlink_untouched,
            ): shard_name
            for shard_name, tensor_names in shards_sorted
        }
        completed = 0
        for fut in as_completed(futures):
            res = fut.result()
            completed += 1
            new_weight_map.update(res["weight_map_entries"])
            total_quantized += res["quantized_count"]
            total_orig_bytes += res["orig_bytes"]
            total_new_bytes += res["new_bytes"]
            if res["mode"] == "hardlink":
                hardlinked_shards += 1
            elif res["mode"] == "quantized":
                quantized_shards += 1
            if completed % 10 == 0 or completed == len(shards_sorted):
                print(
                    f"  [{completed:2d}/{len(shards_sorted)}] "
                    f"{res['shard']} ({res['mode']}, q={res['quantized_count']})"
                )

    # Write updated model.safetensors.index.json for sharded checkpoints.
    if is_sharded:
        index_meta: dict[str, Any] = {
            **(index_data.get("metadata") or {}),
            "total_size": total_new_bytes,
            "gaudi2_fp8_format": "e4m3fnuz_per_channel",
            "gaudi2_fp8_max": fp8_max,
        }
        if source_revision:
            index_meta["source_revision"] = source_revision
        new_index = {
            "metadata": index_meta,
            "weight_map": dict(sorted(new_weight_map.items())),
        }
        with (output_dir / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
            json.dump(new_index, f, indent=2)

    # Update config.json with gaudi2_fp8_config marker (without triggering stock Fp8Config).
    with (input_dir / "config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    is_all_main = scheme == "all_main"
    has_fp8_attn = scheme in ("moe_attn_lmhead", "all_main")
    fp8_meta: dict[str, Any] = {
        "format": "e4m3fnuz_per_channel",
        "fp8_max": float(fp8_max),
        "scheme": f"qwen4_{scheme}",
        "fp8_moe": True,
        "fp8_lm_head": bool(quantize_lm_head),
        "fp8_attn": has_fp8_attn,
        "fp8_hc": is_all_main,
        "fp8_shared_expert": is_all_main,
        "fp8_ple": bool(quantize_ple),
        "quantize_lm_head": bool(quantize_lm_head),
        "scale_suffix": "_scale_inv",
    }
    if source_repo or source_revision:
        src_info: dict[str, Any] = {"converted_at": datetime.now(timezone.utc).strftime("%Y-%m-%d")}
        if source_repo:
            src_info["repo_id"] = source_repo
        if source_revision:
            src_info["revision"] = source_revision
        fp8_meta["source_conversion"] = src_info
    cfg["gaudi2_fp8_config"] = fp8_meta
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"]["gaudi2_fp8_config"] = fp8_meta

    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    elapsed = time.perf_counter() - t0
    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "quantized_tensors": total_quantized,
        "quantized_shards": quantized_shards,
        "hardlinked_shards": hardlinked_shards,
        "orig_gib": total_orig_bytes / (1024**3),
        "new_gib": total_new_bytes / (1024**3),
        "saved_gib": (total_orig_bytes - total_new_bytes) / (1024**3),
        "elapsed_sec": elapsed,
    }
    print(
        f"Done in {elapsed:.1f}s: quantized {total_quantized} tensors across "
        f"{quantized_shards} shards ({hardlinked_shards} pure-PLE/untouched shards hardlinked). "
        f"Total size: {summary['orig_gib']:.2f} GiB -> {summary['new_gib']:.2f} GiB "
        f"(saved {summary['saved_gib']:.2f} GiB HBM weights)."
    )
    if verify:
        summary["verification"] = verify_checkpoint(output_dir, workers=workers)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Qwen4-35B-A3B BF16 checkpoint to Gaudi2 Safe Per-Channel FP8."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="",
        help="Source BF16 checkpoint directory. If omitted or empty, searches "
        "$HF_HOME / ~/.cache/huggingface/ automatically.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Target FP8 checkpoint directory (default: $HF_HOME/<model>-Gaudi2-FP8, "
        "i.e. ~/.cache/huggingface/Qwen4-35B-A3B-Gaudi2-FP8).",
    )
    parser.add_argument("--fp8-max", type=float, default=GAUDI2_SAFE_FP8_MAX)
    parser.add_argument(
        "--scheme",
        choices=("moe_lmhead", "moe_attn_lmhead", "all_main"),
        default="moe_lmhead",
        help="moe_lmhead (default, fastest on Gaudi2) quantizes 256E MoE + lm_head; "
        "moe_attn_lmhead also quantizes GDN/QSA projections (keeping HC/shared_expert BF16); "
        "all_main also quantizes HC/shared-expert projections.",
    )
    parser.add_argument("--no-quantize-lm-head", action="store_true")
    parser.add_argument(
        "--quantize-ple",
        action="store_true",
        help="Quantize the 128 PLE n-gram table shards (38.15 -> 19.07 GiB) to "
        "Gaudi2 Safe FP8 (per-shard scale, cos=0.99965) for HBM residency "
        "(recommended for single-card native 1M context).",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--copy-untouched",
        action="store_true",
        help="Copy untouched shards instead of hardlinking.",
    )
    parser.add_argument(
        "--source-repo",
        type=str,
        default=None,
        help=f"Optional source HF repo_id to search/record (default lookup: {DEFAULT_SOURCE_REPO}).",
    )
    parser.add_argument("--source-revision", type=str, default=None, help="Optional source commit SHA to record.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run post-conversion safety and integrity verification on --output-dir.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip conversion and only verify an existing --output-dir checkpoint.",
    )
    args = parser.parse_args()

    lookup_repo = (args.source_repo or DEFAULT_SOURCE_REPO).strip()
    model_name = lookup_repo.strip("/").split("/")[-1]
    raw_out = (args.output_dir or "").strip()
    output_dir = Path(raw_out).expanduser() if raw_out else (_default_hf_home() / f"{model_name}-Gaudi2-FP8")

    if args.verify_only:
        verify_checkpoint(output_dir, workers=args.workers)
        return

    raw_in = (args.input_dir or "").strip()
    if raw_in:
        input_dir = Path(raw_in).expanduser()
        has_weights = (
            input_dir.is_dir()
            and ((input_dir / "model.safetensors.index.json").is_file() or (input_dir / "model.safetensors").is_file())
            and (input_dir / "config.json").is_file()
        )
        if not has_weights:
            print(_format_missing_model_message(lookup_repo, [], explicit_dir=input_dir), file=sys.stderr)
            raise SystemExit(2)
    else:
        found, checked = discover_hf_cache_model(lookup_repo)
        if found is None:
            print(_format_missing_model_message(lookup_repo, checked), file=sys.stderr)
            raise SystemExit(2)
        input_dir = found
        print(f"Auto-detected BF16 model in HuggingFace cache: {input_dir}")

    if input_dir.resolve() == output_dir.resolve():
        parser.error("--input-dir and --output-dir must be different directories.")

    convert_checkpoint(
        input_dir=input_dir,
        output_dir=output_dir,
        fp8_max=args.fp8_max,
        quantize_lm_head=not args.no_quantize_lm_head,
        scheme=args.scheme,
        quantize_ple=args.quantize_ple,
        workers=args.workers,
        hardlink_untouched=not args.copy_untouched,
        source_repo=args.source_repo,
        source_revision=args.source_revision,
        verify=args.verify,
    )


if __name__ == "__main__":
    main()
