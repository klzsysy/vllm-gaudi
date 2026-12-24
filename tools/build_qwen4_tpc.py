#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the optional Intel Gaudi2 Qwen4 TPC-C kernels with the active Habana SDK.

Usage:
  python tools/build_qwen4_tpc.py --ensure   # build only if sources or SDK changed
  python tools/build_qwen4_tpc.py --force    # force full rebuild
  python tools/build_qwen4_tpc.py --check    # verify built libraries match runtime SDK

Outputs in ``<repo>/build/hpu/``:
  - ``libvllm_qwen4_tpc.so``        (add to ``GC_KERNEL_PATH``)
  - ``vllm_qwen4_tpc_bridge.so``    (loaded automatically via ``torch.ops.load_library``)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

KERNELS = (
    ("vllm_gdn_conv", "vllm_gdn_conv_silu.c"),
    ("vllm_gdn_rec_norm", "vllm_gdn_rec_norm.c"),
    ("vllm_gdn_rec_norm_bf16", "vllm_gdn_rec_norm_bf16.c"),
    ("vllm_hc_combine_norm", "vllm_hc_combine_rmsnorm.c"),
    ("vllm_hc_gate_mix", "vllm_hc_gate_mix.c"),
    ("vllm_moe_silu_quant", "vllm_moe_silu_mul_quant.c"),
    ("vllm_moe_router_topk", "vllm_moe_router_topk8.c"),
    ("vllm_qk_norm_rope", "vllm_qk_norm_rope.c"),
    ("vllm_quant_fp8", "vllm_quant_fp8.c"),
    ("vllm_moe_fp8_w13_silu", "vllm_moe_fp8_w13_silu.c"),
    ("vllm_moe_fp8_w2_reduce", "vllm_moe_fp8_w2_reduce.c"),
    ("vllm_qsa_compress", "vllm_qsa_compress.c"),
    ("vllm_qsa_idx_s1", "vllm_qsa_idx_s1.c"),
    ("vllm_qsa_idx_s1r", "vllm_qsa_idx_s1r.c"),
    ("vllm_qsa_idx_s2", "vllm_qsa_idx_s2.c"),
    ("vllm_ple_lookup_fp8", "vllm_ple_lookup_fp8.c"),
    ("vllm_ple_dilated_conv_silu", "vllm_ple_dilated_conv_silu.c"),
    ("vllm_qsa_prefill_score_topk", "vllm_qsa_prefill_score_topk.c"),
    ("vllm_moe_bin_pack", "vllm_moe_bin_pack.c"),
    ("vllm_moe_unpermute_reduce", "vllm_moe_unpermute_reduce.c"),
    ("vllm_qsa_prefill_topk_summed", "vllm_qsa_prefill_topk_summed.c"),
    ("vllm_vocab_topk_bf16", "vllm_vocab_topk_bf16.c"),
    ("vllm_qsa_tile_union_pack", "vllm_qsa_tile_union_pack.c"),
    ("vllm_qsa_mask_unpack", "vllm_qsa_mask_unpack.c"),
    ("vllm_moe_plan256", "vllm_moe_plan256.c"),
    ("vllm_moe_fp8_w13_trans", "vllm_moe_fp8_w13_trans.c"),
    ("vllm_moe_fp8_w2_trans", "vllm_moe_fp8_w2_trans.c"),
    ("vllm_moe_sum_k", "vllm_moe_sum_k.c"),
)

EXTRA_SOURCES = ("params.h", "glue.cpp", "bridge.cpp")
FINGERPRINT_NAME = "qwen4_tpc.fingerprint"
RUNTIME_KEYS = (
    "schema",
    "sources_sha256",
    "python",
    "habana_frameworks",
    "habana_plugin",
    "torch",
    "torch_lib",
)


def _resolve_tpc_clang() -> str | None:
    override = os.environ.get("TPC_CLANG")
    if override:
        p = Path(override)
        return str(p) if p.is_file() and os.access(p, os.X_OK) else None
    for candidate in ("/opt/habanalabs/bin/tpc-clang", "/usr/bin/tpc-clang"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return shutil.which("tpc-clang")


def _resolve_habana_include() -> str | None:
    override = os.environ.get("HABANA_INCLUDE")
    candidates = [override] if override else ["/usr/include/habanalabs", "/opt/habanalabs/include"]
    for directory in candidates:
        if directory and (Path(directory) / "tpc_kernel_lib_interface.h").is_file():
            return directory
    return None


def _stat_sig(path: str | Path | None):
    if not path:
        return None
    try:
        st = os.stat(path)
        return [os.path.realpath(path), st.st_size, st.st_mtime_ns]
    except OSError:
        return None


def _spec_paths(mod_name: str):
    spec = importlib.util.find_spec(mod_name)
    if spec is None:
        return None
    paths = []
    if spec.origin:
        paths.append(os.path.realpath(spec.origin))
    if spec.submodule_search_locations:
        paths.extend(os.path.realpath(p) for p in spec.submodule_search_locations)
    return paths


def compute_fingerprint(root: Path, compiler=None, gxx=None, habana_inc=None) -> dict:
    source = root / "vllm_gaudi" / "ops" / "hpu_qwen4_tpc"
    h = hashlib.sha256()
    input_files = [Path(__file__).resolve()]
    input_files.extend(source / fn for _, fn in KERNELS)
    input_files.extend(source / fn for fn in EXTRA_SOURCES)
    for path in input_files:
        h.update(str(path.name).encode())
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")

    habana_locs = _spec_paths("habana_frameworks") or []
    torch_locs = _spec_paths("torch") or []
    habana_lib_sig = None
    for loc in habana_locs:
        cand = Path(loc) / "torch" / "lib" / "libhabana_pytorch2_plugin.so"
        if cand.is_file():
            habana_lib_sig = _stat_sig(cand)
            break
    torch_lib_sig = None
    for loc in torch_locs:
        p = Path(loc)
        base = p.parent if p.is_file() else p
        cand = base / "lib" / "libtorch_cpu.so"
        if cand.is_file():
            torch_lib_sig = _stat_sig(cand)
            break

    return {
        "schema": 1,
        "sources_sha256": h.hexdigest(),
        "python": [list(sys.version_info[:3]), os.path.realpath(sys.executable)],
        "tpc_clang": _stat_sig(compiler),
        "gxx": _stat_sig(gxx),
        "habana_header": _stat_sig(Path(habana_inc) / "tpc_kernel_lib_interface.h") if habana_inc else None,
        "habana_frameworks": habana_locs,
        "habana_plugin": habana_lib_sig,
        "torch": torch_locs,
        "torch_lib": torch_lib_sig,
    }


def _check_outputs_reason(build: Path, fingerprint: dict, runtime_only: bool = False) -> str | None:
    kernel_lib = build / "libvllm_qwen4_tpc.so"
    bundle_lib = build / "libvllm_qwen4_tpc_bundle.so"
    bridge_lib = build / "vllm_qwen4_tpc_bridge.so"
    fp_file = build / FINGERPRINT_NAME
    if not (kernel_lib.is_file() and bundle_lib.is_file() and bridge_lib.is_file()):
        return "missing built libraries"
    if not fp_file.is_file():
        return "missing fingerprint file"
    try:
        saved = json.loads(fp_file.read_text())
    except (OSError, ValueError):
        return "unreadable fingerprint file"
    if not isinstance(saved, dict):
        return "invalid fingerprint format"
    keys = RUNTIME_KEYS if runtime_only else sorted(set(saved) | set(fingerprint))
    mismatched = [k for k in keys if saved.get(k) != fingerprint.get(k)]
    if mismatched:
        return f"fingerprint mismatch: {', '.join(mismatched)}"
    return None


def _check_prereqs():
    compiler = _resolve_tpc_clang()
    if not compiler:
        return None, "tpc-clang not found (checked TPC_CLANG, PATH, /opt/habanalabs/bin/tpc-clang)"
    gxx = shutil.which("g++")
    if not gxx:
        return None, "g++ compiler not found in PATH"
    habana_inc = _resolve_habana_include()
    if not habana_inc:
        return None, "tpc_kernel_lib_interface.h not found (checked HABANA_INCLUDE, /usr/include/habanalabs)"
    if importlib.util.find_spec("habana_frameworks") is None:
        return None, "habana_frameworks Python package not found in active environment"
    if importlib.util.find_spec("torch") is None:
        return None, "torch Python package not found in active environment"
    return (compiler, gxx, habana_inc), None


def _build_locked(root: Path, build: Path, compiler: str, gxx: str, habana_inc: str, fingerprint: dict) -> None:
    source = root / "vllm_gaudi" / "ops" / "hpu_qwen4_tpc"
    pid = os.getpid()

    def compile_kernel(item):
        sym, filename = item
        obj = build / f"qwen4_{sym}.o"
        tmp_obj = build / f"qwen4_{sym}.{pid}.o"
        subprocess.run(
            [compiler, "-march=gaudi2", "-O2", "-vlm", "80", "-max-tensors", "16", "-c", str(source / filename), "-o", str(tmp_obj)],
            check=True,
        )
        os.replace(tmp_obj, obj)
        return sym, obj

    workers = min(8, max(1, os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        compiled = list(pool.map(compile_kernel, KERNELS))

    asm_lines = [".section .rodata"]
    for sym, obj in compiled:
        asm_lines.append(f".global {sym}_start, {sym}_end")
        asm_lines.append(f"{sym}_start:")
        asm_lines.append(f'.incbin "{obj}"')
        asm_lines.append(f"{sym}_end:")
    asm_lines.append('.section .note.GNU-stack,"",@progbits\n')

    blobs_s = build / "qwen4_blobs.S"
    blobs_o = build / "qwen4_blobs.o"
    blobs_s.write_text("\n".join(asm_lines))
    subprocess.run([gxx, "-fPIC", "-c", str(blobs_s), "-o", str(blobs_o)], check=True)

    kernel_lib = build / "libvllm_qwen4_tpc.so"
    tmp_kernel = build / f"libvllm_qwen4_tpc.so.tmp.{pid}"
    subprocess.run(
        [
            gxx,
            "-shared",
            "-fPIC",
            "-O2",
            f"-I{habana_inc}",
            f"-I{source}",
            str(source / "glue.cpp"),
            str(blobs_o),
            "-o",
            str(tmp_kernel),
        ],
        check=True,
    )
    os.replace(tmp_kernel, kernel_lib)

    # Also build a single-file delegating bundle library (dlopens libtpc_kernels.so)
    # so GC_KERNEL_PATH remains a single regular file compatible with
    # PT_HPU_RECIPE_CACHE_CONFIG disk recipe caching.
    bundle_lib = build / "libvllm_qwen4_tpc_bundle.so"
    tmp_bundle = build / f"libvllm_qwen4_tpc_bundle.so.tmp.{pid}"
    subprocess.run(
        [
            gxx,
            "-shared",
            "-fPIC",
            "-O2",
            "-DVLLM_QWEN4_TPC_BUNDLE=1",
            f"-I{habana_inc}",
            f"-I{source}",
            str(source / "glue.cpp"),
            str(blobs_o),
            "-ldl",
            "-o",
            str(tmp_bundle),
        ],
        check=True,
    )
    os.replace(tmp_bundle, bundle_lib)

    for stale in ("bridge.o", "bridge.o.d", "build.ninja", "vllm_qwen4_tpc_bridge.so"):
        stale_path = build / stale
        if stale_path.exists():
            stale_path.unlink()

    import habana_frameworks.torch  # noqa: F401
    from torch.utils.cpp_extension import load

    package = Path(habana_frameworks.torch.__file__).parent
    os.environ.setdefault("MAX_JOBS", "4")
    load(
        name="vllm_qwen4_tpc_bridge",
        sources=[str(source / "bridge.cpp")],
        build_directory=str(build),
        extra_include_paths=[str(package / "include"), str(source)],
        extra_ldflags=[
            f'-L{package / "lib"}',
            "-lhabana_pytorch2_plugin",
            f'-Wl,-rpath,{package / "lib"}',
        ],
        is_python_module=False,
        verbose=True,
    )

    fp_tmp = build / f"{FINGERPRINT_NAME}.tmp.{pid}"
    fp_tmp.write_text(json.dumps(fingerprint, sort_keys=True, indent=2) + "\n")
    os.replace(fp_tmp, build / FINGERPRINT_NAME)
    print(f"Built Gaudi2 Qwen4 TPC kernels in {build}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build optional Gaudi2 Qwen4 TPC-C kernels.")
    parser.add_argument("--ensure", action="store_true", help="Skip rebuild if outputs match current sources & SDK.")
    parser.add_argument("--check", action="store_true", help="Exit 0 iff built libraries match current sources & SDK.")
    parser.add_argument("--force", action="store_true", help="Force full rebuild.")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    build = Path(os.environ.get("VLLM_QWEN4_TPC_BUILD_DIR", str(root / "build" / "hpu")))

    if args.check:
        rt_fp = compute_fingerprint(root)
        mismatch = _check_outputs_reason(build, rt_fp, runtime_only=True)
        if mismatch is None:
            return 0
        print(f"Gaudi2 Qwen4 TPC kernel check failed ({mismatch}).", file=sys.stderr)
        return 1

    prereqs, reason = _check_prereqs()
    if prereqs is None:
        if args.ensure and not args.force:
            rt_fp = compute_fingerprint(root)
            if _check_outputs_reason(build, rt_fp, runtime_only=True) is None:
                return 0
        print(f"Skipping Gaudi2 Qwen4 TPC kernel build: {reason}", file=sys.stderr)
        return 1

    compiler, gxx, habana_inc = prereqs
    build.mkdir(parents=True, exist_ok=True)
    fingerprint = compute_fingerprint(root, compiler=compiler, gxx=gxx, habana_inc=habana_inc)

    lock_path = build / ".qwen4_tpc.lock"
    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if args.ensure and not args.force and _check_outputs_reason(build, fingerprint) is None:
            print(f"Gaudi2 Qwen4 TPC kernels up to date in {build}")
            return 0
        _build_locked(root, build, compiler, gxx, habana_inc, fingerprint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
