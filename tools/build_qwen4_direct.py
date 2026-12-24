#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build Intel Gaudi2 Direct 3-Engine runtime (`_vllm_qwen4_direct.so` + `vllm_mme_desc_gen`)."""
from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
from pathlib import Path


def _pybind11_includes() -> list[str]:
    try:
        import pybind11  # type: ignore

        return [f"-I{pybind11.get_include()}"]
    except ImportError:
        pass
    try:
        import torch  # type: ignore

        t_inc = Path(torch.__file__).resolve().parent / "include"
        return [f"-I{t_inc}"]
    except ImportError:
        return []


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    src_dir = repo / "vllm_gaudi" / "ops" / "hpu_direct"
    out_dir = repo / "build" / "hpu"
    out_dir.mkdir(parents=True, exist_ok=True)

    cxx = os.environ.get("CXX", "g++")
    py_inc = sysconfig.get_path("include")
    pyb_inc = _pybind11_includes()
    mit_inc = [
        f"-I{src_dir / 'third_party' / 'habana_mit' / 'hcl'}",
        f"-I{src_dir / 'third_party' / 'habana_mit' / 'synapseai-core' / 'gaudi2'}",
    ]
    common_flags = [
        "-std=c++20",
        "-O3",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-Wno-missing-field-initializers",
        f"-I{src_dir}",
        "-I/usr/include/habanalabs",
        *mit_inc,
    ]
    habana_link = [
        "-L/usr/lib/habanalabs",
        "-Wl,-rpath,/usr/lib/habanalabs",
    ]

    # 1. Compile all Direct TPC-C kernels in kernels/*.c with tpc-clang (-O2 -march=gaudi2 -vlm 80).
    tpc_clang = os.environ.get("TPC_CLANG", "/opt/habanalabs/bin/tpc-clang")
    if not os.path.isfile(tpc_clang):
        tpc_clang = "tpc-clang"
    k_src_dir = src_dir / "kernels"
    k_out_dir = out_dir / "direct_kernels"
    k_out_dir.mkdir(parents=True, exist_ok=True)
    if k_src_dir.is_dir():
        force_k = os.environ.get("FORCE_REBUILD", "0") == "1" or "--force" in sys.argv[1:]
        hdr_mtime = max(
            (p.stat().st_mtime for p in k_src_dir.glob("*.h") if not p.name.startswith(".")),
            default=0.0,
        )
        for c_file in sorted(k_src_dir.glob("*.c")):
            if c_file.name.startswith("."):
                continue
            o_file = k_out_dir / (c_file.stem + ".o")
            dep_mtime = max(c_file.stat().st_mtime, hdr_mtime)
            if c_file.stem.endswith("_bf16"):
                base_c = k_src_dir / (c_file.stem[:-5] + ".c")
                if base_c.is_file():
                    dep_mtime = max(dep_mtime, base_c.stat().st_mtime)
            if not force_k and o_file.is_file() and o_file.stat().st_mtime >= dep_mtime:
                continue
            cmd_k = [
                tpc_clang,
                "-march=gaudi2",
                "-O2",
                "-vlm",
                "80",
                "-max-tensors",
                "16",
                f"-I{k_src_dir}",
                "-c",
                str(c_file),
                "-o",
                str(o_file),
            ]
            print("[build_qwen4_direct] TPC-C:", c_file.name, "->", o_file.name)
            subprocess.check_call(cmd_k)

    # 2. Build pure-CPU MME descriptor generator helper `vllm_mme_desc_gen`.
    gen_bin = out_dir / "vllm_mme_desc_gen"
    cmd_gen = [
        cxx,
        *common_flags,
        str(src_dir / "mme_desc_gen.cpp"),
        str(src_dir / "mme_desc_cache.cpp"),
        "-o",
        str(gen_bin),
        *habana_link,
        "-lSynapse",
        "-ldl",
        "-lpthread",
    ]
    print("[build_qwen4_direct] Building", gen_bin.name)
    subprocess.check_call(cmd_gen)

    # 3. Build Python extension `_vllm_qwen4_direct.so`.
    ext_so = out_dir / "_vllm_qwen4_direct.so"
    cmd_ext = [
        cxx,
        "-shared",
        *common_flags,
        f"-I{py_inc}",
        *pyb_inc,
        str(src_dir / "direct_runtime.cpp"),
        str(src_dir / "mme_desc_cache.cpp"),
        str(src_dir / "direct_fp8_dense.cpp"),
        str(src_dir / "direct_moe_prefill.cpp"),
        str(src_dir / "direct_gdn_prefill.cpp"),
        str(src_dir / "direct_qsa_prefill.cpp"),
        str(src_dir / "direct_qwen4_decode.cpp"),
        str(src_dir / "direct_qwen4_prefill.cpp"),
        str(src_dir / "direct_prefix_xfer.cpp"),
        str(src_dir / "pybind_bridge.cpp"),
        "-o",
        str(ext_so),
        *habana_link,
        "-lSynapse",
        "-lscal",
        "-ldl",
        "-lpthread",
    ]
    print("[build_qwen4_direct] Building", ext_so.name)
    subprocess.check_call(cmd_ext)
    print(f"[build_qwen4_direct] OK: {ext_so} & {gen_bin}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
