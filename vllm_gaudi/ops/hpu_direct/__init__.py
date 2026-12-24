# SPDX-License-Identifier: Apache-2.0
"""Intel Gaudi2 Embedded Direct 3-Engine (5xEDMA || 2xMME || 24xTPC) + 48 MiB SRAM backend.

Zero-copy coexistence with PyTorch HPU (`PT_HPU_LAZY_MODE=0`) inside the same process.
IMPORTANT: Call `configure_scal_env()` BEFORE importing `habana_frameworks.torch`
so Synapse/SCAL initializes with `scal_vllm_direct.json` (which adds the dedicated
`vllm_direct0` stream, `vllm_direct_fence0`, and SM2 SOB/Monitor pools while keeping
`tpc_barrier_in_sram=true`).
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Optional

_DIR = Path(__file__).resolve().parent
SCAL_CONFIG_PATH = str(_DIR / "scal_vllm_direct.json")


def configure_scal_env(force: bool = False) -> str:
    """Configure SCAL_CFG_FILE_PATH / SCAL_CONFIG_FILE_PATH for Direct coexistence.

    Must be invoked before `habana_frameworks.torch` initializes the Gaudi2 device.
    """
    if force or not os.environ.get("SCAL_CFG_FILE_PATH"):
        os.environ["SCAL_CFG_FILE_PATH"] = SCAL_CONFIG_PATH
    if force or not os.environ.get("SCAL_CONFIG_FILE_PATH"):
        os.environ["SCAL_CONFIG_FILE_PATH"] = os.environ["SCAL_CFG_FILE_PATH"]
    if not os.environ.get("GC_KERNEL_PATH"):
        repo_root = _DIR.parents[2]
        for cand in (
            repo_root / "build" / "hpu" / "libvllm_qwen4_tpc_bundle.so",
            Path("/usr/lib/habanalabs/libtpc_kernels.so"),
        ):
            if cand.is_file():
                os.environ["GC_KERNEL_PATH"] = str(cand)
                break
    return os.environ["SCAL_CFG_FILE_PATH"]


def _find_extension() -> Optional[Path]:
    env_path = os.environ.get("VLLM_QWEN4_DIRECT_SO")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    repo_root = _DIR.parents[2]
    for cand in [
        repo_root / "build" / "hpu" / "_vllm_qwen4_direct.so",
        _DIR / "_vllm_qwen4_direct.so",
    ]:
        if cand.is_file():
            return cand
    return None


def kernel_build_dir() -> Path:
    """Return the build/hpu directory containing compiled Stage 0 & Direct TPC `.o` ELFs."""
    env_dir = os.environ.get("VLLM_QWEN4_DIRECT_BUILD_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    so = _find_extension()
    if so is not None:
        return so.parent
    return _DIR.parents[2] / "build" / "hpu"


def is_available() -> bool:
    """Return True if the compiled Direct 3-engine extension is present on disk."""
    return _find_extension() is not None


_EXT = None


def load_direct_ext():
    """Load the compiled `_vllm_qwen4_direct.so` extension module."""
    global _EXT
    if _EXT is not None:
        return _EXT
    so = _find_extension()
    if so is None:
        raise RuntimeError(
            "Direct 3-engine extension `_vllm_qwen4_direct.so` not found. "
            "Build it with: python3 tools/build_qwen4_direct.py"
        )
    spec = importlib.util.spec_from_file_location("_vllm_qwen4_direct", str(so))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load spec from {so}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT = mod
    return mod


def tensor_device_ptr(tensor) -> int:
    """Return the live 64-bit Gaudi2 HBM virtual address of a PyTorch HPU tensor.

    Note: ``htexp._data_ptr(tensor)`` returns the underlying storage base address
    and ignores ``tensor.storage_offset()`` on PyTorch HPU; always add the byte
    offset so sliced/aliased views (such as fused router+shared_expert weights)
    resolve to their exact HBM address!
    """
    import habana_frameworks.torch.utils.experimental as htexp  # type: ignore

    return int(htexp._data_ptr(tensor)) + int(tensor.storage_offset()) * int(tensor.element_size())


_DATA_SCRATCH_TENSOR = None


def ensure_hbm_scratch(rt, min_bytes: int = 256 * 1024 * 1024) -> int:
    """Allocate/register a shared PyTorch HPU scratch pool for Direct prefill engines."""
    global _DATA_SCRATCH_TENSOR
    if _DATA_SCRATCH_TENSOR is not None and _DATA_SCRATCH_TENSOR.numel() >= min_bytes:
        return tensor_device_ptr(_DATA_SCRATCH_TENSOR)
    import torch

    # Allocate cleanly via PyTorch HPU caching allocator so KV-cache budgeting tracks it!
    _DATA_SCRATCH_TENSOR = torch.empty((min_bytes,), dtype=torch.uint8, device="hpu")
    torch.hpu.synchronize()
    ptr = tensor_device_ptr(_DATA_SCRATCH_TENSOR)
    rt.set_data_scratch_hbm(ptr, min_bytes)
    return ptr


def get_runtime(scratch_bytes: int = 256 * 1024 * 1024):
    """Return the singleton `DirectRuntime` attached to PyTorch's Gaudi2 device."""
    ext = load_direct_ext()
    rt = ext.DirectRuntime.instance()
    if scratch_bytes > 0:
        ensure_hbm_scratch(rt, scratch_bytes)
    return rt


class ThpHostBuffer:
    """Zero-copy 2 MiB THP Host RAM buffer mapped directly into Gaudi2 PMMU VA space.

    Keeps the mmap + PMMU mapping alive as long as the returned CPU tensor / owner lives.
    """

    def __init__(self, rt, shape: tuple[int, ...], dtype) -> None:
        import ctypes
        import numpy as np
        import torch

        self._rt = rt
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        elem_bytes = torch.empty((), dtype=dtype).element_size()
        n_elems = 1
        for d in self.shape:
            n_elems *= d
        self.nbytes = n_elems * elem_bytes
        self.host_ptr, self.dev_va, self.mapped_bytes = rt.alloc_host_thp(self.nbytes)
        buf = (ctypes.c_uint8 * self.nbytes).from_address(self.host_ptr)
        arr = np.frombuffer(buf, dtype=np.uint8)
        self._u8_tensor = torch.from_numpy(arr)
        self.tensor = self._u8_tensor.view(dtype).reshape(self.shape)

    def close(self) -> None:
        if getattr(self, "dev_va", 0):
            try:
                self._rt.free_host_thp(self.dev_va)
            except Exception:
                pass
            self.dev_va = 0

    def __del__(self) -> None:
        self.close()
