#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Install minimal Python 3.11+ stdlib backports into the active Python 3.10 venv.

Intel Gaudi Software 1.24.2 bare-metal Ubuntu 22.04 ships Python 3.10, whereas
recent upstream vLLM (>=0.30/0.33) imports several Python 3.11+ stdlib attributes
(``typing.Self``, ``enum.StrEnum``, ``datetime.UTC``, ``tomllib``,
``asyncio.timeout``).  On Python >=3.11 (including the Ubuntu 24.04 Docker
image), this script is a safe no-op.

Usage:
    python tools/install_py310_compat.py
    python tools/install_py310_compat.py --uninstall
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import sysconfig

MODULE_NAME = "_py310_vllm_compat.py"
PTH_NAME = "zz_py310_vllm_compat.pth"

SHIM_SOURCE = '''\
"""Minimal Python 3.11+ stdlib backports for running vLLM on Habana 1.24.2 (Python 3.10)."""
import sys

if sys.version_info < (3, 11):
    import asyncio
    import datetime
    import enum
    import typing
    import typing_extensions

    # typing backports
    for _name in (
        "Never", "Self", "assert_never", "NotRequired", "Required",
        "Unpack", "TypeVarTuple", "dataclass_transform", "LiteralString",
        "override", "reveal_type", "clear_overloads", "get_overloads",
    ):
        if not hasattr(typing, _name) and hasattr(typing_extensions, _name):
            setattr(typing, _name, getattr(typing_extensions, _name))

    # enum.ReprEnum / StrEnum
    if not hasattr(enum, "ReprEnum"):
        class ReprEnum(enum.Enum):
            pass
        enum.ReprEnum = ReprEnum  # type: ignore[attr-defined]

    if not hasattr(enum, "StrEnum"):
        class StrEnum(str, enum.ReprEnum):
            def __str__(self) -> str:
                return str(self.value)

            def _generate_next_value_(name, start, count, last_values):
                return name.lower()
        enum.StrEnum = StrEnum  # type: ignore[attr-defined]

    # datetime.UTC
    if not hasattr(datetime, "UTC"):
        datetime.UTC = datetime.timezone.utc  # type: ignore[attr-defined]

    # tomllib -> tomli
    if "tomllib" not in sys.modules:
        try:
            import tomli
            sys.modules["tomllib"] = tomli
        except ImportError:
            pass

    # asyncio.timeout -> async_timeout.timeout
    if not hasattr(asyncio, "timeout"):
        try:
            import async_timeout
            asyncio.timeout = async_timeout.timeout  # type: ignore[attr-defined]
        except ImportError:
            pass
'''


def main() -> int:
    parser = argparse.ArgumentParser(description="Install/remove Python 3.10 stdlib compat shim for vLLM.")
    parser.add_argument("--uninstall", action="store_true", help="Remove installed shim files.")
    parser.add_argument("--force", action="store_true", help="Install even when running on Python >= 3.11.")
    args = parser.parse_args()

    site_dir = Path(sysconfig.get_path("purelib"))
    mod_path = site_dir / MODULE_NAME
    pth_path = site_dir / PTH_NAME

    if args.uninstall:
        removed = []
        for path in (pth_path, mod_path):
            if path.exists():
                path.unlink()
                removed.append(str(path))
        print("Removed:" if removed else "Nothing to remove.", ", ".join(removed))
        return 0

    if sys.version_info >= (3, 11) and not args.force:
        print(f"Python {sys.version_info.major}.{sys.version_info.minor} detected; shim not needed.")
        return 0

    mod_path.write_text(SHIM_SOURCE, encoding="utf-8")
    pth_path.write_text("import _py310_vllm_compat\n", encoding="utf-8")
    print(f"Installed Python 3.10 vLLM compat shim into {site_dir}")
    print("Note: ensure `typing-extensions`, `tomli`, and `async-timeout` are installed in this environment.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
