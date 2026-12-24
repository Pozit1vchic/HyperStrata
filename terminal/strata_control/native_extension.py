"""Compile a host CPython extension with the already selected Windows MSVC toolchain.

No package install, no model execution, and no extension import. The output is
bound to the actual build interpreter's ABI and atomically published only on
successful compilation/link. Missing headers or import libraries cleanly fall
back to the pure-Python implementation.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile


def _hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _stamp(path: Path) -> Path:
    return path.with_name(path.name + ".source.json")


def current_msvc(src: Path, binary: Path) -> bool:
    """A missing/stale/partial artifact never silently activates a host path."""
    try:
        stored = json.loads(_stamp(binary).read_text(encoding="utf-8"))
        return stored == {"abi": sys.implementation.cache_tag,
                          "source_sha256": _hash(src), "binary_sha256": _hash(binary)}
    except (OSError, ValueError):
        return False


def build_msvc(src: Path, out: Path, includes: list[str], *, cpp: bool) -> tuple[bool, str]:
    if sys.implementation.name != "cpython" or not out.name.endswith(".pyd"):
        return False, "native accelerator requires CPython on Windows"
    if sysconfig.get_config_var("Py_DEBUG") or sysconfig.get_config_var("Py_GIL_DISABLED"):
        return False, "debug or free-threaded CPython requires a separate accelerator build"
    cl = shutil.which("cl.exe")
    if cl is None:
        return False, "MSVC x64 compiler not found; run from the HyperStrata build environment"
    if not includes:
        return False, "Python.h not found for this interpreter"
    lib = f"python{sys.version_info.major}{sys.version_info.minor}.lib"
    candidates = [
        Path(sys.base_prefix) / "libs" / lib,
        Path(sys.base_exec_prefix) / "libs" / lib,
    ]
    libdir = sysconfig.get_config_var("LIBDIR")
    if libdir:
        candidates.insert(0, Path(libdir) / lib)
    python_import_lib = next((p for p in candidates if p.is_file()), None)
    if python_import_lib is None:
        return False, f"{lib} not found for the selected interpreter"
    try:
        # Keep the temporary DLL in the same filesystem as its destination.
        with tempfile.TemporaryDirectory(prefix="native-extension-", dir=out.parent) as tmp:
            work = Path(tmp)
            dll = work / out.name
            obj = work / (src.stem + ".obj")
            implib = work / (src.stem + ".lib")
            cmd = [cl, "/nologo", "/O2", "/MD", "/LD", "/utf-8",
                   *(("/TP", "/EHsc", "/std:c++17") if cpp else ("/TC", "/std:c11")),
                   *("/I" + p for p in includes), "/Fo" + str(obj), "/Fe" + str(dll),
                   str(src), "/link", "/NOLOGO", "/IMPLIB:" + str(implib), str(python_import_lib)]
            source_hash = _hash(src)
            p = subprocess.run(cmd, cwd=work, stdin=subprocess.DEVNULL, capture_output=True,
                               text=True, errors="replace", timeout=120)
            if p.returncode or not dll.is_file():
                return False, f"MSVC build failed ({p.returncode}): {(p.stdout or '') + (p.stderr or '')}"
            if _hash(src) != source_hash:
                return False, "extension source changed during compilation; retry the build"
            receipt = work / "receipt.json"
            receipt.write_text(json.dumps({"abi": sys.implementation.cache_tag,
                                           "source_sha256": source_hash,
                                           "binary_sha256": _hash(dll)}), encoding="utf-8")
            os.replace(dll, out)
            os.replace(receipt, _stamp(out))
    except (OSError, subprocess.SubprocessError) as e:
        return False, f"MSVC compile/link error: {e}"
    return True, f"built: {out}"
