#!/usr/bin/env python3
"""Build and run the very same CPU-only admission controller used by strata-poly."""
import os
import pathlib
import shlex
import shutil
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
sources = [root / "engine/tests/core" / (name+".cpp") for name in ("hyper_hep_admission_test","hyper_hms_read_priority_test")]
cxx = os.environ.get("CXX") or ("cl" if os.name == "nt" else "c++")
args = [cxx] if shutil.which(cxx) else shlex.split(cxx)
with tempfile.TemporaryDirectory() as tmp:
    for src in sources:
        exe = pathlib.Path(tmp) / ("hep.exe" if os.name == "nt" else "hep")
        if pathlib.Path(args[0]).stem.lower() in {"cl","clang-cl"}:
            flags = ["/nologo", "/std:c++20", "/EHsc", "/O2", "/Fe:" + str(exe), str(src)]
        else:
            flags = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-pedantic", "-pthread", str(src), "-o", str(exe)]
        subprocess.run(args + flags, check=True, cwd=tmp)
        subprocess.run([str(exe)], check=True, cwd=tmp)
