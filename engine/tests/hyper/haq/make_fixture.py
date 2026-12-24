#!/usr/bin/env python3
"""Writes a tiny GGUF v3 with one F32 test tensor. Does not overwrite an existing file."""
from pathlib import Path
import struct
import sys
import hashlib

def make():
    name = b"demo.weight"
    header = (b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
              + struct.pack("<Q",len(name)) + name
              + struct.pack("<IQQIQ", 2, 32, 4, 0, 0))
    header += bytes((-len(header)) % 32)
    values = [float((i*5)%27-13)/8 for i in range(128)]
    return header + struct.pack("<128f",*values)

if __name__ == "__main__":
    if len(sys.argv)!=2:
        raise SystemExit("usage: python make_fixture.py NEW_FILE.gguf")
    data=make()
    with Path(sys.argv[1]).open("xb") as f:
        f.write(data)
    print(f"demo.weight (F32, 32x4), {len(data)} bytes; SHA256 {hashlib.sha256(data).hexdigest()}")

