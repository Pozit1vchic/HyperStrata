"""Write a bounded, optional partial replica from an *existing target-model* expert profile.

Outputs are new files. Nothing is installed or enabled; hyper-storage-prepare must verify
all byte ranges before the runtime can use them. Only known GGUFv3 contiguous layouts.
"""
from __future__ import annotations

import argparse
import contextlib
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "terminal" / "tools"))
from gguf_reader import GGUFFile  # existing PolyStrata header reader (no external dependencies)

NAME = re.compile(r"blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.weight\Z")
CHUNK = 4 << 20


def pathname(value: Path, exists: bool) -> Path:
    p = value.resolve(strict=exists)
    if any(c in str(p) for c in ("\r", "\n", "\t")) or str(p).startswith(("\\\\", "//")):
        raise ValueError(f"unusable local path: {p}")
    return p


def layout(files: list[Path]):
    layers = {}
    seen = set()
    for path in files:
        if path in seen:
            raise ValueError("duplicate --shard")
        seen.add(path)
        g = GGUFFile(path)
        tensors = sorted(g.tensors, key=lambda x: x.offset)
        size = path.stat().st_size
        for i, t in enumerate(tensors):
            m = NAME.fullmatch(t.name)
            if not m:
                continue
            n = t.expected_bytes()
            if len(t.shape) != 3 or min(t.shape) <= 0 or n is None or n <= 0 or n % t.shape[-1]:
                raise ValueError(f"unknown expert layout: {t.name}")
            offset = g.data_start + t.offset
            limit = g.data_start + tensors[i+1].offset if i + 1 < len(tensors) else size
            if not g.data_start <= offset < offset+n <= limit <= size:
                raise ValueError(f"expert tensor past its bounds: {t.name}")
            row = layers.setdefault(int(m[1]), {})
            if m[2] in row:
                raise ValueError(f"repeated expert tensor: {t.name}")
            row[m[2]] = (path, offset, n // t.shape[-1], t.shape[-1])
    for layer, row in layers.items():
        if set(row) not in ({"gate_up","down"}, {"gate","up","down"}, {"up","down"}) or len({v[-1] for v in row.values()}) != 1:
            raise ValueError(f"unknown/incomplete expert layer {layer}; give all target shards")
    if not layers:
        raise ValueError("no known expert layer found; refusing to guess byte offsets")
    return layers


def select(layers, profile: Path, budget: int):
    if profile.stat().st_size > 32 << 20:
        raise ValueError("unexpectedly large expert profile")
    counts = {}
    for line in profile.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        tokens = line.split()
        if len(tokens) != 3:
            raise ValueError("expected native profile lines: layer expert count")
        layer, e, n = map(int, tokens)
        if layer in layers and 0 <= e < next(iter(layers[layer].values()))[-1] and n > 0:
            counts[layer,e] = n
    spans = []
    used = selected = 0
    for (layer, expert), hits in sorted(counts.items(), key=lambda p: (-p[1], p[0])):
        parts = [(path, start+expert*stride, stride) for path,start,stride,_ in layers[layer].values()]
        add = sum(p[2] for p in parts)
        if used + add > budget or len(spans)+len(parts) > 256:
            continue
        used += add
        selected += 1
        spans.extend(parts)
    if not selected:
        raise ValueError("no positive compatible entries fit the byte budget")
    spans.sort()
    merged = []
    for path, off, n in spans:
        if merged and merged[-1][0] == path and merged[-1][1]+merged[-1][2] == off:
            p, begin, old = merged[-1]
            merged[-1] = p, begin, old+n
        else:
            merged.append((path, off, n))
    return selected, used, merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, action="append", required=True, help="repeat for every original target GGUF part")
    parser.add_argument("--profile", type=Path, required=True, help="native three-column expert profile belonging to this exact model")
    parser.add_argument("--budget-mib", type=int, required=True)
    parser.add_argument("--pack", type=Path, required=True, help="NEW path on an independent SSD")
    parser.add_argument("--spec", type=Path, required=True, help="NEW local range table")
    args = parser.parse_args()
    if not 1 <= args.budget_mib <= 16384:
        raise ValueError("budget must be 1..16384 MiB")
    sources = [pathname(p, True) for p in args.shard]
    pack, spec = pathname(args.pack, False), pathname(args.spec, False)
    if pack == spec or pack.exists() or spec.exists():
        raise ValueError("choose two distinct NEW output paths")
    selected, size, ranges = select(layout(sources), pathname(args.profile, True), args.budget_mib << 20)
    if shutil.disk_usage(pack.parent).free < size + (64 << 20):
        raise ValueError("not enough headroom for the requested pack plus 64 MiB")
    created = []
    try:
        with contextlib.ExitStack() as stack:
            out = stack.enter_context(pack.open("xb")); created.append(pack)
            tab = stack.enter_context(spec.open("x", encoding="utf-8", newline="\n")); created.append(spec)
            handles = {p: stack.enter_context(p.open("rb")) for p in sources}
            tab.write("HMS-RANGES-1\n")
            for src, start, n in ranges:
                inp = handles[src]; inp.seek(start)
                pos = out.tell(); left = n
                while left:
                    buf = inp.read(min(left, CHUNK))
                    if not buf:
                        raise ValueError("short read; model changed")
                    out.write(buf); left -= len(buf)
                tab.write(f"{src}\t{start}\t{n}\t{pack}\t{pos}\n")
        print(f"Copied {selected} expert(s), {size} bytes, {len(ranges)} range(s). Not enabled: verify spec with hyper-storage-prepare.")
    except BaseException:
        for f in reversed(created):
            f.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as e:
        sys.exit(f"hyper-storage hot pack: {e}")
