"""Read-only, bounded GGUF header audit for the two-shard NemoChonk MTP layout."""
from __future__ import annotations

import argparse
import json
import mmap
import re
import struct
import sys
from pathlib import Path

CAP = 64 * 1024 * 1024
FMT = ("B", "b", "H", "h", "I", "i", "f", "?", None, None, "Q", "q", "d")
META = {"general.architecture", "nemochonk.block_count", "nemochonk.nextn_predict_layers",
        "nemochonk.embedding_length", "split.no", "split.count", "split.tensors.count"}
REQUIRED = """nextn.eh_proj.weight nextn.enorm.weight nextn.hnorm.weight attn_norm.weight
attn_k.weight attn_q.weight attn_v.weight attn_output.weight ffn_norm.weight
indexer.attn_k.weight indexer.attn_q_b.weight indexer.proj.weight indexer.k_norm.weight
indexer.k_norm.bias indexer.q_norm.weight indexer.q_norm.bias ffn_pre_exp_norm.weight
ffn_routed_norm.weight ffn_latent_down.weight ffn_latent_up.weight ffn_gate_inp.weight
ffn_down_shexp.weight ffn_up_shexp.weight ffn_up_exps.weight ffn_down_exps.weight""".split()


class Invalid(ValueError):
    pass


class Reader:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def advance(self, n):
        pos = self.pos
        if n < 0 or n > len(self.data) - pos:
            raise Invalid("truncated header or metadata exceeds 64 MiB limit")
        self.pos += n
        return pos

    def num(self, fmt):
        return struct.unpack_from("<" + fmt, self.data, self.advance(struct.calcsize("<" + fmt)))[0]

    def string(self, keep=False):
        n = self.num("Q")
        p = self.advance(n)
        if keep:
            if n > 4096:
                raise Invalid("oversize metadata/tensor name")
            return self.data[p:p+n].decode("utf-8")
        return None

    def value(self, typ, keep):
        if not 0 <= typ < len(FMT):
            raise Invalid(f"unsupported GGUF value type {typ}")
        if typ == 8:
            return self.string(keep)
        if typ == 9:
            sub, count = self.num("I"), self.num("Q")
            if count > 4_000_000 or sub >= len(FMT) or sub == 9:
                raise Invalid("invalid or oversize metadata array")
            if sub == 8:
                for _ in range(count):
                    self.string()
            else:
                self.advance(count * struct.calcsize("<" + FMT[sub]))
            return None
        return self.num(FMT[typ])


def header(path):
    with path.open("rb") as f:
        size = f.seek(0, 2)
        if size < 24:
            raise Invalid("short GGUF file")
        with mmap.mmap(f.fileno(), min(size, CAP), access=mmap.ACCESS_READ) as data:
            r = Reader(data)
            if r.num("I") != 0x46554747 or r.num("I") not in (2, 3):
                raise Invalid("not little-endian GGUF v2/v3")
            nt, nk = r.num("Q"), r.num("Q")
            if nt > 65536 or nk > 16384:
                raise Invalid("unreasonable tensor or metadata count")
            meta, names = {}, {}
            for _ in range(nk):
                key = r.string(True)
                val = r.value(r.num("I"), key in META)
                if key in META:
                    if key in meta:
                        raise Invalid("duplicate metadata: " + key)
                    meta[key] = val
            for _ in range(nt):
                name, nd = r.string(True), r.num("I")
                if not 1 <= nd <= 4 or name in names:
                    raise Invalid("invalid or duplicate tensor descriptor")
                shape = tuple(r.num("Q") for _ in range(nd))
                ty, offset = r.num("I"), r.num("Q")
                if not all(shape):
                    raise Invalid("empty tensor dimension")
                names[name] = (shape, ty)
            return meta, names, {"file": path.name, "bytes": size, "header_bytes": r.pos, "tensors": nt}


def audit(first):
    m = re.fullmatch(r"(.+)-00001-of-00002(\.gguf)", first.name, re.I)
    if not m:
        raise Invalid("pass the first -00001-of-00002.gguf shard (two-shard layout only)")
    pair = (first, first.with_name(m.group(1) + "-00002-of-00002" + m.group(2)))
    parts = [header(p) for p in pair]
    files = [part[2] for part in parts]
    first_meta = parts[0][0]
    names = {}
    for i, (meta, tensors, _) in enumerate(parts):
        if meta.get("split.no") != i or meta.get("split.count") != 2:
            raise Invalid("inconsistent GGUF split index/count")
        if meta.get("split.tensors.count") != sum(row["tensors"] for row in files):
            raise Invalid("inconsistent GGUF split tensor total")
        if names.keys() & tensors.keys():
            raise Invalid("duplicate tensor between shards")
        names.update(tensors)
    reasons = []
    arch = first_meta.get("general.architecture")
    if arch != "nemochonk":
        reasons.append("general.architecture is not nemochonk")
    blocks, nextn = first_meta.get("nemochonk.block_count"), first_meta.get("nemochonk.nextn_predict_layers", 0)
    if type(blocks) != int or type(nextn) != int or not (1 < blocks <= 10000 and nextn == 1):
        reasons.append("expected a single embedded nextn block and valid block_count")
    draft_index = None
    if not reasons:
        draft_index = blocks - 1
        prefix = f"blk.{draft_index}."
        for name in REQUIRED:
            if prefix + name not in names:
                reasons.append("missing: " + prefix + name)
        for bad in ("nextn.embed_tokens.weight", "nextn.shared_head_head.weight"):
            if prefix + bad in names:
                reasons.append("unsupported separate tensor: " + prefix + bad)
        # Match the leading dimensions, allowing the explicit trailing 1s used by this checkpoint.
        n = first_meta.get("nemochonk.embedding_length")
        if type(n) != int or n <= 0:
            reasons.append("invalid embedding_length")
        else:
            for name, dims in (("nextn.eh_proj.weight", (2*n, n)), ("nextn.enorm.weight", (n,)),
                               ("nextn.hnorm.weight", (n,)), ("nextn.shared_head_norm.weight", (n,))):
                entry = names.get(prefix + name)
                if entry:
                    shape = entry[0]
                    if shape[:len(dims)] != dims or any(v != 1 for v in shape[len(dims):]):
                        reasons.append("incompatible dimensions: " + prefix + name)
    return {"status": "header_candidate" if not reasons else "not_supported_by_probe",
            "architecture": arch, "block_count": blocks, "nextn_predict_layers": nextn,
            "draft_block_index": draft_index, "files": files, "reasons": reasons}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("first_shard", type=Path)
    cli.add_argument("--json", action="store_true", help="machine-readable output")
    args = cli.parse_args(argv)
    try:
        result = audit(args.first_shard)
    except (OSError, Invalid, UnicodeError, struct.error) as exc:
        print(json.dumps({"status": "error", "reason": str(exc)}, ensure_ascii=True) if args.json
              else f"Cannot inspect header: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=True))
    else:
        print("NemoChonk MTP header:", result["status"])
        for f in result["files"]:
            print(f"  {f['file']}: {f['tensors']} tensor descriptors; {f['header_bytes']:,} header bytes")
        print(f"  architecture={result['architecture']}  blocks={result['block_count']}  "
              f"nextn={result['nextn_predict_layers']}  draft_index={result['draft_block_index']}")
        for msg in result["reasons"]:
            print("  " + msg)
        print("Header only. No payload, runtime, output parity or performance validation.")
    return 0 if result["status"] == "header_candidate" else 1


if __name__ == "__main__":
    raise SystemExit(main())
