import contextlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

try:
    from . import nemo_mtp_probe as probe
except ImportError:
    import nemo_mtp_probe as probe


def u32(n): return struct.pack("<I", n)
def u64(n): return struct.pack("<Q", n)
def string(s):
    if isinstance(s, str): s = s.encode()
    return u64(len(s)) + s


def pack(meta, tensors):
    return (b"GGUF" + u32(3) + u64(len(tensors)) + u64(len(meta)) +
            b"".join(string(k) + u32(t) + v for k, (t, v) in meta.items()) +
            b"".join(string(k) + u32(len(dims)) + b"".join(map(u64, dims)) + u32(0) + u64(0)
                     for k, dims in tensors.items()))


class TestProbe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.a = Path(self.tmp.name, "x-00001-of-00002.gguf")
        self.b = self.a.with_name("x-00002-of-00002.gguf")
        self.names = {"blk.40."+n: [1] for n in probe.REQUIRED}
        self.names["blk.40.nextn.eh_proj.weight"] = [16,8,1,1]
        self.names["blk.40.nextn.enorm.weight"] = [8,1,1,1]
        self.names["blk.40.nextn.hnorm.weight"] = [8,1,1,1]

    def write(self, arch=b"nemochonk", nextn=1, bno=1, total=None, extra=None):
        total = 1 + len(self.names) if total is None else total
        splits = {"split.count": (2, struct.pack("<H",2)), "split.tensors.count": (5, u32(total))}
        m = {**splits,"general.architecture":(8,string(arch)), "nemochonk.block_count":(4,u32(41)),
             "nemochonk.nextn_predict_layers":(4,u32(nextn)),"nemochonk.embedding_length":(4,u32(8)),
             "split.no":(2,struct.pack("<H",0)), "vocab":(9,u32(8)+u64(2)+string(b"\xff")+string(b"\xfe"))}
        if extra: m.update(extra)
        self.a.write_bytes(pack(m, {"token_embd.weight":[8,16]}))
        self.b.write_bytes(pack({**splits, "split.no":(2,struct.pack("<H",bno))}, self.names))

    def test_candidate(self):
        self.write(); r = probe.audit(self.a)
        self.assertEqual(r["status"],"header_candidate")
        self.assertEqual(r["draft_block_index"],40)
        self.assertEqual(r["files"][1]["header_bytes"],self.b.stat().st_size)
        self.assertEqual(r["files"][0]["header_bytes"],self.a.stat().st_size)

    def test_wrong_arch(self):
        self.write(arch=b"other"); self.assertNotEqual(probe.audit(self.a)["status"],"header_candidate")

    def test_no_nextn(self):
        self.write(nextn=0); self.assertIsNone(probe.audit(self.a)["draft_block_index"])

    def test_missing_tensor(self):
        del self.names["blk.40.nextn.eh_proj.weight"]; self.write()
        self.assertIn("missing: blk.40.nextn.eh_proj.weight",probe.audit(self.a)["reasons"])

    def test_unsupported_output(self):
        self.names["blk.40.nextn.shared_head_head.weight"]=[8,16]; self.write()
        self.assertTrue(any("unsupported" in r for r in probe.audit(self.a)["reasons"]))

    def test_wrong_projection(self):
        self.names["blk.40.nextn.eh_proj.weight"]=[8, 8, 2]; self.write()
        self.assertIn("incompatible dimensions: blk.40.nextn.eh_proj.weight",probe.audit(self.a)["reasons"])

    def test_bad_pair(self):
        self.write(bno=0)
        with self.assertRaises(probe.Invalid): probe.audit(self.a)

    def test_bad_total(self):
        self.write(total=1)
        with self.assertRaises(probe.Invalid): probe.audit(self.a)

    def test_junk_oversize_array(self):
        self.write(extra={"x":(9,u32(8)+u64(4000001))})
        with self.assertRaises(probe.Invalid): probe.audit(self.a)

    def test_truncated(self):
        self.write(); self.b.write_bytes(self.b.read_bytes()[:-2])
        with self.assertRaises(probe.Invalid): probe.audit(self.a)

    def test_duplicate_tensor(self):
        self.names["token_embd.weight"]=[8]; self.write()
        with self.assertRaises(probe.Invalid): probe.audit(self.a)

    def test_cli_and_read_only(self):
        self.write()
        before=[p.read_bytes() for p in (self.a,self.b)]
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(probe.main([str(self.a),"--json"]),0)
        self.assertEqual(json.loads(out.getvalue())["architecture"],"nemochonk")
        self.assertEqual(before,[p.read_bytes() for p in (self.a,self.b)])
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(probe.main([str(self.b),"--json"]),2)


if __name__ == "__main__":
    unittest.main()
