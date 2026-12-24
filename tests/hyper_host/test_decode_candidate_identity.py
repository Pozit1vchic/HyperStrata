"""Legacy 890 header/import provenance at the real host entry. Fixtures are not model benchmarks."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from test_cli import cli


def header(arch):
    def s(text):
        b=text.encode("ascii")
        return struct.pack("<Q",len(b))+b
    return struct.pack("<4sIQQ",b"GGUF",3,0,1)+s("general.architecture")+struct.pack("<I",8)+s(arch)


def native(imports):
    # x64 PE with the three real 890 import names, one .rdata section.
    p=bytearray(1024)
    p[:2]=b"MZ";struct.pack_into("<I",p,60,128)
    p[128:132]=b"PE\0\0";struct.pack_into("<HH",p,132,0x8664,1)
    struct.pack_into("<H",p,148,240);o=152
    struct.pack_into("<H",p,o,0x20b);struct.pack_into("<I",p,o+108,16)
    struct.pack_into("<II",p,o+120,4096,(len(imports)+1)*20)
    section=o+240;struct.pack_into("<IIII",p,section+8,512,4096,512,512)
    name=690
    for j,item in enumerate(imports):
        struct.pack_into("<I",p,512+20*j+12,4096+name-512)
        raw=item.encode("ascii")+b"\0";p[name:name+len(raw)]=raw;name+=len(raw)
    return bytes(p)


class TestLegacyIdentity(unittest.TestCase):
    def case(self,arch,imports,expect=None):
        with tempfile.TemporaryDirectory() as work:
            w=Path(work);m=w/"nemo-00001-of-00002.gguf";m.write_bytes(header(arch))
            (w/"nemo-00002-of-00002.gguf").write_bytes(header(arch))
            exe=w/"strata-poly.exe";exe.write_bytes(native(imports))
            src=w/"old.json";dest=w/"trial.json"
            original=json.dumps({"exe":str(exe),"cwd":str(w),"args":["--model",str(m),"--no-draft"],
                                 "parallel":1,"mtp":False,"gpu":0,"model_name":"nemochonk"})
            src.write_text(original)
            p=cli("perf400-candidate","--config",src,"--output",dest,"--enable","cpu-overlap",okay=False)
            self.assertEqual(src.read_text(),original)
            if expect:
                self.assertNotEqual(p.returncode,0);self.assertFalse(dest.exists());self.assertIn(expect,p.stderr+p.stdout)
            else:
                self.assertEqual(p.returncode,0,p.stderr+p.stdout);trial=json.loads(dest.read_text())
                self.assertEqual((trial["arch"],trial["backend"]),("nemochonk","cuda"))
                found=trial["perf400_trial"]["legacy_identity_evidence"]
                self.assertEqual(found["arch"]["first_gguf"],str(m.resolve()))
                self.assertEqual(found["backend"]["actual_cuda_imports"],sorted(imports))
    def test_original_profile_layout(self):
        self.case("nemochonk",["nvcuda.dll","cudart64_12.dll","cublas64_12.dll"])
    def test_driver_presence_alone_insufficient(self):
        self.case("nemochonk",["nvcuda.dll"],"explicit backend required")
    def test_marketing_model_name_not_arch_evidence(self):
        self.case("qwen35moe",["nvcuda.dll","cudart64_12.dll"],"general.architecture=nemochonk")
