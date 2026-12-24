"""Generate real small GGUF v3 files and test the native HUR inspector."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

EXE = Path(sys.argv.pop(1)).resolve()
def s(x):
    b=x.encode('utf-8');return struct.pack('<Q',len(b))+b
def meta_one(k,v):
    if isinstance(v,str):return s(k)+struct.pack('<I',8)+s(v)
    return s(k)+struct.pack('<II',4,v)
def gguf(path, meta, tensors, payload):
    h=b'GGUF'+struct.pack('<IQQ',3,len(tensors),len(meta))
    for k,v in meta.items():h+=meta_one(k,v)
    for name,shape,typ,off in tensors:
        h+=s(name)+struct.pack('<I',len(shape))+b''.join(struct.pack('<Q',x) for x in shape)+struct.pack('<IQ',typ,off)
    h+=b'\0'*(-len(h)%32)
    path.write_bytes(h+payload)

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
    def tearDown(self):
        self.tmp.cleanup()
    def run_model(self,path,expected=0):
        before=path.read_bytes()
        p=subprocess.run([str(EXE),str(path)],capture_output=True,check=False,text=True)
        self.assertEqual(p.returncode,expected,p.stderr)
        self.assertEqual(path.read_bytes(),before)
        if expected==0:return json.loads(p.stdout)
        return p.stderr
    def test_native_version(self):
        p=subprocess.run([str(EXE),'--hyper-runtime-info'],capture_output=True,check=True,text=True)
        self.assertEqual(json.loads(p.stdout)['product'],'HyperStrata')
    def test_single_actual_payload(self):
        p=self.root/'single.gguf'
        data=struct.pack('<32f',*range(32))
        gguf(p,{'general.architecture':'nemochonk','nemochonk.context_length':262144,
                'nemochonk.expert_count':512,'nemochonk.expert_used_count':10},
                [('tensor.0',[32],0,0),('tensor.1',[32],39,128)],data+b'\0'*17)
        j=self.run_model(p)
        self.assertEqual((j['shards'],j['tensor_count'],j['elements'],j['known_payload_bytes']),(1,2,64,145))
        self.assertEqual(j['declared_context'],262144)
        self.assertEqual(j['declared_experts_used'],10)
        self.assertEqual(j['tensor_types'][1]['name'],'MXFP4')
    def test_shards_second_path_resolves(self):
        a,b=[self.root/f'pair-{i:05d}-of-00002.gguf' for i in [1,2]]
        meta={'split.count':2,'split.tensors.count':2}
        gguf(a,{**meta,'split.no':0,'general.architecture':'qwen35moe'},[('a',[4],0,0)],b'\0'*16)
        gguf(b,{**meta,'split.no':1},[('b',[32],8,0)],b'\0'*34)
        j=self.run_model(b)
        self.assertEqual((j['shards'],j['tensor_count'],j['known_payload_bytes']),(2,2,50))
        a.unlink()
        self.assertIn('missing model shard',self.run_model(b,2))
    def test_unknown_payload_visible(self):
        p=self.root/'unknown.gguf'
        gguf(p,{'general.architecture':'unknown'},[('x',[4],999,0)],b'\0'*8)
        j=self.run_model(p)
        self.assertEqual(j['unknown_payload_tensors'],1)
        self.assertEqual(j['known_payload_bytes'],0)
    def test_invalid_bounds_and_shape(self):
        p=self.root/'bad.gguf'
        gguf(p,{'general.architecture':'test'},[('x',[32],0,99)],b'\0'*128)
        self.assertIn('outside file',self.run_model(p,2))
        gguf(p,{'general.architecture':'test'},[('x',[31],8,0)],b'\0'*128)
        self.assertIn('invalid known tensor geometry',self.run_model(p,2))
    def test_invalid_header(self):
        p=self.root/'bad.gguf'
        p.write_bytes(b'GGUF'+struct.pack('<IQQ',3,2**60,0))
        self.assertIn('counts exceed',self.run_model(p,2))
    def test_duplicate_tensor(self):
        p=self.root/'dup.gguf'
        gguf(p,{'general.architecture':'test'},[('x',[4],0,0),('x',[4],0,16)],b'\0'*32)
        self.assertIn('duplicate tensor',self.run_model(p,2))

if __name__=='__main__':unittest.main()
