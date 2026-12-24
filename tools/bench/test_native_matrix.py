"""Contract tests only. Test fixtures never become hardware results."""
from __future__ import annotations
import copy, importlib, json, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).parent));import native_matrix as m
class Toy:
    def encode(self,x):
        return [sum(map(ord,t))%10000 for t in x.split()]
class Tests(unittest.TestCase):
    def test_exact_corpus(self):
        c=m.Corpus(Toy())
        for n in (19,62,65,512,8192,131072):
            ids=c.make(n,0,1);self.assertEqual(len(ids),n);self.assertEqual(ids,c.make(n,0,1));self.assertNotEqual(ids,c.make(n,1,1))
    def row(self):
        return m.parse_done('DONE 3 2 80 20 length 1 4 0 1 4 0 0 0.0 2 0 hp_v=1 hp_prompt_ms=80.0100 hp_decode_ms=20.0200 hp_bad=nan',
                             [5,6,7],[1,2],3,0,[.1,.11,.14],.15)
    def test_times(self):
        r=self.row();self.assertAlmostEqual(r['decode_tps'],3000/20.02);self.assertAlmostEqual(r['post_prefill_steps_per_decode_s'],2000/20.02)
        self.assertAlmostEqual(r['prefill_tps'],2000/80.01);self.assertAlmostEqual(r['pipe_intertoken_p95_ms'],30);self.assertEqual(r['pipe_ttft_ms'],100)
        self.assertNotIn('hp_bad',r['hp']);self.assertEqual(r['committed_end_to_end_tps'],20)
    def test_mismatch_and_cancel(self):
        for s in ('DONE 2 1 2 3 length 0 0 0 1 1 0 0 0 1 0','DONE 1 1 2 3 nonfinite 0 0 0 1 1 0 0 0 1 0','DONE 1 1 2 nan length 0 0 0 1 1 0 0 0 1 0'):
            with self.assertRaises(ValueError):m.parse_done(s,[9],[1],1,0,[.1],.2)
    def test_exact_timing_and_budget(self):
        bogus='DONE 2 3 80 20 length 0 0 0 1 4 0 0 0.0 3 0 hp_v=1 hp_prompt_ms=800 hp_decode_ms=20'
        with self.assertRaises(ValueError):m.parse_done(bogus,[5,6],[1,2,3],2,0,[.1,.11],.2)
        early='DONE 2 3 80 20 stop 0 0 0 1 4 0 0 0.0 3 0'
        self.assertFalse(m.parse_done(early,[5,6],[1,2,3],3,0,[.1,.11],.2)['full_decode_budget'])
        self.assertTrue(m.parse_done(early,[5,6],[1,2,3],2,0,[.1,.11],.2)['full_decode_budget'])
        with self.assertRaises(ValueError):m.parse_done(early.replace(' stop ',' length '),[5,6],[1,2,3],3,0,[.1,.11],.2)
    def test_pci_identity(self):
        self.assertEqual(m.normalize_pci('00000000:01:00.0'),m.normalize_pci('0000:01:00.0'))
        self.assertIsNone(m.normalize_pci('0000:01:00.0,0000:02:00.0'))
        self.assertIsNone(m.normalize_pci('unsupported'))
    def test_selection(self):
        rows=[]
        for i in range(3):
            for arm,rate in [('A',100.),('B',110.)]:
                r=self.row();r.update(case='tg-3',state='warm-fresh',arm=arm,trial=i,decode_tps=rate)
                rows.append(r)
        self.assertFalse(m.summarize(rows,'A','B',3)[1])
        for fld,val in [('fresh',0),('decode_tps',92),('output_id_sha256','different'),('full_decode_budget',False)]:
            v=copy.deepcopy(rows);v[1][fld]=val
            if fld=='decode_tps':
                v[3][fld]=val
            self.assertTrue(m.summarize(v,'A','B',3)[1])
    def test_probe_comparison(self):
        self.assertTrue(m.probe_compare([{1:.8,2:.2}],[{1:.80001,2:.19999}]))
        self.assertFalse(m.probe_compare([{1:.8,2:.2}],[{1:.799,2:.201}]))
        self.assertFalse(m.probe_compare([{1:.8,2:.2}],[{1:.8,3:.2}]))
    def test_native_wire_ownership(self):
        # Real pipes to a protocol fixture, no T/s assertions and no benchmark is persisted.
        code="""import sys
print('INFO context=262144 batch_slots=0 expert_slots=7',flush=True)
print('READY 262144 stop',flush=True)
for line in sys.stdin:
 if line.startswith('QUIT'): break
 ids=line.split()[-1].split(',')
 print('T 4',flush=True);print('T 8',flush=True)
 n=len(ids);print('DONE 2 %d 20 5 length 0 0 0 1 2 0 0 0 %d 0'%(n,n),flush=True)
"""
        with tempfile.TemporaryDirectory() as d,patch.object(m.shutil,'which',return_value=None):
            service=m.Native([sys.executable,'-u','-c',code],dict(os.environ),d,10,0)
            try:
                r=service.run([1,2]*65536,2)
                self.assertEqual((r['prompt_tokens'],r['fresh'],r['generated']),(131072,131072,2))
                self.assertEqual(service.info['expert_slots'],7)
            finally:service.close()
            self.assertEqual(service.proc.returncode,0)
    def test_matrix_shape(self):
        self.assertEqual(set(n for k,n,b in m.matrix_cases(True,True) if k.startswith('pp')),{512,2048,8192,32768,131072})
        self.assertEqual(set(b for k,n,b in m.matrix_cases(True,False) if k.startswith('tg')),{256,1024,2048})
    def test_no_downgrades(self):
        src={'args':['--model','same','--threads','15','--max-context','262144','--basinkv-kv-quant','wht_int4'],'env':{'STRATA_NEMO_PIPE_ROWS':'2048'}}
        cand=copy.deepcopy(src);cand['args'][3]='14'
        self.assertEqual(m.shared_invariants(src,None),m.shared_invariants(cand,None))
        cand['args'][5]='8192';self.assertNotEqual(m.shared_invariants(src,None),m.shared_invariants(cand,None))
        cand=copy.deepcopy(src);cand['env']['LOW_PRECISION']='1';self.assertNotEqual(m.shared_invariants(src,None),m.shared_invariants(cand,None))
if __name__=='__main__':unittest.main()
