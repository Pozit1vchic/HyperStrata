import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from mtp_gate import check, config_args, Invalid
FAKE="""
import sys,os,time
from pathlib import Path
args=sys.argv
arm=0 if '--no-draft' in args else int(args[args.index('--mtp-window')+1])
mode=Path('mode').read_text()
assert os.environ['STRATA_POLY_OMNI_TREE']=='0'
assert '--serve' in args and args[args.index('--lookup')+1]=='0'
profile=Path(args[args.index('--expert-profile')+1])
assert profile.read_text()=='base' and profile.absolute()!=Path('source-profile').absolute()
profile.write_text('mutated temporary copy')
print('READY 262144 3',flush=True)
for li in sys.stdin:
    if li.strip()=='QUIT':break
    if mode=='time':time.sleep(3)
    spl=li.split()
    assert spl[0]=='GEN' and spl[2:5]==['temperature=0','top_k=1','seed=2026']
    n=int(spl[1]); ids=list(map(int,spl[-1].split(',')))
    got=[42]*n
    if mode=='diff' and arm==4: got[1]=99
    if len(ids)>2050: assert 99 not in ids, 'candidate contaminated continuation'
    if mode=='empty':got=[]
    if mode=='end' and arm==4:got.pop()
    for x in got:print('T',x)
    offer=2 if arm==4 and mode!='nocover' else 0
    if mode=='control' and arm==1:offer=2
    if mode=='trace' and arm==4 and os.environ.get('STRATA_NEMO_MTP_GATE_TRACE')=='1':
        print('MTPG',len(ids),4,2,1)
    print('DONE',len(got),len(ids),5,7,'stop' if len(got)!=n else 'length',offer//2,offer,1 if mode!='reuse' else 0,flush=True)
"""
class Gate(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.d=Path(self.tmp.name); self.script=self.d/'fake.py';self.script.write_text(FAKE)
        (self.d/'source-profile').write_text('base')
    def exercise(self,mode,trace=False):
        (self.d/'mode').write_text(mode)
        cfg={'cwd':str(self.d),'args':['--no-draft','--lookup','9','--expert-profile','source-profile']}
        with patch.dict(os.environ,{'STRATA_POLY_OMNI_TREE':'1'}):
            ret=check(cfg,sys.executable,[121,232,343],[2048],4,5,0.2 if mode=='time' else 5,[str(self.script)],require_rounds=trace)
        self.assertEqual((self.d/'source-profile').read_text(),'base')
        return ret
    def test_equal_actual_offers(self):self.assertEqual(self.exercise('pass')[0],0)
    def test_first_difference(self):
        code,r=self.exercise('diff');self.assertEqual(code,1);self.assertEqual(r['mismatches'][0]['first_diff_or_end'],1)
    def test_different_length(self):self.assertEqual(self.exercise('end')[0],1)
    def test_no_candidate_coverage(self):self.assertEqual(self.exercise('nocover')[0],2)
    def test_no_reuse(self):self.assertEqual(self.exercise('reuse')[0],2)
    def test_draft_in_control(self):
        with self.assertRaisesRegex(Invalid,'control arm'):self.exercise('control')
    def test_empty(self):
        with self.assertRaisesRegex(Invalid,'incomplete'):self.exercise('empty')
    def test_timeout(self):
        with self.assertRaisesRegex(Invalid,'timeout'):self.exercise('time')
    def test_requires_actual_reject(self):self.assertEqual(self.exercise('pass',trace=True)[0],2)
    def test_native_trace_coverage(self):
        code,r=self.exercise('trace',trace=True);self.assertEqual(code,0);self.assertEqual(r['coverage']['confirmed_long_rejects'],2)
    def test_unknown_flag(self):
        with self.assertRaises(Invalid):config_args(['--fake-side-effects'],self.d,self.d)

if __name__=='__main__':unittest.main()
