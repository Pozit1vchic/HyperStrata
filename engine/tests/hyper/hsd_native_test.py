"""Use the provided native binary. Subprocess fixtures qualify the test reader, not GPU speed/parity."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from hsd_model_gate import check, read_hsd_trace, native
EXE=None
FAKE="""
import sys
from pathlib import Path
s=sys.argv
if '--hyper-hsd-replay' in s:
 import json
 lines=Path(s[-1]).read_text().splitlines();rows=[dict(p.split('=') for p in l.split()[1:]) for l in lines if l.startswith('HSD1 ')]
 print(json.dumps(dict(valid_trace=True,requests=sum(l.startswith('HSD_BEGIN ') for l in lines),rounds=len(rows),
                       committed=sum(int(r['committed']) for r in rows),genuine_rejects=sum(int(r['reject']) for r in rows))));sys.exit(0)
mode=Path('mode').read_text();trial='--hyper-hsd-trial' in s;safe='--hyper-hsd' in s
print('READY 262144 stop',flush=True)
for li in sys.stdin:
 if li.strip()=='QUIT':break
 if not li.startswith('GEN '):print('ERR bad',flush=True);continue
 n=int(li.split()[1]);ids=list(map(int,li.split()[-1].split(',')));out=[42]*n
 if mode=='diff' and trial:out[2]=89
 if 89 in ids: raise RuntimeError('candidate contaminated continuation')
 offers=2 if trial and len(ids)<2048 and mode!='nocover' else 0
 if mode=='fence' and trial and len(ids)>=2048:offers=2
 if mode=='safe' and safe:offers=1
 if mode=='early' and trial:out.pop()
 acc=offers//2;rejected=offers>acc and mode!='nocorrected'
 if '--hyper-hsd-trace' in s:
  print('HSD_BEGIN ctx=262144 sparse=2048 eligible=1 neural=1 block=0 lookup=0 tree=0',file=sys.stderr)
  left=len(out)-1;p=len(ids);total=0
  if offers:
   for off,ac,commit,rj in ([(offers-acc,0,1,int(rejected)),(acc,acc,1+acc,0)] if acc else [(offers,0,1,int(rejected))]):
    print(f'HSD1 pos={p} offered={off} accepted={ac} committed={commit} reject={rj}',file=sys.stderr)
    total+=1;left-=commit;p+=commit
  while left>0:
   print(f'HSD1 pos={p} offered=0 accepted=0 committed=1 reject=0',file=sys.stderr);total+=1;left-=1;p+=1
  print(f'HSD_END rounds={total} committed={p-len(ids)}',file=sys.stderr)
 for v in out:print('T',v)
 reuse=1 if mode=='noreuse' else len(ids)
 print('DONE',len(out),len(ids),1,2,'length' if len(out)==n else 'stop',acc,offers,reuse,flush=True)
"""
class ModelProtocol(unittest.TestCase):
 def run_arm(self,mode):
    with tempfile.TemporaryDirectory() as d:
      p=Path(d);(p/'fake.py').write_text(FAKE);(p/'mode').write_text(mode)
      return check({'cwd':d,'args':['--basinkv','--lookup','0']},sys.executable,[1,5,7],[64,2048],8,10,10,[str(p/'fake.py')])
 def test_observed_all_matched(self):self.assertEqual(self.run_arm('good')[0],0)
 def test_unsafe_sparse_tail(self):self.assertEqual(self.run_arm('fence')[0],1)
 def test_fail_closed_default(self):self.assertEqual(self.run_arm('safe')[0],1)
 def test_raw_divergence(self):self.assertEqual(self.run_arm('diff')[1]['issues'][0]['first_diff_or_end'],2)
 def test_terminal_length(self):self.assertEqual(self.run_arm('early')[0],1)
 def test_unobserved_reject_not_a_pass(self):self.assertEqual(self.run_arm('nocorrected')[0],2)
 def test_tiny_reuse_not_a_pass(self):self.assertEqual(self.run_arm('noreuse')[0],2)
 def test_no_attempts_not_a_pass(self):self.assertEqual(self.run_arm('nocover')[0],2)

class ActualBatchEvidence(unittest.TestCase):
 def trace(self, proof):
    s=('HSD_BEGIN ctx=262144 sparse=2048 eligible=1 neural=1 block=0 lookup=0 tree=0 batched=1 control=p50\n'
       'HSD1 pos=33 arm=token_draft offered=2 accepted=1 committed=2 reject=1\n'+proof+
       'HSD_END rounds=1 committed=2\n')
    with tempfile.TemporaryDirectory() as d:
      p=Path(d)/'trace';p.write_text(s)
      return read_hsd_trace(p,batched=True)
 def test_accepts_real_batch_record(self):
    self.assertEqual(self.trace('HSD_BATCH pos=33 verified_rows=3 kept_rows=2 accepted=1\n'),[[(33,2,1,2,1)]])
 def test_offered_tokens_alone_not_proof(self):
    with self.assertRaises(native.Invalid):self.trace('')
 def test_rejects_bad_kept(self):
    with self.assertRaises(native.Invalid):self.trace('HSD_BATCH pos=33 verified_rows=3 kept_rows=3 accepted=1\n')
 def test_duplicate_batch_proof(self):
    with self.assertRaises(native.Invalid):self.trace('HSD_BATCH pos=33 verified_rows=3 kept_rows=2 accepted=1\n'*2)

class NativeTrace(unittest.TestCase):
 def fixture(self):
    f=['HSD_BEGIN ctx=262144 sparse=2048 eligible=1 neural=1 block=0 lookup=0 tree=0']
    for i in range(6):
        f.append(f'HSD1 pos={2040+i} left={40-i} native=4 cap=1 arm=scalar reason=scalar-control offered=0 accepted=0 committed=1 reject=0 qualified=1 ms=15')
    f+=['HSD1 pos=2046 left=34 native=4 cap=2 arm=token_draft reason=candidate offered=1 accepted=0 committed=1 reject=1 qualified=1 ms=21',
        'HSD1 pos=2047 left=33 native=4 cap=1 arm=scalar reason=sparse-boundary offered=0 accepted=0 committed=1 reject=0 qualified=1 ms=16']
    return '\n'.join(f+['HSD_END rounds=8 committed=8'])
 def run_native(self,ctx):
    if not EXE:self.skipTest('no native executable provided')
    with tempfile.TemporaryDirectory() as d:
      path=Path(d)/'trace.txt';path.write_text(ctx+'\n')
      ret=subprocess.run([EXE,'--hyper-hsd-replay',str(path)],capture_output=True,timeout=10)
      return ret.returncode,ret.stdout
 def test_new_and_legacy_control(self):
    new=self.fixture().replace('tree=0\n','tree=0 control=p50\n')
    self.assertEqual(self.run_native(new)[0],0)
    self.assertEqual(self.run_native(new.replace('control=p50','control=unknown'))[0],2)
 def test_native_trace(self):
    code,data=self.run_native(self.fixture());self.assertEqual(code,0);self.assertEqual(json.loads(data)['genuine_rejects'],1)
 def test_unsafe_window_rejected(self):self.assertEqual(self.run_native(self.fixture().replace('cap=1 arm=scalar reason=sparse-boundary','cap=2 arm=scalar reason=candidate'))[0],2)
 def test_dropped_commit(self):self.assertEqual(self.run_native(self.fixture().replace('pos=2046 left=34','pos=2045 left=34'))[0],2)
 def test_illegal_counts(self):self.assertEqual(self.run_native(self.fixture().replace('offered=1 accepted=0','offered=1 accepted=2'))[0],2)
 def test_nonfinite(self):self.assertEqual(self.run_native(self.fixture().replace('ms=21','ms=nan'))[0],2)
 def test_eos_is_not_reject(self):
    m=self.fixture().splitlines()[:-2];m[-1]=m[-1].replace('accepted=0 committed=1 reject=1 qualified=1','accepted=1 committed=1 reject=0 qualified=0')
    code,data=self.run_native('\n'.join(m+['HSD_END rounds=7 committed=7']));self.assertEqual(code,0);self.assertEqual(json.loads(data)['genuine_rejects'],0)
 def test_truncated_end(self):self.assertEqual(self.run_native('\n'.join(self.fixture().splitlines()[:-1]))[0],2)
 def test_budget_discontinuity(self):self.assertEqual(self.run_native(self.fixture().replace('left=34','left=35'))[0],2)
 def test_full_growth_then_park_even_perfect_acceptance(self):
    lines=['HSD_BEGIN ctx=4096 sparse=0 eligible=1 neural=1 block=0 lookup=0 tree=0'];pos=128;left=256;steps=0
    def add(cap,arm,reason,off,ms):
       nonlocal pos,left,steps
       comm=off+1
       lines.append(f'HSD1 pos={pos} left={left} native=8 cap={cap} arm={arm} reason={reason} offered={off} accepted={off} committed={comm} reject=0 qualified=1 ms={ms}')
       pos+=comm;left-=comm;steps+=comm
    for _ in range(6):add(1,'scalar','scalar-control',0,10)
    for cap,ms in [(2,15),(3,24),(4,50),(3,37)]:
       for _ in range(4):add(cap,'token_draft','candidate',cap-1,ms)
    add(1,'scalar','no-benefit',0,10);lines.append(f'HSD_END rounds=23 committed={steps}')
    code,data=self.run_native('\n'.join(lines));self.assertEqual(code,0);self.assertEqual(json.loads(data)['committed'],steps)
    lines[-2]=lines[-2].replace('no-benefit','scalar-control');self.assertEqual(self.run_native('\n'.join(lines))[0],2)
 def test_unchosen_sibling_not_a_rejection(self):
    lines=['HSD_BEGIN ctx=4096 sparse=0 eligible=1 neural=1 block=1 lookup=0 tree=1']
    for i in range(6):
       lines.append(f'HSD1 pos={128+i} left={32-i} native=4 cap=1 arm=scalar reason=scalar-control offered=0 accepted=0 committed=1 reject=0 qualified=1 ms=10')
    lines+=['HSD1 pos=134 left=26 native=4 cap=3 arm=tree reason=candidate offered=2 accepted=1 committed=2 reject=0 qualified=1 ms=15','HSD_END rounds=7 committed=8']
    code,data=self.run_native('\n'.join(lines));self.assertEqual(code,0);self.assertEqual(json.loads(data)['genuine_rejects'],0)
 def test_request_state_is_not_shared(self):
    code,data=self.run_native(self.fixture()+'\n'+self.fixture());self.assertEqual(code,0);self.assertEqual(json.loads(data)['requests'],2)
 def test_no_coverage(self):self.assertEqual(self.run_native('unrelated log line')[0],2)
if __name__=='__main__':
 if len(sys.argv)>1:EXE=str(Path(sys.argv.pop(1)).resolve())
 unittest.main()
