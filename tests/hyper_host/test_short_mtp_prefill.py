"""Opt-in local test. Checks real candidate CLI and native-wire parser; never GPU throughput."""
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'terminal'/'serve'))
import perf400
class TestShortPrefill(unittest.TestCase):
    def test_wire_and_legacy(self):
        raw=perf400.from_tail(('hp_v=1 hp_prompt_ms=122.5 hp_pre_read_ms=100.25 hp_pre_restore_ms=2 '
            'hp_pre_setup_ms=1 hp_pre_last_eval_ms=10 hp_pre_end_read_ms=5 hp_pre_other_ms=4.25 '
            'hp_pre_eval_ms=0 hp_pre_read_rows=61 hp_pre_eval_rows=1 hp_pre_read_calls=1 hp_pre_eval_calls=1 '
            'hp_pre_nemo_prefill_grouped_layers=28 hp_pre_nemo_prefill_scalar_layers=0 '
            'hp_pre_nemo_short_mtp_grouped_layers=28 hp_dec_read_rows=123').split())
        self.assertNotIn('hp_dec_read_rows',raw)
        work=perf400.report([raw],0,'cancel',None)['prefill_work']
        self.assertEqual((work['read_rows'],work['eval_rows'],work['nemo_short_mtp_grouped_layers']),(61,1,28))
        self.assertAlmostEqual(sum(work[x] for x in perf400.PRE_SPANS),raw['hp_prompt_ms'],places=4)
        legacy=perf400.report([{'hp_v':1}],0,'cancel',None)['prefill_work']
        for k in (*perf400.PRE_SPANS,*perf400.PRE_COUNTS): self.assertIsNone(legacy[k])
        self.assertEqual(perf400.from_tail('hp_v=1 hp_pre_eval_rows=-1 hp_pre_read_ms=nan'.split()),{'hp_v':1})
    def test_multi_leg_is_diagnostic_not_a_benchmark(self):
        r=perf400.report([{'hp_v':1,'prompt_read':62,'hp_pre_read_rows':61,'secret_prompt':'secret'},
                          {'hp_v':1,'prompt_read':17,'hp_pre_read_rows':16}],4000,'length',None)
        self.assertFalse(r['qualifiable']);self.assertEqual(r['leg_count'],2)
        self.assertEqual([x['hp_pre_read_rows'] for x in r['native_legs']],[61,16])
        self.assertNotIn('secret',json.dumps(r))
        self.assertNotIn('native_fresh_rows_per_s',r)
    def test_entrypoint(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t); cf=d/'b.json';dest=d/'o.json'
            cfg={'cwd':t,'args':['--basinkv','--no-draft','--max-context','262144'],
                 'env':{'STRATA_NEMO_PIPE_ROWS':'2048'},'arch':'nemochonk','backend':'cuda','mtp':False}
            cf.write_text(json.dumps(cfg)); original=cf.read_bytes()
            def cmd(*opts):
                return subprocess.run([sys.executable,str(ROOT/'hyperstrata.py'),'perf400-candidate',
                      '--config',str(cf),'--output',str(dest),'--enable','short-mtp-prefill',*opts],
                      text=True,capture_output=True,timeout=30)
            self.assertNotEqual(cmd().returncode,0);self.assertFalse(dest.exists())
            r=cmd('--enable','hsd-batch');self.assertEqual(r.returncode,0,r.stderr+r.stdout)
            self.assertEqual(cf.read_bytes(),original);out=json.loads(dest.read_text())
            self.assertEqual(out['env']['HYPERSTRATA_HGC_SHORT_MTP_PREFILL'],'1')
            self.assertFalse(out['perf400_trial']['qualified'])
            self.assertEqual(out['args'][out['args'].index('--max-context')+1],'262144')
            self.assertEqual(out['env']['STRATA_NEMO_PIPE_ROWS'],'2048')
            dest.unlink()
            cfg['args'].remove('--no-draft');cfg['mtp']=True;cf.write_text(json.dumps(cfg))
            self.assertEqual(cmd().returncode,0)
            dest.unlink()
            cfg['env']['STRATA_NEMO_PIPE_ROWS']='0';cf.write_text(json.dumps(cfg));self.assertNotEqual(cmd().returncode,0)
if __name__=='__main__': unittest.main()
