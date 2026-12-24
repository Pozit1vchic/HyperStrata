"""Host CLI and real HTTP frontend; fake native wire peer ONLY in this test."""
import contextlib,json,os,signal,socket,subprocess,sys,tempfile,time,unittest,urllib.request
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root),str(root/'terminal'/'tools')]
import hyperstrata as h
def cli(*args,okay=True):
 p=subprocess.run([sys.executable,str(root/'hyperstrata.py'),*map(str,args)],capture_output=True,text=True,timeout=100)
 if okay:assert p.returncode==0,(p.returncode,p.stdout[-2400:],p.stderr[-1200:])
 return p
def fixture(d):
 from strata_tokenizer import BYTE_TO_UNICODE
 w=Path(d);tok=w/'tok';tok.mkdir()
 vocab={c:i for i,c in BYTE_TO_UNICODE.items()}
 for t in ('<|im_start|>','<|im_end|>','<|endoftext|>'):vocab[t]=len(vocab)
 for k,o in {'vocab.json':vocab,'token_type.json':[1]*256+[3]*3,'tokenizer.json':{'pre':'qwen35','special_ids':{}}}.items():(tok/k).write_text(json.dumps(o))
 (tok/'merges.txt').write_text('')
 model=w/'fake.gguf';model.write_bytes(b'NO WEIGHTS; PROTOCOL TEST')
 f=w/'hyperstrata'
 f.write_text('''#!/usr/bin/env python3
import sys
print("INFO context=8192 experts=0 version=synthetic")
print("READY 8192",flush=True)
for line in sys.stdin:
 args=line.strip().split()
 if not args:continue
 if args[0]=="QUIT":break
 if args[0]=="GEN":
  n=int(args[1]);ids=[int(i) for i in args[-1].split(",")]
  prompt=bytes(i for i in ids if 0<=i<256).decode("utf-8","replace")
  s="</think>221" if "17 times 13" in prompt else "</think>3" if "len(set" in prompt else "abcde "*(n+1)
  s=s[:n]
  for c in s: print("T",ord(c))
  print(f"DONE {len(s)} {len(ids)} 25.0 {len(s)*16.0} {'length' if len(s)==n else 'stop'} 0 0 0 0 0 0 0 0 {len(ids)} 0",flush=True)
 else: print("ERR unsupported",flush=True)
''')
 f.chmod(0o755)
 seed=w/'p.txt';seed.write_text("test-seed")
 cfg={"args":["--model",str(model),"--expert-profile",str(seed),"--no-draft","--lookup","0","--max-context","8192"],
      "model_name":"synthetic-bench","cwd":str(w),"tokenizer":str(tok),"exe":str(f),"parallel":1,"port":8080}
 cf=w/'c.json'; cf.write_text(json.dumps(cfg));out=w/'out.json'
 return w,cf,f,seed
def testgguf(path):
 import struct
 from strata_tokenizer import BYTE_TO_UNICODE
 def v(x):return struct.pack('<Q',len(x))+x
 def t(s):return v(s.encode())
 def meta(key,typ,data):return t(key)+struct.pack('<I',typ)+data
 def strings(vals):return struct.pack('<IQ',8,len(vals))+b''.join(map(t,vals))
 tokens=[BYTE_TO_UNICODE[i] for i in range(256)]+['<|im_start|>','<|im_end|>','<|endoftext|>']
 md=[meta('general.architecture',8,t('qwen35moe')),meta('tokenizer.ggml.model',8,t('gpt2')),meta('tokenizer.ggml.pre',8,t('qwen35')),meta('tokenizer.ggml.tokens',9,strings(tokens)),meta('tokenizer.ggml.merges',9,strings([])),meta('tokenizer.ggml.token_type',9,struct.pack('<IQ',5,len(tokens))+struct.pack('<'+'i'*len(tokens),*([1]*256+[3]*3))),meta('tokenizer.chat_template',8,t("{% for m in messages %}{{m.content}}{% endfor %}"))]
 hdr=b'GGUF'+struct.pack('<IQQ',3,1,len(md))+b''.join(md)+t('example.weight')+struct.pack('<I Q I Q',1,32,0,0)
 path.write_bytes(hdr+b'\0'*(-len(hdr)%32)+struct.pack('<32f',*[i/31.0 for i in range(32)]))
class TestHost(unittest.TestCase):
 def test_doctor(self):
  v=json.loads(cli('doctor','--json').stdout);self.assertGreater(v['cpu']['logical'],0);self.assertIn(v['nvidia']['status'],('measured','unavailable'))
 def test_autotune(self):
  with tempfile.TemporaryDirectory() as d:
   out=Path(d)/'profile.json';cli('autotune','--scratch-dir',d,'--size-mib','1','--repeats','1','--output',out)
   v=json.loads(cli('profile','--path',out).stdout);self.assertEqual(v['selected_kernels'],[]);self.assertFalse(v['model_configuration_changed']);self.assertEqual(v['parameters']['payload_bytes_written'],1048576)
   for name in ('ram_copy_buffered','file_write_fsync','file_read_warm_buffered'):self.assertGreater(v['measurements'][name]['median'],0)
   self.assertEqual(list(Path(d).iterdir()),[out])
   self.assertNotEqual(cli('autotune','--scratch-dir',d,'--output',out,'--repeats','1','--size-mib','1',okay=False).returncode,0)
 def test_identity(self):
  from strata_control.retired import config_reason
  for s in ('strata-glm','strata-poly.exe',r'D:\test\HyperStrata.EXE'):
   self.assertTrue(h.is_poly_native(s));self.assertIsNone(config_reason({'exe':s,'arch':'deepseek4'}))
  self.assertFalse(h.is_poly_native('not-hyperstrata'));self.assertEqual(config_reason({'exe':'strata-dsv41','arch':'deepseek41'}),'arch')
 def test_missing_native(self):
  p=cli('inspect','x.gguf','--inspector','/does/not/exist/hyperstrata-inspect',okay=False);self.assertNotEqual(p.returncode,0);self.assertIn('not found',p.stderr)
 @unittest.skipIf(os.name=='nt','test fixture uses POSIX shebang; production launcher supports Windows')
 def test_run(self):
  with tempfile.TemporaryDirectory() as d:
   w,cf,f,seed=fixture(d);before=cf.read_bytes()
   p=cli('run','--config',cf,'--exe',f,'--port','0','--prompt','17 times 13','--json','--max-tokens','32','--startup-timeout','20');self.assertIn('HyperStrata READY',p.stderr);self.assertEqual(json.loads(p.stdout)['choices'][0]['message']['content'],'221')
   self.assertEqual(before,cf.read_bytes());self.assertEqual(seed.read_text(),'test-seed')
 @unittest.skipIf(os.name=='nt','test fixture uses POSIX shebang')
 def test_api(self):
  with tempfile.TemporaryDirectory() as d:
   w,cf,f,seed=fixture(d)
   with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
   env=dict(os.environ,STRATA_API_KEY='local-test-only')
   with (w/'http.log').open('w+') as log:
    p=subprocess.Popen([sys.executable,str(root/'hyperstrata.py'),'serve','--config',str(cf),'--exe',str(f),'--port',str(port),'--startup-timeout','25'],stdout=log,stderr=log,env=env)
    def req(path,body=None):
     u=urllib.request.Request('http://127.0.0.1:'+str(port)+path,None if body is None else json.dumps(body).encode(),{'Authorization':'Bearer local-test-only','Content-Type':'application/json','anthropic-version':'2023-06-01'})
     with urllib.request.urlopen(u,timeout=12) as res:return res.read()
    try:
     until=time.monotonic()+26
     while time.monotonic()<until:
      if p.poll() is not None:break
      try:
       if json.loads(req('/health')).get('service')=='strata':break
      except OSError:pass
      time.sleep(.1)
     self.assertIsNone(p.poll());model=json.loads(req('/v1/models'))['data'][0]['id'];base={'model':model,'messages':[{'role':'user','content':'hello'}],'max_tokens':12}
     self.assertIn('choices',json.loads(req('/v1/chat/completions',base)))
     self.assertIn(b'data: [DONE]',req('/v1/chat/completions',dict(base,stream=True)))
     self.assertEqual(json.loads(req('/v1/messages',base))['type'],'message')
     self.assertGreater(json.loads(req('/v1/messages/count_tokens',{'model':model,'messages':base['messages']}))['input_tokens'],0)
     self.assertEqual(json.loads(req('/v1/responses',{'model':model,'input':'hi','max_output_tokens':12}))['object'],'response')
     self.assertGreater(len(req('/metrics')),0)
    finally:
     if p.poll() is None:p.send_signal(signal.SIGTERM)
     p.wait(timeout=30)
     if p.returncode not in (0,130):log.seek(0);print(log.read()[-1500:])
 @unittest.skipIf(os.name=='nt','test fixture uses POSIX shebang')
 def test_benchmark(self):
  with tempfile.TemporaryDirectory() as d:
   w,cf,f,seed=fixture(d);out=w/'r.json';cli('benchmark','--config',cf,'--exe',f,'--output',out,'--tokens',64,'--records',4,'--repeats',1,'--startup-timeout',25)
   r=json.loads(out.read_text());self.assertIn('candidate_host_binding',r);self.assertEqual(r['qualification_issues'],[]);self.assertEqual(r['paired_speedups'],{'code':1.0,'prose':1.0});self.assertEqual(seed.read_text(),'test-seed')

 def test_policy(self):
  from types import SimpleNamespace
  a=SimpleNamespace(config=Path('explicit.json'),policy='maximum-quality')
  d={'args':['--model','model.gguf','--hyper-hsd-trial','--lookup','9','--mtp']}
  h.apply_policy(a,d);self.assertEqual(d['drafting'],'off');self.assertFalse(d['mtp']);self.assertIn('--no-draft',d['args']);self.assertNotIn('--mtp',d['args']);self.assertNotIn('--hyper-hsd-trial',d['args'])
  self.assertEqual(d['args'][d['args'].index('--lookup')+1],'0')
  for x in ('maximum-performance','ultra-low-memory'):
   a.policy=x
   with self.assertRaises(ValueError):h.apply_policy(a,d)
 def test_native_cpu_helpers(self):
  ins=h.native('hyperstrata-inspect',optional=True);q=h.native('hyperstrata-quantize',optional=True)
  if not ins or not q:self.skipTest('build local C++ CPU helpers or set HYPERSTRATA_INSPECTOR/QUANTIZER')
  with tempfile.TemporaryDirectory() as d:
   w=Path(d);model=w/'example.gguf';testgguf(model);cache=w/'cache';before=model.read_bytes()
   r=json.loads(cli('inspect',model).stdout);self.assertEqual(r['tensor_count'],1);self.assertEqual(r['architecture'],'qwen35moe')
   r=json.loads(cli('quantize','--model',model,'--tensor','example.weight','--format','q8_0','--cache',cache).stdout)
   self.assertEqual(r['elements'],32);self.assertFalse(r['inference_qualified']);self.assertEqual(model.read_bytes(),before)
   v=json.loads(cli('cache','inspect','--cache',cache,'--key',r['key']).stdout);self.assertEqual(v['entries'][0]['key'],r['key'])
   self.assertEqual(json.loads(cli('cache','clean','--cache',cache,'--key',r['key']).stdout)['removed'],r['key'])
   self.assertEqual(json.loads(cli('cache','inspect','--cache',cache).stdout)['entries'],[])
 @unittest.skipIf(os.name=='nt','test fixture uses POSIX shebang')
 def test_raw_gguf(self):
  with tempfile.TemporaryDirectory() as d:
   w,cf,f,seed=fixture(d);m=w/'standalone.gguf';testgguf(m);before=m.read_bytes()
   p=cli('run',m,'--exe',f,'--port','0','--prompt','17 times 13','--json','--max-tokens','32','--startup-timeout','20')
   self.assertEqual(json.loads(p.stdout)['choices'][0]['message']['content'],'221');self.assertEqual(m.read_bytes(),before)
 def test_gpu_fails_closed(self):
  from unittest.mock import patch
  import hyper_hardware as hal
  for out in ('{}','{"available":true}','{"schema":1,"available":true,"device":0}','not json'):
   with patch.object(hal,'command',return_value=out):
    self.assertFalse(hal.gpu_calibrate('fixture',0)['available'])
  with patch.object(hal,'command',return_value='{"schema":1,"available":false,"reason":"no-device"}'):
   self.assertEqual(hal.gpu_calibrate('fixture',0)['reason'],'no-device')

 def test_performance_gate(self):
  import copy
  import hyper_qualification as q
  sys.path.insert(0,str(root/'tools'/'bench'));import nemo_decode_ab as b
  host={'schema':q.SCHEMA,'nvidia_inventory_present':True,'binary_sha256':'testexe','config_sha256':'testconfig','expert_profile_sha256':'seed'}
  def run(tps):
   rows=[]
   for case in ('prose','code'):
    for i in range(3):rows.append(dict(case=case,trial=i,prompt_sha256='p',prefill_new=2,prefix_cached=0,output_sha256='o',finish='length',generated=64,budget=64,native_count_match=True,decode_tps=tps,ttft_text_ms=12,prefill_tps=100))
   return dict(binary_sha256='testexe',config_file_sha256='testconfig',weights=['w'],template_sha256='tpl',context=1024,profile_seed='seed',gpu='fixture GPU',rows=rows,quality=[{'case':s,'exact_answer':True,'output_sha256':'v'} for s in ('check','check-code')])
  r={'version':b.PROTOCOL,'mode':'pair','qualification_issues':[],'candidate_host_binding':host.copy(),'runs':{'A':run(60),'B':run(70)}}
  q.check(b,r,host)
  for change in ('lower','different_gpu','different_host','unqualified','override','changed_seed','nongpu','one_trial'):
   rr=copy.deepcopy(r);now=host.copy();cand=rr['runs']['B']
   if change=='lower':
    for row in cand['rows']:row['decode_tps']=60
   elif change=='different_gpu':cand['gpu']='different'
   elif change=='different_host':now['host_sha256']='new'
   elif change=='unqualified':rr['qualification_issues']=['unequal']
   elif change=='override':cand['config_env_overrides']=['STRATA_NEMO_TEST=1']
   elif change=='changed_seed':cand['profile_seed']='other'
   elif change=='nongpu':now['nvidia_inventory_present']=False
   else:cand['rows']=cand['rows'][:1]
   with self.subTest(change=change),self.assertRaises(ValueError):q.check(b,rr,now)

if __name__=='__main__':unittest.main()
