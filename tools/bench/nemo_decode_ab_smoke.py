"""Linux/macOS-only synthetic pipeline test (the generated native stand-in uses a shebang).
Real server.py --engine strata, fake stdin/stdout engine, no GGUF weights, no CUDA timings.
Run explicitly: python tools/bench/nemo_decode_ab_smoke.py
"""
import os,json,sys,tempfile
from pathlib import Path
if os.name=="nt":
 sys.exit("This synthetic shebang test runs on POSIX; run test_nemo_decode_ab.py on Windows.")
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'terminal'/'tools'));sys.path.insert(0,str(root/'tools'/'bench'))
import nemo_decode_ab as b
from strata_tokenizer import BYTE_TO_UNICODE
with tempfile.TemporaryDirectory() as d:
 w=Path(d);tok=w/'tok';tok.mkdir()
 vocab={c:i for i,c in BYTE_TO_UNICODE.items()}
 for t in ('<|im_start|>','<|im_end|>','<|endoftext|>'):vocab[t]=len(vocab)
 for k,o in {'vocab.json':vocab,'token_type.json':[1]*256+[3]*3,'tokenizer.json':{'pre':'qwen35','special_ids':{}}}.items():(tok/k).write_text(json.dumps(o))
 (tok/'merges.txt').write_text('')
 model=w/'fake.gguf';model.write_bytes(b'NO WEIGHTS; PROTOCOL TEST')
 f=w/'strata-poly'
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
 code=b.main(["pair","--config",str(cf),"--candidate-exe",str(f),"--python",sys.executable,"--output",str(out),"--tokens","64","--repeats","1","--records","4","--startup-timeout","40"])
 r=json.loads(out.read_text())
 assert code==0 and r["paired_speedups"]=={"code":1.0,"prose":1.0}
 assert seed.read_text()=="test-seed"
 print("PASS: synthetic protocol + real server in A and B. These are NOT model performance numbers.")
