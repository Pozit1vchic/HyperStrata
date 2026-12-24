"""Offline gate: compare greedy raw token IDs over the native stdin GEN protocol.
No server port, no network, no logging of prompts or generations. Python >= 3.9.
"""
import argparse
import contextlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ARMS = {
    "no_draft": ["--no-draft", "--lookup", "0"],
    "head_no_proposals": ["--window", "4", "--mtp-window", "1", "--lookup", "0"],
    "mtp4": ["--window", "4", "--mtp-window", "4", "--lookup", "0"],
}
# Limit the accepted schema to this archive's single-GPU local NemoChonk config.
VALUES = set("--model --vram-reserve-mib --threads --max-context --conversation-cache-mib --prompt-batch --expert-profile --basinkv-index --basinkv-kv-quant --basinkv-resident --pin-workers".split())
FLAGS = {"--basinkv", "--vram-pool"}
STRIP_V = {"--lookup", "--window", "--mtp-window"}
class Invalid(RuntimeError):
    pass

def config_args(args, tmp, cwd):
    out, i = [], 0
    while i < len(args):
        arg = args[i]; i += 1
        if arg == "--no-draft": continue
        if arg in FLAGS: out.append(arg); continue
        if arg not in VALUES|STRIP_V or i == len(args):
            raise Invalid("unsupported config flag or missing value: "+arg)
        value = args[i]; i += 1
        if arg in STRIP_V: continue
        if arg == "--expert-profile":
            src = Path(cwd)/value
            target = Path(tmp)/"expert-profile.txt"
            if src.is_file(): shutil.copyfile(src,target)
            value = str(target)
        elif arg == "--conversation-cache-mib" and value!="0":
            raise Invalid("only this archive's no-disk conversation-cache config is supported")
        out.extend([arg,value])
    return out

@contextlib.contextmanager
def process(cmd, env, cwd, ready_timeout, *, stderr_file=None):
    q = queue.Queue()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL if stderr_file is None else stderr_file, env=env, cwd=cwd,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
    def read():
        try:
            for line in proc.stdout: q.put(line.rstrip())
        finally: q.put(None)
    t = threading.Thread(target=read, daemon=True); t.start()
    def line(deadline):
        try: s = q.get(timeout=max(0,deadline-time.monotonic()))
        except queue.Empty: raise Invalid("engine timeout") from None
        if s is None: raise Invalid("engine exited before READY/DONE; returncode="+str(proc.poll()))
        if s.startswith("ERR"): raise Invalid("engine returned ERR (raw error suppressed)")
        return s
    def send(msg): proc.stdin.write(msg+"\n"); proc.stdin.flush()
    try:
        until=time.monotonic()+ready_timeout
        while not line(until).startswith("READY "): pass
        yield send,line
    finally:
        if proc.poll() is None:
            try: send("QUIT")
            except (OSError,ValueError): pass
            try: proc.wait(timeout=3)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        proc.stdin.close(); t.join(3); proc.stdout.close()

def request(io, ids, n, timeout):
    send, line=io
    if not ids or not all(type(x) is int and 0<=x<2**31 for x in ids):
        raise Invalid("expected a nonempty array of valid integer token IDs")
    send(f"GEN {n} temperature=0 top_k=1 seed=2026 "+",".join(map(str,ids)))
    end=time.monotonic()+timeout
    tokens=[]; rounds=[]
    while True:
        f=line(end).split()
        if not f: continue
        if f[0]=="T":
            if len(f)!=2 or not f[1].isdigit(): raise Invalid("malformed T line")
            tokens.append(int(f[1]))
            if len(tokens)>n: raise Invalid("too many T lines")
        elif f[0]=="MTPG":
            if len(f)!=5: raise Invalid("malformed MTPG trace")
            pos, rows, kept, rejected = map(int,f[1:])
            if pos<0 or not (2<=rows<=4 and 1<=kept<=rows) or rejected not in (0,1) or (rejected and kept==rows):
                raise Invalid("invalid MTPG round")
            rounds.append((pos,rows,kept,rejected))
        elif f[0]=="DONE":
            if len(f)<9: raise Invalid("incomplete DONE")
            count, plen, finish, acc, offered, reused=int(f[1]),int(f[2]),f[5],int(f[6]),int(f[7]),int(f[8])
            if count!=len(tokens) or plen!=len(ids) or not (0<=acc<=offered) or not 0<=reused<=plen:
                raise Invalid("invalid DONE counts")
            if count<1 or finish not in {"length","stop"} or (finish=="length" and count!=n):
                raise Invalid("incomplete generation")
            return dict(tokens=tokens,finish=finish,accepted=acc,offered=offered,reused=reused,
                        trace_rounds=len(rounds),actual_rejects=sum(r for _,_,_,r in rounds),
                        long_actual_rejects=sum(r for p,_,_,r in rounds if p>=2048),
                        crossing_seal_rejects=sum(r for p,w,k,r in rounds if (p+k-1)//16!=(p+w-1)//16))

def ids_at_length(ids,n):
    return (ids*((n+len(ids)-1)//len(ids)))[:n]

def check(cfg,exe,ids, lengths, n, ready_s, gen_s, prefix=(), require_rounds=False):
    if not ids or not all(type(i) is int and 0<=i<2**31 for i in ids):
        raise Invalid("bad base token IDs")
    # Strip ambient engine tweaks; use only this test's identical approved config env.
    env={k:v for k,v in os.environ.items() if not k.startswith("STRATA_")}
    allow={"STRATA_NEMO_STAGE_MB","STRATA_NEMO_STREAM_MIN_USES","STRATA_NEMO_PIPE_ROWS","STRATA_NEMO_VNNI_INT8","STRATA_NEMO_DECODE_V2","STRATA_NEMO_VERIFY_Q8_ONCE"}
    for k,v in cfg.get("env",{}).items():
        if k not in allow: raise Invalid("unsupported config env: "+k)
        env[k]=str(v)
    env["STRATA_POLY_OMNI_TREE"]="0"
    if require_rounds: env["STRATA_NEMO_MTP_GATE_TRACE"]="1"
    env["PATH"]=os.pathsep.join([*cfg.get("lib_dirs",[]),env.get("PATH","")])
    gpu=cfg.get("gpu",0)
    if type(gpu) is not int or gpu<0: raise Invalid("only one selected CUDA device is supported")
    env["CUDA_VISIBLE_DEVICES"]=str(gpu)
    reference, report, mismatches={}, {}, []
    for arm,override in ARMS.items():
        stats=[]
        with tempfile.TemporaryDirectory(prefix="poly-mtp-profile-") as tmp:
            args=config_args(cfg["args"],tmp,cfg["cwd"])
            with process([exe,*prefix,"--serve",*args,*override],env,cfg["cwd"],ready_s) as io:
                for size in lengths:
                    prompt=ids_at_length(ids,size)
                    for follow in (False,True):
                        key=(size,follow)
                        if follow:
                            # Crucially never feed a divergent candidate's output back into its prompt.
                            prompt=prompt+reference[(size,False)]["tokens"]+ids[:8]
                        result=request(io,prompt,n,gen_s)
                        if arm=="no_draft": reference[key]=result
                        oracle=reference[key]
                        seq,truth=result["tokens"],oracle["tokens"]
                        if seq!=truth or result["finish"]!=oracle["finish"]:
                            i=next((i for i,(a,b) in enumerate(zip(truth,seq)) if a!=b),min(len(truth),len(seq)))
                            mismatches.append({"arm":arm,"length":size,"follow":follow,"first_diff_or_end":i,
                                               "target_length":len(truth),"actual_length":len(seq),
                                               "target_finish":oracle["finish"],"actual_finish":result["finish"]})
                        stats.append(dict(length=size,follow=follow,tokens=len(seq),**{k:v for k,v in result.items() if k!="tokens"}))
        report[arm]=stats
    reports=dict(arms=report, mismatches=mismatches)
    controls=[v for arm in ("no_draft","head_no_proposals") for v in report[arm]]
    if any(v["offered"] or v["accepted"] for v in controls): raise Invalid("control arm unexpectedly drafted")
    if mismatches: return 1,dict(status="FAIL_DIVERGED",**reports)
    candidate=report["mtp4"]
    # Aggregate DONE != exact per-round reject trace. Length/EOS may leave guesses unevaluated.
    coverage=dict(offered=sum(x["offered"] for x in candidate),accepted=sum(x["accepted"] for x in candidate),
                  offered_not_counted_accepted=sum(x["offered"]-x["accepted"] for x in candidate),
                  long_offered=sum(x["offered"] for x in candidate if x["length"]>=2048),
                  reused_long_follow=max((x["reused"] for x in candidate if x["length"]>=2048 and x["follow"]),default=0))
    if any(v["trace_rounds"] for v in controls): raise Invalid("control arm unexpectedly verified a window")
    if require_rounds:
        coverage["confirmed_rejects"]=sum(x["actual_rejects"] for x in candidate)
        coverage["confirmed_long_rejects"]=sum(x["long_actual_rejects"] for x in candidate)
    enough=all(i>0 for i in coverage.values())
    return (0 if enough else 2),dict(status="MATCH_OBSERVED" if enough else "INCONCLUSIVE",coverage=coverage,**reports)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--config",required=True,type=Path)
    p.add_argument("--exe",type=Path); p.add_argument("--ids",type=Path,help="JSON array; normally use token IDs produced by the model's tokenizer")
    p.add_argument("--require-rounds",action="store_true",help="Require native trace patch and actual long-context greedy rejection, not just DONE counts")
    p.add_argument("--max-new",type=int,default=48); p.add_argument("--ready-timeout",type=int,default=1200)
    p.add_argument("--request-timeout",type=int,default=900); args=p.parse_args()
    if not 2<=args.max_new<=1024 or min(args.ready_timeout,args.request_timeout)<1: p.error("bad size/deadline")
    cfg=json.loads(args.config.read_text(encoding="utf-8-sig"))
    # Generic synthetic IDs are only a test stimulus: not a real-world quality corpus.
    ids=json.loads(args.ids.read_text(encoding="utf-8-sig")) if args.ids else [137,586,341,716,911,251,649]
    code,out=check(cfg,str((args.exe or Path(cfg["exe"])).resolve()),ids,[128,2047,2048,2049,4097],args.max_new,args.ready_timeout,args.request_timeout,require_rounds=args.require_rounds)
    print(json.dumps(out,indent=2)); return code
if __name__=="__main__":
    try: sys.exit(main())
    except (Invalid,OSError,ValueError,KeyError) as e:
        print("GATE ERROR:",e,file=sys.stderr); sys.exit(3)
