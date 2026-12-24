"""One-GPU, one-request-at-a-time A/B through this checkout's own server. Stdlib only."""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
PROFILE_KEYS = ("STRATA_NEMO_PROFILE", "STRATA_NEMO_ROUTES", "STRATA_NEMO_DECODE_STATS",
                "HYPERSTRATA_HGC_PROFILE", "HYPERSTRATA_HGC_TRACE")
PROTOCOL = 1


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def sha_file(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def positive(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def normalize_pci(value):
    if not isinstance(value,str):return None
    m=re.fullmatch(r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])",value)
    if not m:return None
    d,b,dev,fun=m.groups()
    return f"{int(d,16):04x}:{int(b,16):02x}:{int(dev,16):02x}.{fun}"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def argval(cfg, flag, required=True):
    args=cfg.get("args") or []
    ix=[i for i,k in enumerate(args) if k==flag]
    if any(not isinstance(k,str) or k.startswith(flag+"=") for k in args) or len(ix)>1 or (required and not ix) or any(
            i+1>=len(args) or not args[i+1] or args[i+1].startswith("--") for i in ix):
        raise ValueError(f"{flag}: need one distinct flag/value pair")
    return args[ix[0]+1] if ix else None


def local_path(p, base):
    p = Path(p)
    return (p if p.is_absolute() else base / p).resolve()


def weights(cfg, base):
    first = local_path(argval(cfg, "--model"), base)
    args=cfg.get("args") or []
    explicit=[i for i,t in enumerate(args) if t=="--shard"]
    if any(t.startswith("--shard=") for t in args) or any(i+1>=len(args) or not args[i+1] or args[i+1].startswith("--") for i in explicit):
        raise ValueError("--shard requires a separate path per occurrence")
    if explicit:
        out=[first,*[local_path(args[i+1],base) for i in explicit]]
    else:
        # Match Shards::Shards: metadata, not a filename that happens to look split,
        # controls implicit enumeration. Read only the GGUF index, never tensor data.
        from gguf_reader import GGUFFile
        md=GGUFFile(first).metadata
        n=md.get("split.count",1)
        if md.get("split.no",0)!=0 or type(n) is not int or not 1<=n<=99999:
            raise ValueError("missing first shard or invalid GGUF split metadata")
        out=[first]
        if n>1:
            tail=f"-00001-of-{n:05d}.gguf"
            if not first.name.endswith(tail):raise ValueError("first shard name disagrees with GGUF metadata; specify --shard explicitly")
            out.extend(first.with_name(first.name[:-len(tail)]+f"-{i:05d}-of-{n:05d}.gguf") for i in range(2,n+1))
    if len(set(out))!=len(out) or not all(p.is_file() for p in out):
        raise ValueError("missing or duplicate physical GGUF shard paths")
    return out


def cfg_copy(input_cfg, base, exe, env, tmp, profiling=0):
    cfg = json.loads(json.dumps(input_cfg))
    cfg["env"] = dict(cfg.get("env") or {})
    for item in env:
        name, sep, val = item.partition("=")
        if not sep or not re.fullmatch(r"STRATA_(?:NEMO|POLY)_[A-Z0-9_]+", name):
            raise ValueError("--env requires STRATA_NEMO_...=value or STRATA_POLY_...=value")
        cfg["env"][name] = val
    # In particular, sync profiling serializes CPU and GPU: never enable it in an A/B.
    cfg["env"].update({key: "0" for key in PROFILE_KEYS})
    cfg["env"]["STRATA_NEMO_PROFILE"] = str(profiling)
    cfg.update(exe=str(exe), cwd=str(base), parallel=1, host="127.0.0.1",
               port=0, log=str(tmp / "native.log"), open_browser=False,
               trace_events=False, switch_on_request=False)
    # Native save_profile can change this file as requests run/engine exits.
    # Always give each variant its OWN identically seeded copy, including all args mirrors.
    variants = [cfg.get(k) or [] for k in ("args", "args_written", "user_args")]
    paths = {local_path(a[i+1], base) for a in variants for i, t in enumerate(a[:-1])
             if t == "--expert-profile"}
    if len(paths) != 1:
        raise ValueError("expected one consistent explicit --expert-profile in Nemo config")
    path = paths.pop()
    dst = tmp / "expert-profile.txt"
    if path.exists():
        shutil.copyfile(path, dst)
    for a in variants:
        for i in range(len(a)-1):
            if a[i] == "--expert-profile":
                a[i+1] = str(dst)
    return cfg, (sha_file(dst) if dst.is_file() else None)


def payload(model, case, trial, tokens, records):
    # Unique deterministic short prefix each repeat, identical A vs B. No user chats.
    key = f"N{trial:02d}-{case}."
    if case == "prose":
        q = "Write a detailed field guide of at least 1,000 words to observing clouds, with many original examples."
    elif case == "code":
        rng = random.Random(890)
        data = "\n".join(f"{i:04d} {rng.choice(('Elm','Ash','Fir','Oak'))} {rng.randrange(10**6)}"
                         for i in range(records))
        q = ("Example inventory rows: ID, site, count.\n"+data+
             "\nWrite a detailed Python implementation and tests for a streaming inventory report. Explain each choice.")
    elif case.startswith("fresh-"):
        # Fixed identical synthetic corpus for A/B, independently seeded per trial
        # and case. Labels are targets, not counts. Native DONE determines actual
        # fresh rows; the joint gate rejects samples outside the declared band.
        target = int(case.split("-")[1])
        rng = random.Random((target << 8) | trial)
        data = "\n".join(f"{i:05d}: {rng.choice(('Elm','Ash','Fir','Oak'))}, item {rng.randrange(100000,1000000)}, stock {rng.randrange(1,999)}."
                         for i in range(max(1, (target - 80) // 15)))
        q = ("Inventory records follow.\n" + data +
             "\nWrite a detailed inventory audit guide of at least 1000 words. Discuss validation, duplicate records, robust implementation and testing.")
    elif case == "check":
        q = "What integer is 17 times 13? Answer only with the number."
    elif case == "check-code":
        q = "What is len(set([4,4,0,1,1])) in Python? Answer only with the integer."
    else:
        q = "Describe one advantage of keeping a notebook."
    return {"model": model, "messages": [{"role":"user","content":key+"\n"+q}],
            "max_tokens": tokens, "temperature": 0.0, "top_k": 1, "seed": 890,
            "stream": True, "stream_options": {"include_usage": True},
            **({"reasoning_effort":"low"} if case.startswith("check") else {})}


def parse_sse(lines, t0, clock=time.perf_counter, quality_only=False):
    out, why = [], []
    first = reason = timing = usage = None
    ended = False
    for raw in lines:
        if not raw.startswith(b"data:"):     # ignore comments/keepalives; progress has its own payload
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            ended = True
            break
        c = json.loads(data)
        if "error" in c:
            raise ValueError("server returned a stream error")
        if "timings" in c:
            timing = c["timings"]
        if c.get("usage") is not None:
            usage = c["usage"]
        for ch in c.get("choices") or ():
            d = ch.get("delta") or {}
            content, thinking = d.get("content") or "", d.get("reasoning_content") or ""
            if content or thinking:
                if first is None:
                    first = 1000*(clock()-t0)
                out.append(content)
                why.append(thinking)
            if d.get("tool_calls"):
                raise ValueError("unexpected tool call for text-only benchmark")
            if ch.get("finish_reason"):
                reason = ch["finish_reason"]
    if not ended or not reason or not usage or not timing or first is None:
        raise ValueError("incomplete response: need DONE, text/reasoning, usage, finish and native timings")
    n, ms, tps = usage.get("completion_tokens"), timing.get("predicted_ms"), timing.get("predicted_per_second")
    if type(n) is not int or n < 1 or timing.get("predicted_n") != n or (not quality_only and (not positive(ms) or not positive(tps))):
        raise ValueError("no valid native decode measurements")
    # predicted_n may include server-added tokens; predicted_per_second instead uses native DONE.
    # Both measurements are rounded by the server to one decimal. Do not equate synthetic
    # API output tokens with actual model decode or use TTFT/arrival rate as engine tok/s.
    native_count_match = bool(positive(ms) and positive(tps) and
                              abs(ms*tps/1000-n) <= 0.002 + 0.00005*(ms+tps))
    prompt_n, cache_n = timing.get("prompt_n"), timing.get("cache_n")
    if any(type(x) is not int or x < 0 for x in (prompt_n, cache_n)):
        raise ValueError("invalid native prefill counts")
    visible, thought = "".join(out), "".join(why)
    return {"generated": n, "native_count_match": native_count_match,
            "finish": reason, "decode_tps": tps, "decode_ms": ms, "ttft_text_ms": round(first,2),
            "prefill_new": prompt_n, "prefix_cached": cache_n, "prefill_ms": timing.get("prompt_ms"),
            "prefill_tps": timing.get("prompt_per_second"), "drafts": timing.get("draft_n"),
            "accepted": timing.get("draft_n_accepted"), "output_sha256": digest([visible, thought])}, visible


def http(port, key, path, body=None, sse=False, timeout=600, quality_only=False):
    # Never use a proxy or allow a redirect. Requests go only to our local process.
    c = HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {"Authorization": "Bearer "+key, "Content-Type":"application/json"}
    try:
        t = time.perf_counter()
        c.request("POST" if body is not None else "GET", path,
                  body=json.dumps(body).encode() if body is not None else None, headers=headers)
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"local {path} returned HTTP {r.status}")
        return parse_sse(r,t,quality_only=quality_only) if sse else json.load(r)
    finally:
        c.close()


def wait_ready(tmp, proc, key, timeout, expect):
    sys.path.insert(0,str(ROOT/"terminal"))
    try:
        from serve.owned_ready import owned_port, check_live
    finally:
        sys.path.pop(0)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited before READY ({proc.returncode}); see its console")
        try:
            rec = load(tmp / "ready.json")
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(.2)
            continue
        port = owned_port(rec, proc.pid)
        live = http(port,key,"/v1/telemetry",timeout=10)
        check_live(rec, live, expect)
        return port
    raise TimeoutError("server not ready before deadline")


@contextlib.contextmanager
def serve(terminal, cfg, tmp, timeout, python=None, perf400=False):
    configfile = tmp/"trial.json"
    configfile.write_text(json.dumps(cfg), encoding="utf-8")
    secret = secrets.token_hex(24)
    Python = python or (terminal/".venv"/"Scripts"/"python.exe" if os.name=="nt" else Path(sys.executable))
    cmd = [str(Python), str(terminal/"serve"/"server.py"), "--engine","strata",
           "--config",str(configfile),"--offline","--host","127.0.0.1","--port","0",
           "--parallel","1","--no-fit-max-tokens","--strict-model","--owner-fd","0",
           "--ready-file",str(tmp/"ready.json")]
    # Do not let a benchmark clean up another session's "leftover" processes.
    sys.path.insert(0,str(terminal))
    try:
        from serve.launch_identity import attestation
    finally:
        sys.path.pop(0)
    owner_key=secrets.token_bytes(32)
    expected=attestation(owner_key,configfile.read_bytes(),cmd[2:])
    env = dict(os.environ, STRATA_API_KEY=secret, STRATA_KEEP_LEFTOVERS="1", STRATA_NO_PRESET="1",
               STRATA_OWNER_ATTEST_KEY=owner_key.hex())
    if perf400:
        env["HYPERSTRATA_PERF400_QUALIFICATION"] = "1"
    proc = subprocess.Popen(cmd, cwd=terminal, stdin=subprocess.PIPE, env=env,
                            start_new_session=(os.name != "nt"))
    try:
        yield wait_ready(tmp,proc,secret,timeout,expected), secret
    finally:
        # Only the child created above. Built-in --owner-fd drains on EOF (Windows included).
        proc.stdin.close()
        try:
            proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)


def qualification(a, b, require_drafts=False):
    errors = []
    if a["weights"] != b["weights"] or a["template_sha256"] != b["template_sha256"] or a["context"] != b["context"]:
        errors.append("weights, template or context differ")
    if a.get("tokenizer_files_sha256") != b.get("tokenizer_files_sha256"):
        errors.append("tokenizer files differ")
    if a["profile_seed"] != b["profile_seed"]:
        errors.append("expert-profile starting contents differ")
    if a["gpu"] != b["gpu"] or not normalize_pci(a.get("gpu_pci")) or normalize_pci(a.get("gpu_pci"))!=normalize_pci(b.get("gpu_pci")):
        errors.append("actual native PCI GPU identity missing or differs")
    if a.get("restarts_or_fallback") or b.get("restarts_or_fallback"):
        errors.append("server restarted/fell back; inspect local console")
    if len(a["rows"]) != len(b["rows"]) or not a["rows"]:
        errors.append("different or missing trials")
    for r in (a,b):
        if len({(x["case"],x["trial"]) for x in r["rows"]})!=len(r["rows"]):
            errors.append("duplicated benchmark case/repeat IDs")
    for x,y in zip(a["rows"],b["rows"]):
        label=f'{x["case"]} #{x["trial"]}'
        if any(x[k] != y[k] for k in ("case","trial","prompt_sha256","prefill_new","prefix_cached","budget")):
            errors.append(label+": different prompts, requested budgets or prefix reuse")
        if x["output_sha256"] != y["output_sha256"]:
            errors.append(label+": different greedy text/reasoning")
        for r in (x,y):
            if r["finish"] != "length" or r["generated"]!=r["budget"] or not r["native_count_match"]:
                errors.append(label+": early stop, extra tokens, or missing full native budget")
                break
    if [r.get("case") for r in a["quality"]] != ["check","check-code"] or [r.get("case") for r in b["quality"]] != ["check","check-code"]:
        errors.append("missing, duplicated, reordered or mismatched quality checks")
    for x,y in zip(a["quality"],b["quality"]):
        if (x.get("prompt_sha256")!=y.get("prompt_sha256") or x.get("budget")!=y.get("budget") or
                x["output_sha256"] != y["output_sha256"] or not (x["exact_answer"] is True and y["exact_answer"] is True)):
            errors.append(x["case"]+": deterministic quality check failed")
    if require_drafts and not any((r.get("drafts") or 0) > 0 for r in b["rows"]):
        errors.append("candidate not observed offering speculative tokens")
    return list(dict.fromkeys(errors))


def summarize(rows):
    report = {}
    for case in sorted({r["case"] for r in rows}):
        rr=[r for r in rows if r["case"]==case]
        report[case] = {"n":len(rr)}
        for k in ("decode_tps","ttft_text_ms","prefill_tps","prefill_new","prefix_cached","generated"):
            vals=[r[k] for r in rr if r[k] is not None]
            report[case][k+"_median"]=statistics.median(vals) if vals else None
        report[case]["decode_tps_range"]=[min(r["decode_tps"] for r in rr),max(r["decode_tps"] for r in rr)]
    return report


def phase_rows(log):
    out=[]
    for line in log.splitlines():
        m=re.fullmatch(r"nemo prof\[sync\] n=(\d+) frames=(\d+):((?: [a-z_]+=[\d.]+)+)\s*",line)
        if m and m[1]=="1":
            out.append({k:float(v) for k,v in re.findall(r"([a-z_]+)=([\d.]+)",m[3])})
    return out


def run_trial(opt, name, cfg_path, exe_arg, env, profiling=0):
    src=load(cfg_path); terminal=opt.terminal.resolve()
    base=local_path(src.get("cwd") or terminal,terminal)
    exe=local_path(exe_arg or src["exe"],base)
    if not exe.is_file():
        raise ValueError(f"{name}: executable not found: {exe}")
    from strata_control import user_args
    effective={**src,"args":user_args.merge(list(src["args"]),user_args.capture(src))}
    shards=weights(effective,base)
    sig=lambda: [[p.name,digest(os.path.normcase(str(p))),p.stat().st_size,p.stat().st_mtime_ns] for p in shards]
    ident=sig()
    with tempfile.TemporaryDirectory(prefix="poly-nemo-ab-") as d:
        tmp=Path(d)
        cfg, seed=cfg_copy(src,base,exe,env,tmp,profiling)
        if getattr(opt,"bind_host",False):
            # Match BOTH managed launches: private writable expert/cold/prefix paths.
            sys.path.insert(0,str(ROOT))
            from hyperstrata import managed
            stage=tmp/"managed";stage.mkdir()
            cfg=managed(cfg,base,stage,exe,cfg.get("model_name") or "bench")
            if name=="B" and cfg.get("vision"):
                # The candidate must use the SAME HyperStrata reader as production; A retains its original reader.
                import hyper_vision
                hyper_vision.configure(cfg,ROOT)
            cfg["log"]=str(tmp/"native.log")  # consumed by phase/restart audit below
        tokenizer=local_path(cfg["tokenizer"],base)
        token_files={f:sha_file(tokenizer/f) for f in ("vocab.json","token_type.json","tokenizer.json",
                                                       "merges.txt","merges.json") if (tokenizer/f).is_file()}
        if "vocab.json" not in token_files: raise ValueError("config must reference an installed tokenizer")
        rep={"name":name,"binary_sha256":sha_file(exe),"tokenizer_files_sha256":token_files, "config_file_sha256":sha_file(cfg_path),
             "weights":ident,"profile_seed":seed,"config_env_overrides":list(env),"rows":[],"quality":[]}
        print(f"{name}: loading a single server...",flush=True)
        with serve(terminal,cfg,tmp,opt.startup_timeout,opt.python,getattr(opt,"perf400",False)) as (port,key):
            props=http(port,key,"/props")
            status=http(port,key,"/v1/status")
            if (not props.get("model_path") or local_path(props["model_path"],base)!=shards[0]
                    or props.get("total_slots")!=1 or status.get("concurrency",{}).get("serving")!=1):
                raise ValueError("actual weights path or single-slot check failed")
            machine=status.get("machine") or {}
            pci=normalize_pci(machine.get("native_gpu_pci"))
            if not pci:raise ValueError("actual single-GPU native PCI bus ID missing")
            rep.update(template_sha256=digest(props["chat_template"]),context=props["default_generation_settings"]["n_ctx"],
                       gpu=(machine.get("gpu") or {}).get("name"),gpu_pci=pci,engine=status.get("engine"),
                       initial_expert_placement=status.get("native_expert_placement"))
            model=props["model_alias"]
            def request(case,trial,n):
                msg=payload(model,case,trial,n,opt.records)
                before=http(port,key,"/metrics")["totals"]["requests"]
                qual=case.startswith("check") or case=="warmup"
                row,visible=http(port,key,"/v1/chat/completions",msg,True,quality_only=qual)
                after=http(port,key,"/metrics")
                if after["totals"]["requests"] != before+1:
                    raise ValueError("concurrent request, engine restart or incomplete request metrics")
                native=after["requests"][0]  # most recent first on this isolated, serial server
                if (native.get("decode_ms")!=row["decode_ms"] or
                    (not qual and native.get("decode_tok_s")!=row["decode_tps"])):
                    raise ValueError("stream and native /metrics disagree")
                row.update(native_count_match=row["native_count_match"] and native.get("engine_generated")==row["generated"],
                           native_generated=native.get("engine_generated"), expert_hit_rate=native.get("hit_rate"),
                           expert_pcie_share=native.get("pcie_share"))
                row.update(native_prompt_read=native.get("prompt_read"),
                           native_token_ids_sha256=native.get("qualification_output_ids_sha256"),
                           perf400_native=native.get("perf400"),
                           engine_queue_to_first_token_ms=(round(native["first_engine_token_s"] * 1000, 3)
                               if native.get("first_engine_token_s") is not None else None))
                row.update(case=case,trial=trial,budget=n,prompt_sha256=digest({k:v for k,v in msg.items() if k!="model"}))
                return row,visible
            request("warmup",0,16)  # deliberately excluded
            if profiling:
                request("prose",1,min(256,opt.tokens))
            else:
                for case,expected in (("check","221"),("check-code","3")):
                    row,visible=request(case,0,256)
                    row["exact_answer"]=visible.strip().rstrip(".").strip()==expected
                    rep["quality"].append(row)
                for i in range(1,opt.repeats+1):
                    cases=("prose","code","fresh-1024","fresh-8192","fresh-32768") if getattr(opt,"perf400",False) else ("prose","code")
                    for case in cases:
                        row,_=request(case,i,opt.tokens); rep["rows"].append(row)
                        print(f'{name} {case} {i}: native={row["decode_tps"]:.1f} tok/s; '
                              f'new prompt={row["prefill_new"]}; TTFT={row["ttft_text_ms"]:.0f} ms; '
                              f'out={row["generated"]}/{opt.tokens} {row["finish"]}',flush=True)
        if sig()!=ident:
            raise ValueError("model shard changed during run")
        log=(tmp/"native.log").read_text(encoding="utf-8",errors="replace")
        rep["restarts_or_fallback"]=(log.count("engine started:")!=1 or
                                     f"engine started: {exe} --serve " not in log or
                                     "starting it again without" in log)
        if profiling:
            rep["sync_phase_ms_n1"]=phase_rows(log)
            if not rep["sync_phase_ms_n1"]: raise ValueError("no sync phase samples for n=1 in binary log")
        else:
            rep["summary"]=summarize(rep["rows"])
        return rep


def main(args=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("pair","profile"))
    p.add_argument("--config",type=Path,required=True,help="active baseline run JSON; original is never edited")
    p.add_argument("--baseline-exe",type=Path,help="default: exe from --config")
    p.add_argument("--candidate-exe",type=Path,help="new compiled executable")
    p.add_argument("--candidate-config",type=Path,help="optional opt-in experiment; same weights and template required")
    p.add_argument("--baseline-env",action="append",default=[])
    p.add_argument("--bind-host",action="store_true",help="bind HTTP/native, source, GPU driver, exact inputs and host environment for HyperStrata performance policy")
    p.add_argument("--candidate-env",action="append",default=[])
    p.add_argument("--require-candidate-drafts",action="store_true")
    p.add_argument("--perf400",action="store_true",help="also qualify real fresh prompt sizes near 1K/8K/32K and exact generated IDs")
    p.add_argument("--terminal",type=Path,default=ROOT/"terminal")
    p.add_argument("--python",type=Path,help="server interpreter; default terminal/.venv/Scripts/python.exe on Windows")
    p.add_argument("--tokens",type=int,default=256);p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--records",type=int,default=128,help="synthetic rows prefixed to the code case")
    p.add_argument("--startup-timeout",type=int,default=900)
    p.add_argument("--reverse",action="store_true",help="run B then A to check run order/thermal effects")
    p.add_argument("--output",type=Path,required=True,help="new local JSON; never overwritten")
    opt=p.parse_args(args)
    if opt.output.exists(): p.error("output already exists; choose a NEW filename")
    if opt.perf400 and (opt.mode != "pair" or not opt.bind_host or opt.repeats < 3 or opt.candidate_env or opt.baseline_env):
        p.error("--perf400 requires a host-bound A/B pair, at least 3 repeats, and persistent explicit config flags, never --*-env overrides")
    if not 64<=opt.tokens<=8192 or not 1<=opt.repeats<=25 or not 0<=opt.records<=20000 or opt.startup_timeout<1:
        p.error("require 64..8192 tokens, 1..25 repeats, 0..20000 records, positive startup timeout")
    if opt.mode=="pair" and not(opt.candidate_config or opt.candidate_exe or opt.candidate_env or opt.baseline_env):
        p.error("pair requires a candidate executable, configuration or environment difference")
    # The wrapper and direct bench executable share the same private launch
    # lease as native matrix/serve. A conventional original 890 service is
    # still checked separately by process name and TCP port.
    sys.path[:0]=[str(ROOT),str(ROOT/"terminal"),str(ROOT/"terminal"/"tools")]
    import hyperstrata
    from hyper_owned_state import owner_lease
    with owner_lease(hyperstrata.default_state()/"launch.lock"):
        return execute(opt,p)


def execute(opt,p):
    if opt.python: opt.python=opt.python.resolve()
    for arg in ("baseline_exe","candidate_exe"):
        v=getattr(opt,arg)
        if v:setattr(opt,arg,v.resolve())
    if opt.mode=="pair" and opt.candidate_config:
        c1,c2=load(opt.config),load(opt.candidate_config)
        from strata_control import user_args
        paths=[weights({**c,"args":user_args.merge(list(c["args"]),user_args.capture(c))},local_path(c.get("cwd") or opt.terminal,opt.terminal.resolve())) for c in (c1,c2)]
        if paths[0]!=paths[1]:p.error("candidate must reference the SAME physical model files")
    if os.name=="nt":
        # Ports alone miss an embedded/native service or a differently configured port.
        # Inspect only process names; never terminate another user's application.
        r=subprocess.run(["tasklist","/FO","CSV","/NH"],capture_output=True,timeout=20,check=True)
        names={row[0].lower() for row in csv.reader(r.stdout.decode(errors="replace").splitlines()) if row}
        possible={"strata-poly.exe", Path(load(opt.config)["exe"]).name.lower()}
        possible.update(x.name.lower() for x in (opt.baseline_exe,opt.candidate_exe) if x)
        if opt.candidate_config:possible.add(Path(load(opt.candidate_config)["exe"]).name.lower())
        if names & possible:p.error("a PolyStrata engine is still running; close it first")
    # Even on the dedicated ephemeral port a second 95B engine would overload memory.
    # Refuse the default/specified ports if in use; never try to stop that process.
    for config in {opt.config,opt.candidate_config or opt.config}:
        for probe in {8080,int(load(config).get("port") or 8080)}:
            with socket.socket() as sock:
                sock.settimeout(.3)
                if sock.connect_ex(("127.0.0.1",probe))==0:
                    p.error(f"port {probe} in use: close your existing server first")
    rep={"version":PROTOCOL,"mode":opt.mode,"tokens":opt.tokens,"records":opt.records,"runs":{}}
    if opt.perf400:rep["perf400_protocol"]="hyperstrata.perf400.qualification.v1"
    specs=[("A",opt.config,opt.baseline_exe,opt.baseline_env),
           ("B",opt.candidate_config or opt.config,opt.candidate_exe or (None if opt.candidate_config else opt.baseline_exe),opt.candidate_env)]
    if opt.mode=="profile": specs=specs[1:]
    elif opt.reverse: specs.reverse()
    for sp in specs:
        bind = None
        if opt.bind_host and opt.mode=="pair" and sp[0]=="B" and sp[2] is not None:
            sys.path.insert(0,str(ROOT/"terminal"))
            import hyper_qualification
            # This module may be __main__ when launched via the CLI.
            bind=lambda: hyper_qualification.bind(sys.modules[__name__],ROOT,sp[1],sp[2])
            before=bind()
        rep["runs"][sp[0]]=run_trial(opt,*sp,profiling=int(opt.mode=="profile"))
        if bind is not None:
            after=bind()
            if before==after:rep["candidate_host_binding"]=after
    if opt.mode=="pair":
        a,b=[rep["runs"][k] for k in ("A","B")]
        rep["qualification_issues"]=qualification(a,b,opt.require_candidate_drafts)
        if opt.bind_host and "candidate_host_binding" not in rep:
            rep["qualification_issues"].append("host/candidate identity changed or was not confirmed")
        if opt.perf400:
            from perf400_gates import joint_issues, result_summary, feature_activity
            rep["qualification_issues"] += joint_issues(a,b)
            rep["perf400_summary"] = result_summary(a,b)
            trial=load(opt.candidate_config or opt.config).get("perf400_trial") or {}
            required=(rep.get("candidate_host_binding") or {}).get("required_native_paths",[])
            activity=feature_activity(b["rows"],sorted(set((trial.get("features") or [])+required)))
            rep["perf400_feature_activity"]=activity
            rep["qualification_issues"] += [f"{name}: required native path did not activate" for name in required if activity.get(name)!="observed"]
        if rep["qualification_issues"]:
            print("NOT QUALIFIED: "+"; ".join(rep["qualification_issues"]))
        else:
            rep["paired_speedups"]={k:round(b["summary"][k]["decode_tps_median"]/a["summary"][k]["decode_tps_median"],4)
                                    for k in a["summary"]}
            rep["candidate_at_least_200_median"]={k:v["decode_tps_median"]>=200 for k,v in b["summary"].items()}
            print("Per-case median decode speedup:",rep["paired_speedups"])
            print("Candidate per-case median >=200 tok/s:",rep["candidate_at_least_200_median"])
    with opt.output.open("x",encoding="utf-8") as f: json.dump(rep,f,indent=2,ensure_ascii=False,allow_nan=False)
    print("Saved",opt.output)
    return 2 if rep.get("qualification_issues") else 0


if __name__=="__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, RuntimeError) as err:
        sys.exit(str(err))
