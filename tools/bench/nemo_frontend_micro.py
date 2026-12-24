"""Measure standalone Mistral stream parsing, NOT model tok/s. Optional old frontend.py for A/B."""
import argparse
import gc
import importlib.util
import json
import random
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"terminal"))
from serve import frontend


def source(path):
    name="_poly_nemo_reference"
    sp=importlib.util.spec_from_file_location(name,str(path))
    m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m


def corpus(scale=1):
    writing="When a cloud casts a shadow, droplets scatter the light. "
    value={"path":"notes.txt","content":('A "quote", braces }{, Cyrillic: снег, and a backslash \\.\n'*700*scale),
           "sections":[{"comments":["[x]","{y}"],"n":i} for i in range(100*scale)]}
    return {"text":writing*(700*scale), "thinking":"[THINK]"+writing*(700*scale)+"[/THINK]Snow.",
            "tool":"[TOOL_CALLS]save_note[ARGS]"+json.dumps(value,ensure_ascii=False)+"Done."}


def events(parser, chunks, snapshots=False):
    ev=[]
    ids={}
    def append(block):
        for e in block:
            c=e.call
            if c is None:ev.append((e.kind,e.text,None));continue
            if c.id not in ids:ids[c.id]=len(ids)
            ev.append((e.kind,e.text,(ids[c.id],c.name,c.arguments)))
    states=[]
    for chunk in chunks:
        append(parser.feed(chunk))
        if snapshots:states.append((parser.state,parser.clean,parser.buf))
    append(parser.finish("stop"));return ev,states


def parser(module):
    return module.MistralOutputParser(tools=[{"name":"save_note","parameters":{"type":"object"}}],
        declared_only=True,stream_tools=True)


def compare_chunks(old, n):
    """Check not only final text but event timing, clean/buf/state after each incomplete input."""
    rng = random.Random(890)
    for i in range(n):
        t = ''.join(rng.choices('ab[]{}\"/ 雪', k=rng.randrange(40)))
        val = {"q": [t, {"u": i}], "raw": [rng.randrange(8)]}
        args = json.dumps(val, ensure_ascii=bool(i%2))
        bits = [args, json.dumps(args), json.dumps([t]), json.dumps(t), "false", "{bad}", args[:-1]]
        body = rng.choice(["pre", "", "[THINK]r[/THINK]"]) + "[TOOL_CALLS]" + rng.choice(
            ["save_note", "other"]) + "[ARGS]" + rng.choice(bits) + rng.choice(["end", "[THINK]r[/THINK]", "", "[T"])
        if i%7 == 0: body = body[:rng.randrange(len(body)+1)]
        chunks=[]
        while body:
            k=rng.randrange(1,13); chunks.extend(("", body[:k])); body=body[k:]
        def trace(m):
            p=parser(m); e=[]; states=[]
            # Event lists have fresh IDs. Include per-feed boundaries and normalize after accumulating.
            # Keeping the state even for an empty piece catches premature tool or text emission.
            for c in chunks:
                e.extend(p.feed(c)); states.append((len(e), p.state, p.clean, p.buf))
            e.extend(p.finish("stop")); ids={}
            for v in e:
                if v.call is not None: ids.setdefault(v.call.id, len(ids))
            return states,[(v.kind, v.text, None if v.call is None else
                            (ids[v.call.id], v.call.name, v.call.arguments)) for v in e]
        if trace(old) != trace(frontend):
            raise AssertionError(f"piece-level Mistral parser mismatch in sample {i}")
    print(n, "deterministic partitioned samples matched original (per-feed status, event timing and normalized IDs)")


def elapsed(m,chunks):
    p=parser(m);t=time.perf_counter_ns()
    # Do not keep output or normalize event ids inside the timer.
    for c in chunks:p.feed(c)
    p.finish("stop")
    return (time.perf_counter_ns()-t)/1e6


def measure_request_literals(mod, msgs, rounds=25):
    tags=mod.literal_tags(["[THINK]","[/THINK]","[TOOL_CALLS]","[ARGS]","[INST]","[/INST]"])
    check=mod.mark_think_literals(msgs,None,tags)
    start=time.perf_counter_ns()
    for _ in range(rounds):mod.mark_think_literals(msgs,None,tags)
    return (time.perf_counter_ns()-start)/rounds/1e6,check


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--reference",type=Path)
    a.add_argument("--rounds",type=int,default=5);a.add_argument("--piece-chars",type=int,default=8)
    a.add_argument("--diff-cases",type=int,default=0,help="extra seeded piece-by-piece checks against --reference")
    a.add_argument("--scale",type=int,default=1);o=a.parse_args()
    if min(o.rounds,o.piece_chars,o.scale)<1:a.error("rounds, scale and piece size must be positive")
    old=source(o.reference) if o.reference else None
    if o.diff_cases:
        if not old or o.diff_cases < 0: a.error("--diff-cases needs --reference and a positive count")
        compare_chunks(old,o.diff_cases)
    for name,s in corpus(o.scale).items():
        chunks=[s[i:i+o.piece_chars] for i in range(0,len(s),o.piece_chars)]
        if old is not None and events(parser(old),chunks)!=events(parser(frontend),chunks):
            raise AssertionError("event parity failed: "+name)
        tests=[("candidate",frontend)]+([("original",old)] if old else [])
        res={k:[] for k,_ in tests}
        for _,m in tests:elapsed(m,chunks)
        for n in range(o.rounds):
            for k,m in (tests if n%2==0 else tests[::-1]):
                gc.collect()
                res[k].append(elapsed(m,chunks))
        print(name,len(s),"chars",len(chunks),"pieces",
              {k:round(statistics.median(v),3) for k,v in res.items()},"median CPU-side wall ms")
        if old:print("  parser-only ratio:",round(statistics.median(res["original"])/statistics.median(res["candidate"]),2))
    for label,rep in (("plain-ASCII","English prose and snippets of code. "),
                      ("Cyrillic","Русские тексты с разметкой. "),("square-tags","[123] and <abc> tags ")):
        msgs=[{"role":"user","content":rep*9000*o.scale}]
        tests=[("candidate",frontend)]+([("original",old)] if old else [])
        res={k:[] for k,_ in tests};expected=measure_request_literals(frontend,msgs,1)[1]
        for n in range(o.rounds):
            for k,m in (tests if n%2==0 else tests[::-1]):
                ms,result=measure_request_literals(m,msgs,3)
                if result!=expected:raise AssertionError("prompt marking parity failed: "+label)
                res[k].append(ms)
        print("prompt-literal-scan",label,len(msgs[0]["content"]),"chars",
              {k:round(statistics.median(v),3) for k,v in res.items()},"median CPU-side wall ms")
if __name__=="__main__":main()
