#!/usr/bin/env python3
"""Actual CLI / independent wire oracle. No model downloads, GPU, wheels or network."""
import concurrent.futures as cf
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile

exe = str(Path(sys.argv[1]).resolve())
pack = struct.pack
unpack = struct.unpack
f32 = lambda v: unpack("<f", pack("<f", v))[0]
sha = lambda b: hashlib.sha256(b).hexdigest()

def string(v):
    b = v.encode("utf8")
    return pack("<Q", len(b)) + b

def gguf(path, rows, meta=None):
    """rows is [(name, shape, dtype, offset, raw)] with GGUF dimension order. Multiple and split files supported."""
    meta = meta or {}
    h = b"GGUF" + pack("<IQQ", 3, len(rows), len(meta))
    for k, (t, v) in meta.items():
        h += string(k) + pack("<I", t) + (string(v) if t == 8 else pack({2:"<H",4:"<I",5:"<i",10:"<Q"}[t],v))
    for name, shape, t, off, _ in rows:
        h += string(name) + pack("<I", len(shape)) + pack("<"+"Q"*len(shape),*shape) + pack("<IQ",t,off)
    h += b"\0"*((-len(h))%32)
    raw = bytearray()
    for _, _, _, off, b in rows:
        if off>len(raw):raw.extend(b"\0"*(off-len(raw)))
        raw[off:off+len(b)] = b
    path.write_bytes(h + raw)
    return path

def values_bytes(vals,t):
    if t==0:return b"".join(pack("<f",x) for x in vals)
    if t==1:return b"".join(pack("<e",x) for x in vals)
    return b"".join(pack("<H",unpack("<I",pack("<f",x))[0]>>16) for x in vals)

def oracle(x,fmt):
    out=b""; reconstructed=[]
    for i in range(0,len(x),32):
        block=x[i:i+32]
        vx=max(block,key=abs)
        d=f32(abs(vx)/127) if fmt==8 else f32((vx if vx!=0 else 0.0)/-8)
        inv=f32(1/d) if d else 0.
        f=pack("<e",d); ds=unpack("<e",f)[0];out+=f
        if fmt==8:
            q=[int(math.copysign(math.floor(abs(f32(n*inv))+0.5),n)) for n in block]
            out+=pack("<32b",*q)
        else:
            c=[min(15,int(f32(f32(n*inv)+8.5))) for n in block]
            out+=bytes(c[j]|(c[j+16]<<4) for j in range(16))
            q=[u-8 for u in c]
        reconstructed.extend(ds*u for u in q)
    return out, reconstructed

def run(*a,ok=True):
    pp=sp.run([exe,*map(str,a)],capture_output=True,text=True,timeout=60)
    if ok:
        assert pp.returncode==0,(a,pp.stdout,pp.stderr)
        return json.loads(pp.stdout)
    assert pp.returncode!=0,(a,pp.stdout,pp.stderr)
    return json.loads(pp.stderr)["error"]

with tempfile.TemporaryDirectory(prefix="haq-cli-") as td:
    d=Path(td); c=d/"objects"; unrelated=d/"unrelated.txt";unrelated.write_bytes(b"keep")
    vals=([float(i%15-7) for i in range(32)]+[float(8-i%18) for i in range(32)])*2
    get=lambda model,fmt,cache,*extra,ok=True:run("quantize","--model",model,"--tensor","w","--format",fmt,"--cache",cache,*extra,ok=ok)
    keys=set()
    for t in (0,1,30):
        b=values_bytes(vals,t)
        model=gguf(d/f"model-{t}.gguf",[("w",[32,4],t,0,b)])
        before=sha(model.read_bytes())
        for fmt,target in [("q8_0",8),("q4_0",2)]:
            out=get(model,fmt,c); k=out["key"];assert k not in keys;keys.add(k)
            assert not out["cache_hit"] and not out["inference_qualified"] and out["source_type"]==t
            expected,restored=oracle(vals,target)
            obj=c/"haq-v1"/(k+".haq"); raw=obj.read_bytes();assert len(raw)==184+len(expected)
            assert raw[184:]==expected and sha(expected)==out["payload_sha256"]
            assert sha(raw[:104])==k and sha(raw[:152])==raw[152:184].hex()
            assert sha(b)==out["source_sha256"]
            err=math.sqrt(sum((a-bb)**2 for a,bb in zip(vals,restored))/sum(a*a for a in vals))
            assert abs(err-out["relative_rmse"])<1e-14 and out["max_abs_error"]==max(abs(a-bb) for a,bb in zip(vals,restored))
            assert get(model,fmt,c)["cache_hit"] and get(model,fmt,c,"--max-rel-rmse",0,ok=False)
        assert before==sha(model.read_bytes())
    # Same bytes at a different location reuse the entry; shape/type/content participate in its key.
    b=values_bytes(vals,0)
    model=gguf(d/"same.gguf",[("w",[32,4],0,0,b)]); assert get(model,"q8_0",c)["cache_hit"]
    reshaped=gguf(d/"reshape.gguf",[("w",[64,2],0,0,b)]); assert get(reshaped,"q8_0",c)["key"] not in keys
    changed=gguf(d/"changed.gguf",[("w",[32,4],0,0,values_bytes([5.0]+vals[1:],0))]); assert get(changed,"q8_0",c)["key"] not in keys
    # Fresh process under stricter budget cannot bypass gate; rejected cold conversion publishes nothing.
    cold=d/"reject";assert "rejected" in get(model,"q8_0",cold,"--max-rel-rmse","0",ok=False)
    assert not list((cold/"haq-v1").iterdir())
    # Conventional numbered GGUF shards: metadata-only first + tensor second.
    f1=d/"sh-00001-of-00002.gguf"; f2=d/"sh-00002-of-00002.gguf"
    meta={"split.count":(2,2),"split.no":(2,0),"split.tensors.count":(5,1),"general.architecture":(8,"fixture")}
    gguf(f1,[],meta);meta["split.no"]=(2,1);gguf(f2,[("w",[32,4],0,0,b)],meta)
    assert get(f1,"q8_0",c)["cache_hit"]; f2.unlink();assert get(f1,"q8_0",c,ok=False)
    # Zero scales are legal only for truly zero blocks.
    zeros=gguf(d/"zero.gguf",[("w",[32],0,0,bytes(128))]);z=get(zeros,"q4_0",c,"--max-rel-rmse",0)
    assert z["relative_rmse"]==z["max_abs_error"]==0
    for name,val in [("nan",math.nan),("inf",math.inf),("huge",1e38),("tiny",1e-38)]:
        bad=gguf(d/f"{name}.gguf",[("w",[32],0,0,values_bytes([val]*32,0))])
        assert get(bad,"q8_0",c,ok=False)
    for name,shape,t,badraw in [("quant",[32],8,bytes(34)),("width",[31],0,bytes(124)),
                                ("truncated",[64],0,bytes(4)),("overflow",[64,2**62],0,bytes(128))]:
        bad=gguf(d/(name+".gguf"),[("w",shape,t,0,badraw)]); assert get(bad,"q4_0",c,ok=False)
    bad=gguf(d/"overlap.gguf",[("w",[64],0,0,bytes(256)),("w2",[32],0,32,bytes(128))])
    assert get(bad,"q4_0",c,ok=False)
    for invalid in ("nan","inf","-0.1","1.3","1suffix"):
        assert get(model,"q8_0",c,"--max-rel-rmse",invalid,ok=False)
    # Contending processes: exactly one publisher. Input spans multiple output buffers.
    many=values_bytes(vals*256,0); m=gguf(d/"race.gguf",[("w",[128,256],0,0,many)]);cc=d/"concurrent"
    with cf.ThreadPoolExecutor(8) as runner: results=list(runner.map(lambda _:get(m,"q8_0",cc),range(12)))
    assert len({a["key"] for a in results})==1 and sum(not a["cache_hit"] for a in results)==1
    k=results[0]["key"]; obj=cc/"haq-v1"/(k+".haq")
    assert len(run("cache","inspect","--cache",cc)["entries"])==1
    assert run("cache","clean","--cache",cc,"--key","../unrelated.txt",ok=False)
    assert run("cache","clean","--cache",cc,ok=False)
    original=obj.read_bytes()
    for off in (10,120,183,184,len(original)-1):
        changed=bytearray(original);changed[off]^=1;obj.write_bytes(changed)
        assert run("cache","inspect","--cache",cc,"--key",k,ok=False)
        assert get(m,"q8_0",cc,ok=False)
    obj.write_bytes(original[:10]);assert run("cache","inspect","--cache",cc,ok=False);obj.write_bytes(original)
    if sys.platform!="win32":
        link=d/"sym";link.symlink_to(cc,target_is_directory=True)
        assert run("cache","clean","--cache",link,"--key",k,ok=False)
        obj.unlink();obj.symlink_to(unrelated)
        assert run("cache","clean","--cache",cc,"--key",k,ok=False);obj.unlink();obj.write_bytes(original)
    assert run("cache","clean","--cache",cc,"--key",k)["removed"]==k and not obj.exists()
    assert run("cache","inspect","--cache",cc)=={"entries":[]} and unrelated.read_bytes()==b"keep"
print("PASS: 6 independent GGUF encoder/quality oracles, cache identity, strict gates, splits, malformed/extreme inputs, concurrency, integrity and keyed clean")

