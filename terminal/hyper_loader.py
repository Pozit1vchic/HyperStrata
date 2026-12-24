"""Offline model inventory. Only metadata is read unless verification is requested.

A catalog match is a candidate, not an assurance of a working graph, quant,
tokenizer, backend or sufficient memory. Execution stays in the native engine.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import struct
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath

from strata_control.gguf_preflight import _Reader, MAX_METADATA_KEYS, MAX_TENSORS
from tools.gguf_reader import BLOCK_GEOMETRY, GGML_TYPES
from hyper_model_import import SUPPORTED

_SCHEMA = 1
_SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf", re.I)
_BITS = {"BOOL":8, "U8":8, "I8":8, "F8_E4M3":8, "F8_E5M2":8, "F8_E8M0":8,
         "F8_E4M3FNUZ":8, "F8_E5M2FNUZ":8,
         "F16":16, "BF16":16, "U16":16, "I16":16, "F32":32, "I32":32,
         "U32":32, "F64":64, "I64":64, "U64":64, "C64":64, "F4":4,
         "F6_E2M3":6, "F6_E3M2":6}
_TYPES = {**GGML_TYPES, 41:"Q1_0"}
_GEOM = {**BLOCK_GEOMETRY, "TQ1_0":(256,54), "TQ2_0":(256,66), "Q1_0":(128,18)}
_SHAPE = {"block_count", "embedding_length", "attention.head_count", "attention.head_count_kv",
          "attention.key_length", "attention.value_length", "attention.sliding_window",
          "context_length", "expert_count", "expert_used_count", "feed_forward_length"}
_FMT = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
_MAX_TOTAL_TENSORS = 250000

def _unique(items):
    obj = {}
    for k,v in items:
        if k in obj: raise ValueError(f"duplicate JSON key {k[:100]!r}")
        obj[k] = v
    return obj

def _json(path, limit):
    if not path.is_file(): raise ValueError(f"missing regular file {path.name}")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data)>limit: raise ValueError(f"{path.name} exceeds {limit} bytes")
    result=json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique)
    if not isinstance(result,dict): raise ValueError(f"{path.name}: expected JSON object")
    return result

def _safe_component(s):
    return bool(isinstance(s,str) and s not in ("",".","..") and
                "/" not in s and "\\" not in s and ":" not in s and
                not PureWindowsPath(s).is_reserved() and
                not s.endswith((" ", ".")) and not any(ord(c)<32 for c in s))

def _resolve(reference):
    value=os.fspath(reference)
    if not value.startswith("hf://"):
        return Path(os.path.abspath(Path(value).expanduser())), None
    valid=r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}"
    match=re.fullmatch(rf"hf://({valid})/({valid})(?:@({valid}))?(?:/(.+))?",value)
    if not match: raise ValueError("use hf://ORG/REPO[@revision][/file] (local Hugging Face cache)")
    org,repo,rev,rel=match.groups()
    if not all(_safe_component(x) for x in (org,repo,rev or "main",*(rel.split("/") if rel else []))) or "--" in org or "--" in repo:
        raise ValueError("invalid cached repository reference")
    default_cache=Path(os.environ.get("XDG_CACHE_HOME",str(Path.home()/".cache")))/"huggingface"
    home=Path(os.environ.get("HF_HOME",str(default_cache))).expanduser()
    hub=Path(os.environ.get("HF_HUB_CACHE",os.environ.get("HUGGINGFACE_HUB_CACHE",str(home/"hub")))).expanduser().resolve()
    store=(hub/f"models--{org}--{repo}").resolve()
    if store.parent != hub: raise ValueError("repository must be inside HF_HUB_CACHE")
    rev=rev or "main"
    if re.fullmatch(r"[a-fA-F0-9]{40}",rev): commit=rev.lower()
    else:
        ref=store/"refs"/rev
        if not ref.is_file() or not ref.resolve().is_relative_to(store) or ref.stat().st_size>64:
            raise ValueError(f"cached ref {org}/{repo}@{rev} not found; supply a local snapshot or commit hash")
        commit=ref.read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[0-9a-f]{40}",commit): raise ValueError("malformed cached commit")
    snap=store/"snapshots"/commit
    path=snap.joinpath(*rel.split("/")) if rel else snap
    if not path.exists() or not path.resolve().is_relative_to(store):
        raise ValueError("repository object is not in the local Hugging Face cache; no download was attempted")
    # Keep logical filenames (HF snapshot files are often links into blobs/).
    return path,store

def _relcheck(paths, store):
    if store and any(not p.resolve().is_relative_to(store) for p in paths):
        raise ValueError("cached file resolves outside the selected repository")

def _files(reference):
    p,store=_resolve(reference)
    if not p.exists(): raise ValueError(f"model path not found: {p}")
    index=None
    if p.is_dir():
        candidates=[x for x in p.glob("*.gguf") if x.is_file() and
                    not any(v in x.name.lower() for v in ("mmproj","projector")) and
                    (not (m:=_SPLIT.fullmatch(x.name)) or int(m[2])==1)]
        index=p/"model.safetensors.index.json"
        safes=sorted(p.glob("*.safetensors"))
        if len(candidates)+(1 if safes or index.is_file() else 0)!=1:
            raise ValueError("select one model file explicitly: directory contains zero or multiple GGUF/SafeTensors variants")
        p=candidates[0] if candidates else (index if index.is_file() else safes[0])
        if not candidates and not index.is_file() and len(safes)!=1: raise ValueError("multi-file SafeTensors requires an explicit shard index")
        index=None
    if not p.is_file(): raise ValueError("model must be a regular file")
    weight_map=None
    if p.suffix.lower()==".gguf":
        m=_SPLIT.fullmatch(p.name)
        if m:
            prefix,n,count=m.groups()
            if not 1<=int(n)<=int(count)<=2048: raise ValueError("invalid GGUF shard numbering")
            files=[p.with_name(f"{prefix}-{k:05d}-of-{count}{p.suffix}") for k in range(1,int(count)+1)]
        else: files=[p]
        fmt="gguf"
    elif p.name.endswith(".safetensors.index.json") or p.suffix.lower()==".safetensors":
        fmt="safetensors"
        if p.name.endswith(".index.json"): index=p
        else:
            default=p.parent/"model.safetensors.index.json"
            if default.is_file(): index=default
        if index:
            _relcheck([index],store)
            weight_map=_json(index,32<<20).get("weight_map")
            if not isinstance(weight_map,dict) or not 1<=len(weight_map)<=_MAX_TOTAL_TENSORS: raise ValueError("invalid SafeTensors weight_map")
            names=set()
            for k,v in weight_map.items():
                if not k or not _safe_component(v) or not v.endswith(".safetensors"): raise ValueError("invalid logical tensor or shard name in index")
                names.add(v)
            if len(names)>2048: raise ValueError("too many SafeTensors shards")
            if p!=index and p.name not in names: raise ValueError(f"{p.name} is not referenced by {index.name}")
            files=[index.parent/name for name in sorted(names)]
        else:
            if re.search(r"-\d+-of-\d+\.safetensors$",p.name): raise ValueError("cannot validate split SafeTensors without its index")
            files=[p]
    else: raise ValueError("select a GGUF, .safetensors, shard index or model directory")
    _relcheck(files,store)
    for f in files:
        if not f.is_file(): raise ValueError(f"model shard missing: {f.name}")
    return files, fmt, index, weight_map, store

def _gguf(path):
    counts,extent,physical=Counter(),[],Counter()
    meta={}; keys=set(); names=set(); experts=0; unknown=set()
    with path.open("rb") as f:
        size=os.fstat(f.fileno()).st_size
        r=_Reader(f,size)
        if r.take(4)!=b"GGUF" or r.u32()!=3: raise ValueError(f"{path.name}: need little-endian GGUF v3")
        nt,nm=r.u64(),r.u64()
        if nt>MAX_TENSORS or nm>MAX_METADATA_KEYS: raise ValueError("GGUF directory limit exceeded")
        for _ in range(nm):
            key=r.string(capture=True); kind=r.u32()
            if not key or len(key)>256 or key in keys: raise ValueError("duplicate or invalid GGUF metadata key")
            keys.add(key)
            want=(key.startswith("split.") or key in {"general.architecture","general.name","general.alignment","general.file_type","tokenizer.ggml.model","tokenizer.ggml.pre"} or key.partition(".")[2] in _SHAPE)
            if want and kind in _FMT:
                form="<"+_FMT[kind]; value=struct.unpack(form,r.take(struct.calcsize(form)))[0]
            else: value=r.value(kind,capture=want and kind==8)
            if want: meta[key]=value
        alignment=meta.get("general.alignment",32)
        if type(alignment)!=int or not 1<=alignment<=4096 or alignment&(alignment-1): raise ValueError("invalid GGUF alignment")
        for _ in range(nt):
            n=r.string(capture=True); rank=r.u32()
            if not n or len(n)>1024 or n in names or not 1<=rank<=8: raise ValueError("invalid/duplicate GGUF tensor name or rank")
            names.add(n); dims=[r.u64() for _ in range(rank)]
            if not all(0<d<=2**31 for d in dims) or math.prod(dims)>=2**63: raise ValueError("invalid GGUF dimensions")
            typ=r.u32(); offset=r.u64(); t=_TYPES.get(typ,f"TYPE_{typ}"); counts[t]+=1
            g=_GEOM.get(t); nb=None
            if g:
                if dims[0]%g[0]: raise ValueError(f"{n}: invalid {t} row geometry")
                nb=math.prod(dims)//g[0]*g[1]; physical[t]+=nb
                if "_exps." in n or ".experts." in n: experts+=nb
            else: unknown.add(t)
            if offset%alignment: raise ValueError(f"{n}: misaligned payload")
            extent.append((offset,nb))
        base=(r.used+alignment-1)//alignment*alignment
        extent.sort(key=lambda t:t[0])
        for i,(start,length) in enumerate(extent):
            end=extent[i+1][0] if i+1<len(extent) else size-base
            if end<=start or (length is not None and end-start<length): raise ValueError(f"{path.name}: invalid, overlapping or truncated payload")
    return meta,names,counts,physical,experts,unknown

def _safe(path):
    counts=Counter(); physical=Counter(); ranges=[]
    with path.open("rb") as f:
        size=os.fstat(f.fileno()).st_size
        raw=f.read(8)
        if len(raw)!=8: raise ValueError("truncated SafeTensors size field")
        n=int.from_bytes(raw,"little")
        if not 2<=n<=min(size-8,32<<20): raise ValueError("SafeTensors header invalid or exceeds 32 MiB")
        data=f.read(n)
        if not data.startswith(b"{"): raise ValueError("SafeTensors header must start with an object")
        obj=json.loads(data.decode("utf-8"),object_pairs_hook=_unique)
    metadata=obj.pop("__metadata__",{})
    if not isinstance(metadata,dict) or not all(isinstance(s,str) for s in metadata.values()): raise ValueError("invalid SafeTensors __metadata__")
    if len(obj)>MAX_TENSORS: raise ValueError("too many tensors in shard")
    for name,e in obj.items():
        if not name or not isinstance(e,dict): raise ValueError("invalid SafeTensors entry")
        typ=e.get("dtype"); shape=e.get("shape"); rng=e.get("data_offsets")
        if not isinstance(typ,str) or typ not in _BITS: raise ValueError(f"unrecognized SafeTensors dtype: {typ!r}")
        if not isinstance(shape,list) or len(shape)>32 or not all(type(d)==int and 0<=d<=2**63-1 for d in shape): raise ValueError("invalid SafeTensors shape")
        if not isinstance(rng,list) or len(rng)!=2 or not all(type(i)==int and 0<=i<=size-8-n for i in rng): raise ValueError("bad SafeTensors offsets")
        a,b=rng
        if (b-a)*8 != math.prod(shape)*_BITS[typ]: raise ValueError(f"tensor payload size differs from dtype and shape: {name[:120]}")
        counts[typ]+=1; physical[typ]+=b-a; ranges.append((a,b))
    pos=0
    for a,b in sorted(ranges):
        if a!=pos: raise ValueError("SafeTensors payload overlaps or contains unreferenced bytes")
        pos=b
    if pos!=size-8-n: raise ValueError("SafeTensors payload has a hole or trailing data")
    return {},set(obj),counts,physical,0,set()

def _stat(p):
    s=p.stat()
    if not stat.S_ISREG(s.st_mode): raise ValueError(f"not a regular file: {p}")
    return [str(p),str(p.resolve()),s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_dev,s.st_ino]

def _hash(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2<<20),b""): h.update(chunk)
    return h.hexdigest()

def _inventory(p,store):
    # Sidecars are hints, not permission to load remote code, select an
    # unrelated projector or silently replace a model's embedded tokenizer.
    dirs=[p.parent/"tokenizer",p.parent]
    related=[p.parent/"config.json",p.parent/"tokenizer_config.json",p.parent/"tokenizer.json",
             p.parent/"tokenizer.model",p.parent/"SHA256SUMS"]
    for d in dirs:
        related += [d/k for k in ("vocab.json","tokenizer.json","token_type.json","merges.txt","merges.json","chat_template.jinja")]
    projects=sorted(x for x in p.parent.glob("*.gguf") if
                    any(v in x.name.lower() for v in ("mmproj","projector")) and x.is_file())
    related=sorted({x for x in related+projects if x.is_file()})
    _relcheck(related,store)
    complete=[]
    for d in dirs:
        if all((d/k).is_file() for k in ("vocab.json","tokenizer.json","token_type.json","chat_template.jinja")) and any(
                (d/k).is_file() for k in ("merges.txt","merges.json")):
            complete.append(str(d))
    return related,complete,[str(x) for x in projects]

def _native(fmt,arch,sc):
    from serve.models import BACKENDS
    if fmt=="safetensors":
        return "explicit-conversion-candidate" if sc in SUPPORTED else "inspection-only"
    if arch in BACKENDS:
        return "registered-native-candidate"
    from hyper_dense_client import CANDIDATE_ARCHES
    if arch in CANDIDATE_ARCHES: return "native-dense-text-candidate"
    return "inspection-only"

def _sums(files,store):
    manifest=files[0].parent/"SHA256SUMS"
    expected={}
    if manifest.is_file():
        _relcheck([manifest],store)
        if manifest.stat().st_size>8<<20: raise ValueError("SHA256SUMS is too large")
        selected={f.name for f in files}
        for line in manifest.read_text(encoding="utf-8-sig").splitlines():
            if not line or line.startswith("#"): continue
            m=re.fullmatch(r"([a-fA-F0-9]{64}) [ *](.+)",line)
            if not m: raise ValueError("malformed SHA256SUMS entry")
            name=m[2].removeprefix("./")
            if name in selected:
                if name in expected: raise ValueError("duplicate SHA256SUMS entry")
                expected[name]=m[1].lower()
        if set(expected)!=selected: raise ValueError("SHA256SUMS does not cover every selected shard")
    observed={}
    # One streaming reader: avoid worker_count * full-weight bandwidth / IO pressure.
    for f in files:
        observed[f.name]=_hash(f)
        if expected and expected[f.name]!=observed[f.name]: raise ValueError(f"{f.name}: SHA-256 differs from local manifest")
    return {"sha256":observed,"verified_against":"sibling SHA256SUMS (not authenticated)" if expected else None}

def inspect_model(reference, *, cache_dir=None, verify=False):
    """JSON inventory of one exact GGUF/SafeTensors model or cached hf:// ref.

    verify=True re-reads all selected weights and compares SHA256SUMS if
    provided. Without a trusted manifest computing a digest is not provenance.
    """
    files,fmt,index,weight_map,store=_files(reference)
    path=files[0]; related,tokenizers,projectors=_inventory(path,store)
    inputs=list(dict.fromkeys([*files,*([index] if index else []),*related]))
    stats=[_stat(f) for f in inputs]
    identity=hashlib.sha256(json.dumps([_SCHEMA,stats],ensure_ascii=True,separators=(",",":")).encode()).hexdigest()
    cached=None
    if cache_dir is not None:
        slot=hashlib.sha256(os.fsencode(str(path))).hexdigest()
        cached=Path(cache_dir)/"model-headers-v1"/(slot+".json")
        if not verify and cached.is_file():
            try:
                entry=_json(cached,4<<20)
                report=entry["report"]
                if entry["identity"]==identity and isinstance(report,dict) and report["identity"]==identity:
                    # Fresh paths, status and byte accounting below. Never dispatch
                    # an executable or a model filename pulled from a cache file.
                    report.update(path=str(path),shards=[str(f) for f in files],format=fmt,
                                  native_status=_native(fmt,report["architecture"],report.get("hf_class")),
                                  tokenizer_dir=None, tokenizer_candidates=tokenizers,projectors=projectors,
                                  cache_hit=True)
                    return report
            except (ValueError,TypeError,KeyError,OSError): pass
    meta={}; names=set(); counts=Counter(); physical=Counter(); unknown=set(); experts=0
    total_expected=None
    def merge(i,record):
        nonlocal meta,experts,total_expected
        sm,sn,sc,sp,se,su=record
        if fmt=="gguf":
            if i==0: meta=sm
            if len(files)>1 or sm.get("split.count",1)!=1:
                if sm.get("split.no")!=i or sm.get("split.count")!=len(files): raise ValueError(f"{files[i].name}: split sequence mismatch")
                expected=sm.get("split.tensors.count")
                if expected is not None and (type(expected)!=int or not 1<=expected<=_MAX_TOTAL_TENSORS):
                    raise ValueError("invalid split.tensors.count")
                if i==0: total_expected=expected
                elif expected!=total_expected: raise ValueError("shards disagree about split.tensors.count")
            for key in ("general.architecture","general.name","general.file_type"):
                if key in sm and key in meta and sm[key]!=meta[key]: raise ValueError(f"GGUF shard metadata mismatch: {key}")
        if sn & names: raise ValueError("tensor name repeated across shards")
        if len(sn)+len(names)>_MAX_TOTAL_TENSORS: raise ValueError("model exceeds bounded tensor directory limit")
        if weight_map and any(weight_map.get(k)!=files[i].name for k in sn): raise ValueError("shard tensor differs from the SafeTensors index")
        names.update(sn); counts.update(sc); physical.update(sp); unknown.update(su); experts+=se
    parse=_gguf if fmt=="gguf" else _safe
    if len(files)==1: merge(0,parse(path))
    else:
        with ThreadPoolExecutor(max_workers=2,thread_name_prefix="hs-header") as pool:
            for i in range(0,len(files),2):
                for j,record in enumerate(pool.map(parse,files[i:i+2]),start=i): merge(j,record)
    if not names or (total_expected is not None and len(names)!=total_expected): raise ValueError("empty or incomplete tensor directory")
    if weight_map and len(names)!=len(weight_map): raise ValueError("SafeTensors index references absent tensors")
    sc=None; shape={}; qcfg=None; tok_model=meta.get("tokenizer.ggml.model")
    if fmt=="gguf":
        arch=meta.get("general.architecture")
        if not isinstance(arch,str) or not arch: raise ValueError("GGUF first shard lacks a valid general.architecture")
        for field in _SHAPE:
            val=meta.get(f"{arch}.{field}")
            if type(val)==int and val>0: shape[field.removeprefix("attention.")]=val
    else:
        cfgfile=path.parent/"config.json"
        cfg=_json(cfgfile,8<<20) if cfgfile.is_file() else {}
        cand=cfg.get("architectures"); sc=cand[0] if isinstance(cand,list) and len(cand)==1 and isinstance(cand[0],str) else None
        cfg=cfg.get("text_config") if isinstance(cfg.get("text_config"),dict) else cfg
        arch=SUPPORTED[sc][0] if sc in SUPPORTED else cfg.get("model_type")
        if not isinstance(arch,str): arch="unknown"
        qcfg=cfg.get("quantization_config")
        qcfg=qcfg.get("quant_method") if isinstance(qcfg,dict) else None
        for target,source in (("block_count","num_hidden_layers"),("embedding_length","hidden_size"),("head_count","num_attention_heads"),
                              ("head_count_kv","num_key_value_heads"),("context_length","max_position_embeddings"),("expert_count","num_local_experts"),
                              ("expert_used_count","num_experts_per_tok")):
            v=cfg.get(source)
            if type(v)==int and v>0: shape[target]=v
    # A dtype reported by header is *not* a native-kernel support claim.
    quant=max(physical,key=physical.get) if physical else "unknown"
    if len(physical)>1: quant+=" (mixed)"
    report=dict(path=str(path),shards=[str(p) for p in files],format=fmt,architecture=arch,
                hf_class=sc, quantization=quant,declared_quant_method=qcfg if isinstance(qcfg,str) else None,
                tensor_types=dict(sorted(counts.items())),tensor_payload_bytes_by_type=dict(physical),
                weight_bytes=sum(s[2] for s in stats[:len(files)]),known_payload_bytes=sum(physical.values()),
                expert_bytes=experts if fmt=="gguf" and not unknown else None,shape=shape,
                context_length=shape.get("context_length"),tensor_count=len(names),file_type=meta.get("general.file_type"),
                tokenizer_model=tok_model if isinstance(tok_model,str) else None,
                # Arbitrary siblings are never paired automatically. Installed explicit
                # configs keep their own tokenizer. Raw GGUF extracts embedded tokens.
                tokenizer_dir=None,tokenizer_candidates=tokenizers,projectors=projectors,
                external_tokenizer_files=[str(x) for x in related if x.name in ("tokenizer.json","tokenizer.model","tokenizer_config.json")],
                native_status=_native(fmt,arch,sc),unknown_extent_types=sorted(unknown),
                integrity="checked structural ranges"+("; unknown encodings have offsets only" if unknown else ""),
                identity=identity,cache_hit=False)
    if verify: report.update(_sums(files,store))
    if [_stat(f) for f in inputs]!=stats: raise ValueError("model or sidecars changed while reading; retry")
    if cached and not verify:
        temp=None
        try:
            cached.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=cached.parent,delete=False) as out:
                temp=Path(out.name); json.dump({"identity":identity,"report":report},out,ensure_ascii=True,allow_nan=False)
            os.replace(temp,cached); temp=None
        except (ValueError,OSError): pass # cache optional on read-only/full drives
        finally:
            if temp: temp.unlink(missing_ok=True)
    return report

def resolve_gguf(reference, *, cache_dir=None):
    info=inspect_model(reference,cache_dir=cache_dir)
    if info["format"]!="gguf":
        raise ValueError(f"SafeTensors is not a native execution format ({info['native_status']}); use explicit import-hf on a supported HF directory or supply GGUF")
    if info["native_status"]=="inspection-only":
        raise ValueError(f"no registered native execution path for {info['architecture']!r}; weights were not converted or loaded")
    return Path(info["path"]),info

def fetch_model(reference, download=False):
    """Plan a public Hub GGUF at an immutable revision. Never trust remote code.

    Only this explicit command uses the network. A plan contacts huggingface.co
    for metadata; --download transfers just the enumerated weight shards. It
    never fetches a whole repo, Python, pickle, adapters or projectors.
    """
    import shutil
    value=os.fspath(reference)
    valid=r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}"
    m=re.fullmatch(rf"hf://({valid})/({valid})(?:@({valid}))?/(.+)",value)
    if not m or not m[4].lower().endswith(".gguf"):
        raise ValueError("fetch needs one exact public GGUF: hf://ORG/REPO[@revision]/filename.gguf")
    org,repo,rev,rel=m.groups(); rev=rev or "main"
    if "--" in org or "--" in repo or not all(_safe_component(x) for x in (org,repo,rev,*rel.split("/"))):
        raise ValueError("invalid Hub repository or filename")
    from urllib import request, parse
    from urllib.error import URLError, HTTPError
    import http.client
    if os.environ.get("HF_HUB_OFFLINE","").lower() in {"1","true","yes","on"}:
        raise ValueError("HF_HUB_OFFLINE is enabled; select a cached model with info/run")
    endpoint="https://huggingface.co"; repo_id=f"{org}/{repo}"
    class PublicRedirect(request.HTTPRedirectHandler):
        def redirect_request(self,req,fp,code,msg,headers,newurl):
            url=parse.urlsplit(newurl); host=(url.hostname or "").lower()
            if (url.scheme!="https" or url.username or url.password or url.port not in (443,None) or not
                    (host=="huggingface.co" or host.endswith(".huggingface.co") or host=="hf.co" or host.endswith(".hf.co"))):
                raise ValueError("Hub redirected outside approved public HTTPS storage; nothing forwarded")
            return super().redirect_request(req,fp,code,msg,headers,newurl)
    # No auth handlers, .netrc, HF_TOKEN, browser cookies, custom endpoints or
    # credential-bearing proxy environment. The Hub may issue signed CDN URLs;
    # neither URLs nor their query strings are displayed or stored.
    opener=request.build_opener(request.ProxyHandler({}),PublicRedirect())
    def get(url):
        return opener.open(request.Request(url,headers={"User-Agent":"HyperStrata/model-fetch",
                    "Accept-Encoding":"identity"}),timeout=45)
    try:
        with get(f"{endpoint}/api/models/{repo_id}/revision/{parse.quote(rev,safe='')}?blobs=true") as response:
            data=response.read((16<<20)+1)
            if len(data)>16<<20: raise ValueError("Hub metadata exceeds 16 MiB")
        info=json.loads(data,object_pairs_hook=_unique)
        if not isinstance(info,dict): raise ValueError("malformed Hub response")
        commit=info.get("sha")
    except (OSError,URLError,http.client.HTTPException) as e:
        status=getattr(e,"code",None)
        raise ValueError(f"public Hub metadata unavailable ({status or type(e).__name__}); check repo, revision and network") from None
    if not isinstance(commit,str) or not re.fullmatch(r"[a-f0-9]{40}",commit): raise ValueError("Hub did not return an immutable revision")
    d,_,name=rel.rpartition("/")
    names=[name]
    split=_SPLIT.fullmatch(name)
    if split:
        prefix,num,count=split.groups()
        if not 1<=int(num)<=int(count)<=2048: raise ValueError("invalid split definition")
        names=[f"{prefix}-{i:05d}-of-{count}{Path(name).suffix}" for i in range(1,int(count)+1)]
    wanted=[d+"/"+n if d else n for n in names]
    siblings=info.get("siblings")
    if not isinstance(siblings,list): raise ValueError("Hub did not return a file inventory")
    items={v["rfilename"]:v for v in siblings if isinstance(v,dict) and isinstance(v.get("rfilename"),str)}
    sizes={}; identities={}
    for n in wanted:
        it=items.get(n,{})
        size=it.get("size"); lfs=it.get("lfs")
        if type(size)!=int or not 1<=size<=2**44: raise ValueError(f"Hub revision lacks a usable size for {n}")
        if isinstance(lfs,dict) and isinstance(lfs.get("sha256"),str) and re.fullmatch(r"[a-f0-9]{64}",lfs["sha256"]):
            identities[n]=("sha256",lfs["sha256"])
        elif not lfs and isinstance(it.get("blobId"),str) and re.fullmatch(r"[a-f0-9]{40}",it["blobId"]):
            identities[n]=("git-blob",it["blobId"])
        else: raise ValueError(f"missing content identity for pinned shard {n}")
        sizes[n]=size
    ref=f"hf://{repo_id}@{commit}/{wanted[0]}"
    default_cache=Path(os.environ.get("XDG_CACHE_HOME",str(Path.home()/".cache")))/"huggingface"
    home=Path(os.environ.get("HF_HOME",str(default_cache))).expanduser()
    cache=Path(os.environ.get("HF_HUB_CACHE",os.environ.get("HUGGINGFACE_HUB_CACHE",str(home/"hub")))).expanduser().resolve()
    store=(cache/("models--"+org+"--"+repo)).resolve()
    if store.parent!=cache: raise ValueError("invalid HF repository cache location")
    dest=store/"snapshots"/commit
    missing=0
    for n in wanted:
        p=dest/n
        if not p.resolve().is_relative_to(store): raise ValueError("cache entry resolves outside selected repository")
        if not p.is_file() or p.stat().st_size!=sizes[n]: missing+=sizes[n]
    out={"pinned":ref,"commit":commit,"shards":wanted,"bytes":sum(sizes.values()),"uncached_snapshot_bytes":missing,
         "download_requested":bool(download),"data_only":True,"public_only":True}
    if not download: return out
    cache.mkdir(parents=True,exist_ok=True)
    if missing and shutil.disk_usage(cache).free<missing+128*1024**2:
        raise ValueError(f"not enough free space in {cache}: allow {missing} bytes plus 128 MiB (conservative snapshot bound)")
    for n in wanted:
        local=dest/n
        def content_hash():
            if identities[n][0]=="sha256": return hashlib.sha256()
            # Git object ID for non-LFS content, not a publisher signature.
            return hashlib.sha1(b"blob "+str(sizes[n]).encode("ascii")+bytes(1),usedforsecurity=False)
        def matches():
            if not local.is_file() or not local.resolve().is_relative_to(store) or local.stat().st_size!=sizes[n]: return False
            h=content_hash()
            with local.open("rb") as src:
                for chunk in iter(lambda:src.read(2<<20),b""): h.update(chunk)
            return h.hexdigest()==identities[n][1]
        if local.exists() or local.is_symlink():
            if not matches(): raise ValueError(f"existing cache entry differs from pinned shard {n}; not overwriting")
            continue
        if local.parent.resolve()!=local.parent or store!=cache/("models--"+org+"--"+repo):
            raise ValueError("refusing to write through redirected snapshot directories")
        local.parent.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(local.parent).free<sizes[n]+128*1024**2: raise ValueError("insufficient free disk space for the next shard")
        temp=None
        try:
            with tempfile.NamedTemporaryFile(prefix=".hyper-fetch-",suffix=".part",dir=local.parent,delete=False) as dst:
                temp=Path(dst.name); h=content_hash(); left=sizes[n]
                with get(f"{endpoint}/{repo_id}/resolve/{commit}/{parse.quote(n,safe='/')}") as src:
                    while left:
                        chunk=src.read(min(left,2<<20))
                        if not chunk: raise ValueError(f"transfer truncated: {n}")
                        dst.write(chunk);h.update(chunk);left-=len(chunk)
                    if src.read(1): raise ValueError(f"transfer exceeds declared size: {n}")
                dst.flush();os.fsync(dst.fileno())
            if h.hexdigest()!=identities[n][1]: raise ValueError(f"Hub content identity mismatch: {n}")
            # Never replace an unrelated file. rename on Windows and link on
            # POSIX both provide a no-clobber publication primitive here.
            try:
                if os.name=="nt": os.rename(temp,local);temp=None
                else: os.link(temp,local)
            except FileExistsError:
                if not matches(): raise ValueError(f"another writer published different bytes for {n}") from None
        except (URLError,HTTPError,http.client.HTTPException) as e:
            raise ValueError(f"download failed for pinned shard {n} ({getattr(e,'code',None) or type(e).__name__}); retry the printed commit") from None
        finally:
            if temp is not None: temp.unlink(missing_ok=True)
    out["model"]=inspect_model(ref)
    return out
