"""Experimental native CPU plain-text completion; no cloud/provider, no GPU fallback.
Model-specific vocabulary/merges are read from the same GGUF as the mapped weights.
"""
from __future__ import annotations
import codecs
import heapq
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import queue
import sys


# Candidate dispatch set. The native worker requires exact graph modifiers and tensor shapes.
CANDIDATE_ARCHES=frozenset({"llama","qwen2","qwen3","qwen3moe","gemma","phi3"})

class _Spm:
    """Classic GGUF Llama SPM: greedy scored adjacent merges, leftmost ties, byte fallback."""
    def __init__(self, meta, tokens, types):
        self.tokens, self.types = tokens, types
        self.ids = {s: i for i, s in enumerate(tokens)}
        self.scores = meta.get("tokenizer.ggml.scores", [])
        if (len(self.ids) != len(tokens) or len(self.scores) != len(tokens) or len(types) != len(tokens)
                or not all(isinstance(s, (int,float)) and math.isfinite(s) for s in self.scores)):
            raise ValueError("unusable SPM scores, vocabulary or token types")
        self.add_prefix = bool(meta.get("tokenizer.ggml.add_space_prefix", True))
        if meta.get("tokenizer.ggml.precompiled_charsmap") or meta.get("tokenizer.ggml.remove_extra_whitespaces"):
            raise ValueError("nonstandard SPM normalization is not supported")
        # No implicit special/control token parsing in a raw completion. User-defined tokens
        # require a separate longest-match pass, so do not feed such text to the ordinary merger.
        self.user_tokens = [t for t, ty in zip(tokens, types) if ty == 4 and t]

    def encode(self, text):
        if not text:
            return []
        if any(s in text for s in self.user_tokens):
            raise ValueError("literal user-defined SPM special tokens require an external tokenizer")
        seq = list(((" " if self.add_prefix else "") + text).replace(" ", "▁"))
        n = len(seq)
        prev = list(range(-1,n-1)); nxt = list(range(1,n)) + [-1]
        q = []
        def offer(i):
            if i < 0 or nxt[i] < 0:
                return
            j = nxt[i]; v = seq[i]+seq[j]; idx = self.ids.get(v)
            if idx is not None and self.types[idx] == 1:
                heapq.heappush(q,(-self.scores[idx],i,j,v))
        for i in range(n-1):
            offer(i)
        while q:
            _, i, j, v = heapq.heappop(q)
            if not seq[i] or not seq[j] or nxt[i] != j or seq[i]+seq[j] != v:
                continue
            seq[i], seq[j], nxt[i] = v, "", nxt[j]
            if nxt[i] >= 0:
                prev[nxt[i]] = i
            offer(prev[i]); offer(i)
        result = []
        for s in filter(None,seq):
            idx=self.ids.get(s)
            if idx is not None and self.types[idx] == 1:
                result.append(idx)
            else:
                for b in s.encode("utf-8"):
                    idx=self.ids.get(f"<0x{b:02X}>")
                    if idx is None or self.types[idx] != 6:
                        raise ValueError("missing SPM byte fallback")
                    result.append(idx)
        return result

    def token_bytes(self, i):
        if self.types[i] == 6:
            s=self.tokens[i]
            if not re.fullmatch(r"<0x[0-9A-Fa-f]{2}>",s):
                raise ValueError("invalid byte token")
            return bytes([int(s[3:5],16)])
        if self.types[i] in (3,5):
            return b""
        return self.tokens[i].replace("▁"," ").encode()


def _tokenizer(meta, tokenizer_path):
    toks=meta.get("tokenizer.ggml.tokens"); types=meta.get("tokenizer.ggml.token_type", [])
    if not isinstance(toks,list) or not toks or not all(isinstance(t,str) for t in toks):
        raise ValueError("GGUF has no usable vocabulary")
    kind=meta.get("tokenizer.ggml.model")
    pre=meta.get("tokenizer.ggml.pre")
    if tokenizer_path is not None:
        from tokenizers import Tokenizer as HF
        p=Path(tokenizer_path)
        h=HF.from_file(str(p/"tokenizer.json" if p.is_dir() else p))
        # Tokenizers 1.x separates editable configuration from encoding.
        compiled=hasattr(h,"compile")
        if compiled:
            h=h.compile()
        else:
            h.no_truncation()
            h.no_padding()
        # Verify ALL IDs, including added tokens. Never use an unrelated tokenizer by filename.
        if len(toks)!=h.get_vocab_size(with_added_tokens=True) or any(t!=h.id_to_token(i) for i,t in enumerate(toks)):
            raise ValueError("external tokenizer vocabulary/IDs disagree with the GGUF")
        encode=(lambda s:h.encode(s,add_special_tokens=False,padding=None,truncation=None).ids) if compiled else (
            lambda s:h.encode(s,add_special_tokens=False).ids)
        return encode, None, h.decode
    if kind=="llama":
        inst=_Spm(meta,toks,types)
    elif kind=="gpt2" and pre in ("qwen2","llama-bpe","llama-v3","llama3","tekken","tekken-num3"):
        try:
            from .tools.strata_tokenizer import Tokenizer
        except ImportError:
            from tools.strata_tokenizer import Tokenizer
        inst=Tokenizer(toks,meta["tokenizer.ggml.merges"],types or None,
                       pre="lfm2" if pre in ("llama-bpe","llama-v3","llama3") else pre)
    else:
        raise ValueError(f"GGUF tokenizer {kind}/{pre} unsupported; provide a matching external tokenizer.json")
    return inst.encode, inst.token_bytes, None


def dense_executable():
    root=Path(__file__).resolve().parents[1]
    name="hyperstrata-dense"+(".exe" if os.name=="nt" else "")
    exe=root/"terminal"/"engine-dense"/name
    if not exe.is_file():
        raise ValueError(f"Native CPU worker is not installed: {exe}")
    def sha(p):
        with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
    receipt=exe.parent/"BUILD.json"
    try:
        r=json.loads(receipt.read_text("utf-8-sig"))
        if (not isinstance(r,dict) or r.get("version")!=(root/"HYPERSTRATA_VERSION").read_text("ascii").strip()
            or r.get("source_manifest_sha256")!=sha(root/"HYPERSTRATA_SOURCE_SHA256.txt") or r.get("sha256")!=sha(exe)):
            raise ValueError("version, source manifest or executable bytes differ")
    except (OSError,ValueError) as e:
        raise ValueError(f"Stale/incomplete native CPU worker: {receipt}. Reinstall the matching release.") from e
    return exe


def generate_dense(model, prompt, context=None, max_tokens=64, tokenizer_path=None, threads=None, cancel=None):
    """Emit real greedy committed text; child lifetime is bound to this call, including Ctrl+C."""
    p=Path(os.path.abspath(os.fspath(model)))
    if not p.is_file():raise FileNotFoundError(p)
    split=re.match(r"^(.*)-\d{5}-of-(\d{5})\.gguf$", p.name, re.I)
    if split:p=p.with_name(f"{split[1]}-00001-of-{split[2]}.gguf")
    exe=dense_executable()
    try:
        from .tools.gguf_reader import GGUFFile
    except ImportError:
        from tools.gguf_reader import GGUFFile
    meta=GGUFFile(p).metadata
    encode,piece,external_decode=_tokenizer(meta,tokenizer_path)
    if not isinstance(prompt,str): raise ValueError("plain text prompt required")
    ids=list(encode(prompt)); nv=len(meta["tokenizer.ggml.tokens"])
    def special(k):
        n=meta.get("tokenizer.ggml."+k)
        if type(n) is not int or not 0<=n<nv:
            raise ValueError("invalid or absent special token: "+k)
        return n
    if meta.get("tokenizer.ggml.add_bos_token",meta.get("tokenizer.ggml.model")=="llama" or meta.get("tokenizer.ggml.pre") in ("llama-bpe","llama-v3","llama3","tekken","tekken-num3")):
        ids.insert(0,special("bos_token_id"))
    if meta.get("tokenizer.ggml.add_eos_token",False):
        ids.append(special("eos_token_id"))
    stops=sorted({special(k) for k in ("eos_token_id","eot_token_id","eom_token_id") if "tokenizer.ggml."+k in meta and meta["tokenizer.ggml."+k] != 0xffffffff})
    if not ids:raise ValueError("empty prompt without BOS")
    if context is None: context=len(ids)+int(max_tokens)-1
    if not 1<=int(max_tokens)<=1<<20 or not len(ids)+int(max_tokens)-1<=int(context)<=1<<20:
        raise ValueError("context is smaller than prompt and requested completion, or exceeds compatibility limit")
    threads=min(8,os.cpu_count() or 1) if threads is None else int(threads)
    if not 1<=threads<=128:raise ValueError("threads must be 1..128")
    cmd=[str(exe),str(p),"--context",str(context),"--tokens",str(max_tokens),"--threads",str(threads)]
    for i in stops:cmd+=["--eos",str(i)]
    dec=codecs.getincrementaldecoder("utf-8")(errors="replace")
    emitted=[]
    committed=0
    if cancel is not None and cancel.is_set():
        return
    with subprocess.Popen(cmd, stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        # Keep the caller cancellable while prefill produces no token IDs yet.
        transfer=queue.Queue()
        def read_output():
            try:
                for line in proc.stdout:
                    transfer.put(line)
            finally:
                transfer.put(None)
        def write_prompt():
            try:
                proc.stdin.write((" ".join(map(str,ids))+"\n").encode("ascii"))
            except (BrokenPipeError, OSError):
                pass  # The worker may reject its arguments before reading any input.
            finally:
                try:proc.stdin.close()
                except OSError:pass
        reader=threading.Thread(target=read_output,name="hyper-dense-output",daemon=True)
        writer=threading.Thread(target=write_prompt,name="hyper-dense-input",daemon=True)
        try:
            reader.start()
            writer.start()
            while True:
                if cancel is not None and cancel.is_set():
                    return
                try:line=transfer.get(timeout=.1)
                except queue.Empty:continue
                if line is None:break
                token=int(line)
                if not 0<=token<nv:raise ValueError("worker emitted invalid ID")
                committed+=1
                if piece:
                    chunk=dec.decode(piece(token))
                    if chunk:yield chunk
                else:emitted.append(token)
            if proc.wait()!=0:
                raise RuntimeError("native CPU worker refused the model/request; see its diagnostic")
            tail=dec.decode(b"",final=True) if piece else external_decode(emitted,skip_special_tokens=True)
            if tail:yield tail
            return {"prompt_tokens":len(ids),"completion_tokens":committed,
                    "finish_reason":"length" if committed==int(max_tokens) else "stop"}
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            if writer.ident is not None:writer.join()
            if reader.ident is not None:reader.join()


def run_dense(model, prompt=None, context=None, max_tokens=64, tokenizer_path=None, threads=None):
    if prompt is None:prompt=input("Prompt: ")
    print("HyperStrata: native CPU reference, plain-text greedy completion",file=sys.stderr)
    for chunk in generate_dense(model,prompt,context,max_tokens,tokenizer_path,threads):
        print(chunk,end="",flush=True)
    print()
    return 0
