"""Measured native NemoChonk GEN matrix. No downloads, tuning on startup, or unowned services."""
from __future__ import annotations
import argparse, array, csv, hashlib, json, math, os, queue, random, re, shutil, socket, statistics, subprocess, sys, tempfile, threading, time
from pathlib import Path
from contextlib import ExitStack, contextmanager
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'terminal'),str(ROOT/'terminal/tools'),str(ROOT/'tools/bench')]
import nemo_decode_ab as ab
import hyper_hardware as hat
import matrix_placement

SCHEMA="hyperstrata.native-matrix.v1"
PP=(512,2048,8192,32768)
TG=(256,1024,2048)
INFO={'context','prompt_batch','expert_slots','experts','expert_cache_mib','reserve_mib','vram_used_mib','vram_free_mib','pool_workers','batch_slots','stage_fit','moe_agg','bin_tok','target_argmax_requested','target_argmax_supported','placement_fnv','placement_ready','placement_pending','hyper_perf_schema','perf400_abi'}
# Stable redacted diagnostic classes. Native stderr may include paths, model
# inputs or credentials; never serialize it or an arbitrary exception string.
FAILURE_PATTERNS=(
    (r'HSD8: needs --hyper-hsd-batched', 'hsd8_cli_admission', 'HSD8 native CLI admission rejected the requested window/draft/layout'),
    (r'HSD8: actual model/scratch/tape geometry', 'hsd8_geometry', 'HSD8 model/scratch/tape geometry did not admit eight-row verification'),
    (r'HSD8:.*(?:reservation|reserve|allocat|pool)', 'hsd8_memory', 'HSD8 native reservation or memory admission rejected'),
    (r'HSD8:.*(?:failed|cannot|unsupported|requires|reject)', 'hsd8_rejected', 'HSD8 native admission or setup rejected'),
    (r'CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation|out of memory', 'native_oom', 'Native memory allocation failed'),
    (r'cudaErrorIllegalAddress|CUDA_ERROR_ILLEGAL_ADDRESS|illegal memory access', 'cuda_illegal_address', 'Native CUDA illegal address reported'),
    (r'cudaErrorLaunchFailure|CUDA_ERROR_LAUNCH_FAILED|unspecified launch failure', 'cuda_launch_failed', 'Native CUDA launch failure reported'),
    (r'cudaErrorNoKernelImageForDevice|CUDA_ERROR_NO_BINARY_FOR_GPU|no kernel image', 'cuda_kernel_image', 'Native CUDA kernel image unavailable'),
    (r'GGUF.*(?:failed|cannot|invalid|unsupported|error)', 'gguf_load', 'Native GGUF read/format error reported'),
    (r'(?:failed|cannot|could not).{0,80}(?:open|read).{0,80}(?:file|model|shard)', 'model_read', 'Native model or file read failed'),
    (r'owned engine response timed out|owned engine deadline exceeded', 'native_timeout', 'Owned engine response deadline exceeded'),
    (r'invalid native|inconsistent native|unrecognized/partial native|not a single native slot|missing/invalid native|invalid/duplicate native|duplicate/invalid native|native claimed length', 'invalid_native_protocol', 'Native output or timing protocol validation failed'),
    (r'Native INFO does not report|Could not verify native build identity', 'native_build_identity', 'Actual executable did not attest this product release/ABI'),
    (r'current native DONE schema', 'native_done_schema', 'Current executable omitted required native PERF counters'),
    (r'native context differs', 'context_mismatch', 'Native context differs from source config'),
    (r'native GPU PCI bus differs', 'gpu_mismatch', 'Native GPU identity differs from selected inventory'),
    (r'native engine did not finish its owned shutdown cleanly', 'native_shutdown', 'Owned native engine shutdown failed'),
    (r'native engine exited before completing response', 'native_exit', 'Native engine exited before completing the response'),
    (r'numerical probe failed; exit', 'numerical_exit', 'Separate numerical probe process exited unsuccessfully'),
)
def diagnostic_class(raw):
    for pattern,code,message in FAILURE_PATTERNS:
        if re.search(pattern,str(raw)[:4096],re.I):
            return {'code':code,'message':message}
    return None

def failure_details(err,phase,service=None):
    item={'phase':phase,'error_type':type(err).__name__}
    observed=diagnostic_class(err)
    if observed:item.update(observed)
    else:item.update(code='native_failure_unclassified',message='Native operation failed; diagnostic text unavailable or not safe to serialize')
    reported=getattr(err,'native_diagnostics',None)
    if service is not None:
        reported=list(service.errors)
    if reported:item['native_diagnostics']=list(reported)[-5:]
    rc=getattr(err,'native_returncode',None)
    if service is not None:rc=service.proc.poll()
    if type(rc) is int:item['native_returncode']=rc
    for name in ('errno','winerror'):
        value=getattr(err,name,None)
        if type(value) is int:item[name]=value
    return item

# Unconditional counters in serial prefill phase emitted by v0.1.9. A missing
# field is different from zero; do not score a stale executable or a reset
# counter as a successful no-op. Decode phase may legitimately be invalid.
REQUIRED_PREFILL_HP=('hp_v','hp_prompt_ms','hp_decode_valid','hp_pre_read_rows',
    'hp_pre_mxfp4_tile96_calls','hp_pre_nemo_basin_scratch_alloc_bytes',
    'hp_pre_nemo_tiered_residual_reads','hp_pre_nemo_host_window_reads',
    'hp_pre_nemo_partial_residual_reads','hp_pre_nemo_residual_stage_loan_bytes',
    'hp_pre_nemo_stage_loan_attempts','hp_pre_nemo_stage_loan_admitted',
    'hp_pre_nemo_stage_loan_refused_capacity','hp_pre_nemo_stage_loan_total_slots',
    'hp_pre_nemo_gdp_gateprep_calls','hp_pre_nemo_basin_qpack_calls',
    'hp_pre_nemo_basin_qpack_saved_bytes','hp_hsd_tape_rows','hp_hsd_tape_replayed_rows',
    'hp_hsd_tape_bytes','hp_hsd_dense_cap','hp_hsd_dense_run_rows','hp_hsd_dense_run_replayed_rows',
    'hp_hsd_dense_attn_rows','hp_hsd_dense_run_bytes','hp_hsd_fast_verify_picks','hp_hsd_fast_draft_picks',
    'hp_hsd_dense_attn_scratch_bytes','hp_hsd_flexible_rounds','hp_hsd_flexible_rows','hp_hsd_flexible_kept_rows','hp_hsd_wide_reprices',
    'hp_hsd_context_queries','hp_hsd_context_rounds','hp_hsd_context_offered','hp_hsd_context_accepted','hp_hsd_context_kept',
    'hp_pre_target_argmax_sharded_picks','hp_pre_hms_elastic_saved_d2h_bytes',
    'hp_pre_hms_elastic_trades','hp_pre_hms_prompt_seed_reads','hp_pre_hms_prompt_seed_completed',
    'hp_pre_hms_duplex_trades','hp_pre_hms_duplex_bytes','hp_pre_nemo_cpu_pair_routes',
    'hp_pre_nemo_group_local_groups','hp_pre_worker_hybrid_batches','hp_pre_mxfp4_half_stage_calls',
    'hp_pre_mxfp4_decode_fused_up_calls','hp_pre_nemo_basin_flash_calls',
    'hp_pre_nemo_prefill_sparse_latent_calls','hp_pre_nemo_prefill_grouped_cpu_only_layers',
    'hp_pre_nemo_prefill_scalar_host_layers','hp_pre_nemo_prefill_scalar_short_layers')
def require_done_schema(row):
    hp=row.get('hp') or {}
    missing=[k for k in REQUIRED_PREFILL_HP if k not in hp]
    if type(hp.get('hp_v')) is not int or hp['hp_v']!=1 or missing:
        raise ValueError('current native DONE schema missing required counters: '+', '.join(missing))
    invalid=[k for k in REQUIRED_PREFILL_HP if k!='hp_prompt_ms' and (type(hp.get(k)) is not int or hp[k]<0)]
    if invalid:raise ValueError('current native DONE schema malformed required counters: '+', '.join(invalid))
    if hp.get('hp_decode_valid')==1:
        missing=[k for k in ('hp_dec_target_argmax_sharded_picks','hp_dec_mxfp4_tile96_calls','hp_dec_nemo_partial_residual_reads',
                 'hp_dec_nemo_tiered_residual_reads','hp_dec_nemo_host_window_reads','hp_dec_nemo_stage_loan_attempts','hp_dec_nemo_gdp_gateprep_calls','hp_dec_nemo_basin_qpack_calls',
                 'hp_dec_hms_elastic_trades','hp_dec_hms_prompt_seed_completed','hp_dec_hms_duplex_trades',
                 'hp_dec_nemo_cpu_pair_routes','hp_dec_nemo_group_local_groups','hp_dec_worker_hybrid_batches',
                 'hp_dec_mxfp4_half_stage_calls','hp_dec_mxfp4_decode_fused_up_calls',
                 'hp_dec_nemo_basin_flash_calls','hp_dec_nemo_prefill_sparse_latent_calls',
                 'hp_dec_nemo_prefill_grouped_cpu_only_layers','hp_dec_nemo_prefill_scalar_host_layers','hp_dec_nemo_prefill_scalar_short_layers')
                 if type(hp.get(k)) is not int or hp[k]<0]
        if missing:raise ValueError('current native DONE schema missing required counters: '+', '.join(missing))

def pos(x):return type(x) in (float,int) and math.isfinite(x) and x>0
def nonnegative(x):return type(x) in (float,int) and math.isfinite(x) and x>=0
def q95(vals):
    return sorted(vals)[math.ceil(.95*len(vals))-1] if vals else None
def hids(ids):return hashlib.sha256(','.join(map(str,ids)).encode('ascii')).hexdigest()
def matrix_cases(full,huge):
    return ([("short-19",19,16),("short-62",62,32),("boundary-65",65,32)]+[(f"pp-{n}",n,8) for n in ((*PP,131072) if huge else PP) if full or n<=2048]
            +[(f"tg-{n}",512,n) for n in TG if full or n==256])
def as_number(raw):
    try:
        v=int(raw) if re.fullmatch(r'[-+]?\d+',raw) else float(raw)
        return v if math.isfinite(v) else None
    except (ValueError,OverflowError):return None
def kv_num(parts,allow):
    out={}
    for s in parts:
        name,eq,val=s.partition('=')
        if eq and allow(name):
            n=as_number(val)
            if n is not None:out[name]=n
    return out

class Corpus:
    """Fixed-length IDs from ordinary synthetic text through the installed tokenizer.
    First word differs between neighboring distinct requests; native reuse still verified.
    The input is a native text kernel workload, not an OpenAI chat timing."""
    def __init__(self,tok,variant=0):self.tok=tok;self.variant=variant
    def make(self,n,trial,case):
        seed=int.from_bytes(hashlib.sha256(f'matrix-v2/{self.variant}/{n}/{trial}/{case}'.encode()).digest()[:8],'big')
        rng=random.Random(seed)
        words=('Amber','Cedar','Granite','Lilac','Oak','Robin','Sable','Violet','Willow','Birch','Jade','Quartz','Garnet','Aspen','Hazel','Elm')
        # Separate the first ID of neighboring workloads to avoid cache reuse.
        head=self.tok.encode(words[(case+3*trial)%len(words)]+' inventory.\n')
        endings=(
            '\nWrite a detailed technical audit with examples, implementation, and at least twenty test cases.\n',
            '\nContinue by drafting a complete extensive engineering manual, with many original worked examples and 100 numbered cases.\n',
            '\nNow write a detailed multichapter report including long code samples and analysis of every approach.\n')
        tail=self.tok.encode(endings[self.variant])
        if len(head)+len(tail)>n:tail=self.tok.encode(' Explain.')
        out=list(head)
        while len(out)<n-len(tail):
            lines=[f'{rng.choice(words)} warehouse {rng.randrange(100)}: received {rng.randrange(2000)} parts; shipped {rng.randrange(700)} to zone {rng.randrange(80)}.\n' for _ in range(min(512,max(1,(n-len(out))//12)))]
            out.extend(self.tok.encode(''.join(lines)))
        if len(head)+len(tail)>n:raise ValueError("tokenizer cannot fit native diagnostic prompt")
        return (out[:n-len(tail)] if tail else out[:n])+list(tail)
def parse_done(line,observed,prompt,requested,t0,stamps,tend):
    a=line.split()
    if len(a)<15 or a[0]!='DONE':raise ValueError("incomplete native DONE record")
    count,total,ms,dm,finish,accepted,offered,reuse,hits,lookups,read=(int(a[1]),int(a[2]),float(a[3]),float(a[4]),a[5],int(a[6]),int(a[7]),int(a[8]),int(a[9]),int(a[10]),int(a[14]))
    if (count!=len(observed) or total!=len(prompt) or min(count,reuse,read,hits,lookups,accepted,offered)<0 or
        hits>lookups or accepted>offered or reuse+read!=total or count>requested or not all(math.isfinite(x) and x>=0 for x in (ms,dm))):
        raise ValueError("inconsistent native output/prompt counters")
    if finish not in ('stop','length') or not stamps:raise ValueError("native execution failed: "+str(finish)[:80])
    if finish=='length' and count!=requested:raise ValueError('native claimed length but did not emit requested tokens')
    counters={}
    for token in a[15:]:
        key,eq,raw=token.partition('=')
        if not key.startswith('hp_'):continue
        n=as_number(raw) if eq else None
        if key in counters or not re.fullmatch(r'hp_[a-z0-9_]{1,60}',key) or n is None or n<0:
            raise ValueError('duplicate/invalid native telemetry token')
        counters[key]=n
    if counters and (type(counters.get('hp_v')) is not int or counters['hp_v']!=1):
        raise ValueError('unrecognized/partial native timing extension')
    if counters.get('hp_v')==1:
        # Legacy DONE rounds to 0.1 ms; its exact extension must agree with it.
        pp,dc=counters.get('hp_prompt_ms'),counters.get('hp_decode_ms')
        if not (nonnegative(pp) and nonnegative(dc) and abs(pp-ms)<=.051 and abs(dc-dm)<=.051):
            raise ValueError('inconsistent exact native timing extension')
        if counters.get('hp_image_rows',0):raise ValueError('unexpected image rows in text-only matrix')
        ms,dm=pp,dc
        if type(counters.get('hp_decode_valid')) is not int or counters['hp_decode_valid'] not in (0,1):
            raise ValueError('missing/invalid native decode clock validity')
        if counters['hp_decode_valid']==0:dm=None
    trans=counters.get('hp_pre_transition_ms')
    if trans is not None and not nonnegative(trans):raise ValueError('invalid native prefill-to-decode transition')
    wall=1000*(tend-t0);gaps=[1000*(y-x) for x,y in zip(stamps,stamps[1:])]
    if not (wall>0 and t0<=stamps[0]<=stamps[-1]<=tend and all(nonnegative(x) for x in gaps)):
        raise ValueError('invalid native response clock')
    return dict(prompt_id_sha256=hids(prompt),output_id_sha256=hids(observed),prompt_tokens=total,generated=count,requested=requested,
                fresh=read,reused=reuse,prompt_ms=ms,decode_ms=dm,prefill_to_decode_ms=trans,finish=finish,full_decode_budget=(count==requested),
                prefill_tps=1000*read/ms if read and ms>0 else None,
                committed_after_prefill_tokens_per_s=1000*(count-1)/dm if count>=2 and pos(dm) else None,
                # Preserve the legacy field, but “steps” counts committed output, not the number of MTP verifier forwards.
                decode_tps=1000*count/dm if count>=2 and pos(dm) else None,
                post_prefill_steps_per_decode_s=1000*(count-1)/dm if count>=2 and pos(dm) else None,
                committed_end_to_end_tps=count/max(1e-12,tend-t0),pipe_ttft_ms=1000*(stamps[0]-t0),
                pipe_intertoken_p95_ms=q95(gaps),pipe_intertoken_count=len(gaps),
                pipe_intertoken_gaps_us=[round(ms*1000) for ms in gaps],
                request_wall_ms=wall,expert_hits=hits,expert_lookups=lookups,cache_hit_fraction=hits/lookups if lookups else None,
                offered=offered,accepted=accepted,hp=counters)
def process_sample(p):
    """Metrics for this engine ONLY; IO counters are not physical disk bytes."""
    if os.name=='nt':
        import ctypes as c
        from ctypes import wintypes as w
        class IO(c.Structure):_fields_=[(s,c.c_ulonglong) for s in ['rd','wr','other','rb','wb','ob']]
        class PM(c.Structure):_fields_=[('size',w.DWORD),('faults',w.DWORD)]+[(s,c.c_size_t) for s in ['peak','rss','pp','pq','np','nq','commit','peakcommit']]
        io=IO();pm=PM();pm.size=c.sizeof(pm);hs=w.HANDLE(int(p._handle));k=c.windll.kernel32;times=[w.FILETIME() for _ in range(4)]
        cpu=None
        if k.GetProcessTimes(hs,*(c.byref(x) for x in times)):
            cpu=sum((x.dwHighDateTime<<32)+x.dwLowDateTime for x in times[2:])*1e-7
        haveio=k.GetProcessIoCounters(hs,c.byref(io));havemem=c.windll.psapi.GetProcessMemoryInfo(hs,c.byref(pm),pm.size)
        return (cpu,io.rb if haveio else None,pm.rss if havemem else None)
    try:
        base=Path('/proc')/str(p.pid);stat=(base/'stat').read_text().rsplit(')',1)[1].split()
        r=int(re.search(r'^read_bytes:\s*(\d+)',(base/'io').read_text(),re.M)[1])
        return (sum(int(stat[i]) for i in [11,12])/os.sysconf('SC_CLK_TCK'),r,int(stat[21])*os.sysconf('SC_PAGE_SIZE'))
    except (OSError,ValueError,TypeError,IndexError):return(None,None,None)

def parse_link(raw_gen,raw_width):
    """Only negotiated numeric values, never PCIe specifications from a name."""
    def value(x,lo,hi):
        x=x.strip()
        return int(x) if re.fullmatch(r"[0-9]{1,3}",x) and lo<=int(x)<=hi else None
    return value(raw_gen,1,7),value(raw_width,1,32)

def query_link(adapter):
    """User-run optional initial sample outside the model load clock.
    None means the query itself was unsupported/unavailable."""
    smi=shutil.which("nvidia-smi")
    if not smi or not str(adapter).isdigit():return None
    try:
        p=subprocess.run([smi,'-i',str(adapter),'--query-gpu=pcie.link.gen.current,pcie.link.width.current',
                          '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=8,check=True)
        a,b=p.stdout.strip().split(',')
        gen,width=parse_link(a,b)
        return {'generation':gen,'width':width}
    except (OSError,ValueError,subprocess.SubprocessError):return None

class Sampler:
    """One persistent nvidia-smi stream. Utilization/VRAM are device-wide, not kernel time."""
    def __init__(self,p,adapter,include_link=False):
        self.include_link=include_link;self.p=p;self.lock=threading.Lock();self.stop=threading.Event();self.gpu=None;self.gp=None;self.gpu_samples=[];self.rss=[]
        self.begin()
        smi=shutil.which("nvidia-smi")
        if smi and str(adapter).isdigit():
            try:
                from serve.winjob import start_contained
                fields='memory.used,utilization.gpu'+(',pcie.link.gen.current,pcie.link.width.current' if include_link else '')
                self.gp=start_contained([smi,'-i',str(adapter),'--query-gpu='+fields,'--format=csv,noheader,nounits','-lms','500'],require_job=(os.name=='nt'),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
                self.gthread=threading.Thread(target=self.gpump,daemon=True);self.gthread.start()
            except OSError:self.gp=None
        self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()
    def gpump(self):
        for line in self.gp.stdout:
            raw=line.split(',')
            try:
                if len(raw)!=(4 if self.include_link else 2):continue
                mem,util=map(float,raw[:2])
            except ValueError:continue
            gen,width=parse_link(*raw[2:]) if self.include_link else (None,None)
            if not (nonnegative(mem) and nonnegative(util) and util<=100):continue
            ts=time.monotonic()
            with self.lock:
                # A GPU sample timestamp belongs to the interval in which the reply arrived.
                self.gpu_samples.append((ts,mem,util,gen,width))
    def loop(self):
        while not self.stop.wait(.25):
            try:cpu,rb,rss=process_sample(self.p)
            except OSError:continue
            if rss is not None:
                ts=time.monotonic()
                with self.lock:self.rss.append((ts,rss))
    def begin(self):
        self.start=process_sample(self.p);self.ts=time.monotonic()
        with self.lock:self.gpu_samples=[];self.rss=[(self.ts,self.start[2])] if self.start[2] is not None else []
    def end(self):
        end=process_sample(self.p);end_ts=time.monotonic();dt=end_ts-self.ts;delta=lambda i:(end[i]-self.start[i]) if end[i] is not None and self.start[i] is not None else None
        with self.lock:
            g=[(mem,util,gen,width) for ts,mem,util,gen,width in self.gpu_samples if self.ts<=ts<=end_ts]
            rss=[size for ts,size in self.rss if self.ts<=ts<=end_ts]+([end[2]] if end[2] is not None else [])
        cpu,io=delta(0),delta(1)
        pairs=defaultdict(int)
        for _,_,gen,width in g:
            if gen is not None and width is not None:pairs[gen,width]+=1
        return {'engine_cpu_s':cpu,'engine_cpu_logical_cores_avg':cpu/dt if cpu is not None and dt else None,
                'engine_io_read_bytes_windows_or_linux_storage_bytes':io,'process_rss_sampled_peak_bytes':max(rss,default=None),
                'gpu_sample_count':len(g),'device_vram_sampled_peak_mib':max((m for m,u,gen,width in g),default=None),
                'device_gpu_util_avg_pct':statistics.mean(u for m,u,gen,width in g) if g else None,
                'pcie_negotiated_samples':sum(pairs.values()) if self.include_link else None,
                'pcie_negotiated_pairs':[{'generation':gen,'width':width,'samples':count} for (gen,width),count in sorted(pairs.items())] if self.include_link else None}
    def close(self):
        self.stop.set();self.thread.join(1)
        if self.gp:
            if self.gp.poll() is None:self.gp.terminate()
            try:self.gp.wait(3)
            except subprocess.TimeoutExpired:self.gp.kill();self.gp.wait()
            self.gthread.join(2)
            if not self.gthread.is_alive():self.gp.stdout.close()

class Native:
    def __init__(self,cmd,env,cwd,timeout,adapter,sample_link=False,require_current=False):
        self.q=queue.Queue();self.require_current=require_current;self.timeout=timeout;self.info={};self.sampler=None;self.writer=None;self.aborted=False
        self.prelaunch_link=query_link(adapter) if sample_link else None
        self.startup_sampled_resources=None
        started=time.perf_counter()
        from serve.winjob import start_contained
        # Match normal serving's Windows QoS and bind the direct child to this
        # owner before any of its code executes. Never leave a 95B model resident
        # after an abrupt benchmark console close.
        self.proc=start_contained(cmd,require_job=(os.name=='nt'),cwd=cwd,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=0)
        self.errors=[];self.placement=[];self.fixed_fingerprints=set()
        def pump():
            # BufferedReader is essential: raw FileIO.readline() reads one byte at a time.
            import io
            try:
                with io.BufferedReader(self.proc.stdout) as f:
                    for line in f:self.q.put((time.perf_counter(),line.decode('ascii','replace').rstrip()))
            finally:self.q.put((time.perf_counter(),None))
        def errpump():
            import io
            with io.BufferedReader(self.proc.stderr) as f:
                for raw in f:
                    line=raw.decode('utf-8','replace')
                    fp=re.search(r'(?:^|\s)cache set (\d+) experts fnv ([0-9a-fA-F]{16})\s*$',line)
                    if fp and len(self.fixed_fingerprints)<2:self.fixed_fingerprints.add((int(fp[1]),fp[2].lower()))
                    if line.startswith('hyper-hms-placement: '):
                        parts=line.strip().split()[1:]
                        phase=next((x.split('=',1)[1] for x in parts if x.startswith('phase=')),None)
                        if phase and re.fullmatch(r'[a-z-]{1,48}',phase) and len(self.placement)<32:
                            fields={'device','mem_info_ok','free_B','total_B','dense_B','snapshot_B','base_reserve_MiB','cached','packed_expert_B','profile_nonzero','freeze','draft_requested','embedded_layer','window','prompt_batch'}
                            self.placement.append(dict(phase=phase,**kv_num(parts,fields.__contains__)))
                    reason=diagnostic_class(line)
                    if reason and (not self.errors or self.errors[-1]!=reason):
                        self.errors.append(reason);self.errors[:]=self.errors[-5:]
        self.outthread=threading.Thread(target=pump,daemon=True);self.outthread.start();self.errthread=threading.Thread(target=errpump,daemon=True);self.errthread.start()
        try:
            if self.prelaunch_link is not None:self.sampler=Sampler(self.proc,adapter,True)
            t=started;end=t+timeout
            while True:
                ts,s=self.line(end)
                if s.startswith('INFO '):
                    parts=s.split()[1:];self.info.update(kv_num(parts,INFO.__contains__))
                    buses=[piece.split('=',1)[1] for piece in parts if piece.startswith('gpu_pci=')]
                    if buses:self.info['gpu_pci']=buses[0]
                    ver=[piece.split('=',1)[1] for piece in parts if piece.startswith('hyper_product_version=')]
                    if ver and re.fullmatch(r'[0-9A-Za-z._-]{1,48}',ver[0]):self.info['hyper_product_version']=ver[0]
                if s.startswith('READY '):
                    ctx=int(s.split()[1])
                    if ctx!=self.info.get('context') or self.info.get('batch_slots')!=0:raise ValueError("not a single native slot with confirmed context")
                    if self.require_current:
                        from hyper_native_identity import require_native_build_info
                        require_native_build_info(self.info)
                    self.startup_ms=(ts-t)*1000;break
            if self.sampler is not None:self.startup_sampled_resources=self.sampler.end()
            else:self.sampler=Sampler(self.proc,adapter)
        except BaseException as e:
            self.close()
            # Capture only stable diagnostic classes after the stderr thread is
            # joined; constructor never returns a Native object on startup failure.
            e.native_diagnostics=list(self.errors)
            e.native_returncode=self.proc.poll()
            raise
    def line(self,end):
        try:t,s=self.q.get(timeout=max(0,end-time.perf_counter()))
        except queue.Empty:raise TimeoutError("owned engine response timed out") from None
        if s is None:
            raise RuntimeError("native engine exited before completing response")
        if s.startswith('ERR '):
            reason=diagnostic_class(s)
            if reason:self.errors.append(reason);self.errors[:]=self.errors[-5:]
            raise RuntimeError('native engine reported an error')
        if t>end:raise TimeoutError('owned engine deadline exceeded')
        return t,s
    def _abort(self):
        # The direct owned native process, never an arbitrary PID. A kill releases
        # a Windows synchronous pipe write even when the child is stuck reading.
        self.aborted=True
        if self.proc.poll() is None:
            try:self.proc.kill()
            except ProcessLookupError:pass
            self.proc.wait(timeout=8)
        if self.writer:self.writer.join(2)

    def write(self,parts,deadline):
        errors=[]
        def write_all():
            try:
                for data in parts:
                    v=memoryview(data).cast("B")
                    while v:
                        wrote=self.proc.stdin.write(v)
                        if not wrote:raise BrokenPipeError('failed writing native frame')
                        v=v[wrote:]
            except (OSError,ValueError) as e:errors.append(e)
        if self.writer and self.writer.is_alive():raise RuntimeError('previous native write still active')
        self.writer=threading.Thread(target=write_all,daemon=True);self.writer.start()
        self.writer.join(max(0,deadline-time.perf_counter()))
        if self.writer.is_alive():
            self._abort();raise TimeoutError('owned engine input write timed out')
        if errors:raise errors[0]

    def run(self,ids,n):
        header='GEN %d temperature=0 top_k=1 seed=890 '%n
        # Only use binary on the advertised protocol. The original 890 supports
        # the same IPC as the new executable; CSV fallback remains interoperable.
        if self.info.get('bin_tok')==1:
            raw=array.array('i',ids)
            if raw.itemsize!=4:raise ValueError('native binary token ABI requires int32')
            if sys.byteorder!='little':raw.byteswap()
            parts=((header+f'bin={len(ids)}\n').encode('ascii'),raw)
        else:parts=((header+','.join(map(str,ids))+'\n').encode('ascii'),)
        seen=[];stamps=[];self.sampler.begin();start=time.perf_counter();end=start+self.timeout
        try:
            self.write(parts,end)
            while True:
                ts,s=self.line(end)
                if s.startswith('T '):
                    if len(seen)>=n:raise ValueError('engine exceeds requested output budget')
                    seen.append(int(s.split()[1]));stamps.append(ts)
                if s.startswith('DONE '):
                    row=parse_done(s,seen,ids,n,start,stamps,ts);row['resources']=self.sampler.end()
                    if self.require_current:require_done_schema(row)
                    # Synthetic diagnostics only, computed after native clocks and
                    # process sampling end. Bounded prefix-localization without storing token IDs.
                    row['output_block_tokens']=16
                    row['output_block_sha256']=[hids(seen[i:i+16]) for i in range(0,len(seen),16)]
                    row['wire_format']='bin_i32' if self.info.get('bin_tok')==1 else 'csv'
                    return row
        except BaseException:
            self._abort()
            raise

    def close(self):
        if self.sampler:self.sampler.close()
        if self.proc.poll() is None and not self.aborted:
            try:
                self.write((b'QUIT\n',),time.perf_counter()+2)
                self.proc.wait(timeout=8)
            except (OSError,ValueError,TimeoutError,subprocess.TimeoutExpired):self._abort()
        if self.writer:self.writer.join(2)
        if not (self.writer and self.writer.is_alive()) and not self.proc.stdin.closed:self.proc.stdin.close()
        if getattr(self,"errthread",None):self.errthread.join(1)
        if getattr(self,"outthread",None):self.outthread.join(1)
def _prep(path,exe,tmp):
    import hyperstrata as h
    from serve.server import child_env,engine_args
    cfg=ab.load(path);cwd=ab.local_path(cfg.get('cwd') or path.parent,path.parent)
    exe=ab.local_path(exe or cfg['exe'],cwd)
    if not exe.is_file():raise ValueError('native binary missing: '+str(exe))
    if type(cfg.get('parallel',1)) is not int or cfg.get('parallel',1)!=1:raise ValueError('single-request benchmark requires integer parallel=1')
    c=h.managed(cfg,cwd,tmp,exe,cfg.get('model_name','bench'))
    # Do not let a UI TTRACE toggle make the same native measurement include
    # extra JSON formatting/pipe flushes. Nsight is the separate profile command.
    c['trace_events']=False
    env=child_env(c,offline=True)
    args=engine_args(c,str(exe),announce=False)
    if any(v.split('=',1)[0] in ('--batch','--serve','--layer-split','--tokens','--follow','--top-probs','--max-new','--dump-layers','--replicas','--images','--draft-model','--dflash2','--check','--stagger','--json-schema','--json-object') for v in args):
        raise ValueError('not a dedicated single-card native GEN config')
    return exe,cwd,args,env,cfg
@contextmanager
def measurement_lease():
    # Use the same non-blocking, private per-user lock as ordinary serve/run.
    # This prevents racing a new launch before its port or process is observable.
    import hyperstrata
    from hyper_owned_state import owner_lease
    with owner_lease(hyperstrata.default_state()/'launch.lock'):
        yield

def normalize_pci(value):
    m=re.fullmatch(r'([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])',value or '')
    if not m:return None
    d,b,dev,fun=m.groups()
    return f'{int(d,16):04x}:{int(b,16):02x}:{int(dev,16):02x}.{fun}'

def gpu_bus(index):
    smi=shutil.which('nvidia-smi')
    raw=hat.command([smi,'-i',str(index),'--query-gpu=pci.bus_id','--format=csv,noheader,nounits']) if smi else None
    return normalize_pci(raw)

def _image_path(pid):
    # A CLI host and the inference worker can both be named hyperstrata.exe.
    # An unqueryable PID is not assumed to be safe; only the exact root CLI is excluded.
    import ctypes
    from ctypes import wintypes
    api=ctypes.WinDLL('kernel32',use_last_error=True)
    api.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];api.OpenProcess.restype=wintypes.HANDLE
    api.QueryFullProcessImageNameW.argtypes=[wintypes.HANDLE,wintypes.DWORD,wintypes.LPWSTR,ctypes.POINTER(wintypes.DWORD)]
    api.QueryFullProcessImageNameW.restype=wintypes.BOOL
    api.CloseHandle.argtypes=[wintypes.HANDLE];api.CloseHandle.restype=wintypes.BOOL
    h=api.OpenProcess(0x1000,False,pid)
    if not h:return None
    try:
        cap=wintypes.DWORD(32768);buf=ctypes.create_unicode_buffer(cap.value)
        return Path(buf.value).resolve() if api.QueryFullProcessImageNameW(h,0,buf,ctypes.byref(cap)) else None
    finally:api.CloseHandle(h)

def guard(cfgs,exes):
    # Prevent a second 95B copy racing the user's service, including manual nonstandard ports.
    for port in {8080,*[int(c.get('port') or 8080) for c in cfgs]}:
        if not port:continue
        with socket.socket() as s:
            s.settimeout(.3)
            if s.connect_ex(('127.0.0.1',port))==0:raise ValueError(f'close the existing server on port {port} first; no process was stopped')
    if os.name=='nt':
        r=subprocess.run(['tasklist','/FO','CSV','/NH'],capture_output=True,check=True,timeout=20)
        rows=list(csv.reader(r.stdout.decode(errors='replace').splitlines()))
        possible={Path(x).name.lower() for x in exes}|{Path(c['exe']).name.lower() for c in cfgs if c.get('exe')}
        for row in rows:
            if row and row[0].lower() in possible:
                if (row[0].lower()=='hyperstrata.exe' and len(row)>1 and row[1].isdigit() and
                    _image_path(int(row[1]))==(ROOT/'hyperstrata.exe').resolve()):continue
                raise ValueError('close the existing engine first; no process was stopped')
def shape(cfg,path):
    cwd=ab.local_path(cfg.get('cwd') or path.parent,path.parent)
    from strata_control import user_args
    effective={**cfg,'args':user_args.merge(list(cfg['args']),user_args.capture(cfg))}
    files=ab.weights(effective,cwd);tok=ab.local_path(cfg['tokenizer'],cwd)
    ep=ab.argval(effective,'--expert-profile',False)
    profile=ab.local_path(ep,cwd) if ep else None
    return {'shards':[[str(f),f.stat().st_size,f.stat().st_mtime_ns] for f in files],
            'tokenizer':str(tok),'tokenizer_files':{k:ab.sha_file(tok/k) for k in ('vocab.json','merges.json','merges.txt','token_type.json','tokenizer.json') if (tok/k).is_file()},'ctx':ab.argval(effective,'--max-context'),'profile':ab.sha_file(profile) if profile and profile.is_file() else None}
def shared_invariants(cfg,root):
    """Refuse to compare arbitrary configs: only permit stated scheduling knobs to differ."""
    from strata_control import user_args
    args=user_args.merge(list(cfg['args']),user_args.capture(cfg))
    valueflags={'--prompt-batch','--threads','--window','--mtp-window','--lookup'}
    flagflags={'--no-draft','--no-graphs','--hyper-hsd-batched','--hyper-hsd-ordered','--hyper-hsd','--hyper-hsd-wide8','--hyper-hsd-tape'}
    canon=[];i=0
    while i<len(args):
        if args[i] in valueflags:i+=2
        elif args[i] in flagflags:i+=1
        else:canon.append(args[i]);i+=1
    # Match the non-performance config (normalize the two metadata keys missing in the original 890 JSON).
    ign={'exe','args','args_written','user_args','perf400_trial','arch','backend','parallel','drafting','mtp','env'}
    env=(cfg.get('env') or {})
    from hyper_perf400 import OPTINS
    tune_env=set(OPTINS)|{'STRATA_NEMO_PIPE_ROWS','STRATA_NEMO_STAGE_MB','STRATA_NEMO_STREAM_MIN_USES','STRATA_FREEZE_EXPERTS','HYPERSTRATA_PERF400_TELEMETRY'}
    return sorted((k,v) for k,v in cfg.items() if k not in ign),canon,{k:v for k,v in env.items() if k not in tune_env}

def feature_evidence(cfg,arm_rows):
    from hyper_perf400 import FEATURES,feature_enabled,COUNTER_GATES,path_activity,FRESH_ACTIVITY_MIN,LONG_DECODE_ACTIVITY
    from strata_control import user_args
    env=cfg.get('env') or {}
    wanted={name for name in FEATURES if feature_enabled(env,name)}
    effective=user_args.merge(list(cfg.get('args') or []),user_args.capture(cfg))
    if '--hyper-hsd-batched' in effective:wanted.add('hsd-batch')
    if '--hyper-hsd-wide8' in effective:wanted.add('hsd-wide8')
    if '--hyper-hsd-tape' in effective:wanted.add('hsd-tape')
    if env.get('HYPERSTRATA_HKS_PROFILE'):wanted.add('hks-local-profile')
    mapping={'cpu-grouped':('pre_nemo_grouped_uses','dec_nemo_grouped_uses'),
             'cpu-overlap':('dec_nemo_decode_overlap_layers',),
             'cpu-pipeline':('dec_nemo_decode_pipeline_layers',),
             'hsd-batch':('hsd_batch_rounds',),
             'hsd-copy':('dec_hsd_fused_checkpoints',),
             'hsd-dense-checkpoint':('dec_hsd_dense_checkpoints',),
             'prefill-pipeline':('pre_nemo_prefill_pinned_layers',),
             'prefill-cpu-overlap':('pre_nemo_prefill_overlap_layers',),
             'prefill-class-bands':('pre_nemo_prefill_class_bands',),
             'prefill-waves':('pre_nemo_prefill_wave_layers',),
             'verify-rows':('dec_nemo_verify_grouped_layers',),
             'lend-stage':('pre_nemo_prompt_lent_bytes',),
             'target-argmax':('pre_target_argmax_picks','dec_target_argmax_picks'),
             'short-mtp-prefill':('pre_nemo_short_mtp_grouped_layers',),
             'short-mtp-stage':('pre_nemo_short_staged_routes',),
             'retain-mirror':('pre_hms_mirror_retained','dec_hms_mirror_retained','pre_hms_mirror_reused','dec_hms_mirror_reused'),
             'rank-nowait':('pre_hms_rank_busy_kick','dec_hms_rank_busy_kick','pre_hms_rank_busy_take','dec_hms_rank_busy_take'),
             'prompt-restore':('pre_hms_prompt_restore_ops',)}
    activity={}
    for name in sorted(wanted):
        if name in COUNTER_GATES:
            works=arm_rows
            if name in FRESH_ACTIVITY_MIN:
                minimum=FRESH_ACTIVITY_MIN[name]
                works=[r for r in arm_rows if r.get('state')=='warm-fresh' and type(r.get('fresh')) is int and r['fresh']>=minimum and r.get('reused')==0]
            elif name in LONG_DECODE_ACTIVITY:
                works=[r for r in arm_rows if r.get('state')=='warm-fresh' and str(r.get('case','')).startswith('tg-') and
                       type(r.get('generated')) is int and r['generated']>=256 and r.get('full_decode_budget') is True and
                       r.get('generated')==r.get('requested') and r.get('finish')=='length']
            activity[name]=path_activity(name,({**{k[3:]:v for k,v in (r.get('hp') or {}).items() if k.startswith('hp_')},
                                                'drafts_offered':r.get('offered')} for r in works));continue
        vals=[r['hp']['hp_'+k] for r in arm_rows for k in mapping.get(name,()) if 'hp_'+k in (r.get('hp') or {})]
        activity[name]='observed' if any(pos(v) for v in vals) else ('not_observed' if vals else 'not_measured')
    return activity
def numeric_probe(spec,corpus,timeout,full=False,require_audit=False,fixed_slots=None):
    """Separate, unscored probe. In full mode compare *all* normalized probabilities;
    never apply its CPU logits-copy timings to the normal hot path."""
    path,exe=spec
    with tempfile.TemporaryDirectory(prefix='hyper-quality-') as td:
        tmp=Path(td);exe,cwd,args,env,_=_prep(path,exe,tmp)
        env=dict(env,HYPERSTRATA_LOGIT_AUDIT="1")
        if fixed_slots is not None:env["STRATA_GPU_EXPERTS"]=str(fixed_slots)
        ids=corpus.make(128,0,9);vocab=len(corpus.tok.tokens)
        size=vocab if full else min(16,vocab)
        steps=4
        cmd=[str(exe),*args,'--tokens',','.join(map(str,ids)),'--max-new',str(steps),'--temperature','0','--top-k','1','--seed','890','--top-probs',str(size)]
        guard([ab.load(path)],[exe])
        from serve.winjob import start_contained
        proc=start_contained(cmd,require_job=(os.name=='nt'),cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        try:stdout,stderr=proc.communicate(timeout=timeout)
        except BaseException:
            if proc.poll() is None:proc.kill()
            proc.wait(timeout=8)
            raise
        if proc.returncode:
            err=ValueError('numerical probe failed; exit '+str(proc.returncode))
            err.native_diagnostics=[d for line in stderr[-65536:].decode('utf-8','replace').splitlines() if (d:=diagnostic_class(line))][-5:]
            err.native_returncode=proc.returncode
            raise err
        top=[];audit=[]
        out=[];valid_id_line=re.compile(r'\d+(?:,\d+)*')
        for line in stdout.decode('utf-8','replace').splitlines():
            if valid_id_line.fullmatch(line.strip()):
                if out:raise ValueError('ambiguous numerical probe output')
                out=[int(t) for t in line.strip().split(',')]
        if not (1<=len(out)<=steps and all(0<=t<vocab for t in out)):
            raise ValueError('missing or invalid emitted token IDs in numerical probe')
        for s in stderr.decode('utf-8','replace').splitlines():
            if s.startswith('HYPER_LOGITS_FINITE '):audit.append(int(s.split()[1]));continue
            if not s.startswith('top '):continue
            pp={}
            for pair in s.split()[1:]:
                i,x=pair.split(':',1);i=int(i);x=float(x)
                if i in pp or not (0<=i<vocab and nonnegative(x) and x<=1):
                    raise ValueError('duplicate/nonfinite/invalid normalized probability')
                pp[i]=x
            if not pp:raise ValueError('empty probability distribution')
            if full and (len(pp)!=vocab or abs(math.fsum(pp.values())-1.)>1e-4):
                raise ValueError('incomplete/invalid full vocabulary probability mass')
            top.append(pp)
        if len(top)!=len(out) or any(len(v)!=size for v in top):
            raise ValueError('missing complete probability rows')
        # Greedy reported token must attain maximum probability (ties allowed);
        # stale picked_from at a speculative callback cannot pass as a fresh row.
        if any(t not in row or row[t] < max(row.values()) for t,row in zip(out,top)):
            raise ValueError('emitted greedy token is inconsistent with reported logits')
        checked=(audit==[vocab]*len(out))
        if require_audit and not checked:raise ValueError('candidate missing native whole-vector finite logits audit: rebuild new sources')
        return top,checked,hids(out)
def probe_compare(a,b):
    if not a or len(b)!=len(a):return False
    for x,y in zip(a,b):
        if x.keys()!=y.keys():return False
        if any(abs(x[k]-y[k])>.0001+.001*max(x[k],y[k]) for k in x):return False
    return True
def probe_summary(a,b):
    peaks=[];tv=[];max_centered_logit_delta=[]
    for x,y in zip(a,b):
        if x.keys()!=y.keys():return None
        peaks.append(max(abs(x[k]-y[k]) for k in x))
        tv.append(math.fsum(abs(x[k]-y[k]) for k in x)*.5)
        # log-softmax differences are invariant to an additive logit shift.
        # Avoid claiming finite raw logit parity from rounded/underflowed probabilities.
        max_centered_logit_delta.append(max((abs(math.log(x[k])-math.log(y[k])) for k in x if min(x[k],y[k])>=1e-8),default=None))
    return dict(max_abs_probability_delta=max(peaks),max_half_l1_mass_delta=max(tv),
                per_step_max_log_probability_delta_at_p_ge_1e_8=max_centered_logit_delta)
def summarize(rows,base_name,arm,repeats):
    grouped=defaultdict(list)
    for r in rows:grouped[(r['arm'],r['case'],r['state'])].append(r)
    summaries={};issues=[];gains=[]
    for _,case,state in [key for key in grouped if key[0]==base_name]:
        aa=sorted(grouped[(base_name,case,state)],key=lambda r:r['trial'])
        bb=sorted(grouped[(arm,case,state)],key=lambda r:r['trial'])
        label=f'{case}/{state}'
        if len(aa)!=repeats or len(bb)!=repeats:issues.append(label+': missing repeats');continue
        met='committed_after_prefill_tokens_per_s' if case.startswith('tg-') else 'prefill_tps'
        # Identical/repeated KV is reported but explicitly excluded from fresh throughput goals.
        selected=state=='warm-fresh' and case.startswith(('pp-','tg-','short-','boundary-'))
        def summary(v):
            def agg(k,fn=statistics.median,valid=pos):
                def value(r):
                    if k=='committed_after_prefill_tokens_per_s':
                        n,ms=r.get('generated'),r.get('decode_ms')
                        return 1000*(n-1)/ms if type(n) is int and n>=2 and pos(ms) else None
                    return r.get(k)
                vals=[v0 for r in v if valid(v0:=value(r))]
                return fn(vals) if len(vals)==len(v) else None
            gaps=[gap for r in v for gap in (r.get('pipe_intertoken_gaps_us') or [])]
            return {'repeats':len(v),'median_'+met:agg(met),'median_pipe_ttft_ms':agg('pipe_ttft_ms'),
                    'p95_pipe_ttft_ms':agg('pipe_ttft_ms',q95),
                    'median_prefill_to_decode_ms':agg('prefill_to_decode_ms',valid=nonnegative),
                    'median_per_request_p95_token_gap_ms':agg('pipe_intertoken_p95_ms',valid=nonnegative),
                    'pooled_pipe_token_gap_p95_ms':q95(gaps)/1000 if gaps else None,'pooled_pipe_token_gap_samples':len(gaps),
                    'fresh_rows':[r['fresh'] for r in v],'generated':[r['generated'] for r in v],
                    'full_decode_budgets':[r['full_decode_budget'] for r in v]}
        ma,mb=summary(aa),summary(bb);ratio=None
        if ma['median_'+met] and mb['median_'+met]:ratio=mb['median_'+met]/ma['median_'+met]
        full_budget=all(r['full_decode_budget'] for r in aa+bb)
        summaries[label]={'baseline':ma,'candidate':mb,'speed_ratio':ratio,
                          'speed_metric':met,'requested_decode_lengths_met':full_budget,
                          'decode_400_observed':(mb['median_'+met]>=400 if case.startswith('tg-') and full_budget and mb['median_'+met] is not None else None),
                          'fresh_prefill_10000_observed':(mb['median_'+met]>=10000 if case.startswith('pp-') and all(r['fresh']==r['prompt_tokens'] for r in aa+bb) and mb['median_'+met] is not None else None)}
        if len({r['trial'] for r in aa})!=repeats or len({r['trial'] for r in bb})!=repeats:issues.append(label+': duplicate trial IDs')
        for x,y in zip(aa,bb):
            if (x['trial'],x['prompt_id_sha256'],x['output_id_sha256'],x['fresh'],x['reused'],x['finish'],x['requested'])!=(y['trial'],y['prompt_id_sha256'],y['output_id_sha256'],y['fresh'],y['reused'],y['finish'],y['requested']):
                issues.append(label+': unmatched fresh/reused rows, budgets, or output IDs');break
            if selected and x['fresh']!=x['prompt_tokens']:
                issues.append(label+': unexpected prefix reuse');break
        if selected:
            if case.startswith('tg-') and not full_budget:issues.append(label+': actual EOS before decode budget; complete-length comparison unavailable; try another --prompt-variant')
            elif ratio is None or ratio<.98:issues.append(label+': median regression >2% or missing timing')
            else:gains.append(ratio)
            if not ma['median_pipe_ttft_ms'] or not mb['median_pipe_ttft_ms'] or mb['median_pipe_ttft_ms']>1.10*ma['median_pipe_ttft_ms']:
                issues.append(label+': pipe TTFT regression >10% or missing timing')
    if not gains or max(gains)<1.03:issues.append('no measured >=3% improvement in a scored case')
    return summaries,list(dict.fromkeys(issues))
def parser_args(p):
    p.add_argument('--config',type=Path,required=True,help='installed PolyStrata baseline JSON; never modified')
    p.add_argument('--baseline-exe',type=Path);p.add_argument('--exe',type=Path,help='built candidate native binary')
    p.add_argument('--candidate-config',type=Path,action='append',default=[],help='optional explicit candidate config(s); default: original, changing only binary')
    p.add_argument('--full',action='store_true',help='add actual 8192, 32768 input and 1024, 2048 output cases')
    p.add_argument('--include-131k',action='store_true',help='explicit opt-in only with --full and enough RAM/VRAM')
    p.add_argument('--repeats',type=int,choices=range(3,10),default=3,metavar='3..9')
    p.add_argument('--timeout',type=int,default=1800,help='seconds per start and per request (not a throughput measure)')
    p.add_argument('--output',type=Path,help='NEW JSON report; default stamped file in current directory')
    p.add_argument('--pcie-link-samples',action='store_true',help='optional nvidia-smi negotiated link generation/width before load and in existing device samples; unknown if unsupported, never assume maximum')
    p.add_argument('--placement-trace',action='store_true',help='record optional VRAM placement diagnostics at native startup; no GPU timing queries in token path')
    p.add_argument('--same-binary-control',action='store_true',help='diagnostic only: run baseline config with the exact B executable as A, isolating opt-in flags; never qualify')
    p.add_argument('--focus',action='append',choices=('short-19','short-62','boundary-65',*(f'pp-{n}' for n in PP),*(f'tg-{n}' for n in TG)),default=[],help='diagnostic subset of warm cases (startup/prefix retained); original full corpus IDs but different placement history; no qualification')
    p.add_argument('--fixed-placement-from',type=Path,help='diagnostic ONLY: freeze both arms at minimum observed initial capacity from a completed matching local A/B; no winner is eligible')
    p.add_argument('--context-sweep',action='store_true',help='owner-run full matrix: additionally measure 1/4/8/16/32/64/70/128/256 Ki fresh inputs only if context leaves room for output; large cases can take hours')
    p.add_argument('--baseline-only',action='store_true',help='sequential calibration of only the installed current engine; no candidate or winner')
    p.add_argument('--tune',action='store_true',help='try isolated scheduling/kernel hypotheses; never changes active configs')
    p.add_argument('--prompt-variant',type=int,choices=(0,1,2),default=0,help='alternate matched synthetic corpus if the model reaches EOS early')
    p.add_argument('--save-winner',type=Path,help='only with --full: write one NEW config for the winner, or original upstream baseline on regression; never auto-start it')
def tune_cfg(src,dst,key,val):
    from strata_control import user_args
    cfg=json.loads(json.dumps(src));base=user_args.merge(list(cfg['args']),user_args.capture(cfg))
    def change(a):
        if a.count(key)>1:raise ValueError('ambiguous '+key)
        if key in a:
            i=a.index(key);a[i+1]=str(val)
        else:a.extend([key,str(val)])
        return a
    cfg['user_args']=change(user_args.capture(cfg));cfg['args_written']=change(base.copy());cfg['args']=cfg['args_written'].copy()
    with dst.open('x',encoding='utf-8') as f:json.dump(cfg,f,indent=2,ensure_ascii=False)
def run(opt):
    import hyperstrata as h
    from strata_tokenizer import Tokenizer
    if opt.include_131k and not opt.full:raise ValueError('--include-131k needs --full and adequate free memory')
    fixed_from=getattr(opt,'fixed_placement_from',None)
    same_binary=getattr(opt,'same_binary_control',False)
    one=getattr(opt,'baseline_only',False)
    if one:
        if opt.candidate_config or opt.baseline_exe or opt.tune or opt.save_winner or fixed_from:
            raise ValueError('baseline-only accepts no comparison, saved winner or frozen placement')
        same_binary=True
    focus=getattr(opt,'focus',[]) or []
    if len(set(focus))!=len(focus):raise ValueError('duplicate focused workload')
    diagnostic=bool(fixed_from or same_binary or focus)
    if diagnostic and (opt.save_winner or opt.tune):
        raise ValueError('focused/same-binary/fixed placement is a separate diagnostic: do not tune or save a winner')
    if opt.timeout<1:raise ValueError('positive timeout required')
    source=opt.config.resolve();base=ab.load(source);cshape=shape(base,source)
    # Native children inherit os.environ. Never silently label an experimental or sync-profiled baseline as stock.
    from hyper_perf400 import inherited_trials,unscored_switches
    base_env=base.get('env') or {}
    contaminated=inherited_trials(base_env)+unscored_switches(base_env)+[k for k in ('HYPERSTRATA_PERF400_TELEMETRY','HYPERSTRATA_NVTX',*ab.PROFILE_KEYS,'STRATA_NEMO_PROFILE') if str(base_env.get(k,os.environ.get(k,''))) not in ('','0')]
    if 'STRATA_FREEZE_EXPERTS' in base_env or 'STRATA_FREEZE_EXPERTS' in os.environ:
        contaminated.append('STRATA_FREEZE_EXPERTS (presence freezes even at 0)')
    if '--freeze-experts' in (base.get('args') or []) or '--freeze-experts' in (base.get('user_args') or []):
        contaminated.append('--freeze-experts')
    if str(base_env.get('HYPER_HMS_PLACEMENT_TRACE',os.environ.get('HYPER_HMS_PLACEMENT_TRACE',''))) not in ('','0'):
        contaminated.append('HYPER_HMS_PLACEMENT_TRACE (use --placement-trace for a diagnostic)')
    if str(base_env.get('STRATA_GPU_EXPERTS',os.environ.get('STRATA_GPU_EXPERTS',''))):
        contaminated.append('STRATA_GPU_EXPERTS')
    if contaminated:raise ValueError('baseline has active profiling/experimental switches; start from clean environment/config: '+', '.join(sorted(set(contaminated))))
    if base.get('drafting') not in (None,'off','mtp') or base.get('mtp') not in (None,False,True):raise ValueError('unsupported baseline drafting policy')
    if base.get('arch') not in (None,'nemochonk') or base.get('backend') not in (None,'cuda'):
        raise ValueError('native matrix requires a CUDA NemoChonk config')
    if opt.save_winner and (not opt.full or opt.placement_trace or opt.save_winner.exists() or not opt.save_winner.resolve().parent.is_dir()):
        raise ValueError('--save-winner requires --full, no placement trace, and a new filename in an existing directory')
    cwd=ab.local_path(base.get('cwd') or source.parent,source.parent)
    new=h.native('hyperstrata',opt.exe).resolve()
    if same_binary:
        if opt.baseline_exe or (not opt.candidate_config and not one):raise ValueError('same-binary control uses A original config, B explicit --candidate-config and the new executable; no --baseline-exe')
        orig=new
    else:orig=ab.local_path(opt.baseline_exe or base['exe'],cwd)
    from strata_control import user_args
    from strata_control.engine_identity import is_poly_native
    from gguf_reader import GGUFFile
    from hyper_perf400 import _legacy_identity
    eff=user_args.merge(list(base['args']),user_args.capture(base))
    if not orig.is_file() or not is_poly_native(orig) or (not same_binary and orig.resolve()==new):
        raise ValueError('A must be the actual original native binary, distinct from B')
    # The actual selected first shard and PE imports, not model_name advertising.
    if GGUFFile(Path(cshape['shards'][0][0])).metadata.get('general.architecture')!='nemochonk':
        raise ValueError('actual model GGUF is not NemoChonk')
    if 'backend' not in base:
        _legacy_identity(dict(base,exe=str(orig),arch='nemochonk'),eff,cwd)
    dest=(opt.output or Path('hyper-matrix-'+time.strftime('%Y%m%d-%H%M%S')+'.json')).resolve()
    if dest.exists() or not dest.parent.is_dir():raise ValueError('choose a new report filename in an existing directory')
    with ExitStack() as stack:
        stack.enter_context(measurement_lease())
        specs={'A':(source,orig)}
        candidates=[] if one else ([p.resolve() for p in opt.candidate_config] or [source])
        if opt.tune:
            if not Path(base.get('cwd') or '').is_absolute():raise ValueError('--tune requires an explicit absolute native cwd to isolate temporary configs without rebasing inputs')
            # Generated trial configs are explicit and repeatable. Save only winning schedule knobs in report.
            td=Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='hyper-tuning-')))
            for flag in ('--prompt-batch','--threads'):
                val=ab.argval(base,flag,False)
                if val and int(val)>1:
                    n=(max(1,int(val)//2) if flag=='--prompt-batch' else int(val)-1)
                    dst=td/(flag.strip('-')+'-'+str(n)+'.json')
                    tune_cfg(base,dst,flag,n);candidates.append(dst)
            if (base.get('mtp') is False or base.get('drafting')=='off' or '--no-draft' in base.get('args',[])):
                cfg=json.loads(json.dumps(base));cfg['env']=dict(cfg.get('env') or {},HYPERSTRATA_NEMO_DECODE_OVERLAP='1')
                dst=td/'mixed-decode-overlap.json';dst.write_text(json.dumps(cfg,indent=2),encoding='utf-8');candidates.append(dst)
            # Each independent exact kernel/scheduling hypothesis gets its own
            # arm, never bundled percentages. Unsupported device paths need not activate.
            for name,key in (
                ('prefill-pipeline','HYPERSTRATA_NEMO_PREFILL_PIPELINE_V3'),
                ('mxfp4-word-loads','HYPERSTRATA_MXFP4_WORD_LOADS'),
                ('mxfp4-warp-up','HYPERSTRATA_MXFP4_WARP_UP')):
                if len(candidates)>=8:break
                cfg=json.loads(json.dumps(base));cfg['env']=dict(cfg.get('env') or {},**{key:'1'})
                dst=td/(name+'.json');dst.write_text(json.dumps(cfg,indent=2),encoding='utf-8');candidates.append(dst)

        if len(candidates)>8:raise ValueError('at most eight candidate arms per matrix')
        for i,p in enumerate(candidates,1):
            c=ab.load(p)
            unknown=unscored_switches(c.get('env') or {})
            if unknown:raise ValueError('candidate requests unscored instrumentation/kernel switch; measure separately: '+', '.join(unknown))
            from hyper_perf400 import feature_enabled,FEATURES,validate_extreme_features
            effective_c=user_args.merge(list(c['args']),user_args.capture(c))
            feature_set={f for f in FEATURES if feature_enabled(c.get('env') or {},f)}
            feature_set.update(f for f,k in [('hsd-batch','--hyper-hsd-batched'),('hsd-wide8','--hyper-hsd-wide8'),
                                           ('hsd-tape','--hyper-hsd-tape')] if k in effective_c)
            validate_extreme_features(feature_set,effective_c,c.get('env') or {},c)
            if "--hyper-hsd-tape" in effective_c and "--hyper-hsd-wide8" not in effective_c:
                raise ValueError("hsd-tape requires the HSD8 candidate")
            if "--hyper-hsd-wide8" in effective_c:
                if ("--vram-pool" in effective_c)!=("--vram-pool" in eff):raise ValueError("wide8 control and candidate must use the same pooled or conventional memory policy")
                if any(t.split('=',1)[0] in ('--dump-layers','--draft-head-q4','--draft-vocab','--draft-vocab-file') for t in effective_c):
                    raise ValueError("wide8 needs unaltered embedded draft and no layer dump")
                if not opt.full:raise ValueError("wide8 candidate needs --full and actual wide row activity")
            if feature_enabled(c.get("env") or {},"nemo-idx-bitonic") and (c.get("basinkv") is True or any(t.split("=",1)[0] in ("--basinkv","--kv-sparse") for t in effective_c)):
                raise ValueError("nemo-idx-bitonic cannot execute on BasinKV; remove the inactive selector flag")
            if any(feature_enabled(c.get('env') or {},name) for name in ('prefill-resident-residual','nemo-idx-bitonic','prefill-partial-residual','prefill-residual-stage-loan','prefill-windowed-spill','basin-scratch-compact','prefill-basin-qpack','prefill-basin-flash')) and not opt.full:
                raise ValueError('residual/bitonic long-prefill experiments require --full; 2048-row quick matrix cannot activate them')
            if c.get('drafting') not in (None,'off','mtp') or c.get('mtp') not in (None,False,True):
                raise ValueError('unsupported candidate drafting policy')
            if (c.get('arch') not in (None,'nemochonk') or c.get('backend') not in (None,'cuda') or c.get('parallel',1)!=1 or
                shape(c,p)!=cshape or shared_invariants(c,p)!=shared_invariants(base,source)):
                raise ValueError('model, context, tokenizer, profile seed or non-scheduling options differ: '+p.name)
            specs['B'+str(i)]=(p,new)
        if opt.save_winner and opt.save_winner.resolve()==dest:raise ValueError('report and --save-winner must be different files')
        guard([ab.load(p) for p,e in specs.values()],[e for p,e in specs.values()])
        native_builds={}
        # No model loads during preflight. Use the same library paths as the
        # exact candidate executable; old PolyStrata A has no HyperStrata marker.
        with tempfile.TemporaryDirectory(prefix='hyper-build-id-') as identification:
            for arm,(cfg_path,exe) in specs.items():
                if arm=='A' and not same_binary:continue
                try:
                    native,native_cwd,_,env,cfg=_prep(cfg_path,exe,Path(identification))
                    digest=ab.sha_file(native)
                    receipt=h.verify_receipt(native,required=False)
                    libs=[ab.local_path(d,native_cwd) for d in (cfg.get('lib_dirs') or [])]
                    build=h.executable_build_info(native,lib_dirs=libs,env=env)
                    if ab.sha_file(native)!=digest:raise ValueError('native binary changed during preflight')
                except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as err:
                    detail=failure_details(err,'native_build_preflight')
                    report={'schema':SCHEMA,'status':'incomplete','selection':'none','rows':[],'loads':[],
                            'single_stream':True,'native_builds_verified':native_builds,
                            'arms':{arm:{'config_name':cfg_path.name,'binary_name':exe.name}},
                            'arms_failed':{arm:detail},'summaries':{},'decisions':{},
                            'preflight_note':'No model, benchmark, or GPU measurement started; native artifact refused.'}
                    with dest.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
                    print('Native artifact preflight failed. Diagnostic report:',dest,file=sys.stderr)
                    raise
                native_builds[arm]={k:build.get(k) for k in ('schema','perf400_abi','hyper_perf_schema','product_version','source_manifest_sha256')}
                native_builds[arm]['binary_name']=native.name
                native_builds[arm]['binary_sha256']=digest
                native_builds[arm]['verified_install_receipt']=receipt is not None
        gpu=hat.gpu()
        if not gpu['devices']:raise ValueError('no NVIDIA GPU observed; target throughput cannot be measured here')
        adapter=base.get('gpu',0);pci=gpu_bus(adapter)
        if not pci:raise ValueError('cannot confirm selected NVIDIA PCI bus identity')
        corpus=Corpus(Tokenizer.from_dir(cshape['tokenizer']),opt.prompt_variant)
        canonical=matrix_cases(opt.full or bool(focus),opt.include_131k)
        sweep_omitted=[]
        if getattr(opt,'context_sweep',False):
            if not opt.full or opt.save_winner or focus:
                raise ValueError('--context-sweep requires --full, no focus and no auto-save')
            requested=set(PP)|{n*1024 for n in (1,4,8,16,32,64,70,128,256)}
            budget=int(cshape['ctx'])
            sweep_omitted=sorted(n for n in requested if n+8>budget)
            canonical=[v for v in canonical if not v[0].startswith('pp-') and v[1]+v[2]<=budget]
            canonical.extend((f'pp-{n}',n,8) for n in sorted(requested) if n+8<=budget)
        shape_by_case={label:(ci,n,k) for ci,(label,n,k) in enumerate(canonical,2)}
        shapes=[(label,n,k) for label,n,k in canonical if not focus or label in focus]
        todo=[('startup-62',62,16),*shapes,('prefix-512',512,16)]
        maxtotal=max(n+k for _,n,k in todo)
        if int(cshape['ctx'])<maxtotal:raise ValueError('configured model context smaller than requested workload; context not changed')
        report={'schema':SCHEMA,'status':'incomplete','selection':'baseline','single_stream':True,'cache_notes':'Fresh process, same copied seed; OS/SSD caches not flushed. warm-fresh must read every row; prefix replay excluded from fresh scores.',
                'scope':'native protocol, not HTTP. Decode rate counts committed output IDs, not draft proposals or verifier rows. Committed-after-prefill excludes first; legacy steps name same measure. p95 gaps at pipe, including MTP flush/grouping.',
                'device':gpu['devices'],'native_gpu_pci':pci,'cpu':hat.cpu(),'ram_total_bytes':hat.ram()['total_bytes'],'model_binding_sha256':ab.digest(cshape),
                'skipped':['131072 input not explicitly enabled'] if not opt.include_131k else [],'full':opt.full,'prompt_variant':opt.prompt_variant,'repeats':opt.repeats,'rows':[],'loads':[],'arms':{},'summaries':{},'decisions':{}}
        bin_hashes={e:ab.sha_file(e) for e in set(e for p,e in specs.values())}
        if any(bin_hashes[specs[arm][1]]!=build['binary_sha256'] for arm,build in native_builds.items()):
            raise ValueError('native binary changed after preflight; rebuild/restart the matrix')
        fixed_slots=None
        if fixed_from:
            ref=ab.load(fixed_from)
            ref_baseline=ab.local_path(base['exe'],cwd) if same_binary else orig
            # The cap evidence belongs to the actual original A config, device
            # and binary. The new same-binary diagnostic may use a later binary;
            # if that capacity cannot fit it must refuse, never downsize silently.
            ref_base_hash=ab.sha_file(ref_baseline) if ref_baseline.is_file() else None
            if (ref.get('schema')!=SCHEMA or ref.get('status')!='complete' or ref.get('diagnostic_fixed_slots') is not None or
                ref.get('single_stream') is not True or ref.get('model_binding_sha256')!=report['model_binding_sha256'] or
                ref.get('native_gpu_pci')!=pci or ref.get('device')!=gpu['devices'] or
                not ref_base_hash or ref.get('arms',{}).get('A',{}).get('binary_sha256')!=ref_base_hash or
                ref.get('arms',{}).get('A',{}).get('config_sha256')!=ab.sha_file(source)):
                raise ValueError('frozen diagnostic requires a completed comparable dynamic report for this GPU/driver, baseline binary, config and model')
            loads=ref.get('loads',[])
            if not isinstance(loads,list) or not any(l.get('arm')=='A' for l in loads) or not any(l.get('arm')!='A' for l in loads):
                raise ValueError('prior report missing baseline/candidate placement loads')
            caps=[matrix_placement.capacity(l) for l in loads]
            if any(not c or c>1<<24 or l.get('clean_shutdown') is not True for c,l in zip(caps,loads)):
                raise ValueError('prior report missing positive observed slots or clean shutdown')
            fixed_slots=min(caps)
            report['diagnostic_fixed_slots']=fixed_slots
            report['fixed_placement_note']='Separate diagnostic. Changes native cache selection/freezing and swap behavior. Not production throughput; fresh memory pressure may differ.'
        from hyper_qualification import environment_hash
        report['env_sha256']=environment_hash()
        if getattr(opt,'context_sweep',False):
            report['context_sweep']=True;report['skipped']=[f'pp-{n} plus output exceeds configured context' for n in sweep_omitted]
        report['planned_timed_requests']=len(todo)*opt.repeats*len(specs)
        if one:report['baseline_only']=True
        if same_binary:report['diagnostic_same_binary_control']=True
        if focus:report['diagnostic_focus']=list(focus)
        if diagnostic:report['diagnostic_note']='Same-binary/fixed/focused measurements isolate selected conditions and may alter cache history; never an absolute qualification.'
        report['input_binding_note']='binary/tokenizer/config/profile SHA-256; model shards identified by local canonical path/size/mtime (not full weight digest).'
        report['arms_failed']={}
        for arm,(p,e) in specs.items():
            c=ab.load(p)
            report['arms'][arm]={'config_name':p.name,'binary_sha256':bin_hashes[e],'config_sha256':ab.sha_file(p),
                                 'threads':ab.argval(c,'--threads',False),'prompt_batch':ab.argval(c,'--prompt-batch',False),
                                 'drafting':c.get('drafting'),'mtp':c.get('mtp'),'mixed_decode_overlap_requested':str((c.get('env') or {}).get('HYPERSTRATA_NEMO_DECODE_OVERLAP','0'))=='1'}
            report['arms'][arm]['native_build']=native_builds.get(arm)
            report['arms'][arm]['vram_pool_requested']='--vram-pool' in user_args.merge(list(c['args']),user_args.capture(c))

        # Authorize report path once; atomically replace this owned checkpoint after each completed request.
        with dest.open('x',encoding='utf-8') as f:json.dump(report,f)
        def save():
            fd,name=tempfile.mkstemp(prefix='.'+dest.name+'.',dir=dest.parent)
            try:
                # Checkpoint between requests, not in native wall timing. Compact
                # JSON and microsecond-rounded gap vectors reduce repeated I/O.
                with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(report,f,separators=(',',':'),allow_nan=False);f.write('\n')
                os.replace(name,dest)
            finally:
                if Path(name).exists():Path(name).unlink()
        print('Native A/B, one engine at a time; partial report:',dest,flush=True)
        for rep in range(1,opt.repeats+1):
            order=list(specs)
            # Rotate arm order each repeat (A,B then B,A for two arms).
            shift=(rep-1)%len(order);order=order[shift:]+order[:shift]
            for arm in order:
                if arm in report['arms_failed']:continue
                path,exe=specs[arm]
                guard([ab.load(path)],[orig,new])
                service=None;phase='native_startup'
                try:
                    with tempfile.TemporaryDirectory(prefix='hyper-matrix-') as sdir:
                        native,cwd,args,env,cfg=_prep(path,exe,Path(sdir))
                        if fixed_slots is not None:env['STRATA_GPU_EXPERTS']=str(fixed_slots)
                        if opt.placement_trace:env['HYPER_HMS_PLACEMENT_TRACE']='1'
                        if same_binary or fixed_slots is not None or opt.placement_trace:env['HYPER_HMS_PLACEMENT_FINGERPRINT']='1'
                        service=Native([str(native),'--serve',*args],env,cwd,opt.timeout,cfg.get('gpu',0),getattr(opt,'pcie_link_samples',False),
                                       require_current=arm in native_builds)
                        phase='ready_contract'
                        try:
                            if service.info['context']!=int(cshape['ctx']):raise ValueError('native context differs from source config')
                            if normalize_pci(service.info.get('gpu_pci'))!=pci:
                                raise ValueError('native GPU PCI bus differs from selected inventory or is unavailable')
                            load={'arm':arm,'trial':rep,'startup_ms':service.startup_ms,'native':service.info,
                                  'placement_trace_requested':opt.placement_trace,'placement':list(service.placement),
                                  'pcie_negotiated_before_spawn':service.prelaunch_link,
                                  'startup_resource_samples':service.startup_sampled_resources}
                            report['loads'].append(load);save()
                            def sample(label,ids,n,state):
                                nonlocal phase
                                phase='case:'+label
                                r=service.run(ids,n);r.update(arm=arm,case=label,state=state,trial=rep)
                                report['rows'].append(r);save()
                                print(f"{arm} #{rep} {label}/{state}: {r['fresh']} fresh + {r['reused']} reused; {r['generated']}/{n} output; prefill {r['prefill_tps']} post-prefill decode {r['committed_after_prefill_tokens_per_s']}",flush=True)
                            # First request after loading = cold process diagnostic. No flushing OS caches or customer data.
                            sample('startup-62',corpus.make(62,rep,0),16,'new-process')
                            phase='warmup-128'
                            service.run(corpus.make(128,rep,1),16) # excluded warmup before warm trials
                            for label,n,k in shapes:sample(label,corpus.make(n,rep,shape_by_case[label][0]),k,'warm-fresh')
                            phase='prefix-seed'
                            ids=corpus.make(512,rep,len(canonical)+2);service.run(ids,16);sample('prefix-512',ids,16,'same-prefix')
                        finally:
                            service.close()
                            if report['loads'] and report['loads'][-1].get('arm')==arm and report['loads'][-1].get('trial')==rep:
                                report['loads'][-1]['placement']=list(service.placement)
                                if len(service.fixed_fingerprints)==1:
                                    slots,fnv=next(iter(service.fixed_fingerprints))
                                    report['loads'][-1]['fixed_cache_fingerprint']={'slots':slots,'fnv64':fnv}
                                report['loads'][-1]['clean_shutdown']=not service.aborted and service.proc.returncode==0
                                save()
                        if service.aborted or service.proc.returncode!=0:
                            phase='native_shutdown'
                            raise ValueError('native engine did not finish its owned shutdown cleanly')
                except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as e:
                    # An experimental failure cannot erase successful A/other B arms.
                    # Never serialize raw native log lines or local paths into the report.
                    details=failure_details(e,phase,service)
                    report['arms_failed'][arm]={'trial':rep,**details};save()
                    print(f"{arm} #{rep}: {phase}: {details['message']}; rc={details.get('native_returncode')}; diagnostic={details.get('native_diagnostics',[])}",file=sys.stderr)
                    if arm=='A':raise
        for arm,(p,e) in specs.items():
            if shape(ab.load(p),p)!=cshape or ab.sha_file(p)!=report['arms'][arm]['config_sha256']:
                raise ValueError('model/profile/config/tokenizer inputs changed during measurement')
        if report['env_sha256']!=environment_hash():raise ValueError('host environment changed during native matrix')
        if any(ab.sha_file(e)!=digest for e,digest in bin_hashes.items()):
            raise ValueError('native binary changed during measurement')
        quality={};quality_errors={}
        for arm,spec in specs.items():
            if arm in report['arms_failed']:continue
            try:quality[arm]=numeric_probe(spec,corpus,opt.timeout,opt.full,arm!='A' or same_binary,fixed_slots)
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as e:
                print(f'{arm}: numerical probe unavailable ({type(e).__name__}): {e}',file=sys.stderr)
                quality_errors[arm]=failure_details(e,'probability_probe')
        cand=[]
        for arm in list(specs)[1:]:
            summary,issues=summarize(report['rows'],'A',arm,opt.repeats)
            if arm in report['arms_failed']:issues.append('native runtime failure; incomplete candidate')
            placement,place_issues=matrix_placement.analyze(report['rows'],report['loads'],arm,opt.repeats,fixed_slots)
            report.setdefault('placement_comparison',{})[arm]=placement;issues.extend(place_issues)
            qa,qb=quality.get('A'),quality.get(arm)
            matched=bool(qa and qb and qa[2]==qb[2] and len(qa[0])==len(qb[0])==4 and probe_compare(qa[0],qb[0]))
            distance=probe_summary(qa[0],qb[0]) if qa and qb and len(qa[0])==len(qb[0]) else None
            if opt.full and (not distance or distance['max_half_l1_mass_delta']>0.001):matched=False
            if not matched:issues.append('separate probability probe differs/outside tolerance')
            evidence=feature_evidence(ab.load(specs[arm][0]),[r for r in report['rows'] if r['arm']==arm])
            for name,status in evidence.items():
                if status!='observed':issues.append(name+': requested feature not demonstrated ('+status+')')
            # Unknown counters are not evidence of activation; qualified native bundle speed is not an individual feature claim.
            report['arms'][arm]['requested_feature_activity']=evidence
            report['summaries'][arm]=summary
            report['decisions'][arm]={'within_probability_probe_tolerance':matched,'distance':distance,'issues':issues,'passed_native_screen':not issues and not diagnostic and not opt.placement_trace and opt.full}
            if not issues and not diagnostic and not opt.placement_trace and opt.full:
                scored=[v['speed_ratio'] for k,v in summary.items() if k.startswith(('pp-','tg-')) and k.endswith('/warm-fresh')]
                if scored:cand.append((statistics.geometric_mean(scored),arm))
        report['probability_probe']={'scope':'all normalized vocabulary probabilities' if opt.full else 'top-16 normalized probabilities',
            'requested_steps':4,'actual_steps':{arm:len(rows) for arm,(rows,_,_) in quality.items()},
            'errors':quality_errors,'raw_logit_finiteness_checked':{arm:checked for arm,(_,checked,_) in quality.items()},
            'note':'reads_logits requires native full host logits; this is a separate non-HSD/non-card-pick path check, not direct proof of optimized kernel logits. Actual path outputs compared in timed GEN.',
            'tolerance':'abs 1e-4 + rel 1e-3; full distribution additionally requires total variation <=1e-3; rounded baseline probabilities, not byte-identical raw logits'}
        report['selection']=max(cand)[1] if cand else 'baseline'
        report['status']='complete';report['automatic_application']=False
        for arm,decision in report['decisions'].items():decision['goals_400_10000']=matrix_placement.target_evidence(report,arm)
        report['qualification_note']='Native screen only; original binary raw logits and HTTP equivalence not certified. Baseline retained on any gate failure; no active config is edited.'
        if opt.save_winner:
            chosen_arm=report['selection'] if cand else 'A'
            p,e=specs[chosen_arm];cfg=ab.load(p);cfg['exe']=str(e)
            if chosen_arm!='A':
                cfg['perf400_trial']={**(cfg.get('perf400_trial') or {}),'schema':'hyperstrata.perf400.candidate.v1','qualified':False,'source':'native_screen_only','active':False}
            # Keep relative source paths valid if a different output directory is chosen.
            cfg['cwd']=str(ab.local_path(cfg.get('cwd') or p.parent,p.parent))
            if shape(ab.load(p),p)!=cshape or ab.sha_file(e)!=report['arms'][chosen_arm]['binary_sha256'] or ab.sha_file(p)!=report['arms'][chosen_arm]['config_sha256']:
                raise ValueError('winner inputs changed; no config written')
            with opt.save_winner.open('x',encoding='utf-8') as f:json.dump(cfg,f,indent=2,ensure_ascii=False);f.write('\n')
            report['saved_native_trial']={'name':opt.save_winner.name,'sha256':ab.sha_file(opt.save_winner),'source_arm':chosen_arm,'active':False}
        save();print('Native selection:',report['selection'],'; report:',dest)
        if one:return 0 if not quality_errors and 'A' in quality and len(quality['A'][0])==4 else 2
        return (0 if all(not d['issues'] for d in report['decisions'].values()) else 2) if diagnostic else (0 if cand else 2)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);parser_args(p)
    try:sys.exit(run(p.parse_args()))
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as e:sys.exit(str(e))
