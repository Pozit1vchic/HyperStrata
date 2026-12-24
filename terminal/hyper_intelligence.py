"""Owner-initiated offline native tuner. Opening the Console, setup or status never starts inference."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

import hyper_cli_state as cli
from hyper_owned_state import owner_lease, private_dir
from hyper_tune_evidence import audit, pareto

LIMIT = 96 << 20
ID = re.compile(r's-[0-9a-f]{12}\Z')
SCHEMA = 'hyperstrata.intelligence/1'


def read(path, limit=LIMIT):
    p=Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size>limit:raise ValueError('invalid or oversized record: '+p.name)
    with p.open('rb') as f:
        return json.load(f)


def add_parser(sub):
    p=sub.add_parser('tune',help='Measure adaptive strategies for an installed NemoChonk CUDA config (owner-run only)')
    p.add_argument('--config',type=Path,help='unchanged installed baseline config; default: default/only saved config profile')
    p.add_argument('--exe',type=Path)
    p.add_argument('--budget',type=int,metavar='SECONDS',help='hard measurement deadline (30..86400 seconds)')
    modes=p.add_mutually_exclusive_group()
    for name in ('quick','full','auto','reset','cancel','status'):
        modes.add_argument('--'+name,action='store_true')
    modes.add_argument('--select','--default',dest='select',metavar='ID',help='explicitly use a measured private strategy for this exact baseline')
    p.add_argument('--context-sweep',action='store_true',help='opt into extended 1K..256K fresh contexts on the full confirmation; may take hours')
    return p


def _idle():
    return dict(schema=1,phase='idle',running=False,completed=0,total=0,progress=None,message='No active tuning run.',elapsed_s=0,
                eta_s=None,candidates=[],strategies=[],selected=None,updated_at=None)


def load_public(state_dir):
    p=Path(state_dir)/'tune'/'status.json'
    if not p.exists():return _idle()
    try:
        s=read(p,2<<20)
        if not isinstance(s,dict) or s.get('schema')!=1:raise ValueError('invalid status')
        if s.get('running') and time.time()-s.get('updated_at',0)>45:
            s.update(running=False,phase='interrupted',progress=None,eta_s=None,message='No recent heartbeat; last checkpoint retained.')
        return s
    except (ValueError,TypeError,OSError):return dict(_idle(),phase='unavailable',message='Unreadable tune status.')


def cancel_run(state,expected_run_id=None):
    """Cancel only this live run; an unrelated new run has a different private directory."""
    state=Path(state);s=load_public(state)
    uid=s.get('run_id','')
    if not s.get('running') or not isinstance(uid,str) or not re.fullmatch('[a-f0-9]{32}',uid):
        raise ValueError('no live tuning run')
    if expected_run_id is not None and expected_run_id!=uid:raise ValueError('run changed, refusing stale cancel')
    cli.atomic(state/'tune'/'runs'/uid/'cancel.json',dict(at=time.time()))
    return {'cancellation':'requested','run':uid}


def _src(args,state):
    if args.config:return Path(args.config).expanduser().resolve(strict=True)
    name=cli.profile_default(state)
    if name:cfg=cli.profile_read(state,name).get('config')
    else:
        cfgs={x['config'] for x in cli.profile_list(state) if x.get('config')};cfg=next(iter(cfgs)) if len(cfgs)==1 else None
    if not cfg:raise ValueError('choose the original installed baseline with tune --config PATH')
    return Path(cfg).resolve(strict=True)


def _fingerprint(root,src,exe=None):
    """Stable bindings; do not hash 50 GiB of weights on every launch. Never retain keys or env values."""
    bench_dir=str(root/'tools'/'bench')
    if bench_dir not in sys.path:sys.path.insert(0,bench_dir)
    import hyperstrata as h, native_matrix as nm, hyper_hardware as hat, hyper_setup
    from hyper_qualification import environment_hash
    cfg=read(src,8<<20)
    if not isinstance(cfg.get('args'),list) or not Path(cfg.get('cwd') or '').is_absolute():raise ValueError('baseline must declare absolute native cwd and args')
    if cfg.get('parallel',1)!=1:raise ValueError('adaptive native workload requires single-stream config')
    native=h.native('hyperstrata',exe).resolve(); shape=nm.shape(cfg,src); ctx=int(shape['ctx'])
    if ctx<2056:raise ValueError('baseline context too small for 2048 fresh + 8 output; never resized')
    devices=hyper_setup._nvidia()
    chosen=next((x for x in devices if x.get('index')==cfg.get('gpu',0)),None)
    if not chosen or not all(chosen.get(k) for k in ('uuid','driver','total_mib','name')):raise ValueError('GPU UUID/driver inventory missing')
    hardware=hat.cpu()
    if not hardware.get('name') or not hardware.get('logical'):raise ValueError('missing CPU identity')
    from strata_control import user_args
    args=user_args.merge(list(cfg['args']),user_args.capture(cfg))
    seed_names=[cfg.get('expert_profile_save')]
    for flag in ('--expert-profile-save','--expert-profile'):
        if flag in args:seed_names.append(args[args.index(flag)+1])
    seeds={}
    for name in filter(None,seed_names):
        if not isinstance(name,str):raise ValueError('cannot bind dynamic expert profile')
        p=nm.ab.local_path(name,Path(cfg['cwd']))
        seeds[str(p)]=hat.digest(p) if p.is_file() else None
    shapehash=nm.ab.digest(shape)
    memory=hat.ram()
    raw={'schema':SCHEMA,'config':hat.digest(src),'basepath':str(src),'binary':hat.digest(native),'nativepath':str(native),
         'model':shapehash,'cpu':hardware,'ram':memory['total_bytes'],'gpu':{k:v for k,v in chosen.items() if k!='free_mib'},
         'pci':nm.gpu_bus(cfg.get('gpu',0)),'engine':(root/'HYPERSTRATA_VERSION').read_text().strip(),
         'cuda':hyper_setup._cuda(),'environment':environment_hash(),'expert_seed':seeds,
         'protocol':[hat.digest(root/f) for f in ('HYPERSTRATA_SOURCE_SHA256.txt','terminal/hyper_intelligence.py','terminal/hyper_tune_evidence.py','tools/bench/native_matrix.py')]}
    if not raw['pci'] or not raw['ram']:raise ValueError('incomplete platform identity (RAM or PCI device)')
    return nm.ab.digest(raw),dict(shape=shapehash,exe=native,sha=raw['binary'],base=raw['config'],ctx=ctx,
        cpu=hardware,free_ram=memory.get('available_bytes'),model_bytes=sum(x[1] for x in shape['shards']),gpu=chosen,cfg=cfg,first_shard=shape['shards'][0][0])


def _map_file(state,src):
    return state/'tune'/'selections'/('base-'+hashlib.sha256(os.fsencode(str(src))).hexdigest()+'.json')


def _valid_saved(d, cache, ident, fp, candidate):
    import hyper_hardware as hat
    if cache.get('schema')!=SCHEMA or cache.get('fingerprint')!=fp:raise ValueError('strategy cache is stale')
    if not ID.fullmatch(str(candidate)):raise ValueError('unknown strategy ID')
    # Available memory is intentionally not an exact hash key (it changes each second).
    # Reject markedly tighter conditions rather than silently proposing a high-memory path.
    pre=cache.get('before_load',{})
    for k,current,slack in (('free_vram_mib',ident['gpu'].get('free_mib'),256),
                            ('free_ram_bytes',ident.get('free_ram'),2<<30)):
        original=pre.get(k)
        if type(current) is not int or type(original) is not int or current+max(slack,original//16)<original:
            raise ValueError('available RAM/VRAM is lower than the measured environment or unknown')
    choice=next((e for e in cache.get('strategies',[]) if e['id']==candidate),None)
    if not choice:raise ValueError('strategy is not on the current validated frontier')
    run=cache.get('run','')
    if not re.fullmatch('[a-f0-9]{32}',run):raise ValueError('invalid cached run ID')
    run_dir=(d/'runs'/run).resolve(strict=True)
    if not run_dir.is_relative_to((d/'runs').resolve(strict=True)):raise ValueError('invalid run path')
    path=run_dir/(candidate+'.json')
    if path.is_symlink() or not path.is_file() or hat.digest(path)!=choice.get('sha256'):raise ValueError('candidate changed since tuning')
    for stage in ('screen','confirm'):
        # Never accept a cache pointer after its evidence was removed or edited.
        evidence=run_dir/(stage+'-'+candidate+'.json')
        if evidence.is_symlink() or not evidence.is_file() or hat.digest(evidence)!=choice.get(stage+'_sha256'):
            raise ValueError('cached evidence missing or changed; retune')
    return path


def selected_config(root,state_dir,base_path,exe=None,*,include_source=False):
    """Serving hook. Read-only and fast if no explicit owner selection exists. Fail closed."""
    root,state,src=Path(root),Path(state_dir),Path(base_path).resolve()
    mp=_map_file(state,src)
    if not mp.is_file():return None
    try:
        selection=read(mp,16384); fp,ident=_fingerprint(root,src,exe)
        if selection.get('fingerprint')!=fp:return None
        cache=read(state/'tune'/'cache'/(fp+'.json'),2<<20)
        if selection.get('run')!=cache.get('run'):return None
        selected=_valid_saved(state/'tune',cache,ident,fp,selection['id'])
        if include_source:
            with selected.open('rb') as f:raw=f.read((8<<20)+1)
            if len(raw)>8<<20:return None
            expected=next(v['sha256'] for v in cache['strategies'] if v['id']==selection['id'])
            if hashlib.sha256(raw).hexdigest()!=expected:return None
            return selected,json.loads(raw.decode('utf-8-sig'))
        return selected
    except (OSError,ValueError,TypeError,KeyError):return None


class Stop(Exception):pass


class Session:
    def __init__(self,state,budget):
        self.d=private_dir(state/'tune');self.start=time.monotonic();self.deadline=self.start+budget
        self.uid=os.environ.get('HYPERSTRATA_TUNE_RUN_ID',uuid.uuid4().hex)
        if not re.fullmatch('[a-f0-9]{32}',self.uid):raise ValueError('invalid owner tune run ID')
        personal=private_dir(self.d/'runs')
        child=personal/self.uid;child.mkdir(mode=0o700,exist_ok=False)
        self.path=private_dir(child)
        self.s=dict(_idle(),run_id=self.uid,running=True,budget_s=budget);self.done=0
    def save(self,**kw):
        self.s.update(kw);self.s.update(updated_at=time.time(),elapsed_s=round(time.monotonic()-self.start,1))
        cli.atomic(self.d/'status.json',self.s)
    def check(self):
        if (self.path/'cancel.json').exists():raise Stop('Cancelled by owner.')
        if time.monotonic()>=self.deadline:raise Stop('Time budget reached. Incomplete evidence is not a strategy.')
    def matrix(self,root,src,exe,name,paths,*,baseline=False,full=False,sweep=False,variant=0,long_screen=False):
        self.check(); out=self.path/(name+'.json');log=self.path/(name+'.log')
        cmd=[sys.executable,str(root/'hyperstrata.py'),'perf-matrix','--exe',str(exe),'--config',str(src),'--output',str(out),
             '--pcie-link-samples','--repeats','3','--prompt-variant',str(variant),'--timeout',str(max(1,math.ceil(self.deadline-time.monotonic())))]
        if full or long_screen:cmd.append('--full')
        if not full:
            cmd.extend(('--focus','pp-2048','--focus','tg-256'))
            if long_screen:cmd.extend(('--focus','pp-32768'))
        if sweep:cmd.append('--context-sweep')
        if baseline:cmd.append('--baseline-only')
        else:
            cmd.append('--same-binary-control')
            for path in paths:cmd.extend(('--candidate-config',str(path)))
        from serve.winjob import start_contained
        self.save(message='Starting '+name,progress=None,total=None,completed=0,report=name)
        with log.open('xb') as f:
            p=start_contained(cmd,require_job=(os.name=='nt'),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                    cwd=root,**({'start_new_session':True} if os.name!='nt' else {}))
            try:
                lastsig=None;prev=0;heartbeat=0
                while p.poll() is None:
                    self.check();now=time.monotonic()
                    if now>=heartbeat:
                        heartbeat=now+3
                        try:
                            st=out.stat();sig=(st.st_size,st.st_mtime_ns)
                            if sig!=lastsig:
                                part=read(out);lastsig=sig;rows=part.get('rows',[])
                                # Total unknown during numerical checks; do not synthesize percent or ETA.
                                prev=len(rows);self.s['last_case']=rows[-1]['case'] if rows else None
                                if part.get('arms'):
                                    nr=part.get('planned_timed_requests')
                                    if isinstance(nr,int) and nr>0:
                                        self.s['total']=nr
                                        self.s['progress']=min(1.0,prev/nr)
                                        self.s['progress_scope']='timed rows only, excludes model loading and final quality checks'
                        except (OSError,ValueError,KeyError,TypeError):pass
                        self.save(completed=prev,message=f'{name}: {prev} timed requests completed; numerical checks counted separately.')
                    time.sleep(.35)
            finally:
                if p.poll() is None:
                    if os.name=='nt':p.kill() # owned Python's native children are bound to its kill-on-close Job.
                    else:
                        try:os.killpg(p.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                    p.wait(timeout=10)
        if not out.is_file():raise ValueError(f'{name} failed before first checkpoint (exit {p.returncode}); see {log}')
        r=read(out)
        if r.get('status')!='complete':raise ValueError(f'{name}: incomplete native run; see {log}')
        if p.returncode not in (0,2):raise ValueError(f'{name}: unexpected native matrix exit {p.returncode}; see {log}')
        return r,out


def _design(src,ident,m,folder,quick):
    """Features are proposed from observed transport/CPU work; no preset or loss of context."""
    import native_matrix as nm, hyper_perf400 as perf
    from strata_control import user_args
    base=ident['cfg'];args=user_args.merge(list(base['args']),user_args.capture(base))
    def parm(flag):
        try:return int(args[args.index(flag)+1])
        except (ValueError,IndexError):return None
    threads,pb=parm('--threads'),parm('--prompt-batch')
    choices=[]
    if not quick and (m.get('long_residual_h2d_bytes') or 0)+(m.get('long_residual_d2h_bytes') or 0)>512*1024**2:
        choices.append(('feature',['prefill-compact-scratch','prefill-resident-residual','prefill-partial-residual','prefill-residual-stage-loan'],
                        'Fresh 32768-token workload moved >512 MiB of residuals; try bounded three-tier residual staging.'))
    if (not quick and m.get('all_ready_target_argmax_supported') and (m.get('gpu_util_pct') or 0)>=80
            and m['decode_tps']<400 and '--no-draft' in args):
        choices.append(('feature',['target-argmax','target-argmax-shards'],
                        'Current engine advertised target argmax on each load; decode is below target and GPU utilization high.'))
    if (m.get('decode_swap_d2h_bytes') or 0)>64*1024**2:
        choices.append(('feature',['elastic-mirror'],'Decode returned expert pages to host; try retained host copies.'))
    if (m.get('prefill_h2d_bytes') or 0)>2*1024**3:
        choices.append(('feature',['prefill-pipeline'],'Fresh prefill transferred >2 GiB; try overlapping staging.'))
    if threads and threads>1 and m.get('cpu_used_cores') is not None:
        cap=int(ident['cpu'].get('available_logical') or ident['cpu'].get('logical') or threads)
        used=m['cpu_used_cores']
        n=min(cap,max(1,math.ceil(used)+1)) if used<threads*.85 else min(cap,threads+max(1,threads//5))
        if n!=threads:choices.append(('threads',n,f'Decode used {used:.1f} logical cores at {threads} configured threads.'))
    if pb and pb>256 and m.get('vram_peak_mib') and m['vram_peak_mib']/ident['gpu']['total_mib']>.75:
        choices.append(('prompt-batch',max(256,pb//2),'Sampled VRAM pressure exceeded 75%; try a smaller prompt slab.'))
    if (m.get('decode_h2d_bytes') or 0)>256*1024**2 and (m.get('cpu_used_cores') or 0)>1:
        choices.append(('feature',['cpu-overlap'],'Decode used host cores and transferred expert pages; try overlapping CPU and GPU.'))
    if threads and threads>=4 and m['repeat_spread']>.04:
        choices.append(('threads',max(1,threads-2),'Observed trial spread; leave execution capacity for staging.'))
    out=[]; seen=set()
    for kind,value,why in choices:
        id_='s-'+nm.ab.digest([kind,value])[:12]
        if id_ in seen:continue
        seen.add(id_);path=folder/(id_+'.json')
        row=dict(id=id_,reason=why,label=(' + '.join(value) if kind=='feature' else f'{kind} = {value}'),status='planned',metrics=None,knob=kind,value=value)
        try:
            if kind=='feature':perf.create_candidate(src,path,value)
            else:nm.tune_cfg(base,path,'--'+kind,value)
            row['sha256']=nm.ab.sha_file(path)
            if nm.shape(nm.ab.load(path),path)!=nm.shape(base,src):raise ValueError('candidate model binding changed')
        except (ValueError,OSError) as exc:row.update(status='skipped',reason=str(exc))
        out.append(row)
        if sum(x['status']=='planned' for x in out)>=(2 if quick else 5):break
    return out


def _refine(top,ident,src,path,rows):
    """One local refinement of a screened numeric neighbor; never mix unproven feature flags."""
    import native_matrix as nm
    from strata_control import user_args
    cfg=ident['cfg']
    args=user_args.merge(list(cfg['args']),user_args.capture(cfg))
    for e in top:
        if e['knob'] not in ('threads','prompt-batch'):continue
        flag='--'+e['knob']
        if flag not in args:continue
        original=int(args[args.index(flag)+1]); n=(original+e['value'])//2
        if n in (original,e['value']) or n<1:continue
        id_='s-'+nm.ab.digest([e['knob'],n])[:12]
        if any(x['id']==id_ for x in rows):continue
        p=path/(id_+'.json');nm.tune_cfg(cfg,p,flag,n)
        return dict(id=id_,reason='Intermediate value of a measured, quality-screened improving neighbor.',label=f'{e["knob"]} = {n}',
                    status='planned',metrics=None,knob=e['knob'],value=n,sha256=nm.ab.sha_file(p))
    return None


def _save_view(cache,selection):
    return dict(_idle(),phase='ready' if cache['strategies'] else 'no-strategy',completed=len(cache['candidates']),
                total=len(cache['candidates']),progress=1.0,elapsed_s=cache['elapsed_s'],message=cache['message'],
                run_id=cache['run'],base_scope=cache['base_scope'],candidates=cache['candidates'],strategies=cache['strategies'],
                selected=selection,baseline=cache['baseline'],mode=cache['mode'],updated_at=time.time())


def dispatch(args,root,state_dir):
    """All subprocess invocation lives here; no self-starts/HTTP ownership assumptions."""
    import hyper_hardware as hat, hyper_setup
    root,state=Path(root),Path(state_dir)
    def emit(obj):print(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
    if args.status:emit(load_public(state));return 0
    d=private_dir(state/'tune')
    if args.cancel:
        emit(cancel_run(state));return 0
    with owner_lease(d/'run.lock'):
        if args.reset:
            # Explicit source limits reset even if CUDA is offline or prior fingerprint has become stale.
            if args.config:
                source=Path(args.config).expanduser().resolve()
                scope=hashlib.sha256(os.fsencode(str(source))).hexdigest()
                _map_file(state,source).unlink(missing_ok=True)
                for path in (d/'cache').glob('*.json'):
                    try:obj=read(path,2<<20)
                    except (OSError,ValueError):continue
                    if obj.get('base_scope')==scope:path.unlink()
                if load_public(state).get('base_scope')==scope:cli.atomic(d/'status.json',_idle())
            else:
                for path in [*(d/'cache').glob('*.json'),*(d/'selections').glob('base-*.json')]:path.unlink()
                cli.atomic(d/'status.json',_idle())
            emit({'reset':True,'scope':'selected config' if args.config else 'all configs','reports_retained':True,'baseline_unchanged':True});return 0
        src=_src(args,state)
        fp,ident=_fingerprint(root,src,args.exe)
        cachepath=d/'cache'/(fp+'.json');pref=_map_file(state,src)
        if args.select or (args.auto and cachepath.is_file()):
            if not cachepath.is_file():raise ValueError('no measured strategies for this exact configuration')
            cache=read(cachepath,2<<20)
            if cache.get('fingerprint')!=fp or cache.get('schema')!=SCHEMA:raise ValueError('cached tuning schema/identity differs')
            if args.select:
                chosen=_valid_saved(d,cache,ident,fp,args.select)
                cli.atomic(pref,dict(schema=1,id=args.select,fingerprint=fp,run=cache['run']))
                cli.atomic(d/'status.json',_save_view(cache,args.select))
                emit(dict(selected=args.select,config=str(chosen),default_for=str(src),measured_scope='native single stream; not HTTP or 400/10000 qualification'));return 0
            for row in cache['strategies']:_valid_saved(d,cache,ident,fp,row['id'])
            sel=read(pref,16384) if pref.is_file() else {}
            selected=sel.get('id') if sel.get('fingerprint')==fp and sel.get('run')==cache.get('run') and sel.get('id') in {s['id'] for s in cache['strategies']} else None
            view=_save_view(cache,selected);cli.atomic(d/'status.json',view);emit(view);return 0
        budget=args.budget if args.budget is not None else (10800 if args.full else 1800)
        if not 30<=budget<=86400:raise ValueError('budget must be 30..86400 seconds')
        if args.context_sweep and not args.full:raise ValueError('--context-sweep requires --full')
        session=Session(state,budget);quick=not args.full
        try:
            session.save(phase='hardware',base_scope=hashlib.sha256(os.fsencode(str(src))).hexdigest(),message='Inspecting local hardware; no model loaded.')
            hardware=hyper_setup.discover(root,ident['exe'])
            # This copy calibration is explicit-tune-only. Never pass it off as kernel DRAM traffic/peak.
            from statistics import median
            source=bytearray(b'X'*(32<<20));dest=bytearray(len(source));samples=[]
            for _ in range(3):
                session.check();t=time.perf_counter_ns()
                for _ in range(4):dest[:]=source
                ns=time.perf_counter_ns()-t
                if ns>0:samples.append(4*len(source)*1e9/ns)
            del source,dest
            hardware['host_buffer_copy_Bps']=median(samples) if len(samples)==3 else None
            session.check()
            from gguf_reader import GGUFFile
            session.save(phase='model',message='Reading actual GGUF metadata and split-file binding.')
            meta=GGUFFile(Path(ident['first_shard'])).metadata
            if meta.get('general.architecture')!='nemochonk':
                raise ValueError('No validated native adaptive evaluator for this model/backend; unchanged.')
            from hyper_loader import inspect_model
            inv=inspect_model(ident['first_shard'])
            model=dict(architecture=meta['general.architecture'],file_type=meta.get('general.file_type'),
                       quantization=inv.get('quantization'),shape=inv.get('shape'),tensor_types=inv.get('tensor_types'),
                       active_parameters=meta.get('general.active_parameter_count'),bytes=ident['model_bytes'],
                       kv_bytes_measured=None,configured_context=ident['ctx'])
            cli.atomic(session.path/'inventory.json',dict(hardware=hardware,model=model))
            session.save(phase='baseline',message='Measuring current build with original config.',model=model)
            long_screen=not quick and ident['ctx']>=32768+8
            report,_=session.matrix(root,src,ident['exe'],'baseline',[],baseline=True,long_screen=long_screen)
            base=audit(report,'A',ident['base'],ident['base'],ident['sha'],ident['shape'],ident['ctx'],long_screen=long_screen)
            session.save(phase='analysis',baseline=base,message='Analyzing measured transfer volume, CPU work and memory pressure.')
            session.check(); design=_design(src,ident,base,session.path,quick)
            session.save(phase='search',candidates=design,message='Comparing isolated hypotheses to the same executable.')
            def compare(e,confirm=False):
                stage='confirm' if confirm else 'screen'; id_=e['id']
                e.update(status='confirming' if confirm else 'screening')
                session.save(phase='confirmation' if confirm else 'screen',current=id_,candidates=design)
                try:
                    r,file=session.matrix(root,src,ident['exe'],stage+'-'+id_,[session.path/(id_+'.json')],
                       full=confirm,sweep=confirm and args.context_sweep,variant=1 if confirm else 0,long_screen=not confirm and long_screen)
                    measured=audit(r,'B1',e['sha256'],ident['base'],ident['sha'],ident['shape'],ident['ctx'],confirm,
                                   expected_features=e['value'] if e['knob']=='feature' else (),knob=e['knob'],value=e['value'],long_screen=not confirm and long_screen)
                    if confirm:
                        # Independent alternate-corpus validation. For the reported standard axes,
                        # a retained improvement must repeat across both cohorts, not just one fast sample.
                        prior=e['metrics']['delta_pct'];new=measured['delta_pct']
                        common=[]
                        for k,sign in (('prefill_tps',1),('fresh_32768_tps',1),('decode_tps',1),('ttft_ms',-1)):
                            if k in prior and k in new and min(sign*prior[k],sign*new[k])>=3:common.append(k)
                        if not common:raise ValueError('no repeated >=3% gain on headline axes across both corpora')
                        e['repeatable_advantages']=common
                    e.update(status='confirmed' if confirm else 'screened',metrics=measured)
                    e[stage+'_sha256']=hat.digest(file)
                except (ValueError,OSError,KeyError,TypeError) as exc:
                    e.update(status='rejected',reason=str(exc)[:800])
                session.save(candidates=design)
            for e in design:
                if e['status']=='planned':compare(e)
            good=[e for e in design if e['status']=='screened']
            good.sort(key=lambda e:max(e['metrics']['delta_pct'][k] for k in ('decode_tps','prefill_tps')),reverse=True)
            if good and not quick:
                finer=_refine(good,ident,src,session.path,design)
                if finer:
                    design.append(finer);compare(finer)
                    if finer['status']=='screened':good.append(finer)
            for e in good:compare(e,True)
            session.check()
            if _fingerprint(root,src,args.exe)[0]!=fp:raise ValueError('machine/config/weights/seed changed during run; no saved results')
            for e in design:
                if e['status']=='confirmed' and hat.digest(session.path/(e['id']+'.json'))!=e['sha256']:
                    raise ValueError('candidate changed during run')
            strategies=[]
            for e in pareto([x for x in design if x['status']=='confirmed']):
                m=e['metrics']; delta=m['delta_pct']
                strategies.append(dict(id=e['id'],label=e['label'],metrics=m,config=str(session.path/(e['id']+'.json')),
                    advantages=e['repeatable_advantages'],tradeoffs={k:v for k,v in delta.items() if (k.endswith('_tps') and v<0) or (not k.endswith('_tps') and v>0)},
                    scope='native text; measured contexts only, not production/API qualification',scenario=' / '.join(e['repeatable_advantages']),
                    sha256=e['sha256'],screen_sha256=e['screen_sha256'],confirm_sha256=e['confirm_sha256']))
            cache=dict(schema=SCHEMA,run=session.uid,base_scope=session.s['base_scope'],fingerprint=fp,before_load={'free_vram_mib':ident['gpu'].get('free_mib'),'free_ram_bytes':ident.get('free_ram')},mode='quick' if quick else 'full',baseline=base,
                       candidates=design,strategies=strategies,elapsed_s=round(time.monotonic()-session.start,1),
                       message=f'{len(strategies)} independently confirmed strategies. No automatic selection.')
            cli.atomic(cachepath,cache);view=_save_view(cache,None)
            # New result requires a new owner choice, never silently keep an old ID.
            pref.unlink(missing_ok=True)
            cli.atomic(d/'status.json',view);emit(view);return 0
        except (Stop,KeyboardInterrupt) as exc:
            session.save(phase='stopped',running=False,progress=None,message=str(exc) or 'Interrupted. Baseline unchanged.')
            emit(session.s);return 130
        except (OSError,ValueError,RuntimeError,KeyError,TypeError,subprocess.SubprocessError) as exc:
            session.save(phase='error',running=False,progress=None,message=str(exc)[:900])
            emit(session.s);return 2
