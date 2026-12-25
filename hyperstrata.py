#!/usr/bin/env python3
"""HyperStrata local host CLI. Never installs/downloads engines, dependencies or weights."""
import argparse
import contextlib
import hashlib
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
TERMINAL=ROOT/'terminal'
sys.path[:0]=[str(TERMINAL),str(TERMINAL/'tools')]
import hyper_cli_state as cli_state
import hyper_hardware as hat
import hyper_vision
import hyper_model_import
from hyper_native_identity import require_native_build_info, executable_build_info, verify_receipt
from strata_control.engine_identity import is_poly_native

def read(path):
    with Path(path).open(encoding='utf-8-sig') as f:return json.load(f)
def dump(data):
    print(json.dumps(data,ensure_ascii=False,indent=2))
def resolve(p,base):
    p=Path(p).expanduser()
    return (p if p.is_absolute() else base/p).resolve()
def native(name,explicit=None,optional=False):
    key={'hyperstrata':'HYPERSTRATA_EXE','hyperstrata-quantize':'HYPERSTRATA_QUANTIZER','hyperstrata-inspect':'HYPERSTRATA_INSPECTOR','hyperstrata-gpu-probe':'HYPERSTRATA_GPU_PROBE'}[name]
    specified=explicit or os.environ.get(key)
    suffix='.exe' if os.name=='nt' else ''
    dirs=[TERMINAL/'engine-hyper',ROOT/'bin',ROOT/'build',ROOT/'build'/'Release',ROOT]
    for base in [ROOT,ROOT/'engine']:
        for d in sorted(base.glob('build*')):
            if d.is_dir():dirs.extend([d,d/'Release',d/'bin',d/'bin'/'Release'])
    paths=[Path(specified).expanduser()] if specified else [d/(name+suffix) for d in dirs]
    # Automatic native selection is limited to the receipt-bound successful
    # install, or a single receipt-bound direct build. Never choose an older
    # executable merely because its directory sorts first.
    candidates=[]
    for p in paths:
        if p.name.lower() not in (name,name+'.exe'):continue
        if not p.is_file() or (os.name!='nt' and not os.access(p,os.X_OK)):continue
        p=p.resolve()
        if name=='hyperstrata' and os.name=='nt' and p==(ROOT/'hyperstrata.exe').resolve():
            if specified:raise ValueError('the top-level hyperstrata.exe is the CLI, not an inference binary; select terminal/engine-hyper/hyperstrata.exe')
            continue
        if name!='hyperstrata':return p  # helpers have independent protocols
        if specified:
            verify_receipt(p,required=p.parent==(TERMINAL/'engine-hyper').resolve())
            return p
        if p.parent==(TERMINAL/'engine-hyper').resolve():
            try:verify_receipt(p,required=True)
            except ValueError:
                if optional:return None
                raise
            return p
        if p not in candidates:
            try:record=verify_receipt(p)
            except ValueError:continue
            if record is not None:candidates.append(p)
    if len(candidates)==1:return candidates[0]
    if optional and not specified:return None
    if len(candidates)>1:raise ValueError('Multiple receipt-bound native builds found; select the exact --exe path.')
    raise ValueError(f'{name} not found/built or lacks a current build receipt (build this checkout or specify the matching direct-CMake binary with {key}).')

def default_state():
    return cli_state.state_path()
def doctor(a):
    from importlib.util import find_spec
    try:
        primary=native('hyperstrata',a.exe)
        problem=None
    except ValueError as exc:
        primary=None;problem=str(exc)
    dev=hat.inventory(primary,ROOT)
    dev['tools']={name:bool(native(name,optional=True)) for name in ('hyperstrata-quantize','hyperstrata-inspect','hyperstrata-gpu-probe')}
    dev['vision_readers']={k:str(v) if v else None for k,v in hyper_vision.available_readers(primary or TERMINAL/'engine-hyper'/'hyperstrata',ROOT).items()}
    dev['native_selection_problem']=problem
    dev['server_python']={'executable':sys.executable,'version':sys.version.split()[0],
                          'modules':{name:find_spec(name) is not None for name in ('jinja2','regex','tokenizers')}}
    if a.json:dump(dev)
    else:
        print(f"CPU: {dev['cpu']['name']} | physical cores: {dev['cpu']['physical_cores']} | logical: {dev['cpu']['logical']} | available to process: {dev['cpu']['available_logical']}")
        r=dev['ram'];print('RAM:',r['total_bytes'],'bytes total;',r['available_bytes'],'bytes available')
        for d in dev['nvidia']['devices']:print(f"NVIDIA {d['index']}: {d['name']}, driver {d['driver']}, {d['vram_bytes']} bytes VRAM, SM {d['compute_capability']}")
        if dev['nvidia']['status']=='unavailable':print('NVIDIA: unavailable:',dev['nvidia']['reason'])
        print('Native engine:',dev['native']['sha256'] or problem or 'no usable receipt');
        print('Server Python:',sys.executable,'|',', '.join(k+(' present' if ok else ' missing') for k,ok in dev['server_python']['modules'].items()));print('Native helpers:',dev['tools']);print('Vision readers:',dev['vision_readers'])
    return 0
def autotune(a):
    host=hat.inventory(native('hyperstrata',a.exe,optional=True),ROOT)
    if a.device<0:raise ValueError('device cannot be negative')
    profile=hat.calibrate(host,a.scratch_dir or tempfile.gettempdir(),a.size_mib,a.repeats)
    probe=native('hyperstrata-gpu-probe',a.gpu_probe,optional=True)
    stats=hat.gpu_calibrate(probe,a.device)
    profile['native_gpu_probe']={'binary_sha256':hat.digest(probe) if probe else None,'result':stats}
    if stats['available']:
        m=profile['measurements']
        m['gpu_memory_bandwidth']={'status':'measured','type':'D2D copy payload','unit':'GB/s',**stats['d2d_payload_GB_s']}
        m['pcie_bandwidth']={'status':'measured','type':'pinned host/device copy payload','unit':'GB/s','H2D':stats['pinned_h2d_GB_s'],'D2H':stats['pinned_d2h_GB_s']}
        m['kernel_latency']={'status':'measured','type':'tiny queued kernel per launch, device events','unit':'us',**stats['tiny_kernel_device_us_per_launch']}
    dest=Path(a.output) if a.output else default_state()/'profiles'/('hat-'+str(time.time_ns())+'.json')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('x',encoding='utf-8') as f:json.dump(profile,f,ensure_ascii=False,indent=2);f.write('\n')
    print(dest.resolve());return 0

def scan(a):
    dirs=[TERMINAL,*cli_state.config_dirs(default_state()),*map(Path,getattr(a,'config_dir',None) or [])]
    # The explicitly chosen existing server venv is also an installed profile source.
    py=os.environ.get('HYPERSTRATA_PYTHON')
    if py:
        v=Path(py).expanduser().parent.parent
        if v.name=='.venv' and (v/'pyvenv.cfg').is_file():dirs.append(v.parent)
    paths=sorted({p.resolve() for d in dirs for p in d.glob('strata-*.json') if p.is_file()})
    result=[]
    for p in paths:
        try:
            c=read(p)
            if isinstance(c,dict) and isinstance(c.get('args'),list) and c.get('exe'):result.append((p,c))
        except (ValueError,OSError):pass
    return result
def model_path(c,default):
    opts=c.get('args') or []
    if '--model' in opts[:-1]:return resolve(opts[opts.index('--model')+1],resolve(c.get('cwd') or default,default))
    return None

def native_tokenizer(value):
    tok=Path(value).expanduser().resolve()
    if not (all((tok/n).is_file() for n in ('vocab.json','tokenizer.json','token_type.json','chat_template.jinja')) and
            any((tok/n).is_file() for n in ('merges.json','merges.txt'))):
        raise ValueError('supply the paired native tokenizer directory (vocab, token_type, tokenizer, merges and chat_template)')
    return tok

def choose(a,tmp):
    explicit=a.config or (os.environ.get('HYPERSTRATA_CONFIG') if not a.model else None)
    value=a.model
    if explicit and value:raise ValueError('select either --config or a model ID/GGUF, not both')
    if explicit:
        path=Path(explicit).expanduser().resolve()
        a._origin_config=path
        return read(path),path.parent,path.stem
    options=scan(a)
    if value:
        vp=Path(os.path.abspath(Path(value).expanduser()))
        picked=[(p,c) for p,c in options if value.casefold() in (p.stem.casefold(),str(c.get('model_name','')).casefold()) or model_path(c,p.parent)==vp.resolve()]
        if len(picked)>1 and all(c==picked[0][1] for _,c in picked):picked=picked[:1]
        is_reference=value.startswith('hf://') or vp.is_file() or vp.is_dir()
        if not picked and is_reference:
            from hyper_loader import resolve_gguf
            vp,info=getattr(a,'_resolved',None) or resolve_gguf(value,cache_dir=default_state()/'metadata')
            vp=Path(vp);arch=info['architecture']
            from serve.models import BACKENDS
            if arch not in BACKENDS:raise ValueError(f'no native server path for {arch!r}; use info MODEL for supported operations')
            if a.tokenizer or info.get('tokenizer_dir'):
                tok=native_tokenizer(a.tokenizer or info['tokenizer_dir'])
            else:
                from strata_tokenizer import extract
                extract(str(vp),str(tmp));tok=tmp/'tokenizer'
                if not (tok/'chat_template.jinja').is_file():
                    if arch=='nemochonk':shutil.copyfile(TERMINAL/'serve'/'mistral_nemochonk.jinja',tok/'chat_template.jinja')
                    else:raise ValueError('GGUF has no embedded chat template; pass an installed --config or matching external tokenizer')
            c={'args':['--model',str(vp)],'cwd':str(TERMINAL),'tokenizer':str(tok),'model_name':vp.stem,'arch':arch}
            from hyper_setup import plan_model
            plan=plan_model(ROOT,default_state(),vp,c,profile=getattr(a,'tune_profile',None) or 'auto',exe=getattr(a,'_active_exe',None) or native('hyperstrata',a.exe),metadata=info)
            for w in plan.get('warnings',[]):print('Setup:',w,file=sys.stderr)
            # Do not silently attach an unrelated projector solely because one happens to be nearby.
            a._origin_model=vp
            return plan['config'],TERMINAL,vp.stem
    else:picked=options
    if len(picked)!=1:raise ValueError('expected one installed model; use models, --config PATH or a model file. Matches: '+(', '.join(p.stem for p,c in picked) or 'none'))
    p,c=picked[0];a._origin_config=p
    return c,p.parent,p.stem

def managed(src,base,tmp,exe,name,*,state_mode="isolated",stack=None):
    if not isinstance(src,dict) or not isinstance(src.get('args'),list) or not all(isinstance(s,str) for s in src['args']):
        raise ValueError('expected a native run config with string args')
    if src.get('exe') and not is_poly_native(src['exe']):raise ValueError('this config targets another engine family; refusing to replace it')
    c=dict(src);cwd=resolve(src.get('cwd') or base,base)
    if not cwd.is_dir():raise ValueError('native working directory is missing')
    if not c.get('tokenizer'):raise ValueError('missing installed tokenizer; use run MODEL.gguf or an installed config')
    tok=resolve(c['tokenizer'],cwd)
    if not (tok/'vocab.json').is_file():raise ValueError('installed tokenizer vocab.json not found; refusing byte-tokenizer fallback')
    c.update(exe=str(exe),cwd=str(cwd),tokenizer=str(tok),model_name=c.get('model_name') or name,log=str(tmp/'native.log'),open_browser=False,switch_on_request=False)
    if os.name=='nt' and os.environ.get('CUDA_PATH'):
        toolkit=Path(os.environ['CUDA_PATH'].strip('"'))
        if toolkit.is_absolute() and (toolkit/'bin'/'nvcc.exe').is_file():
            existing=c.get('lib_dirs') or []
            if not isinstance(existing,list):raise ValueError('lib_dirs must be an array of local directories')
            dirs=list(dict.fromkeys([str(p.resolve()) for p in (toolkit/'bin'/'x64',toolkit/'bin') if p.is_dir()]+[str(resolve(x,cwd)) for x in existing]))
            c['lib_dirs']=dirs
    c['env']=dict(c.get('env') or {})
    if state_mode=='configured':
        # Explicit: use configured writable caches/profile directly, as upstream does.
        # Neither the source JSON nor any GGUF is changed by the wrapper.
        return c
    state=None
    if state_mode=='profile':
        import hyper_expert_state
        stream_args=[x for key in ('args','args_written','user_args') for x in (src.get(key) or []) if isinstance(x,str)]
        if (src.get('expert_profile_save') or any(x.split('=',1)[0] in ('--expert-profile','--expert-profile-save') for x in stream_args)):
            state=hyper_expert_state.acquire(stack,default_state(),src,cwd,Path(exe))
    for k in ('cache_dir','pin_dir','conversation_cache_dir','conversation_cache_disk_dir','shared_prefix_dir','slot_save_path'):
        if c.get(k):
            d=tmp/k;d.mkdir(exist_ok=True);c[k]=str(d)
    flags={'--expert-profile':'expert-profile','--expert-profile-save':'expert-profile-save','--pin-dir':'pin','--conversation-cache-dir':'conversation','--shared-prefix-dir':'shared-prefix','--conversation-cache-disk-dir':'conv-disk'}
    old_lut=c['env'].get('STRATA_COLD_LUT_CACHE',os.environ.get('STRATA_COLD_LUT_CACHE','auto'))
    c['env']['STRATA_COLD_LUT_CACHE']='off' if old_lut=='off' else str(tmp/'cold-lut.bin')
    private={}
    def destination(opt,old):
        key=(opt,old)
        if key in private:return private[key]
        dest=tmp/(flags[opt]+'-'+str(len(private)))
        if opt in ('--expert-profile','--expert-profile-save'):
            if state is not None:
                dest=hyper_expert_state.seed_into(state,opt,old)
            elif old.is_file():
                shutil.copyfile(old,dest)
        else:
            dest.mkdir()
        private[key]=str(dest)
        return private[key]
    if c.get('expert_profile_save'):
        c['expert_profile_save']=destination('--expert-profile-save',resolve(c['expert_profile_save'],cwd))
    for k in ('args','args_written','user_args'):
        if not isinstance(c.get(k),list):continue
        args=c[k]=list(c[k]);i=0
        while i<len(args):
            opt,sep,tok=args[i].partition('=')
            if opt=='--cold-lut-cache':
                if not sep and i+1==len(args):raise ValueError('missing cold LUT cache path')
                val=tok if sep else args[i+1];new='off' if val=='off' else str(tmp/'cold-lut.bin')
                if sep:args[i]=opt+'='+new
                else:args[i+1]=new;i+=1
            if opt in flags:
                if not sep and i+1==len(args):raise ValueError('missing value after '+opt)
                target=destination(opt,resolve(tok if sep else args[i+1],cwd))
                if sep:args[i]=opt+'='+target
                else:args[i+1]=target;i+=1
            i+=1
    return c

def apply_policy(a,cfg,*,source_digest=None):
    if a.policy=='balanced':
        import hyper_perf400
        from strata_control import user_args
        effective=user_args.merge(list(cfg.get('args') or []),user_args.capture(cfg))
        if (cfg.get('perf400_trial') or hyper_perf400.inherited_trials(cfg.get('env') or {}) or
                any(t in hyper_perf400.HSD_FLAGS for t in effective)):
            raise ValueError('the default launch uses the original baseline, not a PERF400 trial. Pass the original no-MTP --config or explicitly choose --policy custom to evaluate this candidate.')
        return
    if a.policy=='custom':
        if not a.config:raise ValueError('custom requires an explicit --config')
        return
    if a.policy in ('maximum-performance','perf400'):
        if not a.config or not getattr(a,'qualification',None) or getattr(a,'also_config',None):
            raise ValueError('maximum-performance requires exactly one explicit --config and a matching --qualification A/B JSON')
        # The A/B samples native single-request decode; do not silently apply that result to batched serving.
        if cfg.get('parallel',1) != 1:raise ValueError('maximum-performance needs the exact single-slot config (parallel: 1) used for decode qualification')
        sys.path.insert(0,str(ROOT/'tools'/'bench'))
        import nemo_decode_ab as bench
        import hyper_qualification as q
        current=q.bind(bench,ROOT,Path(a.config).expanduser().resolve(),cfg['exe'])
        # The selected config was parsed before managed() staged its private files. Bind
        # what this launch actually selected/copied, not a later mutable source read.
        if source_digest is None or source_digest!=current['config_sha256']:
            raise ValueError('candidate config changed while preparing launch; retry with the measured config')
        if cfg.get('expert_profile_save'):
            raise ValueError('qualified launch requires a fixed explicit expert profile seed, not expert_profile_save substitution')
        from strata_control import user_args
        effective={**cfg,'args':user_args.merge(list(cfg['args']),user_args.capture(cfg))}
        staged_seed=bench.local_path(bench.argval(effective,'--expert-profile'),Path(cfg['cwd']))
        if (hat.digest(staged_seed) if staged_seed.is_file() else None)!=current['expert_profile_sha256']:
            raise ValueError('staged expert profile differs from qualification seed; retry with the measured seed')
        if current['native_cwd_sha256']!=q.signature(os.path.normcase(str(Path(cfg['cwd']).resolve()))):
            raise ValueError('candidate cwd and benchmark cwd differ; set an explicit absolute cwd')
        try:
            measured=read(a.qualification)
            if a.policy=='perf400' or current.get('required_native_paths') or cfg.get('perf400_trial'):
                import perf400_gates
                q.check_joint(bench,perf400_gates,measured,current)
                q.check_native_goals(bench,measured,current,a.config,getattr(a,'native_qualification',None))
            else:q.check(bench,measured,current)
        except (KeyError,TypeError,IndexError) as e:raise ValueError('malformed or incomplete qualification report') from e
        cfg['parallel']=1;cfg['trace_events']=False
        cfg['env'].update({k:'0' for k in bench.PROFILE_KEYS})
        return
    if a.policy=='ultra-low-memory':
        raise ValueError('no hardware-qualified automatic Ultra Low Memory policy shipped: choose your explicitly tested context/budget config with --policy custom')
    if a.policy=='maximum-quality':
        # The input GGUF is not requantized. Disable supported speculative generation paths.
        cfg.update(drafting='off',mtp=False)
        cfg.setdefault('env',{})['HYPERSTRATA_HAQ_BINDING']=''
        import hyper_perf400
        cfg['env'].update({k:'0' for k in hyper_perf400.FEATURES.values()})
        cfg['env']['HYPERSTRATA_HKS_PROFILE']=''
        from strata_control import drafting
        for key in ('args','args_written','user_args'):
            if not isinstance(cfg.get(key),list):continue
            base=drafting.strip_mtp_flags(drafting.strip_draft_flags(cfg[key]))
            out=[];it=iter(base)
            for x in it:
                if x in ('--lookup','--draft-fallback'):next(it,None)
                elif x not in ({'--no-draft'} | hyper_perf400.HSD_FLAGS):out.append(x)
            cfg[key]=out+['--no-draft','--lookup','0']
        return
    raise ValueError('unknown policy')

@contextlib.contextmanager
def child(cmd,cwd,env,log_to_stderr=False):
    from serve import winjob
    proc=winjob.start_contained(cmd,require_job=os.name=='nt',cwd=cwd,env=env,stdin=subprocess.PIPE,stdout=sys.stderr if log_to_stderr else None,start_new_session=os.name!='nt')
    try:
        yield proc
    finally:
        try:
            if proc.stdin:proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=45)  # owner-fd shutdown includes native profile save
        except subprocess.TimeoutExpired:
            if os.name=='nt':
                # The venv redirector can be stopped while its interpreter is
                # still alive. Terminate our contained tree, not just its PID.
                if not winjob.terminate():
                    proc.terminate()
            else:
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if os.name=='nt':proc.kill()
                else:
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                proc.wait(timeout=10)
        finally:
            if os.name=='nt':winjob.terminate()  # only this wrapper's job
def run_server(a):
    # Preserve the old lifecycle for API clients. A web measurement is an explicit
    # service-owner handoff, never a 2nd GPU child under the running model.
    from hyper_tune_handoff import Maintenance
    previous=None
    try:
        while True:
            current=Maintenance()
            try:
                result=_run_server_once(a,current)
                if not current.request:return result
                if previous:previous.close()
                previous=current
                current.execute(ROOT)
                a.port=int(current.return_url.split(':')[-1].strip('/'))
                a.open_console=False;a.lazy=True  # user explicitly unloaded before tuning; do not reload on resume
                print('Restoring previous API on '+current.return_url,flush=True)
            finally:
                if previous is not current:current.close()
    finally:
        if previous:previous.close()

def _run_server_once(a,maintenance):
    from importlib.util import find_spec
    missing=[name for name in ('jinja2','regex') if find_spec(name) is None]
    if missing:
        raise ValueError('server dependencies unavailable ('+', '.join(missing)+') in '+sys.executable+'; set HYPERSTRATA_PYTHON to the full path of the existing working server interpreter. No packages were installed.')
    exe=native('hyperstrata',a.exe);a._active_exe=exe
    qualified=a.policy in ('maximum-performance','perf400')
    if qualified and getattr(a,'fast_host',False):
        raise ValueError('--fast-host is not included in the existing native qualification; evaluate it separately with --policy custom.')

    def state_mode(src):
        # Original no-MTP configs keep their seed even with --policy custom.
        # Trial and qualified configurations reproduce the benchmark's initial seed.
        mode=a.state_mode or ('isolated' if qualified or src.get('perf400_trial') else 'profile')
        if qualified and mode!='isolated':raise ValueError('qualified launch requires --state-mode isolated (original benchmark seed)')
        return mode
    from hyper_owned_state import private_dir, owner_lease
    with contextlib.ExitStack() as stack, tempfile.TemporaryDirectory(prefix='hyperstrata-') as name:
        if not a.allow_concurrent:
            stack.enter_context(owner_lease(default_state()/'launch.lock'))
        tmp=private_dir(Path(name))
        source_digest=None
        handpicked=None
        if qualified:
            if not a.config or a.model:
                raise ValueError('qualified launch needs one explicit --config and no positional model')
            path=Path(a.config).expanduser().resolve()
            source_bytes=path.read_bytes()
            src,base,id_=json.loads(source_bytes.decode('utf-8-sig')),path.parent,path.stem
            source_digest=hashlib.sha256(source_bytes).hexdigest()
        else:
            src,base,id_=choose(a,tmp)
            # Never apply a selection on top of a user override, a differently
            # quantized model, a different binary, or a separately qualified policy.
            if (a.config and a.policy=='balanced' and not a.tune_profile and not a.also_config and
                not a.context and not a.tokenizer and not a.fast_host and not a.qualification and
                not a.native_qualification and not a.state_mode and not getattr(a,'short_benchmark',False)):
                from hyper_intelligence import selected_config
                picked=selected_config(ROOT,default_state(),Path(a.config),exe=exe,include_source=True)
                if picked:
                    handpicked,src=picked;base=Path(handpicked).parent
                    print('Using explicitly selected measured strategy '+Path(handpicked).stem+
                          ' (local native evidence, not a 400/10000 qualification).',file=sys.stderr)
            if getattr(a,'tune_profile',None) and getattr(a,'_origin_config',None):
                from hyper_setup import plan_model
                from hyper_loader import inspect_model
                vp=model_path(src,base)
                if not vp:raise ValueError('tuning this config requires an explicit --model path in its native args')
                info=inspect_model(vp,cache_dir=default_state()/'metadata')
                plan=plan_model(ROOT,default_state(),vp,src,profile=a.tune_profile,exe=exe,metadata=info)
                src=plan['config']
                for w in plan.get('warnings',[]):print('Setup:',w,file=sys.stderr)
        if getattr(a,'tokenizer',None):
            if qualified:raise ValueError('--tokenizer override invalidates qualification')
            src={**src,'tokenizer':str(native_tokenizer(a.tokenizer))}
        cfg=managed(src,base,tmp,exe,id_,state_mode=('isolated' if handpicked else state_mode(src)),stack=stack)
        executable_build_info(exe,lib_dirs=[resolve(d,Path(cfg['cwd'])) for d in (cfg.get('lib_dirs') or [])])
        if getattr(a,'no_console',False):cfg['console_enabled']=False
        if getattr(a,'lazy',False):cfg['lazy_load']=True
        if qualified and cfg.get('lazy_load') is True:
            raise ValueError('qualified launch requires a model-ready start; --lazy changes startup semantics')
        if a.context is not None:
            if a.policy in ('maximum-performance','perf400'):raise ValueError('context override invalidates qualification')
            from strata_control import user_args
            mine=user_args.capture(cfg)
            override=['--max-context',str(a.context)]
            cfg['args']=user_args.merge(cfg['args'],override)
            cfg['args_written']=list(cfg['args'])
            cfg['user_args']=user_args.merge(mine,override)
            cfg['context']=a.context
        if a.policy in ('maximum-performance','perf400') and any(v is not None for v in (a.mmproj,a.vision_mode,a.vision_tokens,a.vision_threads,a.vision_exe)):
            raise ValueError('vision override invalidates qualification')
        hyper_vision.configure(cfg,ROOT,mmproj=a.mmproj,mode=a.vision_mode,tokens=a.vision_tokens,threads=a.vision_threads,explicit_reader=a.vision_exe)
        if handpicked:
            import copy
            measured=copy.copy(a);measured.policy='custom';apply_policy(measured,cfg)
        else:apply_policy(a,cfg,source_digest=source_digest)
        cf=tmp/'strata-active.json';cf.write_text(json.dumps(cfg),encoding='utf-8')
        used_names={cfg['model_name']}
        for index,path in enumerate(a.also_config or []):
            path=path.resolve();stage=tmp/('runtime-'+str(index));stage.mkdir()
            alternate=read(path);other=managed(alternate,path.parent,stage,exe,path.stem,state_mode=state_mode(alternate),stack=stack)
            if other['model_name'] in used_names:raise ValueError('duplicate model_name in --also-config')
            hyper_vision.configure(other,ROOT)
            apply_policy(a,other);used_names.add(other['model_name'])
            (tmp/('strata-alternate-'+str(index)+'.json')).write_text(json.dumps(other),encoding='utf-8')
        port=a.port if a.port is not None else (0 if a.cmd=='run' else int(cfg.get('port') or 8080))
        if not 0<=port<=65535:raise ValueError('port must be 0..65535')
        occupied={port} if port else set()
        if not a.allow_concurrent:occupied.add(int(cfg.get('port') or 8080))
        for test in occupied:
            if test>0:
                with socket.socket() as sock:
                    sock.settimeout(.25)
                    if sock.connect_ex(('127.0.0.1',test))==0:raise ValueError(f'port {test} is already occupied; left its owner alone')
        ready=tmp/'ready.json'
        cmd=[sys.executable,str(TERMINAL/'serve'/'server.py'),'--engine','strata','--config',str(cf),'--host','127.0.0.1','--port',str(port),'--offline','--owner-fd','0','--ready-file',str(ready)]
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',STRATA_KEEP_LEFTOVERS='1',STRATA_NO_PRESET='1',STRATA_OWNER_ATTEST_KEY=secrets.token_hex(32),HYPERSTRATA_REQUIRE_NATIVE_BUILD='1')
        for var in ['HYPERSTRATA_ORIGIN_ID','HYPERSTRATA_ORIGIN_CONFIG','HYPERSTRATA_ORIGIN_MODEL']:
            env.pop(var,None)
        env['HYPERSTRATA_ORIGIN_ID']=cfg['model_name']
        if qualified or getattr(a,'_origin_config',None):
            env['HYPERSTRATA_ORIGIN_CONFIG']=str(Path(a.config).resolve() if qualified else a._origin_config)
        elif getattr(a,'_origin_model',None):env['HYPERSTRATA_ORIGIN_MODEL']=str(a._origin_model)
        for var in ('HYPERSTRATA_TUNE_REQUEST','HYPERSTRATA_TUNE_URL','HYPERSTRATA_TUNE_EXE','HYPERSTRATA_ACTIVE_STRATEGY'):
            env.pop(var,None)
        if handpicked:env['HYPERSTRATA_ACTIVE_STRATEGY']=Path(handpicked).stem
        if (a.cmd=='serve' and not a.no_console and not a.allow_concurrent and not qualified and
            env.get('HYPERSTRATA_ORIGIN_CONFIG') and cfg.get('console_enabled',True)):
            from strata_control.retired import gguf_arch
            declared=src.get('arch') or gguf_arch(model_path(src,base))
            try:
                receipt=exe.parent/'BUILD.json'
                compiled=read(receipt).get('backend') if receipt.is_file() and receipt.stat().st_size<=512*1024 else None
            except (OSError,ValueError,TypeError):compiled=None
            if (declared=='nemochonk' and (compiled or src.get('backend'))=='cuda' and
                cfg.get('parallel',1)==1 and not a.also_config and not a.tune_profile and not a.context and a.policy=='balanced'):
                maintenance.arm(tmp,env['HYPERSTRATA_ORIGIN_CONFIG'],env,exe)
        if getattr(a,'fast_host',False):
            env.update(STRATA_FAST_BPE='1',STRATA_FAST_STREAM='1',STRATA_FAST_SSE_BATCH='1')
        elif os.name=='nt':
            # Windows extensions were previously absent; retain the exact
            # traditional path until selected, preserving explicit overrides.
            env.setdefault('STRATA_FAST_STREAM','0')

        # A run-owned short-lived auth token never appears in argv or on disk.
        if a.cmd=='run':env['STRATA_API_KEY']=secrets.token_urlsafe(32)
        from serve.launch_identity import attestation
        from serve.owned_ready import live_port
        proof=attestation(bytes.fromhex(env['STRATA_OWNER_ATTEST_KEY']),cf.read_bytes(),cmd[2:])
        with child(cmd,TERMINAL,env,log_to_stderr=a.cmd=='run') as proc:
            deadline=time.monotonic()+a.startup_timeout
            while True:
                if proc.poll() is not None:return proc.returncode or 2
                if time.monotonic()>=deadline:raise TimeoutError('no READY from the owned server before startup-timeout')
                try:r=read(ready)
                except (FileNotFoundError,json.JSONDecodeError,UnicodeDecodeError):
                    time.sleep(.07);continue  # the writer may still be publishing the local file
                break
            bound=live_port(r,proc.pid,port,cfg,env,proof,min(10,max(.1,deadline-time.monotonic())))
            if proc.poll() is not None:return proc.returncode or 2
            baseurl='http://127.0.0.1:'+str(bound)
            print('HyperStrata READY '+baseurl,file=sys.stderr if a.cmd=='run' else sys.stdout,flush=True)
            if r.get('model_state')=='unloaded':print('HyperStrata API is ready; model is unloaded. First request or explicit Load starts the model.',file=sys.stderr,flush=True)
            if a.cmd=='serve':
                with cli_state.control_record(default_state(),bound,cfg['model_name'],proc,console=cfg.get('console_enabled',True),maintenance=maintenance if maintenance.http else None):
                    if getattr(a,'open_console',False):cli_state.open_console(bound)
                    rc=proc.wait()
                    if maintenance.http:maintenance.take(bound)
                    return rc
            key=env['STRATA_API_KEY']
            if a.prompt is None:
                if a.image:raise ValueError('--image requires --prompt')
                from chat import chat
                return chat(baseurl,max_tokens=a.max_tokens,key=key)
            content=a.prompt
            if a.image:
                import base64,mimetypes
                if not cfg.get('vision'):raise ValueError('image input needs matching --mmproj and built vision reader')
                if len(a.image)>8:raise ValueError('at most eight local images per CLI request')
                content=[{'type':'text','text':a.prompt}]
                total=0
                for img in a.image:
                    kind=mimetypes.guess_type(str(img))[0]
                    if kind not in ('image/png','image/jpeg','image/webp','image/gif','image/bmp'):
                        raise ValueError(f'unsupported image type: {img.suffix}')
                    size=img.stat().st_size;total+=size
                    if size>16*1024*1024 or total>24*1024*1024:raise ValueError('local image input exceeds CLI size budget')
                    with img.open('rb') as f: data=f.read(16*1024*1024+1)
                    if len(data)!=size:raise ValueError('image size changed during reading')
                    content.append({'type':'image_url','image_url':{'url':f'data:{kind};base64,'+base64.b64encode(data).decode('ascii')}})
            b={'model':cfg['model_name'],'messages':[{'role':'user','content':content}],'max_tokens':a.max_tokens}
            req=urllib.request.Request(baseurl+'/v1/chat/completions',json.dumps(b).encode(),{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
            request_start=time.monotonic()
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=a.request_timeout) as res:response=json.load(res)
            if getattr(a,'short_benchmark',False):
                report={'schema':'hyper.single-request.v1','model':cfg['model_name'],'qualification':False,
                        'usage':response.get('usage'),'timings':response.get('timings'),
                        'request_seconds':time.monotonic()-request_start,
                        'note':'One HTTP request, not a paired PERF400 qualification; timings are native only when reported.'}
                if a.report_output:
                    with a.report_output.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
                dump(report)
            elif a.json:dump(response)
            else:
                content=response['choices'][0]['message']['content']
                if content:print(content)
                else:print('The engine returned no final answer; try a larger --max-tokens budget or inspect --json.',file=sys.stderr)
    return 0

def positive(s):
    v=int(s)
    if v<1:raise argparse.ArgumentTypeError('must be positive')
    return v
def parser():
    p=argparse.ArgumentParser(description='HyperStrata · local inference with your model, offline.', epilog='Quick start: hyperstrata setup, then hyperstrata run MODEL.gguf. No arguments: choose interactively. Use help COMMAND for examples.');p.add_argument('-V','--version',action='version',version='HyperStrata '+(ROOT/'HYPERSTRATA_VERSION').read_text(encoding='ascii').strip());sub=p.add_subparsers(dest='cmd',required=True)
    from hyper_intelligence import add_parser as add_tune_parser
    add_tune_parser(sub)
    def subcmd(name,desc):
        q=sub.add_parser(name,help=desc,description=desc);return q
    def exe(q):q.add_argument('--exe',type=Path,help='explicit path to the freshly built hyperstrata native executable')
    modes=('auto','performance','balanced','low-memory','quality','custom')
    q=subcmd('setup','Detect local hardware without loading weights; remember optional model directories')
    exe(q);q.add_argument('--config-dir',type=Path,action='append',default=[],help='remember a trusted installation directory containing native strata-*.json configs (not a downloaded model folder)');q.add_argument('--read-sample',type=Path,help='explicit read-only buffered throughput sample on an existing file');q.add_argument('--models-dir',type=Path,action='append',default=[],help='add a local GGUF folder (repeatable)');q.add_argument('--json',action='store_true')
    q=subcmd('models','List installed configs, saved presets, and files in known local model folders')
    q.add_argument('--config-dir',action='append',type=Path);q.add_argument('--json',action='store_true')
    q=subcmd('fetch','Show an HF GGUF download plan; network download requires explicit --download')
    q.add_argument('model');q.add_argument('--download',action='store_true',help='fetch the selected GGUF shards; no model/remote code is executed')
    q=subcmd('info','Inspect metadata, shards and real format without loading weights');q.add_argument('model');q.add_argument('--verify',action='store_true',help='perform the loader’s explicit file integrity check')
    q=subcmd('optimize','Generate and cache a hardware-specific plan; does not launch a model or change weights')
    exe(q);q.add_argument('model');q.add_argument('--tune-profile',choices=modes,default='auto');q.add_argument('--refresh',action='store_true')
    q=subcmd('profiles','List user-saved launch presets');q.add_argument('--default',metavar='NAME',help='set default for run/serve without an explicit model')
    q=subcmd('profile-save','Save an existing model or a trusted native config under a short name')
    q.add_argument('name');q.add_argument('model',nargs='?');q.add_argument('--config',type=Path);q.add_argument('--context',type=positive);q.add_argument('--tune-profile',choices=modes,default='auto');q.add_argument('--replace',action='store_true')
    for act,desc in [('console','Open the Console for your running serve process'),('stop','Shut down your owned serve process gracefully')]:
        q=subcmd(act,desc);q.add_argument('--port',type=int,help='select among concurrent instances')
    q=subcmd('completion','Print standalone PowerShell completion; load for the current shell');q.add_argument('shell',choices=('powershell',),default='powershell',nargs='?')
    q=subcmd('doctor','Inspect local hardware and built artifacts without loading the model');exe(q);q.add_argument('--json',action='store_true')
    q=subcmd('autotune','Measure bounded host RAM copy and buffered storage; no change to GPU kernels or weights');exe(q)
    q.add_argument('--output',type=Path,help='new JSON (never overwrite)');q.add_argument('--scratch-dir',type=Path,help='existing scratch directory; default OS temporary dir');q.add_argument('--device',type=int,default=0);q.add_argument('--gpu-probe',type=Path);q.add_argument('--size-mib',type=positive,default=16);q.add_argument('--repeats',type=positive,default=3)
    q=subcmd('profile','Show an actual saved HAT v1 profile');q.add_argument('--path',type=Path,help='default: latest file in default profile directory')
    for typ,desc in [('run','Start a private server and chat: MODEL may be installed ID or a local GGUF'),('serve','Serve the original OpenAI/Anthropic API with the local HyperStrata native backend')]:
        q=subcmd(typ,desc);exe(q);q.add_argument('model',nargs='?');q.add_argument('--config',type=Path);q.add_argument('--also-config',action='append',type=Path,help='additional installed model configs for manual API switching');q.add_argument('--allow-concurrent',action='store_true',help='allow a separate service on another port despite model memory cost');q.add_argument('--config-dir',action='append',type=Path);q.add_argument('--qualification',type=Path,help='trusted local matched benchmark JSON; required for maximum-performance');q.add_argument('--native-qualification',type=Path,help='full matched native matrix proving absolute 400/10000; required for PERF400 or qualified experimental launch');q.add_argument('--policy',choices=('balanced','custom','maximum-quality','maximum-performance','perf400','ultra-low-memory'),default='balanced');q.add_argument('--port',type=int);q.add_argument('--startup-timeout',default=900,type=positive)
        q.add_argument('--preset',metavar='NAME',help='saved model/config and preferences; explicit overrides win')
        q.add_argument('--tune-profile',choices=modes,help='explicit hardware planning mode (not measured qualification)')
        q.add_argument('--no-console',action='store_true',help='disable the local HyperStrata web console; existing API endpoints remain available')
        q.add_argument('--fast-host',action='store_true',help='explicit optional CPython BPE and SSE accelerators (host CPU only, not GPU token throughput); fallback reported if unavailable')
        q.add_argument('--state-mode',choices=('profile','isolated','configured'),help='profile: keep a private learned expert profile between baseline launches; isolated: re-seed on each run (default for trials); configured: use original writable cache/profile paths directly')
        q.add_argument('--context',type=positive,help='explicit max context for this run, never silently reduced')
        q.add_argument('--tokenizer',type=Path,help='matching native tokenizer directory (dense CPU: external HF tokenizer.json)')
        q.add_argument('--mmproj',type=Path,help='matching local GGUF vision projector')
        q.add_argument('--vision-mode',choices=('auto','cpu','gpu','off'),help='auto defaults to CPU; Nemo Pixtral is CPU-only')
        q.add_argument('--vision-tokens',type=positive,help='explicit per-image token budget')
        q.add_argument('--vision-threads',type=positive)
        q.add_argument('--vision-exe',type=Path,help='explicit local native reader binary (optional)')
        if typ=='serve':q.add_argument('--open-console',action='store_true',help='open browser after this instance proves readiness')
        if typ=='serve':q.add_argument('--lazy',action='store_true',help='start the local API unloaded; model loading is deferred to first request/Load (not a faster model load)')
        if typ=='run':
            q.add_argument('--image',type=Path,action='append',default=[],help='attach a local image to --prompt; may be repeated')
            q.add_argument('--prompt');q.add_argument('--max-tokens',type=positive,default=512);q.add_argument('--request-timeout',type=positive,default=900);q.add_argument('--json',action='store_true')
    import hyper_client
    for action,desc,choices in [('connect','Export a credential-free isolated local client configuration',hyper_client.CLIENTS),('client','Run an installed Codex CLI or Claude Code against the active local API; client arguments after --',hyper_client.RUN_CLIENTS)]:
        q=subcmd(action,desc);q.add_argument('harness',choices=choices);q.add_argument('--port',type=int,default=8080);q.add_argument('--model');q.add_argument('--output-cap',type=positive)
        if action=='connect':
            q.add_argument('--output',type=Path,help='NEW export file; default stdout');q.add_argument('--offline-config',action='store_true',help='generate from explicit model/context, not verified by a server');q.add_argument('--context',type=positive);q.add_argument('--vision',action='store_true',help='explicit vision claim for an offline manual export only')
        else:q.add_argument('--client-exe',type=Path);q.add_argument('--cwd',type=Path)
    q=subcmd('import-hf','Convert reviewed local SafeTensors model directory to GGUF with vendored converter (offline)')
    q.add_argument('model',help='local directory or cached hf://ORG/REPO@REV');q.add_argument('--output-dir',type=Path,required=True)
    q.add_argument('--outtype',choices=('bf16','f16','f32','q8_0'),default='bf16')
    q.add_argument('--mmproj',action='store_true');q.add_argument('--split-max-size')
    q=subcmd('inspect','Inspect GGUF metadata via the CPU-only native tool, not Python inference');q.add_argument('model',type=Path);q.add_argument('--inspector',type=Path)
    q=subcmd('perf-matrix','Measure native baseline vs candidate on exact fresh inputs and fixed generation budgets (one target request).')
    sys.path.insert(0,str(ROOT/'tools'/'bench'))
    import native_matrix
    native_matrix.parser_args(q)
    q=subcmd('profile-request','Capture a single native request with Nsight Systems or one named CUDA kernel with Nsight Compute.')
    import profile_request
    profile_request.parser_args(q)
    q=subcmd('benchmark','Qualified A/B Nemo native decode vs the installed baseline; writes a new JSON only');exe(q)
    q.add_argument('model',nargs='?',help='short mode: one informational request, not A/B qualification')
    q.add_argument('--prompt',help='short mode benchmark prompt')
    q.add_argument('--config',type=Path);q.add_argument('--output',type=Path);q.add_argument('--baseline-exe',type=Path);q.add_argument('--candidate-config',type=Path);q.add_argument('--tokens',type=positive,default=256);q.add_argument('--repeats',type=positive,default=3);q.add_argument('--records',type=positive,default=128);q.add_argument('--startup-timeout',type=positive,default=900);q.add_argument('--reverse',action='store_true');q.add_argument('--require-candidate-drafts',action='store_true');q.add_argument('--candidate-env',action='append',default=[])
    q.add_argument('--perf400',action='store_true',help='joint fresh prefill/decode, client TTFT and native output ID qualification')
    import hyper_perf400
    q=subcmd('perf400-analyze','Read an existing native matrix, explain placement and actual goals; never launch a process')
    q.add_argument('--report',type=Path,required=True);q.add_argument('--arm',default='B1')
    q=subcmd('perf400-candidate','Create a NEW explicit experimental Nemo config, never start inference')
    q.add_argument('--config',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
    q.add_argument('--enable',choices=(*hyper_perf400.FEATURES,'hsd-batch','hsd-wide8','hsd-tape'),action='append',default=[])
    q.add_argument('--pipe-rows',type=positive);q.add_argument('--hks-profile',type=Path);q.add_argument('--cpu-timing',action='store_true');q.add_argument('--wide8-control-output',type=Path,help=argparse.SUPPRESS)
    q=subcmd('perf400-select','Choose among actual qualified local PERF400 reports without launching');
    exe(q);q.add_argument('--candidate',action='append',nargs=2,metavar=('CONFIG','HTTP_REPORT'),required=True)
    q.add_argument('--native-qualification',action='append',type=Path,required=True,help='one completed full native matrix per --candidate, in corresponding order')
    q=subcmd('quantize','Run native HAQ on a named tensor; never replaces model weights');q.add_argument('--quantizer',type=Path);q.add_argument('--model',type=Path,required=True);q.add_argument('--tensor',required=True);q.add_argument('--format',choices=('fp16','bf16','q8_0','q6_k','q5_k','q5_0','q4_0','iq4_nl','q3_k','q2_k','mxfp4','nvfp4'),required=True);q.add_argument('--cache',type=Path,required=True);q.add_argument('--max-rel-rmse',type=float)
    q=subcmd('prepare','Run a bounded native HAQ preparation plan on explicitly named tensors; does not switch inference weights')
    q.add_argument('--quantizer',type=Path);q.add_argument('--model',type=Path,required=True);q.add_argument('--cache',type=Path,required=True);q.add_argument('--plan',type=Path,required=True);q.add_argument('--workers',type=int,choices=range(1,17),metavar='1..16');q.add_argument('--telemetry',type=Path)
    q=subcmd('fingerprint','Print the native HAQ fingerprint for the selected local model');q.add_argument('--quantizer',type=Path);q.add_argument('--model',type=Path,required=True)
    q=subcmd('cache','Inspect or explicitly remove a single HAQ cache entry');cs=q.add_subparsers(dest='action',required=True)
    for action in ('inspect','clean'):
        s=cs.add_parser(action);s.add_argument('--quantizer',type=Path);s.add_argument('--cache',type=Path,required=True)
        s.add_argument('--key',required=(action=='clean'))
    return p

def entries(a):
    s=default_state()
    presets=[dict(kind='preset',name=p['name'],path=p.get('model') or p.get('config')) for p in cli_state.profile_list(s)]
    configs=[dict(kind='config',name=c.get('model_name') or p.stem,path=str(p)) for p,c in scan(a)]
    files=[dict(kind='file',name=p.name,path=str(p)) for p in cli_state.ggufs(cli_state.model_dirs(s,ROOT))]
    return presets+configs+files

def interactive_argv():
    items=entries(argparse.Namespace())
    print('HyperStrata | Choose a local model. Weights stay on this computer.')
    for i,r in enumerate(items,1):
        print(f"  {i}. [{r['kind']}] {r['name']}  ({r['path']})")
    print('Enter a number or a full model path. Press Enter to cancel.')
    try:value=input('Model > ').strip()
    except EOFError:value=''
    if not value:return ['--version']
    if value.isdigit():
        n=int(value)
        if not 1<=n<=len(items):raise ValueError('model number out of range; see models')
        r=items[n-1]
        return ['run',*(['--config',r['path']] if r['kind']=='config' else ['--preset',r['name']] if r['kind']=='preset' else [r['path']])]
    return ['run',value.strip('"')]

def quick_dispatch(a,ap,actual):
    state=default_state()
    if a.cmd in ('console','stop'):
        if a.port is not None and not 1<=a.port<=65535:raise ValueError('--port must be 1..65535')
        return cli_state.control(state,a.cmd,a.port)
    if a.cmd=='completion':
        print((ROOT/'tools'/'windows'/'HyperStrata.Completion.ps1').read_text(encoding='utf-8'),end='');return 0
    if a.cmd=='models':
        records=entries(a)
        if a.json:dump(records)
        elif not records:print('No models registered. Use setup --models-dir FOLDER, or run MODEL.gguf directly.')
        else:
            for r in records:print(f"{r['kind']:7} {r['name']}  {r['path']}")
        return 0
    if a.cmd=='profiles':
        if a.default:cli_state.profile_default(state,a.default)
        dump(dict(default=cli_state.profile_default(state),profiles=cli_state.profile_list(state)));return 0
    if a.cmd=='profile-save':
        dump(cli_state.profile_save(state,a.name,model=a.model,config=a.config,tune_profile=a.tune_profile,context=a.context,replace=a.replace));return 0
    if a.cmd=='setup':
        from hyper_setup import discover
        report=discover(ROOT,exe=native('hyperstrata',a.exe,optional=True))
        if a.read_sample:
            from hyper_setup import sample_storage
            report['storage_sample']=sample_storage(a.read_sample)
        if a.models_dir:cli_state.save_dirs(state,a.models_dir)
        if a.config_dir:cli_state.save_dirs(state,a.config_dir,configs=True)
        report['config_dirs']=[str(p) for p in cli_state.config_dirs(state)]
        report['model_dirs']=[str(p) for p in cli_state.model_dirs(state,ROOT)]
        if a.json:dump(report)
        else:
            c=report['cpu'];r=report['ram'];n=report['native']
            print(f"HyperStrata {n['product_version']} | {report['os']} | CPU: {c.get('model') or c.get('architecture')} ({c.get('available_logical')} logical cores available)")
            print(f"Free RAM: {r.get('available_mib','unknown')} MiB | Native runtime: "+('present' if n['selected'] else 'no usable CUDA/primary build selected; doctor reports missing vs stale receipt'))
            if report.get('backends',{}).get('cpu_dense_worker_present'):print('CPU dense text worker: present')
            for g in report['gpus']:print(f"GPU: {g['name']} | SM {g['sm']} | {g['free_mib']} MiB free | driver {g['driver']}")
            if report['model_dirs']:print('Model folders:',', '.join(report['model_dirs']))
            if report['config_dirs']:print('Trusted config folders:',', '.join(report['config_dirs']))
            if 'storage_sample' in report:dump(report['storage_sample'])
            print('Next: hyperstrata run "MODEL.gguf"   |   hyperstrata models   |   hyperstrata serve "MODEL.gguf" --open-console')
        return 0
    if a.cmd=='fetch':
        from hyper_loader import fetch_model
        dump(fetch_model(a.model,download=a.download));return 0
    if a.cmd=='info':
        from hyper_loader import inspect_model
        dump(inspect_model(a.model,cache_dir=state/'metadata',verify=a.verify));return 0
    if a.cmd=='optimize':
        from hyper_loader import resolve_gguf
        from hyper_setup import plan_model
        path,metadata=resolve_gguf(a.model,cache_dir=state/'metadata')
        installed=[(p,c) for p,c in scan(a) if model_path(c,p.parent)==Path(path).resolve()]
        if len(installed)>1 and any(c!=installed[0][1] for p,c in installed):raise ValueError('multiple installed configs match. Use run --config YOUR_CONFIG --tune-profile MODE instead')
        config=installed[0][1] if installed else {'args':['--model',str(path)],'arch':metadata['architecture'],'cwd':str(TERMINAL)}
        plan=plan_model(ROOT,state,path,config,profile=a.tune_profile,exe=native('hyperstrata',a.exe,optional=True),metadata=metadata,refresh=a.refresh)
        # Native config/env may contain secrets; publish arithmetic and decisions, not the config.
        dump({k:v for k,v in plan.items() if k!='config'});return 0
    if a.cmd=='benchmark':
        if not a.model:
            if not (a.config and a.output):raise ValueError('use benchmark MODEL.gguf for a single request or benchmark --config FILE --output NEW.json for paired A/B')
            if a.prompt is not None:raise ValueError('--prompt is only for benchmark MODEL.gguf; matched A/B uses a fixed prompt')
            return None
        if a.config or a.baseline_exe or a.candidate_config or a.reverse or a.require_candidate_drafts or a.candidate_env or a.perf400 or any(x.split('=')[0] in ('--records','--repeats') for x in actual[1:]):
            raise ValueError('single-request benchmark MODEL cannot use A/B options; use --config and --output instead')
        if a.output and a.output.exists():raise ValueError('output already exists; choose a NEW filename')
        # Reuse the normal private run and actual server timing fields. Never launch a second model.
        b=ap.parse_args(['run','--prompt',a.prompt or 'Explain why the sky appears blue during the day, then describe sunrise in detail.','--max-tokens',str(a.tokens),'--',a.model])
        b.exe=a.exe;b.short_benchmark=True;b.report_output=a.output;b.startup_timeout=a.startup_timeout
        result=prepare_launch(b)
        return run_server(b) if result is None else result
    if a.cmd in ('run','serve'):return prepare_launch(a)
    return None

def prepare_launch(a):
    state=default_state()
    if a.preset and (a.model or a.config):raise ValueError('choose --preset NAME, MODEL, or --config PATH, not more than one')
    if not (a.model or a.config or a.config_dir or os.environ.get('HYPERSTRATA_CONFIG') or a.preset):
        a.preset=cli_state.profile_default(state)
    if a.preset:
        rec=cli_state.profile_read(state,a.preset)
        a.model=rec.get('model');a.config=Path(rec['config']) if rec.get('config') else None
        if a.context is None:a.context=rec.get('context')
        # 'auto' on a saved installed config must not override its existing measured placement.
        if a.tune_profile is None and (a.model or rec['tune_profile']!='auto'):a.tune_profile=rec['tune_profile']
    if a.tune_profile and a.policy not in ('balanced','custom'):raise ValueError('a tuning override is not part of a qualified policy')
    if a.cmd=='serve' and a.open_console and a.no_console:raise ValueError('--open-console conflicts with --no-console')
    # Treat explicit weight paths as data; do not discover or execute config files in their folder.
    if a.model and (str(a.model).startswith('hf://') or Path(a.model).expanduser().exists()):
        from hyper_loader import resolve_gguf
        path,metadata=resolve_gguf(a.model,cache_dir=state/'metadata')
        a.model=str(path);a._resolved=(path,metadata)
        if metadata['native_status']=='native-dense-text-candidate':
            if getattr(a,'short_benchmark',False):
                from hyper_dense_client import generate_dense
                if a.exe:raise ValueError('--exe targets the primary worker, not the dense CPU compatibility backend')
                started=time.monotonic();g=generate_dense(path,a.prompt,context=a.context,max_tokens=a.max_tokens)
                try:
                    while True:next(g)
                except StopIteration as finished:usage=finished.value
                finally:g.close()
                elapsed=time.monotonic()-started
                if not isinstance(usage,dict) or not isinstance(usage.get('completion_tokens'),int):raise ValueError('native CPU worker returned no token accounting')
                report={'schema':'hyper.single-request.v1','backend':'native-dense-cpu','model':str(path),
                        'qualification':False,'usage':usage,'request_seconds':elapsed,'timings':None,
                        'e2e_generated_tokens_per_second':usage['completion_tokens']/elapsed if elapsed>0 else None,
                        'note':'Wall time includes tokenizer, fresh worker, mapped weights, prompt and generation. Not separate decode or prefill speed.'}
                if a.report_output:
                    with a.report_output.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
                dump(report);return 0
            if (a.config or a.exe or getattr(a,'image',None) or a.mmproj or getattr(a,'json',False) or a.tune_profile not in (None,'auto') or a.policy!='balanced' or a.vision_mode not in (None,'off') or
                (a.cmd=='run' and a.port is not None) or a.also_config or a.fast_host or a.state_mode or a.vision_tokens or a.vision_threads or a.vision_exe or a.qualification or a.native_qualification):
                raise ValueError('native CPU text backend: supported options include MODEL, --context, --tokenizer; run --prompt/--max-tokens or serve --port/--open-console')
            if a.cmd=='serve':
                if a.lazy:raise ValueError('--lazy is not configurable on the dense CPU completion service')
                from hyper_dense_http import serve_dense
                if a.port is not None and not 0<=a.port<=65535:raise ValueError('--port must be 0..65535')
                with contextlib.ExitStack() as stack:
                    if not a.allow_concurrent:
                        from hyper_owned_state import owner_lease
                        stack.enter_context(owner_lease(state/'launch.lock'))
                    return serve_dense(path,model_id=path.stem,port=a.port if a.port is not None else 8080,context=a.context,tokenizer_path=a.tokenizer,open_console=a.open_console,console=not a.no_console)
            from hyper_dense_client import run_dense
            return run_dense(path,prompt=a.prompt,context=a.context,max_tokens=a.max_tokens,tokenizer_path=a.tokenizer)
    return None

def main(argv=None):
    actual=list(sys.argv[1:] if argv is None else argv);forwarded=[]
    if actual and actual[0]=='client' and '--' in actual:
        sep=actual.index('--');forwarded=actual[sep+1:];actual=actual[:sep]
    ap=parser()
    if not actual:
        if not sys.stdin.isatty():
            ap.print_help();return 0
        actual=interactive_argv()
    if actual and actual[0]=='help':actual=[*actual[1:],'--help']
    a=ap.parse_args(actual)
    if a.cmd=='tune':
        from hyper_intelligence import dispatch
        return dispatch(a,ROOT,default_state())
    dispatched=quick_dispatch(a,ap,actual)
    if dispatched is not None:return dispatched
    if a.cmd in ('connect','client'):
        import hyper_client
        return hyper_client.export(a) if a.cmd=='connect' else hyper_client.run(a,forwarded)
    if a.cmd=='doctor':return doctor(a)
    if a.cmd=='autotune':return autotune(a)
    if a.cmd=='profile':
        path=a.path
        if not path:
            items=sorted((default_state()/'profiles').glob('hat-*.json'),key=lambda f:f.stat().st_mtime_ns,reverse=True)
            if not items:raise ValueError('no saved HAT profile; run autotune or supply --path')
            path=items[0]
        record=read(path)
        if not isinstance(record,dict) or record.get('schema')!=hat.SCHEMA:raise ValueError('not a supported HAT profile')
        dump(record);return 0
    if a.cmd=='perf400-analyze':
        import matrix_placement
        dump(matrix_placement.explain(read(a.report),a.arm));return 0
    if a.cmd=='perf400-candidate':
        import hyper_perf400
        dump(hyper_perf400.create_candidate(a.config,a.output,a.enable,a.pipe_rows,a.hks_profile,a.cpu_timing,a.wide8_control_output));return 0
    if a.cmd=='perf400-select':
        import hyper_perf400, hyper_qualification
        sys.path.insert(0,str(ROOT/'tools'/'bench'))
        import nemo_decode_ab, perf400_gates
        selected=hyper_perf400.choose_candidate(nemo_decode_ab,perf400_gates,hyper_qualification,ROOT,native('hyperstrata',a.exe),a.candidate,a.native_qualification)
        dump(selected);return 0 if selected['selected'] else 2
    if a.cmd in ('run','serve'):return run_server(a)
    if a.cmd=='import-hf':
        dump(hyper_model_import.import_model(a.model,a.output_dir,ROOT,outtype=a.outtype,mmproj=a.mmproj,split_max_size=a.split_max_size));return 0
    if a.cmd=='inspect':return subprocess.call([str(native('hyperstrata-inspect',a.inspector)),str(hyper_model_import.first_shard(a.model))])
    if a.cmd in ('prepare','fingerprint'):
        args=[str(native('hyperstrata-quantize',a.quantizer)),a.cmd,'--model',str(a.model.resolve())]
        if a.cmd=='prepare':
            args+=['--cache',str(a.cache.resolve()),'--plan',str(a.plan.resolve())]
            if a.workers is not None:args+=['--workers',str(a.workers)]
            if a.telemetry:args+=['--telemetry',str(a.telemetry.resolve())]
        return subprocess.call(args)
    if a.cmd=='quantize':
        args=[str(native('hyperstrata-quantize',a.quantizer)),'quantize','--model',str(a.model.resolve()),'--tensor',a.tensor,'--format',a.format,'--cache',str(a.cache.resolve())]
        if a.max_rel_rmse is not None:args+=['--max-rel-rmse',str(a.max_rel_rmse)]
        return subprocess.call(args)
    if a.cmd=='cache':
        args=[str(native('hyperstrata-quantize',a.quantizer)),'cache',a.action,'--cache',str(a.cache.resolve())]
        if a.key:args+=['--key',a.key]
        return subprocess.call(args)
    if a.cmd=='profile-request':
        import profile_request
        return profile_request.run(a)
    if a.cmd=='perf-matrix':
        import native_matrix
        return native_matrix.run(a)
    if a.cmd=='benchmark':
        selected=native('hyperstrata',a.exe)
        bc=read(a.candidate_config or a.config);base=Path(a.candidate_config or a.config).resolve().parent
        cwd=resolve(bc.get('cwd') or base,base)
        executable_build_info(selected,lib_dirs=[resolve(d,cwd) for d in (bc.get('lib_dirs') or [])])
        args=[sys.executable,str(ROOT/'tools/bench/nemo_decode_ab.py'),'pair','--bind-host','--terminal',str(TERMINAL),'--python',sys.executable,'--candidate-exe',str(selected)]
        for k in ('config','output','baseline_exe','candidate_config','tokens','repeats','records','startup_timeout'):
            v=getattr(a,k)
            if v is not None:args+=['--'+k.replace('_','-'),str(v.resolve() if isinstance(v,Path) else v)]
        for k in ('reverse','require_candidate_drafts','perf400'):
            if getattr(a,k):args+=['--'+k.replace('_','-')]
        for v in a.candidate_env:args+=['--candidate-env',v]
        return subprocess.call(args)
    return 2

if __name__=='__main__':
    def stop(signum,frame):raise KeyboardInterrupt
    if hasattr(signal,'SIGTERM'):signal.signal(signal.SIGTERM,stop)
    try:sys.exit(main())
    except KeyboardInterrupt:sys.exit(130)
    except EOFError:
        print('HyperStrata: stdin is closed; pass --prompt for non-interactive generation.',file=sys.stderr);sys.exit(2)
    except (OSError,ValueError,RuntimeError,ImportError,subprocess.SubprocessError) as e:
        print('HyperStrata:',e,file=sys.stderr);sys.exit(2)
