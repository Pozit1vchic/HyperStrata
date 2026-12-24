"""Rebind a local throughput result to exactly one candidate, host and input set.

The JSON is trusted local benchmark evidence, not a signature or a certificate from another party.
No path strings, environment secrets or full weight files are stored in the eligibility record.
"""
import hashlib
import json
import math
import os
import sys
import sysconfig
from pathlib import Path
import hyper_hardware as hat

SCHEMA='hyperstrata.performance-binding.v3'

def signature(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def environment_hash():
    # Digest model/runtime-affecting knobs only. Never put their potentially private values in JSON.
    keys=('CUDA_','NVIDIA_','GGML_','OMP_','MKL_','HIP_','ROCR_','STRATA_','HYPERSTRATA_','HYPER_HMS_','HYPER_MXFP4_','HYPER_NEMO_','HYPER_CPU_','HYPER_HEP_','OPENBLAS_','KMP_')
    ignored={'HYPERSTRATA_TUNE_RUN_ID','STRATA_API_KEY','STRATA_TELEMETRY_KEY','STRATA_OWNER_ATTEST_KEY','HYPERSTRATA_CONFIG','HYPERSTRATA_EXE','HYPERSTRATA_PYTHON','HYPERSTRATA_INSPECTOR','HYPERSTRATA_QUANTIZER','HYPERSTRATA_GPU_PROBE'}
    return signature({k:v for k,v in os.environ.items() if k.startswith(keys) and k not in ignored})

def bind(bench,root,path,exe):
    root=Path(root);path=Path(path).resolve();exe=Path(exe).resolve()
    source_bytes=path.read_bytes()
    src=json.loads(source_bytes.decode('utf-8-sig'))
    if src.get('expert_profile_save'):
        raise ValueError('qualified launch requires an explicit immutable expert-profile seed, not learned-profile substitution')
    base=bench.local_path(src.get('cwd') or path.parent,path.parent)
    if not base.is_dir():raise ValueError('candidate native cwd missing')
    from strata_control import user_args
    effective=user_args.merge(list(src.get("args") or []),user_args.capture(src))
    effective_cfg={**src,'args':effective}
    shards=bench.weights(effective_cfg,base); seed=bench.local_path(bench.argval(effective_cfg,'--expert-profile'),base)
    tok=bench.local_path(src['tokenizer'],base)
    tokfiles={}
    for n in ('vocab.json','merges.txt','merges.json','tokenizer.json','token_type.json','chat_template.jinja','tokenizer.hf.json'):
        if (tok/n).is_file():tokfiles[n]=hat.digest(tok/n)
    host=hat.inventory(exe,root)
    # "available now" RAM is load-dependent; topology, device IDs, driver & VRAM must be unchanged.
    host['ram']={'total_bytes':host['ram']['total_bytes']}
    absolute=[(os.path.normcase(str(p.resolve())),p.stat().st_size,p.stat().st_mtime_ns) for p in shards]
    vision_binding=None
    if src.get('vision'):
        # Match the serving code: never trust an imported config's old reader binary path.
        import hyper_vision
        temp=dict(src,cwd=str(base),exe=str(exe))
        hyper_vision.configure(temp,root)
        vis=temp['vision']
        projector=Path(vis['mmproj']).resolve(); st=projector.stat()
        vision_binding=signature({'projector':[os.path.normcase(str(projector)),st.st_size,st.st_mtime_ns],
                                  'reader':hat.digest(vis['exe']),
                                  'cpu_fallback':hat.digest(vis['cpu_exe']) if vis.get('cpu_exe') else None,
                                  'device':'gpu' if vis.get('gpu') else 'cpu','max_tokens':vis.get('max_tokens')})

    hks_setting=(src.get("env") or {}).get("HYPERSTRATA_HKS_PROFILE",os.environ.get("HYPERSTRATA_HKS_PROFILE"))
    hks_path=bench.local_path(hks_setting,base) if hks_setting else None
    hks_profile=hat.digest(hks_path) if hks_path else None
    frontend=hashlib.sha256()
    for folder in (root/'terminal'/'serve',root/'terminal'/'strata_control',root/'terminal'/'tools'):
        # Source-only. Exclude tests, prior runs, tokenizer data and unrelated files.
        for f in sorted(x for x in folder.rglob('*') if x.is_file() and (x.suffix in ('.py','.jinja') or x.name.startswith(('_fast_bpe','_fast_stream')) and x.suffix in ('.pyd','.so'))):
            if f.name.startswith('test_') or any(p in ('tests','__pycache__') for p in f.parts):continue
            frontend.update(str(f.relative_to(root)).replace(os.sep,'/').encode());frontend.update(bytes.fromhex(hat.digest(f)))
    for f in (root/'hyperstrata.py',root/'tools'/'bench'/'nemo_decode_ab.py',root/'terminal'/'hyper_qualification.py',root/'terminal'/'hyper_vision.py',
              root/'terminal'/'hyper_perf400.py',root/'terminal'/'hyper_expert_state.py',root/'terminal'/'hyper_owned_state.py',
              root/'tools'/'bench'/'perf400_gates.py',root/'tools'/'bench'/'matrix_placement.py',root/'tools'/'bench'/'native_matrix.py'):
        frontend.update(str(f.relative_to(root)).replace(os.sep,'/').encode())
        frontend.update(bytes.fromhex(hat.digest(f)))
    # Bind installed speculative/overlap opt-ins to native path evidence, not candidate names.
    # An unrecognized sampler or a workload with no mixed layers must not qualify a no-op arm.
    from hyper_perf400 import FEATURES,feature_enabled,validate_extreme_features
    required_paths=[]
    from hyper_perf400 import HSD_FLAGS,unscored_switches
    unscored=unscored_switches(src.get("env") or {})
    if unscored:raise ValueError("unscored instrumentation or kernel mode: "+", ".join(unscored))
    if (set(effective) & HSD_FLAGS)-{"--hyper-hsd-batched","--hyper-hsd-wide8","--hyper-hsd-tape"}:
        raise ValueError("unscored HSD instrumentation/alternate mode: use --policy custom, never an automatic performance policy")
    if "--hyper-hsd-batched" in effective:required_paths.append("hsd-batch")
    if "--hyper-hsd-wide8" in effective:
        if "--hyper-hsd-batched" not in effective:raise ValueError("hsd-wide8 requires HSD batch")
        required_paths.append("hsd-wide8")
    if "--hyper-hsd-tape" in effective:
        if "--hyper-hsd-wide8" not in effective:raise ValueError("hsd-tape requires HSD8")
        required_paths.append("hsd-tape")
    # Every explicitly requested feature needs genuine activation for an automatic
    # policy. Unsupported/unmeasured variants may still be run as explicit custom trials.
    actual_env=src.get('env') or {}
    required_paths.extend(feature for feature in FEATURES if feature_enabled(actual_env,feature))
    validate_extreme_features(required_paths,effective,actual_env,src)
    if hks_path:required_paths.append("hks-local-profile")
    return {'schema':SCHEMA,**({'required_native_paths':required_paths} if required_paths else {}),
        'qualification_scope':'text-only single-stream','vision_reader_binding':vision_binding,'hks_profile_sha256':hks_profile,
        'config_sha256':hashlib.sha256(source_bytes).hexdigest(),'binary_sha256':host['native']['sha256'],
        'physical_shard_path_size_mtime_sha256':signature(absolute),'tokenizer_files_sha256':signature(tokfiles),
        'expert_profile_sha256':hat.digest(seed) if seed.is_file() else None,
        'host_sha256':signature(host),'frontend_sha256':frontend.hexdigest(),
        'python_abi_sha256':signature({'cache_tag':sys.implementation.cache_tag,'version':list(sys.version_info),
                                       'extension_suffix':sysconfig.get_config_var('EXT_SUFFIX')}),
        'native_cwd_sha256':signature(os.path.normcase(str(base))),
        'env_sha256':environment_hash(),'nvidia_inventory_present':bool(host.get('nvidia',{}).get('devices'))}

def check(bench,report,now):
    if (report.get('version')!=bench.PROTOCOL or report.get('mode')!='pair' or report.get('qualification_issues')!=[] or
            not isinstance(now,dict) or not now.get('nvidia_inventory_present') or now.get('schema')!=SCHEMA or
            report.get('candidate_host_binding')!=now):
        raise ValueError('missing/mismatched qualified A/B result, GPU inventory, host/driver, executable, config, model, tokenizer, profile, or environment')
    a=report['runs']['A'];b=report['runs']['B']
    if a.get('config_env_overrides') or b.get('config_env_overrides') or b.get('binary_sha256')!=now['binary_sha256'] or b.get('config_file_sha256')!=now['config_sha256'] or b.get('profile_seed')!=now['expert_profile_sha256']:
        raise ValueError('candidate binary, original config, profile, or transient env overrides do not match the proposed launch')
    if not a.get('gpu') or not b.get('gpu') or a['gpu']!=b['gpu'] or not bench.normalize_pci(a.get('gpu_pci')) or bench.normalize_pci(a.get('gpu_pci'))!=bench.normalize_pci(b.get('gpu_pci')):
        raise ValueError('A/B needs the same native-reported GPU in both runs')
    if any(len(x.get('quality') or [])<2 for x in (a,b)) or bench.qualification(a,b):
        raise ValueError('A/B deterministic output/quality gates did not pass')
    # Recompute medians from original qualified measurements, never trust the summary alone.
    for r in (a,b):
        if any(not isinstance(x.get('decode_tps'),(int,float)) or not math.isfinite(x['decode_tps']) or x['decode_tps']<=0 for x in r['rows']):
            raise ValueError('missing finite native decode rate')
    aa,bb=bench.summarize(a['rows']),bench.summarize(b['rows'])
    for k in ('prose','code'):
        if k not in aa or k not in bb or min(aa[k]['n'],bb[k]['n'])<3 or bb[k]['decode_tps_median']<1.03*aa[k]['decode_tps_median']:
            raise ValueError('candidate must improve median native decode by at least 3% in both prose and code on at least 3 qualified repeats each')

def check_joint(bench,gates,report,now):
    """Evidence for both speed goals, not a claimed hardware qualification or
    an automatic promise of meeting 400/10000. Require actual fresh work in
    the long cases and exact generated IDs, and recompute from raw repeats."""
    check(bench,report,now)
    if report.get("perf400_protocol") != gates.PROTOCOL:
        raise ValueError("PERF400 policy requires a fresh host-bound joint A/B report (--perf400)")
    a,b=report["runs"]["A"],report["runs"]["B"]
    failures=gates.joint_issues(a,b)
    required=now.get('required_native_paths',[])
    actual=gates.feature_activity(b['rows'],required)
    failures.extend(f'{name}: native candidate never demonstrated this path' for name in required if actual.get(name)!='observed')
    if failures:raise ValueError("joint PERF400 qualification failed: "+"; ".join(failures))

def check_native_goals(bench, joint, current, config_path, native_path):
    """Separate proof of the absolute targets for the same trusted local inputs.
    Never auto-run missing measurements or fall back from native lengths to HTTP."""
    if not native_path:raise ValueError("absolute 400/10000 launch needs --native-qualification FULL_NATIVE_MATRIX; use --policy custom for an unqualified trial")
    import native_matrix as matrix
    import matrix_placement
    native=bench.load(native_path)
    a,b=joint["runs"]["A"],joint["runs"]["B"];path=Path(config_path).resolve()
    src=bench.load(path)
    pci=bench.normalize_pci(b.get("gpu_pci"))
    if (native.get('schema')!=matrix.SCHEMA or native.get('full') is not True or native.get('status')!='complete' or
        not pci or bench.normalize_pci(native.get('native_gpu_pci'))!=pci or
        native.get('device')!=hat.gpu().get('devices') or
        native.get('model_binding_sha256')!=bench.digest(matrix.shape(src,path)) or
        native.get('env_sha256')!=current['env_sha256'] or native.get('cpu')!=hat.cpu() or native.get('ram_total_bytes')!=hat.ram()['total_bytes'] or
        type(native.get('repeats')) is not int or not 3<=native['repeats']<=9):
        raise ValueError("missing full native report for the matching GPU/driver, physical model, tokenizer and profile")
    if not isinstance(native.get('arms'),dict):raise ValueError("missing native arms")
    ra=native['arms'].get('A',{})
    if ra.get('binary_sha256')!=a.get('binary_sha256') or ra.get('config_sha256')!=a.get('config_file_sha256'):
        raise ValueError('native matrix used a different upstream baseline')
    arms=[k for k,v in native['arms'].items() if k!='A' and v.get('binary_sha256')==current['binary_sha256'] and v.get('config_sha256')==current['config_sha256']]
    if len(arms)!=1:raise ValueError("native matrix does not uniquely bind the candidate binary and config")
    arm=arms[0];rows=native.get('rows',[]);loads=native.get('loads',[]);reps=native['repeats']
    # Do not qualify a report from a stale native binary/producer, even when
    # its outer metadata claims to match. Legacy baseline A remains exempt.
    from hyper_native_identity import require_native_build_info,product_version,PERF_SCHEMA,PERF400_ABI,PROBE_SCHEMA
    build=native['arms'][arm].get('native_build') or {}
    manifest=Path(__file__).resolve().parents[1]/'HYPERSTRATA_SOURCE_SHA256.txt'
    manifest_sha=hat.digest(manifest) if manifest.is_file() else ''
    if (build.get('schema')!=PROBE_SCHEMA or build.get('product_version')!=product_version() or
        build.get('hyper_perf_schema')!=PERF_SCHEMA or build.get('perf400_abi')!=PERF400_ABI or
        build.get('binary_sha256')!=current['binary_sha256'] or build.get('source_manifest_sha256')!=manifest_sha):
        raise ValueError('native matrix candidate does not attest the current binary/product/PERF ABI and source manifest')
    if (len(rows)>2000 or len(loads)>100 or any(r.get('clean_shutdown') is not True for r in loads if r.get('arm') in ('A',arm)) or
        set(native.get('arms_failed',{}))&{'A',arm}):
        raise ValueError('native matrix contains missing loads or errors')
    for load in loads:
        if load.get('arm')==arm:require_native_build_info(load.get('native'))
    for row in rows:
        if row.get('arm')==arm:matrix.require_done_schema(row)
    expected={('startup-62','new-process'),('prefix-512','same-prefix')}
    expected.update((s,'warm-fresh') for s,n,k in matrix.matrix_cases(True,False))
    for k in ('A',arm):
        observed={(r['case'],r['state']) for r in rows if r['arm']==k}
        if not expected<=observed:raise ValueError('missing native matrix short/long/edge workload')
    _,errs=matrix.summarize(rows,'A',arm,reps)
    goals=matrix_placement.target_evidence(native,arm)
    probe=native.get('probability_probe') or {};decision=(native.get('decisions') or {}).get(arm) or {};distance=decision.get('distance') or {}
    tv=distance.get('max_half_l1_mass_delta')
    if not (probe.get('scope')=='all normalized vocabulary probabilities' and probe.get('actual_steps',{}).get('A')==4 and
            probe.get('actual_steps',{}).get(arm)==4 and probe.get('raw_logit_finiteness_checked',{}).get(arm) is True and
            decision.get('within_probability_probe_tolerance') is True and type(tv) in (float,int) and math.isfinite(tv) and 0<=tv<=.001):
        errs.append('full native probability comparison missing/failed')
    acts=matrix.feature_evidence(src,[r for r in rows if r.get('arm')==arm])
    errs.extend(k+': native path not observed' for k in current.get('required_native_paths',[]) if acts.get(k)!='observed')
    if errs or not goals['attained']:raise ValueError('400/10000 not qualified: '+'; '.join(dict.fromkeys(errs+goals['issues'])))
    return goals
