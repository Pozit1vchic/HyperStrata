"""Offline resource planning. No inference, downloads, disk writes for a probe or GPU allocation.

Public interface: discover(root, exe=None), plan_model(root, state_dir, model_path,
config, *, profile, exe, metadata, refresh). A plan is an admission estimate, not
a qualified tuning result. Never serialize the caller's config, env or credentials.
"""
from __future__ import annotations

import csv
import ctypes
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from strata_control import sysinfo, tune_machine, user_args
from strata_control.childenv import windows_no_window_kwargs

MODES = ('auto', 'performance', 'balanced', 'low-memory', 'quality', 'custom')
SCHEMA = 'hyperstrata.setup.plan.v1'
MIB = 1 << 20
GIB = 1 << 30


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def _json(path, maximum=4*MIB):
    try:
        st = path.stat()
        if stat.S_ISREG(st.st_mode) and not path.is_symlink() and st.st_size <= maximum:
            with path.open('rb') as f:
                data = f.read(maximum+1)
            if len(data) <= maximum:
                return json.loads(data)
    except (OSError, UnicodeError, ValueError, RecursionError):
        pass
    return None


def _run(argv, timeout=4):
    try:
        proc = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout,
                              **windows_no_window_kwargs())
        if not proc.returncode and len(proc.stdout) <= MIB:
            return proc.stdout.decode('utf-8-sig', 'replace').strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _cpu():
    row = tune_machine.cpu()
    row['name'] = row.get('model')
    logical = row.get('logical') or 1
    row['architecture'] = sysinfo.machine()
    row['available_logical'] = (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else logical)
    row['simd_os_reported'] = None
    row['physical_cores_by_efficiency_class'] = None
    if os.name == 'nt':
        try:
            k = ctypes.windll.kernel32
            proc, system = ctypes.c_size_t(), ctypes.c_size_t()
            if k.GetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.byref(proc), ctypes.byref(system)) and proc.value:
                row['available_logical'] = proc.value.bit_count()
            # May 2020 Windows SDK PF_* values. Absence of VNNI here is not a negative CPUID result.
            features = {10:'sse2', 13:'sse3', 36:'ssse3', 37:'sse4_1', 38:'sse4_2', 39:'avx',
                        40:'avx2', 41:'avx512f', 19:'neon', 43:'arm_dotprod'}
            row['simd_os_reported'] = [name for n,name in features.items() if k.IsProcessorFeaturePresent(n)]
            n = ctypes.c_uint32(0)
            k.GetLogicalProcessorInformationEx(0, None, ctypes.byref(n))
            if 0 < n.value <= 16*MIB:
                buf = ctypes.create_string_buffer(n.value)
                if k.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(n)):
                    data = buf.raw[:n.value]
                    i, classes = 0, {}
                    while i+10 <= len(data):
                        length = int.from_bytes(data[i+4:i+8], 'little')
                        if length < 10 or i+length > len(data):
                            break
                        cl = str(data[i+9])
                        classes[cl] = classes.get(cl, 0) + 1
                        i += length
                    if i == len(data):
                        row['physical_cores_by_efficiency_class'] = classes
        except (OSError, AttributeError, ValueError):
            pass
    elif sys.platform.startswith('linux'):
        try:
            # Use minimum ISA across processors rather than the union on mixed-core hosts.
            sets = [set(line.split(':',1)[1].split()) for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.split(':',1)[0].strip().lower() in {'flags','features'}]
            if sets:
                row['simd_os_reported'] = sorted(set.intersection(*sets) & {
                    'sse2','ssse3','sse4_1','sse4_2','avx','avx2','avx512f','avx_vnni','avx_vnni_int8',
                    'avx512vnni','avx512_vnni','neon','asimd','sve','sve2','i8mm','asimddp'})
        except (OSError, ValueError):
            pass
    return row


def _nvidia():
    # Physical inventory; it may differ from CUDA_VISIBLE_DEVICES / model ordinal mapping.
    if os.name == 'nt':
        # No PATH/current-directory GPU-tool discovery in a portable folder of model files.
        candidates = [Path(os.environ.get('SystemRoot', r'C:\Windows'))/'System32/nvidia-smi.exe',
                      Path(os.environ.get('ProgramW6432', os.environ.get('ProgramFiles',r'C:\Program Files')))/
                      'NVIDIA Corporation/NVSMI/nvidia-smi.exe']
        smi = next((str(p) for p in candidates if p.is_file()), None)
    else:
        smi = shutil.which('nvidia-smi')
    if not smi:
        return []
    common = ['index','uuid','name','driver_version','memory.total','memory.free']
    for cols in (common+['compute_cap'], common):
        raw = _run([smi,'--query-gpu='+','.join(cols),'--format=csv,noheader,nounits'])
        devices = []
        for vals in csv.reader(io.StringIO(raw or ''), skipinitialspace=True):
            if len(vals) != len(cols):
                continue
            r = dict(zip(cols, (val.strip() for val in vals)))
            def mib(key):
                return int(r[key]) if r[key].isdecimal() else None
            if r['index'].isdecimal():
                devices.append({'index':int(r['index']),'uuid':r['uuid'],'name':r['name'],'driver':r['driver_version'],
                                'total_mib':mib('memory.total'),'free_mib':mib('memory.free'),'sm':r.get('compute_cap')})
        if devices:
            return devices
    return []


def _storage():
    rows = []
    observed = False
    if os.name == 'nt':
        ps = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
        if ps.is_file():
            raw = _run([str(ps),'-NoProfile','-NonInteractive','-Command',
                       "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false);$ErrorActionPreference='Stop';"
                       "@(Get-PhysicalDisk | Select-Object DeviceId,FriendlyName,Size,@{n='Bus';e={[string]$_.BusType}}) "
                       "| ConvertTo-Json -Compress"], timeout=7)
            try:
                vals = json.loads(raw) if raw else None
                if isinstance(vals, (list, dict)):
                    observed = True
                    for d in (vals if isinstance(vals,list) else [vals]):
                        rows.append({'id':str(d['DeviceId']),'model':d.get('FriendlyName'),'bus':d.get('Bus'),
                                     'capacity_bytes':int(d['Size'])})
            except (TypeError, ValueError, KeyError):
                observed = False
    elif sys.platform.startswith('linux'):
        try:
            for d in Path('/sys/block').iterdir():
                if not (d/'device').exists() or d.name.startswith(('loop','ram','zram','dm-')):
                    continue
                try:
                    model = (d/'device/model').read_text().strip() if (d/'device/model').exists() else None
                    rows.append({'id':d.name,'model':model,'bus':'NVMe' if re.fullmatch(r'nvme\d+n\d+',d.name) else None,
                                 'capacity_bytes':int((d/'size').read_text().strip())*512})
                except (ValueError,OSError):
                    continue
            observed = bool(rows)
        except OSError:
            pass
    if not observed:
        count = None
    elif os.name == 'nt':
        count = sum(str(r['bus']).lower()=='nvme' for r in rows)
    else:
        count = len({re.fullmatch(r'(nvme[0-9]+)n[0-9]+',r['id']).group(1) for r in rows if r['bus']=='NVMe'})
    return {'devices':rows,'visible_nvme_count':count,'bandwidth_Bps':None,
            'bandwidth_status':'not measured; setup can sample buffered reads of an explicitly selected local file'}


def sample_storage(model_file, *, limit_mib=64):
    """Owner-opted-in buffered sequential read, no raw device, write, destructive or direct I/O.
    This measures this file through the OS cache, not peak or uncached hardware bandwidth.
    """
    if type(limit_mib) is not int or not 1 <= limit_mib <= 64:
        raise ValueError('read sample limit must be 1..64 MiB')
    path = Path(model_file).expanduser().resolve()
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError('read sample requires an ordinary local model file, not a disk device or directory')
    if os.name == 'nt' and (str(path).startswith(chr(92)*2) or
                            ctypes.windll.kernel32.GetDriveTypeW(str(path.anchor)) not in (2,3,6)):
        raise ValueError('read sample requires an ordinary local volume')
    # Nonblocking open and fstat prevent blocking on a FIFO swapped in after path.stat().
    fd = os.open(path, os.O_RDONLY | getattr(os,'O_BINARY',0) | getattr(os,'O_NONBLOCK',0))
    with os.fdopen(fd,'rb',buffering=0) as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size < MIB:
            raise ValueError('read sample needs a regular file of at least 1 MiB')
        maximum = min(st.st_size, limit_mib*MIB)
        buf = memoryview(bytearray(MIB))
        read = 0
        start = time.monotonic_ns()
        while read < maximum:
            n = f.readinto(buf[:min(maximum-read,len(buf))])
            if not n:
                break
            read += n
        elapsed = time.monotonic_ns()-start
        if read != maximum or elapsed <= 0:
            raise OSError('file changed or produced an incomplete read sample')
    return {'scope':'selected file, buffered read including OS cache; not drive peak','bytes':read,
            'seconds':elapsed/1e9,'read_Bps':int(read*1e9/elapsed),'writes_bytes':0}


def _cuda():
    api = None
    try:
        # Windows: load only System32's graphics-driver DLL, never a DLL in the working directory.
        lib = ctypes.WinDLL('nvcuda.dll', winmode=0x800) if os.name == 'nt' else ctypes.CDLL('libcuda.so.1')
        v = ctypes.c_int()
        if lib.cuDriverGetVersion(ctypes.byref(v)) == 0 and v.value:
            api = f'{v.value//1000}.{(v.value%1000)//10}'
    except (OSError, AttributeError):
        pass
    toolkit = None
    for var in ['CUDA_PATH','CUDA_HOME']:
        raw = os.environ.get(var)
        if not raw:
            continue
        path = Path(raw.strip('"'))
        info = _json(path/'version.json', MIB) if path.is_absolute() else None
        if isinstance(info,dict) and isinstance(info.get('cuda'),dict):
            toolkit = info['cuda'].get('version')
        if toolkit:
            break
    return {'driver_api_max_version':api,'toolkit_version':toolkit}


def discover(root, exe=None, *, include_storage=True):
    """Read machine state once per setup/short launch, never run in token callbacks."""
    root = Path(root)
    suffix = '.exe' if os.name == 'nt' else ''
    dense = next((p for p in (root/('hyperstrata-dense'+suffix),root/'terminal/engine-hyper'/('hyperstrata-dense'+suffix),root/'terminal/engine-dense'/('hyperstrata-dense'+suffix))
                  if p.is_file()), None)
    version = (root/'HYPERSTRATA_VERSION').read_text(encoding='ascii').strip()
    receipt = _json(Path(exe).parent/'BUILD.json') if exe else None
    valid = (isinstance(receipt,dict) and receipt.get('schema')=='hyperstrata-native-build-v1'
             and receipt.get('product_version')==version and isinstance(receipt.get('files'),dict))
    gpu = _nvidia()
    result = {'schema':'hyperstrata.setup.hardware.v1', 'os':sysinfo.system(), 'build':sysinfo.version(),
              'cpu':_cpu(), 'ram':tune_machine.memory(), 'gpus':gpu, 'cuda':_cuda(),
              'backends':{'cpu_dense_worker_present':bool(dense),'cuda_gpu_hardware_seen':bool(gpu),
                          'compiled_backend_from_receipt':receipt.get('backend') if valid else None},
              'native':{'selected':bool(exe),'product_version':version,
                        'recorded_backend':receipt.get('backend') if valid else None,
                        'manifest':receipt.get('source_manifest_sha256') if valid else None,
                        'executable_recorded_sha256':receipt['files'].get(Path(exe).name) if valid else None,
                        'qualification':'inventory only; backend launch not tested'}}
    if include_storage:
        result['storage'] = _storage()
    return result


def _facts(metadata, model_path):
    meta = metadata or {}
    path = Path(model_path).expanduser().resolve()
    st = path.stat()
    if not stat.S_ISREG(st.st_mode) and not stat.S_ISDIR(st.st_mode):
        raise ValueError('model must be a regular file or local model directory')
    arch = meta.get('architecture', meta.get('general.architecture'))
    size = meta.get('weight_bytes')
    split = re.fullmatch(r'(.+)-(\d{5})-of-(\d{5})\.gguf',path.name,re.I)
    shard_sig = []
    if split and not meta.get('identity'):
        prefix, _, total = split.groups()
        n = int(total)
        if not 1 <= n <= 10000:
            raise ValueError('invalid GGUF shard count')
        for i in range(1,n+1):
            s = path.with_name(f'{prefix}-{i:05d}-of-{total}.gguf').stat()
            shard_sig.append((s.st_size,s.st_mtime_ns))
        if not size:
            size = sum(x[0] for x in shard_sig)
    if not size and not split and path.is_file():
        size = st.st_size
    return {'source':str(path),'identity':_hash([str(path),st.st_size,st.st_mtime_ns,meta.get('identity'),shard_sig]),
            'architecture':arch,'weight_bytes':size,'quantization':meta.get('quantization'),
            'context_trained':meta.get('context_length') or meta.get(f'{arch}.context_length')}


def _atomic(path, report):
    from hyper_owned_state import private_dir
    private_dir(path.parent)
    name = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8',dir=path.parent,delete=False) as out:
            name = out.name
            json.dump(report,out,ensure_ascii=False,indent=2,allow_nan=False)
            out.write('\n')
        os.replace(name,path)
        name = None
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)


def _dense_memory(shape, packed_bytes, free_ram_mib, trained):
    """CPU worker allocates fp32 K+V for min(context, window), checked against 16 GiB.
    'Estimated' below assumes resident weight pages and room for OS/scratch; it is not admission.
    """
    def pos(k):
        x = shape.get(k)
        return x if type(x) is int and 0 < x <= (1 << 28) else None
    h,l,e = pos('head_count'),pos('block_count'),pos('embedding_length')
    hk = pos('head_count_kv') or h
    hd = pos('key_length') or ((e//h) if h and e and e%h==0 else None)
    if not (hk and hd and l):
        return {'memory_estimate':'not enough geometry in metadata'}
    per_token = 8*hk*hd*l
    limit = min(trained,1<<20) if type(trained) is int and trained>0 else 1<<20
    window = pos('sliding_window') or limit
    def ctx_for(b):
        slots = b//per_token
        return limit if slots>=window else min(slots,limit)
    hard = 16*GIB
    mem = {'cpu_kv_bytes_per_position':per_token,'cpu_kv_hard_limit_bytes':hard,
           'context_upper_bound_from_kv_and_model':ctx_for(hard),'estimated_resident_context':None}
    if type(packed_bytes) is int and type(free_ram_mib) is int:
        free_bytes = free_ram_mib*MIB
        room = max(0, free_bytes - packed_bytes - max(2*GIB, free_bytes//5))
        mem['estimated_resident_context'] = ctx_for(min(room,hard))
        mem['estimate_basis'] = 'All packed pages resident + reserve max(2 GiB, 20% free RAM) for scratch and OS. Not a guarantee; mmap permits nonresident weights.'
    return mem


def _placement(meta, gpu_free_mib, host_free_mib):
    """Conditional budget, never pretend a byte counter in a plan is actual device residency."""
    if type(gpu_free_mib) is not int or type(host_free_mib) is not int:
        return None
    payload, experts = meta.get('known_payload_bytes'),meta.get('expert_bytes')
    if not(type(payload) is int and type(experts) is int and 0 < experts <= payload):
        return None
    trunk = payload-experts
    spare = max(0, gpu_free_mib*MIB-max(GIB, gpu_free_mib*MIB//5)-trunk)
    gpu = min(experts,spare)
    host = min(experts-gpu,max(0,host_free_mib*MIB-4*GIB))
    return {'basis':'capacity envelope only: all nonexpert weights on GPU; leave max(1 GiB,20% free VRAM) and 4 GiB host RAM. Actual KV/workspace/dynamic tiering differ.',
            'nonexpert_packed_bytes':trunk,'expert_packed_bytes':experts,'gpu_expert_estimate_bytes':gpu,
            'host_expert_estimate_bytes':host,'disk_expert_estimate_bytes':experts-gpu-host}


def plan_model(root, state_dir, model_path, config, *, profile='auto', exe=None, metadata=None, refresh=False):
    """Fresh hardware pressure + immutable config; cache is advice, never executable configuration."""
    if profile not in MODES:
        raise ValueError('profile must be one of '+', '.join(MODES))
    facts = _facts(metadata, model_path)
    host = discover(root,exe,include_storage=False)
    cfg = dict(config)
    args = list(cfg.get('args') or [])
    if not all(isinstance(s,str) for s in args):
        raise ValueError('malformed native config args')
    present = {s.split('=',1)[0] for key in ('args','user_args','args_written') for s in (cfg.get(key) or [])
               if isinstance(s,str) and s.startswith('--')}
    original = list(args)
    considered, warnings, chosen = {}, [], {}
    env = cfg.get('env') or {}
    def setting(key, value, reason):
        if key in present or value is None or profile == 'custom':
            return
        args.extend([key,str(value)])
        chosen[key] = value
        considered[key] = reason
    # A CUDA ordinal is NOT an nvidia-smi enumeration index. Do not select or assume card zero
    # on masked/multi-GPU runs, or when the model config pins an explicit device.
    masks = any(os.environ.get(k) is not None or k in env for k in ('CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES'))
    device = host['gpus'][0] if len(host['gpus'])==1 and not masks and '--layer-split' not in present else {}
    free = device.get('free_mib')
    free_ram = host['ram'].get('available_mib')
    cpu = host['cpu']
    meta = metadata or {}
    from hyper_dense_client import CANDIDATE_ARCHES
    dense = (meta.get('native_status') == 'native-dense-text-candidate' if meta.get('native_status')
             else facts['architecture'] in CANDIDATE_ARCHES)
    cores = min(cpu.get('physical') or cpu['available_logical'],cpu['available_logical'])
    if profile in ('performance','low-memory') and not dense and os.name=='nt' and cores and '--pin-workers' not in present:
        setting('--threads',min(256,max(1,cores-1 if profile=='performance' else cores//2)),
                'Bounded physical-core count within process affinity; not a measured optimum.')
    # Never substitute profile batch/scratch assumptions for a tuned seed, generic or split backend.
    native_profile = (facts.get('architecture') or cfg.get('arch')) == 'nemochonk'
    if free is not None and native_profile and host['native']['recorded_backend'] == 'cuda':
        desired = (2048 if profile=='performance' and free>=10*1024 else
                   256 if profile=='low-memory' or free<4*1024 else 512 if free<8*1024 else 1024)
        setting('--prompt-batch',desired,'Memory-headroom tier, native scheduler controls actual chunk size.')
        if profile=='low-memory':
            # Leave RAM for other apps. This cap controls cached EXPERT weights, not a model/RSS limit.
            if free_ram is not None:
                cap = max(0,(free_ram - 4096)//2)
                if cap >= 256:
                    setting('--ram-experts-mib',cap,'Half of currently available host RAM after a 4 GiB OS margin.')
    trained = facts.get('context_trained')
    if not dense and type(trained) is int and 0 < trained < 8192:
        # With no user request the engine default must not exceed the GGUF's native trained limit.
        setting('--max-context',trained,'Model training context below default 8192; no requested context changed.')
    if args != original:
        cfg['args'] = args
        if isinstance(cfg.get('args_written'),list):
            # Preserve ownership of manual options; stamp only new generated choices.
            cfg['args_written'] = list(cfg['args_written']) + args[len(original):]
    effective = user_args.merge(args,user_args.capture(cfg))
    def option(flag,default):
        for i in range(len(effective)-1,-1,-1):
            if effective[i]==flag and i+1<len(effective):
                return effective[i+1]
            if effective[i].startswith(flag+'='):
                return effective[i][len(flag)+1:]
        return default

    size = facts.get('weight_bytes')
    if free_ram is None or free is None or not isinstance(size,int):
        optimistic_disk = None
    else:
        optimistic_disk = max(0,size - (free + free_ram)*MIB)
        if optimistic_disk and not dense:
            warnings.append('Packed weights exceed currently free RAM + VRAM even before KV/workspaces. Disk streaming '
                            'depends on the native architecture; close competing apps or choose a smaller model explicitly.')
    if not dense and free is not None and free<2048:
        warnings.append('Less than 2 GiB free GPU memory. Close other GPU applications. No silent CPU fallback.')
    if not (host['backends']['cpu_dense_worker_present'] if dense else host['native']['selected']):
        warnings.append('No verified native executable selected. Install a matching runtime before running inference.')
    if not dense and (masks or len(host['gpus'])>1):
        warnings.append('GPU mapping is masked or ambiguous; per-device sizing deferred to native runtime.')
    stable={'native':host['native'],'os':host['os'],'os_build':host['build'],'cpu':cpu,'ram_mib':host['ram'].get('total_mib'),
            'gpus':[{k:v for k,v in g.items() if k!='free_mib'} for g in host['gpus']],'cuda':host['cuda'],
            'model':facts['identity'],'profile':profile,'planner':SCHEMA,'config_identity':_hash([original,cfg.get('user_args')]),
            'visible_devices':_hash([os.environ.get('CUDA_VISIBLE_DEVICES'),env.get('CUDA_VISIBLE_DEVICES'),
                                     os.environ.get('NVIDIA_VISIBLE_DEVICES'),env.get('NVIDIA_VISIBLE_DEVICES')])}
    cachekey = _hash(stable)
    cache = Path(state_dir)/'tuning'/('plan-'+cachekey+'.json')
    policy = {
        'profile':profile,'native_options_added':chosen,'decisions':considered,
        'context_tokens':option('--max-context',8192),'context_trained':trained,
        'maximum_safe_context':None,'context_admission':'Native allocator decides actual fit; no context reduction on failure.',
        'expert_placement':'Native allocator budgets expert slots using actual free memory, dense tensors, staging and KV.',
        'disk_required_bytes_lower_bound':optimistic_disk,
        'threads':option('--threads','native affinity/quota default'),
        'prompt_batch':option('--prompt-batch','native default'), 'micro_batch':'native adapter/chunk scheduler',
        'kv_cache':'Existing config or native architecture defaults. No representation change.',
        'memory_pool':'Configured VMM pool' if '--vram-pool' in present else 'Native default, no VMM override',
        'hsd':'Preserve explicit config and native policy; never enable unqualified wide verification',
        'kernel_stream_prefetch':'Native model/SM dispatch; no experimental switches enabled by the planner',
        'weights_quantization_preserved':True,'benchmark_performed':False}
    if dense:
        policy.update(context_tokens='explicit --context or prompt + output',prompt_batch='CPU scalar',
                      kv_cache='FP32 K and V in host RAM', expert_placement='CPU memory mapping; OS pages on demand',
                      hsd='not supported by CPU reference', micro_batch='one token',
                      memory_pool='not applicable',kernel_stream_prefetch='CPU operator path; no CUDA',
                      threads='bounded CPU worker threads',disk_required_bytes_lower_bound=(
                          max(0,size-free_ram*MIB) if type(size) is int and type(free_ram) is int else None))
        policy.update(_dense_memory(meta.get('shape') or {},size,free_ram,trained))
    else:
        policy['expert_memory_envelope'] = _placement(meta, free, free_ram)
    # Recompute and match current choices even on a cache hit: memory pressure changes every launch.
    # No model paths/credentials, executable paths, tokenizer tmp directories, or raw user args on disk.
    snap={'schema':SCHEMA,'fingerprint':cachekey,'model_identity':facts['identity'],'architecture':facts['architecture'],
          'quantization':facts['quantization'],'policy':policy,'warnings':warnings}
    old = None if refresh else _json(cache,MIB)
    hit = (old == snap)
    cache_path = str(cache)
    if not hit:
        try:
            _atomic(cache,snap)
        except (OSError,ValueError):
            cache_path = None
            warnings.append('Setup plan could not be cached; using current in-memory plan.')
    return {'config':cfg, 'profile':profile,'fingerprint':cachekey,'cache_path':cache_path,'cache_hit':hit,
            'model':facts,'hardware':host,'policy':policy,'decisions':considered,'warnings':warnings}
