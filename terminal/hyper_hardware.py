"""Local HAT v1. A measured host profile is not a GPU kernel qualification."""
import csv
import ctypes
import datetime
import hashlib
import io
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

SCHEMA="hyperstrata.hat.v1"

def command(argv, timeout=6):
    try:
        p=subprocess.run(argv, capture_output=True, timeout=timeout, text=True, errors="replace")
        return p.stdout.strip() if p.returncode==0 else None
    except (OSError,subprocess.TimeoutExpired):return None

def ram():
    if os.name=='nt':
        class Status(ctypes.Structure):
            _fields_=[('size',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(s,ctypes.c_ulonglong) for s in ('total','available','pf','apf','vm','avm','avm2')]
        s=Status();s.size=ctypes.sizeof(s)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):return {'total_bytes':s.total,'available_bytes':s.available}
    try:
        m=dict((a.split(':')[0],int(a.split()[1])*1024) for a in Path('/proc/meminfo').read_text().splitlines() if a.startswith(('MemTotal:','MemAvailable:')))
        return {'total_bytes':m['MemTotal'],'available_bytes':m.get('MemAvailable')}
    except (OSError,KeyError,ValueError):return {'total_bytes':None,'available_bytes':None}

def cpu():
    result={'name':platform.processor() or os.environ.get('PROCESSOR_IDENTIFIER') or None,'logical':os.cpu_count(),'available_logical':len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,'physical_cores':None,'packages':None}
    if os.name=='nt':
        ps=shutil.which('powershell') or shutil.which('pwsh')
        data=command([ps,'-NoProfile','-NonInteractive','-Command','@(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors) | ConvertTo-Json -Compress']) if ps else None
        try:
            v=json.loads(data);rows=v if isinstance(v,list) else [v]
            result.update(name=rows[0]['Name'],logical=sum(int(x['NumberOfLogicalProcessors']) for x in rows),physical_cores=sum(int(x['NumberOfCores']) for x in rows),packages=len(rows))
        except (ValueError,TypeError,KeyError,IndexError):pass
    else:
        try:
            rows={(p.read_text().strip(),(p.parent/'core_id').read_text().strip()) for p in Path('/sys/devices/system/cpu').glob('cpu[0-9]*/topology/physical_package_id')}
            if not rows:
                for block in Path('/proc/cpuinfo').read_text().split('\n\n'):
                    fields=dict((k.strip(),v.strip()) for k,v in (line.split(':',1) for line in block.splitlines() if ':' in line))
                    if 'physical id' in fields and 'core id' in fields:rows.add((fields['physical id'],fields['core id']))
            if rows:result.update(physical_cores=len(rows),packages=len({p for p,c in rows}))
            result['name']=next((a.split(':',1)[1].strip() for a in Path('/proc/cpuinfo').read_text().splitlines() if a.startswith('model name')),result['name'])
        except OSError:pass
    if os.name=='nt':
        from strata_control.tune_machine import _windows_cores
        physical,hybrid=_windows_cores()
        if physical:result.update(physical_cores=physical,hybrid_efficiency_classes=hybrid)
    elif Path('/sys/devices/cpu_core').exists() and Path('/sys/devices/cpu_atom').exists():
        result['hybrid_efficiency_classes']=True
    # Memory locality and P/E counts are not inferred from a marketing CPU name.
    result.setdefault('hybrid_efficiency_classes',None)
    return result

def gpu():
    smi=shutil.which('nvidia-smi')
    if not smi:return {'status':'unavailable','reason':'nvidia-smi not found','devices':[]}
    for cols in [('index','name','driver_version','memory.total','compute_cap'),('index','name','driver_version','memory.total')]:
        raw=command([smi,'--query-gpu='+','.join(cols),'--format=csv,noheader,nounits'])
        try:
            if not raw:continue
            devices=[]
            for row in csv.reader(io.StringIO(raw),skipinitialspace=True):
                if len(row)!=len(cols):raise ValueError()
                r=dict(zip(cols,row));devices.append({'index':int(r['index']),'name':r['name'],'driver':r['driver_version'],'vram_bytes':int(r['memory.total'])*1048576,'compute_capability':r.get('compute_cap')})
            return {'status':'measured','probe':'nvidia-smi','devices':devices}
        except (ValueError,KeyError):continue
    return {'status':'unavailable','reason':'no usable NVIDIA inventory returned','devices':[]}

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def inventory(exe,root):
    root=Path(root);h=hashlib.sha256()
    for path in (root/'hyperstrata.py',root/'terminal/hyper_hardware.py'):
        if path.is_file():h.update(path.read_bytes())
    native={'available':bool(exe),'name':Path(exe).name if exe else None,'sha256':digest(exe) if exe else None}
    return {'os':platform.system(),'os_release':platform.release(),'machine':platform.machine(),'cpu':cpu(),'ram':ram(),'nvidia':gpu(),'native':native,'host_cli_revision_sha256':h.hexdigest()}

def calibrate(host, directory, mib, repeats):
    if not 1<=mib<=64 or not 1<=repeats<=7:raise ValueError('size-mib must be 1..64, repeats 1..7')
    directory=Path(directory).resolve()
    if not directory.is_dir():raise ValueError('scratch directory does not exist')
    size=mib*1048576
    # Incompressible data, generated outside every measurement.
    source=memoryview(os.urandom(size));sink=memoryview(bytearray(size));sink[:]=source
    copies=[];writes=[];reads=[]
    for _ in range(repeats):
        start=time.perf_counter_ns()
        for i in range(8):sink[:]=source
        copies.append(8*size*1e9/max(1,time.perf_counter_ns()-start))
        with tempfile.TemporaryFile(dir=directory) as f:
            start=time.perf_counter_ns()
            if f.write(source)!=size:raise IOError('short write')
            f.flush();os.fsync(f.fileno())
            writes.append(size*1e9/max(1,time.perf_counter_ns()-start))
            f.seek(0);start=time.perf_counter_ns()
            if f.readinto(sink)!=size:raise IOError('short read')
            reads.append(size*1e9/max(1,time.perf_counter_ns()-start))
        if sink!=source:raise IOError('scratch copy mismatch')
    def metric(samples):return {'unit':'B/s','median':statistics.median(samples),'samples':samples}
    identity=dict(host,ram={'total_bytes':host['ram']['total_bytes']})
    return {'schema':SCHEMA,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'hardware':host,'identity_sha256':hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest(),'parameters':{'scratch_directory':str(directory),'bytes_per_sample':size,'rounds':repeats,'copy_iterations':8,'payload_bytes_written':size*repeats},'measurements':{'ram_copy_buffered':metric(copies),'file_write_fsync':metric(writes),'file_read_warm_buffered':metric(reads),'gpu_memory_bandwidth':{'status':'not_measured'},'pcie_bandwidth':{'status':'not_measured'},'kernel_latency':{'status':'not_measured'}},'selected_kernels':[],'model_configuration_changed':False}

def gpu_calibrate(path,device):
    if not path:return {'schema':1,'available':False,'reason':'native CUDA probe not built'}
    if device<0:raise ValueError('device cannot be negative')
    raw=command([str(path),'--device',str(device)],timeout=45)
    try:
        v=json.loads(raw)
        if not isinstance(v,dict) or v.get('schema')!=1:raise ValueError()
        if v.get('available') is False:return {'schema':1,'available':False,'reason':str(v.get('reason') or 'probe reports unavailable')}
        if v.get('available') is not True or v.get('device')!=device:raise ValueError()
        for k in ('d2d_payload_GB_s','pinned_h2d_GB_s','pinned_d2h_GB_s','tiny_kernel_device_us_per_launch'):
            if not all(isinstance(v[k][a],(int,float)) and math.isfinite(v[k][a]) and v[k][a]>0 for a in ('min','median','max')):raise ValueError()
            if not (v[k]['min'] <= v[k]['median'] <= v[k]['max']):raise ValueError()
        return v
    except (ValueError,TypeError,KeyError):
        return {'schema':1,'available':False,'reason':'native CUDA probe failed/timed out or returned invalid measurements'}
