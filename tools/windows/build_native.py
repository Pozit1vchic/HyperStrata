"""Offline Windows source build for HyperStrata. No install, tests, inference or GPU probes.

The child-only MSVC/CUDA/TEMP environment is constructed here, rather than relying
on cmd's quoting, delayed expansion and inherited settings from another developer shell.
"""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import ctypes
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
def envpath(name):
    value = os.environ.get(name, '').strip().strip('"')
    return Path(os.path.expandvars(value)).expanduser().resolve() if value else None

def tool(name, env, override=None, candidates=()):
    if override is not None:
        if not override.is_file():
            raise ValueError(f'Explicit {name} not found: {override}')
        return override
    found = shutil.which(name, path=env.get('PATH'))
    for maybe in (*candidates, found):
        if maybe and Path(maybe).is_file():
            return Path(maybe).resolve()
    raise ValueError(f'{name} not found. Use an installed toolchain or its explicit environment override.')

def same(a,b):
    return os.path.normcase(os.path.normpath(str(a))) == os.path.normcase(os.path.normpath(str(b)))

def build_temp():
    requested = envpath('HYPER_CUDA_TEMP') or ROOT/'cuda-temp'
    requested.mkdir(parents=True,exist_ok=True)
    # nvcc's temporary compiler-ID host .cpp is created by several subprocesses.
    # This is an actual write-probe (not a CUDA probe); it removes only its own file.
    try:
        with tempfile.NamedTemporaryFile(dir=requested, prefix='hyper-writable-'): pass
    except OSError as e:
        raise ValueError(f'CUDA temporary directory is not writable: {requested}. Set HYPER_CUDA_TEMP.') from e
    def safe(path): return path.isascii() and len(path) <= 120 and not any(c in path for c in ' &()!%^\t')
    if safe(str(requested)): return str(requested)
    buf = ctypes.create_unicode_buffer(32768)
    n = ctypes.windll.kernel32.GetShortPathNameW(str(requested), buf, len(buf))
    if 0 < n < len(buf) and safe(buf.value): return buf.value
    raise ValueError('Choose a short writable ASCII CUDA temp path without spaces, e.g. set HYPER_CUDA_TEMP=D:\\HyperTemp. The previous TEMP was not changed.')

class BuildLock:
    """One build/install transaction per source root; never remove a live lock file."""
    def __init__(self):self.handle=None
    def acquire(self):
        import msvcrt
        p=ROOT/'build-logs'/'hyperstrata-build.lock'
        self.handle=p.open('a+b')
        try:
            if self.handle.tell()==0:self.handle.write(b'\0');self.handle.flush()
            self.handle.seek(0)
            msvcrt.locking(self.handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as e:
            self.handle.close();self.handle=None
            raise ValueError('Another HyperStrata build owns this source tree. Wait for it to finish; no existing build is stopped.') from e
    def close(self):
        if self.handle is not None:
            import msvcrt
            try:self.handle.seek(0);msvcrt.locking(self.handle.fileno(),msvcrt.LK_UNLCK,1)
            except OSError:pass # Closing the descriptor releases the OS-owned lock.
            finally:self.handle.close();self.handle=None


class Log:
    def __init__(self):
        folder = ROOT/'build-logs'
        folder.mkdir(exist_ok=True)
        self.path = folder/('hyperstrata-build-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+f'-{os.getpid()}.log')
        self.file = self.path.open('x',encoding='utf-8',newline='\n')
        self.raw = self.path.with_suffix('.raw.log').open('xb')
        self.tail = collections.deque(maxlen=200)
        self.quiet = os.environ.get('HYPER_FULL_WARNINGS','0')!='1'
        self.hidden_warnings=0
    def write(self,line,show=True):
        # Represent unencodable console characters without losing any native messages in the full UTF-8 log.
        if show:print(line,flush=True)
        self.file.write(line+'\n'); self.file.flush()
    def run(self, args, env):
        self.tail.clear()
        cmd=[str(x) for x in args]
        self.write('$ '+subprocess.list2cmdline(cmd))
        with subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
            with p.stdout as stream:
                last_progress = 0.0
                omitted = 0
                warning_continuation=False
                for raw in stream:
                    self.raw.write(raw)
                    try: text=raw.decode('utf-8')
                    except UnicodeDecodeError: text=raw.decode('mbcs', errors='replace')
                    line=text.rstrip('\r\n')
                    # The complete native output is written above, even if a warning is not
                    # shown on the console. Never hide an error/failure or change its exit code.
                    is_error=bool(re.search(r'(?i)\b(?:fatal\s+)?error(?:\s+[A-Z]+[0-9]+|\s*#[0-9]+-D)?\s*:|CMake Error\b|FAILED:|ninja: build stopped|\bLNK[12][0-9]{3}\b|ошибка|фатальн',line))
                    is_warning=bool(re.search(r'(?i)\bwarning(?:\s+(?:[A-Z]+[0-9]+|#[0-9]+-D))?\s*:|^CMake Warning\b',line))
                    continuation=warning_continuation and not is_error and (not line.strip() or line[:1].isspace() or 'Remark: The warnings can be suppressed' in line)
                    warning_continuation=not is_error and (is_warning or continuation)
                    routine = re.fullmatch(r'\[\s*\d+/\s*\d+\] Building (?:CUDA|CXX|C|ASM) object [^\r\n]+\.(?:obj|o)',line)
                    now=time.monotonic();show=True
                    if self.quiet and routine:
                        show = now-last_progress >= 5
                        if show:last_progress=now
                        else:omitted+=1
                    if self.quiet and not is_error and warning_continuation:
                        if is_warning:self.hidden_warnings+=1
                        show=False
                    self.write(line,show=show);self.tail.append(line)
                self.raw.flush()
                if omitted:self.write(f'({omitted} routine Ninja progress lines left in full log.)')
            return p.wait()

def x64_env(env,log):
    def is_x64_cl():
        cl=shutil.which('cl.exe',path=env.get('PATH'))
        return cl and (env.get('VSCMD_ARG_TGT_ARCH','').lower() in ('x64','amd64') or bool(re.search(r'[\\/]host(?:x64|x86|arm64)[\\/]x64[\\/]',cl,re.I)))
    if is_x64_cl() and env.get('INCLUDE') and env.get('LIB'):return env
    pf=Path(env.get('PROGRAMFILES(X86)') or r'C:\Program Files (x86)')
    vsroot=envpath('HYPER_VCVARS64')
    if vsroot and not vsroot.is_file():raise ValueError(f'HYPER_VCVARS64 does not exist: {vsroot}')
    if not vsroot:
        finder=pf/'Microsoft Visual Studio'/'Installer'/'vswhere.exe'
        if finder.is_file():
            result=subprocess.run([str(finder),'-latest','-products','*','-version','[17.0,18.0)','-requires','Microsoft.VisualStudio.Component.VC.Tools.x86.x64','-property','installationPath','-utf8'],cwd=ROOT,env=env,capture_output=True,timeout=20)
            loc=result.stdout.decode('utf-8-sig',errors='replace').strip()
            if result.returncode==0 and loc:
                candidate=Path(loc)/'VC/Auxiliary/Build/vcvars64.bat'
                if candidate.is_file():vsroot=candidate
        if not vsroot:
            for base in (pf,Path(env.get('PROGRAMFILES') or r'C:\Program Files')):
                for edition in ('BuildTools','Community','Professional','Enterprise'):
                    p=base/'Microsoft Visual Studio'/'2022'/edition/'VC/Auxiliary/Build/vcvars64.bat'
                    if p.is_file():vsroot=p;break
                if vsroot:break
    if not vsroot:raise ValueError('MSVC x64 tools not found. Use an x64 Native Tools prompt or set HYPER_VCVARS64 to vcvars64.bat.')
    # Never print the inherited environment (it may contain credentials).
    env=dict(env,HYPER_BUILD_VCVARS_SCRIPT=str(vsroot))
    old_target=env.get('VSCMD_ARG_TGT_ARCH','').lower()
    if old_target and old_target not in ('x64','amd64'):
        raise ValueError(f'This shell is initialized for {old_target}; use a fresh, normal PowerShell or x64 Native Tools prompt. No global setting changed.')
    command='call "%HYPER_BUILD_VCVARS_SCRIPT%" >nul && set'
    shell=str(Path(env.get('SYSTEMROOT',r'C:\Windows'))/'System32/cmd.exe')
    # cmd parses the text following /c; list2cmdline's backslash-escaped quotes are C runtime syntax, not CMD syntax.
    r=subprocess.run(f'"{shell}" /d /u /c {command}',executable=shell,cwd=ROOT,env=env,capture_output=True,timeout=120)
    if r.returncode:raise ValueError(f'MSVC x64 initialization failed ({r.returncode}); start a fresh x64 Native Tools prompt.')
    for line in r.stdout.decode('utf-16le',errors='replace').splitlines():
        k,sep,v=line.partition('=')
        if sep and k:env[k.upper()]=v
    # In a plain Python dict, environment names from CMD may change capitalization.
    env={k.upper():v for k,v in env.items()}
    if not shutil.which('cl.exe',path=env.get('PATH')) or not env.get('INCLUDE') or not env.get('LIB'):
        raise ValueError('vcvars64 returned without a usable cl.exe, INCLUDE or LIB.')
    log.write('MSVC x64 environment: '+str(vsroot))
    return env

def find_cuda(env):
    explicit=envpath('CUDA_PATH')
    if explicit:return tool('nvcc.exe',env,explicit/'bin/nvcc.exe'),explicit
    located=shutil.which('nvcc.exe',path=env.get('PATH'))
    if located:
        nv=Path(located).resolve()
        return nv,nv.parent.parent
    pf=Path(os.environ.get('ProgramFiles') or r'C:\Program Files')/'NVIDIA GPU Computing Toolkit'/'CUDA'
    def ver(p):return tuple(int(i) for i in re.findall(r'\d+',p.name))
    for folder in sorted(pf.glob('v*'),key=ver,reverse=True):
        if (folder/'bin/nvcc.exe').is_file():return folder/'bin/nvcc.exe',folder
    raise ValueError('NVIDIA CUDA Toolkit not found. Set CUDA_PATH to the installed toolkit (e.g. CUDA 12.9), not its bin directory.')

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()

def content_tree(paths):
    """Fingerprint actual source bytes, not ZIP/NTFS timestamps.
    Build products must live outside engine and vision source roots.
    """
    # Bound parallel readers independent of CUDA/Ninja worker count. Hash every
    # actual byte even for reused mtimes; no persistent hash-by-stat cache.
    paths_by_key={}
    for path in paths:
        if path.is_file():
            paths_by_key[path.relative_to(ROOT).as_posix()]=path
        elif path.is_dir():
            for folder,dirs,names in os.walk(path,followlinks=False):
                dirs[:]=sorted(d for d in dirs if d not in ('.git','.venv','__pycache__','CMakeFiles')
                               and not (d.startswith(('build-','cmake-build-')) and
                                        (Path(folder)/d/'CMakeCache.txt').is_file()))
                for name in sorted(names):
                    f=Path(folder)/name
                    if f.is_file() and not f.is_symlink() and f.suffix not in ('.pyc','.pyo'):
                        paths_by_key[f.relative_to(ROOT).as_posix()]=f
    # Each worker handles a small block to avoid one Future per small header.
    items=list(paths_by_key.items())
    blocks=[items[i:i+48] for i in range(0,len(items),48)]
    def block(batch):return [(key,digest(path)) for key,path in batch]
    workers=int(os.environ.get('HYPER_HASH_READERS','4'))
    if not 1<=workers<=8:raise ValueError('HYPER_HASH_READERS must be 1..8 (use 1 on rotational disks).')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pair for result in pool.map(block,blocks) for pair in result)

def content_id(files):
    return hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def release_identity(actual):
    """The shipped release manifest, if present, must still describe sources.
    We intentionally do not hash models, configs, or user Python environments.
    """
    manifest=ROOT/'HYPERSTRATA_SOURCE_SHA256.txt'
    version=(ROOT/'HYPERSTRATA_VERSION').read_text(encoding='ascii').strip()
    if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.-]+)?',version):
        raise ValueError('Invalid HYPERSTRATA_VERSION')
    if not manifest.is_file():return version,None
    prefixes=('engine/','terminal/tools/vision/')
    declared={}
    for line in manifest.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        m=re.fullmatch(r'([a-fA-F0-9]{64})  (.+)',line)
        if not m:raise ValueError('Invalid HYPERSTRATA_SOURCE_SHA256.txt entry')
        path=m[2]
        if path.startswith(prefixes) or path=='HYPERSTRATA_VERSION':
            if path in declared:raise ValueError('Duplicate source file in release manifest: '+path)
            declared[path]=m[1].lower()
    mismatches=[k for k,v in declared.items() if actual.get(k)!=v]
    unexpected=[k for k in actual if k.startswith(prefixes) and k not in declared
                and Path(k).suffix.lower() not in ('.md','.rst')]
    if not declared or 'HYPERSTRATA_VERSION' not in declared or mismatches or unexpected:
        raise ValueError('The release manifest does not describe this source tree. Apply the complete matching source/overlay (no build was started); first mismatches: '+', '.join(mismatches[:8])+'; unexpected inputs: '+', '.join(unexpected[:8]))
    return version,digest(manifest)

def stage_files(all_files,source):
    if same(source,ROOT/'engine'):
        return {k:v for k,v in all_files.items() if k.startswith('engine/') or k in ('HYPERSTRATA_VERSION','HYPERSTRATA_SOURCE_SHA256.txt')}
    # vision imports engine/include, diagnostics, branding and vendored headers.
    return {k:v for k,v in all_files.items() if k.startswith(('engine/include/','engine/cmake/','engine/third_party/','engine/src/hyper/branding/','terminal/tools/vision/')) or k=='HYPERSTRATA_VERSION'}

def json_atomic(path,value):
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n',encoding='utf-8')
        os.replace(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()

def build_signature(folder):
    return {p:digest(folder/p) for p in ('CMakeCache.txt','build.ninja') if (folder/p).is_file()}

def build_state(folder):
    try:
        state=json.loads((folder/'hyperstrata-build-inputs.json').read_text(encoding='utf-8'))
        if (state.get('schema')==1 and isinstance(state.get('files'),dict)
            and re.fullmatch(r'[a-f0-9]{32}',state.get('epoch',''))
            and state.get('layout')==build_signature(folder) and len(state['layout'])==2
            and isinstance(state.get('marked_ns'),int)):
            return state
    except (OSError,ValueError,TypeError,AttributeError):pass
    return None

def bind_source_files(folder,files,toolchain,log):
    """Ninja trusts mtimes, so restored ZIP entries can otherwise use stale objects.
    On a first/unbound tree, change a global build-only compile definition once.
    For already bound trees, invalidate content-changed inputs with real mtimes.
    No tree is explicitly cleaned; prior successful objects remain usable if valid.
    """
    prior=build_state(folder)
    now=time.time_ns()
    # Lost state, clock skew, changed toolchain or changed input inventory:
    # force command invalidation. An added header can satisfy an old
    # __has_include expression despite being absent from the old depfile.
    if (not prior or prior['marked_ns']>now or prior.get('toolchain')!=toolchain
            or prior['files'].keys()!=files.keys()):
        epoch=uuid.uuid4().hex
        log.write('Fresh source binding: compiler-command epoch '+epoch+' (unbound, changed toolchain or source inventory).')
        return epoch,True
    changed=[k for k,v in files.items() if prior['files'].get(k)!=v]
    # Avoid future timestamps: if a copied tree contains a clock-skewed output a
    # fresh epoch is safer. Source mtime changes are needed only on changed inputs.
    for k in changed:
        # All paths originated from our own walk, not from user-provided JSON.
        path=ROOT/k
        if path.stat().st_mtime_ns<=prior['marked_ns']:
            os.utime(path,ns=(path.stat().st_atime_ns,now))
    if changed:log.write(f'{len(changed)} source content changes marked for Ninja dependency invalidation.')
    return prior['epoch'],False

def record_source_binding(folder,files,epoch,recipe,toolchain):
    json_atomic(folder/'hyperstrata-build-inputs.json',dict(schema=1,files=files,epoch=epoch,
        recipe=recipe,toolchain=toolchain,layout=build_signature(folder),marked_ns=time.time_ns()))

def cache_entries(folder):
    cache=folder/'CMakeCache.txt'
    if not cache.is_file():return {}
    out={}
    for line in cache.read_text(encoding='utf-8',errors='replace').splitlines():
        if line.startswith(('#','//')):continue
        m=re.match(r'^([^:]+):[^=]+=(.*)$',line)
        if m:out[m[1]]=m[2]
    return out

def compatible(folder,source,ninja,nvcc,cl):
    c=cache_entries(folder)
    if not c:
        # Never configure over a different project's non-empty directory without an identifying CMake cache.
        if folder.is_dir() and any(folder.iterdir()):return False
        return True
    for key,value in [('CMAKE_HOME_DIRECTORY',source),('CMAKE_MAKE_PROGRAM',ninja),('CMAKE_C_COMPILER',cl),('CMAKE_CXX_COMPILER',cl)]:
        if key in c and c[key] and not same(c[key],value):return False
    if nvcc and c.get('CMAKE_CUDA_COMPILER') and not same(c['CMAKE_CUDA_COMPILER'],nvcc):return False
    return c.get('CMAKE_GENERATOR')=='Ninja' and 'CMAKE_HOME_DIRECTORY' in c

def workspace(base,source,ninja,nvcc,cl,signature,log):
    # A prior recovery is reused incrementally. Never clean the original user's tree.
    key=hashlib.sha256(signature.encode()).hexdigest()[:10]
    alt=base.with_name(base.name+'-recover-'+key)
    if alt.is_dir() and compatible(alt,source,ninja,nvcc,cl) and (alt/'build.ninja').is_file():
        return alt,alt
    if compatible(base,source,ninja,nvcc,cl):return base,alt
    if not compatible(alt,source,ninja,nvcc,cl):raise ValueError(f'Both build directories belong to a different configuration. Choose a new HYPER_BUILD_DIR. Left both untouched: {base}, {alt}')
    log.write('Keeping incompatible/unidentified existing tree unchanged; using '+str(alt))
    return alt,alt

def build_stage(label,source,base,targets,extra,common,cmake,ninja,nvcc,cl,jobs,env,log,files):
    ident='|'.join(map(str,(source,ninja,nvcc,cl,*common,*extra)))
    cur,repair=workspace(base,source,ninja,nvcc,cl,ident,log)
    def configure(d,epoch):
        return log.run([cmake,'-S',source,'-B',d,'-G','Ninja',*common,*extra,
                        '-DHYPERSTRATA_BUILD_EPOCH='+epoch],env)
    def diagnostic(d):
        opts=[d/'CMakeFiles/CMakeConfigureLog.yaml',d/'CMakeFiles/CMakeError.log']
        for f in opts:
            if f.is_file():log.write('CMake diagnostics: '+str(f))
    recipe=hashlib.sha256(ident.encode()).hexdigest()
    toolchain=content_id({**{str(p):digest(p) for p in (cmake,ninja,cl,nvcc) if p},
        **{k:env.get(k,'') for k in ('INCLUDE','LIB','LIBPATH','VCTOOLSVERSION','WINDOWSSDKVERSION',
                                     'CL','_CL_','CFLAGS','CXXFLAGS','CUDAFLAGS','LDFLAGS')}})
    epoch,rebind=bind_source_files(cur,files,toolchain,log)
    prior=build_state(cur)
    log.write('=== '+label+' configure ===')
    # CMake and Ninja still own the dependency graph; skip a redundant manual
    # configure only for the same actual source bytes and the same intact cache.
    if not rebind and prior and prior['files']==files and prior.get('recipe')==recipe:
        log.write('Same source content and configure recipe; Ninja will check generated dependencies.')
        rc=0
    else:
        rc=configure(cur,epoch)
    if rc:
        last='\n'.join(log.tail).lower()
        diagnostic(cur)
        id_error=any(x in last for x in ('compiler identification','compileridcuda','failed to detect a default cuda architecture','cmake_cuda_compiler','cuda compiler is not able to compile'))
        if nvcc and id_error and cur!=repair and not repair.exists():
            log.write('CUDA compiler identification failed. Single retry in a new sibling tree; failed cache retained: '+str(cur))
            cur=repair
            epoch,rebind=bind_source_files(cur,files,toolchain,log)
            rc=configure(cur,epoch)
        if rc:
            diagnostic(cur);raise ValueError(f'{label} configure failed (exit {rc}). No files in terminal/engine-hyper changed.')
    # Save the resolved graph before compile, so an ordinary failed translation
    # unit does not cost another full rebuild on the next attempt.
    record_source_binding(cur,files,epoch,recipe,toolchain)
    log.write('=== '+label+' compile/link ===')
    rc=log.run([cmake,'--build',cur,'--target',*targets,'--parallel',str(jobs)],env)
    if rc:raise ValueError(f'{label} build failed ({rc}). Compiler diagnostics are above. Build tree retained for incremental retry: {cur}')
    record_source_binding(cur,files,epoch,recipe,toolchain)
    return cur

def install(outputs,dest,log,stage_parent=None):
    # Compare exact bytes, not timestamps: a no-op rebuild must not duplicate
    # hundreds of MiB or replace a still-running identical executable.
    changed=[]
    for source,name in outputs:
        if not source.is_file() or source.stat().st_size==0:raise ValueError(f'Expected linked target is missing/empty: {source}')
        target=dest/name
        if target.is_dir():raise ValueError(f'Destination is a directory: {target}')
        if target.is_file() and not target.is_symlink() and source.stat().st_size==target.stat().st_size and digest(source)==digest(target):
            log.write('Unchanged (SHA-256 identical): '+name)
            continue
        changed.append((source,name))
    if not changed:
        log.write('All linked local targets already installed; no files replaced.')
        return
    outputs=changed
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage_parent=stage_parent or dest.parent
    with tempfile.TemporaryDirectory(dir=stage_parent,prefix='hyper-build-install-') as name:
        stage=Path(name)
        for src,n in outputs:shutil.copy2(src,stage/n)
        dest.mkdir(exist_ok=True)
        # Preserve unexpected sidecars/configs. Keep rollback copies outside the staging dir until install succeeds.
        backup=stage_parent/('hyper-build-backup-'+uuid.uuid4().hex)
        backup.mkdir()
        changes=[]
        try:
            for _,n in outputs:
                target=dest/n
                if target.is_dir():raise ValueError(f'Destination is a directory: {target}')
                had=target.exists()
                if had:os.replace(target,backup/n)
                changes.append((n,had))
                os.replace(stage/n,target)
        except (OSError,ValueError,KeyboardInterrupt):
            failed=False
            for n,had in reversed(changes):
                try:
                    if had:os.replace(backup/n,dest/n)
                    elif (dest/n).exists():(dest/n).unlink()
                except OSError:failed=True
            if failed:log.write('Rollback incomplete. RETAINED original binary copies at '+str(backup))
            else:backup.rmdir()
            raise
        # These are backup copies created by THIS transaction only, never user directories.
        shutil.rmtree(backup)
    log.write('Installed all linked local targets in '+str(dest))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs',nargs='?',type=int,default=6)
    parser.add_argument('--scope',choices=('full','runtime'),default='full',
                        help='runtime: main native text engine + CPU vision + CPython helpers; full: all utilities and both vision readers')
    parser.add_argument('--nvcc-threads',type=int,default=0,
                        help='explicit nvcc internal threads for GPU targets (default 0, compiler default)')
    parser.add_argument('--gpu-jobs',type=int,default=0,
                        help='separate Ninja pool limit for heavy GPU targets (default 0, no extra limit)')
    args=parser.parse_args()
    if not 1<=args.jobs<=128:parser.error('JOBS must be an integer from 1 to 128')
    if not 0<=args.nvcc_threads<=16:parser.error('--nvcc-threads must be 0..16')
    if not 0<=args.gpu_jobs<=args.jobs:parser.error('--gpu-jobs must be 0..JOBS')
    if args.nvcc_threads and args.jobs*args.nvcc_threads>128:parser.error('aggregate nvcc worker budget exceeds 128')
    if os.name!='nt':parser.error('This entry point builds for Windows from a Windows host.')
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(errors='backslashreplace')
    log=Log();lock=BuildLock()
    try:
        lock.acquire()
        print('Full native stdout + stderr log:',log.path,flush=True)
        env={k.upper():v for k,v in os.environ.items()};tmp=build_temp();env.update(TMP=tmp,TEMP=tmp,TMPDIR=tmp);log.write('nvcc temporary directory (this process tree): '+tmp)
        env=x64_env(env,log)
        # Initialization scripts can set their own TEMP; pin the safe directory again.
        env.update(TMP=tmp,TEMP=tmp,TMPDIR=tmp)
        nvcc,cuda=find_cuda(env);cl=tool('cl.exe',env);scripts=Path(sys.executable).resolve().parent
        dirs=(scripts,ROOT/'terminal/.venv/Scripts')
        cmake=tool('cmake.exe',env,envpath('HYPER_CMAKE'),[d/'cmake.exe' for d in dirs])
        ninja=tool('ninja.exe',env,envpath('HYPER_NINJA'),[d/'ninja.exe' for d in dirs])
        for key in list(env):
            if key.upper()=='PATH':env['PATH']=env.pop(key);break
        env.update(CUDA_PATH=str(cuda),CUDACXX=str(nvcc),CUDAHOSTCXX=str(cl))
        env['PATH']=os.pathsep.join(map(str,(cuda/'bin',*(p for p in (cuda/'bin/x64',) if p.is_dir()),env.get('PATH',''))))
        arch=os.environ.get('HYPER_CUDA_ARCH','120')
        if not re.fullmatch(r'(?:native|(?:\d+[af]?(?:-real|-virtual)?)(?:;\d+[af]?(?:-real|-virtual)?)*)',arch):raise ValueError('HYPER_CUDA_ARCH must be a CMake CUDA architecture such as 120 or 89;120.')
        for prog,opt in ((cmake,'--version'),(ninja,'--version'),(nvcc,'--version')):
            if log.run([prog,opt],env):raise ValueError(f'{prog} version inquiry failed.')
        log.write(f'Host compiler: {cl}; CUDA toolkit: {cuda}; arch: {arch}; jobs: {args.jobs}')
        base=envpath('HYPER_BUILD_DIR') or ROOT/'build-hyperstrata'
        if (base.parent==base or same(base,ROOT) or any(root==base or root in base.parents
                for root in (ROOT/'engine',ROOT/'terminal'))):
            raise ValueError('HYPER_BUILD_DIR must be a dedicated build directory outside the engine/terminal source trees, not a drive root.')
        source_paths=(ROOT/'engine',ROOT/'terminal/tools/vision',ROOT/'HYPERSTRATA_VERSION',ROOT/'HYPERSTRATA_SOURCE_SHA256.txt')
        initial_sources=content_tree(source_paths)
        product_version,manifest_digest=release_identity(initial_sources)
        pos=lambda p:Path(p).as_posix()
        common=[f'-DCMAKE_MAKE_PROGRAM:FILEPATH={pos(ninja)}',f'-DCMAKE_C_COMPILER:FILEPATH={pos(cl)}',f'-DCMAKE_CXX_COMPILER:FILEPATH={pos(cl)}','-DCMAKE_BUILD_TYPE=Release','-DSTRATA_PORTABLE=OFF']
        full=os.environ.get('HYPER_FULL_WARNINGS','0')
        if full not in ('0','1'):raise ValueError('HYPER_FULL_WARNINGS must be 0 (focused) or 1 (all toolchain warnings).')
        common.append('-DHYPERSTRATA_FULL_WARNINGS='+('ON' if full=='1' else 'OFF'))
        cudaflags=[f'-DCMAKE_CUDA_COMPILER:FILEPATH={pos(nvcc)}',f'-DCMAKE_CUDA_HOST_COMPILER:FILEPATH={pos(cl)}',f'-DCMAKE_CUDA_ARCHITECTURES={arch}',f'-DCUDAToolkit_ROOT:PATH={pos(cuda)}']
        targets=['strata-poly','hyperstrata-dense']
        if args.scope=='full':targets.extend(['hyperstrata-inspect','hyperstrata-quantize','hyperstrata-gpu-probe','hyper-hks-qualify','hyper-storage-prepare'])
        log.write(f'Build scope: {args.scope}; nvcc threads={args.nvcc_threads}; heavy GPU job cap={args.gpu_jobs}')
        cudabuild=[f'-DSTRATA_POLY_NVCC_THREADS={args.nvcc_threads}',f'-DSTRATA_POLY_GPU_JOB_POOL={args.gpu_jobs}']
        src=ROOT/'engine'
        eng=build_stage('native engine',src,base,targets,['-DSTRATA_ENABLE_CUDA=ON','-DSTRATA_ENABLE_HIP=OFF','-DSTRATA_HIP_GFX906=OFF','-DSTRATA_ENABLE_SYCL=OFF','-DSTRATA_BUILD_POLY=ON','-DSTRATA_BUILD_TESTS=OFF','-DHYPERSTRATA_NATIVE_NAME=ON',*cudaflags,*cudabuild],common,cmake,ninja,nvcc,cl,args.jobs,env,log,stage_files(initial_sources,src))
        outputs=[(eng/(n+'.exe'),n+'.exe') for n in ('hyperstrata',*targets[2:])]
        src=ROOT/'terminal/tools/vision'
        for gpu,suffix in (((False,'cpu'),(True,'cuda')) if args.scope=='full' else ((False,'cpu'),)):
            d=build_stage('vision '+suffix,src,base.with_name(base.name+'-vision-'+suffix),['strata-vision'],['-DSTRATA_VISION_ORACLES=OFF','-DSTRATA_VISION_CUDA='+('ON' if gpu else 'OFF'),*(cudaflags if gpu else [])],common,cmake,ninja,nvcc if gpu else None,cl,args.jobs,env,log,stage_files(initial_sources,src))
            outputs.append((d/'bin/strata-vision.exe','hyperstrata-vision-cuda.exe' if gpu else 'hyperstrata-vision.exe'))
        if content_tree(source_paths)!=initial_sources:
            raise ValueError('Sources changed while the build was running. No binaries installed; rerun from an unchanged source tree.')
        # No model/GPU probe: the native identity branch returns before runtime
        # initialization. A stale copied executable cannot attest its own release.
        probe=subprocess.run([str(eng/'hyperstrata.exe'),'--hyper-build-info'],cwd=eng,env=env,
                             stdin=subprocess.DEVNULL,capture_output=True,timeout=30)
        try:
            info=json.loads(probe.stdout.decode('utf-8'))
        except (UnicodeError,ValueError):
            info={}
        expected=dict(schema='hyperstrata.native.build.v1',perf400_abi=20,hyper_perf_schema=110,
                      product_version=product_version,source_manifest_sha256=manifest_digest or '')
        if probe.returncode!=0 or not isinstance(info,dict) or any(info.get(k)!=v for k,v in expected.items()):
            raise ValueError('Freshly linked native build marker does not match this source release (exit '+str(probe.returncode)+'). No files installed. Verify compiler/runtime DLL paths and build log.')
        log.write('Native build identity verified: '+json.dumps(info,sort_keys=True))
        # Receipt is an installed item in the same rollback-protected transaction.
        # Partial scopes certify only their current outputs; old optional tools
        # are left untouched but are NOT listed as freshly built.
        files={}
        for src,name in outputs:
            if not src.is_file():raise ValueError('Expected native output missing: '+str(src))
            files[name]=digest(src)
        receipt=dict(schema='hyperstrata-native-build-v1',product_version=product_version,
                     source_manifest_sha256=manifest_digest,source_inputs_sha256=content_id(initial_sources),
                     scope=args.scope,backend='cuda',cuda_arch=arch,files=files)
        with tempfile.TemporaryDirectory(dir=ROOT/'build-logs',prefix='hyper-receipt-') as name:
            build_receipt=Path(name)/'BUILD.json'
            build_receipt.write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n',encoding='utf-8')
            install([*outputs,(build_receipt,'BUILD.json')],ROOT/'terminal/engine-hyper',log)
        # Dense CPU worker uses a distinct protocol and receipt. Its bytes never
        # overwrite the root CLI or the CUDA text engine in engine-hyper.
        with tempfile.TemporaryDirectory(dir=ROOT/'build-logs',prefix='hyper-dense-receipt-') as name:
            dense=eng/'hyperstrata-dense.exe'
            receipt=Path(name)/'BUILD.json'
            json_atomic(receipt,dict(version=product_version,source_manifest_sha256=manifest_digest,sha256=digest(dense)))
            install([(dense,dense.name),(receipt,'BUILD.json')],ROOT/'terminal/engine-dense',log)
        # Rebuild entrypoints only when wrapper sources, icon, product version
        # or on-disk executable hashes differ. Never silently reuse an old CLI.
        import build_entries
        inputs=build_entries.fingerprint(ROOT)
        try:
            verified=build_entries.verify_installed(ROOT,inputs)
        except (OSError,ValueError):
            verified=False
        if not verified:
            with tempfile.TemporaryDirectory(dir=ROOT/'build-logs',prefix='hyper-entry-stage-') as name:
                staging=Path(name)
                if log.run([sys.executable,ROOT/'tools/windows/build_entries.py','--out',staging],env):
                    raise ValueError('Windows CLI/launcher compilation failed (CUDA and CPU workers installed; no release was packaged).')
                names=[n+'.exe' for n in build_entries.NAMES]+['ENTRYPOINTS.sha256','ENTRYPOINTS.json']
                install([(staging/n,n) for n in names],ROOT,log,stage_parent=ROOT/'build-logs')
        else:log.write('CLI/launcher input and binary hashes match. Link skipped.')
        log.write(f'Native installed SHA-256: {files["hyperstrata.exe"]}')
        for helper in ('terminal/tools/build_fast_bpe.py','terminal/serve/build_fast_stream.py'):
            if log.run([sys.executable,str(ROOT/helper)],env):
                log.write('Optional CPython acceleration unavailable; pure-Python host remains usable: '+helper)
        log.write('Completed. No model or benchmark started; original GGUF, profiles and upstream installation not changed.')
        return 0
    except (ValueError,OSError,subprocess.SubprocessError) as e:
        log.write('ERROR: '+str(e));return 1
    except KeyboardInterrupt:
        log.write('Interrupted. Build intermediates retained.');return 130
    finally:
        lock.close()
        if log.hidden_warnings:log.write(f'{log.hidden_warnings} warning diagnostics retained in full build log; HYPER_FULL_WARNINGS=1 shows them.')
        print('Full build log:',log.path,'; unmodified process output:',log.raw.name,flush=True);log.raw.close();log.file.close()

if __name__=='__main__':
    sys.exit(main())
