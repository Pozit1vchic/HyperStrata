"""Small, owner-only CLI registry. No external process lookup, kill, or downloads."""
from __future__ import annotations
import contextlib
import json
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
import threading
import time
from hyper_owned_state import private_dir, owner_lease

def state_path():
    root = os.environ.get('LOCALAPPDATA' if os.name == 'nt' else 'XDG_DATA_HOME')
    return Path(root or Path.home()/('AppData/Local' if os.name == 'nt' else '.local/share'))/'HyperStrata'

def _json(path):
    if path.is_symlink() or path.stat().st_size > 256*1024:
        raise ValueError(f'not a small ordinary state record: {path.name}')
    return json.loads(path.read_text(encoding='utf-8-sig'))

def atomic(path, value):
    directory = private_dir(path.parent)
    fd, tmp = tempfile.mkstemp(prefix='.pending-', dir=directory)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)

def _name(name):
    if not isinstance(name,str) or not re.fullmatch(r'[\w-]{1,48}', name):
        raise ValueError('preset name must be 1..48 letters, digits, underscores or hyphens')
    return name.casefold()

def _prof(state,name):
    return state/'cli-profiles'/('preset-'+_name(name)+'.json')

def profile_read(state,name):
    file=_prof(state,name)
    try:
        obj=_json(file)
    except FileNotFoundError as e:
        raise ValueError(f'no saved preset named {name!r}; use profiles or profile-save') from e
    if not isinstance(obj,dict) or obj.get('schema')!=1 or _name(obj.get('name'))!=_name(name):
        raise ValueError('invalid saved CLI preset')
    if bool(obj.get('model')) == bool(obj.get('config')): raise ValueError('invalid preset model/config')
    return obj

def profile_list(state):
    result=[]
    for f in sorted((state/'cli-profiles').glob('preset-*.json')):
        result.append(profile_read(state,f.stem[7:]))
    return result

def profile_save(state,name,*,model=None,config=None,tune_profile='auto',context=None,replace=False):
    from hyper_setup import MODES
    if bool(model)==bool(config):raise ValueError('specify precisely one model or --config')
    if tune_profile not in MODES:raise ValueError('unknown tuning profile')
    if context is not None and (type(context)!=int or context<1):raise ValueError('context must be positive')
    if config:
        config=Path(config).expanduser().resolve(strict=True)
        if not config.is_file():raise ValueError('config must be a regular file')
    if model:
        ref=Path(model).expanduser()
        if ref.exists():model=os.path.abspath(ref)  # preserve split filenames, including HF snapshot links
        elif not str(model).startswith('hf://'):raise ValueError('preset model must be an existing path or cached hf:// reference; for an installed config use --config')
    path=_prof(state,name)
    record=dict(schema=1,name=name,model=str(model) if model else None,config=str(config) if config else None,tune_profile=tune_profile,context=context)
    with owner_lease(path.parent/'write.lock'):
        if path.exists() and not replace:raise ValueError('preset already exists; choose a different name or pass --replace')
        atomic(path,record)
    return record

def profile_default(state,name=None):
    f=state/'cli-profiles'/'default.json'
    if name is None:
        if not f.exists():return None
        return profile_read(state,_json(f)['name'])['name']
    name=profile_read(state,name)['name']
    atomic(f,dict(name=name))
    return name

def model_dirs(state,root):
    f=state/'cli-config'/'model-folders.json'
    saved=_json(f) if f.is_file() else []
    if not isinstance(saved,list) or not all(isinstance(s,str) for s in saved):raise ValueError('invalid model folders file')
    env=os.environ.get('HYPERSTRATA_MODEL_DIR','')
    dirs=[*(Path(d) for d in saved),*(Path(d) for d in env.split(os.pathsep) if d), root/'models']
    return list(dict.fromkeys(d.resolve() for d in dirs if d.is_dir()))

def config_dirs(state):
    f=state/'cli-config'/'trusted-config-folders.json'
    if not f.exists():return []
    names=_json(f)
    if not isinstance(names,list) or not all(isinstance(s,str) for s in names):raise ValueError('invalid trusted config folders registry')
    return [Path(p) for p in names if Path(p).is_dir()]

def save_dirs(state,dirs,*,configs=False):
    resolved=[Path(d).expanduser().resolve(strict=True) for d in dirs]
    if not all(d.is_dir() for d in resolved):raise ValueError('model roots must be directories')
    f=state/'cli-config'/('trusted-config-folders.json' if configs else 'model-folders.json')
    with owner_lease(f.parent/'folders.lock'):
        old=_json(f) if f.exists() else []
        atomic(f,list(dict.fromkeys([*old,*map(str,resolved)])))

def ggufs(dirs):
    # No recursive walk of drives, no opening weights. Filter out repeat shards.
    for d in dirs:
        for path in sorted(d.glob('*.gguf')):
            if not path.is_file() or path.name.lower().startswith('mmproj'):continue
            m=re.search(r'-(\d{5})-of-\d{5}\.gguf$',path.name,re.I)
            if not m or int(m.group(1))==1:yield path

def _live(directory):
    lock=directory/'owner.lock'
    if not lock.is_file() or lock.is_symlink():return False
    try:fd=os.open(lock,os.O_RDWR|getattr(os,'O_NOFOLLOW',0))
    except FileNotFoundError:return False
    try:
        if os.name=='nt':
            from strata_control import winproc
            if not winproc.try_lock(fd,exclusive=True):return True
            winproc.unlock(fd)
        else:
            import fcntl
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return True
            fcntl.flock(fd,fcntl.LOCK_UN)
        return False
    finally:os.close(fd)

@contextlib.contextmanager
def control_record(state,port,model,proc,*,console=True,kind='serve',maintenance=None):
    """One private nonce directory per run. No PID reuse, unauthenticated HTTP or global taskkill."""
    parent=private_dir(state/'live')
    d=private_dir(parent/secrets.token_hex(16))
    flag=d/'stop'; ready=d/'ready.json'
    done=threading.Event()
    def watcher():
        while not done.wait(.75):
            if flag.exists() or (maintenance is not None and maintenance.queued()):
                try:
                    if proc.stdin:proc.stdin.close()  # native owner-fd lifecycle
                except (OSError,ValueError):pass
                return
    try:
        with owner_lease(d/'owner.lock'):
            atomic(ready,dict(port=port,model=model,console=console,kind=kind))
            t=threading.Thread(target=watcher,name='hyper-owned-stop',daemon=True);t.start()
            try:yield
            finally:
                done.set();t.join(timeout=2);ready.unlink(missing_ok=True)
    finally:
        with contextlib.suppress(OSError):
            flag.unlink(missing_ok=True);(d/'owner.lock').unlink(missing_ok=True);d.rmdir()

def control(state,action,port=None):
    root=state/'live'
    found=[]
    if root.is_dir():
        for d in root.iterdir():
            if not re.fullmatch(r'[a-f0-9]{32}',d.name) or d.is_symlink() or not d.is_dir():continue
            try:
                if not _live(d):continue
                obj=_json(d/'ready.json')
            except FileNotFoundError:continue
            p=obj.get('port')
            if type(p)==int and 0<p<65536 and (port is None or p==port):found.append((d,obj))
    if not found:raise ValueError('no matching ready HyperStrata instance; start serve MODEL or check --port')
    if len(found)>1:raise ValueError('multiple owned instances; select --port: '+', '.join(str(o['port']) for _,o in found))
    d,obj=found[0]
    if action=='console':
        if not obj.get('console'):raise ValueError('this instance has no browser Console; use serve MODEL')
        return open_console(obj['port'])
    try:(d/'stop').touch(exist_ok=True)
    except FileNotFoundError:return 0
    deadline=time.monotonic()+70
    while _live(d) and time.monotonic()<deadline:time.sleep(.2)
    if _live(d):raise ValueError('shutdown requested; model cleanup still in progress (no unrelated process killed)')
    print(f"Stopped HyperStrata on port {obj['port']}.")
    return 0

def open_console(port):
    import webbrowser
    url=f'http://127.0.0.1:{port}/'
    print(url,flush=True)
    if not webbrowser.open(url,new=2):print('Open this URL in your browser.',file=sys.stderr)
    return 0
