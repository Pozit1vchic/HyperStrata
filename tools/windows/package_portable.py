"""Pack exact source + verified host + *current* Windows inference files for private deployment.
Never walk an existing installation recursively: local models, configs, logs or credentials
are not release inputs. Resolve non-system DLLs only from trusted explicit redistributable paths.
"""
import argparse,fnmatch,hashlib,json,os,re,sys,tempfile,zipfile
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/packaging'))
from binary_deps import pe_imports,WINDOWS_OS,WINDOWS_DRIVER
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rel(s):
    p=PurePosixPath(s)
    if not p.parts or p.is_absolute() or '..' in p.parts or ':' in s or '\\' in s or any(x.endswith(('.',' ')) for x in p.parts):raise ValueError('Unsafe release path '+s)
    return p.as_posix()
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path);parser.add_argument('--dll-dir',action='append',default=[],type=Path,help='Trusted directory of redistributable dependencies (repeatable)');a=parser.parse_args()
    version=(ROOT/'HYPERSTRATA_VERSION').read_text('ascii').strip()
    out=a.out or ROOT/('HyperStrata-'+version+'-Windows-x64-CUDA.zip')
    if out.exists():raise ValueError('Refusing to overwrite existing output: '+str(out))
    sources={};seen=set()
    def add(src,name,expected=None):
        name=rel(name);key=name.casefold()
        if not src.is_file() or src.is_symlink():raise ValueError('Missing regular release file: '+str(src))
        if expected and digest(src)!=expected:raise ValueError('Content mismatch: '+name)
        if key in seen:
            if sources.get(name)!=src:raise ValueError('Release path collision: '+name)
            return
        seen.add(key);sources[name]=src
    def load_manifest(name,permit):
        m=ROOT/name;add(m,name)
        for line in m.read_text('utf-8-sig').splitlines():
            h,sep,k=line.partition('  ');k=rel(k)
            if not sep or not re.fullmatch('[a-f0-9]{64}',h) or not permit(k):raise ValueError('Invalid member in '+name+': '+k)
            source=ROOT/k
            if not source.resolve().is_relative_to(ROOT):raise ValueError('Path leaves distribution')
            add(source,k,h)
    host='HOST-FILES.sha256';entries='ENTRYPOINTS.sha256';source='HYPERSTRATA_SOURCE_SHA256.txt'
    load_manifest(source,lambda k: not any(x in ('.git','.venv','__pycache__') for x in PurePosixPath(k).parts))
    load_manifest(host,lambda k:k.startswith('terminal/python/'))
    import build_entries
    if not build_entries.verify_installed(ROOT,build_entries.fingerprint(ROOT)):raise ValueError('Windows command entry points differ from their source/installed receipts')
    add(ROOT/'ENTRYPOINTS.json','ENTRYPOINTS.json')
    names={n+'.exe' for n in build_entries.NAMES}
    load_manifest(entries,lambda k:k in names)
    dense='terminal/engine-dense/'
    dense_receipt=json.loads((ROOT/dense/'BUILD.json').read_text('utf-8-sig'))
    if dense_receipt.get('version')!=version or dense_receipt.get('source_manifest_sha256')!=digest(ROOT/source):raise ValueError('Current CPU worker receipt required.')
    dense_sha=dense_receipt.get('sha256','')
    if not re.fullmatch('[a-f0-9]{64}',dense_sha):raise ValueError('Missing CPU worker hash')
    add(ROOT/dense/'BUILD.json',dense+'BUILD.json')
    add(ROOT/dense/'hyperstrata-dense.exe',dense+'hyperstrata-dense.exe',dense_sha)
    if not {'hyperstrata.exe','hyperstrata-server.exe','hyperstrata-setup.exe','hyperstrata-launcher.exe','terminal/python/python.exe'}<=sources.keys():raise ValueError('Incomplete host payload')
    sub='terminal/engine-hyper/';eng=ROOT/sub;receipt=eng/'BUILD.json';rec=json.loads(receipt.read_text('utf-8'))
    if rec.get('schema')!='hyperstrata-native-build-v1' or rec.get('product_version')!=version or rec.get('backend')!='cuda' or rec.get('source_manifest_sha256')!=digest(ROOT/source):raise ValueError('Current Windows CUDA build receipt required')
    hashes=rec.get('files',{})
    if not {'hyperstrata.exe','hyperstrata-vision.exe'}<=hashes.keys():raise ValueError('CUDA engine or CPU vision reader missing')
    add(receipt,sub+'BUILD.json')
    # Never harvest machine PATH or System32. Limit new files to the native PE import closure.
    dirs=[p.resolve() for p in a.dll_dir];dirs.append(ROOT/'terminal/python')
    for key in ('CUDA_PATH_V12_9','CUDA_PATH'):
        if os.environ.get(key):
            d=Path(os.environ[key]);dirs.extend([d/'bin/x64',d/'bin'])
    pf=Path(os.environ.get('ProgramFiles',r'C:\Program Files'));pf86=Path(os.environ.get('ProgramFiles(x86)',r'C:\Program Files (x86)'))
    dirs.extend([pf/'NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin'])
    for p in (pf,pf86):dirs.extend(sorted(p.glob('Microsoft Visual Studio/2022/*/VC/Redist/MSVC/*/x64/Microsoft.VC143.CRT'),reverse=True))
    queue=[]
    for name,h in hashes.items():
        if rel(name)!=Path(name).name or not name.endswith('.exe'):raise ValueError('Unexpected receipt member')
        f=eng/name;add(f,sub+name,h);queue.append(f)
    # Relocation and duplicate case-insensitive DLL names are handled explicitly.
    native_seen=set()
    while queue:
        p=queue.pop()
        if p.name.casefold() in native_seen:continue
        native_seen.add(p.name.casefold())
        for name in pe_imports(p):
            lc=name.casefold()
            if any(fnmatch.fnmatchcase(lc,w.lower()) for w in WINDOWS_OS+WINDOWS_DRIVER):continue
            if rel(name)!=Path(name).name:raise ValueError('Invalid DLL import: '+name)
            if lc in native_seen or any(x.name.casefold()==lc for x in queue):continue
            hit=next((d/name for d in dirs if (d/name).is_file()),None)
            if hit is None:raise ValueError(f'{p.name} requires {name}; pass --dll-dir to its licensed redistributable directory.')
            add(hit,sub+name);queue.append(hit)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent,prefix='hyper-package-',suffix='.partial',delete=False) as f:tmp=Path(f.name)
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5,allowZip64=True) as z:
            for name,p in sorted(sources.items()):z.write(p,'HyperStrata/'+name)
        if out.exists():raise ValueError('Destination appeared during assembly')
        tmp.rename(out)
    finally:tmp.unlink(missing_ok=True)
    print(f'{out.resolve()}\nSHA256 {digest(out)}')
if __name__=='__main__':
    try:main()
    except (OSError,ValueError,KeyError) as e:raise SystemExit('HyperStrata: '+str(e))
