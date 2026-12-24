"""Install pinned CPython and locked Windows wheels OFFLINE by extraction.
No target binary, wheel installer, test, hook, .pth or setup.py is executed.
Inputs: Python file from PYTHON_PINS and wheelhouse downloaded with --require-hashes.
Output directory must not already exist. Includes PSF + vendor notices and
package metadata/licenses from each wheel. No machine paths in inventory.
"""
import argparse, email.parser, hashlib, json, os, re, shutil, sys, tarfile, zipfile
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/packaging'))
from package_terminal import PYTHON_PINS,PBS_BASE,PYTHON_VERSION,add_sitecustomize
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def pathcheck(s):
    p=PurePosixPath(s)
    if not p.parts or p.is_absolute() or '..' in p.parts or '\\' in s or ':' in s:raise ValueError('unsafe payload path: '+s)
    return p
def norm(s):return re.sub(r'[-_.]+','-',s).lower()
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--python-tar',type=Path,required=True);a.add_argument('--wheels',type=Path,required=True);a.add_argument('--output',type=Path,required=True);o=a.parse_args()
    o.output.mkdir(parents=True,exist_ok=False)
    pin=PYTHON_PINS['windows-x86_64'];assertion=sha(o.python_tar)
    if assertion!=pin['sha256']:raise ValueError('CPython archive hash does not match project pin')
    lock=ROOT/'tools/packaging/locks/runtime-windows-x86_64-cp312.txt'
    extra=ROOT/'tools/windows/tokenizers-win-cp312.lock'
    raw=(lock.read_text()+'\n'+extra.read_text()).replace('\\\n',' ')
    wanted={norm(k):(v,h) for k,v,h in re.findall(r'(?m)^([a-zA-Z0-9._-]+)==([^\s]+)\s+--hash=sha256:([a-f0-9]{64})\s*$',raw)}
    if not wanted or len(wanted)!=len(re.findall(r'(?m)^[\w.-]+==',raw)):raise ValueError('Unsupported wheel lock')
    t=o.output/'terminal';site=t/'python/Lib/site-packages';site.mkdir(parents=True)
    with tarfile.open(o.python_tar,'r:gz') as f:
        for member in f:
            p=pathcheck(member.name)
            if p.parts[0]!='python':raise ValueError('unexpected interpreter layout')
            if member.isdir():continue
            if not member.isfile():raise ValueError('nonregular payload: '+str(p))
            if ('__pycache__' in p.parts or p.suffix.lower() in ('.pdb','.pyc','.pyo','.lib') or
                p.is_relative_to('python/Lib/ensurepip/_bundled') or
                p.is_relative_to('python/Lib/test') or p.parts[1:2] in [('Scripts',),('include',)] or
                p.is_relative_to('python/Lib/site-packages') and any(part=='pip' or part.startswith('pip-') for part in p.parts)):continue
            dst=t/p;dst.parent.mkdir(parents=True,exist_ok=True)
            with f.extractfile(member) as src,dst.open('xb') as out:shutil.copyfileobj(src,out)
    packages={}
    for wh in sorted(o.wheels.glob('*.whl')):
        with zipfile.ZipFile(wh) as z:
            meta=[n for n in z.namelist() if n.endswith('.dist-info/METADATA')]
            if len(meta)!=1:raise ValueError('Unexpected wheel metadata')
            m=email.parser.BytesParser().parsebytes(z.read(meta[0]));key=norm(m['Name']);digest=sha(wh)
            if key in packages or wanted.get(key)!=(m['Version'],digest):raise ValueError('Unexpected wheel: '+wh.name)
            for item in z.infolist():
                p=pathcheck(item.filename)
                if item.is_dir():continue
                if any(c.endswith('.data') for c in p.parts):raise ValueError('Wheel requires scheme mapping, unsupported: '+wh.name)
                dst=site/p;dst.parent.mkdir(parents=True,exist_ok=True)
                with z.open(item) as src,dst.open('xb') as out:shutil.copyfileobj(src,out)
            packages[key]=dict(version=m['Version'],wheel=wh.name,sha256=digest)
    if packages.keys()!=wanted.keys():raise ValueError('Missing locked wheels: '+str(wanted.keys()-packages.keys()))
    add_sitecustomize(t,'windows-x86_64')
    provenance=dict(schema='hyperstrata-win-host-v1',python=dict(version=PYTHON_VERSION,url=PBS_BASE+pin['file'],sha256=assertion),lock_sha256=sha(lock),tokenizer_lock_sha256=sha(extra),packages=packages)
    (t/'python/HOST-PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n')
    with (o.output/'HOST-FILES.sha256').open('x',encoding='utf-8',newline='\n') as out:
        for file in sorted((t/'python').rglob('*')):
            if file.is_file():out.write(sha(file)+'  '+file.relative_to(o.output).as_posix()+'\n')
if __name__=='__main__':main()
