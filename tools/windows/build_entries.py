"""Reproducibly compile Windows x64 entry points; native MSVC/RC or Zig >=0.14."""
import argparse, hashlib, json, os, re, shutil, subprocess, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
NAMES=['hyperstrata','hyperstrata-server','hyperstrata-setup','hyperstrata-launcher']
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fingerprint(root):
    return {n:sha(root/n) for n in ('tools/windows/build_entries.py','tools/windows/entry/entry.c','engine/src/hyper/branding/hyperstrata.ico','HYPERSTRATA_VERSION')}
def verify_installed(root,inputs):
    rec=json.loads((root/'ENTRYPOINTS.json').read_text('utf-8-sig'))
    if not isinstance(rec,dict) or rec.get('schema')!=1 or rec.get('inputs')!=inputs:return False
    expected={n+'.exe':sha(root/(n+'.exe')) for n in NAMES}
    want=''.join(v+'  '+k+'\n' for k,v in sorted(expected.items()))
    return rec.get('outputs')==expected and (root/'ENTRYPOINTS.sha256').read_text('utf-8-sig')==want
def run(argv):
    subprocess.run([str(x) for x in argv],check=True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--zig');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    version=(ROOT/'HYPERSTRATA_VERSION').read_text('ascii').strip()
    if not re.fullmatch(r'\d+\.\d+\.\d+(?:-[a-zA-Z0-9.-]+)?',version):raise ValueError('bad version')
    parts=version.split('-')[0].replace('.',',')+',0'
    a.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        t=Path(d);rc=t/'entry.rc';res=t/'entry.res';ico=ROOT/'engine/src/hyper/branding/hyperstrata.ico';shutil.copy2(ico,t/'icon.ico')
        (t/'app.manifest').write_text('<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0"><trustInfo xmlns="urn:schemas-microsoft-com:asm.v3"><security><requestedPrivileges><requestedExecutionLevel level="asInvoker" uiAccess="false"/></requestedPrivileges></security></trustInfo><application xmlns="urn:schemas-microsoft-com:asm.v3"><windowsSettings><longPathAware xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</longPathAware></windowsSettings></application></assembly>')
        rc.write_text(f'''1 ICON "icon.ico"
1 24 "app.manifest"
1 VERSIONINFO
FILEVERSION {parts}
PRODUCTVERSION {parts}
FILEOS 0x40004
FILETYPE 1
BEGIN
 BLOCK "StringFileInfo"
 BEGIN
  BLOCK "040904b0"
  BEGIN
   VALUE "CompanyName", "HyperStrata\\0"
   VALUE "FileDescription", "HyperStrata Windows runtime entry point\\0"
   VALUE "ProductName", "HyperStrata\\0"
   VALUE "FileVersion", "{version}\\0"
   VALUE "ProductVersion", "{version}\\0"
  END
 END
 BLOCK "VarFileInfo"
 BEGIN
  VALUE "Translation", 0x409, 1200
 END
END
''',encoding='ascii')
        source=ROOT/'tools/windows/entry/entry.c'
        # RC resource files are resolved relative to its working directory.
        subprocess.run(([a.zig,'rc'] if a.zig else ['rc.exe','/nologo'])+['/fo','entry.res','entry.rc'],cwd=t,check=True)
        for sub in ('console','windows'):
            out=t/(sub+'.exe')
            if a.zig:run([a.zig,'cc','-target','x86_64-windows-gnu','-Oz','-s','-municode','-Wl,--subsystem,'+sub,source,res,'-lshell32','-lcomdlg32','-luser32','-o',out])
            else:run(['cl.exe','/nologo','/utf-8','/O2','/MT','/W4','/Fo'+str(t/'entry.obj'),source,res,'/Fe'+str(out),'shell32.lib','comdlg32.lib','user32.lib','/link','/MACHINE:X64','/SUBSYSTEM:'+sub.upper(),'/BREPRO','/MANIFEST:NO'])
            for name in NAMES:
                if (name.endswith('launcher'))==(sub=='windows'):shutil.copyfile(out,a.out/(name+'.exe'))
    outputs={n+'.exe':sha(a.out/(n+'.exe')) for n in NAMES}
    rec=dict(schema=1,inputs=fingerprint(ROOT),outputs=outputs)
    (a.out/'ENTRYPOINTS.json').write_text(json.dumps(rec,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    (a.out/'ENTRYPOINTS.sha256').write_text(''.join(v+'  '+k+'\n' for k,v in sorted(outputs.items())),encoding='utf-8',newline='\n')
if __name__=='__main__':main()
