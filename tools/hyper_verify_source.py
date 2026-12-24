"""Verify the exact source archive manifest; no writes or network."""
import hashlib
from pathlib import Path,PurePosixPath
import sys
ROOT=Path(__file__).resolve().parents[1]
def main():
    m=ROOT/'HYPERSTRATA_SOURCE_SHA256.txt'
    if not m.is_file():
        print('No manifest in this checkout; release archive includes one.',file=sys.stderr)
        return 2
    count=0;bad=[]
    for line in m.read_text(encoding='utf-8').splitlines():
        if not line:continue
        sha,sep,name=line.partition('  ')
        rel=PurePosixPath(name)
        if not sep or len(sha)!=64 or rel.is_absolute() or '..' in rel.parts or '\\' in name or ':' in name:
            print('Invalid manifest entry',file=sys.stderr);return 2
        p=ROOT.joinpath(*rel.parts)
        if not p.is_file() or not p.resolve().is_relative_to(ROOT) or p.is_symlink():
            bad.append(name);continue
        with p.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=sha:bad.append(name)
        count+=1
    if bad:
        print(f'{len(bad)} changed/missing files:',*bad[:20],sep='\n');return 2
    print(f'PASS: {count} files match the release source manifest.')
    return 0
if __name__=='__main__':raise SystemExit(main())
