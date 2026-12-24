"""Create a separate candidate config and expert profile; never rewrite the live configuration."""
import argparse
import copy
import json
from pathlib import Path
import re
import shutil
import sys


def make_config(base, candidate, out, env_settings):
    base, candidate, out = (Path(p).resolve() for p in (base,candidate,out))
    if not base.is_file() or not candidate.is_file():
        raise ValueError('Base config or candidate engine is missing.')
    if out.exists() or out == base:
        raise ValueError('Choose a NEW config filename; overwriting is disabled.')
    cfg = json.loads(base.read_text(encoding='utf-8-sig'))
    if not str(cfg.get('model_name','')).lower().startswith('nemochonk'):
        raise ValueError('This helper is only for a NemoChonk base profile.')
    cwd = Path(cfg.get('cwd') or base.parent).resolve()
    if not cwd.is_dir():
        raise ValueError('Original runtime directory is missing.')
    settings = {}
    for item in env_settings:
        key, sep, val = item.partition('=')
        # Profiles are intentionally kept no-MTP. Only engine tuning settings,
        # not arbitrary env vars, paths, or commands, are allowed.
        if not sep or not re.fullmatch(r'STRATA_(NEMO|POLY)_[A-Z0-9_]+', key) or not re.fullmatch(r'[A-Za-z0-9_.-]+', val):
            raise ValueError(f'Invalid engine option {key!r}.')
        if key in {'STRATA_NEMO_PROFILE','STRATA_NEMO_DECODE_STATS','STRATA_NEMO_ROUTES'} and val != '0':
            raise ValueError('Do not leave profiling enabled for normal use.')
        settings[key] = val
    cfg = copy.deepcopy(cfg)
    # This profile is for improving the current single-token path, not enabling
    # speculative decode (the separate MTP audit explains the parity gap).
    if '--no-draft' not in cfg.get('args', []) or '--lookup' not in cfg.get('args',[]):
        raise ValueError('Start from the tested baseline with --no-draft --lookup 0.')
    i = cfg['args'].index('--lookup')
    if cfg['args'][i+1] != '0':
        raise ValueError('Start from --lookup 0.')
    args = [cfg.get(k) or [] for k in ('args','args_written','user_args')]
    refs = {(cwd / str(a[i+1])).resolve() for a in args for i, t in enumerate(a[:-1])
            if t == '--expert-profile'}
    if len(refs) != 1:
        raise ValueError('Expected one expert-profile across all config argument copies.')
    src = refs.pop()
    dst = out.with_suffix('.experts.txt')
    if dst.exists():
        raise ValueError('Candidate expert profile already exists; choose a different output.')
    log = out.with_suffix('.log')
    if log.exists():
        raise ValueError('Candidate log already exists; choose a different output.')
    out.parent.mkdir(parents=True,exist_ok=True)
    made_profile = False
    try:
        # CAUTION: the native process writes expert-use counts to this file.
        # It must not be shared with the original profile.
        if src.is_file():
            with dst.open('xb') as f, src.open('rb') as old:
                made_profile = True
                shutil.copyfileobj(old, f)
        for a in args:
            for i,t in enumerate(a[:-1]):
                if t=='--expert-profile': a[i+1]=str(dst)
        cfg.update(exe=str(candidate), log=str(log), mtp=False, parallel=1, host='127.0.0.1')
        cfg.pop('drafting',None)
        cfg['env'] = dict(cfg.get('env') or {})
        cfg['env'].update(settings)
        with out.open('x',encoding='utf-8') as f:
            json.dump(cfg,f,ensure_ascii=False,indent=2)
            f.write('\n')
    except Exception:
        if made_profile:
            dst.unlink(missing_ok=True)
        raise
    print(f'Created {out}. Base JSON, binaries and expert profile untouched.')
    return cfg


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--exe',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--env',action='append',default=[])
    a=p.parse_args()
    try:
        make_config(a.config,a.exe,a.output,a.env)
    except (OSError,ValueError,KeyError,IndexError) as e:
        print(f'ERROR: {e}',file=sys.stderr)
        return 2
    return 0

if __name__=='__main__':
    raise SystemExit(main())
