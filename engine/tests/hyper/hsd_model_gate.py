"""Raw native GEN gate for a single-GPU NemoChonk+BasinKV profile (no HTTP)."""
import argparse
import contextlib
import subprocess
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[3]
SRC=ROOT/'docs/hyperstrata/nemo-experiments/mtp-r2/mtp_gate.py'
spec=importlib.util.spec_from_file_location('nemo_native_mtp_gate',SRC)
native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
ARMS={
    'original_scalar':['--no-draft','--lookup','0'],
    'loaded_head_scalar':['--window','4','--mtp-window','1','--lookup','0'],
    'hsd_safe':['--window','4','--mtp-window','4','--lookup','0','--hyper-hsd'],
    'hsd_trial':['--window','4','--mtp-window','4','--lookup','0','--hyper-hsd-trial'],
}
ORDERED_ARMS={
    'original_scalar':ARMS['original_scalar'],
    'loaded_head_scalar':ARMS['loaded_head_scalar'],
    'hsd_ordered':['--window','4','--mtp-window','4','--lookup','0','--hyper-hsd-ordered'],
}
BATCH_ARMS={
    'original_scalar': ARMS['original_scalar'],
    'loaded_head_scalar': ORDERED_ARMS['loaded_head_scalar'],
    'hsd_batched':['--window','4','--mtp-window','4','--lookup','0','--snap-dtype','f32','--hyper-hsd-batched'],
}
def read_hsd_trace(path,ordered=False,batched=False):
    """Match every actual grouped call to its adjacent live policy row (not offered-only inference)."""
    sessions=[]; rows=None; pending=None
    with path.open(encoding='utf-8',errors='replace') as f:
        for line in f:
            if not line.startswith(('HSD_BEGIN ','HSD1 ','HSD_END ','HSD_BATCH ')):continue
            if len(line)>2048:raise native.Invalid('oversized HSD trace record')
            tag,*pairs=line.split()
            try: fields=dict(p.split('=',1) for p in pairs)
            except ValueError:raise native.Invalid('malformed native HSD trace')
            if pending is not None and tag!='HSD_BATCH':raise native.Invalid('missing grouped target proof')
            if tag=='HSD_BEGIN':
                if ordered or batched:
                    mode='batched' if batched else 'ordered'
                    if any(fields.get(k)!=v for k,v in {mode:'1','sparse':'2048','neural':'1',
                           'block':'0','lookup':'0','tree':'0','eligible':'1'}.items()):
                        raise native.Invalid('trace is not the selected eligible single-device Nemo proposer')
                if rows is not None:raise native.Invalid('HSD request did not end')
                rows=[];continue
            if rows is None:raise native.Invalid('HSD record without request')
            if tag=='HSD_END':
                if len(rows)!=int(fields['rounds']) or sum(r[3] for r in rows)!=int(fields['committed']):
                    raise native.Invalid('incomplete HSD request counters')
                sessions.append(rows);rows=None;continue
            if tag=='HSD_BATCH':
                if (not batched or pending is None or
                    tuple(int(fields[k]) for k in ('pos','verified_rows','kept_rows','accepted'))!=pending):
                    raise native.Invalid('mismatched grouped target checkpoint')
                pending=None;continue
            row=tuple(int(fields[n]) for n in ('pos','offered','accepted','committed','reject'))
            rows.append(row)
            if batched and row[1]:
                if fields.get('arm')!='token_draft' or not (1<=row[1]<=3 and row[0]%16 and row[0]%16+row[1]+1<=16):
                    raise native.Invalid('unsafe grouped target shape')
                pending=(row[0],row[1]+1,row[3],row[2])
    if rows is not None or pending is not None:raise native.Invalid('truncated HSD request')
    return sessions

def check(cfg,exe,base_ids,lengths=(128,2047,2048,2049,4097),n=48,ready=1200,timeout=900,prefix=(),ordered=False,batched=False):
    if ordered and batched:raise native.Invalid('select a single gate') 
    isolated=ordered or batched
    if not isinstance(cfg.get('args'),list) or not all(isinstance(a,str) for a in cfg['args']):
        raise native.Invalid('expected a JSON list of engine arguments')
    if '--basinkv' not in cfg['args'] or not isinstance(base_ids,list) or not base_ids or not all(type(i) is int and 0<=i<2**31 for i in base_ids):
        raise native.Invalid('requires NemoChonk BasinKV config and non-empty integer token IDs')
    if '--basinkv-resident' in cfg['args'] and cfg['args'][cfg['args'].index('--basinkv-resident')+1:][:1]!=['2048']:
        raise native.Invalid('this matrix specifically targets resident=2048')
    env={k:v for k,v in os.environ.items() if not k.startswith(('STRATA_','HYPERSTRATA_','HYPER_HMS_'))}
    allowed={'STRATA_NEMO_STAGE_MB','STRATA_NEMO_STREAM_MIN_USES','STRATA_NEMO_PIPE_ROWS',
             'STRATA_NEMO_VNNI_INT8','STRATA_NEMO_DECODE_V2','STRATA_NEMO_VERIFY_Q8_ONCE'}
    if isolated and 'STRATA_FREEZE_EXPERTS' in cfg.get('env',{}):
        if str(cfg['env']['STRATA_FREEZE_EXPERTS'])!='1':raise native.Invalid('ordered gate requires frozen experts')
        allowed.add('STRATA_FREEZE_EXPERTS')
    if set(cfg.get('env',{}))-allowed: raise native.Invalid('unexpected config env: use the controlled Nemo200 profile')
    env.update({k:str(v) for k,v in cfg.get('env',{}).items()});env['STRATA_POLY_OMNI_TREE']='0'
    if isolated:env['STRATA_FREEZE_EXPERTS']='1'
    gpu=cfg.get('gpu',0)
    if type(gpu) is not int or gpu<0:raise native.Invalid('single-GPU profile required')
    env['CUDA_VISIBLE_DEVICES']=str(gpu);env['PATH']=os.pathsep.join([*cfg.get('lib_dirs',[]),env.get('PATH','')])
    ref={};summary={};issues=[]; short_offered=short_accepted=long_continuation=post_reject=0
    long_offered=long_accepted=long_after_reject=0
    for arm,override in (BATCH_ARMS if batched else ORDERED_ARMS if ordered else ARMS).items():
        stats=[]
        with tempfile.TemporaryDirectory(prefix='hyper-hsd-') as tmp:
            original=[a for a in cfg['args'] if not (isolated and a=='--no-graphs')]
            args=native.config_args(original,tmp,cfg['cwd'])
            if isolated:args+=['--no-graphs']
            traced=arm.startswith('hsd_');trace=Path(tmp)/'native-stderr.log'
            with contextlib.ExitStack() as stack:
                err=stack.enter_context(trace.open('wb')) if traced else None
                extra=['--hyper-hsd-trace'] if traced else []
                io=stack.enter_context(native.process([exe,*prefix,'--serve',*args,*override,*extra],
                                                      env,cfg['cwd'],ready,stderr_file=err))
                for size in lengths:
                    ids=native.ids_at_length(base_ids,size)
                    for follow in (False,True):
                        key=(size,follow)
                        if follow:ids=ids+ref[(size,False)]['tokens']+base_ids[:8]
                        v=native.request(io,ids,n,timeout)
                        if arm=='original_scalar':ref[key]=v
                        w=ref[key];truth=w['tokens'];got=v['tokens']
                        if truth!=got or w['finish']!=v['finish']:
                            at=next((i for i,(l,r) in enumerate(zip(truth,got)) if l!=r),min(len(truth),len(got)))
                            issues.append({'arm':arm,'size':size,'follow':follow,'first_diff_or_end':at})
                        protected=arm not in ('hsd_trial','hsd_ordered','hsd_batched') or (arm=='hsd_trial' and len(ids)>=2048)
                        if protected and (v['offered'] or v['accepted']):
                            issues.append({'arm':arm,'size':size,'follow':follow,'unexpected_offers':v['offered']})
                        if arm in ('hsd_trial','hsd_ordered','hsd_batched'):
                            if len(ids)<2048:
                                short_offered+=v['offered'];short_accepted+=v['accepted']
                            if size>=2048 and follow and v['reused']>=size:long_continuation=max(long_continuation,v['reused'])
                        stats.append({'prompt_len':len(ids),'follow':follow,'len':len(got),'finish':v['finish'],
                                      'accepted':v['accepted'],'offered':v['offered'],'reused':v['reused']})
            if traced:
                sessions=read_hsd_trace(trace,ordered=arm=='hsd_ordered',batched=arm=='hsd_batched')
                if len(sessions)!=len(stats):raise native.Invalid('missing trace for native HSD requests')
                for i,(rows,w) in enumerate(zip(sessions,stats)):
                    if (sum(r[1] for r in rows)!=w['offered'] or sum(r[2] for r in rows)!=w['accepted'] or
                        sum(r[3] for r in rows)!=w['len']-1):
                        issues.append({'arm':arm,'request':i,'trace_vs_raw_counters':True})
                    for ri,(pos,off,acc,comm,reject) in enumerate(rows):
                        if off and (arm=='hsd_safe' or (arm=='hsd_trial' and pos+off+1>2048) or (arm=='hsd_ordered' and off>3)):
                            issues.append({'arm':arm,'request':i,'unsafe_target_window_at':pos})
                        if arm in ('hsd_ordered','hsd_batched') and pos>=2048:
                            long_offered+=off;long_accepted+=acc
                        if (arm in ('hsd_trial','hsd_ordered','hsd_batched') and reject and off>acc and ri+1<len(rows)
                            and rows[ri+1][0]==pos+comm):
                            if pos<2048:post_reject+=1
                            else:long_after_reject+=1
                if any(sessions):
                    audit=subprocess.run([exe,*prefix,'--hyper-hsd-replay',str(trace)],cwd=cfg['cwd'],env=env,
                                         capture_output=True,text=True,timeout=60)
                    if audit.returncode!=0:issues.append({'arm':arm,'production_replay_failed':True})
                    else:
                        result=json.loads(audit.stdout)
                        expected={'valid_trace':True,'requests':len(sessions),'rounds':sum(map(len,sessions)),
                                  'committed':sum(r[3] for rows in sessions for r in rows),
                                  'genuine_rejects':sum(r[4] for rows in sessions for r in rows)}
                        if any(result.get(k)!=v for k,v in expected.items()):
                            issues.append({'arm':arm,'independent_vs_production_replay':True})
        summary[arm]=stats
    coverage={'short_offered':short_offered,'short_accepted':short_accepted,'short_rejection_with_next_committed_round':post_reject,'long_follow_reused':long_continuation}
    if isolated:coverage.update(long_offered=long_offered,long_accepted=long_accepted,
                               long_reject_with_next_committed_round=long_after_reject)
    code=1 if issues else 0 if all(coverage.values()) else 2
    return code,{'status':{1:'DIVERGED_OR_CROSSED_FENCE',0:'OBSERVED_RAW_MATCH',2:'INSUFFICIENT_COVERAGE'}[code],
                 'coverage':coverage,'issues':issues,'native_requests':summary}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--exe',type=Path,required=True);p.add_argument('--ids',type=Path,required=True)
    p.add_argument('--max-new',type=int,default=48)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--batched-reference',action='store_true',help='Test actual 2–4-row target verification, accepted prefix/reject+continuation and replay against both scalar controls; original clean no-draft config, not candidate JSON.')
    mode.add_argument('--ordered-reference',action='store_true',help='Use isolated MTP and strict scalar target at long context; verify a genuine long reject + next commit. No speed result.')
    a=p.parse_args()
    if not 2<=a.max_new<=1024:p.error('--max-new outside 2..1024')
    code,r=check(json.loads(a.config.read_text(encoding='utf-8-sig')),str(a.exe.resolve()),
                 json.loads(a.ids.read_text(encoding='utf-8-sig')),n=a.max_new,ordered=a.ordered_reference,batched=a.batched_reference)
    print(json.dumps(r,indent=2));return code
if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError,subprocess.SubprocessError,native.Invalid) as e:
        print('HSD GATE ERROR:',e,file=sys.stderr);sys.exit(3)
