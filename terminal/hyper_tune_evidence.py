"""Ranking for private, single-stream native experiments, NOT production qualification."""
from __future__ import annotations

import math
import re
import statistics as stat


def num(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def med(values):
    xs = list(values)
    return stat.median(xs) if xs and all(num(x) for x in xs) else None


def peak(values):
    xs = [x for x in values if num(x)]
    return max(xs) if xs else None


def metrics(report, arm):
    """Fixed shapes across all arms. Never compare cached pp, draft throughput or EOS."""
    repeats = report.get('repeats')
    if report.get('status') != 'complete' or report.get('single_stream') is not True or repeats != 3:
        raise ValueError('incomplete single-stream matrix')
    if arm in report.get('arms_failed', {}) or arm not in report.get('arms', {}):
        raise ValueError('native arm failed or missing')
    rr = [r for r in report['rows'] if r['arm'] == arm]
    loads = [v for v in report['loads'] if v['arm'] == arm]
    def by(case):
        vs = [r for r in rr if r['case']==case and r['state']=='warm-fresh']
        if sorted(r['trial'] for r in vs)!=[1,2,3]:
            raise ValueError('missing or duplicate repeats: '+case)
        for r in vs:
            if r.get('fresh')!=r.get('prompt_tokens') or not r.get('fresh') or r.get('reused')!=0:
                raise ValueError('cached/unmeasured input: '+case)
        return vs
    pp,tg = by('pp-2048'),by('tg-256')
    if not all(r['generated']==r['requested']==256 and r['finish']=='length' and r['full_decode_budget'] is True for r in tg):
        raise ValueError('incomplete 256-token decode')
    if not all(r['prompt_tokens']==2048 for r in pp):
        raise ValueError('unexpected prefill workload')
    if sorted(x['trial'] for x in loads)!=[1,2,3] or any(x.get('clean_shutdown') is not True for x in loads):
        raise ValueError('native startup/shutdown evidence missing')
    contexts = {x.get('native',{}).get('context') for x in loads}
    if len(contexts)!=1 or not num(next(iter(contexts))) or not next(iter(contexts)):
        raise ValueError('native ready context unavailable')
    if not all(num(r['decode_ms']) and r['decode_ms']>0 for r in tg):raise ValueError('invalid native decode clock')
    ds=[255000/r['decode_ms'] for r in tg]; ps=[r.get('prefill_tps') for r in pp]
    if not med(ps) or not med(ds):raise ValueError('missing native clock')
    timed=[r for r in rr if r['state']=='warm-fresh']
    def avail(rows,key):return med(r.get('resources',{}).get(key) for r in rows)
    def hp(rows,key):return med(r.get('hp',{}).get('hp_'+key) for r in rows)
    def frac(rows,n,d):
        a,b=med(r.get(n) for r in rows),med(r.get(d) for r in rows)
        return a/b if b and a is not None else None
    m=dict(decode_tps=med(ds),prefill_tps=med(ps),ttft_ms=med(r.get('pipe_ttft_ms') for r in tg),
        decode_case='tg-256 (512 input)',prefill_case='pp-2048 fresh',ttft_case='tg-256, native pipe',
        intertoken_p95_ms=med(r.get('pipe_intertoken_p95_ms') for r in tg),native_load_ms=med(x['startup_ms'] for x in loads),
        first_request_ttft_ms=med(r.get('pipe_ttft_ms') for r in rr if r['state']=='new-process'),context=contexts.pop(),
        largest_tested_input=max((r['prompt_tokens'] for r in timed),default=0),
        rss_peak_bytes=peak(r.get('resources',{}).get('process_rss_sampled_peak_bytes') for r in rr),
        vram_peak_mib=peak(r.get('resources',{}).get('device_vram_sampled_peak_mib') for r in rr),
        gpu_util_pct=avail(tg,'device_gpu_util_avg_pct'),cpu_used_cores=avail(tg,'engine_cpu_logical_cores_avg'),
        prefill_h2d_bytes=hp(pp,'pre_htod_bytes'),decode_h2d_bytes=hp(tg,'dec_htod_bytes'),
        decode_swap_d2h_bytes=hp(tg,'dec_hms_swap_d2h_bytes'),expert_hit_including_streamed=frac(tg,'expert_hits','expert_lookups'),
        draft_acceptance=frac(tg,'accepted','offered'),dram_bandwidth_measured=None,pcie_stall_ms=None,
        repeat_spread=max((max(x)-min(x))/stat.median(x) for x in (ps,ds)),
        repeats=repeats)
    long=[r for r in rr if r.get('case')=='pp-32768' and r['state']=='warm-fresh' and r.get('fresh')==32768 and r.get('reused')==0]
    m['fresh_32768_tps']=med(r.get('prefill_tps') for r in long) if len(long)==3 else None
    m['long_residual_h2d_bytes']=hp(long,'pre_nemo_residual_htod_bytes')
    m['long_residual_d2h_bytes']=hp(long,'pre_nemo_residual_dtoh_bytes')
    m['all_ready_target_argmax_supported']=all(l['native'].get('target_argmax_supported')==1 for l in loads)
    if not all(num(m[k]) and m[k]>0 for k in ('ttft_ms','native_load_ms')):raise ValueError('missing clock evidence')
    return m


def _pairs(report,arm,context,full,long_screen):
    # Reconstruct the required workload independently of self-reported decision summaries.
    work={'startup-62':(62,16,'new-process'),'prefix-512':(512,16,'same-prefix'),
          'pp-2048':(2048,8,'warm-fresh'),'tg-256':(512,256,'warm-fresh')}
    if long_screen:work['pp-32768']=(32768,8,'warm-fresh')
    if full:
        work.update({'short-19':(19,16,'warm-fresh'),'short-62':(62,32,'warm-fresh'),'boundary-65':(65,32,'warm-fresh')})
        sizes={512,2048,8192,32768}
        if report.get('context_sweep'):
            sizes|={1024*n for n in (1,4,8,16,32,64,70,128,256)}
        work.update({f'pp-{n}':(n,8,'warm-fresh') for n in sizes if n+8<=context})
        work.update({f'tg-{n}':(512,n,'warm-fresh') for n in (256,1024,2048) if 512+n<=context})
    groups={a:{} for a in ('A',arm)}
    for r in report['rows']:
        a=r.get('arm')
        if a not in groups:continue
        label=r.get('case');key=(label,r.get('trial'))
        if label not in work or key in groups[a] or type(key[1]) is not int or key[1] not in (1,2,3):raise ValueError('unexpected/duplicate timed workload')
        n,k,state=work[label]
        if (r.get('prompt_tokens'),r.get('requested'),r.get('state'))!=(n,k,state):raise ValueError('wrong workload shape')
        if state=='warm-fresh' and (r.get('fresh')!=n or r.get('reused')!=0):raise ValueError('not fully fresh')
        if label.startswith('tg-') and (r.get('finish')!='length' or r.get('generated')!=k or r.get('full_decode_budget') is not True):
            raise ValueError('decode EOS before declared budget')
        if not all(isinstance(r.get(k),str) and re.fullmatch('[a-f0-9]{64}',r[k]) for k in ('prompt_id_sha256','output_id_sha256')):
            raise ValueError('missing real token sequence identities')
        groups[a][key]=tuple(r.get(k) for k in ('fresh','reused','generated','finish','prompt_id_sha256','output_id_sha256'))
    if len(groups['A'])!=len(work)*3 or groups['A']!=groups[arm]:raise ValueError('matched input/output/finish/context evidence missing')


def audit(report, arm, cfgsha, basehash, exesha, expected_shape, expected_context, required_full=False, expected_features=(), knob=None, value=None, long_screen=False):
    """Reject legacy, missing or inconclusive evidence; no goal claims from focused/native-only trials."""
    if report.get('schema')!='hyperstrata.native-matrix.v1' or report.get('model_binding_sha256')!=expected_shape:
        raise ValueError('matrix/model identity differs')
    if report.get('diagnostic_fixed_slots') is not None or not report.get('diagnostic_same_binary_control'):
        raise ValueError('unmatched executable or frozen placement')
    if required_full and (report.get('full') is not True or report.get('diagnostic_focus')):
        raise ValueError('confirmation needs a complete full matrix')
    for name,digest in ((arm,cfgsha),('A',basehash)):
        ident=report['arms'].get(name,{})
        if ident.get('binary_sha256')!=exesha or ident.get('config_sha256')!=digest or not ident.get('native_build'):
            raise ValueError('wrong config or native build')
    quality=report.get('probability_probe',{})
    for k in {arm,'A'}:
        if quality.get('actual_steps',{}).get(k)!=4 or quality.get('raw_logit_finiteness_checked',{}).get(k) is not True:
            raise ValueError('missing four-step finite-logit audit')
    if required_full and quality.get('scope')!='all normalized vocabulary probabilities':raise ValueError('full distribution unavailable')
    m=metrics(report,arm)
    if m['context']!=expected_context:raise ValueError('native ready context differs from original')
    _pairs(report,arm,expected_context,required_full,long_screen)
    if arm=='A':return m
    d=report.get('decisions',{}).get(arm,{})
    if d.get('within_probability_probe_tolerance') is not True or d.get('issues')!=[]:
        raise ValueError('; '.join(d.get('issues',[])[:3]) or 'quality/placement/performance screen failed')
    act=report['arms'][arm].get('requested_feature_activity')
    if not isinstance(act,dict) or set(act)!=set(expected_features) or any(v!='observed' for v in act.values()):
        raise ValueError('requested path(s) not independently demonstrated')
    if knob in ('threads','prompt-batch'):
        key={'threads':'pool_workers','prompt-batch':'prompt_batch'}[knob]
        own=[v['native'].get(key) for v in report['loads'] if v['arm']==arm]
        old=[v['native'].get(key) for v in report['loads'] if v['arm']=='A']
        if len(own)!=3 or len(old)!=3 or any(type(v) is not int or v!=value for v in own) or any(not v or v==value for v in old):
            raise ValueError('READY did not confirm the measured change to '+key)
    elif not expected_features:raise ValueError('missing expected native feature keyset')
    if required_full and (not num((d.get('distance') or {}).get('max_half_l1_mass_delta')) or d['distance']['max_half_l1_mass_delta']>0.001):
        raise ValueError('full-vocabulary distance missing/outside tolerance')
    if required_full and any(m[k] is None for k in ('rss_peak_bytes','vram_peak_mib','intertoken_p95_ms')):
        raise ValueError('missing RAM/VRAM or latency samples')
    if m['repeat_spread']>0.20:raise ValueError('unstable 3-trial range exceeds 20% of median')
    base=metrics(report,'A')
    m['delta_pct']={k:round(100*(m[k]/base[k]-1),3) for k in ('prefill_tps','fresh_32768_tps','decode_tps','ttft_ms','rss_peak_bytes','vram_peak_mib') if m.get(k) is not None and base.get(k)}
    return m


def pareto(entries,limit=3):
    axes=(('decode_tps',1),('prefill_tps',1),('ttft_ms',-1),('rss_peak_bytes',-1),('vram_peak_mib',-1))
    if entries and all('fresh_32768_tps' in e['metrics'].get('delta_pct',{}) for e in entries):axes+=(('fresh_32768_tps',1),)
    # Normalize to each arm's contemporary, rotating-order control to avoid comparing
    # raw timings obtained under unrelated day-to-day loads. 1%-noise bin per axis.
    def vector(v):
        return tuple(round(sign*v['metrics']['delta_pct'][k]) for k,sign in axes)
    unique={}
    for e in sorted(entries,key=lambda x:(x['metrics']['repeat_spread'],x['id'])):
        if all(k in e['metrics'].get('delta_pct',{}) for k,_ in axes):unique.setdefault(vector(e),e)
    frontier={v:e for v,e in unique.items() if not any(w!=v and all(x>=y for x,y in zip(w,v)) for w in unique)}
    # Diversity by farthest normalized distance, after keeping the best balanced arm.
    if not frontier:return []
    vs=list(frontier);spans=[max(1,max(v[i] for v in vs)-min(v[i] for v in vs)) for i in range(len(axes))]
    selected=[max(vs,key=lambda v:sum(v[i]/spans[i] for i in range(len(axes))))]
    while len(selected)<min(limit,len(vs)):
        selected.append(max((v for v in vs if v not in selected),key=lambda v:min(sum(((x-y)/s)**2 for x,y,s in zip(v,w,spans)) for w in selected)))
    return [frontier[k] for k in selected]
