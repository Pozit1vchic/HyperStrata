"""Placement diagnostics, not a way to filter bad trials out of qualification."""
from __future__ import annotations
import re, statistics
from collections import defaultdict

def capacity(load):
    n=(load.get('native') or {}).get('expert_slots')
    return n if type(n) is int and n>=0 else None

def membership_signature(obj,prefix=''):
    keys=[prefix+'placement_'+k for k in ('fnv','ready','pending')]
    vals=[obj.get(k) for k in keys]
    if not all(type(v) is int and v>=0 for v in vals) or vals[0]>2**64-1:return None
    return {'fnv64':format(vals[0],'016x'),'logical_ready':vals[1],'reserved_pending':vals[2]}

def membership_compare(a,b,prefix=''):
    x,y=membership_signature(a,prefix),membership_signature(b,prefix)
    return {'status':None if x is None or y is None else 'same_fingerprint' if x==y else 'different_logical_mapping',
            'baseline':x,'candidate':y}

def analyze(rows,loads,arm,repeats,fixed=None):
    """IDs and counts compared per repeat. Matching counts do not prove equal experts.
    Only a frozen diagnostic reporting identical native cache membership fingerprints
    on both sides is marked set-matched. No diagnostic subset can pass a gate."""
    by_load=defaultdict(list); by_row=defaultdict(dict); issues=[]
    valid_repeats=set(range(1,1+repeats))
    def pci(x):
        m=re.fullmatch(r'([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])',str(x))
        return tuple(int(k,16) for k in m.groups()) if m else None
    for load in loads:
        if load.get('arm') not in ('A',arm):continue
        if type(load.get('trial')) is not int or load['trial'] not in valid_repeats:
            issues.append('unexpected native load repeat ID');continue
        by_load[load['arm'],load['trial']].append(load)
    for row in rows:
        if row.get('arm') not in ('A',arm):continue
        if type(row.get('trial')) is not int or row['trial'] not in valid_repeats:
            issues.append('unexpected native row repeat ID');continue
        key=(row['arm'],row['trial']); case=(row['case'],row['state'])
        if case in by_row[key]:issues.append('duplicate native case in placement analysis')
        by_row[key][case]=row
    trials=[]; same=[]
    for i in range(1,repeats+1):
        a,b=by_load['A',i],by_load[arm,i]
        if len(a)!=1 or len(b)!=1:
            issues.append(f'placement trial {i}: missing or duplicate load');continue
        a,b=a[0],b[0];ca,cb=capacity(a),capacity(b)
        eq=ca is not None and ca==cb
        if not eq:issues.append(f'placement trial {i}: initial expert capacity unknown or differs ({ca} vs {cb})')
        na,nb=(load.get('native') or {} for load in (a,b))
        geometry=all(type(na.get(k)) is int and type(nb.get(k)) is int and na[k]==nb[k] and na[k]>0 for k in ('experts','context'))
        device=bool(pci(na.get('gpu_pci')) and pci(na.get('gpu_pci'))==pci(nb.get('gpu_pci')))
        slot_valid=all(type(q.get('batch_slots')) is int and q['batch_slots']==0 for q in (na,nb))
        closed=all(load.get('clean_shutdown') is True for load in (a,b))
        if not (geometry and device and slot_valid and closed):
            issues.append(f'placement trial {i}: native expert geometry/context, PCI GPU, serial slot or shutdown differs/is missing')
        if eq and geometry and device and slot_valid and closed:same.append(i)
        fa,fb=a.get('fixed_cache_fingerprint'),b.get('fixed_cache_fingerprint')
        set_match=bool(fixed is not None and ca==cb==fixed and isinstance(fa,dict) and fa==fb and
                       fa.get('slots')==fixed and re.fullmatch('[0-9a-f]{16}',str(fa.get('fnv64',''))))
        if fixed is not None and not set_match:issues.append(f'frozen placement trial {i}: native expert-set fingerprint not matched')
        aa,bb=by_row['A',i],by_row[arm,i]
        mismatches=[f'{k[0]}/{k[1]}' for k in sorted(aa.keys()|bb.keys()) if k not in aa or k not in bb or
            any(aa[k].get(x)!=bb[k].get(x) for x in ('prompt_id_sha256','output_id_sha256','requested','generated','fresh','reused','finish'))]
        trials.append(dict(trial=i,baseline_slots=ca,candidate_slots=cb,same_initial_capacity=eq,
                           confirmed_frozen_set_match=set_match if fixed is not None else None,divergent_cases=mismatches,
                           matching_geometry_serial_device=geometry and device and slot_valid and closed,
                           initial_logical_membership=membership_compare(na,nb),
                           observed_phase_placement={
                             f'{k[0]}/{k[1]}':{phase:membership_compare(aa[k].get('hp') or {},bb[k].get('hp') or {},f'hp_{phase}_') for phase in ('start','pre_end','dec_start','dec_end')}
                             for k in sorted(aa.keys()&bb.keys()) if any('hp_start_placement_fnv' in (v.get('hp') or {}) for v in (aa[k],bb[k]))}))
    diagnostic={}
    if same:
        keys=set.intersection(*(set(by_row[a,i]) for a in ('A',arm) for i in same))
        for case,state in sorted(keys):
            if state!='warm-fresh' or not case.startswith(('pp-','tg-')):continue
            k='committed_after_prefill_tokens_per_s' if case.startswith('tg-') else 'prefill_tps'
            pairs=[(by_row['A',i][case,state],by_row[arm,i][case,state]) for i in same]
            def rate(r):
                if case.startswith('tg-'):
                    n,ms=r.get('generated'),r.get('decode_ms')
                    return 1000*(n-1)/ms if type(n) is int and n>=2 and type(ms) in (float,int) and ms>0 else None
                return r.get(k)
            vals=[[rate(r[j]) for r in pairs] for j in (0,1)]
            if all(type(x) in (float,int) and x>0 for v in vals for x in v):
                diagnostic[case]={'metric':k,'baseline_median':statistics.median(vals[0]),'candidate_median':statistics.median(vals[1]),'n_pairs':len(same)}
    return {'trials':trials,'matched_initial_capacity_repeats':same,'matched_capacity_descriptive_only':diagnostic,
            'note':'Initial capacity is not cache membership, traffic or identical request state. Diagnostic FNV hashes the logical layer/expert mapping and counts pending reservations, not GPU DMA completion; unknown on older builds. All repeats remain in scoring.'},issues

def target_evidence(report,arm):
    """Report absolute goals separately from the comparative screen. Pure, no
    GPU probe, command execution or extrapolation from short or cached rows."""
    import math
    goals={f'pp-{n}':('prefill',n,10000.) for n in (8192,32768)}
    goals.update({f'tg-{n}':('decode',n,400.) for n in (1024,2048)})
    rows=report.get('rows') or []; reasons=[]; results={}
    reps=report.get('repeats')
    if type(reps) is not int or not 3<=reps<=9:return {'attained':False,'issues':['missing bounded repeat count'],'cases':{}}
    if report.get('full') is not True:reasons.append('quick matrix omits mandatory long workloads')
    if report.get('single_stream') is not True:reasons.append('not confirmed single-stream')
    if report.get('diagnostic_same_binary_control') or report.get('diagnostic_focus'):reasons.append('same-binary/focused diagnostic, not independent full upstream comparison')
    if not isinstance(report.get('env_sha256'),str) or not re.fullmatch('[a-f0-9]{64}',report['env_sha256']):reasons.append('native runtime environment binding missing')
    if report.get('status')!='complete':reasons.append('incomplete report')
    if any(l.get('placement_trace_requested') for l in report.get('loads',[])) or report.get('diagnostic_fixed_slots') is not None:
        reasons.append('diagnostic placement/trace; not production timing')
    # A new goal claim needs the complete comparison too: no selecting a subset.
    if report.get('decisions',{}).get(arm,{}).get('passed_native_screen') is not True:reasons.append('native parity/performance screen did not pass')
    loc,loc_issues=analyze(rows,report.get('loads') or [],arm,reps)
    if loc_issues or any(t['divergent_cases'] for t in loc['trials']):reasons.append('mismatched or unknown A/B placement/output/work')
    for case,(phase,n,target) in goals.items():
        aa=[r for r in rows if r.get('arm')=='A' and r.get('case')==case and r.get('state')=='warm-fresh']
        bb=[r for r in rows if r.get('arm')==arm and r.get('case')==case and r.get('state')=='warm-fresh']
        needed=list(range(1,1+reps))
        rate=None
        if sorted(r['trial'] for r in aa)==needed and sorted(r['trial'] for r in bb)==needed:
            def count(x):return type(x) is int and x>0
            def span(x):return type(x) in (float,int) and math.isfinite(x) and x>0
            def qualifies(r):
                return (count(r.get('fresh')) and r['fresh']==r.get('prompt_tokens') and r.get('reused')==0 and
                    count(r.get('generated')) and r['generated']==r.get('requested') and r.get('finish')=='length' and
                    r.get('full_decode_budget') is True and (phase=='prefill' and r['fresh']==n or phase=='decode' and r['generated']==n) and
                    span(r.get('prompt_ms' if phase=='prefill' else 'decode_ms')))
            if all(qualifies(r) for r in aa+bb):
                # Generated token 1 uses the last prefill output; do not credit it
                # as an output token generated after prefill (with or without MTP).
                rate=statistics.median((r['fresh']*1000/r['prompt_ms'] if phase=='prefill' else (r['generated']-1)*1000/r['decode_ms']) for r in bb)
        results[case]={'median_tps':rate,'target_tps':target,'target_met':None if rate is None else rate>=target}
        if rate is None:reasons.append(case+': full-length fresh matched repeats unavailable')
        elif rate<target:reasons.append(case+': measured median below target')
    return {'attained':not reasons,'issues':reasons,'cases':results,'scope':'Same native binary, config and device only. Fresh PP8192+32768 and single-stream committed output after prefill TG1024+2048; no HTTP/general model claim.'}

def first_divergence(a,b):
    # Old reports carry only whole output hashes. Never fabricate a divergence
    # position. Fresh reports hash 16-token blocks after timing finishes.
    if a.get('output_id_sha256')==b.get('output_id_sha256'):return None
    da,db=(r.get('output_block_sha256') for r in (a,b))
    n=a.get('output_block_tokens')
    sizes=[r.get('generated') for r in (a,b)]
    if not (type(n) is int and n==b.get('output_block_tokens') and 1<=n<=64 and
            all(type(k) is int and 0<=k<=8192 for k in sizes) and isinstance(da,list) and isinstance(db,list) and
            len(da)==(sizes[0]+n-1)//n and len(db)==(sizes[1]+n-1)//n and
            all(isinstance(h,str) and re.fullmatch('[a-f0-9]{64}',h) for h in da+db)):
        return {'first_different_block':None,'note':'old report has no block digests; first differing token unknown'}
    for i,(x,y) in enumerate(zip(da,db)):
        if x!=y:return {'first_different_block':[1+i*n,min(max(sizes),(i+1)*n)],'matching_complete_tokens_before':i*n}
    shared=min(sizes)
    return {'first_different_block':[shared+1,shared+1],'matching_complete_tokens_before':shared} if sizes[0]!=sizes[1] else {'first_different_block':None,'note':'inconsistent whole/block digest evidence'}

def explain(report, arm):
    """Describe every A/B pair and prioritize isolated trial flags from observed
    native traffic. Output flags are allowlisted constants; never run report data."""
    import math
    from roofline import analyze as roofline
    if report.get('schema')!='hyperstrata.native-matrix.v1' or arm=='A' or arm not in (report.get('arms') or {}):
        raise ValueError('native matrix with the requested candidate arm required')
    if report.get('status')!='complete':
        return {'schema':'hyperstrata.matrix.readonly-analysis.v1','arm':arm,'status':'incomplete',
                'arms_failed':report.get('arms_failed',{}),'roofline_accounting':roofline(report,('A',arm)),
                'automatic_application':False,'note':'Incomplete diagnostic report: no target claim or qualification.'}
    rows=report['rows']; loads=report['loads']; reps=report['repeats']
    if type(reps) is not int or not 3<=reps<=9 or len(rows)>2000 or len(loads)>100:
        raise ValueError('invalid native matrix dimensions')
    pl,issues=analyze(rows,loads,arm,reps,report.get('diagnostic_fixed_slots'))
    by={(r['case'],r['state'],r['trial']):r for r in rows if r['arm']=='A'}
    if len(by)!=sum(r['arm']=='A' for r in rows):raise ValueError('duplicate baseline request')
    bb=[r for r in rows if r['arm']==arm]
    bc={(r['case'],r['state'],r['trial']):r for r in bb}
    if len(bc)!=len(bb):raise ValueError('duplicate candidate request')
    def pair_ok(x,y):
        return all(x.get(k)==y.get(k) and x.get(k) is not None for k in ('prompt_id_sha256','output_id_sha256','prompt_tokens','requested','generated','fresh','reused','finish'))
    def nval(x):return type(x) in (float,int) and math.isfinite(x) and x>=0
    cases={};traffic={}; recommended={}
    def add(feature,basis):recommended.setdefault(feature,[]).append(basis)
    measured=('pre_htod_bytes','pre_htod_count','pre_nemo_prefill_resident_routes','pre_nemo_prefill_streamed_routes','pre_nemo_prefill_cpu_routes',
        'pre_cpu_experts','dec_gpu_experts','dec_cpu_experts','dec_htod_bytes','dec_hms_swap_d2h_bytes','pre_last_eval_ms','pre_read_ms',
        'pre_nemo_residual_htod_bytes','pre_nemo_residual_dtoh_bytes','pre_nemo_resident_residual_rows','pre_nemo_resident_residual_avoided_bytes',
        'pre_nemo_resident_residual_capacity_bytes','pre_nemo_partial_residual_avoided_bytes','pre_nemo_residual_stage_loan_bytes',
        'pre_nemo_dma_batched_payloads','pre_nemo_dma_batches','pre_mxfp4_compact_grid_calls','pre_mxfp4_compact_skipped_ctas',
        'pre_nemo_idx_bitonic_rows','dec_nemo_idx_bitonic_rows','pre_graph_record_ms','pre_graph_instantiate_ms',
        'pre_first_scalar_setup_ms','pre_first_scalar_wait_prior_ms','pre_first_scalar_settle_ms')
    for case,state in sorted({k[:2] for k in by.keys()|bc.keys()}):
        keys=[k for k in sorted(by.keys()|bc.keys()) if k[:2]==(case,state)]
        joint=[k for k in keys if k in by and k in bc]
        a=[by[k] for k in joint];b=[bc[k] for k in joint]; label=case+'/'+state
        rates={}
        for metric in ('prefill_tps','committed_after_prefill_tokens_per_s'):
            def value(r):
                if metric=="prefill_tps":return r.get(metric)
                n,ms=r.get("generated"),r.get("decode_ms")
                return 1000*(n-1)/ms if type(n) is int and n>=2 and nval(ms) and ms>0 else None
            vals=[[value(r) for r in rr] for rr in (a,b)]
            if joint and all(nval(x) and x>0 for v in vals for x in v):
                ma,mb=[statistics.median(v) for v in vals]
                rates[metric]={'baseline_median':ma,'candidate_median':mb,'change_pct':100*(mb/ma-1)}
        cases[label]={'paired':len(joint),'union_cases':len(keys),'identical_output_and_work':sum(pair_ok(by[k],bc[k]) for k in joint),'rates':rates}
        # Discrepant EOS makes timing descriptive only. Keep failed attempts
        # visible with actual generated budgets and optional digest localization.
        for rkey in joint:
            x,y=by[rkey],bc[rkey]
            if not pair_ok(x,y):
                cases[label].setdefault('divergent_trials',[]).append({'trial':rkey[2],
                    'generated':[x.get('generated'),y.get('generated')],'requested':[x.get('requested'),y.get('requested')],
                    'finish':[x.get('finish'),y.get('finish')],'first_output_divergence':first_divergence(x,y)})
        if any(r.get('full_decode_budget') is not True for r in a+b):
            cases[label]['timing_scope']='descriptive_only_early_stop_not_same_output_work'
        cnts={}
        for key in measured:
            vv=[(r.get('hp') or {}).get('hp_'+key) for r in b]
            if vv and all(nval(x) for x in vv):cnts[key]=statistics.median(vv)
        if cnts:traffic[label]=cnts
        if b:
            cases[label]['negotiated_pcie_request_samples']=[{'trial':r['trial'],
                'samples':(r.get('resources') or {}).get('pcie_negotiated_samples'),
                'pairs':(r.get('resources') or {}).get('pcie_negotiated_pairs')} for r in b]
            # Values represent distinct instrumented expert and residual memcpy
            # callsites in this engine. Unknown components do not become zero.
            payload=[]
            for r in b:
                hp=r.get('hp') or {};fresh=r.get('fresh')
                if state!='warm-fresh' or type(fresh) is not int or fresh<=0:continue
                h,d,e=(hp.get(k) for k in ('hp_pre_nemo_residual_htod_bytes','hp_pre_nemo_residual_dtoh_bytes','hp_pre_htod_bytes'))
                item={'trial':r['trial'],'expert_h2d_GB':e/1e9 if nval(e) else None,
                      'residual_h2d_GB':h/1e9 if nval(h) else None,'residual_d2h_GB':d/1e9 if nval(d) else None}
                item['expert_h2d_GBps_needed_if_unchanged_at_10000']=e*10000/fresh/1e9 if nval(e) else None
                item['instrumented_distinct_h2d_GBps_needed_if_unchanged_at_10000']=(h+e)*10000/fresh/1e9 if nval(h) and nval(e) else None
                item['residual_d2h_GBps_needed_if_unchanged_at_10000']=d*10000/fresh/1e9 if nval(d) else None
                if any(v is not None for k,v in item.items() if k!='trial'):payload.append(item)
            if payload:cases[label]['instrumented_payload_at_target_rate']=payload
            if state=='new-process':
                cases[label]['cold_start_trials']=[{'trial':r['trial'],'prompt_ms':r.get('prompt_ms'),
                    'native_read_ms':(r.get('hp') or {}).get('hp_pre_read_ms'),
                    'native_last_eval_ms':(r.get('hp') or {}).get('hp_pre_last_eval_ms'),
                    'graph_record_and_instantiate_ms':sum((r['hp']['hp_pre_graph_'+k+'_ms'] for k in ('record','instantiate'))) if all(nval((r.get('hp') or {}).get('hp_pre_graph_'+k+'_ms')) for k in ('record','instantiate')) else None,
                    'warning':'Native graph host timings are not the complete eval, I/O, or CUDA execution.'} for r in b]
        # Drafted tokens are not output throughput. Acceptance says how many
        # proposals survived, not whether the verifier amortized its own cost.
        if b and all(type(r.get(k)) is int and r[k]>=0 for r in b for k in ('offered','accepted')):
            if all(r['accepted']<=r['offered'] for r in b):
                offered=sum(r['offered'] for r in b);accepted=sum(r['accepted'] for r in b)
                cases[label]['draft_work']={'offered':offered,'accepted':accepted,'acceptance_fraction':accepted/offered if offered else None,
                                            'note':'Zero proposals means no observed MTP work; acceptance alone does not measure decode speedup.'}
        if state=='warm-fresh' and case.startswith('pp-') and cnts.get('pre_nemo_residual_dtoh_bytes',0)>0:
            add('prefill-partial-residual',label);add('prefill-residual-stage-loan',label)
        if state=='warm-fresh' and case.startswith('pp-') and cnts.get('pre_htod_bytes',0)>0 and cnts.get('pre_nemo_prefill_streamed_routes',0)>0:
            add('prefill-persistent-stage',label);add('prefill-traffic-budget',label)
            if cnts.get('pre_htod_count',0)>1:add('prefill-dma-batch',label)
        if state=='warm-fresh' and case.startswith('tg-'):
            if cnts.get('dec_hms_swap_d2h_bytes',0)>0:add('immutable-mirror',label)
            if cnts.get('dec_cpu_experts',0)>0 and cnts.get('dec_gpu_experts',0)>0:
                add('decode-early-route',label);add('worker-adaptive',label)
        if state=='warm-fresh' and case.startswith('short-') and cnts.get('pre_cpu_experts',0)>0 and not cnts.get('pre_nemo_prefill_streamed_routes'):
            add('short-target-stream',label)
    activity=(report['arms'].get(arm) or {}).get('requested_feature_activity') or {}
    bad_pairs=sum(not pair_ok(by[k],bc[k]) for k in by.keys()&bc.keys())
    next_checks=[]
    if bad_pairs:
        next_checks.append({'priority':1,'kind':'parity_diagnostic','instruction':'Same current binary, original config vs isolated one-feature trial; compare fixed placement separately from dynamic. Use --same-binary-control, --fixed-placement-from observed report and --focus failing workload. No focus/freeze qualification.'})
    inactive=[k for k,v in activity.items() if v!='observed']
    if inactive:next_checks.append({'priority':2,'kind':'inactive_features','features':inactive,'instruction':'Do not bundle inactive kernels. Check native eligibility; nemo-idx-bitonic is bypassed by BasinKV. Keep the existing cache format.'})
    if any('prefill-partial-residual'==k for k in recommended):
        next_checks.append({'priority':3,'kind':'long_prefill_traffic','features':['prefill-partial-residual','prefill-residual-stage-loan'],'instruction':'Separate trials with compact scratch + resident residual prerequisites; actual rows >8192 and transfer counters. No claim until IDs and full timings agree.'})
    if not any((r.get('offered') or 0)>0 for r in bb):
        next_checks.append({'priority':4,'kind':'decode_speculative_coverage','features':['hsd-batch','verify-rows','hsd-dense-checkpoint','hsd-wide8'],
                            'instruction':'Explicit embedded-MTP/FP16-hot static BasinKV candidate only if config supports it. Compare scalar and narrow HSD first, wide8 separately. Existing report has no speculative offers.'})
    if report.get('arms_failed',{}).get(arm):
        next_checks.insert(0,{'priority':0,'kind':'native_failure','instruction':'Resolve reported native failure and current executable/ABI before timing again.'})
    return {'schema':'hyperstrata.matrix.readonly-analysis.v1','arm':arm,'paired_cases':len(by.keys()&bc.keys()),
            'identical_output_and_work':sum(pair_ok(by[k],bc[k]) for k in by.keys()&bc.keys()),'cases':cases,
            'placement':pl,'placement_issues':issues,'goals':target_evidence(report,arm),'native_traffic_medians':traffic,
            'arms_failed':report.get('arms_failed',{}),'roofline_accounting':roofline(report,('A',arm)),
            'negotiated_pcie_load_samples':[{'trial':l['trial'],'arm':l['arm'],'before_spawn':l.get('pcie_negotiated_before_spawn'),
                'during_load_pairs':(l.get('startup_resource_samples') or {}).get('pcie_negotiated_pairs')} for l in loads if l.get('arm') in ('A',arm)],
            'negotiated_pcie_note':'Optional nvidia-smi current generation/lane samples, device-wide, can downshift at idle. Missing is unknown; no peak bus speed inferred.',
            'isolated_trial_hypotheses':{k:{'cases':v,'previous_activity':activity.get(k,'not_requested'),'already_in_bundle':activity.get(k)=='observed'} for k,v in recommended.items()},
            'next_checks':next_checks,'automatic_application':False,
            'note':'Each suggested flag is an independent unmeasured hypothesis. Expert H2D and residual counters cover distinct instrumented callsites, not total measured PCIe. Required GB/s is a conditional arithmetic payload rate, not bandwidth inference. GPU routing includes streamed placements, not just resident experts. No command was run.'}
