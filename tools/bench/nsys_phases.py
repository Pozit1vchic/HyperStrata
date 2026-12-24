"""Analyze local Nsight SQLite *without executing model/profiler or modifying DB*.

Root phase time intersections and launch-correlation attribution are distinct.
Async kernels can complete outside the narrow NVTX enqueue scope. Graph node
executions are not independent host launch calls. No inferred device idle,
PCIe stalls, memory-controller saturation or missing-table zeroes.
"""
from __future__ import annotations
import argparse
import bisect
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from contextlib import closing

ROOT_LABELS={"HyperStrata/prefill","HyperStrata/prefill_to_decode","HyperStrata/decode"}
SUBPHASE=re.compile(r"HyperStrata/(?:prefill|decode)/(?:moe|gdp|attention|residual_copy|cpu_expert_work|route_wait|stage_wait|expert_transfer|spec_propose|spec_verify|spec_commit|[a-z][a-z0-9_]{0,40})\Z")
MAX_ROWS=2_000_000
MAX_RANGES=100_000

def union_ns(intervals):
    total=0;last=None
    for a,b in sorted(intervals):
        if b<=a:continue
        if last is None or a>=last:total+=b-a
        elif b>last:total+=b-last
        last=b if last is None else max(last,b)
    return total

def merge(intervals):
    out=[]
    for a,b in sorted(intervals):
        if b<=a:continue
        if not out or a>out[-1][1]:out.append([a,b])
        else:out[-1][1]=max(out[-1][1],b)
    return out

def intersect(ordered,ranges):
    # Both inputs merged and sorted; no double counting asynchronous streams.
    i=j=0;out=[]
    while i<len(ordered) and j<len(ranges):
        x,y=ordered[i];a,b=ranges[j]
        if max(x,a)<min(y,b):out.append((max(x,a),min(y,b)))
        if y<=b:i+=1
        else:j+=1
    return out

def pidpart(globalid):
    # NVIDIA's serialized GlobalId: upper 40 bits (hardware, VM, pid), low
    # 24 bits thread. Don't compare the numeric OS PID alone across VMs.
    return (globalid & ((1<<64)-1))>>24 if type(globalid) is int else None

def interval(a,b):
    return type(a) is int and type(b) is int and b>a>=0

def api_class(name):
    if re.match(r"(?:cuda|cu)(?:DeviceSynchronize|CtxSynchronize|StreamSynchronize|EventSynchronize)(?:_ptsz|_ptds)?(?:_v\d+)?$",name):return "host_sync"
    if re.match(r"(?:cuda|cu)StreamWaitEvent(?:_ptsz|_ptds)?(?:_v\d+)?$",name):return "enqueue_dependency"
    if re.match(r"(?:cuda|cu)(?:EventQuery|StreamQuery)(?:_ptsz|_ptds)?(?:_v\d+)?$",name):return "poll"
    if re.match(r"(?:cuda|cu)(?:GraphLaunch|LaunchKernel|LaunchCooperativeKernel|LaunchKernelEx|LaunchCooperativeKernelMultiDevice)(?:_ptsz|_ptds)?(?:_v\d+)?$",name):return "launch"
    if re.match(r"(?:cuda|cu)(?:Memcpy|Memset)",name):return "copy_or_set"
    if re.match(r"(?:cuda|cu)(?:Malloc|Free|MemAlloc|MemFree)",name):return "allocation"
    return "other"

class ScopeIndex:
    """Bounded search: separate merged intervals for each label and thread.

    A long enclosing root range would make backward scans across hundreds of
    earlier siblings quadratic. Each API event now costs one binary search
    per label on its own thread, independent of the number of earlier layers.
    """
    def __init__(self,ranges):
        grouped=defaultdict(list)
        for label,a,b,tid in ranges:
            grouped[tid,label].append((a,b))
        self.search=defaultdict(dict)
        for (tid,label),items in grouped.items():
            ordered=merge(items)
            self.search[tid][label]=([a for a,_ in ordered],ordered)
    def scopes(self,start,end,tid):
        scopes=[]
        for label,(starts,ordered) in self.search.get(tid,{}).items():
            i=bisect.bisect_right(starts,start)-1
            if i>=0 and end<=ordered[i][1]:scopes.append(label)
        return scopes

def analyze(path):
    uri=Path(path).resolve().as_uri()+'?mode=ro'
    with closing(sqlite3.connect(uri,uri=True)) as db:
        db.execute('pragma query_only=ON')
        def cols(table):
            # All table/column names come from constant allowlists.
            return {r[1] for r in db.execute('PRAGMA table_info('+table+')')}
        def strings(i):
            return str(ids.get(i,i))[:280] if isinstance(i,int) else str(i)[:280]
        ids=dict(db.execute('select id,value from StringIds limit '+str(MAX_ROWS+1))) if {'id','value'}<=cols('StringIds') else {}
        if len(ids)>MAX_ROWS:raise ValueError("trace string table too large; capture a shorter request")
        nv=cols('NVTX_EVENTS')
        if not {'start','end','globalTid'}<=nv or not ({'text','textId'}&nv):
            return {'available':False,'reason':'no thread-bound NVTX range schema; phase attribution unavailable'}
        label=("COALESCE(NULLIF(text, ''), textId)" if {'text','textId'}<=nv else 'text' if 'text' in nv else 'textId')
        ranges=[]
        for a,b,x,tid in db.execute('select start,end,'+label+',globalTid from NVTX_EVENTS where end > start'):
            s=strings(x)
            if (s in ROOT_LABELS or SUBPHASE.fullmatch(s)) and interval(a,b) and pidpart(tid):
                ranges.append((s,a,b,tid))
                if len(ranges)>MAX_RANGES:raise ValueError("too many diagnostic scopes; capture a shorter request")
        roots=[r for r in ranges if r[0] in ROOT_LABELS]
        pids={pidpart(r[3]) for r in roots}
        if len(pids)!=1:
            return {'available':False,'reason':'one isolated native process with root phase markers required'}
        pid=next(iter(pids))
        ranges=[r for r in ranges if pidpart(r[3])==pid]
        phases=defaultdict(list)
        for s,a,b,tid in ranges:phases[s].append((a,b,tid))
        # Root scopes are distinct, serial native GEN phases. Refuse ambiguous
        # overlap, rather than invent an ownership relation between requests.
        ordered_roots=sorted((a,b,s) for s,a,b,_ in roots)
        if any(ordered_roots[i][0]<ordered_roots[i-1][1] for i in range(1,len(ordered_roots))):
            return {'available':False,'reason':'overlapping request/phase markers; isolated serial profile required'}
        root_starts=[a for a,_,_ in ordered_roots]
        def root_for(a,b):
            i=bisect.bisect_right(root_starts,a)-1
            if i>=0 and b<=ordered_roots[i][1]:return ordered_roots[i][2]
            return None
        index=ScopeIndex(ranges)
        api_tables={"runtime":"CUPTI_ACTIVITY_KIND_RUNTIME","driver":"CUPTI_ACTIVITY_KIND_DRIVER"}
        have_api={kind:{'start','end','globalTid','nameId','correlationId'}<=cols(tab) for kind,tab in api_tables.items()}
        api_corr={kind:{} for kind in api_tables}
        stats=defaultdict(lambda:{'api':defaultdict(lambda:defaultdict(lambda:[0,0])),
                                  'sync':defaultdict(list),'all_api':defaultdict(list)})
        for kind,tab in api_tables.items():
            if not have_api[kind]:continue
            for i,(a,b,tid,corr,nameid) in enumerate(db.execute("select start,end,globalTid,correlationId,nameId from "+tab+" where end>start")):
                if i>=MAX_ROWS:raise ValueError("too many CUDA API calls; capture a shorter request")
                if not interval(a,b) or pidpart(tid)!=pid:continue
                names=set(index.scopes(a,b,tid));root=root_for(a,b)
                if root:
                    names.add(root)  # worker launch within the isolated root interval
                if not names:continue
                name=strings(nameid);cls=api_class(name)
                for s in names:
                    rec=stats[s];v=rec['api'][kind][name];v[0]+=1;v[1]+=b-a
                    rec['all_api'][kind].append((a,b))
                    if cls=='host_sync':rec['sync'][kind].append((a,b))
                if type(corr) is int and corr>0:
                    old=api_corr[kind].get(corr)
                    # Correlation IDs must identify one containing API event
                    # in this process. Multiple candidates = unknown.
                    api_corr[kind][corr]=None if corr in api_corr[kind] else (tuple(sorted(names)),a,b,name)

        # CUPTI kernel/copy/set activities have their own GPU timestamps.
        tables={"kernel":"CUPTI_ACTIVITY_KIND_KERNEL","memcpy":"CUPTI_ACTIVITY_KIND_MEMCPY",
                "memset":"CUPTI_ACTIVITY_KIND_MEMSET"}
        available={kind:{'start','end','deviceId','globalPid','correlationId'}<=cols(t) for kind,t in tables.items()}
        bytes_ok={kind:kind in ("memcpy","memset") and 'bytes' in cols(t) for kind,t in tables.items()}
        def device_record():
            return {'intervals':defaultdict(list),'sum_ns':defaultdict(int),'count':defaultdict(int),
                    'bytes_by_kind':defaultdict(int),'bytes_total':defaultdict(int),
                    'kernels':defaultdict(lambda:[0,0]),'attribution':defaultdict(int)}
        gpu=defaultdict(device_record)
        all_gpu=defaultdict(lambda:defaultdict(list))
        provenance=defaultdict(lambda:defaultdict(int))
        for kind,tab in tables.items():
            if not available[kind]:continue
            c=cols(tab)
            kname=next((k for k in ('demangledName','shortName') if k in c),'NULL')
            copykind='copyKind' if 'copyKind' in c else 'NULL'
            amount='bytes' if bytes_ok[kind] else 'NULL'
            q="select start,end,deviceId,globalPid,correlationId,"+(kname if kind=='kernel' else 'NULL')+","+(copykind if kind=='memcpy' else 'NULL')+","+amount+" from "+tab+" where end>start"
            for i,(a,b,dev,pidraw,corr,knameid,copykindid,nbytes) in enumerate(db.execute(q)):
                if i>=MAX_ROWS:raise ValueError("too many GPU activities; capture a shorter request")
                if pidpart(pidraw)!=pid or not interval(a,b) or type(dev) is not int:continue
                all_gpu[dev][kind].append((a,b))
                pair=None;source=None
                # Runtime takes precedence only if unique. Driver independent
                # fallback when that runtime correlation was not recorded.
                if corr in api_corr['runtime']:
                    pair=api_corr['runtime'][corr];source='runtime'
                elif corr in api_corr['driver']:
                    pair=api_corr['driver'][corr];source='driver'
                if pair is None:
                    # Startup/shutdown activities may be deliberately outside
                    # the only request's scope; don't call that a lost inner
                    # correlation. A crossing interval is conservatively relevant.
                    in_or_crossing_root=any(a<last and b>first for first,last,_ in ordered_roots)
                    provenance[kind]['unassigned_in_or_crossing_root' if in_or_crossing_root else 'unassigned_outside_root']+=1
                    continue
                names,launch_start,launch_end,api_name=pair
                if b<launch_start:
                    provenance[kind]['invalid_time_order']+=1;continue
                provenance[kind]['attributed_'+source]+=1
                for s in names:
                    v=gpu[s,dev];v['intervals'][kind].append((a,b));v['count'][kind]+=1
                    v['sum_ns'][kind]+=b-a;v['attribution'][source]+=1
                    if type(nbytes) is int and nbytes>=0:
                        v['bytes_total'][kind]+=nbytes
                        if kind=='memcpy' and copykindid is not None:v['bytes_by_kind'][str(copykindid)]+=nbytes
                    if kind=='kernel':
                        v['kernels'][strings(knameid)][0]+=1
                        v['kernels'][strings(knameid)][1]+=b-a
        out=[]
        for phase,rs in sorted(phases.items()):
            wall_ranges=merge((a,b) for a,b,_ in rs)
            dur=union_ns(wall_ranges)
            rec=stats[phase]
            api_summary={}
            for kind,ok in have_api.items():
                if not ok:api_summary[kind]=None;continue
                calls=rec['api'][kind];classes=defaultdict(lambda:[0,0])
                for name,(n,t) in calls.items():
                    v=classes[api_class(name)];v[0]+=n;v[1]+=t
                api_summary[kind]={'classes':{cls:{'calls':classes[cls][0],'host_sum_ms':classes[cls][1]/1e6}
                                              for cls in ('launch','host_sync','enqueue_dependency','poll','allocation','copy_or_set','other')},
                    'host_api_union_ms':union_ns(rec['all_api'][kind])/1e6,
                    'host_sync_call_union_ms':union_ns(rec['sync'][kind])/1e6,
                    'top_calls':[{'name':name,'calls':n,'host_sum_ms':t/1e6}
                                 for name,(n,t) in sorted(calls.items(),key=lambda it:-it[1][1])[:20]]}
            summary={}
            for dev in all_gpu:
                v=gpu[phase,dev];traced=all_gpu[dev]
                temporal={kind:intersect(merge(traced[kind]),wall_ranges) for kind in tables if available[kind]}
                attr={kind:merge(v['intervals'][kind]) for kind in tables if available[kind]}
                dev_all=merge([t for vals in temporal.values() for t in vals])
                device_attributed=merge([t for vals in attr.values() for t in vals])
                td={'correlation_attributed_gpu_execution_count':{k:v['count'][k] if available[k] else None for k in tables},
                    'correlation_attributed_gpu_sum_ms':{k:v['sum_ns'][k]/1e6 if available[k] else None for k in tables},
                    'correlation_attributed_gpu_union_ms':{k:union_ns(attr[k])/1e6 if available[k] else None for k in tables},
                    'attributed_any_gpu_union_ms':union_ns(device_attributed)/1e6 if any(available.values()) else None,
                    'correlation_attributed_payload_bytes':{k:v['bytes_total'][k] if available[k] and bytes_ok[k] else None for k in ("memcpy","memset")},
                    'correlation_attributed_memcpy_bytes_by_cupti_kind':dict(v['bytes_by_kind']) if available['memcpy'] and bytes_ok['memcpy'] else None,
                    'attribution_counts_by_source':dict(v['attribution']),
                    'top_attributed_kernel_sum':[{'name':k,'calls':n,'sum_ms':t/1e6}
                                                 for k,(n,t) in sorted(v['kernels'].items(),key=lambda it:-it[1][1])[:20]] if available['kernel'] else None,
                    # Temporal overlap isn't kernel ownership. Only expose
                    # it for top-level logical phases, not tiny enqueue scopes.
                    'temporal_gpu_activity_overlap_ms':{k:union_ns(temporal[k])/1e6 if available[k] else None for k in tables} if phase in ROOT_LABELS else None,
                    'root_wall_without_any_traced_device_activity_ms':(dur-union_ns(dev_all))/1e6 if phase in ROOT_LABELS and all(available.values()) else None,
                    'physical_gpu_idle_ms':None,'physical_memory_bandwidth_saturation_pct':None,'physical_pcie_stall_ms':None}
                if phase in ROOT_LABELS and have_api['runtime'] and all(available.values()):
                    wait=merge(rec['sync']['runtime'])
                    td['root_runtime_sync_overlap_traced_device_ms']=union_ns(intersect(wait,dev_all))/1e6
                    td['root_runtime_sync_without_traced_device_ms']=(union_ns(wait)-union_ns(intersect(wait,dev_all)))/1e6
                summary[str(dev)]=td
            out.append({'phase':phase,'nvtx_occurrences':len(rs),'host_range_union_ms':dur/1e6,
                        'host_range_sum_ms':sum(b-a for a,b,_ in rs)/1e6,'api':api_summary,'devices':summary})
        return {'schema':'hyperstrata.nsys.phase.v2','available':bool(available['kernel'] and have_api['runtime']),
            'runtime_tables_available':have_api,'device_activity_tables_available':available,
            'device_correlation_coverage':{kind:dict(v) for kind,v in provenance.items()},
            'scope':'One serialized native process. Parent and nested NVTX scopes overlap; do not sum them. Device attribution follows unique launch correlation in that process (driver fallback separate); an async interval may end after its host scope. Root temporal intersections show overlap, not ownership. Host sync call spans can overlap device work and are not GPU stalls. Missing tables/counters unavailable; physical idle, DRAM saturation, link stalls not inferred. CUDA Graph executions can contain multiple device kernels per launch.',
            'ranges':out}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sqlite',type=Path);print(json.dumps(analyze(p.parse_args().sqlite),indent=2,allow_nan=False))
