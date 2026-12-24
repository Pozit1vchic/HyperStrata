"""Read-only, per-workload resource accounting of native matrices.

Payload counters are *instrumented submitted/completed payloads* (per their
native definitions), not total PCIe link bytes, memory-controller samples,
GPU stalls, kernel counts, or actual achieved bandwidth. No hardware query.
"""
from __future__ import annotations
import math
import statistics
from collections import defaultdict

# PCI-SIG Gen1/2 8b/10b, Gen3/4/5 128b/130b, per-direction decimal bytes/sec.
# Excludes TLP/DLLP, replay, flow-control, host memory or platform overhead.
# Gen6+ FLIT/FEC is deliberately not approximated by the old encoding.
PCI_RATE={1:2.5e9*8/10/8,2:5e9*8/10/8,
          3:8e9*128/130/8,4:16e9*128/130/8,5:32e9*128/130/8}

def intval(x):
    return x if type(x) is int and 0<=x<1<<63 else None

def num(x):
    if type(x) is int:return intval(x)
    return x if type(x) is float and math.isfinite(x) and x>=0 else None

def fraction(n,d):
    return n/d if n is not None and d is not None and d>0 else None

def median_required(rows,key):
    vals=[r.get(key) for r in rows]
    valid=[x for x in vals if num(x) is not None]
    return {"median":statistics.median(valid) if valid and len(valid)==len(rows) else None,
            "measured_rows":len(valid),"rows":len(rows)}

def observed_link(resources):
    """Assume the maximum sampled link only as a conditional optimistic cap."""
    pairs=resources.get("pcie_negotiated_pairs")
    if not isinstance(pairs,list):return None
    caps=[]
    for p in pairs[:32]:
        if not isinstance(p,dict):continue
        g,w,c=(intval(p.get(k)) for k in ("generation","width","samples"))
        if g in PCI_RATE and w in (1,2,4,8,12,16,32) and c:
            caps.append((PCI_RATE[g]*w,g,w,c))
    if not caps:return None
    ceiling,gen,width,_=max(caps)
    return {"generation":gen,"width":width,"samples":sum(x[3] for x in caps),
            "different_supported_link_pairs":len({(x[1],x[2]) for x in caps}),
            "illustrative_peak_bytes_per_second_each_direction":ceiling}

def partial_sum(*parts):
    known=[v for v in parts if v is not None]
    return sum(known) if known else None

def path_accounting(row,phase):
    hp=row.get("hp")
    hp=hp if isinstance(hp,dict) and hp.get("hp_v")==1 else {}
    def integer(k):return intval(hp.get("hp_"+phase+"_"+k))
    def n(k):return num(hp.get("hp_"+phase+"_"+k))
    # Exactly these separate native counters (weights + residual; swap + residual).
    # If a legacy row has only one category, the partial sum is a lower bound,
    # never silently interpret the other missing category as zero.
    h2d_weight,h2d_residual=integer("htod_bytes"),integer("nemo_residual_htod_bytes")
    d2h_swap,d2h_residual=integer("hms_swap_d2h_bytes"),integer("nemo_residual_dtoh_bytes")
    h2d=partial_sum(h2d_weight,h2d_residual)
    d2h=partial_sum(d2h_swap,d2h_residual)
    count=intval(row.get("fresh") if phase=="pre" else row.get("generated"))
    count=count if phase=="pre" or count is None else max(0,count-1)
    wall=num(row.get("prompt_ms" if phase=="pre" else "decode_ms"))
    target=10000 if phase=="pre" else 400
    target_s=fraction(count,target)
    scope="fresh prompt rows" if phase=="pre" else "actually emitted after-prefill tokens (first excluded)"
    link=observed_link(row.get("resources") or {})
    cap=link["illustrative_peak_bytes_per_second_each_direction"] if link else None
    required_h2d=fraction(h2d,target_s);required_d2h=fraction(d2h,target_s)
    optimistic_h2d_ms=1000*h2d/cap if h2d is not None and cap else None
    optimistic_d2h_ms=1000*d2h/cap if d2h is not None and cap else None
    floor_ms=max(optimistic_h2d_ms,optimistic_d2h_ms) if optimistic_h2d_ms is not None and optimistic_d2h_ms is not None else (
        optimistic_h2d_ms if optimistic_d2h_ms is None else optimistic_d2h_ms)
    # This is conditional on the same recorded payload and same maximum
    # sampled link, and assumes perfect overlapping independent directions.
    # It is never a measured clock or universal throughput upper bound.
    cap_rate=1000*count/floor_ms if count is not None and floor_ms else None
    impossible_unchanged=bool(cap and (required_h2d is not None and required_h2d>cap or required_d2h is not None and required_d2h>cap))
    source_timer=hp.get("hp_cpu_timer")==1
    # Older generic engine spans are not proof that Nemo-specific paths were
    # instrumented. Preserve raw counters, but mark scope. Optional Nemo CPU
    # timer value is unavailable if no explicit samples completed.
    cpu_calls=integer("nemo_cpu_work_calls") if source_timer else None
    cpu_span=n("nemo_cpu_work_ms") if cpu_calls else None
    resident,streamed,cold=(integer("nemo_prefill_"+k+"_routes") for k in ("resident","streamed","cpu"))
    routes=sum((resident,streamed,cold)) if None not in (resident,streamed,cold) else None
    gr,cr=integer("gpu_experts"),integer("cpu_experts")
    if row.get("state")!="warm-fresh":
        target_s=None;required_h2d=required_d2h=None
        floor_ms=cap_rate=None;impossible_unchanged=False
    out={"count":count,"count_scope":scope,"requested_output_budget":intval(row.get("requested")),
         "actual_output_tokens":intval(row.get("generated")),"fresh_prompt_rows":intval(row.get("fresh")),
         "full_decode_budget":row.get("full_decode_budget") is True,"finish":row.get("finish"),"native_ms":wall,"actual_tokens_per_s":1000*count/wall if count and wall else None,
         "expert_weight_h2d_bytes":h2d_weight,"residual_h2d_bytes":h2d_residual,
         "outgoing_expert_swap_d2h_bytes":d2h_swap,"residual_d2h_bytes":d2h_residual,
         "expert_and_residual_h2d_bytes_lower_bound":h2d,"expert_and_residual_d2h_bytes_lower_bound":d2h,
         "separate_component_coverage_complete":None not in (h2d_weight,h2d_residual,d2h_swap,d2h_residual),
         "instrumented_h2d_bytes_per_count":fraction(h2d,count),"instrumented_d2h_bytes_per_count":fraction(d2h,count),
         "h2d_payload_bytes_per_native_second":1000*h2d/wall if h2d is not None and wall else None,
         "d2h_payload_bytes_per_native_second":1000*d2h/wall if d2h is not None and wall else None,
         "logical_weight_upload_batches":integer("htod_count"),"gpu_expert_routes":gr,"cpu_expert_routes":cr,
         "cpu_routes_per_count":fraction(cr,count),"gpu_route_fraction":fraction(gr,gr+cr) if None not in (gr,cr) else None,
         "prefill_resident_routes":resident,"prefill_streamed_routes":streamed,"prefill_cpu_routes":cold,
         "prefill_resident_route_fraction":fraction(resident,routes),"prefill_streamed_route_fraction":fraction(streamed,routes),
         "prefill_cpu_route_fraction":fraction(cold,routes),"generic_cpu_span_ms":n("cpu_ms"),
         "generic_route_wait_ms":n("route_wait_ms"),"generic_stage_wait_ms":n("stage_wait_ms"),
         "nemo_cpu_timer_enabled":source_timer,"nemo_cpu_work_calls":cpu_calls,"nemo_sampled_cpu_work_ms":cpu_span,
         "device_link_samples":link,"target_tps":target,"target_native_seconds":target_s,
         "required_h2d_payload_bytes_per_second_if_unchanged":required_h2d,
         "required_d2h_payload_bytes_per_second_if_unchanged":required_d2h,
         "conditional_link_only_optimistic_floor_ms":floor_ms,"conditional_link_only_optimistic_tps_ceiling":cap_rate,
         "unchanged_payload_exceeds_sampled_link_ideal":impossible_unchanged if cap and target_s else None,
         # NVML utilization is sampled, not occupancy or link saturation.
         "request_device_gpu_util_avg_pct":num((row.get("resources") or {}).get("device_gpu_util_avg_pct")),
         "request_engine_cpu_logical_cores_avg":num((row.get("resources") or {}).get("engine_cpu_logical_cores_avg")),
         "kernel_launch_count":None,"gpu_kernel_ms":None,"gpu_idle_ms":None,"physical_pcie_stall_ms":None,
         "dram_bandwidth_saturation_pct":None,"attention_device_ms":None,"moe_device_ms":None}
    if phase=="pre":
        for key in ("restore_ms","setup_ms","read_ms","eval_ms","last_eval_ms","end_read_ms","other_ms","read_calls","read_rows","eval_calls","eval_rows"):
            out["native_"+key]=n(key)
        out["native_prefill_to_decode_ms"]=num(row.get("prefill_to_decode_ms"))
        for key in ("nemo_prefill_grouped_layers","nemo_prefill_scalar_layers","nemo_prefill_grouped_cpu_only_layers",
                    "nemo_prefill_scalar_host_layers","nemo_prefill_scalar_short_layers","nemo_layer_major_reads",
                    "nemo_layer_major_rows","nemo_token_major_calls","nemo_stage_loan_attempts","nemo_stage_loan_admitted",
                    "nemo_stage_loan_refused_phase","nemo_stage_loan_refused_geometry","nemo_stage_loan_refused_capacity",
                    "nemo_stage_loan_refused_resource","nemo_stage_loan_requested_bytes","nemo_stage_loan_reserved_slots",
                    "nemo_stage_loan_total_slots","nemo_stage_loan_stride_bytes","nemo_residual_stage_loan_rows",
                    "nemo_tiered_residual_reads","nemo_tiered_residual_rows","nemo_tiered_residual_avoided_bytes",
                    "nemo_host_window_reads","nemo_host_window_pinned_bytes","nemo_host_window_pageable_bytes",
                    "nemo_basin_flash_calls","nemo_basin_flash_fallbacks"):
            out[key]=integer(key)
    else:
        o,a=intval(row.get("offered")),intval(row.get("accepted"))
        out["drafts_offered"]=o
        out["drafts_accepted"]=a if None not in (o,a) and a<=o else None
        out["draft_acceptance_fraction"]=fraction(a,o) if None not in (o,a) and a<=o else None
        for key in ("admit_ms","propose_ms","verify_ms","commit_emit_ms"):
            out["hsd_"+key]=num(hp.get("hp_hsd_"+key)) if source_timer else None
        for key in ("batch_rounds","batch_fenced","verified_rows","kept_rows","wide_rows","wide_kept_rows","tape_rows","tape_replayed_rows","dense_run_rows","dense_run_replayed_rows",
                    "dense_attn_rows","fast_verify_picks","fast_draft_picks","flexible_rounds","flexible_rows","flexible_kept_rows","wide_reprices"):
            out["hsd_"+key]=intval(hp.get("hp_hsd_"+key))
    return out

def analyze(report,arms=None):
    """All supplied rows, including failed parity/EOS cases; descriptive only."""
    rows=report.get("rows")
    if not isinstance(rows,list) or len(rows)>2000:raise ValueError("invalid native matrix rows")
    groups=defaultdict(list)
    for row in rows:
        if not isinstance(row,dict):raise ValueError("invalid native matrix row")
        arm,case,state=(row.get(k) for k in ("arm","case","state"))
        if not all(isinstance(v,str) and len(v)<=64 for v in (arm,case,state)):raise ValueError("invalid arm/case/state")
        if arms is not None and arm not in arms:continue
        # Include both native phases of every row. Prefix replay/cold-start
        # are labeled separately and target arithmetic is withheld.
        for phase in ("pre","dec"):groups[(arm,case,state,phase)].append(path_accounting(row,phase))
    out={}
    for (arm,case,state,phase),samples in sorted(groups.items()):
        scalars={k for r in samples for k,v in r.items() if num(v) is not None or v is None}
        out.setdefault(arm,{})[case+"/"+state+"/"+("prefill" if phase=="pre" else "decode")]={"sample_count":len(samples),
             "scope":samples[0]["count_scope"],"metrics":{k:median_required(samples,k) for k in sorted(scalars)},
             "all_components_known_rows":sum(r["separate_component_coverage_complete"] for r in samples),
             "full_decode_budget_rows":sum(r["full_decode_budget"] for r in samples),
             "early_stop_rows":sum(r["finish"]=="stop" and not r["full_decode_budget"] for r in samples),
             "cpu_timer_enabled_rows":sum(r["nemo_cpu_timer_enabled"] for r in samples),
             "sampled_links":[r["device_link_samples"] for r in samples],
             "unchanged_payload_exceeds_sampled_link_ideal_rows":sum(r["unchanged_payload_exceeds_sampled_link_ideal"] is True for r in samples),
             "link_ceiling_evaluable_rows":sum(r["unchanged_payload_exceeds_sampled_link_ideal"] is not None for r in samples)}
    return {"schema":"hyperstrata.native.roofline.v1","cases":out,
        "diagnostic_only":True,"note":"All rows are descriptive, not screened qualification. No hardware queries. Instrumented expert/residual payload is not full PCIe bus traffic; ceilings use only PCIe Gen1–5 links sampled across the request (not a phase-specific link capture) and their ideal line coding, no assumption of saturation. No speculative proposal tokens counted. Zero generic wait span is not proof of no Nemo wait. Kernel/device wait/attention/MoE require explicit separate Nsight capture, absent here."}
