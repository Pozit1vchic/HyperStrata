"""Generate isolated explicit PERF400 trial configs and select measured candidates.
No model loading, auto-downloading, calibration run, or active config rewrite.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

FEATURES = {
    "worker-adaptive": "HYPER_CPU_WORKER_ADAPTIVE",
    "cpu-pair-rows": "HYPERSTRATA_CPU_PAIR_ROWS",
    "cpu-group-local": "HYPERSTRATA_CPU_GROUP_LOCAL",
    "cpu-hybrid-claims": "HYPERSTRATA_CPU_HYBRID_CLAIMS",
    "prefill-basin-flash": "HYPERSTRATA_NEMO_BASIN_FLASH",
    "prefill-sparse-latent": "HYPERSTRATA_NEMO_PREFILL_SPARSE_LATENT",
    "hsd-dense-run": "HYPERSTRATA_HSD_DENSE_RUN",
    "mxfp4-decode-fused-up": "HYPER_MXFP4_DECODE_FUSED_UP",
    "mxfp4-k128-stage": "HYPER_MXFP4_HALF_STAGE",
    "elastic-mirror": "HYPER_HMS_ELASTIC_MIRROR",
    "prompt-seed": "HYPER_HMS_PROMPT_SEED",
    "duplex-swaps": "HYPER_HMS_DUPLEX_SWAPS",
    "prefill-persistent-stage": "HYPERSTRATA_NEMO_KEEP_STAGE",
    "prefill-traffic-budget": "HYPERSTRATA_NEMO_TRANSFER_BUDGET",
    "prefill-dma-batch": "HYPERSTRATA_NEMO_BATCH_STAGE_DMA",
    "prefill-compact-scratch": "HYPERSTRATA_NEMO_COMPACT_SCRATCH",
    "prefill-gdp-gateprep": "HYPERSTRATA_NEMO_GDP_GATEPREP",
    "prefill-basin-qpack": "HYPERSTRATA_NEMO_BASIN_QPACK",
    "prefill-resident-residual": "HYPERSTRATA_NEMO_RESIDENT_RESIDUAL",
    "prefill-windowed-spill": "HYPERSTRATA_NEMO_WINDOWED_SPILL",
    "prefill-partial-residual": "HYPERSTRATA_NEMO_PARTIAL_RESIDUAL",
    "prefill-residual-stage-loan": "HYPERSTRATA_NEMO_RESIDUAL_STAGE_LOAN",
    "short-target-stream": "HYPERSTRATA_NEMO_SHORT_TARGET_STREAM",
    "decode-early-route": "HYPERSTRATA_NEMO_EARLY_ROUTE",
    "immutable-mirror": "HYPER_HMS_IMMUTABLE_MIRROR",
    "mxfp4-raw-stage": "HYPER_MXFP4_RAW_STAGE",
    "mxfp4-fused-up": "HYPER_MXFP4_FUSED_UP",
    "mxfp4-compact-grid": "HYPER_MXFP4_COMPACT_GRID",
    "mxfp4-tile96": "HYPER_MXFP4_TILE96",
    "nemo-idx-bitonic": "HYPER_NEMO_IDX_BITONIC",
    "basin-scratch-compact": "HYPER_NEMO_BASIN_SCRATCH_COMPACT",
    "cold-short-direct": "HYPERSTRATA_COLD_DIRECT_MAX_NEW",
    "hsd-cost-reprobe": "HYPERSTRATA_HSD_COST_REPROBE",
    "hsd-width-probe": "HYPERSTRATA_HSD_WIDTH_PROBE",
    "hsd-context-copy": "HYPERSTRATA_HSD_CONTEXT_COPY",
    "target-argmax-shards": "HYPERSTRATA_TARGET_ARGMAX_SHARDS",
    "hsd-draft-id": "HYPERSTRATA_HSD_DRAFT_ID",
    "cpu-grouped": "HYPERSTRATA_CPU_GROUPED_VNNI",
    "cpu-overlap": "HYPERSTRATA_NEMO_DECODE_OVERLAP",
    "cpu-pipeline": "STRATA_NEMO_CPU_TILES",
    "hsd-copy": "HYPERSTRATA_HSD_FUSED_CHECKPOINT",
    "hsd-dense-checkpoint": "HYPERSTRATA_HSD_DENSE_CHECKPOINT",
    "mxfp4-word-loads": "HYPERSTRATA_MXFP4_WORD_LOADS",
    "mxfp4-warp-up": "HYPERSTRATA_MXFP4_WARP_UP",
    "prefill-waves": "HYPERSTRATA_HGC_PREFILL_WAVES",
    "prefill-pipeline": "HYPERSTRATA_NEMO_PREFILL_PIPELINE_V3",
    "prefill-class-bands": "HYPERSTRATA_HGC_PREFILL_CLASS_BANDS",
    "prefill-cpu-overlap": "HYPERSTRATA_NEMO_PREFILL_CPU_OVERLAP",
    "lend-stage": "STRATA_NEMO_LEND",
    "target-argmax": "HYPERSTRATA_TARGET_ARGMAX",
    "short-mtp-stage": "HYPERSTRATA_HGC_SHORT_MTP_STAGE",
    "short-mtp-prefill": "HYPERSTRATA_HGC_SHORT_MTP_PREFILL",
    "retain-mirror": "HYPER_HMS_RETAIN_MIRROR",
    "rank-nowait": "HYPER_HMS_RANK_NOWAIT",
    "prompt-restore": "HYPER_HMS_PROMPT_RESTORE",
    "verify-rows": "HYPERSTRATA_HGC_VERIFY_ROWS",
}
OPTINS = (*FEATURES.values(), "HYPERSTRATA_HKS_PROFILE")
FEATURE_VALUES = {"cpu-pipeline":"pipeline64x8", "cold-short-direct":"32"}
# Alternatives are ORed; all thresholds in a given alternative must occur
# within the same request. Never treat a flag or an attempt as path activation.
COUNTER_GATES = {
    "cpu-pair-rows": ({"pre_nemo_cpu_pair_routes":1,"pre_nemo_cpu_pair_row_products":4864},
                      {"dec_nemo_cpu_pair_routes":1,"dec_nemo_cpu_pair_row_products":4864}),
    "cpu-group-local": ({"pre_nemo_group_local_groups":1,"pre_nemo_group_local_uses":1},
                        {"dec_nemo_group_local_groups":1,"dec_nemo_group_local_uses":1}),
    "cpu-hybrid-claims": ({"pre_worker_hybrid_batches":1,"pre_worker_hybrid_p_tasks":1,"pre_worker_hybrid_e_tasks":1,"pre_worker_hybrid_saved_claims":1},
                           {"dec_worker_hybrid_batches":1,"dec_worker_hybrid_p_tasks":1,"dec_worker_hybrid_e_tasks":1,"dec_worker_hybrid_saved_claims":1}),
    "prefill-basin-flash": ({"pre_nemo_basin_flash_calls":1,"pre_nemo_basin_flash_rows":1,"pre_nemo_basin_flash_score_bytes_avoided":1},),
    "prefill-sparse-latent": ({"pre_nemo_prefill_sparse_latent_calls":1,"pre_nemo_prefill_sparse_latent_rows":1,
                              "pre_nemo_prefill_sparse_latent_total_rows":1,"pre_nemo_prefill_sparse_latent_dtoh_saved_bytes":1,
                              "pre_nemo_prefill_sparse_latent_htod_saved_bytes":1},),
    "hsd-dense-run": ({"hsd_dense_run_rows":1,"hsd_dense_run_replayed_rows":0,"hsd_dense_run_bytes":1,"hsd_dense_attn_rows":1,
                       "hsd_tape_rows":1,"hsd_tape_bytes":1,"hsd_dense_cap":2,"hsd_fast_verify_picks":1,"hsd_fast_draft_picks":1},),
    "mxfp4-decode-fused-up": ({"dec_mxfp4_decode_fused_up_calls":1,"dec_mxfp4_decode_fused_up_routes":1},),
    "mxfp4-k128-stage": ({"pre_mxfp4_half_stage_calls":1,"pre_mxfp4_half_stage_ctas":1},),
    "elastic-mirror": ({"pre_hms_elastic_saved_d2h_bytes":1,"pre_hms_elastic_trades":1},
                       {"dec_hms_elastic_saved_d2h_bytes":1,"dec_hms_elastic_trades":1}),
    "prompt-seed": ({"pre_hms_prompt_seed_completed":1,"pre_hms_prompt_seed_reads":1},
                    {"dec_hms_prompt_seed_completed":1,"pre_hms_prompt_seed_reads":1}),
    "duplex-swaps": ({"pre_hms_duplex_trades":1,"pre_hms_duplex_bytes":1},
                     {"dec_hms_duplex_trades":1,"dec_hms_duplex_bytes":1}),
    "worker-adaptive": ({"pre_worker_adaptive_batches":1},{"dec_worker_adaptive_batches":1}),
    "prefill-persistent-stage": ({"pre_nemo_stage_bank_hits":1,"pre_nemo_stage_bank_avoided_bytes":1},),
    "prefill-traffic-budget": ({"pre_nemo_budget_avoided_bytes":1,"pre_nemo_budget_cpu_routes":1},),
    "prefill-dma-batch": ({"pre_nemo_dma_batches":1,"pre_nemo_dma_batched_payloads":2},),
    "prefill-compact-scratch": ({"pre_nemo_compact_scratch_bytes":1},),
    "prefill-gdp-gateprep": ({"pre_nemo_gdp_gateprep_calls":1,"pre_nemo_gdp_gateprep_rows":64},),
    "prefill-basin-qpack": ({"pre_nemo_basin_qpack_calls":1,"pre_nemo_basin_qpack_saved_bytes":1},),
    "prefill-resident-residual": ({"pre_nemo_resident_residual_rows":1,"pre_nemo_resident_residual_reads":1,
                                  "pre_nemo_resident_residual_capacity_bytes":1,"pre_nemo_compact_scratch_bytes":1,
                                  "pre_nemo_resident_residual_avoided_bytes":1},),
    "prefill-partial-residual": ({"pre_nemo_partial_residual_reads":1,"pre_nemo_partial_residual_rows":1,"pre_nemo_partial_residual_avoided_bytes":1},),
    "prefill-residual-stage-loan": ({"pre_nemo_residual_stage_loan_bytes":1,"pre_nemo_residual_stage_loan_rows":1},
                                   {"pre_nemo_tiered_residual_reads":1,"pre_nemo_tiered_residual_rows":1,"pre_nemo_tiered_residual_avoided_bytes":1}),
    "prefill-windowed-spill": ({"pre_nemo_host_window_reads":1,"pre_nemo_host_window_pageable_bytes":1,"pre_nemo_host_window_pinned_bytes":0},
                              {"pre_nemo_host_window_reads":1,"pre_nemo_host_window_pinned_bytes":1,"pre_nemo_host_window_pageable_bytes":0}),
    "short-target-stream": ({"pre_nemo_short_target_streamed_routes":1},),
    "decode-early-route": ({"dec_nemo_early_route_layers":1},),
    "immutable-mirror": ({"pre_hms_immutable_swap_bytes":1},{"dec_hms_immutable_swap_bytes":1}),
    "mxfp4-word-loads": ({"dec_mxfp4_word_load_calls":1},),
    "mxfp4-warp-up": ({"dec_mxfp4_warp_up_calls":1},),
    "mxfp4-raw-stage": ({"pre_mxfp4_raw_stage_calls":1},),
    "mxfp4-fused-up": ({"pre_mxfp4_fused_up_calls":1},),
    "mxfp4-compact-grid": ({"pre_mxfp4_compact_grid_calls":1,"pre_mxfp4_compact_skipped_ctas":1},),
    "mxfp4-tile96": ({"pre_mxfp4_tile96_calls":1},),
    "nemo-idx-bitonic": ({"pre_nemo_idx_bitonic_rows":1},{"dec_nemo_idx_bitonic_rows":1}),
    "basin-scratch-compact": ({"pre_nemo_basin_compact_calls":1,"pre_nemo_basin_scratch_saved_bytes":1,"pre_nemo_basin_scratch_alloc_bytes":1},),
    "cold-short-direct": ({"pre_graph_cold_deferred":1},{"dec_graph_cold_deferred":1}),
    "hsd-cost-reprobe": ({"hsd_cost_reprobe_rounds":1,"drafts_offered":1},),
    "hsd-width-probe": ({"hsd_width_probe_rounds":1,"hsd_width_probe_kept_rows":1,"drafts_offered":3},),
    "hsd-context-copy": ({"hsd_context_rounds":1,"hsd_context_accepted":1,"hsd_context_offered":1,"hsd_context_kept":2,"hsd_context_queries":1},),
    "target-argmax-shards": ({"dec_target_argmax_sharded_picks":1,"dec_target_argmax_picks":1},),
    "hsd-draft-id": ({"dec_hsd_draft_id_picks":1},),
    "hsd-tape": ({"hsd_tape_rows":1,"hsd_tape_bytes":1,"hsd_tape_replayed_rows":0,"hsd_dense_cap":2},),
    "hsd-wide8": ({"hsd_wide_rounds":1,"hsd_wide_rows":8,"hsd_wide_kept_rows":1,"hsd_wide_offered":7,"hsd_wide_accepted":0,"hsd_wide_checkpoint_bytes":1,"hsd_wide_recurrent_bytes":1,"drafts_offered":7},),
}

def path_activity(name, work_rows):
    known=False
    for row in work_rows:
        for alt in COUNTER_GATES[name]:
            if all(type(row.get(k)) is int and row[k]>=0 for k in alt):
                known=True
                if not all(row[k]>=threshold for k,threshold in alt.items()):continue
                if name=="cpu-pair-rows":
                    prefix=next(k.split("_",1)[0] for k in alt)
                    if row[prefix+"_nemo_cpu_pair_row_products"]!=4864*row[prefix+"_nemo_cpu_pair_routes"]:continue
                elif name=="cpu-group-local":
                    prefix=next(k.split("_",1)[0] for k in alt)
                    g,u=row[prefix+"_nemo_group_local_groups"],row[prefix+"_nemo_group_local_uses"]
                    if not g<=u<=4*g:continue
                elif name=="cpu-hybrid-claims":
                    prefix=next(k.split("_",1)[0] for k in alt)
                    if row[prefix+"_worker_hybrid_saved_claims"]>row[prefix+"_worker_hybrid_p_tasks"]+row[prefix+"_worker_hybrid_e_tasks"]:continue
                elif name=="prefill-sparse-latent":
                    sparse,total=row["pre_nemo_prefill_sparse_latent_rows"],row["pre_nemo_prefill_sparse_latent_total_rows"]
                    if 8*sparse>total:continue
                elif name=="prefill-windowed-spill":
                    if row["pre_nemo_host_window_pinned_bytes"]>(256<<20)*row["pre_nemo_host_window_reads"]:continue
                elif name=="hsd-dense-run":
                    rows=row["hsd_dense_run_rows"]
                    if row["hsd_dense_cap"] not in (2,4,8) or row["hsd_dense_run_replayed_rows"]>rows or row["hsd_dense_attn_rows"]>rows:continue
                elif name=="mxfp4-decode-fused-up":
                    if row["dec_mxfp4_decode_fused_up_calls"]>row["dec_mxfp4_decode_fused_up_routes"]:continue
                elif name=="hsd-context-copy":
                    rounds,offered,accepted,kept,queries=(row["hsd_context_"+k] for k in ("rounds","offered","accepted","kept","queries"))
                    if not rounds<=queries or not rounds<=offered<=3*rounds or not 0<=accepted<=offered or not rounds<=kept<=rounds+accepted or kept<rounds+accepted-1:continue
                elif name=="target-argmax-shards":
                    if row["dec_target_argmax_sharded_picks"]>row["dec_target_argmax_picks"]:continue
                elif name=="hsd-width-probe":
                    rounds=row["hsd_width_probe_rounds"];kept=row["hsd_width_probe_kept_rows"];offered=row["drafts_offered"]
                    promoted=row.get("hsd_width_probe_promoted")
                    if not rounds<=kept<=4*rounds or offered<3*rounds or type(promoted) is not int or promoted not in (0,1) or (promoted and rounds<4):continue
                elif name=="hsd-tape":
                    if row["hsd_dense_cap"] not in (2,4,8) or row["hsd_tape_replayed_rows"]>row["hsd_tape_rows"]:continue
                elif name=="hsd-wide8":
                    rounds=row["hsd_wide_rounds"];offered=row["hsd_wide_offered"];accepted=row["hsd_wide_accepted"];kept=row["hsd_wide_kept_rows"]
                    if row["hsd_wide_rows"]!=8*rounds or offered!=7*rounds or row["drafts_offered"]<offered or not 0<=accepted<=offered or not rounds<=kept<=8*rounds:continue
                    # EOS may be emitted without feeding its final row back.
                    if not rounds+accepted-1<=kept<=rounds+accepted:continue
                elif name=="hsd-cost-reprobe" and row["drafts_offered"]<row["hsd_cost_reprobe_rounds"]:continue
                return "observed"
    return "not_observed" if known else "not_measured"

FRESH_ACTIVITY_MIN={
    "prefill-resident-residual":4097,"mxfp4-compact-grid":2048,"nemo-idx-bitonic":8192,
    "prefill-windowed-spill":8193,"prefill-partial-residual":8193,"prefill-residual-stage-loan":8193,"mxfp4-tile96":2048,
    "basin-scratch-compact":8192,"prefill-gdp-gateprep":512,"prefill-basin-qpack":8192,
    "prefill-basin-flash":8192,"prefill-sparse-latent":512,"mxfp4-k128-stage":2048,
}
LONG_DECODE_ACTIVITY={"mxfp4-decode-fused-up","hsd-dense-run","hsd-context-copy","target-argmax-shards"}
EXTREME_SCALAR={"prefill-basin-flash","prefill-sparse-latent","mxfp4-decode-fused-up",
                "elastic-mirror","prompt-seed","duplex-swaps"}
def validate_extreme_features(features,args,env,config=None):
    """Same dependency/alternative checks for generated *and hand edited* trials."""
    features=set(features);config=config or {}
    if {"prefill-basin-flash","prefill-basin-qpack"}<=features:
        raise ValueError("flash Basin and qpack are alternate attention arms; isolate them")
    if "prefill-sparse-latent" in features and "prefill-pipeline" not in features:
        raise ValueError("prefill-sparse-latent requires the explicit prefill-pipeline trial")
    if "hsd-context-copy" in features and ("hsd-batch" not in features or {"hsd-wide8","hsd-width-probe","hsd-cost-reprobe"} & features):
        raise ValueError("hsd-context-copy needs ordinary batched HSD, not wide8 or a competing repricer")
    if "target-argmax-shards" in features and "target-argmax" not in features:
        raise ValueError("target-argmax-shards requires the identical checked target-argmax baseline")
    if "hsd-dense-run" in features and not {"hsd-wide8","hsd-tape"}<=features:
        raise ValueError("hsd-dense-run requires HSD8 and recurrent tape")
    if "hsd-dense-run" in features and str(env.get("HYPERSTRATA_HKS_PROFILE",os.environ.get("HYPERSTRATA_HKS_PROFILE",""))):
        raise ValueError("isolate dense-run from local HKS kernel overrides")
    if {"worker-adaptive","cpu-hybrid-claims"}<=features:
        raise ValueError("isolate hybrid guided claims from worker-adaptive before combining scheduler policies")
    if "cpu-group-local" in features and "cpu-grouped" not in features:
        raise ValueError("cpu-group-local requires grouped CPU VNNI")
    if "cpu-pair-rows" in features and str(env.get("STRATA_NEMO_VNNI_INT8",os.environ.get("STRATA_NEMO_VNNI_INT8","")))!="1":
        raise ValueError("cpu-pair-rows requires existing signed VNNI baseline; no precision changes")
    if EXTREME_SCALAR & features and ("--no-draft" not in args or "hsd-batch" in features or
        config.get("mtp") is True or config.get("drafting") not in (None,"off")):
        raise ValueError("new scalar/memory/prefill candidate requires the original no-draft native profile")
    if "elastic-mirror" in features and {"immutable-mirror","retain-mirror"}&features:
        raise ValueError("elastic already enables bounded retention; isolate it from other mirror modes")
    if {"duplex-swaps","immutable-mirror"}<=features:
        raise ValueError("full immutable mirror removes the outgoing copy duplex swaps require")
    if "mxfp4-k128-stage" in features and {"mxfp4-tile96","mxfp4-raw-stage"}&features:
        raise ValueError("K128, tile96 and raw-stage alternate on the same matrix route")
    dynamic={"elastic-mirror","prompt-seed","duplex-swaps"}
    if dynamic & features and (set(args)&{"--lock-experts","--freeze-experts"} or
        "STRATA_FREEZE_EXPERTS" in env or "STRATA_FREEZE_EXPERTS" in os.environ or
        str(env.get("STRATA_GPU_EXPERTS",os.environ.get("STRATA_GPU_EXPERTS","")))):
        raise ValueError("new memory follower features require dynamic unlocked placement")
    if {"prefill-basin-flash","prefill-basin-qpack"}&features and not set(args)&{"--basinkv","--kv-sparse"}:
        raise ValueError("Basin attention experiments require the existing BasinKV path; no cache mode override")

def flatten_http_counters(native):
    if not isinstance(native,dict) or native.get("scope")!="single_native_gen":return {}
    return {**{prefix+"_"+k:v for prefix,key in (("pre","prefill_work"),("dec","decode_work"),("hsd","hsd"))
            for k,v in (native.get(key) or {}).items()}, "drafts_offered":native.get("mtp_offered")}


def feature_enabled(env, feature):
    key=FEATURES[feature]
    v=str(env.get(key,os.environ.get(key,"")))
    if feature=="cold-short-direct":
        # Native accepts only ASCII decimal 1..64, including leading zeroes.
        n=v.lstrip("0")
        return v.isascii() and v.isdigit() and 1<=len(n)<=2 and 1<=int(n)<=64
    if feature=="lend-stage":return v.startswith("1")
    return v == FEATURE_VALUES.get(feature,"1")

# These switches bypass the qualified path set, change unmeasured kernel math,
# or add timing work. They remain available through --policy custom. A fresh
# hand-edited config shall not bypass measurement by omitting perf400_trial.
UNSCORED_SWITCHES = (
    "HYPERSTRATA_HGC_GDP_GRAPH", "HYPERSTRATA_HGC_NEMO_Q8_REUSE",
    "HYPERSTRATA_HGC_QK_FUSION", "HYPERSTRATA_NEMO_OVERLAP_PARK",
    "STRATA_NEMO_ROUTE_GPU", "STRATA_NEMO_ROUTE_CHECK",
    "STRATA_NEMO_ATTN_WMMA", "STRATA_NEMO_IDX_WMMA",
    "STRATA_NEMO_HOST_CACHE_SWAPS", "STRATA_NEMO_SCORE_ROWS", "STRATA_NEMO_ROUTE_CHUNK",
    "HYPERSTRATA_NVTX", "HYPERSTRATA_LOGIT_AUDIT",
    "HYPERSTRATA_HGC_PROFILE", "HYPERSTRATA_HGC_TRACE",
    "STRATA_NEMO_PROFILE", "STRATA_NEMO_ROUTES", "STRATA_NEMO_DECODE_STATS",
    "STRATA_CPU_PROFILE", "HYPER_HMS_IO_TRACE", "HYPER_HMS_PLACEMENT_TRACE", "HYPER_HMS_PLACEMENT_FINGERPRINT",
    "HYPERSTRATA_PERF400_TELEMETRY",
    "HYPERSTRATA_HAQ_BINDING", "HYPER_HMS_STORAGE_PLAN", "HYPER_HMS_HISTORY_DIR",
    "HYPER_HMS_SPLIT_IO", "HYPER_HMS_IO_GOVERNOR", "HYPER_HMS_VOLUME_SCHED",
    "HYPER_HMS_IO_DEMAND_FIRST", "HYPER_HEP_ADMISSION", "HYPER_HMS_STARTUP_COALESCE",
    "STRATA_NEMO_PREFILL_D2H_V2","STRATA_NEMO_PREFILL_ROUTER_AHEAD",
)
def unscored_switches(env):
    def active(k):
        v=str(env.get(k,os.environ.get(k,"")))
        if k=="STRATA_NEMO_ROUTE_CHECK":return k in env or k in os.environ
        # Mutable external storage/quantization/history manifests are not
        # bound by an env path digest. Do not silently score them as same.
        if k in ("HYPERSTRATA_HAQ_BINDING","HYPER_HMS_STORAGE_PLAN","HYPER_HMS_HISTORY_DIR"):return bool(v)
        if k in ("HYPER_HEP_ADMISSION","HYPER_HMS_IO_GOVERNOR"):return v in ("on","observe")
        return v not in ("","0")
    return [k for k in UNSCORED_SWITCHES if active(k)]

def inherited_trials(env):
    # Unlike a boolean experiment, CPU_TILES had legitimate upstream modes;
    # do not disable or reject those for an otherwise identical baseline.
    return [k for k in OPTINS if
            (str(env.get(k,os.environ.get(k,"")))=="pipeline64x8" if k=="STRATA_NEMO_CPU_TILES"
             else str(env.get(k,os.environ.get(k,""))) not in ("","0"))]

HSD_FLAGS = {
    "--hyper-hsd", "--hyper-hsd-ordered", "--hyper-hsd-batched", "--hyper-hsd-trial", "--hyper-hsd-trace", "--hyper-hsd-wide8", "--hyper-hsd-tape"
}


def value(args, name, default=None):
    vals = [args[i+1] if i+1 < len(args) and not args[i+1].startswith("--") else None
            for i, t in enumerate(args) if t == name]
    # The native main parses separate tokens, not ambiguous flag=value spellings.
    if any(t.startswith(name+"=") for t in args) or len(vals)>1 or (vals and vals[0] is None):
        raise ValueError(f"{name}: use exactly one separate flag/value pair")
    return vals[0] if vals else default


def _strip(args, bare=(), pairs=()):
    out=[]
    i=0
    while i<len(args):
        a=args[i]
        if a in bare:
            i+=1
        elif a in pairs:
            value(args, a)  # validate duplicates/missing values before replacing
            i+=2
        else:
            out.append(a); i+=1
    return out


def _effective_args(cfg):
    from strata_control import user_args
    a = cfg.get("args")
    if not isinstance(a,list) or not all(isinstance(x,str) for x in a):
        raise ValueError("config must contain the actual native args")
    return user_args.merge(list(a), user_args.capture(cfg))


def _native_cuda_imports(path):
    """Read the fixed import directory of one native x64 PE; do not load/execute
    the binary or trust filenames/advertising strings/PATH. Statically linked or
    delay-only CUDA builds cannot be positively identified here and need an
    explicitly declared backend instead.
    """
    from strata_control.engine_identity import is_poly_native
    if not is_poly_native(path):
        raise ValueError("unrecognized native executable for legacy CUDA inference")
    with path.open("rb") as f:
        size=os.fstat(f.fileno()).st_size
        def read(offset,n):
            if offset<0 or n<0 or offset+n>size:raise ValueError("truncated PE")
            f.seek(offset);data=f.read(n)
            if len(data)!=n:raise ValueError("incomplete PE")
            return data
        def u16(b,k):return int.from_bytes(b[k:k+2],"little")
        def u32(b,k):return int.from_bytes(b[k:k+4],"little")
        dos=read(0,64)
        if dos[:2]!=b"MZ":raise ValueError("not a Windows native executable")
        offset=u32(dos,60); header=read(offset,24)
        if header[:4]!=b"PE\0\0" or u16(header,4)!=0x8664 or not 1<=u16(header,6)<=96:
            raise ValueError("not an x64 PE")
        opt=read(offset+24,u16(header,20))
        if len(opt)<128 or u16(opt,0)!=0x20b or u32(opt,108)<2:raise ValueError("missing PE import directory")
        sections=read(offset+24+len(opt),40*u16(header,6))
        def locate(rva,n):
            for i in range(0,len(sections),40):
                base=u32(sections,i+12);raw=u32(sections,i+16);delta=rva-base
                if 0<=delta and delta+n<=raw:return u32(sections,i+20)+delta,raw-delta
            raise ValueError("unmapped PE import directory")
        rva=u32(opt,120);span=u32(opt,124); result=set()
        if not rva or span<20:raise ValueError("empty PE import directory")
        for i in range(min(4096,span//20)):
            pos,_=locate(rva+20*i,20);desc=read(pos,20)
            if not any(desc):return sorted(result)
            pos,avail=locate(u32(desc,12),1)
            raw=read(pos,min(256,avail));end=raw.find(b"\0")
            if end<=0:raise ValueError("invalid imported DLL name")
            name=raw[:end].decode("ascii").lower()
            if name=="nvcuda.dll" or any(name.startswith(prefix) and name[len(prefix):-4].isdigit() and name.endswith(".dll")
                    for prefix in ("cudart64_","cublas64_","cublaslt64_")):
                result.add(name)
        raise ValueError("unterminated PE import directory")


def _legacy_identity(cfg,args,cwd):
    """Legacy 890 omits the labels even for supported native CUDA profiles.
    Facts inferred from actual assets are copied ONLY into the new trial."""
    def native_path(value):
        if not isinstance(value,str) or not value:raise ValueError("missing path in legacy profile")
        path=Path(value).expanduser()
        return (path if path.is_absolute() else cwd/path).resolve(strict=True)
    evidence={}
    if "arch" not in cfg:
        from gguf_reader import GGUFFile
        from hyper_model_import import first_shard
        first=first_shard(native_path(value(args,"--model")))
        if GGUFFile(first).metadata.get("general.architecture")!="nemochonk":
            raise ValueError("PERF400: actual first GGUF shard does not declare general.architecture=nemochonk")
        cfg["arch"]="nemochonk";evidence["arch"]={"first_gguf":str(first),"general.architecture":"nemochonk"}
    if "backend" not in cfg:
        path=native_path(cfg.get("exe"))
        try:
            imports=_native_cuda_imports(path)
        except (ValueError,OSError) as exc:
            raise ValueError(f"PERF400: cannot infer CUDA backend from native executable ({exc}); explicit backend required") from exc
        # A driver import alone can belong to a generic device probe. Require a
        # linked CUDA compute runtime or BLAS alongside it for this native engine.
        if "nvcuda.dll" not in imports or len(imports)<2:
            raise ValueError("PERF400: native compute CUDA imports not established; explicit backend required")
        cfg["backend"]="cuda";evidence["backend"]={"baseline_exe":str(path),"actual_cuda_imports":imports}
    return evidence


def create_candidate(config_path, output, features, pipe_rows=None, hks_profile=None, cpu_timing=False, wide8_control_output=None):
    """Changes only a new config. Context, original model, tokenizer, caches,
    weights/precision, RAM/VRAM policy and explicit thread count remain untouched.
    An explicit hsd-batch trial also changes the drafting/window/freeze graph settings
    it needs, but never silently chooses BasinKV or a different KV dtype.
    """
    src=Path(config_path).resolve();dst=Path(output).resolve()
    if src==dst or dst.exists():
        raise ValueError("candidate output must be a NEW file")
    cfg=json.loads(src.read_text(encoding="utf-8-sig"))
    if (("arch" in cfg and cfg["arch"]!="nemochonk") or ("backend" in cfg and cfg["backend"]!="cuda") or
            type(cfg.get("parallel",1)) is not int or cfg.get("parallel",1)!=1):
        raise ValueError("PERF400 candidate requires a NemoChonk CUDA single-request config")
    cwd=Path(cfg.get("cwd") or "")
    if not cwd.is_absolute() or not cwd.is_dir():
        raise ValueError("candidate needs the baseline's explicit existing absolute native cwd")
    args=_effective_args(cfg)
    if any(a in args for a in ("--layer-split","--batch","--replicas","--expert-card","--split")) or cfg.get("layer_split") not in (None,"auto",""):
        raise ValueError("PERF400 candidates are single-device; multi-device or batch flags not permitted")
    identity=_legacy_identity(cfg,args,cwd)
    basin=cfg.get("basinkv") is True or any(t.split("=",1)[0] in ("--basinkv","--kv-sparse") for t in args)
    if "basin-scratch-compact" in features and not basin:raise ValueError("basin-scratch-compact requires the existing BasinKV cache")
    if "nemo-idx-bitonic" in features and basin:
        raise ValueError("nemo-idx-bitonic only serves native sparse attention, not BasinKV; preserve your cache and remove this feature")
    if not features and not hks_profile:
        raise ValueError("explicitly select which experimental features to evaluate")
    if len(set(features)) != len(features) or set(features)-set((*FEATURES,"hsd-batch","hsd-wide8","hsd-tape")):
        raise ValueError("unknown or duplicate candidate feature")
    if "short-mtp-stage" in features and "short-mtp-prefill" not in features:
        raise ValueError("short-mtp-stage needs short-mtp-prefill in the same trial")
    if "short-mtp-prefill" in features:
        if "hsd-batch" not in features and ("--no-draft" in args or cfg.get("mtp") is not True):
            raise ValueError("short-mtp-prefill requires an explicit embedded-MTP baseline or hsd-batch trial")
        if any(f in args for f in ("--draft-model", "--dflash2", "--leviathan")):
            raise ValueError("short-mtp-prefill is restricted to the built-in NemoChonk draft")
        inherited=(cfg.get("env") or {}).get("STRATA_NEMO_PIPE_ROWS",os.environ.get("STRATA_NEMO_PIPE_ROWS","0"))
        rows=pipe_rows if "prefill-waves" in features and pipe_rows is not None else inherited
        if not str(rows).isascii() or not str(rows).isdigit() or not 1<=int(rows)<=8192:
            raise ValueError("short-mtp-prefill needs STRATA_NEMO_PIPE_ROWS in 1..8192")
    env=dict(cfg.get("env") or {})
    inherited_env={**os.environ,**env}
    validate_extreme_features(features,args,inherited_env,cfg)
    if hks_profile and "hsd-dense-run" in features:raise ValueError("isolate dense-run from HKS profile")
    if "worker-adaptive" in features and "STRATA_POLY_CPU_SPIN_US" in inherited_env:
        raise ValueError("worker-adaptive: existing explicit STRATA_POLY_CPU_SPIN_US overrides the adaptive worker")
    stream_feats={"prefill-persistent-stage","prefill-traffic-budget","short-target-stream","prefill-dma-batch"}
    if set(features) & stream_feats:
        rows=pipe_rows if "prefill-waves" in features and pipe_rows is not None else inherited_env.get("STRATA_NEMO_PIPE_ROWS","0")
        if not str(rows).isascii() or not str(rows).isdigit() or not 1<=int(rows)<=8192:
            raise ValueError("stage/traffic experiments require the existing prefill pipeline (1..8192 rows)")
        if "lend-stage" in features or str(inherited_env.get("STRATA_NEMO_LEND","0")) not in ("","0"):
            raise ValueError("stage/traffic experiments cannot combine with lending stage memory")
    if {"prefill-partial-residual","prefill-residual-stage-loan","prefill-windowed-spill"} & set(features) and not {"prefill-compact-scratch","prefill-resident-residual"} <= set(features):
        raise ValueError("residual extensions require existing prefill-compact-scratch and prefill-resident-residual")
    if "prefill-resident-residual" in features and "prefill-compact-scratch" not in features:
        raise ValueError("prefill-resident-residual borrows compact scratch only; requires prefill-compact-scratch")
    if "prefill-compact-scratch" in features and ("lend-stage" in features or
            str(inherited_env.get("STRATA_NEMO_LEND","0")) not in ("","0")):
        raise ValueError("compact scratch requires a fixed layout; isolate it from lending")
    if "immutable-mirror" in features and "retain-mirror" in features:raise ValueError("immutable and retained mirror policies are alternatives")
    if "immutable-mirror" in features and ("--lock-experts" in args or "--freeze-experts" in args or
            "STRATA_FREEZE_EXPERTS" in inherited_env or str(inherited_env.get("STRATA_GPU_EXPERTS",""))):
        raise ValueError("immutable-mirror requires dynamic, unlocked expert placement")
    if {"mxfp4-raw-stage","mxfp4-tile96"} <= set(features):
        raise ValueError("isolate mxfp4-tile96 from raw stage")
    if "decode-early-route" in features and "cpu-overlap" in features:
        raise ValueError("isolate decode-early-route from decode overlap")
    if "hsd-tape" in features and "hsd-wide8" not in features:
        raise ValueError("hsd-tape requires the explicit HSD8 experiment")
    if "hsd-wide8" in features:
        if not {"hsd-batch","verify-rows","hsd-dense-checkpoint"} <= set(features):
            raise ValueError("hsd-wide8 requires hsd-batch, verify-rows and hsd-dense-checkpoint")
        if {"hsd-width-probe","hsd-cost-reprobe"} & set(features):
            raise ValueError("hsd-wide8 uses its own admission policy; exclude width and cost reprobe")
    if {"hsd-width-probe","hsd-cost-reprobe"} <= set(features):
        raise ValueError("width probe and cost re-probe are separate admission policies")
    if {"hsd-draft-id","hsd-cost-reprobe","hsd-width-probe"} & set(features) and "hsd-batch" not in features:
        raise ValueError("HSD draft-ID/reprobe experiments need hsd-batch; they cannot change initial admission")
    no_draft_features=stream_feats|EXTREME_SCALAR|{"prefill-gdp-gateprep","prefill-basin-qpack","basin-scratch-compact","prefill-compact-scratch","prefill-resident-residual","prefill-partial-residual","prefill-residual-stage-loan","prefill-windowed-spill","nemo-idx-bitonic","immutable-mirror","cold-short-direct","decode-early-route","cpu-overlap","cpu-pipeline","lend-stage","target-argmax","prefill-cpu-overlap"}
    if no_draft_features & set(features) and ("hsd-batch" in features or "--no-draft" not in args or
            cfg.get("mtp") is True or cfg.get("drafting") not in (None,"off")):
        raise ValueError("scalar CPU/target/lending experiments require a no-draft baseline; keep its native --no-draft, layout, and graphs")
    if "target-argmax" in features and value(args,"--lookup","3")!="0":
        raise ValueError("target-argmax requires explicit --lookup 0 (plain greedy target only)")
    if "cpu-pipeline" in features and str((cfg.get("env") or {}).get("STRATA_NEMO_VNNI_INT8",os.environ.get("STRATA_NEMO_VNNI_INT8","")))!="1":
        raise ValueError("cpu-pipeline requires the already enabled signed VNNI baseline; no precision changes")
    if "lend-stage" in features:
        stage=str((cfg.get("env") or {}).get("STRATA_NEMO_STAGE_MB",os.environ.get("STRATA_NEMO_STAGE_MB","")))
        if ("--vram-pool" not in args or "--freeze-experts" in args or
            "STRATA_FREEZE_EXPERTS" in inherited_env or
            not stage.isascii() or not stage.isdigit() or not 1<=int(stage)<=8192):
            raise ValueError("lend-stage requires original no-draft VRAM pool, explicit positive stage size and unfrozen expert placement")
    if {"hsd-copy","hsd-dense-checkpoint"} & set(features) and "hsd-batch" not in features:
        raise ValueError("HSD checkpoint options require hsd-batch in the same explicit trial")
    if "prefill-class-bands" in features and "prefill-waves" not in features:
        raise ValueError("prefill-class-bands requires prefill-waves")
    if "prefill-cpu-overlap" in features and "prefill-pipeline" not in features:
        raise ValueError("prefill-cpu-overlap requires prefill-pipeline")
    if "verify-rows" in features and "hsd-batch" not in features:
        raise ValueError("verify-rows requires hsd-batch in the same explicit trial")
    if "hsd-batch" in features and ({"retain-mirror","rank-nowait","prompt-restore"} & set(features)):
        raise ValueError("hsd-batch freezes expert placement and requires MTP; evaluate HMS follower/rank/restore in a separate non-HSD candidate")
    if "prompt-restore" in features and not (cfg.get("drafting") == "off" or cfg.get("mtp") is False):
        raise ValueError("prompt-restore requires an explicit no-MTP baseline (drafting=off or mtp=false)")
    if {"rank-nowait","retain-mirror","prompt-restore"} & set(features) and ("--freeze-experts" in args or
            "STRATA_FREEZE_EXPERTS" in (cfg.get("env") or {}) or "STRATA_FREEZE_EXPERTS" in os.environ):
        raise ValueError("HMS follower/rank/restore experiment needs unfrozen expert placement")
    if pipe_rows is not None and "prefill-waves" not in features:
        raise ValueError("--pipe-rows requires prefill-waves")
    env=dict(cfg.get("env") or {})
    if inherited_trials(env) or unscored_switches(env):
        raise ValueError("experimental flags already inherited; use a clean baseline config/environment to isolate the trial")
    if any(x in HSD_FLAGS for x in args):
        raise ValueError("baseline already has HSD experimental flags; remove them in a separate clean baseline to isolate this trial")
    # R4: HSD8 reserves its rollback tape before the ordinary VRAM pool
    # claim. Preserve the user's actual layout by default. Previous releases
    # stripped --vram-pool and made an unrelated placement control, which can
    # obscure the effect of drafting. An explicit no-pool baseline is still
    # allowed, but must be prepared and chosen independently.
    if wide8_control_output is not None:
        raise ValueError("--wide8-control-output has been retired: HSD8 now preserves --vram-pool; use the original config as control or supply your own no-pool baseline")
    pool_present="--vram-pool" in args
    if "hsd-wide8" in features:
        if any(t.split("=",1)[0] in ("--dump-layers","--draft-head-q4","--draft-vocab-file","--draft-vocab") for t in args):
            raise ValueError("wide8 needs the original embedded draft, unrestricted vocab and no layer dump")
        if any(t.startswith("--vram-pool=") for t in args):
            raise ValueError("wide8 requires an unambiguous bare --vram-pool flag, or an explicitly no-pool baseline")
    env.update({k:"0" for f,k in FEATURES.items() if k != "STRATA_NEMO_CPU_TILES" and f not in COUNTER_GATES})
    env["HYPERSTRATA_HKS_PROFILE"]=""
    for feature in FEATURES:
        if feature in features:
            env[FEATURES[feature]]=FEATURE_VALUES.get(feature,"1")
    if "prefill-waves" in features:
        effective=pipe_rows if pipe_rows is not None else env.get("STRATA_NEMO_PIPE_ROWS",os.environ.get("STRATA_NEMO_PIPE_ROWS","0"))
        try:r=int(effective)
        except (ValueError,TypeError):raise ValueError("invalid STRATA_NEMO_PIPE_ROWS") from None
        if not 64<=r<=8192:
            raise ValueError("prefill-waves requires explicit --pipe-rows in 64..8192 or the existing value in that range")
        env["STRATA_NEMO_PIPE_ROWS"]=str(r)
    if hks_profile:
        path=Path(hks_profile).resolve()
        if not path.is_file() or path.stat().st_size==0:
            raise ValueError("HKS requires an actual local profile generated for this binary/device/driver")
        env["HYPERSTRATA_HKS_PROFILE"]=str(path)
    if "hsd-batch" in features:
        if ("--basinkv" not in args and "--kv-sparse" not in args) or "--basinkv-paged" in args:
            raise ValueError("hsd-batch requires already configured static BasinKV; no silent cache mode change")
        if (value(args,"--basinkv-pool-mib","0")!="0" or value(args,"--basinkv-hot-quant","fp16")!="fp16"
                or value(args,"--snap-dtype","f32")!="f32" or value(args,"--partial-window","0")!="0"):
            raise ValueError("hsd-batch requires static pool=0, FP16 hot KV, F32 recurrence snapshots, no partial-window")
        if any(x in args for x in ("--draft-model","--dflash2","--draft","--leviathan","--stochastic-mtp")):
            raise ValueError("hsd-batch trial must use only the embedded MTP head, no external/stochastic drafter")
        env["STRATA_FREEZE_EXPERTS"]="1"
        bare={"--no-draft","--no-graphs"}
        pairs={"--lookup","--window","--mtp-window"}
        args=_strip(args,bare,pairs)
        wide="hsd-wide8" in features
        width="8" if wide else "4"
        knobs=["--hyper-hsd-batched","--no-graphs","--lookup","0","--window",width,"--mtp-window",width]
        if wide:knobs.append("--hyper-hsd-wide8")
        if "hsd-tape" in features:knobs.append("--hyper-hsd-tape")
        args+=knobs
        from strata_control import user_args
        user=_strip(user_args.capture(cfg),bare,pairs)
        cfg["user_args"]=user+knobs
        cfg["args_written"]=list(args)
        cfg["drafting"]="mtp";cfg["mtp"]=True
    env["HYPERSTRATA_PERF400_TELEMETRY"]="1" if cpu_timing else "0"
    cfg.update(args=args,env=env)
    cfg["perf400_trial"]={
        "schema":"hyperstrata.perf400.candidate.v1","qualified":False,
        "features":sorted(features)+(["hks-local-profile"] if hks_profile else []),
        "native_eligibility":"unknown_not_executed","legacy_identity_evidence":identity,
        "notes":"Explicit opt-ins only; native eligibility can decline a path. Test isolated with --perf400 before any qualified launch.",
    }
    if "hsd-wide8" in features:
        cfg["perf400_trial"]["placement_policy"]={"original_pool":pool_present,"candidate_pool":pool_present,
            "layout":"original VRAM pool" if pool_present else "original conventional non-VMM scratch",
            "changed_flags":[],"required_matched_control":str(src),
            "note":"Retain the original context and VRAM reserve; actual rollback tape reservation and admission must be reported by the native engine."}
    # Exclusive creation; clean up only files created by this invocation if
    # either write fails. Never modify the source or a previously existing file.
    created=[]
    try:
        for path,obj in [(dst,cfg)]:
            with path.open("x",encoding="utf-8") as f:
                created.append(path);json.dump(obj,f,ensure_ascii=False,indent=2);f.write("\n")
    except BaseException:
        for path in created:
            try:path.unlink()
            except OSError:pass
        raise
    return {"candidate":str(dst),"qualified":False,"features":cfg["perf400_trial"]["features"],
            "required_matched_control":str(src) if "hsd-wide8" in features else None,
            "placement_policy_changed":False,
            "model_context_precision_preserved":True,
            "note":"No model or benchmark started."}


def choose_candidate(bench, gates, qualification, root, exe, candidates, native_reports=None):
    """Select the fastest *qualified* config for the exact current machine, native
    binary, immutable inputs and local report. This is a next-launch choice, not
    a hot engine reconfiguration. A small or missing report never enables a path.
    """
    eligible=[]; rejected=[]
    native_reports=native_reports or [None]*len(candidates)
    if len(native_reports)!=len(candidates):raise ValueError("provide one --native-qualification per --candidate in the same order")
    for (config, report),native_report in zip(candidates,native_reports):
        try:
            path=Path(config).resolve(); measured=json.loads(Path(report).read_text(encoding="utf-8-sig"))
            current=qualification.bind(bench,root,path,exe)
            qualification.check_joint(bench,gates,measured,current)
            native_goals=qualification.check_native_goals(bench,measured,current,path,native_report)
            result=gates.result_summary(measured["runs"]["A"],measured["runs"]["B"])
            # Maximize the weakest normalized achieved goal across real text workloads.
            # No extrapolation from small prompts, theoretical bandwidth or synthetic CUDA probes.
            rates=[r["decode"]["candidate_median"]/400 for r in result.values()]
            rates += [result[f"fresh-{n}"]["prefill"]["candidate_median"]/10000 for n in gates.FRESH]
            ttft=max(r["ttft"]["candidate_median"] for r in result.values())
            trial_cfg=json.loads(path.read_text(encoding="utf-8-sig"))
            enabled=sorted(set(((trial_cfg.get("perf400_trial") or {}).get("features") or [])+current.get("required_native_paths",[])))
            activity=gates.feature_activity(measured["runs"]["B"]["rows"],enabled)
            eligible.append({"configuration":str(path),"qualification":str(Path(report).resolve()),
                "feature_activity":activity,
                "minimum_fraction_of_targets":min(rates),"worst_case_median_client_ttft_ms":ttft,
                "all_http_sample_medians_over_targets": all(x>=1 for x in rates),
                "native_long_workload_target_proven":native_goals["attained"],"native_goals":native_goals,
                "native_qualification":str(Path(native_report).resolve()),"per_case":result})
        except (ValueError,OSError,KeyError,TypeError,IndexError,ArithmeticError) as e:
            rejected.append({"configuration":str(config),"reason":str(e)})
    eligible.sort(key=lambda x:(-x["minimum_fraction_of_targets"],x["worst_case_median_client_ttft_ms"]))
    return {"schema":"hyperstrata.perf400.selection.v1","selected":eligible[0] if eligible else None,
            "eligible_count":len(eligible),"rejected":rejected,
            "live_configuration_changed":False,
            "note":"No matching measurements: keep baseline" if not eligible else
                "Measured next-launch recommendation; use explicit --policy perf400 --qualification HTTP_REPORT --native-qualification FULL_NATIVE_MATRIX."}
