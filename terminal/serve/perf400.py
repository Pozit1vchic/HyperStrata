"""Additive native telemetry for completed, serial HyperStrata requests.

The legacy DONE/BDONE and timing contract remain intact. Missing measurement is
None, never a guess based on utilization, model size, target rows or API tokens.
"""
from __future__ import annotations

import math
import statistics

SCHEMA = "hyperstrata.perf400.request.v1"
COUNTS = (
    "nemo_cpu_pair_routes","nemo_cpu_pair_row_products","nemo_group_local_groups","nemo_group_local_uses",
    "worker_hybrid_batches","worker_hybrid_p_tasks","worker_hybrid_e_tasks","worker_hybrid_saved_claims",
    "nemo_basin_flash_calls","nemo_basin_flash_rows","nemo_basin_flash_score_bytes_avoided","nemo_basin_flash_fallbacks",
    "nemo_prefill_sparse_latent_calls","nemo_prefill_sparse_latent_rows","nemo_prefill_sparse_latent_total_rows",
    "nemo_prefill_sparse_latent_dtoh_saved_bytes","nemo_prefill_sparse_latent_htod_saved_bytes",
    "mxfp4_decode_fused_up_calls","mxfp4_decode_fused_up_routes","mxfp4_half_stage_calls","mxfp4_half_stage_ctas",
    "hms_elastic_saved_d2h_bytes","hms_elastic_trades","hms_elastic_capacity_bytes",
    "hms_prompt_seed_completed","hms_prompt_seed_reads","hms_duplex_trades","hms_duplex_bytes",
    "nemo_tiered_residual_reads","nemo_tiered_residual_rows","nemo_tiered_residual_avoided_bytes",
    "nemo_host_window_reads","nemo_host_window_pinned_bytes","nemo_host_window_pageable_bytes",
    "nemo_stage_loan_attempts", "nemo_stage_loan_admitted", "nemo_stage_loan_refused_phase",
    "nemo_stage_loan_refused_geometry", "nemo_stage_loan_refused_capacity", "nemo_stage_loan_refused_resource",
    "nemo_stage_loan_requested_bytes", "nemo_stage_loan_reserved_slots", "nemo_stage_loan_total_slots",
    "nemo_stage_loan_stride_bytes", "nemo_gdp_gateprep_calls", "nemo_gdp_gateprep_rows",
    "nemo_basin_qpack_calls", "nemo_basin_qpack_saved_bytes",
    "nemo_basin_scratch_alloc_bytes",
    "nemo_basin_scratch_saved_bytes",
    "nemo_basin_compact_calls",
    "nemo_stage_loan_fenced_waves",
    "nemo_stage_loan_logical_misses",
    "nemo_stage_loan_uploads",
    "nemo_stage_loan_split_chunks",
    "mxfp4_tile96_calls",
    "nemo_stage_loan_pressure_calls",
    "nemo_residual_stage_loan_rows",
    "nemo_residual_stage_loan_bytes",
    "nemo_partial_residual_avoided_bytes",
    "nemo_partial_residual_rows",
    "nemo_partial_residual_reads",
    "nemo_idx_bitonic_rows",
    "mxfp4_compact_skipped_ctas",
    "mxfp4_compact_grid_calls",
    "nemo_resident_residual_capacity_bytes",
    "nemo_resident_residual_reads",
    "nemo_token_major_calls",
    "nemo_layer_major_rows",
    "nemo_layer_major_reads",
    "nemo_residual_dtoh_bytes",
    "nemo_residual_htod_bytes",
    "nemo_resident_residual_avoided_bytes",
    "nemo_resident_residual_rows",
    "hsd_draft_id_picks", "nemo_early_route_cold_routes", "nemo_early_route_layers", "worker_adaptive_chunked_batches",
    "worker_adaptive_batches", "hms_immutable_swap_hits", "hms_immutable_swap_bytes", "target_argmax_picks", "target_argmax_sharded_picks", "graph_cold_deferred", "graph_record_calls", "first_scalar_attributions",
    "gpu_experts", "cpu_experts", "batch_cached", "batch_staged",
    "htod_bytes", "htod_count", "hms_swap_d2h_bytes", "hms_mirror_retained",
    "hms_mirror_reclaimed", "hms_mirror_reused", "hms_rank_busy_kick",
    "hms_rank_busy_take", "hms_prompt_restore_ops", "nemo_grouped_uses",
    "nemo_grouped_weight_passes", "nemo_cpu_work_calls", "nemo_decode_overlap_layers", "hsd_fused_checkpoints", "hsd_dense_checkpoints", "mxfp4_fused_up_calls", "mxfp4_word_load_calls", "mxfp4_warp_up_calls", "mxfp4_raw_stage_calls",
    "nemo_prefill_resident_routes", "nemo_prefill_streamed_routes", "nemo_prefill_cpu_routes", "nemo_short_staged_routes",
    "nemo_prefill_grouped_layers", "nemo_prefill_scalar_layers", "nemo_short_mtp_grouped_layers",
    "nemo_prefill_grouped_cpu_only_layers","nemo_prefill_scalar_host_layers","nemo_prefill_scalar_short_layers",
    "nemo_prefill_pinned_layers", "nemo_prefill_scalar_device_merge", "nemo_prefill_pair_layers", "nemo_prefill_overlap_layers",
    "nemo_decode_pipeline_layers", "nemo_decode_pipeline_routes",
    "nemo_compact_scratch_bytes", "nemo_dma_batches", "nemo_dma_batched_payloads",
    "nemo_stage_bank_hits", "nemo_stage_bank_avoided_bytes", "nemo_budget_avoided_bytes", "nemo_budget_cpu_routes", "nemo_short_target_streamed_routes",
    "nemo_prefill_class_bands", "nemo_prefill_wave_layers", "nemo_verify_grouped_layers",
    "nemo_prompt_lent_bytes",
)
SPANS = ("first_scalar_setup_ms", "first_scalar_wait_prior_ms", "first_scalar_settle_ms", "graph_record_ms", "graph_instantiate_ms", "cpu_ms", "route_wait_ms", "stage_wait_ms", "nemo_cpu_work_ms")
HSD_SPANS = ("admit_ms", "propose_ms", "verify_ms", "commit_emit_ms")
PRE_COUNTS = ("read_calls", "read_rows", "eval_calls", "eval_rows")
PRE_SPANS = ("restore_ms", "setup_ms", "read_ms", "eval_ms", "last_eval_ms", "end_read_ms", "other_ms")
HSD_COUNTS = ("context_queries","context_rounds","context_offered","context_accepted","context_kept","fast_verify_picks","fast_draft_picks","dense_attn_scratch_bytes","flexible_rounds","flexible_rows","flexible_kept_rows","wide_reprices","dense_run_rows","dense_run_replayed_rows","dense_run_bytes","dense_attn_rows","tape_rows","tape_replayed_rows","tape_bytes","dense_cap","wide_recurrent_bytes","wide_checkpoint_bytes","wide_accepted","wide_offered","wide_rounds","wide_kept_rows","wide_rows","width_probe_promoted","width_probe_kept_rows","width_probe_rounds","cost_reprobe_rounds","requested", "request_eligible", "cost_parked", "fence_parked",
              "parked_scalar", "control_scalar", "unqualified_scalar", "verified_rows", "kept_rows", "batch_rounds", "batch_fenced")
_INT = {"hp_v", "hp_image_rows", "hp_cpu_timer", "hp_decode_valid"} | {
    f"hp_{phase}_{name}" for phase in ("pre", "dec") for name in COUNTS
} | {f"hp_hsd_{name}" for name in HSD_COUNTS} | {f"hp_pre_{name}" for name in PRE_COUNTS}
_FLOAT = {"hp_prompt_ms", "hp_decode_ms", "hp_pre_transition_ms"} | {f"hp_pre_{name}" for name in PRE_SPANS} | {
    f"hp_{phase}_{name}" for phase in ("pre", "dec") for name in SPANS
} | {f"hp_hsd_{name}" for name in HSD_SPANS}


def from_tail(fields):
    """Only allow our finite numeric extension fields. Legacy engines emit none."""
    out = {}
    for tok in fields:
        key, eq, raw = tok.partition("=")
        if not eq or key in out or (key not in _INT and key not in _FLOAT):
            continue
        try:
            val = int(raw) if key in _INT else float(raw)
            if val >= 0 and math.isfinite(val):
                out[key] = val
        except (ValueError, OverflowError):
            pass
    return out if out.get("hp_v") == 1 else {}


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


def _rate(n, ms):
    return round(n * 1000 / ms, 2) if _number(n) and _number(ms) and n > 0 and ms > 0 else None


def report(segments, api_generated, finish, first_engine_token_s, vision_rows=False):
    """Request-level attribution is only valid for a single dedicated native GEN.
    Continuations can do more work than the original prompt; do not pretend
    cumulative work is the number of fresh input IDs. Preserve ordinary API stats.
    """
    if not any(seg.get("hp_v") == 1 for seg in segments):
        return None
    if len(segments) != 1 or segments[0].get("hp_v") != 1:
        # A continuation is not another sample of the user's original prompt.
        # Preserve its native numbers for diagnosis, never fold them into the
        # first leg or qualify their aggregate. No prompt, output IDs or text.
        legs = []
        for i, seg in enumerate(segments[:16]):
            leg = {"leg": i + 1, "measured": seg.get("hp_v") == 1}
            if leg["measured"]:
                for k in ("prompt_read", "reused", "generated", "hp_prompt_ms", "hp_decode_ms", "hp_pre_transition_ms",
                          *(f"hp_pre_{k}" for k in (*PRE_COUNTS, *PRE_SPANS, *COUNTS, *SPANS))):
                    v = seg.get(k)
                    if _number(v):
                        leg[k] = v
            legs.append(leg)
        return {"schema": SCHEMA, "scope": "unavailable_multi_leg", "qualifiable": False,
                "leg_count": len(segments), "native_legs": legs, "truncated": len(segments) > len(legs)}
    s = segments[0]
    fresh, reuse, generated = (s.get(k) for k in ("prompt_read", "reused", "generated"))
    prompt_ms, decode_ms = s.get("hp_prompt_ms"), s.get("hp_decode_ms")
    images = bool(vision_rows or s.get("hp_image_rows"))
    dec_valid = s.get("hp_decode_valid") == 1
    offered, accepted = s.get("drafts_offered"), s.get("drafts_accepted")
    if not (_number(offered) and _number(accepted) and accepted <= offered):
        offered = accepted = None
    out = {
        "schema": SCHEMA, "scope": "single_native_gen", "finish": finish,
        "vision_rows": images, "fresh_rows": fresh, "reused_rows": reuse,
        "native_prompt_ms": prompt_ms, "native_fresh_rows_per_s": _rate(fresh, prompt_ms),
        "native_prefill_to_decode_ms": s.get("hp_pre_transition_ms"),  # not included in either legacy phase clock
        "native_generated_tokens": generated,  # native emitted tokens incl. reasoning and possible EOS, never rejected drafts
        "api_generated_tokens": api_generated,
        "native_decode_ms": decode_ms if dec_valid else None,
        "native_committed_tokens_per_s": _rate(generated, decode_ms) if dec_valid and isinstance(generated, int) and generated >= 2 else None,
        "native_post_prefill_committed_tokens_per_s": _rate(generated-1, decode_ms) if dec_valid and type(generated) is int and generated >= 2 else None,
        "queue_to_first_engine_token_ms": round(first_engine_token_s * 1000, 3) if _number(first_engine_token_s) else None,
        "client_ttft_ms": None,  # full network/frontend measurement is taken by the local HTTP client
        "mtp_offered": offered, "mtp_accepted": accepted,
        "mtp_acceptance_fraction": round(accepted / offered, 6) if offered else None,
        "hsd": {name: s.get(f"hp_hsd_{name}") for name in (*HSD_COUNTS, *HSD_SPANS)},
        "cpu_timer_enabled": s.get("hp_cpu_timer") == 1,
    }
    for phase, name in (("pre", "prefill_work"), ("dec", "decode_work")):
        if phase == "dec" and not dec_valid:
            out[name] = None
            continue
        raw = {k: s.get(f"hp_{phase}_{k}") for k in (*COUNTS, *SPANS)}
        if phase == "pre":
            raw.update({k: s.get(f"hp_pre_{k}") for k in (*PRE_COUNTS, *PRE_SPANS)})
        # No GPU event duration was recorded: wall time minus CPU span is NOT GPU time.
        raw["gpu_kernel_ms"] = None
        raw["pci_total_h2d_bytes"] = None
        raw["pci_total_d2h_bytes"] = None
        # These are the instrumented expert upload and follower swap payload only.
        out[name] = raw
    # Native reuse may include image rows; error/cancel and decode continuation are diagnostic only.
    out["qualifiable"] = bool(
        finish in ("length", "stop")
        and s.get("finish") in ("length", "stop")
        and not images
        and dec_valid
        and _number(fresh) and _number(reuse) and _number(generated)
        and _number(out["native_committed_tokens_per_s"])
        and generated == api_generated
        and fresh + reuse == s.get("prompt_tokens")
    )
    return out


def aggregate(history):
    """Bounded live HAT observation. Never select kernels from these mixed real requests.
    Buckets are actual new prompt sizes, no concurrency or vision contamination.
    """
    latest = history[0].get("perf400") if history else None
    buckets = {}
    for row in history[:60]:
        p = row.get("perf400")
        if not p or not p.get("qualifiable"):
            continue
        n = p["fresh_rows"]
        bucket = "<1k" if n < 1024 else "1k-8k" if n < 8192 else "8k-32k" if n < 32768 else "32k+"
        buckets.setdefault(bucket, []).append(p)
    out = {}
    for key, rows in buckets.items():
        def median(metric):
            vals = [r[metric] for r in rows if _number(r.get(metric))]
            return round(statistics.median(vals), 2) if vals else None
        d, f = median("native_post_prefill_committed_tokens_per_s"), median("native_fresh_rows_per_s")
        out[key] = {
            "samples": len(rows), "decode_tok_s_median": d, "fresh_prefill_tok_s_median": f,
            "queue_to_engine_token_ms_median": median("queue_to_first_engine_token_ms"),
            "mtp_acceptance_fraction_median": median("mtp_acceptance_fraction"),
            "decode_goal_observed": None if d is None else d >= 400,
            "fresh_prefill_goal_observed": None if f is None else f >= 10000,
        }
    return {"schema": "hyperstrata.perf400.observations.v1", "last": latest,
            "recent_text_buckets": out, "qualified_profile": False,
            "note": "Local workload observations; not a controlled A/B or a kernel qualification."}
