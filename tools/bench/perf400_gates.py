"""Pure qualification of explicitly measured PERF400 workloads; does not execute them."""
import math
import statistics

PROTOCOL = "hyperstrata.perf400.qualification.v1"
FRESH = (1024, 8192, 32768)
CASES = ("prose", "code", *(f"fresh-{n}" for n in FRESH))


def finite(v):
    return type(v) in (float, int) and math.isfinite(v) and v > 0


def _case(run, case):
    return [r for r in run.get("rows", ()) if r.get("case") == case]


def _rate(r, key):
    # For new native counters, prefer the unrounded engine clock.
    p = r.get("perf400_native") or {}
    return p.get(key) if p.get("schema") == "hyperstrata.perf400.request.v1" else None


def _med(rows, key):
    # Decode clock starts after the first token. Both old and new HTTP wire
    # rates used total emitted count; derive the correct work from validated
    # native count/clock rather than crediting the prefill-produced token.
    vals=[]
    for r in rows:
        if key=="decode_tps":
            p=r.get("perf400_native") or {}
            n=r.get("native_generated")
            ms=p.get("native_decode_ms") if p.get("schema")=="hyperstrata.perf400.request.v1" else r.get("decode_ms")
            vals.append(1000*(n-1)/ms if type(n) is int and n>=2 and finite(ms) else None)
        elif key=="prefill_tps":
            native=_rate(r,"native_fresh_rows_per_s")
            vals.append(native if native is not None else r.get(key))
        else:vals.append(r.get(key))
    return statistics.median(vals) if vals and all(finite(v) for v in vals) else None


def joint_issues(a, b):
    errors = []
    x,y=[r.get("initial_expert_placement") or {} for r in (a,b)]
    for k in ("expert_slots","experts"):
        if type(x.get(k)) is not int or type(y.get(k)) is not int or x[k]<=0 or x[k]!=y[k]:
            errors.append("initial expert placement missing/different: "+k)
    for case in CASES:
        aa, bb = _case(a, case), _case(b, case)
        if len(aa) != len(bb) or len(aa) < 3:
            errors.append(case + ": at least 3 matched repeats required")
            continue
        if [r.get("trial") for r in aa] != [r.get("trial") for r in bb] or len({r.get("trial") for r in aa}) != len(aa):
            errors.append(case + ": repeat IDs missing or duplicated")
            continue
        for x, y in zip(aa, bb):
            label = f"{case} #{x['trial']}"
            if not x.get("native_token_ids_sha256") or x["native_token_ids_sha256"] != y.get("native_token_ids_sha256"):
                errors.append(label + ": exact generated token IDs not matched")
            for r in (x,y):
                # Old baseline binaries lack the extension; only their actual,
                # validated legacy DONE clocks are eligible. If A does emit it,
                # check it as strictly as B instead of trusting arbitrary rates.
                for nk,mk,rk in (("native_generated","decode_ms","decode_tps"),("native_prompt_read","prefill_ms","prefill_tps")):
                    n,ms,rate=(r.get(k) for k in (nk,mk,rk))
                    if type(n) is not int or n<=0 or not finite(ms) or not finite(rate) or abs(n-ms*rate/1000)>.002+.00005*(ms+rate):
                        errors.append(label+": incomplete/inconsistent legacy native counters")
                if r is x and r.get("perf400_native") is None:continue
                p = r.get("perf400_native") or {}
                if p.get("schema")!="hyperstrata.perf400.request.v1" or p.get("qualifiable") is not True or p.get("scope") != "single_native_gen":
                    errors.append(label + ": missing serial native PERF400 measurements")
                d_ms, f_ms = p.get("native_decode_ms"), p.get("native_prompt_ms")
                if not (all(type(p.get(k)) is int and p[k]>=0 for k in ("native_generated_tokens","fresh_rows","reused_rows"))
                        and p.get("native_generated_tokens") == r.get("native_generated")
                        and p.get("fresh_rows") == r.get("native_prompt_read")
                        and p.get("reused_rows") == r.get("prefix_cached")
                        and finite(d_ms) and finite(f_ms)
                        and finite(r.get("decode_ms")) and finite(r.get("prefill_ms"))
                        and abs(d_ms-r["decode_ms"])<=.051 and abs(f_ms-r["prefill_ms"])<=.051
                        and finite(p.get("native_committed_tokens_per_s"))
                        and finite(p.get("native_fresh_rows_per_s"))
                        and abs(p["native_committed_tokens_per_s"] - p["native_generated_tokens"]*1000/d_ms) < 0.1
                        and abs(p["native_fresh_rows_per_s"] - p["fresh_rows"]*1000/f_ms) < 0.1):
                    errors.append(label + ": missing or inconsistent native precision counters")
                post=p.get("native_post_prefill_committed_tokens_per_s")
                if r is y or post is not None:
                    n=p.get("native_generated_tokens")
                    if not (type(n) is int and n>=2 and finite(d_ms) and finite(post) and abs(post-(n-1)*1000/d_ms)<0.1):
                        errors.append(label+": missing/inconsistent post-prefill committed decode rate")
            if (x.get("native_prompt_read"),x.get("prefix_cached"))!=(y.get("native_prompt_read"),y.get("prefix_cached")):
                errors.append(label + ": baseline/candidate fresh or reused row counts differ")
            for r in (x, y):
                if not finite(r.get("decode_tps")) or not finite(r.get("ttft_text_ms")):
                    errors.append(label + ": valid decode and client TTFT required")
                if r.get("native_prompt_read") != r.get("prefill_new"):
                    errors.append(label + ": native fresh row count missing or inconsistent")
                if case.startswith("fresh-"):
                    target = int(case.split("-")[1])
                    n = r.get("native_prompt_read")
                    reuse = r.get("prefix_cached")
                    if type(n) is not int or type(reuse) is not int or not (0.65 * target <= n <= 1.35 * target) or not 0 <= reuse <= n // 10:
                        errors.append(label + ": not within actual fresh-row size band / cache allowance")
                    if not finite(r.get("prefill_tps")):
                        errors.append(label + ": native fresh prefill rate absent")
        d1,d2 = _med(aa,"decode_tps"),_med(bb,"decode_tps")
        if not (d1 and d2 and d2 >= d1*1.03):
            errors.append(case + ": candidate decode median must improve >=3%")
        if case.startswith("fresh-"):
            f1,f2 = _med(aa,"prefill_tps"),_med(bb,"prefill_tps")
            if not (f1 and f2 and f2 >= f1*1.03):
                errors.append(case + ": candidate fresh prefill median must improve >=3%")
        t1,t2 = _med(aa,"ttft_text_ms"),_med(bb,"ttft_text_ms")
        if not (t1 and t2 and t2 <= t1 * 1.10):
            errors.append(case + ": candidate client TTFT median must not regress over 10%")
    return list(dict.fromkeys(errors))


def result_summary(a, b):
    out = {}
    for case in CASES:
        aa,bb = _case(a,case),_case(b,case)
        out[case] = {}
        for label,key in (("decode","decode_tps"),("prefill","prefill_tps"),("ttft","ttft_text_ms")):
            base,candidate = _med(aa,key),_med(bb,key)
            out[case][label] = {"baseline_median":base,"candidate_median":candidate,
                "candidate_over_baseline": candidate/base if base and candidate else None}
        d = out[case]["decode"]["candidate_median"]
        f = out[case]["prefill"]["candidate_median"]
        out[case]["decode_400_observed"] = None if d is None else d >= 400
        out[case]["fresh_prefill_10000_observed"] = None if f is None or not case.startswith("fresh-") else f >= 10000
    return out

def feature_activity(rows, features):
    """Report observed path use when native counters exist; flag presence alone is
    never activation. Unsupported counters stay not_measured."""
    mapping = {
        "cpu-grouped": ("nemo_grouped_uses",),
        "retain-mirror": ("hms_mirror_retained", "hms_mirror_reused"),
        "rank-nowait": ("hms_rank_busy_kick", "hms_rank_busy_take"),
        "prompt-restore": ("hms_prompt_restore_ops",),
    }
    out = {}
    from hyper_perf400 import COUNTER_GATES,path_activity,flatten_http_counters,FRESH_ACTIVITY_MIN,LONG_DECODE_ACTIVITY
    for feature in features:
        if feature in COUNTER_GATES:
            eligible=rows
            if feature in FRESH_ACTIVITY_MIN:
                minimum=FRESH_ACTIVITY_MIN[feature]
                eligible=[r for r in rows if type(r.get("native_prompt_read")) is int and r["native_prompt_read"]>=minimum and r.get("prefix_cached")==0]
            elif feature in LONG_DECODE_ACTIVITY:
                eligible=[r for r in rows if type(r.get("native_generated")) is int and r["native_generated"]>=256 and
                          r.get("native_generated")==r.get("budget") and r.get("finish")=="length"]
            out[feature]=path_activity(feature,(flatten_http_counters(r.get("perf400_native")) for r in eligible));continue
        vals=[]
        for r in rows:
            native=r.get("perf400_native") or {}
            if native.get("scope") != "single_native_gen":
                continue
            if feature=="hsd-batch":
                vals.append((native.get("hsd") or {}).get("batch_rounds"))
            elif feature=="cpu-overlap":
                vals.append((native.get("decode_work") or {}).get("nemo_decode_overlap_layers"))
            elif feature=="hsd-copy":
                vals.append((native.get("decode_work") or {}).get("hsd_fused_checkpoints"))
            elif feature=="hsd-dense-checkpoint":
                vals.append((native.get("decode_work") or {}).get("hsd_dense_checkpoints"))
            elif feature=="cpu-pipeline":
                vals.append((native.get("decode_work") or {}).get("nemo_decode_pipeline_layers"))
            elif feature=="target-argmax":
                for phase in ("prefill_work","decode_work"):
                    vals.append((native.get(phase) or {}).get("target_argmax_picks"))
            elif feature=="prefill-pipeline":
                vals.append((native.get("prefill_work") or {}).get("nemo_prefill_pinned_layers"))
            elif feature=="prefill-class-bands":
                vals.append((native.get("prefill_work") or {}).get("nemo_prefill_class_bands"))
            elif feature=="prefill-cpu-overlap":
                vals.append((native.get("prefill_work") or {}).get("nemo_prefill_overlap_layers"))
            elif feature=="prefill-waves":
                vals.append((native.get("prefill_work") or {}).get("nemo_prefill_wave_layers"))
            elif feature=="verify-rows":
                vals.append((native.get("decode_work") or {}).get("nemo_verify_grouped_layers"))
            elif feature=="lend-stage":
                vals.append((native.get("prefill_work") or {}).get("nemo_prompt_lent_bytes"))
            elif feature=="short-mtp-prefill":
                vals.append((native.get("prefill_work") or {}).get("nemo_short_mtp_grouped_layers"))
            elif feature=="short-mtp-stage":
                vals.append((native.get("prefill_work") or {}).get("nemo_short_staged_routes"))
            elif feature in mapping:
                for phase in ("prefill_work","decode_work"):
                    w=native.get(phase) or {}
                    vals.extend(w.get(k) for k in mapping[feature])
        observed=[v for v in vals if type(v) is int and v>=0]
        out[feature] = "observed" if any(v>0 for v in observed) else "not_observed" if observed else "not_measured"
    return out
