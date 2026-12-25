"""Bounded same-machine Console snapshots; no inference, prompt contents or fabricated telemetry.

The API handler checks the peer, Host, Origin and appropriate key before calling
these functions. The existing native sampler remains the only hardware reader.
"""
from __future__ import annotations

import ipaddress
import json
import math
import os
from pathlib import Path
import re
import stat
import time

DIST = Path(__file__).resolve().parent / "console-dist"
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
       "font-src 'self'; img-src 'self' data: blob:; media-src 'self' data: blob:; "
       "connect-src 'self'; object-src 'none'; frame-src 'none'; frame-ancestors 'none'; "
       "base-uri 'none'; form-action 'self'")
RESPONSE_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                    "Cross-Origin-Resource-Policy": "same-origin", "Referrer-Policy": "no-referrer"}
MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml",
        ".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp",
        ".ico": "image/x-icon", ".woff2": "font/woff2", ".woff": "font/woff", ".ttf": "font/ttf",
        ".json": "application/json"}

def local_request(handler):
    """Trust neither proxy headers nor a public Host pointing at 127.0.0.1."""
    try:
        addr = ipaddress.ip_address(handler.client_address[0])
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
            addr = addr.ipv4_mapped
        if not addr.is_loopback:
            return False
    except (ValueError, TypeError, IndexError):
        return False
    port = handler.server.server_address[1]
    hosts = {"localhost", "127.0.0.1", "[::1]"}
    host_headers = handler.headers.get_all("Host") or []
    if len(host_headers) != 1:
        return False
    host = host_headers[0].lower()
    allowed = {f"{name}:{port}" for name in hosts}
    if port == 80:
        allowed |= hosts
    if host not in allowed:
        return False
    origins = handler.headers.get_all("Origin") or []
    if origins and origins != [f"http://{host}"]:
        return False
    return handler.headers.get("Sec-Fetch-Site") in (None, "same-origin", "none")

def local_navigation(handler):
    """Only public document navigation between our two loopback origins (different ports).
    A top-level navigation sends Sec-Fetch-Site: same-site. It grants no API/auth/data access.
    Do not use for snapshots, changes, assets, aliases to data, or cross-site iframes.
    """
    if handler.headers.get('Sec-Fetch-Site')!='same-site' or handler.headers.get('Sec-Fetch-Mode')!='navigate' or handler.headers.get('Sec-Fetch-Dest')!='document':
        return False
    try:
        hosts=handler.headers.get_all("Host") or []
        port=handler.server.server_address[1]
        ok_host=len(hosts)==1 and hosts[0].lower() in {f'127.0.0.1:{port}',f'localhost:{port}',f'[::1]:{port}'}
        return ok_host and ipaddress.ip_address(handler.client_address[0]).is_loopback and not handler.headers.get('Origin')
    except (ValueError,TypeError,IndexError):return False

def console_path(path):
    return not path or path == "/console" or path.startswith(("/console/", "/console-assets/")) or path == "/console-assets"

def static_asset(path):
    if path in ("", "/console"):
        rel = "index.html"
    elif path.startswith("/console-assets/"):
        rel = path[len("/console-assets/"):]
        if not re.fullmatch(r"[a-zA-Z0-9._/-]{1,240}", rel) or any(t in ("", ".", "..") or t.startswith(".") for t in rel.split("/")):
            return None
        if Path(rel).suffix not in MIME or Path(rel).suffix == ".html":
            return None
    else:
        return None
    try:
        root = DIST.resolve(strict=True)
        p = (root / rel).resolve(strict=True)
        if not p.is_relative_to(root) or not p.is_file() or p.stat().st_size > 32*1024*1024:
            return None
        body = p.read_bytes()
        if len(body) > 32*1024*1024:
            return None
        return MIME[p.suffix], body
    except (OSError, ValueError):
        return None

def number(v):
    if type(v) is int:
        return v if abs(v) < 1<<63 else None
    return v if type(v) is float and math.isfinite(v) else None

def label(v):
    return "".join(c for c in v[:256] if c.isprintable()) if isinstance(v, str) else None

def fields(obj, keys, strings=()):
    if not isinstance(obj, dict):
        obj = {}
    return {k: (label(obj.get(k)) if k in strings else number(obj.get(k))) for k in keys}

def scalar_fields(obj, keys):
    if not isinstance(obj, dict):
        obj = {}
    return {k: v if type(v := obj.get(k)) is bool else label(v) if isinstance(v,str) else number(v)
            for k in keys}

def config_meta(svc):
    # Only relevant scalars, cached by the active config's version on disk.
    p = getattr(svc, "config_path", None)
    if not p:
        return {}
    try:
        f = Path(p)
        version = f.stat()
        key = (str(f), version.st_mtime_ns, version.st_size)
        cached = getattr(svc, "_console_config_meta", None)
        if cached and cached[0] == key:
            return cached[1]
        if version.st_size > 1024*1024:
            return {}
        with f.open("rb") as stream:
            raw = stream.read(1024*1024+1)
        if len(raw) > 1024*1024:
            return {}
        c = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(c, dict):
            return {}
        data = scalar_fields(c, ("arch","backend","quantization","drafting","basinkv","parallel","mtp","threads"))
        # Effective process command, not the process environment or model path.
        spawn = getattr(svc.engine, "spawn", None)
        args = spawn[1] if spawn and len(spawn)>1 and isinstance(spawn[1],(list,tuple)) else []
        for flag, key in (("--threads","threads"),("--prompt-batch","prompt_batch"),("--vram-reserve","reserve_mib")):
            try:
                raw = str(args[args.index(flag)+1])
                data[key] = int(raw) if raw.isdigit() and len(raw)<11 else None
            except (ValueError, IndexError):
                data[key] = None
        quant_source = "configured" if data.get("quantization") else None
        if not quant_source:
            model_filename = next((Path(str(a)).name for a in args if str(a).lower().endswith(".gguf")), None)
            if model_filename:
                # Model label only, not a reconstruction of actual per-tensor types.
                match = re.search(r"(?:NVFP4|MXFP4(?:_MOE)?|(?:UD-)?I?Q\d[A-Z0-9_]*|BF16|F16)(?=[.-]|$)", model_filename, re.I)
                if match:
                    data["quantization"] = match.group(0)
                    quant_source = "model_filename_label"
        data["quantization_source"] = quant_source
        data["no_draft_requested"] = "--no-draft" in args if args else None
        data["vram_pool_requested"] = "--vram-pool" in args if args else None
        data["graphs_requested"] = "--no-graphs" not in args if args else None
        svc._console_config_meta = ((str(f), version.st_mtime_ns, version.st_size),data)
        return data
    except (OSError, ValueError, TypeError, UnicodeError):
        return {}

def hardware_view(svc):
    sampled_at = None
    tel = getattr(svc, "telemetry", None)
    if tel is not None:
        # The sampler replaces its dictionaries. No driver calls or history copy.
        with tel.lock:
            now, meta = dict(tel.now), dict(tel.static)
            sampled_at = number(getattr(tel,"last_sample_at",None))
        if sampled_at is None or time.time()-sampled_at > 5:
            now = {}
    else:
        now = meta = {}
    gpu_keys = ("index","mem_used","mem_total","mem_alloc","util","temp","power","power_limit","pcie_gen","pcie_width",
                "pcie_gen_max","pcie_width_max","pcie_rx_mb","pcie_tx_mb","sm_clock_mhz","mem_clock_mhz","name")
    gpus = [fields(g,gpu_keys,("name",)) for g in now.get("gpus",[])[:32] if isinstance(g,dict)] if isinstance(now.get("gpus"),list) else []
    if not gpus and meta.get("gpu_name") and meta.get("gpu_count")==1:
        gpu = {k: now.get("gpu_"+k) for k in gpu_keys}
        gpu["name"] = meta["gpu_name"]
        gpu["index"] = getattr(svc, "gpu_index", None)
        if gpu["mem_total"] is None and type(meta.get("gpu_vram_total_mib")) is int:
            gpu["mem_total"] = meta["gpu_vram_total_mib"] * (1<<20)
        gpus = [fields(gpu,gpu_keys,("name",))]
    return {"sampled_at":sampled_at,"stale":sampled_at is None or time.time()-sampled_at>5,
            "cpu_name": label(meta.get("cpu_name")), "cpu_cores": number(meta.get("cores")),
            "cpu_threads": number(meta.get("threads")), "cpu_percent": number(now.get("cpu")),
            "ram_used_bytes": number(now.get("ram_used")), "ram_total_bytes": number(now.get("ram_total")),
            "swap_used_bytes": number(now.get("swap_used")), "swap_total_bytes": number(now.get("swap_total")),
            "disk_read_mb_s": number(now.get("disk_read_mb")), "disk_write_mb_s": number(now.get("disk_write_mb")),
            "gpus": gpus}

REQ_FIELDS = ("id","time","duration_s","finish","prompt_tokens","prompt_total","prompt_read","reused","output_tokens",
              "engine_generated","prompt_ms","decode_ms","decode_tok_s","first_engine_token_s","hit_rate","pcie_share",
              "drafts_offered","drafts_accepted")
def request_view(r):
    row = fields(r,REQ_FIELDS,("id","finish"))
    pp, rows = row["prompt_ms"], row["prompt_read"]
    row["prefill_tps"] = number(1000*rows/pp) if rows is not None and rows>0 and pp is not None and pp>0 else None
    # Native decode excludes the first token. Never inflate this by one.
    dm, gen = row["decode_ms"], row["engine_generated"]
    row["decode_tps"] = number(1000*(gen-1)/dm) if gen is not None and gen>=2 and dm is not None and dm>0 else None
    row["ttft_ms"] = number(1000*row["first_engine_token_s"]) if row["first_engine_token_s"] is not None else None
    perf = r.get("perf400") or {}
    row["rate_scope"] = "legacy native timing"
    if perf.get("scope")=="single_native_gen":
        row["rate_scope"] = "single native GEN"
        row["prefill_tps"] = number(perf.get("native_fresh_rows_per_s"))
        gen, dm = number(perf.get("native_generated_tokens")), number(perf.get("native_decode_ms"))
        row["decode_tps"] = number(1000*(gen-1)/dm) if gen is not None and gen>=2 and dm is not None and dm>0 else None
    elif perf.get("scope")=="unavailable_multi_leg":
        row["rate_scope"] = "multi-leg, no attributed overall native rate"
        row["prefill_tps"] = row["decode_tps"] = None
    return row

def snapshot(svc, control_allowed=True):
    now = time.time()
    with svc.status_lock:
        s = dict(svc.status)
        if svc.live_reqs:
            s.update(dict(next(reversed(svc.live_reqs.values()))[0]))
            s["queued"] = svc.status.get("queued",0)
        history = list(svc.history)[-12:]
        events = [scalar_fields(e,("seq","at","request_id","event","outcome")) for e in list(svc.terminal_events)[-32:]]
        totals = dict(svc.totals)
        active = len(svc.live_reqs) or int(bool(s.get("busy")))
    engine = svc.engine
    info = dict(getattr(engine, "info",{}) or {})
    gen = getattr(engine,"gen",None)
    current = [r for r in history if r.get("gen")==gen and r.get("perf400_model",svc.model)==svc.model]
    recent = [request_view(r) for r in reversed(current)]
    live = svc._live_state(s, now)
    last = recent[0] if recent else {}
    state = live["state"]
    cfg = config_meta(svc)
    decode = number(live.get("tok_s")) if state=="generating" else last.get("decode_tps")
    prefill = number(live.get("prefill_tok_s_mean")) if state=="reading" else last.get("prefill_tps")
    prompt, generated = number(live.get("prompt_tokens")), number(live.get("generated"))
    status = {"model":label(svc.model), "loaded":bool(svc.loaded()), "backend":label(getattr(svc,"backend",None)) or cfg.get("backend"),
              "architecture":label(getattr(svc,"model_arch",None)) or cfg.get("arch"), "quantization":cfg.get("quantization"),
              "quantization_source":cfg.get("quantization_source"),
              "engine_version":label(info.get("version")), "product_version":label(info.get("hyper_product_version")),
              "uptime_s":max(0,now-svc.started_at), "context":number(svc.reported_ctx()), "active":active,
              "queued":number(live.get("queued")), "state":state}
    phase=live.get("phase")
    if phase in ("thinking","answering","reading","generating","loading"):status["phase"]=phase
    else:status["phase"]=None
    status["strategy"]=label(getattr(svc,"console_launch_strategy",None))
    metrics = {"decode_tps":decode,"prefill_tps":prefill, "ttft_ms":last.get("ttft_ms"),
               "ttft_scope":"engine queue to first native token; last completed request",
               "rate_scope":"live native progress or latest completed request, not a qualification",
               "live_decode_tps":number(live.get("tok_s")) if state=="generating" else None,
               "live_prefill_tps":number(live.get("prefill_tok_s_mean")) if state=="reading" else None,
               "inter_token_ms":None,"total_prompt_tokens":number(totals.get("prompt_tokens")),
               "total_output_tokens":number(totals.get("output_tokens")),"total_requests":number(totals.get("requests")),
               "active_context_tokens":prompt+generated if prompt is not None and generated is not None else None,
               "kv_cache_tokens":None,"expert_slots":number(info.get("expert_slots")),"total_experts":number(info.get("experts")),
               "expert_cache_mib":number(info.get("expert_cache_mib")),"last_request":last or None,"recent":recent,
               "goal_evidence":None}
    vision = scalar_fields(svc.vision_status(),("available","implementation","state","active_device","requested_device",
                                              "cpu_fallback_active","backend_reported","elastic","max_image_tokens","cached_images"))
    # Frontend choices must match the loaded template AND actual family parser.
    # An accepted alias is not a distinct level (Mistral medium == high, off == low).
    effort_info = svc.reasoning_effort_info()
    effort_levels = list(effort_info.get("supported_efforts") or [])
    if svc.call_format == "mistral" or svc.qwen4:
        effort_levels = [v for v in effort_levels if v != "medium"]
    source = getattr(svc.template, "source", "") or ""
    if not any(k in source for k in ("reasoning_effort", "enable_thinking", "emit_effort")):
        effort_levels = []
    can_budget = bool(effort_levels and (svc.qwen4 or svc.hy4 or svc.call_format in ("function","mistral","inkling")))
    caps = {"chat":bool(control_allowed),"vision":bool(svc.has_vision()),"image":bool(control_allowed and getattr(svc,"images",None) is not None),"video":False,
            "audio":False,"speech":False,"model_3d":False,"documents":False,
            "reasoning_efforts":effort_levels, "reasoning_default":effort_info.get("default_effort"),
            "reasoning_budget":can_budget, "reasoning_unlimited":can_budget,
            "chat_text_files":True, "mtp":bool(svc.has_mtp),
            "model_control":bool(control_allowed and hasattr(engine,"restart") and hasattr(engine,"unload")),
            "model_add":False,"model_remove":False,
            "config_edit":bool(control_allowed and svc.config_path and getattr(svc,"launch_attestation",None) is None),
            "control_allowed":bool(control_allowed),
            "api_key_required":bool(svc.api_key),"telemetry_key_required":bool(svc.telemetry_key),"vision_reader":vision,
            "sampling":{k:True for k in ("temperature","top_p","top_k","min_p","seed","max_tokens","presence_penalty","frequency_penalty",
                                         "repetition_penalty","penalty_last_n")}}
    native = scalar_fields(info,("pool_workers","batch_slots","reserve_mib","expert_slots","experts","expert_cache_mib","hyper_perf_schema"))
    return {"schema":"hyperstrata.console.snapshot.v1","sampled_at":now,"status":status,"metrics":metrics,
            "hardware":hardware_view(svc),"capabilities":caps,"models":None,"engine":{"configured":cfg,"native":native},
            "events":events}

def models(svc):
    rows = []
    for model in svc.models()[:256]:
        row = scalar_fields(model,("id","display_name","backend","quantization","params_total","params_active",
                                   "context","multimodal","mtp","status","current","ram_gb"))
        row["vram_gb"] = fields(model.get("vram_gb"),("least","all"))
        rows.append(row)
    return {"schema":"hyperstrata.console.models.v1","models":rows,"current":label(svc.model)}

# Curated actual native diagnostic classes. Deliberately never put raw stderr,
# path names, user prompt fragments, tokens or exception messages on the internet.
_NATIVE_PATTERNS = (
    (re.compile(r"\b(?:CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation|CUDA out of memory)\b",re.I),"native","CUDA memory allocation failed"),
    (re.compile(r"\b(?:cudaErrorIllegalAddress|CUDA_ERROR_ILLEGAL_ADDRESS)\b",re.I),"native","CUDA reported illegal address"),
    (re.compile(r"\b(?:cudaErrorLaunchFailure|CUDA_ERROR_LAUNCH_FAILED)\b",re.I),"native","CUDA reported kernel launch failure"),
    (re.compile(r"\b(?:cudaErrorNoKernelImageForDevice|CUDA_ERROR_NO_BINARY_FOR_GPU)\b",re.I),"native","CUDA kernel image unavailable on device"),
    (re.compile(r"\bHSD8\b.*(?:requires|cannot|failed|unsupported)",re.I),"native","HSD8 admission or initialization failed (see local engine log)"),
)
def native_log_kind(line):
    for pattern, category, message in _NATIVE_PATTERNS:
        if pattern.search(line[:4096]):
            return category, message
    return None

def logs(svc):
    with svc.status_lock:
        events = [{"seq":"request-"+str(e["seq"]),"time":number(e.get("at")),"category":"request",
                   "message":" ".join(filter(None,(label(e.get("event")),label(e.get("outcome")))))}
                  for e in list(svc.terminal_events)[-128:]]
    tail_truncated = False
    p = getattr(svc.engine,"log_path",None)
    try:
        if p and stat.S_ISREG(Path(p).stat().st_mode):
            with Path(p).open("rb") as f:
                st = os.fstat(f.fileno())
                if stat.S_ISREG(st.st_mode):
                    start = min(st.st_size,max(0,int(getattr(svc.engine,"log_start",0) or 0)))
                    offset = max(start,st.st_size-65536)
                    tail_truncated = offset>start
                    f.seek(offset)
                    if tail_truncated:
                        f.readline(65536)
                    offset = f.tell()
                    for raw in f.read(max(0,st.st_size-offset)).splitlines(keepends=True):
                        result = native_log_kind(raw.decode("utf-8","replace"))
                        if result:
                            category, message = result
                            events.append({"seq":f"native-{offset}","time":None,"category":category,"message":message})
                        offset += len(raw)
    except (OSError, ValueError, TypeError):
        pass
    return {"schema":"hyperstrata.console.logs.v1","events":events[-128:],
            "truncated":tail_truncated or len(events)>128,
            "source":"bounded request transitions and recognized native error classes; arbitrary stderr omitted"}

# Saved presets are managed by the same per-user store as the CLI. Keep
# absolute paths out of the web API. Never accept executable or path inputs.
def preset_origin(svc):
    if not getattr(svc, "launch_attestation", None) or os.environ.get("HYPERSTRATA_ORIGIN_ID") != svc.model:
        return None
    for kind in ("config", "model"):
        p = os.environ.get("HYPERSTRATA_ORIGIN_" + kind.upper())
        if p and Path(p).is_absolute() and Path(p).is_file():
            return {kind: p}
    return None

def presets(svc):
    from hyper_cli_state import state_path, profile_list, profile_default
    state = state_path()
    return {"schema": "hyperstrata.console.presets.v1", "default": profile_default(state),
            "can_save": preset_origin(svc) is not None, "model": label(svc.model),
            "presets": [scalar_fields(row, ("name", "tune_profile", "context"))
                        for row in profile_list(state)[:256]]}

def write_preset(svc, req):
    from hyper_cli_state import state_path, profile_save, profile_default
    if not isinstance(req, dict) or not isinstance(req.get("name"), str):
        raise ValueError("Invalid preset request.")
    name = req["name"]
    # Also validated by the CLI store. Never use as a path or process argument here.
    if not re.fullmatch(r"[\w-]{1,48}", name):
        raise ValueError("Use 1..48 letters, digits, hyphens or underscores.")
    op = req.get("action")
    state = state_path()
    if op == "select" and set(req) == {"action", "name"}:
        profile_default(state, name)
    elif op == "save" and set(req) == {"action", "name", "tune_profile", "model"}:
        src = preset_origin(svc)
        if not src or req["model"] != svc.model:
            raise ValueError("The launch model changed or has no persistent source. Reopen Models.")
        mode = req["tune_profile"]
        if mode not in ("auto","balanced","quality","performance","low-memory","custom"):
            raise ValueError("Unknown tuning profile.")
        profile_save(state, name, tune_profile=mode, **src)
    else:
        raise ValueError("Unsupported preset operation.")
    return presets(svc)
