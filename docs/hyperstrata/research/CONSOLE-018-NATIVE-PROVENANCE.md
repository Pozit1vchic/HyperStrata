# HyperStrata 0.1.8: Console server, native provenance and real inputs

## Real report analysis (read-only)

Input 1: `hyper-matrix-20261224-195911(1).json`, 72 completed rows (36 A + 36 B1). Median fresh prefill and committed-after-prefill decode:

| case | A | B1 | interpretation |
|---|---:|---:|---|
| PP512 | 1069.3 | 1064.2 | fresh prefill tokens/s |
| PP2048 | 1945.7 | 1965.1 | fresh prefill tokens/s |
| PP8192 | 2376.4 | 2451.0 | fresh prefill tokens/s |
| PP32768 | 2123.2 | 2129.6 | fresh prefill tokens/s |
| TG256 | 62.8 | 79.6 | post-prefill committed tokens/s |
| TG1024 | 78.1 | 78.6 | post-prefill committed tokens/s |
| TG2048 | 83.0 | 80.7 | post-prefill committed tokens/s |

The candidate did **not** pass native screening: unmatched output IDs/fresh/reuse/budgets in six case classes, TG2048 regression above 2%, and the requested residual-stage-loan activity is **not measured**. Exact equality of the separate probability probe does not repair the failing matrix pairs. None of the 36 B1 rows has the newly introduced native `hp_pre_nemo_residual_stage_loan_bytes` field, although the 0.1.7 source emitted it even at zero on eligible serial requests. Other newly introduced fields are also absent. This is strong evidence for stale native code or a different producer, not proof that the loan was inactive; the old report cannot establish which binary schema emitted the row.

Input 2: `hyper-matrix-20261224-201212(1).json`, 36 A rows, **zero B1 rows or successful B1 loads**. The first B1 run failed as `RuntimeError` without phase, exit code or cause. No HSD8 speed can be calculated. Original control uses the generated no-pool profile; 0.1.8's native work retains the original pooled or conventional policy, subject to actual native capability negotiation. Telemeter actual offers/kept/accepted rows, never requested width.

The target 400 committed decode and 10,000 fresh prefill is still **not proven**. Those values must hold on the user's actual native RTX hardware under the existing complete matched quality/performance gates, not on a dashboard or a successful compilation.

## Native measurement corrections

- The exact selected candidate exe is preflighted with a no-model build identity command, under the same exclusive launch lease. The installed build receipt is verified when present; the native product release, ABI 18, PERF schema 108, and source manifest binding must match. The legacy upstream A is intentionally exempt (same-binary A is not). SHA-256 binds both actual executable and recorded arm; re-check at the end. On a failed build-identity probe, create an incomplete diagnostic report and refuse model startup.
- Check candidate's **live INFO** independently of the filename/manifest; parse product string and numeric ABI/schema. Check current unconditional **DONE** counters in serial prefill plus valid decode phases; missing fields are an error, zeros remain valid measurements. HSD tape allocations/capacity are not activation. Width8 needs actual width8 verified/kept/offered rows. Fallback to width4/2/scalar is not a successful width8 trial.
- Preserve the original pool/no-pool policy. Matched A and B alternatives must use the same policy; the candidate does not silently remove `--vram-pool`, compress KV precision or change context. All original shape/model invariants and exact ID and probability gates remain.
- Native failure reports retain the exact phase, exception class, process return code/OS errno where known and at most five **curated classifications** from real native output (HSD8 admission/geometry/memory, CUDA failures, native protocol, model read, timeout). Do not serialize arbitrary stderr or local file paths, or present a guessed cause. If no recognized diagnostic is present, the cause remains unclassified. Preserve incomplete A/B results and prevent qualification.
- Add feature evidence and HTTP/native counter parsing for `prefill-gdp-gateprep` (fresh ≥512, at least one actual call/64 rows), `prefill-basin-qpack` (fresh ≥8192, actual calls and avoided conversion bytes), and `hsd-tape` (explicit HSD8, actual captured layer rows and allocated tape bytes; negotiated dense class 2/4/8 is prerequisite, replay coverage separately counted). Guard all with corresponding exact outputs and complete throughput qualification. Startup coalescing is custom-only/unscored: startup I/O receipts do not prove sustained decode/prefill throughput.
- Loan attempts/admissions/refusal reasons, requested bytes, physical slots/stride are diagnostic counters. A loan is not credited from an attempt/admission; only completed resident read rows/bytes satisfy activity.

## Real, local Console integration

The static Svelte/Vite application has a single native server origin; no additional Node server or external CDN at runtime. `/` and `/console` serve the packaged production assets. `/console-assets/*` only serves bounded, allowlisted file types under the resolved package root; no traversal or arbitrary source/config access. The console is off if `console_enabled=false` (managed CLI `--no-console`). Missing production assets produce a clear 503 instead of the legacy frontend masquerading as the new Console.

GET:
- `/console/api/v1/snapshot`: bounded fixed-shape state, 12 current-engine-generation request summaries, last measured rates or real live native progress, cumulative service counts, true engine queue-to-first-native-token TTFT; explicitly excludes network-client TTFT. Separate live-only rate fields avoid plotting stale historical rates as live. The actual existing telemetry sampler supplies GPU/CPU/RAM/disk/PCIe readings; samples older than 5 seconds are marked stale and volatile values withheld. Queue status and uptime remain service facts. Config-declared or filename-declared quantization is labeled, not represented as a proven per-tensor quantizer. Full request-level native counters remain available in the existing authenticated telemetry routes.
- `/console/api/v1/models`: current local registry's labeled IDs and safe metadata, no file paths or raw registry exceptions. Existing appropriately authorized load/unload routes remain. Model addition/deletion through an arbitrary local filesystem API is **not** present.
- `/console/api/v1/logs`: bounded service request transitions and recognized native error classifications from at most 64 KiB of the current native log. Never prompts, generated chats, secrets, arbitrary stderr, or path names. Native lines without timestamps remain undated.

Each Console route checks loopback socket peer, exact actual-port loopback Host, same-origin browser metadata, and the appropriate existing key for data. Static assets contain no key. Foreign origins, proxy headers and public hostnames do not broaden Console access. CSP permits only packaged scripts and fonts, self connections and local/data images/media, no frames/objects; inline styles are permitted for dynamic charts and math. Existing API semantics remain: global parser enforces configured Host allowlist for no-key requests (loopback by default); keyed external API mode intentionally uses configured authentication/CORS. A telemetry-only key does not advertise control access in the Console. No API key configuration is equivalent to intentional unauthenticated local API mode, not a read-only security boundary.

Confirmed server capabilities are advertised rather than invented:
- Chat, native image input through the configured real vision reader, existing model controls and existing authenticated OpenAI/Anthropic interfaces.
- Studio image generation only if the existing image service is configured. No claim that a compatible MiniMax H3 or other video/audio/3D backend exists.
- Persistent managed config editing is disabled because changes to a temporary staged config are not durable.
- KV cache usage and individual inter-token latency not available from current live request telemetry: null rather than theoretical allocation or inverse TPS. No new custom endpoint silently launches a workload, benchmark, scanner, model, or downloader. Benchmark reports are imported locally; actual benchmarks remain user-run CLI operations.

No inference, benchmark, native build-ID process, GPU probe, or Windows-machine action was executed during this work. Static Python compilation only.
