# NemoChonk: grouped prefill and CPU/GPU handoff

Both switches are off by default. They are separate experiments. They do not change the
single-token decoder, draft verification, a single expert's matmul, routing scores, route
assignment, chunk ordering or reduction order. They do **not** make grouped and single-row
arithmetic equivalent and do not replace exact long-context attention with approximate attention.

| Restart the engine with | What changes |
|---|---|
| `STRATA_NEMO_PREFILL_D2H_V2=1` | Read latent rows back only when the planner actually assigned CPU experts. In mixed layers, queue the D2H before building GPU descriptors, then wait for the transfer event immediately before the CPU reads the pinned buffer instead of synchronizing the main stream before planning. |
| `STRATA_NEMO_PREFILL_ROUTER_AHEAD=1` | The router reads the pre-mixer shortcut, not the mixer result. Issue its **same** projection and D2H earlier; while the CPU reads and routes the completed logits, the main GPU stream can proceed with the mixer's and shared expert's queued work. |

Set either switch to exactly `1`. Both require NVIDIA CUDA, grouped pipelining
(`STRATA_NEMO_PIPE_ROWS>0`), at least 64 rows, and non-draft execution. The early router additionally
requires a plain F32 router with scale 1, batch mode off (`opt.batch==0`, **not** prompt batch), no
graph recording and enough pinned rows. Otherwise execution falls back. No staged weight buffer is added.
One small CUDA event per eligible engine is used for host readiness; the stage-copy stream uses its own
event. A router fence retires all prior-layer descriptor and weight-slot readers.

At 2048 rows and latent width 768, an all-GPU layer avoids exactly **6 MiB** of latent D2H.
A mixed layer still transfers **all 6 MiB**; the difference is where the host waits. The separate
router/logit transfer still happens. Actual overall speed depends on CPU assignments, stream stalls,
DMA and context length. Reductions in bytes are not throughput measurements.

## Run the standalone handoff tests

From the repository root, GNU C++:
```sh
g++ -std=c++17 -O2 engine/tests/prefill/nemo_prompt_handoff_test.cpp -o handoff-test
./handoff-test
```
In an x64 Visual Studio Developer Command Prompt (CUDA Runtime variant):
```bat
cl /nologo /EHsc /std:c++17 /O2 /DNEMO_HANDOFF_CUDA_TEST=1 /I"%CUDA_PATH%\include" engine\tests\prefill\nemo_prompt_handoff_test.cpp /Fe:handoff-cuda.exe /link /LIBPATH:"%CUDA_PATH%\lib\x64" cudart.lib
handoff-cuda.exe
```
The CPU test checks the production scheduling decisions and uses simulated in-order work with
deliberately stale buffers. It exercises 1536 eligibility combinations, eight paired router/input
schedules and 140 six-layer byte/order tests. The optional CUDA runtime smoke uses actual pinned
allocations, two nonblocking streams and re-recorded events, but not a GGUF. Exit 77 means
there is no usable GPU/driver; this is **not** device-validation success.

## Compare the full model

1. Keep the same weights, quantization, BasinKV parameters, resident/staging budgets, 2048-row
   prompt batch, thread settings, deterministic generation options and binary on both sides.
2. Restart between runs. Use four conditions: both flags unset; D2H only; router-ahead only;
   both on. Repeat the baseline first to establish its own repeatability. Do not mix in MTP,
   different prompts, memory-pressure changes or different cache reuse.
3. Compare fresh cold prompts (e.g. 2k, 32k and, if desired, 128k); record **read/prefill tok/s**
   separately from TTFT and generated tok/s. Compare greedy token IDs/logits if the harness
   provides them. Do not enable a condition with changed model outputs. Compare at the same
   chunk size and context, not against one-token prefill.
4. For diagnosis only, set `STRATA_NEMO_ROUTES=1`. With D2H V2 it prints
   `nemo prompt d2h il=... n=... bytes=... event=...` for each eligible layer. This counts only the
   latent-input D2H. With the router switch set, `nemo prompt router ... ahead=1` confirms actual activation
   (0 means fallback in this batch). With `STRATA_NEMO_PROFILE=1`, `gdp_recur` is separate from `gdp_wo`.
   BasinKV `basin_append` is distinct from projections. `basin_materialize` and
   `basin_piece_attn` are subphases **inside** `attn_core` beyond the resident window; do not sum
   them twice or compare profile-mode timings to ordinary throughput. Disable diagnostics for timing.
5. Rollback: unset both switches and restart. Without a physical GPU/weights, the host test,
   object build, static schedule analysis and synthetic CUDA smoke do not establish end-to-end speed.
