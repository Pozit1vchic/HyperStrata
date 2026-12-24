# Expert-cache host bookkeeping: optional A/B

`STRATA_POLY_FAST_CACHE_HOST=1` opts into two CPU-side changes. Unset the variable (or set `0`) and **restart** the engine to return to the original algorithms.

* **Token windows:** create the asynchronous ranker's resident snapshot in one full-writing pass instead of clearing it and conditionally writing resident slots. Prediction, in-flight handling, fallback ranking, the importance scores, and the snapshot checks are unchanged.
* **Growing the expert cache:** select only the prefix that can fit in the **actually mapped** bytes for a single slot size. Ties use value descending, expert ascending, layer ascending (same order as the old stable sort of the layer-major input). Mixed-size experts and large prefixes take the original path. This does not change the VRAM budget, placements, weights, quantization or precision. It does not increase pinned memory or add GPU allocations. It speeds up CPU administration, not the matrix multiplies or expert transfers.

## Standalone check

From the repository root:

```sh
c++ -std=c++17 -O3 engine/tests/core/expert_cache_host_test.cpp -o cache-test
./cache-test --bench
```

Measured on one Linux x86-64 cloud VM (AMD EPYC 9V74, GCC 14.2, -O3; no GPU or model), median of 9 alternating runs. Synthetic 28×512 active expert entries, 798 resident, 4 non-MoE rows:

| Per call (microseconds) | Original | Opt-in |
|---|---:|---:|
| Make a resident snapshot including layer trade numbers | 17.60 | 5.57 |
| Select 37–44 of 13,538 possible uniform slots (includes vector copy) | 1131.17 | 44.16 |

These are **not tokens/s** and exclude GPU time, host-to-device copies, and allocation/mapping. Test coverage: 33,000 bounded-prefix and fallback cases + 2,000 snapshots, covering ties, empty layers, stale reused buffers, and room below/above slot boundaries. Neither a full inference run nor a Windows/GPU benchmark is implied.

## Target check / separate experiment

Do not change two things in the same comparison. Restart between A/B; use the same release build, model, context, prompt, seed and output length. Compare fresh prefill separately from cached prompts, median decode, and the time to first generated token. Record generated IDs where available, actual resident count at load and after growth, and GPU vs CPU expert dispatch counts. The log's “async swap ranker: ... hits, ... misses” counts **rank snapshot matches**, not GPU expert hits. Do not use it to calculate the GPU hit rate.

Separate, existing option: `STRATA_NEMO_LEND=1` lets the engine reuse prompt scratch for other work between reads in eligible configurations (including VRAM pool, VMM and MMQ, single-card, no draft, no fixed batch and qualifying row/window sizes). The 1,664 MiB prompt staging setting is not a promise of 1,664 MiB extra resident cache. Compare this option independently, include repeated prompt/decode transitions, check CPU/GPU route counts, VRAM reserve and Windows paging. Restoring experts costs bandwidth; shorter conversations need not benefit. Do not combine with MTP as evidence of a lending benefit. No accuracy, speedup or 200 tok/s claim is made for this configuration without a target run.

### Optional fix for short Nemo reads

A second, independent opt-in, `STRATA_NEMO_LEND_SHORT=1`, requires the existing `STRATA_NEMO_LEND=1` path to be active. It avoids reserving the **large expert upload ring for an actual 32–63 row call** just because the generic capacity calculation rounded the request up to 256 rows. It leaves an already larger, live map alone and does not change call sizes or placement scores. For long reads, grouped reads that request the full capacity, a draft model, or a single permanent scratch layout, this optimization does not apply. If the work never takes this short path it will have no benefit.

* On CUDA the general stage threshold is 32 rows; the Nemo stream consumes the ring only at 64 or more. At 768×4096, two ungated MXFP4 matrices, 17 bytes per 32 weights, each ring slot is 3.1875 MiB. The 1,664 MiB setting is capped at 512 slots: **1,632 MiB** of ring payload. This is not a prediction of resident gains, free system RAM, VRAM used by the rest of the prompt map, or speed.
* With LEND off the ring is allocated independently. With LEND active and two layouts, it is included in `prompt_map_` for the wide batch and is absent from the small decode scratch. `stage_cut_` tracks the **separate generic staging buffer**, not an accounting line for this ring. At prompt entry, spare pool pages are used first; remaining demand may shrink the arena (`prompt_cut_`). At prompt exit pages are unmapped and refill is bounded by the previous loan and current OS/pool headroom. New slots can be published asynchronously. There need not be a one-to-one gain of 512 live slots. No return at the end of a read can be inferred from the old logs, which did not enable Nemo lending.
* The archived log shows about 42.5 GiB of pinned host expert memory in one run. This is not 42.5 GiB of free RAM and not proof of paging: Windows, the model's other pages, staging, drivers and applications consume RAM and commit too. `build_mirror` checks available RAM and headroom (normal base 4 GiB, fast-prefill base 2 GiB, or a larger configured minimum); it first drops optional extra copies if these do not fit. Do not lower headroom, disable the pagefile, force a mirror or increase pinning to run this experiment. Keep baseline/candidate identical and record Windows Available MBytes, Committed Bytes and Pages Input/sec, preferably with disk reads and working-set telemetry for the engine.
* For **diagnostics only** add `STRATA_NEMO_LEND_TRACE=1` to an eligible LEND build. `Nemo loan take` reports requested rows, capacity, mapped bytes, cut and resident slots; `Nemo loan give` reports the unmap and arena change, without waiting for pending GPU uploads. These are map sizes/counts, not an expert hit rate. Trace output is not part of fair timed runs.

Use separate restarts and copies of the same starting expert profile (the engine writes its profile). Sequence: **A** LEND unset; **B** LEND=1, SHORT unset; **C** LEND=1, SHORT=1. All three are no-draft single-stream runs with identical stage size, batch/threads, VRAM reserve and model. Keep the independent FAST_CACHE_HOST setting identical. Use the same fixed input and both a fresh long prompt and a 32–63-**new**-token continuation, plus a >=64-row control. Verify what the engine actually requested: marks or grouped reads can request the full width even when a smaller suffix was provided. Compare token IDs, TTFT, decode time, actual mapped sizes and paging; reject on mismatches, OOM or regression. For **decode** route fraction sum `gpu_experts` and `cpu_experts` only from `decode_window` trace events; the request total also counts temporarily streamed prefill routes. The optional profile/ranking optimization and short-read change were tested on the host, not with real device weights. No new cache policy or lower reserve is enabled by default.
