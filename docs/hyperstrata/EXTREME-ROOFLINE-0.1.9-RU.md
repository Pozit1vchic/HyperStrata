# 0.1.9 — Extreme Performance: реальные данные и условные физические бюджеты

Входные четыре пользовательские матрицы; не запускались новые тесты. Последняя 0.1.8 не измерена, наблюдение владельца 95–100/2500 остаётся отдельным от длинных synthetic medians ниже.

## Сопоставимые данные (каждый отчёт отдельно)

| Отчёт | rows A/B | Полные matched output IDs | PP2048 A→B | PP8192 A→B | PP32768 A→B | TG1024 A→B | TG2048 A→B |
|---|---|---|---|---|---|---|---|
| hyper-matrix-20261223-214548.json | 24/24 | 21/24 | 1743.9→1926.4 | N/A→N/A | N/A→N/A | N/A→N/A | N/A→N/A |
| hyper-matrix-20261224-191115.json | 36/36 | 27/36 | 1920.3→1964.3 | 2321.9→2470.8 | 2166.2→2170.8 | 79.6→81.6 | 65.7→78.6 |
| hyper-matrix-20261224-195911(1).json | 36/36 | 27/36 | 1945.7→1965.1 | 2376.4→2451.0 | 2123.2→2129.6 | 78.1→78.6 | 83.0→80.7 |
| hyper-matrix-20261224-201212(1).json | 36/0 | 0/0 | 1983.5→N/A | 2445.7→N/A | 2258.5→N/A | 78.9→N/A | 80.7→N/A |

Hashes input (exclusive whole file):
- hyper-matrix-20261223-214548.json: `e2a273dc53f0351ddef11c815df4cfd21166adc655bd9df8cf14600556828c20`
- hyper-matrix-20261224-191115.json: `a6b3f33642d249c7e7fbfa3c7beb18974693a64b64bf115efde69f30cff1edc5`
- hyper-matrix-20261224-195911(1).json: `98d138e68cc912ee82ec8ffbc6f7b0d7fad4082c6010a68b64d6adca12670157`
- hyper-matrix-20261224-201212(1).json: `d7d90a92be0541e5d4f7db92cb81296b67bc8b7a22f6fbfe4edf858ec4b4a49d`

A/B work/placement need matching fresh/reuse, seed, full budget, output ID and actual native schema. Values above descriptive, not promotion. 201212 HSD candidate failed before B rows; no exact failure text. 195911 missing 0.1.7 native counters entirely, so new 0.1.8/0.1.9 functionality has **not** been measured.

## Roofline: RTX 5070 / DDR5-6000 / native Nemo geometry

- 400 committed tok/s = 2.5ms per emitted token. 10000 fresh tokens/s = 0.1ms per input; 8192 inputs need 0.8192s, 32768 need 3.2768s. Last observed long prompt medians ~2451/2130 (3.34/15.39s); required 4.08×/4.70×.
- NVIDIA publishes **672 GB/s** GDDR7 theoretical bandwidth for RTX 5070 12GB ([official announcement](https://www.nvidia.com/en-gb/geforce/news/rtx-50-series-graphics-cards-gpu-laptop-announcements/)). Max negotiated PCIe 5.0 x16 observed in report, ideal directional ~63.0 GB/s (32GT/s ×16 ×128/130÷8, not measured payload bandwidth). DDR5-6000 dual-channel ideal 96GB/s (2×64-bit×6GT/s; actual channel config/efficiency not measured). No assumption that these maxima are sustained. [Intel 270K Plus official specifications](https://www.intel.com/content/www/us/en/products/sku/245692/intel-core-ultra-7-processor-270k-plus-36m-cache-up-to-5-50-ghz/specifications.html) confirm 2 memory channels; [Intel launch](https://www.intel.com/content/www/us/en/newsroom/news/client-computing/intel-announces-new-intel-core-ultra-200s-plus-series-desktop-processors.html) confirms 8P+16E. [PCI-SIG rate/encoding table](https://pcisig.com/sites/default/files/files/PCI-SIG-Seamless_Transition_to_PCIe_5.0_in_System_Implementations_FINAL.pdf#page=6) gives ~63.02 GB/s x16 one-way.
- **Scalar decode is bandwidth-limited if** dense trunk really rereads the upstream user estimate ~4.33GiB per target step ([Strata #10377](https://github.com/Niko1221/Strata/issues/10377), not measured here). That alone would require 1.86TB/s at 400; at 672GB/s ideal ~6.92ms or 144.5 target steps/s, before expert load and all other costs. One should amortize trunk reads across multiple accepted positions. This estimate is conditional on actual bytes and cannot prove an absolute model limit.
- Expert matrix pair per route: 2 × (768×4096) / 32 × 17 = **3,342,336 packed bytes**, model-specific source geometry. 40 trunk/28 MoE ×10=280 expert route decisions/output. Ideal raw value if all independent: 0.936GB of routed weights/token, excluding dense trunk. The packed full routed set ~47.9GB, cannot fit 12GB VRAM. GPU expert residency/CPU cache/repeated spec verification reduce physical bytes. Logical counters are NOT bus bytes.
- At 400 tok/s a dual-channel DDR5-6000 ideal bus permits only 240MB of total memory traffic per committed token. 90,188 CPU routes/1,023 tokens in one TG1024 → ~294.7MB packed logical payload/token assuming one full uncached read per route, >2.5ms at maximum RAM speed. Worst TG2048 347,939/2,047 → ~568.0MB/token, ~5.9ms. Cache locality/grouping/trunk reuse are required, not just faster launch. PCIe average TG transfer is much smaller but synchronized swaps/CPU tail introduce latency and variability.

### HSD acceptance budget (conditional, seven independent conditional proposals)

Expected committed = 1 + p + p² + ... + p⁷ for illustrative same conditional p. The actual policy is non-IID; log actual committed/round/row and elapsed over equal output. No claim measured acceptance.

| Conditional p | Expected committed per round | Max round ms at 400 |
|---:|---:|---:|
| 0.50 | 1.992 | 4.980 |
| 0.60 | 2.458 | 6.145 |
| 0.70 | 3.141 | 7.853 |
| 0.75 | 3.600 | 8.999 |
| 0.80 | 4.161 | 10.403 |
| 0.85 | 4.850 | 12.125 |
| 0.90 | 5.695 | 14.238 |
| 0.95 | 6.732 | 16.829 |
| 1.00 | 8.000 | 20.000 |

Current 78.6 tok/s means ~12.72ms scalar token. At unchanged round cost, 400 needs ≥5.09 committed/round; HSD8 can plausibly cross only with high acceptance and sufficiently efficient verifier, not by counting proposed rows. Dense-only fallback after resident/open-block boundary prevents sustained long-context claim.

### Fresh prefill PCIe budget (latest complete B median per fresh input)

| Case | Expert H2D MB/input | Residual H2D MB/input | Residual D2H MB/input | H2D GB/s at 10k | D2H GB/s at 10k |
|---|---:|---:|---:|---:|---:|
| pp-2048 | 9.133 | 0.000 | 0.000 | 91.33 | 0.00 |
| pp-8192 | 2.483 | 0.037 | 0.000 | 25.20 | 0.00 |
| pp-32768 | 0.656 | 1.475 | 1.438 | 21.31 | 14.38 |

PP2048 unchanged measured weight schedule alone requires ~91GB/s H2D: exceeds ideal PCIe5x16. Need at least 31% lower H2D traffic at same work, plus margin (CPU routes/VRAM reuse/group different panels) or amortize over longer layer-major prompt. 32K repeated residual spill ~94.218 GB can be removed only if stage lease genuinely admitted; entire 8K residual kept, but prefill speed remained ~2450. Therefore eliminating transfer is not sufficient alone; need GPU grouped kernel/reuse/attention improvements.

### Compute work conditional lower bound

Two projections 768×4096 per expert, 2 FLOP/MAC → ~3.52 GFLOP/row routed work, ~35.2 TFLOP/s at 10000 excluding dense trunk, GDP, Basin attention, router and overhead. Real active weights may count differently across packed projections. Raw tensor TOPS cannot be equated to achieved model FLOPS. NVIDIA PTX [block-scaled MMA](https://docs.nvidia.com/cuda/parallel-thread-execution/) and [CUTLASS warp MMA guide](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/mma_docs/wmma_programming.html) require valid scale-vector formats/packing; NVFP4 activations or weights would change numerical semantics and need explicit quality gates. Preserve original quantization and context.

## Measurements needed for next diagnosis

Native INFO/DONE build proof schema109 ABI19 and source SHA; actual resident membership (not just capacity), stage admission reasons, physical swap and H2D; optional per-phase host timers and GPU trace, separate from uninstrumented matched speed runs. CPU wait, PCIe stalls, launch count, kernel phases and DRAM bandwidth saturation not directly present in these four JSONs; no fabricated values. Nsight traces only owner-authorized and separate from qualification.
