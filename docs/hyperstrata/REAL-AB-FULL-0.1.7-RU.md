# HyperStrata 0.1.7-dev — анализ полного A/B 24.12.2026

Вход: 72 native GEN (36 пар, 6 новых процессов), три повтора, 12 сценариев, одинаковый исходный GGUF, tokenizer, context 262144, 15 workers, input prompt batch 2048, **MTP off**. RTX 5070 SM120, 12GB, 64GB RAM. Report SHA-256 a6b3f33642d249c7e7fbfa3c7beb18974693a64b64bf115efde69f30cff1edc5. Не включаем частный JSON в исходный архив. A — PolyStrata 890; B — 0.1.6 Research2 с prefill-compact-scratch, prefill-resident-residual, prefill-dma-batch, nemo-idx-bitonic, mxfp4-compact-grid.

## Все 72 замера

В каждой ячейке три фактических повтора, tok/s. Fresh prefill не включает prefix hit; decode — emitted IDs/native decode clock, а отдельно absolute qualification считает post-prefill committed steps.

| Case | A PP | B PP | A TG | B TG | равные output IDs |
|---|---:|---:|---:|---:|---|
| startup-62 | 46.9, 50.3, 51.6 | 9.9, 54.0, 52.2 | 50.1, 50.9, 51.0 | 57.0, 55.4, 56.6 | да, да, да |
| short-19 | 80.9, 83.8, 85.6 | 84.8, 84.1, 84.6 | 61.2, 61.1, 60.8 | 62.6, 59.9, 62.3 | да, да, да |
| short-62 | 109.0, 112.6, 112.5 | 112.4, 116.8, 113.7 | 78.0, 84.0, 84.5 | 82.0, 84.1, 83.5 | нет, да, да |
| boundary-65 | 229.5, 240.0, 228.2 | 243.0, 228.5, 218.5 | 86.5, 86.9, 87.5 | 86.4, 87.7, 82.6 | да, нет, нет |
| pp-512 | 1039.6, 1065.6, 1075.9 | 1073.2, 1070.9, 1076.7 | 91.1, 94.6, 95.1 | 93.9, 94.7, 94.9 | да, да, да |
| pp-2048 | 1920.3, 1839.7, 1969.2 | 1981.1, 1964.3, 1941.3 | 72.7, 82.3, 92.6 | 82.2, 82.4, 94.3 | да, нет, нет |
| pp-8192 | 2201.9, 2321.9, 2402.6 | 2356.0, 2470.8, 2495.5 | 92.2, 91.2, 90.8 | 80.1, 91.0, 83.9 | да, да, да |
| pp-32768 | 2166.2, 2170.3, 2121.4 | 2211.6, 2067.2, 2170.8 | 90.9, 91.8, 64.3 | 91.6, 77.9, 80.1 | да, да, да |
| tg-256 | 1053.3, 1043.0, 1008.7 | 1055.7, 1038.8, 1031.4 | 85.3, 77.3, 64.5 | 86.1, 85.5, 65.5 | да, да, нет |
| tg-1024 | 1044.9, 999.4, 1036.4 | 1067.6, 1056.7, 1088.9 | 79.7, 81.2, 78.1 | 81.7, 84.7, 81.0 | да, да, да |
| tg-2048 | 1058.7, 1035.0, 1080.9 | 992.5, 1077.8, 1080.6 | 65.7, 65.1, 83.2 | 65.7, 78.7, 84.4 | нет, нет, да |
| prefix-512 | 55.2, 55.9, 60.6 | 56.6, 52.7, 60.2 | 67.6, 65.4, 86.0 | 74.0, 73.3, 84.2 | нет, да, да |

A/B: 27/36 пары совпали, 9 отличаются. Во всех 6 загрузках 798 slots. Это не фиксированные идентичные expert IDs/route positions, а разный dynamic placement. Четыре отобранных top probability steps совпали; это отдельно от full parity. TG2048 trial1 A2048 vs B860 EOS; trial2 A1024 EOS vs B2048; лишь trial3 2048/2048 с теми же output IDs: 83.2→84.4 tok/s. Не считать медиану 65.7→78.7 честным 19.7% gain из-за разных длин. Старые A/B логиты/промпты также не доказывают, что source change сломал качество: некоторые сценарии используют различные variants по trial. Однако gate правильно FAIL CLOSED.

## Измеренные path counters

- **PP8192**: A median2321.93 → B2470.76 (+6.41%). Все три paired ID совпадают. B trial2 read3295.44ms, 20.438GB expert H2D/6115 uploads, 2,016,316 streamed, 267,982 resident, 9182 CPU group routes. Resident tier capacity 301,989,888 B = 288 MiB, compact remaining 393216 B. 8191 rows, one layer-major read, actual initial residual upload 301,953,024 B, no residual D2H. Counter avoided 23,552,335,872 B based on exact legacy schedule of 39 complete inter-layer transitions, not independently captured physical PCIe traffic. 454 DMA batches 5639 logical payloads, compact-grid calls122 skipped253156 CTAs.
- **PP32768:** A2166.24 → B2170.80 (+0.21%). Все три paired ID совпадают. B trial3 one layer-major read 32767 rows, expert H2D21,457,797,120 B, H2D residual48,316,907,520 B, D2H47,108,984,832 B (host spill all packs), ~15.07s read. GPU samples 94.76% over 29 samples; not per-kernel timings. Four extra packs reserved but all-or-none capacity fallback discarded their use and spilled every pack. This is the dominant measured avoidable traffic. Candidate cap 301989888B can hold four 2048-row packs beyond original two. 32K needs 10 further full packs, ~720MiB headroom; any stage borrowing must preserve exact memory bounds and model context/precision. GPU expert ordinals and cache placement must remain observable. 
- **Decode TG1024:** A79.67 → B81.69 median (+2.53%), all three paired IDs same. B trial1 277156/286440 GPU routes (~96.76%), 9284 CPU; 0.969GB H2D +0.966GB D2H evictions. Trial2 275896/286440 GPU, 10544 CPU. Trial3 217414/286440 GPU (~75.9%) and 69026 CPU. Nearly all GPU routes did not give 400; need dense/target work amortization/speculation. B post-prefill committed median81.612. TG2048 trial1 B 92363 GPU/148157 CPU, only 860 outputs; incomparable. No MTP proposal/acceptance evidence in this report.
- **Cold:** B new-process trial1 ~6.27s, last eval ~4757ms; graph record/instantiate ~0.6ms combined. Previous hypothesis that regular CUDA graph capture accounts for ~4.9s disproved for measured graph work; no auto-enable cold direct. Need separate physical I/O/first scalar kernel/driver residency attribution.
- **nemo-idx-bitonic** requested but zero activation; BasinKV path returns before standard indexer. Keep alternate FP16 indexer candidate; do not score unexercised path. New long-path opportunities need actual active BasinKV kernels and no silently switching KV format.

## Roofline from actual full lengths

At 10k fresh, 8192 budget0.8192s: 20.44GB expert H2D alone needs ~24.95 GB/s payload. 32768 budget3.2768s: ~21.46GB expert H2D +48.32GB residual H2D +47.11GB residual D2H implies ~21.3 GB/s H2D and14.4 GB/s D2H sustained, before compute; theoretical PCIe peak is not actual negotiated link. Removing all residual spill would reduce total bytes drastically; speed gain still depends on overlap, attention/GDP and MoE kernels. With successful full stage-tail loan and unchanged expert transfer, PP32K would need only (21.46+1.208) GB / 3.2768s ≈6.92 GB/s H2D; any extra stage reuploads increase this bound. This is a more credible traffic budget but not a time prediction; 8K observed only 6.4% improvement despite eliminated residual copies. Approx 9.16M routed products ×(2 matrices ×768×4096×2 FLOPs)=~115 TFLOP for 32K routed experts, ~35TFLOP/s needed at goal before dense and other ops. Not measured device FLOPs; tensor core nominal rate not effective throughput.

For 400 decode, 2.5ms per committed tokenizer ID. On a near-resident, 96.8% GPU route corpus still ~12ms per scalar step. Even with perfect 4-wide verify, if one target pass costs the same as one scalar step, 4/12ms≈333 TPS before proposals, rollback, output overhead and imperfect acceptance. Need substantial target work reduction and/or sustained accepted widths ≥5. Previous HSD4 experiments not activated here. Do not equate wider proposals with committed output.

## Scope and next work

Six parallel agents each researches one actual current upstream (Strata, Basalt, Colibri, Magnitude, PolyStrata, llama.cpp). No tests, model, GPU probes or benchmarks executed by developer; only compile/static review. New opt-ins remain experimentally isolated; no change to GGUF, 262144 context, CPU Pixtral, source profile. Absolute 400/10000 measured goal did not pass.

## Дополнительный сравнительный поиск (root, без замены шести назначений)

- [KTransformers AMX design](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/AMX.md) разделяет long grouped CPU matmul и small matrix vector kernels по интенсивности и динамически распределяет задачи. Опубликованный результат на серверном Xeon+4090 не относится напрямую к нашему Core Ultra/5070; AMX/AVX512 доступность нашего процессора не предполагаем. Существующий VNNI/AVX2 signed MXFP4 следует выбирать по проверенной геометрии и measured cost, а не просто включить чужой AMX.
- [FlashInfer SM120 MXFP4 issue](https://github.com/flashinfer-ai/flashinfer/issues/2847), [SM120 shape coverage](https://github.com/flashinfer-ai/flashinfer/issues/3119) и [NVFP4 incorrect outputs](https://github.com/flashinfer-ai/flashinfer/issues/2723) — отчёты разработчиков/пользователей о конкретных версиях, не утверждение о текущем universal bug. Внешние FP4/FP8 tactics зависят от SM120 vs SM100, CUDA 12/13 и scale alignment; не заменять нативный MXFP4×INT8 арифметикой с новой округляющей активацией без отдельной проверки качества.
- [Valinor expert-prediction experiment in Basalt #4009](https://github.com/jesdga95/basalt/issues/4009): сокращённый объём weight transfers не повысил throughput существенно. Новый реальный FULL подтверждает ту же проблему overlap: удаление расчётных ~23.55GB residual round-trip на 8K дало только +6.4%, поэтому не считать байты напрямую процентом end-to-end ускорения.
