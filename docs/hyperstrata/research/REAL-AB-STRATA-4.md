# HyperStrata 0.1.8: prefill по двум полным отчётам (24.12)

## Что измерил владелец, а не разработчик

Прочитаны все 72 строки `hyper-matrix-20261224-195911(1).json` и все 36 строк `hyper-matrix-20261224-201212(1).json`, вместе с arms, loads, HP, решениями и probe. RTX 5070 SM120, 12 GiB, драйвер 621.47; согласованный PCIe Gen5 x16; контекст 262144, prompt-batch 2048, 15 CPU workers, один native stream. Оба файла содержат одну привязку модели `d74efaaa958cdcc0…`. A: SHA-256 `66d91efb…`, B1: `d20b18d3…`. Наличие нового SHA само по себе **не** доказывает свежую native telemetry ABI.

Медианы prompt tokens/s из первого (loan) отчёта. Последняя строка — только одна свежая строка с 511 совпавшими, не свежий 512-token prefill.

| Case | A (native upstream) | B1 (loan config) |
|---|---:|---:|
| startup-62 | 50.53 | 51.72 |
| short-19 | 83.74 | 82.30 |
| short-62 | 112.77 | 111.22 |
| boundary-65 | 234.74 | 236.17 |
| pp-512 | 1069.34 | 1064.21 |
| pp-2048 | 1945.66 | 1965.14 |
| pp-8192 | 2376.35 | 2451.01 |
| pp-32768 | 2123.24 | 2129.63 |
| tg-256 (prompt) | 1051.98 | 1039.06 |
| tg-1024 (prompt) | 1061.58 | 1067.83 |
| tg-2048 (prompt) | 1073.38 | 1061.68 |
| prefix-512 (one fresh token) | 52.91 | 50.97 |

Decode committed-after-prefill на tg1024: 78.08 → 78.56; на tg2048 83.01 → 80.69. Во всех 36 A/B парах prompt hash совпадает; 9 output ID hash не совпадают, хотя отдельный четырехшаговый probability probe имеет нулевые отклонения. Это не отменяет несовпадение ID в полном матричном тесте. B не прошел screen. Нельзя назвать ни 10000, ни 400 достигнутыми. Второй, HSD8, файл содержит только A (36 строк); B1 runtime failure до первой пары, все запрошенные HSD-фичи not_measured. Baseline A в этом файле: 1082.68 / 1983.54 / 2445.67 / 2258.52 для PP512/2048/8192/32768. Это **не** результат HSD8.

## Существенная проблема: loan не активирован или не виден

В первом файле B1 `prefill-compact-scratch` и `prefill-resident-residual`: observed. `prefill-residual-stage-loan`: not_measured. В каждом B1 отсутствует целый набор безусловно печатаемых полей HP из 0.1.7: stage-loan, partial-residual, basin-scratch, MXFP4 tile96, не только ненулевой признак конкретного пути. Имеются соседние старые поля HP, т.е. HP как целое не отсутствует. Это несовместимая/старая телеметрия (старый исполняемый файл или фильтр разбора). Ни один из этих вариантов нельзя различить по одному отчету. **Отсутствующее поле не равно 0**. При совместимом ABI до отказа реальной admission будет поле с нулем либо причина отказа.

Для PP8192 B1 во всех трех прогонах: 8191 layer-major row, 23 552 335 872 bytes фактически избегаемых остаточных пересылок, 301 989 888 B емкость дополнительных packs, 393216 B неиспользованного компактного scratch, 301 953 024 B начального H2D residual и 0 D2H.

PP32768 B1: 32767 grouped rows, 448 grouped MoE layer-pack calls, **48 316 907 520 H2D + 47 108 984 832 D2H residual bytes**, весь прежний spill. Для RTX на этой конфигурации это 95.426 GB residual, не подсчитанные заново веса. Отдельно median native expert bytes H2D (в отчете hp_pre_htod_bytes): 12.905 GB (PP512), 18.704 GB (PP2048), 20.338 GB (PP8192), 21.498 GB (PP32768). PP32768 B1 measured wall ~15.387 s, GPU sampled ~94–96%. Чистое выполнение (32K при 10k) требует <=3.2768s. При прежнем spill + expert transfers это >=21.3 GB/s входящих и >=14.4 GB/s исходящих параллельно с вычислениями; если residual полностью остается GPU, остается около 6.56 GB/s H2D expert payload, но требования к вычислениям/attention/DRAM остаются. PP2048 при 10k с теми же весами потребовал бы >91.3 GB/s H2D в 204.8ms, больше теоретического однонаправленного PCIe Gen5x16 (примерно 63 GB/s до накладных расходов). Значит одной оптимизацией запусков kernels цель не достичь; нужен существенный контроль еще и над холодными весами.

## Native changes: что действительно исправлено

### 1. Проверяемый путь stage loan вместо «неизвестно»

`engine/src/poly/nemochonk.cpp::borrow_prompt_residual_stage`, `engine.hpp::Stats`, native `main.cpp::HP` / multi-model stats:

- Перед admission emit attempts и requested bytes, единообразные refusal buckets phase / geometry / capacity / resource, accepted reservation_slots, startup total_slots и stride_bytes. Причины разделены, не угадываются по таймингу. Не добавлена ни одна новая GPU allocation для самой памяти residual.
- В INFO новая native ABI `hyper_perf_schema=108 perf400_abi=18 hyper_product_version=…`; сам native ABI Engine 40→41, linker guard прежний. Отдельный build-info preflight/manifest и строгое соответствие B, реализованные другими агентами, нужны до многоминутной матрицы.
- Реальный код 0.1.7 резервирует tail **physical** stream-ring, не меняет logical LRU, selected expert set, веса или тип активаций. Работает на точной модели latent=768, FF=4096, experts=512/MXFP4; все слои проверяются, обе стримовые очереди retired, обе системы тегов инвалидируются при loan/return, при нехватке ресурса fallback прежний. Граница 256 slots и не менее 1/2 кольца сохраняется. Если ring фактически 512 slots × 3 342 336 B, 32767 rows после 8192 scratch rows требуют еще 754 937 856 B (226 slots), физический остаток 286. Это расчет, **не** утверждение, что кольцо именно такого размера в полученной сборке (нет поля). Полный resident путь может избежать 94.2 GB прежних промежуточных копий. Actual counters `hp_pre_nemo_residual_stage_loan_bytes` / `_rows` должны быть положительными на PP32768; loan rejected + partial path — отдельный признак, не fake success. Изменение ассоциации операций возможно при remap/waves, поэтому необходимы native ID/quality gates. Данный A/B не доказал этот путь.

### 2. GDP scalar gates one-time on device

Новый `prefill-gdp-gateprep` / `HYPERSTRATA_NEMO_GDP_GATEPREP=1` (только opt-in).
`engine/src/poly/nemochonk_kernels.cu::gdp_prepare_gates3_kernel`, `gdp_recurrence_prefill_prepared`, `nemochonk.cpp::gdp_layer`.

Источник архитектурной идеи: Strata upstream [commit 4f808356439df481cbfd787801431853bd3c49a8](https://github.com/Niko1221/Strata/commit/4f808356439df481cbfd787801431853bd3c49a8), Round5 exact prepared scalar gates; own implementation using existing HyperStrata kernels, no foreign diff imported. Baseline generic recurrence has 8 warps × 4 CTAs/head (V64), each recomputing alpha/beta scalar activations for the row. Stage3 has 4 CTAs/head. The prepared arm puts each row/head's *same FP32* decay and beta activation into the already-owned projection scratch once. Afterwards generic retains the same launch geometry, recurrent state/accumulation order and per-row recurrence; stage3 uses identical shared/warp barriers. For valid 16-column multiples (D128 r3, n64..8192, CUDA SM120, no draft/snap/record), scalar activation evaluation count falls ~32× generic or ~4× stage3 on V64; no promise of equal overall speedup. FP32 values are stored rather than substituting approximate/different activation formula; original Q/K/V and state/layout unchanged. A launch error after the in-place transformation fails closed rather than silently rerunning on altered gates. New native counters `hp_pre_nemo_gdp_gateprep_calls` and `…_rows`; only ordinary prefill, no HSD tape or draft. Static analysis only, real exact-greedy/probability comparisons required.

### 3. BasinKV: one FP16 query preparation for repeated exact key pieces

New `prefill-basin-qpack` / `HYPERSTRATA_NEMO_BASIN_QPACK=1`.
`engine/src/poly/nemochonk.cpp::attn_basinkv_exact`; `engine/src/poly/kernels.cu::attend_batch_impl/attend_prepare_basin_q/attend_batch_basin_q`.

Prior exact path materializes 2048-key pieces. For each piece, every query chunk is independently converted FP32→FP16 by the same `attn_group_kernel`, then two existing cuBLAS FP16-input/FP32-accumulator GEMMs and ordered softmax/merge. With single KV head, grouped Q layout is exactly token/head contiguous. Prepared path uses the identical `__float2half` conversion once per fresh pack, leases already existing dead `h_` FFN scratch, and uses subrow offsets to feed the same GEMMs for subsequent pieces. Q original FP32 persists for remaining short (<64 row) pieces and final lookahead. No different cache precision, GEMM shape, mask, score/split, sum/merge order, no new storage allocation. Existing wrapper/API for all other architectures/backends remains unchanged. Guard: SM120 CUDA; H=16, D=256, KV=1; n64..4095 and n<=buf_rows; pos>=2048; exact deep prompt only; scratch proof n*4096 FP16 fits n_buf*max(ff,shared_ff,2*expert_ff) FP32; no draft/record/snap/images/split/pass/co-read. h_ used by previous/next FFN/HC on same main stream, never by key materialization, attention GEMM or lookahead in this window. Counter `hp_pre_nemo_basin_qpack_calls`, `hp_pre_nemo_basin_qpack_saved_bytes` = net skipped converted rows ×4096×(4+2) B, positive only when conversions removed.

On the ideal full pack geometry (16×2048 rows, eight attention layers, resident hot 2048), 120 repetitions eliminated across packs per layer, nominal ~48.32 GB conversion read/write eliminated. Actual last pack is 2047, short pieces excluded; real counter determines achieved bytes. These are **algorithmic** bytes; HBM may already have cache hits, and eliminating conversion launches does not eliminate QK / value products / materialization. No fake GPU speed figure.

## Next measurement and remaining bottlenecks

All new paths individually opt-in. User tests on Windows, cloud only static source/build. Verify resolved binary emits schema 108/ABI18, source identity, actual measured feature activity and parity checks. Compare each new arm against matched no-MTP baseline with unchanged 262144 context/2048 prompt batch/CPU vision; include fresh8192 and fresh32768, not just reused prefixes. Evaluate full loan first, partial path separately if actual capacity refusal; compare individual GDP and Qpack before combos. Keep original IDs/probability/performance screen; do not lower accuracy criteria to declare a win. Distinct binary/placement/model binding in each report, include failure metadata. Here the biggest demonstrated bottleneck is repeated FP32 residual spill in long prompts; the biggest short-fresh bottleneck is cold expert transfer, >PCIe absolute limit at goal. Need actual device compute timings and transfer overlap from new ABI-secure report to rank follow-on work. No benchmark or inference was performed by developers, and 400/10000 remain unconfirmed targets.
