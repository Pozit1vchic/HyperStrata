# PolyStrata и HyperStrata — FULL A/B 24.12.2026, 19:11:15

**Стоп релиза: цель не достигнута, идентичность не подтверждена.** Все расчёты ниже сделаны по присланному JSON. Модель, GPU и тесты не запускались.

## 1. Свежая проверка upstream

Повторный git ls-remote на [официальном PolyStrata](https://github.com/simplexai-labs/PolyStrata) дал те же refs, что в REAL-AB-POLYSTRATA-2.md: main 2868263d911b1bc3704f7f9549c5c7b10e07ef1d, latest [poly.17](https://github.com/simplexai-labs/PolyStrata/releases/tag/v0.2.20-poly.17) commit bac6c1c3e26990e20ba6a17304d3ef5e5d4be63e, Nemo drafts #890 64d722b5d89ff3064ca8a7c70ecdcd9b05918188, #944 8ac0a84f1beb6f97fd5e6bca5e3d87a04ee53823, #947 db090b481bc6c8019942ec45ca7f299a5cf85e56, #949 22f94ab24d8049f7a9958dde0771db4ee059bc33, #948 5f2b517754c96fc5af400cd064964a9191b01a45, #974 47bee021994ac641b2bffe8453d65378e6231ef1. .18 не найден. Main и stable .17 не содержат реализации NemoChonk; опции других архитектур не становятся совместимыми автоматически. MIT notice сохраняется. Измерения #974 на AMD не сходны с нашим CUDA+WDDM GGUF. См. первичные SHA/source file/line ссылки предыдущего отчёта.

## 2. Все 72 строки и сравнение

A оригинальный пользовательский исполняемый файл (66d91ef…), B1 HyperStrata (e322ff9…), candidate prefill (4427be…), не MTP. RTX5070 12227 MiB, 15 workers, 262144 context, 2048 prompt batch. 798 slots/14336 experts и чистое завершение во всех шести загрузках. Отсутствует измерение совпадения наборов экспертов, потому что динамические membership FNV ещё не записывались. Одинаковая capacity не гарантирует одинаковый residency/route history.

Ровно 27/36 пар совпали по ID и работе, **9/36 не совпали**. При анализе не выброшен ни один повтор. В столбцах PP/TG — штатные native ток/с, включая старую формулу decode; TTFT — pipe ms, не HTTP. ! означает различие полного output ID hash или бюджета; сравнение скорости в такой строке описательное.

| Случай | Повтор | Output ID | A/B fresh | A/B output | A/B PP | A/B TG | A/B TTFT ms |
|---|---:|:---:|---|---|---|---|---|
| startup-62 | 1 | = | 62/62 | 16/16 | 46.9/9.9 | 50.1/57.0 | 1323.5/6269.7 |
| short-19 | 1 | = | 19/19 | 16/16 | 80.9/84.8 | 61.2/62.6 | 237.1/226.5 |
| short-62 | 1 | ! | 62/62 | 32/32 | 109.0/112.4 | 78.0/82.0 | 569.9/552.4 |
| boundary-65 | 1 | = | 65/65 | 32/32 | 229.5/243.0 | 86.5/86.4 | 294.0/268.1 |
| pp-512 | 1 | = | 512/512 | 8/8 | 1039.6/1073.2 | 91.1/93.9 | 493.1/477.9 |
| pp-2048 | 1 | = | 2048/2048 | 8/8 | 1920.3/1981.1 | 72.7/82.2 | 1066.9/1034.5 |
| pp-8192 | 1 | = | 8192/8192 | 8/8 | 2201.9/2356.0 | 92.2/80.1 | 3721.1/3477.7 |
| pp-32768 | 1 | = | 32768/32768 | 8/8 | 2166.2/2211.6 | 90.9/91.6 | 15138.3/14817.0 |
| tg-256 | 1 | = | 512/512 | 256/256 | 1053.3/1055.7 | 85.3/86.1 | 589.8/565.3 |
| tg-1024 | 1 | = | 512/512 | 1024/1024 | 1044.9/1067.6 | 79.7/81.7 | 490.7/480.3 |
| tg-2048 | 1 | ! | 512/512 | 2048/860 | 1058.7/992.5 | 65.7/65.7 | 485.4/516.5 |
| prefix-512 | 1 | ! | 1/1 | 16/16 | 55.2/56.6 | 67.6/74.0 | 20.5/19.1 |
| startup-62 | 2 | = | 62/62 | 16/16 | 50.3/54.0 | 50.9/55.4 | 1233.6/1148.6 |
| short-19 | 2 | = | 19/19 | 16/16 | 83.8/84.1 | 61.1/59.9 | 229.0/228.3 |
| short-62 | 2 | = | 62/62 | 32/32 | 112.6/116.8 | 84.0/84.1 | 550.9/531.4 |
| boundary-65 | 2 | ! | 65/65 | 32/32 | 240.0/228.5 | 86.9/87.7 | 284.0/285.1 |
| pp-512 | 2 | = | 512/512 | 8/8 | 1065.6/1070.9 | 94.6/94.7 | 480.9/478.7 |
| pp-2048 | 2 | ! | 2048/2048 | 8/8 | 1839.7/1964.3 | 82.3/82.4 | 1113.7/1043.2 |
| pp-8192 | 2 | = | 8192/8192 | 8/8 | 2321.9/2470.8 | 91.2/91.0 | 3528.8/3316.1 |
| pp-32768 | 2 | = | 32768/32768 | 8/8 | 2170.3/2067.2 | 91.8/77.9 | 15109.3/15852.2 |
| tg-256 | 2 | = | 512/512 | 256/256 | 1043.0/1038.8 | 77.3/85.5 | 607.4/594.9 |
| tg-1024 | 2 | = | 512/512 | 1024/1024 | 999.4/1056.7 | 81.2/84.7 | 512.9/485.1 |
| tg-2048 | 2 | ! | 512/512 | 1024/2048 | 1035.0/1077.8 | 65.1/78.7 | 495.1/475.6 |
| prefix-512 | 2 | = | 1/1 | 16/16 | 55.9/52.7 | 65.4/73.3 | 20.6/21.9 |
| startup-62 | 3 | = | 62/62 | 16/16 | 51.6/52.2 | 51.0/56.6 | 1202.9/1187.7 |
| short-19 | 3 | = | 19/19 | 16/16 | 85.6/84.6 | 60.8/62.3 | 224.3/226.9 |
| short-62 | 3 | = | 62/62 | 32/32 | 112.5/113.7 | 84.5/83.5 | 551.4/546.1 |
| boundary-65 | 3 | ! | 65/65 | 32/32 | 228.2/218.5 | 87.5/82.6 | 298.2/298.1 |
| pp-512 | 3 | = | 512/512 | 8/8 | 1075.9/1076.7 | 95.1/94.9 | 476.3/476.0 |
| pp-2048 | 3 | ! | 2048/2048 | 8/8 | 1969.2/1941.3 | 92.6/94.3 | 1040.5/1055.5 |
| pp-8192 | 3 | = | 8192/8192 | 8/8 | 2402.6/2495.5 | 90.8/83.9 | 3410.2/3283.2 |
| pp-32768 | 3 | = | 32768/32768 | 8/8 | 2121.4/2170.8 | 64.3/80.1 | 15454.1/15095.6 |
| tg-256 | 3 | ! | 512/512 | 256/256 | 1008.7/1031.4 | 64.5/65.5 | 630.2/609.6 |
| tg-1024 | 3 | = | 512/512 | 1024/1024 | 1036.4/1088.9 | 78.1/81.0 | 494.4/470.8 |
| tg-2048 | 3 | = | 512/512 | 2048/2048 | 1080.9/1080.6 | 83.2/84.4 | 474.3/474.4 |
| prefix-512 | 3 | = | 1/1 | 16/16 | 60.6/60.2 | 86.0/84.2 | 19.0/17.8 |

Промпты во всех парах совпадают. TG2048 повтор 1: A length2048, B stop860; повтор 2: A stop1024, B length2048; повтор 3: оба length2048, same IDs, 83,2→84,4 ток/с. Поэтому кажущиеся 65,7→78,7 медианы TG2048 **не** доказывают ускорение полностью одинаковой работы. Не менять EOS или исключать первые два прогона для проходного отчёта. Отдельная 4-step полная probability probe совпала в допуске, однако проверяла другой короткий 128-ID prompt с host logits; не доказывает совпадение последовательностей на PP2048 или TG2048. В старом JSON было 3 расхождения из 24, теперь 9 из 36; различаются corpus/история requests, нельзя считать разницу количества прямой регрессией одного ядра.

| Повтор | Дивергентные случаи |
|---|---|
| 1 | short-62, tg-2048, prefix-512 |
| 2 | boundary-65, pp-2048, tg-2048 |
| 3 | boundary-65, pp-2048, tg-256 |

**Гипотезы**, а не заключение о причине: dynamic residency и разный CPU/GPU accumulation могут изменить пограничный greedy выбор; возможна смена route/schedule при новых оптимизациях; дальнейшая траектория меняется после первого другого токена. Расхождение в short-62/65, при этом 8K/32K полностью совпали, не позволяет обвинить long residual path. Другая вероятность — baseline/candidate уже отличались на неэкспериментальных исправлениях после fork. Нужен изолированный контроль одного и того же бинарника и frozen set отдельно от обычного dynamic.

## 3. Реальные цели

| Payload | Старый A median | B1 median | Изменение | Необходимый дополнительный множитель B1 |
|---|---:|---:|---:|---:|
| PP512 | 1065,6 | 1073,2 | +0,72% | 9,32x |
| PP2048 | 1920,3 | 1964,3 | +2,29% | 5,09x |
| PP8192 | 2321,9 | 2470,8 | +6,41% | 4,05x |
| PP32768 | 2166,2 | 2170,8 | +0,21% | 4,61x |
| TG256 | 77,27 | 85,47 | +10,60% | 4,68x, не all-ID parity |
| TG1024 | 79,67 | 81,69 | +2,53% | 4,90x по committed-after-prefill 81,61 |
| TG2048 | — | — | — | Нет полного matched sample набора |

PP512/2048 не заменяют long PP absolute gate. Медианы по всем повторам, не выбор лучших. Startup-62 new-process и prefix replay измеряются отдельно.

### PP краткий и длинный — разные bottlenecks

B1 PP2048 имеет expert H2D 18,60–18,75 GB на каждый запрос; для 10000 fresh tokens/s 2048 строк должны прочитаться за 204,8 ms. При таком же payload требуется **90,84–91,54 GB/s** только на эти учтённые H2D. Это условная необходимая скорость, не измерение PCIe. Вывод: дальнейшее улучшение только числа DMA submissions или GPU kernel arithmetic недостаточно; надо избегать перепередач и сохранять reuse routes.

B1 PP8192:
- 8191 строка layer-major фактически использует новый residual buffer; каждый repeat nemo_resident_residual_rows=8191, capacity gauge 301989888 bytes (288 MiB), компактный остаток 393216 bytes (384 KiB).
- Instrumented residual H2D 301953024 bytes, D2H 0. Counterfactual avoided spill 23552335872 bytes (23,55 GB) одинаков в трёх повторах. Это программный счётчик экономии копий при данном layout, не замер сэкономленных секунд. Expert H2D ещё ~20,2–20,4 GB.
- PP8192 +6,4% медиана — эффект **всей связки**; нельзя отдать его только одному флагу.

B1 PP32768:
- 32767 строк layer-major каждый repeat, но **0** resident residual rows/avoided. Одного 288 MiB нового буфера на целый prompt не хватает. В трёх прогонах фактически residual H2D **48,317 GB**, residual D2H **47,109 GB**, плюс отдельные expert H2D 21,334–21,638 GB. Это callsite-specific payload, не полный PCIe total.
- При 10000 tok/s длительность 3,2768 s. Если payload неизменен: H2D эксперт+residual около 21,3 GB/s и residual D2H 14,38 GB/s одновременно, без учёта других копий. Состояние PCIe link **не измерено** ни одним из двух JSON. Максимальное PCIe поколение карты не является negotiated bandwidth.
- Device-wide GPU utilization PP32768 обычно ~94–95%, CPU avg 3,3–3,4 logical cores; это совместимо с GPU/memory activity, но не доли вычислений или PCIe occupancy. Счётчик I/O ~131119 B Windows process не физические NVMe reads.
- Два новых P0/HMS opt-in path: partial residual и stage-tail loan, сокращают host spill без увеличения запрошенного scratch envelope; отдельная квалификация fresh >8192, действительные avoided bytes, actual allocation gauge и неизменные output IDs.

### Decode и MTP

TG1024 B1 имеет ~81,6 committed-after-prefill ток/с при no-MTP, всего 0 offers/accepts. Это примерно 12,25 ms на подтверждённый output. Цель 400 требует 2,5 ms/token после prefill. Даже при идеальном сохранении scalar round cost, 4-output verification window может амортизировать его только до ~3,06 ms/token (≈326 tok/s) без цены proposal/verification/replay — условная арифметика, не физический предел. Ширина 8 может помочь **только** если сохраняет хотя бы около 5 outputs на ~12,5 ms либо быстрее. #944 на AMD показывает, почему высокая acceptance сама по себе может замедлить модель; проверяем стоимость whole target round.

В новом TG1024 trial2 B1 ~0,986 GB expert H2D и ~0,979 GB swap D2H на 1023 steps; trial3 ~2,383/2,380 GB. Это заметная вариативность траектории/placement. GPU expert fraction не equates «all experts resident»: prefill resident ≠ streamed. Immutable-mirror может убрать обратную копию лишь для допустимого layout/headroom, не H2D; decode-early-route и CPU scheduling работают с узкими стадиями, измеряются по факту; HSD8 требует отдельного доказательства exact rollback/acceptance.

### Холодный выброс уже измерен

B1 #1 6268,8757 ms PP62, TTFT 6270 ms; read 1507,4279 ms; last_eval 4757,2821 ms. **Graph record 0,3612 ms + instantiate 0,2380 ms = 0,5992 ms**, first scalar setup/wait/settle около 0,17 ms. Следовательно, нельзя объяснить 4,75 s одним graph capture. Процесс CPU average за запрос ~2,92 logical cores, GPU samples 13 с avg ~9%; A1 TTFT1323ms, CPU avg9,26. Измерения отражают длительности/ресурсы, но не идентифицируют конкретную причину stall (runtime/JIT/paging/dependency/host scheduling требуют отдельного владельческого профилирования). B1 #2/#3 TTFT1149/1188ms. Не скрывать выброс медианой. Нужен диагностический profiler для cold-only path, а не новый постоянный sync в горячем decode.

## 4. Реализованные изменения методики

- perf400-candidate / perf-matrix: nemo-idx-bitonic несовместим с --basinkv / --kv-sparse или config basinkv:true. Plain Nemochonk::attn_layer() сначала возвращается через attn_basinkv, не доходя до idx_select; observed counters=0 во всех 36 B samples. Отчёт не содержит полные исходные args, поэтому не утверждаем по одному JSON, что BasinKV был включён; проверяем effective config upfront. Не выключать BasinKV ради бессмысленной активации.
- --same-binary-control использует текущий native binary как A и B, A original config, B отдельный trial; сравнение изолирует прибавленный feature, но не измеряет преимущество над upstream. --fixed-placement-from <completed JSON> использует реальный min slot count 798 из этого отчёта, проверяет фактические frozen set FNV; same-binary режим сверяет прошлый реальный upstream A binary/config/model/device (новый B бинарник может быть новее), и отказывает если выбранная capacity не вмещается. Заморозка отключает dynamic swap, не переносить throughput.
- --focus оставляет startup и prefix, сравнивает выбранные warm work cases с ID из full corpus; изменённая история размещения явно помечается. Для воспроизведения исходной dynamic divergence лучше та же полная последовательность. Ни один diagnostic режим не квалифицирует candidate, не сохраняет winner и не снимает исходные 9 расхождений.
- Блоки по 16 output IDs получают SHA-256 после DONE и снятия resource counters; исходные токены не записываются. Можно локализовать первое различие до блока и различить ранний EOS. Старые JSON не позволяют восстановить позицию первого отличия, отображается неизвестно.
- Memory-агент добавил HYPER_HMS_PLACEMENT_FINGERPRINT=1 только для topology-compatible native CUDA no-draft. Диагностический logical FNV, ready, pending на startup/start/pre_end/dec_start/dec_end; **без** GPU sync, не доказывает завершение DMA, не пытается считать старый A как нулевой set. Парсер сохраняет пары. Default остаётся без дополнительной native work.
- Новый опциональный --pcie-link-samples запрашивает negotiated current gen/width через nvidia-smi до запуска и в уже существующей 500ms sampling stream во время загрузки/requests. При unsupported/N/A — неизвестно. Никаких GPU probes здесь не выполнялось. Сэмплы не заменяют hardware binding, не приписывают текущий link одной стадии, поколение может downshift idle.
- New candidates residual partial/stage loan, tile96 и HSD wide8 имеют фактические counters, узкие dependencies и полный proof gate. При no-op fallback нет pass. Сохранены full long workload, exact IDs, same host/binary/config, placement and quality gates. Все флаги опциональны, без скрытой смены GGUF или cache precision.

## 5. Рекомендуемая последовательность (владелец запускает позднее, не сейчас)

1. Сначала parity diagnosis, не новая длинная смесь. Для нынешнего бинарника и оригинального конфига отдельно unflagged B1 против A и one-feature arm. Для выбранного trial на том же binary: perf-matrix --same-binary-control --fixed-placement-from <completed JSON> --full --focus short-62 --focus boundary-65 --focus pp-2048 --focus tg-256 --pcie-link-samples, дополнительно обязательные --config / --candidate-config. Старый JSON доказывает только capacity оригинального A, не нового B; если новому B места недостаточно, он должен отказаться, не уменьшать N автоматически. Для полной корректности проверять и исходную A/B динамику.
2. Если parity сохраняется в правильно сопоставленных full прогонах, отдельно actual PP8K/32K residual capacity + partial/loan. Затем persistent-stage/traffic-budget и tile96 (не вместе с raw-stage); измерение новых байтов и throughput. Не включать ранее inactive plain selector при BasinKV. Не набирать десять флагов сразу.
3. Для decode отдельный no-draft target trial (worker-adaptive, decode-early-route или immutable-mirror), затем embedded MTP + HSD narrow. Wide8 отдельная нагрузка только при штатной static FP16-hot BasinKV, F32 recurrence, no graph/lookup, checked exact verify/dense checkpoint, actual восемь проверенных rows. Native не допускает --vram-pool. При явно выбранном hsd-wide8 генератор снимает только этот bare flag с копии, записывает исходный/выбранный layout и создаёт второй новый no-pool control.json (или путь --wide8-control-output), чтобы не сравнить разные layouts. Исходный профиль не меняется; обычный pooled baseline блокируется. VRAM reserve/context остаются прежними. Не включать одновременно width- и cost-reprobe. Только после полных TG1024/TG2048 с теми же output IDs и не менее 3 repeat можно оценивать скорость.
4. Финальная pass требует все реальные PP8192/32768 ≥10k и TG1024/2048 ≥400 committed-after-prefill, полный matched native + HTTP host-bound. При любом расхождении, неизвестном счётчике или незавершённом бюджете — нет automatic deployment.

Источник цифр: локальный FULL JSON владельца hyper-matrix-20261224-191115.json (72 строки, 6 loads). Это ретроспективное чтение данных, не новая производительность HyperStrata.

## 6. Новые draft PR #1100–1140, 24.12: конкретные находки

Заново получены 41 git-ref head commit 1100–1140, отсечены чужие архитектуры/Metal/HIP, отдельно изучены актуальные commit messages и первичные PR. Это ветки, не релиз и не обещание совместимости. Основные deltas:

| PR/head | Что даёт | Применимость к этому FULL A/B |
|---|---|---|
| [#1105](https://github.com/simplexai-labs/PolyStrata/pull/1105) 11b2e2308e1b0f6ab1c3b88d9edff4ba85f9c2fe | VMM handle batching и отложенное zero-fill после успешного mapping | **P0 correctness**: локальный Engine::vmm_map до этой ревизии выдавал cudaMemsetAsync на каждый кусок сразу; следующая ошибка map/access может привести к rollback/unmap при pending memset. Передано memory-агенту для точечного fence/transaction audit, не импортирован whole VMM pool. |
| [#1106](https://github.com/simplexai-labs/PolyStrata/pull/1106) 5febb5c21b7fc74a80acd6113e9d9b34643d75ff | cuda_agg layer/window-outer, NVFP4, remove async end_read return | Асинхронного unsafe end_read варианта нет в нашем старом fork; дополнительное подтверждение важности explicit fences. Native Nemo custom layer-head не равен generic aggregated read. |
| [#1104](https://github.com/simplexai-labs/PolyStrata/pull/1104) 789033f7ea6309eb37b0f3122dda3efa3d114978 | Больше pinned slabs, retention частично выделенного prefix при OOM | Пользователь 64GB + модель ~50GB; не увеличивать pinning слепо. Наш immutable mirror уже all-or-none и budget-driven, не подменять контракт частичным зеркалом. |
| [#1113](https://github.com/simplexai-labs/PolyStrata/pull/1113) a90141fca02469b24ed9be63f7c8f0d9a3cf0083 | Host RAM pressure guard и retention checkpoints | В нашем source есть Windows pressure/commit-aware end_read h_res release (engine.cpp:8732). Нужно реальное измерение RAM/commit, не считать retention безопасной по свободной VRAM. |
| [#1114](https://github.com/simplexai-labs/PolyStrata/pull/1114) f8c8fcc3ff59b38acf79219e8834f26f80579779 | Планарная packing/coalescing внутри generic stage_rest | Nemo private grouped MXFP4 кольцо устроено иначе; наше prefill-dma-batch уже реально снизило число API submissions, но весь PP2048 ~18,7GB H2D остаётся. Не считать coalescing экономией самих весов. |
| [#1119](https://github.com/simplexai-labs/PolyStrata/pull/1119) a192999d2fa48c23662acdf324c7dbb8f9e81cb8 | Четыре D2D snapshot буфера для отложенных cuda_agg save_layer D2H | Аналог идеи overlap, но использует generic cuda_agg buffer ownership, не Nemo layer-major residual. В 12GB новый D2D ring конкурирует с 798 slots. Наш bounded partial residual/stage loan дешевле по allocation envelope и должен пройти parity. |
| [#1121](https://github.com/simplexai-labs/PolyStrata/pull/1121) 836db3f66fcf29e389440dd68d032b9cd1ecd9f4 / [#1122](https://github.com/simplexai-labs/PolyStrata/pull/1122) 2fc74fb3f2060f6e7fe9b4799c73b26fdb028fb6 | NVFP4 fused SwiGLU activation + quant, 2-stage pipeline, atomic scatter | SM120 совместим по архитектуре GPU, **не** по MXFP4 codec/ungated sqReLU текущей модели. Atomic reduction может поменять порядок FP32. Не переносить kernel без нового exactness proof. Собственные fused-up/tile96 остаются codec-specific. |
| [#1126](https://github.com/simplexai-labs/PolyStrata/pull/1126) 4e0d042fe12ac221ffa335ec7ecec7e91ee9ac89 / [#1127](https://github.com/simplexai-labs/PolyStrata/pull/1127) 6839cb62e00dfe7b2f6f689cc91e3adf4c70e8c2 | Lazy KV compact metadata, canonical multi-segment graph key | Не исправляет наблюдавшийся 4757ms last_eval: отдельно измеренный graph record+instantiate лишь 0,599ms. Lazy graph keys требуют positional/state invariants; no silent topology reuse. |
| [#1130](https://github.com/simplexai-labs/PolyStrata/pull/1130) d16de800d6abe40ed649770e7dbf3d18006ab154 | DFlash2 causal block truncation, lazy early capture, occupancy grid key включает kernel ptr | Другая drafter architecture, не embedded MTP blk40. Полезный invariant: cached aliases привязаны к device+kernel/shape, не только device. |
| [#1131](https://github.com/simplexai-labs/PolyStrata/pull/1131) 1842c124d313f0750e2c2a5876f12e876e42fe5f | Guesses soft-reset, acceptance calibration, async wait accounting, clamp UB | Согласуется с HSD measuring actual cost + preserved request boundaries. Конкретный faulty adapt_nd/max_nd_next clamp отсутствует в нашем старом main.cpp; не портировать новые speculative policies поверх HSD admission. |
| [#1132](https://github.com/simplexai-labs/PolyStrata/pull/1132) bc1ce0015d0bfd75416f50f58091992274a9b1f9 | Exact grouped-vs-ungrouped test для 8×8 rows, Q4_K/Q5_K/Q6_K | Не MXFP4 Nemo, не выполнялся здесь. Принцип проверки применим к нашему wide8: token IDs и full logits прежде speed claims. |

Вывод: latest upstream работа подтверждает тот же фундамент (bounded transfer, topology-safe asynchronous scheduling, rollback correctness), но не даёт готового Mistral5 SM120 400/10000 на RTX5070. Главный перенос — доказуемые guards, а не проценты чужих таблиц. Подготовленные source paths/measurement checks остаются экспериментальными до собственного runtime измерения владельца.
