# Strata — третий глубокий аудит: устранение 32K residual spill

24.12.2026, фактический вход `hyper-matrix-20261224-191115.json`, 72 строки, 36 A/B пар, 6 загрузок, RTX5070 SM120 12GB/driver621.47, 15 threads, context 262144, prompt-batch2048, no MTP. Эта работа не является замером: не запускались тесты, модель, GPU-пробы или benchmark. Синтаксические compile-only проверки выполнены. Чужой движок/код или веса не импортировались.

## 1. Полный новый A/B, а не только красивый случай

Медианы A→B1 (размер 3 в каждом плече):

| Кейс | PP ток/с A→B1 | Decode ток/с A→B1 | Пары output IDs совпали |
|---|---:|---:|---:|
| startup-62 | 50,32→52,24 | 50,86→56,58 | 3/3 |
| short-19 | 83,85→84,63 | 61,12→62,32 | 3/3 |
| short-62 | 112,52→113,65 | 84,03→83,54 | 2/3 |
| boundary-65 | 229,52→228,49 | 86,91→86,39 | 1/3 |
| pp-512 | 1065,56→1073,22 | 94,56→94,73 | 3/3 |
| pp-2048 | 1920,30→1964,26 | 82,30→82,36 | 1/3 |
| pp-8192 | 2321,93→2470,76 | 91,22→83,86 | 3/3 |
| pp-32768 | 2166,24→2170,80 | 90,91→80,13 | 3/3 |
| tg-256 | 1042,98→1038,77 | 77,27→85,47 | 2/3 |
| tg-1024 | 1036,44→1067,61 | 79,67→81,69 | 3/3 |
| tg-2048 | 1058,73→1077,82 | 65,71→78,67 | 1/3 |
| prefix-512 | 55,87→56,56 | 67,57→74,01 | 2/3 |

27/36 output hashes совпали; 9 не совпали, хотя начальная ёмкость экспертного кэша 798/798 во всех 3 повторениях. Это не доказывает одинаковый состав динамического кэша. Probability probe (4 отдельно измеренных full-logits steps) совпал в сохранённой точности, но не отменяет mismatch timed GEN. `tg-2048` содержит EOS до полного бюджета, поэтому медиана полной серии не квалифицирована. `nemo-idx-bitonic` запрошен, не активирован. `mxfp4-compact-grid`, `prefill-dma-batch`, `prefill-compact-scratch`, `prefill-resident-residual` реально активировались. Native gate FAIL и цели FAIL. Причинность отдельных изменений в составном arm пока не установлена.

На B1 pp8192 каждый реальный `hp_pre_nemo_resident_residual_rows=8191`, `residual_dtoh_bytes=0`, H2D 301,953,024 bytes (embedding), avoided = 23,552,335,872 B. Total extra scratch capacity 301,989,888 B = 288 MiB, то есть 4 дополнительных 2048 packs при HC3 36KiB/token; net compact_scratch 393216 B. PP wall p50 лишь +6,4%, несмотря на устранённые scheduled transfers; это **не гарантия** большого выигрыша на 32K: копии и вычисления раньше перекрывались, плюс placement/другие flags могли повлиять.

На B1 pp32768 каждый раз layer-major reads=1, rows=32767, grouped layers=448 (28 MoE ×16 packs), residual tier не активируется: all-or-none capacity. Реальная таблица:

| Trial | PP tok/s | Expert H2D bytes (в т.ч. swap) | H2D calls | Residual H2D | Residual D2H | CPU routed uses | GPU util |
|---:|---:|---:|---:|---:|---:|---:|---:|
|1|2211,64|21 638 283 264|6474|48 316 907 520|47 108 984 832|17787|94,31%|
|2|2067,18|21 334 130 688|6383|48 316 907 520|47 108 984 832|18400|96,28%|
|3|2170,80|21 457 797 120|6420|48 316 907 520|47 108 984 832|17908|94,76%|

Резидентных routed uses median 1,030,855, streamed 8,126,118, CPU 17,908. Обычная H2D-передача экспертных слэбов ~6383–6474 uploads, 3,342,336 B/слэб, ~228–231 upload/28 layer в среднем. Это **не peak working set**, и некоторые H2D могут быть swap или повторными. 32K residual transfers ≈95,426 GB вместе, из которых unavoidable embedding 1,207,922,688 B. Итого 94,218 GB потенциально избегаемых scheduled copies (39 переходов ×2 направления ×32767×36864). На прежнем 32K времени ~15,1 s это не доказывает чистый PCIe bandwidth, только объём. Старая формула при target 10000 (3,2768 s): ~21,3 GB/s H2D (weights+residual) и ~14,4 GB/s D2H; после полного удержания residual при неизменных expert uploads — ~6,9 GB/s H2D и 0 D2H residual. Duplex направления не надо складывать и сравнивать с однонаправленным peak. GPU utilization 94–96% означает ещё существенную arithmetic/attention стоимость; нельзя экстраполировать линейно до 10k.

## 2. Только актуальный Strata: подтверждённое решение и его границы

Повторно сверены `git ls-remote` и GitHub API: main остаётся [b931c30634583e5db46bb8ef95433b13d588c249](https://github.com/Niko1221/Strata/commit/b931c30634583e5db46bb8ef95433b13d588c249), актуальная исходная 0.2.41/0.1.93, MIT ([LICENSE](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/LICENSE)). Базовый полный аудит с источниками [REAL-AB-STRATA-2.md](REAL-AB-STRATA-2.md) остаётся действительным; новая проверка находится в отдельном отчёте. Не путать legacy `nc_engine.cu` и shipping ncx.

- В ncx [pp_begin L3227–3288](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/nemochonk/ncx/ncx_main.cu#L3227-L3288) распределяет уже выделенный GPU pool между row scratch и staging. [L3327–3397](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/nemochonk/ncx/ncx_main.cu#L3327-L3397) строит static descriptors resident и off-card групп для каждого MoE слоя; целый FP32 residual и route arrays super-batch живут на GPU. [prefill_super L3568–3707](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/nemochonk/ncx/ncx_main.cu#L3568-L3707) упорядоченно делает mixer по packs, потом все экспертные группы с двойными событиями ready/consumed и наконец shared/latent up. Это одновременно избегает повторной загрузки weights и host-residual spill. Но тот код временно перезаписывает hot slots, требует точного restoration, использует другой codec и static all-cold staging. Не импортирован.
- [Issue #10480](https://github.com/Niko1221/Strata/issues/10480) на RTX4080 16GB показал 32K bench ~5272 контра ~3193 при `NCX_PP_LM=0`, expert transfers 50,5 vs166,7 GiB; сервер на patched path ~3150→4647–5113. Это авторские измерения для другого железа и packed model. [ncx_serve.inc L778–790](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/nemochonk/ncx/ncx_serve.inc#L778-L790) всё ещё делает 4096 checkpoint clamp; HyperStrata доказал native layer-major 32767 rows в одном read, поэтому устранение этого чужого clamp уже не наш bottleneck.
- Свежий [Issue #11303](https://github.com/Niko1221/Strata/issues/11303), опубликован 23 декабря, сравнивает stock 0.2.41 и изменённый Volta stack на V100 32GB, PCIe3 x8 ~6 GB/s. Автор 45K prefill 62,78→46,5 s после `serve layer-major` и далее 35,2/29,6/24,9/22,1/21,93 s после разных kernel/other изменений. Не переносить cumulative gain sm70 на sm120; главное подтверждение — уменьшать повторные межуровневые перемещения, а не считать общую модель kernels magic.
- Прямой антипример: [Issue #10519](https://github.com/Niko1221/Strata/issues/10519), [v0.2.36.1 fix 5e99cab09d](https://github.com/Niko1221/Strata/commit/5e99cab09d) — pooled staging восстановил не все overwritten entries на cancel/reset/prefill-only, следующая генерация становилась garbage. Поэтому наша новая аренда **только временного streaming stage tail**, никогда hot resident expert slots; обе карты идентичности logical/physical раздельны, оба streams fence до и после. `pp_begin` в ncx выделяет heap/row arena — здесь используется существующая allocation, никакого дополнительного VRAM allocation.
- [Strata NEMOCHONK model guide](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/docs/NEMOCHONK.md) сообщает 40 блоков, 28 MoE, 512 експертов top10, latent768, FFN4096. В новой реальной матрице `47,108,984,832/(32767×36864)=39` дополнительно подтверждает 39 layer transitions; не полагаемся на nickname модели при допуске коду.

## 3. Реализованный native аналог: logical/physical remapping stage tail

Новая **`prefill-residual-stage-loan`** (`HYPERSTRATA_NEMO_RESIDUAL_STAGE_LOAN=1`) требует предыдущие `prefill-compact-scratch`+`prefill-resident-residual`, no draft, dedicated non-lent stage, обычный single-GPU CUDA SM120/one sequence/one text read без images, pass, co-read, capture, HSD, snapshots. Проверяем geometry 512, latent768, 4096 FFN, top≤10, реальные up/down MXFP4 и пригодный grouped pipeline. `Engine::read` перед embedding вычисляет недостающую ёмкость; virtual `borrow_prompt_residual_stage(floats)` возвращает достаточный диапазон или nullptr до любого нового состояния. Guarded fallback `prefill-partial-residual` от агента memory оставляет полный префикс имеющегося scratch resident без займа. Все flags opt-in; старая baseline не меняется.

Размер stage arena из прошлой настройки 1664 MiB, ограниченный 512×3,342,336=1,711,276,032 B. Из новой матрицы известна ёмкость scratch 8192 rows (+ ещё первые два r_ halves 4096). Для 32767 grouped rows недостаёт 20479×36864=754,937,856 B. 226 слотов ×3,342,336=755,367,936 B закрывают это (padding 430080 B), **286 физически доступных слотов** остаются. Допускается lease только если `physical >= max(256,ceil(logical/2))`; при большем запросе честный отказ и partial/host fallback. Ноль дополнительного device malloc и ноль изменённых resident expert slots. Ring tail диапазон `[physical*stride, logical*stride)` недоступен ни одному weight DMA до release. Сохранены full context, FP32 HC3, model/weights, KV precision, запрос/выход. Экспертная geometry устанавливается и проверяется при actual load.

### Как сохранён выбор экспертов

Раньше простое уменьшение `gqa_stage_slots_` изменило бы `sc.resize(...)` и переслало часть раньше GPU маршрутов на CPU (другие rounding). Так не сделано. `gqa_stage_slots_` и `stage_slot_exp_` остаются прежней логической ёмкости; обычный LRU/benefit selection/`s_slot_`/routing/CPU partition **не меняются**. 512 логических слотов не означают 512 физических. После штатного выбора и формирования stream groups, отдельный физический LRU на укороченной части ring remaps каждый chunk's up+down descriptor offsets, по immutable `(layer,expert,pinned source address,bytes)` tags. Для typical pack, где весь selected set помещается физически, сначала резервируются все его existing hits, затем копируются misses без вытеснения будущего hit. Pageable source повторно используется только в границах того же pack после запланированной собственной копии. Никакого silent CPU spill или route drop.

Если выбранных experts больше 286, это не означает невозможность аренды: последовательность существующих grouped descriptor chunks исполняется с physical slot reuse. При матрицах в одном chunk >physical cap граница разбивается на две группы без потери expert set, в прежнем порядке. Это может изменить ассоциацию FP32 reduction **только при таком split**, потому требует separate output/probability parity и отдельного счётчика; не объявляется bitwise guaranteed. В пределах прежней формы chunk сохраняется арифметика, только адрес weights и число копий другое. Если shape/cap admission не подходит до запуска, возвращается nullptr. Enqueue errors не проигрываются молча другим алгоритмом.

### Ownership, fences, и измеряемые издержки

`borrow` синхронизирует основной и copy streams до публикации аренды; очищает прежние карты logical/physical тегов. Новые host-side физические descriptors формируются полностью до одной H2D отправки. Два разных физических slot в wave не пересекаются; checked offset/slot bounds + packed payload <=stride. При повторном использовании физического slot, который был потреблён ранее в этом pack, copy stream ждёт событие завершения main consumer, копирует только нужные misses, queue ready event; main stream ждёт ready. Copies disjoint from earlier consumers не ждут их, чтобы оставить overlap. Существующий batched DMA сохранён для ≥2 pinned transfers в wave (без объединения пересекающихся destinations). `release` по RAII вызывается на successful read, отмене, исключении, prefill-only; ждёт оба streams, очищает обе карты тегов и stage LRU. Если ошибка синхронизации, staging запрещается для будущего доступа вместо выдачи stale bytes за веса. No reuse borrowed tail as expert until retired. Это осознанно отличается от опасной deprecated borrowed-hot overwrite схемы upstream.

Новые диагностические счётчики: `hp_pre_nemo_residual_stage_loan_bytes`, `..._rows` — completed full-resident loan usage, `hp_pre_nemo_resident_residual_avoided_bytes` — точная scheduled residual разность; `hp_pre_nemo_stage_loan_pressure_calls` — выбранный набор превышал physical capacity, `..._split_chunks` — actual new reduction boundaries, `..._uploads` — фактические payload copies, `..._logical_misses` — логическое количество прежнего LRU, `..._fenced_waves` — added slot reuse waits. Actual expert H2D/H2D count, streamed/CPU route counters остаются отдельно. Нельзя приравнивать 286 slots к доказанному максимуму active experts по среднему 228; новая реальная матрица покажет цену extra copy/pressure.

## 4. Следующий измеримый шаг, без выдуманной скорости

Полный fresh 32768 native matrix на ПК владельца, кандидаты отдельно: (i) base legacy, (ii) compact+resident, (iii) +partial fallback, (iv) +stage-tail-loan. Для clean comparison одинаковые model/config/threads/placement, prompt_id_hash/выходные IDs, probability steps и all actual row/length budgets. 8K loan не нужен, 32K именно тот кейс, где должен быть positive stage loan rows и 0 residual D2H; если pressure/split/extra copy уничтожает выигрыш, не применять. При несовпадении output IDs — не qualified. Сохранить время/TTFT, actual htod_bytes, physical/logical counters и GPU/CPU resources. `tg-2048` с ранним EOS следует повторить с другой зафиксированной prompt variant согласно уже существующей native gate. Не требуется менять 262144 context/vision/GGUF или precision. 400/10000 остаются целями; без аппаратной квалификации они не достигнуты и не обещаны.
