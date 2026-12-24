# Astra 4: Unified Memory & Expert Streaming — HyperStrata 0.1.9

## Реальный bottleneck (четыре пользовательских native-matrix JSON)

Числа ниже принадлежат именно предоставленным отчётам, не новым замерам. В первом отчёте 23.12 — 48 rows; 24.12 19:11 — 72; 19:59 — 72; 20:12 — 36. Последний B1 HSD8 не достиг рабочего запуска, а 19:59 в B1 отсутствовали поля stage-loan: нельзя считать эти данные проверкой stage loan, HSD8, 400/10000 или новых экспериментов.

Из B1 19:59, tg-2048 (все 2048 output IDs; decode rate считает 2047 после первого токена):

| trial | decode tokens/s (committed after prefill) | CPU routed uses | GPU routed uses | expert H2D bytes | swap D2H bytes |
|---|---:|---:|---:|---:|---:|
| 1 | 64.23 | 347939 | 225221 | 7593787392 | 7591062768 |
| 2 | 80.69 | 133838 | 439322 | 2075590656 | 2075759568 |
| 3 | 86.20 | 18404 | 554756 | 2058878976 | 2059046528 |

Первые два отчёта 24.12 имеют ту же закономерность: сильное различие CPU/GPU route placement после первых запросов при том же количестве slots. В 19:11 trial2 B1 tg-2048 H2D 2.269446 GB, D2H 2.269631 GB; trial3 — CPU 18088 / GPU 555072. Не смешивать trial1 19:11 с полным decode: там остановка после 860 токенов. Cache hit ratio не является долей действительно resident weights. В 19:59 все 798 slots на старте не означают одинаковый набор experts/trades; смотреть точные fingerprints и output IDs.

**Разбор объёма:** trial1 ~7.59 GB в каждую сторону за 31.872 s, то есть примерно 0.238 GB/s/направление по всему decode. Это большой объём повторных копий (~3.71 MB H2D и столько же D2H на committed token), но НЕ насыщение номинального PCIe 5 x16: низкая усреднённая скорость совместима с многочисленными короткими stalls/копиями/CPU branch. Для 400 tokens/s при той же интенсивности было бы ~1.48 GB/s/направление; значит, только сокращением общей полосы пропускания 4× не объяснить и не гарантировать.

**CPU bandwidth:** native copied payload одного эксперта = 3342336 B (H2D 7593787392/2272). Trial1 ~169.98 CPU expert uses/committed token → порядка 568 MB raw weight work/token, если один raw payload прочитан на каждое применение. Это оценка логического чтения, не measured DDR traffic: повторное использование/cache/packing изменяют физические байты. При 400 tokens/s эта оценка составляет ~227 GB/s, больше даже 96 GB/s теоретического dual-channel DDR5-6000. Trial3 ~8.99 CPU uses/token → ~30 MB/token (~12 GB/s при 400). Поэтому определение нужных resident experts и уменьшение критических ожиданий важнее, чем бесконечные swaps или фальшивое суммирование throughput.

**Prefill 32K:** 19:59 trial2 native counters 48.316907520 GB residual H2D (включая начальные embeddings), 47.108984832 GB D2H, 21.427716096 GB expert H2D; 19:11 trial2 residual те же, H2D weights 21.334130688 GB. Из них 94.217969664 GB — повторные residual roundtrips между слоями. Это отдельный bottleneck (устранение уже в P0 resident/partial/stage loan, ровно FP32 original residual; новая memory policy не переопределяет этот путь). При отношении к 32767 строкам и 10000 rows/s — примерно 28.75 GB/s суммарного residual traffic, без expert streaming. Запрошенная цель пока не измерена.

## Три новые обратимые native paths

Все **opt-in**. Допускаются только SM120, native CUDA, Nemo 40 target blocks/28 routed blocks, 512 experts/top10, единая raw MXFP4 trade geometry, действующий исходный pinned mirror с backing каждого cold expert, single sequence/no split/no batch/no draft/no freeze/no lock/no HEP/cold LUT/pool host tier/card-far. GPU VMM pool исходного текста не запрещается сам по себе; его budget и placement не изменяются. В любой неподходящей конфигурации остаётся прежний путь. Изменение cache placement может отличаться по численному порядку CPU/GPU вычислений, поэтому нужно user parity qualification; алгоритм router, выбранные experts/weights, context и raw representation **не менялись намеренно**.

### 1. Elastic exact mirror (HYPER_HMS_ELASTIC_MIRROR=1; feature elastic-mirror)

Исходная схема: промоция cold эксперт → H2D; outgoing resident без mirror → D2H в spare; входящий host slot после публикации возвращается spare после fence всех читателей. При повторном вытеснении того же веса D2H и fence повторяются. Предыдущий retain-mirror держит лишь 32 tickets без extra tensor allocation. Immutable-mirror дублирует всё изначально resident (~2.54 GiB при 798 slots) или отказывает целиком.

Новый путь не требует полного immutable mirror:
- До 1 GiB дополнительных reusable pinned host slots (при stride ~3.34 MB около 321 slots, **верхняя оценка**, не фактическая аллокация), piece ≤32 MiB; можно взять меньше при headroom. Не меняет GPU slots/reserve/initial placement. Отказ при <16 extra slots, floor max(4 GiB, configured host floor), physical + commit guard per piece, cudaMemGetInfo проверяет не съела ли pinned mapping текущий device reserve. Никаких extra D2H для первоначального заполнения.
- Полностью завершённая промоция может сохранить уже существующее immutable-by-content host backing, а не переиспользовать его для другого веса. Допуск удержания пока остаётся обычный запас spare slots для follower. При последующем вытеснении resident с действительным retained ticket host mirror остаётся: D2H излишен. Не копируется второй раз тот же raw вес, не делается новый численный формат.
- В редком исчерпании spares выбирается donor среди действительных still-resident backing; приоритет освобождения hottest resident (наименее вероятно скорое вытеснение), иначе age. Никогда не отдаётся единственная копия cold expert. Сохраняется старый readers fence, а follow() больше не делает recycle fence для retained source. Стабильные pointer/ticket ownership, все blocks до публикации принадлежат rollback RAII, destructor освобождает после retire.
- Gauge hp_*_hms_elastic_capacity_bytes = actual installed pinned reserve; **не доказательство** ускорения. hp_*_hms_elastic_saved_d2h_bytes и hms_elastic_trades растут только при публикации завершённого swap, у outgoing был валидный retained backing. Отдельно hms_mirror_retained/reclaimed/reused. Потенциально сокращаем значительную часть повторных 7.59 GB, но доля неизвестна до реального теста и нельзя списывать всё на эту ветку. При слишком низкой RAM/WDDM admission отказ сохранит базу.

### 2. Prompt-conditioned cache seed (HYPER_HMS_PROMPT_SEED=1; feature prompt-seed)

Использовать **реальную статистику маршрутов текущего успешно завершённого свежего target read**, а неугаданные очередных routed IDs. Исходная реализация follow() формирует recent_ по decode history, prompt reads не обучают ordinary recent_ — не всегда ранний profile совпадает с текущей задачей. Existing prompt-restore ранжирует только освободившиеся cache slots после loan; новый predictor работает также с обычной read без loan.

- В read() только outer successful target read n>=64, не co-read/draft/split. Разница use_ counters проверяется per expert <=n, per routed layer <=n*top-k; aborted read prediction не публикуется. Separate predictor score=normalized prompt frequency×32, а **actual recent_, use_ и saved profile counts не меняются**. Не считать fabricated pseudo-count за реальные пользования. Это whole-read observation, не tail-only; предсказание не гарантирует совпадение с будущим ответом.
- Следующие до 16 написанных токенов, max 128 promotions, не более 8 существующих free swap tickets за follow() call. Отдельный rank pass на actual recent_ + bounded-decaying predictor. Пары с неположительным gain по prompt prior не получают predictive attribution. Только реальные legal swaps; затем обновлённый resident/coming map и исходная ordinary ranking на оставшиеся tickets. No new GPU allocations, no forced synchronous warm-up, no routing/probability modification. Prediction aging даже когда очередь занята; clear на reset/bind/load_state/new read/resize.
- hp_pre_hms_prompt_seed_reads — validated completed observation. hp_*_hms_prompt_seed_completed — completed publication выделенных predictive-ranked trades, не causal доказательство, что они уникальны относительно обычной адаптации, и не count accepted guesses. Если prompt predicts poorly, feature может ухудшить скорость/численную parity — сравнение отдельным arm.

### 3. Duplex voluntary expert swaps (HYPER_HMS_DUPLEX_SWAPS=1; feature duplex-swaps)

В stock follower после st_ last-reader fence D2H outgoing → H2D incoming **оба** в одном swap_st_. Для разных expert slots последовательность искусственно связывает направления. Новый путь при двух или более async copy engines, no HEP, no full immutable, pinned source и действительном outgoing spare:
- Dedicated nonblocking swap_out_st_ только D2H; wait original freed event → copy → own per-ticket evicted event. Существующий H2D stream ждёт evicted и overwrite того же slot только после этого. Следующий D2H другого slot потенциально перекрывается с предыдущим H2D. Same pair never overlaps itself. Existing kSent/done downstream обоих transfers; публикация, slot lifetime, VMM ownership сохраняются.
- On failure independent stream retired before reporting; destructor joins follower, drains and frees both streams and all events. No HEP timing mixing, no changed cache routing, no layer-level WDDM ahead (исторически per-layer copy events могут ухудшать Windows). Перекрытие зависит от real driver copy scheduling; наличие двух copy engines — admission, не измерение.
- hp_*_hms_duplex_trades + hms_duplex_bytes — completed two-direction dependency chains and actual payload bytes, не измерение overlap. NVTX при HYPERSTRATA_NVTX=1 помещает transfer enqueue work в labeled range без additional GPU barrier. Если elastic/immutable устранило D2H в части trades, duplex может не иметь активности; первоначально проверить отдельные arms.

## Проверки и ограничение

No user model, benchmark, GPU probe or tests executed. Linux production compiler syntax-only for engine.cpp/main.cpp exited 0; Windows runtime paths and speed remain user-run. Через perf400-candidate доступны отдельные elastic-mirror, prompt-seed, duplex-swaps; не смешивать elastic с retain/immutable, duplex с full immutable. Сначала измерить каждый, затем совместимую комбинацию, та же config precision/context/threads, actual native source marker + receipt; IDs/probability parity обязательны. Сравнить per-trial resident fingerprints, CPU/GPU routed uses, actual H2D/D2H, predictive completed counters, capacity gauge, p95 committed token gaps and unscored overlap trace separately. Не менять active config автоматически.

SSD multi-volume: existing verified split-I/O path уже требует byte-identical verified ranges и подтверждённые independent physical devices. Присланные отчёты не дают доказательства второго NVMe и не показывают, что steady decode ограничен чтением SSD: модель в RAM (~47–50 GB RSS), основная работа CPU/GPU/PCIe. Поэтому не вводить RAID, unified managed memory oversubscription или автоматическую перекладку моделей без evidence; новый mirror/predictive/duplex работает с текущими raw data и размещением. 400/10000 остаётся целью, не результатом.
