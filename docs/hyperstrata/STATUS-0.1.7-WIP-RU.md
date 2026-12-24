# HyperStrata 0.1.7-dev — текущая итерация после полного A/B, не доказанный PERF400

Вход: REAL-AB-FULL-0.1.7-RU.md, 72 фактических запроса. 400 committed decode и 10000 fresh prefill не достигнуты в последнем измерении; выбранные runtime paths не считается доказанным ускорением без нового отчёта.

## Шесть отдельных глубоких исследований

- Strata: REAL-AB-STRATA-3.md — точная длинная layer-major обработка, заем хвоста dedicated stage для FP32 residual и физическая remapping без смены logical selection.
- Colibri: REAL-AB-COLIBRI-3.md — частичный residual fallback, защита владельца памяти, реальный fingerprint резидентных экспертов для разбора непаритетных результатов.
- Basalt: REAL-AB-BASALT-3.md — точный MXFP4 tile96, физический SM120 capability/occupancy check, bounded BasinKV scratch, а также объяснение, почему старый bitonic indexer не применяется при BasinKV.
- Magnitude: REAL-AB-MAGNITUDE-3.md — HSD8 dense-open-block prototype, seven exact prefix checkpoints, отличает фактические committed tokens от proposals, ограничивает область применения.
- PolyStrata: REAL-AB-POLYSTRATA-3.md — реальные placement/fingerprint, same-binary control, optional PCIe link samples, строгая квалификация, исключение неактивного индексера из BasinKV trial.
- llama.cpp: REAL-AB-LLAMA-3.md — полный head finite guard на поддерживаемом CUDA path, корректность sampler/bias/temperature, сохранение владения и rollback; анализ текущих upstream решений.

## Ключевые бюджетные изменения

32K previous measured 48.317GB residual H2D и 47.109GB D2H (включая initial upload 1.208 GB). При полном успешном lease потенциально устраняется ~94.218 GB повторного двунаправленного обмена. При отказе stage lease partial fallback сохраняет 8192 rows и исключает расчётные ~23.55GB. 32K требует ~720 MiB stage tail после двух original halves и четырёх existing scratch packs; исходный stage сохраняет логический набор экспертов, физический размер уменьшается. Никаких дополнительных GB VRAM не выделяется; возможны дополнительные подгрузки весов и изменение группировки суммирования, поэтому сравнение output IDs/actual path counters обязательно.

HSD8 — отдельная экспериментальная стратегия только с заранее выделенными полными F32 состояниями и dense compact checkpoints, без снижения context/precision. Не расширяет sparse verification незаметно. По достижении границы плотного resident KV может перейти на scalar; полноценный TG2048/long-context target ещё нельзя считать решённым. Отдельно требуется измерить реальные принятые rows, время proposer/verifier/rollback, VRAM/cache membership.

Никаких моделей, GPU probes, runtime tests или benchmark разработчиком не запускалось. Сборка не является обещанием Windows runtime или отсутствия всех дефектов. Отправка рабочего варианта только по разрешению владельца (который сам измеряет свой RTX 5070).

### Отдельные safety/qualification меры

- Механизм bitonic реально не достижим в включённом BasinKV; новый candidate builder rejects такой несовместимый профиль. Не выдавать n_top сортировку стандартного indexer за acceleration собственного BasinKV.
- Basin score/work compact и tile96 — самостоятельные экспериментальные кандидаты. Условный расчёт освобождённых score/work 179,906 MiB для ожидаемой геометрии 16 heads ×256, не доказанное увеличение доступной физической VRAM. Gauge показывает реальные suballocations, а не паспортную величину.
- Wide8 может потребовать отдельного фиксированного contiguous memory-control без --vram-pool. Builder создаёт новый контроль и прямо фиксирует изменённую memory policy; исходный конфиг не переписывается, контекст, весовая точность и reserve сохраняются. Результат с другим placement не автоматически квалифицируется.
- Same-binary diagnostic + optional focus + fixed placement (по исходному отчёту) отделяет совпадение ID от разницы engine version; режим diagnostic не даёт performance promotion. nvidia-smi link sampling опциональный, не подставляет максимальный PCIe rate, если реальный negotiated link неизвестен.
- По свежему PolyStrata PR1105 выявлен имеющийся у нас риск незавершённого memset при частично неудачном VMM map. Deferred initialization и fence before rollback исправляют гонку без скрытой смены memory budget; stage arena не обнуляется сверх прежней семантики.
- В источниках Magnitude найден конкретный следующий путь: F32 innovation/key/decay tape для recurrent GDP вместо множества полных snapshots. Для условного DK=DV=128/P=3 и 7 записей расчёт ~1,329 полного state эквивалента вместо 7 (~5,3× меньше именно recurrent части), но новый способ restore должен точно повторять original recurrence, включая rounding и state/KV boundaries. В 0.1.7 выбран полный snapshot HSD8 для простоты корректности.

## Компиляция 24.12.2026

CUDA 12.9.86 SM120, GCC 14.2, Release Ninja, STRATA_BUILD_TESTS=OFF. Первичная 205/205; после окончательного freeze повторная CUDA compile 4/4 и финальная интеграционная 36/36, 0 ошибок, 0 host warnings и 3 CUDA warning diagnostics в последнем инкременте (предшествующие CUDA compilation logs содержат унаследованные предупреждения). CPU vision 16/16, CUDA vision17/17; финальные dry-run всех трёх деревьев: no work to do. Source-only, not Windows/runtime qualification.
