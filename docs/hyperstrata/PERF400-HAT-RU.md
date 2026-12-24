# PERF400: реальные метрики и безопасные профили HAT

Цели владельца: 400 generated decode tok/s и 10 000 fresh prefill tok/s с NemoChonk 95B-A7B MXFP4 на RTX5070 / 64 ГБ DDR5. Это цели **не измеренные результаты**. Ускорения в коде пока экспериментальные. В текущем цикле модели, пользовательский Windows, тесты, hardware traces и A/B не запускались.

## Что стало измеряться

Нативный solo GEN / GENI добавляет к прежней строке DONE опциональные строго числовые поля `hp_v=1 ...`. Старые позиционные fields и protocol остаются прежними. Источник — реальные накопительные counters и monotonic native clocks, snapshots до и после prefill, до и после decode. Счётчики батчей/слотов или запросов с несколькими нативными continuation не приписываются одному запросу.

- `native_generated_tokens` / `native_decode_ms` — произведённые моделью токены, включая reasoning и возможный EOS, без отброшенных драфтов, без server-injected IDs. Время native decode от входа в генерацию до последнего вывода; не TTFT и не wallclock всего HTTP запроса. Для менее двух токенов rate отсутствует. `native_committed_tokens_per_s` использует это значение; отдельный счётчик HSD retained target rows не является output TPS.
- `fresh_rows` и `reused_rows` — реальные native DONE read и reuse. Fresh prefill rate = свежие rows/native prompt wall-time. Vision rows отделены флагом и не входят в текстовый qualified benchmark. Нативный prompt wall-time включает фактическую подготовку/resume, не включает дальнейшую настройку перед decode. Частичные работы не признаются квалифицированной выборкой.
- `queue_to_first_engine_token_ms` измеряется сервером, включая очередь, но не полный frontend/network; `client_ttft_ms` в native записи не выдумывается. Локальный A/B отдельно меряет приход первой content/reasoning SSE строки через HTTP.
- `mtp_offered`, `mtp_accepted`, доля принятых; HSD `verified_rows`, `kept_rows`, `batch_rounds`, `batch_fenced` различают вычисленные и удержанные target rows. Ни один rejected draft не считается output.
- `prefill_work` / `decode_work`: выполненные expert picks, stage cache counts, фактически учтённый экспертный H2D payload (`htod_bytes`, включая Nemo stage transfers) и follower D2H payload (`hms_swap_d2h_bytes`), HMS mirror retention/reclaim/reuse и rank/restore counters. Это **не все** фактические PCIe транзакции мира: не включаются неучтённые протокольные байты, KV, служебные дескрипторы, трафик других процессов, работа вне двух фаз. Суммарный traffic или GPU kernel time без фактических измерений — null, а не wall minus CPU.
- Existing host spans `cpu_ms`, `route_wait_ms`, `stage_wait_ms` не суммировать в wall-time (перекрываются). Новый Nemo CPU span `nemo_cpu_work_ms` / `nemo_cpu_work_calls` появляется только при точном `HYPERSTRATA_PERF400_TELEMETRY=1` — измерение host cold-expert call sites без нового GPU fence. Группированные CPU routes/weight passes — счётчики фактических микрогрупп, не оценка RAM bandwidth; один обычный decode row их не использует.

JSON: `GET /metrics` -> `requests[0].perf400`, `perf400` (ограниченная выборка последних 60 text requests текущего поколения, buckets по фактической fresh length); `GET /v1/telemetry` -> `perf400`; `GET /v1/status` -> `perf400_last`; в OpenAI terminal chunk есть прежний `timings` и дополнительный `timings.hyperstrata_perf400`. Anthropic/Responses wire formats не менялись. В Prometheus добавлены nullable `strata:perf400_last_*` gauges. Отсутствие метрики не заменяется нулём/установленной целью. Наблюдение production workload не равно A/B; не выбирает kernel по памяти, util или случайным коротким запросам.

## Профили, которые можно создать позже

Команды ниже — инструкция, **не запущенные команды**. Сборка новой экспериментальной версии и пользовательские замеры остаются отдельным шагом. Использовать текущий рабочий baseline JSON с абсолютным cwd, одним CUDA device, `arch=nemochonk`, теми же физическими GGUF, tokenizer, mmproj, context, threads, precision и явным expert-profile. Native запускается новым HyperStrata, исходный JSON не редактируется.
Менять opt-ins по одному, после успешных измерений — совместимые комбинации. Все действия ниже локальные, без загрузки модели на внешний сервис.

Пример отдельных кандидатов (CMD из корня проекта):

~~~bat
hyperstrata.cmd perf400-candidate --config D:\Models\baseline.json --output D:\Models\perf-prefill.json --enable prefill-waves --pipe-rows 128
hyperstrata.cmd perf400-candidate --config D:\Models\baseline.json --output D:\Models\perf-hms.json --enable retain-mirror --enable rank-nowait --enable prompt-restore
hyperstrata.cmd perf400-candidate --config D:\Models\baseline.json --output D:\Models\perf-hsd.json --enable hsd-batch --enable cpu-grouped --enable verify-rows --enable prefill-waves --pipe-rows 128
~~~

`--enable` можно повторять. Только выбранное активируется; команда пишет новый файл исключительно, не запускает ничего. Число pipe rows 128 — выбранный эксперимент, не автоматически измеренный оптимум. `--cpu-timing` — дополнительная диагностика host CPU span (не sync profiling). Базовые лимиты памяти и контекст остаются прежними. `perf400_trial.native_eligibility=unknown_not_executed` до будущего native запуска.

| Feature | Реальный opt-in | Условия / ограничения |
| --- | --- | --- |
| cpu-grouped | HYPERSTRATA_CPU_GROUPED_VNNI=1 | x86 AVX2/FMA/F16C + AVX-VNNI-INT8, подходящая сборка и слои Nemo MXFP4 768×4096; обычно >=2 rows, иначе baseline |
| prefill-waves | HYPERSTRATA_HGC_PREFILL_WAVES=1, STRATA_NEMO_PIPE_ROWS=64..8192 | CUDA SM120 fresh >=64, один sequence, main layers, без recording/co-read/split; embedded MTP weights сами по себе не запрещают fresh path |
| verify-rows | HYPERSTRATA_HGC_VERIFY_ROWS=1 | только вместе с явным hsd-batch; grouped target numerics отдельно требуют квалификации |
| retain-mirror | HYPER_HMS_RETAIN_MIRROR=1 | подходящий существующий host mirror, обычные follower swaps, нет split/batch/card-far; не создаёт новый неограниченный pinned mirror |
| rank-nowait | HYPER_HMS_RANK_NOWAIT=1 | только async expert rank path; не работает при frozen placement |
| prompt-restore | HYPER_HMS_PROMPT_RESTORE=1 | только explicit no-MTP, успешное fresh read >=64, actual prompt VRAM give/return path, без split/batch/block guessing |
| hsd-batch | --hyper-hsd-batched | native checks: static FP16-hot BasinKV, window 4, F32 recurrence snapshots, embedded MTP, --no-graphs, --lookup 0, STRATA_FREEZE_EXPERTS=1; greedy-only eligible rounds, bounded rollback scratch, scalar fallback where fenced |
| HKS | --hks-profile FILE -> HYPERSTRATA_HKS_PROFILE=... | только профиль, который реальный HKS qualifier создал для точного impl/GPU UUID/driver/shape; native проверяет каждую eligible key |

HSD меняет только необходимые параметры drafting/window/freeze/no-graphs, **не** выбирает новый cache/precision вместо владельца. Он требует заранее заданный static BasinKV. Нельзя совместить hsd-batch с HMS follower/rank/restore в одном кандидате: frozen layout не даёт им работу, prompt restore вообще не поддерживает MTP. Для них отдельный no-HSD profile с unfrozen experts. HGC verify optional independent. HKS kernel profile не означает, что каждая shape реально встретилась. Feature activity в будущих A/B записях: observed / not_observed / not_measured; HKS/HGC per-dispatch counters пока не измеряются этим API.

## Future A/B и честный выбор HAT

~~~bat
hyperstrata.cmd benchmark --perf400 --config D:\Models\baseline.json --baseline-exe D:\Old\strata-poly.exe --candidate-config D:\Models\perf-prefill.json --repeats 3 --tokens 256 --output D:\Models\ab-prefill.json
hyperstrata.cmd perf-matrix --full --config D:\Models\baseline.json --baseline-exe D:\Old\strata-poly.exe --candidate-config D:\Models\perf-prefill.json --output D:\Models\native-full-prefill.json
hyperstrata.cmd perf400-select --candidate D:\Models\perf-prefill.json D:\Models\ab-prefill.json --native-qualification D:\Models\native-full-prefill.json
hyperstrata.cmd serve --policy perf400 --config D:\Models\perf-prefill.json --qualification D:\Models\ab-prefill.json --native-qualification D:\Models\native-full-prefill.json
~~~

В A/B используется настоящий HTTP API с одним request/slot, одни weights и физические шард-файлы, одинаковые greedy seeds, одинаковые prompt и budget, независимые копии expert seeds/cache; warmup отдельно. Пять workloads — prose/code и actual fresh около 1K/8K/32K. 1/8/32K названия — **целевые bands**, реальный native row count должен быть в 65–135% от target и reuse <=10% fresh. Иначе результат не годится. Требуются минимум три полные совпадающие пары, exact generated IDs SHA-256 (включается только в изолированном benchmark server), детерминированные арифметические ответы и native/HTTP совпадение. Не допускается ранняя остановка, missing native clocks, server restart/fallback, profiling или случайное cached-prefix сравнение. Для оценки TTFT candidate median не должна ухудшиться более 10%. Улучшение native decode требуется во всех пяти case, fresh prefill — в трёх длинных case. HTTP сравнивает фактические медианы; самостоятельно он не доказывает абсолютные 400/10000. Начиная с 0.1.6-dev для автоматического допуска нужен также полный native-отчёт той же установки без trace/freeze с фактически достигнутыми 400 на TG1024 и TG2048 и 10000 на PP8192 и PP32768. См. REAL-AB-MEASUREMENT-016-RU.md.

`perf400-select` заново связывает каждый комплект config + HTTP + full native с текущим устройством, версией драйвера, native binary SHA, config/canonical GGUF shard stat & paths, tokenizer/frontend, expert seed, env и содержимым HKS файла. Сортирует только прошедшие предложения по минимальной доле двух реально достигнутых целей, затем TTFT. **Никаких live changes**, запуск отдельно. Нет подходящего отчёта — selected:null, оставить рабочий baseline. `serve --policy perf400` повторно проверяет весь joint gate и отклоняет несовпадающий отчет/override; `--policy custom` позволяет вручную исследовать unqualified кандидат под свою ответственность, `balanced` не включает новые флаги автоматически. Никаких обещаний о производительности до измерения на реальном железе.

Подробные технические механизмы: PERF400-PLAN-RU.md, PERF400-HMS-RU.md, PERF400-HGC-PREFILL-RU.md, HSD.md и профильные CPU/HKS документы.
