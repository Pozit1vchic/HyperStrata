# HyperStrata 0.1.2-dev — PERF400/10000

Это экспериментальная следующая ветка после исправленной Windows-сборки 0.1.1. Все шесть Astra работали над одной копией исходников, согласовывали изменения общих методов и форматов; не шесть разных сборок. Цели 400 decode и 10 000 fresh prefill tokens/s не являются измеренными результатами. Не изменены модель MXFP4 по умолчанию, tokenizer, исходный конфиг, контекст, API или vision. Экспериментальные режимы не включаются незаметно.

| Участок | Реальная доработка |
|---|---|
| HKS / SM120 | Новые fused GDP conv/SiLU/QK norm и MoE latent-up/HC3 path (прежнее repeated RMS/Q8_1 устранено); HKS 61 квалифицируемая конфигурация, включая многорядные GDP 1..8, 16..256 и exact snapshot mask; измеряется полная стоимость, профиль обязателен. 42 прежних SM120 instruction streams неизменны, 2 новых. |
| HGC / prefill | Ранний pinned DMA реальных выбранных промахов, bounded 4/16 MiB, переиспользование идентичного физического stage-slot payload, компактные GPU дескрипторы, разделение пустых subgrids с той же формой ядра/редукцией, реальные H2D bytes. |
| CPU | Опциональный signed VNNI grouped MXFP4 для Nemo 768x4096: несколько реальных routes одной группы, повторное использование распаковки веса, fused SqReLU→Q8_0, ограниченные chunks prefill. Одиночная обычная decode строка не меняется. |
| HMS/HEP | Удержание до 32 кратковременных backed resident donor tickets без новых выделений весов и без повторного D2H при подходящем повторном eviction; prompt restore order по фактическому использованию, no-wait ranker + точный sync fallback. Все переключатели с проверенной пригодностью пути. |
| HSD/MTP | Экспериментальная native grouped verification 2–4 строк без копии всей истории: только внутри одного открытого блока 16 токенов, отдельные F32 GDP state и hot snapshots/maps/LRU, rollback по принятому префиксу, bounded 64 MiB snapshot, single GPU/static/frozen/no-graphs/greedy. Не гарантируется numeric parity и выигрыш. |
| HAT / API / telemetry | Фактические per-phase DONE поля, измеренные счётчики bytes, work, committed decode, fresh prompt, TTFT и verified/kept MTP. Неизмеренные GPU данные null. Explicit trial configurator, совместные критерии decode+prefill, отбор только по реально сохранённым отчётам. |

Детальные документы: PERF400-PLAN-RU.md, PERF400-HGC-PREFILL-RU.md, PERF400-CPU-RU.md, PERF400-HMS-RU.md, HKS.md, HSD.md и документация CLI/HAT. Это не proof end-to-end для физической RTX 5070. На облачной машине нет GPU. По указанию владельца тесты/модели/бенчмарки не исполнялись. Phase 8 не выполняется.

## Почему профиль не включает всё сразу

Быстрый MTP требует frozen expert placement, no-graphs и greedy; dynamic HEP/rank-nowait не даст эффекта при freeze, prompt restore предназначен для обычного prefill без MTP. HKS кандидаты выбираются лишь из профиля, созданного тем же устройством/драйвером/сборкой и геометрией. Для fresh prefill и output decode разные критические пути. Поэтому нельзя сложить проценты от отдельных оптимизаций или обещать, что все экспериментальные флаги дадут выигрыш одновременно.

## Состояние полной интеграционной сборки

Release GCC14 / CUDA 12.9.86 SM120 / Ninja с выключенными STRATA_BUILD_TESTS: все запрошенные native targets слинкованы после совместной интеграции. Финальный Ninja dry-run: no work to do. В дополнение к компиляции Linux отдельные production engine.cpp / main.cpp / NemoChonk paths и Windows-target host helpers также компилировались LLVM-MinGW x64 с CUDA/Windows headers; это не подтверждает полную Windows MSVC+NVCC линковку, GPU-исполнение, равенство logits или скорость. Python CLI и HTTP/telemetry модули прошли syntax compilation. Ни тесты, ни бенчмарки, ни сервер/модель не запускались.
