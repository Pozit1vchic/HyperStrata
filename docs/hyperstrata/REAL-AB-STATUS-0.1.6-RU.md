# HyperStrata 0.1.6-dev — рабочая ревизия, НЕ релиз 400/10000

Основана на полном отчёте владельца RTX 5070 (24 пары запросов, 48 записей, 6 загрузок) для 0.1.5-dev, а не на синтетической оценке производительности. История A/B и ограничения: REAL-AB-400-10000-RU.md.

## Внесённые изменения и области проверки

- P0: stage reuse, bounded traffic budget, short target stream, CUDA batch DMA, compact scratch; MATRIX-PREFILL-0.1.6-RU.md.
- P1: ранняя маршрутизация и cold CPU work с явным event/join; opt-in cost reprobe HSD и draft-token argmax без softmax; REAL-AB-EARLY-DECODE-RU.md.
- SM120: literal codebook без глобальной загрузки; guarded raw group cp.async и fused grouped up→activation→Q8; REAL-AB-SM120-0.1.6-RU.md.
- Memory: immutable host mirror, устранение лишней D2H копии и VMM ledger, rollback загрузки, аварийное завершение background worker; REAL-AB-MEMORY-0.1.6-RU.md.
- Runtime: диагностика первого eval, cold-short direct, безопасное владение CUDA graph, атомарные config saves и Windows Unicode embedding paths; REAL-AB-RUNTIME-0.1.6-RU.md.
- Измерение: сравнимый placement, обязательные actual activity counters, matched full native и HTTP qualification, отдельная проверка абсолютной цели; REAL-AB-MEASUREMENT-016-RU.md.
- Workers: адаптивное ожидание и chunked admission только независимых задач VNNI, защита экстремальных индексов, измеряемые события. По умолчанию прежняя политика.

## Что остаётся незакрытым

- 400 committed decode и 10000 fresh prefill не измерены на целевой машине. Отчёт 0.1.5 не доказывает результат 0.1.6.
- Никаких model/benchmark/runtime tests или GPU probe разработчиком не запускалось согласно указанию владельца. Компиляция и cross-review не доказывают отсутствие всех возможных ошибок, численный паритет и физическую скорость.
- 4-wide HSD требует уже ~10 ms на *полностью принятый* цикл для 400, а на прежнем длинном ответе acceptance coverage была около 0.2%. HSD8 требует полного расширения state/checkpoint/restore и проверки sparse / 16-row boundary, а не повышения константы.
- PP2048 фактически переносил ~18.81GB по PCIe. Цель требует существенно меньшего объёма на свежий токен, overlap и амортизации на длинных layer-major batches. Прогретые reused IDs не считаются prefill.
- CUDA 12.9/SM120 Linux compile — не MSVC/Windows test. Отдельно нужны реальные matched A/B, проверка GGUF, CPU vision и API на установке владельца.

Владелец запретил отправлять сборку, пока не устранены найденные проблемы и сомнения относительно цели. Кандидат хранится как рабочий исходный код; не маркировать его подтверждённым релизом и не включать экспериментальные политики по умолчанию.

## Фактическая компиляция

24.12.2026: production Linux GCC 14.2, CUDA 12.9.86 SM120, Release, Ninja, STRATA_BUILD_TESTS=OFF. Первичная параллельная сборка при редактировании получила ошибку линковки из-за несовместимых временных ABI objects; повторная компиляция обоих изменённых CUDA TUs и всех зависимых Engine TUs прошла. Финальная сборка 22/22, native все целевые executables слинкованы, CPU vision 16/16, CUDA vision 17/17; final ninja dry-run во всех трёх деревьях — no work. В CUDA исходниках остались предупреждения (включая повторяющиеся diagnostics instantiation); в финальной native стадии один условно неиспользуемый Metal helper. Не утверждаем ноль предупреждений. Запусков любых бинарников, GPU probe, модели и новых benchmark не было.

## Повторное исследование upstream 24.12.2026

Шесть Astra изучили исходники Strata, PolyStrata, Magnitude, Colibri, Basalt, llama.cpp и llm.asm (семь проектов, шесть отдельных отчётов + сводка research/REAL-AB-CROSS-ENGINE-2.md). Отдельно проверены свежие коммиты, условия лицензий, сравнимость архитектуры, измеренного оборудования и длины prompt.

Новые собственные реализации: prefill-resident-residual (ограниченная GPU tier из освобождённых scratch bytes), mxfp4-compact-grid (отсечение пустых CTA), nemo-idx-bitonic (сохранение прежнего cutoff и точной сортировки sparse top-2048), hsd-width-probe (ограниченная переоценка ширины после доказательной остановки), более строгие counters и qualification. Устранены недостижимый immutable-mirror guard (40 блоков, 28 MoE), дополнительные CUDA ownership/deadlock, GDP graph error propagation, nonfinite selected routes/raw host logits. Новые CUDA объекты i8_mma.cu и kernels.cu отдельно скомпилированы без ошибок и предупреждений, Python static parse прошёл; полная интеграционная компиляция новой ревизии отдельно прошла 43/43; CUDA 12.9.86 SM120/GCC 14.2 Release Ninja, STRATA_BUILD_TESTS=OFF. Оба vision targets актуальны. Финальные dry-run для трёх деревьев: no work to do. В логе 177 повторяющихся CUDA diagnostics, ноль host warnings, ноль ошибок. Это не проверка runtime или Windows.

Прежняя 0.1.6-dev compiled audit не являлась выпуском. Новая ревизия всё ещё WIP. Не заявлять, что достижение цели измерено.
