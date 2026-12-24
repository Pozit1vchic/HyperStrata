# HyperStrata Foundation — статус ТЗ 1.0

| Этап | Состояние на этом milestone | Что ещё необходимо |
|---|---|---|
| Phase 0 | **Завершён:** 7 репозиториев, 6 отчётов, закреплённые версии/история, лицензии, исходники/зависимости/ограничения и сравнительный анализ. | Повторять аудит при смене ревизии, отдельно проверять лицензии перед импортом кода. |
| Phase 1 | Локальный source fork PR890 + overlay + Nemo200. Native hyperstrata target, legacy binary alias, CPU inspector и HAQ tool, CUDA qualifier/diagnostics и сборочный launcher. | MSVC rebuild, actual RTX device parity, установка на целевом ПК. |
| Phase 2 | HUR model descriptor и native lifecycle через унаследованный общий Engine; новые службы используют его kernels/cache/state. | Общий operation/graph/ownership интерфейс по всем семействам, полный refactor без регрессий. |
| Phase 3 | Прежний Nemo200 + HKS measured qualification для 9 конкретных режимов CUDA. | Настоящие SM120 kernel tests, throughput, длинный контекст, качество. |
| Phase 4 | HEP/HMS opt-in admission и read-demand priority в существующем пуле; измеряемая стоимость pinned H2D. | Полный единый tier roadmap, deep NVMe/PCIe telemetry, несколько SSD/GPU, полноценные OOM/recovery на Windows. |
| Phase 5 | Реальный HAQ Q8_0/Q4_0 from F32/F16/BF16 GGUF, immutable source, async worker, persistent atomic cache, error gating. | Online switching в Engine, все остальные форматы, PPL/KL/logits на модели, измерение и оценка стоимости трансформации; не включать автоматический downgrade сейчас. |
| Phase 6 | Реальный grouped MXFP4 prefill pass с shape/cost/lifetime guards; HEP observation/admission; унаследованные CUDA graphs. | Универсальный compiler IR/fusion, оптимизация graph/schedule других моделей, измерение полных операций. |
| Phase 7 | HSD интегрирован в нативную single-slot serve ветку, cost per committed token, adaptive windows, safe fallback/park, запрет длинных несовпадающих Nemo verification paths; отдельный test gate. | Проверить реальные токены, rollback и state на RTX; полный safe long-context MTP; multi-slot стратегия. |
| Phase 8 | **Исключён** согласно ТЗ. | Не запускались 150–350B+ модели. |
| Phase 9 | CLI, Windows launcher, исходный OpenAI/Anthropic API + monitor, hardware profile и строгий A/B gate. | Проверить физический Windows deployment, duration/stress/test, реальные web/multimodal model cases; полная production qualification и отдельное решение о публикации. |

Новые components не являются обещаниями готовности всего этапа: там, где функция пока не поддержана или отсутствует измеренная квалификация, используем штатный путь либо явный отказ. Никаких искусственных TPS, скрытого подменённого кванта или укороченного контекста. Сеть и внешняя телеметрия не нужны для новых CLI-команд.

## Выполненные собственные проверки

- Phase 0: каждый из шести технических отчётов закреплён конкретными ревизиями; аудит подтверждён первичными исходниками и независимыми CPU/CLI проверками (разделы каждого отчёта). Опубликованные сторонние benchmarks не являются нашими измерениями.
- Полный CMake CPU build Нового HUR/HAQ/HEP/HMS/HGC/HKS/HSD: интеграционные CTest **8/8 PASS**. HUR 7 тестов с фактическим GGUF v3, включая sharded/unknown/duplicate/truncated. HEP 100 seeded traces, 5000 порядков очереди и конкурентный файл; 96 частей прочитаны по одной, demand-first поднял свою часть.
- HAQ standalone + parent CPU builds, six source/target conversions, byte parity, строгий quality cache replay, corrupt/truncated refusal, 12 concurrent processes, keyed clean, worker and sanitizer pass. Windows x64 helper кросс-собран MinGW-w64, не проверен запуском на настоящей Windows. HUR CPU helper также PE32+ x64 MinGW.
- HGC 864 shape/cost combinations, 18 268 bitwise comparisons row mapping, 14 negative guards, ASan/UBSan; actual CUDA fixture на SM120 скомпилирован/слинкован, CUDA execution SKIP 77 (нет GPU). Не выдавать симуляцию за parity всей модели.
- HKS CPU policy + UBSan; 40 из 40 GPU kernels, 53 968 слов инструкций совпадают с Nemo200; новый host dispatch и qualifier компилируются той же TU. Без CUDA driver qualifier не сохраняет профиль. Никаких измерений GPU latency в cloud.
- HSD 48 000 boundary combinations, 20 protocol/replay tests (12 реальных native CLI/replay и 8 subprocess fixtures), старый harness 11/11; actual model parity и CUDA state not run. Native replay smoke использовал только SDK stub для динамической линковки, без GPU.
- CLI/HAT: 12/12 новых test, 69/69 compatibility tests и дополнительно 23 passed / 4 skipped исходных Mistral/family/Anthropic. HTTP тест использует тестовый native peer (не 95B inference). Native CPU inspect, quantize и cache проверены на искусственном GGUF. Измерение размера 8MiB, 3 раунда на доступном Linux host реально записало RAM/буферизованное чтение/запись с fsync. CUDA HAT probe ответил unavailable, без вымышленных значений.
- Полный CUDA build и последние native smoke: отдельная запись ниже после завершения линковки.

### Итоговая проверка полной сборки

**PASS: Linux x86-64 Release, GCC 14.2, CMake 3.31.10, Ninja, CUDA 12.9.86, SM120.** Общая сборка 190/190, затем интеграционная сборка native engine и всех четырёх утилит 16/16, финальная проверка после форматирования 4/4. Последний вызов Ninja: no work to do. Идентичность legacy strata-poly и native hyperstrata подтверждена побайтно.

| Артефакт (Linux, не Windows EXE) | SHA-256 |
|---|---|
| hyperstrata | f02b0632c30d9e41b0bfed189aa06fd573918bed47cbc430ce9fd474b3b6318c |
| hyperstrata-inspect | 2368d8bb87a6ccb7cbf9ac9ccce5ec076d63e98856e0b2046f45991b14c0abc2 |
| hyperstrata-quantize | efc693e4ed672f21c1b97f7ef6a9200902680f83c9f943193cb3352c7487c722 |
| hyperstrata-gpu-probe | bd4666e6c849b7b873a83f98024aa0051bab12ef9c3e78f58b0fe69622b9fc5e |
| hyper-hks-qualify | d0bb0f91a776a4319d4dd19a535f3505a13c185a11abaf05b7ca9a9c1defd5d1 |

Пять executable целей фактически собраны и слинкованы, native сообщает продукт HyperStrata и версию 0.1.0-foundation. Для офлайн CLI/replay использована только официальная CUDA SDK stub library при загрузке executable, никаких GPU вычислений. Реальный GPU probe с runtime сообщает unavailable/insufficient driver; HKS qualifier возвращает отказ и не создаёт профиль. Нативный Win64 CUDA build под MSVC, actual model run, GPU/PCIe measurements and throughput на RTX 5070 **не проверены**. Linux ELF не выдаётся как Windows executable. CPU-only две Windows utility cross-build доступны отдельно с соответствующими notices, но на Windows не запускались.
