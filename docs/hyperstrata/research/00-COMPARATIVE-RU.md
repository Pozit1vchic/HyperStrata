# HyperStrata — Phase 0: сравнительный технический аудит

**Дата:** 2026-12-23. **Цель:** собственный runtime с сохранением работающего NemoChonk 95B-A7B MXFP4_MOE, а не запуск семи независимых EXE. Все выводы привязаны к публичным ревизиям и пользовательскому исходному архиву.

## Результат аудита семи проектов

| Движок | Закреплённая ревизия | Лицензия корня | Решение |
|---|---|---|---|
| Strata | [715c2c3b…](https://github.com/Niko1221/Strata/tree/715c2c3b1d19d4b87b1a930e20a3286d25765d11), v0.2.40 | MIT | Сохранить уже вендорные и адаптированные механизмы. Изучить standalone Nemo backend, не склеивать с Poly Nemo без паритета. |
| PolyStrata | [PR #890](https://github.com/simplexai-labs/PolyStrata/pull/890), head 64d722b5d89ff3064ca8a7c70ecdcd9b05918188; [main 2b9060e…](https://github.com/simplexai-labs/PolyStrata/tree/2b9060ebf2fe396d4193a3034df4598163e769e0), release poly.16 bb3381bd… | MIT (+ vendored LICENSE/NOTICE) | **Основа:** PR #890 + точно сверенный пользовательский source overlay + предыдущий Nemo200. Main не равен PR и не заменяет рабочий backend. |
| Colibrì | [v2.4.0 3f367b9…](https://github.com/JustVugg/colibri/tree/3f367b9bd0b426db1856948c0df94219e1b1a0b7), [dev bb42b14…](https://github.com/JustVugg/colibri/tree/bb42b14fa46469511928007187d06acbc969434f) | Apache-2.0 + NOTICE | HMS/HEP: lease-aware resident cache, demand-first I/O, отменяемая предвыборка, измеряемая стоимость SSD. Не добавлять второй engine или копировать backend-specific pack. |
| llama.cpp | [v1.2.0 7b923e…](https://github.com/ggml-org/llama.cpp/tree/7b923e60af99239b876f33c192b736623ab573cf), [master 868803e…](https://github.com/ggml-org/llama.cpp/tree/868803eb50d0c014f8c68a6ab94a877e90920416) | MIT (+ зависимости) | Использовать уже присутствующие GGML/GGUF/MTMD snapshots. Новую Nemo архитектуру master — как отдельно проверяемый oracle, attention не идентичен BasinKV. |
| llm.asm | [bef7bf02…](https://github.com/alesha-pro/llm.asm/tree/bef7bf02b415026733e17ac1287c3bdd9cbeb18d) | LicenseRef-MITNC-1.0, не OSI-open-source | **Нет прямого импорта**. Только независимая реализация известных CUDA scheduling/launch/регистровых методов по официальным/общедоступным независимым источникам; никаких SASS/кода/уникальных фрагментов из ограниченного upstream. |
| Basalt | [v0.11.0 14a54d72…](https://github.com/jesdga95/basalt/tree/14a54d72362ff3c92d15acc19fd3054cf20bc3b6), 23 декабря | MIT + сторонние NOTICE | Reuse prefill staging, cost-aware passes; SM120 W4A8 E4M3×E2M1 только после numerical/quality gate. FP8×FP8 port уже имеется в Poly. CUDA 13 dependency необязательна для baseline. |
| Magnitude | [e441222d…](https://github.com/magnitudedev/magnitude/tree/e441222d95fdab3e89e2978448a4201a21900a30), launcher 0.3.51 | Apache-2.0 + MIT templates | Seismic real graph/cache/compiler/tuning; реализуем нужные контрактные компоненты внутри нашего runtime. Не запускаем второй Rust inference stack. |

Подробные отчёты 01-strata-polystrata.md — 06-magnitude.md содержат проверенные пути/строки, зависимости, историю и условия интеграции. Сводка [архивного baseline](ARCHIVE_PROVENANCE.md) подтверждает исходный код, а не просто название релиза.

## Что показывают опубликованные цифры

- Старый пользовательский лог: **68,0 ток/с** медиана decode; 453 генерации ≥128 токенов, 67,76 ток/с по суммарному времени. Без MTP. На этом же PC новый код пока не замерен.
- [Basalt issue #3483](https://github.com/jesdga95/basalt/issues/3483) содержит опубликованный автором A/B/B/A на **RTX 5070 12GB**, Linux/Ryzen 5800X/PCIe4×8, другой контейнер весов. 22 952 prompt tokens: 20,277 → 6,443–6,454 с. Это улучшение prefill, не доказательство 200 decode; 400-token prose около 60–61 client tok/s, режим speculation отдельно не доказан, границы чанков меняли reasoning в одном сценарии.
- [Magnitude v0.3.40](https://magnitude.dev/benchmarks): 270 tok/s на RTX 5090 32GB, 97 на RTX 3090 24GB, 38 на RTX 3060 12GB — **IQ2_XXS 30GB + MTP**, не пользовательский 50+ GiB MXFP4 Heretic. RTX 5070 отсутствует в таблице.
- Colibrì dev: 61–70 decode на RTX PRO 4000 24GB, другой весовой контейнер, около 42% картовых экспертов. Не считать эквивалентным 5070.
- llm.asm опубликованный RTX3090/Qwen3.5 35B tg128 (median 209,75 vs 156,46) использовал отличающуюся точность KV; есть контроль f32/f32, но нет доказательства переноса на Nemo или Windows.
- Все абсолютные benchmark числа внешних команд отделены от собственных smoke-тестов. PolyStrata 890 прежняя полная CUDA-сборка и микротесты подготовлены, но GPU инференс в cloud не измерялся.

## Техническое решение

1. Сохранить вычислительное ядро PolyStrata PR #890, его модельные adapters и native GGUF pipe protocol. Применить прошлый обратимый патч из 44 файлов; тесты и эксперименты остаются отделёнными от production default. Новые узкие native runtime modules интегрировать в действующие execution/dispatch paths. Не называть façade над другими EXE самостоятельным runtime.
2. HUR/HMS/HGC: один жизненный цикл, типизированная информация об операции и фазе, reuse одного владельца памяти вместо дублирования буферов. Demand route назначения эксперта определяется только моделью, HEP меняет время чтения/кэш, не logits.
3. HAQ: исходник immutable; хранить verified cache с типом/shape/версиями и численной квалификацией. Не считать восстановлением BF16 деквантование уже сжатого MXFP4. Новые низкоточные варианты только опционально после отдельной проверки качества.
4. HKS/HAT: ключ hardware+driver+kernel build+shape+phase+format, reference correctness gate, baseline fallback. Полное время операции важнее скорости одного kernel. Измерять реальную доступную bandwidth, а не подставлять спецификации.
5. HSD: верификация и rollback должны повторять semantics target; отказаться от включения MTP только ради TPS. На длинном BasinKV существующий batched verifier может смотреть иной набор KV, поэтому нужен parity gate и отдельный safe mode.
6. Сохранить проектные лицензии и notices, унаследованная MIT base не перелицензирует внешние проекты. В первом milestone вендорные копии внешних шести репозиториев не импортируются; независимая разработка. Публикация — отдельная операция после проверок.

**Статус:** Phase 0 аудита закрыта: шесть отчётов о семи движках. Phase 1–9 — последовательные инженерные этапы, не обещание, что все функции сегодня готовы. Phase 8 не выполняется по ТЗ. Живой Windows+SM120 тест 200 ток/с остаётся условием подтверждения целевого результата.
