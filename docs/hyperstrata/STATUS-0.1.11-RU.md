# HyperStrata 0.1.11-dev — Performance, Intelligence & Visual Identity Overhaul

Шесть Astra 6.2 Ultra параллельно, 3 вычислительных и 3 продуктовых направления. Основа — 0.1.10-dev с обоими Windows hotfix. Проект не публиковался. Оригинальные PNG и ICO идентичны исходным по SHA256.

| Направление | Что реализовано | Граница |
|---|---|---|
| Decode | Opt-in checked target-argmax с 32 CUDA CTA и merge, request-local context-copy с настоящей target verification, отдельный ledger принятых/оставленных токенов, независимая оценка стоимости | Только в допущенных конфигурациях; никаких активированных по умолчанию новых путей или измеренных 400 tok/s |
| Prefill / unified memory | Частичная выдача stage/scratch для длинного контекста, bounded host spill (pinned/pageable), точное сохранение группировки FP32 при дроблении экспертного чанка, ускоренный lookup в физической таблице, новые счётчики допуска и трафика | 70K/128K/256K ещё не измерены на целевом ПК; не использовать cached inputs вместо fresh prefill |
| Intelligence | Владелец запускает один истинный baseline, затем динамические гипотезы, matched A/B, повторное подтверждение на другом корпусе, проверка распределения вероятностей, Pareto frontier максимум 3, время/отмена/выбор/кэш с fingerprint | Только native single-stream NemoChonk CUDA; отсутствующие метрики N/A; ноль квалифицированных вариантов допустим; не доказательство HTTP или 400/10000 |
| Console | Графит/багровый #D0000C, восемь маршрутов, настройки внизу, motion tokens, исходная звезда с разными состояниями, визуализация трафика, Auto-Tune в запуске модели, отдельный maintenance monitor | Визуальный QA на помеченных synthetic UI fixtures; влияние интерфейса на реальные ток/с, 180Hz не измерены |
| Chat | Поиск истории, текстовые вложения, окно контекста, ветвление, Markdown/LaTeX, reasoning budget по реальным template capabilities, per-request DONE/SSE usage/TTFT/скорость, явное N/A, правильная метка выбранной стратегии | Скрытие текста не объявлено отключением reasoning; реальные template/backend возможности ограничивают настройки |
| Runtime | Windows 4 branded PE entrypoint + отдельный native CPU worker, Phi-3 graph и дополнительные K/IQ/MXFP4/NVFP4 декодеры, прежние интеграции, явно авторизуемый Auto-Tune handoff после unload, закрытие чужих процессов запрещено | Готовый Windows CUDA inference worker отсутствует (нужен Windows MSVC/CUDA), не все запрошенные 14 семейств реализованы, до 350B не квалифицировано |

## Документы

- [Реальный baseline](BASELINE-0.1.11-RU.md), [Decode](research/DECODE-021-CONTEXT-AND-SHARDS-RU.md), [Prefill](../EXTREME-PREFILL-021-RU.md), [Auto-Tune](INTELLIGENCE-0.1.11-RU.md)
- [Визуальный QA Console](CONSOLE-VISUAL-QA-0.1.11-RU.md), [Chat](research/CONSOLE-CHAT-0111-RU.md), [Runtime](RUNTIME-021.md)

## Проверки и ограничения

- Статический Svelte/TypeScript check: 0 ошибок / 0 предупреждений. Production Vite build. В реальном Chromium визуально просмотрены 8 маршрутов, 10 состояний логотипа, 3440×1440, desktop 1440/1280, mobile 390×844, RU/EN и масштаб 140%, в том числе standalone Auto-Tune. Синтетические данные явно помечены, файлы QA не встроены в runtime.
- Пять Windows x64 PE кросс-компилированы; метаданные и иконка проверены без исполнения. В developer kit закреплённый хост Python с 35 пакетами и frontend assets. CUDA core требует локальной закрытой сборки Windows в этой версии.
- Linux CPU vision production target: 16/16, CUDA SM120 production компилируется отдельно; финальный статус компиляции сообщается вместе с релизом.
- Ни одна модель, GPU-проба, аппаратный benchmark или пользовательский тест не запущены. Цели 400 committed decode и 10000 fresh prefill не достигнуты доказательно. Исходная статистика относится к прежнему бинарнику владельца, не к 0.1.11.
- Реальные возможности архитектур и квантов проверяет native loader конкретных тензоров. MiniMax, Nemotron, GPT-OSS, Falcon, Command R и др. не объявлены универсально поддержанными. CPU backend не симулируется внешним сервером. Без owner qualification нельзя обещать bit parity, отсутствие регрессий, все ошибки исправлены или производительность.
- Кэши, receipts и schema связываются с версией 0.1.11-dev, native PERF schema110, ABI20, engine ABI43, SHA256 актуального дерева; старые OBJ/DLL/EXE не могут считаться успешной новой сборкой.

