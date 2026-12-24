# HyperStrata 0.1.0 Development — состояние ТЗ

В этом цикле шесть параллельных Astra развивали исходники после Foundation. По последней инструкции владельца исключены **исполняемые тесты, бенчмарки, запуски модели/сервера и проверка на GPU**. Phase 8 не выполняется. Ни 200 tok/s, ни parity на RTX 5070 не заявлены.

| Этап | Новая реализация в 0.1.0 | Оставшиеся ограничения |
|---|---|---|
| 0–1 | Аудит семи проектов сохранён; единый исходный fork, новый launcher и сборка vision. | Windows MSVC и реальное аппаратное исполнение не подтверждены. |
| 2 | Native model registry используется самой фабрикой Engine и GGUF inspector; добавлен offline SafeTensors conversion для Qwen3.5 MoE/Gemma4 с vendored converter. | Не универсальный graph IR для произвольных архитектур; нет прямого SafeTensors inference. Llama/Kimi/MiniMax/MiMo не объявляются поддержанными без нативного адаптера. |
| 3 | HKS v2: fused split/combine attention SM120, 4-head prefill, профиль по CPU/GPU, dtype, exact shape, phase, context, top-K и двум измерениям total cost. Старые 40 SM120 instruction streams сохранены; 2 новые kernels. | Без реальной локальной квалификации новые варианты не выбираются. |
| 4 | HMS/HEP: адаптивное окно, бюджет файлового RAM-пула, приоритет demand, cost-aware scheduling и локальная история, разделение по открытым томам. | Несколько физических GPU/SSD и модель, не помещающаяся в RAM+VRAM, не считаются квалифицированными. |
| 5 | HAQ расширен до 12 конкретных форматов для offline prepare/cache, асинхронный worker, гистерезис, ранжирование; replay выбранной ранее native Q4/Q5, опциональный qualified binding одной Nemo dense FFN. | Нет автоматического массового downgrade/migration экспертов посреди decode; качество квалифицируется отдельно. INT6/5/3/2 представлены соответствующими GGML block formats; не все форматы доступны как runtime target. |
| 6 | Реальный bounded CUDA Graph cache/replay для GDP decode/prefill и объединённые Q/K norm. CPU routing, expert state и динамические позиции остаются вне capture. | Полный граф всех архитектур и GPU parity не подтверждены. |
| 7 | Isolated ordered MTP для Nemo в длинном BasinKV: draft-ветка в частном слое, scalar подтверждение, rejected tail не попадает в target. Adaptive policy park. | Это reference/correctness-first, не обещание batched target acceleration; tree/multi-slot через этот путь не заявляются. |
| 8 | **Исключён** согласно ТЗ. | Модели 150–350B+ не загружались, тесты не проводились. |
| 9 | Chat/Vision web tab, multiple images, OpenAI Chat/Responses + Anthropic Messages input, local telemetry, actual CPU/GPU reader and fallback, API compatibility, revised launcher/CLI. | Не тестировались модель и UI в действии; production qualification и публикация отдельно. |

Конкретные режимы, входы, условия отката и инструменты описаны в HAQ.md, HKS.md, HMS_HEP.md, HSD.md, VISION-GGUF-RU.md и engine/src/hyper/hgc/GDP_CUDA_ISLAND.md. История испытаний **предыдущей** Foundation лежит в STATUS-RU.md, эти результаты не распространяются автоматически на нынешний код.

## Build-only

Две программы picture reader Linux (CPU и CUDA SM120) успешно скомпилированы и слинкованы из terminal/tools/vision. Native engine и инструменты собираются с STRATA_BUILD_TESTS=OFF. Для текущих Python/JS исходников проверяется только синтаксис компилятором, без исполнения прикладного кода. Результат не равнозначен запуску Windows, image encoding или GPU inference.

Совместимость по исходникам: GGUF v3 / sharded, family-specific quant formats; конкретные model shape/quant/backend должны совпасть. Pixtral NemoChonk CPU-only. Существующий native OpenAI/Anthropic protocol сохранён. Локальная панель не пересылает фотографии в облако.

Общая CUDA Release-сборка Linux GCC14.2/CUDA12.9.86/SM120 слинковала hyperstrata, inspector, HAQ, GPU probe, HKS qualifier; после дополнительных правок HAQ/HMS их затронутые C++ единицы успешно отдельно компилировались. Windows HAQ CLI кросс-собран MinGW-w64, не запускался. Нативные Linux бинарники не выдаются за Windows .exe.
