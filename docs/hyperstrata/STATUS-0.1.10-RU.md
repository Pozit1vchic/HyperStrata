# HyperStrata 0.1.10-dev — результат Runtime & Compatibility Overhaul

Шесть Astra 6.2 Ultra работали параллельно; предыдущая база 0.1.9-dev, не откат на 0.1.7.
Целевые 400 committed decode tok/s и 10000 fresh prefill tok/s для NemoChonk 95B MXFP4_MOE на RTX 5070 / 64 GB DDR5 остаются целью, а не результатом. Ни один агент не запускал модель, GPU-пробу, тест или benchmark. Выполнены статические проверки, компиляция и проверка состава архивов. 

| Направление | Реализовано | Ограничение |
|---|---|---|
| CLI | run/serve MODEL, setup, models, info, optimize, profiles, preset, stop/console; совместимость старых A/B команд, PowerShell completion, доверенные каталоги конфигов | Существующие конфиги могут содержать настройки размещения, их нельзя автоматически заменить |
| EXE | Четыре Windows x64 entrypoint PE с иконкой, версия, Unicode, офлайн хост CPython с pinned wheels; отдельный настоящий native CPU worker, Windows сборщик и portable packager | CUDA inference worker для Windows требует MSVC/CUDA на Windows. В developer kit нет поддельного CUDA EXE, старых OBJ/DLL |
| Setup | ОС/GPU/CPU/RAM/VRAM/NVMe и возможности SIMD, профили auto/performance/balanced/low-memory/quality/custom, кэш привязанный к модели и железу | Не обещает измеренную полосу NVMe без явного замера, не включает непроверенные ускорители, не подменяет качество и контекст |
| Архитектуры | Собственная CPU реализация ограниченных llama dense, классической Mixtral, qwen2, qwen3, qwen3moe, Gemma v1; реальный attention/RoPE/FFN/MoE/KV и генерация | Скалярный compatibility backend, не альтернатива оптимизированному NemoChonk. Конкретный файл и токенизатор требуют проверки владельца |
| Loader | GGUF и SafeTensors metadata/shards/границы/контрольные суммы, локальный HF кэш, explicit public fetch с commit, отдельный offline import 15 HF классов через bundled converter | SafeTensors не исполняется напрямую; конвертация требует отдельного Python окружения. Неподдерживаемые файлы отвергаются |
| Integration | Console управление профилями, диагностика, изолированные Codex/Claude/OpenCode/Cline конфигурации, HTTP /v1/completions для CPU с локальным UI и ограничениями | CPU только text completion/greedy, без image/chat/tools. Main API остается на совместимом native worker |

Подробная карта: [реальная поддержка моделей](NATIVE-MODEL-COVERAGE-0.1.10-RU.md), [матрица](RUNTIME-COMPATIBILITY-MATRIX-RU.md), [быстрый запуск](RUNTIME-QUICKSTART-RU.md).

## Компиляция и аудит

* Linux x64 CUDA 12.9.86 SM120: 6 целевых CUDA TU после точечных исправлений предупреждений, затем 28 заданий production build включая native CPU / CUDA / helpers. Оба прохода компиляции без новых предупреждений и ошибок; это инкрементальная, не новая полная компиляция каждого унаследованного файла.
* Svelte/TypeScript: 0 ошибок/предупреждений; Vite production assets. Node не нужен владельцу для использования Console.
* Windows x64: кросс-компиляция PE оболочек и собственного CPU worker; ресурсы и импорты проверены статически, запуска под Windows не было.
* В узких verify builds устранены неинстанцированные wide CUDA stubs через тот же compile-time guard, у платформенно-условных функций применены локальные maybe_unused, убрана одна мёртвая константа. Глобальные warning suppress не добавлены. Не изменены алгоритмы Nemo/HSD/Expert cache.
* Предыдущие ускорители 0.1.9 Extreme и их квалификационные флаги сохранены. Измерять производительность следует прежним MEASURE-EXTREME.ps1 на том же конфиге. Новая CPU ветка не влияет на штатный CUDA путь.
* Итоговый исходник связывается SHA256 manifest, Windows host и entrypoints имеют независимые манифесты, CPU worker проверяет receipt версии, SHA и manifest. Windows CUDA packager требует реального current native receipt и PE DLL closure.

Ограничения: полная поддержка всех современных архитектур, универсальная работа 350B, автоматический hardware oracle, отсутствие абсолютно всех ошибок, качество новых графов и производительность не доказаны. Не следует объявлять эти пункты готовыми к production без квалификации на целевой конфигурации.
