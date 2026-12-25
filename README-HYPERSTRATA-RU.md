## 0.1.11-dev — Performance, Intelligence & Visual Identity

Три вычислительных и три продуктовых направления. Новый opt-in GPU checked argmax, target-verified context-copy и длинный prefill с трёхуровневым размещением scratch; измеряемый последовательный Auto-Tune с повторным контролем качества и frontier не более трёх стратегий. Новая Console, оригинальная анимированная звезда, восемь экранов, расширенный чат и честная request telemetry. Дополнительный локальный CPU Phi-3 путь. Все ранее применимые оптимизации и Windows hotfix сохранены.

[Crimson: интеграция и визуальный аудит](docs/hyperstrata/CRIMSON-CONSOLE-RU.md) · [Эталонные отчёты до изменений](docs/hyperstrata/BASELINE-0.1.11-RU.md) · [Интеллектуальный подбор](docs/hyperstrata/INTELLIGENCE-0.1.11-RU.md) · [Long prefill](docs/EXTREME-PREFILL-021-RU.md). 400 decode/10000 fresh prefill — инженерные цели. Новой аппаратной квалификации нет.

## 0.1.10-dev — Runtime & Compatibility

- Короткий CLI, сохранённые настройки, выбор модели, собственные Windows x64 entrypoint EXE, подготовленный хост Python (в developer kit).
- Экспериментальный отдельный native CPU worker для ограниченных GGUF вариантов; он не заменяет ускоренный CUDA MoE.
- Метаданные GGUF/SafeTensors, шарды, локальные HF snapshots, хеши, явный импорт; формат/семейство само по себе не доказывает inference.
- Setup и профили дают консервативные рекомендации, не включают не квалифицированные оптимизации и не меняют точность/контекст скрыто.
- Windows CUDA NemoChonk требуется собрать на Windows. Показатели 400 decode / 10000 fresh prefill не измерены.

Быстрый старт: [CLI](docs/hyperstrata/CLI-QUICK-RU.md), [Setup](docs/hyperstrata/INTELLIGENT-SETUP-RU.md), [Loader](docs/hyperstrata/MODEL-LOADER-RU.md).

# HyperStrata 0.1.9-dev — Extreme Performance Overhaul

<img src="terminal/serve/web/hyperstrata-icon.png" width="96" height="96" alt="HyperStrata icon">

**Собственный C++/CUDA runtime**, fork PolyStrata PR #890. На этапе 0.1.9 UI, генеративные модальности и внешние интеграции заморожены; ресурсы направлены на decode/prefill. [Extreme Performance ТЗ](docs/hyperstrata/TZ-EXTREME-PERFORMANCE-0.1.9-RU.md), [четыре реальные матрицы и физические бюджеты](docs/hyperstrata/EXTREME-ROOFLINE-0.1.9-RU.md). Сохраняет GGUF, OpenAI/Anthropic API, tokenizer, CPU Pixtral image input. Новый самостоятельный HyperStrata Console использует действующий локальный API; интерфейс и вычислительный runtime не смешивают заявленную и доступную функциональность.

Главный приоритет: исправить фактическую регрессию 0.1.2-dev и сравнить исходный no-MTP baseline с новым бинарником на RTX 5070. [Фактические данные и причина](docs/hyperstrata/OVERHAUL-BASELINE-RU.md), [новое ТЗ](docs/hyperstrata/TZ-Performance-Overhaul-400-10000.md), [методика A/B](docs/hyperstrata/OVERHAUL-MEASUREMENT-RU.md), [что реализовано](docs/hyperstrata/OVERHAUL-STATUS-RU.md). 400 decode и 10000 fresh prefill — исследовательские цели, **не подтверждённая скорость**. Новые рискованные вычислительные пути не включаются незаметно. Владелец выполняет модельные тесты и бенчмарки на своём ПК.

Предыдущий [повторный аудит 0.1.4-dev](docs/hyperstrata/DEEP-AUDIT-0.1.4-RU.md) отделяет проверенные дефекты от аппаратных гипотез.

[Третий независимый перекрёстный аудит](docs/hyperstrata/CROSS-AUDIT-0.1.5-RU.md), [аппаратный бюджет 400/10000](docs/hyperstrata/THIRD-AUDIT-ROOFLINE-RU.md).

[Разбор всех 48 фактических запросов RTX 5070](docs/hyperstrata/REAL-AB-400-10000-RU.md). 0.1.6-dev — рабочая версия, не подтверждённый выпуск. [Повторный аудит семи движков по свежим upstream-ревизиям](docs/hyperstrata/research/REAL-AB-CROSS-ENGINE-2.md) и шесть подробных source reports в этом каталоге.

[Предыдущий FULL-отчёт](docs/hyperstrata/REAL-AB-FULL-0.1.7-RU.md). [Последние 108 строк и диагностика 0.1.7](docs/hyperstrata/REAL-AB-0.1.8-RU.md): новые native-счётчики отсутствуют, HSD8 не дошёл до READY. В 0.1.8 основной приоритет — проверка идентичности бинарника перед огромным A/B, затем изолированные эксперименты.

[Статус 0.1.9-dev: вычислительные изменения и границы](docs/hyperstrata/STATUS-0.1.9-RU.md). [Статус 0.1.8-dev: изменения, границы и компиляция](docs/hyperstrata/STATUS-0.1.8-RU.md). [ТЗ Console](docs/hyperstrata/TZ-HyperStrata-Console-RU.md).

## Windows-исправления 0.1.1

[WINDOWS-FIX-0.1.1-RU.md](docs/hyperstrata/WINDOWS-FIX-0.1.1-RU.md) — отчёт об ошибках и предупреждениях, новый безопасный сборщик.

## Экспериментальная ветка PERF400/10000

[PERF400-PLAN-RU.md](docs/hyperstrata/PERF400-PLAN-RU.md). Новые параметры и реальные показатели разделены; без подтверждённых сравнений оптимизации не включаются автоматически.

## Быстрый старт новой версии

- [START-HYPERSTRATA-RU.txt](START-HYPERSTRATA-RU.txt) — команды на Windows, включая старый конфиг NemoChonk.
- [VISION-GGUF-RU.md](docs/hyperstrata/VISION-GGUF-RU.md) — GGUF, sharded GGUF, локальный SafeTensors import, CPU/CUDA vision, mmproj, вложения.
- [Vision API и приём фото](docs/HYPERSTRATA-VISION-API-RU.md) — фотографии, OpenAI Chat/Responses, Anthropic Messages, примеры для твоего клиента.
- [Исторический статус 0.1.0](docs/hyperstrata/STATUS-0.1.0-RU.md) — границы и данные компиляции. Старый STATUS-RU.md описывает именно предыдущую версию Foundation.

В этой версии BUILD-HYPERSTRATA.bat также собирает CPU и CUDA image reader; hyperstrata.cmd serve --config ... --vision-mode cpu использует matching mmproj из старого JSON или из явно указанного --mmproj. Для NemoChonk Pixtral CPU-only. Интерфейс использует доступные API и capability flags; изображения поддерживаются только совместимой активной моделью. Неподдерживаемые генеративные backend-модули не имитируются. Новые экспериментальные изменения не следует включать все сразу. Подробнее в документации каждой подсистемы.

## Историческая конфигурация и исходные ограничения Foundation

## Исследование

Все семь движков исследованы шестью Astra: [сводка](docs/hyperstrata/research/00-COMPARATIVE-RU.md) и шесть подробных отчётов с закреплёнными SHA/первоисточниками. [Полное ТЗ](docs/hyperstrata/TZ-HyperStrata-1.0.md). [Происхождение baseline](docs/hyperstrata/research/ARCHIVE_PROVENANCE.md).

Базовый исходный архив совпадает с PR #890 по 10 488 из 10 524 tracked файлов побайтно; 34 различия только CRLF, 2 содержательные локальные модификации плюс исходник VNNI. Слой предыдущей оптимизации Nemo200 применён по оригинальным SHA. Личные логи, старые EXE, локальные конфиги, модельные файлы и Python venv не включены. Вендорные лицензии сохранены. Ограниченный license llm.asm исключает прямое заимствование; из новых внешних репозиториев код не импортирован.

## Что запустить (Windows x64, CUDA)

1. Распакуйте в **отдельную папку**, не поверх существующего PolyStrata. Например, D:\HyperStrata. Существующие модели остаются в вашей папке с GGUF.
2. Установленные CMake/Ninja/MSVC 2022 + NVIDIA CUDA Toolkit 12.9/13.x должны быть доступны. Если команда cmake/ninja не найдена, задайте HYPER_CMAKE/HYPER_NINJA к существующим .exe. CUDA_PATH должен указывать на установленный Toolkit. 
3. Выполните в PowerShell:

    .\BUILD-HYPERSTRATA.bat 6

CMake компилирует собственный native hyperstrata.exe и вспомогательные исполняемые утилиты; legacy strata-poly имя в build — byte-for-byte копия того же бинарника, не отдельный backend. Результаты попадают в terminal\engine-hyper. Сборка не скачивает веса и не переписывает вашу старую папку. HYPER_BUILD_DIR можно указать на другом диске. По умолчанию SM120, для других NVIDIA GPU укажите HYPER_CUDA_ARCH явно.

В качестве Python окружения можно использовать существующее рабочее окружение PolyStrata (путь задаётся явно). Не нужен повторный download десятков гигабайт весов. Для CPU-only проверки inspector/quantize есть BUILD-HYPERSTRATA-CPU.bat; он **не** создаёт CUDA inference executable.

Пример (подставьте фактический путь к своему рабочему JSON и venv):

    $env:HYPERSTRATA_PYTHON = "D:\PolyStrata-890\terminal\.venv\Scripts\python.exe"
    .\hyperstrata.cmd doctor
    .\hyperstrata.cmd inspect "D:\models\NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf"
    .\hyperstrata.cmd autotune --output .\hyper-hardware.json
    .\hyperstrata.cmd serve --config "D:\PolyStrata-890\terminal\strata-nemochonk-heretic.json" --port 8080

Закройте исходный PolyStrata перед serve/A/B, чтобы не загружать две 95B модели. CLI создаёт временную конфигурацию и не изменяет веса или исходный JSON. По умолчанию для исходного конфига он начинает с копии файла `--expert-profile`, сохраняет обучение отдельно в пользовательской папке HyperStrata и использует его при следующем запуске. При изменении исходного seed берётся новая копия. `--state-mode isolated` начинает с исходного seed каждый раз; этот режим обязателен для квалификации и используется по умолчанию для созданных PERF400-кандидатов. `--state-mode configured` только по твоему явному выбору использует исходные пути к записям: движок может обновить исходный экспертный профиль и кэши, как в PolyStrata. API доступен только на loopback по умолчанию. Смотрите фактическую справку hyperstrata.cmd --help и команду --help для аргументов; не подключайте неизвестный профиль автоматически. START-HERE.bat выводит диагностику, а не устанавливает чужие бинарники; UPDATE.bat не вызывает upstream git pull. Исторические scripts сохранены как текстовое reference.

## Реальные подсистемы и границы

| Подсистема | Что вошло в milestone | Чего ещё нет / что требует GPU |
|---|---|---|
| HUR | Собственный native binary, единственный существующий Engine/allocator/model adapter lifecycle; общий GGUF/shard descriptor, native version/capability ID и read-only inspection. | Независимый универсальный граф IR и полностью унифицированный интерфейс всех архитектур — следующие этапы. |
| HMS/HEP | Унаследованный resident expert cache, prefix/KV, pinned RAM; новая добровольная admission policy на фактических измеренных затратах и trace, не меняет router; default fallback. | Полный новый NAS/multi-SSD runtime, настоящий HDD/NVMe pressure на Windows и 350B не проверялись. |
| HAQ | Реальное асинхронно исполняемое создание persistent content-keyed cache из высокоточного GGUF tensor, Q8_0/Q4_0, проверка numerical error, атомарное сохранение; исходник неизменен. | В runtime веса автоматически не подменяются. Нет всеформатного online adaptive quant; это требует PPL/logits тестов и проверенных backend kernels. |
| HKS | Native dispatch для квалифицированных CUDA-вариантов, version/device/driver/shape-specific measured profile, fallback; отдельный GPU qualifier. | Hardware parity и реальные времена на RTX5070. Неподтверждённый новый kernel не выбирается автоматически. |
| HAT | Локальные CPU/RAM copy/SSD probes, actual CUDA VRAM/Pinned H2D/D2H and tiny launch probes при наличии GPU; profile output и explicit policy selection. | Автоматический end-to-end optimizer, способный гарантировать fastest inference на незнакомом устройстве, ещё не готов. |
| HSD | Новая opt-in policy/telemetry и защита опасных Nemo+BasinKV speculative windows, проверка отклонения и baseline semantics. | MTP долгого контекста требует доказанного token/state parity и реального принятия токенов. Не включено по умолчанию. |
| HGC | Реальный pass ReuseQuantizedPromptRows: переиспользование промежуточного Q8 представления в grouped MXFP4 prefill через существующие kernel args, shape/lifetime/cost guards без добавочных VRAM allocations, opt-in. | Не универсальный graph compiler с полной fusion/constant folding для произвольных архитектур. |

Унаследованные ранее Nemo200 оптимизации и 44-файловый patch включены; они тестируются и включаются независимо. Числа микробенчмарков локального CPU/эмулятора нельзя складывать в ускорение общей модели. Ни 200 tok/s, ни совместимость всех драйверов не заявляются без реального A/B.

### Как проверить скорость именно вашей модели

Используйте фактический original config, одинаковые GGUF/квант/context/prompt/reasoning/число токенов. Например:

    .\hyperstrata.cmd benchmark --config "D:\PolyStrata-890\terminal\strata-nemochonk-heretic.json" --output .\hyper-ab.json

Проверка использует native timings и отдельно считает TTFT, prefill, decode, caches, accepted drafts; выходы должны совпасть в детерминированных тестах. Для 200 tok/s необходимо именно с новой конфигурацией измерить на RTX5070. Для MTP отдельная серия и отдельное доказательство acceptance/state parity; обычный AB без MTP — baseline. Для HAT и HKS см. docs/hyperstrata, не включайте diagnostic sync в speed benchmark.

### API / модель

OpenAI/Anthropic HTTP сервер по-прежнему работает на нашем native --serve protocol. Настройка модели по существующему рабочему config; прямой путь к GGUF должен соответствовать tokenizer/model setup. Новый offline SafeTensors import конвертирует только явно поддерживаемые семейства; direct runtime по SafeTensors не добавлен. См. VISION-GGUF-RU.md.

## Лицензия

Корневая лицензия MIT и все существующие copyright/NOTICE сохранены. Смотрите LICENSE, engine/third_party и docs/hyperstrata/research. HyperStrata — новый локальный fork, не официальный релиз Strata/PolyStrata. Разрешения на публикацию отдельного репозитория не было; сетевой update/telemetry отключён в новой CLI по умолчанию.

Phase 8 (150–350B+ scaling/test) **не выполнялась**, как потребовано в ТЗ. Следующие этапы записаны в research/architecture decision и subsystem docs.

### Эксперименты после базовой квалификации

* HKS: выполните собственный native qualifier на RTX, не подставляйте синтетический профиль. Пример PowerShell:

      .\terminal\engine-hyper\hyper-hks-qualify.exe --output .\hks-qualified.txt
      $env:HYPERSTRATA_HKS_PROFILE = (Resolve-Path .\hks-qualified.txt).Path

  Повторите A/B через benchmark. Профиль проверяется по устройству/driver/compiler build/shape и измеренным проверенным результатам, отсутствующий или несовпадающий профиль оставляет исходные kernels. См. docs/hyperstrata/HKS.md.
* HGC: HYPERSTRATA_HGC_NEMO_Q8_REUSE=1 — отдельный prefill эксперимент; HYPERSTRATA_HGC_TRACE=1 показывает реальное применение pass и причины fallback. Сначала сравнить точность и держать выключенным во всех baseline сериях. HYPERSTRATA_HGC_PROFILE=1 — диагностический синхронизирующий режим, не общий TPS замер. См. engine/src/hyper/hgc/NEMO_Q8_REUSE.md.
* HAQ: проверьте реальный F32/F16/BF16 исходник, а не уже квантованный Heretic MXFP4. См. docs/hyperstrata/HAQ.md. Native worker создаёт только cache; runtime не заявляет автоматическое снижение точности.
* HSD: опциональные native --hyper-hsd и --hyper-hsd-trial имеют разные ограничения. Не добавлять в существующий config до проверки отдельного token parity/rollback A/B. Полная модель и GPU в проверяющей среде отсутствуют.
* HMS/HEP: HYPER_HEP_ADMISSION=observe регистрирует фактическую цену замен экспертов, не меняя решение; HYPER_HEP_ADMISSION=on — отдельный opt-in admission. HYPER_HMS_IO_DEMAND_FIRST=1 поднимает реально запрошенные части уже читаемого эксперта над speculative reads в действующем bounded RAM pool. Эти пути не меняют модельный router. См. docs/HMS_HEP.md.
* Maximum Performance не включается просто по названию. После успешного реального A/B передайте --policy maximum-performance --qualification actual-ab.json с идентичным, явно сохранённым candidate config. Гейт сверяет hardware/driver, executable, GGUF, tokenizer, config/env и положительное ускорение обоих сценариев. Ultra Low Memory без проверенной конфигурации отклоняется вместо скрытого урезания контекста.

Если Windows не находит DLL CUDA при вызове GPU probe/qualifier, добавьте именно каталог установленного Toolkit в PATH текущей консоли (не подменяйте системный драйвер):

    $env:PATH = "$env:CUDA_PATH\bin;$env:PATH"

Полный отчёт сборки и границы ТЗ: [STATUS-RU.md](docs/hyperstrata/STATUS-RU.md). Перед сборкой можно проверить полученный архив: python tools/hyper_verify_source.py.
