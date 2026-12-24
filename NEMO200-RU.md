# PolyStrata 890 / NemoChonk 200: экспериментальная оптимизация

## Что сделано

Цель: ускорить **одиночную генерацию** NemoChonk Nano 95B-A7B MXFP4_MOE на RTX 5070 (12 ГБ) с 64 ГБ DDR5. В предоставленном журнале из 546 записей медиана decode была 68,0 ток/с; на 453 генерациях длиной не менее 128 токенов — 67,76 ток/с по суммарному времени. Prefill, TTFT и скорость ответа сервера не смешиваются с decode.

**200 ток/с пока не подтверждены.** Это 5 мс на токен, против примерно 14,76 мс сейчас. 200/67,76 ≈ 2,95×. Веса, квантование, количество активных экспертов и размер контекста не были снижены ради красивой цифры. MTP по умолчанию остался выключен.

Шесть параллельных направлений: CPU-эксперты, CUDA, MTP/verification, HTTP-слой, управление кешем и prefill. Цель не переписать C++/CUDA на более медленный язык, а снять измеренные лишние операции. Основные экспериментальные ускорения выключены по умолчанию; серверный парсер меняет алгоритм обработки потока без изменения протестированного протокола.

## Что лежит в ZIP

Это точный слой исходных файлов поверх предоставленного **PolyStrata-890.zip**, а не 350 МБ повторно упакованных старых EXE и чужих логов. Распакуй ZIP в отдельную папку. Original source MD5: `0889eca650e5c581534d0fb803cd7df0`.

* `manifest.json`: SHA-256 исходных и новых файлов.
* `apply_patch.py`: проверка перед записью, резервные копии исходников, обратимый rollback. Старые EXE, активные конфиги, GGUF, .venv и profile экспертов не меняются.
* `payload/`: изменённые и новые файлы в структуре исходного проекта.
* `experiments/`: отдельные исследования MTP. Они НЕ накатываются на стабильный профиль.
* Встроенные тесты первичных CUDA-ядер, CPU-кода, API, диагностики и A/B.

## Установка и проверка

Рабочий пример для **твоей установленной копии** `D:\PolyStrata-890`. Не запускай переустановку весов. Выполнять из PowerShell. Если папка отличается, подставь свою.

1. Из распакованной папки патча:

```powershell
D:\PolyStrata-890\terminal\.venv\Scripts\python.exe .\apply_patch.py check D:\PolyStrata-890
D:\PolyStrata-890\terminal\.venv\Scripts\python.exe .\apply_patch.py apply D:\PolyStrata-890
```

Если файл уже локально изменён, проверка остановится до записи. Нужна точно исходная версия, а не произвольное обновление upstream.

2. Перейди в оригинальную папку и собери отдельный кандидат:

```powershell
cd D:\PolyStrata-890
.\BUILD-NEMO-200.bat 6
```

Нужны уже установленные MSVC 2022 BuildTools, Ninja, CMake и CUDA Toolkit 12.9/13.x с SM120. Для честного A/B лучше собрать тем же тулкитом, что и исходный бинарник. При нехватке места можно задать `$env:NEMO_BUILD_DIR = "E:\build-nemo-200"` до запуска. Старый EXE в `terminal\engine-poly\nemo-pipe` не заменяется; новый будет в `terminal\engine-poly\nemo-200\strata-poly.exe`. Сборка не скачивает веса.

3. Проверь новые CUDA-ядра **до** полноформатного A/B. Закрой действующий PolyStrata и другие GPU-задачи:

```powershell
.\NEMO-200-GPU-CHECK.bat
```

Если тест не прошёл, не включай соответствующую опцию. Программы компилируют standalone parity-тесты и сопоставляют исходные/candidate kernels; тест без устройства (exit 77) не считается успехом на RTX.

4. Сравни старый и новый EXE по очереди (два load, не два процесса модели одновременно):

```powershell
.\NEMO-200-AB.bat
```

Результат — `nemo200-ab.json`. Отправь этот JSON, чтобы продолжить итерацию: в нём native decode TPS, prefill, TTFT, проверки детерминированных ответов и отдельно метрики drafts. Если JSON уже существует, передай новый путь первым аргументом. Проверка не переписывает экспертный профиль, а на каждую ветку использует копию. Подробности: `tools/bench/NEMO_DECODE_AB.md`.

Для длинного рабочего контекста отдельно увеличь `--records` в A/B CLI; 4096 синтетических строк не означает 4096 токенов: смотри `prefill_new + prefix_cached`. Короткий тест не сертифицирует 262144 контекст.

## Отключение / откат

Самый простой вариант — продолжать запускать старый `configure-nemochonk.ps1` и прежний JSON (они вообще не изменялись). Чтобы вернуть исходники:

```powershell
D:\PolyStrata-890\terminal\.venv\Scripts\python.exe .\apply_patch.py rollback D:\PolyStrata-890
```

Запускать из папки распакованного ZIP. Rollback также проверяет хеши, чтобы не затереть новые ручные изменения.

## Экспериментальные переключатели

Запускай независимые A/B (перезапускай движок между режимами). Первый combined тест сравнивает с фактически использовавшимся старым EXE. Для изоляции одного флага укажи одинаковый **новый** EXE для A и B; это исключает различия между прежним и новым компиляторами, условиями сборки и источниками. Например:

```powershell
.\terminal\.venv\Scripts\python.exe .\tools\bench\nemo_decode_ab.py pair --config .\terminal\strata-nemochonk-heretic.json --baseline-exe .\terminal\engine-poly\nemo-200\strata-poly.exe --candidate-exe .\terminal\engine-poly\nemo-200\strata-poly.exe --candidate-env STRATA_NEMO_CPU_TILES=128x16 --output .\nemo-cpu.json
```

| Флаг | Что проверяем |
|---|---|
| `STRATA_NEMO_CPU_TILES=128x16` | Новая гранулярность CPU-пула для decode, без изменения порядка арифметики. 128x32 — независимая альтернативная настройка. |
| `STRATA_POLY_MXFP4_GROUPS=1` | Пакетное AVX2 MXFP4 умножение для prefill: несколько активаций повторно используют распакованный вес. |
| `STRATA_POLY_PIN_WORKERS=auto` | Привязка рабочих потоков к ядрам гибридного CPU на Windows (одна processor group). Не меняет process affinity и не гарантирует улучшение; проверь 15 потоков сначала. |
| `STRATA_NEMO_CUDA_DECODE_V2=1` | Gate/norm и split attention combine. |
| `STRATA_NEMO_CUDA_GDP_STAGE3=1` | Меньше синхронизаций recurrence GDP, для decode и prefill. |
| `STRATA_NEMO_CUDA_HC3_REGS=1` | Убирает повторные чтения residual из памяти при HC3 geometry. |
| `STRATA_POLY_FAST_CACHE_HOST=1` | Подготовка snapshot и ограниченный top-prefix отбора resident экспертов. |
| `STRATA_NEMO_PREFILL_D2H_V2=1` | Пропускает ненужную CPU копию для GPU-only маршрутов; event вместо полного sync в prefill. |
| `STRATA_NEMO_PREFILL_ROUTER_AHEAD=1` | Для подходящего F32 router запускает расчёт до mixer/shared, позволяя CPU подготовить маршруты одновременно с GPU. |
| `STRATA_NEMO_LEND=1` (встроенный старый режим, **не в combined тесте**) | Отдельный эксперимент с временным переиспользованием prompt scratch для VRAM-кеша; более резкие переходы prompt/decode, надо проверить fit и parity. |
| `STRATA_NEMO_LEND_SHORT=1` (только с LEND=1, отдельный A/B/C) | Не округляет короткий continuation 32–63 строк до 256, когда это резервирует неиспользуемое staging ring. Граница VRAM/точные цифры проверяются с `STRATA_NEMO_LEND_TRACE=1`. |

После успешного выбора флагов можно создать новый конфиг отдельно. Например (не меняй активный профиль):

```powershell
.\terminal\.venv\Scripts\python.exe .\tools\nemo200_make_config.py --config .\terminal\strata-nemochonk-heretic.json --exe .\terminal\engine-poly\nemo-200\strata-poly.exe --output .\terminal\strata-nemochonk-200-tested.json --env STRATA_NEMO_CPU_TILES=128x16
.\terminal\.venv\Scripts\python.exe .\terminal\serve\server.py --engine strata --config .\terminal\strata-nemochonk-200-tested.json --host 127.0.0.1 --port 8080
```

Конфиг сохраняет рабочий context, GGUF, tokenizer, выставляет отдельный log и экспертный профиль. Не запускай два 95B движка одновременно.

## Почему 200 гораздо сложнее, чем микрооптимизация

28 MoE слоёв × 10 routed экспертов × (2 × 768 × 4096 × 17/32 байт) = **935 854 080 байт** упакованных экспертных весов на полный forward токена. В профиле ранее было 798 из 14 336 резидентных экспертов; это 5,57% их количества, но совершенно не обязательно 5,57% маршрутов (горячие эксперты могут использоваться гораздо чаще). Если половина обращений читается из DRAM и ничего не попадает в CPU cache, то при 200 ток/с только эти веса потребуют 93,6 GB/s. Теоретический двухканальный DDR5-6000 даёт 96 GB/s, до остальных затрат. Это условная модель, не замер памяти и не доказательство невозможности.

Для отделения фактического expert hit ratio от доли резидентов: в отдельном диагностическом запуске включи `--trace-events` (не во время контрольного замера TPS), сохраните `/v1/trace` после генерации в JSON и запусти:

```powershell
.\terminal\.venv\Scripts\python.exe .\tools\nemo200_roofline.py .\nemo-trace.json --bandwidth-gbs 96
```

Лучше подставить реально измеренную доступную полосу DRAM. Анализатор отбрасывает batch и draft windows; не путай hits ранжировщика кеша с GPU route fraction.

## MTP

Публичная точная по названию пара GGUF содержит встроенный MTP. Проверено заголовками, не скачаны 50+ ГБ весов. Локальный probe:

```powershell
.\terminal\.venv\Scripts\python.exe .\tools\nemo_mtp_probe.py "D:\models\NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf"
```

Но исходный профиль явно `--no-draft --lookup 0`. У длинного BasinKV обычный однотокенный путь и verification нескольких токенов после 2048 позиций обращаются к разным множествам KV. Пакетная верификация также использует иную арифметику квантования/редукции. Просто включить MTP и выдать больше ток/с за эквивалентный результат нельзя. Включение только после целевых token/state tests; исследование отдельно в `docs/NEMOCHONK_MTP_AUDIT_RU.md` и `experiments/`.

Источник модели: https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview ; опубликованная Heretic ревизия: https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic-GGUF/tree/94088afb2daffec819dabacb361a96c1e4bbcb08/MXFP4_MOE .

## Измеренные независимые компоненты (облачный Linux CPU, не RTX)

| Компонент / синтетический сценарий | Было | Стало |
|---|---:|---:|
| Grouped MXFP4 prefill, 64 строки / 174 маршрута / 16 CPU-экспертов / 4 потока, чередование ABBA | 28,2–29,0 мс | 15,2–15,5 мс |
| Grouped MXFP4 prefill, 128 строк / 348 маршрутов / 8 потоков | 35,2 мс | 21,7 мс |
| CPU decode, 5 холодных экспертов, 8 потоков, signed-dot эмуляция | 0,607 мс | 0,515 мс (128×16) |
| Snapshot resident экспертов | 17,60 мкс | 5,57 мкс |
| Top-prefix cache growth: 37–44 из 13 538 кандидатов | 1131 мкс | 44 мкс |
| Python parser Mistral: 39 900 символов текста, pieces по 8 символов | 25,275 мс | 1,305 мс |
| Python parser Mistral: 46 672 символа tool-call JSON | 344,170 мс | 4,097 мс |

Это разные микротесты: проценты нельзя складывать или умножать и выдавать за модельные ток/с. На твоём CPU кэш и ISA другие. При меньшем повторном использовании экспертов группировка давала меньший выигрыш, а CPU tile вариант 128×32 в одном сценарии проиграл. Преобразования CUDA, скомпилированные для SM120, прошли host/SIMT проверки, но реальный GPU parity и изменение скорости ещё предстоят.

CPU-квалификация (можно запустить даже без GGUF / GPU; компиляция требует C++ build tools):

```powershell
.\terminal\.venv\Scripts\cmake.exe -S engine/src/poly/cpu_groups_qa -B terminal/build-cpu-qa -DCMAKE_BUILD_TYPE=Release
.\terminal\.venv\Scripts\cmake.exe --build terminal/build-cpu-qa --config Release --target mx_groups_test
.\terminal\.venv\Scripts\ctest.exe --test-dir terminal/build-cpu-qa -C Release --output-on-failure
```

Серверные тесты и сравнение старого parser можно воспроизвести, сохранив оригинальную `frontend.py` из `nemo200-originals`. Отчёт не включает исходные приватные логи, старые EXE, ключи или веса.

### Проверки пакета

* CPU: реальный AVX2 Q8_0/Workers, 1024 dot-vs-oracle случая, варианты разбиения tile с побитово одинаковыми выходами; 4000 проверок пула. Grouped CPU prefill сравнен с оригинальным cpu_experts на той же синтетической нагрузке, CTest 2/2 и ASan/UBSan.
* Cache: 72 624 состояния размера prompt-map, 33 000 вариантов bounded prefix/fallback, 2000 snapshots. Оригинальный/новый порядок выбора совпал. Все эти тесты повторно прошли после интеграции.
* Prefill: 1536 eligibility, 8 пар расписаний, 140 сценариев по 6 слоёв в CPU-симуляции очередей. CUDA runtime smoke скомпилирован, исполнение без GPU SKIP.
* CUDA: 6 дополнительных специализированных kernels, 34 прежних kernel bodies SM120 побитово совпали в машинном коде. SM75 и SM120 TU скомпилированы; 84/84 host-SIMT A/B, 456 эмулированных CTA прошли повторно. 172 теста на реальном GPU подготовлены, **не исполнены** в облаке.
* Сервер: 69 unit/HTTP тестов в окружении агента и 1200 дифференциальных потоков, OpenAI и Anthropic сценарии через тестовый native engine. Никакой синтетический тест не оценивал полную модель на RTX.
* MTP R&D: 11 subprocess проверок сравнения токенов, CPU witness = PASS; CUDA oracle для 20 вариантов отката скомпилирован и дал SKIP без устройства. Не входит в production path.
* ZIP: сверены SHA исходников и payload; применён к точным исходным файлам, проверено содержимое после записи, повторное применение отказано, изменённый вручную файл не перезаписывается при откате, rollback восстановил оригинальные SHA. Сборка Windows EXE оставлена тебе, оригинальный бинарник не подменён.

### Полная сборка (после интеграции всех шести направлений)

**PASS**: CMake 3.31.10 + Ninja, GCC 14.2, NVIDIA NVCC 12.9.86, `CMAKE_CUDA_ARCHITECTURES=120`, Release, Linux x86-64. Сборка цели `strata-poly`: **190/190 шагов, линковка успешна**. Повторный запуск Ninja подтвердил отсутствие устаревших объектов (`ninja: no work to do.`). Скомпилированный Linux ELF ≈145 MiB, SHA-256 `b50e8f66ea288c7377a870c1544c4411bfff24053d39ecab999c6c03f004514d`. Этот бинарник не вложен: он не является Windows EXE. В облаке нет CUDA-драйвера (`libcuda.so.1` отсутствует), поэтому инференс, логиты и TPS на RTX не запускались. MSVC-сборка всего движка и реальный GPU parity остаются проверкой на твоём Windows-ПК.
