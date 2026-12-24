# HyperStrata 0.1.8: сборка, точная принадлежность native и загрузка весов

## Ускоренный цикл разработки на Windows

По умолчанию полный состав сохранён: native, утилиты, CPU/CUDA vision, необязательные CPython-расширения. Для конкретного ПК с Pixtral CPU и обновлений движка можно явно выбрать меньше целей, не меняя код генерации:

~~~powershell
cd D:\HyperStrata; $env:HYPERSTRATA_PYTHON='D:\PolyStrata-890\terminal\.venv\Scripts\python.exe'; $env:CUDA_PATH='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9'; .\BUILD-HYPERSTRATA.bat 8 --scope runtime --gpu-jobs 4
~~~

- --scope runtime: только native text engine + CPU vision reader, затем факультативные CPython extensions; не пересобирает утилиты и CUDA vision. Старые дополнительные binaries не удаляются, но не получают подтверждение принадлежности новой сборке. Для всех компонентов: --scope full (обычный режим).
- --gpu-jobs 4 ограничивает число одновременно компилируемых тяжёлых GPU target jobs; общее число Ninja jobs остаётся 8. Это ограничение давления на RAM/CPU, а не гарантия ускорения. На 64 ГБ можно менять 6/8/12 jobs по фактическому логу.
- --nvcc-threads 2 — явная настройка внутреннего параллелизма nvcc, по умолчанию выключена. При SM120 один основной target architecture; увеличение внутренних потоков вместе с чрезмерным Ninja jobs может замедлить сборку/исчерпать RAM.
- Для конкретного SM120 можно указать $env:HYPER_CUDA_ARCH='120-real' (без переносимого PTX в обычных targets, не универсальный дистрибутив). По умолчанию как раньше 120. Список архитектур нескольких GPU не нужен для личной сборки; смена архитектуры закономерно пересобирает CUDA.
- Ninja остаётся системой компиляции C++/CUDA. Переписывание Python-обёртки на Rust/C# не сокращает генерацию CUDA-кода, линковку или загрузку десятков ГБ весов.

### Почему прежний ZIP overlay мог выбрать устаревшие объекты

В отчёте 19:59 B1 выбран native SHA d20b... и запрошен residual-stage-loan, но поля соответствующего DONE отсутствуют, тогда как compact/resident counters присутствуют. Это не подтверждает новый путь и не доказывает конкретную причину: SHA файла отличен от A, однако это может быть другая/старая сборка. При извлечении архивов старые mtime источников способны оказаться раньше уже собранного объекта; стандартный Ninja полагается на mtime и команды, а не на SHA исходника.

- Windows builder проверяет фактические байты всех объявленных compile input файлов по release manifest; отсутствующие/изменённые и неожиданно оставшиеся исходники блокируют сборку, не удаляются. Неизвестные лишние Markdown/RST-документы не влияют на проверку compile inputs. Старые build caches вне source tree сохраняются. Ручная разработка вне release manifest требует его согласованного обновления (либо checkout без release manifest, для которого release-принадлежность не заявляется).
- Каждое build tree получает отдельный SHA-снимок входных файлов и стабильный compile-command epoch. Первый unbound cache, смена toolchain, удаление/добавление входного файла или несовместимый cache обновляют epoch; прежние object команды становятся dirty, одноразовое полное обновление может быть дороже. В последующих обычных исходных правках меняются mtime только изменившихся по SHA inputs, которых сохранившаяся временная метка могла оставить stale. Ninja пересобирает зависимые translation units. Не изменяется содержимое source, моделей, upstream config и профилей; чистка всего build tree не выполняется.
- Рецепт и кэш/graph identity проверяются перед повторным запуском; при совпадении actual source bytes и рецепта отдельный configure повторно не вызывается, Ninja всё равно проверяет зависимости. Обычная ошибка компиляции сохраняет bind и intermediates для incremental retry. Изменение source во время сборки блокирует install (не редактируй source параллельно с compile).
- После native link вызывается только --hyper-build-info у фактического результата сборки (ветка до CUDA/model init). JSON schema hyperstrata.native.build.v1, ABI 18, PERF schema 108, product version и SHA release manifest должны совпасть. Эта проверка — метаданные принадлежности, не запуск модели, тестов, бенчмарка или GPU probe.
- terminal/engine-hyper/BUILD.json устанавливается в одной rollback-защищённой транзакции с новыми binaries; schema hyperstrata-native-build-v1, product_version, source_manifest_sha256, source_inputs_sha256, scope, files mapping filename → SHA-256. Никаких путей модели или конфиденциальных env там нет. Receipt не подтверждает незаявленные optional targets. Обычный полный build остаётся доступен, никаких автоматических установок toolchain.
- При запуске A/B надо подтверждать B1 фактическим hash файла + marker + receipt; A остаётся исходным независимым baseline. Нельзя считать отсутствие счётчика равнозначным нулю.

## Фактический startup из JSON 24.12

Отчёт 19:59:11, six independent loads: A 39.154–39.435 s, B1 39.298–41.416 s. Windows Process I/O read-transfer counters: 48.142–48.143 GB на запуск, это именно учёт read transfers процесса, а не доказательство физического SSD throughput. CPU всего 14.08–17.88 s суммарного CPU-времени за ~40 s; GPU utilization sampled среднее ~2–4.4%. Отчёт 20:12:12: no-pool A 38.751–40.015 s и те же ~48.142–48.148 GB; первые 60 slots, далее 782/782. HSD8 B1 не дал loaded result. Pooled report 798/798/798. Один раз 60 слотов нельзя использовать как стабильную no-pool характеристику.

Это указывает на загрузку весов/ожидания I/O, а не вычислительную работу Python. При идеальной последовательной read-transfer скорости 3 GB/s даже 48.14 GB потребуют 16 s, до копирования, pinned registration, CUDA allocations и остальных этапов; 3 GB/s не измерены на этой машине. Реальный разрез времени по стадиям нужен отдельно. Не обещаем старт за N секунд.

## Новый опциональный native startup mirror coalescing

HYPER_HMS_STARTUP_COALESCE=1 — отдельный эксперимент, не включён по умолчанию и не часть decode/prefill throughput result. В existing native Windows Nemo single CUDA (40 blocks, 28 routed, 512 experts, 10 used, no draft/batch/split), при direct-I/O mirror setup с обычным исходным shard, без другого storage replica plan, при дополнительном 128 MiB host headroom:

- Сортированные неизменяемые gate/up/down spans с теми же источниками и destination pointers; объединяются соседние intervals в sector-aligned window до 8 MiB с допустимым gap максимум sector. Один batch не больше четырёх windows, scratch 32 MiB, дополнительный bounded bounce buffer не больше 36 MiB. Сравнение file handle identity до и после чтения сохраняется.
- Старый reader делит каждый span на pieces до 1 MiB. Новый startup path имеет больший лимит 8 MiB только для этих windows, использует обычный IOCP completion/retirement, потом копирует точные исходные байты в прежние mirror slots. Нет GPU копирования в эту scratch, нового постоянного mirror, изменения GGUF, cache membership, точности или context. Не переписываются weights/файлы.
- Если порядок spans не подходит, недостаточно host headroom, offset alignment/reader не подходят, allocation/read/identity check неудачны — прежний путь; при отказе после частичной записи перечитываются все spans shard обычным reader, никаких частично опубликованных slots. Публикация mirror и pinning остаются после полного результата.
- Фактический startup log для успешно выполненного shard: HyperStrata startup coalesced: payload=<bytes> submitted=<bytes> windows=<count> fallback=<bytes> ms=<measured>. submitted — размер окон, включая page alignment/gaps, windows — логические окна (не число физических SSD transactions); при fallback логируется явный переход. Не выдаём scatter за прямой DMA landing into mirror.
- Цель — меньше мелких requests/sector-edge bounce и более последовательный SSD load; лишние gap bytes, копирование и меньшая очередь могут оказаться медленнее на конкретном NVMe. Сначала сравнить обычные startup measurements пользователем с неизменным config/source/placement и фактическими log receipts. По cloud статической сборке измерить эту Windows/RTX/NVMe конфигурацию нельзя. Не запущено ни одной модели, теста или GPU probe в рамках этих изменений.
