# HyperStrata: локальный CLI, HAT и проверка скорости

На Windows вызывай **`hyperstrata.cmd`** из корня распакованного проекта. Нативный **`hyperstrata.exe`** выполняет инференс; Python управляет запуском, передаёт запросы старому совместимому API и измеряет хост. Так же устроен `python3 hyperstrata.py` на Linux. Не запускай новый 95B движок рядом с уже загруженным: они конкурируют за те же 12 ГБ VRAM и 64 ГБ RAM.

Полная инструкция сборки и диагностики: [Windows 0.1.1: TEMP, MSVC, CUDA и журналы](HYPERSTRATA-WINDOWS-BUILD-RU.md).

## 1. Проверить и запустить

PowerShell; замени пути примеров своими. Если сохранилось рабочее окружение PolyStrata, его **интерпретатор с уже установленными библиотеками** можно использовать без обновления или повторной установки:

```powershell
$env:HYPERSTRATA_PYTHON = 'D:\PolyStrata-890\terminal\.venv\Scripts\python.exe'
.\hyperstrata.cmd doctor
.\hyperstrata.cmd doctor --json
.\BUILD-HYPERSTRATA.bat
$cfg = 'D:\PolyStrata-890\terminal\strata-nemo-example.json'
.\hyperstrata.cmd serve --config "$cfg" --port 8080
```

Сборка использует собственные исходники этого дерева и существующий toolchain. CLI не запускает `UPDATE.bat`, не устанавливает пакеты и не ищет инференс-бинарь PolyStrata в PATH. Можно передать `--exe D:\my-build\hyperstrata.exe` или задать `HYPERSTRATA_EXE`. Приоритет по умолчанию: `terminal/engine-hyper`, `bin`, `build[/Release]`, корень поставки и локальные каталоги сборки. Инструменты ищутся отдельно: `HYPERSTRATA_INSPECTOR`, `HYPERSTRATA_QUANTIZER`, `HYPERSTRATA_GPU_PROBE`. При отсутствии нужного бинаря команда **завершается ошибкой**, не подменяет его другим движком. `doctor` остаётся доступен, даже если движок ещё не построен.

Один запрос или интерактивный чат, когда сервис не запущен:

```powershell
.\hyperstrata.cmd run --config "$cfg" --prompt "Сколько будет 17*13?" --max-tokens 256
.\hyperstrata.cmd run --config "$cfg"
.\hyperstrata.cmd run "D:\models\my-model-00001-of-00002.gguf"
.\hyperstrata.cmd inspect "D:\models\my-model-00001-of-00002.gguf"
```

`run` поднимает **свой** сервер на свободном loopback-порту и закрывает только его. `run --prompt ... --json` возвращает исходный ответ Chat Completions в stdout, прогресс движка в stderr. `serve` по умолчанию слушает 127.0.0.1 и использует порт из конфига либо 8080. Занятый порт не освобождается. Если хочешь **сознательно** запустить ещё одну копию, требуется другой порт и `--allow-concurrent`. Внешний доступ, скачивание удалённых картинок и запуск MCP-подпроцессов по умолчанию недоступны; действующий API-ключ сохраняется для `serve`. Пользовательские tools в API не равны запуску внешнего MCP. Всегда бери **доверенные** конфиги; ссылки на локальные файлы и параметры native в них имеют силу.

Выбор модели: `--config` указывает готовый JSON. `HYPERSTRATA_CONFIG` задаёт его по умолчанию; с явным именем модели он игнорируется. Без конфига CLI ищет run JSON `strata-*.json` рядом с `terminal` и в указанных `--config-dir`, сопоставляя ID или существующий путь к GGUF. Неоднозначность — ошибка, не случайный выбор. Для чистого GGUF CLI читает родную BPE-разметку/шаблон в приватную временную папку, ставит начальное окно **4096** и не предполагает оптимальные настройки. Без совместимого tokenizer/template будет явная ошибка; для Nemo допускается поставляемый шаблон. Для 95B лучше взять свой реальный конфиг с геометрией, лимитами и vision. `inspect` показывает метаданные и типы тензоров, **не** гарантирует, что архитектура работает или модель поместится.

Используется исходный сервер: Chat Completions, Anthropic Messages, count_tokens, Responses, SSE, управление очередью/отменой, JSON Schema, tools/reasoning и веб-панель должны вести себя как в исходной версии (не добавлены выдуманные endpoints). Для переключения моделей через API добавляй только разрешённые конфиги: `serve --config A.json --also-config B.json`. Каждый получает свой приватный рабочий JSON и свой native executable HyperStrata. Автопереключение по имени из чужого запроса отключено. Исходный run JSON, GGUF и expert-profile не перезаписываются. Рабочие копии expert-profile и явные каталоги префиксов/сессий отделены, поэтому старт не использует разогретый файловый кэш старого эксперимента. Не используй одноразовый managed-сервер в качестве долговременного архива диалогов.

## 2. Что измеряет HAT

```powershell
.\hyperstrata.cmd autotune --scratch-dir D:\Temp --size-mib 16 --repeats 3 --device 0 --output ".\hat-5070.json"
.\hyperstrata.cmd profile --path ".\hat-5070.json"
```

Каталог scratch должен существовать. Без `--output` используется новый профайл в `%LOCALAPPDATA%\HyperStrata\profiles` / `$XDG_DATA_HOME/HyperStrata/profiles`; `profile` без пути читает последний из них. Существующий файл **не перезаписывается**. Формат `hyperstrata.hat.v1`: время UTC, видимая топология CPU, RAM, имя GPU/драйвера/VRAM из NVIDIA SMI, контрольные суммы host CLI, собранного native и, если есть, CUDA probe. Нет NVIDIA SMI или метаданных — поле отсутствует/помечено unavailable, это не означает, что физически GPU точно нет.

* RAM: 8 копирований выбранного буфера на образец; показаны B/s полезной нагрузки, не физический трафик шины или паспортная скорость DDR. Влияние CPU-кэша не устраняется.
* Диск: создание приватного временного файла в `--scratch-dir`, запись с flush + fsync и чтение после перемотки. **Чтение из тёплого файлового кэша**; не raw NVMe и не оценка Linux direct I/O. Запись payload не превышает `size_mib × repeats` (1–64 МиБ, 1–7 повторов). Сохраняются все samples и медиана; временный файл удаляется.
* Если собран собственный `hyperstrata-gpu-probe`, только **autotune** вызывает `--device N` с тайм-аутом. D2D, pinned H2D/D2H — GB/s полезной нагрузки (десятичные), latency — микросекунды на запуск крошечного kernel по CUDA events. Не теоретическая полоса памяти, не чистая задержка CPU API, не замер конкретного GEMM и не tok/s. Отсутствие карты/драйвера/пробы даёт not_measured. Замеры HAT **не меняют выбранные kernels**, GGUF, контекст или исходные конфиги.

## 3. Измерять декодирование отдельно

Закрой текущий 95B сервис вручную. Исходный конфиг эталона должен указывать исходный `strata-poly.exe` и рабочие веса/токенизатор/профиль. Кандидат — свежесобранный HyperStrata:

```powershell
.\hyperstrata.cmd benchmark --config "$cfg" --candidate-config "D:\bench\candidate.json" --tokens 256 --records 128 --repeats 3 --output ".\nemo-ab.json"
```

Без `--candidate-config` обе стороны используют тот же исходный конфиг; без `--baseline-exe` A берётся из этого конфига. Оба бинаря запускаются **только** в явном A/B эксперименте. Новая команда не обновляет другие процессы. Критерии: ровно одна активная последовательность, те же физические шарды, алгоритм tokenizer/template/context, одинаковые новые/cached prompt tokens, равный бюджет реально декодированных токенов, отдельные первоначально одинаковые expert-profile, детерминированный текст/reasoning и контрольные ответы. Отчёт разделяет native decode, prefill и HTTP TTFT; синтетическая подмена для пользователя не предусмотрена. Ключ `--reverse` меняет порядок; `--require-candidate-drafts` требует реально наблюдавшийся draft. Контрольные ответы не доказывают качество модели на произвольной задаче. Отдельный profiling (не включать в замер скорости): `tools/bench/nemo_decode_ab.py profile --help`.

## 4. Политики и HAQ

* **Balanced** (`--policy balanced`, default): текущие настройки выбранного конфига. Это не автоматически «оптимальный» профиль.
* **Custom** (`--policy custom --config my.json`): явно выбранный пользователем профиль, изолированное выполнение.
* **Maximum Quality** (`--policy maximum-quality`): сохраняет **исходные** GGUF/квант, отключает drafting/MTP и lookup; это консервативный режим сравнения, а не восстановление уже потерянной точности. Другие явные параметры, например тип KV, наследуются. Автоквантизация не применяется.
* **Maximum Performance**: `serve --config candidate.json --policy maximum-performance --qualification nemo-ab.json`. Принимает **только собственный доверенный** A/B-файл этой версии с двумя прошедшими проверками ответов, тремя повторами на prose и code и улучшением медианы native decode **в обоих**. 200 tok/s — цель, а не произвольный порог пригодности. Сверяются SHA бинаря/точного конфига/представления токенизатора/источников фронтенда/исходного expert-profile, реальные пути/размер/mtime всех шардов, железо/драйвер, окружение и наличие GPU в telemetry. При transient `--candidate-env`, неизвестной GPU, несовпадении хотя бы одного поля, `parallel != 1` или другой модели — отказ. Меняя параметры, запиши их в проверяемый конфиг. Проверка не хэширует все 50 ГБ весов и не защищает от подделки чужого JSON; не используй отчёты из интернета. Это выбор одной реально проверенной конфигурации, не доказательство глобального максимума.
* **Ultra Low Memory**: нет универсально квалифицированного пресета для конкретной машины, модели и рабочего контекста. `ultra-low-memory` возвращает ясную ошибку вместо скрытой смены точности/контекста. Для своего прошедшего тесты ограничения используй `custom`.

```powershell
.\hyperstrata.cmd quantize --model ".\experiment.gguf" --tensor "example.weight" --format q8_0 --cache ".\haq-cache"
.\hyperstrata.cmd cache inspect --cache ".\haq-cache"
.\hyperstrata.cmd cache clean --cache ".\haq-cache" --key KEY_FROM_INSPECT
```

HAQ — отдельная **реальная CPU конверсия одного поддержанного тензора**. `cache clean` удаляет одну запрошенную запись. Не меняет используемые inference веса и не обещает ускорить работающую модель. Форматы: `fp16`, `bf16`, `q8_0`, `q6_k`, `q5_0`, `q4_0`, `iq4_nl`. `fingerprint --model FILE` печатает идентификатор HAQ; `prepare --model FILE --cache DIR --plan FILE --workers 2` обрабатывает явно перечисленные тензоры; опциональный `--telemetry FILE` использует указанный локальный файл наблюдений. Ни одна из этих команд не переключает веса работающего сервера.

### Тесты

`python tests/hyper_host/test_cli.py -v`; для CPU-helper-проверки собери native цели или укажи пути через переменные из раздела 1. HTTP- и A/B-smoke на POSIX используют *только тестовый* stand-in протокола с искусственными IDs; это проверяет настоящий HTTP/CLI, но **не** делает результат измерением Mistral. Отдельно запускай исходные служебные тесты из `terminal`: `python -m unittest serve.test_mistral serve.test_family_parsers serve.test_anthropic_base_url serve.test_structured serve.test_queue_keepalive serve.test_control_cancel serve.test_models serve.test_quiet_cancel`. В облаке не проверялись настоящий NVIDIA inference на RTX 5070, Windows Job Object, реальные 95B weights и скорость их загрузки.

Отдельно: [локальные изображения и web-чат](HYPERSTRATA-VISION-API-RU.md).
