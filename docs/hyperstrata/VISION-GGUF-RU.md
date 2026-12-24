# GGUF, фотографии и мультимодальность

HyperStrata 0.1.1 сохраняет нативный путь загрузки моделей и их графов. Это ревизия исходников; в этом цикле по просьбе владельца **не запускались тесты, модель, аппаратные прогоны или бенчмарки**. Сборка не подтверждает качество ответов на картинки.

## Windows: поставить визуальный backend

`BUILD-HYPERSTRATA.bat 6` теперь собирает **три отдельных реальных программы**: основной нативный runtime HyperStrata, CPU reader `hyperstrata-vision.exe` и CUDA reader `hyperstrata-vision-cuda.exe` из `terminal/tools/vision`. Последние два используют собственные vision towers PolyStrata, а не внешнее облачное API. Обе программы лежат рядом с engine в `terminal/engine-hyper`. Чтение картинки на CPU не требует CUDA; для GPU reader CUDA требуется. Для NemoChonk используется **CPU Pixtral**, а не обещание CUDA Pixtral (его ядра отсутствуют в текущем дереве).

`hyperstrata.cmd doctor --json` показывает найденные локальные reader-файлы. Наличие файла означает только доступность executable, не успешный аппаратный запуск. Старый внешний `vision.exe` из импортированного PolyStrata config не используется молча: managed launcher выбирает свой reader. Для явно выбранного другого локального совместимого reader есть `--vision-exe`.

## Существующий NemoChonk config (лучший путь для RTX 5070)

```powershell
$env:HYPERSTRATA_PYTHON = "D:\PolyStrata-890\terminal\.venv\Scripts\python.exe"
.\hyperstrata.cmd serve --config "D:\PolyStrata-890\terminal\strata-nemochonk-heretic.json" --vision-mode cpu --port 8080
```

Если в config уже есть правильный локальный `vision.mmproj`, он сохраняется. Если его нет, передайте `--mmproj "D:\models\mmproj-...-BF16.gguf"`. Указывайте именно проектор, совместимый с вашей ревизией модели (совпадение размерности не доказывает совпадение весов). Исходный config и веса от этого не изменяются. Перезапустите старый PolyStrata только после завершения HyperStrata: двум моделям одновременно может не хватить RAM/VRAM.

Explicit `--context 262144` изменяет только временный run-config. Это не гарантия вместимости контекста. По умолчанию сохраняется выбранный пользователем контекст; исходная настройка не уменьшается.

Для прямого старта нового GGUF (пока без настраиваемых вручную параметров 95B):

```powershell
.\hyperstrata.cmd run "D:\models\model-00001-of-00002.gguf" --context 8192 --mmproj "D:\models\mmproj.gguf" --vision-mode cpu --image "D:\Pictures\example.png" --prompt "Describe this picture in detail"
```

`--image` повторяется до восьми раз для одного запроса. Для CLI используются только явно указанные локальные файлы, упакованные в OpenAI-compatible data URL. Для большого NemoChonk предпочтителен уже настроенный config, включая бюджет GPU/RAM и tokenizer. В случае составного GGUF launcher находит первую часть и проверяет наличие всех соседних файлов; C++ loader дополнительно проверяет номера частей и таблицу тензоров. Не переименовывайте shard-файлы по отдельности.

## Локальный API

OpenAI: `POST /v1/chat/completions`, содержание message — массив `{"type":"text","text":"..."}, {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`. Anthropic: `POST /v1/messages`, блок `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}`. Несколько изображений передаются несколькими блоками. Локальная панель и API остаются на loopback. Managed CLI включает offline: Интернет-фото не скачиваются автоматически; локальные файлы и data URI работают в соответствии с серверной валидацией.

Реальная цепочка в коде:

1. HTTP frontend нормализует типы контента, извлекает картинки. `terminal/serve/server.py` управляет reader-процессом и очередью.
2. `terminal/tools/vision/strata_vision.cpp` → `own/own_reader.cpp` → геометрия mmproj, image preprocessing, CPU/GPU tower → SVE1 записи float32 ширины embedding_size.
3. `Service.prepare` в native API wrapper разворачивает маркеры изображения в шаблоне. Mistral использует собственные `[IMG]` и `[IMG_END]` (шаблон `mistral_nemochonk.jinja`), Pixtral читает projector embeddings.
4. `GENI` / `BGENI` передают SVE1 в C++ `engine/src/poly/main.cpp::take_pictures`. Там проверяется формат записи, ширина, число токенов, порядок, затем `Engine::images` и `embed_token` подставляют реальные embeddings. Это не OCR, не текстовое описание, не внешняя модель.
5. Native engine применяет архитектурно соответствующие позиции, attention и cache. Дальше используется обычная генерация и streaming.

CPU fallback для CUDA reader сохраняет выбранный бюджет изображения. Если matching mmproj не найден или неподдерживаемый тип проектора, launcher завершает запуск с понятной ошибкой вместо объявления поддержки.

## Что поддерживают файлы

- **GGUF v3**, один файл или sharded, исходные квантования MXFP4/NVFP4/Q/IQ и специализированные форматы только там, где есть соответствующие backend kernels; `inspect` показывает известные размеры тензоров, unknown types явно отмечаются.
- Native model registry: `qwen4exp`, `qwen35moe`, `clover_moe`, `gemma4`, `nemochonk`, `glm5-next` / `glm5next`, `deepseek4`, `lfm2moe`, `flint`, `kolibri1`, `inkling2_loop` / `inkling2`, `laguna`. У каждой архитектуры свои ограничения; например, Nemo native adapter отсутствует на Metal/SYCL. Сохранены унаследованные отдельные backend-пути в исходниках (например, Hy4); новая unified Poly CLI не делает вид, будто их параметры совместимы.
- GPU vision towers в коде: `qwen3vl_merger`, `gemma4v`, `minicpmv4_7`, `inkling2v`. CPU дополнительно `pixtral`. Конкретный проектор должен соответствовать поддерживаемой геометрии и формату модели. Не каждый GGUF — мультимодальный: текстовые модели без image tokens/подходящего проектора фото не понимают.
- **SafeTensors**: новый явный offline import в GGUF для двух семейств, чей converter и native adapter присутствуют. Совместимость с произвольным HF model, прямой inference по raw SafeTensors и конвертация NemoChonk не заявляются. Встроенный уже vendored converter использует Python/Torch/Transformers, дополнительные зависимости для конкретной архитектуры, локальные файлы и не активирует download. `--outtype bf16` по умолчанию; выбор более низкой точности только явно.
- Нет доказанной поддержки произвольного Llama/Kimi/MiniMax/MiMo только потому, что их GGUF читается. Их реальный native model graph в этом fork отсутствует. Регистрация нового model family требует реализации graph/tensors + kernels, а не одного названия.

### Локальный импорт SafeTensors

```powershell
.\hyperstrata.cmd import-hf "D:\models\Qwen3.5-MoE-HF" --output-dir "D:\models\Qwen3.5-converted" --outtype bf16 --mmproj --split-max-size 4G
```

Входной каталог должен содержать `config.json`, tokenizer, safetensors и индекс для шардов. Динамический код HF и pickle-файлы отклоняются. Новый output каталог не может находиться внутри исходного. Команда не запускает модель и не скачивает зависимости; если Python-конвертеру не хватает установленных зависимостей, он завершится с ошибкой. Оставшийся output каталог может содержать частичные данные, не используйте их как готовую модель до успешного завершения и появления `hyper-import.json`. Для редких форматов (включая уже квантованный Nemo MXFP4) используйте исходный GGUF, не конвертацию.

Текущая проверка была статической, с компиляцией для Linux CPU и SM120. **Физический Windows, RTX 5070 и работа на реальном mmproj намеренно не проверялись**.
