# HyperStrata: фотографии через локальный API

Веб-панель наблюдает за движком, но не содержит чата. Распознавание фото доступно через совместимый клиент или CLI. Существование обработчика не доказывает точность на конкретном снимке или скорость на RTX 5070.

## С чего начать

1. Собери native HyperStrata и нужный vision reader, используй **свою** локальную текстовую модель и соответствующий ей vision projector GGUF. Для Mistral 5 Nano / NemoChonk нужен его Pixtral mmproj, в этом дереве обработчик картинок **CPU**. Сам текстовый движок продолжает работать по настройкам GPU в run-конфиге. Файлы с совпадающей размерностью не обязательно являются обученной парой.
2. Запусти из PowerShell. Если в готовом JSON секция `vision` уже задана, HyperStrata найдёт *собственный* reader, а пути данных сохранит. Если в JSON нет секции зрения, передай `--mmproj`.
   ```powershell
   .\hyperstrata.cmd serve --config "D:\models\strata-nemo.json" --mmproj "D:\models\mmproj-BF16.gguf" --vision-mode cpu --port 8080
   ```
   `--vision-mode auto` выбирает CPU, а не незаметные выделения VRAM. На поддержанном GPU-projector можно явно выбрать `gpu`: локальная программа `hyperstrata-vision-cuda.exe`; запасной CPU reader, если собран, `hyperstrata-vision.exe`. Искомые native лежат рядом с engine или в `terminal/engine-hyper`. Для Pixtral явный запрос GPU будет отвергнут. Для отдельного CUDA reader действует та же допустимость ленивой загрузки, что для старого NVIDIA reader: это не перевод CPU-конфига на GPU; явный `vision.elastic`, ограничения карты/параллелизма и режимы с конфликтующими кэшами учитываются. На других моделях см. `terminal/hyper_vision.py`: учитываются архитектура/проектор и ширина. `--vision-mode off` — текст без изображений. Никогда не загружается недостающий mmproj из сети.
3. Подключи свой клиент к `http://127.0.0.1:8080/v1`. Самостоятельный пример ниже. Панель `http://127.0.0.1:8080/` показывает Monitor; `/#ttrace` открывает **отдельное** представление трассировки. Без записанных trace events оно показывает только доступную историю с пометкой fallback.
4. CLI может принять файл командой `hyperstrata.cmd run --config <путь-к-JSON> --vision-mode cpu --image <фото.png> --prompt "Describe this photo."`. Это отдельный запуск, **не запускай вторую копию 95B рядом с работающим сервером**. Для уже работающего сервера используй API.

## Реальный вход: два изображения с диска (OpenAI Chat)

Самодостаточный пример для **клиента**, Python 3 и стандартная библиотека. HTTP направлен только на `127.0.0.1`; подставь собственные PNG. Ровно в этом порядке изображения дойдут до подготовки prompt.

```python
import base64, json, os, urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8080"
headers = {"Content-Type": "application/json"}
if os.environ.get("STRATA_API_KEY"):
    headers["Authorization"] = "Bearer " + os.environ["STRATA_API_KEY"]

def call(path, body=None, extra=None):
    req = urllib.request.Request(BASE + path, headers={**headers, **(extra or {})},
                                 data=None if body is None else json.dumps(body).encode())
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)

model = call("/health")["model"]
def png(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")

parts = [{"type": "text", "text": "Describe one difference between the first and second photos."},
         {"type": "image_url", "image_url": {"url": png("first.png")}},
         {"type": "image_url", "image_url": {"url": png("second.png")}}]
answer = call("/v1/chat/completions",
              {"model": model, "messages": [{"role": "user", "content": parts}],
               "max_tokens": 256, "reasoning_effort": "low"})
print(answer["choices"][0]["message"]["content"])
```

OpenAI Chat: base64 передаётся **в data URL**, не в поле `file_id`. Клиент без браузера на том же сервере также может указать абсолютный локальный путь или `file:///C:/Images/photo%201.png` вместо строки `data:…`; файл разрешается **на машине сервера, не клиента**. UNC/сетевые пути блокируются, untrusted browser origins не получают права читать локальные файлы. Можно послать HTTP(S)-URL прежнему API, но managed HyperStrata запускает `--offline`: **удалённый URL отвергается**, не пробуется через другой сервис. Работа без сети не требует отключать API-ключ.

## Anthropic Messages и OpenAI Responses

Пользуйся `call` и `model` из предыдущего примера. Для Anthropic байты идут как **чистый base64**, без префикса `data:`. Для Responses `input_image.image_url` — строка data URL. Обе формы сохраняют **порядок** нескольких блоков.
```python
payload = base64.b64encode(Path("first.png").read_bytes()).decode("ascii")
blocks = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": payload}},
          {"type": "text", "text": "What is in this picture?"}]
msg = call("/v1/messages", {"model": model, "max_tokens": 256,
                            "messages": [{"role": "user", "content": blocks}]},
           {"anthropic-version": "2023-06-01"})
print([b["text"] for b in msg["content"] if b["type"] == "text"])

resp = call("/v1/responses", {"model": model, "max_output_tokens": 256,
             "input": [{"role": "user", "content": [
                 {"type": "input_text", "text": "Describe it briefly."},
                 {"type": "input_image", "image_url": "data:image/png;base64," + payload}]}]})
print(resp["output"])
```

Не передавай PDF и не переименовывай его в PNG. JPEG/PNG/BMP/GIF идут нативным путём, когда не нужно преобразование. Для WebP/TIFF/AVIF, уменьшения размера и некоторых EXIF-поворотов нужен Pillow **соответствующей сборки**; поддержка декодером обязательна. GIF не трактуется как видеоклип. У HTTP обработчика есть предел тела запроса; sidecar reader допускает до **32 МиБ на исходный файл** (data/local/download). Неправильный base64, пустой файл, file_id без данных, неизвестная архитектура, несовместимый projector, отсутствие reader или нехватка визуального контекста не превращаются в молчаливый текстовый ответ. При некоторых архитектурах изображение внутри *результата инструмента* обрабатывается иначе, чем пользовательское; примеры показывают пользовательский вход.

## Потоки, инструменты, JSON и очередь

* Для Chat добавь `"stream":true,"stream_options":{"include_usage":true}` и читай SSE `data: …`; `choices[].delta.content` — ответ, `delta.tool_calls` — фрагменты вызовов. У Mistral настройки reasoning зависят от шаблона: `low` — наименьшее поддержанное; `off` не обещает полностью отключить размышление. Замер TTFT на клиенте веди отдельно от нативных `timings.prompt_per_second` и `predicted_per_second`; фиксируй, включает ли первая выдача reasoning. Эти показатели не взаимозаменяемы.
* Anthropic `"stream":true`: типизированные `message_start`, `content_block_*`, `message_delta`, `message_stop`; не жди OpenAI `[DONE]`. Responses также имеет собственную последовательность событий; после старта потока ошибки могут прийти *в событии*, а не как HTTP 4xx. Responses здесь stateless: это не облачное хранилище файлов и сообщений.
* OpenAI-функция: `"tools":[{"type":"function","function":{"name":"label","parameters":{"type":"object","properties":{"label":{"type":"string"}},"required":["label"]}}}]`. Anthropic: `"tools":[{"name":"label","input_schema":{"type":"object","properties":{"label":{"type":"string"}},"required":["label"]}}]`. Используй текстовый/визуальный prompt как обычно; формат вызова зависит от поддержки шаблоном конкретной модели. Получить JSON предложения вызова не означает исполнить внешний инструмент.
* Отдельный JSON-ответ в Chat: `"response_format":{"type":"json_schema","json_schema":{"name":"caption","strict":true,"schema":{"type":"object","properties":{"caption":{"type":"string"}},"required":["caption"],"additionalProperties":false}}}`. Объект в корне, поддерживаемая схема, установленные зависимости; не все JSON Schema формы подлежат ограниченному декодированию. Не смешивай данную инструкцию с принудительным вызовом tool в том же примере.
* `max_queue` / `queue_timeout` управляются на сервере. Занятость/тайм-аут — не ошибка картинки; клиент должен обработать HTTP-ошибку, а после начала SSE также терминальное событие ошибки. Встроенная очередь допускает обработку encoder отдельно; отсутствие картинки в итоговом ответе не повод перезапускать чужие запросы.

## Что показывают средства диагностики

`GET /health`: `images` — доступность входа с картинкой; `image_generation` — отдельная способность генерации. На `GET /v1/telemetry` (с API-ключом либо отдельным telemetry-key, если настроен) объект `vision_reader` показывает `available`, `state`, `implementation`. Для sidecar: желаемый и **активный** device, активный CPU fallback, собственное сообщение reader о backend, число **записей** кэша и настроенный предел визуальных токенов. У спящего reader `active_device:null`, а не выдуманный GPU; `max_image_tokens` — лимит, не число токенов снимка. Чтение телеметрии не загружает reader. `GET /v1/status`, `/metrics`, `/metrics/prometheus` и вкладки Monitor/Requests остаются точками наблюдения за очередью и текстовой генерацией.

HAT-файл датирован и фиксирует CPU/RAM, NVIDIA inventory, диск, версии и опциональные нативные измерения. Этот файл не обновляется после каждого запроса, не определяет автоматически качество зрения или точность модели. Профиль Maximum Performance v2 привязан к фактическому reader/CPU fallback, пути/size/mtime projector и текущему окружению. Его A/B относится к **текстовому single-stream decode**, не удостоверяет скорость/точность image encoder. Старый v1 для нового профиля не подходит.

**Карта кода:** `terminal/hyper_vision.py` (model↔projector и выбор reader); `terminal/serve/frontend.py::_image_source/_parts_of/images_of` (единая форма и порядок); `terminal/serve/responses.py::_content` (Responses); `terminal/serve/server.py::Vision.load/normalize/encode_all`, `Service.prepare/vision_status` (выбор транспорта, позиций, очередь и кэш); `terminal/serve/server_parts/engines.py::network_path` (ограничение путей); `terminal/hyper_qualification.py` (привязка профиля).
