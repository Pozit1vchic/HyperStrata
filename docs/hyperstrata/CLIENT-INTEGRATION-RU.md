# HyperStrata 0.1.8 — локальные клиенты и проверка актуальной сборки

Поддержка реализована поверх существующего нативного GGUF-движка и его API, а не через замену движка или облачную модель. Сетевой интерфейс при `hyperstrata.cmd serve` остаётся локальным (`127.0.0.1`). Здесь не устанавливаются клиенты, веса, библиотеки, не запускаются тесты или контрольные запросы. Для работы на Windows требуется собственная сборка пользователя. Совместимость с конкретной версией Codex/Claude Code в этом цикле подтверждена статическим сравнением API и конфигурации, **но не живым запуском**.

## Быстрый запуск

В PowerShell, из корня проекта:

```powershell
Set-Location 'D:\HyperStrata'; $env:HYPERSTRATA_PYTHON='D:\PolyStrata-890\terminal\.venv\Scripts\python.exe'; .\BUILD-HYPERSTRATA.bat 6
```

Обычный сервер, один раз загружает модель, `vision` на CPU:

```powershell
.\hyperstrata.cmd serve --config 'D:\PolyStrata-890\terminal\strata-nemochonk-heretic.json' --vision-mode cpu --port 8080
```

Если сначала нужно быстро открыть интерфейс/подключить клиент, можно отложить загрузку весов:

```powershell
.\hyperstrata.cmd serve --config 'D:\PolyStrata-890\terminal\strata-nemochonk-heretic.json' --vision-mode cpu --port 8080 --lazy
```

`--lazy` готовит API без модели; первая генерация или явный Load всё ещё ждут обычную загрузку. Это **не** ускорение самих весов/инференса, не режим квалификации PERF400. Статус API и модели различается. `--no-console` отключает встроенный web console, API остаётся доступным.

## Codex CLI / Claude Code

В другом окне PowerShell, когда HyperStrata слушает указанный порт, а официальный CLI уже установлен:

```powershell
Set-Location 'D:\HyperStrata'; .\hyperstrata.cmd client codex --port 8080 --cwd 'D:\MyProject'
.\hyperstrata.cmd client codex --port 8080 --cwd 'D:\MyProject' -- exec 'Explain this project'
.\hyperstrata.cmd client claude-code --port 8080 --cwd 'D:\MyProject'
.\hyperstrata.cmd client claude-code --port 8080 --cwd 'D:\MyProject' -- -p 'Explain this project'
```

- Только настоящий активный model ID (или указанный сервером alias), фактический context window, проверка `/health`, `/v1/status`, `/v1/models`. Метаданные GET не запускают генерацию. `--model` при необходимости выбирает alias активной модели; переключить другую модель сначала в самом сервере. Контекст не уменьшается молча.
- Codex получает отдельный временный `CODEX_HOME`, custom provider `hyperstrata_local`, `wire_api=responses`, SSE без WebSocket, без remote compaction; `model_auto_compact_token_limit` рассчитан из фактического окна. При `--output-cap` Codex использует размер для расчёта compaction, не выдаёт его за принудительный серверный cap. Claude Code получает отдельный временный `CLAUDE_CONFIG_DIR`, `ANTHROPIC_BASE_URL` **без** `/v1`, явное имя модели для главной сессии и вспомогательных моделей, context/output limits, отключение nonessential telemetry / updates. Малые окна ≤40K используют предусмотренный upstream simple mode. Для полноценной работы coding agents рекомендуем минимум 32K: системный prompt и инструменты сами занимают существенную часть окна; при <8192 запуск клиентом отклоняется.
- Запуск не трогает `~/.codex/config.toml` и `~/.claude/settings.json`, не делает login, не перезаписывает настройки разрешений и не добавляет опасные bypass-флаги. Пользовательские прежние сессии не загружаются: рабочий профиль временный (новая локальная сессия на каждый запуск). Системные/организационные managed policies остаются применимы. Нельзя передать флаги, которые подменят созданный provider/model/config/auth. `--` отдельно отделяет аргументы установленного клиента от аргументов HyperStrata.
- Аргументы передаются непосредственно процессу, без shell. На Windows используется native `.exe` или распознанная штатная npm `.cmd`-установка через её реальный JS entry point и установленный Node. Если CLI не найден, ничего автоматически не скачивается; можно указать `--client-exe 'C:\path\to\codex.exe'` (или `claude.exe`). В режиме клиента не заполняются API-ключи в argv, файлах конфигурации или выводе.
- Локальный ключ, если сервер защищён: перед запуском клиента установите **один ключ именно своего HyperStrata API** в `$env:HYPERSTRATA_API_KEY` (или существующий `STRATA_API_KEY`). Не используйте ключ ChatGPT/Anthropic. Для сервера без ключа внутренний placeholder `hyperstrata-local`; клиент не отправляет имеющиеся облачные ключи. Реальный ключ хранится только в окружении родителя и нужного дочернего клиента. Codex exclusion ограничивает его передачу в shell-инструменты. CLI не является полноценным сетевым sandbox: самостоятельные инструменты клиента и управляемые политики остаются под его контролем. Нет автоматического перехода на cloud provider при ошибке.

## Экспорт конфигурации (без запуска CLI)

```powershell
.\hyperstrata.cmd connect codex --port 8080 --output '.\hyper-codex.toml'
.\hyperstrata.cmd connect claude-code --port 8080 --output '.\hyper-claude-reference.json'
.\hyperstrata.cmd connect opencode --port 8080 --output '.\hyper-opencode.json'
.\hyperstrata.cmd connect cline --port 8080
.\hyperstrata.cmd connect openai --port 8080
```

Экспорт всегда создаёт только новый явно выбранный файл или печатает stdout; существующий файл не заменяет. В экспорт **не** помещается реальный токен, даже его часть. Codex TOML использует имя env `HYPERSTRATA_API_KEY`; OpenCode JSON — env-подстановку. Claude Code JSON — справочный блок переменных для собственной shell/IDE, не готовый файл глобальной настройки: ключ надо прокинуть отдельно в `ANTHROPIC_AUTH_TOKEN`. Для Cline выбирается OpenAI Compatible; Base URL `http://127.0.0.1:8080/v1`, model ID, context, max output, supports images согласно метаданным. При выключенной авторизации, в ручном клиенте, которому нужен непустой API key, укажите `hyperstrata-local`.

Без запущенного сервера можно только подготовить явный непроверенный экспорт:

```powershell
.\hyperstrata.cmd connect codex --offline-config --port 8080 --model 'nemochonk-nano-95b-a7b-heretic-mxfp4-moe' --context 262144 --output '.\hyper-codex.toml'
```

Здесь значения взяты из явных аргументов; они не являются discovery результата. Для запуска через `client` требуется реально работающая API. `--vision` у offline export только явное описание, а не включение/смена устройства. Запросы продолжают идти через оригинальный image input/GGUF и CPU vision — они не требуют облачных encoders.

## Протоколы и ограничения

| Клиент | Протокол |
|---|---|
| Codex CLI | `POST /v1/responses`, SSE, полный stateless `input` на каждом запросе, tool calls/results, reasoning replay, local compaction |
| Claude Code | `POST /v1/messages`, SSE, `POST /v1/messages/count_tokens` (токенизация шаблона, для изображений не гарантирует точное число визуальных embeddings), `GET /v1/models` |
| OpenCode, Cline, SDK | `POST /v1/chat/completions`, SSE, `GET /v1/models` |

Новая обработка Anthropic model list/retrieve включается заголовком `anthropic-version`; OpenAI-список остаётся прежним. Anthropic discovery возвращает действительные локальные model IDs, `created_at` (required API field) с epoch-сентинелом, потому что дата публикации GGUF неизвестна, корректную постраничность, request-id. Длинные ожидания prefill/очереди посылают документированные typed `ping` события каждые 15 с, с лёгкими SSE-комментариями между ними. Responses отклоняет неправильные типы envelope/reasoning и malformed bool вместо молчаливой смены потокового режима. Существующий wire format остальных вызовов не менялся. Запросы, требующие remote Response storage/conversation IDs, WebSocket, hosted cloud tools, remote compaction, образ другого провайдера, не реализованы и не эмулируются. Локальная модель не превращается в ChatGPT или Claude; её качество инструментальных вызовов необходимо проверять на реальных задачах.

Первичные документы, сверены 24.12.2026:
- [OpenAI Codex config reference](https://developers.openai.com/codex/config-reference): custom provider, Responses, SSE timeout, remote compaction capability, context, auth `env_key`, CLI credential isolation.
- [OpenAI Codex CLI reference](https://developers.openai.com/codex/cli/reference) и [advanced configuration](https://developers.openai.com/codex/config-advanced): per-invocation `-c`, home/config layers; managed settings не обходятся.
- [Claude Code LLM gateway](https://code.claude.com/docs/en/llm-gateway-connect), [gateway protocol](https://code.claude.com/docs/en/llm-gateway-protocol), [CLI reference](https://code.claude.com/docs/en/cli-reference), [settings](https://code.claude.com/docs/en/settings): base, bearer, model/aliases, discovery, settings source.
- [OpenCode provider/config](https://opencode.ai/docs/providers), [config](https://opencode.ai/docs/config), [Cline OpenAI-compatible](https://docs.cline.bot/provider-config/openai-compatible): explicit compatible endpoints, model, env credential refs.

## Защита от устаревшего `.exe`

В отчёте 0.1.7 SHA отличался, но отсутствовали даже новые безусловные HP-поля, значит нельзя считать их реально включёнными. Теперь обычная автоматическая загрузка выбирает только установленный бинарник с успешным `BUILD.json` данной версии: SHA-256 фактического файла, digest исходного release-manifest, product version. Другая папка с более старым `.exe` не выбирается молча. При ручном CMake можно явно указать `--exe`, однако до загрузки модели требуется нативный `--hyper-build-info` (`perf400_abi=18`, схема HP108, версия/manifest), а затем действительный INFO handshake повторно сверяется после старта. A-band оригинальный PolyStrata освобождён от HyperStrata-only marker в native matrix. Не прошедшая проверку сборка не получает “qualified”; исходный код/модель не заменяются автоматически. По этой же причине после обновления исходников требуется новая успешная сборка.

`perf400-candidate --enable hsd-wide8` теперь **сохраняет** оригинальный `--vram-pool` и требует контроль с тем же layout. Флаг `--wide8-control-output` из прежней версии больше не нужен: он отклоняется с объяснением, так как новый rollback tape резервируется до pool claim; самостоятельный no-pool baseline допустим, только если выбран явно, одинаково для A/B. Никаких обещаний 400/10000 на основании самого включения флагов.

### Обновление Runtime & Compatibility

Для активной модели сервер теперь добавляет в `GET /v1/models` поле `supports_tools` только если чат-шаблон сообщил обе возможности: рендер списка инструментов и вызовов. Это признак формата шаблона, не оценка качества агента. В профиле OpenCode больше нет безусловного `tools: true`; без прямого признака (включая offline-export) настройка выключена. Объявление локального ключа: `providers.hyperstrata.env=["HYPERSTRATA_API_KEY"]`, значение ключа не записывается. CLI Codex/Claude не стартуют заведомо несовместимую модель для агентного режима; с более старым сервером неизвестная поддержка сопровождается предупреждением. Экспорт Cline содержит отдельные значения подписанных полей Settings, а не инструкцию подменять глобальный settings.json.

Console → Models → Профили запуска читает тот же локальный реестр, что CLI. Можно сохранить **ссылку** на исходную модель или исходный конфиг и выбрать профиль по умолчанию для следующего запуска. Это не снимок временного состояния текущего процесса. Кнопки доступны только с локального адреса и не принимают файловых путей. Телеметрический доступ без основного API-ключа не даёт прав управления профилями. Имена профилей в Console: до 48 букв/цифр, дефис или подчёркивание. Уже запущенный запрос и его измерения не меняются.
