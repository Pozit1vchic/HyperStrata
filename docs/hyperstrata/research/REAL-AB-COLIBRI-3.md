# Colibrì: повторный глубокий разбор для HyperStrata 0.1.7 / FULL от 24.12.2026

**Состояние:** код изменён, измерений новых функций нет. Объект исследования этого разработчика — только Colibrì. Другие движки разбирают другие участники команды. Использована полная новая выгрузка пользователя `hyper-matrix-20261224-191115.json` (72 строки, 36 A/B пар, 6 загрузок, RTX 5070 SM120, 15 threads, prompt batch 2048, context 262144, no MTP). Ранее исследованный отчёт 23 декабря использован для контекста, а не для подмены показателей.

## 1. Первопричина провала длинного prompt в действительных данных

| Случай | A, median | B1, median | Отношение |
|---|---:|---:|---:|
| fresh pp2048 | 1920,30 | 1964,26 | 1,023 |
| fresh pp8192 | 2321,93 | 2470,76 | 1,064 |
| fresh pp32768 | 2166,24 | 2170,80 | 1,002 |
| tg256 | 77,27 | 85,47 | 1,106 |
| tg1024 | 79,67 | 81,69 | 1,025 |
| tg2048 | 65,71 | 78,67 | 1,197 |

Ни одно отношение нельзя объявлять причинным эффектом отдельной функции: B1 объединяет пять запрошенных экспериментов, четыре реально активировались, все загрузки имеют 798 слотов, но фактическое совпадение состава резидентов не подтверждено и 9 из 36 пар выдают разные ID. Старый baseline не публикует предложенные ниже новые границы. Нельзя считать 78,67 подтверждённым ускорением по одинаковой последовательности.

На `pp8192` B1 каждый раз `nemo_resident_residual_rows=8191`, capacity = 301 989 888 B; residual D2H = 0, начальный H2D = 301 953 024 B. На `pp32768` B1 все три запуска теряют преимущество: residency полностью выключается из-за недостаточной ёмкости. Trial 2:

- исходный prompt 32768, layer-major read 32767 (финальный token отдельно);
- residual H2D 48 316 907 520 B; D2H 47 108 984 832 B;
- expert payload H2D ещё 21 334 130 688 B, CPU 18 543 expert routes;
- совокупная residual передача 95 425 892 352 B, из которой исходная загрузка эмбеддингов 1 207 922 688 B, остальные 94 217 969 664 B — повторное перемещение одной и той же FP32 геометрии между слоями.

У Nemo 3 residual streams × 3072 float32 = 36 864 B на строку. Итого 32767 × 36 864 = 1 207 922 688 B; 40 слоёв дают 39 межслойных кругов. Убрать этот трафик можно без изменения битности, перестановки токенов, RoPE/context или математических формул. Но PCIe может быть full-duplex и overlap, поэтому нельзя делить сумму всех B на номинальную полосу и заявлять найденное время. Даже 100% удаление residual spill не гарантирует 10k: остаются загружаемые experts, attention, dense, CPU и синхронизации, а наблюдаемая загрузка GPU уже высокая.

## 2. Что делает именно Colibrì

Повторный `git ls-remote` 24 декабря подтвердил: main/HEAD `3f367b9bd0b426db1856948c0df94219e1b1a0b7`, dev [`35cc3ad372e965a6997b51e5d36507700f0ae217`](https://github.com/JustVugg/colibri/commit/35cc3ad372e965a6997b51e5d36507700f0ae217). Получены файлы именно этой ревизии для статического чтения. Новая ревизия не выдумана. Старый полный анализ остальных компонентов Colibri: [REAL-AB-COLIBRI-2.md](REAL-AB-COLIBRI-2.md).

### Nemo: планирование памяти, а не magic flash flag

1. [Prefill arena geometry, lines 3035–3075](https://github.com/JustVugg/colibri/blob/35cc3ad372e965a6997b51e5d36507700f0ae217/c/nemochonk_cuda.cu#L3035-L3075). Проведён явный layout с выравниванием, общими для superchunk residual/shortcut/latent/product buffers и двумя ring banks. Размер неизвестен заранее без учёта числа строк и размеров модели.
2. [Lines 3093–3127](https://github.com/JustVugg/colibri/blob/35cc3ad372e965a6997b51e5d36507700f0ae217/c/nemochonk_cuda.cu#L3093-L3127). Перед заимствованием завершаются promotions; локальная chunk=512, superchunk=16384 по умолчанию, ring width=64 банка, short prompt автоматически сужает ring. Размер — политика, а не универсальная скорость. Эксперт, которому досталось мало строк, может остаться на CPU.
3. [Lines 3134–3156](https://github.com/JustVugg/colibri/blob/35cc3ad372e965a6997b51e5d36507700f0ae217/c/nemochonk_cuda.cu#L3134-L3156). Ключевой приём: prefill на время занимает хвост GPU expert pool. Planner уменьшает superchunk, если workspace слишком велик. Недоступные resident entries удаляются из таблицы до обращения к рабочей области; CLOCK hand не выдаёт отданные слоты. После [финального fence](https://github.com/JustVugg/colibri/blob/35cc3ad372e965a6997b51e5d36507700f0ae217/c/nemochonk_cuda.cu#L3388-L3398) слоты возвращаются свободными. Такой алгоритм может менять resident set и цену его восстановления. Слепо портировать его в Windows VMM allocator нельзя.
4. [Lines 3230–3304](https://github.com/JustVugg/colibri/blob/35cc3ad372e965a6997b51e5d36507700f0ae217/c/nemochonk_cuda.cu#L3230-L3304), [3337–3388](https://github.com/JustVugg/colibri/blob/35cc3ad372e965a6997b51e5d36507700f0ae217/c/nemochonk_cuda.cu#L3337-L3388). Mixer по порядку строк, маршруты grouped через superchunk, загрузка выбранных весов один раз на группу, double bank с отдельной зависимостью читателя/писателя. Точный routing и overlap применены, а не просто описаны. Исторический ahead также может передать неиспользованные bytes; не копировать его без метрик.
5. [Nemo GPU-share/startup](https://github.com/JustVugg/colibri/blob/35cc3ad372e965a6997b51e5d36507700f0ae217/c/nemochonk_cuda.cu#L1539-L1565), [promotion](https://github.com/JustVugg/colibri/blob/35cc3ad372e965a6997b51e5d36507700f0ae217/c/nemochonk_cuda.cu#L1739-L1788). По умолчанию NC_PROMOTE=8, эксперт повышается только после фактического повторного CPU использования; его slot не публикуется до ready event. Калибровка share между CPU и H2D существует, но при обычном promotion без явно заданного NC_GPU_SHARE именно misses остаются CPU. Это не 100%-й GPU вычислитель на 12GB.
6. [Qwen3.8 loan fallback](https://github.com/JustVugg/colibri/blob/35cc3ad372e965a6997b51e5d36507700f0ae217/c/qwen38_cuda_chain.h#L3668-L3730): если требуемый cold expert ещё не имеет надёжной RAM копии, резервируется spare и возврат D2H завершается до публикации. При отказе используют несколько сегментов, а не пишут в живые слоты. Особенно важно на WDDM/при растущем KV.
7. [Авторские показатели непосредственно Nemo](https://github.com/JustVugg/colibri/blob/35cc3ad372e965a6997b51e5d36507700f0ae217/docs/nemochonk.md#L84-L113): RTX PRO 4000 24GB, 62GB RAM, 42% experts на карте — 61–70 decode tok/s и 32k prompt за 19 c (~1725 tok/s, не 10k). GB10 с полной residency даёт примерно 54–56 decode tok/s. Документация не заявляет CUDA Windows для Nemo. Это другие веса/контейнер, другой GPU и иной prompt; не рейтинг наших бинарников. [Точность native MXFP4 и иной GGUF](https://github.com/JustVugg/colibri/blob/35cc3ad372e965a6997b51e5d36507700f0ae217/c/nemochonk_cuda.cu#L1693-L1737): иные GGML форматы могут переводиться в MXFP4; такой переход не переносим в строгий режим Heretic.

## 3. Изменения HyperStrata: оригинальная архитектура с ограниченными аренами

### Точное частичное удержание residual

Флаг `HYPERSTRATA_NEMO_PARTIAL_RESIDUAL=1` (CLI feature `prefill-partial-residual`), требует уже выделенной compact/resident scratch. Если вся последовательность не помещается и stage loan не принята, удерживается префикс полных существующих пакетов в GPU residual extra, а исходные два ping-pong буфера используются только host-spill суффиксом. Перестановки слоёв/пакетов нет. Буфер host размером только под суффикс, исходный FP32 формат без компрессии. Переход на следующий turn оборачивает индекс той же чётности внутри суффикса; события rs_/st_ для resident rows не нужны (одна основная очередь), для остальных прежний fence сохраняется. В крайних случаях недостаточной ёмкости используется исходный путь.

В данном 32K плане 4 пакета = 8192 retained rows, 24 575 spilled rows. Оценка структурно исключаемых межслойных передач 2 × 39 × 8192 × 36864 = 23 555 211 264 байт. Host pinned payload уменьшится примерно на 288 MiB, если ранее больший буфер не переиспользуется. Это не измерение ускорения.

Новые нативные counters на завершённых reads `hp_pre_nemo_partial_residual_reads`, `..._rows`, `..._avoided_bytes`, а фактические `nemo_residual_htod_bytes`/`dtoh_bytes` считают отправленные копии. Полный `resident_residual_*` не смешан с partial.

### Полная residency через временную аренду staging tail (согласовано с P0)

Флаг `HYPERSTRATA_NEMO_RESIDUAL_STAGE_LOAN=1` (CLI `prefill-residual-stage-loan`) пытается сохранить остаток FP32 residual в хвосте уже выделенного отдельного Nemo staging arena; read владеет scoped lease, архитектурный hook P0 определяет допустимую ёмкость, fence и очищение старых тегов размещения. Новый VMM map не создаётся, persistent expert-cache entries не отбираются. Первые две пачки остаются в старом scratch, следующие до 8192 строк в extra, остальное — leased tail. Для 32767 строк это 20479 × 36864 = 754 937 856 B (≈720 MiB) borrowed payload. В случае удачного полного удержания структурно исключается 94.22 GB residual round-trip, но остаётся ~1.208 GB начального H2D и экспертные копии.

Цена: физическая stage capacity уменьшается. Для нативного payload 3 342 336 B это 226 из существующих слотов. P0 оставляет минимум 256 активных слотов и минимум половину ring; для данного 32K потребуется исходный объём не менее 482 слотов (~1536,4 MiB) уже выделенного ring. Если его нет, либо не соблюдены guards, loan отклоняется и partial fallback остаётся доступен; настройка размера ring автоматически не изменяется. Логическая политика выбора экспертов в реализации P0 не уменьшена: физический план разбивает большие наборы на дополнительные waves, изменяя только offsets/chunk boundaries и dependency events. В старом 32K замере было в среднем ~228 различных expert uploads/слой; максимум неизвестен. Число повторных загрузок и порядок групповых сложений всё же могут измениться. **FP32 residual geometry остаётся точной; это не автоматическая гарантия равенства итоговых ID при отличающихся chunk/reduction boundaries.** Флаг не включается сам, обязателен реальный паритет. Счётчики `hp_pre_nemo_residual_stage_loan_bytes`, `..._rows` фиксируют использованную геометрию успешного завершённого read, не заявляют выделенного VRAM или скорости.

Почему не просто `carry_take()`: этот общий механизм может вернуть VMM carry region при росте KV/давлении. Держать там все текущие активные residual pack pointers без дополнительного lifetime contract опасно. Наши fixed arenas уже живут сквозь read; в resident/partial ветке setup unwinding завершает соответствующие стримы, у stage lease отдельный guard для release на всех выходах.

### Decode и воспроизводимость placement

1. В новом B1 **immutable mirror не запрошен** (`arms.B1.requested_feature_activity` содержит только compact grid, idx bitonic, compact scratch, DMA batch, resident residual). В tg2048 B1 trial 2 — 679 входящих экспертных копий, H2D 2 269 446 144 B, D2H 2 269 630 832 B; counters immutable=0. Этот пройденный запуск ничего не сообщает об immutable-mirror. Отдельная квалификация с тем же точным native MXFP4 и достаточным RAM/commit — более уместна, чем SSD streaming в 49GB RSS опыте. Старое исправление 40 blocks/28 MoE остаётся.
2. Добавлена отдельная opt-in диагностика `HYPER_HMS_PLACEMENT_FINGERPRINT=1`. Native INFO отдаёт `placement_fnv`, `placement_ready`, `placement_pending`; DONE — наборы `hp_{start,pre_end,dec_start,dec_end}_placement_{fnv,ready,pending}`. FNV — упорядоченная подпись **логического опубликованного** множества координат layer/expert, без адресов и содержимого весов. Pending — зарезервированные `coming_`; follower может завершить физическую передачу, но не публикует slot. Никаких GPU wait/settle, снимки на границах вне основных секундомеров. Старый A не может выдавать эти поля: missing означает unknown. Для сравнения нужна диагностическая same-binary A/B без тайной freeze-подмены обычного производительного режима. Даже совпадение двух boundary maps не доказывает одинаковую траекторию swaps внутри decode; разные output hashes нельзя автоматически объяснять одним размещением.

## 4. Лицензия и квалификация

[Colibri Apache-2.0](https://github.com/JustVugg/colibri/blob/35cc3ad372e965a6997b51e5d36507700f0ae217/LICENSE), [NOTICE](https://github.com/JustVugg/colibri/blob/35cc3ad372e965a6997b51e5d36507700f0ae217/NOTICE), [third-party](https://github.com/JustVugg/colibri/blob/35cc3ad372e965a6997b51e5d36507700f0ae217/THIRD_PARTY_NOTICES.md). Использован принцип временного переиспользования уже выделенных арен и сохраняющегося resident prefix. Исходный код Colibri не копировали, его движок и модели не запускали; никаких benchmark/test/GPU probe, доступ к пользовательской Windows не нужен. Синтаксическая компиляция engine.cpp и main.cpp на производственных CUDA12.9/GCC flags завершилась успешно (exit 0). Требования 400 decode и 10000 fresh prefill остаются целью, а не заявленным результатом. Перед релизом нужен пользовательский FULL отчёт с активными отдельными feature counters, совпадающими output IDs или разобранной причиной расхождения и полноценной вероятностной проверкой соответствующего math path.
