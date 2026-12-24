# Третий аудит: реальные grouped GPU-пути длинного prefill

Работа поверх checkpoint 0.1.4. Проверка исходников и компиляция, без тестовых запусков, без модели, без GPU пользователя.

## Устранены дефекты

* `i8m_card()`: старый capability cache был под глобальным mutex даже после успешного probe, а неуспех выделения 4 байт или чтения probe фиксировал неподдерживаемую архитектуру на весь процесс. Теперь запись per-device неизменна после публикации release, горячий путь получает её acquire без mutex. Неуспех CUDA/driver запроса не публикуется; повтор допускается после 250 мс, чтобы при временном OOM не выполнять probe на каждом eligibility query. Таймер только под mutex неопубликованной записи. Startup Nemo gqa_on_ может всё же остаться выключенным до рестарта, если первая инициализация полностью неуспешна; не обещается автоматическое перевключение mid-request. HIP аналогично только после успешного запроса свойств. Сохранён настоящий compiled-architecture probe (`__CUDA_ARCH__`), не подменённый физическим CC: при PTX JIT они могут отличаться. [NVIDIA, cudaFuncAttributes](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/structcudaFuncAttributes.html) объясняет архитектуру бинарника, но она не обязана отражать исходный виртуальный ISA.
* В I8M kernel padded tile вычислял `bounds[e]+ch*MT` в int32; если route indices около верхнего предела int32, неактивный хвост мог переполниться до проверки. Сравнение теперь в int64, только реально принадлежащий expert диапазону start сужается до int32. Это защита общего kernel, а не причина медленных 19/62 токенов на RTX 5070.
* Ошибка запуска I8M quantizer теперь передаётся как runtime_error вместо process exit; это позволяет штатным guard дождаться DMA/worker и сообщить ошибку. Неизвестные ошибки GPU не подавлены.

## Кандидат `prefill-class-bands`

Требует `prefill-waves`; отдельный флаг `HYPERSTRATA_HGC_PREFILL_CLASS_BANDS=1`, выключен по умолчанию. Только настоящий layer-major single target read, SM120 и исходный MXFP4 768×4096 или 4096×768 для up/down, как его допускает существующий wave.

До исправления прежний wave planner уменьшал количество пустых grid-y блоков только при max_rows>128, сохраняя один NJ класс. При mixed counts в 17..128 route rows целые живые CTA могли обрабатывать значительно больше padding, чем требуется малым группам.

Новый O(4*mats) планировщик допускает один contiguous split в существующем descriptor chunk. Для max group count dispatcher выбирает NJ=1/2/4/8 (MT=16/32/64/128). CUDA executor уже использует абсолютные bounds и относительные массивы offsets, так что split не меняет ни route indices, ни порядок reduction; каждый продукт пишется в ту же строку того же float буфера. Достаточность SMEM на SM120: наибольшая MXFP4 tile этой геометрии занимает около 59 KiB по формулам `I8mSmem`, максимум на block для CC 12.0 составляет 99 KiB согласно [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/).

План считается выгодным только когда суммарное число активных CTA (проходов чтения матриц) не растёт, а вычисляемых padded activation rows исчезает не менее 25% и минимум 256. Число не является измеренной экономией DRAM, TFLOPS или времени. Дополнительные две kernel launches могут перевесить пользу, поэтому кандидат строго экспериментальный. Порядок FP32 stage accumulation из исходного I8M не менялся, но другой NJ меняет scheduling и требует реального matched-logit parity. Если план не набирает порог, используется прежний tile_bands().

Пример только арифметики planner (не запуск): 8 групп по 70 и 64 группы по 9 маршрутов. При общем MT=128 padded rows = 72×128=9216. Разделение на MT=128 и MT=16 даёт 8×128+64×16=2048 при тех же 72 активных CTA на один x-tile. Паддинг уменьшается на 7168 строк. Это иллюстрация конкретной геометрии, не эмпирическое распределение маршрутов пользователя.

## Фактическое использование

Нативные DONE counters:

* `hp_pre_nemo_prefill_class_bands`: количество реально выполненных alternate band chunks, только после submission обоих grouped продуктов.
* `hp_pre_nemo_prefill_wave_layers`: слои, где реально были запущены grouped GPU chunks через wave descriptors.
* `hp_dec_nemo_verify_grouped_layers`: слои проверки draft, где действительно были GPU grouped chunks (чистый CPU fallback не выдаётся за GPU-оптимизацию).

* `hp_pre_nemo_prompt_lent_bytes`: точное число bytes, удалённых из prompt_map_ в обеих ветках loan return (только Nemo с two_scratch_). Это включает stage и прочий prompt scratch; не равно освобождённой физической WDDM памяти и не измеряет рост resident cache.

Matrix qualification должна требовать соответствующие положительные счетчики, а не только наличие флага в конфиге. Проверять отдельно `prefill-waves` vs `prefill-waves + prefill-class-bands` с неизменным GGUF, VRAM reserve/context, CPU workers и placement. Для 64+, 512, 2048 и 4096 свежих токенов нужны совпадающие вводы, actual native fresh rows, parity и performance gates. Для короткого prompts новая band ветка не обещает ускорение. 400/10000 tok/s остаются целями, не показанными результатами.

## Cross-review storage и VRAM

Исходный профиль владельца сохранял `STRATA_NEMO_STAGE_MB=1664`, `STRATA_NEMO_PIPE_ROWS=2048`, `STRATA_NEMO_STREAM_MIN_USES=3`, VNNI, no-draft, 15 threads, context 262144, vram-pool. Большой собственный stage по умолчанию занимает память в том числе при decode; существующий эксперимент `STRATA_NEMO_LEND` может выделять его только внутри prompt-only VMM scratch для no-MTP и отдавать память обратно кэшу после end_read. Это потенциально добавляет resident slots (не повышает PCIe/RAM bandwidth), но remap/переносы/выбытие слотов при начале prompt могут увеличить TTFT. Нельзя обещать, что все освободившиеся байты действительно вернутся resident cache; измерять обе фазы в одном matched workload. MTP/freeze/staging несовместимости не сняты насильно.

Проверено: contiguous class split не меняет offsets up/down, размер ring, порядок/число копий экспертов, формат Q8 planes, grouped CPU packing, порядок token reduction, buffer lending или логические теги VRAM. При неуспехе реального kernel launch request fails through normal exception, а не пересчитывает уже частично исполненные stateful слои.
