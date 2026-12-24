# HyperStrata: второй аудит P0 prefill (после 0.1.3-dev)

## Верифицированные по исходнику дефекты прежнего пути

* Короткий target prefill с MTP мог быть группированным (эксперимент short-mtp-prefill), но прежний handoff допускал асинхронный маршрут только при `!draft_` и `n>=64`. Для пользователя с 19/62 свежими токенами это оставляло последовательные ожидания на границе каждого MoE. Это вывод о коде, а не измерение длительности.
* В старом multi-row scalar fallback латент каждого токена повторно квантизировался для каждого GPU-эксперта; холодные эксперты ждали окончания всего GPU-вычисления, затем GPU-сумма переносилась D2H, складывалась на CPU и результат возвращался H2D. Ни одного из этих переносов нельзя считать измеренным временем.
* При исключении после публикации slot tags, но до фактической загрузки эксперта, прежний код мог оставить логически «готовый» слот. Legacy copy thread без RAII мог уничтожаться joinable и вызвать std::terminate при host/launch исключении.
* Инициализация stage metadata могла бросить исключение после публикации CUDA-stream, затем уничтожить stream, оставив в объекте stale handle. Capacity pinned prompt-буферов не проверялась для безусловного `n>=64`. При нуле активных маршрутов grouped путь мог использовать предыдущий latent_out.
* GDP graph island мог перехватить управление до выбора уже квалифицированного HKS fused kernel. Тогда warmup/replay использовали разные последовательности ядер, а граф нескольких старых ядер мог вытеснить более выгодное fused ядро.

## Исправлено без экспериментального флага

1. Уменьшено количество идентичных Q8_1 quantize launches scalar GPU routes: один immutable latent токена квантизируется один раз перед первым resident expert; последующие операции читают тот же буфер, исходные projections, веса, quant, порядок сумм сохранены.
2. Поток stage-copy — std::jthread, объявлен после всех ссылочных захватов; join до уничтожения захваченных данных. При исключении retire copy stream и main stream, сброс logical stage_layer и physical tags. При reset/abort/drop recordings и смене scratch generation также сброшен logical selector. Host metadata выделяется до публикации stream/ring, catch очищает handle.
3. Grouped dispatch проверяет реальную вместимость pinned input/output. При её отсутствии прежний scalar fallback безопаснее выхода за границы. Явное обнуление latent_out при нулевом количестве активных маршрутов. Pageable transfer source/destination остаются живы до завершения копии, включая unwind; derived pinned участки теперь retire до уничтожения.
4. Qualified GDP fused conv+norm проверяется до optional CUDA graph. Если fused kernel выполнил работу, второй раз граф не запускается. Приватный capture stream, который invalidated, безопасно отказывается от island без повторения уже исполнившегося live kernel. Неизвестные ошибки и ошибки live launch не скрываются.

## Новый эксперимент: `prefill-pipeline` (по умолчанию выключен)

Кандидат `--enable prefill-pipeline` выставляет `HYPERSTRATA_NEMO_PREFILL_PIPELINE_V3=1`. Только CUDA SM120, один текстовый target read, реальные 2+ строк в пределах pinned capacity, без speculative verify, snapshots, co-read, image list, capture, profile и dump. Другие запросы возвращаются к действующему schedule. Отдельно могут оставаться включёнными предыдущие opt-in; режимы намеренно можно сравнивать раздельно.

* **Early paired input:** для частично размещённых экспертов и F32 router используются уже выделенные generic pinned h_rl_ (rows_×n_expert_) и собственный h_prompt_in_ (latent). Те же две независимые проекции от shortcut_ и их D2H идут до mixer; одно событие гарантирует готовность обеих. CPU route и cold experts больше не ждут завершения mixer/shared, тогда как GPU продолжает их вычислять. Дополнительной VRAM-области или pinned массива нет. Если подходящих буферов нет/эксперты полностью resident, этот парный путь не используется.
* **Late handoff:** при наличии старых pinned буферов обычный grouped target read допускает late event handoff даже с загруженной MTP и на коротких блоках. Только реально нужные CPU строки передаются после partition, GPU descriptors и resident work можно ставить в очередь до ожидания.
* **Scalar merge:** для cold CPU вкладов в короткой multi-row ветке при наличии workspace D2H input стоит до resident expert kernels, либо уже готов по paired event; CPU вычисляет прежний generic/подходящий grouped codec. Вклад отправляется H2D в прежний gqa_cpu_dev_, GPU выполняет add к существующей GPU-сумме. Удалены GPU result D2H и host elementwise loop (один D2H и один H2D с прежними числами FP32). Возможные различия обработки субнормальных чисел/округления CPU и GPU проверяются на целевой машине. Нет нового stage или изменения размещения экспертов.
* В чисто CPU grouped результате лишнее немедленное ожидание H2D исключено только в этом кандидатном режиме: следующий router fence упорядочен после copy и гарантирует, что output staging ещё не перезаписывается.

Новые счётчики фактического использования в native DONE (и структурированном PERF400):
`hp_pre_nemo_prefill_pinned_layers` — использован ранний router, grouped late handoff или scalar event merge;
`hp_pre_nemo_prefill_pair_layers` — реально использована ранняя пара router+latent;
`hp_pre_nemo_prefill_scalar_device_merge` — реально выполнено добавление CPU-вклада на GPU.
Нулевой счётчик означает неприменение этого участка, а не замеренный провал производительности. Числа CUDA-слоёв, transfer и host wall не являются GPU kernel time.

## Квалификация владельцем RTX 5070

1. Оставить исходный профиль и веса нетронутыми. Сначала сравнить обычный baseline и candidate `--enable prefill-pipeline` **при тех же остальных параметрах** (включая MTP, graphs, context, GGUF, VRAM reserve).
2. Повторить для исходного no-MTP профиля и отдельно для embedded-MTP clean control. Для MTP grouped test сравнить HSD short-MTP без pipeline и с pipeline; short-stage не смешивать при первой проверке. Проверить 2/19/62/63/64/65 и длинные свежие промпты, 512/2048/4096, повтор prompt и продолжение из настоящего prefix cache; реальные свежие токены считать по native, не по API. Для измерения каждого участка нужен положительный соответствующий счетчик.
3. Сравнить greedy tokens/logits на matched prompts, включая слоты без CPU/без resident, полностью холодный слой, частичные prefix reuse и прерванные read. Visual, split, wider verify/draft и другие неподходящие сценарии должны остаться на прежнем пути. Перед постоянным выбором требуется строгая существующая матрица parity + performance gates.
4. Без квалификации вернуть исходный профиль. Не выдавать скорости одного короткого запроса, числа маршрутов или теоретических FLOPS за выигрыш пользователя.

Тесты, бенчмарки и загрузка модели не запускались по прямому указанию пользователя. RTX 5070 недоступна на облачном компьютере, поэтому заявить 400/10000 tok/s или численную эквивалентность нельзя.
