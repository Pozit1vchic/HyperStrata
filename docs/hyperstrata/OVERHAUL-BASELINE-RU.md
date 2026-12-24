# Overhaul 400/10000: исходное состояние и критерии проверки

## Фактические данные владельца, 23 декабря 2026

RTX 5070 12 GB, Core Ultra 7 270K Plus, 64 GB DDR5-6000, PCIe 5.0 x16, Windows 11 / CUDA 12.9.86. Mistral 5 Nano / NemoChonk 95B-A7B MXFP4_MOE, исходные GGUF/токенизатор и 262144 контекст. Сборка HyperStrata 0.1.2-dev на реальном Windows прошла, 33 диагностических предупреждения, ошибок компиляции нет; запуск подтверждён после временного Windows PID hotfix.

| Показатель | Старый PolyStrata 890 | HyperStrata 0.1.2-dev эксперимент |
|---|---:|---:|
| Decode | 60–70 tok/s со слов владельца; 68 median в старом логе | 51.0 tok/s (4081 native tokens / 80085.3 ms) |
| Prefill | 1500–2200 tok/s со слов владельца; точная длина input не предоставлена | 3.05 tok/s (19 fresh / 6238.6 ms), 8.97 tok/s (62 fresh / 6912.4 ms) |
| Expert cache | ~798 slots / 2.5 GiB в старом логе | 436 slots / 1.4 GB на скриншоте |
| MTP | выключен | 8 предложено / 6 принятых в первом запросе; 12 / 8 в длинном запросе |
| VRAM hit rate | нет сопоставимой серии | 6.2% / 17.4% |

У длинного запроса 75 prompt IDs, 13 переиспользовано, 62 fresh; 4096 API output max token cap, native generated 4081, finish=length. Multi-leg HTTP scope не делает его квалифицированным сравнительным native A/B. Нет 8K/32K prefill данных. Первый запрос: 5320 маршрутов экспертов (19×28×10): 5092 CPU, 228 GPU; grouped CPU weight passes 2595, batch_cached=0, batch_staged=0, expert transfers=0. CPU timing был выключен. Native MTP действительно срабатывал (16 verified rows, 14 kept rows, 8 rounds, 5 fenced), но 8 accepted на 4081 native emitted ≈ 0.20%, а не +66% общей скорости. 66.7% принятия черновиков не равно coverage/ускорению.

## Конкретный механизм регрессии из кода

Сверен исходный пользовательский PolyStrata 890 ZIP SHA-256 `0433912aa3682fa93f80befcf48306ec48a9267b8c50947604865efb9ab5f109`. Его рабочий конфиг: 15 потоков, prompt-batch 2048, STRATA_NEMO_PIPE_ROWS=2048, stage 1664 MiB, stream-min-uses 3, VNNI=1, reserve 960 MiB, BasinKV sphere/wht_int4, no-draft, lookup 0. Candidate 0.1.2-dev убрал no-draft, добавил embedded MTP, no-graphs, freeze expert placement, HSD windows. В прежнем и новом NemoChonk исходнике short grouped MoE 2..63 rows gate зависит от !draft_; prompt ends with separate last-token eval, так что 62 fresh IDs дают до 61 grouped rows, не достигают порога HGC prefill waves >=64. При MTP этот короткий блок попадает в другой, дорогой путь. Наличие этого механизма подтверждено кодом и отсутствием grouped GPU counters. Его доля в суммарных 6–7 сек не установлена без выполнения A/B. 

Размер expert cache зависит от реально свободной CUDA памяти, DXGI budget, 960 MiB reserve, allocations and post-cache reserves. 362 потерянных slots ≈ 1.13 GiB packed expert weights. Freeze прекращает адаптацию; кроме того `Engine::assign_scratch` при `freeze_experts_ || freeze_experts_asked_` размещает весь prompt workspace постоянно, тогда как без freeze он может быть loanable (`prompt_lent_`). MTP имеет дополнительные allocations; точное распределение потери требует boot placement trace. Не снижать reserve вслепую. Раздельно измерять prefill native work, retained-prefix replay, last-token eval, TTFT, decode и загрузку модели.

## Физический бюджет — не benchmark

Идеальная двухканальная DDR5-6000 bandwidth 96 GB/s; RTX 5070 reference memory bandwidth 672 GB/s, PCIe 5.0 x16 теоретически около 63 GB/s в одном направлении. Источники: [NVIDIA RTX specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/compare/), [Intel processor specs](https://www.intel.com/content/www/us/en/products/sku/245692/intel-core-ultra-7-processor-270k-plus-36m-cache-up-to-5-50-ghz/specifications.html). Это не аппаратные замеры владельца.

Две MXFP4 матрицы маршрута эксперта 768×4096, 17 bytes на 32 weights = 3,342,336 B. 28 MoE слоёв × 10 routes = 280 routes/forward-token → 935,854,080 B, если каждый маршрут требует чтения новых весов. При допущении одно чтение DRAM для каждого nonresident маршрута и 17.4% hit, 773 MB/token → 39.4 GB/s при 51 tok/s, 309 GB/s при 400 tok/s. Это условная модель payload, не фактические DDR5/PCIe bytes, не измерение и не абсолютный предел: существенны повторное использование, cache locality, shared/dense layers, draft overhead и CPU/GPU overlap. Даже идеальные 96 GB/s допускают только 240 MB эффективного DRAM payload / committed token при 400 tok/s. Требуется >=74.4% effective removal/reuse холодного payload относительно all-cold модели, либо действительное многорядное повторное использование в проверке. При 10k prefill, наивная модель cold payload 9.36 TB/s; batch grouping must amortize across routes. 

Не существует корректного вывода «400/10000 достигнуто» на основании CUDA kernel compile, synthetic benchmark, cache hits, draft generation или агрегированного TPS. Успех требует matched original EXE/config vs new EXE/config на том же оборудовании, трёх повторов и корректности native tokens/logits. С учётом последнего указания владельца мы готовим source и benchmark tools, а фактические тесты выполняет он вручную. Никаких изменений GGUF или качества по умолчанию.

### Третья проверка host IPC

При повторном просмотре обнаружена неисправность, не относящаяся к вычислительным ядрам: задержанный старт native stdout pump мог захватить уже другой процесс/его очереди после рестарта, а исключение при чтении stdout могло закончить thread без EOF для ожидающих запросов. Теперь идентичность процесса, его queues и log фиксируется при запуске thread; READY-reader получает тот же захваченный proc. При ошибке парсинга/транспорта завершается только принадлежащий этой попытке дочерний процесс и исходные очереди получают EOF. У ожидающих admission slots есть уведомление об окончании. Ошибка чтения статуса процесса не препятствует EOF. Формат native протокола и успешный путь по-прежнему прежние. В Python добавлены две fixture проверки этих отказов, компиляция Python выполнена, сами проверки по просьбе владельца не исполнялись.

В CPU helper Aside запрещены rvalue/неявные временные std::function на уровне компилятора. Все существующие точки вызова передают живой lvalue с join до окончания его lifetime. Копии callable для каждого слоя не добавлены. Это ownership safety, а не утверждение о приросте tok/s.
