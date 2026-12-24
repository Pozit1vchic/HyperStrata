# Какие модели действительно имеют вычислительный путь в HyperStrata 0.1.10-dev

**Статус:** таблица составлена по загрузчикам тензоров и исполняемому графу. Для новых веток собраны Windows x64 PE и Linux x64; генерация, сверка logits, замеры и квалификация моделей не проводились. Наличие названия в индексе, Python-пакете Transformers или в vendored библиотеке для обработки изображений **не** означает поддержку генерации. Решение принимает реальный backend по метаданным и тензорам **конкретного файла**.

## Новый переносимый путь CPU: простая генерация текста, один запрос

В комплекте есть отдельный **собственный** нативный C++ worker HyperStrata: он не вызывает llama-server, не загружает облачный API и не использует модель в Transformers. Общие с другими частями HyperStrata модули разбирают GGUF, сопоставляют шарды, проверяют байтовые границы и декодируют квантованные блоки. Веса остаются в отображённых в память файлах; dot product читает их рядами и разворачивает не более 256 значений за раз на поток. KV и активации FP32. Разделение работы между потоками идёт по строкам матрицы. Это **эталонный CPU-путь для совместимости**, не ускоритель NemoChonk.

| general.architecture | Реализованные операции и варианты | Важные ограничения |
|---|---|---|
| `llama`, без экспертов | Отдельные Q/K/V, GQA/MQA/MHA, RoPE по соседним парам, causal softmax, RMSNorm, SwiGLU, residual, LM head (включая tied), опциональные bias. Тайлы KV по кругу для одинакового sliding window во всех слоях. | Только соответствующие GGUF Llama/Mistral dense. Нет произвольных DeepSeek, Phi или Llama4 под похожими именами. |
| `llama`, классическая схема Mixtral | Реальный router: логиты по экспертам, top-k, нормализованные вероятности и три набора packed expert-матриц; читает данные выбранных экспертов в месте их оригинального mmap. | Не поддерживает shared experts, routing groups, logits caps, треллис-форматы или альтернативную схему слоёв. Скорость 8x7B/8x22B на конкретном CPU не измерена. |
| `qwen2` | Независимые bias Q/K/V, разнесённые пары NeoX RoPE, GQA, causal attention и SwiGLU. | Языковая dense-модель. Qwen-VL/Qwen2-MoE и fused QKV не подменяются этим графом. |
| `qwen3` | Отдельные нормировки Q и K для каждой головы **до** NeoX RoPE; ширина головы независима от ширины embedding. | Dense causal LM; не reranker/embedding-модель и не Qwen3-Next. |
| `qwen3moe` | Те же head RMS и RoPE, реальные router и expert gate/up/down со своим промежуточным размером. | Нормированный top-k softmax, одинаковая структура слоёв, нет merged expert-layout, MTP и межэкспертных групп. Это не автоматически поддерживаемая Qwen3.5. |
| `gemma` | Изначальная Gemma v1: входные embeddings × √hidden, отдельные головы с NeoX RoPE, tied output и gated GELU (tanh approximation), а не SwiGLU. Нормировки используют веса в представлении GGUF. | Не Gemma 2/3/3n/4; исключены незнакомые модификаторы. Если кодировка текста не входит в поддерживаемую подгруппу, потребуется подходящий внешний tokenizer. |

CPU worker принимает GGUF **v3** и последовательные шарды `name-00001-of-0000N.gguf`. Потребление KV: `8 * слои * kv_heads * head_dim * min(context, window)` байт, без окон берётся context. При запросе >16 GiB KV возвращает ошибку, а не уменьшает контекст. Не обещает эффективную работу на диске для всех моделей до 350B. Если в RAM не помещаются горячие страницы, ОС может читать их с диска при каждом токене. Здесь нет ручного многодискового планировщика или гарантий задержки.

**Форматы тензоров этого CPU-пути:** FP32, FP16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS. Все тензоры модели проверяются; название tier `Q4_K_M` само по себе ничего не гарантирует. Чистые MXFP4/NVFP4, FP8, IQ2/IQ3 и SafeTensors не исполняются этим worker. Никакого скрытого преобразования весов всего файла. Если нужен другой формат, используйте поддерживаемый native GPU-путь с совместимым артефактом, или отдельно подготовленный подходящий GGUF.

**Текст:** raw completion без автоматического подбора шаблона чата или инструкций роли, только greedy, один запрос. Для исходного GGUF читаются его vocabulary, типы токенов, специальные ID, merges/score и pre-tokenizer. Поддержаны обычный llama SPM + byte fallback, Qwen2 byte BPE, Llama3 BPE и варианты Tekken на имеющихся правилах. Неизвестный нормализатор отвергается. Внешний tokenizer.json использует опциональный пакет `tokenizers`, открывается локально и проходит сверку всех ID/названий с GGUF; совпавший словарь сам по себе не доказывает тождественных правил сегментации, подбирайте файл **из выпуска этой модели**. Stop считается при известном EOS/EOT/EOM, без включения конечного спецтокена в committed count. Этот путь не выдаёт reasoning/tool call/messages payload за полноценную поддержку Codex или Claude Code.

**Ограничения математики:** full-head RoPE; для Llama также возможен тензор `rope_freqs.weight`, обычный linear scaling поддержан, YaRN/LongRoPE не эмулируются. KV-cache FP32, без стрипа точности. Лишний тензор (например, нелинейный адаптер), отсутствующий слой, неизвестный per-arch ключ, тип или неверная форма дают ошибку. Размер не гарантирует совместимость. Не используйте новые графы для заявлений о паритете до прогона на своей модели.

## Сохранённые пути CUDA

`engine/src/poly/engine.cpp: Engine::open` выбирает производственный класс по `engine/src/hyper/model_adapters.hpp`; конечные проверки shape/backend выполняются в его загрузчике.

| Ключ GGUF | Реальная реализация или статус |
|---|---|
| `nemochonk` | Класс Nemochonk; в целевой конфигурации 95B-A7B MXFP4_MOE, прежние CUDA и CPU-expert оптимизации, Pixtral CPU при наличии проектора/ридера. Не является универсальной реализацией всех Nemotron/Mistral. |
| `qwen35moe`, `clover_moe`; `qwen4exp` | Qwen35 и Qwen4, специфические гибриды и MTP по собственной поддержке моделей. Не эквивалентны dense CPU Qwen2/3. |
| `glm5-next`, `glm5next`; `deepseek4` | Отдельно Glm5Next и DeepSeek4; не GLM4/всё GLM, не вся серия DeepSeek/MLA. |
| `gemma4`; `lfm2moe` | Отдельные Gemma4 и Lfm2Moe, требуют соответствующей архитектуры/типов. |
| `flint`, `kolibri1`, `inkling2` или `inkling2_loop`, `laguna` | Специализированные существующие пути; не универсальная поддержка всех MoE. |

MiniMax M2/M3, GPT-OSS, Phi, Falcon, Command R, универсальный Nemotron-H/SSM, чужие multimodal encoders и все прочие не перечисленные здесь архитектуры этим изменением в генерацию **не добавлялись**. При отсутствии соответствующего графа безопаснее отказать, чем принять метаданные и выдать ошибочный результат. Готовность Windows CUDA-движка и его зависимостей проверяется отдельно от CPU worker. Portable для CPU без готового совместимого CUDA-кода нельзя выдавать за готовый GPU-рантайм NemoChonk.

## Откуда берутся контракты

* [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), зафиксированный исходный reader `engine/include/strata/artifact` и [снимок референсных графов](https://github.com/ggml-org/llama.cpp/tree/3cf03257f219afbe7334045ff7c6a06ac68c627d/src/models): сверены названия и формы, `llama.cpp`, `qwen2.cpp`, `qwen3.cpp`, `qwen3moe.cpp`, `gemma.cpp`, выбор формата rotary в `llama-model.cpp` и special-token logic в `llama-vocab.cpp`. Снимок для vision не становится backend для текстовой генерации.
* [Transformers: Qwen3](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py) отделяет нормировку Q/K конкретной головы от RMS слоя; HF weight layout не равен GGUF rotary layout после конвертации. Переименовать путь SafeTensors в .gguf нельзя.
* [Strata](https://github.com/Niko1221/Strata), [PolyStrata](https://github.com/simplexai-labs/PolyStrata), [Colibrì](https://github.com/JustVugg/colibri), [Basalt](https://github.com/jesdga95/basalt), [Magnitude](https://github.com/magnitudedev/magnitude) работают с разными графами, контейнерами, и бюджетами. Сверенные ранее ревизии и ограничения: [аудит](research/00-COMPARATIVE-RU.md). Ни один внешний сервер, опубликованные чужие tok/s или список их моделей не использованы как доказательство совместимости.
