# HyperStrata — согласованный план 400/10000

Новая цель владельца: **400 generated decode tok/s и 10 000 fresh prefill tok/s** на Mistral 5 Nano / NemoChonk 95B-A7B MXFP4_MOE, RTX 5070 12 GiB, Core Ultra 7 270K Plus 8P+16E, 64 GB DDR5-6000. Сохранять исходные веса, конфиг, контекст 262144, visual/API и качество. Старый baseline владельца 60–70 decode tok/s без MTP; 400 не измерено. Phase 8 (модели 150–350B) исключена. Прогоны моделей, аппаратные тесты и бенчмарки не исполняются по текущему разрешению.

## Инженерный бюджет (теория, не benchmark)

- RTX 5070: 12 GB GDDR7, 192-bit, 672 GB/s reference bandwidth (NVIDIA, https://www.nvidia.com/en-us/geforce/graphics-cards/compare/). CPU поддерживает два канала памяти (Intel, https://www.intel.com/content/www/us/en/products/sku/245692/intel-core-ultra-7-processor-270k-plus-36m-cache-up-to-5-50-ghz/specifications.html). DDR5-6000, 2x64 bit -> 96 GB/s theoretical; фактически ниже. PCIe 5 x16 theoretical 63 GB/s one-way; фактическая ширина и режим неизвестны.
- Nemo: прежний анализ в audit: до 28 MoE слоёв x 10 экспертов x 3 342 336 B = 935 854 080 B routed expert payload/token if every expert cold. Это не фактический measured movement: часть GPU resident, CPU computes cold experts, overlap/reuse. При 400 ток/с, 50% cold уже ~187 GB/s, больше theoretical RAM bandwidth. Значит нельзя рассчитывать на один лишь новый CUDA launch path; нужны повторное использование веса по нескольким target rows, быстрый корректный MTP и сохранение hot-cache locality. Для prefill нужна крупная grouped matmul с переносом каждого эксперта один раз и асинхронный pipeline.
- 400 committed tok/s = 2.5 ms/committed token. 10k input tok/s = 0.1 ms/token average; считать только новые prompt IDs, не cache hits, не synthetic padded rows и не aggregate concurrency. Отдельно указывать length 1K/8K/32K/long tail, TTFT, vision отдельно и качество. Доказательство реальной скорости требует физической карты, одинаковых GGUF + seed/inputs и KV.
- Не складывать проценты из микроядра и не подменять качество. Без hardware qualification новый рискованный path opt-in, безопасный fallback.

## Владение файлами

- MTP/HSD: проверка нескольких rows и корректность sparse BasinKV/state rollback, native main HSD path и собственные BasinKV hunks.
- GPU/HKS/attention: kernel launches, exact GPU math, fused SM120 paths, nemochonk_kernels.cu and HKS.
- CPU: MXFP4 grouped cold expert kernels, VNNI/P/E scheduling, cpu_experts and own CPU hunks of nemochonk.
- HMS/HEP: expert caching and migration, memory/PCIe overlap, bounded admission, own engine.cpp and separate headers.
- HGC/prefill: grouped prefill and graph-level planning in Nemo's moe_ffn/prompt-specific hunks, actual reusable weight stage.
- HAT/API/telemetry: measured future A/B instrumentation, safe configuration, prompt vs decode metrics, no artificial speed. Coordinate native instrumentation with other owners.
- Integrator: common profile/CLI, documentation, build/manifests. Shared messages between agents; no competing branches or overwriting shared source. 
