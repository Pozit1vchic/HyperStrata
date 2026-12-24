# HyperStrata 0.1.9-dev — Extreme Performance Overhaul

Исходный 0.1.8 сохранён. Все прежние функции продолжают поставляться; UI, генеративные модальности, новые интеграции и API заморожены. Запрос владельца: [полное ТЗ](TZ-EXTREME-PERFORMANCE-0.1.9-RU.md). 400 decode single-stream committed и 10000 fresh prefill tok/s — цели, а не измеренный результат. Работали шесть агентов параллельно; их код, отчёты и исходники перепроверены.

## Вычислительные изменения

| Подсистема | Механизм (не обещанная скорость) | Явный opt-in |
|---|---|---|
| Blackwell | Fused projection + activation + Q8_1 без промежуточного FP32 write/read, один CUDA launch вместо отдельных up и quant; K128 exact int8 tensor-core stage сокращает shared memory 59,264→31,040 B, проверяет occupancy и содержит прежний fallback | mxfp4-decode-fused-up, mxfp4-k128-stage |
| Decode | HSD dense-run в исходном VRAM pool, один компактный KV anchor, принятые F32 raw K/V/Q rows и recurrent tape; батч causal attention с тем же split math; checked parallel greedy argmax вместо ненужного softmax; ширина 2–8, bounded repricing, scalar fallback. В одном узком участке attention при width8/full-accept расчётно 39→4 launches (не весь token). | hsd-dense-run поверх hsd-wide8/hsd-tape, совместимые HSD dependencies |
| Prefill | Фактический D256 piece Flash путь, causal masks и исходное FP16 представление, другой порядок ассоциации — требуется численная паритетность; sparse latent transfers с original CPU row/order; stage loan admission fix | prefill-basin-flash, prefill-sparse-latent (+ prefill-pipeline), prefill-residual-stage-loan (+ compact, resident) |
| Memory | Ограниченный 1GiB дополнительный pinned mirror с учётом host/device floor, реально завершённые D2H avoids; prior prompt-derived heat независима от actual counts; duplex D2H/H2D разных зарезервированных victim slots с event order/fallback | elastic-mirror, prompt-seed, duplex-swaps |
| CPU/hybrid | Парные signed VNNI row products, исходный Q8_0/FMA порядок; grouped local up/down reuse; guided P/E claims только после успешной уникальной pin-геометрии, transactional rollback, без новых GPU fences | cpu-pair-rows, cpu-group-local (+ cpu-grouped), cpu-hybrid-claims |
| Global | Native build schema 109/ABI19, actual counters/gates for all arms, committed native/HTTP throughput not proposals, optional NVTX/Nsight phase attribution, actual PCIe sampling, read-only report roofline and fail-closed data gates | perf400-analyze, profile-request diagnostics only; separate speed A/B |

Ни один эксперимент не активируется незаметно. Некоторые оптимизации меняют dispatch/FP association/placement, поэтому требуют matching output/work и/или явной численной проверки. Совместное применение не подразумевается: сначала isolated A/B. Неподдерживаемый path отклоняется или возвращается к исходному scalar/grouped варианту; fallback не считается ускорением. Все context/quant settings исходного профиля сохраняются. CUDA12.9 full hardware FP4 gate не снижен: отдельные см120a NVFP4 units компилируются при явном real target, но upstream mixed FP8 unit превышает shared memory limit CUDA12.9 и реальный runtime не квалифицирован.

## Отчёты
- [228 реальных rows, четыре отчёта, roofline](EXTREME-ROOFLINE-0.1.9-RU.md)
- [Blackwell kernel study](research/EXTREME-BLACKWELL-019-RU.md)
- [Extreme Decode / HSD](research/REAL-AB-EXTREME-DECODE-019-RU.md)
- [Extreme Prefill](research/EXTREME-PREFILL-019-RU.md)
- [Unified Memory](EXTREME-MEMORY-0.1.9-RU.md)
- [CPU Hybrid](EXTREME-CPU-HYBRID-RU.md)
- [Global performance/qualification, upstream audit](research/EXTREME-GLOBAL-019-RU.md)

На момент разработки последние длинные native B medians: PP8192 2451, PP32768 2130, TG1024 78.6, TG2048 80.7. 21/96 paired outputs не совпали по ID; 0.1.7 не отчитался новыми counters, 0.1.8 ещё не измерялся; отдельный HSD trial не дошёл до READY. Последующее измерение на RTX5070 должно проверять **фактически собранную текущую версию**. Средний GPU util не означает насыщение DRAM или точное время простоя; отсутствующие данные обозначаются неизвестными. Указанные инженерные оценки не являются FPS/tok/s бенчмарком.

## Cross audit and verification
- Взаимные проверки P0/P1/Blackwell/CPU: dense open block guards, accepted prefix state, no separate trunk replay, finite sentinel and raw argmax only in eligible greedy verifier. Fused Flash association may differ; fail-closed quality gate.
- Memory: same-victim D2H waits last reader; H2D waits D2H; distinct victims can overlap; retirement of both streams at failure/shutdown precedes release. No hidden expert-cache floor change.
- CPU: no hidden precision/quantization or movement to CPU purely to inflate GPU numbers, exact signed VNNI accumulation, bounded claim sizes/rollback. User's explicit pin policy respected.
- Native source vs installed EXE: marker product 0.1.9-dev, schema109, ABI19; cache revision 42; source manifest and actual executable SHA checked by build/CLI/matrix. No old object should be accepted from overlay.
- Owner only: no tests, benchmarks, model loads, GPU probes or profiler runs by developers. Production compile/static analysis only. Owner-run reproducible scenario is MEASURE-EXTREME.ps1 and START-HYPERSTRATA-RU.txt. Separate optional host/GPU diagnostics never qualify performance. Existing Console, API and clients retained.

## Production compilation snapshot, 24.12.2026
Linux x64 GCC14.2, CUDA12.9.86 SM120, Release, separate initially empty build tree, STRATA_BUILD_TESTS=OFF. Full initial 205-task compile while parallel sources were still changing hit expected old/new prototype mismatch at link. After all native patches/ABI42 integrated, a rebuild in that new tree linked successfully (42/42 completed, Ninja restat from 44 planned). cuobjdump inspected device stack resource (1288 B, limit 1296 B). No model, probe or test was executed. Rebuilt native_mmvq and IQ kernels emitted no earlier compile-time unreachable-loop diagnostics; still some inherited platform-dependent unused-function diagnostics, no blanket suppression. Native marker must be linked again with final release manifest digest; final archive uses the checked source tree.
