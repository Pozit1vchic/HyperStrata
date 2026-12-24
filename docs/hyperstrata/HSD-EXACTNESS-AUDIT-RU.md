# HSD: граница точности scalar target и batched target (третий аудит)

Никаких замеров logits, generation, throughput не запускалось. Здесь доказуемые различия **реализаций**, а не утверждение, что на реальном prompt произошло расхождение токенов.

## При включённом verify-rows

`Nemochonk::moe_ffn` выбирает grouped GPU experts при 2–4 строках HSD и флаге `HYPERSTRATA_HGC_VERIFY_ROWS=1`. GPU scalar expert path (`n==1`) использует `native_quantize_q8_1`, выполняющий код из `engine/include/strata/kernels/q8_1_finite.hpp`:
`roundf(x / d)`, где d ограничен конечным FP16 scale; округление ties-away-from-zero и int8 clamp. Grouped prompt codec в `nemochonk_kernels.cu: i8_quantize_q8_kernel` использует `nearbyintf(x * (127/amax))` (round-to-nearest-even), другой способ вычисления масштаба и отсутствие finite-scale clamp на этом пути.

Пример одного 32-элементного блока (при обычном round-to-nearest-even): amax=127, x=+0.5. Scalar код roundf(0.5)=1, grouped nearbyintf(0.5)=0. Это аналитическая граница, не выполненный runtime test. Оба используют номинальный int8 и исходный MXFP4 packed weight; одинаковое число бит не обеспечивает численную эквивалентность. Кроме того, GEMM на INT8 MMA накапливает FP32 вклад по блокам в последовательности, отличной от виртуальных warp partials scalar DP4A.

## Даже без verify-rows

При `--hyper-hsd-batched`, загруженном MTP и `n=2..4` без grouped_verify routed GPU experts обычно пойдут на scalar-GPU fallback, а не на grouped GEMM. Но вся **batched** trunk реализация всё равно может отличаться:

- `Nemochonk::moe_ffn(n=1)` использует `nemo_cpu::decode` signed AVX-VNNI-INT8, если разрешены точные shape/ISA/env условия. Fallback `n>1` вызывает `grouped_run(..., false)` или generic `cpu_experts`. Это иной порядок/кодек активаций CPU. Даже если CPU отключён, GPU scalar-row path суммирует через последовательные axpy, затем обычные RMS norm и multirow latent-up projection. Настоящий decode n=1 может использовать `decode_moe_combine_latent_hc3`, где Q81, latent-up DP4A и HC3 update объединены и имеют свою последовательность.
- GDP output для n=1: `gdp_gate_norm_q8` + `lin(...,1,xq_hid_)`. Для n>1: `gdp_gate_norm` + batch `lin(...,n)`.
- В HSD BasinKV append/attend/lookahead корректно сериализованы по запросным строкам, но Q/K/V и выходная проекция всё равно строятся batched `lin`, не scalar calls.
- В HSD checkpoint rollback соблюдает causality и сохраняет actual chosen target prefix. Для окна внутри незакрытого блока lazy seal происходит только на следующем boundary append. Это важная гарантия состояния, но она не превращает batched вычисление logits в scalar bit-for-bit.

Поэтому невозможно доказать полную scalar точность только на основании правильного checkpoint, одинаковых GGUF, bits, top-k и shape guards. Повторный запуск каждого row через scalar evaluator для проверки дорог и не должен выдавать speed черновых или неиспользованных результатов за настоящее ускорение. Не включать его скрыто вместо запрошенного экспериментального режима. `verify-rows` и grouped HSD оставить явно экспериментальными; обычный no-MTP default не меняется.

## Gate для честного применения

1. Один и тот же GGUF, context, настройки квантования KV, количество экспертов, prompt bytes / fresh token IDs и greedy temperature 0.
2. Сравнить **полную** последовательность committed/generated target IDs против запуска normal scalar target (на тех же input), а не только первые logits/acceptance. Для окон 2–4 отдельно покрыть каждый rejection prefix, near-boundary fence, warm/cold context. Фиксировать промежуточный logits error metrics и top-k с near ties там, где есть диагностический экспорт.
3. Оценивать только честный end-to-end single-stream committed output throughput, отдельно actual fresh prefill; пользовательские 400/10000 не подтверждены.
4. Если измерений нет или IDs/quality gate расходятся, профиль остаётся unqualified. Даже совпавшие конечные IDs на нескольких fixtures — эмпирическое основание для этих задач, не математическая гарантия universal bitwise equality. Отдельно фиксировать фактическое включение verify-rows/CPU grouped/HSD accepted counts. Нельзя считать `hsd-copy` или синтетическую parity kernels доказательством вычислительной эквивалентности всей trunk.

Ни один из этих пунктов не был выполнен на RTX 5070 в процессе разработки; это инструкция для локальной оценки. Это не меняет точность весов, число маршрутов или длину контекста.
