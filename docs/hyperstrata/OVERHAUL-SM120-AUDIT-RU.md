# SM120/GPU: повторный аудит 0.1.3 и новый набор кандидатов

Это второй проход поверх `OVERHAUL-SM120-RU.md`. **Без запуска модели, тестов или бенчмарков** на стороне разработчика. RTX 5070 пользователя не подключалась. Ни одно новое значение TPS не измерено.

## 1. Исправленные дефекты

| Дефект в прежнем коде | Исправление и граница |
|---|---|
| `i8m_launch` инициализировал статический массив `bool[64]` без синхронизации: конкурирующие request threads могли читать/писать один индекс одновременно. Код отмечал атрибут готовым даже при ошибке CUDA. | Atomic acquire/release + mutex только при первой инициализации конкретного варианта/устройства. На CUDA неуспех не публикуется: нет dispatch, вызывающий код получает false. HIP сохраняет прежнюю совместимость с игнорируемым опт-ин атрибутом. Горячий путь читает один atomic. |
| При одной слишком большой группе `ch>65535` рекурсивное разбиение grouped GEMM рассчитывало `per=65535/ch=0`; цикл больше не мог продвигаться. Также сложение размера grid происходило в int. | До launch отклоняется форма с `ch>65535`, вычисления размеров расширены, цикл разбиения использует 64-битный индекс. Указатели активационных плоскостей не строятся для непредставимых int32 route indices или переполнения size_t; проверяются нулевые указатели и stride. Не ограничивает реальный контекст модели: лимит относится к геометрии одного CUDA вызова, не запросу целиком. |
| В общем GDP recurrent kernel warp с несуществующим хвостовым столбцом возвращался до CTA barriers. Для `v_dim%16 != 0` это нарушает общий контракт синхронизации. | Partial-tail специализация: все warps подготавливают Q/K и участвуют в барьерах, но padded warps не читают/пишут state, V или output за границей. Для обычной ширины 128 отдельная specialization без partial mask. |
| Битовая маска prefix snapshots в baseline GDP содержала сдвиг `1u<<t` при `t>=32` (неопределено в C++). | Проверка `t<32`, учитываются только первые 32 позиции, которые представимы в заданной маске. |
| При загрузке незнаковых байтов/полуслов в signed 32-битное значение старый код выполнял signed shift. | Сборка слова через unsigned shifts, те же биты. |
| Вызов специализированного router использовал `float4`/Q8-блоки без проверки выравнивания. | Guard выравнивания и размеров; при несовпадении возвращает false, caller использует старые раздельные проекции. |
| Negative expert count прошёл проверку fusion. | Отрицательные значения отвергаются; текущие top-10 не изменены. |

## 2. Практические кандидаты decode

Ветка реального Nemo decode использует `native_mmvq(39,...)` для одного GPU-эксперта или `native_mmvq_slots(39,...)` для нескольких. Обе проекции кэшированных экспертов: latent 768 → hidden 4096 → latent 768. Учитываем только их — не чужие форматы, не все MMQ, не CPU-экспертов и не model-wide bandwidth. Реализация в production `engine/src/kernels/cuda/native_mmvq.cu`.

### A. Упаковка/чтение MXFP4: `HYPERSTRATA_MXFP4_WORD_LOADS=1`

Полоса восьми кодовых байтов одного lane (4 × 2) раньше извлекалась побайтно. Кандидат читает 2–3 выровненных 32-битных слова из того же куска packed GGUF, реконструирует нужные два слова funnel shift. Старые LUT, E8M0 scale, DP4A-порядок и FP32 reduction без изменения. Компилятор может планировать инструкции иначе; ожидаемое уменьшение инструкций/pressure **не измерено**. Не native FP4 activation quantization.

Проверка границ: разрешено только для (K,N)=(768,4096)/(4096,768), одна колонка или host-described slots. Строка имеет 408 / 2176 байт — обе длины кратны 4. Начальный device address каждого допустимого matrix кратен 4, следовательно и граница каждой строки кратна 4. Lane запрашивает восемь байт внутри реальной строки. `p&~3` не находится перед строкой. При ненулевом смещении третье слово заканчивается не позже следующей четырехбайтовой границы после последнего нужного байта (граница строки выровнена, лишнего байта за строкой нет). При нулевом смещении третий load направлен на уже прочитанное второе слово, а не за конец строки. Используется conventional CUDA aligned raw-word access к байтовому device allocation, на little-endian NVIDIA. Type-punning намеренно ограничен этой геометрией и выровненным raw storage; неизвестные/неподтвержденные pointers из device-side IDs не используются. Прямые unaligned slots остаются byte load baseline. Не требуется новое размещение, padding/запись/перепаковка GGUF.

### B. Warp-per-row для up: `HYPERSTRATA_MXFP4_WARP_UP=1`

Для K=768 на строку ровно 24 MXFP4 блока, 2 logical lanes на блок, то есть 48 logical lanes из 128 исходного CTA. В исходном GEMV вклад в сумму дают logical warp 0 (16 блоков) и первые 16 lanes logical warp 1 (ещё 8 блоков), два оставшихся warp дают нулевые partials. В новом kernel физический warp обрабатывает один выходной ряд. Каждый lane делает ровно те dot products, которые имели logical lane и lane+32, складывает их как старые partials (далее два нуля и прежнее дерево XOR). В этом CTA 4 независимых warp, 4 output rows; нет общей памяти partials и межwarp barrier. Для 2+ resident экспертов slots прежний kernel даёт 2 ряда на CTA в этой геометрии; новая сетка на 4096 рядов сокращает количество CTA с 2048 до 1024 на матрицу. Single-эксперт: число CTA сохраняется, локальная работа перераспределена. Это **счёт запускаемых блоков**, а не измеренный выигрыш в GPU time.

Вариант up можно применять независимо от word loads, в том числе с исходным byte loader. Down K=4096 не использует этот warp-вариант: там другое количество активных logical lanes/итераций.

## 3. Почему это не 400 ток/с само по себе

Эти две ветки работают только на GPU-resident части экспертного вычисления. Предыдущий пользовательский замер показывал 17,4% VRAM hits на decode и 51 tok/s. Остальное время включает CPU-экспертов, RAM/PCIe, GDP, MQA, shared experts, routing. Кандидаты по умолчанию выключены, требуют явных переменных до запуска процесса, реальной карты SM120, точной формы. Невалидная геометрия, другие GPU, HIP, неодинаковые указатели, multi-column, device-side IDs остаются на совместимой ветке. Выигрыш возможен только при совпадении формы и наличии соответствующего вычисления в запросе.

UNVERIFIED на GPU: пtxas/сборка, даже если успешны, не означают bitwise runtime parity или speedup. Включение в пользовательский A/B допустимо; назначать быстрым профилем лишь по фактическим парным замерам и качеству нельзя. Нужен также end-to-end сравнительный запуск с тем же GGUF, config, context, количеством экспертов, fresh input, sampling, output IDs.

## 4. Локальный изолированный parity gate

Опциональная цель `hyper-mxfp4-probe` (EXCLUDE_FROM_ALL; по умолчанию не строится, не зарегистрирована как CTest, не запускается ни сервером, ни билдом). Синтетические packed MXFP4 матрицы точных размеров 768×4096 и 4096×768; вызовы реальных production kernels для 1/2/10 experts, scalar и slots, base offset 0 и 1 (проверка fallback), нулевой блок активаций, guard words вокруг output, каждое значение конечное, побитовое сравнение всех FP32 результатов. Отдельные процессы, чтобы env variables не менялись на лету. Тестовые данные генерируются фиксированным seed. Профиль скорости это не создаёт; `--timing` опционально печатает медианы wall/device stream intervals по 16 раундам по 8 вызовов. Это kernel-level synthetic timing, не full-model benchmark. Не выдавать его за TPS. Сравнение возможно после одной и той же native Release-сборки.

~~~powershell
# Только когда пользователь сам хочет проверить этот участок, сервер выключен.
$build = 'D:\HyperStrata\build-cuda-fresh'   # указать фактический CMake build dir
$cmake = 'D:\PolyStrata-890\terminal\.venv\Scripts\cmake.exe'
& $cmake --build $build --config Release --target hyper-mxfp4-probe
if ($LASTEXITCODE -ne 0) { throw 'probe build failed' }
$q = Get-ChildItem -LiteralPath $build -Recurse -Filter hyper-mxfp4-probe.exe | Select-Object -First 1
if (!$q) { throw 'probe not found' }
$ref = Join-Path $PWD ('mxfp4-ref-'+(Get-Date -Format yyyyMMdd-HHmmss)+'.bin')
Remove-Item Env:HYPERSTRATA_MXFP4_WORD_LOADS,Env:HYPERSTRATA_MXFP4_WARP_UP -ErrorAction SilentlyContinue
& $q.FullName write $ref 0
if ($LASTEXITCODE -ne 0) { throw 'reference failed' }
$env:HYPERSTRATA_MXFP4_WORD_LOADS='1'
& $q.FullName compare $ref 0
if ($LASTEXITCODE -ne 0) { throw 'word candidate failed' }
Remove-Item Env:HYPERSTRATA_MXFP4_WORD_LOADS -ErrorAction SilentlyContinue
$env:HYPERSTRATA_MXFP4_WARP_UP='1'
& $q.FullName compare $ref 0
if ($LASTEXITCODE -ne 0) { throw 'warp candidate failed' }
$env:HYPERSTRATA_MXFP4_WORD_LOADS='1'
& $q.FullName compare $ref 0
if ($LASTEXITCODE -ne 0) { throw 'combined candidates failed' }
Remove-Item Env:HYPERSTRATA_MXFP4_WORD_LOADS,Env:HYPERSTRATA_MXFP4_WARP_UP -ErrorAction SilentlyContinue
~~~

Проверять кандидаты по одному и затем вместе в end-to-end A/B. Этот синтетический fixture не подтверждает, что все реальные запросы вызвали эти kernels; если доля VRAM hits мала, эффект ограничен. Никаких внешних алгоритмов или зависимостей добавлено не было.
