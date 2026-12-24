# HyperStrata 0.1.1 — исправление Windows-сборки

Предыдущая поставка считается 0.1.0, согласно решению владельца. Эта версия — 0.1.1 source fix. Основной native runtime, GGUF, шардирование, настройки исходной модели, CUDA+CPU generation и vision не удалены. Новые цели владельца — 400 committed decode tok/s и 10 000 fresh prefill tok/s; это отдельный цикл оптимизации, не измерения данного исправления.

## Что выявлено по настоящему Windows-логу

Лог владельца: 448 699 байт, 5186 строк. MSVC 19.38.33145, CUDA 12.9.86, RTX 5070 / SM120. После переноса TEMP на D: успешно прошли CMake CUDA ID и configure. Первый FAILED на 118/201 — `nemochonk_kernels.cu.obj`. Ошибка `runtime.cuh:21`: идентификатор hyper превращён в __int64. В Windows SDK rpcndr.h объявляет макрос hyper. 83 строки error — главным образом следствия этой поломки синтаксического дерева. Это не 83 независимых дефекта. Дальнейшая линковка в том логе не состоялась.

- HKS и HAQ переименованы в собственные `hyperstrata_internal::hks/haq` во всех декларациях и местах вызова. Windows SDK / RPC / версия DLL / CPUID вынесены из CUDA frontend HKS в отдельную нативную Windows C++ единицу. HKS профиль учитывает новый исходник, старый профиль не выдаётся за квалифицированный.
- HMS/HEP используют безопасное `hyperstrata::memory`. Win min/max защищены; история и операции с путями используют wide WinAPI; временная запись с эксклюзивным созданием; сетевые пути не принимаются; интеграция поиска томов соответствует пути исходной читалки.
- HSD: защищены min/max, UTF-8 replay path через wide filesystem; добавлен недостающий <exception> в conversations.hpp. Native Windows exe получил UTF-8 manifest. HAQ CLI тоже получил UTF-8 manifest, исправлен streampos.
- В HGC безопасное пространство имён уже было. Исправлен учёт эффективного VRAM reserve при auto WDDM (opt-in GDP graph). Не уменьшает резерв.
- CUDA QSA: `topk_split_hist_kernel` больше не инстанцирует сдвиг 32-битного значения на 32 (диагностика #63-D): P=0/4 получают 0, P=1..3 прежнюю маску, P=4 всё равно завершался до работы с маской. Не подавлено предупреждение о реальном сдвиге.
- Native --version и верхнеуровневый hyperstrata.cmd --version показывают 0.1.1, upstream protocol version сохранена для compatibility.

### Предупреждения

В Windows-логе найдено 947 строк вида compiler warning/CMake Warning, в том числе 594 NVCC #221-D (унаследованные явные sentinel `-float(1e300)`), 224 #128-D (template dead branches), 9 #12-D и 2 #607-D при восстановлении синтаксиса после ошибки HKS, 22 C4244 и 1 C4267 (унаследованные narrowing), 14 C4996 (старые CRT API), а также другие unused/alignment/shadowing/unroll категории.

Исправлен #63. Для известных унаследованных шумных категорий root CMake и vision используют опцию HYPERSTRATA_FULL_WARNINGS=OFF: перечисленные коды MSVC/NVCC, не общий запрет ошибок. Advisory о CUDA 12.9 остаётся видимым информационным STATUS; для старой CUDA 12.8 остаётся предупреждение. Неиспользуемый GGML_CCACHE удалён из команды. Никакая новая неизвестная ошибка не игнорируется.

Новый Windows build driver сохраняет весь вывод в build-logs (UTF-8 и .raw.log), даже если в консоли по просьбе владельца скрыта строка warning. Счётчик скрытых диагностик в итоговом сообщении. Реальные error, FAILED, LNK и ненулевой exit code не скрываются. Режим полного вывода: `$env:HYPER_FULL_WARNINGS='1'`. Невозможно обещать отсутствие любых новых предупреждений от непроверенной конфигурации MSVC: они сохраняются в полном логе.

## Подтверждённое compile-only

- Ошибка HKS воспроизведена с настоящим WinRPC header без поддельного define. Исправленный host dispatcher + Win platform probe скомпилированы и слинкованы в Windows x64 DLL, отдельные qualifier.cpp и compile-only RPC fixture — Windows x64 COFF. LLVM-MinGW 23.1.8 UCRT + официальные Windows CUDA headers.
- Независимая CUDA 12.9.86 Linux компиляция всего nemochonk_kernels.cu до/после исправления (в новом дополнительно forced hyper macro) дала 42/42 одинаковых SM120 kernel instruction streams (57 072 64-bit instruction words). Это сравнение результата компилятора, не runtime parity.
- Полный engine.cpp с Windows CUDA headers, main.cpp и nemochonk.cpp скомпилированы в Windows x64 COFF; HAQ CLI и HUR inspector в PE32+; собственный CPU vision reader (16/16) кросс-собран и слинкован. Это реальные Windows target objects/binaries LLVM-MinGW, **не MSVC+NVCC Windows link**. Ни один бинарник не запускался.
- Полный basinkv.cu также скомпилирован под Linux SM120 с nvcc 12.9.86. Ни тестовых запусков, ни модели, ни бенчмарков не было.

Пользователь не предоставлял физическую Windows машину для работы, и её не трогали. Настоящая Windows-сборка конечного CUDA EXE, работа модели/фото и 400/10000 на RTX5070 требуют использования владельцем нового исходника. Сборка не называется подтверждённым Windows-релизом, пока не будет реального результата от его MSVC/NVCC.

## Установка

Лучше распаковать полную 0.1.1 в отдельную папку, либо применить прилагаемый source overlay поверх копии 0.1.0. Сборщик сохраняет совместимый Ninja cache, выделяет TEMP на диске исходников по умолчанию и публикует engine/vision файлы только после успеха всех трёх сборок. Он не переустанавливает CUDA, не скачивает веса и не запускает тесты. Подробно: docs/HYPERSTRATA-WINDOWS-BUILD-RU.md.

### Финальная общая сборка hotfix

Linux x86_64 GCC 14.2, CUDA 12.9.86 SM120, Release, Ninja, STRATA_BUILD_TESTS=OFF: **201/201 шагов**, линкуются hyperstrata, inspector, HAQ, GPU probe, HKS qualifier. Отдельно CUDA vision 17/17; Windows-target CPU vision LLVM-MinGW 16/16. В Linux сохранились унаследованные warning (quiet policy предназначена для Windows); никаких программ тестирования, серверов или моделей не запускали.
