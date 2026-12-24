# Проект решения: совместимая основа HyperStrata

Этот документ — план, а не утверждение о реализованном движке. Окончательный выбор после полного аудита семи проектов.

**Предпочтение:** использовать существующий PolyStrata PR #890 и точно сверенный пользовательский source overlay, не создавать прокси к семи EXE. Он уже содержит собственную систему моделей Engine, операции CPU/CUDA, GGUF, особые архитектуры NemoChonk/Qwen/GLM/DeepSeek, управление KV/сессиями, API. Новый native target должен компилировать и исполнять эти исходники непосредственно; старые API и config paths должны работать. Не обновлять llama.cpp/Strata vendored snapshots разом: отдельная parity-верификация обязательна.

Новые подсистемы должны иметь реальный потребитель внутри вычислительного пути, а не просто набор классов в отдельной папке. Каждую интеграцию предусмотреть в обратимо отключаемом режиме, пока не доказан parity/perf на 5070.

| Подсистема | Начальная safe интеграция | Не считать выполненным без |
|---|---|---|
| HUR | Core tensor/operation/phase descriptors и единый native lifecycle, используя существующий allocator/Engine | реального выполнения inference, model adapters без ломки API |
| HMS | Общая tier budget/placement admission policy на фактических лимитах, безопасная интеграция в cache/memory | физического NVMe streaming + rollback, реальных Windows/SSD тестов |
| HAQ | Async materialization из **исходного** BF16/FP16 в проверенный поддержанный формат, атомарный persistent cache, запрет downgrade исходника | проверки logits/KL/PPL и реального переключения в runtime |
| HKS | Native dispatch на базе capability mask и таблицы measured/qualified kernels, fallback | измерений полной стоимости на RTX 5070, а не только device operation |
| HEP | Предиктивный кеш под реальный маршрутизатор; политика не изменяет выбранные моделью experts | реальных route traces и проверенных disk/GPU prefetch |
| HAT | CPU/IO/GPU hardware capability и измерения локально, versioned profile, квалификационные результаты отдельно | реального теста GPU/PCIe и автоматического безопасного выбора профиля, а не рейтинга |
| HSD | Native speculation guard/adaptive window и проверка MTP eligibility/rollback | совпадения token/state длинного контекста и measured acceptance/tok/s |
| HGC | План lifetime/alias/reuse и cost-aware graph scheduling с execution adapter, использовать существующие графы | проверки numerical parity и execute в основном графе |

**Граница лицензий:** llm.asm с ограниченной лицензией не вендорить и не переносить ни исходники, ни SASS/PTX; только общие методы по независимым источникам (NVIDIA CUDA docs, общеизвестные графовые/планировочные алгоритмы). Для прочих upstream сохранить их LICENSE/NOTICE; на первом этапе никаких прямых сторонних импортов, кроме уже присутствующего кода PolyStrata.

**Фаза 8 не выполняется по прямому указанию пользователя.** Нет загруженных 51+ ГБ весов модели и реальной видеокарты в облаке; результаты SM120 compile/CPU unit/host simulation не считать GPU inference benchmarks. Целевые 200 tok/s — acceptance gate на реальном PC пользователя, а не гарантированная скорость.
