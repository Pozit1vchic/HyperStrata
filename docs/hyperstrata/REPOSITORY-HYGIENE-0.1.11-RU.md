# Чистый исходник и сборка

В .gitignore добавлены локальные сборки, временные файлы CUDA, нативные бинарники, bundled Python, отчёты Auto-Tune/A-B, временные логи, кэши, model weights, archives, per-user secrets и окружения. Проверка правил выполнена настоящим git check-ignore в отдельном временном пустом репозитории: 0 существующих source files дополнительно попали под ignore. Реальные файлы пользователя не удалялись.

Сохраняются HYPERSTRATA_VERSION и source manifest, C++/CUDA/Python/Svelte, lockfiles, нужные иконки, лицензии, исходные эталонные quant/model header fixtures и готовый console-dist (обязателен для offline использования без Node). Старые компоненты Studio/Benchmarks не входят в новую навигацию и в production bundle; исходники оставлены для истории, чтобы не удалять отслеживаемый код без точного согласования. CLI A/B и историческая документация не мусор: они нужны для сравнений и provenance.

Source ZIP включает только manifest-listed исходники. Developer Kit дополнительно включает отдельный проверенный host manifest, Windows entrypoints и CPU worker receipt. Никаких GPU-бенчмарков, личных конфигов, моделей, NPM/Python cache, внешнего toolkit, временного hotfix README, старых CUDA бинарников, OBJ, generated diagnostics или raw QA fixtures внутри source ZIP.

Правила .gitignore не удаляют уже отслеживаемые Git-файлы. Если в существующем Git-репозитории были закоммичены веса или секреты, отдельно согласовать проверку индекса/истории; не выполнять git clean -fdx на пользовательской машине — это может удалить модели и профили.
