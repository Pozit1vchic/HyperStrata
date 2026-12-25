# 0.1.11-dev: runtime, native compatibility, and local tuning

## Windows

Extract the complete matching developer kit into its own folder. Top-level
`hyperstrata.exe` is the CLI (not a GPU worker). `hyperstrata.cmd` and that
EXE use the same host when the bundled Python is present. An explicitly set
`HYPERSTRATA_PYTHON` still takes precedence; open a fresh PowerShell or remove
that variable for this session if it selects an obsolete environment. Do not copy
an older `terminal/engine-hyper/*.exe` into a newer release. A root launcher is
not an interchangeable replacement for a native CUDA executable.

1. `.\hyperstrata.exe doctor --json`: source-bound native availability, selected
   Python interpreter, presence of required jinja2/regex and optional tokenizers.
   Reports missing/mismatched receipts, not an instruction to install packages.
2. Build the Windows primary CUDA runtime in this **exact** checkout:
   `.\BUILD-HYPERSTRATA.bat 6`. The build wrapper installs matching artifacts
   and receipts. Build requires the local Windows NVIDIA/MSVC toolkit. The kit's
   embedded CPython, CLI, GUI launcher and CPU compatibility worker alone do **not**
   load a 95B native CUDA model.
3. Save a preset using a config you already trust:
   `.\hyperstrata.exe profile-save nemo --config 'D:\PolyStrata-890\terminal\strata-nemochonk-heretic.json'`.
   Use `--replace` only if deliberately updating an existing preset.
4. `.\hyperstrata.exe serve --preset nemo --vision-mode cpu --open-console`.
   API readiness prints its actual local address. With `--lazy` this means the
   API is ready, not that weights have been loaded. The engine is not launched
   as a side effect of opening the web frontend. No Node installation required.
5. The existing `connect` command still exports settings for Codex CLI, Claude
   Code, OpenCode, Cline and OpenAI-style clients. `help connect` lists the
   existing syntax. OpenAI/Anthropic API paths and SSE event protocols are
   preserved. A source build lacking a required backend does not pretend to
   support an integration or substitute an unknown engine.

## Explicitly running a measurement

No measurements run on setup, first use, Console open or read-only status.
Windows PowerShell example, **only on the machine where you intend to run it**:

```powershell
.\hyperstrata.exe tune --config 'D:\PolyStrata-890\terminal\strata-nemochonk-heretic.json' --quick --budget 1800
```

`--budget` is a time limit in seconds, not a promise that a complete experiment will
fit. `tune --status` reads state. `tune --cancel` cancels the active run. Partial or
rejected candidates are not deployable. See the adaptive tuning document for
evidence requirements, scopes and explicit strategy selection.
When a model-bound, explicitly selected candidate is adopted at next launch it uses
the verified JSON bytes, matched executable and the isolated measurement seed.
A context override, incompatible environment, different model, changed binary,
unknown receipt or explicit alternate policy is not silently described as that
measurement. Native text tuning is not a vision/API benchmark.

**Console:** explicitly unload the current model first and wait for pending jobs.
The Auto-Tune button requires confirmation that the inference API will temporarily
stop. The old server releases its port, GPU resources and exclusive lease **before**
the measurement starts. A separate bounded same-machine status/cancel page monitors
the owner-run session. Only the authenticated run's ID can be cancelled there.
If cancelled or finished, the original CLI reopens the local API in unloaded/lazy
mode: no automatic model reload. Use the Return link once the terminal says READY.
Manual model switches, concurrent-server mode and a standalone/unattested server
do not enable this handoff. No external service receives prompts, paths or metrics.
Selecting a saved strategy is a preference for a compatible **future launch**;
it does not mutate live weights or restart active clients. `--reset` with an
explicit config affects that config; global reset without a config is intentional.

## What the real Windows CPU worker adds (not CUDA throughput claims)

* Standard **Phi-3 dense GGUF**: packed Q+K+V or separate Q/K/V projections,
  packed gate/up SwiGLU (mapped row slices; no model-size duplication), RMSNorm,
  causal grouped-query attention and the supported rotary modes. This graph is
  implemented, but not yet numerically qualified on an owner machine. A 128K
  LongRoPE bundle, differing head geometry, PhiMoE, unexpected tensors, or an
  unsupported tokenizer **fails** instead of silently running the wrong model.
* The CPU worker now calls the existing canonical scalar quantization library for
  additional admitted blocks, including **Q2_K, Q2_0, IQ1/2/3 variants, MXFP4
  and NVFP4**. Graph, dtype, block size, shape, shard range and tokenizer gates
  still apply. It does not convert the model, claim GPU acceleration, or make
  every file bearing those labels compatible. FP8/SafeTensors are not silently
  read as GGUF inference input. Existing loader statuses distinguish inspection,
  explicit conversion, primary-native and CPU graph candidates.
* Windows split GGUF filenames are opened as UTF-8/UTF-16 independent of the
  system ANSI code page; C++17 and C++20 builds use the appropriate filesystem
  conversions.
* Source references for Phi-3 structure: [Microsoft Phi-3-mini-4k-instruct
  configuration](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct/blob/main/config.json)
  and [the GGUF graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/phi3.cpp).
  Runtime uses this project's graph and vendored scalar codecs, not an external
  interpreter or a separately launched third-party model engine. Quantization
  code MIT attribution: `engine/src/quant/UPSTREAM.md` and
  `engine/third_party/strata-ggml/LICENSE`.

Windows PE cross-compilation is not evidence of runtime correctness or speed on
Windows. No inference tests, benchmarks, GPU probes or target executables were
run by the development pass. 400 committed decode and 10,000 fresh prefill
tokens/s remain engineering targets pending the owner's paired measurements.
