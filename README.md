<div align="center">
  <img src="terminal/serve/console-src/public/logo.png" width="112" alt="HyperStrata crimson star" />
  <h1>HyperStrata</h1>
  <p><strong>Local inference, engineered for hybrid memory.</strong></p>
  <p>A native GGUF runtime and a focused workspace for running, observing and optimizing local language models.</p>
  <p>
    <a href="HYPERSTRATA_VERSION"><code>0.1.11-dev</code></a> ·
    <a href="LICENSE">MIT license</a> ·
    <a href="#quick-start">Quick start</a> ·
    <a href="#model-and-hardware-support">Compatibility</a> ·
    <a href="START-HYPERSTRATA-RU.txt">Инструкция на русском</a>
  </p>
  <img src="docs/hyperstrata/assets/crimson-overview.webp" width="100%" alt="HyperStrata Console — Crimson overview" />
  <p><em>HyperStrata Console — Crimson. Interface preview with demonstration telemetry, not a performance result.</em></p>
</div>

---

## Overview

HyperStrata is an independent, source-level fork of PolyStrata and Strata. Its primary engineering focus is efficient local inference when model weights, intermediate state and expert caches span GPU memory, system RAM and storage.

Rather than launching a collection of unrelated inference engines, HyperStrata develops its own native execution path from the existing C++/CUDA core. A local host supplies model management, protocol adapters, client integrations and the web console. The runtime keeps model files and configuration choices under the operator's control.

| Native runtime | Local workspace | Evidence-driven optimization |
| :--- | :--- | :--- |
| GGUF and split GGUF; architecture-specific CUDA graphs; separate native CPU compatibility worker. | Model discovery, persistent launch presets, chat, performance telemetry and configurable local visual processing. | Qualified kernel dispatch, hybrid expert placement, speculative decoding research, prefill optimization and measured strategy selection. |

> [!IMPORTANT]
> **Development release.** Windows x64 is the primary target of this developer kit. Its main CUDA inference executable must be built locally with a compatible Windows toolchain. The supplied launchers and CPU compatibility worker are not substitutes for that executable. Model execution, numerical equivalence and performance on the target GPU have not been independently qualified for 0.1.11-dev.

## What's new in 0.1.11-dev

- **Crimson Console.** A graphite-and-crimson identity, stateful original star, larger performance instrumentation, dedicated chat and model views, an Auto-Tune workspace and secondary diagnostics. Display motion can be reduced or disabled; the console consumes local telemetry rather than introducing a separate model backend.
- **Decode and prefill.** Opt-in checked target-argmax and request-local verification, partial scratch/staging allocation for longer prompts, bounded host spill and more detailed traffic accounting.
- **Adaptive tuning.** A baseline-first search generates candidates from observed bottlenecks, compares matched runs, independently rechecks promising configurations and retains up to three qualified trade-offs.
- **Native compatibility.** Expanded CPU graph and quantization support, including supported standard Phi-3 GGUF variants, alongside the existing architecture-specific CUDA runtime.
- **Build and launch.** Branded Windows entry points, explicit model directories, named presets, incremental Ninja builds and source-bound native artifact receipts. A matching build is required rather than silently accepting a stale or unrelated executable.

[Engineering status and limitations](docs/hyperstrata/STATUS-0.1.11-RU.md) · [Runtime changes](docs/hyperstrata/RUNTIME-021.md)

## Quick start

### Git source checkout

This development branch is a source snapshot, **not a published GitHub Release**. It does not contain model weights, a bundled Python installation, or the compiled Windows CUDA worker. For a reproducible Git checkout, disable automatic line-ending conversion while cloning:

```powershell
git -c core.autocrlf=false clone --branch dev/crimson-0.1.11 https://github.com/Pozit1vchic/HyperStrata.git
Set-Location HyperStrata
```

The Git source manifest describes this checkout, including the repository's explicit line-ending attributes. A separate developer kit has its own manifest and build receipts. Never mix native build receipts between the two layouts. Follow the build instructions below using a working local Python environment.

### 1. Prepare a Windows installation

Extract the complete matching developer kit into its own directory, for example `D:\HyperStrata`. Keep your existing model directory and any working inference installation intact.

For the main CUDA runtime, install or make available:

- Windows x64 and a compatible NVIDIA GPU/driver.
- Visual Studio 2022 Build Tools with the C++ toolchain and Windows SDK.
- NVIDIA CUDA Toolkit 12.9 (the target development configuration), or a compatible supported toolchain.
- CMake, Ninja and a working Python 3 interpreter with the host's required dependencies. The complete developer kit includes its Python host. A source-only checkout needs an appropriate environment.

The examples use the checked-in PowerShell-compatible `hyperstrata.cmd` launcher. The matching developer kit also provides a top-level `hyperstrata.exe` CLI entry point. The executable of the same name under `terminal\engine-hyper` is the native worker, not a replacement CLI launcher.

```powershell
Set-Location 'D:\HyperStrata'
.\hyperstrata.cmd doctor
.\BUILD-HYPERSTRATA.bat 6 --scope runtime
.\hyperstrata.cmd doctor --json
```

The runtime build includes the CUDA text engine and CPU vision reader. Use `--scope full` for additional native tools and CUDA vision. Build logs and native receipts provide useful diagnostics if the toolchain or an artifact is missing. Build completion is not an inference test.

For an existing, working Python environment, set its full interpreter path explicitly before the build or launch. For example:

```powershell
$env:HYPERSTRATA_PYTHON = 'D:\PolyStrata-890\terminal\.venv\Scripts\python.exe'
```

Avoid pointing this override at an obsolete or incomplete environment. The bundled host can be used without the override in the complete kit. The build targets SM120 by default; other NVIDIA architectures require an appropriate `HYPER_CUDA_ARCH` value and compatible compiler, runtime and model path.

[Windows build documentation](docs/HYPERSTRATA-WINDOWS-BUILD-RU.md) · [Build options and startup](docs/hyperstrata/BUILD-STARTUP-0.1.8-RU.md)

### 2. Register models and inspect the catalogue

```powershell
.\hyperstrata.cmd setup --models-dir 'D:\models'
.\hyperstrata.cmd models
.\hyperstrata.cmd info 'D:\models\model.gguf'
```

Substitute actual paths. For split GGUF, keep all parts together and pass the first shard. Inspection reads the model's metadata and shard layout without loading it for generation. A recognized architecture or quantization label does not guarantee that its tensor layout, tokenizer or runtime is compatible.

### 3. Start an existing trusted native configuration

For large MoE models, retain an established model-specific configuration instead of relying on automatic defaults. This example uses a previously configured local NemoChonk model; the paths are illustrative and should match your own installation.

```powershell
$config = 'D:\PolyStrata-890\terminal\strata-nemochonk-heretic.json'
.\hyperstrata.cmd profile-save nemo --config $config
.\hyperstrata.cmd serve --preset nemo --vision-mode cpu --port 8080 --open-console
```

The initial preset command is needed only once. To update an existing preset intentionally, use `profile-save` with `--replace`. Only import configurations you trust; they can contain native arguments, environment settings, local paths and execution options.

Wait for the actual **READY** address in the terminal before connecting clients. HyperStrata does not fetch models, overwrite your original GGUF or switch to another inference engine to conceal a missing backend. Managed runs isolate the working configuration and state by default.

When you are finished, stop the owned service:

```powershell
.\hyperstrata.cmd stop --port 8080
```

To interrupt loading before readiness, use `Ctrl+C` in the launching terminal. Stop an existing memory-heavy model before starting another instance.

[Russian quick start](START-HYPERSTRATA-RU.txt) · [CLI reference](docs/hyperstrata/CLI-QUICK-RU.md) · [Full guide](README-HYPERSTRATA-RU.md)

## Console and local API

The primary console organizes the model workflow into four views:

| View | Purpose |
| :--- | :--- |
| **Overview** | Active model, prefill and decode, time to first token, memory and performance history. |
| **Chat** | Local model conversation, history, branching, formatted output and request details. Reasoning controls depend on the active model template and backend. |
| **Models** | Inspect available models and configurations; choose the next local model without changing its weights. |
| **Auto-Tune** | Observe explicitly started tuning, inspect validated candidate strategies and select a configuration for a compatible future launch. |

<details>
<summary><strong>Explore Crimson: Chat, Models, Auto-Tune</strong></summary>

All screenshots below come from the compiled Console connected to synthetic UI fixtures; they are not hardware results.

| Chat | Models |
| :---: | :---: |
| <img src="docs/hyperstrata/assets/crimson-chat.webp" alt="Crimson conversation view" width="100%" /> | <img src="docs/hyperstrata/assets/crimson-models.webp" alt="Crimson model registry" width="100%" /> |

<img src="docs/hyperstrata/assets/crimson-autotune.webp" alt="Crimson Auto-Tune workspace with no qualified strategies" width="100%" />

</details>

Additional hardware, API, log and settings views are available without crowding the main workflow. The prepared console assets are served by the local API; Node.js is not required to run the packaged interface. Use `--no-console` for API-only operation, or `--lazy` to defer model loading. Lazy API readiness is not proof that the model is loaded.

For the primary native server on port 8080:

| Interface | Local address |
| :--- | :--- |
| Console | `http://127.0.0.1:8080` |
| OpenAI-compatible base URL | `http://127.0.0.1:8080/v1` |
| Anthropic-compatible base URL | `http://127.0.0.1:8080` |

The main server exposes compatible Chat Completions, Responses and Messages protocol paths, with streaming where supported. Its implementation and active model capabilities determine which features are available. Cloud-hosted tools, remote response storage and remote compaction are not emulated.

### Connect coding tools

With a supported model and a ready local server, open another terminal in the HyperStrata directory. For an already installed Codex CLI or Claude Code:

```powershell
.\hyperstrata.cmd client codex --port 8080 --cwd 'D:\MyProject'
.\hyperstrata.cmd client claude-code --port 8080 --cwd 'D:\MyProject'
```

The tools can also be configured manually using credential-free exports:

```powershell
.\hyperstrata.cmd connect codex --port 8080
.\hyperstrata.cmd connect claude-code --port 8080
.\hyperstrata.cmd connect opencode --port 8080
.\hyperstrata.cmd connect cline --port 8080
.\hyperstrata.cmd connect openai --port 8080
```

Set `HYPERSTRATA_API_KEY` to your own local server key if authentication is enabled. Do **not** substitute a cloud provider credential. Client launchers use separate temporary client configuration rather than overwriting normal global settings. They do not automatically fall back to a cloud model. Individual coding tools may have their own external integrations and permissions.

This is protocol integration with a local model, not an implementation of proprietary OpenAI or Anthropic models. Client version, context capacity, tokenizer, template and tool-call behavior matter. Compatibility with every client version and model combination has not been runtime-qualified.

[Client setup and protocol limitations](docs/hyperstrata/CLIENT-INTEGRATION-RU.md)

## Model and hardware support

A model name alone is not a compatibility guarantee. The native loader checks the architecture, tensor types and shapes, shard integrity, tokenizer and applicable execution features before generation.

| Execution path | Implemented scope | Important limitation |
| :--- | :--- | :--- |
| Primary CUDA | Registered model-specific graphs, including NemoChonk, Qwen4 experimental, Qwen3.5 MoE, DeepSeek4, Gemma4 and GLM5-next adapters. | A matching native build and supported tensor layout are required. No claim of support for every release of a named model family. |
| Native CPU compatibility | Supported Llama, Qwen2/Qwen3, selected Mixtral/Qwen3 MoE layouts, Gemma v1 and standard Phi-3 dense GGUF graph variants. | Text-completion reference backend; not equivalent to the primary CUDA engine. No full Chat Completions, Messages, Responses or image-input compatibility is implied. |
| GGUF / split GGUF | Native metadata, shard and supported quantized-weight readers; applicable FP16/BF16, Q, K, IQ, MXFP4 and NVFP4 paths. | Actual format support depends on architecture, tensor, backend and hardware. Not every dtype is available on every execution path. |
| Local Hugging Face snapshots / SafeTensors | Inspection and explicit conversion to GGUF for supported local model classes. | No generic direct SafeTensors inference. Conversion may require additional dependencies and disk space. |
| Vision | Compatible local GGUF image projectors and native vision readers for supported architectures. | **NemoChonk Pixtral uses CPU vision.** Text-only models and incompatible projectors do not gain image support. |
| Other accelerators and extreme model sizes | Inherited specialist backend code and ongoing engineering research. | HIP, SYCL, Metal and large-scale 150B–350B+ operation are not qualified targets of this Windows release. |

A large MoE model can have far fewer active than total parameters, but its complete weights still require storage and placement. Available RAM, VRAM, context length, cache layout, expert routing and the host/GPU interconnect all constrain performance.

[Compatibility details](docs/hyperstrata/NATIVE-MODEL-COVERAGE-0.1.10-RU.md) · [Loader](docs/hyperstrata/MODEL-LOADER-RU.md) · [Vision and GGUF](docs/hyperstrata/VISION-GGUF-RU.md) · [Vision API](docs/HYPERSTRATA-VISION-API-RU.md)

## Architecture

```text
  CLI / Console / External client
               |
  Local model management and HTTP / SSE
               |
  Native runtime / compatible CPU worker
               |
  Model graph · Attention · Expert routing · Quantized kernels
               |
  GPU resident state <--> Host memory / expert staging
                                    |
                             Local storage
```

Model-specific computation remains in the native execution path. The Python host manages processes, model preparation, tokenization and API transport. The Svelte/TypeScript console is a local client of the same host. Local vision readers feed image embeddings to compatible native model paths. The diagram describes logical data flow, not a measurement of transfers or throughput.

| Research subsystem | Role |
| :--- | :--- |
| [HKS](docs/hyperstrata/HKS.md) | Qualified kernel selection tied to device, runtime and workload shape. |
| [HMS / HEP](docs/hyperstrata/HMS_HEP.md) | Hybrid memory and expert placement, caching and admission policies. |
| [HSD](docs/hyperstrata/HSD.md) | Experimental speculative decoding, verification, rollback and accepted-token accounting. |
| [HGC](engine/src/hyper/hgc/NEMO_Q8_REUSE.md) | Scoped graph-level reuse of temporary prefill representations. |
| [HAQ](docs/hyperstrata/HAQ.md) | Explicit, bounded tensor preparation and persistent quantized cache. No automatic substitution of live weights. |
| [HAT and adaptive tuning](docs/hyperstrata/INTELLIGENCE-0.1.11-RU.md) | Hardware-aware planning and measured candidate selection, with separate qualification. |

Experimental compute policies must pass the relevant numerical and performance checks. Unsupported cases fall back to an admitted path or fail explicitly; lowering precision or silently shrinking the context is not treated as an optimization.

## Performance and qualification

Current research targets on the reference **RTX 5070 (12 GB) / Core Ultra 7 / 64 GB RAM / NemoChonk 95B-A7B MXFP4_MOE** setup:

| Research objective | Target | 0.1.11-dev status |
| :--- | ---: | :--- |
| Committed decode | **400 tok/s** | Not demonstrated |
| Fresh input prefill | **10,000 tok/s** | Not demonstrated |

These are engineering objectives, **not benchmark results or performance guarantees**. Prior owner-provided A/B reports identified costly expert transfers, residual traffic, startup I/O and numerical-comparison issues on earlier binaries. They are documented separately and do not qualify this version.

Validation uses matched model files, tokenizer, architecture, quantization, context, prompt tokens, generated-token budgets, device, software identity and execution mode. Report actual committed tokens and fresh input work, not proposed drafts or previously cached prefixes. TTFT, decode, prefill, elapsed loading time and memory are separate measurements.

### Optional: evaluate candidate strategies

Only run tuning when you explicitly intend to perform measurements on your own machine. Stop active inference first so that the GPU and host memory are available for the experiment.

```powershell
.\hyperstrata.cmd tune --quick --config $config --budget 1800
```

From another terminal:

```powershell
.\hyperstrata.cmd tune --status
.\hyperstrata.cmd tune --cancel
```

The time budget is a limit, not a completion-time estimate. The current tuner is scoped to native, single-stream NemoChonk CUDA. Candidates are compared against the baseline and independently rechecked; the process may legitimately return zero qualified strategies. It never needs to invent a top three. Selecting a result changes the choice for a compatible future launch, not the current model weights or original configuration.

For detailed experiments, use the separate A/B protocol. Keep unqualified optimizations opt-in. The console opening, installation and read-only status commands do not initiate an inference benchmark.

[Baseline evidence](docs/hyperstrata/BASELINE-0.1.11-RU.md) · [Tuning methodology](docs/hyperstrata/INTELLIGENCE-0.1.11-RU.md) · [A/B measurement protocol](docs/hyperstrata/OVERHAUL-MEASUREMENT-RU.md) · [Performance engineering specification](docs/hyperstrata/TZ-Performance-Overhaul-400-10000.md)

## Repository layout

| Path | Contents |
| :--- | :--- |
| [`engine/`](engine/) | Native model graphs, execution, quantized kernels, memory and backend implementations. |
| [`engine/src/hyper/`](engine/src/hyper/) | HyperStrata-specific runtime components and compatibility work. |
| [`terminal/`](terminal/) | Model management, tokenizer integration, host and native-worker communication. |
| [`terminal/serve/`](terminal/serve/) | Local HTTP/SSE server and protocol adapters. |
| [`terminal/serve/console-src/`](terminal/serve/console-src/) | Svelte/TypeScript Crimson Console source. |
| [`tools/windows/`](tools/windows/) | Build orchestration and Windows entry-point packaging. |
| [`tools/bench/`](tools/bench/) | Explicit benchmark, profiling and qualification tooling. |
| [`docs/hyperstrata/`](docs/hyperstrata/) | Engineering decisions, release status, compatibility and subsystem documentation. |

Development contributions should preserve the existing public/native protocols, model fidelity, ownership boundaries and third-party notices. Provide reproducible, narrowly scoped evidence; distinguish source inspection, compilation, synthetic fixtures and physical GPU results. Never commit model weights, private logs, credentials, generated build caches or machine-specific state. See the [engineering guidance](AGENTS.md).

### Troubleshooting

| Symptom | First action |
| :--- | :--- |
| Native runtime not built or receipt mismatch | Run `doctor --json`, then build this exact checkout with the installed CUDA/MSVC toolchain. Do not copy an old worker into a newer release. |
| Missing `jinja2` or `regex` | Select the correct bundled host or set `HYPERSTRATA_PYTHON` to an existing working interpreter. |
| Native CUDA architecture mismatch | Confirm toolkit support and set the intended `HYPER_CUDA_ARCH` before rebuilding. |
| Model metadata recognized but launch fails | Verify the actual architecture, complete shards, tokenizer, context and matching mmproj if using vision. |
| API ready but model not loaded | Check whether `--lazy` was selected and read the actual load status. |
| No valid tuning results | Read the rejection reasons; insufficient resources, mismatched evidence or failed parity are valid outcomes. |

By default, the managed API is local to the same machine. Do not expose it to untrusted networks without appropriate authentication and access controls. Use only trusted run configurations. Redact private paths, prompts, keys and sensitive state from public bug reports; disclose sensitive security issues privately.

[Runtime quick start](docs/hyperstrata/RUNTIME-QUICKSTART-RU.md) · [Operator guide in Russian](README-HYPERSTRATA-RU.md)

## Credits and licensing

HyperStrata is an independent fork, not an official release of its upstream projects. Its native source provenance is PolyStrata PR #890, head `64d722b5d89ff3064ca8a7c70ecdcd9b05918188`, together with the documented local source and Nemo200 overlays.

The original MIT copyright notices for **Niko1221 and the Strata contributors** and **VecSzn and the PolyStrata contributors** are retained. The vendored GGUF/GGML, llama.cpp, XGrammar and other dependencies retain their own licenses and notices, which apply to their respective files.

Research into external runtimes informs engineering choices; research alone does not mean someone else's engine or code has been incorporated. Restricted llm.asm code has not been included.

[MIT license](LICENSE) · [Attribution and notices](NOTICE-HYPERSTRATA.md) · [Source provenance](docs/hyperstrata/research/ARCHIVE_PROVENANCE.md) · [Comparative research](docs/hyperstrata/research/00-COMPARATIVE-RU.md) · [Third-party files](engine/third_party/)

<div align="center"><sub>HyperStrata · Run locally. Measure honestly. Optimize deliberately.</sub></div>
