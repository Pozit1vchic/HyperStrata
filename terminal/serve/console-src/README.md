# HyperStrata Console

Svelte 5 / TypeScript / Vite, served by the engine's local Python HTTP server. The portable copy contains compiled, lazy-loaded assets in `../console-dist`; no Node process, CDN, webfonts service or package manager is required on the user's PC. Launch with the normal HyperStrata serve command. The UI uses only same-origin API endpoints; keys remain in page memory. Preferences and conversation history live in this browser's IndexedDB.

## Navigation

**Overview · Chat · Models · Auto-Tune.** Hardware, API, Logs and Settings are accessible from the secondary header menu. The Engine/configuration section is available within Auto-Tune. Old `#playground` and `#engine` links remain supported. No Studio, developer section, separate benchmark tab or 400/10000 achievement gauges.

- **Overview:** model identity and native measurements. Source labels differentiate the live request and last completed request. Zero is distinct from an absent reading, and missing chart samples create gaps. The data series resets on backend/model change. PCIe and disk counters in Hardware are independent observations, never a purported direct disk-to-GPU flow or per-request attribution.
- **Chat:** streaming, local history, attachments and reasoning capability controls. Refer to the Chat integration notes. Unavailable usage and model capabilities remain unavailable.
- **Models / Engine:** model load/unload, config inspection and explicitly user-initiated Auto-Tune when permitted. Its phase, evidence and alternatives come from the backend. There can be zero, one, two or three supported recommendations; there are no mock results and no automatic benchmark on page open. Start needs a matching installed configuration, unloaded model, empty queue and affirmative owner decision. On handoff, a separate local page (`../maintenance`) shows actual progress/cancel; the engine's API is temporarily unavailable. Status and selection do not silently restart inference.
- **Hardware / API / Logs:** available hardware readings, request examples for supported endpoints and bounded diagnostics. No hardcoded localhost hostname is presented as the connected host. Inputs that call the engine are explicit actions.
- **Settings:** language, zoom, motion switch, intensity, sampling interval and local history controls.

## Animation & accessibility

Crimson uses the **original unaltered logo.png** with alpha-masked light sectors, at its native orientation. Startup, idle, loading, prefill, reasoning, decode, tuning, ready and error use distinct visual treatments; offline and unloaded remain static. Actual server state drives the treatment. A confirmed transition from unloaded/loading shows a one-shot ready animation. Tuning progress and its phase labels come from the local tuner, never time-based estimates. Incoming phases are only as precise as the backend emits them (for Chat, the active stream). CSS motion tokens, system reduced-motion, intensity and document visibility prevent decorations from competing with content. Terminal numbers and screen reader labels use the original measurement, not an interpolated sample. The independent maintenance screen has its own motion control, language selector and system reduced-motion support.

## Rebuild on a development computer

Run `BUILD-CONSOLE.cmd` on Windows or `./build-console.sh` on Linux. Build scripts restore the lockfile, check TypeScript/Svelte and compile Vite; the standard engine build does not need Node. Do not copy node_modules into archives. Preserve THIRD_PARTY_NOTICES.md and THIRD_PARTY_LICENSES.

## Design and verification

Alignment/low-noise hierarchy: [Linear design notes](https://linear.app/now/how-we-redesigned-the-linear-ui). Compact actions: [Raycast](https://www.raycast.com/). Local model/Chat distinction: [LM Studio](https://lmstudio.ai/). Typography and sparse data surfaces: [Geist](https://vercel.com/geist/introduction). Purposeful, reducible motion: [Apple HIG](https://developer.apple.com/design/human-interface-guidelines/motion). These informed the design; none of their assets are redistributed.

Visual QA used Chromium on **intercepted synthetic UI inputs only**, in a separate local session. No model, native benchmark, first-party service interaction or hardware test was run. See the accompanying visual QA report. A rendering check is not an inference impact measurement; physical high-refresh display and engine impact under real load remain owner-side work.
