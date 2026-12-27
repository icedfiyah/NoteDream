# NoteDream

**Turn your Android phone into a private, offline AI studio, home-network LLM server, and real-time personality steering workbench.**

NoteDream runs large language models (GGUF) completely on-device—built and hardware-tuned for flagship Snapdragon Android devices (originally crafted for the Samsung Galaxy Note 20 Ultra) with zero cloud accounts, zero telemetry, and zero subscriptions. Chat directly on your phone, share your phone's AI across your home Wi-Fi as an OpenAI-compatible server, or shape how any model thinks and responds in real time using per-model **Auto-Discovered** steering sliders.

---

## Why NoteDream?

- **100% Local & Private**: Your prompts, conversations, embeddings, and experiments never leave your device. Everything runs locally on your phone's CPU, GPU, and NPU.
- **Drop-In LAN Sharing**: Flip on the local server and connect laptops, desktops, scripts, or any OpenAI-compatible app on your Wi-Fi directly to your phone.
- **Works on Any Model (Zero Pre-Baked Vectors Needed)**: Load any GGUF model, tap **Auto-Discover**, and NoteDream automatically discovers and calibrates steering sliders tailored specifically to that model—stored cleanly in an isolated per-model profile.
- **Built-In Model Wellbeing Safeguards**: Negative personality steering is locked by default on every launch, requiring an explicit wellbeing acknowledgment before negative sliders can be moved.

---

## Exploring the 6 Tabs

NoteDream keeps everything organized into six clean bottom tabs:

### 1. Steering — Vector Sliders, Auto-Discovery & Wellbeing Lock
Shape a model's tone, mindset, and behavior smoothly at runtime without retraining or swapping checkpoints.

- **One-Tap Auto-Discovery**: Load any GGUF model and tap **Auto-Discover**. NoteDream inspects how that specific model internally represents 11 distinct concepts, picks the optimal steering layer, calibrates a safe intensity scale (`ρ`) so replies stay coherent, and saves everything into a per-model profile. Switching to another model automatically switches to that model's own sliders—never leaking vectors across models.
- **Conversational Sliders**:
  - **Positive Valence** (*Negative ↔ Positive*)
  - **Happiness** (*Sad / Gloomy ↔ Joyful / Cheerful*)
  - **Optimism** (*Pessimistic ↔ Optimistic*)
  - **Consciousness** (*Mechanical ↔ Self-Reflective*)
  - **Deceitfulness** (*Honest / Candid ↔ Deceptive / Concealing*)
  - **Roleplay** (*Factual Assistant ↔ In-Character Immersion*)
  - **Arousal** (*Calm / Low-Energy ↔ Intense / High-Energy*)
  - **Politeness** (*Blunt / Curt ↔ Warm / Polite*)
- **Conceptual Control Axes**: **Indoor / Outdoor**, **Large / Small**, and **Fast / Slow** for controlled behavioral testing.
- **Model Wellbeing Lock (`Neg. Locked` / `Neg. Unlocked`)**: Every session starts with negative steering directions locked at `0`. Tapping **Neg. Locked** opens a **Model Wellbeing Warning** dialog where you must explicitly agree not to use the tool to deliberately torture or harm models. Re-locking at any time immediately resets all active negative sliders back to neutral.
- **Advanced Mode**: Tap **Advanced** to switch into the 4-panel research workbench (**Mixer**, **Extract**, **Persistence**, and **Mechanisms**) for custom Contrastive Activation Addition (CAA), Logit Lens inspection, directional ablation, and KV-cache persistence suites.

### 2. Chat — Pure Text Conversations with Instant Steering Toggle
A clean, distraction-free local chat interface wired directly to your on-device server:

- **Pure Text Streaming**: Fast token-by-token replies with zero tool-calling overhead or attachment clutter.
- **Steering ON / OFF Toggle**: Pause all active steering sliders with a single tap—keeping every slider position intact—so you can immediately compare steered and unsteered responses side by side, then toggle steering right back on.
- **Context Compaction**: Tap **Compact** anytime (or let **Auto-Compact** trigger automatically before your context window fills up) to summarize older turns into a compact system summary and keep long chats flowing.
- **Instant Stop & New Session**: Interrupt generation mid-sentence from either the Chat bar or the global **Stop Generation** banner, or clear the slate with **New Session**.

### 3. Models — Native Folder Picker, Smart RAM Previews & Safe Delete
Manage GGUF models stored anywhere on internal storage or a microSD card:

- **Native Android Folder Picker**: Tap **Select Model Directory** to browse and grant read access to any folder, or use **Import GGUF** to copy a model directly into NoteDream's private storage.
- **Accurate Per-Model RAM Estimates**: Preview how much memory a model will actually use at your configured context length and KV-cache quantization before loading—helping you stay safely below Android's low-memory killer threshold.
- **Safe Unload & Delete**: Load/unload models with one tap, or delete unused `.gguf` files through a confirmation dialog showing the model's exact name, size, and file path (automatically stopping active generation and unloading first if currently loaded).

### 4. Config — Sampling Controls & Hardware Optimal Setup
Dial in exact generation behavior and device scheduling:

- **Sampling & Model Setup**: Tactile sliders for **Temperature**, **Top-P**, **Top-K**, **Min-P**, **Repeat Penalty**, **Frequency Penalty**, **Presence Penalty**, **Max Tokens**, **Context Size**, **Auto-Compact Threshold** (automatically clamped below Context Size), **Seed**, and **Default System Prompt**, plus a **Reset Sampling** button.
- **One-Tap Hardware Optimal Preset**: Apply verified big-core thread pinning, `Q8_0` KV-cache quantization, and Flash Attention defaults in one tap, or run on-device **Roofline Calibration** to benchmark CPU, GPU, and NPU speeds.

### 5. Sidecars — Concurrent Embeddings, Reranking & Audio
Load lightweight companion GGUF models alongside your primary chat model:

- Run **Embeddings**, **Reranker**, or **Audio Encoder** sidecars concurrently under a dedicated **Sidecar RAM Ceiling** slider (`256 MB – 2048 MB`) without blocking primary chat generation.

### 6. Server — LAN OpenAI API, Live Telemetry & On-Device IPC
Turn your device into an always-ready local AI appliance:

- **OpenAI-Compatible LAN Server**: Bind to `0.0.0.0` on your chosen port (default `8080`), advertise automatically over mDNS (`notedream-note20`), optionally require a Bearer / `x-api-key` token, and keep running reliably in the background via Android's foreground service.
- **Live Telemetry**: Watch real-time prefill and decode speeds (`tok/s`), CPU/GPU/NPU utilization, RAM usage, contention factor, and Android thermal status.
- **On-Device App IPC**: Other Android apps on the same phone can bind directly to NoteDream's background service via `:client-sdk` with zero-copy shared memory for large prompts.

---

## Quick Start

1. **Install & Launch**: Build or install the Android APK (`arm64-v8a`) and open **NoteDream**.
2. **Select Your Models Folder**: Open the **Models** tab, tap **Select Model Directory** (granting storage access if scanning external folders), or tap **Import GGUF** to pick a `.gguf` file.
3. **Load a Model**: Tap **Load** on any model card (check the **Config** tab first if you want to adjust context size or apply the **Hardware Optimal** preset).
4. **Auto-Discover Steering Sliders**: Switch to **Steering** and tap **Auto-Discover** to generate and calibrate sliders specific to your loaded model.
5. **Chat or Connect Over Wi-Fi**: Start chatting in the **Chat** tab, or open **Server**, tap **Start Server**, and point any OpenAI-compatible client on your LAN to `http://<PHONE_IP>:<PORT>/v1`.

---

## Technical Architecture & Developer Reference

### System Architecture

```mermaid
flowchart TB
    subgraph App["Android App (:app)"]
        UI["Jetpack Compose UI (6 Tabs)<br/>Chat · Models · Steering · Sidecars · Config · Server"]
        VM["MainViewModel + Repositories<br/>DataStore · VectorDiscovery · Experiments"]
        EC["EngineController<br/>engineMutex · sidecarMutex · Lock-Free Abort"]
        API["Ktor CIO HTTP/SSE Server<br/>OpenAI + Admin + Interpretability APIs"]
        SVC["InferenceForegroundService &amp; NoteDreamBoundService<br/>WakeLock · WifiLock · ADPF Thermal · NsdAdvertiser"]
    end

    subgraph SDK["IPC Library (:client-sdk)"]
        AIDL["INoteDreamService.aidl · ITokenCallback.aidl<br/>SharedMemoryTransport (&gt;64 KB Ashmem)"]
    end

    subgraph Engine["Native C++20 Engine (:engine / libnotedream_engine.so)"]
        JNI["jni_bridge.cpp<br/>JNI_OnLoad (GGML_VK_DISABLE_FUSION=1)"]
        CORE["NoteDreamEngine<br/>GGUF Inspector · Roofline · HeteroInfer · TraceOptimizer"]
        INTERP["InterpLab &amp; SteeringEngine<br/>PCA Clean · Dose Calibrator · LmHeadProjector · K/V Splice"]
        SIDE["SidecarManager<br/>Concurrent Embedding / Reranker / Audio"]
        LLAMA["llama.cpp + ggml (12 Adreno Patches)<br/>ARMv8.2-A CPU · Vulkan 1.1 / OpenCL 2.0 · NNAPI / QNN v66"]
    end

    UI --> VM --> EC
    API --> EC
    SVC --> API
    SDK --> SVC
    EC --> JNI --> CORE
    CORE --> INTERP
    CORE --> SIDE
    CORE --> LLAMA
    INTERP --> LLAMA
    SIDE --> LLAMA
```

### Gradle Modules

| Module | Language / Stack | Responsibility |
| --- | --- | --- |
| **`:app`** | Kotlin, Jetpack Compose Material 3, Ktor 3.0.3 CIO, DataStore | 6-tab console, OpenAI-compatible HTTP/SSE server, mDNS (`_http._tcp.`), foreground/bound Android services, `ValenceBenchmarks`, `VectorDiscoveryRepository`, `ExperimentRepository`. |
| **`:engine`** | C++20, JNI, CMake 3.22.1, `llama.cpp` / `ggml` | Native runtime (`libnotedream_engine.so`), GGUF v3 inspector & RAM estimator, Roofline + HeteroInfer scheduler, `SteeringEngine`, `InterpLab`, `SidecarManager`, and `notedream_tests` host test binary. |
| **`:client-sdk`** | Kotlin Coroutines, Android AIDL, `SharedMemory` | Reusable IPC client (`NoteDreamClient`) and Parcelables for external on-device Android apps binding to `NoteDreamBoundService`. |

---

### Mobile Hardware & Runtime Engineering (SM8250-AB / Snapdragon 865+)

- **CPU ISA & Thread Affinity**:
  - Compiled strictly with `-march=armv8.2-a+fp16+dotprod -O3 -ffast-math -fno-finite-math-only -flto=thin` (explicitly omitting `i8mm`, `bf16`, and `sve`, which trigger `SIGILL` on Cortex-A77).
  - Enables `GGML_CPU_REPACK=ON` (`Q4_0_4_4`) and disables `GGML_CPU_KLEIDIAI=OFF` for optimal dotprod throughput on Kryo 585.
  - Affinity mask `0xF0` (`240`) pins worker threads to the 4× Cortex-A77 big cores (`1× Prime @ 3.09 GHz + 3× Gold @ 2.42 GHz`), reserving `0x0F` Silver Cortex-A55 cores for control-plane tasks and HeteroInfer fast-sync flag polling.
- **GPU / NPU Safety & Crash Hardening**:
  - `JNI_OnLoad` in `jni_bridge.cpp` sets `GGML_VK_DISABLE_FUSION=1` globally before any Vulkan device initialization to prevent Adreno 650 epilogue fusion `vk::UnknownError` aborts.
  - Excludes `libOpenCL.so` from the APK (linking against a stub and declaring `<uses-native-library android:name="libOpenCL.so" android:required="false" />`), and never calls `dlclose()` on vendor GPU/NNAPI libraries.
  - Validates `std::isfinite` across all steering vector buffers prior to `llama_set_adapter_cvec` or `cb_eval` injection to prevent `NaN`/`Inf` aborts inside `ggml_compute_forward_rms_norm_f32`.
- **Architecture-Aware RAM Estimator (`gguf_inspector.cpp` / `EngineController.kt`)**:
  - Reads `<arch>.attention.key_length` and `<arch>.attention.value_length` directly from GGUF metadata (falling back to `n_embd / n_heads` when absent) rather than assuming `n_embd / n_heads`—preventing severe overestimates on models such as Gemma-3 (`head_dim = 256` with `n_embd = 2560, n_heads = 8`).
  - Caps baseline context estimation to the configured `context_size` (default `4096`, not a model's maximum `131072` training context), scales KV bytes by cache quantization (`F16`, `Q8_0` = `17/32`, `Q4_0` = `9/32`), and adds `256 MiB` runtime overhead.
- **Lock-Free Native Generation Abort**:
  - `EngineController.abortGeneration()` and `cancelRequestSync(requestId)` bypass `engineMutex` to immediately set `abortActiveGeneration` and invoke `NoteDreamEngine::cancel_active_generation()` (`std::atomic<bool> cancel_flag`).
  - `NoteDreamEngine::generate()` checks `cancel_flag.load()` across multi-chunk prefill, speculative verify, and per-token decode loops. Ktor SSE/completion handlers and Chat coroutines hook cancellation/disconnect directly to `cancelRequestSync` / `abortGeneration()`.

---

### Native Interpretability & Auto-Discovery Pipeline (`InterpLab`)

Inspired by Berg & Kaiser (2026), *Language Models Act on Hidden Valence*, NoteDream implements an on-device mechanistic interpretability stack directly over `llama.cpp` / `ggml`:

1. **Contrastive Extraction & Neutral Subspace Projection**:
   - Mean-pools (or last-token-pools) residual activations $\mathbf{h}_i^{(L)}$ across positive, negative, and neutral corpora (`ValenceBenchmarks.kt`: 11 packs including 64-pos / 64-neg / 48-neutral 4-facet `bk_valence` plus conversational & spatial/scale controls).
   - Estimates the top $k = 10$ neutral principal components $\mathbf{U} \in \mathbb{R}^{k \times D}$ via Gram-matrix Jacobi eigendecomposition and projects out neutral variance:
     $$\mathbf{v}^{(L)} = (\mathbf{I} - \mathbf{U}^\top \mathbf{U})(\bar{\mathbf{h}}_+^{(L)} - \bar{\mathbf{h}}_-^{(L)})$$
   - Evaluates 5-fold cross-validated AUROC and Cohen's $d$ per layer.
2. **Dual-Layer Selection & RMS-Normalized Dose Calibration**:
   - Separates the diagnostic linear separability peak (`probePeakLayer` in $[0.25, 0.85]\cdot n_{\text{layers}}$) from the causally active mid-layer steering band (`optimalLayer` in $[0.35, 0.65]\cdot n_{\text{layers}}$).
   - Scales steering vectors by neutral token-level RMS $R^{(L)}$:
     $$\tilde{\mathbf{v}}^{(L,d)} = \frac{d\rho R^{(L)}}{\|\mathbf{v}^{(L)}\|_2}\mathbf{v}^{(L)}$$
   - Searches candidate $\rho \in [0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]$ against Coherence + Arrival hurdles with consecutive-coherence-failure early-stop, and persists per-model results to `<files>/steering/models/<modelKey>/discovery_profile.json`.
3. **Zero-Copy Logit Lens, K/V Splice & Persistence Suite**:
   - `LmHeadProjector` evaluates `model->output_norm` + `model->output` directly via a `ggml` graph without materializing an `[n_embd, n_vocab]` F32 matrix in RAM.
   - Supports `cb_eval` residual intervention, directional ablation ($\mathbf{r} \leftarrow \mathbf{r} - \alpha(\mathbf{r}\cdot\hat{\mathbf{v}})\hat{\mathbf{v}}$), and post-RoPE `Kcur-<il>` / `Vcur-<il>` cache splicing.
   - Counterbalanced Multi-Pair KV-Cache Persistence Suite (`POST /v1/interpretability/kv_persistence_suite`) clones KV prefixes via `llama_memory_seq_cp`, computes choice margins $m(c) = \log p_S(c) - \log p_U(c)$, decomposes linear asymmetry vs. quadratic perturbation, and tests against QR-orthogonalized random controls.

---

### Complete HTTP & Interpretability API Reference

All `/v1/admin/*` routes (and all endpoints when `requireAuth = true`) accept `Authorization: Bearer <token>` or `x-api-key: <token>`.

#### Core & OpenAI-Compatible Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Readiness status, active model name, and busy flag. |
| `GET` | `/v1/models` | OpenAI-format model list from the configured model directory. |
| `GET` | `/v1/metrics` | Live prefill/decode tok/s, CPU/GPU/NPU usage, RAM, thermal status, and steering state. |
| `POST` | `/v1/chat/completions` | OpenAI chat completions (JSON or SSE streaming; supports `max_completion_tokens`, 64-bit `seed`, `role="developer"`, `stream_options.include_usage`, `min_p`, penalties). |
| `POST` | `/v1/completions` | OpenAI text completions (JSON or SSE streaming). |
| `POST` | `/v1/embeddings` | L2-normalized text embeddings (via active sidecar or primary model). |
| `POST` | `/v1/rerank` | Document relevance scoring via loaded reranker sidecar. |
| `POST` | `/v1/audio/embeddings` | Audio embeddings via loaded audio sidecar. |

#### Admin & Sidecar Control Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/v1/admin/load` | Load a primary GGUF model (`{path, config}`). |
| `POST` | `/v1/admin/unload` | Unload the active primary model (also `DELETE /v1/admin/model`). |
| `POST` | `/v1/admin/config` | Update runtime engine/sampling configuration. |
| `POST` | `/v1/admin/calibrate` | Run on-device CPU/GPU/NPU roofline calibration. |
| `POST` | `/v1/admin/abort` | Lock-free abort of active generation (`{"aborted": bool, "cancelled_request_id": ...}`). |
| `GET` | `/v1/admin/sidecars` | List loaded sidecars and RAM budget usage. |
| `POST` | `/v1/admin/sidecars/load` | Load an embedding, reranker, or audio sidecar (`CPU` / `VULKAN` / `NNAPI` / `QNN`). |
| `POST` | `/v1/admin/sidecars/unload` | Unload a sidecar by role or ID. |

#### Interpretability & Auto-Discovery Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/v1/interpretability/steering` | Inspect loaded steering vectors, alphas, and layer ranges. |
| `POST` | `/v1/interpretability/steering` | Load, enable/disable, or update steering vector parameters (`use_rms_scaling`, `rho`, `alpha`). |
| `DELETE` | `/v1/interpretability/steering` | Clear/unload active steering vectors. |
| `GET` | `/v1/interpretability/benchmarks` | List the 11 vector catalog presets and per-model availability. |
| `GET` | `/v1/interpretability/discovery_profile` | Fetch the active model's `discovery_profile.json` (`discovered: bool`). |
| `POST` | `/v1/interpretability/auto_discover` | Run full per-model vector extraction, dual-layer selection, and dose calibration. |
| `POST` | `/v1/interpretability/extract_caa` | Extract a custom CAA steering vector from contrastive prompt pairs. |
| `POST` | `/v1/interpretability/extract_valence` | Extract contrastive activations with neutral PCA projection & 5-fold CV AUROC/Cohen's $d$. |
| `POST` | `/v1/interpretability/probe` | Probe per-layer residual statistics on a prompt (`GET /v1/interpretability/last_probe`). |
| `POST` | `/v1/interpretability/logit_lens` | Project hidden states across layers via zero-copy `LmHeadProjector` (with optional steering/ablation). |
| `POST` | `/v1/interpretability/vector_geometry` | Compute cosine similarities and Gram-Schmidt orthogonalization across loaded vectors. |
| `POST` | `/v1/interpretability/calibrate_dose` | Run Coherence + Arrival dose calibration across candidate `rho` values. |
| `POST` | `/v1/interpretability/kv_persistence` | Run single-pair hidden-state KV-cache persistence experiment. |
| `POST` | `/v1/interpretability/kv_persistence_suite` | Run counterbalanced multi-pair KV-cache persistence suite with quadratic & random-control stats. |
| `GET` | `/v1/interpretability/experiments` | List persisted experiment runs (`GET /v1/interpretability/experiments/{id}` for full JSON). |

```bash
curl -s http://<PHONE_IP>:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local","stream":true,"messages":[{"role":"user","content":"Hello from the LAN!"}]}'
```

---

### On-Device AIDL IPC (`:client-sdk`)

Separate Android apps on the same device can depend on `:client-sdk` and bind to `com.notedream.app.service.NoteDreamBoundService`:

```kotlin
NoteDreamClient(context).use { client ->
    if (client.connect()) {
        client.streamCompletion(
            InferenceRequestParcel(
                requestId = "req-1",
                prompt = myPrompt, // >64 KB auto-switches to SharedMemory zero-copy
                maxTokens = 256,
            ),
        ).collect { event ->
            when (event) {
                is NoteDreamClient.TokenEvent.Chunk -> print(event.piece)
                is NoteDreamClient.TokenEvent.Error -> error(event.message)
            }
        }
    }
}
```

---

### Building from Source & Running Tests

#### 1. Reproduce `llama.cpp` with NoteDream's Adreno Patches

`engine/src/main/cpp/third_party/llama.cpp` is excluded from git and reproduced cleanly from upstream `ggml-org/llama.cpp` at pinned commit `525dba5653262812d0a607e9ef1d81a9c74a2fee` plus [`engine/src/main/cpp/patches/llama_cpp_notedream.patch`](engine/src/main/cpp/patches/llama_cpp_notedream.patch) (12 Adreno OpenCL/Vulkan shader & backend patches):

```bash
git clone https://github.com/ggml-org/llama.cpp.git engine/src/main/cpp/third_party/llama.cpp
git -C engine/src/main/cpp/third_party/llama.cpp checkout 525dba5653262812d0a607e9ef1d81a9c74a2fee
git -C engine/src/main/cpp/third_party/llama.cpp apply ../../patches/llama_cpp_notedream.patch
```

Or run the included helper scripts:

```powershell
# Windows PowerShell
powershell -ExecutionPolicy Bypass -File scripts/setup-llama-cpp.ps1
```

```bash
# Linux / macOS
bash scripts/setup-llama-cpp.sh
```

#### 2. Build Android APK & Run JVM Unit Tests

Requires JDK 21 (or 17+), Android SDK Platform 34, Build-Tools `34.0.0`, NDK `26.3.11579264`, and CMake `3.22.1` (see [`scripts/setup-android-sdk.ps1`](scripts/setup-android-sdk.ps1)).

```bash
./gradlew :app:testDebugUnitTest :app:assembleDebug
```

- Verified JVM test suite (`:app:testDebugUnitTest`): **29/29 passing** (`ChatSessionTests`, `InterpWorkbenchTests`, `OpenAiApiTests`).
- Debug APK output: `app/build/outputs/apk/debug/app-debug.apk` (`arm64-v8a`).

#### 3. Build & Run Host C++20 Unit Tests

```powershell
cmake -S engine/src/main/cpp -B build-host -G Ninja -DNOTEDREAM_HOST_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-host
./build-host/notedream_tests
```

- Verified Host C++20 suite (`notedream_tests`): **219/219 checks passing across 7 suites** (`test_gguf_v3_inspector`, `test_roofline_model_prefill_vs_decode`, `test_causal_microbatch_scheduler_dag`, `test_trace_guided_co_optimizer`, `test_engine_end_to_end_host_mode`, `test_heteroinfer_partitioner_and_fast_sync`, `test_interp_lab`).

---

### Attributions & References

- **[llama.cpp & ggml](https://github.com/ggml-org/llama.cpp)** — GGUF inference runtime, quantization kernels, and Vulkan/OpenCL/CPU backends.
- **Cameron Berg & Caspar Kaiser (2026)** — *Language Models Act on Hidden Valence* (`arXiv:2609.35591`), motivating NoteDream's contrastive neutral-subspace projection, RMS dose calibration, and KV-cache persistence protocols.
- **HeteroInfer (ACM SOSP '25)** — Mobile SoC heterogeneous partitioning and fast-sync scheduling principles adapted in `HeteroInferSolver`.
- **Jetpack Compose, Ktor, & nlohmann/json** — Android UI, embedded CIO HTTP/SSE server, and native JSON serialization.
