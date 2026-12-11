# ApexSwarm

**A local compound reasoning engine for Apple Silicon.**

ApexSwarm adds a third layer to the local AI stack through **verified test-time
compute**. It takes a lightweight model, runs parallel candidate solutions,
verifies them in an isolated sandbox, applies visual inspection where needed,
and returns a single verified response. It includes an OpenAI-compatible proxy,
a web interface, and a native macOS app.

The presentation uses **Inkling-2-Mini NVFP4**, an approximately 18.6 GB
multimodal checkpoint, with **Splash 1.7.3** or **MLX 0.32.5**. Reported response
times range from 0.6 seconds for quick agent turns to 23–69 seconds for selected
olympiad algorithms and reasoning tasks.

This README translates the content and embedded result tables of the Spanish
presentation into English. The measurements below were reported on an
**Apple M5 Max with 128 GB of unified memory**. Open the HTML file locally for
the interactive demos and charts. [Original presentation](ApexSwarm-Presentacion.html)

| Highlight | Reported result |
| --- | --- |
| **v0.6.0 (`v5.7.5 Imaginative IQ, 3D Studio v6.2, Projects/Memory & Local STT`)** | **`Real-Work v1`: `100.0 / 100` · ApexForge v5.7 Auto-Route (`9.3/10` Cloud / `9.2/10` 100% Local) · Multi-Family Idea Crossover (`HC5 7.62 → 9.36`, `+1.74` synergy)** · **3D Studio v6.2 + Native 3D Artistic Oracle + Offline Three.js r187 ESM · SigLIP Metal MPS VRM (`92%` / `100%` clear-gap) + Visual Backtracking (`AD 48 → 89`)** · **First-Class Projects + Deterministic L0/L1/L2 Memory + Document Attachments + Native macOS Local Voice Dictation + Strata `/v1/unload` + Windows `qwen4_xswap`** |
| **v0.5.0 (`v5.4 Eco-48GB MetalSwap, Qwen4 Selective-Think, 3D QA & Bilingual UI`)** | **48 GB Native M4 Pro `Mono-Inkling v5.4 Turbo (3L · 49K)`: `92.9 / 100` (S-Tier · 0 FAIL · `-99.1%` VRAM stalls)** · **48 GB `Qwen4-35B Q6 + Inkling Exclusive-Swap (≤20.2 GiB)`: `92.4 / 100` @ `78.0 tok/s` (`8 ms` TTFT · `88.5` Real-Work)** · **4-Angle 3D Geometry/Frustum QA + Bilingual ES/EN macOS/Web UI + Dynamic Swarm Capacity Snapshots** |
| **v0.3.2 (`v5.4 Default Triad, PHOTON-JEV & Agentic Studio`)** | **`v3.1-extreme`: `96.4 / 100` · `Real-Work v1`: `98.5 / 100` · Held-Out Long-Ctx/Patches: `6/6 (100%)` · Real Tool-Calling: `6/6 (100%, 0 err)`** · **`LocalHarnessKit` ACP (`OpenCode v2` / `Pi` / `OMP`) + Native `apexswarm-mcp` (`v0.3.2`)** · **Persistent `StudioBrowserLab` + 9-Tool Vision Review Agent + Live-Web Deep Research v2** |
| **v0.2.0 (`v6.2 Hydrogen Engine`) Multimodal, 3D/SDF/SVG & Code Swarm (`24.2 GB RAM`)** | **Hydrogen Challenge `6/6 = 100% PASS` (`0` console errs, `0.000` HUD overlap)** · **Plan-Injected `/v1/completions` (`469 tok/s`, `2×–2.7×` speedup)** · **Visual-First `2×2` Concept-to-3D (`Wave 0A→0B→1`), WebGL2 SDF Raymarching, 2.5D Sprite-Stacking, Verlet Continuum, `CIELAB` Neural-Bézier + IK SVG, Deep Research UI & `ComponentSwarm` (`284/284` tests)** |
| **v0.1.4 (`v5.1 Hybrid-Jev Unified`) full benchmark suite (`24.2 GB RAM`)** | **`v3.1-extreme`: 96.0/100 (`23/24` full pass, 5/6 pillars 100%)** · **LiveCodeBench: `37/40` (`92.5%`)** · **AIME 2025: `26/30` (`86.7%` single-pass)** · **MMLU-Pro STEM: `90/100` (`90.0%` @ `55.8 s`, `1.79×` faster)** · **Real Tool-Calling: `6/6` (`100%`, `0` schema errors)** |
| **v0.1.3 (v5 Hybrid-Jev Unified) LiveCodeBench record (`40/40`)** | **37/40 (92.5% ± 4.16%)** at `158.0 s/prob` (`+2.5 pts`, `1.27×` faster vs v4 Balanced `36/40 = 90.0%`), with **`24.2–24.7 GB` total RAM** (`Inkling-2-Mini` + unified `Qwen3.5-4B` Jev/Tier-0) and **`0.20–0.60 s`** everyday replies |
| **v0.1.2 (v4.1 engine) single-pass record (`v3.1-extreme`, 24/24)** | **96.75 / 100 (22/24 full pass)** in `74.9 min` using **Inkling-2-Mini NVFP4 + Vision on Splash 1.7.3** (default ≥32 GB) + **GSQ-RCO IQ3_S (11.43 GB)** for 16–24 GB Macs |
| Gain vs single-lane baseline (Splash 1.7.3) | **+44.75 points** (`52.00 → 96.75`), 4/6 pillars at 100%, 27% faster than v3 Balanced |
| v4 default-model shootout (`24/24` single pass) | **Inkling-2-Mini (96.75 · ~19.5 GB)** beats Hybrid Dual-Brain (`81.08 · ~40 GB`) by **+15.67 pts** and Clover (`64.82 · 23.0m`) by **+31.93 pts** |
| Four-turn agentic debugging | **9.26 s**, within a six-scenario suite with 6/6 passes and zero ApexSwarm JSON-schema errors |
| Distributable installers (`v0.6.0`) | macOS DMG (`installers/ApexSwarm-Control-Installer-0.6.0.dmg`) + Windows Installer (`installers/ApexSwarm-Windows-Installer-0.6.0.zip` / `ApexSwarm-Windows-Setup-0.6.0.exe`) + Python wheel (`installers/apexswarm-0.6.0-py3-none-any.whl`) |

## Release v0.6.0 — Imaginative IQ (`v5.7.5`), 3D Studio `v6.2`, Projects & Deterministic Memory, Document Attachments & Native Local Voice Dictation

`v0.6.0` unifies our **v5.5–v5.7.5 Imaginative IQ**, **3D Studio v6.2**, **Agentic Projects/Memory**, and **Multimodal Studio** upgrades across macOS Apple Silicon and Windows x64:
- **Imaginative IQ Phases 1–3 (`v5.7.2–v5.7.5`):**
  - **4-Layer Aesthetic Oracle & Empirical Public Taste Priors (`inkling_lab/aesthetic_oracle.py`, `assets/taste_priors/public_taste_priors.json`):** calibrated on `n=2,392` human preference pairs (`LitBench` + `WebDev-Arena`), powering both `web_fast_race.py` and `visual_taste_refiner.py` (Local Triad `v5.7.2` sweeps `v5.6` `5W-0T-0L`: `88.3` vs `39.9`, `+48.4 pts`).
  - **ApexForge v5.7 Domain-Aware Auto-Routing (`creative_evolve.py`, `apex_server.py`):** JEV-gated creative evolution with lateral-thinking operators for architecture, strategy, prose, and visual design (`9.3/10` Cloud, `9.2/10` 100% Local, `0` false triggers on fast turns).
  - **Multi-Family Mechanism Idea Crossover + Cheap Orthogonal Rescue + SimVerify v2 (`scripts/apex_swarm.py`, `scripts/apex_v4_arena.py`, `inkling_lab/sim_verify.py`):** complementary world-gain pairing (`HC5 7.62 -> 9.36`, `+1.74` synergy under strict monotonic gating), adversarial shifted-scale CVaR, and bounded orthogonal rescue (`Kimi K3` / `GLM-5.3-Flash-2`).
  - **SigLIP Metal MPS Visual Reward Model & Visual Backtracking (`inkling_lab/visual_reward_model.py`, `inkling_lab/visual_taste_refiner.py`):** `19.7 ms/img` local MPS composition scoring (`23/25 = 92%` overall / `20/20 = 100%` clear-gap) triggering automatic visual re-architecture (`H1` rescued `AD 48 -> 89`, `VGR 3/8 -> 8/8`).
- **3D Studio `v6.2` & Native 3D Artistic Oracle (`inkling_lab/apex_3d_studio.py`, `assets/webgl/three-r187/`):** 5-stage local-MLX-first & model-agnostic 3D synthesis with zero-copy shared-prefix design-school lanes, offline Three.js `r187` ESM (`PMREMGenerator` + `RoomEnvironment` IBL), Warm-Chromium 4-panel capture, 10-item binary 3D VGR checklist, and monotonic surgical `SEARCH/REPLACE` elevation.
- **Projects, Deterministic Memory (`L0/L1/L2`), Document Attachments & Native Local STT:** first-class Projects with zero-config invisible memory + anti-parrot bilingual ES-EN RRF, PDF/DOCX/image attachments across Web UI & SwiftUI, native macOS private voice dictation (`VoiceDictationManager.swift`), `v5.6` multi-round `SimVerifyLoop` / `IdeaSeed` / `PHOTON-JEV v2` / `Playbooks` / `Web Runtime Heal`, Metal 4 uint4 NAX MoE-Spec + DeltaNet rewind, Strata `/v1/unload` fallback in `metal_swap.py`, and Windows `qwen4_xswap` + PowerShell 5.1 BOM hardening.

### Prebuilt Installers (`v0.6.0`)

Prebuilt distributable installers are included under [`installers/`](installers/)
with checksums in [`installers/SHA256SUMS.txt`](installers/SHA256SUMS.txt):
- **macOS (Apple Silicon):** `installers/ApexSwarm-Control-Installer-0.6.0.dmg`
- **Windows (portable bundle / setup):** `installers/ApexSwarm-Windows-Installer-0.6.0.zip` / `installers/ApexSwarm-Windows-Setup-0.6.0.exe`
- **Python wheel:** `installers/apexswarm-0.6.0-py3-none-any.whl`

## Release v0.5.0 — Eco-48GB MetalSwap (`92.9 IQ` Native / `78 tok/s` Qwen4 XSwap), Selective-Thinking Hybrid, 4-Angle 3D QA & Bilingual macOS/Web Studio

`v0.5.0` delivers a major leap for **48 GB Apple Silicon Macs**, multi-model orchestration, 3D quality assurance, and bilingual UX:
- **Zero-Thrashing 48 GB Eco-VRAM (`inkling_lab/metal_swap.py`, `scripts/start_apexswarm_stack.sh`):** eliminates 48 GB co-residence OOMs and `claim_wait` stalls (`-99.1%`, down from `1,485 s` to `13.6 s`). Defaults `< 64 GB` Macs to **`Mono-Inkling v5.4 Turbo (3L · 49K · Eco48-Cascade · PHOTON-JEV 9 MB)`** achieving **`92.9 / 100` (S-Tier Frontier · 0 FAIL)** natively on Apple M4 Pro 48 GB with zero extra disk.
- **First-Class `Qwen4-35B-A3B` Primary & Cross-Family `Exclusive-Swap` (`APEX_ENGINE=qwen4` / `qwen4_xswap`):** pairs `Qwen4-35B-A3B` (`--ple-memory 2G`, only `20.2 GiB` active RAM, `8L @ 64K`) with **Selective-Thinking** (Direct on fast/auxiliary stages, bounded Thinking on Stage B/anchor) and on-demand `MetalSwapCoordinator` swaps (`POST /v1/memory/release`, `3.4 s` restore) to `Inkling-2-Mini NVFP4` Specialist — reaching **`92.4 / 100` (S-Tier) at `78.0 tok/s` (`8 ms` TTFT · `Eff=62.6`)** and **`88.5–90.0 / 100` on `Real-Work v1`** inside a `<= 20.2 GiB` peak RAM budget.
- **4-Angle 3D Geometry/Frustum QA, Bilingual ES/EN Studio & Dynamic Swarm Capacity:** adds 4-angle geometry/frustum verification + `2×2` mflux reference QA, full ES/EN localization (`AppLocalization.swift`) across `ApexSwarm Control.app` and `web_ui.html`, live worker capacity snapshots in `swarm_board.py`/`swarm_mcp_server.py`, and fixes parent-CWD shadowing when launching `inkling_lab.apex_server`.

### Prebuilt Installers (`v0.5.0`)

Prebuilt distributable installers are included under [`installers/`](installers/)
with checksums in [`installers/SHA256SUMS.txt`](installers/SHA256SUMS.txt):
- **macOS (Apple Silicon):** `installers/ApexSwarm-Control-Installer-0.5.0.dmg`
- **Windows (portable bundle / setup):** `installers/ApexSwarm-Windows-Installer-0.5.0.zip` / `installers/ApexSwarm-Windows-Setup-0.5.0.exe`
- **Python wheel:** `installers/apexswarm-0.5.0-py3-none-any.whl`

## Release v0.3.2 — v5.4 Default Triad, PHOTON-JEV, Agentic Studio (`LocalHarnessKit` ACP + `apexswarm-mcp`), Persistent `StudioBrowserLab` Review Agent & Frontier Deep Research v2

`v0.3.2` elevates ApexSwarm into a complete **Agentic Studio & Multi-Engine Orchestration Platform**:
- **Embedded Agentic Harness (`LocalHarnessKit` ACP) & Native MCP Server (`inkling_lab/mcp_server.py`):** embeds `OpenCode v2`, `Pi`, and `OMP` directly inside `ApexSwarm Control.app` via `ACPHarnessSession` and live `WorkspaceFileWatcher`, backed by a zero-dependency stdio MCP server (`apexswarm-mcp` v0.3.2) exposing `apex_synthesize_artifact`, `apex_visual_audit`, `apex_verify_code`, and `apex_generate_image` with strict HTML5/SVG artifact validation.
- **Persistent `StudioBrowserLab` & 9-Tool Vision Critic Review Agent (`studio_browser_lab.py`, `studio_review_agent.py`):** persistent headless Chromium inspection lab with `__APEX_DEBUG__` runtime telemetry hooks, 9-tool surgical DOM/JS repair + Vision Critic scoring, 3-layer speculative cascade repair, and 1-pass incremental slot editing for follow-up HTML modifications.
- **Frontier Deep Research v2, Semantic JEV Art Director & Visual Specialist Swarm (`research_pipeline.py`, `research_visuals.py`, `design_craft.py`):** live multi-source web grounding (Bing News, Google News, arXiv + full-article body extraction), 1-token JEV semantic intent arbiter (local & `/v1/decisions`), 12-archetype editorial Art Director, Lead Frontier Analyst + parallel Visual Specialist Swarm (bespoke SVG diagrams, SVG data charts, and local FLUX hero imagery), progressive SSE executive briefings, and `24K` HTML5 dossier completion guards.
- **Multi-Engine & Multimodal Hardening (`TensorFold EXL3` + Vision Routing):** native `tensorfold` (`dflash2-nvfp4-32k` EXL3 Metal) backend support, automatic multimodal `image_url` routing to Vision-capable fast lanes when paired with text-only primary reasoners (`DeepSeek`, `Muse`, `Clover`, `Codestral`, `Kimi`), bilingual 3D scene/diorama `web_app` routing, on-demand `.venv-flux` bootstrap, and **`317/317` Python unit/integration tests + `4/4` Swift `LocalHarnessKitTests` passing** (`58/58` SSOT files synchronized with `0` drift).

### Prebuilt Installers (`v0.3.2`)

Prebuilt distributable installers are included under [`installers/`](installers/)
with checksums in [`installers/SHA256SUMS.txt`](installers/SHA256SUMS.txt):
- **macOS (Apple Silicon):** `installers/ApexSwarm-Control-Installer-0.3.2.dmg`
- **Windows (portable bundle / setup):** `installers/ApexSwarm-Windows-Installer-0.3.2.zip` / `installers/ApexSwarm-Windows-Setup-0.3.2.exe`
- **Python wheel:** `installers/apexswarm-0.3.2-py3-none-any.whl`

## Release v0.2.0 — ApexSwarm v6.2 Hydrogen Engine (Visual-First 3D/WebGL2 SDF/2.5D/Verlet, CIELAB Neural-Bézier + IK SVG, Fast Plan-Injected Completions & Deep Research Studio)

`v0.2.0` introduces the **Hydrogen Engine (`v6.0–v6.2`)**:
- **Visual-First Multimodal Architecture (`Wave 0A → Wave 0B → Wave 1`):** synthesizes a 4-panel ensemble & main-pieces reference sheet via warm `Z-Image-Turbo-q8` (`~2.4 s`, freeing `14.4 GB` Metal RAM in `20 ms` via `POST /unload`) *before* the Vision Architect plans `SlotSpec` & `slot_briefs`, followed by an 8-lane asymmetric tournament combining native Plan-Injected `/v1/completions` (`469 tok/s` pure code) and shared-KV multimodal Vision lanes.
- **4 Web & Graphics Paradigms (`100%` generic, zero case-specific templates):** WebGL2 relativistic/volumetric SDF raymarching (`shader_sdf`), mathematical 3D PBR + PMREM IBL + screen-space bloom & glaze (`3d_scene`: `radialTerrain`, `displacedSphere`, `hemisphere`, `flaredRoof`, `curvedTube`), 2.5D normal-shaded sprite-stacking (`api.bakeStack` v2) + sub-stepped continuum Verlet physics (`api.verlet`), and editorial/data apps (`Editorial Monocle` / `Swiss Data`).
- **3-Paradigm Vector Synthesis (`svg_constructive.py`):** combines `CIELAB` + `RETR_CCOMP` hierarchical Cubic-Bézier vectorization (`vectorize_png_to_svg`, `100% <path>`, `0 <image>`), parametric Python-to-SVG with analytical 2-bone IK (`solve_ik_2bone`, `belt_or_chain_path`), and Vision-grounded XML under symmetric `Splash Vision` judging.
- **Deep Research Studio & Pure-Code `ComponentSwarm`:** one-click Deep Research toggle (`apex_mode="research"`) in both the native SwiftUI `ApexSwarm Control.app` and `web_ui.html`, plus AST-guarded parallel `ComponentSwarm` (`284 passed, 0 failed`).

## Release v0.1.4 — ApexSwarm v5.1 Hybrid-Jev Hardening, Modular Runtime & Full Validation

`v0.1.4` hardens the unified `v5.1 Hybrid-Jev` architecture (`24.2 GB` RAM on Apple Silicon, plus Windows/Linux NVIDIA CUDA via Strata-Inkling 0.1.71 + DFlash 2), refactors `inkling_lab/` into clean composable modules (`routing.py`, `tool_opt.py`, `tool_swarm.py`, `visual_judge.py`, `web_svg_pipeline.py`) with SSOT drift verification (`scripts/sync_and_verify.py`), unlocks truncation caps for full Three.js 3D PBR demos, and ships the interactive Architecture Guide (`ApexSwarm-Arquitectura.html`).

- **Engine Hardening (`v5.1`):**
  - **Code Headroom Escalation (`16K` uncapped) + Fast Transcriber (`fast_harvest`):** eliminates `HTTP 500: All solver responses were empty` when hard coding tasks exhaust `8K` thinking tokens, falling back directly to `Qwen3.5-4B` (`reasoning_effort=none`, ~344 tok/s) without redundant double-16K retries.
  - **Anytime Soft-Deadline (`APEX_SOFT_DEADLINE_S=540s`) + Heavy Stage-B Admission Semaphore + REPL+Stage-A Early-Stop:** prevents concurrent `28K + 2× REPL` escalations from thrashing Splash slots into ~99 s TTFT queues and harvests the best verified answer cleanly instead of timing out empty.
  - **Strict Tool-Calling & Low-Effort Guards:** keeps tool-calling Tier-0 turns (`tools` present) and non-trivial `reasoning_effort=none` coding turns on **Inkling** (`6/6 = 100%`, `0` schema errors) instead of degrading to compact `<=4B` models.
  - **Scratchpad Recovery Guard:** removes literal `\boxed{...}` placeholders from recovery prompts and rejects non-concrete placeholder outputs.
- **Complete Verified `v5.1` Scoreboard (`Apple M5 Max`, `24.2 GB` active RAM, `0` Jev fallbacks, `112/112` unit/integration tests passing):**

| Benchmark Suite | Baseline 1L | ApexSwarm v4 | **★ ApexSwarm v5.1 (`v0.1.4`)** | Highlight |
| --- | :---: | :---: | :---: | --- |
| **`v3.1-extreme` (`24/24`, 100 pts)** | `52.0 / 100` | `96.75` (`22/24`) | **`96.0 / 100` (`23/24` full pass)** | **5/6 pillars 100%** (Logic, Algo, Debug, SWE, Math) |
| **Real Multi-Turn Tool-Calling (`6/6`)** | `6/6` (`0` err) | `6/6` (`0` err) | **`6/6 (100.0%) · 0 schema err`** | `9.29 s/case`; `T3` `1.60×` faster than 1L |
| **LiveCodeBench (`40/40`: 20M + 20H)** | `31/40 (77.5%)` | `36/40 (90.0%)` | **🏆 `37/40 (92.5% ± 4.16%)`** | `+2.5 pts` record (`20/20` Med, `17/20` Hard) |
| **AIME 2025 (`30/30` single-pass)** | `23/30 (76.7%)` | `24/30 (80.0%)` | **🏆 `26/30 (86.7% ± 6.21%)`** | `+6.7 pts` vs v4 single-pass (`+10.0 pts` vs 1L) |
| **MMLU-Pro STEM (`100/100`)** | `87/100 (87.0%)` | `91/100 (91.0%)` | **`90/100 (90.0% ± 3.0%)`** | **`55.8 s/prob` (`1.79×` faster** than v4 `99.7 s`) |
| **A/B Daily + Engineering (`12` tasks)** | — | `95.95%` (`22.8m`) | **🏆 `12/12 (100.0%)` (`12.6m`)** | `1.80×` faster; daily `FAST_DIRECT` in `0.2–0.6 s` |

### Prebuilt Installers (`v0.1.4`)

Prebuilt distributable installers are included under [`installers/`](installers/)
with checksums in [`installers/SHA256SUMS.txt`](installers/SHA256SUMS.txt):
- **macOS (Apple Silicon):** `installers/ApexSwarm-Control-Installer-0.1.4.dmg`
- **Windows (portable bundle):** `installers/ApexSwarm-Windows-Installer-0.1.4.zip`
- **Python wheel:** `installers/apexswarm-0.1.4-py3-none-any.whl`

## Release v0.1.3 — Unified Hybrid-Jev System-1 Architecture

`v0.1.3` introduces a **single-process System-1 Jev 3-way Cascade Router**
(`inkling_lab/jev_router.py`) integrated directly into `inkling_lab/apex_server.py`
and `scripts/start_apexswarm_stack.sh`, replacing the legacy 40 GB `Clover` hybrid
stack with a compact **`24.7 GB` unified architecture** that fits 32 GB+ Macs:

- **One compact fast model (`Qwen3.5-4B-4bit + DFlash2`, ~4.6 GB on Kapitsa) does both jobs:**
  1. **System-1 Jev 3-way Router (`openai_1tok` mode, `max_tokens=1`, ~61 ms p50):** classifies every eligible turn into `FAST_DIRECT`, `HYBRID_CASCADE`, or `STRONG_DIRECT` with **20/20 (100%)** real-world 3-way accuracy, **0/24** under-routing on `v3.1-extreme`, and **0/65** under-routing on LiveCodeBench / AIME25 / MMLU-Pro preflight — zero extra RAM and zero external Python sidecar required (external SemIf `/score_shared` remains supported via `--jev-mode semif`).
  2. **Ultra-fast Tier-0 Worker (`540 tok/s`, `32 ms` TTFT, `reasoning_effort=none`):** handles `FAST_DIRECT` turns (chat, titles, JSON extraction, log summaries, tiny helpers) in **`0.20–0.60 s`** (41×–336× faster than over-escalated 12-lane turns), running Jev **before** English pivot so trivial non-English prompts never pay a translation round-trip.
- **Verified Live A/B/C Decision Benchmark (12 auto-graded tasks · 4 Daily + 4 Medium Engineering + 4 Frontier `v3.1-extreme`, Apple M5 Max):**

| Stack | Score (12 tasks) | Total Wall Time | Daily `fast_direct` | Medium (4) | Frontier (4) | Total RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control: `Inkling-2-Mini` only (`Splash`, heuristic) | 95.95% (`11/12`) | 22.8 min (`1,369 s`) | 52.9 s (`75%`) | 100% (`656 s`) | 100% (`592 s`) | ~20.2 GB |
| **★ Profile A Universal (`Inkling` + `Qwen3.5-4B` + Jev)** | **100.0% (`12/12`)** | **12.6 min (`759 s` · 1.80×)** | **1.3 s (`100%` · 41×)** | **100% (`424 s`)** | **100% (`252 s`)** | **~24.7 GB** *(unified)* |
| Profile B Power (`Inkling` + `Qwen3.6-35B-A3B` + Jev) | 100.0% (`12/12`) | 15.7 min (`945 s` · 1.45×) | 1.5 s (`100%` · 35×) | 100% (`595 s`) | 100% (`257 s`) | ~45.2 GB |

- **New Public LiveCodeBench Record (`40/40`, 20 Medium + 20 Hard):** **`37/40 (92.5% ± 4.16%)`** at **`158.0 s/prob`** mean (`+2.5 pts` and `1.27×` faster than `v4 Balanced` `36/40 = 90.0%` at `199.9 s/prob`), running at **`24.2 GB`** active RAM with `0` Jev fallbacks.
- **Optional Fast Profiles (`scripts/start_apexswarm_stack.sh`):** `APEX_ENGINE=hybrid` now defaults to unified `APEX_FAST_PROFILE=qwen35-4b` with `--jev-router-url self --jev-mode openai_1tok` (`APEX_FAST_PROFILE=qwen36-35b` and `clover` remain available as opt-in profiles; `APEX_JEV_ROUTER_URL=off` disables Jev).

### Prebuilt Installers (`v0.1.3`)

Prebuilt distributable installers are included under [`installers/`](installers/)
with checksums in [`installers/SHA256SUMS.txt`](installers/SHA256SUMS.txt):
- **macOS (Apple Silicon):** `installers/ApexSwarm-Control-Installer-0.1.3.dmg`
- **Windows (portable bundle):** `installers/ApexSwarm-Windows-Installer-0.1.3.zip`
- **Python wheel:** `installers/apexswarm-0.1.3-py3-none-any.whl`

## Release v0.1.2 — v4.1 Engine, Default Model & Compact GSQ-RCO Tier

Following the November 28, 2026 single-pass **ApexSwarm v4 · Balanced (8L)**
evaluations across all 24 `v3.1-extreme` tasks (Apple M5 Max 128 GB),
**`Inkling-2-Mini NVFP4 + Vision` on `Splash 1.7.3` (`APEX_ENGINE=splash`)**
is confirmed as the official default model and backend:

| Candidate (v4 · Balanced 8L · 24/24 single pass) | Role | Score | Full Pass | Wall Time | RAM / Vision | Pillars (L/A/B/S/M/T) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| **Inkling-2-Mini NVFP4 (`Splash 1.7.3`)** | **Default (`APEX_ENGINE=splash`)** | **96.75 / 100** | **22/24** | 74.9 min (`187.2 s`) | ~19.5 GB · Native Vision | **100 / 100 / 93 / 88 / 100 / 100%** |
| Hybrid Dual-Brain (`Clover + Inkling`) | Experimental (not default) | 81.08 / 100 *(v3: 84.95)* | 17/24 | 65.5 min (`163.8 s`) | ~40 GB (≥64 GB) · Vision | 100 / 83 / 78 / 69 / 100 / 57% |
| Clover-35B-A3B (`Kapitsa Multi-Canal`) | Optional Turbo (`APEX_ENGINE=clover`) | 64.82 / 100 *(1L: 38.15)* | 11/24 | 23.0 min (`57.5 s`) | ~20.4 GB · Text only | 48 / 79 / 75 / 24 / 67 / 93% |

**Why v4 jumped from 81.67 → 96.75 (-27% time):** `WaveBlackboard` shared prefix
with clean-room diversity lanes, `Diff-Probe` + symmetric referee on tied
candidates, test-suite auditing, parallel dual repair (surgical + clean-room),
strict OS `sandbox-exec` isolation, and per-lane usage reporting.

**What's new in v0.1.2 (ApexSwarm v4.1):**
- **Streaming Sample-First Early-Abort + `_speed_tier` STDIN ranking:** verifies public `Sample Input/Output` lanes in streaming (`FIRST_COMPLETED`), cancels slow stragglers at `>=2` passes, and ranks by runtime tier to avoid `O(N²)` TLE traps.
- **Zero-Anchoring TIR Self-Repair + Empty-Zero Sentinel + 1-Call `exec_arbiter`:** rescues single-lane Python crashes in 1 isolated turn, blocks premature Stage-A close on degenerate all-zero JSON, and breaks ties with executed Python verification.
- **`SpecVerify` Clean-Bypass for Hybrid (`Clover → Inkling`):** discards unverified fast drafts before Stage B so Inkling solves cleanly with zero contamination.
- **Automatic Death-Spiral Rescue (`B=3..6`) + `sandbox_scope()`:** detects `>=2` consecutive failing agent tool results and injects clean-context backtracking lanes, while killing lingering sandbox process groups via `SIGKILL` on cancel.
- **Compact 16–24 GB Tier upgraded to `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`:** `IQ3_S` (`11.43 GB`, −38.5% smaller than NVFP4) runs natively on Splash 1.7.3 + DFlash2 (`+8%` to `+28%` faster than NVFP4!) and passed **5/6 of the hardest `v3.1-extreme` tasks at 100%** (`21/25` in `29.5 min` vs NVFP4 `25/25` in `30.6 min`).

**Multi-lane Engine Shootout (`Inkling-2-Mini`, Apple M5 Max · 256 tok, minimal):**
- **Splash 1.7.3 + NVFP4 (default ≥32 GB):** `90.6` (1L) · `180.9` (4L) · **`271.7 tok/s` (8L)** · `258.6` (12L) · `293.4` (16L), TTFT `228–325 ms`
- **Splash 1.7.3 + GSQ-RCO `IQ3_S` (11.43 GB · 16–24 GB tier):** **`100.3`** (1L) · `186.9` (4L) · **`293.4 tok/s` (8L)** · **`331.6` (12L)** · **`347.0` (16L)**, TTFT `190–256 ms`
- **Strata 0.1.70 (Metal M5 Max, no drafter on legacy SQ-20 / GGUF):** `64.9` (1L) · `244.6` (8L) · `338.8` (16L)
- **oMLX 0.8.4 (Off):** `68.0` (1L) · `84.6` (4L) · `141.3 tok/s` (8L)
- **mlx-serve 26.11.4:** `68.9` (1L) · `68.8` (4L) · `68.8 tok/s` (8L) · `242.4` (16L)
- **TensorFold 1.3.6:** `28.6` (1L) · `42.2` (4L) · `50.4 tok/s` (8L)
- **Kapitsa Clover Multi-Canal (optional Turbo):** `278.9` (1L) · `422.6` (4L) · **`476.4–577.0 tok/s` (8L)**

## The three layers of a local AI stack

| Layer | Component | Role | Reported measurements |
| --- | --- | --- | --- |
| 3 · Reasoning | **ApexSwarm** | Three-tier router, Fast-4 → Deep-8 cascade, deterministic JSON/AST/`node --check` validation, `sandbox-exec`, blind CodeT tests, and visual review | 96.0–97.0/100 in the historical composite comparison, 23–69 s on selected hard tasks |
| 2 · Inference | **Splash 1.7.3 / MLX** | Metal inference, DFlash2 speculative decoding, native vision, NVFP4+MXFP8 kernels, and shared KV prefixes across 8–64 lanes | 488–525 tokens/s, 20.3 GB active RAM, speculative decoding up to 5.3× tokens per step |
| 1 · Weights | **Inkling-2-Mini** | Open multimodal base model with a vision projector, approximately 18.6 GB | 76.0/100 in the historical single-lane comparison, intended for Apple Silicon Macs with 24–32 GB or more |

## Wall-clock time

Total solution time measures how long the user waits for a verified, usable
answer. The Fast-4 → Deep-8 cascade adapts the reasoning budget to the task.
The presentation records the following complete executions.

| Executed task | Total wall-clock time | Engine / level | Verified result |
| --- | --- | --- | --- |
| Routine agent turn, read_file | 0.64 s | Tier 0 · Fast, 1 lane | Zero additional overhead, accurate bug explanation |
| Visual inspection of a screenshot | 1.60 s | Tier 0 · Splash vision, 1 lane | 232 ms TTFT, identifies the title, HUD, and planets |
| Four-turn agent cycle, read → debug → pytest | 9.26 s | Adaptive, 6 → 1 → 4 lanes | intervals.py repaired, pytest passes |
| Olympiad algorithm, A1 Min-Cost Max-Flow | 23.4 s | Tier 2 · Splash cascade | 5.0/5.0, previously 263.7 s in v1 |
| Pelican Riding a Bicycle SVG | 25 s / 76 s / 238 s | Fast → Balanced → Ultra | Progression from floating feet to connected anatomy and a complete frame |
| Eight balls in a rotating hexagon | 76.0 s | Tier 2 · Web app, 40-frame gate | 14.6 KB HTML5, zero runtime errors |
| Space Tetris with planets and a galaxy | 113.3 s | Tier 2 · Web app and judge | 15.0 KB HTML5, zero console errors, 1.3 s TTFT |
| Tearable Verlet cloth, CLOTH STUDIO | 139.3 s | Deep · Design-Craft | 11.7 KB HTML5, browser-verified, breeze 0.35, zero errors |
| Keplerian solar system with eight-planet inspector | 271.9 s | Deep · Design-Craft | 19.9 KB HTML5, Earth with continents, browser-verified, zero errors |

## Live visual and interactive demos

The presentation includes locally generated versions of **Pelican Riding a
Bicycle**, a **Keplerian Solar System**, **tearable Verlet cloth**, **bouncing
balls in a rotating hexagon**, and **Space Tetris**. The displayed artifacts
were generated in one shot at each selected level, with zero manual code edits.

### Pelican Riding a Bicycle

The same prompt and model weights are used at all three levels.

| Level | Time | Visible result |
| --- | --- | --- |
| Fast · 1 lane | 24.7 s | Floating feet, a compressed neck, and a bicycle frame missing its top tube |
| Balanced · planning + 3 lanes + vision | 76.4 s | Legs connected to both pedals, a complete red frame, a shadow, and seagulls |
| Ultra · `xhigh`, 4 planning lanes and monotonic refinement | 237.5 s | An upright neck, a solid bill pouch, a feathered wing reaching the handlebar, and a complete double-triangle frame |

Scaling the inference-time reasoning budget through PlanSearch, parallel lanes,
and the Splash visual judge changes the geometric and aesthetic quality while
keeping the approximately 18 GB model weights fixed.

### Solar system, cloth, and rotating hexagon

| Demo | Fast, 1 lane | Balanced | Deep |
| --- | --- | --- | --- |
| Keplerian solar system | 181.4 s · truncated | 197.6 s · truncated | 271.9 s |
| Tearable Verlet cloth | 175.4 s | 147.8 s | 139.3 s |
| Rotating hexagon | 138.4 s | 76.0 s | 151.3 s |

- **Solar system** includes an inspector for eight planets. Use the mouse wheel
  to zoom, drag to pan, and click a planet to inspect it. The Deep artifact adds
  a detailed Earth and Saturn's rings. The lower-budget artifacts truncated
  before the closing HTML tag.
- **Verlet cloth** supports dragging with the left mouse button and cutting
  through Cut Mode or the right mouse button. Deep mode produces the tonal,
  minimalist CLOTH STUDIO interface and a stable breeze with Verlet constraints.
- **Rotating hexagon** contains eight balls, gravity, angular impulses, and live
  sliders. The Balanced version runs its physics at 120 Hz. All three displayed
  versions passed the 40-frame runtime gate.

### Space Tetris

A self-contained HTML5 game with orbiting planets, a rotating galaxy, arrow-key
controls, and the space bar. Total generation time was **113.3 s**, compared
with **193.2 s** on MLX, a reported **1.71× speedup**, with zero console errors.

The Spanish prompt went through an automatic English pivot, taking about 1.3 s,
followed by three parallel drafts, `node --check`, a symmetric judge, and a final
interface entirely in Spanish.

### Native vision

Splash 1.7.3 inspected a real Space Tetris screenshot in **1.60 s**, with a
**232 ms time to first token**, **115.2 tokens/s**, 672 image tokens, and
20.3 GB RAM. The presentation records the following response, translated here
from Spanish.

> It is a Tetris-style game titled “TETRIS ESTELAR,” with panels for the score,
> level, lines, next piece, and controls. The background shows a starry space
> scene with stars, orbits, a violet planet at the top, and small ringed planets.

In **ApexSwarm Control.app**, Visual Review captures the live WKWebView and
sends the image back alongside the HTML so that the swarm can detect and repair
visual errors using the same model.

## v3.1-extreme benchmarks

The presentation compares 27 profiles across a 24-task internal suite, using
total solution time, decode throughput, and a 0–100 suite score labeled “IQ.”

### Historical composite comparison

ApexSwarm v1 completed all 24 tasks in a single pass, scoring **88.2/100** in
**122.5 min**. After the cascade and sandbox/patch improvements, the seven
non-perfect tasks, **A1, A2, L4, M3, S1, T1, and T4**, were re-evaluated. Combining
those results with the original run produces the reported **97.0/100 MLX** and
**96.0/100 Splash** composite scores. The MLX composite total is an estimate of
approximately 103 minutes.

| Task | Max points | v1, MLX | Cascade, MLX 64 lanes | Cascade, Splash 8 lanes | MLX / Splash time ratio |
| --- | --- | --- | --- | --- | --- |
| A1 · Min-Cost Max-Flow | 5 | 4.00 (263.7 s) | 5.00 (146.9 s) | 5.00 (23.4 s) | 6.28× |
| A2 · Periodic Lights Teleports | 5 | 1.00 (256.9 s) | 5.00 (138.8 s) | 5.00 (52.7 s) | 2.63× |
| L4 · Formal Systems Extreme | 4 | 3.20 (301.2 s) | 4.00 (195.9 s) | 4.00 (56.4 s) | 3.47× |
| M3 · 3D Geom Ray/Skew Seg | 4 | 3.00 (461.3 s) | 4.00 (245.3 s) | 3.00 (42.3 s) | 5.80× |
| S1 · Mini-SQL HAVING | 4 | 0.00 (568.8 s) | 2.00 (286.5 s) | 2.00 (163.9 s) | 1.75× |
| T1 · MVCC TX 5-Bugs Patch | 4 | 3.00 (117.0 s) | 3.00 (156.3 s) | 3.00 (64.1 s) | 2.44× |
| Total, six hardest tasks | 26 | 14.20 (32.8 min) | 23.00 (19.5 min) | 22.00 (6.7 min) | 2.90× vs MLX, 4.89× vs v1 |

### Complete single-pass depth-scaling runs

The presentation also contains a separate depth-scaling evaluation in which
every arm completed all **24/24 tasks** on Splash 1.7.3 with the same hardware.
The single-lane arm uses temperature 0.6 and a 16K-token limit.

| Profile | Score / 100 | Full-pass tasks | Total time | Mean task time | Completion tokens |
| --- | --- | --- | --- | --- | --- |
| Inkling-2-Mini, 1 lane | 52.00 | 13/24 | 70.75 min | 176.88 s | 268,796 |
| Balanced, 8 lanes | 81.67 | 19/24 | 102.78 min | 256.96 s | 1,082,072 |
| Deep, 12 lanes | 84.75 | 19/24 | 106.16 min | 265.41 s | 1,246,606 |
| Ultra, 20 lanes | 88.75 | 20/24 | 125.41 min | 313.53 s | 1,624,800 |

<details>
<summary>Global ranking of all 27 profiles</summary>

The cascade rows reproduce the historical composite results described above.
Parenthesized throughput and efficiency figures show the corresponding
single-lane measurements.

| Rank | Model / profile | Mode | IQ / 100 | Total time | Decode tokens/s | Efficiency index | Classification |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ★1 | ApexSwarm Cascade · MLX 0.32.5 (64L + DFlash2) | Compound 64L | 97.0 | 103.1 min | 352.2 (80.0 single-lane) | 88.3 (66.1 single-lane) | S-Tier · Ultrafast |
| ★2 | ApexSwarm Cascade · Splash 1.7.3 (8L NVFP4 + Vision) | Compound 8L | 96.0 | 35.5 min | 488.0 (161.0 single-lane) | 92.2 (75.8 single-lane) | S-Tier · Ultrafast |
| v1 | ApexSwarm v1 · MLX 0.32.5 (complete single-pass 24/24 run) | Compound v1 | 88.2 | 122.5 min | 352.2 (80.0 single-lane) | 80.3 (60.1 single-lane) | S-Tier · Ultrafast |
| 1 | Inkling-2-Mini SQ-20 (Strata 0.2.19) | Direct, 1 lane | 88.0 | 39.9 min | 62.9 | 56.7 | S-Tier · Medium (30–69) |
| 2 | Inkling-2-Mini SQ-20 (Strata 0.2.21) | Direct, 1 lane | 81.5 | 53.6 min | 56.0 | 51.1 | A-Tier · Medium (30–69) |
| 3 | Inkling-2-Mini UD-Q8_K_XL DFlash2 (Splash 1.7.2) | Direct, 1 lane | 80.7 | 23.2 min | 92.1 | 56.8 | A-Tier · Fast (70–149) |
| 4 | Inkling-2-Mini Lab-MLX (Tiered-Hadamard + DSpark-Top256) | Direct, 1 lane | 79.5 | 35.0 min | 72.4 | 53.0 | A-Tier · Fast (70–149) |
| 5 | Inkling-2-Mini NVFP4+MXFP8 DFlash2 (Splash 1.7.2) | Direct, 1 lane | 76.0 | 18.2 min | 112.0 | 55.7 | A-Tier · Fast (70–149) |
| 6 | Qwen3.8 Flash Next 4bpw MTP (Kapitsa 0.2.39) | Direct, 1 lane | 75.0 | 30.8 min | 61.1 | 48.0 | A-Tier · Medium (30–69) |
| 7 | Inkling-2-Mini Lab-MLX v2 (MXFP8-Coda + k8v4-Hadamard + DSpark) | Direct, 1 lane | 74.2 | 33.1 min | 73.6 | 49.6 | A-Tier · Fast (70–149) |
| 8 | Inkling-2-Mini Lab-MLX Pro (16GB Tiered-Hadamard + DSpark) | Direct, 1 lane | 73.7 | 35.5 min | 73.3 | 49.2 | B-Tier · Fast (70–149) |
| 9 | Qwen3.8 Flash Next GGUF IQ3_S DFlash2 (Strata 0.1.59) | Direct, 1 lane | 71.7 | 10.2 min | 106.8 | 52.0 | B-Tier · Fast (70–149) |
| 10 | Qwen3.8 Flash Next EXL3 4bpw MTP (Sushi) | Direct, 1 lane | 71.4 | 12.8 min | 105.1 | 51.7 | B-Tier · Fast (70–149) |
| 11 | Qwen3.8 Flash Next STQ 2.75bpw MTP (Sushi) | Direct, 1 lane | 70.2 | 15.9 min | 93.1 | 49.5 | B-Tier · Fast (70–149) |
| 12 | Qwen3.8 27B Q4/G64 DFlash2 (TensorFold 1.2.8) | Direct, 1 lane | 69.6 | 20.1 min | 124.2 | 52.1 | B-Tier · Fast (70–149) |
| 13 | GLM-5.3-Flash EXL3 2.4bpw DFlash2 (Sushi) | Direct, 1 lane | 69.0 | 55.3 min | 27.3 | 35.8 | B-Tier · Slow (<30) |
| 14 | DeepSeek V4.1 Flash STQ 1.75bpw (Sushi) | Direct, 1 lane | 68.0 | 36.0 min | 49.5 | 41.4 | B-Tier · Medium (30–69) |
| 15 | Qwen3.8 Flash Next T6 EXL3 5bit DFlash2 (Ijah 0.2.1) | Direct, 1 lane | 67.4 | 13.2 min | 127.0 | 50.7 | B-Tier · Fast (70–149) |
| 16 | GLM-5.3-Flash EXL3 3.05bpw SSD (mlx-serve 26.10.3) | Direct, 1 lane | 64.3 | 51.5 min | 22.2 | 31.3 | B-Tier · Slow (<30) |
| 17 | Inkling-2-Mini UD-Q4_K_M DFlash2 (Splash 1.7.2) | Direct, 1 lane | 61.0 | 24.6 min | 108.6 | 44.4 | B-Tier · Fast (70–149) |
| 18 | Hy4-flash 4bit (Kapitsa 0.2.39) | Direct, 1 lane | 60.8 | 52.5 min | 31.1 | 32.7 | B-Tier · Medium (30–69) |
| 19 | GLM-5.3-Flash EXL3 2.4bpw DFlash2 (mlx-serve 26.11.1) | Direct, 1 lane | 58.4 | 29.8 min | 35.4 | 32.6 | B-Tier · Medium (30–69) |
| 20 | DaisyRose 27B MLX4 DFlash2 (Kapitsa 0.2.39) | Direct, 1 lane | 57.2 | 28.6 min | 90.6 | 40.1 | C-Tier · Fast (70–149) |
| 21 | Qwen3.6 35B-A3B Heretic MLX 4bit (MLX-LM) | Direct, 1 lane | 42.2 | 28.3 min | 78.7 | 28.7 | C-Tier · Fast (70–149) |
| 22 | Clover-35B-A3B Turbo DFlash2 (Kapitsa) | Direct, 1 lane | 40.2 | 8.5 min | 263.7 | 34.8 | C-Tier · Turbo (150–299) |
| 23 | Qwen3.8 40B Heretic MLX 6bit MTP (Kapitsa 0.2.39) | Direct, 1 lane | 37.2 | 63.8 min | 31.7 | 20.1 | D-Tier · Medium (30–69) |
| 24 | DeepSeek V4 Pro Qwen3.5 9B Heretic 4bit DFlash (Kapitsa 0.2.39) | Direct, 1 lane | 11.7 | 10.4 min | 257.3 | 10.1 | D-Tier · Turbo (150–299) |

</details>

<details>
<summary>Results across the six benchmark pillars</summary>

| Rank | Model / profile | IQ | Logic | Algorithms | Debugging | SWE | Math / geometry | Agentic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ★1 | ApexSwarm Cascade · MLX 0.32.5 (64L + DFlash2) | 97.0 | 100% | 100% | 100% | 88% | 100% | 93% |
| ★2 | ApexSwarm Cascade · Splash 1.7.3 (8L NVFP4 + Vision) | 96.0 | 100% | 100% | 100% | 88% | 92% | 93% |
| v1 | ApexSwarm v1 · MLX 0.32.5 (complete single-pass 24/24 run) | 88.2 | 95% | 79% | 100% | 75% | 92% | 93% |
| 1 | Inkling-2-Mini SQ-20 (Strata 0.2.19) | 88.0 | 75% | 83% | 100% | 100% | 67% | 100% |
| 2 | Inkling-2-Mini SQ-20 (Strata 0.2.21) | 81.5 | 76% | 100% | 93% | 88% | 39% | 71% |
| 3 | Inkling-2-Mini UD-Q8_K_XL DFlash2 (Splash 1.7.2) | 80.7 | 72% | 79% | 83% | 90% | 56% | 100% |
| 4 | Inkling-2-Mini Lab-MLX (Tiered-Hadamard + DSpark-Top256) | 79.5 | 77% | 66% | 89% | 90% | 58% | 100% |
| 5 | Inkling-2-Mini NVFP4+MXFP8 DFlash2 (Splash 1.7.2) | 76.0 | 74% | 70% | 100% | 68% | 39% | 100% |
| 6 | Qwen3.8 Flash Next 4bpw MTP (Kapitsa 0.2.39) | 75.0 | 75% | 79% | 89% | 75% | 50% | 71% |
| 7 | Inkling-2-Mini Lab-MLX v2 (MXFP8-Coda + k8v4-Hadamard + DSpark) | 74.2 | 58% | 75% | 94% | 72% | 36% | 100% |
| 8 | Inkling-2-Mini Lab-MLX Pro (16GB Tiered-Hadamard + DSpark) | 73.7 | 75% | 50% | 89% | 84% | 78% | 79% |
| 9 | Qwen3.8 Flash Next GGUF IQ3_S DFlash2 (Strata 0.1.59) | 71.7 | 54% | 74% | 89% | 75% | 36% | 93% |
| 10 | Qwen3.8 Flash Next EXL3 4bpw MTP (Sushi) | 71.4 | 52% | 79% | 89% | 75% | 17% | 100% |
| 11 | Qwen3.8 Flash Next STQ 2.75bpw MTP (Sushi) | 70.2 | 40% | 66% | 83% | 75% | 58% | 100% |
| 12 | Qwen3.8 27B Q4/G64 DFlash2 (TensorFold 1.2.8) | 69.6 | 54% | 79% | 89% | 81% | 25% | 71% |
| 13 | GLM-5.3-Flash EXL3 2.4bpw DFlash2 (Sushi) | 69.0 | 28% | 85% | 100% | 32% | 58% | 100% |
| 14 | DeepSeek V4.1 Flash STQ 1.75bpw (Sushi) | 68.0 | 50% | 62% | 89% | 75% | 58% | 71% |
| 15 | Qwen3.8 Flash Next T6 EXL3 5bit DFlash2 (Ijah 0.2.1) | 67.4 | 58% | 79% | 89% | 51% | 17% | 93% |
| 16 | GLM-5.3-Flash EXL3 3.05bpw SSD (mlx-serve 26.10.3) | 64.3 | 52% | 49% | 83% | 40% | 81% | 93% |
| 17 | Inkling-2-Mini UD-Q4_K_M DFlash2 (Splash 1.7.2) | 61.0 | 50% | 62% | 89% | 50% | 0% | 100% |
| 18 | Hy4-flash 4bit (Kapitsa 0.2.39) | 60.8 | 50% | 70% | 89% | 56% | 42% | 43% |
| 19 | GLM-5.3-Flash EXL3 2.4bpw DFlash2 (mlx-serve 26.11.1) | 58.4 | 52% | 75% | 72% | 44% | 67% | 29% |
| 20 | DaisyRose 27B MLX4 DFlash2 (Kapitsa 0.2.39) | 57.2 | 25% | 62% | 89% | 70% | 33% | 50% |
| 21 | Qwen3.6 35B-A3B Heretic MLX 4bit (MLX-LM) | 42.2 | 11% | 42% | 83% | 46% | 8% | 50% |
| 22 | Clover-35B-A3B Turbo DFlash2 (Kapitsa) | 40.2 | 8% | 58% | 67% | 12% | 8% | 71% |
| 23 | Qwen3.8 40B Heretic MLX 6bit MTP (Kapitsa 0.2.39) | 37.2 | 32% | 21% | 28% | 25% | 33% | 100% |
| 24 | DeepSeek V4 Pro Qwen3.5 9B Heretic 4bit DFlash (Kapitsa 0.2.39) | 11.7 | 0% | 0% | 37% | 6% | 0% | 29% |

</details>

## Public benchmarks

The presentation reports a paired local A/B evaluation of **170 problems**,
comparing direct Inkling-2-Mini NVFP4 on Splash 1.7.3 with **ApexSwarm Balanced**.
Grading uses actual Python test execution in the sandbox, exact AIME integer
matching from 0 to 999, and strict A–J multiple-choice matching for MMLU-Pro.

Both arms receive the same official prompts, with zero benchmark-specific
rules. The single-lane baseline uses the model's recommended temperature of
**0.6** and a **16K-token ceiling** to avoid greedy decoding loops.

| Benchmark | Direct, 1 lane | ApexSwarm Balanced | Gain | Mean time, direct / ApexSwarm | Paired fixes / regressions |
| --- | --- | --- | --- | --- | --- |
| LiveCodeBench, 20 Medium + 20 Hard | 31/40 (77.5%) | 36/40 (90.0%) | +12.5 points | 96.1 s / 199.9 s | 6 / 1 |
| AIME 2025, all 30 problems | 23/30 (76.7%) | 24/30 (80.0%) | +3.3 points | 143.3 s / 222.3 s | 1 / 0 |
| MMLU-Pro STEM, five subjects | 87/100 (87.0%) | 91/100 (91.0%) | +4.0 points | 52.5 s / 99.7 s | 5 / 1 |
| Aggregate | 141/170 (82.9%) | 151/170 (88.8%) | +5.9 points | — | 12 / 2 |

| Category | Direct, 1 lane | ApexSwarm Balanced |
| --- | --- | --- |
| LiveCodeBench · Medium | 16/20 (80.0%) | 20/20 (100.0%) |
| LiveCodeBench · Hard | 15/20 (75.0%) | 16/20 (80.0%) |
| MMLU-Pro · Math | 19/20 (95.0%) | 19/20 (95.0%) |
| MMLU-Pro · Physics | 20/20 (100.0%) | 20/20 (100.0%) |
| MMLU-Pro · Chemistry | 17/20 (85.0%) | 18/20 (90.0%) |
| MMLU-Pro · Computer Science | 16/20 (80.0%) | 18/20 (90.0%) |
| MMLU-Pro · Engineering | 15/20 (75.0%) | 16/20 (80.0%) |

### Mini-REPL and adaptive 28K escalation

The presentation's **AIME 2025 v2.1 result of 27/30, or 90.0%**, combines the
complete **24/30 baseline run** with incremental validation on the six prior
failures and control problem `aime25_6`.

When the two fast Stage A lanes exhaust their reasoning budget, a 28K-token deep
lane races against two multi-turn Python sessions using `run_python` in
`apex_sandbox`. Matching results from both REPL sessions trigger immediate
completion. This recovered **3/6** earlier failures, `aime25_12`, `aime25_19`, and
`aime25_27`, using **14–32% fewer tokens**. The control completed in Stage A in
**57.8 s**, compared with **251.5 s**, a **4.35× speedup** with **69% fewer tokens**.
The control retained its correct result.

### Thermal optimization and adaptive cascade v2

A paired validation recorded **13/13 passes**, preserving quality while enabling
Stage A early exit, cancellation of lagging lanes, a `stdin/stdout` fast path,
and Quiet / Eco Mode with four lanes. The presentation reports GPU-compute
reductions of **70.0% on AIME 2025** with a **5.3× speedup**, **79.5% on MMLU-Pro
STEM** with a **7.2× speedup**, and **71.8% on LiveCodeBench stdin tasks**, where
time fell from **485.6 s to 104.9 s**.

<details>
<summary>Published model reference figures reproduced in the presentation</summary>

The presentation compares its local results with figures reported in model and
system cards and public leaderboards.

| Model / system | Environment | AIME 2025 | LiveCodeBench | MMLU-Pro |
| --- | --- | --- | --- | --- |
| ApexSwarm Balanced, Inkling-2-Mini 5B active / 26B total | Local Mac, approximately 20 GB | 80.0%, 90.0%† with Python | 90.0%* | 91.0%* |
| Inkling-2-Mini direct, 1 lane | Local Mac, approximately 20 GB | 76.7% | 77.5%* | 87.0%* |
| DeepSeek-V4.1-Flash, 748B MoE / 16B active | Datacenter, approximately 400 GB+ | 98.3%, Max | — | 74.1%, base |
| Qwen3.8-Flash-Next, 125B MoE / 6B active | Mac with 96–128 GB / cloud | 83.3–98.7% | 91.9%, v6 | 73.2%, base |
| Qwen3.8-27B, dense | Mac with at least 32 GB / 24 GB GPU | 95.8%, `xhigh` | 90.3%, v6 | 77.6–84.3% |
| Claude Sonnet 4.5 / 4.6 | Cloud API | 87.0%, 100% with Python | Approximately 62.0% | 88.0% |
| Claude Haiku 4.5 | Cloud API | 80.7%, 96.3% with Python | Approximately 35.0% | 78.7%, thinking |

\* Local LiveCodeBench results use a stratified **40-problem sample, 20 Medium
and 20 Hard**. Local MMLU-Pro results use **100 STEM Hard questions across five
subjects**. The published leaderboard figures cover their respective full
evaluation windows. AIME uses all **30 official problems**.

† The 90.0% AIME figure is the incremental v2.1 result described above.

The presentation also cites the Thinking Machines Lab model card for the base
Inkling-2-Mini model, with **79.2% SWE-bench Verified**, **84.5% / 49.3% ARC-AGI
v1/v2**, and **74.9% MMMU-Pro**.

</details>

## Real multi-turn tool use

Six agent scenarios run against a temporary workspace on disk, using up to four
autonomous turns and the tools `read_file`, `search_grep`, `write_file`,
`run_tests`, and `patch_config`.

| Scenario | Direct Splash, 1 lane | ApexSwarm | Turns, direct / ApexSwarm | Schema errors, direct / ApexSwarm |
| --- | --- | --- | --- | --- |
| Routine read_file turn, Tier 0 | 0.81 s · PASS | 0.64 s · PASS | 1 / 1 | 0 / 0 |
| Strict typed JSON schema, patch_config | 1.42 s · PASS | 3.11 s · PASS | 1 / 1 | 0 / 0 |
| Implement lru.py and sandbox tests | 14.40 s · PASS | 18.89 s · PASS | 4 / 4 | 0 / 0 |
| Repair a real traceback and pass test_intervals.py | 6.46 s · PASS | 9.26 s · PASS | 4 / 4 | 0 / 0 |
| Write HTML5/JS with node --check | 38.91 s · PASS | 66.88 s · PASS | 3 / 3 | 1 / 0 |
| Disambiguate tools, search_grep | 0.82 s · PASS | 2.17 s · PASS | 1 / 1 | 0 / 0 |

Both arms passed **6/6 scenarios**. Direct Splash took **62.82 s** in total,
averaging **10.47 s** per scenario, with one schema error. ApexSwarm took
**100.95 s**, averaging **16.82 s**, with zero schema errors. Its four-turn
traceback repair completed in **9.26 s**, and its routine read turn in **0.64 s**.

## Install the proxy

Requires Python 3.12 or later and a local OpenAI-compatible inference server.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m inkling_lab.apex_server \
  --backend-url http://127.0.0.1:18888 \
  --backend-model thinkingmachines/Inkling-2-Mini \
  --backend-engine auto
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`.
The proxy can also be started with the `apexswarm` command.

The web interface is served at `http://127.0.0.1:18940/` and the API at
`http://127.0.0.1:18940/v1`. The proxy publishes three virtual models.

| Model | Role |
| --- | --- |
| `apex-swarm-auto` | Adaptive main model. Tier 0 for routine reads, Tier 1 with 4–6 tool lanes for writes/errors, and Tier 2 for design and algorithms |
| `apex-swarm-fast` | `smol` / `title` role. Direct single-lane passthrough for titles, compaction, and summaries, reported at 161–222 tokens/s |
| `apex-swarm-max` | `plan` / `slow` role. Full swarm depth for architecture, critical refactors, and complex debugging |

## Apple Silicon

The bootstrap downloads Splash and model files to Application Support, choosing
a profile from the available memory. It needs Internet access and disk space
for the selected models. macOS requirements follow the downloaded Splash version.

```sh
zsh scripts/bootstrap_apexswarm.sh --check
zsh scripts/bootstrap_apexswarm.sh --install
zsh scripts/start_apexswarm_stack.sh
```

Building the native app requires Apple's developer tools.

```sh
bash macos/ApexSwarmControlApp/build_app.sh
```

The app is written to `output/apps/ApexSwarm Control.app`.
`scripts/build_installer_dmg.sh` builds the DMG installer.

Install the experimental MLX backend with `python -m pip install -e ".[mlx]"`.
`APEX_ENGINE=hybrid` selects the Splash/Clover stack when both runtimes and their
models are available. The proxy also accepts `--fast-backend-url` and
`--fast-backend-model` for the fast drafting backend.

### Lightweight macOS distribution

The presentation reports a **2.6 MB DMG** containing the SwiftUI app and a
**192 KB embedded ApexRuntime**. The app includes chat, a WKWebView studio,
visual review, unified telemetry, and a first-run setup assistant with progress
reporting and resumable downloads.

On the destination Mac, the assistant downloads the open components from their
official repositories, with SHA256 verification for the runtime archive.

| Component | Download / profile |
| --- | --- |
| Splash 1.7.3 | Approximately 103 MB, bundled Python 3.13, Metal, and vision |
| Mac with at least 32 GB RAM | Inkling-2-Mini NVFP4 + vision, approximately 18.6 GB, 8 lanes |
| Mac with 24 GB RAM | `UD-IQ3_XXS` + vision, approximately 13 GB, Eco Mode, 4 lanes |
| Mac with 16 GB RAM | `UD-Q2_K_XL` + vision, approximately 11 GB, Eco Mode, 2 lanes |
| DFlash2 speculative drafter | Approximately 944 MB from `incoai/Inkling-2-Mini-DFlash2`, on Macs with at least 32 GB |
| Proxy dependencies | Approximately 15 MB for `fastapi`, `uvicorn`, and `aiohttp` |

## Windows

The PowerShell installer downloads Strata-Inkling and the models and prepares
the web interface as a desktop application.

```powershell
powershell -ExecutionPolicy Bypass -File .\windows\install_apexswarm_windows.ps1
```

The `-WithClover` and `-WithDFlash2` switches enable additional components.
The Inno Setup installer source is in `windows/ApexSwarm.iss`.

## Coding clients and SDKs

The OpenAI-compatible endpoint supports SSE streaming, live progress in
`reasoning_content`, tool calls, and text/image inputs. With the proxy running
and the corresponding client installed, the launchers configure its connection.

```sh
zsh scripts/launch_opencode_apexswarm.sh
zsh scripts/launch_pi_apexswarm.sh
zsh scripts/launch_omp_apexswarm.sh
```

`NEXTLM_APEX_URL` sets the proxy URL for these launchers. They are also available
from **ApexSwarm Control → Integrations**.

### Oh My Pi

The launcher registers all three virtual models automatically. The equivalent
manual role mapping is shown below.

```sh
omp --model apex/apex-swarm-auto \
    --smol apex/apex-swarm-fast \
    --plan apex/apex-swarm-max \
    --slow apex/apex-swarm-max
```

### OpenCode 2

Use `scripts/launch_opencode_apexswarm.sh` or configure the compatible provider
in `opencode.json`.

```json
{
  "model": "apex/apex-swarm-auto",
  "agents": { "title": { "model": "apex/apex-swarm-fast" } },
  "providers": {
    "apex": {
      "name": "ApexSwarm (Inkling-2-Mini)",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:18940/v1",
        "apiKey": "local-apex-swarm",
        "timeout": false
      },
      "models": {
        "apex-swarm-auto": {
          "modelID": "apex-swarm-auto",
          "capabilities": {
            "tools": true,
            "input": ["text", "image"],
            "output": ["text"]
          },
          "compatibility": { "reasoningField": "reasoning_content" }
        }
      }
    }
  }
}
```

### Pi Coding Agent

`scripts/launch_pi_apexswarm.sh` registers the provider in the client's
`models.json` configuration with `baseUrl` set to
`http://127.0.0.1:18940/v1`, `api` set to `openai-completions`, all three virtual
models, and text/image input support.

### Aider, Cursor, Cline, Python, JavaScript, and cURL

Point an OpenAI-compatible client at the local endpoint.

```sh
export OPENAI_BASE_URL="http://127.0.0.1:18940/v1"
export OPENAI_API_KEY="local-apex-swarm"

aider --model openai/apex-swarm-auto --weak-model openai/apex-swarm-fast
```

With the Python `openai` SDK installed, a request can be made as follows.

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:18940/v1",
    api_key="local-apex-swarm",
)
response = client.chat.completions.create(
    model="apex-swarm-auto",
    messages=[{"role": "user", "content": "Your task here"}],
)
print(response.choices[0].message.content)
```

## Tests

The proxy and SwarmForge tests use simulated inference backends. SwarmForge's
visual tests run Chromium through Playwright.

```sh
python -m pip install -e ".[dev,visual]"
python -m playwright install chromium
python -m pytest tests/test_windows_port.py tests/test_swarm_forge_engine.py
```

The complete suite includes MLX components and requires Apple Silicon and the
`mlx` extra. Harness tests start local HTTP servers.

```sh
python -m pip install -e ".[dev,mlx,visual]"
python -m pytest
```

## Repository layout

- `scripts/apex_swarm.py` implements planning, execution, and selection.
- `scripts/apex_sandbox.py` runs generated programs.
- `inkling_lab/apex_server.py` implements the proxy and serves the web interface.
- `inkling_lab/` also contains the experimental MLX backend.
- `scripts/swarm_*.py` implements project generation and verification.
- `scripts/apex_swarm_eval.py` runs the included evaluation suites.
- `macos/ApexSwarmControlApp/` contains the SwiftUI app.
- `windows/` contains Windows installers and launchers.
- `tests/` contains the existing tests for these components.

This independent repository was extracted from the `next-lm_v1.0` workspace,
whose base commit was `26c1124`, together with the ApexSwarm working sources
present at export time. The package version is `0.1.4`.

## License

The MIT license and copyright notice from `next-lm` are preserved in `LICENSE`.
Downloaded engines and models retain their respective licenses. The bundled
Three.js r160 license is preserved in `assets/webgl/three-r160/LICENSE`.
