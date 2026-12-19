<div align="center">

![OpenVTA — Open Video Generation Acceleration Runtime](assets/hero.png)

# OpenVTA

### Open Video Generation Acceleration Runtime

**Making large video generation more practical on memory-constrained GPUs.**

[English](README.md) · [中文](README.zh-CN.md)

`CogVideoX-2B` · `RTX 5050 8 GB` · `720×480` · `49 frames` · `8 FPS` · `10 / 10 runs`

**Author & Maintainer: [Lei Meng](mailto:evangel2022@163.com)** · Email: **[evangel2022@163.com](mailto:evangel2022@163.com)**

Repository: **https://github.com/evangel2022/OpenVTA** · License: **Apache-2.0** ([LICENSE](LICENSE))

</div>

> **Status: Apache-2.0 open-source release · P4 engineering verdict `PASS_WITH_RESERVATIONS`**  
> OpenVTA-owned code is licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE), [NOTICE](NOTICE) and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). Third-party components, model weights and model outputs retain their own terms. No model weights, `.venv`, wheels, or caches are included.

---

## Why OpenVTA

Running a video diffusion model such as CogVideoX-2B on an 8 GB consumer GPU is not just a “fit the weights” problem. Weights, activations and the VAE decoder compete for the same small VRAM budget, while moving transformer blocks between CPU and GPU can leave the GPU idle and external desktop activity can push a nearly-full card into WDDM stalls. When something goes wrong, a typical pipeline simply raises CUDA OOM and stops.

OpenVTA is a research runtime that treats these as **systems problems** — scheduling, weight residency, transfer/choreography, memory budgeting and recovery — and validates them with real CogVideoX-2B generations and fault injections on an RTX 5050 8 GB.

OpenVTA does **not** implement a new diffusion model. It uses PyTorch/diffusers for model math and owns the execution machinery around it.

### The problems we solve

| Pain point | What happens on a small GPU | What OpenVTA does |
|---|---|---|
| **Limited GPU memory** | Full transformer + VAE + activations can exceed 8 GB; official diffusers offload modes were not validated on an 8 GB RTX 5050 | Keeps transformer blocks in a **pinned CPU master** and streams only a small **GPU slot ring** (2 × 534.8 MiB), with non-block modules on GPU; VAE uses calibrated 160×240 tiling |
| **CPU↔GPU data-transfer overhead** | Naive block swapping makes GPU wait for the next group of weights | Uses an **OpenVTA-native asynchronous prefetch engine**: copy stream, CUDA events, bounded queue/worker, wrap-ahead, per-block hooks that swap `param.data`; GPU-stall-free metrics are measured with CUDA events |
| **Uncontrolled memory pressure** | Reserved memory, prefetch windows and external GPU usage interact; a near-full card can stall for tens of seconds | **Closed-loop dynamic memory budget**: system / torch allocated / torch reserved / OpenVTA weights+slots / external-usage *proxy* are kept separate; the recommendation changes the Worker window (2 / 1 / 0), admission and cleanup |
| **CUDA OOM is fatal** | One OOM ends the job; retrying blindly may fail forever | **Recovery state machine**: cleanup → real CUDA health probe → fallback window=1 → single retry from CPU snapshot; persistent failure → **FAILED_SAFE**. VAE-decode OOM has a decode-only 160×120 tile retry path |

### What is real and what is a claim

- **Real**: all 10 benchmark videos are real CogVideoX-2B outputs on the audited RTX 5050; the hero image and demo GIF use frames from those outputs; every number below comes from measured `metrics.json` / `monitor.csv` and was independently rechecked.
- **Real injections**: denoise OOM, VAE-decode OOM and pinned-memory failure were triggered by controlled, process-local fault injection; the CUDA OOMs are genuine `torch.cuda.OutOfMemoryError` exceptions. Pin failure is a controlled injected `RuntimeError`, **not** real OS pin exhaustion.
- **No “zero OOM”, “unlimited memory”, “10× faster” or “works on every GPU” claims.** See [Status and limitations](#status-and-limitations).

---

## How OpenVTA works

![OpenVTA architecture: P0 Rust control plane, P4 Python/PyTorch orchestration, pinned master → slot ring → copy stream → CUDA events → GPU execution](assets/architecture.png)

*Schematic drawn from the audited P4 source and config. It is a diagram, not a screenshot; all module names and values are taken from `p4/openvta_p4/`, `p4/experiments/run_p4.py`, `crates/` and `native/`.*

**Layers (real relationship):**

- **Rust control plane (P0)** — `crates/openvta-{core,hardware,memory,scheduler}`: runtime/model/benchmark contracts, hardware probe, memory ledger and scheduler primitives. **It is a separate P0 contract/probe layer; the active CUDA inference driver is the P4 Python runtime below, not Rust.**
- **C++ Native ABI (P0)** — `native/` provides a small C++20 hardware/contract probe; it has **no CUDA execution dependency** in this repository. It is included for the control-plane contract and regression tests.
- **Python/PyTorch orchestration (P4)** — `p4/openvta_p4/runtime.py` (`P4Runtime`) drives the real model: CPU/GPU task scheduling (P2 `HeterogeneousScheduler`), memory ledger, prompt prefetch, the native weight-prefetch engine, recovery, VAE decode, export and monitoring.
- **OpenVTA-native weight prefetch (no diffusers group-offload hooks in this path)** — `native_prefetch.py`:
  - 30 transformer blocks → 6 groups of 5 blocks; 112,163,072 B/block.
  - Pinned CPU master **3,209.01 MiB** (24 tensors/block; page-locked).
  - GPU slot ring: **534.84 MiB per 5-block slot**; `window=2` → **1,069.67 MiB**; slots are reused, never allocated per step.
  - Dedicated **CUDA copy stream**; `copy_()` H2D; **CUDA events** for copy-ready and slot-free; a bounded **prefetch queue** and worker thread.
  - Own `register_forward_pre_hook` / `register_forward_hook` swap `param.data` between CPU master and GPU slot; the model forward code is unchanged.
  - Non-block modules + `patch_embed.pos_embedding` (a float64 buffer) = **282.02 MiB** stay on GPU.
  - No weight D2H; the only unrelated D2H is a per-step latent snapshot (~8.4 MiB) used for OOM rollback.
- **Closed-loop memory budget** — `memory_budget.py` + `dynamic_memory.py`: soft limit calibrated from baseline (default total 8151 MiB, hard 7700 MiB, pinned cap 4096 MiB); NORMAL→window 2, ELEVATED/PRESSURE→window 1 with a bounded queue (≤3), CRITICAL/independent hard guard→window 0: admission off, cleanup, fallback window 1, recovery check; planned slot reservation can reject a run before allocation; upsize is denied if the extra slot would cross the hard guard.
- **Recovery** — `recovery.py`: `NORMAL → MEMORY_PRESSURE → PREFETCH_STOPPED → RESOURCE_CLEANUP → FALLBACK_MODE → RECOVERY_CHECK → NORMAL | FAILED_SAFE`; a real tiny CUDA probe is required before resuming; no blind retry.
- **Environment classification** — `environment.py`: `clean` / `contended` / `unknown` per run from step-time distribution, system GPU used/free, external-usage proxy, and pressure/window events. It never identifies or kills other processes.

### A run, end to end

1. Load components on CPU (T5 is **not** loaded for generation; prompt embeddings are cached/encoded separately), move non-block modules to GPU, pin the transformer master (~1.2–2 s), calibrate budget.
2. Pin prompt staging (3.7 MB) and prefetch to GPU; allocate the slot ring; install 12 block hooks; prepare latents and 50 timesteps.
3. For each step: pre-hook waits for the group's copy event and swaps parameters → 30 blocks run → post-hook restores CPU pointers and signals slot-free → next group is prefetched/wrapped → CFG/scheduler step → budget/stall evaluation. Prefetch-ahead is bounded; a rejected request is served by a blocking on-demand copy rather than stale data.
4. On OOM/pressure: cancel prefetch → restore CPU pointers → release slots → `empty_cache` → real CUDA health probe → fallback window 1 → (denoise) retry once from CPU latent snapshot or (decode) retry once with 160×120 tile → recovery check → NORMAL or FAILED_SAFE.
5. After denoise: release slots, decode VAE (160×240 sample tiles, overlaps 0.15/0.20, exact 720×480), export H.264 MP4, decode-probe with ffmpeg, write frames/contact sheet/metrics/monitor.

---

## Benchmark results

Measured on the audited **RTX 5050 8 GB** with CogVideoX-2B FP16, **720×480, 49 frames, 50 denoise steps, guidance 6, seed 42**, prompt short label “panda playing guitar in a bamboo forest” (full prompt in `p1/configs/panda-prompt.txt`), H.264 yuv420p, 8 FPS, VAE tiling 160×240. T5 prompt preparation and one-time runtime setup are excluded from the warm generation time.

| Metric | P4 result |
|---|---:|
| Consecutive full generations | **10 / 10 successful** |
| Video resolution | **720×480** |
| Video frames | **49** |
| Video duration | **6.13 s** |
| Video frame rate | **8 FPS** |
| Clean-run mean total time | **531.201 s** |
| Best clean-run total time | **527.166 s** |
| Ten-run mean total time | **539.650 s** |
| Ten-run median total time | **531.474 s** |

Additional measured details:

- Ten runs: **9 clean + 1 contended** (`run-01`, 615.696 s) under our environment classifier. Clean runs ranged **527.166–541.257 s**. The ten-run **P95 (nearest-rank) = 615.696 s**, P95 (linear) = 582.198 s, std = 27.016 s.
- **P95/P50 target**: nearest-rank total-time ratio = **1.158**, which **misses** the original ≤1.15 target because n=10 makes the single contended run the nearest-rank P95. Linear P95/P50 = 1.095 and clean-only = 1.019. Per-step: all 500 steps P50 9.788 s / P95 11.967 s (1.223); clean 450 steps P50 9.784 s / P95 10.101 s (1.032).
- **All ten videos are byte-identical**: 901,189 bytes each, SHA-256 `00b5d5960cea4e0df419dca8b25d831649cf434d5f44175d85b6bdde280c0736`. They are one deterministic output sample, not ten independent quality samples.
- CUDA-event profiling on clean runs: transformer forward consumes **~99.9%** of step time (e.g. clean 4-step: 9.958 s forward / 9.972 s step). Prefetch removes GPU-visible wait, not the compute cost.
- **NVIDIA RTX 5050 8 GB was the only tested GPU.** Values are measurements, not a guarantee for other hardware, prompts, models or system loads.

### Comparison with P2 C (read the caveats)

P2 C used diffusers group-offload (a different implementation) with the **default 240×360 VAE tiling** and was measured in an **earlier session**; P4 uses the OpenVTA-native prefetch path with **160×240 VAE tiling** in a later session. **This is not a strict same-session A/B and not a controlled experiment.**

| Item | P2 C published | P4 clean runs |
|---|---:|---:|
| Mean total time | **549.875 s** | **531.201 s** (n=9) |
| Best total time | 549.875 s | **527.166 s** |
| Mean step time | 10.240 s | 9.833 s |
| VAE decode | 32.511 s | 29.225 s mean |
| VAE tiling | default 240×360 | calibrated 160×240 |
| Session / environment | earlier session; clean | later session; 9 clean + 1 contended |

- P4 clean-run mean is **≈3.40% lower** than the P2 C published 549.875 s (best clean ≈4.13% lower). This is **not** a same-session controlled comparison: tiling, session and external GPU competition all differ. It is not evidence that OpenVTA is faster on every machine or workload.
- **The original 500 s target is NOT reached**: best clean run is 527.166 s; clean mean is 531.201 s; the ten-run mean is 539.650 s. No precision, step, frame or resolution reduction was used to chase the target.
- **Ten-run build caveat**: the 10×50-step benchmark was produced by the 23:28:45 runtime bytecode snapshot (preserved internally); the final source differs only in post-recovery handling (`fallback_recovered`), recovery window-change accounting and environment/model-dir defaults. Final-source short runs independently reproduced the 2-step (`2cb2c10e…`), 3-step (`c50ab9e6…`) and 4-step (`faa6365a…`) output hashes; **the final source was not re-run for 10×50-step**. No final-source 10-run is claimed.
- External GPU contention (desktop activity; classified via a proxy, not attributed to any process) was associated with slow-step tiers in some runs; it is reported, not hidden. A same-session P2 C full control was attempted but P2 C entered WDDM low-power thrash under external pressure and was aborted; it is not used for numbers.

![Memory comparison: P2 C vs P4 GPU peak/min free and PyTorch reserved memory, with caveats](assets/memory-comparison.png)

*Measured memory visualisation (not a controlled experiment). System monitor values include desktop/external GPU usage; PyTorch reserved is process-local. P4 clean runs: peak 4836.4 MiB (range 4633–5078), min free 3074.6 MiB (2833–3278), torch reserved denoise 3762 MiB / decode 3406.7 MiB (3290–3440). P4 contended run-01: peak 6680 / min free 1231 MiB. P2 C: peak 7825 / min free 86 / denoise 6284 / decode 6490 MiB.*

---

## Reliability and recovery

| Scenario | Evidence (real / injected / unit) | Outcome |
|---|---|---|
| **Denoise CUDA OOM** | **Real** `torch.cuda.OutOfMemoryError` injected under a process-local allocator cap (fraction 0.5 + 4096 MiB request) at step 2 | cleanup → health probe → fallback window 1 → **single retry** from CPU latent snapshot → success; output hash identical to the no-fault 3-step run (`c50ab9e6…`) |
| **Persistent denoise OOM** | **Real** OOM on both attempts | **FAILED_SAFE**; no MP4, no third retry |
| **VAE Decode OOM** | **Real** `torch.cuda.OutOfMemoryError` injected before decode (fraction 0.40 + 1024 MiB retained pad) | decode-only cleanup → **single retry with a 160×120 tile** (exact 720×480) → success, 49 frames; output vs normal 2-step: PSNR 38.540 dB / MAE 1.2525 px (expected small tile difference) |
| **Persistent VAE-decode OOM** | **Real** OOM on both attempts (attempt 2: fraction 0.32 + 1536 MiB pad) | **FAILED_SAFE**; 2 real OOM events, no MP4 |
| **Pinned-memory failure** | **Controlled injection**: first `pin_memory()` attempt raises `RuntimeError` (not a real OS exhaustion) | pageable CPU master (3209.01 MiB) + **window 1** + `non_blocking=False` synchronous copies; one pin attempt total; pinned ledger 0; output hash identical to normal 2-step (`2cb2c10e…`) |
| **GPU pressure / stall signals** | Controlled between-step injection | full state machine → cleanup → fallback step → recovery check → NORMAL; output identical to normal |
| **Dynamic window under pressure** | **Real** closed-loop runs (per-pressure diagnostics; 10-run `run-01` natural event) | 2→1→2→1 in diagnostics (7 window changes); 10-run `run-01`: step 36 `pressure` → shrink 2→1 → step 37 grow 1→2 → steps 38–50 mean 10.047 s; output hash unchanged |
| **Hard-budget breach → window 0** | Real diagnostic run with lowered hard limit | 2× hard breach → window 0 → cleanup → fallback window 1 → recovery → NORMAL; output hash unchanged. A stale post-step decision in that first diagnostic was fixed afterwards; no clean final-code hard-breach rerun exists (disclosed). Slot reservation was separately rejected before allocation in two later real runs (BudgetExceeded, no leak) |
| **Over-budget request** | Real run with external baseline raising projected reservation | `BudgetExceeded` at slot reservation before allocation; failed safely, no slot leak; not `failed_safe` status |
| **Ten consecutive generations** | Real, final-build benchmark run | 10/10 success, all videos byte-identical `00b5d596…`; 9 clean + 1 contended; no retries/recoveries in benchmark |
| **Unit / integration tests** | 20 P4 tests incl. real CUDA toy engine, real CUDA OOM, closed-loop decisions, pin fallback, window0 admission/on-demand, reconfigure | all pass; P3 14/14, P2 17/17, P0 pytest 510/510, Rust 155/155, C++ CTest 1/1 |

**Test suites in this table**: P2 (17/17) and P3 (14/14) suites come from the internal P4 regression and are **not shipped** in this public payload (their runtime modules are reused by P4); the 20 P4 tests are included under `p4/tests`. **Scope of recovery claims**: OOM injections happen at defined points (before denoise forward, before VAE decode) using process-local allocator limits; the runtime does not claim immunity to arbitrary OOM locations, real OS pinned-memory exhaustion, natural WDDM low-power stalls, or failures across reboot. `FAILED_SAFE` means the runtime stops safely; it is not a successful generation.

---

## Demo preview

![Real OpenVTA / CogVideoX-2B 50-step generation — panda playing guitar in a bamboo forest](assets/demo-preview.gif)

**Real output, no synthetic demo**: all 49 frames of the 50-step P4 `run-05` video (720×480 source; GIF is 480×270, 49 frames, loop; source video 8 FPS, GIF timing is stored in 1/100 s units → 120 ms/frame ≈ 8.3 FPS). Video SHA-256: `00b5d596…`. The hero image above uses a real frame from the same 50-step output.

More real-data views: [run metrics](assets/screenshots/run-summary.png) · [decode-OOM recovery events](assets/screenshots/oom-recovery.png) · [ten-run timings](assets/screenshots/ten-runs.png). These are data cards generated from measured JSON, not terminal screenshots.

---

## Quick start

> Conventions: `<repo>` is the root of this repository. Model weights and the Python environment are **not** shipped. See [docs/INSTALLATION.md](docs/INSTALLATION.md) for the full guide and troubleshooting.

### Requirements at a glance

- Windows 11 x64 (tested: Windows 11 Enterprise 26H2). Linux is untested.
- NVIDIA RTX 5050 8 GB (tested; 8151 MiB reported). Other GPUs are untested.
- 32 GB RAM recommended (tested 31.8 GiB; T5 prompt preparation needs ~10 GB RAM; pinned master is 3.13 GiB (3,209.01 MiB)).
- Python **3.12.13**, PyTorch **2.15.0+cu132** (CUDA 13.2), diffusers **0.43.0**, transformers **5.27.1**, accelerate **1.16.0**, imageio-ffmpeg **0.8.2**, Plus Pillow/numpy/psutil/safetensors.
- Rust 1.100.0 / Visual Studio 18 Build Tools / CMake 4.3.1 are only needed for the optional P0 Rust/C++ test suites; the video demo itself runs with Python.

These are the audited configuration, **not a claim of minimum hardware**. See [docs/INSTALLATION.md](docs/INSTALLATION.md).

### 1. Prepare the model (not included)

Download **ZhipuAI/CogVideoX-2b** from the official ModelScope repository at revision **`1b63d61df97fdc0adcb6adb307db5ea28d9e0b47`** and place it at:

```
<repo>/p1/models/cogvideox-2b/        # 19 files, 13,775,572,821 bytes
```

or set `OPENVTA_MODEL_DIR` to the directory. The downloaded model's own license (Apache-2.0 in the audited repository) applies; model weights are **not** redistributed here. See [docs/INSTALLATION.md](docs/INSTALLATION.md#3-model-preparation).

### 2. Environment check

```powershell
cd <repo>
.\scripts\check_environment.ps1
```

It checks Python/torch/CUDA, diffusers/transformers/accelerate, the model directory and GPU state (18 checks on the audited machine, all `[ OK ]`). If you already have an activated Python environment, set `OPENVTA_PYTHON`; otherwise the script looks for `<parent>\.venv\Scripts\python.exe`, `<repo>\.venv\Scripts\python.exe`, then `python`.

### 3. Run a real 2-step demo

```powershell
.\scripts\run_demo.ps1 -Steps 2
```

If prompt embeddings are not present yet, the script prepares them once on CPU with T5-XXL (~70 s, ~10 GB RAM) and caches them under `p4/evidence/prompts/` (gitignored). Prompt preparation is **not** included in warm generation time. To prepare explicitly: `.\scripts\prepare_prompts.ps1`.

Output goes to a new `p4/outputs/demo-<timestamp>/run-01/` (gitignored): `cogvideox-2b-p4.mp4`, `config.json`, `metrics.json`, `monitor.csv`, `contact-sheet.png`, `frames/`, `frame-hashes.json`.

### 4. Run the full 50-step demo

```powershell
.\scripts\run_demo.ps1 -Steps 50
```

On the audited RTX 5050 8 GB, a clean run is typically **527–541 s** (see benchmark above); a contended run can be slower. The 2-step demo is the fast path for verifying installation; 50 steps is the benchmark configuration.

### 5. Check the output

- File: `cogvideox-2b-p4.mp4` — H.264 High, yuv420p, **720×480**, **49 frames**, **6.13 s**, 8 FPS source.
- `metrics.json` → `checks`: `mp4_exists_nonempty`, `video_decodes`, `decoded_frame_count_matches`, `frames_match_requested`, `decoded_size_matches`, `distinct_frames_gt_1` should all be `true`; `status` should be `success` **or** `completed_with_warnings` with an explanation (see troubleshooting).
- SHA-256:

```powershell
Get-FileHash .\p4\outputs\demo-<timestamp>\run-01\cogvideox-2b-p4.mp4 -Algorithm SHA256
```

The audited 50-step prompt/seed output hash is `00b5d5960cea4e0df419dca8b25d831649cf434d5f44175d85b6bdde280c0736` (901,189 bytes). A 2-step demo is a different, shorter run (audited 2-step hash `2cb2c10e77393ec3eed1a31f018c5178055d3bae4cfdeedccf1ab633cf9357fd`).

For every option (fault injection flags, custom prompts, low-level diagnostics) run:

```powershell
.\.venv\Scripts\python.exe .\p4\experiments\run_p4.py --help
```

Installation details, model preparation and troubleshooting: **[docs/INSTALLATION.md](docs/INSTALLATION.md)**.

---

## Status and limitations

**P4 engineering verdict: `PASS_WITH_RESERVATIONS`** · **License: Apache-2.0** · **Public release: v0.1.0**

- ❌ **<500 s target not reached**: best clean 527.166 s; clean mean 531.201 s; ten-run mean 539.650 s. Forward compute is ~99.9% of step time; no precision/step/frame/resolution reduction was made.
- ⚠️ **P95/P50 target missed under nearest-rank total-time**: 1.158 > 1.15 (linear 1.095; clean-only 1.019). The miss is driven by the single contended run.
- ⚠️ **Ten-run build vs final source**: the 10×50-step benchmark came from the 23:28:45 runtime bytecode build; the final source differs in post-recovery/accounting/env defaults. Final-source short runs reproduce 2/3/4-step hashes; no final-source 10×50 rerun exists.
- ⚠️ **Window=0 clean final-code rerun missing**: the first hard-breach diagnostic had a stale post-step shrink (fixed afterwards); later real runs were rejected at slot reservation; admission/on-demand is covered by tests.
- ⚠️ **External GPU competition**: external desktop activity (inferred via a proxy; not process-attributed) is associated with the clean/contended step-time split. No same-session P2 C full control exists; P2 C published is from an earlier session with different VAE tiling.
- ⚠️ **Recovery scope is bounded**: real allocator OOMs at defined points and controlled pin failure; not real OS pinned-memory exhaustion, forward-mid OOM, cross-reboot or >10-run endurance. VAE decode OOM retry uses a different tile (160×120) and therefore slightly different pixels (PSNR 38.540 dB vs normal 2-step).
- ⚠️ **Quality**: 10-run outputs are one deterministic sample (identical hashes). The multi-prompt/seed matrix uses **20 steps** (three prompts × three seeds; 9 unique outputs; sync vs async pixel-identical) and is more saturated than 50-step outputs; it supports content robustness/parity, not a quality superiority claim. A 10-step trial was overexposed and discarded.
- ⚠️ **Hardware/model scope**: one model (CogVideoX-2B), one GPU (RTX 5050 8 GB), one resolution. Other GPUs/models/resolutions and LTX-Video are untested. No packaging/installer and no GPU CI; GitHub Actions runs only the manifest/license/link/SPDX checks.
- ⚠️ **Third-party terms are separate from Apache-2.0**: GPL-3.0-or-later FFmpeg (inside imageio-ffmpeg), NVIDIA CUDA/cuDNN (inside torch wheels), T5-XXL/model-output terms and other dependencies require review before redistributing any bundled environment or binaries. OpenVTA's Apache-2.0 license does not relicense them.

**Suitable for**: local research/evaluation on an 8 GB RTX 5050, studying heterogeneous execution, prefetch scheduling, memory budgets and OOM recovery, and reproducing the measured P4 runs with the documented caveats.

**Not suitable (yet) for**: production serving, multi-user/remote exposure, other GPUs without validation, or any claim of general speedup/zero-OOM.

---

## License

OpenVTA-owned source code and documentation are licensed under the **Apache License, Version 2.0** (the "License"); you may not use these files except in compliance with the License. You may obtain a copy of the License at [LICENSE](LICENSE) or https://www.apache.org/licenses/LICENSE-2.0.

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.

**Copyright 2026 Lei Meng.** See [NOTICE](NOTICE) and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

**Scope — what Apache-2.0 covers here**

- **Covered:** OpenVTA-owned original source code, scripts, tests, configuration and documentation in this repository (source files carry `SPDX-License-Identifier: Apache-2.0`; Cargo metadata declares `Apache-2.0`).
- **Not relicensed:** third-party dependencies, model weights and model-derived material. Model weights (CogVideoX-2B / T5-XXL) are **not included**; users obtain them under the model's own license. CogVideoX-2B's downloaded repository is Apache-2.0; T5-XXL has no separate local license file — review upstream terms. Demo videos, frames/GIF and prompt embeddings are model-derived outputs; no third-party media is bundled.
- **Separate terms:** `imageio-ffmpeg` bundles FFmpeg built with GPL flags → **GPL-3.0-or-later**; it is **not bundled** and is installed separately by the user. `torch` CUDA wheels include NVIDIA CUDA/cuDNN components under NVIDIA terms; not bundled. `kernels`, `sentencepiece`, `tokenizers` lacked license text files in the audited metadata; review upstream terms. See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
- No trademark rights are granted beyond customary attribution; no warranty. This is research software, not legal advice.

---

## Project information

| | |
|---|---|
| **Author / Creator / Maintainer** | **Lei Meng** |
| **Email** | **[evangel2022@163.com](mailto:evangel2022@163.com)** |
| **Repository** | https://github.com/evangel2022/OpenVTA |
| **Current milestone** | Apache-2.0 public release; P4 engineering verdict `PASS_WITH_RESERVATIONS` (limitations disclosed) |
| **Validated model** | ZhipuAI/CogVideoX-2b @ `1b63d61df97fdc0adcb6adb307db5ea28d9e0b47` (FP16) |
| **Validated GPU** | NVIDIA GeForce RTX 5050 8 GB (8151 MiB), driver 621.14 |
| **Validated environment** | Windows 11 26H2; Python 3.12.13; torch 2.15.0+cu132; diffusers 0.43.0; transformers 5.27.1; accelerate 1.16.0 |
| **Benchmark evidence** | real P4 runs (10×50-step; fault injections; 20-step prompt/seed matrix), independently verified; internal raw evidence is not shipped in this public payload |
| **Release integrity** | `release/RELEASE-MANIFEST.json` + `release/SHA256SUMS` + `scripts/verify_release.py` (also run by GitHub Actions) |

**Contact**: for questions, reproduction notes or collaboration, email **[evangel2022@163.com](mailto:evangel2022@163.com)**.

*OpenVTA is a research project licensed under Apache-2.0. Use at your own risk; no warranty is provided. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).*
