# Installation & Usage Guide

[English](INSTALLATION.md) · [中文](INSTALLATION.zh-CN.md) · [Back to README](../README.md)

This guide takes a new user from a clean Windows machine to a real CogVideoX-2B video with OpenVTA. It is based on the audited P4 environment and public scripts. OpenVTA is a research runtime, not a packaged installer; there is no PyPI package, no Conda environment file and no automatic driver installation.

> **Conventions** — `<repo>` = root of this repository. Commands are PowerShell on Windows 11. Do **not** run `pip install` globally; use a virtual environment. Model weights and third-party dependencies are not shipped.

---

## 1. System requirements

### Validated configuration (not a minimum guarantee)

| Item | Audited value |
|---|---|
| OS | Windows 11 Enterprise 26H2, x64 (build 10.0.26300) |
| GPU | NVIDIA GeForce RTX 5050, **8 GB** (8151 MiB reported), driver 621.14 |
| CPU / RAM | Intel Core i5-14600KF; 31.8 GiB RAM |
| Python | **3.12.13** (CPython, x64 virtual environment recommended) |
| PyTorch / CUDA | **torch 2.15.0+cu132**; CUDA runtime 13.2; cuDNN 9.26 (bundled in torch wheel); no local nvcc required for inference |
| Key Python packages | `diffusers 0.43.0`, `transformers 5.27.1`, `accelerate 1.16.0`, `imageio-ffmpeg 0.8.2`, plus Pillow, numpy, psutil, safetensors |
| Optional build tools | Rust 1.100.0, Visual Studio 18 Build Tools, CMake 4.3.1 for P0 Rust/C++ tests; **not required for the video demo** |

### What is actually required

- **Windows 11 x64** is the only tested OS. Linux/macOS are untested; paths and scripts assume PowerShell.
- **NVIDIA GPU with at least ~8 GB VRAM**, CUDA-capable, with a driver new enough for CUDA 13.2. The runtime targets 8 GB; larger GPUs should have more headroom but were **not** tested. Other GPUs, laptop dGPUs and multi-GPU are untested.
- **RAM**: 32 GB recommended (tested 31.8 GiB). T5-XXL prompt preparation loads a large text encoder on CPU (~10 GB RAM); the pinned transformer master is **3,209.01 MiB = 3.13 GiB**; the process working set during generation was ~8.2 GiB (8,365.7 MiB).
- **Disk**: model ~13.8 GB (19 files), Python environment ~3.7 GB, outputs/evidence <1 GB. Keep ≥30 GB free.
- **Python 3.12** (verified on 3.12.13). Other Python versions are untested.
- **NVIDIA driver**: tested 621.14. No global CUDA toolkit/nvcc is required for the demo; the CUDA runtime comes with the torch wheel.
- **No Rust/C++ toolchain** is needed to run the video demo. They are only for `cargo test` / CTest in P0.

If your GPU has less than 8 GB, expect OOM earlier in the pipeline; the recovery paths handle some OOMs but cannot make an undersized GPU fit.

---

## 2. Python environment

OpenVTA itself is **not** pip-installed; scripts add the repo's `p2/`, `p4/` directories to `sys.path`. You only need a Python environment with the dependencies below.

```powershell
cd <repo>
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Install **matching** CUDA/torch and the other packages from official indexes. The audited set was:

```powershell
# 1) PyTorch for CUDA 13.2 (official PyTorch index; choose the wheel matching your driver/CUDA)
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
# 2) Remaining runtime dependencies (versions from the audited environment)
.\.venv\Scripts\python.exe -m pip install `
  diffusers==0.43.0 transformers==5.27.1 accelerate==1.16.0 `
  imageio-ffmpeg==0.8.2 pillow numpy psutil safetensors
```

> **Important:** PyTorch build, driver and CUDA runtime must be compatible. A CPU-only torch wheel or a mismatched CUDA build will fail at `torch.cuda.is_available()` or later. If the exact versions above are not available for your platform, install a compatible CUDA-enabled PyTorch and the versions required by the pinned `diffusers`/`transformers`; exact version parity is not claimed for other combinations. Do not mix packages from the research workspace's internal `.venv` into a new environment.

Optional: if you already have a working environment, set `OPENVTA_PYTHON` to its `python.exe`. Otherwise the public scripts look for `<parent>\.venv\Scripts\python.exe`, `<repo>\.venv\Scripts\python.exe`, then `python` on PATH.

---

## 3. Model preparation

### Source and revision

The validated model is **`ZhipuAI/CogVideoX-2b`** from the **official ModelScope repository**:

- ModelScope: `https://www.modelscope.cn/models/ZhipuAI/CogVideoX-2b`
- Verified revision: **`1b63d61df97fdc0adcb6adb307db5ea28d9e0b47`**
- Model card / license: see the downloaded repository's `README.md` and `LICENSE` (the audited copy is Apache-2.0). Model use and redistribution follow the model's own license; **weights are not included in this repo**.

### Download

Use the ModelScope official client/SDK or web download, pinned to the revision above. Example (if you use the ModelScope CLI/SDK; follow its own instructions):

```powershell
# Example only — use the official ModelScope tooling/version you trust.
modelscope download --model ZhipuAI/CogVideoX-2b --revision 1b63d61df97fdc0adcb6adb307db5ea28d9e0b47 --local_dir <repo>\p1\models\cogvideox-2b
```

Place the files at `<repo>/p1/models/cogvideox-2b/` or set `OPENVTA_MODEL_DIR` to that directory. The runtime expects the standard diffusers layout (`model_index.json`, `transformer/`, `vae/`, `text_encoder/`, `scheduler/`, `tokenizer/`).

### Verify the download

Expected: **19 files**, total **13,775,572,821 bytes**; four safetensors files (13,774,687,212 bytes):

| File | Bytes | SHA-256 |
|---|---:|---|
| `text_encoder/model-00001-of-00002.safetensors` | 4,994,582,104 | `4f2751ceeb2a96edd693e539dc5d6bba0b8d3814f49a9b3798403a0cec4b2e3d` |
| `text_encoder/model-00002-of-00002.safetensors` | 4,530,066,248 | `f63154532130422309532ff56f11945fbea8266c958e3133e8e5aef85c6293c7` |
| `transformer/diffusion_pytorch_model.safetensors` | 3,387,650,264 | `8fbb6a5e67c70885a8ed8e33df144ac61253e45977be5035fa18cfdf77d386c7` |
| `vae/diffusion_pytorch_model.safetensors` | 862,388,596 | `a410e48d988c8224cef392b68db0654485cfd41f345f4a3a81d3e6b765bb995e` |

Check file count/size and compare hashes:

```powershell
Get-ChildItem -Recurse -File <repo>\p1\models\cogvideox-2b |
  Measure-Object Length -Sum
Get-FileHash <repo>\p1\models\cogvideox-2b\transformer\diffusion_pytorch_model.safetensors -Algorithm SHA256
```

If your revision or file set differs, prompt embeddings/model loading may fail; do not assume a different revision is equivalent. `docs`/public payload does not include weights, derived prompt embeddings, or internal model-hash evidence.

---

## 4. Environment check

```powershell
cd <repo>
.\scripts\check_environment.ps1
```

What it checks (18 checks on the audited machine): Python version; torch import; `torch.cuda.is_available()`; GPU name; GPU memory ≥ 7 GiB; current free GPU memory; imports of `diffusers`, `transformers`, `accelerate`, `safetensors`, `imageio_ffmpeg`, `psutil`, `PIL`; model directory; prompt embeddings (optional here); `nvidia-smi` on PATH; `nvidia-smi` query; and whether a `.git` directory exists (a read-only note, **not** a write test). All required checks must print `[ OK ]`; output ends with `all_required_ok: true`.

Options:

```powershell
.\scripts\check_environment.ps1 -ModelDir D:\models\cogvideox-2b -PromptEmbeds D:\cache\p0-embeds.pt -Python C:\venvs\openvta\Scripts\python.exe
```

- If **`prompt_embeds_present`** is missing, that is expected before prompt preparation and does not fail the required checks in the public wrapper. Run the demo (auto-preparation) or `.\scripts\prepare_prompts.ps1` once.
- If **`nvidia_smi_on_path`** is missing, add `C:\Windows\System32` to PATH or pass a functioning driver; OpenVTA also uses `torch.cuda` and `psutil` and tolerates a missing nvidia-smi for monitoring, but memory-pressure classification is better with it.
- If model path is wrong, set `OPENVTA_MODEL_DIR` or pass `-ModelDir`.

If the check fails, see [Troubleshooting](#8-troubleshooting).

---

## 5. Quick start — real 2-step demo

```powershell
cd <repo>
.\scripts\run_demo.ps1 -Steps 2
```

On first run, if no prompt embeddings are found, the script runs `p4/scripts/encode_prompts.py` on **CPU** with T5-XXL (~70 s, ~10 GB RAM), writing prompt caches to `p4/evidence/prompts/{p0,p1,p2}/` (gitignored). Then it runs the 2-step generation and VAE decode.

What happens:

1. Load CogVideoX-2B components; move non-block modules to GPU; pin transformer master (~1.2–2 s).
2. Install prefetch hooks, allocate slot ring (`window=2`), run 2 denoise steps with native weight prefetch, release slots.
3. Decode VAE at 160×240 tiles, export H.264 MP4, decode-probe, write frames/contact sheet/metrics/monitor.

Output directory: `p4/outputs/demo-<timestamp>/run-01/` (or `-OutRoot <path>`):

```
cogvideox-2b-p4.mp4      video (720×480, 49 frames, 6.13 s)
metrics.json             timings, checks, prefetch, budget, recovery, environment
monitor.csv              ~1 Hz GPU/host monitor
config.json              run parameters
contact-sheet.png        8 sample frames
frames/                  frame PNGs
frame-hashes.json        per-frame hashes
video-probe.json         ffmpeg/ffprobe metadata
```

On the audited RTX 5050, a 2-step run took **~50–57 s** (2-step includes model loading, pinning and VAE decode; it is not comparable to per-step benchmark numbers). Output hash is deterministic for this prompt/seed: audited 2-step hash `2cb2c10e77393ec3eed1a31f018c5178055d3bae4cfdeedccf1ab633cf9357fd`.

If a run hits a recoverable OOM, `status` may be `completed_with_warnings`/`success` with `recovery.events` populated and `recovery.recoveries ≥ 1`; read `metrics.json` rather than assuming a clean run. If the recovery cannot succeed, the status is `failed_safe` and there is **no** MP4.

---

## 6. Full 50-step demo

```powershell
cd <repo>
.\scripts\run_demo.ps1 -Steps 50
```

This is the benchmark configuration. On the audited RTX 5050 8 GB, clean runs are typically **527–541 s**; under external GPU contention the same run can be slower (the ten-run benchmark's contended run was 615.696 s). `run_demo.ps1` does not impose a timeout. The prompt and seed are fixed to the P4 benchmark (`seed=42`, 49 frames, guidance 6, 720×480, 8 FPS).

The audited 50-step output is 901,189 bytes, SHA-256 `00b5d5960cea4e0df419dca8b25d831649cf434d5f44175d85b6bdde280c0736`; all ten P4 benchmark runs produced this same hash. The final-source 10×50-step benchmark is not claimed (see README limitations); the 50-step public command was run on the audited machine during P5 as a command-path verification.

Useful options:

```powershell
.\scripts\run_demo.ps1 -Steps 50 -OutRoot .\p4\outputs\my-run
.\scripts\run_demo.ps1 -Steps 2 -Runs 3
.\scripts\run_demo.ps1 -Steps 50 -ModelDir D:\models\cogvideox-2b
```

Custom prompt (advanced; requires `--allow-custom-prompt`, editing `p4/configs/prompts.json`, and running `p4/scripts/encode_prompts.py` — that encoder has no `--help`/argparse; it runs T5 encoding directly and refuses to overwrite existing caches):

```powershell
.\.venv\Scripts\python.exe .\p4\experiments\run_p4.py --help
```

Internal fault-injection flags (`--inject-oom-step N`, `--inject-oom-persistent`, `--inject-pressure-step N`, `--inject-stall-step N`, `--inject-decode-oom`, `--inject-decode-oom-persistent`, `--inject-pin-fail`) exist for research/verification. **Do not use them for normal generation**; they intentionally sabotage the run and are not needed to install or use OpenVTA.

---

## 7. Output verification

1. **Exit code**: `0` only on success; non-zero (2) on failure or `completed_with_warnings`/`completed_with_failures` (the public wrapper passes the runner exit code through). Verification-only flag `--expect-failed-safe` intentionally treats a `failed_safe` outcome as exit 0; the public demo does not set it.
2. **`metrics.json`**:
   - `status`: `success` for a normal or successfully recovered run (a recovered fault normally still yields `success` when all checks pass). `completed_with_warnings`/`completed_with_failures` means some check/run was not fully OK (non-zero exit); `failed_safe` means safe stop, not success.
   - `checks`: `mp4_exists_nonempty`, `video_decodes`, `decoded_frame_count_matches`, `frames_match_requested`, `decoded_size_matches`, `distinct_frames_gt_1` must be `true`.
   - `output.mp4_bytes`, `output.mp4_sha256`, `output.video_probe` (frames, size, fps, codec, duration).
   - `timings.total_s`, `denoise_s`, `decode_s`, `mean_step_s`; `monitor` peaks; `p4` environment/budget/forward profile; `native_prefetch` metrics; `recovery` events.
3. **Video properties**: H.264 High, yuv420p, 720×480, 49 frames, 6.13 s, 8 FPS source.
4. **SHA-256**:

```powershell
Get-FileHash .\p4\outputs\demo-<timestamp>\run-01\cogvideox-2b-p4.mp4 -Algorithm SHA256
```

Expected for the audited 50-step prompt/seed: `00b5d5960cea4e0df419dca8b25d831649cf434d5f44175d85b6bdde280c0736` (901,189 B). A 2-step run has a different hash (audited `2cb2c10e…`). A recovered decode-OOM run uses a different tile and is expected to differ slightly (audited PSNR 38.540 dB vs normal 2-step).
5. **Manual check**: play the MP4; confirm it shows the intended scene (panda in bamboo forest) and motion; open `contact-sheet.png`.
6. **Integrity of this public payload** (shipped files only; generated outputs excluded):

```powershell
.\.venv\Scripts\python.exe .\scripts\verify_release.py
```

It checks `release/RELEASE-MANIFEST.json` / `release/SHA256SUMS`, required Apache-2.0/NOTICE files, documentation links/images and SPDX headers (the same check runs in GitHub Actions). Generated `p4/outputs/` and `p4/evidence/` are gitignored and intentionally not in the release manifest.

---

## 8. Troubleshooting

These are real failure modes and existing mechanisms — no feature is promised that is not implemented.

| Symptom | Likely cause | What to do |
|---|---|---|
| **`CUDA out of memory`** during denoise | Another GPU consumer, a larger prompt/run, or an undersized card | Close GPU-heavy apps; verify `nvidia-smi`; retry. OpenVTA's handled path cleans up, probes CUDA, falls back to window 1 and retries **once**; persistent OOM → `failed_safe` and no MP4. OOM during denoise and VAE decode is mitigated, not eliminated for arbitrary allocation points. |
| **`torch.cuda.OutOfMemoryError`** during VAE decode | Decode peak with 160×240 tiles + activations under pressure | The runtime retries decode **once** with a 160×120 tile and restores 160×240 on the next run; if both attempts fail → `failed_safe`. If the disk/VRAM is too small, close other apps. |
| **`pin_memory` fails / pinned allocation error** | OS locked-memory limits, driver state | Handled once: the runtime falls back to a **pageable** CPU master, `window=1`, synchronous copies, and records the event; no unbounded pin retry. Expect slower copies but the same output for the audited case. If pageable master also fails, the run fails. |
| **Slow steps / low GPU utilization / 12+ s per step** | External desktop activity (inferred via proxy; not process-attributed) GPU load; environment classified `contended` or `unknown` | Close GPU-using applications and retry; check `p4.environment.label/basis` and `budget_events`. The runtime does not identify/kill processes. A contended run is not comparable to clean runs. |
| **`hf_hub`/ModelScope download fails or model directory incomplete** | Network, wrong revision, missing `p1/models/cogvideox-2b` layout | Re-download `ZhipuAI/CogVideoX-2b` at revision `1b63d61…`; verify 19 files / 13,775,572,821 B and the four safetensors hashes; set `OPENVTA_MODEL_DIR`. |
| **`ModuleNotFoundError` / version conflict / CPU-only torch** | Wrong Python env, missing or mismatched packages | Use a Python 3.12 venv; install CUDA-enabled torch 2.15.0+cu132 (or compatible), diffusers 0.43.0, transformers 5.27.1, accelerate 1.16.0, imageio-ffmpeg 0.8.2; set `OPENVTA_PYTHON`; run `check_environment.ps1`. |
| **CUDA/PyTorch mismatch (driver too old, `torch.cuda.is_available()` false)** | Driver older than CUDA 13.2 or CPU wheel installed | Update NVIDIA driver (audited 621.14), install the CUDA wheel matching driver/runtime; check `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`. |
| **Model path errors / `model_index.json` not found** | Wrong `-ModelDir`/`OPENVTA_MODEL_DIR`, files nested one level too deep | Point to the directory that directly contains `model_index.json`; e.g. `<repo>\p1\models\cogvideox-2b` (not the parent `models` dir). |
| **Environment check fails** | Missing model/Python/dependency, `nvidia-smi` not on PATH | Read the `[FAIL]` line; fix that item. `prompt_embeds_present` missing is optional before prompt preparation; `nvidia_smi_on_path` is a warning only (monitor falls back). |
| **Demo fails immediately** | Python selection wrong, prompt preparation failed (T5 RAM), or model path wrong | Run `.\scripts\run_demo.ps1 -Steps 2 -Python <path>`; run `.\scripts\prepare_prompts.ps1` separately to see T5 errors; ensure ~10 GB free RAM for T5; 32 GB total RAM is recommended (tested 31.8 GiB). If T5 preparation OOMs, use a machine with more RAM or precompute embeddings elsewhere. |
| **`failed_safe` status / no MP4** | Recovery exhausted (two real OOMs), health probe failed, or a non-recoverable error | This is intentional safe behavior. Read `metrics.json` → `recovery.events`, `oom_events`, `error`; free GPU memory and retry. Do not treat `failed_safe` as a successful generation. |
| **Video has wrong length/size** | Interrupted export/decode or the wrong run directory | Check `metrics.json.output.video_probe` and `checks`; the 2-step run still produces 49 frames at 720×480 (only fewer denoise steps), so frame count should be 49. Re-run and inspect `video-probe.json`. |
| **`pow`/`nvidia-smi` missing** | PATH/driver | `nvidia-smi.exe` is normally at `C:\Windows\System32`; add it to PATH or use a working environment. `torch.cuda` is the primary check. |
| **Windows pagefile / low host memory errors** | Large pinned master + T5 loading + small RAM/pagefile | Keep ≥32 GB RAM; close memory-heavy apps; ensure pagefile is system-managed; T5 preparation is the peak host-memory step. |

**What recovery does NOT do**: it does not detect/kill external processes, recover from all OOM locations, retry indefinitely, or guarantee a successful video. See README “Reliability and recovery”.

---

## 9. Optional: run the tests / rebuild optional components

The public payload includes the P0 Rust control-plane crates, C++ native probe and test suites, plus P4 tests. They are **not** required for the demo.

```powershell
# Rust (optional; needs cargo + Visual Studio Build Tools on Windows)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Native C++ (optional; CMake + VS Build Tools)
# configure with Visual Studio 18 2026 generator, build Release, then:
ctest --test-dir build\native -C Release --output-on-failure

# P4 Python unit/integration tests (includes real CUDA toy-engine tests; needs GPU + deps)
.\.venv\Scripts\python.exe -m unittest discover -s p4\tests -p "test_*.py" -v
```

P4 has 20 tests; P2 17 and P3 14 are not shipped in this public payload (their code paths are reused by P4). P0 pytest tests are included under `tests/python` and require pytest. **Portability note:** the inherited P0 helper `tests/run_all.ps1` contains hard-coded Visual Studio 18/CMake paths from the audited machine; adjust those paths for your installation or invoke `cargo`/`cmake`/`ctest` directly as above. The public demo scripts themselves do not depend on those paths.

---

## 10. Licensing and safe-use reminder

OpenVTA-owned code and documentation are licensed under the **Apache License, Version 2.0** — see [LICENSE](../LICENSE), [NOTICE](../NOTICE) and [THIRD-PARTY-NOTICES.md](../THIRD-PARTY-NOTICES.md). Third-party packages and model weights are **not bundled** and remain under their own terms. Note especially:

- **imageio-ffmpeg** bundles FFmpeg built with GPL flags → **GPL-3.0-or-later**. It is installed separately by you; if you redistribute an environment containing it, GPLv3 obligations apply.
- **PyTorch CUDA wheels** include NVIDIA CUDA/cuDNN components under NVIDIA terms; do not repackage.
- **CogVideoX-2B** weights are not included; the downloaded model repository is Apache-2.0 and has its own README/acceptable-use terms. **T5-XXL** is inside that model and has no separate local license file; review upstream terms. Demo outputs are model-derived.

Apache-2.0 does **not** relicense third-party components, model weights or model-derived material. This guide is not legal advice.

Author / maintainer: **Lei Meng** — [evangel2022@163.com](mailto:evangel2022@163.com)
