# Third-Party Notices

OpenVTA-owned source code and documentation are licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)). This file summarizes third-party components, models and assets that OpenVTA uses or references. It is **not** a substitute for the upstream license texts and does not relicense any third-party work.

**Nothing in this repository bundles model weights, `.venv` environments, wheels, CUDA binaries, cached pip packages, FFmpeg binaries, or third-party fonts.** Users install third-party dependencies themselves under the respective upstream terms.

## 1. Runtime dependencies (installed separately by the user)

The audited environment used 57 Python packages in total. The main components are:

| Component | Audited version | Role | License / terms (observed) | Bundled here? |
|---|---|---|---|---|
| **imageio-ffmpeg** | 0.8.2 | video encode / decode probe | Ships an FFmpeg binary built with `--enable-gpl --enable-version3` → **GPL-3.0-or-later**; the Python wrapper is BSD-style | **No** — install from PyPI yourself; GPLv3 obligations apply if you redistribute that wheel/binary |
| **PyTorch (torch)** | 2.15.0+cu132 | tensor / CUDA execution | PyTorch BSD-style license; the CUDA wheel embeds **NVIDIA CUDA/cuDNN** components under NVIDIA terms | **No** — install from official PyTorch indexes; do not repackage |
| **diffusers** | 0.43.0 | CogVideoX pipeline components / VAE helpers | Apache-2.0 | No |
| **transformers** | 5.27.1 | T5 tokenizer / text encoder loading | Apache-2.0 | No |
| **accelerate** | 1.16.0 | device/model loading helpers | Apache-2.0 | No |
| **safetensors** | 0.8.0 (audited env) | checkpoint loading | Apache-2.0 + license file | No |
| **Pillow** | 13.0.0 (audited env) | image/GIF generation in public asset scripts and probes | MIT-CMU (HPND-style) | No |
| **numpy** | 2.5.5 (audited env) | array / metric computation | BSD-3-Clause | No |
| **psutil** | 7.2.2 (audited env) | host memory/process monitoring | BSD-3-Clause | No |
| **certifi** | audited env | CA bundle (transitive) | MPL-2.0 | No |
| **tqdm** | audited env | progress bars (transitive) | MPL-2.0 AND MIT | No |
| **kernels / sentencepiece / tokenizers** | audited env | tokenizer / kernel helpers (transitive) | Audit found **no license text file** in their dist-info: `kernels` and `sentencepiece` carry a license declaration in metadata; `tokenizers` only a Trove classifier. Review upstream terms before redistributing an environment containing them. | No |

Other transitive Python packages in the audited environment are predominantly permissive (Apache-2.0 / BSD / MIT-style). This notice is a good-faith inventory, not a legal opinion or a complete machine-readable bill of materials. Generate a fresh license inventory for the exact environment you distribute.

**FFmpeg / GPL note.** OpenVTA calls `imageio-ffmpeg` for H.264 export and the decode probe. The wheel installed in the audited environment contained an FFmpeg binary (105,423,872 bytes) built with `--enable-gpl --enable-version3` (GPL-3.0-or-later), distributed by imageio-ffmpeg. Because this repository does not ship that binary, its GPL obligations are not triggered by cloning this repo; if you redistribute an environment or a bundle that includes it, you must comply with GPLv3 (source offer, notices, etc.) and review the terms. A GPL-compatible alternative (e.g. a system FFmpeg installed separately) may be used in your own environment at your own responsibility; OpenVTA's scripts look up `imageio-ffmpeg` in the active Python environment.

**NVIDIA CUDA note.** `torch` wheels built for CUDA include NVIDIA CUDA runtime/cuDNN libraries. Those components are governed by NVIDIA's license terms and are not open-source software. Install PyTorch from official channels; do not bundle its CUDA libraries in this repository.

## 2. Build-time / optional tools (not bundled)

| Component | Role | Notes |
|---|---|---|
| **Rust toolchain (cargo/rustc)** | building/testing the optional P0 Rust control-plane crates | Not bundled. OpenVTA's `Cargo.lock` contains **only the four OpenVTA workspace crates** — zero third-party crates. |
| **Visual Studio Build Tools 18 / CMake 4.3** | building/testing the optional C++20 native hardware probe | Not bundled. `native/` uses the C++ standard library only; no third-party libraries. |
| **pytest** | running P0 Python tests | Not bundled; install separately if you want to run tests. |

## 3. Models and model-derived material

| Item | Source / revision | Terms / status | Included? |
|---|---|---|---|
| **CogVideoX-2B** | `ZhipuAI/CogVideoX-2b`, official ModelScope repository, revision `1b63d61df97fdc0adcb6adb307db5ea28d9e0b47` (19 files, 13,775,572,821 bytes) | The downloaded model repository contains an **Apache-2.0** `LICENSE` (11,360 bytes) and its own README/acceptable-use terms. Model weights are **not** included. Users must obtain the model themselves and comply with the model license/terms. | **No weights** |
| **T5-XXL text encoder** | `text_encoder/` inside the CogVideoX-2B model repository (`google/t5-v1_1-xxl_1` metadata) | No separate local license file was found in the audited model snapshot; the model repository's license/README applies. **Review upstream T5/Flan-T5 terms before redistribution.** | No weights; `p4/scripts/encode_prompts.py` can generate prompt embeddings locally from a user-provided model |
| **Prompt embeddings** | Derived by running T5-XXL on the project's original prompts | Model-derived tensors. Not shipped in this repository; they are generated locally and gitignored. | **No** |
| **Demo outputs** — `assets/hero.png`, `assets/demo-preview.gif`, `assets/screenshots/*.png` | Real outputs of CogVideoX-2B on the audited machine (`run-05`, 50 steps, benign prompt “panda playing guitar in a bamboo forest”) and data cards generated from measured metrics | Model-derived outputs and OpenVTA-owned visualisations. Included as project preview/evidence. Output redistribution terms should be reviewed against the model license before commercial use. | Yes (derived assets only) |
| **Architecture / memory diagrams** | Drawn programmatically from audited source and measured metrics | OpenVTA-owned visualisations; no third-party diagrams, images, music, datasets or stock footage. | Yes |
| **Fonts** | Locally installed Windows system fonts (Segoe UI / Consolas) used to rasterise text into PNG assets | Font files are **not** included. Rasterised glyphs appear in PNGs; if strict font licensing review is required, regenerate assets with an open font. | No font files |
| **Prompt texts** | `p1/configs/panda-prompt.txt`, `p4/configs/prompts.json` | Original benign prompts authored for this project. | Yes (text only) |

Model outputs and third-party components are **not** relicensed by OpenVTA's Apache-2.0 license. The Apache-2.0 license applies only to OpenVTA-owned code and documentation.

## 4. What is not in this repository

- No model weights, tokenizers' model files, or T5/CogVideoX checkpoints.
- No `.venv`, wheels, pip cache, `target/`, `build/`, CUDA binaries or FFmpeg binaries.
- No third-party source code copied into this repository (the Rust workspace has zero external crates; `native/` uses only the C++ standard library; Python code is OpenVTA's own).
- No internal P0–P5 audit reports, verification workspaces, fault-injection logs, GPU monitor traces, release-candidate evidence, API keys or user-profile paths.

If you redistribute this repository, keep `LICENSE`, `NOTICE` and this file with it. If you redistribute a bundled environment or binary artifacts, perform your own GPL/NVIDIA/model-license compliance review — do not assume this repository's Apache-2.0 license covers those components.

*This notice is provided for transparency and attribution; it is not legal advice. Copyright 2026 Lei Meng.*
