# OpenVTA — Release Notes

**Release:** `v0.1.0` — first public Apache-2.0 release  
**Date:** 2026-12-19  
**Author / Maintainer:** Lei Meng — [evangel2022@163.com](mailto:evangel2022@163.com)  
**Repository:** https://github.com/evangel2022/OpenVTA

## What this is

OpenVTA is a research runtime for running large video diffusion models (validated with **CogVideoX-2B**) on a memory-constrained consumer GPU (**RTX 5050 8 GB**). This first public release publishes the OpenVTA-native weight-prefetch runtime, the dynamic memory-budget loop, CUDA OOM / pinned-memory recovery paths, the real benchmark evidence summary, reproducible demo scripts and a complete bilingual user guide.

The engineering verdict from P4 remains **PASS_WITH_RESERVATIONS**: the project is suitable for local research/evaluation and for reproducing the disclosed measurements, but it does **not** meet its original <500 s target and is not a production serving system. All limitations are disclosed in the README (Status and limitations) and in the measured data. No benchmark or recovery claim is broader than the tested configuration.

## License — important change

With the project owner's explicit authorization, **OpenVTA-owned code and documentation are now licensed under the Apache License, Version 2.0**:

- `LICENSE` — unmodified Apache-2.0 text
- `NOTICE` — attribution
- `THIRD-PARTY-NOTICES.md` — third-party/model/asset inventory and boundaries
- Source files carry `SPDX-License-Identifier: Apache-2.0`; Cargo metadata declares Apache-2.0.

Apache-2.0 **does not** relicense third-party dependencies, model weights, or model-derived material. No model weights, `.venv`, wheels, CUDA/FFmpeg binaries or caches are included. `imageio-ffmpeg` (GPL-3.0-or-later FFmpeg) and PyTorch CUDA (NVIDIA components) are installed separately by the user; see `THIRD-PARTY-NOTICES.md` for obligations and open legal questions (notably T5-XXL and model-output redistribution). This is not legal advice.

## Highlights

- **Real CogVideoX-2B generation on 8 GB VRAM**: ten consecutive 50-step runs, **10/10 successful**, 720×480, 49 frames, 8 FPS, 6.13 s; all ten outputs byte-identical (SHA-256 `00b5d596…`).
- **Performance**: clean-run mean **531.201 s** (n=9), best clean **527.166 s**, ten-run mean **539.650 s**, median **531.474 s**, P95 nearest 615.696 s / linear 582.198 s. P4 clean mean is ≈3.40% below the earlier P2 C published 549.875 s — **not** a strict same-session control (different session and VAE tiling). **<500 s was not reached.** P95/P50 nearest-rank = **1.158 > 1.15** (linear 1.095, clean-only 1.019).
- **OpenVTA-native prefetch**: pinned CPU master 3,209.01 MiB, 2 × 534.84 MiB GPU slot ring, dedicated copy stream, CUDA events, per-block hooks, bounded queue; CUDA-event forward share ≈99.9% of step time on clean runs.
- **Closed-loop memory budget**: real 2→1→2→1 diagnostics; natural 2→1→2 in benchmark `run-01`; hard-breach→window 0→cleanup→fallback→recovery diagnostic; real `BudgetExceeded` slot-reservation rejection.
- **Recovery**: real denoise OOM and real VAE-decode OOM (160×120 retry, exact 720×480); persistent OOM → `FAILED_SAFE`; controlled pin failure → pageable + window 1 + synchronous copy (same 2-step hash); pressure/stall recovery.
- **Multi-prompt/seed quality**: 3 prompts × 3 seeds, 20 steps, 9 unique outputs; async vs sync pixel-identical; 10-step trial was overexposed and excluded.
- **Tests**: Rust 155/155 (fmt/clippy clean), C++ CTest 1/1 (149 checks), P0 pytest 510/510, P2 17/17, P3 14/14, P4 20/20; RC manifest and public payload checks. Release verification results are recorded in the release report and re-checked by the `release-checks` GitHub Actions workflow.
- **Bilingual docs**: English (default) + 中文 README; EN/ZH installation guide with model revision/hashes, environment check, quick start, 50-step demo, output verification and troubleshooting.
- **Real demo assets**: hero and GIF come from a real 50-step P4 output (GIF: 49 frames, 480×270, ≈8.3 FPS due to GIF timing quantisation; source 8 FPS). Architecture/memory charts are source/data visualisations with explicit caveats.

## Install in short

```powershell
# 1) Python 3.12 env with torch 2.15.0+cu132, diffusers 0.43.0, transformers 5.27.1,
#    accelerate 1.16.0, imageio-ffmpeg 0.8.2 (see docs/INSTALLATION.md)
# 2) Obtain ZhipuAI/CogVideoX-2b @ 1b63d61df97fdc0adcb6adb307db5ea28d9e0b47 (not included)
# 3) Choose a repo root <repo> with this repository's contents
cd <repo>
.\scripts\check_environment.ps1
.\scripts\run_demo.ps1 -Steps 2
.\scripts\run_demo.ps1 -Steps 50
```

The 2-step demo prepares prompt embeddings on CPU automatically (~64 s, ~10 GB RAM) if they are absent. Outputs go to `p4/outputs/demo-<timestamp>/run-01/` and are gitignored. See `docs/INSTALLATION.md` for full details and troubleshooting.

## Known limitations (summary)

- `<500 s` target not reached; P95/P50 nearest-rank target missed (1.158 vs 1.15).
- Ten-run benchmark used the 23:28:45 bytecode snapshot, not a byte-identical final-source 10×50 rerun; final-source short runs reproduce 2/3/4-step hashes. `window=0` clean final-code rerun missing; first hard-breach diagnostic's stale post-step decision fixed afterwards.
- External GPU contention is classified via a proxy, not attributed to processes; no valid same-session P2 C full control.
- Recovery scope is bounded (real allocator OOM at defined points, controlled pin failure; not real OS pin exhaustion, forward-mid OOM, cross-reboot or >10-run endurance). VAE-decode retry uses 160×120 tiles (PSNR 38.540 dB vs normal 2-step).
- Quality: 10-run outputs are one deterministic sample; 20-step matrix supports content robustness/parity, not quality superiority. Only CogVideoX-2B, one RTX 5050 8 GB, one resolution tested; Windows only.
- Third-party legal questions (GPL FFmpeg, NVIDIA CUDA, T5-XXL, model outputs) remain for users/owner; OpenVTA's Apache-2.0 does not cover them.

## Verification and provenance

- Public-facing files are listed in `release/RELEASE-MANIFEST.json` and `release/SHA256SUMS`; run `python scripts/verify_release.py` to check the release manifest, required license/notice files, links and images.
- A `.github/workflows/release-checks.yml` workflow runs the same pure-Python checks on push.
- **Line endings:** `.gitattributes` enforces LF for text files on every platform (PNG/GIF remain binary), so manifest hashes are byte-stable in CI and on Windows clones. If you edit files locally on Windows, keep `core.autocrlf=false` or re-normalise to LF before relying on the manifest hashes.
- The release includes only audited public material; internal audit reports, verification workspaces, fault-injection logs, GPU monitor traces, release-candidate evidence and model weights are **not** committed.
- The P5 public-presentation snapshot remains an immutable internal baseline; this release adds the Apache-2.0 license layer and updates license/status text accordingly.

## Contact

**Lei Meng** — Creator & Project Maintainer  
Email: [evangel2022@163.com](mailto:evangel2022@163.com)  
GitHub: https://github.com/evangel2022/OpenVTA

*Research software, provided “as is”, without warranty. See LICENSE.*
