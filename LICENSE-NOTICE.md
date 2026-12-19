# License Notice

**Copyright © 2026 Lei Meng.**

OpenVTA-owned source code, scripts, tests, configuration and documentation in this repository are licensed under the **Apache License, Version 2.0**.

- Full license text: [LICENSE](LICENSE) (unmodified Apache-2.0; also at https://www.apache.org/licenses/LICENSE-2.0)
- Attribution: [NOTICE](NOTICE)
- Third-party components, models and assets: [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)

This file is a summary notice; it does not replace `LICENSE` or `NOTICE`, and it does not relicense third-party material.

## Scope of the Apache-2.0 license

**Covered:** original OpenVTA code and documentation in this repository. Source files carry `SPDX-License-Identifier: Apache-2.0`; the Rust workspace declares `Apache-2.0` in its Cargo metadata. You may use, modify and distribute these files under Apache-2.0, including the patent grant, provided you comply with its notice/attribution and change-notification terms.

**Not covered / not bundled:**

- **Third-party dependencies** — installed separately by the user (e.g. PyTorch, diffusers, transformers, imageio-ffmpeg). Each keeps its own license.
- **imageio-ffmpeg's bundled FFmpeg** — GPL-3.0-or-later (`--enable-gpl --enable-version3`). Not distributed here. If you redistribute an environment containing it, comply with GPLv3; review before bundling.
- **NVIDIA CUDA/cuDNN** — included in PyTorch CUDA wheels under NVIDIA terms. Not bundled; install from official channels.
- **CogVideoX-2B weights** — not included; Apache-2.0 per the downloaded model repository, subject to its own README/terms. **T5-XXL** is inside that model; no separate local license file; review terms.
- **Model-derived outputs** — demo videos/frames/GIF and prompt embeddings are derived from the model; model terms may apply. Prompt embeddings are not shipped.
- **No trademark rights** beyond customary attribution; no warranty.

OpenVTA is an independent research project and is not affiliated with or endorsed by the model, library or hardware vendors named above.

*This notice is not legal advice. See `THIRD-PARTY-NOTICES.md` for the practical inventory.*
