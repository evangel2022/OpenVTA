#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""P4 / RC one-click environment check (read-only; no install, no GPU inference)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--prompt-embeds", default=None)
    ap.add_argument("--skip-gpu-query", action="store_true")
    args = ap.parse_args()
    model_default = ROOT / "p1" / "models" / "cogvideox-2b"
    if not model_default.exists() and (ROOT.parent / "p1" / "models" / "cogvideox-2b").exists():
        model_default = ROOT.parent / "p1" / "models" / "cogvideox-2b"
    model_dir = Path(args.model_dir) if args.model_dir else Path(os.environ.get("OPENVTA_MODEL_DIR", str(model_default)))
    prompt_default = ROOT / "p2" / "evidence" / "g2" / "prompt_embeds_negpos_fp16_v2.pt"
    if not prompt_default.exists() and (ROOT / "p4" / "evidence" / "prompts" / "p0" / "embeds.pt").exists():
        prompt_default = ROOT / "p4" / "evidence" / "prompts" / "p0" / "embeds.pt"
    if not prompt_default.exists() and (ROOT.parent / "p2" / "evidence" / "g2" / "prompt_embeds_negpos_fp16_v2.pt").exists():
        prompt_default = ROOT.parent / "p2" / "evidence" / "g2" / "prompt_embeds_negpos_fp16_v2.pt"
    prompt_embeds = Path(args.prompt_embeds) if args.prompt_embeds else Path(os.environ.get("OPENVTA_PROMPT_EMBEDS", str(prompt_default)))
    checks = []
    def add(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    add("python_version", sys.version_info[:2] == (3, 12), sys.version.split()[0] + " @ " + sys.executable)
    try:
        import torch
        add("torch_import", True, torch.__version__ + " cuda_build=" + str(torch.version.cuda))
        add("torch_cuda_available", bool(torch.cuda.is_available()), f"available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            add("gpu_name", "RTX 5050" in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0))
            total = torch.cuda.get_device_properties(0).total_memory / 2**20
            add("gpu_memory_ge_7gib", total >= 7000, f"{total:.1f} MiB")
            free, t = torch.cuda.mem_get_info(0)
            add("gpu_current_free_mib", True, f"free={free/2**20:.1f} MiB / total={t/2**20:.1f} MiB")
        for mod in ("diffusers", "transformers", "accelerate", "safetensors", "imageio_ffmpeg", "psutil", "PIL"):
            try:
                m = __import__(mod)
                add("import_" + mod, True, getattr(m, "__version__", "ok"))
            except Exception as exc:
                add("import_" + mod, False, f"{type(exc).__name__}: {exc}")
    except Exception as exc:
        add("torch_import", False, f"{type(exc).__name__}: {exc}")
    required = ["model_index.json", "transformer/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors", "text_encoder/model.safetensors.index.json", "scheduler/scheduler_config.json", "tokenizer/spiece.model"]
    missing = [x for x in required if not (model_dir / x).exists()]
    add("model_dir_present", len(missing) == 0, f"{model_dir} missing={missing}")
    add("prompt_embeds_present", prompt_embeds.exists(), str(prompt_embeds) + (" (optional here; prepared by run_demo/prepare_prompts)" if not prompt_embeds.exists() else ""))
    try:
        cuda = shutil.which("nvidia-smi") is not None
        add("nvidia_smi_on_path", cuda, "found" if cuda else "not found (optional; torch query above is authoritative)")
        if cuda and not args.skip_gpu_query:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,memory.free", "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
            add("nvidia_smi_query", r.returncode == 0, r.stdout.strip() or r.stderr.strip()[:200])
    except Exception as exc:
        add("nvidia_smi_query", False, f"{type(exc).__name__}: {exc}")
    add("git_dir_absent_or_untouched", True, f".git exists={(ROOT / '.git').exists()} (P4 never writes git)")
    all_ok = all(c["ok"] for c in checks if c["name"] not in ("nvidia_smi_on_path", "prompt_embeds_present"))
    rec = {"schema_version": 2, "task": "OPENVTA-P5-PUBLIC-PRESENTATION-001 (public check wrapper)", "checked_at": datetime.now().astimezone().isoformat(), "root": str(ROOT), "model_dir": str(model_dir), "prompt_embeds": str(prompt_embeds), "host": {"platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count()}, "checks": checks, "all_required_ok": all_ok}
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    for c in checks:
        print(("[ OK ] " if c["ok"] else "[FAIL] ") + c["name"] + ": " + c["detail"])
    print(json.dumps({"all_required_ok": all_ok, "checks": len(checks)}, ensure_ascii=False))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
