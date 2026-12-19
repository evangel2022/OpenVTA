#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""P4: encode the multi-prompt T5-XXL negative+positive embeddings on CPU (FP16).

Mirrors P2 v2 parity exactly: tokenizer(prompt, padding=max_length, max_length=226,
truncation=True, add_special_tokens=True); T5EncoderModel(input_ids) WITHOUT
attention_mask; [negative, positive] order; save float16 CPU tensor + metadata.
Prompt0 is re-encoded and compared against the P2 v2 cache to confirm parity.
Uses real T5 weights from p1/models/cogvideox-2b; no download, no GPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

import psutil
import torch
from transformers import T5EncoderModel, T5Tokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "p4" / "configs" / "prompts.json"
MODEL = Path(os.environ.get("OPENVTA_MODEL_DIR", str(ROOT / "p1" / "models" / "cogvideox-2b")))
if not MODEL.exists() and (ROOT.parent / "p1" / "models" / "cogvideox-2b").exists():
    MODEL = ROOT.parent / "p1" / "models" / "cogvideox-2b"
OUT = ROOT / "p4" / "evidence" / "prompts"
P2_V2 = ROOT.parent / "p2" / "evidence" / "g2" / "prompt_embeds_negpos_fp16_v2.pt"


def now_iso():
    return datetime.now().astimezone().isoformat()


def main() -> int:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("prompt*/embeds.pt"):
        raise SystemExit(f"refusing to overwrite existing {old}")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    t_all = time.perf_counter()
    tokenizer = T5Tokenizer.from_pretrained(str(MODEL / "tokenizer"), local_files_only=True)
    t0 = time.perf_counter()
    text_encoder = T5EncoderModel.from_pretrained(str(MODEL / "text_encoder"), torch_dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True)
    text_encoder.eval()
    load_s = round(time.perf_counter() - t0, 3)
    neg_tok = tokenizer("", padding="max_length", max_length=226, truncation=True, add_special_tokens=True, return_tensors="pt")
    with torch.inference_mode():
        t1 = time.perf_counter()
        neg = text_encoder(input_ids=neg_tok.input_ids)[0].detach().cpu()
        neg_s = round(time.perf_counter() - t1, 3)
    enc = []
    for p in cfg["prompts"]:
        path = ROOT / p["file"]
        prompt = path.read_text(encoding="utf-8").strip()
        tok = tokenizer(prompt, padding="max_length", max_length=226, truncation=True, add_special_tokens=True, return_tensors="pt")
        real_tokens = int(tokenizer(prompt, add_special_tokens=True, truncation=False, return_tensors="pt").input_ids.shape[1])
        with torch.inference_mode():
            t2 = time.perf_counter()
            pos = text_encoder(input_ids=tok.input_ids)[0].detach().cpu()
            fwd_s = round(time.perf_counter() - t2, 3)
        emb = torch.cat([neg, pos], dim=0).to(dtype=torch.float16).contiguous()
        outdir = OUT / p["id"]
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "prompt.txt").write_bytes(path.read_bytes())
        torch.save({"embeddings_negpos": emb, "prompt": prompt, "negative_prompt": "", "max_sequence_length": 226, "order": "negative,positive", "attention_mask": "none (pipeline parity)", "prompt_id": p["id"], "prompt_name": p["name"]}, outdir / "embeds.pt")
        rec = {
            "schema_version": 1, "prompt_id": p["id"], "name": p["name"], "source_prompt_file": p["file"],
            "prompt_chars": len(prompt), "real_prompt_tokens": real_tokens, "embedding_shape": list(emb.shape), "dtype": str(emb.dtype),
            "finite": bool(torch.isfinite(emb).all().item()), "order": "negative,positive", "attention_mask": "none (pipeline parity)",
            "load_s": load_s, "negative_forward_s": neg_s, "positive_forward_s": fwd_s,
            "embeds_bytes": (outdir / "embeds.pt").stat().st_size,
            "embeds_sha256": hashlib.sha256((outdir / "embeds.pt").read_bytes()).hexdigest(),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        }
        if p["id"] == "p0" and P2_V2.exists():
            old = torch.load(str(P2_V2), map_location="cpu", weights_only=False)["embeddings_negpos"].to(dtype=torch.float16).contiguous()
            rec["p2_v2_equal"] = bool(torch.equal(emb, old))
            rec["p2_v2_max_abs_diff"] = float((emb.float() - old.float()).abs().max().item())
            rec["p2_v2_sha256"] = hashlib.sha256(P2_V2.read_bytes()).hexdigest()
        (outdir / "t5.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        enc.append(rec)
        print(json.dumps({k: rec[k] for k in ("prompt_id", "name", "real_prompt_tokens", "positive_forward_s", "embeds_sha256")} | ({k: rec[k] for k in ("p2_v2_equal", "p2_v2_max_abs_diff")} if "p2_v2_equal" in rec else {}), ensure_ascii=False), flush=True)
    summary = {"schema_version": 1, "started_at": now_iso(), "total_s": round(time.perf_counter() - t_all, 3), "load_s": load_s, "negative_forward_s": neg_s, "prompts": enc, "host_available_end_mib": round(psutil.virtual_memory().available / 2**20, 1), "note": "T5-XXL CPU FP16 encode; one-time prep excluded from generation timings; prompt0 re-encoded and compared to P2 v2 cache."}
    (OUT / "encoding-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT / "encoding-summary.json", "total_s", summary["total_s"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
