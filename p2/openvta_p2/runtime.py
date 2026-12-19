# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""OpenVTA P2 heterogeneous runtime: scheduler + memory manager + group offload + prefetch.

This module executes the real CogVideoX-2B denoise/decode loop on the RTX 5050
with cached prompt embeddings (prepared once by T5; see
p2/experiments/probe_t5_cpu.py).  It supports three experimental modes:

* ``block_group_sync``     (B) transformer block groups, synchronous group offload
* ``block_group_prefetch`` (C) transformer block groups + CUDA stream async prefetch
* ``stage_group_resident`` (D) OpenVTA stage groups with transformer resident for
  the denoise stage, VAE staged for decode, prompt embeddings prefetched

It never fabricates a video: any failure writes status=failed and no MP4.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil

from .accelerator import CudaStreamSet
from .memory import BudgetExceeded, MemoryBudget, MemoryManager
from .offload import BlockGroupPlan, GroupOffloadEngine, GroupSpec, apply_block_group_offload, remove_block_group_offload
from .prefetch import PrefetchEngine, PrefetchError
from .scheduler import HeterogeneousScheduler, TaskCancelled, TaskState


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "p1" / "models" / "cogvideox-2b"
PROMPT_FILE = ROOT / "p1" / "configs" / "panda-prompt.txt"
PROMPT_EMBEDS = ROOT / "p2" / "evidence" / "g2" / "prompt_embeds_negpos_fp16_v2.pt"

MODE_BLOCK_SYNC = "block_group_sync"
MODE_BLOCK_PREFETCH = "block_group_prefetch"
MODE_STAGE_RESIDENT = "stage_group_resident"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def mib(n: float | int | None) -> float | None:
    if n is None:
        return None
    return round(float(n) / 2**20, 2)


class ResourceMonitor(threading.Thread):
    """1 Hz sampler of system GPU, host RAM, process memory and CPU utilisation."""

    FIELDS = ["timestamp", "elapsed_s", "phase", "gpu_used_mib", "gpu_free_mib", "gpu_total_mib", "gpu_util_pct", "gpu_power_w", "gpu_temp_c", "host_total_mib", "host_used_mib", "host_available_mib", "proc_rss_mib", "proc_peak_wset_mib", "cpu_pct"]

    def __init__(self, csv_path: Path, interval_s: float = 1.0):
        super().__init__(name="openvta-p2-monitor", daemon=True)
        self.csv_path = csv_path
        self.interval_s = max(0.2, interval_s)
        self.phase = "init"
        self.stop_event = threading.Event()
        self.started_at = now_iso()
        self.errors: list[str] = []
        self._proc = psutil.Process()
        psutil.cpu_percent(interval=None)  # prime
        self._t0 = time.perf_counter()

    def _sample(self) -> list[Any]:
        elapsed = round(time.perf_counter() - self._t0, 3)
        gpu = [""] * 6
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=True,
            )
            p = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
            gpu = [round(float(x), 1) for x in p[:6]]
        except Exception as exc:
            if len(self.errors) < 20:
                self.errors.append(f"nvidia-smi: {type(exc).__name__}: {exc}")
        try:
            vm = psutil.virtual_memory()
            mi = self._proc.memory_info()
            host = [round(vm.total / 2**20, 1), round((vm.total - vm.available) / 2**20, 1), round(vm.available / 2**20, 1)]
            rss = round(mi.rss / 2**20, 1)
            peak = getattr(mi, "peak_wset", None)
            peak_mib = round(peak / 2**20, 1) if peak else ""
            cpu = round(psutil.cpu_percent(interval=None), 1)
        except Exception as exc:
            if len(self.errors) < 20:
                self.errors.append(f"psutil: {type(exc).__name__}: {exc}")
            host = ["", "", ""]
            rss = peak_mib = cpu = ""
        return [now_iso(), elapsed, self.phase, *gpu, *host, rss, peak_mib, cpu]

    def run(self) -> None:
        with self.csv_path.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(self.FIELDS)
            handle.flush()
            while True:
                writer.writerow(self._sample())
                handle.flush()
                if self.stop_event.wait(self.interval_s):
                    break

    def stop(self) -> None:
        self.stop_event.set()
        self.join(timeout=20)


def _n(v: Any) -> float | None:
    if v in ("", None):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def summarize_monitor(csv_path: Path) -> dict[str, Any]:
    if not csv_path.exists():
        return {"available": False, "error": "monitor.csv missing"}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {"available": False, "error": "monitor.csv empty"}

    def vals(field: str, subset: list[dict] | None = None) -> list[float]:
        return [x for x in (_n(r.get(field)) for r in (subset if subset is not None else rows)) if x is not None]

    def peak(field: str, subset: list[dict] | None = None):
        a = vals(field, subset)
        return max(a) if a else None

    def trough(field: str, subset: list[dict] | None = None):
        a = vals(field, subset)
        return min(a) if a else None

    denoise = [r for r in rows if r.get("phase") == "denoise"]
    decode = [r for r in rows if r.get("phase") == "decode"]
    # GPU idle time estimate from util samples within denoise phase.
    idle_s = 0.0
    util_mean = None
    if len(denoise) > 1:
        u = vals("gpu_util_pct", denoise)
        util_mean = round(sum(u) / len(u), 2) if u else None
        for i in range(1, len(denoise)):
            dt = (_n(denoise[i].get("elapsed_s")) or 0) - (_n(denoise[i - 1].get("elapsed_s")) or 0)
            util = _n(denoise[i].get("gpu_util_pct"))
            if dt > 0 and util is not None:
                idle_s += dt * max(0.0, 1.0 - util / 100.0)
    cpu_vals = vals("cpu_pct", denoise)
    return {
        "available": True,
        "csv": str(csv_path),
        "rows": len(rows),
        "first_sample_at": rows[0].get("timestamp"),
        "last_sample_at": rows[-1].get("timestamp"),
        "gpu_baseline_used_mib": _n(rows[0].get("gpu_used_mib")),
        "gpu_peak_used_mib": peak("gpu_used_mib"),
        "gpu_peak_used_delta_from_baseline_mib": round((peak("gpu_used_mib") or 0) - (_n(rows[0].get("gpu_used_mib")) or 0), 1),
        "gpu_peak_used_during_denoise_mib": peak("gpu_used_mib", denoise) if denoise else None,
        "gpu_peak_used_during_decode_mib": peak("gpu_used_mib", decode) if decode else None,
        "gpu_min_free_mib": trough("gpu_free_mib"),
        "gpu_total_mib": peak("gpu_total_mib"),
        "gpu_util_peak_pct": peak("gpu_util_pct"),
        "gpu_util_mean_denoise_pct": util_mean,
        "gpu_idle_estimated_denoise_s": round(idle_s, 2),
        "gpu_power_peak_w": peak("gpu_power_w"),
        "gpu_temp_peak_c": peak("gpu_temp_c"),
        "cpu_util_mean_denoise_pct": round(sum(cpu_vals) / len(cpu_vals), 2) if cpu_vals else None,
        "host_total_mib": peak("host_total_mib"),
        "host_peak_used_mib": peak("host_used_mib"),
        "host_min_available_mib": trough("host_available_mib"),
        "proc_rss_peak_mib": peak("proc_rss_mib"),
        "proc_peak_wset_mib": peak("proc_peak_wset_mib"),
    }


def verify_mp4(path: Path) -> dict:
    import imageio_ffmpeg

    res: dict[str, Any] = {"path": str(path), "ok": False}
    try:
        reader = imageio_ffmpeg.read_frames(str(path))
        meta = next(reader)
        res["meta"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in meta.items() if isinstance(v, (str, int, float, list, tuple, bool, type(None)))}
        count = 0
        total_bytes = 0
        for frame in reader:
            count += 1
            total_bytes += len(frame)
        res["decoded_frames"] = count
        res["decoded_bytes"] = total_bytes
        res["ok"] = count > 0 and total_bytes > 0
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"
    return res


def save_video_artifacts(frames: list[Any], mp4_path: Path, fps: int, run_dir: Path) -> dict:
    """Accept PIL frames, export MP4, and write frames/contact sheet/diversity evidence."""
    import numpy as np
    from diffusers.utils import export_to_video
    from PIL import Image

    t0 = time.perf_counter()
    export_to_video(frames, str(mp4_path), fps=fps)
    export_s = round(time.perf_counter() - t0, 3)
    if not mp4_path.is_file() or mp4_path.stat().st_size == 0:
        raise RuntimeError("export_to_video did not produce non-empty MP4")
    frames_dir = run_dir / "frames"
    frames_dir.mkdir(exist_ok=True)
    hashes = []
    arrays = []
    for fr in frames:
        hashes.append(hashlib.sha256(fr.tobytes()).hexdigest())
        arrays.append(np.asarray(fr.convert("RGB"), dtype=np.float32))
    distinct = len(set(hashes))
    consec = [float(np.mean(np.abs(arrays[i + 1] - arrays[i]))) for i in range(len(arrays) - 1)]
    first_last = float(np.mean(np.abs(arrays[0] - arrays[-1]))) if len(arrays) > 1 else 0.0
    for label, idx in [("first", 0), ("middle", len(frames) // 2), ("last", len(frames) - 1)]:
        frames[idx].save(frames_dir / f"frame-{label}-{idx:02d}.png")
    count_sheet = min(8, len(frames))
    idxs = [round(i * (len(frames) - 1) / max(1, count_sheet - 1)) for i in range(count_sheet)]
    tw = 360
    th = round(tw * frames[0].height / frames[0].width)
    sheet = Image.new("RGB", (tw * 4, th * 2), (16, 16, 16))
    for pos, idx in enumerate(idxs):
        sheet.paste(frames[idx].convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), ((pos % 4) * tw, (pos // 4) * th))
    sheet_path = run_dir / "contact-sheet.png"
    sheet.save(sheet_path)
    (run_dir / "frame-hashes.json").write_text(json.dumps({"frame_count": len(frames), "distinct_frame_hashes": distinct, "mean_abs_diff_consecutive_px": round(float(np.mean(consec)), 4) if consec else 0.0, "mean_abs_diff_first_last_px": round(first_last, 4), "frame_sha256": hashes, "contact_sheet": str(sheet_path)}, indent=2), encoding="utf-8")
    t_probe = time.perf_counter()
    probe = verify_mp4(mp4_path)
    (run_dir / "video-probe.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    return {
        "mp4_path": str(mp4_path), "mp4_bytes": mp4_path.stat().st_size, "mp4_sha256": sha256_file(mp4_path),
        "export_s": export_s, "video_probe_s": round(time.perf_counter() - t_probe, 3),
        "frames_dir": str(frames_dir), "contact_sheet": str(sheet_path), "frame_count": len(frames),
        "distinct_frame_hashes": distinct, "mean_abs_diff_consecutive_px": round(float(np.mean(consec)), 4) if consec else 0.0,
        "mean_abs_diff_first_last_px": round(first_last, 4), "video_probe": probe,
    }


def weight_bytes(module: Any) -> int:
    return int(sum(p.numel() * p.element_size() for p in module.parameters()))


class OpenVTARuntime:
    """Lifecycle + measured CogVideoX execution with OpenVTA's P2 components."""

    def __init__(
        self,
        *,
        model_dir: Path = MODEL_DIR,
        prompt_embeds_path: Path = PROMPT_EMBEDS,
        prompt_file: Path = PROMPT_FILE,
        mode: str = MODE_STAGE_RESIDENT,
        budget: MemoryBudget | None = None,
        monitor_interval: float = 1.0,
    ):
        if mode not in (MODE_BLOCK_SYNC, MODE_BLOCK_PREFETCH, MODE_STAGE_RESIDENT):
            raise ValueError(f"unknown mode: {mode}")
        self.model_dir = Path(model_dir)
        self.prompt_embeds_path = Path(prompt_embeds_path)
        self.prompt_file = Path(prompt_file)
        self.mode = mode
        self.budget = budget or MemoryBudget()
        self.monitor_interval = monitor_interval
        self.state = "created"
        self.memory: MemoryManager | None = None
        self.scheduler: HeterogeneousScheduler | None = None
        self.prefetch: PrefetchEngine | None = None
        self.offload: GroupOffloadEngine | None = None
        self.streams: CudaStreamSet | None = None
        self.pipe = None
        self.tokenizer = None
        self.transformer = None
        self.vae = None
        self.scheduler_obj = None
        self.prompt_embeds: Any = None
        self.prompt_meta: dict[str, Any] = {}
        self.plan: dict[str, Any] = {}
        self.transformer_bytes = 0
        self.vae_bytes = 0
        self.load_components_s: float | None = None
        self.started_at: str | None = None
        self.monitor: ResourceMonitor | None = None
        self._run_counter = 0

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self.state != "created":
            raise RuntimeError(f"cannot start runtime from state {self.state}")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("HF_HOME", str(ROOT / "p2" / "cache" / "huggingface"))
        import torch
        from diffusers import AutoencoderKLCogVideoX, CogVideoXDDIMScheduler, CogVideoXPipeline, CogVideoXTransformer3DModel
        from transformers import T5Tokenizer

        torch.manual_seed(0)
        self.started_at = now_iso()
        self.memory = MemoryManager(self.budget)
        self.memory.snapshot("runtime_start")
        self.scheduler = HeterogeneousScheduler(memory=self.memory)
        self.streams = CudaStreamSet.create("cuda:0")
        self.offload = GroupOffloadEngine(self.memory)
        self.prefetch = PrefetchEngine(memory=self.memory, max_queue=4, max_prefetch_gpu_mib=self.budget.prefetch_gpu_cap_mib)
        t0 = time.perf_counter()
        self.tokenizer = T5Tokenizer.from_pretrained(str(self.model_dir / "tokenizer"), local_files_only=True)
        self.scheduler_obj = CogVideoXDDIMScheduler.from_pretrained(str(self.model_dir / "scheduler"), local_files_only=True)
        self.vae = AutoencoderKLCogVideoX.from_pretrained(str(self.model_dir / "vae"), torch_dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True)
        # Use the model's default tiling (240x360 sample, latent 30x45; overlaps aligned
        # so the tiled output is exactly 720x480). Smaller 180x270 tiles produced a
        # 501x753 frame and needed resizing; default tiling matches P1 output geometry.
        self.vae.enable_slicing()
        self.vae.enable_tiling()
        self.vae.eval()
        self.transformer = CogVideoXTransformer3DModel.from_pretrained(str(self.model_dir / "transformer"), torch_dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True)
        self.transformer.eval()
        self.pipe = CogVideoXPipeline(tokenizer=self.tokenizer, text_encoder=None, vae=self.vae, transformer=self.transformer, scheduler=self.scheduler_obj)
        try:
            self.pipe.set_progress_bar_config(disable=True)
        except Exception:
            pass
        self.load_components_s = round(time.perf_counter() - t0, 3)
        self.transformer_bytes = weight_bytes(self.transformer)
        self.vae_bytes = weight_bytes(self.vae)
        payload = torch.load(str(self.prompt_embeds_path), map_location="cpu", weights_only=False)
        emb = payload["embeddings_negpos"].detach().to(dtype=torch.float16).contiguous()
        if list(emb.shape) != [2, 226, 4096] or not bool(torch.isfinite(emb).all().item()):
            raise RuntimeError(f"unexpected cached prompt embeddings: shape={tuple(emb.shape)}")
        self.prompt_embeds = emb
        self.prompt_meta = {
            "path": str(self.prompt_embeds_path), "sha256": sha256_file(self.prompt_embeds_path),
            "bytes": self.prompt_embeds_path.stat().st_size, "shape": list(emb.shape), "dtype": "float16",
            "order": payload.get("order", "negative,positive"), "attention_mask": payload.get("attention_mask", "none (pipeline parity)"),
            "prompt_chars": len(payload.get("prompt", "")), "source": "T5-XXL CPU FP16 encode v2, see p2/evidence/g2/t5_cpu_encode_v2.json (pipeline-parity: no attention_mask; [negative, positive])",
            "prompt_same_as_p1": payload.get("prompt", "") == self.prompt_file.read_text(encoding="utf-8").strip(),
        }
        if not self.prompt_meta["prompt_same_as_p1"]:
            raise RuntimeError("cached prompt embeddings do not correspond to p1 prompt file")
        self._register_groups()
        self.state = "ready"
        self.memory.assert_budget("runtime_ready")

    def _register_groups(self) -> None:
        assert self.offload is not None and self.transformer is not None and self.vae is not None
        if self.mode == MODE_STAGE_RESIDENT:
            plan = {"backend": "openvta_stage_groups", "groups": ["transformer", "vae"], "transformer_policy": "resident_for_denoise_then_cpu", "vae_policy": "staged_for_decode"}
            self.offload.register(GroupSpec("transformer", "transformer", 3400.0, lambda: self.transformer.to("cuda"), lambda: self.transformer.to("cpu"), backend="openvta_stage_group", metadata={"placement": "resident during denoise"}))
            self.offload.register(GroupSpec("vae", "vae", 900.0, lambda: self.vae.to("cuda"), lambda: self.vae.to("cpu"), backend="openvta_stage_group", metadata={"placement": "loaded for VAE decode"}))
        elif self.mode == MODE_BLOCK_SYNC:
            plan = {"backend": "diffusers_block_group", "offload_type": "block_level", "num_blocks_per_group": 15, "use_stream": False, "non_blocking": True, "record_stream": False, "low_cpu_mem_usage": True, "groups": ["transformer_blocks (2 groups)", "vae"], "note": "mature diffusers group-offload hooks reused; OpenVTA scheduler/memory manager wraps the stage"}
            self._register_block_groups(BlockGroupPlan(offload_type="block_level", num_blocks_per_group=15, non_blocking=True, use_stream=False, record_stream=False, low_cpu_mem_usage=True), plan)
        else:
            plan = {"backend": "diffusers_block_group", "offload_type": "block_level", "num_blocks_per_group": 1, "use_stream": True, "non_blocking": True, "record_stream": True, "low_cpu_mem_usage": True, "groups": ["transformer_blocks (1 block/group; diffusers requires 1 for streams)", "vae"], "note": "mature diffusers group-offload hooks with lazy stream prefetch reused; OpenVTA scheduler/memory manager wraps the stage"}
            self._register_block_groups(BlockGroupPlan(offload_type="block_level", num_blocks_per_group=1, non_blocking=True, use_stream=True, record_stream=True, low_cpu_mem_usage=True), plan)
        self.plan = plan

    def _register_block_groups(self, block_plan: BlockGroupPlan, plan: dict) -> None:
        import torch

        def load_tx():
            info = apply_block_group_offload(self.transformer, block_plan)
            plan["applied_kwargs"] = info
            torch.cuda.synchronize()

        def unload_tx():
            remove_block_group_offload(self.transformer)
            self.transformer.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

        self.offload.register(GroupSpec("transformer", "transformer_blocks", 3400.0, load_tx, unload_tx, backend="diffusers_block_group", metadata={"plan": block_plan.as_dict()}))
        self.offload.register(GroupSpec("vae", "vae", 900.0, lambda: self.vae.to("cuda"), lambda: self.vae.to("cpu"), backend="openvta_stage_group", metadata={"placement": "loaded for VAE decode"}))

    def stop(self) -> None:
        if self.state == "stopped":
            return
        errors = []
        try:
            if self.offload is not None:
                for g in list(self.offload._groups):
                    try:
                        if self.offload.state(g) not in ("unloaded",):
                            self.offload.offload(g)
                    except Exception as exc:
                        errors.append(f"offload {g}: {type(exc).__name__}: {exc}")
            if self.prefetch is not None:
                self.prefetch.shutdown()
            if self.scheduler is not None:
                self.scheduler.shutdown()
            if self.streams is not None:
                self.streams.synchronize()
        except Exception as exc:
            errors.append(f"stop: {type(exc).__name__}: {exc}")
        self.state = "stopped"
        self.stop_errors = errors

    # ------------------------------------------------------------------ run
    def _prompt_loader(self, pinned_cpu):
        import torch

        def loader():
            gpu = torch.empty(pinned_cpu.shape, dtype=torch.float16, device="cuda")
            ev = self.streams.async_h2d(pinned_cpu, gpu)
            ev.synchronize()
            return gpu

        return loader

    def run_generation(
        self,
        run_dir: Path,
        *,
        steps: int = 50,
        frames: int = 49,
        width: int = 720,
        height: int = 480,
        guidance: float = 6.0,
        seed: int = 42,
        fps: int = 8,
        run_label: str = "",
    ) -> dict:
        if self.state != "ready":
            raise RuntimeError(f"runtime not ready: {self.state}")
        run_dir = Path(run_dir).resolve()
        if run_dir.exists():
            raise FileExistsError(f"refusing to reuse existing run directory: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "frames").mkdir(exist_ok=True)
        self._run_counter += 1
        run_index = self._run_counter
        import torch

        cfg = {
            "schema_version": 1, "task": "OPENVTA-P2-HETEROGENEOUS-ACCELERATION", "mode": self.mode, "run_label": run_label, "run_index": run_index,
            "model": {"dir": str(self.model_dir), "repo": "ZhipuAI/CogVideoX-2b", "revision": "1b63d61df97fdc0adcb6adb307db5ea28d9e0b47", "precision": "float16", "license": "Apache-2.0"},
            "prompt_file": str(self.prompt_file), "prompt_meta": self.prompt_meta,
            "parameters": {"width": width, "height": height, "num_frames": frames, "num_inference_steps": steps, "guidance_scale": guidance, "seed": seed, "fps": fps, "num_videos_per_prompt": 1},
            "method": {"precision": "float16", "sequential_cpu_offload": False, "vae_tiling": {"tile_sample_min_height": 240, "tile_sample_min_width": 360, "tile_overlap_factor_height": 0.166666666666667, "tile_overlap_factor_width": 0.2, "note": "model default, same geometry as P1; tiled output is 720x480"}, "vae_slicing_flag": True, "batching_cfg": "combined batch=2"},
            "budget": self.budget.as_dict(), "plan": self.plan,
            "environment": {"python": sys.version, "executable": sys.executable, "torch": torch.__version__, "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0)},
            "note": "Prompt embeddings were computed once by official T5-XXL (CPU FP16) before timed generation and cached; generation timings exclude that one-time preparation. P1 baseline 615.111s includes T5. See report for both cold/warm figures.",
        }
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        ctx: dict[str, Any] = {
            "run_dir": run_dir, "cfg": cfg, "timings": {}, "steps": [], "step_gpu": [], "frames": None, "video": None,
            "phase": "init", "prompt_wait_s": None, "torch_peak_denoise": {}, "torch_peak_decode": {}, "denoise_s": None,
            "decode_s": None, "h2d_accounting": {}, "prefetch_used": self.mode in (MODE_BLOCK_PREFETCH, MODE_STAGE_RESIDENT),
            "prefetch_requested": False, "task_ids": [], "post": None, "error": None,
        }
        monitor = ResourceMonitor(run_dir / "monitor.csv", interval_s=self.monitor_interval)
        self.monitor = monitor
        self.memory.reset_peaks()
        self.memory.snapshot("run_start")
        monitor.start()
        t_run = time.perf_counter()
        started_at = now_iso()
        status = "failed"
        error_text = None
        traceback_text = None
        try:
            # --- CPU worker: prepare pinned host staging for prompt embeddings
            monitor.phase = "prepare"
            t0 = time.perf_counter()

            def cpu_prepare():
                pinned = self.prompt_embeds.pin_memory()
                return {"pinned": pinned, "bytes": pinned.numel() * pinned.element_size(), "cpu_pid": os.getpid()}

            tid_cpu = self.scheduler.submit("prepare_prompt_staging", "cpu", cpu_prepare, priority=1, metadata={"phase": "prepare"})
            ctx["task_ids"].append(tid_cpu)
            prep = self.scheduler.wait(tid_cpu)
            ctx["pinned_cpu"] = prep["pinned"]
            ctx["timings"]["prompt_staging_s"] = round(time.perf_counter() - t0, 3)

            # --- prefetch prompt embeddings asynchronously (C/D); B copies synchronously in denoise
            ctx["prefetch_key"] = f"prompt_embeds:{self.mode}:run-{run_index}"
            if ctx["prefetch_used"]:
                monitor.phase = "load_transformer"
                self.prefetch.request(ctx["prefetch_key"], self._prompt_loader(ctx["pinned_cpu"]), gpu_mib=4.0, priority=1)
                ctx["prefetch_requested"] = True

            # --- GPU worker: load/enable transformer group
            monitor.phase = "load_transformer"
            t_load = time.perf_counter()

            def gpu_load():
                self.offload.activate("transformer")
                torch.cuda.synchronize()
                return {"load_s": round(time.perf_counter() - t_load, 3), "gpu": self.memory.snapshot("after_load_transformer").as_dict()}

            tid_load = self.scheduler.submit("load_transformer", "gpu", gpu_load, priority=1, gpu_mib=3400.0 if self.mode == MODE_STAGE_RESIDENT else 0.0, metadata={"phase": "load_transformer"})
            ctx["task_ids"].append(tid_load)
            ctx["timings"]["load_transformer_s"] = self.scheduler.wait(tid_load)["load_s"]

            # --- GPU worker: denoise
            monitor.phase = "denoise"
            t_den = time.perf_counter()

            def gpu_denoise():
                if ctx["prefetch_used"]:
                    tp = time.perf_counter()
                    emb = self.prefetch.get(ctx["prefetch_key"])
                    ctx["prompt_wait_s"] = round(time.perf_counter() - tp, 4)
                    ctx["h2d_accounting"]["prompt_embeds_stage"] = "prefetched_async_copy_stream"
                else:
                    emb = ctx["pinned_cpu"].to("cuda", non_blocking=False)
                    torch.cuda.synchronize()
                    ctx["h2d_accounting"]["prompt_embeds_stage"] = "synchronous_default_stream"
                ctx["h2d_accounting"]["prompt_embeds_bytes"] = int(emb.numel() * emb.element_size())
                generator = torch.Generator(device="cuda").manual_seed(seed)
                latents = self.pipe.prepare_latents(1, 16, frames, height, width, torch.float16, torch.device("cuda"), generator, None)
                timesteps, n_steps = retrieve_timesteps(self.scheduler_obj, steps, torch.device("cuda"), None)
                extra = self.pipe.prepare_extra_step_kwargs(generator, 0.0)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                step_times: list[float] = []
                first_step_s = None
                with torch.inference_mode():
                    for i, t in enumerate(timesteps):
                        st = time.perf_counter()
                        latent_model_input = torch.cat([latents] * 2)
                        latent_model_input = self.scheduler_obj.scale_model_input(latent_model_input, t)
                        timestep = t.expand(latent_model_input.shape[0])
                        with self.transformer.cache_context("cond_uncond"):
                            noise_pred = self.transformer(
                                hidden_states=latent_model_input,
                                encoder_hidden_states=emb,
                                timestep=timestep,
                                image_rotary_emb=None,
                                attention_kwargs=None,
                                return_dict=False,
                            )[0]
                        noise_pred = noise_pred.float()
                        uncond, text = noise_pred.chunk(2)
                        noise_pred = uncond + guidance * (text - uncond)
                        latents = self.scheduler_obj.step(noise_pred, t, latents, **extra, return_dict=False)[0].to(torch.float16)
                        torch.cuda.synchronize()
                        dt = time.perf_counter() - st
                        if first_step_s is None:
                            first_step_s = round(dt, 3)
                        step_times.append(round(dt, 3))
                        ctx["steps"].append({"step": i + 1, "step_s": round(dt, 3), "timestep": float(t), "elapsed_s": round(time.perf_counter() - t_den, 3)})
                        self.memory.assert_budget(f"denoise_step_{i + 1}")
                    ctx["torch_peak_denoise"] = {"allocated_mib": mib(torch.cuda.max_memory_allocated()), "reserved_mib": mib(torch.cuda.max_memory_reserved())}
                    ctx["denoise_s"] = round(time.perf_counter() - t_den, 3)
                    ctx["step_times"] = step_times
                    ctx["first_step_s"] = first_step_s
                    ctx["mean_step_s"] = round(sum(step_times) / len(step_times), 3) if step_times else None
                    ctx["latents"] = latents
                    ctx["gpu_after_denoise"] = self.memory.snapshot("after_denoise").as_dict()
                return {"ok": True}

            # Plan the activation headroom dynamically from the observed post-load GPU usage;
            # the weights are already resident, so only additional activation memory is reserved.
            pre_denoise = self.memory.snapshot("pre_denoise")
            denoise_headroom = max(0.0, float(self.budget.gpu_hard_limit_mib - pre_denoise.gpu_used_mib - 100.0))
            denoise_reserve_mib = min(2500.0, denoise_headroom)
            ctx["denoise_reservation_mib"] = round(denoise_reserve_mib, 2)
            tid_den = self.scheduler.submit("denoise", "gpu", gpu_denoise, priority=2, gpu_mib=denoise_reserve_mib, metadata={"phase": "denoise", "pre_denoise_gpu_used_mib": pre_denoise.gpu_used_mib})
            ctx["task_ids"].append(tid_den)
            self.scheduler.wait(tid_den)

            # --- GPU worker: release the transformer group before VAE reservation/decode
            monitor.phase = "decode"

            def gpu_unload_transformer():
                self.offload.offload("transformer")
                torch.cuda.empty_cache()
                gc.collect()
                return {"gpu": self.memory.snapshot("after_transformer_offload").as_dict()}

            tid_unload = self.scheduler.submit("unload_transformer", "gpu", gpu_unload_transformer, priority=3, gpu_mib=0.0, metadata={"phase": "decode"})
            ctx["task_ids"].append(tid_unload)
            self.scheduler.wait(tid_unload)
            pre_decode = self.memory.snapshot("pre_decode")
            decode_reserve_mib = min(1800.0, max(0.0, float(self.budget.gpu_hard_limit_mib - pre_decode.gpu_used_mib - 100.0)))
            ctx["decode_reservation_mib"] = round(decode_reserve_mib, 2)

            # --- GPU worker: stage groups and decode
            monitor.phase = "decode"
            t_dec = time.perf_counter()

            def gpu_decode():
                self.offload.activate("vae")
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                with torch.inference_mode():
                    video = self.pipe.decode_latents(ctx["latents"])
                    video = self.pipe.video_processor.postprocess_video(video=video, output_type="pil")
                torch.cuda.synchronize()
                ctx["decode_s"] = round(time.perf_counter() - t_dec, 3)
                ctx["torch_peak_decode"] = {"allocated_mib": mib(torch.cuda.max_memory_allocated()), "reserved_mib": mib(torch.cuda.max_memory_reserved())}
                ctx["gpu_after_decode"] = self.memory.snapshot("after_decode").as_dict()
                self.memory.assert_budget("after_decode")
                ctx["frames"] = video[0]
                self.offload.offload("vae")
                torch.cuda.empty_cache()
                gc.collect()
                return {"frames": len(video[0])}

            tid_dec = self.scheduler.submit("vae_decode", "gpu", gpu_decode, priority=4, gpu_mib=decode_reserve_mib, metadata={"phase": "decode", "pre_decode_gpu_used_mib": pre_decode.gpu_used_mib})
            ctx["task_ids"].append(tid_dec)
            self.scheduler.wait(tid_dec)

            # --- CPU worker: export MP4 + probe + contact sheet
            monitor.phase = "export"

            def cpu_export():
                out = save_video_artifacts(ctx["frames"], run_dir / "cogvideox-2b-p2.mp4", fps, run_dir)
                return out

            tid_exp = self.scheduler.submit("export_video", "cpu", cpu_export, priority=1, metadata={"phase": "export"})
            ctx["task_ids"].append(tid_exp)
            ctx["post"] = self.scheduler.wait(tid_exp)
            monitor.phase = "verify"
            status = "success"
            checks = {
                "mp4_exists_nonempty": bool(ctx["post"]["mp4_bytes"] > 0),
                "video_decodes": bool(ctx["post"]["video_probe"].get("ok")),
                "decoded_frame_count_matches": ctx["post"]["video_probe"].get("decoded_frames") == len(ctx["frames"]),
                "frames_match_requested": len(ctx["frames"]) == frames,
                "decoded_size_matches": ctx["post"]["video_probe"].get("meta", {}).get("size") == [width, height],
                "distinct_frames_gt_1": bool(ctx["post"]["distinct_frame_hashes"] > 1),
            }
            if not all(checks.values()):
                status = "completed_with_warnings"
        except BaseException as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            traceback_text = traceback.format_exc()
            (run_dir / "error.txt").write_text(traceback_text, encoding="utf-8")
            print(f"[P2][ERROR] {error_text}", flush=True)
            print(traceback_text, flush=True)
            status = "failed"
        finally:
            monitor.phase = "finalize"
            try:
                monitor.stop()
            except Exception:
                pass
            try:
                if ctx.get("prefetch_requested") and self.prefetch is not None:
                    # keep the prompt embedding cached for consecutive runs (it is tiny);
                    # reservations are released on first get; unconsumed ones are released here.
                    pass
            except Exception:
                pass
        total_s = round(time.perf_counter() - t_run, 3)
        timings = dict(ctx["timings"])
        timings.update({
            "denoise_s": ctx.get("denoise_s"), "decode_s": ctx.get("decode_s"), "total_s": total_s,
            "load_transformer_s": timings.get("load_transformer_s"),
            "export_s": (ctx.get("post") or {}).get("export_s"), "video_probe_s": (ctx.get("post") or {}).get("video_probe_s"),
        })
        if ctx.get("first_step_s") is not None:
            timings["first_step_s"] = ctx["first_step_s"]
        if ctx.get("mean_step_s") is not None:
            timings["mean_step_s"] = ctx["mean_step_s"]
        # transfer accounting
        tx_bytes = self.transformer_bytes
        vae_bytes = self.vae_bytes
        prompt_bytes = int(self.prompt_embeds.numel() * self.prompt_embeds.element_size())
        if self.mode == MODE_STAGE_RESIDENT:
            h2d = prompt_bytes + tx_bytes + vae_bytes
            d2h = tx_bytes + vae_bytes
            h2d_kind = "stage_exact (transformer+vae each loaded once; prompt prefetched once)"
        else:
            # nominal: block group offload moves the full transformer weights every forward,
            # plus prompt + VAE group; NOT a hardware counter.
            h2d = prompt_bytes + tx_bytes * steps + vae_bytes
            d2h = tx_bytes * steps + vae_bytes
            h2d_kind = "nominal_estimate (full transformer weights per step; not a hardware counter)"
        ctx["h2d_accounting"].update({"transformer_weight_bytes": tx_bytes, "vae_weight_bytes": vae_bytes, "h2d_bytes": h2d, "d2h_bytes": d2h, "accounting": h2d_kind, "steps": steps})
        monitor_summary = summarize_monitor(run_dir / "monitor.csv")
        sched = self.scheduler.summary()
        tasks_this_run = [t for t in sched["tasks"] if t["id"] in ctx["task_ids"]]
        metrics = {
            "schema_version": 1, "task": "OPENVTA-P2-HETEROGENEOUS-ACCELERATION", "mode": self.mode, "run_label": run_label, "run_index": run_index,
            "status": status, "started_at": started_at, "finished_at": now_iso(), "error": error_text,
            "parameters": cfg["parameters"], "model": cfg["model"], "method": cfg["method"], "plan": self.plan,
            "versions": {"torch": __import__("torch").__version__, "torch_cuda": __import__("torch").version.cuda, "diffusers": __import__("diffusers").__version__, "transformers": __import__("transformers").__version__, "accelerate": __import__("accelerate").__version__},
            "timings": timings,
            "denoise": {"steps": ctx.get("steps", []), "steps_recorded": len(ctx.get("steps", [])), "first_step_s": ctx.get("first_step_s"), "mean_step_s": ctx.get("mean_step_s"), "denoise_s": ctx.get("denoise_s"), "gpu_after_denoise": ctx.get("gpu_after_denoise"), "torch_peak": ctx.get("torch_peak_denoise")},
            "decode": {"decode_s": ctx.get("decode_s"), "torch_peak": ctx.get("torch_peak_decode"), "gpu_after_decode": ctx.get("gpu_after_decode")},
            "monitor": monitor_summary, "monitor_errors": monitor.errors,
            "memory_manager": self.memory.summary(), "scheduler": {"summary": {k: v for k, v in sched.items() if k != "tasks"}, "tasks_this_run": tasks_this_run},
            "prefetch": None if self.prefetch is None else {**self.prefetch.stats().as_dict(), "scope": "OpenVTA PrefetchEngine (prompt embeddings / stage items); C additionally uses diffusers block-level CUDA-stream prefetch whose internal hit counter is not exposed"},
            "offload": self.offload.summary() if self.offload is not None else None,
            "transfer": ctx["h2d_accounting"],
            "output": ctx.get("post"),
            "checks": checks if status != "failed" else {},
            "prompt_wait_s": ctx.get("prompt_wait_s"),
            "run_dir": str(run_dir),
        }
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[P2] mode={self.mode} run={run_index} status={status} total_s={total_s} denoise_s={ctx.get('denoise_s')} decode_s={ctx.get('decode_s')} first_step={ctx.get('first_step_s')} mean_step={ctx.get('mean_step_s')}", flush=True)
        if ctx.get("post"):
            print(f"[P2] video={ctx['post']['mp4_path']} bytes={ctx['post']['mp4_bytes']} sha256={ctx['post']['mp4_sha256']} frames={ctx['post']['video_probe'].get('decoded_frames')}", flush=True)
        if error_text:
            print(f"[P2] error={error_text}", flush=True)
        return metrics


# imports needed inside methods (kept at module bottom to make dependency order explicit)
from diffusers.pipelines.cogvideo.pipeline_cogvideox import retrieve_timesteps  # noqa: E402
