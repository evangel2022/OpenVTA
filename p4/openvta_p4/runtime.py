# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""OpenVTA P4 runtime: native weight prefetch + closed-loop memory budget + recovery.

This is a new P3 runtime. It reuses audited P2 infrastructure (scheduler, CPU/GPU
workers, MemoryManager ledger, prompt PrefetchEngine, video helpers) without
modifying P2 files. The transformer block offload/prefetch path is native:
no diffusers group-offload hooks are used in the P4 native path.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
P2_DIR = ROOT / "p2"
P3_DIR = ROOT / "p3"
for _p in (str(P2_DIR), str(P3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from openvta_p2.accelerator import CudaStreamSet
from openvta_p2.memory import BudgetExceeded, MemoryBudget, MemoryManager
from openvta_p2.prefetch import PrefetchEngine
from openvta_p2.runtime import (
    MODEL_DIR, PROMPT_EMBEDS, PROMPT_FILE, ResourceMonitor, mib, now_iso, save_video_artifacts,
    sha256_file, summarize_monitor, verify_mp4, weight_bytes,
)
from openvta_p2.scheduler import HeterogeneousScheduler, TaskCancelled
from openvta_p2.workers import Worker

from openvta_p4.dynamic_memory import DynamicMemoryManager, DynamicMemoryPolicy, PressureLevel
from openvta_p4.native_prefetch import (
    NativeWeightPrefetchEngine, PrefetchPolicy, TransferManager,
)
from openvta_p4.recovery import RecoveryController, RecoveryState, StallDetector
from openvta_p4.memory_budget import BudgetClosedLoop
from openvta_p4.environment import classify_environment


class FailedSafeError(RuntimeError):
    """Raised when the recovery state machine reaches FAILED_SAFE."""


class OnlineResourceMonitor(ResourceMonitor):
    """P2 ResourceMonitor plus a last-row snapshot for online stall telemetry."""

    def __init__(self, csv_path: Path, interval_s: float = 1.0):
        super().__init__(csv_path, interval_s)
        self.last_row: list[Any] | None = None
        self.online_samples: list[dict] = []

    def _sample(self) -> list[Any]:
        row = super()._sample()
        self.last_row = row
        if len(self.online_samples) > 4000:
            self.online_samples = self.online_samples[-2000:]
        self.online_samples.append({
            "elapsed_s": row[1], "phase": row[2], "gpu_used_mib": row[3], "gpu_free_mib": row[4],
            "gpu_util_pct": row[6], "gpu_power_w": row[7], "gpu_temp_c": row[8],
            "host_available_mib": row[11],
        })
        return row

    def telemetry(self) -> dict:
        row = self.last_row
        if row is None:
            return {}
        return {
            "gpu_used_mib": row[3], "gpu_free_mib": row[4], "gpu_util_pct": row[6],
            "gpu_power_w": row[7], "gpu_temp_c": row[8], "host_available_mib": row[11],
        }


class P4Runtime:
    """Lifecycle + native-prefetch generation + recovery for CogVideoX-2B."""

    def __init__(
        self,
        *,
        model_dir: Path | None = None,
        prompt_embeds_path: Path | None = None,
        prompt_file: Path | None = None,
        dynamic_policy: DynamicMemoryPolicy | None = None,
        prefetch_policy: PrefetchPolicy | None = None,
        monitor_interval: float = 1.0,
        inject_pressure_step: int | None = None,
        inject_oom_step: int | None = None,
        inject_oom_persistent: bool = False,
        inject_stall_step: int | None = None,
        sync_only: bool = False,
        normal_window: int = 2,
        fallback_window: int = 1,
        allow_custom_prompt: bool = False,
        inject_decode_oom: bool = False,
        inject_decode_oom_persistent: bool = False,
        decode_fallback_tile: tuple[int, int] = (160, 120),
        inject_pin_failure: bool = False,
        decode_inject_fraction: float = 0.40,
        decode_inject_pad_mib: int = 1024,
    ):
        self.model_dir = Path(model_dir) if model_dir else Path(os.environ.get("OPENVTA_MODEL_DIR", str(MODEL_DIR)))
        self.prompt_embeds_path = Path(prompt_embeds_path) if prompt_embeds_path else Path(os.environ.get("OPENVTA_PROMPT_EMBEDS", str(PROMPT_EMBEDS)))
        self.prompt_file = Path(prompt_file) if prompt_file else Path(os.environ.get("OPENVTA_PROMPT_FILE", str(PROMPT_FILE)))
        self.dynamic_policy = dynamic_policy or DynamicMemoryPolicy()
        self.prefetch_policy = prefetch_policy or PrefetchPolicy(window=normal_window)
        self.monitor_interval = monitor_interval
        self.inject_pressure_step = inject_pressure_step
        self.inject_oom_step = inject_oom_step
        self.inject_oom_persistent = inject_oom_persistent
        self.inject_stall_step = inject_stall_step
        self.sync_only = bool(sync_only)
        self.normal_window = 1 if sync_only else int(normal_window)
        self.fallback_window = int(fallback_window)
        self.allow_custom_prompt = bool(allow_custom_prompt)
        self.inject_decode_oom = bool(inject_decode_oom)
        self.inject_decode_oom_persistent = bool(inject_decode_oom_persistent)
        self.decode_fallback_tile = tuple(int(x) for x in decode_fallback_tile)
        self.inject_pin_failure = bool(inject_pin_failure)
        self.decode_inject_fraction = float(decode_inject_fraction)
        self.decode_inject_pad_mib = int(decode_inject_pad_mib)
        self.pin_info: dict[str, Any] = {}
        self.budget: BudgetClosedLoop | None = None
        self.nonblock_gpu_mib = 0.0
        self._decode_tile_current: tuple[int, int] = (160, 240)
        self.state = "created"
        self.dm: DynamicMemoryManager | None = None
        self.scheduler: HeterogeneousScheduler | None = None
        self.prompt_prefetch: PrefetchEngine | None = None
        self.streams: CudaStreamSet | None = None
        self.engine: NativeWeightPrefetchEngine | None = None
        self.pipe = None
        self.tokenizer = None
        self.transformer = None
        self.vae = None
        self.scheduler_obj = None
        self.prompt_embeds = None
        self.prompt_meta: dict[str, Any] = {}
        self.setup: dict[str, Any] = {}
        self.pinned_reservation = None
        self._run_counter = 0
        self.monitor: OnlineResourceMonitor | None = None
        self.recovery_summary: dict | None = None
        self._recovery_window_changes: list[dict] = []
        if self.sync_only:
            self.dynamic_policy.normal_window = 1
            self.dynamic_policy.pressure_window = 1

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> dict:
        if self.state != "created":
            raise RuntimeError(f"cannot start P4Runtime from state {self.state}")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("HF_HOME", str(ROOT / "p3" / "cache" / "huggingface"))
        from diffusers import AutoencoderKLCogVideoX, CogVideoXDDIMScheduler, CogVideoXPipeline, CogVideoXTransformer3DModel
        from transformers import T5Tokenizer

        torch.manual_seed(0)
        t_all = time.perf_counter()
        self.started_at = now_iso()
        self.dm = DynamicMemoryManager(self.dynamic_policy)
        self.dm.observe("runtime_before_setup")
        self.scheduler = HeterogeneousScheduler(memory=self.dm.ledger)
        self.streams = CudaStreamSet.create("cuda:0")
        self.prompt_prefetch = PrefetchEngine(memory=self.dm.ledger, max_queue=4, max_prefetch_gpu_mib=512.0, name="openvta-p3-prompt-prefetch")
        # Load all components on CPU; T5 is not loaded (cached v2 prompt embeddings reused).
        t0 = time.perf_counter()
        self.tokenizer = T5Tokenizer.from_pretrained(str(self.model_dir / "tokenizer"), local_files_only=True)
        self.scheduler_obj = CogVideoXDDIMScheduler.from_pretrained(str(self.model_dir / "scheduler"), local_files_only=True)
        self.vae = AutoencoderKLCogVideoX.from_pretrained(str(self.model_dir / "vae"), torch_dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True)
        self.vae.enable_slicing()
        # P3 calibrated VAE tiling: 160x240 sample tiles with 0.15/0.20 overlap
        # produce exactly 720x480 output while cutting decode peak vs the 240x360
        # default (probe: 32.65 s / ~4.6 GB system used vs 54.1 s / 7.72 GB default).
        self.vae.enable_tiling(tile_sample_min_height=160, tile_sample_min_width=240, tile_overlap_factor_height=0.15, tile_overlap_factor_width=0.2)
        self.vae.eval()
        self.transformer = CogVideoXTransformer3DModel.from_pretrained(str(self.model_dir / "transformer"), torch_dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True)
        self.transformer.eval()
        self.pipe = CogVideoXPipeline(tokenizer=self.tokenizer, text_encoder=None, vae=self.vae, transformer=self.transformer, scheduler=self.scheduler_obj)
        try:
            self.pipe.set_progress_bar_config(disable=True)
        except Exception:
            pass
        self.setup["load_components_s"] = round(time.perf_counter() - t0, 3)
        # Move only non-block transformer modules to GPU (21.6 MiB); blocks are pinned on host.
        t_nb = time.perf_counter()
        for name, child in self.transformer.named_children():
            if name == "transformer_blocks":
                continue
            child.to("cuda")
        self.nonblock_gpu_mib = round(
            (sum(p.numel() * p.element_size() for n, ch in self.transformer.named_children() if n != "transformer_blocks" for p in ch.parameters())
             + sum(b.numel() * b.element_size() for n, ch in self.transformer.named_children() if n != "transformer_blocks" for b in ch.buffers())) / 2**20, 2
        )
        self.setup["nonblock_to_gpu_s"] = round(time.perf_counter() - t_nb, 3)
        self.setup["nonblock_gpu_mib"] = self.nonblock_gpu_mib
        # prompt embeddings
        payload = torch.load(str(self.prompt_embeds_path), map_location="cpu", weights_only=False)
        emb = payload["embeddings_negpos"].detach().to(dtype=torch.float16).contiguous()
        if list(emb.shape) != [2, 226, 4096] or not bool(torch.isfinite(emb).all().item()):
            raise RuntimeError(f"unexpected prompt cache: {tuple(emb.shape)}")
        self.prompt_embeds = emb
        self.prompt_meta = {
            "path": str(self.prompt_embeds_path), "sha256": sha256_file(self.prompt_embeds_path),
            "bytes": self.prompt_embeds_path.stat().st_size, "shape": list(emb.shape), "dtype": "float16",
            "order": payload.get("order", "negative,positive"), "attention_mask": payload.get("attention_mask", "none (pipeline parity)"),
            "prompt_same_as_p1": payload.get("prompt", "") == self.prompt_file.read_text(encoding="utf-8").strip(),
            "source": "P2 v2 T5-XXL CPU FP16 cache; see p2/evidence/g2/t5_cpu_encode_v2.json",
        }
        if not self.prompt_meta["prompt_same_as_p1"] and not self.allow_custom_prompt:
            raise RuntimeError("prompt cache does not match p1 prompt file")
        if not self.prompt_meta["prompt_same_as_p1"]:
            self.prompt_meta["custom_prompt"] = True
            self.prompt_meta["source"] = "P4 multi-prompt T5-XXL CPU FP16 cache (custom prompt; same encoder parity as P2 v2)"
        # Native prefetch engine (hooks installed at begin_run; pin master on CPU worker).
        self.engine = NativeWeightPrefetchEngine(self.transformer, policy=self.prefetch_policy, device="cuda:0", log_fn=lambda msg: None)
        block_bytes = int(sum(p.numel() * p.element_size() for b in self.transformer.transformer_blocks for p in b.parameters()))
        reserve_mib = round(block_bytes / 2**20 + 16.0, 1)
        t_pin = time.perf_counter()
        self.pinned_reservation = self.dm.reserve_pinned("native_weight_master", reserve_mib)
        self.setup["pinned_reserved_mib"] = reserve_mib
        tid = self.scheduler.submit("pin_native_weight_master", "cpu", self.engine.pin_master, priority=1, pinned_mib=0.0, metadata={"phase": "setup"})
        pin_info = self.scheduler.wait(tid)
        self.pin_info = pin_info
        self.setup["pin_master_s"] = round(time.perf_counter() - t_pin, 3)
        self.setup["pin_master"] = pin_info
        self.setup["master_mode"] = pin_info.get("mode", "pinned")
        self.setup["pageable_fallback"] = bool(pin_info.get("mode") == "pageable_fallback")
        if pin_info.get("mode") == "pageable_fallback":
            # The pinned ledger reservation was planned for a pinned master; release it
            # because the fallback is pageable. Host pageable memory is still bounded
            # by the same master size and the fallback is window=1 + synchronous copies.
            try:
                if self.pinned_reservation is not None:
                    self.dm.release_pinned(self.pinned_reservation)
                    self.pinned_reservation = None
            except Exception as exc:
                self.setup["pin_reservation_release_error"] = f"{type(exc).__name__}: {exc}"
            self.prefetch_policy = self.engine.policy
            self.normal_window = int(self.engine.policy.pageable_fallback_window)
            self.dynamic_policy.normal_window = self.normal_window
            self.dynamic_policy.pressure_window = 1
            self.setup["normal_window_effective"] = self.normal_window
            self.setup["pin_fallback"] = {
                "mode": "pageable_fallback", "window": self.normal_window, "non_blocking": False,
                "pin_failures": self.engine._pin_failures,
                "reassessment": "stay pageable + window=1 + synchronous copies for this session; no unbounded pin_master retry",
            }
        # Calibrate dynamic budget after setup (CUDA context + non-block weights + desktop).
        self.setup["calibration"] = self.dm.calibrate("after_pin")
        self.setup["pinned_actual_mib"] = round(self.engine.metrics.pinned_master_bytes / 2**20, 2)
        self.setup["host_master_mib"] = round(self.engine.metrics.host_master_bytes / 2**20, 2)
        self.setup["pinned_cap_mib"] = self.dynamic_policy.pinned_cap_mib
        self.setup["soft_limit_mib"] = self.dm.soft_limit_mib
        self.setup["hard_limit_mib"] = self.dm.hard_limit_mib
        self.setup["total_setup_s"] = round(time.perf_counter() - t_all, 3)
        group_mib = round(block_bytes / max(1, self.engine.num_groups) / 2**20, 2)
        self.budget = BudgetClosedLoop(
            self.dm, nonblock_gpu_mib=self.nonblock_gpu_mib, slot_group_mib=group_mib,
            queue_max=self.prefetch_policy.queue_max,
        )
        self.setup["budget_context_overhead"] = self.budget.calibrate_context_overhead()
        self.setup["note"] = "P4 runtime setup (load/pin/slots per run) is reported separately from warm generation total_s; prompt T5 prep is the P2 v2 cache 38.41s for prompt0, or P4 CPU T5 encoding for custom prompts (not included in warm total_s)."
        self.state = "ready"
        self.dm.observe("runtime_ready")
        return self.setup

    def stop(self) -> dict:
        if self.state == "stopped":
            return self.stop_summary
        errors = []
        try:
            if self.engine is not None:
                self.engine.shutdown()
        except Exception as exc:
            errors.append(f"engine_shutdown: {type(exc).__name__}: {exc}")
        try:
            if self.prompt_prefetch is not None:
                self.prompt_prefetch.shutdown()
        except Exception as exc:
            errors.append(f"prompt_prefetch_shutdown: {type(exc).__name__}: {exc}")
        try:
            if self.scheduler is not None:
                self.scheduler.shutdown()
        except Exception as exc:
            errors.append(f"scheduler_shutdown: {type(exc).__name__}: {exc}")
        try:
            if self.pinned_reservation is not None and self.dm is not None:
                self.dm.release_pinned(self.pinned_reservation)
        except Exception as exc:
            errors.append(f"pinned_release: {type(exc).__name__}: {exc}")
        try:
            del self.transformer, self.vae, self.pipe
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            errors.append(f"model_free: {type(exc).__name__}: {exc}")
        self.state = "stopped"
        self.stop_summary = {"errors": errors, "final_memory": self.dm.summary() if self.dm else None, "engine": self.engine.summary() if self.engine else None, "ended_at": now_iso()}
        return self.stop_summary

    # ------------------------------------------------------------------ helpers
    def _prompt_loader(self, pinned_cpu):
        def loader():
            gpu = torch.empty(pinned_cpu.shape, dtype=torch.float16, device="cuda")
            ev = self.streams.async_h2d(pinned_cpu, gpu)
            ev.synchronize()
            return gpu
        return loader

    def _inject_cuda_oom(self) -> None:
        """Controlled fault injection: a real, guaranteed CUDA OOM from the PyTorch allocator.

        Uses only a process-local allocator fraction cap (0.5 -> ~4 GiB) and requests
        a 4096 MiB tensor, which cannot fit under the cap; restores fraction 1.0 in
        finally. This is a real torch.cuda.OutOfMemoryError, not a fake exception.
        """
        torch.cuda.set_per_process_memory_fraction(0.5, 0)
        try:
            _ = torch.empty(int(4096 * 2**20 // 4), dtype=torch.float32, device="cuda")
        finally:
            torch.cuda.set_per_process_memory_fraction(1.0, 0)

    def _enable_fallback(self, reason: str) -> dict:
        old_w = int(self.engine._window)
        info = self.engine.reallocate_after_cleanup(self.fallback_window, reason=f"fallback:{reason}")
        self._recovery_window_changes.append({"at": now_iso(), "step": None, "from": old_w, "to": int(info.get("window", self.fallback_window)), "reason": f"recovery_fallback:{reason}", "after_cleanup": True})
        try:
            self.budget.note_window_change(step=None, frm=old_w, to=int(info.get("window", self.fallback_window)), reason=f"recovery_fallback:{reason}")
        except Exception:
            pass
        self.dm.set_degraded(True)
        return info

    def _recovery_check(self) -> dict:
        ok = False
        detail: dict[str, Any] = {}
        try:
            x = torch.ones(32, device="cuda", dtype=torch.float16)
            val = float((x * 2).sum().item())
            torch.cuda.synchronize(0)
            ev = self.dm.evaluate(record=True)
            detail = {"probe_value": val, "probe_ok": val == 64.0, "memory": ev}
            ok = bool(val == 64.0 and ev["level"] in (PressureLevel.NORMAL.value, PressureLevel.ELEVATED.value) and ev["gpu_free_mib"] >= 512)
        except Exception as exc:
            detail = {"error": f"{type(exc).__name__}: {exc}"}
        return {"ok": ok, **detail}

    def _resume_normal(self) -> dict:
        try:
            old_w = int(self.engine._window)
            info = self.engine.reconfigure_window(self.normal_window, reason="recovery_to_normal")
            self._recovery_window_changes.append({"at": now_iso(), "step": None, "from": old_w, "to": int(info.get("window", self.normal_window)), "reason": "recovery_resume_normal"})
            try:
                self.budget.note_window_change(step=None, frm=old_w, to=int(info.get("window", self.normal_window)), reason="recovery_resume_normal")
            except Exception:
                pass
            self.dm.set_degraded(False)
            return {"ok": True, **info}
        except Exception as exc:
            raise RuntimeError(f"resume_normal failed: {type(exc).__name__}: {exc}") from exc

    def _fail_safe(self, reason: str, detail: dict | None = None) -> None:
        try:
            if self.engine is not None:
                self.engine.cancel_pending("failed_safe")
                self.engine.recover_cleanup("failed_safe")
        except Exception:
            pass

    def _make_recovery(self) -> RecoveryController:
        callbacks = {
            "pause_prefetch": lambda reason: self.engine.pause(),
            "cancel_prefetch": lambda reason: self.engine.cancel_pending(reason),
            "cleanup": lambda reason: self.engine.recover_cleanup(reason),
            "enable_fallback": self._enable_fallback,
            "recovery_check": self._recovery_check,
            "resume_normal": self._resume_normal,
            "fail_safe": self._fail_safe,
        }
        return RecoveryController(callbacks, normal_window=self.normal_window, fallback_window=self.fallback_window, log_fn=lambda msg: (self._log_recovery.append(msg) if hasattr(self, "_log_recovery") else None))

    # ------------------------------------------------------------------ run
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
        window: int | None = None,
        inject_pressure_step: int | None = None,
        inject_oom_step: int | None = None,
        inject_oom_persistent: bool = False,
        inject_stall_step: int | None = None,
    ) -> dict:
        if self.state != "ready":
            raise RuntimeError(f"runtime not ready: {self.state}")
        run_dir = Path(run_dir).resolve()
        if run_dir.exists():
            raise FileExistsError(f"refusing to reuse run dir: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)
        self._run_counter += 1
        run_index = self._run_counter
        self._recovery_window_changes = []
        # Per-run statistics reset: dm/budget objects survive across runs in this
        # process, so without this the counters would be cumulative (run-06 event
        # appearing in run-07). Keep ledger reservations/pinned state and peaks reset.
        try:
            self.dm.evaluations = []
            self.dm.pressure_events = 0
            self.dm.elevated_events = 0
            self.dm.last_eval = None
            self.budget.decisions = []
            self.budget.decisions_count = 0
            self.budget.stops = 0
            self.budget.denied_upsizes = 0
            self.budget.window_changes = []
            self.budget.applied_window = None
        except Exception:
            pass
        run_window = self.normal_window if window is None else int(window)
        if self.engine is not None and getattr(self.engine, "_pageable_fallback", False):
            run_window = int(self.engine.policy.pageable_fallback_window)
        # A previous decode-OOM per-run fallback must not leak its smaller tile into
        # the next run in the same process: reset to the normal 160x240 tiling.
        if tuple(self._decode_tile_current) != (160, 240):
            try:
                self.vae.enable_tiling(tile_sample_min_height=160, tile_sample_min_width=240, tile_overlap_factor_height=0.15, tile_overlap_factor_width=0.2)
                self._decode_tile_current = (160, 240)
                self.setup.setdefault("decode_tile_resets", []).append({"at": now_iso(), "run_index": run_index, "to": [160, 240]})
            except Exception as exc:
                self.setup.setdefault("decode_tile_reset_errors", []).append(f"{type(exc).__name__}: {exc}")
        self._log_recovery = []
        inj_pressure = self.inject_pressure_step if inject_pressure_step is None else inject_pressure_step
        inj_oom = self.inject_oom_step if inject_oom_step is None else inject_oom_step
        inj_oom_persist = self.inject_oom_persistent or inject_oom_persistent
        inj_stall = self.inject_stall_step if inject_stall_step is None else inject_stall_step
        cfg = {
            "schema_version": 2, "task": "OPENVTA-P4-RELEASE-READINESS-001", "run_label": run_label, "run_index": run_index,
            "model": {"dir": str(self.model_dir), "repo": "ZhipuAI/CogVideoX-2b", "revision": "1b63d61df97fdc0adcb6adb307db5ea28d9e0b47", "precision": "float16", "license": "Apache-2.0"},
            "prompt_file": str(self.prompt_file), "prompt_meta": self.prompt_meta,
            "parameters": {"width": width, "height": height, "num_frames": frames, "num_inference_steps": steps, "guidance_scale": guidance, "seed": seed, "fps": fps, "num_videos_per_prompt": 1},
            "method": {"precision": "float16", "native_weight_prefetch": True, "diffusers_group_offload": False, "vae_tiling": "calibrated 160x240 sample / overlaps 0.15,0.2 -> exact 720x480; default 240x360 was 7.72 GB and WDDM-throttled in P3 probe", "vae_slicing_flag": True, "batching_cfg": "combined batch=2", "decode_attention": "torch SDPA default (FlashAttention)"},
            "native_prefetch": {"group_size": self.prefetch_policy.group_size, "window": run_window, "normal_window": self.normal_window, "fallback_window": self.fallback_window, "queue_max": self.prefetch_policy.queue_max, "pinned_budget_mib": self.prefetch_policy.pinned_budget_mib, "pinned_master": "CPU pinned; no weight D2H; slots overwritten H2D only; per-step latent CPU backup is the only weight-unrelated D2H (~8.4 MiB/step)"},
            "p4_hardening": {"dynamic_budget_closed_loop": True, "master_mode": "pageable_fallback" if self.engine._pageable_fallback else "pinned", "pageable_fallback": bool(self.engine._pageable_fallback), "decode_fallback_tile": list(self.decode_fallback_tile), "inject_decode_oom": self.inject_decode_oom, "inject_decode_oom_persistent": self.inject_decode_oom_persistent, "decode_inject_fraction": self.decode_inject_fraction, "decode_inject_pad_mib": self.decode_inject_pad_mib, "inject_pin_failure": self.inject_pin_failure, "budget_accounting_domains": "system used/free; torch allocated/reserved; OpenVTA nonblock+slots (subset of torch reserved); external proxy = system_used - torch_reserved - calibrated overhead; never summed"},
            "dynamic_memory": self.dm.policy.as_dict(),
            "recovery": {"normal_window": self.normal_window, "fallback_window": self.fallback_window, "inject_pressure_step": inj_pressure, "inject_oom_step": inj_oom, "inject_oom_persistent": inj_oom_persist, "inject_stall_step": inj_stall, "inject_decode_oom": self.inject_decode_oom, "inject_decode_oom_persistent": self.inject_decode_oom_persistent, "inject_pin_failure": self.inject_pin_failure, "oom_injection_method": "real torch.cuda.OutOfMemoryError: denoise uses process-local set_per_process_memory_fraction(0.5)+4096MiB allocation; decode uses fraction(0.40)+retained 1024MiB pad before VAE decode; restored to 1.0 and pad released on OOM/success/finally; pressure/stall injections are controlled signals between steps"},
            "setup": self.setup,
            "environment": {"python": sys.version, "executable": sys.executable, "torch": torch.__version__, "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0)},
            "prompt_cache_boundary": "T5 prompt prep (P2 v2 CPU FP16) = 38.41s, not included in warm total_s; cold first run = 38.41s + runtime setup + run1.",
        }
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        ctx: dict[str, Any] = {
            "run_dir": run_dir, "timings": {}, "steps": [], "h2d": {}, "prefetch_metrics": None,
            "recovery": None, "stall": None, "monitor_summary": None, "status": "failed", "error": None,
            "error_class": None, "frames": None, "video": None, "injection_events": [], "post": None,
            "task_ids": [], "prompt_wait_s": None, "recovery_events": 0, "fallback_steps": 0,
            "step_memory": [], "baseline": {}, "oom_events": [], "hard_budget_breaches": [],
            "budget_decisions": [], "window_changes": [], "forward_profile": [], "decode_injection_events": [],
            "pin_failure_events": [], "budget_context": None, "budget_events": [],
        }
        monitor = OnlineResourceMonitor(run_dir / "monitor.csv", interval_s=self.monitor_interval)
        self.monitor = monitor
        self.dm.ledger.reset_peaks()
        self.dm.observe(f"run_{run_index}_start")
        monitor.start()
        t_run = time.perf_counter()
        started_at = now_iso()
        controller = self._make_recovery()
        stall_detector = StallDetector()
        prompt_key = None
        status = "failed"
        error_text = None
        traceback_text = None
        try:
            # CPU worker: pin prompt staging
            monitor.phase = "prepare"
            def cpu_prepare():
                pinned = self.prompt_embeds.pin_memory()
                return {"pinned": pinned, "bytes": pinned.numel() * pinned.element_size()}
            tid_cpu = self.scheduler.submit("prepare_prompt_staging", "cpu", cpu_prepare, priority=1, metadata={"phase": "prepare"})
            ctx["task_ids"].append(tid_cpu)
            prep = self.scheduler.wait(tid_cpu)
            pinned_prompt = prep["pinned"]
            # Async prompt prefetch; overlaps slot allocation + first block prefetch.
            prompt_key = f"prompt_embeds:native:run-{run_index}"
            self.prompt_prefetch.request(prompt_key, self._prompt_loader(pinned_prompt), gpu_mib=4.0, priority=1)
            monitor.phase = "load_transformer"

            # GPU worker: native denoise with dynamic recovery.
            def gpu_denoise():
                t_den_start = time.perf_counter()
                monitor.phase = "denoise"
                # begin_run allocates native GPU slots and installs per-block hooks.
                t_begin = time.perf_counter()
                # Planned GPU reservation for the slot ring (window * one group's bytes).
                group_bytes = int(sum(t.numel() * t.element_size() for bi in self.engine.groups[0] for t in self.engine._pinned[bi]))
                slot_reserve_mib = round(run_window * group_bytes / 2**20, 1)
                slot_reservation = self.dm.ledger.reserve("gpu", f"native_slots_run{run_index}", slot_reserve_mib)
                ctx["slot_reserve_mib"] = slot_reserve_mib
                begin_info = self.engine.begin_run(run_window)
                ctx["timings"]["slot_alloc_s"] = round(time.perf_counter() - t_begin, 3)
                ctx["begin_run"] = begin_info
                ctx["baseline"]["gpu_after_slots"] = self.dm.observe("after_native_slots").as_dict()
                self.dm.assert_gpu_hard("after_native_slots")
                tp = time.perf_counter()
                emb = self.prompt_prefetch.get(prompt_key)
                ctx["prompt_wait_s"] = round(time.perf_counter() - tp, 4)
                ctx["h2d"]["prompt_embeds_bytes"] = int(emb.numel() * emb.element_size())
                generator = torch.Generator(device="cuda").manual_seed(seed)
                latents = self.pipe.prepare_latents(1, 16, frames, height, width, torch.float16, torch.device("cuda"), generator, None)
                from diffusers.pipelines.cogvideo.pipeline_cogvideox import retrieve_timesteps
                timesteps, _ = retrieve_timesteps(self.scheduler_obj, steps, torch.device("cuda"), None)
                extra = self.pipe.prepare_extra_step_kwargs(generator, 0.0)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                finalize_info = None
                try:
                    for i, t in enumerate(timesteps):
                        final_step = i == steps - 1
                        # ------------------------------------------------------------
                        # P4 closed-loop budget: decide BEFORE the step/Worker starts.
                        # window=0 means: do NOT begin a step with new prefetch; stop
                        # admission, cleanup, fallback window=1, recovery check; only
                        # continue if a real health/budget check passes, else FAILED_SAFE.
                        # ------------------------------------------------------------
                        pre_dec = self.budget.decide(engine=self.engine, label=f"pre_step_{i+1}", record=True)
                        pre_dec["applied"] = False
                        ctx["budget_decisions"].append(pre_dec)
                        if controller.state == RecoveryState.NORMAL and not controller.fallback_pending:
                            if pre_dec["window"] == 0:
                                self.engine.set_admission(False, queue_limit=0, reason="budget_window_zero")
                                res = controller.signal_pressure("budget_window_zero", {"step": i + 1, "budget": pre_dec})
                                ctx["recovery"] = controller.summary()
                                if not res.get("ok") or controller.failed_safe or not controller.fallback_pending:
                                    raise FailedSafeError(f"budget window=0 cleanup/fallback failed at step {i+1}: {controller.summary()}")
                                post_cleanup = self.budget.decide(engine=self.engine, label=f"post_cleanup_{i+1}", record=True)
                                ctx["budget_decisions"].append(post_cleanup)
                                if post_cleanup["window"] == 0:
                                    controller.fail_safe("budget_still_critical_after_cleanup", {"step": i + 1, "budget": post_cleanup})
                                    ctx["recovery"] = controller.summary()
                                    raise FailedSafeError(f"budget still critical after cleanup at step {i+1}; FAILED_SAFE")
                                pre_dec = post_cleanup
                                pre_dec["applied_window"] = int(self.engine._window)
                                pre_dec["applied"] = False
                                ctx["budget_events"].append({"at": now_iso(), "type": "window_zero_stop_cleanup_fallback", "step": i + 1, "post_cleanup_window": int(self.engine._window), "recommended": post_cleanup["window"]})
                            elif pre_dec["window"] != int(self.engine._window):
                                frm = int(self.engine._window)
                                rec = self.engine.reconfigure_window(pre_dec["window"], reason=f"budget_{pre_dec['action']}")
                                if int(rec["window"]) < frm:
                                    try:
                                        torch.cuda.empty_cache()
                                    except Exception:
                                        pass
                                wc = {"at": now_iso(), "step": i + 1, "from": frm, "to": int(rec["window"]), "reason": f"budget_pre_step:{pre_dec['action']}", "seconds": rec["seconds"]}
                                ctx["window_changes"].append(wc)
                                self.budget.note_window_change(step=i + 1, frm=frm, to=int(rec["window"]), reason=wc["reason"], seconds=rec["seconds"])
                                pre_dec["applied_window"] = int(rec["window"])
                                pre_dec["applied"] = True
                                ctx["budget_events"].append({"at": now_iso(), "type": "window_reconfigured_pre_step", **wc})
                            else:
                                pre_dec["applied_window"] = int(self.engine._window)
                                pre_dec["applied"] = True
                            self.engine.set_admission(True, queue_limit=max(1, int(pre_dec["queue_limit"])), reason="budget_pre_step")
                        else:
                            # A fallback/retry step may already be scheduled; keep the
                            # fallback window and admission bounded by the engine policy.
                            self.engine.set_admission(True, queue_limit=int(self.engine.policy.queue_max), reason="fallback_or_recovery_step")
                        self.engine.begin_step(i, final_step=final_step)
                        t_step = time.perf_counter()
                        # CPU snapshot for transactional rollback after CUDA OOM.
                        latents_backup = latents.detach().to("cpu", copy=True)
                        attempt = 0
                        step_done = False
                        forward_s = None
                        forward_gpu_s = None
                        while not step_done:
                            attempt += 1
                            try:
                                if inj_oom is not None and i + 1 == inj_oom and (attempt == 1 or inj_oom_persist):
                                    ctx["injection_events"].append({"at": now_iso(), "type": "cuda_oom", "step": i + 1, "attempt": attempt, "persistent": inj_oom_persist})
                                    self._inject_cuda_oom()
                                with torch.inference_mode():
                                    latent_model_input = torch.cat([latents] * 2)
                                    latent_model_input = self.scheduler_obj.scale_model_input(latent_model_input, t)
                                    timestep = t.expand(latent_model_input.shape[0])
                                    t_fwd = time.perf_counter()
                                    fwd_start_ev = torch.cuda.Event(enable_timing=True)
                                    fwd_start_ev.record(torch.cuda.current_stream())
                                    with self.transformer.cache_context("cond_uncond"):
                                        noise_pred = self.transformer(
                                            hidden_states=latent_model_input,
                                            encoder_hidden_states=emb,
                                            timestep=timestep,
                                            image_rotary_emb=None,
                                            attention_kwargs=None,
                                            return_dict=False,
                                        )[0]
                                    fwd_end_ev = torch.cuda.Event(enable_timing=True)
                                    fwd_end_ev.record(torch.cuda.current_stream())
                                    forward_s = round(time.perf_counter() - t_fwd, 3)
                                    noise_pred = noise_pred.float()
                                    uncond, text = noise_pred.chunk(2)
                                    noise_pred = uncond + guidance * (text - uncond)
                                    latents = self.scheduler_obj.step(noise_pred, t, latents, **extra, return_dict=False)[0].to(torch.float16)
                                torch.cuda.synchronize()
                                try:
                                    forward_gpu_s = round(float(fwd_start_ev.elapsed_time(fwd_end_ev)) / 1000.0, 3)
                                except Exception:
                                    forward_gpu_s = None
                                step_done = True
                            except torch.cuda.OutOfMemoryError as exc:
                                oom = {"at": now_iso(), "step": i + 1, "attempt": attempt, "error": f"{type(exc).__name__}: {str(exc)[:600]}"}
                                ctx["oom_events"].append(oom)
                                if attempt > 1 or controller.failed_safe or controller.state != RecoveryState.NORMAL:
                                    controller.oom_events.append({"at": now_iso(), "stage": f"denoise_step_{i+1}", "attempt": attempt, "error": oom["error"]})
                                    controller.fail_safe("retry_oom_or_unrecovered", {"stage": f"denoise_step_{i+1}", "attempt": attempt, "error": oom["error"]})
                                    raise FailedSafeError(f"CUDA OOM persisted at step {i+1} attempt {attempt}; FAILED_SAFE") from exc
                                res = controller.handle_oom(f"denoise_step_{i+1}", exc)
                                ctx["recovery"] = controller.summary()
                                if not res.get("ok") or controller.failed_safe or not controller.fallback_pending:
                                    raise FailedSafeError(f"OOM recovery failed at step {i+1}: {controller.summary()}") from exc
                                # Roll back to the pre-step latents and retry exactly once in fallback (window=1).
                                latents = latents_backup.to("cuda", non_blocking=False)
                                torch.cuda.synchronize()
                                self.engine.restart_step(i, final_step=final_step)
                                self.engine.set_admission(True, queue_limit=int(self.engine.policy.queue_max), reason="oom_retry_step")
                                ctx["injection_events"].append({"at": now_iso(), "type": "oom_recovery_retry", "step": i + 1, "fallback_window": self.fallback_window})
                                continue
                            except RuntimeError as exc:
                                msg = str(exc).lower()
                                if "out of memory" in msg and "cuda" in msg:
                                    # Some PyTorch/CUDA paths raise RuntimeError rather than OutOfMemoryError.
                                    oom_exc = torch.cuda.OutOfMemoryError(str(exc))
                                    oom = {"at": now_iso(), "step": i + 1, "attempt": attempt, "error": f"{type(exc).__name__}: {str(exc)[:600]}"}
                                    ctx["oom_events"].append(oom)
                                    if attempt > 1 or controller.failed_safe or controller.state != RecoveryState.NORMAL:
                                        controller.oom_events.append({"at": now_iso(), "stage": f"denoise_step_{i+1}", "attempt": attempt, "error": oom["error"]})
                                        controller.fail_safe("retry_oom_or_unrecovered", {"stage": f"denoise_step_{i+1}", "attempt": attempt, "error": oom["error"]})
                                        raise FailedSafeError(f"CUDA OOM persisted at step {i+1}; FAILED_SAFE") from exc
                                    res = controller.handle_oom(f"denoise_step_{i+1}", oom_exc)
                                    ctx["recovery"] = controller.summary()
                                    if not res.get("ok") or controller.failed_safe or not controller.fallback_pending:
                                        raise FailedSafeError(f"OOM recovery failed at step {i+1}") from exc
                                    latents = latents_backup.to("cuda", non_blocking=False)
                                    torch.cuda.synchronize()
                                    self.engine.restart_step(i, final_step=final_step)
                                    self.engine.set_admission(True, queue_limit=int(self.engine.policy.queue_max), reason="oom_retry_step")
                                    continue
                                raise
                        step_dt = time.perf_counter() - t_step
                        wait_info = self.engine.end_step()
                        ev = self.dm.evaluate(record=True)
                        # Post-step independent hard-limit assertion. A breach is recorded and
                        # handled below via the same closed-loop critical path (not a handler
                        # that could bypass the fallback step).
                        hard_breach = False
                        try:
                            self.dm.assert_gpu_hard(f"denoise_step_{i+1}")
                        except BudgetExceeded as bexc:
                            ctx["hard_budget_breaches"].append({"step": i + 1, "error": f"{type(bexc).__name__}: {bexc}"})
                            hard_breach = True
                        telemetry = monitor.telemetry()
                        stall = stall_detector.observe_step(step_dt, telemetry)
                        step_rec = {
                            "step": i + 1, "step_s": round(step_dt, 3), "timestep": float(t),
                            "elapsed_s": round(time.perf_counter() - t_den_start, 3),
                            "attempts": attempt, "prefetch_wait_ms": wait_info.get("wait_ms_total"),
                            "prefetch_wait_max_ms": wait_info.get("wait_ms_max"),
                            "gpu_used_mib": ev["gpu_used_mib"], "gpu_free_mib": ev["gpu_free_mib"],
                            "host_available_mib": ev["host_available_mib"], "recovery_state": controller.state.value,
                            "window": self.engine._window,
                            "forward_s": forward_s,
                            "non_forward_s": round(max(0.0, step_dt - float(forward_s or 0.0)), 3),
                            "forward_gpu_s": forward_gpu_s,
                            "remaining_step_s": round(max(0.0, step_dt - float(forward_gpu_s or 0.0)), 3),
                        }
                        ctx["steps"].append(step_rec)
                        ctx["step_memory"].append({"step": i + 1, "gpu_used_mib": ev["gpu_used_mib"], "gpu_free_mib": ev["gpu_free_mib"], "level": ev["level"], "recovery_state": controller.state.value})
                        # P4 post-step closed-loop decision (recorded even during fallback for audit).
                        post_dec = self.budget.decide(engine=self.engine, label=f"post_step_{i+1}", record=True)
                        post_dec["applied"] = False
                        ctx["budget_decisions"].append(post_dec)
                        step_rec["budget_window"] = int(post_dec["window"])
                        step_rec["budget_action"] = post_dec["action"]
                        step_rec["budget_level"] = post_dec["eval_level"]
                        # Recovery / injection handling AFTER a completed step.
                        fallback_recovered = False
                        if controller.fallback_pending:
                            rel = controller.note_fallback_step(True, {"step": i + 1, "step_s": round(step_dt, 3), "reason": "fallback_step_ok"})
                            ctx["fallback_steps"] += 1
                            if controller.failed_safe:
                                raise FailedSafeError(f"recovery check failed after fallback step {i+1}")
                            fallback_recovered = True
                        # Controlled WDDM-pressure/stall injection (between steps).
                        if inj_stall is not None and i + 1 == inj_stall and controller.state == RecoveryState.NORMAL:
                            ctx["injection_events"].append({"at": now_iso(), "type": "stall_signal", "step": i + 1, "detail": "controlled WDDM stall signal injection"})
                            res = controller.signal_pressure("controlled_fault_injection:stall_signal", {"step": i + 1, "injected": True})
                            ctx["recovery"] = controller.summary()
                            if not res.get("ok") or controller.failed_safe:
                                raise FailedSafeError("recovery failed after injected stall signal")
                        if inj_pressure is not None and i + 1 == inj_pressure and controller.state == RecoveryState.NORMAL:
                            ctx["injection_events"].append({"at": now_iso(), "type": "memory_pressure", "step": i + 1, "detail": "controlled soft-limit pressure signal injection"})
                            res = controller.signal_pressure("controlled_fault_injection:memory_pressure", {"step": i + 1, "injected": True})
                            ctx["recovery"] = controller.summary()
                            if not res.get("ok") or controller.failed_safe:
                                raise FailedSafeError("recovery failed after injected pressure")
                        elif controller.state == RecoveryState.NORMAL and not controller.fallback_pending and not fallback_recovered:
                            # Real step-stall detection (WDDM-like signature).
                            if stall["stall"]:
                                res = controller.signal_pressure("wddm_like_step_stall", {"step": i + 1, "memory": ev, "stall": stall, "budget": post_dec})
                                ctx["recovery"] = controller.summary()
                                if not res.get("ok") or controller.failed_safe:
                                    raise FailedSafeError("recovery failed after wddm_like_step_stall")
                            # window=0 (critical) or independent hard breach: stop new
                            # prefetch/step, cleanup, fallback window=1, recovery check.
                            elif post_dec["window"] == 0 or hard_breach:
                                reason = "budget_critical:" + post_dec["eval_level"] + (":hard_breach" if hard_breach else "")
                                self.engine.set_admission(False, queue_limit=0, reason=reason)
                                res = controller.signal_pressure(reason, {"step": i + 1, "memory": ev, "budget": post_dec, "stall": stall, "hard_breach": hard_breach})
                                ctx["recovery"] = controller.summary()
                                ctx["budget_events"].append({"at": now_iso(), "type": "window_zero_post_step_cleanup_fallback", "step": i + 1, "reason": reason, "budget": post_dec})
                                post_dec["applied"] = True
                                if not res.get("ok") or controller.failed_safe:
                                    raise FailedSafeError(f"recovery failed after {reason}")
                            # pressure/elevated recommended window=1: shrink the Worker
                            # window between steps WITHOUT full cleanup; next pre-step
                            # decision grows it back after pressure clears.
                            elif post_dec["window"] < int(self.engine._window):
                                frm = int(self.engine._window)
                                target = int(post_dec["window"])
                                self.engine.set_admission(False, queue_limit=0, reason="budget_pressure_shrink")
                                rec = self.engine.reconfigure_window(target, reason="budget_pressure_shrink")
                                try:
                                    torch.cuda.empty_cache()
                                except Exception:
                                    pass
                                wc = {"at": now_iso(), "step": i + 1, "from": frm, "to": int(rec["window"]), "reason": "budget_pressure_shrink", "seconds": rec["seconds"], "level": post_dec["eval_level"]}
                                ctx["window_changes"].append(wc)
                                self.budget.note_window_change(step=i + 1, frm=frm, to=int(rec["window"]), reason="budget_pressure_shrink", seconds=rec["seconds"])
                                ctx["budget_events"].append({"at": now_iso(), "type": "adaptive_window_shrink", **wc})
                                post_dec["applied"] = True
                                self.engine.set_admission(True, queue_limit=max(1, int(post_dec["queue_limit"])), reason="budget_pressure_shrink_done")
                        ctx["recovery"] = controller.summary()
                    # If a pressure signal happened on the final step, close fallback with a check.
                    if controller.fallback_pending:
                        controller.note_fallback_step(True, {"step": steps, "reason": "end_of_steps"})
                        ctx["recovery"] = controller.summary()
                        if controller.failed_safe:
                            raise FailedSafeError("final recovery check failed")
                    ctx["timings"]["denoise_s"] = round(time.perf_counter() - t_den_start, 3)
                    ctx["step_times"] = [s["step_s"] for s in ctx["steps"]]
                finally:
                    # Release native weights/slots before VAE decode (max VRAM headroom).
                    ctx["prefetch_metrics"] = self.engine.end_run().as_dict()
                    try:
                        self.dm.ledger.release(slot_reservation)
                    except Exception:
                        pass
                    ctx["after_denoise"] = self.dm.observe("after_denoise_end_run").as_dict()
                    torch.cuda.synchronize()
                ctx["torch_peak_denoise"] = {"allocated_mib": mib(torch.cuda.max_memory_allocated()), "reserved_mib": mib(torch.cuda.max_memory_reserved())}
                ctx["latents"] = latents
                return {"ok": True}

            t_den_submit = time.perf_counter()
            tid_den = self.scheduler.submit("native_denoise", "gpu", gpu_denoise, priority=2, gpu_mib=2200.0, metadata={"phase": "denoise", "native": True})
            ctx["task_ids"].append(tid_den)
            self.scheduler.wait(tid_den)

            # GPU worker: VAE decode with one OOM-safe retry.
            monitor.phase = "decode"
            t_dec = time.perf_counter()
            def gpu_decode():
                nonlocal controller
                attempt = 0
                decode_recovered = False
                while True:
                    attempt += 1
                    inject_now = bool(self.inject_decode_oom and (attempt == 1 or self.inject_decode_oom_persistent))
                    inject_pad = None
                    if inject_now:
                        # Controlled real CUDA OOM: process-local allocator fraction cap
                        # (default 0.40 -> ~3.26 GiB) plus a retained 1024 MiB float32
                        # pad armed before VAE decode, so the normal ~3.3-3.5 GiB decode
                        # peak genuinely crosses the cap. Restored/freed in the OOM or
                        # success path. This is a real torch.cuda.OutOfMemoryError.
                        inj_fraction = self.decode_inject_fraction if attempt == 1 else min(self.decode_inject_fraction, 0.32)
                        inj_pad_mib = self.decode_inject_pad_mib if attempt == 1 else max(self.decode_inject_pad_mib, 1536)
                        ctx["decode_injection_events"].append({
                            "at": now_iso(), "type": "decode_oom_arm", "attempt": attempt,
                            "fraction": inj_fraction, "pad_mib": inj_pad_mib,
                            "persistent": bool(self.inject_decode_oom_persistent),
                            "tile": list(self._decode_tile_current),
                        })
                        torch.cuda.set_per_process_memory_fraction(inj_fraction, 0)
                    try:
                        # Pad allocation is inside the try so an OOM while reserving it
                        # is still a real decode-stage OutOfMemoryError handled below.
                        if inject_now and inj_pad_mib > 0:
                            inject_pad = torch.empty(int(inj_pad_mib * 2**20 // 4), dtype=torch.float32, device="cuda")
                        self.vae.to("cuda")
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        with torch.inference_mode():
                            video = self.pipe.decode_latents(ctx["latents"])
                            video = self.pipe.video_processor.postprocess_video(video=video, output_type="pil")
                        if inject_now:
                            torch.cuda.set_per_process_memory_fraction(1.0, 0)
                            inject_pad = None
                        torch.cuda.synchronize()
                        ctx["frames"] = video[0]
                        ctx["timings"]["decode_s"] = round(time.perf_counter() - t_dec, 3)
                        ctx["torch_peak_decode"] = {"allocated_mib": mib(torch.cuda.max_memory_allocated()), "reserved_mib": mib(torch.cuda.max_memory_reserved())}
                        ctx["after_decode"] = self.dm.observe("after_decode").as_dict()
                        try:
                            self.dm.assert_gpu_hard("after_decode")
                        except BudgetExceeded as bexc:
                            ctx["hard_budget_breaches"].append({"stage": "decode", "error": f"{type(bexc).__name__}: {bexc}"})
                            controller.fail_safe("dynamic_hard_limit_decode", {"error": str(bexc)[:500]})
                            raise FailedSafeError("decode hard budget breach; FAILED_SAFE") from bexc
                        if decode_recovered:
                            # VAE-decode OOM recovery is decode-only: the native prefetch engine
                            # already ended the run, so do NOT call enable_fallback/reconfigure_window;
                            # close the state machine with a real health/recovery check.
                            controller._transition(RecoveryState.RECOVERY_CHECK, "vae_decode_retry_succeeded", {"attempt": attempt})
                            check = self._recovery_check()
                            if not check.get("ok", False):
                                controller._transition(RecoveryState.FAILED_SAFE, "vae_decode_recovery_check_failed", {"check": check})
                                controller.failed_safe = True
                                self._fail_safe("vae_decode_recovery_check_failed", {"check": check})
                                raise FailedSafeError("VAE decode recovery check failed; FAILED_SAFE")
                            controller._transition(RecoveryState.NORMAL, "vae_decode_recovery_check_passed", {"check": check})
                            controller.recoveries += 1
                            controller._fallback_pending = False
                        break
                    except torch.cuda.OutOfMemoryError as exc:
                        if inject_now:
                            torch.cuda.set_per_process_memory_fraction(1.0, 0)
                            inject_pad = None
                            gc.collect()
                            torch.cuda.empty_cache()
                        raw = {"at": now_iso(), "stage": "vae_decode", "attempt": attempt, "error": f"{type(exc).__name__}: {str(exc)[:600]}"}
                        ctx["oom_events"].append(raw)
                        controller.oom_events.append({"at": raw["at"], "stage": "vae_decode", "attempt": attempt, "error": raw["error"]})
                        if attempt > 1 or controller.failed_safe or controller.state != RecoveryState.NORMAL:
                            controller.fail_safe("vae_decode_oom", {"attempt": attempt})
                            raise FailedSafeError("VAE decode OOM persisted; FAILED_SAFE") from exc
                        controller.recovery_attempts += 1
                        # Decode-only recovery: the prefetch engine is already inactive after
                        # end_run(), so use the state machine's cleanup/health steps directly,
                        # without enable_fallback/reconfigure_window.
                        controller._transition(RecoveryState.MEMORY_PRESSURE, "cuda_oom:vae_decode", {"attempt": attempt, "error": raw["error"][:500]})
                        self.engine.pause()
                        controller._transition(RecoveryState.PREFETCH_STOPPED, "cuda_oom:vae_decode", {"paused": True})
                        self.engine.cancel_pending("vae_decode_oom")
                        controller._transition(RecoveryState.RESOURCE_CLEANUP, "cuda_oom:vae_decode", {"stage": "vae_decode"})
                        cleanup = self.engine.recover_cleanup("vae_decode_oom")
                        health = cleanup.get("health", {}) if isinstance(cleanup, dict) else {}
                        if not health.get("probe_ok", False):
                            controller._transition(RecoveryState.FAILED_SAFE, "vae_decode_cleanup_health_failed", {"cleanup": cleanup})
                            controller.failed_safe = True
                            self._fail_safe("vae_decode_cleanup_health_failed", {"cleanup": cleanup})
                            raise FailedSafeError("VAE decode cleanup health probe failed; FAILED_SAFE") from exc
                        try:
                            self.vae.to("cpu")
                            gc.collect()
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
                        # Safe fallback: retry decode once with smaller sample tiles
                        # (144x160, same 0.15/0.2 overlap -> exact 720x480) plus no
                        # prefetch engine involvement. Lower tile peak is the trade-off;
                        # output may differ slightly from the normal 160x240 tiling.
                        old_tile = tuple(self._decode_tile_current)
                        try:
                            self.vae.enable_tiling(
                                tile_sample_min_height=int(self.decode_fallback_tile[0]),
                                tile_sample_min_width=int(self.decode_fallback_tile[1]),
                                tile_overlap_factor_height=0.15,
                                tile_overlap_factor_width=0.2,
                            )
                            self._decode_tile_current = tuple(int(x) for x in self.decode_fallback_tile)
                        except Exception as tile_exc:
                            ctx["decode_fallback"] = {"from": list(old_tile), "to": None, "error": f"{type(tile_exc).__name__}: {tile_exc}"}
                        else:
                            ctx["decode_fallback"] = {"from": list(old_tile), "to": list(self._decode_tile_current), "reason": "vae_decode_oom", "overlap": [0.15, 0.2]}
                        ctx["decode_injection_events"].append({"at": now_iso(), "type": "decode_oom_retry", "attempt": attempt, "tile": list(self._decode_tile_current), "fraction_restored": 1.0})
                        controller._transition(RecoveryState.FALLBACK_MODE, "cuda_oom:vae_decode", {"mode": "decode_retry_smaller_tile", "tile": list(self._decode_tile_current)})
                        decode_recovered = True
                        ctx["injection_events"].append({"at": now_iso(), "type": "vae_decode_oom_retry", "attempt": attempt})
                        continue
                try:
                    self.vae.to("cpu")
                    gc.collect()
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                return {"frames": len(ctx["frames"])}

            tid_dec = self.scheduler.submit("vae_decode", "gpu", gpu_decode, priority=3, gpu_mib=1800.0, metadata={"phase": "decode"})
            ctx["task_ids"].append(tid_dec)
            self.scheduler.wait(tid_dec)

            # CPU worker: export + probe + contact sheet.
            monitor.phase = "export"
            def cpu_export():
                return save_video_artifacts(ctx["frames"], run_dir / "cogvideox-2b-p4.mp4", fps, run_dir)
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
        except FailedSafeError as exc:
            status = "failed_safe"
            error_text = f"{type(exc).__name__}: {exc}"
            error_class = "failed_safe"
            traceback_text = traceback.format_exc()
            ctx["error_class"] = error_class
            (run_dir / "error.txt").write_text(traceback_text, encoding="utf-8")
            print(f"[P3][FAILED_SAFE] {error_text}", flush=True)
        except BaseException as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            error_class = type(exc).__name__
            traceback_text = traceback.format_exc()
            ctx["error_class"] = error_class
            (run_dir / "error.txt").write_text(traceback_text, encoding="utf-8")
            print(f"[P3][ERROR] {error_text}", flush=True)
            print(traceback_text, flush=True)
            # Best-effort cleanup; never hide the original error.
            try:
                controller.fail_safe(f"unhandled:{type(exc).__name__}", {"error": error_text[:500]})
            except Exception:
                pass
        finally:
            try:
                # Defensive: never leave a process-local allocator fraction cap armed.
                torch.cuda.set_per_process_memory_fraction(1.0, 0)
            except Exception:
                pass
            monitor.phase = "finalize"
            try:
                monitor.stop()
            except Exception:
                pass
            if self.engine is not None and self.engine._active:
                try:
                    self.engine.end_run()
                except Exception:
                    pass
            try:
                if self.engine is not None:
                    self.engine._restore_all_cpu()
                    self.engine._release_slots(empty_cache=True)
            except Exception:
                pass
            try:
                if self.prompt_prefetch is not None and prompt_key:
                    self.prompt_prefetch.cancel(prompt_key)
            except Exception:
                pass
        total_s = round(time.perf_counter() - t_run, 3)
        timings = dict(ctx.get("timings") or {})
        timings["total_s"] = total_s
        timings["denoise_s"] = timings.get("denoise_s")
        timings["decode_s"] = timings.get("decode_s")
        timings["export_s"] = (ctx.get("post") or {}).get("export_s")
        timings["video_probe_s"] = (ctx.get("post") or {}).get("video_probe_s")
        if ctx.get("step_times"):
            st = sorted(ctx["step_times"])
            timings["first_step_s"] = ctx["step_times"][0]
            timings["mean_step_s"] = round(sum(st) / len(st), 3)
            timings["median_step_s"] = round(st[len(st) // 2] if len(st) % 2 else (st[len(st) // 2 - 1] + st[len(st) // 2]) / 2, 3)
            timings["max_step_s"] = round(max(st), 3)
            timings["min_step_s"] = round(min(st), 3)
        ctx["monitor_summary"] = summarize_monitor(run_dir / "monitor.csv")
        environment = classify_environment(
            steps=ctx.get("steps", []), monitor_csv=run_dir / "monitor.csv",
            budget_decisions=ctx.get("budget_decisions", []), recovery=controller.summary(),
            injected_faults=bool(inj_pressure is not None or inj_oom is not None or inj_stall is not None or self.inject_decode_oom or self.inject_pin_failure),
        )
        fwd_vals = [float(s["forward_gpu_s"]) for s in ctx.get("steps", []) if s.get("forward_gpu_s") is not None]
        nf_vals = [float(s["remaining_step_s"]) for s in ctx.get("steps", []) if s.get("remaining_step_s") is not None]
        fwd_host_vals = [float(s["forward_s"]) for s in ctx.get("steps", []) if s.get("forward_s") is not None]
        forward_profile = {
            "steps_with_forward": len(fwd_vals),
            "forward_gpu_s_mean": round(sum(fwd_vals) / len(fwd_vals), 3) if fwd_vals else None,
            "remaining_step_s_mean": round(sum(nf_vals) / len(nf_vals), 3) if nf_vals else None,
            "forward_host_s_mean": round(sum(fwd_host_vals) / len(fwd_host_vals), 3) if fwd_host_vals else None,
            "forward_share_of_step_pct": round(100.0 * sum(fwd_vals) / (sum(fwd_vals) + sum(nf_vals)), 2) if fwd_vals and (sum(fwd_vals) + sum(nf_vals)) > 0 else None,
            "note": "forward_gpu_s = CUDA event elapsed from just before transformer(...) to just after it on the compute stream (includes prefetch wait events); remaining_step_s = step_s - forward_gpu_s (CFG/guidance float ops, scheduler step, host sync, bookkeeping). forward_s is only the host call duration (enqueue + pre-hook CPU waits), not GPU time. Coarse step-level profile, not a CUDA kernel trace.",
        }
        ctx["environment"] = environment
        ctx["forward_profile"] = forward_profile
        sched = self.scheduler.summary()
        tasks_this_run = [t for t in sched["tasks"] if t["id"] in ctx["task_ids"]]
        pf = ctx.get("prefetch_metrics") or {}
        metrics = {
            "schema_version": 2, "task": "OPENVTA-P4-RELEASE-READINESS-001", "run_label": run_label, "run_index": run_index,
            "status": status, "error": error_text, "error_class": ctx.get("error_class"),
            "started_at": started_at, "finished_at": now_iso(),
            "parameters": cfg["parameters"], "model": cfg["model"], "method": cfg["method"],
            "native_prefetch": {"policy": self.engine.policy.as_dict() if self.engine else self.prefetch_policy.as_dict(), "run_window": run_window, "begin_run": ctx.get("begin_run"), "metrics": pf, "engine_summary": self.engine.summary() if self.engine else None, "master_mode": self.engine.summary().get("master_mode") if self.engine else None},
            "dynamic_memory": self.dm.summary(), "recovery": controller.summary(), "stall_detector": stall_detector.summary(),
            "recovery_callbacks_log": self._log_recovery[-100:],
            "injection": {"configured": {"pressure_step": inj_pressure, "oom_step": inj_oom, "oom_persistent": inj_oom_persist, "stall_step": inj_stall, "inject_decode_oom": self.inject_decode_oom, "inject_decode_oom_persistent": self.inject_decode_oom_persistent, "inject_pin_failure": self.inject_pin_failure}, "events": ctx.get("injection_events", []) + ctx.get("decode_injection_events", [])},
            "oom_events": ctx.get("oom_events", []), "hard_budget_breaches": ctx.get("hard_budget_breaches", []),
            "p4": {
                "environment": ctx.get("environment"), "budget": self.budget.summary() if self.budget else None,
                "budget_events": ctx.get("budget_events", []), "window_changes": ctx.get("window_changes", []) + self._recovery_window_changes,
                "forward_profile": ctx.get("forward_profile"), "decode_fallback": ctx.get("decode_fallback"),
                "decode_injection_events": ctx.get("decode_injection_events", []),
                "pin_failure_events": self.engine._pin_failures if self.engine else [],
                "pin_info": self.pin_info, "slot_reservation_mib": ctx.get("slot_reserve_mib"),
                "prompt_custom": bool(self.prompt_meta.get("custom_prompt", False)),
            },
            "timings": timings,
            "denoise": {"steps": ctx.get("steps", []), "steps_recorded": len(ctx.get("steps", [])), "torch_peak": ctx.get("torch_peak_denoise"), "after_denoise": ctx.get("after_denoise"), "step_memory": ctx.get("step_memory", [])},
            "decode": {"torch_peak": ctx.get("torch_peak_decode"), "after_decode": ctx.get("after_decode")},
            "monitor": ctx["monitor_summary"], "monitor_errors": monitor.errors,
            "scheduler": {"summary": {k: v for k, v in sched.items() if k != "tasks"}, "tasks_this_run": tasks_this_run},
            "prompt_prefetch": {"stats": self.prompt_prefetch.stats().as_dict() if self.prompt_prefetch else None, "prompt_wait_s": ctx.get("prompt_wait_s")},
            "transfer": {"prompt_embeds_bytes": ctx.get("h2d", {}).get("prompt_embeds_bytes"), "native_weight_bytes_per_step": int(sum(t.numel() * t.element_size() for blk in self.engine._pinned for t in blk)) if self.engine and self.engine._pinned_ready else None, "native_bytes_copied": pf.get("bytes_copied"), "native_copies": pf.get("completed"), "accounting": "native H2D weight bytes actually copied (copy_ invocations summed); no D2H weight transfers"},
            "output": ctx.get("post"), "checks": checks if status != "failed" and status != "failed_safe" else {},
            "setup": self.setup, "run_dir": str(run_dir),
        }
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[P4] run={run_index} status={status} total_s={total_s} denoise_s={timings.get('denoise_s')} decode_s={timings.get('decode_s')} mean_step={timings.get('mean_step_s')} max_step={timings.get('max_step_s')} window={run_window} recoveries={controller.recoveries} failed_safe={controller.failed_safe}", flush=True)
        if ctx.get("post"):
            print(f"[P4] video={ctx['post']['mp4_path']} bytes={ctx['post']['mp4_bytes']} sha256={ctx['post']['mp4_sha256']} frames={ctx['post']['video_probe'].get('decoded_frames')}", flush=True)
        if error_text:
            print(f"[P4] error={error_text}", flush=True)
        return metrics
