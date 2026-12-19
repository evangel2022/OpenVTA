# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""OOM / WDDM-pressure / recovery state machine for OpenVTA P3.

States:
  NORMAL -> MEMORY_PRESSURE -> PREFETCH_STOPPED -> RESOURCE_CLEANUP
         -> FALLBACK_MODE -> RECOVERY_CHECK -> NORMAL
                                                      -> FAILED_SAFE on failed health check

The controller never blindly retries a CUDA operation after an OOM: it cancels
prefetch, synchronises streams, restores CPU weights, drops GPU slots, clears
the allocator cache, runs a real tiny CUDA health probe, reconfigures to the
lower-memory sync fallback window, and only then may the caller retry exactly
once. A failed retry or failed health probe enters FAILED_SAFE and stops work.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable

import torch


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


class RecoveryState(str, Enum):
    NORMAL = "NORMAL"
    MEMORY_PRESSURE = "MEMORY_PRESSURE"
    PREFETCH_STOPPED = "PREFETCH_STOPPED"
    RESOURCE_CLEANUP = "RESOURCE_CLEANUP"
    FALLBACK_MODE = "FALLBACK_MODE"
    RECOVERY_CHECK = "RECOVERY_CHECK"
    FAILED_SAFE = "FAILED_SAFE"


@dataclass
class RecoveryEvent:
    at: str
    from_state: str
    to_state: str
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"at": self.at, "from": self.from_state, "to": self.to_state, "reason": self.reason, "detail": self.detail}


class StallDetector:
    """Detects WDDM-like stalls from step time and live GPU telemetry."""

    def __init__(self, *, min_stall_step_s: float = 18.0, factor: float = 2.0, rolling: int = 5, low_power_w: float = 72.0, high_util_pct: float = 90.0, low_power_consecutive: int = 2):
        self.min_stall_step_s = float(min_stall_step_s)
        self.factor = float(factor)
        self.rolling = int(rolling)
        self.low_power_w = float(low_power_w)
        self.high_util_pct = float(high_util_pct)
        self.low_power_consecutive = int(low_power_consecutive)
        self.step_times: list[float] = []
        self.low_power_count = 0
        self.events: list[dict] = []

    def observe_step(self, step_s: float, telemetry: dict | None = None) -> dict:
        recent = self.step_times[-self.rolling:]
        baseline = statistics.median(recent) if recent else None
        self.step_times.append(float(step_s))
        reasons = []
        if baseline is not None and step_s >= self.min_stall_step_s and step_s >= self.factor * baseline:
            reasons.append(f"step_time {step_s:.3f}s >= max({self.min_stall_step_s:.1f}s, {self.factor:.1f}x median {baseline:.3f}s)")
        if telemetry:
            util = telemetry.get("gpu_util_pct")
            power = telemetry.get("gpu_power_w")
            if util is not None and power is not None and util >= self.high_util_pct and power <= self.low_power_w:
                self.low_power_count += 1
            else:
                self.low_power_count = 0
            if self.low_power_count >= self.low_power_consecutive:
                reasons.append(f"WDDM-like low power: util {util:.0f}% with power {power:.1f}W for {self.low_power_count} checks")
        stall = bool(reasons)
        rec = {"at": now_iso(), "stall": stall, "step_s": round(float(step_s), 4), "baseline_median_s": round(baseline, 4) if baseline is not None else None, "reasons": reasons}
        if stall:
            self.events.append(rec)
        return rec

    def summary(self) -> dict:
        return {"min_stall_step_s": self.min_stall_step_s, "factor": self.factor, "rolling": self.rolling, "low_power_w": self.low_power_w, "events": self.events, "step_times": self.step_times}


class RecoveryController:
    """Drives the recovery state machine with real callbacks owned by the runtime."""

    def __init__(
        self,
        callbacks: dict[str, Callable[..., Any]],
        *,
        normal_window: int = 2,
        fallback_window: int = 1,
        log_fn: Callable[[str], None] | None = None,
    ):
        self.callbacks = callbacks
        self.normal_window = int(normal_window)
        self.fallback_window = int(fallback_window)
        self.log_fn = log_fn or (lambda msg: None)
        self.state = RecoveryState.NORMAL
        self.events: list[RecoveryEvent] = []
        self.recoveries = 0
        self.failed_safe = False
        self._fallback_pending = False
        self._fallback_steps = 0
        self.oom_events: list[dict] = []
        self.recovery_attempts = 0
        self._attempt_in_progress = False

    def _transition(self, to: RecoveryState, reason: str, detail: dict | None = None) -> RecoveryEvent:
        ev = RecoveryEvent(at=now_iso(), from_state=self.state.value, to_state=to.value, reason=reason, detail=detail or {})
        self.state = to
        self.events.append(ev)
        self.log_fn(f"[recovery] {ev.from_state} -> {ev.to_state} reason={reason} detail={detail}")
        return ev

    def _call(self, name: str, *args, **kwargs) -> Any:
        fn = self.callbacks.get(name)
        if fn is None:
            return None
        return fn(*args, **kwargs)

    def signal_pressure(self, reason: str, detail: dict | None = None) -> dict:
        """Handle a pressure/stall signal between steps (no OOM exception)."""
        if self.state == RecoveryState.FAILED_SAFE:
            return {"ok": False, "state": self.state.value, "reason": "already FAILED_SAFE"}
        if self.state != RecoveryState.NORMAL:
            return {"ok": False, "state": self.state.value, "reason": "recovery already in progress"}
        self.recovery_attempts += 1
        detail = dict(detail or {})
        self._transition(RecoveryState.MEMORY_PRESSURE, reason, detail)
        self._call("pause_prefetch", reason)
        self._transition(RecoveryState.PREFETCH_STOPPED, reason, {"paused": True})
        cancelled = self._call("cancel_prefetch", reason)
        self._transition(RecoveryState.RESOURCE_CLEANUP, reason, {"cancelled": cancelled})
        cleanup = self._call("cleanup", reason) or {}
        health = cleanup.get("health", {}) if isinstance(cleanup, dict) else {}
        detail_cleanup = {"cleanup": cleanup if isinstance(cleanup, dict) else str(cleanup)}
        if not health.get("probe_ok", False):
            self._transition(RecoveryState.FAILED_SAFE, f"cleanup_health_failed:{reason}", detail_cleanup)
            self.failed_safe = True
            self._call("fail_safe", reason, detail_cleanup)
            return {"ok": False, "state": self.state.value, "cleanup": cleanup, "health": health}
        self._transition(RecoveryState.FALLBACK_MODE, reason, detail_cleanup)
        fb = self._call("enable_fallback", reason) or {}
        self._fallback_pending = True
        self._fallback_steps = 0
        return {"ok": True, "state": self.state.value, "cleanup": cleanup, "fallback": fb, "health": health}

    def handle_oom(self, stage: str, exc: BaseException) -> dict:
        """Called by the runtime when a real CUDA OOM is caught. No blind retry."""
        rec = {"at": now_iso(), "stage": stage, "error": f"{type(exc).__name__}: {exc}"}
        self.oom_events.append(rec)
        result = self.signal_pressure(f"cuda_oom:{stage}", {"stage": stage, "error": rec["error"][:700]})
        result["oom"] = rec
        return result

    def note_fallback_step(self, ok: bool, detail: dict | None = None) -> dict:
        """After a fallback step (or retry), run the RECOVERY_CHECK and either resume NORMAL or FAILED_SAFE."""
        if self.state != RecoveryState.FALLBACK_MODE or self.failed_safe:
            return {"state": self.state.value, "recovered": False}
        self._fallback_steps += 1
        self._transition(RecoveryState.RECOVERY_CHECK, "fallback_step_completed" if ok else "fallback_step_failed", detail or {})
        if not ok:
            self._transition(RecoveryState.FAILED_SAFE, "fallback_step_failed", detail or {})
            self.failed_safe = True
            self._call("fail_safe", "fallback_step_failed", detail or {})
            return {"state": self.state.value, "recovered": False}
        check = self._call("recovery_check") or {"ok": False}
        if not check.get("ok", False):
            self._transition(RecoveryState.FAILED_SAFE, "recovery_check_failed", {"check": check})
            self.failed_safe = True
            self._call("fail_safe", "recovery_check_failed", {"check": check})
            return {"state": self.state.value, "recovered": False, "check": check}
        self._transition(RecoveryState.NORMAL, "recovery_check_passed", {"check": check})
        self._call("resume_normal")
        self.recoveries += 1
        self._fallback_pending = False
        return {"state": self.state.value, "recovered": True, "check": check}

    def fail_safe(self, reason: str, detail: dict | None = None) -> dict:
        if self.state == RecoveryState.FAILED_SAFE:
            return {"state": self.state.value, "failed_safe": True}
        self._transition(RecoveryState.FAILED_SAFE, reason, detail or {})
        self.failed_safe = True
        self._call("fail_safe", reason, detail or {})
        return {"state": self.state.value, "failed_safe": True}

    @property
    def fallback_pending(self) -> bool:
        return self._fallback_pending and self.state == RecoveryState.FALLBACK_MODE

    def summary(self) -> dict:
        return {
            "state": self.state.value,
            "failed_safe": self.failed_safe,
            "recoveries": self.recoveries,
            "recovery_attempts": self.recovery_attempts,
            "fallback_pending": self.fallback_pending,
            "oom_events": self.oom_events,
            "events": [e.as_dict() for e in self.events],
        }
