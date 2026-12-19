# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Dynamic GPU / host / pinned memory management for OpenVTA P3.

Builds on the audited P2 MemoryManager ledger (reservations, pinned cap, host
floor) and adds dynamic pressure classification, adaptive prefetch window
recommendations and a calibrated GPU safety reserve.

Default policy (calibrated for the RTX 5050 8 GB card, not a guarantee):
  * total GPU 8151 MiB; soft limit = total - 1024 MiB reserve = 7127 MiB,
    lowered further if the measured desktop baseline is unusually high;
  * hard limit 7700 MiB (P2's 7900 is deliberately NOT treated as safe);
  * pinned cap 4096 MiB (native engine pins ~3.21 GB of transformer blocks);
  * host hard floor 4096 MiB, soft floor 8192 MiB, target 6144 MiB.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

from openvta_p2.memory import BudgetExceeded, MemoryBudget, MemoryManager, ResourceSnapshot


class PressureLevel(str, Enum):
    NORMAL = "normal"
    ELEVATED = "elevated"
    PRESSURE = "pressure"
    CRITICAL = "critical"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


@dataclass
class DynamicMemoryPolicy:
    gpu_total_mib: float = 8151.0
    gpu_min_free_mib: float = 1024.0
    gpu_hard_limit_mib: float = 7700.0
    gpu_critical_min_free_mib: float = 256.0
    gpu_elevated_margin_mib: float = 256.0
    gpu_baseline_allowance_mib: float = 768.0
    host_hard_min_available_mib: float = 4096.0
    host_soft_min_available_mib: float = 8192.0
    host_target_available_mib: float = 6144.0
    pinned_cap_mib: float = 4096.0
    prefetch_gpu_cap_mib: float = 512.0
    normal_window: int = 2
    pressure_window: int = 1

    def base_soft_limit(self) -> float:
        return min(self.gpu_hard_limit_mib, self.gpu_total_mib - self.gpu_min_free_mib)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["base_soft_limit_mib"] = self.base_soft_limit()
        return d


class DynamicMemoryManager:
    """Observes real resources, classifies pressure and recommends prefetch policy."""

    def __init__(self, policy: DynamicMemoryPolicy | None = None):
        self.policy = policy or DynamicMemoryPolicy()
        self.ledger = MemoryManager(MemoryBudget(
            gpu_hard_limit_mib=self.policy.gpu_hard_limit_mib,
            host_hard_min_available_mib=self.policy.host_hard_min_available_mib,
            target_host_available_mib=self.policy.host_target_available_mib,
            pinned_cap_mib=self.policy.pinned_cap_mib,
            prefetch_gpu_cap_mib=self.policy.prefetch_gpu_cap_mib,
        ))
        self.baseline_used_mib: float | None = None
        self.soft_limit_mib: float = self.policy.base_soft_limit()
        self.hard_limit_mib: float = self.policy.gpu_hard_limit_mib
        self.last_snapshot: ResourceSnapshot | None = None
        self.last_eval: dict[str, Any] | None = None
        self.evaluations: list[dict[str, Any]] = []
        self.pressure_events = 0
        self.elevated_events = 0
        self.pinned_allocations: list[dict[str, Any]] = []
        self.calibrated_at: str | None = None
        self._degraded = False

    def calibrate(self, label: str = "start") -> dict:
        """Measure the current baseline and derive a dynamic soft GPU limit.

        The soft limit reserves at least gpu_min_free_mib and additionally allows
        for an unusually high desktop baseline above gpu_baseline_allowance_mib.
        The hard limit stays the configured ceiling (7700 MiB by default).
        """
        snap = self.ledger.snapshot(f"calibrate:{label}")
        self.last_snapshot = snap
        # Baseline includes CUDA context + desktop + any residual app usage. Use a
        # conservative part of it above the allowance to lower the soft limit.
        baseline = max(0.0, snap.gpu_used_mib - 256.0)  # exclude likely runtime context
        self.baseline_used_mib = round(baseline, 1)
        excess = max(0.0, baseline - self.policy.gpu_baseline_allowance_mib)
        soft = self.policy.base_soft_limit() - min(excess, 768.0)
        self.soft_limit_mib = round(max(4500.0, min(self.hard_limit_mib - 128.0, soft)), 1)
        self.calibrated_at = now_iso()
        rec = {
            "at": self.calibrated_at, "label": label, "snapshot": snap.as_dict(),
            "baseline_used_mib": self.baseline_used_mib, "baseline_excess_mib": round(excess, 1),
            "soft_limit_mib": self.soft_limit_mib, "hard_limit_mib": self.hard_limit_mib,
            "total_mib": snap.gpu_total_mib,
        }
        self.ledger._log("dynamic_calibrated", **rec)
        return rec

    def observe(self, label: str = "") -> ResourceSnapshot:
        snap = self.ledger.snapshot(label)
        self.last_snapshot = snap
        return snap

    def evaluate(self, snapshot: ResourceSnapshot | None = None, *, record: bool = True) -> dict:
        snap = snapshot or self.observe("evaluate")
        used = snap.gpu_used_mib
        free = snap.gpu_free_mib
        host_avail = snap.host_available_mib
        pinned = self.ledger.pinned_reserved_mib
        reasons: list[str] = []
        if used >= self.hard_limit_mib or free <= self.policy.gpu_critical_min_free_mib or host_avail < self.policy.host_hard_min_available_mib or pinned > self.policy.pinned_cap_mib:
            level = PressureLevel.CRITICAL
        elif used >= self.soft_limit_mib or host_avail < self.policy.host_soft_min_available_mib or pinned > 0.95 * self.policy.pinned_cap_mib:
            level = PressureLevel.PRESSURE
        elif used >= self.soft_limit_mib - self.policy.gpu_elevated_margin_mib or host_avail < self.policy.host_soft_min_available_mib + 512.0:
            level = PressureLevel.ELEVATED
        else:
            level = PressureLevel.NORMAL
        if used >= self.hard_limit_mib:
            reasons.append(f"gpu used {used:.0f} >= hard {self.hard_limit_mib:.0f} MiB")
        if free <= self.policy.gpu_critical_min_free_mib:
            reasons.append(f"gpu free {free:.0f} <= critical {self.policy.gpu_critical_min_free_mib:.0f} MiB")
        if used >= self.soft_limit_mib:
            reasons.append(f"gpu used {used:.0f} >= soft {self.soft_limit_mib:.0f} MiB")
        if host_avail < self.policy.host_soft_min_available_mib:
            reasons.append(f"host available {host_avail:.0f} < soft {self.policy.host_soft_min_available_mib:.0f} MiB")
        if host_avail < self.policy.host_hard_min_available_mib:
            reasons.append(f"host available {host_avail:.0f} < hard {self.policy.host_hard_min_available_mib:.0f} MiB")
        if pinned > self.policy.pinned_cap_mib:
            reasons.append(f"pinned reserved {pinned:.1f} > cap {self.policy.pinned_cap_mib:.1f} MiB")
        window = self.policy.normal_window if level == PressureLevel.NORMAL else self.policy.pressure_window
        if level == PressureLevel.CRITICAL:
            window = 0
        rec = {
            "at": now_iso(), "level": level.value, "reasons": reasons,
            "gpu_used_mib": used, "gpu_free_mib": free, "gpu_soft_limit_mib": self.soft_limit_mib,
            "gpu_hard_limit_mib": self.hard_limit_mib, "host_available_mib": host_avail,
            "pinned_reserved_mib": round(pinned, 1), "recommended_window": window,
            "stop_new_prefetch": level in (PressureLevel.PRESSURE, PressureLevel.CRITICAL),
            "cleanup_recommended": level == PressureLevel.CRITICAL,
            "gpu_headroom_to_soft_mib": round(self.soft_limit_mib - used, 1),
            "gpu_headroom_to_hard_mib": round(self.hard_limit_mib - used, 1),
            "card_free_mib": free,
        }
        self.last_eval = rec
        if record:
            self.evaluations.append(rec)
            if len(self.evaluations) > 5000:
                self.evaluations = self.evaluations[-2500:]
            if level in (PressureLevel.PRESSURE, PressureLevel.CRITICAL):
                self.pressure_events += 1
            elif level == PressureLevel.ELEVATED:
                self.elevated_events += 1
        return rec

    def reserve_pinned(self, tag: str, mib: float):
        res = self.ledger.reserve("pinned", tag, mib)
        self.pinned_allocations.append({"at": now_iso(), "tag": tag, "mib": mib, "reservation_id": res.id})
        return res

    def release_pinned(self, reservation) -> None:
        self.ledger.release(reservation)

    def assert_gpu_hard(self, label: str = "") -> ResourceSnapshot:
        return self.ledger.assert_budget(label)

    def set_degraded(self, flag: bool = True) -> None:
        self._degraded = bool(flag)

    def recommended_window(self, eval_rec: dict | None = None) -> int:
        rec = eval_rec or self.last_eval
        if not rec:
            return self.policy.normal_window
        return int(rec.get("recommended_window", self.policy.normal_window))

    def summary(self) -> dict:
        evals = self.evaluations
        return {
            "policy": self.policy.as_dict(),
            "calibrated_at": self.calibrated_at,
            "baseline_used_mib": self.baseline_used_mib,
            "soft_limit_mib": self.soft_limit_mib,
            "hard_limit_mib": self.hard_limit_mib,
            "pinned_cap_mib": self.policy.pinned_cap_mib,
            "pinned_reserved_mib": round(self.ledger.pinned_reserved_mib, 1),
            "pinned_allocations": self.pinned_allocations,
            "pressure_events": self.pressure_events,
            "elevated_events": self.elevated_events,
            "degraded": self._degraded,
            "last_eval": self.last_eval,
            "max_gpu_used_mib": round(self.ledger.peak_gpu_used_mib, 1),
            "min_gpu_free_mib": round(min([e["gpu_free_mib"] for e in evals], default=0.0), 1) if evals else None,
            "min_host_available_mib": round(self.ledger.min_host_available_mib, 1) if self.ledger.min_host_available_mib != float("inf") else None,
            "evaluations_count": len(evals),
            "evaluations_tail": evals[-20:],
            "ledger": self.ledger.summary(),
        }
