# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Budget-aware GPU, host RAM and pinned-memory manager for OpenVTA P2."""

from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Iterable

import psutil


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


class BudgetExceeded(RuntimeError):
    """Raised when a planned allocation would violate the configured budget."""

    def __init__(self, message: str, *, kind: str, requested_mib: float, snapshot: "ResourceSnapshot | None" = None):
        super().__init__(message)
        self.kind = kind
        self.requested_mib = requested_mib
        self.snapshot = snapshot


@dataclass(frozen=True)
class MemoryBudget:
    # Safety ceilings, not hardware totals. 8000 MiB total card; leave >=351 MiB system headroom.
    gpu_hard_limit_mib: float = 7900.0
    host_hard_min_available_mib: float = 4096.0
    target_host_available_mib: float = 6144.0
    pinned_cap_mib: float = 2048.0
    prefetch_gpu_cap_mib: float = 512.0

    def as_dict(self) -> dict:
        return {
            "gpu_hard_limit_mib": self.gpu_hard_limit_mib,
            "host_hard_min_available_mib": self.host_hard_min_available_mib,
            "target_host_available_mib": self.target_host_available_mib,
            "pinned_cap_mib": self.pinned_cap_mib,
            "prefetch_gpu_cap_mib": self.prefetch_gpu_cap_mib,
            "notes": "budgets apply to observed system GPU used, host available RAM and OpenVTA-reserved pinned memory; reserves are enforced before allocation",
        }


@dataclass(frozen=True)
class ResourceSnapshot:
    captured_at: str
    gpu_used_mib: float
    gpu_free_mib: float
    gpu_total_mib: float
    host_total_mib: float
    host_used_mib: float
    host_available_mib: float
    pinned_reserved_mib: float = 0.0
    label: str = ""

    def as_dict(self) -> dict:
        return {
            "captured_at": self.captured_at,
            "gpu_used_mib": self.gpu_used_mib,
            "gpu_free_mib": self.gpu_free_mib,
            "gpu_total_mib": self.gpu_total_mib,
            "host_total_mib": self.host_total_mib,
            "host_used_mib": self.host_used_mib,
            "host_available_mib": self.host_available_mib,
            "pinned_reserved_mib": self.pinned_reserved_mib,
            "label": self.label,
        }


@dataclass
class Reservation:
    id: int
    kind: str
    tag: str
    mib: float
    created_at: str = field(default_factory=now_iso)
    released: bool = False
    released_at: str | None = None


def default_gpu_probe() -> tuple[float, float, float]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15, check=True,
    )
    parts = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
    used, free, total = (float(parts[0]), float(parts[1]), float(parts[2]))
    return used, free, total


def default_host_probe() -> tuple[float, float, float]:
    vm = psutil.virtual_memory()
    return vm.total / 2**20, (vm.total - vm.available) / 2**20, vm.available / 2**20


class MemoryManager:
    """Thread-safe budget ledger with real nvidia-smi/psutil observation.

    Reservations are *planned* allocations (checked before allocating); the
    observed system snapshot is the source of truth for budget violations.
    Peak observations and every reservation release are recorded.
    """

    def __init__(
        self,
        budget: MemoryBudget | None = None,
        *,
        gpu_probe: Callable[[], tuple[float, float, float]] | None = None,
        host_probe: Callable[[], tuple[float, float, float]] | None = None,
    ):
        self.budget = budget or MemoryBudget()
        self._gpu_probe = gpu_probe or default_gpu_probe
        self._host_probe = host_probe or default_host_probe
        self._lock = threading.RLock()
        self._next_id = 0
        self._reservations: dict[int, Reservation] = {}
        self._events: list[dict] = []
        self.snapshots: list[dict] = []
        self.peak_gpu_used_mib = 0.0
        self.peak_host_used_mib = 0.0
        self.min_host_available_mib = float("inf")
        self.peak_pinned_reserved_mib = 0.0
        self.gpu_budget_violations = 0
        self.host_budget_violations = 0
        self.pinned_budget_violations = 0

    def _log(self, event: str, **payload) -> None:
        self._events.append({"at": now_iso(), "event": event, **payload})

    def snapshot(self, label: str = "") -> ResourceSnapshot:
        gpu_used, gpu_free, gpu_total = self._gpu_probe()
        host_total, host_used, host_avail = self._host_probe()
        with self._lock:
            pinned = self.pinned_reserved_mib
            snap = ResourceSnapshot(
                captured_at=now_iso(), gpu_used_mib=round(gpu_used, 1), gpu_free_mib=round(gpu_free, 1),
                gpu_total_mib=round(gpu_total, 1), host_total_mib=round(host_total, 1),
                host_used_mib=round(host_used, 1), host_available_mib=round(host_avail, 1),
                pinned_reserved_mib=round(pinned, 1), label=label,
            )
            self.peak_gpu_used_mib = max(self.peak_gpu_used_mib, snap.gpu_used_mib)
            self.peak_host_used_mib = max(self.peak_host_used_mib, snap.host_used_mib)
            self.min_host_available_mib = min(self.min_host_available_mib, snap.host_available_mib)
            self.peak_pinned_reserved_mib = max(self.peak_pinned_reserved_mib, pinned)
            self.snapshots.append(snap.as_dict())
            if len(self.snapshots) > 2000:
                self.snapshots = self.snapshots[-1000:]
            return snap

    @property
    def pinned_reserved_mib(self) -> float:
        return sum(r.mib for r in self._reservations.values() if not r.released and r.kind == "pinned")

    def _active(self, kind: str) -> float:
        return sum(r.mib for r in self._reservations.values() if not r.released and r.kind == kind)

    def reserve(self, kind: str, tag: str, mib: float) -> Reservation:
        if kind not in ("gpu", "host", "pinned"):
            raise ValueError(f"unknown reservation kind: {kind}")
        if mib < 0:
            raise ValueError("reservation mib must be non-negative")
        with self._lock:
            snap = self.snapshot(label=f"reserve:{kind}:{tag}")
            active = self._active(kind)
            reason = None
            if kind == "gpu":
                projected = snap.gpu_used_mib + active + mib
                if projected > self.budget.gpu_hard_limit_mib:
                    self.gpu_budget_violations += 1
                    reason = f"GPU reserve {mib} MiB for {tag}: used {snap.gpu_used_mib} + active reservations {active} + request {mib} = {projected:.1f} > {self.budget.gpu_hard_limit_mib} MiB"
            elif kind == "host":
                projected = snap.host_available_mib - active - mib
                if projected < self.budget.host_hard_min_available_mib:
                    self.host_budget_violations += 1
                    reason = f"host reserve {mib} MiB for {tag}: available {snap.host_available_mib} - active {active} - request {mib} = {projected:.1f} < {self.budget.host_hard_min_available_mib} MiB"
            else:
                projected = active + mib
                if projected > self.budget.pinned_cap_mib:
                    self.pinned_budget_violations += 1
                    reason = f"pinned reserve {mib} MiB for {tag}: active {active} + request {mib} = {projected:.1f} > cap {self.budget.pinned_cap_mib} MiB"
                elif snap.host_available_mib - mib < self.budget.host_hard_min_available_mib:
                    self.host_budget_violations += 1
                    reason = f"pinned reserve {mib} MiB for {tag} would leave host available {snap.host_available_mib - mib:.1f} < {self.budget.host_hard_min_available_mib} MiB"
            if reason:
                self._log("budget_rejected", kind=kind, tag=tag, mib=mib, reason=reason)
                raise BudgetExceeded(reason, kind=kind, requested_mib=mib, snapshot=snap)
            self._next_id += 1
            res = Reservation(id=self._next_id, kind=kind, tag=tag, mib=float(mib))
            self._reservations[res.id] = res
            self._log("reserved", id=res.id, kind=kind, tag=tag, mib=mib, active_after=active + mib)
            return res

    def acquire(self, *, gpu_mib: float = 0, host_mib: float = 0, pinned_mib: float = 0, tag: str = "") -> list[Reservation]:
        acquired: list[Reservation] = []
        try:
            if gpu_mib:
                acquired.append(self.reserve("gpu", tag, gpu_mib))
            if host_mib:
                acquired.append(self.reserve("host", tag, host_mib))
            if pinned_mib:
                acquired.append(self.reserve("pinned", tag, pinned_mib))
        except Exception:
            for r in acquired:
                self.release(r)
            raise
        return acquired

    def release(self, reservation: Reservation) -> None:
        with self._lock:
            if reservation.released:
                return
            reservation.released = True
            reservation.released_at = now_iso()
            self._log("released", id=reservation.id, kind=reservation.kind, tag=reservation.tag, mib=reservation.mib)

    def release_all(self, reservations: Iterable[Reservation]) -> None:
        for r in reservations:
            self.release(r)

    def assert_budget(self, label: str = "") -> ResourceSnapshot:
        with self._lock:
            snap = self.snapshot(label=f"assert:{label}")
            reasons = []
            if snap.gpu_used_mib > self.budget.gpu_hard_limit_mib:
                self.gpu_budget_violations += 1
                reasons.append(f"GPU used {snap.gpu_used_mib} > hard limit {self.budget.gpu_hard_limit_mib} MiB")
            if snap.host_available_mib < self.budget.host_hard_min_available_mib:
                self.host_budget_violations += 1
                reasons.append(f"host available {snap.host_available_mib} < hard min {self.budget.host_hard_min_available_mib} MiB")
            if self.pinned_reserved_mib > self.budget.pinned_cap_mib:
                self.pinned_budget_violations += 1
                reasons.append(f"pinned reserved {self.pinned_reserved_mib} > cap {self.budget.pinned_cap_mib} MiB")
            if reasons:
                msg = f"budget violation at {label}: " + "; ".join(reasons)
                self._log("budget_violation", label=label, reasons=reasons, snapshot=snap.as_dict())
                raise BudgetExceeded(msg, kind="observed", requested_mib=0.0, snapshot=snap)
            return snap

    def summary(self) -> dict:
        with self._lock:
            active = [r for r in self._reservations.values() if not r.released]
            return {
                "budget": self.budget.as_dict(),
                "observed": {
                    "samples": len(self.snapshots),
                    "peak_gpu_used_mib": round(self.peak_gpu_used_mib, 1),
                    "peak_host_used_mib": round(self.peak_host_used_mib, 1),
                    "min_host_available_mib": round(self.min_host_available_mib, 1) if self.min_host_available_mib != float("inf") else None,
                    "peak_pinned_reserved_mib": round(self.peak_pinned_reserved_mib, 1),
                    "target_host_available_met": (self.min_host_available_mib >= self.budget.target_host_available_mib) if self.min_host_available_mib != float("inf") else None,
                },
                "violations": {
                    "gpu": self.gpu_budget_violations,
                    "host": self.host_budget_violations,
                    "pinned": self.pinned_budget_violations,
                },
                "active_reservations": [{"id": r.id, "kind": r.kind, "tag": r.tag, "mib": r.mib} for r in active],
                "reservations_total": len(self._reservations),
                "pinned_reserved_mib": round(self.pinned_reserved_mib, 1),
                "events_tail": self._events[-40:],
            }

    def reset_peaks(self) -> None:
        with self._lock:
            self.peak_gpu_used_mib = 0.0
            self.peak_host_used_mib = 0.0
            self.min_host_available_mib = float("inf")
            self.peak_pinned_reserved_mib = 0.0
