# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""P4 closed-loop GPU memory budget.

Distinguishes measurement domains explicitly (they must NOT be added together):
  * system GPU used/free: nvidia-smi board-level accounting (includes desktop,
    CUDA context, our process, and other apps);
  * torch allocated/reserved: this process's PyTorch allocator (reserved is what
    the caching allocator holds from the driver; allocated is live tensors);
  * OpenVTA non-block weights resident on GPU (~21.6 MiB) and OpenVTA slot ring
    (window * 534.8 MiB) -- these are OpenVTA-owned and are a subset of
    ``torch reserved``, not extra memory;
  * external GPU used proxy = max(0, system_used - torch_reserved -
    calibrated_context_overhead). This is a *proxy*, not a direct measurement;
    the external process is never identified.

The closed loop consumes DynamicMemoryManager's recommendation:
  * NORMAL -> window 2 (or the configured normal window);
  * ELEVATED -> window 1 (shrink between steps, stop queue growth);
  * PRESSURE -> window 1 + bounded queue (runtime reconfigures the Worker to
    window 1 and queue_limit<=2; prefetch-ahead requests beyond the bound are
    rejected and served by a blocking on-demand copy rather than failing);
  * CRITICAL or independent hard guard (system used >= hard, free <= critical,
    host below hard floor, pinned over cap, or an upsize whose *additional*
    slot allocation would cross the hard guard) -> window 0: no new step /
    no new prefetch; runtime runs cleanup -> fallback window 1 -> recovery
    check, or FAILED_SAFE if still unsafe.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


class BudgetClosedLoop:
    def __init__(
        self,
        dm: Any,
        *,
        nonblock_gpu_mib: float = 0.0,
        slot_group_mib: float = 534.84,
        queue_max: int = 8,
        context_overhead_mib: float | None = None,
    ):
        self.dm = dm
        self.nonblock_gpu_mib = round(float(nonblock_gpu_mib), 2)
        self.slot_group_mib = round(float(slot_group_mib), 2)
        self.queue_max = int(queue_max)
        self.context_overhead_mib: float | None = context_overhead_mib
        self.decisions: list[dict[str, Any]] = []
        self.enabled = True
        self.applied_window: int | None = None
        self.window_changes: list[dict[str, Any]] = []
        self.decisions_count = 0
        self.stops = 0
        self.denied_upsizes = 0

    def calibrate_context_overhead(self, observed_used_mib: float | None = None) -> dict:
        """Calibrate fixed non-torch GPU overhead at idle/after-setup.

        The returned external proxy is only meaningful relative to this calibration;
        a change in desktop/browser usage after setup is what the proxy captures.
        """
        try:
            import torch
            reserved = float(torch.cuda.memory_reserved() / 2**20) if torch.cuda.is_available() else 0.0
            snap = self.dm.observe("budget_calibrate_overhead")
            used = float(snap.gpu_used_mib if observed_used_mib is None else observed_used_mib)
            self.context_overhead_mib = round(max(0.0, used - reserved), 2)
            self.context_overhead_reserved_ref_mib = round(reserved, 2)
            self.context_overhead_calibrated_at = now_iso()
            self.context_overhead_note = (
                "fixed proxy: context_overhead = system_used - torch_reserved at calibration; "
                "external_proxy = max(0, system_used - torch_reserved - context_overhead). "
                "This attributes any post-calibration reserve change to 'external proxy'; it does not identify a process."
            )
            return {
                "context_overhead_mib": self.context_overhead_mib,
                "torch_reserved_mib": self.context_overhead_reserved_ref_mib,
                "system_used_mib": round(used, 2),
                "note": self.context_overhead_note,
            }
        except Exception as exc:
            self.context_overhead_mib = 0.0
            self.context_overhead_calibrated_at = now_iso()
            self.context_overhead_note = f"calibration failed ({type(exc).__name__}: {exc}); overhead=0"
            return {"context_overhead_mib": 0.0, "error": str(exc), "note": self.context_overhead_note}

    def accounting(self, snapshot: Any = None, *, engine: Any = None, label: str = "budget") -> dict:
        import torch
        snap = snapshot or self.dm.observe(label)
        # Do not call torch.cuda.synchronize here; memory stats are allocator counters.
        try:
            alloc = float(torch.cuda.memory_allocated() / 2**20)
            resv = float(torch.cuda.memory_reserved() / 2**20)
        except Exception:
            alloc = resv = None
        slots_mib = 0.0
        engine_window = None
        if engine is not None:
            try:
                slots_mib = float(engine.metrics.slot_bytes / 2**20)
                engine_window = int(engine._window)
            except Exception:
                pass
        weights_mib = round(self.nonblock_gpu_mib + slots_mib, 2)
        overhead = float(self.context_overhead_mib or 0.0)
        if resv is not None:
            ext_proxy = round(max(0.0, float(snap.gpu_used_mib) - resv - overhead), 2)
            working_torch = round(max(0.0, resv - weights_mib), 2)
        else:
            ext_proxy = None
            working_torch = None
        return {
            "at": now_iso(), "label": label,
            "system_gpu_used_mib": float(snap.gpu_used_mib), "system_gpu_free_mib": float(snap.gpu_free_mib),
            "system_gpu_total_mib": float(snap.gpu_total_mib),
            "torch_allocated_mib": round(alloc, 2) if alloc is not None else None,
            "torch_reserved_mib": round(resv, 2) if resv is not None else None,
            "openvta_nonblock_gpu_mib": self.nonblock_gpu_mib,
            "openvta_slots_mib": round(slots_mib, 2),
            "openvta_weights_resident_mib": weights_mib,
            "openvta_prefetch_slot_mib": round(slots_mib, 2),
            "torch_working_and_other_mib": working_torch,
            "context_overhead_mib": round(overhead, 2),
            "external_gpu_used_proxy_mib": ext_proxy,
            "engine_window": engine_window,
            "host_available_mib": float(snap.host_available_mib),
            "pinned_reserved_mib": round(float(snap.pinned_reserved_mib), 2),
            "soft_limit_mib": float(self.dm.soft_limit_mib), "hard_limit_mib": float(self.dm.hard_limit_mib),
            "accounting_note": "domains kept separate; external proxy = system_used - torch_reserved - calibrated context overhead; weights/slots are a subset of torch_reserved and are NOT added again.",
        }

    def decide(self, *, snapshot: Any = None, engine: Any = None, label: str = "budget", record: bool = True) -> dict:
        """Return a concrete Worker/memory decision. Does not mutate the engine."""
        snap = snapshot or self.dm.observe(label)
        acc = self.accounting(snap, engine=engine, label=label)
        ev = self.dm.evaluate(snap, record=False)
        cur_w = int(engine._window) if engine is not None and getattr(engine, "_active", False) else 0
        if not self.enabled:
            window = cur_w if cur_w > 0 else self.queue_max and 1
            return self._finalize({
                "seq": self.decisions_count + 1, "at": now_iso(), "label": label, "stage": label,
                "accounting": acc, "eval_level": ev["level"], "eval_reasons": ev["reasons"],
                "recommended_window": int(ev["recommended_window"]),
                "window": int(window), "current_window": cur_w, "action": "disabled_hold",
                "allow_admission": window > 0, "queue_limit": self.queue_max if window > 0 else 0,
                "stop_new_prefetch": False, "hard_guard_triggered": False, "hard_guard_reasons": [],
                "reasons": ["closed_loop_disabled"], "projected_used_mib": None, "projected_free_mib": None,
            }, record)
        # Recommendation from dynamic manager: normal=2, elevated/pressure=1, critical=0.
        rec = int(ev["recommended_window"])
        window = rec
        reasons = list(ev["reasons"])
        hard_reasons: list[str] = []
        used = float(snap.gpu_used_mib)
        free = float(snap.gpu_free_mib)
        hard = float(self.dm.hard_limit_mib)
        critical_free = float(self.dm.policy.gpu_critical_min_free_mib)
        host_avail = float(snap.host_available_mib)
        pinned = float(snap.pinned_reserved_mib)
        # Independent hard execution guard (not derived from soft budget).
        if used >= hard:
            hard_reasons.append(f"system used {used:.0f} >= hard {hard:.0f} MiB")
        if free <= critical_free:
            hard_reasons.append(f"system free {free:.0f} <= critical {critical_free:.0f} MiB")
        if host_avail < float(self.dm.policy.host_hard_min_available_mib):
            hard_reasons.append(f"host available {host_avail:.0f} < hard floor {self.dm.policy.host_hard_min_available_mib:.0f} MiB")
        if pinned > float(self.dm.policy.pinned_cap_mib):
            hard_reasons.append(f"pinned reserved {pinned:.1f} > cap {self.dm.policy.pinned_cap_mib:.1f} MiB")
        if hard_reasons:
            window = 0
            reasons = hard_reasons + reasons
        # Upsize guard: the additional slot allocation for growing the ring must
        # fit under the independent hard guard. We only add the *delta* slots,
        # never the existing weights/slots (already inside system used).
        extra = max(0.0, (window - cur_w) * self.slot_group_mib) if cur_w > 0 else 0.0
        projected_used = round(used + extra, 2)
        projected_free = round(free - extra, 2)
        if extra > 0.0 and (projected_used >= hard or projected_free <= critical_free):
            self.denied_upsizes += 1
            # Hold at current window if it is safe; otherwise stop (0).
            fallback_hold = cur_w if cur_w > 0 else 0
            reasons.append(
                f"upsize denied: {extra:.1f} MiB extra slots would give used={projected_used:.0f}/free={projected_free:.0f} "
                f"(hard={hard:.0f}, critical_free={critical_free:.0f}); hold window={fallback_hold}"
            )
            window = fallback_hold
        window = max(0, min(3, int(window)))
        if window > 0 and self.dm.ledger.pinned_reserved_mib > self.dm.policy.pinned_cap_mib:
            window = 0
        action = "hold"
        if window == 0:
            action = "stop_and_cleanup"
            self.stops += 1
        elif cur_w == 0:
            action = "start" if window > 0 else "hold"
        elif window < cur_w:
            action = "shrink"
        elif window > cur_w:
            action = "grow"
        allow = window > 0
        queue_limit = 0 if not allow else max(2, min(self.queue_max, window * 3))
        if not allow:
            reasons.append("window=0: no new prefetch admission; no new step until cleanup/recovery")
        dec = {
            "seq": self.decisions_count + 1, "at": now_iso(), "label": label, "stage": label,
            "accounting": acc, "eval_level": ev["level"], "eval_reasons": ev["reasons"],
            "recommended_window": rec, "window": window, "current_window": cur_w,
            "action": action, "allow_admission": allow, "queue_limit": queue_limit,
            # stop_new_prefetch is true only when the closed loop stops all new
            # prefetch admission (window=0). PRESSURE uses bounded window=1 instead.
            "stop_new_prefetch": bool(not allow),
            "bounded_window1_fallback": bool(window == 1 and ev["level"] in ("pressure", "critical", "elevated")),
            "hard_guard_triggered": bool(hard_reasons), "hard_guard_reasons": hard_reasons,
            "reasons": reasons, "projected_used_mib": projected_used, "projected_free_mib": projected_free,
            "projected_extra_slots_mib": round(extra, 2),
        }
        return self._finalize(dec, record)

    def _finalize(self, dec: dict, record: bool) -> dict:
        if record:
            self.decisions_count += 1
            self.decisions.append(dec)
            if len(self.decisions) > 2000:
                self.decisions = self.decisions[-1000:]
        return dec

    def note_window_change(self, *, step: int | None, frm: int, to: int, reason: str, seconds: float | None = None) -> dict:
        rec = {"at": now_iso(), "step": step, "from": frm, "to": to, "reason": reason, "seconds": seconds}
        self.window_changes.append(rec)
        self.applied_window = to
        return rec

    def summary(self) -> dict:
        tails = self.decisions[-30:]
        return {
            "enabled": self.enabled, "decisions_count": self.decisions_count, "stops": self.stops,
            "denied_upsizes": self.denied_upsizes, "window_changes": self.window_changes[-100:],
            "applied_window": self.applied_window,
            "context_overhead_mib": self.context_overhead_mib,
            "context_overhead_calibrated_at": getattr(self, "context_overhead_calibrated_at", None),
            "context_overhead_note": getattr(self, "context_overhead_note", None),
            "nonblock_gpu_mib": self.nonblock_gpu_mib, "slot_group_mib": self.slot_group_mib,
            "queue_max": self.queue_max, "decisions_tail": tails,
            "accounting_domains": ["system_gpu_used_mib", "system_gpu_free_mib", "torch_allocated_mib", "torch_reserved_mib", "openvta_nonblock_gpu_mib", "openvta_slots_mib", "external_gpu_used_proxy_mib"],
        }
