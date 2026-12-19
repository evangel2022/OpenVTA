# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Run-level environment classification for P4 (clean / contended / unknown).

Classification is based on observable, reproducible evidence:
  * per-step timing distribution (median, P95, fraction > slow threshold);
  * system GPU used/free from the 1 Hz monitor;
  * external GPU used proxy from BudgetClosedLoop decisions (system_used -
    torch_reserved - calibrated context overhead);
  * dynamic pressure / window=0 budget events from the runtime.
It never attributes contention to a specific process and never terminates
other processes. Slow runs without external-proxy evidence are "unknown", not
silently labelled clean.
"""

from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Any


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if q >= 1.0:
        return s[-1]
    idx = max(0, min(len(s) - 1, int(-(-q * len(s) // 1)) - 1))
    return s[idx]


def classify_environment(
    *,
    steps: list[dict[str, Any]],
    monitor_csv: Path,
    budget_decisions: list[dict[str, Any]],
    recovery: dict[str, Any] | None = None,
    clean_slow_fraction_max: float = 0.20,
    contended_slow_fraction_min: float = 0.50,
    clean_median_s: float = 10.8,
    clean_p95_s: float = 11.5,
    contended_median_s: float = 11.5,
    slow_step_s: float = 11.5,
    external_proxy_median_mib: float = 250.0,
    external_proxy_max_mib: float = 600.0,
    injected_faults: bool = False,
) -> dict[str, Any]:
    step_times = [float(s["step_s"]) for s in steps if s.get("step_s") is not None]
    fwd = [float(s["forward_s"]) for s in steps if s.get("forward_s") is not None]
    slow = [x for x in step_times if x > slow_step_s]
    slow_frac = (len(slow) / len(step_times)) if step_times else None
    med = round(statistics.median(step_times), 3) if step_times else None
    p95 = round(_pct(step_times, 0.95), 3) if step_times else None
    mean = round(statistics.mean(step_times), 3) if step_times else None
    # Denoise rows of monitor.csv
    rows: list[dict[str, str]] = []
    if Path(monitor_csv).exists():
        with Path(monitor_csv).open(encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("phase") == "denoise"]
    def nums(key: str) -> list[float]:
        out = []
        for r in rows:
            try:
                out.append(float(r[key]))
            except Exception:
                pass
        return out
    used = nums("gpu_used_mib")
    power = nums("gpu_power_w")
    util = nums("gpu_util_pct")
    temp = nums("gpu_temp_c")
    ext = []
    for d in budget_decisions or []:
        try:
            v = d.get("accounting", {}).get("external_gpu_used_proxy_mib")
            if v is not None:
                ext.append(float(v))
        except Exception:
            pass
    ext_med = round(statistics.median(ext), 1) if ext else None
    ext_max = round(max(ext), 1) if ext else None
    ext_high = (ext_med is not None and ext_med >= external_proxy_median_mib) or (ext_max is not None and ext_max >= external_proxy_max_mib)
    pressure_events = 0 if injected_faults else int((recovery or {}).get("recoveries", 0) or 0)
    budget_events = [d for d in (budget_decisions or []) if d.get("window") == 0 or d.get("action") == "shrink"]
    reasons: list[str] = []
    if injected_faults:
        label = "unknown"
        reasons.append("fault-injection run: environment label is not a performance classification; recoveries/window changes from injected faults are excluded from contention evidence")
    elif not step_times:
        label = "unknown"
        reasons.append("no step timings")
    elif slow_frac is not None and (slow_frac >= contended_slow_fraction_min or (med is not None and med >= contended_median_s)):
        if ext_high:
            label = "contended"
            reasons.append(f"slow steps {len(slow)}/{len(step_times)} (median {med}s) with external proxy median {ext_med} MiB / max {ext_max} MiB")
        elif pressure_events or budget_events:
            label = "contended"
            reasons.append(f"slow steps {len(slow)}/{len(step_times)} with pressure/recovery or window shrink evidence; external proxy median {ext_med} MiB")
        else:
            label = "unknown"
            reasons.append(f"slow steps {len(slow)}/{len(step_times)} but external proxy is low/unknown (median {ext_med}); cause not attributed")
    elif slow_frac is not None and slow_frac <= clean_slow_fraction_max and med is not None and med <= clean_median_s and p95 is not None and p95 <= clean_p95_s:
        label = "clean"
        reasons.append(f"slow steps {len(slow)}/{len(step_times)} <= {clean_slow_fraction_max:.0%}; median {med}s <= {clean_median_s}s; P95 {p95}s <= {clean_p95_s}s")
    else:
        label = "unknown"
        reasons.append(f"mixed/transitional: slow steps {len(slow)}/{len(step_times)} ({slow_frac:.0%}), median {med}s, P95 {p95}s; external proxy median {ext_med} MiB")
    return {
        "label": label,
        "reasons": reasons,
        "classification_basis": {
            "step_count": len(step_times), "step_median_s": med, "step_p95_s": p95, "step_mean_s": mean,
            "slow_step_threshold_s": slow_step_s, "slow_step_count": len(slow), "slow_step_fraction": round(slow_frac, 4) if slow_frac is not None else None,
            "clean_rule": f"slow_fraction <= {clean_slow_fraction_max} and median <= {clean_median_s}s and P95 <= {clean_p95_s}s",
            "contended_rule": f"slow_fraction >= {contended_slow_fraction_min} or median >= {contended_median_s}s, plus external proxy evidence (median >= {external_proxy_median_mib} MiB or max >= {external_proxy_max_mib} MiB) or pressure/window-zero evidence; otherwise unknown",
            "external_gpu_used_proxy_mib": ext,
            "external_proxy_median_mib": ext_med, "external_proxy_max_mib": ext_max,
            "external_proxy_note": "proxy = system_used - torch_reserved - calibrated context overhead; not a direct per-process measurement; the external process is never identified",
            "system_gpu_used_mib_min": min(used) if used else None, "system_gpu_used_mib_max": max(used) if used else None,
            "gpu_power_w_min": min(power) if power else None, "gpu_power_w_median": round(statistics.median(power), 1) if power else None,
            "gpu_util_pct_mean": round(statistics.mean(util), 2) if util else None,
            "gpu_temp_c_max": max(temp) if temp else None,
            "pressure_recovery_events": pressure_events, "budget_window_events": len(budget_events),
            "injected_faults": bool(injected_faults),
            "forward_s_mean": round(statistics.mean(fwd), 3) if fwd else None,
        },
        "thresholds": {
            "clean_slow_fraction_max": clean_slow_fraction_max, "contended_slow_fraction_min": contended_slow_fraction_min,
            "clean_median_s": clean_median_s, "clean_p95_s": clean_p95_s, "contended_median_s": contended_median_s,
            "slow_step_s": slow_step_s, "external_proxy_median_mib": external_proxy_median_mib, "external_proxy_max_mib": external_proxy_max_mib,
        },
        "note": "Run-level classification from observable counters. Not a process attribution; contended/unknown runs are not reported as clean.",
    }
