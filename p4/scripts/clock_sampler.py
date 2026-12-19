#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Lightweight independent GPU clock/power/temp/util sampler (not part of the 1 Hz monitor)."""
from __future__ import annotations
import argparse, csv, subprocess, time
from datetime import datetime
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--interval", type=float, default=5.0)
ap.add_argument("--stop-file", default=None)
ap.add_argument("--max-s", type=float, default=9000.0)
args = ap.parse_args()
out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
stop = Path(args.stop_file) if args.stop_file else None
t0 = time.time()
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["timestamp", "elapsed_s", "clocks_gr_mhz", "clocks_mem_mhz", "power_w", "temp_c", "util_pct", "gpu_used_mib", "gpu_free_mib", "clocks_event_reasons"])
    while time.time() - t0 < args.max_s and not (stop and stop.exists()):
        row = [datetime.now().astimezone().isoformat(), round(time.time() - t0, 2)]
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=clocks.gr,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
            vals = [x.strip() for x in r.stdout.strip().split(",")]
            row += vals
            r2 = subprocess.run(["nvidia-smi", "--query-gpu=clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_slowdown", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
            row.append(r2.stdout.strip().replace("\n", " | "))
        except Exception as exc:
            row += ["", "", "", "", "", "", "", f"{type(exc).__name__}: {exc}"]
        w.writerow(row); f.flush()
        time.sleep(args.interval)
