#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Run P4 native-prefetch experiments with real CogVideoX-2B generations."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p2"))
sys.path.insert(0, str(ROOT / "p3"))
sys.path.insert(0, str(ROOT / "p4"))

from openvta_p4.dynamic_memory import DynamicMemoryPolicy
from openvta_p4.native_prefetch import PrefetchPolicy
from openvta_p4.runtime import P4Runtime, now_iso


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--frames", type=int, default=49)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--guidance", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--window", type=int, default=None, help="override prefetch window (1=sync control, 2=async)")
    ap.add_argument("--sync", action="store_true", help="force window=1 sync control")
    ap.add_argument("--group-size", type=int, default=5)
    ap.add_argument("--queue-max", type=int, default=8)
    ap.add_argument("--normal-window", type=int, default=2)
    ap.add_argument("--fallback-window", type=int, default=1)
    ap.add_argument("--gpu-min-free-mib", type=float, default=1024.0)
    ap.add_argument("--gpu-hard-limit-mib", type=float, default=7700.0)
    ap.add_argument("--pinned-cap-mib", type=float, default=4096.0)
    ap.add_argument("--host-soft-available-mib", type=float, default=8192.0)
    ap.add_argument("--inject-pressure-step", type=int, default=None)
    ap.add_argument("--inject-oom-step", type=int, default=None)
    ap.add_argument("--inject-oom-persistent", action="store_true")
    ap.add_argument("--inject-stall-step", type=int, default=None)
    ap.add_argument("--inject-decode-oom", action="store_true", help="arm process-local allocator cap before VAE decode to raise a real CUDA OOM")
    ap.add_argument("--inject-decode-oom-persistent", action="store_true", help="arm the decode OOM on every decode attempt (must reach FAILED_SAFE)")
    ap.add_argument("--inject-pin-fail", action="store_true", help="controlled pin_memory failure on the first pinned master attempt; exercises pageable+window1 fallback")
    ap.add_argument("--decode-fallback-tile", default="160x120", help="HxW sample tile (height x width) used for the single decode-OOM retry; only height=160 yields exact 480")
    ap.add_argument("--decode-inject-fraction", type=float, default=0.40)
    ap.add_argument("--decode-inject-pad-mib", type=int, default=1024)
    ap.add_argument("--prompt-file", default=None, help="custom prompt text file (requires --prompt-embeds and --allow-custom-prompt)")
    ap.add_argument("--prompt-embeds", default=None, help="custom T5 negative+positive prompt embedding cache (.pt)")
    ap.add_argument("--allow-custom-prompt", action="store_true")
    ap.add_argument("--model-dir", default=None, help="CogVideoX-2B local directory (default: $OPENVTA_MODEL_DIR or <repo>/p1/models/cogvideox-2b)")
    ap.add_argument("--expect-failed-safe", action="store_true")
    ap.add_argument("--monitor-interval", type=float, default=1.0)
    args = ap.parse_args()
    out_root = Path(args.out_root).resolve()
    if out_root.exists():
        raise SystemExit(f"refusing to reuse existing output root: {out_root}")
    out_root.mkdir(parents=True, exist_ok=False)
    normal_win = 1 if args.sync else (int(args.window) if args.window in (1, 2, 3) else int(args.normal_window))
    pol = DynamicMemoryPolicy(
        gpu_min_free_mib=args.gpu_min_free_mib, gpu_hard_limit_mib=args.gpu_hard_limit_mib,
        pinned_cap_mib=args.pinned_cap_mib, host_soft_min_available_mib=args.host_soft_available_mib,
        normal_window=normal_win, pressure_window=args.fallback_window,
    )
    try:
        dec_tile = tuple(int(x) for x in args.decode_fallback_tile.lower().split("x"))
        assert len(dec_tile) == 2
    except Exception:
        raise SystemExit("--decode-fallback-tile must be HxW, e.g. 144x160")
    pf_pol = PrefetchPolicy(group_size=args.group_size, window=(1 if args.sync else (args.window or args.normal_window)), queue_max=args.queue_max, pinned_budget_mib=args.pinned_cap_mib, inject_pin_failure=args.inject_pin_fail)
    prompt_embeds = Path(args.prompt_embeds).resolve() if args.prompt_embeds else None
    prompt_file = Path(args.prompt_file).resolve() if args.prompt_file else None
    runtime = P4Runtime(
        model_dir=(Path(args.model_dir).resolve() if args.model_dir else None),
        prompt_embeds_path=prompt_embeds, prompt_file=prompt_file,
        allow_custom_prompt=bool(args.allow_custom_prompt or args.prompt_embeds or args.prompt_file),
        inject_decode_oom=args.inject_decode_oom, inject_decode_oom_persistent=args.inject_decode_oom_persistent,
        decode_fallback_tile=dec_tile, inject_pin_failure=args.inject_pin_fail,
        decode_inject_fraction=args.decode_inject_fraction, decode_inject_pad_mib=args.decode_inject_pad_mib,
        dynamic_policy=pol, prefetch_policy=pf_pol, monitor_interval=args.monitor_interval,
        inject_pressure_step=args.inject_pressure_step, inject_oom_step=args.inject_oom_step,
        inject_oom_persistent=args.inject_oom_persistent, inject_stall_step=args.inject_stall_step,
        sync_only=args.sync, normal_window=args.normal_window, fallback_window=args.fallback_window,
    )
    t0 = time.perf_counter()
    summary = {
        "schema_version": 2, "task": "OPENVTA-P4-RELEASE-READINESS-001", "out_root": str(out_root),
        "started_at": now_iso(), "parameters": {"runs": args.runs, "steps": args.steps, "frames": args.frames, "width": args.width, "height": args.height, "guidance": args.guidance, "seed": args.seed, "fps": args.fps},
        "mode": {"sync": args.sync, "window": pf_pol.window, "normal_window": args.normal_window, "fallback_window": args.fallback_window, "group_size": args.group_size, "prompt_file": str(prompt_file) if prompt_file else None, "prompt_embeds": str(prompt_embeds) if prompt_embeds else None, "prompt_custom": bool(args.prompt_embeds or args.prompt_file)},
        "injection": {"pressure_step": args.inject_pressure_step, "oom_step": args.inject_oom_step, "oom_persistent": args.inject_oom_persistent, "stall_step": args.inject_stall_step, "decode_oom": args.inject_decode_oom, "decode_oom_persistent": args.inject_decode_oom_persistent, "decode_inject_fraction": args.decode_inject_fraction, "decode_inject_pad_mib": args.decode_inject_pad_mib, "pin_failure": args.inject_pin_fail, "decode_fallback_tile": list(dec_tile)},
        "runs": [], "status": "failed",
    }
    exit_code = 1
    try:
        print(f"[p4] out={out_root} runs={args.runs} steps={args.steps} sync={args.sync} window={pf_pol.window} seed={args.seed}", flush=True)
        setup = runtime.start()
        summary["setup"] = setup
        print(f"[p4] setup={json.dumps({k: v for k, v in setup.items() if k not in ('pin_master',)}, ensure_ascii=False)[:600]}", flush=True)
        t5 = None
        t5p = ROOT / "p2" / "evidence" / "g2" / "t5_cpu_encode_v2.json"
        if t5p.exists():
            t5 = json.loads(t5p.read_text(encoding="utf-8"))
            summary["t5_prompt_prep_s"] = t5.get("total_s")
        all_ok = True
        all_expected_safe = True
        for i in range(1, args.runs + 1):
            run_dir = out_root / f"run-{i:02d}"
            inject_this = i == 1
            print(f"[p4] ===== run {i}/{args.runs} =====", flush=True)
            m = runtime.run_generation(
                run_dir, steps=args.steps, frames=args.frames, width=args.width, height=args.height,
                guidance=args.guidance, seed=args.seed, fps=args.fps, run_label=f"run-{i:02d}",
                window=(1 if (args.sync and args.window is None) else args.window),
                inject_pressure_step=(args.inject_pressure_step if inject_this else None),
                inject_oom_step=(args.inject_oom_step if inject_this else None),
                inject_oom_persistent=(args.inject_oom_persistent if inject_this else False),
                inject_stall_step=(args.inject_stall_step if inject_this else None),
            )
            st = m.get("status")
            if args.expect_failed_safe:
                # Only failed_safe is an acceptable outcome in this mode; a surprise
                # success must be reported as unexpected, not as "expected safe".
                ok = st == "failed_safe"
                expected_safe = ok
                all_ok = False
                all_expected_safe = all_expected_safe and ok
            else:
                ok = st == "success"
                expected_safe = False
                all_ok = all_ok and ok
                all_expected_safe = all_expected_safe and ok
            summary["runs"].append({
                "run": i, "run_dir": str(run_dir), "status": st,
                "total_s": m.get("timings", {}).get("total_s"), "denoise_s": m.get("timings", {}).get("denoise_s"),
                "decode_s": m.get("timings", {}).get("decode_s"), "mean_step_s": m.get("timings", {}).get("mean_step_s"),
                "max_step_s": m.get("timings", {}).get("max_step_s"), "mp4": (m.get("output") or {}).get("mp4_path"),
                "mp4_bytes": (m.get("output") or {}).get("mp4_bytes"), "mp4_sha256": (m.get("output") or {}).get("mp4_sha256"),
                "gpu_peak_used_mib": m.get("monitor", {}).get("gpu_peak_used_mib"),
                "gpu_min_free_mib": m.get("monitor", {}).get("gpu_min_free_mib"),
                "host_min_available_mib": m.get("monitor", {}).get("host_min_available_mib"),
                "recoveries": m.get("recovery", {}).get("recoveries"), "failed_safe": m.get("recovery", {}).get("failed_safe"),
                "prefetch_hit_rate": (m.get("native_prefetch", {}).get("metrics") or {}).get("hit_rate"),
                "prefetch_wait_ms_total": (m.get("native_prefetch", {}).get("metrics") or {}).get("prefetch_wait_ms_total"),
                "environment": (m.get("p4", {}).get("environment") or {}).get("label"),
                "environment_reasons": (m.get("p4", {}).get("environment") or {}).get("reasons"),
                "budget_stops": (m.get("p4", {}).get("budget") or {}).get("stops"),
                "window_changes": len(m.get("p4", {}).get("window_changes") or []),
                "forward_gpu_s_mean": (m.get("p4", {}).get("forward_profile") or {}).get("forward_gpu_s_mean"),
                "forward_share_pct": (m.get("p4", {}).get("forward_profile") or {}).get("forward_share_of_step_pct"),
                "decode_fallback": m.get("p4", {}).get("decode_fallback"),
                "error": m.get("error"),
            })
            print(f"[p4] run {i} status={st} total={m.get('timings', {}).get('total_s')}s env={summary['runs'][-1]['environment']}", flush=True)
        summary["all_runs_success"] = all_ok
        summary["all_expected_outcomes"] = all_expected_safe
        if args.expect_failed_safe:
            summary["status"] = "expected_failed_safe_achieved" if all_expected_safe else "unexpected_outcome"
            exit_code = 0 if all_expected_safe else 2
        else:
            summary["status"] = "success" if all_ok else "completed_with_failures"
            exit_code = 0 if all_ok else 2
    except BaseException as exc:
        import traceback
        traceback.print_exc()
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
    finally:
        try:
            stop = runtime.stop()
            summary["stop"] = {"errors": stop.get("errors"), "engine_events_count": (stop.get("engine") or {}).get("events_count"), "final_memory": (stop.get("final_memory") or {}).get("policy")}
        except Exception as exc:
            summary["stop_error"] = f"{type(exc).__name__}: {exc}"
        summary["script_total_s"] = round(time.perf_counter() - t0, 3)
        summary["finished_at"] = now_iso()
        (out_root / "experiment-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[p4] finished status={summary['status']} script_total={summary['script_total_s']}s summary={out_root / 'experiment-summary.json'}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
