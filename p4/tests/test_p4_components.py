# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""P4 unit/integration tests: native prefetch, closed-loop memory budget, recovery, fallbacks.

Uses stdlib unittest only. GPU tests are real CUDA tests and should be run when
no full generation is in flight.
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "p2"), str(ROOT / "p3"), str(ROOT / "p4")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.nn as nn

from openvta_p2.memory import BudgetExceeded, ResourceSnapshot
from openvta_p4.dynamic_memory import DynamicMemoryManager, DynamicMemoryPolicy, PressureLevel
from openvta_p4.native_prefetch import (
    NativeWeightPrefetchEngine, PrefetchError, PrefetchPolicy, PrefetchQueue, PrefetchRequest,
)
from openvta_p4.recovery import RecoveryController, RecoveryState, StallDetector
from openvta_p4.memory_budget import BudgetClosedLoop
from openvta_p4.environment import classify_environment


def snap(used, free, host=15000.0, pinned=0.0, total=8151.0):
    return ResourceSnapshot(captured_at="test", gpu_used_mib=used, gpu_free_mib=free, gpu_total_mib=total, host_total_mib=32557.0, host_used_mib=32557.0 - host, host_available_mib=host, pinned_reserved_mib=pinned)


class TestDynamicMemory(unittest.TestCase):
    def test_pressure_levels_and_windows(self):
        dm = DynamicMemoryManager(DynamicMemoryPolicy(gpu_min_free_mib=1024, gpu_hard_limit_mib=7700, host_soft_min_available_mib=8192))
        dm.soft_limit_mib = 7000.0
        r = dm.evaluate(snap(5000, 3151), record=True)
        self.assertEqual(r["level"], "normal")
        self.assertEqual(r["recommended_window"], 2)
        self.assertFalse(r["stop_new_prefetch"])
        r = dm.evaluate(snap(6800, 1351), record=True)
        self.assertEqual(r["level"], "elevated")
        self.assertEqual(r["recommended_window"], 1)
        r = dm.evaluate(snap(7000, 1151), record=True)
        self.assertEqual(r["level"], "pressure")
        self.assertTrue(r["stop_new_prefetch"])
        self.assertEqual(r["recommended_window"], 1)
        r = dm.evaluate(snap(6500, 500, host=7000), record=True)
        self.assertEqual(r["level"], "pressure")
        r = dm.evaluate(snap(7700, 451), record=True)
        self.assertEqual(r["level"], "critical")
        self.assertEqual(r["recommended_window"], 0)
        self.assertTrue(r["cleanup_recommended"])
        r = dm.evaluate(snap(5000, 3151, host=3500), record=True)
        self.assertEqual(r["level"], "critical")
        self.assertGreaterEqual(dm.pressure_events, 3)

    def test_dynamic_calibration_lowers_soft_limit_for_high_baseline(self):
        dm = DynamicMemoryManager(DynamicMemoryPolicy(gpu_min_free_mib=1024, gpu_hard_limit_mib=7700, gpu_baseline_allowance_mib=768))
        dm.ledger._gpu_probe = lambda: (2000.0, 6151.0, 8151.0)
        dm.ledger._host_probe = lambda: (32557.0, 17000.0, 15557.0)
        rec = dm.calibrate("test")
        self.assertEqual(rec["baseline_used_mib"], 1744.0)
        self.assertEqual(rec["baseline_excess_mib"], 976.0)
        self.assertEqual(dm.soft_limit_mib, 8151.0 - 1024.0 - 768.0)
        self.assertEqual(dm.hard_limit_mib, 7700.0)
        self.assertLess(dm.soft_limit_mib, dm.hard_limit_mib)

    def test_pinned_budget_and_release(self):
        dm = DynamicMemoryManager(DynamicMemoryPolicy(pinned_cap_mib=512))
        dm.ledger._gpu_probe = lambda: (500.0, 7651.0, 8151.0)
        dm.ledger._host_probe = lambda: (32557.0, 18000.0, 14557.0)
        r1 = dm.reserve_pinned("a", 400)
        with self.assertRaises(BudgetExceeded):
            dm.reserve_pinned("b", 200)
        dm.release_pinned(r1)
        self.assertEqual(dm.ledger.pinned_reserved_mib, 0.0)
        r2 = dm.reserve_pinned("c", 500)
        dm.release_pinned(r2)
        self.assertEqual(dm.ledger.pinned_reserved_mib, 0.0)


class TestStallDetector(unittest.TestCase):
    def test_step_time_stall(self):
        sd = StallDetector(min_stall_step_s=18.0, factor=2.0)
        for _ in range(5):
            r = sd.observe_step(10.0)
            self.assertFalse(r["stall"])
        r = sd.observe_step(22.0)
        self.assertTrue(r["stall"])
        self.assertIn("step_time", r["reasons"][0])
        r = sd.observe_step(10.5)
        self.assertFalse(r["stall"])

    def test_wddm_low_power_signature(self):
        sd = StallDetector(low_power_w=72.0, high_util_pct=90.0, low_power_consecutive=2)
        r = sd.observe_step(10.0, {"gpu_util_pct": 99.0, "gpu_power_w": 65.0})
        self.assertFalse(r["stall"])
        r = sd.observe_step(10.0, {"gpu_util_pct": 99.0, "gpu_power_w": 64.0})
        self.assertTrue(r["stall"])
        self.assertIn("WDDM-like", r["reasons"][0])
        r = sd.observe_step(10.0, {"gpu_util_pct": 99.0, "gpu_power_w": 129.0})
        self.assertFalse(r["stall"])


class TestRecoveryController(unittest.TestCase):
    def _make(self, health_ok=True, check_ok=True):
        calls = []

        def cleanup(reason):
            calls.append(("cleanup", reason))
            return {"health": {"probe_ok": health_ok}}

        cb = {
            "pause_prefetch": lambda r: calls.append(("pause", r)),
            "cancel_prefetch": lambda r: calls.append(("cancel", r)),
            "cleanup": cleanup,
            "enable_fallback": lambda r: (calls.append(("fallback", r)), {"window": 1})[1],
            "recovery_check": lambda: (calls.append(("check", "")), {"ok": check_ok, "free_mib": 2000})[1],
            "resume_normal": lambda: calls.append(("resume", "")),
            "fail_safe": lambda r, d=None: calls.append(("fail_safe", r)),
        }
        return RecoveryController(cb), calls

    def test_pressure_then_fallback_then_normal(self):
        ctrl, calls = self._make()
        r = ctrl.signal_pressure("unit_pressure")
        self.assertTrue(r["ok"])
        self.assertEqual(ctrl.state, RecoveryState.FALLBACK_MODE)
        self.assertTrue(ctrl.fallback_pending)
        states = [e.to_state for e in ctrl.events]
        self.assertEqual(states, ["MEMORY_PRESSURE", "PREFETCH_STOPPED", "RESOURCE_CLEANUP", "FALLBACK_MODE"])
        self.assertIn(("pause", "unit_pressure"), calls)
        self.assertIn(("cancel", "unit_pressure"), calls)
        self.assertIn(("cleanup", "unit_pressure"), calls)
        r = ctrl.note_fallback_step(True)
        self.assertTrue(r["recovered"])
        self.assertEqual(ctrl.state, RecoveryState.NORMAL)
        self.assertEqual(ctrl.recoveries, 1)
        self.assertEqual([e.to_state for e in ctrl.events][-2:], ["RECOVERY_CHECK", "NORMAL"])
        self.assertIn(("resume", ""), calls)

    def test_health_failure_enters_failed_safe(self):
        ctrl, calls = self._make(health_ok=False)
        r = ctrl.signal_pressure("oom_like")
        self.assertFalse(r["ok"])
        self.assertTrue(ctrl.failed_safe)
        self.assertEqual(ctrl.state, RecoveryState.FAILED_SAFE)
        before = len(ctrl.events)
        r2 = ctrl.signal_pressure("again")
        self.assertFalse(r2["ok"])
        self.assertEqual(len(ctrl.events), before)  # no further retries/transitions
        self.assertIn("fail_safe", [c[0] for c in calls])

    def test_failed_retry_or_recovery_check_enters_failed_safe(self):
        ctrl, _ = self._make(check_ok=False)
        ctrl.handle_oom("step", RuntimeError("CUDA out of memory"))
        self.assertEqual(ctrl.state, RecoveryState.FALLBACK_MODE)
        r = ctrl.note_fallback_step(True)
        self.assertFalse(r["recovered"])
        self.assertEqual(ctrl.state, RecoveryState.FAILED_SAFE)
        self.assertTrue(ctrl.failed_safe)
        ctrl2, _ = self._make()
        ctrl2.handle_oom("step", RuntimeError("oom"))
        r = ctrl2.note_fallback_step(False)
        self.assertFalse(r["recovered"])
        self.assertEqual(ctrl2.state, RecoveryState.FAILED_SAFE)

    def test_handle_oom_records_raw_error(self):
        ctrl, _ = self._make()
        r = ctrl.handle_oom("denoise_step_2", torch.cuda.OutOfMemoryError("CUDA out of memory: test"))
        self.assertTrue(r["ok"])
        self.assertEqual(len(ctrl.oom_events), 1)
        self.assertIn("CUDA out of memory", ctrl.oom_events[0]["error"])
        self.assertEqual(ctrl.state, RecoveryState.FALLBACK_MODE)


class TestPrefetchQueue(unittest.TestCase):
    def test_bounded_and_cancel_all(self):
        q = PrefetchQueue(maxsize=2)
        reqs = [PrefetchRequest(key=(0, i), step=0, group=i, slot=i % 2, blocks=(i,), nbytes=10, priority=5 - i) for i in range(2)]
        self.assertTrue(q.put(reqs[0]))
        self.assertTrue(q.put(reqs[1]))
        with self.assertRaises(PrefetchError):
            q.put(reqs[0])
        self.assertEqual(q.max_depth, 2)
        self.assertEqual(q.cancel_all(), 2)
        self.assertTrue(all(r.state == "cancelled" for r in reqs))
        self.assertEqual(q.size, 0)


class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(32, 32, bias=True)
        self.w2 = nn.Linear(32, 32, bias=True)

    def forward(self, x):
        return self.w2(torch.tanh(self.w1(x)))


class ToyTransformer(nn.Module):
    def __init__(self, n=6, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.transformer_blocks = nn.ModuleList([ToyBlock() for _ in range(n)])

    def forward(self, x):
        for b in self.transformer_blocks:
            x = b(x)
        return x


@unittest.skipUnless(torch.cuda.is_available(), "real CUDA required")
class TestNativePrefetchEngineGPU(unittest.TestCase):
    def test_async_equivalence_hits_and_no_leak(self):
        torch.manual_seed(123)
        ref = ToyTransformer(8, seed=7).eval()
        model = ToyTransformer(8, seed=7).eval()
        model.load_state_dict(ref.state_dict())
        x = torch.randn((4, 32), device="cuda", dtype=torch.float32)
        with torch.no_grad():
            expected = ref.to("cuda")(x).cpu()
        model.to("cpu")
        eng = NativeWeightPrefetchEngine(model, policy=PrefetchPolicy(group_size=2, window=2, pinned_budget_mib=64), device="cuda:0")
        try:
            pinfo = eng.pin_master()
            self.assertGreater(pinfo["bytes"], 0)
            info = eng.begin_run(2)
            self.assertEqual(info["groups"], 4)
            outs = []
            for step in range(2):
                eng.begin_step(step, final_step=(step == 1))
                with torch.no_grad():
                    y = model(x)
                torch.cuda.synchronize()
                outs.append(y.cpu())
                eng.end_step()
            metrics = eng.end_run()
            self.assertEqual(metrics.completed, 8)
            self.assertEqual(metrics.requested, 8)
            self.assertEqual(metrics.duplicate_loads, 0)
            # Toy compute is tiny relative to copy/event latency, so some real GPU
            # waits are expected even with window=2; output equivalence and counters
            # are the hard assertions here (real-run hit rates are measured separately).
            self.assertEqual(metrics.hits + metrics.misses, 8)
            self.assertGreaterEqual(metrics.hits, 4)
            self.assertEqual(metrics.bytes_copied, pinfo["bytes"] * 2)
            self.assertTrue(torch.allclose(outs[0], expected, atol=2e-4, rtol=2e-4))
            self.assertTrue(torch.allclose(outs[1], expected, atol=2e-4, rtol=2e-4))
            # All block params must be back on pinned CPU after end_run.
            for b in model.transformer_blocks:
                for p in b.parameters():
                    self.assertFalse(p.is_cuda)
                    self.assertTrue(p.is_pinned())
            self.assertTrue(all(r is None for r in eng._slots) or len(eng._slots) == 0)
        finally:
            eng.shutdown()

    def test_sync_mode_has_gpu_prefetch_wait(self):
        ref = ToyTransformer(6, seed=11).eval()
        model = ToyTransformer(6, seed=11).eval()
        model.load_state_dict(ref.state_dict())
        x = torch.randn((4, 32), device="cuda", dtype=torch.float32)
        with torch.no_grad():
            expected = ref.to("cuda")(x).cpu()
        eng = NativeWeightPrefetchEngine(model, policy=PrefetchPolicy(group_size=2, window=1, pinned_budget_mib=64, hit_wait_threshold_ms=0.01), device="cuda:0")
        try:
            eng.pin_master()
            eng.begin_run(1)
            eng.begin_step(0, final_step=True)
            with torch.no_grad():
                y = model(x)
            torch.cuda.synchronize()
            eng.end_step()
            metrics = eng.end_run()
            self.assertTrue(torch.allclose(y.cpu(), expected, atol=2e-4, rtol=2e-4))
            self.assertGreater(metrics.misses, 0)
            self.assertGreater(metrics.prefetch_wait_ms_total, 0.0)
            self.assertLess(metrics.hit_rate, 1.0)
        finally:
            eng.shutdown()

    def test_copy_failure_and_cleanup_retry(self):
        model = ToyTransformer(8, seed=3).eval()
        eng = NativeWeightPrefetchEngine(model, policy=PrefetchPolicy(group_size=2, window=2, pinned_budget_mib=64), device="cuda:0")
        original = eng.transfer.copy_group
        calls = {"n": 0}

        def flaky(*a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("injected H2D failure")
            return original(*a, **k)

        try:
            eng.pin_master()
            eng.begin_run(2)
            eng.begin_step(0, final_step=True)
            eng.transfer.copy_group = flaky
            with self.assertRaises(PrefetchError):
                model(torch.randn((4, 32), device="cuda"))
            self.assertEqual(eng.metrics.failed, 1)
            cleanup = eng.recover_cleanup("test")
            self.assertTrue(cleanup["health"]["probe_ok"])
            eng.reallocate_after_cleanup(1, reason="test_fallback")
            eng.transfer.copy_group = original
            eng.restart_step(0, final_step=True)
            with torch.no_grad():
                y = model(torch.randn((4, 32), device="cuda"))
            torch.cuda.synchronize()
            eng.end_step()
            eng.end_run()
            self.assertEqual(tuple(y.shape), (4, 32))
        finally:
            eng.shutdown()


@unittest.skipUnless(torch.cuda.is_available(), "real CUDA required")
class TestRealCudaOOMRecovery(unittest.TestCase):
    """Real torch.cuda.OutOfMemoryError via a process-local allocator fraction cap."""

    def _trigger_real_oom(self):
        torch.cuda.set_per_process_memory_fraction(0.5, 0)
        try:
            torch.empty(int(4096 * 2**20 // 4), dtype=torch.float32, device="cuda")
        finally:
            torch.cuda.set_per_process_memory_fraction(1.0, 0)

    def _callbacks(self, log):
        def cleanup(reason):
            torch.cuda.empty_cache()
            try:
                x = torch.ones(16, device="cuda")
                ok = float(x.sum().item()) == 16.0
                torch.cuda.synchronize()
                free, total = torch.cuda.mem_get_info(0)
                log.append(("cleanup", reason, ok, round(free / 2**20, 1)))
                return {"health": {"probe_ok": ok, "free_mib": round(free / 2**20, 1)}}
            except Exception as exc:
                log.append(("cleanup_fail", reason, str(exc)))
                return {"health": {"probe_ok": False, "error": str(exc)}}

        return {
            "pause_prefetch": lambda r: log.append(("pause", r)),
            "cancel_prefetch": lambda r: log.append(("cancel", r)),
            "cleanup": cleanup,
            "enable_fallback": lambda r: (log.append(("fallback", r)), {"window": 1})[1],
            "recovery_check": lambda: (log.append(("check", "")), {"ok": True, "free_mib": 2000})[1],
            "resume_normal": lambda: log.append(("resume", "")),
            "fail_safe": lambda r, d=None: log.append(("fail_safe", r)),
        }

    def test_oom_detected_cleaned_retried_and_persistent_oom_safe_stops(self):
        torch.cuda.empty_cache()
        log = []
        ctrl = RecoveryController(self._callbacks(log))
        try:
            self._trigger_real_oom()
        except torch.cuda.OutOfMemoryError as exc:
            res = ctrl.handle_oom("unit_real_oom", exc)
        else:
            self.fail("real CUDA OOM was not raised")
        self.assertTrue(res["ok"])
        self.assertEqual(ctrl.state, RecoveryState.FALLBACK_MODE)
        self.assertEqual(len(ctrl.oom_events), 1)
        self.assertIn("CUDA out of memory", ctrl.oom_events[0]["error"])
        # Retry exactly once with a real small CUDA op; then recovery check -> NORMAL.
        y = (torch.ones(32, device="cuda") * 2).sum().item()
        torch.cuda.synchronize()
        self.assertEqual(y, 64.0)
        r = ctrl.note_fallback_step(True)
        self.assertTrue(r["recovered"])
        self.assertEqual(ctrl.state, RecoveryState.NORMAL)
        self.assertEqual(ctrl.recoveries, 1)
        self.assertIn("cleanup", [c[0] for c in log])
        # Persistent OOM: second OOM after fallback must not be retried blindly -> FAILED_SAFE.
        log2 = []
        ctrl2 = RecoveryController(self._callbacks(log2))
        try:
            self._trigger_real_oom()
        except torch.cuda.OutOfMemoryError as exc:
            ctrl2.handle_oom("unit_real_oom_1", exc)
        ctrl2.fail_safe("retry_oom_persistent", {"attempt": 2})
        self.assertEqual(ctrl2.state, RecoveryState.FAILED_SAFE)
        before = len(ctrl2.events)
        again = ctrl2.signal_pressure("should_not_retry")
        self.assertFalse(again["ok"])
        self.assertEqual(len(ctrl2.events), before)
        # Context must still be usable after cleanup in this process.
        self.assertEqual(float((torch.ones(8, device="cuda") + 1).sum().item()), 16.0)


class _FakeEngine:
    def __init__(self, window=2, active=True, slots=2 * 560815360):
        self._window = window
        self._active = active
        self.metrics = type("M", (), {"slot_bytes": slots})()


class TestClosedLoopBudget(unittest.TestCase):
    def _dm(self, soft=7000.0):
        dm = DynamicMemoryManager(DynamicMemoryPolicy(gpu_min_free_mib=1024, gpu_hard_limit_mib=7700, host_soft_min_available_mib=8192, normal_window=2, pressure_window=1))
        dm.soft_limit_mib = soft
        return dm

    def test_windows_and_independent_hard_guard(self):
        dm = self._dm()
        bl = BudgetClosedLoop(dm, nonblock_gpu_mib=22.0, slot_group_mib=534.84, queue_max=8)
        eng = _FakeEngine(window=2)
        d = bl.decide(snapshot=snap(5000, 3151, host=15000), engine=eng)
        self.assertEqual(d["window"], 2); self.assertEqual(d["action"], "hold"); self.assertTrue(d["allow_admission"]); self.assertFalse(d["hard_guard_triggered"])
        d = bl.decide(snapshot=snap(6900, 1251, host=15000), engine=eng)
        self.assertEqual(d["window"], 1); self.assertEqual(d["action"], "shrink"); self.assertTrue(d["allow_admission"])
        d = bl.decide(snapshot=snap(7100, 1051, host=15000), engine=eng)
        # PRESSURE uses bounded window=1 prefetch, not full stop; stop_new_prefetch is
        # reserved for window=0. The bounded fallback flag records the pressure mode.
        self.assertEqual(d["window"], 1); self.assertFalse(d["stop_new_prefetch"]); self.assertTrue(d["bounded_window1_fallback"])
        d = bl.decide(snapshot=snap(7800, 351, host=15000), engine=eng)
        self.assertEqual(d["window"], 0); self.assertEqual(d["action"], "stop_and_cleanup"); self.assertFalse(d["allow_admission"]); self.assertEqual(d["queue_limit"], 0); self.assertTrue(d["hard_guard_triggered"])
        d = bl.decide(snapshot=snap(5000, 3151, host=3900), engine=eng)
        self.assertEqual(d["window"], 0); self.assertTrue(d["hard_guard_triggered"])
        # stale engine window=1, soft=7500: normal recommends 2, but +one slot would
        # cross the independent hard guard -> upsize denied and held at current 1.
        dm2 = self._dm(soft=7500.0)
        bl2 = BudgetClosedLoop(dm2, nonblock_gpu_mib=22.0, slot_group_mib=534.84, queue_max=8)
        d = bl2.decide(snapshot=snap(7200, 951, host=15000), engine=_FakeEngine(window=1))
        self.assertEqual(d["recommended_window"], 2)
        self.assertEqual(d["window"], 1); self.assertEqual(d["action"], "hold"); self.assertIn("upsize denied", " ".join(d["reasons"])); self.assertEqual(bl2.denied_upsizes, 1)
        self.assertEqual(bl.decisions_count, 5)

    def test_accounting_domains_are_separate(self):
        dm = self._dm()
        bl = BudgetClosedLoop(dm, nonblock_gpu_mib=22.0, slot_group_mib=534.84)
        acc = bl.accounting(snap(5200, 2951, host=15000), engine=_FakeEngine(window=2), label="t")
        for k in ("system_gpu_used_mib", "torch_allocated_mib", "torch_reserved_mib", "openvta_nonblock_gpu_mib", "openvta_slots_mib", "openvta_weights_resident_mib", "external_gpu_used_proxy_mib"):
            self.assertIn(k, acc)
        self.assertEqual(acc["openvta_weights_resident_mib"], round(22.0 + 2 * 560815360 / 2**20, 2))
        self.assertNotIn("total_used_sum", acc)


class TestEnvironmentClassification(unittest.TestCase):
    def _monitor(self, tmp, used=4800.0):
        import csv
        p = Path(tmp) / "monitor.csv"
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "elapsed_s", "phase", "gpu_used_mib", "gpu_free_mib", "gpu_total_mib", "gpu_util_pct", "gpu_power_w", "gpu_temp_c"])
            for i in range(10):
                w.writerow([f"t{i}", i, "denoise", used, 8151 - used, 8151, 99, 128, 67])
        return p

    def test_clean_contended_unknown(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            mp = self._monitor(td)
            clean_steps = [{"step_s": 10.0, "forward_s": 9.4} for _ in range(50)]
            clean_dec = [{"accounting": {"external_gpu_used_proxy_mib": 100.0}} for _ in range(4)]
            c = classify_environment(steps=clean_steps, monitor_csv=mp, budget_decisions=clean_dec)
            self.assertEqual(c["label"], "clean")
            slow_steps = [{"step_s": 12.8, "forward_s": 12.1} for _ in range(50)]
            cont_dec = [{"accounting": {"external_gpu_used_proxy_mib": 900.0}} for _ in range(4)]
            c = classify_environment(steps=slow_steps, monitor_csv=mp, budget_decisions=cont_dec)
            self.assertEqual(c["label"], "contended")
            cold_dec = [{"accounting": {"external_gpu_used_proxy_mib": 50.0}} for _ in range(4)]
            c = classify_environment(steps=slow_steps, monitor_csv=mp, budget_decisions=cold_dec)
            self.assertEqual(c["label"], "unknown")
            mixed = [{"step_s": 10.0, "forward_s": 9.4} for _ in range(40)] + [{"step_s": 12.8, "forward_s": 12.1} for _ in range(10)]
            c = classify_environment(steps=mixed, monitor_csv=mp, budget_decisions=cold_dec)
            self.assertEqual(c["label"], "unknown")


class TestP4FallbacksGPU(unittest.TestCase):
    def _ref_and_model(self, n=8):
        torch.manual_seed(91)
        ref = ToyTransformer(n, seed=5).eval()
        model = ToyTransformer(n, seed=5).eval()
        model.load_state_dict(ref.state_dict())
        x = torch.randn((4, 32), device="cuda")
        with torch.no_grad():
            expected = ref.to("cuda")(x).cpu()
        return model, x, expected

    def test_pinned_failure_to_pageable_window1_sync(self):
        model, x, expected = self._ref_and_model(8)
        eng = NativeWeightPrefetchEngine(model, policy=PrefetchPolicy(group_size=2, window=2, pinned_budget_mib=64, inject_pin_failure=True, allow_pageable_fallback=True), device="cuda:0")
        try:
            info = eng.pin_master()
            self.assertEqual(info["mode"], "pageable_fallback")
            self.assertEqual(info["pinned_attempts"], 1)
            self.assertEqual(info["pageable_attempts"], 1)
            self.assertEqual(eng.metrics.pinned_master_bytes, 0)
            self.assertGreater(eng.metrics.host_master_bytes, 0)
            self.assertEqual(eng.metrics.pin_failure_count, 1)
            self.assertFalse(eng.policy.non_blocking)
            self.assertTrue(eng.transfer.allow_pageable_sources)
            binfo = eng.begin_run(2)
            self.assertEqual(binfo["window"], 1)  # forced fallback window
            eng.begin_step(0, final_step=True)
            with torch.no_grad():
                y = model(x)
            torch.cuda.synchronize()
            eng.end_step()
            m = eng.end_run()
            self.assertTrue(torch.allclose(y.cpu(), expected, atol=2e-4, rtol=2e-4))
            self.assertEqual(m.master_mode, "pageable_fallback")
            self.assertEqual(m.window, 1)
            evs = [e["event"] for e in eng._event_log]
            self.assertIn("pinned_master_failed", evs)
            self.assertIn("pageable_fallback_ready", evs)
            self.assertEqual(sum(1 for e in evs if e == "pinned_master_failed"), 1)  # no unbounded retry
            self.assertFalse(any(p.is_pinned() for b in model.transformer_blocks for p in b.parameters()))
        finally:
            eng.shutdown()

    def test_window0_admission_rejects_and_on_demand_copy_is_correct(self):
        model, x, expected = self._ref_and_model(8)
        eng = NativeWeightPrefetchEngine(model, policy=PrefetchPolicy(group_size=2, window=2, pinned_budget_mib=64), device="cuda:0")
        try:
            eng.pin_master(); eng.begin_run(2)
            eng.set_admission(False, queue_limit=0, reason="test_window_zero")
            eng.begin_step(0, final_step=True)
            with torch.no_grad():
                y = model(x)
            torch.cuda.synchronize()
            eng.end_step()
            m = eng.end_run()
            self.assertTrue(torch.allclose(y.cpu(), expected, atol=2e-4, rtol=2e-4))
            self.assertGreaterEqual(m.rejected_admissions, 3)
            self.assertGreaterEqual(m.on_demand_loads, 4)
            self.assertEqual(m.completed, 0)
            self.assertEqual(m.failed, 0)
        finally:
            eng.shutdown()

    def test_reconfigure_window_shrink_and_grow_between_steps(self):
        model, x, expected = self._ref_and_model(8)
        eng = NativeWeightPrefetchEngine(model, policy=PrefetchPolicy(group_size=2, window=2, pinned_budget_mib=64), device="cuda:0")
        try:
            eng.pin_master(); eng.begin_run(2)
            for step in range(3):
                if step == 1:
                    r = eng.reconfigure_window(1, reason="budget_shrink")
                    self.assertEqual(r["window"], 1)
                if step == 2:
                    r = eng.reconfigure_window(2, reason="budget_grow")
                    self.assertEqual(r["window"], 2)
                eng.begin_step(step, final_step=(step == 2))
                with torch.no_grad():
                    y = model(x)
                torch.cuda.synchronize()
                self.assertTrue(torch.allclose(y.cpu(), expected, atol=2e-4, rtol=2e-4))
                eng.end_step()
            m = eng.end_run()
            self.assertEqual(m.window_changes, 2)
            self.assertEqual(len(eng.summary()["window_changes"]), 2)
            self.assertTrue(all(c["to"] in (1, 2) for c in eng.summary()["window_changes"]))
        finally:
            eng.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
