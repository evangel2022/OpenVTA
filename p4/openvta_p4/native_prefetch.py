# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""OpenVTA-native weight-level asynchronous prefetch engine for CogVideoX-2B.

Design (owned by OpenVTA; no diffusers group-offload hooks are used):

* All 30 transformer blocks are split into equal groups (default 5 blocks).
* A *pinned CPU master* keeps every block's weights in page-locked host memory
  (bounded by the dynamic pinned budget, default 4096 MiB; actual ~3.21 GB).
  Weights never need D2H during a run: the CPU master stays resident.
* A small ring of pre-allocated GPU *slots* holds the active prefetch window.
  Each slot owns one group's parameter tensors and is reused for later groups.
* Forward pre/post hooks on the real transformer blocks swap parameter data
  pointers between the pinned CPU master and the GPU slot for the current
  group. The model forward code itself is unchanged.
* H2D copies run on a dedicated CUDA copy stream. CUDA events synchronise
  compute-stream waits and slot-reuse waits. The prefetch worker thread issues
  the copies asynchronously while compute runs on the previous group.
* The queue is bounded; requests are deduplicated per (step, group); pending
  requests can be cancelled; failures are captured with raw errors.
* Metrics: requested/completed/cancelled/failed, bytes, copy latency, queue
  wait, **GPU-stall-free hit/miss** (hit = pre-hook compute-stream wait event
  elapsed <= hit_wait_threshold_ms, default 0.5 ms; NOT "copy finished before
  the CPU arrived": the CPU can wait for a copy while the GPU is still busy;
  cpu_prefetch_wait_ms is reported separately), GPU wait-event time,
  duplicate-load attempts, max queue depth.

Sync control mode is supported with ``window=1`` (same code path, one slot,
copy happens between groups rather than overlapping compute).
"""

from __future__ import annotations

import gc
import heapq
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Callable

import torch


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


class PrefetchError(RuntimeError):
    pass


class PrefetchCancelled(PrefetchError):
    pass


@dataclass(frozen=True)
class PrefetchPolicy:
    group_size: int = 5
    window: int = 2
    queue_max: int = 8
    pinned_budget_mib: float = 4096.0
    non_blocking: bool = True
    hit_wait_threshold_ms: float = 0.5
    allow_pageable_fallback: bool = True
    pageable_fallback_window: int = 1
    inject_pin_failure: bool = False

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class PrefetchRequest:
    key: tuple[int, int]  # (step, group)
    step: int
    group: int
    slot: int
    blocks: tuple[int, ...]
    nbytes: int
    priority: int = 0
    state: str = "queued"  # queued | running | ready | cancelled | failed
    enqueued_at: str = field(default_factory=now_iso)
    started_at: str | None = None
    finished_at: str | None = None
    enqueued_perf: float = 0.0
    started_perf: float | None = None
    finished_perf: float | None = None
    copy_event: Any = None
    wait_free_event: Any = None
    copy_ms: float | None = None
    queue_wait_ms: float | None = None
    latency_ms: float | None = None
    hit: bool | None = None
    wait_ms: float | None = None
    cpu_wait_ms: float = 0.0
    error: str | None = None
    cancel_requested: bool = False

    def brief(self) -> dict:
        return {
            "key": list(self.key), "step": self.step, "group": self.group, "slot": self.slot,
            "nbytes": self.nbytes, "state": self.state, "copy_ms": self.copy_ms,
            "queue_wait_ms": self.queue_wait_ms, "latency_ms": self.latency_ms,
            "hit": self.hit, "wait_ms": self.wait_ms, "error": self.error,
        }


@dataclass
class PrefetchMetrics:
    requested: int = 0
    completed: int = 0
    cancelled: int = 0
    failed: int = 0
    hits: int = 0
    misses: int = 0
    duplicate_loads: int = 0
    dedup_enqueues: int = 0
    bytes_copied: int = 0
    copy_ms_total: float = 0.0
    copy_ms_max: float = 0.0
    queue_wait_ms_total: float = 0.0
    queue_wait_ms_max: float = 0.0
    latency_ms_total: float = 0.0
    latency_ms_max: float = 0.0
    prefetch_wait_ms_total: float = 0.0
    prefetch_wait_ms_max: float = 0.0
    cpu_prefetch_wait_ms_total: float = 0.0
    cpu_prefetch_wait_ms_max: float = 0.0
    wait_events: int = 0
    max_queue_depth: int = 0
    steps: int = 0
    groups_needed: int = 0
    bytes_per_group: int = 0
    pinned_master_bytes: int = 0
    slot_bytes: int = 0
    window: int = 0
    group_size: int = 0
    num_blocks: int = 0
    # P4 hardening / closed-loop accounting
    rejected_admissions: int = 0
    on_demand_loads: int = 0
    window_changes: int = 0
    pin_failure_count: int = 0
    master_mode: str = "pinned"
    host_master_bytes: int = 0
    pinned_fallback_seconds: float = 0.0

    @property
    def hit_rate(self) -> float | None:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else None

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["hit_rate"] = self.hit_rate
        d["gpu_stall_free_rate"] = self.hit_rate
        return d


class PrefetchQueue:
    """Bounded priority queue for PrefetchRequest items (used by PrefetchWorker)."""

    def __init__(self, maxsize: int = 8, on_depth: Callable[[int, int], None] | None = None):
        self.maxsize = max(1, int(maxsize))
        self._cond = threading.Condition(threading.RLock())
        self._heap: list[tuple[int, int, PrefetchRequest]] = []
        self._seq = 0
        self._closed = False
        self._on_depth = on_depth
        self.max_depth = 0

    @property
    def size(self) -> int:
        with self._cond:
            return len(self._heap)

    def put(self, req: PrefetchRequest) -> bool:
        with self._cond:
            if self._closed:
                return False
            if len(self._heap) >= self.maxsize:
                raise PrefetchError(f"native prefetch queue full (maxsize={self.maxsize})")
            self._seq += 1
            heapq.heappush(self._heap, (req.priority, self._seq, req))
            self.max_depth = max(self.max_depth, len(self._heap))
            if self._on_depth:
                self._on_depth(len(self._heap), self.max_depth)
            self._cond.notify_all()
            return True

    def get(self, timeout: float = 0.5) -> PrefetchRequest | None:
        with self._cond:
            if not self._heap:
                self._cond.wait(timeout=timeout)
            if not self._heap:
                return None
            return heapq.heappop(self._heap)[2]

    def cancel_all(self) -> int:
        with self._cond:
            n = 0
            for _, _, req in self._heap:
                if req.state == "queued" and not req.cancel_requested:
                    req.cancel_requested = True
                    req.state = "cancelled"
                    n += 1
            self._heap.clear()
            self._cond.notify_all()
            return n

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def clear(self) -> None:
        with self._cond:
            self._heap.clear()


class TransferManager:
    """Owns one H2D copy stream and records wait/complete CUDA events."""

    def __init__(self, device: str | torch.device = "cuda:0"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; native prefetch requires a real CUDA device")
        self.device = torch.device(device)
        with torch.cuda.device(self.device):
            self.copy_stream = torch.cuda.Stream(device=self.device)
        self.copies = 0
        self.bytes_copied = 0
        self.copy_errors: list[str] = []
        self.allow_pageable_sources = False

    def record_free_event(self) -> torch.cuda.Event:
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self.device))
        return ev

    def copy_group(
        self,
        src_groups: list[list[torch.Tensor]],
        slot_groups: list[list[torch.Tensor]],
        wait_free_event: torch.cuda.Event | None = None,
        non_blocking: bool = True,
    ) -> tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]:
        """Copy pinned CPU master tensors into pre-allocated GPU slot tensors."""
        if len(src_groups) != len(slot_groups):
            raise PrefetchError("source/slot group length mismatch")
        nbytes = 0
        with torch.cuda.stream(self.copy_stream):
            if wait_free_event is not None:
                self.copy_stream.wait_event(wait_free_event)
            copy_start = torch.cuda.Event(enable_timing=True)
            copy_start.record(self.copy_stream)
            for src_block, dst_block in zip(src_groups, slot_groups):
                if len(src_block) != len(dst_block):
                    raise PrefetchError("source/slot block tensor count mismatch")
                for s, d in zip(src_block, dst_block):
                    if s.shape != d.shape or s.dtype != d.dtype:
                        raise PrefetchError(f"tensor shape/dtype mismatch: {tuple(s.shape)} vs {tuple(d.shape)}")
                    if not s.is_pinned() and not self.allow_pageable_sources:
                        raise PrefetchError("native prefetch source tensor is not pinned (and pageable fallback is not enabled)")
                    d.copy_(s, non_blocking=non_blocking)
                    nbytes += s.numel() * s.element_size()
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(self.copy_stream)
        self.copies += 1
        self.bytes_copied += nbytes
        return ev, copy_start, ev

    def synchronize(self) -> None:
        self.copy_stream.synchronize()


class PrefetchWorker(threading.Thread):
    """Background worker executing real CUDA H2D copies for native prefetch requests."""

    def __init__(self, engine: "NativeWeightPrefetchEngine", name: str = "openvta-native-prefetch-worker"):
        super().__init__(name=name, daemon=True)
        self.engine = engine
        self.stop_event = threading.Event()
        self._busy = threading.Event()

    def run(self) -> None:
        while not self.stop_event.is_set():
            req = self.engine.queue.get(timeout=0.25)
            if req is None:
                continue
            if req.state == "cancelled" or req.cancel_requested:
                req.state = "cancelled"
                self.engine._on_cancelled(req)
                continue
            if self.engine.paused:
                # A paused engine must not start new transfers; leave the request pending
                # for cancellation/reconfigure to handle. Never block a needed pre-hook.
                req.state = "cancelled"
                req.cancel_requested = True
                self.engine._on_cancelled(req)
                continue
            self._busy.set()
            try:
                self.engine._execute_request(req)
            finally:
                self._busy.clear()

    def shutdown(self) -> None:
        self.stop_event.set()
        self.join(timeout=10)


class NativeWeightPrefetchEngine:
    """Sliding-window weight prefetch with pinned CPU master and reusable GPU slots."""

    def __init__(
        self,
        transformer: Any,
        *,
        policy: PrefetchPolicy | None = None,
        transfer: TransferManager | None = None,
        device: str | torch.device = "cuda:0",
        log_fn: Callable[[str], None] | None = None,
    ):
        self.transformer = transformer
        self.policy = policy or PrefetchPolicy()
        self.device = torch.device(device)
        self.transfer = transfer or TransferManager(device)
        self.log_fn = log_fn or (lambda msg: None)
        self.blocks = list(transformer.transformer_blocks)
        self.num_blocks = len(self.blocks)
        self.group_size = int(self.policy.group_size)
        if self.num_blocks % self.group_size != 0:
            raise ValueError(f"num_blocks={self.num_blocks} must be divisible by group_size={self.group_size}")
        self.num_groups = self.num_blocks // self.group_size
        self.groups: list[list[int]] = [list(range(g * self.group_size, (g + 1) * self.group_size)) for g in range(self.num_groups)]
        self._pinned: list[list[list[torch.Tensor]]] = []
        self._pinned_names: list[list[list[str]]] = []
        self._slot_layout: list[list[list[int]]] = []
        self._slots: list[list[list[torch.Tensor]]] = []
        self._slot_free_events: list[Any] = []
        self._window = int(self.policy.window)
        self._paused = False
        self.paused = False
        self._hooks: list[Any] = []
        self._requests: dict[tuple[int, int], PrefetchRequest] = {}
        self._enqueued_keys: set[tuple[int, int]] = set()
        self._executed_keys: set[tuple[int, int]] = set()
        self._swapped_groups: set[int] = set()
        self._step_idx = -1
        self._final_step = False
        self._wait_pairs: list[tuple[PrefetchRequest, torch.cuda.Event, torch.cuda.Event]] = []
        self._active = False
        self._pinned_ready = False
        self._run_metrics: list[PrefetchMetrics] = []
        self.metrics = PrefetchMetrics(window=self._window, group_size=self.group_size, num_blocks=self.num_blocks)
        self.queue = PrefetchQueue(maxsize=self.policy.queue_max, on_depth=self._on_depth)
        self.worker = PrefetchWorker(self)
        self.worker.start()
        self._lock = threading.RLock()
        self._event_log: list[dict] = []
        self._pin_s: float | None = None
        self._slot_alloc_s: float | None = None
        self._prefetch_hit_rate = None
        # P4 closed-loop / fallback state
        self._pageable_fallback = False
        self._pin_failures: list[dict] = []
        self._pin_attempts = 0
        self._admission_enabled = True
        self._queue_limit = int(self.policy.queue_max)
        self._admission_guard: Callable[[PrefetchRequest], Any] | None = None
        self._admission_rejections: list[dict] = []
        self._admission_reject_count = 0
        self._window_changes: list[dict] = []
        self._forced_pageable = False
        self._master_mode = "pinned"

    # ------------------------------------------------------------------ events/log
    def _log(self, event: str, **payload) -> None:
        rec = {"at": now_iso(), "event": event, **payload}
        self._event_log.append(rec)
        self.log_fn(f"[native-prefetch] {event} {payload}")

    def _on_depth(self, depth: int, max_depth: int) -> None:
        with self._lock:
            self.metrics.max_queue_depth = max(self.metrics.max_queue_depth, max_depth)

    # ------------------------------------------------------------------ pinned master
    def _reset_master_state(self) -> None:
        self._pinned = []
        self._pinned_names = []
        self._pinned_ready = False

    def _allocate_master(self, *, pinned: bool) -> tuple[int, float]:
        """Allocate the CPU master tensors either pinned or pageable.

        On any exception the partially built master is discarded and the caller
        chooses pageable fallback (exactly once) or fails closed. No partial
        pinned allocation is kept.
        """
        t0 = time.perf_counter()
        total = 0
        self._reset_master_state()
        try:
            for bi, block in enumerate(self.blocks):
                names: list[str] = []
                tensors: list[torch.Tensor] = []
                for name, param in block.named_parameters():
                    src = param.data.detach()
                    cpu = src.pin_memory() if pinned else src.to("cpu", copy=True)
                    param.data = cpu
                    names.append(name)
                    tensors.append(cpu)
                    total += cpu.numel() * cpu.element_size()
                for name, buf in block.named_buffers():
                    src = buf.data.detach()
                    cpu = src.pin_memory() if pinned else src.to("cpu", copy=True)
                    buf.data = cpu
                    names.append("__buffer__:" + name)
                    tensors.append(cpu)
                    total += cpu.numel() * cpu.element_size()
                self._pinned.append(tensors)
                self._pinned_names.append(names)
            if total / 2**20 > self.policy.pinned_budget_mib:
                raise PrefetchError(f"master {total/2**20:.1f} MiB exceeds policy cap {self.policy.pinned_budget_mib:.1f} MiB")
            shapes0 = [(tuple(t.shape), t.dtype) for t in self._pinned[0]]
            for bi in range(1, self.num_blocks):
                shapes = [(tuple(t.shape), t.dtype) for t in self._pinned[bi]]
                if shapes != shapes0:
                    raise PrefetchError(f"block {bi} tensor layout differs from block 0; slot ring not supported")
            return int(total), round(time.perf_counter() - t0, 3)
        except Exception:
            self._reset_master_state()
            raise

    def pin_master(self) -> dict:
        """Build the CPU master; on a pinned-allocation failure fall back once to pageable.

        Controlled injection: ``PrefetchPolicy.inject_pin_failure=True`` makes the
        first pinned attempt raise a real RuntimeError before pinning (an injected
        fault, not a fabricated CUDA OOM). We never retry pinned in a loop: one
        pinned attempt, at most one pageable attempt, then fail closed.
        """
        if self._pinned_ready:
            return {"already_pinned": True, "bytes": self.metrics.pinned_master_bytes, "mode": self._master_mode}
        t0 = time.perf_counter()
        self._pin_attempts += 1
        try:
            if self.policy.inject_pin_failure and self._pin_attempts == 1:
                raise RuntimeError("injected pin_memory allocation failure (controlled P4 fault injection; not a CUDA OOM)")
            total, secs = self._allocate_master(pinned=True)
            self._pageable_fallback = False
            self._master_mode = "pinned"
            self.transfer.allow_pageable_sources = False
        except Exception as exc:
            first_error = f"{type(exc).__name__}: {exc}"
            failure = {
                "at": now_iso(), "attempt": 1, "requested_bytes_estimate": int(sum(p.numel() * p.element_size() for b in self.blocks for p in b.parameters())),
                "requested_mib_estimate": round(sum(p.numel() * p.element_size() for b in self.blocks for p in b.parameters()) / 2**20, 2),
                "error": first_error, "injected": bool(self.policy.inject_pin_failure),
            }
            self._pin_failures.append(failure)
            self.metrics.pin_failure_count = len(self._pin_failures)
            self._log("pinned_master_failed", **failure)
            if not self.policy.allow_pageable_fallback:
                self._log("pin_fallback_unavailable", reason="policy.allow_pageable_fallback=False")
                raise PrefetchError(f"pinned master allocation failed and pageable fallback is disabled: {first_error}") from exc
            # Single bounded pageable fallback; force window=1, synchronous copies.
            tf = time.perf_counter()
            try:
                total, secs = self._allocate_master(pinned=False)
            except Exception as exc2:
                self._log("pageable_fallback_failed", error=f"{type(exc2).__name__}: {exc2}")
                raise PrefetchError(f"pinned failed ({first_error}) and pageable fallback failed ({type(exc2).__name__}: {exc2})") from exc2
            self._pageable_fallback = True
            self._master_mode = "pageable_fallback"
            self._forced_pageable = True
            self.transfer.allow_pageable_sources = True
            self.policy = replace(self.policy, non_blocking=False, window=int(self.policy.pageable_fallback_window))
            self._window = int(self.policy.pageable_fallback_window)
            self._pin_s = round(time.perf_counter() - t0, 3)
            self.metrics.pinned_master_bytes = 0
            self.metrics.host_master_bytes = int(total)
            self.metrics.master_mode = "pageable_fallback"
            self.metrics.pinned_fallback_seconds = round(time.perf_counter() - tf, 3)
            self._pinned_ready = True
            self._log(
                "pageable_fallback_ready", bytes=int(total), mib=round(total / 2**20, 2),
                seconds=self._pin_s, fallback_seconds=self.metrics.pinned_fallback_seconds,
                window=self._window, non_blocking=False, attempts=1,
                reassessment="stay pageable + window=1 + synchronous copies for this session; do not retry pin_memory unboundedly",
            )
            return {
                "bytes": int(total), "mib": round(total / 2**20, 2), "seconds": self._pin_s,
                "blocks": self.num_blocks, "mode": "pageable_fallback", "pinned_attempts": 1,
                "pageable_attempts": 1, "window": self._window, "non_blocking": False,
                "first_error": first_error, "injected": bool(self.policy.inject_pin_failure),
            }
        self._pinned_ready = True
        self._pin_s = round(time.perf_counter() - t0, 3)
        self.metrics.pinned_master_bytes = int(total)
        self.metrics.host_master_bytes = int(total)
        self.metrics.master_mode = "pinned"
        self.metrics.pinned_failure_count = 0
        self._log("pinned_master_ready", bytes=total, mib=round(total / 2**20, 2), seconds=self._pin_s, blocks=self.num_blocks, mode="pinned")
        return {"bytes": total, "mib": round(total / 2**20, 2), "seconds": self._pin_s, "blocks": self.num_blocks, "mode": "pinned", "pinned_attempts": 1}

    # ------------------------------------------------------------------ slots
    def _allocate_slots(self, window: int) -> None:
        if not self._pinned_ready:
            raise PrefetchError("pin_master() must run before allocating slots")
        t0 = time.perf_counter()
        self._release_slots(empty_cache=False)
        slots: list[list[list[torch.Tensor]]] = []
        group0 = self.groups[0]
        for s in range(window):
            slot_blocks = []
            for bi in group0:
                slot_blocks.append([torch.empty_like(t, device=self.device) for t in self._pinned[bi]])
            slots.append(slot_blocks)
        self._slots = slots
        self._slot_free_events = [None] * window
        self._window = window
        self.metrics.window = window
        self.metrics.slot_bytes = int(sum(t.numel() * t.element_size() for slot in slots for block in slot for t in block))
        self._slot_alloc_s = round(time.perf_counter() - t0, 3)
        self._log("slots_allocated", window=window, slot_bytes=self.metrics.slot_bytes, seconds=self._slot_alloc_s)

    def _release_slots(self, empty_cache: bool = True) -> None:
        self._slots = []
        self._slot_free_events = []
        if empty_cache and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _restore_all_cpu(self) -> None:
        """Point every block parameter back to its pinned CPU master tensor."""
        if not self._pinned_ready:
            return
        for bi, block in enumerate(self.blocks):
            params = list(block.named_parameters())
            for (name, param), cpu_tensor in zip(params, self._pinned[bi][: len(params)]):
                if param.data is not cpu_tensor:
                    param.data = cpu_tensor
            buffers = list(block.named_buffers())
            for (name, buf), cpu_tensor in zip(buffers, self._pinned[bi][len(params):]):
                if buf.data is not cpu_tensor:
                    buf.data = cpu_tensor
        self._swapped_groups.clear()

    def _swap_group_to_slot(self, group: int, slot: int) -> None:
        for pi, bi in enumerate(self.groups[group]):
            block = self.blocks[bi]
            params = list(block.named_parameters())
            buffers = list(block.named_buffers())
            slot_tensors = self._slots[slot][pi]
            if len(params) + len(buffers) != len(slot_tensors):
                raise PrefetchError(f"slot layout mismatch for block {bi}")
            for (name, param), dst in zip(params, slot_tensors[: len(params)]):
                param.data = dst
            for (name, buf), dst in zip(buffers, slot_tensors[len(params):]):
                buf.data = dst
        self._swapped_groups.add(group)

    # ------------------------------------------------------------------ hooks
    def install_hooks(self) -> None:
        if self._hooks:
            return
        for bi, block in enumerate(self.blocks):
            group = bi // self.group_size
            first = bi % self.group_size == 0
            last = bi % self.group_size == self.group_size - 1
            if first:
                def pre(_module, _args, _group=group, _bi=bi):
                    self._on_first_pre(_group)
                h = block.register_forward_pre_hook(pre)
                self._hooks.append(h)
            if last:
                def post(_module, _args, _output, _group=group, _bi=bi):
                    self._on_last_post(_group)
                h = block.register_forward_hook(post)
                self._hooks.append(h)
        self._log("hooks_installed", hooks=len(self._hooks), blocks=self.num_blocks, groups=self.num_groups)

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    # ------------------------------------------------------------------ queue/copy
    def _enqueue(self, step: int, group: int, wait_free_event: Any = None, priority: int = 0) -> PrefetchRequest | None:
        key = (step, group)
        with self._lock:
            if key in self._requests:
                self.metrics.dedup_enqueues += 1
                return self._requests[key]
            # Closed-loop admission control: window=0 / paused / queue over limit /
            # guard denial rejects the prefetch-ahead request. The pre-hook then
            # uses a blocking on-demand copy if it is ever needed, so rejection can
            # never silently feed stale data and never grows an unbounded queue.
            reject_reason = None
            if not self._admission_enabled or self.paused:
                reject_reason = "admission_disabled_or_paused"
            elif group >= self._window and self._window > 0 and step == self._step_idx:
                # Keep same-step prefetch-ahead bounded by queue_limit; initial
                # groups are always admitted when admission is enabled.
                if self.queue.size >= self._queue_limit:
                    reject_reason = f"queue_limit_reached({self._queue_limit})"
            if reject_reason is None and self._admission_guard is not None and group >= self._window and step == self._step_idx:
                try:
                    guard = self._admission_guard
                    res = guard(None)
                    if isinstance(res, tuple):
                        ok, why = bool(res[0]), str(res[1]) if len(res) > 1 else ""
                    else:
                        ok, why = bool(res), ""
                    if not ok:
                        reject_reason = "budget_guard:" + (why or "denied")
                except Exception as exc:
                    reject_reason = f"budget_guard_error:{type(exc).__name__}:{exc}"
            if reject_reason is not None:
                self.metrics.rejected_admissions += 1
                self._admission_reject_count += 1
                if len(self._admission_rejections) < 200:
                    self._admission_rejections.append({"at": now_iso(), "step": step, "group": group, "reason": reject_reason})
                self._log("admission_rejected", step=step, group=group, reason=reject_reason)
                return None
            slot = group % self._window
            req = PrefetchRequest(
                key=key, step=step, group=group, slot=slot, blocks=tuple(self.groups[group]),
                nbytes=int(sum(t.numel() * t.element_size() for bi in self.groups[group] for t in self._pinned[bi])),
                priority=priority, wait_free_event=wait_free_event, enqueued_perf=time.perf_counter(),
            )
            try:
                self.queue.put(req)
            except PrefetchError as exc:
                # Queue-full is an admission rejection, not a copy failure: do not
                # mark failed and do not raise into the hook; the pre-hook will fall
                # back to a blocking on-demand copy if needed.
                self.metrics.rejected_admissions += 1
                self._admission_reject_count += 1
                if len(self._admission_rejections) < 200:
                    self._admission_rejections.append({"at": now_iso(), "step": step, "group": group, "reason": f"queue_full:{exc}"})
                self._log("admission_rejected", step=step, group=group, reason=f"queue_full:{exc}")
                return None
            self._requests[key] = req
            self._enqueued_keys.add(key)
            self.metrics.requested += 1
            return req

    def _execute_request(self, req: PrefetchRequest) -> None:
        try:
            t0 = time.perf_counter()
            req.state = "running"
            req.started_at = now_iso()
            req.started_perf = t0
            req.queue_wait_ms = round((t0 - req.enqueued_perf) * 1000.0, 4)
            if req.key in self._executed_keys:
                with self._lock:
                    self.metrics.duplicate_loads += 1
            else:
                self._executed_keys.add(req.key)
            with self._lock:
                self.metrics.queue_wait_ms_total += req.queue_wait_ms
                self.metrics.queue_wait_ms_max = max(self.metrics.queue_wait_ms_max, req.queue_wait_ms)
                self.metrics.max_queue_depth = max(self.metrics.max_queue_depth, self.queue.size)
            group = req.group
            slot = req.slot
            if slot >= len(self._slots):
                raise PrefetchError(f"slot {slot} not allocated (window={len(self._slots)})")
            src = [self._pinned[bi] for bi in self.groups[group]]
            dst = self._slots[slot]
            ev, copy_start, copy_end = self.transfer.copy_group(src, dst, wait_free_event=req.wait_free_event, non_blocking=self.policy.non_blocking)
            # Wait for completion in the prefetch worker thread so "ready" means data is
            # actually in GPU memory. Compute is never blocked by this wait.
            ev.synchronize()
            t1 = time.perf_counter()
            req.copy_event = ev
            req.finished_perf = t1
            req.finished_at = now_iso()
            req.copy_ms = round(float(copy_start.elapsed_time(copy_end)), 4)
            req.latency_ms = round((t1 - req.enqueued_perf) * 1000.0, 4)
            with self._lock:
                req.state = "ready"
                self.metrics.completed += 1
                self.metrics.bytes_copied += req.nbytes
                self.metrics.copy_ms_total += req.copy_ms
                self.metrics.copy_ms_max = max(self.metrics.copy_ms_max, req.copy_ms)
                self.metrics.latency_ms_total += req.latency_ms
                self.metrics.latency_ms_max = max(self.metrics.latency_ms_max, req.latency_ms)
        except Exception as exc:
            req.error = f"{type(exc).__name__}: {exc}"
            req.state = "failed"
            req.finished_at = now_iso()
            with self._lock:
                self.metrics.failed += 1
            self._log("copy_failed", key=list(req.key), error=req.error)

    def _on_cancelled(self, req: PrefetchRequest) -> None:
        with self._lock:
            if req.state != "cancelled":
                req.state = "cancelled"
            if not getattr(req, "_counted_cancel", False):
                req._counted_cancel = True
                self.metrics.cancelled += 1
        self._log("cancelled", key=list(req.key))

    # ------------------------------------------------------------------ hook callbacks
    def set_admission(self, enabled: bool, *, queue_limit: int | None = None, reason: str = "") -> None:
        self._admission_enabled = bool(enabled)
        if queue_limit is not None:
            self._queue_limit = max(0, int(queue_limit))
        if not enabled:
            self.paused = True
            self.cancel_pending(reason or "admission_disabled")
        elif self._active:
            self.paused = False
        self._log("admission_set", enabled=bool(enabled), queue_limit=self._queue_limit, reason=reason)

    def set_admission_guard(self, guard: Callable[[Any], Any] | None) -> None:
        """Optional live guard for prefetch-ahead admission; returns bool or (bool, reason)."""
        self._admission_guard = guard

    def _on_demand_load(self, group: int) -> None:
        """Blocking safe fallback when an admitted-async request was rejected/absent.

        This is a synchronous copy into the group's slot, performed before the block
        runs. It is never counted as an async prefetch request; it is recorded as
        ``on_demand_loads`` so budget pressure is visible rather than hidden.
        """
        if not self._active:
            raise PrefetchError("on-demand load requires an active run")
        if not self._slots:
            raise PrefetchError("on-demand load requested without allocated slots")
        slot = group % self._window
        t0 = time.perf_counter()
        free_ev = self._slot_free_events[slot] if slot < len(self._slot_free_events) else None
        if free_ev is not None:
            try:
                free_ev.synchronize()
            except Exception:
                pass
        src = [self._pinned[bi] for bi in self.groups[group]]
        dst = self._slots[slot]
        _, cs, ce = self.transfer.copy_group(src, dst, wait_free_event=None, non_blocking=False)
        ce.synchronize()
        torch.cuda.synchronize(self.device)
        copy_ms = round(float(cs.elapsed_time(ce)), 4)
        nbytes = int(sum(t.numel() * t.element_size() for blk in src for t in blk))
        with self._lock:
            self.metrics.on_demand_loads += 1
            self.metrics.bytes_copied += nbytes
            self.metrics.copy_ms_total += copy_ms
            self.metrics.copy_ms_max = max(self.metrics.copy_ms_max, copy_ms)
        # Count as an extra group needed; it will not appear as a ready request, so
        # wait/hit stats are not polluted, but the blocking cost is logged.
        self._log("on_demand_load", step=self._step_idx, group=group, slot=slot, copy_ms=copy_ms, bytes=nbytes, seconds=round(time.perf_counter() - t0, 4))
        self._swap_group_to_slot(group, slot)
        self._slot_free_events[slot] = None

    def _on_first_pre(self, group: int) -> None:
        if not self._active:
            return
        key = (self._step_idx, group)
        req = self._requests.get(key)
        if req is None:
            # Closed-loop rejection / shrink: serve the group with a blocking copy
            # instead of failing or reading stale weights.
            self._on_demand_load(group)
            return
        # Record the compute-stream position BEFORE any CPU wait for the copy. The
        # elapsed time to the post-wait event is the real GPU-visible stall caused
        # by prefetch (0 if the copy was already complete when compute reached it).
        start = torch.cuda.Event(enable_timing=True)
        start.record(torch.cuda.current_stream(self.device))
        cpu_wait_ms = 0.0
        if req.state != "ready":
            # Request was not ready when this group was needed -> miss. Wait for the
            # worker's copy event (never assume the data is ready without waiting).
            t_wait = time.perf_counter()
            deadline = time.perf_counter() + 10.0
            while req.state in ("queued", "running") and time.perf_counter() < deadline:
                time.sleep(0.001)
            cpu_wait_ms = (time.perf_counter() - t_wait) * 1000.0
        if req.state == "ready" and req.copy_event is not None:
            ev = req.copy_event
            end = torch.cuda.Event(enable_timing=True)
            torch.cuda.current_stream(self.device).wait_event(ev)
            end.record(torch.cuda.current_stream(self.device))
            self._wait_pairs.append((req, start, end))
            req.cpu_wait_ms = round(cpu_wait_ms, 4)
        elif req.state == "failed":
            raise PrefetchError(f"prefetch failed for step {self._step_idx} group {group}: {req.error}")
        elif req.state == "cancelled":
            raise PrefetchCancelled(f"prefetch cancelled for step {self._step_idx} group {group}")
        else:
            raise PrefetchError(f"prefetch not ready for step {self._step_idx} group {group}: state={req.state}")
        slot = req.slot
        self._swap_group_to_slot(group, slot)
        self._slot_free_events[slot] = None

    def _on_last_post(self, group: int) -> None:
        if not self._active:
            return
        self._restore_group_cpu(group)
        slot = group % self._window
        free_ev = self.transfer.record_free_event()
        self._slot_free_events[slot] = free_ev
        nxt = group + self._window
        if nxt < self.num_groups:
            self._enqueue(self._step_idx, nxt, wait_free_event=free_ev)
        elif not self._final_step:
            wrap = nxt - self.num_groups
            if wrap < self._window:
                self._enqueue(self._step_idx + 1, wrap, wait_free_event=free_ev)

    def _restore_group_cpu(self, group: int) -> None:
        if group not in self._swapped_groups:
            return
        for pi, bi in enumerate(self.groups[group]):
            block = self.blocks[bi]
            params = list(block.named_parameters())
            buffers = list(block.named_buffers())
            cpu_tensors = self._pinned[bi]
            for (name, param), src in zip(params, cpu_tensors[: len(params)]):
                if param.data is not src:
                    param.data = src
            for (name, buf), src in zip(buffers, cpu_tensors[len(params):]):
                if buf.data is not src:
                    buf.data = src
        self._swapped_groups.discard(group)

    # ------------------------------------------------------------------ run/step API
    def begin_run(self, window: int | None = None) -> dict:
        if self._active:
            raise PrefetchError("engine already has an active run")
        if not self._pinned_ready:
            self.pin_master()
        w = int(window if window is not None else self.policy.window)
        if self._pageable_fallback and w != int(self.policy.pageable_fallback_window):
            self._log("window_forced_by_pageable_fallback", requested=w, forced=int(self.policy.pageable_fallback_window))
            w = int(self.policy.pageable_fallback_window)
        if w not in (1, 2, 3):
            raise ValueError("window must be 1, 2 or 3")
        if self.num_groups % w != 0:
            # The wrap-ahead path maps next-step groups back onto the same slot ring;
            # correctness of slot-reuse events requires num_groups % window == 0.
            # CogVideoX-2B uses 6 groups, so windows 1/2/3 are valid; fail closed otherwise.
            raise PrefetchError(f"num_groups={self.num_groups} must be divisible by window={w} for slot-ring wrap prefetch")
        self._window = w
        self._active = True
        self.paused = False
        self._admission_enabled = True
        self._queue_limit = int(self.policy.queue_max)
        self._restore_all_cpu()
        self._requests = {}
        self._enqueued_keys = set()
        self._executed_keys = set()
        self._wait_pairs = []
        self._step_idx = -1
        self._final_step = False
        self._allocate_slots(w)
        self.metrics = PrefetchMetrics(window=w, group_size=self.group_size, num_blocks=self.num_blocks)
        master_bytes = int(sum(t.numel() * t.element_size() for blk in self._pinned for t in blk))
        self.metrics.master_mode = self._master_mode
        self.metrics.host_master_bytes = master_bytes
        self.metrics.pinned_master_bytes = 0 if self._pageable_fallback else master_bytes
        self.metrics.pin_failure_count = len(self._pin_failures)
        self.metrics.pinned_fallback_seconds = self.metrics.pinned_fallback_seconds or 0.0
        self.metrics.slot_bytes = int(sum(t.numel() * t.element_size() for slot in self._slots for blk in slot for t in blk))
        self.metrics.bytes_per_group = int(sum(t.numel() * t.element_size() for bi in self.groups[0] for t in self._pinned[bi]))
        self.install_hooks()
        self._log("run_begin", window=w, groups=self.num_groups, group_size=self.group_size, pinned_mib=round(self.metrics.pinned_master_bytes / 2**20, 2), slot_mib=round(self.metrics.slot_bytes / 2**20, 2))
        return {"window": w, "pinned_mib": round(self.metrics.pinned_master_bytes / 2**20, 2), "slot_mib": round(self.metrics.slot_bytes / 2**20, 2), "groups": self.num_groups, "group_size": self.group_size}

    def begin_step(self, step_idx: int, final_step: bool = False) -> None:
        if not self._active:
            raise PrefetchError("begin_run() not called")
        if step_idx <= self._step_idx:
            raise PrefetchError(f"step index must increase: {step_idx} <= {self._step_idx}")
        self._step_idx = int(step_idx)
        self._final_step = bool(final_step)
        self.metrics.steps += 1
        # Ensure the first `window` groups are enqueued. If the previous step's tail already
        # wrapped and prefetched them, _enqueue is a no-op.
        for g in range(min(self._window, self.num_groups)):
            key = (self._step_idx, g)
            if key not in self._requests:
                # Can the previous step's wrap request cover it? It would have key
                # (this step, g) already; absence means no wrap; enqueue with no wait.
                self._enqueue(self._step_idx, g)

    def restart_step(self, step_idx: int, final_step: bool = False) -> None:
        """Reset requests and enqueue initial groups for a retried step after recovery.

        Used after OOM cleanup/fallback; the step index is repeated (metrics.steps is
        not incremented again). The engine must already have fresh slots allocated.
        """
        if not self._active:
            raise PrefetchError("begin_run() not called")
        self._restore_all_cpu()
        self._requests = {}
        self._enqueued_keys = set()
        self._executed_keys = set()
        self._wait_pairs = []
        self._step_idx = int(step_idx)
        self._final_step = bool(final_step)
        for g in range(min(self._window, self.num_groups)):
            self._enqueue(self._step_idx, g)
        self._log("restart_step", step=int(step_idx), window=self._window, final=bool(final_step))

    def end_step(self) -> dict:
        if not self._active:
            return {}
        wait_ms_total = 0.0
        wait_ms_max = 0.0
        cpu_wait_total = 0.0
        cpu_wait_max = 0.0
        hits = 0
        misses = 0
        n_wait = 0
        for req, start, end in self._wait_pairs:
            try:
                ms = float(start.elapsed_time(end))
            except Exception:
                ms = 0.0
            req.wait_ms = round(ms, 4)
            # Hit = GPU-stall-free: compute-stream wait event elapsed <= threshold
            # (default 0.5 ms). Not the same as the CPU never waiting; CPU waiting
            # overlaps previous GPU compute and is reported as cpu_prefetch_wait_ms.
            req.hit = bool(ms <= self.policy.hit_wait_threshold_ms)
            if req.hit:
                hits += 1
            else:
                misses += 1
            wait_ms_total += ms
            wait_ms_max = max(wait_ms_max, ms)
            cpu_wait_total += float(req.cpu_wait_ms or 0.0)
            cpu_wait_max = max(cpu_wait_max, float(req.cpu_wait_ms or 0.0))
            n_wait += 1
        with self._lock:
            self.metrics.hits += hits
            self.metrics.misses += misses
            self.metrics.wait_events += misses
        self.metrics.prefetch_wait_ms_total += wait_ms_total
        self.metrics.prefetch_wait_ms_max = max(self.metrics.prefetch_wait_ms_max, wait_ms_max)
        self.metrics.cpu_prefetch_wait_ms_total += cpu_wait_total
        self.metrics.cpu_prefetch_wait_ms_max = max(self.metrics.cpu_prefetch_wait_ms_max, cpu_wait_max)
        self.metrics.groups_needed += n_wait
        self._wait_pairs = []
        return {"step": self._step_idx, "groups_waited": n_wait, "wait_ms_total": round(wait_ms_total, 4), "wait_ms_max": round(wait_ms_max, 4), "gpu_hits": hits, "gpu_misses": misses, "cpu_wait_ms_total": round(cpu_wait_total, 4)}

    def end_run(self) -> PrefetchMetrics:
        if not self._active:
            return self.metrics
        self._active = False
        self.paused = True
        self.cancel_pending("end_run")
        try:
            self.transfer.synchronize()
        except Exception:
            pass
        self._restore_all_cpu()
        self._release_slots(empty_cache=True)
        self._log("run_end", requested=self.metrics.requested, completed=self.metrics.completed, cancelled=self.metrics.cancelled, failed=self.metrics.failed, hit_rate=self.metrics.hit_rate, wait_ms_total=round(self.metrics.prefetch_wait_ms_total, 3), bytes=self.metrics.bytes_copied)
        self._run_metrics.append(self.metrics)
        return self.metrics

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def cancel_pending(self, reason: str = "") -> int:
        n = 0
        with self._lock:
            for req in self._requests.values():
                if req.state == "queued":
                    req.cancel_requested = True
                    req.state = "cancelled"
                    if not getattr(req, "_counted_cancel", False):
                        req._counted_cancel = True
                        self.metrics.cancelled += 1
                    n += 1
            # Running copies cannot be interrupted mid-DMA; wait for the worker's copy event
            # in cleanup before releasing slots.
        self.queue.cancel_all()
        if n:
            self._log("pending_cancelled", count=n, reason=reason)
        return n

    def reconfigure_window(self, window: int, *, reason: str = "") -> dict:
        """Switch prefetch window between steps; safely stops copies and reallocates slots."""
        if window not in (1, 2, 3):
            raise ValueError("window must be 1, 2 or 3")
        if self._pageable_fallback and int(window) != int(self.policy.pageable_fallback_window):
            self._log("reconfigure_forced_by_pageable_fallback", requested=int(window), forced=int(self.policy.pageable_fallback_window), reason=reason)
            window = int(self.policy.pageable_fallback_window)
        if not self._active:
            raise PrefetchError("reconfigure_window requires an active run")
        t0 = time.perf_counter()
        old_window = int(self._window)
        self.paused = True
        self.cancel_pending(reason or "reconfigure")
        try:
            self.transfer.synchronize()
            torch.cuda.synchronize(self.device)
        except Exception:
            pass
        self._restore_all_cpu()
        self._requests = {}
        self._enqueued_keys = set()
        self._executed_keys = set()
        self._wait_pairs = []
        self._window = int(window)
        self._allocate_slots(int(window))
        self.metrics.window = int(window)
        self.metrics.slot_bytes = int(sum(t.numel() * t.element_size() for slot in self._slots for blk in slot for t in blk))
        self.metrics.window_changes += 1
        self._window_changes.append({"at": now_iso(), "from": old_window, "to": int(window), "reason": reason, "seconds": round(time.perf_counter() - t0, 3)})
        self._admission_enabled = True
        self._queue_limit = int(self.policy.queue_max)
        self.paused = False
        self._log("window_reconfigured", window=int(window), from_window=old_window, seconds=round(time.perf_counter() - t0, 3), reason=reason)
        return {"window": int(window), "from": old_window, "seconds": round(time.perf_counter() - t0, 3)}

    def recover_cleanup(self, reason: str = "recovery") -> dict:
        """Restore CPU weights, stop prefetch, drop slots and clear the CUDA allocator cache."""
        t0 = time.perf_counter()
        self.paused = True
        self.cancel_pending(reason)
        errors = []
        try:
            self.transfer.synchronize()
            torch.cuda.synchronize(self.device)
        except Exception as exc:
            errors.append(f"stream_sync: {type(exc).__name__}: {exc}")
        self._restore_all_cpu()
        try:
            self._release_slots(empty_cache=True)
        except Exception as exc:
            errors.append(f"release_slots: {type(exc).__name__}: {exc}")
        try:
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            errors.append(f"empty_cache: {type(exc).__name__}: {exc}")
        # CUDA context health probe: after an OOM we must not assume the context is usable.
        health = {"probe_ok": False}
        try:
            x = torch.ones(16, device=self.device, dtype=torch.float16)
            y = (x * 2).sum().item()
            torch.cuda.synchronize(self.device)
            free, total = torch.cuda.mem_get_info(self.device)
            health = {"probe_ok": float(y) == 32.0, "free_mib": round(free / 2**20, 1), "total_mib": round(total / 2**20, 1), "output": float(y)}
        except Exception as exc:
            health = {"probe_ok": False, "error": f"{type(exc).__name__}: {exc}"}
        self._log("recover_cleanup", reason=reason, seconds=round(time.perf_counter() - t0, 3), health=health, errors=errors)
        return {"seconds": round(time.perf_counter() - t0, 3), "health": health, "errors": errors}

    def reallocate_after_cleanup(self, window: int, reason: str = "fallback") -> dict:
        """Allocate fresh slots and allow copies again after recover_cleanup()."""
        if self._pageable_fallback and int(window) != int(self.policy.pageable_fallback_window):
            self._log("reallocate_forced_by_pageable_fallback", requested=int(window), forced=int(self.policy.pageable_fallback_window), reason=reason)
            window = int(self.policy.pageable_fallback_window)
        self._restore_all_cpu()
        self._requests = {}
        self._enqueued_keys = set()
        self._executed_keys = set()
        self._wait_pairs = []
        self._window = int(window)
        self._allocate_slots(int(window))
        self.metrics.window = int(window)
        self.metrics.slot_bytes = int(sum(t.numel() * t.element_size() for slot in self._slots for blk in slot for t in blk))
        self.metrics.window_changes += 1
        self._window_changes.append({"at": now_iso(), "from": None, "to": int(window), "reason": reason, "after_cleanup": True})
        self._admission_enabled = True
        self._queue_limit = int(self.policy.queue_max)
        self.paused = False
        self._log("slots_reallocated", window=int(window), reason=reason)
        return {"window": int(window), "slot_bytes": self.metrics.slot_bytes}

    def summary(self) -> dict:
        return {
            "policy": self.policy.as_dict(),
            "window": self._window,
            "pinned_master_bytes": self.metrics.pinned_master_bytes,
            "host_master_bytes": self.metrics.host_master_bytes,
            "master_mode": self._master_mode,
            "pageable_fallback": self._pageable_fallback,
            "pin_attempts": self._pin_attempts,
            "pin_failures": self._pin_failures,
            "slot_bytes": self.metrics.slot_bytes,
            "pinned_ready": self._pinned_ready,
            "hooks": len(self._hooks),
            "queue_depth": self.queue.size,
            "admission_enabled": self._admission_enabled,
            "queue_limit": self._queue_limit,
            "admission_reject_count": self._admission_reject_count,
            "admission_rejections_tail": self._admission_rejections[-20:],
            "window_changes": self._window_changes,
            "metrics": self.metrics.as_dict(),
            "run_metrics": [m.as_dict() for m in self._run_metrics],
            "events_tail": self._event_log[-80:],
            "events_count": len(self._event_log),
        }

    def shutdown(self) -> None:
        try:
            self.cancel_pending("shutdown")
        except Exception:
            pass
        self.stop_event = True
        try:
            self.worker.stop_event.set()
            self.worker.join(timeout=10)
        except Exception:
            pass
        try:
            self.remove_hooks()
        except Exception:
            pass
        self._restore_all_cpu()
        self._release_slots(empty_cache=True)
