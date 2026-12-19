# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Bounded asynchronous prefetch queue with cancellation, failure capture and budget hooks."""

from __future__ import annotations

import heapq
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable

from .memory import BudgetExceeded, MemoryManager, Reservation


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


class PrefetchError(RuntimeError):
    pass


class PrefetchCancelled(PrefetchError):
    pass


class PrefetchQueueFull(PrefetchError):
    pass


class PrefetchState(str, Enum):
    QUEUED = "queued"
    LOADING = "loading"
    READY = "ready"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class PrefetchItem:
    key: str
    loader: Callable[[], Any]
    priority: int
    seq: int
    gpu_mib: float
    pinned_mib: float
    host_mib: float
    state: PrefetchState = PrefetchState.QUEUED
    result: Any = None
    error: str | None = None
    cancel_requested: bool = False
    consumed: bool = False
    reservations: list[Reservation] = field(default_factory=list)
    requested_at: str = field(default_factory=now_iso)
    started_at: str | None = None
    finished_at: str | None = None
    load_s: float | None = None


@dataclass(frozen=True)
class PrefetchStats:
    requested: int
    completed: int
    failed: int
    cancelled: int
    hits: int
    misses: int
    queue_full_rejections: int
    prefetch_hit_rate: float | None
    max_queue: int
    max_prefetch_gpu_mib: float
    queued: int
    loading: int
    ready_unconsumed: int
    total_wait_s: float

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class PrefetchEngine:
    """Single background prefetch worker with a bounded, prioritized queue.

    A request reserves its planned GPU/pinned/host budget before the loader
    runs. The reservation is released when the result is consumed, cancelled,
    or fails, so an unbounded prefetch cannot silently exhaust memory.
    """

    def __init__(
        self,
        *,
        memory: MemoryManager | None = None,
        max_queue: int = 4,
        max_prefetch_gpu_mib: float = 512.0,
        name: str = "openvta-prefetch",
    ):
        self.memory = memory
        self.max_queue = max(1, int(max_queue))
        self.max_prefetch_gpu_mib = float(max_prefetch_gpu_mib)
        self._cond = threading.Condition(threading.RLock())
        self._heap: list[tuple[int, int, PrefetchItem]] = []
        self._items: dict[str, PrefetchItem] = {}
        self._seq = 0
        self._closed = False
        self._lock = threading.Lock()
        self._stats = {
            "requested": 0, "completed": 0, "failed": 0, "cancelled": 0,
            "hits": 0, "misses": 0, "queue_full_rejections": 0, "total_wait_s": 0.0,
        }
        self._thread = threading.Thread(target=self._worker, name=name, daemon=True)
        self._thread.start()

    def _release(self, item: PrefetchItem) -> None:
        if self.memory is not None:
            for r in item.reservations:
                self.memory.release(r)
        item.reservations = []

    def _inflight_gpu(self) -> float:
        return sum(i.gpu_mib for i in self._items.values() if i.state in (PrefetchState.QUEUED, PrefetchState.LOADING, PrefetchState.READY))

    def request(self, key: str, loader: Callable[[], Any], *, gpu_mib: float = 0.0, pinned_mib: float = 0.0, host_mib: float = 0.0, priority: int = 0) -> str:
        with self._cond:
            if self._closed:
                raise PrefetchError("prefetch engine is closed")
            existing = self._items.get(key)
            if existing is not None and existing.state in (PrefetchState.QUEUED, PrefetchState.LOADING, PrefetchState.READY):
                return key
            inflight = sum(1 for i in self._items.values() if i.state in (PrefetchState.QUEUED, PrefetchState.LOADING))
            if inflight >= self.max_queue:
                self._stats["queue_full_rejections"] += 1
                raise PrefetchQueueFull(f"prefetch queue full: inflight={inflight} max={self.max_queue}")
            if gpu_mib > self.max_prefetch_gpu_mib or self._inflight_gpu() + gpu_mib > self.max_prefetch_gpu_mib:
                self._stats["queue_full_rejections"] += 1
                raise PrefetchQueueFull(
                    f"prefetch GPU budget exceeded: inflight/ready={self._inflight_gpu():.2f} + {gpu_mib:.2f} > {self.max_prefetch_gpu_mib:.2f} MiB"
                )
            reservations: list[Reservation] = []
            if self.memory is not None and (gpu_mib or pinned_mib or host_mib):
                try:
                    reservations = self.memory.acquire(gpu_mib=gpu_mib, pinned_mib=pinned_mib, host_mib=host_mib, tag=f"prefetch:{key}")
                except BudgetExceeded as exc:
                    self._stats["queue_full_rejections"] += 1
                    raise PrefetchError(f"prefetch budget rejected for {key}: {exc}") from exc
            self._seq += 1
            item = PrefetchItem(key=key, loader=loader, priority=int(priority), seq=self._seq, gpu_mib=float(gpu_mib), pinned_mib=float(pinned_mib), host_mib=float(host_mib), reservations=reservations)
            self._items[key] = item
            heapq.heappush(self._heap, (item.priority, item.seq, item))
            self._stats["requested"] += 1
            self._cond.notify_all()
            return key

    def _worker(self) -> None:
        while True:
            with self._cond:
                while not self._heap and not self._closed:
                    self._cond.wait(timeout=0.5)
                if self._closed and not self._heap:
                    return
                _, _, item = heapq.heappop(self._heap)
                if item.state == PrefetchState.CANCELLED:
                    continue
                if item.cancel_requested:
                    item.state = PrefetchState.CANCELLED
                    item.finished_at = now_iso()
                    self._release(item)
                    self._stats["cancelled"] += 1
                    self._cond.notify_all()
                    continue
                item.state = PrefetchState.LOADING
                item.started_at = now_iso()
            t0 = time.perf_counter()
            try:
                result = item.loader()
                elapsed = time.perf_counter() - t0
                with self._cond:
                    item.load_s = round(elapsed, 4)
                    if item.cancel_requested:
                        item.state = PrefetchState.CANCELLED
                        self._stats["cancelled"] += 1
                        item.result = None
                    else:
                        item.state = PrefetchState.READY
                        item.result = result
                        self._stats["completed"] += 1
                    item.finished_at = now_iso()
                    self._release(item)
                    self._cond.notify_all()
            except Exception as exc:
                elapsed = time.perf_counter() - t0
                with self._cond:
                    item.load_s = round(elapsed, 4)
                    item.error = f"{type(exc).__name__}: {exc}"
                    item.state = PrefetchState.CANCELLED if item.cancel_requested else PrefetchState.FAILED
                    if item.cancel_requested:
                        self._stats["cancelled"] += 1
                    else:
                        self._stats["failed"] += 1
                    item.finished_at = now_iso()
                    self._release(item)
                    self._cond.notify_all()

    def get(self, key: str, timeout: float | None = None) -> Any:
        deadline = None if timeout is None else time.monotonic() + timeout
        waited_start = time.monotonic()
        with self._cond:
            item = self._items.get(key)
            if item is None:
                self._stats["misses"] += 1
                raise PrefetchError(f"prefetch key was never requested: {key}")
            while item.state in (PrefetchState.QUEUED, PrefetchState.LOADING):
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    self._stats["misses"] += 1
                    raise PrefetchError(f"prefetch timeout for {key} after {timeout}s")
                self._cond.wait(timeout=remaining if remaining is not None else 0.5)
            self._stats["total_wait_s"] += time.monotonic() - waited_start
            if item.state == PrefetchState.READY:
                self._stats["hits"] += 1
                result = item.result
                item.consumed = True
                self._release(item)
                return result
            if item.state == PrefetchState.CANCELLED:
                raise PrefetchCancelled(f"prefetch was cancelled: {key}")
            self._stats["misses"] += 1
            raise PrefetchError(f"prefetch failed for {key}: {item.error}")

    def cancel(self, key: str) -> bool:
        with self._cond:
            item = self._items.get(key)
            if item is None:
                return False
            if item.state in (PrefetchState.READY, PrefetchState.FAILED, PrefetchState.CANCELLED):
                if item.state == PrefetchState.READY:
                    item.state = PrefetchState.CANCELLED
                    item.result = None
                    self._stats["cancelled"] += 1
                    self._release(item)
                    self._cond.notify_all()
                return True
            item.cancel_requested = True
            if item.state == PrefetchState.QUEUED:
                item.state = PrefetchState.CANCELLED
                item.finished_at = now_iso()
                self._stats["cancelled"] += 1
                self._release(item)
                self._cond.notify_all()
            return True

    def cancel_all(self) -> int:
        with self._cond:
            keys = list(self._items.keys())
        n = 0
        for k in keys:
            if self.cancel(k):
                n += 1
        return n

    def stats(self) -> PrefetchStats:
        with self._cond:
            hits = self._stats["hits"]
            misses = self._stats["misses"]
            total = hits + misses
            states = [i.state for i in self._items.values()]
            return PrefetchStats(
                requested=self._stats["requested"], completed=self._stats["completed"], failed=self._stats["failed"],
                cancelled=self._stats["cancelled"], hits=hits, misses=misses,
                queue_full_rejections=self._stats["queue_full_rejections"],
                prefetch_hit_rate=round(hits / total, 4) if total else None,
                max_queue=self.max_queue, max_prefetch_gpu_mib=self.max_prefetch_gpu_mib,
                queued=states.count(PrefetchState.QUEUED), loading=states.count(PrefetchState.LOADING),
                ready_unconsumed=sum(1 for i in self._items.values() if i.state == PrefetchState.READY and not i.consumed), total_wait_s=round(self._stats["total_wait_s"], 4),
            )

    def snapshot(self) -> list[dict]:
        with self._cond:
            return [
                {"key": i.key, "state": i.state.value, "gpu_mib": i.gpu_mib, "load_s": i.load_s, "error": i.error}
                for i in self._items.values()
            ]

    def shutdown(self, cancel_pending: bool = True) -> None:
        with self._cond:
            self._closed = True
            if cancel_pending:
                for i in self._items.values():
                    if i.state in (PrefetchState.QUEUED, PrefetchState.LOADING, PrefetchState.READY):
                        i.cancel_requested = True
                        if i.state == PrefetchState.QUEUED:
                            i.state = PrefetchState.CANCELLED
                            i.finished_at = now_iso()
                            self._release(i)
                            self._stats["cancelled"] += 1
            self._cond.notify_all()
        self._thread.join(timeout=15)
