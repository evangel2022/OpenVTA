# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Dedicated CPU and GPU worker threads with priority queues."""

from __future__ import annotations

import concurrent.futures
import heapq
import threading
from dataclasses import dataclass


@dataclass
class _WorkItem:
    priority: int
    seq: int
    fn: object
    args: tuple
    kwargs: dict
    future: concurrent.futures.Future


class Worker:
    """One background worker thread for a single execution domain (CPU or GPU)."""

    def __init__(self, name: str):
        self.name = name
        self._cond = threading.Condition(threading.RLock())
        self._heap: list[tuple[int, int, _WorkItem]] = []
        self._seq = 0
        self._closed = False
        self._current: str | None = None
        self._executed = 0
        self._thread = threading.Thread(target=self._run, name=f"openvta-{name}-worker", daemon=True)
        self._thread.start()

    def submit(self, priority: int, fn, *args, **kwargs) -> concurrent.futures.Future:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        with self._cond:
            if self._closed:
                raise RuntimeError(f"worker {self.name} is closed")
            self._seq += 1
            heapq.heappush(self._heap, (int(priority), self._seq, _WorkItem(int(priority), self._seq, fn, args, kwargs, fut)))
            self._cond.notify_all()
        return fut

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._heap and not self._closed:
                    self._cond.wait(timeout=0.5)
                if self._closed and not self._heap:
                    return
                _, _, work = heapq.heappop(self._heap)
                self._current = getattr(work.fn, "__name__", "task")
            try:
                if not work.future.set_running_or_notify_cancel():
                    continue
                result = work.fn(*work.args, **work.kwargs)
            except BaseException as exc:  # propagate to the waiting scheduler
                work.future.set_exception(exc)
            else:
                work.future.set_result(result)
            finally:
                with self._cond:
                    self._current = None
                    self._executed += 1

    def busy(self) -> bool:
        with self._cond:
            return self._current is not None

    def pending(self) -> int:
        with self._cond:
            return len(self._heap)

    def stats(self) -> dict:
        with self._cond:
            return {"name": self.name, "executed": self._executed, "pending": len(self._heap), "busy": self._current is not None, "current": self._current}

    def shutdown(self, wait: bool = True) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if wait:
            self._thread.join(timeout=30)
