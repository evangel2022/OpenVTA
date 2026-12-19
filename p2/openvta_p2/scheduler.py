# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""OpenVTA P2 heterogeneous CPU/GPU scheduler with tasks, priorities, retries and resources."""

from __future__ import annotations

import concurrent.futures
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable

from .memory import BudgetExceeded, MemoryManager, Reservation
from .workers import Worker


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


class TaskState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TaskStatus:
    id: int
    name: str
    kind: str
    priority: int
    state: TaskState
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    attempts: int = 0
    error: str | None = None
    cancel_requested: bool = False
    gpu_mib: float = 0.0
    host_mib: float = 0.0
    pinned_mib: float = 0.0
    reservations_acquired: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name, "kind": self.kind, "priority": self.priority,
            "state": self.state.value, "created_at": self.created_at, "started_at": self.started_at,
            "finished_at": self.finished_at, "attempts": self.attempts, "error": self.error,
            "cancel_requested": self.cancel_requested, "gpu_mib": self.gpu_mib,
            "host_mib": self.host_mib, "pinned_mib": self.pinned_mib,
            "reservations_acquired": self.reservations_acquired, "metadata": self.metadata,
        }


class TaskCancelled(RuntimeError):
    pass


class HeterogeneousScheduler:
    """Routes tasks to CPU/GPU workers, enforces resource reservations and records state.

    Priority: lower number runs first within a worker queue. GPU tasks are
    serialized on the dedicated GPU worker. CPU tasks and GPU tasks can overlap.
    Failures are captured (never hidden) and do not stop subsequent tasks;
    configurable retries are supported. Queued/running cancellation is cooperative.
    """

    def __init__(self, memory: MemoryManager | None = None, *, cpu_worker: Worker | None = None, gpu_worker: Worker | None = None):
        self.memory = memory
        self.cpu = cpu_worker or Worker("cpu")
        self.gpu = gpu_worker or Worker("gpu")
        self._lock = threading.RLock()
        self._tasks: dict[int, TaskStatus] = {}
        self._futures: dict[int, concurrent.futures.Future] = {}
        self._reservations: dict[int, list[Reservation]] = {}
        self._cancel_flags: dict[int, threading.Event] = {}
        self._next_id = 0

    def submit(
        self,
        name: str,
        kind: str,
        fn: Callable[..., Any],
        *args,
        priority: int = 10,
        gpu_mib: float = 0.0,
        host_mib: float = 0.0,
        pinned_mib: float = 0.0,
        retries: int = 0,
        metadata: dict[str, Any] | None = None,
        **kwargs,
    ) -> int:
        if kind not in ("cpu", "gpu"):
            raise ValueError("kind must be 'cpu' or 'gpu'")
        wrapper = self._make_wrapper(name, kind, fn, args, kwargs, int(priority), float(gpu_mib), float(host_mib), float(pinned_mib), int(retries), metadata or {})
        with self._lock:
            self._next_id += 1
            tid = self._next_id
            status = TaskStatus(id=tid, name=name, kind=kind, priority=int(priority), state=TaskState.PENDING, created_at=now_iso(), gpu_mib=float(gpu_mib), host_mib=float(host_mib), pinned_mib=float(pinned_mib), metadata=metadata or {})
            fut: concurrent.futures.Future = concurrent.futures.Future()
            self._tasks[tid] = status
            self._futures[tid] = fut
            self._cancel_flags[tid] = threading.Event()
            worker = self.cpu if kind == "cpu" else self.gpu
            worker.submit(priority, wrapper, tid, fut)
            return tid

    def _make_wrapper(self, name, kind, fn, args, kwargs, priority, gpu_mib, host_mib, pinned_mib, retries, metadata):
        def wrapper(tid: int, outer_future: concurrent.futures.Future):
            t0 = time.perf_counter()
            cancel_event = self._cancel_flags[tid]
            with self._lock:
                status = self._tasks[tid]
                if status.cancel_requested:
                    status.state = TaskState.CANCELLED
                    status.finished_at = now_iso()
                    exc = TaskCancelled(f"task {tid} {name} cancelled before start")
                    if not outer_future.done():
                        outer_future.set_exception(exc)
                    return
                status.state = TaskState.RUNNING
                status.started_at = now_iso()
            reservations: list[Reservation] = []
            last_exc: BaseException | None = None
            try:
                if self.memory is not None and (gpu_mib or host_mib or pinned_mib):
                    reservations = self.memory.acquire(gpu_mib=gpu_mib, host_mib=host_mib, pinned_mib=pinned_mib, tag=f"task:{tid}:{name}")
                    with self._lock:
                        self._reservations[tid] = reservations
                        self._tasks[tid].reservations_acquired = len(reservations)
                for attempt in range(retries + 1):
                    if cancel_event.is_set():
                        raise TaskCancelled(f"task {tid} {name} cancelled")
                    with self._lock:
                        self._tasks[tid].attempts = attempt + 1
                    try:
                        result = fn(*args, **kwargs)
                        if cancel_event.is_set():
                            raise TaskCancelled(f"task {tid} {name} cancelled after execution")
                        with self._lock:
                            st = self._tasks[tid]
                            st.state = TaskState.SUCCEEDED
                            st.finished_at = now_iso()
                            st.error = None
                        if not outer_future.done():
                            outer_future.set_result(result)
                        return
                    except TaskCancelled:
                        raise
                    except BaseException as exc:
                        last_exc = exc
                        if attempt >= retries:
                            raise
            except BaseException as exc:
                with self._lock:
                    st = self._tasks[tid]
                    if isinstance(exc, (TaskCancelled, concurrent.futures.CancelledError)) or cancel_event.is_set():
                        st.state = TaskState.CANCELLED
                    else:
                        st.state = TaskState.FAILED
                    st.error = f"{type(exc).__name__}: {exc}"
                    st.finished_at = now_iso()
                if not outer_future.done():
                    outer_future.set_exception(exc)
            finally:
                if self.memory is not None and reservations:
                    for r in reservations:
                        self.memory.release(r)
                with self._lock:
                    self._reservations.pop(tid, None)
        return wrapper

    def wait(self, task_id: int, timeout: float | None = None) -> Any:
        with self._lock:
            fut = self._futures[task_id]
        return fut.result(timeout=timeout)

    def status(self, task_id: int) -> TaskStatus:
        with self._lock:
            st = self._tasks[task_id]
            return TaskStatus(**{**st.__dict__, "metadata": dict(st.metadata)})

    def result(self, task_id: int) -> Any:
        return self.wait(task_id)

    def cancel(self, task_id: int) -> bool:
        with self._lock:
            st = self._tasks[task_id]
            fut = self._futures[task_id]
            if st.state in (TaskState.SUCCEEDED, TaskState.FAILED, TaskState.CANCELLED):
                return False
            self._cancel_flags[task_id].set()
            st.cancel_requested = True
            if st.state == TaskState.PENDING:
                # The worker may still pop the wrapper; it will see cancel_requested.
                st.state = TaskState.CANCELLED
                st.finished_at = now_iso()
                st.error = "TaskCancelled: cancelled while pending"
                if not fut.done():
                    fut.set_exception(TaskCancelled(f"task {task_id} cancelled while pending"))
            return True

    def cancel_all(self, include_running: bool = True) -> int:
        with self._lock:
            ids = list(self._tasks.keys())
        n = 0
        for tid in ids:
            st = self._tasks[tid]
            if st.state in (TaskState.SUCCEEDED, TaskState.FAILED, TaskState.CANCELLED):
                continue
            if st.state == TaskState.RUNNING and not include_running:
                continue
            if self.cancel(tid):
                n += 1
        return n

    def summary(self) -> dict:
        with self._lock:
            counts: dict[str, int] = {}
            for st in self._tasks.values():
                counts[st.state.value] = counts.get(st.state.value, 0) + 1
            active_res = sum(len(v) for v in self._reservations.values())
            return {
                "tasks_total": len(self._tasks),
                "state_counts": counts,
                "active_resource_reservations": active_res,
                "cpu_worker": self.cpu.stats(),
                "gpu_worker": self.gpu.stats(),
                "tasks": [st.as_dict() for st in self._tasks.values()],
            }

    def shutdown(self) -> None:
        self.cancel_all(include_running=True)
        self.cpu.shutdown(wait=True)
        self.gpu.shutdown(wait=True)
