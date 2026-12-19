# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Group offload lifecycle engine for OpenVTA P2.

Two group backends are supported:
* stage-level groups owned by OpenVTA (transformer group, VAE group),
* transformer block groups applied through diffusers' mature group-offload hooks
  (reused rather than reimplemented, as allowed by the task's engineering rule).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable

from .memory import BudgetExceeded, MemoryManager


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


class GroupState(str, Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    RESIDENT = "resident"
    MANAGED = "managed"
    OFFLOADING = "offloading"
    FAILED = "failed"


@dataclass
class GroupSpec:
    name: str
    kind: str
    estimated_mib: float
    load_fn: Callable[[], Any]
    unload_fn: Callable[[], Any]
    backend: str = "openvta_stage_group"
    state: GroupState = GroupState.UNLOADED
    load_count: int = 0
    unload_count: int = 0
    last_error: str | None = None
    load_s: float | None = None
    unload_s: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "name": self.name, "kind": self.kind, "estimated_mib": self.estimated_mib,
            "backend": self.backend, "state": self.state.value, "load_count": self.load_count,
            "unload_count": self.unload_count, "last_error": self.last_error,
            "load_s": self.load_s, "unload_s": self.unload_s, "metadata": self.metadata,
        }


@dataclass(frozen=True)
class BlockGroupPlan:
    offload_type: str = "block_level"
    num_blocks_per_group: int | None = 1
    non_blocking: bool = True
    use_stream: bool = False
    record_stream: bool = False
    low_cpu_mem_usage: bool = True
    onload_device: str = "cuda"
    offload_device: str = "cpu"

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def apply_block_group_offload(transformer: Any, plan: BlockGroupPlan, *, use_stream: bool | None = None) -> dict:
    """Install diffusers block-level group offload hooks on a transformer."""
    use_stream = plan.use_stream if use_stream is None else use_stream
    kwargs = dict(
        onload_device=plan.onload_device,
        offload_device=plan.offload_device,
        offload_type=plan.offload_type,
        num_blocks_per_group=plan.num_blocks_per_group,
        non_blocking=plan.non_blocking,
        use_stream=use_stream,
        record_stream=plan.record_stream if use_stream else False,
        low_cpu_mem_usage=plan.low_cpu_mem_usage,
    )
    transformer.enable_group_offload(**kwargs)
    return {"backend": "diffusers.enable_group_offload", **{k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v)) for k, v in kwargs.items()}}


def remove_block_group_offload(transformer: Any) -> None:
    remove = getattr(transformer, "remove_all_hooks", None)
    if callable(remove):
        remove()
        return
    # diffusers 0.43 keeps hooks in a HookRegistry per module. Remove the
    # group-offload hooks (and any first-call lazy prefetch/tracker hooks) in
    # reverse registration order without recursing on every removal.
    hook_names = ("layer_execution_tracker", "lazy_prefetch_group_offloading", "group_offloading")
    for mod in list(transformer.modules()):
        registry = getattr(mod, "_diffusers_hook", None)
        if registry is None:
            continue
        hooks = getattr(registry, "hooks", None)
        if hooks is None:
            continue
        for name in hook_names:
            if name in hooks:
                registry.remove_hook(name, recurse=False)


class GroupOffloadEngine:
    """Tracks lifecycle, budgets and errors of named model groups."""

    def __init__(self, memory: MemoryManager | None = None):
        self.memory = memory
        self._lock = threading.RLock()
        self._groups: dict[str, GroupSpec] = {}
        self._events: list[dict] = []

    def register(self, spec: GroupSpec) -> None:
        with self._lock:
            if spec.name in self._groups:
                raise ValueError(f"group already registered: {spec.name}")
            self._groups[spec.name] = spec
            self._log("registered", group=spec.name, kind=spec.kind, estimated_mib=spec.estimated_mib, backend=spec.backend)

    def _log(self, event: str, **payload) -> None:
        self._events.append({"at": now_iso(), "event": event, **payload})

    def get(self, name: str) -> GroupSpec:
        with self._lock:
            return self._groups[name]

    def state(self, name: str) -> GroupState:
        return self.get(name).state

    def activate(self, name: str) -> GroupSpec:
        with self._lock:
            group = self._groups[name]
            if group.state == GroupState.RESIDENT or group.state == GroupState.MANAGED:
                return group
            group.state = GroupState.LOADING
            group.last_error = None
        t0 = time.perf_counter()
        try:
            group.load_fn()
            if self.memory is not None:
                self.memory.assert_budget(f"group_activate:{name}")
        except BaseException as exc:
            with self._lock:
                group.last_error = f"{type(exc).__name__}: {exc}"
                try:
                    group.unload_fn()
                except Exception:
                    pass
                group.state = GroupState.FAILED
                self._log("activate_failed", group=name, error=group.last_error)
            raise
        with self._lock:
            group.state = GroupState.MANAGED if group.backend == "diffusers_block_group" else GroupState.RESIDENT
            group.load_count += 1
            group.load_s = round(time.perf_counter() - t0, 4)
            self._log("activated", group=name, seconds=group.load_s, state=group.state.value)
            return group

    def offload(self, name: str) -> GroupSpec:
        with self._lock:
            group = self._groups[name]
            if group.state == GroupState.UNLOADED:
                return group
            group.state = GroupState.OFFLOADING
        t0 = time.perf_counter()
        try:
            group.unload_fn()
            if self.memory is not None:
                self.memory.assert_budget(f"group_offload:{name}")
        except BaseException as exc:
            with self._lock:
                group.last_error = f"{type(exc).__name__}: {exc}"
                group.state = GroupState.FAILED
                self._log("offload_failed", group=name, error=group.last_error)
            raise
        with self._lock:
            group.state = GroupState.UNLOADED
            group.unload_count += 1
            group.unload_s = round(time.perf_counter() - t0, 4)
            self._log("offloaded", group=name, seconds=group.unload_s)
            return group

    def is_resident(self, name: str) -> bool:
        return self._groups[name].state in (GroupState.RESIDENT, GroupState.MANAGED)

    def summary(self) -> dict:
        with self._lock:
            return {
                "groups": [g.as_dict() for g in self._groups.values()],
                "events": self._events[-80:],
                "active_groups": [g.name for g in self._groups.values() if g.state in (GroupState.RESIDENT, GroupState.MANAGED)],
                "error_groups": [g.name for g in self._groups.values() if g.state == GroupState.FAILED],
            }
