# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""OpenVTA P2 heterogeneous acceleration runtime (research prototype).

Real GPU/CPU scheduling, budgeted memory management, group offload and async
prefetch for CogVideoX-2B on the P1 environment.  See p2/README.md and
docs/P2-REPORT.md for measured results and limitations.
"""

from .accelerator import CudaStreamSet
from .memory import BudgetExceeded, MemoryBudget, MemoryManager, Reservation, ResourceSnapshot
from .prefetch import PrefetchEngine, PrefetchError, PrefetchCancelled, PrefetchStats
from .scheduler import HeterogeneousScheduler, TaskState, TaskStatus

__all__ = [
    "CudaStreamSet",
    "BudgetExceeded",
    "MemoryBudget",
    "MemoryManager",
    "Reservation",
    "ResourceSnapshot",
    "PrefetchEngine",
    "PrefetchError",
    "PrefetchCancelled",
    "PrefetchStats",
    "HeterogeneousScheduler",
    "TaskState",
    "TaskStatus",
]
