# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""CUDA stream/event helpers used by OpenVTA P2 prefetch and staging."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class CudaStreamSet:
    copy_stream: torch.cuda.Stream
    compute_stream: torch.cuda.Stream
    device: torch.device

    @classmethod
    def create(cls, device: str | torch.device = "cuda:0") -> "CudaStreamSet":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        dev = torch.device(device)
        with torch.cuda.device(dev):
            return cls(copy_stream=torch.cuda.Stream(device=dev), compute_stream=torch.cuda.Stream(device=dev), device=dev)

    def record_copy_event(self) -> torch.cuda.Event:
        event = torch.cuda.Event()
        event.record(self.copy_stream)
        return event

    def wait_copy_on_current_stream(self, event: torch.cuda.Event) -> None:
        torch.cuda.current_stream(self.device).wait_event(event)

    def async_h2d(self, src_cpu: torch.Tensor, dst_gpu: torch.Tensor) -> torch.cuda.Event:
        """Copy pinned CPU -> GPU on copy_stream; returns event to wait on."""
        if not src_cpu.is_pinned():
            raise ValueError("async_h2d requires a pinned CPU tensor; use pageable copy for unpinned data")
        if src_cpu.numel() != dst_gpu.numel():
            raise ValueError("source and destination sizes differ")
        with torch.cuda.stream(self.copy_stream):
            dst_gpu.copy_(src_cpu, non_blocking=True)
            event = torch.cuda.Event()
            event.record(self.copy_stream)
        return event

    def async_d2h(self, src_gpu: torch.Tensor, dst_cpu_pinned: torch.Tensor) -> torch.cuda.Event:
        if not dst_cpu_pinned.is_pinned():
            raise ValueError("async_d2h requires a pinned CPU destination")
        with torch.cuda.stream(self.copy_stream):
            dst_cpu_pinned.copy_(src_gpu, non_blocking=True)
            event = torch.cuda.Event()
            event.record(self.copy_stream)
        return event

    def synchronize(self) -> None:
        self.copy_stream.synchronize()
        self.compute_stream.synchronize()
