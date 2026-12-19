# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Read-only PyTorch / CUDA environment probe for OpenVTA P0.

This module inspects the Python interpreter and the already-installed ``torch``
package. It is strictly read-only:

* it never installs, upgrades, downloads or imports anything on demand;
* it never creates tensors (in particular no CUDA tensor);
* it never allocates GPU memory, changes device state, global torch settings or
  environment variables.

The only torch calls made are metadata queries: ``torch.__version__``,
``torch.version.cuda``, ``torch.backends.cudnn.version()``,
``torch.cuda.is_available()``, ``torch.cuda.device_count()`` and (only when
CUDA is reported available) ``torch.cuda.get_device_properties(index)``.

If ``torch`` cannot be imported, the probe degrades gracefully: torch-related
fields are ``None`` / ``False`` / ``0`` / empty and the failure is recorded in
``notes`` instead of raising.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from typing import Any

__all__ = [
    "TorchDeviceInfo",
    "TorchEnvironment",
    "probe_torch_environment",
]


@dataclass(frozen=True)
class TorchDeviceInfo:
    """Metadata for one CUDA device as reported by torch (no allocation)."""

    index: int
    name: str
    compute_capability: str
    total_memory_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "compute_capability": self.compute_capability,
            "total_memory_bytes": self.total_memory_bytes,
        }


@dataclass(frozen=True)
class TorchEnvironment:
    """Frozen, JSON-serialisable snapshot of the Python/torch/CUDA environment."""

    python_version: str
    python_executable: str
    torch_version: str | None
    torch_cuda_build: str | None
    cudnn_version: int | None
    cuda_available: bool
    device_count: int
    devices: tuple[TorchDeviceInfo, ...] = ()
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready mapping (devices and notes become lists)."""

        return {
            "python_version": self.python_version,
            "python_executable": self.python_executable,
            "torch_version": self.torch_version,
            "torch_cuda_build": self.torch_cuda_build,
            "cudnn_version": self.cudnn_version,
            "cuda_available": self.cuda_available,
            "device_count": self.device_count,
            "devices": [device.to_dict() for device in self.devices],
            "notes": list(self.notes),
        }

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialise to JSON; non-finite numbers are rejected."""

        if indent is None:
            return json.dumps(
                self.to_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, indent=indent)


def probe_torch_environment() -> TorchEnvironment:
    """Inspect Python and the installed torch package without side effects.

    Returns a :class:`TorchEnvironment`. Import failures and individual metadata
    query failures are reported in ``notes``; the function does not raise for
    environment limitations.
    """

    python_version = platform.python_version()
    python_executable = sys.executable
    notes: list[str] = []

    try:
        import torch  # imported lazily so a broken/missing torch can be reported in notes
    except Exception as exc:  # noqa: BLE001 - any import failure degrades gracefully
        notes.append(f"torch import failed: {type(exc).__name__}: {exc}")
        return TorchEnvironment(
            python_version=python_version,
            python_executable=python_executable,
            torch_version=None,
            torch_cuda_build=None,
            cudnn_version=None,
            cuda_available=False,
            device_count=0,
            devices=(),
            notes=tuple(notes),
        )

    raw_torch_version = getattr(torch, "__version__", None)
    torch_version = str(raw_torch_version) if raw_torch_version is not None else None

    torch_cuda_build: str | None = None
    version_module = getattr(torch, "version", None)
    raw_cuda_build = getattr(version_module, "cuda", None) if version_module is not None else None
    if raw_cuda_build is not None:
        torch_cuda_build = str(raw_cuda_build)

    cudnn_version: int | None = None
    try:
        backends = getattr(torch, "backends", None)
        cudnn = getattr(backends, "cudnn", None) if backends is not None else None
        if cudnn is not None:
            raw_cudnn_version = cudnn.version()
            if raw_cudnn_version is not None:
                cudnn_version = int(raw_cudnn_version)
    except Exception as exc:  # noqa: BLE001 - metadata probe must not fail the whole snapshot
        notes.append(f"torch.backends.cudnn.version() failed: {type(exc).__name__}: {exc}")

    cuda_available = False
    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception as exc:  # noqa: BLE001
        notes.append(f"torch.cuda.is_available() failed: {type(exc).__name__}: {exc}")

    device_count = 0
    devices: list[TorchDeviceInfo] = []
    if cuda_available:
        try:
            device_count = int(torch.cuda.device_count())
        except Exception as exc:  # noqa: BLE001
            notes.append(f"torch.cuda.device_count() failed: {type(exc).__name__}: {exc}")
            device_count = 0

        for index in range(device_count):
            # get_device_properties is a metadata query; it allocates no tensor.
            try:
                props = torch.cuda.get_device_properties(index)
                devices.append(
                    TorchDeviceInfo(
                        index=index,
                        name=str(props.name),
                        compute_capability=f"{int(props.major)}.{int(props.minor)}",
                        total_memory_bytes=int(props.total_memory),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                notes.append(
                    f"torch.cuda.get_device_properties({index}) failed: "
                    f"{type(exc).__name__}: {exc}"
                )

        if device_count == 0:
            notes.append(
                "torch.cuda.is_available() is True but torch.cuda.device_count() reported "
                "no CUDA devices; no GPU device was probed."
            )
    elif torch_cuda_build is None:
        notes.append(
            "torch is a CPU-only build (torch.version.cuda is None); CUDA is unavailable "
            "and no GPU device was probed."
        )
    else:
        notes.append(
            f"torch was built with CUDA {torch_cuda_build} but torch.cuda.is_available() "
            "is False; no GPU device was probed."
        )

    return TorchEnvironment(
        python_version=python_version,
        python_executable=python_executable,
        torch_version=torch_version,
        torch_cuda_build=torch_cuda_build,
        cudnn_version=cudnn_version,
        cuda_available=cuda_available,
        device_count=device_count,
        devices=tuple(devices),
        notes=tuple(notes),
    )
