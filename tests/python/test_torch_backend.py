# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Tests for the read-only PyTorch/CUDA backend probe."""

from __future__ import annotations

import dataclasses
import json
import platform
import sys
import types
from pathlib import Path

import pytest

from backends import TorchDeviceInfo, TorchEnvironment, probe_torch_environment
from backends.torch_backend import probe_torch_environment as probe_from_module

_EXPECTED_KEYS = [
    "python_version",
    "python_executable",
    "torch_version",
    "torch_cuda_build",
    "cudnn_version",
    "cuda_available",
    "device_count",
    "devices",
    "notes",
]


@pytest.fixture(scope="module")
def env() -> TorchEnvironment:
    return probe_torch_environment()


def test_probe_is_exported_from_package() -> None:
    assert probe_torch_environment is probe_from_module
    assert callable(probe_torch_environment)


def test_returns_frozen_dataclass_with_tuple_collections(env: TorchEnvironment) -> None:
    assert isinstance(env, TorchEnvironment)
    assert dataclasses.is_dataclass(env)
    assert env.__dataclass_params__.frozen is True
    with pytest.raises(dataclasses.FrozenInstanceError):
        env.cuda_available = True  # type: ignore[misc]
    assert isinstance(env.devices, tuple)
    assert isinstance(env.notes, tuple)
    assert all(isinstance(note, str) for note in env.notes)
    assert all(isinstance(device, TorchDeviceInfo) for device in env.devices)


def test_python_fields_match_runtime(env: TorchEnvironment) -> None:
    assert env.python_version == platform.python_version()
    assert env.python_version == ".".join(str(part) for part in sys.version_info[:3])
    assert env.python_executable == sys.executable
    assert Path(env.python_executable).resolve() == Path(sys.executable).resolve()


def test_torch_fields_match_installed_torch(env: TorchEnvironment) -> None:
    import torch

    assert env.torch_version == torch.__version__
    assert env.torch_cuda_build == torch.version.cuda
    assert env.cuda_available == torch.cuda.is_available()
    assert env.device_count == torch.cuda.device_count()
    try:
        expected_cudnn = torch.backends.cudnn.version()
    except Exception:  # pragma: no cover - defensive: probe records the failure in notes
        expected_cudnn = None
    assert env.cudnn_version == expected_cudnn


def test_current_environment_is_cpu_only(env: TorchEnvironment) -> None:
    # Current audited environment: Python 3.14.4 + torch 2.10.0+cpu, no CUDA.
    assert env.torch_version == "2.10.0+cpu"
    assert env.torch_cuda_build is None
    assert env.cudnn_version is None
    assert env.cuda_available is False
    assert env.device_count == 0
    assert env.devices == ()
    assert env.notes, "CPU-only probe result should carry an explanatory note"
    assert any("CPU-only" in note and "no GPU device was probed" in note for note in env.notes)


def test_device_count_is_consistent_with_devices(env: TorchEnvironment) -> None:
    assert len(env.devices) == env.device_count
    if not env.cuda_available:
        assert env.devices == ()
    for position, device in enumerate(env.devices):
        assert device.index == position
        assert device.name
        assert device.compute_capability
        assert device.total_memory_bytes > 0


def test_to_dict_and_to_json_are_json_serializable(env: TorchEnvironment) -> None:
    payload = env.to_dict()
    assert list(payload) == _EXPECTED_KEYS
    assert payload["devices"] == []
    assert payload["notes"] == list(env.notes)

    text = json.dumps(payload, allow_nan=False)
    assert json.loads(text) == payload

    compact = env.to_json()
    assert compact == json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    assert json.loads(compact) == payload
    assert json.loads(env.to_json(indent=2)) == payload
    assert "\n" in env.to_json(indent=2)


def test_probe_is_read_only_and_repeatable(env: TorchEnvironment) -> None:
    second = probe_torch_environment()
    assert second == env
    assert second.to_dict() == env.to_dict()
    # Frozen dataclass: the first snapshot must not have been mutated by the call.
    assert env.devices == ()


def test_import_failure_degrades_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    # Setting sys.modules["torch"] = None makes ``import torch`` raise ImportError.
    monkeypatch.setitem(sys.modules, "torch", None)
    degraded = probe_torch_environment()

    assert isinstance(degraded, TorchEnvironment)
    assert degraded.python_version == platform.python_version()
    assert degraded.python_executable == sys.executable
    assert degraded.torch_version is None
    assert degraded.torch_cuda_build is None
    assert degraded.cudnn_version is None
    assert degraded.cuda_available is False
    assert degraded.device_count == 0
    assert degraded.devices == ()
    assert any("torch import failed" in note for note in degraded.notes)
    # The degraded result must still be JSON-serialisable.
    json.dumps(degraded.to_dict(), allow_nan=False)


def test_device_info_is_frozen_and_serializable() -> None:
    device = TorchDeviceInfo(
        index=0,
        name="NVIDIA GeForce RTX 5050",
        compute_capability="12.0",
        total_memory_bytes=8_151 * 1024 * 1024,
    )
    assert device.to_dict() == {
        "index": 0,
        "name": "NVIDIA GeForce RTX 5050",
        "compute_capability": "12.0",
        "total_memory_bytes": 8_546_942_976,
    }
    with pytest.raises(dataclasses.FrozenInstanceError):
        device.index = 1  # type: ignore[misc]

    # A synthetic CUDA snapshot (no GPU involved) must serialise correctly too.
    synthetic = TorchEnvironment(
        python_version="3.14.4",
        python_executable="python.exe",
        torch_version="9.9.9+cu128",
        torch_cuda_build="12.8",
        cudnn_version=9100,
        cuda_available=True,
        device_count=1,
        devices=(device,),
        notes=(),
    )
    payload = synthetic.to_dict()
    assert payload["devices"] == [device.to_dict()]
    assert payload["cuda_available"] is True
    assert json.loads(synthetic.to_json()) == payload


def test_cuda_device_mapping_with_fake_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the CUDA metadata branch without any real GPU or allocation."""

    properties = types.SimpleNamespace(
        name="NVIDIA GeForce RTX 5050",
        major=12,
        minor=0,
        total_memory=8_546_942_976,
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "9.9.9+cu128"  # type: ignore[attr-defined]
    fake_torch.version = types.SimpleNamespace(cuda="12.8")  # type: ignore[attr-defined]
    fake_torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
        cudnn=types.SimpleNamespace(version=lambda: 9100)
    )

    def fake_properties(index: int) -> types.SimpleNamespace:
        assert index == 0
        return properties

    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_properties=fake_properties,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    env = probe_torch_environment()
    assert env.torch_version == "9.9.9+cu128"
    assert env.torch_cuda_build == "12.8"
    assert env.cudnn_version == 9100
    assert env.cuda_available is True
    assert env.device_count == 1
    assert env.devices == (
        TorchDeviceInfo(
            index=0,
            name="NVIDIA GeForce RTX 5050",
            compute_capability="12.0",
            total_memory_bytes=8_546_942_976,
        ),
    )
    assert not any("failed" in note for note in env.notes)


def test_partial_device_query_failure_is_recorded_in_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    properties = types.SimpleNamespace(
        name="NVIDIA GeForce RTX 5050", major=12, minor=0, total_memory=8_546_942_976
    )

    def fake_properties(index: int) -> types.SimpleNamespace:
        if index == 1:
            raise RuntimeError("simulated device query failure")
        return properties

    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "9.9.9+cu128"  # type: ignore[attr-defined]
    fake_torch.version = types.SimpleNamespace(cuda="12.8")  # type: ignore[attr-defined]
    fake_torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
        cudnn=types.SimpleNamespace(version=lambda: 9100)
    )
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        device_count=lambda: 2,
        get_device_properties=fake_properties,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    env = probe_torch_environment()
    assert env.cuda_available is True
    assert env.device_count == 2
    assert len(env.devices) == 1
    assert env.devices[0].index == 0
    assert any("get_device_properties(1) failed" in note for note in env.notes)
    assert any("simulated device query failure" in note for note in env.notes)
