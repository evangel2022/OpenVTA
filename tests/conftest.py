# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Shared pytest fixtures for the OpenVTA P0 Python test suite.

The fixtures in this file locate real build artifacts and run the real native
DLL and Rust hardware probe. Missing artifacts are reported with
``pytest.fail``-equivalent assertion errors *inside test bodies* (never
``pytest.skip``) and include build instructions, so a missing build is reported
as a FAILED test rather than a skip (or a setup error).
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

# tests/conftest.py -> tests -> repository root.
REPO_ROOT = Path(__file__).resolve().parents[1]

_IS_WINDOWS = sys.platform == "win32"
NATIVE_DLL_NAME = "openvta_native.dll" if _IS_WINDOWS else "libopenvta_native.so"
NATIVE_DLL_DEFAULT = REPO_ROOT / "build" / "native" / "bin" / NATIVE_DLL_NAME
NATIVE_SEARCH_ROOT = REPO_ROOT / "build" / "native"
PROBE_EXE_NAME = "openvta-hardware-probe.exe" if _IS_WINDOWS else "openvta-hardware-probe"
PROBE_DEBUG = REPO_ROOT / "target" / "debug" / PROBE_EXE_NAME
PROBE_RELEASE = REPO_ROOT / "target" / "release" / PROBE_EXE_NAME

_NATIVE_BUILD_HINT = (
    "Build the C++ native library first (from the repository root):\n"
    '  cmake -S native -B build/native -G "Visual Studio 18 2026" -A x64\n'
    "  cmake --build build/native --config Release\n"
    "  ctest --test-dir build/native -C Release --output-on-failure\n"
    "Expected artifact: build/native/bin/openvta_native.dll "
    "(or set OPENVTA_NATIVE_DLL to an existing DLL)."
)

_PROBE_BUILD_HINT = (
    "Build the Rust hardware probe first (from the repository root; run inside a VS developer "
    "environment if the MSVC linker is not on PATH):\n"
    "  cargo build -p openvta-hardware --bin openvta-hardware-probe\n"
    "Expected artifact: target/debug/openvta-hardware-probe.exe "
    "(or set OPENVTA_HARDWARE_PROBE to an existing executable)."
)


@dataclass(frozen=True)
class ProbeRun:
    """Captured result of one real execution of the Rust hardware probe."""

    path: Path
    returncode: int
    stdout: str
    stderr: str


class MissingArtifactError(AssertionError):
    """Raised inside a test body when a required build artifact is missing."""


class _MissingArtifact:
    """Sentinel returned by artifact fixtures when the artifact is unavailable.

    Any use of the value inside a test raises :class:`MissingArtifactError`
    carrying the build instructions. Returning a sentinel instead of raising
    during fixture setup makes pytest report the tests as FAILED (not ERROR or
    SKIPPED), which is the required behaviour for a missing DLL/probe.
    """

    def __init__(self, message: str) -> None:
        object.__setattr__(self, "_message", message)

    def _fail(self) -> None:
        raise MissingArtifactError(object.__getattribute__(self, "_message"))

    def __getattr__(self, name: str) -> None:
        self._fail()

    def __getitem__(self, key: object) -> None:
        self._fail()

    def __iter__(self) -> None:
        self._fail()

    def __len__(self) -> int:
        self._fail()
        return 0  # unreachable


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Absolute path of the OpenVTA repository root."""

    return REPO_ROOT


@pytest.fixture(scope="session")
def model_config_dir(repo_root: Path) -> Path:
    """Directory holding the lead-owned P0 model descriptor configs."""

    return repo_root / "configs" / "models"


@pytest.fixture(scope="session")
def runtime_config_path(repo_root: Path) -> Path:
    """Path of the lead-owned planning-only runtime config."""

    return repo_root / "configs" / "runtime" / "rtx5050-8gb.json"


def _resolve_native_dll() -> tuple[Path | None, str]:
    """Locate the native DLL: env override, stable build path, then build tree."""

    override = os.environ.get("OPENVTA_NATIVE_DLL")
    if override:
        return Path(override), "OPENVTA_NATIVE_DLL"
    if NATIVE_DLL_DEFAULT.is_file():
        return NATIVE_DLL_DEFAULT, "build/native/bin"
    if NATIVE_SEARCH_ROOT.is_dir():
        matches = sorted(
            (path for path in NATIVE_SEARCH_ROOT.rglob(NATIVE_DLL_NAME) if path.is_file()),
            # Prefer a Release output if several builds exist.
            key=lambda path: (
                0 if any(part.lower() == "release" for part in path.parts) else 1,
                len(path.parts),
                str(path),
            ),
        )
        if matches:
            return matches[0], "search of build/native"
    return None, "not found"


@pytest.fixture(scope="session")
def native_dll_path() -> Path:
    """Resolved path of openvta_native.dll, or a sentinel that fails tests with a hint."""

    path, source = _resolve_native_dll()
    if path is None:
        return _MissingArtifact(  # type: ignore[return-value]
            f"openvta_native DLL not found (looked via {source}).\n{_NATIVE_BUILD_HINT}"
        )
    if not path.is_file():
        return _MissingArtifact(  # type: ignore[return-value]
            f"native DLL resolved via {source} does not exist: {path}\n{_NATIVE_BUILD_HINT}"
        )
    return path


@pytest.fixture(scope="session")
def native_lib(native_dll_path: Path) -> ctypes.CDLL:
    """Load the real native DLL through ctypes with the P0 C ABI prototypes."""

    if not isinstance(native_dll_path, Path):
        return native_dll_path  # type: ignore[return-value]
    try:
        lib = ctypes.CDLL(str(native_dll_path))
    except OSError as exc:
        return _MissingArtifact(  # type: ignore[return-value]
            f"failed to load native DLL {native_dll_path}: {exc}\n{_NATIVE_BUILD_HINT}"
        )

    lib.openvta_native_abi_version.argtypes = []
    lib.openvta_native_abi_version.restype = ctypes.c_uint32
    lib.openvta_native_align_up.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.openvta_native_align_up.restype = ctypes.c_int
    lib.openvta_native_build_info.argtypes = []
    lib.openvta_native_build_info.restype = ctypes.c_char_p
    return lib


def _resolve_hardware_probe() -> tuple[Path | None, str]:
    """Locate the Rust hardware probe: env override, then debug/release builds."""

    override = os.environ.get("OPENVTA_HARDWARE_PROBE")
    if override:
        return Path(override), "OPENVTA_HARDWARE_PROBE"
    if PROBE_DEBUG.is_file():
        return PROBE_DEBUG, "target/debug"
    if PROBE_RELEASE.is_file():
        return PROBE_RELEASE, "target/release"
    return None, "not found"


@pytest.fixture(scope="session")
def hardware_probe_path() -> Path:
    """Resolved path of openvta-hardware-probe, or a sentinel that fails tests with a hint."""

    path, source = _resolve_hardware_probe()
    if path is None:
        return _MissingArtifact(  # type: ignore[return-value]
            f"openvta-hardware-probe not found (looked via {source}).\n{_PROBE_BUILD_HINT}"
        )
    if not path.is_file():
        return _MissingArtifact(  # type: ignore[return-value]
            f"hardware probe resolved via {source} does not exist: {path}\n{_PROBE_BUILD_HINT}"
        )
    return path


@pytest.fixture(scope="session")
def hardware_probe_run(hardware_probe_path: Path) -> ProbeRun:
    """Run the real Rust hardware probe once and capture its raw stdout/stderr."""

    if not isinstance(hardware_probe_path, Path):
        return hardware_probe_path  # type: ignore[return-value]
    try:
        completed = subprocess.run(
            [str(hardware_probe_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            timeout=180,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _MissingArtifact(  # type: ignore[return-value]
            f"hardware probe timed out after 180s: {hardware_probe_path}\n{_PROBE_BUILD_HINT}"
        )
    except OSError as exc:
        return _MissingArtifact(  # type: ignore[return-value]
            f"failed to execute hardware probe {hardware_probe_path}: {exc}\n{_PROBE_BUILD_HINT}"
        )

    stdout = completed.stdout.decode("utf-8", errors="replace")
    stderr = completed.stderr.decode("utf-8", errors="replace")
    if completed.returncode != 0:
        return _MissingArtifact(  # type: ignore[return-value]
            f"hardware probe exited with code {completed.returncode}: {hardware_probe_path}\n"
            f"stdout: {stdout!r}\nstderr: {stderr!r}\n{_PROBE_BUILD_HINT}"
        )
    return ProbeRun(
        path=hardware_probe_path,
        returncode=completed.returncode,
        stdout=stdout,
        stderr=stderr,
    )


@pytest.fixture(scope="session")
def hardware_snapshot(hardware_probe_run: ProbeRun) -> dict[str, Any]:
    """Parse the probe's real stdout as JSON, or return a failing sentinel."""

    if not isinstance(hardware_probe_run, ProbeRun):
        return hardware_probe_run  # type: ignore[return-value]
    raw = hardware_probe_run.stdout.strip()
    if not raw:
        return _MissingArtifact(  # type: ignore[return-value]
            f"hardware probe produced empty stdout: {hardware_probe_run.path}\n"
            f"stderr: {hardware_probe_run.stderr!r}\n{_PROBE_BUILD_HINT}"
        )
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return _MissingArtifact(  # type: ignore[return-value]
            f"hardware probe stdout is not valid JSON ({exc}): {raw[:500]!r}\n{_PROBE_BUILD_HINT}"
        )
    if not isinstance(parsed, dict):
        return _MissingArtifact(  # type: ignore[return-value]
            f"hardware probe JSON must be an object, got {type(parsed).__name__}\n{_PROBE_BUILD_HINT}"
        )
    return parsed
