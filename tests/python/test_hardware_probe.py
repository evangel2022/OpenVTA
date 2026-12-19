# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Bridge tests for the real Rust hardware probe used by OpenVTA P0.

The probe is executed as a subprocess from ``target/debug/openvta-hardware-probe.exe``
(or ``OPENVTA_HARDWARE_PROBE``) and its stdout is parsed as JSON. A missing
probe or a non-zero exit is a hard failure with build instructions, never a
skip. Assertions pin the audited target machine (RTX 5050 8GB, i5-14600KF,
32GB RAM) and cross-check against docs/evidence/system-audit.json.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

_MIB = 1024 * 1024
_EXPECTED_TOP_LEVEL_KEYS = [
    "schema_version",
    "captured_at_unix_ms",
    "hostname",
    "os",
    "cpu",
    "memory",
    "gpus",
    "warnings",
]
_EXPECTED_OS_KEYS = ["name", "version", "build", "architecture"]
_EXPECTED_CPU_KEYS = [
    "model",
    "physical_cores",
    "logical_cores",
    "max_clock_mhz",
    "l2_cache_bytes",
    "l3_cache_bytes",
]
_EXPECTED_MEMORY_KEYS = ["total_bytes", "available_bytes"]
_EXPECTED_GPU_KEYS = [
    "index",
    "name",
    "memory_total_bytes",
    "memory_free_bytes",
    "memory_used_bytes",
    "driver_version",
    "compute_capability",
    "cuda_umd_version",
    "telemetry_source",
]

# Audited hardware facts for this machine (docs/evidence/system-audit.json).
_AUDIT_TOTAL_MEMORY_BYTES = 34_138_931_200
_AUDIT_GPU_TOTAL_MIB = 8151
_AUDIT_GPU_TOTAL_BYTES = _AUDIT_GPU_TOTAL_MIB * _MIB  # 8_546_942_976


def _require_audit(repo_root: Path) -> dict[str, Any]:
    audit_path = repo_root / "docs" / "evidence" / "system-audit.json"
    if not audit_path.is_file():
        pytest.fail(
            f"system audit evidence is missing: {audit_path}; hardware probe assertions "
            "cross-check against it",
            pytrace=False,
        )
    try:
        return json.loads(audit_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        pytest.fail(f"system audit evidence is not valid JSON: {exc}", pytrace=False)


# --------------------------------------------------------------- execution layer


def test_probe_executed_successfully(hardware_probe_run: Any) -> None:
    assert hardware_probe_run.returncode == 0
    assert hardware_probe_run.path.is_file()


def test_probe_default_debug_path_exists(
    repo_root: Path, hardware_probe_path: Path
) -> None:
    # Always prove the resolved probe exists (the sentinel for a missing build
    # raises the build hint here, so this test cannot pass vacuously).
    assert hardware_probe_path.is_file()
    if not os.environ.get("OPENVTA_HARDWARE_PROBE"):
        default = repo_root / "target" / "debug" / (
            "openvta-hardware-probe.exe" if sys.platform == "win32" else "openvta-hardware-probe"
        )
        assert default.is_file(), f"expected Rust probe at {default}"
        assert hardware_probe_path.resolve() == default.resolve()


def test_stdout_is_a_single_line_json_object(
    hardware_probe_run: Any, hardware_snapshot: dict[str, Any]
) -> None:
    raw = hardware_probe_run.stdout.strip()
    assert raw, "probe stdout must not be empty"
    assert "\n" not in raw and "\r" not in raw, "probe must print one single-line JSON document"
    assert raw.startswith("{") and raw.endswith("}")
    assert isinstance(hardware_snapshot, dict)
    assert hardware_snapshot == json.loads(raw)
    # The snapshot is plain JSON data: no NaN/Infinity and fully round-trippable.
    assert json.loads(json.dumps(hardware_snapshot, allow_nan=False)) == hardware_snapshot
    assert len(hardware_probe_run.stdout.splitlines()) == 1


def test_second_real_probe_run_is_consistent(
    hardware_probe_run: Any, hardware_snapshot: dict[str, Any], repo_root: Path
) -> None:
    """Run the real probe again and check that the stable hardware facts agree."""

    try:
        completed = subprocess.run(
            [str(hardware_probe_run.path)],
            cwd=str(repo_root),
            capture_output=True,
            timeout=180,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("second hardware probe run timed out after 180s", pytrace=False)
    assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")
    second = json.loads(completed.stdout.decode("utf-8"))

    assert second["schema_version"] == hardware_snapshot["schema_version"]
    assert second["hostname"] == hardware_snapshot["hostname"]
    assert second["os"] == hardware_snapshot["os"]
    assert second["cpu"] == hardware_snapshot["cpu"]
    assert second["memory"]["total_bytes"] == hardware_snapshot["memory"]["total_bytes"]
    stable_gpu_keys = (
        "index",
        "name",
        "memory_total_bytes",
        "driver_version",
        "compute_capability",
        "cuda_umd_version",
        "telemetry_source",
    )
    assert [{k: gpu[k] for k in stable_gpu_keys} for gpu in second["gpus"]] == [
        {k: gpu[k] for k in stable_gpu_keys} for gpu in hardware_snapshot["gpus"]
    ]
    assert isinstance(second["captured_at_unix_ms"], int)
    assert second["captured_at_unix_ms"] >= hardware_snapshot["captured_at_unix_ms"]


# ------------------------------------------------------------------- schema shape


def test_top_level_schema_shape(hardware_snapshot: dict[str, Any]) -> None:
    assert list(hardware_snapshot) == _EXPECTED_TOP_LEVEL_KEYS
    assert hardware_snapshot["schema_version"] == 1
    assert isinstance(hardware_snapshot["schema_version"], int)
    assert isinstance(hardware_snapshot["captured_at_unix_ms"], int)
    assert isinstance(hardware_snapshot["hostname"], str) and hardware_snapshot["hostname"]
    assert isinstance(hardware_snapshot["os"], dict)
    assert isinstance(hardware_snapshot["cpu"], dict)
    assert isinstance(hardware_snapshot["memory"], dict)
    assert isinstance(hardware_snapshot["gpus"], list)
    assert isinstance(hardware_snapshot["warnings"], list)
    assert all(isinstance(warning, str) for warning in hardware_snapshot["warnings"])


def test_capture_timestamp_is_recent(hardware_snapshot: dict[str, Any]) -> None:
    captured = hardware_snapshot["captured_at_unix_ms"]
    now_ms = int(time.time() * 1000)
    assert 1_700_000_000_000 < captured <= now_ms + 60_000
    # Captured during this test session, not days ago.
    assert captured >= now_ms - 3_600_000


def test_hostname_is_real_machine_hostname(hardware_snapshot: dict[str, Any]) -> None:
    hostname = hardware_snapshot["hostname"]
    assert isinstance(hostname, str) and hostname.strip()
    assert hostname.lower() == socket.gethostname().lower()


# ------------------------------------------------------------------------- OS/CPU


def test_os_is_windows(hardware_snapshot: dict[str, Any]) -> None:
    os_info = hardware_snapshot["os"]
    assert list(os_info) == _EXPECTED_OS_KEYS
    assert "windows" in os_info["name"].lower()
    assert "11" in os_info["name"]
    assert os_info["version"].startswith("10.")
    assert os_info["build"].isdigit()
    assert os_info["architecture"].strip()


def test_cpu_is_i5_14600kf_with_20_logical_cores(hardware_snapshot: dict[str, Any]) -> None:
    cpu = hardware_snapshot["cpu"]
    assert list(cpu) == _EXPECTED_CPU_KEYS
    assert isinstance(cpu["model"], str)
    assert "i5-14600KF" in cpu["model"]
    assert cpu["physical_cores"] == 14
    assert cpu["logical_cores"] == 20
    assert isinstance(cpu["physical_cores"], int) and isinstance(cpu["logical_cores"], int)
    assert cpu["max_clock_mhz"] > 0
    assert cpu["l2_cache_bytes"] > 0
    assert cpu["l3_cache_bytes"] > 0
    assert cpu["physical_cores"] < cpu["logical_cores"]


def test_memory_is_32_gib_class_and_consistent(hardware_snapshot: dict[str, Any]) -> None:
    memory = hardware_snapshot["memory"]
    assert list(memory) == _EXPECTED_MEMORY_KEYS
    total = memory["total_bytes"]
    available = memory["available_bytes"]
    assert isinstance(total, int) and isinstance(available, int)
    assert 32_000_000_000 <= total <= 36_000_000_000
    assert total == _AUDIT_TOTAL_MEMORY_BYTES
    assert 0 < available <= total
    # CIM reports memory in KiB; the probe converts to bytes.
    assert total % 1024 == 0
    assert available % 1024 == 0


# ----------------------------------------------------------------------- GPU facts


def _rtx_5050_gpu(hardware_snapshot: dict[str, Any]) -> dict[str, Any]:
    gpus = hardware_snapshot["gpus"]
    assert gpus, "expected at least one GPU from nvidia-smi on this machine"
    matches = [gpu for gpu in gpus if "RTX 5050" in gpu.get("name", "")]
    assert matches, f"RTX 5050 not found in GPU list: {[gpu.get('name') for gpu in gpus]}"
    return matches[0]


def test_gpu_list_contains_rtx_5050(hardware_snapshot: dict[str, Any]) -> None:
    gpu = _rtx_5050_gpu(hardware_snapshot)
    assert list(gpu) == _EXPECTED_GPU_KEYS
    assert gpu["index"] == 0
    assert gpu["name"] == "NVIDIA GeForce RTX 5050"
    assert gpu["telemetry_source"] == "nvidia-smi"


def test_gpu_memory_total_is_8151_mib_converted_to_bytes(
    hardware_snapshot: dict[str, Any],
) -> None:
    gpu = _rtx_5050_gpu(hardware_snapshot)
    assert gpu["memory_total_bytes"] == _AUDIT_GPU_TOTAL_BYTES
    assert gpu["memory_total_bytes"] == 8_546_942_976
    assert gpu["memory_total_bytes"] == _AUDIT_GPU_TOTAL_MIB * 1024 * 1024
    assert gpu["memory_total_bytes"] % _MIB == 0

    # Free/used are likewise MiB->bytes conversions and must be sane.
    for key in ("memory_free_bytes", "memory_used_bytes"):
        value = gpu[key]
        assert isinstance(value, int)
        assert value >= 0
        assert value <= gpu["memory_total_bytes"]
        assert value % _MIB == 0
    assert gpu["memory_free_bytes"] > 0
    assert gpu["memory_used_bytes"] + gpu["memory_free_bytes"] <= gpu["memory_total_bytes"]


def test_gpu_driver_and_compute_capability(hardware_snapshot: dict[str, Any]) -> None:
    gpu = _rtx_5050_gpu(hardware_snapshot)
    assert gpu["driver_version"] == "621.14"
    assert gpu["compute_capability"] == "12.0"
    assert isinstance(gpu["compute_capability"], str)  # kept verbatim, e.g. "12.0"
    umd = gpu["cuda_umd_version"]
    assert umd is None or (isinstance(umd, str) and umd.strip())
    if umd is not None:
        assert umd == "13.5"


# ----------------------------------------------------- cross-check with audit JSON


def test_snapshot_matches_system_audit_evidence(
    hardware_snapshot: dict[str, Any], repo_root: Path
) -> None:
    audit = _require_audit(repo_root)
    snapshot = hardware_snapshot

    assert snapshot["hostname"] == audit["hostname"]
    assert snapshot["os"]["name"] == audit["os"]["caption"]
    assert snapshot["os"]["version"] == audit["os"]["version"]
    assert snapshot["os"]["build"] == audit["os"]["build"]
    assert snapshot["os"]["architecture"] == audit["os"]["architecture"]

    # CIM Win32_Processor and Win32_OperatingSystem agree with the audit's
    # Win32_ComputerSystem/Win32_Processor capture.
    assert audit["cpu"]["name"] in snapshot["cpu"]["model"]
    assert snapshot["cpu"]["physical_cores"] == audit["cpu"]["physical_cores"]
    assert snapshot["cpu"]["logical_cores"] == audit["cpu"]["logical_cores"]
    assert snapshot["cpu"]["logical_cores"] == audit["computer_system"]["logical_processors"]
    assert snapshot["cpu"]["max_clock_mhz"] == audit["cpu"]["max_clock_mhz_reported"]
    assert snapshot["cpu"]["l2_cache_bytes"] == audit["cpu"]["l2_cache_bytes_reported"]
    assert snapshot["cpu"]["l3_cache_bytes"] == audit["cpu"]["l3_cache_bytes_reported"]
    assert snapshot["memory"]["total_bytes"] == audit["memory"]["total_bytes"]
    assert (
        snapshot["memory"]["total_bytes"]
        == audit["computer_system"]["total_physical_memory_bytes"]
    )

    gpu = _rtx_5050_gpu(snapshot)
    audit_gpu = audit["nvidia"]["gpus"][0]
    assert gpu["index"] == audit_gpu["index"]
    assert gpu["name"] == audit_gpu["name"]
    assert gpu["memory_total_bytes"] == audit_gpu["memory_total_mib"] * _MIB
    assert gpu["driver_version"] == audit_gpu["driver_version"]
    assert gpu["compute_capability"] == audit_gpu["compute_capability"]
    assert gpu["cuda_umd_version"] == audit["nvidia"]["cuda_umd_version"]


def test_warnings_are_strings(hardware_snapshot: dict[str, Any]) -> None:
    # nvidia-smi succeeds on the target machine, so a normal capture has no warnings.
    # If the environment degrades (e.g. nvidia-smi missing), warnings explain it.
    warnings = hardware_snapshot["warnings"]
    assert isinstance(warnings, list)
    assert all(isinstance(warning, str) and warning.strip() for warning in warnings)
    if not hardware_snapshot["gpus"]:
        assert warnings, "empty GPUs must be accompanied by an explanatory warning"
