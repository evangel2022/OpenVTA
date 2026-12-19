# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Lightweight checks for the lead-owned planning-only runtime config.

``configs/runtime/rtx5050-8gb.json`` is a P1 hypothesis record: P0 must not
apply it automatically. These tests pin that boundary and sanity-check the
proposed control-plane values (legal offload policy, positive reserves,
queue depth >= 1).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from models import OFFLOAD_POLICIES

_MIB = 1024 * 1024
_LEGAL_OFFLOAD_POLICIES = {
    "disabled",
    "model_cpu_offload",
    "sequential_cpu_offload",
    "group_offload",
}
_EXPECTED_RESERVE_KEYS = {"device_reserve_bytes", "host_reserve_bytes"}


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@pytest.fixture(scope="module")
def runtime_config(runtime_config_path: Path) -> dict[str, Any]:
    if not runtime_config_path.is_file():
        pytest.fail(f"runtime config not found: {runtime_config_path}", pytrace=False)
    try:
        config = json.loads(runtime_config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        pytest.fail(f"runtime config is not valid JSON ({exc}): {runtime_config_path}", pytrace=False)
    if not isinstance(config, dict):
        pytest.fail(f"runtime config must be a JSON object: {runtime_config_path}", pytrace=False)
    return config


def test_runtime_config_is_planning_only_not_applied_in_p0(
    runtime_config: dict[str, Any],
) -> None:
    assert runtime_config["schema_version"] == 1
    assert runtime_config["status"] == "planning_only_not_applied_in_p0"

    notes = runtime_config["notes"]
    assert isinstance(notes, list) and notes
    assert all(isinstance(note, str) and note.strip() for note in notes)
    # The config itself states that P0 does not load/apply it automatically.
    assert any(
        "p0" in note.lower() and "not load" in note.lower() and "automatically" in note.lower()
        for note in notes
    ), "runtime config notes must explicitly state that P0 does not apply it automatically"


def test_p0_python_layer_does_not_read_or_apply_the_runtime_config(
    repo_root: Path, runtime_config_path: Path
) -> None:
    """No P0 Python module references the planning-only runtime config."""

    python_root = repo_root / "python"
    assert python_root.is_dir()
    needles = (runtime_config_path.name, "configs/runtime", "configs\\runtime")
    offenders: list[str] = []
    for source in sorted(python_root.rglob("*.py")):
        text = source.read_text(encoding="utf-8")
        if any(needle in text for needle in needles):
            offenders.append(str(source))
    assert offenders == [], f"P0 Python code must not apply the runtime config: {offenders}"


def test_proposed_offload_policy_is_one_of_the_four_legal_policies(
    runtime_config: dict[str, Any],
) -> None:
    control_plane = runtime_config["proposed_control_plane"]
    assert isinstance(control_plane, dict)
    policy = control_plane["offload_policy"]
    assert isinstance(policy, str)
    assert policy in _LEGAL_OFFLOAD_POLICIES
    assert policy in OFFLOAD_POLICIES
    assert control_plane["device"] == "cuda:0"


def test_proposed_reserves_are_positive_integers(runtime_config: dict[str, Any]) -> None:
    control_plane = runtime_config["proposed_control_plane"]
    reserve_keys = {
        key for key in control_plane if isinstance(key, str) and key.endswith("_reserve_bytes")
    }
    assert _EXPECTED_RESERVE_KEYS <= reserve_keys
    for key in sorted(reserve_keys):
        assert _is_positive_int(control_plane[key]), f"{key} must be a positive integer"

    target = runtime_config["target"]
    assert control_plane["device_reserve_bytes"] < target["reported_total_vram_mib"] * _MIB
    assert control_plane["host_reserve_bytes"] < target["host_memory_bytes"]


def test_proposed_max_queue_depth_is_at_least_one(runtime_config: dict[str, Any]) -> None:
    control_plane = runtime_config["proposed_control_plane"]
    depth = control_plane["max_queue_depth"]
    assert _is_positive_int(depth)
    assert depth >= 1


def test_runtime_target_matches_hardware_audit(
    runtime_config: dict[str, Any], repo_root: Path
) -> None:
    audit_path = repo_root / "docs" / "evidence" / "system-audit.json"
    if not audit_path.is_file():
        pytest.fail(f"system audit evidence is missing: {audit_path}", pytrace=False)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    target = runtime_config["target"]
    audit_gpu = audit["nvidia"]["gpus"][0]

    assert target["gpu"] == audit_gpu["name"] == "NVIDIA GeForce RTX 5050"
    assert target["compute_capability"] == audit_gpu["compute_capability"] == "12.0"
    assert target["reported_total_vram_mib"] == audit_gpu["memory_total_mib"] == 8151
    assert target["host_memory_bytes"] == audit["memory"]["total_bytes"] == 34_138_931_200
    assert target["logical_cores"] == audit["cpu"]["logical_cores"] == 20
    assert "i5-14600KF" in target["cpu"]
