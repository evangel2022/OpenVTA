# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Loader and validator for the P0 model descriptor configs.

Reads ``configs/models/*.json`` (or an explicitly supplied directory), validates
the declared P0 model specifications and returns typed :class:`ModelSpec`
objects. This module only reads local JSON files: it never downloads weights,
never contacts the network and never imports a model runtime.

The two P0 model families, ``cogvideox`` and ``ltx_video``, must each have
exactly one config. Additional informational fields in a config file (for
example ``upstream_files_of_interest`` or ``sources``) are tolerated and
ignored by the typed view; the JSON files remain the source of truth.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .base import ModelDescriptor, ModelFamily, Precision

__all__ = [
    "DEFAULT_MODEL_CONFIG_DIR",
    "ModelCatalogError",
    "ModelSpec",
    "load_model_spec",
    "load_model_specs",
]

# python/models/catalog.py -> python/models -> python -> repository root.
DEFAULT_MODEL_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "models"

P0_FAMILIES: tuple[ModelFamily, ...] = (ModelFamily.COGVIDEOX, ModelFamily.LTX_VIDEO)

# Config files spell FP16 as "fp16"; the Precision enum (mirroring Rust) uses "f16".
_PRECISION_FROM_CONFIG: dict[str, Precision] = {
    "fp16": Precision.F16,
    "bf16": Precision.BF16,
    "f32": Precision.F32,
}
_PRECISION_TO_CONFIG: dict[Precision, str] = {value: key for key, value in _PRECISION_FROM_CONFIG.items()}

# Revisions that would float with upstream changes are not pinned and are rejected.
_FLOATING_REVISIONS = frozenset(
    {
        "main",
        "master",
        "head",
        "latest",
        "dev",
        "develop",
        "default",
        "trunk",
        "nightly",
        "current",
        "edge",
    }
)


class ModelCatalogError(ValueError):
    """Raised when model configs are missing, unreadable or invalid."""


@dataclass(frozen=True)
class ModelSpec:
    """Typed view of one P0 model descriptor config (no weights, no execution)."""

    schema_version: int
    id: str
    family: ModelFamily
    display_name: str
    upstream_repo: str
    upstream_revision: str
    precision: Precision
    license: str
    license_url: str
    p0_status: str
    execution_implemented: bool
    official_status: str
    constraints: dict[str, Any]
    notes: tuple[str, ...]
    source_path: Path | None = field(default=None, compare=False, repr=False)

    def to_descriptor(self) -> ModelDescriptor:
        """Build the contract :class:`ModelDescriptor` for this spec."""

        return ModelDescriptor(
            id=self.id,
            family=self.family,
            upstream_repo=self.upstream_repo,
            upstream_revision=self.upstream_revision,
            precision=self.precision,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready mapping mirroring the config field spelling."""

        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "family": self.family.value,
            "display_name": self.display_name,
            "upstream_repo": self.upstream_repo,
            "upstream_revision": self.upstream_revision,
            "precision": _PRECISION_TO_CONFIG[self.precision],
            "license": self.license,
            "license_url": self.license_url,
            "p0_status": self.p0_status,
            "execution_implemented": self.execution_implemented,
            "official_status": self.official_status,
            "constraints": copy.deepcopy(self.constraints),
            "notes": list(self.notes),
        }


def _require_field(data: dict[str, Any], key: str, path: Path) -> Any:
    if key not in data:
        raise ModelCatalogError(f"{path}: missing required field {key!r}")
    return data[key]


def _require_str(data: dict[str, Any], key: str, path: Path) -> str:
    value = _require_field(data, key, path)
    if not isinstance(value, str):
        raise ModelCatalogError(
            f"{path}: field {key!r} must be a string, got {type(value).__name__}"
        )
    if not value.strip():
        raise ModelCatalogError(f"{path}: field {key!r} must be a non-empty string")
    return value


def _validate_model_config(raw: Any, path: Path) -> ModelSpec:
    if not isinstance(raw, dict):
        raise ModelCatalogError(
            f"{path}: model config must be a JSON object, got {type(raw).__name__}"
        )

    schema_version = _require_field(raw, "schema_version", path)
    if isinstance(schema_version, bool) or not isinstance(schema_version, int) or schema_version != 1:
        raise ModelCatalogError(
            f"{path}: field 'schema_version' must be the integer 1, got {schema_version!r}"
        )

    model_id = _require_str(raw, "id", path)

    family_raw = _require_str(raw, "family", path)
    allowed_families = ", ".join(repr(family.value) for family in P0_FAMILIES)
    if family_raw not in {family.value for family in P0_FAMILIES}:
        raise ModelCatalogError(
            f"{path}: field 'family' must be one of {allowed_families}, got {family_raw!r}"
        )
    family = ModelFamily(family_raw)

    display_name = _require_str(raw, "display_name", path)
    upstream_repo = _require_str(raw, "upstream_repo", path)
    upstream_revision = _require_str(raw, "upstream_revision", path)
    if upstream_revision.strip().lower() in _FLOATING_REVISIONS:
        raise ModelCatalogError(
            f"{path}: field 'upstream_revision' must be pinned to an immutable revision, "
            f"not the floating ref {upstream_revision!r}"
        )

    precision_raw = _require_str(raw, "precision", path)
    if precision_raw not in _PRECISION_FROM_CONFIG:
        allowed_precisions = ", ".join(repr(key) for key in _PRECISION_FROM_CONFIG)
        raise ModelCatalogError(
            f"{path}: field 'precision' must be one of {allowed_precisions}, "
            f"got {precision_raw!r}"
        )
    precision = _PRECISION_FROM_CONFIG[precision_raw]

    license_name = _require_str(raw, "license", path)
    license_url = _require_str(raw, "license_url", path)
    if not license_url.lower().startswith(("http://", "https://")):
        raise ModelCatalogError(
            f"{path}: field 'license_url' must be an http(s) URL, got {license_url!r}"
        )

    p0_status = _require_str(raw, "p0_status", path)
    if p0_status != "descriptor_only":
        raise ModelCatalogError(
            f"{path}: field 'p0_status' must be 'descriptor_only' in P0, got {p0_status!r}"
        )

    execution_implemented = _require_field(raw, "execution_implemented", path)
    if not isinstance(execution_implemented, bool):
        raise ModelCatalogError(
            f"{path}: field 'execution_implemented' must be a boolean, "
            f"got {type(execution_implemented).__name__}"
        )
    if execution_implemented is not False:
        raise ModelCatalogError(
            f"{path}: field 'execution_implemented' must be false in P0 "
            "(model execution is not implemented)"
        )

    official_status = _require_str(raw, "official_status", path)

    constraints_raw = _require_field(raw, "constraints", path)
    if not isinstance(constraints_raw, dict):
        raise ModelCatalogError(
            f"{path}: field 'constraints' must be a JSON object, "
            f"got {type(constraints_raw).__name__}"
        )
    constraints = copy.deepcopy(constraints_raw)

    notes_raw = _require_field(raw, "notes", path)
    if not isinstance(notes_raw, list):
        raise ModelCatalogError(
            f"{path}: field 'notes' must be a list of strings, got {type(notes_raw).__name__}"
        )
    for index, note in enumerate(notes_raw):
        if not isinstance(note, str):
            raise ModelCatalogError(
                f"{path}: field 'notes[{index}]' must be a string, got {type(note).__name__}"
            )

    return ModelSpec(
        schema_version=schema_version,
        id=model_id,
        family=family,
        display_name=display_name,
        upstream_repo=upstream_repo,
        upstream_revision=upstream_revision,
        precision=precision,
        license=license_name,
        license_url=license_url,
        p0_status=p0_status,
        execution_implemented=execution_implemented,
        official_status=official_status,
        constraints=constraints,
        notes=tuple(notes_raw),
        source_path=path,
    )


def load_model_specs(config_dir: str | Path | None = None) -> list[ModelSpec]:
    """Load and validate the P0 model specs from ``configs/models/*.json``.

    ``config_dir`` defaults to the repository's ``configs/models`` directory,
    resolved relative to this source file (so the result does not depend on the
    current working directory). The returned list is ordered by P0 family:
    ``cogvideox`` first, then ``ltx_video``.

    Raises :class:`ModelCatalogError` with a path-qualified message when the
    directory is missing, contains no/!invalid configs, has duplicate ids or
    families, or lacks one of the two required P0 model families. Never
    downloads weights.
    """

    directory = (
        Path(config_dir).expanduser() if config_dir is not None else DEFAULT_MODEL_CONFIG_DIR
    )
    directory = directory.resolve()

    if not directory.exists():
        raise ModelCatalogError(
            f"model config directory not found: {directory} "
            "(expected configs/models/*.json)"
        )
    if not directory.is_dir():
        raise ModelCatalogError(f"model config path is not a directory: {directory}")

    config_paths = sorted(path for path in directory.glob("*.json") if path.is_file())
    if not config_paths:
        raise ModelCatalogError(
            f"no model config files (*.json) found in {directory}; "
            "expected one config for each P0 model family (cogvideox, ltx_video)"
        )

    specs: list[ModelSpec] = []
    for config_path in config_paths:
        try:
            text = config_path.read_text(encoding="utf-8-sig")
        except OSError as exc:
            raise ModelCatalogError(f"{config_path}: cannot read model config: {exc}") from exc
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ModelCatalogError(f"{config_path}: invalid JSON: {exc}") from exc
        specs.append(_validate_model_config(raw, config_path))

    seen_ids: dict[str, ModelSpec] = {}
    by_family: dict[ModelFamily, ModelSpec] = {}
    for spec in specs:
        if spec.id in seen_ids:
            previous = seen_ids[spec.id]
            raise ModelCatalogError(
                f"duplicate model id {spec.id!r} in {previous.source_path} and {spec.source_path}"
            )
        seen_ids[spec.id] = spec
        if spec.family in by_family:
            previous = by_family[spec.family]
            raise ModelCatalogError(
                f"multiple configs for P0 family {spec.family.value!r}: "
                f"{previous.source_path} and {spec.source_path}; expected exactly one"
            )
        by_family[spec.family] = spec

    missing = [family.value for family in P0_FAMILIES if family not in by_family]
    if missing:
        raise ModelCatalogError(
            f"{directory}: missing model config for P0 family/families: "
            f"{', '.join(repr(name) for name in missing)}; expected exactly one *.json "
            "for each of: cogvideox, ltx_video"
        )

    return [by_family[family] for family in P0_FAMILIES]


def load_model_spec(model_id: str, config_dir: str | Path | None = None) -> ModelSpec:
    """Return the one :class:`ModelSpec` whose id equals ``model_id``."""

    specs = load_model_specs(config_dir)
    for spec in specs:
        if spec.id == model_id:
            return spec
    available = ", ".join(repr(spec.id) for spec in specs)
    raise ModelCatalogError(f"model id {model_id!r} not found; loaded model ids: {available}")
