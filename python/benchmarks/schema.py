# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Benchmark record schema mirroring the Rust ``openvta-core`` benchmark types.

Field names, field order and validation rules follow ``docs/architecture.md``
§3.4 and the Rust ``BenchmarkRecord``. P0 defines structure and validation
only: it never produces real performance numbers, never runs a benchmark and
never marks an empty record as measured.

Canonical JSON field order::

    schema_version, name, kind, status, model_id, backend, device,
    started_at_unix_ms, duration_ms, warmup_iterations, measured_iterations,
    metrics, notes

Validation summary:

* ``schema_version`` must be the integer ``1``;
* ``name``, ``backend`` and ``device`` must be non-blank strings;
* ``kind`` must be one of ``end_to_end | generation | transfer | memory``;
* ``status`` must be one of ``completed | failed | skipped``;
* ``model_id`` is ``null`` or a string (any string is accepted, mirroring the
  Rust ``Option<String>``; it is not one of the required non-empty fields);
* ``started_at_unix_ms`` is an integer in the Rust ``u64`` range (0..=2^64-1);
  ``duration_ms`` is a finite number ``>= 0``;
* ``warmup_iterations`` and ``measured_iterations`` are integers in the Rust
  ``u32`` range (0..=2^32-1);
* ``status == "completed"`` requires ``measured_iterations >= 1``
  (``failed`` / ``skipped`` are allowed to have 0 measured iterations);
* ``metrics`` maps non-blank string keys to finite numbers (NaN and ±Inf are
  rejected; negative values are allowed because some derived metrics may be
  signed); serialisation emits metric keys sorted, matching the Rust
  ``BTreeMap`` writer, so both languages produce identical JSON for equal data;
* ``notes`` is a list of strings.

Errors are reported as :class:`BenchmarkValidationError` (a ``ValueError``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

__all__ = [
    "BENCHMARK_SCHEMA_VERSION",
    "BENCHMARK_FIELDS",
    "BenchmarkKind",
    "BenchmarkStatus",
    "BenchmarkValidationError",
    "BenchmarkRecord",
]

BENCHMARK_SCHEMA_VERSION = 1

# Numeric limits mirror the Rust field types: u64 timestamps and u32 counters.
_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1

# Canonical field order, identical to the Rust BenchmarkRecord JSON serialisation.
BENCHMARK_FIELDS: tuple[str, ...] = (
    "schema_version",
    "name",
    "kind",
    "status",
    "model_id",
    "backend",
    "device",
    "started_at_unix_ms",
    "duration_ms",
    "warmup_iterations",
    "measured_iterations",
    "metrics",
    "notes",
)


class BenchmarkKind(str, Enum):
    """Benchmark category, matching the Rust ``BenchmarkKind`` enum."""

    END_TO_END = "end_to_end"
    GENERATION = "generation"
    TRANSFER = "transfer"
    MEMORY = "memory"


class BenchmarkStatus(str, Enum):
    """Benchmark outcome, matching the Rust ``BenchmarkStatus`` enum."""

    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class BenchmarkValidationError(ValueError):
    """Raised when a benchmark record or its JSON violates the P0 schema."""


def _coerce_enum(enum_type: type[Enum], value: Any, field_name: str) -> Any:
    if isinstance(value, enum_type):
        return value
    if isinstance(value, str):
        try:
            return enum_type(value)
        except ValueError:
            pass
    allowed = ", ".join(repr(member.value) for member in enum_type)  # type: ignore[attr-defined]
    raise BenchmarkValidationError(
        f"field {field_name!r} has invalid value {value!r}; expected one of: {allowed}"
    )


def _enum_value(value: Any, enum_type: type[Enum]) -> Any:
    """Best-effort string value for diagnostics (never raises)."""

    if isinstance(value, enum_type):
        return value.value  # type: ignore[attr-defined]
    return value


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _as_finite_float(value: Any) -> float | None:
    """Return ``float(value)`` when it is a finite real number, else ``None``."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        result = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _reject_json_constant(token: str) -> Any:
    raise BenchmarkValidationError(
        f"non-finite JSON number {token!r} is not allowed (NaN/Infinity are rejected)"
    )


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise BenchmarkValidationError(f"duplicate JSON key {key!r} is not allowed")
        result[key] = value
    return result


@dataclass
class BenchmarkRecord:
    """A benchmark record with the same fields as the Rust ``BenchmarkRecord``.

    Construct directly with keyword arguments or via :meth:`from_dict` /
    :meth:`from_json`. ``kind`` and ``status`` are coerced to their enums on
    construction; an unknown value raises :class:`BenchmarkValidationError`.
    Other field rules are checked by :meth:`validate` (and by ``to_dict`` /
    ``to_json`` / ``from_dict`` / ``from_json``, which all validate).
    """

    schema_version: int
    name: str
    kind: BenchmarkKind
    status: BenchmarkStatus
    model_id: str | None
    backend: str
    device: str
    started_at_unix_ms: int
    duration_ms: float
    warmup_iterations: int
    measured_iterations: int
    metrics: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.kind = _coerce_enum(BenchmarkKind, self.kind, "kind")
        self.status = _coerce_enum(BenchmarkStatus, self.status, "status")
        # Do not alias caller-owned containers.
        if isinstance(self.metrics, Mapping):
            self.metrics = dict(self.metrics)
        if isinstance(self.notes, (list, tuple)):
            self.notes = list(self.notes)

    def validate(self) -> None:
        """Validate the record against the P0 schema.

        Returns ``None`` when valid; otherwise raises
        :class:`BenchmarkValidationError` listing every problem found.
        """

        errors: list[str] = []

        if not _is_int(self.schema_version) or self.schema_version != BENCHMARK_SCHEMA_VERSION:
            errors.append(
                f"schema_version must be the integer {BENCHMARK_SCHEMA_VERSION}, "
                f"got {self.schema_version!r}"
            )

        for field_name in ("name", "backend", "device"):
            value = getattr(self, field_name)
            if not isinstance(value, str):
                errors.append(
                    f"{field_name} must be a non-empty string, got {type(value).__name__}"
                )
            elif not value.strip():
                errors.append(f"{field_name} must be a non-empty string, got {value!r}")

        if not isinstance(self.kind, BenchmarkKind):
            kind_value = _enum_value(self.kind, BenchmarkKind)
            allowed = ", ".join(repr(member.value) for member in BenchmarkKind)
            errors.append(f"kind has invalid value {kind_value!r}; expected one of: {allowed}")

        if not isinstance(self.status, BenchmarkStatus):
            status_value = _enum_value(self.status, BenchmarkStatus)
            allowed = ", ".join(repr(member.value) for member in BenchmarkStatus)
            errors.append(
                f"status has invalid value {status_value!r}; expected one of: {allowed}"
            )

        # Like the Rust `Option<String>`, model_id is not a required non-empty
        # field: any string (including "") is accepted; only the type is checked.
        if self.model_id is not None and not isinstance(self.model_id, str):
            errors.append(
                f"model_id must be null or a string, got {type(self.model_id).__name__}"
            )

        if (
            not _is_int(self.started_at_unix_ms)
            or self.started_at_unix_ms < 0
            or self.started_at_unix_ms > _U64_MAX
        ):
            errors.append(
                "started_at_unix_ms must be an integer in the u64 range "
                f"(0..={_U64_MAX}), got {self.started_at_unix_ms!r}"
            )

        duration = _as_finite_float(self.duration_ms)
        if duration is None:
            errors.append(
                f"duration_ms must be a finite number, got {self.duration_ms!r}"
            )
        elif duration < 0:
            errors.append(f"duration_ms must be non-negative, got {self.duration_ms!r}")

        if (
            not _is_int(self.warmup_iterations)
            or self.warmup_iterations < 0
            or self.warmup_iterations > _U32_MAX
        ):
            errors.append(
                "warmup_iterations must be an integer in the u32 range "
                f"(0..={_U32_MAX}), got {self.warmup_iterations!r}"
            )
        if (
            not _is_int(self.measured_iterations)
            or self.measured_iterations < 0
            or self.measured_iterations > _U32_MAX
        ):
            errors.append(
                "measured_iterations must be an integer in the u32 range "
                f"(0..={_U32_MAX}), got {self.measured_iterations!r}"
            )

        if (
            self.status is BenchmarkStatus.COMPLETED
            and _is_int(self.measured_iterations)
            and self.measured_iterations < 1
        ):
            errors.append(
                "status 'completed' requires measured_iterations >= 1 "
                f"(got {self.measured_iterations!r}); use 'skipped' or 'failed' for unmeasured runs"
            )

        if not isinstance(self.metrics, Mapping):
            errors.append(
                f"metrics must be a mapping of string keys to finite numbers, "
                f"got {type(self.metrics).__name__}"
            )
        else:
            for key, value in self.metrics.items():
                if not isinstance(key, str) or not key.strip():
                    errors.append(f"metrics keys must be non-empty strings, got {key!r}")
                    continue
                if _as_finite_float(value) is None:
                    errors.append(
                        f"metrics[{key!r}] must be a finite number, got {value!r}"
                    )

        if not isinstance(self.notes, (list, tuple)):
            errors.append(
                f"notes must be a list of strings, got {type(self.notes).__name__}"
            )
        else:
            for index, note in enumerate(self.notes):
                if not isinstance(note, str):
                    errors.append(
                        f"notes[{index}] must be a string, got {type(note).__name__}"
                    )

        if errors:
            raise BenchmarkValidationError("; ".join(errors))

    def to_dict(self) -> dict[str, Any]:
        """Validate and return a JSON-ready mapping in canonical field order."""

        self.validate()
        kind = self.kind.value if isinstance(self.kind, BenchmarkKind) else BenchmarkKind(self.kind).value
        status = (
            self.status.value
            if isinstance(self.status, BenchmarkStatus)
            else BenchmarkStatus(self.status).value
        )
        return {
            "schema_version": int(self.schema_version),
            "name": self.name,
            "kind": kind,
            "status": status,
            "model_id": self.model_id,
            "backend": self.backend,
            "device": self.device,
            "started_at_unix_ms": int(self.started_at_unix_ms),
            "duration_ms": float(self.duration_ms),
            "warmup_iterations": int(self.warmup_iterations),
            "measured_iterations": int(self.measured_iterations),
            # Sorted keys mirror the Rust BTreeMap writer, making the compact
            # JSON byte-for-byte identical across the two languages.
            "metrics": {
                key: float(self.metrics[key]) for key in sorted(self.metrics)
            },
            "notes": list(self.notes),
        }

    def to_json(self, *, indent: int | None = None) -> str:
        """Validate and serialise to JSON (``allow_nan=False``; compact by default)."""

        payload = self.to_dict()
        if indent is None:
            return json.dumps(
                payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
        return json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=indent)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BenchmarkRecord":
        """Build and validate a record from a mapping (e.g. ``json.loads`` output).

        All 13 schema fields are required; unknown fields, missing fields and
        invalid values raise :class:`BenchmarkValidationError`.
        """

        if not isinstance(data, Mapping):
            raise BenchmarkValidationError(
                f"benchmark record must be a mapping/JSON object, got {type(data).__name__}"
            )

        missing = [name for name in BENCHMARK_FIELDS if name not in data]
        if missing:
            raise BenchmarkValidationError(
                "missing required field(s): " + ", ".join(repr(name) for name in missing)
            )
        unknown = [key for key in data if key not in BENCHMARK_FIELDS]
        if unknown:
            raise BenchmarkValidationError(
                "unknown field(s): " + ", ".join(repr(key) for key in unknown)
            )

        record = cls(
            schema_version=data["schema_version"],
            name=data["name"],
            kind=data["kind"],
            status=data["status"],
            model_id=data["model_id"],
            backend=data["backend"],
            device=data["device"],
            started_at_unix_ms=data["started_at_unix_ms"],
            duration_ms=data["duration_ms"],
            warmup_iterations=data["warmup_iterations"],
            measured_iterations=data["measured_iterations"],
            metrics=data["metrics"],
            notes=data["notes"],
        )
        record.validate()
        return record

    @classmethod
    def from_json(cls, text: str | bytes | bytearray) -> "BenchmarkRecord":
        """Parse and validate a benchmark record from JSON text.

        NaN/Infinity literals, duplicate object keys, non-object top levels and
        all schema violations raise :class:`BenchmarkValidationError`.
        """

        if not isinstance(text, (str, bytes, bytearray)):
            raise BenchmarkValidationError(
                f"benchmark JSON must be str or bytes, got {type(text).__name__}"
            )
        try:
            data = json.loads(
                text,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_no_duplicate_keys,
            )
        except BenchmarkValidationError:
            raise
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise BenchmarkValidationError(f"invalid benchmark JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise BenchmarkValidationError(
                f"benchmark JSON must be an object, got {type(data).__name__}"
            )
        return cls.from_dict(data)
