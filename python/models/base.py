# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Python mirror of the OpenVTA model adapter contract.

This module corresponds to ``crates/openvta-core/src/model.rs`` and
``docs/architecture.md`` §3.4. P0 defines the contract only: there is no real
model adapter, no weight loading, no download and no inference here.

Validation style
----------------
* :meth:`GenerationRequest.validate_common` mirrors the Rust
  ``GenerationRequest::validate_common()``: it raises :class:`ModelError` when a
  common invariant is violated and returns ``None`` on success.
* Model-specific limits (resolution multiples, frame counts, steps, ...) are
  left to each concrete adapter's ``validate_request``.

The public names are re-exported from :mod:`models`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

__all__ = [
    "ModelFamily",
    "Precision",
    "ModelError",
    "ModelDescriptor",
    "GenerationRequest",
    "GenerationOutput",
    "ExecutionContext",
    "ModelAdapter",
    "OFFLOAD_DISABLED",
    "OFFLOAD_MODEL_CPU",
    "OFFLOAD_SEQUENTIAL_CPU",
    "OFFLOAD_GROUP",
    "OFFLOAD_POLICIES",
]


class ModelFamily(str, Enum):
    """Model family, matching the Rust ``ModelFamily`` enum."""

    COGVIDEOX = "cogvideox"
    LTX_VIDEO = "ltx_video"
    OTHER = "other"


class Precision(str, Enum):
    """Weight/activation precision, matching the Rust ``Precision`` enum.

    Note: model *config files* use ``"fp16"`` for :attr:`F16`; see
    :mod:`models.catalog` for the config mapping.
    """

    F32 = "f32"
    F16 = "f16"
    BF16 = "bf16"


class ModelError(ValueError):
    """Raised when a model contract is violated or an adapter operation fails.

    Mirrors the Rust ``ModelError``. Subclasses :class:`ValueError` so invalid
    requests can also be caught as a generic validation error.
    """


# Canonical string spellings of the four P0 offload policies. They mirror the
# Rust ``OffloadPolicy`` variants: Disabled, ModelCpuOffload,
# SequentialCpuOffload and GroupOffload. Python keeps ``offload_policy`` as a
# plain string (as required by the Python contract) but exposes these names so
# callers and config checks do not have to guess the spelling.
OFFLOAD_DISABLED = "disabled"
OFFLOAD_MODEL_CPU = "model_cpu_offload"
OFFLOAD_SEQUENTIAL_CPU = "sequential_cpu_offload"
OFFLOAD_GROUP = "group_offload"
OFFLOAD_POLICIES: tuple[str, ...] = (
    OFFLOAD_DISABLED,
    OFFLOAD_MODEL_CPU,
    OFFLOAD_SEQUENTIAL_CPU,
    OFFLOAD_GROUP,
)


def _require_non_empty_str(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise ModelError(f"{what} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ModelError(f"{what} must be a non-empty string")
    return value


def _coerce_family(value: ModelFamily | str) -> ModelFamily:
    if isinstance(value, ModelFamily):
        return value
    if isinstance(value, str):
        try:
            return ModelFamily(value)
        except ValueError:
            pass
    allowed = ", ".join(repr(member.value) for member in ModelFamily)
    raise ModelError(f"unknown model family {value!r}; expected one of: {allowed}")


def _coerce_precision(value: Precision | str) -> Precision:
    if isinstance(value, Precision):
        return value
    if isinstance(value, str):
        try:
            return Precision(value)
        except ValueError:
            pass
    allowed = ", ".join(repr(member.value) for member in Precision)
    raise ModelError(f"unknown precision {value!r}; expected one of: {allowed}")


@dataclass(frozen=True)
class ModelDescriptor:
    """Identity of a model adapter, mirroring the Rust ``ModelDescriptor``."""

    id: str
    family: ModelFamily
    upstream_repo: str
    upstream_revision: str
    precision: Precision

    def __post_init__(self) -> None:
        object.__setattr__(self, "family", _coerce_family(self.family))
        object.__setattr__(self, "precision", _coerce_precision(self.precision))
        _require_non_empty_str(self.id, "ModelDescriptor.id")
        _require_non_empty_str(self.upstream_repo, "ModelDescriptor.upstream_repo")
        _require_non_empty_str(self.upstream_revision, "ModelDescriptor.upstream_revision")


@dataclass
class GenerationRequest:
    """A video generation request, mirroring the Rust ``GenerationRequest``."""

    prompt: str
    width: int
    height: int
    frame_count: int
    inference_steps: int
    seed: int | None = None

    def validate_common(self) -> None:
        """Validate the common invariants shared by all model adapters.

        Rules (mirroring the Rust ``GenerationRequest`` field types and
        ``validate_common``):

        * ``prompt`` is a string that is non-empty after trimming whitespace;
        * ``width``, ``height``, ``frame_count`` and ``inference_steps`` are
          integers in ``1..=u32::MAX`` (Rust fields are ``u32``);
        * ``seed`` is ``None`` or an integer in ``0..=u64::MAX`` (Rust field is
          ``Option<u64>``).

        Only these common invariants are checked here. Model-specific limits
        (resolution multiples, frame counts, steps) and how a seed is used
        belong to the concrete adapter's ``validate_request``. The explicit
        integer range checks are the Python counterpart of Rust's static
        ``u32``/``u64`` field types. Raises :class:`ModelError` on the first
        violation.
        """

        if not isinstance(self.prompt, str):
            raise ModelError(f"prompt must be a string, got {type(self.prompt).__name__}")
        if not self.prompt.strip():
            raise ModelError("prompt must not be empty or whitespace-only")
        for name in ("width", "height", "frame_count", "inference_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ModelError(
                    f"{name} must be an integer, got {type(value).__name__}: {value!r}"
                )
            if value <= 0:
                raise ModelError(f"{name} must be > 0, got {value}")
            if value > 0xFFFF_FFFF:
                raise ModelError(f"{name} must fit in u32 (<= 4294967295), got {value}")
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int):
                raise ModelError(
                    f"seed must be an integer or None, got {type(self.seed).__name__}: {self.seed!r}"
                )
            if self.seed < 0 or self.seed > 0xFFFF_FFFF_FFFF_FFFF:
                raise ModelError(
                    f"seed must fit in u64 (0..=18446744073709551615), got {self.seed}"
                )


@dataclass
class GenerationOutput:
    """Result of one generation call, mirroring the Rust ``GenerationOutput``."""

    width: int
    height: int
    frame_count: int
    artifact: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Never share the caller's mutable mapping between instances.
        if isinstance(self.metadata, Mapping):
            self.metadata = dict(self.metadata)


@dataclass(frozen=True)
class ExecutionContext:
    """Execution target and offload policy for prepare/generate.

    Mirrors the Rust ``ExecutionContext``. ``device`` is a plain string such as
    ``"cpu"`` or ``"cuda:0"``; ``offload_policy`` is one of the canonical
    :data:`OFFLOAD_POLICIES` spellings (kept as a string by contract).
    """

    device: str = "cpu"
    offload_policy: str = OFFLOAD_DISABLED

    def __post_init__(self) -> None:
        _require_non_empty_str(self.device, "ExecutionContext.device")
        _require_non_empty_str(self.offload_policy, "ExecutionContext.offload_policy")


class ModelAdapter(ABC):
    """Abstract model adapter contract, matching the Rust ``ModelAdapter`` trait.

    Subclasses must implement :attr:`descriptor` (an abstract property),
    :meth:`validate_request`, :meth:`prepare` and :meth:`generate`.
    :meth:`release` has a default no-op implementation, like the Rust trait.
    P0 ships no real adapter: these are contracts for P1.
    """

    @property
    @abstractmethod
    def descriptor(self) -> ModelDescriptor:
        """Return the immutable descriptor of this adapter."""

    @abstractmethod
    def validate_request(self, request: GenerationRequest) -> None:
        """Validate ``request``; raise :class:`ModelError` when invalid."""

    @abstractmethod
    def prepare(self, context: ExecutionContext) -> None:
        """Prepare the adapter for ``context``; raise :class:`ModelError` on failure."""

    @abstractmethod
    def generate(
        self, request: GenerationRequest, context: ExecutionContext
    ) -> GenerationOutput:
        """Generate one output for ``request`` under ``context``."""

    def release(self) -> None:
        """Release adapter resources. Default implementation is a no-op."""

        return None
