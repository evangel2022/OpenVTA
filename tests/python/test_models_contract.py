# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Tests for the Python model adapter contract (python/models/base.py)."""

from __future__ import annotations

import dataclasses

import pytest

from models import (
    OFFLOAD_DISABLED,
    OFFLOAD_GROUP,
    OFFLOAD_MODEL_CPU,
    OFFLOAD_POLICIES,
    OFFLOAD_SEQUENTIAL_CPU,
    ExecutionContext,
    GenerationOutput,
    GenerationRequest,
    ModelAdapter,
    ModelDescriptor,
    ModelError,
    ModelFamily,
    Precision,
)

_REVISION = "1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01"


def make_descriptor(**overrides: object) -> ModelDescriptor:
    data: dict[str, object] = {
        "id": "fake-cogvideox",
        "family": ModelFamily.COGVIDEOX,
        "upstream_repo": "example/cogvideox-2b",
        "upstream_revision": _REVISION,
        "precision": Precision.F16,
    }
    data.update(overrides)
    return ModelDescriptor(**data)  # type: ignore[arg-type]


def make_request(**overrides: object) -> GenerationRequest:
    data: dict[str, object] = {
        "prompt": "a red fox running through fresh snow",
        "width": 720,
        "height": 480,
        "frame_count": 49,
        "inference_steps": 50,
    }
    data.update(overrides)
    return GenerationRequest(**data)  # type: ignore[arg-type]


class FakeAdapter(ModelAdapter):
    """Deterministic in-memory adapter used only to exercise the contract."""

    def __init__(self, descriptor: ModelDescriptor) -> None:
        self._descriptor = descriptor
        self.calls: list[str] = []
        self.prepared_context: ExecutionContext | None = None
        self.generated_requests: list[GenerationRequest] = []
        self.release_count = 0

    @property
    def descriptor(self) -> ModelDescriptor:
        return self._descriptor

    def validate_request(self, request: GenerationRequest) -> None:
        request.validate_common()
        if request.width % 32 != 0 or request.height % 32 != 0:
            raise ModelError("fake adapter requires width and height to be multiples of 32")
        if request.frame_count > 49:
            raise ModelError("fake adapter supports at most 49 frames")

    def prepare(self, context: ExecutionContext) -> None:
        self.calls.append("prepare")
        self.prepared_context = context

    def generate(
        self, request: GenerationRequest, context: ExecutionContext
    ) -> GenerationOutput:
        self.calls.append("generate")
        self.generated_requests.append(request)
        return GenerationOutput(
            width=request.width,
            height=request.height,
            frame_count=request.frame_count,
            artifact=None,
            metadata={"adapter": self._descriptor.id, "device": context.device},
        )

    def release(self) -> None:
        self.calls.append("release")
        self.release_count += 1


class MinimalAdapter(ModelAdapter):
    """Implements only the abstract members; relies on the default release()."""

    @property
    def descriptor(self) -> ModelDescriptor:
        return make_descriptor()

    def validate_request(self, request: GenerationRequest) -> None:
        request.validate_common()

    def prepare(self, context: ExecutionContext) -> None:
        return None

    def generate(
        self, request: GenerationRequest, context: ExecutionContext
    ) -> GenerationOutput:
        return GenerationOutput(
            width=request.width, height=request.height, frame_count=request.frame_count
        )


# --------------------------------------------------------------------------- enums


def test_model_family_enum_values_and_str_behaviour() -> None:
    assert [member.value for member in ModelFamily] == ["cogvideox", "ltx_video", "other"]
    assert ModelFamily.COGVIDEOX == "cogvideox"
    assert ModelFamily.LTX_VIDEO == "ltx_video"
    assert ModelFamily.OTHER == "other"
    assert ModelFamily("cogvideox") is ModelFamily.COGVIDEOX


def test_precision_enum_values_and_str_behaviour() -> None:
    assert {member.value for member in Precision} == {"f32", "f16", "bf16"}
    assert Precision.F32 == "f32"
    assert Precision.F16 == "f16"
    assert Precision.BF16 == "bf16"
    assert Precision("bf16") is Precision.BF16


def test_model_error_is_an_exception_and_value_error() -> None:
    assert issubclass(ModelError, Exception)
    assert issubclass(ModelError, ValueError)
    with pytest.raises(ModelError):
        raise ModelError("boom")


# ------------------------------------------------------------------------ descriptor


def test_descriptor_fields_and_coercion() -> None:
    descriptor = make_descriptor()
    assert descriptor.id == "fake-cogvideox"
    assert descriptor.family is ModelFamily.COGVIDEOX
    assert descriptor.upstream_repo == "example/cogvideox-2b"
    assert descriptor.upstream_revision == _REVISION
    assert descriptor.precision is Precision.F16

    # Raw strings are coerced to the enums.
    coerced = ModelDescriptor(
        id="ltx",
        family="ltx_video",  # type: ignore[arg-type]
        upstream_repo="example/ltx",
        upstream_revision=_REVISION,
        precision="bf16",  # type: ignore[arg-type]
    )
    assert coerced.family is ModelFamily.LTX_VIDEO
    assert coerced.precision is Precision.BF16


def test_descriptor_is_frozen() -> None:
    descriptor = make_descriptor()
    assert dataclasses.is_dataclass(descriptor)
    assert descriptor.__dataclass_params__.frozen is True
    with pytest.raises(dataclasses.FrozenInstanceError):
        descriptor.id = "mutated"  # type: ignore[misc]


@pytest.mark.parametrize("bad_family", ["cogvideo", "CogVideoX", "", "other ", 3, None])
def test_descriptor_rejects_unknown_family(bad_family: object) -> None:
    with pytest.raises(ModelError, match="family"):
        make_descriptor(family=bad_family)


@pytest.mark.parametrize("bad_precision", ["fp16", "FP16", "int8", "", 16, None])
def test_descriptor_rejects_unknown_precision(bad_precision: object) -> None:
    with pytest.raises(ModelError, match="precision"):
        make_descriptor(precision=bad_precision)


@pytest.mark.parametrize("field_name", ["id", "upstream_repo", "upstream_revision"])
@pytest.mark.parametrize("bad_value", ["", "   ", "\t\n", 123, None])
def test_descriptor_rejects_blank_identity_fields(field_name: str, bad_value: object) -> None:
    with pytest.raises(ModelError, match=field_name):
        make_descriptor(**{field_name: bad_value})


def test_descriptor_accepts_other_family_and_revision_strings() -> None:
    descriptor = make_descriptor(
        family=ModelFamily.OTHER, upstream_revision="v1.2.3-custom"
    )
    assert descriptor.family is ModelFamily.OTHER
    assert descriptor.upstream_revision == "v1.2.3-custom"


# ----------------------------------------------------------------- GenerationRequest


def test_validate_common_accepts_valid_requests() -> None:
    assert make_request().validate_common() is None
    assert make_request(seed=0).validate_common() is None
    assert make_request(seed=2**63 - 1).validate_common() is None
    assert make_request(seed=2**64 - 1).validate_common() is None
    assert make_request(width=2**32 - 1, seed=2**64 - 1).validate_common() is None
    # Whitespace around a non-blank prompt is allowed (it is trimmed for the check).
    assert make_request(prompt="  padded prompt  ").validate_common() is None
    # Minimal positive dimensions/steps pass the common invariants.
    assert make_request(
        prompt="x", width=1, height=1, frame_count=1, inference_steps=1
    ).validate_common() is None


@pytest.mark.parametrize("bad_prompt", ["", "   ", "\t\n\r ", None, 42, b"bytes"])
def test_validate_common_rejects_empty_or_non_string_prompt(bad_prompt: object) -> None:
    with pytest.raises(ModelError, match="prompt"):
        make_request(prompt=bad_prompt).validate_common()


@pytest.mark.parametrize("field_name", ["width", "height", "frame_count", "inference_steps"])
@pytest.mark.parametrize("bad_value", [0, -1, -100, True, False, 1.5, "8", None])
def test_validate_common_rejects_invalid_positive_integers(
    field_name: str, bad_value: object
) -> None:
    with pytest.raises(ModelError, match=field_name):
        make_request(**{field_name: bad_value}).validate_common()


def test_validate_common_does_not_apply_model_specific_limits() -> None:
    # Width/height need not be multiples of 32 and frame count need not be 8N+1:
    # those are per-adapter concerns, not common invariants.
    request = make_request(
        prompt="short", width=13, height=17, frame_count=2, inference_steps=1, seed=0
    )
    assert request.validate_common() is None


@pytest.mark.parametrize("field_name", ["width", "height", "frame_count", "inference_steps"])
def test_validate_common_enforces_rust_u32_upper_bound(field_name: str) -> None:
    with pytest.raises(ModelError, match=field_name):
        make_request(**{field_name: 2**32}).validate_common()


@pytest.mark.parametrize("bad_seed", [-1, 2**64, 1.5, "7", True, False])
def test_validate_common_enforces_optional_u64_seed(bad_seed: object) -> None:
    with pytest.raises(ModelError, match="seed"):
        make_request(seed=bad_seed).validate_common()


def test_validate_common_reports_first_violation_only_when_called_directly() -> None:
    request = GenerationRequest(
        prompt="   ", width=0, height=0, frame_count=0, inference_steps=0
    )
    with pytest.raises(ModelError) as excinfo:
        request.validate_common()
    assert "prompt" in str(excinfo.value)


def test_request_defaults_seed_to_none() -> None:
    request = make_request()
    assert request.seed is None
    assert request.width == 720
    assert request.height == 480
    assert request.frame_count == 49
    assert request.inference_steps == 50


# ------------------------------------------------------------------ GenerationOutput


def test_generation_output_defaults_and_metadata_isolation() -> None:
    first = GenerationOutput(width=64, height=64, frame_count=9)
    second = GenerationOutput(width=64, height=64, frame_count=9)
    assert first.artifact is None
    assert first.metadata == {}
    first.metadata["key"] = "value"
    assert second.metadata == {}
    assert first.metadata is not second.metadata


def test_generation_output_copies_caller_metadata() -> None:
    supplied = {"key": "value"}
    output = GenerationOutput(width=64, height=64, frame_count=9, artifact="out.mp4", metadata=supplied)
    supplied["key"] = "mutated"
    assert output.metadata == {"key": "value"}
    assert output.artifact == "out.mp4"


# ------------------------------------------------------------------ ExecutionContext


def test_offload_policy_constants() -> None:
    assert OFFLOAD_POLICIES == (
        "disabled",
        "model_cpu_offload",
        "sequential_cpu_offload",
        "group_offload",
    )
    assert OFFLOAD_DISABLED == "disabled"
    assert OFFLOAD_MODEL_CPU == "model_cpu_offload"
    assert OFFLOAD_SEQUENTIAL_CPU == "sequential_cpu_offload"
    assert OFFLOAD_GROUP == "group_offload"
    assert len(set(OFFLOAD_POLICIES)) == 4


def test_execution_context_defaults_and_frozen() -> None:
    context = ExecutionContext()
    assert context.device == "cpu"
    assert context.offload_policy == "disabled"
    assert dataclasses.is_dataclass(context)
    with pytest.raises(dataclasses.FrozenInstanceError):
        context.device = "cuda:0"  # type: ignore[misc]


@pytest.mark.parametrize("policy", OFFLOAD_POLICIES)
def test_execution_context_accepts_all_documented_policies(policy: str) -> None:
    context = ExecutionContext(device="cuda:0", offload_policy=policy)
    assert context.device == "cuda:0"
    assert context.offload_policy == policy


@pytest.mark.parametrize(
    "kwargs",
    [
        {"device": ""},
        {"device": "   "},
        {"offload_policy": ""},
        {"offload_policy": "\t"},
        {"device": 0},
        {"offload_policy": None},
    ],
)
def test_execution_context_rejects_blank_or_non_string_fields(kwargs: dict[str, object]) -> None:
    with pytest.raises(ModelError):
        ExecutionContext(**kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------- ModelAdapter


def test_model_adapter_abc_cannot_be_instantiated() -> None:
    assert issubclass(ModelAdapter, object)
    with pytest.raises(TypeError):
        ModelAdapter()  # type: ignore[abstract]


def test_model_adapter_abstract_method_set() -> None:
    assert set(ModelAdapter.__abstractmethods__) == {
        "descriptor",
        "validate_request",
        "prepare",
        "generate",
    }
    assert "release" not in ModelAdapter.__abstractmethods__


def test_partial_subclass_missing_abstract_members_cannot_be_instantiated() -> None:
    class MissingGenerate(ModelAdapter):
        @property
        def descriptor(self) -> ModelDescriptor:
            return make_descriptor()

        def validate_request(self, request: GenerationRequest) -> None:
            request.validate_common()

        def prepare(self, context: ExecutionContext) -> None:
            return None

    with pytest.raises(TypeError):
        MissingGenerate()  # type: ignore[abstract]

    class MissingDescriptor(ModelAdapter):
        def validate_request(self, request: GenerationRequest) -> None:
            request.validate_common()

        def prepare(self, context: ExecutionContext) -> None:
            return None

        def generate(
            self, request: GenerationRequest, context: ExecutionContext
        ) -> GenerationOutput:
            return GenerationOutput(
                width=request.width, height=request.height, frame_count=request.frame_count
            )

    with pytest.raises(TypeError):
        MissingDescriptor()  # type: ignore[abstract]


def test_fake_adapter_prepare_generate_release_roundtrip() -> None:
    descriptor = make_descriptor()
    adapter = FakeAdapter(descriptor)
    context = ExecutionContext(device="cpu", offload_policy=OFFLOAD_DISABLED)
    request = GenerationRequest(
        prompt="a red fox running through fresh snow",
        width=64,
        height=64,
        frame_count=9,
        inference_steps=2,
        seed=7,
    )

    assert isinstance(adapter, ModelAdapter)
    assert adapter.descriptor is descriptor

    adapter.validate_request(request)
    adapter.prepare(context)
    output = adapter.generate(request, context)
    assert adapter.release() is None

    assert adapter.calls == ["prepare", "generate", "release"]
    assert adapter.release_count == 1
    assert adapter.prepared_context is context
    assert adapter.generated_requests == [request]
    assert isinstance(output, GenerationOutput)
    assert output.width == 64
    assert output.height == 64
    assert output.frame_count == 9
    assert output.artifact is None
    assert output.metadata == {"adapter": "fake-cogvideox", "device": "cpu"}


def test_fake_adapter_enforces_model_specific_limits() -> None:
    adapter = FakeAdapter(make_descriptor())
    with pytest.raises(ModelError, match="multiples of 32"):
        adapter.validate_request(make_request(width=720, height=480))  # 480 is fine; 720 % 32 != 0
    with pytest.raises(ModelError, match="at most 49 frames"):
        adapter.validate_request(make_request(width=64, height=64, frame_count=50))
    # Invalid common invariants still surface from the adapter via validate_common.
    with pytest.raises(ModelError, match="prompt"):
        adapter.validate_request(make_request(prompt="  ", width=64, height=64))
    adapter.validate_request(make_request(width=64, height=64, frame_count=49))


def test_default_release_is_a_noop() -> None:
    adapter = MinimalAdapter()
    assert adapter.descriptor.id == "fake-cogvideox"
    assert adapter.release() is None
    context = ExecutionContext()
    adapter.prepare(context)
    request = make_request(width=64, height=64, frame_count=9)
    output = adapter.generate(request, context)
    assert output.artifact is None
    assert output.metadata == {}
    assert output.width == 64
    assert output.height == 64
    assert output.frame_count == 9
