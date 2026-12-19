# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Tests for the benchmark record schema (python/benchmarks/schema.py)."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from benchmarks import (
    BENCHMARK_FIELDS,
    BENCHMARK_SCHEMA_VERSION,
    BenchmarkKind,
    BenchmarkRecord,
    BenchmarkStatus,
    BenchmarkValidationError,
)

_EXPECTED_FIELDS = [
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
]

# The sample from docs/architecture.md §3.4 / the Rust JSON contract. Field order
# and compact formatting are part of the contract checked below.
_SAMPLE_JSON = (
    '{"schema_version":1,"name":"example","kind":"end_to_end","status":"completed",'
    '"model_id":null,"backend":"torch","device":"cuda:0","started_at_unix_ms":0,'
    '"duration_ms":0.0,"warmup_iterations":0,"measured_iterations":1,'
    '"metrics":{"latency_ms.mean":1.0},"notes":[]}'
)


def record_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": 1,
        "name": "unit-test-generation",
        "kind": "generation",
        "status": "completed",
        "model_id": "cogvideox-2b",
        "backend": "torch",
        "device": "cuda:0",
        "started_at_unix_ms": 1_766_000_000_000,
        "duration_ms": 1234.5,
        "warmup_iterations": 1,
        "measured_iterations": 3,
        "metrics": {"latency_ms.mean": 411.5, "throughput.fps": 0.12},
        "notes": ["synthetic unit-test record; not a real benchmark result"],
    }
    data.update(overrides)
    return data


def make_record(**overrides: Any) -> BenchmarkRecord:
    return BenchmarkRecord(**record_data(**overrides))


def expect_invalid(**overrides: Any) -> None:
    """Construct + validate; either step may raise the validation error."""

    BenchmarkRecord(**record_data(**overrides)).validate()


# ---------------------------------------------------------------- structure/enums


def test_exports_and_constants() -> None:
    assert BENCHMARK_SCHEMA_VERSION == 1
    assert list(BENCHMARK_FIELDS) == _EXPECTED_FIELDS
    assert [member.value for member in BenchmarkKind] == [
        "end_to_end",
        "generation",
        "transfer",
        "memory",
    ]
    assert [member.value for member in BenchmarkStatus] == ["completed", "failed", "skipped"]
    assert BenchmarkKind.GENERATION == "generation"
    assert BenchmarkStatus.SKIPPED == "skipped"
    assert issubclass(BenchmarkValidationError, ValueError)


def test_dataclass_fields_follow_canonical_order() -> None:
    assert [field.name for field in dataclasses.fields(BenchmarkRecord)] == _EXPECTED_FIELDS


@pytest.mark.parametrize("kind", ["end_to_end", "generation", "transfer", "memory"])
def test_every_kind_is_accepted(kind: str) -> None:
    record = make_record(kind=kind)
    assert record.kind is BenchmarkKind(kind)
    assert record.to_dict()["kind"] == kind


@pytest.mark.parametrize(
    ("status", "measured"),
    [("completed", 1), ("failed", 0), ("skipped", 0), ("failed", 4), ("skipped", 2)],
)
def test_every_status_is_accepted_with_legal_measured_iterations(
    status: str, measured: int
) -> None:
    record = make_record(status=status, measured_iterations=measured)
    assert record.status is BenchmarkStatus(status)
    payload = record.to_dict()
    assert payload["status"] == status
    assert payload["measured_iterations"] == measured
    assert BenchmarkRecord.from_dict(payload) == record


def test_raw_strings_are_coerced_to_enums_and_validate_returns_none() -> None:
    record = make_record(kind="memory", status="skipped", measured_iterations=0)
    assert record.kind is BenchmarkKind.MEMORY
    assert record.status is BenchmarkStatus.SKIPPED
    assert record.validate() is None


# ------------------------------------------------------------------ serialisation


def test_to_dict_field_order_and_types() -> None:
    record = make_record(duration_ms=5)  # int input -> float output (Rust f64)
    payload = record.to_dict()
    assert list(payload) == _EXPECTED_FIELDS
    assert payload["schema_version"] == 1
    assert payload["name"] == "unit-test-generation"
    assert payload["kind"] == "generation"
    assert payload["status"] == "completed"
    assert payload["model_id"] == "cogvideox-2b"
    assert payload["backend"] == "torch"
    assert payload["device"] == "cuda:0"
    assert payload["started_at_unix_ms"] == 1_766_000_000_000
    assert payload["duration_ms"] == 5.0
    assert isinstance(payload["duration_ms"], float)
    assert payload["warmup_iterations"] == 1
    assert payload["measured_iterations"] == 3
    assert payload["metrics"] == {"latency_ms.mean": 411.5, "throughput.fps": 0.12}
    assert all(isinstance(value, float) for value in payload["metrics"].values())
    assert payload["notes"] == ["synthetic unit-test record; not a real benchmark result"]
    assert isinstance(payload["notes"], list)


def test_to_json_is_compact_and_in_canonical_field_order() -> None:
    record = make_record()
    payload = record.to_dict()
    text = record.to_json()
    assert text == json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    assert "\n" not in text
    assert list(json.loads(text)) == _EXPECTED_FIELDS
    # Key order is really in the text, not only in the parsed dict.
    positions = [text.index(f'"{name}"') for name in _EXPECTED_FIELDS]
    assert positions == sorted(positions)
    assert json.loads(record.to_json(indent=2)) == payload


def test_architecture_sample_json_roundtrips_exactly() -> None:
    record = BenchmarkRecord.from_json(_SAMPLE_JSON)
    assert record.schema_version == 1
    assert record.name == "example"
    assert record.kind is BenchmarkKind.END_TO_END
    assert record.status is BenchmarkStatus.COMPLETED
    assert record.model_id is None
    assert record.backend == "torch"
    assert record.device == "cuda:0"
    assert record.started_at_unix_ms == 0
    assert record.duration_ms == 0.0
    assert record.warmup_iterations == 0
    assert record.measured_iterations == 1
    assert record.metrics == {"latency_ms.mean": 1.0}
    assert record.notes == []
    assert record.to_json() == _SAMPLE_JSON
    assert record.to_dict() == json.loads(_SAMPLE_JSON)


def test_json_matches_rust_benchmark_serialization_example() -> None:
    """Cross-language example: the same record as Rust's benchmark test fixture.

    Python metrics are inserted unsorted on purpose; serialisation sorts keys
    like the Rust BTreeMap writer, so the compact JSON is byte-for-byte the
    string asserted by the Rust ``benchmark.rs`` unit test.
    """

    record = BenchmarkRecord(
        schema_version=1,
        name="example",
        kind="end_to_end",
        status="completed",
        model_id="example-model",
        backend="torch",
        device="cuda:0",
        started_at_unix_ms=1_700_000_000_000,
        duration_ms=12.5,
        warmup_iterations=1,
        measured_iterations=3,
        metrics={"throughput.fps": 8.0, "latency_ms.mean": 4.25},
        notes=["示例备注"],
    )
    expected = (
        '{"schema_version":1,"name":"example","kind":"end_to_end","status":"completed",'
        '"model_id":"example-model","backend":"torch","device":"cuda:0",'
        '"started_at_unix_ms":1700000000000,"duration_ms":12.5,'
        '"warmup_iterations":1,"measured_iterations":3,'
        '"metrics":{"latency_ms.mean":4.25,"throughput.fps":8.0},'
        '"notes":["示例备注"]}'
    )
    assert record.to_json() == expected
    assert BenchmarkRecord.from_json(expected).to_json() == expected
    assert BenchmarkRecord.from_json(expected) == record


def test_metrics_are_serialized_sorted_by_key_like_rust_btreemap() -> None:
    record = make_record(metrics={"zeta": 2.0, "alpha": 1.0, "mid": 0.5})
    payload = record.to_dict()
    assert list(payload["metrics"]) == ["alpha", "mid", "zeta"]
    assert '"metrics":{"alpha":1.0,"mid":0.5,"zeta":2.0}' in record.to_json()
    assert json.loads(record.to_json())["metrics"] == {"zeta": 2.0, "alpha": 1.0, "mid": 0.5}
    # Round-trip equality is order-insensitive for the metrics mapping.
    assert BenchmarkRecord.from_json(record.to_json()) == record


def test_dict_and_json_roundtrips() -> None:
    record = make_record()
    payload = record.to_dict()
    assert BenchmarkRecord.from_dict(payload) == record
    assert BenchmarkRecord.from_dict(dict(payload)) == record
    assert BenchmarkRecord.from_json(record.to_json()) == record
    assert BenchmarkRecord.from_json(record.to_json().encode("utf-8")) == record
    assert BenchmarkRecord.from_json(bytearray(record.to_json().encode("utf-8"))) == record
    assert BenchmarkRecord.from_json(record.to_json(indent=2)) == record
    assert BenchmarkRecord.from_dict(BenchmarkRecord.from_json(record.to_json()).to_dict()) == record


def test_unicode_roundtrip() -> None:
    record = make_record(
        name="端到端 生成测试",
        notes=["中文备注", "emoji: 🎬"],
        metrics={"延迟_ms.mean": 12.25},
    )
    text = record.to_json()
    assert "端到端 生成测试" in text  # ensure_ascii=False keeps readable UTF-8
    restored = BenchmarkRecord.from_json(text)
    assert restored == record
    assert restored.name == "端到端 生成测试"
    assert restored.notes == ["中文备注", "emoji: 🎬"]
    assert restored.metrics == {"延迟_ms.mean": 12.25}


def test_to_dict_returns_defensive_copies() -> None:
    record = make_record()
    payload = record.to_dict()
    payload["metrics"]["latency_ms.mean"] = -1.0
    payload["metrics"]["new"] = 1.0
    payload["notes"].append("mutated")
    assert record.metrics == {"latency_ms.mean": 411.5, "throughput.fps": 0.12}
    assert record.notes == ["synthetic unit-test record; not a real benchmark result"]


def test_from_dict_does_not_alias_caller_containers() -> None:
    data = record_data()
    record = BenchmarkRecord.from_dict(data)
    data["metrics"]["latency_ms.mean"] = 0.0
    data["notes"].append("mutated")
    assert record.metrics["latency_ms.mean"] == 411.5
    assert record.notes == ["synthetic unit-test record; not a real benchmark result"]


def test_input_dict_is_not_mutated_by_to_dict_or_from_dict() -> None:
    data = record_data()
    original = json.loads(json.dumps(data))
    record = BenchmarkRecord.from_dict(data)
    record.to_dict()
    record.to_json()
    assert data == original


def test_metrics_and_notes_have_defaults_for_direct_construction() -> None:
    data = record_data()
    data.pop("metrics")
    data.pop("notes")
    record = BenchmarkRecord(**data)
    assert record.metrics == {}
    assert record.notes == []
    assert record.validate() is None
    assert record.to_dict()["metrics"] == {}
    assert record.to_dict()["notes"] == []


# ----------------------------------------------------------- status/iteration rules


@pytest.mark.parametrize("measured", [0, -1])
def test_completed_requires_at_least_one_measured_iteration(measured: int) -> None:
    with pytest.raises(BenchmarkValidationError, match="completed"):
        expect_invalid(status="completed", measured_iterations=measured)
    with pytest.raises(BenchmarkValidationError, match="completed"):
        make_record(status="completed", measured_iterations=measured).to_dict()


def test_completed_with_one_measured_iteration_is_valid() -> None:
    record = make_record(status="completed", measured_iterations=1)
    assert record.validate() is None


@pytest.mark.parametrize("status", ["failed", "skipped"])
def test_failed_and_skipped_allow_zero_measured_iterations(status: str) -> None:
    record = make_record(status=status, measured_iterations=0, warmup_iterations=0)
    assert record.validate() is None
    payload = record.to_dict()
    assert payload["status"] == status
    assert payload["measured_iterations"] == 0
    assert BenchmarkRecord.from_dict(payload) == record
    assert BenchmarkRecord.from_json(record.to_json()) == record


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("warmup_iterations", -1),
        ("warmup_iterations", 1.5),
        ("warmup_iterations", "1"),
        ("warmup_iterations", True),
        ("warmup_iterations", None),
        ("measured_iterations", -1),
        ("measured_iterations", 1.5),
        ("measured_iterations", "1"),
        ("measured_iterations", True),
        ("measured_iterations", None),
        ("started_at_unix_ms", -1),
        ("started_at_unix_ms", 1.5),
        ("started_at_unix_ms", "0"),
        ("started_at_unix_ms", True),
        ("started_at_unix_ms", None),
    ],
)
def test_iteration_and_timestamp_fields_must_be_non_negative_integers(
    field_name: str, bad_value: Any
) -> None:
    overrides: dict[str, Any] = {field_name: bad_value}
    if field_name == "measured_iterations":
        overrides["status"] = "failed"  # isolate the type/range error from the completed rule
    with pytest.raises(BenchmarkValidationError, match=field_name):
        expect_invalid(**overrides)


@pytest.mark.parametrize(
    "bad_duration",
    [-0.5, -1, float("nan"), float("inf"), float("-inf"), "1.0", None, True, [1.0]],
)
def test_duration_must_be_finite_and_non_negative(bad_duration: Any) -> None:
    with pytest.raises(BenchmarkValidationError, match="duration_ms"):
        expect_invalid(duration_ms=bad_duration)


def test_non_finite_duration_from_huge_exponent_is_rejected() -> None:
    data = record_data()
    data["duration_ms"] = 10**400  # float(10**400) overflows -> not a finite f64
    with pytest.raises(BenchmarkValidationError, match="duration_ms"):
        BenchmarkRecord(**data).validate()


def test_zero_and_negative_zero_duration_are_allowed() -> None:
    for duration in (0, 0.0, -0.0):
        record = make_record(duration_ms=duration)
        assert record.validate() is None
        assert record.to_dict()["duration_ms"] == 0.0


# --------------------------------------------------------------- scalar field rules


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("name", ""),
        ("name", "   "),
        ("name", "\t\n"),
        ("name", None),
        ("name", 123),
        ("backend", ""),
        ("backend", "  "),
        ("backend", None),
        ("backend", ["torch"]),
        ("device", ""),
        ("device", "   "),
        ("device", None),
        ("device", 0),
    ],
)
def test_name_backend_device_must_be_non_blank_strings(
    field_name: str, bad_value: Any
) -> None:
    with pytest.raises(BenchmarkValidationError, match=field_name):
        expect_invalid(**{field_name: bad_value})


@pytest.mark.parametrize("bad_model_id", [0, 123, ["cogvideox-2b"], True, 1.5])
def test_model_id_must_be_null_or_a_string(bad_model_id: Any) -> None:
    with pytest.raises(BenchmarkValidationError, match="model_id"):
        expect_invalid(model_id=bad_model_id)


def test_model_id_may_be_null_or_any_string_mirroring_rust_option_string() -> None:
    assert make_record(model_id=None).to_dict()["model_id"] is None
    assert make_record(model_id="ltx-video-2b-distilled").to_dict()["model_id"] == (
        "ltx-video-2b-distilled"
    )
    # Rust only checks the type of Option<String>; model_id is not one of the
    # required non-empty fields, so empty/whitespace strings are accepted too.
    for value in ("", "   "):
        record = make_record(model_id=value)
        assert record.validate() is None
        assert record.to_dict()["model_id"] == value
        assert BenchmarkRecord.from_json(record.to_json()).model_id == value


def test_iteration_and_timestamp_ranges_mirror_rust_u32_u64() -> None:
    boundary = make_record(
        started_at_unix_ms=(1 << 64) - 1,
        warmup_iterations=(1 << 32) - 1,
        measured_iterations=(1 << 32) - 1,
    )
    assert boundary.validate() is None
    assert boundary.to_dict()["started_at_unix_ms"] == (1 << 64) - 1
    assert boundary.to_dict()["measured_iterations"] == (1 << 32) - 1

    with pytest.raises(BenchmarkValidationError, match="started_at_unix_ms"):
        expect_invalid(started_at_unix_ms=1 << 64)
    with pytest.raises(BenchmarkValidationError, match="warmup_iterations"):
        expect_invalid(warmup_iterations=1 << 32)
    with pytest.raises(BenchmarkValidationError, match="measured_iterations"):
        expect_invalid(status="failed", measured_iterations=1 << 32)


@pytest.mark.parametrize("bad_schema_version", [0, 2, -1, "1", True, 1.0, None])
def test_schema_version_must_be_integer_one(bad_schema_version: Any) -> None:
    with pytest.raises(BenchmarkValidationError, match="schema_version"):
        expect_invalid(schema_version=bad_schema_version)


@pytest.mark.parametrize(
    "bad_kind", ["benchmark", "END_TO_END", "Generation", "", None, 1, ["generation"]]
)
def test_unknown_kind_is_rejected(bad_kind: Any) -> None:
    with pytest.raises(BenchmarkValidationError, match="kind"):
        expect_invalid(kind=bad_kind)


@pytest.mark.parametrize(
    "bad_status", ["done", "Completed", "COMPLETED", "", None, 1, ["completed"]]
)
def test_unknown_status_is_rejected(bad_status: Any) -> None:
    with pytest.raises(BenchmarkValidationError, match="status"):
        expect_invalid(status=bad_status)


# -------------------------------------------------------------------------- metrics


@pytest.mark.parametrize("bad_metrics", [[], "metrics", None, 1, [("a", 1.0)]])
def test_metrics_must_be_a_mapping(bad_metrics: Any) -> None:
    with pytest.raises(BenchmarkValidationError, match="metrics"):
        expect_invalid(metrics=bad_metrics)


@pytest.mark.parametrize("bad_key", ["", "   ", "\t", 1, None])
def test_metric_keys_must_be_non_blank_strings(bad_key: Any) -> None:
    with pytest.raises(BenchmarkValidationError, match="metrics"):
        expect_invalid(metrics={bad_key: 1.0})


@pytest.mark.parametrize(
    "bad_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        "1.0",
        None,
        True,
        [1.0],
        {"value": 1.0},
    ],
)
def test_metric_values_must_be_finite_numbers(bad_value: Any) -> None:
    with pytest.raises(BenchmarkValidationError, match="metrics"):
        expect_invalid(metrics={"latency_ms.mean": bad_value})


def test_finite_negative_metric_values_are_allowed() -> None:
    # The schema requires finite numbers, not non-negative ones: signed deltas
    # are legitimate derived metrics. Counters/timestamps are the non-negative fields.
    record = make_record(metrics={"delta_ms": -2.5, "zero": 0, "ratio": 1})
    payload = record.to_dict()
    assert payload["metrics"] == {"delta_ms": -2.5, "zero": 0.0, "ratio": 1.0}
    assert all(isinstance(value, float) for value in payload["metrics"].values())
    assert BenchmarkRecord.from_json(record.to_json()).metrics == payload["metrics"]


def test_large_integer_metric_overflowing_float_is_rejected() -> None:
    with pytest.raises(BenchmarkValidationError, match="metrics"):
        expect_invalid(metrics={"huge": 10**400})


def test_empty_metrics_mapping_is_structurally_valid() -> None:
    record = make_record(metrics={})
    assert record.to_dict()["metrics"] == {}
    assert record.to_json()


# ---------------------------------------------------------------------------- notes


@pytest.mark.parametrize("bad_notes", ["note", None, {"note": "x"}, 1])
def test_notes_must_be_a_list(bad_notes: Any) -> None:
    with pytest.raises(BenchmarkValidationError, match="notes"):
        expect_invalid(notes=bad_notes)


@pytest.mark.parametrize("bad_item", [1, None, True, ["nested"], {"note": 1}])
def test_notes_items_must_be_strings(bad_item: Any) -> None:
    with pytest.raises(BenchmarkValidationError, match="notes"):
        expect_invalid(notes=["ok", bad_item])


def test_notes_accept_empty_list_and_arbitrary_strings() -> None:
    assert make_record(notes=[]).to_dict()["notes"] == []
    notes = ["", "multi\nline", "unicode 中文", "a" * 500]
    record = make_record(notes=notes)
    assert record.to_dict()["notes"] == notes
    assert BenchmarkRecord.from_json(record.to_json()).notes == notes


def test_tuple_notes_are_normalised_to_a_list() -> None:
    record = make_record(notes=("first", "second"))
    assert record.notes == ["first", "second"]
    assert record.to_dict()["notes"] == ["first", "second"]


# ----------------------------------------------------------- validation on mutation


def test_mutation_after_construction_is_caught_by_validate_to_dict_and_to_json() -> None:
    record = make_record()
    record.metrics["latency_ms.mean"] = float("nan")
    with pytest.raises(BenchmarkValidationError, match="metrics"):
        record.validate()
    with pytest.raises(BenchmarkValidationError, match="metrics"):
        record.to_dict()
    with pytest.raises(BenchmarkValidationError, match="metrics"):
        record.to_json()


def test_completed_mutation_to_zero_measured_is_caught() -> None:
    record = make_record(status="completed", measured_iterations=1)
    record.measured_iterations = 0
    with pytest.raises(BenchmarkValidationError, match="completed"):
        record.validate()
    with pytest.raises(BenchmarkValidationError, match="completed"):
        record.to_json()


def test_mutated_enum_to_unknown_value_is_caught() -> None:
    record = make_record()
    record.kind = "bogus"  # type: ignore[assignment]
    with pytest.raises(BenchmarkValidationError, match="kind"):
        record.validate()
    with pytest.raises(BenchmarkValidationError, match="kind"):
        record.to_json()


def test_mutated_infinity_duration_is_caught() -> None:
    record = make_record()
    record.duration_ms = float("inf")
    with pytest.raises(BenchmarkValidationError, match="duration_ms"):
        record.to_json()


# --------------------------------------------------------------- from_dict failures


@pytest.mark.parametrize("field_name", _EXPECTED_FIELDS)
def test_from_dict_requires_every_field(field_name: str) -> None:
    data = record_data()
    del data[field_name]
    with pytest.raises(BenchmarkValidationError) as excinfo:
        BenchmarkRecord.from_dict(data)
    message = str(excinfo.value)
    assert "missing required field" in message
    assert repr(field_name) in message


def test_from_dict_rejects_unknown_fields() -> None:
    data = record_data()
    data["extra_field"] = "not part of the schema"
    with pytest.raises(BenchmarkValidationError, match="unknown field"):
        BenchmarkRecord.from_dict(data)
    with pytest.raises(BenchmarkValidationError, match="extra_field"):
        BenchmarkRecord.from_dict(data)


@pytest.mark.parametrize("bad_record", [[], "record", 1, None, True])
def test_from_dict_rejects_non_mappings(bad_record: Any) -> None:
    with pytest.raises(BenchmarkValidationError, match="mapping"):
        BenchmarkRecord.from_dict(bad_record)


def test_from_dict_validates_values() -> None:
    data = record_data(status="completed", measured_iterations=0)
    with pytest.raises(BenchmarkValidationError, match="completed"):
        BenchmarkRecord.from_dict(data)
    data = record_data(metrics={"latency_ms.mean": float("nan")})
    with pytest.raises(BenchmarkValidationError, match="metrics"):
        BenchmarkRecord.from_dict(data)


# --------------------------------------------------------------- from_json failures


@pytest.mark.parametrize(
    "bad_json",
    [
        "",
        "{",
        '{"schema_version": 1,',
        "[]",
        '"a string"',
        "null",
        "123",
        "true",
        '{"only": "one field"}',
        '{"schema_version": 1} trailing',
    ],
)
def test_from_json_rejects_malformed_or_non_object_json(bad_json: str) -> None:
    with pytest.raises(BenchmarkValidationError):
        BenchmarkRecord.from_json(bad_json)


def test_from_json_rejects_non_text_input() -> None:
    with pytest.raises(BenchmarkValidationError):
        BenchmarkRecord.from_json(123)  # type: ignore[arg-type]
    with pytest.raises(BenchmarkValidationError):
        BenchmarkRecord.from_json(None)  # type: ignore[arg-type]


def test_from_json_rejects_nonstandard_nan_and_infinity_literals() -> None:
    text = record_data()
    base = BenchmarkRecord(**text).to_json()
    for token in ("NaN", "Infinity", "-Infinity"):
        mutated = base.replace('"duration_ms":1234.5', f'"duration_ms":{token}')
        assert token in mutated
        with pytest.raises(BenchmarkValidationError, match="non-finite"):
            BenchmarkRecord.from_json(mutated)


def test_from_json_rejects_overflowing_exponent_that_parses_to_infinity() -> None:
    base = make_record().to_json().replace('"duration_ms":1234.5', '"duration_ms":1e999')
    with pytest.raises(BenchmarkValidationError, match="duration_ms"):
        BenchmarkRecord.from_json(base)


def test_from_json_rejects_duplicate_keys() -> None:
    base = make_record().to_json()
    duplicated = base.replace('"schema_version":1', '"schema_version":1,"schema_version":1', 1)
    with pytest.raises(BenchmarkValidationError, match="duplicate"):
        BenchmarkRecord.from_json(duplicated)
    duplicated_nested = base.replace(
        '"metrics":{"latency_ms.mean":411.5',
        '"metrics":{"latency_ms.mean":411.5,"latency_ms.mean":1.0',
        1,
    )
    with pytest.raises(BenchmarkValidationError, match="duplicate"):
        BenchmarkRecord.from_json(duplicated_nested)


def test_from_json_rejects_nan_metric_value() -> None:
    bad = make_record().to_json().replace('"latency_ms.mean":411.5', '"latency_ms.mean":NaN')
    with pytest.raises(BenchmarkValidationError):
        BenchmarkRecord.from_json(bad)


def test_from_json_rejects_missing_and_unknown_fields() -> None:
    payload = make_record().to_dict()
    del payload["notes"]
    with pytest.raises(BenchmarkValidationError, match="missing required field"):
        BenchmarkRecord.from_json(json.dumps(payload))
    payload = make_record().to_dict()
    payload["unknown"] = 1
    with pytest.raises(BenchmarkValidationError, match="unknown field"):
        BenchmarkRecord.from_json(json.dumps(payload))
