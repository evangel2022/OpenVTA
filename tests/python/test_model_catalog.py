# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""Tests for the P0 model descriptor catalog (python/models/catalog.py)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from models import (
    DEFAULT_MODEL_CONFIG_DIR,
    ModelCatalogError,
    ModelDescriptor,
    ModelFamily,
    ModelSpec,
    Precision,
    load_model_spec,
    load_model_specs,
)
from models.catalog import P0_FAMILIES

_REVISION = "0123456789abcdef0123456789abcdef01234567"
_REQUIRED_FIELDS = [
    "schema_version",
    "id",
    "family",
    "display_name",
    "upstream_repo",
    "upstream_revision",
    "precision",
    "license",
    "license_url",
    "p0_status",
    "execution_implemented",
    "official_status",
    "constraints",
    "notes",
]
_SPEC_DICT_FIELDS = _REQUIRED_FIELDS
_FLOATING_REVISIONS = {"main", "master", "head", "latest", "dev", "develop", "trunk"}


def make_config(
    model_id: str = "model-a", family: str = "cogvideox", /, **overrides: Any
) -> dict[str, Any]:
    # `model_id` and `family` are positional-only so tests can override the
    # "family" field through **overrides to exercise invalid configs.
    data: dict[str, Any] = {
        "schema_version": 1,
        "id": model_id,
        "family": family,
        "display_name": "Synthetic Test Model",
        "upstream_repo": "example/synthetic-model",
        "upstream_revision": _REVISION,
        "precision": "fp16",
        "license": "Apache-2.0",
        "license_url": "https://example.invalid/synthetic/LICENSE",
        "p0_status": "descriptor_only",
        "execution_implemented": False,
        "official_status": "official_upstream; synthetic test fixture",
        "constraints": {"width": 64, "height": 64, "notes": "synthetic"},
        "notes": ["synthetic test config; no weights involved"],
    }
    data.update(overrides)
    return data


def write_configs(directory: Path, configs: list[dict[str, Any]]) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, config in enumerate(configs):
        path = directory / f"{index:02d}-{config.get('id', 'config')}.json"
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        paths.append(path)
    return paths


def write_valid_pair(
    directory: Path,
    cog_overrides: dict[str, Any] | None = None,
    ltx_overrides: dict[str, Any] | None = None,
) -> list[Path]:
    cog = make_config("cog-test", "cogvideox", **(cog_overrides or {}))
    ltx = make_config("ltx-test", "ltx_video", precision="bf16", **(ltx_overrides or {}))
    return write_configs(directory, [cog, ltx])


# ------------------------------------------------------------------ real configs


def test_loads_the_two_real_p0_model_configs(model_config_dir: Path) -> None:
    specs = load_model_specs()
    assert isinstance(specs, list)
    assert len(specs) == 2
    assert all(isinstance(spec, ModelSpec) for spec in specs)
    assert [spec.id for spec in specs] == ["cogvideox-2b", "ltx-video-2b-distilled"]
    assert {spec.id for spec in specs} == {"cogvideox-2b", "ltx-video-2b-distilled"}
    assert [spec.family for spec in specs] == [ModelFamily.COGVIDEOX, ModelFamily.LTX_VIDEO]
    assert {spec.family.value for spec in specs} == {"cogvideox", "ltx_video"}
    assert [spec.id for spec in specs] == [spec.id for spec in specs]  # stable order


def test_default_config_dir_is_the_repo_configs_models_dir(
    repo_root: Path, model_config_dir: Path
) -> None:
    assert DEFAULT_MODEL_CONFIG_DIR == repo_root / "configs" / "models"
    assert DEFAULT_MODEL_CONFIG_DIR.resolve() == model_config_dir.resolve()
    assert DEFAULT_MODEL_CONFIG_DIR.is_dir()


def test_real_specs_declare_p0_descriptor_only_and_not_executable() -> None:
    for spec in load_model_specs():
        assert spec.schema_version == 1
        assert spec.display_name.strip()
        assert spec.upstream_repo.strip()
        assert spec.license.strip()
        assert spec.license_url.startswith("https://")
        assert spec.official_status.strip()
        assert spec.p0_status == "descriptor_only"
        assert spec.execution_implemented is False
        assert isinstance(spec.precision, Precision)
        assert spec.precision in set(Precision)
        assert isinstance(spec.constraints, dict) and spec.constraints
        assert isinstance(spec.notes, tuple) and spec.notes
        assert all(isinstance(note, str) and note.strip() for note in spec.notes)


def test_real_specs_pin_immutable_revisions() -> None:
    for spec in load_model_specs():
        revision = spec.upstream_revision
        assert isinstance(revision, str)
        assert revision.strip() == revision
        assert revision, f"{spec.id}: upstream_revision must not be empty"
        assert revision.lower() not in _FLOATING_REVISIONS
        # The license URL points at the README pinned to the same revision.
        assert revision in spec.license_url, (
            f"{spec.id}: license_url should reference the pinned README revision"
        )


def test_real_specs_are_frozen_and_traceable_to_source_files(model_config_dir: Path) -> None:
    specs = load_model_specs()
    assert {spec.source_path.name for spec in specs if spec.source_path} == {
        "cogvideox-2b.json",
        "ltx-video-2b-distilled.json",
    }
    for spec in specs:
        assert dataclasses.is_dataclass(spec)
        assert spec.source_path is not None
        assert spec.source_path.is_file()
        assert spec.source_path.resolve().parent == model_config_dir.resolve()
        with pytest.raises(dataclasses.FrozenInstanceError):
            spec.id = "mutated"  # type: ignore[misc]


def test_to_descriptor_matches_spec() -> None:
    for spec in load_model_specs():
        descriptor = spec.to_descriptor()
        assert isinstance(descriptor, ModelDescriptor)
        assert descriptor.id == spec.id
        assert descriptor.family is spec.family
        assert descriptor.upstream_repo == spec.upstream_repo
        assert descriptor.upstream_revision == spec.upstream_revision
        assert descriptor.precision is spec.precision


def test_to_dict_mirrors_raw_config_fields_and_order() -> None:
    for spec in load_model_specs():
        assert spec.source_path is not None
        raw = json.loads(spec.source_path.read_text(encoding="utf-8"))
        payload = spec.to_dict()
        assert list(payload) == _SPEC_DICT_FIELDS
        assert payload == {key: raw[key] for key in _SPEC_DICT_FIELDS}
        json.dumps(payload, allow_nan=False)  # JSON-serialisable


def test_to_dict_returns_defensive_copies() -> None:
    spec = load_model_specs()[0]
    payload = spec.to_dict()
    payload["constraints"]["width"] = 999_999
    payload["constraints"]["new_key"] = "mutated"
    payload["notes"].append("mutated")
    assert "new_key" not in spec.constraints
    assert 999_999 not in spec.constraints.values()
    assert "mutated" not in spec.notes


def test_load_model_specs_accepts_explicit_path_as_str(model_config_dir: Path) -> None:
    by_default = load_model_specs()
    by_path = load_model_specs(model_config_dir)
    by_str = load_model_specs(str(model_config_dir))
    assert by_path == by_default == by_str


def test_default_config_load_is_independent_of_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    specs = load_model_specs()
    assert {spec.id for spec in specs} == {"cogvideox-2b", "ltx-video-2b-distilled"}
    assert DEFAULT_MODEL_CONFIG_DIR.is_absolute()


def test_load_model_spec_by_id() -> None:
    spec = load_model_spec("ltx-video-2b-distilled")
    assert spec.id == "ltx-video-2b-distilled"
    assert spec.family is ModelFamily.LTX_VIDEO
    with pytest.raises(ModelCatalogError, match="not found"):
        load_model_spec("no-such-model")


# ---------------------------------------------------------------- synthetic configs


def test_synthetic_pair_loads_with_family_ordering_regardless_of_filenames(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "models"
    directory.mkdir()
    ltx = make_config("zz-ltx", "ltx_video", precision="bf16")
    cog = make_config("aa-cog", "cogvideox")
    (directory / "z-first-alphabetically.json").write_text(json.dumps(ltx), encoding="utf-8")
    (directory / "a-second-alphabetically.json").write_text(json.dumps(cog), encoding="utf-8")

    specs = load_model_specs(directory)
    assert [spec.id for spec in specs] == ["aa-cog", "zz-ltx"]
    assert [spec.family for spec in specs] == [ModelFamily.COGVIDEOX, ModelFamily.LTX_VIDEO]
    assert specs[0].source_path == directory / "a-second-alphabetically.json"
    assert specs[1].source_path == directory / "z-first-alphabetically.json"


def test_load_from_explicit_synthetic_directory(tmp_path: Path) -> None:
    write_valid_pair(tmp_path)
    specs = load_model_specs(tmp_path)
    assert [spec.id for spec in specs] == ["cog-test", "ltx-test"]
    assert specs[0].precision is Precision.F16
    assert specs[1].precision is Precision.BF16
    assert specs[0].constraints == {"width": 64, "height": 64, "notes": "synthetic"}
    assert specs[0].notes == ("synthetic test config; no weights involved",)


@pytest.mark.parametrize(
    ("precision", "expected"),
    [("fp16", Precision.F16), ("bf16", Precision.BF16), ("f32", Precision.F32)],
)
def test_precision_config_spelling_maps_to_precision_enum(
    tmp_path: Path, precision: str, expected: Precision
) -> None:
    write_valid_pair(tmp_path, cog_overrides={"precision": precision})
    spec = load_model_specs(tmp_path)[0]
    assert spec.precision is expected
    assert spec.to_dict()["precision"] == precision
    assert spec.to_descriptor().precision is expected


def test_extra_informational_config_fields_are_tolerated(tmp_path: Path) -> None:
    write_valid_pair(
        tmp_path,
        cog_overrides={
            "upstream_files_of_interest": [{"path": "transformer/model.safetensors"}],
            "sources": ["https://example.invalid/source"],
            "future_field": {"anything": [1, 2, 3]},
        },
    )
    specs = load_model_specs(tmp_path)
    assert len(specs) == 2
    assert "future_field" not in specs[0].to_dict()
    assert "sources" not in specs[0].to_dict()


def test_non_json_files_in_config_dir_are_ignored(tmp_path: Path) -> None:
    write_valid_pair(tmp_path)
    (tmp_path / "README.txt").write_text("not a config", encoding="utf-8")
    (tmp_path / "notes.md").write_text("# notes", encoding="utf-8")
    specs = load_model_specs(tmp_path)
    assert [spec.id for spec in specs] == ["cog-test", "ltx-test"]


# --------------------------------------------------------------------- error cases


def test_missing_config_directory_raises_clear_error(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    with pytest.raises(ModelCatalogError) as excinfo:
        load_model_specs(missing)
    message = str(excinfo.value)
    assert "not found" in message
    assert str(missing.resolve()) in message


def test_config_path_that_is_a_file_raises_clear_error(tmp_path: Path) -> None:
    file_path = tmp_path / "not-a-directory.json"
    file_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ModelCatalogError, match="not a directory"):
        load_model_specs(file_path)


def test_empty_config_directory_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ModelCatalogError, match="no model config files"):
        load_model_specs(tmp_path)


@pytest.mark.parametrize(
    ("only_family", "missing_family"),
    [("cogvideox", "ltx_video"), ("ltx_video", "cogvideox")],
)
def test_missing_required_p0_family_config_raises(
    tmp_path: Path, only_family: str, missing_family: str
) -> None:
    write_configs(tmp_path, [make_config("only-model", only_family)])
    with pytest.raises(ModelCatalogError) as excinfo:
        load_model_specs(tmp_path)
    message = str(excinfo.value)
    assert "missing model config" in message
    assert missing_family in message


def test_duplicate_model_id_raises(tmp_path: Path) -> None:
    write_configs(
        tmp_path,
        [
            make_config("same-id", "cogvideox"),
            make_config("same-id", "ltx_video", precision="bf16"),
        ],
    )
    with pytest.raises(ModelCatalogError, match="duplicate model id"):
        load_model_specs(tmp_path)


def test_duplicate_family_raises(tmp_path: Path) -> None:
    write_configs(
        tmp_path,
        [
            make_config("cog-a", "cogvideox"),
            make_config("cog-b", "cogvideox"),
            make_config("ltx-a", "ltx_video", precision="bf16"),
        ],
    )
    with pytest.raises(ModelCatalogError) as excinfo:
        load_model_specs(tmp_path)
    message = str(excinfo.value)
    assert "multiple configs" in message
    assert "cogvideox" in message


def test_invalid_json_raises_with_file_context(tmp_path: Path) -> None:
    write_valid_pair(tmp_path)
    bad = tmp_path / "broken.json"
    bad.write_text('{"schema_version": 1, "id": ', encoding="utf-8")
    with pytest.raises(ModelCatalogError) as excinfo:
        load_model_specs(tmp_path)
    message = str(excinfo.value)
    assert "invalid JSON" in message
    assert "broken.json" in message


def test_non_object_json_raises(tmp_path: Path) -> None:
    write_valid_pair(tmp_path)
    (tmp_path / "array.json").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ModelCatalogError, match="JSON object"):
        load_model_specs(tmp_path)


@pytest.mark.parametrize("field_name", _REQUIRED_FIELDS)
def test_missing_required_field_raises_with_field_name(
    tmp_path: Path, field_name: str
) -> None:
    config = make_config("cog-test", "cogvideox")
    del config[field_name]
    write_configs(tmp_path, [config, make_config("ltx-test", "ltx_video", precision="bf16")])
    with pytest.raises(ModelCatalogError) as excinfo:
        load_model_specs(tmp_path)
    message = str(excinfo.value)
    assert "missing required field" in message
    assert repr(field_name) in message


@pytest.mark.parametrize(
    ("field_name", "bad_value", "match"),
    [
        ("family", "other", "family"),
        ("family", "cogvideo", "family"),
        ("family", "CogVideoX", "family"),
        ("family", "", "family"),
        ("precision", "f16", "precision"),
        ("precision", "fp8", "precision"),
        ("precision", "FP16", "precision"),
        ("precision", "", "precision"),
        ("p0_status", "implemented", "p0_status"),
        ("p0_status", "descriptor", "p0_status"),
        ("execution_implemented", True, "execution_implemented"),
        ("execution_implemented", 1, "execution_implemented"),
        ("execution_implemented", "false", "execution_implemented"),
        ("license_url", "LICENSE", "license_url"),
        ("license_url", "ftp://example.invalid/LICENSE", "license_url"),
        ("notes", "not-a-list", "notes"),
        ("notes", [1], "notes"),
        ("constraints", [], "constraints"),
        ("constraints", "text", "constraints"),
        ("id", "", "id"),
        ("id", "   ", "id"),
        ("upstream_repo", "", "upstream_repo"),
        ("display_name", "  ", "display_name"),
        ("license", "", "license"),
        ("official_status", "", "official_status"),
        ("schema_version", 2, "schema_version"),
        ("schema_version", "1", "schema_version"),
        ("schema_version", True, "schema_version"),
        ("upstream_revision", "main", "upstream_revision"),
        ("upstream_revision", "master", "upstream_revision"),
        ("upstream_revision", "HEAD", "upstream_revision"),
        ("upstream_revision", "latest", "upstream_revision"),
        ("upstream_revision", "  Main  ", "upstream_revision"),
        ("upstream_revision", "", "upstream_revision"),
        ("upstream_revision", "   ", "upstream_revision"),
        ("id", 123, "id"),
        ("notes", ["ok", 2], "notes"),
    ],
)
def test_invalid_field_values_are_rejected(
    tmp_path: Path, field_name: str, bad_value: Any, match: str
) -> None:
    with pytest.raises(ModelCatalogError, match=match):
        write_valid_pair(tmp_path, cog_overrides={field_name: bad_value})
        load_model_specs(tmp_path)


def test_execution_implemented_true_error_explains_p0_boundary(tmp_path: Path) -> None:
    with pytest.raises(ModelCatalogError) as excinfo:
        write_valid_pair(tmp_path, cog_overrides={"execution_implemented": True})
        load_model_specs(tmp_path)
    message = str(excinfo.value)
    assert "execution_implemented" in message
    assert "not implemented" in message


def test_each_load_returns_fresh_independent_specs(tmp_path: Path) -> None:
    write_valid_pair(tmp_path)
    first = load_model_specs(tmp_path)
    second = load_model_specs(tmp_path)
    assert first == second
    assert first[0] is not second[0]
    assert first[0].constraints is not second[0].constraints
    assert first[0].constraints == second[0].constraints
    first[0].constraints["width"] = 12345
    assert second[0].constraints["width"] == 64


def test_p0_families_constant() -> None:
    assert P0_FAMILIES == (ModelFamily.COGVIDEOX, ModelFamily.LTX_VIDEO)
