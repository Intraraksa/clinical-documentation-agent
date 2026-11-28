import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from clinvoice.agent.prompt_builder import build_system_prompt
from clinvoice.agent.schema_loader import SchemaError, build_extraction_model, load_schema

CLINICS = ["orthopedics", "cardiology", "ophthalmology"]


def _write(tmp_path: Path, data: Any, name: str = "test_clinic.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _minimal(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "clinic": "Test Clinic",
        "common_fields": {"sex": {"description": "Sex", "type": "string"}},
        "clinic_fields": {"pain": {"description": "Pain", "type": "number", "unit": "score"}},
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize("clinic", CLINICS)
def test_real_schemas_load(clinic: str, schemas_dir: Path) -> None:
    schema = load_schema(schemas_dir / f"{clinic}.json")
    assert schema.name == clinic
    assert schema.clinic
    assert schema.get("chief_complaint") is not None
    assert schema.get("vital_signs.systolic_bp") is not None
    assert len({spec.path for spec in schema.specs}) == len(schema.specs)


def test_groups_are_flattened_to_dotted_paths(ortho_schema) -> None:
    weight = ortho_schema.get("vital_signs.weight")
    assert weight is not None
    assert (weight.name, weight.group, weight.unit) == ("weight", "vital_signs", "kg")
    assert ortho_schema.get("lab_results.uric_acid") is not None
    assert ortho_schema.get("weight") is None


def test_normal_range_shapes(schemas_dir: Path, ortho_schema) -> None:
    bp = ortho_schema.get("vital_signs.systolic_bp")
    assert bp and bp.normal_range and bp.normal_range.bounds
    assert (bp.normal_range.bounds.min, bp.normal_range.bounds.max) == (90, 120)

    uric = ortho_schema.get("lab_results.uric_acid")
    assert uric and uric.normal_range and uric.normal_range.by_sex
    assert uric.normal_range.by_sex["male"].max == 7.0
    assert uric.normal_range.by_sex["female"].max == 6.0

    esr = ortho_schema.get("lab_results.esr")
    assert esr and esr.normal_range and esr.normal_range.by_sex
    assert esr.normal_range.by_sex["male"].min is None

    eye = load_schema(schemas_dir / "ophthalmology.json").get("visual_acuity_right")
    assert eye and eye.normal_range and eye.normal_range.text == "20/20 (6/6)"


def test_red_flag_is_read_from_schema(ortho_schema) -> None:
    spec = ortho_schema.get("bowel_bladder_changes")
    assert spec and spec.red_flag and spec.red_flag.when is True


def test_pain_score_has_valid_range_and_a_provisional_threshold_red_flag(ortho_schema) -> None:
    spec = ortho_schema.get("pain_score")
    assert spec is not None
    assert spec.normal_range is None  # a pain score is not a lab value
    assert spec.valid_range is not None
    assert (spec.valid_range.min, spec.valid_range.max) == (0, 10)
    assert spec.red_flag is not None
    assert spec.red_flag.at_least == 8
    assert spec.red_flag.when is None
    assert "pending clinician confirmation" in (spec.red_flag.message or "")


def test_version_is_stable_and_changes_with_content(tmp_path: Path) -> None:
    first = load_schema(_write(tmp_path, _minimal()))
    again = load_schema(_write(tmp_path, _minimal()))
    changed = load_schema(
        _write(
            tmp_path, _minimal(clinic_fields={"pain": {"description": "Pain!", "type": "number"}})
        )
    )
    assert first.version == again.version
    assert first.version != changed.version
    assert len(first.version) == 12


def test_explicit_version_is_used(tmp_path: Path) -> None:
    schema = load_schema(_write(tmp_path, _minimal(version="2026-01")))
    assert schema.version == "2026-01"


def test_new_clinic_is_json_only(schemas_dir: Path, tmp_path: Path) -> None:
    """Adding a clinic needs a new JSON file only: no code changes."""
    data = json.loads((schemas_dir / "cardiology.json").read_text(encoding="utf-8"))
    data["clinic"] = "Dermatology Clinic"
    data["clinic_fields"] = {
        "rash_location": {"description": "Where the rash is", "type": "string"},
        "itching": {"description": "Itching present", "type": "boolean"},
    }
    path = _write(tmp_path, data, "dermatology.json")

    schema = load_schema(path)
    model = build_extraction_model(schema)
    assert "rash_location" in model.model_fields
    assert "rash_location" in build_system_prompt(schema)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ([], "must be a JSON object"),
        ({"common_fields": {}, "clinic_fields": {}}, "'clinic' must be"),
        (_minimal(common_fields=None), "'common_fields' must be an object"),
        (_minimal(clinic_fields={"x": {"description": "d", "type": "weird"}}), "unknown type"),
        (_minimal(clinic_fields={"x": {"type": "string"}}), "'description' is required"),
        (
            _minimal(
                clinic_fields={"x": {"description": "d", "type": "number", "allowed_values": ["a"]}}
            ),
            "only supported on string",
        ),
        (
            _minimal(
                clinic_fields={
                    "x": {
                        "description": "d",
                        "type": "number",
                        "normal_range": {"min": 5, "max": 1},
                    }
                }
            ),
            "greater than max",
        ),
        (
            _minimal(
                clinic_fields={
                    "x": {"description": "d", "type": "number", "normal_range": {"low": 1}}
                }
            ),
            "only 'min' and/or 'max'",
        ),
        (
            _minimal(
                clinic_fields={
                    "x": {"description": "d", "type": "string", "normal_range": {"min": 1}}
                }
            ),
            "only supported on number",
        ),
        (
            _minimal(clinic_fields={"sex": {"description": "d", "type": "string"}}),
            "duplicate field name",
        ),
        (
            _minimal(clinic_fields={"g": {"a": {"b": {"description": "d", "type": "string"}}}}),
            "nested one level",
        ),
        (
            _minimal(clinic_fields={"x": {"description": "d", "type": "boolean", "red_flag": {}}}),
            "red_flag",
        ),
        (
            _minimal(
                clinic_fields={
                    "x": {"description": "d", "type": "string", "valid_range": {"min": 0}}
                }
            ),
            "valid_range is only supported on number",
        ),
        (
            _minimal(
                clinic_fields={
                    "x": {
                        "description": "d",
                        "type": "number",
                        "valid_range": {"min": 10, "max": 1},
                    }
                }
            ),
            "greater than max",
        ),
        (
            _minimal(
                clinic_fields={
                    "x": {"description": "d", "type": "string", "red_flag": {"at_least": 3}}
                }
            ),
            "'at_least' is only supported on number",
        ),
        (
            _minimal(
                clinic_fields={
                    "x": {
                        "description": "d",
                        "type": "number",
                        "red_flag": {"at_least": 3, "when": 5},
                    }
                }
            ),
            "exactly one of 'when' or 'at_least'",
        ),
        (
            _minimal(
                clinic_fields={
                    "x": {"description": "d", "type": "number", "red_flag": {"at_least": "high"}}
                }
            ),
            "'at_least' must be a number",
        ),
    ],
)
def test_bad_schemas_fail_fast(tmp_path: Path, data: Any, message: str) -> None:
    with pytest.raises(SchemaError, match=message):
        load_schema(_write(tmp_path, data))


def test_invalid_json_and_missing_file(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(SchemaError, match="not valid JSON"):
        load_schema(broken)
    with pytest.raises(SchemaError, match="could not be read"):
        load_schema(tmp_path / "missing.json")


# --------------------------- dynamic extraction model ---------------------- #


@pytest.mark.parametrize("clinic", CLINICS)
def test_empty_extraction_is_valid_and_all_null(clinic: str, schemas_dir: Path) -> None:
    schema = load_schema(schemas_dir / f"{clinic}.json")
    model = build_extraction_model(schema).model_validate({})
    dumped = model.model_dump()
    for spec in schema.specs:
        leaf = dumped[spec.group][spec.name] if spec.group else dumped[spec.name]
        assert leaf["value"] is None
        assert leaf["evidence"] is None


def test_model_has_nested_groups(ortho_schema) -> None:
    model = build_extraction_model(ortho_schema)
    assert issubclass(model, BaseModel)
    assert "vital_signs" in model.model_fields
    assert "weight" not in model.model_fields


def test_model_rejects_invented_fields(ortho_schema) -> None:
    model = build_extraction_model(ortho_schema)
    with pytest.raises(ValueError, match="Extra inputs"):
        model.model_validate({"made_up_field": {"value": 1}})
    with pytest.raises(ValueError, match="Extra inputs"):
        model.model_validate({"vital_signs": {"made_up": {"value": 1}}})


def test_number_leaf_has_unit_but_string_leaf_does_not(ortho_schema) -> None:
    model = build_extraction_model(ortho_schema)
    assert "unit" in model.model_fields["age"].annotation.model_fields  # type: ignore[union-attr]
    assert "unit" not in model.model_fields["chief_complaint"].annotation.model_fields  # type: ignore[union-attr]


def test_json_schema_can_be_generated_for_structured_output(ortho_schema) -> None:
    schema_json = build_extraction_model(ortho_schema).model_json_schema()
    assert "properties" in schema_json


def test_copying_schema_file_keeps_loading(schemas_dir: Path, tmp_path: Path) -> None:
    target = tmp_path / "copy.json"
    shutil.copy(schemas_dir / "orthopedics.json", target)
    assert load_schema(target).name == "copy"
