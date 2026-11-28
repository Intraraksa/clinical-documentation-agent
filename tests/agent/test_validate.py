import json
from pathlib import Path
from typing import Any

import pytest

from clinvoice.agent.validate import validate_extraction


def _load(extractions_dir: Path, name: str = "ortho_knee.json") -> dict[str, Any]:
    return json.loads((extractions_dir / name).read_text(encoding="utf-8"))


def test_empty_extraction_is_valid(ortho_schema) -> None:
    result = validate_extraction(ortho_schema, {})
    assert result.ok
    assert result.errors == []
    assert result.model is not None


def test_hand_built_extraction_is_valid(ortho_schema, extractions_dir: Path) -> None:
    result = validate_extraction(ortho_schema, _load(extractions_dir))
    assert result.ok, result.errors


def test_wrong_type_is_reported(ortho_schema) -> None:
    result = validate_extraction(
        ortho_schema, {"vital_signs": {"weight": {"value": "eighty", "evidence": "x"}}}
    )
    assert not result.ok
    assert any(e.startswith("vital_signs.weight.value") for e in result.errors)


def test_numeric_string_is_not_a_number(ortho_schema) -> None:
    result = validate_extraction(ortho_schema, {"age": {"value": "58", "evidence": "58"}})
    assert not result.ok


def test_boolean_is_not_a_number(ortho_schema) -> None:
    result = validate_extraction(ortho_schema, {"age": {"value": True, "evidence": "x"}})
    assert not result.ok


def test_value_outside_allowed_values_is_reported(ortho_schema) -> None:
    result = validate_extraction(ortho_schema, {"sex": {"value": "unknown", "evidence": "x"}})
    assert not result.ok
    assert any(e.startswith("sex.value") for e in result.errors)


def test_list_field_requires_a_list(ortho_schema) -> None:
    result = validate_extraction(ortho_schema, {"allergies": {"value": "none", "evidence": "x"}})
    assert not result.ok


def test_invented_field_is_reported(ortho_schema) -> None:
    result = validate_extraction(ortho_schema, {"favourite_colour": {"value": "red"}})
    assert not result.ok
    assert any("favourite_colour" in e for e in result.errors)


def test_explicit_negatives_are_preserved(ortho_schema) -> None:
    result = validate_extraction(
        ortho_schema,
        {
            "swelling": {"value": False, "evidence": "no swelling"},
            "allergies": {"value": [], "evidence": "no known drug allergies"},
        },
    )
    assert result.ok
    assert result.model is not None
    dumped = result.model.model_dump()
    assert dumped["swelling"]["value"] is False
    assert dumped["allergies"]["value"] == []
    assert dumped["deformity"]["value"] is None  # never mentioned stays null


def test_wrong_unit_is_reported(ortho_schema) -> None:
    result = validate_extraction(
        ortho_schema,
        {"vital_signs": {"height": {"value": 1.75, "evidence": "1.75 metres", "unit": "m"}}},
    )
    assert not result.ok
    assert result.errors == ["vital_signs.height.unit: expected 'cm', got 'm'"]


def test_missing_unit_is_not_an_error(ortho_schema) -> None:
    result = validate_extraction(
        ortho_schema, {"vital_signs": {"weight": {"value": 82, "evidence": "82 kg"}}}
    )
    assert result.ok


def test_unit_is_not_checked_for_null_values(ortho_schema) -> None:
    result = validate_extraction(ortho_schema, {"vital_signs": {"height": {"unit": "m"}}})
    assert result.ok


@pytest.mark.parametrize("score", [0, 6, 10, 7.5])
def test_pain_score_inside_valid_range_is_ok(ortho_schema, score: float) -> None:
    result = validate_extraction(
        ortho_schema, {"pain_score": {"value": score, "evidence": "q", "unit": "score (0-10)"}}
    )
    assert result.ok, result.errors


@pytest.mark.parametrize("score", [11, -1, 10.5, 100])
def test_pain_score_outside_valid_range_is_an_error(ortho_schema, score: float) -> None:
    result = validate_extraction(ortho_schema, {"pain_score": {"value": score, "evidence": "q"}})
    assert not result.ok
    assert result.errors == ["pain_score.value: must be within 0-10"]
    assert result.model is not None  # same as unit errors: the model parsed, the value is bad


def test_null_pain_score_is_not_range_checked(ortho_schema) -> None:
    assert validate_extraction(ortho_schema, {"pain_score": {"value": None}}).ok


def test_unit_and_range_errors_are_reported_together(ortho_schema) -> None:
    result = validate_extraction(
        ortho_schema,
        {
            "pain_score": {"value": 12, "evidence": "q"},
            "vital_signs": {"height": {"value": 1.75, "evidence": "q", "unit": "m"}},
        },
    )
    assert sorted(result.errors) == [
        "pain_score.value: must be within 0-10",
        "vital_signs.height.unit: expected 'cm', got 'm'",
    ]


@pytest.mark.parametrize("secret", ["Somchai Jaidee", "HN1234567"])
def test_errors_never_echo_input_values(ortho_schema, secret: str) -> None:
    result = validate_extraction(ortho_schema, {"age": {"value": secret, "evidence": secret}})
    assert not result.ok
    assert all(secret not in error for error in result.errors)
