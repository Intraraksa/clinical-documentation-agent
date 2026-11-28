import json
from typing import Any

import pytest

from clinvoice.agent.schema_loader import build_extraction_model
from clinvoice.agent.sparse import build_sparse_model, expand_sparse
from clinvoice.agent.validate import validate_extraction
from clinvoice.models import ClinicSchema
from tests.fakes import load_payload, to_sparse


def _item(path: str, value: Any, evidence: str = "q", unit: str = "") -> dict[str, Any]:
    return {"path": path, "value": value, "evidence": evidence, "unit": unit}


def test_empty_list_expands_to_the_all_null_shape(ortho_schema: ClinicSchema) -> None:
    full, errors = expand_sparse(ortho_schema, {"fields": []})
    assert errors == []
    assert full == build_extraction_model(ortho_schema)().model_dump(mode="json")
    assert validate_extraction(ortho_schema, full).ok


def test_listed_fields_are_placed_at_their_path_and_the_rest_stay_null(
    ortho_schema: ClinicSchema,
) -> None:
    sparse = {
        "fields": [
            _item("chief_complaint", "knee pain", "knee pain"),
            _item("vital_signs.height", 175, "1.75 metres", "cm"),
        ]
    }
    full, errors = expand_sparse(ortho_schema, sparse)
    assert errors == []
    assert full["chief_complaint"] == {"value": "knee pain", "evidence": "knee pain"}
    assert full["vital_signs"]["height"] == {"value": 175, "evidence": "1.75 metres", "unit": "cm"}
    assert full["vital_signs"]["weight"] == {"value": None, "evidence": None, "unit": None}
    assert full["swelling"] == {"value": None, "evidence": None}


def test_unit_is_only_kept_for_number_fields_and_empty_unit_becomes_null(
    ortho_schema: ClinicSchema,
) -> None:
    sparse = {
        "fields": [
            _item("chief_complaint", "knee pain", unit="cm"),  # not a number field
            _item("age", 58, unit=""),
        ]
    }
    full, _ = expand_sparse(ortho_schema, sparse)
    assert "unit" not in full["chief_complaint"]
    assert full["age"]["unit"] is None


def test_explicit_negatives_survive_expansion(ortho_schema: ClinicSchema) -> None:
    sparse = {
        "fields": [_item("allergies", [], "no known drug allergies"), _item("swelling", False)]
    }
    full, errors = expand_sparse(ortho_schema, sparse)
    assert errors == []
    assert full["allergies"]["value"] == []
    assert full["swelling"]["value"] is False


def test_duplicate_path_is_a_structural_error(ortho_schema: ClinicSchema) -> None:
    sparse = {"fields": [_item("age", 58), _item("age", 59)]}
    full, errors = expand_sparse(ortho_schema, sparse)
    assert errors == ["fields: age is listed more than once"]
    assert full["age"]["value"] == 58  # the first entry is kept


@pytest.mark.parametrize(
    ("sparse", "expected"),
    [
        ({}, "fields: expected a list of extracted fields"),
        ({"fields": "age"}, "fields: expected a list of extracted fields"),
        ({"fields": ["age"]}, "fields[0]: expected an object with path, value, evidence, unit"),
        ({"fields": [{"path": "nope", "value": 1}]}, "fields[0].path: not a field of this schema"),
        ({"fields": [{"value": 1}]}, "fields[0].path: not a field of this schema"),
    ],
)
def test_malformed_output_gives_phi_safe_errors(
    ortho_schema: ClinicSchema, sparse: dict[str, Any], expected: str
) -> None:
    _, errors = expand_sparse(ortho_schema, sparse)
    assert errors == [expected]
    assert "nope" not in " ".join(errors)


def test_fixtures_round_trip_through_sparse_and_validate(ortho_schema: ClinicSchema) -> None:
    for name in ("ortho_dictation_01_good", "ortho_dictation_01_hallucinated"):
        payload = load_payload(name)
        full, errors = expand_sparse(ortho_schema, to_sparse(ortho_schema, payload))
        assert errors == []
        assert validate_extraction(ortho_schema, full).ok, name


def test_sparse_model_accepts_valid_output_and_rejects_unknown_paths(
    ortho_schema: ClinicSchema,
) -> None:
    model = build_sparse_model(ortho_schema)
    ok = model.model_validate({"fields": [_item("age", 58, "58 year old", "years")]})
    assert ok.model_dump()["fields"][0]["path"] == "age"
    with pytest.raises(ValueError):
        model.model_validate({"fields": [_item("not_a_field", 1)]})
    with pytest.raises(ValueError):
        model.model_validate({"fields": [], "extra": 1})


def test_sparse_json_schema_respects_the_api_limits_and_does_not_grow_with_the_clinic(
    ortho_schema: ClinicSchema, schemas_dir
) -> None:
    """Anthropic: at most 24 optional and 16 union-typed parameters per request."""
    from clinvoice.agent.schema_loader import load_schema

    def stats(schema: ClinicSchema) -> tuple[int, int]:
        text = json.dumps(build_sparse_model(schema).model_json_schema())
        node = json.loads(text)
        optional = unions = 0

        def walk(obj: Any) -> None:
            nonlocal optional, unions
            if isinstance(obj, dict):
                props = obj.get("properties")
                if isinstance(props, dict):
                    optional += len(set(props) - set(obj.get("required", [])))
                if "anyOf" in obj:
                    unions += 1
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, list):
                for v in obj:
                    walk(v)

        walk(node)
        return optional, unions

    small = stats(load_schema(schemas_dir / "ophthalmology.json"))
    large = stats(ortho_schema)
    assert large == small  # constant size: independent of the number of fields
    assert large[0] == 0  # every property is required
    assert large[1] <= 16
