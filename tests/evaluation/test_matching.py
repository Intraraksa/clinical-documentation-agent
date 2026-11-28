from typing import Any

import pytest

from clinvoice.evaluation.matching import compare, is_judged_field
from clinvoice.models import ClinicSchema


@pytest.mark.parametrize(
    ("path", "expected", "actual", "result"),
    [
        ("age", 58, 58.0, True),
        ("age", 58, 59, False),
        ("age", 1, True, False),  # a boolean is never a number
        ("swelling", False, False, True),
        ("swelling", False, True, False),
        ("swelling", True, 1, False),
        ("affected_side", "left", "Left", True),
        ("affected_side", "left", "right", False),  # fixed vocabulary: never judged
        ("patient_name", "Helen Park", "helen  park", True),
        ("patient_name", "Helen Park", "Helen Parks", False),  # identifiers are never judged
        ("hn", "004512", "4512", False),
        ("interview_datetime", "2026-11-03T10:30:00", "2026-11-03 10:30", True),
        ("interview_datetime", "2026-11-03T10:30:00", "2026-11-03T11:30:00", False),
        ("interview_datetime", "2026-11-03T10:30:00", "tomorrow", False),
        ("chief_complaint", "Knee pain", "knee  pain", True),
        ("chief_complaint", "knee pain", "pain in the knee", None),
        ("allergies", ["aspirin", "sulfa"], ["Sulfa", "aspirin"], True),
        ("allergies", ["aspirin"], ["aspirin allergy"], None),
        ("allergies", [], [], True),
        ("allergies", [], ["penicillin"], False),  # negative contradicted: no judge needed
        ("allergies", ["penicillin"], [], False),
        ("allergies", ["penicillin"], "penicillin", False),
    ],
)
def test_compare(
    ortho_schema: ClinicSchema, path: str, expected: Any, actual: Any, result: bool | None
) -> None:
    spec = ortho_schema.get(path)
    assert spec is not None
    assert compare(spec, expected, actual, tolerance=0.05) is result


def test_number_tolerance_is_inclusive_and_per_call(ortho_schema: ClinicSchema) -> None:
    spec = ortho_schema.get("vital_signs.height")
    assert spec is not None
    assert compare(spec, 175, 175.05, tolerance=0.05) is True
    assert compare(spec, 162.56, 163, tolerance=0.6) is True
    assert compare(spec, 162.56, 163, tolerance=0.05) is False


def test_only_free_text_fields_are_judged(ortho_schema: ClinicSchema) -> None:
    judged = {spec.path for spec in ortho_schema.specs if is_judged_field(spec)}

    assert {"chief_complaint", "allergies", "imaging_results"} <= judged
    assert judged.isdisjoint({"patient_name", "hn", "affected_side", "age", "swelling"})
