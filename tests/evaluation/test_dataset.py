import json
from pathlib import Path
from typing import Any

import pytest

from clinvoice.evaluation.dataset import (
    CALIBRATION_FILE,
    DatasetError,
    case_set_hash,
    load_case,
    load_cases,
)
from clinvoice.evaluation.judge import load_calibration
from clinvoice.models import ClinicSchema
from tests.evaluation.helpers import EVAL_DIR


def test_all_twelve_cases_load_and_fit_the_schema(ortho_schema: ClinicSchema) -> None:
    cases = load_cases(ortho_schema, EVAL_DIR)

    assert len(cases) == 12
    assert all(case.transcript_path.is_file() for case in cases)
    assert len(case_set_hash(cases)) == 12


def test_cases_cover_negatives_and_red_flags(ortho_schema: ClinicSchema) -> None:
    cases = load_cases(ortho_schema, EVAL_DIR)

    assert any(case.expected.get("swelling") is False for case in cases)
    assert any(case.expected.get("allergies") == [] for case in cases)
    assert any(case.expected.get("bowel_bladder_changes") is True for case in cases)
    assert any(case.expected.get("pain_score", 0) >= 8 for case in cases)  # type: ignore[operator]


def test_calibration_set_has_both_labels_and_known_fields(ortho_schema: ClinicSchema) -> None:
    calibration = load_calibration(EVAL_DIR / CALIBRATION_FILE)

    labels = [pair.label for pair in calibration.pairs]
    assert len(labels) == 20
    assert labels.count(True) >= 8
    assert labels.count(False) >= 8
    assert len({pair.id for pair in calibration.pairs}) == 20
    assert all(ortho_schema.get(pair.field) for pair in calibration.pairs)


def _write(tmp_path: Path, body: dict[str, Any]) -> Path:
    (tmp_path / "t.txt").write_text("knee pain", encoding="utf-8")
    path = tmp_path / "case.json"
    path.write_text(
        json.dumps({"description": "d", "transcript": "t.txt", "expected": {}, **body}),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"expected": {"blood_type": "A"}}, "not a field"),
        ({"expected": {"age": "old"}}, "do not fit the schema"),
        ({"expected": {"affected_side": "up"}}, "do not fit the schema"),
        ({"expected": {"pain_score": 11}}, "do not fit the schema"),
        ({"expected": {"age": None}}, "leave a null field out"),
        ({"expected": {}, "optional": ["age"]}, "must refer to fields"),
        ({"transcript": "missing.txt"}, "does not exist"),
        ({"surprise": 1}, "could not be loaded"),
    ],
)
def test_bad_case_is_rejected(
    ortho_schema: ClinicSchema, tmp_path: Path, body: dict[str, Any], message: str
) -> None:
    with pytest.raises(DatasetError, match=message):
        load_case(ortho_schema, _write(tmp_path, body))


def test_empty_folder_is_an_error(ortho_schema: ClinicSchema, tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="no eval cases"):
        load_cases(ortho_schema, tmp_path)
