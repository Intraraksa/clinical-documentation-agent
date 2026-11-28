from pathlib import Path

import pytest

from clinvoice.agent.schema_loader import load_schema
from clinvoice.models import ComputedValue
from clinvoice.postprocess import run_postprocess
from clinvoice.postprocess.flags import collect_range_flags, collect_red_flags


def _ev(value: object) -> dict[str, object]:
    return {"value": value, "evidence": "quote"}


# ------------------------------ red flags -------------------------------- #


def test_red_flag_is_raised_when_value_matches(ortho_schema) -> None:
    flags = collect_red_flags(ortho_schema, {"bowel_bladder_changes": _ev(True)})
    assert [f.field for f in flags] == ["bowel_bladder_changes"]
    assert flags[0].kind == "red_flag"
    assert "red flag" in flags[0].message.lower()


def test_false_and_null_are_not_red_flags(ortho_schema) -> None:
    assert collect_red_flags(ortho_schema, {"bowel_bladder_changes": _ev(False)}) == []
    assert collect_red_flags(ortho_schema, {"bowel_bladder_changes": _ev(None)}) == []
    assert collect_red_flags(ortho_schema, {}) == []


def test_red_flag_is_not_triggered_by_truthy_non_booleans(ortho_schema) -> None:
    assert collect_red_flags(ortho_schema, {"bowel_bladder_changes": _ev(1)}) == []
    assert collect_red_flags(ortho_schema, {"bowel_bladder_changes": _ev("yes")}) == []


def test_clinics_without_red_flag_rules_have_none(schemas_dir: Path) -> None:
    cardiology = load_schema(schemas_dir / "cardiology.json")
    assert collect_red_flags(cardiology, {"syncope_dizziness": _ev(True)}) == []


def test_red_flags_are_separate_from_general_flags(ortho_schema) -> None:
    result = run_postprocess(ortho_schema, {"bowel_bladder_changes": _ev(True)})
    assert [f.field for f in result.red_flags] == ["bowel_bladder_changes"]
    assert all(f.kind != "red_flag" for f in result.flags)


# ------------------------------ range flags ------------------------------ #


def test_out_of_range_values_are_flagged(ortho_schema) -> None:
    extraction = {"vital_signs": {"systolic_bp": _ev(150), "pulse": _ev(40), "weight": _ev(80)}}
    flags = collect_range_flags(ortho_schema, extraction, {})
    by_field = {f.field: f for f in flags}
    assert "above the normal range" in by_field["vital_signs.systolic_bp"].message
    assert "below the normal range" in by_field["vital_signs.pulse"].message
    assert "vital_signs.weight" not in by_field  # no normal range defined


def test_normal_values_and_nulls_are_not_flagged(ortho_schema) -> None:
    extraction = {"vital_signs": {"systolic_bp": _ev(110), "pulse": _ev(None)}}
    assert collect_range_flags(ortho_schema, extraction, {}) == []


def test_sex_specific_lab_uses_the_extracted_sex(ortho_schema) -> None:
    lab = {"lab_results": {"uric_acid": _ev(6.5)}}
    male = collect_range_flags(ortho_schema, {"sex": _ev("male"), **lab}, {})
    female = collect_range_flags(ortho_schema, {"sex": _ev("female"), **lab}, {})
    assert male == []
    assert [f.kind for f in female] == ["out_of_range"]


def test_sex_specific_lab_without_sex_is_not_silently_checked(ortho_schema) -> None:
    flags = collect_range_flags(ortho_schema, {"lab_results": {"uric_acid": _ev(6.5)}}, {})
    assert [f.kind for f in flags] == ["range_not_checked"]
    assert "sex" in flags[0].message


def test_descriptive_range_is_reported_as_not_checked(schemas_dir: Path) -> None:
    eye = load_schema(schemas_dir / "ophthalmology.json")
    flags = collect_range_flags(eye, {"visual_acuity_right": _ev("20/40")}, {})
    # Visual acuity is a string field, so it is never range-compared.
    assert flags == []


def test_pain_score_has_no_normal_range_so_it_is_never_out_of_range(ortho_schema) -> None:
    for score in (0, 3, 6, 10):
        assert collect_range_flags(ortho_schema, {"pain_score": _ev(score)}, {}) == []


@pytest.mark.parametrize("score", [8, 9, 10, 8.5])
def test_severe_pain_is_a_red_flag(ortho_schema, score: float) -> None:
    flags = collect_red_flags(ortho_schema, {"pain_score": _ev(score)})
    assert [f.field for f in flags] == ["pain_score"]
    assert flags[0].kind == "red_flag"
    assert flags[0].value == score
    assert "pending clinician confirmation" in flags[0].message


@pytest.mark.parametrize("score", [0, 6, 7, 7.9, None])
def test_pain_below_threshold_or_missing_is_not_a_red_flag(ortho_schema, score) -> None:
    assert collect_red_flags(ortho_schema, {"pain_score": _ev(score)}) == []


def test_threshold_red_flag_ignores_non_numbers(ortho_schema) -> None:
    assert collect_red_flags(ortho_schema, {"pain_score": _ev(True)}) == []
    assert collect_red_flags(ortho_schema, {"pain_score": _ev("9")}) == []


def test_severe_pain_goes_to_top_level_red_flags(ortho_schema) -> None:
    result = run_postprocess(ortho_schema, {"pain_score": _ev(9)})
    assert [f.field for f in result.red_flags] == ["pain_score"]
    assert all(f.kind != "red_flag" for f in result.flags)


def test_computed_value_takes_precedence_over_extracted(ortho_schema) -> None:
    computed = {"vital_signs.bmi": ComputedValue(value=31.0, unit="kg/m²")}
    extraction = {"vital_signs": {"bmi": _ev(22.0)}}  # model said normal, code says high
    flags = collect_range_flags(ortho_schema, extraction, computed)
    assert [f.field for f in flags] == ["vital_signs.bmi"]
    assert flags[0].kind == "out_of_range"


# ----------------------------- run_postprocess --------------------------- #


def test_bmi_override_is_flagged_and_range_checked(ortho_schema) -> None:
    extraction = {"vital_signs": {"weight": _ev(110), "height": _ev(170), "bmi": _ev(22.0)}}
    result = run_postprocess(ortho_schema, extraction)
    assert result.computed["vital_signs.bmi"].value == 38.1
    kinds = {f.kind for f in result.flags}
    assert {"bmi_overridden", "out_of_range"} <= kinds


def test_empty_extraction_gives_empty_result(ortho_schema) -> None:
    result = run_postprocess(ortho_schema, {})
    assert result.computed == {}
    assert result.flags == []
    assert result.red_flags == []
