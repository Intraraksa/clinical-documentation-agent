import pytest

from clinvoice.models import Bounds, NormalRange, RangeStatus
from clinvoice.postprocess.compute import as_number, check_range, compute_bmi, compute_values


def _ev(value: float | str | None) -> dict[str, object]:
    return {"value": value, "evidence": "quote"}


# ------------------------------- BMI ------------------------------------- #


def test_bmi_matches_hand_calculation() -> None:
    # 82 / 1.75^2 = 82 / 3.0625 = 26.775... -> 26.8
    assert compute_bmi(82, 175, "cm") == 26.8
    assert compute_bmi(82, 1.75, "m") == 26.8
    # 70 / 1.70^2 = 24.22... -> 24.2
    assert compute_bmi(70, 170) == 24.2


@pytest.mark.parametrize(
    ("weight", "height", "unit"),
    [(0, 170, "cm"), (-5, 170, "cm"), (70, 0, "cm"), (70, -1, "cm"), (70, 170, "inch")],
)
def test_bmi_rejects_invalid_input(weight: float, height: float, unit: str) -> None:
    assert compute_bmi(weight, height, unit) is None


def test_compute_values_uses_weight_and_height(ortho_schema) -> None:
    extraction = {"vital_signs": {"weight": _ev(82), "height": _ev(175)}}
    computed, overridden = compute_values(ortho_schema.specs, extraction)
    assert computed["vital_signs.bmi"].value == 26.8
    assert computed["vital_signs.bmi"].unit == "kg/m²"
    assert computed["vital_signs.bmi"].inputs == ("vital_signs.weight", "vital_signs.height")
    assert overridden == []


def test_model_supplied_bmi_is_replaced_and_reported(ortho_schema) -> None:
    extraction = {"vital_signs": {"weight": _ev(82), "height": _ev(175), "bmi": _ev(30.0)}}
    computed, overridden = compute_values(ortho_schema.specs, extraction)
    assert computed["vital_signs.bmi"].value == 26.8
    assert overridden == ["vital_signs.bmi"]


def test_matching_model_bmi_is_not_reported(ortho_schema) -> None:
    extraction = {"vital_signs": {"weight": _ev(82), "height": _ev(175), "bmi": _ev(26.8)}}
    _, overridden = compute_values(ortho_schema.specs, extraction)
    assert overridden == []


@pytest.mark.parametrize(
    "vitals",
    [{"weight": _ev(82)}, {"height": _ev(175)}, {"weight": _ev(82), "height": _ev(None)}, {}],
)
def test_missing_input_means_no_bmi_and_no_crash(ortho_schema, vitals) -> None:
    computed, overridden = compute_values(ortho_schema.specs, {"vital_signs": vitals})
    assert computed == {}
    assert overridden == []


def test_missing_vital_signs_group_is_fine(ortho_schema) -> None:
    assert compute_values(ortho_schema.specs, {}) == ({}, [])


def test_non_numeric_inputs_are_ignored(ortho_schema) -> None:
    extraction = {"vital_signs": {"weight": _ev("heavy"), "height": _ev(175)}}
    assert compute_values(ortho_schema.specs, extraction) == ({}, [])


def test_as_number() -> None:
    assert as_number(5) == 5.0
    assert as_number(5.5) == 5.5
    assert as_number(True) is None
    assert as_number("5") is None
    assert as_number(None) is None


# ----------------------------- ranges ------------------------------------ #

_BP = NormalRange(bounds=Bounds(min=90, max=120))
_URIC = NormalRange(by_sex={"male": Bounds(min=3.4, max=7.0), "female": Bounds(min=2.4, max=6.0)})
_ESR = NormalRange(by_sex={"male": Bounds(max=15), "female": Bounds(max=20)})


@pytest.mark.parametrize(
    ("value", "status"),
    [
        (89.9, RangeStatus.LOW),
        (90, RangeStatus.NORMAL),  # lower boundary is inclusive
        (105, RangeStatus.NORMAL),
        (120, RangeStatus.NORMAL),  # upper boundary is inclusive
        (120.1, RangeStatus.HIGH),
    ],
)
def test_bounds(value: float, status: RangeStatus) -> None:
    assert check_range(value, _BP, None).status == status


def test_open_ended_ranges() -> None:
    assert check_range(250, NormalRange(bounds=Bounds(max=200)), None).status == RangeStatus.HIGH
    assert check_range(0, NormalRange(bounds=Bounds(max=200)), None).status == RangeStatus.NORMAL
    assert check_range(35, NormalRange(bounds=Bounds(min=40)), None).status == RangeStatus.LOW


def test_sex_specific_range_uses_the_patients_sex() -> None:
    # 6.5 mg/dL: normal for a man (<= 7.0) but high for a woman (<= 6.0).
    assert check_range(6.5, _URIC, "male").status == RangeStatus.NORMAL
    assert check_range(6.5, _URIC, "female").status == RangeStatus.HIGH
    assert check_range(17, _ESR, "male").status == RangeStatus.HIGH
    assert check_range(17, _ESR, "female").status == RangeStatus.NORMAL


def test_sex_is_case_insensitive() -> None:
    assert check_range(6.5, _URIC, " Female ").status == RangeStatus.HIGH


@pytest.mark.parametrize("sex", [None, "", "other", "unknown"])
def test_missing_sex_never_applies_one_gender_range(sex: str | None) -> None:
    # 6.5 would be NORMAL with the male range and HIGH with the female range.
    result = check_range(6.5, _URIC, sex)
    assert result.status == RangeStatus.UNCHECKED
    assert result.reason == "sex_required"


def test_sex_range_without_that_sex_is_unchecked() -> None:
    only_male = NormalRange(by_sex={"male": Bounds(max=7.0)})
    result = check_range(5, only_male, "female")
    assert result.status == RangeStatus.UNCHECKED
    assert result.reason == "no_range_for_sex"


def test_text_range_is_never_compared() -> None:
    result = check_range(1, NormalRange(text="20/20 (6/6)"), "male")
    assert result.status == RangeStatus.UNCHECKED
    assert result.reason == "non_numeric_range"
