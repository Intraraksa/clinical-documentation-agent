"""Deterministic numbers: BMI and normal-range checks. No LLM, no I/O."""

import logging
from collections.abc import Mapping
from typing import Any

from clinvoice.models import (
    Bounds,
    ComputedValue,
    FieldSpec,
    NormalRange,
    RangeCheck,
    RangeStatus,
)

logger = logging.getLogger(__name__)

# Height units we know how to turn into metres.
_HEIGHT_TO_METRES = {"cm": 0.01, "m": 1.0}
# Tolerance when comparing a model-supplied BMI to the computed one.
_BMI_TOLERANCE = 0.05


def leaf_value(extraction: Mapping[str, Any], spec: FieldSpec) -> Any:
    """The extracted ``value`` for a field, or ``None`` if absent."""
    holder: Any = extraction.get(spec.group) if spec.group else extraction
    if not isinstance(holder, Mapping):
        return None
    leaf = holder.get(spec.name)
    if not isinstance(leaf, Mapping):
        return None
    return leaf.get("value")


def as_number(value: Any) -> float | None:
    """``value`` as a float if it is a real number (booleans are not numbers)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def compute_bmi(weight_kg: float, height: float, height_unit: str = "cm") -> float | None:
    """BMI = kg / m^2, rounded to 1 decimal. ``None`` for invalid input."""
    factor = _HEIGHT_TO_METRES.get(height_unit)
    if factor is None or weight_kg <= 0 or height <= 0:
        return None
    metres = height * factor
    return round(weight_kg / (metres * metres), 1)


def check_range(value: float, normal_range: NormalRange, sex: str | None) -> RangeCheck:
    """Compare ``value`` with a normal range (inclusive bounds).

    A sex-specific range is only applied for ``male`` or ``female``. A missing
    or other sex gives ``UNCHECKED``; one sex's range is never applied by default.
    """
    if normal_range.text is not None:
        return RangeCheck(status=RangeStatus.UNCHECKED, reason="non_numeric_range")

    bounds: Bounds | None = normal_range.bounds
    if normal_range.by_sex is not None:
        normalized = sex.strip().lower() if sex else None
        if normalized not in ("male", "female"):
            return RangeCheck(status=RangeStatus.UNCHECKED, reason="sex_required")
        bounds = normal_range.by_sex.get(normalized)  # type: ignore[arg-type]
        if bounds is None:
            return RangeCheck(status=RangeStatus.UNCHECKED, reason="no_range_for_sex")

    if bounds is None:  # pragma: no cover  (NormalRange always has one form)
        return RangeCheck(status=RangeStatus.UNCHECKED, reason="no_range")
    if bounds.min is not None and value < bounds.min:
        return RangeCheck(status=RangeStatus.LOW)
    if bounds.max is not None and value > bounds.max:
        return RangeCheck(status=RangeStatus.HIGH)
    return RangeCheck(status=RangeStatus.NORMAL)


def compute_values(
    specs: tuple[FieldSpec, ...], extraction: Mapping[str, Any]
) -> tuple[dict[str, ComputedValue], list[str]]:
    """Compute derived values. Returns ``(computed, overridden_paths)``.

    BMI is always calculated from weight and height when both are present; any
    BMI the model supplied is ignored and reported in ``overridden_paths`` if it
    differed.
    """
    by_name = {spec.name: spec for spec in specs}
    weight, height, bmi = by_name.get("weight"), by_name.get("height"), by_name.get("bmi")
    computed: dict[str, ComputedValue] = {}
    overridden: list[str] = []
    if weight is None or height is None or bmi is None:
        return computed, overridden

    weight_value = as_number(leaf_value(extraction, weight))
    height_value = as_number(leaf_value(extraction, height))
    if weight_value is None or height_value is None:
        return computed, overridden

    result = compute_bmi(weight_value, height_value, height.unit or "cm")
    if result is None:
        logger.warning("BMI not computed: invalid weight or height")
        return computed, overridden

    computed[bmi.path] = ComputedValue(
        value=result, unit=bmi.unit, inputs=(weight.path, height.path)
    )
    supplied = as_number(leaf_value(extraction, bmi))
    if supplied is not None and abs(supplied - result) > _BMI_TOLERANCE:
        overridden.append(bmi.path)
    return computed, overridden
