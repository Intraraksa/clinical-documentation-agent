"""Flags: out-of-range markers and red flags. Deterministic, no LLM."""

import logging
from collections.abc import Mapping
from typing import Any

from clinvoice.models import (
    ClinicSchema,
    ComputedValue,
    FieldSpec,
    Flag,
    RangeStatus,
    RedFlagRule,
)
from clinvoice.postprocess.compute import as_number, check_range, leaf_value

logger = logging.getLogger(__name__)

_UNCHECKED_TEXT = {
    "sex_required": "sex is missing or not male/female, so a sex-specific range was not applied",
    "no_range_for_sex": "no normal range is defined for this sex",
    "non_numeric_range": "the normal range is descriptive and is not compared automatically",
}


def _same_value(actual: Any, expected: Any) -> bool:
    """Equality that does not treat ``True == 1`` as a match."""
    return type(actual) is type(expected) and actual == expected


def _is_red_flag(rule: RedFlagRule, value: Any) -> bool:
    if rule.at_least is not None:
        number = as_number(value)  # bool and non-numeric values are never numbers
        return number is not None and number >= rule.at_least
    return _same_value(value, rule.when)


def collect_red_flags(schema: ClinicSchema, extraction: Mapping[str, Any]) -> list[Flag]:
    """Fields whose value matches the schema's ``red_flag`` rule (``when`` or ``at_least``)."""
    flags: list[Flag] = []
    for spec in schema.specs:
        if spec.red_flag is None:
            continue
        value = leaf_value(extraction, spec)
        if value is not None and _is_red_flag(spec.red_flag, value):
            message = spec.red_flag.message or f"Red flag: {spec.description}"
            flags.append(Flag(field=spec.path, kind="red_flag", message=message, value=value))
    return flags


def _range_flag(spec: FieldSpec, value: float, sex: str | None) -> Flag | None:
    if spec.normal_range is None:
        return None
    result = check_range(value, spec.normal_range, sex)
    unit = f" {spec.unit}" if spec.unit else ""
    if result.status in (RangeStatus.LOW, RangeStatus.HIGH):
        direction = "below" if result.status == RangeStatus.LOW else "above"
        return Flag(
            field=spec.path,
            kind="out_of_range",
            message=f"{spec.path} {value:g}{unit} is {direction} the normal range",
            value=value,
        )
    if result.status == RangeStatus.UNCHECKED:
        reason = _UNCHECKED_TEXT.get(result.reason or "", "range could not be checked")
        return Flag(
            field=spec.path,
            kind="range_not_checked",
            message=f"{spec.path}: {reason}",
            value=value,
        )
    return None


def collect_range_flags(
    schema: ClinicSchema,
    extraction: Mapping[str, Any],
    computed: Mapping[str, ComputedValue],
) -> list[Flag]:
    """Range flags for every numeric field that has a value and a normal range.

    Computed values (for example BMI) take precedence over extracted ones.
    """
    sex_spec = schema.get("sex")
    sex_value = leaf_value(extraction, sex_spec) if sex_spec else None
    sex = sex_value if isinstance(sex_value, str) else None

    flags: list[Flag] = []
    for spec in schema.specs:
        if spec.type != "number" or spec.normal_range is None:
            continue
        done = computed.get(spec.path)
        value = done.value if done is not None else as_number(leaf_value(extraction, spec))
        if value is None:
            continue
        flag = _range_flag(spec, value, sex)
        if flag is not None:
            flags.append(flag)
    return flags
