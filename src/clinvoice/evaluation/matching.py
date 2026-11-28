"""Deterministic comparison of one expected value with one extracted value.

Both values are non-null here; presence errors (one side ``null``) are decided by the metrics
code. ``None`` means the code cannot decide and the judge is needed.
"""

import math
from datetime import datetime
from typing import Any

from clinvoice.agent.evidence import normalize
from clinvoice.models import FieldSpec

# Identifiers must be exact; a "close enough" patient name or HN is wrong.
IDENTIFIER_FIELDS = ("patient_name", "hn")


def is_judged_field(spec: FieldSpec) -> bool:
    """Free-text fields (string or list without a fixed vocabulary) may need the judge."""
    return (
        spec.type in ("string", "list")
        and spec.allowed_values is None
        and spec.name not in IDENTIFIER_FIELDS
    )


def _parse_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def compare(spec: FieldSpec, expected: Any, actual: Any, *, tolerance: float) -> bool | None:
    """True / False when code can decide, ``None`` when the judge has to."""
    match spec.type:
        case "number":
            if isinstance(actual, bool) or not isinstance(actual, int | float):
                return False
            return math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance + 1e-9)
        case "boolean":
            return actual is expected
        case "datetime":
            parsed = _parse_datetime(actual)
            return parsed is not None and parsed == _parse_datetime(expected)
        case "list":
            if not isinstance(actual, list):
                return False
            if sorted(map(normalize, actual)) == sorted(map(normalize, expected)):
                return True
            # "No allergies" versus a list of allergies is a plain contradiction.
            if not actual or not expected:
                return False
            return None
        case "string":
            if not isinstance(actual, str):
                return False
            if normalize(actual) == normalize(expected):
                return True
            return None if is_judged_field(spec) else False
