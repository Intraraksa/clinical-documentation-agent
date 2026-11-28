"""Validate an extraction against the clinic schema (type, allowed_values, unit).

Pure and offline. Errors are short strings meant to be fed back to the LLM by
the retry loop in Phase 3.
"""

import logging
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from clinvoice.agent.schema_loader import build_extraction_model
from clinvoice.models import Bounds, ClinicSchema

logger = logging.getLogger(__name__)


class ValidationResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    ok: bool
    errors: list[str]
    model: BaseModel | None = None


def _format_loc(loc: tuple[int | str, ...]) -> str:
    return ".".join(str(part) for part in loc) or "<root>"


def _pydantic_errors(exc: ValidationError) -> list[str]:
    # Only location and message: never echo input values (they may be PHI).
    return [f"{_format_loc(err['loc'])}: {err['msg']}" for err in exc.errors()]


def _unit_errors(schema: ClinicSchema, model: BaseModel) -> list[str]:
    errors: list[str] = []
    for spec in schema.specs:
        if spec.type != "number" or spec.unit is None:
            continue
        holder: Any = getattr(model, spec.group) if spec.group else model
        leaf: Any = getattr(holder, spec.name)
        if leaf.value is None or leaf.unit is None:
            continue
        if leaf.unit.strip() != spec.unit:
            errors.append(f"{spec.path}.unit: expected {spec.unit!r}, got {leaf.unit.strip()!r}")
    return errors


def _range_errors(schema: ClinicSchema, model: BaseModel) -> list[str]:
    """Values outside a field's ``valid_range`` are invalid (not merely abnormal)."""
    errors: list[str] = []
    for spec in schema.specs:
        if spec.type != "number" or spec.valid_range is None:
            continue
        holder: Any = getattr(model, spec.group) if spec.group else model
        value: Any = getattr(holder, spec.name).value
        if value is None:
            continue
        low, high = spec.valid_range.min, spec.valid_range.max
        if (low is not None and value < low) or (high is not None and value > high):
            # The bad value itself is not echoed (it may be PHI).
            errors.append(f"{spec.path}.value: must be within {_describe(spec.valid_range)}")
    return errors


def _describe(bounds: Bounds) -> str:
    if bounds.min is not None and bounds.max is not None:
        return f"{bounds.min:g}-{bounds.max:g}"
    if bounds.min is not None:
        return f">= {bounds.min:g}"
    return f"<= {bounds.max:g}"


def validate_extraction(schema: ClinicSchema, data: Mapping[str, Any]) -> ValidationResult:
    """Check ``data`` against the schema. ``ok`` is False if there is any error."""
    extraction_model = build_extraction_model(schema)
    try:
        model = extraction_model.model_validate(dict(data))
    except ValidationError as exc:
        errors = _pydantic_errors(exc)
        logger.info("extraction failed validation (%d errors)", len(errors))
        return ValidationResult(ok=False, errors=errors)

    errors = [*_unit_errors(schema, model), *_range_errors(schema, model)]
    if errors:
        logger.info("extraction failed unit/range checks (%d errors)", len(errors))
        return ValidationResult(ok=False, errors=errors, model=model)
    return ValidationResult(ok=True, errors=[], model=model)
