"""The compact output format the LLM is asked for, and its expansion to the full shape.

Anthropic's structured outputs allow at most 24 optional and 16 union-typed parameters per
request. The full extraction model (one ``{value, evidence, unit}`` object per field, each
nullable and optional) is far beyond that. So the LLM returns only the fields the transcript
mentions, as a list of ``{path, value, evidence, unit}`` items. Every property is required and
the only union is ``value``, so the request size does not grow with the clinic schema.

A field that is not listed is "not mentioned" and stays ``null`` (design rule 2). Code expands the
list back to the full shape, and ``validate_extraction`` stays the single validator.
"""

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    create_model,
)

from clinvoice.agent.schema_loader import build_extraction_model
from clinvoice.models import ClinicSchema

_STRICT = ConfigDict(extra="forbid")


def build_sparse_model(schema: ClinicSchema) -> type[BaseModel]:
    """Pydantic model for the LLM's structured output (``json_schema`` method)."""
    paths = tuple(spec.path for spec in schema.specs)
    item = create_model(
        "ExtractedField",
        __config__=_STRICT,
        path=(Literal[paths], Field(description="Dotted path of the field, as listed")),  # type: ignore[valid-type]
        value=(
            StrictStr | StrictInt | StrictFloat | StrictBool | list[StrictStr],
            Field(
                description="The value, typed as the field's type (list fields: array of strings)"
            ),
        ),
        evidence=(
            str,
            Field(description="Verbatim quote from the transcript supporting the value"),
        ),
        unit=(
            str,
            Field(description='Unit of the value for number fields; "" for every other field'),
        ),
    )
    return create_model(
        "SparseExtraction",
        __config__=_STRICT,
        fields=(
            list[item],  # type: ignore[valid-type]
            Field(
                description="One entry per field the transcript mentions. Omit all other fields."
            ),
        ),
    )


def expand_sparse(
    schema: ClinicSchema, sparse: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Expand ``{"fields": [...]}`` to the full ``{value, evidence[, unit]}`` shape.

    Returns the expanded dict and structural errors (PHI-safe: they never echo model text).
    The values themselves are checked later by ``validate_extraction``.
    """
    full: dict[str, Any] = build_extraction_model(schema)().model_dump(mode="json")
    errors: list[str] = []

    items = sparse.get("fields")
    if not isinstance(items, list):
        return full, ["fields: expected a list of extracted fields"]

    seen: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            errors.append(f"fields[{index}]: expected an object with path, value, evidence, unit")
            continue
        path = item.get("path")
        spec = schema.get(path) if isinstance(path, str) else None
        if spec is None:
            errors.append(f"fields[{index}].path: not a field of this schema")
            continue
        if spec.path in seen:
            errors.append(f"fields: {spec.path} is listed more than once")
            continue
        seen.add(spec.path)

        holder: Any = full[spec.group] if spec.group else full
        leaf: dict[str, Any] = holder[spec.name]
        leaf["value"] = item.get("value")
        leaf["evidence"] = item.get("evidence") if isinstance(item.get("evidence"), str) else None
        if spec.type == "number":
            unit = item.get("unit")
            leaf["unit"] = unit.strip() or None if isinstance(unit, str) else None
    return full, errors
