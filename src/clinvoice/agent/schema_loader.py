"""Load clinic JSON schemas and build the dynamic extraction model.

Adding a clinic is a new JSON file in ``schemas/`` only. The JSON is the single
source of truth for the prompt, the validation model and the postprocess checks.
"""

import hashlib
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    create_model,
)

from clinvoice.config import CLINIC_NAME_PATTERN
from clinvoice.models import (
    Bounds,
    ClinicSchema,
    FieldSpec,
    FieldType,
    NormalRange,
    RedFlagRule,
)

logger = logging.getLogger(__name__)

_SECTIONS = ("common_fields", "clinic_fields")
_FIELD_TYPES: tuple[str, ...] = get_args(FieldType)
_SEX_KEYS = ("male", "female")


class SchemaError(Exception):
    """The clinic schema is missing, malformed, or not allowed."""


# --------------------------------------------------------------------------- #
# Finding and loading schema files
# --------------------------------------------------------------------------- #


def list_clinics(schemas_dir: Path) -> list[str]:
    """Names of all available clinics (``schemas/<name>.json``), sorted."""
    if not schemas_dir.is_dir():
        return []
    return sorted(
        p.stem for p in schemas_dir.glob("*.json") if re.fullmatch(CLINIC_NAME_PATTERN, p.stem)
    )


def resolve_schema_path(name: str, schemas_dir: Path) -> Path:
    """Map a clinic name (the ``CLINIC`` setting) to its schema file."""
    if not re.fullmatch(CLINIC_NAME_PATTERN, name):
        raise SchemaError(f"invalid clinic name: {name!r}")
    path = schemas_dir / f"{name}.json"
    if not path.is_file():
        available = ", ".join(list_clinics(schemas_dir)) or "none"
        raise SchemaError(f"unknown clinic {name!r}; available clinics: {available}")
    return path


def load_schema(path: Path) -> ClinicSchema:
    """Load and validate one clinic schema file. Fails fast on any problem."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SchemaError(f"schema file could not be read: {path.name}") from exc
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"schema {path.name} is not valid JSON: {exc.msg}") from exc
    if not isinstance(raw, dict):
        raise SchemaError(f"schema {path.name} must be a JSON object")

    clinic = raw.get("clinic")
    if not isinstance(clinic, str) or not clinic.strip():
        raise SchemaError(f"schema {path.name}: 'clinic' must be a non-empty string")

    specs: list[FieldSpec] = []
    top_level_names: set[str] = set()
    for section in _SECTIONS:
        body = raw.get(section)
        if not isinstance(body, dict):
            raise SchemaError(f"schema {path.name}: '{section}' must be an object")
        for key, value in body.items():
            if key in top_level_names:
                raise SchemaError(f"schema {path.name}: duplicate field name {key!r}")
            top_level_names.add(key)
            if not isinstance(value, dict):
                raise SchemaError(f"schema {path.name}: {key!r} must be an object")
            if "type" in value:
                specs.append(_parse_spec(path.name, key, key, None, value))
            else:
                specs.extend(_parse_group(path.name, key, value))

    note = raw.get("_note")
    schema = ClinicSchema(
        name=path.stem,
        clinic=clinic,
        version=_schema_version(raw),
        note=note if isinstance(note, str) else None,
        specs=tuple(specs),
    )
    logger.info("loaded schema %s (%d fields)", schema.name, len(schema.specs))
    return schema


def _schema_version(raw: dict[str, Any]) -> str:
    explicit = raw.get("version")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _parse_group(file: str, group: str, body: dict[str, Any]) -> list[FieldSpec]:
    specs: list[FieldSpec] = []
    for name, value in body.items():
        if not isinstance(value, dict) or "type" not in value:
            raise SchemaError(
                f"schema {file}: {group}.{name} must be a field with a 'type' "
                "(groups can only be nested one level)"
            )
        specs.append(_parse_spec(file, f"{group}.{name}", name, group, value))
    if not specs:
        raise SchemaError(f"schema {file}: group {group!r} has no fields")
    return specs


def _parse_spec(
    file: str, path: str, name: str, group: str | None, body: dict[str, Any]
) -> FieldSpec:
    where = f"schema {file}: {path}"
    field_type = body["type"]
    if field_type not in _FIELD_TYPES:
        raise SchemaError(f"{where}: unknown type {field_type!r}")
    description = body.get("description")
    if not isinstance(description, str) or not description.strip():
        raise SchemaError(f"{where}: 'description' is required")
    unit = body.get("unit")
    if unit is not None and not isinstance(unit, str):
        raise SchemaError(f"{where}: 'unit' must be a string")

    allowed = body.get("allowed_values")
    allowed_values: tuple[str, ...] | None = None
    if allowed is not None:
        if field_type != "string":
            raise SchemaError(f"{where}: 'allowed_values' is only supported on string fields")
        if (
            not isinstance(allowed, list)
            or not allowed
            or not all(isinstance(v, str) for v in allowed)
        ):
            raise SchemaError(f"{where}: 'allowed_values' must be a non-empty list of strings")
        allowed_values = tuple(allowed)

    try:
        normal_range = _parse_normal_range(body.get("normal_range"), field_type)
        valid_range = _parse_valid_range(body.get("valid_range"), field_type)
        red_flag = _parse_red_flag(body.get("red_flag"), field_type)
        return FieldSpec(
            path=path,
            name=name,
            group=group,
            description=description,
            type=field_type,
            unit=unit,
            allowed_values=allowed_values,
            valid_range=valid_range,
            normal_range=normal_range,
            red_flag=red_flag,
        )
    except (ValueError, ValidationError) as exc:
        raise SchemaError(f"{where}: {_first_error(exc)}") from exc


def _first_error(exc: ValueError | ValidationError) -> str:
    if isinstance(exc, ValidationError):
        first = exc.errors()[0]
        return str(first["msg"]).removeprefix("Value error, ")
    return str(exc)


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _parse_bounds(body: object) -> Bounds:
    if not isinstance(body, dict) or not body or not set(body) <= {"min", "max"}:
        raise ValueError("normal_range bounds must use only 'min' and/or 'max'")
    if not all(_is_number(v) for v in body.values()):
        raise ValueError("normal_range min/max must be numbers")
    return Bounds(min=body.get("min"), max=body.get("max"))


def _parse_normal_range(raw: object, field_type: str) -> NormalRange | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return NormalRange(text=raw)
    if field_type != "number":
        raise ValueError("numeric normal_range is only supported on number fields")
    if isinstance(raw, dict) and raw and set(raw) <= set(_SEX_KEYS):
        return NormalRange(by_sex={sex: _parse_bounds(b) for sex, b in raw.items()})
    return NormalRange(bounds=_parse_bounds(raw))


def _parse_valid_range(raw: object, field_type: str) -> Bounds | None:
    if raw is None:
        return None
    if field_type != "number":
        raise ValueError("valid_range is only supported on number fields")
    return _parse_bounds(raw)


def _parse_red_flag(raw: object, field_type: str) -> RedFlagRule | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or not (set(raw) & {"when", "at_least"}):
        raise ValueError("red_flag must be an object with a 'when' or 'at_least' value")
    if not set(raw) <= {"when", "at_least", "message"}:
        raise ValueError("red_flag may only use 'when', 'at_least' and 'message'")
    if "at_least" in raw:
        if field_type != "number":
            raise ValueError("red_flag 'at_least' is only supported on number fields")
        if "when" in raw:
            raise ValueError("red_flag must define exactly one of 'when' or 'at_least'")
        if not _is_number(raw["at_least"]):
            raise ValueError("red_flag 'at_least' must be a number")
    return RedFlagRule(
        when=raw.get("when"), at_least=raw.get("at_least"), message=raw.get("message")
    )


# --------------------------------------------------------------------------- #
# Dynamic extraction model
# --------------------------------------------------------------------------- #

_STRICT = ConfigDict(extra="forbid")


def _value_type(spec: FieldSpec) -> Any:
    """Python type of a field's ``value``. Strict, so "82" is not a number."""
    if spec.allowed_values is not None:
        return Literal[spec.allowed_values]  # type: ignore[valid-type]
    match spec.type:
        case "string":
            return StrictStr
        case "number":
            return StrictInt | StrictFloat
        case "boolean":
            return StrictBool
        case "list":
            return list[StrictStr]
        case "datetime":
            return datetime
    raise SchemaError(f"unsupported type {spec.type!r} for {spec.path}")  # pragma: no cover


def _model_name(path: str) -> str:
    return "".join(part.capitalize() for part in re.split(r"[._]", path)) + "Extraction"


def _leaf_model(spec: FieldSpec) -> type[BaseModel]:
    definitions: dict[str, Any] = {
        "value": (_value_type(spec) | None, Field(default=None, description=spec.description)),
        "evidence": (
            str | None,
            Field(default=None, description="Verbatim quote from the transcript supporting value"),
        ),
    }
    if spec.type == "number":
        definitions["unit"] = (
            str | None,
            Field(default=None, description=f"Unit of value; expected {spec.unit or 'none'}"),
        )
    return create_model(_model_name(spec.path), __config__=_STRICT, **definitions)


def build_extraction_model(schema: ClinicSchema) -> type[BaseModel]:
    """Build the pydantic model the LLM fills in, straight from the schema.

    Every leaf is ``{value, evidence[, unit]}`` and defaults to ``None``, so a
    field the transcript never mentions stays ``null``. Unknown fields are
    rejected, so the LLM cannot invent fields.
    """
    top: dict[str, Any] = {}
    groups: dict[str, dict[str, Any]] = {}
    for spec in schema.specs:
        leaf = _leaf_model(spec)
        entry = (leaf, Field(default_factory=leaf, description=spec.description))
        if spec.group is None:
            top[spec.name] = entry
        else:
            groups.setdefault(spec.group, {})[spec.name] = entry
    for group, members in groups.items():
        group_model = create_model(_model_name(group), __config__=_STRICT, **members)
        top[group] = (group_model, Field(default_factory=group_model))
    return create_model("ClinicExtraction", __config__=_STRICT, **top)
