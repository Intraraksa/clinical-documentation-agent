"""Load golden eval cases and check them against the clinic schema.

A case file is ``<case_id>.json``::

    {"description": "...", "transcript": "<file, relative to this folder>",
     "expected": {"<field path>": value},
     "optional": ["<field path>"], "tolerances": {"<number field path>": 0.5}}

A field that is not in ``expected`` must come out ``null``. ``false`` and ``[]`` are explicit
negatives. Numbers are in the schema unit. ``optional`` fields may stay ``null``; their expected
value is only used to judge a value the model did fill in.
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from clinvoice.agent.schema_loader import build_extraction_model
from clinvoice.agent.validate import validate_extraction
from clinvoice.models import ClinicSchema

CALIBRATION_FILE = "judge_calibration.json"
DEFAULT_TOLERANCE = 0.05


class DatasetError(Exception):
    """A case file is missing, malformed, or does not fit the clinic schema."""


class _CaseFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    transcript: str
    expected: dict[str, JsonValue]
    optional: tuple[str, ...] = ()
    tolerances: dict[str, float] = Field(default_factory=dict)


class EvalCase(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_id: str
    description: str
    transcript_path: Path
    expected: dict[str, JsonValue]
    optional: frozenset[str] = frozenset()
    tolerances: dict[str, float] = Field(default_factory=dict)

    def tolerance(self, path: str) -> float:
        return self.tolerances.get(path, DEFAULT_TOLERANCE)


def gold_fields(schema: ClinicSchema, expected: Mapping[str, Any]) -> dict[str, Any]:
    """The expected values in the full extraction shape (no evidence), e.g. for postprocess."""
    full: dict[str, Any] = build_extraction_model(schema)().model_dump(mode="json")
    for path, value in expected.items():
        spec = schema.get(path)
        if spec is None:
            raise DatasetError(f"{path}: not a field of schema {schema.name}")
        holder: Any = full[spec.group] if spec.group else full
        holder[spec.name]["value"] = value
        if spec.type == "number":
            holder[spec.name]["unit"] = spec.unit
    return full


def load_case(schema: ClinicSchema, path: Path) -> EvalCase:
    try:
        parsed = _CaseFile.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise DatasetError(f"{path.name}: could not be loaded ({exc})") from exc

    transcript_path = (path.parent / parsed.transcript).resolve()
    if not transcript_path.is_file():
        raise DatasetError(f"{path.name}: transcript {parsed.transcript!r} does not exist")

    for field_path, value in parsed.expected.items():
        if value is None:
            raise DatasetError(f"{path.name}: {field_path}: leave a null field out of 'expected'")
    unknown = [p for p in (*parsed.optional, *parsed.tolerances) if p not in parsed.expected]
    if unknown:
        raise DatasetError(
            f"{path.name}: optional/tolerances must refer to fields in 'expected': {unknown}"
        )
    try:
        result = validate_extraction(schema, gold_fields(schema, parsed.expected))
    except DatasetError as exc:
        raise DatasetError(f"{path.name}: {exc}") from exc
    if not result.ok:
        raise DatasetError(f"{path.name}: expected values do not fit the schema: {result.errors}")

    return EvalCase(
        case_id=path.stem,
        description=parsed.description,
        transcript_path=transcript_path,
        expected=parsed.expected,
        optional=frozenset(parsed.optional),
        tolerances=parsed.tolerances,
    )


def load_cases(schema: ClinicSchema, directory: Path) -> list[EvalCase]:
    """All cases in ``directory``, sorted by file name."""
    paths = sorted(p for p in directory.glob("*.json") if p.name != CALIBRATION_FILE)
    if not paths:
        raise DatasetError(f"no eval cases found in {directory}")
    return [load_case(schema, path) for path in paths]


def case_set_hash(cases: list[EvalCase]) -> str:
    """Identifies the exact ground truth and transcripts behind a report."""
    material = [
        [
            case.case_id,
            case.transcript_path.read_text(encoding="utf-8"),
            json.dumps(case.expected, sort_keys=True),
            sorted(case.optional),
            sorted(case.tolerances.items()),
        ]
        for case in cases
    ]
    return hashlib.sha256(json.dumps(material).encode("utf-8")).hexdigest()[:12]
