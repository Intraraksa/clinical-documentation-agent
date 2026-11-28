"""Shared pydantic types used across pipeline stages.

Kept free of stage-specific imports so that ``speech/``, ``agent/``,
``postprocess/`` and the output writer can all depend on it without depending
on each other.
"""

from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

TranscriptSource = Literal["transcript_file", "audio"]


class Transcript(BaseModel):
    """A single-speaker dictation transcript.

    ``raw`` is exactly what the STT provider (or the transcript file) returned.
    ``clean`` is the lightly preprocessed text and is the only text that
    evidence quotes are verified against.
    """

    model_config = ConfigDict(frozen=True)

    raw: str = Field(min_length=1)
    clean: str = Field(min_length=1)
    source: TranscriptSource


# --------------------------------------------------------------------------- #
# Clinic schema (built by agent/schema_loader.py, consumed by every stage)
# --------------------------------------------------------------------------- #

FieldType = Literal["string", "number", "boolean", "list", "datetime"]
Sex = Literal["male", "female"]


class Bounds(BaseModel):
    """Inclusive numeric bounds. Either side may be open."""

    model_config = ConfigDict(frozen=True)

    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"min ({self.min}) is greater than max ({self.max})")
        return self


class NormalRange(BaseModel):
    """A ``normal_range`` from the clinic JSON. Exactly one form is set.

    * ``bounds``: one range for everybody
    * ``by_sex``: separate ranges for ``male`` / ``female``
    * ``text``: a descriptive, non-numeric range (never auto-compared)
    """

    model_config = ConfigDict(frozen=True)

    bounds: Bounds | None = None
    by_sex: dict[Sex, Bounds] | None = None
    text: str | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> Self:
        set_forms = [f for f in (self.bounds, self.by_sex, self.text) if f is not None]
        if len(set_forms) != 1:
            raise ValueError("normal_range must define exactly one of bounds, by_sex, text")
        return self


class RedFlagRule(BaseModel):
    """Marks a field as a red flag.

    Exactly one trigger is set:

    * ``when``: the value equals this (booleans, strings, exact numbers)
    * ``at_least``: a number field whose value is greater than or equal to this
    """

    model_config = ConfigDict(frozen=True)

    when: bool | int | float | str | None = None
    at_least: float | None = None
    message: str | None = None

    @model_validator(mode="after")
    def _exactly_one_trigger(self) -> Self:
        if (self.when is None) == (self.at_least is None):
            raise ValueError("red_flag must define exactly one of 'when' or 'at_least'")
        return self


class FieldSpec(BaseModel):
    """One extractable field of a clinic schema."""

    model_config = ConfigDict(frozen=True)

    path: str  # "chief_complaint" or "vital_signs.weight"
    name: str
    group: str | None = None
    description: str
    type: FieldType
    unit: str | None = None
    allowed_values: tuple[str, ...] | None = None
    # Accepted values for a number field. Outside it the extraction is invalid (not "abnormal").
    valid_range: Bounds | None = None
    normal_range: NormalRange | None = None
    red_flag: RedFlagRule | None = None


class ClinicSchema(BaseModel):
    """A loaded clinic schema: the contract for extraction."""

    model_config = ConfigDict(frozen=True)

    name: str  # file stem, e.g. "orthopedics"
    clinic: str  # display name from the JSON
    version: str
    note: str | None = None
    specs: tuple[FieldSpec, ...]

    def get(self, path: str) -> FieldSpec | None:
        for spec in self.specs:
            if spec.path == path:
                return spec
        return None

    def find_by_name(self, name: str) -> FieldSpec | None:
        """First field with this leaf name, regardless of group."""
        for spec in self.specs:
            if spec.name == name:
                return spec
        return None


# --------------------------------------------------------------------------- #
# Postprocess results
# --------------------------------------------------------------------------- #


class RangeStatus(StrEnum):
    NORMAL = "normal"
    LOW = "low"
    HIGH = "high"
    UNCHECKED = "unchecked"


class RangeCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: RangeStatus
    reason: str | None = None  # why a check was skipped (status == UNCHECKED)


FlagKind = Literal[
    "out_of_range",
    "range_not_checked",
    "bmi_overridden",
    "red_flag",
    "evidence_unverified",
]


class Flag(BaseModel):
    model_config = ConfigDict(frozen=True)

    field: str
    kind: FlagKind
    message: str
    value: JsonValue = None


class ComputedValue(BaseModel):
    """A number calculated by code, never taken from the LLM."""

    model_config = ConfigDict(frozen=True)

    value: float
    unit: str | None = None
    inputs: tuple[str, ...] = ()


class PostprocessResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    computed: dict[str, ComputedValue] = Field(default_factory=dict)  # keyed by field path
    flags: list[Flag] = Field(default_factory=list)
    red_flags: list[Flag] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Extraction result (agent stage)
# --------------------------------------------------------------------------- #

ExtractionStatus = Literal["ok", "needs_review"]


class ExtractionResult(BaseModel):
    """Outcome of the LLM extraction stage.

    ``fields`` always has the full schema shape (``{value, evidence[, unit]}``
    leaves, groups nested). It is only filled from a validated extraction; when
    ``status`` is ``needs_review`` it is all ``null`` so unvalidated model output
    is never passed downstream. ``errors`` holds PHI-safe validation messages.
    """

    model_config = ConfigDict(frozen=True)

    status: ExtractionStatus
    fields: dict[str, JsonValue]
    errors: list[str] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)  # evidence_unverified flags
    attempts: int = Field(ge=0)


# --------------------------------------------------------------------------- #
# Output document (written by output/writer.py)
# --------------------------------------------------------------------------- #


class OutputDocument(BaseModel):
    """The JSON file written for one dictation (output contract, design rule 7).

    There is no timestamp on purpose: the same input gives a byte-identical file,
    so a re-run overwrites it instead of creating a duplicate. The full transcript
    is not stored; evidence quotes are the only transcript text in the file.
    """

    model_config = ConfigDict(frozen=True)

    run_id: str
    status: ExtractionStatus
    schema_name: str
    schema_version: str
    model: str | None  # LLM id from LLM_MODEL
    source: TranscriptSource
    fields: dict[str, JsonValue]
    computed: dict[str, ComputedValue] = Field(default_factory=dict)
    flags: list[Flag] = Field(default_factory=list)
    red_flags: list[Flag] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
