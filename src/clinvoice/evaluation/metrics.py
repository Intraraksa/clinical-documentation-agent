"""Score extraction outputs against ground truth. Pure and deterministic.

Per field the outcome is one of:

* ``tp``: expected a value, got a matching one
* ``tn``: expected ``null``, got ``null``
* ``fp``: expected ``null``, got a value (or a wrong value in an optional field)
* ``fn``: expected a value, got ``null``
* ``wrong``: both have a value but they do not match (counts against precision and recall)
* ``unjudged``: the judge gave no verdict; excluded from the rates
* ``skipped``: not scored (optional field left empty or filled correctly; or a blank field of a
  ``needs_review`` output, which the model never produced)
"""

from collections import Counter
from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, JsonValue, computed_field

from clinvoice.evaluation.dataset import EvalCase, gold_fields
from clinvoice.evaluation.judge import JudgeItem, Verdict
from clinvoice.evaluation.matching import compare, is_judged_field
from clinvoice.models import ClinicSchema, FieldSpec, OutputDocument
from clinvoice.postprocess import run_postprocess
from clinvoice.postprocess.compute import leaf_value

CaseStatus = Literal["ok", "needs_review", "error"]

_LLM_FAILURE_PREFIX = "llm_call_failed"


class Outcome(StrEnum):
    TP = "tp"
    TN = "tn"
    FP = "fp"
    FN = "fn"
    WRONG = "wrong"
    UNJUDGED = "unjudged"
    SKIPPED = "skipped"


class FieldScore(BaseModel):
    path: str
    free_text: bool
    outcome: Outcome
    expected: JsonValue = None
    actual: JsonValue = None
    reason: str | None = None  # judge's reason, when the judge decided


class CaseScore(BaseModel):
    case_id: str
    run: int = 1
    status: CaseStatus
    fields: list[FieldScore] = Field(default_factory=list)
    dropped: list[str] = Field(default_factory=list)  # nulled by the evidence check
    unsupported: list[str] = Field(default_factory=list)  # value where none was expected
    predicted: int = 0  # non-null values in the output
    negatives_expected: int = 0
    negatives_kept: int = 0
    red_flags_expected: list[str] = Field(default_factory=list)
    red_flags_found: list[str] = Field(default_factory=list)
    llm_calls: int = 0
    errors: list[str] = Field(default_factory=list)


class Ratio(BaseModel):
    numerator: int
    denominator: int

    @computed_field
    @property
    def value(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None


class Counts(BaseModel):
    tp: int = 0
    tn: int = 0
    fp: int = 0
    fn: int = 0
    wrong: int = 0
    unjudged: int = 0

    @computed_field
    @property
    def precision(self) -> float | None:
        total = self.tp + self.wrong + self.fp
        return self.tp / total if total else None

    @computed_field
    @property
    def recall(self) -> float | None:
        total = self.tp + self.wrong + self.fn
        return self.tp / total if total else None

    @computed_field
    @property
    def accuracy(self) -> float | None:
        total = self.tp + self.tn + self.fp + self.fn + self.wrong
        return (self.tp + self.tn) / total if total else None


class Metrics(BaseModel):
    overall: Counts
    exact_fields: Counts  # compared by code only
    free_text_fields: Counts  # may involve the judge
    per_field: dict[str, Counts]
    hallucination_rate: Ratio
    unsupported_value_rate: Ratio
    unmentioned_stayed_null: Ratio
    negatives_kept: Ratio
    red_flag_recall: Ratio
    red_flag_precision: Ratio
    statuses: dict[str, int]
    llm_calls: int


def _is_negative(value: Any) -> bool:
    return value is False or value == []


def _scored_pairs(
    schema: ClinicSchema, case: EvalCase, document: OutputDocument
) -> list[tuple[FieldSpec, Any, Any]]:
    return [
        (spec, case.expected.get(spec.path), leaf_value(document.fields, spec))
        for spec in schema.specs
    ]


def pending_judgements(
    schema: ClinicSchema, case: EvalCase, document: OutputDocument
) -> list[JudgeItem]:
    """The free-text pairs that code cannot decide."""
    items: list[JudgeItem] = []
    for spec, expected, actual in _scored_pairs(schema, case, document):
        if expected is None or actual is None:
            continue
        if compare(spec, expected, actual, tolerance=case.tolerance(spec.path)) is None:
            items.append(
                JudgeItem(
                    id=spec.path,
                    description=spec.description,
                    reference=expected,
                    predicted=actual,
                    partial_ok=spec.path in case.optional,
                )
            )
    return items


def case_status(document: OutputDocument) -> CaseStatus:
    """``error`` means the API call failed: the case says nothing about the model."""
    if any(error.startswith(_LLM_FAILURE_PREFIX) for error in document.errors):
        return "error"
    return document.status


def score_case(
    schema: ClinicSchema,
    case: EvalCase,
    document: OutputDocument,
    verdicts: Mapping[str, Verdict],
    *,
    llm_calls: int = 0,
    run: int = 1,
) -> CaseScore:
    status = case_status(document)
    score = CaseScore(
        case_id=case.case_id,
        run=run,
        status=status,
        llm_calls=llm_calls,
        errors=list(document.errors),
    )
    if status == "error":
        return score

    for spec, expected, actual in _scored_pairs(schema, case, document):
        optional = spec.path in case.optional
        reason: str | None = None
        if actual is not None:
            score.predicted += 1
            if expected is None:
                score.unsupported.append(spec.path)

        if expected is None:
            if actual is not None:
                outcome = Outcome.FP
            else:
                outcome = Outcome.TN if status == "ok" else Outcome.SKIPPED
        elif actual is None:
            outcome = Outcome.SKIPPED if optional else Outcome.FN
        else:
            matched = compare(spec, expected, actual, tolerance=case.tolerance(spec.path))
            if matched is None and (verdict := verdicts.get(spec.path)) is not None:
                matched, reason = verdict.match, verdict.reason
            if matched is None:
                outcome = Outcome.UNJUDGED
            elif optional:
                outcome = Outcome.SKIPPED if matched else Outcome.FP
            else:
                outcome = Outcome.TP if matched else Outcome.WRONG

        if not optional and _is_negative(expected):
            score.negatives_expected += 1
            score.negatives_kept += actual == expected and type(actual) is type(expected)

        score.fields.append(
            FieldScore(
                path=spec.path,
                free_text=is_judged_field(spec),
                outcome=outcome,
                expected=expected,
                actual=actual,
                reason=reason,
            )
        )

    score.dropped = [f.field for f in document.flags if f.kind == "evidence_unverified"]
    expected_red = run_postprocess(schema, gold_fields(schema, case.expected)).red_flags
    score.red_flags_expected = [flag.field for flag in expected_red]
    score.red_flags_found = [flag.field for flag in document.red_flags]
    return score


def _counts(scores: list[FieldScore]) -> Counts:
    tally = Counter(score.outcome for score in scores)
    return Counts(**{name: tally[Outcome(name)] for name in Counts.model_fields})


def aggregate(cases: list[CaseScore]) -> Metrics:
    """Pool all cases (and runs). Cases with ``error`` status only appear in the status counts."""
    scored = [case for case in cases if case.status != "error"]
    fields = [field for case in scored for field in case.fields]

    by_path: dict[str, list[FieldScore]] = {}
    for field in fields:
        by_path.setdefault(field.path, []).append(field)

    dropped = sum(len(case.dropped) for case in scored)
    predicted = sum(case.predicted for case in scored)
    # Fields of an ok output where nothing was expected: did they stay null?
    nulls = [
        field
        for case in scored
        if case.status == "ok"
        for field in case.fields
        if field.expected is None
    ]
    red_hits = sum(len(set(c.red_flags_expected) & set(c.red_flags_found)) for c in scored)

    return Metrics(
        overall=_counts(fields),
        exact_fields=_counts([f for f in fields if not f.free_text]),
        free_text_fields=_counts([f for f in fields if f.free_text]),
        per_field={path: _counts(items) for path, items in by_path.items()},
        # Before verification the model produced the kept values plus the dropped ones.
        hallucination_rate=Ratio(numerator=dropped, denominator=predicted + dropped),
        unsupported_value_rate=Ratio(
            numerator=sum(len(case.unsupported) for case in scored), denominator=predicted
        ),
        unmentioned_stayed_null=Ratio(
            numerator=sum(f.actual is None for f in nulls), denominator=len(nulls)
        ),
        negatives_kept=Ratio(
            numerator=sum(case.negatives_kept for case in scored),
            denominator=sum(case.negatives_expected for case in scored),
        ),
        red_flag_recall=Ratio(
            numerator=red_hits, denominator=sum(len(c.red_flags_expected) for c in scored)
        ),
        red_flag_precision=Ratio(
            numerator=red_hits, denominator=sum(len(c.red_flags_found) for c in scored)
        ),
        statuses=dict(Counter(case.status for case in cases)),
        llm_calls=sum(case.llm_calls for case in cases),
    )
