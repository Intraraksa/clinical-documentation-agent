import pytest

from clinvoice.evaluation.judge import Verdict
from clinvoice.evaluation.metrics import (
    CaseScore,
    Outcome,
    aggregate,
    pending_judgements,
    score_case,
)
from clinvoice.models import ClinicSchema
from tests.evaluation.helpers import make_case, make_document


def _outcomes(score: CaseScore) -> dict[str, Outcome]:
    return {f.path: f.outcome for f in score.fields if f.outcome != Outcome.TN}


def test_hand_computed_metrics(ortho_schema: ClinicSchema) -> None:
    case = make_case(
        {
            "age": 58,  # right
            "sex": "male",  # wrong
            "duration": "three weeks",  # missed
            "swelling": False,  # negative collapsed to null
            "allergies": [],  # negative kept
            "bowel_bladder_changes": True,  # red flag found
        }
    )
    document = make_document(
        ortho_schema,
        {
            "age": 58,
            "sex": "female",
            "allergies": [],
            "bowel_bladder_changes": True,
            "pain_score": 9,  # invented, and raises a false red flag
        },
        dropped=("hn",),
    )

    score = score_case(ortho_schema, case, document, {}, llm_calls=2)
    metrics = aggregate([score])

    assert _outcomes(score) == {
        "age": Outcome.TP,
        "sex": Outcome.WRONG,
        "duration": Outcome.FN,
        "swelling": Outcome.FN,
        "allergies": Outcome.TP,
        "bowel_bladder_changes": Outcome.TP,
        "pain_score": Outcome.FP,
    }
    total = len(ortho_schema.specs)
    counts = metrics.overall
    assert (counts.tp, counts.wrong, counts.fn, counts.fp) == (3, 1, 2, 1)
    assert counts.tn == total - 7
    assert counts.precision == pytest.approx(3 / 5)
    assert counts.recall == pytest.approx(3 / 6)
    assert counts.accuracy == pytest.approx((3 + total - 7) / total)
    # 5 values in the output plus 1 dropped before it.
    assert (metrics.hallucination_rate.numerator, metrics.hallucination_rate.denominator) == (1, 6)
    assert metrics.unsupported_value_rate.value == pytest.approx(1 / 5)
    assert metrics.unmentioned_stayed_null.numerator == total - 7
    assert metrics.unmentioned_stayed_null.denominator == total - 6
    assert metrics.negatives_kept.value == pytest.approx(0.5)
    assert metrics.red_flag_recall.value == 1.0
    assert metrics.red_flag_precision.value == pytest.approx(0.5)
    assert metrics.llm_calls == 2
    assert metrics.per_field["sex"].wrong == 1


def test_free_text_goes_to_the_judge_and_missing_verdict_is_unjudged(
    ortho_schema: ClinicSchema,
) -> None:
    case = make_case(
        {"chief_complaint": "knee pain", "duration": "one week", "walking_aid": "cane"}
    )
    document = make_document(
        ortho_schema,
        {
            "chief_complaint": "pain in knee",
            "duration": "a week",
            "walking_aid": "uses a cane",
        },
    )

    pending = pending_judgements(ortho_schema, case, document)
    assert {item.id for item in pending} == {"chief_complaint", "duration", "walking_aid"}

    verdicts = {
        "chief_complaint": Verdict(id="chief_complaint", reason="same", match=True),
        "duration": Verdict(id="duration", reason="differs", match=False),
    }
    score = score_case(ortho_schema, case, document, verdicts)
    metrics = aggregate([score])

    assert _outcomes(score) == {
        "chief_complaint": Outcome.TP,
        "duration": Outcome.WRONG,
        "walking_aid": Outcome.UNJUDGED,
    }
    assert metrics.free_text_fields.unjudged == 1
    assert metrics.overall.precision == pytest.approx(0.5)  # unjudged is not counted
    assert next(f for f in score.fields if f.path == "duration").reason == "differs"


def test_optional_fields(ortho_schema: ClinicSchema) -> None:
    expected = {"present_illness": "knee pain", "pain_character": "dull", "duration": "a week"}
    case = make_case(expected, optional=frozenset(expected))
    # one left empty, one filled correctly, one filled wrongly
    document = make_document(ortho_schema, {"pain_character": "dull", "duration": "a year"})
    verdicts = {"duration": Verdict(id="duration", reason="", match=False)}

    pending = pending_judgements(ortho_schema, case, document)
    score = score_case(ortho_schema, case, document, verdicts)

    assert [item.partial_ok for item in pending] == [True]
    assert _outcomes(score) == {
        "present_illness": Outcome.SKIPPED,
        "pain_character": Outcome.SKIPPED,
        "duration": Outcome.FP,
    }
    assert score.unsupported == []  # the field was expected to be possible


def test_needs_review_counts_misses_but_gives_no_credit_for_blanks(
    ortho_schema: ClinicSchema,
) -> None:
    case = make_case({"age": 58, "swelling": False, "bowel_bladder_changes": True})
    document = make_document(ortho_schema, {}, status="needs_review", errors=("age: bad",))

    metrics = aggregate([score_case(ortho_schema, case, document, {})])

    assert metrics.overall.fn == 3
    assert metrics.overall.tn == 0
    assert metrics.unmentioned_stayed_null.value is None
    assert metrics.negatives_kept.value == 0.0
    assert metrics.red_flag_recall.value == 0.0
    assert metrics.statuses == {"needs_review": 1}


def test_api_failure_is_excluded_from_the_metrics(ortho_schema: ClinicSchema) -> None:
    case = make_case({"age": 58})
    document = make_document(
        ortho_schema, {}, status="needs_review", errors=("llm_call_failed: Timeout",)
    )

    score = score_case(ortho_schema, case, document, {}, llm_calls=1)
    metrics = aggregate([score])

    assert score.status == "error"
    assert metrics.overall.fn == 0
    assert metrics.overall.precision is None
    assert metrics.statuses == {"error": 1}
