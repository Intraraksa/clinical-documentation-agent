"""Shared builders for the evaluation tests. No network."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain.messages import AIMessage

from clinvoice.evaluation.dataset import EvalCase, gold_fields
from clinvoice.evaluation.judge import JudgeResult, Verdict
from clinvoice.models import ClinicSchema, Flag, OutputDocument
from clinvoice.postprocess import run_postprocess
from clinvoice.speech.preprocess import to_transcript
from tests.fakes import parsed_response

EVAL_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "eval"


def make_case(expected: dict[str, Any], **kwargs: Any) -> EvalCase:
    return EvalCase(
        case_id="case",
        description="test case",
        transcript_path=EVAL_DIR / "c04_sparse.txt",
        expected=expected,
        **kwargs,
    )


def make_document(
    schema: ClinicSchema,
    actual: dict[str, Any],
    *,
    status: str = "ok",
    dropped: tuple[str, ...] = (),
    errors: tuple[str, ...] = (),
) -> OutputDocument:
    """An output document holding ``actual``; red flags come from the real postprocess."""
    fields = gold_fields(schema, actual)
    return OutputDocument(
        run_id="r",
        status=status,  # type: ignore[arg-type]
        schema_name=schema.name,
        schema_version=schema.version,
        model="test-model",
        source="transcript_file",
        fields=fields,
        red_flags=run_postprocess(schema, fields).red_flags,
        flags=[Flag(field=p, kind="evidence_unverified", message="dropped") for p in dropped],
        errors=list(errors),
    )


def perfect_response(schema: ClinicSchema, case: EvalCase) -> dict[str, Any]:
    """The LLM response that reproduces the ground truth, quoting the whole transcript."""
    clean = to_transcript(case.transcript_path.read_text(encoding="utf-8"), "transcript_file").clean
    payload = gold_fields(schema, case.expected)
    for path in case.expected:
        spec = schema.get(path)
        assert spec is not None
        holder: Any = payload[spec.group] if spec.group else payload
        holder[spec.name]["evidence"] = clean
    return parsed_response(schema, payload)


class FakeJudge:
    """Answers every asked item with ``decide(item)``; ``None`` means no verdict."""

    def __init__(self, decide: Callable[[dict[str, Any]], bool | None] = lambda item: True) -> None:
        self._decide = decide
        self.calls: list[list[dict[str, Any]]] = []

    def invoke(self, input: Any, /) -> Any:
        listed = input[1].content.split("<items>\n")[1].split("\n</items>")[0]
        items = json.loads(listed)
        self.calls.append(items)
        verdicts = [
            Verdict(id=item["id"], reason="because", match=match)
            for item in items
            if (match := self._decide(item)) is not None
        ]
        return {"raw": AIMessage(content=""), "parsed": JudgeResult(verdicts=verdicts)}
