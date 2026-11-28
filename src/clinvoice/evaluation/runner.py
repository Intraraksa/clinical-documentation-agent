"""Run every case through the real pipeline and score the written JSON."""

import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from clinvoice.agent.extractor import StructuredLLM
from clinvoice.config import Settings
from clinvoice.evaluation.dataset import EvalCase, case_set_hash
from clinvoice.evaluation.judge import (
    CalibrationResult,
    CalibrationSet,
    judge_items,
    judge_model_id,
    run_calibration,
)
from clinvoice.evaluation.metrics import (
    CaseScore,
    Metrics,
    aggregate,
    case_status,
    pending_judgements,
    score_case,
)
from clinvoice.graph import RunContext, run_pipeline
from clinvoice.models import ClinicSchema, OutputDocument
from clinvoice.speech.preprocess import to_transcript
from clinvoice.speech.stt import MockSttProvider, read_transcript_file

logger = logging.getLogger(__name__)


class EvalConfig(BaseModel):
    model: str | None
    judge_model: str | None
    schema_name: str
    schema_version: str
    case_count: int
    case_set: str
    runs: int


class EvalReport(BaseModel):
    config: EvalConfig
    metrics: Metrics
    calibration: CalibrationResult | None
    cases: list[CaseScore]

    @property
    def complete(self) -> bool:
        """Every case was scored: no API failures."""
        return all(case.status != "error" for case in self.cases)


class _CountingLLM:
    """Counts extraction calls, so retries show up in the report."""

    def __init__(self, inner: StructuredLLM) -> None:
        self._inner = inner
        self.calls = 0

    def invoke(self, input: Any, /) -> Any:
        self.calls += 1
        return self._inner.invoke(input)


def run_case(
    case: EvalCase,
    *,
    schema: ClinicSchema,
    settings: Settings,
    llm: StructuredLLM,
    judge: StructuredLLM,
    output_dir: Path,
    run: int = 1,
) -> CaseScore:
    counting = _CountingLLM(llm)
    context = RunContext(
        schema=schema,
        settings=settings,
        stt=MockSttProvider(),
        llm=counting,
        output_dir=output_dir,
    )
    path = run_pipeline(context, transcript_path=case.transcript_path)
    document = OutputDocument.model_validate_json(path.read_text(encoding="utf-8"))

    verdicts = {}
    if case_status(document) != "error":
        raw = read_transcript_file(case.transcript_path)
        transcript = to_transcript(raw, "transcript_file").clean
        verdicts = judge_items(judge, pending_judgements(schema, case, document), transcript)
    return score_case(schema, case, document, verdicts, llm_calls=counting.calls, run=run)


def run_eval(
    cases: list[EvalCase],
    *,
    schema: ClinicSchema,
    settings: Settings,
    llm: StructuredLLM,
    judge: StructuredLLM,
    output_dir: Path,
    calibration: CalibrationSet | None = None,
    runs: int = 1,
) -> EvalReport:
    """Pipeline outputs go to ``output_dir/outputs/run<N>/``."""
    calibration_result = (
        run_calibration(judge, schema, calibration) if calibration is not None else None
    )
    scores: list[CaseScore] = []
    for run in range(1, runs + 1):
        for case in cases:
            logger.info("eval case %s (run %d/%d)", case.case_id, run, runs)
            scores.append(
                run_case(
                    case,
                    schema=schema,
                    settings=settings,
                    llm=llm,
                    judge=judge,
                    output_dir=output_dir / "outputs" / f"run{run}",
                    run=run,
                )
            )
    return EvalReport(
        config=EvalConfig(
            model=settings.llm_model,
            judge_model=judge_model_id(settings),
            schema_name=schema.name,
            schema_version=schema.version,
            case_count=len(cases),
            case_set=case_set_hash(cases),
            runs=runs,
        ),
        metrics=aggregate(scores),
        calibration=calibration_result,
        cases=scores,
    )
