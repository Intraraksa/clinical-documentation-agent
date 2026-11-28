"""Live Phase 5 eval over all golden cases. Opt-in: ``uv run pytest -m eval -s``.

Report only: there are no score thresholds yet. It fails only if a case could not be scored.
Costs money (one extraction and at most one judge call per case, plus one calibration call).
"""

from datetime import datetime
from pathlib import Path

import pytest

from clinvoice.agent.extractor import build_llm
from clinvoice.config import load_settings
from clinvoice.evaluation.dataset import CALIBRATION_FILE, load_cases
from clinvoice.evaluation.judge import build_judge_llm, load_calibration
from clinvoice.evaluation.report import summary_lines, write_report
from clinvoice.evaluation.runner import run_eval
from clinvoice.models import ClinicSchema

pytestmark = pytest.mark.eval

REPO_ROOT = Path(__file__).resolve().parents[2]
CASES_DIR = REPO_ROOT / "tests" / "fixtures" / "eval"


def test_live_extraction_eval(ortho_schema: ClinicSchema) -> None:
    settings = load_settings()
    if not settings.llm_model or settings.anthropic_api_key is None:
        pytest.skip("LLM_MODEL and ANTHROPIC_API_KEY are needed for live tests")
    cases = load_cases(ortho_schema, CASES_DIR)
    output_dir = REPO_ROOT / "data" / "eval" / datetime.now().strftime("%Y%m%d-%H%M%S")

    report = run_eval(
        cases,
        schema=ortho_schema,
        settings=settings,
        llm=build_llm(ortho_schema, settings),
        judge=build_judge_llm(settings),
        output_dir=output_dir,
        calibration=load_calibration(CASES_DIR / CALIBRATION_FILE),
    )
    path = write_report(report, output_dir)
    print("\n".join(summary_lines(report)))
    print(f"report: {path}")

    assert len(report.cases) == len(cases)
    assert report.complete, "some API calls failed"
