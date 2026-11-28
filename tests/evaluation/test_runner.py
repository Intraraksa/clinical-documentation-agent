"""End to end: the real pipeline and CLI with a scripted extractor and judge."""

import json
from pathlib import Path
from typing import Any

import pytest

from clinvoice.evaluation.__main__ import EXIT_ERROR, EXIT_OK, main
from clinvoice.evaluation.dataset import load_cases
from clinvoice.models import ClinicSchema
from tests.evaluation.helpers import EVAL_DIR, FakeJudge, perfect_response
from tests.fakes import FakeStructuredLLM


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No repo .env: settings come only from the environment set here."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_MODEL", "test-model")


def _args(schemas_dir: Path, tmp_path: Path) -> list[str]:
    return [
        "--schema",
        str(schemas_dir / "orthopedics.json"),
        "--cases",
        str(EVAL_DIR),
        "--output-dir",
        str(tmp_path / "report"),
    ]


def test_perfect_extractor_scores_100_percent(
    ortho_schema: ClinicSchema,
    schemas_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cases = load_cases(ortho_schema, EVAL_DIR)
    llm = FakeStructuredLLM([perfect_response(ortho_schema, case) for case in cases])
    judge = FakeJudge()

    code = main(_args(schemas_dir, tmp_path), llm=llm, judge=judge)

    assert code == EXIT_OK
    report = json.loads((tmp_path / "report" / "report.json").read_text(encoding="utf-8"))
    metrics = report["metrics"]
    assert metrics["overall"]["precision"] == 1.0
    assert metrics["overall"]["recall"] == 1.0
    assert metrics["overall"]["accuracy"] == 1.0
    assert metrics["hallucination_rate"]["value"] == 0.0
    assert metrics["unsupported_value_rate"]["value"] == 0.0
    assert metrics["negatives_kept"]["value"] == 1.0
    assert metrics["red_flag_recall"]["value"] == 1.0
    assert metrics["red_flag_precision"]["value"] == 1.0
    assert metrics["statuses"] == {"ok": 12}
    assert metrics["llm_calls"] == 12
    assert len(judge.calls) == 1  # exact matches: only the calibration call
    assert report["calibration"]["total"] == 20
    assert (tmp_path / "report" / "report.md").is_file()
    assert len(list((tmp_path / "report" / "outputs" / "run1").glob("*.json"))) == 12
    assert "problems:" in capsys.readouterr().out


def test_api_failure_is_reported_and_exits_non_zero(
    ortho_schema: ClinicSchema,
    schemas_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cases = load_cases(ortho_schema, EVAL_DIR)
    responses: list[Any] = [perfect_response(ortho_schema, case) for case in cases]
    responses[1] = RuntimeError("network down")

    code = main(_args(schemas_dir, tmp_path), llm=FakeStructuredLLM(responses), judge=FakeJudge())

    assert code == EXIT_ERROR
    captured = capsys.readouterr()
    assert "c02_back_red_flag run1: status error" in captured.out
    assert "Okafor" not in captured.out  # the console shows field names, never values
    report = json.loads((tmp_path / "report" / "report.json").read_text(encoding="utf-8"))
    assert report["metrics"]["statuses"] == {"ok": 11, "error": 1}
    assert report["metrics"]["overall"]["recall"] == 1.0


def test_bad_case_folder_is_a_clean_error(
    schemas_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["--schema", str(schemas_dir / "orthopedics.json"), "--cases", str(tmp_path / "none")],
        llm=FakeStructuredLLM([]),
        judge=FakeJudge(),
    )

    assert code == EXIT_ERROR
    assert "error: no eval cases" in capsys.readouterr().err
