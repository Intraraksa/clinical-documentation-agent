"""``uv run python -m clinvoice.evaluation``: run the extraction eval (calls the API)."""

import argparse
import logging
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from clinvoice.agent.extractor import ExtractorConfigError, StructuredLLM, build_llm
from clinvoice.agent.schema_loader import SchemaError, load_schema, resolve_schema_path
from clinvoice.config import load_settings
from clinvoice.evaluation.dataset import CALIBRATION_FILE, DatasetError, load_cases
from clinvoice.evaluation.judge import build_judge_llm, load_calibration
from clinvoice.evaluation.report import summary_lines, write_report
from clinvoice.evaluation.runner import run_eval
from clinvoice.logging_utils import configure_logging

DEFAULT_CASES = Path("tests/fixtures/eval")
EXIT_OK = 0
EXIT_ERROR = 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinvoice.evaluation",
        description="Score extraction on golden dictations. Calls the Anthropic API (costs money).",
    )
    parser.add_argument("--schema", type=Path, help="clinic schema JSON (default: from settings)")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES, help="eval case folder")
    parser.add_argument("--runs", type=int, default=1, help="times to run every case")
    parser.add_argument(
        "--output-dir", type=Path, help="report folder (default: <DATA_DIR>/eval/<timestamp>)"
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    llm: StructuredLLM | None = None,
    judge: StructuredLLM | None = None,
) -> int:
    """``llm`` and ``judge`` can be injected (tests); otherwise they are built from settings."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    configure_logging(logging.WARNING)
    try:
        settings = load_settings()
        schema = load_schema(
            args.schema or resolve_schema_path(settings.clinic, settings.schemas_dir)
        )
        cases = load_cases(schema, args.cases)
        calibration_path = args.cases / CALIBRATION_FILE
        calibration = load_calibration(calibration_path) if calibration_path.is_file() else None
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = args.output_dir or settings.data_dir / "eval" / stamp
        report = run_eval(
            cases,
            schema=schema,
            settings=settings,
            llm=llm if llm is not None else build_llm(schema, settings),
            judge=judge if judge is not None else build_judge_llm(settings),
            output_dir=output_dir,
            calibration=calibration,
            runs=args.runs,
        )
    except (SchemaError, DatasetError, ExtractorConfigError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    markdown = write_report(report, output_dir)
    print("\n".join(summary_lines(report)))
    print(f"\nreport: {markdown}")
    if not report.complete:
        print("error: some cases failed because the API call failed", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
