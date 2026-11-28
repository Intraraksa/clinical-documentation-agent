"""Turn an :class:`EvalReport` into text and files.

The console summary holds numbers and field names only. The files also hold expected and actual
values (synthetic dictations); they are written under the gitignored data directory.
"""

import json
from pathlib import Path

from clinvoice.evaluation.metrics import Counts, Outcome, Ratio
from clinvoice.evaluation.runner import EvalReport

_PROBLEMS = (Outcome.FP, Outcome.FN, Outcome.WRONG, Outcome.UNJUDGED)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _ratio(ratio: Ratio) -> str:
    return f"{_pct(ratio.value)} ({ratio.numerator}/{ratio.denominator})"


def _counts(name: str, c: Counts) -> str:
    return (
        f"| {name} | {_pct(c.precision)} | {_pct(c.recall)} | {_pct(c.accuracy)} | "
        f"{c.tp} | {c.tn} | {c.fp} | {c.fn} | {c.wrong} | {c.unjudged} |"
    )


_TABLE_HEAD = [
    "| fields | precision | recall | accuracy | tp | tn | fp | fn | wrong | unjudged |",
    "|---|---|---|---|---|---|---|---|---|---|",
]


def summary_lines(report: EvalReport) -> list[str]:
    m = report.metrics
    cfg = report.config
    lines = [
        f"model: {cfg.model}  judge: {cfg.judge_model}  schema: {cfg.schema_name} "
        f"{cfg.schema_version}  cases: {cfg.case_count} ({cfg.case_set})  runs: {cfg.runs}",
    ]
    if cfg.model == cfg.judge_model:
        lines.append("note: the judge is the same model as the extractor (self-grading bias)")
    lines += [
        "",
        *_TABLE_HEAD,
        _counts("all", m.overall),
        _counts("exact", m.exact_fields),
        _counts("free text", m.free_text_fields),
        "",
        "(accuracy is inflated by the many fields no dictation mentions)",
        f"hallucination rate (dropped by the evidence check): {_ratio(m.hallucination_rate)}",
        f"unsupported-value rate (value where none expected): {_ratio(m.unsupported_value_rate)}",
        f"unmentioned fields that stayed null: {_ratio(m.unmentioned_stayed_null)}",
        f"explicit negatives kept as false / []: {_ratio(m.negatives_kept)}",
        f"red flag recall: {_ratio(m.red_flag_recall)}",
        f"red flag precision: {_ratio(m.red_flag_precision)}",
        f"statuses: {m.statuses}  extraction calls: {m.llm_calls}",
    ]
    cal = report.calibration
    if cal is not None:
        lines.append(
            f"judge calibration: agreed {cal.agreed}/{cal.judged} (of {cal.total}); "
            f"false accepts: {cal.false_accepts or 'none'}; "
            f"false rejects: {cal.false_rejects or 'none'}"
        )

    problems = [
        f"  {case.case_id} run{case.run}: {field.path} [{field.outcome}]"
        for case in report.cases
        for field in case.fields
        if field.outcome in _PROBLEMS
    ]
    problems += [
        f"  {case.case_id} run{case.run}: status {case.status}"
        for case in report.cases
        if case.status != "ok"
    ]
    lines += ["", "problems:", *(problems or ["  none"])]
    return lines


def to_markdown(report: EvalReport) -> str:
    lines = ["# Extraction eval", "", *summary_lines(report), "", "## Per field", "", *_TABLE_HEAD]
    lines += [
        _counts(path, counts)
        for path, counts in report.metrics.per_field.items()
        if counts.tp + counts.fp + counts.fn + counts.wrong + counts.unjudged
    ]
    lines += ["", "## Mismatches", ""]
    for case in report.cases:
        for f in case.fields:
            if f.outcome not in _PROBLEMS:
                continue
            lines.append(
                f"- **{case.case_id}** run{case.run} `{f.path}` [{f.outcome}] "
                f"expected: `{json.dumps(f.expected, ensure_ascii=False)}` "
                f"actual: `{json.dumps(f.actual, ensure_ascii=False)}`"
                + (f" (judge: {f.reason})" if f.reason else "")
            )
        for path in case.dropped:
            lines.append(
                f"- **{case.case_id}** run{case.run} `{path}` dropped: unverified evidence"
            )
        for error in case.errors:
            lines.append(f"- **{case.case_id}** run{case.run} error: {error}")
    return "\n".join(lines) + "\n"


def write_report(report: EvalReport, output_dir: Path) -> Path:
    """Write ``report.json`` and ``report.md``; return the Markdown path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown = output_dir / "report.md"
    markdown.write_text(to_markdown(report), encoding="utf-8")
    return markdown
