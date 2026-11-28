import json
from pathlib import Path

import pytest

from clinvoice.models import (
    ClinicSchema,
    ExtractionResult,
    Flag,
    PostprocessResult,
    Transcript,
)
from clinvoice.output.writer import build_output, compute_run_id, write_output

CONTRACT_KEYS = {
    "run_id",
    "status",
    "schema_name",
    "schema_version",
    "model",
    "source",
    "fields",
    "computed",
    "flags",
    "red_flags",
    "errors",
}


def _extraction(status: str = "ok", **kwargs: object) -> ExtractionResult:
    return ExtractionResult(
        status=status,  # type: ignore[arg-type]
        fields={"age": {"value": 58, "evidence": "58 year old", "unit": "years"}},
        attempts=1,
        **kwargs,  # type: ignore[arg-type]
    )


def _doc(schema: ClinicSchema, transcript: Transcript, **kwargs: object):
    params: dict[str, object] = {
        "transcript": transcript,
        "schema": schema,
        "model": "test-model",
        "extraction": _extraction(),
        "postprocess": PostprocessResult(),
    }
    params.update(kwargs)
    return build_output(**params)  # type: ignore[arg-type]


def test_run_id_is_stable(ortho_schema: ClinicSchema, ortho_transcript: Transcript) -> None:
    assert compute_run_id(ortho_transcript, ortho_schema) == compute_run_id(
        ortho_transcript, ortho_schema
    )


def test_run_id_changes_with_transcript_or_schema_version(
    ortho_schema: ClinicSchema, ortho_transcript: Transcript
) -> None:
    other_text = Transcript(raw="x ray", clean="x ray", source="transcript_file")
    other_schema = ortho_schema.model_copy(update={"version": "different"})
    base = compute_run_id(ortho_transcript, ortho_schema)
    assert compute_run_id(other_text, ortho_schema) != base
    assert compute_run_id(ortho_transcript, other_schema) != base


def test_output_matches_contract(ortho_schema: ClinicSchema, ortho_transcript: Transcript) -> None:
    doc = _doc(ortho_schema, ortho_transcript)
    assert set(doc.model_dump()) == CONTRACT_KEYS
    assert doc.schema_name == "orthopedics"
    assert doc.schema_version == ortho_schema.version
    assert doc.model == "test-model"
    assert doc.status == "ok"


def test_full_transcript_is_not_stored(
    ortho_schema: ClinicSchema, ortho_transcript: Transcript, tmp_path: Path
) -> None:
    path = write_output(_doc(ortho_schema, ortho_transcript), tmp_path)
    assert ortho_transcript.clean not in path.read_text(encoding="utf-8")


def test_writing_twice_leaves_one_identical_file(
    ortho_schema: ClinicSchema, ortho_transcript: Transcript, tmp_path: Path
) -> None:
    first = write_output(_doc(ortho_schema, ortho_transcript), tmp_path)
    first_bytes = first.read_bytes()
    second = write_output(_doc(ortho_schema, ortho_transcript), tmp_path)

    assert first == second
    assert second.read_bytes() == first_bytes
    assert [p.name for p in tmp_path.iterdir()] == [first.name]  # no temp files left


def test_failed_write_leaves_no_temp_file(
    ortho_schema: ClinicSchema,
    ortho_transcript: Transcript,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(src: str, dst: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("clinvoice.output.writer.os.replace", boom)
    with pytest.raises(OSError):
        write_output(_doc(ortho_schema, ortho_transcript), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_needs_review_document_carries_status_and_errors(
    ortho_schema: ClinicSchema, ortho_transcript: Transcript
) -> None:
    extraction = _extraction("needs_review", errors=["vital_signs.height.unit: expected 'cm'"])
    doc = _doc(ortho_schema, ortho_transcript, extraction=extraction, postprocess=None)
    assert doc.status == "needs_review"
    assert doc.errors == ["vital_signs.height.unit: expected 'cm'"]
    assert doc.computed == {}
    assert doc.red_flags == []


def test_flags_are_merged_and_red_flags_stay_top_level(
    ortho_schema: ClinicSchema, ortho_transcript: Transcript
) -> None:
    evidence_flag = Flag(field="smoking_alcohol", kind="evidence_unverified", message="m")
    range_flag = Flag(field="pain_score", kind="out_of_range", message="m")
    red = Flag(field="bowel_bladder_changes", kind="red_flag", message="m", value=True)
    doc = _doc(
        ortho_schema,
        ortho_transcript,
        extraction=_extraction(flags=[evidence_flag]),
        postprocess=PostprocessResult(flags=[range_flag], red_flags=[red]),
    )
    assert doc.flags == [evidence_flag, range_flag]
    assert doc.red_flags == [red]
    written = json.loads(doc.model_dump_json())
    assert written["red_flags"][0]["field"] == "bowel_bladder_changes"
