import json
import logging
from pathlib import Path
from typing import Any

import pytest

from clinvoice import graph
from clinvoice.graph import run_pipeline
from clinvoice.models import ClinicSchema
from clinvoice.speech.stt import EmptyTranscriptError, SpeechInputError
from tests.fakes import (
    FakeStructuredLLM,
    load_payload,
    make_context,
    parsed_response,
)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_happy_path_writes_one_ok_file_with_computed_bmi(
    ortho_schema: ClinicSchema, transcripts_dir: Path, tmp_path: Path
) -> None:
    llm = FakeStructuredLLM(
        [parsed_response(ortho_schema, load_payload("ortho_dictation_01_good"))]
    )
    ctx = make_context(ortho_schema, llm, tmp_path / "out")

    path = run_pipeline(ctx, transcript_path=transcripts_dir / "ortho_dictation_01.txt")

    doc = _read(path)
    assert doc["status"] == "ok"
    assert doc["source"] == "transcript_file"
    assert doc["model"] == "test-model"
    assert doc["computed"]["vital_signs.bmi"]["value"] == pytest.approx(26.8, abs=0.05)
    assert doc["red_flags"] == []  # the doctor said the patient denies bowel/bladder changes
    assert [p.name for p in (tmp_path / "out").iterdir()] == [path.name]


def test_validation_exhausted_writes_needs_review_and_skips_postprocess(
    ortho_schema: ClinicSchema,
    transcripts_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def must_not_run(*args: object, **kwargs: object) -> None:
        raise AssertionError("postprocess must be skipped for needs_review")

    monkeypatch.setattr(graph, "run_postprocess", must_not_run)
    bad = load_payload("ortho_dictation_01_wrong_unit")
    llm = FakeStructuredLLM([parsed_response(ortho_schema, bad) for _ in range(3)])

    path = run_pipeline(
        make_context(ortho_schema, llm, tmp_path),
        transcript_path=transcripts_dir / "ortho_dictation_01.txt",
    )

    doc = _read(path)
    assert doc["status"] == "needs_review"
    assert doc["errors"] == ["vital_signs.height.unit: expected 'cm', got 'm'"]
    assert doc["computed"] == {}
    assert doc["fields"]["vital_signs"]["height"]["value"] is None


def test_llm_failure_never_writes_ok(
    ortho_schema: ClinicSchema, transcripts_dir: Path, tmp_path: Path
) -> None:
    llm = FakeStructuredLLM([ConnectionError("down")])

    path = run_pipeline(
        make_context(ortho_schema, llm, tmp_path),
        transcript_path=transcripts_dir / "ortho_dictation_01.txt",
    )

    assert _read(path)["status"] == "needs_review"


def test_empty_transcript_fails_before_the_llm_and_writes_nothing(
    ortho_schema: ClinicSchema, tmp_path: Path
) -> None:
    llm = FakeStructuredLLM([])
    empty = _write(tmp_path / "empty.txt", "   \n")
    out = tmp_path / "out"

    with pytest.raises(EmptyTranscriptError):
        run_pipeline(make_context(ortho_schema, llm, out), transcript_path=empty)

    assert llm.calls == []
    assert not out.exists()


def test_missing_audio_fails_before_the_llm(ortho_schema: ClinicSchema, tmp_path: Path) -> None:
    llm = FakeStructuredLLM([])
    with pytest.raises(SpeechInputError):
        run_pipeline(
            make_context(ortho_schema, llm, tmp_path / "out"),
            audio_path=tmp_path / "missing.wav",
        )
    assert llm.calls == []


def test_exactly_one_input_is_required(ortho_schema: ClinicSchema, tmp_path: Path) -> None:
    ctx = make_context(ortho_schema, FakeStructuredLLM([]), tmp_path)
    with pytest.raises(ValueError, match="exactly one"):
        run_pipeline(ctx)
    with pytest.raises(ValueError, match="exactly one"):
        run_pipeline(ctx, transcript_path=tmp_path / "a.txt", audio_path=tmp_path / "a.wav")


def test_planted_hallucination_is_nulled_flagged_and_raises_no_red_flag(
    ortho_schema: ClinicSchema, transcripts_dir: Path, tmp_path: Path
) -> None:
    payload = load_payload("ortho_dictation_01_hallucinated")
    llm = FakeStructuredLLM([parsed_response(ortho_schema, payload)])

    path = run_pipeline(
        make_context(ortho_schema, llm, tmp_path),
        transcript_path=transcripts_dir / "ortho_dictation_01.txt",
    )

    doc = _read(path)
    assert doc["status"] == "ok"
    assert doc["fields"]["bowel_bladder_changes"] == {"value": None, "evidence": None}
    assert doc["red_flags"] == []
    flagged = {f["field"] for f in doc["flags"] if f["kind"] == "evidence_unverified"}
    assert {"bowel_bladder_changes", "lab_results.uric_acid", "smoking_alcohol"} <= flagged


def test_real_red_flag_is_a_top_level_red_flag(ortho_schema: ClinicSchema, tmp_path: Path) -> None:
    transcript = _write(
        tmp_path / "t.txt", "A 40 year old man with back pain. He reports bowel changes."
    )
    payload = {"bowel_bladder_changes": {"value": True, "evidence": "reports bowel changes"}}
    llm = FakeStructuredLLM([parsed_response(ortho_schema, payload)])

    path = run_pipeline(
        make_context(ortho_schema, llm, tmp_path / "out"), transcript_path=transcript
    )

    doc = _read(path)
    assert [f["field"] for f in doc["red_flags"]] == ["bowel_bladder_changes"]


def _audio_with_sidecar(tmp_path: Path, transcripts_dir: Path) -> tuple[Path, Path]:
    audio = tmp_path / "dictation.wav"
    audio.write_bytes(b"RIFF....")
    sidecar = tmp_path / "dictation.txt"
    sidecar.write_text(
        (transcripts_dir / "ortho_dictation_01.txt").read_text(encoding="utf-8"), encoding="utf-8"
    )
    return audio, sidecar


def test_audio_is_kept_by_default(
    ortho_schema: ClinicSchema, transcripts_dir: Path, tmp_path: Path
) -> None:
    audio, sidecar = _audio_with_sidecar(tmp_path, transcripts_dir)
    llm = FakeStructuredLLM(
        [parsed_response(ortho_schema, load_payload("ortho_dictation_01_good"))]
    )

    path = run_pipeline(make_context(ortho_schema, llm, tmp_path / "out"), audio_path=audio)

    assert _read(path)["source"] == "audio"
    assert audio.exists()
    assert sidecar.exists()


def test_audio_is_deleted_after_stt_when_requested_and_the_sidecar_is_kept(
    ortho_schema: ClinicSchema, transcripts_dir: Path, tmp_path: Path
) -> None:
    audio, sidecar = _audio_with_sidecar(tmp_path, transcripts_dir)
    llm = FakeStructuredLLM(
        [parsed_response(ortho_schema, load_payload("ortho_dictation_01_good"))]
    )
    ctx = make_context(ortho_schema, llm, tmp_path / "out", delete_audio=True)

    path = run_pipeline(ctx, audio_path=audio)

    assert _read(path)["source"] == "audio"
    assert not audio.exists()
    assert sidecar.exists()


def test_audio_is_kept_when_stt_fails_by_default(
    ortho_schema: ClinicSchema, tmp_path: Path
) -> None:
    audio = tmp_path / "dictation.wav"
    audio.write_bytes(b"RIFF....")  # no sidecar: the mock STT raises SpeechInputError

    with pytest.raises(SpeechInputError):
        run_pipeline(
            make_context(ortho_schema, FakeStructuredLLM([]), tmp_path / "out"), audio_path=audio
        )

    assert audio.exists()


def test_requested_audio_deletion_also_happens_when_stt_fails(
    ortho_schema: ClinicSchema, tmp_path: Path
) -> None:
    audio = tmp_path / "dictation.wav"
    audio.write_bytes(b"RIFF....")  # no sidecar: the mock STT raises SpeechInputError
    llm = FakeStructuredLLM([])
    ctx = make_context(ortho_schema, llm, tmp_path / "out", delete_audio=True)

    with pytest.raises(SpeechInputError):
        run_pipeline(ctx, audio_path=audio)

    assert not audio.exists()
    assert llm.calls == []


def test_severe_pain_is_a_top_level_red_flag_and_moderate_pain_is_not(
    ortho_schema: ClinicSchema, tmp_path: Path
) -> None:
    transcript = _write(tmp_path / "t.txt", "He rates the pain 9 out of 10.")

    def run(score: int) -> dict[str, Any]:
        payload = {
            "pain_score": {"value": score, "evidence": "9 out of 10", "unit": "score (0-10)"}
        }
        llm = FakeStructuredLLM([parsed_response(ortho_schema, payload)])
        ctx = make_context(ortho_schema, llm, tmp_path / f"out{score}")
        return _read(run_pipeline(ctx, transcript_path=transcript))

    severe = run(9)
    assert [f["field"] for f in severe["red_flags"]] == ["pain_score"]
    assert "pending clinician confirmation" in severe["red_flags"][0]["message"]
    assert not any(f["field"] == "pain_score" for f in severe["flags"])

    assert run(6)["red_flags"] == []


def test_logs_contain_no_transcript_text_or_identifiers(
    ortho_schema: ClinicSchema, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    text = (
        "Patient Somchai Jaidee, HN 5512345, is a 58 year old male with left knee pain. "
        "He has no known drug allergies."
    )
    transcript = _write(tmp_path / "t.txt", text)
    payload = {
        "patient_name": {"value": "Somchai Jaidee", "evidence": "Patient Somchai Jaidee"},
        "hn": {"value": "5512345", "evidence": "HN 5512345"},
        "allergies": {"value": [], "evidence": "no known drug allergies"},
    }
    llm = FakeStructuredLLM([parsed_response(ortho_schema, payload)])

    with caplog.at_level(logging.DEBUG):
        run_pipeline(make_context(ortho_schema, llm, tmp_path / "out"), transcript_path=transcript)

    assert caplog.records
    logged = "\n".join(record.getMessage() for record in caplog.records)
    for secret in ("Somchai", "Jaidee", "5512345", "known drug allergies", "left knee pain"):
        assert secret not in logged
