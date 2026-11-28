"""Phase 1 milestone: --transcript and --audio (mock) yield the same clean transcript."""

import logging
import shutil
from pathlib import Path

import pytest

from clinvoice.models import Transcript
from clinvoice.speech.preprocess import to_transcript
from clinvoice.speech.stt import build_provider, read_transcript_file, transcribe_audio

FIXTURE = "ortho_dictation_01.txt"


def _from_transcript_file(path: Path) -> Transcript:
    return to_transcript(read_transcript_file(path), "transcript_file")


def _from_audio(path: Path) -> Transcript:
    provider = build_provider("mock")
    return to_transcript(transcribe_audio(provider, path), "audio")


def test_transcript_and_audio_paths_yield_same_clean_transcript(
    transcripts_dir: Path, tmp_path: Path
) -> None:
    transcript_path = transcripts_dir / FIXTURE
    audio_path = tmp_path / "dictation.wav"
    audio_path.write_bytes(b"RIFF-fake-audio")
    shutil.copy(transcript_path, audio_path.with_suffix(".txt"))

    from_file = _from_transcript_file(transcript_path)
    from_audio = _from_audio(audio_path)

    assert from_file.raw == from_audio.raw
    assert from_file.clean == from_audio.clean
    assert from_file.source == "transcript_file"
    assert from_audio.source == "audio"


def test_fixture_cleanup_result(transcripts_dir: Path) -> None:
    clean = _from_transcript_file(transcripts_dir / FIXTURE).clean
    assert "Um," not in clean
    assert " uh," not in clean
    assert " is is " not in clean
    assert " the the " not in clean
    assert "120/80" in clean
    assert "ER" in clean
    assert "denies bowel or bladder changes" in clean


def test_pipeline_logs_do_not_contain_transcript_text(
    transcripts_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        _from_transcript_file(transcripts_dir / FIXTURE)
    logged = " ".join(record.getMessage() for record in caplog.records)
    assert "knee" not in logged
    assert "denies" not in logged
