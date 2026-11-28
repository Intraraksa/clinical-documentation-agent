import json
from pathlib import Path

import pytest

from clinvoice.models import ClinicSchema
from clinvoice.run import EXIT_ERROR, EXIT_OK, main
from tests.fakes import FakeStructuredLLM, load_payload, parsed_response


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No repo .env: settings come only from the environment set here."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_MODEL", "test-model")


def _good_llm(schema: ClinicSchema) -> FakeStructuredLLM:
    return FakeStructuredLLM([parsed_response(schema, load_payload("ortho_dictation_01_good"))])


def _schema_arg(schemas_dir: Path) -> list[str]:
    return ["--schema", str(schemas_dir / "orthopedics.json")]


def test_transcript_run_prints_only_the_output_path(
    ortho_schema: ClinicSchema,
    schemas_dir: Path,
    transcripts_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out"
    code = main(
        [
            *_schema_arg(schemas_dir),
            "--transcript",
            str(transcripts_dir / "ortho_dictation_01.txt"),
            "--output-dir",
            str(out),
        ],
        llm=_good_llm(ortho_schema),
    )

    captured = capsys.readouterr()
    assert code == EXIT_OK
    path = Path(captured.out.strip())
    assert path.parent == out
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "ok"


def test_audio_run_gives_the_same_json_as_the_transcript_run_and_keeps_audio(
    ortho_schema: ClinicSchema,
    schemas_dir: Path,
    transcripts_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = (transcripts_dir / "ortho_dictation_01.txt").read_text(encoding="utf-8")
    audio = tmp_path / "dictation.wav"
    audio.write_bytes(b"RIFF....")
    (tmp_path / "dictation.txt").write_text(text, encoding="utf-8")

    main(
        [*_schema_arg(schemas_dir), "--audio", str(audio), "--output-dir", str(tmp_path / "a")],
        llm=_good_llm(ortho_schema),
    )
    audio_doc = json.loads(Path(capsys.readouterr().out.strip()).read_text(encoding="utf-8"))
    main(
        [
            *_schema_arg(schemas_dir),
            "--transcript",
            str(tmp_path / "dictation.txt"),
            "--output-dir",
            str(tmp_path / "t"),
        ],
        llm=_good_llm(ortho_schema),
    )
    transcript_doc = json.loads(Path(capsys.readouterr().out.strip()).read_text(encoding="utf-8"))

    assert audio.exists()  # kept by default
    assert audio_doc.pop("source") == "audio"
    assert transcript_doc.pop("source") == "transcript_file"
    assert audio_doc == transcript_doc


def test_delete_audio_flag_removes_the_audio_but_not_the_sidecar(
    ortho_schema: ClinicSchema,
    schemas_dir: Path,
    transcripts_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    audio = tmp_path / "dictation.wav"
    audio.write_bytes(b"RIFF....")
    sidecar = tmp_path / "dictation.txt"
    sidecar.write_text(
        (transcripts_dir / "ortho_dictation_01.txt").read_text(encoding="utf-8"), encoding="utf-8"
    )

    code = main(
        [
            *_schema_arg(schemas_dir),
            "--audio",
            str(audio),
            "--delete-audio",
            "--output-dir",
            str(tmp_path / "out"),
        ],
        llm=_good_llm(ortho_schema),
    )

    assert code == EXIT_OK
    assert Path(capsys.readouterr().out.strip()).is_file()
    assert not audio.exists()
    assert sidecar.exists()


def test_delete_audio_requires_audio_input(
    schemas_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as info:
        main([*_schema_arg(schemas_dir), "--transcript", str(tmp_path / "t.txt"), "--delete-audio"])
    assert info.value.code == 2
    assert "--delete-audio can only be used together with --audio" in capsys.readouterr().err


def test_missing_input_option_exits_with_usage_error(
    schemas_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as info:
        main(_schema_arg(schemas_dir))
    assert info.value.code == 2
    assert "one of the arguments" in capsys.readouterr().err


def test_both_inputs_exit_with_usage_error(schemas_dir: Path) -> None:
    with pytest.raises(SystemExit) as info:
        main([*_schema_arg(schemas_dir), "--transcript", "a.txt", "--audio", "a.wav"])
    assert info.value.code == 2


def test_missing_transcript_file_is_a_clean_error(
    schemas_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [*_schema_arg(schemas_dir), "--transcript", str(tmp_path / "nope.txt")],
        llm=FakeStructuredLLM([]),
    )
    captured = capsys.readouterr()
    assert code == EXIT_ERROR
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert "Traceback" not in captured.err


def test_unknown_schema_is_a_clean_error(
    transcripts_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "--schema",
            str(tmp_path / "missing.json"),
            "--transcript",
            str(transcripts_dir / "ortho_dictation_01.txt"),
        ],
        llm=FakeStructuredLLM([]),
    )
    assert code == EXIT_ERROR
    assert "error: " in capsys.readouterr().err


def test_missing_llm_config_fails_before_any_output(
    schemas_dir: Path,
    transcripts_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("LLM_MODEL")
    out = tmp_path / "out"
    code = main(
        [
            *_schema_arg(schemas_dir),
            "--transcript",
            str(transcripts_dir / "ortho_dictation_01.txt"),
            "--output-dir",
            str(out),
        ]
    )
    assert code == EXIT_ERROR
    assert "LLM_MODEL" in capsys.readouterr().err
    assert not out.exists()


def test_hf_whisper_provider_is_a_clean_error_until_phase_6(
    ortho_schema: ClinicSchema,
    schemas_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("STT_PROVIDER", "hf_whisper")
    code = main(
        [*_schema_arg(schemas_dir), "--transcript", str(tmp_path / "t.txt")],
        llm=_good_llm(ortho_schema),
    )
    assert code == EXIT_ERROR
    assert "Phase 6" in capsys.readouterr().err
