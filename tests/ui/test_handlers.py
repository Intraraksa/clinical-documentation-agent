"""UI handlers: run the real graph with a fake LLM, then check the view helpers."""

import json
from pathlib import Path
from typing import Any

import pytest

import clinvoice.ui.handlers as handlers
from clinvoice.agent.schema_loader import list_clinics
from clinvoice.logging_utils import redactor
from clinvoice.models import ClinicSchema, Flag, OutputDocument
from clinvoice.ui.handlers import (
    ContextFactory,
    UiError,
    computed_rows,
    example_choices,
    fields_rows,
    flags_rows,
    list_examples,
    load_example,
    red_flags_markdown,
    run_audio,
    run_transcript,
    status_markdown,
)
from tests.fakes import FakeStructuredLLM, load_payload, parsed_response
from tests.ui.conftest import FactoryMaker, ui_settings

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "golden" / "ortho_dictation_01.json"


def _without_ids(doc: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in doc.items() if k not in ("run_id", "schema_version")}


def _golden_doc() -> OutputDocument:
    return OutputDocument.model_validate_json(GOLDEN.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #


def test_run_transcript_matches_golden_and_removes_the_temp_file(
    ortho_schema: ClinicSchema,
    transcripts_dir: Path,
    make_factory: FactoryMaker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Path] = []
    real_run = handlers.run_pipeline

    def recording_run(context: Any, **kwargs: Any) -> Path:
        seen.append(kwargs["transcript_path"])
        assert kwargs["transcript_path"].is_file()
        return real_run(context, **kwargs)

    monkeypatch.setattr(handlers, "run_pipeline", recording_run)
    llm = FakeStructuredLLM(
        [parsed_response(ortho_schema, load_payload("ortho_dictation_01_good"))]
    )
    factory = make_factory(llm)
    text = (transcripts_dir / "ortho_dictation_01.txt").read_text(encoding="utf-8")

    result = run_transcript(text, "orthopedics", context_factory=factory)

    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert _without_ids(result.document.model_dump(mode="json")) == _without_ids(golden)
    assert result.output_path.parent == factory.output_dir
    assert result.output_path.is_file()
    assert len(seen) == 1
    assert not seen[0].exists()
    assert not seen[0].parent.exists()


@pytest.mark.parametrize("text", ["", "   \n\t ", None])
def test_empty_text_fails_fast_without_calling_the_llm(
    text: str | None, make_factory: FactoryMaker
) -> None:
    llm = FakeStructuredLLM([])
    factory = make_factory(llm)

    with pytest.raises(UiError, match="empty"):
        run_transcript(text, "orthopedics", context_factory=factory)

    assert llm.calls == []
    assert not factory.output_dir.exists()


def test_too_long_text_fails_fast(make_factory: FactoryMaker) -> None:
    llm = FakeStructuredLLM([])
    with pytest.raises(UiError, match="too long"):
        run_transcript(
            "x" * (handlers.MAX_TRANSCRIPT_CHARS + 1),
            "orthopedics",
            context_factory=make_factory(llm),
        )
    assert llm.calls == []


def test_missing_clinic_is_a_clear_error(make_factory: FactoryMaker) -> None:
    with pytest.raises(UiError, match="clinic"):
        run_transcript("some text", None, context_factory=make_factory(FakeStructuredLLM([])))


def test_unknown_clinic_is_a_clear_error(make_factory: FactoryMaker) -> None:
    with pytest.raises(UiError, match="unknown clinic"):
        run_transcript(
            "some text", "dentistry", context_factory=make_factory(FakeStructuredLLM([]))
        )


def test_missing_api_key_is_reported_not_raised(schemas_dir: Path, tmp_path: Path) -> None:
    factory = ContextFactory(ui_settings(schemas_dir), output_dir=tmp_path / "out")

    assert factory.config_problem() == "ANTHROPIC_API_KEY is not set"
    with pytest.raises(UiError, match="ANTHROPIC_API_KEY"):
        run_transcript("58 year old male", "orthopedics", context_factory=factory)
    assert not factory.output_dir.exists()


def test_missing_model_is_reported(schemas_dir: Path, tmp_path: Path) -> None:
    factory = ContextFactory(ui_settings(schemas_dir, model=None), output_dir=tmp_path / "out")
    assert factory.config_problem() == "LLM_MODEL is not set"


def test_llm_failure_gives_needs_review(make_factory: FactoryMaker, transcripts_dir: Path) -> None:
    text = (transcripts_dir / "ortho_dictation_01.txt").read_text(encoding="utf-8")
    factory = make_factory(FakeStructuredLLM([RuntimeError("network down")]))

    result = run_transcript(text, "orthopedics", context_factory=factory)

    doc = result.document
    assert doc.status == "needs_review"
    assert doc.errors == ["llm_call_failed: RuntimeError"]
    status = status_markdown(doc, result.output_path)
    assert "needs_review" in status
    assert "llm_call_failed: RuntimeError" in status
    assert "not checked" in red_flags_markdown(doc)


def test_red_flag_example_runs_end_to_end(
    schemas_dir: Path, examples_dir: Path, make_factory: FactoryMaker
) -> None:
    text = load_example(examples_dir, "orthopedics", "low_back_pain_bladder_red_flag")
    schema = ContextFactory(ui_settings(schemas_dir)).schema("orthopedics")
    payload = {
        "patient_name": {"value": "Krit Example", "evidence": "patient Krit Example"},
        "pain_score": {"value": 8, "evidence": "He rates it 8 out of 10", "unit": "score (0-10)"},
        "bowel_bladder_changes": {
            "value": True,
            "evidence": "new difficulty passing urine",
        },
    }
    factory = make_factory(FakeStructuredLLM([parsed_response(schema, payload)]))

    result = run_transcript(text, "orthopedics", context_factory=factory)

    banner = red_flags_markdown(result.document)
    assert banner.startswith("### RED FLAGS (2)")
    assert "bowel_bladder_changes" in banner
    assert "pain_score" in banner
    # The redactor is cleared after each run, so names do not pile up in a long-lived server.
    assert redactor.redact("Krit Example") == "Krit Example"


def test_run_audio_uses_mock_stt_and_can_delete_the_audio(
    ortho_schema: ClinicSchema,
    transcripts_dir: Path,
    make_factory: FactoryMaker,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "dictation.wav"
    audio.write_bytes(b"RIFF....")
    (tmp_path / "dictation.txt").write_text(
        (transcripts_dir / "ortho_dictation_01.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    llm = FakeStructuredLLM(
        [parsed_response(ortho_schema, load_payload("ortho_dictation_01_good"))]
    )

    result = run_audio(
        str(audio), "orthopedics", delete_audio=True, context_factory=make_factory(llm)
    )

    assert result.document.source == "audio"
    assert result.document.status == "ok"
    assert not audio.exists()


def test_audio_without_sidecar_is_a_clear_error(make_factory: FactoryMaker, tmp_path: Path) -> None:
    audio = tmp_path / "upload.wav"
    audio.write_bytes(b"RIFF....")
    llm = FakeStructuredLLM([])

    with pytest.raises(UiError, match="sidecar"):
        run_audio(audio, "orthopedics", delete_audio=False, context_factory=make_factory(llm))
    assert llm.calls == []


def test_no_audio_is_a_clear_error(make_factory: FactoryMaker) -> None:
    with pytest.raises(UiError, match="audio"):
        run_audio(
            None,
            "orthopedics",
            delete_audio=True,
            context_factory=make_factory(FakeStructuredLLM([])),
        )


def test_hf_whisper_is_a_clear_error_until_phase_6(
    schemas_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STT_PROVIDER", "hf_whisper")
    factory = ContextFactory(
        ui_settings(schemas_dir),
        llm_builder=lambda schema, settings: FakeStructuredLLM([]),
        output_dir=tmp_path / "out",
    )
    with pytest.raises(UiError, match="Phase 6"):
        run_transcript("58 year old male", "orthopedics", context_factory=factory)


# --------------------------------------------------------------------------- #
# View helpers
# --------------------------------------------------------------------------- #


def test_fields_rows_flatten_nested_fields_with_unit_and_evidence() -> None:
    rows = fields_rows(_golden_doc())
    by_path = {row[0]: row for row in rows}

    assert by_path["vital_signs.weight"] == [
        "vital_signs.weight",
        "82",
        "kg",
        "weight 82 kilograms",
    ]
    assert by_path["allergies"] == ["allergies", "[]", "", "no known drug allergies"]
    assert by_path["bowel_bladder_changes"][1] == "false"  # explicit negative stays visible
    assert "patient_name" not in by_path  # null fields hidden by default


def test_fields_rows_can_include_unmentioned_fields() -> None:
    rows = fields_rows(_golden_doc(), include_unmentioned=True)
    by_path = {row[0]: row for row in rows}
    assert by_path["patient_name"] == ["patient_name", "", "", ""]
    assert "lab_results.uric_acid" in by_path


def test_computed_and_flags_rows() -> None:
    doc = _golden_doc()
    assert computed_rows(doc) == [
        ["vital_signs.bmi", "26.8", "kg/m²", "vital_signs.weight, vital_signs.height"]
    ]
    assert flags_rows(doc) == [
        [
            "vital_signs.bmi",
            "out_of_range",
            "vital_signs.bmi 26.8 kg/m² is above the normal range",
            "26.8",
        ]
    ]


def test_red_flag_banner_lists_each_red_flag() -> None:
    flag = Flag(
        field="bowel_bladder_changes",
        kind="red_flag",
        message="Bowel or bladder changes reported",
        value=True,
    )
    doc = _golden_doc().model_copy(update={"red_flags": [flag]})

    banner = red_flags_markdown(doc)

    assert banner.startswith("### RED FLAGS (1)")
    assert "**bowel_bladder_changes**: Bowel or bladder changes reported" in banner


def test_banner_without_red_flags() -> None:
    assert red_flags_markdown(_golden_doc()).startswith("### No red flags")


def test_status_ok_shows_versions_and_path(tmp_path: Path) -> None:
    doc = _golden_doc()
    status = status_markdown(doc, tmp_path / "x.json")
    assert "**Status: ok**" in status
    assert doc.schema_version in status
    assert "x.json" in status
    assert "Errors" not in status


# --------------------------------------------------------------------------- #
# Examples
# --------------------------------------------------------------------------- #


def test_every_clinic_has_at_least_two_non_empty_examples(
    schemas_dir: Path, examples_dir: Path
) -> None:
    clinics = list_clinics(schemas_dir)
    assert clinics
    for clinic in clinics:
        examples = list_examples(examples_dir, clinic)
        assert len(examples) >= 2, clinic
        for path in examples:
            assert load_example(examples_dir, clinic, path.stem).strip(), path.name


def test_list_examples_filters_by_clinic(examples_dir: Path) -> None:
    ortho = list_examples(examples_dir, "orthopedics")
    cardio = list_examples(examples_dir, "cardiology")
    assert all(p.parent.name == "orthopedics" for p in ortho)
    assert all(p.parent.name == "cardiology" for p in cardio)
    assert not set(ortho) & set(cardio)
    assert list_examples(examples_dir, "dentistry") == []
    assert list_examples(examples_dir, None) == []
    assert list_examples(examples_dir, "../tests") == []


def test_example_choices_expose_only_stems(examples_dir: Path) -> None:
    choices = example_choices(examples_dir, "orthopedics")
    assert ("Low back pain bladder red flag", "low_back_pain_bladder_red_flag") in choices
    assert all("/" not in value and "\\" not in value for _, value in choices)


def test_load_example_rejects_names_outside_the_clinic_folder(examples_dir: Path) -> None:
    with pytest.raises(UiError):
        load_example(examples_dir, "orthopedics", "exertional_chest_pain")  # cardiology file
    with pytest.raises(UiError):
        load_example(examples_dir, "orthopedics", "../../pyproject")
    with pytest.raises(UiError, match="Choose an example"):
        load_example(examples_dir, "orthopedics", None)


def test_new_clinic_folder_is_discovered_without_code_change(tmp_path: Path) -> None:
    (tmp_path / "dermatology").mkdir()
    (tmp_path / "dermatology" / "rash.txt").write_text("Itchy rash for two days.", encoding="utf-8")
    assert example_choices(tmp_path, "dermatology") == [("Rash", "rash")]
