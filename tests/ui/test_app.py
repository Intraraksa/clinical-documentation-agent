"""The Gradio app builds without launching a server; callbacks map errors to gr.Error."""

import json
from pathlib import Path
from typing import Any

import gradio as gr
import pytest

from clinvoice.models import ClinicSchema
from clinvoice.ui.app import AppCallbacks, build_app
from clinvoice.ui.handlers import ContextFactory
from tests.fakes import FakeStructuredLLM, load_payload, parsed_response
from tests.ui.conftest import FactoryMaker, ui_settings


def _config_text(demo: gr.Blocks) -> str:
    return json.dumps(demo.get_config_file(), default=str)


def test_build_app_constructs_blocks_without_launching(
    make_factory: FactoryMaker, examples_dir: Path
) -> None:
    demo = build_app(make_factory(FakeStructuredLLM([])), examples_dir)

    assert isinstance(demo, gr.Blocks)
    assert not demo.is_running
    config = _config_text(demo)
    for clinic in ("orthopedics", "cardiology", "ophthalmology"):
        assert clinic in config
    assert "knee_osteoarthritis_followup" in config  # default clinic's examples are listed
    assert "Setup needed" not in config


def test_build_app_shows_a_warning_when_the_api_key_is_missing(
    schemas_dir: Path, examples_dir: Path, tmp_path: Path
) -> None:
    factory = ContextFactory(ui_settings(schemas_dir), output_dir=tmp_path / "out")

    demo = build_app(factory, examples_dir)

    assert "Setup needed" in _config_text(demo)
    assert "ANTHROPIC_API_KEY" in _config_text(demo)


def test_clinic_change_returns_that_clinics_examples(
    make_factory: FactoryMaker, examples_dir: Path
) -> None:
    callbacks = AppCallbacks(make_factory(FakeStructuredLLM([])), examples_dir)

    update = callbacks.on_clinic_change("cardiology")

    values = [value for _, value in update.choices]
    assert "exertional_chest_pain" in values
    assert "knee_osteoarthritis_followup" not in values
    assert update.value == values[0]


def test_load_example_without_selection_raises_gr_error(
    make_factory: FactoryMaker, examples_dir: Path
) -> None:
    callbacks = AppCallbacks(make_factory(FakeStructuredLLM([])), examples_dir)
    with pytest.raises(gr.Error):
        callbacks.on_load_example("orthopedics", None)


def test_run_with_missing_api_key_raises_gr_error(
    schemas_dir: Path, examples_dir: Path, tmp_path: Path
) -> None:
    factory = ContextFactory(ui_settings(schemas_dir), output_dir=tmp_path / "out")
    callbacks = AppCallbacks(factory, examples_dir)

    with pytest.raises(gr.Error, match="ANTHROPIC_API_KEY"):
        callbacks.on_run("transcript", "orthopedics", "58 year old male", None, True, False)


def test_run_returns_every_output(
    ortho_schema: ClinicSchema,
    transcripts_dir: Path,
    make_factory: FactoryMaker,
    examples_dir: Path,
) -> None:
    llm = FakeStructuredLLM(
        [parsed_response(ortho_schema, load_payload("ortho_dictation_01_good"))]
    )
    callbacks = AppCallbacks(make_factory(llm), examples_dir)
    text = (transcripts_dir / "ortho_dictation_01.txt").read_text(encoding="utf-8")

    outputs: tuple[Any, ...] = callbacks.on_run(
        "transcript", "orthopedics", text, None, True, False
    )

    banner, status, fields, computed, flags, doc_json, file_path, doc = outputs
    assert "No red flags" in banner.value
    assert "**Status: ok**" in status
    assert any(row[0] == "vital_signs.weight" for row in fields)
    assert computed[0][0] == "vital_signs.bmi"
    assert flags[0][1] == "out_of_range"
    assert doc_json["status"] == "ok"
    assert Path(file_path).is_file()
    assert callbacks.on_toggle_unmentioned(doc, True) != fields
    assert len(callbacks.on_clear()) == len(outputs)
