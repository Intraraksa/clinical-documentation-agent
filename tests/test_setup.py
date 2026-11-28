"""Phase 0 smoke tests: project layout, schema files, and API-key isolation."""

import importlib
import json
import os
from pathlib import Path

import pytest

STAGES = ["speech", "agent", "postprocess", "output"]


@pytest.mark.parametrize("stage", STAGES)
def test_stage_packages_import(stage: str) -> None:
    importlib.import_module(f"clinvoice.{stage}")


def test_speech_does_not_depend_on_agent() -> None:
    speech_dir = Path(importlib.import_module("clinvoice.speech").__file__ or "").parent
    for py_file in speech_dir.glob("*.py"):
        assert "clinvoice.agent" not in py_file.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["orthopedics", "cardiology", "ophthalmology"])
def test_schema_files_are_valid_json(schemas_dir: Path, name: str) -> None:
    data = json.loads((schemas_dir / f"{name}.json").read_text(encoding="utf-8"))
    assert "clinic" in data
    assert "common_fields" in data
    assert "clinic_fields" in data


def test_api_key_is_cleared_for_non_eval_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "ANTHROPIC_API_KEY" not in os.environ
