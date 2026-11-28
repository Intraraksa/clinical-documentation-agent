"""Phase 2 milestone: a hand-built extraction + a schema run through validation and
postprocess with no LLM and no API key."""

import json
from pathlib import Path

import pytest

from clinvoice.agent.schema_loader import load_schema, resolve_schema_path
from clinvoice.agent.validate import validate_extraction
from clinvoice.config import load_settings
from clinvoice.postprocess import run_postprocess

SRC = Path(__file__).resolve().parent.parent / "src" / "clinvoice"


def test_extraction_validates_and_postprocesses_offline(
    schemas_dir: Path, extractions_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLINIC", "orthopedics")
    settings = load_settings(env_file=None)
    schema = load_schema(resolve_schema_path(settings.clinic, schemas_dir))
    data = json.loads((extractions_dir / "ortho_knee.json").read_text(encoding="utf-8"))

    validation = validate_extraction(schema, data)
    assert validation.ok, validation.errors
    assert validation.model is not None

    result = run_postprocess(schema, validation.model.model_dump())

    # BMI comes from code: 82 kg / 1.75 m^2 = 26.8, not the 30.0 the "model" supplied.
    assert result.computed["vital_signs.bmi"].value == 26.8

    flags = {(f.field, f.kind) for f in result.flags}
    assert ("vital_signs.bmi", "bmi_overridden") in flags
    assert ("vital_signs.bmi", "out_of_range") in flags  # 26.8 > 24.9
    assert not any(field == "pain_score" for field, _ in flags)  # a score has no normal range
    assert ("lab_results.uric_acid", "out_of_range") in flags  # 7.5 > 7.0 for a male
    assert not any(field.startswith("vital_signs.systolic") for field, _ in flags)

    assert [f.field for f in result.red_flags] == ["bowel_bladder_changes"]


def test_same_extraction_with_other_clinic_schema_is_rejected(
    schemas_dir: Path, extractions_dir: Path
) -> None:
    """Clinic fields come from the selected schema only: orthopedics data is not valid
    for the cardiology clinic."""
    cardiology = load_schema(schemas_dir / "cardiology.json")
    data = json.loads((extractions_dir / "ortho_knee.json").read_text(encoding="utf-8"))
    result = validate_extraction(cardiology, data)
    assert not result.ok
    assert any("pain_score" in error for error in result.errors)


@pytest.mark.parametrize("stage", ["speech", "postprocess"])
def test_stage_does_not_import_agent(stage: str) -> None:
    for py_file in (SRC / stage).glob("*.py"):
        assert "clinvoice.agent" not in py_file.read_text(encoding="utf-8"), py_file.name


def test_shared_models_do_not_import_stages() -> None:
    text = (SRC / "models.py").read_text(encoding="utf-8")
    for stage in ("speech", "agent", "postprocess", "output"):
        assert f"clinvoice.{stage}" not in text
