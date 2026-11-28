from typing import Any

from clinvoice.agent.evidence import normalize, verify_evidence
from clinvoice.agent.schema_loader import build_extraction_model
from clinvoice.models import ClinicSchema, Transcript
from tests.fakes import load_payload


def _full(schema: ClinicSchema, payload: dict[str, Any]) -> dict[str, Any]:
    return build_extraction_model(schema).model_validate(payload).model_dump(mode="json")


def test_normalize_collapses_whitespace_and_case() -> None:
    assert normalize("  Left   KNEE\n pain ") == "left knee pain"


def test_good_extraction_passes_unchanged(
    ortho_schema: ClinicSchema, ortho_transcript: Transcript
) -> None:
    data = _full(ortho_schema, load_payload("ortho_dictation_01_good"))
    verified, flags = verify_evidence(ortho_schema, data, ortho_transcript.clean)
    assert flags == []
    assert verified == data


def test_planted_hallucination_is_nulled_and_flagged(
    ortho_schema: ClinicSchema, ortho_transcript: Transcript
) -> None:
    data = _full(ortho_schema, load_payload("ortho_dictation_01_hallucinated"))
    verified, flags = verify_evidence(ortho_schema, data, ortho_transcript.clean)

    # Fake quote about a symptom the doctor said the patient denies.
    assert verified["bowel_bladder_changes"] == {"value": None, "evidence": None}
    # Fake lab value; the number field also loses its unit.
    assert verified["lab_results"]["uric_acid"] == {"value": None, "evidence": None, "unit": None}
    # A non-null value with no quote at all.
    assert verified["smoking_alcohol"] == {"value": None, "evidence": None}
    assert {f.field for f in flags} == {
        "bowel_bladder_changes",
        "lab_results.uric_acid",
        "smoking_alcohol",
    }
    assert all(f.kind == "evidence_unverified" for f in flags)


def test_genuine_values_survive_next_to_hallucinations(
    ortho_schema: ClinicSchema, ortho_transcript: Transcript
) -> None:
    data = _full(ortho_schema, load_payload("ortho_dictation_01_hallucinated"))
    verified, _ = verify_evidence(ortho_schema, data, ortho_transcript.clean)
    assert verified["vital_signs"]["weight"]["value"] == 82
    assert verified["swelling"]["value"] is True


def test_explicit_negatives_with_valid_evidence_are_kept(
    ortho_schema: ClinicSchema, ortho_transcript: Transcript
) -> None:
    data = _full(ortho_schema, load_payload("ortho_dictation_01_good"))
    verified, flags = verify_evidence(ortho_schema, data, ortho_transcript.clean)
    assert flags == []
    assert verified["bowel_bladder_changes"]["value"] is False  # recorded negative, not null
    assert verified["allergies"]["value"] == []  # "no known drug allergies"


def test_explicit_negative_without_valid_evidence_is_dropped(
    ortho_schema: ClinicSchema, ortho_transcript: Transcript
) -> None:
    payload = {"allergies": {"value": [], "evidence": "patient is allergic to nothing at all"}}
    verified, flags = verify_evidence(
        ortho_schema, _full(ortho_schema, payload), ortho_transcript.clean
    )
    assert verified["allergies"] == {"value": None, "evidence": None}
    assert [f.field for f in flags] == ["allergies"]


def test_quote_matches_across_case_and_whitespace(
    ortho_schema: ClinicSchema, ortho_transcript: Transcript
) -> None:
    payload = {"swelling": {"value": True, "evidence": "MILD   swelling over\nthe left knee"}}
    _, flags = verify_evidence(ortho_schema, _full(ortho_schema, payload), ortho_transcript.clean)
    assert flags == []


def test_null_fields_are_not_flagged(
    ortho_schema: ClinicSchema, ortho_transcript: Transcript
) -> None:
    verified, flags = verify_evidence(ortho_schema, _full(ortho_schema, {}), ortho_transcript.clean)
    assert flags == []
    assert verified == _full(ortho_schema, {})


def test_input_is_not_mutated(ortho_schema: ClinicSchema, ortho_transcript: Transcript) -> None:
    data = _full(ortho_schema, load_payload("ortho_dictation_01_hallucinated"))
    before = _full(ortho_schema, load_payload("ortho_dictation_01_hallucinated"))
    verify_evidence(ortho_schema, data, ortho_transcript.clean)
    assert data == before


def test_flags_never_contain_values_or_quotes(
    ortho_schema: ClinicSchema, ortho_transcript: Transcript
) -> None:
    data = _full(ortho_schema, load_payload("ortho_dictation_01_hallucinated"))
    _, flags = verify_evidence(ortho_schema, data, ortho_transcript.clean)
    for flag in flags:
        assert flag.value is None
        assert "uric acid 7.5" not in flag.message
        assert "reports bowel changes" not in flag.message


def test_evidence_module_does_not_import_postprocess() -> None:
    from pathlib import Path

    import clinvoice.agent.evidence as evidence

    source = Path(evidence.__file__).read_text(encoding="utf-8")
    assert "clinvoice.postprocess" not in source
