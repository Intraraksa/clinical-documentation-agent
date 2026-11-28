"""End to end: fixture transcript + mock STT + fake LLM -> JSON file in the output folder."""

import json
from pathlib import Path
from typing import Any

from clinvoice.graph import run_pipeline
from clinvoice.models import ClinicSchema, Transcript
from clinvoice.output.writer import compute_run_id
from tests.fakes import FakeStructuredLLM, load_payload, make_context, parsed_response

GOLDEN = Path(__file__).parent / "fixtures" / "golden" / "ortho_dictation_01.json"


def _good_llm(schema: ClinicSchema) -> FakeStructuredLLM:
    return FakeStructuredLLM([parsed_response(schema, load_payload("ortho_dictation_01_good"))])


def _without_ids(doc: dict[str, Any]) -> dict[str, Any]:
    """run_id and schema_version change whenever schemas/orthopedics.json changes."""
    return {k: v for k, v in doc.items() if k not in ("run_id", "schema_version")}


def test_output_matches_the_golden_file(
    ortho_schema: ClinicSchema,
    ortho_transcript: Transcript,
    transcripts_dir: Path,
    tmp_path: Path,
) -> None:
    out = tmp_path / "data" / "output"

    path = run_pipeline(
        make_context(ortho_schema, _good_llm(ortho_schema), out),
        transcript_path=transcripts_dir / "ortho_dictation_01.txt",
    )

    doc = json.loads(path.read_text(encoding="utf-8"))
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert _without_ids(doc) == _without_ids(golden)
    assert doc["run_id"] == compute_run_id(ortho_transcript, ortho_schema)
    assert doc["schema_version"] == ortho_schema.version
    assert path == out / f"{doc['run_id']}.json"


def test_same_input_twice_yields_one_file(
    ortho_schema: ClinicSchema, transcripts_dir: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    transcript = transcripts_dir / "ortho_dictation_01.txt"

    first = run_pipeline(
        make_context(ortho_schema, _good_llm(ortho_schema), out), transcript_path=transcript
    )
    first_bytes = first.read_bytes()
    second = run_pipeline(
        make_context(ortho_schema, _good_llm(ortho_schema), out), transcript_path=transcript
    )

    assert first == second
    assert second.read_bytes() == first_bytes
    assert len(list(out.iterdir())) == 1
