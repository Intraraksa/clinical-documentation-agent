"""Live checks against the real Anthropic model. Opt-in: ``uv run pytest -m eval``.

These cost a few cents and need ANTHROPIC_API_KEY and LLM_MODEL (from the environment or
``.env``). They are a smoke check that the json_schema output and the retry conversation work
with the real model. The detailed measurement is the Phase 5 eval.
"""

from typing import Any

import pytest

from clinvoice.agent.extractor import StructuredLLM, build_llm, extract
from clinvoice.agent.validate import validate_extraction
from clinvoice.config import Settings, load_settings
from clinvoice.models import ClinicSchema, Transcript
from clinvoice.postprocess import run_postprocess
from tests.fakes import load_payload, parsed_response

pytestmark = pytest.mark.eval

RUNS = 3


def _leaf(fields: dict[str, Any], path: str) -> dict[str, Any]:
    node: Any = fields
    for part in path.split("."):
        node = node[part]
    return node


def _settings() -> Settings:
    settings = load_settings()
    if not settings.llm_model or settings.anthropic_api_key is None:
        pytest.skip("LLM_MODEL and ANTHROPIC_API_KEY are needed for live tests")
    return settings


def _assert_fixture_result(schema: ClinicSchema, result: Any) -> None:
    assert result.status == "ok", result.errors
    assert result.errors == []
    assert validate_extraction(schema, result.fields).ok
    # Quotes the model gave that are not in the transcript would be nulled and flagged here.
    assert result.flags == [], [f.field for f in result.flags]

    fields = result.fields
    assert _leaf(fields, "age")["value"] == 58
    assert _leaf(fields, "sex")["value"] == "male"
    assert _leaf(fields, "pain_score")["value"] == 6
    assert _leaf(fields, "vital_signs.weight")["value"] == 82
    # "1.75 metres" must come back in the schema unit (cm), converted by the model.
    height = _leaf(fields, "vital_signs.height")
    assert height["value"] == pytest.approx(175, abs=0.5)
    assert height["unit"] == "cm"
    # An explicit negative is a recorded value, not null.
    assert _leaf(fields, "bowel_bladder_changes")["value"] is False
    assert _leaf(fields, "allergies")["value"] == []


@pytest.mark.parametrize("run", range(RUNS))
def test_live_extraction_matches_schema(
    run: int, ortho_schema: ClinicSchema, ortho_transcript: Transcript
) -> None:
    llm = build_llm(ortho_schema, _settings())

    result = extract(ortho_schema, ortho_transcript, llm)

    _assert_fixture_result(ortho_schema, result)
    post = run_postprocess(ortho_schema, result.fields)
    assert post.computed["vital_signs.bmi"].value == pytest.approx(26.8, abs=0.1)
    assert post.red_flags == []  # pain 6 is below the red-flag threshold; bowel/bladder denied


class _WrongUnitThenReal:
    """First answer is a scripted bad one; every later call goes to the real model.

    The second call therefore receives the real retry conversation: the system prompt, the
    transcript, the bad answer as an assistant turn, and our validation feedback.
    """

    def __init__(self, first: dict[str, Any], real: StructuredLLM) -> None:
        self._first: dict[str, Any] | None = first
        self._real = real
        self.calls: list[list[Any]] = []

    def invoke(self, input: Any, /) -> Any:
        self.calls.append(list(input))
        if self._first is not None:
            first, self._first = self._first, None
            return first
        return self._real.invoke(input)


def test_live_retry_path(ortho_schema: ClinicSchema, ortho_transcript: Transcript) -> None:
    bad = parsed_response(ortho_schema, load_payload("ortho_dictation_01_wrong_unit"))
    llm = _WrongUnitThenReal(bad, build_llm(ortho_schema, _settings()))

    result = extract(ortho_schema, ortho_transcript, llm)

    assert len(llm.calls) == 2  # the real model accepted the retry messages and answered
    assert len(llm.calls[1]) == 4  # system, transcript, bad answer, validation feedback
    assert result.attempts == 2
    _assert_fixture_result(ortho_schema, result)
