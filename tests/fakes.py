"""Test doubles for the LLM stage. No network, no LangChain model."""

import json
from pathlib import Path
from typing import Any

from langchain.messages import AIMessage

from clinvoice.agent.sparse import build_sparse_model
from clinvoice.config import Settings
from clinvoice.graph import RunContext
from clinvoice.models import ClinicSchema
from clinvoice.speech.stt import MockSttProvider

LLM_RESPONSES_DIR = Path(__file__).resolve().parent / "fixtures" / "llm_responses"


def load_payload(name: str) -> dict[str, Any]:
    """An LLM output payload from ``tests/fixtures/llm_responses/<name>.json``."""
    return json.loads((LLM_RESPONSES_DIR / f"{name}.json").read_text(encoding="utf-8"))


def to_sparse(schema: ClinicSchema, payload: dict[str, Any]) -> dict[str, Any]:
    """Turn a full-shape fixture (``{value, evidence[, unit]}`` leaves) into the LLM's list format.

    Only non-null values are listed, as the real model does. A null quote becomes ``""``
    because the real output schema requires a string.
    """
    items: list[dict[str, Any]] = []
    for spec in schema.specs:
        holder: Any = payload.get(spec.group) if spec.group else payload
        leaf = holder.get(spec.name) if isinstance(holder, dict) else None
        if not isinstance(leaf, dict) or leaf.get("value") is None:
            continue
        items.append(
            {
                "path": spec.path,
                "value": leaf["value"],
                "evidence": leaf.get("evidence") or "",
                "unit": leaf.get("unit") or "",
            }
        )
    return {"fields": items}


def parsed_response(schema: ClinicSchema, payload: dict[str, Any]) -> dict[str, Any]:
    """What ``with_structured_output(..., include_raw=True)`` returns on success.

    ``payload`` is a full-shape fixture; it is converted to the sparse list the model returns.
    """
    sparse = to_sparse(schema, payload)
    model = build_sparse_model(schema).model_validate(sparse)
    return {"raw": AIMessage(content=json.dumps(sparse)), "parsed": model, "parsing_error": None}


def raw_response(payload: dict[str, Any]) -> dict[str, Any]:
    """A response whose parsing failed: only the raw tool-call arguments are usable.

    ``payload`` is used as is (it is already in the model's own list format).
    """
    return {
        "raw": AIMessage(
            content="", tool_calls=[{"name": "SparseExtraction", "args": payload, "id": "1"}]
        ),
        "parsed": None,
        "parsing_error": ValueError("parsing failed"),
    }


def text_response(payload: dict[str, Any] | str) -> dict[str, Any]:
    """A ``json_schema`` response whose parsing failed: the JSON is only in the message text."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return {"raw": AIMessage(content=text), "parsed": None, "parsing_error": ValueError("x")}


def empty_response() -> dict[str, Any]:
    """A response with no tool call and nothing parsed."""
    return {"raw": AIMessage(content="sorry"), "parsed": None, "parsing_error": ValueError("none")}


class FakeStructuredLLM:
    """Returns scripted responses in order and records every call's messages.

    An item that is an ``Exception`` is raised instead of returned. Asking for
    more responses than scripted fails the test, which catches a retry loop that
    runs too long.
    """

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Any]] = []

    def invoke(self, input: Any, /) -> Any:
        self.calls.append(list(input))
        if not self._responses:
            raise AssertionError("unexpected extra LLM call")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_context(
    schema: ClinicSchema,
    llm: Any,
    output_dir: Path,
    *,
    model: str | None = "test-model",
    delete_audio: bool = False,
) -> RunContext:
    """A pipeline context with the mock STT provider and no .env."""
    settings = Settings(_env_file=None, llm_model=model)  # pyright: ignore[reportCallIssue]
    return RunContext(
        schema=schema,
        settings=settings,
        stt=MockSttProvider(),
        llm=llm,
        output_dir=output_dir,
        delete_audio=delete_audio,
    )
