"""LLM extraction with a validation retry loop (Stage 2).

Flow: prompt -> LLM (structured output) -> ``validate_extraction`` -> on errors,
feed them back and retry (at most ``MAX_RETRIES`` times) -> verify evidence
quotes in code -> ``ExtractionResult``.

The structured LLM is injected into :func:`extract`, so unit tests use a fake and
never touch the network. Only :func:`build_llm` talks to LangChain / Anthropic.
"""

import json
import logging
from typing import Any, Protocol

from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from clinvoice.agent.evidence import verify_evidence
from clinvoice.agent.prompt_builder import build_system_prompt, build_user_prompt
from clinvoice.agent.schema_loader import build_extraction_model
from clinvoice.agent.sparse import build_sparse_model, expand_sparse
from clinvoice.agent.validate import validate_extraction
from clinvoice.config import Settings
from clinvoice.models import ClinicSchema, ExtractionResult, Transcript

logger = logging.getLogger(__name__)

MAX_RETRIES = 2  # design rule 5: one initial attempt + at most two retries

_NO_OUTPUT_ERROR = "<root>: the response contained no structured output"


class ExtractorConfigError(Exception):
    """The LLM cannot be built: model id or API key is missing."""


class StructuredLLM(Protocol):
    """What :func:`extract` needs: a LangChain runnable built by :func:`build_llm`.

    Returns ``{"raw": AIMessage, "parsed": BaseModel | None, "parsing_error": ...}``.
    Tests inject a scripted fake with the same shape.
    """

    def invoke(self, input: Any, /) -> Any: ...


def build_llm(schema: ClinicSchema, settings: Settings) -> Runnable[Any, Any]:
    """Anthropic chat model returning the schema's extraction model plus the raw message.

    Fails fast, before any network call, if the model id or API key is missing.
    """
    if not settings.llm_model:
        raise ExtractorConfigError("LLM_MODEL is not set")
    if settings.anthropic_api_key is None or not settings.anthropic_api_key.get_secret_value():
        raise ExtractorConfigError("ANTHROPIC_API_KEY is not set")

    chat_model = init_chat_model(
        settings.llm_model,
        model_provider="anthropic",
        api_key=settings.anthropic_api_key.get_secret_value(),
    )
    # "json_schema" uses Claude's native structured outputs. The default ("function_calling")
    # forces a tool call, which is not supported on current Claude models. The compact
    # sparse model is used because the API caps optional/union parameters (see sparse.py).
    return chat_model.with_structured_output(
        build_sparse_model(schema), method="json_schema", include_raw=True
    )


def build_retry_message(errors: list[str]) -> str:
    """Feedback for the next attempt. Lists errors only; never repeats transcript text."""
    listed = "\n".join(f"- {error}" for error in errors)
    return (
        "Your previous output failed validation:\n"
        f"{listed}\n"
        "Return the complete corrected extraction. Keep every rule from the system "
        "prompt: only listed fields, null when not mentioned, verbatim evidence quotes."
    )


def _message_text(message: Any) -> str:
    """Text of a raw model message (a string, or a list of content blocks)."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def _payload(response: Any) -> dict[str, Any] | None:
    """The extraction as a plain dict, or None if the response had no structured output.

    Prefers the parsed model. If parsing failed, falls back to the raw message (the JSON
    text of a ``json_schema`` response, or the arguments of a tool call) so the errors can
    be produced and fed back by our own validator. ``parsing_error`` text is never used:
    it may echo input values.
    """
    if not isinstance(response, dict):
        return None
    parsed = response.get("parsed")
    if isinstance(parsed, BaseModel):
        return parsed.model_dump(mode="json")
    if isinstance(parsed, dict):
        return parsed

    raw = response.get("raw")
    text = _message_text(raw).strip()
    if text:
        try:
            decoded = json.loads(text)
        except ValueError:
            decoded = None
        if isinstance(decoded, dict):
            return decoded
    tool_calls = getattr(raw, "tool_calls", None) or []
    if tool_calls:
        args = tool_calls[0].get("args")
        if isinstance(args, dict):
            return args
    return None


def _blank_fields(schema: ClinicSchema) -> dict[str, Any]:
    return build_extraction_model(schema)().model_dump(mode="json")


def _needs_review(schema: ClinicSchema, errors: list[str], attempts: int) -> ExtractionResult:
    return ExtractionResult(
        status="needs_review",
        fields=_blank_fields(schema),
        errors=errors,
        attempts=attempts,
    )


def extract(
    schema: ClinicSchema,
    transcript: Transcript,
    llm: StructuredLLM,
    *,
    max_retries: int = MAX_RETRIES,
) -> ExtractionResult:
    """Extract fields from ``transcript.clean`` and verify them.

    Never returns ``status="ok"`` after an LLM failure or unresolved validation
    errors (design rules 5 and 11).
    """
    messages: list[AnyMessage] = [
        SystemMessage(content=build_system_prompt(schema)),
        HumanMessage(content=build_user_prompt(transcript.clean)),
    ]
    errors: list[str] = []
    attempts = 0

    for attempt in range(1, max_retries + 2):
        attempts = attempt
        try:
            response = llm.invoke(messages)
        except Exception as exc:  # network, auth, rate limit, ...
            # Log only the exception type: messages can contain request content.
            logger.error("LLM call failed on attempt %d (%s)", attempt, type(exc).__name__)
            return _needs_review(schema, [f"llm_call_failed: {type(exc).__name__}"], attempts)

        payload = _payload(response)
        if payload is None:
            errors = [_NO_OUTPUT_ERROR]
            logger.info("attempt %d returned no structured output", attempt)
            result_dict: dict[str, Any] = {}
        else:
            expanded, structure_errors = expand_sparse(schema, payload)
            validation = validate_extraction(schema, expanded)
            errors = [*structure_errors, *validation.errors]
            if not errors:
                verified, flags = verify_evidence(schema, expanded, transcript.clean)
                return ExtractionResult(
                    status="ok", fields=verified, flags=flags, attempts=attempts
                )
            result_dict = payload

        if attempt <= max_retries:
            messages.append(AIMessage(content=json.dumps(result_dict, ensure_ascii=False)))
            messages.append(HumanMessage(content=build_retry_message(errors)))

    logger.warning("extraction still invalid after %d attempts", attempts)
    return _needs_review(schema, errors, attempts)
