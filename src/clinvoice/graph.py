"""LangGraph orchestration of the four stages (the only module that wires stages together).

    load_input (STT / transcript file) -> extract (LLM + validate + evidence)
        -> postprocess (BMI, ranges, red flags) -> write (JSON file)

When extraction ends in ``needs_review`` the graph skips postprocess and writes the
file straight away, so unvalidated model output is never post-processed.

Non-serializable dependencies (LLM, STT provider, schema, settings) travel in the
runtime context, not in the graph state.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from clinvoice.agent.extractor import StructuredLLM, extract
from clinvoice.config import Settings
from clinvoice.logging_utils import redactor
from clinvoice.models import (
    ClinicSchema,
    ExtractionResult,
    PostprocessResult,
    Transcript,
)
from clinvoice.output.writer import build_output, write_output
from clinvoice.postprocess import run_postprocess
from clinvoice.speech.preprocess import to_transcript
from clinvoice.speech.stt import SttProvider, read_transcript_file, transcribe_audio

logger = logging.getLogger(__name__)

# Fields whose extracted values are identifiers; they are masked in logs for this run.
_IDENTIFIER_FIELDS = ("patient_name", "hn")


class PipelineError(Exception):
    """The graph finished without writing an output file (should not happen)."""


class State(TypedDict, total=False):
    transcript_path: Path
    audio_path: Path
    transcript: Transcript
    extraction: ExtractionResult
    postprocess: PostprocessResult
    output_path: Path


@dataclass(frozen=True)
class RunContext:
    schema: ClinicSchema
    settings: Settings
    stt: SttProvider
    llm: StructuredLLM
    output_dir: Path
    # Default keeps the audio (it is reused during development, e.g. to measure WER).
    # A real deployment would turn this on: audio is not kept past transcription.
    delete_audio: bool = False


def _transcript(state: State) -> Transcript:
    transcript = state.get("transcript")
    if transcript is None:
        raise PipelineError("graph state has no transcript")
    return transcript


def _extraction(state: State) -> ExtractionResult:
    extraction = state.get("extraction")
    if extraction is None:
        raise PipelineError("graph state has no extraction result")
    return extraction


def _delete_audio(audio_path: Path) -> None:
    """Design rule 9 (opt-in): do not keep audio beyond the processing window."""
    try:
        audio_path.unlink(missing_ok=True)
    except OSError:
        logger.warning("could not delete the audio file after STT")
    else:
        logger.info("deleted audio file after STT")


def load_input(state: State, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Stage 1. Fails fast (missing/empty input) before any LLM call."""
    audio_path = state.get("audio_path")
    transcript_path = state.get("transcript_path")
    if (audio_path is None) == (transcript_path is None):
        raise ValueError("provide exactly one of transcript_path or audio_path")

    if audio_path is not None:
        try:
            raw = transcribe_audio(runtime.context.stt, audio_path)
        finally:
            if runtime.context.delete_audio:
                _delete_audio(audio_path)
        return {"transcript": to_transcript(raw, "audio")}

    assert transcript_path is not None
    return {"transcript": to_transcript(read_transcript_file(transcript_path), "transcript_file")}


def extract_node(state: State, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Stage 2. All LLM work happens in ``agent.extractor.extract``."""
    ctx = runtime.context
    result = extract(ctx.schema, _transcript(state), ctx.llm)
    _register_identifiers(ctx.schema, result)
    return {"extraction": result}


def _register_identifiers(schema: ClinicSchema, result: ExtractionResult) -> None:
    """Mask extracted patient identifiers in every later log line of this process."""
    values: list[str] = []
    for name in _IDENTIFIER_FIELDS:
        spec = schema.find_by_name(name)
        if spec is None or spec.group is not None:
            continue
        leaf = result.fields.get(spec.name)
        value = leaf.get("value") if isinstance(leaf, dict) else None
        if isinstance(value, str):
            values.append(value)
    redactor.register(values)


def route_after_extract(state: State) -> Literal["postprocess", "write"]:
    return "postprocess" if _extraction(state).status == "ok" else "write"


def postprocess_node(state: State, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Stage 3. Deterministic; sees only evidence-verified fields."""
    result = run_postprocess(runtime.context.schema, _extraction(state).fields)
    return {"postprocess": result}


def write_node(state: State, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Stage 4. Final step: write the JSON file. Nothing is pushed anywhere."""
    ctx = runtime.context
    document = build_output(
        transcript=_transcript(state),
        schema=ctx.schema,
        model=ctx.settings.llm_model,
        extraction=_extraction(state),
        postprocess=state.get("postprocess"),
    )
    return {"output_path": write_output(document, ctx.output_dir)}


def build_graph() -> Any:
    """Compile the pipeline graph."""
    builder = StateGraph(State, context_schema=RunContext)
    builder.add_node("load_input", load_input)
    builder.add_node("extract", extract_node)
    builder.add_node("postprocess", postprocess_node)
    builder.add_node("write", write_node)
    builder.add_edge(START, "load_input")
    builder.add_edge("load_input", "extract")
    builder.add_conditional_edges(
        "extract", route_after_extract, {"postprocess": "postprocess", "write": "write"}
    )
    builder.add_edge("postprocess", "write")
    builder.add_edge("write", END)
    return builder.compile()


def run_pipeline(
    context: RunContext,
    *,
    transcript_path: Path | None = None,
    audio_path: Path | None = None,
) -> Path:
    """Run the whole pipeline for one dictation and return the output file path."""
    state: State = {}
    if transcript_path is not None:
        state["transcript_path"] = transcript_path
    if audio_path is not None:
        state["audio_path"] = audio_path
    final = build_graph().invoke(state, context=context)
    output_path = final.get("output_path")
    if output_path is None:
        raise PipelineError("pipeline finished without writing an output file")
    return output_path
