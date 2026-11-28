"""Gradio-free logic behind the web UI: build run contexts, run the pipeline, format results.

This is a wiring layer like ``run.py``: it calls ``graph.run_pipeline`` and contains no LLM
or extraction logic. Everything here is plain Python so it can be unit tested without a
server. The UI is run-and-view only; results are never edited here.
"""

import json
import logging
import re
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import JsonValue, ValidationError

from clinvoice.agent.extractor import ExtractorConfigError, StructuredLLM, build_llm
from clinvoice.agent.schema_loader import (
    SchemaError,
    list_clinics,
    load_schema,
    resolve_schema_path,
)
from clinvoice.config import CLINIC_NAME_PATTERN, Settings
from clinvoice.graph import PipelineError, RunContext, run_pipeline
from clinvoice.logging_utils import redactor
from clinvoice.models import ClinicSchema, OutputDocument
from clinvoice.speech.stt import SpeechInputError, SttProvider, build_provider

logger = logging.getLogger(__name__)

# Cheap fail-fast bound on pasted text, checked before any LLM call (design rule 11).
MAX_TRANSCRIPT_CHARS = 20_000

FIELD_HEADERS = ["field", "value", "unit", "evidence"]
COMPUTED_HEADERS = ["field", "value", "unit", "inputs"]
FLAG_HEADERS = ["field", "kind", "message", "value"]

# Errors whose messages are written by this project and never contain transcript text.
_EXPECTED_ERRORS = (
    SchemaError,
    SpeechInputError,
    ExtractorConfigError,
    NotImplementedError,
    PipelineError,
    ValueError,
)

LlmBuilder = Callable[[ClinicSchema, Settings], StructuredLLM]


class UiError(Exception):
    """A problem to show to the user. The message is PHI-safe (already redacted)."""


@dataclass(frozen=True)
class RunResult:
    document: OutputDocument
    output_path: Path


# --------------------------------------------------------------------------- #
# Run contexts
# --------------------------------------------------------------------------- #


class ContextFactory:
    """Builds a :class:`RunContext` per run. Settings are read once; schema and LLM are cached.

    ``llm_builder`` is injectable so tests can pass a fake LLM without an API key, the same
    way ``run.main(..., llm=...)`` does.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        llm_builder: LlmBuilder = build_llm,
        stt: SttProvider | None = None,
        output_dir: Path | None = None,
    ) -> None:
        self._settings = settings
        self._llm_builder = llm_builder
        self._stt = stt
        self._output_dir = output_dir or settings.data_dir / "output"
        self._schemas: dict[str, ClinicSchema] = {}
        self._llms: dict[str, StructuredLLM] = {}
        self._lock = threading.Lock()

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    def clinics(self) -> list[str]:
        return list_clinics(self._settings.schemas_dir)

    def default_clinic(self) -> str | None:
        """The ``CLINIC`` setting if that schema exists, otherwise the first clinic."""
        clinics = self.clinics()
        if self._settings.clinic in clinics:
            return self._settings.clinic
        return clinics[0] if clinics else None

    def schema(self, clinic: str) -> ClinicSchema:
        with self._lock:
            cached = self._schemas.get(clinic)
        if cached is not None:
            return cached
        schema = load_schema(resolve_schema_path(clinic, self._settings.schemas_dir))
        with self._lock:
            self._schemas[clinic] = schema
        return schema

    def llm(self, clinic: str) -> StructuredLLM:
        """The structured LLM for a clinic. Raises ``ExtractorConfigError`` without key/model."""
        with self._lock:
            cached = self._llms.get(clinic)
        if cached is not None:
            return cached
        llm = self._llm_builder(self.schema(clinic), self._settings)
        with self._lock:
            self._llms[clinic] = llm
        return llm

    def config_problem(self) -> str | None:
        """Why runs cannot work right now (missing key, model or schemas), or ``None``."""
        clinic = self.default_clinic()
        if clinic is None:
            return f"no clinic schemas found in {self._settings.schemas_dir}"
        try:
            self.llm(clinic)
        except (ExtractorConfigError, SchemaError) as exc:
            return str(exc)
        return None

    def build(self, clinic: str, *, delete_audio: bool = False) -> RunContext:
        stt = self._stt if self._stt is not None else build_provider(self._settings.stt_provider)
        return RunContext(
            schema=self.schema(clinic),
            settings=self._settings,
            stt=stt,
            llm=self.llm(clinic),
            output_dir=self._output_dir,
            delete_audio=delete_audio,
        )


# --------------------------------------------------------------------------- #
# Example dictations (examples/<clinic>/*.txt, discovered from the folder)
# --------------------------------------------------------------------------- #


def list_examples(examples_dir: Path, clinic: str | None) -> list[Path]:
    """Example dictation files for a clinic, sorted. Unknown or invalid clinic gives ``[]``."""
    if not clinic or not re.fullmatch(CLINIC_NAME_PATTERN, clinic):
        return []
    folder = examples_dir / clinic
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.glob("*.txt") if p.is_file())


def example_label(path: Path) -> str:
    """Human label from a file name: ``knee_pain_followup.txt`` -> ``Knee pain followup``."""
    return path.stem.replace("_", " ").replace("-", " ").capitalize()


def example_choices(examples_dir: Path, clinic: str | None) -> list[tuple[str, str]]:
    """``(label, file stem)`` pairs for a dropdown. Only the stem leaves the server."""
    return [(example_label(p), p.stem) for p in list_examples(examples_dir, clinic)]


def read_example(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def load_example(examples_dir: Path, clinic: str | None, name: str | None) -> str:
    """Text of one example, looked up by stem among the clinic's examples only.

    The name comes from the browser, so it is never used as a path: this cannot read
    files outside ``examples/<clinic>/``.
    """
    if not name:
        raise UiError("Choose an example first.")
    for path in list_examples(examples_dir, clinic):
        if path.stem == name:
            return read_example(path)
    raise UiError("That example is not available for the selected clinic.")


# --------------------------------------------------------------------------- #
# Running the pipeline
# --------------------------------------------------------------------------- #


def _require_clinic(clinic: str | None) -> str:
    if not clinic:
        raise UiError("Choose a clinic first.")
    return clinic


def _execute(
    context_factory: ContextFactory,
    clinic: str,
    *,
    delete_audio: bool,
    transcript_path: Path | None = None,
    audio_path: Path | None = None,
) -> RunResult:
    """Build the context, run the graph, parse the written file. Always clears the redactor."""
    try:
        try:
            context = context_factory.build(clinic, delete_audio=delete_audio)
            output_path = run_pipeline(
                context, transcript_path=transcript_path, audio_path=audio_path
            )
        except ValidationError as exc:
            # A ValueError subclass whose text can echo input values: never shown or logged.
            logger.error("UI run failed on a data validation error")
            raise UiError("The run failed on invalid data. See the server log.") from exc
        except _EXPECTED_ERRORS as exc:
            message = redactor.redact(str(exc))
            logger.warning("UI run failed (%s): %s", type(exc).__name__, message)
            raise UiError(message) from exc
        try:
            document = OutputDocument.model_validate_json(output_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            # Validation messages can echo field values, so they are not shown or logged.
            logger.error("could not read back the output file (%s)", type(exc).__name__)
            raise UiError("The output file was written but could not be read back.") from exc
        logger.info("UI run finished: %s (status=%s)", output_path.name, document.status)
        return RunResult(document=document, output_path=output_path)
    finally:
        # A long-lived server would otherwise keep every patient name it has ever seen.
        redactor.clear()


def run_transcript(
    text: str | None, clinic: str | None, *, context_factory: ContextFactory
) -> RunResult:
    """Run pasted transcript text through the pipeline.

    The text is written to a file in a temporary folder that is deleted right after the
    run, so no extra copy of the dictation is kept.
    """
    clinic = _require_clinic(clinic)
    if text is None or not text.strip():
        raise UiError("The transcript is empty. Paste a dictation or load an example.")
    if len(text) > MAX_TRANSCRIPT_CHARS:
        raise UiError(f"The transcript is too long (limit {MAX_TRANSCRIPT_CHARS} characters).")
    with tempfile.TemporaryDirectory(prefix="clinvoice-ui-") as tmp:
        transcript_path = Path(tmp) / "transcript.txt"
        transcript_path.write_text(text, encoding="utf-8")
        return _execute(
            context_factory, clinic, delete_audio=False, transcript_path=transcript_path
        )


def run_audio(
    audio_path: str | Path | None,
    clinic: str | None,
    *,
    delete_audio: bool,
    context_factory: ContextFactory,
) -> RunResult:
    """Run an audio file through STT and the rest of the pipeline."""
    clinic = _require_clinic(clinic)
    if not audio_path:
        raise UiError("No audio yet. Record or upload a dictation first.")
    return _execute(context_factory, clinic, delete_audio=delete_audio, audio_path=Path(audio_path))


# --------------------------------------------------------------------------- #
# View helpers (pure)
# --------------------------------------------------------------------------- #


def format_value(value: JsonValue) -> str:
    """Display text for a JSON value. ``[]`` and ``false`` stay visible (recorded negatives)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _is_leaf(node: JsonValue) -> bool:
    return isinstance(node, dict) and "value" in node


def _iter_leaves(
    fields: dict[str, JsonValue], prefix: str = ""
) -> list[tuple[str, dict[str, JsonValue]]]:
    leaves: list[tuple[str, dict[str, JsonValue]]] = []
    for key, node in fields.items():
        path = f"{prefix}{key}"
        if _is_leaf(node):
            assert isinstance(node, dict)
            leaves.append((path, node))
        elif isinstance(node, dict):
            leaves.extend(_iter_leaves(node, f"{path}."))
    return leaves


def fields_rows(doc: OutputDocument, *, include_unmentioned: bool = False) -> list[list[str]]:
    """Flatten nested ``fields`` into ``field | value | unit | evidence`` rows.

    Unmentioned (``null``) fields are hidden unless ``include_unmentioned`` is set.
    """
    rows: list[list[str]] = []
    for path, leaf in _iter_leaves(doc.fields):
        value = leaf.get("value")
        if value is None and not include_unmentioned:
            continue
        rows.append(
            [
                path,
                format_value(value),
                format_value(leaf.get("unit")),
                format_value(leaf.get("evidence")),
            ]
        )
    return rows


def computed_rows(doc: OutputDocument) -> list[list[str]]:
    return [
        [path, format_value(item.value), item.unit or "", ", ".join(item.inputs)]
        for path, item in doc.computed.items()
    ]


def flags_rows(doc: OutputDocument) -> list[list[str]]:
    return [[f.field, f.kind, f.message, format_value(f.value)] for f in doc.flags]


def red_flags_markdown(doc: OutputDocument) -> str:
    """The banner shown above everything else (design rule 6)."""
    if doc.status != "ok":
        return (
            "### Red flags not checked\n"
            "Extraction needs review, so no checks were run on this draft. "
            "Read the dictation itself for urgent findings."
        )
    if not doc.red_flags:
        return "### No red flags\nNo red-flag rule in the clinic schema was triggered."
    lines = [f"### RED FLAGS ({len(doc.red_flags)})"]
    lines.extend(f"- **{flag.field}**: {flag.message}" for flag in doc.red_flags)
    return "\n".join(lines)


def status_markdown(doc: OutputDocument, output_path: Path | None = None) -> str:
    if doc.status == "ok":
        lines = ["**Status: ok** (draft for clinician review)"]
    else:
        lines = ["**Status: needs_review** (validation failed; values were not filled)"]
    lines.append(
        f"Schema `{doc.schema_name}` v`{doc.schema_version}` · model `{doc.model or 'unset'}` "
        f"· run `{doc.run_id}`"
    )
    if output_path is not None:
        lines.append(f"Written to `{output_path}`")
    if doc.errors:
        lines.append("Errors:\n" + "\n".join(f"- `{error}`" for error in doc.errors))
    return "\n\n".join(lines)
