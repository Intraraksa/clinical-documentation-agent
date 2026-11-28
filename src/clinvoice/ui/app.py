"""Gradio web UI: choose a clinic, paste or load a dictation (or upload audio), run, view the JSON.

Run and view only: results are never edited here, and nothing is sent anywhere. The server
binds to 127.0.0.1 with no share link and analytics off (design rule 8).

    uv run python -m clinvoice.ui
"""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

try:
    import gradio as gr
    from gradio.themes import Soft
except ModuleNotFoundError as exc:  # pragma: no cover - depends on the installed extras
    raise ModuleNotFoundError("the web UI needs the 'ui' extra: uv sync --extra ui") from exc

from clinvoice.config import load_settings
from clinvoice.logging_utils import configure_logging
from clinvoice.models import OutputDocument
from clinvoice.ui.handlers import (
    COMPUTED_HEADERS,
    FIELD_HEADERS,
    FLAG_HEADERS,
    ContextFactory,
    UiError,
    computed_rows,
    example_choices,
    fields_rows,
    flags_rows,
    load_example,
    red_flags_markdown,
    run_audio,
    run_transcript,
    status_markdown,
)

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
DEFAULT_PORT = 7860
DEFAULT_EXAMPLES_DIR = Path("examples")
# Every 5 minutes, delete Gradio's cached copies (uploaded audio, served JSON) older than 15.
DELETE_CACHE = (300, 900)

Mode = Literal["transcript", "audio"]

CSS = """
.rf-banner { border-radius: 8px; padding: 4px 14px; }
.rf-alert { border-left: 8px solid #dc2626; background: rgba(220, 38, 38, 0.10); }
.rf-clear { border-left: 8px solid #16a34a; background: rgba(22, 163, 74, 0.08); }
.rf-unknown { border-left: 8px solid #d97706; background: rgba(217, 119, 6, 0.10); }
"""

HEADER_MD = """# Clinical Voice Extraction
Turns a doctor's dictated summary into a structured JSON **draft for clinician review**.
Every extracted value carries the transcript quote it came from.

Each run sends the transcript to the Claude API (it costs money) and writes one file to the
output folder. This screen is run-and-view only; nothing is edited or pushed anywhere.
"""

AUDIO_NOTICE_MD = """**Audio is limited in this demo.** With `STT_PROVIDER=mock` the audio file is
"transcribed" by reading a sidecar `.txt` with the same name next to it, which browser uploads and
recordings do not have, so use the **Transcript** tab. Live speech-to-text needs
`STT_PROVIDER=hf_whisper`, which is planned for Phase 6 and not available yet.
"""


def _banner_classes(doc: OutputDocument | None) -> list[str]:
    if doc is None:
        return ["rf-banner"]
    if doc.status != "ok":
        return ["rf-banner", "rf-unknown"]
    return ["rf-banner", "rf-alert" if doc.red_flags else "rf-clear"]


class AppCallbacks:
    """Event handlers. Thin: they call ``handlers`` and turn ``UiError`` into ``gr.Error``."""

    def __init__(self, context_factory: ContextFactory, examples_dir: Path) -> None:
        self.context_factory = context_factory
        self.examples_dir = examples_dir

    def example_dropdown_args(self, clinic: str | None) -> dict[str, Any]:
        choices = example_choices(self.examples_dir, clinic)
        return {"choices": choices, "value": choices[0][1] if choices else None}

    def on_clinic_change(self, clinic: str | None) -> gr.Dropdown:
        return gr.Dropdown(**self.example_dropdown_args(clinic))

    def on_load_example(self, clinic: str | None, name: str | None) -> str:
        try:
            return load_example(self.examples_dir, clinic, name)
        except UiError as exc:
            raise gr.Error(str(exc), print_exception=False) from exc

    def on_clear(self) -> tuple[Any, ...]:
        """Blank the result panel so an earlier patient's result never sits next to new input."""
        return (
            gr.Markdown(value="", elem_classes=_banner_classes(None)),
            "",
            [],
            [],
            [],
            None,
            None,
            None,
        )

    def on_run(
        self,
        mode: Mode,
        clinic: str | None,
        text: str | None,
        audio_path: str | None,
        delete_audio: bool,
        show_unmentioned: bool,
    ) -> tuple[Any, ...]:
        try:
            if mode == "audio":
                result = run_audio(
                    audio_path,
                    clinic,
                    delete_audio=delete_audio,
                    context_factory=self.context_factory,
                )
            else:
                result = run_transcript(text, clinic, context_factory=self.context_factory)
        except UiError as exc:
            raise gr.Error(str(exc), title="Run failed", print_exception=False) from exc
        except Exception as exc:
            # Logged through the redacting filter; the browser only gets a generic message.
            logger.exception("unexpected error in a UI run")
            raise gr.Error(
                "Unexpected error. See the server log.", title="Run failed", print_exception=False
            ) from exc

        doc = result.document
        return (
            gr.Markdown(value=red_flags_markdown(doc), elem_classes=_banner_classes(doc)),
            status_markdown(doc, result.output_path),
            fields_rows(doc, include_unmentioned=show_unmentioned),
            computed_rows(doc),
            flags_rows(doc),
            doc.model_dump(mode="json"),
            str(result.output_path),
            doc,
        )

    def on_toggle_unmentioned(
        self, doc: OutputDocument | None, show_unmentioned: bool
    ) -> list[list[str]]:
        if doc is None:
            return []
        return fields_rows(doc, include_unmentioned=show_unmentioned)


def _set_mode_transcript() -> Mode:
    return "transcript"


def _set_mode_audio() -> Mode:
    return "audio"


def build_app(context_factory: ContextFactory, examples_dir: Path) -> gr.Blocks:
    """Build the UI. Does not launch a server, so tests can construct it directly."""
    callbacks = AppCallbacks(context_factory, examples_dir)
    clinics = context_factory.clinics()
    default_clinic = context_factory.default_clinic()
    problem = context_factory.config_problem()

    with gr.Blocks(
        title="Clinical Voice Extraction",
        analytics_enabled=False,
        delete_cache=DELETE_CACHE,
    ) as demo:
        mode = gr.State("transcript")
        doc_state = gr.State(None)

        gr.Markdown(HEADER_MD)
        if problem is not None:
            gr.Markdown(
                f"**Setup needed:** {problem}. Set it in `.env` and restart; runs will fail "
                "until then.",
                elem_classes=["rf-banner", "rf-unknown"],
            )

        with gr.Row(equal_height=False):
            # ---- input column --------------------------------------------------------
            with gr.Column(scale=1, min_width=320):
                clinic = gr.Dropdown(
                    choices=clinics, value=default_clinic, label="Clinic", interactive=True
                )
                with gr.Tabs():
                    with gr.Tab("Transcript") as transcript_tab:
                        example = gr.Dropdown(
                            label="Example dictation (synthetic)",
                            interactive=True,
                            **callbacks.example_dropdown_args(default_clinic),
                        )
                        load_btn = gr.Button("Load example", variant="secondary", size="sm")
                        transcript = gr.Textbox(
                            label="Transcript",
                            lines=14,
                            max_lines=30,
                            placeholder="Paste the doctor's dictated summary, or load an example.",
                        )
                    with gr.Tab("Audio") as audio_tab:
                        gr.Markdown(AUDIO_NOTICE_MD)
                        audio = gr.Audio(
                            sources=["upload", "microphone"],
                            type="filepath",
                            label="Dictation audio",
                        )
                        delete_audio = gr.Checkbox(
                            value=True, label="Delete the audio after speech-to-text"
                        )
                run_btn = gr.Button("Run", variant="primary")

            # ---- result column -------------------------------------------------------
            with gr.Column(scale=2, min_width=360):
                red_flags = gr.Markdown(elem_classes=_banner_classes(None))
                status = gr.Markdown()
                with gr.Tabs():
                    with gr.Tab("Fields"):
                        show_unmentioned = gr.Checkbox(
                            value=False, label="Show unmentioned (null) fields"
                        )
                        fields_table = gr.Dataframe(
                            headers=FIELD_HEADERS,
                            value=[],
                            interactive=False,
                            wrap=True,
                            show_label=False,
                        )
                    with gr.Tab("Computed and flags"):
                        computed_table = gr.Dataframe(
                            headers=COMPUTED_HEADERS,
                            value=[],
                            label="Computed by code (e.g. BMI)",
                            interactive=False,
                            wrap=True,
                        )
                        flags_table = gr.Dataframe(
                            headers=FLAG_HEADERS,
                            value=[],
                            label="Flags (out of range, unverified evidence, ...)",
                            interactive=False,
                            wrap=True,
                        )
                    with gr.Tab("JSON"):
                        json_view = gr.JSON(label="Output document")
                download = gr.File(label="Download JSON", interactive=False)

        # ---- events ------------------------------------------------------------------
        result_outputs = [
            red_flags,
            status,
            fields_table,
            computed_table,
            flags_table,
            json_view,
            download,
            doc_state,
        ]
        clinic.change(
            fn=callbacks.on_clinic_change,
            inputs=clinic,
            outputs=example,
            api_visibility="private",
        )
        load_btn.click(
            fn=callbacks.on_load_example,
            inputs=[clinic, example],
            outputs=transcript,
            api_visibility="private",
        )
        transcript_tab.select(fn=_set_mode_transcript, outputs=mode, api_visibility="private")
        audio_tab.select(fn=_set_mode_audio, outputs=mode, api_visibility="private")
        show_unmentioned.change(
            fn=callbacks.on_toggle_unmentioned,
            inputs=[doc_state, show_unmentioned],
            outputs=fields_table,
            api_visibility="private",
        )
        run_btn.click(fn=callbacks.on_clear, outputs=result_outputs, api_visibility="private").then(
            fn=callbacks.on_run,
            inputs=[mode, clinic, transcript, audio, delete_audio, show_unmentioned],
            outputs=result_outputs,
            api_name="run",
            concurrency_limit=1,  # one pipeline run (one LLM call chain) at a time
        )

    return demo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinvoice-ui", description="Local web UI for the dictation-to-JSON pipeline."
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port on 127.0.0.1")
    parser.add_argument(
        "--examples-dir",
        type=Path,
        default=DEFAULT_EXAMPLES_DIR,
        help="folder with example dictations, one subfolder per clinic (default: examples)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    configure_logging()
    factory = ContextFactory(load_settings())
    problem = factory.config_problem()
    if problem is not None:
        logger.warning("UI started without a working LLM configuration: %s", problem)
    demo = build_app(factory, args.examples_dir)
    demo.queue()
    demo.launch(
        server_name=HOST,
        server_port=args.port,
        share=False,
        theme=Soft(),
        css=CSS,
        allowed_paths=[str(factory.output_dir)],
    )


if __name__ == "__main__":
    main()
