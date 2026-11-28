"""Command line entry point: dictation (transcript or audio) in, JSON file path out.

uv run python -m clinvoice.run --schema schemas/orthopedics.json --transcript t.txt
uv run python -m clinvoice.run --schema schemas/orthopedics.json --audio dictation.wav
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from clinvoice.agent.extractor import ExtractorConfigError, StructuredLLM, build_llm
from clinvoice.agent.schema_loader import SchemaError, load_schema, resolve_schema_path
from clinvoice.config import load_settings
from clinvoice.graph import RunContext, run_pipeline
from clinvoice.logging_utils import configure_logging
from clinvoice.speech.stt import SpeechInputError, build_provider

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_ERROR = 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinvoice",
        description="Turn a doctor's dictated summary into a structured JSON file (draft).",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        help="clinic schema JSON (default: schemas/<CLINIC>.json from settings)",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--transcript", type=Path, help="transcript text file")
    source.add_argument(
        "--audio",
        type=Path,
        help="audio file to transcribe (kept by default; see --delete-audio)",
    )
    parser.add_argument(
        "--delete-audio",
        action="store_true",
        help="delete the --audio file after speech-to-text, also if a later step fails "
        "(privacy: audio is not kept past transcription)",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="where to write the JSON (default: <DATA_DIR>/output)"
    )
    return parser


def main(argv: Sequence[str] | None = None, *, llm: StructuredLLM | None = None) -> int:
    """Run the pipeline. ``llm`` can be injected (tests); otherwise it is built from settings."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.delete_audio and args.audio is None:
        parser.error("--delete-audio can only be used together with --audio")
    configure_logging()
    try:
        settings = load_settings()
        schema_path = args.schema or resolve_schema_path(settings.clinic, settings.schemas_dir)
        schema = load_schema(schema_path)
        context = RunContext(
            schema=schema,
            settings=settings,
            stt=build_provider(settings.stt_provider),
            llm=llm if llm is not None else build_llm(schema, settings),
            output_dir=args.output_dir or settings.data_dir / "output",
            delete_audio=args.delete_audio,
        )
        output_path = run_pipeline(context, transcript_path=args.transcript, audio_path=args.audio)
    except (SchemaError, SpeechInputError, ExtractorConfigError, NotImplementedError) as exc:
        # Messages from these errors are written by us and never contain transcript text.
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(output_path)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
