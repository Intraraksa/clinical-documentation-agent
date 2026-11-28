"""Stage 4: write the final JSON file. This is the last step; nothing is sent anywhere."""

import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path

from clinvoice.models import (
    ClinicSchema,
    ExtractionResult,
    OutputDocument,
    PostprocessResult,
    Transcript,
)

logger = logging.getLogger(__name__)

RUN_ID_LENGTH = 16


def compute_run_id(transcript: Transcript, schema: ClinicSchema) -> str:
    """Stable id from the transcript and the schema version.

    The same dictation with the same schema always maps to the same file name, so
    a re-run overwrites the file instead of creating a duplicate.
    """
    material = "\x1f".join((schema.name, schema.version, transcript.clean))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:RUN_ID_LENGTH]


def build_output(
    *,
    transcript: Transcript,
    schema: ClinicSchema,
    model: str | None,
    extraction: ExtractionResult,
    postprocess: PostprocessResult | None,
) -> OutputDocument:
    """Assemble the output document. Pure.

    ``postprocess`` is ``None`` when extraction needs review: nothing is computed
    or flagged from fields that never passed validation.
    """
    post = postprocess or PostprocessResult()
    return OutputDocument(
        run_id=compute_run_id(transcript, schema),
        status=extraction.status,
        schema_name=schema.name,
        schema_version=schema.version,
        model=model,
        source=transcript.source,
        fields=extraction.fields,
        computed=post.computed,
        flags=[*extraction.flags, *post.flags],
        red_flags=post.red_flags,
        errors=extraction.errors,
    )


def write_output(document: OutputDocument, output_dir: Path) -> Path:
    """Write ``<run_id>.json`` atomically, replacing any earlier file for the same run."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{document.run_id}.json"
    text = json.dumps(document.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"

    fd, tmp_name = tempfile.mkstemp(dir=output_dir, prefix=f".{document.run_id}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    logger.info("wrote output %s (status=%s)", target.name, document.status)
    return target
