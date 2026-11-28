"""Light transcript cleanup for single-speaker dictation.

Only removes noise (whitespace, filler sounds, immediate word repeats) and
reformats numbers that are already digits. It never converts spoken number
words and never touches negations, units, or medical terms, because evidence
quotes must stay faithful to what was said.
"""

import logging
import re
import unicodedata

from clinvoice.models import Transcript, TranscriptSource
from clinvoice.speech.stt import EmptyTranscriptError

logger = logging.getLogger(__name__)

# Case matters on purpose: "ER" (emergency room) must survive, "er" must not.
_FILLER = re.compile(r"\b(?:[Uu]m+|[Uu]h+|[Ee]rm?|[Ee]rr|[Aa]h+|[Hh]mm+)\b,?")
_SPACE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:?!])")
_DOUBLE_COMMA = re.compile(r",(?:\s*,)+")
# Immediate repeat of an alphabetic word ("the the"). Tokens with digits are never collapsed.
_REPEAT = re.compile(r"(?<!\w)([A-Za-z]+)(?:\s+\1(?!\w))+", re.IGNORECASE)
_SPACED_SLASH = re.compile(r"(\d)\s*/\s*(\d)")
_SPOKEN_POINT = re.compile(r"(?<!\w)(\d+)\s+point\s+(\d+)(?!\w)", re.IGNORECASE)
_THOUSANDS = re.compile(r"(?<![\w,])(\d{1,3}(?:,\d{3})+)(?![\w,])")


def clean_text(raw: str) -> str:
    """Return ``raw`` with fillers, repeats and number formatting tidied."""
    text = unicodedata.normalize("NFC", raw)
    text = _FILLER.sub(" ", text)
    text = _SPACE.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _DOUBLE_COMMA.sub(",", text)
    text = _REPEAT.sub(r"\1", text)
    text = _SPACED_SLASH.sub(r"\1/\2", text)
    text = _SPOKEN_POINT.sub(r"\1.\2", text)
    text = _THOUSANDS.sub(lambda m: m.group(1).replace(",", ""), text)
    # Drop orphan punctuation left at the start by a removed leading filler.
    return text.lstrip(" ,.;").rstrip(" ,")


def to_transcript(raw: str, source: TranscriptSource) -> Transcript:
    """Build the shared :class:`Transcript`; reject input with no usable text."""
    clean = clean_text(raw)
    if not clean:
        raise EmptyTranscriptError("transcript has no usable text after cleanup")
    logger.info("preprocessed transcript (%d -> %d chars)", len(raw), len(clean))
    return Transcript(raw=raw, clean=clean, source=source)
