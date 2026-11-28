"""Stage 1 input: STT provider interface and the mock/fixture provider.

No vendor is hardcoded outside :func:`build_provider`. The real Hugging Face
Whisper provider arrives in Phase 6 behind the same protocol.
"""

import logging
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)


class SpeechInputError(Exception):
    """The audio or transcript input is missing or unusable."""


class EmptyAudioError(SpeechInputError):
    """The audio file is missing content (zero bytes)."""


class EmptyTranscriptError(SpeechInputError):
    """The transcript has no usable text."""


class SttProvider(Protocol):
    """Turns an audio file into raw transcript text."""

    def transcribe(self, audio_path: Path) -> str: ...


class MockSttProvider:
    """Fixture provider: ``foo.wav`` is "transcribed" by reading ``foo.txt``."""

    def transcribe(self, audio_path: Path) -> str:
        sidecar = audio_path.with_suffix(".txt")
        if not sidecar.is_file():
            raise SpeechInputError("mock STT needs a sidecar transcript next to the audio file")
        return read_transcript_file(sidecar)


def read_transcript_file(path: Path) -> str:
    """Read a UTF-8 transcript file and return its raw text."""
    if not path.is_file():
        raise SpeechInputError(f"transcript file not found: {path.name}")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise SpeechInputError(f"transcript file could not be read: {path.name}") from exc
    if not text.strip():
        raise EmptyTranscriptError("transcript file is empty")
    logger.info("read transcript file (%d chars)", len(text))
    return text


def check_audio_file(audio_path: Path) -> None:
    """Cheap fail-fast checks, run before any provider is called."""
    if not audio_path.is_file():
        raise SpeechInputError(f"audio file not found: {audio_path.name}")
    if audio_path.stat().st_size == 0:
        raise EmptyAudioError("audio file is empty")


def transcribe_audio(provider: SttProvider, audio_path: Path) -> str:
    """Validate the audio file, run the provider, and reject empty output."""
    check_audio_file(audio_path)
    text = provider.transcribe(audio_path)
    if not text.strip():
        raise EmptyTranscriptError("STT returned an empty transcript")
    logger.info("transcribed audio (%d chars)", len(text))
    return text


def build_provider(name: str) -> SttProvider:
    """Select an STT provider by config value (``STT_PROVIDER``)."""
    if name == "mock":
        return MockSttProvider()
    if name == "hf_whisper":
        raise NotImplementedError("hf_whisper provider is planned for Phase 6")
    raise ValueError(f"unknown STT provider: {name!r} (expected 'mock' or 'hf_whisper')")
