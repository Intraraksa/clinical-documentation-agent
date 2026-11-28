from pathlib import Path

import pytest

from clinvoice.speech.stt import (
    EmptyAudioError,
    EmptyTranscriptError,
    MockSttProvider,
    SpeechInputError,
    SttProvider,
    build_provider,
    read_transcript_file,
    transcribe_audio,
)


class _SpyProvider:
    def __init__(self, text: str = "hello") -> None:
        self.text = text
        self.calls = 0

    def transcribe(self, audio_path: Path) -> str:
        self.calls += 1
        return self.text


def _audio(tmp_path: Path, content: bytes = b"RIFF-fake") -> Path:
    path = tmp_path / "dictation.wav"
    path.write_bytes(content)
    return path


def test_read_transcript_file_returns_raw_text(tmp_path: Path) -> None:
    path = tmp_path / "t.txt"
    path.write_text("Um, left knee pain\n", encoding="utf-8")
    assert read_transcript_file(path) == "Um, left knee pain\n"


def test_read_transcript_file_strips_bom(tmp_path: Path) -> None:
    path = tmp_path / "t.txt"
    path.write_bytes(b"\xef\xbb\xbfleft knee")
    assert read_transcript_file(path) == "left knee"


def test_read_transcript_file_missing(tmp_path: Path) -> None:
    with pytest.raises(SpeechInputError):
        read_transcript_file(tmp_path / "nope.txt")


@pytest.mark.parametrize("content", ["", "  \n\t"])
def test_read_transcript_file_empty(tmp_path: Path, content: str) -> None:
    path = tmp_path / "t.txt"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(EmptyTranscriptError):
        read_transcript_file(path)


def test_read_transcript_file_not_utf8(tmp_path: Path) -> None:
    path = tmp_path / "t.txt"
    path.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(SpeechInputError):
        read_transcript_file(path)


def test_mock_provider_reads_sidecar(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    audio.with_suffix(".txt").write_text("knee pain", encoding="utf-8")
    assert MockSttProvider().transcribe(audio) == "knee pain"


def test_mock_provider_missing_sidecar(tmp_path: Path) -> None:
    with pytest.raises(SpeechInputError):
        MockSttProvider().transcribe(_audio(tmp_path))


def test_transcribe_audio_missing_file_never_calls_provider(tmp_path: Path) -> None:
    provider = _SpyProvider()
    with pytest.raises(SpeechInputError):
        transcribe_audio(provider, tmp_path / "missing.wav")
    assert provider.calls == 0


def test_transcribe_audio_zero_byte_file_never_calls_provider(tmp_path: Path) -> None:
    provider = _SpyProvider()
    with pytest.raises(EmptyAudioError):
        transcribe_audio(provider, _audio(tmp_path, b""))
    assert provider.calls == 0


def test_transcribe_audio_rejects_empty_provider_output(tmp_path: Path) -> None:
    with pytest.raises(EmptyTranscriptError):
        transcribe_audio(_SpyProvider("   "), _audio(tmp_path))


def test_transcribe_audio_returns_provider_text(tmp_path: Path) -> None:
    provider = _SpyProvider("left knee pain")
    assert transcribe_audio(provider, _audio(tmp_path)) == "left knee pain"
    assert provider.calls == 1


def test_transcribe_audio_does_not_delete_audio(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    transcribe_audio(_SpyProvider(), audio)
    assert audio.exists()


def test_build_provider_mock() -> None:
    provider: SttProvider = build_provider("mock")
    assert isinstance(provider, MockSttProvider)


def test_build_provider_hf_whisper_is_not_yet_available() -> None:
    with pytest.raises(NotImplementedError):
        build_provider("hf_whisper")


def test_build_provider_unknown() -> None:
    with pytest.raises(ValueError, match="unknown STT provider"):
        build_provider("something-else")
