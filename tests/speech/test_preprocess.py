import re

import pytest

from clinvoice.models import Transcript
from clinvoice.speech.preprocess import clean_text, to_transcript
from clinvoice.speech.stt import EmptyTranscriptError


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Um, the patient has pain", "the patient has pain"),
        ("pain uh in the knee", "pain in the knee"),
        ("well, um, it hurts", "well, it hurts"),
        ("Hmm. He is fine", "He is fine"),
        ("the the patient", "the patient"),
        ("very very very severe", "very severe"),
        ("Left left knee", "Left knee"),
        ("the um the knee", "the knee"),
        ("a   b\n\n c\t d", "a b c d"),
    ],
)
def test_noise_is_removed(raw: str, expected: str) -> None:
    assert clean_text(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("blood pressure 120 / 80", "blood pressure 120/80"),
        ("blood pressure 120/ 80", "blood pressure 120/80"),
        ("height 1 point 75", "height 1.75"),
        ("temperature 37 point 5 degrees", "temperature 37.5 degrees"),
        ("glucose 1,200 mg", "glucose 1200 mg"),
    ],
)
def test_conservative_number_formatting(raw: str, expected: str) -> None:
    assert clean_text(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "review in twenty five days",
        "blood pressure one twenty over eighty",
        "pain is five out of ten",
        "heart rate 80, 100, 120",
        "digits 5 5 stay",
        "he went to the ER last month",
        "L4 L4 level",
    ],
)
def test_untouched_content(text: str) -> None:
    assert clean_text(text) == text


@pytest.mark.parametrize(
    "sentence",
    [
        "He denies bowel or bladder changes.",
        "The patient has no known drug allergies.",
        "She is not taking anticoagulants.",
        "Pain without numbness in the left knee.",
        "Paracetamol 500 mg twice daily.",
        "Weight 82 kg, height 1.75 m, BMI not recorded.",
        "Hemoglobin 13.5 g/dL, WBC 7500 per microliter.",
        "Right shoulder, not left, shows reduced abduction.",
    ],
)
def test_clinical_sentences_survive_verbatim(sentence: str) -> None:
    raw = f"Um, {sentence} uh"
    assert sentence in clean_text(raw)


def test_no_non_filler_token_is_dropped_from_fixture(transcripts_dir) -> None:
    raw = (transcripts_dir / "ortho_dictation_01.txt").read_text(encoding="utf-8")
    clean = clean_text(raw)

    def tokens(text: str) -> list[str]:
        return re.findall(r"[a-z][a-z-]*", text.lower())

    fillers = {"um", "uh", "hmm"}
    clean_tokens = set(tokens(clean))
    missing = {t for t in tokens(raw) if t not in fillers and t not in clean_tokens}
    assert missing == set()
    # Negations and the "ER" abbreviation are preserved.
    assert "denies bowel or bladder changes" in clean
    assert "no known drug allergies" in clean
    assert "ER" in clean


@pytest.mark.parametrize(
    "raw",
    [
        "Um, the the patient 120 / 80 uh, weight 1 point 5",
        "well, um, , it hurts",
        "plain text with nothing to change",
    ],
)
def test_clean_text_is_idempotent(raw: str) -> None:
    once = clean_text(raw)
    assert clean_text(once) == once


@pytest.mark.parametrize("raw", ["", "   \n\t ", "um uh hmm", "Um, uh."])
def test_to_transcript_rejects_no_usable_text(raw: str) -> None:
    with pytest.raises(EmptyTranscriptError):
        to_transcript(raw, "transcript_file")


def test_to_transcript_keeps_raw_and_clean() -> None:
    raw = "Um,  the the knee   hurts"
    transcript = to_transcript(raw, "transcript_file")
    assert isinstance(transcript, Transcript)
    assert transcript.raw == raw
    assert transcript.clean == "the knee hurts"
    assert transcript.source == "transcript_file"
