import logging

import pytest

from clinvoice.logging_utils import REDACTED, RedactingFilter, configure_logging


@pytest.fixture
def flt() -> RedactingFilter:
    return RedactingFilter()


@pytest.mark.parametrize(
    "text",
    [
        "patient HN 5512345 seen",
        "hn: AB-12345",
        "email somchai@example.com",
        "dob 1966-03-04",
        "dob 04/03/1966",
        "call 081-234-5678",
    ],
)
def test_identifier_patterns_are_masked(flt: RedactingFilter, text: str) -> None:
    assert REDACTED in flt.redact(text)


def test_registered_literals_are_masked_case_insensitively(flt: RedactingFilter) -> None:
    flt.register(["Somchai Jaidee"])
    assert flt.redact("saw SOMCHAI jaidee today") == f"saw {REDACTED} today"


def test_short_literals_are_ignored(flt: RedactingFilter) -> None:
    flt.register(["ab"])
    assert flt.redact("a lab result") == "a lab result"


def test_clinical_numbers_are_not_masked(flt: RedactingFilter) -> None:
    text = "weight 82 kg, bp 120/80, pain 6 out of 10, 3 attempts"
    assert flt.redact(text) == text


def _record(msg: str, *args: object, exc_info: object = None) -> logging.LogRecord:
    return logging.LogRecord("t", logging.INFO, __file__, 1, msg, args or None, exc_info)  # type: ignore[arg-type]


def test_filter_masks_formatted_message(flt: RedactingFilter) -> None:
    flt.register(["Somchai"])
    record = _record("name=%s", "Somchai")
    assert flt.filter(record)
    assert record.getMessage() == f"name={REDACTED}"


def test_filter_scrubs_tracebacks(flt: RedactingFilter) -> None:
    flt.register(["Somchai"])
    try:
        raise ValueError("bad value Somchai")
    except ValueError:
        import sys

        record = _record("failed", exc_info=sys.exc_info())
    flt.filter(record)
    assert record.exc_info is None
    assert record.exc_text is not None
    assert "Somchai" not in record.exc_text
    assert "ValueError" in record.exc_text


def test_configure_logging_is_idempotent_and_installs_the_filter() -> None:
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        configure_logging()
        configure_logging()
        handlers_with_filter = [h for h in root.handlers if h.filters]
        assert handlers_with_filter
        assert all(len(h.filters) == 1 for h in handlers_with_filter if h not in before)
    finally:
        for handler in root.handlers[:]:
            if handler not in before:
                root.removeHandler(handler)
