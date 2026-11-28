"""PHI-safe logging (design rule 9).

No code path logs transcripts on purpose. :class:`RedactingFilter` is defense in
depth: it masks identifier-like text and any registered literal (for example the
patient name found in this run) in every record, including exception text.
"""

import logging
import re
import threading
from collections.abc import Iterable

REDACTED = "[REDACTED]"

_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:HN|H\.N\.)\s*[:#]?\s*[A-Za-z0-9-]{3,}", re.IGNORECASE),
    re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?\b"),
    re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b"),
    re.compile(r"(?<!\w)\+?\d[\d\s-]{7,}\d(?!\w)"),
)
_MIN_LITERAL_LENGTH = 3


class RedactingFilter(logging.Filter):
    """Masks PHI-like patterns and registered literals in log records."""

    def __init__(self) -> None:
        super().__init__()
        self._literals: set[str] = set()
        self._lock = threading.Lock()

    def register(self, values: Iterable[str]) -> None:
        """Add values (patient name, HN, ...) that must never appear in logs."""
        with self._lock:
            self._literals.update(
                v.strip() for v in values if len(v.strip()) >= _MIN_LITERAL_LENGTH
            )

    def clear(self) -> None:
        with self._lock:
            self._literals.clear()

    def redact(self, text: str) -> str:
        with self._lock:
            literals = sorted(self._literals, key=len, reverse=True)
        for literal in literals:
            text = re.sub(re.escape(literal), REDACTED, text, flags=re.IGNORECASE)
        for pattern in _PATTERNS:
            text = pattern.sub(REDACTED, text)
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = self.redact(record.getMessage())
        record.args = None
        if record.exc_info:
            # Format now and scrub, so tracebacks cannot leak input values.
            record.exc_text = self.redact(logging.Formatter().formatException(record.exc_info))
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = self.redact(record.exc_text)
        return True


# One shared filter so the pipeline can register values it discovers during a run.
redactor = RedactingFilter()


def configure_logging(level: int = logging.INFO) -> None:
    """Send logs to stderr through the redacting filter. Safe to call more than once."""
    root = logging.getLogger()
    root.setLevel(level)
    for handler in root.handlers:
        if redactor not in handler.filters:
            handler.addFilter(redactor)
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        handler.addFilter(redactor)
        root.addHandler(handler)
