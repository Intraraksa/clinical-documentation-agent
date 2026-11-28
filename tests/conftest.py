"""Shared pytest fixtures.

Only tests marked ``eval`` may call the Anthropic API. For every other test the
API key is cleared so a normal ``uv run pytest`` can never hit the network, even
if a key is present in ``.env`` or the shell environment.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest

from clinvoice.agent.schema_loader import load_schema
from clinvoice.logging_utils import redactor
from clinvoice.models import ClinicSchema, Transcript
from clinvoice.speech.preprocess import to_transcript

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR = REPO_ROOT / "schemas"


@pytest.fixture(autouse=True)
def _clear_api_key(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    if request.node.get_closest_marker("eval") is None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    yield


CONFIG_ENV_VARS = (
    "CLINIC",
    "SCHEMAS_DIR",
    "DATA_DIR",
    "STT_PROVIDER",
    "STT_MODEL",
    "LLM_MODEL",
    "JUDGE_MODEL",
)


@pytest.fixture(autouse=True)
def _clear_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings must come from the test, never from the developer's shell."""
    for name in CONFIG_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _clear_redactor() -> Iterator[None]:
    """Identifiers registered by one test must not leak into the next."""
    redactor.clear()
    yield
    redactor.clear()


@pytest.fixture
def schemas_dir() -> Path:
    return SCHEMAS_DIR


@pytest.fixture
def transcripts_dir() -> Path:
    return REPO_ROOT / "tests" / "fixtures" / "transcripts"


@pytest.fixture
def extractions_dir() -> Path:
    return REPO_ROOT / "tests" / "fixtures" / "extractions"


@pytest.fixture
def ortho_schema(schemas_dir: Path) -> ClinicSchema:
    return load_schema(schemas_dir / "orthopedics.json")


@pytest.fixture
def ortho_transcript(transcripts_dir: Path) -> Transcript:
    raw = (transcripts_dir / "ortho_dictation_01.txt").read_text(encoding="utf-8")
    return to_transcript(raw, "transcript_file")
