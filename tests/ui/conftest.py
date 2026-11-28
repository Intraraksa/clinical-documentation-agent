"""Shared helpers for the UI tests: a context factory with an injected fake LLM."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from clinvoice.config import Settings
from clinvoice.models import ClinicSchema
from clinvoice.ui.handlers import ContextFactory

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"

FactoryMaker = Callable[..., ContextFactory]


def ui_settings(schemas_dir: Path, *, model: str | None = "test-model") -> Settings:
    settings: dict[str, Any] = {"llm_model": model, "schemas_dir": schemas_dir}
    return Settings(_env_file=None, **settings)  # pyright: ignore[reportCallIssue]


@pytest.fixture
def examples_dir() -> Path:
    return EXAMPLES_DIR


@pytest.fixture
def make_factory(schemas_dir: Path, tmp_path: Path) -> FactoryMaker:
    """``make_factory(llm)`` -> a factory that always hands out ``llm`` (no API key needed)."""

    def _make(llm: Any) -> ContextFactory:
        def builder(schema: ClinicSchema, settings: Settings) -> Any:
            return llm

        return ContextFactory(
            ui_settings(schemas_dir), llm_builder=builder, output_dir=tmp_path / "out"
        )

    return _make
