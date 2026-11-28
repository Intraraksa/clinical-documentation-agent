from typing import Any

import pytest

from clinvoice.agent import extractor
from clinvoice.agent.extractor import ExtractorConfigError, build_llm
from clinvoice.config import load_settings
from clinvoice.models import ClinicSchema


class _FakeChatModel:
    def __init__(self) -> None:
        self.structured_args: tuple[Any, dict[str, Any]] | None = None

    def with_structured_output(self, schema: Any, **kwargs: Any) -> str:
        self.structured_args = (schema, kwargs)
        return "structured-llm"


def test_missing_model_fails_before_any_llm_is_built(
    ortho_schema: ClinicSchema, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(extractor, "init_chat_model", _boom)

    with pytest.raises(ExtractorConfigError, match="LLM_MODEL"):
        build_llm(ortho_schema, load_settings(env_file=None))


def test_missing_api_key_fails_before_any_llm_is_built(
    ortho_schema: ClinicSchema, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setattr(extractor, "init_chat_model", _boom)

    with pytest.raises(ExtractorConfigError, match="ANTHROPIC_API_KEY"):
        build_llm(ortho_schema, load_settings(env_file=None))


def test_builds_anthropic_model_with_json_schema_structured_output(
    ortho_schema: ClinicSchema, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    fake = _FakeChatModel()
    seen: dict[str, Any] = {}

    def fake_init(model: str, **kwargs: Any) -> _FakeChatModel:
        seen["model"] = model
        seen.update(kwargs)
        return fake

    monkeypatch.setattr(extractor, "init_chat_model", fake_init)

    llm = build_llm(ortho_schema, load_settings(env_file=None))

    assert llm == "structured-llm"
    assert seen == {"model": "some-model", "model_provider": "anthropic", "api_key": "test-key"}
    assert fake.structured_args is not None
    schema, kwargs = fake.structured_args
    assert schema.__name__ == "SparseExtraction"
    assert kwargs == {"method": "json_schema", "include_raw": True}


def _boom(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("init_chat_model must not be called")
