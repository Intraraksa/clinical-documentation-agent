from pathlib import Path

import pytest
from pydantic import ValidationError

from clinvoice.agent.schema_loader import (
    SchemaError,
    list_clinics,
    load_schema,
    resolve_schema_path,
)
from clinvoice.config import load_settings


def test_default_clinic_is_orthopedics() -> None:
    assert load_settings(env_file=None).clinic == "orthopedics"


def test_clinic_can_be_set_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLINIC", "cardiology")
    assert load_settings(env_file=None).clinic == "cardiology"


def test_clinic_can_be_set_from_dotenv_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("CLINIC=ophthalmology\nSOMETHING_ELSE=1\n", encoding="utf-8")
    assert load_settings(env_file=env_file).clinic == "ophthalmology"


def test_environment_overrides_dotenv_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("CLINIC=ophthalmology\n", encoding="utf-8")
    monkeypatch.setenv("CLINIC", "cardiology")
    assert load_settings(env_file=env_file).clinic == "cardiology"


@pytest.mark.parametrize("bad", ["../secrets", "Cardiology", "", "a/b", "a b", "a.json"])
def test_invalid_clinic_names_are_rejected(bad: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLINIC", bad)
    with pytest.raises(ValidationError):
        load_settings(env_file=None)


def test_other_settings_defaults() -> None:
    settings = load_settings(env_file=None)
    assert settings.stt_provider == "mock"
    assert settings.stt_model == "openai/whisper-large-v3-turbo"
    assert settings.llm_model is None
    assert settings.schemas_dir == Path("schemas")


def test_invalid_stt_provider_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STT_PROVIDER", "somewhere-else")
    with pytest.raises(ValidationError):
        load_settings(env_file=None)


def test_list_clinics_returns_all_three(schemas_dir: Path) -> None:
    assert list_clinics(schemas_dir) == ["cardiology", "ophthalmology", "orthopedics"]


@pytest.mark.parametrize("clinic", ["orthopedics", "cardiology", "ophthalmology"])
def test_each_selected_clinic_loads_its_own_schema(
    clinic: str, schemas_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLINIC", clinic)
    settings = load_settings(env_file=None)
    schema = load_schema(resolve_schema_path(settings.clinic, schemas_dir))
    assert schema.name == clinic


def test_unknown_clinic_error_lists_available(schemas_dir: Path) -> None:
    with pytest.raises(SchemaError, match="cardiology, ophthalmology, orthopedics"):
        resolve_schema_path("dermatology", schemas_dir)


def test_resolve_rejects_path_traversal(schemas_dir: Path) -> None:
    with pytest.raises(SchemaError, match="invalid clinic name"):
        resolve_schema_path("../CLAUDE", schemas_dir)
