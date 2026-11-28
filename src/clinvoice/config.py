"""Runtime configuration, read from environment variables and ``.env``.

``CLINIC`` selects which clinic schema is active (``schemas/<CLINIC>.json``).
Change it in ``.env`` to switch clinics; no code change is needed.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

CLINIC_NAME_PATTERN = r"^[a-z0-9_-]+$"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    clinic: str = Field(default="orthopedics", pattern=CLINIC_NAME_PATTERN)
    schemas_dir: Path = Path("schemas")
    data_dir: Path = Path("data")

    stt_provider: Literal["mock", "hf_whisper"] = "mock"
    stt_model: str = "openai/whisper-large-v3-turbo"

    llm_model: str | None = None
    # Model that grades free-text fields in the eval; falls back to llm_model.
    judge_model: str | None = None
    # Read from ANTHROPIC_API_KEY (env or .env). Passed to the model explicitly because
    # ``extra="ignore"`` means .env values are not exported to os.environ.
    anthropic_api_key: SecretStr | None = None


def load_settings(env_file: Path | str | None = ".env") -> Settings:
    """Read settings from the environment and an env file.

    Pass ``env_file=None`` to ignore any ``.env`` (used by tests).
    """
    return Settings(_env_file=env_file)  # pyright: ignore[reportCallIssue]
