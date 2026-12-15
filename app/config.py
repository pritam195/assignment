"""Application configuration loaded from environment variables via pydantic-settings.

Design note:
    Using `pydantic-settings` (`BaseSettings`) gives automatic `.env` loading,
    environment variable overrides, and startup validation (e.g., catching an
    unsupported `LLM_PROVIDER` before the app serves traffic).
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed runtime configuration for the Conversational Movie Assistant API."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Conversational Movie Assistant"
    log_level: str = "INFO"

    database_path: str = str(BASE_DIR / "data" / "movies.db")

    # LLM provider selection ("ollama" for local default, "openai" for cloud API)
    llm_provider: Literal["ollama", "openai"] = "ollama"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    max_retrieved_movies: int = Field(default=5, ge=1, le=50)

    # Hybrid semantic search configuration
    embedding_model: str = "all-MiniLM-L6-v2"
    semantic_min_score: float = Field(default=0.30, ge=0.0, le=1.0)

    @field_validator("llm_provider", mode="before")
    @classmethod
    def normalize_provider(cls, value: object) -> object:
        """Normalize provider names so values like 'OLLAMA' work cleanly."""
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: object) -> object:
        """Normalize log level to uppercase."""
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("openai_api_key", mode="before")
    @classmethod
    def empty_str_to_none(cls, value: object) -> object:
        """Treat blank OPENAI_API_KEY='' in `.env` as unset (None)."""
        if isinstance(value, str) and not value.strip():
            return None
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings object (call `get_settings.cache_clear()` in tests)."""
    return Settings()
