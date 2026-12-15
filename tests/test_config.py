"""Tests for pydantic-settings environment configuration."""

import pytest
from pydantic import ValidationError

from app.config import Settings, get_settings


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default provider should be local Ollama with no hardcoded OpenAI key."""
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)

    settings = Settings(_env_file=None)
    assert settings.llm_provider == "ollama"
    assert settings.ollama_model == "llama3.2"
    assert settings.openai_api_key is None


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables should override default configuration values."""
    monkeypatch.setenv("LLM_PROVIDER", "OPENAI")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-placeholder")
    monkeypatch.setenv("MAX_RETRIEVED_MOVIES", "10")

    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.llm_provider == "openai"
        assert settings.openai_api_key == "sk-test-placeholder"
        assert settings.max_retrieved_movies == 10
    finally:
        get_settings.cache_clear()


def test_empty_openai_key_becomes_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty OPENAI_API_KEY string should normalize to None."""
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    settings = Settings(_env_file=None)
    assert settings.openai_api_key is None


def test_invalid_llm_provider_raises_validation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported LLM_PROVIDER values should fail fast via Pydantic validation."""
    monkeypatch.setenv("LLM_PROVIDER", "unknown-provider")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
