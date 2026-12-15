"""Unit tests for LLMClient implementations, prompt building, and ChatService."""

import sqlite3
from types import SimpleNamespace
from typing import Iterator

import httpx
from openai import APIConnectionError, AuthenticationError
import pytest

from app.config import Settings
from app.db.connection import get_connection
from app.db.schema import create_schema
from app.models.schemas import MovieRecord
from app.services.chat_service import (
    GROUNDED_SYSTEM_PROMPT,
    ChatService,
    build_user_prompt,
    format_movies_context,
)
from app.services.llm_client import (
    LLMClient,
    LLMConfigurationError,
    LLMProviderError,
    LLMTimeoutError,
    OllamaClient,
    OpenAIClient,
    create_llm_client,
)


@pytest.fixture()
def sample_db() -> Iterator[sqlite3.Connection]:
    """Small in-memory SQLite DB with realistic movie records."""
    conn = get_connection(":memory:")
    create_schema(conn)
    conn.execute("INSERT INTO genres (id, name) VALUES (28, 'Action'), (878, 'Science Fiction');")
    conn.execute(
        'INSERT INTO movies (id, title, year, overview, director, "cast", runtime, release_date) '
        "VALUES (27205, 'Inception', 2010, 'A thief steals secrets through dream-sharing.', "
        "'Christopher Nolan', 'Leonardo DiCaprio, Joseph Gordon-Levitt, Elliot Page', 148, '2010-07-15');"
    )
    conn.execute(
        "INSERT INTO ratings (movie_id, vote_average, vote_count) VALUES (27205, 8.3, 14000);"
    )
    conn.execute(
        "INSERT INTO movie_genres (movie_id, genre_id) VALUES (27205, 28), (27205, 878);"
    )
    conn.commit()
    try:
        yield conn
    finally:
        conn.close()


class _FakeLLM(LLMClient):
    """Test double for LLMClient."""

    provider_name = "fake"

    def __init__(self, response: str = "Mocked answer", error: Exception | None = None) -> None:
        super().__init__(max_retries=0)
        self.response = response
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if self.error is not None:
            raise self.error
        return self.response


def test_create_llm_client_selection() -> None:
    """Factory should choose Ollama or OpenAI based on Settings.llm_provider."""
    ollama = create_llm_client(Settings(_env_file=None, llm_provider="ollama"))
    assert isinstance(ollama, OllamaClient)

    with pytest.raises(LLMConfigurationError):
        create_llm_client(Settings(_env_file=None, llm_provider="openai", openai_api_key=None))

    openai_client = create_llm_client(
        Settings(_env_file=None, llm_provider="openai", openai_api_key="sk-test-key")
    )
    assert isinstance(openai_client, OpenAIClient)


def test_ollama_client_retries_transient_error_and_succeeds() -> None:
    """OllamaClient should retry transient 503 responses and return parsed content."""
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="Service unavailable")
        return httpx.Response(200, json={"message": {"content": "Inception is great!"}})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = OllamaClient(
        max_retries=2, backoff_seconds=0.0, http_client=http_client
    )
    result = client.generate("system", "user")
    assert result == "Inception is great!"
    assert attempts == 2


def test_ollama_client_raises_timeout_and_non_retryable_errors() -> None:
    """Timeouts exhaust retries into LLMTimeoutError; 400 fails immediately."""

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    timeout_client = OllamaClient(
        timeout_seconds=1.5,
        max_retries=1,
        backoff_seconds=0.0,
        http_client=httpx.Client(transport=httpx.MockTransport(timeout_handler)),
    )
    with pytest.raises(LLMTimeoutError):
        timeout_client.generate("sys", "usr")

    bad_req_attempts = 0

    def bad_request_handler(request: httpx.Request) -> httpx.Response:
        nonlocal bad_req_attempts
        bad_req_attempts += 1
        return httpx.Response(400, text="bad model")

    bad_client = OllamaClient(
        max_retries=2,
        backoff_seconds=0.0,
        http_client=httpx.Client(transport=httpx.MockTransport(bad_request_handler)),
    )
    with pytest.raises(LLMProviderError):
        bad_client.generate("sys", "usr")
    assert bad_req_attempts == 1


def test_openai_client_success_retry_and_auth_error() -> None:
    """OpenAIClient should retry connection errors and fail fast on auth errors."""
    attempts = 0

    class _FakeCompletions:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        def create(self, **kwargs: object) -> object:
            nonlocal attempts
            attempts += 1
            if self.mode == "flaky" and attempts == 1:
                raise APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))
            if self.mode == "auth_error":
                resp = httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com"))
                raise AuthenticationError("invalid key", response=resp, body=None)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Grounded OpenAI reply"))]
            )

    flaky_sdk = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions("flaky")))
    client = OpenAIClient(
        api_key="sk-test", max_retries=2, backoff_seconds=0.0, sdk_client=flaky_sdk  # type: ignore[arg-type]
    )
    assert client.generate("sys", "usr") == "Grounded OpenAI reply"
    assert attempts == 2

    attempts = 0
    auth_sdk = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions("auth_error")))
    bad_client = OpenAIClient(
        api_key="sk-bad", max_retries=2, backoff_seconds=0.0, sdk_client=auth_sdk  # type: ignore[arg-type]
    )
    with pytest.raises(LLMConfigurationError):
        bad_client.generate("sys", "usr")
    assert attempts == 1


def test_prompt_building_and_grounding_rules() -> None:
    """System prompt and compact context should enforce strict record grounding."""
    assert "ONLY" in GROUNDED_SYSTEM_PROMPT
    assert "Never invent" in GROUNDED_SYSTEM_PROMPT

    movie = MovieRecord(
        id=27205,
        title="Inception",
        year=2010,
        director="Christopher Nolan",
        genres=["Action", "Science Fiction"],
        cast=["Leonardo DiCaprio"],
        vote_average=8.3,
        vote_count=14000,
    )
    prompt = build_user_prompt("Tell me about Inception", [movie])
    assert "Inception (2010)" in prompt
    assert "Christopher Nolan" in prompt
    assert "Rating: 8.3/10" in prompt
    assert "None found" in format_movies_context([])


def test_chat_service_grounded_success_and_graceful_fallback(
    sample_db: sqlite3.Connection,
) -> None:
    """ChatService should return LLM output on success and template fallback on failure."""
    fake_llm = _FakeLLM(response="Inception (2010) was directed by Christopher Nolan.")
    service = ChatService(llm_client=fake_llm, max_retrieved_movies=5)

    ok = service.ask("tell me about Inception", sample_db)
    assert ok.intent == "movie_details"
    assert ok.used_fallback is False
    assert ok.answer == "Inception (2010) was directed by Christopher Nolan."
    assert len(ok.movies_used) == 1
    assert ok.entities.title == "Inception"
    assert len(fake_llm.calls) == 1
    assert "Inception (2010)" in fake_llm.calls[0][1]

    # When LLM fails, graceful template fallback preserves retrieved facts
    down_llm = _FakeLLM(error=LLMProviderError("Ollama is not running"))
    resilient_service = ChatService(llm_client=down_llm, max_retrieved_movies=5)
    fallback_resp = resilient_service.ask("tell me about Inception", sample_db)
    assert fallback_resp.used_fallback is True
    assert "Inception (2010)" in fallback_resp.answer
    assert "Christopher Nolan" in fallback_resp.answer
    assert "8.3/10" in fallback_resp.answer

    # When no DB records match, no hallucination occurs and LLM is not called
    fresh_llm = _FakeLLM(response="Should not be called")
    no_match_service = ChatService(llm_client=fresh_llm, use_llm_intent_fallback=False)
    empty_resp = no_match_service.ask("tell me about Totally Nonexistent Film", sample_db)
    assert empty_resp.movies_used == []
    assert "couldn't find" in empty_resp.answer.lower()
    assert fresh_llm.calls == []


def test_chat_service_session_followup(sample_db: sqlite3.Connection) -> None:
    """In-memory session_id history should resolve simple pronoun follow-ups."""
    fake_llm = _FakeLLM(response="Directed by Christopher Nolan.")
    service = ChatService(llm_client=fake_llm, max_retrieved_movies=5)

    first = service.ask("tell me about Inception", sample_db, session_id="s1")
    assert len(first.movies_used) == 1

    followup = service.ask("who directed it?", sample_db, session_id="s1")
    assert followup.entities.title == "Inception"
    assert len(followup.movies_used) == 1
    assert "RECENT CONVERSATION" in fake_llm.calls[1][1]
