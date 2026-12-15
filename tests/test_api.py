"""Integration tests for FastAPI endpoints, test SQLite DB, mocked LLM, and error paths."""

from pathlib import Path
import sqlite3
from typing import Iterator

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from app.api.routes import get_chat_service, get_db, get_embedder
from app.db.connection import db_connection, get_connection
from app.db.schema import create_schema
from app.main import create_app
from app.services.chat_service import ChatService
from app.services.hybrid_search import build_embeddings_index
from app.services.llm_client import LLMClient, LLMProviderError, LLMTimeoutError
import numpy as np


class _MockLLMClient(LLMClient):
    """Deterministic LLM double for FastAPI integration tests."""

    provider_name = "mock"

    def __init__(
        self,
        *,
        healthy: bool = True,
        reply: str = "Mocked grounded reply.",
        error: Exception | None = None,
    ) -> None:
        super().__init__(max_retries=0)
        self.healthy = healthy
        self.reply = reply
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if self.error is not None:
            raise self.error
        return self.reply

    def check_health(self) -> tuple[bool, str]:
        if self.healthy:
            return True, "Mock LLM reachable"
        return False, "Mock LLM down"


@pytest.fixture()
def test_db_path(tmp_path: Path) -> Path:
    """Create and seed a temporary file-backed SQLite DB for API integration tests."""
    db_file = tmp_path / "test_movies.db"
    with db_connection(db_file) as conn:
        create_schema(conn)
        conn.executemany(
            "INSERT INTO genres (id, name) VALUES (?, ?);",
            [(28, "Action"), (878, "Science Fiction"), (18, "Drama")],
        )
        conn.executemany(
            'INSERT INTO movies (id, title, year, overview, director, "cast", runtime, release_date) '
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
            [
                (
                    27205,
                    "Inception",
                    2010,
                    "A thief steals corporate secrets through dream-sharing.",
                    "Christopher Nolan",
                    "Leonardo DiCaprio, Joseph Gordon-Levitt, Elliot Page",
                    148,
                    "2010-07-15",
                ),
                (
                    157336,
                    "Interstellar",
                    2014,
                    "Explorers travel through a wormhole in space.",
                    "Christopher Nolan",
                    "Matthew McConaughey, Anne Hathaway, Jessica Chastain",
                    169,
                    "2014-11-05",
                ),
            ],
        )
        conn.executemany(
            "INSERT INTO ratings (movie_id, vote_average, vote_count) VALUES (?, ?, ?);",
            [(27205, 8.3, 14000), (157336, 8.4, 11000)],
        )
        conn.executemany(
            "INSERT INTO movie_genres (movie_id, genre_id) VALUES (?, ?);",
            [(27205, 28), (27205, 878), (157336, 878), (157336, 18)],
        )
    return db_file


class _MockEmbedder:
    model_name = "mock-embedder"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            low = t.lower()
            v = np.array(
                [
                    1.0 if ("dream" in low or "inception" in low) else 0.0,
                    1.0 if ("wormhole" in low or "space" in low or "interstellar" in low) else 0.0,
                ],
                dtype=np.float32,
            )
            norm = float(np.linalg.norm(v))
            rows.append(v / norm if norm > 0 else np.array([0.5, 0.5], dtype=np.float32))
        return np.vstack(rows)


@pytest.fixture()
def api_app(test_db_path: Path, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    """Create a FastAPI app wired to the temp SQLite DB and a mocked LLM client."""
    monkeypatch.setenv("DATABASE_PATH", str(test_db_path))
    embedder = _MockEmbedder()
    with db_connection(test_db_path) as conn:
        build_embeddings_index(conn, embedder=embedder)

    app = create_app()
    mock_service = ChatService(
        llm_client=_MockLLMClient(),
        max_retrieved_movies=5,
        embedder=embedder,
    )

    def _override_db() -> Iterator[sqlite3.Connection]:
        conn = get_connection(test_db_path)
        try:
            yield conn
        finally:
            conn.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_chat_service] = lambda: mock_service
    return app


def test_ui_index_serves_html(api_app: FastAPI) -> None:
    """GET / should serve the simple HTML test console."""
    with TestClient(api_app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "Conversational Movie Assistant" in resp.text


def test_post_chat_and_session_followup(api_app: FastAPI) -> None:
    """POST /chat should return grounded answers, entities, movies_used, and request IDs."""
    with TestClient(api_app) as client:
        resp = client.post(
            "/chat",
            json={"message": "tell me about Inception", "session_id": "sess-1"},
        )
        assert resp.status_code == 200
        assert "X-Request-ID" in resp.headers

        data = resp.json()
        assert data["intent"] == "movie_details"
        assert data["entities"]["title"] == "Inception"
        assert len(data["movies_used"]) == 1
        assert data["movies_used"][0]["title"] == "Inception"
        assert data["answer"] == "Mocked grounded reply."
        assert data["used_fallback"] is False
        assert data["session_id"] == "sess-1"

        followup = client.post(
            "/chat",
            json={"message": "who directed it?", "session_id": "sess-1"},
        )
        assert followup.status_code == 200
        assert followup.json()["entities"]["title"] == "Inception"


def test_post_chat_unknown_movie_and_llm_timeout_fallback(
    api_app: FastAPI,
) -> None:
    """Error paths: unknown movie returns empty movies_used; LLM timeout triggers fallback."""
    mock_llm = _MockLLMClient()
    api_app.dependency_overrides[get_chat_service] = lambda: ChatService(
        llm_client=mock_llm, use_llm_intent_fallback=False
    )

    with TestClient(api_app) as client:
        unknown_resp = client.post(
            "/chat",
            json={"message": "tell me about Totally Nonexistent Movie XYZ"},
        )
        assert unknown_resp.status_code == 200
        body = unknown_resp.json()
        assert body["intent"] == "movie_details"
        assert body["movies_used"] == []
        assert "couldn't find" in body["answer"].lower()
        assert mock_llm.calls == []

    # Simulate LLM timeout -> graceful template-based fallback answer
    timeout_llm = _MockLLMClient(error=LLMTimeoutError("Ollama timed out after 30.0s"))
    api_app.dependency_overrides[get_chat_service] = lambda: ChatService(
        llm_client=timeout_llm, use_llm_intent_fallback=False
    )

    with TestClient(api_app) as client:
        fallback_resp = client.post(
            "/chat",
            json={"message": "recommend action movies from 2010"},
        )
        assert fallback_resp.status_code == 200
        fb = fallback_resp.json()
        assert fb["used_fallback"] is True
        assert fb["intent"] == "recommend_movies"
        assert len(fb["movies_used"]) == 1
        assert "Inception" in fb["answer"]
        assert "Christopher Nolan" in fb["answer"]
        assert "8.3/10" in fb["answer"]


def test_movies_search_and_details_and_genres(api_app: FastAPI) -> None:
    """Structured GET endpoints should return expected records and 404/400 errors."""
    with TestClient(api_app) as client:
        search_resp = client.get("/movies/search", params={"director": "Nolan", "limit": 5})
        assert search_resp.status_code == 200
        assert search_resp.json()["count"] == 2

        filtered = client.get("/movies/search", params={"title": "Inception", "year": 2010})
        assert filtered.status_code == 200
        assert filtered.json()["movies"][0]["id"] == 27205

        bad_search = client.get("/movies/search")
        assert bad_search.status_code == 400
        assert bad_search.json()["error"]["type"] == "bad_request"

        detail = client.get("/movies/27205")
        assert detail.status_code == 200
        assert detail.json()["title"] == "Inception"

        missing = client.get("/movies/999999")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == 404
        assert missing.json()["error"]["type"] == "not_found"

        genres = client.get("/genres")
        assert genres.status_code == 200
        assert genres.json()["genres"] == ["Action", "Drama", "Science Fiction"]

        hybrid = client.get("/movies/hybrid", params={"q": "wormhole in space", "limit": 2})
        assert hybrid.status_code == 200
        hybrid_data = hybrid.json()
        assert hybrid_data["count"] == 2
        assert hybrid_data["results"][0]["movie"]["title"] == "Interstellar"
        assert hybrid_data["results"][0]["semantic_score"] > 0.5


def test_health_endpoint_ok_and_degraded(api_app: FastAPI) -> None:
    """GET /health should reflect both healthy and degraded LLM states."""
    with TestClient(api_app) as client:
        ok_resp = client.get("/health")
        assert ok_resp.status_code == 200
        assert ok_resp.json()["status"] == "ok"
        assert ok_resp.json()["database"]["ok"] is True
        assert "2 movies loaded" in ok_resp.json()["database"]["detail"]
        assert ok_resp.json()["llm"]["ok"] is True

    degraded_service = ChatService(llm_client=_MockLLMClient(healthy=False))
    api_app.dependency_overrides[get_chat_service] = lambda: degraded_service
    with TestClient(api_app) as client:
        deg_resp = client.get("/health")
        assert deg_resp.status_code == 200
        assert deg_resp.json()["status"] == "degraded"
        assert deg_resp.json()["llm"]["ok"] is False


def test_validation_502_and_500_error_handlers(api_app: FastAPI) -> None:
    """Global exception handlers should emit uniform JSON errors for 422, 502, and 500."""

    @api_app.get("/_test/llm-error")
    def _trigger_502() -> None:
        raise LLMProviderError("Upstream provider timed out")

    @api_app.get("/_test/server-error")
    def _trigger_500() -> None:
        raise RuntimeError("Unexpected boom")

    with TestClient(api_app, raise_server_exceptions=False) as client:
        empty = client.post("/chat", json={"message": ""})
        assert empty.status_code == 422
        assert empty.json()["error"]["type"] == "validation_error"

        blank = client.post("/chat", json={"message": "   "})
        assert blank.status_code == 422
        assert blank.json()["error"]["type"] == "validation_error"

        too_long = client.post("/chat", json={"message": "x" * 501})
        assert too_long.status_code == 422

        llm_err = client.get("/_test/llm-error")
        assert llm_err.status_code == 502
        assert llm_err.json()["error"]["type"] == "bad_gateway"

        srv_err = client.get("/_test/server-error")
        assert srv_err.status_code == 500
        assert srv_err.json()["error"]["type"] == "internal_server_error"
