"""Unit tests for dense embedding indexing, RRF fusion, and hybrid search."""

import sqlite3
from typing import Iterator

import numpy as np
import pytest

from app.db.connection import get_connection
from app.db.schema import create_schema
from app.services.chat_service import ChatService
from app.services.hybrid_search import build_embeddings_index, hybrid_search
from app.services.llm_client import LLMClient


class _DeterministicEmbedder:
    """Fast bag-of-topics mock embedder for deterministic unit tests."""

    model_name = "mock-minilm"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lower = text.lower()
            # 4 movie topic axes + 5th fallback axis for off-topic text
            vec = np.array(
                [
                    1.0 if ("dream" in lower or "subconscious" in lower) else 0.0,
                    1.0 if ("space" in lower or "wormhole" in lower or "astronaut" in lower) else 0.0,
                    1.0 if ("joker" in lower or "gotham" in lower or "batman" in lower) else 0.0,
                    1.0 if ("hotel" in lower or "concierge" in lower) else 0.0,
                    0.0,
                ],
                dtype=np.float32,
            )
            norm = float(np.linalg.norm(vec))
            if norm == 0:
                vec[4] = 1.0
                norm = 1.0
            vectors.append(vec / norm)
        return np.vstack(vectors)


class _StubLLM(LLMClient):
    provider_name = "stub"

    def __init__(self) -> None:
        super().__init__(max_retries=0)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "Grounded hybrid response."


@pytest.fixture()
def hybrid_db() -> Iterator[sqlite3.Connection]:
    """In-memory SQLite DB seeded with diverse movies for hybrid search tests."""
    conn = get_connection(":memory:")
    create_schema(conn)
    conn.executemany(
        "INSERT INTO genres (id, name) VALUES (?, ?);",
        [(28, "Action"), (878, "Science Fiction"), (35, "Comedy")],
    )
    conn.executemany(
        'INSERT INTO movies (id, title, year, overview, director, "cast", runtime, release_date) '
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
        [
            (
                27205,
                "Inception",
                2010,
                "A thief steals corporate secrets through dream-sharing technology.",
                "Christopher Nolan",
                "Leonardo DiCaprio",
                148,
                "2010-07-15",
            ),
            (
                157336,
                "Interstellar",
                2014,
                "Astronauts travel through a wormhole in space to save humanity.",
                "Christopher Nolan",
                "Matthew McConaughey",
                169,
                "2014-11-05",
            ),
            (
                120467,
                "The Grand Budapest Hotel",
                2014,
                "Adventures of a concierge at a famous European hotel.",
                "Wes Anderson",
                "Ralph Fiennes",
                99,
                "2014-02-26",
            ),
        ],
    )
    conn.executemany(
        "INSERT INTO ratings (movie_id, vote_average, vote_count) VALUES (?, ?, ?);",
        [(27205, 8.3, 14000), (157336, 8.4, 11000), (120467, 8.0, 4500)],
    )
    conn.executemany(
        "INSERT INTO movie_genres (movie_id, genre_id) VALUES (?, ?);",
        [(27205, 28), (27205, 878), (157336, 878), (120467, 35)],
    )
    conn.commit()
    try:
        yield conn
    finally:
        conn.close()


def test_build_embeddings_index_is_idempotent(hybrid_db: sqlite3.Connection) -> None:
    """Building the embeddings index should encode once and skip on repeat runs."""
    embedder = _DeterministicEmbedder()
    first = build_embeddings_index(hybrid_db, embedder=embedder)
    second = build_embeddings_index(hybrid_db, embedder=embedder)

    assert first == 3
    assert second == 0
    total = hybrid_db.execute("SELECT COUNT(*) FROM movie_embeddings;").fetchone()[0]
    assert total == 3


def test_hybrid_search_ranks_semantic_plus_sql_filters(
    hybrid_db: sqlite3.Connection,
) -> None:
    """Hybrid search should combine SQL filters with dense semantic RRF ranking."""
    embedder = _DeterministicEmbedder()
    build_embeddings_index(hybrid_db, embedder=embedder)

    dream_hits = hybrid_search(
        hybrid_db, "subconscious dream heist", embedder=embedder, limit=3
    )
    assert dream_hits[0].movie.title == "Inception"
    assert dream_hits[0].semantic_score > 0.9

    # Combine SQL genre filter (Science Fiction) + space query
    space_hits = hybrid_search(
        hybrid_db,
        "astronaut in deep space",
        genre="Science Fiction",
        embedder=embedder,
        limit=3,
    )
    assert space_hits[0].movie.title == "Interstellar"
    assert all("Science Fiction" in h.movie.genres for h in space_hits)


def test_hybrid_search_degrades_gracefully_without_embeddings(
    hybrid_db: sqlite3.Connection,
) -> None:
    """Before embeddings are built, lexical + quality RRF still ranks relevant matches."""
    hits = hybrid_search(hybrid_db, "wormhole space", limit=3)
    assert hits[0].movie.title == "Interstellar"
    assert hits[0].semantic_score == 0.0
    assert hits[0].lexical_score > 0.0


def test_chat_service_uses_hybrid_search_for_conceptual_queries(
    hybrid_db: sqlite3.Connection,
) -> None:
    """ChatService should answer conceptual plot queries and ignore off-topic chatter."""
    embedder = _DeterministicEmbedder()
    build_embeddings_index(hybrid_db, embedder=embedder)

    service = ChatService(
        llm_client=_StubLLM(),
        embedder=embedder,
        min_semantic_score=0.5,
        use_llm_intent_fallback=False,
    )

    plot_resp = service.ask("movies about dreams and subconscious", hybrid_db)
    assert plot_resp.intent == "semantic_search"
    assert plot_resp.movies_used[0].title == "Inception"

    # Unrelated phrasing should stay below min_semantic_score and return unknown
    chatter_resp = service.ask("hello there, what is the weather today?", hybrid_db)
    assert chatter_resp.intent == "unknown"
    assert chatter_resp.movies_used == []
