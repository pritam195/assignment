"""Hybrid search combining SQLite structured filters, dense embeddings, and RRF.

Design notes:
    - Movie documents (`title`, `genres`, `director`, `cast`, `overview`) are
      embedded offline into `movie_embeddings` as L2-normalized float32 BLOBs
      (~7.3 MB total for 4,803 TMDB movies at 384 dims).
    - At query time:
        1. Structured SQL filters (`genre`, `year`, `director`, `actor`, etc.)
           narrow the eligible candidate pool with parameterized SQL.
        2. Dense cosine similarity (`np.dot`) scores semantic plot/theme match.
        3. Lexical keyword overlap scores exact entity/term hits.
        4. Reciprocal Rank Fusion (RRF, k=60) combines semantic, lexical, and
           rating/vote-count ranks on a scale-invariant curve.
    - If `movie_embeddings` has not been populated yet, search degrades safely
      to lexical + rating RRF instead of failing.
"""

import argparse
import logging
import re
import sqlite3
import threading
from typing import Protocol

import numpy as np

from app.config import get_settings
from app.db.connection import db_connection
from app.db.schema import create_schema
from app.models.schemas import HybridSearchHit, MovieRecord
from app.services.retriever import _escape_like, _row_to_movie

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "about",
        "best",
        "by",
        "film",
        "films",
        "find",
        "for",
        "from",
        "good",
        "in",
        "is",
        "like",
        "me",
        "movie",
        "movies",
        "of",
        "on",
        "or",
        "recommend",
        "show",
        "some",
        "suggest",
        "that",
        "the",
        "to",
        "top",
        "watch",
        "with",
    }
)

_LOAD_CANDIDATES_SQL = """
SELECT
    m.id,
    m.title,
    m.year,
    m.overview,
    m.director,
    m."cast" AS cast_members,
    m.runtime,
    m.release_date,
    COALESCE(GROUP_CONCAT(DISTINCT g.name), '') AS genres,
    COALESCE(r.vote_average, 0.0) AS vote_average,
    COALESCE(r.vote_count, 0) AS vote_count
FROM movies m
LEFT JOIN ratings r ON r.movie_id = m.id
LEFT JOIN movie_genres mg ON mg.movie_id = m.id
LEFT JOIN genres g ON g.id = mg.genre_id
WHERE
    (? IS NULL OR EXISTS (
        SELECT 1
        FROM movie_genres mg2
        JOIN genres g2 ON g2.id = mg2.genre_id
        WHERE mg2.movie_id = m.id
          AND LOWER(g2.name) = LOWER(?)
    ))
    AND (? IS NULL OR m.year = ?)
    AND (? IS NULL OR m.year >= ?)
    AND (? IS NULL OR m.year <= ?)
    AND (? IS NULL OR LOWER(m.director) LIKE LOWER(?) ESCAPE '\\')
    AND (? IS NULL OR LOWER(m."cast") LIKE LOWER(?) ESCAPE '\\')
    AND (? IS NULL OR COALESCE(r.vote_average, 0.0) >= ?)
GROUP BY m.id
ORDER BY COALESCE(r.vote_average, 0.0) DESC, COALESCE(r.vote_count, 0) DESC, m.title ASC;
"""


class TextEmbedder(Protocol):
    """Minimal interface for text embedding providers (real or mocked)."""

    model_name: str

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings with shape `(len(texts), dim)`."""
        ...


class SentenceTransformerEmbedder:
    """Lazy-loading local SentenceTransformer embedder."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading embedding model: %s", self.model_name)
                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 vectors."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


_EMBEDDER_CACHE: dict[str, SentenceTransformerEmbedder] = {}
_CACHE_LOCK = threading.Lock()


def get_default_embedder(model_name: str | None = None) -> SentenceTransformerEmbedder:
    """Return a cached `SentenceTransformerEmbedder` for the configured model."""
    resolved = model_name or get_settings().embedding_model
    with _CACHE_LOCK:
        embedder = _EMBEDDER_CACHE.get(resolved)
        if embedder is None:
            embedder = SentenceTransformerEmbedder(model_name=resolved)
            _EMBEDDER_CACHE[resolved] = embedder
        return embedder


def build_movie_embedding_text(movie: MovieRecord) -> str:
    """Construct a compact semantic document string for a `MovieRecord`."""
    parts = [movie.title]
    if movie.year:
        parts[0] = f"{movie.title} ({movie.year})"
    if movie.genres:
        parts.append(f"Genres: {', '.join(movie.genres)}")
    if movie.director:
        parts.append(f"Director: {movie.director}")
    if movie.cast:
        parts.append(f"Cast: {', '.join(movie.cast)}")
    if movie.overview:
        parts.append(f"Plot: {movie.overview}")
    return ". ".join(parts)


def _fetch_candidates(
    conn: sqlite3.Connection,
    *,
    genre: str | None = None,
    year: int | None = None,
    year_range: tuple[int, int] | None = None,
    director: str | None = None,
    actor: str | None = None,
    min_rating: float | None = None,
) -> list[MovieRecord]:
    """Load all movies matching optional SQL filters via static parameterized SQL."""
    clean_genre = genre.strip() if genre and genre.strip() else None
    clean_director = director.strip() if director and director.strip() else None
    clean_actor = actor.strip() if actor and actor.strip() else None

    director_like = f"%{_escape_like(clean_director)}%" if clean_director else None
    actor_like = f"%{_escape_like(clean_actor)}%" if clean_actor else None

    start_year: int | None = None
    end_year: int | None = None
    if year_range is not None:
        start_year, end_year = sorted((int(year_range[0]), int(year_range[1])))

    params = (
        clean_genre,
        clean_genre,
        year,
        year,
        start_year,
        start_year,
        end_year,
        end_year,
        director_like,
        director_like,
        actor_like,
        actor_like,
        min_rating,
        min_rating,
    )
    rows = conn.execute(_LOAD_CANDIDATES_SQL, params).fetchall()
    return [_row_to_movie(row) for row in rows]


def build_embeddings_index(
    conn: sqlite3.Connection,
    *,
    embedder: TextEmbedder | None = None,
    batch_size: int = 64,
    rebuild: bool = False,
) -> int:
    """Compute and store movie embeddings in `movie_embeddings` idempotently.

    Returns the number of movies newly encoded and persisted.
    """
    create_schema(conn)
    active_embedder = embedder or get_default_embedder()
    movies = _fetch_candidates(conn)
    if not movies:
        return 0

    existing_ids: set[int] = set()
    if not rebuild:
        rows = conn.execute(
            "SELECT movie_id FROM movie_embeddings WHERE model_name = ?;",
            (active_embedder.model_name,),
        ).fetchall()
        existing_ids = {
            row["movie_id"] if isinstance(row, sqlite3.Row) else row[0]
            for row in rows
        }

    pending = [m for m in movies if m.id not in existing_ids]
    if not pending:
        logger.info("Embeddings index already up to date (%d movies).", len(movies))
        return 0

    encoded_count = 0
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        texts = [build_movie_embedding_text(m) for m in batch]
        vectors = active_embedder.embed_texts(texts)

        for movie, vec in zip(batch, vectors):
            norm = float(np.linalg.norm(vec))
            unit_vec = (vec / norm).astype(np.float32) if norm > 0 else vec.astype(np.float32)
            conn.execute(
                """
                INSERT INTO movie_embeddings (movie_id, model_name, vector)
                VALUES (?, ?, ?)
                ON CONFLICT(movie_id) DO UPDATE SET
                    model_name = excluded.model_name,
                    vector = excluded.vector;
                """,
                (movie.id, active_embedder.model_name, unit_vec.tobytes()),
            )
            encoded_count += 1

    conn.commit()
    logger.info(
        "Indexed %d movie embeddings using model=%s",
        encoded_count,
        active_embedder.model_name,
    )
    return encoded_count


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


def _lexical_score(query_tokens: list[str], movie: MovieRecord) -> float:
    """Compute weighted token overlap across title, metadata, and overview."""
    if not query_tokens:
        return 0.0

    title_text = movie.title.lower()
    meta_text = " ".join(
        [*movie.genres, movie.director or "", *movie.cast]
    ).lower()
    overview_text = (movie.overview or "").lower()

    score = 0.0
    for token in query_tokens:
        if token in title_text:
            score += 2.0
        elif token in meta_text:
            score += 1.5
        elif token in overview_text:
            score += 1.0

    return min(1.0, score / (2.0 * len(query_tokens)))


def _load_embedding_map(conn: sqlite3.Connection) -> dict[int, np.ndarray]:
    """Load stored embedding vectors keyed by `movie_id`."""
    try:
        rows = conn.execute("SELECT movie_id, vector FROM movie_embeddings;").fetchall()
    except sqlite3.Error:
        return {}

    vectors: dict[int, np.ndarray] = {}
    for row in rows:
        movie_id = row["movie_id"] if isinstance(row, sqlite3.Row) else row[0]
        blob = row["vector"] if isinstance(row, sqlite3.Row) else row[1]
        vectors[movie_id] = np.frombuffer(blob, dtype=np.float32)
    return vectors


def hybrid_search(
    conn: sqlite3.Connection,
    query: str,
    *,
    genre: str | None = None,
    year: int | None = None,
    year_range: tuple[int, int] | None = None,
    director: str | None = None,
    actor: str | None = None,
    min_rating: float | None = None,
    limit: int = 5,
    embedder: TextEmbedder | None = None,
    min_semantic_score: float = 0.0,
    rrf_k: int = 60,
) -> list[HybridSearchHit]:
    """Rank SQL-filtered movies using dense cosine similarity, lexical overlap, and RRF."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    candidates = _fetch_candidates(
        conn,
        genre=genre,
        year=year,
        year_range=year_range,
        director=director,
        actor=actor,
        min_rating=min_rating,
    )
    if not candidates:
        return []

    safe_limit = max(1, min(limit, 50))
    embedding_map = _load_embedding_map(conn)
    query_tokens = _tokenize(cleaned_query)

    # Compute dense cosine similarity when embeddings are indexed.
    semantic_scores: dict[int, float] = {}
    indexed_candidates = [m for m in candidates if m.id in embedding_map]
    if indexed_candidates:
        active_embedder = embedder or get_default_embedder()
        raw_q = active_embedder.embed_texts([cleaned_query])[0].astype(np.float32)
        q_norm = float(np.linalg.norm(raw_q))
        q_vec = raw_q / q_norm if q_norm > 0 else raw_q

        # Filter to matching vector dimensions in case index has mixed shapes.
        dim = q_vec.shape[0]
        aligned = [m for m in indexed_candidates if embedding_map[m.id].shape[0] == dim]
        if aligned:
            matrix = np.vstack([embedding_map[m.id] for m in aligned])
            sims = matrix @ q_vec
            for movie, sim in zip(aligned, sims):
                semantic_scores[movie.id] = float(sim)

    lexical_scores = {m.id: _lexical_score(query_tokens, m) for m in candidates}

    # Optional quality floor: if embeddings exist and nothing clears min_semantic_score
    # (and nothing matches lexically), treat the query as non-matching (e.g. off-topic).
    if semantic_scores and min_semantic_score > 0.0:
        best_sem = max(semantic_scores.values())
        best_lex = max(lexical_scores.values())
        if best_sem < min_semantic_score and best_lex == 0.0:
            return []

    # Build individual rankings (1-indexed ranks) for RRF fusion.
    sem_ordered = sorted(
        candidates,
        key=lambda m: (semantic_scores.get(m.id, -1.0), m.vote_average),
        reverse=True,
    )
    lex_ordered = sorted(
        candidates,
        key=lambda m: (lexical_scores[m.id], m.vote_average),
        reverse=True,
    )
    qual_ordered = sorted(
        candidates,
        key=lambda m: (m.vote_average if m.vote_count >= 50 else 0.0, m.vote_count),
        reverse=True,
    )

    sem_rank = {m.id: idx for idx, m in enumerate(sem_ordered, start=1)}
    lex_rank = {m.id: idx for idx, m in enumerate(lex_ordered, start=1)}
    qual_rank = {m.id: idx for idx, m in enumerate(qual_ordered, start=1)}

    scored_hits: list[HybridSearchHit] = []
    for movie in candidates:
        sem_val = semantic_scores.get(movie.id, 0.0)
        lex_val = lexical_scores[movie.id]
        if semantic_scores and min_semantic_score > 0.0:
            if sem_val < min_semantic_score and lex_val == 0.0:
                continue

        rrf = 0.0
        if sem_val > 0.0:
            rrf += 1.0 / (rrf_k + sem_rank[movie.id])
        if lex_val > 0.0:
            rrf += 0.8 / (rrf_k + lex_rank[movie.id])
        if sem_val > 0.0 or lex_val > 0.0 or not semantic_scores:
            rrf += 0.3 / (rrf_k + qual_rank[movie.id])

        scored_hits.append(
            HybridSearchHit(
                movie=movie,
                semantic_score=round(sem_val, 4),
                lexical_score=round(lex_val, 4),
                rrf_score=round(rrf, 6),
            )
        )

    scored_hits.sort(
        key=lambda h: (h.rrf_score, h.semantic_score, h.movie.vote_average),
        reverse=True,
    )
    return scored_hits[:safe_limit]


def main() -> None:
    """CLI entrypoint to build the local SQLite embedding index."""
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Build dense semantic embeddings in SQLite for hybrid search."
    )
    parser.add_argument(
        "--db",
        default=settings.database_path,
        help="Path to SQLite database file",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Recompute embeddings for all movies even if already indexed",
    )
    args = parser.parse_args()

    with db_connection(args.db) as conn:
        count = build_embeddings_index(conn, rebuild=args.rebuild)
    print(f"Indexed {count} movie embeddings in {args.db}.")


if __name__ == "__main__":
    main()
