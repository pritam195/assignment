"""FastAPI HTTP endpoints for the Conversational Movie Assistant."""

import logging
from pathlib import Path as FilePath
import sqlite3
from typing import Iterator

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request
from fastapi.responses import FileResponse

from app.config import get_settings
from app.db.connection import get_connection
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ComponentHealth,
    ErrorResponse,
    GenresResponse,
    HealthResponse,
    HybridSearchResponse,
    MovieRecord,
    MovieSearchResponse,
)
from app.services.chat_service import ChatService
from app.services.hybrid_search import TextEmbedder, get_default_embedder, hybrid_search
from app.services.llm_client import create_llm_client
from app.services.retriever import get_movie_by_id, get_movie_by_title, search_movies

logger = logging.getLogger(__name__)

router = APIRouter()
_STATIC_INDEX = FilePath(__file__).resolve().parent.parent / "static" / "index.html"


@router.get("/", include_in_schema=False)
def ui_index() -> FileResponse:
    """Serve the single-page test UI."""
    return FileResponse(_STATIC_INDEX, media_type="text/html")


def get_db() -> Iterator[sqlite3.Connection]:
    """Yield a per-request SQLite connection and close it afterwards."""
    conn = get_connection()
    try:
        yield conn
    finally:
        conn.close()


def get_embedder() -> TextEmbedder:
    """Return the default cached text embedder (overridable in tests)."""
    return get_default_embedder()


def get_chat_service(
    request: Request,
    embedder: TextEmbedder = Depends(get_embedder),
) -> ChatService:
    """Return the app-scoped `ChatService`, initializing lazily on first access."""
    service = getattr(request.app.state, "chat_service", None)
    if service is None:
        settings = get_settings()
        llm_client = create_llm_client(settings)
        service = ChatService(
            llm_client=llm_client,
            max_retrieved_movies=settings.max_retrieved_movies,
            embedder=embedder,
            min_semantic_score=settings.semantic_min_score,
        )
        request.app.state.chat_service = service
    return service


@router.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Ask a natural-language question about movies",
    description=(
        "Parses the user's message into a structured intent and entities, "
        "retrieves matching records from SQLite, and generates a conversational "
        "answer grounded strictly in the retrieved rows (with template fallback "
        "if the LLM provider is unavailable)."
    ),
    responses={
        422: {"model": ErrorResponse, "description": "Invalid request payload"},
        502: {"model": ErrorResponse, "description": "Upstream LLM error"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
def chat(
    payload: ChatRequest,
    conn: sqlite3.Connection = Depends(get_db),
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Handle conversational movie queries."""
    return chat_service.ask(
        payload.message,
        conn,
        session_id=payload.session_id,
    )


@router.get(
    "/movies/search",
    response_model=MovieSearchResponse,
    tags=["Movies"],
    summary="Search movies with structured filters",
    description=(
        "Search the local TMDB SQLite database by title, genre, release year, "
        "director, and/or actor. At least one filter parameter must be supplied."
    ),
    responses={
        400: {"model": ErrorResponse, "description": "No search filter provided"},
        422: {"model": ErrorResponse, "description": "Invalid query parameters"},
    },
)
def search_movies_endpoint(
    title: str | None = Query(
        default=None,
        min_length=1,
        max_length=200,
        description="Movie title (case-insensitive exact, partial, or fuzzy match).",
    ),
    genre: str | None = Query(
        default=None,
        min_length=1,
        max_length=50,
        description="Canonical TMDB genre name (e.g. Action, Drama, Science Fiction).",
    ),
    year: int | None = Query(
        default=None,
        ge=1888,
        le=2100,
        description="Exact release year (e.g. 2010).",
    ),
    director: str | None = Query(
        default=None,
        min_length=1,
        max_length=100,
        description="Director name or partial name (e.g. Nolan).",
    ),
    actor: str | None = Query(
        default=None,
        min_length=1,
        max_length=100,
        description="Cast member name or partial name (e.g. DiCaprio).",
    ),
    limit: int = Query(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of movies to return (1–50).",
    ),
    conn: sqlite3.Connection = Depends(get_db),
) -> MovieSearchResponse:
    """Structured search endpoint over SQLite."""
    has_other_filters = any(v is not None for v in (genre, year, director, actor))
    if title is None and not has_other_filters:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one filter: title, genre, year, director, or actor.",
        )

    if title is not None and not has_other_filters:
        movies = get_movie_by_title(conn, title, limit=limit)
    elif title is not None:
        candidates = search_movies(
            conn,
            genre=genre,
            year=year,
            director=director,
            actor=actor,
            limit=max(limit * 4, 25),
        )
        needle = title.strip().lower()
        movies = [m for m in candidates if needle in m.title.lower()][:limit]
    else:
        movies = search_movies(
            conn,
            genre=genre,
            year=year,
            director=director,
            actor=actor,
            limit=limit,
        )

    return MovieSearchResponse(count=len(movies), movies=movies)


@router.get(
    "/movies/hybrid",
    response_model=HybridSearchResponse,
    tags=["Movies"],
    summary="Hybrid semantic + structured movie search (RRF)",
    description=(
        "Combines optional SQL metadata filters (genre, year, director, actor) "
        "with dense embedding cosine similarity and lexical overlap using "
        "Reciprocal Rank Fusion (RRF)."
    ),
    responses={
        422: {"model": ErrorResponse, "description": "Invalid query parameters"},
    },
)
def hybrid_search_endpoint(
    q: str = Query(
        ...,
        min_length=1,
        max_length=300,
        description="Natural-language plot/theme query (e.g. 'dreams inside dreams').",
    ),
    genre: str | None = Query(default=None, min_length=1, max_length=50),
    year: int | None = Query(default=None, ge=1888, le=2100),
    director: str | None = Query(default=None, min_length=1, max_length=100),
    actor: str | None = Query(default=None, min_length=1, max_length=100),
    limit: int = Query(default=5, ge=1, le=50),
    conn: sqlite3.Connection = Depends(get_db),
    embedder: TextEmbedder = Depends(get_embedder),
) -> HybridSearchResponse:
    """Run hybrid semantic + structured search."""
    cleaned_q = q.strip()
    if not cleaned_q:
        raise HTTPException(status_code=400, detail="Query parameter 'q' must not be blank.")
    hits = hybrid_search(
        conn,
        cleaned_q,
        genre=genre,
        year=year,
        director=director,
        actor=actor,
        limit=limit,
        embedder=embedder,
    )
    return HybridSearchResponse(query=cleaned_q, count=len(hits), results=hits)


@router.get(
    "/movies/{id}",
    response_model=MovieRecord,
    tags=["Movies"],
    summary="Get movie details by TMDB ID",
    description="Fetch full metadata, genres, cast, and ratings for one movie.",
    responses={
        404: {"model": ErrorResponse, "description": "Movie not found"},
        422: {"model": ErrorResponse, "description": "Invalid movie ID"},
    },
)
def get_movie_endpoint(
    id: int = Path(..., ge=1, description="TMDB integer movie ID."),
    conn: sqlite3.Connection = Depends(get_db),
) -> MovieRecord:
    """Return details for a single movie by ID."""
    movie = get_movie_by_id(conn, id)
    if movie is None:
        raise HTTPException(status_code=404, detail=f"Movie with id={id} not found.")
    return movie


@router.get(
    "/genres",
    response_model=GenresResponse,
    tags=["Movies"],
    summary="List all available movie genres",
    description="Return the sorted list of canonical genre names loaded in SQLite.",
)
def list_genres_endpoint(
    conn: sqlite3.Connection = Depends(get_db),
) -> GenresResponse:
    """Return all genres present in the local database."""
    rows = conn.execute("SELECT name FROM genres ORDER BY name ASC;").fetchall()
    genres = [row["name"] for row in rows]
    return GenresResponse(count=len(genres), genres=genres)


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Check application, database, and LLM health",
    description=(
        "Verifies SQLite connectivity and movie count, plus lightweight "
        "reachability of the configured LLM provider."
    ),
)
def health_endpoint(
    conn: sqlite3.Connection = Depends(get_db),
    chat_service: ChatService = Depends(get_chat_service),
) -> HealthResponse:
    """Check app, SQLite DB, and configured LLM provider reachability."""
    try:
        movie_count = conn.execute("SELECT COUNT(*) FROM movies;").fetchone()[0]
        db_health = ComponentHealth(
            ok=True,
            detail=f"SQLite connected ({movie_count} movies loaded)",
        )
    except sqlite3.Error as exc:
        logger.error("Database health check failed: %s", exc)
        db_health = ComponentHealth(ok=False, detail=f"SQLite error: {exc}")

    try:
        llm_ok, llm_detail = chat_service.llm_client.check_health()
        llm_health = ComponentHealth(ok=llm_ok, detail=llm_detail)
    except Exception as exc:
        llm_health = ComponentHealth(ok=False, detail=str(exc))

    overall = "ok" if (db_health.ok and llm_health.ok) else "degraded"
    return HealthResponse(
        status=overall,
        app="ok",
        database=db_health,
        llm=llm_health,
    )
