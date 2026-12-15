"""Pydantic schemas for retrieved movie records, parsed intents, and API payloads."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

IntentType = Literal[
    "recommend_movies",
    "movie_details",
    "search_by_director",
    "search_by_actor",
    "top_rated",
    "similar_movies",
    "semantic_search",
    "unknown",
]


class MovieRecord(BaseModel):
    """Structured movie representation returned by the SQLite retriever."""

    id: int
    title: str
    year: int | None = None
    overview: str | None = None
    director: str | None = None
    cast: list[str] = Field(default_factory=list)
    runtime: int | None = None
    release_date: str | None = None
    genres: list[str] = Field(default_factory=list)
    vote_average: float = 0.0
    vote_count: int = 0

    @field_validator("cast", "genres", mode="before")
    @classmethod
    def split_csv_list(cls, value: object) -> list[str]:
        """Convert comma-separated SQL strings into clean lists of strings."""
        if value is None:
            return []
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        if isinstance(value, (list, tuple)):
            return [str(item).strip() for item in value if str(item).strip()]
        return []


class ParsedQuery(BaseModel):
    """Structured intent and entities extracted from a user's natural-language query."""

    intent: IntentType = "unknown"
    title: str | None = None
    genres: list[str] = Field(default_factory=list)
    year: int | None = None
    year_range: tuple[int, int] | None = None
    director: str | None = None
    actor: str | None = None
    min_rating: float | None = None
    semantic_query: str | None = None
    raw_query: str = ""
    used_llm_fallback: bool = False


class ExtractedEntities(BaseModel):
    """Structured entities exposed in `POST /chat` responses."""

    title: str | None = None
    genres: list[str] = Field(default_factory=list)
    year: int | None = None
    year_range: tuple[int, int] | None = None
    director: str | None = None
    actor: str | None = None
    min_rating: float | None = None
    semantic_query: str | None = None

    @classmethod
    def from_parsed_query(cls, parsed: ParsedQuery) -> "ExtractedEntities":
        """Build `ExtractedEntities` from an internal `ParsedQuery`."""
        return cls(
            title=parsed.title,
            genres=parsed.genres,
            year=parsed.year,
            year_range=parsed.year_range,
            director=parsed.director,
            actor=parsed.actor,
            min_rating=parsed.min_rating,
            semantic_query=parsed.semantic_query,
        )


class ChatRequest(BaseModel):
    """Request body for `POST /chat`."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Natural-language movie question (1 to 500 characters).",
    )
    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description=(
            "Optional session identifier for lightweight in-memory follow-up context."
        ),
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "message": "recommend action movies from 2010",
                    "session_id": "demo-session-1",
                },
                {
                    "message": "tell me about Inception",
                },
            ]
        }
    }

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value: str) -> str:
        """Ensure whitespace-only messages are rejected with 422."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be blank")
        return stripped


class ChatResponse(BaseModel):
    """Response payload returned by `POST /chat`."""

    answer: str
    intent: IntentType
    entities: ExtractedEntities
    movies_used: list[MovieRecord] = Field(default_factory=list)
    provider: str
    used_fallback: bool = False
    session_id: str | None = None


class MovieSearchResponse(BaseModel):
    """Response payload for `GET /movies/search`."""

    count: int
    movies: list[MovieRecord] = Field(default_factory=list)


class HybridSearchHit(BaseModel):
    """A movie result enriched with hybrid search component scores."""

    movie: MovieRecord
    semantic_score: float = 0.0
    lexical_score: float = 0.0
    rrf_score: float = 0.0


class HybridSearchResponse(BaseModel):
    """Response payload for `GET /movies/hybrid`."""

    query: str
    count: int
    results: list[HybridSearchHit] = Field(default_factory=list)


class GenresResponse(BaseModel):
    """Response payload for `GET /genres`."""

    count: int
    genres: list[str] = Field(default_factory=list)


class ComponentHealth(BaseModel):
    """Health details for a single application dependency."""

    ok: bool
    detail: str


class HealthResponse(BaseModel):
    """Overall service health returned by `GET /health`."""

    status: Literal["ok", "degraded"]
    app: str = "ok"
    database: ComponentHealth
    llm: ComponentHealth


class ErrorDetail(BaseModel):
    """Consistent error payload returned by global exception handlers."""

    code: int
    type: str
    message: str
    request_id: str | None = None
    details: Any = None


class ErrorResponse(BaseModel):
    """Top-level JSON envelope for API error responses."""

    error: ErrorDetail
