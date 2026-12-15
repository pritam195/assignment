"""Prompt building, grounded response generation, and session orchestration.

Design notes:
    - Orchestrates: message -> parse intent -> retrieve from SQLite -> build
      grounded prompt -> LLM -> ChatResponse.
    - Supports optional in-memory conversation history per `session_id` for
      lightweight follow-ups (e.g., "who directed it?").
    - LIMITATION: Session history is stored in-memory within a single process
      (bounded LRU of recent sessions/turns). It does not persist across
      restarts or share state across multiple workers; production deployments
      should back sessions with Redis or a database.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
import logging
import sqlite3
import threading

from app.models.schemas import (
    ChatResponse,
    ExtractedEntities,
    MovieRecord,
    ParsedQuery,
)
from app.services.hybrid_search import TextEmbedder, hybrid_search
from app.services.intent_parser import parse_query
from app.services.llm_client import LLMClient, LLMError
from app.services.retriever import (
    get_movie_by_title,
    get_similar_movies,
    search_movies,
    top_rated,
)

logger = logging.getLogger(__name__)

GROUNDED_SYSTEM_PROMPT = (
    "You are a helpful, conversational movie assistant.\n"
    "STRICT GROUNDING RULES:\n"
    "1. Answer using ONLY the movie records provided in the prompt.\n"
    "2. Never invent, guess, or recall facts from outside the provided records "
    "(no extra movies, actors, directors, release years, ratings, or plot details).\n"
    "3. If no movie records are provided, or the records do not contain enough "
    "information to answer the question, explicitly say that you could not find "
    "matching data in the local movie database.\n"
    "4. Keep responses concise, natural, and easy to read."
)

_PRONOUN_REFERENCES = frozenset(
    {"it", "that", "this", "that movie", "this movie", "that film", "this film"}
)


@dataclass
class _SessionState:
    """In-memory turn history and last referenced title for one session_id."""

    turns: list[tuple[str, str]] = field(default_factory=list)
    last_movie_title: str | None = None


def _truncate(text: str | None, max_chars: int = 260) -> str | None:
    """Truncate long plot overviews to keep prompt context compact."""
    if not text:
        return None
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def format_movies_context(movies: list[MovieRecord]) -> str:
    """Format retrieved `MovieRecord` objects into compact structured text."""
    if not movies:
        return "RETRIEVED MOVIE RECORDS: None found."

    lines = ["RETRIEVED MOVIE RECORDS:"]
    for idx, movie in enumerate(movies, start=1):
        year_str = f" ({movie.year})" if movie.year else ""
        runtime_str = f" | Runtime: {movie.runtime} min" if movie.runtime else ""
        header = (
            f"[{idx}] {movie.title}{year_str} | "
            f"Rating: {movie.vote_average:.1f}/10 ({movie.vote_count:,} votes)"
            f"{runtime_str}"
        )
        lines.append(header)

        if movie.genres:
            lines.append(f"    Genres: {', '.join(movie.genres)}")
        if movie.director:
            lines.append(f"    Director: {movie.director}")
        if movie.cast:
            lines.append(f"    Cast: {', '.join(movie.cast)}")
        if overview := _truncate(movie.overview):
            lines.append(f"    Overview: {overview}")

    return "\n".join(lines)


def build_user_prompt(
    query: str,
    movies: list[MovieRecord],
    history: list[tuple[str, str]] | None = None,
) -> str:
    """Build the grounded user prompt with optional recent conversation turns."""
    sections: list[str] = []
    if history:
        history_lines = ["RECENT CONVERSATION:"]
        for user_msg, assistant_msg in history:
            history_lines.append(f"User: {user_msg}")
            history_lines.append(f"Assistant: {_truncate(assistant_msg, max_chars=200)}")
        sections.append("\n".join(history_lines))

    sections.append(f"USER QUESTION: {query.strip()}")
    sections.append(format_movies_context(movies))
    sections.append("Respond conversationally using ONLY the records above.")
    return "\n\n".join(sections)


def build_no_results_answer(parsed: ParsedQuery) -> str:
    """Return a clear, grounded message when SQLite retrieval finds zero movies."""
    if parsed.intent == "unknown":
        return (
            "I couldn't map that to a movie search in my database. Try asking about "
            "a movie title (e.g., 'tell me about Inception'), a director, an actor, "
            "genres, or release years."
        )
    if parsed.title:
        return (
            f"I couldn't find any movie matching '{parsed.title}' in the local "
            "TMDB database."
        )
    return (
        "I couldn't find any movies matching those criteria in the local TMDB "
        "database. Try broadening the genre, year, or rating filters."
    )


def build_fallback_answer(
    query: str,
    parsed: ParsedQuery,
    movies: list[MovieRecord],
) -> str:
    """Generate a deterministic, template-based answer when the LLM is unavailable."""
    if not movies:
        return build_no_results_answer(parsed)

    if parsed.intent == "movie_details" and len(movies) == 1:
        m = movies[0]
        parts = [f"{m.title} ({m.year or 'Year unknown'})"]
        if m.director:
            parts.append(f"directed by {m.director}")
        if m.genres:
            parts.append(f"Genres: {', '.join(m.genres)}")
        parts.append(f"Rating: {m.vote_average:.1f}/10 ({m.vote_count:,} votes)")
        if m.cast:
            parts.append(f"Starring: {', '.join(m.cast)}")
        summary = " — ".join(parts) + "."
        if m.overview:
            summary += f" {m.overview}"
        return summary

    lines = [f'Here is what I found in the database for "{query.strip()}":']
    for idx, m in enumerate(movies, start=1):
        year_part = f" ({m.year})" if m.year else ""
        director_part = f" — dir. {m.director}" if m.director else ""
        genres_part = f" [{', '.join(m.genres)}]" if m.genres else ""
        lines.append(
            f"{idx}. {m.title}{year_part}{director_part}{genres_part} "
            f"— {m.vote_average:.1f}/10 ({m.vote_count:,} votes)"
        )
    return "\n".join(lines)


def _has_embeddings_index(conn: sqlite3.Connection) -> bool:
    """Return True if at least one movie embedding is stored in SQLite."""
    try:
        row = conn.execute("SELECT 1 FROM movie_embeddings LIMIT 1;").fetchone()
        return row is not None
    except sqlite3.Error:
        return False


def retrieve_movies_for_intent(
    conn: sqlite3.Connection,
    parsed: ParsedQuery,
    *,
    limit: int = 5,
    embedder: TextEmbedder | None = None,
    min_semantic_score: float = 0.30,
) -> list[MovieRecord]:
    """Dispatch a `ParsedQuery` to SQL retrieval and/or hybrid semantic search."""
    intent = parsed.intent

    if intent == "movie_details" and parsed.title:
        return get_movie_by_title(conn, parsed.title, limit=limit)

    if intent == "similar_movies" and parsed.title:
        return get_similar_movies(conn, parsed.title, limit=limit)

    primary_genre = parsed.genres[0] if parsed.genres else None
    fetch_limit = limit * 4 if len(parsed.genres) > 1 else limit

    if intent == "semantic_search" and parsed.semantic_query:
        hits = hybrid_search(
            conn,
            parsed.semantic_query,
            genre=primary_genre,
            year=parsed.year,
            year_range=parsed.year_range,
            director=parsed.director,
            actor=parsed.actor,
            min_rating=parsed.min_rating,
            limit=limit,
            embedder=embedder,
        )
        return [hit.movie for hit in hits]

    if intent == "recommend_movies" and parsed.semantic_query:
        hits = hybrid_search(
            conn,
            parsed.semantic_query,
            genre=primary_genre,
            year=parsed.year,
            year_range=parsed.year_range,
            min_rating=parsed.min_rating,
            limit=fetch_limit,
            embedder=embedder,
        )
        movies = [hit.movie for hit in hits]
    elif intent == "search_by_director":
        movies = search_movies(
            conn,
            genre=primary_genre,
            year=parsed.year,
            year_range=parsed.year_range,
            director=parsed.director,
            min_rating=parsed.min_rating,
            limit=fetch_limit,
        )
    elif intent == "search_by_actor":
        movies = search_movies(
            conn,
            genre=primary_genre,
            year=parsed.year,
            year_range=parsed.year_range,
            actor=parsed.actor,
            min_rating=parsed.min_rating,
            limit=fetch_limit,
        )
    elif intent == "top_rated":
        if parsed.year_range is not None or parsed.min_rating is not None:
            movies = search_movies(
                conn,
                genre=primary_genre,
                year=parsed.year,
                year_range=parsed.year_range,
                min_rating=parsed.min_rating,
                limit=fetch_limit,
            )
        else:
            movies = top_rated(
                conn,
                genre=primary_genre,
                year=parsed.year,
                limit=fetch_limit,
            )
    elif intent == "recommend_movies":
        movies = search_movies(
            conn,
            genre=primary_genre,
            year=parsed.year,
            year_range=parsed.year_range,
            min_rating=parsed.min_rating,
            limit=fetch_limit,
        )
    elif intent == "unknown" and parsed.raw_query.strip() and _has_embeddings_index(conn):
        hits = hybrid_search(
            conn,
            parsed.raw_query,
            limit=limit,
            embedder=embedder,
            min_semantic_score=min_semantic_score,
        )
        return [hit.movie for hit in hits]
    else:
        return []

    if len(parsed.genres) > 1:
        required = {g.lower() for g in parsed.genres}
        movies = [
            m for m in movies if required.issubset({g.lower() for g in m.genres})
        ]

    return movies[:limit]


class ChatService:
    """Coordinates intent parsing, SQLite retrieval, session context, and LLM generation."""

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        max_retrieved_movies: int = 5,
        use_llm_intent_fallback: bool = True,
        max_sessions: int = 500,
        max_history_turns: int = 5,
        embedder: TextEmbedder | None = None,
        min_semantic_score: float = 0.30,
    ) -> None:
        self.llm_client = llm_client
        self.max_retrieved_movies = max_retrieved_movies
        self.use_llm_intent_fallback = use_llm_intent_fallback
        self.max_sessions = max(1, max_sessions)
        self.max_history_turns = max(1, max_history_turns)
        self.embedder = embedder
        self.min_semantic_score = min_semantic_score
        self._sessions: OrderedDict[str, _SessionState] = OrderedDict()
        self._lock = threading.Lock()

    def _get_session_snapshot(
        self, session_id: str | None
    ) -> tuple[list[tuple[str, str]], str | None]:
        """Return recent turns and last movie title for `session_id`."""
        if not session_id:
            return [], None
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return [], None
            self._sessions.move_to_end(session_id)
            return list(state.turns), state.last_movie_title

    def _record_turn(
        self,
        session_id: str | None,
        user_message: str,
        answer: str,
        movies: list[MovieRecord],
    ) -> None:
        """Persist a turn in bounded in-memory session storage."""
        if not session_id:
            return
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                if len(self._sessions) >= self.max_sessions:
                    self._sessions.popitem(last=False)
                state = _SessionState()
                self._sessions[session_id] = state
            else:
                self._sessions.move_to_end(session_id)

            state.turns.append((user_message, answer))
            if len(state.turns) > self.max_history_turns:
                state.turns = state.turns[-self.max_history_turns :]
            if movies:
                state.last_movie_title = movies[0].title

    def ask(
        self,
        message: str,
        conn: sqlite3.Connection,
        *,
        session_id: str | None = None,
    ) -> ChatResponse:
        """Orchestrate parsing, retrieval, prompt building, and grounded generation."""
        history, last_title = self._get_session_snapshot(session_id)

        intent_llm = self.llm_client if self.use_llm_intent_fallback else None
        parsed = parse_query(message, conn=conn, llm_client=intent_llm)

        # Resolve simple pronoun follow-ups ("who directed it?", "similar to that")
        if (
            last_title
            and parsed.title
            and parsed.title.lower() in _PRONOUN_REFERENCES
        ):
            parsed = parsed.model_copy(update={"title": last_title})

        movies = retrieve_movies_for_intent(
            conn,
            parsed,
            limit=self.max_retrieved_movies,
            embedder=self.embedder,
            min_semantic_score=self.min_semantic_score,
        )
        if movies and parsed.intent == "unknown":
            parsed = parsed.model_copy(
                update={"intent": "semantic_search", "semantic_query": message.strip()}
            )

        if not movies:
            answer = build_no_results_answer(parsed)
            self._record_turn(session_id, message, answer, [])
            return ChatResponse(
                answer=answer,
                intent=parsed.intent,
                entities=ExtractedEntities.from_parsed_query(parsed),
                movies_used=[],
                provider=self.llm_client.provider_name,
                used_fallback=False,
                session_id=session_id,
            )

        user_prompt = build_user_prompt(message, movies, history=history)
        try:
            answer = self.llm_client.generate(
                system_prompt=GROUNDED_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
            used_fallback = False
        except LLMError as exc:
            logger.warning(
                "LLM generation failed (%s); using template fallback.", exc
            )
            answer = build_fallback_answer(message, parsed, movies)
            used_fallback = True

        self._record_turn(session_id, message, answer, movies)
        return ChatResponse(
            answer=answer,
            intent=parsed.intent,
            entities=ExtractedEntities.from_parsed_query(parsed),
            movies_used=movies,
            provider=self.llm_client.provider_name,
            used_fallback=used_fallback,
            session_id=session_id,
        )
