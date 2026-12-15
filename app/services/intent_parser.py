"""Natural-language intent and entity parser for movie queries.

Design notes:
    - Primary path is deterministic rule-based parsing (regex + keyword cues +
      genre vocabulary loaded from SQLite). This gives sub-millisecond latency,
      zero token cost, and predictable testability for common query shapes.
    - Optional LLM fallback runs ONLY when rules return `intent="unknown"`,
      requesting strict JSON constrained to the `ParsedQuery` schema.
"""

from datetime import datetime
from difflib import get_close_matches
import json
import logging
import re
import sqlite3
from typing import Protocol

from pydantic import ValidationError

from app.models.schemas import ParsedQuery

logger = logging.getLogger(__name__)

# Fallback TMDB genre vocabulary used when no DB connection is supplied (or DB is empty).
DEFAULT_GENRES: tuple[str, ...] = (
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "History",
    "Horror",
    "Music",
    "Mystery",
    "Romance",
    "Science Fiction",
    "TV Movie",
    "Thriller",
    "War",
    "Western",
)

# Common colloquial synonyms mapped to canonical TMDB genre names.
GENRE_ALIASES: dict[str, tuple[str, ...]] = {
    "sci-fi": ("Science Fiction",),
    "scifi": ("Science Fiction",),
    "sci fi": ("Science Fiction",),
    "rom-com": ("Romance", "Comedy"),
    "romcom": ("Romance", "Comedy"),
    "romantic": ("Romance",),
    "comedies": ("Comedy",),
    "documentaries": ("Documentary",),
    "animated": ("Animation",),
    "cartoon": ("Animation",),
    "cartoons": ("Animation",),
    "musical": ("Music",),
    "musicals": ("Music",),
    "thrillers": ("Thriller",),
    "dramas": ("Drama",),
    "mysteries": ("Mystery",),
    "horrors": ("Horror",),
    "westerns": ("Western",),
    "historical": ("History",),
}

_DECADE_WORD_MAP: dict[str, int] = {
    "seventies": 1970,
    "eighties": 1980,
    "nineties": 1990,
}

_NON_TITLE_PHRASES: frozenset[str] = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank you",
        "bye",
        "goodbye",
        "help",
        "ok",
        "okay",
        "yes",
        "no",
    }
)

# Precompiled regexes for temporal, rating, and intent extraction.
_RANGE_BETWEEN_RE = re.compile(
    r"\b(?:between|from)\s+((?:19|20)\d{2})\s+(?:and|to|-)\s+((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_RANGE_DASH_RE = re.compile(r"\b((?:19|20)\d{2})\s*[-–]\s*((?:19|20)\d{2})\b")
_DECADE_4_RE = re.compile(r"\b((?:19|20)\d0)s\b", re.IGNORECASE)
_DECADE_2_RE = re.compile(r"\b(?:the\s+)?(\d0)s\b", re.IGNORECASE)
_SINCE_RE = re.compile(r"\b(since|after)\s+((?:19|20)\d{2})\b", re.IGNORECASE)
_BEFORE_RE = re.compile(r"\bbefore\s+((?:19|20)\d{2})\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(?:(?:from|in|of|year)\s+)?((?:19|20)\d{2})\b", re.IGNORECASE)

_MIN_RATING_RE = re.compile(
    r"(?:"
    r"(?:rating|rated|score|imdb|tmdb)\s*(?:of\s*)?(?:above|over|at\s+least|>=|>)?\s*(\d+(?:\.\d+)?)"
    r"|"
    r"(?:above|over|at\s+least|>=)\s*(\d+(?:\.\d+)?)\s*(?:rating|stars|star|/10)?"
    r"|"
    r"(\d+(?:\.\d+)?)\s*\+\s*(?:rating|stars|star)"
    r")",
    re.IGNORECASE,
)

_SIMILAR_RE = re.compile(
    r"(?:similar\s+to|(?:movies|films|something|anything|recommendations?)\s+like)\s+(.+)",
    re.IGNORECASE,
)
_DETAILS_RE = re.compile(
    r"(?:tell\s+me\s+(?:more\s+)?about|what(?:'s|\s+is)(?=\s+.+?\s+about\b)|"
    r"details\s+(?:for|about|on)|info\s+(?:about|on)|"
    r"overview\s+of|plot\s+of|summary\s+of|who\s+directed|who\s+starred\s+in|cast\s+of|"
    r"when\s+was|how\s+long\s+is|rating\s+of)\s+(.+)",
    re.IGNORECASE,
)
_DIRECTOR_RE = re.compile(
    r"(?:directed\s+by|(?:movies|films)\s+by|director\s+)([a-zA-Z0-9 .'\-]+)",
    re.IGNORECASE,
)
_ACTOR_RE = re.compile(
    r"(?:starring|acted\s+by|featuring|actor\s+|(?:movies|films)\s+with\s+)([a-zA-Z0-9 .'\-]+)",
    re.IGNORECASE,
)
_TOP_RATED_RE = re.compile(
    r"\b(?:top[\s\-]*rated|highest[\s\-]*rated|best[\s\-]*rated|"
    r"best\s+(?:[\w\-]+\s+){0,2}(?:movies?|films?)|top\s+\d+)\b",
    re.IGNORECASE,
)
_RECOMMEND_RE = re.compile(
    r"\b(?:recommend|suggest|looking\s+for|find\s+me|show\s+me|give\s+me|what\s+should\s+i\s+watch|any\s+good)\b",
    re.IGNORECASE,
)
_SUFFIX_DETAILS_RE = re.compile(
    r"^(.+?)\s+(?:information|info|details|overview|plot|summary|cast|rating|runtime|movies?|films?)$",
    re.IGNORECASE,
)
_SEMANTIC_ABOUT_RE = re.compile(
    r"\b(?:movies?|films?|something|stories|recommendations?)\s+about\s+(.+)",
    re.IGNORECASE,
)

# Clauses that mark the end of an extracted entity name (director, actor, or title).
_TRAILING_CLAUSE_RE = re.compile(
    r"\s+(?:from\s+(?:the\s+)?(?:\d{2,4}s|\d{4})|in\s+(?:the\s+)?(?:\d{2,4}s|\d{4})|"
    r"between\s+\d{4}|since\s+\d{4}|after\s+\d{4}|before\s+\d{4}|"
    r"rated\s+|with\s+rating|above\s+\d|over\s+\d|released\b|please\b).*$",
    re.IGNORECASE,
)


class SupportsTextGeneration(Protocol):
    """Minimal protocol for an optional LLM client used during fallback parsing."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a text response given system and user prompts."""
        ...


def load_genre_vocabulary(conn: sqlite3.Connection | None = None) -> list[str]:
    """Load canonical genre names from SQLite, falling back to TMDB defaults."""
    if conn is not None:
        try:
            rows = conn.execute("SELECT name FROM genres ORDER BY name ASC;").fetchall()
            names = [row["name"] if isinstance(row, sqlite3.Row) else row[0] for row in rows]
            if names:
                return names
        except sqlite3.Error as exc:
            logger.warning("Could not load genres from SQLite, using defaults: %s", exc)
    return list(DEFAULT_GENRES)


def _clean_phrase(text: str) -> str | None:
    """Trim punctuation, trailing filler clauses, and optional quotes."""
    cleaned = text.strip().rstrip("?.!,;:")
    cleaned = _TRAILING_CLAUSE_RE.sub("", cleaned).strip()
    cleaned = cleaned.strip("\"'").strip()
    # Remove trailing "about" from questions like "what is Inception about?"
    cleaned = re.sub(r"\s+about$", "", cleaned, flags=re.IGNORECASE).strip()
    # Remove trailing "released" or "movies"/"films" only when appropriate
    return cleaned or None


def _clean_title(text: str) -> str | None:
    """Clean an extracted movie title, stripping generic prefixes like 'the movie'."""
    cleaned = _clean_phrase(text)
    if not cleaned:
        return None
    cleaned = re.sub(r"^(?:the\s+)?(?:movie|film)\s+", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip() or None


def _extract_genres(query: str, genre_vocab: list[str]) -> list[str]:
    """Match canonical DB genres and common aliases in the query."""
    vocab_lower = {g.lower(): g for g in genre_vocab}
    found: list[str] = []

    for canonical in genre_vocab:
        pattern = re.compile(rf"\b{re.escape(canonical)}\b", re.IGNORECASE)
        if pattern.search(query) and canonical not in found:
            found.append(canonical)

    for alias, targets in GENRE_ALIASES.items():
        pattern = re.compile(rf"\b{re.escape(alias)}\b", re.IGNORECASE)
        if pattern.search(query):
            for target in targets:
                resolved = vocab_lower.get(target.lower(), target)
                if resolved not in found:
                    found.append(resolved)

    return found


def _extract_time_filter(query: str) -> tuple[int | None, tuple[int, int] | None]:
    """Extract either a single release year or an inclusive `(start, end)` year range."""
    current_year = datetime.now().year

    for regex in (_RANGE_BETWEEN_RE, _RANGE_DASH_RE):
        match = regex.search(query)
        if match:
            start, end = sorted((int(match.group(1)), int(match.group(2))))
            return None, (start, end)

    match = _DECADE_4_RE.search(query)
    if match:
        decade = int(match.group(1))
        return None, (decade, decade + 9)

    match = _DECADE_2_RE.search(query)
    if match:
        two_digit = int(match.group(1))
        century = 2000 if two_digit <= 20 else 1900
        decade = century + two_digit
        return None, (decade, decade + 9)

    for word, decade in _DECADE_WORD_MAP.items():
        if re.search(rf"\b{word}\b", query, re.IGNORECASE):
            return None, (decade, decade + 9)

    match = _SINCE_RE.search(query)
    if match:
        keyword = match.group(1).lower()
        yr = int(match.group(2))
        start = yr + 1 if keyword == "after" else yr
        return None, (start, max(current_year, start))

    match = _BEFORE_RE.search(query)
    if match:
        yr = int(match.group(1))
        return None, (1888, yr - 1)

    match = _YEAR_RE.search(query)
    if match:
        return int(match.group(1)), None

    return None, None


def _extract_min_rating(query: str) -> float | None:
    """Extract a minimum rating threshold (0-10 scale) if explicitly requested."""
    match = _MIN_RATING_RE.search(query)
    if not match:
        return None
    raw_num = next((g for g in match.groups() if g is not None), None)
    if raw_num is None:
        return None
    value = float(raw_num)
    return value if 0.0 <= value <= 10.0 else None


def _parse_with_rules(query: str, genre_vocab: list[str]) -> ParsedQuery:
    """Run deterministic regex and keyword-based intent/entity extraction."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return ParsedQuery(intent="unknown", raw_query=query)

    # 1. Similar movies ("movies like Inception", "similar to Avatar")
    if match := _SIMILAR_RE.search(cleaned_query):
        title = _clean_title(match.group(1))
        if title:
            return ParsedQuery(
                intent="similar_movies",
                title=title,
                raw_query=query,
            )

    # 2. Specific movie details ("tell me about Inception", "who directed Interstellar")
    # Checked before generic genre/year extraction so titles like "1917" or
    # "American History X" are not misread as year/genre filters.
    if match := _DETAILS_RE.search(cleaned_query):
        title = _clean_title(match.group(1))
        if title:
            return ParsedQuery(
                intent="movie_details",
                title=title,
                raw_query=query,
            )

    genres = _extract_genres(cleaned_query, genre_vocab)
    year, year_range = _extract_time_filter(cleaned_query)
    min_rating = _extract_min_rating(cleaned_query)

    semantic_query: str | None = None
    if match := _SEMANTIC_ABOUT_RE.search(cleaned_query):
        semantic_query = _clean_phrase(match.group(1))

    director: str | None = None
    if match := _DIRECTOR_RE.search(cleaned_query):
        director = _clean_phrase(match.group(1))

    actor: str | None = None
    if match := _ACTOR_RE.search(cleaned_query):
        actor = _clean_phrase(match.group(1))

    # 3. Director / Actor specific intents
    if director:
        return ParsedQuery(
            intent="search_by_director",
            director=director,
            genres=genres,
            year=year,
            year_range=year_range,
            min_rating=min_rating,
            semantic_query=semantic_query,
            raw_query=query,
        )

    if actor:
        return ParsedQuery(
            intent="search_by_actor",
            actor=actor,
            genres=genres,
            year=year,
            year_range=year_range,
            min_rating=min_rating,
            semantic_query=semantic_query,
            raw_query=query,
        )

    # 4. Top-rated queries ("top rated sci-fi movies", "best 90s comedies")
    if _TOP_RATED_RE.search(cleaned_query):
        return ParsedQuery(
            intent="top_rated",
            genres=genres,
            year=year,
            year_range=year_range,
            min_rating=min_rating,
            semantic_query=semantic_query,
            raw_query=query,
        )

    # 5. General recommendations / structured search (with optional semantic topic)
    has_filters = bool(genres or year or year_range or min_rating is not None)
    if has_filters or _RECOMMEND_RE.search(cleaned_query):
        return ParsedQuery(
            intent="recommend_movies",
            genres=genres,
            year=year,
            year_range=year_range,
            min_rating=min_rating,
            semantic_query=semantic_query,
            raw_query=query,
        )

    # 6. Pure conceptual/plot query ("movies about dreams inside dreams")
    if semantic_query:
        return ParsedQuery(
            intent="semantic_search",
            semantic_query=semantic_query,
            raw_query=query,
        )

    # 7. Suffix title queries ("avengers information", "spiderman movie")
    if match := _SUFFIX_DETAILS_RE.search(cleaned_query):
        title = _clean_title(match.group(1))
        if title:
            return ParsedQuery(
                intent="movie_details",
                title=title,
                raw_query=query,
            )

    return ParsedQuery(intent="unknown", raw_query=query)


def _parse_with_llm_fallback(
    query: str,
    genre_vocab: list[str],
    llm_client: SupportsTextGeneration,
) -> ParsedQuery:
    """Ask the LLM to classify an unrecognized query into strict ParsedQuery JSON."""
    system_prompt = (
        "You are an intent and entity extractor for a movie database assistant. "
        "Return ONLY a single valid JSON object—no markdown, no explanation—with these keys:\n"
        '{\n'
        '  "intent": "recommend_movies | movie_details | search_by_director | '
        'search_by_actor | top_rated | similar_movies | unknown",\n'
        '  "title": string or null,\n'
        '  "genres": array of strings from allowed genres,\n'
        '  "year": integer or null,\n'
        '  "year_range": [start_year, end_year] or null,\n'
        '  "director": string or null,\n'
        '  "actor": string or null,\n'
        '  "min_rating": number (0-10) or null\n'
        "}\n"
        f"Allowed genres: {', '.join(genre_vocab)}."
    )
    try:
        raw_response = llm_client.generate(system_prompt=system_prompt, user_prompt=query)
        cleaned = raw_response.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
        payload = json.loads(cleaned)
        if not isinstance(payload, dict):
            raise ValueError("LLM fallback response is not a JSON object")
        payload["raw_query"] = query
        payload["used_llm_fallback"] = True
        return ParsedQuery.model_validate(payload)
    except (json.JSONDecodeError, ValidationError, ValueError, Exception) as exc:
        logger.warning("LLM fallback intent parsing failed: %s", exc)
        return ParsedQuery(intent="unknown", raw_query=query)


def _match_bare_movie_title(query: str, conn: sqlite3.Connection) -> str | None:
    """Match short bare inputs like 'interstellar' or 'Intersteller' against DB titles."""
    if "?" in query:
        return None
    cleaned = _clean_title(query)
    if not cleaned or len(cleaned) < 3 or len(cleaned.split()) > 5:
        return None
    if cleaned.lower() in _NON_TITLE_PHRASES:
        return None

    try:
        exact = conn.execute(
            "SELECT title FROM movies WHERE LOWER(title) = LOWER(?) LIMIT 1;",
            (cleaned,),
        ).fetchone()
        if exact is not None:
            return exact["title"] if isinstance(exact, sqlite3.Row) else exact[0]

        rows = conn.execute("SELECT title FROM movies;").fetchall()
    except sqlite3.Error as exc:
        logger.warning("Bare-title lookup failed: %s", exc)
        return None

    title_map: dict[str, str] = {}
    for row in rows:
        title = row["title"] if isinstance(row, sqlite3.Row) else row[0]
        title_map.setdefault(title.lower(), title)

    matches = get_close_matches(cleaned.lower(), list(title_map.keys()), n=1, cutoff=0.78)
    return title_map[matches[0]] if matches else None


def parse_query(
    query: str,
    conn: sqlite3.Connection | None = None,
    llm_client: SupportsTextGeneration | None = None,
) -> ParsedQuery:
    """Parse a natural-language user message into a structured `ParsedQuery`.

    Uses deterministic rules first; checks bare movie titles against SQLite if
    available, and invokes `llm_client` only when the query remains `unknown`.
    """
    genre_vocab = load_genre_vocabulary(conn)
    parsed = _parse_with_rules(query, genre_vocab)
    if parsed.intent == "unknown" and conn is not None and query.strip():
        matched_title = _match_bare_movie_title(query, conn)
        if matched_title:
            return ParsedQuery(
                intent="movie_details",
                title=matched_title,
                raw_query=query,
            )
    if parsed.intent == "unknown" and llm_client is not None and query.strip():
        return _parse_with_llm_fallback(query, genre_vocab, llm_client)
    return parsed
