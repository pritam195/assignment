"""Structured SQLite movie retrieval service.

Design notes:
    - Every SQL statement in this module is a static string executed exclusively
      with bound `?` parameters—no string formatting or interpolation into SQL.
    - Optional filters use the `(? IS NULL OR ...)` pattern so query plans stay
      predictable and SQL injection is structurally impossible.
    - Uses `EXISTS` for genre filtering combined with `GROUP_CONCAT(DISTINCT ...)`
      so every returned `MovieRecord` retains its full genre list without row
      duplication.
"""

from difflib import get_close_matches
import sqlite3

from app.models.schemas import MovieRecord

# Shared base SELECT used across retrieval queries.
_BASE_SELECT = """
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
"""

_GET_BY_EXACT_TITLE_SQL = (
    _BASE_SELECT
    + """
WHERE LOWER(m.title) = LOWER(?)
GROUP BY m.id
ORDER BY COALESCE(r.vote_count, 0) DESC, COALESCE(r.vote_average, 0.0) DESC
LIMIT ?;
"""
)

_GET_BY_PARTIAL_TITLE_SQL = (
    _BASE_SELECT
    + """
WHERE LOWER(m.title) LIKE LOWER(?) ESCAPE '\\'
GROUP BY m.id
ORDER BY
    CASE WHEN LOWER(m.title) LIKE LOWER(?) ESCAPE '\\' THEN 0 ELSE 1 END,
    COALESCE(r.vote_count, 0) DESC,
    COALESCE(r.vote_average, 0.0) DESC
LIMIT ?;
"""
)

_GET_BY_ID_SQL = (
    _BASE_SELECT
    + """
WHERE m.id = ?
GROUP BY m.id;
"""
)

_SEARCH_MOVIES_SQL = (
    _BASE_SELECT
    + """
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
ORDER BY COALESCE(r.vote_average, 0.0) DESC, COALESCE(r.vote_count, 0) DESC, m.title ASC
LIMIT ?;
"""
)

_TOP_RATED_SQL = (
    _BASE_SELECT
    + """
WHERE
    COALESCE(r.vote_count, 0) >= ?
    AND (? IS NULL OR EXISTS (
        SELECT 1
        FROM movie_genres mg2
        JOIN genres g2 ON g2.id = mg2.genre_id
        WHERE mg2.movie_id = m.id
          AND LOWER(g2.name) = LOWER(?)
    ))
    AND (? IS NULL OR m.year = ?)
GROUP BY m.id
ORDER BY COALESCE(r.vote_average, 0.0) DESC, COALESCE(r.vote_count, 0) DESC, m.title ASC
LIMIT ?;
"""
)

_SIMILAR_MOVIES_SQL = """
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
    COALESCE(r.vote_count, 0) AS vote_count,
    COUNT(DISTINCT shared_mg.genre_id) AS shared_genre_count
FROM movies m
JOIN movie_genres shared_mg ON shared_mg.movie_id = m.id
JOIN movie_genres target_mg
    ON target_mg.genre_id = shared_mg.genre_id
   AND target_mg.movie_id = ?
LEFT JOIN ratings r ON r.movie_id = m.id
LEFT JOIN movie_genres mg ON mg.movie_id = m.id
LEFT JOIN genres g ON g.id = mg.genre_id
WHERE m.id != ?
  AND COALESCE(r.vote_count, 0) >= ?
GROUP BY m.id
ORDER BY
    shared_genre_count DESC,
    COALESCE(r.vote_average, 0.0) DESC,
    COALESCE(r.vote_count, 0) DESC,
    m.title ASC
LIMIT ?;
"""


def _escape_like(value: str) -> str:
    """Escape SQL LIKE wildcard characters inside a bound parameter value."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _clamp_limit(limit: int, *, default: int = 10, max_limit: int = 100) -> int:
    """Keep query limits within safe positive bounds."""
    if limit <= 0:
        return default
    return min(limit, max_limit)


def _row_to_movie(row: sqlite3.Row) -> MovieRecord:
    """Map a SQLite row to a typed `MovieRecord` Pydantic model."""
    return MovieRecord(
        id=row["id"],
        title=row["title"],
        year=row["year"],
        overview=row["overview"],
        director=row["director"],
        cast=row["cast_members"],
        runtime=row["runtime"],
        release_date=row["release_date"],
        genres=row["genres"],
        vote_average=float(row["vote_average"]),
        vote_count=int(row["vote_count"]),
    )


def get_movie_by_id(conn: sqlite3.Connection, movie_id: int) -> MovieRecord | None:
    """Fetch a single movie by its TMDB integer ID."""
    row = conn.execute(_GET_BY_ID_SQL, (movie_id,)).fetchone()
    return _row_to_movie(row) if row is not None else None


def get_movie_by_title(
    conn: sqlite3.Connection,
    title: str,
    limit: int = 5,
) -> list[MovieRecord]:
    """Look up movies by title: exact (case-insensitive) -> partial -> fuzzy fallback."""
    cleaned = title.strip()
    if not cleaned:
        return []

    safe_limit = _clamp_limit(limit, default=5)

    # 1. Exact case-insensitive match
    rows = conn.execute(_GET_BY_EXACT_TITLE_SQL, (cleaned, safe_limit)).fetchall()
    if rows:
        return [_row_to_movie(row) for row in rows]

    # 2. Partial substring match (prefix matches ranked ahead of mid-string matches)
    escaped = _escape_like(cleaned)
    rows = conn.execute(
        _GET_BY_PARTIAL_TITLE_SQL,
        (f"%{escaped}%", f"{escaped}%", safe_limit),
    ).fetchall()
    if rows:
        return [_row_to_movie(row) for row in rows]

    # 3. Fuzzy fallback using stdlib SequenceMatcher (handles minor typos)
    all_titles = conn.execute("SELECT title FROM movies;").fetchall()
    title_map: dict[str, str] = {}
    for row in all_titles:
        lowered = row["title"].lower()
        title_map.setdefault(lowered, row["title"])

    close_lowered = get_close_matches(
        cleaned.lower(),
        list(title_map.keys()),
        n=safe_limit,
        cutoff=0.6,
    )
    results: list[MovieRecord] = []
    for key in close_lowered:
        matched_rows = conn.execute(
            _GET_BY_EXACT_TITLE_SQL, (title_map[key], 1)
        ).fetchall()
        results.extend(_row_to_movie(row) for row in matched_rows)
    return results[:safe_limit]


def search_movies(
    conn: sqlite3.Connection,
    genre: str | None = None,
    year: int | None = None,
    year_range: tuple[int, int] | None = None,
    director: str | None = None,
    actor: str | None = None,
    min_rating: float | None = None,
    limit: int = 10,
) -> list[MovieRecord]:
    """Filter movies using any combination of structured criteria."""
    clean_genre = genre.strip() if genre and genre.strip() else None
    clean_director = director.strip() if director and director.strip() else None
    clean_actor = actor.strip() if actor and actor.strip() else None

    director_like = f"%{_escape_like(clean_director)}%" if clean_director else None
    actor_like = f"%{_escape_like(clean_actor)}%" if clean_actor else None

    start_year: int | None = None
    end_year: int | None = None
    if year_range is not None:
        start_year, end_year = sorted((int(year_range[0]), int(year_range[1])))

    safe_limit = _clamp_limit(limit, default=10)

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
        safe_limit,
    )
    rows = conn.execute(_SEARCH_MOVIES_SQL, params).fetchall()
    return [_row_to_movie(row) for row in rows]


def top_rated(
    conn: sqlite3.Connection,
    genre: str | None = None,
    year: int | None = None,
    limit: int = 10,
    min_vote_count: int = 100,
) -> list[MovieRecord]:
    """Return highest-rated movies meeting a minimum vote_count threshold."""
    clean_genre = genre.strip() if genre and genre.strip() else None
    safe_limit = _clamp_limit(limit, default=10)
    safe_min_votes = max(0, int(min_vote_count))

    params = (
        safe_min_votes,
        clean_genre,
        clean_genre,
        year,
        year,
        safe_limit,
    )
    rows = conn.execute(_TOP_RATED_SQL, params).fetchall()
    return [_row_to_movie(row) for row in rows]


def get_similar_movies(
    conn: sqlite3.Connection,
    movie: int | str,
    limit: int = 5,
    min_vote_count: int = 50,
) -> list[MovieRecord]:
    """Find movies sharing the most genres with a target movie, ranked by rating."""
    target: MovieRecord | None
    if isinstance(movie, int):
        target = get_movie_by_id(conn, movie)
    else:
        matches = get_movie_by_title(conn, movie, limit=1)
        target = matches[0] if matches else None

    if target is None:
        return []

    safe_limit = _clamp_limit(limit, default=5)
    safe_min_votes = max(0, int(min_vote_count))
    rows = conn.execute(
        _SIMILAR_MOVIES_SQL,
        (target.id, target.id, safe_min_votes, safe_limit),
    ).fetchall()
    return [_row_to_movie(row) for row in rows]
