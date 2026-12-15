"""TMDB 5000 CSV ingestion pipeline into SQLite.

Usage:
    python -m app.ingestion.load_data \
        --movies data/tmdb_5000_movies.csv \
        --credits data/tmdb_5000_credits.csv

Design notes:
    - Uses Python's standard library `csv` + `json` modules (no pandas needed),
      which keeps memory predictable and dependencies minimal.
    - Raises `csv.field_size_limit` because TMDB `cast`/`crew` JSON strings
      frequently exceed Python's 128 KB default field limit.
    - Uses SQLite `ON CONFLICT ... DO UPDATE` (UPSERT) inside a single
      transaction so re-running the script is completely idempotent.
"""

import argparse
import csv
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any

from app.config import BASE_DIR, get_settings
from app.db.connection import db_connection
from app.db.schema import create_schema

logger = logging.getLogger(__name__)

# Windows uses 32-bit C `long` for csv.field_size_limit, so cap at 2^31 - 1.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


@dataclass(frozen=True)
class IngestionStats:
    """Summary counts returned and logged after ingestion completes."""

    movies_processed: int
    movies_skipped: int
    movies_total: int
    genres_total: int
    movie_genres_total: int
    ratings_total: int


def _parse_int(value: Any) -> int | None:
    """Safely parse an integer (handling strings like '148.0'), or return None."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    if not math.isfinite(parsed):
        return None
    return int(parsed)


def _parse_float(value: Any, default: float = 0.0) -> float:
    """Safely parse a finite float, returning `default` on missing/malformed input."""
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        parsed = float(text)
    except ValueError:
        return default
    return parsed if math.isfinite(parsed) else default


def _parse_json_list(raw: str | None, *, field_name: str, movie_id: int | None) -> list[dict[str, Any]]:
    """Parse a TMDB JSON-array column, returning [] on empty or malformed input."""
    if not raw or not raw.strip():
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning(
            "Malformed JSON in %s for movie_id=%s: %s", field_name, movie_id, exc
        )
        return []
    if not isinstance(data, list):
        logger.warning(
            "Expected JSON list in %s for movie_id=%s, got %s",
            field_name,
            movie_id,
            type(data).__name__,
        )
        return []
    return [item for item in data if isinstance(item, dict)]


def extract_year(release_date: str | None) -> int | None:
    """Extract the 4-digit release year from a 'YYYY-MM-DD' string."""
    if not release_date:
        return None
    text = release_date.strip()
    if len(text) < 4 or not text[:4].isdigit():
        return None
    year = int(text[:4])
    return year if 1800 <= year <= 2100 else None


def extract_genres(genres_raw: str | None, *, movie_id: int | None = None) -> list[tuple[int, str]]:
    """Extract unique `(genre_id, genre_name)` pairs from the TMDB genres JSON."""
    items = _parse_json_list(genres_raw, field_name="genres", movie_id=movie_id)
    seen: dict[int, str] = {}
    for item in items:
        genre_id = _parse_int(item.get("id"))
        name = str(item.get("name") or "").strip()
        if genre_id is not None and name:
            seen[genre_id] = name
    return list(seen.items())


def extract_director(crew_raw: str | None, *, movie_id: int | None = None) -> str | None:
    """Extract director name(s) from crew entries where `job == 'Director'`."""
    items = _parse_json_list(crew_raw, field_name="crew", movie_id=movie_id)
    directors: list[str] = []
    for item in items:
        job = str(item.get("job") or "").strip().lower()
        name = str(item.get("name") or "").strip()
        if job == "director" and name:
            directors.append(name)
    if not directors:
        return None
    return ", ".join(dict.fromkeys(directors))


def extract_top_cast(
    cast_raw: str | None, *, limit: int = 5, movie_id: int | None = None
) -> str | None:
    """Extract the top `limit` billed cast members sorted by billing `order`."""
    items = _parse_json_list(cast_raw, field_name="cast", movie_id=movie_id)
    # Stable sort puts entries with an explicit numeric `order` first.
    ordered = sorted(
        items,
        key=lambda item: (
            _parse_int(item.get("order")) is None,
            _parse_int(item.get("order")) or 0,
        ),
    )
    names: list[str] = []
    for item in ordered:
        name = str(item.get("name") or "").strip()
        if name and name not in names:
            names.append(name)
        if len(names) >= limit:
            break
    return ", ".join(names) if names else None


def _load_credits_index(credits_csv: Path) -> dict[int, dict[str, str]]:
    """Read `tmdb_5000_credits.csv` into an in-memory map keyed by `movie_id`."""
    credits_by_id: dict[int, dict[str, str]] = {}
    with credits_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_num, row in enumerate(reader, start=2):
            movie_id = _parse_int(row.get("movie_id") or row.get("id"))
            if movie_id is None:
                logger.warning("Skipping credits row %d: missing/invalid movie_id", row_num)
                continue
            credits_by_id[movie_id] = row
    return credits_by_id


def load_tmdb_data(
    movies_csv: str | Path,
    credits_csv: str | Path,
    db_path: str | Path | None = None,
) -> IngestionStats:
    """Ingest TMDB 5000 movies and credits CSVs into SQLite idempotently.

    Args:
        movies_csv: Path to `tmdb_5000_movies.csv`.
        credits_csv: Path to `tmdb_5000_credits.csv`.
        db_path: Optional SQLite file path (defaults to `settings.database_path`).
    """
    movies_path = Path(movies_csv)
    credits_path = Path(credits_csv)

    if not movies_path.is_file():
        raise FileNotFoundError(f"Movies CSV not found: {movies_path}")
    if not credits_path.is_file():
        raise FileNotFoundError(f"Credits CSV not found: {credits_path}")

    logger.info("Loading credits from %s", credits_path)
    credits_by_id = _load_credits_index(credits_path)
    logger.info("Indexed %d credit records", len(credits_by_id))

    movies_processed = 0
    movies_skipped = 0

    with db_connection(db_path) as conn:
        create_schema(conn)

        with movies_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row_num, row in enumerate(reader, start=2):
                movie_id = _parse_int(row.get("id"))
                title = (row.get("title") or "").strip()
                if movie_id is None or not title:
                    logger.warning(
                        "Skipping movies row %d: missing/invalid id=%r or title=%r",
                        row_num,
                        row.get("id"),
                        row.get("title"),
                    )
                    movies_skipped += 1
                    continue

                credit_row = credits_by_id.get(movie_id, {})
                release_date = (row.get("release_date") or "").strip() or None
                year = extract_year(release_date)
                overview = (row.get("overview") or "").strip() or None
                runtime = _parse_int(row.get("runtime"))
                director = extract_director(credit_row.get("crew"), movie_id=movie_id)
                top_cast = extract_top_cast(
                    credit_row.get("cast"), limit=5, movie_id=movie_id
                )

                vote_average = _parse_float(row.get("vote_average"), default=0.0)
                vote_count = _parse_int(row.get("vote_count"))
                if vote_count is None or vote_count < 0:
                    vote_count = 0

                conn.execute(
                    """
                    INSERT INTO movies (
                        id, title, year, overview, director, "cast", runtime, release_date
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        title = excluded.title,
                        year = excluded.year,
                        overview = excluded.overview,
                        director = excluded.director,
                        "cast" = excluded."cast",
                        runtime = excluded.runtime,
                        release_date = excluded.release_date;
                    """,
                    (
                        movie_id,
                        title,
                        year,
                        overview,
                        director,
                        top_cast,
                        runtime,
                        release_date,
                    ),
                )

                conn.execute(
                    """
                    INSERT INTO ratings (movie_id, vote_average, vote_count)
                    VALUES (?, ?, ?)
                    ON CONFLICT(movie_id) DO UPDATE SET
                        vote_average = excluded.vote_average,
                        vote_count = excluded.vote_count;
                    """,
                    (movie_id, vote_average, vote_count),
                )

                # Refresh genre links cleanly so re-runs stay idempotent even if genres change.
                conn.execute("DELETE FROM movie_genres WHERE movie_id = ?;", (movie_id,))
                for genre_id, genre_name in extract_genres(
                    row.get("genres"), movie_id=movie_id
                ):
                    conn.execute(
                        """
                        INSERT INTO genres (id, name)
                        VALUES (?, ?)
                        ON CONFLICT(id) DO UPDATE SET name = excluded.name;
                        """,
                        (genre_id, genre_name),
                    )
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO movie_genres (movie_id, genre_id)
                        VALUES (?, ?);
                        """,
                        (movie_id, genre_id),
                    )

                movies_processed += 1

        movies_total = conn.execute("SELECT COUNT(*) FROM movies;").fetchone()[0]
        genres_total = conn.execute("SELECT COUNT(*) FROM genres;").fetchone()[0]
        movie_genres_total = conn.execute(
            "SELECT COUNT(*) FROM movie_genres;"
        ).fetchone()[0]
        ratings_total = conn.execute("SELECT COUNT(*) FROM ratings;").fetchone()[0]

    stats = IngestionStats(
        movies_processed=movies_processed,
        movies_skipped=movies_skipped,
        movies_total=movies_total,
        genres_total=genres_total,
        movie_genres_total=movie_genres_total,
        ratings_total=ratings_total,
    )
    logger.info(
        "Ingestion complete: processed=%d, skipped=%d | DB totals -> "
        "movies=%d, genres=%d, movie_genres=%d, ratings=%d",
        stats.movies_processed,
        stats.movies_skipped,
        stats.movies_total,
        stats.genres_total,
        stats.movie_genres_total,
        stats.ratings_total,
    )
    return stats


def _build_arg_parser() -> argparse.ArgumentParser:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Load TMDB 5000 movies & credits CSVs into SQLite."
    )
    parser.add_argument(
        "--movies",
        default=str(BASE_DIR / "data" / "tmdb_5000_movies.csv"),
        help="Path to tmdb_5000_movies.csv",
    )
    parser.add_argument(
        "--credits",
        default=str(BASE_DIR / "data" / "tmdb_5000_credits.csv"),
        help="Path to tmdb_5000_credits.csv",
    )
    parser.add_argument(
        "--db",
        default=settings.database_path,
        help="Path to output SQLite database file",
    )
    return parser


def main() -> None:
    """CLI entrypoint for dataset ingestion."""
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args()
    load_tmdb_data(args.movies, args.credits, args.db)


if __name__ == "__main__":
    main()
