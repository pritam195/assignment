"""Unit and integration tests for TMDB 5000 CSV ingestion."""

import csv
import json
from pathlib import Path

import pytest

from app.db.connection import db_connection
from app.ingestion.load_data import (
    extract_director,
    extract_genres,
    extract_top_cast,
    extract_year,
    load_tmdb_data,
)


def test_extract_helpers() -> None:
    """Verify JSON and date extraction helpers handle valid and malformed data."""
    assert extract_year("2010-07-16") == 2010
    assert extract_year("") is None
    assert extract_year("unknown") is None

    genres_json = json.dumps([{"id": 28, "name": "Action"}, {"id": 878, "name": "Sci-Fi"}])
    assert extract_genres(genres_json, movie_id=1) == [(28, "Action"), (878, "Sci-Fi")]
    assert extract_genres("{bad json", movie_id=1) == []

    crew_json = json.dumps(
        [
            {"job": "Producer", "name": "Emma Thomas"},
            {"job": "Director", "name": "Christopher Nolan"},
        ]
    )
    assert extract_director(crew_json, movie_id=1) == "Christopher Nolan"
    assert extract_director("[]", movie_id=1) is None

    cast_json = json.dumps(
        [
            {"name": "Actor Six", "order": 5},
            {"name": "Actor Two", "order": 1},
            {"name": "Actor One", "order": 0},
            {"name": "Actor Four", "order": 3},
            {"name": "Actor Three", "order": 2},
            {"name": "Actor Five", "order": 4},
        ]
    )
    assert (
        extract_top_cast(cast_json, limit=5, movie_id=1)
        == "Actor One, Actor Two, Actor Three, Actor Four, Actor Five"
    )


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_load_tmdb_data_merges_and_is_idempotent(tmp_path: Path) -> None:
    """Ingesting CSVs should populate all tables and remain safe when re-run."""
    movies_csv = tmp_path / "tmdb_5000_movies.csv"
    credits_csv = tmp_path / "tmdb_5000_credits.csv"
    db_file = tmp_path / "movies.db"

    _write_csv(
        movies_csv,
        ["id", "title", "release_date", "overview", "runtime", "genres", "vote_average", "vote_count"],
        [
            {
                "id": "27205",
                "title": "Inception",
                "release_date": "2010-07-15",
                "overview": "A thief who steals corporate secrets through dream-sharing.",
                "runtime": "148.0",
                "genres": json.dumps([{"id": 28, "name": "Action"}, {"id": 878, "name": "Science Fiction"}]),
                "vote_average": "8.1",
                "vote_count": "13752",
            },
            {
                "id": "99999",
                "title": "Malformed Movie",
                "release_date": "bad-date",
                "overview": "",
                "runtime": "",
                "genres": "not-valid-json",
                "vote_average": "nan",
                "vote_count": "",
            },
            {
                "id": "",
                "title": "Row Without ID",
                "release_date": "2020-01-01",
                "overview": "Should be skipped.",
                "runtime": "90",
                "genres": "[]",
                "vote_average": "5.0",
                "vote_count": "10",
            },
        ],
    )

    _write_csv(
        credits_csv,
        ["movie_id", "title", "cast", "crew"],
        [
            {
                "movie_id": "27205",
                "title": "Inception",
                "cast": json.dumps(
                    [
                        {"name": "Leonardo DiCaprio", "order": 0},
                        {"name": "Joseph Gordon-Levitt", "order": 1},
                        {"name": "Elliot Page", "order": 2},
                        {"name": "Tom Hardy", "order": 3},
                        {"name": "Ken Watanabe", "order": 4},
                        {"name": "Dileep Rao", "order": 5},
                    ]
                ),
                "crew": json.dumps([{"job": "Director", "name": "Christopher Nolan"}]),
            }
        ],
    )

    first_stats = load_tmdb_data(movies_csv, credits_csv, db_file)
    second_stats = load_tmdb_data(movies_csv, credits_csv, db_file)

    assert first_stats.movies_processed == 2
    assert first_stats.movies_skipped == 1
    assert first_stats == second_stats
    assert second_stats.movies_total == 2
    assert second_stats.genres_total == 2
    assert second_stats.movie_genres_total == 2
    assert second_stats.ratings_total == 2

    with db_connection(db_file) as conn:
        inception = conn.execute(
            'SELECT title, year, director, "cast", runtime FROM movies WHERE id = 27205;'
        ).fetchone()
        assert inception["title"] == "Inception"
        assert inception["year"] == 2010
        assert inception["director"] == "Christopher Nolan"
        assert inception["runtime"] == 148
        assert inception["cast"] == (
            "Leonardo DiCaprio, Joseph Gordon-Levitt, Elliot Page, Tom Hardy, Ken Watanabe"
        )

        malformed = conn.execute(
            "SELECT m.year, r.vote_average, r.vote_count "
            "FROM movies m JOIN ratings r ON r.movie_id = m.id WHERE m.id = 99999;"
        ).fetchone()
        assert malformed["year"] is None
        assert malformed["vote_average"] == 0.0
        assert malformed["vote_count"] == 0


def test_missing_csv_raises_file_not_found(tmp_path: Path) -> None:
    """Missing input CSVs should raise a clear FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_tmdb_data(tmp_path / "missing.csv", tmp_path / "missing2.csv", tmp_path / "db.sqlite")
