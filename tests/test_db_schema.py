"""Tests for SQLite schema creation, indexes, and foreign-key enforcement."""

import sqlite3
from pathlib import Path

import pytest

from app.db.connection import db_connection, get_connection
from app.db.schema import create_schema, init_db


def test_schema_creates_expected_tables_and_columns() -> None:
    """All four normalized tables should exist with the exact expected columns."""
    conn = get_connection(":memory:")
    try:
        create_schema(conn)

        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table';"
            ).fetchall()
        }
        assert {"movies", "genres", "movie_genres", "ratings"}.issubset(tables)

        movie_cols = [
            row["name"] for row in conn.execute("PRAGMA table_info(movies);").fetchall()
        ]
        assert movie_cols == [
            "id",
            "title",
            "year",
            "overview",
            "director",
            "cast",
            "runtime",
            "release_date",
        ]

        genre_cols = [
            row["name"] for row in conn.execute("PRAGMA table_info(genres);").fetchall()
        ]
        assert genre_cols == ["id", "name"]

        mg_cols = [
            row["name"]
            for row in conn.execute("PRAGMA table_info(movie_genres);").fetchall()
        ]
        assert mg_cols == ["movie_id", "genre_id"]

        rating_cols = [
            row["name"] for row in conn.execute("PRAGMA table_info(ratings);").fetchall()
        ]
        assert rating_cols == ["movie_id", "vote_average", "vote_count"]
    finally:
        conn.close()


def test_schema_creates_expected_indexes() -> None:
    """Indexes on title, year, director, and genre should be created."""
    conn = get_connection(":memory:")
    try:
        create_schema(conn)
        indexes = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index';"
            ).fetchall()
        }
        expected = {
            "idx_movies_title",
            "idx_movies_year",
            "idx_movies_director",
            "idx_genres_name",
            "idx_movie_genres_genre_id",
        }
        assert expected.issubset(indexes)
    finally:
        conn.close()


def test_foreign_keys_are_enforced() -> None:
    """Inserting a rating for a missing movie_id must fail with IntegrityError."""
    conn = get_connection(":memory:")
    try:
        create_schema(conn)
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO ratings (movie_id, vote_average, vote_count) VALUES (999, 8.5, 100);"
            )
    finally:
        conn.close()


def test_init_db_is_idempotent(tmp_path: Path) -> None:
    """Calling init_db twice on a file database should succeed cleanly."""
    db_file = tmp_path / "test_movies.db"
    init_db(db_file)
    init_db(db_file)

    assert db_file.exists()
    with db_connection(db_file) as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM movies;").fetchone()
        assert row["cnt"] == 0
