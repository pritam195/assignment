"""SQLite database schema definition and initialization.

Tables:
    - movies: Core movie metadata (TMDB id, title, year, overview, etc.).
    - genres: Normalized genre lookup table.
    - movie_genres: Many-to-many join table between movies and genres.
    - ratings: Vote metrics stored separately for clean 1:1 normalization.
"""

from pathlib import Path
import sqlite3

from app.db.connection import db_connection

# Note: `"cast"` is double-quoted because CAST is a reserved SQL keyword.
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS movies (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    year INTEGER,
    overview TEXT,
    director TEXT,
    "cast" TEXT,
    runtime INTEGER,
    release_date TEXT
);

CREATE TABLE IF NOT EXISTS genres (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS movie_genres (
    movie_id INTEGER NOT NULL,
    genre_id INTEGER NOT NULL,
    PRIMARY KEY (movie_id, genre_id),
    FOREIGN KEY (movie_id) REFERENCES movies(id) ON DELETE CASCADE,
    FOREIGN KEY (genre_id) REFERENCES genres(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ratings (
    movie_id INTEGER PRIMARY KEY,
    vote_average REAL NOT NULL DEFAULT 0.0,
    vote_count INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (movie_id) REFERENCES movies(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS movie_embeddings (
    movie_id INTEGER PRIMARY KEY,
    model_name TEXT NOT NULL,
    vector BLOB NOT NULL,
    FOREIGN KEY (movie_id) REFERENCES movies(id) ON DELETE CASCADE
);

-- Indexes for fast case-insensitive lookups and filtered queries.
CREATE INDEX IF NOT EXISTS idx_movies_title ON movies(title COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_movies_year ON movies(year);
CREATE INDEX IF NOT EXISTS idx_movies_director ON movies(director COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_genres_name ON genres(name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_movie_genres_genre_id ON movie_genres(genre_id);
"""


def create_schema(conn: sqlite3.Connection) -> None:
    """Create all tables and indexes on an existing SQLite connection."""
    conn.executescript(SCHEMA_SQL)
    # `executescript` issues an implicit COMMIT and resets pragmas in some versions,
    # so re-assert foreign_keys=ON right after.
    conn.execute("PRAGMA foreign_keys = ON;")


def init_db(db_path: str | Path | None = None) -> None:
    """Initialize the SQLite database file with the application schema."""
    with db_connection(db_path) as conn:
        create_schema(conn)


if __name__ == "__main__":
    init_db()
    print("Database schema initialized successfully.")
