"""Unit tests for structured SQLite movie retrieval using an in-memory fixture."""

import sqlite3
from typing import Iterator

import pytest

from app.db.connection import get_connection
from app.db.schema import create_schema
from app.models.schemas import MovieRecord
from app.services.retriever import (
    get_movie_by_id,
    get_movie_by_title,
    get_similar_movies,
    search_movies,
    top_rated,
)


@pytest.fixture()
def movie_db() -> Iterator[sqlite3.Connection]:
    """Create a small in-memory SQLite database populated with sample movies."""
    conn = get_connection(":memory:")
    create_schema(conn)

    genres = [
        (28, "Action"),
        (878, "Science Fiction"),
        (18, "Drama"),
        (80, "Crime"),
        (35, "Comedy"),
    ]
    conn.executemany("INSERT INTO genres (id, name) VALUES (?, ?);", genres)

    movies = [
        (
            27205,
            "Inception",
            2010,
            "A thief enters dreams to plant an idea.",
            "Christopher Nolan",
            "Leonardo DiCaprio, Joseph Gordon-Levitt, Elliot Page, Tom Hardy, Ken Watanabe",
            148,
            "2010-07-15",
        ),
        (
            155,
            "The Dark Knight",
            2008,
            "Batman faces the Joker in Gotham City.",
            "Christopher Nolan",
            "Christian Bale, Heath Ledger, Aaron Eckhart, Michael Caine, Maggie Gyllenhaal",
            152,
            "2008-07-16",
        ),
        (
            49026,
            "The Dark Knight Rises",
            2012,
            "Bane forces Batman out of exile.",
            "Christopher Nolan",
            "Christian Bale, Tom Hardy, Anne Hathaway, Gary Oldman, Joseph Gordon-Levitt",
            165,
            "2012-07-16",
        ),
        (
            157336,
            "Interstellar",
            2014,
            "Explorers travel through a wormhole in space.",
            "Christopher Nolan",
            "Matthew McConaughey, Anne Hathaway, Jessica Chastain, Michael Caine",
            169,
            "2014-11-05",
        ),
        (
            120467,
            "The Grand Budapest Hotel",
            2014,
            "Adventures of a concierge at a famous European hotel.",
            "Wes Anderson",
            "Ralph Fiennes, Tony Revolori, F. Murray Abraham, Saoirse Ronan",
            99,
            "2014-02-26",
        ),
        (
            999999,
            "Obscure Indie Masterpiece",
            2020,
            "An ultra-niche short film with almost no votes.",
            "Indie Director",
            "Unknown Actor",
            85,
            "2020-05-01",
        ),
    ]
    conn.executemany(
        'INSERT INTO movies (id, title, year, overview, director, "cast", runtime, release_date) '
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
        movies,
    )

    ratings = [
        (27205, 8.3, 14000),
        (155, 8.5, 18000),
        (49026, 7.6, 9000),
        (157336, 8.4, 11000),
        (120467, 8.0, 4500),
        (999999, 9.9, 3),  # High score but tiny vote_count
    ]
    conn.executemany(
        "INSERT INTO ratings (movie_id, vote_average, vote_count) VALUES (?, ?, ?);",
        ratings,
    )

    movie_genres = [
        (27205, 28),
        (27205, 878),
        (155, 28),
        (155, 80),
        (155, 18),
        (49026, 28),
        (49026, 80),
        (157336, 878),
        (157336, 18),
        (120467, 35),
        (120467, 18),
        (999999, 28),
    ]
    conn.executemany(
        "INSERT INTO movie_genres (movie_id, genre_id) VALUES (?, ?);",
        movie_genres,
    )
    conn.commit()

    try:
        yield conn
    finally:
        conn.close()


def test_get_movie_by_id_and_exact_title(movie_db: sqlite3.Connection) -> None:
    """Exact case-insensitive lookup should return a fully populated MovieRecord."""
    by_id = get_movie_by_id(movie_db, 27205)
    assert isinstance(by_id, MovieRecord)
    assert by_id.title == "Inception"

    results = get_movie_by_title(movie_db, "inception")
    assert len(results) == 1
    movie = results[0]
    assert movie.id == 27205
    assert movie.director == "Christopher Nolan"
    assert set(movie.genres) == {"Action", "Science Fiction"}
    assert "Leonardo DiCaprio" in movie.cast
    assert movie.vote_average == 8.3


def test_get_movie_by_title_partial_and_fuzzy(movie_db: sqlite3.Connection) -> None:
    """Partial substring and fuzzy typo fallbacks should locate expected movies."""
    partial = get_movie_by_title(movie_db, "dark knight")
    assert [m.title for m in partial] == ["The Dark Knight", "The Dark Knight Rises"]

    fuzzy = get_movie_by_title(movie_db, "Incepton")
    assert len(fuzzy) == 1
    assert fuzzy[0].title == "Inception"

    assert get_movie_by_title(movie_db, "   ") == []


def test_search_movies_filters_and_preserves_all_genres(movie_db: sqlite3.Connection) -> None:
    """Multi-filter search should return matching movies with all their genres."""
    action_movies = search_movies(movie_db, genre="action", year_range=(2008, 2012))
    assert [m.title for m in action_movies] == [
        "The Dark Knight",
        "Inception",
        "The Dark Knight Rises",
    ]
    # Filtering by Action must still keep Inception's Science Fiction genre.
    inception = next(m for m in action_movies if m.title == "Inception")
    assert set(inception.genres) == {"Action", "Science Fiction"}

    dicaprio_nolan = search_movies(
        movie_db, director="nolan", actor="dicaprio", min_rating=8.0
    )
    assert [m.title for m in dicaprio_nolan] == ["Inception"]

    year_only = search_movies(movie_db, year=2014)
    assert [m.title for m in year_only] == ["Interstellar", "The Grand Budapest Hotel"]


def test_search_movies_treats_sql_characters_safely(movie_db: sqlite3.Connection) -> None:
    """SQL injection strings and LIKE wildcards must be treated strictly as literals."""
    assert search_movies(movie_db, director="'; DROP TABLE movies; --") == []
    assert search_movies(movie_db, actor="%") == []


def test_top_rated_respects_vote_count_threshold(movie_db: sqlite3.Connection) -> None:
    """Obscure movies below min_vote_count must not dominate top-rated results."""
    top = top_rated(movie_db, genre="Action", limit=3, min_vote_count=100)
    titles = [m.title for m in top]
    assert "Obscure Indie Masterpiece" not in titles
    assert titles == ["The Dark Knight", "Inception", "The Dark Knight Rises"]

    top_2014 = top_rated(movie_db, year=2014, limit=5, min_vote_count=100)
    assert [m.title for m in top_2014] == ["Interstellar", "The Grand Budapest Hotel"]


def test_get_similar_movies_by_title_and_id(movie_db: sqlite3.Connection) -> None:
    """Similar movies should exclude the source and rank by shared genres + rating."""
    similar = get_similar_movies(movie_db, "The Dark Knight", limit=3, min_vote_count=100)
    titles = [m.title for m in similar]
    assert "The Dark Knight" not in titles
    # The Dark Knight shares Action+Crime (2 genres) with The Dark Knight Rises.
    assert titles[0] == "The Dark Knight Rises"

    by_id = get_similar_movies(movie_db, 27205, limit=2, min_vote_count=100)
    assert len(by_id) == 2
    assert get_similar_movies(movie_db, "Nonexistent Movie") == []
