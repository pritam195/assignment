"""Unit tests for rule-based and LLM-fallback intent/entity parsing."""

import json
import sqlite3

import pytest

from app.db.connection import get_connection
from app.db.schema import create_schema
from app.models.schemas import ParsedQuery
from app.services.intent_parser import load_genre_vocabulary, parse_query


class _StubLLM:
    """Deterministic stub implementing SupportsTextGeneration for fallback tests."""

    def __init__(self, response: str, should_raise: bool = False) -> None:
        self.response = response
        self.should_raise = should_raise
        self.called = False

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.called = True
        if self.should_raise:
            raise RuntimeError("LLM connection error")
        return self.response


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "recommend action movies from 2020",
            {"intent": "recommend_movies", "genres": ["Action"], "year": 2020},
        ),
        (
            "I'd like sci-fi movies from the 90s",
            {
                "intent": "recommend_movies",
                "genres": ["Science Fiction"],
                "year_range": (1990, 1999),
            },
        ),
        (
            "suggest some rom-com films between 2010 and 2015",
            {
                "intent": "recommend_movies",
                "genres": ["Romance", "Comedy"],
                "year_range": (2010, 2015),
            },
        ),
        (
            "horror movies rated above 7.5",
            {"intent": "recommend_movies", "genres": ["Horror"], "min_rating": 7.5},
        ),
        (
            "tell me about Inception",
            {"intent": "movie_details", "title": "Inception"},
        ),
        (
            "what is The Dark Knight about?",
            {"intent": "movie_details", "title": "The Dark Knight"},
        ),
        (
            "who directed Interstellar?",
            {"intent": "movie_details", "title": "Interstellar"},
        ),
        (
            "when was the movie Avatar released?",
            {"intent": "movie_details", "title": "Avatar"},
        ),
        (
            "avengers information",
            {"intent": "movie_details", "title": "avengers"},
        ),
        (
            "spiderman movie",
            {"intent": "movie_details", "title": "spiderman"},
        ),
        (
            "movies directed by Christopher Nolan",
            {"intent": "search_by_director", "director": "Christopher Nolan"},
        ),
        (
            "action films by Nolan from 2010",
            {
                "intent": "search_by_director",
                "director": "Nolan",
                "genres": ["Action"],
                "year": 2010,
            },
        ),
        (
            "movies starring Leonardo DiCaprio",
            {"intent": "search_by_actor", "actor": "Leonardo DiCaprio"},
        ),
        (
            "movies with Tom Hanks from the 90s rated above 7",
            {
                "intent": "search_by_actor",
                "actor": "Tom Hanks",
                "year_range": (1990, 1999),
                "min_rating": 7.0,
            },
        ),
        (
            "top rated drama movies",
            {"intent": "top_rated", "genres": ["Drama"]},
        ),
        (
            "what is the best sci-fi movie from 2014?",
            {
                "intent": "top_rated",
                "genres": ["Science Fiction"],
                "year": 2014,
            },
        ),
        (
            "highest-rated movies from 2019",
            {"intent": "top_rated", "year": 2019},
        ),
        (
            "movies similar to Inception",
            {"intent": "similar_movies", "title": "Inception"},
        ),
        (
            "recommend something like The Matrix",
            {"intent": "similar_movies", "title": "The Matrix"},
        ),
        (
            "movies about dreams inside dreams",
            {"intent": "semantic_search", "semantic_query": "dreams inside dreams"},
        ),
        (
            "recommend sci-fi movies about space travel",
            {
                "intent": "recommend_movies",
                "genres": ["Science Fiction"],
                "semantic_query": "space travel",
            },
        ),
        (
            "hello there, what is the weather today?",
            {"intent": "unknown"},
        ),
    ],
)
def test_rule_based_intent_parsing(query: str, expected: dict[str, object]) -> None:
    """Rule-based parser should accurately map 18 diverse queries into ParsedQuery."""
    result = parse_query(query)
    assert isinstance(result, ParsedQuery)
    assert result.used_llm_fallback is False
    for key, value in expected.items():
        assert getattr(result, key) == value


def test_load_genre_vocabulary_from_sqlite() -> None:
    """Genre vocabulary should load dynamically from the SQLite genres table."""
    conn = get_connection(":memory:")
    try:
        create_schema(conn)
        conn.executemany(
            "INSERT INTO genres (id, name) VALUES (?, ?);",
            [(1, "Cyberpunk"), (2, "Action")],
        )
        conn.commit()

        vocab = load_genre_vocabulary(conn)
        assert vocab == ["Action", "Cyberpunk"]

        parsed = parse_query("recommend cyberpunk movies", conn=conn)
        assert parsed.intent == "recommend_movies"
        assert parsed.genres == ["Cyberpunk"]
    finally:
        conn.close()


def test_bare_movie_title_and_typo_lookup_against_sqlite() -> None:
    """Bare titles (including minor typos) should resolve to movie_details via DB titles."""
    conn = get_connection(":memory:")
    try:
        create_schema(conn)
        conn.execute(
            "INSERT INTO movies (id, title, year) VALUES (157336, 'Interstellar', 2014);"
        )
        conn.commit()

        exact = parse_query("interstellar", conn=conn)
        assert exact.intent == "movie_details"
        assert exact.title == "Interstellar"

        typo = parse_query("Intersteller", conn=conn)
        assert typo.intent == "movie_details"
        assert typo.title == "Interstellar"

        greeting = parse_query("hello", conn=conn)
        assert greeting.intent == "unknown"
    finally:
        conn.close()


def test_llm_fallback_runs_only_for_unknown_and_parses_strict_json() -> None:
    """LLM fallback should fire for unknown queries and parse strict JSON output."""
    stub = _StubLLM(
        json.dumps(
            {
                "intent": "recommend_movies",
                "genres": ["Thriller"],
                "year": None,
                "year_range": [2000, 2009],
                "director": None,
                "actor": None,
                "min_rating": 7.5,
            }
        )
    )

    # Known rule-based query must NOT invoke the LLM
    known = parse_query("tell me about Inception", llm_client=stub)
    assert known.intent == "movie_details"
    assert stub.called is False

    # Ambiguous query triggers the LLM fallback
    ambiguous = parse_query("I want a tense mind-bending watch from the 2000s", llm_client=stub)
    # Note: "2000s" is handled by rules, so use a truly rule-unknown query:
    stub.called = False
    truly_unknown = parse_query("surprise me with something intense tonight", llm_client=stub)
    assert stub.called is True
    assert truly_unknown.intent == "recommend_movies"
    assert truly_unknown.genres == ["Thriller"]
    assert truly_unknown.year_range == (2000, 2009)
    assert truly_unknown.used_llm_fallback is True
    assert ambiguous.intent == "recommend_movies"


def test_llm_fallback_handles_bad_json_safely() -> None:
    """Malformed JSON or LLM exceptions should degrade safely to intent='unknown'."""
    bad_json_stub = _StubLLM("Here is your JSON: not valid json")
    res1 = parse_query("surprise me tonight", llm_client=bad_json_stub)
    assert res1.intent == "unknown"

    error_stub = _StubLLM("", should_raise=True)
    res2 = parse_query("surprise me tonight", llm_client=error_stub)
    assert res2.intent == "unknown"
