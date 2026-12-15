"""SQLite connection management using Python's standard library `sqlite3`.

Design note:
    We use `sqlite3` directly rather than an ORM like SQLAlchemy because:
    1. Our schema has only 4 small tables and read-heavy dynamic filter queries.
    2. Parameterized raw SQL gives complete visibility into JOINs, indexes, and
       query plans with zero ORM overhead.
    3. All database access is isolated behind `app/db/` and `app/services/`, so
       migrating to SQLAlchemy + PostgreSQL later requires changing only those layers.
"""

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

from app.config import get_settings


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a configured SQLite connection.

    Args:
        db_path: Path to the SQLite database file, or `":memory:"` for an
            in-memory database. Defaults to `settings.database_path`.
    """
    resolved_path = str(db_path) if db_path is not None else get_settings().database_path

    if resolved_path != ":memory:":
        Path(resolved_path).parent.mkdir(parents=True, exist_ok=True)

    # `check_same_thread=False` allows FastAPI's worker threads to use connections
    # opened per-request safely without thread-affinity errors.
    conn = sqlite3.connect(resolved_path, check_same_thread=False)

    # Return rows with dict-like column access (e.g., row["title"]).
    conn.row_factory = sqlite3.Row

    # SQLite disables foreign-key checks per connection by default; enable them explicitly.
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success, rolls back on error, and closes."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
