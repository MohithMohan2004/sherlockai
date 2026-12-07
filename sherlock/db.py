"""Database engine/session handling (SQLAlchemy 2.x, SQLite by default)."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from sherlock.config import get_settings


class Base(DeclarativeBase):
    pass


_engine: Engine | None = None
_SessionLocal: sessionmaker | None = None


def _make_engine(url: str) -> Engine:
    kwargs = {}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
    eng = create_engine(url, **kwargs)
    if url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _pragmas(dbapi_conn, _):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA busy_timeout=30000")
            cur.close()
    return eng


def get_engine() -> Engine:
    global _engine, _SessionLocal
    if _engine is None:
        _engine = _make_engine(get_settings().db_url)
        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


def reset_engine() -> None:
    """Drop the cached engine (tests / CLI switching data dirs)."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine, _SessionLocal = None, None


def init_db() -> None:
    from sherlock import models  # noqa: F401  (registers tables)
    eng = get_engine()
    Base.metadata.create_all(eng)
    _add_missing_columns(eng)
    if eng.url.get_backend_name() == "sqlite":
        with eng.begin() as conn:
            conn.execute(text(
                "CREATE VIRTUAL TABLE IF NOT EXISTS segment_fts USING fts5("
                "text, segment_id UNINDEXED, case_id UNINDEXED, tokenize='porter unicode61')"))


# Columns added after the first release. create_all() does not alter existing tables,
# so databases created earlier get them here: (table, column, SQL type and default).
_ADDED_COLUMNS = (
    ("jobs", "worker_id", "VARCHAR(64) NOT NULL DEFAULT ''"),
    ("jobs", "heartbeat_at", "DATETIME"),
    ("jobs", "attempts", "INTEGER NOT NULL DEFAULT 0"),
    ("agent_runs", "done_units", "INTEGER NOT NULL DEFAULT 0"),
    ("agent_runs", "total_units", "INTEGER NOT NULL DEFAULT 0"),
    ("agent_runs", "detail", "VARCHAR(300) NOT NULL DEFAULT ''"),
    ("agent_runs", "updated_at", "DATETIME"),
)


def _add_missing_columns(eng: Engine) -> None:
    insp = inspect(eng)
    with eng.begin() as conn:
        for table, column, ddl in _ADDED_COLUMNS:
            if column not in {c["name"] for c in insp.get_columns(table)}:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))


def new_session() -> Session:
    get_engine()
    assert _SessionLocal is not None
    return _SessionLocal()


@contextmanager
def session_scope() -> Iterator[Session]:
    s = new_session()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()
