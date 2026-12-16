"""Engine / session management. Configure once, use `session_scope()` everywhere."""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from database.models import Base

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_URL = f"sqlite:///{(PROJECT_ROOT / 'data' / 'agentscope.db').as_posix()}"

_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker] = None


def configure(url: Optional[str] = None) -> Engine:
    """(Re)create the engine and tables. Called lazily; tests call it with a temp DB."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()

    url = url or os.getenv("AGENTSCOPE_DB_URL", DEFAULT_DB_URL)
    is_sqlite = url.startswith("sqlite")
    if is_sqlite and ":memory:" not in url:
        Path(url.replace("sqlite:///", "")).parent.mkdir(parents=True, exist_ok=True)

    _engine = create_engine(url, connect_args={"check_same_thread": False} if is_sqlite else {})
    if is_sqlite:
        @event.listens_for(_engine, "connect")
        def _enable_fk(dbapi_conn, _record):  # noqa: ANN001
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(_engine)
    _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


def get_engine() -> Engine:
    if _engine is None:
        configure()
    return _engine  # type: ignore[return-value]


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope: commit on success, rollback on error."""
    if _SessionLocal is None:
        configure()
    session = _SessionLocal()  # type: ignore[misc]
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
