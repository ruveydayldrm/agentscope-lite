import pytest

from database import connection


@pytest.fixture(autouse=True)
def temp_db(tmp_path):
    """Every test gets its own fresh SQLite file."""
    engine = connection.configure(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    yield engine
    engine.dispose()
