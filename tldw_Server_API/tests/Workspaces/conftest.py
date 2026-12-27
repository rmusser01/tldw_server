"""Database fixtures for workspace API and persistence tests."""

from collections.abc import Iterator

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Sandbox.store import clear_store_cache


@pytest.fixture(autouse=True)
def _reset_sandbox_store_cache() -> Iterator[None]:
    """Keep Sandbox get_store() lru_cache isolated across Workspaces tests."""
    clear_store_cache()
    try:
        yield
    finally:
        clear_store_cache()


@pytest.fixture
def postgres_db(pg_database_config: DatabaseConfig) -> Iterator[CharactersRAGDB]:
    """Open a ChaCha content store on a disposable PostgreSQL database."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(":memory:", client_id="user-1", backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()
