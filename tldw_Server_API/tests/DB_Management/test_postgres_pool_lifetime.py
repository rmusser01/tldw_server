"""Integration tests for retirement and exhaustion of live PostgreSQL content pools."""

import gc
from configparser import ConfigParser
from dataclasses import replace

import pytest
from loguru import logger

from tldw_Server_API.app.core.Claims_Extraction.ingestion_claims import store_claims
from tldw_Server_API.app.core.DB_Management import content_backend
from tldw_Server_API.app.core.DB_Management.backends.base import ConnectionUnavailableError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError as MediaDatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase


@pytest.fixture
def content_config(monkeypatch):
    """Exercise cache rotation independently of the deployment's content config."""
    monkeypatch.setattr(content_backend, "_cached_backend", None)
    monkeypatch.setattr(content_backend, "_cached_backend_signature", None)
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.delenv("TLDW_CONTENT_PG_DSN", raising=False)
    monkeypatch.delenv("POSTGRES_TEST_DSN", raising=False)
    config = ConfigParser()
    config.add_section("Database")
    return config


@pytest.mark.integration
@pytest.mark.postgres
def test_retired_pool_preserves_checkout_then_closes_its_socket(
    pg_database_config, content_config, monkeypatch,
):
    monkeypatch.setenv("TLDW_CONTENT_PG_DSN", pg_database_config.postgres_connection_string())
    backend = content_backend.get_content_backend(content_config)
    pool = backend.get_pool()
    with pool.connection() as connection:
        content_backend.clear_cached_backend()
        del backend
        gc.collect()
        assert connection.execute("SELECT 1 AS n").fetchone()["n"] == 1
    del pool
    gc.collect()
    assert connection.closed


@pytest.fixture
def single_connection_backend(pg_database_config):
    backend = DatabaseBackendFactory.create_backend(replace(pg_database_config, pool_size=1, pool_timeout=2.0))
    try:
        yield backend
    finally:
        backend.get_pool().close_all()


@pytest.mark.integration
@pytest.mark.postgres
def test_opening_chacha_on_an_exhausted_pool_raises_its_own_error(single_connection_backend, tmp_path):
    with single_connection_backend.get_pool().connection(timeout=30):
        with pytest.raises(ConnectionUnavailableError, match="^PostgreSQL checkout unavailable$"):
            single_connection_backend.execute("SELECT 1")
        with pytest.raises(CharactersRAGDBError) as raised:
            CharactersRAGDB(tmp_path / "chacha.db", client_id="1", backend=single_connection_backend)

    assert "couldn't get a connection" not in str(raised.value)


@pytest.mark.integration
@pytest.mark.postgres
def test_media_calls_on_an_exhausted_pool_say_no_connection_was_available(single_connection_backend, tmp_path):
    """Claims storage goes on without claims in an outage; other Media DB failures still raise."""
    db = MediaDatabase(str(tmp_path / "media.db"), client_id="1", backend=single_connection_backend)
    db.release_context_connection()
    fatal = []
    sink = logger.add(lambda message: fatal.append(message.record["message"]), level="CRITICAL")

    with single_connection_backend.get_pool().connection():
        for call in (
            lambda: db.execute_query("SELECT 1"),
            lambda: db.execute_query("SELECT 1", log_errors=False),
            lambda: db.execute_many("DELETE FROM Claims WHERE id = ?", [(1,)]),
            db.rebuild_claims_fts,
            db.initialize_db,
            lambda: MediaDatabase(str(tmp_path / "other.db"), client_id="1", backend=single_connection_backend),
        ):
            with pytest.raises(MediaDatabaseError) as raised:
                call()
            assert isinstance(raised.value, ConnectionUnavailableError), str(raised.value)
        claims = [{"chunk_index": 0, "claim_text": "A."}]
        assert store_claims(db, media_id=1, chunk_texts_by_index={0: "A."}, claims=claims) == 0
    logger.remove(sink)
    assert fatal == []  # a brief outage is not a broken database

    with pytest.raises(MediaDatabaseError) as raised:
        db.execute_query("SELECT missing_column FROM Media")
    assert not isinstance(raised.value, ConnectionUnavailableError)
