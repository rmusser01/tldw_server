"""Integration test for retirement of live PostgreSQL content pools."""

import gc
from configparser import ConfigParser

import pytest

from tldw_Server_API.app.core.DB_Management import content_backend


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
