"""Integration tests for configuration reloads of the shared PostgreSQL content backend."""

from configparser import ConfigParser

import pytest

from tldw_Server_API.app.core.DB_Management import content_backend


@pytest.fixture
def content_config(monkeypatch):
    monkeypatch.setattr(content_backend, "_cached_backend", None)
    monkeypatch.setattr(content_backend, "_cached_backend_signature", None)
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.delenv("TLDW_CONTENT_PG_DSN", raising=False)
    monkeypatch.delenv("POSTGRES_TEST_DSN", raising=False)
    config = ConfigParser()
    config["Database"] = {"pg_pool_size": "3", "pg_pool_timeout": "7.5"}
    return config


@pytest.mark.integration
@pytest.mark.postgres
def test_live_checkout_survives_one_connection_pool_reload(
    content_config, monkeypatch, pg_database_config,
):
    monkeypatch.setenv("TLDW_CONTENT_PG_DSN", pg_database_config.postgres_connection_string())
    content_config["Database"].update({"pg_pool_size": "1", "pg_pool_timeout": "0.5"})
    original = content_backend.get_content_backend(content_config)
    old_pool = original.get_pool()
    try:
        with old_pool.connection() as old_checkout:
            content_config.set("Database", "pg_pool_size", "2")
            replacement = content_backend.get_content_backend(content_config)
            assert replacement is not original
            new_pool = replacement.get_pool()
            try:
                with new_pool.connection() as first, new_pool.connection() as second:
                    pids = {
                        conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
                        for conn in (old_checkout, first, second)
                    }
                    assert len(pids) == 3
            finally:
                new_pool.close_all()
    finally:
        old_pool.close_all()
