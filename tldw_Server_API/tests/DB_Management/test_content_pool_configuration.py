"""Configuration reloads of the shared PostgreSQL content backend."""

from concurrent.futures import ThreadPoolExecutor
from configparser import ConfigParser
from threading import Barrier
from unittest.mock import MagicMock

import pytest

from tldw_Server_API.app.core.DB_Management import content_backend
from tldw_Server_API.app.core.DB_Management.backends import postgresql_backend as pg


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


@pytest.mark.parametrize("dsn_override", [False, True], ids=["fields", "dsn"])
@pytest.mark.parametrize(("option", "value", "size", "timeout"), [
    ("pg_pool_size", "9", 9, 7.5),
    ("pg_pool_timeout", "12.5", 3, 12.5),
])
def test_pool_reload_reaches_provider_once_for_concurrent_resolvers(
    content_config, monkeypatch, dsn_override, option, value, size, timeout,
):
    if dsn_override:
        monkeypatch.setenv("TLDW_CONTENT_PG_DSN", "postgresql:///content")
    old_delegate = MagicMock()
    create_pool = MagicMock(side_effect=[old_delegate, MagicMock()])
    monkeypatch.setattr(pg.psycopg_pool, "ConnectionPool", create_pool)
    old_backend = content_backend.get_content_backend(content_config)
    old_pool = old_backend.get_pool()
    with old_pool.connection() as checkout:
        content_config.set("Database", option, value)
        start = Barrier(4)

        def resolve():
            start.wait(timeout=5)
            return content_backend.get_content_backend(content_config)

        with ThreadPoolExecutor(max_workers=4) as workers:
            futures = [workers.submit(resolve) for _ in range(4)]
            resolved = [future.result(timeout=5) for future in futures]
        assert all(backend is resolved[0] for backend in resolved)
        assert resolved[0] is not old_backend
        resolved[0].get_pool()
        assert [(call.kwargs["max_size"], call.kwargs["timeout"])
                for call in create_pool.call_args_list] == [(3, 7.5), (size, timeout)]
        old_delegate.close.assert_not_called()
    old_delegate.putconn.assert_called_once_with(checkout)


def test_equivalent_effective_settings_keep_the_pool(content_config, monkeypatch):
    monkeypatch.setenv("TLDW_CONTENT_PG_DSN", "postgresql:///content")
    monkeypatch.setattr(pg.psycopg_pool, "ConnectionPool", MagicMock())
    content_config["Database"].update({"pg_pool_size": "0", "pg_pool_timeout": "0"})
    original = content_backend.get_content_backend(content_config)

    # The provider defaults zero to 10 connections and a 30 second wait.
    # The DSN overrides individual connection fields and psycopg has no overflow.
    content_config["Database"].update({
        "pg_pool_size": "010", "pg_pool_timeout": "30.00", "pg_max_overflow": "99",
    })
    monkeypatch.setenv("TLDW_CONTENT_PG_HOST", "unused.example")
    monkeypatch.setenv("TLDW_CONTENT_PG_PASSWORD", "unused")
    assert content_backend.get_content_backend(content_config) is original

    monkeypatch.setenv("TLDW_CONTENT_PG_DSN", "postgresql:///other")
    assert content_backend.get_content_backend(content_config) is not original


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
