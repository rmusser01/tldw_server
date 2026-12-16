"""The RLS auto-ensure targets the content backend, never AuthNZ's users DB (TASK-13950.21, row 4)."""

import configparser

import pytest

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.services import startup_infra_services as infra

pytestmark = pytest.mark.integration


@pytest.fixture
def content_backend_env(monkeypatch, pg_temp_db):
    """Point the content backend at the scratch database and put a SQLite users DB in config.txt."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    for name, key in (
        ("HOST", "host"),
        ("PORT", "port"),
        ("DATABASE", "database"),
        ("USER", "user"),
        ("PASSWORD", "password"),
    ):
        monkeypatch.setenv(f"TLDW_PG_{name}", str(pg_temp_db[key]))
    monkeypatch.setenv("TLDW_DB_BACKEND", "postgresql")
    parser = configparser.ConfigParser(interpolation=None)
    parser.add_section("AuthNZ")
    parser.set("AuthNZ", "database_url", "sqlite:///./Databases/users.db")
    monkeypatch.setattr(config, "load_comprehensive_config", lambda: parser)

    from tldw_Server_API.app.core.DB_Management import content_backend
    from tldw_Server_API.app.core.DB_Management.media_db.runtime import defaults

    # Exercise real content selection with the fixture's temporary database.
    # Keep its pool isolated from the rest of the test process.
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.delenv("POSTGRES_TEST_DSN", raising=False)
    for field in ("HOST", "PORT", "DATABASE", "USER", "PASSWORD", "DSN"):
        monkeypatch.delenv(f"TLDW_CONTENT_PG_{field}", raising=False)
    monkeypatch.setattr(content_backend, "_cached_backend", None)
    monkeypatch.setattr(content_backend, "_cached_backend_signature", None)
    monkeypatch.setattr(defaults, "single_user_config", parser)
    monkeypatch.setattr(defaults, "postgres_content_mode", True)
    monkeypatch.setattr(defaults, "content_db_backend", None)
    try:
        yield
    finally:
        content_backend.clear_cached_backend()


@pytest.mark.asyncio
async def test_rls_ensure_target_ignores_authnz_database_url(monkeypatch, pg_temp_db, content_backend_env):
    monkeypatch.setattr(infra, "_postgres_content_mode_active", lambda: True)

    seen: list = []
    await infra._maybe_ensure_pg_rls(lambda backend: seen.append(backend.config))

    assert seen[0].backend_type == BackendType.POSTGRESQL
    assert seen[0].pg_database == pg_temp_db["database"]


@pytest.mark.asyncio
async def test_split_auth_url_prepares_the_shared_content_pool(monkeypatch, content_backend_env):
    """An explicit AuthNZ URL must not divert the installer from the live content backend."""
    from tldw_Server_API.app.core.DB_Management.media_db.runtime import defaults

    monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
    seen = []
    await infra._maybe_ensure_pg_rls(seen.append)
    assert seen == [defaults.get_content_backend_instance()]  # nosec B101 - test pool identity
