"""Local conftest for AuthNZ_SQLite tests.

Pull in shared AuthNZ fixtures so this subtree works even if global
plugin registration is skipped by the CI runner.
"""

try:
    from tldw_Server_API.tests._plugins.authnz_fixtures import (
        authnz_schema_ready,       # noqa: F401
        authnz_schema_ready_sync,  # noqa: F401
        real_audit_service,        # noqa: F401
    )
except Exception:
    # If shared plugin import fails, tests that need these fixtures
    # will error explicitly; do not fail collection here.
    _ = None


import pytest

from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import (  # noqa: E402,F401 - autouse fixture
    take_back_stores_in_tmp,
)
from tldw_Server_API.tests.AuthNZ_SQLite._second_connection_guard import (  # noqa: E402,F401 - autouse fixture
    _second_connection_recording,
    second_connection_writes,
)
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import SessionsCtx

_SESSIONS_PASSWORD = "Kq7#vLm2$Zp9wRt"


@pytest.fixture
def admin_startup_db(tmp_path, monkeypatch, fresh_services):
    """Run the full admin router startup against a private, file-backed AuthNZ database."""
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'admin.db'}")
    reset_settings()
    try:
        yield
    finally:
        reset_settings()


@pytest.fixture
async def two_user_client(tmp_path, monkeypatch, fresh_services):
    """A fresh multi-user SQLite app with verified users alice and bob, both holding the ``user`` role."""
    from pathlib import Path

    from fastapi.testclient import TestClient

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
    from tldw_Server_API.app.core.config import settings as app_settings
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

    user_dbs = tmp_path / "user_dbs"
    user_dbs.mkdir()
    prev_base_dir = app_settings.get("USER_DB_BASE_DIR")
    app_settings.USER_DB_BASE_DIR = str(user_dbs)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(user_dbs))
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-jwt-key-please-change-1234567890")
    monkeypatch.setenv("CSRF_ENABLED", "false")
    monkeypatch.setenv("MAX_SESSIONS_PER_USER", "4")
    monkeypatch.delenv("REDIS_URL", raising=False)
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    ids = {}
    for name in ("alice", "bob"):
        ids[name] = await create_authnz_test_user(
            pool,
            username=name,
            email=f"{name}@example.com",
            password_hash=PasswordService().hash_password(_SESSIONS_PASSWORD),
            is_verified=True,
        )
        await AuthnzUsersRepo(pool).assign_role_if_missing(user_id=ids[name], role_name="user")

    from tldw_Server_API.app.main import app

    try:
        with TestClient(app) as client:
            yield SessionsCtx(client, ids["alice"], ids["bob"], _SESSIONS_PASSWORD)
    finally:
        reset_settings()
        if prev_base_dir is not None:
            app_settings.USER_DB_BASE_DIR = prev_base_dir


@pytest.fixture
async def stop_own_audit_services(two_user_client):
    """For a test that writes an audit event itself (a take-back, the console reset), not through the client.

    Such a call creates the audit service on the test's event loop. The app's shutdown runs on the app's loop and
    can stop that service only by asking the test's loop, which is blocked in the client's exit at that moment:
    two 10-second timeouts per test. This runs the same shutdown from the test's loop while the app is still up;
    it stops every cached audit service in the process, the app's own included.

    It is asked for by name and is not part of ``two_user_client``: built into that fixture, other tests'
    teardowns took 3.0 s where the slowest had taken 1.9 s (45 were measured, in a run that had also taken up
    to a second of worker wait out of each; why was not established), a net loss over the directory. List it
    last, so that it does not start the app ahead of the fixtures listed before it.
    """
    from tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps import shutdown_all_audit_services

    yield
    await shutdown_all_audit_services(raise_on_error=False)
