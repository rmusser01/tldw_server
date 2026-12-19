"""PostgreSQL content mode must not start without tenant isolation policies.

RLS installation used to be gated behind RAG_ENSURE_PG_RLS, which defaults to
off and appears in no compose file, and a failure to apply was a warning the
server started through. On PostgreSQL every account's rows share one table, so
that combination meant a default deployment ran with no database-level
isolation at all.

SQLite is unaffected: per-user database files are the boundary there, and there
is nothing to install.
"""

import asyncio
import threading

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.services import startup_infra_services as infra

pytestmark = pytest.mark.unit


def _patch_backend(monkeypatch):
    _patch_backend_returning(monkeypatch, _Backend([]))


def _patch_backend_returning(monkeypatch, backend):
    import tldw_Server_API.app.core.DB_Management.backends.base as base
    import tldw_Server_API.app.core.DB_Management.backends.factory as factory
    from tldw_Server_API.app.core.DB_Management.media_db.runtime import defaults

    monkeypatch.setattr(defaults, "get_content_backend_instance", lambda: backend)
    monkeypatch.setattr(base.DatabaseConfig, "from_env", classmethod(lambda cls: object()))
    monkeypatch.setattr(factory.DatabaseBackendFactory, "create_backend", staticmethod(lambda cfg: backend))


@pytest.mark.parametrize("cancel", [False, True], ids=["complete", "cancel"])
async def test_policy_install_allows_background_progress_and_stays_owned(
    monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    """A slow policy install must leave the loop free without outliving startup."""
    monkeypatch.setattr(infra, "_postgres_content_mode_active", lambda: True)
    _patch_backend(monkeypatch)
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()

    def install(_backend: object) -> None:
        loop.call_soon_threadsafe(entered.set)
        # Fail promptly if the installer regresses to blocking its own caller.
        if threading.get_ident() != loop_thread:
            assert release.wait(timeout=5)  # nosec B101
        finished.set()

    startup = asyncio.create_task(infra._maybe_ensure_pg_rls(install))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert not finished.is_set()  # nosec B101
        if cancel:
            startup.cancel()
            await asyncio.sleep(0)
        assert not startup.done()  # nosec B101
    finally:
        release.set()
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await startup
    else:
        await startup
    assert finished.is_set()  # nosec B101


async def test_required_setup_never_falls_back_to_authnz(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing mandatory content storage must abort startup before policy installation."""
    monkeypatch.setattr(infra, "_postgres_content_mode_active", lambda: True)
    _patch_backend_returning(monkeypatch, None)
    with pytest.raises(RuntimeError, match="configured content backend"):
        await infra._maybe_ensure_pg_rls(lambda _: pytest.fail("unexpected installation"))


async def test_postgres_mode_aborts_startup_when_policies_cannot_be_applied(monkeypatch):
    """The regression: this used to log a warning and serve anyway."""
    monkeypatch.setattr(infra, "_postgres_content_mode_active", lambda: True)
    _patch_backend(monkeypatch)

    def _boom(_backend):
        raise RuntimeError("policy install exploded")

    with pytest.raises(RuntimeError, match="Refusing to start"):
        await infra._maybe_ensure_pg_rls(_boom)


class _Backend:
    """Backend stub answering the policy-presence probe."""

    backend_type = BackendType.POSTGRESQL

    def __init__(self, rows):
        self._rows = rows

    def execute(self, _sql, connection=None):
        from types import SimpleNamespace

        return SimpleNamespace(rows=self._rows)


def _privilege_error():
    err = RuntimeError("must be owner of table notes")
    err.sqlstate = "42501"
    return err


async def test_missing_content_backend_refuses_startup(monkeypatch):
    """A failed backend load must not redirect installation to the auth database."""
    monkeypatch.setattr(infra, "_postgres_content_mode_active", lambda: True)
    _patch_backend_returning(monkeypatch, None)
    with pytest.raises(RuntimeError, match="Refusing to start"):
        await infra._maybe_ensure_pg_rls(lambda backend: pytest.fail("unexpected installer"))


async def test_non_owner_role_verifies_instead_of_installing(monkeypatch):
    """The hardened deployment this branch asks operators to build.

    Installing RLS needs table ownership, but the app deliberately runs as a
    non-owner so FORCE ROW LEVEL SECURITY binds it. Startup must accept that and
    verify, not abort -- the previous version aborted, contradicting its own
    deploy instructions.
    """
    monkeypatch.setattr(infra, "_postgres_content_mode_active", lambda: True)
    rows = [
        {"relname": name, "relrowsecurity": True, "relforcerowsecurity": True, "policy_count": 1}
        for name in ("notes", "character_cards", "conversations", "messages", "chacha_keywords", "keyword_collections", "sync_log")
    ]
    _patch_backend_returning(monkeypatch, _Backend(rows))

    def _denied(_backend):
        raise _privilege_error()

    await infra._maybe_ensure_pg_rls(_denied)  # must not raise


async def test_non_owner_role_still_aborts_when_policies_are_absent(monkeypatch):
    """Verification is a real check, not a rubber stamp."""
    monkeypatch.setattr(infra, "_postgres_content_mode_active", lambda: True)
    rows = [
        {"relname": "notes", "relrowsecurity": False, "relforcerowsecurity": False, "policy_count": 0},
    ]
    _patch_backend_returning(monkeypatch, _Backend(rows))

    def _denied(_backend):
        raise _privilege_error()

    with pytest.raises(RuntimeError, match="row-level security is missing"):
        await infra._maybe_ensure_pg_rls(_denied)


async def test_unknown_backend_mode_aborts_rather_than_assuming_sqlite(monkeypatch):
    """An undetectable backend must not be treated as the safe one."""
    import tldw_Server_API.app.core.DB_Management.media_db.runtime.defaults as defaults

    def _boom():
        raise RuntimeError("config unreadable")

    monkeypatch.setattr(defaults, "build_media_runtime_config", _boom)

    with pytest.raises(RuntimeError, match="unverified backend"):
        infra._postgres_content_mode_active()


async def test_postgres_mode_applies_policies_without_any_env_flag(monkeypatch):
    """No RAG_ENSURE_PG_RLS set, and the policies still get installed."""
    monkeypatch.delenv("RAG_ENSURE_PG_RLS", raising=False)
    monkeypatch.setattr(infra, "_postgres_content_mode_active", lambda: True)
    _patch_backend(monkeypatch)

    applied = []
    await infra._maybe_ensure_pg_rls(lambda backend: applied.append(backend))

    assert len(applied) == 1


async def test_sqlite_mode_skips_without_touching_the_backend(monkeypatch):
    monkeypatch.delenv("RAG_ENSURE_PG_RLS", raising=False)
    monkeypatch.setattr(infra, "_postgres_content_mode_active", lambda: False)

    called = []
    await infra._maybe_ensure_pg_rls(lambda backend: called.append(backend))

    assert called == []


async def test_sqlite_mode_with_the_flag_on_still_only_warns(monkeypatch):
    """Opt-in installs on SQLite stay best-effort; there is no tenant risk."""
    monkeypatch.setenv("RAG_ENSURE_PG_RLS", "true")
    monkeypatch.setattr(infra, "_postgres_content_mode_active", lambda: False)
    _patch_backend(monkeypatch)

    def _boom(_backend):
        raise RuntimeError("policy install exploded")

    await infra._maybe_ensure_pg_rls(_boom)  # must not raise


@pytest.mark.parametrize("missing", ["conversations", "messages", "chacha_keywords", "keyword_collections", "sync_log", "notes", "character_cards"])
def test_non_owner_probe_rejects_missing_required_content_table(missing: str) -> None:
    """Reject non-owner startup when a required content table is missing."""
    names = {"conversations", "messages", "chacha_keywords", "keyword_collections", "sync_log", "notes", "character_cards"}
    rows = [{"relname": name, "relrowsecurity": True, "relforcerowsecurity": True, "policy_count": 1} for name in names - {missing}]
    with pytest.raises(RuntimeError, match=missing):
        infra._assert_pg_rls_policies_present(_Backend(rows), _privilege_error())


@pytest.mark.parametrize("field,value", [("relrowsecurity", False), ("relforcerowsecurity", False), ("policy_count", 0)])
def test_non_owner_probe_rejects_unprotected_chat_table(
    field: str, value: bool | int
) -> None:
    """Reject a chat table without forced RLS and a visible isolation policy."""
    names = {"conversations", "messages", "chacha_keywords", "keyword_collections", "sync_log", "notes", "character_cards"}
    rows = [{"relname": name, "relrowsecurity": True, "relforcerowsecurity": True, "policy_count": 1} for name in names]
    next(row for row in rows if row["relname"] == "messages")[field] = value
    with pytest.raises(RuntimeError, match="messages"):
        infra._assert_pg_rls_policies_present(_Backend(rows), _privilege_error())
