"""PostgreSQL content mode must not start without tenant isolation policies.

RLS installation used to be gated behind RAG_ENSURE_PG_RLS, which defaults to
off and appears in no compose file, and a failure to apply was a warning the
server started through. On PostgreSQL every account's rows share one table, so
that combination meant a default deployment ran with no database-level
isolation at all.

SQLite is unaffected: per-user database files are the boundary there, and there
is nothing to install.
"""

import pytest

from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import (
    CHACHA_RLS_MEDIA_OPTIONAL_TABLES,
    get_chacha_rls_table_policies,
)
from tldw_Server_API.app.services import startup_infra_services as infra

pytestmark = pytest.mark.unit


def _required_chacha_rls_tables() -> set[str]:
    return set(get_chacha_rls_table_policies()) - CHACHA_RLS_MEDIA_OPTIONAL_TABLES


def _full_healthy_rls_rows() -> list[dict[str, object]]:
    return [
        {"relname": name, "relrowsecurity": True, "relforcerowsecurity": True, "policy_count": 1}
        for name in sorted(_required_chacha_rls_tables())
    ]


def _patch_backend(monkeypatch):
    _patch_backend_returning(monkeypatch, object())


def _patch_backend_returning(monkeypatch, backend):
    import tldw_Server_API.app.core.DB_Management.backends.base as base
    import tldw_Server_API.app.core.DB_Management.backends.factory as factory

    monkeypatch.setattr(base.DatabaseConfig, "from_env", classmethod(lambda cls: object()))
    monkeypatch.setattr(
        factory.DatabaseBackendFactory, "create_backend", staticmethod(lambda cfg: backend)
    )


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

    def __init__(self, rows):
        self._rows = rows

    def execute(self, _sql, connection=None):
        from types import SimpleNamespace

        return SimpleNamespace(rows=self._rows)


def _privilege_error():
    err = RuntimeError("must be owner of table notes")
    err.sqlstate = "42501"
    return err


async def test_non_owner_role_verifies_instead_of_installing(monkeypatch):
    """The hardened deployment this branch asks operators to build.

    Installing RLS needs table ownership, but the app deliberately runs as a
    non-owner so FORCE ROW LEVEL SECURITY binds it. Startup must accept that and
    verify, not abort -- the previous version aborted, contradicting its own
    deploy instructions.
    """
    monkeypatch.setattr(infra, "_postgres_content_mode_active", lambda: True)
    rows = _full_healthy_rls_rows()
    monkeypatch.setattr(infra, "_build_rls_backend", lambda: _Backend(rows), raising=False)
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


@pytest.mark.parametrize(
    "missing",
    [
        "conversations",
        "messages",
        "chacha_keywords",
        "keyword_collections",
        "sync_log",
        "notes",
        "character_cards",
        "decks",
        "flashcards",
        "flashcard_templates",
        "flashcard_keywords",
        "study_packs",
        "suggestion_snapshots",
        "suggestion_generation_links",
    ],
)
def test_non_owner_probe_rejects_missing_required_content_table(missing: str) -> None:
    """Reject non-owner startup when any required content or study table is missing."""
    rows = [row for row in _full_healthy_rls_rows() if row["relname"] != missing]
    with pytest.raises(RuntimeError, match=missing):
        infra._assert_pg_rls_policies_present(_Backend(rows), _privilege_error())


@pytest.mark.parametrize("field,value", [("relrowsecurity", False), ("relforcerowsecurity", False), ("policy_count", 0)])
@pytest.mark.parametrize("target_table", ["messages", "flashcards", "flashcard_keywords", "suggestion_snapshots"])
def test_non_owner_probe_rejects_unprotected_table(
    target_table: str, field: str, value: bool | int
) -> None:
    """Reject any core or study table without forced RLS and a visible isolation policy."""
    rows = _full_healthy_rls_rows()
    next(row for row in rows if row["relname"] == target_table)[field] = value
    with pytest.raises(RuntimeError, match=target_table):
        infra._assert_pg_rls_policies_present(_Backend(rows), _privilege_error())


def test_non_owner_probe_enforces_rls_on_media_optional_table_when_present() -> None:
    """Media-owned tables in build_chacha_rls_sql() must be protected whenever they exist."""
    rows = _full_healthy_rls_rows() + [
        {
            "relname": "claims_verification_counts",
            "relrowsecurity": True,
            "relforcerowsecurity": False,
            "policy_count": 1,
        }
    ]
    with pytest.raises(RuntimeError, match="claims_verification_counts"):
        infra._assert_pg_rls_policies_present(_Backend(rows), _privilege_error())
