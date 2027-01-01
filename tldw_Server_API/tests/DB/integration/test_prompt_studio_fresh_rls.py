"""Fresh PostgreSQL startup installs policies without a prior Prompt Studio visit."""

import pytest
from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import (
    ensure_chacha_rls,
    ensure_prompt_studio_rls,
)
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase
from tldw_Server_API.app.services.startup_pg_rls import run_pg_rls_auto_ensure

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("fail", [False, True])
def test_startup_serializes_both_installers_and_releases_lock(pg_restricted_backend, fail):
    """A separate session cannot start migrations while another worker installs RLS."""
    from contextlib import nullcontext

    backend = pg_restricted_backend
    lock = "SELECT pg_try_advisory_xact_lock(hashtextextended('tldw.startup.content_rls', 0)) AS acquired"
    calls = []

    def can_enter():
        with backend.connect() as contender:
            return contender.execute(lock).fetchone()["acquired"]

    def install(current):
        assert current is backend
        assert not can_enter()
        calls.append(current)
        if fail and len(calls) == 2:
            raise RuntimeError("synthetic installer failure")
        return True

    with pytest.raises(RuntimeError, match="synthetic installer failure") if fail else nullcontext():
        run_pg_rls_auto_ensure(
            backend, ensure_prompt_studio_rls=install, ensure_chacha_rls=install, logger_obj=logger,
        )
    assert len(calls) == 2
    assert can_enter()


@pytest.mark.parametrize("repair", ["lineage", "uuid"])
def test_repair_locks_projects_before_reading_prompts(pg_restricted_backend, monkeypatch, repair):
    """A concurrent projects-first RLS install must not meet a prompts-first reader."""
    from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories.lineage import backfill_lineage
    from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories.prompts import PromptsRepository

    db = PromptStudioDatabase(":memory:", "lineage-order", backend=pg_restricted_backend)
    observed = []
    execute = db._impl._cursor_exec

    def check_order(conn, query, params=None):
        if query.startswith("SELECT") and "FROM prompt_studio_prompts" in query:
            lock = conn.execute(
                "SELECT 1 FROM pg_locks WHERE pid = pg_backend_pid() AND granted "
                "AND relation = 'prompt_studio_projects'::regclass AND mode = 'AccessShareLock'"
            ).fetchone()
            observed.append(lock is not None)
        return execute(conn, query, params)

    try:
        project = db.create_project("Repair target")
        prompt = db.create_prompt(project["id"], "Keep me", user_prompt="Original text")
        db.close_connection()
        with monkeypatch.context() as patch:
            patch.setattr(db._impl, "_cursor_exec", check_order)
            if repair == "lineage":
                backfill_lineage(db._impl)
            else:
                PromptsRepository(db._impl).repair_generated_uuids()
        assert observed == [True]
        repaired = db.get_prompt(prompt["id"])
        assert (repaired["project_id"], repaired["user_prompt"]) == (project["id"], "Original text")
    finally:
        db.close()


def test_fresh_prompt_studio_bootstrap_preserves_forced_tenant_isolation(pg_restricted_backend):
    """Real startup ordering, idempotence, data preservation and foreign denial."""
    backend = pg_restricted_backend
    assert not backend.table_exists("prompt_studio_projects")  # nosec B101 - pytest fresh-state assertion.
    assert run_pg_rls_auto_ensure(  # nosec B101 - pytest actual startup result.
        backend,
        ensure_prompt_studio_rls=ensure_prompt_studio_rls,
        ensure_chacha_rls=ensure_chacha_rls,
        logger_obj=logger,
    ) == (True, True)
    with backend.transaction() as conn:
        policies = backend.execute(
            "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE oid = 'prompt_studio_projects'::regclass",
            connection=conn,
        ).first
        assert policies == {"relrowsecurity": True, "relforcerowsecurity": True}  # nosec B101 - pytest real RLS flags.
    alice = PromptStudioDatabase(":memory:", "a01-alice", backend=backend)
    bob = PromptStudioDatabase(":memory:", "a01-bob", backend=backend)
    try:
        project = alice.create_project("First owned project")
        alice.close_connection()
        assert bob.get_project(project["id"]) is None  # nosec B101 - pytest foreign-row denial.
        bob.close_connection()
        assert ensure_prompt_studio_rls(backend) is True  # nosec B101 - pytest repeated migration/policy install.
        assert alice.get_project(project["id"])["name"] == "First owned project"  # nosec B101 - pytest owned-data preservation.
    finally:
        alice.close()
        bob.close()
