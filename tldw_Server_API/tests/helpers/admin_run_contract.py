"""Shared admin run contracts against real AuthNZ storage and Jobs deliveries."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import dollar
from tldw_Server_API.app.core.AuthNZ.repos.maintenance_rotation_runs_repo import (
    AuthnzMaintenanceRotationRunsRepo,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables
from tldw_Server_API.app.core.Provider_Credentials.repos.byok_validation_runs_repo import (
    AuthnzByokValidationRunsRepo,
)
from tldw_Server_API.app.services.admin_byok_validation_jobs_worker import handle_byok_validation_job
from tldw_Server_API.app.services.admin_maintenance_rotation_jobs_worker import (
    handle_maintenance_rotation_job,
)


async def rotation(repo, domain: str | None = "jobs") -> dict[str, Any]:
    """Seed an independent dry run with no real key material."""
    return await repo.create_run(
        mode="dry_run",
        domain=domain,
        queue=None,
        job_type=None,
        fields_json='["payload"]',
        limit=20,
        requested_by_user_id=None,
        requested_by_label=None,
        confirmation_recorded=False,
        scope_summary="test",
        key_source="env:jobs_crypto_rotate",
    )


async def check_history(pool) -> None:
    """Match whole domains, even when a stored value is a LIKE pattern or contains commas."""
    repo = AuthnzMaintenanceRotationRunsRepo(pool)
    await repo.ensure_schema()
    domains = ["a_b", "a%b", "AxB", "axb", "a,b", "a", "b", "axB", None, "axb"]
    for domain in domains:
        await rotation(repo, domain)
    assert await repo.list_runs(limit=10, offset=0, allowed_domains=[]) == ([], 0)
    unrestricted, count = await repo.list_runs(limit=20, offset=0)
    assert len(unrestricted) == count == len(domains)
    for allow in [["axb"], ["a", "b"], ["a_b", "a%b"], ["a,b"], ["AxB", "AxB"]]:
        expected = [r["id"] for r in unrestricted if r["domain"] in allow]
        for offset in range(len(expected) + 1):
            rows, total = await repo.list_runs(limit=1, offset=offset, allowed_domains=allow)
            assert (total, [r["id"] for r in rows]) == (len(expected), expected[offset : offset + 1])

    await check_selective_history(pool, repo)


async def check_selective_history(pool, repo) -> None:
    """A selective allowlist uses the domain index even with substantial unrelated history."""
    insert = """
        INSERT INTO maintenance_rotation_runs
            (id, domain, mode, status, fields_json, scope_summary, key_source, created_at)
        VALUES (?, ?, 'dry_run', 'complete', '[]', 'other', 'test', CURRENT_TIMESTAMP)
    """
    index = "idx_maintenance_rotation_runs_domain_created"
    noise = [(f"other-{i}", f"unrelated-{i % 500}") for i in range(5000)]
    if pool.pool is None:
        with sqlite3.connect(pool.db_path) as db:
            db.executemany(insert, noise)
            db.execute("ANALYZE maintenance_rotation_runs")
            plan = db.execute(
                "EXPLAIN QUERY PLAN SELECT COUNT(*) FROM maintenance_rotation_runs "
                "WHERE domain IN (SELECT value FROM json_each(?))",
                ('["axb"]',),
            ).fetchall()
    else:
        async with pool.pool.acquire() as conn:
            await conn.executemany(dollar(insert), noise)
            await conn.execute("ANALYZE maintenance_rotation_runs")
        # EXPLAIN is a diagnostic operation on the isolated fixture, outside the application SQL API.
        diagnostic = await asyncpg.connect(pool.settings.DATABASE_URL)
        try:
            plan = await diagnostic.fetch(
                "EXPLAIN SELECT COUNT(*) FROM maintenance_rotation_runs WHERE domain = ANY($1::text[])",
                ["axb"],
            )
        finally:
            await diagnostic.close()
    assert index in str(plan)
    page, total = await repo.list_runs(allowed_domains=["axb"], limit=1, offset=1)
    assert (total, [r["domain"] for r in page]) == (2, ["axb"])


async def seed_run(pool, kind: str):
    """Create a queued run and its repository."""
    if kind == "rotation":
        repo = AuthnzMaintenanceRotationRunsRepo(pool)
        await repo.ensure_schema()
        return repo, await rotation(repo)
    repo = AuthnzByokValidationRunsRepo(pool)
    await repo.ensure_schema()
    return repo, await repo.create_run(
        org_id=None,
        provider=None,
        requested_by_user_id=None,
        requested_by_label=None,
        scope_summary="test",
    )


async def invoke(repo, job, kind: str, operations: list, **options):
    """Count side effects without contacting a provider or rotating actual keys."""

    def rotate(**kwargs):
        operations.append("rotation")
        return 17

    async def load(_run):
        return [{"provider": "openai", "api_key": "test", "credential_fields": None}]

    async def validate(**kwargs):
        operations.append("validation")
        return "ok"

    if kind == "rotation":
        return await handle_maintenance_rotation_job(
            job,
            repo=repo,
            rotate_encryption_keys_fn=rotate,
            **options,
        )
    return await handle_byok_validation_job(
        job,
        repo=repo,
        candidate_loader=load,
        test_provider_credentials_fn=validate,
        **options,
    )


async def check_replay(pool, kind: str, monkeypatch) -> None:
    """A successful run persisted before Jobs acknowledgment must be replayable."""
    monkeypatch.setenv("JOBS_CRYPTO_ROTATE_OLD_KEY", "test-old")
    monkeypatch.setenv("JOBS_CRYPTO_ROTATE_NEW_KEY", "test-new")
    repo, run = await seed_run(pool, kind)
    job = {"id": 41, "payload": {"run_id": run["id"]}}
    operations = []
    first = await invoke(repo, job, kind, operations)
    stored = await repo.get_run(run["id"])
    second = await invoke(repo, job, kind, operations)
    assert operations == [kind]
    assert first == second
    assert await repo.get_run(run["id"]) == stored
    assert first["affected_count" if kind == "rotation" else "valid_count"] == (17 if kind == "rotation" else 1)


async def check_attempts(pool, kind: str, tmp_path: Path, monkeypatch) -> None:
    """Only the owner of a new delivery can take over. Old failures and successes lose."""
    monkeypatch.setenv("JOBS_CRYPTO_ROTATE_OLD_KEY", "test-old")
    monkeypatch.setenv("JOBS_CRYPTO_ROTATE_NEW_KEY", "test-new")
    repo, run = await seed_run(pool, kind)
    run_id = run["id"]
    path = tmp_path / "deliveries.db"
    ensure_jobs_tables(path)
    jm = JobManager(path, backend="sqlite")
    jm.create_job(
        domain="maintenance",
        queue="default",
        job_type=kind,
        payload={"run_id": run_id},
        owner_user_id="1",
    )

    def acquire(worker):
        job = jm.acquire_next_job(domain="maintenance", queue="default", lease_seconds=120, worker_id=worker)
        assert job is not None
        return job

    first = acquire("old")
    from tldw_Server_API.app.services.admin_run_attempt import claim_run

    async def claim(job):
        return await claim_run(repo, run_id, job, jm)

    results = await asyncio.gather(claim(first), claim(first), return_exceptions=True)
    assert sum(isinstance(r, RuntimeError) for r in results) == 1
    old = next(r for r in results if not isinstance(r, BaseException))
    assert not await repo.mark_failed(run_id, error_message="enqueue_failed")
    assert jm.release_job(first["id"], worker_id="old", lease_id=first["lease_id"], enforce=True)
    second = acquire("new")
    assert second["retry_count"] == first["retry_count"]
    current = await claim(second)
    with pytest.raises(RuntimeError):
        await claim(first)
    assert not await repo.mark_failed(run_id, error_message="late", **old)
    counts = (
        {"affected_count": 999}
        if kind == "rotation"
        else {"keys_checked": 999, "valid_count": 999, "invalid_count": 0, "error_count": 0}
    )
    assert not await repo.mark_complete(run_id, **counts, **old)
    assert await repo.mark_failed(run_id, error_message="recoverable", **current)
    with pytest.raises(RuntimeError):
        await claim(second)
    assert jm.release_job(second["id"], worker_id="new", lease_id=second["lease_id"], enforce=True)
    third = acquire("retry")
    operations = []
    first_result = await invoke(repo, third, kind, operations, job_manager=jm)
    assert not await repo.mark_failed(run_id, error_message="late", **current)
    assert jm.release_job(third["id"], worker_id="retry", lease_id=third["lease_id"], enforce=True)
    replay = await invoke(repo, acquire("replay"), kind, operations, job_manager=jm)
    assert replay == first_result
    assert operations == [kind]
    stored = await repo.get_run(run_id)
    assert stored["status"] == "complete"
    assert stored["error_message"] is None
    assert stored["affected_count" if kind == "rotation" else "keys_checked"] == (17 if kind == "rotation" else 1)


async def check_upgrade(pool) -> None:
    """An older queued run stays visible and claimable after schema ensure."""
    for kind, drop in (
        ("rotation", "ALTER TABLE maintenance_rotation_runs DROP COLUMN attempt_key"),
        ("validation", "ALTER TABLE byok_validation_runs DROP COLUMN attempt_key"),
    ):
        repo, run = await seed_run(pool, kind)
        await pool.execute(drop)
        # This direct DDL creates a legacy fixture outside the migration runner.
        # Invalidate its warm schema marker as execute_migration would.
        pool._repository_readiness = None
        if kind == "validation" and pool.pool is not None:
            from tldw_Server_API.app.core.AuthNZ import pg_migrations_extra
            from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError

            # A reported bootstrap success must not cache an unusable schema.
            with pytest.MonkeyPatch.context() as patch:
                bootstrap = AsyncMock(return_value=True)
                patch.setattr(pg_migrations_extra, "ensure_byok_validation_runs_table_pg", bootstrap)
                # The real pool wraps a failed column probe at the transaction boundary.
                with pytest.raises(TransactionError):
                    await repo.ensure_schema()
                bootstrap.assert_awaited_once_with(pool)
        await repo.ensure_schema()
        await repo.ensure_schema()
        assert await repo.get_run(run["id"]) == run
        assert await repo.mark_running(run["id"], job_id="migration", attempt_key="one")
        assert await repo.mark_failed(run["id"], job_id="migration", attempt_key="one", error_message="test")
