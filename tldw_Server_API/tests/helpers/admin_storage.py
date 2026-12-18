"""Exercise the admin storage contracts on an ordinary migrated AuthNZ pool."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import asyncpg
import pytest

from tldw_Server_API.app.api.v1.endpoints.admin import admin_settings, admin_system
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.initialize import setup_database
from tldw_Server_API.app.core.DB_Management.admin_webhooks_repository import AdminWebhookRepository
from tldw_Server_API.app.services.admin_uptime_history_service import AdminUptimeHistoryService
from tldw_Server_API.tests.Admin_Webhooks.test_test_delivery import (
    SIGNING_SECRET,
    TARGET_URL,
    exercise_test_service_success_and_terminal_replay,
)


async def _record_probes(pool: DatabasePool) -> None:
    """Keep the pair in one bucket even if the test crosses midnight."""
    service = AdminUptimeHistoryService(pool)
    await service.record_probe(service_name="audit-cache", status="healthy", latency_ms=2)
    await service.record_probe(service_name="audit-cache", status="down", error_message="offline")
    await service.record_probe(service_name="audit-old", status="healthy")
    now = datetime.now(timezone.utc)
    for name, timestamp in (("audit-cache", now), ("audit-old", now - timedelta(days=100))):
        await pool.execute(
            "UPDATE admin_dependency_health_history SET checked_at = ? WHERE service_name = ?",
            timestamp if pool.pool is not None else timestamp.isoformat(),
            name,
        )


async def _check_probes(pool: DatabasePool) -> None:
    """Verify both endpoint projections and retention reporting."""
    single = await admin_system.get_dependencies_uptime_history(service="audit-cache", range_days=7)
    all_services = await admin_system.get_dependencies_uptime_history(range_days=7)
    assert all_services["services"]["audit-cache"] == single["history"]
    assert "audit-old" not in all_services["services"]
    (bucket,) = single["history"]
    datetime.strptime(bucket["bucket"], "%Y-%m-%d %H:%M:%S")
    assert isinstance(bucket["uptime_pct"], float) and bucket["uptime_pct"] == 50.0
    assert isinstance(bucket["probes"], int) and bucket["probes"] == 2
    service = AdminUptimeHistoryService(pool)
    assert await service.cleanup_old_probes() == 1
    assert await service.cleanup_old_probes() == 0


async def _check_webhooks(pool: DatabasePool, repository: AdminWebhookRepository) -> None:
    """Check that only sanitized history is public and attempts follow delivery deletion."""
    webhook_id = await pool.fetchval("SELECT id FROM admin_webhook_registrations")
    assert isinstance(webhook_id, int)
    history = await repository.list_delivery_history(webhook_id, limit=5)
    assert history.total == 1
    (item,) = history.items
    assert item.event_type == "webhook.test" and len(item.attempts) == 1
    assert TARGET_URL not in repr(item) and SIGNING_SECRET not in repr(item)
    assert SIGNING_SECRET not in await pool.fetchval("SELECT secret_ciphertext_json FROM admin_webhook_registrations")
    # PostgreSQL can report ON DELETE RESTRICT as either 23001 or 23503.
    errors = (
        (asyncpg.RestrictViolationError, asyncpg.ForeignKeyViolationError)
        if pool.pool is not None
        else (sqlite3.IntegrityError,)
    )
    with pytest.raises(
        errors,
        check=lambda exc: (
            not isinstance(exc, asyncpg.PostgresError)
            or exc.constraint_name == "admin_webhook_deliveries_webhook_id_fkey"
        ),
    ):
        await pool.execute("DELETE FROM admin_webhook_registrations WHERE id = ?", webhook_id)
    await pool.execute("DELETE FROM admin_webhook_deliveries WHERE id = ?", item.delivery.id)
    assert await pool.fetchval("SELECT COUNT(*) FROM admin_webhook_delivery_attempts") == 0
    await pool.execute("DELETE FROM admin_webhook_registrations WHERE id = ?", webhook_id)
    assert await repository.count_registrations() == 0


async def exercise_admin_storage(monkeypatch: pytest.MonkeyPatch, *, postgres: bool) -> None:
    """Write through production services, repeat setup twice and read back the original data."""
    assert await setup_database()
    pool = await get_db_pool()
    assert (pool.pool is not None) == postgres
    if postgres:
        assert await pool.fetchval("SELECT to_regclass('public.admin_webhooks')") is None
        assert await pool.fetchval("SELECT to_regclass('public.admin_webhooks_delivery_log')") is None
    await admin_settings.set_security_risk_weights(
        admin_settings.RiskWeightsUpdateRequest(weights={"mfa_adoption": {"weight": 8, "cap": 65}})
    )
    payload = admin_settings.RiskWeightsUpdateRequest(weights={"failed_logins": {"weight": 7, "cap": 73}})
    saved = await admin_settings.set_security_risk_weights(payload)
    assert saved.weights["mfa_adoption"] == {"weight": 8, "cap": 65}
    assert saved.weights["failed_logins"] == payload.weights["failed_logins"]
    await _record_probes(pool)
    repository = AdminWebhookRepository(pool)
    fixture = SimpleNamespace(repository=repository, execute=pool.execute, fetchval=pool.fetchval)
    await exercise_test_service_success_and_terminal_replay(fixture, monkeypatch)

    assert await setup_database()
    assert await setup_database()
    assert await admin_settings.get_security_risk_weights() == saved
    await _check_probes(pool)
    await _check_webhooks(pool, repository)
