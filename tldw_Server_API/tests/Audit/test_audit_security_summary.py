"""SQLite security summaries preserve tenant and result semantics with two reads."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiosqlite
import pytest
import pytest_asyncio

from tldw_Server_API.app.core.Audit import unified_audit_service as audit
from tldw_Server_API.app.core.DB_Management.audit_store import read_security_summary

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest_asyncio.fixture(params=["per_user", "shared"])
async def service(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[audit.UnifiedAuditService]:
    """Exercise both real storage layouts at a pinned risk threshold."""
    monkeypatch.setattr(audit, "HIGH_RISK_SCORE", 70)
    target = tmp_path / "summary.db"
    monkeypatch.setenv("AUDIT_SHARED_DB_PATH", str(target))
    instance = audit.UnifiedAuditService(
        db_path=None if request.param == "shared" else str(target),
        storage_mode=request.param,
        enable_pii_detection=False,
        enable_risk_scoring=False,
    )
    assert instance.db_path == target.resolve()
    await instance.initialize(start_background_tasks=False)
    try:
        yield instance
    finally:
        await instance.stop()


def _event(
    result: str,
    ip: str | None,
    *,
    user: str | None = "actor",
    tenant: str = "41",
    risk: int = 0,
    age_hours: int = 0,
) -> audit.AuditEvent:
    """Build a security row including legacy result spellings and timestamps."""
    return audit.AuditEvent(
        category=audit.AuditEventCategory.SECURITY,
        event_type=audit.AuditEventType.SECURITY_SCAN,
        timestamp=datetime.now(timezone.utc) - timedelta(hours=age_hours),
        tenant_user_id=tenant,
        context=audit.AuditContext(user_id=user, ip_address=ip),
        risk_score=risk,
        result=result,
    )


async def test_only_terminal_failures_contribute_ips(service: audit.UnifiedAuditService) -> None:
    """Frequent successes and a started scan cannot displace a failed source."""
    for result in ["success"] * 8 + ["started"]:
        await service.log_event(
            event_type=audit.AuditEventType.SECURITY_SCAN,
            context=audit.AuditContext(user_id="41", ip_address="192.0.2.1"),
            result=result,
        )
    await service.log_event(
        event_type=audit.AuditEventType.SECURITY_SCAN,
        context=audit.AuditContext(user_id="41", ip_address="192.0.2.2"),
        result="failure",
    )

    summary = await service.get_security_summary(user_id="41")
    assert summary["top_failing_ips"] == ["192.0.2.2"]
    assert summary["total_events"] == 10
    assert summary["failure_events"] == 1


async def test_two_summary_queries_preserve_scope_and_counts(
    service: audit.UnifiedAuditService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shared tenant can have many actors and empty IPs still count as failures."""
    shared = service.storage_mode == "shared"
    events = [
        _event("started", "192.0.2.1", risk=70),
        _event("FAILURE", "192.0.2.2", risk=69),
        _event("Error", "192.0.2.2", user="other", risk=71),
        _event("error", "", user=""),
        _event("failure", None, user=None),
        _event("failure", "192.0.2.3", age_hours=3, risk=99),
    ]
    if shared:
        events.append(_event("error", "192.0.2.4", tenant="42", risk=99))
    async with service.buffer_lock:
        service.event_buffer.extend(events)
    await service.log_event(audit.AuditEventType.API_REQUEST, context=audit.AuditContext(user_id="41"), result="error")
    await service.flush(raise_on_failure=True)

    reads: list[str] = []
    open_db = service._read_db

    @asynccontextmanager
    async def traced_db() -> AsyncIterator[aiosqlite.Connection]:
        async with open_db() as db:
            await db.set_trace_callback(reads.append)
            yield db

    monkeypatch.setattr(service, "_read_db", traced_db)
    summary = await service.get_security_summary(hours=1, user_id="41" if shared else None)
    assert len([sql for sql in reads if "audit_events" in sql.lower()]) == 2
    assert summary == {
        "total_events": 5,
        "high_risk_events": 2,
        "failure_events": 4,
        "unique_security_users": 1 if shared else 2,
        "top_failing_ips": ["192.0.2.2"],
    }
    if shared:
        assert (await service.get_security_summary(hours=1, user_id="42"))["top_failing_ips"] == ["192.0.2.4"]
        assert (await service.get_security_summary(hours=1))["total_events"] == 0
        combined = await service.get_security_summary(hours=1, allow_cross_tenant=True)
        assert combined["unique_security_users"] == 2
        assert combined["top_failing_ips"] == ["192.0.2.2", "192.0.2.4"]


async def test_empty_and_ranked_security_summary(service: audit.UnifiedAuditService) -> None:
    """Return zeros for an empty scope and rank only the first five by failure count."""
    assert await service.get_security_summary(user_id="41") == {
        "total_events": 0,
        "high_risk_events": 0,
        "failure_events": 0,
        "unique_security_users": 0,
        "top_failing_ips": [],
    }
    async with service.buffer_lock:
        for suffix in range(1, 7):
            for _ in range(suffix):
                service.event_buffer.append(_event("failure", f"192.0.2.{suffix}"))
        service.event_buffer.extend(_event("success", "192.0.2.1") for _ in range(10))

    summary = await service.get_security_summary(user_id="41")
    assert summary["top_failing_ips"] == [f"192.0.2.{suffix}" for suffix in (6, 5, 4, 3, 2)]


async def test_explicit_tenant_precedes_permission_for_broader_reads(service: audit.UnifiedAuditService) -> None:
    """A tenant value is a bound identifier, even when it contains a quote."""
    tenant = "Lee's group"
    async with service.buffer_lock:
        service.event_buffer.extend(
            [_event("error", "192.0.2.8", tenant=tenant), _event("success", "192.0.2.9", tenant="42")]
        )
    await service.flush(raise_on_failure=True)
    shared = service.storage_mode == "shared"
    async with service._read_db() as db:
        summary = await read_security_summary(
            db,
            start_iso=(datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),
            category=audit.AuditEventCategory.SECURITY.value,
            high_risk_score=70,
            shared_mode=shared,
            tenant_user_id=tenant,
            allow_cross_tenant=True,
        )
    assert summary["total_events"] == (1 if shared else 2)
    assert summary["top_failing_ips"] == ["192.0.2.8"]
