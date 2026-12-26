"""Regression tests for Startup Preflight, Storage Probes, Resource Governance, Queues, Notifications, and State Directory retro fixes (TASK-17912)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from tldw_Server_API.app.core import startup_preflight
from tldw_Server_API.app.core.Character_Chat import character_rate_limiter as char_rl
from tldw_Server_API.app.core.Chat import rate_limiter as chat_rl
from tldw_Server_API.app.core.Chat.request_queue import RequestQueue
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths, StoragePathValidationError
from tldw_Server_API.app.core.Evaluations.circuit_breaker import CircuitBreaker, CircuitBreakerConfig, CircuitState
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import DaemonCapacityError
from tldw_Server_API.app.core.Monitoring.notification_service import NotificationService
from tldw_Server_API.app.core.Resource_Governance.governor import RGDecision, RGRequest
from tldw_Server_API.app.core.Resource_Governance.governor_redis import RedisResourceGovernor
from tldw_Server_API.app.core.Resource_Governance.operation_replay import ReplayConflictError, check_replay
from tldw_Server_API.app.core.Resource_Governance.request_context import GovernorContext, request_governor
from tldw_Server_API.app.core.Setup.state_directory import probe_state_directory

pytestmark = pytest.mark.unit


# --- #4950: probe_state_directory deterministically unlinks temp file on write failure ---


def test_probe_state_directory_cleans_up_temp_file_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile as _tempfile
    from contextlib import contextmanager

    target = tmp_path / "state_dir"
    real_ntf = _tempfile.NamedTemporaryFile

    @contextmanager
    def _failing_ntf(*args: Any, **kwargs: Any):
        with real_ntf(*args, **kwargs) as handle:
            monkeypatch.setattr(handle, "write", lambda _data: (_ for _ in ()).throw(OSError("ENOSPC")))
            yield handle

    monkeypatch.setattr(_tempfile, "NamedTemporaryFile", _failing_ntf)
    with pytest.raises(OSError, match="ENOSPC"):
        probe_state_directory(target)
    assert list(target.iterdir()) == []


# --- #5251: probe_user_db_storage is read-only for missing dirs and cleans up on write failure ---


def test_probe_user_db_storage_does_not_create_missing_dir_and_cleans_up_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "does_not_exist"
    monkeypatch.setattr(DatabasePaths, "resolve_user_db_base_dir", staticmethod(lambda **_kw: missing))
    base, exists, writable = DatabasePaths.probe_user_db_storage()
    assert (base, exists, writable) == (missing, False, False)
    assert not missing.exists()

    existing = tmp_path / "existing"
    existing.mkdir()
    monkeypatch.setattr(DatabasePaths, "resolve_user_db_base_dir", staticmethod(lambda **_kw: existing))
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.db_path_utils.os.write",
        lambda _fd, _data: (_ for _ in ()).throw(OSError("EDQUOT")),
    )
    base2, exists2, writable2 = DatabasePaths.probe_user_db_storage()
    assert (base2, exists2, writable2) == (existing, True, False)
    assert list(existing.iterdir()) == []

    monkeypatch.setattr(
        DatabasePaths,
        "resolve_user_db_base_dir",
        staticmethod(lambda **_kw: (_ for _ in ()).throw(StoragePathValidationError("invalid path"))),
    )
    with pytest.raises(StoragePathValidationError):
        DatabasePaths.probe_user_db_storage()


# --- #5084: startup_preflight ignores non-SQLite remote/typo DATABASE_URL in multi_user mode ---


def test_startup_preflight_skips_non_sqlite_typo_database_url_without_mkdir_or_secret_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    fake_settings = SimpleNamespace(
        DATABASE_URL="mysql://admin:supersecret@db.internal/app",
        AUTH_MODE="multi_user",
    )
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.settings.get_settings", lambda: fake_settings)
    roots = startup_preflight._database_directories()
    assert roots == ()
    result = startup_preflight.check_database_directories()
    assert result["status"] == "ok"
    assert "supersecret" not in result["message"]

    local_db = tmp_path / "local_auth.db"
    fake_file_settings = SimpleNamespace(
        DATABASE_URL=f"file:{local_db}?cache=shared",
        AUTH_MODE="multi_user",
    )
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.settings.get_settings", lambda: fake_file_settings)
    roots_file = startup_preflight._database_directories()
    assert local_db.parent in roots_file


# --- #5036: empty/whitespace MONITORING_NOTIFY_SMTP_STARTTLS stays fail-closed (True) ---


def test_notification_service_blank_smtp_starttls_defaults_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MONITORING_NOTIFY_SMTP_STARTTLS", "   ")
    monkeypatch.setenv("MONITORING_NOTIFY_FILE", str(tmp_path / "notify.log"))
    svc = NotificationService()
    assert svc.smtp_starttls is True

    monkeypatch.setenv("MONITORING_NOTIFY_SMTP_STARTTLS", "false")
    svc_off = NotificationService()
    assert svc_off.smtp_starttls is False


# --- #5032: governor_redis routes RuntimeError and corrupt receipts to fallback while raising ReplayConflictError ---


def test_governor_redis_cached_reservation_handles_degraded_client_and_corrupt_receipt() -> None:
    with pytest.raises(ReplayConflictError):
        check_replay("fp-a", "fp-b")

    class _RuntimeErrorClient:
        async def get(self, _key: str) -> Any:
            raise RuntimeError("pool closed")

    assert (
        asyncio.run(RedisResourceGovernor._cached_reservation(_RuntimeErrorClient(), "k", "fp-a"))
        is None
    )

    class _CorruptReceiptClient:
        async def get(self, _key: str) -> str:
            return "{not-valid-json"

    assert (
        asyncio.run(RedisResourceGovernor._cached_reservation(_CorruptReceiptClient(), "k", "fp-a"))
        is None
    )

    class _ConflictReceiptClient:
        async def get(self, _key: str) -> str:
            return json.dumps(
                {
                    "fingerprint": "fp-original",
                    "decision": {"allowed": True, "retry_after": None, "details": {}},
                    "handle_id": "h1",
                }
            )

    with pytest.raises(ReplayConflictError):
        asyncio.run(RedisResourceGovernor._cached_reservation(_ConflictReceiptClient(), "k", "fp-different"))


# --- #5082: CircuitBreaker ignores DaemonCapacityError ---


def test_evals_circuit_breaker_ignores_daemon_capacity_error() -> None:
    unified = CircuitBreakerConfig()._to_unified()
    assert DaemonCapacityError in unified.ignored_exceptions

    breaker = CircuitBreaker("evals-test", CircuitBreakerConfig(failure_threshold=1))

    async def _saturated() -> None:
        raise DaemonCapacityError("pool busy")

    with pytest.raises(DaemonCapacityError):
        asyncio.run(breaker.call(_saturated))
    assert breaker.stats.failed_calls == 0
    assert breaker.stats.consecutive_failures == 0
    assert breaker.state == CircuitState.CLOSED


# --- #5190: RequestQueue.get_queue_status reports is_running=False when all workers exit ---


def test_request_queue_status_reports_not_running_when_workers_exited() -> None:
    async def _run() -> dict[str, Any]:
        queue = RequestQueue(max_concurrent=2)
        done_task = asyncio.create_task(asyncio.sleep(0))
        await done_task
        queue._running = True
        queue._workers = [done_task]
        return queue.get_queue_status()

    status = asyncio.run(_run())
    assert status["max_concurrent"] == 0
    assert status["is_running"] is False


# --- #5193: Tenant-scoped character single-charge consumption + chat token entity alignment ---


def test_resource_governance_tenant_scoped_character_consumption_and_chat_entity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reserved_entities: list[str] = []

    class _FakeGov:
        async def reserve(self, req: RGRequest, op_id: str | None = None) -> tuple[RGDecision, str | None]:
            reserved_entities.append(req.entity)
            return RGDecision(allowed=True, retry_after=None, details={}), "h-1"

        async def commit(self, *_a: Any, **_kw: Any) -> None:
            return None

    fake_gov = _FakeGov()

    async def _get_gov() -> Any:
        return fake_gov

    monkeypatch.setattr(char_rl, "_get_character_rg_governor", _get_gov)
    monkeypatch.setattr(chat_rl, "_get_chat_rg_governor", _get_gov)

    ctx = GovernorContext(
        governor=cast(Any, fake_gov),
        charged=("character_chat.default", "tenant:org-7"),
        principal_entity="user:42",
        tenant_entity="tenant:org-7",
    )
    async def _run_in_request_context() -> None:
        tok = request_governor.set(ctx)
        try:
            # First character call consumes the tenant-scoped ingress charge without double-charging.
            res1 = await char_rl._maybe_enforce_with_rg_character(
                user_id=42, operation="create", policy_id="character_chat.default"
            )
            assert res1 is not None and res1["allowed"] is True
            assert reserved_entities == []
            # Second call in the same request MUST charge tenant:org-7 (ingress charge was consumed).
            res2 = await char_rl._maybe_enforce_with_rg_character(
                user_id=42, operation="create", policy_id="character_chat.default"
            )
            assert res2 is not None and res2["allowed"] is True
            assert reserved_entities == ["tenant:org-7"]

            # Chat token reservation uses the same tenant:org-7 entity.
            res_chat = await chat_rl._maybe_enforce_with_rg_chat(
                user_id=42, conversation_id="c1", estimated_tokens=100
            )
            assert res_chat is not None and res_chat["allowed"] is True
            assert reserved_entities == ["tenant:org-7", "tenant:org-7"]
        finally:
            request_governor.reset(tok)

    asyncio.run(_run_in_request_context())
