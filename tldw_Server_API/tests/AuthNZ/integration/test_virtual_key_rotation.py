"""Virtual-key policy, accounting and atomicity across real rotations."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import aiosqlite
import pytest
from fastapi import Depends, FastAPI, WebSocket, WebSocketException
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import require_token_scope
from tldw_Server_API.app.core.Audit.unified_audit_service import MandatoryAuditWriteError
from tldw_Server_API.app.core.AuthNZ import api_key_manager
from tldw_Server_API.app.core.AuthNZ.orgs_teams import create_organization, create_team
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.usage_repo import AuthnzUsageRepo
from tldw_Server_API.app.core.AuthNZ.virtual_keys import is_key_over_budget
from tldw_Server_API.app.core.DB_Management import virtual_key_lineage
from tldw_Server_API.app.core.exceptions import APIKeyRotationRejected
from tldw_Server_API.app.core.Usage.llm_budget_middleware import LLMBudgetMiddleware
from tldw_Server_API.app.core.Utils.iso_datetime import utc_iso_sort_key
from tldw_Server_API.tests.AuthNZ.integration import test_api_key_rotation_boundaries as boundaries

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
rotation_context = boundaries.rotation_context
_CHAT = "/api/v1/chat/completions"
_AUDIO = "/api/v1/audio/stream/transcribe"


async def _create(manager, user_id):
    if manager.db_pool.pool is not None:
        from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
            ensure_usage_tables_pg,
            ensure_virtual_key_counters_pg,
        )

        assert await ensure_usage_tables_pg(manager.db_pool)
        assert await ensure_virtual_key_counters_pg(manager.db_pool)
    org = await create_organization(name="rotation-org")
    team = await create_team(org_id=org["id"], name="rotation-team")
    parent = await manager.create_api_key(user_id=user_id, name="parent")
    return await manager.create_virtual_key(
        user_id=user_id,
        name="restricted",
        description="Policy must survive",
        scope="write",
        parent_key_id=parent["id"],
        org_id=org["id"],
        team_id=team["id"],
        expires_in_days=2,
        allowed_methods=["POST"],
        allowed_paths=[_CHAT, _AUDIO],
        allowed_endpoints=["chat.completions", "audio.transcribe"],
        allowed_providers=["local"],
        allowed_models=["small"],
        budget_day_tokens=10,
        budget_month_tokens=10,
        budget_day_usd=0.5,
        budget_month_usd=0.5,
        max_calls=1,
        max_runs=1,
    )


def _app(*, budget=True, count_as="call") -> FastAPI:
    app = FastAPI()
    if budget:
        app.add_middleware(LLMBudgetMiddleware)
    scope = require_token_scope("write", endpoint_id="chat.completions", count_as=count_as)

    @app.post(_CHAT, dependencies=[Depends(scope)])
    async def chat():
        return {"ok": True}

    return app


async def _post(key, *, path=_CHAT, model="small", provider="local", budget=True, count_as="call"):
    async with AsyncClient(
        transport=ASGITransport(app=_app(budget=budget, count_as=count_as)), base_url="http://test"
    ) as client:
        return await client.post(
            path, headers={"X-API-KEY": key["key"], "X-LLM-Provider": provider}, json={"model": model}
        )


async def _spend(manager, user_id, key_id, tokens):
    await AuthnzUsageRepo(manager.db_pool).insert_llm_usage_log(
        user_id=user_id,
        key_id=key_id,
        endpoint=_CHAT,
        operation="chat",
        provider="local",
        model="small",
        status=200,
        latency_ms=1,
        prompt_tokens=tokens,
        completion_tokens=0,
        total_tokens=tokens,
        prompt_cost_usd=0.25,
        completion_cost_usd=0.0,
        total_cost_usd=0.25,
    )


async def test_virtual_rotation_copies_policy_and_rejects_disallowed_requests(rotation_context):
    manager, user_id = rotation_context
    original = await _create(manager, user_id)
    await manager.record_key_usage(original["id"], user_id)
    rotated = await manager.rotate_api_key(original["id"], user_id, expires_in_days=None)
    repo = manager._get_repo()
    old = await repo.fetch_key_for_user(original["id"], user_id)
    new = await repo.fetch_key_for_user(rotated["id"], user_id)
    assert old["status"] == "rotated" and old["rotated_to"] == new["id"]
    assert new["status"] == "active" and new["rotated_from"] == old["id"]
    assert await manager.validate_api_key(original["key"]) is None
    assert new["is_virtual"] and new["usage_count"] == old["usage_count"] == 1
    for column in (
        "parent_key_id",
        "org_id",
        "team_id",
        "metadata",
        "scope",
        "description",
        "llm_budget_day_tokens",
        "llm_budget_month_tokens",
        "llm_budget_day_usd",
        "llm_budget_month_usd",
        "llm_allowed_endpoints",
        "llm_allowed_providers",
        "llm_allowed_models",
        "expires_at",
    ):
        assert new[column] == old[column] is not None, column
    assert datetime.fromisoformat(rotated["expires_at"]).astimezone(timezone.utc) == datetime.fromisoformat(
        original["expires_at"]
    ).astimezone(timezone.utc)
    for constraints in ({"provider": "other"}, {"model": "large"}, {"path": "/api/v1/embeddings"}):
        response = await _post(rotated, **constraints)
        assert response.status_code == 403 and response.json()["error"] == "forbidden"
    assert (await _post(rotated)).json() == {"ok": True}


async def test_budget_tracks_multiple_rotations_and_delayed_usage_without_rewriting_history(rotation_context):
    manager, user_id = rotation_context
    original = await _create(manager, user_id)
    middle = await manager.rotate_api_key(original["id"], user_id)
    await _spend(manager, user_id, middle["id"], 6)
    latest = await manager.rotate_api_key(middle["id"], user_id)
    # An earlier request can finish after its credential has been rotated again.
    await _spend(manager, user_id, original["id"], 4)
    result = await is_key_over_budget(latest["id"])
    assert result["day"] == result["month"] == {"tokens": 10, "usd": 0.5}
    assert len(result["reasons"]) == 4
    response = await _post(latest)
    assert response.status_code == 402 and response.json()["error"] == "budget_exceeded"
    rows = await manager.db_pool.fetchall("SELECT key_id FROM llm_usage_log ORDER BY key_id")
    assert [row["key_id"] for row in rows] == [original["id"], middle["id"]]


async def test_call_quota_is_shared_by_http_and_audio_keys_after_rotation(rotation_context):
    from tldw_Server_API.app.core.Audio.streaming_service import _enforce_scoped_credential_limits

    manager, user_id = rotation_context
    key = await _create(manager, user_id)
    assert (await _post(key)).json() == {"ok": True}
    assert (await _post(key, count_as="run")).json() == {"ok": True}
    middle = await manager.rotate_api_key(key["id"], user_id)
    latest = await manager.rotate_api_key(middle["id"], user_id)
    denied = await _post(latest)
    assert denied.status_code == 403 and "quota" in denied.json()["detail"]
    run = await _post(latest, count_as="run")
    assert run.status_code == 403 and "quota" in run.json()["detail"]

    async def unused(*args):
        raise AssertionError("credential checks must not touch the socket")

    scope = {"type": "websocket", "path": _AUDIO, "headers": [], "client": ("127.0.0.1", 1000)}
    websocket = WebSocket(scope, unused, unused)
    websocket.state.ws_credential_headers = {"x-api-key": latest["key"]}
    principal = AuthPrincipal(kind="api_key", user_id=user_id, api_key_id=latest["id"])
    with pytest.raises(WebSocketException) as denied_ws:
        await _enforce_scoped_credential_limits(websocket, principal, endpoint_id="audio.transcribe", ws_path=_AUDIO)
    assert denied_ws.value.reason == "Credential quota exceeded"


@pytest.mark.concurrent
async def test_competing_virtual_rotations_leave_one_restricted_successor(rotation_context):
    manager, user_id = rotation_context
    key = await _create(manager, user_id)
    results = await asyncio.gather(
        *(manager.rotate_api_key(key["id"], user_id) for _ in range(2)), return_exceptions=True
    )
    winners = [r for r in results if isinstance(r, dict)]
    assert len(winners) == 1
    assert sum(isinstance(r, APIKeyRotationRejected) for r in results) == 1
    rows = await manager.db_pool.fetchall("SELECT id, status, rotated_from FROM api_keys WHERE is_virtual ORDER BY id")
    assert [(r["id"], r["status"], r["rotated_from"]) for r in rows] == [
        (key["id"], "rotated", None),
        (winners[0]["id"], "active", key["id"]),
    ]
    assert boundaries._audit_rows(user_id).count(("api_key.rotate", str(winners[0]["id"]))) == 1


async def test_virtual_rotation_audit_failure_preserves_source_and_counters(rotation_context, monkeypatch):
    manager, user_id = rotation_context
    key = await _create(manager, user_id)
    assert (await _post(key)).status_code == 200

    async def fail(**kwargs):
        raise MandatoryAuditWriteError("synthetic audit outage")

    monkeypatch.setattr(api_key_manager, "emit_mandatory_api_key_management_audit", fail)
    with pytest.raises(MandatoryAuditWriteError):
        await manager.rotate_api_key(key["id"], user_id)
    assert await manager.db_pool.fetchval("SELECT COUNT(*) FROM api_keys") == 2
    assert await manager.validate_api_key(key["key"], record_usage=False)
    assert (await _post(key)).status_code == 403


async def test_virtual_expiration_can_shorten_but_regular_rotation_can_remove_it(rotation_context):
    manager, user_id = rotation_context
    key = await _create(manager, user_id)
    shorter = await manager.rotate_api_key(key["id"], user_id, expires_in_days=1)
    assert datetime.fromisoformat(shorter["expires_at"]) < datetime.fromisoformat(key["expires_at"])
    renewed = await manager.rotate_api_key(shorter["id"], user_id, expires_in_days=7)
    assert renewed["expires_at"] == shorter["expires_at"]
    regular = await manager.create_api_key(user_id=user_id, expires_in_days=1)
    replacement = await manager.rotate_api_key(regular["id"], user_id, expires_in_days=None)
    assert replacement["expires_at"] is None


@pytest.mark.parametrize("mode", ["broken-link", "lookup-error"])
async def test_quota_denies_unverified_virtual_lineage(rotation_context, monkeypatch, mode):
    manager, user_id = rotation_context
    original = await _create(manager, user_id)
    rotated = await manager.rotate_api_key(original["id"], user_id)
    pool = manager.db_pool
    if mode == "broken-link":
        await pool.execute("UPDATE api_keys SET rotated_to = NULL WHERE id = ?", original["id"])
        budget = await _post(rotated)
        assert budget.status_code == 402 and budget.json()["details"]["over"]
    else:

        async def unavailable(*args):
            raise RuntimeError("synthetic counter identity lookup failure")

        monkeypatch.setattr(pool, "fetchval", unavailable)

    # The scope guard must independently deny a request without budget middleware.
    denied = await _post(rotated, budget=False)
    assert denied.status_code == 503
    assert denied.json()["detail"] == "Token quota validation is unavailable"


async def test_expired_virtual_key_cannot_be_revived(rotation_context):
    manager, user_id = rotation_context
    key = await manager.create_virtual_key(user_id=user_id, name="expired", expires_in_days=-1)
    with pytest.raises(APIKeyRotationRejected):
        await manager.rotate_api_key(key["id"], user_id)
    assert await manager.db_pool.fetchval("SELECT COUNT(*) FROM api_keys") == 1


async def test_counter_identity_for_regular_and_unrotated_keys_needs_no_lookup():
    from tldw_Server_API.app.core.DB_Management.virtual_key_lineage import virtual_key_counter_id

    class NoLookup:
        async def fetchval(self, *args):
            raise AssertionError("unexpected rotation lookup")

    assert await virtual_key_counter_id(NoLookup(), {"id": 8, "is_virtual": True}) == 8
    assert await virtual_key_counter_id(NoLookup(), {"id": 9, "is_virtual": False, "rotated_from": 8}) == 9


async def test_rotated_usage_windows_preserve_microseconds_and_local_offsets(rotation_context, monkeypatch):
    manager, user_id = rotation_context
    pool = manager.db_pool
    original = await _create(manager, user_id)
    rotated = await manager.rotate_api_key(original["id"], user_id)
    now = datetime(2026, 6, 1, 12, 34, 56, 123456, tzinfo=timezone.utc)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    monkeypatch.setattr(virtual_key_lineage, "datetime", Clock)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    tomorrow = midnight + timedelta(days=1)
    start = now - timedelta(days=30)
    tick = timedelta(microseconds=1)
    # Distinct bits show which side of each half-open boundary was counted.
    for tokens, instant in (
        (1, midnight - tick),
        (2, midnight.astimezone(timezone(timedelta(hours=-7)))),
        (4, (tomorrow - tick).astimezone(timezone(timedelta(hours=9)))),
        (8, tomorrow),
        (16, start - tick),
        (32, start),
        (64, now - tick),
        (128, now),
    ):
        key_id = original["id"] if instant < now else rotated["id"]
        await _spend(manager, user_id, key_id, tokens)
        timestamp = (
            instant.astimezone(timezone.utc).replace(tzinfo=None)
            if pool.pool is not None
            else instant.isoformat(sep=" " if tokens == 1 else "T")
        )
        await pool.execute(
            "UPDATE llm_usage_log SET ts = ? WHERE key_id = ? AND total_tokens = ?", timestamp, key_id, tokens
        )

    daily, rolling = await virtual_key_lineage.rotation_budget_usage(pool, rotated["id"], original["id"])
    assert daily == {"tokens": 2 + 4 + 64 + 128, "usd": 1.0}
    assert rolling == {"tokens": 1 + 2 + 32 + 64, "usd": 1.0}

    if pool.pool is None:
        # The production connection guard rejects EXPLAIN. Inspect the migrated
        # index separately using a read-only connection to this fixture.
        async with aiosqlite.connect(f"file:{pool.db_path}?mode=ro", uri=True) as conn:
            await conn.create_function("tldw_utc_iso", 1, utc_iso_sort_key, deterministic=True)
            plan = await conn.execute_fetchall(
                "EXPLAIN QUERY PLAN " + virtual_key_lineage._SQLITE_WINDOW,
                (rotated["id"], original["id"], *virtual_key_lineage._sqlite_window_bounds(midnight, tomorrow)),
            )
        assert any("idx_llm_usage_log_key_ts (key_id=? AND ts>? AND ts<?)" in row[3] for row in plan), plan
