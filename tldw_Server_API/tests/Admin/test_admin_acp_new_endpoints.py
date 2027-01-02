"""Tests for ACP agent metrics, session budget PATCH, and budget enforcement.

Exercises the endpoint handler functions and service layer directly
using isolated ACPSessionStore instances backed by temporary SQLite files.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run(coro):
    """Run a coroutine synchronously."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(asyncio.run, coro).result()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


def _make_store(tmp_path):
    """Create a fresh ACPSessionStore backed by a temp SQLite file."""
    from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
    from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

    db_path = str(tmp_path / "acp_sessions_test.db")
    db = ACPSessionsDB(db_path=db_path)
    store = ACPSessionStore(db=db)
    # Prevent background cleanup from running
    store._cleanup_task = None
    return store


async def _register_session(
    store,
    session_id: str = "sess-001",
    user_id: int = 42,
    agent_type: str = "custom",
    model: str | None = "gpt-4o",
    token_budget: int | None = None,
    auto_terminate: bool = False,
):
    """Register a session on the given store."""
    return await store.register_session(
        session_id=session_id,
        user_id=user_id,
        agent_type=agent_type,
        name="Test session",
        model=model,
        token_budget=token_budget,
        auto_terminate_at_budget=auto_terminate,
    )


async def _add_usage(store, session_id: str, prompt_tokens: int, completion_tokens: int):
    """Record a prompt exchange to accumulate tokens."""
    return await store.record_prompt(
        session_id,
        [{"role": "user", "content": "Hello"}],
        {"role": "assistant", "content": "Hi", "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }},
    )


# ===========================================================================
# 1. GET /admin/acp/sessions
# ===========================================================================


class TestACPAdminSessionsList:
    """Route-level tests for the ACP sessions admin list endpoint."""

    def test_sessions_list_includes_canonical_pagination(self, monkeypatch, tmp_path):
        """Listing ACP sessions preserves total and adds nested pagination."""
        store = _make_store(tmp_path)

        async def _seed():
            await _register_session(store, "s1", user_id=1, agent_type="coder")
            await _register_session(store, "s2", user_id=1, agent_type="coder")
            await _register_session(store, "s3", user_id=1, agent_type="coder")
            await _register_session(store, "s4", user_id=1, agent_type="coder")

        _run(_seed())

        monkeypatch.setattr(
            "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
            mock.AsyncMock(return_value=store),
        )

        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_acp_agents

        app = FastAPI()
        app.include_router(admin_acp_agents.router, prefix="/api/v1/admin")

        response = TestClient(app).get("/api/v1/admin/acp/sessions?limit=2&offset=1")

        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 4
        assert len(body["sessions"]) == 2
        assert body["pagination"] == {
            "mode": "offset",
            "limit": 2,
            "offset": 1,
            "total": 4,
            "has_more": True,
            "next_offset": 3,
        }
        assert body["has_more"] is True
        assert body["next_offset"] == 3

    def test_session_pages_have_a_stable_order_for_identical_creation_times(self, monkeypatch, tmp_path):
        """Filtering and offset paging must handle ties without merging distinct records."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_acp_agents

        store = _make_store(tmp_path)
        monkeypatch.setattr(
            "tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB._utcnow_iso",
            lambda: "2026-03-01T00:00:00+00:00",
        )
        for number in range(100, -1, -1):
            store._db.register_session(f"session-{number:03}", user_id=201)
        monkeypatch.setattr(
            "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
            mock.AsyncMock(return_value=store),
        )
        app = FastAPI()
        app.include_router(admin_acp_agents.router)
        client = TestClient(app)
        ids = []
        for offset in range(0, 101, 20):
            response = client.get("/acp/sessions", params={"user_id": 201, "offset": offset, "limit": 20})
            assert response.status_code == 200
            page = response.json()
            assert page["total"] == 101
            ids.extend(record["session_id"] for record in page["sessions"])
        assert ids == [f"session-{number:03}" for number in range(101)]


# ===========================================================================
# 2. GET /admin/acp/agents/metrics
# ===========================================================================


@pytest.mark.parametrize(
    ("resource", "fields"),
    [
        ("agents", {
            "type": "reviewer", "allowed_tools": ["read"], "denied_tools": ["write"],
            "parameters": {"top_p": 0.34}, "default_token_budget": 235,
            "default_auto_terminate_at_budget": False, "max_token_budget": 420,
        }),
        ("permission-policies", {
            "rules": [{"tool_pattern": "read*", "tier": "individual"}], "priority": 4,
        }),
    ],
)
def test_scoped_admin_edits_round_trip(monkeypatch, tmp_path, resource, fields):
    """Renaming and toggling leave unrelated persisted configuration intact."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from tldw_Server_API.app.api.v1.endpoints.admin import admin_acp_agents

    store = _make_store(tmp_path)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        mock.AsyncMock(return_value=store),
    )
    app = FastAPI()
    app.include_router(admin_acp_agents.router, prefix="/api/v1/admin")
    client = TestClient(app)
    url = f"/api/v1/admin/acp/{resource}"
    expected = {"org_id": 5, "team_id": 19, "name": "Before", **fields}
    created = client.post(url, json=expected)
    assert created.status_code == 201, created.text
    item_url = f"{url}/{created.json()['id']}"
    changes = [{"name": "After"}]
    if resource == "agents":
        changes.extend([{"enabled": False}, {"enabled": True}])
    for patch in changes:
        written = client.patch(item_url, json=patch)
        assert written.status_code == 200, written.text
        expected.update(patch)
        if resource == "agents":
            row = client.get(item_url).json()
        else:
            row = client.get(url).json()["policies"][0]
        assert {field: row[field] for field in expected} == expected

    # Historical PUT clients send the full replacement with required fields.
    assert client.put(item_url, json={"description": "incomplete"}).status_code == 422
    required = {"name": "Replacement"}
    if resource == "agents":
        required["type"] = "reviewer"
    replaced = client.put(item_url, json=required)
    assert replaced.status_code == 200, replaced.text
    record = replaced.json()
    assert record["org_id"] is None and record["team_id"] is None
    if resource == "agents":
        assert record["parameters"] == {} and record["allowed_tools"] is None
        assert record["denied_tools"] is None and record["default_token_budget"] is None
    else:
        assert record["rules"] == [] and record["priority"] == 0


def test_permission_policies_filter_persisted_scopes(monkeypatch, tmp_path):
    """HTTP filters must match SQLite TEXT scopes as well as unscoped defaults."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints.admin import admin_acp_agents

    store = _make_store(tmp_path)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        mock.AsyncMock(return_value=store),
    )
    app = FastAPI()
    app.include_router(admin_acp_agents.router, prefix="/api/v1/admin")
    url = "/api/v1/admin/acp/permission-policies"
    store._db.create_permission_policy(name="legacy", rules_json="[]", org_id="007", team_id="011")
    scopes = {
        "both": (7, 11),
        "global": (None, None),
        "org": (7, None),
        "other-org": (8, 11),
        "other-team": (7, 12),
        "team": (None, 11),
    }
    with TestClient(app) as client:
        for name, (org_id, team_id) in scopes.items():
            response = client.post(url, json={"name": name, "org_id": org_id, "team_id": team_id})
            assert response.status_code == 201, response.text
        scopes["legacy"] = (7, 11)
        for filters, expected in [
            ({"org_id": 7}, ["both", "global", "legacy", "org", "other-team", "team"]),
            ({"team_id": 11}, ["both", "global", "legacy", "org", "other-org", "team"]),
            ({"org_id": 7, "team_id": 11}, ["both", "global", "legacy", "org", "team"]),
            ({"org_id": 0, "team_id": 0}, ["global"]),
            ({}, sorted(scopes)),
        ]:
            response = client.get(url, params=filters)
            assert response.status_code == 200, response.text
            body = response.json()
            assert [p["name"] for p in body["policies"]] == expected
            assert body["total"] == len(expected)
            for policy in body["policies"]:
                assert (policy["org_id"], policy["team_id"]) == scopes[policy["name"]]


@pytest.mark.asyncio
async def test_permission_policy_scope_types_and_unsupported_values(tmp_path):
    """Only a stored NULL can represent an unscoped field in the admin list."""
    store = _make_store(tmp_path)
    created = await store.create_permission_policy({"name": "scoped", "org_id": 0, "team_id": 11})
    assert (created.org_id, created.team_id) == (0, 11)
    updated = await store.update_permission_policy(created.id, {"org_id": 7, "team_id": None})
    assert (updated.org_id, updated.team_id) == (7, None)

    store._db.create_permission_policy(name="other", rules_json="[]", org_id="org-7")
    store._db.create_permission_policy(name="blank", rules_json="[]", team_id="")
    store._db.create_permission_policy(name="malformed", rules_json="[]", team_id="1_1")
    store._db.create_permission_policy(name="global", rules_json="[]")
    assert [p.name for p in await store.list_permission_policies(org_id=7)] == ["global", "scoped"]
    assert [p.name for p in await store.list_permission_policies()] == ["global", "scoped"]


@pytest.mark.asyncio
async def test_windowed_agent_cost_uses_all_models_and_preserves_unpriced_and_free(monkeypatch, tmp_path):
    """The seven-day window covers all priced models and ignores older sessions."""
    from tldw_Server_API.app.core.Usage import pricing_catalog

    store = _make_store(tmp_path)
    monkeypatch.setattr(pricing_catalog.get_pricing_catalog(), "_catalog", {
        "test": {
            "high": {"prompt": 1.0, "completion": 2.0},
            "cheap": {"prompt": 0.01, "completion": 0.02},
            "free": {"prompt": 0.0, "completion": 0.0},
        },
    })
    old = (datetime.now(timezone.utc) - timedelta(days=8)).isoformat()
    with monkeypatch.context() as past:
        past.setattr("tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB._utcnow_iso", lambda: old)
        await _register_session(store, "old", agent_type="expensive", model="high")
        store._db.update_token_usage("old", 10000, 0)
    rows = [
        ("expensive", "high", 20, 4), ("expensive", "cheap", 100, 0),
        ("bulk", "cheap", 1000, 0), ("freebie", "free", 50, 10),
        ("unknown", "absent", 7, 1), ("mixed", "high", 9, 0), ("mixed", "absent", 5, 1),
        ("idle", None, 0, 0), ("partial", "high", 4, 2),
    ]
    for index, (agent, model, prompt, completion) in enumerate(rows):
        session_id = str(index)
        await _register_session(store, session_id, agent_type=agent, model=model)
        store._db.update_token_usage(session_id, prompt, completion)
    await _register_session(store, "partial-total-only", agent_type="partial", model="high")
    store._db.record_prompt("partial-total-only", [], {"usage": {"total_tokens": 3}})
    result = {row["agent_type"]: row for row in await store.get_agent_usage_stats(range_days=7)}
    assert result["expensive"]["estimated_cost_usd"] == pytest.approx(0.029)
    assert result["expensive"]["total_tokens"] == 124
    assert result["expensive"]["invocation_count"] == 2
    assert result["bulk"]["estimated_cost_usd"] == pytest.approx(0.01)
    assert result["unknown"]["estimated_cost_usd"] is None
    assert result["mixed"]["estimated_cost_usd"] is None
    assert result["partial"]["estimated_cost_usd"] is None
    assert result["freebie"]["estimated_cost_usd"] == result["idle"]["estimated_cost_usd"] == 0


class TestACPAgentMetrics:
    """Tests for the agent metrics aggregation endpoint handler."""

    def test_metrics_empty_store(self, monkeypatch, tmp_path):
        """An empty store returns an empty items list."""
        store = _make_store(tmp_path)

        async def _run_test():
            monkeypatch.setattr(
                "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
                mock.AsyncMock(return_value=store),
            )
            from tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents import (
                get_acp_agent_metrics,
            )

            resp = await get_acp_agent_metrics()
            assert resp.items == []

        _run(_run_test())

    def test_metrics_single_agent_type(self, monkeypatch, tmp_path):
        """One agent type with sessions yields correct aggregated counts."""
        store = _make_store(tmp_path)

        async def _run_test():
            await _register_session(store, "s1", user_id=1, agent_type="coder", model="gpt-4o")
            await _register_session(store, "s2", user_id=2, agent_type="coder", model="gpt-4o")
            await _add_usage(store, "s1", 100, 50)
            await _add_usage(store, "s2", 200, 100)

            monkeypatch.setattr(
                "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
                mock.AsyncMock(return_value=store),
            )
            from tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents import (
                get_acp_agent_metrics,
            )

            resp = await get_acp_agent_metrics()
            assert len(resp.items) == 1
            item = resp.items[0]
            assert item.agent_type == "coder"
            assert item.session_count == 2
            assert item.active_sessions == 2
            assert item.total_prompt_tokens == 300
            assert item.total_completion_tokens == 150
            assert item.total_tokens == 450
            # Each record_prompt stores 2 messages (user + assistant) per call
            assert item.total_messages == 4

        _run(_run_test())

    def test_metrics_multiple_agent_types(self, monkeypatch, tmp_path):
        """Multiple agent types produce separate items sorted by total_tokens desc."""
        store = _make_store(tmp_path)

        async def _run_test():
            await _register_session(store, "s1", agent_type="researcher", model="gpt-4o")
            await _register_session(store, "s2", agent_type="coder", model="gpt-4o")
            await _add_usage(store, "s1", 50, 50)    # 100 total
            await _add_usage(store, "s2", 300, 200)   # 500 total

            monkeypatch.setattr(
                "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
                mock.AsyncMock(return_value=store),
            )
            from tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents import (
                get_acp_agent_metrics,
            )

            resp = await get_acp_agent_metrics()
            assert len(resp.items) == 2
            # Sorted by total_tokens descending
            assert resp.items[0].agent_type == "coder"
            assert resp.items[1].agent_type == "researcher"

        _run(_run_test())

    def test_metrics_includes_closed_sessions_in_count(self, monkeypatch, tmp_path):
        """Closed sessions count toward session_count but not active_sessions."""
        store = _make_store(tmp_path)

        async def _run_test():
            await _register_session(store, "s1", agent_type="coder")
            await _register_session(store, "s2", agent_type="coder")
            await store.close_session("s2")

            monkeypatch.setattr(
                "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
                mock.AsyncMock(return_value=store),
            )
            from tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents import (
                get_acp_agent_metrics,
            )

            resp = await get_acp_agent_metrics()
            assert len(resp.items) == 1
            item = resp.items[0]
            assert item.session_count == 2
            assert item.active_sessions == 1

        _run(_run_test())

    def test_metrics_response_shape(self, monkeypatch, tmp_path):
        """Verify the full response model shape has all expected fields."""
        store = _make_store(tmp_path)

        async def _run_test():
            await _register_session(store, "s1", agent_type="analyst")
            await _add_usage(store, "s1", 10, 5)

            monkeypatch.setattr(
                "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
                mock.AsyncMock(return_value=store),
            )
            from tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents import (
                get_acp_agent_metrics,
            )

            resp = await get_acp_agent_metrics()
            item = resp.items[0]
            # All schema fields present
            assert hasattr(item, "agent_type")
            assert hasattr(item, "session_count")
            assert hasattr(item, "active_sessions")
            assert hasattr(item, "total_prompt_tokens")
            assert hasattr(item, "total_completion_tokens")
            assert hasattr(item, "total_tokens")
            assert hasattr(item, "total_messages")
            assert hasattr(item, "last_used_at")
            assert hasattr(item, "total_estimated_cost_usd")

        _run(_run_test())


# ===========================================================================
# 2b. GET /admin/acp/execution-health/summary
# ===========================================================================


class TestACPExecutionHealthSummary:
    """Tests for the ACP admin execution-health summary endpoint."""

    def test_execution_health_summary_empty_store(self, monkeypatch, tmp_path):
        """An empty ACP store still reports configured retention/redaction posture."""
        store = _make_store(tmp_path)

        async def _run_test():
            monkeypatch.setattr(
                "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
                mock.AsyncMock(return_value=store),
            )
            from tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents import (
                get_acp_execution_health_summary,
            )

            resp = await get_acp_execution_health_summary(range_days=30)

            assert resp.sessions.total == 0
            assert resp.sessions.by_status == {}
            assert resp.failure_buckets.runner_session_failures == 0
            assert resp.failure_buckets.reviewer_rejections == 0
            assert resp.failure_buckets.governance_denials == 0
            assert resp.retention.session_retention_days >= 0
            assert resp.retention.audit_retention_days >= 0
            assert resp.redaction.detail_events_artifacts_redacted_views is True
            assert resp.redaction.diagnostics_sanitized is True
            assert resp.redaction.audit_metadata_sanitized is True

        _run(_run_test())

    def test_execution_health_summary_buckets_failures_and_compatibility(self, monkeypatch, tmp_path):
        """Representative sessions and agents are bucketed without overstating support."""
        store = _make_store(tmp_path)

        async def _fake_agents():
            from tldw_Server_API.app.api.v1.schemas.agent_client_protocol import (
                ACPAgentEntrypointStatus,
                ACPAgentInfo,
            )

            return [
                ACPAgentInfo(
                    type="stub",
                    name="In-repo ACP stub",
                    is_configured=True,
                    support_state="supported_with_caveats",
                    verification_level="stub_smoke_tested",
                    compatibility_notes="Stub protocol evidence only.",
                    entrypoint=ACPAgentEntrypointStatus(
                        profile_key="stub",
                        entrypoint_strategy="native_acp",
                        probe_state="ready_to_probe",
                        primary_blocker=None,
                    ),
                ),
                ACPAgentInfo(
                    type="codex",
                    name="Codex CLI",
                    is_configured=False,
                    support_state="documented_unverified",
                    verification_level="documented_only",
                    compatibility_notes="Live ACP stdio certification is blocked.",
                    entrypoint=ACPAgentEntrypointStatus(
                        profile_key="codex",
                        entrypoint_strategy="documented_candidate",
                        probe_state="blocked",
                        primary_blocker="adapter_required",
                    ),
                ),
            ], "stub"

        async def _run_test():
            await _register_session(store, "s-error", agent_type="stub")
            await _add_usage(store, "s-error", 10, 5)
            store._db.set_session_status("s-error", "error")

            await _register_session(store, "s-review", agent_type="stub")
            await store.record_prompt(
                "s-review",
                [{"role": "user", "content": "review this"}],
                {
                    "role": "assistant",
                    "content": {
                        "reason_code": "reviewer_rejected",
                        "diagnostics": [
                            {"reason_code": "structured_completion_failed"},
                            {"error_type": "sandbox_runtime_error"},
                            {"code": "redaction_applied"},
                        ],
                    },
                },
            )

            await _register_session(store, "s-governance", agent_type="codex")
            await store.record_prompt(
                "s-governance",
                [{"role": "user", "content": "run tool"}],
                {"role": "assistant", "content": {"reason_code": "governance_denied"}},
            )

            monkeypatch.setattr(
                "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
                mock.AsyncMock(return_value=store),
            )
            monkeypatch.setattr(
                "tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents._get_available_agents",
                _fake_agents,
            )

            from tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents import (
                get_acp_execution_health_summary,
            )

            resp = await get_acp_execution_health_summary(range_days=30)

            assert resp.sessions.total == 3
            assert resp.sessions.by_status["error"] == 1
            assert resp.sessions.by_status["active"] == 2
            assert resp.failure_buckets.runner_session_failures == 1
            assert resp.failure_buckets.reviewer_rejections == 1
            assert resp.failure_buckets.governance_denials == 1
            assert resp.failure_buckets.structured_completion_failures == 1
            assert resp.failure_buckets.sandbox_runtime_errors == 1
            assert resp.failure_buckets.retention_redaction_actions == 1
            assert resp.failure_buckets.setup_blockers == 1
            assert resp.setup_health.agent.status == "blocked"
            assert resp.setup_health.agent.evidence_count == 1
            assert resp.setup_health.workspace.status == "unknown"
            assert resp.setup_health.sandbox_runtime.status == "blocked"
            assert resp.compatibility.by_support_state["documented_unverified"] == 1
            assert resp.compatibility.documented_unverified_agents == ["codex"]
            assert resp.compatibility.live_certification_required is True

        _run(_run_test())

    def test_execution_health_summary_uses_streaming_store(self, monkeypatch):
        """The summary does not perform per-session get_session detail loads."""

        class _FakeStore:
            called = False

            async def summarize_execution_health(self, *, since: datetime, agents):
                from tldw_Server_API.app.core.Agent_Client_Protocol.execution_health import summarize_execution_health

                self.called = True
                assert since.tzinfo is not None
                sessions = [
                    SimpleNamespace(
                        session_id="s-batched",
                        status="error",
                        created_at=datetime.now(timezone.utc).isoformat(),
                        last_activity_at=None,
                        workspace_id="workspace-1",
                        mcp_servers=[{"name": "filesystem"}],
                        messages=[],
                    )
                ]
                return summarize_execution_health(sessions=sessions, agents=agents)

            async def get_session(self, session_id: str):  # pragma: no cover - should not be called
                raise AssertionError(f"unexpected per-session load for {session_id}")

        store = _FakeStore()

        async def _run_test():
            monkeypatch.setattr(
                "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
                mock.AsyncMock(return_value=store),
            )
            monkeypatch.setattr(
                "tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents._get_available_agents",
                mock.AsyncMock(return_value=([], None)),
            )

            from tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents import (
                get_acp_execution_health_summary,
            )

            resp = await get_acp_execution_health_summary(range_days=30)

            assert store.called is True
            assert resp.sessions.total == 1
            assert resp.failure_buckets.runner_session_failures == 1
            assert resp.setup_health.workspace.status == "ready"
            assert resp.setup_health.mcp_injection.status == "ready"

        _run(_run_test())

    def test_execution_health_store_loader_paginates_and_loads_messages(self, tmp_path):
        """The store loader exhausts all in-range pages and batch-loads messages."""
        store = _make_store(tmp_path)

        async def _run_test():
            for index in range(3):
                session_id = f"s-page-{index}"
                await _register_session(store, session_id, agent_type="stub")
                await store.record_prompt(
                    session_id,
                    [{"role": "user", "content": "run"}],
                    {"role": "assistant", "content": {"reason_code": "reviewer_rejected"}},
                )

            sessions = await store.list_sessions_with_messages_since(
                since=datetime.now(timezone.utc) - timedelta(days=1),
                page_size=1,
            )

            assert {session.session_id for session in sessions} == {
                "s-page-0",
                "s-page-1",
                "s-page-2",
            }
            assert all(session.messages for session in sessions)

        _run(_run_test())

    def test_execution_health_summary_fails_closed_for_unknown_compatibility_values(self, monkeypatch, tmp_path):
        """Unknown compatibility enums fall back to documented-unverified support."""
        store = _make_store(tmp_path)

        class _FakeAgent:
            type = "legacy"
            name = "Legacy agent"
            is_configured = True
            support_state = "vendor_promised"
            verification_level = "not_checked"
            entrypoint = None

        async def _fake_agents():
            return [_FakeAgent()], "legacy"

        async def _run_test():
            monkeypatch.setattr(
                "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
                mock.AsyncMock(return_value=store),
            )
            monkeypatch.setattr(
                "tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents._get_available_agents",
                _fake_agents,
            )

            from tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents import (
                get_acp_execution_health_summary,
            )

            resp = await get_acp_execution_health_summary(range_days=30)

            assert resp.compatibility.by_support_state["documented_unverified"] == 1
            assert resp.compatibility.documented_unverified_agents == ["legacy"]
            assert resp.compatibility.live_certification_required is True
            assert resp.agents[0].support_state == "documented_unverified"
            assert resp.agents[0].verification_level == "documented_only"

        _run(_run_test())

    def test_execution_health_helpers_fail_closed_and_iterate_deep_payloads(self):
        """Timestamp filtering fails closed and reason extraction is stack based."""
        from tldw_Server_API.app.core.Agent_Client_Protocol.execution_health import (
            collect_reason_codes,
            session_within_range,
        )

        since = datetime.now(timezone.utc) - timedelta(days=1)
        assert session_within_range(
            SimpleNamespace(created_at=None, last_activity_at=None),
            since=since,
        ) is False
        assert session_within_range(
            SimpleNamespace(
                created_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                last_activity_at=None,
            ),
            since=since,
        ) is True
        assert session_within_range(
            SimpleNamespace(
                created_at="not-a-date",
                last_activity_at=datetime.now(timezone.utc).isoformat(),
            ),
            since=since,
        ) is True

        payload: Any = {"reason_code": "structured_completion_failed"}
        for _ in range(1200):
            payload = {"nested": [payload]}

        reasons: set[str] = set()
        collect_reason_codes(payload, reasons)
        assert "structured_completion_failed" in reasons


# ===========================================================================
# 3. PATCH /admin/acp/sessions/{session_id}/budget
# ===========================================================================


class TestACPSessionBudget:
    """Tests for the PATCH budget endpoint handler."""

    def test_set_budget_on_existing_session(self, monkeypatch, tmp_path):
        """Setting a budget returns updated fields."""
        store = _make_store(tmp_path)

        async def _run_test():
            await _register_session(store, "s1")

            monkeypatch.setattr(
                "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
                mock.AsyncMock(return_value=store),
            )
            from tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents import (
                admin_set_session_budget,
            )
            from tldw_Server_API.app.api.v1.schemas.agent_client_protocol import (
                ACPSessionBudgetRequest,
            )

            body = ACPSessionBudgetRequest(token_budget=5000, auto_terminate_at_budget=True)
            resp = await admin_set_session_budget("s1", body)
            assert resp.session_id == "s1"
            assert resp.token_budget == 5000
            assert resp.auto_terminate_at_budget is True
            assert resp.budget_exhausted is False
            assert resp.total_tokens == 0
            assert resp.budget_remaining == 5000

        _run(_run_test())

    def test_set_budget_null_removes_budget(self, monkeypatch, tmp_path):
        """Setting token_budget to None removes the budget (unlimited)."""
        store = _make_store(tmp_path)

        async def _run_test():
            await _register_session(store, "s1", token_budget=1000, auto_terminate=True)

            monkeypatch.setattr(
                "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
                mock.AsyncMock(return_value=store),
            )
            from tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents import (
                admin_set_session_budget,
            )
            from tldw_Server_API.app.api.v1.schemas.agent_client_protocol import (
                ACPSessionBudgetRequest,
            )

            body = ACPSessionBudgetRequest(token_budget=None, auto_terminate_at_budget=False)
            resp = await admin_set_session_budget("s1", body)
            assert resp.token_budget is None
            assert resp.budget_remaining is None

        _run(_run_test())

    def test_set_budget_nonexistent_session_404(self, monkeypatch, tmp_path):
        """Patching budget on a missing session raises 404."""
        store = _make_store(tmp_path)

        async def _run_test():
            monkeypatch.setattr(
                "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
                mock.AsyncMock(return_value=store),
            )
            from tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents import (
                admin_set_session_budget,
            )
            from tldw_Server_API.app.api.v1.schemas.agent_client_protocol import (
                ACPSessionBudgetRequest,
            )
            from fastapi import HTTPException

            body = ACPSessionBudgetRequest(token_budget=1000)
            with pytest.raises(HTTPException) as exc_info:
                await admin_set_session_budget("nonexistent", body)
            assert exc_info.value.status_code == 404

        _run(_run_test())

    def test_budget_remaining_reflects_usage(self, monkeypatch, tmp_path):
        """budget_remaining decreases as tokens are consumed."""
        store = _make_store(tmp_path)

        async def _run_test():
            await _register_session(store, "s1", token_budget=1000, auto_terminate=False)
            await _add_usage(store, "s1", 200, 100)  # 300 total

            monkeypatch.setattr(
                "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
                mock.AsyncMock(return_value=store),
            )
            from tldw_Server_API.app.api.v1.endpoints.admin.admin_acp_agents import (
                admin_set_session_budget,
            )
            from tldw_Server_API.app.api.v1.schemas.agent_client_protocol import (
                ACPSessionBudgetRequest,
            )

            body = ACPSessionBudgetRequest(token_budget=1000, auto_terminate_at_budget=False)
            resp = await admin_set_session_budget("s1", body)
            assert resp.total_tokens == 300
            assert resp.budget_remaining == 700

        _run(_run_test())


# ===========================================================================
# 4. Budget enforcement — check_and_enforce_budget()
# ===========================================================================


class TestBudgetEnforcement:
    """Tests for ACPSessionStore.check_and_enforce_budget()."""

    def test_no_budget_set_returns_false(self, tmp_path):
        """Session with no budget is never terminated."""
        store = _make_store(tmp_path)

        async def _run_test():
            await _register_session(store, "s1", token_budget=None)
            await _add_usage(store, "s1", 999999, 999999)
            terminated = await store.check_and_enforce_budget("s1")
            assert terminated is False

        _run(_run_test())

    def test_under_budget_returns_false(self, tmp_path):
        """Session under budget is not terminated."""
        store = _make_store(tmp_path)

        async def _run_test():
            await _register_session(store, "s1", token_budget=1000, auto_terminate=True)
            await _add_usage(store, "s1", 100, 50)  # 150 total
            terminated = await store.check_and_enforce_budget("s1")
            assert terminated is False
            # Session should still be active
            rec = await store.get_session("s1")
            assert rec.status == "active"

        _run(_run_test())

    def test_at_budget_terminates(self, tmp_path):
        """Session at exactly the budget triggers termination."""
        store = _make_store(tmp_path)

        async def _run_test():
            await _register_session(store, "s1", token_budget=300, auto_terminate=True)
            await _add_usage(store, "s1", 200, 100)  # 300 total == budget
            terminated = await store.check_and_enforce_budget("s1")
            assert terminated is True
            rec = await store.get_session("s1")
            assert rec.status == "closed"
            assert rec.budget_exhausted is True

        _run(_run_test())

    def test_above_budget_terminates(self, tmp_path):
        """Session exceeding budget triggers termination."""
        store = _make_store(tmp_path)

        async def _run_test():
            await _register_session(store, "s1", token_budget=100, auto_terminate=True)
            await _add_usage(store, "s1", 200, 100)  # 300 > 100
            terminated = await store.check_and_enforce_budget("s1")
            assert terminated is True
            rec = await store.get_session("s1")
            assert rec.budget_exhausted is True

        _run(_run_test())

    def test_auto_terminate_disabled_does_not_close(self, tmp_path):
        """Exceeding budget with auto_terminate_at_budget=False does not close."""
        store = _make_store(tmp_path)

        async def _run_test():
            await _register_session(store, "s1", token_budget=100, auto_terminate=False)
            await _add_usage(store, "s1", 200, 100)
            terminated = await store.check_and_enforce_budget("s1")
            assert terminated is False
            rec = await store.get_session("s1")
            assert rec.status == "active"

        _run(_run_test())

    def test_nonexistent_session_returns_false(self, tmp_path):
        """Budget check on a missing session returns False."""
        store = _make_store(tmp_path)

        async def _run_test():
            terminated = await store.check_and_enforce_budget("no-such-session")
            assert terminated is False

        _run(_run_test())

    def test_already_closed_session_not_terminated_again(self, tmp_path):
        """A closed session is not re-terminated."""
        store = _make_store(tmp_path)

        async def _run_test():
            await _register_session(store, "s1", token_budget=100, auto_terminate=True)
            await _add_usage(store, "s1", 200, 100)
            await store.close_session("s1")
            # Already closed; should return False
            terminated = await store.check_and_enforce_budget("s1")
            assert terminated is False

        _run(_run_test())
