"""Exercise mounted RAG billing with two active memberships and resumable queries."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import (
    ChaCha_Notes_DB_Deps,
    DB_Deps,
    Prompts_DB_Deps,
    auth_deps,
    billing_deps,
)
from tldw_Server_API.app.api.v1.endpoints import rag_unified as endpoint
from tldw_Server_API.app.core.AuthNZ import orgs_teams
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Billing.enforcement import EnforcementAction, LimitCheckResult
from tldw_Server_API.app.core.DB_Management import Resource_Daily_Ledger as ledger
from tldw_Server_API.app.core.RAG.rag_service import checkpoint, unified_pipeline

pytestmark = pytest.mark.integration


@pytest.fixture
def billing(monkeypatch, tmp_path):
    """Use the real admission resolver, request dependencies and checkpoint persistence."""
    app = FastAPI()
    app.include_router(endpoint.router)
    principal = AuthPrincipal(kind="user", user_id=1, org_ids=[11, 22], active_org_id=22, permissions=["media.read"])
    state = SimpleNamespace(active=True, calls=[], checks=[], memberships=[], charges={}, limit=10, principal=principal)

    async def identity(request: Request):
        request.state.org_ids = [11, 22]
        return principal

    app.dependency_overrides[auth_deps.get_auth_principal] = identity
    app.dependency_overrides[endpoint.get_request_user] = lambda: User(id=1, username="tester")
    for dep in [
        endpoint.check_rate_limit,
        endpoint.get_media_db_for_user,
        endpoint.get_chacha_db_for_user,
        endpoint.get_prompts_db_for_user,
    ]:
        app.dependency_overrides[dep] = lambda: None
    monkeypatch.setattr(auth_deps, "enforce_rbac_rate_limit", AsyncMock(return_value=None))
    monkeypatch.setattr(checkpoint.CheckpointManager, "DEFAULT_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setattr(DB_Deps, "managed_media_db_for_owner", lambda uid: nullcontext(None))
    monkeypatch.setattr(ChaCha_Notes_DB_Deps, "get_chacha_db_for_owner", AsyncMock(return_value=None))
    monkeypatch.setattr(Prompts_DB_Deps, "get_prompts_db_for_user", AsyncMock(return_value=None))
    rows = [{"org_id": org, "status": "active"} for org in principal.org_ids]
    monkeypatch.setattr(orgs_teams, "list_org_memberships_for_user", AsyncMock(return_value=rows))

    async def active():
        return state.active

    async def member(repo, org_id, user_id):
        state.memberships.append((org_id, user_id))
        return next((row for row in rows if row["org_id"] == org_id), None)

    async def check(org_id, category, *, requested_units):
        state.checks.append((org_id, requested_units))
        action = EnforcementAction.ALLOW if requested_units <= state.limit else EnforcementAction.HARD_BLOCK
        return LimitCheckResult(category.value, action, 0, state.limit, 0, retry_after=60)

    async def add(self, entry):
        key = (entry.entity_scope, entry.entity_value, entry.op_id)
        inserted = key not in state.charges
        state.charges.setdefault(key, entry.units)
        return inserted

    monkeypatch.setattr(billing_deps, "billing_checks_active", active)
    monkeypatch.setattr(billing_deps, "get_db_pool", AsyncMock(return_value=None))
    monkeypatch.setattr(billing_deps.AuthnzOrgsTeamsRepo, "get_org_member", member)
    monkeypatch.setattr(billing_deps.AuthnzOrgsTeamsRepo, "list_org_memberships_for_user", AsyncMock(return_value=rows))
    monkeypatch.setattr(billing_deps, "get_billing_enforcer", lambda: SimpleNamespace(check_limit=check))
    monkeypatch.setattr(ledger.ResourceDailyLedger, "initialize", AsyncMock(return_value=None))
    monkeypatch.setattr(ledger.ResourceDailyLedger, "add", add)

    # Exercise the real simple_search wrapper and stop at the retrieval boundary.
    async def retrieve(config):
        return unified_pipeline.UnifiedSearchResult(query=config.request.query, documents=[], errors=[])

    monkeypatch.setattr(unified_pipeline, "run_rag_pipeline", retrieve)

    async def run(*, queries, on_query_done=None, query_indices=None, **kwargs):
        indices = list(range(len(queries))) if query_indices is None else query_indices
        state.calls.append(indices)
        results = [unified_pipeline.UnifiedSearchResult(query=q, documents=[], errors=[]) for q in queries]
        if getattr(state, "interrupt", False):
            state.interrupt = False
            await on_query_done(indices[1], queries[1], results[1], None)
            raise RuntimeError("interrupted after completing one item")
        return results

    monkeypatch.setattr(unified_pipeline, "unified_batch_pipeline", run)
    with TestClient(app) as state.client:
        yield state


def _units(state, scope, value):
    return sum(units for (kind, owner, _), units in state.charges.items() if (kind, owner) == (scope, str(value)))


@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize("path,header,org", [("", None, 22), ("", "11", 11), ("&org_id=22", "11", 22)])
def test_single_query_uses_verified_organization_once(billing, active, path, header, org):
    billing.active = active
    headers = {"X-TLDW-Org-Id": header} if header else {}
    response = billing.client.get("/api/v1/rag/simple?query=sample" + path, headers=headers)
    assert response.status_code == 200, response.text
    assert billing.memberships == [(org, 1)]
    assert billing.checks == ([(org, 1)] if active else [])
    assert _units(billing, "org", org) == _units(billing, "user", 1) == 1
    assert _units(billing, "org", 33 - org) == 0


def test_batch_query_selector_beats_header_and_first_membership(billing):
    response = billing.client.post(
        "/api/v1/rag/batch?org_id=22", headers={"X-TLDW-Org-Id": "11"}, json={"queries": ["a", "b"]}
    )
    assert response.status_code == 200, response.text
    assert billing.checks == [(22, 2)]
    assert billing.memberships == [(22, 1)]
    assert _units(billing, "org", 22) == _units(billing, "user", 1) == 2
    assert _units(billing, "org", 11) == 0


def test_interrupted_batch_admits_and_charges_only_unfinished_indices(billing):
    billing.interrupt = True
    first = billing.client.post(
        "/api/v1/rag/batch?org_id=22", json={"queries": ["a", "b", "c"], "enable_checkpoint": True}
    )
    assert first.status_code == 500, first.text
    assert _units(billing, "org", 22) == _units(billing, "user", 1) == 1
    manager = checkpoint.CheckpointManager()
    (saved,) = manager.list_checkpoints("rag_batch")
    path = f"/api/v1/rag/batch/resume/{saved.checkpoint_id}"
    billing.principal.active_org_id = 11
    billing.limit = 1
    denied = billing.client.post(path)
    assert denied.status_code == 429, denied.text
    assert denied.headers["Retry-After"] == "60"
    assert billing.calls == [[0, 1, 2]]
    assert billing.checks == [(22, 3), (22, 2)]
    billing.limit = 2
    resumed = billing.client.post(path)
    assert resumed.status_code == 200, resumed.text
    replay = billing.client.post(path)
    assert replay.status_code == 200, replay.text
    assert billing.calls == [[0, 1, 2], [0, 2]]
    assert billing.checks == [(22, 3), (22, 2), (22, 2)]
    assert _units(billing, "org", 22) == _units(billing, "user", 1) == 3
    assert _units(billing, "org", 11) == 0


def test_saved_orgless_context_does_not_bill_a_later_membership(billing, monkeypatch):
    """The explicit absence of an organization must survive a change in membership."""
    billing.active = False
    billing.interrupt = True
    billing.principal.active_org_id = None
    with monkeypatch.context() as patch:
        patch.setattr(billing_deps.AuthnzOrgsTeamsRepo, "list_org_memberships_for_user", AsyncMock(return_value=[]))
        first = billing.client.post("/api/v1/rag/batch", json={"queries": ["a", "b"], "enable_checkpoint": True})
    assert first.status_code == 500
    (saved,) = checkpoint.CheckpointManager().list_checkpoints("rag_batch")
    billing.principal.active_org_id = 22
    path = f"/api/v1/rag/batch/resume/{saved.checkpoint_id}"
    assert billing.client.post(path).status_code == 200
    assert _units(billing, "user", 1) == 2
    assert _units(billing, "org", 22) == 0
    assert _units(billing, "org", 11) == 0


def test_organization_cannot_be_changed_at_resume(billing):
    billing.interrupt = True
    billing.client.post("/api/v1/rag/batch?org_id=22", json={"queries": ["a", "b"], "enable_checkpoint": True})
    (saved,) = checkpoint.CheckpointManager().list_checkpoints("rag_batch")
    path = f"/api/v1/rag/batch/resume/{saved.checkpoint_id}"
    denied = billing.client.post(path, headers={"X-TLDW-Org-Id": "11"})
    assert denied.status_code == 403
    assert billing.calls == [[0, 1]]
    assert _units(billing, "org", 11) == 0


def test_disabled_plan_does_not_bill_an_unverified_selector(billing):
    billing.active = False
    response = billing.client.get("/api/v1/rag/simple?query=sample&org_id=99")
    assert response.status_code == 200
    assert _units(billing, "user", 1) == 1
    assert not any(scope == "org" for scope, _, _ in billing.charges)


def test_resume_checks_user_allowance_for_remaining_indices(billing, monkeypatch):
    from tldw_Server_API.app.api.v1.API_Deps import usage_quota_deps
    from tldw_Server_API.app.core.Usage.quota_checks import QuotaDecision

    billing.interrupt = True
    billing.client.post("/api/v1/rag/batch?org_id=22", json={"queries": ["a", "b", "c"], "enable_checkpoint": True})
    (saved,) = checkpoint.CheckpointManager().list_checkpoints("rag_batch")
    decision = AsyncMock(return_value=QuotaDecision(allowed=False, used=1, limit=2))
    monkeypatch.setattr(usage_quota_deps, "rag_queries_decision", decision)
    denied = billing.client.post(f"/api/v1/rag/batch/resume/{saved.checkpoint_id}")
    assert denied.status_code == 402
    decision.assert_awaited_once_with(1, 2)
    assert billing.calls == [[0, 1, 2]]
    assert _units(billing, "user", 1) == 1
