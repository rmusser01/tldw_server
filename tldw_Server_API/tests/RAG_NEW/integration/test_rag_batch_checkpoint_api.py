import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import check_rate_limit, get_auth_principal
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.main import app as fastapi_app

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _test_mode(monkeypatch):
    monkeypatch.setenv("TEST_MODE", "1")


@pytest.fixture()
def client_with_overrides(monkeypatch, auth_headers):
    async def override_user():
        return User(id=1, username="tester", email=None, is_active=True)

    async def _noop():
        return None

    async def _fake_principal(request: Request) -> AuthPrincipal:  # noqa: ARG001
        return AuthPrincipal(
            kind="service",
            user_id=None,
            api_key_id=None,
            subject="service:rag-batch-checkpoint-test",
            token_type="access",
            jti=None,
            roles=["admin"],
            permissions=["system.logs", "media.read"],
            is_admin=True,
            org_ids=[],
            team_ids=[],
        )

    # Disable RBAC enforcement to avoid DB access
    import tldw_Server_API.app.api.v1.API_Deps.auth_deps as auth_deps
    async def _no_rbac(*args, **kwargs):  # noqa: ARG001
        return None
    monkeypatch.setattr(auth_deps, "enforce_rbac_rate_limit", _no_rbac)

    fastapi_app.dependency_overrides[get_request_user] = override_user
    fastapi_app.dependency_overrides[get_auth_principal] = _fake_principal
    fastapi_app.dependency_overrides[check_rate_limit] = _noop
    # Avoid DB initialization by overriding DB deps to return None
    try:
        from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user as _get_chacha_db
        from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user as _get_media_db
        async def _none_media_db():
            return None
        async def _none_chacha_db():
            return None
        fastapi_app.dependency_overrides[_get_media_db] = _none_media_db
        fastapi_app.dependency_overrides[_get_chacha_db] = _none_chacha_db
    except Exception:
        _ = None

    try:
        # Prefer disabling lifespan to avoid DB/services startup in CI; skip if not supported
        import inspect as _inspect
        if 'lifespan' in _inspect.signature(TestClient.__init__).parameters:
            with TestClient(fastapi_app, headers=auth_headers, raise_server_exceptions=False, lifespan='off') as client:
                yield client
        else:
            with TestClient(fastapi_app, headers=auth_headers, raise_server_exceptions=False) as client:
                yield client
    finally:
        fastapi_app.dependency_overrides.clear()


def _set_checkpoint_dir(monkeypatch, tmp_path):
    import tldw_Server_API.app.core.RAG.rag_service.checkpoint as cp_mod
    monkeypatch.setattr(
        cp_mod.CheckpointManager,
        "DEFAULT_CHECKPOINT_DIR",
        str(tmp_path / "checkpoints"),
    )
    return cp_mod


def test_rag_batch_creates_checkpoint(client_with_overrides, monkeypatch, tmp_path):
    cp_mod = _set_checkpoint_dir(monkeypatch, tmp_path)
    manager = cp_mod.CheckpointManager()

    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    import tldw_Server_API.app.core.RAG.rag_service.unified_pipeline as up

    monkeypatch.setattr(
        rag_ep,
        "_trusted_credential_runtime_scope",
        lambda *args, **kwargs: (1, [7], [11], True),  # noqa: ARG005
    )

    async def fake_pipeline(query: str, **kwargs):  # noqa: ARG001
        return up.UnifiedSearchResult(documents=[], query=query, errors=[])

    monkeypatch.setattr(up, "unified_rag_pipeline", fake_pipeline)

    payload = {"queries": ["alpha", "beta"], "max_concurrent": 2, "enable_checkpoint": True}
    resp = client_with_overrides.post("/api/v1/rag/batch", json=payload)
    assert resp.status_code == 200, resp.text
    data = resp.json()

    checkpoint_id = data.get("checkpoint_id")
    assert checkpoint_id

    loaded = manager.load_by_id(checkpoint_id)
    assert loaded.total_items == 2
    assert loaded.completed_items == 2
    assert loaded.metadata == {
        "credential_scope": {
            "owner_user_id": 1,
            "team_ids": [7],
            "org_ids": [11],
        }
    }
    assert "credential_runtime" not in loaded.config
    assert "trusted_base_url_override" not in loaded.metadata["credential_scope"]
    assert "base_url" not in loaded.metadata["credential_scope"]
    assert "api_key" not in loaded.metadata["credential_scope"]

    indices = [entry.get("query_index") for entry in loaded.results]
    assert sorted(indices) == [0, 1]
    status_map = {entry.get("query_index"): entry.get("status") for entry in loaded.results}
    assert status_map.get(0) == "ok"
    assert status_map.get(1) == "ok"


def test_rag_batch_with_generation_refuses_an_over_quota_user(client_with_overrides, monkeypatch, tmp_path):
    """A batch that generates answers is refused with the 402 before any query runs."""
    from tldw_Server_API.tests.helpers.llm_quota import assert_llm_quota_402, refuse_llm_work

    _set_checkpoint_dir(monkeypatch, tmp_path)
    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    import tldw_Server_API.app.core.RAG.rag_service.unified_pipeline as up

    monkeypatch.setattr(
        rag_ep,
        "_trusted_credential_runtime_scope",
        lambda *args, **kwargs: (1, [7], [11], True),  # noqa: ARG005
    )
    calls: list[str] = []

    async def recording_pipeline(query: str, **kwargs):  # noqa: ARG001
        calls.append(query)
        return up.UnifiedSearchResult(documents=[], query=query, errors=[])

    monkeypatch.setattr(up, "unified_rag_pipeline", recording_pipeline)
    refuse_llm_work(monkeypatch)

    resp = client_with_overrides.post("/api/v1/rag/batch", json={"queries": ["alpha"], "enable_generation": True})

    assert_llm_quota_402(resp)
    assert calls == []


def test_rag_batch_returns_the_rag_query_quota_402_not_a_500(client_with_overrides, monkeypatch, tmp_path):
    """Spec 2's daily RAG query refusal inside the batch handler reaches the client as a 402."""
    _set_checkpoint_dir(monkeypatch, tmp_path)
    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep

    monkeypatch.setattr(
        rag_ep,
        "_trusted_credential_runtime_scope",
        lambda *args, **kwargs: (1, [7], [11], True),  # noqa: ARG005
    )

    async def _rag_queries_blocked(_uid, key):
        return 0 if key == "limits.rag_queries_per_day" else None

    async def _nothing_used_today(_entity, _category):
        return 0.0

    monkeypatch.setattr("tldw_Server_API.app.core.Usage.quota_checks.user_quota", _rag_queries_blocked)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.quota_checks.ledger_used_today", _nothing_used_today)

    resp = client_with_overrides.post("/api/v1/rag/batch", json={"queries": ["alpha"]})

    assert resp.status_code == 402, resp.text
    assert resp.json()["detail"]["category"] == "rag_queries_day"
    assert int(resp.headers["Retry-After"]) >= 1


def test_rag_batch_ownerless_checkpoint_persists_no_credential_scope(
    client_with_overrides,
    monkeypatch,
    tmp_path,
):
    cp_mod = _set_checkpoint_dir(monkeypatch, tmp_path)
    manager = cp_mod.CheckpointManager()

    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    import tldw_Server_API.app.core.RAG.rag_service.unified_pipeline as up

    monkeypatch.setattr(
        rag_ep,
        "_trusted_credential_runtime_scope",
        lambda *args, **kwargs: (None, [], [], False),  # noqa: ARG005
    )

    async def fake_pipeline(query: str, **kwargs):  # noqa: ARG001
        return up.UnifiedSearchResult(documents=[], query=query, errors=[])

    monkeypatch.setattr(up, "unified_rag_pipeline", fake_pipeline)

    response = client_with_overrides.post(
        "/api/v1/rag/batch",
        json={"queries": ["system"], "enable_checkpoint": True},
    )

    assert response.status_code == 200, response.text
    checkpoint = manager.load_by_id(response.json()["checkpoint_id"])
    assert checkpoint.metadata == {}

    # A system credential still searches the fixed user's Notes.
    def after_deletion(owner_id: str) -> str | None:
        return "after-delete" if owner_id == "1" else None

    monkeypatch.setattr(rag_ep, "_notes_deletion_epoch", after_deletion)
    stale = client_with_overrides.post(f"/api/v1/rag/batch/resume/{checkpoint.checkpoint_id}")
    assert stale.status_code == 409, stale.text
    assert "permanent deletion" in stale.json()["detail"]


@pytest.mark.parametrize(
    ("team_ids", "org_ids"),
    [
        ([7], []),
        ([], [11]),
    ],
)
def test_rag_batch_checkpoint_rejects_ownerless_membership_scope(
    client_with_overrides,
    monkeypatch,
    tmp_path,
    team_ids,
    org_ids,
):
    cp_mod = _set_checkpoint_dir(monkeypatch, tmp_path)
    manager = cp_mod.CheckpointManager()

    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep

    monkeypatch.setattr(
        rag_ep,
        "_trusted_credential_runtime_scope",
        lambda *args, **kwargs: (None, team_ids, org_ids, False),  # noqa: ARG005
    )

    response = client_with_overrides.post(
        "/api/v1/rag/batch",
        json={"queries": ["orphan"], "enable_checkpoint": True},
    )

    assert response.status_code == 503
    assert response.json()["detail"]["error_code"] == "credential_scope_revoked"
    assert manager.list_checkpoints() == []


def test_rag_batch_checkpoint_records_errors(client_with_overrides, monkeypatch, tmp_path):
    cp_mod = _set_checkpoint_dir(monkeypatch, tmp_path)
    manager = cp_mod.CheckpointManager()

    import tldw_Server_API.app.core.RAG.rag_service.unified_pipeline as up

    async def fake_pipeline(query: str, **kwargs):  # noqa: ARG001
        if query == "bad":
            raise RuntimeError("boom")
        return up.UnifiedSearchResult(documents=[], query=query, errors=[])

    monkeypatch.setattr(up, "unified_rag_pipeline", fake_pipeline)

    payload = {"queries": ["good", "bad"], "max_concurrent": 2, "enable_checkpoint": True}
    resp = client_with_overrides.post("/api/v1/rag/batch", json=payload)
    assert resp.status_code == 200, resp.text
    data = resp.json()

    assert data.get("total_queries") == 2
    assert data.get("successful") == 1
    assert data.get("failed") == 1

    checkpoint_id = data.get("checkpoint_id")
    assert checkpoint_id

    loaded = manager.load_by_id(checkpoint_id)
    assert loaded.total_items == 2
    assert loaded.completed_items == 2

    status_map = {entry.get("query_index"): entry for entry in loaded.results}
    assert status_map.get(0, {}).get("status") == "ok"
    bad_entry = status_map.get(1)
    assert bad_entry is not None
    assert bad_entry.get("status") == "error"
    assert bad_entry.get("errors") == ["batch_query_failed"]


def _configure_batch_billing_enforcement(monkeypatch, action: str):
    """Enable active billing checks with a deterministic decision for batch RAG queries."""
    from tldw_Server_API.app.api.v1.API_Deps import billing_deps
    from tldw_Server_API.app.core.Billing.enforcement import EnforcementAction, LimitCheckResult

    checked_limits: list[tuple[int, object, int]] = []

    async def _billing_active() -> bool:
        return True

    async def _resolve_org(*_args, **_kwargs) -> int | None:
        return None if action == "no_organization" else 7

    async def _check_limit(org_id, category, *, requested_units):
        checked_limits.append((org_id, category, requested_units))
        return LimitCheckResult(
            category.value, EnforcementAction(action), 9, 10, 90, message="Plan limit", retry_after=75
        )

    monkeypatch.setattr(billing_deps, "billing_checks_active", _billing_active)
    monkeypatch.setattr(billing_deps, "_resolve_org_id", _resolve_org)
    monkeypatch.setattr(billing_deps, "_allow_orgless_billing_access", lambda: False)
    monkeypatch.setattr(billing_deps.get_billing_enforcer(), "check_limit", _check_limit)
    return checked_limits


@pytest.mark.parametrize(
    ("action", "expected_status"),
    [("soft_block", 402), ("hard_block", 429), ("warn", 200), ("no_organization", 403)],
)
def test_batch_billing_decision_precedes_query_execution(client_with_overrides, monkeypatch, action, expected_status):
    """The real billing check charges the batch size and its HTTP decision reaches the caller."""
    from tldw_Server_API.app.core.Billing.enforcement import LimitCategory
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline

    checked_limits = _configure_batch_billing_enforcement(monkeypatch, action)

    calls = []

    async def query_pipeline(query, **kwargs):
        calls.append(query)
        return unified_pipeline.UnifiedSearchResult(documents=[], query=query, errors=[])

    monkeypatch.setattr(unified_pipeline, "unified_rag_pipeline", query_pipeline)
    response = client_with_overrides.post("/api/v1/rag/batch", json={"queries": ["alpha", "beta"]})

    assert response.status_code == expected_status, response.text
    assert checked_limits == ([] if action == "no_organization" else [(7, LimitCategory.RAG_QUERIES_DAY, 2)])
    assert sorted(calls) == (["alpha", "beta"] if expected_status == 200 else [])
    body = response.json()
    if expected_status == 403:
        assert body["detail"] == "An active organization context is required for billing enforcement"
        return
    assert response.headers.get("X-Billing-Limit") == "10"
    assert response.headers.get("X-Billing-Usage") == "9"
    if expected_status == 200:
        assert response.headers["X-Billing-Warning"] == "Plan limit"
        assert (body["total_queries"], body["successful"], body["failed"]) == (2, 2, 0)
        assert [row["query"] for row in body["results"]] == ["alpha", "beta"]
    else:
        assert response.headers["Retry-After"] == "75"
        assert body["detail"] == {
            "error": "limit_exceeded",
            "category": "rag_queries_day",
            "current": 9,
            "limit": 10,
            "message": "Plan limit",
            "upgrade_url": "/billing/plans",
        }


@pytest.mark.parametrize("backend_error", ["http", "runtime"])
def test_batch_execution_fault_is_sanitized(client_with_overrides, monkeypatch, backend_error):
    """A backend error after admission cannot impersonate a public billing or authorization decision."""
    from fastapi import HTTPException
    from loguru import logger

    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline

    private = "private-provider-diagnostic-2622"
    messages = []
    sink = logger.add(
        lambda message: messages.append(str(message)), filter=lambda record: record["name"].endswith("rag_unified")
    )

    async def fail_batch(**kwargs):
        if backend_error == "http":
            raise HTTPException(status_code=403, detail=private, headers={"X-Provider-Diagnostic": private})
        raise RuntimeError(private)

    monkeypatch.setattr(unified_pipeline, "unified_batch_pipeline", fail_batch)
    try:
        response = client_with_overrides.post("/api/v1/rag/batch", json={"queries": ["alpha"]})
    finally:
        logger.remove(sink)
    assert response.status_code == 500
    assert response.json()["detail"] == "Batch search failed due to an internal error."
    assert "X-Provider-Diagnostic" not in response.headers
    assert all(private not in message for message in messages)


def test_invalid_batch_is_rejected_before_admission(client_with_overrides, monkeypatch):
    """FastAPI retains the field-specific validation response for an empty query list."""
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.api.v1.API_Deps import billing_deps

    billing = AsyncMock()
    monkeypatch.setattr(billing_deps, "billing_checks_active", billing)
    response = client_with_overrides.post("/api/v1/rag/batch", json={"queries": []})
    assert response.status_code == 422
    assert any(error["loc"][-1] == "queries" for error in response.json()["detail"])
    billing.assert_not_awaited()
