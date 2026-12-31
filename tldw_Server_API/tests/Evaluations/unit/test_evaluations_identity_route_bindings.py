from __future__ import annotations

import pytest
from fastapi import Response

from tldw_Server_API.app.api.v1.endpoints.evaluations import (
    evaluations_benchmarks as benchmarks_ep,
)
from tldw_Server_API.app.api.v1.endpoints.evaluations import (
    evaluations_crud as crud_ep,
)
from tldw_Server_API.app.api.v1.endpoints.evaluations import (
    evaluations_datasets as datasets_ep,
)
from tldw_Server_API.app.api.v1.endpoints.evaluations import (
    evaluations_embeddings_abtest as abtest_ep,
)
from tldw_Server_API.app.api.v1.endpoints.evaluations import (
    evaluations_webhooks as webhooks_ep,
)
from tldw_Server_API.app.api.v1.schemas.embeddings_abtest_schemas import (
    EmbeddingsABTestCreateRequest,
)
from tldw_Server_API.app.api.v1.schemas.evaluation_schemas_unified import (
    CreateDatasetRequest,
    WebhookRegistrationRequest,
)
from tldw_Server_API.app.api.v1.utils import evaluations_creation
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Evaluations.identity import EvaluationIdentity


@pytest.mark.unit
def test_benchmark_helper_uses_canonical_string_scope(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, object] = {}

    class _Manager:
        def __init__(self, *, user_id=None, **_kwargs):
            captured["user_id"] = user_id

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.evaluation_manager.EvaluationManager", _Manager)

    identity = EvaluationIdentity(
        user_scope="tenant-user",
        created_by="tenant-user",
        rate_limit_subject="tenant-user",
        webhook_user_id="user_tenant-user",
    )

    benchmarks_ep._get_evaluation_manager_for_user(
        identity
    )

    assert captured["user_id"] == "tenant-user"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_dataset_uses_canonical_identity_for_service_and_idempotency(
    monkeypatch: pytest.MonkeyPatch,
):
    captured: dict[str, object] = {}

    async def keyed(service, kind, key, owner, payload, response, **options):
        captured.update(kind=kind, key=key, owner=owner, options=options)
        return {"id": "ds_identity_1", "name": payload["name"], "created_by": owner, "sample_count": len(payload["samples"])}

    monkeypatch.setattr(datasets_ep, "keyed_create", keyed)

    def _get_service(user_id):
        captured["service_user"] = user_id
        return object()

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.unified_evaluation_service.get_unified_evaluation_service_for_user", _get_service)

    current_user = User(id="tenant-user", username="tenant", email=None, is_active=True)
    payload = CreateDatasetRequest(
        name="new_ds",
        description="for tests",
        samples=[{"input": {"text": "foo"}, "expected": "bar", "metadata": {}}],
        metadata={"k": "v"},
    )

    response = Response()
    result = await datasets_ep.create_dataset(
        payload,
        user_id="super-secret-api-key",
        current_user=current_user,
        idempotency_key="idem-dataset",
        response=response,
    )

    assert result.id == "ds_identity_1"
    assert captured["service_user"] == "tenant-user"
    assert captured["kind"] == "dataset"
    assert captured["key"] == "idem-dataset"
    assert captured["owner"] == "tenant-user"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_embeddings_abtest_uses_canonical_identity_for_storage_and_idempotency(
    monkeypatch: pytest.MonkeyPatch,
):
    captured: dict[str, object] = {}

    class _DB:
        def create_or_get_abtest(self, *, name, config, created_by, idempotency_key, validate_new):
            captured["created_by"] = created_by
            captured["idempotency_key"] = idempotency_key
            return "abtest_identity_1", False

    class _Service:
        def __init__(self):
            self.db = _DB()

    def _get_service(user_id):
        captured["service_user"] = user_id
        return _Service()

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.unified_evaluation_service.get_unified_evaluation_service_for_user", _get_service)
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.embeddings_abtest_service.validate_abtest_policy", lambda cfg, user: None)

    async def _capture_audit(*, user_id, eval_id, name, eval_type):
        captured["audit_user_id"] = user_id
        captured["audit_eval_id"] = eval_id
        captured["audit_name"] = name
        captured["audit_eval_type"] = eval_type

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.audit_adapter.log_evaluation_created_async", _capture_audit)

    current_user = User(id="tenant-user", username="tenant", email=None, is_active=True)
    payload = EmbeddingsABTestCreateRequest.model_validate(
        {
            "name": "identity-check",
            "config": {
                "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
                "media_ids": [],
                "retrieval": {"k": 3, "search_mode": "vector"},
                "queries": [{"text": "hello"}],
                "metric_level": "media",
            },
        }
    )

    response = Response()
    result = await abtest_ep.create_embeddings_abtest(
        payload,
        user_ctx="super-secret-api-key",
        _=None,
        current_user=current_user,
        idempotency_key="idem-abtest",
        response=response,
    )

    assert result.test_id == "abtest_identity_1"
    assert captured["service_user"] == "tenant-user"
    assert captured["created_by"] == "tenant-user"
    assert captured["idempotency_key"] == "idem-abtest"
    assert captured["audit_user_id"] == "tenant-user"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_run_uses_canonical_identity_for_service_and_webhook_owner(
    monkeypatch: pytest.MonkeyPatch,
):
    captured: dict[str, object] = {}
    identity = EvaluationIdentity(
        user_scope="tenant-scope",
        created_by="tenant-created",
        rate_limit_subject="tenant-rate-limit",
        webhook_user_id="user_tenant-scope",
    )

    async def keyed(service, kind, key, owner, payload, response, **options):
        captured.update(kind=kind, key=key, owner=owner, options=options)
        return {"id": "run_identity_1", "eval_id": payload["eval_id"], "target_model": payload["target_model"], "status": "pending", "created": 1700000000}

    monkeypatch.setattr(evaluations_creation, "keyed_create", keyed)
    monkeypatch.setattr(crud_ep, "get_evaluation_identity", lambda _user: identity)

    def _get_service(user_id):
        captured["service_user"] = user_id
        return object()

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.unified_evaluation_service.get_unified_evaluation_service_for_user", _get_service)

    result = await crud_ep.create_run(
        eval_id="eval_identity_1",
        request=crud_ep.CreateRunSimpleRequest(
            target_model="gpt-4o-mini",
            config={"max_workers": 2},
            webhook_url="https://example.com/hook",
        ),
        user_id="super-secret-api-key",
        current_user=User(id=7, username="tenant", email=None, is_active=True),
        idempotency_key="idem-run",
        response=Response(),
    )

    assert result.id == "run_identity_1"
    assert captured["service_user"] == "tenant-scope"
    assert captured["kind"] == "run"
    assert captured["key"] == "idem-run"
    assert captured["owner"] == "tenant-created"
    assert captured["options"]["webhook_user_id"] == "user_tenant-scope"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_register_webhook_uses_canonical_identity_for_manager_scope(
    monkeypatch: pytest.MonkeyPatch,
):
    captured: dict[str, object] = {}
    identity = EvaluationIdentity(
        user_scope="tenant-scope",
        created_by="tenant-created",
        rate_limit_subject="tenant-rate-limit",
        webhook_user_id="user_tenant-scope",
    )

    class _Manager:
        async def register_webhook(self, *, user_id, url, secret, events, retry_count, timeout_seconds):
            captured["register_user_id"] = user_id
            captured["register_url"] = url
            captured["register_events"] = events
            captured["register_retry_count"] = retry_count
            captured["register_timeout_seconds"] = timeout_seconds
            return {
                "webhook_id": 1,
                "url": url,
                "events": [str(event.value if hasattr(event, "value") else event) for event in events],
                "secret": secret,
                "created_at": "2024-01-01T00:00:00",
                "status": "active",
            }

    monkeypatch.setattr(webhooks_ep, "get_evaluation_identity", lambda _user: identity, raising=False)

    def _get_manager(user_id):
        captured["manager_scope"] = user_id
        return _Manager()

    monkeypatch.setattr(webhooks_ep, "_get_webhook_manager_for_user", _get_manager)

    result = await webhooks_ep.register_webhook(
        request=WebhookRegistrationRequest(
            url="https://example.com/webhook",
            events=["evaluation.completed"],
            secret="s" * 32,
        ),
        _user_ctx="super-secret-api-key",
        current_user=User(id=7, username="tenant", email=None, is_active=True),
    )

    assert result.webhook_id == 1
    assert captured["manager_scope"] == "tenant-scope"
    assert captured["register_user_id"] == "user_tenant-scope"
