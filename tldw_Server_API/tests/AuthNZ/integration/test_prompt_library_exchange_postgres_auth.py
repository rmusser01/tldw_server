"""A PostgreSQL-authenticated user reaches only their own native SQLite Prompt Library."""

from uuid import uuid4

import pytest

from tldw_Server_API.tests.Sync.test_prompt_artifact_exchange import PRODUCT, ROUTE, enroll, reserve


@pytest.mark.integration
@pytest.mark.postgres
def test_postgres_authenticated_accounts_exchange_only_their_own_native_prompts(isolated_test_environment, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import sync
    from tldw_Server_API.tests.AuthNZ.integration.test_mcp_evals_revoked_authnz_jwt import _register_and_login

    client, _ = isolated_test_environment
    # The AuthNZ fixture uses the minimal API registry. Mount the production sync
    # router on the same app and loop so both routes authenticate the actual JWT.
    monkeypatch.setattr(client.app.router, "routes", list(client.app.router.routes))
    client.app.include_router(sync.router, prefix="/api/v1/sync")
    monkeypatch.setenv("SYNC_V2_AT_REST_ENCRYPTION_MODE", "managed_storage")
    monkeypatch.setenv("SYNC_V2_SERVER_TRUSTED_ENABLED", "true")
    first = _register_and_login(client, "library_owner", "Library-Owner-418!")
    second = _register_and_login(client, "library_reader", "Library-Reader-419!")
    client.headers.update({"Authorization": f"Bearer {first}"})
    created = client.post(PRODUCT, json={"name": "Personal library", "keywords": ["Alice"]})
    assert created.is_success, created.text
    binding = reserve(client)
    scope = enroll(client, binding)
    [item] = client.post(f"{ROUTE}/scan", json=scope).json()["items"]
    assert item["id"] == created.json()["uuid"]
    request = {
        **scope,
        "mutation_id": str(uuid4()),
        "expected_head": item["head"],
        "record": {**item["record"], "author": "Updated by enrolled device"},
    }
    accepted = client.put(f"{ROUTE}/items/{item['id']}", json=request)
    assert accepted.is_success, accepted.text
    assert client.get(f"{PRODUCT}/{item['id']}").json()["author"] == "Updated by enrolled device"
    client.headers.update({"Authorization": f"Bearer {second}"})
    assert client.get(f"{PRODUCT}/{item['id']}").status_code == 404
    assert client.get(f"{ROUTE}/readiness", params=binding).status_code == 403
    assert client.put(f"{ROUTE}/items/{item['id']}", json=request).status_code == 403
