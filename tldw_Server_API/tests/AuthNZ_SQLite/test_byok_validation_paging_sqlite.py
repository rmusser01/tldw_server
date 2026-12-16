"""BYOK validation paging and admission with real scoped rows and no provider calls."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Provider_Credentials.repos.org_provider_secrets_repo import AuthnzOrgProviderSecretsRepo
from tldw_Server_API.app.core.Provider_Credentials.repos.user_provider_secrets_repo import AuthnzUserProviderSecretsRepo
from tldw_Server_API.app.core.Provider_Credentials.user_provider_secrets import ProviderCredentialAliasConflictError
from tldw_Server_API.app.services import admin_byok_validation_jobs_worker as worker
from tldw_Server_API.tests.AuthNZ_SQLite.test_byok_endpoints_sqlite import _setup_byok_sqlite
from tldw_Server_API.tests.AuthNZ_SQLite.test_provider_scope_resolution_sqlite import (
    _execute,
    _insert_secret,
    seed_scope_state,
)


async def exercise_validation_scope(pool, monkeypatch):
    """Run the same scope, precedence and metadata checks on both database engines."""
    state = await seed_scope_state(pool)
    other = await seed_scope_state(pool)
    for kind in ("org", "team", "user"):
        await _insert_secret(state, kind, "oai")
        await _insert_secret(other, kind, "openai")
        await _insert_secret(state, kind, "anthropic")
    await _insert_secret(state, "org", "openai", revoked=True)
    await _insert_secret(state, "user", "openai")
    shared = AuthnzOrgProviderSecretsRepo(pool)
    user = AuthnzUserProviderSecretsRepo(pool)
    monkeypatch.setattr(worker.admin_byok_service, "get_shared_byok_repo", AsyncMock(return_value=shared))
    monkeypatch.setattr(worker.admin_byok_service, "get_user_byok_repo", AsyncMock(return_value=user))
    monkeypatch.setattr(worker, "loads_envelope", lambda blob: blob)
    monkeypatch.setattr(worker, "decrypt_byok_payload", lambda blob: {"api_key": blob})
    monkeypatch.setattr(worker, "_VALIDATION_PAGE_SIZE", 1, raising=False)

    run = {"org_id": state["org"], "provider": "openai"}
    result = await worker.load_default_validation_candidates(run)
    assert [(c["provider"], c["source"], c["api_key"]) for c in result.candidates] == [
        ("openai", "shared", "private-oai"),
        ("openai", "user", "private-openai"),
    ]
    assert result.candidates[0]["scope_id"] == state["team"]
    assert result.candidates[1]["user_id"] == state["user"]
    assert result.error_count == 0
    await _execute(
        pool,
        "UPDATE org_members SET status = 'inactive' WHERE org_id = ? AND user_id = ?",
        state["org"],
        state["user"],
        membership_fixture=True,
    )
    scoped = await worker.load_default_validation_candidates(run)
    assert [c["source"] for c in scoped.candidates] == ["shared"]
    # Global runs include all existing users, including those with inactive memberships.
    global_run = await worker.load_default_validation_candidates({})
    assert len(global_run.candidates) == 8
    assert {c["user_id"] for c in global_run.candidates if c["source"] == "user"} == {
        state["user"], other["user"]
    }
    metadata = await shared.list_secrets() + await user.list_secrets_for_user(state["user"])
    assert metadata and all("encrypted_blob" not in row for row in metadata)

    # Mixed-case canonical duplicates can be separated by unrelated raw spellings.
    await _insert_secret(state, "team", " ANTHROPIC\t")
    await _insert_secret(state, "team", "another-provider")
    for selector in (None, "anthropic"):
        with pytest.raises(ProviderCredentialAliasConflictError):
            await worker.load_default_validation_candidates({"org_id": state["org"], "provider": selector})

    await _insert_secret(state, "org", "aws-bedrock")
    await _insert_secret(state, "org", "amazon-bedrock")
    with pytest.raises(ProviderCredentialAliasConflictError):
        await worker.load_default_validation_candidates({"org_id": state["org"], "provider": "bedrock"})
    await _insert_secret(state, "org", "bedrock")
    resolved = await worker.load_default_validation_candidates({"org_id": state["org"], "provider": "bedrock"})
    assert [c["api_key"] for c in resolved.candidates] == ["private-bedrock"]


@pytest.mark.asyncio
async def test_validation_scope_sqlite(tmp_path, monkeypatch):
    pool = (await _setup_byok_sqlite(tmp_path, monkeypatch))["pool"]
    await exercise_validation_scope(pool, monkeypatch)


@pytest.mark.asyncio
async def test_sparse_sweep_pages_and_decrypts_on_demand(tmp_path, monkeypatch):
    """Hundreds of unrelated principals should never cause hundreds of reads."""
    pool = (await _setup_byok_sqlite(tmp_path, monkeypatch))["pool"]
    state = await seed_scope_state(pool)
    await pool.execute(
        """
        WITH RECURSIVE series(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM series WHERE i<400)
        INSERT INTO teams (org_id, name) SELECT ?, 'batch-' || i FROM series
        """,
        state["org"],
    )
    await pool.execute(
        """
        INSERT INTO org_provider_secrets (scope_type, scope_id, provider, encrypted_blob, created_at, updated_at)
        SELECT 'team', id, CASE WHEN id % 10 = 0 THEN 'openai' ELSE 'anthropic' END,
            'synthetic-' || id, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
        FROM teams WHERE org_id = ? AND name LIKE 'batch-%'
        """,
        state["org"],
    )
    await _insert_secret(state, "user", "openai")
    await _insert_secret(state, "user", "anthropic")
    calls = []
    decryptions = []
    reads = []
    real_fetch = pool.fetchall

    async def record_read(query, *params):
        rows = await real_fetch(query, *params)
        if "provider_secrets" in query:
            reads.append(len(rows))
        return rows

    def decrypt(blob):
        decryptions.append(blob)
        return {"api_key": blob}

    async def validate(**kwargs):
        calls.append((kwargs["provider"], len(decryptions), len(reads)))
        await asyncio.sleep(0)

    monkeypatch.setattr(pool, "fetchall", record_read)
    monkeypatch.setattr(worker, "loads_envelope", lambda blob: blob)
    monkeypatch.setattr(worker, "decrypt_byok_payload", decrypt)
    monkeypatch.setattr(worker, "_VALIDATION_PAGE_SIZE", 10, raising=False)
    repo = AsyncMock()
    repo.get_run.return_value = {"org_id": state["org"], "provider": "openai"}
    result = await worker.handle_byok_validation_job(
        {"payload": {"run_id": "sparse"}}, repo=repo, test_provider_credentials_fn=validate
    )
    assert result["keys_checked"] == result["valid_count"] == len(set(decryptions)) == 41
    assert result["invalid_count"] == result["error_count"] == 0
    assert {provider for provider, _, _ in calls} == {"openai"}
    assert calls[0][1] <= 8
    assert calls[0][2] <= 2
    assert max(reads) <= 10 and sum(reads) == 41 and len(reads) <= 6
    assert "synthetic-" not in repr(result)
