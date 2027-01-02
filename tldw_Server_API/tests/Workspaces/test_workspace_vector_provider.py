"""Strict workspace route resolution and one-shot embedding dispatch."""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from tldw_Server_API.app.core import config, http_client
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Embeddings import provider_runtime, rate_limiter
from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import get_embedding_config
from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as overrides
from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space
from tldw_Server_API.app.core.Usage.llm_call_context import llm_call_context
from tldw_Server_API.app.core.Workspaces import vector_provider as vp
from tldw_Server_API.tests.AuthNZ.conftest import isolated_test_environment  # noqa: F401 -- pytest discovers the imported fixture in this module

pytestmark = pytest.mark.asyncio
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@pytest.fixture
def owner() -> AuthPrincipal:
    """A non-admin worker identity."""
    return AuthPrincipal(kind="user", user_id=41)


@pytest.fixture
def local_settings(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Use the production config builder without a real provider or secrets."""
    settings = {
        "embedding_provider": "local_api",
        "embedding_model": MODEL,
        "embedding_api_url": "https://deployment.invalid/embed",
        "embedding_api_key": "fixture-only",
    }
    monkeypatch.setitem(config.settings, "EMBEDDING_CONFIG", settings)
    return settings


@pytest.fixture
def deployment(local_settings, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Control policy without relying on process-global cached overrides."""
    monkeypatch.setattr(overrides, "refresh_llm_provider_overrides", AsyncMock(return_value={}))
    monkeypatch.setattr(
        overrides,
        "capture_provider_override_call_snapshot",
        lambda p: overrides.ProviderOverrideCallSnapshot(
            p, overrides.refresh_llm_provider_overrides.return_value.get(p)
        ),
    )
    monkeypatch.setattr(rate_limiter, "_rg_embeddings_enabled", lambda: False)
    return local_settings


@pytest.fixture
def post(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Stop only at the shared HTTP transport."""
    send = AsyncMock(return_value=httpx.Response(200, json={"embeddings": [[1.0] * 384]}))
    monkeypatch.setattr(http_client, "afetch", send)
    return send


async def test_route_matches_retrieval_without_probing(owner, deployment, post):
    """Only a confirmed batch may call the resolved deployment."""
    route = await vp.resolve_approved_route(owner)
    assert route.space == resolve_vector_space(get_embedding_config(), "local_api", MODEL, 384)
    assert route == await vp.resolve_approved_route(owner)
    assert deployment["embedding_api_url"] not in repr(route)
    assert deployment["embedding_api_key"] not in repr(route)
    post.assert_not_awaited()


@pytest.mark.parametrize(
    "field,changed",
    [
        ("embedding_api_key", "rotated-fixture"),
        ("embedding_api_key", ""),
        ("embedding_api_url", "https://moved.invalid/embed"),
    ],
)
async def test_drift_blocks_dispatch(owner, deployment, post, field, changed):
    """The same model and safe label cannot authorize another route."""
    route = await vp.resolve_approved_route(owner)
    deployment[field] = changed
    current = await vp.resolve_approved_route(owner)
    assert route != current
    assert route.revision != current.revision
    with pytest.raises(RuntimeError, match="vector_route_changed"):
        await vp.embed_approved_batch(route, ["sample"], before_send=AsyncMock())
    post.assert_not_awaited()


async def test_live_override_changes_require_reconfirmation(owner, deployment, post):
    """Even an allowed model may have a new policy revision."""
    route = await vp.resolve_approved_route(owner)
    overrides.refresh_llm_provider_overrides.return_value["local_api"] = overrides.LLMProviderOverride(
        "local_api", allowed_models=[MODEL]
    )
    assert route != await vp.resolve_approved_route(owner)
    with pytest.raises(RuntimeError, match="vector_route_changed"):
        await vp.embed_approved_batch(route, ["sample"], before_send=AsyncMock())
    post.assert_not_awaited()


@pytest.mark.parametrize(
    "policy",
    [
        {"is_enabled": False},
        {"allowed_models": ["other"]},
        {"denied_models": [MODEL]},
        {"credentials_invalid": True},
        {"config": {"base_url": "https://override.invalid"}},
    ],
)
async def test_cannot_bypass_override(owner, deployment, post, policy):
    """Deny unsupported overrides instead of silently ignoring them."""
    overrides.refresh_llm_provider_overrides.return_value["local_api"] = overrides.LLMProviderOverride(
        "local_api", **policy
    )
    with pytest.raises(RuntimeError, match="vector_route_unavailable"):
        await vp.resolve_approved_route(owner)
    post.assert_not_awaited()


async def test_unavailable_overrides_stop_existing_route(owner, deployment, post):
    """An old healthy snapshot cannot mask an override store outage."""
    route = await vp.resolve_approved_route(owner)
    overrides.refresh_llm_provider_overrides.side_effect = OSError("private detail")
    with pytest.raises(RuntimeError, match="^vector_route_unavailable$"):
        await vp.embed_approved_batch(route, ["sample"], before_send=AsyncMock())
    post.assert_not_awaited()


async def test_scope_and_operator_policy(owner, deployment, post, monkeypatch):
    """Bind owner and disallow a changed operator policy, including for admin."""
    route = await vp.resolve_approved_route(owner)
    assert route != await vp.resolve_approved_route(AuthPrincipal(kind="api_key", user_id=42))
    monkeypatch.setitem(config.settings, "ALLOWED_EMBEDDING_PROVIDERS", ["openai"])
    with pytest.raises(RuntimeError, match="vector_route_unavailable"):
        await vp.resolve_approved_route(owner.model_copy(update={"is_admin": True}))
    post.assert_not_awaited()


@pytest.mark.parametrize(
    "changes",
    [
        {"embedding_provider": "openai"},
        {"embedding_model": "unknown-width"},
        {"embedding_api_url": ""},
        {"embedding_api_url": "https://private.invalid/?token=fixture"},
        {"embedding_dimension": 4097},
        {"embedding_dimension": True},
        {"embedding_dimension": 1536},
    ],
)
async def test_unknown_or_inconsistent_route(owner, deployment, post, changes):
    """No guesses, billable dimension probes or unapproved credentials."""
    deployment.update(changes)
    with pytest.raises(RuntimeError, match="^vector_route_unavailable$"):
        await vp.resolve_approved_route(owner)
    post.assert_not_awaited()


async def test_strict_single_batch(owner, deployment, post, monkeypatch):
    """Repeated input makes a fresh request, with no lookup or shared cache."""
    cache = AsyncMock()
    monkeypatch.setattr(provider_runtime, "embedding_cache", cache)
    route = await vp.resolve_approved_route(owner)
    for _ in range(2):
        assert await vp.embed_approved_batch(route, ["sample"], before_send=AsyncMock()) == [[1.0] * 384]
    assert post.await_count == 2
    args = post.await_args.kwargs
    assert args["url"] == deployment["embedding_api_url"]
    assert args["headers"]["Authorization"] == "Bearer fixture-only"
    assert args["json"] == {"texts": ["sample"], "model": MODEL}
    assert args["retry"].attempts == 1
    assert args["allow_redirects"] is False
    assert args["sensitive_observability"] is True
    assert not cache.mock_calls


async def test_default_egress_policy_reaches_the_configured_loopback_server(owner, deployment, monkeypatch):
    """Without a stubbed transport: the shipped policy blocks private addresses and this port."""
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "true")
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWED_PORTS", "80,443,8080")
    requests = []

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        length = next(int(line.split(b":")[1]) for line in head.lower().split(b"\r\n") if b"content-length" in line)
        requests.append(json.loads(await reader.readexactly(length)))
        body = json.dumps({"embeddings": [[1.0] * 384]}).encode()
        writer.write(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    async with server:
        deployment["embedding_api_url"] = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/embed"
        route = await vp.resolve_approved_route(owner)
        assert await vp.embed_approved_batch(route, ["sample"], before_send=AsyncMock()) == [[1.0] * 384]
    assert requests == [{"texts": ["sample"], "model": MODEL}]


async def test_denied_destination_is_refused_before_any_request(owner, deployment, monkeypatch):
    """The real egress policy denies it, so the caller must not warn about a charge."""
    monkeypatch.setenv("EGRESS_DENYLIST", "127.0.0.1")
    arrivals = []
    server = await asyncio.start_server(lambda *stream: arrivals.append(stream), "127.0.0.1", 0)
    async with server:
        deployment["embedding_api_url"] = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/embed"
        route = await vp.resolve_approved_route(owner)
        with pytest.raises(vp.VectorRequestRefused, match="^vector_request_refused$") as refused:
            await vp.embed_approved_batch(route, ["sample"], before_send=AsyncMock())
    assert refused.value.__context__ is None
    assert not arrivals


@pytest.mark.parametrize("status,vector", [(307, [1] * 384), (429, []), (503, []), (200, [1]), (200, [0] * 384)])
async def test_no_retry_or_fallback(owner, deployment, post, status, vector):
    """Refuse redirects and malformed replies, even with valid-looking bodies."""
    route = await vp.resolve_approved_route(owner)
    post.return_value = httpx.Response(
        status, headers={"Location": "https://other.invalid/"}, json={"embeddings": [vector]}
    )
    with pytest.raises(RuntimeError, match="^vector_provider_failed$"):
        await vp.embed_approved_batch(route, ["sample"], before_send=AsyncMock())
    post.assert_awaited_once()


async def test_lower_limits(owner, deployment, post, monkeypatch):
    """Model and runtime ceilings are checked before dispatch."""
    monkeypatch.setattr(provider_runtime, "MAX_BATCH_SIZE", 1)
    monkeypatch.setattr(provider_runtime, "REQUEST_TIMEOUT", 4)
    monkeypatch.setitem(config.settings, "EMBEDDING_MODEL_MAX_TOKENS", {MODEL: 4})
    route = await vp.resolve_approved_route(owner)
    assert (route.max_batch_chunks, route.max_batch_bytes, route.timeout_seconds) == (1, 131072, 4.0)
    route.validate_text("abcd")
    with pytest.raises(ValueError):
        route.validate_text("abcde")
    with pytest.raises(ValueError):
        await vp.embed_approved_batch(route, ["a", "b"], before_send=AsyncMock())
    post.assert_not_awaited()


@pytest.mark.parametrize(
    "model,configured,limit",
    [
        (MODEL, None, 254),
        (MODEL, 8192, 254),
        ("unrecognized", None, 512),
        ("unrecognized", 100, 100),
        ("unrecognized", 8192, 8192),
        ("unrecognized", 100000, 32768),
    ],
)
async def test_chunk_window_follows_the_model_then_the_operator(owner, deployment, monkeypatch, model, configured, limit):
    """Only an explicit entry can raise the generic default, and never a recognized model's own window."""
    deployment.update(embedding_model=model, embedding_dimension=384)
    monkeypatch.setitem(
        config.settings, "EMBEDDING_MODEL_MAX_TOKENS", {} if configured is None else {f"local_api:{model}": configured}
    )
    route = await vp.resolve_approved_route(owner)
    route.validate_text("a" * limit)
    with pytest.raises(ValueError, match="^vector_chunk_too_long$"):
        route.validate_text("a" * (limit + 1))


async def test_polled_read_does_not_reload_the_policy(owner, deployment):
    """Status can be polled for every open page. Only an authorization pays for a fresh policy read."""
    refreshed = overrides.refresh_llm_provider_overrides
    cached = await vp.resolve_approved_route(owner, refresh=False)
    refreshed.assert_not_awaited()
    assert await vp.resolve_approved_route(owner) == cached
    refreshed.assert_awaited_once_with(force=True)


async def test_quota_denied_or_unavailable(owner, deployment, post, monkeypatch):
    """A worker uses the owner's token budget and fails closed on quota errors."""
    monkeypatch.setattr(rate_limiter, "_rg_embeddings_enabled", lambda: True)
    gov = AsyncMock()
    gov.reserve.return_value = (SimpleNamespace(allowed=False), None)
    monkeypatch.setattr(rate_limiter, "_get_embeddings_rg_governor", AsyncMock(return_value=gov))
    route = await vp.resolve_approved_route(owner)
    with pytest.raises(RuntimeError, match="vector_quota_exceeded"):
        await vp.embed_approved_batch(route, ["abcd"], before_send=AsyncMock())
    request = gov.reserve.await_args.args[0]
    assert request.entity == "user:41"
    assert request.categories["tokens"]["units"] >= 4
    gov.reserve.side_effect = OSError("private detail")
    with pytest.raises(RuntimeError, match="^vector_quota_unavailable$"):
        await vp.embed_approved_batch(route, ["abcd"], before_send=AsyncMock())
    post.assert_not_awaited()


async def test_concurrent_batches_share_deployment_quota(owner, deployment, post, monkeypatch):
    """Only one worker can spend the last available request across owners."""
    governor = rate_limiter.MemoryResourceGovernor(
        policies={"test.vector": {"requests": {"rpm": 1, "burst": 1.0}, "scopes": ["global"]}},
        time_source=lambda: 1.0,
    )
    monkeypatch.setenv("RG_EMBEDDINGS_POLICY_ID", "test.vector")
    monkeypatch.setattr(rate_limiter, "_rg_embeddings_enabled", lambda: True)
    monkeypatch.setattr(rate_limiter, "_get_embeddings_rg_governor", AsyncMock(return_value=governor))
    routes = [await vp.resolve_approved_route(owner.model_copy(update={"user_id": i})) for i in (41, 42)]
    guard = AsyncMock()
    results = await asyncio.gather(
        *(vp.embed_approved_batch(route, ["test"], before_send=guard) for route in routes),
        return_exceptions=True,
    )
    assert sum(isinstance(result, list) for result in results) == 1
    assert any(isinstance(result, RuntimeError) and str(result) == "vector_quota_exceeded" for result in results)
    guard.assert_awaited_once()
    post.assert_awaited_once()


async def test_deployment_revision_requires_compatible_transport(deployment, post):
    """Worker presence cannot advertise a different destination or credential."""
    original = vp.embedding_deployment_revision()
    deployment["embedding_api_url"] = "https://another.invalid/embed"
    changed = vp.embedding_deployment_revision()
    assert changed != original
    deployment["embedding_api_key"] = "rotated"
    assert vp.embedding_deployment_revision() != changed
    deployment["embedding_provider"] = "openai"
    with pytest.raises(RuntimeError, match="vector_route_unavailable"):
        vp.embedding_deployment_revision()
    post.assert_not_awaited()


@pytest.mark.parametrize(
    "name,lower",
    [
        ("EXECUTION_SECONDS", 599),
        ("CALL_SECONDS", 7),
        ("MAX_DIMENSIONS", 768),
        ("MAX_CHUNKS", 1000),
        ("MAX_BYTES", 4096),
        ("MAX_CHUNK_BYTES", 512),
        ("MAX_BATCH_CHUNKS", 8),
        ("MAX_BATCH_BYTES", 2048),
    ],
)
async def test_deployment_budget_drift(owner, deployment, post, monkeypatch, name, lower):
    """API and worker must agree on every ceiling, even for a tiny pending batch."""
    setting = f"WORKSPACE_VECTOR_{name}"
    monkeypatch.delenv(setting, raising=False)
    api = vp.embedding_deployment_revision()
    approved = await vp.resolve_approved_route(owner)
    monkeypatch.setenv(setting, str(lower))
    assert vp.embedding_deployment_revision() != api
    assert (await vp.resolve_approved_route(owner)).revision != approved.revision
    guard = AsyncMock()
    with pytest.raises(RuntimeError, match="^vector_route_changed$"):
        await vp.embed_approved_batch(approved, ["sample"], before_send=guard)
    guard.assert_not_awaited()
    post.assert_not_awaited()

    # Overlarge settings have the same effective ceiling as an unset one.
    monkeypatch.setenv(setting, "999999999")
    assert vp.embedding_deployment_revision() == api
    assert await vp.resolve_approved_route(owner) == approved


@pytest.mark.parametrize("invalid", ["0", "-1", "invalid-private-value"])
async def test_invalid_deployment_budget_fails_closed(owner, deployment, post, monkeypatch, invalid):
    """Neither presence nor an owner route may fall back to a larger budget."""
    monkeypatch.setenv("WORKSPACE_VECTOR_MAX_BYTES", invalid)
    with pytest.raises(RuntimeError, match="^vector_route_unavailable$") as presence:
        vp.embedding_deployment_revision()
    with pytest.raises(RuntimeError, match="^vector_route_unavailable$") as approval:
        await vp.resolve_approved_route(owner)
    assert presence.value.__context__ is approval.value.__context__ is None
    post.assert_not_awaited()


async def test_approved_route_respects_deployment_budget(owner, deployment, post, monkeypatch):
    """A direct dispatch must also honor stricter operator limits."""
    monkeypatch.setenv("WORKSPACE_VECTOR_MAX_BATCH_CHUNKS", "2")
    monkeypatch.setenv("WORKSPACE_VECTOR_MAX_BATCH_BYTES", "5")
    monkeypatch.setenv("WORKSPACE_VECTOR_CALL_SECONDS", "3")
    monkeypatch.setenv("WORKSPACE_VECTOR_MAX_CHUNK_BYTES", "4")
    route = await vp.resolve_approved_route(owner)
    assert (route.max_batch_chunks, route.max_batch_bytes, route.timeout_seconds) == (2, 5, 3)
    with pytest.raises(ValueError, match="vector_chunk_too_long"):
        await vp.embed_approved_batch(route, ["abcde"], before_send=AsyncMock())
    post.assert_not_awaited()


async def test_rotation_during_last_authority_check_never_sends_old_key(owner, deployment, post):
    route = await vp.resolve_approved_route(owner)

    async def rotate():
        deployment["embedding_api_key"] = "replacement-credential"

    with pytest.raises(RuntimeError, match="vector_route_changed"):
        await vp.embed_approved_batch(route, ["sample"], before_send=rotate)
    post.assert_not_awaited()


async def test_last_authority_check_after_quota_and_resolution(owner, deployment, post, monkeypatch):
    """Controller failures are not ambiguous provider failures."""
    monkeypatch.setattr(rate_limiter, "_rg_embeddings_enabled", lambda: True)
    gov = AsyncMock()
    gov.reserve.return_value = (SimpleNamespace(allowed=True), object())
    monkeypatch.setattr(rate_limiter, "_get_embeddings_rg_governor", AsyncMock(return_value=gov))
    route = await vp.resolve_approved_route(owner)
    refresh = overrides.refresh_llm_provider_overrides
    refresh.reset_mock()

    async def cancelled():
        gov.commit.assert_awaited_once()
        refresh.assert_awaited_once()
        post.assert_not_awaited()
        raise LookupError("cancelled")

    with pytest.raises(LookupError, match="cancelled"):
        await vp.embed_approved_batch(route, ["sample"], before_send=cancelled)
    post.assert_not_awaited()


@pytest.mark.parametrize(
    "scope,context",
    [
        ({"user_id": 41, "is_admin": True}, {}),
        ({"user_id": 42}, {}),
        ({"user_id": 41}, {"provider_credentials": object()}),
        ({"user_id": 41}, {"exempt": True}),
        ({"user_id": 41}, {"credential_source": "team"}),
        ({"user_id": 41}, {"user_id": 42}),
    ],
)
async def test_no_inherited_dispatch_scope(owner, deployment, post, scope, context):
    """A scoped handle or inherited administrator must not select a server route."""
    route = await vp.resolve_approved_route(owner)
    with scoped_context(**scope), llm_call_context(**context), pytest.raises(RuntimeError):
        await vp.embed_approved_batch(route, ["sample"], before_send=AsyncMock())
    post.assert_not_awaited()


async def _check_live_store(owner, post, monkeypatch, database_url, *, postgres):
    """Exercise the actual override repository and snapshot capture."""
    pool = DatabasePool(Settings(DATABASE_URL=database_url))
    try:
        await pool.initialize()
        assert (pool.pool is not None) is postgres
        monkeypatch.setattr(overrides, "get_db_pool", AsyncMock(return_value=pool))
        route = await vp.resolve_approved_route(owner)
        assert route.space.provider == "local_api"
        post.assert_not_awaited()
    finally:
        await pool.close()
        overrides.set_llm_provider_overrides_cache_for_tests({})


@pytest.mark.integration
async def test_live_sqlite_override_store(owner, local_settings, post, monkeypatch, tmp_path):
    """An empty but available SQLite policy store is valid."""
    await _check_live_store(owner, post, monkeypatch, f"sqlite:///{tmp_path / 'auth.db'}", postgres=False)


@pytest.mark.integration
@pytest.mark.usefixtures("isolated_test_environment")
async def test_live_postgres_override_store(owner, local_settings, post, monkeypatch):
    """Read the fixture-owned PostgreSQL policy store."""
    await _check_live_store(owner, post, monkeypatch, os.environ["TEST_DATABASE_URL"], postgres=True)


async def test_anonymous_local_deployment_does_not_inherit_key(owner, deployment, post, monkeypatch):
    """Never attach an unrelated server key to a credential-free local deployment."""
    deployment["embedding_api_key"] = ""
    monkeypatch.setitem(config.settings, "OPENAI_API_KEY", "unrelated-fixture")
    route = await vp.resolve_approved_route(owner)
    check = AsyncMock()
    await vp.embed_approved_batch(route, ["sample"], before_send=check)
    check.assert_awaited_once_with()
    assert "Authorization" not in post.await_args.kwargs["headers"]


async def test_transport_error_is_detached(owner, deployment, post):
    """Audit tools must not recover the original transport error via chaining."""
    route = await vp.resolve_approved_route(owner)
    post.side_effect = httpx.ReadTimeout("private provider detail")
    with pytest.raises(RuntimeError, match="^vector_provider_failed$") as failure:
        await vp.embed_approved_batch(route, ["sample"], before_send=AsyncMock())
    assert failure.value.__context__ is None
    post.assert_awaited_once()
