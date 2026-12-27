"""The LLM quota decision, the 402 error and the boundary helpers (LLM usage accounting spec §4, §4a)."""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import usage_quota_deps
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError
from tldw_Server_API.app.core.Provider_Credentials import own_key as own_key_module
from tldw_Server_API.app.core.Usage import quota_checks
from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_call_context

pytestmark = pytest.mark.unit


def _set_limits(
    monkeypatch: pytest.MonkeyPatch,
    *,
    tokens: float | None = None,
    cost_day: float | None = None,
    cost_month: float | None = None,
    used_tokens: float = 0.0,
    spent_today: float = 0.0,
    spent_month: float = 0.0,
) -> list[str]:
    """Give the user these limits and this usage; return the list of counters that ran."""
    limits = {
        "limits.llm_tokens_per_month": tokens,
        "limits.llm_cost_per_day_usd": cost_day,
        "limits.llm_cost_per_month_usd": cost_month,
    }
    ran: list[str] = []

    async def _user_quota(_uid: object, key: str) -> float | None:
        """The configured limit for ``key``."""
        return limits.get(key)

    def _counter(name: str, value: float):
        """A counter that records that it ran."""

        async def _read(_uid: object) -> float:
            ran.append(name)
            return value

        return _read

    monkeypatch.setattr(quota_checks, "user_quota", _user_quota)
    monkeypatch.setattr(quota_checks, "llm_tokens_this_month", _counter("tokens", used_tokens))
    monkeypatch.setattr(quota_checks, "llm_cost_today", _counter("cost_today", spent_today))
    monkeypatch.setattr(quota_checks, "llm_cost_this_month", _counter("cost_month", spent_month))
    return ran


async def test_no_limits_admit_without_reading_any_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset limits cost no query."""
    ran = _set_limits(monkeypatch)
    assert await quota_checks.llm_quota_refusal(7, 500) is None
    assert ran == []


async def test_tokens_refuse_when_this_request_would_pass_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Used plus requested above the limit refuses; at the limit admits."""
    _set_limits(monkeypatch, tokens=100, used_tokens=99)
    assert await quota_checks.llm_quota_refusal(7, 1) is None
    refusal = await quota_checks.llm_quota_refusal(7, 2)
    assert refusal is not None
    assert (refusal.category, refusal.current, refusal.limit, refusal.message) == (
        "llm_tokens_month", 99, 100, "Monthly LLM token limit reached",
    )
    assert 1 <= refusal.retry_after <= 31 * 86400


@pytest.mark.parametrize(
    ("limits", "category", "message", "max_retry"),
    [
        ({"cost_day": 0.5, "spent_today": 0.5}, "llm_cost_day", "Daily LLM cost limit reached", 86400),
        ({"cost_month": 2.0, "spent_month": 2.5}, "llm_cost_month", "Monthly LLM cost limit reached", 31 * 86400),
    ],
)
async def test_cost_refuses_once_spend_reaches_the_cap(
    monkeypatch: pytest.MonkeyPatch, limits: dict, category: str, message: str, max_retry: int
) -> None:
    """Spend at or over a cost cap refuses with that cap's category, message and reset time."""
    _set_limits(monkeypatch, **limits)
    refusal = await quota_checks.llm_quota_refusal(7)
    assert refusal is not None
    assert (refusal.category, refusal.message) == (category, message)
    assert refusal.current == max(limits.get("spent_today", 0), limits.get("spent_month", 0))
    assert 1 <= refusal.retry_after <= max_retry


async def test_spend_under_the_cap_admits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cent under the daily cap is admitted."""
    _set_limits(monkeypatch, cost_day=0.5, spent_today=0.49)
    assert await quota_checks.llm_quota_refusal(7) is None


@pytest.mark.parametrize("limits", [{"tokens": 0}, {"cost_day": 0}, {"cost_month": 0}])
async def test_zero_blocks(monkeypatch: pytest.MonkeyPatch, limits: dict) -> None:
    """A limit of 0 refuses a user with no usage at all."""
    _set_limits(monkeypatch, **limits)
    assert await quota_checks.llm_quota_refusal(7) is not None


async def test_tokens_are_checked_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """Over both the token and the daily cost limit, the token refusal is reported and no cost counter runs."""
    ran = _set_limits(monkeypatch, tokens=10, used_tokens=50, cost_day=1.0, spent_today=5.0)
    refusal = await quota_checks.llm_quota_refusal(7)
    assert refusal is not None and refusal.category == "llm_tokens_month"
    assert ran == ["tokens"]


async def test_a_counter_failure_admits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cost counter that fails lets the request through, as every quota counter does."""
    _set_limits(monkeypatch, cost_day=0.5)

    async def _broken(_uid: object) -> float:
        raise RuntimeError("database is locked")

    monkeypatch.setattr(quota_checks, "llm_cost_today", _broken)
    assert await quota_checks.llm_quota_refusal(7) is None


def test_the_error_is_the_public_402() -> None:
    """The error carries the body /chat/completions returns today, and Retry-After."""
    error = LLMQuotaExceededError(
        category="llm_cost_day", current=0.5, limit=0.5, message="Daily LLM cost limit reached", retry_after=60
    )
    assert error.status_code == 402
    assert error.detail == {
        "error": "limit_exceeded",
        "category": "llm_cost_day",
        "current": 0.5,
        "limit": 0.5,
        "message": "Daily LLM cost limit reached",
    }
    assert error.headers == {"Retry-After": "60"}


async def test_enforce_marks_the_task_only_when_it_admits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A passing check marks the rest of the task prechecked; a refusal raises and marks nothing."""

    async def _admitted() -> bool:
        await usage_quota_deps.enforce_llm_quota(7)
        return current_llm_call_context().prechecked

    async def _refused() -> bool:
        with pytest.raises(LLMQuotaExceededError) as caught:
            await usage_quota_deps.enforce_llm_quota(7)
        assert caught.value.detail["category"] == "llm_tokens_month"
        return current_llm_call_context().prechecked

    _set_limits(monkeypatch)
    assert await asyncio.create_task(_admitted()) is True
    _set_limits(monkeypatch, tokens=0)
    assert await asyncio.create_task(_refused()) is False
    assert current_llm_call_context().prechecked is False


def _app_with_a_quota_dependency() -> FastAPI:
    """A one-route app whose route depends on require_llm_quota and streams what its body sees."""
    app = FastAPI()
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=7)

    @app.get("/stream", dependencies=[Depends(usage_quota_deps.require_llm_quota)])
    async def _stream() -> StreamingResponse:
        async def _body():
            yield f"prechecked={current_llm_call_context().prechecked}"

        return StreamingResponse(_body(), media_type="text/plain")

    return app


def test_the_dependency_mark_reaches_a_streaming_body(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mark set by require_llm_quota is still in effect when the streaming response body runs."""
    _set_limits(monkeypatch)
    with TestClient(_app_with_a_quota_dependency()) as client:
        response = client.get("/stream")
    assert (response.status_code, response.text) == (200, "prechecked=True")


def test_the_dependency_refuses_with_402_before_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    """An over-quota user gets the 402 body and Retry-After, and the route never runs."""
    _set_limits(monkeypatch, cost_month=1.0, spent_month=3.0)
    with TestClient(_app_with_a_quota_dependency()) as client:
        response = client.get("/stream")
    assert response.status_code == 402
    assert response.json()["detail"]["category"] == "llm_cost_month"
    assert int(response.headers["Retry-After"]) >= 1


async def test_an_over_limit_user_whose_provider_runs_on_their_own_key_is_let_through_unmarked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With their own key for the provider, the boundary admits without the mark; without it, it refuses (TASK-13955)."""
    asked: list[tuple[object, str]] = []

    async def _own_key(user_id: object, provider: str) -> bool:
        """The user has their own key for openai only."""
        asked.append((user_id, provider))
        return provider == "openai"

    async def _enforce(provider: str | None) -> bool:
        await usage_quota_deps.enforce_llm_quota(7, provider=provider)
        return current_llm_call_context().prechecked

    monkeypatch.setattr(own_key_module, "users_own_key_serves", _own_key)
    _set_limits(monkeypatch, tokens=0)
    assert await asyncio.create_task(_enforce("openai")) is False
    for provider in ("anthropic", None):
        with pytest.raises(LLMQuotaExceededError):
            await usage_quota_deps.enforce_llm_quota(7, provider=provider)
    _set_limits(monkeypatch)
    assert await asyncio.create_task(_enforce("openai")) is True
    assert asked == [(7, "openai"), (7, "anthropic")]


@pytest.mark.parametrize(
    ("providers", "admitted", "asked"),
    [
        (["openai", "groq", "openai"], True, ["openai", "groq"]),
        (["openai", "anthropic", "groq"], False, ["openai", "anthropic"]),
        (["openai", None], False, []),
        ([], False, []),
    ],
    ids=["each-own-key", "one-not", "one-unnamed", "none-named"],
)
async def test_several_providers_are_let_through_only_when_each_runs_on_the_users_own_key(
    monkeypatch: pytest.MonkeyPatch, providers: list[str | None], admitted: bool, asked: list[str]
) -> None:
    """A request naming several providers is admitted past a limit only if every one is the user's own (TASK-13956)."""
    looked_up: list[str] = []

    async def _own_key(_user_id: object, provider: str) -> bool:
        """The user has their own key for openai and groq."""
        looked_up.append(provider)
        return provider in {"openai", "groq"}

    async def _enforce() -> bool:
        await usage_quota_deps.enforce_llm_quota(7, provider=providers)
        return current_llm_call_context().prechecked

    monkeypatch.setattr(own_key_module, "users_own_key_serves", _own_key)
    _set_limits(monkeypatch, tokens=0)
    if admitted:
        assert await asyncio.create_task(_enforce()) is False
    else:
        with pytest.raises(LLMQuotaExceededError):
            await _enforce()
    assert looked_up == asked


async def test_own_key_answers_for_a_single_provider_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """A caller's ``own_key`` answer is not taken for several providers: each is looked up (TASK-13956)."""
    looked_up: list[str] = []

    async def _own_key(_user_id: object, provider: str) -> bool:
        """The user has no own key for anthropic."""
        looked_up.append(provider)
        return False

    monkeypatch.setattr(own_key_module, "users_own_key_serves", _own_key)
    _set_limits(monkeypatch, tokens=0)
    with pytest.raises(LLMQuotaExceededError) as refused:
        await usage_quota_deps.enforce_llm_quota(7, provider=["anthropic"], own_key=True)
    assert refused.value.status_code == 402
    assert looked_up == ["anthropic"]


@pytest.mark.parametrize(
    ("requested", "byok_on", "allowlisted", "row", "base_url", "expected"),
    [
        ("OpenAI", True, True, {"id": 1}, None, True),
        ("OpenAI", True, True, None, None, False),
        ("OpenAI", False, True, {"id": 1}, None, False),
        ("OpenAI", True, False, {"id": 1}, None, False),
        ("OpenAI", True, True, RuntimeError("store down"), None, False),
        ("custom-openai-api", True, True, {"id": 1}, None, False),
        ("ollama", True, True, {"id": 1}, None, False),
        ("OpenAI", True, True, {"id": 1}, "https://api.openai.com/v1", True),
        ("OpenAI", True, True, {"id": 1}, "http://operator-gpu.internal:8000/v1", False),
    ],
    ids=[
        "own-key", "no-key", "byok-off", "not-allowlisted", "lookup-fails", "operator-endpoint", "local-server",
        "vendor-base-url", "operator-base-url",
    ],
)
async def test_users_own_key_serves_mirrors_the_first_test_of_credential_resolution(
    monkeypatch: pytest.MonkeyPatch,
    requested: str,
    byok_on: bool,
    allowlisted: bool,
    row: object,
    base_url: str | None,
    expected: bool,
) -> None:
    """A billed provider on its vendor's host, BYOK on, the provider allowlisted and an active key; else False."""
    from tldw_Server_API.app.core.AuthNZ import byok_helpers
    from tldw_Server_API.app.core.AuthNZ.repos.user_provider_secrets_repo import AuthnzUserProviderSecretsRepo

    async def _pool() -> object:
        return object()

    async def _fetch(_self: object, user_id: int, provider: str, **_kwargs: object) -> object:
        assert (user_id, provider) == (7, requested.lower())
        if isinstance(row, Exception):
            raise row
        return row

    snapshot = {"openai_api": {"api_base_url": base_url}} if base_url else {}
    monkeypatch.setattr(byok_helpers, "is_byok_enabled", lambda: byok_on)
    monkeypatch.setattr(byok_helpers, "is_provider_allowlisted", lambda provider: allowlisted and provider == "openai")
    monkeypatch.setattr(byok_helpers, "load_server_config_snapshot", lambda: snapshot)
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.database.get_db_pool", _pool)
    monkeypatch.setattr(AuthnzUserProviderSecretsRepo, "fetch_secret_for_active_user", _fetch)
    assert await own_key_module.users_own_key_serves("7", requested) is expected


@pytest.mark.parametrize("lost", [None, "revoked", "user-deactivated"])
async def test_users_own_key_serves_reads_the_users_stored_key(
    tmp_path, monkeypatch: pytest.MonkeyPatch, lost: str | None
) -> None:
    """On real BYOK storage, a stored key serves; once revoked, or once its user is deactivated, it does not."""
    from tldw_Server_API.app.core.AuthNZ import byok_helpers
    from tldw_Server_API.app.core.AuthNZ.repos.user_provider_secrets_repo import AuthnzUserProviderSecretsRepo
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import set_authnz_test_user_active
    from tldw_Server_API.tests.AuthNZ_SQLite.test_byok_endpoints_sqlite import _setup_byok_sqlite
    from tldw_Server_API.tests.AuthNZ_SQLite.test_byok_runtime_sqlite import _upsert_user_key

    state = await _setup_byok_sqlite(tmp_path, monkeypatch)
    user_id = int(state["user"]["id"])
    repo = AuthnzUserProviderSecretsRepo(state["pool"])
    await _upsert_user_key(repo, user_id, "openai", "sk-own")
    if lost == "revoked":
        await repo.delete_secret(user_id, "openai")
    elif lost == "user-deactivated":
        await set_authnz_test_user_active(state["pool"], user_id, False)
    # The vendor's default host, whatever base URL this machine's config.txt or environment sets.
    monkeypatch.setattr(byok_helpers, "load_server_config_snapshot", dict)
    assert await own_key_module.users_own_key_serves(user_id, "openai") is (lost is None)


async def test_the_users_own_key_credentials_are_a_runtime_handle_for_that_key_only(monkeypatch) -> None:
    """A handle for the user's own key, recorded as theirs; None for any other provider and for none (TASK-15426)."""
    from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
        is_runtime_issued_provider_call_credentials,
    )
    from tldw_Server_API.tests.helpers.llm_quota import users_own_key

    asked = users_own_key(monkeypatch, "openai")
    handle = await own_key_module.users_own_key_credentials(1, "openai")
    assert is_runtime_issued_provider_call_credentials(handle, provider="openai")
    assert (handle.api_key, handle.credential_source) == ("sk-users-own-key", "user")
    assert await own_key_module.users_own_key_credentials(1, "anthropic") is None
    assert await own_key_module.users_own_key_credentials(1, None) is None
    assert asked == ["openai", "anthropic"]


async def test_a_failed_resolution_keeps_the_servers_key(monkeypatch) -> None:
    """The lookup said yes but the credential store fails: no handle, the server's key (TASK-15426)."""
    from tldw_Server_API.app.core.Provider_Credentials import provider_credential_runtime as runtime_module
    from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
    from tldw_Server_API.tests.helpers.llm_quota import users_own_key

    users_own_key(monkeypatch, "openai")

    async def _down(name: str, **_kwargs: object) -> object:
        """The credential store is unavailable."""
        raise ByokResolutionError("credential_store_unavailable", name)

    monkeypatch.setattr(runtime_module, "resolve_byok_credentials", _down)
    assert await own_key_module.users_own_key_credentials(1, "openai") is None


@pytest.mark.parametrize(
    ("override_kwargs", "healthy", "reason"),
    [
        ({"denied_models": ["gpt-denied"]}, True, "model_denied"),
        ({"is_enabled": False}, True, "provider_disabled"),
        ({}, False, "credential_store_unavailable"),
    ],
    ids=["model-denied", "provider-disabled", "store-unavailable"],
)
async def test_an_admin_disabled_own_key_keeps_no_handle_and_its_limit(
    monkeypatch, override_kwargs, healthy, reason
) -> None:
    """TASK-15577 / TASK-15581: refused at resolution, so no handle. The request keeps the server's key, where the call
    is refused too (test_provider_adapter_runtime_boundary), and an over-limit user is refused at the boundary. One
    warning names the provider and the reason, and no key."""
    from loguru import logger

    from tldw_Server_API.app.core.Provider_Credentials import provider_credential_runtime as runtime_module
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        LLMProviderOverride,
        set_llm_provider_overrides_cache_for_tests,
    )
    from tldw_Server_API.tests.helpers.llm_quota import refuse_llm_work, users_own_key

    users_own_key(monkeypatch, "openai")
    monkeypatch.setattr(runtime_module, "load_server_config_snapshot", lambda: {"openai_api": {"model": "gpt-denied"}})
    set_llm_provider_overrides_cache_for_tests(
        {"openai": LLMProviderOverride(provider="openai", **override_kwargs)}, healthy=healthy
    )
    warnings: list[str] = []
    sink = logger.add(lambda message: warnings.append(message.record["message"]), level="WARNING")
    try:
        assert await own_key_module.users_own_key_credentials(1, "openai") is None
    finally:
        logger.remove(sink)
    assert warnings == [f"Own-key credential resolution for openai failed: {reason}"]
    refuse_llm_work(monkeypatch)
    with pytest.raises(LLMQuotaExceededError):
        await usage_quota_deps.enforce_llm_quota_on_own_key(1, "openai")


async def test_enforce_on_own_key_asks_once_and_admits_only_with_a_handle(monkeypatch) -> None:
    """Over the limit, the handle for the user's own key admits it unmarked; no handle is the 402 (TASK-15426)."""
    from tldw_Server_API.tests.helpers.llm_quota import refuse_llm_work, users_own_key

    refuse_llm_work(monkeypatch)
    asked = users_own_key(monkeypatch, "openai")

    async def _enforce() -> tuple[object, bool]:
        handle = await usage_quota_deps.enforce_llm_quota_on_own_key(1, "openai")
        return handle, current_llm_call_context().prechecked

    handle, prechecked = await asyncio.create_task(_enforce())
    assert handle.api_key == "sk-users-own-key"
    assert prechecked is False
    for provider in ("anthropic", None):
        with pytest.raises(LLMQuotaExceededError):
            await usage_quota_deps.enforce_llm_quota_on_own_key(1, provider)
    assert asked == ["openai", "anthropic"]


async def test_an_own_key_keeps_its_handle_for_a_model_off_the_allowlist(monkeypatch) -> None:
    """TASK-15582: the own-key boundary resolves the user's key for a model the server's key does not offer."""
    from tldw_Server_API.app.core.Provider_Credentials import provider_credential_runtime as runtime_module
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        LLMProviderOverride,
        set_llm_provider_overrides_cache_for_tests,
    )
    from tldw_Server_API.tests.helpers.llm_quota import users_own_key

    users_own_key(monkeypatch, "openai")
    monkeypatch.setattr(runtime_module, "load_server_config_snapshot", lambda: {"openai_api": {"model": "gpt-off-list"}})
    set_llm_provider_overrides_cache_for_tests(
        {"openai": LLMProviderOverride(provider="openai", allowed_models=["gpt-allowed"])}
    )

    handle = await own_key_module.users_own_key_credentials(1, "openai")

    assert getattr(handle, "credential_source", None) == "user"


@pytest.mark.unit
@pytest.mark.parametrize("second_check_outcome", ["admits", "fails"])
async def test_refused_router_call_preserves_402_without_rechecking_quota(
    monkeypatch: pytest.MonkeyPatch,
    second_check_outcome: str,
) -> None:
    """A router call refused with 402 raises 402 directly even if a later quota check would admit or fail."""
    import json

    from tldw_Server_API.app.core.LLM_Calls.routing.models import RouterRequest, RoutingPolicy
    from tldw_Server_API.app.core.LLM_Calls.routing.runtime import select_llm_router_choice

    original_exc = LLMQuotaExceededError(
        category="llm_tokens_month",
        current=1000,
        limit=1000,
        message="Monthly LLM token limit reached",
        retry_after=120,
    )

    async def _refused_router_call(_router_model: object, _messages: list[dict[str, str]]) -> object:
        raise original_exc

    choice, router_debug = await select_llm_router_choice(
        router_request=RouterRequest(model="auto", surface="chat", latest_user_turn="route me", scope="c1"),
        policy=RoutingPolicy(
            request_model="auto",
            server_default_provider="openai",
            boundary_mode="server_default_provider",
            strategy="llm_router",
        ),
        candidates=[
            {"provider": "openai", "model": "gpt-a"},
            {"provider": "openai", "model": "gpt-b"},
        ],
        provider_listing={
            "default_provider": "openai",
            "providers": [
                {
                    "name": "openai",
                    "default_model": "router-model",
                    "is_configured": True,
                    "models_info": [{"name": "router-model"}],
                }
            ],
        },
        execute_router_call=_refused_router_call,
    )

    assert choice is None
    # The debug payload remains JSON-serializable for fallback/debug paths.
    json.dumps(router_debug)
    assert router_debug["error"] == "LLMQuotaExceededError"

    recheck_calls = 0

    async def _subsequent_enforce_llm_quota(*_args: object, **_kwargs: object) -> None:
        nonlocal recheck_calls
        recheck_calls += 1
        if second_check_outcome == "fails":
            raise RuntimeError("quota store temporarily unavailable")
        return None

    monkeypatch.setattr(usage_quota_deps, "enforce_llm_quota", _subsequent_enforce_llm_quota)

    with pytest.raises(LLMQuotaExceededError) as exc_info:
        await usage_quota_deps.enforce_llm_quota_if_the_router_was_refused(
            7, {"candidate_count": 2, "llm_router": router_debug}
        )

    assert recheck_calls == 0
    assert exc_info.value.status_code == 402
    assert exc_info.value.detail == original_exc.detail
    assert exc_info.value.headers == {"Retry-After": "120"}
