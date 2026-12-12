# Tests for Document Insights Endpoint
#
from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints.media import document_insights as insights_mod
from tldw_Server_API.app.api.v1.schemas.document_insights import GenerateInsightsRequest
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes


def _llm(adapter: Any):
    """Route the gateway's adapter lookup (where the endpoint now calls the provider) to ``adapter``."""
    registry = SimpleNamespace(
        get_adapter=lambda _provider: adapter, get_audited_call_policy_transport=lambda _provider: None, capabilities=dict
    )
    return patch.object(gateway, "_get_llm_registry", return_value=registry)


async def _allow_non_authz_dep() -> None:
    return None


app = FastAPI()
app.include_router(insights_mod.router, prefix="/api/v1/media")


def _install_route_dependency_overrides() -> None:
    for route in iter_served_routes(app.routes):
        dependant = getattr(route, "dependant", None)
        if dependant is None:
            continue
        for dep in getattr(dependant, "dependencies", []):
            call = getattr(dep, "call", None)
            if getattr(call, "_tldw_rate_limit_resource", None) is not None:
                app.dependency_overrides[call] = _allow_non_authz_dep


@pytest.fixture(autouse=True)
def reset_app_dependency_overrides():
    app.dependency_overrides.clear()
    _install_route_dependency_overrides()
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def mock_user():
    return User(id=1, username="testuser")


@pytest.fixture
def mock_db(tmp_path):
    db = MagicMock()
    db.get_media_by_id = MagicMock(return_value={"id": 1, "type": "pdf", "content": "Sample document content."})
    db.db_path_str = str(tmp_path / "test_media.db")
    db.execute_query.return_value.fetchone.return_value = {"uuid": "document", "version": 1}
    return db


class _StubAdapter:
    """Stub adapter that always returns a preset payload for chat calls."""

    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        """Initialize with a preset payload, defaulting to `{\"ok\": True}` when omitted."""
        self._payload: dict[str, Any] = payload if payload is not None else {"ok": True}

    def chat(self, _payload: dict[str, Any]) -> dict[str, Any]:
        """Accept a chat payload and return the preset payload configured on this stub."""
        return self._payload


class _ExplodingAdapter:
    def chat(self, _payload: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("insights llm exploded at /private/insights.key")


class _LoggerStub:
    def __init__(self) -> None:
        self.error_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.warning_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def error(self, *args: Any, **kwargs: Any) -> None:
        self.error_calls.append((args, kwargs))

    def warning(self, *args: Any, **kwargs: Any) -> None:
        self.warning_calls.append((args, kwargs))

    def info(self, *_args: Any, **_kwargs: Any) -> None:
        return

    def debug(self, *_args: Any, **_kwargs: Any) -> None:
        return


@pytest.mark.asyncio
async def test_generate_document_insights_success(mock_user, mock_db):
    app.dependency_overrides[get_request_user] = lambda: mock_user
    app.dependency_overrides[get_media_db_for_user] = lambda: mock_db

    insights_payload = {
        "insights": [
            {
                "category": "summary",
                "title": "Summary",
                "content": "Short summary of the document.",
            }
        ]
    }

    with (
        _llm(_StubAdapter()),
        patch("tldw_Server_API.app.core.Chat.chat_service.resolve_provider_api_key", return_value=("key", None)),
        patch("tldw_Server_API.app.core.LLM_Calls.provider_metadata.provider_requires_api_key", return_value=False),
        patch.object(insights_mod, "_resolve_model", return_value="test-model"),
        patch("tldw_Server_API.app.core.Chat.chat_helpers.extract_response_content", return_value=insights_payload),
        patch("tldw_Server_API.app.api.v1.utils.cache.get_cached_response", return_value=None),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/media/1/insights")

    assert response.status_code == 200
    data = response.json()
    assert data["media_id"] == 1
    assert data["insights"][0]["category"] == "summary"
    assert data["model_used"] == "test-model"

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_generate_document_insights_cached(mock_user, mock_db):
    app.dependency_overrides[get_request_user] = lambda: mock_user
    app.dependency_overrides[get_media_db_for_user] = lambda: mock_db

    cached_payload = {
        "media_id": 1,
        "insights": [
            {
                "category": "summary",
                "title": "Cached summary",
                "content": "Cached content.",
            }
        ],
        "model_used": "cached-model",
        "cached": False,
    }

    with (
        patch("tldw_Server_API.app.api.v1.utils.cache.get_cached_response", return_value=("etag", cached_payload)),
        patch.object(gateway, "_get_llm_registry", side_effect=AssertionError("LLM should not be called")),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/media/1/insights")

    assert response.status_code == 200
    data = response.json()
    assert data["cached"] is True
    assert data["insights"][0]["title"] == "Cached summary"

    app.dependency_overrides.clear()


def test_build_insights_cache_key_includes_scope_and_length(mock_db):
    request = GenerateInsightsRequest(max_content_length=1234)
    key = insights_mod._build_insights_cache_key(
        7,
        request,
        user_id="42",
        db_scope=mock_db.db_path_str,
        max_content_length=1234,
        prompt_fingerprint="test-fingerprint",
    )
    assert "user:42" in key
    assert f"db:{mock_db.db_path_str}" in key
    assert "maxlen:1234" in key


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_document_insights_parses_fenced_json_with_think(mock_user, mock_db):
    app.dependency_overrides[get_request_user] = lambda: mock_user
    app.dependency_overrides[get_media_db_for_user] = lambda: mock_db

    fenced_payload = (
        '<think>analysis</think>\n```json\n{"insights":[{"category":"summary","title":"T","content":"C"}]}\n```'
    )

    with (
        _llm(_StubAdapter()),
        patch("tldw_Server_API.app.core.Chat.chat_service.resolve_provider_api_key", return_value=("key", None)),
        patch("tldw_Server_API.app.core.LLM_Calls.provider_metadata.provider_requires_api_key", return_value=False),
        patch.object(insights_mod, "_resolve_model", return_value="test-model"),
        patch("tldw_Server_API.app.core.Chat.chat_helpers.extract_response_content", return_value=fenced_payload),
        patch("tldw_Server_API.app.api.v1.utils.cache.get_cached_response", return_value=None),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/media/1/insights")

    assert response.status_code == 200
    payload = response.json()
    assert payload["insights"][0]["category"] == "summary"
    assert payload["insights"][0]["title"] == "T"

    app.dependency_overrides.clear()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_document_insights_sanitizes_missing_insights_list_warning(
    mock_user,
    mock_db,
    monkeypatch,
):
    app.dependency_overrides[get_request_user] = lambda: mock_user
    app.dependency_overrides[get_media_db_for_user] = lambda: mock_db
    logger_stub = _LoggerStub()
    monkeypatch.setattr(insights_mod, "logger", logger_stub, raising=True)

    with (
        _llm(_StubAdapter()),
        patch("tldw_Server_API.app.core.Chat.chat_service.resolve_provider_api_key", return_value=("key", None)),
        patch("tldw_Server_API.app.core.LLM_Calls.provider_metadata.provider_requires_api_key", return_value=False),
        patch.object(insights_mod, "_resolve_model", return_value="test-model"),
        patch("tldw_Server_API.app.core.Chat.chat_helpers.extract_response_content", return_value={"unexpected": "shape"}),
        patch("tldw_Server_API.app.api.v1.utils.cache.get_cached_response", return_value=None),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/media/1/insights")

    assert response.status_code == 200
    assert response.json()["insights"] == []
    assert [args[0] for args, _kwargs in logger_stub.warning_calls if args] == [
        "LLM response did not include an insights list"
    ]
    assert all(not kwargs.get("exc_info") for _args, kwargs in logger_stub.warning_calls)
    rendered_calls = repr(logger_stub.warning_calls)
    assert "media_id" not in rendered_calls
    assert "NoneType" not in rendered_calls

    app.dependency_overrides.clear()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_document_insights_sanitizes_llm_service_error_log(
    mock_user,
    mock_db,
    monkeypatch,
):
    app.dependency_overrides[get_request_user] = lambda: mock_user
    app.dependency_overrides[get_media_db_for_user] = lambda: mock_db
    logger_stub = _LoggerStub()
    monkeypatch.setattr(insights_mod, "logger", logger_stub, raising=True)

    with (
        _llm(_ExplodingAdapter()),
        patch("tldw_Server_API.app.core.Chat.chat_service.resolve_provider_api_key", return_value=("key", None)),
        patch("tldw_Server_API.app.core.LLM_Calls.provider_metadata.provider_requires_api_key", return_value=False),
        patch.object(insights_mod, "_resolve_model", return_value="test-model"),
        patch("tldw_Server_API.app.api.v1.utils.cache.get_cached_response", return_value=None),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/media/1/insights")

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to generate insights. LLM service error."
    assert [args[0] for args, _kwargs in logger_stub.error_calls if args] == ["LLM call failed for document insights"]
    assert all(not kwargs.get("exc_info") for _args, kwargs in logger_stub.error_calls)
    rendered_calls = repr(logger_stub.error_calls)
    assert "insights llm exploded" not in rendered_calls
    assert "/private/insights.key" not in rendered_calls

    app.dependency_overrides.clear()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_document_insights_sanitizes_db_fetch_error_log(
    mock_user,
    mock_db,
    monkeypatch,
):
    mock_db.get_media_by_id = MagicMock(side_effect=RuntimeError("insights db failed at /private/insights.db"))
    app.dependency_overrides[get_request_user] = lambda: mock_user
    app.dependency_overrides[get_media_db_for_user] = lambda: mock_db
    logger_stub = _LoggerStub()
    monkeypatch.setattr(insights_mod, "logger", logger_stub, raising=True)

    with patch("tldw_Server_API.app.api.v1.utils.cache.get_cached_response", return_value=None):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/media/1/insights")

    assert response.status_code == 500
    assert response.json()["detail"] == "Database error while fetching media item"
    assert [args[0] for args, _kwargs in logger_stub.error_calls if args] == ["Database error fetching media item"]
    assert all(not kwargs.get("exc_info") for _args, kwargs in logger_stub.error_calls)
    rendered_calls = repr(logger_stub.error_calls)
    assert "insights db failed" not in rendered_calls
    assert "/private/insights.db" not in rendered_calls

    app.dependency_overrides.clear()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_document_insights_invalid_json_returns_500(mock_user, mock_db, monkeypatch):
    app.dependency_overrides[get_request_user] = lambda: mock_user
    app.dependency_overrides[get_media_db_for_user] = lambda: mock_db
    logger_stub = _LoggerStub()
    monkeypatch.setattr(insights_mod, "logger", logger_stub, raising=True)

    with (
        _llm(_StubAdapter()),
        patch("tldw_Server_API.app.core.Chat.chat_service.resolve_provider_api_key", return_value=("key", None)),
        patch("tldw_Server_API.app.core.LLM_Calls.provider_metadata.provider_requires_api_key", return_value=False),
        patch.object(insights_mod, "_resolve_model", return_value="test-model"),
        patch("tldw_Server_API.app.core.Chat.chat_helpers.extract_response_content", return_value="this is not json"),
        patch("tldw_Server_API.app.api.v1.utils.cache.get_cached_response", return_value=None),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/media/1/insights")

    assert response.status_code == 500
    assert "Failed to parse insights" in response.text
    assert [args[0] for args, _kwargs in logger_stub.error_calls if args] == [
        "Failed to parse LLM response for document insights"
    ]
    assert all(not kwargs.get("exc_info") for _args, kwargs in logger_stub.error_calls)
    rendered_calls = repr(logger_stub.error_calls)
    assert "this is not json" not in rendered_calls

    app.dependency_overrides.clear()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_document_insights_sanitizes_configuration_errors(mock_user, mock_db, monkeypatch):
    app.dependency_overrides[get_request_user] = lambda: mock_user
    app.dependency_overrides[get_media_db_for_user] = lambda: mock_db
    logger_stub = _LoggerStub()
    monkeypatch.setattr(insights_mod, "logger", logger_stub, raising=True)

    with (
        _llm(_StubAdapter()),
        patch("tldw_Server_API.app.core.Chat.chat_service.resolve_provider_api_key", return_value=("key", None)),
        patch("tldw_Server_API.app.core.LLM_Calls.provider_metadata.provider_requires_api_key", return_value=False),
        patch.object(insights_mod, "_resolve_model", return_value=None),
        patch("tldw_Server_API.app.api.v1.utils.cache.get_cached_response", return_value=None),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/media/1/insights")

    assert response.status_code == 503
    assert response.json()["detail"] == "LLM provider configuration error"
    assert [args[0] for args, _kwargs in logger_stub.error_calls if args] == ["LLM configuration error for insights"]
    assert all(not kwargs.get("exc_info") for _args, kwargs in logger_stub.error_calls)
    rendered_calls = repr(logger_stub.error_calls)
    assert "Model is required" not in rendered_calls

    app.dependency_overrides.clear()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_document_insights_sanitizes_missing_api_key(mock_user, mock_db, monkeypatch):
    app.dependency_overrides[get_request_user] = lambda: mock_user
    app.dependency_overrides[get_media_db_for_user] = lambda: mock_db
    logger_stub = _LoggerStub()
    monkeypatch.setattr(insights_mod, "logger", logger_stub, raising=True)

    with (
        patch("tldw_Server_API.app.core.Chat.chat_service.resolve_provider_api_key", return_value=("", None)),
        patch("tldw_Server_API.app.core.LLM_Calls.provider_metadata.provider_requires_api_key", return_value=True),
        patch("tldw_Server_API.app.api.v1.utils.cache.get_cached_response", return_value=None),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/media/1/insights")

    assert response.status_code == 503
    assert response.json()["detail"] == "LLM provider configuration error"
    assert [args[0] for args, _kwargs in logger_stub.error_calls if args] == [
        "No API key available for configured provider"
    ]
    assert all(not kwargs.get("exc_info") for _args, kwargs in logger_stub.error_calls)
    rendered_calls = repr(logger_stub.error_calls)
    assert "openai" not in rendered_calls

    app.dependency_overrides.clear()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_document_insights_passes_an_llm_quota_refusal_through(mock_user, mock_db):
    """The refusal from the provider call keeps its 402; it is not reported as an LLM service error (spec §4b)."""
    from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError
    from tldw_Server_API.tests.helpers.llm_quota import assert_llm_quota_402

    class _RefusingAdapter:
        def chat(self, _request, **_kwargs):
            """Refuse, as the provider method does for a user over the LLM quota."""
            raise LLMQuotaExceededError(
                category="llm_tokens_month", current=0, limit=0, message="Monthly LLM token limit reached", retry_after=60
            )

    app.dependency_overrides[get_request_user] = lambda: mock_user
    app.dependency_overrides[get_media_db_for_user] = lambda: mock_db
    with (
        _llm(_RefusingAdapter()),
        patch("tldw_Server_API.app.core.Chat.chat_service.resolve_provider_api_key", return_value=("key", None)),
        patch("tldw_Server_API.app.core.LLM_Calls.provider_metadata.provider_requires_api_key", return_value=False),
        patch.object(insights_mod, "_resolve_model", return_value="test-model"),
        patch("tldw_Server_API.app.api.v1.utils.cache.get_cached_response", return_value=None),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/media/1/insights")

    app.dependency_overrides.clear()
    assert_llm_quota_402(response)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["provider_disabled", "model_not_allowed", "credential_store_unavailable"])
async def test_generate_document_insights_keeps_an_admin_refusals_code_and_status(mock_user, mock_db, code):
    """TASK-15581: the provider base class's admin-override refusal is a 403 (503 for an unreadable store) with its own
    code, not the generic 503 'configuration error' that hides the admin's decision."""
    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatConfigurationError
    from tldw_Server_API.app.core.LLM_Calls.adapter_registry import get_registry
    from tldw_Server_API.app.core.LLM_Calls.provider_results import (
        ADMIN_REFUSAL_STATUS,
        PROVIDER_STREAM_ERROR_MESSAGES,
    )

    class _RefusingAdapter:
        def chat(self, _request, **_kwargs):
            """Refuse, as the provider base class does."""
            raise ChatConfigurationError("refused", provider="openai", error_code=code)

    app.dependency_overrides[get_request_user] = lambda: mock_user
    app.dependency_overrides[get_media_db_for_user] = lambda: mock_db
    with (
        # The registry instance, not the endpoint module: the endpoint-patch ratchet freezes patches of the latter.
        patch.object(get_registry(), "get_adapter", return_value=_RefusingAdapter()),
        patch("tldw_Server_API.app.core.Chat.chat_service.resolve_provider_api_key", return_value=("key", None)),
        patch("tldw_Server_API.app.core.LLM_Calls.provider_metadata.provider_requires_api_key", return_value=False),
        patch("tldw_Server_API.app.api.v1.utils.cache.get_cached_response", return_value=None),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/media/1/insights", json={"model": "test-model"})

    app.dependency_overrides.clear()
    assert (response.status_code, response.json()["detail"]) == (
        ADMIN_REFUSAL_STATUS[code],
        {"error_code": code, "message": PROVIDER_STREAM_ERROR_MESSAGES[code]},
    )
