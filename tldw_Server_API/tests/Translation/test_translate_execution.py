"""Exercise translation routing and worker ownership without network access."""

import asyncio
import threading
from configparser import ConfigParser
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints import translate
from tldw_Server_API.app.api.v1.schemas.translate_schemas import TranslateRequest
from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as analysis
from tldw_Server_API.app.core.LLM_Calls import bounded_daemon
from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_user_id, llm_call_context

pytestmark = pytest.mark.asyncio


class _PromptDatabase:
    """Use packaged prompts and record which thread read and closed them."""

    def __init__(self) -> None:
        self.thread: int | None = None
        self.closed_threads: list[int] = []

    def get_service_prompt_override(self, _definition_id: str) -> None:
        self.thread = threading.get_ident()

    def close_connection(self) -> None:
        self.closed_threads.append(threading.get_ident())


@pytest.mark.integration
@pytest.mark.parametrize(
    ("overrides", "provider", "model", "timeout"),
    [
        ({}, "ollama", "local-model", 17),
        ({"model": "custom-model"}, "ollama", "custom-model", 17),
        ({"provider": "openai"}, "openai", "cloud-model", 23),
        ({"provider": "openai", "model": "pinned"}, "openai", "pinned", 23),
    ],
)
async def test_translation_reports_the_adapter_model_and_honors_timeout(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, str], provider: str, model: str, timeout: int
) -> None:
    """A usable unrelated key must not redirect a local default to the cloud."""
    settings = ConfigParser()
    settings["API"] = {
        "default_api": "Ollama",
        "openai_api_key": "fixture-key",
        "openai_model": "cloud-model",
        "openai_api_timeout": "23",
    }
    settings["Local-API"] = {"ollama_model": "local-model", "ollama_api_timeout": "17"}
    monkeypatch.setattr(config, "load_comprehensive_config", lambda: settings)
    calls = []

    class RecordingAdapter:
        def __init__(self, name: str) -> None:
            self.name = name

        def chat(self, request: dict[str, Any], *, timeout: float | None) -> dict[str, Any]:
            calls.append((self.name, request["model"], timeout, current_llm_user_id()))
            return {"choices": [{"message": {"content": " Bonjour "}}]}

    monkeypatch.setattr(analysis, "get_registry", lambda: SimpleNamespace(get_adapter=RecordingAdapter))
    with llm_call_context(user_id=41):
        response = await translate.translate_text(
            TranslateRequest(text="Hello", target_language="French", **overrides),
            current_user=SimpleNamespace(id=41),
            db=_PromptDatabase(),
        )

    assert calls == [(provider, model, timeout, 41)]
    assert response.model_used == model
    assert response.translated_text == "Bonjour"


@pytest.mark.unit
async def test_translation_config_failure_does_not_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unreadable configuration cannot authorize a different destination."""

    def fail() -> None:
        raise OSError("private config path")

    monkeypatch.setattr(config, "load_and_log_configs", fail)
    monkeypatch.setattr(analysis, "analyze", lambda **_: pytest.fail("unexpected provider call"))
    with pytest.raises(HTTPException) as exc:
        await translate.translate_text(TranslateRequest(text="hello"), SimpleNamespace(id=1), _PromptDatabase())
    assert (exc.value.status_code, exc.value.detail) == (500, "Translation failed")


@pytest.mark.integration
async def test_translation_allows_heartbeat_and_unrelated_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider waiting for the loop cannot prevent the loop from responding."""
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    config_threads = []
    db = _PromptDatabase()

    def load_config() -> dict[str, Any]:
        config_threads.append(threading.get_ident())
        return {"default_api": "ollama", "ollama_api": {"model": "local-model"}}

    def wait_for_loop(**_kwargs: Any) -> str:
        assert db.closed_threads == [db.thread]
        loop.call_soon_threadsafe(entered.set)
        return "Bonjour" if release.wait(timeout=5) else "Error: heartbeat stalled"

    monkeypatch.setattr(config, "load_and_log_configs", load_config)
    monkeypatch.setattr(analysis, "analyze", wait_for_loop)
    app = FastAPI()
    app.include_router(translate.router)
    app.dependency_overrides[translate.get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[translate.get_prompts_db_for_user] = lambda: db

    @app.get("/ping")
    async def ping() -> str:
        return "pong"

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        request = asyncio.create_task(client.post("/translate", json={"text": "Hello"}))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            heartbeat = asyncio.Event()
            loop.call_soon(heartbeat.set)
            assert (await client.get("/ping")).json() == "pong"
            await asyncio.wait_for(heartbeat.wait(), timeout=2)
            assert not request.done()
        finally:
            release.set()
            response = await request

    assert response.status_code == 200
    assert response.json()["model_used"] == "local-model"
    assert config_threads == [db.thread]
    assert db.closed_threads == [db.thread]
    assert db.thread != threading.get_ident()


@pytest.mark.unit
async def test_translation_cancellation_holds_capacity_until_worker_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancelled request must not open another slot while its adapter is busy."""
    pool = bounded_daemon.BoundedDaemonPool(1)
    monkeypatch.setattr(bounded_daemon, "SYNC_ADAPTER_CALL_POOL", pool)
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    calls = []

    def analyze(**_kwargs: Any) -> str:
        calls.append(current_llm_user_id())
        loop.call_soon_threadsafe(entered.set)
        release.wait(timeout=5)
        return "Bonjour"

    monkeypatch.setattr(analysis, "analyze", analyze)
    request = TranslateRequest(text="Hello", provider="ollama", model="local-model")

    async def invoke(user: int) -> None:
        with llm_call_context(user_id=user):
            await translate.translate_text(request, SimpleNamespace(id=user), _PromptDatabase())

    first = asyncio.create_task(invoke(41))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        first.cancel()
        await asyncio.sleep(0)
        assert pool.active_count == 1
        with pytest.raises(HTTPException) as exc:
            await invoke(42)
        assert exc.value.status_code == 503
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await first
    assert pool.active_count == 0
    await invoke(43)
    assert calls == [41, 43]


@pytest.mark.unit
@pytest.mark.parametrize("model", [None, "/private/models/translator", "file:///home/models/private"])
async def test_unavailable_or_private_model_identifier_is_unknown(
    monkeypatch: pytest.MonkeyPatch, model: str | None
) -> None:
    """A server-local path is not a public model identifier."""
    monkeypatch.delenv("DEFAULT_MODEL_OLLAMA", raising=False)
    monkeypatch.setattr(
        config, "load_and_log_configs", lambda: {"default_api": "ollama", "ollama_api": {"model": model}}
    )
    monkeypatch.setattr(analysis, "analyze", lambda **_: "Bonjour")
    response = await translate.translate_text(TranslateRequest(text="Hello"), SimpleNamespace(id=1), _PromptDatabase())
    assert response.model_used == "unknown"


@pytest.mark.unit
async def test_translation_explicit_openai_default_does_not_redirect_to_another_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit choice matching the loader fallback still wins over legacy discovery."""
    settings = ConfigParser()
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "ollama")
    settings["API"] = {"default_api": "openai", "deepseek_api_key": "fixture-key"}
    monkeypatch.setattr(config, "load_comprehensive_config", lambda: settings)
    monkeypatch.setattr(analysis, "analyze", lambda **options: options["api_name"])
    response = await translate.translate_text(TranslateRequest(text="Hello"), SimpleNamespace(id=1), _PromptDatabase())
    assert response.translated_text == "openai"


@pytest.mark.unit
async def test_translation_cancellation_during_configuration_skips_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip dispatch when the caller cancels during a cold configuration load."""
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    calls = []

    def load_config() -> dict[str, Any]:
        loop.call_soon_threadsafe(entered.set)
        release.wait(timeout=5)
        return {"default_api": "ollama", "ollama_api": {"model": "local-model"}}

    monkeypatch.setattr(config, "load_and_log_configs", load_config)
    monkeypatch.setattr(analysis, "analyze", lambda **_: calls.append("called"))
    request = asyncio.create_task(
        translate.translate_text(TranslateRequest(text="Hello"), SimpleNamespace(id=1), _PromptDatabase())
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        request.cancel()
        await asyncio.sleep(0)
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await request
    assert not calls


@pytest.mark.integration
async def test_translation_scoped_credentials_keep_their_model_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """The selected provider's scoped snapshot remains authoritative without a server snapshot."""
    from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ResolvedByokCredentials
    from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
        PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
        ProviderCredentialRuntime,
    )

    async def resolve(provider: str, **_kwargs: Any) -> ResolvedByokCredentials:
        return ResolvedByokCredentials(
            provider=provider,
            api_key="fixture-key",
            app_config={"openai_api": {"model": "scoped-model", "api_timeout": 11}},
            credential_fields={},
            source="user",
            allowlisted=True,
        )

    runtime = ProviderCredentialRuntime(
        user_id=41,
        team_ids=(),
        org_ids=(),
        trusted_base_url_override=False,
        server_config_snapshot={},
        resolver=resolve,
    )
    calls = []

    class Adapter:
        def chat(self, request: dict[str, Any], *, timeout: float | None) -> dict[str, Any]:
            calls.append((request.get(PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY), request["model"], timeout))
            return {"choices": [{"message": {"content": "Bonjour"}}]}

    try:
        handle = await runtime.resolve("openai")
        monkeypatch.setattr(analysis, "get_registry", lambda: SimpleNamespace(get_adapter=lambda _: Adapter()))
        monkeypatch.setattr(config, "load_and_log_configs", lambda: None)
        with llm_call_context(user_id=41, provider_credentials=handle):
            response = await translate.translate_text(
                TranslateRequest(text="Hello", provider="openai"), SimpleNamespace(id=41), _PromptDatabase()
            )
        assert calls == [(handle, "scoped-model", 11)]
        assert response.model_used == "scoped-model"
    finally:
        await runtime.close()
