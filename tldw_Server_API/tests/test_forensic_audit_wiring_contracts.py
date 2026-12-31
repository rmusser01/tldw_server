"""Regression tests for Workstream D (TASK-18269): wiring, HTTP/unit contracts, metrics/logs, and docs/config."""

from __future__ import annotations

import asyncio
import configparser
import importlib
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import yaml
from fastapi import FastAPI, HTTPException, Response
from loguru import logger
from pydantic import ValidationError

from tldw_Server_API.app.core.exceptions import NetworkError

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Search providers: non-2xx HTTP status handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status_code", [401, 403, 429, 500])
def test_brave_search_raises_on_non_2xx_http_status(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    from tldw_Server_API.app.core.Security import egress as egress_module
    from tldw_Server_API.app.core.Web_Scraping.search_providers import brave

    monkeypatch.setattr(
        egress_module,
        "evaluate_url_policy",
        lambda _url: SimpleNamespace(allowed=True),
    )
    monkeypatch.setattr(
        brave,
        "brave_http_get",
        lambda *_args, **_kwargs: httpx.Response(status_code, json={"error": "denied"}),
    )

    with pytest.raises(NetworkError, match=str(status_code)) as exc_info:
        brave.search_web_brave(
            search_term="test",
            country="US",
            search_lang="en",
            ui_lang="en",
            result_count=5,
            brave_api_key="test-key",
        )
    assert exc_info.value.status_code == status_code


@pytest.mark.parametrize("status_code", [401, 403, 429, 500])
def test_searx_search_surfaces_explicit_http_error_on_non_2xx(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    from tldw_Server_API.app.core.Security import egress as egress_module
    from tldw_Server_API.app.core.Web_Scraping.search_providers import searx

    monkeypatch.setattr(
        egress_module,
        "evaluate_url_policy",
        lambda _url: SimpleNamespace(allowed=True),
    )
    monkeypatch.setattr(searx.time, "sleep", lambda _s: None)
    monkeypatch.setattr(searx.random, "uniform", lambda *_a: 0.0)
    monkeypatch.setattr(
        searx,
        "fetch",
        lambda *_args, **_kwargs: httpx.Response(
            status_code,
            text="<html><body>Error</body></html>",
            headers={"Content-Type": "text/html"},
        ),
    )

    result = searx.search_web_searx("test query", searx_url="https://searx.example/search")

    assert "error" in result
    assert str(status_code) in result["error"]
    assert "No information was found online" not in result["error"]


@pytest.mark.parametrize("status_code", [202, 403, 429, 500])
def test_duckduckgo_search_raises_on_non_2xx_and_202_bot_challenge(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    from tldw_Server_API.app.core.Security import egress as egress_module
    from tldw_Server_API.app.core.Web_Scraping.search_providers import duckduckgo

    monkeypatch.setattr(
        egress_module,
        "evaluate_url_policy",
        lambda _url: SimpleNamespace(allowed=True),
    )
    monkeypatch.setattr(
        duckduckgo,
        "fetch",
        lambda *_args, **_kwargs: httpx.Response(status_code, content=b"<html>challenge</html>"),
    )

    with pytest.raises(NetworkError, match=str(status_code)) as exc_info:
        duckduckgo.search_web_duckduckgo("python testing")
    assert exc_info.value.status_code == status_code


@pytest.mark.parametrize("page_two_status", [202, 429, 503])
def test_duckduckgo_search_returns_page_one_results_when_page_two_fails(
    monkeypatch: pytest.MonkeyPatch,
    page_two_status: int,
) -> None:
    from tldw_Server_API.app.core.Security import egress as egress_module
    from tldw_Server_API.app.core.Web_Scraping.search_providers import duckduckgo

    monkeypatch.setattr(
        egress_module,
        "evaluate_url_policy",
        lambda _url: SimpleNamespace(allowed=True),
    )

    page_one_html = (
        b"<html><body>"
        b'<div><h2><a href="https://example.com/1">Result One</a></h2>'
        b'<a href="https://example.com/1">Snippet one</a></div>'
        b'<div class="nav-link"><form>'
        b'<input type="hidden" name="s" value="30" />'
        b'<input type="hidden" name="q" value="python" />'
        b"</form></div>"
        b"</body></html>"
    )
    responses = [
        httpx.Response(200, content=page_one_html),
        httpx.Response(page_two_status, content=b"<html>challenge</html>"),
    ]
    call_count = 0

    def _fake_fetch(*_args: Any, **_kwargs: Any) -> httpx.Response:
        nonlocal call_count
        resp = responses[call_count]
        call_count += 1
        return resp

    monkeypatch.setattr(duckduckgo, "fetch", _fake_fetch)

    results = duckduckgo.search_web_duckduckgo("python", max_results=5)

    assert call_count == 2
    assert len(results) == 1
    assert results[0]["href"] == "https://example.com/1"
    assert results[0]["title"] == "Result One"


def test_websearch_dispatch_surfaces_http_status_without_leaking_upstream_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Web_Scraping.search import dispatch

    def _raise_http_429(**_kwargs: Any) -> Any:
        raise NetworkError("Brave search HTTP 429: secret-upstream-body", status_code=429)

    monkeypatch.setattr(dispatch, "search_web_brave", _raise_http_429)

    out = dispatch.perform_websearch(
        search_engine="brave",
        search_query="test",
        content_country="US",
        search_lang="en",
        output_lang="en",
        result_count=5,
    )

    assert out["processing_error"] == "Error performing web search (HTTP 429)"
    assert "secret-upstream-body" not in out["processing_error"]


# ---------------------------------------------------------------------------
# 2. X-RateLimit-Reset unit consistency & non-positive Retry-After clamping
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_kanban_rate_limit_retry_after_clamped_to_at_least_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.api.v1.API_Deps import kanban_deps

    now = 1_700_000_100
    monkeypatch.setattr(kanban_deps, "_is_explicit_pytest_runtime", lambda: False)
    monkeypatch.setattr(kanban_deps, "_is_test_mode", lambda: False)
    monkeypatch.setattr(kanban_deps.time, "time", lambda: float(now))
    monkeypatch.setattr(
        kanban_deps,
        "check_kanban_rate_limit",
        lambda _uid, _action: (
            False,
            {"limit": 10, "remaining": 0, "reset": now - 5, "window_seconds": 60},
        ),
    )

    dep = kanban_deps.kanban_rate_limit("kanban.boards.create")
    with pytest.raises(HTTPException) as exc_info:
        await dep(current_user=SimpleNamespace(id=42))

    assert exc_info.value.status_code == 429
    assert exc_info.value.headers is not None
    assert int(exc_info.value.headers["Retry-After"]) >= 1
    assert exc_info.value.headers["Retry-After"] == "1"


@pytest.mark.asyncio
async def test_evaluations_rate_limit_headers_consistent_epoch_and_delta() -> None:
    from tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_auth import (
        _apply_rate_limit_headers,
    )
    from tldw_Server_API.app.core.Evaluations.user_rate_limiter import (
        RateLimitConfig,
        UserRateLimiter,
        UserTier,
    )

    class _FakeLimiter:
        async def get_usage_summary(self, _user_id: str) -> dict[str, Any]:
            return {
                "tier": "free",
                "limits": {"per_minute": {"evaluations": 10}, "daily": {"evaluations": 100}},
                "usage": {},
                "remaining": {"daily_evaluations": 99, "daily_tokens": 5000},
            }

    resp = Response()
    before = int(time.time())
    await _apply_rate_limit_headers(
        _FakeLimiter(),
        "user-1",
        resp,
        {"requests_remaining": 9, "reset_seconds": 45},
    )
    after = int(time.time())

    assert resp.headers["RateLimit-Reset"] == "45"
    x_reset = int(resp.headers["X-RateLimit-Reset"])
    assert before + 45 <= x_reset <= after + 45

    limiter_headers = UserRateLimiter._generate_rate_limit_headers(
        object(),  # type: ignore[arg-type]  # pure helper only inspects arguments
        "user-1",
        RateLimitConfig.for_tier(UserTier.FREE),
        {"limit": 10, "requests_remaining": 9, "reset_seconds": 45},
        {"evaluations_remaining": 99, "tokens_remaining": 5000},
    )["headers"]
    limiter_x_reset = int(limiter_headers["X-RateLimit-Reset"])
    assert abs(x_reset - limiter_x_reset) <= 2

    # reset_seconds=0 must clamp to 1 second, NOT fall back to 60 via `or 60`
    zero_resp = Response()
    z_before = int(time.time())
    await _apply_rate_limit_headers(
        _FakeLimiter(),
        "user-1",
        zero_resp,
        {"requests_remaining": 0, "reset_seconds": 0},
    )
    z_after = int(time.time())
    assert zero_resp.headers["RateLimit-Reset"] == "1"
    z_x_reset = int(zero_resp.headers["X-RateLimit-Reset"])
    assert z_before + 1 <= z_x_reset <= z_after + 1

    zero_limiter_headers = UserRateLimiter._generate_rate_limit_headers(
        object(),  # type: ignore[arg-type]  # pure helper only inspects arguments
        "user-1",
        RateLimitConfig.for_tier(UserTier.FREE),
        {"limit": 10, "requests_remaining": 0, "reset_seconds": 0},
        {"evaluations_remaining": 99, "tokens_remaining": 5000},
    )["headers"]
    assert z_before + 1 <= int(zero_limiter_headers["X-RateLimit-Reset"]) <= int(time.time()) + 1


# ---------------------------------------------------------------------------
# 3. Chat/chat_dictionary.py token budget estimation
# ---------------------------------------------------------------------------


def test_chat_dictionary_token_budget_uses_char_token_estimate_for_cjk_and_json() -> None:
    from tldw_Server_API.app.core.Chat.chat_dictionary import (
        ChatDictionary,
        TokenBudgetExceededWarning,
        calculate_token_usage,
        enforce_token_budget,
    )

    cjk_entry = ChatDictionary(key="cjk", content="人工智能模型令牌预算测试" * 10)  # 120 chars, 1 whitespace word
    json_entry = ChatDictionary(key="json", content='{"key":"' + ("x" * 200) + '"}')

    assert calculate_token_usage([cjk_entry]) >= 30
    assert calculate_token_usage([json_entry]) >= 50

    with pytest.warns(TokenBudgetExceededWarning):
        kept = enforce_token_budget([cjk_entry, json_entry], max_tokens=10)
    assert kept == []


# ---------------------------------------------------------------------------
# 4. Lifespan scheduler/cleanup wiring & MCP modules
# ---------------------------------------------------------------------------


def test_maintenance_schedulers_wire_ingestion_sources_scheduler_and_media_files_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.services import startup_maintenance_schedulers as maint
    from tldw_Server_API.app.services.lifecycle_worker_specs import WorkerLifecycleContext

    specs = {spec.name: spec for spec in maint.provide_maintenance_scheduler_worker_specs()}
    assert "ingestion_sources_scheduler" in specs
    assert "media_files_cleanup" in specs

    ctx = WorkerLifecycleContext(
        app=FastAPI(),
        settings={},
        test_mode=True,
        route_enabled=lambda *_a, **_kw: True,
        logger=None,
        startup_guard_exceptions=(),
        import_exceptions=(),
    )

    monkeypatch.delenv("INGESTION_SOURCES_SCHEDULER_ENABLED", raising=False)
    monkeypatch.delenv("MEDIA_FILES_CLEANUP_ENABLED", raising=False)
    assert specs["ingestion_sources_scheduler"].enabled(ctx) is False
    assert specs["media_files_cleanup"].enabled(ctx) is False

    monkeypatch.setenv("INGESTION_SOURCES_SCHEDULER_ENABLED", "true")
    monkeypatch.setenv("MEDIA_FILES_CLEANUP_ENABLED", "true")
    assert specs["ingestion_sources_scheduler"].enabled(ctx) is True
    assert specs["media_files_cleanup"].enabled(ctx) is True

    handles = maint.MaintenanceSchedulerHandles()
    assert hasattr(handles, "ingestion_sources_scheduler_task")
    assert hasattr(handles, "media_files_cleanup_task")


@pytest.mark.asyncio
async def test_maintenance_schedulers_start_and_stop_new_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.services import startup_maintenance_schedulers as maint
    from tldw_Server_API.app.services.lifecycle_worker_specs import WorkerLifecycleContext
    from tldw_Server_API.app.services.lifecycle_workers import (
        ShutdownPhase,
        WorkerInventory,
        stop_registered_workers,
    )

    ctx = WorkerLifecycleContext(
        app=FastAPI(),
        settings={},
        test_mode=True,
        route_enabled=lambda *_a, **_kw: True,
        logger=None,
        startup_guard_exceptions=(),
        import_exceptions=(),
    )

    # 1. WorkerSpec factory start/stop for ingestion_sources_scheduler
    ing_started = asyncio.Event()
    ing_stopped: list[asyncio.Task[Any]] = []

    async def _fake_start_ing() -> asyncio.Task[None]:
        async def _loop() -> None:
            ing_started.set()
            await asyncio.Event().wait()

        return asyncio.create_task(_loop(), name="ingestion-sources-scheduler-test")

    async def _fake_stop_ing(task: asyncio.Task[Any] | None) -> None:
        if task is not None:
            ing_stopped.append(task)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    monkeypatch.setattr(maint, "_start_ingestion_sources_scheduler_service", _fake_start_ing)
    monkeypatch.setattr(maint, "_stop_ingestion_sources_scheduler_service", _fake_stop_ing)

    specs = {spec.name: spec for spec in maint.provide_maintenance_scheduler_worker_specs()}
    ing_stop = asyncio.Event()
    assert specs["ingestion_sources_scheduler"].factory is not None
    ing_lifecycle = asyncio.create_task(specs["ingestion_sources_scheduler"].factory(ctx, ing_stop))
    await asyncio.wait_for(ing_started.wait(), timeout=1.0)
    ing_stop.set()
    await asyncio.wait_for(ing_lifecycle, timeout=1.0)
    assert len(ing_stopped) == 1

    # 2. WorkerSpec factory start/stop for media_files_cleanup
    media_started = asyncio.Event()
    media_exited = asyncio.Event()

    async def _fake_media_loop(stop_event: asyncio.Event) -> None:
        media_started.set()
        await stop_event.wait()
        media_exited.set()

    monkeypatch.setattr(maint, "_run_media_files_cleanup_loop", _fake_media_loop)

    specs = {spec.name: spec for spec in maint.provide_maintenance_scheduler_worker_specs()}
    media_stop = asyncio.Event()
    assert specs["media_files_cleanup"].factory is not None
    media_lifecycle = asyncio.create_task(specs["media_files_cleanup"].factory(ctx, media_stop))
    await asyncio.wait_for(media_started.wait(), timeout=1.0)
    media_stop.set()
    await asyncio.wait_for(media_lifecycle, timeout=1.0)
    assert media_exited.is_set()

    # 3. start_maintenance_schedulers(worker_inventory=...) wires shutdown_callback & stop_event
    ing_started.clear()
    ing_stopped.clear()
    media_started.clear()
    media_exited.clear()

    monkeypatch.setattr(maint, "_env_enabled", lambda _key: False)
    monkeypatch.setenv("INGESTION_SOURCES_SCHEDULER_ENABLED", "true")
    monkeypatch.setenv("MEDIA_FILES_CLEANUP_ENABLED", "true")

    app = FastAPI()
    inventory = WorkerInventory(app)
    handles = await maint.start_maintenance_schedulers(worker_inventory=inventory)

    assert handles.ingestion_sources_scheduler_task is not None
    assert handles.media_files_cleanup_task is not None
    await asyncio.wait_for(ing_started.wait(), timeout=1.0)
    await asyncio.wait_for(media_started.wait(), timeout=1.0)

    registered = {h.name: h for h in inventory.handles}
    assert registered["ingestion_sources_scheduler"].shutdown_callback is not None
    assert registered["media_files_cleanup"].stop_event is not None

    await stop_registered_workers(
        app,
        inventory.handles_for_phase(ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN),
        stopped_names_attr="_tldw_stopped_maintenance_workers",
        log_label="maintenance",
    )
    assert len(ing_stopped) == 1
    assert media_exited.is_set()


def test_mcp_modules_yaml_registers_chats_and_characters_for_knowledge_search() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "tldw_Server_API/Config_Files/mcp_modules.yaml").read_text(encoding="utf-8"))
    modules = {entry["id"]: entry for entry in cfg["modules"]}

    for mod_id, expected_class in (
        ("chats", "tldw_Server_API.app.core.MCP_unified.modules.implementations.chats_module:ChatsModule"),
        ("characters", "tldw_Server_API.app.core.MCP_unified.modules.implementations.characters_module:CharactersModule"),
    ):
        assert mod_id in modules
        assert modules[mod_id]["enabled"] is True
        assert modules[mod_id]["class"] == expected_class
        mod_path, cls_name = expected_class.split(":", 1)
        mod = importlib.import_module(mod_path)
        assert hasattr(mod, cls_name)


# ---------------------------------------------------------------------------
# 5. Config keys, ignored API params, & batch aggregate_metrics
# ---------------------------------------------------------------------------


def test_streaming_max_response_size_mb_honored_from_chat_config() -> None:
    from tldw_Server_API.app.core.Chat import streaming_utils

    assert streaming_utils._resolve_max_response_size_bytes(
        {"streaming_max_response_size_mb": 25},
        env={},
    ) == 25 * 1024 * 1024
    assert streaming_utils._resolve_max_response_size_bytes(
        {"streaming_max_response_size_bytes": 4096, "streaming_max_response_size_mb": 25},
        env={},
    ) == 4096
    assert streaming_utils._resolve_max_response_size_bytes(
        {"streaming_max_response_size_mb": 25},
        env={"STREAMING_MAX_RESPONSE_SIZE_BYTES": "8192"},
    ) == 8192


def test_max_request_size_chars_honors_bytes_alias_and_config_txt_keys() -> None:
    from tldw_Server_API.app.core.config_sections.chat import max_request_size_chars

    alias_parser = configparser.ConfigParser()
    alias_parser.add_section("Chat-Module")
    alias_parser.set("Chat-Module", "max_request_size_bytes", "250000")
    assert max_request_size_chars(alias_parser, env={}) == 250000

    config_text = (REPO_ROOT / "tldw_Server_API/Config_Files/config.txt").read_text(encoding="utf-8")
    assert "custom_openai_api_api_retry" not in config_text
    assert "custom_openai2_api_api_retry" not in config_text
    assert "custom_openai_api_retry = 3" in config_text
    assert "custom_openai_api_retry_delay = 1" in config_text
    assert "custom_openai2_api_retry = 3" in config_text
    assert "custom_openai2_api_retry_delay = 1" in config_text


@pytest.mark.asyncio
@pytest.mark.parametrize("is_admin", [True, False])
async def test_create_embeddings_abtest_rejects_run_immediately_without_persisting(
    monkeypatch: pytest.MonkeyPatch,
    is_admin: bool,
) -> None:
    from tldw_Server_API.app.api.v1.endpoints.evaluations import (
        evaluations_embeddings_abtest as abtest_ep,
    )
    from tldw_Server_API.app.api.v1.schemas.embeddings_abtest_schemas import (
        EmbeddingsABTestCreateRequest,
        EmbeddingsABTestCreateResponse,
    )
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    assert set(get_args(EmbeddingsABTestCreateResponse.model_fields["status"].annotation)) == {
        "pending",
        "created",
    }

    fake_db = MagicMock()
    fake_svc = SimpleNamespace(db=fake_db)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.unified_evaluation_service.get_unified_evaluation_service_for_user",
        lambda _uid: fake_svc,
    )
    audit_mock = AsyncMock()
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.audit_adapter.log_evaluation_created_async",
        audit_mock,
    )

    payload = EmbeddingsABTestCreateRequest.model_validate(
        {
            "name": "immediate-test",
            "run_immediately": True,
            "config": {
                "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
                "media_ids": [],
                "retrieval": {"k": 3, "search_mode": "vector"},
                "queries": [{"text": "hello"}],
                "metric_level": "media",
            },
        }
    )

    user = User(
        id=1 if is_admin else 2,
        username="admin" if is_admin else "regular",
        email=None,
        is_active=True,
        role="admin" if is_admin else "user",
    )

    with pytest.raises(HTTPException) as exc_info:
        await abtest_ep.create_embeddings_abtest(
            payload=payload,
            user_ctx="key",
            _=None,
            current_user=user,
            idempotency_key=None,
            response=Response(),
        )

    assert exc_info.value.status_code == 422
    assert "/run" in str(exc_info.value.detail)
    fake_db.create_or_get_abtest.assert_not_called()
    audit_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_reprocess_media_wires_force_regenerate_embeddings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from fastapi import BackgroundTasks

    from tldw_Server_API.app.api.v1.endpoints.media import reprocess as reprocess_ep
    from tldw_Server_API.app.api.v1.schemas.media_request_models import ReprocessMediaRequest
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    fake_db = MagicMock()
    fake_db.get_media_by_id.return_value = {
        "id": 7,
        "uuid": "u-7",
        "version": 1,
        "type": "document",
        "title": "Doc",
        "url": None,
        "filename": "doc.txt",
        "content": "Some media body text for embedding regeneration.",
    }
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Embeddings.media_embeddings._user_embedding_config",
        lambda: {
            "USER_DB_BASE_DIR": str(tmp_path),
            "embedding_provider": "openai",
            "embedding_model": "text-embedding-3-small",
        },
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Embeddings.provider_runtime._refuse_admin_denied_provider",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.api.v1.utils.rag_cache.invalidate_rag_caches",
        lambda *_a, **_kw: None,
    )

    bg = BackgroundTasks()
    payload = ReprocessMediaRequest(
        perform_chunking=False,
        generate_embeddings=False,
        force_regenerate_embeddings=True,
    )
    res = await reprocess_ep.reprocess_media_item(
        payload=payload,
        background_tasks=bg,
        media_id=7,
        db=fake_db,
        current_user=User(id=1, username="tester", email=None, is_active=True),
    )

    assert res.embeddings_started is True
    assert len(bg.tasks) == 1
    fake_db.update_media_reprocess_state.assert_called_once()
    assert fake_db.update_media_reprocess_state.call_args.kwargs["reset_vector_processing"] is True


def test_batch_evaluation_computes_real_aggregate_metrics() -> None:
    from tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_unified import (
        _compute_batch_aggregate_metrics,
    )

    results = [
        {
            "evaluation_id": "e1",
            "status": "completed",
            "results": {
                "overall_score": 0.8,
                "passed": True,
                "latency_ms": 120.5,
                "processing_time_ms": 140.0,
                "timestamp": 1700000001,
                "item_id": 101,
                "token_count": 350,
                "metrics": {"fluency": {"score": 0.9}, "coherence": {"score": 0.7}},
            },
        },
        {
            "evaluation_id": "e2",
            "status": "completed",
            "results": {
                "overall_score": 0.6,
                "passed": False,
                "latency_ms": 220.5,
                "processing_time_ms": 250.0,
                "timestamp": 1700000002,
                "item_id": 102,
                "token_count": 410,
                "metrics": {"fluency": {"score": 0.5}, "coherence": {"score": 0.9}},
            },
        },
        {"evaluation_id": None, "status": "failed", "error": "Evaluation item failed"},
    ]

    agg = _compute_batch_aggregate_metrics(results, total_items=3, successful=2)
    assert math.isclose(agg["success_rate"], 2 / 3, rel_tol=1e-5)
    assert math.isclose(agg["overall_score_mean"], 0.7, rel_tol=1e-5)
    assert math.isclose(agg["overall_score_min"], 0.6, rel_tol=1e-5)
    assert math.isclose(agg["overall_score_max"], 0.8, rel_tol=1e-5)
    assert math.isclose(agg["passed_mean"], 0.5, rel_tol=1e-5)
    assert math.isclose(agg["fluency_mean"], 0.7, rel_tol=1e-5)
    assert math.isclose(agg["fluency_min"], 0.5, rel_tol=1e-5)
    assert math.isclose(agg["fluency_max"], 0.9, rel_tol=1e-5)

    for excluded in ("latency_ms", "processing_time_ms", "timestamp", "item_id", "token_count"):
        assert f"{excluded}_mean" not in agg
        assert f"{excluded}_min" not in agg
        assert f"{excluded}_max" not in agg

    # Duplicate key appearing in both metrics map and top-level item_results is counted once per item.
    dedup_agg = _compute_batch_aggregate_metrics(
        [
            {"status": "completed", "results": {"overall_score": 0.2, "metrics": {"overall_score": 0.8}}},
            {"status": "completed", "results": {"overall_score": 0.4}},
        ],
        total_items=2,
        successful=2,
    )
    assert math.isclose(dedup_agg["overall_score_mean"], 0.6, rel_tol=1e-5)
    assert math.isclose(dedup_agg["overall_score_min"], 0.4, rel_tol=1e-5)
    assert math.isclose(dedup_agg["overall_score_max"], 0.8, rel_tol=1e-5)


def test_sync_v2_push_honors_last_known_cursor_when_base_server_cursor_unset() -> None:
    from tldw_Server_API.app.api.v1.endpoints.sync import push_sync_v2_envelopes
    from tldw_Server_API.app.api.v1.schemas.sync_v2_models import SyncPushRequest
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    captured: dict[str, Any] = {}

    class _FakeSyncService:
        def push(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return SimpleNamespace(
                dataset_id=kwargs["dataset_id"],
                accepted=[],
                rejected=[],
                conflicts=[],
                next_cursor="42",
                personal_context_exchange=None,
            )

        def verify_notes_sync_output(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    req = SyncPushRequest(
        dataset_id="ds-1",
        device_id="dev-1",
        base_server_cursor=None,
        last_known_cursor="17",
        envelopes=[],
    )
    assert req.base_server_cursor == 17
    push_sync_v2_envelopes(
        request=req,
        user=User(id=1, username="u", email=None, is_active=True),
        service=_FakeSyncService(),  # type: ignore[arg-type]  # stub sync service for unit test
    )
    assert captured["base_server_cursor"] == 17


@pytest.mark.parametrize("bad_cursor", ["-1", "+1", "1_000", "\u0661\u0662", "not-an-int", "1.5"])
def test_sync_v2_push_rejects_invalid_last_known_cursor_via_pydantic(bad_cursor: str) -> None:
    from tldw_Server_API.app.api.v1.schemas.sync_v2_models import SyncPushRequest

    with pytest.raises(ValidationError, match="last_known_cursor"):
        SyncPushRequest(
            dataset_id="ds-1",
            device_id="dev-1",
            base_server_cursor=None,
            last_known_cursor=bad_cursor,
            envelopes=[],
        )


def test_sync_v2_push_rejects_conflicting_base_and_last_known_cursor() -> None:
    from tldw_Server_API.app.api.v1.schemas.sync_v2_models import SyncPushRequest

    with pytest.raises(ValidationError, match="conflicts with base_server_cursor"):
        SyncPushRequest(
            dataset_id="ds-1",
            device_id="dev-1",
            base_server_cursor=10,
            last_known_cursor="17",
            envelopes=[],
        )


@pytest.mark.asyncio
async def test_ingest_web_content_perform_chunking_produces_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.api.v1.endpoints.media import ingest_web_content as ep
    from tldw_Server_API.app.api.v1.schemas.media_request_models import IngestWebContentRequest
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    async def _fake_orchestrate(**_kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "url": "https://example.com/a",
                "title": "Test",
                "content": "First sentence about systems. Second sentence about contracts. Third sentence here.",
                "metadata": {},
            }
        ]

    monkeypatch.setattr(
        "tldw_Server_API.app.services.web_scraping_service.ingest_web_content_orchestrate",
        _fake_orchestrate,
    )
    req = IngestWebContentRequest(
        urls=["https://example.com/a"],
        scrape_method="individual",
        perform_chunking=True,
        summarize_content=False,
    )
    out = await ep.ingest_web_content(
        request=req,
        http_request=SimpleNamespace(state=SimpleNamespace(), headers={}),  # type: ignore[arg-type]  # stub request for unit test
        background_tasks=MagicMock(),
        token=None,
        db=MagicMock(),
        usage_log=MagicMock(),
        current_user=User(id=1, username="u", email=None, is_active=True),
    )
    item = out["results"][0]
    assert isinstance(item.get("chunks"), list)
    assert len(item["chunks"]) >= 1
    assert item["chunk_count"] == len(item["chunks"])


@pytest.mark.asyncio
async def test_ingest_web_content_chunking_failure_falls_back_to_empty_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.api.v1.endpoints.media import ingest_web_content as ep
    from tldw_Server_API.app.api.v1.schemas.media_request_models import IngestWebContentRequest
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    async def _fake_orchestrate(**_kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "url": "https://example.com/a",
                "title": "Test",
                "content": "Some scraped body text.",
                "metadata": {},
            }
        ]

    def _boom(*_args: Any, **_kwargs: Any) -> list[Any]:
        raise RuntimeError("secret-chunker-internal-detail")

    monkeypatch.setattr(
        "tldw_Server_API.app.services.web_scraping_service.ingest_web_content_orchestrate",
        _fake_orchestrate,
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Chunking.improved_chunking_process", _boom)

    warnings: list[str] = []
    sink_id = logger.add(lambda m: warnings.append(str(m)), level="WARNING")
    try:
        req = IngestWebContentRequest(
            urls=["https://example.com/a"],
            scrape_method="individual",
            perform_chunking=True,
            summarize_content=False,
        )
        out = await ep.ingest_web_content(
            request=req,
            http_request=SimpleNamespace(state=SimpleNamespace(), headers={}),  # type: ignore[arg-type]  # stub request for unit test
            background_tasks=MagicMock(),
            token=None,
            db=MagicMock(),
            usage_log=MagicMock(),
            current_user=User(id=1, username="u", email=None, is_active=True),
        )
    finally:
        logger.remove(sink_id)

    assert out["status"] == "success"
    item = out["results"][0]
    assert item["chunks"] == []
    assert item["chunk_count"] == 0
    assert any("RuntimeError" in w for w in warnings)
    assert all("secret-chunker-internal-detail" not in w for w in warnings)


# ---------------------------------------------------------------------------
# 6. Metrics collisions, missing registrations, log storms, & main.py F821
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tts_metrics_register_without_bucket_collision_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tldw_Server_API.app.core.TTS.tts_service_v2 as tts_service_v2
    from tldw_Server_API.app.core.Metrics.metrics_manager import MetricsRegistry

    registry = MetricsRegistry()
    monkeypatch.setattr(tts_service_v2, "get_metrics_registry", lambda: registry)

    warnings: list[str] = []
    sink_id = logger.add(lambda m: warnings.append(str(m)), level="WARNING")
    try:
        service = tts_service_v2.TTSServiceV2()
        await service.shutdown()
    finally:
        logger.remove(sink_id)

    collision_warnings = [w for w in warnings if "already registered with incompatible definition" in w]
    assert collision_warnings == []


def test_notes_graph_metrics_registered_without_unregistered_warnings() -> None:
    from tldw_Server_API.app.core.Metrics.metrics_manager import MetricsRegistry

    registry = MetricsRegistry()
    warnings: list[str] = []
    sink_id = logger.add(lambda m: warnings.append(str(m)), level="WARNING")
    try:
        registry.increment("notes_graph_cache_hits_total")
        registry.increment("notes_graph_cache_misses_total")
        registry.observe("notes_graph_generation_duration_seconds", 0.05)
        registry.increment("notes_graph_nodes_total", value=3, labels={"type": "note"})
        registry.increment("notes_graph_truncation_total", labels={"reason": "max_nodes"})
    finally:
        logger.remove(sink_id)

    assert [w for w in warnings if "not registered" in w] == []


@pytest.mark.asyncio
async def test_standalone_html_closed_warning_deduplicated_across_poll_ticks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.services import startup_content_jobs_pollers as pollers
    from tldw_Server_API.app.services.lifecycle_worker_specs import WorkerLifecycleContext

    class DigestKeyConfigError(RuntimeError):
        pass

    app = FastAPI()
    ctx = WorkerLifecycleContext(
        app=app,
        settings={},
        test_mode=True,
        route_enabled=lambda *_a, **_kw: True,
        logger=None,
        startup_guard_exceptions=(),
        import_exceptions=(),
    )

    monkeypatch.setattr(pollers, "_standalone_html_jobs_manager", lambda: MagicMock())

    def _raise_digest_error(*_args: Any, **_kwargs: Any) -> Any:
        raise DigestKeyConfigError("missing secret key value xyz")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Slides.standalone_html_config.load_standalone_html_config",
        _raise_digest_error,
    )

    warnings: list[str] = []
    sink_id = logger.add(lambda m: warnings.append(str(m)), level="WARNING")
    try:
        await pollers._build_standalone_html_generation_runtime(ctx)
        await pollers._build_standalone_html_generation_runtime(ctx)
        await pollers._build_standalone_html_generation_runtime(ctx)
    finally:
        logger.remove(sink_id)

    closed_warnings = [w for w in warnings if "Standalone HTML generation remains closed" in w]
    assert len(closed_warnings) == 1
    assert "DigestKeyConfigError" in closed_warnings[0]
    assert "missing secret key value xyz" not in closed_warnings[0]


# ---------------------------------------------------------------------------
# 7. .env.example, Dockerfiles, config.txt, README.md, & Docs alignment
# ---------------------------------------------------------------------------


def test_env_example_bedrock_safety_and_next_public_key_commented() -> None:
    text = (REPO_ROOT / "tldw_Server_API/Config_Files/.env.example").read_text(encoding="utf-8")

    assert "BEDROCK_API_BASE_URL=https://api.openai.com" not in text
    assert "BEDROCK_API_KEY=${OPENAI_API_KEY}" not in text
    assert "\nNEXT_PUBLIC_X_API_KEY=" not in text
    assert "forbidden in production" not in text
    assert "validate-networking-config.mjs" not in text
    assert "\nSERPER_API_KEY=" in text
    assert "Dockerfiles/Monitoring/docker-compose.production.yml" in text


def test_dockerfiles_prometheus_mount_and_worker_healthcheck() -> None:
    emb_compose = (REPO_ROOT / "Dockerfiles/docker-compose.embeddings.yml").read_text(encoding="utf-8")
    assert "../tldw_Server_API/Config_Files/prometheus.yml:/etc/prometheus/prometheus.yml" in emb_compose
    assert "../Config_Files/prometheus.yml:/etc/prometheus/prometheus.yml" not in emb_compose

    worker_df = (REPO_ROOT / "Dockerfiles/Dockerfile.worker").read_text(encoding="utf-8")
    assert 'python -c "import sys; sys.exit(0)"' not in worker_df
    assert "redis_worker" in worker_df
    assert "/proc/1/cmdline" in worker_df


def test_docs_alignment_offline_setup_security_env_vars_readme() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Python 3.11+" not in readme
    assert "Prometheus metrics exposed at `/metrics` and `/api/v1/metrics`." not in readme
    assert "`tldw_Server_API/Config_Files/prometheus.yml`" in readme
    assert "forbidden in production" not in readme
    assert "validate-networking-config.mjs" not in readme

    offline = (REPO_ROOT / "Docs/Deployment/offline-air-gapped.md").read_text(encoding="utf-8")
    assert "/api/v1/health" not in offline
    assert "[Search-Engines]\nenabled = false" not in offline
    assert "[Web-Scraping]\nenabled = false" not in offline
    assert "llm_api_url =" not in offline
    assert "whisper_model = medium" not in offline
    assert "http://127.0.0.1:11434/v1" in offline
    assert "http://127.0.0.1:11434/api/chat" not in offline

    first_time = (REPO_ROOT / "Docs/Deployment/First_Time_Production_Setup.md").read_text(encoding="utf-8")
    assert '-F "media_type=pdf"' in first_time or "-F media_type=pdf" in first_time
    assert '{"url":"https://example.com/sample.pdf"}' not in first_time

    enc_doc = (REPO_ROOT / "Docs/Security/WORKFLOWS_ARTIFACT_ENC_KEY.md").read_text(encoding="utf-8")
    assert "fail" in enc_doc.lower() and "multi_user" in enc_doc

    env_vars = (REPO_ROOT / "Docs/Published/Env_Vars.md").read_text(encoding="utf-8")
    assert "Dockerfiles/docker-compose.pg.yml" in env_vars
    assert "PUBLIC_WEB_BASE_URL" in env_vars
    for var_name in (
        "MEDIA_FILES_CLEANUP_ENABLED",
        "MEDIA_FILES_CLEANUP_INTERVAL_SEC",
        "MEDIA_FILES_CLEANUP_GRACE_DAYS",
        "INGESTION_SOURCES_SCHEDULER_ENABLED",
        "INGESTION_SOURCES_SCHEDULER_SCAN_SEC",
    ):
        assert var_name in env_vars
    assert "Dockerfile.prod" in env_vars
    assert "docker-compose.single-user.yml" in env_vars

    config_text = (REPO_ROOT / "tldw_Server_API/Config_Files/config.txt").read_text(encoding="utf-8")
    assert "Currently reserved / unwired" in config_text
