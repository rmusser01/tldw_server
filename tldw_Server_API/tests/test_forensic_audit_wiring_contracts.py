"""Regression tests for Workstream D (TASK-18269): wiring, HTTP/unit contracts, metrics/logs, and docs/config."""

from __future__ import annotations

import configparser
import importlib
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import yaml
from fastapi import FastAPI, HTTPException, Response
from loguru import logger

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

    with pytest.raises(NetworkError, match=str(status_code)):
        brave.search_web_brave(
            search_term="test",
            country="US",
            search_lang="en",
            ui_lang="en",
            result_count=5,
            brave_api_key="test-key",
        )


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

    with pytest.raises(NetworkError, match=str(status_code)):
        duckduckgo.search_web_duckduckgo("python testing")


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
async def test_create_embeddings_abtest_wires_run_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.api.v1.endpoints.evaluations import (
        evaluations_embeddings_abtest as abtest_ep,
    )
    from tldw_Server_API.app.api.v1.schemas.embeddings_abtest_schemas import (
        EmbeddingsABTestCreateRequest,
        EmbeddingsABTestStatusResponse,
    )
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    fake_db = MagicMock()
    fake_db.create_or_get_abtest.return_value = ("abtest_imm_1", False)
    fake_svc = SimpleNamespace(db=fake_db)
    monkeypatch.setattr(
        abtest_ep._unified_evaluation_service,
        "get_unified_evaluation_service_for_user",
        lambda _uid: fake_svc,
    )
    monkeypatch.setattr(
        abtest_ep._audit_adapter,
        "log_evaluation_created_async",
        AsyncMock(),
    )

    run_calls: list[dict[str, Any]] = []

    async def _fake_start_run(**kwargs: Any) -> EmbeddingsABTestStatusResponse:
        run_calls.append(kwargs)
        return EmbeddingsABTestStatusResponse(test_id=kwargs["test_id"], status="running", progress={"phase": 0.05})

    monkeypatch.setattr(abtest_ep, "_start_embeddings_abtest_run", _fake_start_run)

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

    admin_principal = AuthPrincipal(
        kind="user",
        user_id=1,
        api_key_id=None,
        subject="tester",
        token_type="single_user",
        jti=None,
        roles=["admin"],
        permissions=["system.admin"],
        is_admin=True,
        org_ids=[],
        team_ids=[],
    )

    resp = await abtest_ep.create_embeddings_abtest(
        payload=payload,
        user_ctx="key",
        _=None,
        current_user=User(id=1, username="tester", email=None, is_active=True),
        idempotency_key=None,
        response=Response(),
        media_db=None,
        principal=admin_principal,
    )

    assert len(run_calls) == 1
    assert run_calls[0]["test_id"] == "abtest_imm_1"
    assert resp.test_id == "abtest_imm_1"
    assert resp.status == "running"


@pytest.mark.asyncio
async def test_reprocess_media_wires_force_regenerate_embeddings(
    monkeypatch: pytest.MonkeyPatch,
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
    monkeypatch.setattr(reprocess_ep, "reserve_media_generation", lambda *_a, **_kw: 99)
    monkeypatch.setattr(reprocess_ep, "unimplemented_provider_message", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Embeddings.provider_runtime._refuse_admin_denied_provider",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(reprocess_ep._rag_cache, "invalidate_rag_caches", lambda *_a, **_kw: None)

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
                "metrics": {"fluency": {"score": 0.9}, "coherence": {"score": 0.7}},
            },
        },
        {
            "evaluation_id": "e2",
            "status": "completed",
            "results": {
                "overall_score": 0.6,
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
    assert math.isclose(agg["fluency_mean"], 0.7, rel_tol=1e-5)
    assert math.isclose(agg["fluency_min"], 0.5, rel_tol=1e-5)
    assert math.isclose(agg["fluency_max"], 0.9, rel_tol=1e-5)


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
    push_sync_v2_envelopes(
        request=req,
        user=User(id=1, username="u", email=None, is_active=True),
        service=_FakeSyncService(),  # type: ignore[arg-type]  # stub sync service for unit test
    )
    assert captured["base_server_cursor"] == 17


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
    assert "Dockerfiles/Monitoring/docker-compose.production.yml" in text


def test_dockerfiles_prometheus_mount_and_worker_healthcheck() -> None:
    emb_compose = (REPO_ROOT / "Dockerfiles/docker-compose.embeddings.yml").read_text(encoding="utf-8")
    assert "../tldw_Server_API/Config_Files/prometheus.yml:/etc/prometheus/prometheus.yml" in emb_compose
    assert "../Config_Files/prometheus.yml:/etc/prometheus/prometheus.yml" not in emb_compose

    worker_df = (REPO_ROOT / "Dockerfiles/Dockerfile.worker").read_text(encoding="utf-8")
    assert 'python -c "import sys; sys.exit(0)"' not in worker_df


def test_docs_alignment_offline_setup_security_env_vars_readme() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Python 3.11+" not in readme
    assert "Prometheus metrics exposed at `/metrics` and `/api/v1/metrics`." not in readme
    assert "`tldw_Server_API/Config_Files/prometheus.yml`" in readme

    offline = (REPO_ROOT / "Docs/Deployment/offline-air-gapped.md").read_text(encoding="utf-8")
    assert "/api/v1/health" not in offline
    assert "[Search-Engines]\nenabled = false" not in offline
    assert "[Web-Scraping]\nenabled = false" not in offline
    assert "llm_api_url =" not in offline
    assert "whisper_model = medium" not in offline

    first_time = (REPO_ROOT / "Docs/Deployment/First_Time_Production_Setup.md").read_text(encoding="utf-8")
    assert '-F "media_type=pdf"' in first_time or "-F media_type=pdf" in first_time
    assert '{"url":"https://example.com/sample.pdf"}' not in first_time

    enc_doc = (REPO_ROOT / "Docs/Security/WORKFLOWS_ARTIFACT_ENC_KEY.md").read_text(encoding="utf-8")
    assert "fail" in enc_doc.lower() and "multi_user" in enc_doc

    env_vars = (REPO_ROOT / "Docs/Published/Env_Vars.md").read_text(encoding="utf-8")
    assert "Dockerfiles/docker-compose.pg.yml" in env_vars
    assert "PUBLIC_WEB_BASE_URL" in env_vars
