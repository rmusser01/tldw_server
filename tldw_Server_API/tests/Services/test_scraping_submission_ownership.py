"""Authenticated ownership across scraping submissions, shared controls and progress."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request

from tldw_Server_API.app.api.v1.API_Deps import DB_Deps
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
from tldw_Server_API.app.api.v1.endpoints import web_scraping as routes
from tldw_Server_API.app.api.v1.endpoints.media.ingest_web_content import ingest_web_content
from tldw_Server_API.app.api.v1.endpoints.media.process_web_scraping import process_web_scraping_endpoint
from tldw_Server_API.app.api.v1.schemas.media_request_models import IngestWebContentRequest, WebScrapingRequest
from tldw_Server_API.app.core.AuthNZ import User_DB_Handling, settings
from tldw_Server_API.app.core.DB_Management.media_db.api import get_media_by_url
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Monitoring import topic_monitoring_service as monitoring
from tldw_Server_API.app.core.Web_Scraping import enhanced_web_scraping as core
from tldw_Server_API.app.core.Web_Scraping.contracts.execution import CrawlOutcome, CrawlReport
from tldw_Server_API.app.core.Workflows.adapters.media.ingest import run_process_media_adapter
from tldw_Server_API.app.services import enhanced_web_scraping_service as services
from tldw_Server_API.app.services.ephemeral_store import ephemeral_storage

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


def _reader(uid: int) -> User:
    return User(id=uid, username=f"reader-{uid}", permissions=["media.read", "media.create", "jobs.read"])


def _article(url: str) -> dict:
    return {"url": url, "title": "Scraped", "content": f"Article for {url}", "extraction_successful": True}


@pytest.fixture
def auth(monkeypatch):
    config = SimpleNamespace(AUTH_MODE="multi_user", SINGLE_USER_FIXED_ID=51)
    monkeypatch.setattr(settings, "get_settings", lambda: config)
    return config


@pytest.fixture
async def service(auth, monkeypatch, tmp_path):
    """Exercise the queue and per-user media dependencies without external fetches."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        monitoring,
        "get_topic_monitoring_service",
        lambda: SimpleNamespace(schedule_evaluate_and_alert=lambda **kw: None),
    )
    monkeypatch.setattr(core, "get_database_dir", lambda: str(tmp_path))
    monkeypatch.setattr(DB_Deps, "_media_db_factories", {})
    monkeypatch.setattr(DB_Deps, "get_content_backend_instance", lambda: None)
    monkeypatch.setattr(DB_Deps.DatabasePaths, "get_media_db_path", lambda uid: tmp_path / f"{uid}.db")
    monkeypatch.setattr(services, "load_and_log_configs", lambda: {})
    svc = services.WebScrapingService()
    svc.scraper = core.EnhancedWebScraper({})
    svc._initialized = True
    monkeypatch.setattr(services, "_web_scraping_service", svc)
    try:
        yield svc
    finally:
        await svc.shutdown()


async def _persist(uid: int) -> dict:
    request = Request({"type": "http"})
    user = _reader(uid)
    with scoped_context(user_id=uid):
        async with asynccontextmanager(DB_Deps.get_media_db_for_user)(request, user) as db:
            return await process_web_scraping_endpoint(
                payload=WebScrapingRequest(
                    scrape_method="Individual URLs", url_input=f"https://example.org/{uid}", perform_chunking=False
                ),
                request=request,
                db=db,
                current_user=user,
                usage_log=SimpleNamespace(),
            )


async def test_normal_submissions_use_independent_media_handles_and_job_owners(service, monkeypatch):
    jobs = {}

    async def execute(job):
        jobs[job.url] = job.job_id
        return _article(job.url)

    monkeypatch.setattr(service.scraper.job_queue, "_execute_job", execute)
    receipts = await asyncio.gather(_persist(7), _persist(9))
    for uid, other, receipt in ((7, 9, receipts[0]), (9, 7, receipts[1])):
        url = f"https://example.org/{uid}"
        with scoped_context(user_id=uid):
            request = Request({"type": "http"})
            async with asynccontextmanager(DB_Deps.get_media_db_for_user)(request, _reader(uid)) as db:
                row = get_media_by_url(db, url)
                assert row["id"] == receipt["media_ids"][0]
                assert row["owner_user_id"] == uid
                assert get_media_by_url(db, f"https://example.org/{other}") is None
        assert (await service.get_job_status(jobs[url], _reader(uid)))["user_id"] == str(uid)
        with pytest.raises(HTTPException) as denied:
            await service.get_job_status(jobs[url], _reader(other))
        assert denied.value.status_code == 403


@pytest.mark.parametrize("mode", ["persist", "ephemeral"])
@pytest.mark.parametrize("user_id", [None, "", 0, -1, True])
async def test_missing_multi_user_owner_rejected_before_initialization(auth, mode, user_id):
    svc = services.WebScrapingService()
    svc.initialize = AsyncMock()
    with pytest.raises(HTTPException) as rejected:
        await svc.process_web_scraping_task("Individual URLs", "https://example.org/", mode=mode, user_id=user_id)
    assert rejected.value.status_code == 401
    svc.initialize.assert_not_awaited()


async def test_direct_persistence_requires_owner_before_database_selection(auth, monkeypatch):
    paths = []

    def path(owner):
        paths.append(owner)
        raise AssertionError("selected database without owner")

    monkeypatch.setattr(services, "get_user_media_db_path", path)
    with pytest.raises(HTTPException) as rejected:
        await services.WebScrapingService()._store_persistent(
            {"articles": []},
            "",
            None,
            perform_chunking=False,
            chunking_mode=None,
            auto_chunking_goal="balanced",
            auto_chunking_use_llm=False,
        )
    assert rejected.value.status_code == 401
    assert not paths


async def test_configured_single_user_owns_queue_and_persistence(service, auth, monkeypatch, tmp_path):
    auth.AUTH_MODE = "single_user"
    uid = auth.SINGLE_USER_FIXED_ID
    jobs = []

    async def execute(job):
        jobs.append(job)
        return _article(job.url)

    monkeypatch.setattr(service.scraper.job_queue, "_execute_job", execute)
    with scoped_context(user_id=uid):
        result = await service.process_web_scraping_task(
            "Individual URLs", "https://example.org/", perform_chunking=False
        )
    assert result["media_ids"]
    assert [job.user_id for job in jobs] == [str(uid)]
    assert (tmp_path / f"{uid}.db").exists()
    assert not (tmp_path / "1.db").exists()


@pytest.mark.parametrize("method", ["url_level", "recursive_scraping"])
async def test_ingestion_submits_authenticated_owner_to_crawl_and_progress(method, service, monkeypatch):
    observed = []

    async def crawl(request, **kwargs):
        observed.append(request.context.user_id)
        return CrawlReport((_article(request.base_url),), CrawlOutcome("completed", "frontier_exhausted", False))

    monkeypatch.setattr(core, "execute_crawl", crawl)
    request = Request({"type": "http"})
    user = _reader(7)
    async with asynccontextmanager(DB_Deps.get_media_db_for_user)(request, user) as db:
        result = await ingest_web_content(
            IngestWebContentRequest(
                scrape_method=method, urls=["https://example.org/"], perform_analysis=False, perform_chunking=False
            ),
            request,
            BackgroundTasks(),
            db=db,
            usage_log=SimpleNamespace(),
            current_user=user,
        )
    assert result["results"]
    assert observed == ["7"]
    task_id = next(iter(service.scraper._progress))
    assert service.scraper.get_progress(task_id, owner_user_id="7")["service_status"] == "completed"


async def test_workflow_uses_execution_owner_instead_of_step_config(service, monkeypatch):
    jobs = []

    async def execute(job):
        jobs.append(job)
        return _article(job.url)

    monkeypatch.setattr(service.scraper.job_queue, "_execute_job", execute)
    monkeypatch.setattr(ephemeral_storage, "store_data", lambda _: "receipt")
    await run_process_media_adapter(
        {"kind": "web_scraping", "url_input": "https://example.org/", "user_id": 97},
        {"user_id": "7"},
    )
    assert [job.user_id for job in jobs] == ["7"]


@asynccontextmanager
async def _client(user: User):
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_request_user] = lambda: user
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def test_denied_lifecycle_keeps_active_jobs_and_owner_cancellation_intact(service, monkeypatch):
    started = asyncio.Queue()
    release = asyncio.Event()

    async def execute(job):
        await started.put(job)
        await release.wait()
        return _article(job.url)

    async def forbidden_lifecycle():
        pytest.fail("Unauthorized request reached lifecycle control")

    monkeypatch.setattr(service.scraper.job_queue, "_execute_job", execute)
    pending = asyncio.create_task(_persist(7))
    try:
        job = await asyncio.wait_for(started.get(), timeout=10)
        async with _client(_reader(9)) as client:
            with monkeypatch.context() as controls:
                controls.setattr(service, "initialize", forbidden_lifecycle)
                controls.setattr(service, "shutdown", forbidden_lifecycle)
                for command in ("initialize", "shutdown"):
                    response = await client.post(f"/web-scraping/service/{command}")
                    assert response.status_code == 403
                    assert response.json()["detail"] == "Platform administrator required"
            path = f"/web-scraping/job/{job.job_id}"
            assert (await client.delete(path)).status_code == 403
        assert service.get_service_status()["active_jobs"] == 1
        assert not pending.done()
        async with _client(_reader(7)) as client:
            assert (await client.get(path)).status_code == 200
            assert (await client.delete(path)).status_code == 200
        release.set()
        assert (await _persist(9))["media_ids"]
    finally:
        release.set()
        await asyncio.gather(pending, return_exceptions=True)


async def test_single_user_administrator_can_control_scraper(service, auth, monkeypatch):
    auth.AUTH_MODE = "single_user"
    monkeypatch.setattr(User_DB_Handling, "get_settings", lambda: auth)
    monkeypatch.setattr(User_DB_Handling, "_single_user_instance", None)
    async with _client(User_DB_Handling.get_single_user_instance()) as client:
        assert (await client.post("/web-scraping/service/initialize")).status_code == 200
        assert (await client.post("/web-scraping/service/shutdown")).status_code == 200
    assert not service._initialized


async def test_live_and_completed_progress_follows_owner_or_verified_admin(service, monkeypatch):
    started = asyncio.Queue()
    release = asyncio.Event()

    async def crawl(request, *, hooks, **kwargs):
        hooks.on_progress({"current_url": request.base_url + "?key=private"})
        await started.put(request.context.user_id)
        await release.wait()
        return CrawlReport((_article(request.base_url),), CrawlOutcome("completed", "frontier_exhausted", False))

    async def submit(uid, mode):
        with scoped_context(user_id=uid):
            return await service.process_web_scraping_task(
                "URL Level", f"https://example.org/{uid}", mode=mode, user_id=uid, url_level=2, perform_chunking=False
            )

    monkeypatch.setattr(core, "execute_crawl", crawl)
    tasks = [asyncio.create_task(submit(7, "persist")), asyncio.create_task(submit(9, "ephemeral"))]
    try:
        for _ in tasks:
            await asyncio.wait_for(started.get(), timeout=10)
        paths = {
            data["owner_user_id"]: f"/web-scraping/progress/{task}" for task, data in service.scraper._progress.items()
        }
        for uid, other in ((7, 9), (9, 7)):
            async with _client(_reader(uid)) as client:
                own = await client.get(paths[str(uid)])
                assert own.json()["progress"]["current_url"] == f"https://example.org/{uid}"
                foreign = await client.get(paths[str(other)], params={"owner_user_id": other, "role": "admin"})
                missing = await client.get("/web-scraping/progress/missing")
                assert foreign.status_code == missing.status_code == 404
                assert foreign.json() == missing.json()
        async with _client(User(id=11, username="manager", permissions=["system.configure"])) as client:
            for uid, path in paths.items():
                response = await client.get(path)
                assert response.status_code == 200
                assert response.json()["progress"]["current_url"] == f"https://example.org/{uid}"
        release.set()
        await asyncio.gather(*tasks)
        async with _client(_reader(7)) as client:
            done = await client.get(paths["7"])
            assert done.json()["status"] == "completed"
            assert done.json()["progress"]["service_status"] == "completed"
            service.scraper._progress.clear()
            assert (await client.get(paths["7"])).status_code == 404
    finally:
        release.set()
        for result in await asyncio.gather(*tasks, return_exceptions=True):
            if isinstance(result, dict) and "ephemeral_id" in result:
                ephemeral_storage.remove_data(result["ephemeral_id"])


async def test_unowned_progress_does_not_grant_access_via_nested_metadata(service):
    service.scraper._set_progress("stale", current_url="https://example.org/private", metadata={"owner_user_id": "7"})
    async with _client(_reader(7)) as client:
        assert (await client.get("/web-scraping/progress/stale")).status_code == 404


async def test_reused_task_id_cannot_rebind_another_owners_progress(service, monkeypatch):
    scraper = service.scraper
    scraper._set_progress("reused", owner_user_id="7", current_url="https://example.org/first")
    crawl = AsyncMock(return_value=CrawlReport((), CrawlOutcome("completed", "frontier_exhausted", False)))
    monkeypatch.setattr(core, "execute_crawl", crawl)
    with pytest.raises(ValueError, match="owner"):
        await scraper._crawl_report(
            "https://example.org/second", profile="enhanced_recursive", options={}, task_id="reused", user_id="9"
        )
    crawl.assert_not_awaited()
    assert scraper.get_progress("reused", owner_user_id="7")["current_url"] == "https://example.org/first"
    assert not scraper.get_progress("reused", owner_user_id="9")
