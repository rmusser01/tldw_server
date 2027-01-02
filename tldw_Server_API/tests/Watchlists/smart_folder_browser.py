"""Disposable loopback API for the Smart Folder Playwright tests. Never mount in the application."""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

OWNER = 15515


def configure(profile: Path) -> None:
    """Select the disposable stores before any server module reads its settings."""
    if not os.environ.get("TLDW_E2E_API_KEY"):
        raise RuntimeError("Set a synthetic TLDW_E2E_API_KEY for this loopback test")
    profile = profile.resolve()
    config_file = profile / "config.txt"
    config_file.touch()
    os.environ.update(
        TEST_MODE="1",
        TLDW_CONFIG_FILE=str(config_file),
        AUTH_MODE="single_user",
        SINGLE_USER_FIXED_ID=str(OWNER),
        SINGLE_USER_API_KEY=os.environ["TLDW_E2E_API_KEY"],
        TLDW_CONTENT_DB_BACKEND="sqlite",
        USER_DB_BASE_DIR=str(profile / "content"),
        DATABASE_URL=f"sqlite:///{profile.as_posix()}/users.db",
        JOBS_DB_PATH=str(profile / "jobs.db"),
        JOBS_DB_URL="",
        WATCHLISTS_SMART_FOLDER_USERS="",
    )
    # A configured content root takes precedence over the environment. Pin
    # even a previously loaded setting and check the path before any writes.
    from tldw_Server_API.app.core.config import settings
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    settings.USER_DB_BASE_DIR = profile / "content"
    if DatabasePaths.resolve_user_base_directory(OWNER).resolve() != profile / "content" / str(OWNER):
        raise RuntimeError("Smart Folder owner directory outside the disposable profile")


def seed(migrated: bool) -> dict[str, Any]:
    """Register synthetic polls with one shared article, two in-scope copies and one outside."""
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db = WatchlistsDatabase.for_user(OWNER)
    collections = CollectionsDatabase.for_user(OWNER)
    service = DeliveryService(db, collections)
    outside = db.create_watchlist(name="Other news")
    desk = db.create_watchlist(name="Astronomy desk")
    sources = [
        db.create_source(
            name=f"Feed {name}",
            url=f"https://example.org/{name}.xml",
            source_type="rss",
            watchlist_id=outside.id if name == "C" else desk.id,
        )
        for name in "ABC"
    ]
    job = db.create_job(
        name="Daily sky",
        description=None,
        watchlist_id=desk.id,
        scope_json=json.dumps({"sources": [s.id for s in sources]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=None,
        output_prefs_json=None,
    )
    if migrated:
        old = db.record_scraped_item(
            run_id=db.create_run(job.id, status="finished").id,
            job_id=job.id,
            source_id=sources[0].id,
            media_id=None,
            media_uuid=None,
            url="https://example.org/archive",
            title="Archive record",
            summary=None,
            published_at=None,
            tags=[],
            status="ingested",
        )
        db.update_item_flags(old.id, reviewed=True)
    while not service.migrate(limit=10):
        continue
    db.create_item_saved_view(watchlist_id=desk.id, name="Briefing checks", filters={"reviewed": False})
    url = "https://example.org/orbit?ref=paper-A"
    saved = collections.upsert_content_item(
        origin="reading",
        url=url,
        canonical_url=url,
        title="Orbit survey",
        status="saved",
        domain="example.org",
        summary="A new orbit for a tiny moon.",
        word_count=None,
        published_at=None,
        content_hash=None,
    )
    run = db.create_run(job.id, status="running")
    entries = {}
    for source in sources:
        articles = [
            {
                "guid": "orbit",
                "url": url,
                "title": "Orbit survey",
                "summary": "A new orbit for a tiny moon.",
            }
        ]
        if source.name == "Feed A":
            articles.append({"guid": "comet", "url": "https://example.org/comet", "title": "Comet observations"})
        for work in service.stage_poll(
            source, articles, monitor_uid=job.uid, run_id=run.id, origin="feed", require_include=False, response={}
        ):
            result = service.consume(work)
            if not result.item or not result.article:
                raise RuntimeError("Failed to register synthetic poll")
            if result.item.title == "Orbit survey":
                entries[source.name] = result.item.id
                if result.article.id != saved.id:
                    raise RuntimeError("Synthetic poll did not link to the saved article")
                if source.name != "Feed C":
                    db.update_item_flags(result.item.id, queued_for_briefing=True)
    db.update_run(run.id, status="completed")
    os.environ["WATCHLISTS_SMART_FOLDER_USERS"] = str(OWNER)
    return {
        "profile": "migrated" if migrated else "fresh",
        "desk": desk.id,
        "entries": entries,
        "article": saved.id,
        "archive": old.id if migrated else None,
        "run": run.id,
    }


def serve(migrated: bool, port: int) -> None:
    """Use real HTTP handlers and Jobs. Only the embedding transport and auth are local fixtures."""
    from tldw_Server_API.app.api.v1.API_Deps import auth_deps
    from tldw_Server_API.app.api.v1.endpoints import items, reading, watchlists
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
    from tldw_Server_API.app.core.DB_Management.backends.factory import close_all_backends
    from tldw_Server_API.app.core.Embeddings.simplified_config import EmbeddingsConfig, ProviderConfig
    from tldw_Server_API.app.core.Watchlists import folder_embeddings
    from tldw_Server_API.app.services import smart_folder_jobs_worker as jobs

    fixture = seed(migrated)
    registry = EmbeddingsConfig(
        providers=[
            ProviderConfig(name="local", models=["encoder"], api_url="https://embeddings.invalid/v1/embeddings")
        ],
        default_provider="local",
        default_model="encoder",
    )
    calls = 0

    def mock_embeddings(request: httpx.Request) -> httpx.Response:
        """Simulate an outage on the first permitted request to exercise Retry."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [1.0, 0.0]} for i, _ in enumerate(json.loads(request.content)["input"])
                ]
            },
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Run the production worker even though test mode disables the application pollers."""
        stop = asyncio.Event()
        worker = asyncio.create_task(jobs.run_smart_folder_worker(stop))
        try:
            yield
        finally:
            stop.set()
            await worker

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
        allow_methods=["*"],
        allow_headers=["*"],
        allow_credentials=True,
    )
    for router in (items.router, reading.router, watchlists.router):
        app.include_router(router, prefix="/api/v1")

    def reader(request: Request) -> User:
        """Require the local E2E credential supplied by seedAuth."""
        if request.headers.get("x-api-key") != os.environ["SINGLE_USER_API_KEY"]:
            raise HTTPException(401)
        return User(id=OWNER, username="test-reader", is_active=True)

    app.dependency_overrides[get_request_user] = reader
    app.dependency_overrides[auth_deps.get_db_pool] = lambda: None
    app.dependency_overrides[items.get_media_db_for_user] = lambda: None

    @app.get("/api/v1/health/live")
    @app.get("/api/v1/health")
    @app.get("/")
    async def health() -> dict[str, Any]:
        """Let tests reject every server except this disposable instance before making writes."""
        return {"status": "ok", "version": "smart-folder-browser", "fixture": fixture, "calls": calls}

    @app.post("/shutdown")
    async def shutdown() -> None:
        """Let the test runner stop its subprocess gracefully."""
        server.should_exit = True

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False))
    with (
        # Keep the real lease and retry rules. Limit only the empty-queue polling delay in this test.
        patch.object(jobs, "WorkerConfig", partial(jobs.WorkerConfig, backoff_max_seconds=2)),
        patch.object(auth_deps, "enforce_rbac_rate_limit", AsyncMock()),
        patch.object(folder_embeddings.simplified_config, "get_config", return_value=registry),
        patch.object(folder_embeddings, "settings", {}),
        patch.object(folder_embeddings, "_avalidate_egress_or_raise", AsyncMock()),
        patch.object(
            folder_embeddings,
            "create_async_client",
            lambda **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(mock_embeddings)),
        ),
    ):
        try:
            server.run()
        finally:
            close_all_backends()
            # SQLite connection cycles otherwise keep temporary files open on Windows.
            gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=38622)
    parser.add_argument("--migrated", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="smart-folder-browser-") as directory:
        configure(Path(directory))
        serve(args.migrated, args.port)
