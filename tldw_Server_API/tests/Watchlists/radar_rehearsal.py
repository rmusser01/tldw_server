"""Local-only browser fixture with real Radar, Media, Workspace and deterministic upstream data."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import uvicorn
from cryptography.fernet import Fernet
from fastapi import Depends, FastAPI, HTTPException, Request


def seed(db: Any) -> None:
    """Replay a fixed upstream record after reopening the catalog between two daily slots."""
    from tldw_Server_API.app.core.DB_Management.research_radar_cards import CardStore
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
    from tldw_Server_API.app.core.Watchlists.academic_cards import verify
    from tldw_Server_API.tests.Watchlists.test_radar_store import spec

    store = CardStore(db)
    monitor = store.create(spec(db.create_watchlist(name="Research").id), "demo")
    db.set_job_schedule_id(monitor["job_id"], "g")
    first = datetime(2026, 12, 17, 8, tzinfo=timezone.utc)
    monitor = store.activate(monitor["id"], 1, "g", first.isoformat())
    abstract = "Measured maize growth in 20 plots."
    locator = "abstract_inverted_index"
    paper = {
        "provider": "openalex",
        "title": "Radar rehearsal paper",
        "record_id": "W123",
        "published_at": (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat(),
        "aliases": {"doi": "10.1234/rehearsal", "openalex": "W123"},
        "abstract": abstract,
        "metadata": {"abstract_status": "available", "abstract_locator": locator},
    }
    for offset in range(2):
        store = CardStore(WatchlistsDatabase("1", backend=db.backend))
        at = first + timedelta(days=offset)
        occurrence = {"trigger": "scheduled", "generation": "g", "slot": at.date().isoformat()}
        run, _ = store.admit(monitor, occurrence, at)
        version, _ = store.progress(monitor, "openalex")
        with patch("tldw_Server_API.app.core.DB_Management.research_radar._now", return_value=at.isoformat()):
            added = store.save_page(monitor, run, "openalex", version, {}, [paper], baseline=False, reset=True)
        if added != 1 - offset:
            raise RuntimeError("Unexpected new-work count after restart")
        if offset == 0:
            with store._write() as conn:
                row = next(store._rows(conn))
                claim = {
                    "field": "method",
                    "start": 0,
                    "end": len(abstract),
                    "text": abstract,
                    "evidence_version": row["oid"],
                }
                verified = verify(json.dumps({"claims": [claim]}), row["oid"], abstract, locator)
                store._save(conn, row, "ready", verified)
        stats = {
            "run_id": run,
            "occurrence": occurrence,
            "status": "succeeded",
            "providers": {"openalex": {"status": "complete", "baseline": False}},
        }
        store.finish(monitor, run, stats, at, None, {})
    if len(store.matches(watchlist_id=1, run_id=None)) != 1:
        raise RuntimeError("Replay must produce one paper")


def build_app(root: Path, single: bool) -> FastAPI:
    """Mount only academic routes with temporary owner databases and isolated auth fixtures."""
    from tldw_Server_API.app.api.v1.API_Deps import auth_deps
    from tldw_Server_API.app.api.v1.endpoints import research_radar as radar
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbFactory
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

    app = FastAPI()
    app.include_router(radar.router, prefix="/api/v1")
    dbs = {
        uid: WatchlistsDatabase(
            str(uid),
            backend=DatabaseBackendFactory.create_backend(
                DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(root / f"watchlists-{uid}.db"))
            ),
        )
        for uid in (1, 2)
    }
    seed(dbs[1])
    notes = {uid: CharactersRAGDB(root / f"notes-{uid}.db", client_id=str(uid)) for uid in dbs}
    notes[1].workspace_store.upsert_workspace("ws-1", "Rehearsal")
    factories = {uid: MediaDbFactory.for_sqlite_path(str(root / f"media-{uid}.db"), str(uid)) for uid in dbs}
    session = factories[1].for_request()
    session.add_media_with_keywords(
        title="Radar rehearsal paper",
        media_type="pdf",
        content="Measured maize growth in 20 plots.",
        keywords=["fixture"],
        url="https://example.org/rehearsal.pdf",
        safe_metadata=json.dumps({"doi": "10.1234/rehearsal"}),
    )
    session.release_context_connection()

    async def account(request: Request) -> int:
        """Switch only between disposable fixture accounts."""
        if request.headers.get("X-API-KEY") == "radar-user-2":
            if single:
                raise HTTPException(401)
            return 2
        return 1

    async def principal(request: Request, uid: int = Depends(account)) -> Any:
        request.state._api_key_scope = ["read", "write"]
        return SimpleNamespace(
            user_id=uid, kind="user", roles=[], permissions=["media.create", "media.read"], api_key_id=uid
        )

    async def media(uid: int = Depends(account)) -> Any:
        db = factories[uid].for_request()
        try:
            yield db
        finally:
            db.release_context_connection()

    @app.get("/api/v1/workspaces/")
    def destinations(uid: int = Depends(account)) -> dict[str, Any]:
        return {"items": notes[uid].workspace_store.list_workspaces()}

    overrides = app.dependency_overrides
    overrides[auth_deps.get_auth_principal] = principal
    overrides[auth_deps.get_request_user] = lambda uid=Depends(account): SimpleNamespace(id=uid)
    overrides[radar.get_watchlists_db_for_user] = lambda uid=Depends(account): dbs[uid]
    overrides[radar.get_media_db_for_user] = media
    overrides[radar._ranking_quota] = lambda: None
    overrides[radar.get_chacha_db_for_user] = lambda uid=Depends(account): notes[uid]
    for dep in (
        auth_deps.get_db_pool,
        auth_deps.check_rate_limit,
        radar.get_usage_event_logger,
        radar.try_get_job_manager,
        *(item.dependency for item in radar.HANDOFF_QUOTAS),
    ):
        overrides[dep] = lambda: None
    return app


def main() -> None:
    """Never contact a provider, a deployed server or a user's content database."""
    with TemporaryDirectory(prefix="radar-rehearsal-") as tmp:
        single = os.getenv("RADAR_E2E_SINGLE") == "1"
        os.environ.update(
            USER_DB_BASE_DIR=tmp,
            JWT_SECRET_KEY=Fernet.generate_key().decode(),
            TEST_MODE="1",
            RESEARCH_RADAR_ENABLED="1",
            RESEARCH_RADAR_CITATIONS_ENABLED="1",
            RESEARCH_RADAR_RANKING_ENABLED="1",
            RESEARCH_RADAR_TRENDS_ENABLED="1",
            RESEARCH_RADAR_RANKING_MODEL="local/rehearsal",
            RESEARCH_RADAR_CONTINUATION_KEY=Fernet.generate_key().decode(),
            AUTH_MODE="single_user" if single else "multi_user",
            DATABASE_URL=f"sqlite:///{tmp}/auth.db",
        )
        from tldw_Server_API.app.api.v1.API_Deps import auth_deps
        from tldw_Server_API.app.core.Research.discovery.service import ResearchDiscoveryService
        from tldw_Server_API.app.core.Third_Party import OpenAlex, firecrawl_research
        from tldw_Server_API.app.core.Watchlists import academic_handoff, academic_monitor, academic_workspace
        from tldw_Server_API.app.services import research_radar_monitors

        def attach(store: Any, row: dict[str, Any]) -> dict[str, Any]:
            """Keep rehearsal schedules local and inert."""
            if row["status"] != "pending":
                return row
            generation = f"rehearsal-{row['id']}-{row['revision']}"
            store.db.set_job_schedule_id(row["job_id"], generation)
            due = academic_monitor.next_due(row["spec"]["schedule"], academic_monitor.now())
            return store.activate(row["id"], row["revision"], generation, due.isoformat())

        citing = {
            "id": "https://openalex.org/W456",
            "title": "Citing trial",
            "doi": "10.1234/citing",
            "publication_date": datetime.now(timezone.utc).date().isoformat(),
            "referenced_works": ["https://openalex.org/W123"],
            "primary_location": {"license": "cc-by"},
        }

        with (
            patch.object(auth_deps, "enforce_rbac_rate_limit", AsyncMock()),
            patch.object(OpenAlex, "fetch_json_checked", return_value={"meta": {"count": 1}, "results": [citing]}),
            patch.object(research_radar_monitors, "attach_monitor", side_effect=attach),
            patch.object(academic_handoff, "workspace_private", AsyncMock(return_value=True)),
            patch.object(academic_workspace, "workspace_private", AsyncMock(return_value=True)),
            patch.object(academic_handoff, "_media_allowed", return_value=True),
            patch("tldw_Server_API.app.core.Watchlists.academic_ranking._embed", AsyncMock(return_value=[])),
            patch.object(firecrawl_research, "inspection_enabled", return_value=True),
            patch.object(
                firecrawl_research,
                "read_paper",
                AsyncMock(
                    side_effect=lambda **kw: {
                        "success": True,
                        "query": kw["question"],
                        "paperId": "314",
                        "paper": {"paperId": "314", "ids": {"doi": ["10.1234/rehearsal"]}},
                        "passages": [{"text": "The trial included 20 plots.", "score": 0.8}],
                    }
                ),
            ),
            patch.object(ResearchDiscoveryService, "refresh_paper", AsyncMock(return_value=None)),
            patch.object(firecrawl_research, "enabled", return_value=True),
            patch.object(
                firecrawl_research,
                "related_papers",
                AsyncMock(
                    return_value={
                        "success": True,
                        "poolSize": 1,
                        "truncated": False,
                        "results": [
                            {
                                "paperId": "200",
                                "primaryId": "doi:10.1234/neighbor",
                                "title": "Companion study",
                                "score": 0.88,
                            }
                        ],
                    }
                ),
            ),
        ):
            uvicorn.run(build_app(Path(tmp), single), host="127.0.0.1", port=int(os.getenv("RADAR_E2E_PORT", "18085")))


if __name__ == "__main__":
    main()
