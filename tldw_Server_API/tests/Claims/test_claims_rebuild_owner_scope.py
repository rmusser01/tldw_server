"""Background claims rebuilds act as the media owner under PostgreSQL row security (TASK-17890)."""

from __future__ import annotations

import asyncio
from configparser import ConfigParser

import pytest

from tldw_Server_API.app.core.Claims_Extraction import (
    claims_job_handlers,
    claims_jobs,
    claims_notifications,
    claims_rebuild_service,
)
from tldw_Server_API.app.core.Claims_Extraction.claims_rebuild_service import ClaimsRebuildService
from tldw_Server_API.app.core.DB_Management.media_db import api as media_db_api
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.runtime import defaults as media_db_runtime_defaults
from tldw_Server_API.app.core.DB_Management.media_db.runtime.factory import MediaDbRuntimeConfig
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
from tldw_Server_API.app.services import startup_claims_rebuild

OWNER, OTHER = 42, 43


def _add_media_with_claim(db: MediaDatabase, title: str) -> int:
    media_id, _, _ = db.add_media_with_keywords(
        title=title, content=f"The {title} observatory opens at noon.", media_type="document", keywords=[]
    )
    db.upsert_claims(
        [{"media_id": media_id, "chunk_index": 0, "claim_text": "Old", "chunk_hash": "h", "extractor": "heuristic"}]
    )
    return media_id


def _active_claims(db: MediaDatabase, media_id: int) -> list[str]:
    rows = db.execute_query(
        "SELECT claim_text FROM Claims WHERE media_id = ? AND deleted = ? ORDER BY id", (media_id, False)
    ).fetchall()
    return [row["claim_text"] for row in rows]


@pytest.fixture(autouse=True)
def rebuild_finds_a_new_claim(monkeypatch):
    """Extraction is not under test: every rebuild finds the claim "New"."""
    monkeypatch.setattr(
        claims_rebuild_service,
        "extract_claims_for_chunks",
        lambda *_args, **_kwargs: [{"claim_text": "New", "chunk_index": 0}],
    )
    monkeypatch.setattr(ClaimsRebuildService, "_persist_health", lambda self, force=False: None)


@pytest.fixture
def shared_postgres(pg_restricted_backend, monkeypatch, tmp_path):
    """Serve every account's media from one PostgreSQL database whose role cannot bypass row security."""
    runtime = MediaDbRuntimeConfig(
        default_db_path=str(tmp_path / "unused.db"),
        default_config=ConfigParser(),
        postgres_content_mode=True,
        backend_loader=lambda: pg_restricted_backend,
    )
    monkeypatch.setattr(media_db_runtime_defaults, "postgres_content_mode", True)
    monkeypatch.setattr(media_db_api, "build_media_runtime_config", lambda: runtime)
    monkeypatch.setattr(startup_claims_rebuild, "_get_user_media_db_path", lambda _user: tmp_path / "unused.db")
    monkeypatch.setattr(claims_job_handlers, "get_user_media_db_path", lambda _user: tmp_path / "unused.db")
    media = {}
    for user in (OWNER, OTHER):
        with scoped_context(user_id=user, is_admin=False):
            db = MediaDatabase(db_path=":memory:", client_id=str(user), backend=pg_restricted_backend)
            media[user] = _add_media_with_claim(db, f"user {user}")
            db.close_connection()

    def active(user):
        with scoped_context(user_id=user, is_admin=False):
            db = MediaDatabase(db_path=":memory:", client_id=str(user), backend=pg_restricted_backend, existing_only=True)
            try:
                return _active_claims(db, media[user])
            finally:
                db.close_connection()

    return media, active


def _run_queue(service: ClaimsRebuildService) -> None:
    """Let the service's own worker thread, which inherits no scope, drain the queue."""
    service.start()
    try:
        service._queue.join()
    finally:
        service.stop()
    assert service.get_stats()["failed"] == 0


def _rebuild_in_service(media_id: int) -> None:
    service = ClaimsRebuildService()
    service.submit(media_id=media_id, db_path=":memory:", owner_user_id=str(OWNER))
    _run_queue(service)


def _rebuild_in_job(media_id: int) -> None:
    asyncio.run(
        claims_job_handlers.process_claims_job(
            {
                "id": 1,
                "job_type": claims_jobs.CLAIMS_REBUILD_MEDIA_JOB_TYPE,
                "owner_user_id": str(OWNER),
                "payload": {"version": 1, "owner_user_id": str(OWNER), "media_id": media_id},
            }
        )
    )


@pytest.mark.integration
@pytest.mark.postgres
@pytest.mark.parametrize("rebuild", [_rebuild_in_service, _rebuild_in_job])
def test_a_rebuild_replaces_only_its_owners_claims(shared_postgres, rebuild):
    media, active = shared_postgres
    rebuild(media[OWNER])
    rebuild(media[OTHER])
    assert (active(OWNER), active(OTHER)) == (["New"], ["Old"])
    assert get_scope() is None


@pytest.mark.integration
@pytest.mark.postgres
@pytest.mark.parametrize("policy", ["all", "missing", "stale"])
def test_a_scheduled_scan_rebuilds_its_owners_media(shared_postgres, policy):
    media, active = shared_postgres
    if policy == "missing":
        for user in (OWNER, OTHER):
            with scoped_context(user_id=user, is_admin=False), media_db_api.managed_media_database(
                str(user), existing_only=True
            ) as db:
                db.soft_delete_claims_for_media(media[user])
    service = ClaimsRebuildService()
    startup_claims_rebuild.run_claims_rebuild_iteration(
        {"SINGLE_USER_FIXED_ID": str(OWNER), "CLAIMS_STALE_DAYS": -1}, service, policy=policy
    )
    assert get_scope() is None
    _run_queue(service)
    assert active(OWNER) == ["New"]
    assert active(OTHER) == ([] if policy == "missing" else ["Old"])


@pytest.mark.unit
@pytest.mark.parametrize("owner", [None, "", "mediawiki_import", "42"])
def test_sqlite_still_notifies_about_media_saved_by_a_worker(monkeypatch, tmp_path, owner):
    """Each SQLite owner has a file of their own; a scope would hide media saved under a worker's client ID."""
    delivered = []
    monkeypatch.setattr(claims_jobs, "claims_jobs_enabled", lambda: False)
    monkeypatch.setattr(
        claims_notifications, "dispatch_claim_review_notifications", lambda **kwargs: delivered.append(kwargs)
    )
    path = str(tmp_path / "media.db")
    db = MediaDatabase(db_path=path, client_id="mediawiki_import")
    try:
        media_id = _add_media_with_claim(db, "imported")
        db.create_claim_review_rule(
            user_id="mediawiki_import",
            priority=1,
            predicate_json="{}",
            reviewer_id=7,
            review_group=None,
            active=True,
        )
        service = ClaimsRebuildService()
        service.submit(media_id=media_id, db_path=path, owner_user_id=owner)
        _run_queue(service)
        assert _active_claims(db, media_id) == ["New"]
        assert len(delivered) == 1
    finally:
        db.close_connection()
