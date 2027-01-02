"""Radar handoff through native, owner-scoped Media and Research Workspace stores."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbFactory

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def catalogs(request, tmp_path):
    """Use the same content backend and owner for all handoff operations."""
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    media = MediaDatabase(str(tmp_path / "media.db"), client_id="1", backend=backend)
    notes = CharactersRAGDB(tmp_path / "notes.db", client_id="1", backend=backend)
    try:
        notes.workspace_store.upsert_workspace("ws", "Trial")
        mid, _, _ = media.add_media_with_keywords(
            title="Trial",
            media_type="pdf",
            content="Full paper",
            keywords=["fixture"],
            url="https://example.org/paper.pdf",
        )
        yield notes, media, mid
    finally:
        notes.close_connection()
        media.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


def attach(catalogs, **overrides):
    """Attach one authenticated selection without provider access."""
    from tldw_Server_API.app.core.Watchlists.academic_workspace import attach_workspace_media

    notes, media, mid = catalogs
    args = {"owner_id": "1", "workspace_id": "ws", "media_id": mid, "match_id": "m1", "observation_id": "o1"}
    return attach_workspace_media(notes, media, **{**args, **overrides})


def test_concurrent_retries_share_one_source_and_one_lifecycle_job(catalogs):
    notes, _, mid = catalogs
    jm = Mock()
    jm.list_jobs.return_value = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: attach(catalogs, jm=jm), range(2)))
    (source,) = notes.workspace_store.list_workspace_sources("ws")
    assert sorted(result.existing for result in results) == [False, True]
    assert all(result.state == "ready" and result.source_id == source["id"] for result in results)
    assert source["source_type"] == "pdf"
    assert source["media_id"] == mid and source["selected"]
    assert source["url"] == "https://example.org/paper.pdf"
    (event,) = notes.workspace_store.list_workspace_activity_events("ws", category="source")
    assert event["resource_id"] == source["id"]
    assert event["metadata"]["match_id"] == "m1"
    assert event["metadata"]["observation_id"] == "o1"
    assert event["metadata"]["href"] == "/api/v1/watchlists/academic/matches/m1/observations/o1"
    jm.create_job.assert_called_once()
    assert jm.create_job.call_args.kwargs["owner_user_id"] == "1"


def test_preserve_edited_source_and_explicit_selection(catalogs):
    notes, _, mid = catalogs
    store = notes.workspace_store
    store.add_workspace_source(
        "ws",
        {
            "id": "from-library",
            "media_id": mid,
            "source_type": "pdf",
            "title": "Renamed",
            "url": "https://example.org/paper",
            "review_state": "needs_review",
            "position": 3,
        },
    )
    store.update_workspace_source_selection("ws", selected_ids=[])
    original = store.list_workspace_sources("ws")
    result = attach(catalogs)
    assert result.existing and result.source_id == "from-library"
    assert store.list_workspace_sources("ws") == original
    store.delete_workspace_source("ws", "from-library")
    assert not attach(catalogs).existing
    assert not store.list_workspace_sources("ws")[0]["selected"]


def test_owner_and_active_research_profile_rechecked_at_attach(catalogs):
    from tldw_Server_API.app.core.Watchlists.academic_workspace import workspace_available

    notes, _, _ = catalogs
    assert workspace_available(notes, "ws", owner_id="1")
    assert not workspace_available(notes, "ws", owner_id="2")
    with pytest.raises(PermissionError):
        attach(catalogs, owner_id="2")
    notes.workspace_store.upsert_workspace("ws", "Trial", archived=True)
    with pytest.raises(PermissionError):
        attach(catalogs)
    notes.workspace_store.upsert_workspace("ws", "Trial", archived=False, workspace_profile="project")
    with pytest.raises(PermissionError):
        attach(catalogs)
    assert not notes.workspace_store.list_workspace_sources("ws")


def test_unreadable_media_cannot_be_attached(catalogs):
    notes, media, mid = catalogs
    team_media, _, _ = media.add_media_with_keywords(
        title="Shared", media_type="pdf", content="Shared work", keywords=["fixture"], visibility="team"
    )
    with pytest.raises(PermissionError):
        attach(catalogs, media_id=team_media)
    media.soft_delete_media(mid, cascade=True)
    with pytest.raises(PermissionError):
        attach(catalogs)
    assert not notes.workspace_store.list_workspace_sources("ws")


def test_refresh_source_readiness_on_retry(catalogs):
    _, media, _ = catalogs
    mid, _, _ = media.add_media_with_keywords(
        title="Extracting", media_type="pdf", content="", url="https://example.org/processing.pdf", keywords=["fixture"]
    )
    result = attach(catalogs, media_id=mid)
    assert result.state == "processing"
    jm = Mock()
    jm.list_jobs.return_value = [{"id": 1, "status": "failed", "payload": {"media_id": mid}}]
    assert attach(catalogs, media_id=mid, jm=jm).state == "failed"


@pytest.mark.asyncio
async def test_private_destination_rechecked_against_current_grants_and_links(monkeypatch):
    from tldw_Server_API.app.core.Watchlists import academic_workspace

    repo = AsyncMock()
    monkeypatch.setattr(academic_workspace, "get_db_pool", AsyncMock())
    monkeypatch.setattr(academic_workspace, "SharedWorkspaceRepo", Mock(return_value=repo))
    repo.list_shares_for_workspace.return_value = [{"id": 1}]
    assert not await academic_workspace.workspace_private("1", "ws")
    repo.list_shares_for_workspace.return_value = []
    token = {"resource_type": "workspace", "resource_id": "ws"}
    repo.list_tokens_for_user.return_value = [token]
    assert not await academic_workspace.workspace_private("1", "ws")
    repo.list_tokens_for_user.return_value = [
        {**token, "resource_id": "other"},
        {**token, "expires_at": "2001-01-01T00:00:00Z"},
        {**token, "revoked_at": "2026-01-01T00:00:00Z"},
    ]
    assert await academic_workspace.workspace_private("1", "ws")
    repo.list_tokens_for_user.side_effect = RuntimeError("sharing unavailable")
    assert not await academic_workspace.workspace_private("1", "ws")


@pytest.mark.asyncio
async def test_offthread_request_keeps_personal_media_with_default_team_scope(tmp_path):
    """A team member still owns private papers added in their request scope."""
    factory = MediaDbFactory.for_sqlite_path(str(tmp_path / "request.db"), client_id="1")
    media = factory.for_request(org_id=2, team_id=3)
    notes = CharactersRAGDB(tmp_path / "notes.db", client_id="1")
    try:
        notes.workspace_store.upsert_workspace("ws", "Private study")
        database = media.database
        assert isinstance(database, MediaDatabase)
        mid, _, _ = database.add_media_with_keywords(
            title="Private work", media_type="document", content="Evidence", keywords=["fixture"]
        )

        first = await asyncio.to_thread(attach, (notes, media, mid))
        replay = await asyncio.to_thread(attach, (notes, media, mid))
        assert first.state == "ready" and not first.existing
        assert replay.existing and first.source_id == replay.source_id
        assert mid is not None
        row = database.get_media_by_id(mid)
        assert row and row["title"] == "Private work"
    finally:
        notes.close_connection()
        media.release_context_connection()
        factory.close()


def test_replaced_version_is_denied_at_publication(catalogs):
    """A PDF replaced during a longer batch must never stand in for its previous version."""
    from tldw_Server_API.app.core.DB_Management.media_db.api import create_document_version, get_document_version

    notes, media, mid = catalogs
    version = get_document_version(media, mid, include_content=False)
    assert version is not None
    create_document_version(media, mid, content="An unrelated replacement")
    with pytest.raises(PermissionError):
        attach(catalogs, version_number=version["version_number"])
    assert notes.workspace_store.list_workspace_sources("ws") == []
