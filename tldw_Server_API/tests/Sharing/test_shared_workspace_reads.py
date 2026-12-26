"""Measure recipient reads at the AuthNZ and owner storage boundaries."""

from threading import get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.API_Deps import ChaCha_Notes_DB_Deps, DB_Deps, jobs_deps
from tldw_Server_API.app.api.v1.endpoints import sharing
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Sharing.shared_workspace_access_service import SharedWorkspaceAccessService

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
def owners(tmp_path, monkeypatch, fake_pool, sharing_db):
    """Give two owners identically named workspace IDs in independent SQLite stores."""
    sharing_db.execute(
        "INSERT INTO users (id, username, email, password_hash) VALUES (3, 'third', 'third@example.org', 'hash')"
    )
    sharing_db.commit()
    dbs = {
        uid: CharactersRAGDB(str(tmp_path / f"{uid}.db"), client_id=str(uid), owner_user_id=str(uid)) for uid in (2, 3)
    }

    async def owner_db(uid):
        return dbs[uid]

    monkeypatch.setattr(ChaCha_Notes_DB_Deps, "get_chacha_db_for_owner", owner_db)
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=fake_pool))
    monkeypatch.setattr(jobs_deps, "try_get_job_manager", lambda: None)
    try:
        for uid, db in dbs.items():
            db.workspace_store.upsert_workspace("same", f"Owner {uid}")
        yield dbs
    finally:
        for db in dbs.values():
            db.close_all_connections()


def observe_reads(monkeypatch, db):
    """Capture the actual SQL and worker thread used by the workspace store."""
    calls = []
    execute = db.execute_query

    def read(sql, params=(), **kwargs):
        calls.append((sql, params, get_ident()))
        return execute(sql, params, **kwargs)

    monkeypatch.setattr(db, "execute_query", read)
    return calls


async def grant(repo, owner, workspace="same", scope="team", scope_id=10):
    return await repo.create_share(
        workspace_id=workspace,
        owner_user_id=owner,
        share_scope_type=scope,
        share_scope_id=scope_id,
        created_by=owner,
    )


@pytest.mark.parametrize("count", [200, 1006])
async def test_inbox_bounds_authoritative_membership_and_name_reads(owners, sharing_db, repo, monkeypatch, count):
    # Fifty teams and fifty organizations, with multiple grants in each scope.
    for key in range(100, 150):
        sharing_db.execute(
            "INSERT INTO organizations (id, name, slug, owner_user_id) VALUES (?, ?, ?, 2)", (key, str(key), str(key))
        )
        sharing_db.execute(
            "INSERT INTO teams (id, org_id, name, slug) VALUES (?, ?, ?, ?)", (key, key, str(key), str(key))
        )
        sharing_db.execute("INSERT INTO team_members (team_id, user_id, status) VALUES (?, 1, 'active')", (key,))
        sharing_db.execute("INSERT INTO org_members (org_id, user_id, status) VALUES (?, 1, 'active')", (key,))
    sharing_db.commit()
    expected = []
    for index in range(count):
        uid = 2 + index % 2
        scope = "team" if (index // 2) % 2 == 0 else "org"
        workspace = "same" if index < 4 else f"missing-{index}"
        row = await grant(repo, uid, workspace, scope, 100 + index // 4 % 50)
        expected.append((row["id"], uid, f"Owner {uid}" if workspace == "same" else None))
    await grant(repo, 1)
    revoked = await grant(repo, 2, "revoked")
    await repo.revoke_share(revoked["id"])
    # Equal timestamps make the share ID tie-breaker observable.
    sharing_db.execute("UPDATE shared_workspaces SET created_at='2026-05-01T00:00:00Z'")
    sharing_db.commit()
    owner_queries = [observe_reads(monkeypatch, db) for db in owners.values()]
    queries = []
    sharing_db.set_trace_callback(queries.append)
    try:
        result = await sharing.shared_with_me(SimpleNamespace(id=1, team_ids=[10, 10], org_ids=[5, 5]))
    finally:
        sharing_db.set_trace_callback(None)
    assert result.total == count  # nosec B101
    assert [(item.share_id, item.owner_user_id, item.workspace_name) for item in result.items] == expected[::-1]  # nosec B101
    assert len(queries) == 1  # nosec B101
    for calls in owner_queries:
        assert [len(args) for _, args, _ in calls] == ([99] if count == 200 else [500, 2])  # nosec B101
        for sql, _, thread in calls:
            assert thread != get_ident()  # nosec B101
            assert "SELECT id, name, archived FROM workspaces" in " ".join(sql.split())  # nosec B101


@pytest.fixture
def preview(repo, owners, monkeypatch):
    """Exercise real access and membership with a recording media session."""
    events = []

    class Session:
        def __init__(self, owner):
            self.owner = owner
            events.append(("open", owner, get_ident()))

        def get_media_status_by_id(self, media_id, **kwargs):
            events.append(("status", self.owner, get_ident()))
            return None

        def get_media_by_id(self, media_id, **kwargs):
            events.append(("content", self.owner, get_ident()))
            return {"content": f"Owner {self.owner} media {media_id}"} if media_id == 10000 else None

        def release_context_connection(self):
            events.append(("close", self.owner, get_ident()))

    monkeypatch.setattr(DB_Deps, "get_media_db_for_owner", Session)
    users = SimpleNamespace(get_user_by_id=AsyncMock(return_value={"username": "Owner"}))
    access = SharedWorkspaceAccessService(repo, users, ChaCha_Notes_DB_Deps.get_chacha_db_for_owner)

    async def read(share, source_id):
        return await sharing.preview_shared_workspace_source(
            share["id"],
            source_id,
            max_chars=3000,
            chunk_limit=0,
            chunk_index=None,
            user=SimpleNamespace(id=1),
            service=access,
        )

    return read, events


async def test_preview_reads_one_indexed_source_then_releases_media_on_worker(preview, repo, owners, monkeypatch):
    read, events = preview
    share = await grant(repo, 2)
    db = owners[2]
    db.execute_many(
        "INSERT INTO workspace_sources (workspace_id, id, media_id, title, source_type) VALUES ('same', ?, ?, ?, 'pdf')",
        [(f"s{i}", i, f"Source {i}") for i in range(1, 10001)],
        commit=True,
    )
    calls = observe_reads(monkeypatch, db)
    listing = db.workspace_store.list_workspace_sources
    listed = []

    def track_listing(workspace):
        listed.append(workspace)
        return listing(workspace)

    monkeypatch.setattr(db.workspace_store, "list_workspace_sources", track_listing)
    result = await read(share, "s10000")
    assert result.text_preview == "Owner 2 media 10000"  # nosec B101
    assert result.title == "Source 10000"  # nosec B101
    assert not listed  # nosec B101
    assert all(thread != get_ident() for _, _, thread in calls)  # nosec B101
    source_calls = [(sql, params) for sql, params, _ in calls if "workspace_sources" in sql]
    assert len(source_calls) == 1  # nosec B101
    sql, params = source_calls[0]
    assert params == ("same", "s10000")  # nosec B101
    assert "*" not in sql and "ORDER BY" not in sql.upper()  # nosec B101
    plan = db.get_connection().execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()
    assert len(plan) == 1  # nosec B101
    assert "SEARCH workspace_sources USING INDEX" in plan[0][3]  # nosec B101
    assert "workspace_id=? AND id=?" in plan[0][3]  # nosec B101
    assert [event for event, _, _ in events] == ["open", "status", "content", "close"]  # nosec B101
    assert len({thread for _, _, thread in events}) == 1  # nosec B101
    assert events[0][2] != get_ident()  # nosec B101


async def test_preview_uses_only_current_owner_and_workspace_before_media_access(preview, repo, owners):
    read, events = preview
    first = await grant(repo, 2)
    second = await grant(repo, 3)
    owners[2].workspace_store.upsert_workspace("other", "Other")
    for owner, workspace, source in ((2, "same", "visible"), (2, "other", "elsewhere"), (3, "same", "elsewhere")):
        owners[owner].workspace_store.add_workspace_source(
            workspace,
            {
                "id": source,
                "title": "Document",
                "source_type": "pdf",
                "media_id": 10000,
            },
        )
    for share, source in ((first, "elsewhere"), (second, "visible")):
        with pytest.raises(HTTPException) as missing:
            await read(share, source)
        assert missing.value.status_code == 404  # nosec B101
    assert not events  # nosec B101
    assert (await read(second, "elsewhere")).text_preview == "Owner 3 media 10000"  # nosec B101
    assert {owner for _, owner, _ in events} == {3}  # nosec B101
    events.clear()
    await repo.revoke_share(first["id"])
    with pytest.raises(HTTPException) as revoked:
        await read(first, "visible")
    assert revoked.value.status_code == 404  # nosec B101
    assert not events  # nosec B101


async def test_preview_preserves_unavailable_media_and_releases_session_on_error(preview, owners, repo, monkeypatch):
    read, events = preview
    share = await grant(repo, 2)
    owners[2].workspace_store.add_workspace_source(
        "same",
        {
            "id": "missing",
            "title": "Document",
            "source_type": "pdf",
            "media_id": 1,
        },
    )
    result = await read(share, "missing")
    assert result.content_available is False and result.text_preview is None  # nosec B101
    assert events[-1][0] == "close"  # nosec B101
    events.clear()

    def fail(**kwargs):
        raise RuntimeError("preview failed")

    from tldw_Server_API.app.core.Workspaces import source_preview

    monkeypatch.setattr(source_preview, "build_workspace_source_preview", fail)
    with pytest.raises(HTTPException) as unavailable:
        await read(share, "missing")
    assert unavailable.value.status_code == 503  # nosec B101
    assert events[-1][0] == "close"  # nosec B101
    assert {thread for _, _, thread in events} == {events[0][2]}  # nosec B101
    assert events[0][2] != get_ident()  # nosec B101


async def test_preview_ignores_weak_title_url_jobs_without_listing_workspace_sources(preview, owners, repo, monkeypatch):
    """Single-source recipient previews require exact job identifiers instead of weak title/URL matches."""
    from tldw_Server_API.app.core.Workspaces import job_status

    read, _ = preview
    share = await grant(repo, 2)
    owners[2].workspace_store.add_workspace_source(
        "same",
        {
            "id": "pending-doc",
            "title": "Shared Report",
            "url": "https://example.com/report.pdf",
            "source_type": "pdf",
            "media_id": 999,
        },
    )

    def _forbid_list(*_args, **_kwargs):
        raise AssertionError("list_workspace_sources must not be called for single-source previews")

    monkeypatch.setattr(owners[2].workspace_store, "list_workspace_sources", _forbid_list)

    weak_jobs = [
        {
            "id": 91,
            "uuid": "job-weak-title",
            "job_type": "workspace_source_ingest",
            "status": "running",
            "progress_percent": 40.0,
            "payload": {
                "workspace_id": "same",
                "title": "Shared Report",
                "url": "https://example.com/report.pdf",
            },
        }
    ]
    monkeypatch.setattr(job_status, "list_recent_workspace_source_ingest_jobs", lambda *_a, **_k: weak_jobs)
    weak_result = await read(share, "pending-doc")
    assert weak_result.state == "missing_media"  # nosec B101
    assert weak_result.reason_code == "media_not_found"  # nosec B101

    exact_jobs = [
        {
            "id": 92,
            "uuid": "job-exact-id",
            "job_type": "workspace_source_ingest",
            "status": "running",
            "progress_percent": 55.0,
            "payload": {
                "workspace_id": "same",
                "workspace_source_id": "pending-doc",
            },
        }
    ]
    monkeypatch.setattr(job_status, "list_recent_workspace_source_ingest_jobs", lambda *_a, **_k: exact_jobs)
    exact_result = await read(share, "pending-doc")
    assert exact_result.state == "ingesting"  # nosec B101


@pytest.mark.postgres
async def test_postgres_owner_projections_share_request_operation(pg_restricted_backend):
    """Both worker calls use the entry point's owner operation on restricted PostgreSQL."""
    from anyio import to_thread

    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    with scoped_context(user_id=2912, is_admin=False), chacha_operation(independent=True):
        db = CharactersRAGDB(":memory:", client_id="2912", backend=pg_restricted_backend)
        store = db.workspace_store
        store.upsert_workspace("visible", "Research", archived=True)
        store.add_workspace_source("visible", {"id": "src", "media_id": 17, "title": "Report", "source_type": "pdf"})
        entries = await to_thread.run_sync(store.get_workspace_inbox_entries, ["visible", "visible", "missing"])
        assert entries == [{"id": "visible", "name": "Research", "archived": True}]  # nosec B101
        row = await to_thread.run_sync(store.get_workspace_source_for_preview, "visible", "src")
        assert row["media_id"] == 17  # nosec B101
        assert await to_thread.run_sync(store.get_workspace_source_for_preview, "other", "src") is None  # nosec B101
