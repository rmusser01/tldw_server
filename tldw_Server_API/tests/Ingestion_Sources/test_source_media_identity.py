"""Source catalog and product mutation contracts for independent Media items."""

from contextlib import nullcontext
from hashlib import sha256
from types import SimpleNamespace
from uuid import uuid4

import aiosqlite
import pytest

from tldw_Server_API.app.core.DB_Management.media_db.api import (
    create_media_database,
    get_media_by_id,
    get_media_repository,
)
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Ingestion_Sources.service import (
    create_source,
    ensure_ingestion_sources_schema,
    list_source_items,
    upsert_source_item,
)
from tldw_Server_API.app.services.ingestion_sources_worker import _apply_snapshot_changes
from tldw_Server_API.tests.Ingestion_Sources.test_ingestion_sources_schema_concurrency_postgres import (
    source_pool as source_pool,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def _source(db, root, owner=1):
    source = await create_source(
        db,
        user_id=owner,
        payload={
            "source_type": "local_directory",
            "sink_type": "media",
            "policy": "canonical",
            "config": {"path": str(root)},
        },
    )
    return source["id"]


async def _publish(db, media, source, files, policy="canonical", *, failures=0):
    current = {
        name: {"relative_path": name, "text": text, "content_hash": sha256(text.encode()).hexdigest()}
        for name, text in files.items()
    }
    summary = await _apply_snapshot_changes(
        db=db,
        sink_db=media,
        sink_type="media",
        policy=policy,
        source_id=source,
        jid=1,
        current_items=current,
        extraction_failures={},
        attempt=SimpleNamespace(job_uuid=str(uuid4()), jid=1, guard=nullcontext),
    )
    assert summary["sink_failed_items"] == failures
    return {
        row["normalized_relative_path"]: row["binding"].get("media_id")
        for row in await list_source_items(db, source_id=source)
    }


async def _bind(db, source, name, media_id):
    await upsert_source_item(
        db,
        source_id=source,
        normalized_relative_path=name,
        content_hash="old",
        sync_status="active",
        binding={"media_id": media_id},
        present_in_source=True,
    )


async def _independent(db, media, root):
    a, b = await _source(db, root), await _source(db, root)
    first = await _publish(db, media, a, {"README.md": "first", "copy.md": "same text"})
    second = await _publish(db, media, b, {"README.md": "second", "other.md": "same text"})
    assert len(set(first.values()) | set(second.values())) == 4
    assert get_media_by_id(media, first["README.md"])["url"] == f"ingestion-source://{a}/README.md"
    changed = await _publish(db, media, a, {"copy.md": "diverged"})
    assert changed["copy.md"] == first["copy.md"]
    assert get_media_by_id(media, first["copy.md"])["content"] == "diverged"
    assert get_media_by_id(media, first["README.md"]) is None
    assert get_media_by_id(media, second["README.md"])["content"] == "second"
    assert get_media_by_id(media, second["other.md"])["content"] == "same text"
    repo = get_media_repository(media)
    ids = [
        repo.add_media_with_keywords(
            url=f"https://example.org/{i}", title="Interactive", media_type="document", content="interactive text"
        )[0]
        for i in range(2)
    ]
    assert ids[0] == ids[1]


async def _legacy(db, media, root):
    a, b, foreign = await _source(db, root), await _source(db, root), await _source(db, root, owner=2)
    repo = get_media_repository(media)

    def legacy(name):
        return repo.add_media_with_keywords(
            url=f"ingestion://{name}", title=name, media_type="document", content=f"original {name}"
        )[0]

    shared, removed, single = legacy("old"), legacy("removed"), legacy("single")
    for source in (a, b):
        await _bind(db, source, "old", shared)
        await _bind(db, source, "removed", removed)
    await _bind(db, a, "single", single)
    await _bind(db, foreign, "single", single)
    updated = await _publish(db, media, a, {"old": "split", "single": "retained"})
    assert get_media_by_id(media, shared)["content"] == "original old"
    assert get_media_by_id(media, removed)["content"] == "original removed"
    assert updated["old"] != shared
    assert get_media_by_id(media, updated["old"])["content"] == "split"
    assert updated["removed"] is None
    assert updated["single"] == single
    assert get_media_by_id(media, single)["content"] == "retained"
    assert await _publish(db, media, a, {"old": "split", "single": "retained"}) == updated
    returned = await _publish(db, media, a, {"old": "split", "single": "retained", "removed": "back"})
    assert returned["removed"] != removed
    assert get_media_by_id(media, returned["removed"])["content"] == "back"
    assert get_media_by_id(media, removed)["content"] == "original removed"


async def _retained(db, media, root):
    """A retained import-only claim and same-source paths must both protect their row."""
    a, b = await _source(db, root), await _source(db, root)
    repo = get_media_repository(media)
    retained = repo.add_media_with_keywords(
        url="ingestion://kept", title="kept", media_type="document", content="keep me"
    )[0]
    await _bind(db, a, "kept", retained)
    await _bind(db, b, "kept", retained)
    assert await _publish(db, media, b, {}, policy="import_only") == {"kept": retained}
    shared = repo.add_media_with_keywords(
        url="ingestion://old", title="old", media_type="document", content="unchanged"
    )[0]
    await _bind(db, a, "one", shared)
    await _bind(db, a, "two", shared)
    result = await _publish(db, media, a, {"one": "new text"})
    assert result["one"] != shared and result["two"] is None
    assert result["kept"] is None
    assert get_media_by_id(media, retained)["content"] == "keep me"
    assert get_media_by_id(media, shared)["content"] == "unchanged"
    assert get_media_by_id(media, result["one"])["content"] == "new text"


async def _occupied(db, media, root):
    """Do not claim success when splitting would still select the original ID."""
    a, b = await _source(db, root), await _source(db, root)
    original = await _publish(db, media, a, {"README.md": "shared content"})
    media_id = original["README.md"]
    await _bind(db, b, "alias.md", media_id)
    before = get_media_by_id(media, media_id)
    assert await _publish(db, media, a, {"README.md": "would overwrite"}, failures=1) == original
    assert get_media_by_id(media, media_id) == before
    (row,) = await list_source_items(db, source_id=a)
    assert row["sync_status"] == "degraded_sink_error"
    assert row["content_hash"] == sha256(b"shared content").hexdigest()


async def _returning(db, media, root):
    """A detached path cannot reclaim an occupied URL by returning in a later sync."""
    a, b = await _source(db, root), await _source(db, root)
    original = await _publish(db, media, a, {"README.md": "shared content"})
    media_id = original["README.md"]
    await _bind(db, b, "alias.md", media_id)
    before = get_media_by_id(media, media_id)
    assert await _publish(db, media, a, {}) == {"README.md": None}
    assert await _publish(db, media, a, {"README.md": "returned"}, failures=1) == {"README.md": None}
    assert get_media_by_id(media, media_id) == before
    (row,) = await list_source_items(db, source_id=a)
    assert row["sync_status"] == "degraded_sink_error"
    assert not row["present_in_source"]
    assert await _publish(db, media, a, {"README.md": "returned"}, failures=1) == {"README.md": None}
    assert get_media_by_id(media, media_id) == before


async def _trashed(db, media, root):
    """A new receipt must not advertise content that exists only in the trash."""
    source = await _source(db, root)
    original = await _publish(db, media, source, {"a.md": "first"})
    media_id = original["a.md"]
    assert await _publish(db, media, source, {}) == {"a.md": None}
    before = get_media_by_id(media, media_id, include_trash=True)
    assert before["is_trash"]
    assert await _publish(db, media, source, {"a.md": "second"}, failures=1) == {"a.md": None}
    assert get_media_by_id(media, media_id, include_trash=True) == before


@pytest.mark.parametrize("scenario", [_independent, _legacy, _retained, _occupied, _returning, _trashed])
async def test_source_media_sqlite(tmp_path, scenario):
    async with aiosqlite.connect(tmp_path / "catalog.db") as db:
        db.row_factory = aiosqlite.Row
        await ensure_ingestion_sources_schema(db)
        with scoped_context(user_id=1, is_admin=False):
            media = create_media_database(client_id="1", db_path=tmp_path / "media.db")
            try:
                await scenario(db, media, tmp_path)
            finally:
                media.close_connection()


@pytest.mark.postgres
@pytest.mark.parametrize("scenario", [_independent, _legacy, _retained, _occupied, _returning, _trashed])
async def test_source_media_postgres(tmp_path, source_pool, pg_restricted_backend, scenario):
    async with source_pool.transaction() as db:
        await ensure_ingestion_sources_schema(db)
        with scoped_context(user_id=1, is_admin=False):
            media = create_media_database(client_id="1", db_path=tmp_path / "media.db", backend=pg_restricted_backend)
            try:
                await scenario(db, media, tmp_path)
            finally:
                media.close_connection()
