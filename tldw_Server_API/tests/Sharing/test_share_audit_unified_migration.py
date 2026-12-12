"""Tests for migrating legacy share audit rows into unified audit."""
from __future__ import annotations

import sqlite3

import pytest

from tldw_Server_API.app.core.exceptions import ValidationError

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_share_audit_backfill_is_idempotent(repo, sharing_db, tmp_path):
    await repo.log_audit_event(
        event_type="share.created",
        resource_type="workspace",
        resource_id="ws-1",
        owner_user_id=1,
        actor_user_id=2,
        share_id=5,
        metadata={"scope_type": "team"},
    )
    legacy_id, legacy_created_at = sharing_db.execute(
        "SELECT id, created_at FROM share_audit_log ORDER BY id ASC LIMIT 1"
    ).fetchone()

    from tldw_Server_API.app.core.Sharing.share_audit_unified_migration import (
        migrate_share_audit_log_to_unified_audit,
    )
    from tldw_Server_API.app.core.Sharing.unified_share_audit import UnifiedShareAuditWriter

    shared_audit_path = tmp_path / "audit_shared.db"
    report1 = await migrate_share_audit_log_to_unified_audit(
        repo=repo,
        shared_audit_db_path=shared_audit_path,
    )
    report2 = await migrate_share_audit_log_to_unified_audit(
        repo=repo,
        shared_audit_db_path=shared_audit_path,
    )

    writer = UnifiedShareAuditWriter(db_path=str(shared_audit_path))
    await writer.initialize()
    try:
        rows = await writer.query_events(owner_user_id=1)
        compatibility_ids = [row["id"] for row in rows]

        await writer.log_event(
            event_type="share.updated",
            resource_type="workspace",
            resource_id="ws-1",
            owner_user_id=1,
            actor_user_id=2,
            share_id=5,
            metadata={"scope_type": "team"},
        )
        after_rows = await writer.query_events(owner_user_id=1)
    finally:
        await writer.stop()

    assert report1.inserted == 1
    assert report1.max_legacy_id == legacy_id
    assert report2.inserted == 0
    assert compatibility_ids == [legacy_id]
    assert rows[0]["event_id"] == f"share-audit-legacy-{legacy_id}"
    assert rows[0]["created_at"] == legacy_created_at
    assert rows[0]["metadata"]["legacy_share_audit_id"] == legacy_id
    assert sorted(row["id"] for row in after_rows) == [legacy_id, legacy_id + 1]


@pytest.mark.asyncio
async def test_share_audit_legacy_import_replay_is_skipped(tmp_path):
    from tldw_Server_API.app.core.Sharing.unified_share_audit import UnifiedShareAuditWriter

    shared_audit_path = tmp_path / "audit_shared.db"
    writer = UnifiedShareAuditWriter(db_path=str(shared_audit_path))
    await writer.initialize()
    try:
        inserted_id = await writer.import_legacy_event(
            legacy_share_audit_id=7,
            event_type="share.created",
            resource_type="workspace",
            resource_id="ws-1",
            owner_user_id=1,
            actor_user_id=2,
            share_id=5,
            metadata={"scope_type": "team"},
            created_at="2026-04-09T19:00:00+00:00",
        )
        replay_id = await writer.import_legacy_event(
            legacy_share_audit_id=7,
            event_type="share.created",
            resource_type="workspace",
            resource_id="ws-1",
            owner_user_id=1,
            actor_user_id=2,
            share_id=5,
            metadata={"scope_type": "team"},
            created_at="2026-04-09T19:00:00+00:00",
        )
        rows = await writer.query_events(owner_user_id=1)
    finally:
        await writer.stop()

    assert inserted_id == 7
    assert replay_id is None
    assert len(rows) == 1


@pytest.mark.asyncio
async def test_share_audit_legacy_import_uses_validation_errors(tmp_path):
    from tldw_Server_API.app.core.Sharing.unified_share_audit import UnifiedShareAuditWriter

    shared_audit_path = tmp_path / "audit_shared.db"
    writer = UnifiedShareAuditWriter(db_path=str(shared_audit_path))
    await writer.initialize()
    try:
        with pytest.raises(ValidationError, match="must match"):
            await writer.import_legacy_event(
                legacy_share_audit_id=7,
                legacy_audit_id=8,
                event_type="share.created",
                resource_type="workspace",
                resource_id="ws-1",
                owner_user_id=1,
            )

        with pytest.raises(ValidationError, match="required"):
            await writer.import_legacy_event(
                event_type="share.created",
                resource_type="workspace",
                resource_id="ws-1",
                owner_user_id=1,
            )
    finally:
        await writer.stop()


@pytest.mark.asyncio
async def test_share_audit_backfill_fails_when_legacy_ids_are_already_occupied(repo, tmp_path):
    await repo.log_audit_event(
        event_type="share.created",
        resource_type="workspace",
        resource_id="ws-1",
        owner_user_id=1,
        actor_user_id=2,
        share_id=5,
    )

    from tldw_Server_API.app.core.Sharing.share_audit_unified_migration import (
        ShareAuditMigrationError,
        migrate_share_audit_log_to_unified_audit,
    )
    from tldw_Server_API.app.core.Sharing.unified_share_audit import UnifiedShareAuditWriter

    shared_audit_path = tmp_path / "audit_shared.db"
    writer = UnifiedShareAuditWriter(db_path=str(shared_audit_path))
    await writer.initialize()
    try:
        compatibility_id = await writer.log_event(
            event_type="share.updated",
            resource_type="workspace",
            resource_id="ws-1",
            owner_user_id=1,
            actor_user_id=2,
            share_id=5,
        )
    finally:
        await writer.stop()

    assert compatibility_id == 1

    with pytest.raises(ShareAuditMigrationError, match="compatibility id"):
        await migrate_share_audit_log_to_unified_audit(
            repo=repo,
            shared_audit_db_path=shared_audit_path,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("history", "batch_size", "imports"), [(4, 1, 3), (32, 4, 9)])
async def test_migration_bounds_history_decodes_across_batches(
    repo,
    tmp_path,
    monkeypatch,
    history,
    batch_size,
    imports,
):
    from tldw_Server_API.app.core.Sharing import unified_share_audit as audit
    from tldw_Server_API.app.core.Sharing.share_audit_unified_migration import (
        migrate_share_audit_log_to_unified_audit,
    )

    path = tmp_path / "audit.db"
    writer = audit.UnifiedShareAuditWriter(db_path=str(path))
    event = {"event_type": "share.created", "resource_type": "workspace", "resource_id": "ws", "owner_user_id": 1}
    try:
        await writer.initialize()
        await writer.bump_compatibility_floor(imports)
        for _ in range(history):
            await writer.log_event(**event)
    finally:
        await writer.stop()
    for _ in range(imports):
        await repo.log_audit_event(**event)

    reads = 0
    load = audit._load_metadata

    def count_reads(raw):
        nonlocal reads
        reads += 1
        return load(raw)

    monkeypatch.setattr(audit, "_load_metadata", count_reads)
    options = {"repo": repo, "shared_audit_db_path": path, "batch_size": batch_size}
    result = await migrate_share_audit_log_to_unified_audit(**options)
    assert result.inserted == imports
    # A warm index only needs startup and migration preflight, regardless of batch size.
    assert reads <= 2 * history
    replay = await migrate_share_audit_log_to_unified_audit(**options)
    assert replay.skipped_existing == imports
    assert replay.inserted == 0


@pytest.mark.asyncio
async def test_legacy_only_identity_and_interleaved_live_write_preserve_chain(tmp_path):
    from tldw_Server_API.app.core.AuthNZ.audit_integrity import compute_event_hash
    from tldw_Server_API.app.core.Sharing.unified_share_audit import UnifiedShareAuditWriter

    path = tmp_path / "audit.db"
    event = {"event_type": "share.created", "resource_type": "workspace", "resource_id": "ws", "owner_user_id": 1}
    writer = UnifiedShareAuditWriter(db_path=str(path))
    try:
        await writer.log_event(**event)
    finally:
        await writer.stop()
    # Older audit rows only have the legacy identifier, including string values.
    with sqlite3.connect(path) as db:
        for name in ("insert", "update", "delete"):
            db.execute(f"DROP TRIGGER IF EXISTS share_audit_identity_{name}")
        db.execute("DROP TABLE IF EXISTS share_audit_identity")
        db.execute("UPDATE audit_events SET metadata = ?", ('{"legacy_share_audit_id":" 12 "}',))

    importer = UnifiedShareAuditWriter(db_path=str(path))
    live = UnifiedShareAuditWriter(db_path=str(path))
    try:
        await importer.initialize()
        with pytest.raises(RuntimeError, match="already in use"):
            await importer.import_legacy_event(**event, legacy_share_audit_id=12)
        assert await importer.import_legacy_event(**event, legacy_share_audit_id=20) == 20
        assert await live.log_event(**event) == 21
        with pytest.raises(RuntimeError, match="already in use"):
            await importer.import_legacy_event(**event, legacy_share_audit_id=21)
        assert await importer.import_legacy_event(**event, legacy_share_audit_id=22) == 22
        assert await importer.import_legacy_event(**event, legacy_share_audit_id=20) is None
    finally:
        await importer.stop()
        await live.stop()

    with sqlite3.connect(path) as db:
        rows = db.execute(
            "SELECT action, context_user_id, timestamp, event_type, chain_hash FROM audit_events ORDER BY rowid"
        ).fetchall()
    assert len(rows) == 4
    previous = ""
    for action, user, timestamp, detail, digest in rows:
        previous = compute_event_hash(
            {"action": action, "user_id": user, "timestamp": timestamp, "detail": detail},
            previous,
        )
        assert digest == previous


@pytest.mark.asyncio
async def test_identity_index_tracks_legacy_changes_and_retention(tmp_path):
    from tldw_Server_API.app.core.Sharing.unified_share_audit import UnifiedShareAuditWriter

    path = tmp_path / "audit.db"
    writer = UnifiedShareAuditWriter(db_path=str(path))
    event = {"event_type": "share.updated", "resource_type": "workspace", "resource_id": "ws", "owner_user_id": 7}
    try:
        await writer.log_event(**event)
        with sqlite3.connect(path) as db:
            db.execute("UPDATE audit_events SET metadata = ?", ('{"compatibility_id":"41"}',))
        with pytest.raises(RuntimeError, match="already in use"):
            await writer.import_legacy_event(**event, legacy_share_audit_id=41)
        with sqlite3.connect(path) as db:
            db.execute("DELETE FROM audit_events")
        assert await writer.import_legacy_event(**event, legacy_share_audit_id=41) == 41
    finally:
        await writer.stop()


@pytest.mark.asyncio
async def test_legacy_import_rolls_back_index_and_sequence_on_stats_failure(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Sharing.unified_share_audit import UnifiedShareAuditWriter

    async def fail_stats(*args):
        raise RuntimeError("stats unavailable")

    writer = UnifiedShareAuditWriter(db_path=str(tmp_path / "audit.db"))
    event = {"event_type": "share.created", "resource_type": "workspace", "resource_id": "ws", "owner_user_id": 1}
    try:
        await writer.initialize()
        with monkeypatch.context() as patch:
            patch.setattr(writer._service, "_update_daily_stats", fail_stats)
            with pytest.raises(RuntimeError, match="stats unavailable"):
                await writer.import_legacy_event(**event, legacy_share_audit_id=9)
        assert await writer.log_event(**event) == 1
        assert await writer.import_legacy_event(**event, legacy_share_audit_id=9) == 9
    finally:
        await writer.stop()
