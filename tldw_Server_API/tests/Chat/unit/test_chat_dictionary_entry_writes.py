"""Entry writes must share the dictionary lifecycle and revision boundary."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import chat_dictionaries as api
from tldw_Server_API.app.core.Character_Chat.chat_dictionary import ChatDictionaryService
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def service(request: pytest.FixtureRequest, tmp_path: Path) -> ChatDictionaryService:
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    db = CharactersRAGDB(str(tmp_path / "entries.db"), client_id="1", backend=backend)
    request.addfinalizer(db.close_all_connections)
    return ChatDictionaryService(db)


def retained_row(service: ChatDictionaryService, entry_id: int) -> dict:
    """Read the physical row because public reads hide deleted dictionaries."""
    with service.db.transaction() as conn:
        return dict(conn.execute("SELECT * FROM dictionary_entries WHERE id = ?", (entry_id,)).fetchone())


@pytest.mark.asyncio
async def test_deleted_parent_retains_entries_and_versions(service: ChatDictionaryService) -> None:
    parent = service.create_dictionary("Retained")
    earlier = service.add_entry(parent, "earlier", "removed")
    entry = service.add_entry(parent, "a", "A")
    service.delete_entry(earlier)
    service.delete_dictionary(parent)
    before = retained_row(service, entry)
    versions = service.list_dictionary_versions(parent)

    assert not service.update_entry(entry, enabled=False)
    assert not service.update_entry(entry)
    assert not service.delete_entry(entry)
    with pytest.raises(HTTPException) as update:
        await api.update_dictionary_entry(entry, api.DictionaryEntryUpdate(enabled=False), db=service.db)
    with pytest.raises(HTTPException) as delete:
        await api.delete_dictionary_entry(entry, db=service.db)
    for failure in (update, delete):
        assert (failure.value.status_code, failure.value.detail) == (404, "Entry not found")

    for operation in ("deactivate", "delete"):
        result = await api.bulk_dictionary_entry_operations(
            api.BulkEntryOperation(entry_ids=[entry], operation=operation), db=service.db
        )
        assert (result.success, result.affected_count, result.failed_ids) == (False, 0, [entry])
    assert retained_row(service, entry) == before
    assert service.list_dictionary_versions(parent) == versions


@pytest.mark.asyncio
async def test_mixed_bulk_versions_restore_each_dictionary(service: ChatDictionaryService) -> None:
    first = service.create_dictionary("First", is_active=False)
    second = service.create_dictionary("Second")
    hidden = service.create_dictionary("Removed")
    a = service.add_entry(first, "a", "A")
    b = service.add_entry(first, "b", "B")
    c = service.add_entry(second, "c", "C")
    gone = service.add_entry(hidden, "gone", "Gone")
    service.delete_dictionary(hidden)
    assert service.update_entry(a, replacement="edited")
    counts = {parent: service.list_dictionary_versions(parent)[1] for parent in (first, second, hidden)}

    result = await api.bulk_dictionary_entry_operations(
        api.BulkEntryOperation(entry_ids=[a, gone, c, 999999, b], operation="group", group_name="moved"),
        db=service.db,
    )
    assert (result.success, result.affected_count, result.failed_ids) == (False, 3, [gone, 999999])
    assert service.list_dictionary_versions(hidden)[1] == counts[hidden]
    for parent, expected in ((first, ["a", "b"]), (second, ["c"])):
        history, total = service.list_dictionary_versions(parent)
        assert total == counts[parent] + 1
        service.add_entry(parent, "extra", "extra")
        service.revert_dictionary_to_revision(parent, history[0]["revision"])
        entries = service.get_entries(parent, active_only=False)
        assert [(e["pattern"], e["group"]) for e in entries] == [(key, "moved") for key in expected]

    assert service.delete_entry(a)


@pytest.mark.asyncio
async def test_delete_counts_only_successful_occurrences(service: ChatDictionaryService) -> None:
    parent = service.create_dictionary("Repeated")
    a = service.add_entry(parent, "a", "A")
    b = service.add_entry(parent, "b", "B")
    before = service.list_dictionary_versions(parent)[1]
    result = await api.bulk_dictionary_entry_operations(
        api.BulkEntryOperation(entry_ids=[a, a, b], operation="delete"), db=service.db
    )
    assert (result.success, result.affected_count, result.failed_ids) == (False, 2, [a])
    history, total = service.list_dictionary_versions(parent)
    assert total == before + 1
    assert service.get_dictionary_version(parent, history[0]["revision"])["entries"] == []


@pytest.mark.asyncio
async def test_statement_failure_keeps_neighboring_edits(service: ChatDictionaryService) -> None:
    parent = service.create_dictionary("Neighbors")
    ids = [service.add_entry(parent, key, "value") for key in ("one", "two", "three")]
    lookup = ChatDictionaryService._entry_for_write

    def fail_middle(self, conn, entry_id):
        if entry_id == ids[1]:
            conn.execute("UPDATE dictionary_entries SET key = NULL WHERE id = ?", (entry_id,))
        return lookup(self, conn, entry_id)

    with patch.object(ChatDictionaryService, "_entry_for_write", fail_middle):
        result = await api.bulk_dictionary_entry_operations(
            api.BulkEntryOperation(entry_ids=ids, operation="deactivate"), db=service.db
        )

    assert (result.affected_count, result.failed_ids) == (2, [ids[1]])
    assert [entry["enabled"] for entry in service.get_entries(parent, active_only=False)] == [0, 1, 0]


@pytest.mark.asyncio
async def test_snapshot_failure_rolls_back_entire_bulk_edit(service: ChatDictionaryService) -> None:
    parents = [service.create_dictionary(name) for name in ("A", "B")]
    ids = [service.add_entry(parent, "key", "value") for parent in parents]
    versions = [service.list_dictionary_versions(parent) for parent in parents]
    save_snapshot = ChatDictionaryService._create_dictionary_version_snapshot

    def fail_second(self, conn, dictionary_id, **kwargs):
        if dictionary_id == parents[1]:
            raise RuntimeError("snapshot failed")
        return save_snapshot(self, conn, dictionary_id, **kwargs)

    with patch.object(ChatDictionaryService, "_create_dictionary_version_snapshot", fail_second):
        with pytest.raises(HTTPException) as exc:
            await api.bulk_dictionary_entry_operations(
                api.BulkEntryOperation(entry_ids=ids, operation="deactivate"), db=service.db
            )
    assert (exc.value.status_code, exc.value.detail) == (500, "Failed to perform bulk entry operation")
    assert all(service.get_entry(entry_id)["enabled"] for entry_id in ids)
    assert [service.list_dictionary_versions(parent) for parent in parents] == versions


@pytest.mark.asyncio
async def test_forty_edits_serialize_one_revision_in_one_transaction(tmp_path: Path) -> None:
    db = CharactersRAGDB(str(tmp_path / "trace.db"), client_id="1")
    try:
        service = ChatDictionaryService(db)
        parent = service.create_dictionary("Forty")
        ids = [service.add_entry(parent, str(i), "value", record_snapshot=False) for i in range(40)]
        before = service.list_dictionary_versions(parent)[1]
        statements = []
        db.get_connection().set_trace_callback(statements.append)
        with patch.object(json, "dumps", wraps=json.dumps) as dumps:
            result = await api.bulk_dictionary_entry_operations(
                api.BulkEntryOperation(entry_ids=ids, operation="deactivate"), db=db
            )
        db.get_connection().set_trace_callback(None)
        assert (result.success, result.affected_count) == (True, 40)
        assert service.list_dictionary_versions(parent)[1] == before + 1
        snapshots = [call.args[0] for call in dumps.call_args_list if isinstance(call.args[0], list)]
        assert [len(rows) for rows in snapshots if rows and "pattern" in rows[0]] == [40]
        assert all(not row["enabled"] for row in service.get_entries(parent, active_only=False))
        assert sum(statement.startswith("BEGIN") for statement in statements) == 1
        assert sum(statement.startswith("UPDATE dictionary_entries") for statement in statements) == 40
    finally:
        db.close_all_connections()


@pytest.mark.asyncio
async def test_operational_error_rolls_back_entire_bulk_edit_and_rejects_partial_commit(
    service: ChatDictionaryService,
) -> None:
    from tldw_Server_API.app.core.DB_Management.backends.base import TransientContentionError

    parent = service.create_dictionary("Contention")
    ids = [service.add_entry(parent, key, "value") for key in ("first", "second")]
    versions_before = service.list_dictionary_versions(parent)
    lookup = ChatDictionaryService._entry_for_write

    def raise_contention(self, conn, entry_id):
        if entry_id == ids[1]:
            raise TransientContentionError("deadlock detected")
        return lookup(self, conn, entry_id)

    with patch.object(ChatDictionaryService, "_entry_for_write", raise_contention):
        with pytest.raises(HTTPException) as exc:
            await api.bulk_dictionary_entry_operations(
                api.BulkEntryOperation(entry_ids=ids, operation="deactivate"), db=service.db
            )
    assert exc.value.status_code == 500
    assert all(service.get_entry(entry_id)["enabled"] for entry_id in ids)
    assert service.list_dictionary_versions(parent) == versions_before


def test_duplicate_non_delete_counts_distinct_entries_and_guards_deleted_toggle(
    service: ChatDictionaryService,
) -> None:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import InputError

    parent = service.create_dictionary("Distinct")
    entry_id = service.add_entry(parent, "dup", "val")
    failed = service.bulk_edit_entries([entry_id, entry_id], "deactivate")
    assert failed == []
    history, _ = service.list_dictionary_versions(parent)
    assert history[0]["summary"] == "Bulk deactivate applied to 1 entries"

    with pytest.raises(InputError):
        service.bulk_edit_entries([entry_id], "group", group_name="   ")

    assert service.toggle_entry_active(entry_id)
    assert service.get_entry(entry_id)["enabled"] in (True, 1)
    service.delete_dictionary(parent)
    assert not service.toggle_entry_active(entry_id)
