"""Mounted dictionary mutations, durable matching modes, and single-entry responses."""

from contextlib import asynccontextmanager
from datetime import datetime

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import chat_dictionaries
from tldw_Server_API.app.core.Character_Chat.chat_dictionary import ChatDictionaryEntry, ChatDictionaryService
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import BackendConnectionWrapper, CharactersRAGDB

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
BASE = "/api/v1/chat/dictionaries"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def catalog(request, tmp_path):
    if request.param == "postgres":
        backend = request.getfixturevalue("pg_restricted_backend")
        db = CharactersRAGDB(":memory:", client_id="1", backend=backend)
    else:
        db = CharactersRAGDB(str(tmp_path / "ChaChaNotes.db"), client_id="1")
    try:
        yield db
    finally:
        db.close_all_connections()


@asynccontextmanager
async def mounted_client(db):
    app = FastAPI()
    app.include_router(chat_dictionaries.router, prefix="/api/v1/chat")
    app.dependency_overrides[chat_dictionaries.get_chacha_db_for_user] = lambda: db
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def json_response(client, method, path, *, status=200, **kwargs):
    response = await client.request(method, BASE + path, **kwargs)
    assert response.status_code == status, response.text
    return response.json()


def trace_catalog_sql(catalog, monkeypatch, trace):
    if catalog.backend_type == BackendType.SQLITE:
        catalog.get_connection().set_trace_callback(trace)
    else:
        execute = BackendConnectionWrapper.execute

        def record_query(conn, query, params=None):
            trace(query)
            return execute(conn, query, params)

        monkeypatch.setattr(BackendConnectionWrapper, "execute", record_query)


@pytest.mark.parametrize(
    ("kind", "pattern", "update", "final_kind", "sample", "processed"),
    [
        ("literal", "c.t", {"type": "regex"}, "regex", "cat", "MATCH"),
        ("regex", "d.g", {"type": "literal"}, "literal", "dog d.g", "dog MATCH"),
        ("regex", "c.t", {"pattern": "f.x"}, "regex", "fox", "MATCH"),
        ("regex", "/c.t/i", {"type": "literal"}, "literal", "CAT /c.t/i", "CAT MATCH"),
        ("literal", "word", {"pattern": "/f.x/i"}, "literal", "FOX /f.x/i", "FOX MATCH"),
        ("regex", "h.t", {"type": "literal", "pattern": "/[/"}, "literal", "hit /[/", "hit MATCH"),
    ],
)
async def test_partial_entry_edits_preserve_the_mode_used_by_processing(
    catalog, kind, pattern, update, final_kind, sample, processed
):
    async with mounted_client(catalog) as client:
        dictionary = await json_response(client, "POST", "", json={"name": "Matching modes"}, status=201)
        path = f"/{dictionary['id']}/entries"
        entry = await json_response(
            client, "POST", path, status=201, json={"pattern": pattern, "replacement": "MATCH", "type": kind}
        )
        updated = await json_response(client, "PUT", f"/entries/{entry['id']}", json=update)
        assert (updated["pattern"], updated["type"]) == (update.get("pattern", pattern), final_kind)
        reread = await json_response(client, "GET", path)
        assert reread["entries"] == [updated]
        result = await json_response(
            client, "POST", "/process", json={"text": sample, "dictionary_id": dictionary["id"]}
        )
        assert result["processed_text"] == processed


@pytest.mark.parametrize(
    ("kind", "pattern", "change", "status"),
    [
        ("literal", "[", {"type": "regex", "replacement": "changed"}, 400),
        ("regex", "a.b", {"pattern": "[", "replacement": "changed"}, 400),
        ("literal", "word", {"pattern": "[", "type": "regex", "replacement": "changed"}, 422),
    ],
)
async def test_rejected_entry_edits_keep_fields_and_revision(catalog, kind, pattern, change, status):
    async with mounted_client(catalog) as client:
        did = (await json_response(client, "POST", "", status=201, json={"name": "Validation"}))["id"]
        path = f"/{did}/entries"
        original = await json_response(
            client, "POST", path, status=201, json={"pattern": pattern, "type": kind, "replacement": "before"}
        )
        history = await json_response(client, "GET", f"/{did}/versions")
        await json_response(client, "PUT", f"/entries/{original['id']}", json=change, status=status)
        assert (await json_response(client, "GET", path))["entries"] == [original]
        assert await json_response(client, "GET", f"/{did}/versions") == history


@pytest.mark.parametrize("unrelated", [1, 100])
@pytest.mark.parametrize("enabled", [False, True])
async def test_create_and_edit_project_only_the_written_row(catalog, monkeypatch, unrelated, enabled):
    service = ChatDictionaryService(catalog)
    did = service.create_dictionary("Indexed response")
    for i in range(unrelated):
        service.add_entry(did, f"seed{i}", "existing", record_snapshot=False)

    # Observe the response after the actual mutation. Revision history also records
    # a complete snapshot, which serves a separate existing persistence contract.
    completed = False

    def observe_mutation(function):
        def run(*args, **kwargs):
            nonlocal completed
            value = function(*args, **kwargs)
            completed = True
            return value

        return run

    for name in ("add_entry", "update_entry"):
        monkeypatch.setattr(ChatDictionaryService, name, observe_mutation(getattr(ChatDictionaryService, name)))

    reads = []
    decoded_ids = []

    def trace(sql):
        normalized = " ".join(sql.lower().split())
        if completed and "from dictionary_entries" in normalized:
            reads.append(normalized)

    trace_catalog_sql(catalog, monkeypatch, trace)

    decode = ChatDictionaryEntry.from_dict

    def record_decode(row):
        if completed:
            decoded_ids.append(row["id"])
        return decode(row)

    monkeypatch.setattr(ChatDictionaryEntry, "from_dict", staticmethod(record_decode))

    async with mounted_client(catalog) as client:
        target = await json_response(
            client,
            "POST",
            f"/{did}/entries",
            status=201,
            json={
                "pattern": "target",
                "replacement": "original",
                "enabled": enabled,
            },
        )
        for response in ("create", "edit"):
            if response == "edit":
                completed = False
                reads.clear()
                decoded_ids.clear()
                target = await json_response(client, "PUT", f"/entries/{target['id']}", json={"replacement": "changed"})
            assert len(reads) == 1 and "e.id =" in reads[0], reads
            assert decoded_ids == [target["id"]]
            assert (target["dictionary_id"], target["priority"], target["enabled"]) == (did, unrelated + 1, enabled)
            assert target["replacement"] == ("original" if response == "create" else "changed")
            assert datetime.fromisoformat(target["updated_at"]) >= datetime.fromisoformat(target["created_at"])
            completed = False
            entries = (await json_response(client, "GET", f"/{did}/entries"))["entries"]
            assert next(entry for entry in entries if entry["id"] == target["id"]) == target


async def test_type_only_edit_validates_the_pattern_current_at_the_write(catalog, monkeypatch):
    async with mounted_client(catalog) as client:
        did = (await json_response(client, "POST", "", status=201, json={"name": "Concurrent edits"}))["id"]
        path = f"/{did}/entries"
        entry = await json_response(
            client, "POST", path, status=201, json={"pattern": "word", "replacement": "original"}
        )
        other = CharactersRAGDB(catalog.db_path_str, client_id="1", backend=catalog.backend)
        try:
            competing = ChatDictionaryService(other)
            update = ChatDictionaryService.update_entry

            def finish_other_edit_before_write(service, entry_id, **kwargs):
                # A separate editor saves a valid literal after the route's initial read.
                assert update(competing, entry_id, pattern="[")
                return update(service, entry_id, **kwargs)

            monkeypatch.setattr(ChatDictionaryService, "update_entry", finish_other_edit_before_write)
            await json_response(
                client, "PUT", f"/entries/{entry['id']}", status=400, json={"type": "regex", "replacement": "stale"}
            )
            observed = competing.get_entry(entry["id"], active_only=False)
            assert (observed["pattern"], observed["type"], observed["replacement"]) == ("[", "literal", "original")
        finally:
            other.close_all_connections()


async def test_explicit_literal_slash_text_round_trips_on_create(catalog):
    async with mounted_client(catalog) as client:
        did = (await json_response(client, "POST", "", status=201, json={"name": "Literal text"}))["id"]
        path = f"/{did}/entries"
        entry = await json_response(
            client, "POST", path, status=201, json={"pattern": "/[/", "type": "literal", "replacement": "seen"}
        )
        assert (await json_response(client, "GET", path))["entries"] == [entry]
        result = await json_response(client, "POST", "/process", json={"text": "text /[/", "dictionary_id": did})
        assert result["processed_text"] == "text seen"


async def test_empty_dictionary_statistics(catalog):
    async with mounted_client(catalog) as client:
        info = await json_response(client, "POST", "", status=201, json={"name": "Empty"})
        stats = await json_response(client, "GET", f"/{info['id']}/statistics")
    for key in (
        "total_entries", "literal_entries", "regex_entries", "enabled_entries", "disabled_entries",
        "probabilistic_entries", "timed_effect_entries", "zero_usage_entries", "average_probability",
        "total_usage_count", "pattern_conflict_count",
    ):
        assert stats[key] == 0, key
    assert stats["groups"] == stats["entry_usage"] == stats["pattern_conflicts"] == []
    assert stats["last_used"] is None


async def test_global_dictionary_statistics_on_empty_catalog(catalog):
    assert ChatDictionaryService(catalog).get_statistics() == {
        "total_dictionaries": 0, "active_dictionaries": 0, "total_entries": 0, "literal_entries": 0,
        "regex_entries": 0, "probabilistic_entries": 0, "average_entries_per_dictionary": 0.0,
    }


async def test_global_dictionary_statistics_follow_live_parents(catalog):
    service = ChatDictionaryService(catalog)
    service.create_dictionary("Live and empty")
    live = service.create_dictionary("Live but inactive")
    service.add_entry(live, "lit", "value", enabled=False)
    service.update_dictionary(live, is_active=False)
    removed = service.create_dictionary("Soft deleted")
    service.add_entry(removed, "r.g", "value", type="regex", probability=0.5)
    async with mounted_client(catalog) as client:
        response = await client.delete(f"{BASE}/{removed}")
        assert response.status_code == 204
        assert (await client.get(f"{BASE}/{removed}/statistics")).status_code == 404
    assert service.get_statistics() == {
        "total_dictionaries": 2, "active_dictionaries": 1, "total_entries": 1, "literal_entries": 1,
        "regex_entries": 0, "probabilistic_entries": 0, "average_entries_per_dictionary": 0.5,
    }


@pytest.mark.parametrize("size", [2, 100])
async def test_dictionary_mutation_response_entry_counts(catalog, monkeypatch, size):
    service = ChatDictionaryService(catalog)
    other = service.create_dictionary("Other dictionary")
    service.add_entry(other, "unrelated", "value", record_snapshot=False)
    reads = []

    def trace(query):
        sql = " ".join(query.lower().split())
        if sql.startswith("select") and "dictionary_entries" in sql:
            reads.append(sql)

    trace_catalog_sql(catalog, monkeypatch, trace)

    def observe_write(write):
        def observe(*args, **kwargs):
            result = write(*args, **kwargs)
            # The version snapshot belongs to the write; measure the response read separately.
            reads.clear()
            return result

        return observe

    for name in ("create_dictionary", "update_dictionary"):
        monkeypatch.setattr(ChatDictionaryService, name, observe_write(getattr(ChatDictionaryService, name)))

    async with mounted_client(catalog) as client:
        created = await json_response(client, "POST", "", status=201, json={"name": "All entries"})
        creation_reads = reads.copy()
        did = created["id"]
        for index in range(size):
            service.add_entry(did, f"entry-{index}", "value", enabled=index % 2 == 0, record_snapshot=False)
        active = await json_response(client, "PUT", f"/{did}", json={"name": "Renamed"})
        active_reads = reads.copy()
        inactive = await json_response(client, "PUT", f"/{did}", json={"is_active": False})
        inactive_reads = reads.copy()
        detail = await json_response(client, "GET", f"/{did}")
        listed = await json_response(client, "GET", "?include_inactive=true")

    assert created["entry_count"] == 0
    listed_counts = {item["id"]: item["entry_count"] for item in listed["dictionaries"]}
    assert listed_counts == {did: size, other: 1}
    assert active["entry_count"] == inactive["entry_count"] == detail["entry_count"] == len(detail["entries"]) == size
    for queries in (creation_reads, active_reads, inactive_reads):
        assert len(queries) == 1 and "count(*)" in queries[0], queries
        assert all(column not in queries[0] for column in ("e.*", "pattern", "content", "compiled"))


@pytest.mark.parametrize("size", [1, 100])
async def test_warm_dictionary_requests_do_not_migrate(catalog, monkeypatch, size):
    """Request-scoped service construction never rewrites a current catalog."""
    service = ChatDictionaryService(catalog)
    target = service.create_dictionary("Target")
    service.add_entry(target, "seed", "leaf")
    other = service.create_dictionary("Other")
    for i in range(size):
        service.add_entry(other, f"unrelated{i}", "ignored", record_snapshot=False)
    statements = []

    def trace(query):
        statements.append(" ".join(query.lower().split()))

    if catalog.backend_type == BackendType.POSTGRESQL:
        # Include direct schema verification alongside service wrapper calls.
        execute = catalog.backend.execute

        def observe(sql, *args, **kwargs):
            trace(sql)
            return execute(sql, *args, **kwargs)

        monkeypatch.setattr(catalog.backend, "execute", observe)
    else:
        trace_catalog_sql(catalog, monkeypatch, trace)

    async with mounted_client(catalog) as client:
        found = await json_response(client, "GET", f"/{target}")
        result = await json_response(client, "POST", "/process", json={"text": "seed", "dictionary_id": target})
    assert found["name"] == "Target"
    assert result["processed_text"] == "leaf"
    assert any("dictionary_entries" in sql for sql in statements)
    assert not [
        sql
        for sql in statements
        if sql.startswith(("create ", "alter ", "drop ", "pragma table_info"))
        or sql == "select id from chat_dictionaries"
        or ("update dictionary_entries" in sql and "sort_order" in sql)
    ]


async def test_delete_keeps_only_affected_order_contiguous(catalog):
    """Deletion closes gaps in the target without repairing unrelated entries."""
    service = ChatDictionaryService(catalog)
    target = service.create_dictionary("Target")
    first = service.add_entry(target, "first", "leaf")
    middle = service.add_entry(target, "middle", "leaf")
    last = service.add_entry(target, "last", "leaf")
    other = service.create_dictionary("Other")
    untouched = service.add_entry(other, "other", "leaf")
    with catalog.transaction() as conn:
        conn.execute("UPDATE dictionary_entries SET sort_order = 17 WHERE id = ?", (untouched,))
    assert service.delete_entry(middle)
    reopened = ChatDictionaryService(catalog)
    assert [reopened.get_entry(i)["sort_order"] for i in (first, last, untouched)] == [1, 2, 17]


async def test_revert_legacy_deletion_compacts_priorities_before_snapshot(catalog):
    service = ChatDictionaryService(catalog)
    target = service.create_dictionary("Target")
    first = service.add_entry(target, "first", "leaf")
    middle = service.add_entry(target, "middle", "leaf")
    last = service.add_entry(target, "last", "leaf")
    service.reorder_entries(target, [last, middle, first])

    # Older releases took snapshots after deletion before closing priority gaps.
    with catalog.transaction() as conn:
        conn.execute("DELETE FROM dictionary_entries WHERE id = ?", (middle,))
    service.update_dictionary(target, description="After deletion")
    revision = service.list_dictionary_versions(target)[0][0]["revision"]
    service.reorder_entries(target, [first, last])

    result = service.revert_dictionary_to_revision(target, revision)
    reopened = ChatDictionaryService(catalog)
    restored = reopened.get_dictionary_version(target, result["current_revision"])
    original = reopened.get_dictionary_version(target, revision)
    assert [entry["sort_order"] for entry in original["entries"]] == [1, 3]
    for entries in (reopened.get_entries(target), restored["entries"]):
        assert [(entry["id"], entry["sort_order"]) for entry in entries] == [(last, 1), (first, 2)]


async def test_bulk_add_and_clone_assign_contiguous_sort_order_across_warm_reopen(catalog):
    service = ChatDictionaryService(catalog)
    source = service.create_dictionary("Bulk source")
    service.bulk_add_entries(
        source,
        [
            {"pattern": "alpha", "replacement": "A"},
            {"pattern": "beta", "replacement": "B"},
        ],
    )
    service.add_entry(source, "gamma", "C")
    cloned = service.clone_dictionary(source, "Cloned target")
    service.add_entry(cloned, "delta", "D")

    reopened = ChatDictionaryService(catalog)
    assert [(e["pattern"], e["sort_order"]) for e in reopened.get_entries(source)] == [
        ("alpha", 1),
        ("beta", 2),
        ("gamma", 3),
    ]
    assert [(e["pattern"], e["sort_order"]) for e in reopened.get_entries(cloned)] == [
        ("alpha", 1),
        ("beta", 2),
        ("gamma", 3),
        ("delta", 4),
    ]
