"""Mounted dictionary writes and independent catalog reads on both supported databases."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Event

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.endpoints import chat_dictionaries as routes
from tldw_Server_API.app.api.v1.schemas.chat_dictionary_schemas import ProcessTextRequest
from tldw_Server_API.app.core.Character_Chat.chat_dictionary import ChatDictionaryService
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, InputError

API = "/api/v1/chat/dictionaries"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_integration)])
def catalog(request, tmp_path):
    options = {"db_path": str(tmp_path / "dictionary.sqlite"), "client_id": "1"}
    if request.param == "postgres":
        options.update(db_path=":memory:", backend=request.getfixturevalue("pg_restricted_backend"))
    owner = CharactersRAGDB(**options)
    reader = CharactersRAGDB(**options)
    service = ChatDictionaryService(owner)
    observer = ChatDictionaryService(reader)
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(routes.router, prefix="/api/v1/chat")
    app.dependency_overrides[routes.get_chacha_db_for_user] = lambda: owner
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client, service, observer
    finally:
        owner.close_all_connections()
        reader.close_all_connections()


def imported(client, fmt, name, **options):
    if fmt == "markdown":
        return client.post(f"{API}/import", json={"name": name, "content": "needle: thread", **options})
    return client.post(
        f"{API}/import/json",
        json={"data": {"name": name, "entries": [{"pattern": "needle", "replacement": "thread"}]}, **options},
    )


@pytest.mark.parametrize("value", [1.8, True, False])
@pytest.mark.parametrize("field", ["dictionary_ids", "dictionary_id"])
def test_process_request_rejects_noninteger_ids_before_coercion(value, field):
    with pytest.raises(ValidationError) as error:
        ProcessTextRequest.model_validate({"text": "needle", field: [value] if field == "dictionary_ids" else value})
    assert error.value.errors()[0]["loc"] == (field,)  # nosec B101


@pytest.mark.parametrize("value", ["[1.000000000000000001]", "[9223372036854775808]"])
def test_stringified_id_lists_preserve_decimal_precision_and_database_range(value):
    with pytest.raises(ValidationError) as error:
        ProcessTextRequest.model_validate({"text": "needle", "dictionary_ids": value})
    assert error.value.errors()[0]["loc"] == ("dictionary_ids",)  # nosec B101


# The first integer draw discovers constants across all imported modules. Allow
# that one-time scan when this property runs after the full mounted API suite.
@settings(deadline=timedelta(seconds=5))
@given(st.lists(st.integers(1, 1000), min_size=1, max_size=15))
def test_ordered_integral_selections_agree_across_all_representations(ids):
    repeated = ids + ids
    expected = list(dict.fromkeys(ids))
    for representation in (repeated, ",".join(map(str, repeated)), json.dumps(repeated)):
        assert ProcessTextRequest(text="needle", dictionary_ids=representation).dictionary_ids == expected  # nosec B101


def test_wire_numeric_ids_keep_fractional_precision_without_changing_integral_forms(catalog):
    client, service, _ = catalog
    child = service.create_dictionary("Child")
    service.add_entry(child, "needle", "picked")
    marker = f"{child}.000000000000000001"
    for path, body, loc in [
        (f"{API}/process", f'{{"text":"needle","dictionary_id":{marker}}}', ["body", "dictionary_id"]),
        (f"{API}/process", f'{{"text":"needle","dictionary_ids":[{marker}]}}', ["body", "dictionary_ids"]),
        (API, f'{{"name":"Bad","included_dictionary_ids":[{marker}]}}', ["body", "included_dictionary_ids"]),
        (
            f"{API}/import/json",
            f'{{"data":{{"name":"Bad","included_dictionary_ids":[{marker}]}}}}',
            ["body", "data", "included_dictionary_ids"],
        ),
    ]:
        response = client.post(path, content=body, headers={"content-type": "application/json"})
        assert response.status_code == 422, response.text  # nosec B101
        assert response.json()["detail"][0]["loc"] == loc  # nosec B101
    response = client.post(f"{API}/process", json={"text": "needle", "dictionary_id": float(child)})
    assert response.status_code == 200 and response.json()["processed_text"] == "picked"  # nosec B101


def test_mounted_id_writes_reject_invalid_members_without_selection_or_mutation(catalog):
    client, service, _ = catalog
    child = service.create_dictionary("Child")
    service.add_entry(child, "needle", "wrong")
    parent = service.create_dictionary("Parent")
    for bad in (child + 0.5, True, False):
        for route, call, field in [
            (f"{API}/process", client.post, {"text": "needle", "dictionary_ids": [bad]}),
            (f"{API}/process", client.post, {"text": "needle", "dictionary_id": bad}),
            (API, client.post, {"name": "Rejected create", "included_dictionary_ids": [bad]}),
            (f"{API}/{parent}", client.put, {"included_dictionary_ids": [bad]}),
            (
                f"{API}/import/json",
                client.post,
                {"data": {"name": "Rejected import", "included_dictionary_ids": [bad]}},
            ),
        ]:
            response = call(route, json=field)
            assert response.status_code == 422, (route, response.text)  # nosec B101
    assert service.get_dictionary(parent)["included_dictionary_ids"] == []  # nosec B101
    assert {d["name"] for d in service.list_dictionaries(include_inactive=True)} == {"Child", "Parent"}  # nosec B101


def test_list_csv_json_ids_keep_order_deduplication_and_explicit_empty(catalog):
    client, service, _ = catalog
    first = service.create_dictionary("First")
    service.add_entry(first, "middle", "end")
    second = service.create_dictionary("Second")
    service.add_entry(second, "start", "middle")
    for seq in (
        [str(second), float(first), second],
        f"{second}, {first}, {second}",
        f'[{second}, "{first}", {second}]',
    ):
        payload = {"text": "start", "dictionary_ids": seq}
        assert ProcessTextRequest.model_validate(payload).dictionary_ids == [second, first]  # nosec B101
        posted = client.post(f"{API}/process", json=payload)
        assert posted.status_code == 200 and posted.json()["processed_text"] == "end", posted.text  # nosec B101
    empty = client.post(f"{API}/process", json={"text": "start", "dictionary_ids": []})
    assert empty.json()["processed_text"] == "start"  # nosec B101
    assert client.post(f"{API}/process", json={"text": "start"}).json()["processed_text"] != "start"  # nosec B101
    result = client.post(f"{API}/import/json", json={"data": {"included_dictionary_ids": f"{second},{first},{first}"}})
    assert service.get_dictionary(result.json()["dictionary_id"])["included_dictionary_ids"] == [second, first]  # nosec B101


@pytest.mark.parametrize("fmt", ["create", "json"])
def test_metadata_write_limits_return_field_errors_and_no_dictionary(catalog, fmt):
    client, service, _ = catalog
    for key, value in [
        ("tags", ["a" * 41]),
        ("tags", [f"tag-{i}" for i in range(21)]),
        ("name", "n" * 101),
        ("description", "d" * 501),
        ("category", "c" * 101),
    ]:
        data = {"name": "Bad", key: value}
        response = client.post(
            API if fmt == "create" else f"{API}/import/json", json=data if fmt == "create" else {"data": data}
        )
        assert response.status_code == 422, (key, response.text)  # nosec B101
        assert any(key in e["loc"] for e in response.json()["detail"])  # nosec B101
    assert service.list_dictionaries(include_inactive=True) == []  # nosec B101


def test_legacy_metadata_is_readable_and_reads_leave_persisted_data_untouched(catalog):
    client, service, _ = catalog
    old = service.create_dictionary("Old")
    raw = json.dumps(["x" * 41, "Legacy"])
    with service.db.transaction() as conn:
        conn.execute("UPDATE chat_dictionaries SET tags=? WHERE id=?", (raw, old))
    source = {
        "name": "New",
        "description": "Valid",
        "category": " work ",
        "tags": ["A", "a", "x" * 40],
        "included_dictionary_ids": [str(old), old],
    }
    result = client.post(f"{API}/import/json", json={"data": source})
    assert result.status_code == 201, result.text  # nosec B101
    for url in [API, f"{API}/{old}", f"{API}/{old}/export/json"]:
        response = client.get(url)
        assert response.status_code == 200, response.text  # nosec B101
    info = client.get(f"{API}/{old}").json()
    assert info["tags"] == ["x" * 40, "Legacy"]  # nosec B101
    valid = client.get(f"{API}/{result.json()['dictionary_id']}").json()
    assert (valid["tags"], valid["category"], valid["included_dictionary_ids"]) == (["A", "x" * 40], "work", [old])  # nosec B101
    with service.db.transaction() as conn:
        assert conn.execute("SELECT tags FROM chat_dictionaries WHERE id=?", (old,)).fetchone()["tags"] == raw  # nosec B101


def test_historical_include_data_keeps_its_existing_order_without_repairing_the_row(catalog):
    client, service, _ = catalog
    first = service.create_dictionary("First")
    second = service.create_dictionary("Second")
    parent = service.create_dictionary("Parent")
    saved = f'[{first}.8, false, "obsolete", "{second}", -1, {first}]'
    with service.db.transaction() as conn:
        conn.execute("UPDATE chat_dictionaries SET included_dictionary_ids=? WHERE id=?", (saved, parent))
    assert client.get(f"{API}/{parent}").json()["included_dictionary_ids"] == [first, second]  # nosec B101
    with service.db.transaction() as conn:
        value = conn.execute("SELECT included_dictionary_ids FROM chat_dictionaries WHERE id=?", (parent,)).fetchone()
    assert value["included_dictionary_ids"] == saved  # nosec B101


@pytest.mark.parametrize("fmt", ["markdown", "json"])
@pytest.mark.parametrize("active", [None, True, False])
def test_activation_is_persisted_on_creation_and_in_every_revision(catalog, fmt, active):
    client, service, _ = catalog
    desired = active is not False
    res = imported(client, fmt, "Imported", **({} if active is None else {"activate": active}))
    assert res.status_code == 201, res.text  # nosec B101
    did = res.json()["dictionary_id"]
    assert service.get_dictionary(did)["is_active"] == desired  # nosec B101
    assert [d["id"] for d in service.list_dictionaries()] == ([did] if desired else [])  # nosec B101
    assert client.post(f"{API}/process", json={"text": "needle"}).json()["processed_text"] == (
        "thread" if desired else "needle"
    )  # nosec B101
    history = client.get(f"{API}/{did}/versions").json()["versions"]
    assert [x["change_type"] for x in reversed(history)] == ["create", f"import_{fmt}"]  # nosec B101
    for item in history:
        snapshot = client.get(f"{API}/{did}/versions/{item['revision']}").json()
        assert snapshot["dictionary"]["is_active"] is desired  # nosec B101


@pytest.mark.parametrize("fmt", ["markdown", "json"])
@pytest.mark.parametrize("fail", [True, False])
def test_import_end_is_published_as_one_transaction_or_can_retry(catalog, monkeypatch, fmt, fail):
    client, service, observer = catalog
    pending, release = Event(), Event()
    snapshot = ChatDictionaryService._create_dictionary_version_snapshot

    def pause(self, conn, dictionary_id, *, change_type, **kwargs):
        if change_type == f"import_{fmt}":
            pending.set()
            assert release.wait(10)  # nosec B101
            if fail:
                raise RuntimeError("fixture interrupts final revision")
        return snapshot(self, conn, dictionary_id, change_type=change_type, **kwargs)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(ChatDictionaryService, "_create_dictionary_version_snapshot", pause)
        future = pool.submit(imported, client, fmt, "Atomic", activate=False)
        try:
            assert pending.wait(10)  # nosec B101
            visible = observer.get_dictionary(name="Atomic")
        finally:
            release.set()
        response = future.result(timeout=10)
    assert visible is None  # nosec B101
    assert response.status_code == (500 if fail else 201), response.text  # nosec B101
    if fail:
        assert observer.get_dictionary(name="Atomic") is None  # nosec B101
        assert imported(client, fmt, "Atomic", activate=False).status_code == 201  # nosec B101
    record = observer.get_dictionary(name="Atomic")
    assert not record["is_active"]  # nosec B101
    assert len(service.get_entries(dictionary_id=record["id"], active_only=False)) == 1  # nosec B101


def test_direct_import_rejects_out_of_policy_metadata_before_publishing(catalog):
    _, service, observer = catalog
    child = service.create_dictionary("Existing")
    for key, value in [
        ("included_dictionary_ids", [child + 0.5]),
        ("included_dictionary_ids", [True]),
        ("included_dictionary_ids", False),
        ("tags", ["t" * 41]),
    ]:
        with pytest.raises(InputError):
            service.import_from_json({"name": "Rejected", key: value})
        assert observer.get_dictionary(name="Rejected") is None  # nosec B101


def test_service_update_and_rewrite_reject_invalid_ids_without_changing_the_saved_composition(catalog):
    _, service, observer = catalog
    child = service.create_dictionary("Child")
    parent = service.create_dictionary("Parent", included_dictionary_ids=[child])
    for value in ([child + 0.5], [True], False):
        with pytest.raises(InputError):
            service.update_dictionary(parent, included_dictionary_ids=value, update_included_dictionary_ids=True)
    for value in (child + 0.5, True, False):
        with pytest.raises(InputError):
            service.process_text("needle", dictionary_id=value)
    assert observer.get_dictionary(parent)["included_dictionary_ids"] == [child]  # nosec B101


@pytest.mark.parametrize("fmt", ["json", "markdown"])
def test_failure_after_import_cannot_leave_a_hidden_commit(catalog, monkeypatch, fmt):
    client, _, observer = catalog

    def failed_read(*args, **kwargs):
        raise RuntimeError("fixture stops post-import entry enumeration")

    monkeypatch.setattr(ChatDictionaryService, "get_entries", failed_read)
    response = imported(client, fmt, "Result", activate=False)
    stored = observer.get_dictionary(name="Result")
    if response.status_code == 201:
        assert response.json()["entries_imported"] == 1 and stored["id"] == response.json()["dictionary_id"]  # nosec B101
    else:
        assert response.status_code == 500 and stored is None  # nosec B101


def test_caught_import_failure_leaves_caller_transaction_intact(catalog, monkeypatch):
    _, service, observer = catalog
    seed = service.create_dictionary("Caller")
    save_snapshot = ChatDictionaryService._create_dictionary_version_snapshot

    def fail_at_end(self, conn, did, *, change_type, **kwargs):
        if change_type == "import_json":
            raise RuntimeError("fixture aborts the import")
        return save_snapshot(self, conn, did, change_type=change_type, **kwargs)

    monkeypatch.setattr(ChatDictionaryService, "_create_dictionary_version_snapshot", fail_at_end)
    with service.db.transaction() as conn:
        conn.execute("UPDATE chat_dictionaries SET description=? WHERE id=?", ("caller before", seed))
        with pytest.raises(RuntimeError):
            service.import_from_json({"name": "Failed child", "entries": [{"key": "one", "content": "two"}]})
        assert observer.get_dictionary(seed)["description"] is None  # nosec B101
        conn.execute("UPDATE chat_dictionaries SET category=? WHERE id=?", ("caller after", seed))
    assert observer.get_dictionary(name="Failed child") is None  # nosec B101
    row = observer.get_dictionary(seed)
    assert (row["description"], row["category"]) == ("caller before", "caller after")  # nosec B101
