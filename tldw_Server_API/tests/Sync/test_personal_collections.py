"""Exercise the independently selected exchange and the same native collection through HTTP."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from threading import Barrier
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.endpoints import sync
from tldw_Server_API.app.api.v1.router_groups.content import iter_content_router_specs
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.tests.Collections.test_collections_postgres_bootstrap import (
    collections_backend as collections_backend,
)
from tldw_Server_API.tests.Collections.test_collections_postgres_bootstrap import (
    migrated_collections_serving as migrated_collections_serving,
)
from tldw_Server_API.tests.Sync.test_sync_v2_endpoints import _build_service

PRODUCT = "/api/v1/personal-collections"
SYNC = "/api/v1/sync"
EXCHANGE = f"{SYNC}/personal-collections"
STAMP = "2026-12-10T12:00:00Z"
MEMBERS = [
    {
        "id": str(uuid4()),
        "source_type": "note",
        "title": "A note",
        "created_at": STAMP,
        "target": {"domain": "notes.note", "object": str(uuid4())},
    },
    {"id": str(uuid4()), "source_type": "future", "title": "Unresolved", "created_at": STAMP, "target": None},
]
RECORD = {
    "v": 1,
    "name": "Trip",
    "description": "Field notes",
    "created_at": STAMP,
    "archived": False,
    "members": MEMBERS,
}


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def home(request, tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "native"))
    if request.param == "postgres":
        _, backend, _ = request.getfixturevalue("migrated_collections_serving")
    else:
        backend = DatabaseBackendFactory.create_backend(
            DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))
        )
    owners = {}
    for user in (1, 2):
        with scoped_context(user_id=user):
            owners[user] = CollectionsDatabase.from_backend(str(user), backend)
    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: owners[int(user_id)]))
    app = FastAPI()
    app.include_router(sync.router, prefix=SYNC)
    for spec in iter_content_router_specs():
        if spec.name == "personal_collections":
            app.include_router(spec.resolve_router(), prefix=spec.prefix)
    service = _build_service(tmp_path)
    actor = {"id": 1}
    app.dependency_overrides[get_request_user] = lambda: User(id=actor["id"], username=f"user{actor['id']}")
    app.dependency_overrides[sync.get_sync_v2_service] = lambda: service
    with scoped_context(user_id=1), TestClient(app) as client:
        yield client, backend, actor


def reserve(client, device="laptop"):
    response = client.post(
        f"{SYNC}/devices/register",
        json={
            "device_id": device,
            "display_name": device,
            "supported_domains": [],
        },
    )
    assert response.is_success, response.text
    result = client.post(
        f"{SYNC}/profile/bootstrap",
        json={
            "device_id": device,
            "mode": "offline_sync",
            "requested_domains": [],
            "client_instance": {"personal_collections_v1": True},
        },
    )
    assert result.is_success, result.text
    assert result.json()["dataset"]["domains"] == []
    return {"dataset_id": result.json()["active_dataset_id"], "device_id": device}


def enable(client, binding):
    ready = client.get(f"{EXCHANGE}/readiness", params=binding)
    assert ready.is_success, ready.text
    epoch = ready.json()["owner_epoch"]
    assert str(UUID(epoch)) == epoch
    scope = {**binding, "owner_epoch": epoch}
    selected = client.post(f"{EXCHANGE}/enable", json=scope)
    assert selected.json() == {**scope, "selected": True}, selected.text
    return scope


def native_create(client, record=RECORD):
    response = client.post(PRODUCT, json={"record": record})
    assert response.is_success, response.text
    item = response.json()
    assert item == {"id": str(UUID(item["id"])), "revision": 1, "record": record}
    return item


def test_product_and_exchange_require_authentication(home):
    client, _, _ = home
    del client.app.dependency_overrides[get_request_user]
    assert client.get(PRODUCT).status_code == 401
    assert client.get(f"{EXCHANGE}/readiness", params={"dataset_id": "home", "device_id": "laptop"}).status_code == 401


@pytest.mark.parametrize("kind", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_owner_upgrades_a_restored_pre_collection_catalog_and_keeps_its_generation(kind, tmp_path, request):
    from tldw_Server_API.app.core.DB_Management import personal_collections

    if kind == "postgres":
        owner, runtime, _ = request.getfixturevalue("migrated_collections_serving")
    else:
        owner = runtime = DatabaseBackendFactory.create_backend(
            DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "restore.db"))
        )
        CollectionsDatabase.from_backend("1", owner)
    epoch = owner.execute("SELECT generation FROM reading_bookmark_store").scalar
    # Reopen the previous catalog at the very same target after the migration process cached it.
    with owner.transaction() as conn:
        for table in (
            "personal_collection_versions",
            "personal_collection_creations",
            "personal_collection_receipts",
            "personal_collection_devices",
            "personal_collections",
        ):
            owner.execute(f"DROP TABLE {table}", connection=conn)
    if kind == "postgres":
        with pytest.raises(DatabaseError):
            CollectionsDatabase.from_backend("1", runtime)
    with scoped_context(user_id=1):
        native = CollectionsDatabase.from_backend("1", owner)
        assert personal_collections.create(native, RECORD)["revision"] == 1
    assert owner.execute("SELECT generation FROM reading_bookmark_store").scalar == epoch


def test_native_edits_duplicate_names_and_archived_collections_remain_owner_scoped(home):
    client, _, actor = home
    first = native_create(client)
    twin = native_create(client)
    assert first["id"] != twin["id"]
    url = f"{PRODUCT}/{first['id']}"
    archived = {**RECORD, "archived": True, "members": list(reversed(MEMBERS))}
    saved = client.put(url, json={"expected_revision": 1, "record": archived})
    assert saved.json() == {**first, "revision": 2, "record": archived}
    assert client.get(url).json() == saved.json()
    assert client.put(url, json={"expected_revision": 1, "record": RECORD}).status_code == 409
    assert client.get(PRODUCT, params={"limit": 1, "offset": 0}).json() == {"total": 2, "items": [saved.json()]}
    assert client.get(PRODUCT, params={"limit": 1, "offset": 1}).json() == {"total": 2, "items": [twin]}
    restored = {**RECORD, "name": "Restored", "members": MEMBERS[1:]}
    assert client.put(url, json={"expected_revision": 2, "record": restored}).json()["record"] == restored
    assert client.post(PRODUCT, json={"record": {**RECORD, "members": MEMBERS * 2}}).status_code == 422
    with scoped_context(user_id=2):
        actor["id"] = 2
        assert client.get(PRODUCT).json() == {"total": 0, "items": []}
        assert client.get(url).status_code == 404
        assert client.put(url, json={"expected_revision": 3, "record": RECORD}).status_code == 404


def test_retried_draft_creation_returns_original_result_after_edits_and_checks_account(home):
    client, backend, actor = home
    uid = str(uuid4())
    payload = {"creation_id": uid, "record": RECORD}
    original = client.post(PRODUCT, json=payload)
    assert original.status_code == 201, original.text
    assert original.json() == {"id": uid, "revision": 1, "record": RECORD}
    edited = {**RECORD, "name": "Revised after creation"}
    current = client.put(f"{PRODUCT}/{uid}", json={"expected_revision": 1, "record": edited}).json()
    assert current == {"id": uid, "revision": 2, "record": edited}
    assert client.post(PRODUCT, json=payload).json() == original.json()
    assert client.post(PRODUCT, json={**payload, "record": edited}).status_code == 409
    assert client.get(PRODUCT).json() == {"total": 1, "items": [current]}
    second = client.post(PRODUCT, json={**payload, "creation_id": str(uuid4())})
    assert second.status_code == 201 and second.json()["id"] != uid
    assert client.post(PRODUCT, json={**payload, "creation_id": "invalid"}).status_code == 422
    with scoped_context(user_id=2):
        actor["id"] = 2
        if backend.backend_type == BackendType.POSTGRESQL:
            assert backend.execute("SELECT id FROM personal_collection_creations").rows == []
        other = client.post(PRODUCT, json={**payload, "record": edited})
        assert other.status_code == 201 and other.json() == {"id": uid, "revision": 1, "record": edited}


def test_product_create_never_claims_an_existing_sync_or_unkeyed_native_identity(home):
    client, _, _ = home
    scope = enable(client, reserve(client))
    uid = str(uuid4())
    response = client.put(
        f"{EXCHANGE}/items/{uid}",
        json={
            **scope,
            "mutation_id": str(uuid4()),
            "expected_head": None,
            "record": RECORD,
        },
    )
    assert response.is_success, response.text
    unkeyed = native_create(client)["id"]
    for occupied in (uid, unkeyed):
        assert client.post(PRODUCT, json={"creation_id": occupied, "record": RECORD}).status_code == 409
        assert client.get(f"{PRODUCT}/{occupied}").json() == {"id": occupied, "revision": 1, "record": RECORD}


def test_native_creation_rolls_back_with_its_receipt_and_concurrent_retries_create_once(home, monkeypatch):
    client, backend, _ = home
    payload = {"creation_id": str(uuid4()), "record": RECORD}
    original = backend.execute

    def interrupt_receipt(sql, *args, **kwargs):
        if sql.startswith("INSERT INTO personal_collection_creations"):
            raise OSError("interrupted draft receipt")
        return original(sql, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(backend, "execute", interrupt_receipt)
        with pytest.raises(OSError, match="interrupted draft receipt"):
            client.post(PRODUCT, json=payload)
    assert client.get(PRODUCT).json() == {"total": 0, "items": []}
    barrier = Barrier(2)

    def retry():
        with scoped_context(user_id=1):
            barrier.wait(10)
            response = client.post(PRODUCT, json=payload)
            assert response.status_code == 201, response.text
            return response.json()

    with ThreadPoolExecutor(2) as pool:
        attempts = [pool.submit(retry) for _ in range(2)]
        first, second = (attempt.result() for attempt in attempts)
    assert first == second == {"id": payload["creation_id"], "revision": 1, "record": RECORD}
    assert client.get(PRODUCT).json() == {"total": 1, "items": [first]}


def test_exchange_replays_original_ack_after_product_edits_and_paginates_a_fixed_window(home):
    client, _, _ = home
    first = native_create(client)
    binding = reserve(client)
    flags = client.get(f"{SYNC}/capabilities", params={"dataset_id": binding["dataset_id"]}).json()[
        "compatibility_flags"
    ]
    assert flags["personal_collections_v1"] is True
    ready = client.get(f"{EXCHANGE}/readiness", params=binding).json()
    assert ready["selected"] is False
    assert client.post(f"{EXCHANGE}/enable", json={**binding, "owner_epoch": str(uuid4())}).status_code == 412
    assert client.post(f"{EXCHANGE}/scan", json={**binding, "owner_epoch": ready["owner_epoch"]}).status_code == 403
    scope = enable(client, binding)
    assert client.get(f"{SYNC}/reading/readiness", params=binding).json()["selected"] is False
    assert client.post(f"{EXCHANGE}/scan", json=binding).status_code == 422
    assert client.post(f"{EXCHANGE}/scan", json={**scope, "owner_epoch": str(uuid4())}).status_code == 412
    initial = client.post(f"{EXCHANGE}/scan", json=scope).json()
    [before] = initial["items"]
    assert initial == {**scope, "items": [before], "held": 0, "next": None}
    assert (before["id"], before["record"]) == (first["id"], RECORD)
    second_device = reserve(client, "tablet")
    assert client.get(f"{EXCHANGE}/readiness", params=second_device).json()["selected"] is False
    assert client.post(f"{EXCHANGE}/scan", json={**scope, **second_device}).status_code == 403
    bookmark_scope = {**scope, **second_device}
    assert client.post(f"{SYNC}/reading/enable", json=bookmark_scope).json()["selected"] is True
    assert client.get(f"{EXCHANGE}/readiness", params=second_device).json()["selected"] is False
    assert client.post(f"{EXCHANGE}/scan", json={**scope, "dataset_id": "other"}).status_code == 403
    write = {
        **scope,
        "mutation_id": str(uuid4()),
        "expected_head": before["head"],
        "record": {**RECORD, "members": list(reversed(MEMBERS))},
    }
    url = f"{EXCHANGE}/items/{first['id']}"
    ack = client.put(url, json=write)
    assert ack.is_success, ack.text
    assert ack.json() == {**scope, "id": first["id"], "head": ack.json()["head"], "record": write["record"]}
    assert ack.json()["head"] != before["head"]
    assert client.get(f"{PRODUCT}/{first['id']}").json() == {**first, "revision": 2, "record": write["record"]}
    # Return to the original bytes through native editing. The old head must stay stale (ABA).
    product = client.put(f"{PRODUCT}/{first['id']}", json={"expected_revision": 2, "record": RECORD})
    assert product.json() == {**first, "revision": 3}
    assert client.put(url, json=write).json() == ack.json()
    assert client.put(url, json={**write, "record": RECORD}).status_code == 409
    assert client.put(url, json={**write, "mutation_id": str(uuid4())}).status_code == 409
    new_id = str(uuid4())
    created = client.put(
        f"{EXCHANGE}/items/{new_id}",
        json={
            **write,
            "expected_head": None,
            "mutation_id": str(uuid4()),
            "record": RECORD,
        },
    )
    assert created.is_success, created.text
    assert client.get(f"{PRODUCT}/{new_id}").json()["record"] == RECORD
    page = client.post(f"{EXCHANGE}/scan", json={**scope, "limit": 1}).json()
    assert page["next"] and [i["id"] for i in page["items"]] == [first["id"]]
    native_create(client)
    end = client.post(f"{EXCHANGE}/scan", json={**scope, "limit": 1, "after": page["next"]}).json()
    assert end["next"] is None and [i["id"] for i in end["items"]] == [new_id]
    other_scope = enable(client, second_device)
    assert client.post(f"{EXCHANGE}/scan", json={**other_scope, "after": page["next"]}).status_code == 422


def test_large_collections_fit_individually_and_continue_within_the_same_window(home):
    client, _, _ = home
    scope = enable(client, reserve(client))
    # Each record fits the 8 MiB contract; together their multibyte JSON exceeds a scan page.
    record = {**RECORD, "members": [{**MEMBERS[1], "id": str(uuid4()), "title": "界" * 5_000} for _ in range(290)]}
    first = native_create(client, record)["id"]
    second = native_create(client, record)["id"]
    native_page = client.get(PRODUCT, params={"limit": 100, "offset": 0}).json()
    assert native_page["total"] == 2 and [item["id"] for item in native_page["items"]] == [first]
    following = client.get(PRODUCT, params={"limit": 100, "offset": len(native_page["items"])}).json()
    assert following["total"] == 2 and [item["id"] for item in following["items"]] == [second]
    assert client.get(PRODUCT, params={"offset": 2}).json() == {"items": [], "total": 2}
    page = client.post(f"{EXCHANGE}/scan", json={**scope, "limit": 100}).json()
    assert [item["id"] for item in page["items"]] == [first]
    assert page["next"]
    native_create(client)
    continuation = client.post(f"{EXCHANGE}/scan", json={**scope, "after": page["next"], "limit": 100}).json()
    assert [item["id"] for item in continuation["items"]] == [second]
    assert continuation["next"] is None


def test_ancestry_requires_the_selected_scope_and_an_unchanged_scanned_head(home):
    client, backend, actor = home
    binding = reserve(client)
    collection = native_create(client)
    scope = enable(client, binding)
    [initial] = client.post(f"{EXCHANGE}/scan", json=scope).json()["items"]
    item_id = collection["id"]
    url = f"{EXCHANGE}/ancestry"
    check = {**scope, "id": item_id, "head": initial["head"], "ancestor": initial["head"]}
    assert client.post(url, json=check).json() == {**check, "descends": True}
    native_url = f"{PRODUCT}/{item_id}"
    edited = {**RECORD, "name": "Edited in the browser"}
    assert client.put(native_url, json={"expected_revision": 1, "record": edited}).is_success
    assert client.post(url, json=check).status_code == 409
    [second] = client.post(f"{EXCHANGE}/scan", json=scope).json()["items"]
    operation = {**scope, "mutation_id": str(uuid4()), "expected_head": second["head"], "record": RECORD}
    third = client.put(f"{EXCHANGE}/items/{item_id}", json=operation)
    assert third.is_success, third.text
    current = {**check, "head": third.json()["head"]}
    for ancestor in (initial["head"], second["head"], current["head"]):
        proof = {**current, "ancestor": ancestor}
        assert client.post(url, json=proof).json() == {**proof, "descends": True}
    other_id = native_create(client)["id"]
    heads = client.post(f"{EXCHANGE}/scan", json=scope).json()["items"]
    different = {**current, "ancestor": next(item["head"] for item in heads if item["id"] == other_id)}
    assert client.post(url, json=different).json() == {**different, "descends": False}
    assert client.post(url, json={**current, "id": str(uuid4())}).status_code == 409
    assert client.post(url, json={**current, "owner_epoch": str(uuid4())}).status_code == 412
    assert client.post(url, json={**current, **reserve(client, "tablet")}).status_code == 403
    for key in current:
        assert client.post(url, json={**current, key: "x" * 2049}).status_code == 422
    assert client.post(url, json={**current, "record": RECORD}).status_code == 422
    with scoped_context(user_id=2):
        actor["id"] = 2
        assert client.post(url, json=current).status_code == 403
        if backend.backend_type == BackendType.POSTGRESQL:
            assert backend.execute("SELECT head FROM personal_collection_versions").rows == []


@contextmanager
def restore_collection_backup_after(backend):
    if backend.backend_type == BackendType.SQLITE:
        with (
            closing(sqlite3.connect(backend.config.sqlite_path)) as live,
            closing(sqlite3.connect(":memory:")) as backup,
        ):
            live.backup(backup)
            yield
            backup.backup(live)
        return
    # The restricted PostgreSQL role can take a logical backup of its own affected tables.
    tables = ("personal_collections", "personal_collection_versions", "personal_collection_receipts")
    with backend.transaction() as conn:
        records = {
            table: backend.execute(f"SELECT * FROM {table} WHERE user_id=?", ("1",), connection=conn).rows
            for table in tables
        }
    yield
    with backend.transaction() as conn:
        for table in reversed(tables):
            backend.execute(f"DELETE FROM {table} WHERE user_id=?", ("1",), connection=conn)
        for table, rows in records.items():
            for row in rows:
                columns = list(row)
                backend.execute(
                    f"INSERT INTO {table} ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
                    tuple(row[column] for column in columns),
                    connection=conn,
                )


def test_ancestry_after_restoring_an_older_backup_rejects_the_disappeared_branch(home):
    client, backend, _ = home
    scope = enable(client, reserve(client))
    item_id = native_create(client)["id"]
    native_url = f"{PRODUCT}/{item_id}"
    [first] = client.post(f"{EXCHANGE}/scan", json=scope).json()["items"]
    proof = {**scope, "id": item_id, "head": first["head"], "ancestor": first["head"]}
    assert client.post(f"{EXCHANGE}/ancestry", json=proof).json() == {**proof, "descends": True}
    with restore_collection_backup_after(backend):
        mutation = {
            **scope,
            "mutation_id": str(uuid4()),
            "expected_head": first["head"],
            "record": {**RECORD, "name": "Only on the surviving device"},
        }
        lost = client.put(f"{EXCHANGE}/items/{item_id}", json=mutation)
        assert lost.is_success, lost.text
    assert client.get(native_url).json()["revision"] == 1
    assert client.put(native_url, json={"expected_revision": 1, "record": {**RECORD, "name": "Alternate"}}).is_success
    [alternate] = client.post(f"{EXCHANGE}/scan", json=scope).json()["items"]
    assert client.put(native_url, json={"expected_revision": 2, "record": {**RECORD, "name": "Advanced"}}).is_success
    [later] = client.post(f"{EXCHANGE}/scan", json=scope).json()["items"]
    for ancestor, expected in ((first["head"], True), (alternate["head"], True), (lost.json()["head"], False)):
        check = {**proof, "head": later["head"], "ancestor": ancestor}
        assert client.post(f"{EXCHANGE}/ancestry", json=check).json() == {**check, "descends": expected}


def test_upgraded_collection_remembers_the_last_known_head_and_leaves_earlier_edits_unproven(home):
    client, backend, _ = home
    scope = enable(client, reserve(client))
    item_id = native_create(client)["id"]
    [first] = client.post(f"{EXCHANGE}/scan", json=scope).json()["items"]
    native_url = f"{PRODUCT}/{item_id}"
    assert client.put(native_url, json={"expected_revision": 1, "record": {**RECORD, "name": "At upgrade"}}).is_success
    [second] = client.post(f"{EXCHANGE}/scan", json=scope).json()["items"]
    # A pre-history catalog has its current native record and an empty, newly migrated evidence table.
    backend.execute("DELETE FROM personal_collection_versions WHERE user_id=? AND id=?", ("1", item_id))
    proof = {**scope, "id": item_id, "head": second["head"], "ancestor": second["head"]}
    assert client.post(f"{EXCHANGE}/ancestry", json=proof).json() == {**proof, "descends": True}
    assert client.put(native_url, json={"expected_revision": 2, "record": RECORD}).is_success
    [third] = client.post(f"{EXCHANGE}/scan", json=scope).json()["items"]
    for ancestor, expected in ((first["head"], False), (second["head"], True)):
        check = {**proof, "head": third["head"], "ancestor": ancestor}
        assert client.post(f"{EXCHANGE}/ancestry", json=check).json() == {**check, "descends": expected}


def test_failed_evidence_storage_rolls_back_native_and_sync_writes_with_their_receipts(home, monkeypatch):
    client, backend, _ = home
    scope = enable(client, reserve(client))
    item_id = str(uuid4())
    product = {"creation_id": item_id, "record": RECORD}
    operation = {**scope, "mutation_id": str(uuid4()), "expected_head": None, "record": RECORD}
    sync_url = f"{EXCHANGE}/items/{item_id}"
    original = backend.execute

    def fail_evidence(statement, *args, **kwargs):
        if statement.startswith("INSERT INTO personal_collection_versions"):
            raise OSError("interrupted version evidence")
        return original(statement, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(backend, "execute", fail_evidence)
        with pytest.raises(OSError, match="version evidence"):
            client.post(PRODUCT, json=product)
        with pytest.raises(OSError, match="version evidence"):
            client.put(sync_url, json=operation)
    assert client.get(f"{PRODUCT}/{item_id}").status_code == 404
    for table in ("personal_collection_creations", "personal_collection_receipts", "personal_collection_versions"):
        assert backend.execute(f"SELECT COUNT(*) FROM {table} WHERE user_id=?", ("1",)).scalar == 0
    created = client.put(sync_url, json=operation)
    assert created.is_success, created.text
    edit = {"expected_revision": 1, "record": {**RECORD, "name": "Second version"}}
    with monkeypatch.context() as patch:
        patch.setattr(backend, "execute", fail_evidence)
        with pytest.raises(OSError, match="version evidence"):
            client.put(f"{PRODUCT}/{item_id}", json=edit)
    assert client.get(f"{PRODUCT}/{item_id}").json() == {"id": item_id, "revision": 1, "record": RECORD}
    assert client.put(f"{PRODUCT}/{item_id}", json=edit).is_success
    [after] = client.post(f"{EXCHANGE}/scan", json=scope).json()["items"]
    proof = {**scope, "id": item_id, "head": after["head"], "ancestor": created.json()["head"]}
    assert client.post(f"{EXCHANGE}/ancestry", json=proof).json() == {**proof, "descends": True}


def test_concurrent_native_and_sync_writers_agree_and_failed_receipt_rolls_back(home, monkeypatch):
    client, backend, actor = home
    scope = enable(client, reserve(client))
    assert client.post(f"{EXCHANGE}/scan", json=scope).json() == {**scope, "items": [], "next": None, "held": 0}
    item = native_create(client)
    [observed] = client.post(f"{EXCHANGE}/scan", json=scope).json()["items"]
    url = f"{PRODUCT}/{item['id']}"
    exchange_url = f"{EXCHANGE}/items/{item['id']}"
    write = {
        **scope,
        "mutation_id": str(uuid4()),
        "expected_head": observed["head"],
        "record": {**RECORD, "name": "Home"},
    }

    original = backend.execute

    def interrupted(statement, *args, **kwargs):
        if statement.lstrip().startswith("INSERT INTO personal_collection_receipts"):
            raise OSError("simulated receipt storage failure")
        return original(statement, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(backend, "execute", interrupted)
        with pytest.raises(OSError, match="receipt storage failure"):
            client.put(exchange_url, json=write)
    assert client.get(url).json() == item
    barrier = Barrier(2)

    def edit(native):
        with scoped_context(user_id=1):
            barrier.wait(10)
            if native:
                return client.put(
                    url, json={"expected_revision": 1, "record": {**RECORD, "name": "Device"}}
                ).status_code
            return client.put(exchange_url, json=write).status_code

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(edit, [True, False])) == [200, 409]
    assert client.get(url).json()["revision"] == 2
    [latest] = client.post(f"{EXCHANGE}/scan", json=scope).json()["items"]
    committed = client.put(exchange_url, json={**write, "mutation_id": str(uuid4()), "expected_head": latest["head"]})
    assert committed.is_success, committed.text
    with scoped_context(user_id=2):
        actor["id"] = 2
        assert (
            client.get(f"{EXCHANGE}/readiness", params={k: scope[k] for k in ("dataset_id", "device_id")}).status_code
            == 403
        )
        if backend.backend_type == BackendType.POSTGRESQL:
            for table in ("personal_collections", "personal_collection_devices", "personal_collection_receipts"):
                assert backend.execute(f"SELECT * FROM {table}").rows == []
