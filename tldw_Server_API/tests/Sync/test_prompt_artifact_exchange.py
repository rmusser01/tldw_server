"""Exercise prompt exchange through authenticated routes and the actual per-user Prompt Library."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.endpoints import prompts, sync
from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict
from tldw_Server_API.app.core.DB_Management import prompt_artifact_exchange as exchange
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
from tldw_Server_API.app.core.Sync_Contracts.prompt_artifacts import FEATURE, ROUTE
from tldw_Server_API.tests.Sync.test_sync_v2_endpoints import _build_service

SYNC = "/api/v1/sync"
PRODUCT = "/api/v1/prompts"


def record(name="Research"):
    return {
        "v": 1,
        "name": name,
        "author": None,
        "details": "",
        "system_prompt": None,
        "user_prompt": "",
        "keywords": ["Lemon", "zest"],
        "artifact_type": "prompt",
        "prompt_format": "legacy",
        "prompt_schema_version": None,
        "prompt_definition": None,
        "deleted": False,
    }


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "native"))
    app = FastAPI()
    app.include_router(sync.router, prefix=SYNC)
    app.include_router(prompts.router, prefix=PRODUCT)
    service = _build_service(tmp_path)
    actor = {"id": 1}
    app.dependency_overrides[get_request_user] = lambda: User(id=actor["id"], username=f"user{actor['id']}")
    app.dependency_overrides[prompts.verify_prompts_user] = lambda: True
    app.dependency_overrides[sync.get_sync_v2_service] = lambda: service
    with TestClient(app) as client:
        yield client, actor


def reserve(client, device="laptop"):
    registration = client.post(
        f"{SYNC}/devices/register",
        json={
            "device_id": device,
            "display_name": device,
            "supported_domains": [],
        },
    )
    assert registration.is_success, registration.text
    response = client.post(
        f"{SYNC}/profile/bootstrap",
        json={
            "device_id": device,
            "mode": "offline_sync",
            "requested_domains": [],
            "client_instance": {FEATURE: True},
        },
    )
    assert response.is_success, response.text
    assert response.json()["dataset"]["domains"] == []
    return {"dataset_id": response.json()["active_dataset_id"], "device_id": device}


def enroll(client, binding):
    ready = client.get(f"{ROUTE}/readiness", params=binding)
    assert ready.is_success, ready.text
    scope = {**binding, "owner_epoch": ready.json()["owner_epoch"]}
    assert str(UUID(scope["owner_epoch"])) == scope["owner_epoch"]
    response = client.post(f"{ROUTE}/enable", json=scope)
    assert response.json() == {**scope, "selected": True}, response.text
    return scope


def test_enrollment_checks_account_device_epoch_and_product_access(home, monkeypatch):
    client, actor = home
    binding = reserve(client)
    flags = client.get(f"{SYNC}/capabilities", params={"dataset_id": binding["dataset_id"]}).json()[
        "compatibility_flags"
    ]
    assert flags[FEATURE] is True
    observed = client.get(f"{ROUTE}/readiness", params=binding).json()
    assert observed["selected"] is False
    scope = {**binding, "owner_epoch": observed["owner_epoch"]}
    assert client.post(f"{ROUTE}/scan", json=scope).status_code == 403
    assert client.post(f"{ROUTE}/enable", json={**scope, "owner_epoch": str(uuid4())}).status_code == 412
    assert enroll(client, binding) == scope
    other = reserve(client, "tablet")
    assert client.get(f"{ROUTE}/readiness", params=other).json()["selected"] is False
    assert client.post(f"{ROUTE}/scan", json={**scope, **other}).status_code == 403
    assert client.post(f"{ROUTE}/scan", json={**scope, "dataset_id": "different"}).status_code == 403
    actor["id"] = 2
    assert client.get(f"{ROUTE}/readiness", params=binding).status_code == 403
    actor["id"] = 1
    monkeypatch.setenv("PROMPTS_REQUIRE_ADMIN", "1")
    assert client.post(f"{ROUTE}/scan", json=scope).status_code == 403
    del client.app.dependency_overrides[get_request_user]
    assert client.get(f"{ROUTE}/readiness", params=binding).status_code == 401


def test_native_and_exchange_share_rows_and_immutable_receipts(home):
    client, _ = home
    authored = client.post(PRODUCT, json={"name": "Before enrollment", "user_prompt": "Draft", "keywords": ["B", "a"]})
    assert authored.is_success, authored.text
    scope = enroll(client, reserve(client))
    first = client.post(f"{ROUTE}/scan", json=scope).json()["items"][0]
    assert first["id"] == authored.json()["uuid"]
    assert first["record"]["keywords"] == ["a", "B"]
    item_id = str(uuid4())
    url = f"{ROUTE}/items/{item_id}"
    body = {**scope, "mutation_id": str(uuid4()), "expected_head": None, "record": record()}
    accepted = client.put(url, json=body)
    assert accepted.is_success, accepted.text
    native = client.get(f"{PRODUCT}/{item_id}").json()
    assert (native["uuid"], native["keywords"], native["system_prompt"], native["user_prompt"]) == (
        item_id,
        ["Lemon", "zest"],
        None,
        "",
    )
    changed = client.put(f"{PRODUCT}/{item_id}", json={"name": "Research", "author": "Edited", "keywords": ["Rind"]})
    assert changed.is_success, changed.text
    assert client.put(url, json=body).json() == accepted.json()
    assert client.put(url, json={**body, "record": record("Different")}).status_code == 409
    assert (
        client.put(
            url, json={**body, "mutation_id": str(uuid4()), "expected_head": accepted.json()["head"]}
        ).status_code
        == 409
    )
    collision = client.put(f"{ROUTE}/items/{uuid4()}", json={**body, "mutation_id": str(uuid4())})
    assert collision.status_code == 409
    page = client.post(f"{ROUTE}/scan", json={**scope, "limit": 1}).json()
    assert page["items"] == [first] and page["next"]
    assert client.post(f"{ROUTE}/scan", json={**scope, "after": page["next"] + "1"}).status_code == 422
    [current] = client.post(f"{ROUTE}/scan", json={**scope, "after": page["next"]}).json()["items"]
    assert current["record"]["author"] == "Edited"
    assert current["record"]["keywords"] == ["Rind"]
    witness = {**scope, "id": item_id, "head": current["head"], "ancestor": accepted.json()["head"]}
    assert client.post(f"{ROUTE}/ancestry", json=witness).json() == {**witness, "descends": True}
    assert client.post(f"{ROUTE}/ancestry", json={**witness, "head": accepted.json()["head"]}).status_code == 409


def native_scope(db):
    db.user_id = "1"
    epoch = exchange.selection(db, "home", "laptop")["owner_epoch"]
    exchange.selection(db, "home", "laptop", enable_epoch=epoch)
    return ("home", "laptop", epoch)


def test_backup_branch_keyword_only_edit_trash_and_missing_identity(tmp_path):
    db = PromptsDatabase(tmp_path / "active.db", "native")
    scope = native_scope(db)
    key, uid, _ = db.add_prompt("A", None, "base", user_prompt="", keywords=["café"])

    def item(owner):
        return exchange.scan(owner, *scope, None, 10)["items"][0]

    common = item(db)
    with closing(sqlite3.connect(tmp_path / "earlier.db")) as dest:
        db.get_connection().backup(dest)
    db.update_keywords_for_prompt(key, ["café", "z"])
    newer = item(db)
    assert newer["record"]["keywords"] == ["café", "z"] and newer["head"] != common["head"]
    assert exchange.ancestry(db, *scope, uid, newer["head"], common["head"])["descends"]
    db.soft_delete_keyword("z")
    reverted = item(db)
    assert reverted["record"] == common["record"] and reverted["head"] != common["head"]
    assert exchange.ancestry(db, *scope, uid, reverted["head"], newer["head"])["descends"]
    db.record_prompt_usage(key)
    assert item(db) == reverted
    db.close()

    restored = PromptsDatabase(tmp_path / "earlier.db", "restore")
    restored.user_id = "1"
    assert item(restored) == common
    restored.update_keywords_for_prompt(key, ["café", "z"])
    independent = item(restored)
    assert independent["record"] == newer["record"]
    assert independent["head"] != newer["head"]
    for n in range(4):
        restored.update_prompt_by_id(key, {"details": f"fork {n}"})
    fork = item(restored)
    assert exchange.ancestry(restored, *scope, uid, fork["head"], common["head"])["descends"]
    assert exchange.ancestry(restored, *scope, uid, fork["head"], independent["head"])["descends"]
    assert not exchange.ancestry(restored, *scope, uid, fork["head"], newer["head"])["descends"]
    with restored.transaction() as conn:
        conn.execute("DELETE FROM Prompts WHERE id=?", (key,))
    assert exchange.scan(restored, *scope, None, 10)["items"] == []
    with pytest.raises(BookmarkConflict):
        exchange.put(restored, *scope, uid, str(uuid4()), fork["head"], fork["record"])
    replacement = exchange.put(restored, *scope, uid, str(uuid4()), None, fork["record"])
    assert not exchange.ancestry(restored, *scope, uid, replacement["head"], fork["head"])["descends"]
    restored.close()


def test_failed_receipt_rolls_back_native_body_and_concurrent_cas_has_one_success(tmp_path):
    db = PromptsDatabase(tmp_path / "library.db", "native")
    scope = native_scope(db)
    uid = str(uuid4())
    with db.transaction() as conn:
        conn.execute("""CREATE TRIGGER refuse_receipt BEFORE INSERT ON prompt_artifact_receipts
                        BEGIN SELECT RAISE(ABORT,'simulated storage failure'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        exchange.put(db, *scope, uid, str(uuid4()), None, record())
    assert db.get_prompt_by_uuid(uid, include_deleted=True) is None
    assert db.fetch_all_keywords() == []
    with db.transaction() as conn:
        conn.execute("DROP TRIGGER refuse_receipt")
    gate = Barrier(2)

    def insert(name):
        try:
            gate.wait()
            return exchange.put(db, *scope, uid, str(uuid4()), None, record(name))
        except BookmarkConflict:
            return None
        finally:
            db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(insert, ("Left", "Right")))
    [winner] = [result for result in results if result]
    assert db.get_prompt_by_uuid(uid)["name"] == winner["record"]["name"]
    assert db.get_connection().execute("SELECT COUNT(*) FROM prompt_artifact_receipts").fetchone()[0] == 1
    db.close()


def test_v7_trash_upgrade_requires_witnessed_original_fields(tmp_path, monkeypatch):
    path = tmp_path / "before-sync.db"
    with monkeypatch.context() as old_code:
        old_code.setattr(PromptsDatabase, "_CURRENT_SCHEMA_VERSION", 7)
        old = PromptsDatabase(path, "old-server")
        first, known, _ = old.add_prompt("Original", None, "Archive", keywords=["z", "A"])
        second, unknown, _ = old.add_prompt("Unwitnessed", None, None, keywords=["old"])
        old.record_prompt_usage(first)
        old.soft_delete_prompt(first)
        old.soft_delete_prompt(second)
        with old.transaction() as conn:
            conn.execute(
                "DELETE FROM sync_log WHERE entity='Prompts' AND entity_uuid=? AND operation='create'", (unknown,)
            )
        old.close()
    db = PromptsDatabase(path, "upgraded-server")
    scope = native_scope(db)
    page = exchange.scan(db, *scope, None, 1)
    assert page["held"] == 0 and page["next"]
    [item] = page["items"]
    assert item["id"] == known and item["record"]["deleted"]
    assert (item["record"]["name"], item["record"]["keywords"]) == ("Original", ["A", "z"])
    rest = exchange.scan(db, *scope, page["next"], 1)
    assert rest["items"] == [] and rest["held"] == 1 and rest["next"] is None
    with pytest.raises(BookmarkConflict):
        exchange.put(db, *scope, unknown, str(uuid4()), None, record())
    assert db.get_prompt_by_uuid(unknown, include_deleted=True)["deleted"]
    db.close()


def test_incoming_trash_of_keyworded_prompt_can_retry_and_restore(tmp_path):
    db = PromptsDatabase(tmp_path / "prompts.db", "native")
    try:
        scope = native_scope(db)
        native_id, uid, _ = db.add_prompt("Native", None, "Body", user_prompt="", keywords=["lime", "zest"])
        [original] = exchange.scan(db, *scope, None, 10)["items"]
        mutation = str(uuid4())
        trash = {**original["record"], "deleted": True}
        accepted = exchange.put(db, *scope, uid, mutation, original["head"], trash)
        assert db.get_prompt_by_uuid(uid, include_deleted=True)["deleted"]
        assert not db.fetch_keywords_for_prompt(native_id)
        assert exchange.put(db, *scope, uid, mutation, original["head"], trash) == accepted
        [deleted] = exchange.scan(db, *scope, None, 10)["items"]
        assert deleted["record"] == trash and deleted["head"] == accepted["head"]
        restored = exchange.put(db, *scope, uid, str(uuid4()), accepted["head"], original["record"])
        assert db.get_prompt_by_uuid(uid)["id"] == native_id
        assert sorted(db.fetch_keywords_for_prompt(native_id)) == ["lime", "zest"]
        assert restored["head"] not in {original["head"], accepted["head"]}
    finally:
        db.close()
