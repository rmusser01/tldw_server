"""Real prompt-library history, sync and restore behavior."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.schemas.prompt_schemas import PromptVersionResponse
from tldw_Server_API.app.core.DB_Management.Prompts_DB import ConflictError, PromptsDatabase

from . import test_recipe_persistence_boundaries as boundaries

history_client = boundaries.boundary_client

pytestmark = pytest.mark.integration


def _history(client, prompt_id):
    response = client.get(f"/api/v1/prompts/{prompt_id}/versions")
    assert response.status_code == 200, response.text
    return response.json()


def _restore(client, prompt_id, version):
    return client.post(f"/api/v1/prompts/{prompt_id}/versions/{version}/restore")


def test_history_extensions_remain_optional_for_generated_clients():
    schema = PromptVersionResponse.model_json_schema()
    assert schema["required"] == ["version"]
    assert "default" not in schema["properties"]["prompt_format"]
    assert "default" not in schema["properties"]["restorable"]
    legacy = PromptVersionResponse(version=1)
    assert (legacy.prompt_format, legacy.restorable) == ("legacy", False)


@pytest.mark.parametrize("overwrite", [False, True], ids=["update", "overwrite"])
def test_history_restores_each_authored_version_and_preserves_usage(history_client, overwrite):
    client, db = history_client
    row_id, uuid, _ = db.add_prompt("Library", "Old author", "First", keywords=["Blue"])
    if overwrite:
        db.add_prompt("Library", "New author", "Second", keywords=["Green"], overwrite=True)
    else:
        db.update_prompt_by_id(row_id, {"author": "New author", "details": "Second", "keywords": ["Green"]})
    db.record_prompt_usage(row_id)
    used = client.get(f"/api/v1/prompts/{row_id}").json()

    history = _history(client, row_id)
    assert [(item["version"], item["keywords"], item["restorable"]) for item in history] == [
        (1, ["Blue"], True), (2, ["Green"], True),
    ]
    for version, author, details, keywords in [(1, "Old author", "First", ["Blue"]), (2, "New author", "Second", ["Green"])]:
        response = _restore(client, row_id, version)
        assert response.status_code == 200, response.text
        saved = response.json()
        assert (saved["author"], saved["details"], saved["keywords"]) == (author, details, keywords)
        assert (saved["usage_count"], saved["last_used_at"]) == (1, used["last_used_at"])

    entries = db.get_sync_log_entries()
    parent = next(e for e in entries if e["entity_uuid"] == uuid and e["version"] == 1)
    first_link = next(e for e in entries if e["entity"] == "PromptKeywordLinks")
    assert parent["change_id"] < first_link["change_id"]
    assert parent["payload"]["keywords"] == ["Blue"]


def test_content_only_update_keeps_existing_keyword_display_and_empty_membership(history_client):
    client, db = history_client
    db.add_keyword("CaseSensitive")
    row_id, _, _ = db.add_prompt("Content", None, "First", keywords=["casesensitive"])
    db.update_prompt_by_id(row_id, {"details": "Second"})
    db.update_prompt_by_id(row_id, {"keywords": []})
    assert [entry["keywords"] for entry in _history(client, row_id)] == [
        ["CaseSensitive"], ["CaseSensitive"], [],
    ]
    assert _restore(client, row_id, 2).json()["keywords"] == ["CaseSensitive"]
    assert _restore(client, row_id, 3).json()["keywords"] == []


def test_reads_historical_text_but_declines_an_ambiguous_membership(history_client):
    client, db = history_client
    row_id, uuid, _ = db.add_prompt("Legacy", None, "Original", keywords=["original"])
    db.update_prompt_by_id(row_id, {"details": "Current", "keywords": ["current"]})
    with db.transaction() as conn:
        conn.execute(
            "UPDATE sync_log SET payload=json_remove(payload, '$.keywords', '$.prompt_format', "
            "'$.prompt_schema_version', '$.prompt_definition') WHERE entity_uuid=? AND version=1",
            (uuid,),
        )
    before = db.fetch_prompt_details(row_id)
    item = _history(client, row_id)[0]
    assert (item["details"], item["prompt_format"], item["keywords"], item["restorable"]) == (
        "Original", "legacy", None, False,
    )
    failed = _restore(client, row_id, 1)
    assert failed.status_code == 409, failed.text
    assert "snapshot" in failed.json()["detail"].lower()
    assert db.fetch_prompt_details(row_id) == before


def test_pruned_log_and_usage_delta_do_not_create_restorable_versions(history_client):
    client, db = history_client
    row_id, uuid, _ = db.add_prompt("Pruned", None, "Old")
    db.record_prompt_usage(row_id)
    with db.transaction() as conn:
        conn.execute("DELETE FROM sync_log WHERE entity_uuid=? AND version=1", (uuid,))
    before = db.fetch_prompt_details(row_id)
    assert _history(client, row_id) == []
    assert _restore(client, row_id, 1).status_code == 404
    assert _restore(client, row_id, 2).status_code in (404, 409)
    assert db.fetch_prompt_details(row_id) == before


def test_prestructured_snapshot_restores_to_legacy_after_a_recipe_edit(history_client):
    client, db = history_client
    row_id, uuid, _ = db.add_prompt("Recipe", None, "Text", system_prompt="Original", keywords=["old"])
    with db.transaction() as conn:
        conn.execute(
            "UPDATE sync_log SET payload=json_set(json_remove(payload, '$.prompt_format', "
            "'$.prompt_schema_version', '$.prompt_definition'), '$.keywords', json(?)) WHERE entity_uuid=?",
            (json.dumps(["old"]), uuid),
        )
    changed = client.put(f"/api/v1/prompts/{row_id}", json={**boundaries.recipe(), "keywords": ["new"]})
    assert changed.status_code == 200, changed.text
    assert changed.json()["prompt_format"] == "structured"
    response = _restore(client, row_id, 1)
    assert response.status_code == 200, response.text
    restored = response.json()
    assert (restored["prompt_format"], restored["prompt_schema_version"], restored["prompt_definition"]) == (
        "legacy", None, None,
    )
    assert restored["system_prompt"] == "Original"
    assert restored["keywords"] == ["old"]


def test_version_history_exposes_each_stored_native_definition(history_client):
    client, _ = history_client
    payload = boundaries.recipe()
    first = client.post("/api/v1/prompts", json=payload)
    assert first.status_code == 201, first.text
    row_id = first.json()["id"]
    payload["prompt_definition"]["blocks"][0].update({"name": "Context", "section_key": "context"})
    second = client.put(f"/api/v1/prompts/{row_id}", json=payload)
    assert second.status_code == 200, second.text
    items = _history(client, row_id)
    assert [(row["prompt_format"], row["prompt_schema_version"], row["prompt_definition"]) for row in items] == [
        ("structured", 2, first.json()["prompt_definition"]),
        ("structured", 2, second.json()["prompt_definition"]),
    ]
    assert _restore(client, row_id, 1).json()["prompt_definition"] == first.json()["prompt_definition"]


def test_unusable_stored_recipe_cannot_be_advertised_for_restore(history_client):
    client, db = history_client
    valid = client.post("/api/v1/prompts", json=boundaries.recipe()).json()
    with db.transaction() as conn:
        conn.execute(
            "UPDATE sync_log SET payload=json_set(payload, '$.prompt_schema_version', 99) WHERE entity_uuid=?",
            (valid["uuid"],),
        )
    item, = _history(client, valid["id"])
    assert item["restorable"] is False
    assert _restore(client, valid["id"], 1).status_code == 409
    assert client.get(f"/api/v1/prompts/{valid['id']}").json() == valid


def test_failed_keyword_link_rolls_back_the_authored_version_and_its_log(history_client):
    client, db = history_client
    row_id, _, _ = db.add_prompt("Durable", None, "Before", keywords=["old"])
    initial = db.get_sync_log_entries()
    with db.transaction() as conn:
        conn.execute("""
            CREATE TRIGGER interrupt_new_link BEFORE INSERT ON PromptKeywordLinks
            BEGIN SELECT RAISE(ABORT, 'fixture interrupted linking'); END
        """)
    response = client.put(
        f"/api/v1/prompts/{row_id}", json={"name": "Durable", "details": "After", "keywords": ["new"]},
    )
    assert response.status_code == 500, response.text
    assert db.get_sync_log_entries() == initial
    saved = client.get(f"/api/v1/prompts/{row_id}").json()
    assert (saved["details"], saved["keywords"], saved["version"]) == ("Before", ["old"], 1)


def test_complete_copy_of_an_incomplete_version_remains_restorable(history_client):
    client, db = history_client
    row_id, uuid, _ = db.add_prompt("Recovered", None, "First", keywords=["original"])
    with db.transaction() as conn:
        conn.execute(
            """INSERT INTO sync_log(entity, entity_uuid, operation, timestamp, client_id, version, payload)
               SELECT entity, entity_uuid, operation, timestamp, client_id, version, payload
               FROM sync_log WHERE entity_uuid=? AND version=1""", (uuid,),
        )
        conn.execute(
            """UPDATE sync_log SET payload=json_remove(payload, '$.keywords') WHERE change_id=(
                 SELECT MIN(change_id) FROM sync_log WHERE entity_uuid=? AND version=1
               )""", (uuid,),
        )
    db.update_prompt_by_id(row_id, {"keywords": ["new"]})
    first = _history(client, row_id)[0]
    assert first["restorable"] is True
    assert _restore(client, row_id, 1).json()["keywords"] == ["original"]


def test_unsuccessful_store_result_is_not_returned_as_a_restore(history_client, monkeypatch):
    client, db = history_client
    row_id, _, _ = db.add_prompt("Unchanged", None, "Still current")
    monkeypatch.setattr(db, "restore_prompt_version", lambda *_: (None, "No snapshot"))
    response = _restore(client, row_id, 1)
    assert response.status_code == 409, response.text
    assert response.json()["detail"] == "The requested prompt version could not be restored."


@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(st.lists(st.one_of(st.none(), st.lists(st.sampled_from(["red", "blue", "green"]), unique=True)), max_size=6))
def test_recorded_membership_survives_mixed_usage_and_content_updates(actions):
    with TemporaryDirectory() as directory:
        db = PromptsDatabase(Path(directory) / "prompts.db", client_id="history-property")
        try:
            row_id, _, _ = db.add_prompt("History", None, "initial")
            expected = {1: ("initial", [])}
            uses = 0
            for version, keywords in enumerate(actions, 2):
                if keywords is None:
                    db.record_prompt_usage(row_id)
                    uses += 1
                else:
                    details = f"content {version}"
                    db.update_prompt_by_id(row_id, {"details": details, "keywords": keywords})
                    expected[version] = (details, sorted(keywords))

            assert [entry["version"] for entry in db.get_prompt_versions(row_id)] == list(expected)
            for version, state in expected.items():
                db.restore_prompt_version(row_id, version)
                actual = db.fetch_prompt_details(row_id)
                assert (actual["details"], actual["keywords"]) == state
                assert actual["usage_count"] == uses
        finally:
            db.close_connection()


@pytest.mark.parametrize("collisions, expected_name", [
    ([], "Deleted-Title"),
    (["Deleted-Title", "Deleted 2 - Title"], "Deleted 3 - Title"),
])
def test_legacy_delete_releases_name_with_one_durable_tombstone(history_client, collisions, expected_name):
    client, db = history_client
    for name in collisions:
        db.add_prompt(name, None, "collision")
    created = client.post("/api/v1/prompts/create", json={
        "name": "Title", "content": "originaltoken", "keywords": ["Blue"],
    })
    assert created.status_code == 201, created.text
    old_id = created.json()["prompt_id"]
    old_uuid = db.get_prompt_by_id(old_id)["uuid"]
    assert client.delete(f"/api/v1/prompts/{old_uuid}").status_code == 204
    assert client.delete(f"/api/v1/prompts/{old_id}").status_code == 404
    assert client.get("/api/v1/prompts/Title").status_code == 404

    created_again = client.post("/api/v1/prompts/create", json={"name": "Title", "content": "replacementtoken"})
    assert created_again.status_code == 201, created_again.text
    new_id = created_again.json()["prompt_id"]
    assert new_id != old_id
    live = client.get("/api/v1/prompts/Title").json()
    assert (live["id"], live["version"], live["details"]) == (new_id, 1, "replacementtoken")
    assert live["uuid"] != old_uuid
    assert _restore(client, old_id, 1).status_code == 409
    assert db.add_prompt("Title", None, "replacementtoken", overwrite=True)[:2] == (new_id, live["uuid"])

    # Read committed state from another connection, including the raw FTS postings.
    db.close_connection()
    tombstone = db.get_prompt_by_id(old_id, include_deleted=True)
    assert (tombstone["uuid"], tombstone["name"], tombstone["deleted"], tombstone["version"]) == (
        old_uuid, expected_name, 1, 2,
    )
    conn = db.get_connection()
    assert conn.execute("SELECT 1 FROM PromptKeywordLinks WHERE prompt_id=?", (old_id,)).fetchone() is None
    assert conn.execute("SELECT rowid FROM prompts_fts WHERE prompts_fts MATCH 'originaltoken'").fetchall() == []
    assert [row[0] for row in conn.execute(
        "SELECT rowid FROM prompts_fts WHERE prompts_fts MATCH 'replacementtoken'"
    )] == [new_id]
    events = db.get_sync_log_entries()
    deletes = [event for event in events if event["entity_uuid"] == old_uuid and event["operation"] == "delete"]
    assert len(deletes) == 1
    deletion = deletes[0]
    assert deletion["version"] == 2
    assert deletion["payload"] == {key: tombstone[key] for key in (
        "uuid", "version", "last_modified", "client_id", "deleted",
    )}
    unlinks = [event for event in events if event["operation"] == "unlink"]
    assert len(unlinks) == 1
    assert unlinks[0]["payload"]["prompt_uuid"] == old_uuid
    assert unlinks[0]["change_id"] > deletion["change_id"]
    assert [db.get_prompt_by_name(name)["details"] for name in collisions] == ["collision"] * len(collisions)


def test_explicit_restore_and_overwrite_keep_the_intended_identity_after_recreation(history_client):
    client, db = history_client
    first_id, first_uuid, _ = db.add_prompt("Title", None, "First", keywords=["Blue"])
    assert db.soft_delete_prompt(first_id)
    restored = _restore(client, first_id, 1)
    assert restored.status_code == 200, restored.text
    assert (restored.json()["uuid"], restored.json()["name"], restored.json()["keywords"]) == (
        first_uuid, "Title", ["Blue"],
    )
    assert db.soft_delete_prompt(first_id)
    second_id, second_uuid, _ = db.add_prompt("Title", None, "Second")
    assert first_id != second_id
    assert db.soft_delete_prompt(second_id)
    # Clearing acknowledged sync history must not make overwrite revive the wrong row.
    db.delete_sync_log_entries([event["change_id"] for event in db.get_sync_log_entries()])
    with pytest.raises(ConflictError, match="Restore by ID"):
        db.add_prompt("Title", None, "Overwrite", overwrite=True)
    assert db.get_prompt_by_name("Title", include_deleted=True) is None
    assert db.update_prompt_by_id(second_id, {})[0] == second_uuid
    assert db.get_prompt_by_name("Title")["uuid"] == second_uuid
    assert db.get_prompt_by_id(first_id) is None


@pytest.fixture
def v7_client(history_client, tmp_path, monkeypatch):
    client, _ = history_client
    path = tmp_path / "legacy-v7.db"
    with monkeypatch.context() as patch:
        patch.setattr(PromptsDatabase, "_CURRENT_SCHEMA_VERSION", 7)
        old = PromptsDatabase(path, client_id="v7")
        try:
            old.add_prompt("Deleted-Title", None, "Collision")
            for authored, stored in [
                ("Title", "Title"), ("Deleted-Confirmed", "Deleted-Confirmed"),
                ("Other", "Deleted-Other"), ("Deleted 2 - Unknown", "Deleted 2 - Unknown"),
                ("Deleted-Used", "Deleted-Used"),
            ]:
                row_id, uuid, _ = old.add_prompt(authored, None, "Old")
                if authored == "Deleted-Used":
                    old.record_prompt_usage(row_id)
                with old.transaction() as conn:
                    row = conn.execute("SELECT * FROM Prompts WHERE id=?", (row_id,)).fetchone()
                    version = row["version"] + 1
                    conn.execute("UPDATE Prompts SET name=?, deleted=1, version=? WHERE id=?", (stored, version, row_id))
                    old._delete_fts_prompt(conn, row)
                    old._log_sync_event(conn, "Prompts", uuid, "delete", version, {
                        "uuid": uuid, "version": version, "deleted": 1,
                    })
                    if "Unknown" in stored:
                        conn.execute("DELETE FROM sync_log WHERE entity_uuid=? AND version=1", (uuid,))
        finally:
            old.close()
    db = PromptsDatabase(path, client_id="upgraded")
    monkeypatch.setitem(client.app.dependency_overrides, boundaries.prompts.get_prompts_db_for_user, lambda: db)
    try:
        yield client, db
    finally:
        db.close()


@pytest.mark.parametrize("name, alias", [("Title", "Deleted 2 - Title"), ("Deleted-Confirmed", "Deleted-Deleted-Confirmed")])
def test_v7_ordinary_create_releases_proven_legacy_name_once(v7_client, name, alias):
    client, db = v7_client
    old = db.get_prompt_by_name(name, include_deleted=True)
    uuid, old_id = old["uuid"], old["id"]
    before = db.get_sync_log_entries()
    # Two writers racing for the released name can only create one replacement.
    barrier = Barrier(2)

    def create():
        barrier.wait(timeout=10)
        return client.post("/api/v1/prompts/create", json={"name": name, "content": "New"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = [future.result() for future in [pool.submit(create), pool.submit(create)]]
    assert sorted(r.status_code for r in responses) == [201, 409]
    new_id = next(r for r in responses if r.status_code == 201).json()["prompt_id"]
    live = db.get_prompt_by_name(name)
    assert live["id"] == new_id != old_id
    assert (live["uuid"] != uuid, live["details"], live["version"]) == (True, "New", 1)
    repaired = db.get_prompt_by_id(old_id, include_deleted=True)
    assert (repaired["uuid"], repaired["name"], repaired["deleted"], repaired["version"]) == (uuid, alias, 1, 3)
    events = db.get_sync_log_entries()
    assert events[:len(before)] == before
    assert [(e["operation"], e["entity_uuid"], e["version"]) for e in events[len(before):]] == [
        ("create", live["uuid"], 1),
    ]
    # Moving a storage label never changes the authored sync head.
    assert db.fetch_prompt_details(uuid, include_deleted=True)["name"] == name
    assert [v["version"] for v in _history(client, old_id)] == [1]
    assert _restore(client, old_id, 1).status_code == 409
    assert db.add_prompt(name, None, "Live overwrite", overwrite=True)[0] == new_id
    db.update_prompt_by_id(new_id, {"name": "Moved replacement"})
    db.delete_sync_log_entries([e["change_id"] for e in db.get_sync_log_entries()])
    assert db.add_prompt(name, None, "Restored", overwrite=True)[:2] == (old_id, uuid)


def test_v7_authored_alias_with_an_intervening_usage_update_can_be_recreated(v7_client):
    client, db = v7_client
    name = "Deleted-Used"
    old = db.get_prompt_by_name(name, include_deleted=True)
    result = client.post("/api/v1/prompts/create", json={"name": name})
    assert result.status_code == 201, result.text
    assert result.json()["prompt_id"] != old["id"]
    repaired = db.get_prompt_by_id(old["id"], include_deleted=True)
    assert (repaired["name"], repaired["version"], repaired["usage_count"]) == ("Deleted-Deleted-Used", 4, 1)


def test_v7_unknown_alias_is_reserved(v7_client):
    client, db = v7_client
    name = "Deleted 2 - Unknown"
    before = db.get_sync_log_entries()
    old = dict(db.execute_query("SELECT * FROM Prompts WHERE name=?", (name,)).fetchone())
    assert db.get_prompt_by_name(name, include_deleted=True) is None
    assert client.post("/api/v1/prompts/create", json={"name": name}).status_code == 409
    with pytest.raises(ConflictError):
        db.add_prompt(name, None, "Claim alias", overwrite=True)
    assert dict(db.execute_query("SELECT * FROM Prompts WHERE id=?", (old["id"],)).fetchone()) == old
    assert db.get_sync_log_entries() == before


def test_v7_proven_alias_can_be_authored_without_claiming_the_archived_prompt(v7_client):
    client, db = v7_client
    old = db.get_prompt_by_name("Other", include_deleted=True)
    response = client.post("/api/v1/prompts/create", json={"name": "Deleted-Other"})
    assert response.status_code == 201, response.text
    assert response.json()["prompt_id"] != old["id"]
    assert db.get_prompt_by_name("Other", include_deleted=True)["uuid"] == old["uuid"]
    assert db.get_prompt_by_id(old["id"]) is None


def test_v7_failed_create_rolls_back_repair_and_explicit_overwrite_retains_identity(v7_client):
    client, db = v7_client
    old = db.get_prompt_by_name("Title", include_deleted=True)
    before = db.get_sync_log_entries()
    with db.transaction() as conn:
        conn.execute("""CREATE TRIGGER fail_new_prompt BEFORE INSERT ON Prompts BEGIN
            SELECT RAISE(ABORT, 'injected create failure');
        END""")
    response = client.post("/api/v1/prompts/create", json={"name": "Title"})
    assert response.status_code == 500
    assert db.get_prompt_by_id(old["id"], include_deleted=True) == old
    assert db.get_sync_log_entries() == before
    snapshot = db.execute_query("SELECT name FROM prompt_artifact_trash WHERE prompt_uuid=?", (old["uuid"],))
    assert snapshot.fetchone()["name"] == "Title"
    assert db.add_prompt("Title", None, "Restored", overwrite=True)[:2] == (old["id"], old["uuid"])
    assert db.get_prompt_by_id(old["id"])["version"] == 3


def test_delete_discards_a_residual_link_to_an_inactive_keyword(history_client):
    _, db = history_client
    prompt_id, _, _ = db.add_prompt("Dormant link", None, "Old", keywords=["Dormant"])
    keyword_id = db.get_active_keyword_by_text("Dormant")["id"]
    assert db.soft_delete_keyword("Dormant")
    with db.transaction() as conn:
        conn.execute("INSERT INTO PromptKeywordLinks(prompt_id, keyword_id) VALUES (?, ?)", (prompt_id, keyword_id))
    assert db.soft_delete_prompt(prompt_id)
    assert db.execute_query("SELECT 1 FROM PromptKeywordLinks WHERE prompt_id=?", (prompt_id,)).fetchone() is None


@pytest.mark.parametrize("overwrite", [True, False])
def test_restore_by_id_keeps_verbatim_name_when_a_new_prompt_uses_the_storage_alias(history_client, overwrite):
    _, db = history_client
    name = "  Title "
    row_id, uuid, _ = db.add_prompt(name, None, "Content")
    assert db.soft_delete_prompt(row_id)
    alias = db.get_prompt_by_id(row_id, include_deleted=True)["name"]
    new_id, new_uuid, _ = db.add_prompt(alias, None, "Unrelated", overwrite=overwrite)
    assert new_id != row_id and new_uuid != uuid
    assert db.update_prompt_by_id(row_id, {})[0] == uuid
    assert db.get_prompt_by_id(row_id)["name"] == name
    assert db.get_prompt_by_name(alias)["uuid"] == new_uuid
