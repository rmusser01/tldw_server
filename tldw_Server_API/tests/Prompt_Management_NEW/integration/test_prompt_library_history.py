"""Real prompt-library history, sync and restore behavior."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.schemas.prompt_schemas import PromptVersionResponse
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase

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
