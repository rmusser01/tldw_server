"""Native product behavior for portable prompts and incompatible recipe definitions."""

import json
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.DB_Management.Prompts_DB import ConflictError

from . import test_recipe_persistence_boundaries as boundaries

boundary_client = boundaries.boundary_client


def authored(**fields):
    return dict(
        {
            "v": 1,
            "name": "Notebook",
            "author": None,
            "details": "",
            "system_prompt": None,
            "user_prompt": "",
            "keywords": ["Field"],
            "artifact_type": "prompt",
            "prompt_format": "legacy",
            "prompt_schema_version": None,
            "prompt_definition": None,
            "deleted": False,
        },
        **fields,
    )


def test_foreign_recipe_can_edit_metadata_and_returns_the_original_definition(boundary_client):
    client, db = boundary_client
    uid = str(uuid4())
    definition = '{  "kind": "block_recipe", "schema_version": 2, "blocks": [] }'
    record = authored(
        artifact_type="recipe",
        prompt_format="structured",
        prompt_schema_version=2,
        prompt_definition=definition,
        system_prompt="System",
        user_prompt="",
    )
    with db.transaction() as conn:
        db.apply_prompt_artifact(conn, uid, record)
    url = f"/api/v1/prompts/{uid}"
    opened = client.get(url)
    assert opened.status_code == 200
    assert opened.json()["artifact_type"] == "recipe" and opened.json()["compatibility_only"]
    assert opened.json()["prompt_definition"] == json.loads(definition)
    opened_version = opened.json()["version"]
    edited = client.put(url, json={"name": "Renamed", "details": "Home note", "expected_version": opened_version})
    assert client.put(url, json={"name": "Stale", "expected_version": opened_version}).status_code == 409
    assert edited.status_code == 200, edited.text
    assert (edited.json()["system_prompt"], edited.json()["user_prompt"]) == ("System", "")
    assert (
        client.put(url, json={"name": "Renamed", "prompt_format": "legacy", "user_prompt": "replacement"}).status_code
        == 409
    )
    row = db.execute_query("SELECT prompt_definition_json FROM Prompts WHERE uuid=?", (uid,)).fetchone()
    assert row[0] == definition


def test_native_recipe_discriminator_and_history_survive_library_exchange(boundary_client):
    client, db = boundary_client
    created = client.post("/api/v1/prompts", json=boundaries.recipe("user"))
    assert created.status_code == 201, created.text
    row = created.json()
    assert row["artifact_type"] == "recipe" and not row["compatibility_only"]
    db.record_prompt_usage(row["id"])
    uid = row["uuid"]
    exact = db.execute_query("SELECT prompt_definition_json FROM Prompts WHERE uuid=?", (uid,)).fetchone()[0]
    record = authored(
        name=row["name"],
        artifact_type="recipe",
        prompt_format="structured",
        prompt_schema_version=2,
        prompt_definition=exact,
        system_prompt=row["system_prompt"],
        user_prompt=row["user_prompt"],
        details="Device edit",
    )
    with db.transaction() as conn:
        db.apply_prompt_artifact(conn, uid, record)
    current = client.get(f"/api/v1/prompts/{uid}").json()
    assert (current["id"], current["usage_count"], current["details"], current["keywords"]) == (
        row["id"],
        1,
        "Device edit",
        ["Field"],
    )
    assert db.get_prompt_versions(row["id"])[-1]["restorable"]
    assert db.get_prompt_versions(row["id"])[-1]["details"] == "Device edit"
    with pytest.raises(ConflictError), db.transaction() as conn:
        db.apply_prompt_artifact(conn, uid, {**record, "user_prompt": "Runtime fill"})
    assert client.get(f"/api/v1/prompts/{uid}").json() == current


def test_keyword_only_change_invalidates_open_keyword_editor(boundary_client):
    client, db = boundary_client
    prompt_id, uid, _ = db.add_prompt("Field guide", None, "Initial details", keywords=["Original"])
    url = f"/api/v1/prompts/{uid}"
    opened = client.get(url).json()
    db.update_keywords_for_prompt(prompt_id, ["Later"])
    assert client.get(url).json()["version"] == opened["version"]
    edits = {
        "name": "Field guide",
        "details": "Edited details",
        "keywords": ["Browser"],
        "expected_version": opened["version"],
        "expected_keywords": opened["keywords"],
    }
    assert client.put(url, json=edits).status_code == 409
    current = client.get(url).json()
    assert (current["details"], current["keywords"]) == ("Initial details", ["Later"])
    saved = client.put(url, json={**edits, "expected_keywords": current["keywords"]})
    assert saved.status_code == 200
    assert saved.json()["keywords"] == ["Browser"]


def test_metadata_edit_keeps_a_received_name_longer_than_the_native_create_limit(boundary_client):
    client, db = boundary_client
    uid = str(uuid4())
    name = "  " + "x" * 270 + "  "
    with db.transaction() as conn:
        db.apply_prompt_artifact(conn, uid, authored(name=name))
    url = f"/api/v1/prompts/{uid}"
    saved = client.put(url, json={"details": "Home edit", "expected_version": 1})
    assert saved.status_code == 200, saved.text
    assert (saved.json()["name"], saved.json()["details"]) == (name, "Home edit")
    assert client.put(url, json={"name": None}).status_code == 422
    assert client.put(url, json={"name": name + "x"}).status_code == 422


def test_partial_native_lane_edit_keeps_a_historical_v1_definition(boundary_client):
    client, db = boundary_client
    uid = str(uuid4())
    definition = ' { "schema_version": 1, "blocks": [], "format": "structured" }\n'
    with db.transaction() as conn:
        db.apply_prompt_artifact(conn, uid, authored(prompt_schema_version=1, prompt_definition=definition))
    url = f"/api/v1/prompts/{uid}"
    assert not client.get(url).json()["compatibility_only"]
    updated = client.put(url, json={"user_prompt": "Updated compatibility text"})
    assert updated.status_code == 200, updated.text
    row = db.execute_query(
        "SELECT prompt_schema_version,prompt_definition_json FROM Prompts WHERE uuid=?", (uid,)
    ).fetchone()
    assert tuple(row) == (1, definition)


def test_trash_retains_name_and_membership_when_another_prompt_reuses_the_name(boundary_client):
    client, db = boundary_client
    uid = str(uuid4())
    record = authored()
    with db.transaction() as conn:
        db.apply_prompt_artifact(conn, uid, record)
    assert client.delete(f"/api/v1/prompts/{uid}").status_code == 204
    saved = db.execute_query(
        "SELECT name,keywords_json FROM prompt_artifact_trash WHERE prompt_uuid=?", (uid,)
    ).fetchone()
    assert (saved[0], json.loads(saved[1])) == ("Notebook", ["Field"])
    second_id, second_uuid, _ = db.add_prompt("Notebook", None, "A separate native prompt")
    with pytest.raises(ConflictError), db.transaction() as conn:
        db.apply_prompt_artifact(conn, uid, record)
    assert db.get_prompt_by_uuid(second_uuid)["id"] == second_id
    assert db.get_prompt_by_uuid(uid, include_deleted=True)["deleted"]
    db.update_prompt_by_id(second_id, {"name": "Replacement"})
    with db.transaction() as conn:
        db.apply_prompt_artifact(conn, uid, record)
    restored = client.get(f"/api/v1/prompts/{uid}").json()
    assert (restored["name"], restored["keywords"], restored["system_prompt"], restored["user_prompt"]) == (
        "Notebook",
        ["Field"],
        None,
        "",
    )


@pytest.mark.parametrize("method", ["put", "overwrite", "native"])
def test_native_restore_retains_omitted_keywords_and_allows_explicit_clear(boundary_client, method):
    client, db = boundary_client
    prompt_id, uid, _ = db.add_prompt("  Field notes  ", None, None, keywords=["Alpha"])
    url = f"/api/v1/prompts/{uid}"
    assert client.delete(url).status_code == 204
    if method == "put":
        response = client.put(
            url, json={"name": "  Field notes  ", "expected_keywords": ["Alpha"], "details": "Restore"}
        )
        assert response.status_code == 200, response.text
    elif method == "overwrite":
        assert db.add_prompt("  Field notes  ", None, "Restore", overwrite=True)[1] == uid
    else:
        assert db.update_prompt_by_id(prompt_id, {"details": "Restore"})[0] == uid
    row = client.get(url).json()
    assert (row["name"], row["keywords"], row["details"]) == ("  Field notes  ", ["Alpha"], "Restore")
    assert client.delete(url).status_code == 204
    assert client.put(url, json={"name": "  Field notes  ", "keywords": []}).status_code == 200
    assert client.get(url).json()["keywords"] == []
