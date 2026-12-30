"""Prompt history, version allocation and reverts agree on one project-scoped family."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import ConflictError, PromptStudioDatabase
from tldw_Server_API.tests.prompt_studio.test_reviewed_case_lineage import _client

pytestmark = pytest.mark.integration
BASE = "/api/v1/prompt-studio/prompts"


@pytest.fixture
def studio(prompt_studio_dual_backend_db):
    _, db = prompt_studio_dual_backend_db
    project = db.create_project("Owned", user_id="1")["id"]
    return db, project


def _history(client, prompt_id):
    response = client.get(f"{BASE}/history/{prompt_id}")
    assert response.status_code == 200, response.text
    return [item["id"] for item in response.json()["data"]]


def test_history_and_revert_ignore_same_named_root_after_rename(studio):
    db, project = studio
    root = db.create_prompt(project, "Before", system_prompt="Original instructions")
    other = db.create_prompt(project, "After", system_prompt="Unrelated instructions")
    with _client(db, "1") as client:
        edit = client.put(
            f"{BASE}/update/{root['id']}",
            json={
                "name": "After",
                "system_prompt": "Changed instructions",
                "change_description": "Rename",
            },
        )
        assert edit.status_code == 200, edit.text
        current = edit.json()["data"]
        assert _history(client, current["id"]) == [current["id"], root["id"]]
        assert _history(client, other["id"]) == [other["id"]]
        revert = client.post(f"{BASE}/revert/{current['id']}/1")
        assert revert.status_code == 200, revert.text
        restored = revert.json()["data"]
        assert restored["system_prompt"] == root["system_prompt"]
        assert restored["parent_version_id"] == current["id"]
        assert restored["version_number"] == 3
        assert _history(client, root["id"]) == [restored["id"], current["id"], root["id"]]
    assert db.get_prompt(restored["id"])["family_uuid"] == root["family_uuid"]
    with _client(db, "2") as denied:
        assert denied.get(f"{BASE}/history/{current['id']}").status_code == 403
        assert denied.post(f"{BASE}/revert/{current['id']}/1").status_code == 403


def test_bad_parent_cannot_write_a_child(studio):
    db, project = studio
    foreign = db.create_project("Other", user_id="2")["id"]
    other = db.create_prompt(foreign, "Foreign")
    deleted = db.create_prompt(project, "Deleted")
    assert db.delete_prompt(deleted["id"])
    with _client(db, "1") as client:
        for parent in (999999, other["id"], deleted["id"]):
            result = client.post(
                f"{BASE}/create",
                json={
                    "project_id": project,
                    "name": f"Invalid {parent}",
                    "user_prompt": "Hello",
                    "parent_version_id": parent,
                },
            )
            assert result.status_code == 400, result.text
        assert db.list_prompts(project)["prompts"] == []


def test_rename_rejects_stale_edits_and_allocates_historical_versions_in_family(studio):
    db, project = studio
    root = db.create_prompt(project, "Original", user_prompt="Prompt")
    renamed = db.create_prompt_version(root["id"], name="Renamed", change_description="Rename")
    with _client(db, "1") as client:
        stale = client.put(f"{BASE}/update/{root['id']}", json={"name": "Renamed again", "change_description": "Late"})
        assert stale.status_code == 409, stale.text
    with pytest.raises(ConflictError):
        db.create_prompt_version(root["id"], expected_version=1, change_description="Late improvement")
    historical = db.create_prompt_version(root["id"], change_description="Convert", allow_historical_parent=True)
    assert historical["version_number"] == 3
    assert historical["parent_version_id"] == root["id"]
    assert [r["id"] for r in db.list_prompt_versions(project, "Renamed")] == [
        historical["id"],
        renamed["id"],
        root["id"],
    ]


def test_unlinked_contiguous_roots_survive_further_edits_but_disjoint_versions_do_not_merge(studio):
    db, project = studio
    a = db.create_prompt(project, "Legacy", user_prompt="a")
    b = db.create_prompt(project, "Legacy", version_number=2, user_prompt="b")
    c = db.create_prompt_version(b["id"], name="Modern", change_description="Rename legacy")
    unrelated = db.create_prompt(project, "Modern", version_number=99, user_prompt="Other")
    with _client(db, "1") as client:
        assert _history(client, c["id"]) == [c["id"], b["id"], a["id"]]
        assert _history(client, unrelated["id"]) == [unrelated["id"]]
        assert client.post(f"{BASE}/revert/{c['id']}/99").status_code == 400
        restored = client.post(f"{BASE}/revert/{c['id']}/1")
        assert restored.status_code == 200, restored.text
        assert restored.json()["data"]["user_prompt"] == "a"
        assert restored.json()["data"]["version_number"] == 4
    assert db.get_prompt(a["id"])["family_uuid"] != b["family_uuid"]


def test_history_survives_missing_middle_and_hides_deleted_versions(studio):
    db, project = studio
    a = db.create_prompt(project, "A")
    b = db.create_prompt_version(a["id"], name="B", change_description="Rename")
    c = db.create_prompt_version(b["id"], name="C", change_description="Rename again")
    assert db.delete_prompt(b["id"], hard_delete=True)
    with _client(db, "1") as client:
        assert _history(client, c["id"]) == [c["id"], a["id"]]
        assert client.post(f"{BASE}/revert/{c['id']}/2").status_code == 400
        assert db.delete_prompt(a["id"])
        assert _history(client, c["id"]) == [c["id"]]
        assert client.post(f"{BASE}/revert/{c['id']}/1").status_code == 400


def test_duplicate_version_numbers_in_same_family_are_not_silently_selected(studio):
    db, project = studio
    root = db.create_prompt(project, "Root", system_prompt="a")
    other = db.create_prompt(project, "Derived", system_prompt="b", parent_version_id=root["id"])
    current = db.create_prompt_version(root["id"], name="Current", change_description="Renamed")
    with _client(db, "1") as client:
        assert _history(client, current["id"]) == [current["id"], other["id"], root["id"]]
        response = client.post(f"{BASE}/revert/{current['id']}/1")
        assert response.status_code == 409, response.text
        assert _history(client, current["id"]) == [current["id"], other["id"], root["id"]]


def test_concurrent_renames_of_one_source_commit_once(studio):
    db, project = studio
    root = db.create_prompt(project, "Start")
    other = PromptStudioDatabase(db.db_path_str, db.client_id, backend=db.backend)
    barrier = Barrier(2)

    def write(session, name):
        barrier.wait(timeout=10)
        try:
            return session.create_prompt_version(root["id"], name=name, expected_version=1, change_description="Rename")
        except ConflictError:
            return None
        finally:
            session.close_connection()

    try:
        with ThreadPoolExecutor(max_workers=2) as workers:
            a = workers.submit(write, db, "Left")
            b = workers.submit(write, other, "Right")
            outcomes = [a.result(timeout=10), b.result(timeout=10)]
        assert sum(row is not None for row in outcomes) == 1
        assert len(db.list_prompts(project)["prompts"]) == 2
    finally:
        other.close()


def test_explicit_branch_blocks_name_based_legacy_joins(studio):
    db, project = studio
    root = db.create_prompt(project, "Shared", user_prompt="a")
    renamed = db.create_prompt_version(root["id"], name="Renamed", change_description="Move")
    unrelated = db.create_prompt(project, "Shared", version_number=2, user_prompt="Unlinked")
    # Same-name singleton rows numbered one and two are insufficient evidence
    # once there is a verified second revision descending from version one.
    with pytest.raises(ConflictError):
        db.list_prompt_versions(project, "Shared")
    with _client(db, "1") as client:
        assert _history(client, root["id"]) == [renamed["id"], root["id"]]
        assert _history(client, unrelated["id"]) == [unrelated["id"]]
        assert client.post(f"{BASE}/revert/{unrelated['id']}/1").status_code == 400
    foreign = db.create_project("Foreign", user_id="2")["id"]
    assert db.list_prompt_versions(foreign, prompt_id=root["id"]) == []


def test_unrelated_high_version_cannot_stale_an_edit_or_change_allocation(studio):
    db, project = studio
    root = db.create_prompt(project, "Shared")
    unrelated = db.create_prompt(project, "Shared", version_number=99)
    revised = db.create_prompt_version(root["id"], expected_version=1, change_description="Edit")
    assert revised["version_number"] == 2
    assert db.delete_prompt(root["id"])
    assert [
        item["id"]
        for item in db.list_prompt_versions(
            project,
            prompt_id=revised["id"],
            include_deleted=True,
        )
    ] == [revised["id"], root["id"]]
    with _client(db, "1") as client:
        assert _history(client, unrelated["id"]) == [unrelated["id"]]
        assert _history(client, revised["id"]) == [revised["id"]]


def test_unverified_lineage_never_falls_back_to_name_or_allows_derivation(studio):
    db, project = studio
    root = db.create_prompt(project, "Broken")
    with db.transaction() as conn:
        db._cursor_exec(
            conn, "UPDATE prompt_studio_prompts SET lineage_error = ? WHERE id = ?", ("missing_parent", root["id"])
        )
    with _client(db, "1") as client:
        assert client.get(f"{BASE}/history/{root['id']}").status_code == 400
        invalid = client.post(
            f"{BASE}/create",
            json={
                "project_id": project,
                "name": "Derived",
                "user_prompt": "Hello",
                "parent_version_id": root["id"],
            },
        )
        assert invalid.status_code == 400
        assert client.post(f"{BASE}/revert/{root['id']}/1").status_code == 400
    assert len(db.list_prompts(project)["prompts"]) == 1


def test_revert_from_earlier_legacy_anchor_keeps_unlinked_history(studio):
    """Writing against version one must not make version two disappear."""
    db, project = studio
    first = db.create_prompt(project, "Legacy", user_prompt="First")
    second = db.create_prompt(project, "Legacy", version_number=2, user_prompt="Second")
    with _client(db, "1") as client:
        assert _history(client, first["id"]) == [second["id"], first["id"]]
        response = client.post(f"{BASE}/revert/{first['id']}/2")
        assert response.status_code == 200, response.text
        result = response.json()["data"]
        assert result["parent_version_id"] == first["id"]
        assert result["version_number"] == 3
        assert result["user_prompt"] == "Second"
        for anchor in (first, second, result):
            assert _history(client, anchor["id"]) == [result["id"], second["id"], first["id"]]
        stale = client.put(f"{BASE}/update/{second['id']}", json={"name": "Other", "change_description": "Late"})
        assert stale.status_code == 409, stale.text


def test_new_same_name_root_does_not_absorb_preexisting_branch(studio):
    """A high-numbered child predating the apparent legacy run is not a continuation."""
    db, project = studio
    root = db.create_prompt(project, "Legacy", user_prompt="First")
    branch = db.create_prompt(project, "Fork", version_number=3, parent_version_id=root["id"])
    other = db.create_prompt(project, "Legacy", version_number=2, user_prompt="Other")
    with _client(db, "1") as client:
        assert _history(client, branch["id"]) == [branch["id"], root["id"]]
        assert _history(client, other["id"]) == [other["id"]]


def test_later_explicit_branch_overlapping_legacy_versions_stays_separate(studio):
    """Matching revision numbers make a legacy join ambiguous regardless of insertion order."""
    db, project = studio
    # Create prior rows so last_root_id > version_number (exercises distinct MIN aliases on PG).
    for idx in range(3):
        db.create_prompt(project, f"Spacer-{idx}", user_prompt="x")
    root = db.create_prompt(project, "Shared", user_prompt="First")
    other = db.create_prompt(project, "Shared", version_number=2, user_prompt="Other")
    branch = db.create_prompt(project, "Fork", version_number=2, parent_version_id=root["id"])
    with _client(db, "1") as client:
        assert _history(client, root["id"]) == [branch["id"], root["id"]]
        assert _history(client, other["id"]) == [other["id"]]


def test_overlapping_branch_on_last_legacy_root_stays_separate(studio):
    """A branch overlapping the legacy run on the final root must also stay separate."""
    db, project = studio
    first = db.create_prompt(project, "LegacyLast", user_prompt="First")
    second = db.create_prompt(project, "LegacyLast", version_number=2, user_prompt="Second")
    branch = db.create_prompt(project, "ForkLast", version_number=1, parent_version_id=second["id"])
    with _client(db, "1") as client:
        assert _history(client, second["id"]) == [second["id"], branch["id"]]
        assert _history(client, first["id"]) == [first["id"]]
