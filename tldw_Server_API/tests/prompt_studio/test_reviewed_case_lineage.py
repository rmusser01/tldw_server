"""Live, project-authorized family history survives missing ancestors on both backends."""

from contextlib import closing
from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_prompts as prompts_api
from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories.lineage import backfill_lineage
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import InputError, PromptStudioDatabase
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import prompt_executor
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.bootstrap_manager import BootstrapManager


def _client(db, owner):
    app = FastAPI()
    app.include_router(prompts_api.router)

    async def request_connection():
        try:
            yield db
        finally:
            db.close_connection()

    app.dependency_overrides[prompts_api.get_prompt_studio_db] = request_connection
    app.dependency_overrides[prompts_api.get_prompt_studio_user] = lambda: {"user_id": owner, "is_admin": False}
    return TestClient(app)


def _url(prompt_id):
    return f"/api/v1/prompt-studio/prompts/{prompt_id}/lineage"


@pytest.mark.parametrize("removed", ["soft_middle", "hard_middle", "hard_root"])
def test_survivors_share_one_paged_authorized_family(prompt_studio_dual_backend_db, removed):
    _, db = prompt_studio_dual_backend_db
    project = db.create_project("Owned", user_id="1")["id"]
    other = db.create_project("Private", user_id="2")["id"]
    root = db.create_prompt(project, "Original")
    middle = db.create_prompt_version(root["id"], change_description="Revise")
    leaf = db.create_prompt_version(middle["id"], change_description="Revise")
    sibling = db.create_prompt_version(root["id"], name="Rename", change_description="Branch")
    unrelated = db.create_prompt(project, "Original", version_number=99)
    foreign = db.create_prompt(other, "Original")
    assert UUID(root["family_uuid"]) != UUID(unrelated["family_uuid"])
    with pytest.raises(InputError):
        db.create_prompt(other, "Cross-project derived", parent_version_id=root["id"])

    removed_id = root["id"] if removed == "hard_root" else middle["id"]
    assert db.delete_prompt(removed_id, hard_delete=removed.startswith("hard"))
    new = db.create_prompt(project, "Later", parent_version_id=leaf["id"])
    expected = sorted({root["id"], middle["id"], leaf["id"], sibling["id"], new["id"]} - {removed_id})
    with _client(db, "1") as client:
        pages = [client.get(_url(leaf["id"]), params={"page": i, "per_page": 2}) for i in (1, 2, 3)]
        assert [p.status_code for p in pages] == [200, 200, 200]
        rows = [r for p in pages for r in p.json()["data"]]
        assert [r["id"] for r in rows] == expected
        assert {r["family_uuid"] for r in rows} == {root["family_uuid"]}
        assert set(rows[0]) == {"id", "uuid", "name", "version_number", "parent_version_id", "family_uuid"}
        assert pages[0].json()["metadata"]["total"] == len(expected)
        assert pages[0].json()["metadata"]["family_uuid"] == root["family_uuid"]
        assert pages[0].json()["metadata"]["reviewed_case_capture_v1"] is True
        assert client.get(_url(removed_id)).status_code == 404
        assert client.get(_url(foreign["id"])).status_code in (403, 404)


def test_existing_components_backfill_on_upgrade(prompt_studio_dual_backend_db, tmp_path):
    label, db = prompt_studio_dual_backend_db
    owner = db.tenant_user_id if label == "postgres" else "1"
    project = db.create_project("Legacy", user_id=owner)["id"]
    other = db.create_project("Another project", user_id=owner)["id"]
    root = db.create_prompt(project, "Root")
    child = db.create_prompt(project, "Child", parent_version_id=root["id"])
    separated = db.create_prompt(project, "Child", version_number=2)
    foreign = db.create_prompt(other, "Foreign")
    cycle = db.create_prompt(project, "Cycle")
    descendant = db.create_prompt(project, "Cycle child", parent_version_id=cycle["id"])
    crossed = db.create_prompt(project, "Crossed")
    db.delete_prompt(root["id"])
    db.close()
    with db.transaction() as conn:
        db._cursor_exec(conn, "DROP INDEX idx_ps_prompt_family")
        db._cursor_exec(conn, "ALTER TABLE prompt_studio_prompts DROP COLUMN lineage_error")
        db._cursor_exec(conn, "ALTER TABLE prompt_studio_prompts DROP COLUMN family_uuid")
        for target, parent in ((cycle, cycle), (crossed, foreign)):
            db._cursor_exec(
                conn,
                "UPDATE prompt_studio_prompts SET parent_version_id = ? WHERE id = ?",
                (parent["id"], target["id"]),
            )
    path = db.db_path if label == "sqlite" else tmp_path / "placeholder.db"
    for _ in range(2):
        reopened = PromptStudioDatabase(path, "migration", backend=db.backend, tenant_user_id=owner)
        try:
            assert reopened.get_prompt(child["id"])["family_uuid"] == root["uuid"]
            assert reopened.get_prompt(separated["id"])["family_uuid"] == separated["uuid"]
            with _client(reopened, owner) as client:
                for record, reason in ((cycle, "cycle"), (descendant, "cycle"), (crossed, "cross_project_parent")):
                    response = client.get(_url(record["id"]))
                    assert response.status_code == 409
                    assert response.json()["detail"] == {"code": "lineage_unavailable", "reason": reason}
                    with pytest.raises(InputError):
                        reopened.create_prompt(project, "Invalid derived", parent_version_id=record["id"])
        finally:
            reopened.close()


def test_dangling_legacy_parent_is_unavailable(isolated_db):
    db = isolated_db
    project = db.create_project("Invalid", user_id="1")["id"]
    orphan = db.create_prompt(project, "Orphan")
    conn = db.get_connection()
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        conn.execute(
            "UPDATE prompt_studio_prompts SET family_uuid = NULL, parent_version_id = 9999 WHERE id = ?",
            (orphan["id"],),
        )
        conn.commit()
    finally:
        conn.execute("PRAGMA foreign_keys = ON")
    with closing(PromptStudioDatabase(db.db_path, "repair")) as reopened:
        with _client(reopened, "1") as client:
            response = client.get(_url(orphan["id"]))
            assert response.status_code == 409
            assert response.json()["detail"]["reason"] == "missing_parent"


def test_bootstrap_manager_and_stub_assign_family(prompt_studio_dual_backend_db):
    _, db = prompt_studio_dual_backend_db
    project = db.create_project("Bootstrap", user_id="1")["id"]
    db.ensure_prompt_stub(prompt_id=100, project_id=project)
    base = db.get_prompt(100)
    derived = BootstrapManager(db).create_bootstrapped_prompt(base["id"])
    assert UUID(base["family_uuid"])
    assert db.get_prompt(derived["id"])["family_uuid"] == base["family_uuid"]


def test_revert_copies_family_from_the_live_parent(prompt_studio_dual_backend_db):
    _, db = prompt_studio_dual_backend_db
    project = db.create_project("Revert", user_id="1")["id"]
    db.create_prompt(project, "Shared history", system_prompt="Earlier content.")
    current = db.create_prompt(project, "Shared history", version_number=2)
    reverted = db.revert_prompt_to_version(current["id"], 1)
    assert reverted["system_prompt"] == "Earlier content."
    assert reverted["parent_version_id"] == current["id"]
    assert reverted["family_uuid"] == current["family_uuid"]


def test_whitespace_provider_completion_fails_at_the_execute_endpoint(isolated_db, monkeypatch):
    project = isolated_db.create_project("Compare", user_id="1")["id"]
    prompt = isolated_db.create_prompt(project, "Review", user_prompt="{{source}}")
    completion = Mock(return_value={"choices": [{"message": {"content": "  \n"}}]})
    monkeypatch.setattr(prompt_executor, "call_prompt_studio_llm", completion)
    with _client(isolated_db, "1") as client:
        result = client.post(
            "/api/v1/prompt-studio/prompts/execute",
            json={
                "prompt_id": prompt["id"],
                "provider": "ollama",
                "model": "local",
                "inputs": {"source": "review"},
            },
        )
    completion.assert_called_once()
    assert result.status_code == 502
    assert result.json()["detail"] == "Upstream provider request failed."


@given(st.lists(st.one_of(st.none(), st.integers(min_value=0, max_value=30)), min_size=1, max_size=16))
@settings(max_examples=30, deadline=None)
def test_backfill_matches_independent_ancestor_walk_for_arbitrary_graphs(parent_choices):
    with closing(PromptStudioDatabase(":memory:", "lineage-property")) as db:
        project = db.create_project("Legacy graph", user_id="1")["id"]
        rows = [db.create_prompt(project, str(index)) for index in range(len(parent_choices))]
        parents = [None if choice is None else choice % len(rows) for choice in parent_choices]
        with db.transaction() as conn:
            for row, parent in zip(rows, parents):
                conn.execute(
                    "UPDATE prompt_studio_prompts SET family_uuid = NULL, parent_version_id = ? WHERE id = ?",
                    (None if parent is None else rows[parent]["id"], row["id"]),
                )
        backfill_lineage(db._impl)
        for index, row in enumerate(rows):
            cursor = index
            visited = {index}
            expected_family, expected_error = None, None
            while parents[cursor] is not None:
                cursor = parents[cursor]
                if cursor in visited:
                    expected_error = "cycle"
                    break
                visited.add(cursor)
            else:
                expected_family = rows[cursor]["uuid"]
            migrated = db.get_prompt(row["id"])
            assert (migrated["family_uuid"], migrated["lineage_error"]) == (expected_family, expected_error)
