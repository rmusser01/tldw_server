"""Stored prompt improvements through the exported library and the real version store."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Event

import pytest

from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import (
    ConflictError,
    DatabaseError,
    PromptStudioDatabase,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import PromptImprover, prompt_improver

pytestmark = pytest.mark.integration


def make_prompt(db, **fields):
    project = db.create_project("Operator notes", user_id="owner")
    signature = db.create_signature(project["id"], "Inputs", input_schema=[], output_schema=[])
    return db.create_prompt(
        project["id"], "Instructions", signature_id=signature["id"], client_id="first-editor",
        few_shot_examples=[{"input": "example"}], modules_config={"enabled": True}, **fields,
    )


def versions(db, parent):
    return db.list_prompt_versions(parent["project_id"], parent["name"])


@pytest.mark.parametrize("system,user", [(None, "Explain."), ("Be brief.", None), ("Be brief.", "Explain.")])
def test_stored_improvement_releases_reader_and_returns_saved_child(
    prompt_studio_dual_backend_db, monkeypatch, system, user,
):
    backend, db = prompt_studio_dual_backend_db
    parent = make_prompt(db, system_prompt=system, user_prompt=user)
    db.close_connection()
    observed = []
    checked_out = set()
    if backend == "postgres":
        pool = db.backend.get_pool()
        checkout, release = pool.get_connection, pool.return_connection

        def borrow():
            conn = checkout()
            checked_out.add(id(conn))
            return conn

        def give_back(conn):
            try:
                return release(conn)
            finally:
                checked_out.discard(id(conn))

        monkeypatch.setattr(pool, "get_connection", borrow)
        monkeypatch.setattr(pool, "return_connection", give_back)

    def adapter(request):
        if backend == "sqlite":
            assert not db.get_connection().in_transaction  # nosec B101
        else:
            assert not checked_out  # nosec B101
        original = request["messages"][0]["content"].split("Original text:\n")[1].split("\n\n")[0]
        observed.append((request["model"], original))
        return f"  Revised {original}  "

    monkeypatch.setattr(prompt_improver, "_call_openai_adapter", adapter)
    result = PromptImprover(db).improve_prompt(parent["id"], ["clarity"], "offline-model")
    child = db.get_prompt(result["id"])
    expected = tuple(f"Revised {value}" if value else value for value in (system, user))
    assert (result["system_prompt"], result["user_prompt"]) == (child["system_prompt"], child["user_prompt"]) == expected  # nosec B101
    assert child["signature_id"] == parent["signature_id"]  # nosec B101
    assert observed == [("offline-model", value) for value in (system, user) if value]  # nosec B101
    assert result["improvements"]["total_length_change"] == len("Revised ") * len(observed)  # nosec B101
    assert [row["id"] for row in versions(db, parent)] == [child["id"], parent["id"]]  # nosec B101
    assert (child["parent_version_id"], child["client_id"]) == (parent["id"], db.client_id)  # nosec B101
    assert (child["few_shot_examples"], child["modules_config"]) == (parent["few_shot_examples"], parent["modules_config"])  # nosec B101


@pytest.mark.parametrize("schema", [1, 2])
def test_stored_structured_improvement_persists_canonical_blocks(prompt_studio_dual_backend_db, monkeypatch, schema):
    _, db = prompt_studio_dual_backend_db
    definition = {
        "schema_version": schema, "format": "structured", "variables": [{"name": "topic"}],
        "blocks": [
            {"id": "task", "name": "Task", "role": "user", "order": 1, "content": "Describe {{topic}}.", "is_template": True},
            {"id": "off", "name": "Later", "role": "user", "order": 2, "content": "Future", "enabled": False},
        ],
    }
    if schema == 2:
        definition.update(definition_kind="single_text_recipe", assembly_config={
            "assembly_mode": "single_text", "target_role": "user", "render_format": "markdown", "block_separator": "\n",
        })
    else:
        definition["blocks"].append({"id": "example", "name": "Reply", "role": "assistant", "order": 3, "content": "Example"})
    parent = make_prompt(db, prompt_format="structured", prompt_schema_version=schema, prompt_definition=definition)
    monkeypatch.setattr(prompt_improver, "_call_openai_adapter", lambda req: "Outline {{topic}} precisely.")
    result = PromptImprover(db).improve_prompt(parent["id"])
    child = db.get_prompt(result["id"])
    expected = deepcopy(parent["prompt_definition"])
    expected["blocks"][0]["content"] = "Outline {{topic}} precisely."
    assert child["prompt_definition"] == expected  # nosec B101
    assert child["prompt_format"] == "structured" and child["prompt_schema_version"] == schema  # nosec B101
    assert child["user_prompt"] == result["user_prompt"] == parent["user_prompt"].replace("Describe {{topic}}.", "Outline {{topic}} precisely.")  # nosec B101
    assert (child["few_shot_examples"], child["modules_config"]) == (parent["few_shot_examples"], parent["modules_config"])  # nosec B101
    assert db.get_prompt(parent["id"]) == parent  # nosec B101


def test_failed_second_provider_call_leaves_no_version(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    parent = make_prompt(db, system_prompt="Instructions", user_prompt="Question")
    calls = []

    def adapter(request):
        calls.append(request)
        if len(calls) == 2:
            raise RuntimeError("offline provider stopped")
        return "Revised instructions"

    monkeypatch.setattr(prompt_improver, "_call_openai_adapter", adapter)
    with pytest.raises(DatabaseError, match="offline provider stopped"):
        PromptImprover(db).improve_prompt(parent["id"])
    assert [row["id"] for row in versions(db, parent)] == [parent["id"]]  # nosec B101


@pytest.mark.parametrize("pause_at", [1, 2])
def test_edit_during_provider_call_wins_without_adding_stale_child(prompt_studio_dual_backend_db, monkeypatch, pause_at):
    _, db = prompt_studio_dual_backend_db
    parent = make_prompt(db, system_prompt="Instructions", user_prompt="Original")
    editor = PromptStudioDatabase(str(db.db_path), db.client_id, backend=db.backend)
    entered, resume = Event(), Event()
    calls = []

    def adapter(request):
        calls.append(request)
        if len(calls) == pause_at:
            entered.set()
            assert resume.wait(10), "provider was never released"  # nosec B101
        return "Late result"

    def improve():
        try:
            return PromptImprover(db).improve_prompt(parent["id"])
        finally:
            db.close_connection()

    monkeypatch.setattr(prompt_improver, "_call_openai_adapter", adapter)
    if db.backend is None:
        editor.get_connection().execute("PRAGMA busy_timeout=100")
    try:
        with ThreadPoolExecutor(max_workers=1) as workers:
            pending = workers.submit(improve)
            try:
                assert entered.wait(10), "provider was never entered"  # nosec B101
                edited = editor.create_prompt_version(parent["id"], user_prompt="Edited", change_description="Manual edit")
            finally:
                resume.set()
            with pytest.raises(ConflictError):
                pending.result(timeout=10)
    finally:
        editor.close()
    assert [r["id"] for r in versions(db, parent)] == [edited["id"], parent["id"]]  # nosec B101


def test_structured_improvement_rejects_lost_template_variables(isolated_db, monkeypatch):
    definition = {"schema_version": 1, "variables": [{"name": "topic"}], "blocks": [
        {"id": "task", "name": "Task", "role": "user", "order": 1, "content": "Describe {{topic}}.", "is_template": True},
    ]}
    parent = make_prompt(isolated_db, prompt_format="structured", prompt_schema_version=1, prompt_definition=definition)
    monkeypatch.setattr(prompt_improver, "_call_openai_adapter", lambda _req: "Describe a fixed topic.")
    with pytest.raises(DatabaseError, match="template variables"):
        PromptImprover(isolated_db).improve_prompt(parent["id"])
    assert [r["id"] for r in versions(isolated_db, parent)] == [parent["id"]]  # nosec B101


def test_provider_refusal_reaches_caller_and_preserves_source(isolated_db, monkeypatch):
    from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal

    parent = make_prompt(isolated_db, user_prompt="Original")

    def refuse(_request):
        raise LLMPolicyRefusal("Fixture refusal")

    monkeypatch.setattr(prompt_improver, "_call_openai_adapter", refuse)
    with pytest.raises(LLMPolicyRefusal):
        PromptImprover(isolated_db).improve_prompt(parent["id"])
    assert [r["id"] for r in versions(isolated_db, parent)] == [parent["id"]]  # nosec B101


def test_blank_provider_reply_cannot_erase_stored_text(isolated_db, monkeypatch):
    parent = make_prompt(isolated_db, user_prompt="Original")
    monkeypatch.setattr(prompt_improver, "_call_openai_adapter", lambda _req: "  ")
    with pytest.raises(DatabaseError, match="empty"):
        PromptImprover(isolated_db).improve_prompt(parent["id"])
    assert [r["id"] for r in versions(isolated_db, parent)] == [parent["id"]]  # nosec B101
