"""Historical demonstrations remain excluded through renames and removal of visible examples."""

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_optimization as api
from tldw_Server_API.app.api.v1.schemas.prompt_studio_optimization import OptimizationCreate
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.bootstrap_holdout import freeze_bootstrap


@pytest.mark.asyncio
@pytest.mark.parametrize("hard_delete", [False, True])
async def test_renamed_descendant_excludes_prior_tasks_without_copying_examples(
    prompt_studio_dual_backend_db, hard_delete
):
    _, db = prompt_studio_dual_backend_db
    project = db.create_project(name="History", user_id="7")["id"]
    original = db.create_prompt(project, "Owner", user_prompt="Who owns {{q}}?")
    cases = [
        db.create_test_case(project, str(i), inputs={"q": str(i)}, expected_outputs={"response": "Sam"})
        for i in range(6)
    ]
    snap = freeze_bootstrap(prompt=original, signature=None, cases=cases, actor="7", config={}, program_enabled=False)
    digest = snap["task_digests"][str(cases[0]["id"])]
    demo = {
        "source_case_id": cases[0]["id"],
        "source_task_digest": digest,
        "inputs": {"q": "0"},
        "outputs": {"response": "private"},
    }
    enhanced = db.create_prompt_version(original["id"], change_description="Examples", few_shot_examples=[demo])
    clean = db.create_prompt_version(
        enhanced["id"], name="Renamed", change_description="No examples", few_shot_examples=[]
    )
    alias = db.create_test_case(project, "alias", inputs={"q": "0"}, expected_outputs={"response": "Sam"})

    async def preview(source):
        data = OptimizationCreate(
            project_id=project,
            initial_prompt_id=source["id"],
            test_case_ids=[alias["id"], *[case["id"] for case in cases]],
            optimization_config={
                "optimizer_type": "bootstrap",
                "target_metric": "aggregate_score",
                "model_config": {"provider": "ollama", "model": "test"},
            },
        )
        return (
            await api.preview_bootstrap(
                optimization_data=data, db=db, user_context={"user_id": "7", "is_admin": True}, _=True
            )
        ).data

    assert not (await preview(original))["exclusions"]
    result = await preview(clean)
    assert {r["case_id"] for r in result["exclusions"] if r["reason"] == "prior_demonstration"} == {
        cases[0]["id"],
        alias["id"],
    }
    assert "private" not in str(result)
    grandchild = db.create_prompt_version(clean["id"], change_description="Edit again")
    db.delete_prompt(enhanced["id"], hard_delete=hard_delete)
    with pytest.raises(HTTPException) as detached:
        await preview(grandchild)
    assert detached.value.detail["code"] == "incomplete_training_provenance"
    with pytest.raises(HTTPException) as exc:
        await preview(clean)
    assert exc.value.status_code == 422
    assert exc.value.detail["code"] == "incomplete_training_provenance"


def test_legacy_compact_root_uuid_matches_backfilled_family(prompt_studio_dual_backend_db):
    """Migrated roots can use compact hex while their family is hyphenated."""
    _, db = prompt_studio_dual_backend_db
    project = db.create_project(name="Migrated", user_id="7")["id"]
    source = db.create_prompt(project, "Compact root", user_prompt="Review {{q}}")
    child = db.create_prompt_version(source["id"], change_description="Keep history")
    with db.transaction() as conn:
        db._cursor_exec(
            conn,
            "UPDATE prompt_studio_prompts SET uuid = ? WHERE id = ?",
            (source["uuid"].replace("-", ""), source["id"]),
        )
    assert db.inherited_training(db.get_prompt(source["id"])) == []
    assert db.inherited_training(child) == []


def test_manual_examples_with_null_source_are_not_training_history(prompt_studio_dual_backend_db):
    """The public API includes a null source on ordinary hand-written examples."""
    from tldw_Server_API.app.api.v1.schemas.prompt_studio_project import FewShotExample

    _, db = prompt_studio_dual_backend_db
    project = db.create_project(name="Manual", user_id="7")["id"]
    manual = FewShotExample(inputs={"q": "manual"}, outputs={"response": "Sam"}).model_dump()
    assert manual["source_case_id"] is None
    parent = db.create_prompt(project, "Owner", user_prompt="Who owns {{q}}?", few_shot_examples=[manual])
    child = db.create_prompt_version(parent["id"], change_description="Remove examples", few_shot_examples=[])
    assert db.inherited_training(child) == []
    cases = [
        db.create_test_case(project, str(i), inputs={"q": str(i)}, expected_outputs={"response": "Sam"})
        for i in range(4)
    ]
    frozen = freeze_bootstrap(prompt=parent, signature=None, cases=cases, actor="7", config={}, program_enabled=False)
    assert frozen["preview"]["ready"]
    assert frozen["prompt"]["few_shot_examples"] == [manual]
