"""Project statistics must come from one project-local snapshot on both backends."""

from unittest.mock import patch

import pytest

from tldw_Server_API.app.api.v1.endpoints.prompt_studio.prompt_studio_projects import get_project_stats
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase


@pytest.mark.integration
@pytest.mark.asyncio
async def test_project_stats_snapshot(prompt_studio_dual_backend_db: tuple[str, PromptStudioDatabase]) -> None:
    _, db = prompt_studio_dual_backend_db
    project = db.create_project("Populated")["id"]
    empty = db.create_project("Empty")["id"]
    prompt = db.create_prompt(project, "active", user_prompt="Hello {x}")["id"]
    db.delete_prompt(db.create_prompt(project, "old", user_prompt="Old")["id"])
    for name in ("active", "old"):
        signature = db.create_signature(project, name, input_schema=[{"name": "x"}], output_schema=[{"name": "y"}])
        if name == "old":
            db.delete_signature(signature["id"])
    db.create_evaluation(project_id=project, prompt_id=prompt)
    db.create_optimization(project_id=project, name="job", initial_prompt_id=prompt, optimizer_type="bootstrap")
    db.delete_test_case(db.create_test_case(project, "old", inputs={"x": 0}, is_golden=True)["id"])
    for i in range(64):
        case = db.create_test_case(project, f"case-{i}", inputs={"x": i}, is_golden=i % 4 == 0)
        for tokens, cost in [(None, None), (5, 0.25), (None, 0.5), (7, None)]:
            db.create_test_run(
                project_id=project,
                prompt_id=prompt,
                test_case_id=case["id"],
                model_name="local",
                inputs={"x": i},
                outputs={"y": i},
                tokens_used=tokens,
                cost_estimate=cost,
            )

    expected = {
        "prompt_count": 1,
        "signature_count": 1,
        "test_case_count": 64,
        "golden_test_count": 16,
        "evaluation_count": 1,
        "optimization_count": 1,
        "total_test_runs": 256,
        "total_tokens_used": 768,
        "total_cost": 48,
    }
    for project_id, counts in [(empty, dict.fromkeys(expected, 0)), (project, expected)]:
        with patch.object(db._impl, "_execute", wraps=db._impl._execute) as execute:
            response = await get_project_stats(project_id=project_id, _=True, db=db)
        assert response.success and response.data == counts
        execute.assert_called_once()
        sql = execute.call_args.args[0].lower()
        assert sql.count("prompt_studio_test_cases") == sql.count("prompt_studio_test_runs") == 1
