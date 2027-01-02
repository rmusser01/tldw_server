"""Sibling optimizations must keep their source's execution settings and identity."""

from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.api.v1.schemas.prompt_studio_project import PromptResponse
from tldw_Server_API.app.core.DB_Management.Prompts_DB import InputError
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.mcts_optimizer import MCTSOptimizer
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.optimization_engine import (
    BootstrapOptimizer,
    MIPROOptimizer,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.optimization_strategies import (
    GeneticOptimizer,
    IterativeRefinementOptimizer,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.prompt_executor import PromptExecutor

pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.parametrize("strategy", ["iterative", "genetic", "mipro", "bootstrap", "mcts"]),
]


async def generate(db, base, strategy: str, instruction: str) -> int:
    parent = base["id"]
    if strategy == "iterative":
        return await IterativeRefinementOptimizer(db, None)._create_refined_prompt(parent, instruction)
    if strategy == "genetic":
        return await GeneticOptimizer(db, None)._individual_to_prompt(
            {"system_prompt": instruction, "user_prompt": base["user_prompt"]}, parent
        )
    if strategy == "mipro":
        return await MIPROOptimizer(db, None)._create_prompt_variant(parent, instruction)
    if strategy == "bootstrap":
        return await BootstrapOptimizer(db, None)._create_prompt_with_examples(
            parent, [{"inputs": {"x": "quiz"}, "actual_output": {"response": instruction}}]
        )
    return MCTSOptimizer(db, None)._create_ephemeral_prompt_version(
        base_prompt=base, system_text=instruction, user_text=base["user_prompt"]
    )


async def run_optimize(db, prompt_id: int, strategy: str, test_runner) -> dict:
    model_config = {"provider": "openai", "model": "gpt-4o-mini"}
    if strategy == "iterative":
        return await IterativeRefinementOptimizer(db, test_runner).optimize(prompt_id, [1], model_config, max_iterations=1)
    if strategy == "genetic":
        return await GeneticOptimizer(db, test_runner).optimize(prompt_id, [1], model_config, population_size=2, generations=1)
    if strategy == "mipro":
        return await MIPROOptimizer(db, test_runner).optimize(prompt_id, [1], model_config, max_iterations=1)
    if strategy == "bootstrap":
        return await BootstrapOptimizer(db, test_runner).optimize(prompt_id, [1], model_config, num_examples=1)
    return await MCTSOptimizer(db, test_runner).optimize(
        initial_prompt_id=prompt_id, test_case_ids=[1], model_config=model_config, max_iterations=1
    )


async def test_repeated_variants_remain_siblings(prompt_studio_dual_backend_db, strategy):
    _, db = prompt_studio_dual_backend_db
    project = db.create_project("Variants")["id"]
    signature = db.create_signature(
        project, "contract", input_schema=[{"name": "x"}], output_schema=[{"name": "answer"}]
    )
    examples = [{"source_case_id": 1, "inputs": {"x": "q"}, "outputs": {"answer": "a"}}]
    modules = [{"type": "chain_of_thought", "enabled": True}]
    base = db.create_prompt(
        project,
        "A" * 250,
        signature_id=signature["id"],
        version_number=4,
        user_prompt="{{x}}",
        system_prompt="Original",
        few_shot_examples=examples,
        modules_config=modules,
    )
    versions = []
    first_child = None
    for batch in range(2):
        for position in range(3):
            instruction = f"answer-{batch}-{position}"
            row = db.get_prompt(await generate(db, base, strategy, instruction))
            if first_child is None:
                first_child = row
            assert row["parent_version_id"] == base["id"]
            assert row["family_uuid"] == base["family_uuid"]
            assert len(row["name"]) <= 255
            assert PromptResponse(**row).name == row["name"]
            assert instruction in row["user_prompt" if strategy == "bootstrap" else "system_prompt"]
            assert "{{x}}" in row["user_prompt"]
            for field in ("few_shot_examples", "modules_config", "signature_id", "prompt_format"):
                assert row[field] == base[field]
            built = PromptExecutor._build_prompt_request(row, signature, {"x": "quiz"})
            rendered = " ".join(str(m.get("content", "")) for m in built["assembled_messages"])
            assert "quiz" in rendered and "q" in rendered and "a" in rendered
            versions.append(row["version_number"])
    assert versions == list(range(5, 11))
    assert db.get_prompt(base["id"]) == base

    # Multi-step derivation from an existing variant keeps one idempotent bounded name stream.
    step2 = db.get_prompt(await generate(db, first_child, strategy, "step-2-instruction"))
    assert step2["parent_version_id"] == first_child["id"]
    assert step2["name"] == first_child["name"]
    assert step2["version_number"] == 11
    assert len(step2["name"]) <= 255


async def test_structured_variant_cannot_silently_become_legacy(prompt_studio_dual_backend_db, strategy):
    _, db = prompt_studio_dual_backend_db
    project = db.create_project("Structured")["id"]
    definition = {
        "schema_version": 1,
        "variables": [],
        "blocks": [
            {
                "id": "b1",
                "name": "system",
                "kind": "instructions",
                "role": "system",
                "content": "Be brief",
                "enabled": True,
                "order": 0,
            }
        ],
    }
    base = db.create_prompt(
        project, "Source", prompt_format="structured", prompt_schema_version=1, prompt_definition=definition
    )
    before = db.list_prompts(project)
    with pytest.raises(InputError, match="structured"):
        await generate(db, base, strategy, "Explain the answer")

    test_runner = AsyncMock()
    with pytest.raises(InputError, match="structured"):
        await run_optimize(db, base["id"], strategy, test_runner)
    test_runner.run_single_test.assert_not_awaited()
    assert db.list_prompts(project) == before
