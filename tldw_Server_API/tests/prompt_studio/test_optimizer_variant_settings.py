"""Sibling optimizations must keep their source's execution settings and identity."""

import pytest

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


async def test_repeated_variants_remain_siblings(prompt_studio_dual_backend_db, strategy):
    _, db = prompt_studio_dual_backend_db
    project = db.create_project("Variants")["id"]
    signature = db.create_signature(
        project, "contract", input_schema=[{"name": "x"}], output_schema=[{"name": "answer"}]
    )
    base = db.create_prompt(
        project,
        "Source",
        signature_id=signature["id"],
        version_number=4,
        user_prompt="{{x}}",
        system_prompt="Original",
        few_shot_examples=[{"inputs": {"x": "q"}, "outputs": {"answer": "a"}}],
        modules_config={"chain_of_thought": {"enabled": True}},
    )
    versions = []
    for batch in range(2):
        for position in range(3):
            instruction = f"answer-{batch}-{position}"
            row = db.get_prompt(await generate(db, base, strategy, instruction))
            assert row["parent_version_id"] == base["id"]
            assert row["family_uuid"] == base["family_uuid"]
            assert instruction in row["user_prompt" if strategy == "bootstrap" else "system_prompt"]
            assert "{{x}}" in row["user_prompt"]
            for field in ("few_shot_examples", "modules_config", "signature_id", "prompt_format"):
                assert row[field] == base[field]
            versions.append(row["version_number"])
    assert versions == list(range(5, 11))
    assert db.get_prompt(base["id"]) == base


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
    assert db.list_prompts(project) == before
