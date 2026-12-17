"""Verify a real Studio save, freeze and reload against the same case and role identities."""

import json
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Prompt_Management.prompt_studio.ablation import freeze_ablation, verify_request
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.ablation_scores import VARIANTS, ablation_report


def test_frozen_experiment_survives_storage_and_later_case_edits(prompt_studio_dual_backend_db):
    """Saving an edit cannot change the model messages or approval subject of a frozen comparison."""
    _, db = prompt_studio_dual_backend_db
    project = db.create_project(name="Freeze", user_id="7")["id"]
    original = db.create_prompt(project, "Owner", user_prompt="Review {{q}}")
    rewrite = db.create_prompt_version(original["id"], user_prompt="Who owns {{q}}?", change_description="Clarify")
    ids = []
    for i in range(6):
        inputs = {"q": str(i), "internal": "unused"}
        row = db.create_reviewed_case(
            project,
            {"name": str(i), "inputs": inputs, "expected_outputs": {"response": "Sam"}},
            {
                "grading_mode": "exact_response",
                "source_prompt_id": original["id"],
                "capture_uuid": str(uuid4()),
                "observed_output": "John",
                "run_inputs": inputs,
                "provider": "local",
                "model": "test",
            },
            creator="7",
            limit=10,
        )
        ids.append(row["id"])

    def freeze():
        return freeze_ablation(
            original=db.get_prompt(original["id"]),
            rewrite=db.get_prompt(rewrite["id"]),
            signatures={},
            cases=db.get_test_cases_by_ids(ids),
            actor="7",
            program_enabled=False,
            config={"model_config": {"provider": "ollama", "model": "test"}},
        )

    snapshot = json.loads(json.dumps(freeze(), ensure_ascii=False, allow_nan=False))
    preview = snapshot["preview"]
    assert preview["ready"] and preview["evaluation_count"] == 8
    example_id = preview["example_ids"][0]
    db.update_test_case(example_id, {"expected_outputs": {"response": "Edited"}})
    assert freeze()["preview"]["examples_digest"] != preview["examples_digest"]
    assert snapshot["demonstrations"][0]["outputs"] == {"response": "Sam"}
    assert db.get_reviewed_case_detail(example_id)["review_capture"]["observed_output"] == "John"
    variant_ids = {
        "original": original["id"],
        "rewrite": rewrite["id"],
        "original_examples": None,
        "rewrite_examples": None,
    }
    report = ablation_report(snapshot, {}, variant_ids, reason="pending")
    assert report["recommended_prompt_id"] == original["id"]
    assert report["complete_count"] == 0 and len(report["rows"]) == 2
    for row in report["rows"]:
        for role in VARIANTS:
            source = snapshot["sources"][role.removesuffix("_examples")]
            if role.endswith("_examples"):
                source = {**source, "few_shot_examples": snapshot["demonstrations"]}
            request = verify_request(snapshot, row["case_id"], role, source, None)
            text = json.dumps(request["assembled_messages"])
            assert "unused" not in text and "Edited" not in text
            assert ("Sam" in text) == role.endswith("_examples")
        with pytest.raises(ValueError, match="request_changed"):
            verify_request(snapshot, row["case_id"], "original", snapshot["sources"]["rewrite"], None)
