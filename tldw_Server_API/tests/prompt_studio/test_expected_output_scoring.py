"""Verify generated Prompt Studio expectations through real run persistence."""

import json
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.evaluation_manager import EvaluationManager
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_generator import (
    TestCaseGenerator as CaseGenerator,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_manager import (
    TestCaseManager as CaseManager,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_runner import TestRunner as Runner

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.mark.parametrize("signature_case", [False, True], ids=["classification", "signature"])
async def test_generated_expectations_drive_run_and_evaluation_scores(
    prompt_studio_dual_backend_db: tuple[str, PromptStudioDatabase],
    monkeypatch: pytest.MonkeyPatch,
    signature_case: bool,
) -> None:
    """Stored runs and summaries must reflect named fields, including arrays and booleans."""
    _, db = prompt_studio_dual_backend_db
    project = db.create_project(name="Generated grades")["id"]
    signature_id = None
    if signature_case:
        signature_id = db.create_signature(
            project,
            "Assignment",
            input_schema=[{"name": "text", "type": "string"}],
            output_schema=[{"name": "tasks", "type": "array"}, {"name": "accepted", "type": "boolean"}],
        )["id"]
    prompt = db.create_prompt(project, "Plan", user_prompt="Process {text}", signature_id=signature_id)
    generator = CaseGenerator(CaseManager(db))
    (case,) = generator.generate_from_description(
        project, "assign tasks" if signature_case else "classify sentiment", num_cases=1, signature_id=signature_id
    )
    expected = case["expected_outputs"]
    assert set(expected) == ({"tasks", "accepted"} if signature_case else {"sentiment", "confidence"})
    wrong = {**expected, "accepted": 0} if signature_case else {**expected, "sentiment": "other"}
    for output, score in [(dict(reversed(expected.items())), 1.0), (wrong, 0.5)]:
        record = db.create_evaluation(project_id=project, prompt_id=prompt["id"], test_case_ids=[case["id"]])
        manager = EvaluationManager(db)
        text = json.dumps(output)
        monkeypatch.setattr(manager, "_call_adapter_text", lambda text=text, **kwargs: text)
        report = await manager.run_evaluation_with_existing_record(
            evaluation_id=record["id"], prompt_id=prompt["id"], test_case_ids=[case["id"]]
        )
        assert report["results"][0]["score"] == score
        stored = db.get_evaluation(record["id"])
        assert stored["aggregate_metrics"]["average_score"] == score
        run = db.get_test_run(stored["test_run_ids"][0])
        assert run["scores"]["aggregate_score"] == score
        assert run["expected_outputs"] == expected
        assert run["outputs"]["response"] == text


@pytest.mark.parametrize(
    ("expected", "text", "score"),
    [
        ({"response": "Hello"}, "HELLO", 1.0),
        ({"response": "Hello there"}, "hello", 0.5),
        ({"response": "a b c"}, "b z", 1 / 3),
        ({"translation": "Bonjour"}, "Bonjour", 1.0),
        ({"translation": "null"}, "null", 1.0),
        ({"entities": ["a", "b"]}, '["a", "b"]', 1.0),
        ({"entities": ["a", "b"]}, '{"entities":["b","a"]}', 0.0),
        ({"result": {"a": 1, "b": False}}, '{"result":{"b":false,"a":1}}', 1.0),
        ({"summary": "a", "detail": None}, '{"summary":"a"}', 0.5),
        ({"response": "a", "rating": 1}, '{"response":"a","rating":false}', 0.5),
        ({"score": 3.0}, '{"score": 3}', 1.0),
        ({"score": 0.0, "nested": [2.0, {"n": 4.0}]}, '{"score": 0, "nested": [2, {"n": 4}]}', 1.0),
        ({"score": 1}, '{"score": true}', 0.0),
    ],
)
async def test_fields_and_legacy_overlap(
    isolated_db: PromptStudioDatabase,
    monkeypatch: pytest.MonkeyPatch,
    expected: dict[str, Any],
    text: str,
    score: float,
) -> None:
    """Match fields by name and preserve the legacy scalar grader."""
    result = await _run(isolated_db, monkeypatch, expected, text)
    assert result["scores"]["aggregate_score"] == pytest.approx(score)


@pytest.mark.parametrize("text", ["no object", "[]", "null", "{bad json}"])
async def test_unusable_multi_field_answer_explains_its_failure(
    isolated_db: PromptStudioDatabase, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    """Keep a malformed model output distinguishable from a low-scoring valid answer."""
    result = await _run(isolated_db, monkeypatch, {"x": 1, "y": 2}, text)
    assert not result["success"]
    assert result["actual"]["error_code"] == "invalid_structured_output"
    assert "JSON object" in result["actual"]["error"]
    assert isolated_db.get_test_run(result["id"])["outputs"] == result["actual"]


@pytest.mark.parametrize("expected", [{}, {" ": 1}])
async def test_missing_reference_fields_are_explained(
    isolated_db: PromptStudioDatabase, monkeypatch: pytest.MonkeyPatch, expected: dict[str, Any]
) -> None:
    """Report an ungradeable case separately from a measured mismatch."""
    result = await _run(isolated_db, monkeypatch, expected, "answer")
    assert not result["success"]
    assert result["actual"]["error_code"] == "unsupported_expected_output"
    assert result["scores"]["sample_error"] is True


async def _run(
    db: PromptStudioDatabase, monkeypatch: pytest.MonkeyPatch, expected: dict[str, Any], text: str
) -> dict[str, Any]:
    """Run a stored case against a deterministic chat completion."""
    project = db.create_project(name="Scoring")["id"]
    prompt = db.create_prompt(project, "Demo", user_prompt="Translate {text}")
    case = db.create_test_case(project, "Case", inputs={"text": "Hello"}, expected_outputs=expected)
    runner = Runner(db)
    monkeypatch.setattr(runner, "_call_adapter", lambda **kwargs: {"choices": [{"message": {"content": text}}]})
    return await runner.run_single_test(prompt_id=prompt["id"], test_case_id=case["id"], model_config={})
