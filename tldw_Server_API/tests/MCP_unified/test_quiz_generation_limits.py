"""Exercise model output limits through the registered MCP generation tool."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.quizzes_module import QuizzesModule


def question(text):
    return {"question_type": "true_false", "question_text": text, "correct_answer": True}


@pytest.fixture
def generation(tmp_path, monkeypatch):
    context = SimpleNamespace(client_id="101", db_paths={"chacha": str(tmp_path / "quiz.db"), "media": "source"})
    module = QuizzesModule(ModuleConfig(name="quizzes", description="Quiz tests"))
    provider = AsyncMock()
    monkeypatch.setattr(module, "_get_media_content", lambda *_: "Some source material.")
    monkeypatch.setattr(module, "_call_llm", provider)
    db = CharactersRAGDB(context.db_paths["chacha"], client_id=context.client_id)
    try:
        yield module, provider, context, db
    finally:
        db.close_all_connections()


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", [2, 5])
async def test_generation_validates_in_order_until_enough_questions_are_usable(generation, monkeypatch, requested):
    module, provider, context, db = generation
    payload = [None, question("First?"), {}, question("Second?"), question("Third?")]
    provider.return_value = "```json\n" + json.dumps(payload) + "\n```"
    validated = []
    validate = module._validate_question_payload

    def observe(item, **kwargs):
        validated.append(item)
        return validate(item, **kwargs)

    monkeypatch.setattr(module, "_validate_question_payload", observe)
    result = await module.execute_tool("quizzes.generate", {"media_id": 1, "num_questions": requested}, context)
    expected = ["First?", "Second?", "Third?"][:requested]
    assert result["questions_created"] == len(expected)
    assert [q["question_text"] for q in db.list_questions(result["quiz_id"])["items"]] == expected
    assert [q["question_text"] for q in validated if isinstance(q, dict) and "question_text" in q] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [[], [None, {}], {"questions": [question("Nested?")]}])
async def test_generation_rejects_unusable_or_nonarray_output_before_creating_a_quiz(generation, payload):
    module, provider, context, db = generation
    provider.return_value = json.dumps(payload)
    with pytest.raises(ValueError, match="no valid questions|JSON array"):
        await module.execute_tool("quizzes.generate", {"media_id": 1, "num_questions": 2}, context)
    assert db.list_quizzes()["count"] == 0


@pytest.mark.asyncio
async def test_generation_accepts_an_array_after_a_plain_text_placeholder(generation):
    module, provider, context, _db = generation
    provider.return_value = "Answer for {topic}:\n" + json.dumps([question("Ready?")])
    result = await module.execute_tool("quizzes.generate", {"media_id": 1, "num_questions": 1}, context)
    assert result["questions_created"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("quota", [True, 0, 51])
async def test_generation_rejects_invalid_quotas_before_calling_the_provider(generation, quota):
    module, provider, context, _db = generation
    with pytest.raises(ValueError, match="num_questions must be"):
        await module.execute_tool("quizzes.generate", {"media_id": 1, "num_questions": quota}, context)
    provider.assert_not_awaited()
