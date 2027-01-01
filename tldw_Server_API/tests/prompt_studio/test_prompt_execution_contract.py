"""Execution behavior across authored versions, template generation and provider dispatch."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_prompts as endpoint
from tldw_Server_API.app.api.v1.schemas.prompt_studio_base import SecurityConfig
from tldw_Server_API.app.api.v1.schemas.prompt_studio_project import PromptUpdate
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import prompt_executor, prompt_generator
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.prompt_executor import PromptExecutor
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.prompt_generator import PromptGenerator
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_runner import TestRunner as StudioRunner

OWNER = {"user_id": "1", "is_admin": False}
EXECUTE = "/api/v1/prompt-studio/prompts/execute"


@pytest.fixture
def execution(isolated_db, monkeypatch):
    """Keep the real owner gate, database lookup and executor around a mock provider."""
    project = isolated_db.create_project("Execute", user_id="1")
    prompt = isolated_db.create_prompt(project["id"], "Run", system_prompt="SYS", user_prompt="{{name}}")
    app = FastAPI()
    app.include_router(endpoint.router)

    async def request_connection():
        try:
            yield isolated_db
        finally:
            isolated_db.close_connection()

    app.dependency_overrides[endpoint.get_prompt_studio_db] = request_connection
    app.dependency_overrides[endpoint.get_prompt_studio_user] = lambda: OWNER
    call = AsyncMock(return_value={"content": "", "tokens": 7})
    monkeypatch.setattr(PromptExecutor, "_call_llm", call)
    with TestClient(app) as client:
        yield (
            client,
            {"prompt_id": prompt["id"], "provider": "ollama", "model": "local", "inputs": {"name": "ABC"}},
            call,
        )


def test_missing_prompt_stops_before_provider(execution):
    client, payload, call = execution
    response = client.post(EXECUTE, json={**payload, "prompt_id": payload["prompt_id"] + 1})
    assert response.status_code == 404
    assert response.json() == {"detail": f"Prompt {payload['prompt_id'] + 1} not found"}
    call.assert_not_awaited()


def test_provider_failure_is_sanitized_and_dispatched_once(execution):
    client, payload, call = execution
    call.side_effect = RuntimeError("internal provider details")
    response = client.post(EXECUTE, json=payload)
    assert response.status_code == 502
    assert response.json() == {"detail": "Upstream provider request failed."}
    call.assert_awaited_once()


def test_successful_empty_output_keeps_usage_and_elapsed_seconds(execution, monkeypatch):
    client, payload, call = execution
    monkeypatch.setattr(prompt_executor, "time", SimpleNamespace(time=Mock(side_effect=[1.0, 1.25])))
    response = client.post(EXECUTE, json=payload)
    assert response.status_code == 200
    assert response.json() == {"output": "", "tokens_used": 7, "execution_time": 0.25}
    call.assert_awaited_once()


def test_combined_system_and_user_overflow_returns_client_error(execution, monkeypatch):
    client, payload, call = execution
    monkeypatch.setattr(PromptExecutor, "MAX_TOTAL_PROMPT_LENGTH", 5)
    response = client.post(EXECUTE, json=payload)
    assert response.status_code == 400
    assert response.json()["detail"]["error_code"] == "prompt_length_limit"
    call.assert_not_awaited()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("entry", ["execute", "generate", "generate_from_template"])
def test_legacy_rendering_uses_only_complete_original_names(monkeypatch, reverse, entry):
    source = "{id}|{{ id }}|$id|<id>|$id_long|{other}"
    value = "{other} {{missing}} $id_long"
    pairs = [("id", value), ("id_long", "long"), ("other", "last")]
    variables = dict(reversed(pairs) if reverse else pairs)
    expected = "|".join([value] * 4 + ["long", "last"])
    if entry == "execute":
        request = PromptExecutor._build_prompt_request({"user_prompt": source}, None, variables)
        assert request["prompt"] == expected
    else:
        monkeypatch.setitem(prompt_generator.GENERATION_TEMPLATES, "test", {"system": "$id", "user": source})
        db = Mock(client_id="studio")
        db.create_prompt.return_value = {"id": 1}
        generator = PromptGenerator(db)
        if entry == "generate":
            assert generator.generate(template_name="test", variables=variables) == {"system": value, "user": expected}
        else:
            generator.generate_from_template(1, "test", variables)
            assert db.create_prompt.call_args.kwargs["user_prompt"] == expected
            assert db.create_prompt.call_args.kwargs["system_prompt"] == value


@settings(max_examples=40)
@given(value=st.text(max_size=24), suffix=st.text(alphabet="abc_012", min_size=1, max_size=8))
def test_inserted_values_always_stay_literal(value, suffix):
    name = "id" + suffix
    text = value + " {unbound} $id"
    prompt = "$id $" + name + " <id> {{id}}"
    expected = f"{text} end {text} {text}"
    generator = PromptGenerator()
    for variables in ({"id": text, name: "end"}, {name: "end", "id": text}):
        result = generator.generate(task_description=prompt, variables=variables)
        assert result["user"] == expected


def test_builtin_xml_generator_preserves_tags_and_literal_values():
    result = PromptGenerator().generate(template_name="xml", variables={"task": "{input}", "input": "answer"})
    assert result["user"].startswith("<task>{input}</task>\n<input>answer</input>")


def test_composed_generator_keeps_the_rendered_task_and_literal_examples():
    result = PromptGenerator().generate(
        type=prompt_generator.PromptType.CHAIN_OF_THOUGHT,
        task_description="Question {value}",
        variables={"value": "{literal}"},
        few_shot_examples=[{"input": "{value}", "output": "answer"}],
    )
    assert "Question {literal}" in result["user"]
    assert "Input: {value}" in result["user"]


def _structured():
    return {
        "prompt_format": "structured",
        "prompt_schema_version": 1,
        "prompt_definition": {
            "schema_version": 1,
            "format": "structured",
            "variables": [{"name": "name", "required": True}],
            "blocks": [
                {
                    "id": "rules",
                    "name": "Rules",
                    "role": "system",
                    "order": 1,
                    "content": "{{name}}{{name}}",
                    "is_template": True,
                },
                {"id": "ask", "name": "Question", "role": "user", "order": 2, "content": "Q"},
            ],
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("margin", [1, 0, -1, -12])
async def test_executor_counts_expanded_blocks_system_and_signature(monkeypatch, structured, margin):
    prompt = _structured() if structured else {"system_prompt": "AA", "user_prompt": "{name}{name}"}
    db = Mock(client_id="studio")
    db.get_prompt.return_value = {**prompt, "signature_id": 12}
    db.get_signature.return_value = {"instruction": "Return"}
    expected = [
        {"role": "system", "content": "abcdefabcdef" if structured else "AA"},
        {"role": "user", "content": "Return\n\n" + ("Q" if structured else "abcdefabcdef")},
    ]
    limit = sum(len(m["content"]) for m in expected) + margin
    monkeypatch.setattr(PromptExecutor, "MAX_TOTAL_PROMPT_LENGTH", limit)
    executor = PromptExecutor(db)
    call = AsyncMock(return_value={"content": "answer", "tokens": 1})
    monkeypatch.setattr(executor, "_call_llm", call)
    result = await executor.execute_prompt(1, {"name": "abcdef"}, {"model": "local", "provider": "ollama"})
    if margin < 0:
        call.assert_not_awaited()
        assert result["error_code"] == "prompt_length_limit"
    else:
        call.assert_awaited_once()
        assert result["metadata"]["assembled_messages"] == expected
        if structured:
            assert call.call_args.kwargs["messages"] == expected
        else:
            assert call.call_args.kwargs["system_prompt"] == "AA"
            assert call.call_args.kwargs["prompt"] == expected[1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [True, False])
async def test_test_run_rejects_oversized_real_inputs_and_examples(isolated_db, monkeypatch, structured):
    project = isolated_db.create_project("Limits", user_id="1")
    fields = _structured() if structured else {"user_prompt": "{name}"}
    prompt = isolated_db.create_prompt(
        project["id"],
        "Run",
        **fields,
        few_shot_examples=[{"source_case_id": 1, "inputs": {"x": "X" * 65}, "outputs": {"y": "Y"}}],
    )
    case = isolated_db.create_test_case(
        project_id=project["id"], name="Case", inputs={"name": "A" * 40}, expected_outputs={}
    )
    adapter = Mock(return_value="should not be sent")
    monkeypatch.setattr(StudioRunner, "_call_adapter", adapter)
    monkeypatch.setattr(PromptExecutor, "MAX_TOTAL_PROMPT_LENGTH", 100)
    result = await StudioRunner(isolated_db).run_test_case(
        prompt["id"],
        case["id"],
        provider="ollama",
        model="local",
        persist_run=False,
    )
    adapter.assert_not_called()
    assert result["actual"]["error_code"] == "prompt_length_limit"


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", ["few_shot_examples", "modules_config"])
async def test_update_measures_stored_extras_until_explicitly_cleared(
    prompt_studio_dual_backend_db, monkeypatch, extra
):
    _, db = prompt_studio_dual_backend_db
    project = db.create_project("Versions", user_id="1")
    entries = (
        [{"inputs": {"x": "A" * 48}, "outputs": {"y": "B"}}]
        if extra == "few_shot_examples"
        else [{"type": "format", "config": {"text": "B" * 75}}]
    )
    prompt = db.create_prompt(project["id"], "Original", user_prompt="Q", **{extra: entries})
    monkeypatch.setattr(PromptExecutor, "MAX_TOTAL_PROMPT_LENGTH", 120)
    args = {"db": db, "user_context": OWNER, "security_config": SecurityConfig()}
    patch = {"change_description": "Longer question", "user_prompt": "Q" * 70}
    before = db.list_prompts(project["id"])
    with pytest.raises(HTTPException) as failure:
        await endpoint.update_prompt(prompt["id"], PromptUpdate(**patch), **args)
    assert failure.value.status_code == 400
    assert "maximum total length" in failure.value.detail
    assert db.list_prompts(project["id"]) == before
    result = await endpoint.update_prompt(prompt["id"], PromptUpdate(**patch, **{extra: []}), **args)
    saved = db.get_prompt(result.data.id)
    assert saved["version_number"] == 2
    assert saved["user_prompt"] == "Q" * 70
    assert not saved[extra]
