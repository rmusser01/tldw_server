"""Published PromptGenerator contracts for provider requests and assembled character budgets."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Prompt_Management.prompt_studio import PromptGenerator
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.prompt_generator import (
    GenerationStrategy,
    PromptTemplate,
    PromptType,
)


@pytest.fixture
def studio(isolated_db, monkeypatch):
    """Use real prompt persistence and capture requests at the external provider boundary."""
    requests = []

    def capture(**request):
        requests.append(request)
        text = "SYSTEM_PROMPT:\nAssist.\nUSER_PROMPT:\nSummarize {input}.\nINSTRUCTIONS:\nUse bullets."
        return {"choices": [{"message": {"role": "assistant", "content": text}}]}

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Prompt_Management.prompt_studio.gateway_call.perform_chat_api_call", capture
    )
    project = isolated_db.create_project("Generator")
    return PromptGenerator(isolated_db, enable_chain_of_thought=True), project["id"], requests


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "system", "user"),
    [
        ("json", "structured JSON responses", "Respond with valid JSON only."),
        ("xml", "XML tags", "<input>{input}</input>"),
        ("cot", "thinks step-by-step", "Let's think step by step:"),
    ],
)
def test_provider_receives_selected_template(studio, name, system, user):
    generator, project, requests = studio
    if name == "cot":
        result = generator.generate_chain_of_thought(project, "Summarize")
    else:
        result = generator.generate_prompt(project, "Summarize", template_name=name)
    assert len(requests) == 1
    content = requests[0]["messages"][0]["content"]
    assert "Task: Summarize" in content
    assert system in content and user in content
    assert result["template_used"] == name
    assert generator.db.get_prompt(result["id"])["user_prompt"] == "Summarize {input}."


@pytest.mark.integration
def test_react_tools_are_scoped_to_one_request(studio):
    generator, project, requests = studio
    generator.generate_react_prompt(project, "Summarize", tools=["lookup_record", "read_record"])
    generator.generate_prompt(project, "Translate")
    react, default = (request["messages"][0]["content"] for request in requests)
    assert "ReAct" in react and "Question: {input}" in react
    assert "lookup_record" in react and "read_record" in react
    assert "lookup_record" not in default and "read_record" not in default
    assert "ReAct" not in default


@pytest.mark.integration
def test_custom_default_is_honored_and_non_react_tools_are_rejected(studio):
    generator, project, requests = studio
    generator.register_template(
        PromptTemplate(
            name="default",
            type=PromptType.CUSTOM,
            system_template="Speak French.",
            user_template="Translate {input}",
            variables=["input"],
        )
    )
    with pytest.raises(ValueError, match="ReAct"):
        generator.generate_prompt(project, "Translate", tools=["lookup"])
    assert requests == []
    generator.generate_prompt(project, "Translate")
    assert "Speak French." in requests[0]["messages"][0]["content"]
    assert "Translate {input}" in requests[0]["messages"][0]["content"]


@pytest.mark.integration
def test_disabled_cot_template_stays_out_of_provider_request(studio):
    generator, project, requests = studio
    generator.enable_chain_of_thought = False
    with pytest.raises(ValueError, match="disabled"):
        generator.generate_chain_of_thought(project, "Summarize")
    assert requests == []


@pytest.mark.integration
@pytest.mark.parametrize("name", ["unknown", "nonexistent", ""])
def test_invalid_template_never_reaches_provider_or_database(studio, name):
    generator, project, requests = studio
    with pytest.raises(ValueError, match="emplate"):
        generator.generate_prompt(project, "Summarize", template_name=name)
    assert requests == []
    assert generator.db.list_prompts(project)["pagination"]["total"] == 0
    with pytest.raises(ValueError, match="emplate"):
        generator.generate(task_description="Summarize", template_name=name)


@pytest.mark.unit
@pytest.mark.parametrize("budget", [-1, 0, True, 1.5, 8, 30, 31])
def test_rejects_invalid_budget_or_no_room_for_task(budget):
    with pytest.raises(ValueError, match="max_length"):
        PromptGenerator().generate(task_description="Summarize", max_length=budget)


@pytest.mark.unit
@given(available=st.integers(min_value=1, max_value=120))
def test_plain_task_truncation_uses_only_remaining_characters(available):
    system = "You are a helpful AI assistant."
    task = "Résumer 📝 " * 10
    budget = len(system) + available
    prompt = PromptGenerator().generate(task_description=task, max_length=budget)
    assert prompt["system"] == system
    assert prompt["user"].startswith("R")
    assert len(prompt["user"]) == min(available, len(task))


@pytest.mark.unit
def test_complete_schema_and_constraints_must_fit():
    generator = PromptGenerator()
    options = {"task_description": "Extract", "constraints": ["Keep names"], "output_schema": {"type": "object"}}
    expected = {
        "system": "You are a helpful AI assistant.",
        "user": 'Extract\n\nConstraints:\n- Keep names\n\nProvide your response in JSON format matching this schema: {"type": "object"}',
    }
    budget = len(expected["system"]) + len(expected["user"])
    assert generator.generate(**options) == expected
    assert generator.generate(**options, max_length=budget) == expected
    with pytest.raises(ValueError, match="max_length"):
        generator.generate(**options, max_length=budget - 1)


@pytest.mark.unit
@pytest.mark.parametrize(
    "options",
    [
        {"strategy": GenerationStrategy.CONCISE},
        {"type": PromptType.CHAIN_OF_THOUGHT, "few_shot_examples": [{"input": "x", "output": "y"}]},
    ],
)
def test_composed_instructions_never_drop_constraints(options):
    task = "Extract " * 20
    prompt = PromptGenerator().generate(**options, task_description=task, constraints=["Keep names"], max_length=500)
    assert "Keep names" in prompt["user"]
    with pytest.raises(ValueError, match="max_length"):
        PromptGenerator().generate(**options, task_description=task, constraints=["Keep names"], max_length=40)


@pytest.mark.unit
def test_explicit_cap_does_not_cut_concise_instruction_before_final_length_check():
    task = "Read this. " * 10
    options = {"task_description": task, "strategy": GenerationStrategy.CONCISE}
    generator = PromptGenerator()
    assert len(generator.generate(**options)["user"]) == 100
    assert generator.generate(**options, max_length=200)["user"] == task + "\n\nBe concise and to the point."
    with pytest.raises(ValueError, match="max_length"):
        generator.generate(**options, max_length=135)


@pytest.mark.unit
def test_empty_schema_still_requires_json_and_counts_towards_budget():
    generator = PromptGenerator()
    options = {"task_description": "Extract", "output_schema": {}}
    prompt = generator.generate(**options)
    assert prompt["user"].endswith("Provide your response in JSON format matching this schema: {}")
    budget = len(prompt["system"]) + len(prompt["user"])
    assert generator.generate(**options, max_length=budget) == prompt
    with pytest.raises(ValueError, match="max_length"):
        generator.generate(**options, max_length=budget - 1)
