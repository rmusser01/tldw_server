"""Exercise shipped benchmark files at the installed Click entry point with local data and provider responses."""

import asyncio
import json
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from tldw_Server_API.app.core.AuthNZ.initialize import ensure_authnz_schema_ready_once
from tldw_Server_API.app.core.Evaluations import benchmark_registry, wordbench_runner
from tldw_Server_API.cli.evals_cli import main

CONFIGS = Path(benchmark_registry.__file__).with_name("configs")


@pytest.fixture
def cli(monkeypatch):
    """Run the real CLI preflight on the Evaluations suite's isolated SQLite database."""
    asyncio.run(ensure_authnz_schema_ready_once())
    monkeypatch.setattr(benchmark_registry, "_registry", benchmark_registry.BenchmarkRegistry())

    def invoke(*args, stdin=None):
        return CliRunner().invoke(main, ["--quiet", "benchmark", *map(str, args)], input=stdin)

    return invoke


def read_recipe(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())


@pytest.mark.parametrize(
    "name",
    [
        "custom_example",
        "mmlu_pro",
        "simple_bench",
        "simple_qa_template",
        "simpleqa",
        "wordbench",
    ],
)
def test_registered_cli_round_trips_packaged_yaml(cli, tmp_path, name):
    dest = tmp_path / "saved.yaml"
    outcome = cli("register", "--config-file", CONFIGS / f"{name}.yaml", "--save-config", dest)
    assert outcome.exit_code == 0, outcome.output  # nosec B101
    assert yaml.safe_load(dest.read_text()) == read_recipe(name)  # nosec B101


@pytest.mark.parametrize("suffix", ["json", "yaml"])
def test_minimal_registry_config_remains_portable(cli, tmp_path, suffix):
    dest = tmp_path / f"minimal.{suffix}"
    copy = tmp_path / f"copy.{suffix}"
    assert (  # nosec B101
        cli(
            "register", "--name", "example", "--type", "honesty", "--source", "qs.json", "--save-config", dest
        ).exit_code
        == 0
    )
    outcome = cli("register", "--config-file", dest, "--save-config", copy)
    assert outcome.exit_code == 0, outcome.output  # nosec B101
    assert (  # nosec B101
        yaml.safe_load(copy.read_text())
        == yaml.safe_load(dest.read_text())
        == {
            "name": "example",
            "description": "Custom benchmark: example",
            "evaluation_type": "honesty",
            "dataset_format": "json",
            "dataset_source": "qs.json",
            "field_mappings": {},
            "evaluation_params": {},
            "metadata": {},
        }
    )


def run_recipe(cli, tmp_path, config, *args):
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(config))
    dest = tmp_path / "results.json"
    outcome = cli("run", "--config-file", path, "--output", dest, *args)
    assert outcome.exit_code == 0, (outcome.output, outcome.exception)  # nosec B101
    return json.loads(dest.read_text())


def install_adapter(monkeypatch, reply):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summarization
    from tldw_Server_API.app.core.LLM_Calls import gateway

    calls = []

    def chat(request, timeout=None):
        calls.append(request)
        content = reply(request["messages"][-1]["content"])
        return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(
        summarization, "get_registry", lambda: SimpleNamespace(get_adapter=lambda _p: SimpleNamespace(chat=chat))
    )
    monkeypatch.setattr(gateway, "_get_llm_registry", summarization.get_registry)
    monkeypatch.setattr(gateway, "has_model_listing", lambda _p: False)
    return calls


def test_custom_qa_filters_then_samples_categories_and_scores_alternatives(cli, tmp_path, monkeypatch):
    data = tmp_path / "questions.json"
    rows = [
        {"q": q, "truth": "first name", "alternative_answers": ["ACCEPT"], "group": group, "difficulty": level}
        for q, group, level in [
            ("old", "art", "hard"),
            ("a1", "art", "easy"),
            ("a2", "art", "easy"),
            ("s1", "science", "easy"),
            ("s2", "science", "easy"),
            ("extra", "other", "easy"),
        ]
    ]
    data.write_text(json.dumps({"questions": rows}))
    config = read_recipe("simple_qa_template")
    config.update(dataset_source=str(data), categories_to_test=["art", "science"], difficulty_levels=["easy"])
    config["field_mappings"].update(question="q", answer="truth", category="group")
    config["evaluation_params"]["scoring_method"] = "exact_match"
    config["sampling"].update(
        stratified=True, questions_per_category=1, max_questions=2, random_sample=True, random_seed=10
    )
    config["generation_params"].update(prompt_template="Find {question}", system_prompt="Be brief.", max_tokens=23)
    calls = install_adapter(monkeypatch, lambda prompt: " aCcePt " if prompt.startswith("Find a") else "wrong")
    result = run_recipe(cli, tmp_path, config)
    repeats = run_recipe(cli, tmp_path, config)
    assert repeats == result  # nosec B101
    assert {row["category"]: row["score"] for row in result["results"]} == {"art": 1, "science": 0}  # nosec B101
    assert result["summary"]["average_score"] == 0.5  # nosec B101
    assert all(request["messages"][0] == {"role": "system", "content": "Be brief."} for request in calls)  # nosec B101
    assert all(request["max_tokens"] == 23 for request in calls)  # nosec B101


def test_custom_qa_judge_uses_rendered_answer_and_declared_scale(cli, tmp_path, monkeypatch):
    data = tmp_path / "question.json"
    data.write_text('[{"question":"Capital?","answer":"Paris"}]')
    config = read_recipe("simple_qa_template")
    config["dataset_source"] = str(data)
    calls = install_adapter(
        monkeypatch, lambda p: "SCORE: 10 EXPLANATION: Matches." if "Model Answer:" in p else "Paris"
    )
    result = run_recipe(cli, tmp_path, config)
    assert len(calls) == 2  # nosec B101
    assert "Expected Answer: Paris" in calls[1]["messages"][-1]["content"]  # nosec B101
    assert "Model Answer: Paris" in calls[1]["messages"][-1]["content"]  # nosec B101
    assert result["results"][0]["score"] == 1  # nosec B101


def test_simpleqa_uses_mapped_rows_native_grades_weights_and_filter(cli, tmp_path, monkeypatch):
    data = tmp_path / "rows.csv"
    data.write_text("problem,answer,topic\nDiscard,0,other\nAlpha?,A,art\nBeta?,B,art\nGamma?,C,art\n")
    config = read_recipe("simpleqa")
    config.update(dataset_source=str(data), dataset_format="csv")
    config["field_mappings"]["question"] = "problem"
    config["sampling"].update(filter_topics=["art"], max_questions=2)
    config["grading"]["scoring"]["not_attempted"] = 0.25

    def reply(prompt):
        if "GRADE:" in prompt:
            return "GRADE: correct\nEXPLANATION: Fact agrees."
        return "I cannot answer" if "Beta?" in prompt else "A"

    calls = install_adapter(monkeypatch, reply)
    result = run_recipe(cli, tmp_path, config)
    assert [(r["question"], r["grade"], r["score"]) for r in result["results"]] == [  # nosec B101
        ("Alpha?", "correct", 1),
        ("Beta?", "not_attempted", 0.25),
    ]
    assert result["summary"]["average_score"] == 0.625  # nosec B101
    assert any("Expected Answer: A" in c["messages"][-1]["content"] for c in calls)  # nosec B101
    assert all("Discard" not in c["messages"][-1]["content"] for c in calls)  # nosec B101


def test_wordbench_inline_prompts_use_native_distribution_and_parameters(cli, tmp_path, monkeypatch):
    config = read_recipe("wordbench")
    config["evaluation_params"].update(top_k=2, temperature=0.4)
    requests = []

    async def chat(**request):
        requests.append(request)
        token = {"token": " blue", "logprob": -0.1, "top_logprobs": [{"token": " blue", "logprob": -0.1}]}  # nosec B105
        return {"choices": [{"message": {"content": " blue"}, "logprobs": {"content": [token]}}]}

    monkeypatch.setattr(wordbench_runner, "perform_chat_api_call_async", chat)
    result = run_recipe(cli, tmp_path, config, "--limit", 2)
    assert [row["prompt"] for row in result["results"]] == config["example_prompts"][:2]  # nosec B101
    assert [r["generated_token"] for r in result["results"]] == [" blue", " blue"]  # nosec B101
    assert result["num_prompts"] == 2  # nosec B101
    assert all(r["top_logprobs"] == 2 and r["logprobs"] and r["temperature"] == 0.4 for r in requests)  # nosec B101


@pytest.mark.parametrize(
    ("recipe", "path", "bad_value"),
    [
        ("simple_qa_template", ("sampling", "typo_limit"), 2),
        ("simple_qa_template", ("evaluation_params", "scoring_method"), "unsupported-scorer"),
        ("simpleqa", ("grading", "scoring", "typo_grade"), 0.8),
        ("wordbench", ("evaluation_params", "capture_logprobs"), False),
        ("custom_example", ("unknown_section",), {}),
    ],
)
def test_bad_field_makes_registration_and_run_fail_by_name(cli, tmp_path, recipe, path, bad_value):
    config = read_recipe(recipe)
    parent = config
    for part in path[:-1]:
        parent = parent[part]
    parent[path[-1]] = bad_value
    source = tmp_path / "bad.yaml"
    source.write_text(yaml.safe_dump(config))
    out = tmp_path / "out.yaml"
    for operation, dest_opt in [("register", "--save-config"), ("run", "--output")]:
        result = cli(operation, "--config-file", source, dest_opt, out)
        assert result.exit_code != 0  # nosec B101
        assert ".".join(path) in result.output  # nosec B101
        assert not out.exists()  # nosec B101


@pytest.mark.parametrize("name", ["custom_example", "simple_bench", "mmlu_pro"])
def test_generic_files_run_their_dataset_and_evaluator(cli, tmp_path, monkeypatch, name):
    config = read_recipe(name)
    data = tmp_path / "mc.json"
    row = {
        "question_text": "Choose.",
        "question": "Choose.",
        "answer_options": ["Blue", "Red"],
        "options": ["Blue", "Red"],
        "correct": "B",
        "answer": "B",
        "prompt": "Choose.\n\nA. Blue\nB. Red",
    }
    data.write_text(json.dumps([row]))
    config.update(dataset_source=str(data), dataset_format="json")
    calls = install_adapter(
        monkeypatch, lambda prompt: "SCORE: 10 EXPLANATION: Correct." if "correct answer" in prompt else "B"
    )
    result = run_recipe(cli, tmp_path, config)
    assert result["num_samples"] == 1  # nosec B101
    assert result["results"][0]["score"] == 1  # nosec B101
    assert any("B. Red" in call["messages"][-1]["content"] for call in calls)  # nosec B101


def test_simpleqa_samples_official_metadata_only_topic_and_preserves_ungraded(cli, tmp_path, monkeypatch):
    import csv

    data = tmp_path / "simpleqa.csv"
    with data.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["problem", "answer", "metadata"])
        writer.writerow(["Skip", "other", "{'topic': 'Art'}"])
        writer.writerow(["Selected", "value", "{'topic': 'Science', 'answer_type': 'Number'}"])
    config = read_recipe("simpleqa")
    config["dataset_source"] = str(data)
    config["sampling"]["filter_topics"] = ["Science"]
    calls = install_adapter(monkeypatch, lambda p: "unparseable grade" if "GRADE:" in p else "candidate")
    result = run_recipe(cli, tmp_path, config)
    assert len(calls) == 2  # nosec B101
    assert result["results"][0]["question"] == "Selected"  # nosec B101
    assert result["results"][0]["topic"] == "Science"  # nosec B101
    assert result["results"][0]["grade"] is None  # nosec B101
    assert result["summary"] == {"total": 1, "average_score": 0, "unscored": 1}  # nosec B101


@pytest.mark.parametrize("source", ["stdin", "file"])
def test_named_wordbench_keeps_prompt_whitespace(cli, tmp_path, monkeypatch, source):
    async def chat(**kwargs):
        return {"choices": [{"message": {"content": " x"}, "logprobs": {"tokens": [" x"]}}]}

    monkeypatch.setattr(wordbench_runner, "perform_chat_api_call_async", chat)
    lines = "  Inline prompt  \n\n another "
    if source == "stdin":
        arg = ["--stdin"]
    else:
        path = tmp_path / "prompts.txt"
        path.write_text(lines)
        arg = ["--prompts", path]
    dest = tmp_path / "wordbench.json"
    result = cli("run", "wordbench", *arg, "--output", dest, stdin=lines if source == "stdin" else None)
    assert result.exit_code == 0, result.output  # nosec B101
    assert [r["prompt"] for r in json.loads(dest.read_text())["results"]] == ["  Inline prompt  ", " another "]  # nosec B101


@pytest.mark.parametrize("name", ["function_calling", "multi_turn"])
def test_minimal_legacy_types_keep_their_file_contract_and_fail_execution_clearly(cli, tmp_path, name):
    source = tmp_path / "never-read.json"
    saved = tmp_path / "minimal.json"
    out = cli("register", "--name", name, "--type", name, "--source", source, "--save-config", saved)
    assert out.exit_code == 0, out.output  # nosec B101
    clone = tmp_path / "copy.yaml"
    assert cli("register", "--config-file", saved, "--save-config", clone).exit_code == 0  # nosec B101
    assert yaml.safe_load(clone.read_text()) == json.loads(saved.read_text())  # nosec B101
    run = cli("run", "--config-file", saved)
    assert run.exit_code != 0  # nosec B101
    assert name in run.output and "not implemented" in run.output  # nosec B101


@pytest.mark.parametrize("suffix", ["json", "yaml"])
def test_exported_qa_recipe_keeps_limit_scoring_and_selected_output(cli, tmp_path, monkeypatch, suffix):
    data = tmp_path / "rows.json"
    data.write_text(
        json.dumps(
            [
                {"question": f"Q{i}", "answer": "red blue", "category": category}
                for i, category in enumerate(["a", "a", "b", "b"])
            ]
        )
    )
    config = read_recipe("simple_qa_template")
    config.update(dataset_source=str(data), name="copy-me")
    config["evaluation_params"].update(
        scoring_method="contains", required_keywords=["red", "blue"], judge_prompt_template=None
    )
    config["sampling"].update(stratified=False, questions_per_category=1)
    config["output"].update(output_fields=["question", "score"])
    original = tmp_path / "original.yaml"
    original.write_text(yaml.safe_dump(config))
    saved = tmp_path / f"portable.{suffix}"
    registered = cli("register", "--config-file", original, "--save-config", saved)
    assert registered.exit_code == 0, registered.output  # nosec B101
    calls = install_adapter(monkeypatch, lambda p: "red")
    dest = tmp_path / "result.json"
    executed = cli("run", "--config-file", saved, "--output", dest)
    assert executed.exit_code == 0, executed.output  # nosec B101
    assert len(calls) == 2  # nosec B101
    assert json.loads(dest.read_text())["results"] == [  # nosec B101
        {"question": "Q0", "score": 0.5},
        {"question": "Q2", "score": 0.5},
    ]


def test_all_unscored_rows_are_reported_even_when_not_saved(cli, tmp_path, monkeypatch):
    data = tmp_path / "rows.jsonl"
    data.write_text('{"question": "Q", "answer": "value"}\n')
    config = read_recipe("simpleqa")
    config.update(dataset_source=str(data), dataset_format="jsonl", field_mappings={})
    config["evaluation_params"]["cot_prompt_template"] = None
    config["output"]["save_per_question"] = False
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(config))
    dest = tmp_path / "out.json"
    install_adapter(monkeypatch, lambda p: "ungraded answer")
    result = cli("run", "--config-file", path, "--output", dest)
    assert result.exit_code == 0, result.output  # nosec B101
    assert "Unscored: 1" in result.output  # nosec B101
    assert json.loads(dest.read_text()) == {  # nosec B101
        "benchmark": "simpleqa",
        "num_samples": 1,
        "results": [],
        "summary": {"total": 1, "unscored": 1, "average_score": 0},
    }


def test_output_metadata_identifies_candidate_provider_and_model(cli, tmp_path, monkeypatch):
    data = tmp_path / "rows.json"
    data.write_text('[{"question":"Q","answer":"yes","metadata":{"source":"local"}}]')
    config = read_recipe("simple_qa_template")
    config.update(dataset_source=str(data))
    config["evaluation_params"]["scoring_method"] = "exact_match"
    config["output"]["output_fields"] = ["score", "metadata"]
    calls = install_adapter(monkeypatch, lambda p: "yes")
    result = run_recipe(cli, tmp_path, config)
    assert result["results"][0] == {  # nosec B101
        "score": 1,
        "metadata": {
            "provider": "openai",
            "model": calls[0]["model"],
            "dataset": {"source": "local"},
        },
    }
    config["output"]["include_metadata"] = False
    assert run_recipe(cli, tmp_path, config)["results"] == [{"score": 1}]  # nosec B101


def test_cot_selection_requires_a_configured_alternative(cli, tmp_path):
    config = read_recipe("simpleqa")
    config["evaluation_params"].update(use_cot=True, cot_prompt_template=None)
    source = tmp_path / "invalid.yaml"
    source.write_text(yaml.safe_dump(config))
    outcome = cli("register", "--config-file", source)
    assert outcome.exit_code != 0  # nosec B101
    assert "evaluation_params.cot_prompt_template" in outcome.output  # nosec B101


def test_packaged_cli_configs_are_declared_as_wheel_data():
    import tomllib

    root = CONFIGS.parents[4]
    settings = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["setuptools"]
    package = root / "tldw_Server_API"
    shipped = {p for pattern in settings["package-data"]["tldw_Server_API"] for p in package.glob(pattern)}
    assert set(CONFIGS.glob("*.yaml")) <= shipped  # nosec B101


def test_legacy_redundant_file_flags_still_work_and_a_conflicting_source_is_named(cli, tmp_path):
    source = CONFIGS / "custom_example.yaml"
    config = read_recipe("custom_example")
    out = tmp_path / "copy.yaml"
    args = ["register", "--config-file", source, "--name", config["name"], "--type", config["evaluation_type"]]
    good = cli(*args, "--source", config["dataset_source"], "--save-config", out)
    assert good.exit_code == 0, good.output  # nosec B101
    bad = cli(*args, "--source", "different.json")
    assert bad.exit_code != 0 and "--source" in bad.output  # nosec B101
