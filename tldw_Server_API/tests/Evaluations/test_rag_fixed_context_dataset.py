"""A fixed-context RAG row must deliver exactly the evidence admitted by dataset validation."""

import pytest

from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations.recipe_runs_service import RecipeRunsService
from tldw_Server_API.app.core.Evaluations.recipes import rag_answer_quality_execution as execution
from tldw_Server_API.app.core.Evaluations.recipes.rag_answer_quality_dataset import sample_prompt


@pytest.mark.parametrize("stored", [False, True], ids=["inline", "stored"])
@pytest.mark.parametrize("fallback", [False, True], ids=["sample-only", "with-run-context"])
def test_preview_launch_and_stored_worker_use_same_evidence(tmp_path, monkeypatch, stored, fallback):
    db = EvaluationsDatabase(str(tmp_path / "evaluations.db"))
    service = RecipeRunsService(db=db, user_id="1")
    dataset = []
    expected = []
    for alias in ("context", "contexts", "inline_contexts", "source_contexts", "retrieved_contexts"):
        for shape in ("string", "list", "mapping"):
            value = f"{alias} {shape}"
            item = {"text": value, "origin": "manual"}
            raw = {"string": value, "list": [item], "mapping": item}[shape]
            query = f"Question about {value}"
            dataset.append({"query": query, "input": "secondary prompt", alias: raw})
            expected.append((query, value))
    config = {"candidates": [{"provider": "openai", "model": "test"}]}
    if fallback:
        config["inline_contexts"] = "Fallback from run"
        dataset.append({"question": "Fallback?", "contexts": []})
        expected.append(("Fallback?", "Fallback from run"))
    source = {"dataset": dataset}
    if stored:
        source = {"dataset_id": db.create_dataset(name="Evidence aliases", samples=dataset, created_by="1")}
    preview = service.validate_dataset("rag_answer_quality", run_config=config, **source)
    assert preview["valid"], preview["errors"]
    record = service.create_run("rag_answer_quality", run_config=config, **source)
    dispatched = []

    def generate(*, query, contexts, **kwargs):
        dispatched.append((query, contexts[0]["text"]))
        return contexts[0]["text"]

    monkeypatch.setattr(execution, "_generate_answer_for_candidate", generate)
    saved = service.get_run(record.run_id)
    result = execution.execute_rag_answer_quality_recipe_run(record=saved, db=db, user_id="1", service=service)
    assert dispatched == expected
    samples = result["metadata"]["candidate_results"][0]["sample_results"]
    assert [(row["query"], row["retrieved_contexts"][0]["text"]) for row in samples] == expected


def test_prompt_alias_precedence_matches_historical_dispatch_and_skips_blank_values():
    sample = {"prompt": "fourth", "question": "third", "input": "second", "query": "first"}
    for field, expected in (("query", "first"), ("input", "second"), ("question", "third"), ("prompt", "fourth")):
        assert sample_prompt(sample) == execution._extract_query(sample) == expected
        sample[field] = "   "


def test_stored_context_aliases_fall_through_only_when_empty():
    raw = {
        "retrieved_contexts": [{"body": "  "}],
        "inline_contexts": [],
        "contexts": [None, {"body": "the original sample", "origin": "notes"}, ""],
        "source_contexts": "later alias",
        "context": "last alias",
    }
    assert execution._resolve_fixed_contexts(sample=raw, run_config={"inline_contexts": "run"}) == [
        {"source": "notes", "text": "the original sample"}
    ]


def test_unlabeled_sample_context_and_run_config_preserve_their_source_labels():
    from tldw_Server_API.app.core.Evaluations.recipes.rag_answer_quality import RAGAnswerQualityRecipe

    item = {"body": "Unlabeled evidence"}
    assert execution._extract_contexts({"context": item}) == [{"source": "", "text": item["body"]}]
    config = {"candidates": [{"provider": "openai", "model": "test"}], "inline_contexts": item}
    assert RAGAnswerQualityRecipe().normalize_run_config(config)["inline_contexts"] == [
        {"source": "inline", "text": item["body"]}
    ]
    with pytest.raises(ValueError, match="inline_contexts entries"):
        RAGAnswerQualityRecipe().normalize_run_config({**config, "inline_contexts": [item, None]})
