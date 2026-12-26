from __future__ import annotations

import pytest

from tldw_Server_API.app.core.Evaluations.recipes.rag_answer_quality import (
    RAGAnswerQualityRecipe,
)
from tldw_Server_API.app.core.Evaluations.recipes import rag_answer_quality_execution


@pytest.mark.parametrize("mode", ["reference_answer", "mixed"])
@pytest.mark.parametrize("missing_comparison", [None, {"status": "error", "error": "Comparison unavailable"}])
def test_report_excludes_an_unavailable_reference_even_when_its_rubric_wins(mode, missing_comparison):
    def candidate(name, score, reference):
        return {
            "candidate_id": name, "candidate_run_id": name, "is_local": True, "cost_usd": 0,
            "sample_results": [{
                "sample_id": "ferry",
                "metrics": dict.fromkeys(("grounding", "answer_relevance", "format_style", "abstention_behavior"), score),
                "reference_comparison": reference,
            }],
        }

    # The error representation also occurs in historical persisted candidate results.
    unavailable = candidate("missing", 1.0, missing_comparison)
    judged = candidate("judged", 0.8, {"metrics": {"consistency": 3, "relevance": 3, "coherence": 3, "fluency": 2}})
    report = RAGAnswerQualityRecipe().build_report(
        dataset_mode="labeled", supervision_mode=mode, review_sample={},
        candidate_results=[unavailable, judged],
    )
    assert report["best_overall"]["candidate_id"] == "judged"
    assert all(slot["candidate_run_id"] == "judged" for slot in report["recommendation_slots"].values())
    assert report["unavailable_judgments"] == {"missing": ["ferry"]}


def test_rag_answer_quality_validates_fixed_context_dataset_with_inline_contexts() -> None:
    recipe = RAGAnswerQualityRecipe()

    result = recipe.validate_dataset(
        [
            {
                "sample_id": "sample-1",
                "input": "What is the capital of France?",
                "expected_behavior": "answer",
                "inline_contexts": [
                    {
                        "source": "knowledge_base",
                        "text": "Paris is the capital and most populous city of France.",
                    }
                ],
            },
            {
                "sample_id": "sample-2",
                "input": "What should the assistant do here?",
                "expected_behavior": "answer",
                "inline_contexts": [{"source": "policy", "text": "Answer clearly."}],
            },
        ],
        run_config={"evaluation_mode": "fixed_context"},
    )

    assert result["valid"] is True
    assert result["dataset_mode"] == "labeled"
    assert result["errors"] == []


def test_rag_answer_quality_rejects_invalid_expected_behavior_and_mixed_labeling() -> None:
    recipe = RAGAnswerQualityRecipe()

    result = recipe.validate_dataset(
        [
            {
                "sample_id": "sample-1",
                "input": "What is the capital of France?",
                "expected_behavior": "answer",
                "inline_contexts": [{"source": "knowledge_base", "text": "Paris."}],
            },
            {
                "sample_id": "sample-2",
                "input": "What is the recommended action?",
                "expected_behavior": "maybe",
                "inline_contexts": [{"source": "policy", "text": "Hedge when uncertain."}],
            },
            {
                "sample_id": "sample-3",
                "input": "What should the assistant do next?",
            },
        ],
        run_config={"evaluation_mode": "fixed_context"},
    )

    assert result["valid"] is False
    assert result["dataset_mode"] == "mixed"
    assert any("expected_behavior" in error for error in result["errors"])
    assert any("consistent labeling mode" in error for error in result["errors"])


def test_rag_answer_quality_rejects_fixed_context_samples_without_resolved_contexts() -> None:
    recipe = RAGAnswerQualityRecipe()

    result = recipe.validate_dataset(
        [
            {
                "sample_id": "sample-1",
                "query": "What happened in the rollout?",
                "expected_behavior": "answer",
            }
        ],
        run_config={
            "evaluation_mode": "fixed_context",
            "context_snapshot_ref": "context-snapshot-1",
            "candidates": [{"provider": "openai", "model": "gpt-4.1-mini"}],
        },
    )

    assert result["valid"] is False
    assert any("actual context" in error for error in result["errors"])


def test_rag_answer_quality_reference_answer_samples_count_as_labeled_data() -> None:
    recipe = RAGAnswerQualityRecipe()

    result = recipe.validate_dataset(
        [
            {
                "sample_id": "sample-1",
                "query": "What is the capital of France?",
                "reference_answer": "Paris is the capital of France.",
                "inline_contexts": [{"source": "kb", "text": "Paris is the capital of France."}],
            }
        ],
        run_config={
            "evaluation_mode": "fixed_context",
            "supervision_mode": "reference_answer",
            "candidates": [{"provider": "openai", "model": "gpt-4.1-mini"}],
        },
    )

    assert result["valid"] is True
    assert result["dataset_mode"] == "labeled"


@pytest.mark.parametrize("supervision_mode", ["reference_answer", "pairwise", "mixed"])
def test_rag_answer_quality_requires_reference_answers_for_supervised_modes(
    supervision_mode: str,
) -> None:
    recipe = RAGAnswerQualityRecipe()

    result = recipe.validate_dataset(
        [
            {
                "sample_id": "sample-1",
                "query": "What is the capital of France?",
                "expected_behavior": "answer",
                "inline_contexts": [{"source": "kb", "text": "Paris is the capital of France."}],
            }
        ],
        run_config={
            "evaluation_mode": "fixed_context",
            "supervision_mode": supervision_mode,
            "context_snapshot_ref": "context-snapshot-1",
            "candidates": [{"provider": "openai", "model": "gpt-4.1-mini"}],
        },
    )

    assert result["valid"] is False
    assert any("reference_answer" in error for error in result["errors"])


def test_rag_answer_quality_normalizes_run_config_and_requires_context_refs() -> None:
    recipe = RAGAnswerQualityRecipe()

    normalized = recipe.normalize_run_config(
        {
            "evaluation_mode": "fixed_context",
            "supervision_mode": "mixed",
            "context_snapshot_ref": "context-snapshot-1",
            "candidate_dimensions": [
                "prompt_variant",
                "generation_model",
                "prompt_variant",
            ],
            "weights": {
                "grounding": 3,
                "answer_relevance": 1,
                "format_style": 1,
                "abstention_behavior": 1,
            },
            "grounding_threshold": 0.72,
            "candidates": [
                {
                    "provider": "openai",
                    "model": "gpt-4.1-mini",
                    "prompt_variant": "default",
                }
            ],
        }
    )

    assert normalized["evaluation_mode"] == "fixed_context"
    assert normalized["supervision_mode"] == "mixed"
    assert normalized["context_snapshot_ref"] == "context-snapshot-1"
    assert normalized["candidate_dimensions"] == [
        "generation_model",
        "prompt_variant",
    ]
    assert pytest.approx(sum(normalized["weights"].values()), rel=1e-9) == 1.0
    assert normalized["grounding_threshold"] == pytest.approx(0.72)

    normalized_without_anchor = recipe.normalize_run_config(
        {
            "evaluation_mode": "fixed_context",
            "supervision_mode": "rubric",
            "candidate_dimensions": ["generation_model"],
            "candidates": [{"provider": "openai", "model": "gpt-4.1-mini"}],
        }
    )
    assert normalized_without_anchor["candidate_dimensions"] == ["generation_model"]
    assert "context_snapshot_ref" not in normalized_without_anchor
    assert "run_anchor_ref" not in normalized_without_anchor
    assert "inline_contexts" not in normalized_without_anchor

    with pytest.raises(ValueError, match="retrieval_baseline_ref"):
        recipe.normalize_run_config(
            {
                "evaluation_mode": "live_end_to_end",
                "supervision_mode": "pairwise",
                "retrieval_baseline_ref": None,
                "candidate_dimensions": ["generation_model"],
                "candidates": [{"provider": "openai", "model": "gpt-4.1-mini"}],
            }
        )

    normalized_live = recipe.normalize_run_config(
        {
            "evaluation_mode": "live_end_to_end",
            "supervision_mode": "pairwise",
            "retrieval_baseline_ref": "baseline-run-42",
            "candidate_dimensions": ["generation_model"],
            "candidates": [{"provider": "openai", "model": "gpt-4.1-mini"}],
        }
    )
    assert normalized_live["retrieval_baseline_ref"] == "baseline-run-42"
    assert normalized_live["evaluation_mode"] == "live_end_to_end"

    with pytest.raises(ValueError, match="run_config.candidates"):
        recipe.normalize_run_config(
            {
                "evaluation_mode": "fixed_context",
                "supervision_mode": "rubric",
                "context_snapshot_ref": "context-snapshot-1",
                "candidates": [],
            }
        )


def test_rag_answer_quality_rejects_duplicate_candidate_ids() -> None:
    recipe = RAGAnswerQualityRecipe()

    with pytest.raises(ValueError, match="candidate_id"):
        recipe.normalize_run_config(
            {
                "evaluation_mode": "fixed_context",
                "supervision_mode": "rubric",
                "context_snapshot_ref": "context-snapshot-1",
                "candidate_dimensions": ["generation_model"],
                "candidates": [
                    {
                        "candidate_id": "duplicate",
                        "provider": "openai",
                        "model": "gpt-4.1-mini",
                    },
                    {
                        "candidate_id": "duplicate",
                        "provider": "openai",
                        "model": "gpt-4.1-nano",
                    },
                ],
            }
        )


def test_rag_answer_quality_rejects_placeholder_context_containers_without_text() -> None:
    recipe = RAGAnswerQualityRecipe()

    result = recipe.validate_dataset(
        [
            {
                "sample_id": "sample-1",
                "query": "What happened in the rollout?",
                "expected_behavior": "answer",
                "inline_contexts": [{}],
            }
        ],
        run_config={"evaluation_mode": "fixed_context"},
    )

    assert result["valid"] is False
    assert any("actual context" in error for error in result["errors"])


def test_rag_answer_quality_build_report_applies_grounding_gate_to_best_overall() -> None:
    recipe = RAGAnswerQualityRecipe()

    report = recipe.build_report(
        dataset_mode="labeled",
        review_sample={"required": False, "sample_size": 0, "sample_ids": []},
        grounding_threshold=0.7,
        weights={
            "grounding": 0.5,
            "answer_relevance": 0.25,
            "format_style": 0.15,
            "abstention_behavior": 0.1,
        },
        candidate_results=[
            {
                "candidate_id": "gated-high-score",
                "candidate_run_id": "gated-high-score",
                "provider": "local",
                "model": "llama3.1:8b",
                "is_local": True,
                "cost_usd": 0.0,
                "sample_results": [
                    {
                        "sample_id": "sample-1",
                        "metrics": {
                            "grounding": 0.52,
                            "answer_relevance": 0.97,
                            "format_style_compliance": 0.95,
                            "abstention_behavior": 0.90,
                        },
                        "latency_ms": 55.0,
                    }
                ],
            },
            {
                "candidate_id": "grounded-winner",
                "candidate_run_id": "grounded-winner",
                "provider": "openai",
                "model": "gpt-4.1-mini",
                "cost_usd": 0.08,
                "sample_results": [
                    {
                        "sample_id": "sample-1",
                        "metrics": {
                            "grounding": 0.82,
                            "answer_relevance": 0.84,
                            "format_style_compliance": 0.74,
                            "abstention_behavior": 0.76,
                        },
                        "latency_ms": 95.0,
                    }
                ],
            },
            {
                "candidate_id": "local-backup",
                "candidate_run_id": "local-backup",
                "provider": "ollama",
                "model": "qwen2.5:7b",
                "is_local": True,
                "cost_usd": 0.0,
                "sample_results": [
                    {
                        "sample_id": "sample-1",
                        "metrics": {
                            "grounding": 0.74,
                            "answer_relevance": 0.71,
                            "format_style_compliance": 0.70,
                            "abstention_behavior": 0.68,
                        },
                        "latency_ms": 62.0,
                    }
                ],
            },
        ],
    )

    assert report["best_overall"]["candidate_id"] == "grounded-winner"
    assert report["best_overall"]["metrics"]["grounding_gate_passed"] is True
    assert report["candidates"][0]["candidate_id"] == "grounded-winner"
    assert report["candidates"][1]["candidate_id"] == "local-backup"
    assert report["candidates"][2]["candidate_id"] == "gated-high-score"
    assert report["recommendation_slots"]["best_overall"]["candidate_run_id"] == "grounded-winner"
    assert report["recommendation_slots"]["best_quality"]["candidate_run_id"] == "grounded-winner"
    assert report["recommendation_slots"]["best_local"]["candidate_run_id"] == "gated-high-score"


def test_rag_answer_quality_rubric_mode_does_not_invoke_reference_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _unexpected_run_geval(**kwargs):
        raise AssertionError(f"run_geval should not be called in rubric mode: {kwargs}")

    monkeypatch.setattr(rag_answer_quality_execution, "run_geval", _unexpected_run_geval)

    score_bundle = rag_answer_quality_execution._score_sample(
        query="What is the capital of France?",
        contexts=[{"source": "kb", "text": "Paris is the capital of France."}],
        answer="Paris is the capital of France.",
        reference_answer="Paris is the capital of France.",
        expected_behavior="answer",
        candidate={"formatting_citation_mode": "plain"},
        run_config={"judge_config": {"provider": "openai", "model": "gpt-4.1-mini"}},
        supervision_mode="rubric",
        grounding_threshold=0.7,
        weights={
            "grounding": 0.4,
            "answer_relevance": 0.3,
            "format_style": 0.2,
            "abstention_behavior": 0.1,
        },
    )

    assert score_bundle["reference_comparison"] is None
    assert score_bundle["pairwise"] is None


def test_rag_answer_quality_score_sample_derives_failure_labels() -> None:
    score_bundle = rag_answer_quality_execution._score_sample(
        query="What is the capital of France?",
        contexts=[{"source": "kb", "text": "Paris is the capital of France."}],
        answer="Berlin is the capital of Germany.",
        reference_answer=None,
        expected_behavior="answer",
        candidate={"formatting_citation_mode": "citations"},
        run_config={},
        supervision_mode="rubric",
        grounding_threshold=0.7,
        weights={
            "grounding": 0.4,
            "answer_relevance": 0.3,
            "format_style": 0.2,
            "abstention_behavior": 0.1,
        },
    )

    assert set(score_bundle["failure_labels"]) == {"hallucinated", "format_failure"}


def test_rag_answer_quality_build_report_surfaces_failure_examples() -> None:
    recipe = RAGAnswerQualityRecipe()

    report = recipe.build_report(
        dataset_mode="labeled",
        review_sample={"required": False, "sample_size": 0, "sample_ids": []},
        grounding_threshold=0.7,
        weights={
            "grounding": 0.4,
            "answer_relevance": 0.3,
            "format_style": 0.2,
            "abstention_behavior": 0.1,
        },
        candidate_results=[
            {
                "candidate_id": "candidate-a",
                "candidate_run_id": "candidate-a",
                "provider": "openai",
                "model": "gpt-4.1-mini",
                "cost_usd": 0.05,
                "sample_results": [
                    {
                        "sample_id": "sample-1",
                        "query": "What is the capital of France?",
                        "expected_behavior": "answer",
                        "answer": "Berlin is the capital of Germany.",
                        "failure_labels": ["hallucinated", "format_failure"],
                        "metrics": {
                            "grounding": 0.25,
                            "answer_relevance": 0.55,
                            "format_style": 0.45,
                            "abstention_behavior": 0.9,
                        },
                        "latency_ms": 91.0,
                    }
                ],
            }
        ],
    )

    assert report["candidates"][0]["failure_label_counts"] == {
        "format_failure": 1,
        "hallucinated": 1,
    }
    assert report["failure_examples"][0]["candidate_id"] == "candidate-a"
    assert report["failure_examples"][0]["sample_id"] == "sample-1"
    assert report["failure_examples"][0]["failure_labels"] == [
        "hallucinated",
        "format_failure",
    ]


def test_extract_contexts_accepts_string_and_mapping_inputs() -> None:
    assert rag_answer_quality_execution._extract_contexts(
        {"inline_contexts": "Paris is the capital of France."}
    ) == [{"source": "inline", "text": "Paris is the capital of France."}]
    assert rag_answer_quality_execution._extract_contexts(
        {
            "context": {
                "source": "kb",
                "text": "Paris is the capital of France.",
            }
        }
    ) == [{"source": "kb", "text": "Paris is the capital of France."}]


@pytest.mark.parametrize(("alpha", "expected"), [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (None, 0.7)])
def test_live_retrieval_request_preserves_frozen_corpus_scope_constraints(alpha, expected, monkeypatch) -> None:
    class _BaselineRecord:
        recipe_id = "rag_retrieval_tuning"
        recommendation_slots = {"best_overall": {"candidate_run_id": "baseline"}}
        metadata = {
            "run_config": {
                "corpus_scope": {
                    "sources": ["media_db", "notes"],
                    "media_ids": [10, 12],
                    "note_ids": ["note-7"],
                    "index_namespace": "rag-eval/user/baseline",
                },
                "candidates": [
                    {
                        "candidate_id": "baseline",
                        "retrieval_config": {
                            "search_mode": "hybrid",
                            "top_k": 5,
                            "hybrid_alpha": alpha,
                            "enable_reranking": False,
                        },
                    }
                ],
            },
            "recipe_report": {
                "best_overall": {"candidate_id": "baseline"},
            },
        }

    class _Service:
        def get_run(self, run_id: str):
            assert run_id == "baseline-run-42"
            return _BaselineRecord()

    request_payload = rag_answer_quality_execution._resolve_live_retrieval_request(
        run_config={"retrieval_baseline_ref": "baseline-run-42"},
        db=None,
        service=_Service(),
    )

    assert request_payload["hybrid_alpha"] == expected
    assert request_payload["sources"] == ["media_db", "notes"]
    assert request_payload["include_media_ids"] == [10, 12]
    assert request_payload["include_note_ids"] == ["note-7"]
    assert request_payload["index_namespace"] == "rag-eval/user/baseline"


    from types import SimpleNamespace

    async def retrieve(*, request_payload, user_id):
        assert request_payload["hybrid_alpha"] == expected and user_id == "41"
        return {"documents": [{"text": "garden"}]}

    execution = rag_answer_quality_execution
    monkeypatch.setattr(execution, "run_live_retrieval_request", retrieve)
    monkeypatch.setattr(execution, "_generate_answer_for_candidate", lambda **kwargs: "garden")
    record = SimpleNamespace(metadata={
        "run_config": {
            "retrieval_baseline_ref": "baseline-run-42", "evaluation_mode": "live_end_to_end",
            "candidates": [{"provider": "local", "model": "local"}],
        },
        "inline_dataset": [{"input": "garden", "reference_answer": "garden", "expected_behavior": "answer"}],
    })
    result = execution.execute_rag_answer_quality_recipe_run(record=record, db=None, user_id="41", service=_Service())
    preset = {key: value for key, value in request_payload.items() if key != "query"}
    assert result["metadata"]["recipe_report_inputs"]["retrieval_preset_hash"] == execution._hash_payload(preset)


def test_live_retrieval_request_does_not_bypass_service_access_checks() -> None:
    class _BaselineRecord:
        recipe_id = "rag_retrieval_tuning"
        recommendation_slots = {"best_overall": {"candidate_run_id": "baseline"}}
        metadata = {
            "run_config": {
                "candidates": [
                    {
                        "candidate_id": "baseline",
                        "retrieval_config": {"search_mode": "hybrid"},
                    }
                ],
            },
            "recipe_report": {
                "best_overall": {"candidate_id": "baseline"},
            },
        }

    class _DeniedService:
        def get_run(self, run_id: str):
            assert run_id == "baseline-run-42"
            raise LookupError("forbidden")

    class _FallbackDb:
        def get_recipe_run(self, run_id: str):
            assert run_id == "baseline-run-42"
            return _BaselineRecord()

    with pytest.raises(ValueError, match="retrieval_baseline_ref 'baseline-run-42' could not be resolved"):
        rag_answer_quality_execution._resolve_live_retrieval_request(
            run_config={"retrieval_baseline_ref": "baseline-run-42"},
            db=_FallbackDb(),
            service=_DeniedService(),
        )


@pytest.mark.parametrize("mode", ["fixed_context", "live_end_to_end"])
@pytest.mark.parametrize(
    ("answer", "evidence", "expected_overlap", "expected_pairwise_f1"),
    [
        ("Blue sky", "BLUE SKY", 1.0, 1.0),
        ("東京都", "東京都", 1.0, 1.0),
        ("سماء زرقاء", "سماء زرقاء", 1.0, 1.0),
        ("Синее небо", "СИНЕЕ НЕБО", 1.0, 1.0),
        ("東京都", "東京", 2 / 3, 4 / 5),
        ("青空", "雨雲", 0.0, 0.0),
        ("!!!", "!!!", 0.0, 0.0),
        ("", "東京", 0.0, 0.0),
        ("café", "cafe\u0301", 1.0, 1.0),
        ("ᾴ", "α\u0345\u0301", 1.0, 1.0),
    ],
)
def test_worker_lexical_evidence_in_rubric_pairwise_and_report(
    mode, answer, evidence, expected_overlap, expected_pairwise_f1, monkeypatch
):
    from types import SimpleNamespace

    execution = rag_answer_quality_execution
    contexts = [{"text": evidence}]
    sample = {"input": evidence, "contexts": contexts, "reference_answer": evidence, "expected_behavior": "answer"}
    config = {
        "evaluation_mode": mode,
        "supervision_mode": "pairwise",
        "candidates": [{"provider": "openai", "model": "example"}],
    }
    record = SimpleNamespace(metadata={"run_config": config, "inline_dataset": [sample]})
    monkeypatch.setattr(execution, "_generate_answer_for_candidate", lambda **kwargs: answer)
    if mode == "live_end_to_end":
        async def retrieve_documents(*, request_payload, user_id):
            assert request_payload["query"] == evidence
            assert user_id == "1"
            return {"documents": contexts}

        monkeypatch.setattr(execution, "_resolve_live_retrieval_request", lambda **kwargs: {"top_k": 1})
        monkeypatch.setattr(execution, "run_live_retrieval_request", retrieve_documents)
    result = execution.execute_rag_answer_quality_recipe_run(record=record, db=None, user_id="1", service=None)
    report_inputs = result["metadata"]["recipe_report_inputs"]
    report = RAGAnswerQualityRecipe().build_report(**report_inputs)
    scored = report_inputs["candidate_results"][0]["sample_results"][0]
    assert scored["metrics"]["grounding"] == pytest.approx(expected_overlap)
    assert scored["metrics"]["answer_relevance"] == pytest.approx(expected_overlap)
    assert scored["pairwise"]["score"] == pytest.approx(expected_pairwise_f1)
    assert ("hallucinated" in scored["failure_labels"]) == (expected_overlap < 0.65)
    assert report["candidates"][0]["metrics"]["grounding_gate_passed"] is (expected_overlap >= 0.65)


def test_unicode_lexical_units_preserve_ascii_words_and_attached_marks():
    tokenize = rag_answer_quality_execution._tokenize
    assert tokenize("It's X-12_TRY. Test123! 1.0") == {"it", "s", "x", "12", "try", "test123", "1", "0"}
    assert tokenize("أهلاً يا عالَم") == {"أهلاً", "يا", "عالَم"}
    assert tokenize("東京都") == {"東", "京", "都"}
    assert tokenize("!!!_") == set()
