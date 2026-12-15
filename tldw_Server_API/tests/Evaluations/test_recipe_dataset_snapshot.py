from __future__ import annotations

import pytest

from tldw_Server_API.app.core.Evaluations.recipes.dataset_snapshot import (
    build_dataset_content_hash,
)


def test_build_dataset_content_hash_rejects_unsupported_types() -> None:
    with pytest.raises(TypeError, match="not JSON serializable"):
        build_dataset_content_hash(
            {
                "sample_id": "sample-1",
                "created_at": object(),
            }
        )


@pytest.mark.parametrize("stored", [False, True])
def test_recipe_admission_observes_raw_samples_before_copy_and_filter(tmp_path, stored):
    from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
    from tldw_Server_API.app.core.Evaluations.evaluation_recipe_schemas import RecipeRunRecord
    from tldw_Server_API.app.core.Evaluations.recipe_runs_service import RecipeRunsService
    from tldw_Server_API.app.core.Evaluations.recipes.dataset_snapshot import resolve_run_dataset

    db = EvaluationsDatabase(str(tmp_path / "admission.db"))
    owner = "17"
    service = RecipeRunsService(db=db, user_id=owner)
    rows = [{"input": "ordinary"}, {"input": "pending", "synthetic_eval": {"review_state": "draft"}}]
    dataset_id = db.create_dataset("source", rows, created_by=owner) if stored else None
    inline = None if stored else rows
    raw = []
    resolved = service._resolve_dataset(dataset_id=dataset_id, dataset=inline, errors=[], check_work=raw.append)
    assert raw == [rows]
    assert resolved["samples"] == rows[:1]
    record = RecipeRunRecord.model_construct(
        recipe_id="summarization_quality",
        metadata={"dataset_id": dataset_id, "inline_dataset": inline},
        dataset_content_hash=build_dataset_content_hash(resolved["samples"]),
    )

    def reject(samples):
        assert samples == rows
        raise ValueError("work limit")

    with pytest.raises(ValueError, match="work limit"):
        resolve_run_dataset(record, db, owner, check_work=reject)


def test_historical_answer_quality_inline_payload_uses_only_eligible_rows(tmp_path):
    from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
    from tldw_Server_API.app.core.Evaluations.evaluation_recipe_schemas import RecipeRunRecord
    from tldw_Server_API.app.core.Evaluations.recipes.dataset_snapshot import resolve_run_dataset

    db = EvaluationsDatabase(str(tmp_path / "legacy.db"))
    sample = {"input": "accepted"}
    draft = {"input": "draft", "synthetic_eval": {"review_state": "draft"}}
    record = RecipeRunRecord.model_construct(
        recipe_id="rag_answer_quality",
        metadata={"dataset": [draft, sample]},
        dataset_content_hash=None,
    )
    assert resolve_run_dataset(record, db, "17") == [sample]
