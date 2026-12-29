"""Strict inputs for four-way Studio experiments and explicit example approval."""

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.prompt_studio_optimization import AblationCreateRequest, AblationPreviewRequest
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.ablation_admission import (
    ApprovalError,
    launch_identity,
    validate_approval,
)

MODEL = {"provider": "ollama", "model": "test"}
BODY = {
    "project_id": 8,
    "initial_prompt_id": 18,
    "rewrite_prompt_id": 35,
    "test_case_ids": [1, 2, 3],
    "target_metric": "aggregate_score",
    "model_config": MODEL,
}
DIGESTS = {"preview_digest": "a" * 64, "approved_examples_digest": "b" * 64}
PREVIEW = {"ready": True, "digest": "a" * 64, "examples_digest": "b" * 64}


@pytest.mark.parametrize(
    "invalid",
    [
        {"test_case_ids": [1, 1]},
        {"test_case_ids": [False]},
        {"project_id": "8"},
        {"test_case_ids": []},
        {"test_case_ids": list(range(1, 1002))},
        {"rewrite_prompt_id": 18},
        {"max_examples": 21},
        {"target_metric": "reward"},
        {"model_config": {**MODEL, "seed": 3}},
        {"unknown": True},
        {"preview_digest": "a" * 64},
        {"approved_examples_digest": "b" * 64},
        {"initial_prompt_id": 0},
    ],
)
def test_preview_rejects_ambiguous_or_out_of_scope_data(invalid):
    with pytest.raises(ValidationError):
        AblationPreviewRequest(**{**BODY, **invalid})


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"preview_digest": "a" * 64},
        {"approved_examples_digest": "b" * 64},
        {**DIGESTS, "approved_examples_digest": "B" * 64},
    ],
)
def test_launch_requires_two_full_digests(invalid):
    with pytest.raises(ValidationError):
        AblationCreateRequest(**BODY, **invalid)


def test_first_preview_has_no_implicit_approval():
    request = AblationPreviewRequest(**BODY)
    assert request.max_examples == 3
    assert request.model_dump(by_alias=True)["model_config"]["parameters"] == {"temperature": 0.7, "max_tokens": 1000}
    assert "approved_examples_digest" not in request.model_dump()


def test_retry_identity_binds_approval_settings_and_role_assignment():
    def identity(**overrides):
        data = AblationCreateRequest(**{**BODY, **DIGESTS, **overrides})
        return launch_identity(data.model_dump(by_alias=True))

    original = identity()
    assert identity(test_case_ids=[3, 2, 1], max_examples=3) == original
    assert identity(model_config={**MODEL, "parameters": {"temperature": 0.7}}) == original
    assert identity(initial_prompt_id=35, rewrite_prompt_id=18) != original
    assert identity(max_examples=1) != original
    assert identity(approved_examples_digest="c" * 64) != original
    assert identity(preview_digest="d" * 64) != original
    assert identity(model_config={**MODEL, "parameters": {"temperature": 0}}) != original


def test_approval_rejects_changed_preview_or_revisions():
    validate_approval(PREVIEW, **DIGESTS)
    for changed in ({"digest": "d" * 64}, {"examples_digest": "d" * 64}):
        with pytest.raises(ApprovalError, match="preview_changed"):
            validate_approval({**PREVIEW, **changed}, **DIGESTS)
    with pytest.raises(ApprovalError, match="preview_not_ready"):
        validate_approval({**PREVIEW, "ready": False, "examples_digest": None}, **DIGESTS)


def test_public_preview_response_matches_frozen_rendering():
    """The allowlisted response must preserve example revisions and keep raw cases private."""
    from tldw_Server_API.app.api.v1.schemas.prompt_studio_optimization import AblationPreviewResponse
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.ablation import freeze_ablation

    source = {"family_uuid": "family", "project_id": 8}
    snapshot = freeze_ablation(
        original={**source, "id": 18, "user_prompt": "Find {{q}}"},
        rewrite={**source, "id": 35, "user_prompt": "Who owns {{q}}?"},
        actor="7",
        config=BODY,
        signatures={},
        cases=[
            {
                **source,
                "id": i,
                "inputs": {"q": str(i), "hidden": "omit me"},
                "grading_mode": "exact_response",
                "expected_outputs": {"response": "Sam"},
            }
            for i in (1, 2, 3)
        ],
        program_enabled=False,
    )
    preview = snapshot["preview"]
    response = AblationPreviewResponse(success=True, data={**preview, "cases": snapshot["cases"]})
    public = response.model_dump(by_alias=True, mode="json")["data"]
    assert public == preview
    assert "omit me" not in str(public)
    request = AblationCreateRequest(
        **BODY, preview_digest=public["digest"], approved_examples_digest=public["examples_digest"]
    )
    validate_approval(
        preview, preview_digest=request.preview_digest, approved_examples_digest=request.approved_examples_digest
    )


@pytest.mark.parametrize("field", ["initial_prompt_id", "rewrite_prompt_id", "project_id", "test_case_ids"])
def test_id_must_fit_the_database(field):
    with pytest.raises(ValidationError):
        AblationPreviewRequest(**{**BODY, field: [2**63] if field == "test_case_ids" else 2**63})


def test_explicit_sampling_numbers_are_identical_on_the_wire():
    def serialized(temp, timeout):
        model = {**MODEL, "parameters": {"temperature": temp, "timeout_seconds": timeout}}
        return AblationPreviewRequest(**{**BODY, "model_config": model}).model_dump_json(by_alias=True)

    assert serialized(0, 10) == serialized(0.0, 10.0)
