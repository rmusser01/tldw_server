"""Four-way previews bind the displayed examples to a disjoint, reproducible split."""

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Prompt_Management.prompt_studio.ablation import freeze_ablation, verify_request
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.ablation_config import effective_model_config
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.bootstrap_holdout import (
    IncompleteTrainingProvenance,
    canonical_bytes,
    freeze_bootstrap,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.prompt_executor import PromptExecutor

MODEL = {"provider": "local", "model": "fixture"}
FAMILY = {"project_id": 8, "family_uuid": "family"}


def selection(count: int = 6) -> dict:
    """Build two clean saved versions and reviewed captures, with private unused data."""
    return {
        "original": {**FAMILY, "id": 18, "user_prompt": "Assign {{q}}"},
        "rewrite": {**FAMILY, "id": 35, "user_prompt": "Name the owner for {{q}}"},
        "signatures": {},
        "cases": [
            {
                **FAMILY,
                "id": i,
                "inputs": {"q": str(i), "internal": "hidden"},
                "grading_mode": "exact_response",
                "expected_outputs": {"response": "Sam"},
                "review_evidence": "private",
            }
            for i in range(1, count + 1)
        ],
        "actor": "user",
        "config": {"model_config": MODEL},
        "program_enabled": False,
    }


def structured(default: str | int | float | None = None) -> dict:
    """Include a disabled reference and an unused required declaration."""
    block = {"id": "q", "name": "Q", "role": "user", "order": 1, "content": "Who {{q}}", "is_template": True}
    return {
        "prompt_format": "structured",
        "prompt_definition": {
            "variables": [{"name": "q", "default_value": default}, {"name": "unused", "required": True}],
            "blocks": [block, {**block, "id": "other", "enabled": False, "content": "{{unused}}"}],
        },
    }


@settings(max_examples=15, deadline=None)
@given(order=st.permutations(range(6)), duplicate_id=st.integers(min_value=7, max_value=1000))
def test_split_is_invariant_to_alias_order_and_source_swap(order, duplicate_id):
    args = selection()
    preview = freeze_ablation(**args)["preview"]
    assert preview["ready"] and preview["evaluation_count"] == 8
    assert preview["example_ids"] == preview["training_ids"][:3]
    assert set(preview["training_ids"]).isdisjoint(preview["held_out_ids"])
    assert "hidden" not in json.dumps(preview)
    args["cases"] = [args["cases"][i] for i in order]
    assert freeze_ablation(**args)["preview"] == preview
    args["cases"].insert(0, {**args["cases"][0], "id": duplicate_id})
    snapshot = freeze_ablation(**args)
    assert snapshot["preview"]["aliases"] == {str(order[0] + 1): [duplicate_id]}
    assert "private" not in json.dumps(snapshot)
    assert all(set(d["inputs"]) == {"q"} for d in snapshot["demonstrations"])
    args["original"], args["rewrite"] = args["rewrite"], args["original"]
    swapped = freeze_ablation(**args)["preview"]
    for key in ("training_ids", "held_out_ids", "example_ids"):
        assert swapped[key] == snapshot["preview"][key] == preview[key]
    assert swapped["digest"] != snapshot["preview"]["digest"]


def test_connected_collisions_span_both_labels_and_ungraded_rows():
    args = selection(3)
    args["original"]["user_prompt"] = "{{q}}"
    args["rewrite"]["user_prompt"] = "x{{q}}"
    for case, value in zip(args["cases"], ["a", "xa", "xxa"], strict=True):
        case["inputs"]["q"] = value
    preview = freeze_ablation(**args)["preview"]
    assert [item["reason"] for item in preview["exclusions"]] == ["ambiguous_render_collision"] * 3
    args["cases"][1]["grading_mode"] = "human_review"
    blocked = freeze_ablation(**args)["preview"]
    assert blocked["eligible_count"] == 0
    assert not blocked["training_ids"] and not blocked["held_out_ids"]


def test_transitive_same_side_collisions_reject_entire_component():
    args = selection(3)
    args["original"]["user_prompt"] = "{{q}}{{x}}{{y}}"
    args["rewrite"]["user_prompt"] = "{{q}}|{{x}}{{y}}"
    # Original collapses 1/2, rewrite collapses 2/3 through a literal separator.
    for case, (q, x, y) in zip(args["cases"], [("ab", "|c", "d"), ("a", "b|c", "d"), ("a|b", "c", "d")], strict=True):
        case["inputs"] = {"q": q, "x": x, "y": y}
    preview = freeze_ablation(**args)["preview"]
    assert [e["reason"] for e in preview["exclusions"]] == ["ambiguous_render_collision"] * 3


def test_conflicting_annotations_and_ineligible_cases_do_not_leak_into_the_split():
    args = selection()
    a, b, c, d, e, f = args["cases"]
    b.update(inputs=a["inputs"], expected_outputs={"response": "other"})
    c.update(grading_mode=None, expected_outputs={"runner": "python"})
    d["family_uuid"] = "elsewhere"
    e["inputs"] = {}
    f["grading_mode"] = "human_review"
    p = freeze_ablation(**args)["preview"]
    assert [e["reason"] for e in p["exclusions"]] == [
        "conflicting_contracts",
        "conflicting_contracts",
        "program_evaluation_disabled",
        "different_family",
        "render_failed",
        "human_review",
    ]


def test_no_training_approval_candidates_does_not_move_held_out_cases():
    args = selection()
    initial = freeze_ablation(**args)["preview"]
    for case in args["cases"]:
        if case["id"] in initial["training_ids"]:
            case.update(grading_mode=None, family_uuid=None)
    p = freeze_ablation(**args)["preview"]
    assert not p["ready"] and p["examples_digest"] is None and p["evaluation_count"] == 0
    assert p["held_out_ids"] == initial["held_out_ids"]
    assert [item["case_id"] for item in p["skipped_training"]] == initial["training_ids"]


@pytest.mark.parametrize("field", ["inputs", "expected_outputs"])
def test_approval_binds_full_case_revision_even_when_displayed_text_stays_the_same(field):
    args = selection()
    first = freeze_ablation(**args)["preview"]
    args["cases"][first["example_ids"][0] - 1][field]["internal"] = "changed"
    second = freeze_ablation(**args)["preview"]
    assert second["examples"] == first["examples"]
    assert second["examples_digest"] != first["examples_digest"] and second["digest"] != first["digest"]


@pytest.mark.parametrize("legacy", [True, False])
def test_effective_values_use_defaults_and_ignore_disabled_blocks(legacy):
    args = selection()
    if not legacy:
        args["original"].update(structured("first"))
    args["rewrite"].update(structured("second"))
    args["cases"][0]["inputs"].pop("q")
    p = freeze_ablation(**args)["preview"]
    assert p["ready"]
    assert p["exclusions"] == [{"case_id": 1, "reason": "render_failed" if legacy else "different_effective_inputs"}]
    assert all(set(d["inputs"]) == {"q"} for d in p["examples"])


def test_replay_preserves_the_insert_and_rejects_request_drift():
    args = selection()
    args["rewrite"].update(structured())
    snap = freeze_ablation(**args)
    case_id = snap["preview"]["held_out_ids"][0]
    blocks = []
    for role in ("original", "rewrite"):
        prompt = snap["sources"][role]
        control = verify_request(snap, case_id, role, prompt, None)
        child = {**prompt, "few_shot_examples": snap["demonstrations"]}
        augmented = verify_request(snap, case_id, role + "_examples", child, None)
        assert augmented["assembled_messages"][-1:] == control["assembled_messages"]
        blocks.append(augmented["assembled_messages"][:-1])
        child["few_shot_examples"] = []
        with pytest.raises(ValueError):
            verify_request(snap, case_id, role + "_examples", child, None)
    assert blocks[0] == blocks[1] and len(blocks[0]) == 6


@pytest.mark.parametrize(
    "change",
    [
        {"id": 18},
        {"family_uuid": ""},
        {"family_uuid": "foreign"},
        {"project_id": 99},
        {"few_shot_examples": [{"inputs": {}}]},
        {"user_prompt": "Other {{q}} {{x}}"},
        {"modules_config": [{"type": "different"}]},
        {"inherited_examples": [{"source_case_id": 3}]},
        {"prompt_format": "structured", "prompt_definition": {"schema_version": 2}},
    ],
)
def test_rejects_incompatible_sources_and_partial_provenance(change):
    args = selection()
    args["rewrite"].update(change)
    with pytest.raises(ValueError):
        freeze_ablation(**args)


def test_signature_equality_ignores_identity_but_binds_content():
    args = selection()
    for i, role in enumerate(("original", "rewrite"), 1):
        args[role]["signature_id"] = i
        args["signatures"][i] = {"id": i, "name": role, "instruction": "be concise"}
    first = freeze_ablation(**args)["preview"]
    args["signatures"][2]["instruction"] = "new"
    with pytest.raises(ValueError):
        freeze_ablation(**args)
    args["signatures"][1]["instruction"] = "new"
    assert freeze_ablation(**args)["preview"]["digest"] != first["digest"]


def test_ancestry_excludes_new_ids_by_either_digest_in_both_protocols():
    args = selection()
    demo = freeze_ablation(**args)["demonstrations"][0]
    origin, rewrite = demo["source_task_digests"]
    prior = {**demo, "source_case_id": 99, "source_task_digest": origin}
    args["original"].update(name="renamed", inherited_examples=[prior])
    args["original"]["user_prompt"] = "different {{q}}"
    expected = [{"case_id": demo["source_case_id"], "reason": "prior_demonstration"}]
    assert freeze_ablation(**args)["preview"]["exclusions"] == expected
    args["original"]["inherited_examples"] = [{"source_case_id": 99, "source_task_digest": rewrite}]
    assert freeze_ablation(**args)["preview"]["exclusions"] == expected
    paired = freeze_bootstrap(
        prompt={**args["rewrite"], "inherited_examples": [prior]},
        signature=None,
        cases=args["cases"],
        actor="user",
        config={},
        program_enabled=False,
    )
    assert paired["preview"]["exclusions"] == expected


@pytest.mark.parametrize("structured_prompt", [True, False])
@pytest.mark.parametrize("limit", ["variable", "total", "examples"])
def test_length_violations_block_before_clipping(monkeypatch, structured_prompt, limit):
    args = selection()
    if structured_prompt:
        args["rewrite"].update(structured())
    if limit == "variable":
        monkeypatch.setattr(PromptExecutor, "MAX_VARIABLE_VALUE_LENGTH", 3)
        args["cases"][0]["inputs"]["q"] = "long"
    else:
        monkeypatch.setattr(PromptExecutor, "MAX_TOTAL_PROMPT_LENGTH", 3 if limit == "total" else 50)
    p = freeze_ablation(**args)["preview"]
    assert not p["ready"] and p["reason"] == "prompt_length_limit" and p["evaluation_count"] == 0
    assert p["examples_digest"] is None
    assert any(item["variant"].endswith("_examples") == (limit == "examples") for item in p["exclusions"])


@pytest.mark.parametrize(
    "bad",
    [
        {"provider": ""},
        {"model": None},
        {"api_name": "local"},
        {"api_key": "private"},
        {"max_tokens": 4},
        {"parameters": None},
        {"parameters": {"seed": 0}},
        {"parameters": {"top_p": 1}},
        {"parameters": {"temperature": True}},
        {"parameters": {"temperature": float("nan")}},
        {"parameters": {"temperature": 3}},
        {"parameters": {"timeout_seconds": 0}},
        {"parameters": {"timeout_seconds": float("inf")}},
        {"parameters": {"max_tokens": "3"}},
        {"parameters": {"max_tokens": True}},
        {"parameters": {"max_tokens": 0}},
    ],
)
def test_model_rejects_coercion_aliases_and_unapproved_parameters(bad):
    with pytest.raises(ValueError):
        effective_model_config({**MODEL, **bad})


def test_model_defaults_are_effective_and_digest_stable():
    args = selection()
    first = freeze_ablation(**args)["preview"]
    model = {**MODEL, "parameters": {"temperature": 0.7, "max_tokens": 1000}}
    args["config"]["model_config"] = model
    assert first["model_config"] == model and freeze_ablation(**args)["preview"] == first
    model["parameters"]["temperature"] = 0
    assert freeze_ablation(**args)["preview"]["digest"] != first["digest"]


def test_snapshot_finite_and_bounded_at_maximum_case_count():
    args = selection(1000)
    snapshot = freeze_ablation(**args)
    assert len(canonical_bytes(snapshot)) < 8 * 1024 * 1024
    assert snapshot["preview"]["evaluation_count"] == 800
    args["cases"][0]["inputs"]["q"] = float("nan")
    with pytest.raises(ValueError):
        freeze_ablation(**args)
    args["cases"][0]["inputs"]["q"] = "é" * (4 * 1024 * 1024)
    with pytest.raises(ValueError, match="experiment_too_large"):
        freeze_ablation(**args)


@pytest.mark.parametrize("field", ["inputs", "expected_outputs"])
def test_approval_binds_numeric_types_in_full_revision(field):
    args = selection()
    for case in args["cases"]:
        case[field]["metadata"] = 1.0
    first = freeze_ablation(**args)["preview"]
    args["cases"][first["example_ids"][0] - 1][field]["metadata"] = 1
    second = freeze_ablation(**args)["preview"]
    assert second["examples"] == first["examples"]
    assert second["examples_digest"] != first["examples_digest"]
    assert second["digest"] != first["digest"]


def test_native_numbers_and_ordered_nested_inputs_keep_their_real_requests():
    args = selection(4)
    values = [1.0, 1, {"z": 1, "a": 2}, {"a": 2, "z": 1}]
    for case, value in zip(args["cases"], values, strict=True):
        case["inputs"]["q"] = value
    snapshot = freeze_ablation(**args)
    assert snapshot["preview"]["eligible_count"] == 4
    for case in args["cases"]:
        request = verify_request(snapshot, case["id"], "original", args["original"], None)
        assert request["prompt"] == f"Assign {case['inputs']['q']}"


def test_conflicting_numeric_expectations_disqualify_the_whole_group():
    args = selection(2)
    for case, value in zip(args["cases"], [1, 1.0], strict=True):
        case["inputs"]["q"] = "same"
        case["expected_outputs"]["metadata"] = value
    assert freeze_ablation(**args)["preview"]["eligible_count"] == 0


@pytest.mark.parametrize(
    "incomplete",
    [
        {"source_case_id": 1},
        {"source_case_id": 1, "source_task_digests": ["0" * 64]},
        {"source_case_id": 1, "source_task_digest": None},
        {"source_task_digest": "0" * 64},
    ],
)
def test_incomplete_known_history_blocks_both_protocols(incomplete):
    args = selection()
    args["original"]["inherited_examples"] = [incomplete]
    with pytest.raises(IncompleteTrainingProvenance, match="provenance"):
        freeze_ablation(**args)
    with pytest.raises(IncompleteTrainingProvenance, match="provenance"):
        freeze_bootstrap(
            prompt=args["original"], signature=None, cases=args["cases"], actor="user", config={}, program_enabled=False
        )


@pytest.mark.parametrize("failing_role", ["original", "rewrite"])
def test_missing_variable_on_one_source_cannot_mask_clipping_on_the_other(failing_role):
    args = selection()
    args[failing_role].update(structured("x" * 100001))
    args["cases"][0]["inputs"].pop("q")
    preview = freeze_ablation(**args)["preview"]
    assert not preview["ready"] and preview["reason"] == "prompt_length_limit"
    assert preview["exclusions"] == [{"case_id": 1, "reason": "prompt_length_limit", "variant": failing_role}]


def test_structured_numeric_defaults_are_compared_as_rendered():
    args = selection()
    args["original"].update(structured(1.0))
    args["rewrite"].update(structured(1))
    args["cases"][0]["inputs"].pop("q")
    preview = freeze_ablation(**args)["preview"]
    assert preview["exclusions"] == [{"case_id": 1, "reason": "different_effective_inputs"}]


def test_paired_preview_checks_native_and_paired_forms_of_prior_task():
    args = selection()
    for case in args["cases"]:
        case["inputs"]["q"] = float(case["id"])
    demo = freeze_ablation(**args)["demonstrations"][0]
    paired = freeze_bootstrap(
        prompt={**args["original"], "inherited_examples": [{**demo, "source_case_id": 99}]},
        signature=None,
        cases=args["cases"],
        actor="user",
        config={},
        program_enabled=False,
    )
    assert paired["preview"]["exclusions"] == [{"case_id": demo["source_case_id"], "reason": "prior_demonstration"}]


def test_ablation_checks_legacy_normalized_training_evidence():
    args = selection()
    for case in args["cases"]:
        case["inputs"]["q"] = float(case["id"])
    paired = freeze_bootstrap(
        prompt=args["original"],
        signature=None,
        cases=args["cases"],
        actor="user",
        config={},
        program_enabled=False,
    )
    args["rewrite"]["inherited_examples"] = [{"source_case_id": 99, "source_task_digest": paired["task_digests"]["1"]}]
    assert freeze_ablation(**args)["preview"]["exclusions"] == [{"case_id": 1, "reason": "prior_demonstration"}]


def test_legacy_and_structured_controls_must_render_identical_module_settings():
    args = selection()
    args["rewrite"].update(structured())
    modules = [{"type": "instructions", "config": {"detail": "verbose"}}]
    args["original"]["modules_config"] = args["rewrite"]["modules_config"] = modules
    with pytest.raises(ValueError, match="modules"):
        freeze_ablation(**args)
    modules[0]["enabled"] = False
    assert freeze_ablation(**args)["preview"]["ready"]
