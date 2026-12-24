"""Held-out bootstrap partitions effective requests and scores complete pairs only."""

from copy import deepcopy

import pytest


def case(i, q, answer="Unassigned", **extra):
    return {
        "id": i,
        "project_id": 9,
        "inputs": {"q": q, "row_id": i},
        "expected_outputs": {"response": answer},
        **extra,
    }


def snapshot(rows, **prompt):
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.bootstrap_holdout import freeze_bootstrap

    return freeze_bootstrap(
        prompt={"id": 7, "project_id": 9, "user_prompt": "Review {{q}}", **prompt},
        signature=None,
        cases=rows,
        actor="user",
        config={"model_config": {"provider": "local", "model": "demo"}},
        program_enabled=False,
    )


def test_rendered_duplicates_and_conflicts():
    rows = [case(i, "same") for i in (3, 1, 2)]
    preview = snapshot(rows)["preview"]
    assert not preview["ready"]
    assert preview["eligible_count"] == 1
    assert preview["aliases"] == {"1": [2, 3]}
    rows[0]["expected_outputs"]["response"] = "Sam"
    preview = snapshot(rows)["preview"]
    assert preview["eligible_count"] == 0
    assert {item["reason"] for item in preview["exclusions"]} == {"conflicting_contracts"}


def test_split_stable_binds_raw_inputs_and_excludes_manual_and_render_failure():
    rows = [case(i, str(i)) for i in range(1, 7)] + [
        case(7, "manual", grading_mode="human_review"),
        case(8, ""),
    ]
    preview = snapshot(rows)["preview"]
    assert preview["ready"] and len(preview["held_out_ids"]) == 2
    assert preview["training_count"] == len(preview["training_ids"]) == 4
    assert preview["held_out_count"] == len(preview["held_out_ids"])
    assert not set(preview["training_ids"]) & set(preview["held_out_ids"])
    assert {item["case_id"] for item in preview["exclusions"]} == {7, 8}
    assert snapshot(rows[::-1])["preview"] == preview
    changed = deepcopy(rows)
    changed[0]["inputs"]["row_id"] = 99
    assert snapshot(changed)["preview"]["digest"] != preview["digest"]
    assert snapshot(changed)["preview"]["held_out_ids"] == preview["held_out_ids"]


def test_inherited_training_cases_and_new_ids_for_the_same_task_are_excluded():
    # The original training row may have been edited or removed from the new selection.
    training = snapshot([case(12, "seen")])
    example = {
        "source_case_id": 12,
        "source_task_digest": training["task_digests"]["12"],
        "inputs": {"messages": training["messages"]["12"]},
        "outputs": {"response": "Unassigned"},
    }
    rows = [case(12, "edited"), case(31, "seen"), case(33, "new")]
    preview = snapshot(rows, few_shot_examples=[example])["preview"]
    assert preview["exclusions"] == [
        {"case_id": 12, "reason": "prior_demonstration"},
        {"case_id": 31, "reason": "prior_demonstration"},
    ]
    assert preview["eligible_count"] == 1 and not preview["ready"]


def test_paired_report_counts_only_complete_evidence():
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.comparison_scores import held_out_report, side_outcome

    snap = snapshot([case(i, str(i)) for i in range(6)])
    left, right = snap["preview"]["held_out_ids"]

    def grade(value):
        return side_outcome({"success": True, "scores": {"aggregate_score": value}})

    wrong_program = side_outcome(
        {"success": False, "program_eval": {"metrics": {"mode": "sandbox"}}, "scores": {"aggregate_score": 0}}
    )
    assert wrong_program == {"outcome": "graded", "score": 0, "reason": None, "run_id": None}
    sides = {
        str(left): {"baseline": grade(1), "candidate": grade(1)},
        str(right): {"baseline": wrong_program, "candidate": grade(1)},
    }
    report = held_out_report(snap, sides, candidate_id=99)
    assert (report["gained"], report["unchanged"], report["graded_pair_count"]) == (1, 1, 2)
    assert report["recommended_prompt_id"] == 99
    sides[str(right)] = {"baseline": side_outcome({"actual": {"error_code": "timeout"}})}
    report = held_out_report(snap, sides, candidate_id=99, reason="cancelled")
    assert (report["incomplete"], report["failed_side_count"], report["not_run_side_count"]) == (1, 1, 1)
    assert report["baseline_mean"] is None and report["candidate_mean"] is None
    assert report["recommended_prompt_id"] == 7


def test_structured_role_order_signature_and_json_object_key_participate_in_split():
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.bootstrap_holdout import freeze_bootstrap
    from tldw_Server_API.tests.prompt_studio.unit.test_prompt_executor_structured import _make_prompt_definition_payload

    definition = _make_prompt_definition_payload()
    rows = [case(i, str(i), inputs={"input": {"a": i, "z": "end"}}) for i in range(6)]
    kwargs = {
        "prompt": {"id": 7, "project_id": 9, "prompt_format": "structured", "prompt_definition": definition},
        "signature": {"output_schema": [{"name": "owner"}]},
        "actor": "7",
        "config": {},
        "program_enabled": False,
    }
    initial = freeze_bootstrap(cases=rows, **kwargs)
    for row in rows:
        row["inputs"]["input"] = dict(reversed(list(row["inputs"]["input"].items())))
    assert freeze_bootstrap(cases=rows, **kwargs) == initial
    definition["blocks"][0]["role"] = "assistant"
    roles = freeze_bootstrap(cases=rows, **kwargs)
    assert roles["preview"]["digest"] != initial["preview"]["digest"]
    assert roles["messages"]["0"][0]["role"] == "assistant"


def test_disabled_program_evaluation_and_unsupported_metric_are_visible_exclusions():
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.bootstrap_holdout import freeze_bootstrap

    rows = [case(i, str(i), expected_outputs={"runner": "python", "objective": "maximize"}) for i in range(3)]
    assert {item["reason"] for item in snapshot(rows)["preview"]["exclusions"]} == {"program_evaluation_disabled"}
    result = freeze_bootstrap(
        prompt={"id": 2, "project_id": 9, "user_prompt": "{{q}}"},
        signature=None,
        actor="7",
        config={"target_metric": "unavailable_metric"},
        cases=[case(i, str(i)) for i in range(4)],
        program_enabled=False,
    )
    assert not result["preview"]["ready"]
    assert {item["reason"] for item in result["preview"]["exclusions"]} == {"unsupported_metric"}


@pytest.mark.parametrize("baseline,candidate,reason", [(1, 1, "tie"), (1, 0, "candidate_regressed")])
def test_complete_tie_or_loss_keeps_original(baseline, candidate, reason):
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.comparison_scores import held_out_report, side_outcome

    snap = snapshot([case(i, str(i)) for i in range(6)])

    def grade(score):
        return side_outcome({"success": True, "scores": {"aggregate_score": score}})

    sides = {
        str(i): {"baseline": grade(baseline), "candidate": grade(candidate)} for i in snap["preview"]["held_out_ids"]
    }
    result = held_out_report(snap, sides, candidate_id=99)
    assert result["decision_reason"] == reason
    assert result["recommended_prompt_id"] == snap["prompt"]["id"]


def test_python_grading_limits_are_frozen_and_bound_to_preview(monkeypatch):
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.bootstrap_holdout import freeze_bootstrap

    kwargs = {
        "prompt": {"id": 7, "project_id": 9, "user_prompt": "Solve {{q}}"},
        "signature": None,
        "actor": "7",
        "config": {},
        "program_enabled": True,
        "cases": [case(i, str(i), expected_outputs={"runner": "python", "objective": "maximize"}) for i in range(3)],
    }
    monkeypatch.setenv("PROMPT_STUDIO_CODE_EVAL_TIMEOUT_MS", "1500")
    first = freeze_bootstrap(**kwargs)
    monkeypatch.setenv("PROMPT_STUDIO_CODE_EVAL_TIMEOUT_MS", "2500")
    second = freeze_bootstrap(**kwargs)
    assert first["program_settings"]["timeout_seconds"] == 1.5
    assert first["preview"]["digest"] != second["preview"]["digest"]
