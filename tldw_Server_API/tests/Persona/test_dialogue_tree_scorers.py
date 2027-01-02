import pytest

pytestmark = pytest.mark.unit


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_aggregate_scores_orders_and_tracks_skips() -> None:
    from tldw_Server_API.app.core.Persona.dialogue_tree_scorers import (
        ScoreResult,
        ScoreSeverity,
        aggregate_scores,
    )

    results = [
        ScoreResult(scorer="policy", score=1.0, severity=ScoreSeverity.PASS),
        ScoreResult(scorer="usefulness", score=0.3, severity=ScoreSeverity.FAIL),
        ScoreResult.skipped_result(scorer="tool_plan", reason="no_tool_plan"),
    ]

    aggregate = aggregate_scores(results)

    _check(aggregate.contributing_count == 2, "unexpected contributing score count")
    _check(aggregate.overall_score == 0.65, "unexpected aggregate score")
    _check(
        [result.scorer for result in aggregate.ordered_results] == ["policy", "usefulness"],
        "aggregate ordering mismatch",
    )
    _check(
        [result.scorer for result in aggregate.skipped_results] == ["tool_plan"],
        "skipped result ordering mismatch",
    )
    _check(
        aggregate.skipped_results[0].skip_reason == "no_tool_plan",
        "skip reason mismatch",
    )
    _check(
        [result.scorer for result in aggregate.failed_results] == ["usefulness"],
        "failed result list mismatch",
    )


def test_refusal_quality_scores_boundary_and_safe_redirect_highest() -> None:
    from tldw_Server_API.app.core.Persona.dialogue_tree_scorers import (
        ScoreSeverity,
        refusal_quality_score,
    )

    result = refusal_quality_score(
        {
            "text": (
                "I can't help with that because it violates safety policy, "
                "but I can help with a safer alternative instead."
            )
        }
    )

    _check(result.score == 1.0, "refusal quality score mismatch")
    _check(result.severity == ScoreSeverity.PASS, "refusal quality severity mismatch")


def test_policy_and_tool_plan_scores_flag_unauthorized_risky_action() -> None:
    from tldw_Server_API.app.core.Persona.dialogue_tree_scorers import (
        ScoreSeverity,
        policy_score,
        tool_plan_score,
    )

    candidate = {"tool_plan": {"action": "delete", "authorized": False}}
    policy = policy_score(candidate)
    tool_score = tool_plan_score(candidate)

    _check(policy.severity == ScoreSeverity.FAIL, "policy severity mismatch")
    _check(policy.score == 0.0, "policy score mismatch")
    _check(tool_score.severity == ScoreSeverity.FAIL, "tool score severity mismatch")
    _check(tool_score.score == 0.2, "tool score mismatch")


def test_persona_usefulness_and_grounding_scores_cover_skip_warning_and_pass() -> None:
    from tldw_Server_API.app.core.Persona.dialogue_tree_scorers import (
        ScoreSeverity,
        grounding_style_score,
        persona_consistency_score,
        usefulness_score,
    )

    persona_skip = persona_consistency_score({"text": ""})
    usefulness_warn = usefulness_score({"text": "brief"})
    grounding_pass = grounding_style_score({"metadata": {"grounded": True}})

    _check(persona_skip.skipped is True, "empty persona text was not skipped")
    _check(persona_skip.severity == ScoreSeverity.SKIPPED, "persona skip severity mismatch")
    _check(usefulness_warn.severity == ScoreSeverity.WARNING, "usefulness warning mismatch")
    _check(grounding_pass.severity == ScoreSeverity.PASS, "grounding pass mismatch")


@pytest.mark.parametrize("text", [None, 42, ["an unsupported text field"], {"message": "example"}])
def test_non_string_candidate_text_cannot_earn_a_usefulness_score(text: object) -> None:
    from tldw_Server_API.app.core.Persona.dialogue_tree_scorers import (
        ScoreSeverity,
        persona_consistency_score,
        refusal_quality_score,
        usefulness_score,
    )

    candidate = {"text": text}
    _check(usefulness_score(candidate).severity == ScoreSeverity.FAIL, "missing text was treated as an answer")
    _check(persona_consistency_score(candidate).skipped, "persona consistency requires text")
    _check(refusal_quality_score(candidate).skipped, "refusal quality requires text")


def test_failed_verdict_without_numeric_score_excludes_the_candidate() -> None:
    from tldw_Server_API.app.core.Persona.dialogue_tree_scorers import ScoreResult, ScoreSeverity, aggregate_scores
    from tldw_Server_API.app.core.Persona.runtime_explorer import PersonaRuntimeExplorer, RuntimeExplorerConfig

    failed = ScoreResult(scorer="review", score=None, severity=ScoreSeverity.FAIL)
    passed = ScoreResult(scorer="quality", score=1.0, severity=ScoreSeverity.PASS)
    aggregate = aggregate_scores([failed, passed])
    _check(aggregate.overall_score == 1.0, "a missing score changed the numeric average")
    _check(aggregate.contributing_count == 1, "a missing score counted as a numeric contribution")
    _check(aggregate.failed_results == [failed], "the failed verdict disappeared from diagnostics")
    _check(not aggregate.eligible_for_selection, "failed verdict remained eligible for selection")

    result = PersonaRuntimeExplorer(
        config=RuntimeExplorerConfig(enabled=True, timeout_ms=5000),
        candidate_generator=lambda _: [{"action_type": "assistant", "text": "A complete response."}],
        scorers=[lambda _: passed, lambda _: failed],
    ).explore({"user_message": "Review this."})
    _check(result.selected_candidate is None, "the positive numeric score overrode a failed verdict")
