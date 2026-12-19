"""VN choice identity rules at model, scripted boundary and historical selection time."""

import pytest

from tldw_Server_API.app.core.VN_Play.errors import VNPlayTurnError
from tldw_Server_API.app.core.VN_Play.models import TurnResult
from tldw_Server_API.app.core.VN_Play.parser import VNPlayParseError, coerce_turn_result, parse_model_turn
from tldw_Server_API.app.core.VN_Play.script_runtime import _execute_script_program
from tldw_Server_API.app.core.VN_Play.service import _selected_visible_choice


def test_story_reserves_explicit_ids_before_allocating_positional_ids() -> None:
    raw = [
        {"text": "First"},
        {"id": "choice-1", "text": "Second"},
        {"text": "Third"},
        {"key": "choice-5", "text": "Fourth"},
    ]
    turn = parse_model_turn({"narration": "A fork.", "choices": raw}, mode="story").to_turn_result()
    ids = [choice["id"] for choice in turn.choices]
    assert ids[1:] == ["choice-1", "choice-3", "choice-5"]
    assert len(set(ids)) == len(raw)
    state = {"visible_choices": turn.choices}
    for choice_id, original in zip(ids, raw, strict=True):
        assert _selected_visible_choice(state, choice_id)["text"] == original["text"]


def test_story_rejects_repeated_explicit_ids_and_aliases() -> None:
    choices = [{"id": " go ", "text": "A"}, {"key": "go", "text": "B"}]
    with pytest.raises(VNPlayParseError, match="duplicate_choice_id"):
        parse_model_turn({"narration": "A fork.", "choices": choices}, mode="story")


@pytest.mark.parametrize("invalid", [{"id": "go"}, {}, {"id": "  "}])
def test_normalized_adapter_cannot_present_invalid_choice_ids(invalid) -> None:
    choices = [{"id": "go", "text": "One"}, {**invalid, "text": "Two"}]
    with pytest.raises(VNPlayParseError):
        coerce_turn_result(TurnResult(narrative_text="A fork.", choices=choices))


def _run(program, position=None, choice_id=None):
    return _execute_script_program(program, position or {}, choice_id=choice_id, seed=None)


def _program(choices):
    return {
        "entry_label": "start",
        "labels": {
            "start": [{"op": "choice", "choices": choices}],
            "left": [{"op": "narrate", "text": "Left"}, {"op": "end"}],
            "right": [{"op": "narrate", "text": "Right"}, {"op": "end"}],
        },
    }


@pytest.mark.parametrize("invalid", [{"id": "go"}, {"id": " go "}, {}, {"id": "  "}, {"id": 3}])
def test_old_script_with_invalid_ids_cannot_present_a_partial_menu(invalid) -> None:
    program = _program([{"id": "go", "target": "left"}, {**invalid, "target": "right"}])
    with pytest.raises(VNPlayTurnError, match="invalid_choice_id"):
        _run(program)


def test_script_each_choice_reaches_its_exact_label_after_resume() -> None:
    program = _program([{"id": "one", "target": "left"}, {"id": "two", "target": "right"}])
    boundary = _run(program)
    assert [choice["id"] for choice in boundary["visible_choices"]] == ["one", "two"]
    for choice_id, expected in [("one", "Left"), ("two", "Right")]:
        assert _run(program, boundary["position"], choice_id)["narrative_text"] == expected


@pytest.mark.parametrize("invalid", ["same", "None", " "])
def test_historical_duplicate_or_missing_id_cannot_select_a_branch(invalid) -> None:
    choices = [
        {"id": "same", "target": "left"},
        {"id": "same", "target": "right"},
        {"target": "left"},
        {"id": " ", "target": "left"},
        {"id": "choice-1", "target": "right"},
    ]
    with pytest.raises(VNPlayTurnError, match="invalid_choice_id"):
        _selected_visible_choice({"visible_choices": choices}, invalid)
    with pytest.raises(VNPlayTurnError, match="invalid_choice_id"):
        _run(_program([]), {"waiting_choices": choices}, invalid)
    assert _run(_program([]), {"waiting_choices": choices}, "choice-1")["narrative_text"] == "Right"


@pytest.mark.parametrize(("score", "expected"), [(1, ""), (2, "Pass"), (3.5, "Pass"), (4, ""), (5, "Pass")])
def test_script_nested_numeric_conditions_at_choice_boundary(score, expected) -> None:
    condition = {
        "all": [
            {"var": "score", "op": "gte", "value": 2},
            {
                "any": [
                    {"var": "score", "op": "lt", "value": 4},
                    {"not": {"var": "score", "op": "lte", "value": 4}},
                ]
            },
        ]
    }
    program = _program([{"id": "one", "target": "left"}])
    program["labels"]["start"].insert(0, {"op": "narrate", "text": "Pass", "if": condition})
    result = _run(program, {"variables": {"score": score}})
    assert result["narrative_text"] == expected
    assert result["visible_choices"][0]["id"] == "one"
