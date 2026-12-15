"""Quiz grading through the workflow adapter registry."""

import asyncio
import sys
from datetime import timedelta
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Workflows.adapters import get_adapter


async def grade(config: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Grade using the same registered adapter selected by the workflow engine."""
    return await get_adapter("quiz_evaluate")(config, context or {})


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["user_answers", "answers"])
@pytest.mark.parametrize("explicit", [False, True])
async def test_positional_and_id_based_answers_grade_the_same_questions(field, explicit):
    questions = [{"id": "first", "correct_answer": "A"}, {"id": "second", "correct_answer": "B"}]
    answers = [{"question_id": "second", "user_answer": "B"}, {"question_id": "first", "user_answer": "A"}]
    result = await grade({field: answers if explicit else ["A", "B"]}, {"last": {"questions": questions}})
    assert result["score"] == 100  # nosec B101
    assert [row["question_id"] for row in result["results"]] == ["first", "second"]  # nosec B101


@pytest.mark.asyncio
async def test_empty_canonical_answers_override_legacy_and_missing_keys_cannot_score():
    result = await grade(
        {
            "questions": [{"id": 0, "correct_answer": "A"}, {"id": 1}, {"id": 2, "correct_answer": ""}],
            "user_answers": [],
            "answers": ["A", None, ""],
            "provide_feedback": True,
        }
    )
    assert result["points_earned"] == 0 and not result["passed"]  # nosec B101
    assert [row["feedback"] for row in result["results"]] == [  # nosec B101
        "Unanswered.",
        "Missing answer key.",
        "Missing answer key.",
    ]


@pytest.mark.asyncio
async def test_explicit_ids_and_positions_do_not_collide_and_false_values_are_answers():
    result = await grade(
        {
            "questions": [
                {"id": 1, "question_type": "true_false", "correct_answer": False},
                {"id": 7, "correct_answer": 0},
            ],
            "user_answers": [False, {"question_id": 7, "user_answer": 0}],
        }
    )
    assert result["points_earned"] == 2  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scoring", "earned", "possible", "score", "feedback"),
    [
        ("binary", [0, 1, 0], 3, 33.33, "Incorrect."),
        ("weighted", [0, 2, 0], 8, 25.0, "Incorrect."),
        ("partial", [2, 2, 1], 8, 62.5, "Partially correct."),
    ],
)
async def test_declared_scoring_modes_and_opt_in_feedback(scoring, earned, possible, score, feedback):
    config = {
        "questions": [
            {"id": "set", "question_type": "multi_select", "correct_answer": ["A", "B"], "points": 4},
            {"id": "choice", "correct_answer": "yes", "points": 2},
            {"id": "pairs", "question_type": "matching", "correct_answer": {"a": 1, "b": 2}, "points": 2},
        ],
        "user_answers": [["A"], "yes", {"a": 1, "b": 0}],
        "scoring": scoring,
        "passing_score": 60,
    }
    result = await grade(config)
    assert [row["points"] for row in result["results"]] == earned  # nosec B101
    assert (result["points_possible"], result["score"], result["passed"]) == (possible, score, score >= 60)  # nosec B101
    assert all("feedback" not in row for row in result["results"])  # nosec B101
    explained = await grade({**config, "provide_feedback": True})
    assert [row["feedback"] for row in explained["results"]] == [feedback, "Correct.", feedback]  # nosec B101


@pytest.mark.asyncio
async def test_partial_credit_counts_unique_choices_and_charges_for_extra_answers():
    result = await grade(
        {
            "questions": [{"id": "labels", "question_type": "multi_select", "correct_answer": ["A", "B"], "points": 3}],
            "user_answers": [["A", "B", "B", "extra"]],
            "scoring": "partial",
        }
    )
    (row,) = result["results"]
    assert (result["score"], row["points"], row["is_correct"]) == (66.67, 2, False)  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("scoring", ["weighted", "partial"])
async def test_matching_questions_do_not_award_credit_for_empty_pairs(scoring):
    result = await grade(
        {
            "questions": [{"question_type": "matching", "correct_answer": {"a": None, "b": "blue"}}],
            "user_answers": [{"a": None, "b": "blue"}],
            "scoring": scoring,
        }
    )
    assert result["score"] == (50 if scoring == "partial" else 0)  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("question_type", ["multi_select", "matching"])
async def test_existing_scalar_question_values_remain_gradeable(question_type):
    result = await grade(
        {
            "questions": [{"question_type": question_type, "correct_answer": "A,B"}],
            "answers": ["a,b"],
        }
    )
    assert result["score"] == 100  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("scoring", ["binary", "weighted", "partial"])
@pytest.mark.parametrize(("question_type", "collection"), [("multi_select", ["A", "B"]), ("matching", {"a": "A"})])
async def test_collection_answers_cannot_be_substituted_with_text(scoring, question_type, collection):
    text = str(collection)
    result = await grade(
        {
            "questions": [
                {"question_type": question_type, "correct_answer": collection},
                {"question_type": question_type, "correct_answer": text},
            ],
            "user_answers": [text, collection],
            "scoring": scoring,
        }
    )
    assert [row["points"] for row in result["results"]] == [0, 0]  # nosec B101


@pytest.mark.asyncio
async def test_positional_matching_answers_can_include_a_question_id_label():
    result = await grade(
        {
            "questions": [{"id": "pairs", "question_type": "matching", "correct_answer": {"question_id": "Rome"}}],
            "user_answers": [{"question_id": "Rome"}],
        }
    )
    assert result["score"] == 100  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"scoring": "unknown"}, "invalid_quiz_config"),
        ({"user_answers": "{{ inputs.unresolved }}"}, "invalid_quiz_config"),
        ({"passing_score": 101}, "invalid_quiz_config"),
        ({"questions": [{"correct_answer": "A", "points": -2}]}, "invalid_quiz_points"),
        (
            {"questions": [{"points": weight} for weight in (int(sys.float_info.max), int(sys.float_info.max), 0.5)]},
            "invalid_quiz_points",
        ),
    ],
)
async def test_invalid_grading_options_do_not_produce_a_grade(settings, error):
    result = await grade({"questions": [{"correct_answer": "A"}], "user_answers": ["A"], **settings})
    assert result == {"error": error, "score": 0, "results": []}  # nosec B101


# The first integer draw discovers constants across all modules loaded by the mounted API.
@settings(deadline=timedelta(seconds=5))
@given(
    expected=st.sets(st.sampled_from(("A", "B", "C")), min_size=1),
    submitted=st.lists(st.sampled_from(("A", "B", "C", "D")), max_size=8),
)
def test_partial_selection_points_stay_bounded(expected, submitted):
    result = asyncio.run(
        grade(
            {
                "questions": [{"question_type": "multi_select", "correct_answer": sorted(expected), "points": 3}],
                "user_answers": [submitted],
                "scoring": "partial",
            }
        )
    )
    (row,) = result["results"]
    assert 0 <= row["points"] <= result["points_possible"] == 3  # nosec B101
    assert row["is_correct"] == (expected == set(submitted))  # nosec B101
