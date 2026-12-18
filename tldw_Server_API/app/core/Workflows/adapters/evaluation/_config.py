"""Pydantic config models for evaluation adapters."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import AliasChoices, Field

from tldw_Server_API.app.core.Workflows.adapters._base import BaseAdapterConfig


class EvaluationsConfig(BaseAdapterConfig):
    """Config for evaluations adapter."""

    eval_type: Literal["geval", "rag", "llm_judge", "custom"] = Field(
        "geval", description="Evaluation type"
    )
    input_text: str | None = Field(None, description="Input/query text (templated)")
    output_text: str | None = Field(None, description="Model output text (templated)")
    reference_text: str | None = Field(None, description="Reference/expected text")
    context: str | None = Field(None, description="Context for RAG evaluation")
    criteria: list[str] | None = Field(
        None, description="Evaluation criteria (relevance, coherence, etc.)"
    )
    provider: str | None = Field(None, description="LLM provider for evaluation")
    model: str | None = Field(None, description="Model for evaluation")
    rubric: dict[str, Any] | None = Field(None, description="Custom evaluation rubric")


_QuizInputTemplate = Annotated[str, Field(pattern=r"^\s*\{\{[\s\S]+\}\}\s*$")]


class QuizGradingOptions(BaseAdapterConfig):
    """Answer and scoring fields consumed after workflow templates resolve."""

    user_answers: list[Any] | _QuizInputTemplate = Field(
        default_factory=list,
        validation_alias=AliasChoices("user_answers", "answers"),
        description=(
            "Answers in question order, or records with question_id and user_answer. "
            "Accepts the legacy answers alias. An explicit user_answers list takes precedence."
        ),
    )
    scoring: Literal["binary", "partial", "weighted"] = Field(
        "weighted",
        description=(
            "Binary counts each question equally. Weighted uses question points. "
            "Partial awards proportional points for multi_select and matching."
        ),
    )
    passing_score: float = Field(70, ge=0, le=100, description="Percentage required to pass")
    provide_feedback: bool = Field(False, description="Include a local grading explanation for each answer")


class QuizEvaluateConfig(QuizGradingOptions):
    """Published configuration for the quiz evaluation adapter."""

    questions: list[dict[str, Any]] | _QuizInputTemplate = Field(
        default_factory=list,
        description="Questions with correct_answer. Defaults to the preceding step's questions.",
    )
    provider: str | None = Field(None, description="Legacy provider hint. Quiz grading runs locally.")
    model: str | None = Field(None, description="Legacy model hint. Quiz grading runs locally.")


class EvalReadabilityConfig(BaseAdapterConfig):
    """Config for readability evaluation adapter."""

    text: str = Field(..., description="Text to evaluate (templated)")
    metrics: list[Literal["flesch_kincaid", "gunning_fog", "smog", "coleman_liau", "ari", "dale_chall"]] = Field(
        ["flesch_kincaid", "gunning_fog"], description="Readability metrics to compute"
    )
    target_grade_level: int | None = Field(
        None, ge=1, le=20, description="Maximum Flesch-Kincaid grade level (inclusive)"
    )


class ContextWindowCheckConfig(BaseAdapterConfig):
    """Config for context window check adapter."""

    text: str = Field(..., description="Text to check (templated)")
    model: str = Field("gpt-4", description="Model to check context window for")
    max_percentage: float = Field(
        90.0, ge=0, le=100, description="Maximum allowed context usage percentage"
    )
    reserve_tokens: int = Field(0, ge=0, description="Minimum tokens to reserve for the response")
    encoding: str | None = Field(None, description="Specific tiktoken encoding to use")
