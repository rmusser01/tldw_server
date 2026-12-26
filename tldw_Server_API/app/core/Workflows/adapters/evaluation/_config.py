"""Pydantic config models for evaluation adapters."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import AliasChoices, Field, model_validator

from tldw_Server_API.app.core.Workflows.adapters._base import BaseAdapterConfig


class EvaluationsConfig(BaseAdapterConfig):
    """Evaluation operations. Existing steps may use eval_type instead of action."""

    action: Literal["geval", "rag", "response_quality", "get_run", "list_runs"] = Field(
        "geval",
        validation_alias=AliasChoices("action", "eval_type"),
        description="Evaluate an answer or read the workflow owner's runs.",
    )
    input_text: str | None = Field(
        None, description="GEval source, RAG question or quality prompt, unless supplied explicitly."
    )
    response: str | None = Field(
        None,
        validation_alias=AliasChoices("response", "summary", "output_text"),
        description="Candidate answer (templated). Defaults to the previous step's text.",
    )
    context: str | None = Field(
        None,
        validation_alias=AliasChoices("context", "source_text"),
        description="GEval source or a single RAG context (templated).",
    )
    criteria: list[str] | str | None = Field(
        None,
        validation_alias=AliasChoices("criteria", "metrics"),
        description="GEval or RAG metrics, as a list or comma-separated names.",
    )
    question: str | None = Field(
        None, validation_alias=AliasChoices("question", "query"), description="RAG question (templated)."
    )
    retrieved_contexts: list[str] | None = Field(
        None,
        validation_alias=AliasChoices("retrieved_contexts", "contexts"),
        description="RAG contexts. Defaults to context or the previous step's documents.",
    )
    reference_answer: str | None = Field(
        None,
        validation_alias=AliasChoices("reference_answer", "ground_truth", "reference_text"),
        description="RAG ground truth (templated).",
    )
    prompt: str | None = Field(None, description="Original prompt for response quality (templated).")
    expected_format: str | None = Field(None, description="Expected format for response quality.")
    custom_criteria: dict[str, str] | None = Field(
        None,
        validation_alias=AliasChoices("custom_criteria", "rubric"),
        description="Additional response quality criteria keyed by name.",
    )
    api_name: str | None = Field(
        None,
        validation_alias=AliasChoices("api_name", "api_provider", "provider"),
        description="Evaluation provider (templated). Defaults to openai.",
    )
    model: str | None = Field(None, description="Evaluation model (templated).")
    threshold: float = Field(0.6, description="Minimum score to pass.")
    run_id: str | None = Field(None, description="Required for get_run.")
    eval_id: str | None = Field(None, description="Filter list_runs by evaluation ID.")
    status: str | None = Field(None, description="Filter list_runs by run status.")
    limit: int = Field(20, ge=1, description="Maximum number of runs to list.")

    @model_validator(mode="before")
    @classmethod
    def _omit_null_defaults(cls, data: Any) -> Any:
        """Old catalog exports include null fields alongside populated runtime aliases."""
        if isinstance(data, dict):
            return {key: value for key, value in data.items() if value is not None}
        return data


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

    @model_validator(mode="before")
    @classmethod
    def _omit_null_defaults(cls, data: Any) -> Any:
        """Omit explicit null fields emitted by catalog editors so defaults apply."""
        if isinstance(data, dict):
            return {key: value for key, value in data.items() if value is not None}
        return data


class ContextWindowCheckConfig(BaseAdapterConfig):
    """Config for context window check adapter."""

    text: str = Field(..., description="Text to check (templated)")
    model: str = Field("gpt-4", description="Model to check context window for")
    max_percentage: float = Field(
        90.0, ge=0, le=100, description="Maximum allowed context usage percentage"
    )
    reserve_tokens: int = Field(0, ge=0, description="Minimum tokens to reserve for the response")
    encoding: str | None = Field(None, description="Specific tiktoken encoding to use")

    @model_validator(mode="before")
    @classmethod
    def _omit_null_defaults(cls, data: Any) -> Any:
        """Omit explicit null fields and normalize blank editor encoding/model strings."""
        if isinstance(data, dict):
            cleaned = {key: value for key, value in data.items() if value is not None}
            for key in ("encoding", "model"):
                val = cleaned.get(key)
                if isinstance(val, str):
                    stripped = val.strip()
                    if not stripped:
                        cleaned.pop(key, None)
                    else:
                        cleaned[key] = stripped
            return cleaned
        return data
