"""Validated execution options for the three specialized benchmark file formats."""

from string import Formatter
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator

Grade = Literal["correct", "incorrect", "not_attempted"]
Weight = Annotated[float, Field(ge=0, le=1)]
Temperature = Annotated[float, Field(ge=0, le=2)]


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


def _check_template(template: str | None, fields: set[str]) -> str | None:
    """Recipes interpolate named text fields only."""
    if template is None:
        return None
    for _, field, spec, conversion in Formatter().parse(template):
        if field is not None and (field not in fields or spec or conversion):
            raise ValueError(f"expected placeholders from {', '.join(sorted(fields))}, got {field!r}")
    return template


class Generation(Options):
    max_tokens: PositiveInt | None = None
    temperature: Temperature | None = None
    top_p: Weight | None = None
    stop_sequences: list[str] = []


class QAGeneration(Generation):
    system_prompt: str | None = None
    prompt_template: str = "{question}"

    @field_validator("prompt_template")
    @classmethod
    def supported_fields(cls, value: str | None) -> str | None:
        return _check_template(value, {"question", "context", "category", "difficulty", "topic"})


class Sampling(Options):
    max_questions: PositiveInt | None = None
    random_sample: bool = False
    random_seed: int = 42
    stratified: bool = False


class CategorySampling(Sampling):
    questions_per_category: PositiveInt | None = None


class TopicSampling(Sampling):
    questions_per_topic: PositiveInt | None = None
    filter_topics: list[str] = []


class QAScoring(Options):
    scoring_method: Literal["exact_match", "contains", "similarity", "llm_judge"] = "llm_judge"
    case_sensitive: bool = False
    normalize_whitespace: bool = True
    required_keywords: list[str] = []
    similarity_threshold: Weight | None = None
    judge_model: str = "openai"
    judge_prompt_template: str | None = None

    @field_validator("judge_prompt_template")
    @classmethod
    def supported_fields(cls, value: str | None) -> str | None:
        return _check_template(value, {"question", "expected_answer", "model_answer"})


class SimpleQAParams(Options):
    grading_model: str = "openai"
    strict_grading: bool = True
    grading_temperature: Temperature = 0
    generation_params: Generation = Generation()
    prompt_template: str = "{question}"
    cot_prompt_template: str | None = None
    use_cot: bool = False

    @field_validator("prompt_template", "cot_prompt_template")
    @classmethod
    def supported_fields(cls, value: str | None) -> str | None:
        return _check_template(value, {"question"})

    @model_validator(mode="after")
    def selected_template_exists(self) -> Self:
        if self.use_cot and not self.cot_prompt_template:
            raise ValueError("evaluation_params.use_cot requires evaluation_params.cot_prompt_template")
        return self


class GradeWeights(Options):
    correct: Weight = 1
    incorrect: Weight = 0
    not_attempted: Weight = 0


class SimpleQAGrading(Options):
    categories: list[Grade] = ["correct", "incorrect", "not_attempted"]
    scoring: GradeWeights = GradeWeights()
    non_attempt_indicators: list[str] = []

    @field_validator("categories")
    @classmethod
    def native_grades(cls, value: list[Grade]) -> list[Grade]:
        if sorted(value) != ["correct", "incorrect", "not_attempted"]:
            raise ValueError("the SimpleQA grader requires correct, incorrect and not_attempted")
        return value


class QAOutput(Options):
    save_responses: bool = True
    include_metadata: bool = True
    output_fields: (
        list[
            Literal[
                "id",
                "question",
                "expected_answer",
                "model_answer",
                "category",
                "difficulty",
                "context",
                "score",
                "scoring_method",
                "explanation",
                "meets_threshold",
                "metadata",
            ]
        ]
        | None
    ) = None


class SimpleQAOutput(Options):
    save_per_question: bool = True
    include_explanations: bool = True
    output_fields: (
        list[
            Literal[
                "id",
                "question",
                "expected_answer",
                "model_answer",
                "topic",
                "score",
                "grade",
                "explanation",
                "metadata",
            ]
        ]
        | None
    ) = None


class QARecipe(Options):
    evaluation_params: QAScoring = QAScoring()
    categories_to_test: list[str] = []
    difficulty_levels: list[str] = []
    sampling: CategorySampling = CategorySampling()
    generation_params: QAGeneration = QAGeneration()
    output: QAOutput = QAOutput()


class SimpleQARecipe(Options):
    evaluation_params: SimpleQAParams = SimpleQAParams()
    topics: list[str] = []  # Descriptive catalog. sampling.filter_topics selects rows.
    grading: SimpleQAGrading = SimpleQAGrading()
    sampling: TopicSampling = TopicSampling()
    output: SimpleQAOutput = SimpleQAOutput()


class CaptureParams(Options):
    top_k: Annotated[int, Field(ge=1, le=20)] = 10
    max_tokens: PositiveInt = 1
    temperature: Temperature = 1
    capture_logprobs: Literal[True] = True


class WordBenchRecipe(Options):
    example_prompts: list[str] = []
    evaluation_params: CaptureParams = CaptureParams()
