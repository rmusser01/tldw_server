# prompt_studio_optimization.py
# Optimization and job queue schemas for Prompt Studio

from collections.abc import Mapping
from datetime import datetime
from typing import Annotated, Any, Literal, Optional, Self

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from tldw_Server_API.app.core.Prompt_Management.optimization_model_config import (
    ACCEPTED_OPTIMIZATION_STRATEGIES,
    OPTIMIZATION_RUN_CONTROLS,
    normalize_durable_optimization_config,
    normalize_optimization_strategy,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.ablation_config import effective_model_config

from .prompt_studio_base import (
    DEFAULT_MAX_TEST_CASES,
    JobStatus,
    JobType,
    StandardResponse,
    TimestampMixin,
    UUIDMixin,
)

########################################################################################################################
# Optimization Schemas

DURABLE_OPTIMIZATION_STRATEGIES = ACCEPTED_OPTIMIZATION_STRATEGIES


class OptimizationTechnique(str):
    """Accepted optimization techniques."""

    MIPRO = "mipro"
    BOOTSTRAP = "bootstrap"
    ITERATIVE = "iterative"
    MCTS = "mcts"
    # Retain historical constants for import compatibility. Public request
    # schemas reject these unsupported strategies.
    HILL_CLIMBING = "hill_climbing"
    RANDOM_SEARCH = "random_search"
    GRID_SEARCH = "grid_search"
    BAYESIAN = "bayesian"
    BEAM_SEARCH = "beam_search"
    GREEDY = "greedy"
    SIMULATED_ANNEALING = "simulated_annealing"
    GENETIC = "genetic"
    HYPERPARAMETER = "hyperparameter"


class OptimizationConfig(BaseModel):
    """Configuration for optimization run"""
    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)

    optimizer_type: str = Field(..., description="Type of optimizer to use")
    max_iterations: int = Field(default=50, ge=1, le=500, description="Maximum iterations")
    target_metric: str = Field(..., description="Metric to optimize")
    target_value: Optional[float] = Field(None, strict=True, description="Target metric value to achieve")
    early_stopping: bool = Field(default=True, strict=True, description="Enable early stopping")
    early_stopping_patience: int = Field(
        default=5, ge=1, strict=True, description="Iterations without improvement before stopping"
    )
    temperature_range: list[float] = Field(default=[0.0, 1.0], description="Temperature range to explore")
    techniques_to_try: list[str] = Field(default=["cot", "few_shot"], description="Prompt techniques to try")
    models_to_test: Optional[list[str]] = Field(None, description="Models to test during optimization")
    budget_limit: Optional[float] = Field(None, ge=0.0, description="Maximum budget in dollars")
    llm_model_config: dict[str, Any] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("model_config", "model_configuration"),
        serialization_alias="model_config",
    )
    strategy_params: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional parameters for the selected strategy",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_durable_config(cls, value: Any) -> dict[str, Any]:
        return normalize_durable_optimization_config(
            value,
            reject_sensitive=True,
        )

    @field_validator("optimizer_type")
    @classmethod
    def validate_optimizer_type(cls, value: str) -> str:
        """Normalize accepted strategies and reject unknown values."""

        return normalize_optimization_strategy(value)

    @field_validator('temperature_range')
    @classmethod
    def validate_temperature_range(cls, v):
        if len(v) != 2 or v[0] >= v[1]:
            raise ValueError("temperature_range must be [min, max] where min < max")
        if v[0] < 0.0 or v[1] > 2.0:
            raise ValueError("temperature values must be between 0.0 and 2.0")
        return v

class BootstrapConfig(BaseModel):
    """Configuration for bootstrapping examples"""
    num_samples: int = Field(default=50, ge=10, le=1000, description="Number of samples to bootstrap")
    selection_method: str = Field(default="diverse", description="Selection method for examples")
    quality_threshold: float = Field(default=0.7, ge=0.0, le=1.0, description="Quality threshold for examples")
    max_examples_per_prompt: int = Field(default=5, ge=1, le=20, description="Max examples to include")

class OptimizationCreate(BaseModel):
    """Optimization creation request"""
    project_id: int
    initial_prompt_id: int
    optimization_config: OptimizationConfig
    bootstrap_config: Optional[BootstrapConfig] = None
    preview_digest: Optional[str] = Field(None, pattern=r"^[0-9a-f]{64}$")
    test_case_ids: Optional[list[int]] = Field(
        None,
        min_length=1,
        max_length=DEFAULT_MAX_TEST_CASES,
        description="Specific test cases to optimize against",
    )
    name: Optional[str] = Field(None, max_length=255, description="Optimization run name")
    description: Optional[str] = Field(None, max_length=1000, description="Optimization run description")

    @model_validator(mode="before")
    @classmethod
    def validate_control_placement(cls, value: Any) -> Any:
        """Catch misplaced controls before Pydantic discards unknown fields."""
        if isinstance(value, Mapping):
            for section in (value, value.get("bootstrap_config")):
                if isinstance(section, Mapping) and OPTIMIZATION_RUN_CONTROLS.intersection(section):
                    raise ValueError("Set optimization controls in optimization_config")
        return value

    @field_validator("test_case_ids")
    @classmethod
    def validate_unique_test_case_ids(
        cls,
        value: Optional[list[int]],
    ) -> Optional[list[int]]:
        if value is not None and len(value) != len(set(value)):
            raise ValueError("test_case_ids must be unique")
        return value


class BootstrapPreview(BaseModel):
    """Public counts, IDs and settings for a provider-free bootstrap preview."""

    protocol: str
    ready: bool
    digest: str
    raw_count: int
    eligible_count: int
    training_count: int
    held_out_count: int
    training_ids: list[int]
    held_out_ids: list[int]
    aliases: dict[str, list[int]]
    exclusions: list[dict[str, Any]]
    target_metric: str
    effective_model: dict[str, Any] = Field(alias="model_config")


class BootstrapPreviewResponse(StandardResponse):
    """OpenAPI envelope for the membership and digest returned by a preview."""

    data: BootstrapPreview


_StudioId = Annotated[int, Field(gt=0, le=2**63 - 1)]


class AblationPreviewRequest(BaseModel):
    """A single authorized pair of clean saved versions and a bounded case selection."""

    model_config = ConfigDict(strict=True, extra="forbid", serialize_by_alias=True)
    project_id: _StudioId
    initial_prompt_id: _StudioId
    rewrite_prompt_id: _StudioId
    test_case_ids: list[_StudioId] = Field(min_length=1, max_length=DEFAULT_MAX_TEST_CASES)
    max_examples: int = Field(default=3, ge=1, le=20)
    target_metric: Literal["aggregate_score"]
    effective_model: dict[str, Any] = Field(alias="model_config")

    @model_validator(mode="after")
    def check_selection(self) -> Self:
        """Normalize only the settings that the experiment actually sends."""
        if self.initial_prompt_id == self.rewrite_prompt_id or len(set(self.test_case_ids)) != len(self.test_case_ids):
            raise ValueError("Ablation requires distinct versions and unique cases")
        self.effective_model = effective_model_config(self.effective_model)
        return self


class AblationCreateRequest(AblationPreviewRequest):
    """One launch bound to both the split and explicit example approval."""

    preview_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    approved_examples_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class AblationPreview(BootstrapPreview):
    """Only information visible to the reviewer, excluding the execution snapshot."""

    protocol: Literal["studio_ablation_v1"]
    initial_prompt_id: int
    rewrite_prompt_id: int
    reason: str | None = None
    max_examples: int
    examples_digest: str | None
    example_ids: list[int]
    examples: list[dict[str, Any]]
    skipped_training: list[dict[str, Any]]
    evaluation_count: int


class AblationPreviewResponse(StandardResponse):
    """Review the split and proposed demonstrations without launching a job."""

    data: AblationPreview


class OptimizationResponse(TimestampMixin, UUIDMixin):
    """Optimization response model"""

    id: int
    project_id: int
    name: Optional[str] = None
    initial_prompt_id: int
    optimized_prompt_id: Optional[int]
    optimizer_type: str
    optimization_config: dict[str, Any]
    initial_metrics: Optional[dict[str, Any]]
    final_metrics: Optional[dict[str, Any]]
    improvement_percentage: Optional[float]
    iterations_completed: Optional[int]
    max_iterations: int
    bootstrap_samples: Optional[int]
    status: str
    error_message: Optional[str]
    total_tokens: Optional[int]
    total_cost: Optional[float]
    started_at: Optional[datetime]
    completed_at: Optional[datetime]

    model_config = ConfigDict(from_attributes=True)

class OptimizationStatusResponse(BaseModel):
    """Optimization status response"""
    optimization_id: int
    status: str
    progress: float = Field(ge=0.0, le=1.0, description="Progress percentage")
    current_iteration: int
    max_iterations: int
    current_best_metric: Optional[float] = None
    estimated_time_remaining: Optional[int] = Field(None, description="Estimated seconds remaining")
    current_step: Optional[str] = None

class OptimizationIteration(BaseModel):
    """Single iteration of optimization"""
    iteration_number: int
    prompt_variant: dict[str, Any]
    metrics: dict[str, float]
    tokens_used: int
    cost: float
    timestamp: datetime

class OptimizationHistory(BaseModel):
    """Optimization history"""
    optimization_id: int
    iterations: list[OptimizationIteration]
    best_iteration: int
    convergence_data: dict[str, Any]

########################################################################################################################
# Job Queue Schemas

class JobCreate(BaseModel):
    """Job creation request"""
    job_type: JobType
    entity_id: int = Field(..., description="ID of entity (evaluation, optimization, etc.)")
    priority: int = Field(default=5, ge=1, le=10, description="Job priority (1=lowest, 10=highest)")
    payload: dict[str, Any] = Field(..., description="Job-specific payload")
    max_retries: int = Field(default=3, ge=0, le=10, description="Maximum retry attempts")

class JobResponse(TimestampMixin, UUIDMixin):
    """Job response model"""
    id: int
    job_type: JobType
    entity_id: int
    priority: int
    status: JobStatus
    payload: dict[str, Any]
    result: Optional[dict[str, Any]]
    error_message: Optional[str]
    retry_count: int
    max_retries: int
    started_at: Optional[datetime]
    completed_at: Optional[datetime]

    model_config = ConfigDict(from_attributes=True)

class JobStatusResponse(BaseModel):
    """Job status response"""
    job_id: int
    status: JobStatus
    progress: Optional[float] = Field(None, ge=0.0, le=1.0)
    current_step: Optional[str] = None
    error_message: Optional[str] = None
    retry_count: int

class JobListResponse(BaseModel):
    """Job list response"""
    jobs: list[JobResponse]
    queued_count: int
    processing_count: int
    completed_count: int
    failed_count: int

class JobCancelRequest(BaseModel):
    """Job cancellation request"""
    reason: Optional[str] = Field(None, max_length=500, description="Cancellation reason")

########################################################################################################################
# Module Configuration Schemas

from enum import Enum


class ModuleType(str, Enum):
    """Available prompt modules"""
    CHAIN_OF_THOUGHT = "chain_of_thought"
    REACT = "react"
    PROGRAM_OF_THOUGHT = "program_of_thought"
    MULTI_CHAIN = "multi_chain"
    ROLE_PLAY = "role_play"
    STRUCTURED_OUTPUT = "structured_output"

class ModuleConfig(BaseModel):
    """Module configuration"""
    module_type: ModuleType
    enabled: bool = True
    parameters: dict[str, Any] = Field(default_factory=dict)
    priority: int = Field(default=5, ge=1, le=10)

class ModuleLibrary(BaseModel):
    """Available modules library"""
    modules: list[ModuleConfig]
    presets: dict[str, list[ModuleConfig]]

########################################################################################################################
# Cost Analysis Schemas

class CostEstimate(BaseModel):
    """Cost estimate for an operation"""
    estimated_tokens: int
    estimated_cost: float
    cost_breakdown: dict[str, float]
    model_pricing: dict[str, float]

class CostAnalysisRequest(BaseModel):
    """Request for cost analysis"""
    project_id: int
    prompt_id: Optional[int] = None
    test_case_ids: Optional[list[int]] = None
    model_name: str
    include_optimization: bool = Field(default=False)
    optimization_iterations: int = Field(default=50)

class CostAnalysisResponse(BaseModel):
    """Cost analysis response"""
    total_estimated_cost: float
    cost_per_test_case: float
    cost_per_optimization_iteration: Optional[float] = None
    recommendations: list[str]
    alternative_models: dict[str, float]
