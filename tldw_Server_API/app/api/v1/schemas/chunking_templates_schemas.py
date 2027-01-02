# chunking_templates_schemas.py
"""
Pydantic schemas for chunking template API endpoints.
"""

import json
from datetime import datetime
from typing import Annotated, Any, Optional
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    TypeAdapter,
    field_validator,
    model_validator,
    with_config,
)
from typing_extensions import NotRequired, Required, TypedDict

from tldw_Server_API.app.core.Chunking.chunker import Chunker
from tldw_Server_API.app.core.Chunking.regex_safety import check_pattern, compile_flags, warn_ambiguity
from tldw_Server_API.app.core.Chunking.templates import (
    ChunkingTemplate,
    PostprocessingOperation,
    PreprocessingOperation,
    TemplateStage,
    normalize_stage_operation,
    resolve_chunk_options,
)
from tldw_Server_API.app.core.Metrics import increment_counter


class ChunkingTemplateBase(BaseModel):
    """Base schema for chunking template data."""
    name: str = Field(..., description="Template name (must be unique)")
    description: Optional[str] = Field(None, description="Template description")
    tags: Optional[list[str]] = Field(default_factory=list, description="Tags for categorization")


def _checked_pattern(pattern: str, *, max_len: int, reason: str) -> str:
    """Apply the runtime regex safeguards and retain rejection metrics."""
    error = check_pattern(pattern, max_len=max_len)
    if error:
        increment_counter("chunking_templates_regex_reject_total", labels={"reason": reason})
        raise ValueError(error)
    return pattern


def _boundary_flags(flags: str) -> str:
    """Reject unsupported flags before a boundary rule can be saved."""
    _, error = compile_flags(flags)
    if error:
        increment_counter("chunking_templates_regex_reject_total", labels={"reason": "flags"})
        raise ValueError(error)
    return flags


def _chunking_method(method: str) -> str:
    """Resolve method spellings accepted by the runtime against its strategy registry."""
    normalized = Chunker._normalize_method_argument(method)
    methods = Chunker().get_available_methods()
    if normalized not in methods:
        raise ValueError(f"Unknown chunking method '{method}'. Valid methods: {', '.join(methods)}")
    return normalized


ClassifierPattern = Annotated[str, AfterValidator(lambda p: _checked_pattern(p, max_len=128, reason="classifier"))]
BoundaryPattern = Annotated[str, AfterValidator(lambda p: _checked_pattern(p, max_len=256, reason="safety_check"))]


@with_config(ConfigDict(extra="forbid"))
class TemplateClassifierConfig(TypedDict, total=False):
    """Metadata matching rules supported at either classifier location."""
    media_types: list[str]
    filename_regex: ClassifierPattern | None
    title_regex: ClassifierPattern | None
    url_regex: ClassifierPattern | None
    tags: Any
    min_score: Annotated[float, Field(strict=True, ge=0, le=1)]
    priority: StrictInt


@with_config(ConfigDict(extra="allow"))
class BoundaryRule(TypedDict):
    """A boundary can carry additional metadata used by the hierarchical chunker."""
    pattern: BoundaryPattern
    flags: NotRequired[Annotated[str, AfterValidator(_boundary_flags)]]


@with_config(ConfigDict(extra="allow"))
class HierarchicalTemplate(TypedDict, total=False):
    """Bound the number of regex rules evaluated per document."""
    boundaries: Annotated[list[BoundaryRule], Field(max_length=20)]


@with_config(ConfigDict(extra="allow"))
class ChunkingOptions(TypedDict, total=False):
    """Validate template directives while retaining strategy-specific options."""
    hierarchical: StrictBool
    hierarchical_template: HierarchicalTemplate
    classifier: TemplateClassifierConfig | None


@with_config(ConfigDict(extra="allow"))
class TemplateChunking(TypedDict):
    """Chunk stage using the processor's method registry and nested options."""
    method: Annotated[str, AfterValidator(_chunking_method)]
    config: NotRequired[ChunkingOptions]
    params: NotRequired[ChunkingOptions | None]


@with_config(ConfigDict(extra="allow"))
class PreprocessStage(TypedDict):
    """A text operation registered for preprocessing."""
    operation: PreprocessingOperation
    config: dict[str, Any]


@with_config(ConfigDict(extra="allow"))
class PostprocessStage(TypedDict):
    """A chunk-list operation registered for postprocessing."""
    operation: PostprocessingOperation
    config: dict[str, Any]


class _TemplateFields(TypedDict, total=False):
    """Semantic checks for the extensible dictionaries accepted by public clients."""
    preprocessing: list[Annotated[PreprocessStage, BeforeValidator(normalize_stage_operation)]]
    chunking: Required[TemplateChunking]
    postprocessing: list[Annotated[PostprocessStage, BeforeValidator(normalize_stage_operation)]]
    classifier: TemplateClassifierConfig | None


_template_fields = TypeAdapter(_TemplateFields)
_chunking_options = TypeAdapter(ChunkingOptions)


class TemplateConfig(BaseModel):
    """Template configuration structure."""
    preprocessing: Optional[list[dict[str, Any]]] = Field(
        default_factory=list,
        description="List of preprocessing operations"
    )
    chunking: dict[str, Any] = Field(
        ...,
        description="Chunking method configuration"
    )
    postprocessing: Optional[list[dict[str, Any]]] = Field(
        default_factory=list,
        description="List of postprocessing operations"
    )
    # Optional hierarchical + classifier directives
    # Backwards-compatible: these can live inside chunking.config too; validator will accept either
    classifier: Optional[dict[str, Any]] = Field(
        default=None,
        description="Optional classifier for auto-apply (media_types, filename_regex, title_regex, url_regex, min_score, priority)"
    )

    @model_validator(mode="before")
    @classmethod
    def validate_template_fields(cls, value: Any) -> dict[str, Any]:
        """Validate both operation spellings and preserve arbitrary method-specific options."""
        template = _template_fields.validate_python(value)
        template["chunking"].setdefault("config", {})
        return dict(template)

    def warnings(self) -> list[str]:
        """Report ambiguous but permitted boundaries without rejecting valid writes."""
        warnings = []
        for key in ("config", "params"):
            options = self.chunking.get(key) or {}
            for index, rule in enumerate(options.get("hierarchical_template", {}).get("boundaries", [])):
                warning = warn_ambiguity(rule["pattern"])
                if warning:
                    warnings.append(f"chunking.{key}.hierarchical_template.boundaries[{index}].pattern: {warning}")
        return warnings


def resolve_stored_template(
    record: dict[str, Any], overrides: dict[str, Any]
) -> tuple[ChunkingTemplate, dict[str, Any]]:
    """Validate the stored pipeline and resolve settings before selecting a provider."""
    config = TemplateConfig.model_validate_json(record["template_json"])
    operation = config.chunking
    template = ChunkingTemplate(
        name=record["name"],
        description=record.get("description") or "",
        base_method=operation["method"],
        stages=[
            TemplateStage("preprocess", config.preprocessing or []),
            TemplateStage("chunk", [operation]),
            TemplateStage("postprocess", config.postprocessing or []),
        ],
        default_options=operation["config"],
        metadata={"tags": record.get("tags")},
    )
    options = resolve_chunk_options(operation, overrides, method=template.base_method)
    if "method" in overrides:
        options["method"] = _chunking_method(options["method"])
    # Validate runtime hierarchy rules with the same limits used at save time.
    _chunking_options.validate_python(options)
    return template, options


class ChunkingTemplateCreate(ChunkingTemplateBase):
    """Schema for creating a new chunking template."""
    template: TemplateConfig = Field(..., description="Template configuration")
    user_id: Optional[str] = Field(None, description="User ID for ownership tracking")


class ChunkingTemplateUpdate(BaseModel):
    """Schema for updating an existing chunking template."""
    description: Optional[str] = Field(None, description="New template description")
    tags: Optional[list[str]] = Field(None, description="New tags list")
    template: Optional[TemplateConfig] = Field(None, description="New template configuration")


class ChunkingTemplateResponse(ChunkingTemplateBase):
    """Schema for chunking template response."""
    id: int = Field(..., description="Template database ID")
    uuid: UUID = Field(..., description="Template UUID")
    template_json: str = Field(..., description="Template configuration as JSON string")
    is_builtin: bool = Field(False, description="Whether this is a built-in template")
    created_at: datetime = Field(..., description="Creation timestamp")
    updated_at: datetime = Field(..., description="Last update timestamp")
    version: int = Field(1, description="Template version number")
    user_id: Optional[str] = Field(None, description="User ID of template owner")

    model_config = ConfigDict(from_attributes=True)

    @field_validator('template_json')
    @classmethod
    def ensure_json_string(cls, v):
        """Ensure template_json is a string."""
        if isinstance(v, dict):
            return json.dumps(v)
        return v


class ChunkingTemplateListResponse(BaseModel):
    """Response schema for listing chunking templates."""
    templates: list[ChunkingTemplateResponse] = Field(
        ...,
        description="List of chunking templates"
    )
    total: int = Field(..., description="Total number of templates")

    model_config = ConfigDict(from_attributes=True)


class ChunkingTemplateFilter(BaseModel):
    """Schema for filtering chunking templates."""
    include_builtin: bool = Field(True, description="Include built-in templates")
    include_custom: bool = Field(True, description="Include custom templates")
    tags: Optional[list[str]] = Field(None, description="Filter by tags")
    user_id: Optional[str] = Field(None, description="Filter by user ID")


class ApplyTemplateRequest(BaseModel):
    """Request schema for applying a template to text."""
    template_name: str = Field(..., description="Name of the template to apply")
    text: str = Field(..., description="Text to chunk using the template")
    override_options: Optional[dict[str, Any]] = Field(
        None,
        description="Options to override template defaults"
    )


class ApplyTemplateResponse(BaseModel):
    """Response schema for template application."""
    template_name: str = Field(..., description="Applied template name")
    chunks: list[Any] = Field(..., description="Resulting chunks (text or {text, metadata} when include_metadata=true)")
    metadata: Optional[dict[str, Any]] = Field(
        None,
        description="Additional metadata from processing"
    )


class TemplateValidationError(BaseModel):
    """Schema for template validation errors."""
    field: str = Field(..., description="Field with validation error")
    message: str = Field(..., description="Error message")


class TemplateValidationResponse(BaseModel):
    """Response schema for template validation."""
    valid: bool = Field(..., description="Whether the template is valid")
    errors: Optional[list[TemplateValidationError]] = Field(
        None,
        description="List of validation errors if invalid"
    )
    warnings: Optional[list[str]] = Field(
        None,
        description="Non-critical warnings about the template"
    )


class BulkTemplateOperation(BaseModel):
    """Schema for bulk template operations."""
    operation: str = Field(
        ...,
        description="Operation to perform",
        pattern="^(delete|export|tag)$"
    )
    template_ids: list[int] = Field(
        ...,
        description="List of template IDs to operate on"
    )
    options: Optional[dict[str, Any]] = Field(
        None,
        description="Operation-specific options"
    )


class BulkTemplateOperationResponse(BaseModel):
    """Response schema for bulk template operations."""
    operation: str = Field(..., description="Operation performed")
    success_count: int = Field(..., description="Number of successful operations")
    failed_count: int = Field(..., description="Number of failed operations")
    errors: Optional[list[dict[str, Any]]] = Field(
        None,
        description="Details of failed operations"
    )
