"""Core-owned chat request models, re-exported by the API schemas package (TASK-13950.15)."""

import json
import re
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Optional, Union
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StrictBool,
    ValidationError,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic_core import InitErrorDetails, PydanticCustomError

from tldw_Server_API.app.core.Chat.history_selection_schemas import (
    HISTORY_BRANCH_FIELD_DESCRIPTION,
    HISTORY_EDIT_FIELD_DESCRIPTION,
    DurableHistoryV1,
    HistoryEditTargetV1,
    HistoryResultPayloadV1,
    HistorySelectionV1,
)
from tldw_Server_API.app.core.Chat.retained_thinking import (
    _MAX_FIELD_CHARS as _MAX_REASONING_DETAIL_FIELD_CHARS,
)
from tldw_Server_API.app.core.Chat.retained_thinking import (
    _MAX_THINKING_BLOCKS as _MAX_REASONING_DETAIL_BLOCKS,
)
from tldw_Server_API.app.core.Chat.retained_thinking import (
    _MAX_THINKING_TOTAL_CHARS as _MAX_REASONING_DETAIL_TOTAL_CHARS,
)
from tldw_Server_API.app.core.LLM_Calls.payload_utils import (
    is_safe_extra_header_value,
    is_server_managed_extra_header,
)
from tldw_Server_API.app.core.LLM_Calls.routing.models import RoutingOverride

# --- Pydantic Models for OpenAI Chat Completion Request ---
# Based on https://platform.openai.com/docs/api-reference/chat/create

_SERVER_MANAGED_CHAT_REQUEST_FIELDS = frozenset(
    {
        "api_endpoint",
        "api_key",
        "app_config",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "auth_source",
        "auth_user",
        "bedrock_aws_access_key_id",
        "bedrock_aws_secret_access_key",
        "bedrock_aws_session_token",
        "bedrock_region",
        "caller_request",
        "credentials_resolved",
        "http_client_factory",
        "http_fetcher",
        "messages_payload",
        "principal",
        "provider",
        "provider_api_key",
        "request",
        "region",
        "streaming",
        "system_message",
        "target_api_provider",
        "tldw_visual_mode_v1",
        "tldw_visual_state_v1",
        "x_tldw_visual_offer",
        "trusted_base_url_override",
    }
)
_SERVER_MANAGED_CHAT_REQUEST_COMPACT_FIELDS = frozenset(
    re.sub(r"[^a-z0-9]", "", field_name.casefold()) for field_name in _SERVER_MANAGED_CHAT_REQUEST_FIELDS
)


def _is_server_managed_chat_request_field(field_name: str) -> bool:
    """Return whether a public field name belongs to the server trust boundary."""
    normalized = field_name.casefold()
    compact = re.sub(r"[^a-z0-9]", "", normalized)
    if normalized.startswith("_"):
        return True
    if compact in _SERVER_MANAGED_CHAT_REQUEST_COMPACT_FIELDS:
        return True
    if compact.endswith(
        (
            "apikey",
            "apiurl",
            "baseurl",
            "endpoint",
            "endpointurl",
            "accesskeyid",
            "secretaccesskey",
            "sessiontoken",
            "credential",
            "credentials",
        )
    ):
        return True
    if normalized == "api_url" or normalized.endswith("_api_url"):
        return True
    if normalized == "base_url" or normalized.endswith("_base_url"):
        return True
    if normalized in {"endpoint", "endpoint_url"} or normalized.endswith(("_endpoint", "_endpoint_url")):
        return True
    if normalized in {
        "access_key_id",
        "secret_access_key",
        "session_token",
        "credential",
        "credentials",
    } or normalized.endswith(
        (
            "_api_key",
            "_access_key_id",
            "_secret_access_key",
            "_session_token",
            "_credential",
            "_credentials",
        )
    ):
        return True
    return normalized in _SERVER_MANAGED_CHAT_REQUEST_FIELDS


from tldw_Server_API.app.core.config_llm_providers import ALL_SUPPORTED_PROVIDER_NAMES_LIST
from tldw_Server_API.app.core.LLM_Calls.provider_readiness import normalize_catalog_provider_for_chat

# Runtime validation below enforces provider ids; keep this Python 3.10-safe.
SUPPORTED_API_ENDPOINTS = str


# --- Tool Definitions ---

# Security limits for function parameters
MAX_PARAMETER_DEPTH = 10  # Maximum nesting depth for JSON Schema parameters
MAX_PARAMETER_SIZE_BYTES = 5000  # Maximum serialized size of parameters (5KB)


def _calculate_json_depth(obj: Any, current_depth: int = 0) -> int:
    """Calculate the maximum nesting depth of a JSON-like structure."""
    if current_depth > MAX_PARAMETER_DEPTH + 1:
        # Early termination if already exceeded
        return current_depth
    if isinstance(obj, dict):
        if not obj:
            return current_depth
        return max(_calculate_json_depth(v, current_depth + 1) for v in obj.values())
    elif isinstance(obj, list):
        if not obj:
            return current_depth
        return max(_calculate_json_depth(item, current_depth + 1) for item in obj)
    return current_depth


def _validate_json_schema_structure(schema: dict[str, Any], path: str = "root") -> None:
    """
    Basic validation that the schema follows JSON Schema conventions.
    Raise ValueError so Pydantic reports malformed values at the parameters field.
    """
    if not isinstance(schema, dict):
        raise ValueError(f"JSON Schema at '{path}' must be an object, got {type(schema).__name__}")

    # Validate type field if present
    schema_type = schema.get("type")
    if schema_type is not None:
        valid_types = {"string", "number", "integer", "boolean", "array", "object", "null"}
        if isinstance(schema_type, str):
            if schema_type not in valid_types:
                raise ValueError(f"Invalid JSON Schema type '{schema_type}' at '{path}'")
        elif isinstance(schema_type, list):
            for index, item in enumerate(schema_type):
                if not isinstance(item, str) or item not in valid_types:
                    raise ValueError(f"Invalid JSON Schema type at '{path}.type[{index}]'")
        else:
            raise ValueError(f"JSON Schema 'type' must be string or array at '{path}'")

    # Validate properties if present
    properties = schema.get("properties")
    if properties is not None:
        if not isinstance(properties, dict):
            raise ValueError(f"JSON Schema 'properties' must be an object at '{path}'")
        for prop_name, prop_schema in properties.items():
            if not isinstance(prop_name, str):
                raise ValueError(f"Property name must be string at '{path}'")
            if isinstance(prop_schema, dict):
                _validate_json_schema_structure(prop_schema, f"{path}.properties.{prop_name}")

    # Validate items if present (for arrays)
    items = schema.get("items")
    if items is not None and isinstance(items, dict):
        _validate_json_schema_structure(items, f"{path}.items")

    # Validate required if present
    required = schema.get("required")
    if required is not None:
        if not isinstance(required, list):
            raise ValueError(f"JSON Schema 'required' must be an array at '{path}'")
        for req in required:
            if not isinstance(req, str):
                raise ValueError(f"JSON Schema 'required' items must be strings at '{path}'")


class FunctionDefinition(BaseModel):
    """Describes a function available to the model."""

    name: str = Field(
        ...,
        description="The name of the function to be called. Must be a-z, A-Z, 0-9, or contain underscores and dashes, with a maximum length of 64.",
    )
    description: Optional[str] = Field(
        None,
        description="A description of what the function does, used by the model to choose when and how to call the function.",
    )
    parameters: Optional[dict[str, Any]] = Field(
        default_factory=dict,
        description="The parameters the functions accepts, described as a JSON Schema object. See the guide[1] for examples, and the JSON Schema reference[2] for documentation about the format. Omitting parameters defines a function with an empty parameter list. [1] https://platform.openai.com/docs/guides/function-calling [2] https://json-schema.org/understanding-json-schema/",
    )

    @field_validator("parameters")
    @classmethod
    def validate_parameters_schema(cls, v: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        """Validate that parameters follow JSON Schema conventions and security limits."""
        if v is None or not v:
            return v

        # Check serialized size to prevent DoS via large payloads
        try:
            serialized = json.dumps(v, separators=(",", ":"))
            if len(serialized.encode("utf-8")) > MAX_PARAMETER_SIZE_BYTES:
                raise ValueError(f"Function parameters exceed maximum size of {MAX_PARAMETER_SIZE_BYTES} bytes")
        except (TypeError, ValueError) as e:
            if "maximum size" in str(e):
                raise
            raise ValueError(f"Function parameters must be JSON serializable: {e}") from e

        # Check nesting depth to prevent stack overflow / DoS
        depth = _calculate_json_depth(v)
        if depth > MAX_PARAMETER_DEPTH:
            raise ValueError(f"Function parameters exceed maximum nesting depth of {MAX_PARAMETER_DEPTH} levels")

        # Validate basic JSON Schema structure
        _validate_json_schema_structure(v)

        return v


class ToolDefinition(BaseModel):
    """Definition of a tool the model can use."""

    type: Literal["function"] = Field(..., description="The type of the tool. Currently, only `function` is supported.")
    function: FunctionDefinition


class GeminiNativeToolDefinition(BaseModel):
    """Gemini-native tool definition (function declarations)."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)
    function_declarations: list[dict[str, Any]] = Field(
        ...,
        alias="functionDeclarations",
        description="Gemini function declarations payload.",
    )
    type: Optional[str] = Field(
        None,
        description="Optional marker for Gemini-native tools (e.g., 'gemini_native').",
    )


class ToolChoiceFunction(BaseModel):
    """Specifies a specific function to be called."""

    name: str = Field(..., description="The name of the function to call.")


class ToolChoiceOption(BaseModel):
    """Specifies a tool the model should use. Use to force the model to call a specific function."""

    type: Literal["function"] = Field(..., description="The type of the tool. Currently, only `function` is supported.")
    function: ToolChoiceFunction


# --- Message Definitions ---

# Maximum length for individual message content (characters, not tokens)
# This provides per-field protection in addition to total request size validation.
# 100,000 chars is approximately 25,000-40,000 tokens depending on language.
MAX_MESSAGE_CONTENT_LENGTH = 100_000

# Maximum length for the name field on messages
MAX_MESSAGE_NAME_LENGTH = 64


class ChatCompletionRequestMessageContentPartText(BaseModel):
    type: Literal["text"]
    text: str

    @field_validator("text")
    @classmethod
    def validate_text_length(cls, v: str) -> str:
        if len(v) > MAX_MESSAGE_CONTENT_LENGTH:
            raise ValueError(f"Text content exceeds maximum length ({MAX_MESSAGE_CONTENT_LENGTH} chars)")
        return v


class ChatCompletionRequestMessageContentPartImageURL(BaseModel):
    url: Union[HttpUrl, str] = Field(
        ...,
        description=(
            "Base64-encoded image data as a data URI (e.g., 'data:image/png;base64,...'). "
            "External HTTP/HTTPS URLs are not supported for chat images."
        ),
    )
    detail: Optional[Literal["auto", "low", "high"]] = Field(
        "auto", description="Specifies the detail level of the image."
    )

    @field_validator("url")
    def check_url_or_data(cls, v):
        # Normalize HttpUrl to string and enforce data URI requirement
        if isinstance(v, HttpUrl):
            v = str(v)
        if not isinstance(v, str):
            raise ValueError("url must be a string data URI")
        if not v.startswith("data:image"):
            raise ValueError("url must be a data URI for base64 encoded images")
        return v


class ChatCompletionRequestMessageContentPartImage(BaseModel):
    type: Literal["image_url"]
    image_url: ChatCompletionRequestMessageContentPartImageURL


# Content Part Union
ChatCompletionRequestMessageContentPart = Union[
    ChatCompletionRequestMessageContentPartText, ChatCompletionRequestMessageContentPartImage
]


# Base Message Model
class BaseMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    name: Optional[str] = Field(
        None,
        max_length=MAX_MESSAGE_NAME_LENGTH,
        description="An optional name for the participant. Provides the model information to differentiate between participants of the same role.",
    )

    @field_validator("name")
    @classmethod
    def validate_name_format(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        # Allow alphanumeric, underscore, hyphen, period, space
        if not re.match(r"^[a-zA-Z0-9_\-. ]+$", v):
            raise ValueError(
                "Name contains invalid characters (allowed: alphanumeric, underscore, hyphen, period, space)"
            )
        return v


# Specific Message Types
class ChatCompletionSystemMessageParam(BaseMessage):
    role: Literal["system"]
    content: str

    @field_validator("content")
    @classmethod
    def validate_content_length(cls, v: str) -> str:
        if len(v) > MAX_MESSAGE_CONTENT_LENGTH:
            raise ValueError(f"System message content exceeds maximum length ({MAX_MESSAGE_CONTENT_LENGTH} chars)")
        return v


class ChatCompletionUserMessageParam(BaseMessage):
    role: Literal["user"]
    content: Union[str, list[ChatCompletionRequestMessageContentPart]]

    @field_validator("content")
    @classmethod
    def validate_content_length(cls, v: Union[str, list]) -> Union[str, list]:
        """Count all text in one message without concatenating the parts."""
        texts = (
            (v,)
            if isinstance(v, str)
            else (part.text for part in v if isinstance(part, ChatCompletionRequestMessageContentPartText))
        )
        remaining = MAX_MESSAGE_CONTENT_LENGTH
        for text in texts:
            remaining -= len(text)
            if remaining < 0:
                raise ValueError(f"User message content exceeds maximum length ({MAX_MESSAGE_CONTENT_LENGTH} chars)")
        return v


# Maximum size for function call arguments (10KB)
MAX_FUNCTION_ARGUMENTS_SIZE = 10000


class FunctionCall(BaseModel):
    """
    Deprecated and replaced by `tool_calls`. The name and arguments of a function that should be called, as generated by the model.
    """

    arguments: str = Field(
        ..., description="The arguments to call the function with, as generated by the model in JSON format."
    )
    name: str = Field(..., description="The name of the function to call.")

    @field_validator("arguments")
    @classmethod
    def validate_arguments_json(cls, v: str) -> str:
        """Validate that arguments is valid JSON and within size limits."""
        if not isinstance(v, str):
            raise ValueError("Arguments must be a string")

        # Check size limit
        if len(v) > MAX_FUNCTION_ARGUMENTS_SIZE:
            raise ValueError(f"Function arguments exceed maximum size of {MAX_FUNCTION_ARGUMENTS_SIZE} characters")

        # Validate JSON format (unless empty string)
        if v.strip():
            try:
                json.loads(v)
            except json.JSONDecodeError as e:
                raise ValueError(f"Function arguments must be valid JSON: {e}") from e

        return v


# Tool call payload (assistant tool invocation in message history)
class ToolCallFunctionPayload(BaseModel):
    """Represents a tool invocation payload in assistant message history.

    Accepts both OpenAI-style `arguments` and legacy `parameters` definitions.
    """

    name: str = Field(..., description="The name of the function to call.")
    arguments: Optional[str] = Field(
        None,
        description="Arguments to call the function with, as a JSON string.",
    )
    parameters: Optional[dict[str, Any]] = Field(
        default=None,
        description="Legacy JSON Schema parameters (accepted for backward compatibility).",
    )
    description: Optional[str] = Field(
        None,
        description="Optional function description (legacy compatibility).",
    )

    @field_validator("arguments")
    @classmethod
    def validate_tool_call_arguments_json(cls, v: Optional[str]) -> Optional[str]:
        """Validate that arguments is valid JSON and within size limits."""
        if v is None:
            return v
        if not isinstance(v, str):
            raise ValueError("Arguments must be a string")
        if len(v) > MAX_FUNCTION_ARGUMENTS_SIZE:
            raise ValueError(f"Function arguments exceed maximum size of {MAX_FUNCTION_ARGUMENTS_SIZE} characters")
        if v.strip():
            try:
                json.loads(v)
            except json.JSONDecodeError as e:
                raise ValueError(f"Function arguments must be valid JSON: {e}") from e
        return v

    @field_validator("parameters")
    @classmethod
    def validate_tool_call_parameters_schema(cls, v: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        """Reuse FunctionDefinition JSON Schema validation for legacy parameters."""
        return FunctionDefinition.validate_parameters_schema(v)


# Maximum length for tool call IDs
MAX_TOOL_CALL_ID_LENGTH = 64


class ChatCompletionMessageToolCallParam(BaseModel):
    id: str = Field(..., max_length=MAX_TOOL_CALL_ID_LENGTH, description="The ID of the tool call.")
    type: Literal["function"] = Field(..., description="The type of the tool. Currently, only `function` is supported.")
    function: ToolCallFunctionPayload = Field(
        ...,
        description="The function invocation payload generated by the model.",
    )

    extra_content: Optional[dict[str, dict[str, str]]] = None

    @field_validator("id")
    @classmethod
    def validate_id_format(cls, v: str) -> str:
        if not re.match(r"^[a-zA-Z0-9_\-]+$", v):
            raise ValueError("Tool call ID contains invalid characters (allowed: alphanumeric, underscore, hyphen)")
        return v


class ChatCompletionAssistantMessageParam(BaseMessage):
    role: Literal["assistant"]
    content: Optional[str] = Field(
        None,
        description="The contents of the assistant message. Required unless tool_calls or function_call is specified.",
    )
    tool_calls: Optional[list[ChatCompletionMessageToolCallParam]] = Field(
        None, description="The tool calls generated by the model, such as function calls."
    )
    reasoning_content: Optional[str] = Field(
        None,
        max_length=MAX_MESSAGE_CONTENT_LENGTH,
        description="Provider reasoning to echo during a Moonshot tool continuation.",
    )
    reasoning_details: Optional[list[dict[str, Any]]] = Field(
        None,
        max_length=_MAX_REASONING_DETAIL_BLOCKS,
        description="Structured provider reasoning blocks (e.g. thinking/redacted_thinking with signatures) for multi-turn replay.",
    )
    moonshot_reasoning_content: Optional[str] = Field(
        None, max_length=MAX_MESSAGE_CONTENT_LENGTH, description="History reasoning scoped to direct Moonshot requests."
    )
    # Deprecated function_call - include for compatibility if needed, but prefer tool_calls
    function_call: Optional[FunctionCall] = Field(
        None, deprecated=True, description="Deprecated and replaced by `tool_calls`."
    )

    @field_validator("reasoning_details")
    @classmethod
    def validate_reasoning_details_bounds(
        cls, v: Optional[list[dict[str, Any]]]
    ) -> Optional[list[dict[str, Any]]]:
        if v is None:
            return None
        if len(v) > _MAX_REASONING_DETAIL_BLOCKS:
            raise ValueError(
                f"reasoning_details exceeds maximum block count ({_MAX_REASONING_DETAIL_BLOCKS})"
            )
        total_chars = 0
        for entry in v:
            if len(entry) > 32:
                raise ValueError("reasoning_details entry exceeds maximum key count (32)")
            for field_name, field_value in entry.items():
                key_len = len(str(field_name))
                if key_len > _MAX_REASONING_DETAIL_FIELD_CHARS:
                    raise ValueError(
                        f"reasoning_details key exceeds maximum length ({_MAX_REASONING_DETAIL_FIELD_CHARS} chars)"
                    )
                if isinstance(field_value, str):
                    field_len = len(field_value)
                    if field_len > _MAX_REASONING_DETAIL_FIELD_CHARS:
                        raise ValueError(
                            f"reasoning_details field '{field_name}' exceeds maximum length "
                            f"({_MAX_REASONING_DETAIL_FIELD_CHARS} chars)"
                        )
                elif isinstance(field_value, (dict, list)):
                    serialized_len = len(json.dumps(field_value, default=str))
                    if serialized_len > _MAX_REASONING_DETAIL_FIELD_CHARS:
                        raise ValueError(
                            f"reasoning_details field '{field_name}' exceeds maximum serialized length "
                            f"({_MAX_REASONING_DETAIL_FIELD_CHARS} chars)"
                        )
            total_chars += len(json.dumps(entry, default=str))
            if total_chars > _MAX_REASONING_DETAIL_TOTAL_CHARS:
                raise ValueError(
                    f"reasoning_details exceeds maximum total size ({_MAX_REASONING_DETAIL_TOTAL_CHARS} chars)"
                )
        return v

    @field_validator("content")
    @classmethod
    def validate_content_length(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and len(v) > MAX_MESSAGE_CONTENT_LENGTH:
            raise ValueError(f"Assistant message content exceeds maximum length ({MAX_MESSAGE_CONTENT_LENGTH} chars)")
        return v

    @model_validator(mode="before")
    @classmethod
    def check_content_or_tool_call(cls, values: Any) -> Any:
        if not isinstance(values, Mapping):
            return values
        content = values.get("content")
        tool_calls = values.get("tool_calls")
        function_call = values.get("function_call")  # Include deprecated field check if necessary
        if content is None and not tool_calls and not function_call:
            raise ValueError("Assistant message must have content or tool_calls (or deprecated function_call)")
        return values


class ChatCompletionToolMessageParam(BaseMessage):
    role: Literal["tool"]
    content: str = Field(..., description="The contents of the tool message.")
    tool_call_id: str = Field(
        ..., max_length=MAX_TOOL_CALL_ID_LENGTH, description="Tool call that this message is responding to."
    )

    @field_validator("content")
    @classmethod
    def validate_content_length(cls, v: str) -> str:
        if len(v) > MAX_MESSAGE_CONTENT_LENGTH:
            raise ValueError(f"Tool message content exceeds maximum length ({MAX_MESSAGE_CONTENT_LENGTH} chars)")
        return v

    @field_validator("tool_call_id")
    @classmethod
    def validate_tool_call_id_format(cls, v: str) -> str:
        if not re.match(r"^[a-zA-Z0-9_\-]+$", v):
            raise ValueError("Tool call ID contains invalid characters (allowed: alphanumeric, underscore, hyphen)")
        return v


# Message Union
ChatCompletionMessageParam = Union[
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
    ChatCompletionAssistantMessageParam,
    ChatCompletionToolMessageParam,
]


# --- Response Format ---
class _NamedJsonSchemaFields:
    """Inherit the ordered fields so Pydantic keeps the real schema key alongside BaseModel.schema()."""

    name: Annotated[str, Field(description="Unique schema name for provider-side schema routing.")]
    schema: Annotated[dict[str, Any], Field(description="JSON Schema object used to validate output.")]


class ResponseFormatJsonSchemaSpec(_NamedJsonSchemaFields, BaseModel):
    """Schema spec for structured output response format."""

    strict: Optional[bool] = Field(None, description="Provider hint to enforce strict schema adherence.")


class ResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"] = Field(
        "text", description="Must be one of `text`, `json_object`, or `json_schema`."
    )
    json_schema: Optional[ResponseFormatJsonSchemaSpec] = Field(
        None,
        description="Required when `type` is `json_schema`; must be omitted otherwise.",
    )

    @model_validator(mode="after")
    def validate_json_schema_requirements(self) -> "ResponseFormat":
        if self.type == "json_schema" and self.json_schema is None:
            raise ValueError("json_schema must be provided when type is 'json_schema'")
        if self.type != "json_schema" and self.json_schema is not None:
            raise ValueError("json_schema is only allowed when type is 'json_schema'")
        return self


# --- Continuation Controls (tldw extension) ---
class TLDWTurnSpec(BaseModel):
    """Client identity retained from the first submission through every retry."""

    user_message_id: UUID
    history_v1: DurableHistoryV1 | None = None
    result_v1: HistoryResultPayloadV1 | None = None
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def validate_nested_pair(cls, values: Any) -> Any:
        """Opt in as a complete pair; explicit null is not an absent member."""
        if isinstance(values, Mapping) and ("history_v1" in values or "result_v1" in values):
            if values.get("history_v1") is None or values.get("result_v1") is None:
                raise ValueError("selected durable history_v1 and result_v1 are required together")
        return values

    @model_serializer(mode="wrap")
    def omit_absent_nested_mode(self, handler: Any):
        """Keep legacy omission and the model schema; a return annotation replaces it."""
        return {
            key: value
            for key, value in handler(self).items()
            if key not in {"history_v1", "result_v1"} or value is not None
        }

    @field_serializer("user_message_id")
    def serialize_user_message_id(self, value: UUID) -> str:
        """Keep ordinary model_dump callers JSON-compatible."""
        return str(value)


class TLDWContinuationSpec(BaseModel):
    """Optional continuation controls for anchored append/branch generation."""

    from_message_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Anchor message ID to continue from.",
    )
    mode: Literal["branch", "append"] = Field(
        ...,
        description="Continuation mode: `branch` creates an alternate path; `append` continues at the current tip.",
    )
    assistant_prefill: Optional[str] = Field(
        None,
        max_length=MAX_MESSAGE_CONTENT_LENGTH,
        description="Optional assistant text prefix to prefill before generation.",
    )


class ResearchChatContextOutlineSection(BaseModel):
    """Bounded outline section attached from a completed deep research run."""

    title: str = Field(..., min_length=1, max_length=200)

    model_config = ConfigDict(extra="forbid")


class ResearchChatContextClaim(BaseModel):
    """Bounded key claim attached from a completed deep research run."""

    text: str = Field(..., min_length=1, max_length=1_000)

    model_config = ConfigDict(extra="forbid")


class ResearchChatContextVerificationSummary(BaseModel):
    """Compact verification summary attached from a completed deep research run."""

    unsupported_claim_count: Optional[int] = Field(default=None, ge=0)

    model_config = ConfigDict(extra="forbid")


class ResearchChatContextSourceTrustSummary(BaseModel):
    """Compact source-trust summary attached from a completed deep research run."""

    high_trust_count: Optional[int] = Field(default=None, ge=0)

    model_config = ConfigDict(extra="forbid")


class ResearchChatContext(BaseModel):
    """Bounded deep research context attached to a chat request."""

    run_id: str = Field(..., min_length=1, max_length=255)
    query: str = Field(..., min_length=1, max_length=2_000)
    question: str = Field(..., min_length=1, max_length=2_000)
    outline: list[ResearchChatContextOutlineSection] = Field(default_factory=list, max_length=7)
    key_claims: list[ResearchChatContextClaim] = Field(default_factory=list, max_length=5)
    unresolved_questions: list[str] = Field(default_factory=list, max_length=5)
    verification_summary: Optional[ResearchChatContextVerificationSummary] = None
    source_trust_summary: Optional[ResearchChatContextSourceTrustSummary] = None
    research_url: str = Field(..., min_length=1, max_length=512)

    model_config = ConfigDict(extra="forbid")


# --- Main Request Model ---
class ChatCompletionRequest(BaseModel):
    """
    Model representing the request body for the /v1/chat/completions endpoint.
    Acts as a proxy request, routing to different LLM providers.
    """

    # --- Routing Parameter ---
    api_provider: Optional[SUPPORTED_API_ENDPOINTS] = Field(
        default=None,  # Default is handled server-side
        description="[Extension] The target LLM provider (e.g., 'openai', 'anthropic'). If omitted, defaults to the server's configured default provider.",
    )
    routing: Optional[RoutingOverride] = Field(
        None,
        description=(
            "[Extension] Optional model-router overrides when `model='auto'`, including routing "
            "mode, objective, provider boundary, and failure handling."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def reject_server_managed_fields(cls, values: Any) -> Any:
        """Reject public attempts to supply routing, credentials, or internal controls."""
        if not isinstance(values, Mapping):
            return values

        forbidden_fields = sorted(
            field_name
            for field_name in values
            if isinstance(field_name, str) and _is_server_managed_chat_request_field(field_name)
        )
        extra_body = values.get("extra_body")
        if isinstance(extra_body, Mapping):
            from tldw_Server_API.app.core.Chat.visual_state_tool import HEADER, MODE_FIELD, STATE_FIELD, is_reserved

            if any(key in extra_body for key in (HEADER, MODE_FIELD, STATE_FIELD)):
                forbidden_fields.append("extra_body")
            for field in ("tools", "functions"):
                tools = extra_body.get(field)
                if isinstance(tools, list) and any(is_reserved(item) for item in tools):
                    forbidden_fields.append("extra_body")
                    break
        extra_headers = values.get("extra_headers")
        forbidden_headers = (
            sorted(
                header_name
                for header_name in extra_headers
                if isinstance(header_name, str)
                and (header_name.casefold() == "x-tldw-visual-offer" or is_server_managed_extra_header(header_name))
            )
            if isinstance(extra_headers, Mapping)
            else []
        )
        invalid_header_values = (
            sorted(
                header_name
                for header_name, header_value in extra_headers.items()
                if isinstance(header_name, str) and not is_safe_extra_header_value(header_value)
            )
            if isinstance(extra_headers, Mapping)
            else []
        )
        if not forbidden_fields and not forbidden_headers and not invalid_header_values:
            return values

        field_error = PydanticCustomError(
            "server_managed_chat_field",
            "Server-managed chat request fields are not allowed; use declared extra_body for provider extensions",
        )
        header_error = PydanticCustomError(
            "server_managed_chat_header",
            "Server-managed chat request headers are not allowed",
        )
        header_value_error = PydanticCustomError(
            "invalid_chat_header_value",
            "Chat request header values must not contain control characters",
        )
        raise ValidationError.from_exception_data(
            cls.__name__,
            [
                InitErrorDetails(
                    type=field_error,
                    loc=(field_name,),
                    input=field_name,
                )
                for field_name in forbidden_fields
            ]
            + [
                InitErrorDetails(
                    type=header_error,
                    loc=("extra_headers", header_name),
                    input=header_name,
                )
                for header_name in forbidden_headers
            ]
            + [
                InitErrorDetails(
                    type=header_value_error,
                    loc=("extra_headers", header_name),
                    input=header_name,
                )
                for header_name in invalid_header_values
            ],
        )

    @field_validator("api_provider")
    @classmethod
    def validate_api_provider(cls, value: Optional[str]) -> Optional[str]:
        """Validate provider ids without Python 3.11-only dynamic Literal syntax."""
        if value is None:
            return value
        normalized_value = normalize_catalog_provider_for_chat(value)
        if normalized_value in ALL_SUPPORTED_PROVIDER_NAMES_LIST:
            return normalized_value
        raise ValueError(f"Unsupported api_provider: {value}")

    # --- Standard OpenAI-like Parameters ---
    model: Optional[str] = Field(
        None, description="ID of the model to use. Specific model compatibility depends on the selected `api_provider`."
    )
    messages: list[ChatCompletionMessageParam] = Field(
        ...,
        description=(
            "A list of current messages. With an explicit server-settled existing-input selection it holds only "
            "system messages (current instructions, never saved) or is empty."
        ),
        min_length=0,
    )
    frequency_penalty: Optional[float] = Field(
        None, ge=-2.0, le=2.0, description="Frequency penalty parameter (provider support varies)."
    )
    logit_bias: Optional[dict[str, float]] = Field(None, description="Logit bias parameter (provider support varies).")
    logprobs: Optional[bool] = Field(
        False, description="Whether to return log probabilities (provider support varies)."
    )
    top_logprobs: Optional[int] = Field(
        None,
        ge=0,
        le=20,
        description="Number of top log probabilities to return (provider support varies). `logprobs` must be true.",
    )
    max_tokens: Optional[int] = Field(
        None, ge=1, description="Maximum number of tokens to generate (provider support varies)."
    )
    max_completion_tokens: Optional[int] = Field(
        None, ge=1, description="Native total completion token limit. Takes precedence over max_tokens when supplied."
    )
    n: Optional[int] = Field(
        1, ge=1, le=128, description="Number of completions to generate (provider support varies)."
    )
    presence_penalty: Optional[float] = Field(
        None, ge=-2.0, le=2.0, description="Presence penalty parameter (provider support varies)."
    )
    response_format: Optional[ResponseFormat] = Field(
        None, description="Response format specification (e.g., JSON mode, provider support varies)."
    )
    seed: Optional[int] = Field(None, description="Seed for deterministic sampling (provider support varies).")
    stop: Union[str, list[str], None] = Field(None, description="Stop sequences (provider support varies).")
    stream: Optional[bool] = Field(False, description="Whether to stream the response.")
    temperature: Optional[float] = Field(
        None, ge=0.0, le=2.0, description="Sampling temperature (provider support varies)."
    )
    top_p: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Top-p (nucleus) sampling parameter (provider support varies)."
    )
    tools: Optional[list[Union[ToolDefinition, GeminiNativeToolDefinition]]] = Field(
        None, max_length=128, description="Tools the model may call (provider support varies)."
    )
    tool_choice: Optional[Union[Literal["none", "auto", "required"], ToolChoiceOption]] = Field(
        None,
        description=(
            "Controls tool usage (provider support varies). Only valid when `tools` are provided; "
            "if omitted, providers default to their standard behavior (typically `auto`)."
        ),
    )
    chat_loop_mode: Optional[Literal["legacy", "enabled"]] = Field(
        None,
        description=(
            "[Extension] Optional loop engine routing hint. `enabled` requests server-driven chat loop mode; "
            "`legacy` keeps existing chat execution behavior."
        ),
    )
    max_tool_calls: Optional[int] = Field(
        None,
        ge=1,
        description=(
            "[Extension] Optional per-turn cap for server-side auto-executed tool calls "
            "(clamped to the server's configured cap)."
        ),
    )
    user: Optional[str] = Field(None, description="End-user identifier for monitoring.")
    research_context: Optional[ResearchChatContext] = Field(
        None,
        description=(
            "[Extension] Optional bounded deep research context attached from a completed run. "
            "Used as model-side working context and not persisted as transcript content."
        ),
    )

    # --- Slash Commands Injection Override ---
    slash_command_injection_mode: Optional[Literal["system", "preface", "replace"]] = Field(
        None,
        description="[Extension] Override the server's slash command injection behavior for this request."
        " Options: 'system' (default server behavior), 'preface', or 'replace'.",
    )

    # --- Conversation history controls ---
    history_message_limit: Optional[int] = Field(
        None, ge=1, le=500, description="Optional override for the number of previous messages to load into context."
    )
    history_message_order: Optional[Literal["asc", "desc"]] = Field(
        None, description="Optional override for history ordering: 'asc' for oldest first, 'desc' for newest first."
    )

    # --- Bedrock Guardrails Extensions ---
    extra_headers: Optional[dict[str, str]] = Field(
        None,
        description="Provider-specific additional headers to include via the request body (e.g., Bedrock guardrails)."
        " For Bedrock, include keys: 'X-Amzn-Bedrock-GuardrailIdentifier',"
        " 'X-Amzn-Bedrock-GuardrailVersion', and optional 'X-Amzn-Bedrock-Trace'.",
    )
    extra_body: Optional[dict[str, Any]] = Field(
        None,
        description="Provider-specific extra body content. For Bedrock guardrails, include"
        " 'amazon-bedrock-guardrailConfig': { 'tagSuffix': '...'} if needed.",
    )
    billing_prompt_cache_intent: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "[Extension] Explicit billing prompt-cache intent. Disabled unless enabled=true; "
            "provider adapters translate only documented cache controls and report intent separately from usage."
        ),
    )
    inference_prefix_cache_intent: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "[Extension] Cost-neutral local inference prefix-cache diagnostic intent for local providers such as "
            "vLLM and llama.cpp. This does not request or imply paid-provider billing-cache discounts."
        ),
    )
    thinking_budget_tokens: Optional[int] = Field(
        None,
        ge=0,
        description="[llama.cpp extension] App-level thinking budget in tokens. Only valid when the resolved target provider is llama.cpp.",
    )
    grammar_mode: Optional[Literal["none", "library", "inline"]] = Field(
        None,
        description="[llama.cpp extension] How to resolve the outbound grammar payload.",
    )
    grammar_id: Optional[str] = Field(
        None,
        min_length=1,
        max_length=128,
        description="[llama.cpp extension] Saved grammar identifier when grammar_mode='library'.",
    )
    grammar_inline: Optional[str] = Field(
        None,
        max_length=200_000,
        description="[llama.cpp extension] Inline grammar when grammar_mode='inline'.",
    )
    grammar_override: Optional[str] = Field(
        None,
        max_length=200_000,
        description="[llama.cpp extension] Optional per-request override applied on top of a saved grammar selection.",
    )

    # --- Extended Parameters for chat_api_call ---
    thinking: Optional[dict[str, Any]] = Field(
        None,
        description="[Extension] Provider thinking configuration (e.g., {'type': 'enabled', 'budget_tokens': 4096}).",
    )
    reasoning: Optional[dict[str, Any]] = Field(
        None,
        description="[Extension] Structured reasoning configuration (e.g., {'effort': 'high'}).",
    )
    enable_thinking: Optional[bool] = Field(
        None,
        description="[Extension] Boolean toggle to enable or disable model thinking (provider specific).",
    )
    chat_template_kwargs: Optional[dict[str, Any]] = Field(
        None,
        description="[Extension] Additional chat template keyword arguments for compatible backends.",
    )
    top_k: Optional[int] = Field(None, description="[Extension] Top-K sampling parameter (provider specific).")
    min_p: Optional[float] = Field(None, description="[Extension] Minimum probability threshold (provider specific).")
    repetition_penalty: Optional[float] = Field(
        None,
        description="[Extension] Repetition penalty sampling parameter (provider specific).",
    )
    minp: Optional[float] = Field(None, description="[Extension] Minimum probability threshold (provider specific).")
    topk: Optional[int] = Field(None, description="[Extension] Top-K sampling parameter (provider specific).")
    # topp: Optional[float] = Field(None, description="[Extension] Explicit Top-P if needed separately from top_p.") # Uncomment if needed

    # --- Prompt templating ---
    prompt_template_name: Optional[str] = Field(
        None,
        description="Name of the prompt template to apply. Must contain only alphanumeric characters, underscores, and hyphens.",
    )

    # --- Optional Character Chat Parameters ---
    character_id: Optional[str] = Field(None, description="Optional ID of the character to use for context.")
    persona_id: Optional[str] = Field(
        None,
        description=(
            "[Compatibility] Optional persona alias. Accepted only when it can be deterministically resolved to "
            "a character ID. This does not select a Persona Garden persona-backed chat assistant. "
            "Deprecated as of 2026-02-09; planned removal date: 2026-07-01."
        ),
    )
    conversation_id: Optional[str] = Field(None, description="Optional ID of the conversation to use for context.")
    tldw_history_selection_v1: HistorySelectionV1 | None = None
    tldw_history_server_existing_input_v1: HistorySelectionV1 | None = None
    tldw_history_branch: StrictBool | None = Field(None, description=HISTORY_BRANCH_FIELD_DESCRIPTION)
    tldw_history_edit_v1: HistoryEditTargetV1 | None = Field(None, description=HISTORY_EDIT_FIELD_DESCRIPTION)
    tldw_turn: Optional[TLDWTurnSpec] = Field(
        None,
        description="Stable user-turn identity; requires an existing conversation and explicit save_to_db=true.",
    )
    tldw_continuation: Optional[TLDWContinuationSpec] = Field(
        None,
        description=(
            "[Extension] Optional continuation controls for anchored generation. "
            "Requires `conversation_id` when provided."
        ),
    )
    persona_exemplar_budget_tokens: Optional[int] = Field(
        None,
        ge=1,
        le=20_000,
        description="[Extension] Optional override for persona exemplar selection token budget.",
    )
    persona_exemplar_strategy: Optional[Literal["off", "default", "hybrid", "embeddings"]] = Field(
        None,
        description="[Extension] Persona exemplar selection strategy. 'off' disables selection for this request.",
    )
    persona_debug: Optional[bool] = Field(
        False,
        description="[Extension] Include persona selection debug metadata in response payload when available.",
    )
    save_to_db: Optional[bool] = Field(
        None,
        description=(
            "[Extension] If true, persist conversation and messages to the database. "
            "If omitted, the server uses its configured default (see Chat-Module.chat_save_default/default_save_to_db)."
        ),
    )
    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Summarize the key points of this project."}],
                "stream": False,
                "api_provider": "openai",
            }
        },
    )

    @field_validator("prompt_template_name")
    @classmethod
    def validate_template_name(cls, v: Optional[str]) -> Optional[str]:
        """Validate prompt template name to prevent path traversal attacks."""
        if v is None:
            return v

        import re

        # Only allow alphanumeric, underscore, and hyphen
        if not re.match(r"^[a-zA-Z0-9_-]+$", v):
            raise ValueError(
                "Invalid template name format. Only alphanumeric characters, underscores, and hyphens are allowed."
            )

        # Additional security check for path traversal patterns
        if "/" in v or "\\" in v or ".." in v:
            raise ValueError("Invalid template name. Path traversal patterns are not allowed.")

        return v

    @model_validator(mode="before")
    @classmethod
    def check_logprobs(cls, values: Any) -> Any:
        if not isinstance(values, Mapping):
            return values
        tools = values.get("tools")
        if isinstance(tools, list) and not tools:
            values = dict(values)
            values["tools"] = None
            tool_choice = values.get("tool_choice")
            if isinstance(tool_choice, str) and tool_choice.strip().lower() == "auto":
                values["tool_choice"] = "none"
        if values.get("tldw_continuation") and not values.get("conversation_id"):
            raise ValueError("conversation_id is required when tldw_continuation is provided")
        logprobs = values.get("logprobs")
        top_logprobs = values.get("top_logprobs")
        if top_logprobs is not None and not logprobs:
            raise ValueError("If top_logprobs is specified, logprobs must be set to true.")
        return values

    @model_validator(mode="before")
    @classmethod
    def validate_selected_durable_wire(cls, values: Any) -> Any:
        """Gate new mode before coercion, dropped message extras or legacy normalization."""
        if not isinstance(values, Mapping):
            return values
        turn = values.get("tldw_turn")
        selected = (isinstance(turn, Mapping) and ("history_v1" in turn or "result_v1" in turn)) or (
            isinstance(turn, TLDWTurnSpec) and turn.history_v1 is not None
        )
        if not selected:
            return values
        if type(values.get("stream")) is not bool or values.get("save_to_db") is not True:
            raise ValueError("selected durable mode requires explicit boolean stream and save_to_db=true")
        if any(type(values.get(key)) is not str or not values[key].strip() for key in ("model", "api_provider")):
            raise ValueError("selected durable mode requires explicit model and api_provider")
        if values["model"].strip().lower() == "auto":
            raise ValueError("selected durable mode requires a resolved model, not auto routing")
        forbidden = {
            "tools",
            "tool_choice",
            "functions",
            "function_call",
            "parallel_tool_calls",
            "tldw_continuation",
            "tldw_history_selection_v1",
            "tldw_history_server_existing_input_v1",
            "tldw_history_branch",
            "tldw_history_edit_v1",
            "history_message_limit",
            "history_message_order",
            "tldw_retry_failed_turn",
            "tldw_regenerate_from_message_id",
            "tldw_history_admission_v1",
            "tldw_history_result_v1",
            "tldw_user_message_id",
            "tldw_message_id",
        }
        if forbidden.intersection(values) or values.get("extra_body") is not None:
            raise ValueError("selected durable mode cannot mix tools, legacy controls or body overrides")
        metadata = values.get("metadata")
        if isinstance(metadata, Mapping) and forbidden.intersection(metadata):
            raise ValueError("selected durable mode cannot mix legacy metadata controls")
        messages = values.get("messages")
        if not isinstance(messages, (list, tuple)):
            raise ValueError("selected durable mode requires a message array")
        for message in messages:
            if isinstance(message, Mapping):
                if (
                    type(message.get("role")) is not str
                    or message["role"] not in {"user", "system"}
                    or type(message.get("content")) is not str
                ):
                    raise ValueError("selected durable mode requires original string user and text systems")
                if {"tools", "tool_calls", "function_call", "tool_call_id", "images"}.intersection(message):
                    raise ValueError("selected durable mode does not support message tools or assets")
                message["content"].encode("utf-8")
        return values

    @model_validator(mode="after")
    def validate_history_selection_request(self) -> "ChatCompletionRequest":
        existing = self.tldw_history_server_existing_input_v1
        if existing is not None:
            # The saved question is the only conversation turn. Current System/Prompt
            # instructions may come along; they are model context and are never saved.
            if (
                self.tldw_history_selection_v1 is not None
                or self.tldw_history_branch is not None
                or self.tldw_continuation is not None
                or not self.stream
                or self.tools
                or any(message.role != "system" or not message.content.strip() for message in self.messages)
            ):
                raise ValueError(
                    "Existing-input completion requires only its selection, streaming, "
                    "non-blank system-only current messages and no tools"
                )
            if (
                existing.purpose != "send"
                or existing.cursor.kind != "after_message"
                or not existing.messages
                or existing.cursor.message_id != existing.messages[-1].id
            ):
                raise ValueError("Existing-input completion requires a selected saved question")
        elif not self.messages:
            raise ValueError("At least one current message is required")
        if self.tldw_history_branch is not None and self.tldw_history_selection_v1 is None:
            raise ValueError("tldw_history_branch requires tldw_history_selection_v1")
        if self.tldw_history_edit_v1 is not None:
            selection = self.tldw_history_selection_v1
            if (
                self.tldw_history_branch is not True
                or selection is None
                or selection.purpose != "send"
                or selection.cursor.kind != "before_message"
                or selection.cursor.message_id != self.tldw_history_edit_v1.message_id
            ):
                raise ValueError("Protected Edit requires an explicit branch and matching before-message selection")
            if [message.role for message in self.messages if message.role != "system"] != ["user"]:
                raise ValueError("Protected Edit requires one current user input")
        selection = self.tldw_history_selection_v1 or existing
        if selection is not None:
            if self.tldw_continuation is not None:
                raise ValueError("Versioned selection cannot be combined with legacy continuation controls")
            if not self.conversation_id or self.save_to_db is not True:
                raise ValueError("Versioned completion requires conversation_id and save_to_db=true")
            if self.conversation_id != selection.conversation_id:
                raise ValueError("Selection conversation mismatch")
            if existing is None:
                roles = [message.role for message in self.messages]
                if not any(role in {"user", "tool"} for role in roles) or any(
                    role not in {"system", "user", "tool"} for role in roles
                ):
                    raise ValueError("Versioned messages must contain only current system/user/tool inputs")
        return self

    @model_validator(mode="after")
    def validate_durable_user_turn(self) -> "ChatCompletionRequest":
        """Keep durable turns text-only and prevent client history persistence."""
        if self.tldw_turn is None:
            return self
        if not self.conversation_id or not self.conversation_id.strip() or self.save_to_db is not True:
            raise ValueError("tldw_turn requires conversation_id and explicit save_to_db=true")
        if self.tldw_continuation is not None:
            raise ValueError("tldw_turn cannot be combined with tldw_continuation")
        metadata = getattr(self, "metadata", None)
        metadata = metadata if isinstance(metadata, dict) else {}
        if (
            self.tldw_history_selection_v1 is not None
            or self.tldw_history_server_existing_input_v1 is not None
            or self.tldw_history_branch is not None
            or self.tldw_history_edit_v1 is not None
            or metadata.get("tldw_retry_failed_turn") is True
            or metadata.get("tldw_regenerate_from_message_id") is not None
        ):
            raise ValueError("tldw_turn cannot be combined with history selection or legacy retry/regeneration")
        users = [message for message in self.messages if message.role == "user"]
        if len(users) != 1 or any(message.role not in {"user", "system"} for message in self.messages):
            raise ValueError("tldw_turn requires one current user and optional request-local system messages")
        content = users[0].content
        history = self.tldw_turn.history_v1
        if history is not None:
            reference = history.selection if history.kind == "selection" else history.admission
            if reference.conversation_id != self.conversation_id:
                raise ValueError("selected durable conversation mismatch")
            if history.kind == "admission" and history.admission.input_message_id != str(
                self.tldw_turn.user_message_id
            ):
                raise ValueError("selected durable admission input must equal user_message_id")
            if not isinstance(content, str) or any(not isinstance(message.content, str) for message in self.messages):
                raise ValueError("selected durable mode requires original string user and text systems")
        if isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if part.type != "text":
                    raise ValueError("tldw_turn supports text-only user content")
                text_parts.append(part.text)
            content = "\n".join(text_parts)
        if not isinstance(content, str) or not content.strip() or len(content) > MAX_MESSAGE_CONTENT_LENGTH:
            raise ValueError("tldw_turn requires nonempty text within the message content limit")
        users[0].content = content
        return self

    @model_validator(mode="after")
    def validate_llamacpp_grammar_fields(self) -> "ChatCompletionRequest":
        if self.grammar_mode == "library" and not self.grammar_id:
            raise ValueError("grammar_id is required when grammar_mode is 'library'")
        if self.grammar_mode == "inline" and not self.grammar_inline:
            raise ValueError("grammar_inline is required when grammar_mode is 'inline'")
        return self
