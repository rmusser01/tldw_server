"""Compatibility exports for shared chat generation metadata."""

from typing import Any

from tldw_Server_API.app.core.Utils.generation_metadata import (
    GENERATION_METADATA_KEYS,
    GENERATION_STATUS_COMPLETE,
    GENERATION_STATUS_ERROR,
    GENERATION_STATUS_INTERRUPTED,
    GENERATION_STATUS_LENGTH,
    GENERATION_STATUS_STOPPED,
    GENERATION_STATUSES,
    USAGE_KEYS,
    GenerationMetadataError,
    sanitize_usage,
    validate_generation_metadata,
)
from tldw_Server_API.app.core.Utils.generation_metadata import (
    build_generation_metadata as _build_generation_metadata,
)
from tldw_Server_API.app.core.Utils.generation_metadata import (
    sanitize_generation_metadata as _sanitize_generation_metadata,
)


def _ordered_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep chat wire keys deterministic without duplicating shared validation."""
    if "usage" in metadata:
        metadata["usage"] = dict(sorted(metadata["usage"].items()))
    return dict(sorted(metadata.items()))


def sanitize_generation_metadata(value: Any) -> dict[str, Any]:
    """Return valid chat metadata in alphabetical order."""
    return _ordered_metadata(_sanitize_generation_metadata(value))


def build_generation_metadata(
    *, generation_status: str, model_id: Any = None, provider: Any = None,
    finish_reason: Any = None, usage: Any = None,
) -> dict[str, Any]:
    """Build ordered settlement metadata with the shared validation rules."""
    return _ordered_metadata(_build_generation_metadata(
        generation_status=generation_status, model_id=model_id, provider=provider,
        finish_reason=finish_reason, usage=usage,
    ))


# Only the server's save callback may issue this terminal event.
MOONSHOT_REASONING_EVENT = "moonshot_history_reasoning"


def moonshot_reasoning_event(reasoning: str) -> dict[str, Any]:
    """Build the settlement event from an already approved trace."""
    return {
        "event": MOONSHOT_REASONING_EVENT,
        "data": {
            "event": MOONSHOT_REASONING_EVENT,
            "data": {"reasoning_content": reasoning},
        },
    }


__all__ = [
    "GENERATION_METADATA_KEYS",
    "GENERATION_STATUSES",
    "GENERATION_STATUS_COMPLETE",
    "GENERATION_STATUS_ERROR",
    "GENERATION_STATUS_INTERRUPTED",
    "GENERATION_STATUS_LENGTH",
    "GENERATION_STATUS_STOPPED",
    "MOONSHOT_REASONING_EVENT",
    "USAGE_KEYS",
    "GenerationMetadataError",
    "build_generation_metadata",
    "moonshot_reasoning_event",
    "sanitize_generation_metadata",
    "sanitize_usage",
    "validate_generation_metadata",
]
