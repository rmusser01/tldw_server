"""Compatibility exports for shared chat generation metadata."""

from typing import Any

from tldw_Server_API.app.core.Utils.generation_metadata import (
    GENERATION_METADATA_KEYS,
    GENERATION_STATUSES,
    GENERATION_STATUS_COMPLETE,
    GENERATION_STATUS_ERROR,
    GENERATION_STATUS_INTERRUPTED,
    GENERATION_STATUS_LENGTH,
    GENERATION_STATUS_STOPPED,
    USAGE_KEYS,
    GenerationMetadataError,
    build_generation_metadata,
    sanitize_generation_metadata,
    sanitize_usage,
    validate_generation_metadata,
)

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
