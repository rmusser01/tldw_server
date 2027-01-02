"""Control validation shared by all Scheduler-backed ACP submissions and workers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tldw_Server_API.app.core.Agent_Client_Protocol import config


class RunControlError(ValueError):
    """A safe, stable rejection code for an unsatisfiable ACP run."""


def sandbox_required(options: Mapping[str, Any]) -> bool:
    """Reject unimplemented options and retain the deployment floor across the queue."""
    if not isinstance(options, Mapping):
        raise RunControlError("invalid_acp_config")
    for field in ("model", "token_budget"):
        if options.get(field) is not None:
            raise RunControlError(f"unsupported_{field}")
    requested = options.get("sandbox_enabled", False)
    if not isinstance(requested, bool):
        raise RunControlError("invalid_sandbox_enabled")

    enabled = config.load_acp_sandbox_config().enabled
    if requested and not enabled:
        raise RunControlError("sandbox_unavailable")
    return enabled
