"""Convert Scheduler-backed ACP control errors to stable API responses."""

from typing import Any

from fastapi import HTTPException

from tldw_Server_API.app.core.Agent_Client_Protocol.run_controls import RunControlError, sandbox_required


def validate_run_controls(options: dict[str, Any]) -> bool:
    """Return the effective sandbox requirement or reject before writing work."""
    try:
        return sandbox_required(options)
    except RunControlError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
