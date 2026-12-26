"""Resolve account storage from the job envelope before opening a user store."""

from typing import Any

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import resolve_user_id_value


def resolve_worker_owner(job: dict[str, Any], payload: dict[str, Any], *, numeric: bool = True) -> str:
    """Use the queue owner or configured private account, never a payload fallback."""
    owner = job.get("owner_user_id")
    if owner is None or not str(owner).strip():
        owner = resolve_user_id_value(None, allow_none=False)
    normalized = str(owner).strip()
    if not normalized or (numeric and (not normalized.isascii() or not normalized.isdecimal() or int(normalized) < 1)):
        raise ValueError("invalid job owner")
    supplied = payload.get("user_id")
    if supplied is not None and str(supplied).strip() != normalized:
        raise ValueError("job owner mismatch")
    return normalized
