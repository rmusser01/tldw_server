"""Per-user limits on identity writes: wrong current passwords and self-service email changes (TASK-15641).

Both are counted in the database on the caller's connection: the count commits or rolls back with the request
that made it, and it works on SQLite, where a request transaction holds the only write lock. A caller that
counts a wrong password must therefore answer with a returned response, not a raise. The limits do not lock
the account and do not touch sign-in.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from tldw_Server_API.app.core.AuthNZ import settings
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.repos.rate_limits_repo import AuthnzRateLimitsRepo

WRONG_PASSWORD = "current_password"  # nosec B105 - the name of an attempt type, not a password
EMAIL_CHANGE = "email_change"

# kind -> (uses, minutes): the window the uses are counted in, and the wait that starts with the last of them.
_LIMITS = {WRONG_PASSWORD: (5, 15), EMAIL_CHANGE: (2, 24 * 60)}


def _identifier(user_id: int) -> str:
    return f"user:{int(user_id)}"


async def seconds_until_allowed(db_conn: Any, user_id: int, kind: str) -> int | None:
    """Seconds (at least 1) until the user's limit of ``kind`` lifts, or None when it is not reached."""
    if settings.is_single_user_mode():
        return None
    now = datetime.now(timezone.utc)
    until = await AuthnzRateLimitsRepo(await get_db_pool()).get_active_lockout(
        identifier=_identifier(user_id), attempt_type=kind, now=now, conn=db_conn
    )
    if until is None:
        return None
    if until.tzinfo is None:
        until = until.replace(tzinfo=timezone.utc)
    return max(1, math.ceil((until - now).total_seconds()))


async def count(db_conn: Any, user_id: int, kind: str) -> None:
    """Count one more use of ``kind`` for the user, on ``db_conn``."""
    if settings.is_single_user_mode():
        return
    uses, minutes = _LIMITS[kind]
    await AuthnzRateLimitsRepo(await get_db_pool()).record_failed_attempt_and_lockout(
        identifier=_identifier(user_id),
        attempt_type=kind,
        now=datetime.now(timezone.utc),
        lockout_threshold=uses,
        lockout_duration_minutes=minutes,
        conn=db_conn,
    )
