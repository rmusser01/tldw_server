"""Password recovery token writes on the caller's identity transaction."""

from datetime import datetime
from typing import Any


async def claim_password_reset_token(
    db: Any,
    *,
    user_id: int,
    token_id: int,
    now_utc: datetime,
    is_postgres: bool,
) -> Any:
    """Spend one unexpired token for its owner and return the driver's update result."""
    if is_postgres:
        return await db.execute(
            "UPDATE password_reset_tokens SET used_at = $1 "
            "WHERE id = $2 AND user_id = $3 AND used_at IS NULL AND expires_at > $1",
            now_utc,
            token_id,
            user_id,
        )

    # Historical SQLite timestamps may have offsets or either date separator.
    # SQLite's built-in datetime comparison would also discard microseconds.
    await db.enable_utc_timestamp_comparison()
    return await db.execute(
        "UPDATE password_reset_tokens SET used_at = $1 "
        "WHERE id = $2 AND user_id = $3 AND used_at IS NULL "
        "AND tldw_utc_iso(expires_at) > tldw_utc_iso($4)",
        now_utc,
        token_id,
        user_id,
        now_utc,
    )
