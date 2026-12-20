"""Exercise the same Telegram retention contract on both AuthNZ backends."""

from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos.telegram_approvals_repo import TelegramApprovalsRepo
from tldw_Server_API.app.core.AuthNZ.repos.telegram_runtime_repo import TelegramRuntimeRepo

_START = datetime(2026, 1, 1, tzinfo=timezone.utc)


async def _counts(pool: DatabasePool) -> tuple[int, int, int]:
    """Count stored rows including expired and consumed records."""
    row = await pool.fetchone(
        """
        SELECT (SELECT COUNT(*) FROM telegram_webhook_receipts) AS receipts,
               (SELECT COUNT(*) FROM telegram_pairing_codes) AS codes,
               (SELECT COUNT(*) FROM telegram_pending_approvals) AS approvals
        """
    )
    return row["receipts"], row["codes"], row["approvals"]


async def _issue(
    pool: DatabasePool, number: int, now: datetime, expires_at: datetime, *, update_id: int | None = None,
) -> None:
    """Write one record of each kind, alternating two scopes."""
    runtime = TelegramRuntimeRepo(pool)
    scope = "team" if number % 2 else "group"
    scope_id = number % 2 + 1
    update_id = number if update_id is None else update_id
    assert await runtime.store_webhook_receipt(
        dedupe_key=f"{scope}:{scope_id}:{update_id}", scope_type=scope, scope_id=scope_id,
        update_id=update_id, now=now, expires_at=expires_at,
    )
    await runtime.create_pairing_code(
        pairing_code=f"PAIR{number}", scope_type=scope, scope_id=scope_id,
        auth_user_id=41, now=now, expires_at=expires_at,
    )
    await TelegramApprovalsRepo(pool).create_pending_approval(
        approval_token=f"token-{number}", scope_type=scope, scope_id=scope_id,
        approval_policy_id=None, context_key="ctx", conversation_id=None,
        tool_name="search", scope_key="search", initiating_auth_user_id=41,
        now=now, expires_at=expires_at,
    )


async def check_window(pool: DatabasePool) -> None:
    """Each write expires older scopes at the exact deadline, including consumed rows."""
    runtime = TelegramRuntimeRepo(pool)
    approvals = TelegramApprovalsRepo(pool)
    await runtime.ensure_tables()
    await approvals.ensure_tables()
    await runtime.upsert_actor_link(
        scope_type="group", scope_id=1, telegram_user_id=7, auth_user_id=41, now=_START,
    )
    for number in range(9):
        now = _START + timedelta(minutes=number)
        # Mixed UTC offsets must be ordered by instant on SQLite too.
        offset = timezone(timedelta(hours=3 if number % 2 else -4))
        expires_at = (now + timedelta(minutes=3)).astimezone(offset)
        await _issue(pool, number, now, expires_at)
        if number == 0:
            assert await runtime.consume_pairing_code("PAIR0", scope_type="group", scope_id=1, now=now)
            assert await approvals.consume_pending_approval("token-0", now=now)
        assert await _counts(pool) == (min(number + 1, 3),) * 3

    assert not await runtime.store_webhook_receipt(
        dedupe_key="team:2:7", scope_type="team", scope_id=2, update_id=7,
        expires_at=now + timedelta(minutes=1), now=now,
    )
    assert await approvals.consume_pending_approval("token-7", now=now)
    assert not await approvals.consume_pending_approval("token-7", now=now)
    assert await runtime.consume_pairing_code("PAIR8", scope_type="group", scope_id=1, now=now)
    link = await runtime.get_actor_link(scope_type="group", scope_id=1, telegram_user_id=7)
    assert link["auth_user_id"] == 41


async def check_retry(pool: DatabasePool, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed cleanup leaves business writes usable and retries one bounded batch per write."""
    runtime = TelegramRuntimeRepo(pool)
    await runtime.ensure_tables()
    await TelegramApprovalsRepo(pool).ensure_tables()
    deadline = _START + timedelta(minutes=1)
    for number in range(34):
        await _issue(pool, number, _START, deadline)

    execute = pool.execute

    async def fail_cleanup(sql, *args):
        if sql.lstrip().upper().startswith("DELETE"):
            raise TimeoutError("maintenance unavailable")
        return await execute(sql, *args)

    later = deadline + timedelta(hours=1)
    with monkeypatch.context() as scoped:
        scoped.setattr(pool, "execute", fail_cleanup)
        await _issue(pool, 34, deadline, later)
    assert await _counts(pool) == (35, 35, 35)
    # Receipt 33 lies beyond the oldest 32. Replay can still replace its expired row.
    await _issue(pool, 35, deadline, later, update_id=33)
    assert await _counts(pool) == (3, 4, 4)
    await _issue(pool, 36, deadline, later)
    assert await _counts(pool) == (3, 3, 3)
