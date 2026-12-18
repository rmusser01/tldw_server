"""forgot-password and reset-password reserve their daily cap before the request transaction (TASK-16127)."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.Resource_Governance import daily_caps
from tldw_Server_API.app.core.Resource_Governance.governor import MemoryResourceGovernor
from tldw_Server_API.tests.AuthNZ_SQLite._second_connection_guard import holds_write_transaction

pytestmark = pytest.mark.asyncio


class _Loader:
    def __init__(self, policy_id: str, cap: int) -> None:
        self._policy_id = policy_id
        self._cap = cap

    def get_policy(self, pid: str):
        if pid != self._policy_id:
            return None
        return {"requests": {"rpm": 600, "burst": 1.0, "daily_cap": self._cap}, "scopes": ["entity"]}


def _governed(ctx, monkeypatch, policy_id: str, cap: int) -> list[tuple[bool, bool]]:
    """Install a governor with a daily cap; the returned list records (write lock held, allowed) per reserve."""
    monkeypatch.setenv("RG_ENABLED", "true")
    monkeypatch.setattr(daily_caps, "_daily_ledger", None)
    loader = _Loader(policy_id, cap)
    governor = MemoryResourceGovernor(policy_loader=loader)
    reserved: list[tuple[bool, bool]] = []
    real_reserve = governor.reserve

    async def reserve(*args, **kwargs):
        held = holds_write_transaction()
        decision, handle = await real_reserve(*args, **kwargs)
        reserved.append((held, decision.allowed))
        return decision, handle

    monkeypatch.setattr(governor, "reserve", reserve)
    monkeypatch.setattr(ctx.client.app.state, "rg_governor", governor, raising=False)
    monkeypatch.setattr(ctx.client.app.state, "rg_policy_loader", loader, raising=False)
    return reserved


async def _ledger_units() -> int:
    return int(
        await (await get_db_pool()).fetchval(
            "SELECT COALESCE(SUM(units), 0) FROM resource_daily_ledger "
            "WHERE entity_scope = 'ip' AND category = 'requests'"
        )
    )


async def test_forgot_password_daily_cap_is_enforced(two_user_client, monkeypatch):
    """Cap 2: the third request is refused by the cap and still gets the generic answer (TASK-16127)."""
    ctx = two_user_client
    reserved = _governed(ctx, monkeypatch, "authnz.forgot_password", 2)
    answers = [ctx.client.post("/api/v1/auth/forgot-password", json={"email": "nobody@example.com"}) for _ in range(3)]
    assert reserved == [(False, True), (False, True), (False, False)]
    assert [(r.status_code, r.json()) for r in answers] == [(200, {"message": "If the email exists, a reset link has been sent"})] * 3
    assert await _ledger_units() == 2


async def test_reset_password_daily_cap_is_enforced(two_user_client, monkeypatch):
    """Cap 1: the first attempt's charge survives its 400 rollback, and the second answers 429."""
    ctx = two_user_client
    reserved = _governed(ctx, monkeypatch, "authnz.reset_password", 1)
    body = {"token": "not-a-reset-token", "new_password": "N3w-Str0ng-Pass!2026"}
    first, second = [ctx.client.post("/api/v1/auth/reset-password", json=body) for _ in range(2)]
    assert reserved == [(False, True), (False, False)]
    assert (first.status_code, first.json()) == (400, {"detail": "Invalid or expired reset token"})
    assert (second.status_code, second.json()) == (429, {"detail": "Too many password reset attempts. Please try again later."})
    assert 1 <= int(second.headers["Retry-After"]) <= 86400
    assert await _ledger_units() == 1
