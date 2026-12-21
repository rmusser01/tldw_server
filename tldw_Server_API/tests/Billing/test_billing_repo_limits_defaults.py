"""
Unit tests for billing repo limit merging.
"""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.billing_repo import AuthnzBillingRepo


@pytest.mark.asyncio
async def test_get_org_limits_merges_defaults(monkeypatch) -> None:
    """Missing limit categories should be filled from default plan limits."""
    repo = AuthnzBillingRepo(db_pool=MagicMock())

    async def _fake_get_org_subscription(org_id: int):
        return {
            "status": "active",
            "plan_name": "pro",
            "effective_limits": {
                "api_calls_day": 10,
            },
        }

    monkeypatch.setattr(repo, "get_org_subscription", _fake_get_org_subscription, raising=False)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.repos.billing_repo.get_plan_limits",
        lambda plan_name: {"api_calls_day": 100, "rag_queries_day": 500},
        raising=False,
    )

    limits = await repo.get_org_limits(1)

    assert limits["api_calls_day"] == 10
    assert limits["rag_queries_day"] == 500


@pytest.mark.asyncio
async def test_get_org_limits_without_subscription_merges_free_defaults(monkeypatch) -> None:
    """No-subscription path should still include canonical free-tier limit categories."""
    repo = AuthnzBillingRepo(db_pool=MagicMock())

    async def _fake_get_org_subscription(org_id: int):
        return None

    async def _fake_get_plan_by_name(name: str):
        if name == "free":
            return {"name": "free", "limits": {"api_calls_day": 123}}
        return None

    monkeypatch.setattr(repo, "get_org_subscription", _fake_get_org_subscription, raising=False)
    monkeypatch.setattr(repo, "get_plan_by_name", _fake_get_plan_by_name, raising=False)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.repos.billing_repo.get_plan_limits",
        lambda plan_name: {"api_calls_day": 100, "rag_queries_day": 500},
        raising=False,
    )

    limits = await repo.get_org_limits(1)

    assert limits["api_calls_day"] == 123
    assert limits["rag_queries_day"] == 500


@pytest.mark.asyncio
async def test_get_org_limits_non_active_status_falls_back_to_free(monkeypatch) -> None:
    """Non-active subscription statuses should not retain paid/effective limits."""

    repo = AuthnzBillingRepo(db_pool=MagicMock())

    async def _fake_get_org_subscription(org_id: int):
        return {
            "plan_name": "pro",
            "status": "past_due",
            "effective_limits": {
                "api_calls_day": 9999,
                "rag_queries_day": 9999,
            },
        }

    async def _fake_get_plan_by_name(name: str):
        if name == "free":
            return {"name": "free", "limits": {"api_calls_day": 123}}
        return None

    def _fake_get_plan_limits(plan_name: str):
        if plan_name == "free":
            return {"api_calls_day": 100, "rag_queries_day": 50}
        if plan_name == "pro":
            return {"api_calls_day": 5000, "rag_queries_day": 500}
        return {}

    monkeypatch.setattr(repo, "get_org_subscription", _fake_get_org_subscription, raising=False)
    monkeypatch.setattr(repo, "get_plan_by_name", _fake_get_plan_by_name, raising=False)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.repos.billing_repo.get_plan_limits",
        _fake_get_plan_limits,
        raising=False,
    )

    limits = await repo.get_org_limits(1)

    assert limits["api_calls_day"] == 123
    assert limits["rag_queries_day"] == 50


@pytest.mark.parametrize(
    ("status", "deadline", "entitled"),
    [
        ("trialing", "2001-01-01T00:00:00Z", False),
        ("trialing", None, False),
        ("trialing", "invalid", False),
        ("trialing", "2099-01-01T00:00:00Z", True),
        ("active", datetime(2001, 1, 1, tzinfo=timezone.utc), False),
        ("active", "2001-01-01 00:00:00", False),
        ("active", None, True),
        ("canceling", "2001-01-01T01:00:00+01:00", False),
        ("canceling", datetime(2099, 1, 1), True),
    ],
)
@pytest.mark.asyncio
async def test_subscription_deadline_controls_overrides(monkeypatch, status, deadline, entitled) -> None:
    """A late status transition must never extend plan or custom limits."""
    repo = AuthnzBillingRepo(db_pool=MagicMock())
    field = "trial_end" if status == "trialing" else "current_period_end"
    sub = {"status": status, field: deadline, "plan_name": "pro", "effective_limits": {"api_calls_day": 900}}
    monkeypatch.setattr(repo, "get_org_subscription", AsyncMock(return_value=sub))
    free = {"limits": {"api_calls_day": 10}}
    monkeypatch.setattr(repo, "get_plan_by_name", AsyncMock(return_value=free))
    assert (await repo.get_org_limits(1))["api_calls_day"] == (900 if entitled else 10)


def test_scheduled_cancellation_without_a_period_never_grants_access() -> None:
    """Only a local grant with no outstanding cancellation can be open-ended."""
    subscription = {"status": "active", "cancel_at_period_end": True}
    assert not AuthnzBillingRepo._has_active_subscription(subscription)


def test_trial_ends_at_the_exact_utc_boundary(monkeypatch) -> None:
    """Inclusive expiry applies even when the provider uses a different offset."""
    from tldw_Server_API.app.core.AuthNZ.repos import billing_repo

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None) -> datetime:
            return cls(2030, 1, 1, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(billing_repo, "datetime", Clock)
    subscription = {"status": "trialing", "trial_end": "2030-01-01T01:00:00+01:00"}
    assert not AuthnzBillingRepo._has_active_subscription(subscription)
