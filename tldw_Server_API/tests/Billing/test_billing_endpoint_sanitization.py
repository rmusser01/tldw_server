import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints import billing
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal


class _LoggerStub:
    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.errors: list[str] = []

    def warning(self, message: str, *args, **kwargs) -> None:
        if args or kwargs:
            message = message.format(*args, **kwargs)
        self.warnings.append(message)

    def error(self, message: str, *args, **kwargs) -> None:
        if args or kwargs:
            message = message.format(*args, **kwargs)
        self.errors.append(message)


class _FailingBillingRepo:
    def __init__(self, db_pool) -> None:  # noqa: ARG002
        pass

    async def has_admin_billing_tables(self) -> bool:
        return True

    async def list_subscriptions(self, *, status=None, plan_id=None, limit=100, offset=0):  # noqa: ARG002
        raise RuntimeError("subscription lookup exploded at /private/subs.db")


async def _request_subscriptions() -> None:
    app = FastAPI()
    app.include_router(billing.router)
    app.dependency_overrides[billing.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=1, roles=["admin"]
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await client.get("/billing/subscriptions")


@pytest.mark.asyncio
async def test_list_subscriptions_repo_failure_log_is_sanitized(monkeypatch):
    """Repo failures inside list_subscriptions log a sanitized message.

    The org-name warning path is gone: org names are resolved by the repo's
    SQL JOIN (admin-webui perf plan A stage 1), so the remaining inner
    failure point is the repo call itself.
    """
    async def _fake_get_db_pool():
        return object()

    logger_stub = _LoggerStub()
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.database.get_db_pool", _fake_get_db_pool)
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.repos.billing_repo.AuthnzBillingRepo", _FailingBillingRepo)
    monkeypatch.setattr(billing, "logger", logger_stub)

    with pytest.raises(RuntimeError, match="subscription lookup exploded"):
        await _request_subscriptions()

    assert logger_stub.errors == ["list_subscriptions failed"]
    assert "subscription lookup exploded" not in str(logger_stub.errors)
    assert "/private/subs.db" not in str(logger_stub.errors)


@pytest.mark.asyncio
async def test_list_subscriptions_outer_failure_log_is_sanitized(monkeypatch):
    async def _failing_get_db_pool():
        raise RuntimeError("billing backend exploded at /private/billing.db")

    logger_stub = _LoggerStub()
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.database.get_db_pool", _failing_get_db_pool)
    monkeypatch.setattr(billing, "logger", logger_stub)

    with pytest.raises(RuntimeError, match="billing backend exploded"):
        await _request_subscriptions()

    assert logger_stub.errors == ["Billing schema check failed"]
    assert "billing backend exploded" not in str(logger_stub.errors)
    assert "/private/billing.db" not in str(logger_stub.errors)
