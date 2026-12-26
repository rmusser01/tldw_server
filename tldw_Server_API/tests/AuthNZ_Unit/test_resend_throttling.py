"""Verification sends require successful admission for IP and normalized email."""

from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI, Request

from tldw_Server_API.app.api.v1.endpoints import auth


@pytest.fixture
def resend(monkeypatch):
    """Exercise real endpoint logic without sending mail or using a live database."""
    app = FastAPI()
    mail = AsyncMock()
    lookup = AsyncMock(return_value={"id": 3, "email": "recipient@example.com", "username": "r", "is_verified": False})
    monkeypatch.setattr(auth, "_fetch_user_by_email_for_verification", lookup)
    monkeypatch.setattr(auth, "_get_email_service", lambda: mail)

    async def invoke(ip="192.0.2.1", email="recipient@example.com"):
        request = Request(
            {
                "type": "http",
                "app": app,
                "path": "/api/v1/auth/resend-verification",
                "method": "POST",
                "headers": [],
                "client": (ip, 1234),
            }
        )
        return await auth.resend_verification(auth.ResendVerificationRequest(email=email), request, Mock(), Mock())

    return invoke, mail, lookup, app


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        "unavailable",
        "no_policy",
        "loader",
        "reserve",
        "commit",
        "hash",
        "no_global",
        "fail_open",
        "production_fallback",
    ],
)
async def test_missing_admission_never_sends(resend, monkeypatch, failure):
    """Throttle failures preserve the generic response and suppress delivery."""
    invoke, mail, lookup, app = resend
    governor = Mock()
    policy = {"requests": {"rpm": 1}, "scopes": ["entity", "global"], "fail_mode": "fail_closed"}
    governor._policy_loader.get_policy.return_value = policy
    if failure == "production_fallback":
        monkeypatch.setattr(auth._testing, "is_production_like_env", lambda: True)
        app.state.auth_endpoint_rg_governor = governor
    if failure == "no_global":
        policy["scopes"] = ["entity"]
    if failure == "fail_open":
        policy["requests"]["fail_mode"] = "fail_open"
    governor.reserve = AsyncMock(return_value=(Mock(allowed=True), None))
    if failure == "no_policy":
        governor._policy_loader.get_policy.return_value = None
    if failure == "loader":
        governor._policy_loader.get_policy.side_effect = RuntimeError
    if failure == "reserve":
        governor.reserve.side_effect = RuntimeError
    if failure == "commit":
        governor.reserve.return_value = (Mock(allowed=True), "handle")
        governor.commit = AsyncMock(side_effect=RuntimeError)
    if failure == "hash":
        monkeypatch.setattr(auth, "hash_entity", Mock(side_effect=RuntimeError))
    monkeypatch.setattr(
        auth, "_get_auth_endpoint_rg_governor", AsyncMock(return_value=None if failure == "unavailable" else governor)
    )
    assert "If the account exists" in (await invoke())["message"]
    mail.send_verification_email.assert_not_awaited()
    lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_same_recipient_across_ips_is_limited(resend, monkeypatch):
    """Exercise the shipped governor policies with a fresh in-memory store."""
    invoke, mail, _, _ = resend
    loader = auth.default_policy_loader()
    await loader.load_once()
    governor = auth.MemoryResourceGovernor(policy_loader=loader)
    reservations = AsyncMock(wraps=governor.reserve)
    monkeypatch.setattr(governor, "reserve", reservations)
    monkeypatch.setattr(auth, "_get_auth_endpoint_rg_governor", AsyncMock(return_value=governor))
    assert await invoke() == await invoke("192.0.2.2", "Recipient@example.com")
    assert mail.send_verification_email.await_count == 1
    entities = [call.args[0].entity for call in reservations.await_args_list]
    assert len(entities) == 4
    assert entities[0] != entities[2]
    assert entities[1] == entities[3] and "@" not in entities[1]
