"""Unit tests for ShareTokenService."""
from __future__ import annotations

import secrets

import pytest

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.Sharing.share_token_service import ShareTokenService

pytestmark = pytest.mark.unit


@pytest.fixture
def token_service(repo):
    return ShareTokenService(repo)


@pytest.mark.asyncio
async def test_generate_token(token_service):
    result = await token_service.generate_token(
        resource_type="workspace",
        resource_id="ws-1",
        owner_user_id=1,
    )
    assert "raw_token" in result
    assert len(result["raw_token"]) > 20
    assert result["resource_type"] == "workspace"
    assert result["resource_id"] == "ws-1"
    assert result["use_count"] == 0


@pytest.mark.asyncio
async def test_validate_token_success(token_service):
    result = await token_service.generate_token(
        resource_type="workspace",
        resource_id="ws-1",
        owner_user_id=1,
    )
    raw = result["raw_token"]
    validated = await token_service.validate_token(raw)
    assert validated is not None
    assert validated["resource_id"] == "ws-1"


@pytest.mark.asyncio
async def test_validate_token_refuses_a_blocked_owners_link(token_service, monkeypatch):
    raw = (await token_service.generate_token(resource_type="workspace", resource_id="ws-1", owner_user_id=2))["raw_token"]
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({2}))
    assert await token_service.validate_token(raw) is None
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset())
    assert (await token_service.validate_token(raw))["resource_id"] == "ws-1"


@pytest.mark.asyncio
async def test_validate_token_invalid(token_service):
    validated = await token_service.validate_token("not-a-valid-token-at-all-1234567890")
    assert validated is None


@pytest.mark.asyncio
async def test_validate_token_expired(token_service):
    result = await token_service.generate_token(
        resource_type="workspace",
        resource_id="ws-1",
        owner_user_id=1,
        expires_at="2020-01-01T00:00:00+00:00",
    )
    validated = await token_service.validate_token(result["raw_token"])
    assert validated is None


@pytest.mark.asyncio
async def test_validate_token_max_uses_exceeded(token_service):
    result = await token_service.generate_token(
        resource_type="workspace",
        resource_id="ws-1",
        owner_user_id=1,
        max_uses=1,
    )
    raw = result["raw_token"]
    # Use the token once
    await token_service.use_token(result["id"])
    validated = await token_service.validate_token(raw)
    assert validated is None


@pytest.mark.asyncio
async def test_password_protection(token_service):
    password = secrets.token_urlsafe(16)
    result = await token_service.generate_token(
        resource_type="chatbook",
        resource_id="cb-1",
        owner_user_id=1,
        password=password,
    )
    raw = result["raw_token"]
    validated = await token_service.validate_token(raw)
    assert validated is not None
    assert validated["is_password_protected"] is True

    # Correct password
    assert await token_service.verify_password(validated, password) is True
    # Wrong password
    assert await token_service.verify_password(validated, "wrong") is False


@pytest.mark.asyncio
async def test_no_password_always_passes(token_service):
    result = await token_service.generate_token(
        resource_type="workspace",
        resource_id="ws-1",
        owner_user_id=1,
    )
    validated = await token_service.validate_token(result["raw_token"])
    assert await token_service.verify_password(validated, "anything") is True


@pytest.mark.asyncio
async def test_use_token_increments(token_service, repo):
    result = await token_service.generate_token(
        resource_type="workspace",
        resource_id="ws-1",
        owner_user_id=1,
    )
    await token_service.use_token(result["id"])
    await token_service.use_token(result["id"])
    fetched = await repo.get_token(result["id"])
    assert fetched["use_count"] == 2


@pytest.mark.asyncio
async def test_claim_token_use_honors_max_uses(token_service, repo):
    result = await token_service.generate_token(
        resource_type="workspace",
        resource_id="ws-1",
        owner_user_id=1,
        max_uses=1,
    )
    assert await token_service.claim_token_use(result["id"]) is True
    assert await token_service.claim_token_use(result["id"]) is False

    fetched = await repo.get_token(result["id"])
    assert fetched["use_count"] == 1


@pytest.mark.asyncio
async def test_revoke_token(token_service):
    result = await token_service.generate_token(
        resource_type="workspace",
        resource_id="ws-1",
        owner_user_id=1,
    )
    await token_service.revoke_token(result["id"])
    # Revoked tokens are excluded from find_tokens_by_prefix
    validated = await token_service.validate_token(result["raw_token"])
    assert validated is None


@pytest.mark.asyncio
async def test_list_tokens_strips_sensitive(token_service):
    await token_service.generate_token(
        resource_type="workspace",
        resource_id="ws-1",
        owner_user_id=1,
        password=secrets.token_urlsafe(16),
    )
    tokens = await token_service.list_tokens(1)
    assert len(tokens) == 1
    assert "token_hash" not in tokens[0]
    assert "password_hash" not in tokens[0]


@pytest.mark.asyncio
async def test_revoke_tokens_for_resource(token_service):
    await token_service.generate_token(
        resource_type="workspace", resource_id="ws-1", owner_user_id=1,
    )
    await token_service.generate_token(
        resource_type="workspace", resource_id="ws-1", owner_user_id=1,
    )
    await token_service.revoke_tokens_for_resource("workspace", "ws-1", 1)
    tokens = await token_service.list_tokens(1)
    # All should be revoked
    assert all(t.get("is_revoked") or t.get("revoked_at") is not None for t in tokens)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value",
    ["a" * 72, "a" * 73, "a" * 128, "界" * 24, "界" * 24 + "x", "🌐" * 128],
    ids=["ascii72", "ascii73", "ascii128", "utf8_72", "utf8_73", "utf8_128chars"],
)
async def test_full_share_password_round_trip(token_service, value: str) -> None:
    """New records preserve every character, including suffixes beyond byte 72."""
    token = await token_service.generate_token(
        resource_type="workspace", resource_id="ws-1", owner_user_id=1, password=value
    )
    saved = await token_service.validate_token(token["raw_token"])
    assert saved["password_hash"].startswith("$argon2id$v=")
    assert await token_service.verify_password(saved, value)
    assert not await token_service.verify_password(saved, value[:-1] + "!")
    assert not await token_service.verify_password(saved, value + "x" * 128)


@pytest.mark.asyncio
async def test_legacy_share_password(token_service) -> None:
    """Existing bcrypt links still work and invalid inputs give a mismatch."""
    import bcrypt

    value = "界" * 24
    saved = {"password_hash": bcrypt.hashpw(value.encode(), bcrypt.gensalt(rounds=4)).decode()}
    assert await token_service.verify_password(saved, value)
    assert not await token_service.verify_password(saved, value[:-1])
    assert not await token_service.verify_password(saved, value + "x")


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", ["unknown", "$2b$broken", "$argon2id$broken"])
async def test_unreadable_share_password_hash(token_service, stored: str) -> None:
    """An unrecognized or damaged hash remains protected."""
    assert not await token_service.verify_password({"password_hash": stored}, "candidate")


@pytest.mark.asyncio
async def test_slow_share_checks_hold_capacity_after_cancellation(repo, monkeypatch) -> None:
    """Each request can create a service, but all must share the worker budget."""
    import asyncio
    import threading

    import bcrypt

    loop = asyncio.get_running_loop()
    started = [asyncio.Event() for _ in range(3)]
    release = threading.Event()

    def slow_check(candidate: bytes, _saved: bytes) -> bool:
        loop.call_soon_threadsafe(started[int(candidate)].set)
        return release.wait(timeout=3)

    monkeypatch.setattr(bcrypt, "checkpw", slow_check)
    saved = {"password_hash": bcrypt.hashpw(b"0", bcrypt.gensalt(rounds=4)).decode()}

    def lookup(index: int) -> asyncio.Task[bool]:
        return asyncio.create_task(ShareTokenService(repo).verify_password(saved, str(index)))

    first, second = lookup(0), lookup(1)
    try:
        for event in started[:2]:
            await asyncio.wait_for(event.wait(), timeout=4)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        third = lookup(2)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(started[2].wait(), timeout=0.1)
    finally:
        release.set()
    assert await asyncio.wait_for(asyncio.gather(second, third), timeout=4) == [True, True]
