"""Only the original, fully scoped generation can authorize a Resume commit."""

import secrets

import pytest

from tldw_Server_API.app.core.Character_Chat import roleplay_stream_grant as grants

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "unsafe", ["", "short", "change-me-in-production" * 3, "x" * 40, "-----BEGIN PUBLIC KEY-----abcde12345"]
)
def test_no_untrusted_key_can_enable_streaming(monkeypatch, unsafe):
    monkeypatch.setenv("ROLEPLAY_RESUME_SIGNING_SECRET", unsafe)
    monkeypatch.setenv("ROLEPLAY_RESUME_SECONDARY_SIGNING_SECRET", secrets.token_hex(32))
    assert not grants.signing_keys()


def test_never_reuse_auth_material(monkeypatch):
    key = secrets.token_hex(32)
    monkeypatch.setenv("ROLEPLAY_RESUME_SIGNING_SECRET", key)
    monkeypatch.setenv("SINGLE_USER_API_KEY", key)
    assert not grants.signing_keys()


def test_jwt_rotation_secret_never_signs_or_verifies_roleplay_grants(monkeypatch):
    """The JWT fallback is still authentication material during a key rotation."""
    auth_secret, independent = secrets.token_hex(32), secrets.token_hex(32)
    settings = grants.get_settings().model_copy(update={"JWT_SECONDARY_SECRET": auth_secret})
    monkeypatch.setattr(grants, "get_settings", lambda: settings)
    monkeypatch.setenv("ROLEPLAY_RESUME_SIGNING_SECRET", auth_secret)
    assert not grants.signing_keys()
    monkeypatch.setenv("ROLEPLAY_RESUME_SIGNING_SECRET", independent)
    monkeypatch.setenv("ROLEPLAY_RESUME_SECONDARY_SIGNING_SECRET", auth_secret)
    assert grants.signing_keys() == (independent,)


@pytest.mark.parametrize("encoded", [None, b"unexpected", ""])
def test_reject_non_text_or_empty_grant(monkeypatch: pytest.MonkeyPatch, encoded: object) -> None:
    """A provider returning no usable token must not authorize a save."""
    monkeypatch.setenv("ROLEPLAY_RESUME_SIGNING_SECRET", secrets.token_hex(32))
    monkeypatch.setattr(grants.jwt, "encode", lambda *args, **kwargs: encoded)
    with pytest.raises(grants.GrantDenied):
        grants.issue_grant(
            owner="1", chat_id="chat", generation={}, content="Reply", authority={}, events=[]
        )


def test_grant_rotation_expiry_and_exact_binding(monkeypatch):
    key = secrets.token_hex(32)
    monkeypatch.setenv("ROLEPLAY_RESUME_SIGNING_SECRET", key)
    claim = {"version": 1, "assistant_message_id": "reply", "expected": {"history_version": 3}}
    binding = {"owner": "1", "chat_id": "original", "generation": claim, "content": "Reply  "}
    authority = {"source_digest": "a", "storage_context_digest": "b"}
    grant = grants.issue_grant(**binding, authority=authority, events=[])
    assert key not in grant
    monkeypatch.setenv("ROLEPLAY_RESUME_SIGNING_SECRET", secrets.token_hex(32))
    monkeypatch.delenv("ROLEPLAY_RESUME_SECONDARY_SIGNING_SECRET", raising=False)
    with pytest.raises(grants.GrantDenied):
        grants.verify_grant(grant, **binding)
    monkeypatch.setenv("ROLEPLAY_RESUME_SECONDARY_SIGNING_SECRET", key)
    assert grants.verify_grant(grant, **binding) == (authority, [])
    for change in [
        {"owner": "2"},
        {"chat_id": "different"},
        {"content": "Reply"},
        {"generation": {**claim, "assistant_message_id": "other"}},
        {"generation": {**claim, "expected": {"history_version": 4}}},
    ]:
        with pytest.raises(grants.GrantDenied):
            grants.verify_grant(grant, **{**binding, **change})
    with pytest.raises(grants.GrantDenied):
        grants.verify_grant("bad." + grant, **binding)
    monkeypatch.setattr(grants, "GRANT_TTL_SECONDS", -(grants.GRANT_CLOCK_SKEW_SECONDS + 1))
    expired = grants.issue_grant(**binding, authority=authority, events=[])
    with pytest.raises(grants.GrantDenied):
        grants.verify_grant(expired, **binding)


def test_grant_allows_bounded_clock_skew_rejects_malformed_claims_and_strips_reserved(monkeypatch):
    """Multi-replica skew within leeway succeeds; malformed JWT claims and whitespace-padded auth secrets fail closed."""
    key = secrets.token_hex(32)
    monkeypatch.setenv("ROLEPLAY_RESUME_SIGNING_SECRET", key)
    monkeypatch.setenv("SINGLE_USER_API_KEY", f" {key} ")
    assert not grants.signing_keys()

    signing_key = secrets.token_hex(32)
    monkeypatch.setenv("ROLEPLAY_RESUME_SIGNING_SECRET", signing_key)
    claim = {"version": 1, "assistant_message_id": "reply", "expected": {"history_version": 3}}
    binding = {"owner": "1", "chat_id": "original", "generation": claim, "content": "Reply"}
    authority = {"source_digest": "a", "storage_context_digest": "b"}

    future_now = int(grants.time.time()) + 5
    skewed = grants.jwt.encode(
        {
            "aud": grants._AUDIENCE,
            "iat": future_now,
            "exp": future_now + grants.GRANT_TTL_SECONDS,
            "binding": grants._binding(**binding),
            "authority": authority,
            "events": [],
        },
        signing_key,
        algorithm="HS256",
    )
    assert grants.verify_grant(skewed, **binding) == (authority, [])

    bad_claim = grants.jwt.encode(
        {
            "aud": grants._AUDIENCE,
            "iat": future_now - 5,
            "exp": future_now + grants.GRANT_TTL_SECONDS,
            "binding": 12345,
            "authority": authority,
            "events": [],
        },
        signing_key,
        algorithm="HS256",
    )
    with pytest.raises(grants.GrantDenied):
        grants.verify_grant(bad_claim, **binding)
