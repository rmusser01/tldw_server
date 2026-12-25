"""OIDC metadata reuse with real signatures, independent sessions and local responses."""

from __future__ import annotations

import asyncio
import secrets
from collections import Counter
from typing import Any
from unittest.mock import AsyncMock

import pytest
from jose import jwt

from tldw_Server_API.app.core.AuthNZ.federation import oidc_metadata, oidc_service
from tldw_Server_API.app.core.AuthNZ.federation.oidc_service import OIDCFederationService
from tldw_Server_API.tests.AuthNZ_Federation.test_oidc_service import _rsa_signing_material

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
CALLBACK = "https://app.example/callback"
ISSUER = "https://id.example"
DISCOVERY = ISSUER + "/discovery"
JWKS = ISSUER + "/keys"


class IdentityProvider:
    """A provider with independently mutable discovery, JWKS and signed responses."""

    def __init__(self) -> None:
        self.config = {"id": 1, "issuer": ISSUER, "discovery_url": DISCOVERY, "client_id": "app"}
        self.discovery = {
            "issuer": ISSUER,
            "authorization_endpoint": ISSUER + "/authorize",
            "token_endpoint": ISSUER + "/token",
            "jwks_uri": JWKS,
            "id_token_signing_alg_values_supported": ["RS256"],
        }
        self.private, self.public = _rsa_signing_material()
        self.kid = self.public["kid"]
        self.claims: dict[str, Any] = {"aud": "app", "iss": ISSUER}
        self.gets: Counter[str] = Counter()
        self.posts: list[dict[str, str]] = []
        self.failing_url: str | None = None

    async def fetch(self, *, method: str, url: str, **kwargs: Any) -> dict[str, Any]:
        """Yield inside every fetch to expose simultaneous cache misses."""
        if method == "GET":
            self.gets[url] += 1
            await asyncio.sleep(0)
            if self.failing_url == url:
                raise OSError("metadata unavailable")
            if url == DISCOVERY:
                return self.discovery.copy()
            if url != JWKS:
                raise ValueError("unexpected metadata request")
            return {"keys": [self.public.copy()]}
        if (method, url) != ("POST", self.discovery["token_endpoint"]):
            raise ValueError("unexpected exchange request")
        data = kwargs["data"]
        self.posts.append(data)
        payload = {"sub": data["code"], "nonce": data["code"], **self.claims}
        return {"id_token": jwt.encode(payload, self.private, algorithm="RS256", headers={"kid": self.kid})}

    async def authorize(self) -> dict[str, Any]:
        return await OIDCFederationService().build_authorization_request(provider=self.config, redirect_uri=CALLBACK)

    async def exchange(self, code: str = "first") -> dict[str, Any]:
        return await OIDCFederationService().exchange_authorization_code(
            provider=self.config, code=code, code_verifier="verifier-" + code, nonce=code, redirect_uri=CALLBACK,
        )


@pytest.fixture
def idp(monkeypatch: pytest.MonkeyPatch) -> IdentityProvider:
    provider = IdentityProvider()
    monkeypatch.setattr(oidc_service, "afetch_json", provider.fetch)
    return provider


async def test_concurrent_sign_ins_share_only_public_metadata(idp: IdentityProvider) -> None:
    async def sign_in() -> str:
        redirect = await idp.authorize()
        result = await idp.exchange(redirect["nonce"])
        assert result["sub"] == redirect["nonce"]
        return result["sub"]

    cold = await asyncio.gather(*(sign_in() for _ in range(4)))
    warm = await asyncio.gather(*(sign_in() for _ in range(4)))
    assert len(set(cold + warm)) == len(idp.posts) == 8
    assert {post["code"] for post in idp.posts} == set(cold + warm)
    assert idp.gets == {DISCOVERY: 1, JWKS: 1}


async def test_redirect_does_not_access_byok_and_exchange_reads_current_secret(idp, monkeypatch):
    idp.config["client_secret_ref"] = f"byok-org:{idp.config['id']}:idp:corp-oidc"
    resolve = AsyncMock(side_effect=["first-secret", "second-secret"])
    monkeypatch.setattr(oidc_service, "_resolve_byok_secret_ref_with_options", resolve)
    await idp.authorize()
    resolve.assert_not_awaited()
    await idp.exchange()
    await idp.exchange("second")
    assert [post["client_secret"] for post in idp.posts] == ["first-secret", "second-secret"]
    assert all(call.kwargs["touch_last_used"] for call in resolve.await_args_list)


async def test_rotation_refreshes_once_then_bounds_unknown_key_retries(idp):
    await idp.exchange()
    idp.private, idp.public = _rsa_signing_material()
    idp.public["kid"] = idp.kid = "replacement"
    results = await asyncio.gather(*(idp.exchange(str(i)) for i in range(5)))
    assert [claims["sub"] for claims in results] == ["0", "1", "2", "3", "4"]
    assert idp.gets[JWKS] == 2
    for kid in ("unknown", "another"):
        idp.kid = kid
        with pytest.raises(ValueError, match="does not contain"):
            await idp.exchange()
    assert idp.gets[JWKS] == 2


async def test_rotation_under_reused_key_id_refreshes_signature(idp):
    await idp.exchange()
    idp.private, idp.public = _rsa_signing_material()
    assert (await idp.exchange("second"))["sub"] == "second"
    assert idp.gets[JWKS] == 2
    assert len(idp.posts) == 2


async def test_provider_version_and_issuer_isolate_even_identical_key_ids_and_urls(idp):
    await idp.exchange()
    idp.config.update(id=2, owner_scope_id=5, issuer="https://org.example")
    idp.discovery["issuer"] = idp.claims["iss"] = idp.config["issuer"]
    idp.private, idp.public = _rsa_signing_material()
    await idp.exchange("org")
    idp.config["updated_at"] = "2026-01-01"
    idp.discovery["authorization_endpoint"] = "https://new.example/authorize"
    assert (await idp.authorize())["auth_url"].startswith("https://new.example/authorize?")
    await idp.exchange("updated")
    assert idp.gets == {DISCOVERY: 3, JWKS: 3}


async def test_discovery_mismatch_is_not_cached_and_changed_configuration_is_checked(idp):
    idp.discovery["issuer"] = "https://other.example"
    with pytest.raises(ValueError, match="issuer mismatch"):
        await idp.authorize()
    idp.discovery["issuer"] = ISSUER
    await idp.exchange()
    idp.config["issuer"] = "https://other.example"
    with pytest.raises(ValueError, match="issuer mismatch"):
        await idp.authorize()
    assert idp.gets[DISCOVERY] == 3


@pytest.mark.parametrize("url", [DISCOVERY, JWKS])
async def test_failed_fetch_is_coalesced_and_retryable(idp, url):
    idp.failing_url = url
    failures = await asyncio.gather(*(idp.exchange() for _ in range(4)), return_exceptions=True)
    assert all(isinstance(error, OSError) for error in failures)
    assert idp.gets[url] == 1
    idp.failing_url = None
    assert (await idp.exchange("recovered"))["sub"] == "recovered"
    assert idp.gets[url] == 2


@pytest.mark.parametrize("claim,value", [("aud", "other"), ("iss", "other"), ("nonce", "other"), ("exp", 1)])
async def test_warm_callback_still_validates_each_token(idp, claim, value):
    await idp.exchange()
    idp.claims[claim] = value
    with pytest.raises(ValueError, match="verification failed|nonce mismatch"):
        await idp.exchange("changed")
    assert idp.gets == {DISCOVERY: 1, JWKS: 1}


async def test_changed_algorithm_policy_is_not_shared_with_warm_configuration(idp):
    await idp.exchange()
    idp.config["allowed_signing_algs"] = ["RS512"]
    with pytest.raises(ValueError, match="no compatible signing algorithm"):
        await idp.exchange("changed")
    assert len(idp.posts) == 2


async def test_expired_metadata_is_not_used_during_failure(idp, monkeypatch):
    now = 100.0
    monkeypatch.setattr(oidc_metadata, "monotonic", lambda: now)
    await idp.exchange()
    now += oidc_metadata._TTL_SECONDS
    idp.failing_url = JWKS
    with pytest.raises(OSError, match="metadata unavailable"):
        await idp.exchange("expired")
    idp.failing_url = None
    assert (await idp.exchange("recovered"))["sub"] == "recovered"
    assert idp.gets == {DISCOVERY: 2, JWKS: 3}


async def test_unknown_kid_recovery_after_refresh_cooldown(idp, monkeypatch):
    now = 100.0
    monkeypatch.setattr(oidc_metadata, "monotonic", lambda: now)
    await idp.exchange()
    idp.kid = "new"
    for _ in range(2):
        with pytest.raises(ValueError, match="does not contain"):
            await idp.exchange("missing")
    assert idp.gets[JWKS] == 2
    now += oidc_metadata._REFRESH_COOLDOWN_SECONDS
    idp.public["kid"] = idp.kid
    assert (await idp.exchange("rotated"))["sub"] == "rotated"
    assert idp.gets[JWKS] == 3


async def test_bad_metadata_is_not_published(idp):
    original = idp.discovery["token_endpoint"]
    idp.discovery["token_endpoint"] = original.replace("https:", "http:")
    with pytest.raises(ValueError, match="https"):
        await idp.authorize()
    idp.discovery["token_endpoint"] = original
    modulus = idp.public.pop("n")
    with pytest.raises(ValueError, match="JWKS"):
        await idp.exchange()
    idp.public["n"] = modulus
    assert (await idp.exchange("valid"))["sub"] == "valid"
    assert idp.gets == {DISCOVERY: 2, JWKS: 2}


async def test_cached_projection_excludes_secret_and_token_material(idp):
    markers = [secrets.token_hex(16) for _ in range(5)]
    idp.config.update(client_secret_ref=markers[0])
    idp.discovery.update(access_token=markers[1])
    idp.public.update(d=markers[2], k=markers[3])
    await idp.exchange(markers[4])
    cache = oidc_metadata.metadata_cache()
    assert idp.posts[0]["client_secret"] == markers[0]
    assert not cache._pending
    assert len(cache._entries) == 2
    assert all(marker not in repr(cache._entries) for marker in markers)


async def test_cache_capacity_and_lru_eviction(idp, monkeypatch):
    monkeypatch.setattr(oidc_metadata, "_MAX_ENTRIES", 2)
    for client_id in ("first", "second", "first", "third", "second"):
        idp.config["client_id"] = client_id
        redirect = await idp.authorize()
        assert "client_id=" + client_id in redirect["auth_url"]
    assert idp.gets[DISCOVERY] == 4


async def test_cancelled_caller_does_not_abort_shared_metadata(idp, monkeypatch):
    started, release = asyncio.Event(), asyncio.Event()

    async def blocked_fetch(**kwargs):
        started.set()
        await release.wait()
        return await idp.fetch(**kwargs)

    monkeypatch.setattr(oidc_service, "afetch_json", blocked_fetch)
    monkeypatch.setattr(oidc_metadata, "_MAX_IN_FLIGHT", 1)
    first = asyncio.create_task(idp.authorize())
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        follower = asyncio.create_task(idp.authorize())
        await asyncio.sleep(0)
        with pytest.raises(ValueError, match="capacity"):
            await OIDCFederationService().build_authorization_request(
                provider={**idp.config, "id": 2}, redirect_uri=CALLBACK,
            )
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    finally:
        release.set()
    assert (await follower)["auth_url"].startswith(ISSUER + "/authorize?")
    assert idp.gets[DISCOVERY] == 1


async def test_multiple_jwks_keys_still_require_kid_after_public_projection(idp):
    """Ignoring unsupported key material must not relax the original key-count check."""
    payload = {"keys": [idp.public, {"kty": "oct", "k": secrets.token_hex(16)}]}
    public = oidc_metadata.public_signing_keys(payload)
    token = jwt.encode({"sub": "a"}, idp.private, algorithm="RS256")
    with pytest.raises(ValueError, match="missing kid"):
        OIDCFederationService._resolve_jwk_for_token(token, public)


async def test_admin_inspection_checks_live_metadata_despite_warm_login(idp):
    await idp.authorize()
    idp.discovery["issuer"] = "https://other.example"
    with pytest.raises(ValueError, match="issuer mismatch"):
        await OIDCFederationService().inspect_provider_configuration(provider=idp.config)
    assert idp.gets[DISCOVERY] == 2
