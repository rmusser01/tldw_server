"""Short-lived receipts for protected Roleplay streams. No prompt or reply is embedded."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Any

import jwt

from tldw_Server_API.app.core.AuthNZ.settings import SINGLE_USER_API_KEY_PLACEHOLDERS, get_settings
from tldw_Server_API.app.core.config_sections.auth import jwt_secret_key_env, single_user_api_key_env
from tldw_Server_API.app.core.config_sections.precedence import resolve

GRANT_TTL_SECONDS = 300
GRANT_CLOCK_SKEW_SECONDS = 30
_AUDIENCE = "tldw.roleplay.resume.persist.v1"


class GrantDenied(ValueError):
    """Missing or invalid proof. Never expose the expected binding to callers."""


def signing_keys() -> tuple[str, ...]:
    """Require a dedicated current key. A rotation key may only verify receipts."""
    current = (resolve(("ROLEPLAY_RESUME_SIGNING_SECRET",)).value or "").strip()
    if not current:
        return ()
    settings = get_settings()
    reserved = {
        val.strip()
        for val in (
            *SINGLE_USER_API_KEY_PLACEHOLDERS,
            single_user_api_key_env(),
            jwt_secret_key_env(),
            settings.SINGLE_USER_API_KEY,
            settings.JWT_SECRET_KEY,
            settings.JWT_SECONDARY_SECRET,
            settings.JWT_PUBLIC_KEY,
            settings.JWT_SECONDARY_PUBLIC_KEY,
            settings.JWT_PRIVATE_KEY,
            settings.JWT_SECONDARY_PRIVATE_KEY,
        )
        if isinstance(val, str) and val.strip()
    }

    def valid(key: str) -> bool:
        normalized = "".join(char for char in key.lower() if char.isalnum())
        return (
            len(key.encode()) >= 32
            and len(set(key)) >= 8
            and key not in reserved
            and not key.startswith(("-----", "ssh-", "ecdsa-", "sk-"))
            and not any(
                word in normalized
                for word in (
                    "changeme",
                    "replaceme",
                    "example",
                    "placeholder",
                    "yourkey",
                    "yoursecret",
                    "default",
                    "insecure",
                    "publickey",
                    "testkey",
                    "testsecret",
                    "fakekey",
                )
            )
        )

    if not valid(current):
        return ()
    secondary = (resolve(("ROLEPLAY_RESUME_SECONDARY_SIGNING_SECRET",)).value or "").strip()
    return (current, secondary) if secondary != current and valid(secondary) else (current,)


def content_digest(content: str) -> str:
    """Hash the exact UTF-8 reply, including whitespace."""
    return hashlib.sha256(content.encode()).hexdigest()


def _binding(owner: str, chat_id: str, generation: dict[str, Any], content: str) -> str:
    """Bind every field of the acknowledged input, assistant identity and generation fence."""
    scoped = {
        "owner": owner,
        "chat_id": chat_id,
        "scope": {"scope_type": "global", "workspace_id": None},
        "generation": generation,
        "content_sha256": content_digest(content),
    }
    return content_digest(json.dumps(scoped, sort_keys=True, separators=(",", ":")))


def issue_grant(
    *,
    owner: str,
    chat_id: str,
    generation: dict[str, Any],
    content: str,
    authority: dict[str, str],
    events: list[dict[str, Any]],
) -> str:
    """Sign only a completed generation and its server-resolved metadata."""
    keys = signing_keys()
    if not keys:
        raise GrantDenied
    now = int(time.time())
    token = jwt.encode(
        {
            "aud": _AUDIENCE,
            "iat": now,
            "exp": now + GRANT_TTL_SECONDS,
            "binding": _binding(owner, chat_id, generation, content),
            "authority": authority,
            "events": events,
        },
        keys[0],
        algorithm="HS256",
    )
    if not isinstance(token, str) or not token:
        raise GrantDenied
    return token


def verify_grant(
    grant: str,
    *,
    owner: str,
    chat_id: str,
    generation: dict[str, Any],
    content: str,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Authenticate before looking up any user or conversation data."""
    expected = _binding(owner, chat_id, generation, content)
    for key in signing_keys():
        try:
            claims = jwt.decode(
                grant,
                key,
                algorithms=["HS256"],
                audience=_AUDIENCE,
                leeway=GRANT_CLOCK_SKEW_SECONDS,
                options={"require": ["iat", "exp", "binding", "authority", "events"]},
            )
        except jwt.InvalidTokenError:
            continue
        binding = claims.get("binding")
        authority = claims.get("authority")
        events = claims.get("events")
        if (
            isinstance(binding, str)
            and isinstance(authority, dict)
            and isinstance(events, list)
            and hmac.compare_digest(binding, expected)
        ):
            return authority, events
    raise GrantDenied
