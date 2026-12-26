"""
WebSub (W3C PubSubHubbub) push support for Collections Feeds.

Provides:
- Token / secret generation for callback security
- Callback URL construction from WEBSUB_CALLBACK_BASE_URL env var
- Subscribe / unsubscribe HTTP requests to hubs
- HMAC signature verification (SHA-256 preferred, SHA-1 fallback)
- Push notification XML parsing (reuses ET patterns from fetchers)
- Lease renewal for expiring subscriptions
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import os
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlencode

from defusedxml import ElementTree as ET
from defusedxml.common import DefusedXmlException
from loguru import logger

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.config_sections.auth import resolve_auth_mode, single_user_fixed_id_env
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase, WebSubRow
from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError

_WEBSUB_NONCRITICAL_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
    ET.ParseError,
    DefusedXmlException,
    EgressPolicyError,
    NetworkError,
)
_WEBSUB_STORAGE_ERRORS = (DatabaseError, sqlite3.Error, *_WEBSUB_NONCRITICAL_EXCEPTIONS)


# ---------------------------------------------------------------------------
# Token / secret helpers
# ---------------------------------------------------------------------------

def generate_callback_token() -> str:
    """Generate a cryptographically random URL-safe callback token."""
    return secrets.token_urlsafe(32)


def generate_secret() -> str:
    """Generate a cryptographically random HMAC secret (hex-encoded)."""
    return secrets.token_hex(32)


def build_callback_url(token: str, user_id: int | str | None = None) -> str:
    """Construct the full public callback URL for a given token.

    Requires ``WEBSUB_CALLBACK_BASE_URL`` env var (e.g. ``https://myserver.com/api/v1``).
    When *user_id* is provided the URL encodes it so that unauthenticated hub
    callbacks can resolve the correct per-user database.
    """
    base = os.getenv("WEBSUB_CALLBACK_BASE_URL", "").rstrip("/")
    if not base:
        raise RuntimeError(
            "WEBSUB_CALLBACK_BASE_URL environment variable is required for WebSub support"
        )
    if user_id is not None:
        return f"{base}/websub/callback/{user_id}/{token}"
    return f"{base}/websub/callback/{token}"


# ---------------------------------------------------------------------------
# Subscribe / unsubscribe requests
# ---------------------------------------------------------------------------

_DEFAULT_LEASE_SECONDS = int(os.getenv("WEBSUB_DEFAULT_LEASE_SECONDS", "864000") or "864000")


async def send_subscribe_request(
    hub_url: str,
    callback_url: str,
    topic_url: str,
    secret: str,
    lease_seconds: int | None = None,
) -> dict[str, Any]:
    """Send a ``hub.mode=subscribe`` POST to the hub.

    Returns ``{"status": int, "ok": bool}`` from the hub's response.
    """
    from tldw_Server_API.app.core.Security.egress import is_url_allowed

    if not is_url_allowed(hub_url):
        return {"status": 403, "ok": False, "error": "hub_url_blocked_by_egress_policy"}

    lease = lease_seconds if lease_seconds is not None else _DEFAULT_LEASE_SECONDS
    form_data = urlencode({
        "hub.callback": callback_url,
        "hub.mode": "subscribe",
        "hub.topic": topic_url,
        "hub.secret": secret,
        "hub.lease_seconds": str(lease),
    })

    try:
        from tldw_Server_API.app.core.http_client import afetch

        resp = await afetch(
            method="POST",
            url=hub_url,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data=form_data.encode("utf-8"),
            timeout=15.0,
        )
        status = getattr(resp, "status_code", None) or getattr(resp, "status", 500)
        return {"status": int(status), "ok": 200 <= int(status) < 300}
    except _WEBSUB_NONCRITICAL_EXCEPTIONS as exc:
        logger.bind(error_type=type(exc).__name__).warning("WebSub subscribe request failed")
        return {"status": 500, "ok": False}


async def send_unsubscribe_request(
    hub_url: str,
    callback_url: str,
    topic_url: str,
    secret: str,
) -> dict[str, Any]:
    """Send a ``hub.mode=unsubscribe`` POST to the hub."""
    from tldw_Server_API.app.core.Security.egress import is_url_allowed

    if not is_url_allowed(hub_url):
        return {"status": 403, "ok": False, "error": "hub_url_blocked_by_egress_policy"}

    form_data = urlencode({
        "hub.callback": callback_url,
        "hub.mode": "unsubscribe",
        "hub.topic": topic_url,
        "hub.secret": secret,
    })

    try:
        from tldw_Server_API.app.core.http_client import afetch

        resp = await afetch(
            method="POST",
            url=hub_url,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data=form_data.encode("utf-8"),
            timeout=15.0,
        )
        status = getattr(resp, "status_code", None) or getattr(resp, "status", 500)
        return {"status": int(status), "ok": 200 <= int(status) < 300}
    except _WEBSUB_NONCRITICAL_EXCEPTIONS as exc:
        logger.bind(error_type=type(exc).__name__).warning("WebSub unsubscribe request failed")
        return {"status": 500, "ok": False}


# ---------------------------------------------------------------------------
# HMAC signature verification
# ---------------------------------------------------------------------------

_SUPPORTED_ALGORITHMS = {
    "sha256": hashlib.sha256,
    "sha1": hashlib.sha1,
    "sha384": hashlib.sha384,
    "sha512": hashlib.sha512,
}


def signature_verifier(signature_header: str | None, secret: str) -> tuple[hmac.HMAC, str] | None:
    """Prepare an incremental hub MAC without inspecting any feed content."""
    algorithm, _, digest = (signature_header or "").partition("=")
    hash_fn = _SUPPORTED_ALGORITHMS.get(algorithm.strip().lower())
    if hash_fn is None or not digest.isascii():
        return None
    return hmac.new(secret.encode("utf-8"), digestmod=hash_fn), digest.strip()


def verify_hub_signature(body: bytes, signature_header: str | None, secret: str) -> bool:
    """Verify a complete message using the same signature formats as streamed pushes."""
    verifier = signature_verifier(signature_header, secret)
    if verifier is None:
        return False
    mac, digest = verifier
    mac.update(body)
    return hmac.compare_digest(mac.hexdigest(), digest)


class PushLimitExceeded(ValueError):
    """The hub sent more than the configured byte or item budget."""


class InvalidPush(ValueError):
    """Malformed or unsafe XML cannot be acknowledged as an empty delivery."""


def _push_limit(name: str, default: int) -> int:
    """An invalid limit falls back to the bounded default."""
    try:
        value = int(os.getenv(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


def push_byte_limit() -> int:
    """Use the same byte ceiling on streamed requests and direct parser calls."""
    return _push_limit("WEBSUB_PUSH_MAX_BYTES", 4 * 1024 * 1024)


def parse_push_items(xml_bytes: bytes | bytearray, *, strict: bool = False) -> list[dict[str, Any]]:
    """Parse bounded RSS or Atom, rejecting excess entries before materializing them.

    An empty signed ping is valid. Existing direct callers can still request a
    best-effort parse of malformed XML, while hub delivery uses strict mode.
    """
    if not xml_bytes:
        return []
    if len(xml_bytes) > push_byte_limit():
        raise PushLimitExceeded
    maximum = _push_limit("WEBSUB_PUSH_MAX_ITEMS", 1000)
    items: list[dict[str, Any]] = []
    try:
        for _, node in ET.iterparse(io.BytesIO(xml_bytes), events=("end",), forbid_dtd=True):
            if node.tag not in ("item", "{http://www.w3.org/2005/Atom}entry"):
                continue
            if len(items) >= maximum:
                raise PushLimitExceeded
            items.append(_push_item(node))
            node.clear()
    except PushLimitExceeded:
        raise
    except (ET.ParseError, DefusedXmlException, LookupError, ValueError) as exc:
        if strict:
            raise InvalidPush from exc
        return []
    return items


def _push_item(it: Any) -> dict[str, Any]:
    """Extract one complete RSS item or Atom entry, preferring alternate links."""

    def _find_text(node, names):
        for n in names:
            x = node.find(n)
            if x is not None and (x.text or "").strip():
                return x.text.strip()
        return None

    atom_link_tag = "{http://www.w3.org/2005/Atom}link"
    atom_title_tag = "{http://www.w3.org/2005/Atom}title"
    atom_summary_tag = "{http://www.w3.org/2005/Atom}summary"
    atom_content_tag = "{http://www.w3.org/2005/Atom}content"
    atom_updated_tag = "{http://www.w3.org/2005/Atom}updated"
    atom_published_tag = "{http://www.w3.org/2005/Atom}published"
    atom_id_tag = "{http://www.w3.org/2005/Atom}id"

    title = _find_text(it, ["title", atom_title_tag]) or ""

    link = ""
    link_nodes = list(it.findall("link")) + list(it.findall(atom_link_tag))
    preferred_link = ""
    fallback_link = ""
    for node in link_nodes:
        candidate = (node.get("href") or (node.text or "")).strip()
        if not candidate:
            continue
        rel = (node.get("rel") or "").lower()
        if rel == "alternate" and not preferred_link:
            preferred_link = candidate
        elif rel not in {"self"} and not fallback_link:
            fallback_link = candidate
    link = preferred_link or fallback_link or _find_text(it, ["link", atom_link_tag]) or ""

    summary = _find_text(it, ["description", atom_summary_tag, atom_content_tag]) or ""
    published = _find_text(it, ["pubDate", atom_updated_tag, atom_published_tag]) or None
    guid = _find_text(it, ["guid", atom_id_tag]) or None

    rec: dict[str, Any] = {"title": title, "url": link or "", "summary": summary, "published": published}
    if guid:
        rec["guid"] = guid
    return rec


# ---------------------------------------------------------------------------
# Lease renewal
# ---------------------------------------------------------------------------

_RENEWAL_BEFORE_SECONDS = int(os.getenv("WEBSUB_RENEWAL_BEFORE_SECONDS", "3600") or "3600")
_RENEWAL_CHECK_INTERVAL = int(os.getenv("WEBSUB_RENEWAL_CHECK_INTERVAL", "1800") or "1800")
_RETRY_SECONDS = 300


def retry_cutoff() -> str:
    """A hub has five minutes to confirm before another attempt can be reserved."""
    return (datetime.now(timezone.utc) - timedelta(seconds=_RETRY_SECONDS)).isoformat()


def _iter_user_ids_with_websub() -> list[int]:
    """Find existing owners, retaining the single-user fallback for an unavailable directory."""
    try:
        return WatchlistsDatabase.websub_owners()
    except OSError as exc:
        from tldw_Server_API.app.core.config import load_comprehensive_config

        logger.bind(error_type=type(exc).__name__).debug("WebSub owner directory unavailable")
        if resolve_auth_mode(load_comprehensive_config()).value == "single_user":
            return [int(single_user_fixed_id_env() or "1")]
        return []


def existing_websub_operation(user_id: int | str, operation, *args):
    """Run one storage operation, releasing the local handle before any outbound request."""
    with WatchlistsDatabase.existing_websub_owner(user_id) as db:
        return operation(db, *args) if db is not None else None


async def send_attempt(sub: WebSubRow, mode: str, *, log=logger) -> bool:
    """Send the reserved request. Only the verification callback confirms a subscription."""
    try:
        args = {
            "hub_url": sub.hub_url, "callback_url": build_callback_url(sub.callback_token, user_id=sub.user_id),
            "topic_url": sub.topic_url, "secret": sub.secret,
        }
        result = (
            await send_subscribe_request(**args, lease_seconds=sub.lease_seconds or _DEFAULT_LEASE_SECONDS)
            if mode == "subscribe" else await send_unsubscribe_request(**args)
        )
    except _WEBSUB_NONCRITICAL_EXCEPTIONS:
        log.warning(f"WebSub: {mode} request failed")
        return False
    if not result.get("ok"):
        log.warning(f"WebSub: hub returned non-2xx for {mode}")
        return False
    return True


async def renew_expiring_subscriptions(renew_before_seconds: int | None = None) -> int:
    """Find subscriptions expiring soon and re-subscribe to their hubs.

    Iterates over all user databases so multi-user subscriptions are renewed.
    Returns the number of accepted outbound subscribe requests.
    """
    before_sec = renew_before_seconds if renew_before_seconds is not None else _RENEWAL_BEFORE_SECONDS
    cutoff = (datetime.now(timezone.utc) + timedelta(seconds=before_sec)).isoformat()
    renewed = 0

    try:
        # A locked or deactivated owner's subscriptions are not renewed (TASK-15852). They stay as they are, so the
        # first pass after the unlock renews them, also once they have expired: the query has no lower bound.
        blocked = await asyncio.to_thread(blocked_owners.blocked_owner_ids)
        retry_before = retry_cutoff()
        for user_id in await asyncio.to_thread(_iter_user_ids_with_websub):
            if blocked_owners.is_blocked(blocked, user_id):
                logger.debug("WebSub: renewal skipped for user {}: {}", user_id, blocked_owners.OWNER_BLOCKED_REASON)
                continue
            try:
                expiring = await asyncio.to_thread(
                    existing_websub_operation, user_id, WatchlistsDatabase.list_expiring_websub_subscriptions, cutoff, retry_before,
                )
                for sub in expiring or []:
                    try:
                        mode = "unsubscribe" if sub.state in ("unsubscribing", "unsubscribe_failed") else "subscribe"
                        awaiting = "unsubscribing" if mode == "unsubscribe" else "pending"
                        claimed = await asyncio.to_thread(
                            existing_websub_operation, user_id, WatchlistsDatabase.transition_websub_subscription, sub, awaiting,
                        )
                        if claimed is None:
                            continue
                        if await send_attempt(claimed, mode):
                            renewed += int(mode == "subscribe")
                        else:
                            await asyncio.to_thread(
                                existing_websub_operation, user_id, WatchlistsDatabase.transition_websub_subscription, claimed, f"{mode}_failed",
                            )
                    except _WEBSUB_STORAGE_ERRORS as exc:
                        logger.bind(error_type=type(exc).__name__).warning("WebSub attempt could not be reconciled")
            except _WEBSUB_STORAGE_ERRORS as exc:
                logger.bind(error_type=type(exc).__name__).warning("WebSub owner scan failed")
    except _WEBSUB_STORAGE_ERRORS as exc:
        logger.bind(error_type=type(exc).__name__).warning("WebSub subscription discovery failed")

    return renewed


async def websub_renewal_loop() -> None:
    """Background loop that periodically renews expiring WebSub subscriptions.

    Designed to be launched via ``asyncio.create_task()`` and cancelled on shutdown.
    """
    interval = _RENEWAL_CHECK_INTERVAL
    logger.info(f"WebSub renewal loop started (interval={interval}s, renew_before={_RENEWAL_BEFORE_SECONDS}s)")
    while True:
        try:
            await asyncio.sleep(interval)
            count = await renew_expiring_subscriptions()
            if count > 0:
                logger.info(f"WebSub: renewed {count} expiring subscription(s)")
        except asyncio.CancelledError:
            logger.info("WebSub renewal loop cancelled")
            break
        except _WEBSUB_NONCRITICAL_EXCEPTIONS as exc:
            logger.bind(error_type=type(exc).__name__).warning("WebSub renewal loop failed")
