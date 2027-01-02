"""Process-local TTL-bound policy grant store for the standalone MCP gateway."""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

from .models import (
    PolicyGrant,
    PolicyGrantStore,
    validate_grant_actions,
    validate_grant_effect,
    validate_grant_request,
)

_Scope = tuple[str, str, str, str, str | None]


def _scope(grant: PolicyGrant) -> _Scope:
    """Return the normalized lookup key of a stored grant."""
    return grant.profile_id, grant.grant_type, grant.subject_type, grant.value, grant.session_id


class InMemoryPolicyGrantStore:
    """Thread-safe, process-local TTL-bound policy grant store."""

    def __init__(
        self,
        *,
        token_bytes: int = 24,
        sweep_interval: int = 64,
        max_sweep_entries: int = 512,
    ) -> None:
        self._token_bytes = max(16, token_bytes)
        self._sweep_interval = max(1, sweep_interval)
        self._max_sweep_entries = max(1, max_sweep_entries)
        self._operation_count = 0
        self._grants: OrderedDict[str, PolicyGrant] = OrderedDict()
        # The expiry cursor rotates independently of issuance order within a scope.
        self._by_scope: dict[_Scope, dict[str, PolicyGrant]] = {}
        self._lock = threading.RLock()

    def create_grant(
        self,
        *,
        profile_id: str,
        grant_type: str,
        subject_type: str,
        value: str,
        ttl_seconds: int,
        actions: tuple[str, ...] = (),
        effect: str = "allow",
        session_id: str | None = None,
        user_id: str | None = None,
        granted_by: str | None = None,
        reason: str | None = None,
    ) -> PolicyGrant:
        """Create one validated grant with a generated opaque id."""

        normalized_profile_id, grant_type, subject_type, normalized_value = validate_grant_request(
            profile_id=profile_id,
            grant_type=grant_type,
            subject_type=subject_type,
            value=value,
        )
        normalized_actions = validate_grant_actions(grant_type, actions)
        normalized_effect = validate_grant_effect(effect)
        now = time.time()
        ttl = max(1, int(ttl_seconds))
        grant = PolicyGrant(
            grant_id=secrets.token_urlsafe(self._token_bytes),
            profile_id=normalized_profile_id,
            grant_type=grant_type,
            subject_type=subject_type,
            value=normalized_value,
            expires_at=now + ttl,
            ttl_seconds=ttl,
            actions=normalized_actions,
            effect=normalized_effect,
            session_id=session_id,
            user_id=user_id,
            granted_by=granted_by,
            reason=reason,
        )
        with self._lock:
            self._maybe_sweep_expired_locked(now=now)
            self._grants[grant.grant_id] = grant
            self._by_scope.setdefault(_scope(grant), {})[grant.grant_id] = grant
        return grant

    def list_active_grants(
        self,
        *,
        profile_id: str | None = None,
        grant_type: str | None = None,
    ) -> list[PolicyGrant]:
        """Return active grants filtered by profile and grant type."""

        now = time.time()
        with self._lock:
            self._maybe_sweep_expired_locked(now=now)
            return [
                grant
                for grant in self._grants.values()
                if grant.is_active(now)
                and (profile_id is None or grant.profile_id == profile_id)
                and (grant_type is None or grant.grant_type == grant_type)
            ]

    def revoke_grant(self, grant_id: str) -> PolicyGrant | None:
        """Remove one grant by id, returning it when it was still active."""

        with self._lock:
            now = time.time()
            grant = self._remove_locked(grant_id)
        if grant is None or not grant.is_active(now):
            return None
        return grant

    def find_active_grant(
        self,
        *,
        profile_id: str,
        grant_type: str,
        subject_type: str,
        value: str,
        session_id: str | None = None,
    ) -> PolicyGrant | None:
        """Return one active grant matching the normalized subject, if any."""

        try:
            normalized_profile_id, _, _, normalized_value = validate_grant_request(
                profile_id=profile_id,
                grant_type=grant_type,
                subject_type=subject_type,
                value=value,
            )
        except ValueError:
            return None
        sessions = (session_id, None) if session_id is not None else (None,)
        with self._lock:
            now = time.time()
            self._maybe_sweep_expired_locked(now=now)
            for session in sessions:
                key = (normalized_profile_id, grant_type, subject_type, normalized_value, session)
                for grant in self._by_scope.get(key, {}).values():
                    if grant.is_active(now):
                        return grant
        return None

    def _remove_locked(self, grant_id: str) -> PolicyGrant | None:
        """Remove a revoked or expired grant from both indexes under the store lock."""
        grant = self._grants.pop(grant_id, None)
        if grant is not None:
            key = _scope(grant)
            bucket = self._by_scope[key]
            del bucket[grant_id]
            if not bucket:
                del self._by_scope[key]
        return grant

    def _maybe_sweep_expired_locked(self, *, now: float) -> None:
        self._operation_count += 1
        if self._operation_count % self._sweep_interval:
            return
        for _ in range(min(self._max_sweep_entries, len(self._grants))):
            grant_id = next(iter(self._grants))
            if self._grants[grant_id].expires_at <= now:
                self._remove_locked(grant_id)
            else:
                self._grants.move_to_end(grant_id)


def create_policy_grant_store(settings: Mapping[str, Any] | None = None) -> PolicyGrantStore:
    """Create the configured policy grant store backend.

    Defaults to the process-local memory store. Unsupported backends fail
    closed so future persistent backends cannot silently downgrade operator
    intent.
    """

    raw_backend = (settings or {}).get("grant_store_backend")
    if raw_backend is None:
        return InMemoryPolicyGrantStore()
    backend = str(raw_backend).strip().lower()
    if backend in {"memory", "in_memory"}:
        return InMemoryPolicyGrantStore()
    if backend == "sqlite":
        sqlite_path = (settings or {}).get("grant_store_sqlite_path")
        if sqlite_path is None or not str(sqlite_path).strip():
            raise ValueError("grant_store_sqlite_path is required for sqlite policy grant store")
        try:
            from .sqlite import SQLitePolicyGrantStore
        except ModuleNotFoundError as exc:
            if exc.name == "sqlalchemy":
                raise ImportError(
                    "SQLitePolicyGrantStore requires the mcp-unified sqlite extra. "
                    "Install mcp-unified[sqlite] or mcp-unified[gateway]."
                ) from exc
            raise

        return SQLitePolicyGrantStore(
            str(sqlite_path).strip(),
            timeout_seconds=float((settings or {}).get("grant_store_sqlite_timeout_seconds", 30.0)),
            cleanup_interval=int((settings or {}).get("grant_store_cleanup_interval", 64)),
            cleanup_limit=int((settings or {}).get("grant_store_cleanup_limit", 512)),
        )
    raise ValueError(f"unsupported policy grant_store_backend: {raw_backend!r}")


__all__ = [
    "InMemoryPolicyGrantStore",
    "create_policy_grant_store",
]
