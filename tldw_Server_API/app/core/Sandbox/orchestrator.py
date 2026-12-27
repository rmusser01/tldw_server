from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import stat
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.config import settings as app_settings
from tldw_Server_API.app.core.DB_Management.sandbox_artifact_usage import DRIVER_ERRORS
from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock
from tldw_Server_API.app.core.testing import is_truthy

from .models import RunPhase, RunSpec, RunStatus, RuntimeType, Session, SessionSpec, TrustLevel
from .policy import SandboxPolicy, SandboxPolicyConfig, compute_policy_hash
from .store import IdempotencyConflict as StoreIdemConflict
from .store import get_store
from .utils import coerce_optional_nonempty_string

_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    UnicodeDecodeError,
    json.JSONDecodeError,
)
_ARTIFACT_ERRORS: tuple[type[Exception], ...] = (*_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS, *DRIVER_ERRORS)
_ARTIFACT_OPENAT_SUPPORTED = os.open in os.supports_dir_fd and os.mkdir in os.supports_dir_fd

_OWNER_ONLY_DIR_MODE = stat.S_IRWXU
_SAFE_LEGACY_WORKSPACE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


class IdempotencyConflict(Exception):
    def __init__(self, original_id: str, key: str | None = None, prior_created_at: str | None = None, message: str = "Idempotency conflict") -> None:
        super().__init__(message)
        self.original_id = original_id
        self.key = key
        # ISO 8601 timestamp string (UTC) preferred at orchestrator/api layers
        self.prior_created_at = prior_created_at


class SessionActiveRunsConflict(Exception):
    def __init__(self, session_id: str, active_runs: int, message: str = "session_has_active_runs") -> None:
        super().__init__(message)
        self.session_id = str(session_id)
        self.active_runs = max(0, int(active_runs))


def _fingerprint_body(body: dict[str, Any]) -> str:
    try:
        canon = json.dumps(body, sort_keys=True, separators=(",", ":"))
    except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
        # Fallback: string-ify unsafely
        canon = str(body)
    import hashlib

    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


@dataclass
class _IdemRecord:
    key: str
    endpoint: str
    user_key: str
    fingerprint: str
    object_id: str
    response_body: dict[str, Any]
    created_at: float


class SandboxOrchestrator:
    """In-memory orchestrator with idempotency and a simple run queue.

    Not production-grade; intended to be replaced by a pluggable backend.
    """

    def __init__(self, policy: SandboxPolicy | None = None) -> None:
        cfg = SandboxPolicyConfig.from_settings()
        self.policy = policy or SandboxPolicy(cfg)
        self._lock = threading.RLock()
        self._sessions: dict[str, Session] = {}
        # Store backend for runs/idempotency/usage and durable run queue
        self._store = get_store()
        # In-memory run queue caches (L1 over durable store queue).
        # These provide fast access for non-critical operations like wait
        # time estimation and fallback counting when the store is unavailable.
        self._queue: list[tuple[str, float]] = []
        self._enqueue_index: dict[str, float] = {}
        self._queue_meta: dict[str, dict[str, str | None]] = {}
        try:
            self._idem_ttl_sec = int(getattr(app_settings, "SANDBOX_IDEMPOTENCY_TTL_SEC", 600))
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            self._idem_ttl_sec = 600
        # Queue policy
        try:
            import os as _os
            self._queue_max = int(_os.getenv("SANDBOX_QUEUE_MAX_LENGTH") or getattr(app_settings, "SANDBOX_QUEUE_MAX_LENGTH", 100))
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            self._queue_max = 100
        try:
            import os as _os
            self._queue_ttl = int(_os.getenv("SANDBOX_QUEUE_TTL_SEC") or getattr(app_settings, "SANDBOX_QUEUE_TTL_SEC", 120))
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            self._queue_ttl = 120
        self._artifact_gc_lock = threading.RLock()
        self._artifact_gc_last_run_monotonic = 0.0
        self._session_roots: dict[str, str] = {}
        self._artifacts: dict[str, tuple[int, dict[str, int]]] = {}

    # -----------------
    # Idempotency Core
    # -----------------
    def _user_key(self, user_id: Any) -> str:
        try:
            return str(user_id)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            return ""

    def _effective_int_limit(self, env_key: str, settings_attr: str, default: int) -> int:
        try:
            import os as _os
            raw = _os.getenv(env_key)
            if raw is None:
                raw = getattr(app_settings, settings_attr, default)
            return int(raw)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            return int(default)

    def _count_queued_runs(
        self,
        *,
        user_id: str | None = None,
        persona_id: str | None = None,
        workspace_id: str | None = None,
        workspace_group_id: str | None = None,
    ) -> int:
        try:
            return int(self._store.count_runs(
                user_id=user_id,
                persona_id=persona_id,
                workspace_id=workspace_id,
                workspace_group_id=workspace_group_id,
                phase=RunPhase.queued.value,
            ))
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            with self._lock:
                if user_id is None and persona_id is None and workspace_id is None and workspace_group_id is None:
                    return len(self._queue)
                count = 0
                for meta in self._queue_meta.values():
                    if user_id is not None and meta.get("user_id") != user_id:
                        continue
                    if persona_id is not None and meta.get("persona_id") != persona_id:
                        continue
                    if workspace_id is not None and meta.get("workspace_id") != workspace_id:
                        continue
                    if workspace_group_id is not None and meta.get("workspace_group_id") != workspace_group_id:
                        continue
                    count += 1
                return count



    def _check_idem(self, endpoint: str, user_id: Any, idem_key: str | None, body: dict[str, Any]) -> dict[str, Any] | None:
        try:
            return self._store.check_idempotency(endpoint, user_id, idem_key, body)
        except StoreIdemConflict as e:
            # Convert store-level epoch seconds into ISO 8601 for API surfaces
            iso_ct: str | None = None
            try:
                if getattr(e, "created_at", None) is not None:
                    from datetime import datetime, timezone
                    iso_ct = datetime.fromtimestamp(float(e.created_at), tz=timezone.utc).isoformat()
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                iso_ct = None
            raise IdempotencyConflict(e.original_id, key=getattr(e, "key", None), prior_created_at=iso_ct) from e

    def _store_idem(self, endpoint: str, user_id: Any, idem_key: str | None, body: dict[str, Any], object_id: str, response: dict[str, Any]) -> None:
        self._store.store_idempotency(endpoint, user_id, idem_key, body, object_id, response)

    def _session_from_record(self, record: dict[str, Any]) -> Session | None:
        if not isinstance(record, dict):
            return None
        sid = str(record.get("id") or "").strip()
        if not sid:
            return None
        runtime = self.policy.cfg.default_runtime
        runtime_raw = record.get("runtime")
        if runtime_raw:
            try:
                runtime = RuntimeType(str(runtime_raw))
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                runtime = self.policy.cfg.default_runtime
        expires_at = None
        expires_raw = record.get("expires_at")
        if expires_raw:
            try:
                expires_at = datetime.fromisoformat(str(expires_raw))
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                expires_at = None
        cpu_limit = None
        if record.get("cpu_limit") is not None:
            try:
                cpu_limit = float(record.get("cpu_limit"))
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                cpu_limit = None
        memory_mb = None
        if record.get("memory_mb") is not None:
            try:
                memory_mb = int(record.get("memory_mb"))
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                memory_mb = None
        timeout_sec = 300
        if record.get("timeout_sec") is not None:
            try:
                timeout_sec = int(record.get("timeout_sec"))
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                timeout_sec = 300
        trust_level = None
        trust_raw = record.get("trust_level")
        if trust_raw:
            try:
                trust_level = TrustLevel(str(trust_raw))
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                trust_level = None
        return Session(
            id=sid,
            runtime=runtime,
            base_image=(str(record.get("base_image")) if record.get("base_image") is not None else None),
            expires_at=expires_at,
            cpu_limit=cpu_limit,
            memory_mb=memory_mb,
            timeout_sec=timeout_sec,
            network_policy=(str(record.get("network_policy") or "deny_all")),
            env=(
                {str(k): str(v) for k, v in (record.get("env") or {}).items()}
                if isinstance(record.get("env"), dict)
                else {}
            ),
            labels=(
                {str(k): str(v) for k, v in (record.get("labels") or {}).items()}
                if isinstance(record.get("labels"), dict)
                else {}
            ),
            trust_level=trust_level,
            persona_id=(str(record.get("persona_id")) if record.get("persona_id") is not None else None),
            workspace_id=(str(record.get("workspace_id")) if record.get("workspace_id") is not None else None),
            workspace_group_id=(str(record.get("workspace_group_id")) if record.get("workspace_group_id") is not None else None),
            scope_snapshot_id=(str(record.get("scope_snapshot_id")) if record.get("scope_snapshot_id") is not None else None),
        )

    def _drop_cached_session(self, session_id: str) -> None:
        sid = str(session_id or "").strip()
        if not sid:
            return
        with self._lock:
            self._sessions.pop(sid, None)
            self._session_roots.pop(sid, None)

    def get_session(self, session_id: str, *, allow_cache_on_store_error: bool = True) -> Session | None:
        sid = str(session_id or "").strip()
        if not sid:
            return None
        with self._lock:
            cached = self._sessions.get(sid)
        if cached is not None:
            # Validate cache against shared store so cross-node deletes invalidate
            # stale in-process session state.
            try:
                record = self._store.get_session(sid)
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"store.get_session failed during cache validation: {e}")
                if allow_cache_on_store_error:
                    return cached
                return None
            if not isinstance(record, dict):
                self._drop_cached_session(sid)
                return None
            sess = self._session_from_record(record)
            if sess is None:
                self._drop_cached_session(sid)
                return None
            with self._lock:
                self._sessions[sid] = sess
            return sess
        try:
            record = self._store.get_session(sid)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"store.get_session failed: {e}")
            return None
        sess = self._session_from_record(record or {})
        if sess is not None:
            with self._lock:
                self._sessions[sid] = sess
        return sess

    # -----------------
    # Sessions
    # -----------------
    def create_session(self, user_id: Any, spec: SessionSpec, spec_version: str, idem_key: str | None, body: dict[str, Any]) -> Session:
        # Check idempotency storage first
        stored = self._check_idem("sessions", user_id, idem_key, body)
        if stored is not None:
            sid = stored.get("id")
            if sid:
                existing = self.get_session(str(sid))
                if existing is not None:
                    owner = self.get_session_owner(str(sid)) or self._user_key(user_id)
                    with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
                        self._ensure_workspace(owner, str(sid))
                    return existing
            # Fallback reconstruction from idempotency payload.
            runtime = spec.runtime or self.policy.cfg.default_runtime
            runtime_raw = stored.get("runtime")
            if runtime_raw:
                try:
                    runtime = RuntimeType(str(runtime_raw))
                except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                    runtime = spec.runtime or self.policy.cfg.default_runtime
            expires_at = None
            expires_raw = stored.get("expires_at")
            if expires_raw:
                try:
                    expires_at = datetime.fromisoformat(str(expires_raw))
                except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                    expires_at = None
            sid_str = str(stored.get("id", "") or "")
            sess = Session(
                id=sid_str,
                runtime=runtime,
                base_image=(stored.get("base_image") if stored.get("base_image") is not None else spec.base_image),
                expires_at=expires_at,
                cpu_limit=(
                    float(stored.get("cpu_limit"))
                    if stored.get("cpu_limit") is not None
                    else spec.cpu_limit
                ),
                memory_mb=(
                    int(stored.get("memory_mb"))
                    if stored.get("memory_mb") is not None
                    else spec.memory_mb
                ),
                timeout_sec=(
                    int(stored.get("timeout_sec"))
                    if stored.get("timeout_sec") is not None
                    else spec.timeout_sec
                ),
                network_policy=(
                    str(stored.get("network_policy"))
                    if stored.get("network_policy") is not None
                    else spec.network_policy
                ),
                env=(
                    {str(k): str(v) for k, v in (stored.get("env") or {}).items()}
                    if isinstance(stored.get("env"), dict)
                    else dict(spec.env or {})
                ),
                labels=(
                    {str(k): str(v) for k, v in (stored.get("labels") or {}).items()}
                    if isinstance(stored.get("labels"), dict)
                    else dict(spec.labels or {})
                ),
                trust_level=(
                    TrustLevel(str(stored.get("trust_level")))
                    if stored.get("trust_level") is not None
                    else spec.trust_level
                ),
                persona_id=(
                    str(stored.get("persona_id"))
                    if stored.get("persona_id") is not None
                    else spec.persona_id
                ),
                workspace_id=(
                    str(stored.get("workspace_id"))
                    if stored.get("workspace_id") is not None
                    else spec.workspace_id
                ),
                workspace_group_id=(
                    str(stored.get("workspace_group_id"))
                    if stored.get("workspace_group_id") is not None
                    else spec.workspace_group_id
                ),
                scope_snapshot_id=(
                    str(stored.get("scope_snapshot_id"))
                    if stored.get("scope_snapshot_id") is not None
                    else spec.scope_snapshot_id
                ),
            )
            owner = self.get_session_owner(sid_str) or self._user_key(user_id)
            ws_path = None
            with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
                ws_path = self._ensure_workspace(owner, sid_str)
            with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
                self._store.put_session(
                    owner,
                    session_id=sid_str,
                    runtime=sess.runtime.value if sess.runtime else None,
                    base_image=sess.base_image,
                    cpu_limit=sess.cpu_limit,
                    memory_mb=sess.memory_mb,
                    timeout_sec=sess.timeout_sec,
                    network_policy=sess.network_policy,
                    env=sess.env,
                    labels=sess.labels,
                    trust_level=(sess.trust_level.value if sess.trust_level else None),
                    expires_at_iso=(sess.expires_at.isoformat() if sess.expires_at else None),
                    workspace_path=ws_path,
                    persona_id=sess.persona_id,
                    workspace_id=sess.workspace_id,
                    workspace_group_id=sess.workspace_group_id,
                    scope_snapshot_id=sess.scope_snapshot_id,
                )
            with self._lock:
                self._sessions[sid_str] = sess
            return sess

        # Create a new session (workspace optional in scaffold)
        sid = str(uuid.uuid4())
        expires_at: datetime | None = None
        try:
            ttl_sec = int(getattr(app_settings, "SANDBOX_SESSION_TTL_SEC", 0))
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            ttl_sec = 0
        if ttl_sec and ttl_sec > 0:
            expires_at = datetime.utcnow() + timedelta(seconds=int(ttl_sec))
        sess = Session(
            id=sid,
            runtime=spec.runtime or self.policy.cfg.default_runtime,
            base_image=spec.base_image,
            expires_at=expires_at,
            cpu_limit=spec.cpu_limit,
            memory_mb=spec.memory_mb,
            timeout_sec=spec.timeout_sec,
            network_policy=spec.network_policy,
            env=dict(spec.env or {}),
            labels=dict(spec.labels or {}),
            trust_level=spec.trust_level,
            persona_id=spec.persona_id,
            workspace_id=spec.workspace_id,
            workspace_group_id=spec.workspace_group_id,
            scope_snapshot_id=spec.scope_snapshot_id,
        )
        owner = self._user_key(user_id)
        ws_path = None
        with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
            ws_path = self._ensure_workspace(owner, sid)
        with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
            self._store.put_session(
                owner,
                session_id=sid,
                runtime=sess.runtime.value if sess.runtime else None,
                base_image=sess.base_image,
                cpu_limit=sess.cpu_limit,
                memory_mb=sess.memory_mb,
                timeout_sec=sess.timeout_sec,
                network_policy=sess.network_policy,
                env=sess.env,
                labels=sess.labels,
                trust_level=(sess.trust_level.value if sess.trust_level else None),
                expires_at_iso=(sess.expires_at.isoformat() if sess.expires_at else None),
                workspace_path=ws_path,
                persona_id=sess.persona_id,
                workspace_id=sess.workspace_id,
                workspace_group_id=sess.workspace_group_id,
                scope_snapshot_id=sess.scope_snapshot_id,
            )
        with self._lock:
            self._sessions[sid] = sess
        # Store idempotent response body
        resp = {
            "id": sid,
            "runtime": sess.runtime.value,
            "base_image": sess.base_image,
            "cpu_limit": sess.cpu_limit,
            "memory_mb": sess.memory_mb,
            "timeout_sec": sess.timeout_sec,
            "network_policy": sess.network_policy,
            "env": dict(sess.env or {}),
            "labels": dict(sess.labels or {}),
            "trust_level": (sess.trust_level.value if sess.trust_level else None),
            "expires_at": (sess.expires_at.isoformat() if sess.expires_at else None),
            "persona_id": sess.persona_id,
            "workspace_id": sess.workspace_id,
            "workspace_group_id": sess.workspace_group_id,
            "scope_snapshot_id": sess.scope_snapshot_id,
        }
        self._store_idem("sessions", user_id, idem_key, body, sid, resp)
        return sess

    # -----------------
    # Runs
    # -----------------
    def enqueue_run(self, user_id: Any, spec: RunSpec, spec_version: str, idem_key: str | None, body: dict[str, Any]) -> RunStatus:
        # Check idempotency
        stored = self._check_idem("runs", user_id, idem_key, body)
        if stored is not None:
            rid = stored.get("id", "")
            # Return stored status if available
            try:
                st = self._store.get_run(rid)
                if st:
                    return st
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                pass
            # Otherwise synthesize minimal queued status
            stored_policy_hash = stored.get("policy_hash")
            policy_hash = (
                stored_policy_hash.strip()
                if isinstance(stored_policy_hash, str) and stored_policy_hash.strip()
                else None
            )
            if policy_hash is None:
                try:
                    policy_hash = compute_policy_hash(self.policy.cfg)
                except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                    policy_hash = None
            return RunStatus(
                id=rid,
                phase=RunPhase.queued,
                spec_version=spec_version,
                runtime=spec.runtime,
                base_image=spec.base_image,
                session_id=spec.session_id,
                persona_id=spec.persona_id,
                workspace_id=spec.workspace_id,
                workspace_group_id=spec.workspace_group_id,
                scope_snapshot_id=spec.scope_snapshot_id,
                policy_hash=policy_hash,
            )

        # Enforce queue capacity: prune TTL then check max length
        self._prune_queue_ttl()
        owner_key = self._user_key(user_id)
        persona_key = str(spec.persona_id).strip() if spec.persona_id else None
        workspace_key = str(spec.workspace_id).strip() if spec.workspace_id else None
        workspace_group_key = str(spec.workspace_group_id).strip() if spec.workspace_group_id else None
        with self._lock:
            # Read effective queue capacity at call time to honor per-test env overrides
            effective_queue_max = self._effective_int_limit(
                "SANDBOX_QUEUE_MAX_LENGTH",
                "SANDBOX_QUEUE_MAX_LENGTH",
                100,
            )
            retry_after = max(
                1,
                self._effective_int_limit(
                    "SANDBOX_QUEUE_TTL_SEC",
                    "SANDBOX_QUEUE_TTL_SEC",
                    120,
                ),
            )
            # If max length is <= 0, treat as no capacity (force backpressure)
            queued_global = self._count_queued_runs()
            if effective_queue_max <= 0 or queued_global >= effective_queue_max:
                raise QueueFull(
                    retry_after=retry_after,
                    reason="queue_capacity_exceeded",
                    quota_scope="global",
                    limit=effective_queue_max,
                )

            per_user_limit = self._effective_int_limit(
                "SANDBOX_QUEUE_MAX_PER_USER",
                "SANDBOX_QUEUE_MAX_PER_USER",
                0,
            )
            if per_user_limit > 0:
                queued_for_user = self._count_queued_runs(user_id=owner_key)
                if queued_for_user >= per_user_limit:
                    raise QueueFull(
                        retry_after=retry_after,
                        reason="user_queue_quota_exceeded",
                        quota_scope="user_id",
                        limit=per_user_limit,
                    )

            per_persona_limit = self._effective_int_limit(
                "SANDBOX_QUEUE_MAX_PER_PERSONA",
                "SANDBOX_QUEUE_MAX_PER_PERSONA",
                0,
            )
            if per_persona_limit > 0 and persona_key:
                queued_for_persona = self._count_queued_runs(persona_id=persona_key)
                if queued_for_persona >= per_persona_limit:
                    raise QueueFull(
                        retry_after=retry_after,
                        reason="persona_queue_quota_exceeded",
                        quota_scope="persona_id",
                        limit=per_persona_limit,
                    )

            per_workspace_limit = self._effective_int_limit(
                "SANDBOX_QUEUE_MAX_PER_WORKSPACE",
                "SANDBOX_QUEUE_MAX_PER_WORKSPACE",
                0,
            )
            if per_workspace_limit > 0 and workspace_key:
                queued_for_workspace = self._count_queued_runs(workspace_id=workspace_key)
                if queued_for_workspace >= per_workspace_limit:
                    raise QueueFull(
                        retry_after=retry_after,
                        reason="workspace_queue_quota_exceeded",
                        quota_scope="workspace_id",
                        limit=per_workspace_limit,
                    )

            per_workspace_group_limit = self._effective_int_limit(
                "SANDBOX_QUEUE_MAX_PER_WORKSPACE_GROUP",
                "SANDBOX_QUEUE_MAX_PER_WORKSPACE_GROUP",
                0,
            )
            if per_workspace_group_limit > 0 and workspace_group_key:
                queued_for_workspace_group = self._count_queued_runs(workspace_group_id=workspace_group_key)
                if queued_for_workspace_group >= per_workspace_group_limit:
                    raise QueueFull(
                        retry_after=retry_after,
                        reason="workspace_group_queue_quota_exceeded",
                        quota_scope="workspace_group_id",
                        limit=per_workspace_group_limit,
                    )

        # Create new run in queued state
        rid = str(uuid.uuid4())
        try:
            policy_hash = compute_policy_hash(self.policy.cfg)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            policy_hash = None
        status = RunStatus(
            id=rid,
            phase=RunPhase.queued,
            spec_version=spec_version,
            runtime=spec.runtime,
            base_image=spec.base_image,
            session_id=spec.session_id,
            persona_id=spec.persona_id,
            workspace_id=spec.workspace_id,
            workspace_group_id=spec.workspace_group_id,
            scope_snapshot_id=spec.scope_snapshot_id,
            policy_hash=policy_hash,
        )
        # Optional: estimated start time based on queue length and a per-run estimate
        try:
            from datetime import datetime, timedelta
            per_run = int(getattr(app_settings, "SANDBOX_QUEUE_ESTIMATED_WAIT_PER_RUN_SEC", 5))
            with self._lock:
                q_len = len(self._queue)
            status.estimated_start_time = datetime.utcnow() + timedelta(seconds=max(0, q_len) * max(0, per_run))
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            pass

        # Enqueue and persist
        with self._lock:
            ts = time.time()
            self._queue.append((rid, ts))
            self._enqueue_index[rid] = ts
            self._queue_meta[rid] = {
                "user_id": owner_key,
                "persona_id": persona_key,
                "workspace_id": workspace_key,
                "workspace_group_id": workspace_group_key,
            }
        try:
            self._store.put_run(user_id, status)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"store.put_run failed: {e}")
        # Persist to durable queue for cross-restart recovery
        try:
            self._store.enqueue_run(rid, owner_key, priority=0)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"store.enqueue_run failed: {e}")
        self._store_idem("runs", user_id, idem_key, body, rid, {
            "id": rid,
            "phase": status.phase.value,
            "spec_version": spec_version,
            "runtime": spec.runtime.value if spec.runtime else None,
            "base_image": spec.base_image,
            "session_id": spec.session_id,
            "persona_id": spec.persona_id,
            "workspace_id": spec.workspace_id,
            "workspace_group_id": spec.workspace_group_id,
            "scope_snapshot_id": spec.scope_snapshot_id,
            "policy_hash": status.policy_hash,
            "exit_code": status.exit_code,
        })
        return status

    def _prune_queue_ttl(self) -> None:
        """Drop queued runs older than TTL and mark them expired."""
        try:
            ttl = max(1, int(self._queue_ttl))
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            ttl = 120
        now = time.time()
        expired: list[str] = []
        with self._lock:
            kept: list[tuple[str, float]] = []
            for rid, ts in self._queue:
                if now - ts > ttl:
                    expired.append(rid)
                else:
                    kept.append((rid, ts))
            self._queue = kept
            for rid in expired:
                with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
                    self._enqueue_index.pop(rid, None)
                    self._queue_meta.pop(rid, None)
        if not expired:
            return
        # Remove expired entries from durable queue
        for rid in expired:
            with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
                self._store.remove_from_queue(rid)
        from datetime import datetime
        for rid in expired:
            try:
                st = self._store.get_run(rid)
                if st and st.phase == RunPhase.queued:
                    st.phase = RunPhase.failed
                    st.message = "queue_ttl_expired"
                    st.finished_at = datetime.utcnow()
                    self._store.update_run(st)
                    # Metrics: TTL expiry, include runtime label if available
                    try:
                        from tldw_Server_API.app.core.Metrics import increment_counter as _inc
                        rt_label = None
                        try:
                            rt_label = st.runtime.value if getattr(st, "runtime", None) else None
                        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                            rt_label = None
                        labels = {"component": "sandbox", "reason": "queue_ttl_expired"}
                        if rt_label:
                            labels["runtime"] = rt_label
                        _inc("sandbox_queue_ttl_expired_total", labels=labels)
                    except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                        pass
                    try:
                        from .streams import get_hub
                        get_hub().publish_event(rid, "end", {"exit_code": None, "reason": "queue_ttl_expired"})
                    except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                        pass
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                continue

    def get_enqueue_time(self, run_id: str) -> float | None:
        with self._lock:
            return self._enqueue_index.get(run_id)

    # -----------------
    # Lookups (stubs)
    # -----------------
    def get_run(self, run_id: str) -> RunStatus | None:
        try:
            return self._store.get_run(run_id)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"store.get_run failed: {e}")
            return None

    def update_run(self, run_id: str, status: RunStatus) -> None:
        try:
            self._store.update_run(status)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"store.update_run failed: {e}")
        # Cleanup enqueue index and durable queue when leaving queued phase
        try:
            if status.phase != RunPhase.queued:
                with self._lock:
                    self._enqueue_index.pop(run_id, None)
                    self._queue_meta.pop(run_id, None)
                    if self._queue:
                        self._queue = [(rid, ts) for (rid, ts) in self._queue if rid != run_id]
                with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
                    self._store.remove_from_queue(run_id)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            pass

    def try_claim_run(self, run_id: str, *, worker_id: str, lease_seconds: int = 30) -> RunStatus | None:
        try:
            return self._store.try_claim_run(str(run_id), worker_id=str(worker_id), lease_seconds=int(lease_seconds))
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"store.try_claim_run failed: {e}")
            return None

    def cancel_queued_run(self, run_id: str) -> bool:
        """Fence queued execution in the durable store before acknowledging cancel."""
        if not self._store.cancel_queued_run(run_id):
            return False
        status = self._store.get_run(run_id)
        if status is not None:
            self.update_run(run_id, status)
        return True

    def renew_run_claim(self, run_id: str, *, worker_id: str, lease_seconds: int = 30) -> bool:
        try:
            return bool(self._store.renew_run_claim(str(run_id), worker_id=str(worker_id), lease_seconds=int(lease_seconds)))
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"store.renew_run_claim failed: {e}")
            return False

    def release_run_claim(self, run_id: str, *, worker_id: str) -> bool:
        try:
            return bool(self._store.release_run_claim(str(run_id), worker_id=str(worker_id)))
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"store.release_run_claim failed: {e}")
            return False

    def try_admit_run_start(
        self,
        run_id: str,
        *,
        worker_id: str,
        max_active_runs: int,
        lease_seconds: int = 30,
        max_active_per_user: int = 0,
        max_active_per_persona: int = 0,
        max_active_per_workspace: int = 0,
        max_active_per_workspace_group: int = 0,
    ) -> RunStatus | None:
        try:
            return self._store.try_admit_run_start(
                str(run_id),
                worker_id=str(worker_id),
                max_active_runs=int(max_active_runs),
                lease_seconds=int(lease_seconds),
                max_active_per_user=int(max_active_per_user),
                max_active_per_persona=int(max_active_per_persona),
                max_active_per_workspace=int(max_active_per_workspace),
                max_active_per_workspace_group=int(max_active_per_workspace_group),
            )
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"store.try_admit_run_start failed: {e}")
            return None

    def get_run_owner(self, run_id: str) -> str | None:
        try:
            return self._store.get_run_owner(run_id)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"store.get_run_owner failed: {e}")
            return None

    def get_session_owner(self, session_id: str) -> str | None:
        try:
            return self._store.get_session_owner(str(session_id))
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"store.get_session_owner failed: {e}")
            return None

    def _prune_expired_sessions(self) -> None:
        now = datetime.utcnow()
        expired: list[str] = []
        with self._lock:
            for sid, sess in list(self._sessions.items()):
                if sess.expires_at and sess.expires_at <= now:
                    expired.append(sid)
        for sid in expired:
            try:
                self.destroy_session(sid)
            except SessionActiveRunsConflict:
                continue
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                continue

    def destroy_session(self, session_id: str, *, remove_workspace_tree: bool = True) -> bool:
        sid = str(session_id or "").strip()
        if not sid:
            return False
        active_runs = (
            self.count_runs(session_id=sid, phase=RunPhase.queued.value)
            + self.count_runs(session_id=sid, phase=RunPhase.starting.value)
            + self.count_runs(session_id=sid, phase=RunPhase.running.value)
        )
        if active_runs > 0:
            raise SessionActiveRunsConflict(session_id=sid, active_runs=active_runs)
        run_rows: list[dict] = []
        offset = 0
        page_size = 500
        while True:
            rows = self.list_runs(session_id=sid, limit=page_size, offset=offset, sort_desc=False)
            if not rows:
                break
            run_rows.extend(rows)
            if len(rows) < page_size:
                break
            offset += page_size
        ws_path = None
        removed = False
        store_row = None
        with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
            store_row = self._store.get_session(sid)
        with self._lock:
            if sid in self._sessions:
                self._sessions.pop(sid, None)
                removed = True
            ws_path = self._session_roots.pop(sid, None)
        if not ws_path and isinstance(store_row, dict):
            try:
                ws_candidate = store_row.get("workspace_path")
                if ws_candidate:
                    ws_path = str(ws_candidate)
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                ws_path = None
        store_removed = False
        with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
            store_removed = bool(self._store.delete_session(sid))
        for row in run_rows:
            try:
                rid = str(row.get("id") or "").strip()
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                rid = ""
            if not rid:
                continue
            try:
                owner = str(row.get("user_id") or "").strip() or "unknown"
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                owner = "unknown"
            with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
                self._remove_run_artifacts(rid, owner=owner, decrement_usage=True)
        if remove_workspace_tree and ws_path:
            with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
                ws_path_obj = Path(str(ws_path))
                session_root = ws_path_obj.parent if ws_path_obj.name == "workspace" else ws_path_obj
                shutil.rmtree(session_root, ignore_errors=True)
        return bool(removed or store_removed)

    # -----------------
    # Artifacts
    # -----------------
    def _artifact_root(self) -> Path:
        root = os.getenv("SANDBOX_SHARED_ARTIFACTS_DIR")
        if not root:
            try:
                root = getattr(app_settings, "SANDBOX_ROOT_DIR", None)
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                root = None
        if not root:
            try:
                proj = getattr(app_settings, "PROJECT_ROOT", ".")
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                proj = "."
            root = Path(str(proj)) / "tmp_dir" / "sandbox"
        return Path(str(root))

    def _effective_artifact_ttl_hours(self) -> int:
        try:
            raw = os.getenv("SANDBOX_ARTIFACT_TTL_HOURS")
            if raw is None:
                raw = getattr(app_settings, "SANDBOX_ARTIFACT_TTL_HOURS", 24)
            return max(0, int(raw))
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            return 24

    def _effective_artifact_janitor_interval_sec(self) -> int:
        try:
            raw = os.getenv("SANDBOX_ARTIFACT_JANITOR_INTERVAL_SEC")
            if raw is None:
                raw = getattr(app_settings, "SANDBOX_ARTIFACT_JANITOR_INTERVAL_SEC", 30)
            return max(0, int(raw))
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            return 30

    def _artifact_lock(self, owner: str) -> FileLock:
        """Serialize publication, cleanup and repair across workers sharing the volume."""
        digest = hashlib.sha256(owner.encode("utf-8")).hexdigest()
        return FileLock(self._artifact_root() / f".artifact-{digest}.lock")

    @staticmethod
    def _artifact_sizes(art_dir: Path) -> dict[str, int]:
        """Read regular file sizes. Propagate incomplete walks instead of undercounting."""
        sizes: dict[str, int] = {}
        pending = [art_dir]
        while pending:
            directory = pending.pop()
            with os.scandir(directory) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    info = path.stat(follow_symlinks=False)
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(path)
                    elif stat.S_ISREG(info.st_mode):
                        sizes[path.relative_to(art_dir).as_posix()] = info.st_size
        return sizes

    @staticmethod
    def _artifact_subdirectory_exists(directory: Path) -> bool:
        """A missing lookup proves absence only when the parent agrees."""
        try:
            info = directory.stat(follow_symlinks=False)
        except FileNotFoundError:
            with os.scandir(directory.parent) as entries:
                if any(entry.name == directory.name for entry in entries):
                    raise
            return False
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError("Invalid artifact directory")
        return True

    def _owner_artifact_bytes(self, owner: str, *, owner_listed: bool) -> int | None:
        """Scan just one locked owner. A missing runs tree represents an empty owner."""
        runs = self._artifact_root() / owner / "runs"
        if self._artifact_path_has_symlink_ancestor(runs):
            raise ValueError("Invalid artifact directory")
        # Confirm a database-only owner is still absent under the lock. Reuse
        # the root listing so many empty owners do not cause quadratic scans.
        if not owner_listed:
            try:
                runs.parent.stat(follow_symlinks=False)
            except FileNotFoundError:
                self._artifact_root().stat()
                return None
        if not self._artifact_subdirectory_exists(runs):
            return None
        total = 0
        for run_dir in runs.iterdir():
            if not stat.S_ISDIR(run_dir.stat(follow_symlinks=False).st_mode):
                continue
            directory = run_dir / "artifacts"
            if self._artifact_subdirectory_exists(directory):
                total += sum(self._artifact_sizes(directory).values())
        return total

    def _pending_artifact(self, owner: str) -> Path:
        """Return the owner-locked staging slot, also used to mark unfinished cleanup."""
        return self._artifact_root() / owner / "runs" / ".artifact-pending"

    def _repair_owner(self, owner: str, *, owner_listed: bool = True) -> tuple[bool, int]:
        """Resolve a stale reservation from a complete snapshot while holding the lock."""
        disk_bytes = self._owner_artifact_bytes(owner, owner_listed=owner_listed)
        stored_bytes = self._store.get_user_artifact_bytes(owner)
        delta = (disk_bytes or 0) - stored_bytes
        if delta:
            self._store.increment_user_artifact_bytes(owner, delta)
        # An incomplete worker may have already charged this unpublished file.
        # Leave the marker intact until both the scan and the adjustment succeed.
        self._pending_artifact(owner).unlink(missing_ok=True)
        return disk_bytes is not None, delta

    def _remove_run_artifacts(
        self,
        run_id: str,
        *,
        owner: str,
        decrement_usage: bool = True,
    ) -> dict[str, int]:
        """Serialize removal with publication so two janitors cannot both debit a run."""
        owner = owner or "unknown"
        art_dir = self._artifact_dir(owner, run_id)
        empty = {"removed_runs": 0, "removed_files": 0, "removed_bytes": 0}
        try:
            with self._artifact_lock(owner):
                if self._artifact_path_has_symlink_ancestor(art_dir):
                    return empty
                pending = self._pending_artifact(owner)
                if pending.exists():
                    self._repair_owner(owner)
                if not art_dir.exists():
                    return empty
                sizes = self._artifact_sizes(art_dir)
                removed_bytes = sum(sizes.values())
                if decrement_usage and removed_bytes:
                    # A partial delete or lost debit reply needs the same
                    # locked rescan as an interrupted publication.
                    pending.touch(mode=0o600, exist_ok=False)
                shutil.rmtree(art_dir)
                with self._lock:
                    self._artifacts.pop(run_id, None)
                if decrement_usage and removed_bytes:
                    self._store.increment_user_artifact_bytes(owner, -removed_bytes)
                    pending.unlink()
                return {"removed_runs": 1, "removed_files": len(sizes), "removed_bytes": removed_bytes}
        except _ARTIFACT_ERRORS as exc:
            logger.warning("Sandbox artifact cleanup incomplete ({})", type(exc).__name__)
            return empty

    def _maybe_prune_expired_artifacts(self) -> None:
        with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
            self.prune_expired_artifacts(force=False)

    def prune_expired_artifacts(
        self,
        *,
        force: bool = False,
        now_utc: datetime | None = None,
    ) -> dict[str, int]:
        start_monotonic = time.monotonic()
        ttl_hours = self._effective_artifact_ttl_hours()
        interval_sec = self._effective_artifact_janitor_interval_sec()
        now_monotonic = time.monotonic()
        with self._artifact_gc_lock:
            if not force and interval_sec > 0 and (now_monotonic - self._artifact_gc_last_run_monotonic) < interval_sec:
                return {"removed_runs": 0, "removed_files": 0, "removed_bytes": 0}
            self._artifact_gc_last_run_monotonic = now_monotonic

        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        cutoff = now - timedelta(hours=ttl_hours)
        removed_runs = 0
        removed_files = 0
        removed_bytes = 0
        offset = 0
        page_size = 500
        while True:
            try:
                rows = self._store.list_runs(limit=page_size, offset=offset, sort_desc=False)
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                rows = []
            if not rows:
                break
            for row in rows:
                try:
                    phase = str(row.get("phase") or "")
                except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                    phase = ""
                if phase not in {
                    RunPhase.completed.value,
                    RunPhase.failed.value,
                    RunPhase.killed.value,
                    RunPhase.timed_out.value,
                }:
                    continue
                try:
                    rid = str(row.get("id") or "").strip()
                except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                    rid = ""
                if not rid:
                    continue
                terminal_iso = row.get("finished_at") or row.get("started_at")
                terminal_dt = None
                try:
                    if isinstance(terminal_iso, datetime):
                        terminal_dt = terminal_iso
                    elif terminal_iso:
                        terminal_dt = datetime.fromisoformat(str(terminal_iso))
                except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                    terminal_dt = None
                if terminal_dt is not None and terminal_dt.tzinfo is None:
                    terminal_dt = terminal_dt.replace(tzinfo=timezone.utc)
                if terminal_dt is None or terminal_dt > cutoff:
                    continue
                try:
                    owner = str(row.get("user_id") or "").strip() or "unknown"
                except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                    owner = "unknown"
                removed = self._remove_run_artifacts(rid, owner=owner, decrement_usage=True)
                removed_runs += int(removed.get("removed_runs", 0) or 0)
                removed_files += int(removed.get("removed_files", 0) or 0)
                removed_bytes += int(removed.get("removed_bytes", 0) or 0)
            if len(rows) < page_size:
                break
            offset += page_size
        summary = {
            "removed_runs": int(removed_runs),
            "removed_files": int(removed_files),
            "removed_bytes": int(removed_bytes),
        }
        try:
            from tldw_Server_API.app.core.Metrics import increment_counter as _inc
            from tldw_Server_API.app.core.Metrics import observe_histogram as _obs

            labels = {"mode": ("force" if force else "opportunistic")}
            _inc("sandbox_artifact_janitor_runs_total", labels=labels)
            if removed_runs > 0:
                _inc("sandbox_artifact_janitor_removed_runs_total", value=float(removed_runs), labels=labels)
            if removed_files > 0:
                _inc("sandbox_artifact_janitor_removed_files_total", value=float(removed_files), labels=labels)
            if removed_bytes > 0:
                _inc("sandbox_artifact_janitor_removed_bytes_total", value=float(removed_bytes), labels=labels)
            _obs(
                "sandbox_artifact_janitor_duration_ms",
                value=max(0.0, (time.monotonic() - start_monotonic) * 1000.0),
                labels=labels,
            )
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            pass
        return summary

    def reconcile_artifact_usage(self) -> dict[str, int]:
        """Repair only fully observed balances, keeping the owner locked through adjustment."""
        start_monotonic = time.monotonic()
        listed_owners: set[str] = set()
        root = self._artifact_root()
        try:
            with os.scandir(root) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        listed_owners.add(entry.name)
        except OSError as exc:
            # A missing or disconnected shared volume is not proof of zero usage.
            logger.warning("Sandbox artifact root unavailable ({})", type(exc).__name__)
            return {"scanned_users": 0, "corrected_users": 0, "corrected_bytes": 0, "disk_users": 0}

        usage_users = listed_owners.copy()
        offset = 0
        page_size = 500
        while True:
            try:
                rows = self._store.list_usage(limit=page_size, offset=offset, sort_desc=False)
            except _ARTIFACT_ERRORS as exc:
                logger.warning("Sandbox usage enumeration incomplete ({})", type(exc).__name__)
                break
            for row in rows:
                uid = str(row.get("user_id") or "").strip()
                if uid:
                    usage_users.add(uid)
            if len(rows) < page_size:
                break
            offset += page_size

        corrected_users = 0
        corrected_bytes = 0
        scanned_users = 0
        disk_users = 0
        for uid in sorted(usage_users):
            if uid in {".", ".."} or "/" in uid or "\\" in uid:
                continue
            try:
                with self._artifact_lock(uid):
                    on_disk, delta = self._repair_owner(uid, owner_listed=uid in listed_owners)
                    disk_users += int(on_disk)
                    scanned_users += 1
                    if delta:
                        corrected_users += 1
                        corrected_bytes += abs(delta)
            except _ARTIFACT_ERRORS as exc:
                logger.warning("Sandbox artifact repair skipped an owner ({})", type(exc).__name__)

        summary = {
            "scanned_users": int(scanned_users),
            "corrected_users": int(corrected_users),
            "corrected_bytes": int(corrected_bytes),
            "disk_users": disk_users,
        }
        try:
            from tldw_Server_API.app.core.Metrics import increment_counter as _inc
            from tldw_Server_API.app.core.Metrics import observe_histogram as _obs

            _inc("sandbox_artifact_reconcile_runs_total")
            if corrected_users > 0:
                _inc("sandbox_artifact_reconcile_corrected_users_total", value=float(corrected_users))
            if corrected_bytes > 0:
                _inc("sandbox_artifact_reconcile_corrected_bytes_total", value=float(corrected_bytes))
            _obs(
                "sandbox_artifact_reconcile_duration_ms",
                value=max(0.0, (time.monotonic() - start_monotonic) * 1000.0),
            )
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            pass
        return summary

    def _artifact_dir(self, user_id: str, run_id: str) -> Path:
        return self._artifact_root() / user_id / "runs" / run_id / "artifacts"

    def _safe_rel(self, p: str) -> str:
        p = p.replace("\\", "/").lstrip("/")
        # prevent path traversal
        parts: list[str] = []
        for comp in p.split('/'):
            if comp in ("", "."):
                continue
            if comp == "..":
                parts.append("_")
            else:
                parts.append(comp)
        return "/".join(parts)

    def _resolve_artifact_file(self, art_dir: Path, rel: str) -> Path | None:
        try:
            if self._artifact_path_has_symlink_ancestor(art_dir):
                return None
            root = art_dir.resolve()
            full = art_dir / rel
            if full.is_symlink():
                return None
            resolved = full.resolve(strict=True)
            if resolved != root and root not in resolved.parents:
                return None
            if not resolved.is_file():
                return None
            return resolved
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            return None

    def _artifact_path_has_symlink_ancestor(self, art_dir: Path) -> bool:
        try:
            root = self._artifact_root().absolute()
            candidate = art_dir.absolute()
            relative = candidate.relative_to(root)
            current = root
            if current.is_symlink():
                return True
            for part in relative.parts:
                current = current / part
                if current.is_symlink():
                    return True
            return False
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            return True

    def _prepare_artifact_write_path(self, art_dir: Path, rel: str) -> Path | None:
        try:
            if self._artifact_path_has_symlink_ancestor(art_dir):
                return None
            root = art_dir.resolve()
            parts = list(Path(rel).parts)
            if not parts:
                return None
            current = art_dir
            for part in parts[:-1]:
                current = current / part
                if current.is_symlink():
                    return None
                if current.exists():
                    if not current.is_dir():
                        return None
                    resolved_current = current.resolve()
                    if resolved_current != root and root not in resolved_current.parents:
                        return None
                    continue
                current.mkdir(mode=_OWNER_ONLY_DIR_MODE, exist_ok=False)
            full = current / parts[-1]
            if full.is_symlink():
                return None
            parent_resolved = full.parent.resolve()
            if parent_resolved != root and root not in parent_resolved.parents:
                return None
            return full
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            return None

    @contextlib.contextmanager
    def _artifact_destination(self, art_dir: Path, rel: str) -> Iterator[tuple[Path, int | None, int]]:
        """Pin the parent while measuring and replacing a regular artifact."""
        full = self._prepare_artifact_write_path(art_dir, rel)
        if full is None:
            raise ValueError("Invalid artifact path")
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        parent_fd = None
        try:
            if _ARTIFACT_OPENAT_SUPPORTED:
                flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | nofollow
                parent_fd = os.open(art_dir, flags)
                for part in Path(rel).parts[:-1]:
                    child = os.open(part, flags, dir_fd=parent_fd)
                    os.close(parent_fd)
                    parent_fd = child
            destination = Path(full.name) if parent_fd is not None else full
            try:
                previous = os.open(
                    str(destination),
                    os.O_RDONLY | nofollow | getattr(os, "O_NONBLOCK", 0),
                    dir_fd=parent_fd,
                )
            except FileNotFoundError:
                old_size = 0
            else:
                try:
                    info = os.fstat(previous)
                    if not stat.S_ISREG(info.st_mode):
                        raise ValueError("Expected regular artifact")
                    old_size = info.st_size
                finally:
                    os.close(previous)
            if self._artifact_path_has_symlink_ancestor(full):
                raise ValueError("Changed artifact path")
            yield destination, parent_fd, old_size
        finally:
            if parent_fd is not None:
                os.close(parent_fd)

    def _publish_artifact(
        self, owner: str, directory: Path, rel: str, data: bytes, remaining: int, user_cap: int
    ) -> int | None:
        """Stage outside the downloadable tree. Charge only the change before atomic rename."""
        with self._artifact_destination(directory, rel) as (destination, parent_fd, previous):
            delta = len(data) - previous
            # A reduced ceiling may leave a run over quota. Replays and
            # shrinking replacements do not require additional capacity.
            if delta > max(0, remaining):
                return None
            staged = self._pending_artifact(owner)
            fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            charging = False
            try:
                with os.fdopen(fd, "wb") as stream:
                    if stream.write(data) != len(data):
                        raise OSError("Short artifact write")
                    stream.flush()
                    os.fsync(stream.fileno())
                if delta:
                    charging = True
                    if not self._store.try_reserve_user_artifact_bytes(owner, delta, user_cap):
                        staged.unlink()
                        return None
                if parent_fd is None and self._artifact_path_has_symlink_ancestor(destination):
                    raise ValueError("Changed artifact path")
                os.replace(staged, destination, dst_dir_fd=parent_fd)
                return delta
            except _ARTIFACT_ERRORS:
                if charging:
                    # The database can commit even when its reply is lost.
                    # A blind inverse adjustment would then also be ambiguous.
                    self._repair_owner(owner)
                else:
                    staged.unlink(missing_ok=True)
                raise

    def store_artifacts(self, run_id: str, items: dict[str, bytes]) -> None:
        """Publish each file under the same owner lock used for repair and pruning."""
        try:
            owner = self._store.get_run_owner(run_id) or "unknown"
            cap_run = (
                self._effective_int_limit(
                    "SANDBOX_MAX_ARTIFACT_BYTES_PER_RUN_MB", "SANDBOX_MAX_ARTIFACT_BYTES_PER_RUN_MB", 32
                )
                * 1024
                * 1024
            )
            cap_user = (
                self._effective_int_limit(
                    "SANDBOX_MAX_ARTIFACT_BYTES_PER_USER_MB", "SANDBOX_MAX_ARTIFACT_BYTES_PER_USER_MB", 128
                )
                * 1024
                * 1024
            )
            directory = self._artifact_dir(owner, run_id)
            with self._artifact_lock(owner):
                if self._artifact_path_has_symlink_ancestor(directory):
                    raise ValueError("Invalid artifact tree")
                directory.mkdir(mode=_OWNER_ONLY_DIR_MODE, parents=True, exist_ok=True)
                if self._pending_artifact(owner).exists():
                    self._repair_owner(owner)
                previous_mtime_ns = directory.stat().st_mtime_ns
                sizes = self._artifact_sizes(directory)
                remaining = cap_run - sum(sizes.values())
                for path in sorted(items):
                    rel = self._safe_rel(path)
                    data = items[path]
                    try:
                        delta = self._publish_artifact(owner, directory, rel, data, remaining, cap_user)
                    except _ARTIFACT_ERRORS as exc:
                        logger.warning("Sandbox artifact publication failed ({})", type(exc).__name__)
                        if self._pending_artifact(owner).exists():
                            break
                        continue
                    if delta is None:
                        break
                    sizes[rel] = len(data)
                    remaining -= delta
                # Nested renames only touch their immediate parent. Touch the run
                # directory with a strictly advancing timestamp so other processes
                # discard older cached sizes even within the same clock tick.
                next_ns = max(time.time_ns(), previous_mtime_ns + 1)
                os.utime(directory, ns=(next_ns, next_ns))
                updated_mtime_ns = directory.stat().st_mtime_ns
                with self._lock:
                    if updated_mtime_ns != previous_mtime_ns:
                        self._artifacts[run_id] = (updated_mtime_ns, sizes)
                    else:
                        self._artifacts.pop(run_id, None)
        except _ARTIFACT_ERRORS as exc:
            logger.warning("Sandbox artifact storage unavailable ({})", type(exc).__name__)

    def list_artifacts(self, run_id: str) -> dict[str, int]:
        self._maybe_prune_expired_artifacts()
        try:
            owner = self._store.get_run_owner(run_id) or "unknown"
            directory = self._artifact_dir(owner, run_id)
            if self._artifact_path_has_symlink_ancestor(directory):
                return {}
            version = directory.stat().st_mtime_ns
            with self._lock:
                cached = self._artifacts.get(run_id)
                if cached is not None and cached[0] == version:
                    return cached[1].copy()
            return self._artifact_sizes(directory)
        except FileNotFoundError:
            return {}
        except _ARTIFACT_ERRORS as exc:
            logger.warning("Sandbox artifact listing unavailable ({})", type(exc).__name__)
            return {}

    def get_artifact(self, run_id: str, path: str) -> bytes | None:
        self._maybe_prune_expired_artifacts()
        owner = None
        try:
            owner = self._store.get_run_owner(run_id)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            owner = None
        art_dir = self._artifact_dir((owner or "unknown"), run_id)
        if path:
            rel = self._safe_rel(path)
            full = self._resolve_artifact_file(art_dir, rel)
            try:
                if full is not None:
                    with open(full, "rb") as f:
                        return f.read()
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                pass
        return None

    def get_artifact_path(self, run_id: str, path: str) -> Path | None:
        self._maybe_prune_expired_artifacts()
        owner = None
        try:
            owner = self._store.get_run_owner(run_id)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            owner = None
        art_dir = self._artifact_dir((owner or "unknown"), run_id)
        rel = self._safe_rel(path)
        return self._resolve_artifact_file(art_dir, rel)

    # -----------------
    # Workspaces
    # -----------------
    @staticmethod
    def _safe_workspace_component(value: Any, *, label: str) -> str:
        raw = str(value or "").strip()
        if not raw:
            raise ValueError(f"{label} is required")
        safe = "".join(c if c.isalnum() or c in "_.-" else "_" for c in raw).strip("._")
        if safe and safe == raw:
            return safe
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return f"{label}_{digest}"

    @staticmethod
    def _legacy_workspace_component(value: Any, *, label: str) -> str:
        raw = str(value or "").strip()
        if not raw or "/" in raw or "\\" in raw:
            raise ValueError(f"{label} is required")
        if not _SAFE_LEGACY_WORKSPACE_COMPONENT_RE.fullmatch(raw):
            raise ValueError(f"invalid {label}")
        return raw

    def _workspace_root(self) -> Path:
        try:
            root = getattr(app_settings, "SANDBOX_ROOT_DIR", None)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            root = None
        if not root:
            try:
                proj = getattr(app_settings, "PROJECT_ROOT", ".")
            except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
                proj = "."
            root = Path(str(proj)) / "tmp_dir" / "sandbox"
        return Path(str(root)).resolve(strict=False)

    def _workspace_path(self, user_id: Any, session_id: str) -> Path:
        root = self._workspace_root()
        user_component = self._safe_workspace_component(user_id, label="user")
        session_component = self._safe_workspace_component(session_id, label="session")
        path = (root / user_component / "sessions" / session_component / "workspace").resolve(strict=False)
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError("workspace path escapes sandbox root") from exc
        return path

    def _legacy_workspace_path(self, user_id: Any, session_id: str) -> Path:
        root = self._workspace_root()
        user_component = self._legacy_workspace_component(user_id, label="user")
        session_component = self._legacy_workspace_component(session_id, label="session")
        path = (root / user_component / "sessions" / session_component / "workspace").resolve(strict=False)
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError("workspace path escapes sandbox root") from exc
        return path

    def _resolve_workspace_path_from_store(self, workspace_path: Any) -> Path | None:
        raw = str(workspace_path or "").strip()
        if not raw:
            return None
        root = self._workspace_root()
        path = Path(raw).resolve(strict=False)
        try:
            path.relative_to(root)
        except ValueError:
            logger.warning("Ignoring sandbox workspace path outside sandbox root: {}", raw)
            return None
        if path.name != "workspace":
            logger.warning("Ignoring sandbox workspace path without workspace leaf: {}", raw)
            return None
        return path

    def _ensure_workspace(self, user_id: Any, session_id: str) -> str:
        ws = self._workspace_path(user_id, session_id)
        ws.mkdir(parents=True, exist_ok=True)
        try:
            bind_workspace = is_truthy(
                str(
                    os.getenv("SANDBOX_DOCKER_BIND_WORKSPACE")
                    or getattr(app_settings, "SANDBOX_DOCKER_BIND_WORKSPACE", "")
                ).strip().lower()
            )
            if bind_workspace:
                os.chmod(ws, _OWNER_ONLY_DIR_MODE)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS:
            pass
        with self._lock:
            self._session_roots[session_id] = str(ws)
        return str(ws)

    def get_session_workspace_path(self, session_id: str, *, allow_cache_on_store_error: bool = True) -> str | None:
        sid = str(session_id or "").strip()
        if not sid:
            return None
        with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
            self._prune_expired_sessions()
        try:
            row = self._store.get_session(sid)
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"store.get_session workspace lookup failed: {e}")
            if not allow_cache_on_store_error:
                return None
            with self._lock:
                ws = self._session_roots.get(sid)
                return ws
        if not isinstance(row, dict):
            self._drop_cached_session(sid)
            return None
        ws_path = row.get("workspace_path")
        if not ws_path:
            owner = row.get("user_id")
            if owner:
                legacy_ws = None
                with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
                    legacy_ws = self._legacy_workspace_path(owner, sid)
                ws_path = str(legacy_ws if legacy_ws and legacy_ws.exists() else self._workspace_path(owner, sid))
        if not ws_path:
            self._drop_cached_session(sid)
            return None
        resolved_ws = self._resolve_workspace_path_from_store(ws_path)
        if resolved_ws is None:
            self._drop_cached_session(sid)
            return None
        ws_str = str(resolved_ws)
        with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
            resolved_ws.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._session_roots[sid] = ws_str
        return ws_str

    def get_session_workspace_path_for_user(self, session_id: str, user_id: str) -> str | None:
        sid = str(session_id or "").strip()
        owner_key = str(user_id or "").strip()
        if not sid or not owner_key:
            return None
        owner = self.get_session_owner(sid)
        if str(owner or "").strip() != owner_key:
            return None
        return self.get_session_workspace_path(sid)

    def list_workspace_paths_for_user_workspace(self, *, user_id: str, workspace_id: str) -> list[str]:
        owner_key = str(user_id or "").strip()
        workspace_key = str(workspace_id or "").strip()
        if not owner_key or not workspace_key:
            return []
        with contextlib.suppress(_SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS):
            self._prune_expired_sessions()
        try:
            paths = self._store.list_workspace_paths_for_user_workspace(
                user_id=owner_key,
                workspace_id=workspace_key,
            )
            resolved_paths = []
            for path in paths:
                resolved = self._resolve_workspace_path_from_store(path)
                if resolved is not None:
                    resolved_paths.append(str(resolved))
            return resolved_paths
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(
                "store.list_workspace_paths_for_user_workspace failed: {}",
                exc,
            )
            return []

    def put_vz_session_control(
        self,
        *,
        session_id: str,
        runtime: str,
        vm_id: str,
        template_id: str | None,
        workspace_mount: str | None,
        agent_ready: bool,
        helper_instance_id: str | None = None,
        helper_started_at: str | None = None,
    ) -> None:
        self._store.put_vz_session_control(
            session_id=str(session_id),
            runtime=str(runtime),
            vm_id=str(vm_id),
            template_id=(str(template_id) if template_id is not None else None),
            workspace_mount=(str(workspace_mount) if workspace_mount is not None else None),
            agent_ready=bool(agent_ready),
            helper_instance_id=coerce_optional_nonempty_string(helper_instance_id),
            helper_started_at=coerce_optional_nonempty_string(helper_started_at),
        )

    def get_vz_session_control(self, session_id: str) -> dict[str, Any] | None:
        return self._store.get_vz_session_control(str(session_id))

    def delete_vz_session_control(self, session_id: str) -> bool:
        return bool(self._store.delete_vz_session_control(str(session_id)))

    def list_vz_session_controls_with_activity(self) -> list[dict[str, Any]]:
        """Read all VZ control fields required for a repair plan."""
        return self._store.list_vz_session_controls_with_activity()

    def delete_idle_vz_session_control(self, session_id: str, vm_id: str) -> bool | None:
        """Delete the observed VM control only if the session remains idle."""
        return self._store.delete_idle_vz_session_control(session_id, vm_id)

    def list_vz_session_controls(self) -> list[dict[str, Any]]:
        rows = self._store.list_vz_session_controls()
        return [dict(row) for row in rows if isinstance(row, dict)]

    # -----------------
    # Admin listing helpers
    # -----------------
    def list_runs(
        self,
        *,
        image_digest: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        persona_id: str | None = None,
        workspace_id: str | None = None,
        workspace_group_id: str | None = None,
        scope_snapshot_id: str | None = None,
        phase: str | None = None,
        started_at_from: str | None = None,
        started_at_to: str | None = None,
        limit: int = 50,
        offset: int = 0,
        sort_desc: bool = True,
    ) -> list[dict]:
        try:
            return self._store.list_runs(
                image_digest=image_digest,
                user_id=user_id,
                session_id=session_id,
                persona_id=persona_id,
                workspace_id=workspace_id,
                workspace_group_id=workspace_group_id,
                scope_snapshot_id=scope_snapshot_id,
                phase=phase,
                started_at_from=started_at_from,
                started_at_to=started_at_to,
                limit=limit,
                offset=offset,
                sort_desc=sort_desc,
            )
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"store.list_runs failed: {e}")
            return []

    def count_runs(
        self,
        *,
        image_digest: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        persona_id: str | None = None,
        workspace_id: str | None = None,
        workspace_group_id: str | None = None,
        scope_snapshot_id: str | None = None,
        phase: str | None = None,
        started_at_from: str | None = None,
        started_at_to: str | None = None,
    ) -> int:
        try:
            return int(self._store.count_runs(
                image_digest=image_digest,
                user_id=user_id,
                session_id=session_id,
                persona_id=persona_id,
                workspace_id=workspace_id,
                workspace_group_id=workspace_group_id,
                scope_snapshot_id=scope_snapshot_id,
                phase=phase,
                started_at_from=started_at_from,
                started_at_to=started_at_to,
            ))
        except _SANDBOX_ORCH_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"store.count_runs failed: {e}")
            return 0


class QueueFull(Exception):
    def __init__(
        self,
        retry_after: int = 30,
        reason: str = "queue_full",
        quota_scope: str | None = None,
        limit: int | None = None,
    ) -> None:
        super().__init__("queue_full")
        self.retry_after = int(retry_after)
        self.reason = str(reason or "queue_full")
        self.quota_scope = str(quota_scope) if quota_scope else None
        self.limit = int(limit) if limit is not None else None
