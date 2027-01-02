"""Durable state for the unified first-run setup flow."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import psutil
from loguru import logger
from pydantic import ValidationError

from tldw_Server_API.app.core.exceptions import FirstRunStateReadError, InvalidFirstRunTransition
from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock
from tldw_Server_API.app.core.Setup.first_run_models import (
    FirstRunChatResult,
    FirstRunStateResponse,
    FirstRunStatus,
)

REQUIRED_FIRST_RUN_STEPS = (
    "setup_path",
    "privacy_security",
    "providers",
    "ingest_defaults",
    "audio_defaults",
    "optional_advanced",
)

TERMINAL_STATE_REASONS = {
    FirstRunStatus.BLOCKED: "state_blocked",
    FirstRunStatus.SKIPPED: "state_skipped",
    FirstRunStatus.COMPLETED: "setup_already_completed",
}
SECRET_KEY_MARKERS = (
    "api_key",
    "apikey",
    "private_key",
    "access_key",
    "auth_key",
    "secret",
    "token",
    "password",
    "credential",
    "authorization",
    "bearer",
)
SENSITIVE_TOKEN_KEY_PREFIXES = frozenset({"access", "api", "auth", "bearer", "private", "refresh", "secret", "session"})
TOKEN_KEY_MARKER = "".join(("tok", "en"))
REDACTION_PLACEHOLDER = "********"
NON_SECRET_BOOLEAN_STEP_MARKERS = frozenset(
    {
        "default_provider_credential_configured",
    }
)


class _InvalidStateFile(ValueError):
    """Keep the exact bytes that failed JSON, encoding or schema validation."""

    def __init__(self, reason: str, content: bytes) -> None:
        super().__init__(reason)
        self.reason = reason
        self.content = content


class FirstRunState(FirstRunStateResponse):
    """Internal state model persisted by FirstRunStateStore."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _default_state() -> FirstRunState:
    now = _now()
    return FirstRunState(
        status=FirstRunStatus.NOT_STARTED,
        current_step=None,
        created_at=now,
        updated_at=now,
    )


def _blocked_recovery_state(*, reason: str) -> FirstRunState:
    now = _now()
    return FirstRunState(
        status=FirstRunStatus.BLOCKED,
        current_step="state_recovery",
        skip_reason="state_file_recovery",
        created_at=now,
        updated_at=now,
        step_data={
            "state_recovery": {
                "reason": reason,
                "quarantined": True,
                "message": "Invalid first-run state was preserved for recovery.",
            }
        },
    )


def _ensure_mutable_state(state: FirstRunState) -> None:
    reason = TERMINAL_STATE_REASONS.get(state.status)
    if reason:
        raise InvalidFirstRunTransition(reason)


def _sync_step_completion(state: FirstRunState, step: str) -> None:
    is_required = step in REQUIRED_FIRST_RUN_STEPS

    if is_required and not _required_step_is_ready(state, step):
        if step in state.completed_steps:
            state.completed_steps.remove(step)
        return

    if step not in state.completed_steps:
        state.completed_steps.append(step)


def _required_step_is_ready(state: FirstRunState, step: str) -> bool:
    step_data = state.step_data.get(step)
    return (
        isinstance(step_data, Mapping)
        and step_data.get("acknowledged") is True
        and any(key != "acknowledged" for key in step_data)
    )


def _ensure_completion_ready(state: FirstRunState) -> None:
    _ensure_mutable_state(state)
    if not state.first_chat.completed:
        raise InvalidFirstRunTransition("first_chat_required")
    missing_steps = [step for step in REQUIRED_FIRST_RUN_STEPS if not _required_step_is_ready(state, step)]
    if missing_steps:
        raise InvalidFirstRunTransition("required_steps_missing:" + ",".join(missing_steps))


def _normalized_key(value: object) -> str:
    return "".join(character for character in str(value).lower() if character.isalnum())


def _key_tokens(value: object) -> list[str]:
    raw_key = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(value))
    return [token for token in re.split(r"[^A-Za-z0-9]+", raw_key.lower()) if token]


def _has_sensitive_token_key_shape(tokens: list[str]) -> bool:
    return any(
        token == TOKEN_KEY_MARKER and index > 0 and tokens[index - 1] in SENSITIVE_TOKEN_KEY_PREFIXES
        for index, token in enumerate(tokens)
    )


def _is_sensitive_key(key: object) -> bool:
    normalized_key = _normalized_key(key)
    tokens = _key_tokens(key)
    for marker in SECRET_KEY_MARKERS:
        normalized_marker = _normalized_key(marker)
        if normalized_marker == TOKEN_KEY_MARKER:
            if normalized_key == TOKEN_KEY_MARKER or _has_sensitive_token_key_shape(tokens):
                return True
            continue
        if normalized_marker in normalized_key:
            return True
    return False


def _is_non_secret_step_marker(key: object, value: Any) -> bool:
    return str(key) in NON_SECRET_BOOLEAN_STEP_MARKERS and isinstance(value, bool)


def _redact_secret_step_data(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: item
            if _is_non_secret_step_marker(key, item)
            else REDACTION_PLACEHOLDER
            if _is_sensitive_key(key)
            else _redact_secret_step_data(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_secret_step_data(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_secret_step_data(item) for item in value]
    return value


class FirstRunStateStore:
    """JSON-backed first-run setup state store."""

    def __init__(
        self,
        path: Path,
        *,
        lock_timeout_seconds: float = 10.0,
        stale_lock_seconds: float = 300.0,
    ) -> None:
        self.path = path
        self.lock_timeout_seconds = lock_timeout_seconds
        self.stale_lock_seconds = stale_lock_seconds

    def load(self) -> FirstRunState:
        """Read valid state without contention, then recheck apparent corruption as a writer."""
        try:
            return self._read_state()
        except _InvalidStateFile:
            pass
        with self._state_lock():
            return self._load_locked()

    def _read_state(self) -> FirstRunState:
        try:
            content = self.path.read_bytes()
        except FileNotFoundError:
            return _default_state()
        except OSError as exc:
            raise FirstRunStateReadError("first_run_state_unavailable") from exc
        try:
            payload = json.loads(content.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise _InvalidStateFile("invalid_encoding", content) from exc
        except json.JSONDecodeError as exc:
            raise _InvalidStateFile("invalid_json", content) from exc
        try:
            return FirstRunState.model_validate(payload)
        except ValidationError as exc:
            raise _InvalidStateFile("invalid_schema", content) from exc

    def _load_locked(self) -> FirstRunState:
        """Publish recovery only for bytes observed while holding the writer lock."""
        try:
            return self._read_state()
        except _InvalidStateFile as exc:
            digest = hashlib.sha256(exc.content).hexdigest()
            quarantine = self.path.with_name(f"{self.path.name}.corrupt-{digest}")
            # Keep the original visible until its quarantine is written and the blocked
            # state can replace it. A retry addresses the same quarantine.
            try:
                self._atomic_write(quarantine, exc.content)
                state = self._save_unlocked(_blocked_recovery_state(reason=exc.reason))
            except OSError as write_exc:
                raise FirstRunStateReadError("first_run_state_unavailable") from write_exc
            logger.warning("Invalid first-run state preserved in quarantine")
            return state

    def _save_unlocked(self, state: FirstRunState) -> FirstRunState:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            state.updated_at = _now()
            self._atomic_write(self.path, state.model_dump_json(indent=2).encode("utf-8"))
        except OSError as exc:
            raise FirstRunStateReadError("first_run_state_unavailable") from exc
        return state

    @staticmethod
    def _atomic_write(path: Path, content: bytes) -> None:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "wb",
                dir=path.parent,
                prefix=f"{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    @contextmanager
    def _state_lock(self) -> Iterator[None]:
        # The native guard keeps its inode. Its OS lock follows the open descriptor
        # and disappears on process exit. The removable marker also fences older writers.
        guard = FileLock(self.path.with_name(f"{self.path.name}.guard"), timeout=self.lock_timeout_seconds)
        deadline = time.monotonic() + self.lock_timeout_seconds
        try:
            acquired = guard.acquire()
        except OSError as exc:
            raise FirstRunStateReadError("first_run_state_unavailable") from exc
        if not acquired:
            raise TimeoutError("first_run_state_lock_timeout")
        try:
            with self._writer_marker(deadline):
                yield
        finally:
            guard.release()

    @contextmanager
    def _writer_marker(self, deadline: float) -> Iterator[None]:
        marker = self.path.with_name(f"{self.path.name}.lock")
        while True:
            try:
                fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                break
            except FileExistsError as exc:
                try:
                    if self._marker_abandoned(marker):
                        marker.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                except OSError as marker_exc:
                    raise FirstRunStateReadError("first_run_state_unavailable") from marker_exc
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("first_run_state_lock_timeout") from exc
                time.sleep(min(remaining, 0.05))
            except OSError as exc:
                raise FirstRunStateReadError("first_run_state_unavailable") from exc

        token = uuid4().hex
        try:
            identity = os.fstat(fd)
        except OSError as exc:
            with suppress(OSError):
                os.close(fd)
            raise FirstRunStateReadError("first_run_state_unavailable") from exc
        published = False
        try:
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    # Omitting wall-clock age lets legacy POSIX writers honor the live PID.
                    json.dump({"pid": os.getpid(), "native_writer_token": token}, handle)
            except OSError as exc:
                raise FirstRunStateReadError("first_run_state_unavailable") from exc
            published = True
            yield
        finally:
            with suppress(OSError):
                if os.path.samestat(identity, marker.stat()) and (
                    not published or self._read_lock_metadata(marker).get("native_writer_token") == token
                ):
                    marker.unlink()

    def _marker_abandoned(self, marker: Path) -> bool:
        metadata = self._read_lock_metadata(marker)
        if isinstance(metadata.get("native_writer_token"), str):
            # Only a native guard holder publishes this marker. We now own that
            # guard, so a previous owner exited before cleaning up its marker.
            return True
        pid = metadata.get("pid")
        if type(pid) is int and 0 < pid <= 2**31 - 1:
            return not psutil.pid_exists(pid)
        created_at = metadata.get("created_at")
        if isinstance(created_at, str):
            with suppress(ValueError):
                timestamp = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                if timestamp.tzinfo is None:
                    timestamp = timestamp.replace(tzinfo=timezone.utc)
                if (_now() - timestamp).total_seconds() > self.stale_lock_seconds:
                    return True
        return time.time() - marker.stat().st_mtime > self.stale_lock_seconds

    @staticmethod
    def _read_lock_metadata(marker: Path) -> dict[str, Any]:
        try:
            metadata = json.loads(marker.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {}
        if type(metadata) is int:
            return {"pid": metadata}
        return metadata if isinstance(metadata, dict) else {}

    def _mutate_state(self, mutator: Callable[[FirstRunState], FirstRunState | None]) -> FirstRunState:
        with self._state_lock():
            state = self._load_locked()
            result = mutator(state)
            state = result if result is not None else state
            return self._save_unlocked(state)

    def update_step(self, step: str, data: dict[str, Any] | None = None) -> FirstRunState:
        """Persist progress for one first-run step and synchronize completion metadata."""

        def _update(state: FirstRunState) -> None:
            _ensure_mutable_state(state)
            if state.status == FirstRunStatus.NOT_STARTED:
                state.status = FirstRunStatus.IN_PROGRESS
            state.current_step = step
            if data is not None:
                state.step_data[step] = _redact_secret_step_data(data)
                if data.get("acknowledged") is True and step not in state.acknowledged_steps:
                    state.acknowledged_steps.append(step)
                elif data.get("acknowledged") is not True and step in state.acknowledged_steps:
                    state.acknowledged_steps.remove(step)
            elif step in REQUIRED_FIRST_RUN_STEPS:
                state.step_data.setdefault(step, {})["acknowledged"] = False
                if step in state.acknowledged_steps:
                    state.acknowledged_steps.remove(step)
            _sync_step_completion(state, step)

        return self._mutate_state(_update)

    def record_first_chat_success(
        self,
        *,
        provider: str,
        model: str,
        response_id: str | None,
    ) -> FirstRunState:
        """Record the successful first chat that unlocks setup completion."""

        def _record(state: FirstRunState) -> None:
            _ensure_mutable_state(state)
            state.status = FirstRunStatus.FIRST_CHAT_COMPLETE
            state.first_chat = FirstRunChatResult(
                completed=True,
                provider=provider,
                model=model,
                response_id=response_id,
                completed_at=_now(),
            )
            _sync_step_completion(state, "first_chat")

        return self._mutate_state(_record)

    def validate_completion_ready(self) -> FirstRunState:
        """Return current state after verifying all completion prerequisites are met."""

        with self._state_lock():
            state = self._load_locked()
            _ensure_completion_ready(state)
            return state

    def mark_completed(self) -> FirstRunState:
        """Mark first-run setup completed when all required gates are satisfied."""

        def _complete(state: FirstRunState) -> None:
            _ensure_completion_ready(state)
            state.status = FirstRunStatus.COMPLETED
            state.completed_at = _now()

        return self._mutate_state(_complete)

    def mark_completed_with_legacy_flag(
        self,
        *,
        mark_legacy_complete: Callable[[], None],
        rollback_first_run_complete: bool = True,
    ) -> FirstRunState:
        """Durably mark first-run complete, then mark the legacy setup flag."""
        with self._state_lock():
            state = self._load_locked()
            _ensure_completion_ready(state)
            previous_state = state.model_copy(deep=True)
            state.status = FirstRunStatus.COMPLETED
            state.completed_at = _now()
            completed_state = self._save_unlocked(state)
            try:
                mark_legacy_complete()
                return completed_state
            except Exception:
                if rollback_first_run_complete:
                    try:
                        self._save_unlocked(previous_state)
                    except Exception:  # noqa: BLE001 - keep original legacy failure
                        logger.exception("Failed to roll back first-run completion state")
                raise

    def mark_skipped(self, *, reason: str | None = None) -> FirstRunState:
        """Mark first-run setup skipped without altering legacy setup flags."""

        def _skip(state: FirstRunState) -> None:
            if state.status == FirstRunStatus.SKIPPED:
                return
            _ensure_mutable_state(state)
            state.status = FirstRunStatus.SKIPPED
            state.skip_reason = reason

        return self._mutate_state(_skip)
