"""Which accounts' background work is paused (TASK-15851): the security-locked and the deactivated.

One per-process snapshot of the blocked user ids, read synchronously from the AuthNZ database at most every
``BLOCKED_OWNER_CACHE_SECONDS``. The read never runs on the caller's thread: one daemon thread does every read
(TASK-15852). On an event-loop thread the current snapshot is returned at once. Off the loop a caller waits for a due
read, for what is left of ``READ_DEADLINE_SECONDS`` at most, and once more for a second read when the first left the
snapshot stale (a lock set in this process while it ran). A read that has run for the whole deadline is hung: nobody
waits for it, and it is replaced once per ``BLOCKED_OWNER_CACHE_SECONDS``. Everything fails open, with a warning:
while the settings do not load the answer is empty, a read that fails pauses nothing new and keeps the last snapshot,
and a first read that has not finished by the deadline lets callers go on with nothing blocked; nothing here raises
into a caller.

Each refresh carries a token ``(started_at, key, reset_count)``. Its result is stored only while its key and reset
count still match and no refresh that started later has stored one, so a refresh that finishes after its deadline
still applies, and one started before ``reset()`` or a fork never does.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.repos import users_repo
from tldw_Server_API.app.core.AuthNZ.settings import get_settings, get_settings_generation

BLOCKED_OWNER_CACHE_SECONDS = 30.0
LOOKUP_TIMEOUT_SECONDS = 2.0
READ_DEADLINE_SECONDS = 2 * LOOKUP_TIMEOUT_SECONDS + 1.0
OWNER_BLOCKED_REASON = "owner_blocked"
REFRESH_THREAD_NAME = "blocked-owners-refresh"
# Owner decisions: the Jobs domains whose work runs for a blocked owner too (2026-11-28, ADR-104), and
# admin_webhooks, whose jobs have no owner (2026-12-26, ADR-364).
PAUSE_EXEMPT_JOB_DOMAINS: frozenset[str] = frozenset(
    {"admin_backups", "admin_webhooks", "maintenance", "byok", "privilege_maps"}
)
_MAX_USER_ID = 2_147_483_647
_monotonic = time.monotonic

_CacheKey = tuple[str, str]  # (AUTH_MODE, DATABASE_URL)
_Token = tuple[float, _CacheKey, int]  # (started_at, key, reset_count)


class _State:
    """The process's snapshot and its refresh bookkeeping; every field is read and written under ``lock``."""

    def __init__(self) -> None:
        self.reset_count = 0
        self.invalidations = 0
        self.key_warned_at: float | None = None
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.clear(None, None)

    def clear(self, key: _CacheKey | None, generation: int | None) -> None:
        """Forget the snapshot: nothing has been read for ``key`` yet."""
        self.key, self.generation = key, generation
        self.ids: frozenset[int] = frozenset()
        self.keys: tuple[str, ...] = ()
        self.fetched_at: float | None = None  # None: stale, the next read refreshes
        self.last_attempt_at: float | None = None  # a failed refresh: the next one is due 30 s after it
        self.first_read_started_at: float | None = None  # set while no read for ``key`` has finished
        self.stored_started_at: float | None = None  # the start of the refresh whose result is stored
        self.refreshing: _Token | None = None
        self.deadline_warned = False

    def invalidate(self) -> None:
        self.fetched_at = self.last_attempt_at = None
        self.invalidations += 1  # a refresh already running stores its result but leaves the snapshot stale


_state = _State()


def _current_key() -> tuple[str, str, int] | None:
    """``(AUTH_MODE, DATABASE_URL, settings generation)``; None, with a warning, when the settings do not load."""
    try:
        settings = get_settings()
        return settings.AUTH_MODE, settings.DATABASE_URL, get_settings_generation()
    except Exception as exc:  # noqa: BLE001 - the background pause fails open
        now = _monotonic()
        with _state.lock:
            warn = _state.key_warned_at is None or now - _state.key_warned_at >= BLOCKED_OWNER_CACHE_SECONDS
            if warn:
                _state.key_warned_at = now
        if warn:
            logger.warning(
                "Background pause off: settings could not be read ({}); work of locked or deactivated accounts may run",
                type(exc).__name__,
            )
        return None


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _due(now: float) -> bool:
    fresh = _state.fetched_at is not None and now - _state.fetched_at < BLOCKED_OWNER_CACHE_SECONDS
    backing_off = _state.last_attempt_at is not None and now - _state.last_attempt_at < BLOCKED_OWNER_CACHE_SECONDS
    return not fresh and not backing_off


def _refresh(token: _Token, invalidations: int, database_url: str, auth_mode: str) -> None:
    """Read the blocked ids and store them if ``token`` is still current; never raises."""
    ids: frozenset[int] = frozenset()
    keys: tuple[str, ...] = ()
    error: Exception | None = None
    try:
        ids = frozenset(
            users_repo.read_blocked_user_ids_sync(
                database_url, auth_mode=auth_mode, timeout_seconds=LOOKUP_TIMEOUT_SECONDS
            )
        )
        keys = tuple(sorted(str(i) for i in ids))
    except Exception as exc:  # noqa: BLE001 - the background pause fails open
        error = exc
    started_at, key, reset_count = token
    cond = _state.cond
    with cond:
        if _state.refreshing is token:
            _state.refreshing = None
        current = (
            key == _state.key
            and reset_count == _state.reset_count
            and (_state.stored_started_at is None or started_at >= _state.stored_started_at)
        )
        first_failure = _state.stored_started_at is None
        known = len(_state.ids)
        if current:
            _state.first_read_started_at = None
            if error is None:
                _state.ids, _state.keys, _state.stored_started_at = ids, keys, started_at
                _state.last_attempt_at = None
                if invalidations == _state.invalidations:
                    _state.fetched_at = started_at
            elif invalidations == _state.invalidations:  # invalidated since it began: the next read retries at once
                _state.last_attempt_at = started_at
        cond.notify_all()
    if not current or error is None:
        return
    if first_failure:
        logger.warning(
            "Background pause off: blocked owners could not be read ({}); work of locked or deactivated accounts "
            "may run",
            type(error).__name__,
        )
    else:
        logger.warning("Blocked owners not refreshed ({}); keeping {} known id(s)", type(error).__name__, known)


def _start_refresh(token: _Token, invalidations: int, database_url: str, auth_mode: str) -> bool:
    """Start the refresh thread for ``token``; False, with a warning, when it cannot start. Call without the lock."""
    try:
        threading.Thread(
            target=_refresh,
            args=(token, invalidations, database_url, auth_mode),
            name=REFRESH_THREAD_NAME,
            daemon=True,
        ).start()
    except RuntimeError as exc:  # interpreter shutdown, or no thread to spare: this refresh never runs
        cond = _state.cond
        with cond:
            if _state.refreshing is token:
                _state.refreshing = None
                _state.last_attempt_at = token[0]  # the retry, and this warning, at most every 30 s
            cond.notify_all()
        logger.warning("Blocked owners not refreshed ({}); the refresh thread did not start", type(exc).__name__)
        return False
    return True


def _snapshot() -> tuple[frozenset[int], tuple[str, ...], float | None]:
    """The ids and keys, refreshed when due, and, on an event loop, how long the pending first read has run."""
    on_loop = _on_event_loop()
    called_at = _monotonic()
    waited_on: _Token | None = None
    timed_out = False
    # Off the loop a second round follows a wait that left the snapshot due: the read it waited for was invalidated
    # while it ran (a lock set in this process), so one more read makes that lock visible to this caller.
    for _round in range(2):
        current = _current_key()  # read again after a wait: the settings may have been reloaded meanwhile
        if current is None or current[0] == "single_user":
            return frozenset(), (), None
        auth_mode, database_url, generation = current
        cache_key = (auth_mode, database_url)
        now = _monotonic()
        token: _Token | None = None
        target: _Token | None = None
        cond = _state.cond
        with cond:
            if _state.key != cache_key:
                _state.clear(cache_key, generation)
                _state.first_read_started_at = now  # the refresh started below is this key's first read
                timed_out = False  # a wait of the first round was for another key's read
            elif _state.generation != generation:
                _state.generation = generation
                _state.invalidate()
            # A read that finished between a timed-out wait and this round was not late after all.
            timed_out = timed_out and _state.first_read_started_at is not None
            if _due(now):
                running = _state.refreshing
                if running is None or now - running[0] >= BLOCKED_OWNER_CACHE_SECONDS:  # none, or hung a whole period
                    token = target = _state.refreshing = (now, cache_key, _state.reset_count)
                    invalidations = _state.invalidations
                else:
                    target = running
            first = _state.first_read_started_at
            pending_for = now - first if on_loop and first is not None else None
            ids, keys = _state.ids, _state.keys
        if token is not None and not _start_refresh(token, invalidations, database_url, auth_mode):
            break
        if on_loop or target is None or target is waited_on:
            break
        # What is left of the read's deadline and of this caller's own; none for a read that is already hung.
        wait = READ_DEADLINE_SECONDS - max(now - target[0], now - called_at)
        with cond:
            def read_finished(observed: _Token | None = target) -> bool:
                return _state.refreshing is not observed

            finished = cond.wait_for(read_finished, max(wait, 0.0))
            timed_out = not finished and _state.first_read_started_at is not None  # and still no read finished
            ids, keys = _state.ids, _state.keys
        waited_on = target
    if timed_out:
        _warn_pause_not_applied_once()
    return ids, keys, pending_for


def _warn_pause_not_applied_once() -> None:
    """The one warning per key that no read of blocked owners finished within ``READ_DEADLINE_SECONDS``."""
    with _state.lock:
        warn, _state.deadline_warned = not _state.deadline_warned, True
    if warn:
        logger.warning(
            "Background pause not applied yet: no read of blocked owners finished within {} s; going on with nothing "
            "blocked",
            READ_DEADLINE_SECONDS,
        )


def blocked_owner_ids() -> frozenset[int]:
    """The blocked user ids; empty while none has been read, in single-user mode and while settings do not load."""
    return _snapshot()[0]


def blocked_owner_keys() -> tuple[str, ...] | None:
    """The blocked ids as sorted decimal strings, for a claim's SQL.

    None only on an event-loop thread while this key's first read has run less than ``READ_DEADLINE_SECONDS``:
    the claim takes nothing and polls again. Past the deadline ``()`` and one warning, until a read finishes.
    """
    _ids, keys, pending_for = _snapshot()
    if pending_for is None:
        return keys
    if pending_for < READ_DEADLINE_SECONDS:
        return None
    _warn_pause_not_applied_once()
    return ()


def is_blocked(ids: frozenset[int], user_id: object) -> bool:
    """Whether ``user_id`` (an int or a decimal string, surrounding spaces allowed) is in ``ids``."""
    text = str(user_id).strip()
    # 10 digits hold the largest id, 2,147,483,647; the bound comes before int(), which refuses over 4,300 digits.
    if not (text.isascii() and text.isdigit() and len(text) <= 10):
        return False
    value = int(text)
    return 1 <= value <= _MAX_USER_ID and value in ids


def owner_blocked(user_id: object) -> bool:
    """Whether the owner's background work is paused. May wait for a read: off the event loop only."""
    return is_blocked(blocked_owner_ids(), user_id)


async def owner_blocked_async(user_id: object) -> bool:
    return await asyncio.to_thread(owner_blocked, user_id)


def invalidate() -> None:
    """The next read refreshes; the last snapshot is kept meanwhile."""
    with _state.lock:
        _state.invalidate()


def reset() -> None:
    """Drop the snapshot entirely; a refresh started before this never stores (tests and configuration reloads)."""
    with _state.lock:
        _state.reset_count += 1
        _state.key_warned_at = None
        _state.clear(None, None)
        _state.cond.notify_all()


def _after_fork_in_child() -> None:
    """The child has no refresh thread: a new lock, no running mark, and a stale snapshot it reads itself."""
    _state.lock = threading.Lock()
    _state.cond = threading.Condition(_state.lock)
    _state.refreshing = None
    _state.reset_count += 1
    _state.fetched_at = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)
