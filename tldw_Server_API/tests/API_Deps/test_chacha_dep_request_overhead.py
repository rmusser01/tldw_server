"""Per-request fixed costs removed from the ChaCha dependency hot path.

TASK-13513 stage 2: the default-character ensure task runs once per cached
DB instance (not once per request), the cache-hit health probe is skipped
while a successful probe is younger than the TTL, and an unhealthy instance
is still evicted exactly as before.

The accessors and the default-character ensure live in ``chacha_db_provider``;
the instance cache and the health probe live in ``ChaChaRuntimeManager``.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Character_Chat import chacha_db_provider as provider
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.default_character_state import DefaultCharacterState
from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Utils.app_services import app_services

pytestmark = pytest.mark.unit


class _FakeDB:
    """Minimal stand-in accepted by the ChaCha instance cache."""

    def __init__(self, label: str) -> None:
        self.default_character_state = DefaultCharacterState()
        self.label = label

    def close_all_connections(self) -> None:
        pass


@pytest.fixture
def runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ChaChaRuntimeManager]:
    """A private runtime (fresh cache and counters) whose user directories resolve under tmp_path."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    private = ChaChaRuntimeManager()
    monkeypatch.setattr(app_services(), "chacha_runtime", private)
    yield private


async def _drain(runtime: ChaChaRuntimeManager) -> None:
    """Wait for every default-character task and executor future the runtime tracks."""
    tasks = [task for task in list(runtime._tasks) if not task.done()]
    if tasks:
        await asyncio.wait(tasks)
    futures = [future for future in list(runtime._futures) if not future.done()]
    if futures:
        await asyncio.wait(futures)


async def test_ensure_default_character_runs_once_per_cached_instance(
    monkeypatch: pytest.MonkeyPatch, runtime: ChaChaRuntimeManager
) -> None:
    """Three sequential accessor calls for one warm user trigger exactly one ensure task."""
    ensure_calls: list[int] = []

    def counting_ensure(db_instance):  # noqa: ARG001
        ensure_calls.append(1)
        return 1

    monkeypatch.setattr(provider, "create_and_prepare_chacha_db", lambda user_id, client_id: _FakeDB(f"db-{user_id}"))
    monkeypatch.setattr(provider, "_ensure_default_character_owned", counting_ensure)
    monkeypatch.setattr(runtime, "_probe", lambda db_instance: True)

    first = await provider.get_chacha_db_for_user_id(42)
    await _drain(runtime)
    second = await provider.get_chacha_db_for_user_id(42)
    await _drain(runtime)
    third = await provider.get_chacha_db_for_user_id(42)
    await _drain(runtime)

    assert first is second is third
    assert len(ensure_calls) == 1
    assert runtime.health_snapshot()["default_char_ensures"] == 1


async def test_health_probe_skipped_within_ttl(monkeypatch: pytest.MonkeyPatch, runtime: ChaChaRuntimeManager) -> None:
    """A cache hit within the TTL skips the probe; expiry probes again."""
    warm = _FakeDB("warm")
    key = str(DatabasePaths.get_user_base_directory(42))
    runtime._instances[key] = warm

    probe_calls: list[int] = []

    def healthy_probe(db_instance):  # noqa: ARG001
        probe_calls.append(1)
        return True

    monkeypatch.setattr(runtime, "_probe", healthy_probe)

    first = await runtime.get_db(key, lambda: _FakeDB("unused"), user_id=42)
    second = await runtime.get_db(key, lambda: _FakeDB("unused"), user_id=42)

    assert first is warm and second is warm
    assert len(probe_calls) == 1

    # Expiring the last healthy timestamp forces the next cache hit to probe.
    warm._last_healthy_at = time.monotonic() - (runtime.health_probe_ttl_secs + 1.0)
    third = await runtime.get_db(key, lambda: _FakeDB("unused"), user_id=42)

    assert third is warm
    assert len(probe_calls) == 2


async def test_soft_failed_ensure_clears_marker_and_retries(
    monkeypatch: pytest.MonkeyPatch, runtime: ChaChaRuntimeManager
) -> None:
    """A soft-failed ensure (None return) clears the pending marker and retries.

    ``ensure_default_character`` swallows most error paths and returns None;
    the async wrapper must treat that like the raised-exception branches and
    clear the per-instance marker so the next access schedules a retry.
    """
    results: list[int | None] = [None, 7]
    ensure_calls: list[int | None] = []

    def soft_then_succeeding_ensure(db_instance):  # noqa: ARG001
        call_result = results[len(ensure_calls)]
        ensure_calls.append(call_result)
        return call_result

    monkeypatch.setattr(provider, "_ensure_default_character_owned", soft_then_succeeding_ensure)

    db = _FakeDB("soft-failure")
    provider._schedule_default_character_ensure(db, 42)
    await _drain(runtime)

    # First call soft-failed (returned None); the marker must have been cleared
    # so this second schedule spawns a fresh ensure instead of being suppressed.
    provider._schedule_default_character_ensure(db, 42)
    await _drain(runtime)

    assert ensure_calls == [None, 7]
    # The successfully seeded ID survives further warm accesses.
    assert db.default_character_state.character_id == 7


async def test_unhealthy_instance_still_evicted(monkeypatch: pytest.MonkeyPatch, runtime: ChaChaRuntimeManager) -> None:
    """A failing probe still evicts the cached instance and rebuilds it."""
    stale = _FakeDB("stale")
    key = str(DatabasePaths.get_user_base_directory(42))
    runtime._instances[key] = stale

    monkeypatch.setattr(runtime, "_probe", lambda db_instance: False)
    monkeypatch.setattr(
        provider, "create_and_prepare_chacha_db", lambda user_id, client_id: _FakeDB(f"rebuilt-{user_id}")
    )
    monkeypatch.setattr(provider, "_ensure_default_character_owned", lambda db_instance: 1)

    rebuilt = await provider.get_chacha_db_for_user_id(42)
    await _drain(runtime)

    assert rebuilt is not stale
    assert rebuilt.label == "rebuilt-42"
    with runtime._cache_lock:
        assert stale not in runtime._instances.values()
        assert runtime._instances[key] is rebuilt


@pytest.mark.parametrize("succeeds", [True, False])
async def test_slow_postgres_probe_is_shared_and_applies_its_actual_result(
    monkeypatch: pytest.MonkeyPatch, runtime: ChaChaRuntimeManager, succeeds: bool
) -> None:
    """The one-second deadline never turns a queued or slow probe into a failed one."""
    warm = _FakeDB("warm")
    warm.backend_type = BackendType.POSTGRESQL
    runtime._instances["owner"] = warm
    release = threading.Event()
    probes = []

    def slow_probe(db):
        probes.append(db)
        return release.wait(8) and succeeds

    monkeypatch.setattr(runtime, "_probe", slow_probe)

    async def access():
        return await runtime.get_db("owner", lambda: _FakeDB("rebuilt"), user_id=42)

    try:
        first, second = await asyncio.gather(access(), access())
        assert first is second is warm
        assert not runtime._probe_within_ttl(warm)
    finally:
        release.set()
        await _drain(runtime)

    assert probes == [warm]
    assert runtime._probe_within_ttl(warm) is succeeds
    assert (await access() is warm) is succeeds
    assert probes == [warm]
    await runtime.aclose()


async def test_cancelled_waiter_cannot_evict_replacement_on_late_probe_failure(
    monkeypatch: pytest.MonkeyPatch, runtime: ChaChaRuntimeManager
) -> None:
    """The independently owned probe finishes after the original requester leaves."""
    old = _FakeDB("old")
    old.backend_type = BackendType.POSTGRESQL
    runtime._instances["owner"] = old
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finished = threading.Event()
    release = threading.Event()

    def slow_failure(db):
        loop.call_soon_threadsafe(started.set)
        release.wait(8)
        finished.set()
        return False

    monkeypatch.setattr(runtime, "_probe", slow_failure)
    request = asyncio.create_task(runtime.get_db("owner", lambda: _FakeDB("unused"), user_id=42))
    replacement = _FakeDB("replacement")
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        runtime._instances["owner"] = replacement
    finally:
        release.set()
        await _drain(runtime)

    assert finished.is_set()
    assert runtime.cached_instances() == (replacement,)
    await runtime.aclose()


async def test_failed_pooled_probe_shares_replacement_when_a_caller_leaves(
    monkeypatch: pytest.MonkeyPatch, runtime: ChaChaRuntimeManager
) -> None:
    """One failed probe and one factory serve both callers, even after cancellation."""
    stale = _FakeDB("stale")
    stale.backend_type = BackendType.POSTGRESQL
    runtime._instances["owner"] = stale
    replacement = _FakeDB("replacement")
    probes = []
    builds = []
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def probe(db: _FakeDB) -> bool:
        probes.append(db)
        return False

    def rebuild() -> _FakeDB:
        builds.append(1)
        loop.call_soon_threadsafe(started.set)
        if not release.wait(10):
            raise TimeoutError("replacement factory was never released")
        return replacement

    monkeypatch.setattr(runtime, "_probe", probe)
    first, second = [asyncio.create_task(runtime.get_db("owner", rebuild, user_id=42)) for _ in range(2)]
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()
        assert await second is replacement
        assert runtime.cached_instances() == (replacement,)
        assert probes == [stale]
        assert len(builds) == 1
    finally:
        release.set()
        await asyncio.gather(first, second, return_exceptions=True)
        await runtime.aclose()
