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
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Character_Chat import chacha_db_provider as provider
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

    monkeypatch.setattr(
        provider, "create_and_prepare_chacha_db", lambda user_id, client_id: _FakeDB(f"db-{user_id}")
    )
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


async def test_unhealthy_instance_still_evicted(
    monkeypatch: pytest.MonkeyPatch, runtime: ChaChaRuntimeManager
) -> None:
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
