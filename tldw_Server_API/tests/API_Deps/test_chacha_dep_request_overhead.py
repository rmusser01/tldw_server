"""Per-request fixed costs removed from the ChaCha dependency hot path.

TASK-13513 stage 2: the default-character ensure task runs once per cached
DB instance (not once per request), the cache-hit health probe is skipped
while a successful probe is younger than the TTL, and an unhealthy instance
is still evicted exactly as before.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from tldw_Server_API.app.api.v1.API_Deps import ChaCha_Notes_DB_Deps as deps

pytestmark = pytest.mark.unit


class _FakeDB:
    """Minimal stand-in accepted by the ChaCha instance cache."""

    def __init__(self, label: str) -> None:
        self.label = label


@pytest.fixture(autouse=True)
def clean_chacha_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Isolate the instance cache, health counters, and path resolution per test."""
    user_base = tmp_path

    def _reset_shared_state() -> None:
        with deps._chacha_db_lock:
            deps._chacha_db_instances.clear()
            deps._chacha_db_init_events.clear()
            deps._chacha_db_init_errors.clear()
        with deps._CHACHA_HEALTH_LOCK:
            deps._CHACHA_HEALTH["default_char_ensures"] = 0
            deps._CHACHA_HEALTH["default_char_failures"] = 0
        deps.reset_chacha_shutdown_state()

    _reset_shared_state()
    monkeypatch.setattr(
        deps.DatabasePaths, "get_user_base_directory", lambda user_id: user_base / f"user-{user_id}"
    )
    yield user_base
    _reset_shared_state()


async def _drain_default_character_tasks() -> None:
    """Wait for every spawned default-character ensure task to finish."""
    tasks = [task for task in list(deps._chacha_default_char_tasks) if not task.done()]
    if tasks:
        await asyncio.wait(tasks)


async def test_ensure_default_character_runs_once_per_user(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Three sequential dependency calls trigger exactly one ensure task."""
    ensure_calls: list[int] = []

    def counting_ensure(db_instance):  # noqa: ARG001
        ensure_calls.append(1)
        return 1

    monkeypatch.setattr(deps, "_create_and_prepare_db", lambda user_id, client_id: _FakeDB(f"db-{user_id}"))
    monkeypatch.setattr(deps, "_ensure_default_character_owned", counting_ensure)
    monkeypatch.setattr(deps, "_health_check_instance", lambda db: True)

    first = await deps.get_chacha_db_for_user_id(42)
    await _drain_default_character_tasks()
    second = await deps.get_chacha_db_for_user_id(42)
    await _drain_default_character_tasks()
    third = await deps.get_chacha_db_for_user_id(42)
    await _drain_default_character_tasks()

    assert first is second is third
    assert len(ensure_calls) == 1
    with deps._CHACHA_HEALTH_LOCK:
        assert deps._CHACHA_HEALTH["default_char_ensures"] == 1


async def test_health_probe_skipped_within_ttl(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A cache hit within the TTL skips the probe; expiry probes again."""
    user_dir = tmp_path / "user-42"
    warm = _FakeDB("warm")
    with deps._chacha_db_lock:
        deps._chacha_db_instances[str(user_dir)] = warm

    probe_calls: list[int] = []

    def healthy_probe(db_instance):  # noqa: ARG001
        probe_calls.append(1)
        return True

    monkeypatch.setattr(deps, "_health_check_instance", healthy_probe)

    first = await deps._get_or_init_db_instance(42, "42")
    second = await deps._get_or_init_db_instance(42, "42")

    assert first is warm and second is warm
    assert len(probe_calls) == 1

    # Expiring the last healthy timestamp forces the next cache hit to probe.
    warm._last_healthy_at = time.monotonic() - (deps._CHACHA_HEALTH_PROBE_TTL_SECS + 1.0)
    third = await deps._get_or_init_db_instance(42, "42")

    assert third is warm
    assert len(probe_calls) == 2


async def test_soft_failed_ensure_clears_marker_and_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: ARG001
) -> None:
    """A soft-failed ensure (None return) clears the pending marker and retries.

    `_ensure_default_character` swallows most error paths and returns None;
    the async wrapper must treat that like the raised-exception branches and
    clear the per-instance marker so the next access schedules a retry.
    """
    results: list[int | None] = [None, 7]
    ensure_calls: list[int | None] = []

    def soft_then_succeeding_ensure(db_instance):  # noqa: ARG001
        call_result = results[len(ensure_calls)]
        ensure_calls.append(call_result)
        return call_result

    monkeypatch.setattr(deps, "_ensure_default_character_owned", soft_then_succeeding_ensure)

    db = _FakeDB("soft-failure")
    deps._schedule_default_character_ensure(db, 42)
    await _drain_default_character_tasks()

    # First call soft-failed (returned None); the marker must have been cleared
    # so this second schedule spawns a fresh ensure instead of being suppressed.
    deps._schedule_default_character_ensure(db, 42)
    await _drain_default_character_tasks()

    assert ensure_calls == [None, 7]
    # After the successful retry the marker stays set — one ensure per instance.
    assert getattr(db, "_default_char_ensure_pending", False) is True


async def test_unhealthy_instance_still_evicted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A failing probe still evicts the cached instance and rebuilds it."""
    user_dir = tmp_path / "user-42"
    stale = _FakeDB("stale")
    with deps._chacha_db_lock:
        deps._chacha_db_instances[str(user_dir)] = stale

    monkeypatch.setattr(deps, "_health_check_instance", lambda db: False)
    monkeypatch.setattr(
        deps, "_create_and_prepare_db", lambda user_id, client_id: _FakeDB(f"rebuilt-{user_id}")
    )

    rebuilt = await deps._get_or_init_db_instance(42, "42")

    assert rebuilt is not stale
    assert rebuilt.label == "rebuilt-42"
    with deps._chacha_db_lock:
        assert stale not in deps._chacha_db_instances.values()
        assert deps._chacha_db_instances[str(user_dir)] is rebuilt
