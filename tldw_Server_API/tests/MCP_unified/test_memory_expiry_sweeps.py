"""Bound unrelated expiry work independently of the number of live entries."""

from __future__ import annotations

import cProfile
import pstats
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st
from mcp_unified._expiry import ExpirySweep
from mcp_unified.filesystem_locks import FilesystemLockLease, InMemoryFilesystemLockManager
from mcp_unified.filesystem_locks import memory as locks
from mcp_unified.policy_grants import InMemoryPolicyGrantStore, PolicyGrant
from mcp_unified.policy_grants import memory as grants

pytestmark = pytest.mark.unit

_ROTATION_METHODS = frozenset({
    "<method 'move_to_end' of 'collections.OrderedDict' objects>",
    "<method 'pop' of 'dict' objects>",
    "<method 'pop' of 'collections.OrderedDict' objects>",
})


def _count_rotations(fn: Callable[[], None]) -> int:
    """Count OrderedDict rotations and removals on the unmodified store."""
    prof = cProfile.Profile()
    prof.enable()
    try:
        fn()
    finally:
        prof.disable()
    return sum(
        nc
        for (_, _, name), (_, nc, _, _, _) in pstats.Stats(prof).stats.items()
        if name in _ROTATION_METHODS
    )


def _grant(store: InMemoryPolicyGrantStore, index: int, ttl: int = 3600) -> PolicyGrant:
    return store.create_grant(
        profile_id=f"profile-{index}",
        grant_type="approval",
        subject_type="tool",
        value="web.fetch",
        ttl_seconds=ttl,
    )


def _lease(manager: InMemoryFilesystemLockManager, index: int, ttl: int = 3600) -> FilesystemLockLease:
    return manager.acquire(workspace_key="ws", path=str(index), owner="owner", ttl_seconds=ttl)[0]


@pytest.mark.parametrize("size", [512, 513])
def test_lock_validation_rotates_only_one_batch_per_interval(size: int) -> None:
    manager = InMemoryFilesystemLockManager()
    leases = [_lease(manager, index) for index in range(size)]

    def run_validations() -> None:
        for _ in range(64):
            assert manager.validate(workspace_key="ws", path="0", lease_id=leases[0].lease_id) == leases[0]

    assert _count_rotations(run_validations) == 512


@pytest.mark.parametrize("size", [512, 513])
def test_grant_lookup_rotates_only_one_batch_per_interval(size: int) -> None:
    store = InMemoryPolicyGrantStore()
    entries = [_grant(store, index) for index in range(size)]

    def run_lookups() -> None:
        for _ in range(64):
            assert (
                store.find_active_grant(
                    profile_id="profile-0", grant_type="approval", subject_type="tool", value="web.fetch"
                )
                == entries[0]
            )

    assert _count_rotations(run_lookups) == 512


def test_expiry_between_sweeps_and_reclamation_under_concurrent_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 1000
    clock = SimpleNamespace(time=lambda: now)
    monkeypatch.setattr(locks, "time", clock)
    monkeypatch.setattr(grants, "time", clock)
    manager = InMemoryFilesystemLockManager(sweep_interval=8, max_sweep_entries=1)
    store = InMemoryPolicyGrantStore(sweep_interval=8, max_sweep_entries=1)
    active = _lease(manager, 0, 1)
    live = _grant(store, 0)
    expired_lease = _lease(manager, 1, 1)
    _grant(store, 1, 1)
    for index in range(2, 5):
        _lease(manager, index, 1)
        _grant(store, index, 1)
    renewed, _ = manager.acquire(workspace_key="ws", path="0", owner="owner", ttl_seconds=60, lease_id=active.lease_id)
    now += 1
    with pytest.raises(locks.FilesystemLockMissing):
        manager.validate(workspace_key="ws", path="1", lease_id=expired_lease.lease_id)
    assert store.list_active_grants() == [live]
    assert len(manager._leases) == 4
    assert len(store._grants) == 5

    def read(_: int) -> None:
        assert manager.validate(workspace_key="ws", path="0", lease_id=renewed.lease_id) == renewed
        assert store.list_active_grants() == [live]

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(read, range(40)))
    assert list(manager._leases.values()) == [renewed]
    assert list(store._grants.values()) == [live]
    assert store.revoke_grant(live.grant_id) == live
    assert manager.release(workspace_key="ws", path="0", lease_id=renewed.lease_id) == renewed


@given(
    expirations=st.lists(st.integers(0, 2), max_size=32),
    interval=st.integers(-1, 8),
    limit=st.integers(-1, 16),
)
def test_sweep_cadence_and_reclamation(expirations: list[int], interval: int, limit: int) -> None:
    """A full pass reclaims every expired entry, even behind a live prefix."""
    entries = OrderedDict((i, SimpleNamespace(expires_at=t)) for i, t in enumerate(expirations))
    sweep = ExpirySweep(interval, limit)
    cadence, budget = max(1, interval), max(1, limit)
    for _ in range(0, len(entries) or 1, budget):
        before = list(entries)
        for _ in range(cadence - 1):
            sweep.run(entries, now=1)
            assert list(entries) == before
        sweep.run(entries, now=1)
        assert list(entries) == before[budget:] + [i for i in before[:budget] if expirations[i] > 1]
    assert set(entries) == {i for i, t in enumerate(expirations) if t > 1}
