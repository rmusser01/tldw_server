"""Operational state must stay private, readable across workers and exclusive during writes."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Infrastructure import distributed_lock
from tldw_Server_API.app.core.Logging import system_log_buffer as logs
from tldw_Server_API.app.services import admin_system_ops_service as ops

pytestmark = pytest.mark.unit


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "ops.json"
    monkeypatch.setattr(ops, "_STORE_PATH", path)
    return path


def _publish(enabled: bool = True) -> None:
    ops.update_maintenance_state(
        enabled=enabled,
        message="down",
        allowlist_user_ids=[41],
        allowlist_emails=["ok@example.org"],
        actor="owner",
    )


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b" \n",
        b'{"private":"secret-value"',
        b"[]",
        b'{"incidents":{}}',
        b'{"maintenance":{"enabled":"no"}}',
        b'{"incidents":[],"incidents":[]}',
        b'{"incidents":[{"value":NaN}]}',
        b'{"incidents":[{"value":Infinity}]}',
        b'{"incidents":[{"value":-Infinity}]}',
        b'{"incidents":[{"value":1e999}]}',
    ],
)
def test_invalid_snapshot_cannot_become_defaults_or_be_rewritten(store: Path, payload: bytes) -> None:
    store.write_bytes(payload)
    for operation in (ops.get_maintenance_state, ops.list_feature_flags, _publish):
        with pytest.raises(ops.SystemOpsStoreUnavailable, match="System ops store unavailable") as raised:
            operation()
        assert "secret-value" not in str(raised.value)
        assert store.read_bytes() == payload


def test_missing_store_is_distinct_from_unreadable_store(store: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert ops.get_maintenance_state()["enabled"] is False
    _publish()
    if os.name == "posix":
        assert stat.S_IMODE(store.stat().st_mode) == 0o600
    before = store.read_bytes()
    original = os.open

    def deny(path, *args, **kwargs):
        if Path(path) == store:
            raise PermissionError("secret-value")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", deny)
    for operation in (ops.get_maintenance_state, ops.list_feature_flags, _publish):
        with pytest.raises(ops.SystemOpsStoreUnavailable, match="System ops store unavailable"):
            operation()
    assert store.read_bytes() == before


def test_lock_timeout_reports_unavailability_and_allows_retry(store: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A busy sidecar blocks updates until its current owner releases it."""
    _publish()
    with ops._store_file_lock():
        monkeypatch.setattr(ops, "_store_file_lock", partial(ops._store_file_lock, timeout=0))
        with pytest.raises(ops.SystemOpsStoreUnavailable, match="System ops store unavailable"):
            ops.list_feature_flags()
        with pytest.raises(ops.SystemOpsStoreUnavailable, match="System ops store unavailable"):
            _publish(False)
    _publish(False)


def test_failed_publication_keeps_every_legacy_section(store: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    initial = {
        "maintenance": {"enabled": True},
        "incidents": [{"id": "existing"}],
        "feature_flags": [{"key": "existing"}],
        "webhooks": [{"id": "old", "secret": uuid4().hex}],
        "webhook_pending_events": [{"marker": "pending"}],
    }
    store.write_text(json.dumps(initial))
    with monkeypatch.context() as patch:

        def fail_replace(source, destination):
            if os.name == "posix":
                assert stat.S_IMODE(Path(source).stat().st_mode) == 0o600
            raise OSError("publication interrupted")

        patch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match="publication interrupted"):
            _publish(False)
    assert not list(store.parent.glob(".ops.json.*"))
    assert json.loads(store.read_bytes()) == initial
    _publish(False)
    saved = json.loads(store.read_bytes())
    assert saved["maintenance"]["enabled"] is False
    for name in initial.keys() - {"maintenance"}:
        assert saved[name] == initial[name]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_number_cannot_replace_a_valid_snapshot(store: Path, value: float) -> None:
    """Never publish a numeric value the strict reader cannot round-trip."""
    _publish()
    before = store.read_bytes()
    with pytest.raises(ValueError):
        with ops._locked_store(write=True) as data:
            data["incidents"].append({"value": value})
    assert store.read_bytes() == before


def test_finite_number_preserved_when_publishing_maintenance(store: Path) -> None:
    """Finite fractional values in existing sections survive ordinary updates."""
    store.write_bytes(b'{"incidents":[{"value":1.25e2}]}')
    _publish()
    assert json.loads(store.read_bytes())["incidents"] == [{"value": 125.0}]


def test_publisher_cannot_make_snapshot_unreadable(store: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _publish()
    before = store.read_bytes()
    monkeypatch.setattr(ops, "_STRICT_STORE_MAX_BYTES", len(before))
    with pytest.raises(ValueError, match="size limit"):
        with ops._locked_store(write=True) as data:
            data["incidents"].append({"id": "too large"})
    assert store.read_bytes() == before


@pytest.mark.parametrize("target", ["ops", "logs"])
@pytest.mark.parametrize("age", [0, 600])
def test_non_posix_contenders_cannot_steal_or_release_lock(
    store: Path, monkeypatch: pytest.MonkeyPatch, target: str, age: int
) -> None:
    monkeypatch.setattr(logs, "_LOG_FILE_SETTINGS_INITIALIZED", True)
    monkeypatch.setattr(logs, "_LOG_FILE_PATH", store)
    if os.name != "nt":
        import fcntl

        class WindowsLocks:
            """Exercise the Windows dispatch with a kernel lock on the POSIX test host."""

            LK_NBLCK = fcntl.LOCK_EX | fcntl.LOCK_NB
            LK_UNLCK = fcntl.LOCK_UN

            @staticmethod
            def locking(fd: int, mode: int, size: int) -> None:
                assert os.lseek(fd, 0, os.SEEK_CUR) == 0 and size == 1
                fcntl.flock(fd, mode)

        monkeypatch.setattr(distributed_lock, "_fcntl_mod", None)
        monkeypatch.setattr(distributed_lock, "_msvcrt_mod", WindowsLocks)
    lock = logs._log_file_lock if target == "logs" else ops._store_file_lock
    path = store.with_suffix(".json.lock")

    def contend() -> None:
        with lock(timeout=0.025):
            pytest.fail("A contender entered a live critical section")

    with lock(), ThreadPoolExecutor(max_workers=1) as pool:
        identity = path.stat().st_ino
        if age:
            stamp = time.time() - age
            os.utime(path, (stamp, stamp))
        for _ in range(2):
            with pytest.raises(RuntimeError, match="Failed to acquire"):
                pool.submit(contend).result(timeout=2)
            assert path.stat().st_ino == identity
    with lock(timeout=0):
        assert path.exists()


def _writer(path: Path, action: str, ready: Any, resume: Any) -> None:
    ops._STORE_PATH = path
    with ops._locked_store(write=True) as data:
        ready.set()
        if not resume.wait(30):
            raise RuntimeError("test writer timed out")
        data["incidents"].append({"id": action})
        data["maintenance"]["enabled"] = True


@pytest.mark.asyncio
async def test_warm_principal_checks_never_wait_for_writers_and_refresh_after_replace(
    store: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = AuthPrincipal(kind="user", user_id=42, email="user@example.org")
    principal = user

    async def resolve(_request):
        return principal

    monkeypatch.setattr(auth_deps, "_resolve_auth_principal", resolve)
    _publish(False)
    with ops._locked_store(write=True) as data:
        data["incidents"] = [{"id": 1, "details": "x" * 1_048_576}]
    request = Request({"app": None, "type": "http", "method": "GET", "path": "/test", "headers": []})
    loop_thread = threading.get_ident()
    readers = []
    read = ops._read_store_strict

    def counted(*args, **kwargs):
        readers.append(threading.get_ident())
        return read(*args, **kwargs)

    monkeypatch.setattr(ops, "_read_store_strict", counted)
    assert await auth_deps.get_auth_principal(request) is user
    assert len(readers) == 1 and loop_thread not in readers
    state = ops.get_maintenance_state()
    state["allowlist_user_ids"].append(42)
    assert 42 not in ops.get_maintenance_state()["allowlist_user_ids"]

    ctx = multiprocessing.get_context("spawn")
    ready, resume = ctx.Event(), ctx.Event()
    writer = ctx.Process(target=_writer, args=(store, "first", ready, resume))
    writer.start()
    try:
        assert await asyncio.to_thread(ready.wait, 20)
        for _ in range(3):
            assert await asyncio.wait_for(auth_deps.get_auth_principal(request), 1) is user
        assert len(readers) == 1
    finally:
        resume.set()
        await asyncio.to_thread(writer.join, 20)
    assert writer.exitcode == 0
    with pytest.raises(HTTPException) as blocked:
        await auth_deps.get_auth_principal(request)
    assert blocked.value.status_code == 503
    for principal in (
        AuthPrincipal(kind="user", user_id=41),
        AuthPrincipal(kind="user", user_id=42, email="OK@example.org"),
        AuthPrincipal(kind="user", user_id=42, roles=["admin"]),
    ):
        assert await auth_deps.get_auth_principal(request) is principal
    assert len(readers) == 2 and loop_thread not in readers
    principal = user
    _publish(False)
    assert await auth_deps.get_auth_principal(request) is user


def test_cached_projection_rechecks_identity_even_at_equal_size_and_mtime(store: Path) -> None:
    store.write_text('{"maintenance":{"enabled":false}}')
    assert not ops.get_maintenance_state()["enabled"]
    stamp = store.stat()
    next_path = store.with_name("updated.json")
    next_path.write_text('{"maintenance":{"enabled":true }}')
    os.utime(next_path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    next_path.replace(store)
    assert store.stat().st_size == stamp.st_size
    assert ops.get_maintenance_state()["enabled"]
    store.write_text("bad")
    with pytest.raises(ops.SystemOpsStoreUnavailable):
        ops.get_maintenance_state()
    # A corrupt store requires external recovery before normal writes resume.
    next_path.write_text('{"maintenance":{"enabled":false}}')
    next_path.replace(store)
    assert not ops.get_maintenance_state()["enabled"]


def test_crashed_holder_releases_and_independent_updates_survive(store: Path) -> None:
    ctx = multiprocessing.get_context("spawn")
    ready, resume = ctx.Event(), ctx.Event()
    crashed = ctx.Process(target=_writer, args=(store, "not-committed", ready, resume))
    crashed.start()
    try:
        assert ready.wait(20)
        with pytest.raises(RuntimeError, match="Failed to acquire"):
            with ops._store_file_lock(timeout=0.01):
                pytest.fail("The writer still owns the file lock")
    finally:
        crashed.terminate()
        crashed.join(10)
    assert not store.exists()
    # A terminated process may have died inside its private event wait.
    resume = ctx.Event()
    resume.set()
    started = ctx.Event()
    workers = [ctx.Process(target=_writer, args=(store, str(i), started, resume)) for i in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(30)
        assert worker.exitcode == 0
    assert sorted(i["id"] for i in json.loads(store.read_bytes())["incidents"]) == ["0", "1"]


@pytest.mark.parametrize(
    ("payload", "block_sidecar"),
    [
        ('{"secret":"sensitive"', False),
        ('{"secret":"sensitive","value":1e999}', False),
        ('{"secret":"sensitive","maintenance":{"enabled":true}}', True),
    ],
)
def test_admin_reads_and_writes_return_recoverable_error(
    store: Path, monkeypatch: pytest.MonkeyPatch, payload: str, block_sidecar: bool
) -> None:
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.main import app

    user = AuthPrincipal(kind="user", user_id=42, roles=["admin"], permissions=["*"])
    monkeypatch.setitem(app.dependency_overrides, auth_deps.get_auth_principal, lambda: user)
    store.write_text(payload)
    if block_sidecar:
        store.with_suffix(".json.lock").mkdir()
    with TestClient(app, raise_server_exceptions=False) as client:
        for method, path, body in (
            ("GET", "maintenance", None),
            ("PUT", "maintenance", {"enabled": False}),
            ("GET", "feature-flags", None),
            ("GET", "compliance/report-schedules", None),
        ):
            # The maintenance projection reads the snapshot without a sidecar.
            expected = 200 if block_sidecar and (method, path) == ("GET", "maintenance") else 503
            response = client.request(method, f"/api/v1/admin/{path}", json=body)
            assert response.status_code == expected, response.text
            assert "sensitive" not in response.text
            if expected == 503:
                assert "system_ops_store_unavailable" in response.text
    assert store.read_text() == payload
