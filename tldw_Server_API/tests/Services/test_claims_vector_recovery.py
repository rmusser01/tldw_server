from __future__ import annotations

import asyncio
import configparser
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.services import claim_vector_recovery
from tldw_Server_API.app.services.lifecycle_worker_specs import (
    ShutdownPhase,
    WorkerLifecycleContext,
)
from tldw_Server_API.app.services.startup_worker_groups import (
    startup_worker_spec_providers,
)

pytestmark = pytest.mark.unit


def _context(*, test_mode: bool, settings: dict[str, object] | None = None) -> WorkerLifecycleContext:
    return WorkerLifecycleContext(
        app=object(),
        settings={} if settings is None else settings,
        test_mode=test_mode,
        route_enabled=lambda *_args, **_kwargs: True,
        logger=None,
        startup_guard_exceptions=(),
        import_exceptions=(),
    )


def test_claim_vector_recovery_is_registered_and_test_mode_defaults_disabled() -> None:
    [spec] = claim_vector_recovery.provide_claim_vector_recovery_specs()

    assert claim_vector_recovery.provide_claim_vector_recovery_specs in startup_worker_spec_providers()
    assert spec.name == "claim_vector_recovery"
    assert spec.category == "claims"
    assert spec.phase is ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN
    assert spec.enabled(_context(test_mode=True)) is False
    assert spec.enabled(_context(test_mode=False)) is True
    assert spec.enabled(_context(test_mode=True, settings={"CLAIM_VECTOR_RECOVERY_ENABLED": True})) is True
    assert spec.enabled(_context(test_mode=False, settings={"CLAIM_VECTOR_RECOVERY_ENABLED": "0"})) is False


@pytest.mark.parametrize(
    ("env_value", "file_value", "test_mode", "expected"),
    [
        (None, None, False, True),
        ("", "", False, True),
        ("", "false", False, True),
        (None, None, True, False),
        ("false", None, False, False),
        (None, "false", False, False),
        ("true", "false", False, True),
        ("true", None, True, True),
    ],
    ids=[
        "default-on",
        "blank-is-unset",
        "blank-environment-hides-the-file",
        "test-mode-default-off",
        "environment",
        "config-file",
        "environment-wins",
        "test-mode-opt-in",
    ],
)
def test_recovery_flag_reaches_the_lifecycle_through_the_loaded_settings(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str | None,
    file_value: str | None,
    test_mode: bool,
    expected: bool,
) -> None:
    """The loader must carry the key, and leave it unset so the test-mode default still applies."""
    key = "CLAIM_VECTOR_RECOVERY_ENABLED"
    parser = configparser.ConfigParser()
    if file_value is not None:
        parser.read_dict({"ClaimsMonitoring": {key: file_value}})
    monkeypatch.setattr(config, "_load_env_files_early", lambda: None)
    monkeypatch.setattr(config, "load_and_log_configs", lambda: {})
    monkeypatch.setattr(config, "load_comprehensive_config", lambda: parser)
    monkeypatch.delenv(key, raising=False)
    if env_value is not None:
        monkeypatch.setenv(key, env_value)

    [spec] = claim_vector_recovery.provide_claim_vector_recovery_specs()

    assert spec.enabled(_context(test_mode=test_mode, settings=config.load_settings())) is expected


@pytest.mark.asyncio
async def test_owners_stops_before_opening_next_workspace_and_next_page(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        claim_vector_recovery,
        "content_db_settings",
        SimpleNamespace(backend_type=BackendType.SQLITE),
    )
    monkeypatch.setattr(DatabasePaths, "resolve_user_db_base_dir", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(
        claim_vector_recovery,
        "existing_sqlite_claim_owner_ids",
        lambda base, db_name: [10, 20],
    )

    first_path = str(tmp_path / "10" / DatabasePaths.MEDIA_DB_NAME)
    stop_event = asyncio.Event()
    queries: list[tuple[str | None, str]] = []

    def fake_pending_owners(path: str | None, after: str) -> list[str]:
        queries.append((path, after))
        return ["10"]

    monkeypatch.setattr(claim_vector_recovery, "_pending_owners", fake_pending_owners)

    discovered: list[tuple[str, str | None]] = []
    async for owner, path in claim_vector_recovery._owners(stop_event):
        discovered.append((owner, path))
        stop_event.set()

    assert discovered == [("10", first_path)]
    assert queries == [(first_path, "")]


@pytest.mark.asyncio
async def test_owners_stops_before_next_workspace_when_stop_set_during_scan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        claim_vector_recovery,
        "content_db_settings",
        SimpleNamespace(backend_type=BackendType.SQLITE),
    )
    monkeypatch.setattr(DatabasePaths, "resolve_user_db_base_dir", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(
        claim_vector_recovery,
        "existing_sqlite_claim_owner_ids",
        lambda base, db_name: [10, 20],
    )

    first_path = str(tmp_path / "10" / DatabasePaths.MEDIA_DB_NAME)
    stop_event = asyncio.Event()
    queries: list[tuple[str | None, str]] = []

    def fake_pending_owners(path: str | None, after: str) -> list[str]:
        queries.append((path, after))
        stop_event.set()
        return []

    monkeypatch.setattr(claim_vector_recovery, "_pending_owners", fake_pending_owners)

    discovered = [item async for item in claim_vector_recovery._owners(stop_event)]

    assert discovered == []
    assert queries == [(first_path, "")]


@pytest.mark.asyncio
async def test_owners_returns_immediately_when_stop_event_already_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("owner discovery should not run after stop_event is set")

    monkeypatch.setattr(DatabasePaths, "resolve_user_db_base_dir", fail_if_called)
    monkeypatch.setattr(claim_vector_recovery, "_pending_owners", fail_if_called)

    stop_event = asyncio.Event()
    stop_event.set()

    discovered = [item async for item in claim_vector_recovery._owners(stop_event)]

    assert discovered == []
