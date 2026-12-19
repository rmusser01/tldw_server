import asyncio
import contextlib
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

import tldw_Server_API.app.services.outputs_purge_scheduler as scheduler


pytestmark = pytest.mark.unit


class _LoggerStub:
    def __init__(self) -> None:
        self.debugs: list[str] = []
        self.infos: list[str] = []
        self.warnings: list[str] = []
        self.binds: list[dict[str, Any]] = []

    def bind(self, **kwargs: Any):
        self.binds.append(kwargs)
        return self

    def debug(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.debugs.append(message.format(*args) if args else message)

    def info(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.infos.append(message.format(*args) if args else message)

    def warning(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.warnings.append(message.format(*args) if args else message)


class _MetricsStub:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def increment(self, metric: str, **kwargs: Any) -> None:
        self.calls.append((metric, kwargs))


@pytest.mark.asyncio
async def test_outputs_purge_scheduler_disabled_by_default(monkeypatch):
    monkeypatch.delenv("OUTPUTS_PURGE_ENABLED", raising=False)
    task = await scheduler.start_outputs_purge_scheduler()
    assert task is None


@pytest.mark.asyncio
async def test_outputs_purge_scheduler_accepts_y_flags(monkeypatch):
    monkeypatch.setenv("OUTPUTS_PURGE_ENABLED", "y")
    monkeypatch.setenv("OUTPUTS_PURGE_DELETE_FILES", "y")
    monkeypatch.setenv("OUTPUTS_PURGE_INTERVAL_SEC", "1")

    calls: list[tuple[int, bool, int]] = []

    monkeypatch.setattr(scheduler, "_enumerate_user_ids", lambda: [42])

    async def _fake_purge_for_user(user_id: int, delete_files: bool, grace_days: int):
        calls.append((user_id, delete_files, grace_days))
        return (0, 0)

    monkeypatch.setattr(scheduler, "_purge_for_user", _fake_purge_for_user)

    sleep_calls = {"count": 0}

    async def _fake_sleep(_seconds: float):
        sleep_calls["count"] += 1
        # First call is startup delay, second call is loop interval.
        # Cancel the task after one run.
        if sleep_calls["count"] >= 2:
            raise asyncio.CancelledError
        return None

    monkeypatch.setattr(scheduler.asyncio, "sleep", _fake_sleep)

    task = await scheduler.start_outputs_purge_scheduler()
    assert task is not None
    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert calls
    assert calls[0] == (42, True, 30)


@pytest.mark.asyncio
async def test_outputs_purge_scheduler_invalid_env_logs_are_sanitized(monkeypatch):
    monkeypatch.setenv("OUTPUTS_PURGE_ENABLED", "true")
    monkeypatch.setenv("OUTPUTS_PURGE_INTERVAL_SEC", "not-int /private/output-token sk-live-interval")
    monkeypatch.setenv("OUTPUTS_PURGE_GRACE_DAYS", "not-int /private/grace-token sk-live-grace")

    logger = _LoggerStub()
    monkeypatch.setattr(scheduler, "logger", logger)

    created = {}

    def _fake_create_task(coro, *, name=None):
        created["name"] = name
        coro.close()
        return SimpleNamespace(name=name)

    monkeypatch.setattr(scheduler.asyncio, "create_task", _fake_create_task)

    task = await scheduler.start_outputs_purge_scheduler()

    assert task is not None
    assert created == {"name": "outputs_purge_scheduler"}
    assert logger.debugs == [
        "outputs_purge: invalid OUTPUTS_PURGE_INTERVAL_SEC; using default",
        "outputs_purge: invalid OUTPUTS_PURGE_GRACE_DAYS; using default",
    ]
    assert logger.binds == [{"error_type": "ValueError"}, {"error_type": "ValueError"}]
    logged = "\n".join(logger.debugs + logger.infos)
    assert "/private/output-token" not in logged
    assert "/private/grace-token" not in logged
    assert "sk-live-interval" not in logged
    assert "sk-live-grace" not in logged


@pytest.mark.asyncio
async def test_outputs_purge_scheduler_runner_failure_log_is_sanitized(monkeypatch):
    monkeypatch.setenv("OUTPUTS_PURGE_ENABLED", "true")
    monkeypatch.setenv("OUTPUTS_PURGE_INTERVAL_SEC", "1")

    logger = _LoggerStub()
    metrics = _MetricsStub()
    monkeypatch.setattr(scheduler, "logger", logger)
    monkeypatch.setattr(scheduler, "get_metrics_registry", lambda: metrics)

    def _fail_enumerate_user_ids():
        raise RuntimeError("secret /tmp/outputs-runner-path sk-live-runner")

    monkeypatch.setattr(scheduler, "_enumerate_user_ids", _fail_enumerate_user_ids)

    sleep_calls = {"count": 0}

    async def _fake_sleep(_seconds: float):
        sleep_calls["count"] += 1
        if sleep_calls["count"] >= 2:
            raise asyncio.CancelledError
        return None

    monkeypatch.setattr(scheduler.asyncio, "sleep", _fake_sleep)

    task = await scheduler.start_outputs_purge_scheduler()
    assert task is not None
    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert logger.debugs == ["Outputs purge run failed"]
    assert logger.binds[-1] == {"error_type": "RuntimeError"}
    logged = "\n".join(logger.debugs + logger.infos + logger.warnings)
    assert "/tmp/outputs-runner-path" not in logged
    assert "sk-live-runner" not in logged
    assert metrics.calls == [
        (
            "app_exception_events_total",
            {"labels": {"component": "outputs_purge", "event": "purge_run_failed"}},
        )
    ]


def test_enumerate_user_ids_base_dir_failure_log_is_sanitized(monkeypatch):
    logger = _LoggerStub()
    metrics = _MetricsStub()
    monkeypatch.setattr(scheduler, "logger", logger)
    monkeypatch.setattr(scheduler, "get_metrics_registry", lambda: metrics)

    def _fail_get_user_db_base_dir():
        raise RuntimeError("cannot inspect /tmp/outputs-secret-token")

    monkeypatch.setattr(scheduler.DatabasePaths, "get_user_db_base_dir", _fail_get_user_db_base_dir)

    assert scheduler._enumerate_user_ids() == []
    assert logger.debugs[-1] == "outputs_purge: failed to resolve user db base dir"
    assert logger.binds[-1] == {"error_type": "RuntimeError"}
    assert "/tmp/outputs-secret-token" not in "\n".join(logger.debugs)
    assert metrics.calls == [
        (
            "app_warning_events_total",
            {"labels": {"component": "outputs_purge", "event": "settings_user_db_dir_read_failed"}},
        )
    ]


def test_enumerate_user_ids_single_user_fallback_log_is_sanitized(monkeypatch, tmp_path):
    logger = _LoggerStub()
    metrics = _MetricsStub()
    monkeypatch.setattr(scheduler, "logger", logger)
    monkeypatch.setattr(scheduler, "get_metrics_registry", lambda: metrics)
    monkeypatch.setattr(scheduler.DatabasePaths, "get_user_db_base_dir", lambda: tmp_path)

    def _fail_get_single_user_id():
        raise RuntimeError("cannot derive /tmp/outputs-single-user-secret")

    monkeypatch.setattr(scheduler.DatabasePaths, "get_single_user_id", _fail_get_single_user_id)

    assert scheduler._enumerate_user_ids() == []
    assert logger.debugs[-1] == "outputs_purge: failed to derive single_user_id"
    assert logger.binds[-1] == {"error_type": "RuntimeError"}
    assert "/tmp/outputs-single-user-secret" not in "\n".join(logger.debugs)
    assert metrics.calls == [
        (
            "app_warning_events_total",
            {"labels": {"component": "outputs_purge", "event": "single_user_id_fallback_failed"}},
        )
    ]


def test_enumerate_user_ids_skips_non_int_dir_without_echoing_name(monkeypatch, tmp_path):
    (tmp_path / "17").mkdir()
    (tmp_path / "sk-live-output-dir").mkdir()

    logger = _LoggerStub()
    metrics = _MetricsStub()
    monkeypatch.setattr(scheduler, "logger", logger)
    monkeypatch.setattr(scheduler, "get_metrics_registry", lambda: metrics)
    monkeypatch.setattr(scheduler.DatabasePaths, "get_user_db_base_dir", lambda: tmp_path)

    assert scheduler._enumerate_user_ids() == [17]
    assert logger.debugs[-1] == "outputs_purge: skipping non-int user dir"
    assert "sk-live-output-dir" not in "\n".join(logger.debugs)
    assert "invalid literal" not in "\n".join(logger.debugs)
    assert metrics.calls == [
        (
            "app_warning_events_total",
            {"labels": {"component": "outputs_purge", "event": "invalid_user_dir_name"}},
        )
    ]


def _purge_store(monkeypatch, *, retention=None, deleted=None):
    """Supply candidate rows or a failure at either repository read boundary."""
    db = Mock(spec=scheduler.CollectionsDatabase)
    db.user_id = "7"
    db.backend.execute.return_value.rows = []

    def list_paths(*, now_iso, soft_deleted_grace_days=None):
        result = retention if soft_deleted_grace_days is None else deleted
        if isinstance(result, Exception):
            raise result
        return (result or {}).items()

    db.iter_due_output_paths.side_effect = list_paths
    monkeypatch.setattr(scheduler.CollectionsDatabase, "for_user", lambda user_id: contextlib.nullcontext(db))
    return db


@pytest.mark.asyncio
async def test_purge_for_user_retention_candidate_query_warning_is_sanitized(monkeypatch):
    _purge_store(monkeypatch, retention=RuntimeError("secret /tmp/retention-path sk-live-retention"))

    logger = _LoggerStub()
    metrics = _MetricsStub()
    monkeypatch.setattr(scheduler, "logger", logger)
    monkeypatch.setattr(scheduler, "get_metrics_registry", lambda: metrics)

    removed, files_deleted = await scheduler._purge_for_user(user_id=7, delete_files=False, grace_days=30)

    assert (removed, files_deleted) == (0, 0)
    assert logger.warnings == ["outputs_purge: error selecting retention candidates for user 7"]
    assert logger.binds[-1] == {"error_type": "RuntimeError"}
    logged = "\n".join(logger.debugs + logger.infos + logger.warnings)
    assert "/tmp/retention-path" not in logged
    assert "sk-live-retention" not in logged
    assert metrics.calls == [
        (
            "app_exception_events_total",
            {"labels": {"component": "outputs_purge", "event": "select_retention_candidates_failed"}},
        )
    ]


@pytest.mark.asyncio
async def test_purge_for_user_deleted_candidate_query_warning_is_sanitized(monkeypatch):
    _purge_store(monkeypatch, deleted=RuntimeError("secret /tmp/deleted-path sk-live-deleted"))

    logger = _LoggerStub()
    metrics = _MetricsStub()
    monkeypatch.setattr(scheduler, "logger", logger)
    monkeypatch.setattr(scheduler, "get_metrics_registry", lambda: metrics)

    removed, files_deleted = await scheduler._purge_for_user(user_id=7, delete_files=False, grace_days=30)

    assert (removed, files_deleted) == (0, 0)
    assert logger.warnings == ["outputs_purge: error selecting deleted candidates for user 7"]
    assert logger.binds[-1] == {"error_type": "RuntimeError"}
    logged = "\n".join(logger.debugs + logger.infos + logger.warnings)
    assert "/tmp/deleted-path" not in logged
    assert "sk-live-deleted" not in logged
    assert metrics.calls == [
        (
            "app_exception_events_total",
            {"labels": {"component": "outputs_purge", "event": "select_deleted_candidates_failed"}},
        )
    ]




@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "event", "file_count"),
    [
        ("invalid_path", "file_delete_failed", 0),
        ("unlink", "file_delete_failed", 0),
        ("open_media", "open_media_failed", 1),
        ("history", "history_update_failed", 1),
        ("delete", "db_delete_failed", 1),
    ],
)
async def test_failed_effect_keeps_locator_and_reports_safe_phase(monkeypatch, tmp_path, failure, event, file_count):
    from tldw_Server_API.app.core.DB_Management.backends import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.factory import reset_managed_sqlite_backends
    from tldw_Server_API.app.services import output_cleanup

    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))
    )
    try:
        db = scheduler.CollectionsDatabase.from_backend(7, backend)
        monkeypatch.setattr(scheduler.CollectionsDatabase, "for_user", lambda uid: contextlib.nullcontext(db))
        root = tmp_path / "files"
        root.mkdir()
        monkeypatch.setattr(scheduler.DatabasePaths, "get_user_outputs_dir", lambda uid: root)
        history = str(tmp_path / "media.db")
        monkeypatch.setattr(scheduler.DatabasePaths, "get_media_db_path", lambda uid: history)
        with scheduler.managed_media_database("seed", db_path=history):
            pass
        output = db.create_output_artifact(
            type_="speech", title="speech", format_="md", storage_path="voice.md", retention_until="2000-01-01",
        )
        path = root / output.storage_path
        path.write_bytes(b"audio")
        driver_detail = "private failure detail"
        from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

        def denied(*args, **kwargs):
            raise OSError(driver_detail)

        if failure == "invalid_path":
            db.backend.execute("UPDATE outputs SET storage_path=? WHERE id=?", (str(tmp_path / driver_detail), output.id))
        elif failure == "unlink":
            monkeypatch.setattr(type(path), "unlink", denied)
        elif failure == "open_media":
            monkeypatch.setattr(scheduler, "managed_media_database", denied)
        elif failure == "history":
            with scheduler.managed_media_database(
                "seed-history", db_path=str(scheduler.DatabasePaths.get_media_db_path(7))
            ) as media:
                media.create_tts_history_entry(user_id="7", output_id=output.id, text_hash="test")
            monkeypatch.setattr(MediaDatabase, "mark_tts_history_artifacts_deleted_for_output", denied)
        else:
            monkeypatch.setattr(output_cleanup.store, "finish", denied)

        logger = _LoggerStub()
        metrics = _MetricsStub()
        monkeypatch.setattr(output_cleanup, "logger", logger)
        monkeypatch.setattr(output_cleanup, "get_metrics_registry", lambda: metrics)
        assert await scheduler._purge_for_user(7, True, 30) == (0, file_count)  # nosec B101
        assert logger.binds[-1]["event"] == event and driver_detail not in str(logger.binds + logger.warnings)  # nosec B101
        assert metrics.calls[0][1]["labels"] == {"component": "outputs_purge", "event": event}  # nosec B101
        assert db.get_output_artifact(output.id, include_deleted=True).id == output.id  # nosec B101
    finally:
        reset_managed_sqlite_backends(backends=[backend])
