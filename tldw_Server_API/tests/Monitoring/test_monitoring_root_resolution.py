import builtins
from pathlib import Path

import pytest

from tldw_Server_API.app.api.v1.endpoints import monitoring as monitoring_ep
from tldw_Server_API.app.api.v1.endpoints.admin import admin_monitoring
from tldw_Server_API.app.core.DB_Management.TopicMonitoring_DB import TopicAlert, TopicMonitoringDB
from tldw_Server_API.app.core.Monitoring import topic_monitoring_service as service
from tldw_Server_API.app.core.Monitoring.topic_monitoring_service import (
    _reset_topic_monitoring_service,
    get_topic_monitoring_service,
)
from tldw_Server_API.app.core.Utils import Utils

pytestmark = pytest.mark.unit


def test_find_project_root_walks_up_to_pyproject(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    nested = repo_root / "tldw_Server_API" / "app" / "api" / "v1" / "endpoints"
    nested.mkdir(parents=True)
    (repo_root / "pyproject.toml").write_text("[tool]\n", encoding="utf-8")

    found = service._find_project_root(nested / "monitoring.py")
    assert found == repo_root


def test_get_topic_monitoring_db_raises_on_invalid_env_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_MODE", "1")
    original_getenv = service.os.getenv

    class _BadPath:
        pass

    def _fake_getenv(key: str, default: str | None = None):  # type: ignore[override]
        if key == "MONITORING_ALERTS_DB":
            return _BadPath()
        return original_getenv(key, default)

    monkeypatch.setattr(service.os, "getenv", _fake_getenv)

    with pytest.raises(RuntimeError) as exc_info:
        monitoring_ep.get_topic_monitoring_db()
    assert "Invalid MONITORING_ALERTS_DB" in str(exc_info.value)
    assert "_BadPath" in str(exc_info.value)


def test_get_topic_monitoring_db_uses_fallback_root_when_get_project_root_import_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _StubDB:
        def __init__(self, db_path: str) -> None:
            self.db_path = db_path

    original_import = builtins.__import__

    def _fake_import(name, globals=None, locals=None, fromlist=(), level=0):  # type: ignore[no-untyped-def]
        if name == "tldw_Server_API.app.core.Utils.Utils":
            raise ImportError("import boom")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setattr("tldw_Server_API.app.core.DB_Management.TopicMonitoring_DB.TopicMonitoringDB", _StubDB)
    monkeypatch.setattr(builtins, "__import__", _fake_import)
    monkeypatch.setenv("MONITORING_ALERTS_DB", "relative/alerts.db")
    monkeypatch.setattr(service, "_find_project_root", lambda _start: tmp_path)

    db = monitoring_ep.get_topic_monitoring_db()
    assert db.db_path == str((tmp_path / "relative/alerts.db").resolve())


@pytest.mark.asyncio
async def test_runtime_alerts_fail_when_import_and_fallback_root_search_fail(
    alert_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def _fake_import(name, globals=None, locals=None, fromlist=(), level=0):  # type: ignore[no-untyped-def]
        if name == "tldw_Server_API.app.core.Utils.Utils":
            raise ImportError("import boom")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    monkeypatch.setenv("MONITORING_ALERTS_DB", "relative/alerts.db")
    monkeypatch.setattr(service, "_find_project_root", lambda _start: None)

    with pytest.raises(RuntimeError) as exc_info:
        monitoring_ep.get_topic_monitoring_db()
    with pytest.raises(RuntimeError) as writer:
        service.TopicMonitoringService()
    with pytest.raises(RuntimeError) as admin:
        await admin_monitoring._get_runtime_alerts_db()
    assert "importing get_project_root failed: import boom" in str(exc_info.value)
    assert str(writer.value) == str(exc_info.value) == str(admin.value)
    assert not (alert_root.parent / "relative/alerts.db").exists()


def test_get_topic_monitoring_db_rejects_relative_path_without_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("MONITORING_ALERTS_DB", "alerts.db")

    with pytest.raises(RuntimeError) as exc_info:
        monitoring_ep.get_topic_monitoring_db()
    msg = str(exc_info.value)
    assert "MONITORING_ALERTS_DB" in msg
    assert "directory" in msg


def test_topic_monitoring_service_rejects_watchlists_path_without_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(tmp_path / "alerts.db"))
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", "watchlists.json")
    _reset_topic_monitoring_service()

    with pytest.raises(RuntimeError) as exc_info:
        get_topic_monitoring_service()
    msg = str(exc_info.value)
    assert "MONITORING_WATCHLISTS_FILE" in msg
    assert "directory" in msg


def test_topic_monitoring_db_rejects_relative_path_without_directory() -> None:
    with pytest.raises(RuntimeError) as exc_info:
        TopicMonitoringDB(db_path="monitoring_alerts.db")
    assert "directory" in str(exc_info.value)


@pytest.fixture
def alert_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Place the installation and working directory under distinct temporary paths."""
    root = tmp_path / "installation"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(root / "watchlists.json"))
    monkeypatch.setattr(service, "load_and_log_configs", lambda: {})
    monkeypatch.setattr(Utils, "get_project_root", lambda: str(root))
    return root


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["absolute", "relative", "default"])
async def test_runtime_alert_store_is_shared(alert_root: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    if mode == "default":
        monkeypatch.delenv("MONITORING_ALERTS_DB", raising=False)
        expected = alert_root / "Databases/monitoring_alerts.db"
    else:
        expected = alert_root / "state/alerts.db"
        configured = expected if mode == "absolute" else expected.relative_to(alert_root)
        monkeypatch.setenv("MONITORING_ALERTS_DB", str(configured))
    if mode == "absolute":
        # Standalone installations can use absolute paths without root inference.
        monkeypatch.setattr(Utils, "get_project_root", lambda: None)

    writer = service.TopicMonitoringService()
    alert_id = writer._db.insert_alert(
        TopicAlert(user_id=None, scope_type="global", scope_id=None, source="watchlist", watchlist_id="same-store")
    )
    reader = monitoring_ep.get_topic_monitoring_db()
    admin = await admin_monitoring._get_runtime_alerts_db()

    assert {writer._db_path, reader.db_path, admin.db_path} == {str(expected.resolve())}
    assert reader.get_alert(alert_id)["watchlist_id"] == "same-store"
    identity = f"alert:{alert_id}"
    assert await admin_monitoring._require_runtime_alert_identity_for_mutation(identity, admin) == identity
    assert monitoring_ep.get_topic_monitoring_db() is not reader
    assert await admin_monitoring._get_runtime_alerts_db() is not admin


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ["alerts.db", "", "state/alerts.db"])
async def test_invalid_runtime_alert_location_fails_before_open(
    alert_root: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("MONITORING_ALERTS_DB", raw)
    if raw == "state/alerts.db":
        # A relative root hint must never anchor the database to the working directory.
        monkeypatch.setattr(Utils, "get_project_root", lambda: ".")

    with pytest.raises(RuntimeError, match="MONITORING_ALERTS_DB") as writer:
        service.TopicMonitoringService()
    with pytest.raises(RuntimeError) as reader:
        monitoring_ep.get_topic_monitoring_db()
    with pytest.raises(RuntimeError) as admin:
        await admin_monitoring._get_runtime_alerts_db()
    assert str(writer.value) == str(reader.value) == str(admin.value)
    assert not list(alert_root.parent.rglob("alerts.db"))


def test_alert_reader_caches_only_outside_test_mode(alert_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_MODE", "0")
    monkeypatch.setenv("TLDW_TEST_MODE", "0")
    monkeypatch.setattr(monitoring_ep, "_TOPIC_MONITORING_DB", None)
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(alert_root / "production.db"))
    cached = monitoring_ep.get_topic_monitoring_db()
    assert monitoring_ep.get_topic_monitoring_db() is cached

    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(alert_root / "isolated.db"))
    assert monitoring_ep.get_topic_monitoring_db().db_path == str(alert_root / "isolated.db")
    monkeypatch.setenv("TEST_MODE", "0")
    assert monitoring_ep.get_topic_monitoring_db() is cached
