import os
import json
import asyncio
from pathlib import Path
import pytest
from loguru import logger

from tldw_Server_API.app.core.Character_Chat.constants import MAX_REGEX_LENGTH
from tldw_Server_API.app.core.Monitoring.topic_monitoring_service import (
    TopicMonitoringService,
    get_topic_monitoring_service,
    _reset_topic_monitoring_service,
)
from tldw_Server_API.app.api.v1.schemas.monitoring_schemas import Watchlist, WatchlistRule
from tldw_Server_API.app.core.DB_Management.TopicMonitoring_DB import (
    TopicMonitoringDB,
    TopicAlert,
    WatchlistRecord,
    WatchlistRuleRecord,
)


pytestmark = pytest.mark.unit


def test_topic_monitoring_alert_creation(tmp_path, monkeypatch):


    # Point alerts DB to a temp file
    db_file = tmp_path / "alerts.db"
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db_file))
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    # Use an in-memory watchlists file to avoid writing to repo
    wl_file = tmp_path / "watchlists.json"
    wl_file.write_text(json.dumps({"watchlists": []}), encoding="utf-8")
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(wl_file))

    # Ensure the singleton picks up the temp paths for this test run
    _reset_topic_monitoring_service()
    svc = get_topic_monitoring_service()
    svc.reload()

    # Create watchlist for user 'u1' with a literal pattern
    wl = Watchlist(
        name="Test WL",
        description="Detect 'badword'",
        enabled=True,
        scope_type="user",
        scope_id="u1",
        rules=[WatchlistRule(pattern="badword", category="custom", severity="warning")],
    )
    wl = svc.upsert_watchlist(wl)

    # Evaluate input text and generate alert
    count = svc.evaluate_and_alert(user_id="u1", text="This has a badword here.", source="chat.input")
    assert count >= 1

    # Check the alert persisted
    db = TopicMonitoringDB(db_path=str(db_file))
    items = db.list_alerts(user_id="u1")
    assert len(items) >= 1
    assert any("badword" in (it.get("pattern") or "") for it in items)


def test_topic_monitoring_regex_pattern_with_flags(tmp_path, monkeypatch):


    db_file = tmp_path / "alerts.db"
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db_file))
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    wl_file = tmp_path / "watchlists.json"
    wl_file.write_text(json.dumps({"watchlists": []}), encoding="utf-8")
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(wl_file))

    _reset_topic_monitoring_service()
    svc = get_topic_monitoring_service()
    svc.reload()

    wl = Watchlist(
        name="Regex WL",
        description="Detect regex with flags",
        enabled=True,
        scope_type="user",
        scope_id="u1",
        rules=[WatchlistRule(pattern="/badword/i", category="custom", severity="warning")],
    )
    svc.upsert_watchlist(wl)

    count = svc.evaluate_and_alert(user_id="u1", text="BADWORD here", source="chat.input")
    assert count >= 1

    db = TopicMonitoringDB(db_path=str(db_file))
    items = db.list_alerts(user_id="u1")
    assert any((it.get("pattern") or "") == "badword" for it in items)


def test_topic_monitoring_regex_uses_shared_safety_validator(tmp_path, monkeypatch):
    import tldw_Server_API.app.core.Monitoring.topic_monitoring_service as tms

    db_file = tmp_path / "alerts.db"
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db_file))
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    wl_file = tmp_path / "watchlists.json"
    wl_file.write_text(json.dumps({"watchlists": []}), encoding="utf-8")
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(wl_file))
    monkeypatch.setattr(tms, "validate_regex_safety", lambda _pattern: (False, "blocked"), raising=False)

    _reset_topic_monitoring_service()
    svc = get_topic_monitoring_service()
    svc.reload()

    wl = Watchlist(
        name="Unsafe Regex WL",
        description="Validator should reject",
        enabled=True,
        scope_type="user",
        scope_id="u1",
        rules=[WatchlistRule(pattern="/badword/i", category="custom", severity="warning")],
    )
    svc.upsert_watchlist(wl)

    count = svc.evaluate_and_alert(user_id="u1", text="BADWORD here", source="chat.input")

    assert count == 0
    db = TopicMonitoringDB(db_path=str(db_file))
    assert db.list_alerts(user_id="u1") == []


def test_topic_monitoring_regex_uses_shared_length_limit():
    expr = "a" * (MAX_REGEX_LENGTH + 1)

    assert TopicMonitoringService._is_regex_dangerous(expr) is True


def test_topic_monitoring_skips_empty_pattern(tmp_path, monkeypatch):


    db_file = tmp_path / "alerts.db"
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db_file))
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    wl_file = tmp_path / "watchlists.json"
    wl_file.write_text(json.dumps({"watchlists": []}), encoding="utf-8")
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(wl_file))

    _reset_topic_monitoring_service()
    svc = get_topic_monitoring_service()
    svc.reload()

    wl = Watchlist(
        name="Empty Pattern WL",
        description="Should be ignored",
        enabled=True,
        scope_type="user",
        scope_id="u1",
        rules=[WatchlistRule(pattern="", category="custom", severity="warning")],
    )
    svc.upsert_watchlist(wl)

    count = svc.evaluate_and_alert(user_id="u1", text="anything", source="chat.input")
    assert count == 0

    db = TopicMonitoringDB(db_path=str(db_file))
    items = db.list_alerts(user_id="u1")
    assert items == []


def test_topic_monitoring_streaming_dedupe(tmp_path, monkeypatch):
    db_file = tmp_path / "alerts.db"
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db_file))
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    wl_file = tmp_path / "watchlists.json"
    wl_file.write_text(json.dumps({"watchlists": []}), encoding="utf-8")
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(wl_file))

    _reset_topic_monitoring_service()
    svc = get_topic_monitoring_service()
    svc.reload()

    wl = Watchlist(
        name="Streaming WL",
        description="Detect 'alert'",
        enabled=True,
        scope_type="user",
        scope_id="u1",
        rules=[WatchlistRule(pattern="alert", category="custom", severity="warning")],
    )
    svc.upsert_watchlist(wl)

    created1 = svc.evaluate_and_alert(
        user_id="u1",
        text="alert me please",
        source="chat.output",
        source_id="stream-1",
        chunk_id="stream-1:1",
        chunk_seq=1,
    )
    created2 = svc.evaluate_and_alert(
        user_id="u1",
        text="alert me please",
        source="chat.output",
        source_id="stream-1",
        chunk_id="stream-1:2",
        chunk_seq=2,
    )

    assert created1 == 1
    assert created2 == 0

    db = TopicMonitoringDB(db_path=str(db_file))
    items = db.list_alerts(user_id="u1")
    assert len(items) == 1


def test_topic_monitoring_streaming_dedupe_is_per_watchlist(tmp_path, monkeypatch):
    db_file = tmp_path / "alerts.db"
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db_file))
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    wl_file = tmp_path / "watchlists.json"
    wl_file.write_text(json.dumps({"watchlists": []}), encoding="utf-8")
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(wl_file))

    _reset_topic_monitoring_service()
    svc = get_topic_monitoring_service()
    svc.reload()

    rule = WatchlistRule(rule_id="shared-rule", pattern="alert", category="custom", severity="warning")
    wl1 = Watchlist(
        name="Streaming WL One",
        description="First watchlist",
        enabled=True,
        scope_type="user",
        scope_id="u1",
        rules=[rule],
    )
    wl2 = Watchlist(
        name="Streaming WL Two",
        description="Second watchlist",
        enabled=True,
        scope_type="user",
        scope_id="u1",
        rules=[rule],
    )
    svc.upsert_watchlist(wl1)
    svc.upsert_watchlist(wl2)

    created = svc.evaluate_and_alert(
        user_id="u1",
        text="alert me please",
        source="chat.output",
        source_id="stream-1",
        chunk_id="stream-1:1",
        chunk_seq=1,
    )

    assert created == 2

    db = TopicMonitoringDB(db_path=str(db_file))
    items = db.list_alerts(user_id="u1")
    assert len(items) == 2


def test_topic_monitoring_allows_duplicate_rule_ids_across_watchlists(tmp_path, monkeypatch):
    db_file = tmp_path / "alerts.db"
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db_file))
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    wl_file = tmp_path / "watchlists.json"
    wl_file.write_text(json.dumps({"watchlists": []}), encoding="utf-8")
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(wl_file))

    _reset_topic_monitoring_service()
    svc = get_topic_monitoring_service()
    svc.reload()

    rule = WatchlistRule(pattern="shared", category="custom", severity="warning")
    wl1 = Watchlist(
        name="WL One",
        description="First watchlist",
        enabled=True,
        scope_type="user",
        scope_id="u1",
        rules=[rule],
    )
    wl2 = Watchlist(
        name="WL Two",
        description="Second watchlist",
        enabled=True,
        scope_type="user",
        scope_id="u2",
        rules=[rule],
    )

    svc.upsert_watchlist(wl1)
    svc.upsert_watchlist(wl2)

    db = TopicMonitoringDB(db_path=str(db_file))
    watchlists = db.list_watchlists(include_rules=True)
    by_name = {wl.get("name"): wl for wl in watchlists}
    rule_id_1 = by_name["WL One"]["rules"][0]["rule_id"]
    rule_id_2 = by_name["WL Two"]["rules"][0]["rule_id"]
    assert rule_id_1 == rule_id_2


def test_list_watchlists_include_rules_materializes_rows_without_index_error(tmp_path: Path) -> None:
    db_file = tmp_path / "alerts.db"
    db = TopicMonitoringDB(db_path=str(db_file))

    watchlist_id = "wl-materialize"
    db.upsert_watchlist(
        WatchlistRecord(
            id=watchlist_id,
            name="Materialize Test",
            scope_type="user",
            scope_id="u1",
        )
    )
    db.replace_watchlist_rules(
        watchlist_id,
        [
            WatchlistRuleRecord(
                rule_id="rule-1",
                watchlist_id=watchlist_id,
                pattern="badword",
                category="custom",
                severity="warning",
                tags=["a", "b"],
            )
        ],
    )

    rows = db.list_watchlists(include_rules=True)

    assert len(rows) == 1
    assert rows[0]["id"] == watchlist_id
    assert rows[0]["rules"][0]["rule_id"] == "rule-1"
    assert rows[0]["rules"][0]["watchlist_id"] == watchlist_id


def test_topic_monitoring_global_watchlist_without_user_id(tmp_path, monkeypatch):
    db_file = tmp_path / "alerts.db"
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db_file))
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    wl_file = tmp_path / "watchlists.json"
    wl_file.write_text(json.dumps({"watchlists": []}), encoding="utf-8")
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(wl_file))

    _reset_topic_monitoring_service()
    svc = get_topic_monitoring_service()
    svc.reload()

    wl = Watchlist(
        name="Global WL",
        description="Global watchlist",
        enabled=True,
        scope_type="global",
        scope_id=None,
        rules=[WatchlistRule(pattern="needle", category="custom", severity="warning")],
    )
    svc.upsert_watchlist(wl)

    created = svc.evaluate_and_alert(user_id=None, text="find the needle here", source="ingestion")
    assert created >= 1

    db = TopicMonitoringDB(db_path=str(db_file))
    items = db.list_alerts(scope_type="global")
    assert len(items) >= 1
    assert items[0].get("user_id") is None


def test_topic_monitoring_global_dedupe(tmp_path, monkeypatch):
    db_file = tmp_path / "alerts.db"
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db_file))
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    wl_file = tmp_path / "watchlists.json"
    wl_file.write_text(json.dumps({"watchlists": []}), encoding="utf-8")
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(wl_file))

    _reset_topic_monitoring_service()
    svc = get_topic_monitoring_service()
    svc.reload()

    wl = Watchlist(
        name="Global WL Dedupe",
        description="Global watchlist",
        enabled=True,
        scope_type="global",
        scope_id=None,
        rules=[WatchlistRule(pattern="needle", category="custom", severity="warning")],
    )
    svc.upsert_watchlist(wl)

    created1 = svc.evaluate_and_alert(user_id=None, text="needle here", source="ingestion")
    created2 = svc.evaluate_and_alert(user_id=None, text="needle here", source="ingestion")

    assert created1 == 1
    assert created2 == 0


def test_list_alerts_without_user_id_returns_all(tmp_path: Path) -> None:
    db_file = tmp_path / "alerts.db"
    db = TopicMonitoringDB(db_path=str(db_file))
    db.insert_alert(
        TopicAlert(
            user_id=None,
            scope_type="global",
            scope_id=None,
            source="ingestion",
            watchlist_id="w1",
            rule_category="test",
            rule_severity="warning",
            pattern="needle",
            text_snippet="needle",
        )
    )
    db.insert_alert(
        TopicAlert(
            user_id="u1",
            scope_type="user",
            scope_id="u1",
            source="chat.input",
            watchlist_id="w2",
            rule_category="test",
            rule_severity="warning",
            pattern="badword",
            text_snippet="badword",
        )
    )

    all_items = db.list_alerts()
    assert len(all_items) == 2

    user_items = db.list_alerts(user_id="u1")
    assert len(user_items) == 1
    assert user_items[0].get("user_id") == "u1"


def test_insert_alert_if_not_duplicate_keeps_check_and_insert_atomic(tmp_path: Path) -> None:
    db = TopicMonitoringDB(db_path=str(tmp_path / "alerts.db"))
    alert = TopicAlert(
        user_id="u1",
        scope_type="user",
        scope_id="u1",
        source="chat.input",
        watchlist_id="w1",
        rule_id="r1",
        rule_category="test",
        rule_severity="warning",
        pattern="needle",
        text_snippet="needle",
    )

    first_id = db.insert_alert_if_not_duplicate(alert, window_seconds=300)
    second_id = db.insert_alert_if_not_duplicate(alert, window_seconds=300)

    assert isinstance(first_id, int)
    assert second_id is None
    items = db.list_alerts(user_id="u1")
    assert len(items) == 1
    assert items[0]["id"] == first_id


def test_topic_monitoring_reload_updates_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db1 = tmp_path / "db1" / "alerts.db"
    wl1 = tmp_path / "wl1" / "watchlists.json"
    wl1.parent.mkdir(parents=True, exist_ok=True)
    wl1.write_text(json.dumps({"watchlists": []}), encoding="utf-8")
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db1))
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(wl1))
    monkeypatch.setenv("MONITORING_ENABLED", "true")

    _reset_topic_monitoring_service()
    svc = get_topic_monitoring_service()

    db2 = tmp_path / "db2" / "alerts.db"
    wl2 = tmp_path / "wl2" / "watchlists.json"
    wl2.parent.mkdir(parents=True, exist_ok=True)
    wl2.write_text(json.dumps({"watchlists": []}), encoding="utf-8")
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db2))
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(wl2))

    svc.reload()

    assert Path(svc._db_path) == db2
    assert Path(svc._watchlists_path) == wl2

    wl = Watchlist(
        name="Reload WL",
        description="Reload target",
        enabled=True,
        scope_type="user",
        scope_id="u1",
        rules=[WatchlistRule(pattern="reload", category="custom", severity="warning")],
    )
    svc.upsert_watchlist(wl)
    created = svc.evaluate_and_alert(user_id="u1", text="reload", source="chat.input")
    assert created == 1

    db = TopicMonitoringDB(db_path=str(db2))
    items = db.list_alerts(user_id="u1")
    assert len(items) == 1


def test_topic_monitoring_reload_refreshes_dedupe_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "alerts.db"
    wl_file = tmp_path / "watchlists.json"
    wl_file.write_text(json.dumps({"watchlists": []}), encoding="utf-8")

    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db_file))
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(wl_file))
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    monkeypatch.setenv("TOPIC_MONITOR_DEDUP_SECONDS", "300")
    monkeypatch.setenv("TOPIC_MONITOR_SIMHASH_DISTANCE", "3")

    _reset_topic_monitoring_service()
    svc = get_topic_monitoring_service()

    assert svc._dedup_window_seconds == 300
    assert svc._simhash_distance == 3

    monkeypatch.setenv("TOPIC_MONITOR_DEDUP_SECONDS", "30")
    monkeypatch.setenv("TOPIC_MONITOR_SIMHASH_DISTANCE", "1")

    svc.reload()

    assert svc._dedup_window_seconds == 30
    assert svc._simhash_distance == 1


def test_topic_monitoring_dedupe_prunes_stale_streams(tmp_path, monkeypatch):
    import tldw_Server_API.app.core.Monitoring.topic_monitoring_service as tms

    db_file = tmp_path / "alerts.db"
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db_file))
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    monkeypatch.setenv("TOPIC_MONITOR_DEDUP_SECONDS", "1")
    wl_file = tmp_path / "watchlists.json"
    wl_file.write_text(json.dumps({"watchlists": []}), encoding="utf-8")
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(wl_file))

    _reset_topic_monitoring_service()
    svc = get_topic_monitoring_service()
    svc.reload()

    monkeypatch.setattr(tms.time, "monotonic", lambda: 0.0)
    svc._dedupe_should_skip(stream_id="s1", rule_id="r1", text="alpha")
    assert "s1" in svc._dedupe_state

    monkeypatch.setattr(tms.time, "monotonic", lambda: 2.0)
    svc._dedupe_should_skip(stream_id="s2", rule_id="r1", text="beta")
    assert "s1" not in svc._dedupe_state


def test_topic_monitoring_notify_fallback_log_omits_raw_exception(tmp_path, monkeypatch):
    import tldw_Server_API.app.core.Monitoring.topic_monitoring_service as tms

    db_file = tmp_path / "alerts.db"
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db_file))
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    wl_file = tmp_path / "watchlists.json"
    wl_file.write_text(json.dumps({"watchlists": []}), encoding="utf-8")
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(wl_file))

    _reset_topic_monitoring_service()
    svc = get_topic_monitoring_service()
    svc.reload()

    wl = Watchlist(
        name="Notify Fallback WL",
        description="Force notification fallback",
        enabled=True,
        scope_type="user",
        scope_id="u1",
        rules=[WatchlistRule(pattern="notify", category="custom", severity="warning")],
    )
    svc.upsert_watchlist(wl)

    class FailingNotifier:
        def notify(self, alert):
            raise RuntimeError("raw secret path /tmp/topic-monitoring-secret api_key=abc123")

    logs: list[str] = []
    handler_id = logger.add(logs.append, level="DEBUG", format="{message}")
    monkeypatch.setattr(tms, "get_notification_service", lambda: FailingNotifier())
    try:
        created = svc.evaluate_and_alert(user_id="u1", text="notify user", source="chat.input")
    finally:
        logger.remove(handler_id)

    assert created == 1
    joined = "\n".join(logs)
    assert "Topic monitoring notify skipped" in joined
    assert "raw secret path" not in joined
    assert "/tmp/topic-monitoring-secret" not in joined
    assert "api_key=abc123" not in joined



def _definition(wid, *, name=None, word="original", managed_by=None):
    return {
        "id": wid,
        "name": name or wid,
        "scope_type": "all",
        "scope_id": "ignored",
        "managed_by": managed_by,
        "rules": [{"rule_id": "one", "pattern": word, "severity": "info"}],
    }


@pytest.fixture
def monitor_api(tmp_path, monkeypatch):
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints import monitoring
    from tldw_Server_API.app.core.AuthNZ.permissions import SYSTEM_LOGS
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
    from tldw_Server_API.app.core.Monitoring import topic_monitoring_service as module

    path = tmp_path / "watchlists.json"
    path.write_text(json.dumps({"watchlists": [_definition("keep"), _definition("formerly")]}))
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(tmp_path / "monitor.db"))
    monkeypatch.setenv("TOPIC_MONITOR_DEDUP_SECONDS", "0")
    monkeypatch.setattr(
        module, "load_and_log_configs", lambda: {"monitoring": {"enabled": True, "watchlists_file": str(path)}}
    )
    service = TopicMonitoringService()
    app = FastAPI()
    app.include_router(monitoring.router, prefix="/api/v1")
    principal = AuthPrincipal(
        kind="api_key",
        user_id=41,
        api_key_id=73,
        subject="monitor-admin",
        roles=[],
        permissions=[SYSTEM_LOGS],
        is_admin=False,
        org_ids=[],
        team_ids=[],
    )

    async def authenticated(request: Request):
        request.state._api_key_scope = "write"
        request.state.auth = AuthContext(
            principal=principal, ip="127.0.0.1", user_agent="monitor-test", request_id="test"
        )
        return principal

    app.dependency_overrides[monitoring.get_auth_principal] = authenticated
    monkeypatch.setattr(monitoring, "get_topic_monitoring_service", lambda: service)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, service, path


MONITOR = "/api/v1/monitoring"


def _state(service):
    durable = TopicMonitoringDB(service._db_path).list_watchlists()
    active = {wl.id: wl.model_dump() for wl in service.list_watchlists()}
    patterns = {wid: [(rule.rule_id, rule.regex.pattern) for rule in rules] for wid, rules in service._compiled.items()}
    return durable, active, patterns


def _reject_second_rule(service):
    import sqlite3

    with sqlite3.connect(service._db_path) as conn:
        conn.execute(
            "CREATE TRIGGER reject_test_rule BEFORE INSERT ON monitoring_watchlist_rules "
            "WHEN NEW.rule_id='second' BEGIN SELECT RAISE(ABORT,'temporary test write failure'); END"
        )


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("failure", ["severity", "second_rule"])
def test_failed_mounted_upsert_preserves_the_header_rules_and_compiled_view(monitor_api, existing, failure):
    client, service, _ = monitor_api
    old = _state(service)
    payload = _definition("keep" if existing else "new", name="Changed header", word="updated")
    payload.update(scope_type="team", scope_id="42", enabled=False)
    payload["rules"].append({"rule_id": "second", "pattern": "other", "severity": "warning"})
    if failure == "severity":
        payload["rules"][1]["severity"] = "invalid"
        expected = 400
    else:
        _reject_second_rule(service)
        expected = 500
    response = client.post(f"{MONITOR}/watchlists", json=payload)
    assert response.status_code == expected
    assert _state(service) == old


@pytest.mark.parametrize("mode", ["delete_missing", "disable_missing"])
@pytest.mark.parametrize("failure", ["shape", "entry", "severity", "scope", "second_rule", "unreadable"])
def test_failed_reload_preserves_every_previously_active_definition(monitor_api, mode, failure):
    client, service, path = monitor_api
    old = _state(service)
    desired = [_definition("keep", name="Changed header", word="updated"), _definition("added")]
    expected = 400
    if failure == "shape":
        data = {"different_key": []}
    else:
        data = {"watchlists": desired}
        if failure == "entry":
            desired[1] = {"name": "invalid entry", "rules": [{"severity": "info"}]}
        elif failure == "severity":
            desired[1]["rules"][0]["severity"] = "invalid"
        elif failure == "scope":
            desired[1].update(scope_type="org", scope_id=None)
        elif failure == "second_rule":
            _reject_second_rule(service)
            desired[1]["rules"].append({"rule_id": "second", "pattern": "two"})
            expected = 500
    path.write_text(json.dumps(data))
    if failure == "unreadable":
        path.unlink()
        expected = 500
    response = client.post(f"{MONITOR}/reload", params={mode: True})
    assert response.status_code == expected
    assert _state(service) == old


@pytest.mark.parametrize("mode", ["delete_missing", "disable_missing"])
@pytest.mark.parametrize("include_unmanaged", [False, True])
def test_valid_reload_and_explicit_empty_apply_only_authorized_prunes(monitor_api, mode, include_unmanaged):
    client, service, path = monitor_api
    response = client.post(f"{MONITOR}/watchlists", json=_definition("manual", managed_by="api"))
    assert response.status_code == 200
    path.write_text(json.dumps([_definition("keep", word="changed")]))
    params = {mode: True, "include_unmanaged": include_unmanaged}
    assert client.post(f"{MONITOR}/reload", params=params).status_code == 200
    active = {w.id for w in service.list_watchlists() if w.enabled}
    assert active == ({"keep"} if include_unmanaged else {"keep", "manual"})
    assert service._compiled["keep"][0].regex.pattern == "changed"
    path.write_text(json.dumps({"watchlists": []}))
    assert client.post(f"{MONITOR}/reload", params=params).status_code == 200
    db = TopicMonitoringDB(service._db_path)
    rows = {w["id"]: w for w in db.list_watchlists()}
    if mode == "delete_missing":
        assert set(rows) == (set() if include_unmanaged else {"manual"})
    else:
        assert {wid for wid, row in rows.items() if row["enabled"]} == (set() if include_unmanaged else {"manual"})
        assert rows["keep"]["rules"][0]["pattern"] == "changed"


@pytest.mark.asyncio
async def test_topic_monitoring_background_fallback_log_omits_raw_exception(monkeypatch):
    svc = TopicMonitoringService.__new__(TopicMonitoringService)
    monkeypatch.setattr(svc, "_monitoring_active", lambda: True)
    monkeypatch.setattr(svc, "_applicable_watchlists", lambda *args, **kwargs: [("wl", object())])

    def fail_evaluate(*args, **kwargs):
        raise RuntimeError("raw background path /tmp/topic-background-secret token=abc123")

    async def run_inline(func, /, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(svc, "evaluate_and_alert", fail_evaluate)
    monkeypatch.setattr(asyncio, "to_thread", run_inline)

    logs: list[str] = []
    handler_id = logger.add(logs.append, level="DEBUG", format="{message}")
    try:
        svc.schedule_evaluate_and_alert(user_id="u1", text="body", source="chat.input")
        await asyncio.sleep(0)
    finally:
        logger.remove(handler_id)

    joined = "\n".join(logs)
    assert "Topic monitoring background evaluation failed" in joined
    assert "raw background path" not in joined
    assert "/tmp/topic-background-secret" not in joined
    assert "token=abc123" not in joined


def _hold_sql(db, monkeypatch, match, entered, release=None):
    original = db._connect

    def connect():
        conn = original()

        def trace(sql):
            if match in " ".join(sql.split()).upper():
                entered.set()
                if release is not None:
                    release.wait(10)

        conn.set_trace_callback(trace)
        return conn

    monkeypatch.setattr(db, "_connect", connect)


def test_replacement_never_exposes_a_new_header_with_old_rules(monitor_api, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    _, service, _ = monitor_api
    observer = TopicMonitoringDB(service._db_path)
    before = observer.list_watchlists()
    hold, release = Event(), Event()
    _hold_sql(service._db, monkeypatch, "DELETE FROM MONITORING_WATCHLIST_RULES", hold, release)
    with ThreadPoolExecutor() as workers:
        update = workers.submit(
            service.upsert_watchlist, Watchlist(**_definition("keep", name="Renamed", word="updated"))
        )
        try:
            assert hold.wait(5)
            assert observer.list_watchlists() == before
        finally:
            release.set()
        assert update.result(timeout=5).rules[0].pattern == "updated"


def test_watchlist_reader_uses_one_revision_for_headers_and_rules(monitor_api, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    _, service, _ = monitor_api
    observer = TopicMonitoringDB(service._db_path)
    before = observer.list_watchlists()
    hold, release = Event(), Event()
    _hold_sql(observer, monkeypatch, "SELECT RULE_ID, WATCHLIST_ID", hold, release)
    with ThreadPoolExecutor() as workers:
        read = workers.submit(observer.list_watchlists)
        try:
            assert hold.wait(5)
            service.upsert_watchlist(Watchlist(**_definition("keep", name="Renamed", word="updated")))
        finally:
            release.set()
        assert read.result(timeout=5) == before


@pytest.mark.parametrize("mode", ["delete_missing", "disable_missing"])
def test_waiting_reload_uses_config_published_by_the_preceding_writer(monitor_api, monkeypatch, mode):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    _, service, path = monitor_api
    other = TopicMonitoringService()
    new = _definition("added", word="later", managed_by="config")
    path.write_text(json.dumps([_definition("keep")]))
    writing, release, waiting = Event(), Event(), Event()
    _hold_sql(other._db, monkeypatch, "DELETE FROM MONITORING_WATCHLIST_RULES", writing, release)
    _hold_sql(service._db, monkeypatch, "BEGIN IMMEDIATE", waiting)
    with ThreadPoolExecutor() as workers:
        writer = workers.submit(other.upsert_watchlist, Watchlist(**new))
        try:
            assert writing.wait(5)
            reload = workers.submit(service.reload, **{mode: True})
            assert waiting.wait(5)
            replacement = path.with_suffix(".new")
            replacement.write_text(json.dumps([_definition("keep"), new]))
            replacement.replace(path)
        finally:
            release.set()
        writer.result(timeout=5)
        reload.result(timeout=5)
    assert {wl.id for wl in service.list_watchlists() if wl.enabled} == {"keep", "added"}
    assert service._compiled["added"][0].regex.pattern == "later"


def test_restart_with_an_invalid_seed_keeps_the_last_complete_view(monitor_api):
    _, service, path = monitor_api
    before = _state(service)
    path.write_text(json.dumps([_definition("keep", name="partial"), {"bad": "entry"}]))
    restarted = TopicMonitoringService()
    assert _state(restarted) == before


@pytest.mark.parametrize("mode", ["delete_missing", "disable_missing"])
def test_failed_second_prune_rolls_back_the_first(monitor_api, mode):
    import sqlite3

    client, service, path = monitor_api
    before = _state(service)
    with sqlite3.connect(service._db_path) as conn:
        if mode == "delete_missing":
            conn.execute(
                "CREATE TRIGGER fail_second_delete BEFORE DELETE ON monitoring_watchlists WHEN OLD.id='keep' "
                "BEGIN SELECT RAISE(ABORT,'second action failed'); END"
            )
        else:
            conn.execute(
                "CREATE TRIGGER fail_second_disable BEFORE UPDATE OF enabled ON monitoring_watchlists "
                "WHEN OLD.id='keep' BEGIN SELECT RAISE(ABORT,'second action failed'); END"
            )
    path.write_text("[]")
    assert client.post(f"{MONITOR}/reload", params={mode: True}).status_code == 500
    assert _state(service) == before


def test_seed_respects_unmanaged_natural_key_until_explicitly_included(monitor_api):
    client, service, path = monitor_api
    manual = _definition("manual", name="Named", managed_by="api")
    assert client.post(f"{MONITOR}/watchlists", json=manual).status_code == 200
    configured = _definition("alternate", name="Named", word="changed")
    path.write_text(json.dumps([configured]))
    assert client.post(f"{MONITOR}/reload", params={"delete_missing": True}).status_code == 200
    (row,) = service.list_watchlists()
    assert (row.id, row.managed_by, row.scope_type, row.scope_id, row.rules[0].pattern) == (
        "manual",
        "api",
        "global",
        None,
        "original",
    )
    assert (
        client.post(f"{MONITOR}/reload", params={"delete_missing": True, "include_unmanaged": True}).status_code == 200
    )
    (row,) = service.list_watchlists()
    assert (row.id, row.managed_by, row.rules[0].pattern) == ("manual", "config", "changed")


def test_concurrent_implicit_creates_reuse_one_natural_identity(monitor_api):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    _, svc, _ = monitor_api
    other = TopicMonitoringService()
    start = Barrier(2)

    def upsert(target, word):
        config = _definition(None, name="New", word=word)
        start.wait(timeout=5)
        return target.upsert_watchlist(Watchlist(**config)).id

    with ThreadPoolExecutor() as workers:
        first = workers.submit(upsert, svc, "one")
        second = workers.submit(upsert, other, "two")
        assert first.result(timeout=5) == second.result(timeout=5)
    rows = [r for r in svc._db.list_watchlists() if r["name"] == "New"]
    (row,) = rows
    assert [rule["pattern"] for rule in row["rules"]] in (["one"], ["two"])


def test_failed_read_before_publication_rolls_back_replacements(monitor_api, monkeypatch):
    import sqlite3

    client, service, path = monitor_api
    before = _state(service)
    connect = service._db._connect

    def deny_rule_read():
        conn = connect()

        def authorizer(action, table, column, db, source):
            if action == sqlite3.SQLITE_READ and table == "monitoring_watchlist_rules" and column == "pattern":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_authorizer(authorizer)
        return conn

    path.write_text(json.dumps([_definition("keep", name="updated", word="replaced")]))
    with monkeypatch.context() as patch:
        patch.setattr(service._db, "_connect", deny_rule_read)
        assert client.post(f"{MONITOR}/reload", params={"delete_missing": True}).status_code == 500
    assert _state(service) == before
