"""Claims monitoring persists the same settings across supported Media backends."""

from __future__ import annotations

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context


pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres", "postgres-repeatable-read"])
def store(request, monkeypatch, tmp_path: Path):
    if request.param == "postgres-repeatable-read":
        monkeypatch.setenv("PGOPTIONS", r"-c default_transaction_isolation=repeatable\ read")
    backend = None if request.param == "sqlite" else request.getfixturevalue("pg_restricted_backend")
    with scoped_context(user_id=71, is_admin=False):
        db = MediaDatabase(db_path=str(tmp_path / "claims.db"), client_id="71", backend=backend)
        try:
            if request.param == "postgres-repeatable-read":
                assert (
                    db.execute_query("SELECT current_setting('transaction_isolation') AS level").fetchone()["level"]
                    == "repeatable read"
                )
            yield db
        finally:
            db.close_connection()


def seed_config(db, config_id: int, *, owner: str = "71", enabled: bool = False) -> None:
    db.execute_query(
        "INSERT INTO claims_monitoring_config "
        "(id, user_id, threshold_ratio, baseline_ratio, slack_webhook_url, webhook_url, "
        "email_recipients, enabled, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            config_id,
            owner,
            0.5,
            0.25,
            None,
            None,
            "legacy-mail",
            enabled,
            "2025-10-01T11:00:00Z",
            "2025-10-03T12:00:00Z",
        ),
        commit=True,
    )


def seed_alert(db, alert_id: int, name: str, *, owner: str = "71") -> None:
    db.execute_query(
        "INSERT INTO claims_monitoring_alerts "
        "(id, user_id, name, alert_type, threshold_ratio, baseline_ratio, channels_json, "
        "email_recipients, enabled, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            alert_id,
            owner,
            name,
            "threshold_breach",
            0.5,
            0.25,
            json.dumps({"slack": False, "webhook": False, "email": True}),
            "legacy-mail",
            False,
            "2025-10-01T11:00:00Z",
            "2025-10-03T12:00:00Z",
        ),
        commit=True,
    )


def test_retries_partial_legacy_copy_and_preserves_both_owners(store):
    for legacy_id in (3, 7, 29):
        seed_config(store, legacy_id)
    seed_config(store, 30, owner="72")
    seed_alert(store, 3, "User-created alert")
    seed_alert(store, 7, "Legacy alert 7")  # First row persisted by the former, non-atomic migrator.
    seed_alert(store, 19, "Other owner's alert", owner="72")
    ordinary = store.get_claims_monitoring_alert(3)
    historic = store.get_claims_monitoring_alert(7)
    original = store.get_claims_monitoring_config(29)

    assert store.migrate_legacy_claims_monitoring_alerts("71") == 2
    assert store.migrate_legacy_claims_monitoring_alerts("71") == 0
    assert store.list_claims_monitoring_configs("71") == []
    alerts = {item["name"]: item for item in store.list_claims_monitoring_alerts("71")}
    assert len(alerts) == 4
    assert alerts["User-created alert"] == ordinary
    assert alerts["Legacy alert 7"] == historic
    assert alerts["Legacy alert 29"]["id"] == 29
    assert alerts["Legacy alert 3"]["id"] not in {3, 7, 19, 29, 30}
    for field in (
        "user_id",
        "threshold_ratio",
        "baseline_ratio",
        "email_recipients",
        "enabled",
        "created_at",
        "updated_at",
    ):
        assert alerts["Legacy alert 29"][field] == original[field]
    assert json.loads(alerts["Legacy alert 29"]["channels_json"]) == {
        "slack": False,
        "webhook": False,
        "email": True,
    }
    assert [row["id"] for row in store.list_claims_monitoring_alerts("72")] == [19]
    assert [row["id"] for row in store.list_claims_monitoring_configs("72")] == [30]
    assert store.migrate_legacy_claims_monitoring_alerts("72") == 1
    assert store.get_claims_monitoring_alert(30)["user_id"] == "72"
    fresh = store.create_claims_monitoring_alert(
        user_id="71",
        name="After migration",
        alert_type="threshold_breach",
        channels_json="{}",
    )
    assert fresh["id"] > max(row["id"] for row in alerts.values())


def test_failed_second_insert_rolls_back_and_can_be_retried(store):
    seed_config(store, 4)
    seed_config(store, 8)
    store.execute_query(
        "CREATE UNIQUE INDEX test_one_alert_per_owner ON claims_monitoring_alerts(user_id)",
        commit=True,
    )
    with pytest.raises((DatabaseError, sqlite3.IntegrityError)):
        store.migrate_legacy_claims_monitoring_alerts("71")

    assert store.list_claims_monitoring_alerts("71") == []
    assert {row["id"] for row in store.list_claims_monitoring_configs("71")} == {4, 8}
    store.execute_query("DROP INDEX test_one_alert_per_owner", commit=True)
    assert store.migrate_legacy_claims_monitoring_alerts("71") == 2
    assert store.migrate_legacy_claims_monitoring_alerts("71") == 0
    assert {row["id"] for row in store.list_claims_monitoring_alerts("71")} == {4, 8}


def test_explicit_legacy_ids_do_not_reuse_a_retired_alert_id(store):
    previous = store.create_claims_monitoring_alert(
        user_id="71",
        name="Retired",
        alert_type="threshold_breach",
        channels_json="{}",
        alert_id=300,
    )
    store.delete_claims_monitoring_alert(previous["id"])
    seed_alert(store, 299, "Existing")
    seed_config(store, 299)
    assert store.migrate_legacy_claims_monitoring_alerts("71") == 1
    assert store.get_claims_monitoring_alert(previous["id"]) == {}
    fresh = store.create_claims_monitoring_alert(
        user_id="71",
        name="New",
        alert_type="threshold_breach",
        channels_json="{}",
    )
    assert fresh["id"] > previous["id"]


def test_two_migrators_consume_each_legacy_row_once(store, monkeypatch):
    seed_config(store, 9)
    seed_config(store, 13)
    seed_alert(store, 9, "Another owner's alert", owner="72")
    barrier = threading.Barrier(2)
    if store.backend_type == BackendType.POSTGRESQL:
        # Both sessions have acquired their snapshots before either can take the table lock.
        execute = MediaDatabase._execute_with_connection
        waiter = threading.local()

        def synchronize_first_lock(db, conn, query, params=None):
            if query.startswith("LOCK TABLE claims_monitoring_alerts") and not getattr(waiter, "waited", False):
                waiter.waited = True
                barrier.wait(timeout=10)
            return execute(db, conn, query, params)

        monkeypatch.setattr(MediaDatabase, "_execute_with_connection", synchronize_first_lock)

    def migrate():
        with scoped_context(user_id=71, is_admin=False):
            local = MediaDatabase(db_path=store.db_path_str, client_id="71", backend=store.backend)
            try:
                barrier.wait(timeout=10)
                return local.migrate_legacy_claims_monitoring_alerts("71")
            finally:
                local.close_connection()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(migrate) for _ in range(2)]
        assert sorted(job.result(timeout=20) for job in results) == [0, 2]
    assert store.get_claims_monitoring_alert(9)["user_id"] == "72"
    assert {row["name"] for row in store.list_claims_monitoring_alerts("71")} == {"Legacy alert 9", "Legacy alert 13"}
    assert store.list_claims_monitoring_configs("71") == []


def test_monitoring_review_and_claim_flags_round_trip(store):
    flag_type = bool if store.backend_type == BackendType.POSTGRESQL else int
    settings = store.upsert_claims_monitoring_settings(user_id="71")
    assert type(settings["enabled"]) is flag_type and settings["enabled"]
    assert not store.upsert_claims_monitoring_settings(user_id="71", enabled=False)["enabled"]
    config = store.create_claims_monitoring_config(user_id="71", enabled=False)
    assert not config["enabled"]
    assert store.update_claims_monitoring_config(config["id"], enabled=True)["enabled"]
    assert store.migrate_legacy_claims_monitoring_alerts("71") == 1
    alert = store.get_claims_monitoring_alert(config["id"])
    assert type(alert["enabled"]) is flag_type and alert["enabled"]
    assert not store.update_claims_monitoring_alert(alert["id"], enabled=False)["enabled"]
    rule = store.create_claim_review_rule(user_id="71", priority=17, predicate_json="{}", active=False)
    assert not rule["active"] and rule["priority"] == 17
    assert store.list_claim_review_rules("71", active_only=True) == []
    assert store.update_claim_review_rule(rule["id"], active=True)["active"]
    assert [row["id"] for row in store.list_claim_review_rules("71", active_only=True)] == [rule["id"]]

    media_id, _, _ = store.add_media_with_keywords(
        title="Flags",
        media_type="article",
        content="claim source",
        owner_user_id=71,
    )
    store.upsert_claims([{"media_id": media_id, "chunk_hash": "claims-test", "claim_text": "A claim"}])
    claim_id = store.get_claims_by_media(media_id)[0]["id"]
    store.update_claim(claim_id, deleted=True)
    assert store.get_claim_with_media(claim_id) is None
    store.update_claim(claim_id, deleted=False)
    assert store.get_claim_with_media(claim_id)["claim_text"] == "A claim"
