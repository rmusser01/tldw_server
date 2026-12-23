"""UTC token accounting at the admin dashboard and SQLite upgrade boundaries."""
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from tldw_Server_API.app.core.DB_Management import ACP_Sessions_DB as acp
from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

pytestmark = pytest.mark.unit
YESTERDAY = "2026-07-14T23:59:59.999999+00:00"
TODAY = "2026-07-15T00:00:00.000000+00:00"


def set_clock(monkeypatch, timestamp):
    monkeypatch.setattr(acp, "_utcnow_iso", lambda: timestamp)


def report(db, session_id, incoming, outgoing, total):
    db.record_prompt(session_id, [], {"usage": {
        "inputTokens": incoming, "outputTokens": outgoing, "totalTokens": total,
    }})


def populate(db, monkeypatch):
    set_clock(monkeypatch, YESTERDAY)
    db.register_session("yesterday", 17)
    db.update_token_usage("yesterday", 90, 15)
    db.close_session("yesterday")
    db.register_session("spanning", 17)
    report(db, "spanning", 12, 6, 100)
    set_clock(monkeypatch, TODAY)
    db.register_session("today", 17)
    db.update_token_usage("today", 1, 2)
    report(db, "spanning", 3, 5, 17)
    db.fork_session("spanning", "child", 1, user_id=17)


@pytest.mark.asyncio
async def test_admin_realtime_counts_only_utc_day_across_session_lifetimes(tmp_path, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops
    from tldw_Server_API.app.services import admin_acp_sessions_service

    with closing(acp.ACPSessionsDB(str(tmp_path / "acp.db"))) as db:
        populate(db, monkeypatch)
        store = ACPSessionStore(db=db)

        async def get_store():
            return store

        monkeypatch.setattr(admin_acp_sessions_service, "get_acp_session_store", get_store)
        monkeypatch.setattr(admin_ops, "_require_platform_admin", lambda principal: None)
        assert await admin_ops.get_realtime_stats(principal=object()) == {
            "active_sessions": 3, "tokens_today": {"prompt": 4, "completion": 7, "total": 20},
        }


def test_upgrade_attributes_only_provable_usage_and_survives_reopen(tmp_path, monkeypatch):
    path = str(tmp_path / "acp.db")
    with closing(acp.ACPSessionsDB(path)) as db:
        populate(db, monkeypatch)
        # Direct updates on a multi-day v18 session carried no individual timestamps.
        db.update_token_usage("spanning", 4, 8)
        db.record_prompt("spanning", [{"role": "assistant", "usage": {"totalTokens": 100}}],
                         {"role": "assistant", "usage": {"inputTokens": 2, "outputTokens": 1, "totalTokens": 6}})
    with closing(sqlite3.connect(path)) as legacy:
        # v18 writers timestamp before waiting for the SQLite writer lock, so a
        # heartbeat sampled before midnight could commit after the newer prompt.
        legacy.execute("UPDATE sessions SET last_activity_at = ? WHERE session_id = 'spanning'", (YESTERDAY,))
        legacy.execute("DROP TABLE IF EXISTS session_daily_usage")
        legacy.execute("PRAGMA user_version = 18")
        legacy.commit()
    for _ in range(2):
        with closing(acp.ACPSessionsDB(path)) as db:
            assert db.get_realtime_stats() == {
                "active_sessions": 3, "tokens_today": {"prompt": 6, "completion": 8, "total": 26},
            }


def test_dashboard_query_is_indexed_and_skips_history_and_pricing(tmp_path, monkeypatch):
    with closing(acp.ACPSessionsDB(str(tmp_path / "acp.db"))) as db:
        populate(db, monkeypatch)
        statements = []
        conn = db._get_conn()
        conn.set_trace_callback(statements.append)
        db.get_realtime_stats()
        conn.set_trace_callback(None)
        assert len(statements) == 1
        plan = [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + statements[0])]
        assert any("idx_sessions_active" in step for step in plan)
        assert any("session_daily_usage" in step and "SEARCH" in step for step in plan)
        assert all("session_messages" not in step for step in plan)

@pytest.mark.parametrize("writer", ["prompt", "direct"])
def test_counter_and_bucket_fail_together(tmp_path, monkeypatch, writer):
    with closing(acp.ACPSessionsDB(str(tmp_path / "acp.db"))) as db:
        set_clock(monkeypatch, TODAY)
        db.register_session("session", 17)
        conn = db._get_conn()
        conn.execute("""CREATE TRIGGER reject_bucket BEFORE INSERT ON session_daily_usage
                        BEGIN SELECT RAISE(ABORT, 'rejected bucket'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="rejected bucket"):
            if writer == "prompt":
                report(db, "session", 1, 2, 10)
            else:
                db.update_token_usage("session", 1, 2)
        assert db.get_session("session")["total_tokens"] == 0
        assert db.get_messages("session") == []
        assert db.get_realtime_stats()["tokens_today"]["total"] == 0


def test_concurrent_writers_erasure_and_utc_rollover(tmp_path, monkeypatch):
    path = str(tmp_path / "acp.db")
    set_clock(monkeypatch, TODAY)
    with closing(acp.ACPSessionsDB(path)) as db:
        db.register_session("session", 17)

        def write(_):
            with closing(acp.ACPSessionsDB(path)) as worker:
                worker.update_token_usage("session", 2, 1)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(write, range(16)))
        assert db.get_realtime_stats()["tokens_today"] == {"prompt": 32, "completion": 16, "total": 48}
        set_clock(monkeypatch, "2026-07-16T00:00:00+00:00")
        assert db.get_realtime_stats()["tokens_today"]["total"] == 0
        db.update_token_usage("missing", 4, 2)
        db.update_token_usage("session", 3, 6)
        assert db.get_realtime_stats()["tokens_today"]["total"] == 9
        db.delete_session("session")
        assert db.get_realtime_stats()["tokens_today"]["total"] == 0
        assert db._get_conn().execute("SELECT count(*) FROM session_daily_usage").fetchone()[0] == 0
