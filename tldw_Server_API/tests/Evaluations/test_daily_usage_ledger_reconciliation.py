"""Evaluation admission, settlement and recovery against two real SQLite stores."""

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import LedgerEntry, ResourceDailyLedger
from tldw_Server_API.app.core.Evaluations import user_rate_limiter as limits

pytestmark = pytest.mark.integration


@pytest.fixture
async def accounting(tmp_path, monkeypatch):
    monkeypatch.setenv("RG_ENABLED", "0")
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "0")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'shared.db'}")

    reset_settings()
    await reset_db_pool()
    ledger = ResourceDailyLedger(await get_db_pool())
    await ledger.initialize()
    monkeypatch.setattr(limits, "_evals_daily_ledger", ledger)
    yield tmp_path, limits.UserRateLimiter(str(tmp_path / "evaluations.db")), ledger
    await reset_db_pool()
    reset_settings()


async def totals(ledger, day=None):
    return (
        await ledger.total_for_day("user", "17", "evaluations", day),
        await ledger.total_for_day("user", "17", "tokens", day),
    )


async def test_historical_usage_and_unrelated_producers_survive_admission_and_actuals(accounting):
    path, limiter, ledger = accounting
    now = datetime.now(timezone.utc)
    day = now.date().isoformat()
    with sqlite3.connect(path / "evaluations.db") as db:
        db.execute("INSERT INTO daily_usage VALUES (?, ?, ?, ?, 0)", ("17", day, 4, 300))
    # This older evaluation had already been mirrored. Other token producers also share this category.
    for category, units, op in [
        ("evaluations", 4, f"evals-legacy:17:{day}"),
        ("tokens", 200, "evals:17:evals:geval:1000:123:tokens"),
        ("tokens", 40, "chat:17:op"),
    ]:
        await ledger.add(LedgerEntry("user", "17", category, units, op, now))
    allowed, _ = await limiter.check_rate_limit("17", "evals:geval", tokens_requested=500)
    assert allowed and await totals(ledger) == (5, 840)  # nosec B101
    await limiter.record_actual_usage("17", "evals:geval", 120, reserved_tokens=500)
    assert await totals(ledger) == (5, 460)  # nosec B101


async def test_concurrent_first_use_batch_and_out_of_order_receipts(accounting):
    path, left, ledger = accounting
    right = limits.UserRateLimiter(str(path / "evaluations.db"))
    first, second = await asyncio.gather(
        left.check_rate_limit("17", "evals:geval", tokens_requested=300, evaluations_requested=4),
        right.check_rate_limit("17", "evals:geval", tokens_requested=300),
    )
    assert all(result[0] for result in (first, second))  # nosec B101
    assert await totals(ledger) == (5, 600)  # nosec B101
    for receiver, actual, receipt in [(right, 0, second), (left, 420, first), (left, 420, first)]:
        await receiver.record_actual_usage(
            "17", "evals:geval", actual, reserved_tokens=300, reservation_id=receipt[1]["reservation_id"]
        )
    assert await totals(ledger) == (5, 420)  # nosec B101


async def test_failed_second_category_recovers_after_restart_and_utc_rollover(accounting, monkeypatch):
    path, limiter, ledger = accounting
    old = datetime.now(timezone.utc).replace(hour=23, minute=59)

    class Clock(datetime):
        current = old

        @classmethod
        def now(cls, tz=None):
            return cls.current

    monkeypatch.setattr(limits, "datetime", Clock)
    with sqlite3.connect(path / "shared.db") as db:
        db.execute("""CREATE TRIGGER fail_tokens BEFORE INSERT ON resource_daily_ledger
                      WHEN NEW.category='tokens' BEGIN SELECT RAISE(ABORT, 'fixture interruption'); END""")
    allowed, receipt = await limiter.check_rate_limit("17", "evals:geval", tokens_requested=300)
    assert allowed and await totals(ledger, old.date().isoformat()) == (0, 0)  # nosec B101
    with sqlite3.connect(path / "shared.db") as db:
        db.execute("DROP TRIGGER fail_tokens")
    Clock.current = old + timedelta(minutes=2)
    new_day = Clock.current.date().isoformat()
    restarted = limits.UserRateLimiter(str(path / "evaluations.db"))
    await restarted.check_rate_limit("17", "evals:geval", tokens_requested=20)
    assert await totals(ledger, old.date().isoformat()) == (1, 300)  # nosec B101
    await restarted.record_actual_usage(
        "17", "evals:geval", 120, reserved_tokens=300, reservation_id=receipt["reservation_id"]
    )
    assert await totals(ledger, old.date().isoformat()) == (1, 120)  # nosec B101
    assert await totals(ledger, new_day) == (1, 20)  # nosec B101


async def test_delayed_first_writer_cannot_overwrite_newer_usage(accounting, monkeypatch):
    path, first, ledger = accounting
    second = limits.UserRateLimiter(str(path / "evaluations.db"))
    original_publish = ledger.publish_evaluation_totals
    first_read = asyncio.Event()
    resume = asyncio.Event()

    async def pause_first(owner, day, revision, evaluations, tokens):
        if evaluations == 1:
            first_read.set()
            await asyncio.wait_for(resume.wait(), timeout=5)
        return await original_publish(owner, day, revision, evaluations, tokens)

    monkeypatch.setattr(ledger, "publish_evaluation_totals", pause_first)
    slow = asyncio.create_task(first.check_rate_limit("17", "evals:geval", tokens_requested=80))
    try:
        await asyncio.wait_for(first_read.wait(), timeout=5)
        await second.check_rate_limit("17", "evals:geval", tokens_requested=20)
    finally:
        resume.set()
        await slow
    assert await totals(ledger) == (2, 100)  # nosec B101


async def test_first_admission_and_zero_actuals_for_a_receipt(accounting):
    _, limiter, ledger = accounting
    allowed, meta = await limiter.check_rate_limit("17", "evals:geval", tokens_requested=500)
    assert allowed and await totals(ledger) == (1, 500)  # nosec B101
    for owner, endpoint in [("18", "evals:geval"), ("17", "evals:rag")]:
        await limiter.record_actual_usage(owner, endpoint, 600, reservation_id=meta["reservation_id"])
    assert await totals(ledger) == (1, 500)  # nosec B101
    await limiter.record_actual_usage("17", "evals:geval", 0, reservation_id=meta["reservation_id"])
    assert await totals(ledger) == (1, 0)  # nosec B101


async def test_legacy_tracking_rows_upgrade_once_under_concurrent_open(accounting):
    path, _, ledger = accounting
    old_path = path / "old.db"
    day = datetime.now(timezone.utc).date().isoformat()
    with sqlite3.connect(old_path) as db:
        db.execute("""CREATE TABLE rate_limit_tracking (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, endpoint TEXT NOT NULL,
            timestamp TEXT NOT NULL, tokens_used INTEGER DEFAULT 0, cost REAL DEFAULT 0.0)""")
        db.execute("INSERT INTO rate_limit_tracking VALUES (1, '17', 'evals:geval', ?, 30, 0)", (day,))
        db.execute("""CREATE TABLE daily_usage (user_id TEXT, date TEXT, total_evaluations INTEGER,
            total_tokens INTEGER, total_cost REAL DEFAULT 0, PRIMARY KEY (user_id, date))""")
        db.execute("INSERT INTO daily_usage VALUES ('17', ?, 1, 30, 0)", (day,))
    first, second = await asyncio.gather(
        asyncio.to_thread(limits.UserRateLimiter, str(old_path)),
        asyncio.to_thread(limits.UserRateLimiter, str(old_path)),
    )
    _, receipt = await first.check_rate_limit("17", "evals:geval", tokens_requested=12)
    await second.record_actual_usage("17", "evals:geval", 0, reservation_id=receipt["reservation_id"])
    assert await totals(ledger) == (2, 30)  # nosec B101
    with sqlite3.connect(old_path) as db:
        assert db.execute("SELECT settled_actual_tokens FROM rate_limit_tracking ORDER BY id").fetchall() == [  # nosec B101
            (None,), (0,), (None,),
        ]
        assert db.execute("SELECT COUNT(*) FROM evaluation_ledger_pending").fetchone() == (0,)  # nosec B101


async def test_denied_first_admission_drains_retained_days_in_bounded_pages(accounting, monkeypatch):
    path, limiter, ledger = accounting
    today = datetime.now(timezone.utc).date()
    days = [(today - timedelta(days=i)).isoformat() for i in range(19)]
    with sqlite3.connect(path / "evaluations.db") as db:
        db.executemany(
            "INSERT INTO daily_usage VALUES ('17', ?, 2, ?, 0)",
            [(day, 10 + i) for i, day in enumerate(days)],
        )

    async def cap(_uid, key):
        return 2 if key == "limits.evaluations_per_day" else None

    monkeypatch.setattr(limits, "user_quota", cap)
    attempted = []
    publish = ledger.publish_evaluation_totals

    async def observe(*args):
        attempted.append(args[1])
        return await publish(*args)

    monkeypatch.setattr(ledger, "publish_evaluation_totals", observe)
    for n in range(3):
        restarted = limits.UserRateLimiter(str(path / "evaluations.db"))
        ok, _meta = await restarted.check_rate_limit("17", "evals:geval", tokens_requested=5)
        assert not ok and attempted == days[:8 * (n + 1)]  # nosec B101
    for i, day in enumerate(days):
        assert await totals(ledger, day) == (2, 10 + i)  # nosec B101
    await limiter.check_rate_limit("17", "evals:geval", tokens_requested=5)
    assert attempted == days  # nosec B101


async def test_mounted_pdf_evaluation_settles_the_actual_provider_tokens(accounting, monkeypatch):
    import httpx
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_unified as route
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
    from tldw_Server_API.app.core.Evaluations import unified_evaluation_service

    _, limiter, ledger = accounting

    class OfflineOCR:
        async def evaluate_ocr(self, **kwargs):
            return {"evaluation_id": "ocr_fixture", "evaluation_time": 0.01, "results": {"metrics": {}}, "usage": {"total_tokens": 42}}

    app = FastAPI()
    app.include_router(route.router, prefix="/api/v1")
    app.dependency_overrides[route.verify_api_key] = lambda: "fixture"
    app.dependency_overrides[route.get_eval_request_user] = lambda: User(id=17, username="fixture")
    app.dependency_overrides[route.check_evaluation_rate_limit] = lambda: None
    monkeypatch.setattr(limits, "get_user_rate_limiter_for_user", lambda owner: limiter)
    monkeypatch.setattr(unified_evaluation_service, "get_unified_evaluation_service_for_user", lambda owner: OfflineOCR())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        response = await client.post("/api/v1/evaluations/ocr-pdf", files={"files": ("test.pdf", b"%PDF-1.4\n%%EOF")})
    assert response.status_code == 200, response.text  # nosec B101
    assert await totals(ledger) == (1, 42)  # nosec B101


@pytest.mark.parametrize("publish_before_legacy_shadow", [False, True])
async def test_draining_worker_settlement_recovers_after_rollover(accounting, monkeypatch, publish_before_legacy_shadow):
    """Use the old worker's source and mirror write formats across the upgrade."""
    path, limiter, ledger = accounting
    now = datetime.now(timezone.utc)
    day = now.date().isoformat()
    await limiter.check_rate_limit("17", "evals:geval", tokens_requested=50)
    await limiter.check_rate_limit("17", "evals:geval", tokens_requested=20)
    # A draining worker replaces its 50-token estimate with 10 in one source transaction.
    with sqlite3.connect(path / "evaluations.db") as db:
        db.execute("INSERT INTO rate_limit_tracking (user_id, endpoint, timestamp, tokens_used) VALUES (?, ?, ?, ?)",
                   ("17", "evals:geval", now.isoformat(), -40))
        db.execute("UPDATE daily_usage SET total_tokens = total_tokens - 40 WHERE user_id = ? AND date = ?",
                   ("17", day))
    if publish_before_legacy_shadow:
        await limiter.check_rate_limit("17", "evals:geval", tokens_requested=5)
    for category, units in [("evaluations", 1), ("tokens", 10)]:
        inserted = await ledger.add(LedgerEntry("user", "17", category, units, f"evals:17:evals:geval:123:{category}", now))
        assert not inserted  # nosec B101
    if publish_before_legacy_shadow:
        assert await totals(ledger, day) == (3, 35)  # nosec B101

    class FollowingDay(datetime):
        @classmethod
        def now(cls, tz=None):
            return now + timedelta(days=1)

    monkeypatch.setattr(limits, "datetime", FollowingDay)
    await reset_db_pool()
    ledger = ResourceDailyLedger(await get_db_pool())
    await ledger.initialize()
    monkeypatch.setattr(limits, "_evals_daily_ledger", ledger)
    restarted = limits.UserRateLimiter(str(path / "evaluations.db"))
    await restarted.check_rate_limit("17", "evals:geval", tokens_requested=5)
    expected = (3, 35) if publish_before_legacy_shadow else (2, 30)
    assert await totals(ledger, day) == expected  # nosec B101
