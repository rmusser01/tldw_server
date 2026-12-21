"""Watchlists operation admission across independent database handles."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase


@pytest.fixture()
def owner_db(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    return WatchlistsDatabase.for_user(821)


def claim(db, *, actor_id=821, resource_id=9):
    from tldw_Server_API.app.core.DB_Management.watchlist_receipts import claim_operation

    return claim_operation(
        db, actor_id=actor_id, tenant_id="default", key="opaque-secret", action="run", resource_id=resource_id
    )


@pytest.mark.unit
def test_receipt_admits_one_concurrent_request_and_hides_input(owner_db):
    handles = [owner_db, WatchlistsDatabase.for_user(821)]
    barrier = Barrier(2)

    def submit(db):
        barrier.wait(timeout=10)
        return claim(db).state

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(submit, handles)) == ["claimed", "pending"]
    assert claim(owner_db, resource_id=10).state == "conflict"
    rows = owner_db.backend.execute("SELECT * FROM watchlist_operation_receipts").rows
    assert "opaque-secret" not in str(rows)


@pytest.mark.unit
def test_receipt_owner_and_actor_isolation_on_shared_store(owner_db):
    other = WatchlistsDatabase(822, backend=owner_db.backend)
    assert claim(owner_db).state == "claimed"
    assert claim(other).state == "claimed"
    assert claim(owner_db, actor_id=823).state == "claimed"
    assert claim(owner_db).state == "pending"


@pytest.mark.unit
def test_expired_claim_cannot_overwrite_a_new_attempt(owner_db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import watchlist_receipts

    monkeypatch.setattr(watchlist_receipts, "time", lambda: 1)
    old = claim(owner_db)
    monkeypatch.setattr(watchlist_receipts, "time", lambda: 86401)
    new = claim(owner_db)
    assert new.state == "claimed"
    assert not old.complete(run_id=41)
    assert claim(owner_db).state == "pending"
    assert new.complete(
        run_id=42, delivery_results=[{"channel": "email", "status": "sent", "reason": "private@example.com"}]
    )
    replay = claim(owner_db)
    assert replay.state == "replay"
    assert replay.result["run_id"] == 42
    assert replay.result["delivery_results"] == [{"channel": "email", "status": "sent"}]
    assert "private@example.com" not in str(owner_db.backend.execute("SELECT * FROM watchlist_operation_receipts").rows)


@pytest.mark.unit
def test_release_frees_uncompleted_claim_but_preserves_completed_receipt(owner_db):
    first = claim(owner_db)
    assert first.state == "claimed"
    assert first.release() is True
    assert first.release() is False
    second = claim(owner_db)
    assert second.state == "claimed"
    assert second.complete(run_id=55) is True
    assert second.release() is False
    assert claim(owner_db).state == "replay"


@pytest.mark.postgres
def test_postgres_receipts_are_private_even_for_table_owner(pg_restricted_backend):
    first = WatchlistsDatabase(821, backend=pg_restricted_backend)
    second = WatchlistsDatabase(822, backend=pg_restricted_backend)
    assert claim(first).complete(run_id=10)
    assert claim(second).state == "claimed"
    assert claim(first).result["run_id"] == 10
    for owner in [821, 822, None]:
        with scoped_context(user_id=owner):
            rows = pg_restricted_backend.execute("SELECT user_id FROM watchlist_operation_receipts").rows
            assert rows == ([{"user_id": str(owner)}] if owner else [])
