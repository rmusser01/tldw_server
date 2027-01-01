"""First-session admission and historical review attribution on the native stores."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from queue import Queue
from threading import Event
from time import monotonic, sleep

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import flashcards
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.Flashcards.scheduler_sm2 import parse_iso_datetime, to_iso_z

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def open_db(request, tmp_path):
    config = request.getfixturevalue("pg_database_config") if request.param == "postgres" else None
    handles, backends = [], []

    def open_handle(owner="1"):
        backend = DatabaseBackendFactory.create_backend(config) if config else None
        if backend:
            backends.append(backend)
        db = CharactersRAGDB(tmp_path / "cards.db", client_id=owner, backend=backend)
        handles.append(db)
        return db

    yield open_handle
    for db in handles:
        db.close_all_connections()
    for backend in backends:
        backend.get_pool().close_all()


def _client(db):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(flashcards.router, prefix="/api/v1")
    app.dependency_overrides[flashcards.get_chacha_db_for_user] = lambda: db
    return TestClient(app)


def _review(db, name, deck, rating=4):
    card = db.flashcard_store.add_flashcard({"deck_id": deck, "front": name, "back": "Answer"})
    result = db.flashcard_store.review_flashcard(card, rating, review_mode="due", review_deck_id=None)
    return card, result["review_session_id"]


@pytest.mark.parametrize("scope", ["deck", "global", "different-tags", "completed-first", "expired-first"])
def test_mounted_first_reviews_of_different_cards_return_the_authoritative_session(open_db, monkeypatch, scope):
    left, right = open_db(), open_db()
    deck = left.flashcard_store.add_deck("Admission")
    cards = [
        left.flashcard_store.add_flashcard({"front": name, "back": "A", "deck_id": deck}) for name in ("one", "two")
    ]
    if scope == "different-tags":
        for i, card in enumerate(cards):
            left.flashcard_store.set_flashcard_tags(card, [str(i)])
    first_admitted, second_finished = Event(), Event()
    ready = Queue()
    postgres = left.backend_type == BackendType.POSTGRESQL
    first_review = left.flashcard_store.review_flashcard
    second_review = right.flashcard_store.review_flashcard

    def first(*args, **kwargs):
        with left.transaction() as conn:
            receipt = first_review(*args, **kwargs)
            if scope == "completed-first":
                conn.execute(
                    "UPDATE flashcard_review_sessions SET status='completed' WHERE id=?",
                    (receipt["review_session_id"],),
                )
            elif scope == "expired-first":
                conn.execute(
                    "UPDATE flashcard_review_sessions SET last_activity_at=? WHERE id=?",
                    (to_iso_z(datetime.now(timezone.utc) - timedelta(hours=1)), receipt["review_session_id"]),
                )
            first_admitted.set()
            pid = ready.get(timeout=10)
            if postgres:
                deadline = monotonic() + 10
                while not second_finished.is_set():
                    if conn.execute("SELECT pg_backend_pid() = ANY(pg_blocking_pids(?)) AS waiting", (pid,)).fetchone()[
                        "waiting"
                    ]:
                        break
                    if monotonic() > deadline:
                        pytest.fail("Contending review did not finish or wait on the first transaction")
                    sleep(0.01)
        return receipt

    def second(*args, **kwargs):
        try:
            if postgres:
                with right.transaction() as conn:
                    ready.put(conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"])
                    return second_review(*args, **kwargs)
            ready.put(None)
            return second_review(*args, **kwargs)
        finally:
            second_finished.set()

    monkeypatch.setattr(left.flashcard_store, "review_flashcard", first)
    monkeypatch.setattr(right.flashcard_store, "review_flashcard", second)
    bodies = [{"card_uuid": card, "rating": 4} for card in cards]
    if scope != "deck":
        for position, body in enumerate(bodies):
            body["review_context"] = {"review_mode": "due", "deck_id": None}
            if scope == "different-tags":
                body["review_context"]["tag_filter"] = str(position)

    with _client(left) as first_client, _client(right) as second_client, ThreadPoolExecutor(2) as pool:
        a = pool.submit(first_client.post, "/api/v1/flashcards/review", json=bodies[0])
        assert first_admitted.wait(10)  # nosec B101
        b = pool.submit(second_client.post, "/api/v1/flashcards/review", json=bodies[1])
        responses = [f.result(timeout=20) for f in (a, b)]
        assert [r.status_code for r in responses] == [200, 200]  # nosec B101
        ids = [r.json()["review_session_id"] for r in responses]
        active = first_client.get("/api/v1/flashcards/review-sessions", params={"status": "active"}).json()
    if scope == "different-tags":
        assert len(set(ids)) == 2 and {r["id"] for r in active} == set(ids)  # nosec B101
    elif scope in ("completed-first", "expired-first"):
        assert ids[0] != ids[1] and [r["id"] for r in active] == [ids[1]]  # nosec B101
        assert left.flashcard_store.get_flashcard_review_session(ids[0])["status"] == (
            "completed" if scope == "completed-first" else "abandoned"
        )  # nosec B101
    else:
        assert ids[0] == ids[1] and [(r["id"], r["cards_reviewed"]) for r in active] == [(ids[0], 2)]  # nosec B101
        assert [r["uuid"] for r in left.flashcard_store.get_flashcard_reviewed_cards(ids[0])] == cards  # nosec B101


def _historic_review(db, name, deck, rating=4):
    """Reproduce a first write by the historical client before scope uniqueness existed."""
    store = db.flashcard_store
    card = store.add_flashcard({"deck_id": deck, "front": name, "back": "Answer"})
    now = to_iso_z(datetime.now(timezone.utc))
    with db.transaction() as conn:
        session = conn.execute(
            "INSERT INTO flashcard_review_sessions(scope_key, status, started_at, last_activity_at, client_id) "
            "VALUES ('due:global', 'active', ?, ?, ?) RETURNING id",
            (now, now, db.client_id),
        ).fetchone()["id"]
    store.review_flashcard(card, rating, review_session_id=session, review_mode="due", review_deck_id=None)
    return card, session


def _previous_catalog(open_db, monkeypatch, owner="1"):
    with monkeypatch.context() as previous:
        previous.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 86)
        previous.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", 92)
        db = open_db(owner)
    # This index is the sole additive catalog change at these schema versions.
    with db.transaction() as conn:
        conn.execute("DROP INDEX IF EXISTS uq_flashcard_active_review_scope")
    return db


@pytest.mark.parametrize("expired", [False, True], ids=["current", "expired"])
def test_upgrade_reconciles_split_active_history_and_leaves_terminal_receipts_intact(open_db, monkeypatch, expired):
    db = _previous_catalog(open_db, monkeypatch)
    store = db.flashcard_store
    deck = store.add_deck("History")
    completed_card, completed = _historic_review(db, "Completed", deck)
    store.mark_flashcard_review_session_completed(completed)
    abandoned_card, abandoned = _historic_review(db, "Abandoned", deck)
    with db.transaction() as conn:
        conn.execute("UPDATE flashcard_review_sessions SET status='abandoned' WHERE id=?", (abandoned,))
    first_card, first = _historic_review(db, "First", deck)
    second_card, second = _historic_review(db, "Second", deck, rating=0)
    activity = datetime.now(timezone.utc) - (timedelta(days=3) if expired else timedelta(minutes=2))
    earlier = to_iso_z(activity - timedelta(minutes=1))
    latest = to_iso_z(activity)
    with db.transaction() as conn:
        conn.execute(
            "UPDATE flashcard_review_sessions SET status='active', started_at=?, last_activity_at=?, cards_reviewed=42, correct_count=42 WHERE id=?",
            (earlier, earlier, first),
        )
        conn.execute(
            "UPDATE flashcard_review_sessions SET started_at=?, last_activity_at=?, cards_reviewed=44, correct_count=43 WHERE id=?",
            (latest, latest, second),
        )
    before = {key: store.get_flashcard_review_session(key) for key in (completed, abandoned)}
    history = [store.get_latest_flashcard_review(card) for card in (first_card, second_card)]
    db.close_all_connections()

    upgraded = open_db()
    current = upgraded.flashcard_store
    fetched = current.list_flashcard_review_sessions()
    assert [item["uuid"] for item in current.get_flashcard_reviewed_cards(second)] == [first_card, second_card]  # nosec B101
    for old, card in zip(history, (first_card, second_card)):
        assert current.get_latest_flashcard_review(card) == {**old, "review_session_id": second}  # nosec B101
    receipts = {item["id"]: item for item in fetched}
    assert (receipts[second]["cards_reviewed"], receipts[second]["correct_count"]) == (2, 1)  # nosec B101
    assert to_iso_z(parse_iso_datetime(str(receipts[second]["started_at"]))) == earlier  # nosec B101
    assert to_iso_z(parse_iso_datetime(str(receipts[second]["last_activity_at"]))) == latest  # nosec B101
    assert receipts[second]["status"] == ("abandoned" if expired else "active")  # nosec B101
    assert (receipts[first]["status"], receipts[first]["cards_reviewed"], receipts[first]["correct_count"]) == (
        "abandoned",
        0,
        0,
    )  # nosec B101
    for session, card in ((completed, completed_card), (abandoned, abandoned_card)):
        assert current.get_flashcard_review_session(session) == before[session]  # nosec B101
        assert current.get_latest_flashcard_review(card)["review_session_id"] == session  # nosec B101
    _, next_session = _review(upgraded, "Next", deck)
    assert (next_session != second) == expired  # nosec B101
    reopened = open_db().flashcard_store
    assert reopened.get_flashcard_reviewed_cards(second) == current.get_flashcard_reviewed_cards(second)  # nosec B101


def test_fresh_schema_enforces_scope_in_the_database_and_respects_its_owner_boundary(open_db):
    a, b = open_db("1"), open_db("2")
    args = {"deck_id": None, "review_mode": "due", "tag_filter": None, "scope_key": "due:global"}
    mine = a.flashcard_store.get_or_create_flashcard_review_session(**args)
    theirs = b.flashcard_store.get_or_create_flashcard_review_session(**args)
    assert (mine["id"] != theirs["id"]) == (a.backend_type == BackendType.POSTGRESQL)  # nosec B101
    with pytest.raises((sqlite3.IntegrityError, DatabaseError)):
        with a.transaction() as conn:
            conn.execute(
                "INSERT INTO flashcard_review_sessions(scope_key, status, client_id) VALUES ('due:global','active',?)",
                (a.client_id,),
            )
    assert a.flashcard_store.get_or_create_flashcard_review_session(**args)["id"] == mine["id"]  # nosec B101


def test_upgrade_preserves_every_review_row_and_native_ownership(open_db, monkeypatch):
    left, right = [_previous_catalog(open_db, monkeypatch, owner) for owner in ("one", "two")]
    a = left.flashcard_store.add_deck("Alpha")
    b = right.flashcard_store.add_deck("Beta")
    a_card, a_old = _historic_review(left, "Alpha one", a)
    _, a_new = _historic_review(left, "Alpha two", a)
    b_card, b_old = _historic_review(right, "Beta one", b)
    _, b_new = _historic_review(right, "Beta two", b)
    # A historical review can contain a syntactically valid session ID from a
    # different owner. In SQLite client IDs instead identify the user's devices.
    foreign_card = right.flashcard_store.add_flashcard({"deck_id": b, "front": "Foreign", "back": "A"})
    right.flashcard_store.review_flashcard(foreign_card, 4, review_session_id=b_new, review_mode="due")
    loose_card = left.flashcard_store.add_flashcard({"deck_id": a, "front": "Unattributed", "back": "A"})
    left.flashcard_store.review_flashcard(loose_card, 4, review_session_id=a_new, review_mode="due")
    with left.transaction() as conn:
        conn.execute(
            "UPDATE flashcard_reviews SET review_session_id=? WHERE id=(SELECT MAX(id) FROM flashcard_reviews WHERE card_id=(SELECT id FROM flashcards WHERE uuid=?))",
            (a_old, foreign_card),
        )
        conn.execute(
            "UPDATE flashcard_reviews SET review_session_id=NULL WHERE card_id=(SELECT id FROM flashcards WHERE uuid=?)",
            (loose_card,),
        )
        stamp = to_iso_z(datetime.now(timezone.utc))
        conn.execute("UPDATE flashcard_review_sessions SET started_at=?, last_activity_at=?", (stamp, stamp))
        before = [dict(row) for row in conn.execute("SELECT * FROM flashcard_reviews ORDER BY id").fetchall()]
    migrated = open_db("one")
    pg = migrated.backend_type == BackendType.POSTGRESQL
    with migrated.transaction() as conn:
        after = [dict(row) for row in conn.execute("SELECT * FROM flashcard_reviews ORDER BY id").fetchall()]
    expected_ids = [a_new, a_new, b_new, b_new, a_old, None] if pg else [b_new, b_new, b_new, b_new, b_new, None]
    assert after == [{**row, "review_session_id": new_id} for row, new_id in zip(before, expected_ids, strict=True)]  # nosec B101
    other = open_db("two").flashcard_store
    if pg:
        assert migrated.flashcard_store.get_flashcard_review_session_rollup(a_new)["cards_reviewed"] == 2  # nosec B101
        assert other.get_flashcard_review_session_rollup(b_new)["cards_reviewed"] == 2  # nosec B101
        assert other.get_flashcard_review_session(a_new) is None  # nosec B101
    else:
        assert other.get_flashcard_review_session_rollup(b_new)["cards_reviewed"] == 5  # nosec B101
        assert {item["uuid"] for item in other.get_flashcard_reviewed_cards(b_new)} >= {a_card, b_card}  # nosec B101


@pytest.mark.parametrize("catalog", ["legacy", "current"])
def test_failed_history_migration_rolls_back_and_reopening_retries(open_db, monkeypatch, catalog):
    if catalog == "legacy":
        db = _previous_catalog(open_db, monkeypatch)
    else:
        db = open_db()
        with db.transaction() as conn:
            conn.execute("DROP INDEX uq_flashcard_active_review_scope")
    deck = db.flashcard_store.add_deck("Retry")
    first, old = _historic_review(db, "First", deck)
    _, winner = _historic_review(db, "Second", deck)
    pg = db.backend_type == BackendType.POSTGRESQL
    index_query = (
        "SELECT indexname FROM pg_indexes WHERE schemaname=current_schema() AND indexname=?"
        if pg else "SELECT name FROM sqlite_master WHERE type='index' AND name=?"
    )
    index_name = ("uq_flashcard_active_review_scope",)
    with db.transaction() as conn:
        if pg:
            conn.execute(
                "CREATE FUNCTION refuse_migration() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'cannot retire receipt'; END $$"
            )
            conn.execute(
                "CREATE TRIGGER refuse_retirement BEFORE UPDATE OF status ON flashcard_review_sessions FOR EACH ROW EXECUTE FUNCTION refuse_migration()"
            )
        else:
            conn.execute(
                "CREATE TRIGGER refuse_retirement BEFORE UPDATE OF status ON flashcard_review_sessions BEGIN SELECT RAISE(ABORT,'cannot retire receipt'); END"
            )
    with pytest.raises((CharactersRAGDBError, DatabaseError, sqlite3.Error)):
        open_db()
    with db.transaction() as conn:
        # This additive repair records completion in the index, independently of numbered migrations.
        assert conn.execute(index_query, index_name).fetchone() is None  # nosec B101
        conn.execute(
            "DROP TRIGGER refuse_retirement ON flashcard_review_sessions" if pg else "DROP TRIGGER refuse_retirement"
        )
    assert db.flashcard_store.get_latest_flashcard_review(first)["review_session_id"] == old  # nosec B101
    assert db.flashcard_store.get_flashcard_review_session(old)["status"] == "active"  # nosec B101
    repaired = open_db()
    with repaired.transaction() as conn:
        assert conn.execute(index_query, index_name).fetchone() is not None  # nosec B101
    final = repaired.flashcard_store
    assert final.get_latest_flashcard_review(first)["review_session_id"] == winner  # nosec B101
    assert final.get_flashcard_review_session(winner)["cards_reviewed"] == 2  # nosec B101


def test_current_marker_with_incompatible_named_index_requires_catalog_repair(open_db):
    db = open_db()
    with db.transaction() as conn:
        conn.execute("DROP INDEX uq_flashcard_active_review_scope")
        conn.execute("CREATE INDEX uq_flashcard_active_review_scope ON flashcard_review_sessions(status)")
    with pytest.raises(CharactersRAGDBError, match="Unexpected uq_flashcard_active_review_scope definition"):
        open_db()
    with db.transaction() as conn:
        conn.execute("DROP INDEX uq_flashcard_active_review_scope")
    assert open_db().flashcard_store.list_flashcard_review_sessions() == []  # nosec B101


@pytest.mark.postgres
def test_postgres_read_only_runtime_can_reopen_after_owner_migration(pg_database_config, tmp_path):
    from dataclasses import replace
    from uuid import uuid4

    from psycopg import sql

    role = "flash_read_" + uuid4().hex
    password = uuid4().hex
    admin = DatabaseBackendFactory.create_backend(pg_database_config)
    runtime_config = replace(pg_database_config, pg_user=role, pg_password=password, connection_string=None)
    handles, pools = [], []

    def reopen(config):
        backend = DatabaseBackendFactory.create_backend(config)
        pools.append(backend.get_pool())
        db = CharactersRAGDB(tmp_path / "runtime.db", client_id="1", backend=backend)
        handles.append(db)
        return db

    with admin.transaction() as c:
        c.execute(
            sql.SQL("CREATE ROLE {} LOGIN NOSUPERUSER NOBYPASSRLS PASSWORD {}").format(
                sql.Identifier(role), sql.Literal(password)
            )
        )
    try:
        owner = reopen(pg_database_config)
        deck = owner.flashcard_store.add_deck("Visible")
        _, session = _review(owner, "Read only", deck)
        with admin.transaction() as c:
            c.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(sql.Identifier(role)))
            c.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA public TO {}").format(sql.Identifier(role)))
            c.execute(sql.SQL("REVOKE ALL ON chacha_schema_migration_progress FROM {}").format(sql.Identifier(role)))
        reader = reopen(runtime_config)
        assert reader.flashcard_store.get_flashcard_review_session(session)["cards_reviewed"] == 1  # nosec B101
        with admin.transaction() as c:
            c.execute("DROP INDEX uq_flashcard_active_review_scope")
        with pytest.raises(CharactersRAGDBError, match="as the flashcard_review_sessions owner"):
            reopen(runtime_config)
        repaired = reopen(pg_database_config)
        assert repaired.flashcard_store.get_flashcard_review_session(session)["cards_reviewed"] == 1  # nosec B101
        assert reopen(runtime_config).flashcard_store.get_flashcard_reviewed_cards(session)  # nosec B101
    finally:
        for db in handles:
            db.close_all_connections()
        for pool in pools:
            pool.close_all()
        with admin.transaction() as c:
            c.execute(sql.SQL("DROP OWNED BY {}").format(sql.Identifier(role)))
            c.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(role)))
        admin.get_pool().close_all()


def test_historical_expired_sessions_keep_all_reviews_when_reopened(open_db, monkeypatch):
    db = _previous_catalog(open_db, monkeypatch)
    deck = db.flashcard_store.add_deck("Old reviews")
    history = [_historic_review(db, str(i), deck) for i in range(40)]
    next_card = db.flashcard_store.add_flashcard({"deck_id": deck, "front": "New activity", "back": "A"})
    with db.transaction() as conn:
        conn.execute(
            "UPDATE flashcard_review_sessions SET started_at='2019-01-01T00:00:00Z', last_activity_at='2019-01-01T00:00:00Z'"
        )
    if db.backend_type == BackendType.SQLITE:
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 24)
    db._initialize_schema()
    cards = db.flashcard_store
    current = cards.review_flashcard(next_card, 4, review_mode="due", review_deck_id=None)["review_session_id"]
    winner = history[-1][1]
    assert current != winner and len(cards.list_flashcard_review_sessions(status="abandoned", limit=100)) == 40  # nosec B101
    assert cards.get_flashcard_review_session_rollup(winner)["cards_reviewed"] == 40  # nosec B101
    assert [item["uuid"] for item in cards.get_flashcard_reviewed_cards(winner)] == [card for card, _ in history]  # nosec B101


@pytest.mark.postgres
@pytest.mark.parametrize("reject", [False, True], ids=["success", "rollback-and-retry"])
def test_owner_migration_recovers_all_tenants_and_keeps_forced_policies(pg_restricted_backend, reject):
    backend = pg_restricted_backend
    dbs = []

    def open_owner(owner):
        db = CharactersRAGDB(":memory:", client_id=owner, backend=backend)
        dbs.append(db)
        return db

    def policies():
        with backend.transaction() as conn:
            rows = conn.execute(
                "SELECT relname, relrowsecurity, relforcerowsecurity FROM pg_class "
                "WHERE relname IN ('flashcards','flashcard_reviews','flashcard_review_sessions') "
                "AND relnamespace = current_schema()::regnamespace"
            ).fetchall()
            return {r["relname"]: (r["relrowsecurity"], r["relforcerowsecurity"]) for r in rows}

    try:
        left, right = open_owner("8001"), open_owner("8002")
        with backend.transaction() as conn:
            conn.execute("DROP INDEX IF EXISTS uq_flashcard_active_review_scope")
        owners = []
        for db in (left, right):
            deck = db.flashcard_store.add_deck("Private")
            cards = [_historic_review(db, name, deck) for name in ("First", "Second")]
            owners.append(cards)
        expected_flags = dict.fromkeys(("flashcards", "flashcard_reviews", "flashcard_review_sessions"), (True, True))
        assert policies() == expected_flags  # nosec B101
        if reject:
            with backend.transaction() as conn:
                conn.execute(
                    "CREATE FUNCTION fail_forced_repair() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'pause repair'; END $$"
                )
                conn.execute(
                    "CREATE TRIGGER refuse_merge BEFORE UPDATE OF status ON flashcard_review_sessions FOR EACH ROW EXECUTE FUNCTION fail_forced_repair()"
                )
            with pytest.raises(CharactersRAGDBError):
                open_owner("8001")
            assert policies() == expected_flags  # nosec B101
            for db, history in zip((left, right), owners):
                card, first_id = history[0]
                assert db.flashcard_store.get_latest_flashcard_review(card)["review_session_id"] == first_id  # nosec B101
            with backend.transaction() as conn:
                conn.execute("DROP TRIGGER refuse_merge ON flashcard_review_sessions")
        open_owner("8001")
        assert policies() == expected_flags  # nosec B101
        for db, history in zip((left, right), owners):
            first_id, winner = (row[1] for row in history)
            assert [r["uuid"] for r in db.flashcard_store.get_flashcard_reviewed_cards(winner)] == [
                r[0] for r in history
            ]  # nosec B101
            assert db.flashcard_store.get_flashcard_review_session(first_id)["status"] == "abandoned"  # nosec B101
        assert left.flashcard_store.get_flashcard_review_session(owners[1][-1][1]) is None  # nosec B101
    finally:
        for db in dbs:
            db.close_all_connections()
