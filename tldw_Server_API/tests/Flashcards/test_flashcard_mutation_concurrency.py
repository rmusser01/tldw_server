"""Exercise card writes through independent native connections and both schedulers."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from queue import Queue
from threading import Event
from time import monotonic, sleep

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import flashcards as endpoint
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha import flashcard_store
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def databases(request, tmp_path):
    config = request.getfixturevalue("pg_database_config") if request.param == "postgres" else None
    backends = [DatabaseBackendFactory.create_backend(config) if config else None for _ in range(2)]
    dbs = [CharactersRAGDB(tmp_path / "cards.db", client_id="1", backend=backend) for backend in backends]
    try:
        yield dbs
    finally:
        for db, backend in zip(dbs, backends):
            db.close_all_connections()
            if backend is not None:
                backend.get_pool().close_all()


def _client(db):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(endpoint.router, prefix="/api/v1")
    app.dependency_overrides[endpoint.get_chacha_db_for_user] = lambda: db
    return TestClient(app)


def _wait_for_contender(conn, pid, future):
    """Observe the real server lock, or a completed contender on an unprotected path."""
    deadline = monotonic() + 8
    while not future.done():
        row = conn.execute("SELECT pg_backend_pid() = ANY(pg_blocking_pids(?)) AS blocked", (pid,)).fetchone()
        if row["blocked"]:
            return
        if monotonic() >= deadline:
            pytest.fail("The second connection neither finished nor waited for the first connection")
        sleep(0.01)


def _compete(dbs, first, second, before_commit=None, *, first_edits_tags=False):
    """Start a second operation before releasing the first operation's transaction.

    Tag edits need a keyword publication, which refuses the savepoints other card operations open.
    """
    left, right = dbs
    postgres = left.backend_type == BackendType.POSTGRESQL
    ready = Queue()

    def contender():
        if not postgres:
            ready.put(None)
            return second(right.flashcard_store)
        ready.put(right.execute_query("SELECT pg_backend_pid() AS pid", read_only=True).fetchone()["pid"])
        return second(right.flashcard_store)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with left._keyword_publication() if first_edits_tags else left.transaction() as conn:
            first(left.flashcard_store)
            future = pool.submit(contender)
            pid = ready.get(timeout=8)
            if postgres:
                _wait_for_contender(conn, pid, future)
            if before_commit:
                before_commit()
        return future.result(timeout=8)


def _clock(monkeypatch, start, finish, advanced):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return finish if advanced.is_set() else start

    monkeypatch.setattr(flashcard_store, "datetime", Clock)
    return Clock


def _session(store, deck_id):
    return store.get_or_create_flashcard_review_session(
        deck_id=deck_id,
        review_mode="due",
        tag_filter=None,
        scope_key=f"due:deck:{deck_id}",
    )["id"]


@pytest.mark.parametrize("competitor", ["edit", "delete", "reset"])
def test_expected_version_rejects_a_competing_writer_before_changing_tags_or_schedule(databases, competitor):
    store = databases[0].flashcard_store
    card = store.add_flashcard({"front": "Original", "back": "Answer", "repetitions": 3, "interval_days": 8})
    before = store.get_flashcard(card)

    def winner(cards):
        return cards.update_flashcard(card, {"front": "Winner"}, expected_version=before["version"], tags=["winner"])

    def stale(cards):
        if competitor == "delete":
            return cards.soft_delete_flashcard(card, before["version"])
        if competitor == "reset":
            return cards.reset_flashcard_scheduling(card, before["version"])
        return cards.update_flashcard(card, {"front": "Stale"}, expected_version=before["version"], tags=["stale"])

    with pytest.raises(ConflictError, match="Version mismatch"):
        _compete(databases, winner, stale, first_edits_tags=True)
    after = store.get_flashcard(card)
    assert (after["front"], after["version"]) == ("Winner", before["version"] + 1)  # nosec B101 - pytest assertion
    assert (after["repetitions"], after["interval_days"]) == (before["repetitions"], before["interval_days"])  # nosec B101 - pytest assertion
    assert [row["keyword"] for row in store.get_keywords_for_flashcard(card)] == ["winner"]  # nosec B101 - pytest assertion


@pytest.mark.parametrize("scheduler", ["sm2_plus", "fsrs"])
@pytest.mark.parametrize("implicit_session", [False, True])
def test_both_accepted_reviews_advance_the_same_card_in_serial_order(
    databases, scheduler, implicit_session, monkeypatch
):
    db = databases[0]
    store = db.flashcard_store
    deck = store.add_deck("Review queue", scheduler_type=scheduler)
    at = datetime.now(timezone.utc).replace(microsecond=0)
    _clock(monkeypatch, at, at, Event())
    card, control = [
        store.add_flashcard({"deck_id": deck, "front": title, "back": "A", "due_at": flashcard_store.to_iso_z(at)})
        for title in ("Q", "Control")
    ]
    session = _session(store, deck)
    kwargs = {} if implicit_session else {"review_session_id": session}
    store.review_flashcard(control, 4, **kwargs)
    expected = store.review_flashcard(control, 4, **kwargs)

    def review(cards):
        return cards.review_flashcard(card, 4, **kwargs)

    final = _compete(databases, review, review)
    assert {k: v for k, v in final.items() if k != "uuid"} == {  # nosec B101
        k: v for k, v in expected.items() if k != "uuid"
    }
    with db.transaction() as conn:

        def history(card_uuid):
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT reviewed_at, scheduled_interval_days, new_ef, new_repetitions, was_lapse, "
                    "previous_queue_state, next_queue_state, previous_due_at, next_due_at "
                    "FROM flashcard_reviews WHERE card_id = (SELECT id FROM flashcards WHERE uuid = ?) ORDER BY id",
                    (card_uuid,),
                ).fetchall()
            ]

        concurrent_history = history(card)
        assert len(concurrent_history) == 2 and concurrent_history == history(control)  # nosec B101
    assert concurrent_history[0]["next_due_at"] == concurrent_history[1]["previous_due_at"]  # nosec B101
    assert store.get_flashcard_review_session(session)["cards_reviewed"] == 4  # nosec B101 - pytest assertion


def test_session_completion_cannot_publish_counters_that_a_validated_review_will_change(databases, monkeypatch):
    left, right = databases
    deck = left.flashcard_store.add_deck("Closing")
    session = _session(left.flashcard_store, deck)
    card = left.flashcard_store.add_flashcard({"deck_id": deck, "front": "Q", "back": "A"})
    computing, release = Event(), Event()
    simulate = flashcard_store._simulate_scheduler_review_transition

    def pause(*args, **kwargs):
        computing.set()
        if not release.wait(timeout=10):
            pytest.fail("Review did not resume")
        return simulate(*args, **kwargs)

    monkeypatch.setattr(flashcard_store, "_simulate_scheduler_review_transition", pause)
    pg = left.backend_type == BackendType.POSTGRESQL
    ready = Queue()

    def complete():
        if not pg:
            ready.put(None)
        with right.transaction() as conn:
            if pg:
                ready.put(conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"])
            return right.flashcard_store.mark_flashcard_review_session_completed(session)

    with ThreadPoolExecutor(max_workers=2) as pool:
        review = pool.submit(left.flashcard_store.review_flashcard, card, 4, review_session_id=session)
        try:
            assert computing.wait(timeout=8)  # nosec B101 - pytest assertion
            completion = pool.submit(complete)
            pid = ready.get(timeout=8)
            if pg:
                # Observe the contender from an independent connection; the blocked review owns its own checkout.
                with left.transaction() as observer:
                    deadline = monotonic() + 8
                    while not completion.done():
                        if observer.execute("SELECT cardinality(pg_blocking_pids(?)) AS n", (pid,)).fetchone()["n"]:
                            break
                        if monotonic() >= deadline:
                            pytest.fail("Completion neither waited nor returned")
                        sleep(0.01)
        finally:
            release.set()
        review.result(timeout=8)
        closed = completion.result(timeout=8)
    assert closed["status"] == "completed"  # nosec B101 - pytest assertion
    assert closed["cards_reviewed"] == 1  # nosec B101 - pytest assertion
    assert left.flashcard_store.get_flashcard_review_session(session) == closed  # nosec B101 - pytest assertion
    with pytest.raises(ConflictError, match="not active"):
        left.flashcard_store.review_flashcard(card, 4, review_session_id=session)


def test_session_completion_respects_its_callers_transaction(databases):
    db = databases[0]
    session = _session(db.flashcard_store, db.flashcard_store.add_deck("Rollback"))
    with pytest.raises(ValueError, match="undo"), db.transaction():
        db.flashcard_store.mark_flashcard_review_session_completed(session)
        raise ValueError("undo")
    assert db.flashcard_store.get_flashcard_review_session(session)["status"] == "active"  # nosec B101 - pytest assertion


def test_stale_http_mutations_and_optional_versions_keep_their_contract(databases):
    db = databases[0]
    store = db.flashcard_store
    card = store.add_flashcard({"front": "Q", "back": "A"})
    version = store.get_flashcard(card)["version"]
    assert store.update_flashcard(card, {"front": "New"}, tags=["durable"])  # nosec B101 - pytest assertion
    url = f"/api/v1/flashcards/{card}"
    with _client(db) as client:
        assert client.delete(url).status_code == 422  # nosec B101
        assert client.delete(url, params={"expected_version": version}).status_code == 409  # nosec B101 - pytest assertion
        assert client.post(url + "/reset-scheduling", json={"expected_version": version}).status_code == 409  # nosec B101 - pytest assertion
    assert store.reset_flashcard_scheduling(card)  # nosec B101 - pytest assertion
    latest = store.get_flashcard(card)["version"]
    assert store.soft_delete_flashcard(card, latest)  # nosec B101 - pytest assertion
    assert store.soft_delete_flashcard(card, latest)  # nosec B101 - pytest assertion


def test_review_rechecks_expiration_after_waiting_for_the_session(databases, monkeypatch):
    from tldw_Server_API.app.core.Flashcards.scheduler_sm2 import to_iso_z

    left, _ = databases
    cards = left.flashcard_store
    deck = cards.add_deck("Expiring")
    card = cards.add_flashcard({"deck_id": deck, "front": "Q", "back": "A"})
    session = _session(cards, deck)
    start = datetime.now(timezone.utc).replace(microsecond=0)
    advanced = Event()

    def hold_status(_store):
        with left.transaction() as conn:
            conn.execute(
                "UPDATE flashcard_review_sessions SET last_activity_at = ? WHERE id = ?", (to_iso_z(start), session)
            )

    _clock(monkeypatch, start, start + timedelta(minutes=31), advanced)
    with pytest.raises(ConflictError, match="not active"):
        _compete(
            databases,
            hold_status,
            lambda store: store.review_flashcard(card, 4, review_session_id=session),
            advanced.set,
        )
    assert cards.get_flashcard(card)["repetitions"] == 0  # nosec B101
    assert cards.get_flashcard_review_session(session)["cards_reviewed"] == 0  # nosec B101


@pytest.mark.parametrize("operation", ["edit", "reset", "delete", "review", "complete"])
def test_transition_persists_time_after_acquiring_the_native_write_lock(databases, monkeypatch, operation):
    from tldw_Server_API.app.core.Flashcards.scheduler_sm2 import parse_iso_datetime, to_iso_z

    left, right = databases
    cards = left.flashcard_store
    deck = cards.add_deck("Clock")
    card = cards.add_flashcard({"deck_id": deck, "front": "Q", "back": "A"})
    session = _session(cards, deck)
    start = datetime.now(timezone.utc).replace(microsecond=0)
    finish = start + timedelta(minutes=1)
    advanced = Event()

    clock = _clock(monkeypatch, start, finish, advanced)
    monkeypatch.setattr(right.ctx, "utc_now_iso", lambda: to_iso_z(clock.now()))

    def lock(_):
        with left.transaction() as conn:
            if operation == "complete":
                conn.execute(
                    "UPDATE flashcard_review_sessions SET cards_reviewed = cards_reviewed WHERE id = ?", (session,)
                )
            else:
                conn.execute("UPDATE flashcards SET repetitions = repetitions WHERE uuid = ?", (card,))

    def mutate(store):
        if operation == "review":
            return store.review_flashcard(card, 4, review_session_id=session)
        if operation == "complete":
            return store.mark_flashcard_review_session_completed(session)
        if operation == "reset":
            return store.reset_flashcard_scheduling(card)
        if operation == "delete":
            return store.soft_delete_flashcard(card, 1)
        return store.update_flashcard(card, {"front": "Updated"})

    _compete(databases, lock, mutate, advanced.set)
    with left.transaction() as conn:
        if operation == "complete":
            row = conn.execute(
                "SELECT completed_at AS stamp FROM flashcard_review_sessions WHERE id = ?", (session,)
            ).fetchone()
        else:
            row = conn.execute("SELECT last_modified AS stamp FROM flashcards WHERE uuid = ?", (card,)).fetchone()
    assert parse_iso_datetime(row["stamp"]) == finish  # nosec B101


def test_implicit_session_reuse_never_refreshes_a_concurrently_completed_session(databases):
    left, _ = databases
    cards = left.flashcard_store
    deck = cards.add_deck("Finishing")
    card = cards.add_flashcard({"deck_id": deck, "front": "Q", "back": "A"})
    closed = _session(cards, deck)
    completed = left.ctx.utc_now_iso()

    def finish_first(_):
        with left.transaction() as conn:
            conn.execute(
                "UPDATE flashcard_review_sessions SET status='completed', completed_at=?, last_activity_at=? WHERE id=?",
                (completed, completed, closed),
            )

    result = _compete(databases, finish_first, lambda store: store.review_flashcard(card, 4))
    assert result["review_session_id"] != closed  # nosec B101
    frozen = cards.get_flashcard_review_session(closed)
    assert frozen["last_activity_at"] == frozen["completed_at"] and frozen["cards_reviewed"] == 0  # nosec B101
    assert cards.get_flashcard_review_session(result["review_session_id"])["cards_reviewed"] == 1  # nosec B101


def test_mounted_bulk_and_implicit_review_share_committed_card_state(databases):
    db = databases[0]
    store = db.flashcard_store
    card = store.add_flashcard({"front": "Q", "back": "A"})
    with _client(db) as client:
        bulk = client.patch(
            "/api/v1/flashcards/bulk",
            json=[
                {"uuid": card, "front": "Correct", "tags": ["kept"], "expected_version": 1},
                {"uuid": card, "front": "Stale", "tags": ["discarded"], "expected_version": 1},
            ],
        )
        assert bulk.status_code == 200, bulk.text  # nosec B101
        assert [r["status"] for r in bulk.json()["results"]] == ["updated", "conflict"]  # nosec B101
        review = client.post("/api/v1/flashcards/review", json={"card_uuid": card, "rating": 4})
        assert review.status_code == 200, review.text  # nosec B101
    assert store.get_flashcard(card)["front"] == "Correct"  # nosec B101
    assert [kw["keyword"] for kw in store.get_keywords_for_flashcard(card)] == ["kept"]  # nosec B101
    assert store.get_flashcard_review_session(review.json()["review_session_id"])["cards_reviewed"] == 1  # nosec B101


def test_completed_session_timestamp_is_durable_and_repeated_finish_is_idempotent(databases, monkeypatch):
    left, other = databases
    session = _session(left.flashcard_store, left.flashcard_store.add_deck("Final"))
    first = left.flashcard_store.mark_flashcard_review_session_completed(session)
    assert other.flashcard_store.get_flashcard_review_session(session) == first  # nosec B101
    monkeypatch.setattr(other.ctx, "utc_now_iso", lambda: "2038-01-01T00:00:00.000Z")
    assert other.flashcard_store.mark_flashcard_review_session_completed(session) == first  # nosec B101


def test_implicit_review_starts_a_fresh_session_if_the_previous_one_expires_while_waiting(databases, monkeypatch):
    from tldw_Server_API.app.core.Flashcards.scheduler_sm2 import to_iso_z

    left, _ = databases
    cards = left.flashcard_store
    deck = cards.add_deck("Expired scope")
    card = cards.add_flashcard({"deck_id": deck, "front": "Q", "back": "A"})
    previous = _session(cards, deck)
    start = datetime.now(timezone.utc).replace(microsecond=0)
    advanced = Event()

    def hold_activity(_):
        with left.transaction() as conn:
            conn.execute(
                "UPDATE flashcard_review_sessions SET last_activity_at = ? WHERE id = ?", (to_iso_z(start), previous)
            )

    _clock(monkeypatch, start, start + timedelta(minutes=31), advanced)
    result = _compete(databases, hold_activity, lambda store: store.review_flashcard(card, 4), advanced.set)
    assert result["review_session_id"] != previous  # nosec B101
    expired = cards.get_flashcard_review_session(previous)
    assert expired["status"] == "abandoned" and expired["cards_reviewed"] == 0  # nosec B101


@pytest.mark.parametrize("operation", ["edit", "review"])
def test_failed_compound_write_rolls_back_only_itself_inside_a_callers_transaction(databases, operation):
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, InputError

    db, observer = databases
    store = db.flashcard_store
    deck = store.add_deck("Atomic")
    card = store.add_flashcard({"deck_id": deck, "front": "Original", "back": "A"})
    store.set_flashcard_tags(card, ["original"])
    before = store.get_flashcard(card)
    session = _session(store, deck)
    # Each trigger rejects a real database statement after another mutation
    # in this store operation has already succeeded.
    with db.transaction() as conn:
        if db.backend_type == BackendType.POSTGRESQL:
            conn.execute(
                "CREATE FUNCTION deny_ss_write() RETURNS trigger LANGUAGE plpgsql AS $$ "
                "BEGIN RAISE EXCEPTION 'unavailable'; END $$"
            )
            if operation == "review":
                conn.execute(
                    "CREATE TRIGGER denied BEFORE INSERT ON flashcard_reviews FOR EACH ROW EXECUTE FUNCTION deny_ss_write()"
                )
            else:
                conn.execute(
                    "CREATE TRIGGER denied BEFORE INSERT ON flashcard_keywords FOR EACH ROW EXECUTE FUNCTION deny_ss_write()"
                )
        elif operation == "review":
            conn.execute(
                "CREATE TRIGGER denied BEFORE INSERT ON flashcard_reviews BEGIN SELECT RAISE(ABORT,'unavailable'); END"
            )
        else:
            conn.execute(
                "CREATE TRIGGER denied BEFORE INSERT ON flashcard_keywords BEGIN SELECT RAISE(ABORT,'unavailable'); END"
            )
    with db.transaction():
        store.add_deck("Before rejected write")
        if operation == "review":
            with pytest.raises((DatabaseError, CharactersRAGDBError)):
                store.review_flashcard(card, 4, review_session_id=session)
        else:
            # Tag edits need their own publication, so an ordinary transaction refuses them untouched.
            with pytest.raises(InputError, match="Keyword publication requires a fresh"):
                store.update_flashcard(card, {"front": "Discard"}, before["version"], tags=["discard"])
        store.add_deck("After rejected write")
    if operation == "edit":
        with pytest.raises((DatabaseError, CharactersRAGDBError)):
            store.update_flashcard(card, {"front": "Discard"}, before["version"], tags=["discard"])
    durable = observer.flashcard_store
    assert durable.get_deck_by_name("Before rejected write") and durable.get_deck_by_name("After rejected write")  # nosec B101
    assert durable.get_flashcard(card) == before  # nosec B101
    assert [k["keyword"] for k in durable.get_keywords_for_flashcard(card)] == ["original"]  # nosec B101
    assert durable.get_flashcard_review_session(session)["cards_reviewed"] == 0  # nosec B101


@pytest.mark.parametrize("outer_transaction", [False, True], ids=["standalone", "caller-owned"])
@pytest.mark.parametrize("operation", ["versioned-edit", "replace-tags"])
def test_zero_row_card_update_preserves_tags_and_allows_a_retry(databases, operation, outer_transaction):
    db, observer = databases
    store = db.flashcard_store
    card = store.add_flashcard({"front": "Original", "back": "A"})
    store.set_flashcard_tags(card, ["original"])
    before = store.get_flashcard(card)
    postgres = db.backend_type == BackendType.POSTGRESQL
    with db.transaction() as conn:
        if postgres:
            conn.execute(
                "CREATE FUNCTION suppress_card_update() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RETURN NULL; END $$"
            )
            conn.execute(
                "CREATE TRIGGER suppress BEFORE UPDATE ON flashcards FOR EACH ROW EXECUTE FUNCTION suppress_card_update()"
            )
        else:
            conn.execute("CREATE TRIGGER suppress BEFORE UPDATE ON flashcards BEGIN SELECT RAISE(IGNORE); END")

    with db._keyword_publication() if outer_transaction else nullcontext():
        store.add_deck("Before rejected update")
        if operation == "versioned-edit":
            accepted = store.update_flashcard(card, {"front": "Rejected"}, before["version"], tags=["discard"])
        else:
            accepted = store.set_flashcard_tags(card, ["discard"])
        store.add_deck("After rejected update")

    durable = observer.flashcard_store
    assert accepted is False  # nosec B101
    assert durable.get_flashcard(card) == before  # nosec B101
    assert [row["keyword"] for row in durable.get_keywords_for_flashcard(card)] == ["original"]  # nosec B101
    assert durable.get_deck_by_name("Before rejected update") and durable.get_deck_by_name("After rejected update")  # nosec B101

    with _client(observer) as client:
        path = f"/api/v1/flashcards/{card}"
        if operation == "versioned-edit":
            response = client.patch(
                path, json={"front": "Rejected", "tags": ["discard"], "expected_version": before["version"]}
            )
        else:
            response = client.put(f"{path}/tags", json={"tags": ["discard"]})
        assert response.status_code == 404  # nosec B101
    with observer.transaction() as conn:
        conn.execute("DROP TRIGGER suppress ON flashcards" if postgres else "DROP TRIGGER suppress")
    assert durable.update_flashcard(card, {"front": "Retry"}, before["version"], tags=["retry"])  # nosec B101
    assert durable.get_flashcard(card)["version"] == before["version"] + 1  # nosec B101
    assert [row["keyword"] for row in durable.get_keywords_for_flashcard(card)] == ["retry"]  # nosec B101


def test_direct_tag_replacement_and_versioned_edit_keep_links_and_json_in_agreement(databases):
    from json import loads

    left, _ = databases
    initial = left.flashcard_store
    card = initial.add_flashcard({"front": "Q", "back": "A"})
    _compete(
        databases,
        lambda cards: cards.update_flashcard(card, {"front": "Edited"}, expected_version=1, tags=["first"]),
        lambda cards: cards.set_flashcard_tags(card, ["second"]),
        first_edits_tags=True,
    )
    stored = initial.get_flashcard(card)
    tags = loads(stored["tags_json"]) if isinstance(stored["tags_json"], str) else stored["tags_json"]
    assert tags == ["second"] and stored["version"] == 3  # nosec B101
    assert [row["keyword"] for row in initial.get_keywords_for_flashcard(card)] == tags  # nosec B101


def test_mounted_bulk_conflict_leaves_winning_tags_and_commits_the_other_item(databases, monkeypatch):
    left, right = databases
    winner = left.flashcard_store
    card = winner.add_flashcard({"front": "Q", "back": "A"})
    unrelated = winner.add_flashcard({"front": "Other", "back": "A"})
    entered = Queue()
    pg = left.backend_type == BackendType.POSTGRESQL
    publish = right._keyword_publication

    def observe_publication():
        # Only the tagged item publishes, and it waits here for the winner to commit.
        pid = right.execute_query("SELECT pg_backend_pid() AS pid", read_only=True).fetchone()["pid"] if pg else None
        entered.put(pid)
        return publish()

    monkeypatch.setattr(right, "_keyword_publication", observe_publication)
    with _client(right) as client, ThreadPoolExecutor(1) as pool:
        with left._keyword_publication() as conn:
            winner.update_flashcard(card, {"front": "Winner"}, expected_version=1, tags=["winner"])
            response = pool.submit(
                client.patch,
                "/api/v1/flashcards/bulk",
                json=[
                    {"uuid": card, "front": "Stale", "tags": ["discard"], "expected_version": 1},
                    {"uuid": unrelated, "front": "Kept", "expected_version": 1},
                ],
            )
            pid = entered.get(timeout=8)
            if pg:
                _wait_for_contender(conn, pid, response)
        result = response.result(timeout=10)
    assert result.status_code == 200 and [r["status"] for r in result.json()["results"]] == ["conflict", "updated"]  # nosec B101
    assert winner.get_flashcard(card)["front"] == "Winner" and winner.get_flashcard(unrelated)["front"] == "Kept"  # nosec B101
    assert [row["keyword"] for row in winner.get_keywords_for_flashcard(card)] == ["winner"]  # nosec B101


def test_implicit_review_can_start_after_many_historical_sessions_expired(databases):
    import sqlite3

    db, _ = databases
    cards = db.flashcard_store
    deck = cards.add_deck("Historical")
    card = cards.add_flashcard({"deck_id": deck, "front": "Q", "back": "A"})
    scope = f"due:deck:{deck}"
    old = "2019-01-01T00:00:00.000Z"
    with db.transaction() as conn:
        # The historical catalog at SQLite 86/PostgreSQL 92 had no partial scope index.
        conn.execute("DROP INDEX IF EXISTS uq_flashcard_active_review_scope")
        for _ in range(40):
            conn.execute(
                "INSERT INTO flashcard_review_sessions(deck_id, review_mode, scope_key, status, started_at, last_activity_at, client_id) "
                "VALUES (?, 'due', ?, 'active', ?, ?, ?)",
                (deck, scope, old, old, db.client_id),
            )
    # Reopen the catalog through the ordinary schema initializer before a new review.
    db._initialize_schema()
    if db.backend_type == BackendType.SQLITE:
        # The old set-based expiry worked even under a small native bind ceiling.
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 24)
    result = cards.review_flashcard(card, 4)
    assert cards.get_flashcard_review_session(result["review_session_id"])["cards_reviewed"] == 1  # nosec B101
    assert len(cards.list_flashcard_review_sessions(scope_key=scope, status="abandoned", limit=50)) == 40  # nosec B101
