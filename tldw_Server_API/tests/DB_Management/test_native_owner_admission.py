"""Durable owner epochs fence deferred native work across closure and reopen."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from time import monotonic
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.native_fork_store import NativeForkStoreError, NativeOperationResult
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import NativeAdmission
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.tests.DB_Management.test_native_fork_transactions import native_fork_db as native_fork_db
from tldw_Server_API.tests.DB_Management.test_native_fork_transactions import owner

pytestmark = pytest.mark.integration
NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def capture(db: CharactersRAGDB) -> NativeAdmission:
    """Capture before accepting deferred work, in its own transaction."""
    with db.transaction() as conn:
        return db.native_owners.capture("alice", conn=conn)


def reserve(db: CharactersRAGDB, token: NativeAdmission | None) -> NativeOperationResult:
    with db.transaction() as conn:
        return db.native_forks.reserve_operation(
            owner(),
            "native_fork_v1",
            "fork-one",
            "sha256:one",
            {},
            admission=token,
            conn=conn,
        )


def close(db: CharactersRAGDB, token: NativeAdmission) -> int:
    with db.transaction() as conn:
        return db.native_owners.close_admission("alice", expected_epoch=token.epoch, conn=conn)


def test_old_admission_stays_fenced_after_reopening(native_fork_db: CharactersRAGDB) -> None:
    db = native_fork_db
    token = capture(db)
    closed = close(db, token)
    with db.transaction() as conn:
        db.native_owners.reopen_admission("alice", closed_epoch=closed, conn=conn)
    with pytest.raises(NativeForkStoreError, match="native_owner_epoch_stale"):
        with db.transaction() as conn:
            db.native_owners.require_open(token, conn=conn)
    assert capture(db).epoch == closed == token.epoch + 1


def test_closure_replays_same_epoch_but_stale_worker_cannot_reopen_new_epoch(native_fork_db: CharactersRAGDB) -> None:
    db = native_fork_db
    token = capture(db)
    first = close(db, token)
    assert close(db, token) == first
    with pytest.raises(NativeForkStoreError, match="native_owner_admission_closed"):
        capture(db)
    with db.transaction() as conn:
        db.native_owners.reopen_admission("alice", closed_epoch=first, conn=conn)
        db.native_owners.reopen_admission("alice", closed_epoch=first, conn=conn)
    second = close(db, capture(db))
    with pytest.raises(NativeForkStoreError, match="native_owner_epoch_stale"):
        with db.transaction() as conn:
            db.native_owners.reopen_admission("alice", closed_epoch=first, conn=conn)
    with pytest.raises(NativeForkStoreError, match="native_owner_epoch_stale"):
        close(db, token)
    with db.transaction() as conn:
        row = db.native_owners.lock("alice", conn=conn)
    assert (row["state"], row["admission_epoch"]) == ("erasing", second)


def test_fresh_reservation_requires_original_matching_admission(native_fork_db: CharactersRAGDB) -> None:
    db = native_fork_db
    with pytest.raises(NativeForkStoreError, match="native_owner_admission_required"):
        reserve(db, None)
    with pytest.raises(NativeForkStoreError, match="native_owner_mismatch"):
        reserve(db, NativeAdmission("bob", 0, "b" * 32))
    token = capture(db)
    closed = close(db, token)
    with pytest.raises(NativeForkStoreError, match="native_owner_admission_closed"):
        reserve(db, NativeAdmission("alice", closed, token.owner_namespace_id))
    with db.transaction() as conn:
        db.native_owners.reopen_admission("alice", closed_epoch=closed, conn=conn)
    with pytest.raises(NativeForkStoreError, match="native_owner_epoch_stale"):
        reserve(db, token)
    with db.transaction() as conn:
        assert (
            db.native_forks.resolve_operation(
                owner(),
                "native_fork_v1",
                "fork-one",
                "sha256:one",
                conn=conn,
            ).state
            == "not_recorded"
        )
    assert reserve(db, capture(db)).state == "preparing"
    assert reserve(db, None).state == "preparing"


def test_erased_key_resolves_gone_without_removed_request_bytes(native_fork_db: CharactersRAGDB) -> None:
    db = native_fork_db
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO native_chat_erased_keys (client_id, operation_kind, operation_id, created_at) "
            "VALUES ('alice', 'native_fork_v1', 'fork-one', ?)",
            (NOW.isoformat(),),
        )
        assert (
            db.native_forks.resolve_operation(
                owner(),
                "native_fork_v1",
                "fork-one",
                "changed",
                conn=conn,
            ).state
            == "gone"
        )
        assert (
            db.native_forks.reserve_operation(
                owner(),
                "native_fork_v1",
                "fork-one",
                "changed",
                object(),
                conn=conn,
            ).state
            == "gone"
        )
        assert conn.execute("SELECT COUNT(*) AS n FROM native_chat_operations").fetchone()["n"] == 0


@pytest.mark.parametrize("mutation", ["claim", "reserve", "prepare"])
def test_accepted_operation_cannot_mutate_after_close_reopen(native_fork_db: CharactersRAGDB, mutation: str) -> None:
    db = native_fork_db
    token = capture(db)
    reserve(db, token)
    with db.transaction() as conn:
        attempt = db.native_forks.claim_attempt(
            owner(),
            "native_fork_v1",
            "fork-one",
            "sha256:one",
            now=NOW,
            conn=conn,
        )
        db.native_assets.reserve_candidate(
            owner(),
            "native_fork_v1",
            "fork-one",
            "sha256:one",
            attempt.generation,
            "candidate",
            "namespace",
            "upload",
            "a" * 64,
            3,
            "image/png",
            "file_v1",
            now=NOW,
            conn=conn,
        )
    closed = close(db, token)
    with db.transaction() as conn:
        db.native_owners.reopen_admission("alice", closed_epoch=closed, conn=conn)
    with pytest.raises(NativeForkStoreError, match="native_owner_epoch_stale"):
        with db.transaction() as conn:
            if mutation == "claim":
                db.native_forks.claim_attempt(
                    owner(),
                    "native_fork_v1",
                    "fork-one",
                    "sha256:one",
                    now=NOW,
                    conn=conn,
                )
            elif mutation == "reserve":
                db.native_assets.reserve_candidate(
                    owner(),
                    "native_fork_v1",
                    "fork-one",
                    "sha256:one",
                    attempt.generation,
                    "candidate-two",
                    "namespace-two",
                    "upload-two",
                    "a" * 64,
                    3,
                    "image/png",
                    "file_v1",
                    now=NOW,
                    conn=conn,
                )
            else:
                db.native_assets.mark_candidate_prepared(
                    owner(),
                    "native_fork_v1",
                    "fork-one",
                    "sha256:one",
                    attempt.generation,
                    "candidate",
                    "a" * 64,
                    3,
                    "image/png",
                    "storage-key",
                    now=NOW,
                    conn=conn,
                )


def test_legacy_null_epoch_replay_survives_but_preparation_requires_repair(native_fork_db: CharactersRAGDB) -> None:
    db = native_fork_db
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO native_chat_operations "
            "(client_id, operation_kind, operation_id, owner_key, scope_type, request_digest, "
            "canonical_request_json, projection_version, state, created_at, updated_at) "
            "VALUES ('alice', 'native_fork_v1', 'fork-one', 'native:alice', 'global', 'sha256:one', "
            "'{}', 'native-fork-v1', 'preparing', ?, ?)",
            (NOW.isoformat(), NOW.isoformat()),
        )
    assert reserve(db, None).state == "preparing"
    with pytest.raises(NativeForkStoreError, match="native_ownership_repair_required"):
        with db.transaction() as conn:
            db.native_forks.claim_attempt(
                owner(),
                "native_fork_v1",
                "fork-one",
                "sha256:one",
                now=NOW,
                conn=conn,
            )


def test_admission_from_another_client_cannot_check_or_close_alice(native_fork_db: CharactersRAGDB) -> None:
    db = native_fork_db
    with pytest.raises(NativeForkStoreError, match="native_owner_mismatch"):
        with db.transaction() as conn:
            db.native_owners.require_open(NativeAdmission("bob", 0, "b" * 32), conn=conn)
    with pytest.raises(NativeForkStoreError, match="native_owner_mismatch"):
        with db.transaction() as conn:
            db.native_owners.close_admission("bob", expected_epoch=0, conn=conn)


def test_prepare_serializes_before_owner_closure_then_fails_closed(
    native_fork_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real connections/events prove closure cannot overtake an admitted preparation."""

    db = native_fork_db
    token = capture(db)
    reserve(db, token)
    with db.transaction() as conn:
        attempt = db.native_forks.claim_attempt(
            owner(),
            "native_fork_v1",
            "fork-one",
            "sha256:one",
            now=NOW,
            conn=conn,
        )
        db.native_assets.reserve_candidate(
            owner(),
            "native_fork_v1",
            "fork-one",
            "sha256:one",
            attempt.generation,
            "candidate",
            "namespace",
            "upload",
            "a" * 64,
            3,
            "image/png",
            "file_v1",
            now=NOW,
            conn=conn,
        )
    admitted = threading.Event()
    closure_attempted = threading.Event()
    release = threading.Event()
    original = db.native_owners.require_open
    original_lock = db.native_owners.lock
    order = []

    def hold_admission(admission: NativeAdmission, *, conn: Any) -> None:
        original(admission, conn=conn)
        admitted.set()
        assert release.wait(15)

    def observe_closure(client_id: str, *, conn: Any) -> Any:
        if threading.current_thread().name == "closure":
            closure_attempted.set()
        return original_lock(client_id, conn=conn)

    monkeypatch.setattr(db.native_owners, "require_open", hold_admission)
    monkeypatch.setattr(db.native_owners, "lock", observe_closure)

    def prepare() -> None:
        try:
            with db.transaction() as conn:
                db.native_assets.mark_candidate_prepared(
                    owner(),
                    "native_fork_v1",
                    "fork-one",
                    "sha256:one",
                    attempt.generation,
                    "candidate",
                    "a" * 64,
                    3,
                    "image/png",
                    "storage-key",
                    now=NOW,
                    conn=conn,
                )
                order.append("prepared")
        finally:
            db.close_connection()

    def closure() -> int:
        threading.current_thread().name = "closure"
        try:
            if db.backend_type == BackendType.SQLITE:
                # Trace fires on this independent connection before BEGIN IMMEDIATE waits.
                db.get_connection().set_trace_callback(
                    lambda sql: closure_attempted.set() if sql.startswith("BEGIN") else None,
                )
            result = close(db, token)
            order.append("closed")
            return result
        finally:
            db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(prepare)
        try:
            assert admitted.wait(15)
            second = pool.submit(closure)
            assert closure_attempted.wait(15)
            assert not second.done()
        finally:
            release.set()
        first.result(15)
        closed = second.result(15)
    assert order == ["prepared", "closed"]
    monkeypatch.setattr(db.native_owners, "require_open", original)
    with pytest.raises(NativeForkStoreError, match="native_owner_epoch_stale"):
        with db.transaction() as conn:
            db.native_assets.mark_candidate_prepared(
                owner(),
                "native_fork_v1",
                "fork-one",
                "sha256:one",
                attempt.generation,
                "candidate",
                "a" * 64,
                3,
                "image/png",
                "storage-key",
                now=NOW,
                conn=conn,
            )
    assert closed == token.epoch + 1


@pytest.mark.parametrize("burn_key", [False, True])
def test_postgres_fresh_same_key_reservations_never_wait_operation_under_owner(
    native_fork_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    burn_key: bool,
) -> None:
    """Observe the actual PG blocker graph while closure owns the lifecycle row."""

    db = native_fork_db
    if db.backend_type != BackendType.POSTGRESQL:
        pytest.skip("PostgreSQL row-lock graph; SQLite serialization tested separately")
    token = capture(db)
    owner_wait = threading.Event()
    second_started = threading.Event()
    original_lock = db.native_owners.lock
    pids = {}

    def observe_owner(client_id: str, *, conn: Any, create: bool = True) -> Any:
        if threading.current_thread().name == "first-reserver":
            pids["first"] = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
            owner_wait.set()
        return original_lock(client_id, conn=conn, create=create)

    monkeypatch.setattr(db.native_owners, "lock", observe_owner)

    def reservation(name: str) -> str:
        threading.current_thread().name = name
        try:
            with db.transaction() as conn:
                if name == "second-reserver":
                    pids["second"] = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
                    second_started.set()
                return db.native_forks.reserve_operation(
                    owner(),
                    "native_fork_v1",
                    "fork-one",
                    "sha256:one",
                    {},
                    admission=token,
                    conn=conn,
                ).state
        except NativeForkStoreError as exc:
            return exc.code
        finally:
            db.close_connection()

    def require_blocker(conn: Any, blocked: int, blocker: int) -> None:
        deadline = monotonic() + 15
        while monotonic() < deadline:
            row = conn.execute("SELECT ? = ANY(pg_blocking_pids(?)) AS waiting", (blocker, blocked)).fetchone()
            if row["waiting"]:
                return
        pytest.fail("Expected database lock dependency did not appear")

    with ThreadPoolExecutor(max_workers=2) as pool:
        with db.transaction() as conn:
            db.native_owners.close_admission("alice", expected_epoch=token.epoch, conn=conn)
            closure_pid = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
            first = pool.submit(reservation, "first-reserver")
            assert owner_wait.wait(15)
            require_blocker(conn, pids["first"], closure_pid)
            second = pool.submit(reservation, "second-reserver")
            assert second_started.wait(15)
            require_blocker(conn, pids["second"], pids["first"])
            # Closure makes progress while both reservations wait; it takes no operation lock.
            if burn_key:
                conn.execute(
                    "INSERT INTO native_chat_erased_keys (client_id, operation_kind, operation_id, created_at) "
                    "VALUES ('alice', 'native_fork_v1', 'fork-one', ?)",
                    (NOW.isoformat(),),
                )
        outcomes = [first.result(15), second.result(15)]
    assert outcomes == (["gone", "gone"] if burn_key else ["native_owner_epoch_stale"] * 2)
    with db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM native_chat_operations").fetchone()["n"] == 0
        assert conn.execute("SELECT COUNT(*) AS n FROM native_chat_erased_keys").fetchone()["n"] == int(burn_key)


@pytest.mark.parametrize("action", ["reserve", "resolve"])
def test_postgres_replay_waiting_for_erased_key_transfer_returns_gone(
    native_fork_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    """An operation deleted during the read lock wait is still a burned replay."""

    db = native_fork_db
    if db.backend_type != BackendType.POSTGRESQL:
        pytest.skip("PostgreSQL transfer/read row-lock race")
    reserve(db, capture(db))
    reading = threading.Event()
    original_row = db.native_forks._row
    pids = {}

    def observe_row(*args: Any, conn: Any, **kwargs: Any) -> Any:
        pids["reader"] = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
        reading.set()
        return original_row(*args, conn=conn, **kwargs)

    monkeypatch.setattr(db.native_forks, "_row", observe_row)

    def replay() -> str:
        try:
            with db.transaction() as conn:
                if action == "reserve":
                    return db.native_forks.reserve_operation(
                        owner(),
                        "native_fork_v1",
                        "fork-one",
                        "changed",
                        {},
                        conn=conn,
                    ).state
                return db.native_forks.resolve_operation(
                    owner(),
                    "native_fork_v1",
                    "fork-one",
                    "changed",
                    conn=conn,
                ).state
        finally:
            db.close_connection()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with db.transaction() as conn:
            original_row(owner(), "native_fork_v1", "fork-one", conn=conn)
            db.native_owners.lock("alice", conn=conn)
            holder = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
            future = pool.submit(replay)
            assert reading.wait(15)
            deadline = monotonic() + 15
            while monotonic() < deadline:
                if conn.execute(
                    "SELECT ? = ANY(pg_blocking_pids(?)) AS waiting",
                    (holder, pids["reader"]),
                ).fetchone()["waiting"]:
                    break
            else:
                pytest.fail("Replay did not wait on the transferred operation")
            conn.execute(
                "INSERT INTO native_chat_erased_keys (client_id, operation_kind, operation_id, created_at) "
                "VALUES ('alice', 'native_fork_v1', 'fork-one', ?)",
                (NOW.isoformat(),),
            )
            conn.execute("DELETE FROM native_chat_operations WHERE client_id = 'alice' AND operation_id = 'fork-one'")
        assert future.result(15) == "gone"


def test_postgres_losing_insert_resolves_erased_key_before_second_operation_read(
    native_fork_db: CharactersRAGDB,
) -> None:
    """A losing INSERT cannot forget the winning key erased before its next read."""
    db = native_fork_db
    if db.backend_type != BackendType.POSTGRESQL:
        pytest.skip("PostgreSQL concurrent INSERT conflict then key-transfer race")
    token = capture(db)
    before_insert = threading.Event()
    winner_committed = threading.Event()
    conflict_returned = threading.Event()
    transfer_committed = threading.Event()

    class PausedReservationConnection:
        """Forward real SQL, pausing only around the losing reservation INSERT."""

        def __init__(self, conn: Any) -> None:
            self.conn = conn

        def __getattr__(self, name: str) -> Any:
            return getattr(self.conn, name)

        def execute(self, query: str, params: Any = ()) -> Any:
            if query.startswith("INSERT INTO native_chat_operations "):
                before_insert.set()
                assert winner_committed.wait(15)
                result = self.conn.execute(query, params)
                assert result.rowcount == 0
                conflict_returned.set()
                assert transfer_committed.wait(15)
                return result
            return self.conn.execute(query, params)

    def lose_reservation() -> str:
        try:
            with db.transaction() as conn:
                return db.native_forks.reserve_operation(
                    owner(),
                    "native_fork_v1",
                    "fork-one",
                    "changed",
                    {},
                    admission=token,
                    conn=PausedReservationConnection(conn),
                ).state
        finally:
            db.close_connection()

    with ThreadPoolExecutor(max_workers=1) as pool:
        loser = pool.submit(lose_reservation)
        try:
            assert before_insert.wait(15)
            assert reserve(db, token).state == "preparing"
            winner_committed.set()
            assert conflict_returned.wait(15)
            with db.transaction() as conn:
                db.native_forks._row(owner(), "native_fork_v1", "fork-one", conn=conn)
                db.native_owners.lock("alice", conn=conn)
                conn.execute(
                    "INSERT INTO native_chat_erased_keys (client_id, operation_kind, operation_id, created_at) "
                    "VALUES ('alice', 'native_fork_v1', 'fork-one', ?)",
                    (NOW.isoformat(),),
                )
                conn.execute(
                    "DELETE FROM native_chat_operations WHERE client_id = 'alice' AND operation_id = 'fork-one'"
                )
        finally:
            winner_committed.set()
            transfer_committed.set()
        assert loser.result(15) == "gone"
    with db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM native_chat_operations").fetchone()["n"] == 0
        assert conn.execute("SELECT COUNT(*) AS n FROM native_chat_erased_keys").fetchone()["n"] == 1
        assert conn.execute("SELECT COUNT(*) AS n FROM native_chat_asset_candidates").fetchone()["n"] == 0
