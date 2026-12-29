"""Legacy email checkpoints survive overlapping workers and interrupted writes."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
    TransientContentionError,
)
from tldw_Server_API.app.core.DB_Management.backends.factory import (
    DatabaseBackendFactory,
    reset_managed_sqlite_backends,
)
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.runtime.email_backfill_ops import (
    LegacyEmailTarget,
)
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.integration
Workers = tuple[MediaDatabase, MediaDatabase]


@pytest.fixture(params=["sqlite", "postgres"])
def workers(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Workers]:
    """Open two clients of the same file or distinct RLS-enforced pools of the same test DB."""
    db_path = str(tmp_path / "legacy.db")
    restricted = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    extra_backend = DatabaseBackendFactory.create_backend(restricted.config) if restricted else None
    clients: list[MediaDatabase] = []
    with scoped_context(user_id=42):
        try:
            if restricted is not None and extra_backend is not None:
                clients.append(MediaDatabase(db_path, client_id="42", backend=restricted))
                clients.append(MediaDatabase(db_path, client_id="42", backend=extra_backend))
            else:
                for _ in range(2):
                    clients.append(MediaDatabase(db_path, client_id="42", backend=None))
            yield clients[0], clients[1]
        finally:
            for db in clients:
                db.close_connection()
            if extra_backend is not None:
                extra_backend.get_pool().close_all()
            if restricted is None:
                reset_managed_sqlite_backends(sqlite_targets=[db_path])


def _seed(db: MediaDatabase) -> list[int]:
    ids = []
    for index in range(3):
        media_id, _, _ = db.add_media_with_keywords(
            title=f"Legacy {index}",
            url=f"email://legacy-{index}",
            media_type="email",
            content=f"Body {index}",
            keywords=[],
        )
        assert media_id is not None
        ids.append(int(media_id))
    return ids


def _state(db: MediaDatabase, **kwargs: str) -> dict[str, Any]:
    state = db.get_email_legacy_backfill_state(**kwargs)
    assert isinstance(state, dict)
    return state


def _graphs(db: MediaDatabase) -> list[int]:
    with db.read_transaction() as conn:
        rows = db._fetchall_with_connection(conn, "SELECT media_id FROM email_messages ORDER BY media_id", ())
    return [row["media_id"] for row in rows]


def test_slow_batch_cannot_replay_a_faster_workers_page(workers: Workers, monkeypatch: pytest.MonkeyPatch) -> None:
    slow, fast = workers
    ids = _seed(slow)
    transaction = slow.transaction
    cursors = []
    winner: dict[str, Any] = {}

    @contextmanager
    def pause_between_commits(**kwargs: Any) -> Iterator[Any]:
        outermost = slow._get_txn_conn() is None
        with transaction(**kwargs) as conn:
            yield conn
        if outermost:
            # Let another client finish while the smaller batch is still on the stack.
            if not winner:
                winner.update(fast.run_email_legacy_backfill_worker(batch_size=3))
            cursors.append(_state(fast)["last_media_id"])

    monkeypatch.setattr(slow, "transaction", pause_between_commits)
    resumed = slow.run_email_legacy_backfill_batch(batch_size=2)
    assert cursors and all(cursor == ids[-1] for cursor in cursors)
    assert winner["ingested"] == 2
    assert winner["scanned"] + resumed["scanned"] == 3
    assert resumed["completed"] is True
    state = _state(fast)
    assert state["status"] == "completed"
    assert state["processed_count"] == state["success_count"] == 3
    assert state["failed_count"] == state["skipped_count"] == 0
    assert _graphs(fast) == ids


def test_checkpoint_interruption_rolls_back_only_current_graph_and_allows_retry(
    workers: Workers, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, retry = workers
    ids = _seed(first)
    acknowledge = first._update_email_backfill_progress

    def interrupt(**kwargs: Any) -> bool:
        if kwargs["last_media_id"] == ids[1]:
            assert _graphs(first) == ids[:2]
            raise RuntimeError("checkpoint unavailable")
        return bool(acknowledge(**kwargs))

    monkeypatch.setattr(first, "_update_email_backfill_progress", interrupt)
    with pytest.raises(RuntimeError, match="checkpoint unavailable"):
        first.run_email_legacy_backfill_batch()
    assert _graphs(retry) == ids[:1]
    before = _state(retry)
    assert before["last_media_id"] == ids[0]
    assert before["processed_count"] == before["success_count"] == 1
    result = retry.run_email_legacy_backfill_worker()
    assert result["ingested"] == 2
    assert result["state"]["processed_count"] == result["state"]["success_count"] == 3
    assert _graphs(retry) == ids


def test_failed_graph_is_discarded_before_counting_the_failure(
    workers: Workers, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, other = workers
    ids = _seed(first)
    upsert = first.upsert_email_message_graph

    def fail_after_write(**kwargs: Any) -> None:
        upsert(**kwargs)
        if kwargs["media_id"] == ids[1]:
            first.execute_query("SELECT * FROM missing_backfill_test_table")

    monkeypatch.setattr(first, "upsert_email_message_graph", fail_after_write)
    result = first.run_email_legacy_backfill_worker()
    assert result["state"]["status"] == "completed_with_errors"
    assert result["state"]["failed_count"] == 1
    assert result["state"]["success_count"] == 2
    assert _graphs(other) == [ids[0], ids[2]]


def test_other_tenant_and_other_key_advance_independent_checkpoints(workers: Workers) -> None:
    first, other = workers
    ids_42 = _seed(first)
    is_pg = first.backend_type == BackendType.POSTGRESQL
    tenant_84_db = MediaDatabase(
        str(first.db_path_str),
        client_id="84",
        backend=other.backend if is_pg else None,
    )
    try:
        with scoped_context(user_id=84):
            ids_84 = _seed(tenant_84_db)

        first.run_email_legacy_backfill_batch(
            tenant_id="user:42",
            backfill_key="a",
            batch_size=1,
            target=LegacyEmailTarget("user:42", None),
        )
        with scoped_context(user_id=84):
            batch_84 = tenant_84_db.run_email_legacy_backfill_batch(
                tenant_id="user:84",
                backfill_key="a",
                batch_size=2,
                target=LegacyEmailTarget("user:84", None),
            )
            assert batch_84["cursor_start"] == 0
            assert batch_84["ingested"] == 2
            assert batch_84["skipped"] == 0
            assert batch_84["state"]["last_media_id"] == ids_84[1]
            assert batch_84["state"]["processed_count"] == 2

        batch_42_b = other.run_email_legacy_backfill_batch(
            tenant_id="user:42",
            backfill_key="b",
            batch_size=2,
            target=LegacyEmailTarget("user:42", None),
        )
        assert batch_42_b["cursor_start"] == 0
        assert batch_42_b["ingested"] == 1
        assert batch_42_b["skipped"] == 1
        assert batch_42_b["state"]["last_media_id"] == ids_42[1]
        assert batch_42_b["state"]["processed_count"] == 2

        original = _state(first, tenant_id="user:42", backfill_key="a")
        assert original["last_media_id"] == ids_42[0]
        assert original["processed_count"] == 1
        with first.read_transaction() as conn:
            rows_42 = first._fetchall_with_connection(
                conn,
                "SELECT media_id FROM email_messages WHERE tenant_id = ? ORDER BY media_id",
                ("user:42",),
            )
        with scoped_context(user_id=84), tenant_84_db.read_transaction() as conn:
            rows_84 = tenant_84_db._fetchall_with_connection(
                conn,
                "SELECT media_id FROM email_messages WHERE tenant_id = ? ORDER BY media_id",
                ("user:84",),
            )
        assert [int(row["media_id"]) for row in rows_42] == ids_42[:2]
        assert [int(row["media_id"]) for row in rows_84] == ids_84[:2]
    finally:
        tenant_84_db.close_connection()


def test_stale_or_repeated_ack_cannot_replace_terminal_state(workers: Workers) -> None:
    first, late = workers
    ids = _seed(first)
    state = first.run_email_legacy_backfill_worker()["state"]
    for media_id in reversed(ids):
        late._update_email_backfill_progress(
            tenant_id=state["tenant_id"],
            backfill_key=state["backfill_key"],
            last_media_id=media_id,
            delta_processed=1,
            delta_success=0,
            delta_skipped=0,
            delta_failed=1,
            status="running",
            last_error="stale worker",
        )
        assert _state(first) == state


@pytest.mark.parametrize("workers", ["postgres"], indirect=True)
def test_postgres_locks_only_the_active_checkpoint_during_graph_write(
    workers: Workers, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, other = workers
    ids = _seed(first)
    first.run_email_legacy_backfill_batch(tenant_id="42", backfill_key="a", batch_size=1)
    acknowledge = first._update_email_backfill_progress

    def inspect_uncommitted_row(**kwargs: Any) -> bool:
        assert _graphs(other) == ids[:1]
        assert _state(other, tenant_id="42", backfill_key="a")["last_media_id"] == ids[0]
        with other.transaction() as conn:
            other._execute_with_connection(conn, "SET LOCAL lock_timeout = '2s'")
            unlocked = other._fetchone_with_connection(
                conn,
                "SELECT id FROM email_backfill_state WHERE tenant_id = ? AND backfill_key = ? FOR UPDATE SKIP LOCKED",
                ("42", "a"),
            )
            assert unlocked is None
            # Independent keys do not contend on checkpoint locks (key "b" skips ids[0]
            # as already_backfilled; shared source/participant upserts still serialize at graph tables).
            independent = other.run_email_legacy_backfill_batch(tenant_id="42", backfill_key="b", batch_size=1)
            assert independent["state"]["last_media_id"] == ids[0]
        return bool(acknowledge(**kwargs))

    monkeypatch.setattr(first, "_update_email_backfill_progress", inspect_uncommitted_row)
    result = first.run_email_legacy_backfill_batch(tenant_id="42", backfill_key="a", batch_size=1)
    assert result["state"]["last_media_id"] == ids[1]
    assert _state(other, tenant_id="42", backfill_key="b")["last_media_id"] == ids[0]


def test_caught_checkpoint_failure_in_caller_transaction_keeps_only_acknowledged_rows(
    workers: Workers, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, retry = workers
    ids = _seed(first)
    acknowledge = first._update_email_backfill_progress

    def interrupt(**kwargs: Any) -> bool:
        if kwargs["last_media_id"] == ids[1]:
            raise RuntimeError("checkpoint unavailable")
        return bool(acknowledge(**kwargs))

    monkeypatch.setattr(first, "_update_email_backfill_progress", interrupt)
    with first.transaction():
        first.upsert_email_message_graph(media_id=ids[0], body_text="Already ingested")
        with pytest.raises(RuntimeError, match="checkpoint unavailable"):
            first.run_email_legacy_backfill_batch()

    assert _graphs(retry) == ids[:1]
    before = _state(retry)
    assert before["last_media_id"] == ids[0]
    assert before["processed_count"] == before["skipped_count"] == 1
    result = retry.run_email_legacy_backfill_worker()
    assert result["ingested"] == 2
    assert result["state"]["skipped_count"] == 1
    assert result["state"]["processed_count"] == 3
    assert _graphs(retry) == ids


def test_oversized_legacy_attachment_rolls_back_graph_and_does_not_stall_resume(workers: Workers) -> None:
    first, retry = workers
    invalid_id, _, _ = first.add_media_with_keywords(
        title="Invalid attachment",
        url="email://invalid-attachment",
        media_type="email",
        content="Legacy message",
        keywords=[],
        safe_metadata='{"email":{"attachments":[{"name":"bad.zip","size_bytes":18446744073709551615}]}}',
    )
    assert invalid_id is not None
    valid_ids = _seed(first)

    batch = first.run_email_legacy_backfill_batch(batch_size=1)
    assert batch["failed"] == 1
    assert batch["state"]["last_media_id"] == invalid_id
    assert _graphs(retry) == []
    result = retry.run_email_legacy_backfill_worker()
    assert result["ingested"] == 3
    assert result["state"]["processed_count"] == 4
    assert result["state"]["failed_count"] == 1
    assert result["state"]["status"] == "completed_with_errors"
    assert _graphs(retry) == valid_ids


def test_retryable_contention_aborts_row_without_advancing_checkpoint(
    workers: Workers, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, retry = workers
    ids = _seed(first)
    upsert = first.upsert_email_message_graph

    def contend_on_second(**kwargs: Any) -> None:
        if kwargs["media_id"] == ids[1]:
            raise TransientContentionError("deadlock detected")
        upsert(**kwargs)

    monkeypatch.setattr(first, "upsert_email_message_graph", contend_on_second)
    with pytest.raises(TransientContentionError, match="deadlock detected"):
        first.run_email_legacy_backfill_batch()

    before = _state(retry)
    assert before["last_media_id"] == ids[0]
    assert before["processed_count"] == before["success_count"] == 1
    assert before["failed_count"] == 0
    assert _graphs(retry) == ids[:1]

    result = retry.run_email_legacy_backfill_worker()
    assert result["ingested"] == 2
    assert result["state"]["failed_count"] == 0
    assert result["state"]["status"] == "completed"
    assert _graphs(retry) == ids
