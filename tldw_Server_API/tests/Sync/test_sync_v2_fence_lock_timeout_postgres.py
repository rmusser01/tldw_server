"""The dataset projection fence never waits on a lock without a bound on PostgreSQL (#3182).

The fence (``SyncDatabase.materialization_transaction``) first locks the
dataset's row, then its projection lock. Only the second wait was bounded
(``lock_timeout``): a fence queued behind a transaction holding the dataset
row waited for as long as that transaction stayed open. A drain on the
request pool then held its thread, and the interpreter's exit, which joins
those threads, waited with it. Both waits are now bounded, and a fence that
cannot take the row answers ``SyncMaterializationBusyError`` like a busy
projection lock. The test skips when no PostgreSQL server is reachable.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management import Sync_DB
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseBackend, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.errors import SyncMaterializationBusyError
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import USER, _active_profile, _dataset_id

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


@pytest.fixture
def backends(pg_database_config: DatabaseConfig) -> Iterator[tuple[DatabaseBackend, DatabaseBackend]]:
    """The Sync store's backend, and another session's."""
    opened = [DatabaseBackendFactory.create_backend(pg_database_config) for _ in range(2)]
    try:
        yield opened[0], opened[1]
    finally:
        for backend in opened:
            backend.get_pool().close_all()


@pytest.mark.parametrize("fence", ["materialization", "conflict_resolution"])
def test_postgres_a_fence_behind_a_held_dataset_row_gives_up_as_busy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backends: tuple[DatabaseBackend, DatabaseBackend],
    fence: str,
) -> None:
    store_backend, other_session = backends
    monkeypatch.setattr(Sync_DB, "_FENCE_LOCK_TIMEOUT", "200ms", raising=False)
    projection_db = CharactersRAGDB(tmp_path / "ChaChaNotes.db", client_id=USER)
    sync_database = SyncDatabase(user_id=USER, backend=store_backend)
    dataset_id = _dataset_id(_active_profile(sync_database, projection_db))
    outcome: list[object] = []

    def take_the_fence() -> None:
        try:
            if fence == "materialization":
                guard = sync_database.materialization_transaction([(dataset_id, "chat.message", "*")])
            else:
                guard = sync_database.conflict_resolution_transaction(dataset_id)
            with guard:
                outcome.append("entered")
        except BaseException as exc:  # noqa: BLE001 - the outcome is the assertion
            outcome.append(exc)

    taker = threading.Thread(target=take_the_fence, daemon=True)
    try:
        with other_session.transaction() as conn:
            other_session.execute(
                "SELECT dataset_id FROM sync_datasets WHERE dataset_id = ? FOR UPDATE", (dataset_id,), connection=conn
            )
            taker.start()
            taker.join(timeout=10)
            gave_up_while_held = not taker.is_alive()
        taker.join(timeout=30)
    finally:
        projection_db.close_all_connections()

    assert gave_up_while_held, "the fence waited on the dataset row with no lock timeout"
    assert len(outcome) == 1 and isinstance(outcome[0], SyncMaterializationBusyError), outcome
