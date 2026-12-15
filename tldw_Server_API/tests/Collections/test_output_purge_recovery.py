"""Exercise mounted and scheduled cleanup using real Collections, Media and output files."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Event
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import outputs
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.backends import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import reset_managed_sqlite_backends
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.services import outputs_purge_scheduler as scheduler
from tldw_Server_API.app.services import outputs_service

PAST = "2000-01-01T00:00:00Z"
FUTURE = "2200-01-01T00:00:00Z"
OWNER = 41


@pytest.fixture(params=["sqlite", "postgres"])
def reopen(request, tmp_path, monkeypatch):
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
    else:
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))

    def outputs_dir(owner):
        path = tmp_path / str(owner) / "outputs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", outputs_dir)
    monkeypatch.setattr(DatabasePaths, "get_media_db_path", lambda owner: tmp_path / f"media-{owner}.db")
    with ExitStack() as stack:

        def open_owner(user_id=OWNER):
            backend = DatabaseBackendFactory.create_backend(config)
            if backend.backend_type == BackendType.SQLITE:
                stack.callback(reset_managed_sqlite_backends, backends=[backend])
            else:
                stack.callback(backend.get_pool().close_all)
            return CollectionsDatabase.from_backend(user_id, backend)

        monkeypatch.setattr(CollectionsDatabase, "for_user", open_owner)
        yield open_owner


def client(db):
    app = FastAPI()
    app.include_router(outputs.router, prefix="/api/v1")
    app.dependency_overrides[outputs.get_request_user] = lambda: User(
        id=int(db.user_id), username="reader", is_active=True
    )
    app.dependency_overrides[outputs.get_collections_db_for_user] = lambda: db
    return TestClient(app)


def seed(db, title="speech", *, path=None):
    name = path or f"{title}.md"
    output = db.create_output_artifact(
        type_="speech", title=title, format_="md", storage_path=name, retention_until=PAST
    )
    file = DatabasePaths.get_user_outputs_dir(db.user_id) / name
    file.write_bytes(b"original")
    return output.id, file


def purge(db, *, delete_files=True, include_retention=True):
    with client(db) as http:
        response = http.post(
            "/api/v1/outputs/purge", json={"delete_files": delete_files, "include_retention": include_retention}
        )
    assert response.status_code == 200, response.text  # nosec B101
    return response.json()


def stats(removed=0, files=0):
    return {"removed": removed, "files_deleted": files}


def history_row(media: MediaDatabase, history_id: int | None, *, owner: int = OWNER) -> dict[str, Any]:
    """Read an existing history entry through its owner's native Media session."""
    assert history_id is not None  # nosec B101
    row = media.get_tts_history_entry(user_id=str(owner), history_id=history_id)
    assert row is not None  # nosec B101
    return row


def test_unlink_failure_retains_intent_across_reopen_and_different_request(reopen, monkeypatch):
    db = reopen()
    output_id, path = seed(db)
    seed(db, "healthy")
    other = reopen(OWNER + 1)
    _, foreign_file = seed(other)
    unlink = Path.unlink

    def denied(file, *args, **kwargs):
        if file == path:
            raise PermissionError("test denial")
        return unlink(file, *args, **kwargs)

    with monkeypatch.context() as faults:
        faults.setattr(Path, "unlink", denied)
        assert purge(db) == stats(1, 1)  # nosec B101
    assert path.read_bytes() == b"original"  # nosec B101
    assert db.get_output_artifact(output_id, include_deleted=True).id == output_id  # nosec B101
    with pytest.raises(KeyError):
        db.get_output_artifact(output_id)
    # A second request cannot discard the first one's durable file deletion.
    assert purge(reopen(), delete_files=False, include_retention=False) == stats(1, 1)  # nosec B101
    assert not path.exists() and foreign_file.read_bytes() == b"original"  # nosec B101
    assert purge(reopen()) == stats()  # nosec B101


@pytest.mark.asyncio
async def test_history_failure_recovers_original_scheduled_effect_without_deleting_replacement(reopen, monkeypatch):
    db = reopen()
    output_id, path = seed(db)
    history_path = str(DatabasePaths.get_media_db_path(OWNER))
    with scheduler.managed_media_database("seed", db_path=history_path) as media:
        history = media.create_tts_history_entry(user_id=str(OWNER), output_id=output_id, text_hash="spoken")

    def denied(*args, **kwargs):
        raise RuntimeError("history temporarily unavailable")

    with monkeypatch.context() as faults:
        faults.setattr(MediaDatabase, "mark_tts_history_artifacts_deleted_for_output", denied)
        assert await scheduler._purge_for_user(OWNER, True, 30) == (0, 1)  # nosec B101
    assert not path.exists()  # nosec B101
    path.write_bytes(b"replacement")
    assert purge(reopen(), delete_files=False, include_retention=False) == stats(1)  # nosec B101
    assert path.read_bytes() == b"replacement"  # nosec B101
    with scheduler.managed_media_database("read", db_path=history_path, initialize=False) as media:
        row = history_row(media, history)
    assert row["output_id"] is None and row["artifact_deleted_at"]  # nosec B101


@pytest.mark.parametrize("keep", [False, True])
def test_failed_hard_delete_retries_without_changing_original_file_policy(reopen, monkeypatch, keep):
    db = reopen()
    output_id, path = seed(db)
    execute = db.backend.execute

    def fail_delete(sql, *args, **kwargs):
        if sql.lstrip().upper().startswith("DELETE FROM OUTPUTS "):
            raise DatabaseError("test database failure")
        return execute(sql, *args, **kwargs)

    with monkeypatch.context() as faults:
        faults.setattr(db.backend, "execute", fail_delete)
        assert purge(db, delete_files=not keep) == stats(0, int(not keep))  # nosec B101
    with pytest.raises(KeyError):
        db.get_output_artifact(output_id)
    assert not db.delete_output_artifact(output_id, hard=True)  # nosec B101
    assert outputs_service.delete_outputs_by_ids(db, OWNER, [output_id, output_id]) == 0  # nosec B101
    assert db.purge_expired_outputs() == 0  # nosec B101
    with client(db) as http:
        assert http.patch(f"/api/v1/outputs/{output_id}", json={"retention_until": FUTURE}).status_code == 404  # nosec B101
    if not keep:
        path.write_bytes(b"replacement")
    assert purge(reopen(), delete_files=keep, include_retention=False) == stats(1)  # nosec B101
    assert path.read_bytes() == (b"original" if keep else b"replacement")  # nosec B101
    assert purge(reopen()) == stats()  # nosec B101


def test_accepted_renewal_between_selection_and_cleanup_keeps_bytes_and_row(reopen, monkeypatch):
    db = reopen()
    other_connection = reopen()
    output_id, path = seed(db)
    selected = Event()
    renewed = Event()
    find = outputs_service.iter_outputs_to_purge

    def hold_selection(*args, **kwargs):
        candidates = find(*args, **kwargs)
        first = next(candidates)
        selected.set()
        assert renewed.wait(10)  # nosec B101
        yield first
        yield from candidates

    monkeypatch.setattr(outputs_service, "iter_outputs_to_purge", hold_selection)
    with ThreadPoolExecutor(max_workers=1) as workers:
        future = workers.submit(purge, db)
        try:
            assert selected.wait(10)  # nosec B101
            with client(other_connection) as http:
                reply = http.patch(f"/api/v1/outputs/{output_id}", json={"retention_until": FUTURE})
            assert reply.status_code == 200, reply.text  # nosec B101
        finally:
            renewed.set()
        assert future.result(timeout=10) == stats()  # nosec B101
    assert db.get_output_artifact(output_id).id == output_id and path.read_bytes() == b"original"  # nosec B101


def test_missing_file_is_complete_and_protected_file_is_never_unlinked(reopen, tmp_path):
    db = reopen()
    _, missing = seed(db, "missing")
    missing.unlink()
    unsafe, _ = seed(db, "unsafe")
    protected = tmp_path / "protected.md"
    protected.write_bytes(b"keep")
    db.backend.execute("UPDATE outputs SET storage_path=? WHERE id=?", (str(protected), unsafe))
    assert purge(db) == stats(1)  # nosec B101
    assert db.get_output_artifact(unsafe, include_deleted=True).id == unsafe  # nosec B101
    assert protected.read_bytes() == b"keep"  # nosec B101
    assert purge(reopen(), delete_files=False) == stats()  # nosec B101


@pytest.mark.asyncio
async def test_scheduled_purge_without_any_previous_tts_history_completes(reopen):
    db = reopen()
    _, file = seed(db, "first")
    assert await scheduler._purge_for_user(OWNER, True, 30) == (1, 1)  # nosec B101
    assert not file.exists()  # nosec B101


def test_shared_and_replaced_file_generations_survive_recovery(reopen, monkeypatch):
    db = reopen()
    _, shared_file = seed(db, "old-name", path="shared.md")
    db.create_output_artifact(
        type_="other", title="live", format_="md", storage_path="shared.md", retention_until=FUTURE
    )
    _, changed = seed(db, "changed")
    unlink = Path.unlink

    def stop(file, *args, **kwargs):
        if file == changed:
            raise PermissionError("temporary")
        return unlink(file, *args, **kwargs)

    with monkeypatch.context() as faults:
        faults.setattr(Path, "unlink", stop)
        assert purge(db) == stats(1)  # nosec B101
    assert shared_file.read_bytes() == b"original"  # nosec B101
    replacement = changed.with_suffix(".new")
    replacement.write_bytes(b"new generation")
    replacement.replace(changed)
    assert purge(reopen()) == stats(1)  # nosec B101
    assert changed.read_bytes() == b"new generation"  # nosec B101


@pytest.mark.asyncio
async def test_delayed_history_delivery_cannot_clear_a_reused_output_id(reopen, monkeypatch):
    db = reopen()
    old_id, _ = seed(db)
    history_path = str(DatabasePaths.get_media_db_path(OWNER))
    with scheduler.managed_media_database("seed", db_path=history_path) as media:
        old_history = media.create_tts_history_entry(user_id=str(OWNER), output_id=old_id, text_hash="old")
    first_mark = Event()
    resume = Event()
    mark = MediaDatabase.mark_tts_history_artifacts_deleted_for_output

    def delay_first(media, **kwargs):
        if not first_mark.is_set():
            first_mark.set()
            assert resume.wait(15)  # nosec B101
        return mark(media, **kwargs)

    def sweep():
        import asyncio

        return asyncio.run(scheduler._purge_for_user(OWNER, True, 30))

    monkeypatch.setattr(MediaDatabase, "mark_tts_history_artifacts_deleted_for_output", delay_first)
    with ThreadPoolExecutor(max_workers=1) as workers:
        delayed = workers.submit(sweep)
        try:
            assert first_mark.wait(15)  # nosec B101
            assert purge(reopen(), delete_files=False) == stats(1)  # nosec B101
            new = db.create_output_artifact(
                type_="speech", title="new", format_="md", storage_path="new.md", retention_until=FUTURE
            )
            if db.backend_type == BackendType.SQLITE:
                assert new.id == old_id  # nosec B101
            with scheduler.managed_media_database("seed-new", db_path=history_path, initialize=False) as media:
                new_history = media.create_tts_history_entry(user_id=str(OWNER), output_id=new.id, text_hash="new")
        finally:
            resume.set()
        assert delayed.result(timeout=15) == (0, 1)  # nosec B101
    with scheduler.managed_media_database("read", db_path=history_path, initialize=False) as media:
        assert history_row(media, old_history)["output_id"] is None  # nosec B101
        assert history_row(media, new_history)["output_id"] == new.id  # nosec B101


def test_audiobook_quota_is_charged_back_once_even_when_final_delete_is_retried(reopen, monkeypatch):
    db = reopen()
    db.create_output_artifact(
        type_="audiobook_audio",
        title="book",
        format_="mp3",
        storage_path="book.mp3",
        retention_until=PAST,
        metadata_json='{"byte_size":12}',
    )
    db.set_audiobook_output_usage(20)
    execute = db.backend.execute

    def refuse(query, *args, **kwargs):
        if query.startswith("DELETE FROM outputs "):
            raise DatabaseError("deferred")
        return execute(query, *args, **kwargs)

    with monkeypatch.context() as faults:
        faults.setattr(db.backend, "execute", refuse)
        assert purge(db, delete_files=False) == stats()  # nosec B101
    assert db.get_audiobook_output_usage() == 8  # nosec B101
    assert purge(reopen()) == stats(1)  # nosec B101
    assert db.get_audiobook_output_usage() == 8  # nosec B101


@pytest.mark.asyncio
async def test_colocated_collections_and_media_can_complete_one_history_delivery(reopen, monkeypatch):
    from contextlib import contextmanager

    db = reopen()
    output_id, path = seed(db)
    # The native backend is shared exactly as in a deployment that colocates these tables.
    if db.backend_type == BackendType.SQLITE:
        location = db.backend.config.sqlite_path
    else:
        location = ":memory:"

    @contextmanager
    def media_context(*args, **kwargs):
        handle = MediaDatabase(location, client_id=str(OWNER), backend=db.backend)
        try:
            yield handle
        finally:
            handle.close_connection()

    with media_context() as media:
        if db.backend_type == BackendType.POSTGRESQL:
            # TASK-15721.1151 tracks INTEGER binds for BOOLEAN in the history writer. Seed the native
            # table through its real defaults to exercise cleanup independently of that writer.
            history_id = db.backend.execute(
                "INSERT INTO tts_history(user_id,output_id,created_at,text_hash) VALUES(?,?,CURRENT_TIMESTAMP,?) RETURNING id",
                (str(OWNER), output_id, "shared"),
            ).first["id"]
        else:
            history_id = media.create_tts_history_entry(user_id=str(OWNER), output_id=output_id, text_hash="shared")
    monkeypatch.setattr(scheduler, "managed_media_database", media_context)
    assert await scheduler._purge_for_user(OWNER, True, 30) == (1, 1)  # nosec B101
    assert not path.exists()  # nosec B101
    with media_context() as media:
        history = history_row(media, history_id)
    assert history["output_id"] is None and history["artifact_deleted_at"]  # nosec B101


@pytest.mark.parametrize("delete_a,delete_b", [(True, True), (False, True), (True, False)])
def test_concurrent_shared_path_cleanup_respects_both_admitted_options(reopen, monkeypatch, delete_a, delete_b):
    from threading import Barrier

    from tldw_Server_API.app.services import output_cleanup as cleanup

    db_a, db_b = reopen(), reopen()
    a, shared = seed(db_a, "first", path="same.md")
    b, _ = seed(db_b, "second", path="same.md")
    selected = Barrier(2)
    admitted = Barrier(2)
    finished_file = Barrier(2)
    keep_finished = Event()
    pending = cleanup.store.pending
    admit = cleanup.store.admit
    finish_file = cleanup.store.finish_file
    finish = cleanup.store.finish
    both_delete = delete_a and delete_b

    def scan_pending(db):
        rows = list(pending(db))
        selected.wait(15)
        return rows

    def wait_after_admission(*args, **kwargs):
        state = admit(*args, **kwargs)
        admitted.wait(15)
        return state

    def delay_file(*args, **kwargs):
        if not both_delete:
            # The other request finishes its keep and removes its row first.
            assert keep_finished.wait(15)  # nosec B101
        return finish_file(*args, **kwargs)

    def wait_before_remove(db, output_id, state):
        if both_delete:
            # Both physical-file decisions have completed. Neither row has been removed.
            finished_file.wait(15)
        won = finish(db, output_id, state)
        if (output_id == a and not delete_a) or (output_id == b and not delete_b):
            keep_finished.set()
        return won

    monkeypatch.setattr(cleanup.store, "pending", scan_pending)
    monkeypatch.setattr(cleanup.store, "admit", wait_after_admission)
    monkeypatch.setattr(cleanup.store, "finish_file", delay_file)
    monkeypatch.setattr(cleanup.store, "finish", wait_before_remove)

    def execute(db, output_id, delete_files):
        return cleanup.purge_candidates(
            db,
            {output_id: shared.name},
            now_iso="2026-01-01T00:00:00Z",
            grace_days=30,
            include_retention=True,
            delete_files=delete_files,
        )

    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(execute, db_a, a, delete_a), workers.submit(execute, db_b, b, delete_b)]
        results = [future.result(timeout=25) for future in futures]
    assert sum(r[0] for r in results) == 2  # nosec B101
    assert sum(r[1] for r in results) == int(both_delete)  # nosec B101
    assert shared.exists() is not both_delete  # nosec B101


@pytest.mark.parametrize("renew", [False, True])
def test_transient_identity_read_allows_safe_readmission_or_renewal(reopen, monkeypatch, renew):
    db = reopen()
    output_id, path = seed(db)
    from tldw_Server_API.app.services import output_cleanup as cleanup

    identity = cleanup._identity

    def temporarily_denied(file):
        if file == path:
            raise PermissionError("transient stat failure")
        return identity(file)

    with monkeypatch.context() as faults:
        faults.setattr(cleanup, "_identity", temporarily_denied)
        assert purge(db) == stats()  # nosec B101
    if renew:
        with client(reopen()) as http:
            assert http.patch(f"/api/v1/outputs/{output_id}", json={"retention_until": FUTURE}).status_code == 200  # nosec B101
    assert purge(reopen()) == (stats() if renew else stats(1, 1))  # nosec B101
    assert path.exists() is renew  # nosec B101


def test_existing_schema_upgrades_without_losing_output_or_keep_files(reopen, monkeypatch):
    db = reopen()
    output_id, path = seed(db, "legacy")
    with db.transaction() as conn:
        db.backend.execute("DROP INDEX idx_outputs_pending_purge", connection=conn)
        db.backend.execute("ALTER TABLE outputs DROP COLUMN purge_state", connection=conn)
        db.backend.execute("ALTER TABLE outputs DROP COLUMN purge_keep_identity", connection=conn)
    if db.backend_type == BackendType.POSTGRESQL:
        # A new migrator process starts with an empty in-process bootstrap memo.
        monkeypatch.setattr(CollectionsDatabase, "_bootstrapped_backend_targets", set())
    upgraded = reopen()
    assert upgraded.get_output_artifact(output_id).storage_path == path.name  # nosec B101
    assert purge(upgraded, delete_files=False) == stats(1)  # nosec B101
    assert path.read_bytes() == b"original"  # nosec B101


def _exit_before_final_delete(db_path, output_path):
    import os

    from tldw_Server_API.app.services import output_cleanup as cleanup

    pytest.MonkeyPatch().setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda owner: Path(output_path)))
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=db_path)
    )
    db = CollectionsDatabase.from_backend(OWNER, backend)
    cleanup.store.finish = lambda *args: os._exit(17)
    cleanup.purge_candidates(
        db,
        outputs_service.iter_outputs_to_purge(db, FUTURE, 30, True),
        now_iso=FUTURE,
        grace_days=30,
        include_retention=True,
        delete_files=True,
    )


def test_process_death_after_unlink_recovers_without_deleting_new_bytes(tmp_path, monkeypatch):
    import multiprocessing

    root = tmp_path / "files"
    root.mkdir()
    location = str(tmp_path / "owned.db")
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", lambda owner: root)
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=location)
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        db = CollectionsDatabase.from_backend(OWNER, backend)
        output_id, path = seed(db, "restart")
        process = multiprocessing.get_context("spawn").Process(
            target=_exit_before_final_delete, args=(location, str(root))
        )
        process.start()
        process.join(25)
        try:
            assert process.exitcode == 17  # nosec B101
        finally:
            if process.is_alive():
                process.terminate()
                process.join(5)
        assert not path.exists()  # nosec B101
        with pytest.raises(KeyError):
            db.get_output_artifact(output_id)
        path.write_bytes(b"new file")
        assert purge(db, delete_files=False, include_retention=False) == stats(1)  # nosec B101
        assert path.read_bytes() == b"new file"  # nosec B101
    finally:
        reset_managed_sqlite_backends(backends=[backend])


def test_shared_keep_applies_only_to_the_kept_file_generation(reopen):
    db = reopen()
    _, file = seed(db, "keep", path="same.md")
    survivor = db.create_output_artifact(
        type_="summary",
        title="later",
        format_="md",
        storage_path="same.md",
        retention_until=FUTURE,
    )
    assert purge(db, delete_files=False) == stats(1)  # nosec B101
    replacement = file.with_suffix(".new")
    replacement.write_bytes(b"later replacement")
    replacement.replace(file)
    with client(db) as http:
        assert http.patch(f"/api/v1/outputs/{survivor.id}", json={"retention_until": PAST}).status_code == 200  # nosec B101
    assert purge(reopen()) == stats(1, 1)  # nosec B101
    assert not file.exists()  # nosec B101


def test_new_generation_does_not_delegate_its_removal_to_an_older_file_identity(reopen, monkeypatch):
    from tldw_Server_API.app.services import output_cleanup as cleanup

    db = reopen()
    newer_owner = db.create_output_artifact(
        type_="summary",
        title="later",
        format_="md",
        storage_path="other.md",
        retention_until=FUTURE,
    )
    _, file = seed(db, "old", path="shared.md")

    def unavailable(*args, **kwargs):
        raise OSError("temporary file operation")

    with monkeypatch.context() as faults:
        faults.setattr(cleanup.store, "finish_file", unavailable)
        assert purge(db) == stats()  # nosec B101
        replacement = file.with_suffix(".new")
        replacement.write_bytes(b"replacement generation")
        replacement.replace(file)
        outputs_service.update_output_artifact_db(
            db,
            newer_owner.id,
            new_title=None,
            new_path=file.name,
            new_format=None,
            retention_until=PAST,
        )
        assert purge(db) == stats()  # nosec B101

    assert purge(reopen()) == stats(2, 1)  # nosec B101
    assert not file.exists()  # nosec B101


@pytest.mark.parametrize("renew", [False, True])
def test_unavailable_output_directory_leaves_the_original_cleanup_eligible(reopen, monkeypatch, renew):
    db = reopen()
    output_id, path = seed(db)

    def unavailable(owner):
        raise PermissionError("temporary output directory outage")

    with monkeypatch.context() as faults:
        faults.setattr(DatabasePaths, "get_user_outputs_dir", unavailable)
        assert purge(db) == stats()  # nosec B101
    assert db.get_output_artifact(output_id).id == output_id  # nosec B101
    if renew:
        with client(db) as http:
            assert http.patch(f"/api/v1/outputs/{output_id}", json={"retention_until": FUTURE}).status_code == 200  # nosec B101
    assert purge(reopen()) == (stats() if renew else stats(1, 1))  # nosec B101
    assert path.exists() is renew  # nosec B101


@pytest.mark.parametrize("same_entry", [False, True])
def test_case_variant_references_follow_the_file_identity(reopen, tmp_path, monkeypatch, same_entry):
    from tldw_Server_API.app.services import output_cleanup as cleanup

    db = reopen()
    first = db.create_output_artifact(
        type_="summary", title="first", format_="md", storage_path="Report.md", retention_until=PAST
    )
    second = db.create_output_artifact(
        type_="summary", title="second", format_="md", storage_path="report.md", retention_until=FUTURE
    )
    upper = tmp_path / "first-file"
    lower = upper if same_entry else tmp_path / "second-file"
    upper.write_bytes(b"first")
    if not same_entry:
        lower.write_bytes(b"second")
    # Model both volume semantics with real files on hosts using either default.
    monkeypatch.setattr(cleanup, "_file", lambda owner, stored: {"Report.md": upper, "report.md": lower}[stored])
    assert purge(db) == stats(1, int(not same_entry))  # nosec B101
    assert upper.exists() is same_entry  # nosec B101
    assert lower.read_bytes() == (b"first" if same_entry else b"second")  # nosec B101
    assert db.get_output_artifact(second.id).id != first.id  # nosec B101


@pytest.mark.parametrize("delete_files", [False, True])
def test_unverified_legacy_audiobook_size_preserves_its_quota_and_locator(reopen, tmp_path, delete_files):
    db = reopen()
    outside = tmp_path / "legacy-outside.mp3"
    outside.write_bytes(b"offlimits")
    book = db.create_output_artifact(
        type_="audiobook_audio", title="old", format_="mp3", storage_path="old.mp3", retention_until=PAST
    )
    db.backend.execute("UPDATE outputs SET storage_path=? WHERE id=?", (str(outside), book.id))
    db.set_audiobook_output_usage(27)
    assert purge(db, delete_files=delete_files) == stats()  # nosec B101
    assert db.get_output_artifact(book.id).id == book.id  # nosec B101
    assert db.get_audiobook_output_usage() == 27  # nosec B101
    db.backend.execute("UPDATE outputs SET metadata_json=? WHERE id=?", ('{"byte_size":9}', book.id))
    # Metadata-only cleanup can now reconcile the charge without accessing the external path.
    assert purge(reopen(), delete_files=False) == stats(1)  # nosec B101
    assert db.get_audiobook_output_usage() == 18 and outside.read_bytes() == b"offlimits"  # nosec B101


@pytest.mark.parametrize("delete_files", [False, True])
def test_missing_audiobook_file_without_byte_size_metadata_still_purges(reopen, delete_files):
    db = reopen()
    book = db.create_output_artifact(
        type_="audiobook_audio",
        title="missing-book",
        format_="mp3",
        storage_path="missing-book.mp3",
        retention_until=PAST,
    )
    db.set_audiobook_output_usage(27)
    assert purge(db, delete_files=delete_files) == stats(1)  # nosec B101
    with pytest.raises(KeyError):
        db.get_output_artifact(book.id, include_deleted=True)
    assert db.get_audiobook_output_usage() == 27  # nosec B101


@pytest.mark.asyncio
async def test_history_insert_during_delivery_keeps_the_original_row_recoverable(reopen, monkeypatch):
    db = reopen()
    output_id, path = seed(db)
    history_path = str(DatabasePaths.get_media_db_path(OWNER))
    with scheduler.managed_media_database("seed", db_path=history_path) as media:
        original = media.create_tts_history_entry(user_id=str(OWNER), output_id=output_id, text_hash="first")
    mark = MediaDatabase.mark_tts_history_artifacts_deleted_for_output
    late_ids = []

    def append_during_mark(media, **kwargs):
        late_ids.append(media.create_tts_history_entry(user_id=str(OWNER), output_id=output_id, text_hash="late"))
        return mark(media, **kwargs)

    with monkeypatch.context() as faults:
        faults.setattr(MediaDatabase, "mark_tts_history_artifacts_deleted_for_output", append_during_mark)
        assert await scheduler._purge_for_user(OWNER, True, 30) == (0, 1)  # nosec B101
    assert db.get_output_artifact(output_id, include_deleted=True).id == output_id  # nosec B101
    assert purge(reopen(), delete_files=False, include_retention=False) == stats(1)  # nosec B101
    with scheduler.managed_media_database("observe", db_path=history_path, initialize=False) as media:
        assert all(
            history_row(media, row)["output_id"] is None
            for row in (original, *late_ids)
        )  # nosec B101
    assert not path.exists()  # nosec B101


@pytest.mark.parametrize("entry", ["scheduled", "manual", "concurrent"])
def test_legacy_audiobook_retention_frees_exact_publication_capacity(reopen, entry):
    import asyncio
    from threading import Barrier

    from tldw_Server_API.app.core.Audiobooks.publication import (
        AudiobookArtifactQuota,
        AudiobookJobError,
        publish_audiobook_output,
    )

    db = reopen()
    root = DatabasePaths.get_user_outputs_dir(OWNER)
    for name, size, kind, expiry in (
        ("active", 7, "audiobook_audio", PAST), ("soft", 4, "audiobook_audio", PAST),
        ("other", 20, "speech", PAST), ("keep", 3, "audiobook_audio", None),
    ):
        (root / name).write_bytes(b"x" * size)
        row = db.create_output_artifact(type_=kind, title=name, format_="mp3", storage_path=name,
                                        metadata_json=None, retention_until=expiry)
        if name == "soft":
            soft_id = row.id
    assert db.recompute_audiobook_output_usage() == 14
    assert db.delete_output_artifact(soft_id)
    assert db.get_audiobook_output_usage() == 10

    def admit_next():
        (root / "next").write_bytes(b"1234567")
        return publish_audiobook_output(
            db, output_type="audiobook_audio", title="next", format_="mp3", storage_path="next",
            metadata_json=None, job_id=52, project_db_id=None, outputs_dir=root,
            quota_tracker=AudiobookArtifactQuota(10),
        )

    with pytest.raises(AudiobookJobError, match="audiobook_artifact_quota_exceeded"):
        admit_next()
    if entry == "concurrent":
        barrier = Barrier(2)

        def compete(mode):
            barrier.wait(timeout=10)
            if mode == "scheduled":
                return asyncio.run(scheduler._purge_for_user(OWNER, True, 30))[0]
            return purge(reopen())["removed"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            assert sum(pool.map(compete, ("scheduled", "manual"))) == 3
    elif entry == "manual":
        assert purge(db)["removed"] == 3
    else:
        assert asyncio.run(scheduler._purge_for_user(OWNER, True, 30))[0] == 3
    assert purge(db)["removed"] == 0
    assert (root / "keep").read_bytes() == b"xxx"
    assert not (root / "active").exists()
    assert db.get_audiobook_output_usage() == db.recompute_audiobook_output_usage() == 3
    admit_next()
    assert db.get_audiobook_output_usage() == db.recompute_audiobook_output_usage() == 10
