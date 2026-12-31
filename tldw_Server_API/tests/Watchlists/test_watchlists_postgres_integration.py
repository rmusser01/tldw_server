from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_full_fixtures"]


def _pg_backend(db_name: str) -> DatabaseBackend:
    """Follow the exact cluster and temporary database chosen by isolated_test_environment."""
    config = DatabaseConfig.from_env()
    if config.backend_type != BackendType.POSTGRESQL or config.pg_database != db_name:
        raise AssertionError("missing isolated PostgreSQL fixture")
    config.pg_sslmode = os.getenv("TEST_DB_SSLMODE", "prefer")
    return DatabaseBackendFactory.create_backend(config)


@pytest.fixture
def folder_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep Jobs in a separate temporary store when testing a PostgreSQL content database."""
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))


@pytest.mark.usefixtures("folder_jobs")
def test_monitor_restore_during_head_refresh(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Serialize a two-connection refresh with the restoration of a legacy monitor."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
    from tldw_Server_API.tests.Watchlists.test_folder_recovery import test_monitor_restore_serializes_with_refresh

    _, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase("124", backend=_pg_backend(db_name))
    backfill_reader(db, limit=1)
    test_monitor_restore_serializes_with_refresh(db, monkeypatch)


@pytest.mark.usefixtures("folder_jobs")
def test_smart_folder_upgrade_and_restore(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use only the isolated PostgreSQL fixture, with a separate disposable Collections store."""
    from tldw_Server_API.tests.Watchlists.test_folder_recovery import exercise_upgrade

    _, db_name = request.getfixturevalue("isolated_test_environment")
    exercise_upgrade(_pg_backend(db_name), tmp_path, monkeypatch)


@pytest.mark.usefixtures("folder_jobs")
def test_smart_folder_scale_and_replay(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise real PostgreSQL plans, 50,000 rows, restart, and bounded warm pages."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
    from tldw_Server_API.tests.Watchlists.test_folder_recovery import test_cancel_restart_and_rebuild_match_incremental

    _, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase("124", backend=_pg_backend(db_name))
    backfill_reader(db, limit=1)
    test_cancel_restart_and_rebuild_match_incremental(db, monkeypatch)


@pytest.mark.parametrize("single_update", ["0", "1"])
def test_smart_folder_owner_capacity(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, single_update: str
) -> None:
    """Exercise the worker admission transaction and the independent HTTP slot on real PostgreSQL."""
    import asyncio
    from uuid import uuid4

    from tldw_Server_API.app.core.DB_Management.folder_grants import GrantStore
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.tests.Watchlists.test_folder_recovery import test_worker_capacity_is_atomic_and_fair

    _, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase("124", backend=_pg_backend(db_name))
    monkeypatch.setenv("JOBS_DB_URL", os.environ["DATABASE_URL"])
    monkeypatch.setenv("JOBS_PG_SINGLE_UPDATE_ACQUIRE", single_update)
    assert JobManager(enforce_leases=True).backend == "postgres"
    asyncio.run(test_worker_capacity_is_atomic_and_fair(db))
    first = GrantStore(db, None)
    second = GrantStore(WatchlistsDatabase("124", backend=db.backend), None)
    a, b = uuid4(), uuid4()
    assert first.reserve_transport(a)
    assert not second.reserve_transport(b)
    first.release_transport(a)
    assert second.reserve_transport(b)
    first.release_transport(a)
    assert not first.reserve_transport(uuid4())
    second.release_transport(b)


@pytest.mark.parametrize("single_update", ["0", "1"])
def test_smart_folder_admission_skips_locked_expiry(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, single_update: str
) -> None:
    """Another owner's locked expired row must not consume a waiting worker's new lease."""
    from concurrent.futures import ThreadPoolExecutor
    from datetime import timedelta
    from typing import Any

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.tests.DB_Management._folder_rehearsal import delay_admission, locked_expired_job

    _, db_name = request.getfixturevalue("isolated_test_environment")
    _pg_backend(db_name)
    monkeypatch.setenv("JOBS_DB_URL", os.environ["DATABASE_URL"])
    monkeypatch.setenv("JOBS_PG_SINGLE_UPDATE_ACQUIRE", single_update)
    monkeypatch.setenv("JOBS_LEASE_MAX_SECONDS", "120")
    manager = JobManager(enforce_leases=True)
    assert manager.backend == "postgres"

    def acquire() -> dict[str, Any] | None:
        return manager.acquire_next_job(
            domain="smart_folders", queue="default", worker_id="waiting", lease_seconds=60, owner_limit=2
        )

    manager.create_job(domain="smart_folders", queue="default", job_type="scan", owner_user_id="124", payload={})
    expired = acquire()
    assert expired and expired["owner_user_id"] == "124"
    manager.create_job(domain="smart_folders", queue="default", job_type="scan", owner_user_id="125", payload={})
    with ThreadPoolExecutor(max_workers=1) as pool, locked_expired_job(manager, expired):
        observed, job = delay_admission(manager, pool, acquire)
        assert job and job["owner_user_id"] == "125"
        assert job["leased_until"] >= observed + timedelta(seconds=60)
        observed, renewed = delay_admission(
            manager,
            pool,
            lambda: manager.renew_job_lease(
                job["id"], worker_id=job["worker_id"], lease_id=job["lease_id"], seconds=90
            ),
        )
        assert renewed
        assert manager.get_job(job["id"])["leased_until"] >= observed + timedelta(seconds=90)


@pytest.mark.parametrize("single_update", ["0", "1"])
@pytest.mark.parametrize("expire", [False, True])
def test_smart_folder_blocked_renewal_allows_another_owner(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, single_update: str, expire: bool
) -> None:
    """Owner B can acquire and renew while owner A waits for its row, even if A later expires."""
    from concurrent.futures import ThreadPoolExecutor
    from typing import Any

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.tests.DB_Management._folder_rehearsal import blocked_renewal

    _, db_name = request.getfixturevalue("isolated_test_environment")
    _pg_backend(db_name)
    monkeypatch.setenv("JOBS_DB_URL", os.environ["DATABASE_URL"])
    monkeypatch.setenv("JOBS_PG_SINGLE_UPDATE_ACQUIRE", single_update)
    monkeypatch.setenv("JOBS_LEASE_MAX_SECONDS", "120")
    manager = JobManager(enforce_leases=True)
    assert manager.backend == "postgres"

    def acquire(worker: str) -> dict[str, Any] | None:
        return manager.acquire_next_job(
            domain="smart_folders", queue="default", worker_id=worker, lease_seconds=60, owner_limit=2
        )

    manager.create_job(domain="smart_folders", queue="default", job_type="scan", owner_user_id="124", payload={})
    first = acquire("first")
    assert first and first["owner_user_id"] == "124"
    manager.create_job(domain="smart_folders", queue="default", job_type="scan", owner_user_id="125", payload={})
    with ThreadPoolExecutor(max_workers=2) as pool:
        with blocked_renewal(manager, pool, first, expire=expire) as pending:
            other = pool.submit(acquire, "other").result(timeout=5)
            assert other and other["owner_user_id"] == "125"
            renewal = pool.submit(
                manager.renew_job_lease, other["id"], worker_id="other", lease_id=other["lease_id"], seconds=90
            )
            assert renewal.result(timeout=5)
            assert not pending.done()
        assert pending.result(timeout=5) is (not expire)


def test_smart_folder_owner_rotation(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two normal PostgreSQL consumers rotate eligible owners even as each completion releases a slot."""
    import asyncio

    from tldw_Server_API.tests.Watchlists.test_folder_recovery import test_worker_rotates_backlogged_owners

    _, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase("124", backend=_pg_backend(db_name))
    monkeypatch.setenv("JOBS_DB_URL", os.environ["DATABASE_URL"])
    asyncio.run(test_worker_rotates_backlogged_owners(db, 2))


@pytest.mark.usefixtures("folder_jobs")
def test_smart_folder_scope(request: pytest.FixtureRequest) -> None:
    """Use the repository PostgreSQL fixture for the same boundary and re-entry scenarios."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
    from tldw_Server_API.tests.Watchlists.test_folder_scope import (
        test_cutoffs_immutable_revisions_and_optimistic_save,
        test_empty_scope_is_not_global,
        test_rejoin_between_scans,
    )

    _, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase("1", backend=_pg_backend(db_name))
    backfill_reader(db, limit=1)
    test_empty_scope_is_not_global(db)
    test_rejoin_between_scans(db)
    test_cutoffs_immutable_revisions_and_optimistic_save(db)


@pytest.mark.usefixtures("folder_jobs")
def test_smart_folder_reader(request: pytest.FixtureRequest) -> None:
    """Check navigation, publication and a frozen page on the fixture's PostgreSQL store."""
    from uuid import uuid4

    from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import FolderSelectionRequest, ReadCommand
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
    from tldw_Server_API.app.core.Watchlists.folders import FolderService
    from tldw_Server_API.app.core.Watchlists.reading_sync import ReadingSync
    from tldw_Server_API.tests.Watchlists.test_folder_api import _selection, _topic

    _, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase("1", backend=_pg_backend(db_name))
    backfill_reader(db, limit=1)
    uid = _topic(db)
    folders = FolderService(db)
    first = folders.page(uid, None, True, 2)
    second = folders.page(uid, first.next_cursor, True, 2)
    assert len(first.groups) == 2 and len(second.groups) == 1
    sync = ReadingSync(db, CollectionsDatabase.from_backend(db.user_id, db.backend))
    target = FolderSelectionRequest.model_validate(_selection(uid, selection="page", page_token=first.page_token))
    snapshot = sync.freeze_folder(target)
    sync.apply(ReadCommand(operation_id=uuid4(), selection_id=snapshot.selection_id, action="read", folder_uid=uid))
    assert folders.summary(uid).unread == 1


@pytest.mark.usefixtures("folder_jobs")
def test_smart_folder_groups(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the same exact copies and one-hop decision against PostgreSQL."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
    from tldw_Server_API.tests.Watchlists.test_folder_groups import test_exact_group_uses_the_original_visible_copies

    _, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase("1", backend=_pg_backend(db_name))
    backfill_reader(db, limit=1)
    test_exact_group_uses_the_original_visible_copies(db, monkeypatch)


@pytest.mark.usefixtures("folder_jobs")
def test_smart_folder_jobs(request: pytest.FixtureRequest) -> None:
    """Exercise durable scope fencing against the PostgreSQL owner lock and a temporary Jobs store."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.tests.Watchlists.test_folder_jobs import test_rejoining_source_rejects_old_work

    _, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase("1", backend=_pg_backend(db_name))
    backfill_reader(db, limit=1)
    test_rejoining_source_rejects_old_work(db, JobManager(enforce_leases=True))


@pytest.mark.usefixtures("folder_jobs")
def test_smart_folder_grants(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the standard PostgreSQL fixture for pending, bound and revoked permissions."""
    from tldw_Server_API.app.api.v1.schemas.smart_folders import Scope
    from tldw_Server_API.app.core.DB_Management.smart_folders import FolderConflict
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
    from tldw_Server_API.app.core.Embeddings import simplified_config
    from tldw_Server_API.app.core.Watchlists import folder_embeddings
    from tldw_Server_API.app.core.Watchlists.folders import FolderService
    from tldw_Server_API.tests.Watchlists.test_folder_grants import ENDPOINT, _approval, _claim, _draft
    from tldw_Server_API.tests.Watchlists.test_folder_scan import _add
    from tldw_Server_API.tests.Watchlists.test_reader_identity import _source

    _, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase("1", backend=_pg_backend(db_name))
    backfill_reader(db, limit=1)
    monkeypatch.setenv("WATCHLISTS_SMART_FOLDER_USERS", db.user_id)
    provider = simplified_config.ProviderConfig(name="local", api_url=ENDPOINT, models=["tiny"], api_key="fixture")
    config = simplified_config.EmbeddingsConfig(providers=[provider])
    monkeypatch.setattr(simplified_config, "get_config", lambda: config)
    monkeypatch.setattr(folder_embeddings, "settings", {})
    # An empty batch needs no provider access. Exercise revocation with an eligible title.
    _add(db, _source(db, "news"), "private item")
    draft = _draft(Scope(mode="all"))
    uid = _approval(db, draft)
    service = FolderService(db)
    folder = service.save(draft, None, grant_uid=uid)
    assert service.summary(folder.uid).grant_uid == uid
    claim = _claim(db)
    folder_embeddings.FolderPermissions(db).revoke(uid)
    assert service.summary(folder.uid).grant_uid is None
    with pytest.raises(FolderConflict, match="folder_permission_required"):
        claim.batch()


@pytest.mark.usefixtures("folder_jobs")
def test_smart_folder_semantics(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Persist the same direct cluster and independent read through the PostgreSQL backend."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
    from tldw_Server_API.tests.Watchlists.test_folder_semantics import test_similarity_is_not_read_equivalence

    _, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase("1", backend=_pg_backend(db_name))
    backfill_reader(db, limit=1)
    monkeypatch.setenv("WATCHLISTS_SMART_FOLDER_USERS", db.user_id)
    test_similarity_is_not_read_equivalence(db, monkeypatch)


@pytest.mark.usefixtures("folder_jobs")
def test_smart_folder_filing(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise overlap, explicit protection and duplicate undo on the repository PostgreSQL fixture."""
    from uuid import UUID

    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.Watchlists import delivery
    from tldw_Server_API.tests.Watchlists.test_folder_filing import test_overlapping_filings_protect_newer_manual_unread
    from tldw_Server_API.tests.Watchlists.test_reader_delivery import _feed

    _, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase("1", backend=_pg_backend(db_name))
    collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
    monkeypatch.setenv("WATCHLISTS_SMART_FOLDER_USERS", db.user_id)
    monkeypatch.setattr(delivery, "_direct_default", lambda owner: False)
    feed = _feed(db, "first")
    service = delivery.DeliveryService(db, collections)
    assert service.migrate()
    test_overlapping_filings_protect_newer_manual_unread((db, collections, service, UUID(feed.uid)))


@pytest.mark.usefixtures("folder_jobs")
def test_smart_folder_exceptions(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify targeted restoration, scope, optimistic versions and exact copies on PostgreSQL."""
    from uuid import UUID

    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.Watchlists import delivery
    from tldw_Server_API.tests.Watchlists.test_folder_exceptions import test_group_and_targeted_corrections
    from tldw_Server_API.tests.Watchlists.test_reader_delivery import _feed

    _, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase("1", backend=_pg_backend(db_name))
    collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
    monkeypatch.setenv("WATCHLISTS_SMART_FOLDER_USERS", db.user_id)
    monkeypatch.setattr(delivery, "_direct_default", lambda owner: False)
    feed = _feed(db, "first")
    service = delivery.DeliveryService(db, collections)
    assert service.migrate()
    test_group_and_targeted_corrections((db, collections, service, UUID(feed.uid)))


@pytest.mark.usefixtures("folder_jobs")
def test_smart_folder_scan(request: pytest.FixtureRequest) -> None:
    """Exercise preview, publication and changes to arrival metadata on the fixture database."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
    from tldw_Server_API.tests.Watchlists.test_folder_scan import (
        test_preview_matches_incremental_and_rebuild,
        test_targeted_restore_and_late_metadata,
    )

    _, db_name = request.getfixturevalue("isolated_test_environment")
    backend = _pg_backend(db_name)
    for owner, scenario in (
        ("1", test_preview_matches_incremental_and_rebuild),
        ("2", test_targeted_restore_and_late_metadata),
    ):
        db = WatchlistsDatabase(owner, backend=backend)
        backfill_reader(db, limit=1)
        scenario(db)


@pytest.mark.parametrize("delete_group", [False, True])
def test_concurrent_source_group_replacements(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, delete_group: bool
) -> None:
    """Competing replacements and group deletion must serialize without merging or deadlocking."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, local
    from typing import Any

    from tldw_Server_API.tests.Watchlists.test_reader_identity import _source

    _, db_name = request.getfixturevalue("isolated_test_environment")
    backend = _pg_backend(db_name)
    db = WatchlistsDatabase("1", backend=backend)
    source = _source(db, "group-replacements")
    groups = [db.create_group(f"Group {index}", None, None).id for index in range(4)]
    choices = [groups[:2], groups[2:]]
    assert db.get_source_group_ids(source.id) == []
    if delete_group:
        db.set_source_groups(source.id, choices[0])
    execute = backend.execute
    ready = Barrier(2)
    worker = local()
    connections = []

    def overlap(query: str, params: Any = None, connection: Any = None) -> Any:
        """Start together at the owner lock, or after both empty deletes on the unguarded path."""
        if connection is not None and not getattr(worker, "started", False):
            if "watchlist_reader_owners" in query or "INSERT INTO source_groups" in query:
                worker.started = True
                connections.append(connection)
                ready.wait(timeout=10)
        return execute(query, params, connection=connection)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        patch.setattr(backend, "execute", overlap)
        if delete_group:
            deletion = pool.submit(db.delete_group, groups[0])
            replacement = pool.submit(db.set_source_groups, source.id, choices[1])
            assert deletion.result(timeout=20)
            assert replacement.result(timeout=20) == choices[1]
        else:
            futures = [pool.submit(db.set_source_groups, source.id, choice) for choice in choices]
            assert [future.result(timeout=20) for future in futures] == choices
    assert len(connections) == 2 and connections[0] is not connections[1]
    assert db.get_source_group_ids(source.id) in (choices[1:] if delete_group else choices)


def test_concurrent_push_poll_registration(request: pytest.FixtureRequest) -> None:
    """A push and poll on independent connections create exactly one occurrence."""
    from concurrent.futures import ThreadPoolExecutor
    from uuid import UUID

    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService
    from tldw_Server_API.tests.Watchlists.test_reader_delivery import ARTICLE, _feed, _monitor

    _, db_name = request.getfixturevalue("isolated_test_environment")
    backend = _pg_backend(db_name)
    db = WatchlistsDatabase("1", backend=backend)
    collections = CollectionsDatabase.from_backend(db.user_id, backend)
    service = DeliveryService(db, collections)
    feed = _feed(db, "concurrent")
    job = _monitor(db, feed, "reader", "include")
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [
            pool.submit(service.register, UUID(feed.uid), ARTICLE, monitor_uid=monitor)
            for monitor in (None, UUID(job.uid))
        ]
    assert results[0].result() is not None
    assert results[0].result() == results[1].result()
    assert db.list_items(source_id=feed.id)[1] == 1


def test_cutover_replays_late_insert_and_legacy_review(request: pytest.FixtureRequest) -> None:
    """Verify the owner cutover against the isolated PostgreSQL database."""
    from tldw_Server_API.tests.Watchlists.test_reader_identity import exercise_cutover

    _, db_name = request.getfixturevalue("isolated_test_environment")
    exercise_cutover(WatchlistsDatabase(user_id="1", backend=_pg_backend(db_name)))


def test_cutover_fences_concurrent_legacy_writers(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use independent connections during the final PostgreSQL handoff."""
    from tldw_Server_API.tests.Watchlists.test_reader_identity import exercise_handoff

    _, db_name = request.getfixturevalue("isolated_test_environment")
    exercise_handoff(WatchlistsDatabase(user_id="1", backend=_pg_backend(db_name)), monkeypatch)


def test_watchlists_postgres_round_trip(request: pytest.FixtureRequest):
    _client, db_name = request.getfixturevalue("isolated_test_environment")  # type: ignore[assignment]

    backend = _pg_backend(db_name)
    db = WatchlistsDatabase(user_id="1", backend=backend)

    source = db.create_source(
        name="Example Feed",
        url="https://example.com/rss",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=["news"],
    )
    assert source.id > 0

    group = db.create_group(name="Default", description=None, parent_group_id=None)
    assert group.id > 0

    job = db.create_job(
        name="Daily Watch",
        description=None,
        scope_json=json.dumps({"source_ids": [source.id]}),
        schedule_expr="0 * * * *",
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=1000,
        retry_policy_json=None,
        output_prefs_json=None,
        job_filters_json=None,
    )
    assert job.id > 0

    run = db.create_run(job.id, status="queued")
    assert run.id > 0

    # Both production adapters use this Media target. Check both row locks and a
    # stale retry across separate facade instances against PostgreSQL.
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import mirror_audio_projection

    outputs = CollectionsDatabase.from_backend(user_id="1", backend=backend)
    output = outputs.create_output_artifact(
        run_id=run.id, type_="briefing_markdown", title="Daily", format_="md", storage_path="daily.md",
        metadata_json=json.dumps({"audio_request_id": "A", "delivery": "sent"}),
    )
    captured = db.update_run(run.id, stats_json=json.dumps({"audio_request_id": "A"}))
    graph = {"run_id": run.id, "audio_request_id": "A", "status": "running"}
    db.update_run(run.id, stats_json=json.dumps({"audio_request_id": "A", "count": 3}))
    assert mirror_audio_projection(db, outputs, captured, graph, user_id=1)
    assert json.loads(db.get_run(run.id).stats_json)["count"] == 3
    mirrored = outputs.get_output_artifact(output.id).metadata_json
    assert json.loads(mirrored)["audio"] == graph
    assert json.loads(mirrored)["delivery"] == "sent"
    db.update_run(run.id, stats_json=json.dumps({"audio_request_id": "B"}))
    assert not mirror_audio_projection(db, outputs, captured, graph, user_id=1)
    assert outputs.get_output_artifact(output.id).metadata_json == mirrored

    item = db.record_scraped_item(
        run_id=run.id,
        job_id=job.id,
        source_id=source.id,
        media_id=None,
        media_uuid=None,
        url="https://example.com/post",
        title="Example Post",
        summary="Summary",
        published_at=None,
        tags=["news"],
        status="new",
    )
    assert item.id > 0


def test_watchlists_postgres_output_preset_name_races(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    _client, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase(user_id="1", backend=_pg_backend(db_name))
    existing = db.create_output_preset(name="Daily newsletter", is_default=True)
    other = db.create_output_preset(name="Other preset")
    check_name = db._check_output_preset_name_available
    skip_preflight = True

    def race_check(**kwargs):
        nonlocal skip_preflight
        if skip_preflight:
            skip_preflight = False
            return
        check_name(**kwargs)

    monkeypatch.setattr(db, "_check_output_preset_name_available", race_check)
    with pytest.raises(ValueError, match="^output_preset_name_exists$") as created:
        db.create_output_preset(name="daily newsletter", is_default=True)
    assert str(created.value.__cause__) == "PostgreSQL query execution failed"
    assert int(db.get_output_preset(preset_id=int(existing.id)).is_default) == 1

    skip_preflight = True
    with pytest.raises(ValueError, match="^output_preset_name_exists$") as updated:
        db.update_output_preset(
            preset_id=int(other.id), fields={"name": str(existing.name).upper(), "is_default": True}
        )
    assert str(updated.value.__cause__) == "PostgreSQL query execution failed"
    assert int(db.get_output_preset(preset_id=int(existing.id)).is_default) == 1


def test_watchlists_postgres_output_prefs_round_trip(request: pytest.FixtureRequest):
    _client, db_name = request.getfixturevalue("isolated_test_environment")  # type: ignore[assignment]

    backend = _pg_backend(db_name)
    db = WatchlistsDatabase(user_id="1", backend=backend)

    source = db.create_source(
        name="Prefs Feed",
        url="https://example.com/prefs-rss",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=["prefs"],
    )

    output_prefs = {
        "template": {
            "default_name": "newsletter_html",
            "default_format": "html",
            "default_version": 2,
        },
        "retention": {
            "default_seconds": 3600,
            "temporary_seconds": 600,
        },
        "deliveries": {
            "email": {
                "enabled": True,
                "body_format": "html",
            }
        },
    }

    job = db.create_job(
        name="Prefs Job",
        description=None,
        scope_json=json.dumps({"source_ids": [source.id]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=500,
        retry_policy_json=None,
        output_prefs_json=json.dumps(output_prefs),
        job_filters_json=None,
    )

    fetched = db.get_job(job.id)
    assert fetched.id == job.id
    parsed = json.loads(fetched.output_prefs_json or "{}")
    assert parsed.get("template", {}).get("default_name") == "newsletter_html"
    assert parsed.get("template", {}).get("default_format") == "html"
    assert parsed.get("template", {}).get("default_version") == 2
    assert parsed.get("retention", {}).get("default_seconds") == 3600
    assert parsed.get("retention", {}).get("temporary_seconds") == 600
    assert parsed.get("deliveries", {}).get("email", {}).get("enabled") is True


def test_watchlists_postgres_job_filters_round_trip(request: pytest.FixtureRequest):
    _client, db_name = request.getfixturevalue("isolated_test_environment")  # type: ignore[assignment]

    backend = _pg_backend(db_name)
    db = WatchlistsDatabase(user_id="1", backend=backend)

    source = db.create_source(
        name="Filters Feed",
        url="https://example.com/filters-rss",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=["filters"],
    )

    job = db.create_job(
        name="Filters Job",
        description=None,
        scope_json=json.dumps({"source_ids": [source.id]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=750,
        retry_policy_json=None,
        output_prefs_json=None,
        job_filters_json=None,
    )

    filters_payload = {
        "filters": [
            {
                "type": "keyword",
                "action": "include",
                "priority": 100,
                "is_active": True,
                "value": {"keywords": ["ai", "ml"], "match": "any", "field": "title"},
            },
            {
                "type": "regex",
                "action": "exclude",
                "priority": 90,
                "is_active": True,
                "value": {"pattern": "(?i)rumor", "field": "title", "flags": "i"},
            },
        ]
    }

    updated = db.set_job_filters(job.id, filters_payload)
    assert updated.id == job.id
    parsed = db.get_job_filters(job.id)
    assert len(parsed.get("filters", [])) == 2
    assert parsed["filters"][0]["type"] == "keyword"
    assert parsed["filters"][0]["priority"] == 100
    assert parsed["filters"][1]["type"] == "regex"
    assert parsed["filters"][1]["action"] == "exclude"


def test_watchlists_postgres_seen_state_round_trip(request: pytest.FixtureRequest):
    _client, db_name = request.getfixturevalue("isolated_test_environment")  # type: ignore[assignment]

    backend = _pg_backend(db_name)
    db = WatchlistsDatabase(user_id="1", backend=backend)

    source = db.create_source(
        name="Seen Feed",
        url="https://example.com/seen-rss",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=["seen"],
    )

    key = "seen-key-1"
    assert db.has_seen_item(source.id, key) is False
    db.mark_seen_item(source.id, key, etag="etag-1")
    assert db.has_seen_item(source.id, key) is True

    # Upsert should keep row cardinality stable while refreshing latest_seen_at.
    db.mark_seen_item(source.id, key, last_modified="Mon, 01 Jan 2024 00:00:00 GMT")
    stats = db.get_seen_item_stats(source.id)
    assert int(stats.get("seen_count") or 0) == 1
    keys = db.list_seen_item_keys(source.id, limit=10)
    assert key in keys

    cleared = db.clear_seen_items(source.id)
    assert cleared == 1
    stats_after = db.get_seen_item_stats(source.id)
    assert int(stats_after.get("seen_count") or 0) == 0


def test_watchlists_postgres_briefing_occurrence_round_trip(request: pytest.FixtureRequest):
    _client, db_name = request.getfixturevalue("isolated_test_environment")  # type: ignore[assignment]

    backend = _pg_backend(db_name)
    owner = WatchlistsDatabase(user_id="1", backend=backend)
    outsider = WatchlistsDatabase(user_id="2", backend=backend)
    job = owner.create_job(
        name="Briefing occurrence job",
        description=None,
        scope_json=json.dumps({}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=None,
        output_prefs_json=None,
        job_filters_json=None,
    )
    run = owner.create_run(int(job.id), status="finished")
    occurrence = owner.create_or_get_briefing_occurrence(
        run_id=int(run.id),
        occurrence_key="postgres:briefing:round-trip",
        contract_json='{"version":1}',
    )

    assert owner.get_briefing_occurrence(int(occurrence.id)).id == occurrence.id
    updated = owner.update_briefing_occurrence(
        int(occurrence.id),
        artifact_status="ready",
        delivery_status="unknown",
        output_id=901,
        audio_task_id="audio-123",
        delivery_task_id="delivery-456",
        selected_count=2,
        omitted_count=1,
    )
    assert updated.artifact_status == "ready"
    assert updated.delivery_status == "unknown"
    cleared = owner.update_briefing_occurrence(
        int(occurrence.id),
        output_id=None,
        audio_task_id=None,
        delivery_task_id=None,
    )
    assert (cleared.output_id, cleared.audio_task_id, cleared.delivery_task_id) == (None, None, None)
    with pytest.raises(KeyError, match="briefing_occurrence_not_found"):
        outsider.get_briefing_occurrence(int(occurrence.id))
    with pytest.raises(KeyError, match="briefing_occurrence_not_found"):
        outsider.update_briefing_occurrence(int(occurrence.id), artifact_status="failed")

    race_run = owner.create_run(int(job.id), status="finished")
    barrier = Barrier(4)

    def create_same_occurrence() -> int:
        barrier.wait()
        row = owner.create_or_get_briefing_occurrence(
            run_id=int(race_run.id),
            occurrence_key="postgres:briefing:race",
            contract_json='{"version":1}',
        )
        return int(row.id)

    with ThreadPoolExecutor(max_workers=4) as pool:
        occurrence_ids = list(pool.map(lambda _: create_same_occurrence(), range(4)))

    assert len(set(occurrence_ids)) == 1

    attempt_barrier = Barrier(4)

    def claim_same_attempt() -> int:
        attempt_barrier.wait()
        return int(
            owner.claim_briefing_attempt(
                occurrence_id=occurrence_ids[0],
                artifact_version=1,
                adapter="email",
            ).id
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        attempt_ids = list(pool.map(lambda _: claim_same_attempt(), range(4)))

    assert len(set(attempt_ids)) == 1
    queued = owner.transition_briefing_attempt(
        attempt_ids[0],
        expected_states={"intent"},
        state="queued",
        scheduler_task_id="pg-task",
    )
    stale = owner.transition_briefing_attempt(
        attempt_ids[0],
        expected_states={"intent"},
        state="queued",
        scheduler_task_id="stale-task",
    )
    assert queued is not None and queued.scheduler_task_id == "pg-task"
    assert stale is None
    finalized = owner.finalize_briefing_attempt(
        attempt_ids[0],
        expected_states={"queued"},
        state="successful",
        stage_updates={
            "deliver:email": {
                "status": "ready",
                "outcome": "successful",
                "attempt_count": 1,
            }
        },
        delivery_status="delivered",
    )
    assert finalized is not None and finalized.delivery_status == "delivered"
    assert owner.get_briefing_attempt(attempt_ids[0]).state == "successful"


def test_watchlists_postgres_summaries(request: pytest.FixtureRequest):
    from tldw_Server_API.tests.Watchlists.test_watchlist_summaries import expected, seed

    _client, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase(user_id="1", backend=_pg_backend(db_name))
    ids = seed(db)

    assert db.get_watchlist_summaries(list(ids)) == expected(*ids)


def test_watchlists_postgres_labels_paused_feeds(request: pytest.FixtureRequest):
    _client, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase(user_id="1", backend=_pg_backend(db_name))
    source = db.create_source(
        name="Gone", url="https://example.com/gone", source_type="rss", active=True, settings_json=None, tags=[]
    )
    db.update_source_scrape_meta(source.id, status="error:404", consec_errors=10, active=0)

    db._label_auto_paused_sources()

    assert db.get_source(source.id).status == "paused:404"
    assert db.update_source(source.id, {"active": True}).consec_errors == 0


def test_watchlists_postgres_counts_articles_once(request: pytest.FixtureRequest):
    from tldw_Server_API.tests.Watchlists.test_watchlist_unread_counts import CHECKS, Feed, unread

    _client, db_name = request.getfixturevalue("isolated_test_environment")
    for user, check in enumerate(CHECKS, start=1):
        check(Feed(WatchlistsDatabase(user_id=str(user), backend=_pg_backend(db_name))))
    feed = Feed(WatchlistsDatabase(user_id="9", backend=_pg_backend(db_name)))
    feed.run(("x" * 3000 + "1", "ingested"), ("x" * 3000 + "2", "ingested"))
    assert unread(feed) == 2


def test_postgres_shared_reader_commit(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Apply a three-copy selection to the same PostgreSQL transaction."""
    from uuid import uuid4

    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.Watchlists.reader_state import SelectionIntent
    from tldw_Server_API.app.core.Watchlists.reading_sync import ReadingSync
    from tldw_Server_API.tests.Watchlists.test_reader_sync import three_copies

    _, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase("1", backend=_pg_backend(db_name))
    collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
    _, _, ids, article = three_copies(db, collections, monkeypatch)
    sync = ReadingSync(db, collections)
    snapshot = sync.freeze(SelectionIntent(action="read", origin="source"), ids[:2])
    sync.apply_linked(snapshot, True, uuid4())
    assert {row.uid for row in db.list_items(is_read=True)[0]} == {str(uid) for uid in ids[:2]}
    assert collections.get_content_item(article.id).read_version == 1


@pytest.mark.usefixtures("folder_jobs")
def test_pre_reader_owner_reconciliation(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the populated pre-reader upgrade through the repository's PostgreSQL fixture."""
    from tldw_Server_API.app.api.v1.schemas.watchlist_upgrade import GroupDecision, HistoryDecision
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader, reader_ready
    from tldw_Server_API.app.core.DB_Management.watchlist_upgrade import inventory, reconcile
    from tldw_Server_API.tests.Watchlists.test_reader_upgrade import pre_reader

    _, db_name = request.getfixturevalue("isolated_test_environment")
    db = pre_reader(_pg_backend(db_name), monkeypatch)
    assert backfill_reader(db, limit=20) == 1
    assert backfill_reader(db, limit=20) == 0 and not reader_ready(db)
    pair = inventory(db).groups[0]
    reconcile(db, GroupDecision(decision="bind", source_uid=pair.source_uid, group_uid=pair.group_uid))
    reconcile(db, HistoryDecision(decision="acknowledge_history", count=1))
    assert backfill_reader(db, limit=20) == 0 and reader_ready(db)
    assert db.list_sources_by_group_ids([2])[0].id == 1
