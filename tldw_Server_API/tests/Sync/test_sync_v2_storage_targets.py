"""Sync storage lookup must observe the store used by the authenticated service."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import sync
from tldw_Server_API.app.core.AuthNZ import settings as auth_settings
from tldw_Server_API.app.core.DB_Management.Sync_DB import SYNC_DB_FILENAME, SyncDatabase
from tldw_Server_API.app.core.Sync.v2 import factory
from tldw_Server_API.app.core.Sync.v2.server_origin import get_active_server_origin_sync_service_for_user


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("SYNC_V2_BLOB_STORE_PATH", str(tmp_path / "blobs"))
    monkeypatch.delenv("SYNC_V2_DATABASE_URL", raising=False)
    monkeypatch.delenv("SYNC_V2_SQLITE_PATH", raising=False)
    monkeypatch.setattr(auth_settings, "is_single_user_mode", lambda: True)
    caches = (
        factory._sync_v2_store_for_user, factory._chacha_notes_db_for_user,
        factory._sync_v2_blob_store_for_user, factory._personal_context_service_for_user,
    )
    for cached in caches:
        cached.cache_clear()
    yield tmp_path
    for cached in caches:
        cached.cache_clear()


def test_notes_owner_reads_probe_the_same_target_without_creation(isolated, monkeypatch):
    """Product admission must still work before the first Sync enrollment."""
    from tldw_Server_API.app.core.DB_Management.notes_deletion_home import require_owner_notes_reads

    monkeypatch.setenv("SYNC_V2_DATABASE_URL", "sqlite:///./custom.db")
    assert require_owner_notes_reads("411") is False
    assert not (isolated / "users" / "411").exists()


@pytest.mark.parametrize(
    ("variable", "value"),
    [("SYNC_V2_DATABASE_URL", "sqlite:///:memory:"), ("SYNC_V2_SQLITE_PATH", ":memory:")],
)
def test_memory_profile_and_server_origin_follow_published_store(isolated, monkeypatch, variable, value):
    monkeypatch.setenv(variable, value)
    owner = "411"
    app = FastAPI()
    app.include_router(sync.router, prefix="/api/v1/sync")
    app.dependency_overrides[sync.get_request_user] = lambda: SimpleNamespace(id=411, username="local")
    app.dependency_overrides[sync.check_rate_limit] = lambda: None
    before = factory._sync_v2_store_for_user.cache_info()
    assert not factory.sync_v2_storage_exists_for_user(owner)
    assert sync.get_sync_v2_profile_service(SimpleNamespace(id=411)) is None
    assert get_active_server_origin_sync_service_for_user(owner) is None
    assert factory._sync_v2_store_for_user.cache_info().currsize == before.currsize
    assert not (isolated / "users" / owner).exists()

    service = factory.sync_v2_service_for_user(owner)
    dataset = service.store.get_or_create_default_personal_dataset(owner)
    with TestClient(app) as client:
        response = client.get("/api/v1/sync/profile")
        assert response.status_code == 200, response.text
        assert response.json()["active_dataset_id"] == dataset.dataset_id
    assert get_active_server_origin_sync_service_for_user(owner).store is service.store

    # An equivalent spelling resolves to the same active memory store.
    monkeypatch.delenv(variable)
    alternate = "SYNC_V2_SQLITE_PATH" if variable == "SYNC_V2_DATABASE_URL" else "SYNC_V2_DATABASE_URL"
    monkeypatch.setenv(alternate, ":memory:" if alternate == "SYNC_V2_SQLITE_PATH" else "sqlite+pysqlite:///:memory:")
    assert factory.sync_v2_service_for_user(owner).store is service.store
    factory._sync_v2_store_for_user.cache_clear()
    assert not factory.sync_v2_storage_exists_for_user(owner)
    assert get_active_server_origin_sync_service_for_user(owner) is None
    assert service.store.get_dataset(dataset.dataset_id).dataset_id == dataset.dataset_id


@pytest.mark.parametrize("variant", ["default", "url-relative", "url-driver", "url-absolute", "path", "file-url", "empty-url", "memory-named-file"])
def test_file_probe_uses_the_initialized_path_without_creating_it(isolated, monkeypatch, variant):
    monkeypatch.chdir(isolated)
    default = isolated / "users" / "411" / SYNC_DB_FILENAME
    expected = default
    if variant in {"url-relative", "url-driver", "url-absolute", "file-url"}:
        expected = default.parent / "subdir" / "specific.db"
        url = {
            "url-relative": "sqlite:///./subdir/specific.db",
            "url-driver": "sqlite+pysqlite:///./subdir/specific.db",
            "url-absolute": "sqlite://" + str(expected),
            "file-url": expected.as_uri(),
        }[variant]
        monkeypatch.setenv("SYNC_V2_DATABASE_URL", url)
        monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(isolated / "ignored.db"))
    elif variant == "path":
        expected = isolated / "local.db"
        monkeypatch.setenv("SYNC_V2_SQLITE_PATH", "local.db")
    elif variant == "memory-named-file":
        expected = isolated / ":memory:"
        monkeypatch.setenv("SYNC_V2_SQLITE_PATH", "./:memory:")
    elif variant == "empty-url":
        monkeypatch.setenv("SYNC_V2_DATABASE_URL", "sqlite://")
    assert not factory.sync_v2_storage_exists_for_user("411")
    assert sync.get_sync_v2_profile_service(SimpleNamespace(id=411)) is None
    assert get_active_server_origin_sync_service_for_user("411") is None
    assert not expected.parent.exists() or expected.parent == isolated
    assert not expected.exists()
    db = SyncDatabase(user_id="411")
    assert Path(db.backend.config.sqlite_path).resolve() == expected
    assert expected.is_file()
    assert factory.sync_v2_storage_exists_for_user("411")
    assert not (isolated / "ignored.db").exists()


def test_live_memory_rows_survive_the_bootstrap_worker_exiting(isolated, monkeypatch):
    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", ":memory:")
    owner = "411"
    barrier = Barrier(2)

    def initialize():
        barrier.wait(timeout=15)
        return factory.sync_v2_service_for_user(owner).store

    with ThreadPoolExecutor(max_workers=2) as pool:
        stores = list(pool.map(lambda _: initialize(), range(2)))
        assert stores[0] is stores[1]
        dataset = pool.submit(stores[0].get_or_create_default_personal_dataset, owner).result()
    assert get_active_server_origin_sync_service_for_user(owner).store.get_dataset(dataset.dataset_id) is not None


def test_cold_probes_do_not_evict_entries_and_eviction_keeps_admitted_store(isolated, monkeypatch):
    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", ":memory:")
    owner = "411"
    store = factory.sync_v2_service_for_user(owner).store
    dataset = store.get_or_create_default_personal_dataset(owner)
    stats = factory._sync_v2_store_for_user.cache_info()
    for i in range(stats.maxsize + 1):
        assert not factory.sync_v2_storage_exists_for_user(str(500 + i))
    assert factory._sync_v2_store_for_user.cache_info() == stats

    compose = factory._service_from_store

    def evict_during_composition(user_id, admitted):
        # Exercise the real cache policy with lightweight unrelated stores.
        monkeypatch.setattr(factory, "SyncDatabase", lambda **kwargs: None)
        target = factory.sync_storage_target_for_user(user_id)
        for i in range(stats.maxsize):
            factory._sync_v2_store_for_user(str(500 + i), target)
        return compose(user_id, admitted)

    monkeypatch.setattr(factory, "_service_from_store", evict_during_composition)
    service = get_active_server_origin_sync_service_for_user(owner)
    assert service.store is store
    assert service.store.get_dataset(dataset.dataset_id) is not None
    assert not factory.sync_v2_storage_exists_for_user(owner)
    assert sync.get_sync_v2_profile_service(SimpleNamespace(id=411)) is None


def test_read_only_file_lookup_retains_the_probed_target(isolated, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.sync_storage_target import SyncStorageTarget

    first = isolated / "first.db"
    second = isolated / "never-created.db"
    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(first))
    store = factory.sync_v2_service_for_user("411").store
    dataset = store.get_or_create_default_personal_dataset("411")
    available = SyncStorageTarget.available

    def select_another_path_after_probe(target):
        result = available(target)
        monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(second))
        return result

    monkeypatch.setattr(SyncStorageTarget, "available", select_another_path_after_probe)
    service = get_active_server_origin_sync_service_for_user("411")
    assert service.store.get_dataset(dataset.dataset_id) is not None
    assert not second.exists()


@pytest.mark.parametrize("variable", ["SYNC_V2_DATABASE_URL", "SYNC_V2_SQLITE_PATH"])
@pytest.mark.parametrize("sharing", ["shared", "private"])
def test_named_memory_uri_respects_sharing_and_survives_worker_exit(isolated, monkeypatch, variable, sharing):
    import sqlite3
    from uuid import uuid4

    uri = f"file:sync_test_{uuid4().hex}?mode=memory&cache={sharing}"
    monkeypatch.setenv(variable, uri)

    def bootstrap():
        store = factory.sync_v2_service_for_user("411").store
        return store.get_or_create_default_personal_dataset("411").dataset_id

    with ThreadPoolExecutor(max_workers=1) as pool:
        dataset_id = pool.submit(bootstrap).result()
    service = get_active_server_origin_sync_service_for_user("411")
    assert service.store.get_dataset(dataset_id) is not None

    # An explicit shared URI admits independent native readers while private stays scoped to the store.
    connection = sqlite3.connect(uri, uri=True)
    try:
        has_table = connection.execute("SELECT 1 FROM sqlite_schema WHERE name='sync_datasets'").fetchone()
        assert bool(has_table) == (sharing == "shared")
    finally:
        connection.close()


def test_last_reference_releases_private_memory_store(isolated, monkeypatch):
    import gc
    import sqlite3

    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", ":memory:")
    # Service composition also registers a live Personal Context publication callback;
    # hold only the cached store here so deleting it really releases the last owner.
    store = factory._sync_v2_store_for_user("411", factory.sync_storage_target_for_user("411"))
    uri = store.db.backend.config.sqlite_path
    factory._sync_v2_store_for_user.cache_clear()
    assert store.get_or_create_default_personal_dataset("411").dataset_id
    del store
    gc.collect()

    connection = sqlite3.connect(uri, uri=True)
    try:
        assert connection.execute("SELECT 1 FROM sqlite_schema WHERE name='sync_datasets'").fetchone() is None
    finally:
        connection.close()


@pytest.mark.postgres
def test_postgres_url_still_wins_over_a_local_path(isolated, monkeypatch, pg_temp_db):
    local_path = isolated / "unused.db"
    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(local_path))
    monkeypatch.setenv("SYNC_V2_DATABASE_URL", pg_temp_db["dsn"])
    assert factory.sync_v2_storage_exists_for_user("411")
    service = factory.sync_v2_service_for_user("411")
    try:
        dataset = service.store.get_or_create_default_personal_dataset("411")
        assert get_active_server_origin_sync_service_for_user("411").store.get_dataset(dataset.dataset_id)
        assert not local_path.exists()
    finally:
        service.store.db.backend.get_pool().close_all()


def test_replacing_publication_callbacks_releases_previous_memory_database(isolated, monkeypatch):
    import gc
    import sqlite3
    import weakref

    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", ":memory:")
    old = factory.sync_v2_service_for_user("411")
    old_uri = old.store.db.backend.config.sqlite_path
    old_backend = weakref.ref(old.store.db.backend)
    factory._sync_v2_store_for_user.cache_clear()
    del old
    gc.collect()
    assert old_backend() is not None  # The installed publication callbacks still own this service.

    current = factory.sync_v2_service_for_user("411")
    assert current.store.db.backend.config.sqlite_path != old_uri
    gc.collect()
    assert old_backend() is None
    connection = sqlite3.connect(old_uri, uri=True)
    try:
        assert connection.execute("SELECT 1 FROM sqlite_schema WHERE name='sync_datasets'").fetchone() is None
    finally:
        connection.close()
