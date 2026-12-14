"""Transient publication must remain explicit, bounded and revocable."""

import asyncio
import hashlib
import sys
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import anyio
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchError


@pytest.fixture
async def staging(tmp_path):
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.settings import Settings
    from tldw_Server_API.app.core.DB_Management.image_search_staging import StagingDAL
    from tldw_Server_API.app.core.Image_Search.staging import StagingService
    from tldw_Server_API.app.core.Storage.filesystem_storage import FileSystemStorage

    pool = DatabasePool(Settings(DATABASE_URL=f"sqlite:///{tmp_path / 'auth.db'}"))
    await pool.initialize()
    dal = StagingDAL(pool)
    now = [datetime.now(timezone.utc)]
    storage = FileSystemStorage(tmp_path / "blobs")
    service = StagingService(storage, dal, "https://example.org", "single_worker", 10, "staged", clock=lambda: now[0])
    yield service, dal, storage, now
    await pool.close()


async def test_sqlite_staging_migration_seeds_the_quota_lock(staging):
    _, dal, _, _ = staging
    await dal.validate_schema()
    await dal.pool.execute("DELETE FROM image_search_staging_quota_lock WHERE id = 1")

    with pytest.raises(ValueError, match="quota lock is unavailable"):
        await dal.validate_schema()


def inputs():
    from tldw_Server_API.app.core.Image_Search.contracts import BackendConfig, ResolvedImage, SearchContext

    async def allow(url):
        return "allow"

    config = BackendConfig(
        provider="custom_http",
        base_url="https://backend.example.org",
        self_hosted=True,
        forwards_externally=False,
        allow_private_images=True,
        allowed_user_ids=["alice"],
        operations=["sources"],
        input_limits={"image_url": {"max_image_bytes": 100, "max_image_pixels": 100, "mime_types": ["image/png"]}},
    )
    return (
        ResolvedImage(b"image", "image/png", 1, 1, None),
        SearchContext("alice", frozenset(), "call-1", allow),
        config,
    )


@pytest.mark.parametrize("policy", ["disabled", "direct"])
def test_direct_submission_permission_is_not_publication_permission(policy):
    from tldw_Server_API.app.core.Image_Search.staging import require_staging_permission

    with pytest.raises(ImageSearchError) as raised:
        require_staging_permission(policy)
    assert raised.value.reason_code == "private_submission_denied"


@pytest.mark.parametrize("policy", ["disabled", "direct"])
async def test_create_denies_publication_before_storage(staging, policy):
    service, dal, storage, now = staging
    service.private_submission = policy
    with pytest.raises(ImageSearchError, match="Public staging is disabled"):
        await service.create(*inputs())
    assert not storage.base_path.exists()


@pytest.mark.parametrize(
    "base_url",
    [
        "http://example.org",
        "http://example.org/prefix/",
        "https://example.org?key=value",
        "https://example.org#fragment",
    ],
)
async def test_invalid_publication_base_url_rejected_before_reservation_or_write(staging, base_url):
    from tldw_Server_API.app.core.Image_Search.staging import StagingService

    _, dal, storage, now = staging
    with pytest.raises(ImageSearchError) as exc:
        StagingService(storage, dal, base_url, private_submission="staged")
    assert exc.value.reason_code == "staging_unavailable"
    assert await dal.expired_records(now[0] + timedelta(minutes=11)) == []
    assert not storage.base_path.exists()


async def test_https_publication_preserves_configured_base_path(staging):
    from tldw_Server_API.app.core.Image_Search.staging import StagingService

    _, dal, storage, _ = staging
    service = StagingService(storage, dal, "https://example.org/prefix/", private_submission="staged")
    staged = await service.create(*inputs())
    assert staged.url == f"https://example.org/prefix/api/v1/research/image-staging/{staged.token}"
    assert await service.read(staged.token) == (b"image", "image/png")
    await service.revoke(staged.token)


def test_public_image_source_contract_still_accepts_http():
    from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchRequest

    request = ImageSearchRequest.model_validate({"image_url": "http://example.org/image.png"})
    assert request.image_url == "http://example.org/image.png"


async def test_cross_instance_reads_revocation_and_original_unchanged(staging):
    from tldw_Server_API.app.core.Image_Search.staging import StagingService

    a, dal, storage, now = staging
    original = await storage.store("alice", 123, "original.png", b"original")
    b = StagingService(storage, dal, "https://example.org", "single_worker", 10, "staged", clock=lambda: now[0])
    staged = await a.create(*inputs())
    assert staged.expires_at == now[0] + timedelta(minutes=10)
    assert len(staged.token) >= 43
    assert await b.read(staged.token) == (b"image", "image/png")
    assert await b.read(staged.token) == (b"image", "image/png")
    await a.revoke(staged.token)
    with pytest.raises(ImageSearchError) as revoked:
        await b.read(staged.token)
    with pytest.raises(ImageSearchError) as missing:
        await b.read("missing")
    assert (revoked.value.reason_code, str(revoked.value)) == (missing.value.reason_code, str(missing.value))
    assert (await storage.retrieve(original)).read() == b"original"


async def test_expiry_and_concurrent_sweep(staging):
    service, dal, storage, now = staging
    staged = await service.create(*inputs())
    now[0] = staged.expires_at
    with pytest.raises(ImageSearchError) as exc:
        await service.read(staged.token)
    assert exc.value.reason_code == "staging_not_found"
    await asyncio.gather(service.sweep(now[0]), service.sweep(now[0]))
    assert await dal.expired_records(now[0]) == []


async def test_atomic_quota_counts_failed_deletions(staging, monkeypatch):
    service, dal, storage, now = staging
    results = await asyncio.gather(*(service.create(*inputs()) for _ in range(4)), return_exceptions=True)
    assert sum(not isinstance(item, BaseException) for item in results) == 2
    tokens = [item.token for item in results if not isinstance(item, BaseException)]
    delete = storage.delete_transient

    async def broken(key):
        raise OSError("secret raw token")

    monkeypatch.setattr(storage, "delete_transient", broken)
    with pytest.raises(ImageSearchError):
        await service.revoke(tokens[0])
    with pytest.raises(ImageSearchError) as exc:
        await service.read(tokens[0])
    assert exc.value.reason_code == "staging_not_found"
    with pytest.raises(ImageSearchError) as exc:
        await service.create(*inputs())
    assert exc.value.reason_code == "staging_quota_exceeded"
    monkeypatch.setattr(storage, "delete_transient", delete)
    assert await service.sweep(now[0]) == 1
    assert await service.create(*inputs())


@pytest.mark.parametrize("change", ["grant", "private", "url"])
async def test_independent_recipient_gates(staging, change):
    service, _, storage, _ = staging
    image, context, config = inputs()
    if change == "grant":
        config.allowed_user_ids = []
    elif change == "private":
        config.allow_private_images = False
    else:
        config.input_limits = {"image_base64": config.input_limits["image_url"]}
    with pytest.raises(ImageSearchError):
        await service.create(image, context, config)
    assert not storage.base_path.exists()


async def test_local_bytes_cannot_be_configured_distributed(staging):
    from tldw_Server_API.app.core.Image_Search.staging import StagingService

    _, dal, storage, _ = staging
    with pytest.raises(ImageSearchError):
        StagingService(storage, dal, "https://example.org", "distributed", 10, "staged")


async def test_pending_crash_objects_recover_and_release_quota(staging):
    service, dal, storage, now = staging
    expiry = now[0] - timedelta(seconds=1)
    key = storage.transient_key("a" * 64)
    await dal.reserve_record("digest", "alice", "crashed", key, "image/png", 10, expiry, 10)
    path = storage.base_path / key
    path.parent.mkdir(parents=True)
    path.write_bytes(b"final")
    path.with_suffix(".tmp").write_bytes(b"temporary")
    assert await service.sweep(now[0]) == 1
    assert not path.exists()
    assert not path.with_suffix(".tmp").exists()
    assert await service.create(*inputs())


async def test_read_rechecks_authority_and_caps_stream(staging, monkeypatch):
    service, dal, storage, now = staging
    staged = await service.create(*inputs())

    async def overflowing(key, chunk_size=65536):
        yield b"x" * 6

    monkeypatch.setattr(storage, "retrieve_stream", overflowing)
    with pytest.raises(ImageSearchError):
        await service.read(staged.token)

    async def revoking(key, chunk_size=65536):
        await dal.revoke_record(hashlib.sha256(staged.token.encode()).hexdigest())
        yield b"image"

    monkeypatch.setattr(storage, "retrieve_stream", revoking)
    with pytest.raises(ImageSearchError) as exc:
        await service.read(staged.token)
    assert exc.value.reason_code == "staging_not_found"


@given(st.text().filter(lambda value: value != "staged"))
def test_unknown_policy_never_publishes(policy):
    from tldw_Server_API.app.core.Image_Search.staging import require_staging_permission

    with pytest.raises(ImageSearchError):
        require_staging_permission(policy)


async def test_registered_worker_sweeps_at_startup_and_each_minute(monkeypatch):
    from tldw_Server_API.app.services.startup_maintenance_schedulers import provide_maintenance_scheduler_worker_specs

    times = []
    stop = asyncio.Event()

    async def sweep(now):
        times.append(now)
        if len(times) == 2:
            stop.set()

    async def fast_wait(awaitable, timeout):
        assert timeout == 60
        awaitable.close()
        raise TimeoutError

    context = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(image_search_staging=SimpleNamespace(sweep=sweep)))
    )
    specs = provide_maintenance_scheduler_worker_specs(context)
    spec = next(spec for spec in specs if spec.name == "image_search_staging_sweeper")
    assert spec.enabled(context)
    monkeypatch.setattr("tldw_Server_API.app.services.startup_maintenance_schedulers.asyncio.wait_for", fast_wait)
    await spec.factory(context, stop)
    assert len(times) == 2


def test_staging_bearer_tokens_are_redacted_from_access_messages():
    from tldw_Server_API.app.core.Logging.access_log_middleware import redact_access_log_message, redact_access_log_path

    message = "GET /api/v1/research/image-staging/secret-token?size=1 HTTP/1.1"
    assert "secret-token" not in redact_access_log_message(message)
    assert redact_access_log_path("/api/v1/research/image-staging/token") == "/api/v1/research/image-staging/[REDACTED]"


async def test_repeated_cancellation_retains_quota_until_owned_write_finishes(staging, monkeypatch):
    service, dal, storage, now = staging
    started = threading.Event()
    release = threading.Event()
    operation = storage._transient_operation
    publications = []
    publish = dal.create_record

    async def observe_publication(*args):
        await publish(*args)
        publications.append(await dal.get_live_record(args[0], now[0]))

    def delayed(key, data, expires_at):
        if data is not None:
            started.set()
            assert release.wait(5)
        operation(key, data, expires_at)

    monkeypatch.setattr(storage, "_transient_operation", delayed)
    monkeypatch.setattr(dal, "create_record", observe_publication)
    request = asyncio.create_task(service.create(*inputs()))
    assert await asyncio.to_thread(started.wait, 5)
    request.cancel()
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    rows = await dal.expired_records(now[0] + timedelta(minutes=11))
    assert len(rows) == 1 and rows[0]["state"] == "pending"
    assert rows[0].get("state") == "pending"
    assert await service.sweep(now[0]) == 0
    release.set()
    outcomes = await asyncio.wait_for(asyncio.gather(*tuple(service._operations), return_exceptions=True), 5)
    assert any(isinstance(item, ImageSearchError) for item in outcomes)
    assert all(item is None or isinstance(item, ImageSearchError) for item in outcomes)
    assert await dal.expired_records(now[0] + timedelta(minutes=11)) == []
    assert not list(storage.base_path.rglob("*.blob"))
    assert publications == []


async def test_unknown_publication_outcome_is_revoked_and_reclaimed(staging, monkeypatch):
    service, dal, storage, now = staging
    publish = dal.create_record

    async def lost_reply(*args):
        await publish(*args)
        raise OSError("database reply lost")

    monkeypatch.setattr(dal, "create_record", lost_reply)
    with pytest.raises(ImageSearchError):
        await service.create(*inputs())
    assert not list(storage.base_path.rglob("*.blob"))
    assert await dal.expired_records(now[0] + timedelta(minutes=11)) == []


async def test_unknown_reservation_outcome_is_reclaimed(staging, monkeypatch):
    service, dal, storage, now = staging
    reserve = dal.reserve_record

    async def lost_reply(*args):
        await reserve(*args)
        raise OSError("database reply lost")

    monkeypatch.setattr(dal, "reserve_record", lost_reply)
    with pytest.raises(ImageSearchError):
        await service.create(*inputs())
    assert await dal.expired_records(now[0] + timedelta(minutes=11)) == []


async def test_broken_write_reclaims_known_partial_key(staging, monkeypatch):
    service, dal, storage, now = staging
    operation = storage._transient_operation

    def lost_reply(key, data, expiry):
        operation(key, data, expiry)
        if data is not None:
            raise OSError("storage reply lost")

    monkeypatch.setattr(storage, "_transient_operation", lost_reply)
    with pytest.raises(ImageSearchError):
        await service.create(*inputs())
    assert not list(storage.base_path.rglob("*.blob"))
    assert await dal.expired_records(now[0] + timedelta(minutes=11)) == []


async def test_process_crash_releases_lock_and_sweeper_recovers_partial_write(staging):
    service, dal, storage, now = staging
    key = storage.transient_key("b" * 64)
    expiry = now[0] + timedelta(minutes=10)
    await dal.reserve_record("crash", "alice", "request", key, "image/png", 5, expiry, 10)
    script = """
import os, sys
from datetime import datetime, timezone
from pathlib import Path
from tldw_Server_API.app.core.Storage.filesystem_storage import FileSystemStorage
Path.replace = lambda *args: os._exit(7)
FileSystemStorage(sys.argv[1])._transient_operation(sys.argv[2], b'image', datetime.fromtimestamp(float(sys.argv[3]), timezone.utc))
"""
    with anyio.fail_after(10):
        result = await anyio.run_process(
            [sys.executable, "-c", script, str(storage.base_path), key, str(expiry.timestamp())],
            check=False,
        )
    assert result.returncode == 7
    assert (storage.base_path / key).with_suffix(".tmp").read_bytes() == b"image"
    assert await asyncio.wait_for(service.sweep(expiry), 5) == 1
    assert not (storage.base_path / key).with_suffix(".tmp").exists()


async def test_delete_waits_for_actual_thread_critical_section(staging, monkeypatch):
    from pathlib import Path

    _, _, storage, now = staging
    key = storage.transient_key("c" * 64)
    writing = threading.Event()
    release = threading.Event()
    replace = Path.replace

    def delayed_replace(path, target):
        writing.set()
        assert release.wait(5)
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", delayed_replace)
    writer = asyncio.create_task(storage.store_transient(key, b"image", "image/png", now[0] + timedelta(minutes=10)))
    assert await asyncio.to_thread(writing.wait, 5)
    writer.cancel()
    writer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await writer
    deletion = asyncio.create_task(storage.delete_transient(key))
    await asyncio.sleep(0.02)
    assert not deletion.done()
    release.set()
    await asyncio.wait_for(deletion, 5)
    assert not (storage.base_path / key).exists()
    assert not (storage.base_path / key).with_suffix(".tmp").exists()


async def test_expired_delayed_write_cannot_recreate_swept_object(staging):
    _, _, storage, now = staging
    key = storage.transient_key("d" * 64)
    await storage.delete_transient(key)
    with pytest.raises(Exception, match="expired"):
        await storage.store_transient(key, b"image", "image/png", now[0] - timedelta(seconds=1))
    assert not (storage.base_path / key).exists()


@pytest.mark.parametrize(
    "key",
    [
        "alice/media/1/original.png",
        ".image-search-staging/../original",
        "/unowned/original.blob",
        ".image-search-staging/not-an-id.blob",
    ],
)
async def test_transient_delete_rejects_unowned_keys(staging, key):
    _, _, storage, _ = staging
    with pytest.raises(Exception, match="Invalid transient storage key"):
        await storage.delete_transient(key)


async def test_fallback_buffering_stream_is_not_a_staging_capability(staging, monkeypatch):
    from tldw_Server_API.app.core.Image_Search.staging import StagingService
    from tldw_Server_API.app.core.Storage.storage_interface import StorageBackend

    _, dal, storage, _ = staging
    monkeypatch.setattr(type(storage), "retrieve_stream", StorageBackend.retrieve_stream)
    with pytest.raises(ImageSearchError):
        StagingService(storage, dal, "https://example.org")


async def test_publication_commit_after_cancellation_is_revoked(staging, monkeypatch):
    service, dal, storage, now = staging
    entered = asyncio.Event()
    release = asyncio.Event()
    publish = dal.create_record
    digests = []

    async def delayed_commit(*args):
        digests.append(args[0])
        entered.set()
        await release.wait()
        await publish(*args)

    monkeypatch.setattr(dal, "create_record", delayed_commit)
    request = asyncio.create_task(service.create(*inputs()))
    await asyncio.wait_for(entered.wait(), 5)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    release.set()
    outcomes = await asyncio.wait_for(asyncio.gather(*tuple(service._operations), return_exceptions=True), 5)
    assert not any(isinstance(item, BaseException) for item in outcomes)
    assert await dal.get_live_record(digests[0], now[0]) is None
    assert await dal.get_record(digests[0]) is None
    assert not list(storage.base_path.rglob("*.blob"))


async def test_shared_fake_bytes_and_shared_records_work_across_instances(staging):
    """Contract test only; no bundled remote storage implementation is claimed."""
    from tldw_Server_API.app.core.Image_Search.staging import StagingService

    _, real_dal, _, now = staging
    objects = {}

    class SharedRecords:
        shared_records = True

        def __getattr__(self, name):
            return getattr(real_dal, name)

    class SharedBytes:
        shared_transient_bytes = True

        def transient_key(self, object_id):
            return object_id

        async def store_transient(self, key, data, mime, expiry):
            objects[key] = data
            return key

        async def delete_transient(self, key):
            objects.pop(key, None)

        async def retrieve_stream(self, key, chunk_size=65536):
            yield objects[key]

    a, b = [
        StagingService(SharedBytes(), SharedRecords(), "https://example.org", "distributed", 10, "staged")
        for _ in range(2)
    ]
    staged = await a.create(*inputs())
    assert await b.read(staged.token) == (b"image", "image/png")
    await a.revoke(staged.token)
    with pytest.raises(ImageSearchError) as exc:
        await b.read(staged.token)
    assert exc.value.reason_code == "staging_not_found"
    assert not objects


@pytest.mark.parametrize("quota", [0, -1, True, 0.5])
def test_invalid_quota_fails_closed(quota):
    from tldw_Server_API.app.core.Image_Search.staging import StagingService

    with pytest.raises(ImageSearchError):
        StagingService(None, None, "https://example.org", quota_bytes=quota)


async def test_disabled_worker_does_not_require_staging_configuration():
    from tldw_Server_API.app.services.startup_maintenance_schedulers import provide_maintenance_scheduler_worker_specs

    context = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))
    spec = next(
        spec for spec in provide_maintenance_scheduler_worker_specs() if spec.name == "image_search_staging_sweeper"
    )
    assert not spec.enabled(context)


async def test_read_closes_stream_when_over_limit(staging, monkeypatch):
    """Closing a resource-owning iterator is still required on early return."""
    service, _, storage, _ = staging
    staged = await service.create(*inputs())
    closed = []

    async def overflowing(key, chunk_size=65536):
        try:
            yield b"x" * 6
        finally:
            closed.append(key)

    monkeypatch.setattr(storage, "retrieve_stream", overflowing)
    with pytest.raises(ImageSearchError):
        await service.read(staged.token)
    assert len(closed) == 1
