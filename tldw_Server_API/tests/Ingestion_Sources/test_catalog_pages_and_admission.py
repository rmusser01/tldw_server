"""Exercise the source browsing and admission contracts on both catalog backends."""

import asyncio
import io
import zipfile

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from starlette.datastructures import UploadFile

from tldw_Server_API.app.api.v1.endpoints import ingestion_sources as api
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.Ingestion_Sources import access_policy, service
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import ingestion_sources_worker as worker

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_full_fixtures",)
pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest_asyncio.fixture
async def sqlite_pool(tmp_path):
    pool = database.DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'catalog.db'}"))
    await pool.initialize()
    try:
        yield pool
    finally:
        await pool.close()


async def browse(pool, monkeypatch):
    async def get_pool():
        return pool

    monkeypatch.setattr(database, "get_db_pool", get_pool)
    app = FastAPI()
    app.include_router(api.router)
    user = api.User(id=123, username="owner")
    app.dependency_overrides[api.get_request_user] = lambda: user
    async with pool.transaction() as db:
        await service.ensure_ingestion_sources_schema(db)
        sources = []
        for owner in [123, 321, 123, 123, 123, 123]:
            sources.append(
                await service.create_source(
                    db,
                    user_id=owner,
                    payload={"source_type": "archive_snapshot", "sink_type": "notes"},
                )
            )
        source_id = sources[0]["id"]
        seeded = {"z.txt": False, "a/b #1.md": True, "a\u00e9.md": False, "aa.md": True}
        for path, present in seeded.items():
            await service.upsert_source_item(
                db,
                source_id=source_id,
                normalized_relative_path=path,
                content_hash="hash",
                sync_status="sync_managed" if present else "degraded_sink_error",
                binding={"path": path},
                present_in_source=present,
            )
        # Pages follow the backend's own text ordering (SQLite BINARY, PostgreSQL database collation).
        cursor = await service._service_connection(db).execute(
            "SELECT normalized_relative_path FROM ingestion_source_items WHERE source_id = ? "
            "ORDER BY normalized_relative_path",
            (source_id,),
        )
        order = [row["normalized_relative_path"] for row in await cursor.fetchall()]
    assert sorted(order) == sorted(seeded)
    if pool.pool is None:  # SQLite BINARY is code point order.
        assert order == ["a/b #1.md", "aa.md", "aé.md", "z.txt"]
    # A SQL probe, in addition to response assertions, catches slicing after fetchall on either backend.
    fetch_sizes = []
    execute = service._IngestionSourcesConnection.execute

    async def measure(self, query, params=()):
        cursor = await execute(self, query, params)
        if "ORDER BY" in query and ("FROM ingestion_sources" in query or "FROM ingestion_source_items" in query):
            rows = await cursor.fetchall()
            fetch_sizes.append(len(rows))
            return service._PostgresReadCursor(rows)
        return cursor

    monkeypatch.setattr(service._IngestionSourcesConnection, "execute", measure)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        path = "/ingestion-sources/"
        first = await client.get(path, params={"limit": 2})
        assert first.status_code == 200, first.text
        page = first.json()
        assert fetch_sizes == [3]
        ids = [entry["id"] for entry in page["sources"]]
        for n in [2, 1]:
            assert page["next_cursor"] is not None
            page = (await client.get(path, params={"limit": 2, "cursor": page["next_cursor"]})).json()
            assert len(page["sources"]) == n
            ids.extend(entry["id"] for entry in page["sources"])
        assert page["next_cursor"] is None
        assert ids == [s["id"] for s in sources if s["user_id"] == user.id]
        assert [s["id"] for s in (await client.get(path)).json()] == ids
        items = f"{path}{source_id}/items"
        for present in [None, True, False]:
            filters = {} if present is None else {"present_in_source": present}
            params = {"limit": 1, **filters}
            seen = []
            while True:
                page = (await client.get(items, params=params)).json()
                assert fetch_sizes[-1] <= 2
                seen.extend(entry["normalized_relative_path"] for entry in page["items"])
                if page["next_cursor"] is None:
                    break
                assert page["next_cursor"] == seen[-1] and params.get("cursor") != seen[-1]
                params["cursor"] = page["next_cursor"]
            assert seen == [key for key in order if present is None or present == seeded[key]]
        assert (await client.get(items, params={"paged": True})).json()["next_cursor"] is None
        assert len((await client.get(items)).json()) == 4
        degraded = (await client.get(items, params={"limit": 1, "sync_status": "degraded"})).json()
        assert [r["normalized_relative_path"] for r in degraded["items"]] == ["a\u00e9.md"]
        assert (await client.get(f"{path}{sources[1]['id']}/items", params={"limit": 1})).status_code == 404
        for invalid in [0, 201]:
            assert (await client.get(path, params={"limit": invalid})).status_code == 422
        for invalid in [0, 2**31]:
            assert (await client.get(path, params={"cursor": invalid})).status_code == 422
        assert (await client.get(items, params={"cursor": "\x00"})).status_code == 422

        async with pool.transaction() as db:
            for index in range(55):
                await service.upsert_source_item(
                    db,
                    source_id=source_id,
                    normalized_relative_path=f"bulk/{index:02d}",
                    content_hash="hash",
                    sync_status="sync_managed",
                    binding={},
                    present_in_source=True,
                )
            assert len(await service.list_source_items(db, source_id=source_id, include_absent=True)) == 59
        fetch_sizes.clear()
        first = (await client.get(items, params={"paged": True})).json()
        assert len(first["items"]) == 50 and fetch_sizes == [51]
        tail = (await client.get(items, params={"cursor": first["next_cursor"]})).json()
        assert len(tail["items"]) == 9 and tail["next_cursor"] is None
        fetch_sizes.clear()
        legacy = (await client.get(items)).json()
        assert legacy == first["items"] + tail["items"] and fetch_sizes == [51, 9]


async def test_browse_sqlite(sqlite_pool, monkeypatch):
    await browse(sqlite_pool, monkeypatch)


async def test_browse_postgres(test_db_pool, monkeypatch):
    await browse(test_db_pool, monkeypatch)


async def admission(pool, monkeypatch, tmp_path):
    async def get_pool():
        return pool

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "content"))
    monkeypatch.setattr(database, "get_db_pool", get_pool)
    monkeypatch.setattr(worker, "get_db_pool", get_pool)
    app = FastAPI()
    app.include_router(api.router)
    app.dependency_overrides[api.get_request_user] = lambda: api.User(id=123, username="owner")
    app.dependency_overrides[api.check_rate_limit] = lambda: None
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_SQLITE_ARCHIVE_MIGRATION_BUSY_TIMEOUT_MS", "1000")
    # Match production SQLite layout: Jobs uses its own database file while catalog uses AuthNZ.
    jobs_path = tmp_path / "jobs.db"
    monkeypatch.setenv("JOBS_DB_PATH", str(jobs_path))
    monkeypatch.setenv("TLDW_USER_DB_BACKEND", "sqlite")
    jobs = JobManager()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("one.md", "# One")
    files = {"archive": ("notes.zip", buffer.getvalue())}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        created = await client.post(
            "/ingestion-sources/",
            json={
                "source_type": "archive_snapshot",
                "sink_type": "notes",
                "enabled": False,
            },
        )
        source_id = created.json()["id"]
        path = f"/ingestion-sources/{source_id}"
        assert (await client.post(f"{path}/sync")).status_code == 409
        # A disabled source takes precedence over a malformed archive body.
        assert (await client.post(f"{path}/archive", files={"archive": ("bad.zip", b"bad zip")})).status_code == 409
        assert (await client.patch(path, json={"enabled": True})).status_code == 200
        original_read = UploadFile.read
        disabled = False

        async def disable_during_upload(self, size=-1):
            nonlocal disabled
            chunk = await original_read(self, size)
            if not disabled:
                disabled = True
                assert (await client.patch(path, json={"enabled": False})).status_code == 200
            return chunk

        with monkeypatch.context() as patch:
            patch.setattr(UploadFile, "read", disable_during_upload)
            assert (await client.post(f"{path}/archive", files=files)).status_code == 409
        assert disabled
        assert jobs.list_jobs(domain=worker.DOMAIN) == []
        async with pool.transaction() as db:
            assert await service.list_source_artifacts(db, source_id=source_id) == []
            assert await service.list_source_snapshots(db, source_id=source_id) == []

        assert (await client.patch(path, json={"enabled": True})).status_code == 200
        accepted = await client.post(f"{path}/archive", files=files)
        assert accepted.status_code == 202, accepted.text
        assert len(jobs.list_jobs(domain=worker.DOMAIN)) == 1

        async def process(target_source_id: int):
            async with asyncio.timeout(10):
                while not (
                    job := jobs.acquire_next_job(
                        domain=worker.DOMAIN,
                        queue=worker.ingestion_sources_queue(),
                        lease_seconds=120,
                        worker_id="worker",
                    )
                ):
                    # Jobs may defer the first claim until its blocked-owner read completes.
                    await asyncio.sleep(0.02)
            assert job["owner_user_id"] == "123"
            payload = job.get("payload") or {}
            await worker._process_sync_job(
                jobs,
                job["id"],
                job["lease_id"],
                "worker",
                target_source_id,
                123,
                snapshot_id=payload.get("snapshot_id"),
            )
            return jobs.get_job(job["id"])

        # Disable between admission and claim, then during extraction before publication.
        original_extract = worker._extract_archive_for_job
        for during_extract in [False, True]:
            if during_extract:
                assert (await client.patch(path, json={"enabled": True})).status_code == 200
                assert (await client.post(f"{path}/archive", files=files)).status_code == 202
            else:
                assert (await client.patch(path, json={"enabled": False})).status_code == 200

            async def extract_then_disable(*args, **kwargs):
                result = await original_extract(*args, **kwargs)
                assert (await client.patch(path, json={"enabled": False})).status_code == 200
                return result

            with monkeypatch.context() as patch:
                patch.setattr(worker, "_extract_archive_for_job", extract_then_disable)
                result = await process(source_id)
            assert result["status"] == "failed" and "disabled" in result["error_message"].lower()
            state = (await client.get(path)).json()
            assert state["active_job_id"] is None and state["last_successful_snapshot_id"] is None
            async with pool.transaction() as db:
                snapshots = await service.list_source_snapshots(db, source_id=source_id)
                artifacts = await service.list_source_artifacts(db, source_id=source_id)
                assert len(snapshots) == (2 if during_extract else 1)
                assert all(snap["status"] == "staged" for snap in snapshots)
                assert all(art["status"] == "staged" for art in artifacts)
                assert await service.list_source_items(db, source_id=source_id) == []
        assert (await client.patch(path, json={"enabled": True})).status_code == 200
        assert (await client.post(f"{path}/archive", files=files)).status_code == 202
        assert (await process(source_id))["result"]["processed"] == 1

        # Also exercise non-archive manual sync disabled before claim and during load.
        source_dir = tmp_path / "local_notes"
        source_dir.mkdir()
        (source_dir / "two.md").write_text("# Two", encoding="utf-8")
        monkeypatch.setenv("INGESTION_SOURCE_ALLOWED_ROOTS", str(source_dir.resolve()))
        # The Postgres fixture runs multi-user, where local directories need a user-scoped grant.
        flag_key = access_policy.LOCAL_DIRECTORY_INGESTION_SOURCE_FLAG_KEY
        grant = {"key": flag_key, "scope": "user", "enabled": True, "user_id": 123}
        monkeypatch.setattr(access_policy, "list_feature_flags", lambda: [grant])
        local_created = await client.post(
            "/ingestion-sources/",
            json={
                "source_type": "local_directory",
                "sink_type": "notes",
                "config": {"path": str(source_dir.resolve())},
                "enabled": True,
            },
        )
        assert local_created.status_code == 201, local_created.text
        local_id = local_created.json()["id"]
        local_path = f"/ingestion-sources/{local_id}"
        original_load = worker._load_current_source_snapshot
        for during_load in [False, True]:
            assert (await client.patch(local_path, json={"enabled": True})).status_code == 200
            assert (await client.post(f"{local_path}/sync")).status_code == 202
            if not during_load:
                assert (await client.patch(local_path, json={"enabled": False})).status_code == 200

            async def load_then_disable(**kwargs):
                result = await original_load(**kwargs)
                assert (await client.patch(local_path, json={"enabled": False})).status_code == 200
                return result

            with monkeypatch.context() as patch:
                patch.setattr(worker, "_load_current_source_snapshot", load_then_disable)
                result = await process(local_id)
            assert result["status"] == "failed" and "disabled" in result["error_message"].lower()
            state = (await client.get(local_path)).json()
            assert state["active_job_id"] is None and state["last_successful_snapshot_id"] is None
            async with pool.transaction() as db:
                assert await service.list_source_items(db, source_id=local_id) == []
        assert (await client.patch(local_path, json={"enabled": True})).status_code == 200
        assert (await client.post(f"{local_path}/sync")).status_code == 202
        assert (await process(local_id))["result"]["processed"] == 1


async def test_admission_sqlite(sqlite_pool, monkeypatch, tmp_path):
    await admission(sqlite_pool, monkeypatch, tmp_path)


async def test_admission_postgres(test_db_pool, monkeypatch, tmp_path):
    await admission(test_db_pool, monkeypatch, tmp_path)
