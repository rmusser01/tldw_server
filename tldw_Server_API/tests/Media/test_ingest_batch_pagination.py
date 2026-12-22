"""Exercise batch pages with a mix of encrypted historical and indexed Jobs rows."""

import base64
from contextlib import closing
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.api.v1.endpoints.media import ingest_jobs
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.exceptions import BadRequestError
from tldw_Server_API.app.core.Jobs.manager import JobManager

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture(params=["sqlite", "postgres"])
def manager(request, tmp_path, monkeypatch):
    monkeypatch.setenv("JOBS_ENCRYPT_MEDIA_INGEST", "true")
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", base64.b64encode(bytes(range(32))).decode())
    monkeypatch.setenv("JOBS_MAX_PER_USER", "500")
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    if request.param == "postgres":
        return JobManager(backend="postgres", db_url=request.getfixturevalue("pg_temp_db")["dsn"])
    return JobManager(db_path=tmp_path / "jobs.db")


def _add(manager, group, batch="target", owner="7"):
    return manager.create_job(
        domain="media_ingest", queue="default", job_type="media_ingest_item",
        owner_user_id=owner, batch_group=group,
        payload={"batch_id": batch, "source": "test.txt", "source_kind": "file", "media_type": "document"},
    )["id"]


async def _page(manager, offset=0, limit=1, admin=False):
    return await ingest_jobs.list_media_ingest_jobs(
        batch_id="target", offset=offset, limit=limit, current_user=SimpleNamespace(id=7),
        principal=AuthPrincipal(kind="user", user_id=7, roles=["admin"] if admin else []), jm=manager,
    )


async def test_interleaved_encrypted_batches_page_by_timestamp_and_id(manager):
    older = _add(manager, "target")
    legacy = _add(manager, None)
    newer = _add(manager, "target")
    tied = _add(manager, None)
    foreign = _add(manager, None, owner="8")
    _add(manager, "different")
    _add(manager, None, batch="different")
    # Fix the order independently of insertion order. The two newest owner
    # rows have the same timestamp and different storage formats.
    with closing(manager._connect()) as conn:
        with closing(conn.cursor()) as cur:
            sql = "UPDATE jobs SET created_at = ? WHERE id = ?"
            if manager.backend == "postgres":
                sql = sql.replace("?", "%s")
            for row_id, second in ((older, 1), (legacy, 3), (newer, 3), (tied, 2), (foreign, 4)):
                cur.execute(sql, (f"2026-01-01 00:00:0{second}.123000", row_id))
            cur.execute("SELECT payload FROM jobs")
            assert all("_encrypted" in str(row["payload"] if hasattr(row, "keys") else row[0]) for row in cur.fetchall())
        conn.commit()

    expected = [newer, legacy, tied, older]
    for offset, job_id in enumerate(expected):
        page = await _page(manager, offset=offset)
        assert [row.id for row in page.jobs] == [job_id]
        assert page.has_more == (offset < 3)
    assert (await _page(manager, offset=4)).jobs == []
    assert [row.id for row in (await _page(manager, limit=8, admin=True)).jobs] == [foreign, *expected]


async def test_modern_history_does_not_increase_payload_reads(manager, monkeypatch):
    target = _add(manager, "target")
    query = manager.list_jobs
    decode = manager._maybe_decrypt_json
    pages = []
    payloads = []

    def record_query(**kwargs):
        rows = query(**kwargs)
        pages.append(len(rows))
        return rows

    def record_decode(value, **kwargs):
        if value is not None:
            payloads.append(value)
        return decode(value, **kwargs)

    for count in (0, 12, 101):
        for index in range(count):
            _add(manager, f"other-{index}", batch="other")
        pages.clear()
        payloads.clear()
        with monkeypatch.context() as patch:
            patch.setattr(manager, "list_jobs", record_query)
            patch.setattr(manager, "_maybe_decrypt_json", record_decode)
            page = await _page(manager, limit=20)
        assert [row.id for row in page.jobs] == [target]
        assert len(payloads) == 1
        assert pages == [1]


async def test_cursor_crosses_unrelated_encrypted_rows_with_identical_timestamps(manager):
    target = _add(manager, None)
    for _ in range(103):
        _add(manager, None, batch="elsewhere")
    first = _add(manager, "target")
    with closing(manager._connect()) as conn:
        with closing(conn.cursor()) as cur:
            cur.execute("UPDATE jobs SET created_at = '2026-01-01 00:00:01.123000'")
        conn.commit()
    page = await _page(manager)
    assert [job.id for job in page.jobs] == [first]
    assert page.has_more
    second = await _page(manager, offset=1)
    assert [job.id for job in second.jobs] == [target]
    assert not second.has_more


async def test_inclusive_batch_filter_requires_an_unambiguous_group(manager):
    with pytest.raises(BadRequestError):
        manager.list_jobs(include_ungrouped=True)
    with pytest.raises(BadRequestError):
        manager.list_jobs(batch_group="target", missing_batch_group=True, include_ungrouped=True)
