"""Real Jobs pages behind study-pack and reading-import endpoints."""

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.endpoints import flashcards, reading
from tldw_Server_API.app.core.exceptions import BadRequestError
from tldw_Server_API.app.core.Jobs.manager import JobManager

pytestmark = [pytest.mark.jobs, pytest.mark.integration]
pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def manager(request: pytest.FixtureRequest, tmp_path: Path) -> JobManager:
    """Use the isolated Jobs database for each backend."""
    if request.param == "postgres":
        return JobManager(None, backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    return JobManager(tmp_path / "pages.db", backend="sqlite")


@pytest.mark.asyncio
@pytest.mark.parametrize("study", [False, True], ids=["reading", "study"])
async def test_deep_page_only_decodes_requested_rows(
    manager: JobManager, study: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ties, unrelated owners and a second job type must not change page boundaries."""
    domain = flashcards.STUDY_PACKS_DOMAIN if study else reading.READING_IMPORT_DOMAIN
    kind = flashcards.STUDY_PACKS_JOB_TYPE if study else reading.READING_IMPORT_JOB_TYPE
    queue = flashcards.study_pack_jobs_queue() if study else "default"
    sql = """
        WITH RECURSIVE seq(n) AS (
            SELECT 1 UNION ALL SELECT n + 1 FROM seq WHERE n < 10024
        )
        INSERT INTO jobs (id, domain, queue, job_type, owner_user_id, status, created_at, payload)
        SELECT n, ?, ?, CASE WHEN n = 10022 THEN 'other' ELSE ? END,
               CASE WHEN n = 10023 THEN '43' ELSE '42' END,
               CASE WHEN n = 10024 THEN 'failed' ELSE 'queued' END,
               '2026-01-01 00:00:00', '{}'
          FROM seq
    """
    with closing(manager._connect()) as conn:
        with closing(conn.cursor()) as cur:
            cur.execute(sql.replace("?", "%s") if manager.backend == "postgres" else sql, (domain, queue, kind))
        conn.commit()

    decoded = 0
    original = manager._maybe_decrypt_json

    def track(value: Any) -> Any:
        nonlocal decoded
        if value is not None:
            decoded += 1
        return original(value)

    monkeypatch.setattr(manager, "_maybe_decrypt_json", track)
    for status, offset, total, expected in [
        ("queued", 10000, 10021, list(range(21, 1, -1))),
        ("failed", 0, 1, [10024]),
        ("failed", 1, 1, []),
    ]:
        decoded = 0
        options = {
            "status": status,
            "limit": 20,
            "offset": offset,
            "current_user": SimpleNamespace(id=42),
            "jm": manager,
        }
        if study:
            page = flashcards.list_study_pack_jobs(principal=SimpleNamespace(roles=[], permissions=[]), **options)
            ids = [job.id for job in page.jobs]
        else:
            page = await reading.list_reading_import_jobs(**options)
            ids = [job.job_id for job in page.jobs]
        assert ids == expected
        assert decoded == len(expected)
        assert page.total == total
        assert page.pagination.offset == offset

    assert manager.list_jobs(offset=2**63) == []
    with pytest.raises(BadRequestError):
        manager.list_jobs(offset=-1)
