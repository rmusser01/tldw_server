import asyncio
import importlib
import json
import os
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import pytest
from apscheduler.triggers.cron import CronTrigger
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Collections.reading_digest_jobs import (
    READING_DIGEST_DOMAIN,
    READING_DIGEST_JOB_TYPE,
    _normalize_suggestions_config,
    _render_default_html,
    _render_default_markdown,
    _score_suggestion_candidate,
    handle_reading_digest_job,
    reading_digest_queue,
)
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase, ContentItemRow
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services.reading_digest_scheduler import _ReadingDigestScheduler

pytestmark = pytest.mark.unit


@pytest.fixture()
def client_with_user(monkeypatch, tmp_path):
    async def override_user():
        return User(id=222, username="reader", email=None, is_active=True)

    monkeypatch.setenv("MINIMAL_TEST_APP", "0")
    monkeypatch.setenv("ULTRA_MINIMAL_APP", "0")
    monkeypatch.setenv("ROUTES_ENABLE", "reading")

    # An open SQLite handle can prevent Windows from deleting a reused database.
    base_dir = tmp_path
    prev_base_dir = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(base_dir)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    jobs_db_path = base_dir / "jobs.db"
    monkeypatch.setenv("JOBS_DB_PATH", str(jobs_db_path))
    os.environ["JOBS_DB_PATH"] = str(jobs_db_path)

    from tldw_Server_API.app import main as app_main

    importlib.reload(app_main)
    fastapi_app = app_main.app

    fastapi_app.dependency_overrides[get_request_user] = override_user
    try:
        with TestClient(fastapi_app) as client:
            yield client
    finally:
        fastapi_app.dependency_overrides.clear()
        if prev_base_dir is not None:
            settings.USER_DB_BASE_DIR = prev_base_dir
        else:
            try:
                del settings.USER_DB_BASE_DIR
            except AttributeError:
                pass
        os.environ.pop("JOBS_DB_PATH", None)


def _run_digest_job(job_id: int) -> None:
    async def _runner() -> None:
        jm = JobManager()
        job = jm.get_job(job_id)
        assert job is not None
        result = await handle_reading_digest_job(job)
        jm.complete_job(job_id, result=result, enforce=False)

    asyncio.run(_runner())


def _digest_output_count_failure(
    before_count: int | None,
    before_ids: set[int],
    outputs: list[CollectionsDatabase.OutputArtifactRow],
    total: int,
    job_id: int,
    schedule_id: str,
) -> str:
    """Report bounded comparisons, never artifact fields or diagnostic exceptions."""
    try:
        provenance = []
        for row in outputs[:10]:
            metadata_json = row.metadata_json
            if metadata_json is None:
                metadata_json = "{}"
            metadata = None
            if isinstance(metadata_json, str) and len(metadata_json) <= 4096:
                try:
                    metadata = json.loads(metadata_json or "{}")
                except (TypeError, ValueError, RecursionError):
                    metadata = None
            metadata_valid = isinstance(metadata, dict)
            provenance.append((
                row.id in before_ids,
                row.job_id == job_id,
                isinstance(metadata, dict) and metadata.get("schedule_id") == schedule_id,
                metadata_valid,
            ))
        return (
            f"before_count={before_count} after_count={total} "
            f"rows(existed_before,current_job,current_schedule,metadata_valid)={tuple(provenance)}"
        )
    except Exception:
        return f"after_count={total} provenance_available=False"


def _make_content_item_row(
    item_id: int,
    *,
    status: str,
    tags: list[str],
    favorite: bool,
    updated_at: str,
    created_at: Optional[str] = None,
) -> ContentItemRow:
    return ContentItemRow(
        id=item_id,
        user_id="222",
        origin="reading",
        origin_type=None,
        origin_id=None,
        url="https://example.com",
        canonical_url="https://example.com",
        domain="example.com",
        title=f"Item {item_id}",
        summary=None,
        notes=None,
        content_hash=None,
        word_count=1200,
        published_at=None,
        status=status,
        favorite=favorite,
        metadata_json=None,
        media_id=None,
        job_id=None,
        run_id=None,
        source_id=None,
        read_at=None,
        created_at=created_at or updated_at,
        updated_at=updated_at,
        tags=tags,
    )


def test_reading_digest_suggestion_scoring():
    now = datetime(2026, 1, 20, 8, 0, tzinfo=timezone.utc)
    recent = _make_content_item_row(
        1,
        status="reading",
        tags=["ai"],
        favorite=True,
        updated_at=now.isoformat(),
    )
    old = _make_content_item_row(
        2,
        status="saved",
        tags=[],
        favorite=False,
        updated_at=(now - timedelta(days=45)).isoformat(),
    )
    score_recent, reasons = _score_suggestion_candidate(recent, {"ai"}, now)
    score_old, _ = _score_suggestion_candidate(old, {"ai"}, now)
    assert score_recent > score_old
    assert "favorite" in reasons


def test_reading_digest_suggestion_tag_overlap_compares_tag_identities():
    now = datetime(2026, 1, 20, 8, 0, tzinfo=timezone.utc)
    row = _make_content_item_row(1, status="saved", tags=["Straße"], favorite=False, updated_at=now.isoformat())

    _score, reasons = _score_suggestion_candidate(row, {"strasse"}, now)

    assert "tag_overlap:1" in reasons


def test_reading_digest_suggestions_flags_accept_y():
    cfg = _normalize_suggestions_config(
        {
            "suggestions": {
                "enabled": "y",
                "include_read": "y",
                "include_archived": "y",
                "limit": 2,
                "status": ["saved"],
            }
        }
    )

    assert cfg is not None
    assert cfg["enabled"] is True
    assert cfg["include_read"] is True
    assert cfg["include_archived"] is True
    assert "read" in cfg["status"]
    assert "archived" in cfg["status"]


def test_default_digest_renderers_do_not_link_unsafe_urls() -> None:
    """Default digest renderers keep unsafe URLs and markdown injection inert."""
    items = [
        {
            "title": "Unsafe](javascript:alert(1))",
            "url": "javascript:alert(1)",
            "summary": "Summary [bad](javascript:alert(2))",
        }
    ]

    html = _render_default_html("Digest", items)
    markdown = _render_default_markdown("Digest", items)

    assert 'href="javascript:alert(1)"' not in html
    assert "](javascript:alert(1))" not in markdown
    assert "[bad](javascript:alert(2))" not in markdown
    assert "javascript:" not in markdown
    assert "Unsafe" in html
    assert "Unsafe" in markdown


def test_reading_digest_schedule_crud(client_with_user):
    client = client_with_user
    payload = {
        "name": "Morning Digest",
        "cron": "0 8 * * *",
        "timezone": "UTC",
        "format": "md",
        "filters": {"status": ["saved"], "tags": ["ai"], "limit": 5},
    }
    create_resp = client.post("/api/v1/reading/digests/schedules", json=payload)
    assert create_resp.status_code == 201, create_resp.text
    schedule_id = create_resp.json()["id"]

    list_resp = client.get("/api/v1/reading/digests/schedules")
    assert list_resp.status_code == 200
    schedules = list_resp.json()
    assert any(row["id"] == schedule_id for row in schedules)

    get_resp = client.get(f"/api/v1/reading/digests/schedules/{schedule_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["name"] == "Morning Digest"

    patch_resp = client.patch(
        f"/api/v1/reading/digests/schedules/{schedule_id}",
        json={"name": "Updated Digest", "enabled": False},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["name"] == "Updated Digest"
    assert patch_resp.json()["enabled"] is False

    delete_resp = client.delete(f"/api/v1/reading/digests/schedules/{schedule_id}")
    assert delete_resp.status_code == 200
    assert delete_resp.json()["ok"] is True


def test_reading_digest_job_creates_output(client_with_user):
    client = client_with_user
    save_resp = client.post(
        "/api/v1/reading/save",
        json={"url": "https://example.com/article", "title": "Example", "content": "Body"},
    )
    assert save_resp.status_code == 200, save_resp.text

    db = CollectionsDatabase.for_user(user_id=222)
    schedule_id = "digest_test"
    db.create_reading_digest_schedule(
        id=schedule_id,
        tenant_id="default",
        name="Test Digest",
        cron="0 8 * * *",
        timezone="UTC",
        enabled=True,
        require_online=False,
        filters={"status": ["saved"], "limit": 10},
        template_id=None,
        template_name=None,
        format="md",
        retention_days=7,
    )

    jm = JobManager()
    job = jm.create_job(
        domain=READING_DIGEST_DOMAIN,
        queue=reading_digest_queue(),
        job_type=READING_DIGEST_JOB_TYPE,
        payload={"schedule_id": schedule_id, "user_id": 222},
        owner_user_id=222,
    )
    _run_digest_job(job["id"])

    outputs, total = db.list_output_artifacts(type_="reading_digest", limit=10, offset=0)
    assert total == 1
    row = outputs[0]
    meta = json.loads(row.metadata_json or "{}")
    assert meta.get("schedule_id") == schedule_id
    output_path = DatabasePaths.get_user_outputs_dir(222) / row.storage_path
    assert output_path.exists()


def test_reading_digest_job_includes_suggestions(client_with_user):
    client = client_with_user
    digest_a = client.post(
        "/api/v1/reading/save",
        json={
            "url": "https://example.com/a",
            "title": "Digest A",
            "tags": ["ai"],
            "status": "saved",
            "content": "Digest A body",
        },
    ).json()
    digest_b = client.post(
        "/api/v1/reading/save",
        json={
            "url": "https://example.com/b",
            "title": "Digest B",
            "tags": ["ai"],
            "status": "saved",
            "content": "Digest B body",
        },
    ).json()
    assert digest_a["id"] != digest_b["id"]

    suggestion_a = client.post(
        "/api/v1/reading/save",
        json={
            "url": "https://example.com/c",
            "title": "Suggestion A",
            "tags": ["ai"],
            "status": "reading",
            "content": "Suggestion A body",
        },
    ).json()
    suggestion_b = client.post(
        "/api/v1/reading/save",
        json={
            "url": "https://example.com/d",
            "title": "Suggestion B",
            "tags": ["ai"],
            "status": "reading",
            "content": "Suggestion B body",
        },
    ).json()
    suggestion_c = client.post(
        "/api/v1/reading/save",
        json={
            "url": "https://example.com/e",
            "title": "Suggestion C",
            "tags": ["misc"],
            "status": "reading",
            "content": "Suggestion C body",
        },
    ).json()

    db = CollectionsDatabase.for_user(user_id=222)
    template = db.create_output_template(
        name="Digest Suggestions Template",
        type_="newsletter_markdown",
        format_="md",
        body=(
            "# {{ title }}\n\n"
            "Items:\n"
            "{% for item in items %}- {{ item.title }}\n{% endfor %}\n\n"
            "Suggestions:\n"
            "{% for item in suggestions %}- {{ item.title }}\n{% endfor %}\n"
        ),
        description=None,
        is_default=False,
    )

    schedule_id = "digest_suggestions"
    db.create_reading_digest_schedule(
        id=schedule_id,
        tenant_id="default",
        name="Digest Suggestions",
        cron="0 8 * * *",
        timezone="UTC",
        enabled=True,
        require_online=False,
        filters={
            "status": ["saved"],
            "tags": ["ai"],
            "limit": 10,
            "suggestions": {"enabled": True, "limit": 2, "status": ["reading"]},
        },
        template_id=template.id,
        template_name=None,
        format="md",
        retention_days=7,
    )

    jm = JobManager()
    job = jm.create_job(
        domain=READING_DIGEST_DOMAIN,
        queue=reading_digest_queue(),
        job_type=READING_DIGEST_JOB_TYPE,
        payload={"schedule_id": schedule_id, "user_id": 222},
        owner_user_id=222,
    )
    before_count: int | None = None
    before_ids: set[int] = set()
    try:
        before_outputs, before_count = db.list_output_artifacts(type_="reading_digest", limit=10, offset=0)
        before_ids = {row.id for row in before_outputs[:10]}
    except Exception:
        before_count = None
    _run_digest_job(job["id"])

    outputs, total = db.list_output_artifacts(type_="reading_digest", limit=10, offset=0)
    assert total == 1, _digest_output_count_failure(
        before_count, before_ids, outputs, total, job["id"], schedule_id,
    )
    row = outputs[0]
    meta = json.loads(row.metadata_json or "{}")
    assert meta.get("suggestions_count") == 2
    assert set(meta.get("suggestions_item_ids") or []) == {suggestion_a["id"], suggestion_b["id"]}
    assert meta.get("suggestions_config", {}).get("enabled") is True

    output_path = DatabasePaths.get_user_outputs_dir(222) / row.storage_path
    content = output_path.read_text(encoding="utf-8")
    assert "Suggestions:" in content
    assert suggestion_a["title"] in content
    assert suggestion_b["title"] in content
    assert suggestion_c["title"] not in content


@pytest.mark.parametrize(
    ("scenario", "before_count", "after_count", "expected_rows"),
    [
        ("preexisting-row", 1, 2, ((False, True, True, True), (True, False, False, True))),
        ("duplicate-current-job", 0, 2, ((False, True, True, True), (False, True, True, True))),
        ("malformed-json", 0, 2, ((False, True, True, True), (False, True, False, False))),
        ("non-object-json", 0, 2, ((False, True, True, True), (False, True, False, False))),
        ("snapshot-error", None, 2, ((False, True, True, True), (False, True, True, True))),
        ("formatter-error", 0, 2, None),
        ("capped-rows", 0, 12, ((False, True, True, True),) * 10),
        ("oversized-document", 0, 2, ((False, True, False, False), (False, True, False, False))),
        ("non-string-metadata", 0, 2, ((False, True, False, False), (False, True, False, False))),
        ("metadata-size-boundary", 0, 2, ((False, True, True, True), (False, True, True, True))),
    ],
)
def test_reading_digest_count_failure_has_private_bounded_provenance(
    mocker, scenario, before_count, after_count, expected_rows,
):
    """Catch missing diagnostics, lost provenance, unbounded rows, and private-field leaks."""
    private = "PRIVATE_DIGEST_SENTINEL"
    job_id = 874623901
    row = CollectionsDatabase.OutputArtifactRow(
        id=987654321,
        user_id=private,
        job_id=job_id,
        run_id=765432109,
        type="reading_digest",
        title=private,
        format="md",
        storage_path=f"/{private}/output.md",
        metadata_json=json.dumps({
            "schedule_id": "digest_suggestions",
            "content": private,
            "url": f"https://{private}/?key={private}",
        }),
        workspace_tag=private,
        created_at=f"{private}_timestamp",
        media_item_id=654321098,
        chatbook_path=f"/{private}/chatbook",
        idempotency_key=private,
    )
    other = replace(row, id=987654322)
    before_rows = []
    if scenario == "preexisting-row":
        other = replace(other, job_id=874623902, metadata_json=json.dumps({"schedule_id": private}))
        before_rows = [other]
    elif scenario == "malformed-json":
        other = replace(other, metadata_json=f"{{{private}")
    elif scenario == "non-object-json":
        other = replace(other, metadata_json=json.dumps([private]))
    outputs = [row, other]
    if scenario == "capped-rows":
        outputs = [replace(row, id=row.id + i) for i in range(12)]
    elif scenario == "oversized-document":
        metadata = json.dumps([private] + [0] * 100000)
        outputs = [replace(item, metadata_json=metadata) for item in outputs]
    elif scenario == "non-string-metadata":
        outputs = [replace(item, metadata_json={"private": private}) for item in outputs]
    elif scenario == "metadata-size-boundary":
        metadata = row.metadata_json.ljust(4096)
        outputs = [replace(item, metadata_json=metadata) for item in outputs]

    db = mocker.Mock()
    snapshot = RuntimeError(private) if scenario == "snapshot-error" else (before_rows, before_count)
    db.list_output_artifacts.side_effect = [snapshot, (outputs, after_count)]
    mocker.patch.object(CollectionsDatabase, "for_user", return_value=db)
    jobs = mocker.Mock()
    jobs.create_job.return_value = {"id": job_id}
    mocker.patch(f"{__name__}.JobManager", return_value=jobs)
    mocker.patch(f"{__name__}._run_digest_job")
    client = mocker.Mock()
    client.post.return_value.json.side_effect = [{"id": i, "title": private} for i in range(5)]
    if scenario == "formatter-error":
        mocker.patch(f"{__name__}.json.loads", side_effect=RuntimeError(private))
    decoder = None
    if scenario in {"oversized-document", "non-string-metadata", "metadata-size-boundary"}:
        decoder = mocker.patch.object(json, "loads", wraps=json.loads)

    with pytest.raises(AssertionError) as failure:
        test_reading_digest_job_includes_suggestions(client)

    if decoder is not None:
        assert decoder.call_count == (2 if scenario == "metadata-size-boundary" else 0)
    message = str(failure.value)
    expected_message = (
        "after_count=2 provenance_available=False"
        if scenario == "formatter-error"
        else (
            f"before_count={before_count} after_count={after_count} "
            f"rows(existed_before,current_job,current_schedule,metadata_valid)={expected_rows}"
        )
    )
    assert message.splitlines()[0] == expected_message
    assert private not in message
    assert all(str(value) not in message for value in (row.id, other.id, job_id, other.job_id, row.run_id, row.media_item_id))
    assert db.list_output_artifacts.call_args_list == [
        mocker.call(type_="reading_digest", limit=10, offset=0),
        mocker.call(type_="reading_digest", limit=10, offset=0),
    ]


def test_reading_digest_scheduler_claims_single_enqueue(client_with_user):
    db = CollectionsDatabase.for_user(user_id=222)
    schedule_id = "digest_claim"
    db.create_reading_digest_schedule(
        id=schedule_id,
        tenant_id="default",
        name="Claim Digest",
        cron="*/5 * * * *",
        timezone="UTC",
        enabled=True,
        require_online=False,
        filters={"status": ["saved"], "limit": 10},
        template_id=None,
        template_name=None,
        format="md",
        retention_days=7,
    )
    tz = ZoneInfo("UTC")
    trigger = CronTrigger.from_crontab("*/5 * * * *", timezone=tz)
    scheduled_dt = trigger.get_next_fire_time(None, datetime.now(tz))
    assert scheduled_dt is not None
    db.set_reading_digest_history(schedule_id, next_run_at=scheduled_dt.isoformat())

    async def _runner() -> None:
        sched_a = _ReadingDigestScheduler()
        sched_b = _ReadingDigestScheduler()
        await asyncio.gather(
            sched_a._run_schedule(schedule_id, user_id=222),
            sched_b._run_schedule(schedule_id, user_id=222),
        )

    asyncio.run(_runner())

    jm = JobManager()
    jobs = [
        job
        for job in jm.list_jobs(domain=READING_DIGEST_DOMAIN, job_type=READING_DIGEST_JOB_TYPE)
        if (job.get("payload") or {}).get("schedule_id") == schedule_id
    ]
    assert len(jobs) == 1
    updated = db.get_reading_digest_schedule(schedule_id)
    assert updated.next_run_at is not None
    updated_dt = datetime.fromisoformat(updated.next_run_at)
    if updated_dt.tzinfo is None:
        updated_dt = updated_dt.replace(tzinfo=timezone.utc)
    if scheduled_dt.tzinfo is None:
        scheduled_dt = scheduled_dt.replace(tzinfo=timezone.utc)
    assert updated_dt > scheduled_dt


@pytest.mark.parametrize(
    ("tz_name", "cron"),
    [
        ("UTC", "0 8 * * *"),
        ("America/New_York", "0 8 * * *"),
    ],
)
def test_reading_digest_next_run_at_timezone(client_with_user, tz_name, cron):
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        pytest.skip(f"Timezone {tz_name} not available in test environment")
    db = CollectionsDatabase.for_user(user_id=222)
    schedule_id = f"digest_tz_{tz_name.replace('/', '_')}"
    db.create_reading_digest_schedule(
        id=schedule_id,
        tenant_id="default",
        name="TZ Digest",
        cron=cron,
        timezone=tz_name,
        enabled=True,
        require_online=False,
        filters={"status": ["saved"], "limit": 5},
        template_id=None,
        template_name=None,
        format="md",
        retention_days=7,
    )
    trigger = CronTrigger.from_crontab(cron, timezone=tz)
    scheduled_dt = trigger.get_next_fire_time(None, datetime.now(tz))
    assert scheduled_dt is not None
    db.set_reading_digest_history(schedule_id, next_run_at=scheduled_dt.isoformat())

    async def _runner() -> None:
        sched = _ReadingDigestScheduler()
        await sched._run_schedule(schedule_id, user_id=222)

    asyncio.run(_runner())

    updated = db.get_reading_digest_schedule(schedule_id)
    assert updated.next_run_at is not None
    updated_dt = datetime.fromisoformat(updated.next_run_at)
    if updated_dt.tzinfo is None:
        pytest.fail("next_run_at missing timezone info")
    if tz_name != "UTC":
        assert updated_dt.utcoffset() is not None
        assert updated_dt.utcoffset().total_seconds() != 0
    assert updated_dt > scheduled_dt


def test_reading_digest_scheduler_skips_disabled_after_claim(client_with_user, monkeypatch):
    db = CollectionsDatabase.for_user(user_id=222)
    schedule_id = "digest_disable_after_claim"
    db.create_reading_digest_schedule(
        id=schedule_id,
        tenant_id="default",
        name="Disable Digest",
        cron="*/15 * * * *",
        timezone="UTC",
        enabled=True,
        require_online=False,
        filters={"status": ["saved"], "limit": 5},
        template_id=None,
        template_name=None,
        format="md",
        retention_days=7,
    )
    tz = ZoneInfo("UTC")
    trigger = CronTrigger.from_crontab("*/15 * * * *", timezone=tz)
    scheduled_dt = trigger.get_next_fire_time(None, datetime.now(tz))
    assert scheduled_dt is not None
    db.set_reading_digest_history(schedule_id, next_run_at=scheduled_dt.isoformat())

    original_claim = CollectionsDatabase.try_claim_reading_digest_run

    def _patched_claim(self, schedule_id: str, **kwargs):
        ok = original_claim(self, schedule_id, **kwargs)
        if ok:
            self.update_reading_digest_schedule(schedule_id, {"enabled": False})
        return ok

    monkeypatch.setattr(CollectionsDatabase, "try_claim_reading_digest_run", _patched_claim)

    async def _runner() -> None:
        sched = _ReadingDigestScheduler()
        await sched._run_schedule(schedule_id, user_id=222)

    asyncio.run(_runner())

    jm = JobManager()
    jobs = [
        job
        for job in jm.list_jobs(domain=READING_DIGEST_DOMAIN, job_type=READING_DIGEST_JOB_TYPE)
        if (job.get("payload") or {}).get("schedule_id") == schedule_id
    ]
    assert jobs == []
    updated = db.get_reading_digest_schedule(schedule_id)
    assert updated.enabled is False
    assert updated.last_status == "skipped_disabled"


@pytest.mark.parametrize("include_read", [False, True])
def test_digest_filters_before_pagination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, include_read: bool) -> None:
    """Neither read saved items nor archived read items may crowd out valid suggestions."""
    from tldw_Server_API.app.core.Collections import reading_digest_jobs as digest
    from tldw_Server_API.app.core.Collections.reading_service import ReadingService
    from tldw_Server_API.tests.Collections.test_items_bulk_api import _insert_item
    from tldw_Server_API.tests.Watchlists.test_reader_delivery import _store

    db = CollectionsDatabase.from_backend(222, _store(tmp_path / "digest.db"))
    monkeypatch.setattr(CollectionsDatabase, "for_user", staticmethod(lambda user_id: db))
    monkeypatch.setattr(digest, "READING_DIGEST_SUGGESTIONS_MAX_CANDIDATES", 1)
    service = ReadingService(222)
    expected = _insert_item(db, url="https://example.com/ok", title="valid", status="saved", tags=[])
    newer = _insert_item(
        db, url="https://example.com/skip", title="ineligible", status="archived" if include_read else "saved", tags=[]
    )
    db.update_content_item(newer, read_at="2026-01-02T00:00:00+00:00")
    config = _normalize_suggestions_config(
        {"suggestions": {"enabled": True, "include_read": include_read, "include_archived": False}}
    )
    rows, _ = digest._select_suggestion_candidates(
        service=service, digest_rows=[], digest_tags=[], suggestions_config=config
    )
    assert [row.id for row in rows] == [expected]


def test_digest_migrates_legacy_read_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An already backfilled version-one article remains eligible for include_read."""
    from tldw_Server_API.app.core.Collections import reading_digest_jobs as digest
    from tldw_Server_API.app.core.Collections.reading_service import ReadingService
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import ensure_collection_reader_schema
    from tldw_Server_API.tests.Collections.test_items_bulk_api import _insert_item
    from tldw_Server_API.tests.Watchlists.test_reader_delivery import _store

    db = CollectionsDatabase.from_backend(222, _store(tmp_path / "legacy.db"))
    monkeypatch.setattr(CollectionsDatabase, "for_user", staticmethod(lambda user_id: db))
    item = _insert_item(db, url="https://example.com/legacy", title="legacy", status="saved", tags=[])
    read_at = "2025-01-01T00:00:00+00:00"
    db.backend.execute("UPDATE content_items SET status='read', read_at=? WHERE id=?", (read_at, item))
    db.backend.execute("UPDATE watchlist_reader_schema SET version=1 WHERE component='collection_reads'")
    ensure_collection_reader_schema(db.backend)
    for include_read in (True, False):
        config = _normalize_suggestions_config(
            {"suggestions": {"enabled": True, "include_read": include_read, "include_archived": False}}
        )
        rows, _ = digest._select_suggestion_candidates(
            service=ReadingService(222), digest_rows=[], digest_tags=[], suggestions_config=config
        )
        assert [row.id for row in rows] == ([item] if include_read else [])
    assert db.get_content_item(item).read_at == read_at
