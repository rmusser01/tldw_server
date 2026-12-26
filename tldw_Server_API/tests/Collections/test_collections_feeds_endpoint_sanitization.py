from contextlib import nullcontext
from datetime import timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.testclient import TestClient
from loguru import logger

from tldw_Server_API.app import main as app_main
from tldw_Server_API.app.api.v1.endpoints import collections_feeds
from tldw_Server_API.app.api.v1.schemas.collections_feeds_schemas import (
    CollectionsFeedCreateRequest,
    CollectionsFeedUpdateRequest,
)
from tldw_Server_API.app.core.DB_Management.backends.base import ConnectionUnavailableError

pytestmark = pytest.mark.unit


@pytest.fixture
def collections_debug_messages():
    messages: list[tuple[str, bool]] = []
    sink = logger.add(
        lambda message: messages.append(
            (message.record["message"], message.record["exception"] is not None)
        ),
        level="DEBUG",
        filter=lambda record: (
            record["name"] == collections_feeds.__name__ and record["level"].name == "DEBUG"
        ),
    )
    try:
        yield messages
    finally:
        logger.remove(sink)


class _FakeFeedDb:
    def __init__(self) -> None:
        self.retirement_lookups: list[int] = []
        self.attachments: list[tuple[int, str, SimpleNamespace, bool]] = []

    def list_retired_job_schedule_ids(self, job_id: int) -> list[str]:
        self.retirement_lookups.append(job_id)
        return []

    def set_job_schedule_id(self, job_id: int, schedule_id: str, *, expected_job, retire_previous: bool) -> bool:
        self.attachments.append((job_id, schedule_id, expected_job, retire_previous))
        return True


class _FailingScheduler:
    def create(self, **kwargs):
        raise RuntimeError("scheduler backend exploded at /private/scheduler.db")


def _job_row() -> SimpleNamespace:
    return SimpleNamespace(
        id=9,
        user_id="42",
        name="Private Feed",
        schedule_expr="0 * * * *",
        schedule_timezone="UTC",
        active=True,
        wf_schedule_id=None,
        belongs_to_collections_feed=lambda source: source.id == 7,
    )


def _scheduled_job_row() -> SimpleNamespace:
    job = _job_row()
    job.wf_schedule_id = "schedule-private"
    return job


def _source_row(*, settings: dict | None = None, tags: list[str] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        id=7,
        name="Private Feed",
        url="https://example.com/feed.xml",
        source_type="rss",
        active=True,
        settings_json=collections_feeds.json.dumps(settings or {"collections_origin": collections_feeds.FEED_ORIGIN}),
        tags=tags or [],
        last_scraped_at=None,
        etag=None,
        last_modified=None,
        defer_until=None,
        status=None,
        consec_not_modified=0,
        consec_errors=0,
        created_at=None,
        updated_at=None,
    )


class _CreatingFeedDb:
    def ensure_default_watchlist(self):
        return SimpleNamespace(id=1)

    def transaction(self):
        return nullcontext()


class _ListingFeedDb:
    def list_collection_feeds(self, **kwargs):
        assert kwargs["limit"] == 1
        assert kwargs["offset"] == 1
        rows = [_source_row() for _ in range(3)]
        for index, row in enumerate(rows, start=1):
            row.id = index
        return rows[1:2], 3


async def test_list_feed_subscriptions_includes_canonical_page_pagination() -> None:
    response = await collections_feeds.list_feed_subscriptions(
        q=None,
        page=2,
        size=1,
        current_user=SimpleNamespace(id=42),
        db=_ListingFeedDb(),
    )

    assert response.total == 3
    assert [item.id for item in response.items] == [2]
    assert response.pagination.model_dump(mode="json") == {
        "mode": "page",
        "page": 2,
        "per_page": 1,
        "total": 3,
        "total_pages": 3,
        "has_more": True,
    }


def test_register_schedule_sanitizes_scheduler_failure_log(monkeypatch):
    from tldw_Server_API.app.services import workflows_scheduler

    persisted_ids: list[str] = []

    class _FallbackSchedulerDb:
        def __init__(self, *, user_id: int) -> None:
            assert user_id == 42

        def create_schedule(self, *, id: str, **kwargs) -> None:
            persisted_ids.append(id)

        def get_schedule(self, schedule_id: str):
            return None

        def delete_schedule(self, schedule_id: str, *, user_id: str):
            pytest.fail("successful attachment must not delete its schedule")

    fake_db = _FakeFeedDb()
    fake_logger = MagicMock()
    monkeypatch.setattr(workflows_scheduler, "get_workflows_scheduler", lambda: _FailingScheduler())
    monkeypatch.setattr(workflows_scheduler, "WorkflowsSchedulerDB", _FallbackSchedulerDb)
    monkeypatch.setattr(workflows_scheduler, "logger", fake_logger)

    job = _job_row()
    collections_feeds._register_schedule(fake_db, job, current_user=SimpleNamespace(id=42))

    fake_logger.debug.assert_called_once_with("Watchlist schedule registration failed")
    assert fake_db.retirement_lookups == [9]
    assert len(persisted_ids) == 1
    assert fake_db.attachments == [(9, persisted_ids[0], job, False)]
    assert fake_db.attachments[0][2] is job


def test_register_schedule_sanitizes_db_fallback_failure_log(monkeypatch):
    from tldw_Server_API.app.services import workflows_scheduler

    class _FailingFallbackSchedulerDb:
        def __init__(self, *, user_id: int) -> None:
            assert user_id == 42

        def create_schedule(self, **kwargs) -> None:
            raise RuntimeError("scheduler DB fallback exploded at /private/scheduler-fallback.db")

        def get_schedule(self, schedule_id: str):
            return None

    fake_logger = MagicMock()
    monkeypatch.setattr(workflows_scheduler, "get_workflows_scheduler", lambda: _FailingScheduler())
    monkeypatch.setattr(workflows_scheduler, "WorkflowsSchedulerDB", _FailingFallbackSchedulerDb)
    monkeypatch.setattr(workflows_scheduler, "logger", fake_logger)

    fake_db = _FakeFeedDb()
    collections_feeds._register_schedule(
        fake_db,
        _job_row(),
        current_user=SimpleNamespace(id=42),
    )

    assert fake_logger.debug.call_args_list == [
        call("Watchlist schedule registration failed"),
        call("Watchlist schedule DB fallback failed"),
    ]
    assert fake_db.retirement_lookups == [9]
    assert fake_db.attachments == []


def test_sync_job_schedule_sanitizes_scheduler_update_failure_log(monkeypatch, collections_debug_messages):
    from tldw_Server_API.app.services import workflows_scheduler

    class _UnavailableOwnerSchedulerDb:
        def __init__(self, *, user_id: int):
            if user_id != 42:
                pytest.fail("Schedule update used a different owner")

        def get_schedule(self, schedule_id: str):
            if schedule_id != "schedule-private":
                pytest.fail("Schedule update used a different schedule")
            raise RuntimeError("scheduler update exploded at /private/scheduler-update.db")

    monkeypatch.setattr(workflows_scheduler, "WorkflowsSchedulerDB", _UnavailableOwnerSchedulerDb)

    fake_db = _FakeFeedDb()
    collections_feeds._sync_job_schedule(
        fake_db,
        _scheduled_job_row(),
        current_user=SimpleNamespace(id=42),
        force=True,
    )

    assert fake_db.retirement_lookups == [9]
    assert fake_db.attachments == []
    assert collections_debug_messages == [("Collections feeds schedule update failed", False)]


def _capture_endpoint_log(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Collect endpoint log calls in an isolated recorder for this test."""
    captured = MagicMock()
    monkeypatch.setattr(collections_feeds, "logger", captured)
    return captured


async def test_create_feed_subscription_source_failure_log_is_sanitized(monkeypatch):
    class _FailingCreateSourceDb(_CreatingFeedDb):
        def create_collection_feed_source(self, **_kwargs):
            raise RuntimeError("collections source backend exploded at /private/feeds-source.db")

    fake_logger = _capture_endpoint_log(monkeypatch)

    with pytest.raises(HTTPException) as exc_info:
        await collections_feeds.create_feed_subscription(
            payload=CollectionsFeedCreateRequest(url="https://example.com/feed.xml", active=False),
            background_tasks=BackgroundTasks(),
            current_user=SimpleNamespace(id=42),
            db=_FailingCreateSourceDb(),
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "feed_create_failed"
    fake_logger.error.assert_called_once_with("collections_feeds_create_source_failed")
    rendered = " ".join(str(part) for call_args in fake_logger.error.call_args_list for part in call_args.args)
    assert "/private/feeds-source.db" not in rendered
    assert "exploded" not in rendered


async def test_create_feed_subscription_job_failure_log_is_sanitized(monkeypatch):
    class _FailingCreateJobDb(_CreatingFeedDb):
        def __init__(self) -> None:
            self.deleted_sources: list[int] = []

        def create_collection_feed_source(self, **kwargs):
            return SimpleNamespace(
                id=7,
                name=kwargs["name"],
                url=kwargs["url"],
                source_type=kwargs["source_type"],
                active=kwargs["active"],
                was_created=True,
            )

        def create_job(self, **_kwargs):
            raise RuntimeError("collections job backend exploded at /private/feeds-job.db")

        def delete_source(self, source_id: int) -> None:
            self.deleted_sources.append(source_id)

    fake_db = _FailingCreateJobDb()
    fake_logger = _capture_endpoint_log(monkeypatch)

    with pytest.raises(HTTPException) as exc_info:
        await collections_feeds.create_feed_subscription(
            payload=CollectionsFeedCreateRequest(url="https://example.com/feed.xml", active=False),
            background_tasks=BackgroundTasks(),
            current_user=SimpleNamespace(id=42),
            db=fake_db,
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "feed_create_failed"
    assert fake_db.deleted_sources == []
    fake_logger.error.assert_called_once_with("collections_feeds_create_job_failed")
    rendered = " ".join(str(part) for call_args in fake_logger.error.call_args_list for part in call_args.args)
    assert "/private/feeds-job.db" not in rendered
    assert "exploded" not in rendered


async def test_update_feed_subscription_source_failure_log_is_sanitized(monkeypatch):
    class _FailingUpdateSourceDb:
        def get_source(self, feed_id: int):
            assert feed_id == 7
            return _source_row()

        def update_source(self, feed_id: int, _patch: dict):
            assert feed_id == 7
            raise RuntimeError("collections update backend exploded at /private/feeds-update.db")

    fake_logger = _capture_endpoint_log(monkeypatch)

    with pytest.raises(HTTPException) as exc_info:
        await collections_feeds.update_feed_subscription(
            feed_id=7,
            payload=CollectionsFeedUpdateRequest(name="Updated Feed"),
            current_user=SimpleNamespace(id=42),
            db=_FailingUpdateSourceDb(),
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "feed_update_failed"
    fake_logger.error.assert_called_once_with("collections_feeds_update_source_failed")
    rendered = " ".join(str(part) for call_args in fake_logger.error.call_args_list for part in call_args.args)
    assert "/private/feeds-update.db" not in rendered
    assert "exploded" not in rendered


async def test_update_feed_subscription_tags_failure_log_is_sanitized(monkeypatch):
    class _FailingTagsDb:
        def get_source(self, feed_id: int):
            assert feed_id == 7
            return _source_row()

        def update_source(self, feed_id: int, _patch: dict):
            assert feed_id == 7
            return _source_row()

        def set_source_tags(self, feed_id: int, _tags: list[str]):
            assert feed_id == 7
            raise RuntimeError("collections tags backend exploded at /private/feeds-tags.db")

    fake_logger = _capture_endpoint_log(monkeypatch)
    monkeypatch.setattr("tldw_Server_API.app.core.Personalization.record_watchlist_source_updated", lambda **_kwargs: None)

    response = await collections_feeds.update_feed_subscription(
        feed_id=7,
        payload=CollectionsFeedUpdateRequest(tags=["private"]),
        current_user=SimpleNamespace(id=42),
        db=_FailingTagsDb(),
    )

    assert response.id == 7
    fake_logger.error.assert_called_once_with("collections_feeds_update_tags_failed")
    rendered = " ".join(str(part) for call_args in fake_logger.error.call_args_list for part in call_args.args)
    assert "/private/feeds-tags.db" not in rendered
    assert "exploded" not in rendered


async def test_update_feed_subscription_job_failure_log_is_sanitized(monkeypatch):
    settings = {
        "collections_origin": collections_feeds.FEED_ORIGIN,
        "collections_feed_job_id": 9,
    }

    class _FailingJobDb:
        def get_source(self, feed_id: int):
            assert feed_id == 7
            return _source_row(settings=settings)

        def get_job(self, job_id: int):
            assert job_id == 9
            return _job_row()

        def update_feed_and_job(self, source_id: int, _patch: dict, *, tags, expected_job, job_patch):
            assert source_id == 7
            assert tags is None
            assert expected_job.id == 9
            assert job_patch["schedule_expr"] == "*/15 * * * *"
            raise RuntimeError("collections job update backend exploded at /private/feeds-job-update.db")

    fake_logger = _capture_endpoint_log(monkeypatch)
    monkeypatch.setattr("tldw_Server_API.app.core.Personalization.record_watchlist_source_updated", lambda **_kwargs: None)

    with pytest.raises(HTTPException) as exc:
        await collections_feeds.update_feed_subscription(
            feed_id=7,
            payload=CollectionsFeedUpdateRequest(schedule_expr="*/15 * * * *"),
            current_user=SimpleNamespace(id=42),
            db=_FailingJobDb(),
        )

    assert exc.value.status_code == 400
    assert exc.value.detail == "feed_update_failed"
    fake_logger.error.assert_called_once_with("collections_feeds_update_job_failed")
    rendered = " ".join(str(part) for call_args in fake_logger.error.call_args_list for part in call_args.args)
    assert "/private/feeds-job-update.db" not in rendered
    assert "exploded" not in rendered


async def test_create_feed_subscription_first_run_failure_log_is_sanitized(monkeypatch, collections_debug_messages):
    from tldw_Server_API.app.core.Watchlists import pipeline as pipeline_module

    class _CreateFeedDb(_CreatingFeedDb):
        def __init__(self) -> None:
            self.source = _source_row(settings={"collections_origin": collections_feeds.FEED_ORIGIN})
            self.job = _job_row()

        def create_collection_feed_source(self, **kwargs):
            self.source = _source_row(tags=kwargs["tags"])
            self.source.was_created = True
            return self.source

        def create_job(self, **_kwargs):
            return self.job

        def update_source(self, _source_id: int, patch: dict, *, connection=None):
            self.source = _source_row(settings=collections_feeds.json.loads(patch["settings_json"]))
            return self.source

        def get_source(self, _source_id: int):
            return self.source

        def get_job(self, _job_id: int):
            return self.job

    async def _raise_first_run(*_args, **_kwargs):
        raise RuntimeError("watchlist pipeline exploded at /private/feeds-first-run.db")

    background_tasks = BackgroundTasks()
    monkeypatch.setattr(
        "apscheduler.triggers.cron.CronTrigger.from_crontab",
        lambda *_args, **_kwargs: SimpleNamespace(
            timezone=timezone.utc, get_next_fire_time=lambda *_args: None,
        ),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.services.workflows_scheduler.register_watchlist_schedule",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Personalization.record_watchlist_source_created", lambda **_kwargs: None)
    monkeypatch.setattr(pipeline_module, "run_watchlist_job", _raise_first_run)

    response = await collections_feeds.create_feed_subscription(
        payload=CollectionsFeedCreateRequest(url="https://example.com/feed.xml", active=True),
        background_tasks=background_tasks,
        current_user=SimpleNamespace(id=42),
        db=_CreateFeedDb(),
    )
    await background_tasks()

    assert response.id == 7
    assert collections_debug_messages == [("collections_feeds_first_run_failed", False)]
    rendered = " ".join(message for message, _ in collections_debug_messages)
    assert "/private/feeds-first-run.db" not in rendered
    assert "exploded" not in rendered
    assert "9" not in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("with_job", [False, True])
async def test_url_edit_checks_validated_source_inside_the_chosen_write(monkeypatch, with_job):
    source = _source_row(settings={
        "collections_origin": collections_feeds.FEED_ORIGIN,
        "collections_feed_job_id": 9,
    })
    db = MagicMock()
    db.get_source.return_value = source
    db.get_job.return_value = _job_row()
    write = db.update_feed_and_job if with_job else db.update_source
    write.side_effect = collections_feeds.WatchlistSourceConflictError()

    async def validate(url, tenant):
        assert url == "https://example.com/new.xml"
        return None

    monkeypatch.setattr(collections_feeds, "feed_validation_error", validate)
    with pytest.raises(HTTPException) as exc:
        await collections_feeds.update_feed_subscription(
            feed_id=7,
            payload=CollectionsFeedUpdateRequest(
                url="https://example.com/new.xml", active=False if with_job else None,
            ),
            current_user=SimpleNamespace(id=42),
            db=db,
        )
    assert exc.value.status_code == 409
    write.assert_called_once()
    assert write.call_args.kwargs["expected_source"] is source
    (db.update_source if with_job else db.update_feed_and_job).assert_not_called()
    db.set_job_history.assert_not_called()


@pytest.mark.parametrize("operation", ["create", "update-source", "update-job"])
def test_feed_write_without_a_connection_is_unavailable_not_a_bad_request(operation):
    settings = {"collections_origin": collections_feeds.FEED_ORIGIN, "collections_feed_job_id": 9}

    def exhausted(*_args, **_kwargs):
        raise ConnectionUnavailableError("driver text")

    db = SimpleNamespace(
        ensure_default_watchlist=exhausted, update_source=exhausted, update_feed_and_job=exhausted,
        get_source=lambda _feed_id: _source_row(settings=settings if operation == "update-job" else None),
        get_job=lambda _job_id: _job_row(),
    )
    app = FastAPI(exception_handlers=dict(app_main.app.exception_handlers))
    app.include_router(collections_feeds.router)
    app.dependency_overrides[collections_feeds.get_request_user] = lambda: SimpleNamespace(id=42)
    app.dependency_overrides[collections_feeds.get_watchlists_db_for_user] = lambda: db
    client = TestClient(app, raise_server_exceptions=False)

    if operation == "create":
        response = client.post("/collections/feeds", json={"url": "https://example.com/feed.xml", "active": False})
    else:
        payload = {"name": "Updated"} if operation == "update-source" else {"schedule_expr": "*/15 * * * *"}
        response = client.patch("/collections/feeds/7", json=payload)

    assert (response.status_code, response.json()) == (503, {"detail": "database_unavailable"})
