from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summarization
from tldw_Server_API.app.core.Watchlists import output_enrichment_handler

pytestmark = pytest.mark.unit


class RecordingScheduler:
    def __init__(self, *, fail_submit: bool = False) -> None:
        self.worker_pool = SimpleNamespace(get_status=lambda: {"workers_by_queue": {"watchlists": 1}})
        self.fail_submit = fail_submit
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    async def submit(self, *args, **kwargs) -> str:
        self.calls.append((args, kwargs))
        if self.fail_submit:
            raise RuntimeError("scheduler unavailable")
        return "task_enrich_123"


@pytest.mark.asyncio
async def test_schedule_output_enrichment_submits_scheduler_task():
    scheduler = RecordingScheduler()
    grouping = SimpleNamespace(model_dump=lambda: {"group_by": "topic"})

    result = await output_enrichment_handler.schedule_output_enrichment(
        output_id=77,
        user_id=555,
        grouping_config=grouping,
        summary_config={"enabled": True, "llm_provider": "mock"},
        scheduler=scheduler,
    )

    assert result.status == "submitted"
    assert result.task_id == "task_enrich_123"
    assert result.submitted is True
    assert len(scheduler.calls) == 1
    args, kwargs = scheduler.calls[0]
    assert args == ("watchlists_enrich_output",)
    assert kwargs["queue_name"] == "watchlists"
    assert kwargs["idempotency_key"] == "watchlists-output-enrichment:555:77"
    assert kwargs["max_retries"] == 1
    assert kwargs["metadata"] == {
        "source": "watchlists_output_enrichment",
        "watchlist_output_id": 77,
        "user_id": "555",
    }
    assert kwargs["payload"] == {
        "output_id": 77,
        "user_id": 555,
        "grouping_config": {"group_by": "topic"},
        "summary_config": {"enabled": True, "llm_provider": "mock"},
    }


@pytest.mark.asyncio
async def test_scheduler_outage_leaves_durable_intent_for_recovery():
    scheduler = RecordingScheduler(fail_submit=True)
    result = await output_enrichment_handler.schedule_output_enrichment(
        output_id=88, user_id=777, scheduler=scheduler,
    )
    assert result.status == "queue_unavailable"
    assert result.reason == "scheduler_submit_failed"


# --- enrich_output through the real analyze() (TASK-13636) ---


class _Adapter:
    """The provider adapter below analyze(): replies, or raises the quota refusal."""

    def __init__(self) -> None:
        self.error: BaseException | None = None

    def chat(self, request, timeout=None):
        if self.error is not None:
            raise self.error
        return {"choices": [{"message": {"content": "Model summary."}}]}


class _CollectionsDB:
    """An output with two items; records each metadata write."""

    def __init__(self) -> None:
        self.saved: list[dict[str, Any]] = []

    def get_output_artifact(self, output_id: int) -> SimpleNamespace:
        return SimpleNamespace(metadata_json=json.dumps({"item_ids": [1, 2]}))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def patch_output_artifact_metadata(self, output_id: int, *, updates, **kwargs) -> None:
        self.saved.append(updates)


@pytest.fixture
def enrichment(monkeypatch: pytest.MonkeyPatch) -> tuple[_Adapter, _CollectionsDB]:
    adapter, db = _Adapter(), _CollectionsDB()
    monkeypatch.setattr(summarization, "get_registry", lambda: SimpleNamespace(get_adapter=lambda _provider: adapter))
    monkeypatch.setattr(CollectionsDatabase, "for_user", staticmethod(lambda user_id: db))
    rows = [SimpleNamespace(id=i, title=f"Story {i}", url="", summary=f"About {i}",
                            tags=lambda: ["tech"], source_id=1) for i in (1, 2)]
    monkeypatch.setattr(WatchlistsDatabase, "for_user", lambda owner: SimpleNamespace(get_items_by_ids=lambda ids: rows))
    return adapter, db


_SUMMARY = {"llm_provider": "openai", "llm_model": "test-model", "per_group_summaries": True}


async def test_enrich_output_stores_the_model_summaries(enrichment) -> None:
    _adapter, db = enrichment
    await output_enrichment_handler.enrich_output(
        output_id=5, user_id=7, grouping_config={"group_by": "tag"}, summary_config=_SUMMARY
    )
    assert db.saved[-1]["enrichment_status"] == "completed"
    assert db.saved[-1]["briefing_summary_text"] == "Model summary."
    assert db.saved[-1]["enriched_groups"][0]["summary"] == "Model summary."


async def test_enrich_output_records_a_refused_summary_as_failed(enrichment) -> None:
    adapter, db = enrichment
    adapter.error = LLMQuotaExceededError(
        category="llm_tokens_month", current=12, limit=10, message="over", retry_after=60
    )
    await output_enrichment_handler.enrich_output(
        output_id=5, user_id=7, grouping_config={"group_by": "tag"}, summary_config=_SUMMARY
    )
    assert db.saved[-1]["enrichment_status"] == "failed"
    assert "limit_exceeded" in db.saved[-1]["enrichment_error"]


async def test_enrich_output_records_a_refused_topic_grouping_as_failed(enrichment) -> None:
    adapter, db = enrichment
    adapter.error = LLMQuotaExceededError(
        category="llm_tokens_month", current=12, limit=10, message="over", retry_after=60
    )
    await output_enrichment_handler.enrich_output(
        output_id=5,
        user_id=7,
        grouping_config={"group_by": "topic", "topic_llm_provider": "openai", "topic_llm_model": "test-model"},
    )
    assert db.saved[-1]["enrichment_status"] == "failed"
    assert "limit_exceeded" in db.saved[-1]["enrichment_error"]

@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def stored_enrichment(request, monkeypatch, tmp_path):
    """Run the registered worker with real output metadata and a scripted provider."""
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.Scheduler.handlers import watchlists

    user_id = 29
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        request.addfinalizer(backend.get_pool().close_all)
        monkeypatch.setattr(
            CollectionsDatabase, "for_user", lambda owner: CollectionsDatabase.from_backend(owner, backend)
        )
    db = CollectionsDatabase.for_user(user_id)
    source = "Evidence {data} and {text}."
    item = db.upsert_content_item(
        origin="watchlist",
        url="https://example.test/summary",
        canonical_url=None,
        domain=None,
        title="Collections decoy",
        summary="Collections text",
        content_hash=None,
        word_count=None,
        published_at=None,
        tags=["News"],
    )
    monkeypatch.setattr(WatchlistsDatabase, "for_user", lambda owner: WatchlistsDatabase(owner, backend=db.backend))

    def seed(owner, title, text, tag):
        watch = WatchlistsDatabase.for_user(owner)
        feed = watch.create_source(name="Feed", url=f"https://example.test/{owner}", source_type="rss")
        job = watch.create_job(
            name="Digest", description=None, scope_json=None, schedule_expr=None, schedule_timezone=None,
            active=True, max_concurrency=None, per_host_delay_ms=None, retry_policy_json=None, output_prefs_json=None,
        )
        run = watch.create_run(job.id)
        return watch.record_scraped_item(
            run_id=run.id, job_id=job.id, source_id=feed.id, media_id=None, media_uuid=None,
            url=f"https://example.test/{owner}/story", title=title, summary=text, published_at=None,
            tags=[tag], status="ingested",
        )

    selected = seed(user_id, "Story", source, "News")
    foreign = seed(user_id + 1, "Foreign", "Foreign text", "Foreign")
    assert item.id == selected.id
    output = db.create_output_artifact(
        type_="briefing",
        title="Daily",
        format_="md",
        storage_path="daily.md",
        metadata_json=json.dumps(
            {"item_ids": [item.id], "summary_status": "pending", "group_summary_status": "pending"}
        ),
    )
    payload = {
        "user_id": user_id,
        "output_id": output.id,
        "grouping_config": {"group_by": "tag"},
        "summary_config": {
            "llm_provider": "openai",
            "llm_model": "reader-model",
            "per_group_summaries": True,
            "per_group_prompt": "Group: {text}",
            "prompt": "Briefing: {text}",
        },
    }
    replies = {"Group": "Group answer {ok}", "Briefing": "Briefing answer"}
    requests = []

    def chat(request, timeout=None):
        prompt = request["messages"][0]["content"]
        requests.append((request["model"], prompt))
        response = replies[prompt.split(":", 1)[0]]
        if isinstance(response, Exception):
            raise response
        return {"choices": [{"message": {"content": response}}]}

    providers = {"openai": SimpleNamespace(chat=chat)}
    monkeypatch.setattr(summarization, "get_registry", lambda: SimpleNamespace(get_adapter=providers.get))

    def metadata():
        return json.loads(CollectionsDatabase.for_user(user_id).get_output_artifact(output.id).metadata_json)

    return SimpleNamespace(
        run=lambda: watchlists.watchlists_enrich_output(payload),
        metadata=metadata,
        replies=replies,
        requests=requests,
        source=source,
        db=db,
        selected=selected,
        foreign=foreign,
        id=output.id,
        payload=payload,
    )


async def test_registered_enrichment_passes_custom_prompts_and_renders_the_adapter_answers(stored_enrichment):
    job = stored_enrichment
    assert await job.run() == {"output_id": job.id, "status": "completed"}
    assert job.requests == [
        ("reader-model", f"Group: - Story: {job.source}"),
        ("reader-model", "Briefing: **News**: Group answer {ok}"),
    ]
    state = job.metadata()
    assert state["enriched_groups"][0]["summary"] == "Group answer {ok}"
    assert state["briefing_summary_text"] == "Briefing answer"


@pytest.mark.parametrize(
    ("failed_phase", "status", "other_status", "error"),
    [
        ("Group", "group_summary_status", "summary_status", TimeoutError("temporary upstream detail")),
        ("Briefing", "summary_status", "group_summary_status", "   "),
    ],
)
async def test_transient_enrichment_is_retryable_and_clears_previous_failure(
    stored_enrichment, failed_phase, status, other_status, error
):
    job = stored_enrichment
    normal = job.replies[failed_phase]
    job.replies[failed_phase] = error
    with pytest.raises(RuntimeError, match="provider_failure"):
        await job.run()
    state = job.metadata()
    assert (state["enrichment_status"], state[status], state[other_status]) == ("failed", "failed", "completed")
    assert "temporary upstream detail" not in state["enrichment_error"]
    job.replies[failed_phase] = normal

    assert await job.run() == {"output_id": job.id, "status": "completed"}
    state = job.metadata()
    assert (state[status], state[other_status], state["briefing_summary_text"]) == (
        "completed",
        "completed",
        "Briefing answer",
    )
    assert "enrichment_error" not in state


async def test_permanent_provider_failure_is_reported_without_scheduling_a_retry(stored_enrichment):
    from tldw_Server_API.app.core.exceptions import ChatAuthenticationError

    job = stored_enrichment
    job.replies["Briefing"] = ChatAuthenticationError("upstream credentials detail", provider="openai")
    assert await job.run() == {"output_id": job.id, "status": "failed"}
    state = job.metadata()
    assert state["summary_status"] == state["enrichment_status"] == "failed"
    assert "upstream credentials detail" not in state["enrichment_error"]

async def test_refusal_after_a_previous_success_updates_the_attempted_phase(stored_enrichment):
    from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal

    job = stored_enrichment
    assert (await job.run())["status"] == "completed"
    state = job.metadata()
    state["enrichment_status"] = "pending"
    job.db.update_output_artifact_metadata(job.id, metadata_json=json.dumps(state))
    job.replies["Briefing"] = LLMPolicyRefusal("blocked")
    assert (await job.run())["status"] == "failed"
    state = job.metadata()
    assert (state["summary_status"], state["group_summary_status"]) == ("failed", "completed")


async def test_fresh_output_briefing_refusal_preserves_enriched_groups(stored_enrichment):
    from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal

    job = stored_enrichment
    job.replies["Briefing"] = LLMPolicyRefusal("blocked")
    assert (await job.run())["status"] == "failed"
    state = job.metadata()
    assert (state["summary_status"], state["group_summary_status"]) == ("failed", "completed")
    assert state["enriched_groups"][0]["summary"] == "Group answer {ok}"

async def test_empty_group_only_enrichment_is_not_completed_or_retried(stored_enrichment):
    job = stored_enrichment
    job.payload.pop("grouping_config")
    job.payload["summary_config"]["enabled"] = False
    assert (await job.run())["status"] == "failed"
    assert job.metadata()["group_summary_status"] == "failed"
    assert job.requests == []


async def test_enrichment_reuses_bounded_owner_scoped_item_pages(stored_enrichment, monkeypatch):
    from tldw_Server_API.app.services import outputs_service

    job = stored_enrichment
    missing = list(range(1000, 1501))
    ordered = [job.foreign.id, job.selected.id, *missing, job.selected.id]
    state = job.metadata()
    state.update(item_ids=ordered, enrichment_status="pending",
                 _enrichment_grouping_config={"group_by": "topic", "topic_llm_provider": "mock"},
                 _enrichment_summary_config={"llm_provider": "mock"})
    job.db.update_output_artifact_metadata(job.id, metadata_json=json.dumps(state))
    calls = []
    reads = []
    original = WatchlistsDatabase.get_items_by_ids

    def page(db, ids):
        reads.append((db.user_id, len(ids)))
        return original(db, ids)

    async def classify(items, **kwargs):
        calls.append([(row["id"], row["title"], row["tags"]) for row in items])
        return []  # Topic classification falls back to Watchlists tags.

    async def summarize(items, **kwargs):
        calls.append([(row["id"], row["title"], row["tags"]) for row in items])
        return "ready"

    monkeypatch.setattr(WatchlistsDatabase, "get_items_by_ids", page)
    monkeypatch.setattr(outputs_service, "classify_items_by_topic", classify)
    monkeypatch.setattr(outputs_service, "generate_briefing_summary", summarize)
    job.payload.pop("grouping_config")
    job.payload.pop("summary_config")
    assert (await job.run())["status"] == "completed"
    expected = [(i, "Story", ["News"]) if i == job.selected.id else (i, f"Item {i}", []) for i in ordered]
    assert calls == [expected, expected]
    assert reads == [("29", 500), ("29", 3)]
    assert job.metadata()["grouping_status"] == "fallback_tag"
    assert (await job.run())["status"] == "completed"
    assert calls == [expected, expected]


async def test_scheduler_observes_failed_terminal_write_and_replay(stored_enrichment, monkeypatch):
    job = stored_enrichment
    state = job.metadata()
    state.update(enrichment_status="pending", _enrichment_summary_config=job.payload["summary_config"])
    job.db.update_output_artifact_metadata(job.id, metadata_json=json.dumps(state))
    with monkeypatch.context() as patch:
        def unavailable(*args, **kwargs):
            raise RuntimeError("terminal write unavailable")
        patch.setattr(CollectionsDatabase, "update_output_artifact_metadata", unavailable)
        with pytest.raises(RuntimeError, match="terminal write unavailable"):
            await job.run()
    assert job.metadata()["enrichment_status"] == "pending"
    assert (await job.run())["status"] == "completed"
    assert job.metadata()["briefing_summary_text"] == "Briefing answer"


def test_pending_index_handles_legacy_json_and_empty_history(stored_enrichment, record_property):
    from tldw_Server_API.app.core.DB_Management import watchlist_enrichment_index as index
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

    job = stored_enrichment
    db = job.db
    postgres = db.backend_type == BackendType.POSTGRESQL
    ids = []
    pending = {"origin": "watchlists", "enrichment_status": "pending", "_enrichment_summary_config": {"enabled": True}}
    for name, meta in [
        ("malformed", "{oops:pending"), ("null", "null"), ("array", "[]"),
        ("eligible", json.dumps(pending, indent=3)), ("variant", json.dumps({**pending, "variant_of": job.id})),
        ("empty", json.dumps({**pending, "_enrichment_summary_config": None})),
    ]:
        row = db.create_output_artifact(type_="briefing", title=name, format_="md", storage_path=name, metadata_json=meta)
        if name == "eligible":
            ids.append(row.id)

    deleted = db.create_output_artifact(
        type_="briefing", title="deleted", format_="md", storage_path="deleted.md", metadata_json=json.dumps(pending),
    )
    assert db.delete_output_artifact(deleted.id)
    db.backend.execute("DROP INDEX idx_outputs_watchlist_enrichment_pending")
    if postgres:
        legacy = index.inspect_postgres_page(db.backend, int(db.user_id), 0, 0)
    else:
        legacy = index.inspect_sqlite_page(Path(db.backend.config.sqlite_path), int(db.user_id), 0, 0)
    assert legacy.pending == ids

    db.backend.execute(
        "INSERT INTO outputs(user_id, type, title, format, storage_path, created_at, metadata_json) "
        "SELECT ?, 'briefing', 'history' || n, 'md', 'history.md', 'now', '{}' FROM "
        "(WITH RECURSIVE nums(n) AS (VALUES(1) UNION ALL SELECT n + 1 FROM nums WHERE n < 2000) "
        "SELECT n FROM nums) AS generated",
        (db.user_id,),
    )
    index.ensure_pending_index(db.backend)
    sql = index.pending_query(postgres)
    assert [int(row["id"]) for row in db.backend.execute(sql, (db.user_id, 0, 100)).rows] == ids
    db.patch_output_artifact_metadata(ids[0], updates={"enrichment_status": "completed"})
    assert db.backend.execute(sql, (db.user_id, 0, 100)).rows == []
    if postgres:
        db.backend.execute("ANALYZE outputs")
    plan = db.backend.execute(("EXPLAIN " if postgres else "EXPLAIN QUERY PLAN ") + sql, (db.user_id, 0, 100)).rows
    record_property("empty_owner_pending_query_plan", str(plan))
    assert index.INDEX_NAME in str(plan)


def test_unindexed_recovery_pages_cross_malformed_rows_without_bootstrapping_unrelated_files(tmp_path, monkeypatch):
    import sqlite3

    from tldw_Server_API.app.core.DB_Management import watchlist_enrichment_index as index
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    path = DatabasePaths.get_media_db_path(12)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE unrelated(id INTEGER PRIMARY KEY)")
    before = path.stat().st_mtime_ns
    assert index.inspect_sqlite_page(path, 12, 0, 0).pending == []
    assert path.stat().st_mtime_ns == before
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT name FROM sqlite_master").fetchall() == [("unrelated",)]
        conn.execute("CREATE TABLE outputs(id INTEGER PRIMARY KEY, user_id TEXT, metadata_json TEXT, deleted INTEGER)")
        conn.executemany("INSERT INTO outputs VALUES (?, '12', 'invalid', 0)", [(i,) for i in range(1, 105)])
        meta = {"origin": "watchlists", "enrichment_status": "pending", "_enrichment_summary_config": {"enabled": True}}
        conn.execute("UPDATE outputs SET metadata_json=?, deleted=1 WHERE id=5", (json.dumps(meta),))
        conn.execute("INSERT INTO outputs VALUES (105, '12', ?, 0)", (json.dumps(meta, indent=2),))
    first = index.inspect_sqlite_page(path, 12, 0, 0)
    assert first.pending == [] and first.legacy_cursor == 100
    second = index.inspect_sqlite_page(path, 12, 0, first.legacy_cursor)
    assert second.pending == [105]


async def test_restart_marks_exhausted_delivery_and_retries_after_failed_projection(stored_enrichment, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.services import watchlist_output_enrichment_recovery as recovery

    job = stored_enrichment
    db = job.db
    meta = {"origin": "watchlists", "enrichment_status": "pending", "_enrichment_summary_config": {"enabled": True}}
    ids = []
    for i in range(103):
        row = db.create_output_artifact(type_="briefing", title=f"pending{i}", format_="md",
                                        storage_path="saved.md", metadata_json=json.dumps(meta))
        ids.append(row.id)
    store = db.backend if db.backend_type == BackendType.POSTGRESQL else Path(db.backend.config.sqlite_path)

    async def owners():
        yield 29, store, ("test", 29)

    class Exhausted(RecordingScheduler):
        async def submit(self, name, *, payload, **kwargs):
            return str(payload["output_id"])

        async def get_task(self, task_id):
            if self.interrupt and task_id == str(ids[0]):
                raise RuntimeError("queue unavailable for first output")
            return SimpleNamespace(status=SimpleNamespace(value="dead"))

    queue = Exhausted()
    queue.interrupt = True
    monkeypatch.setattr(recovery, "_owners", owners)
    await recovery.redrive_pending_output_enrichments(queue)
    def state(output_id):
        return json.loads(db.get_output_artifact(output_id).metadata_json)
    assert state(ids[0]) == meta
    assert all(state(output_id)["enrichment_error"] == "scheduler_dead" for output_id in ids[1:])
    queue.interrupt = False
    await recovery.redrive_pending_output_enrichments(queue)
    assert state(ids[0])["enrichment_error"] == "scheduler_dead"


@pytest.mark.parametrize(
    ("group_by", "expected"),
    [("tag", [("Alpha", 2), ("Zebra", 2), ("0 missing", 1)]), ("source", [("Feed", 2), ("0 missing", 1)])],
)
async def test_persisted_grouping_options_and_owned_source_names(stored_enrichment, monkeypatch, group_by, expected):
    from tldw_Server_API.app.services import outputs_service

    job = stored_enrichment
    job.db.backend.execute("UPDATE scraped_items SET tags_json=? WHERE id=?", (json.dumps(["Zebra", "Alpha"]), job.selected.id))
    meta = {
        "origin": "watchlists", "enrichment_status": "pending", "item_ids": [job.selected.id, job.selected.id, 999],
        "_enrichment_grouping_config": {
            "group_by": group_by, "multi_tag_mode": "duplicate", "ungrouped_label": "0 missing", "sort_groups_by": "item_count",
        },
        "_enrichment_summary_config": {"llm_provider": "mock"},
    }
    job.db.update_output_artifact_metadata(job.id, metadata_json=json.dumps(meta))
    job.payload.pop("grouping_config")
    job.payload.pop("summary_config")
    grouped = []
    source_reads = []
    sources = WatchlistsDatabase.get_sources_by_ids

    async def summary(items, *, groups, **kwargs):
        grouped.append([(group["name"], group["item_count"]) for group in groups])
        return "ready"

    def read_sources(db, ids):
        source_reads.append((db.user_id, list(ids)))
        return sources(db, ids)

    monkeypatch.setattr(outputs_service, "generate_briefing_summary", summary)
    monkeypatch.setattr(WatchlistsDatabase, "get_sources_by_ids", read_sources)
    assert (await job.run())["status"] == "completed"
    assert grouped == [expected]
    assert source_reads == ([("29", [job.selected.source_id])] if group_by == "source" else [])


def test_output_selection_preserves_order_and_checks_every_page() -> None:
    """Report creation and enrichment must agree even across a page boundary."""
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints.watchlists import _select_output_items
    from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import WatchlistOutputCreateRequest

    reads = []

    def fetch(ids: list[int]) -> list[SimpleNamespace]:
        reads.append(len(ids))
        return [SimpleNamespace(id=i, run_id=7) for i in reversed(ids) if i != 502]

    db = SimpleNamespace(get_items_by_ids=fetch)
    ids = list(range(501, 0, -1))
    request = WatchlistOutputCreateRequest(run_id=7, item_ids=[*ids, 501])
    assert [row.id for row in _select_output_items(db, request)] == ids
    assert reads == [500, 1]

    missing = WatchlistOutputCreateRequest(run_id=7, item_ids=[*ids, 502])
    with pytest.raises(HTTPException) as error:
        _select_output_items(db, missing)
    assert error.value.detail == "items_not_found"
