from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summarization
from tldw_Server_API.app.core.Watchlists import output_enrichment_handler


pytestmark = pytest.mark.unit


class RecordingScheduler:
    def __init__(self, *, fail_submit: bool = False) -> None:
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
async def test_schedule_output_enrichment_uses_fallback_when_scheduler_submit_fails():
    scheduler = RecordingScheduler(fail_submit=True)
    fallback_calls: list[tuple[Any, dict[str, Any]]] = []

    def fallback_submitter(func, **kwargs):
        fallback_calls.append((func, kwargs))

    result = await output_enrichment_handler.schedule_output_enrichment(
        output_id=88,
        user_id=777,
        summary_config={"enabled": True},
        scheduler=scheduler,
        fallback_submitter=fallback_submitter,
    )

    assert result.status == "fallback_scheduled"
    assert result.reason == "scheduler_submit_failed"
    assert result.submitted is False
    assert fallback_calls == [
        (
            output_enrichment_handler.enrich_output,
            {
                "output_id": 88,
                "user_id": 777,
                "summary_config": {"enabled": True},
            },
        )
    ]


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

    def get_content_item(self, item_id: int) -> SimpleNamespace:
        return SimpleNamespace(id=item_id, title=f"Story {item_id}", url="", summary=f"About {item_id}", tags=["tech"])

    def update_output_artifact_metadata(self, output_id: int, metadata_json: str) -> None:
        self.saved.append(json.loads(metadata_json))


@pytest.fixture
def enrichment(monkeypatch: pytest.MonkeyPatch) -> tuple[_Adapter, _CollectionsDB]:
    adapter, db = _Adapter(), _CollectionsDB()
    monkeypatch.setattr(summarization, "get_registry", lambda: SimpleNamespace(get_adapter=lambda _provider: adapter))
    monkeypatch.setattr(CollectionsDatabase, "for_user", staticmethod(lambda user_id: db))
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
        title="Story",
        summary=source,
        content_hash=None,
        word_count=None,
        published_at=None,
        tags=["News"],
    )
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
