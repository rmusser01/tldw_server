from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.exceptions import InvalidStoragePathError, LLMQuotaExceededError
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summarization
from tldw_Server_API.app.services import outputs_service


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ingest_output_to_media_db_uses_media_repository_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    media_db = object()

    class _FakeRepo:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def add_media_with_keywords(self, **kwargs):
            self.calls.append(kwargs)
            return 88, "media-uuid", "stored"

    fake_repo = _FakeRepo()
    seen_db: list[object] = []

    def _fake_get_media_repository(db):
        seen_db.append(db)
        return fake_repo

    monkeypatch.setattr(outputs_service, "get_media_repository", _fake_get_media_repository, raising=False)

    media_id = await outputs_service._ingest_output_to_media_db(
        media_db=media_db,
        output_id=17,
        title="Weekly Briefing",
        content="Rendered body",
        output_type="briefing",
        output_format="md",
        storage_path="weekly.md",
        template_id=9,
        run_id=33,
        item_ids=[1, 2],
        tags=["watchlist", "briefing"],
        variant_of=5,
    )

    assert media_id == 88
    assert seen_db == [media_db]
    assert len(fake_repo.calls) == 1
    payload = fake_repo.calls[0]
    assert payload["url"] == "output://17"
    assert payload["title"] == "Weekly Briefing"
    assert payload["media_type"] == "output_briefing"
    assert payload["content"] == "Rendered body"
    assert payload["keywords"] == ["watchlist", "briefing"]
    assert payload["transcription_model"] == "output"
    assert payload["overwrite"] is False
    assert payload["ingestion_date"]
    assert json.loads(str(payload["safe_metadata"])) == {
        "output_id": 17,
        "output_type": "briefing",
        "output_format": "md",
        "storage_path": "weekly.md",
        "template_id": 9,
        "run_id": 33,
        "item_ids": [1, 2],
        "variant_of": 5,
    }


@pytest.mark.unit
def test_infer_output_tts_provider_from_model_omnivoice() -> None:
    assert outputs_service._infer_output_tts_provider_from_model("omnivoice") == "omnivoice"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_resolve_tts_generation_defaults_preserves_explicit_omnivoice() -> None:
    resolved_model, resolved_voice, resolved_speed = await outputs_service._resolve_tts_generation_defaults(
        tts_model="omnivoice",
        tts_voice=None,
        template_row=SimpleNamespace(
            metadata_json=json.dumps(
                {
                    "tts_default_model": outputs_service.DEFAULT_KITTEN_TTS_MODEL,
                    "tts_default_voice": outputs_service.DEFAULT_KITTEN_TTS_VOICE,
                    "tts_default_speed": 1.25,
                }
            )
        ),
    )

    assert resolved_model == "omnivoice"
    assert resolved_voice == "auto"
    assert resolved_speed == 1.25


@pytest.mark.unit
@pytest.mark.asyncio
async def test_resolve_tts_generation_defaults_template_selected_omnivoice_forces_auto_voice() -> None:
    resolved_model, resolved_voice, resolved_speed = await outputs_service._resolve_tts_generation_defaults(
        tts_model=None,
        tts_voice=None,
        template_row=SimpleNamespace(
            metadata_json=json.dumps(
                {
                    "tts_default_model": "omnivoice",
                    "tts_default_voice": "legacy-template-voice",
                    "tts_default_speed": 0.9,
                }
            )
        ),
    )

    assert resolved_model == "omnivoice"
    assert resolved_voice == "auto"
    assert resolved_speed == 0.9


@pytest.mark.unit
@pytest.mark.asyncio
async def test_resolve_tts_generation_defaults_template_selected_omnivoice_preserves_explicit_voice() -> None:
    resolved_model, resolved_voice, resolved_speed = await outputs_service._resolve_tts_generation_defaults(
        tts_model=None,
        tts_voice="caller-selected",
        template_row=SimpleNamespace(
            metadata_json=json.dumps(
                {
                    "tts_default_model": "omnivoice",
                    "tts_default_voice": "legacy-template-voice",
                    "tts_default_speed": 0.9,
                }
            )
        ),
    )

    assert resolved_model == "omnivoice"
    assert resolved_voice == "caller-selected"
    assert resolved_speed == 0.9


@pytest.mark.unit
@pytest.mark.asyncio
async def test_resolve_tts_generation_defaults_omnivoice_blank_voice_falls_back_to_auto() -> None:
    resolved_model, resolved_voice, resolved_speed = await outputs_service._resolve_tts_generation_defaults(
        tts_model="omnivoice",
        tts_voice="   ",
        template_row=SimpleNamespace(metadata_json=None),
    )

    assert resolved_model == "omnivoice"
    assert resolved_voice == outputs_service.DEFAULT_OMNIVOICE_TTS_VOICE
    assert resolved_speed is None


# --- LLM summaries through the real analyze() (TASK-13636) ---


class _Adapter:
    """The provider adapter below analyze(): records each request and replies or raises."""

    def __init__(self) -> None:
        self.reply = "Model summary."
        self.error: BaseException | None = None
        self.requests: list[dict] = []

    def chat(self, request, timeout=None):
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return {"choices": [{"message": {"content": self.reply}}]}

    def sent(self) -> str:
        """The user message of the only request."""
        assert len(self.requests) == 1
        return self.requests[0]["messages"][0]["content"]


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> _Adapter:
    fake = _Adapter()
    monkeypatch.setattr(summarization, "get_registry", lambda: SimpleNamespace(get_adapter=lambda _provider: fake))
    return fake


def _refusal() -> LLMQuotaExceededError:
    return LLMQuotaExceededError(
        category="llm_tokens_month", current=12, limit=10, message="LLM token quota exceeded", retry_after=60
    )


_LLM = {"api_name": "openai", "model_override": "test-model"}


@pytest.mark.unit
def test_summarize_single_article_returns_the_model_summary_and_sends_the_text_once(adapter: _Adapter) -> None:
    assert outputs_service._summarize_single_article("Cedar article body.", **_LLM) == "Model summary."
    assert adapter.sent().count("Cedar article body.") == 1
    assert adapter.requests[0]["model"] == "test-model"
    assert adapter.requests[0]["system_message"] == outputs_service._OUTPUTS_SYSTEM_PROMPT


@pytest.mark.unit
async def test_blank_full_article_uses_the_existing_feed_summary(adapter: _Adapter) -> None:
    items = await outputs_service.summarize_items_for_output(
        [{"content": " \n", "summary": "Feed excerpt.", "title": "Headline"}], **_LLM
    )
    assert items[0]["llm_summary"] == "Model summary."
    assert adapter.sent().count("Feed excerpt.") == 1


@pytest.mark.unit
def test_summarize_text_block_returns_the_model_summary_and_sends_the_text_once(adapter: _Adapter) -> None:
    assert outputs_service._summarize_text_block("- Cedar story", **_LLM) == "Model summary."
    assert adapter.sent().count("- Cedar story") == 1
    assert adapter.requests[0]["system_message"] == outputs_service._OUTPUTS_SYSTEM_PROMPT


@pytest.mark.unit
def test_summarize_single_article_sends_the_text_with_a_custom_prompt_that_has_no_placeholder(
    adapter: _Adapter,
) -> None:
    outputs_service._summarize_single_article("Cedar article body.", custom_prompt="Summarize in French.", **_LLM)
    assert "Summarize in French." in adapter.sent()
    assert adapter.sent().count("Cedar article body.") == 1


@pytest.mark.unit
def test_summarize_single_article_returns_nothing_when_the_provider_fails(adapter: _Adapter) -> None:
    # An excerpt of the article would render as if the model wrote it (TASK-13642).
    adapter.reply = ""  # no usable analysis: a provider failure
    assert outputs_service._summarize_single_article("Cedar article body.", **_LLM) == ""


@pytest.mark.unit
async def test_summarize_items_for_output_leaves_no_summary_when_the_provider_fails(adapter: _Adapter) -> None:
    adapter.reply = ""
    items = await outputs_service.summarize_items_for_output([{"id": 1, "content": "Cedar article body."}], **_LLM)
    assert items[0]["llm_summary"] == ""


@pytest.mark.unit
@pytest.mark.parametrize("api_name", ["", "None"])
def test_summarize_single_article_without_a_provider_returns_nothing(adapter: _Adapter, api_name: str) -> None:
    # analyze() answers a missing provider with an "Error:" string, which is not a summary.
    assert outputs_service._summarize_single_article("Cedar article body.", api_name=api_name) == ""
    assert adapter.requests == []


@pytest.mark.unit
@pytest.mark.parametrize("helper", ["_summarize_single_article", "_summarize_text_block"])
def test_a_summary_that_starts_with_error_is_still_the_summary(adapter: _Adapter, helper: str) -> None:
    # Provider failures raise (raise_on_error), so a reply is the model's text, whatever it starts with.
    adapter.reply = "Error: budgets ran out, the article says, so the bridge work stopped."
    assert getattr(outputs_service, helper)("Cedar article body.", **_LLM) == adapter.reply


@pytest.mark.unit
def test_summarize_text_block_returns_nothing_when_analyze_returns_an_error(adapter: _Adapter) -> None:
    adapter.reply = ""
    assert outputs_service._summarize_text_block("- Cedar story", **_LLM) == ""


@pytest.mark.unit
def test_summarize_single_article_lets_a_quota_refusal_through(adapter: _Adapter) -> None:
    adapter.error = _refusal()
    with pytest.raises(LLMQuotaExceededError):
        outputs_service._summarize_single_article("Cedar article body.", **_LLM)


@pytest.mark.unit
def test_summarize_text_block_lets_a_quota_refusal_through(adapter: _Adapter) -> None:
    adapter.error = _refusal()
    with pytest.raises(LLMQuotaExceededError):
        outputs_service._summarize_text_block("- Cedar story", **_LLM)


@pytest.mark.unit
async def test_summarize_items_for_output_lets_a_quota_refusal_through(adapter: _Adapter) -> None:
    adapter.error = _refusal()
    with pytest.raises(LLMQuotaExceededError):
        await outputs_service.summarize_items_for_output([{"id": 1, "content": "Cedar article body."}], **_LLM)


@pytest.mark.unit
async def test_summaries_run_on_the_handle_they_are_given(monkeypatch: pytest.MonkeyPatch) -> None:
    """Over the limit, every summary request carries the user's own-key handle, so the check at each call lets it
    run: their key, recorded as theirs (TASK-15426)."""
    from tldw_Server_API.app.api.v1.API_Deps.usage_quota_deps import users_own_key_credentials
    from tldw_Server_API.app.core.LLM_Calls.adapter_registry import ChatProviderRegistry
    from tldw_Server_API.app.core.LLM_Calls.providers.base import ChatProvider
    from tldw_Server_API.app.core.Usage.llm_call_context import bind_llm_call_user, call_credential_source
    from tldw_Server_API.app.core.Usage.llm_roots import ensure_llm_state_executor
    from tldw_Server_API.tests.helpers.llm_quota import refuse_llm_calls, users_own_key

    requests: list[dict] = []

    class _Provider(ChatProvider):
        """A provider below the usage-accounting wrapper, which checks each call."""

        name = "openai"

        def capabilities(self) -> dict:
            return {}

        def chat(self, request: dict, *, timeout: float | None = None) -> dict:
            requests.append(request)
            return {"choices": [{"message": {"content": "Model summary."}}]}

        def stream(self, request: dict, *, timeout: float | None = None):
            return iter(())

    registry = ChatProviderRegistry(include_defaults=False)
    registry.register_adapter("openai", _Provider)
    monkeypatch.setattr(summarization, "get_registry", lambda: registry)
    users_own_key(monkeypatch, "openai")
    handle = await users_own_key_credentials(1, "openai")
    refuse_llm_calls(monkeypatch)
    bind_llm_call_user(1)
    ensure_llm_state_executor()  # the server's default executor, which carries the call state to each summary
    items = [{"id": 1, "content": "Cedar article body."}, {"id": 2, "content": "Birch article body."}]

    await outputs_service.summarize_items_for_output(items, provider_credentials=handle, **_LLM)

    assert [(r["api_key"], call_credential_source(r)) for r in requests] == [("sk-users-own-key", "user")] * 2


@pytest.mark.unit
async def test_generate_group_summaries_sends_text_with_braces_once(adapter: _Adapter) -> None:
    groups = [{"name": "Rust", "items": [{"title": "Rust {macros} and {}"}]}]
    result = await outputs_service.generate_group_summaries(groups, **_LLM)
    assert result[0]["summary"] == "Model summary."
    assert adapter.sent().count("Rust {macros} and {}") == 1


@pytest.mark.unit
async def test_generate_group_summaries_lets_a_quota_refusal_through(adapter: _Adapter) -> None:
    adapter.error = _refusal()
    with pytest.raises(LLMQuotaExceededError):
        await outputs_service.generate_group_summaries([{"name": "g", "items": [{"title": "Cedar"}]}], **_LLM)


@pytest.mark.unit
async def test_generate_briefing_summary_lets_a_quota_refusal_through(adapter: _Adapter) -> None:
    adapter.error = _refusal()
    with pytest.raises(LLMQuotaExceededError):
        await outputs_service.generate_briefing_summary([{"title": "Cedar"}], **_LLM)


@pytest.mark.unit
async def test_classify_items_by_topic_lets_a_quota_refusal_through(adapter: _Adapter) -> None:
    adapter.error = _refusal()
    with pytest.raises(LLMQuotaExceededError):
        await outputs_service.classify_items_by_topic([{"title": "Cedar"}], **_LLM)


@pytest.mark.unit
def test_custom_exact_tag_rules_match_tag_identities() -> None:
    items = [{"id": 1, "tags": ["AI"]}, {"id": 2, "tags": ["Straße"]}, {"id": 3, "tags": ["ml"]}]
    rules = [
        {"group_name": "AI", "match_field": "tag", "match_pattern": "ai", "match_mode": "exact"},
        {"group_name": "Streets", "match_field": "tag", "match_pattern": "STRASSE", "match_mode": "exact"},
    ]

    groups = {group["name"]: [item["id"] for item in group["items"]] for group in outputs_service.group_items(items, group_by="custom", custom_rules=rules)}

    assert groups == {"AI": [1], "Streets": [2], "Uncategorized": [3]}


@pytest.mark.unit
def test_output_paths_are_confined_to_each_owner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tldw_Server_API.app.core.Collections.output_files import resolve_output_path_for_user

    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", lambda owner: tmp_path / str(owner))
    first, second = tmp_path / "11", tmp_path / "22"
    first.mkdir()
    second.mkdir()
    report = first / "report.md"
    report.write_text("first owner's report", encoding="utf-8")
    (second / "linked.md").symlink_to(report)

    assert resolve_output_path_for_user(11, "report.md") == report.resolve()
    assert outputs_service._resolve_output_path_for_user(22, Path("report.md")) == second.resolve() / "report.md"
    for name in (report, second / "report.md", "../11/report.md", "nested/report.md", "report..md", "linked.md"):
        with pytest.raises(InvalidStoragePathError):
            resolve_output_path_for_user(22, name)
        with pytest.raises(HTTPException) as error:
            outputs_service._resolve_output_path_for_user(22, name)
        assert (error.value.status_code, error.value.detail) == (400, "invalid_path")


@pytest.fixture
def stored_article(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = WatchlistsDatabase.for_user(555)
    job = db.create_job(
        name="Briefing", description=None, scope_json="{}", schedule_expr=None, schedule_timezone="UTC",
        active=True, max_concurrency=1, per_host_delay_ms=0, retry_policy_json=None, output_prefs_json=None,
    )
    feed = db.create_source(
        name="Source", url="https://example.org/news", source_type="rss",
        active=True, settings_json=None, tags=[], group_ids=[],
    )
    run = db.create_run(job.id, status="finished")
    row = db.record_scraped_item(
        run_id=run.id, job_id=job.id, source_id=feed.id, media_id=None, media_uuid=None,
        url="https://example.org/item", title="Title", summary="Excerpt", content="Full story",
        published_at=None, tags=[], status="ingested",
    )
    item = {"id": row.id, "title": row.title, "summary": row.summary, "content": row.content}
    return db, item


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cached_article_uses_current_source_and_generation_inputs(adapter, stored_article, monkeypatch):
    db, item = stored_article
    settings = dict(_LLM, custom_prompt="Describe {text}", template_revision="v1")

    async def generate():
        results = await outputs_service.summarize_items_for_output([dict(item)], db=db, **settings)
        return results[0]["llm_summary"]

    assert await generate() == "Model summary."
    adapter.reply = "A fresh answer"
    assert await generate() == "Model summary."
    assert adapter.sent() == "Describe Full story"
    monkeypatch.setattr(summarization, "load_and_log_configs", lambda: {})
    settings.pop("model_override")
    for model in ("default-one", "default-two"):
        monkeypatch.setenv("DEFAULT_MODEL_OPENAI", model)
        before = len(adapter.requests)
        await generate()
        await generate()
        assert len(adapter.requests) == before + 1
        assert adapter.requests[-1]["model"] == model
    settings["model_override"] = _LLM["model_override"]
    await generate()
    for field, value in (
        ("api_name", "groq"), ("model_override", "different"), ("custom_prompt", "Explain {text}"),
        ("template_revision", "v2"),
    ):
        before = len(adapter.requests)
        settings[field] = value
        assert await generate() == "A fresh answer"
        assert await generate() == "A fresh answer"
        assert len(adapter.requests) == before + 1
    for body, expected in (("Edited", "Edited"), ("  ", "Excerpt"), (None, "Title")):
        item["content"] = body
        if body is None:
            item["summary"] = None
        before = len(adapter.requests)
        await generate()
        assert len(adapter.requests) == before + 1
        assert adapter.requests[-1]["messages"][0]["content"] == f"Explain {expected}"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_content_only_summary_preserves_article_limit(adapter):
    text = "x" * outputs_service._SUMMARIZE_MAX_CHARS
    await outputs_service.summarize_items_for_output([{"content": text + "overflow"}], **_LLM)
    assert text in adapter.sent()
    assert "overflow" not in adapter.sent()


@pytest.mark.unit
def test_summary_template_revision_tracks_edits_with_the_same_name() -> None:
    revision = outputs_service.summary_template_revision
    template = SimpleNamespace(name="Brief", body="First", version=1)
    original = revision(template)
    template.version = 2
    second = revision(template)
    template.body = "Second"
    assert len({original, second, revision(template), revision(None)}) == 4


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("second_id", [1, True, 1.0])
async def test_article_cache_never_reuses_an_answer_for_different_text(adapter, second_id):
    """Distinct articles can arrive with colliding IDs in an output batch."""
    stored = {}
    db = SimpleNamespace(get_article_summaries=lambda keys: {}, save_article_summaries=stored.update)
    items = [{"id": 1, "content": "First article"}, {"id": second_id, "content": "Second article"}]

    await outputs_service.summarize_items_for_output(items, db=db, **_LLM)

    assert len(adapter.requests) == 2
    assert "Second article" in adapter.requests[1]["messages"][0]["content"]
    if type(second_id) is int:
        assert not stored


@pytest.mark.unit
@pytest.mark.asyncio
async def test_article_cache_reuses_identical_rows_but_skips_empty_text(adapter):
    """A blank duplicate must not inherit another row's generated answer."""
    stored = {}
    db = SimpleNamespace(get_article_summaries=lambda keys: {}, save_article_summaries=stored.update)
    article = {"id": 7, "content": "Matching article"}
    items = [dict(article), dict(article), {"id": 7}]

    await outputs_service.summarize_items_for_output(items, db=db, **_LLM)

    assert [row["llm_summary"] for row in items] == ["Model summary.", "Model summary.", ""]
    assert len(adapter.requests) == 1
    assert stored[7][1] == "Model summary."


@pytest.mark.unit
@pytest.mark.asyncio
async def test_article_summary_uses_the_default_model_selected_before_cache_lookup(adapter, stored_article, monkeypatch):
    """A configuration reload during storage I/O must not mislabel the provider's reply."""
    monkeypatch.setattr(summarization, "load_and_log_configs", lambda: {})
    monkeypatch.setenv("DEFAULT_MODEL_OPENAI", "first-model")

    db, item = stored_article
    lookup = db.get_article_summaries

    def read(keys):
        monkeypatch.setenv("DEFAULT_MODEL_OPENAI", "next-model")
        return lookup(keys)

    monkeypatch.setattr(db, "get_article_summaries", read)
    for _ in range(3):
        await outputs_service.summarize_items_for_output([dict(item)], api_name="openai", db=db)
    assert [req["model"] for req in adapter.requests] == ["first-model", "next-model"]


@pytest.mark.unit
def test_summary_cache_uses_the_scoped_mlx_path_before_environment_defaults(monkeypatch):
    monkeypatch.setenv("MLX_MODEL_PATH", "server-model")
    scoped = SimpleNamespace(app_config={"mlx": {"model_path": "request-model"}})
    monkeypatch.setattr(summarization, "scoped_provider_credentials", lambda provider: scoped)
    model, keys = outputs_service._article_cache_keys(
        [{"id": 1}], [("content", "Body")], "mlx", None, None, None, None
    )
    assert model == "request-model"
    assert set(keys) == {1}
