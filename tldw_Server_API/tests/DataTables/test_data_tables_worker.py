import asyncio
import json
from types import SimpleNamespace

import pytest

from tldw_Server_API.tests.helpers.gateway_routing import route_gateway_adapters

from tldw_Server_API.app.api.v1.schemas.data_tables_schemas import DATA_TABLES_MAX_ROWS_LIMIT
from tldw_Server_API.app.core.Data_Tables import jobs_worker
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.exceptions import DataTablesJobError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.tests.helpers.run_config_spy import spy_from_kwargs

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("healthy_no_override_tts_credential_snapshot")]



@pytest.fixture(autouse=True)
def _isolate_worker_database_paths():
    """Each test binds its own temporary paths, never a previous cached table."""
    for db in jobs_worker._MEDIA_DB_CACHE.values():
        db.close_connection()
    jobs_worker._MEDIA_DB_CACHE.clear()
    yield
    for db in jobs_worker._MEDIA_DB_CACHE.values():
        db.close_connection()
    jobs_worker._MEDIA_DB_CACHE.clear()


def _acquire_generation(jm, job):
    """Exercise the real acquired-attempt contract while stubbing only the LLM."""
    jm.create_job(domain="data_tables", queue="default", job_type=job["job_type"],
                  owner_user_id=job["owner_user_id"], payload=job["payload"])
    return jm.acquire_next_job(domain="data_tables", queue="default", worker_id="worker-test", lease_seconds=60)


class _StubAdapter:
    def __init__(self, payload):
        self._payload = payload

    def chat(self, _request, *, timeout=None):
        return {"choices": [{"message": {"content": json.dumps(self._payload)}}]}


class _LoggerStub:
    def __init__(self):
        self.warnings: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
        self.debugs: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
        self.errors: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    def warning(self, message, *args, **kwargs):
        self.warnings.append((str(message), args, kwargs))

    def debug(self, message, *args, **kwargs):
        self.debugs.append((str(message), args, kwargs))

    def error(self, message, *args, **kwargs):
        self.errors.append((str(message), args, kwargs))


class _FailingCloseDb:
    def close_connection(self):
        raise RuntimeError("data tables backend exploded /private/data-tables.db")


def _assert_sanitized_warning(logger_stub: _LoggerStub, expected_message: str) -> None:
    rendered = repr(logger_stub.warnings)
    assert logger_stub.warnings == [(expected_message, (), {})]
    assert "data tables backend exploded" not in rendered
    assert "/private/data-tables.db" not in rendered
    assert "user-4242" not in rendered
    assert "424242" not in rendered


def _assert_sanitized_debug(logger_stub: _LoggerStub, expected_message: str) -> None:
    rendered = repr(logger_stub.debugs)
    assert logger_stub.debugs == [(expected_message, (), {})]
    assert "data tables backend exploded" not in rendered
    assert "/private/data-tables.db" not in rendered
    assert "424242" not in rendered


def test_close_media_db_sanitizes_close_failure_log(monkeypatch):
    logger_stub = _LoggerStub()
    monkeypatch.setattr(jobs_worker, "logger", logger_stub)

    jobs_worker._close_media_db("user-4242", _FailingCloseDb())

    _assert_sanitized_warning(
        logger_stub,
        "data_tables: failed to close media db",
    )


@pytest.mark.parametrize("failing_step", ["open", "read"])
async def test_chat_database_failure_gives_the_job_owner_a_fixed_code(monkeypatch, tmp_path, failing_step):
    """The owner can read the job and table errors, so database details go only to the server log."""
    def refuse(*_args, **_kwargs):
        raise CharactersRAGDBError("GRANT SELECT ON messages TO content_runtime")

    logger_stub = _LoggerStub()
    monkeypatch.setattr(jobs_worker, "logger", logger_stub)
    monkeypatch.setattr(jobs_worker, "_CHACHA_DB_CACHE", type(jobs_worker._CHACHA_DB_CACHE)(maxsize=1))
    monkeypatch.setattr(jobs_worker, "get_user_media_db_path", lambda _user_id: str(tmp_path / "media.db"))
    monkeypatch.setattr(jobs_worker, "get_user_chacha_db_path", lambda _user_id: str(tmp_path / "chacha.db"))
    monkeypatch.setattr(
        jobs_worker, "CharactersRAGDB",
        refuse if failing_step == "open" else lambda **_kwargs: SimpleNamespace(get_messages_for_conversation=refuse),
    )
    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="1")
    table = db.create_data_table(name="Chat Table", prompt="Summarize", description="unit", status="queued", row_count=0)
    jm = JobManager(tmp_path / "jobs.db")
    job = _acquire_generation(jm, {
        "job_type": "data_table_generate",
        "owner_user_id": "1",
        "payload": {
            "table_id": int(table["id"]), "table_uuid": table["uuid"], "prompt": "Summarize", "max_rows": 5,
            "sources": [{"source_type": "chat", "source_id": "conversation-1"}],
        },
    })

    with pytest.raises(DataTablesJobError) as failed:
        await jobs_worker._handle_job(job, jm)

    assert (str(failed.value), failed.value.retryable) == ("chat_database_unavailable", True)
    refreshed = db.get_data_table(int(table["id"]), include_deleted=True)
    assert (refreshed["status"], refreshed["last_error"]) == ("queued", "chat_database_unavailable")
    assert "GRANT SELECT ON messages" in repr(logger_stub.errors)


def test_close_chacha_db_sanitizes_close_failure_log(monkeypatch):
    logger_stub = _LoggerStub()
    monkeypatch.setattr(jobs_worker, "logger", logger_stub)

    jobs_worker._close_chacha_db("user-4242", _FailingCloseDb())

    _assert_sanitized_warning(
        logger_stub,
        "data_tables: failed to close chacha db",
    )


@pytest.mark.asyncio
async def test_data_tables_worker_generates_rows(monkeypatch, tmp_path, request):
    media_path = tmp_path / "media.db"
    chacha_path = tmp_path / "chacha.db"
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setattr(jobs_worker, "get_user_media_db_path", lambda _user_id: str(media_path))
    monkeypatch.setattr(jobs_worker, "get_user_chacha_db_path", lambda _user_id: str(chacha_path))

    db = MediaDatabase(db_path=str(media_path), client_id="1")
    table = db.create_data_table(
        name="Worker Table",
        prompt="Summarize chunks",
        description="unit",
        status="queued",
        row_count=0,
    )
    table_id = int(table.get("id"))

    snapshot = {
        "query": "summarize",
        "retrieval": {"sources": ["media_db"]},
        "chunks": [
            {
                "chunk_id": "chunk_1",
                "chunk_text": "alpha beta gamma",
                "score": 0.9,
                "rank": 1,
            }
        ],
    }

    llm_payload = {
        "columns": [
            {"name": "Term", "type": "text"},
            {"name": "Count", "type": "number"},
        ],
        "rows": [
            ["alpha", 1],
            ["beta", 2],
        ],
    }

    route_gateway_adapters(monkeypatch, lambda _provider: _StubAdapter(llm_payload))
    seen: list[tuple] = []
    request.addfinalizer(gateway.add_policy_hooks(pre_call=lambda call: seen.append((call.surface, call.user_id))))
    monkeypatch.setattr(jobs_worker, "_resolve_model", lambda *_args, **_kwargs: "test-model")
    monkeypatch.setattr(jobs_worker, "provider_requires_api_key", lambda _p: False)
    monkeypatch.setattr(jobs_worker, "resolve_provider_api_key", lambda *_a, **_k: ("", {}))
    monkeypatch.setattr(jobs_worker, "get_default_provider", lambda: "openai")
    monkeypatch.setattr(jobs_worker, "load_and_log_configs", lambda: {})

    job = {
        "id": 1,
        "job_type": "data_table_generate",
        "owner_user_id": "1",
        "payload": {
            "table_id": table_id,
            "table_uuid": table.get("uuid"),
            "prompt": "Summarize chunks",
            "sources": [
                {
                    "source_type": "rag_query",
                    "source_id": "summarize",
                    "snapshot": snapshot,
                }
            ],
            "max_rows": 5,
        },
    }

    jm = JobManager(tmp_path / "jobs.db")
    job = _acquire_generation(jm, job)
    result = await jobs_worker._handle_job(job, jm)
    assert jm.complete_job(job["id"], result=result, expected_uuid=job["uuid"],
                           worker_id=job["worker_id"], lease_id=job["lease_id"],
                           completion_token=job["lease_id"], enforce=True)  # nosec B101 -- actual completion.
    assert jobs_worker.publish_completed_generation(jm, job["id"], expected_uuid=job["uuid"], db=db) == "ready"  # nosec B101 -- actual saved result.
    assert result["row_count"] == 2
    assert seen == [("data_tables.generation", 1)]  # the job owner is the LLM user: their policy overlay and quota apply

    refreshed = db.get_data_table(table_id, include_deleted=True)
    assert refreshed["status"] == "ready"
    assert refreshed["row_count"] == 2

    columns = db.list_data_table_columns(table_id)
    rows = db.list_data_table_rows(table_id, limit=10, offset=0)
    assert len(columns) == 2
    assert len(rows) == 2

    row_json = json.loads(rows[0]["row_json"])
    assert set(row_json.keys()) == {columns[0]["column_id"], columns[1]["column_id"]}


def test_dedupe_column_names_is_case_insensitive():
    deduped = jobs_worker._dedupe_column_names(["Name", "name", "NAME"])
    assert deduped == ["Name", "name (2)", "NAME (3)"]


def test_worker_max_rows_limit_matches_api_schema_limit():
    assert jobs_worker._MAX_ROWS_LIMIT == DATA_TABLES_MAX_ROWS_LIMIT


def test_extract_json_payload_accepts_fenced_json_with_think_tags():
    raw = (
        "<think>reasoning</think>\n"
        "```json\n"
        "{\"columns\":[{\"name\":\"A\"}],\"rows\":[[1]]}\n"
        "```"
    )
    payload = jobs_worker._extract_json_payload(raw)
    assert isinstance(payload, dict)
    assert payload["columns"][0]["name"] == "A"


def test_extract_json_payload_rejects_malformed_json():
    with pytest.raises(DataTablesJobError) as exc:
        jobs_worker._extract_json_payload("not valid json")
    assert "llm_response_invalid_json" in str(exc.value)


def test_extract_media_text_uses_document_version_before_transcript(monkeypatch):
    class StubDb:
        def get_media_by_id(
            self,
            media_id: int,
            include_deleted: bool = False,
            include_trash: bool = False,
        ):
            return {"id": media_id, "content": ""}

    monkeypatch.setattr(
        jobs_worker,
        "get_document_version",
        lambda db, media_id, version_number=None, include_content=True: {
            "content": "document version fallback"
        },
    )

    def _should_not_call_transcription(*args, **kwargs):
        raise AssertionError("get_latest_transcription should not be called when document version exists")

    monkeypatch.setattr(
        jobs_worker,
        "get_latest_transcription",
        _should_not_call_transcription,
    )

    result = jobs_worker._extract_media_text(StubDb(), 7)
    assert result == "document version fallback"


def test_extract_media_text_uses_transcript_when_document_version_missing(monkeypatch):
    class StubDb:
        def get_media_by_id(
            self,
            media_id: int,
            include_deleted: bool = False,
            include_trash: bool = False,
        ):
            return {"id": media_id, "content": ""}

    monkeypatch.setattr(
        jobs_worker,
        "get_document_version",
        lambda db, media_id, version_number=None, include_content=True: None,
    )
    monkeypatch.setattr(
        jobs_worker,
        "get_latest_transcription",
        lambda db, media_id: "transcript fallback",
    )

    result = jobs_worker._extract_media_text(StubDb(), 8)
    assert result == "transcript fallback"


def test_extract_media_text_sanitizes_document_version_failure_log(monkeypatch):
    class StubDb:
        def get_media_by_id(
            self,
            media_id: int,
            include_deleted: bool = False,
            include_trash: bool = False,
        ):
            return {"id": media_id, "content": ""}

    logger_stub = _LoggerStub()
    monkeypatch.setattr(jobs_worker, "logger", logger_stub)

    def _raise_backend_failure(*args, **kwargs):
        raise RuntimeError("data tables backend exploded /private/data-tables.db")

    monkeypatch.setattr(jobs_worker, "get_document_version", _raise_backend_failure)
    monkeypatch.setattr(
        jobs_worker,
        "get_latest_transcription",
        lambda db, media_id: "transcript fallback",
    )

    result = jobs_worker._extract_media_text(StubDb(), 424242)

    assert result == "transcript fallback"
    _assert_sanitized_debug(
        logger_stub,
        "data_tables: get_document_version failed while extracting media text",
    )


def test_extract_media_text_sanitizes_latest_transcription_failure_log(monkeypatch):
    class StubDb:
        def get_media_by_id(
            self,
            media_id: int,
            include_deleted: bool = False,
            include_trash: bool = False,
        ):
            return {"id": media_id, "content": ""}

    logger_stub = _LoggerStub()
    monkeypatch.setattr(jobs_worker, "logger", logger_stub)
    monkeypatch.setattr(
        jobs_worker,
        "get_document_version",
        lambda db, media_id, version_number=None, include_content=True: None,
    )

    def _raise_backend_failure(*args, **kwargs):
        raise RuntimeError("data tables backend exploded /private/data-tables.db")

    monkeypatch.setattr(jobs_worker, "get_latest_transcription", _raise_backend_failure)

    with pytest.raises(DataTablesJobError) as exc:
        jobs_worker._extract_media_text(StubDb(), 424242)

    assert "media_missing_content:424242" in str(exc.value)
    _assert_sanitized_debug(
        logger_stub,
        "data_tables: get_latest_transcription failed while extracting media text",
    )


def test_dedupe_column_names_handles_suffix_collisions():
    deduped = jobs_worker._dedupe_column_names(["Name", "name", "name (2)", "NAME"])

    assert deduped == ["Name", "name (2)", "name (2) (2)", "NAME (3)"]
    assert len({jobs_worker._normalize_column_key(name) for name in deduped}) == len(deduped)


async def test_rag_query_source_clamps_retrieval_and_snapshot(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    documents = [
        {
            "id": f"chunk-{idx}",
            "content": f"content {idx}",
            "metadata": {"media_id": idx, "title": f"Title {idx}"},
            "score": 1.0,
        }
        for idx in range(75)
    ]

    passed = spy_from_kwargs(monkeypatch)

    async def fake_unified_rag_pipeline(rcfg):
        kwargs = rcfg.as_kwargs()
        captured.update(kwargs)
        return {"documents": documents}

    monkeypatch.setattr(jobs_worker, "run_rag_pipeline", fake_unified_rag_pipeline)
    monkeypatch.setattr(jobs_worker, "get_user_chacha_db_path", lambda _user_id: str(tmp_path / "chacha.db"))

    class MediaDbStub:
        db_path_str = str(tmp_path / "media.db")

    text, snapshot = await jobs_worker._resolve_rag_query_source(
        query="summarize",
        media_db=MediaDbStub(),
        chacha_db=object(),
        retrieval_params={
            "sources": ["media_db", "notes", "not-a-source"],
            "top_k": 9999,
            "min_score": -5,
        },
        user_id="1",
    )

    assert captured["sources"] == ["media_db", "notes"]
    assert captured["top_k"] == 50
    assert captured["min_score"] == 0.0
    assert passed["min_score"] == 0.0  # clamped by the worker; 0.0 is also the config default
    assert len(snapshot["chunks"]) == 50
    assert "content 49" in text
    assert "content 50" not in text


def test_resolve_worker_user_id_rejects_forged_payload_owner():
    with pytest.raises(DataTablesJobError) as exc:
        jobs_worker._resolve_worker_user_id(
            {"owner_user_id": "1"},
            {"user_id": "evil-owner"},
            {"client_id": "test_client"},
        )

    assert "owner_mismatch" in str(exc.value)
    assert exc.value.retryable is False


def test_resolve_worker_user_id_allows_table_owner_payload():
    user_id = jobs_worker._resolve_worker_user_id(
        {"owner_user_id": "1"},
        {"user_id": "test_client"},
        {"client_id": "test_client"},
    )

    assert user_id == "test_client"


def test_resolve_worker_user_id_rejects_job_owner_mismatch_without_payload():
    with pytest.raises(DataTablesJobError) as exc:
        jobs_worker._resolve_worker_user_id(
            {"owner_user_id": "wrong-owner"},
            {},
            {"client_id": "test_client"},
        )

    assert "owner_mismatch" in str(exc.value)
    assert exc.value.retryable is False


class _TimeoutAdapter:
    def chat(self, _request, *, timeout=None):
        import time
        time.sleep(0.03)
        return {"choices": [{"message": {"content": "{}"}}]}


async def test_retryable_llm_timeout_keeps_table_retriable(monkeypatch, tmp_path):
    media_path = tmp_path / "media.db"
    chacha_path = tmp_path / "chacha.db"
    jobs_worker._MEDIA_DB_CACHE.clear()
    jobs_worker._CHACHA_DB_CACHE.clear()
    monkeypatch.setattr(jobs_worker, "get_user_media_db_path", lambda _user_id: str(media_path))
    monkeypatch.setattr(jobs_worker, "get_user_chacha_db_path", lambda _user_id: str(chacha_path))

    db = MediaDatabase(db_path=str(media_path), client_id="1")
    table = db.create_data_table(
        name="Timeout Table",
        prompt="Summarize chunks",
        description="unit",
        status="queued",
        row_count=0,
    )
    table_id = int(table.get("id"))

    route_gateway_adapters(monkeypatch, lambda _provider: _TimeoutAdapter())
    monkeypatch.setattr(jobs_worker, "_resolve_model", lambda *_args, **_kwargs: "test-model")
    monkeypatch.setattr(jobs_worker, "provider_requires_api_key", lambda _p: False)
    monkeypatch.setattr(jobs_worker, "resolve_provider_api_key", lambda *_a, **_k: ("", {}))
    monkeypatch.setattr(jobs_worker, "get_default_provider", lambda: "openai")
    monkeypatch.setattr(jobs_worker, "load_and_log_configs", lambda: {})
    monkeypatch.setattr(jobs_worker, "_LLM_TIMEOUT_SECONDS", 0.01)

    job = {
        "id": 1,
        "job_type": "data_table_generate",
        "owner_user_id": "1",
        "payload": {
            "table_id": table_id,
            "table_uuid": table.get("uuid"),
            "prompt": "Summarize chunks",
            "sources": [
                {
                    "source_type": "rag_query",
                    "source_id": "summarize",
                    "snapshot": {"chunks": [{"chunk_text": "alpha beta"}]},
                }
            ],
            "max_rows": 5,
        },
    }

    jm = JobManager(tmp_path / "jobs.db")
    job = _acquire_generation(jm, job)
    with pytest.raises(DataTablesJobError) as exc:
        await jobs_worker._handle_job(job, jm)

    assert exc.value.retryable is True
    refreshed = db.get_data_table(table_id, include_deleted=True)
    assert refreshed["status"] == "queued"
    assert refreshed["last_error"] == "llm_timeout"


@pytest.mark.parametrize(
    ("status_code", "code", "message", "retryable", "table_status"),
    [
        (403, "model_denied", "The selected model is disabled by administrator policy.", False, "failed"),
        # A store outage is retried, as every queued embeddings job retries it (ADR-086).
        (503, "credential_store_unavailable", "Provider credential storage is temporarily unavailable.", True, "queued"),
    ],
    ids=["policy_refusal", "store_outage"],
)
async def test_embeddings_refusal_fails_the_table_and_only_an_outage_retries(
    monkeypatch, tmp_path, status_code, code, message, retryable, table_status
):
    from fastapi import HTTPException

    from tldw_Server_API.app.core.Embeddings.provider_runtime import is_embeddings_refusal

    media_path = tmp_path / "media.db"
    monkeypatch.setattr(jobs_worker, "get_user_media_db_path", lambda _user_id: str(media_path))
    monkeypatch.setattr(jobs_worker, "get_user_chacha_db_path", lambda _user_id: str(tmp_path / "chacha.db"))
    db = MediaDatabase(db_path=str(media_path), client_id="1")
    table = db.create_data_table(name="Denied Table", prompt="Summarize", description="unit", status="queued", row_count=0)
    table_id = int(table.get("id"))

    # The refusal an admin-denied embedding model raises out of the RAG pipeline (TASK-13950.221).
    refusal = HTTPException(status_code=status_code, detail={"error_code": code, "message": message})
    assert is_embeddings_refusal(refusal)
    pipeline_calls: list[str] = []

    async def denied_pipeline(rcfg):
        pipeline_calls.append(rcfg.request.query)
        raise refusal

    monkeypatch.setattr(jobs_worker, "run_rag_pipeline", denied_pipeline)
    route_gateway_adapters(monkeypatch, lambda _provider: _StubAdapter({"columns": [], "rows": []}))
    monkeypatch.setattr(jobs_worker, "_resolve_model", lambda *_args, **_kwargs: "test-model")
    monkeypatch.setattr(jobs_worker, "provider_requires_api_key", lambda _p: False)
    monkeypatch.setattr(jobs_worker, "resolve_provider_api_key", lambda *_a, **_k: ("", {}))
    monkeypatch.setattr(jobs_worker, "get_default_provider", lambda: "openai")
    monkeypatch.setattr(jobs_worker, "load_and_log_configs", lambda: {})

    job = {
        "id": 1,
        "job_type": "data_table_generate",
        "owner_user_id": "1",
        "payload": {
            "table_id": table_id,
            "table_uuid": table.get("uuid"),
            "prompt": "Summarize",
            "sources": [{"source_type": "rag_query", "source_id": "denied query"}],
            "max_rows": 5,
        },
    }
    jm = JobManager(tmp_path / "jobs.db")
    job = _acquire_generation(jm, job)
    with pytest.raises(DataTablesJobError) as exc:
        await jobs_worker._handle_job(job, jm)

    assert (str(exc.value), exc.value.retryable) == (code, retryable)  # the Jobs SDK retries only an outage
    assert pipeline_calls == ["denied query"]
    refreshed = db.get_data_table(table_id, include_deleted=True)
    assert (refreshed["status"], refreshed["last_error"]) == (table_status, code)


async def test_llm_request_includes_adapter_timeout(monkeypatch, tmp_path):
    media_path = tmp_path / "media.db"
    chacha_path = tmp_path / "chacha.db"
    jobs_worker._MEDIA_DB_CACHE.clear()
    jobs_worker._CHACHA_DB_CACHE.clear()
    monkeypatch.setattr(jobs_worker, "get_user_media_db_path", lambda _user_id: str(media_path))
    monkeypatch.setattr(jobs_worker, "get_user_chacha_db_path", lambda _user_id: str(chacha_path))

    seen_request: dict[str, object] = {}
    seen_timeout: dict[str, object] = {}

    class CapturingAdapter:
        def chat(self, request, *, timeout=None):
            seen_request.update(request)
            seen_timeout["value"] = timeout
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "columns": [{"name": "Term", "type": "text"}],
                                    "rows": [["alpha"]],
                                }
                            )
                        }
                    }
                ]
            }

    db = MediaDatabase(db_path=str(media_path), client_id="1")
    table = db.create_data_table(
        name="Timeout Config Table",
        prompt="Summarize chunks",
        description="unit",
        status="queued",
        row_count=0,
    )

    route_gateway_adapters(monkeypatch, lambda _provider: CapturingAdapter())
    monkeypatch.setattr(jobs_worker, "_resolve_model", lambda *_args, **_kwargs: "test-model")
    monkeypatch.setattr(jobs_worker, "provider_requires_api_key", lambda _p: False)
    monkeypatch.setattr(jobs_worker, "resolve_provider_api_key", lambda *_a, **_k: ("", {}))
    monkeypatch.setattr(jobs_worker, "get_default_provider", lambda: "openai")
    monkeypatch.setattr(jobs_worker, "load_and_log_configs", lambda: {})
    monkeypatch.setattr(jobs_worker, "_LLM_TIMEOUT_SECONDS", 12)

    job = {
        "id": 1,
        "job_type": "data_table_generate",
        "owner_user_id": "1",
        "payload": {
            "table_id": int(table.get("id")),
            "table_uuid": table.get("uuid"),
            "prompt": "Summarize chunks",
            "sources": [
                {
                    "source_type": "rag_query",
                    "source_id": "summarize",
                    "snapshot": {"chunks": [{"chunk_text": "alpha beta"}]},
                }
            ],
        },
    }

    jm = JobManager(tmp_path / "jobs.db")
    result = await jobs_worker._handle_job(_acquire_generation(jm, job), jm)

    assert result["row_count"] == 1
    assert "timeout" not in seen_request
    assert seen_timeout["value"] == 12


@pytest.mark.parametrize(
    ("provider", "section"),
    [
        ("llamacpp", "llama_api"),
        ("llama.cpp", "llama_api"),
        ("tabbyapi", "tabby_api"),
        ("local-llm", "local_llm"),
        ("custom-openai-api-99", "custom_openai_api_99"),
    ],
)
def test_default_model_uses_registered_configuration_section(provider, section):
    config = {section: {"model": "configured-model"}}
    assert jobs_worker._resolve_model(provider, None, config) == "configured-model"  # nosec B101 -- default model regression.


@pytest.mark.parametrize("provider", ["llamacpp", "openai"])
def test_explicit_model_precedes_default_configuration(provider):
    assert jobs_worker._resolve_model(provider, "selected-model", {}) == "selected-model"  # nosec B101 -- explicit model precedence.


@pytest.mark.parametrize("owner", ["test_client", "0", "-1", "01", "+1", "1.0", None])
def test_owned_document_read_refuses_invalid_owner_before_lookup(monkeypatch, owner):
    calls = []
    monkeypatch.setattr(jobs_worker, "_extract_media_text", lambda *args: calls.append(args))
    with pytest.raises(DataTablesJobError, match="invalid_media_owner") as caught:
        jobs_worker._extract_owned_media_text(object(), 1, owner)
    assert (
        calls == [] and caught.value.retryable is False
    )  # nosec B101 -- invalid identities never reach source storage.


@pytest.mark.parametrize("fails", [False, True])
def test_owned_document_read_restores_context_and_drops_ambient_admin(monkeypatch, fails):
    from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context

    def extract(_db, media_id):
        scope = get_scope()
        assert (
            scope.user_id == 401 and scope.is_admin is False and scope.org_ids == scope.team_ids == [] and media_id == 7
        )  # nosec B101 -- only the validated personal owner is delegated.
        if fails:
            raise DataTablesJobError("media_not_found:7", retryable=False)
        return "Selene"

    monkeypatch.setattr(jobs_worker, "_extract_media_text", extract)
    with scoped_context(user_id=999, is_admin=True, org_ids=[3], team_ids=[4]) as parent:
        if fails:
            with pytest.raises(DataTablesJobError, match="media_not_found:7"):
                jobs_worker._extract_owned_media_text(object(), 7, "401")
        else:
            assert (
                jobs_worker._extract_owned_media_text(object(), 7, "401") == "Selene"
            )  # nosec B101 -- successful owner-scoped content retained.
        assert get_scope() is parent  # nosec B101 -- success/failure restores the exact caller context.

@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["timeout", "cancel"])
async def test_provider_thread_exits_before_job_can_finish_or_retry(monkeypatch, tmp_path, interruption):
    import threading

    from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_user_id
    from tldw_Server_API.app.core.Usage.llm_roots import llm_call_root

    media_path = tmp_path / "owned-media.db"
    monkeypatch.setattr(jobs_worker, "get_user_media_db_path", lambda _user: str(media_path))
    monkeypatch.setattr(jobs_worker, "get_user_chacha_db_path", lambda _user: str(tmp_path / "owned-chacha.db"))
    monkeypatch.setattr(jobs_worker, "get_default_provider", lambda: "llama.cpp")
    monkeypatch.setattr(jobs_worker, "resolve_provider_api_key", lambda *_a, **_kw: (None, {}))
    monkeypatch.setattr(jobs_worker, "_LLM_TIMEOUT_SECONDS", 0.03 if interruption == "timeout" else 2)
    entered, release, exited = threading.Event(), threading.Event(), threading.Event()
    owners = []

    class HeldAdapter:
        def chat(self, request, *, timeout=None):
            owners.append(current_llm_user_id())
            entered.set()
            try:
                if not release.wait(2):
                    raise RuntimeError("test provider release was not delivered")
                return {"choices": [{"message": {"content": '{"columns": [{"name": "Term"}], "rows": [["alpha"]]}'}}]}
            finally:
                exited.set()

    route_gateway_adapters(monkeypatch, lambda _provider: HeldAdapter())
    db = MediaDatabase(db_path=str(media_path), client_id="1")
    jm = JobManager(tmp_path / "owned-jobs.db")
    table = db.create_data_table(name="Owned inference", prompt="Source facts", status="queued")
    job = _acquire_generation(jm, {
        "job_type": "data_table_generate", "owner_user_id": "1",
        "payload": {
            "table_id": table["id"], "table_uuid": table["uuid"], "prompt": "Source facts", "model": "test-model",
            "sources": [{"source_type": "rag_query", "source_id": "facts",
                         "snapshot": {"chunks": [{"chunk_text": "alpha"}]}}],
        },
    })
    with llm_call_root(1):
        work = asyncio.create_task(jobs_worker._handle_job(job, jm))
    try:
        async with asyncio.timeout(1):
            while not entered.is_set():
                await asyncio.sleep(0)
        if interruption == "cancel":
            work.cancel()
        await asyncio.sleep(0.06)
        assert not work.done() and not exited.is_set()  # nosec B101 - no retry/resource release while provider owns work.
    finally:
        release.set()
        try:
            await work
        except (DataTablesJobError, asyncio.CancelledError):
            pass
        db.close_connection()
    assert exited.is_set() and owners == [1]  # nosec B101 - actual thread exit and SDK-style user attribution.
    if interruption == "timeout":
        with pytest.raises(DataTablesJobError, match="llm_timeout") as error:
            work.result()
        assert error.value.retryable is True  # nosec B101 - retain the existing retry policy after provider drain.
    else:
        assert work.cancelled()  # nosec B101 - caller cancellation remains cancellation after draining.
