"""Regression tests for Writing, Chat Docs, Agent Orchestration, Webhooks, RAG Cache/Adapters, Claims Rebuild, and Crossref retro fixes (TASK-17910)."""

from __future__ import annotations

import asyncio
import hashlib
import ssl
import threading
from contextlib import asynccontextmanager, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import agent_orchestration, writing_manuscripts
from tldw_Server_API.app.api.v1.utils import rag_cache
from tldw_Server_API.app.core.Chat.document_generator import DocumentGeneratorService
from tldw_Server_API.app.core.Claims_Extraction.claims_rebuild_service import ClaimsRebuildService
from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError
from tldw_Server_API.app.core.Evaluations import webhook_transport
from tldw_Server_API.app.core.Evaluations.webhook_transport import (
    WebhookCertificateError,
    WebhookTarget,
    send_webhook_request,
)
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import ChromaDBAdapter
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import PGVectorAdapter
from tldw_Server_API.app.core.Third_Party.Crossref import _date_from_message

pytestmark = pytest.mark.unit


# --- #4958: Crossref._date_from_message handles None/non-int date-parts safely ---


def test_crossref_date_from_message_tolerates_none_and_non_int_parts() -> None:
    assert _date_from_message({"published-online": {"date-parts": [[None]]}}) is None
    assert _date_from_message({"published-online": {"date-parts": [[2019, None]]}}) == "2019"
    assert _date_from_message({"published-online": {"date-parts": [[2019, 5, None]]}}) == "2019-05"
    assert _date_from_message({"published-online": {"date-parts": [[2019, 5, 7]]}}) == "2019-05-07"
    assert _date_from_message({"published-online": {"date-parts": [[True, 1, 1]]}, "issued": {"date-parts": [[2024]]}}) == "2024"
    assert _date_from_message({"published-online": "bad", "published-print": {"date-parts": [[2021, 11]]}}) == "2021-11"


# --- #4960: ClaimsRebuildService retiring restart & uncaught loop exception retirement ---


def test_claims_rebuild_allows_restart_while_retiring_and_retires_on_uncaught_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = ClaimsRebuildService(worker_threads=1)
    entered_retire_persist = threading.Event()
    release_retire_persist = threading.Event()
    persist_calls: list[int] = []

    def slow_persist(*, force: bool = False) -> None:
        persist_calls.append(service.get_worker_count())
        if force and not entered_retire_persist.is_set():
            entered_retire_persist.set()
            release_retire_persist.wait(timeout=5)

    monkeypatch.setattr(service, "_persist_health", slow_persist)
    service.start()
    first_thread = service._threads[0]
    try:
        service._stop.set()
        with service._lifecycle:
            service._lifecycle.notify_all()
        assert entered_retire_persist.wait(timeout=3)
        # Retiring worker reports 0 active workers and start() must NOT silently refuse restart.
        assert service.get_worker_count() == 0
        service.start()
        assert service.get_worker_count() == 1
        assert service._threads[0] is not first_thread
    finally:
        release_retire_persist.set()
        service.stop()
        first_thread.join(timeout=3)

    # Uncaught exception in _worker_loop still runs retirement + final _persist_health(force=True).
    crash_service = ClaimsRebuildService(worker_threads=1)
    final_persist_done = threading.Event()

    def crash_heartbeat() -> None:
        raise KeyError("unexpected heartbeat bug")

    def track_persist(*, force: bool = False) -> None:
        if force:
            final_persist_done.set()

    monkeypatch.setattr(crash_service, "_touch_heartbeat", crash_heartbeat)
    monkeypatch.setattr(crash_service, "_persist_health", track_persist)
    crash_service.start()
    assert final_persist_done.wait(timeout=3)
    for t in list(crash_service._threads):
        t.join(timeout=3)
    assert crash_service.get_worker_count() == 0


# --- #4988: webhook_transport cert pinning, InvalidURL containment, wrapped SSLError ---


def test_webhook_transport_cert_pinning_skips_egress_recheck_and_handles_invalid_url_and_ssl_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = WebhookTarget("https://allowlisted.internal/hook", ("198.51.100.10",))
    der_bytes = b"fake-der-certificate"
    pin = hashlib.sha256(der_bytes).hexdigest()

    client_mod = webhook_transport.http_client
    monkeypatch.setattr(client_mod, "create_async_client", lambda **_kw: nullcontext(object()))
    monkeypatch.setattr(client_mod, "_get_client_cert_pins", lambda _c: {"allowlisted.internal": {pin}})
    monkeypatch.setattr(
        client_mod,
        "_validate_egress_or_raise",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not re-run strict egress policy")),
    )

    connected_targets: list[tuple[str, int]] = []

    class _FakeSSLSock:
        def __enter__(self) -> _FakeSSLSock:
            return self

        def __exit__(self, *_a: Any) -> bool:
            return False

        def getpeercert(self, binary_form: bool = False) -> bytes:
            assert binary_form is True
            return der_bytes

    class _FakeSock:
        def __enter__(self) -> _FakeSock:
            return self

        def __exit__(self, *_a: Any) -> bool:
            return False

        def settimeout(self, _t: float) -> None:
            pass

    class _FakeSSLContext:
        minimum_version: Any = None

        def wrap_socket(self, _sock: Any, *, server_hostname: str) -> _FakeSSLSock:
            assert server_hostname == "allowlisted.internal"
            return _FakeSSLSock()

    def _fake_create_connection(addr: tuple[str, int], timeout: float = 1.0) -> _FakeSock:
        connected_targets.append(addr)
        return _FakeSock()

    monkeypatch.setattr(webhook_transport.socket, "create_connection", _fake_create_connection)
    monkeypatch.setattr(webhook_transport.ssl, "create_default_context", lambda **_kw: _FakeSSLContext())

    async def _empty_chunks():
        if False:
            yield b""

    @asynccontextmanager
    async def _ok_stream(**_kw: Any):
        yield SimpleNamespace(status_code=204, headers={}, aiter_raw=_empty_chunks), None

    monkeypatch.setattr(client_mod, "_httpx_stream_io", _ok_stream)

    resp = asyncio.run(send_webhook_request(target, method="POST", timeout=5.0))
    assert resp.status_code == 204
    assert connected_targets == [("198.51.100.10", 443)]

    # Cert-pin socket TimeoutError raises TimeoutError (retryable), NOT WebhookDestinationRejected.
    monkeypatch.setattr(client_mod, "_get_client_cert_pins", lambda _c: {"allowlisted.internal": {pin}})
    monkeypatch.setattr(
        webhook_transport.socket,
        "create_connection",
        lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("connect timed out")),
    )
    with pytest.raises(TimeoutError):
        asyncio.run(send_webhook_request(target, method="POST", timeout=5.0))

    # httpx.InvalidURL is contained as ConnectionError.
    monkeypatch.setattr(client_mod, "_get_client_cert_pins", lambda _c: {})

    @asynccontextmanager
    async def _invalid_url_stream(**_kw: Any):
        raise httpx.InvalidURL("bad url")
        yield  # pragma: no cover

    monkeypatch.setattr(client_mod, "_httpx_stream_io", _invalid_url_stream)
    with pytest.raises(ConnectionError, match="Webhook request failed"):
        asyncio.run(send_webhook_request(target, method="POST", timeout=5.0))

    # Wrapped ssl.SSLError without CERTIFICATE_VERIFY_FAILED string classifies as WebhookCertificateError.
    @asynccontextmanager
    async def _wrapped_ssl_stream(**_kw: Any):
        inner = ssl.SSLError(1, "[SSL: SSLV3_ALERT_HANDSHAKE_FAILURE] sslv3 alert handshake failure")
        outer = httpx.ConnectError("TLS handshake failed")
        outer.__cause__ = inner
        raise outer
        yield  # pragma: no cover

    monkeypatch.setattr(client_mod, "_httpx_stream_io", _wrapped_ssl_stream)
    with pytest.raises(WebhookCertificateError):
        asyncio.run(send_webhook_request(target, method="POST", timeout=5.0))


# --- #4974: rag_cache, pgvector_adapter, chromadb_adapter cleanup hardening ---


def test_chroma_and_pgvector_and_rag_cache_delete_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. ChromaDBAdapter.delete_by_filter must not provision dirs/collections for unindexed user; close() closes manager.
    user_chroma_dir = tmp_path / "u_unindexed" / "chroma"
    monkeypatch.setattr(
        "tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter.DatabasePaths.resolve_user_chroma_directory",
        lambda _uid: user_chroma_dir,
    )
    cfg = VectorStoreConfig(
        store_type=VectorStoreType.CHROMADB,
        connection_params={},
        embedding_dim=1536,
        user_id="u_unindexed",
    )
    chroma = ChromaDBAdapter(cfg)
    assert asyncio.run(chroma.delete_by_filter("user_u_unindexed_media_embeddings", {"media_id": "9"})) == 0
    assert not user_chroma_dir.exists()
    assert chroma._initialized is False

    closed = {"called": False}
    chroma.manager = cast(Any, SimpleNamespace(close=lambda: closed.__setitem__("called", True)))
    chroma._initialized = True
    asyncio.run(chroma.close())
    assert closed["called"] is True
    assert chroma.manager is None
    assert chroma._initialized is False

    # 2. PGVectorAdapter.delete_by_filter treats UndefinedTable (42P01) as 0 deleted and rolls back.
    pg = PGVectorAdapter(
        VectorStoreConfig(
            store_type=VectorStoreType.PGVECTOR,
            connection_params={},
            embedding_dim=1536,
            user_id="u1",
        )
    )
    rolled_back = {"called": False}

    class UndefinedTable(Exception):
        pgcode = "42P01"

    class _FakeCur:
        def execute(self, sql: str, _params: Any = None) -> None:
            if sql.startswith("DELETE FROM"):
                raise UndefinedTable('relation "user_u1_media_embeddings" does not exist')

        def close(self) -> None:
            pass

    class _FakeConn:
        def cursor(self) -> _FakeCur:
            return _FakeCur()

        def rollback(self) -> None:
            rolled_back["called"] = True

        def commit(self) -> None:
            raise AssertionError("commit must not run after UndefinedTable")

    @contextmanager
    def _borrow():
        yield _FakeConn()

    monkeypatch.setattr(pg, "_borrow_conn", _borrow)
    assert asyncio.run(pg.delete_by_filter("user_u1_media_embeddings", {"media_id": "42"})) == 0
    assert rolled_back["called"] is True

    # 3. rag_cache.delete_media_vectors swallows ChromaStorageError without failing delete/trash with 500.
    class _FailingAdapter:
        _initialized = True

        async def delete_by_filter(self, *_a: Any, **_kw: Any) -> int:
            raise ChromaStorageError("media_vector_recovery_required", retryable=True)

        async def close(self) -> None:
            pass

    monkeypatch.setattr(
        "tldw_Server_API.app.core.config.settings",
        {"RAG": {"vector_store_type": "chromadb"}},
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.RAG.rag_service.vector_stores.factory.create_from_settings_for_user",
        lambda *_a, **_kw: _FailingAdapter(),
    )
    asyncio.run(rag_cache.delete_media_vectors(cast(Any, SimpleNamespace(id="1")), media_id=77))


    # 4. Indexed ChromaDBAdapter routes deletion through ADR-123 media_vector_publication fencing.
    indexed_dir = tmp_path / "u_indexed" / "chroma"
    indexed_dir.mkdir(parents=True)
    (indexed_dir / "chroma.sqlite3").write_bytes(b"sqlite")
    fenced_calls: list[tuple[int, int, list[Any]]] = []

    class _IndexedChroma(ChromaDBAdapter):
        def __init__(self) -> None:
            super().__init__(
                VectorStoreConfig(
                    store_type=VectorStoreType.CHROMADB,
                    connection_params={},
                    embedding_dim=1536,
                    user_id="u_indexed",
                )
            )
            self._initialized = True
            self.manager = cast(Any, SimpleNamespace(media_publication_database=lambda: None, close=lambda: None))

    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.db_path_utils.DatabasePaths.resolve_user_chroma_directory",
        lambda _uid: indexed_dir,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.db_path_utils.DatabasePaths.get_user_db_base_dir",
        lambda: tmp_path,
    )
    from tldw_Server_API.app.core.DB_Management.media_vector_publication import (
        _initialize,
        reserve_manager_media_generation as real_reserve_manager_media_generation,
    )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.media_vector_publication.reserve_manager_media_generation",
        lambda _mgr: 99,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.media_vector_publication.replace_media_vectors",
        lambda _mgr, mid, gen, *, texts, **_kw: fenced_calls.append((mid, gen, list(texts))),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.RAG.rag_service.vector_stores.factory.create_from_settings_for_user",
        lambda *_a, **_kw: _IndexedChroma(),
    )
    asyncio.run(rag_cache.delete_media_vectors(cast(Any, SimpleNamespace(id="u_indexed")), media_id=88))
    assert fenced_calls == [(88, 99, [])]

    # 5. reserve_manager_media_generation uses the manager's own publication DB (e.g. in-memory) without touching disk.
    import sqlite3

    mem_conn = sqlite3.connect(":memory:")
    try:
        _initialize(mem_conn)
        mem_conn.execute("UPDATE sequence SET value = 5 WHERE id = 1")
        mem_conn.commit()

        @contextmanager
        def _mem_pub_db():
            yield mem_conn

        mem_mgr = SimpleNamespace(media_publication_database=_mem_pub_db)
        assert real_reserve_manager_media_generation(mem_mgr) == 6
        assert real_reserve_manager_media_generation(mem_mgr) == 7
    finally:
        mem_conn.close()


# --- #5458: agent_orchestration.dispatch_run passes run.session_id on failed dispatch before bind ---


def test_agent_orchestration_dispatch_cancel_before_bind_passes_none_session_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    project = db.create_project("demo")
    task = db.create_task(project.id, "Cancel before bind", agent_type="codex")

    def _cancel_on_bind(_rid: int, _sid: str) -> Any:
        raise asyncio.CancelledError()

    monkeypatch.setattr(db, "update_run_session_id", _cancel_on_bind)

    class _RunnerSessionStore:
        async def check_session_quota(self, _uid: int) -> None:
            return None

        async def register_session(self, **_kw: Any) -> None:
            return None

        async def close_session(self, _sid: str) -> None:
            return None

    class _RecordingRunnerClient:
        def __init__(self) -> None:
            self.closed_sessions: list[str] = []

        async def create_session(self, *_a: Any, **_kw: Any) -> str:
            return "sess-created-but-unbound"

        async def close_session(self, session_id: str) -> None:
            self.closed_sessions.append(session_id)

    runner_client = _RecordingRunnerClient()
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db",
        lambda _uid: db,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        lambda: asyncio.sleep(0, result=_RunnerSessionStore()),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        lambda: asyncio.sleep(0, result=runner_client),
    )

    payload = agent_orchestration.RunDispatchRequest(agent_type="codex")
    user = SimpleNamespace(id=1, username="tester")
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(agent_orchestration.dispatch_run(task.id, payload, user=cast(Any, user), canonical_db=cast(Any, None)))

    assert db.list_runs(task.id) == []
    updated_task = db.get_task(task.id)
    assert updated_task is not None
    assert updated_task.status != "in_progress"
    assert runner_client.closed_sessions == ["sess-created-but-unbound"]


# --- #5460: DocumentGeneratorService.cancel_job propagates DB/runtime errors (route returns 500, not 404) ---


def test_document_generator_cancel_job_propagates_storage_error() -> None:
    svc = object.__new__(DocumentGeneratorService)
    svc.store = cast(
        Any,
        SimpleNamespace(cancel_job=lambda _jid: (_ for _ in ()).throw(RuntimeError("db locked"))),
    )
    with pytest.raises(RuntimeError, match="db locked"):
        svc.cancel_job("job-1")

    from tldw_Server_API.app.api.v1.endpoints import chat_documents as chat_docs

    class _FailingService:
        def __init__(self, _db: Any) -> None:
            pass

        def cancel_job(self, _job_id: str) -> bool:
            raise RuntimeError("db locked")

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(chat_docs.cancel_job("job-1", db=cast(Any, None), service_cls=cast(Any, _FailingService)))
    assert exc_info.value.status_code == 500


# --- #5466: writing_manuscripts forwards resolved api_key without disabling server base URLs ---


def test_writing_manuscripts_passes_resolved_credentials_for_cloud_model_prevalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.provider_manager.get_provider_manager",
        lambda: SimpleNamespace(providers=["openai"], primary_provider="openai"),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.gateway.resolve_provider_api_key",
        lambda provider: ("sk-live-test-key", {"source": "test"}) if provider == "openai" else (None, {}),
    )

    def _checker(
        provider: str,
        model: str,
        *,
        api_key: str | None = None,
        app_config: dict[str, Any] | None = None,
        credentials_resolved: bool = False,
        endpoint_provenance: str | None = None,
    ) -> bool | None:
        captured.append(
            {
                "provider": provider,
                "model": model,
                "api_key": api_key,
                "credentials_resolved": credentials_resolved,
            }
        )
        return model == "gpt-4o-mini"

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.is_model_known_for_provider", _checker)

    with pytest.raises(HTTPException) as exc_info:
        writing_manuscripts._validate_analysis_overrides(provider="openai", model="nonexistent-cloud-model")
    assert exc_info.value.status_code == 400
    assert captured == [
        {
            "provider": "openai",
            "model": "nonexistent-cloud-model",
            "api_key": "sk-live-test-key",
            "credentials_resolved": False,
        }
    ]
