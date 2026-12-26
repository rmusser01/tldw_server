"""Regression tests for Embeddings, Vector, and RAG retro Important findings (TASK-17903)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.Embeddings.jobs_adapter import EmbeddingsJobsAdapter
from tldw_Server_API.app.core.Embeddings.media_embeddings import _store_collection_item
from tldw_Server_API.app.core.Embeddings.services import jobs_worker, vector_compactor
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.RAG.rag_service import analytics_system
from tldw_Server_API.app.core.RAG.rag_service.analytics_system import (
    PersonalizationPersistenceError,
    UnifiedFeedbackSystem,
)
from tldw_Server_API.app.core.RAG.rag_service.pipeline.augment import augment_passages
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

pytestmark = pytest.mark.unit


# --- #4858: ChromaDBManager.open_existing_for_update allows WAL/large stores & _sanitize_media_db_path does not mkdir ---


def test_open_existing_for_update_allows_wal_sidecar_and_rejects_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.delenv("CHROMADB_FORCE_STUB", raising=False)
    user_id = "801"
    chroma_dir = DatabasePaths.resolve_user_chroma_directory(user_id, base_dir_override=tmp_path)
    chroma_dir.mkdir(parents=True, exist_ok=True)
    db_file = chroma_dir / "chroma.sqlite3"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    conn.close()
    # A WAL sidecar present on a writable Chroma store must NOT be rejected by read-only preflight.
    (chroma_dir / "chroma.sqlite3-wal").write_bytes(b"")

    opened: list[dict[str, Any]] = []

    def _fake_init(self: Any, uid: str, cfg: dict[str, Any]) -> None:
        opened.append({"uid": uid, "cfg": cfg})

    monkeypatch.setattr(ChromaDBManager, "__init__", _fake_init)
    mgr = ChromaDBManager.open_existing_for_update(
        user_id,
        {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {}},
    )
    assert mgr is not None
    assert len(opened) == 1
    assert opened[0]["cfg"]["chroma_client_settings"]["allow_stub_fallback"] is False

    # Symlinked chroma.sqlite3-wal sidecar must be rejected.
    wal_file = chroma_dir / "chroma.sqlite3-wal"
    wal_file.unlink()
    outside_wal = tmp_path / "outside.wal"
    outside_wal.write_bytes(b"")
    wal_file.symlink_to(outside_wal)
    with pytest.raises(ChromaStorageError):
        ChromaDBManager.open_existing_for_update(
            user_id,
            {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {}},
        )
    wal_file.unlink()

    # Symlinked chroma.sqlite3 must still be rejected.
    db_file.unlink()
    outside = tmp_path / "outside.sqlite3"
    outside.write_bytes(b"")
    db_file.symlink_to(outside)
    with pytest.raises(ChromaStorageError):
        ChromaDBManager.open_existing_for_update(
            user_id,
            {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {}},
        )

    # Regular file in place of chroma_storage directory must raise ChromaStorageError (not NotADirectoryError).
    bad_user = "802"
    bad_dir = DatabasePaths.resolve_user_chroma_directory(bad_user, base_dir_override=tmp_path)
    bad_dir.parent.mkdir(parents=True, exist_ok=True)
    bad_dir.write_bytes(b"not-a-directory")
    with pytest.raises(ChromaStorageError):
        ChromaDBManager.open_existing_for_update(
            bad_user,
            {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {}},
        )


def test_sanitize_media_db_path_does_not_create_missing_owner_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.delenv("MEDIA_DB_PATH", raising=False)
    owner_dir = DatabasePaths.resolve_user_base_directory("909")
    assert not owner_dir.exists()

    resolved = vector_compactor._sanitize_media_db_path("909", None)
    assert resolved == str(owner_dir / DatabasePaths.MEDIA_DB_NAME)
    assert not owner_dir.exists()


# --- #4853: Unbounded inner-product scores (>1.0 and <0.0) are not demoted or dropped ---


@pytest.mark.asyncio
async def test_numeric_table_boost_preserves_monotonicity_for_unbounded_inner_product_scores() -> None:
    docs = [
        Document(id="ip_high", content="1 2 3 4 5 6 7", metadata={}, score=2.5, source=DataSource.MEDIA_DB),
        Document(id="ip_neg", content="1 2 3 4 5 6 7", metadata={}, score=-1.0, source=DataSource.MEDIA_DB),
        Document(id="cos_mid", content="1 2 3 4 5 6 7", metadata={}, score=0.95, source=DataSource.MEDIA_DB),
    ]
    rcfg = SimpleNamespace(retrieval=SimpleNamespace(enable_numeric_table_boost=True))
    state = SimpleNamespace(
        enable_multi_vector_passages=False,
        query="revenue 2025 $100",
        result=SimpleNamespace(documents=docs, metadata={}),
    )
    await augment_passages(cast(Any, rcfg), cast(Any, state))
    assert docs[0].score > 2.5
    assert docs[1].score > -1.0
    assert docs[2].score == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_hyde_vector_merge_preserves_gt_one_and_negative_inner_product_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import MediaDBRetriever

    class _FakeAdapter:
        _initialized = True

        async def search(
            self,
            collection_name: str,
            query_vector: list[float],
            k: int = 10,
            filter: dict[str, Any] | None = None,
            include_metadata: bool = True,
        ):
            if filter and filter.get("kind") == "hyde_q":
                return [
                    SimpleNamespace(id="m1_c0", content="high", metadata={"media_id": "1"}, score=2.6),
                    SimpleNamespace(id="m3_c0", content="neg_hyde", metadata={"media_id": "3"}, score=-0.3),
                ]
            return [
                SimpleNamespace(id="m1_c0", content="high", metadata={"media_id": "1"}, score=2.4),
                SimpleNamespace(id="m2_c0", content="neg", metadata={"media_id": "2"}, score=-0.4),
            ]

    retriever = MediaDBRetriever.__new__(MediaDBRetriever)
    retriever.user_id = "1"
    retriever.media_db = None
    retriever.vector_store = _FakeAdapter()
    retriever.config = SimpleNamespace(
        query_vector=[1.0, 0.0],
        max_results=5,
        require_existing_index=False,
        include_metadata=True,
        min_score=None,
    )

    fake_settings = {
        "HYDE_ENABLED": True,
        "HYDE_ONLY_IF_NEEDED": False,
        "HYDE_WEIGHT_QUESTION_MATCH": 0.1,
        "HYDE_K_FRACTION": 1.0,
        "HYDE_DEDUPE_BY_PARENT": False,
    }
    monkeypatch.setattr("tldw_Server_API.app.core.config.settings", fake_settings)

    # 1. Media-level HYDE merge preserves >1.0 scores and negative scores.
    media_docs = await retriever._retrieve_vector("q", query_max_results=5)
    by_id = {str(d.id): d.score for d in media_docs}
    assert by_id["1"] == pytest.approx(2.7)
    assert by_id["2"] == pytest.approx(-0.4)
    assert by_id["3"] == pytest.approx(-0.2)

    # 2. Chunk-level HYDE merge preserves >1.0 scores and negative scores.
    fake_settings["HYDE_DEDUPE_BY_PARENT"] = True
    chunk_docs = await retriever._retrieve_vector("q", query_max_results=5)
    chunk_scores = {str(d.id): d.score for d in chunk_docs}
    assert chunk_scores["1"] == pytest.approx(2.7)
    assert chunk_scores["2"] == pytest.approx(-0.4)
    assert chunk_scores["3"] == pytest.approx(-0.2)


# --- #4823: Implicit interaction skips analytics on persistence failure & raises ValueError on invalid user_id ---


@pytest.mark.asyncio
async def test_implicit_interaction_does_not_emit_analytics_on_failure_and_propagates_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_events: list[Any] = []

    class _SpyAnalytics:
        async def record_event(self, evt: Any) -> None:
            recorded_events.append(evt)

    collector = UnifiedFeedbackSystem.__new__(UnifiedFeedbackSystem)
    collector.enable_analytics = True
    collector.analytics = cast(Any, _SpyAnalytics())

    # 1. Persistence returning False must raise PersonalizationPersistenceError WITHOUT emitting analytics.
    monkeypatch.setattr(analytics_system, "_persist_implicit_event", lambda *_a, **_kw: False)
    with pytest.raises(PersonalizationPersistenceError):
        await collector.record_implicit_interaction(user_id="1", query="test", event_type="click", doc_id="d1")
    assert recorded_events == []

    # 2. Invalid user_id ValueError must propagate as ValueError (HTTP 400), NOT PersonalizationPersistenceError (503).
    def _bad_user(*_a: Any, **_kw: Any) -> bool:
        raise ValueError("Invalid user_id")

    monkeypatch.setattr(analytics_system, "_persist_implicit_event", _bad_user)
    with pytest.raises(ValueError, match="Invalid user_id"):
        await collector.record_implicit_interaction(user_id="../bad", query="test", event_type="click", doc_id="d1")
    assert recorded_events == []

    # 3. Successful persistence emits analytics once.
    monkeypatch.setattr(analytics_system, "_persist_implicit_event", lambda *_a, **_kw: True)
    await collector.record_implicit_interaction(user_id="1", query="test", event_type="click", doc_id="d1")
    assert len(recorded_events) == 1


# --- #4816: _store_collection_item holds manager.storage_access() across store + get + delete ---


def test_store_collection_item_holds_storage_access_lock() -> None:
    held = False
    observed_states: list[tuple[str, bool]] = []

    class _TrackingLock:
        def __enter__(self) -> None:
            nonlocal held
            held = True

        def __exit__(self, *_a: Any) -> None:
            nonlocal held
            held = False

    class _FakeCollection:
        def get(self, **_kw: Any) -> dict[str, list[str]]:
            observed_states.append(("get", held))
            return {"ids": ["item_7_chunk_0", "item_7_chunk_1"]}

        def delete(self, **_kw: Any) -> None:
            observed_states.append(("delete", held))

    class _FakeManager:
        def storage_access(self) -> _TrackingLock:
            return _TrackingLock()

        def store_in_chroma(self, *_a: Any, **_kw: Any) -> _FakeCollection:
            observed_states.append(("store", held))
            return _FakeCollection()

    _store_collection_item(
        cast(Any, _FakeManager()),
        "1",
        7,
        ["chunk zero"],
        [[0.1, 0.2]],
        [{"media_id": "99"}],
        "test-model",
    )
    assert observed_states == [("store", True), ("get", True), ("delete", True)]
    assert held is False


# --- #4811: Deterministic SHA-256 _chunk_checkpoint across duplicate chunking deliveries ---


@pytest.mark.asyncio
async def test_handle_chunking_job_writes_deterministic_sha256_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setitem(jobs_worker.settings, "USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(
        jobs_worker,
        "_load_media_content",
        lambda _mid, _uid: {"content": "hello deterministic world", "media_item": {"id": 5}},
    )
    monkeypatch.setattr(
        jobs_worker,
        "chunk_media_content",
        lambda text, _cs, _co: [{"text": text, "start": 0, "end": len(text)}],
    )

    res1, _ = await jobs_worker._handle_chunking_job(
        {"uuid": "job-1"},
        {"media_generation": 1, "force_regenerate": True},
        media_id=5,
        user_id="1",
        chunk_size=100,
        chunk_overlap=0,
        root_uuid="root-a",
    )
    res2, _ = await jobs_worker._handle_chunking_job(
        {"uuid": "job-2"},
        {"media_generation": 1, "force_regenerate": True},
        media_id=5,
        user_id="1",
        chunk_size=100,
        chunk_overlap=0,
        root_uuid="root-b",
    )
    chunks1 = json.loads(Path(res1["chunks_path"]).read_text(encoding="utf-8"))
    chunks2 = json.loads(Path(res2["chunks_path"]).read_text(encoding="utf-8"))
    cp1 = chunks1[0]["_chunk_checkpoint"]
    cp2 = chunks2[0]["_chunk_checkpoint"]
    assert len(cp1) == 64
    assert cp1 == cp2

    # Different chunk content must yield a different SHA-256 checkpoint.
    monkeypatch.setattr(
        jobs_worker,
        "_load_media_content",
        lambda _mid, _uid: {"content": "different deterministic content", "media_item": {"id": 5}},
    )
    res3, _ = await jobs_worker._handle_chunking_job(
        {"uuid": "job-3"},
        {"media_generation": 1, "force_regenerate": True},
        media_id=5,
        user_id="1",
        chunk_size=100,
        chunk_overlap=0,
        root_uuid="root-c",
    )
    chunks3 = json.loads(Path(res3["chunks_path"]).read_text(encoding="utf-8"))
    assert chunks3[0]["_chunk_checkpoint"] != cp1


# --- #4808: EmbeddingsJobsAdapter filters desired=failed/processing via SQL status IN clause ---


def test_embeddings_jobs_adapter_filters_candidate_statuses_in_sql(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs.db"
    jm = JobManager(db_path=db_path)
    j_completed = jm.create_job(
        domain="embeddings",
        queue="default",
        job_type="embeddings_pipeline",
        payload={"media_id": 1, "embedding_model": "m"},
        owner_user_id="1",
    )
    j_failed = jm.create_job(
        domain="embeddings",
        queue="default",
        job_type="embeddings_pipeline",
        payload={"media_id": 2, "embedding_model": "m"},
        owner_user_id="1",
    )
    j_quarantined = jm.create_job(
        domain="embeddings",
        queue="default",
        job_type="embeddings_pipeline",
        payload={"media_id": 3, "embedding_model": "m"},
        owner_user_id="1",
    )
    j_processing = jm.create_job(
        domain="embeddings",
        queue="default",
        job_type="embeddings_pipeline",
        payload={"media_id": 4, "embedding_model": "m"},
        owner_user_id="1",
    )
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE jobs SET status = 'completed' WHERE id = ?", (j_completed["id"],))
        conn.execute("UPDATE jobs SET status = 'failed' WHERE id = ?", (j_failed["id"],))
        conn.execute("UPDATE jobs SET status = 'quarantined' WHERE id = ?", (j_quarantined["id"],))
        conn.execute(
            "UPDATE jobs SET status = 'queued', progress_percent = 50.0, progress_message = 'halfway' WHERE id = ?",
            (j_processing["id"],),
        )
        conn.commit()

    seen_status_filters: list[Any] = []
    real_list_jobs = jm.list_jobs

    def _spy_list_jobs(**kwargs: Any) -> list[dict[str, Any]]:
        seen_status_filters.append(kwargs.get("status"))
        return real_list_jobs(**kwargs)

    jm.list_jobs = _spy_list_jobs  # type: ignore[method-assign]  # spy wrapper
    adapter = EmbeddingsJobsAdapter.__new__(EmbeddingsJobsAdapter)
    adapter._expose_progress = False
    adapter._jm = jm

    failed_jobs = adapter.list_jobs(user_id="1", status="failed", limit=10, offset=0)
    processing_jobs = adapter.list_jobs(user_id="1", status="processing", limit=10, offset=0)

    assert sorted(j["media_id"] for j in failed_jobs) == [2, 3]
    assert [j["media_id"] for j in processing_jobs] == [4]
    assert seen_status_filters == [("failed", "quarantined"), ("processing", "queued")]

    # Edge cases on JobManager.list_jobs multi-status filter.
    assert real_list_jobs(domain="embeddings", owner_user_id="1", status=[]) == []
    assert len(real_list_jobs(domain="embeddings", owner_user_id="1", status="")) == 4
    single_failed = real_list_jobs(domain="embeddings", owner_user_id="1", status=("failed",))
    assert len(single_failed) == 1 and single_failed[0]["id"] == j_failed["id"]
