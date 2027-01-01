"""Run retrieval tuning against scoped, native indexes and reopen its reports."""

from copy import deepcopy

import pytest

from tldw_Server_API.app.core.DB_Management.db_path_utils import get_user_media_db_path
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs import enqueue_recipe_run, recipe_run_queue
from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import handle_recipe_run_job
from tldw_Server_API.app.core.Evaluations.recipe_runs_service import RecipeRunsService
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.tests.Evaluations.test_recipe_runs_jobs_worker import _rag_run_config


def _insert(owner, content):
    with managed_media_database(owner, db_path=get_user_media_db_path(owner)) as db:
        return db.add_media_with_keywords(title="Catalog", media_type="text", content=content, keywords=[])[0]


def _config(mode, media_ids, presets):
    config = _rag_run_config()
    config["corpus_scope"] = {"sources": ["media_db"], "media_ids": media_ids}
    prototype = config["candidates"][0]
    prototype["retrieval_config"].update(search_mode=mode, enable_reranking=False, top_k=5)
    config["candidates"] = [
        {**deepcopy(prototype), "candidate_id": f"candidate-{i}", "indexing_config": {"chunking_preset": preset}}
        for i, preset in enumerate(presets)
    ]
    return config


def _submit(tmp_path, owner, config, query, labels):
    path = str(tmp_path / "evaluations.db")
    db = EvaluationsDatabase(path)
    run = RecipeRunsService(db=db, user_id=owner).create_run(
        "rag_retrieval_tuning",
        dataset=[{"query": query, "targets": labels}],
        run_config=config,
    )
    jobs = JobManager(db_path=tmp_path / "jobs.db", backend="sqlite", enforce_leases=True)
    job_id = enqueue_recipe_run(run, owner_user_id=owner, job_manager=jobs)
    return db, jobs, run, job_id


def _claim(jobs):
    return jobs.acquire_next_job(domain="evaluations", queue=recipe_run_queue(), lease_seconds=60, worker_id="worker")


def _finish(db, jobs, run, job_id):
    job = _claim(jobs)
    assert int(job["id"]) == int(job_id)  # nosec B101
    result = handle_recipe_run_job(job, db=db)
    assert jobs.complete_job(
        int(job_id),
        result=result,
        worker_id="worker",
        lease_id=job["lease_id"],
        completion_token=job["completion_token"],
        enforce=True,
    )  # nosec B101
    return EvaluationsDatabase(db.db_path).get_recipe_run(run.run_id).metadata["candidate_results"]


def _run(tmp_path, owner, config, query, labels):
    return _finish(*_submit(tmp_path, owner, config, query, labels))


def test_fixed_compact_and_reused_signature_retrieve_different_native_fts_boundaries(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    owner = "406"
    body = " ".join(f"Meadowlark district {i} keeps timetables." for i in range(500))
    media_id = _insert(owner, body)
    _insert(owner, "Meadowlark outside the selected corpus.")
    _insert("407", "Meadowlark belongs to another owner.")
    rows = _run(
        tmp_path,
        owner,
        _config("fts", [media_id], ["fixed_index", "compact", "compact", "baseline"]),
        "Meadowlark",
        {"relevant_media_ids": [{"id": media_id, "grade": 3}]},
    )
    hits = [r["query_results"][0]["first_pass_hits"] for r in rows]
    assert all(h and all(x["media_id"] == str(media_id) and x["grade"] == 3 for x in h) for h in hits), hits  # nosec B101
    assert len(hits[0]) == 1 and len(hits[1]) > 1 and hits[1] == hits[2]  # nosec B101
    assert rows[1]["index_plan"]["materialized_chunks"] > rows[3]["index_plan"]["materialized_chunks"] > 1  # nosec B101
    assert max(len(body[h["start"] : h["end"]].split()) for h in hits[1]) == 96  # nosec B101
    assert max(len(body[h["start"] : h["end"]].split()) for h in hits[3]) == 256  # nosec B101
    assert all(0 <= x["start"] < x["end"] <= len(body) for x in hits[1])  # nosec B101
    assert rows[1]["index_plan"]["index_key"] == rows[2]["index_plan"]["reuse_index_key"]  # nosec B101


def _embedding_fixture(monkeypatch):
    from tldw_Server_API.app.core.Embeddings import provider_runtime
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create

    batches = []

    def embed(texts, config, *args):
        batches.append(tuple(texts))
        return [[1.0, 0.0] if ("amber" in t or "ochre" in t) else [0.0, 1.0] for t in texts]

    async def runtime_embed(texts, *_args, **_kwargs):
        # The Media DB vector search embeds the query through the embeddings runtime.
        return embed(texts, None)

    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: {})
    # Candidate indexes and the Media DB vector search both embed through the runtime (the bridge runs this stub).
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", runtime_embed)
    return batches


def test_reused_note_index_serves_fts_native_vector_and_hybrid_without_leaking_to_live(tmp_path, monkeypatch):
    import chromadb

    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.db_path_utils import get_user_chacha_db_path

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    batches = _embedding_fixture(monkeypatch)
    owner = "412"
    for user in (owner, "413"):
        notes = CharactersRAGDB(db_path=get_user_chacha_db_path(user), client_id=user)
        try:
            notes.add_note("Pigment", "ochre painting" if user == owner else "other owner's note", note_id="n1")
            notes.add_note("Blue", "cerulean paint", note_id="n2")
            notes.add_note("Excluded", "amber", note_id="excluded")
        finally:
            notes.close_connection()
    client = chromadb.EphemeralClient()
    before = {c.name for c in client.list_collections()}
    cfg = _config("fts", [], ["compact"] * 3)
    cfg["corpus_scope"] = {"sources": ["notes"], "note_ids": ["n1", "n2"]}
    for mode, candidate in zip(("fts", "vector", "hybrid"), cfg["candidates"], strict=True):
        candidate["retrieval_config"].update(search_mode=mode, top_k=1)
    rows = _run(tmp_path, owner, cfg, "amber", {"relevant_note_ids": [{"id": "n1", "grade": 3}]})
    hits = [r["query_results"][0]["first_pass_hits"] for r in rows]
    assert hits[0] == []  # nosec B101
    assert [hit[0]["note_id"] for hit in hits[1:]] == ["n1", "n1"]  # nosec B101
    assert all(hit[0]["grade"] == 3 and hit[0]["start"] == 0 and hit[0]["end"] == 14 for hit in hits[1:])  # nosec B101
    assert len([b for b in batches if "ochre painting" in b]) == 1  # nosec B101
    assert {c.name for c in client.list_collections()} == before  # nosec B101


def test_failed_build_cleans_native_collection_and_retry_uses_fresh_source(tmp_path, monkeypatch):
    import chromadb

    from tldw_Server_API.app.core.Embeddings import provider_runtime
    from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import RecipeRunJobError

    owner = "414"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    media_id = _insert(owner, "ochre painting")
    batches = _embedding_fixture(monkeypatch)
    embed = provider_runtime.create_embeddings_batch_async
    client = chromadb.EphemeralClient()
    before = {c.name for c in client.list_collections()}

    async def fail(texts, *_args, **_kwargs):
        raise TimeoutError("fixture provider unavailable")

    schema = _config("vector", [], ["compact"])
    del schema["corpus_scope"]["media_ids"]
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", fail)
    db, jobs, run, job_id = _submit(tmp_path, owner, schema, "amber", {"relevant_media_ids": [media_id]})
    job = _claim(jobs)
    with pytest.raises(RecipeRunJobError) as error:
        handle_recipe_run_job(job, db=db)
    assert jobs.fail_job(
        int(job_id),
        error="fixture_timeout",
        retryable=True,
        backoff_seconds=0,
        worker_id="worker",
        lease_id=job["lease_id"],
        completion_token=job["completion_token"],
        enforce=True,
    )  # nosec B101
    assert error.value.retryable  # nosec B101
    assert {c.name for c in client.list_collections()} == before  # nosec B101
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", embed)
    _insert(owner, "another blue painting")
    rows = _finish(db, jobs, run, job_id)
    assert rows[0]["index_plan"]["materialized_chunks"] == 2  # nosec B101
    assert rows[0]["query_results"][0]["first_pass_hits"][0]["media_id"] == str(media_id) and batches  # nosec B101
    assert {c.name for c in client.list_collections()} == before  # nosec B101


def test_fixed_hybrid_uses_existing_media_vectors_and_serving_notes_text(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.db_path_utils import get_user_chacha_db_path
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
    from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import RecipeRunJobError

    owner = "415"
    root = tmp_path / "owners"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(root))
    _embedding_fixture(monkeypatch)
    mid = _insert(owner, "ochre painting")
    notes = CharactersRAGDB(db_path=get_user_chacha_db_path(owner), client_id=owner)
    try:
        notes.add_note("amber", "amber decorations", note_id="n1")
    finally:
        notes.close_connection()
    manager = ChromaDBManager(owner, {"USER_DB_BASE_DIR": str(root)})
    native = manager.get_or_create_collection("user_415_media_embeddings")
    native.add(
        ids=["serving-chunk"],
        documents=["ochre painting"],
        embeddings=[[1.0, 0.0]],
        metadatas=[{"media_id": str(mid), "kind": "chunk", "chunk_id": "serving-chunk"}],
    )
    config = _config("hybrid", [mid], ["fixed_index"])
    config["corpus_scope"].update(sources=["media_db", "notes"], note_ids=["n1"])
    rows = _run(tmp_path, owner, config, "amber", {"relevant_media_ids": [mid], "relevant_note_ids": ["n1"]})
    hits = rows[0]["query_results"][0]["first_pass_hits"]
    assert {(h["source"], h["record_id"]) for h in hits} == {("media_db", str(mid)), ("notes", "n1")}  # nosec B101
    assert rows[0]["index_plan"]["source_modes"] == {"media_db": "hybrid", "notes": "lexical"}  # nosec B101
    assert native.get(include=["documents"])["documents"] == ["ochre painting"]  # nosec B101
    manager.client.delete_collection("user_415_media_embeddings")
    with pytest.raises(RecipeRunJobError):
        _run(tmp_path, owner, config, "amber", {"relevant_media_ids": [mid]})
    assert [c.name for c in manager.client.list_collections()] == []  # nosec B101


def test_missing_selected_records_produce_empty_private_results_and_leave_live_index_untouched(tmp_path, monkeypatch):
    import chromadb

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owner"))
    _embedding_fixture(monkeypatch)
    _insert("416", "amber")
    client = chromadb.EphemeralClient()
    before = {c.name for c in client.list_collections()}
    config = _config("hybrid", [91], ["baseline", "compact"])
    result = _run(tmp_path, "416", config, "amber", {"relevant_media_ids": [91]})
    assert [r["index_plan"]["materialized_chunks"] for r in result] == [0, 0]  # nosec B101
    assert all(not r["query_results"][0]["first_pass_hits"] for r in result)  # nosec B101
    assert {c.name for c in client.list_collections()} == before  # nosec B101


@pytest.mark.postgres
def test_snapshot_filters_both_owners_in_the_shared_content_backend(pg_restricted_backend, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import DB_Manager, evaluation_corpus
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    backend = pg_restricted_backend
    monkeypatch.setattr(DB_Manager, "get_content_backend_instance", lambda: backend)
    for owner in ("481", "482"):
        with scoped_context(user_id=int(owner)):
            with managed_media_database(owner, backend=backend) as media:
                media.add_media_with_keywords(title=owner, media_type="text", content="body " + owner, keywords=[])
            notes = CharactersRAGDB(tmp_path / owner, owner, backend=backend)
            try:
                notes.add_note(owner, "note " + owner, note_id="note-" + owner)
            finally:
                notes.close_connection()
    with scoped_context(user_id=482), evaluation_corpus.corpus_snapshot() as snapshot:
        evaluation_corpus.freeze_owned_sources(snapshot, "481", {"sources": ["media_db", "notes"]})
        assert [(s, title, body) for s, _, title, body in evaluation_corpus.corpus_records(snapshot)] == [  # nosec B101
            ("media_db", "481", "body 481"),
            ("notes", "481", "note 481"),
        ]


def test_explicit_empty_media_selection_never_expands_in_fixed_or_rebuilt_mixed_search(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.db_path_utils import get_user_chacha_db_path

    owner = "417"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    _insert(owner, "Meadowlark")
    notes = CharactersRAGDB(get_user_chacha_db_path(owner), owner)
    try:
        notes.add_note("Bird", "Meadowlark", note_id="n1")
    finally:
        notes.close_connection()
    config = _config("fts", [], ["fixed_index", "compact"])
    config["corpus_scope"].update(sources=["media_db", "notes"], note_ids=["n1"])
    rows = _run(tmp_path, owner, config, "Meadowlark", {"relevant_note_ids": ["n1"]})
    assert [r["index_plan"]["source_modes"]["media_db"] for r in rows] == ["empty_selection"] * 2  # nosec B101
    assert all([h["note_id"] for h in r["query_results"][0]["first_pass_hits"]] == ["n1"] for r in rows)  # nosec B101


@pytest.mark.parametrize("failure, retryable", [(TimeoutError, True), (RuntimeError, False)])
def test_private_query_failure_is_sanitized_and_cleans_its_collection(tmp_path, monkeypatch, failure, retryable):
    import chromadb

    from tldw_Server_API.app.core.Embeddings import provider_runtime
    from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import RecipeRunJobError

    owner = "418"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    media_id = _insert(owner, "ochre painting")
    _embedding_fixture(monkeypatch)
    embed = provider_runtime.create_embeddings_batch_async

    async def timeout_on_query(texts, *args, **kwargs):
        if texts == ["amber"]:
            raise failure("fixture raw query text")
        return await embed(texts, *args, **kwargs)

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", timeout_on_query)
    client = chromadb.EphemeralClient()
    before = {c.name for c in client.list_collections()}
    with pytest.raises(RecipeRunJobError) as error:
        _run(tmp_path, owner, _config("vector", [media_id], ["compact"]), "amber", {"relevant_media_ids": [media_id]})
    assert error.value.retryable is retryable  # nosec B101
    assert "fixture raw query text" not in str(error.value)  # nosec B101
    assert {c.name for c in client.list_collections()} == before  # nosec B101


@pytest.mark.parametrize("preset", ["fixed_index", "compact"])
def test_lexical_only_hybrid_completes_without_a_vector_provider(preset, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Embeddings import provider_runtime

    async def unavailable(*args, **kwargs):
        raise TimeoutError("this lexical candidate must not use embeddings")

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", unavailable)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    mid = _insert("419", "Meadowlark schedule")
    cfg = _config("hybrid", [mid], [preset])
    cfg["candidates"][0]["retrieval_config"]["hybrid_alpha"] = 0
    (row,) = _run(tmp_path, "419", cfg, "Meadowlark", {"relevant_media_ids": [mid]})
    assert row["index_plan"]["source_modes"] == {"media_db": "fts"}  # nosec B101
    assert row["query_results"][0]["first_pass_hits"][0]["media_id"] == str(mid)  # nosec B101


def test_title_only_note_remains_searchable_without_manufactured_body_offsets(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.db_path_utils import get_user_chacha_db_path

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    batches = _embedding_fixture(monkeypatch)
    notes = CharactersRAGDB(get_user_chacha_db_path("420"), "420")
    try:
        notes.add_note("amber sketches", "", note_id="empty")
        notes.add_note("unrelated", "cerulean", note_id="other")
    finally:
        notes.close_connection()
    cfg = _config("fts", [], ["fixed_index", "compact", "compact"])
    cfg["corpus_scope"] = {"sources": ["notes"]}
    cfg["candidates"][2]["retrieval_config"].update(search_mode="vector", top_k=1)
    rows = _run(tmp_path, "420", cfg, "amber", {"relevant_note_ids": [{"id": "empty", "grade": 3}]})
    hits = [r["query_results"][0]["first_pass_hits"] for r in rows]
    assert [h[0]["note_id"] for h in hits] == ["empty"] * 3  # nosec B101
    assert all(h[0]["grade"] == 3 and h[0]["start"] is None and h[0]["end"] is None for h in hits[1:])  # nosec B101
    assert [r["index_plan"]["materialized_chunks"] for r in rows[1:]] == [2, 2]  # nosec B101
    assert any("amber sketches" in b for b in batches)  # nosec B101


def test_serving_chunk_judgments_require_all_candidates_to_use_the_same_fixed_index(tmp_path):
    db = EvaluationsDatabase(str(tmp_path / "eval.db"))
    svc = RecipeRunsService(db=db, user_id="421")
    cfg = _config("fts", [1], ["fixed_index", "compact"])
    cfg["corpus_scope"]["indexing_fixed"] = True
    labeled = [{"query": "amber", "targets": {"relevant_chunk_ids": ["serving-chunk"]}}]
    with pytest.raises(ValueError, match="stable spans or fixed indexing"):
        svc.create_run("rag_retrieval_tuning", dataset=labeled, run_config=cfg)
    spans = [
        {
            "query": "amber",
            "targets": {"relevant_spans": [{"source": "media_db", "record_id": 1, "start": 0, "end": 4}]},
        }
    ]
    assert svc.create_run("rag_retrieval_tuning", dataset=spans, run_config=cfg).run_id  # nosec B101
    del cfg["corpus_scope"]["indexing_fixed"]
    cfg["candidates"] = cfg["candidates"][:1]
    assert svc.create_run("rag_retrieval_tuning", dataset=labeled, run_config=cfg).run_id  # nosec B101


@pytest.mark.parametrize(
    ("isolation", "read_only", "expect_error"),
    [
        ("repeatable read", "on", False),
        ("read committed", "on", True),
        ("repeatable read", "off", True),
    ],
)
def test_postgres_snapshot_enforces_repeatable_read_only_for_autocommit_false(
    monkeypatch, isolation, read_only, expect_error
):
    from contextlib import contextmanager

    from tldw_Server_API.app.core.DB_Management import DB_Manager, evaluation_corpus
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

    executed: list[str] = []

    class _FakeCursor:
        def __init__(self):
            self._last_sql = ""

        def execute(self, sql, params=()):
            del params
            self._last_sql = str(sql)
            executed.append(self._last_sql)

        def fetchone(self):
            if self._last_sql == "SHOW transaction_isolation":
                return {"transaction_isolation": isolation}
            if self._last_sql == "SHOW transaction_read_only":
                return {"transaction_read_only": read_only}
            return None

        def fetchall(self):
            return [{"id": 7, "title": "Catalog", "content": "snapshot body"}]

        def close(self):
            return None

    class _FakeConn:
        autocommit = False

        def rollback(self):
            return None

        def cursor(self):
            return _FakeCursor()

    class _FakeBackend:
        backend_type = BackendType.POSTGRESQL

        def __init__(self):
            self.scope_owners: list[str] = []

        @contextmanager
        def transaction(self):
            yield _FakeConn()

        def apply_and_verify_scope(self, conn, *, fallback_user_id=None):
            del conn
            self.scope_owners.append(str(fallback_user_id))

    backend = _FakeBackend()
    monkeypatch.setattr(DB_Manager, "get_content_backend_instance", lambda: backend)
    with evaluation_corpus.corpus_snapshot() as snapshot:
        if expect_error:
            with pytest.raises(RuntimeError, match="REPEATABLE READ READ ONLY"):
                evaluation_corpus.freeze_owned_sources(snapshot, "481", {"sources": ["media_db"]})
            assert not any("FROM Media" in sql for sql in executed)  # nosec B101
        else:
            evaluation_corpus.freeze_owned_sources(snapshot, "481", {"sources": ["media_db"]})
            assert list(evaluation_corpus.corpus_records(snapshot)) == [  # nosec B101
                ("media_db", "7", "Catalog", "snapshot body")
            ]
    assert backend.scope_owners == ["481"]  # nosec B101
    assert executed[:3] == [  # nosec B101
        "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY",
        "SHOW transaction_isolation",
        "SHOW transaction_read_only",
    ]


def test_verify_existing_collection_initializes_uninitialized_pgvector_adapter():
    import asyncio
    import sqlite3

    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import (
        VectorStoreConfig,
        VectorStoreType,
    )
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import PGVectorAdapter

    conn = sqlite3.connect(":memory:", check_same_thread=False)

    class _LazyPGVectorAdapter(PGVectorAdapter):
        def __init__(self, config: VectorStoreConfig):
            super().__init__(config)
            self.init_calls = 0

        async def initialize(self) -> None:
            self.init_calls += 1
            self._conn = conn
            self._initialized = True

    adapter = _LazyPGVectorAdapter(
        VectorStoreConfig(
            store_type=VectorStoreType.PGVECTOR,
            connection_params={},
            embedding_dim=2,
            user_id="422",
        )
    )
    table_name = adapter._sanitize_collection("user_422_media_embeddings")
    conn.execute(f"CREATE TABLE {table_name} (id TEXT)")  # nosec B608
    conn.execute(f"INSERT INTO {table_name} VALUES ('c1'), ('c2')")  # nosec B608
    conn.commit()
    try:
        assert adapter._initialized is False  # nosec B101
        asyncio.run(adapter.verify_existing_collection("user_422_media_embeddings"))
        assert adapter.init_calls == 1  # nosec B101
        assert adapter._initialized is True  # nosec B101
        asyncio.run(adapter.verify_existing_collection("user_422_media_embeddings"))
        assert adapter.init_calls == 1  # nosec B101
        with pytest.raises(sqlite3.OperationalError):
            asyncio.run(adapter.verify_existing_collection("user_422_missing_embeddings"))
    finally:
        conn.close()
