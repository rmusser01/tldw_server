"""Native media selection and incremental chunking through the vector-store importer."""

import asyncio
import threading
import weakref
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.api.v1.API_Deps import vector_store_deps
from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as routes
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase


@pytest.fixture(params=["sqlite", "postgres"])
def media_db(request, tmp_path):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = MediaDatabase(str(tmp_path / "media.db"), client_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


def _seed(db, total):
    with db.transaction() as conn:

        def execute(sql, params=()):
            return db._execute_with_connection(conn, sql, params)

        execute(
            "WITH RECURSIVE ids(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM ids WHERE n < ?) "
            "INSERT INTO Media(id, title, type, content, content_hash, uuid, last_modified, client_id, is_trash, deleted) "
            "SELECT n, 'Title', 'document', 'body', 'h-' || n, 'u-' || n, CURRENT_TIMESTAMP, '1', n = 6, n = 4 FROM ids",
            (total,),
        )
        for key, name in ((1, "Gold"), (2, "blue"), (3, "retired")):
            execute(
                "INSERT INTO Keywords(id, keyword, uuid, last_modified, client_id, deleted) "
                "VALUES (?, ?, ?, CURRENT_TIMESTAMP, '1', ?)",
                (key, name, f"k-{key}", key == 3),
            )
        for key, low, high in ((1, 1, total - 2), (2, 2, total), (3, 1, total)):
            execute(
                "INSERT INTO MediaKeywords(media_id, keyword_id) SELECT id, ? FROM Media WHERE id BETWEEN ? AND ?",
                (key, low, high),
            )


@pytest.fixture
def importer(monkeypatch, tmp_path):
    recorded = []
    loop_thread = threading.get_ident()
    adapter = SimpleNamespace(_initialized=True, config=SimpleNamespace(embedding_dim=2))

    # Exercise real owner-scoped model binding with a fresh, empty store.
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Embeddings.vector_store_meta_db._db_path", lambda uid: tmp_path / f"{uid}.db"
    )

    async def get_collection_stats(store_id):
        assert store_id == "vs-test"
        return {"count": 0, "metadata": {}}

    adapter.get_collection_stats = get_collection_stats

    async def initialize():
        pass

    async def upsert(store_id, *, ids, vectors, documents, metadatas):
        assert threading.get_ident() == loop_thread
        assert len(ids) == len(vectors) == len(documents) == len(metadatas) <= 64
        for cid, info in zip(ids, metadatas, strict=True):
            assert cid == f"media_{info['media_id']}_chunk_{info['chunk_index']}"
        recorded.extend(ids)

    async def get_adapter(*args):
        return adapter

    async def embed(texts, *args):
        assert threading.get_ident() == loop_thread
        return [[1.0, 2.0]] * len(texts)

    adapter.initialize, adapter.close, adapter.upsert_vectors = initialize, initialize, upsert
    monkeypatch.setattr(vector_store_deps, "get_adapter_for_user", get_adapter)
    monkeypatch.setattr(routes, "_embed_texts", embed)
    monkeypatch.setattr(routes, "_count_tokens", lambda *_: 1)
    monkeypatch.setattr(routes, "_get_model_max_tokens", lambda *_: 10000)
    monkeypatch.setattr(routes, "_allowed_models", lambda: None)
    monkeypatch.setattr(routes, "_allowed_providers", lambda: None)
    for name in ("init_db", "create_batch", "update_batch"):
        monkeypatch.setattr(routes._vector_store_batches_db, name, lambda *a, **kw: None)

    async def run(db, **fields):
        recorded.clear()
        req = routes.CreateFromMediaRequest(store_name="Book", update_existing_store_id="vs-test", **fields)
        result = await routes.create_store_from_media(req, User(id=1, username="writer"), db)
        assert result["upserted"] == len(recorded)
        return list(recorded)

    return run


@pytest.mark.asyncio
async def test_keyword_import_reaches_every_match_and_skips_deleted(media_db, importer, monkeypatch):
    class SingleChunk:
        def __init__(self, **options):
            pass

        def chunk_text(self, text, **options):
            return [text]

        def chunk_text_generator(self, text, **options):
            yield text

    monkeypatch.setattr(routes._chunker, "Chunker", SingleChunk)
    total = 10008
    _seed(media_db, total)
    for mode, selected in (("any", range(1, total + 1)), ("all", range(2, total - 1))):
        result = await importer(media_db, keywords=["gold", "BLUE", "Gold"], keyword_match=mode)
        expected = {f"media_{i}_chunk_0" for i in selected if i not in (4, 6)}
        assert len(result) == len(expected)
        assert set(result) == expected


@pytest.mark.asyncio
async def test_ordered_id_batches_and_lazy_chunks_do_not_block_the_event_loop(media_db, importer, monkeypatch):
    _seed(media_db, 162)
    ids = [162, 6, 161, 999, 4, *range(1, 162), 1, 162]
    expected = list(dict.fromkeys(i for i in ids if i <= 162 and i not in (4, 6)))
    loop = asyncio.get_running_loop()
    event_loop_thread = threading.get_ident()
    pending = 0
    high_water = 0
    calls = []
    beat = threading.Event()
    real_query = media_db.execute_query
    real_embed = routes._embed_texts

    live_bodies = set()
    peak_bodies = 0

    class Body(str):
        pass

    class BodyRows:
        def __init__(self, cursor):
            self.cursor = cursor

        def fetchall(self):
            nonlocal peak_bodies
            rows = []
            for row in self.cursor.fetchall():
                result = dict(row)
                body = Body(result["content"])
                live_bodies.add(id(body))
                weakref.finalize(body, live_bodies.discard, id(body))
                peak_bodies = max(peak_bodies, len(live_bodies))
                result["content"] = body
                rows.append(result)
            return rows

    def query(sql, *args, **kwargs):
        if "from media " in sql.lower():
            calls.append(sql)
            assert threading.get_ident() != event_loop_thread
        cursor = real_query(sql, *args, **kwargs)
        return BodyRows(cursor) if "m.content" in sql.lower() else cursor

    def chunks(text, **options):
        nonlocal pending, high_water
        assert threading.get_ident() != event_loop_thread
        loop.call_soon_threadsafe(beat.set)
        assert beat.wait(timeout=3)
        for _ in range(75):
            pending += 1
            high_water = max(high_water, pending)
            assert pending <= 64
            yield text

    class ProbeChunker:
        def __init__(self, **kwargs):
            pass

        chunk_text_generator = staticmethod(chunks)

        @staticmethod
        def chunk_text(*args, **kwargs):
            pytest.fail("import eagerly materialized the chunks")

    async def embed(texts, *args):
        nonlocal pending
        pending -= len(texts)
        return await real_embed(texts, *args)

    monkeypatch.setattr(media_db, "execute_query", query)
    monkeypatch.setattr(routes._chunker, "Chunker", ProbeChunker)
    monkeypatch.setattr(routes, "_embed_texts", embed)
    result = await importer(media_db, media_ids=ids, keywords=["ignored"])
    assert result == [f"media_{media_id}_chunk_{index}" for media_id in expected for index in range(75)]
    assert 1 < len(calls) < 12
    assert high_water == 64
    assert 0 < peak_bodies <= 129
    assert not live_bodies


@pytest.mark.asyncio
async def test_one_long_body_embeds_native_word_windows_before_the_remaining_chunks_exist(
    media_db, importer, monkeypatch
):
    from tldw_Server_API.app.core.Chunking.strategies.words import WordChunkingStrategy

    _seed(media_db, 1)
    body = "  ".join(f"item{i}\tRésumé\nCafe\u0301" for i in range(700))
    with media_db.transaction() as conn:
        media_db._execute_with_connection(
            conn, "UPDATE Media SET content = ?, version = version + 1 WHERE id = 1", (body,)
        )
    chunker = routes._chunker.Chunker()
    expected = chunker.chunk_text(body, method="words", max_size=16, overlap=4)
    assert len(expected) > 128
    produced = 0
    received = []
    join = WordChunkingStrategy._join_words
    embed = routes._embed_texts

    def join_window(strategy, words):
        nonlocal produced
        produced += 1
        return join(strategy, words)

    async def embed_slice(texts, *args):
        received.extend(texts)
        assert produced == len(received)
        return await embed(texts, *args)

    monkeypatch.setattr(WordChunkingStrategy, "_join_words", join_window)
    monkeypatch.setattr(routes, "_embed_texts", embed_slice)
    ids = await importer(media_db, media_ids=[1], chunk_size=16, chunk_overlap=4)
    assert received == expected
    assert ids == [f"media_1_chunk_{i}" for i in range(len(expected))]


@pytest.mark.asyncio
async def test_provider_can_borrow_the_only_worker_after_chunking(media_db, importer, monkeypatch):
    import anyio

    _seed(media_db, 1)
    existing = routes._embed_texts
    purpose = anyio.to_thread.current_default_thread_limiter()
    prior = purpose.total_tokens

    async def nested(texts, *args):
        with anyio.fail_after(2):
            await anyio.to_thread.run_sync(lambda: None)
        return await existing(texts, *args)

    monkeypatch.setattr(routes, "_embed_texts", nested)
    purpose.total_tokens = 1
    try:
        assert await importer(media_db, media_ids=[1]) == ["media_1_chunk_0"]
    finally:
        purpose.total_tokens = prior


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["token", "cancelled"])
async def test_late_failure_records_acknowledged_slice_and_closes_adapter(media_db, importer, monkeypatch, reason):
    from fastapi import HTTPException

    _seed(media_db, 2)
    batch_updates = []
    closed = []
    existing_adapter = vector_store_deps.get_adapter_for_user
    existing_embed = routes._embed_texts

    class Chunks:
        def __init__(self, **options):
            pass

        def chunk_text_generator(self, text, **options):
            yield from ("ok" for _ in range(64))
            yield "last"

    async def get_adapter(*args):
        adapter = await existing_adapter(*args)

        async def close():
            closed.append(True)

        adapter.close = close
        return adapter

    async def embed(texts, *args):
        if reason == "cancelled" and "last" in texts:
            raise asyncio.CancelledError
        return await existing_embed(texts, *args)

    monkeypatch.setattr(routes._chunker, "Chunker", Chunks)
    monkeypatch.setattr(vector_store_deps, "get_adapter_for_user", get_adapter)
    monkeypatch.setattr(routes, "_embed_texts", embed)
    monkeypatch.setattr(routes, "_count_tokens", lambda text, _: 10001 if reason == "token" and text == "last" else 1)
    monkeypatch.setattr(routes._vector_store_batches_db, "update_batch", lambda *args, **kw: batch_updates.append(kw))
    with pytest.raises(asyncio.CancelledError if reason == "cancelled" else HTTPException) as exc:
        await importer(media_db, media_ids=[1])
    if reason == "token":
        assert exc.value.detail["details"] == [{"index": 64, "tokens": 10001}]
    assert (batch_updates[-1].get("status"), batch_updates[-1].get("upserted"), closed) == ("failed", 64, [True])


@pytest.mark.asyncio
async def test_keyword_scan_excludes_new_ids_and_rechecks_pending_deletions(media_db, importer, monkeypatch):
    import anyio

    _seed(media_db, 140)
    original = routes._embed_texts
    inserted = False

    def change_selection():
        with media_db.transaction() as conn:
            media_db._execute_with_connection(
                conn,
                "UPDATE Media SET deleted = TRUE, version = version + 1, last_modified = CURRENT_TIMESTAMP WHERE id = 135",
            )
            media_db._execute_with_connection(
                conn,
                "INSERT INTO Media(id,title,type,content,content_hash,uuid,last_modified,client_id) "
                "VALUES (141,'New','document','late','late-h','late-u',CURRENT_TIMESTAMP,'1')",
            )
            media_db._execute_with_connection(conn, "INSERT INTO MediaKeywords(media_id,keyword_id) VALUES (141,2)")

    async def embed(texts, *args):
        nonlocal inserted
        if not inserted:
            inserted = True
            await anyio.to_thread.run_sync(change_selection)
        return await original(texts, *args)

    monkeypatch.setattr(routes, "_embed_texts", embed)
    result = await importer(media_db, keywords=["blue"])
    assert set(result) == {f"media_{i}_chunk_0" for i in range(2, 141) if i not in (4, 6, 135)}


@pytest.mark.asyncio
async def test_existing_keyword_import_reads_only_ids_and_preserves_keyword_modes(media_db, monkeypatch):
    from fastapi import HTTPException

    _seed(media_db, 72)
    real_query = media_db.execute_query
    queries = []
    copied = []

    def query(sql, *args, **kwargs):
        if "from media " in sql.lower():
            queries.append(sql.lower())
        return real_query(sql, *args, **kwargs)

    async def copy(_user, _uid, store, batch, media_ids, _dimension, count):
        copied[:] = list(media_ids)
        assert len(copied) == count
        return {"store_id": store, "batch_id": batch, "upserted": count}

    monkeypatch.setattr(media_db, "execute_query", query)
    monkeypatch.setattr(routes, "_import_existing_media_embeddings", copy)
    user = User(id=1, username="writer")

    def request(keys, mode):
        return routes.CreateFromMediaRequest(
            store_name="Test",
            keywords=keys,
            keyword_match=mode,
            use_existing_embeddings=True,
            update_existing_store_id="vs-test",
        )

    await routes.create_store_from_media(request(["Gold", "retired", "missing"], "any"), user, media_db)
    assert copied == [i for i in range(1, 71) if i not in (4, 6)]
    with pytest.raises(HTTPException) as error:
        await routes.create_store_from_media(request(["Gold", "retired"], "all"), user, media_db)
    assert error.value.status_code == 404
    for mode in ("any", "all"):
        with pytest.raises(HTTPException) as error:
            await routes.create_store_from_media(request([" ", "\t"], mode), user, media_db)
        assert error.value.status_code == 404
    assert queries and all("m.content" not in sql and "m.title" not in sql for sql in queries)


@pytest.mark.asyncio
async def test_many_keyword_terms_keep_native_intersection_and_union(media_db, importer):
    _seed(media_db, 2)
    amount = 1050
    with media_db.transaction() as conn:
        media_db._execute_with_connection(
            conn,
            "WITH RECURSIVE terms(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM terms WHERE n < ?) "
            "INSERT INTO Keywords(id,keyword,uuid,last_modified,client_id) "
            "SELECT n+10, 'term-' || n, 'kw-' || n, CURRENT_TIMESTAMP, '1' FROM terms",
            (amount,),
        )
        media_db._execute_with_connection(
            conn, "INSERT INTO MediaKeywords(media_id,keyword_id) SELECT 1,id FROM Keywords WHERE id > 10"
        )
        media_db._execute_with_connection(conn, "INSERT INTO MediaKeywords(media_id,keyword_id) VALUES (2,11)")
    wanted = [f"term-{n}" for n in range(1, amount + 1)]
    assert await importer(media_db, keywords=wanted, keyword_match="all") == ["media_1_chunk_0"]
    assert set(await importer(media_db, keywords=wanted, keyword_match="any")) == {"media_1_chunk_0", "media_2_chunk_0"}
