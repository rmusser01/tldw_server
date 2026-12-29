"""Regression tests for request lifetime during blocking retrieval."""

import asyncio
import threading
from types import SimpleNamespace

import anyio
import pytest

from tldw_Server_API.app.core.DB_Management import notes_deletion_home
from tldw_Server_API.app.core.DB_Management.media_db.api import MediaDbSession
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
from tldw_Server_API.app.core.RAG.rag_service import database_retrievers as dr

pytestmark = pytest.mark.asyncio


class DelayedRead:
    """A synchronous DB call whose completion requires a heartbeat from the request loop."""

    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.started = asyncio.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.owner = None
        self.responsive = False

    def __call__(self, *_args, **_kwargs):
        self.owner = get_scope().user_id
        self.loop.call_soon_threadsafe(self.started.set)
        self.responsive = self.release.wait(2)
        self.finished.set()
        return []


def make_read(kind, delay, monkeypatch):
    cfg = dr.RetrievalConfig(use_vector=False)
    if kind == "media":

        def search(*args, **kwargs):
            delay()
            return [{"id": 7, "content": "elm", "rank": 2}], 1

        monkeypatch.setattr(dr, "search_media", search)
        return dr.MediaDBRetriever(None, cfg, media_db=object()).retrieve("elm")
    if kind == "chunk":
        cfg.fts_level = "chunk"
        retriever = dr.MediaDBRetriever(None, cfg, media_db=object())
        monkeypatch.setattr(retriever, "_retrieve_chunk_fts_with_stats", lambda *a: (delay(), 1))
        return retriever.retrieve("elm")
    if kind == "kanban":
        db = SimpleNamespace(search_cards=lambda **kw: (delay(), 0))
        return dr.KanbanDBRetriever(None, cfg, kanban_db=db).retrieve("elm")
    if kind == "kanban-details":
        db = SimpleNamespace(get_card_with_details=delay, get_card=lambda *a, **kw: None)
        return dr.KanbanDBRetriever(None, cfg, kanban_db=db).get_metadata("kanban_card_3")
    db = SimpleNamespace(search_notes=delay)
    if kind == "notes-owner":
        monkeypatch.setattr(notes_deletion_home, "require_existing_product_owner", delay)
        db.search_notes = lambda *args, **kwargs: []
    retriever = dr.NotesDBRetriever(None, cfg, chacha_db=db)
    if kind == "notes-sql":
        cfg.tags_filter = ["tree"]
        monkeypatch.setattr(retriever, "_execute_query", delay)
    return retriever.retrieve("elm")


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["media", "chunk", "kanban", "kanban-details", "notes", "notes-owner", "notes-sql"])
async def test_slow_read_allows_a_heartbeat_with_caller_scope(kind, monkeypatch):
    delay = DelayedRead()
    with scoped_context(user_id=19, is_admin=False):
        task = asyncio.create_task(make_read(kind, delay, monkeypatch))
        try:
            await asyncio.wait_for(delay.started.wait(), 4)
        finally:
            delay.release.set()
        result = await task
    assert delay.responsive
    assert delay.owner == 19
    if kind == "media":
        assert [doc.id for doc in result] == ["7"]


@pytest.mark.unit
async def test_cancelled_request_cannot_release_an_in_use_handle(monkeypatch):
    delay = DelayedRead()
    closed_after_read = []

    async def request():
        try:
            await make_read("notes", delay, monkeypatch)
        finally:
            closed_after_read.append(delay.finished.is_set())

    with scoped_context(user_id=19, is_admin=False):
        task = asyncio.create_task(request())
        try:
            await asyncio.wait_for(delay.started.wait(), 4)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert not closed_after_read
        finally:
            delay.release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert closed_after_read == [True]


@pytest.mark.unit
async def test_waiting_read_is_cancellable_before_admission(monkeypatch):
    limiter = anyio.to_thread.current_default_thread_limiter()
    old = limiter.total_tokens
    delay = DelayedRead()
    delay.release.set()
    try:
        limiter.total_tokens = 1
        async with limiter:
            with scoped_context(user_id=19, is_admin=False):
                task = asyncio.create_task(make_read("notes", delay, monkeypatch))
                for _ in range(50):
                    await asyncio.sleep(0)
                    if limiter.statistics().tasks_waiting or task.done():
                        break
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                assert task.cancelled()
    finally:
        limiter.total_tokens = old
    assert not delay.finished.is_set()


@pytest.mark.integration
async def test_worker_releases_its_own_media_connection_and_preserves_transactions(tmp_path, monkeypatch):
    path = str(tmp_path / "media.sqlite")
    db = dr.create_media_database("rag-read", db_path=path)
    session = MediaDbSession(path, "rag-read", db)
    pool = db.backend.get_pool()
    clear = pool.clear_thread_local_connection
    releases = []
    loop_thread = threading.get_ident()

    def release():
        releases.append(threading.get_ident())
        clear()

    monkeypatch.setattr(pool, "clear_thread_local_connection", release)
    retriever = dr.MediaDBRetriever(None, dr.RetrievalConfig(use_vector=False), media_db=session)
    try:
        with scoped_context(user_id=19, is_admin=False):
            await retriever.retrieve("elm")
            assert releases and loop_thread not in releases
            releases.clear()
            with db.transaction() as conn:
                mid, _, _ = db.add_media_with_keywords(
                    title="Elm", media_type="document", content="Elm grove", owner_user_id=19, keywords=["elm"]
                )
                found = await retriever.retrieve("elm")
                assert [doc.id for doc in found] == [str(mid)]
                assert db.get_connection() is conn
                assert not releases
    finally:
        db.close_connection()


@pytest.mark.unit
async def test_hybrid_sibling_failure_does_not_detach_an_active_media_read(monkeypatch):
    delay = DelayedRead()
    failed = asyncio.Event()
    retriever = dr.MediaDBRetriever(None, dr.RetrievalConfig(use_vector=False), media_db=object())

    def search(*args, **kwargs):
        delay()
        return [], 0

    async def fail_vector(*args, **kwargs):
        await delay.started.wait()
        failed.set()
        raise ValueError("vector unavailable")

    monkeypatch.setattr(dr, "search_media", search)
    monkeypatch.setattr(retriever, "_retrieve_vector", fail_vector)
    with scoped_context(user_id=19, is_admin=False):
        task = asyncio.create_task(retriever.retrieve_hybrid("elm"))
        try:
            await asyncio.wait_for(failed.wait(), 3)
            for _ in range(5):
                await asyncio.sleep(0)
            assert not task.done()
        finally:
            delay.release.set()
            with pytest.raises(ValueError, match="vector unavailable"):
                await task
    assert delay.finished.is_set()


@pytest.mark.integration
async def test_worker_isolates_chacha_operation_uses_no_checkpoint_close_and_keeps_tx_on_caller_thread(
    tmp_path, monkeypatch
):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
        chacha_operation,
        current_connection_state,
    )

    db_path = str(tmp_path / "chacha.sqlite")
    db = CharactersRAGDB(db_path=db_path, client_id="19")
    mem_db = CharactersRAGDB(db_path=":memory:", client_id="19")
    loop_thread = threading.get_ident()
    close_calls: list[tuple[int, bool]] = []
    observed_states: list[tuple[int, object]] = []
    orig_close = db.close_connection
    orig_search = db.search_notes

    def tracked_close(*, checkpoint: bool = True):
        close_calls.append((threading.get_ident(), checkpoint))
        return orig_close(checkpoint=checkpoint)

    def tracked_search(*args, **kwargs):
        observed_states.append((threading.get_ident(), current_connection_state(db)))
        return orig_search(*args, **kwargs)

    monkeypatch.setattr(db, "close_connection", tracked_close)
    monkeypatch.setattr(db, "search_notes", tracked_search)
    retriever = dr.NotesDBRetriever(None, dr.RetrievalConfig(use_vector=False), chacha_db=db)
    mem_threads: list[int] = []
    orig_mem_search = mem_db.search_notes

    def tracked_mem_search(*args, **kwargs):
        mem_threads.append(threading.get_ident())
        return orig_mem_search(*args, **kwargs)

    monkeypatch.setattr(mem_db, "search_notes", tracked_mem_search)
    mem_retriever = dr.NotesDBRetriever(None, dr.RetrievalConfig(use_vector=False), chacha_db=mem_db)

    try:
        with scoped_context(user_id=19, is_admin=False):
            with chacha_operation(independent=True):
                parent_state = current_connection_state(db)
                await asyncio.gather(retriever.retrieve("elm"), retriever.retrieve("oak"))
                assert len(observed_states) == 2
                assert all(tid != loop_thread for tid, _ in observed_states)
                assert all(state is not None and state is not parent_state for _, state in observed_states)
                assert observed_states[0][1] is not observed_states[1][1]
                assert close_calls and all(
                    tid != loop_thread and checkpoint is False for tid, checkpoint in close_calls
                )

            # :memory: stays on caller thread.
            await mem_retriever.retrieve("elm")
            assert mem_threads == [loop_thread]

            # Active caller transaction stays on caller thread without closing connection.
            observed_states.clear()
            close_calls.clear()
            with db.transaction():
                await retriever.retrieve("elm")
                assert len(observed_states) == 1
                assert observed_states[0][0] == loop_thread
                assert close_calls == []
    finally:
        orig_close(checkpoint=False)
        mem_db.close_connection(checkpoint=False)
