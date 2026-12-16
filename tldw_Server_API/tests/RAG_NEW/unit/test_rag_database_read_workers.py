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
