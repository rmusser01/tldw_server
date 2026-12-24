"""PostgreSQL readers borrowed from a cached Prompt Studio facade."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from cachetools import LRUCache

from tldw_Server_API.app.api.v1.API_Deps import prompt_studio_deps as deps
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import (
    BackendPromptStudioDatabaseBase,
    PromptStudioBackendConnectionWrapper,
)
from tldw_Server_API.app.services import shutdown_resource_cleanup as cleanup

pytestmark = pytest.mark.unit


class CountingPool:
    """Count every checkout and return, including erroneous extra returns."""

    def __init__(self) -> None:
        self.borrowed: list[MagicMock] = []
        self.returned: list[MagicMock] = []

    def get_connection(self) -> MagicMock:
        raw = MagicMock(closed=False)
        self.borrowed.append(raw)
        return raw

    def return_connection(self, raw: MagicMock) -> None:
        self.returned.append(raw)


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[CountingPool]:
    """Use production reader handling without provisioning the schema."""
    pool = CountingPool()
    backend = SimpleNamespace(backend_type=BackendType.POSTGRESQL, get_pool=lambda: pool)
    monkeypatch.setattr(deps, "_db_instances_cache", LRUCache(maxsize=1))
    monkeypatch.setattr(deps, "_get_prompt_studio_db_path_for_user", lambda user: tmp_path / user)
    monkeypatch.setattr(deps, "get_content_backend_instance", lambda: backend)
    monkeypatch.setattr(
        deps,
        "create_prompt_studio_database",
        lambda client, **kwargs: BackendPromptStudioDatabaseBase(client_id=client, **kwargs),
    )
    try:
        yield pool
    finally:
        deps.shutdown_prompt_studio_deps()


def test_worker_reads_return_to_baseline_across_requests(pool: CountingPool) -> None:
    """Reusing a worker or evicting a tenant cannot retain a completed read."""
    with ThreadPoolExecutor(max_workers=1) as worker:
        for user in ("1", "1", "2", "3", "1"):
            with deps.managed_prompt_studio_db({"user_id": user, "client_id": "web"}) as db:
                reader = worker.submit(db.get_connection).result(timeout=5)
                assert reader.raw_connection not in pool.returned
            assert pool.borrowed == pool.returned
            reader.raw_connection.rollback.assert_called_once_with()
    deps.shutdown_prompt_studio_deps()
    assert len(pool.returned) == 5


@pytest.mark.parametrize("retire", ["shutdown", "evict"])
def test_retirement_waits_for_active_request(pool: CountingPool, retire: str) -> None:
    """A worker reader remains usable while another thread retires its facade."""
    ready, resume = Event(), Event()
    with ThreadPoolExecutor(max_workers=1) as worker:
        with deps.managed_prompt_studio_db({"user_id": "1", "client_id": "web"}) as db:

            def read_across_retirement() -> PromptStudioBackendConnectionWrapper:
                reader = db.get_connection()
                ready.set()
                assert resume.wait(timeout=5)
                assert db.get_connection() is reader
                return reader

            future = worker.submit(read_across_retirement)
            try:
                assert ready.wait(timeout=5)
                if retire == "shutdown":
                    deps.shutdown_prompt_studio_deps()
                else:
                    deps._get_or_create_prompt_studio_db("2", "web")
                assert not pool.returned
            finally:
                resume.set()
            reader = future.result(timeout=5)
        deps.shutdown_prompt_studio_deps()
        assert pool.returned == [reader.raw_connection]
        worker.submit(db.close_connection).result(timeout=5)
    assert pool.returned == [reader.raw_connection]
    reader.raw_connection.rollback.assert_called_once_with()


@pytest.mark.asyncio
async def test_application_shutdown_returns_idle_worker_reader(pool: CountingPool) -> None:
    """Exercise the actual lifespan hook after the checkout thread exits."""
    db = deps._get_or_create_prompt_studio_db("1", "web")
    with ThreadPoolExecutor(max_workers=1) as worker:
        reader = worker.submit(db.get_connection).result(timeout=5)

    await cleanup._shutdown_prompt_studio_resources(guard_exceptions=(RuntimeError,))
    assert pool.returned == [reader.raw_connection]
    deps.shutdown_prompt_studio_deps()
    assert len(pool.returned) == 1


def test_idle_eviction_after_worker_exit(pool: CountingPool) -> None:
    """The cache can still release a handle when its thread no longer exists."""
    db = deps._get_or_create_prompt_studio_db("1", "web")
    with ThreadPoolExecutor(max_workers=1) as worker:
        reader = worker.submit(db.get_connection).result(timeout=5)
    deps._get_or_create_prompt_studio_db("2", "web")
    assert pool.returned == [reader.raw_connection]


def test_recreated_facade_retires_independently_of_original(pool: CountingPool) -> None:
    """An older active lease cannot pin a replacement's idle checkout."""
    with deps.managed_prompt_studio_db({"user_id": "1", "client_id": "web"}) as db:
        original = db.get_connection()
        deps._get_or_create_prompt_studio_db("2", "web")
        replacement = deps._get_or_create_prompt_studio_db("1", "web")
        reader = replacement.get_connection()
        deps._get_or_create_prompt_studio_db("2", "web")
        assert pool.returned == [reader.raw_connection]
        assert db.get_connection() is original
    assert pool.returned == [reader.raw_connection, original.raw_connection]


def test_cross_thread_teardown_preserves_other_active_lease(pool: CountingPool) -> None:
    """The thread performing teardown need not be the thread that entered."""
    context = {"user_id": "1", "client_id": "web"}
    with ThreadPoolExecutor(max_workers=1) as worker:
        with deps.managed_prompt_studio_db(context) as active:
            first = active.get_connection()
            with ExitStack() as other:
                db = worker.submit(other.enter_context, deps.managed_prompt_studio_db(context)).result(timeout=5)
                second = worker.submit(db.get_connection).result(timeout=5)
                deps._get_or_create_prompt_studio_db("2", "web")
            # A different thread cannot certify that the entry worker is idle.
            assert not pool.returned
            assert active.get_connection() is first
    assert len(pool.returned) == 2
    assert set(pool.returned) == {first.raw_connection, second.raw_connection}
    for raw in pool.returned:
        raw.rollback.assert_called_once_with()


def test_reused_worker_keeps_offloaded_read_during_cross_thread_teardown(pool: CountingPool) -> None:
    """Ending an earlier lease on another thread cannot release a worker's new read."""
    context = {"user_id": "1", "client_id": "web"}
    started, resume = Event(), Event()
    with ThreadPoolExecutor(max_workers=1) as worker:
        with deps.managed_prompt_studio_db(context) as active, ExitStack() as finishing:
            previous = worker.submit(finishing.enter_context, deps.managed_prompt_studio_db(context)).result(timeout=5)
            assert active is previous

            def use_reader() -> PromptStudioBackendConnectionWrapper:
                reader = active.get_connection()
                started.set()
                assert resume.wait(timeout=5)
                assert active.get_connection() is reader
                return reader

            running = worker.submit(use_reader)
            try:
                assert started.wait(timeout=5)
                deps._get_or_create_prompt_studio_db("2", "web")
                finishing.close()
                assert not pool.returned
            finally:
                resume.set()
            reader = running.result(timeout=5)
        assert pool.returned == [reader.raw_connection]
        reader.raw_connection.rollback.assert_called_once_with()


def test_close_connection_returns_readers_of_ended_threads(pool: CountingPool) -> None:
    """An ended thread cannot return its reader, so the next close does it."""
    db = deps._get_or_create_prompt_studio_db("1", "web")
    with ThreadPoolExecutor(max_workers=1) as live:
        kept = live.submit(db.get_connection).result(timeout=5)
        with ThreadPoolExecutor(max_workers=1) as ended:
            left = ended.submit(db.get_connection).result(timeout=5)

        db.close_connection()

        assert pool.returned == [left.raw_connection]
        left.raw_connection.rollback.assert_called_once_with()
        assert live.submit(db.get_connection).result(timeout=5) is kept


def test_finished_request_returns_readers_of_ended_threads_beside_active_lease(pool: CountingPool) -> None:
    """A lease held by another thread cannot pin the read of a worker that has ended."""
    context = {"user_id": "1", "client_id": "web"}
    with ThreadPoolExecutor(max_workers=1) as other, ExitStack() as held:
        db = other.submit(held.enter_context, deps.managed_prompt_studio_db(context)).result(timeout=5)
        active = other.submit(db.get_connection).result(timeout=5)
        with deps.managed_prompt_studio_db(context), ThreadPoolExecutor(max_workers=1) as worker:
            left = worker.submit(db.get_connection).result(timeout=5)

        assert pool.returned == [left.raw_connection]
        assert other.submit(db.get_connection).result(timeout=5) is active
