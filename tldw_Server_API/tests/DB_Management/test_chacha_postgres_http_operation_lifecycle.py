"""HTTP operation owners must release their own PostgreSQL transactions."""

import asyncio
import functools
import inspect
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import anyio
import httpx
import pytest
from fastapi import Depends, FastAPI

from tldw_Server_API.app.api.v1.API_Deps import ChaCha_Notes_DB_Deps as deps
from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import buddies, flashcards, notes
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha import runtime as runtime_module
from tldw_Server_API.app.core.DB_Management.chacha import schema_sql
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
    ChaChaOperationMiddleware,
    current_connection_state,
)
from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager, get_chacha_runtime
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.Utils.app_services import app_services
from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes

pytestmark = pytest.mark.integration

DUE_PATH = "/api/v1/flashcards/source-review-plans/due"
NOTES_PATH = "/api/v1/notes/"
_request_path = ContextVar("http_lifecycle_test_path", default=None)
_inside_endpoint = ContextVar("http_lifecycle_test_inside_endpoint", default=False)


@pytest.fixture
def pg_http(request, pg_database_config, tmp_path, monkeypatch):
    """Supply the official DB to the real cached dependency, without replacing it."""
    import psycopg
    from psycopg.rows import dict_row

    monkeypatch.setattr(schema_sql, "_NOTES_MOODBOARD_STUDIO_V61_POSTGRES_LOCK_TIMEOUT", "100ms")
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    # A real cache rebuild must resolve the same official PostgreSQL database.
    from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB as chacha_module

    monkeypatch.setattr(chacha_module, "get_content_backend", lambda _config: backend)
    db = CharactersRAGDB(tmp_path / "http.db", client_id="1", backend=backend)
    note = db.add_note(title="Committed title", content="HTTP lifetime fixture")
    db.sync_note_folders(note, ["Research"])
    db.add_character_card({"name": deps.DEFAULT_CHARACTER_NAME, "description": "Existing fixture"})
    populated = getattr(request, "param", False)
    if populated:
        db.workspace_store.create_source_review_plan(
            title="HTTP due plan",
            starts_on="2020-01-01",
            timezone_name="UTC",
            source_bundle_json={"items": [{"source_type": "note", "source_id": note, "label": "Fixture"}]},
            schedule=[
                {"offset_value": 1, "offset_unit": "day", "activity_type": "quiz", "due_at": "2020-01-02T00:00:00Z"}
            ],
        )
    db.close_connection()

    # Isolate process-level cache/settings, retaining real cache lookup, health
    # checking, runtime admission, default maintenance and the HTTP dependency.
    owner_dir = tmp_path / "owner"
    monkeypatch.setattr(deps.DatabasePaths, "get_user_base_directory", staticmethod(lambda _user_id: owner_dir))
    runtime = ChaChaRuntimeManager(max_cached=4)
    cache = runtime._instances
    cache[str(owner_dir)] = db
    monkeypatch.setattr(app_services(), "chacha_runtime", runtime)
    executor = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(runtime, "executor", lambda: executor)

    observations = []
    checkouts = []
    observer = psycopg.connect(
        host=pg_database_config.pg_host,
        port=pg_database_config.pg_port,
        dbname=pg_database_config.pg_database,
        user=pg_database_config.pg_user,
        password=pg_database_config.pg_password,
        autocommit=True,
        row_factory=dict_row,
    )

    def observe_database(database, *, path=None):
        """Track owned checkout generations without adopting borrowed connections."""
        original_connection = database._get_thread_connection

        def observe_connection():
            """Record the actual owner and checkout, retaining native acquisition."""
            raw = original_connection()
            observed_path = _request_path.get() or path
            if observed_path is not None:
                if _inside_endpoint.get():
                    observations.append((observed_path, threading.get_ident(), raw))
                state = current_connection_state(database)
                if (
                    state is not None
                    and not state.borrowed
                    and not any(item.state is state and item.raw is raw and item.snapshot is None for item in checkouts)
                ):
                    checkouts.append(
                        SimpleNamespace(
                            path=observed_path, state=state, raw=raw, snapshot=None, handed_back=threading.Event()
                        )
                    )
            return raw

        monkeypatch.setattr(database, "_get_thread_connection", observe_connection)

    def capture_handback(raw):
        """Freeze cleanup evidence before another owner can reuse this checkout."""
        for item in tuple(checkouts):
            if item.raw is raw and item.snapshot is None:
                item.snapshot = _snapshot(observer, raw)
                item.handed_back.set()

    # Delegate all transaction cleanup. Observe only after reset/rollback, while
    # the checkout is still unavailable to a different operation. The observer
    # must not borrow from this pool.
    pool = backend.get_pool()
    original_publish = pool._pool._add_to_pool

    def publish(raw):
        """Observe native psycopg reset, then delegate checkout publication."""
        capture_handback(raw)
        return original_publish(raw)

    monkeypatch.setattr(pool._pool, "_add_to_pool", publish)
    observe_database(db)
    real_create_and_prepare = chacha_db_provider.create_and_prepare_chacha_db

    def create_and_observe(user_id, client_id):
        """Retain real initialization and observe every rebuilt HTTP handle."""
        database = real_create_and_prepare(user_id, client_id)
        observe_database(database)
        return database

    monkeypatch.setattr(chacha_db_provider, "create_and_prepare_chacha_db", create_and_observe)
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(flashcards.router, prefix="/api/v1")
    app.include_router(buddies.router, prefix="/api/v1/buddies")
    app.include_router(notes.router, prefix="/api/v1/notes")
    user = User(id=1, username="http-owner", email=None, is_active=True)
    limiter = SimpleNamespace(check_user_rate_limit=AsyncMock(return_value=(True, {})))
    app.dependency_overrides[deps.get_request_user] = lambda: user
    app.dependency_overrides[auth_deps.get_request_user] = lambda: user
    app.dependency_overrides[auth_deps.check_rate_limit] = lambda: None
    app.dependency_overrides[auth_deps.get_rate_limiter_dep] = lambda: limiter

    def override_rate_dependencies(dependant):
        for child in dependant.dependencies:
            if getattr(child.call, "_tldw_rate_limit_resource", None):
                app.dependency_overrides[child.call] = lambda: None
            override_rate_dependencies(child)

    for route in iter_served_routes(app.routes):
        if route.dependant is not None:
            override_rate_dependencies(route.dependant)

    # The dependency's compatibility check imports main.app, but no main app
    # startup runs. Ensure an unrelated test override cannot replace this seam.
    from tldw_Server_API.app.main import app as main_app

    monkeypatch.delitem(main_app.dependency_overrides, deps.get_chacha_db_for_user, raising=False)

    @app.middleware("http")
    async def identify_request(request, call_next):
        token = _request_path.set(request.url.path)
        try:
            return await call_next(request)
        finally:
            _request_path.reset(token)

    f = SimpleNamespace(
        app=app,
        db=db,
        backend=backend,
        config=pg_database_config,
        tmp_path=tmp_path,
        note=note,
        populated=populated,
        observations=observations,
        observer=observer,
        checkouts=checkouts,
        observe_database=observe_database,
    )
    try:
        yield f
    finally:
        executor.shutdown(wait=True)
        db.close_all_connections()
        for cached_database in cache.values():
            cached_database.close_all_connections()
        backend.get_pool().close_all()
        observer.close()


async def _run(f, operation):
    """Exercise actual async dependencies and one deterministic AnyIO worker."""
    # Observe endpoint work separately from the real dependency's health and
    # default-character workers, without replacing any dependency or handler.
    for route in iter_served_routes(f.app.routes):
        if route.dependant is None:
            continue
        original = route.dependant.call

        def instrument(handler):
            if inspect.iscoroutinefunction(handler):

                @functools.wraps(handler)
                async def async_body(*args, **kwargs):
                    token = _inside_endpoint.set(True)
                    try:
                        return await handler(*args, **kwargs)
                    finally:
                        _inside_endpoint.reset(token)

                return async_body

            @functools.wraps(handler)
            def sync_body(*args, **kwargs):
                token = _inside_endpoint.set(True)
                try:
                    return handler(*args, **kwargs)
                finally:
                    _inside_endpoint.reset(token)

            return sync_body

        route.dependant.call = instrument(original)
    limiter = anyio.to_thread.current_default_thread_limiter()
    previous = limiter.total_tokens
    limiter.total_tokens = 1
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=f.app, raise_app_exceptions=False), base_url="http://test"
        ) as client:
            await operation(client)
        if get_chacha_runtime()._tasks:
            await asyncio.gather(*tuple(get_chacha_runtime()._tasks))
    finally:
        limiter.total_tokens = previous


def _snapshot(observer, raw):
    """Sample a withheld checkout using an independent autocommit lock observer."""
    pid = raw.info.backend_pid
    rows = observer.execute(
        "SELECT DISTINCT c.relname FROM pg_locks l JOIN pg_class c ON c.oid=l.relation "
        "JOIN pg_namespace n ON n.oid=c.relnamespace WHERE l.pid=%s AND n.nspname='public' "
        "AND c.relkind IN ('r','p') ORDER BY c.relname",
        (pid,),
    ).fetchall()
    return {
        "pid": pid,
        "closed": raw.closed,
        "transaction": raw.info.transaction_status.name,
        "relations": [row["relname"] for row in rows],
    }


def _states(f, path=None):
    """Require handback evidence for every observed request-owned checkout."""
    checkouts = [item for item in f.checkouts if path is None or item.path == path]
    assert checkouts, "The real request did not reach an owned database connection"
    for item in checkouts:
        assert item.handed_back.wait(5), "Request checkout was not handed back"
    return [item.snapshot for item in checkouts]


def _prefer_returned_checkout(f, raw, monkeypatch):
    """Select the real returned checkout without assuming FIFO or LIFO ordering."""
    pool = f.backend.get_pool()
    original_get = pool.get_connection

    def prefer_returned_checkout():
        """Hold competing checkouts only while finding the requested connection."""
        held = []
        try:
            for _ in range(f.config.pool_size):
                candidate = original_get()
                if candidate is raw:
                    return candidate
                held.append(candidate)
            pytest.fail("The original open checkout was not returned to its pool")
        finally:
            for candidate in held:
                pool.return_connection(candidate)

    monkeypatch.setattr(pool, "get_connection", prefer_returned_checkout)


def _assert_finished(f, path=None):
    states = _states(f, path)
    assert all(row["transaction"] == "IDLE" and not row["relations"] for row in states), states


def _replacement(f):
    from psycopg.conninfo import make_conninfo

    config = f.config
    replacement_config = replace(
        config,
        connection_string=make_conninfo(
            host=config.pg_host,
            port=str(config.pg_port),
            dbname=config.pg_database,
            user=config.pg_user,
            password=config.pg_password,
            options="-c lock_timeout=100ms",
        ),
    )
    backend = DatabaseBackendFactory.create_backend(replacement_config)
    replacement = None
    try:
        replacement = CharactersRAGDB(f.tmp_path / "replacement.db", client_id="1", backend=backend)
        assert replacement.get_note_by_id(f.note)["content"] == "HTTP lifetime fixture"
    finally:
        if replacement is not None:
            replacement.close_all_connections()
        backend.get_pool().close_all()


def test_real_dependency_cache_rebuild_retains_official_postgres(pg_http, monkeypatch):
    """Health eviction must reopen the fixture database, preserving real HTTP cleanup."""
    f = pg_http
    real_probe = runtime_module.probe_chacha_connection
    probed = []
    rebuilt = None

    def reject_first_probe(database):
        probed.append(database)
        if len(probed) == 1:
            raise RuntimeError("Force the real dependency's cache-rebuild path")
        return real_probe(database)

    monkeypatch.setattr(runtime_module, "probe_chacha_connection", reject_first_probe)

    async def operation(client):
        nonlocal rebuilt
        rebuilt = await deps.get_chacha_db_for_owner(1)
        assert rebuilt is not f.db
        assert rebuilt.backend is f.backend
        response = await client.get(NOTES_PATH)
        assert response.status_code == 200
        assert response.json()["notes"][0]["title"] == "Committed title"
        assert probed[0] is f.db and rebuilt in probed[1:]
        _assert_finished(f, NOTES_PATH)

    try:
        asyncio.run(_run(f, operation))
    finally:
        if rebuilt is not None:
            rebuilt.close_all_connections()


@pytest.mark.parametrize("pg_http", [False, True], indirect=True, ids=["empty", "populated"])
def test_real_dependency_http_chain_allows_live_replacement(pg_http):
    f = pg_http

    async def operation(client):
        due = await client.get(DUE_PATH)
        assert due.status_code == 200
        assert due.json()["total"] == int(f.populated)
        assert (await client.get("/api/v1/buddies")).json() == {"buddies": []}
        attachment = await client.get("/api/v1/buddies/attachment")
        assert attachment.status_code == 200
        assert attachment.json()["attachment"] is None
        for path in [
            "/api/v1/notes/keywords/?include_note_counts=true",
            "/api/v1/notes/collections?include_keywords=true",
        ]:
            assert (await client.get(path)).status_code == 200
        notes_response = await client.get(NOTES_PATH)
        assert notes_response.status_code == 200
        assert notes_response.json()["notes"][0]["title"] == "Committed title"
        due_threads = {thread for path, thread, _ in f.observations if path == DUE_PATH}
        buddy_threads = {thread for path, thread, _ in f.observations if path == "/api/v1/buddies"}
        notes_threads = {thread for path, thread, _ in f.observations if path == NOTES_PATH}
        assert due_threads == buddy_threads
        assert due_threads.isdisjoint(notes_threads)
        states = _states(f)
        assert all(not row["closed"] for row in states)
        try:
            _replacement(f)
        except CharactersRAGDBError as exc:
            pytest.fail(f"Live HTTP replacement failed with {type(exc).__name__}; request connection states: {states}")
        _assert_finished(f)

    asyncio.run(_run(f, operation))


@pytest.mark.parametrize("path", [DUE_PATH, "/api/v1/buddies", "/api/v1/buddies/attachment", NOTES_PATH])
def test_completed_http_read_does_not_retain_a_transaction(pg_http, path):
    async def operation(client):
        assert (await client.get(path)).status_code == 200
        _assert_finished(pg_http, path)

    asyncio.run(_run(pg_http, operation))


@pytest.mark.parametrize("mode", ["sync-handoff", "joined-task", "failure", "cancel"])
def test_http_failure_handoff_and_child_work_release_their_owned_reads(pg_http, mode):
    f = pg_http
    entered = asyncio.Event()

    @f.app.get("/probe/read")
    async def read(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        def perform_read():
            rows, total = db.workspace_store.list_due_source_review_occurrences(now_utc="2026-09-17T00:00:00Z")
            assert rows == [] and total == 0

        if mode == "sync-handoff":
            await anyio.to_thread.run_sync(perform_read)
        elif mode == "joined-task":

            async def child():
                await asyncio.sleep(0)
                perform_read()

            await asyncio.create_task(child())
        else:
            perform_read()
        if mode == "failure":
            raise RuntimeError("Fixture route failure")
        if mode == "cancel":
            entered.set()
            await asyncio.Event().wait()
        return {"read": True}

    async def operation(client):
        if mode == "cancel":
            pending = asyncio.create_task(client.get("/probe/read"))
            await asyncio.wait_for(entered.wait(), timeout=5)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            response = await client.get("/probe/read")
            assert response.status_code == (500 if mode == "failure" else 200)
        _assert_finished(f, "/probe/read")

    asyncio.run(_run(f, operation))


@pytest.mark.parametrize("pending_write", [False, True], ids=["read", "undecided-write"])
def test_http_cleanup_survives_default_worker_reusing_endpoint_pid(pg_http, monkeypatch, pending_write):
    """Qualify request cleanup while real maintenance holds the returned PID."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import BackendCursorWrapper

    f = pg_http
    begin = threading.Event()
    read_entered = threading.Event()
    release = threading.Event()
    worker = {}
    endpoint = []
    owned = chacha_db_provider._ensure_default_character_owned
    original_execute = BackendCursorWrapper.execute

    def hold_worker(db):
        """Keep independent maintenance from checking out until the response ends."""
        worker["thread"] = threading.get_ident()
        assert begin.wait(5), "The HTTP request did not hand back its checkout"
        return owned(db)

    def hold_read(cursor, query, *args, **kwargs):
        """Hold maintenance's real SELECT open across the cleanup assertion."""
        result = original_execute(cursor, query, *args, **kwargs)
        if threading.get_ident() == worker.get("thread") and "SELECT id FROM character_cards" in query:
            worker["raw"] = cursor._connection
            read_entered.set()
            assert release.wait(5), "The cleanup assertion did not release maintenance"
        return result

    monkeypatch.setattr(chacha_db_provider, "_ensure_default_character_owned", hold_worker)
    monkeypatch.setattr(BackendCursorWrapper, "execute", hold_read)

    @f.app.get("/probe/reuse")
    async def read(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        """Leave request reads and any undecided write to native owner teardown."""
        endpoint.append(db._get_thread_connection())
        assert db.get_note_by_id(f.note)["title"] == "Committed title"
        if pending_write:
            db.execute_query("UPDATE notes SET title=? WHERE id=?", ("Undecided title", f.note))
        return {"read": True}

    async def operation(client):
        """Check handback while the reused PID is provably busy with maintenance."""
        try:
            assert (await client.get("/probe/reuse")).status_code == 200
            _assert_finished(f, "/probe/reuse")
            _prefer_returned_checkout(f, endpoint[0], monkeypatch)
            begin.set()
            assert await asyncio.to_thread(read_entered.wait, 5), "Maintenance did not enter its real SELECT"
            assert worker["raw"] is endpoint[0], "Maintenance did not reuse the endpoint checkout"
            pid = endpoint[0].info.backend_pid
            assert worker["raw"].info.transaction_status.name == "INTRANS"
            assert f.observer.execute(
                "SELECT 1 FROM pg_locks l JOIN pg_class c ON c.oid=l.relation "
                "WHERE l.pid=%s AND c.relname='character_cards'",
                (pid,),
            ).fetchall()
            assert (
                f.observer.execute("SELECT title FROM notes WHERE id=%s", (f.note,)).fetchone()["title"]
                == "Committed title"
            )
            _assert_finished(f, "/probe/reuse")
        finally:
            begin.set()
            release.set()

    asyncio.run(_run(f, operation))


@pytest.mark.parametrize("owner", ["implicit", "raw-begin", "chacha", "nested", "external-backend"])
@pytest.mark.parametrize("commit", [False, True], ids=["rollback", "commit"])
def test_http_caller_keeps_pending_write_until_explicit_decision(pg_http, owner, commit):
    f = pg_http

    @f.app.post("/probe/caller")
    async def caller(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        raw = db._get_thread_connection()
        with ExitStack() as stack:
            if owner == "raw-begin":
                db.get_connection().execute("BEGIN")
            elif owner == "external-backend":
                stack.enter_context(db.backend.transaction(connection=raw))
            elif owner in {"chacha", "nested"}:
                stack.enter_context(db.transaction())
                if owner == "nested":
                    stack.enter_context(db.transaction())
            db.execute_query("UPDATE notes SET title=? WHERE id=?", ("Pending title", f.note))
            # A nested non-HTTP accessor must keep this caller's owner/connection.
            nested = await deps.get_chacha_db_for_user_id(1)
            assert nested.get_note_by_id(f.note)["title"] == "Pending title"
            assert raw.info.transaction_status.name == "INTRANS"
            assert f.backend.execute("SELECT title FROM notes WHERE id=%s", (f.note,)).scalar == "Committed title"
            if commit:
                raw.commit()
            else:
                raw.rollback()
        return {"decided": True}

    async def operation(client):
        response = await client.post("/probe/caller")
        assert response.status_code == 200
        expected = "Pending title" if commit else "Committed title"
        assert f.backend.execute("SELECT title FROM notes WHERE id=%s", (f.note,)).scalar == expected
        _assert_finished(f, "/probe/caller")

    asyncio.run(_run(f, operation))


def test_late_probe_eviction_preserves_http_checkout(pg_http: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed probe after the deadline evicts for later requests only."""
    f = pg_http
    release = threading.Event()
    runtime = get_chacha_runtime()

    def delayed_failure(database: CharactersRAGDB) -> None:
        """Finish the independent probe after the request has an uncommitted write."""
        if database is f.db:
            if not release.wait(timeout=30):
                pytest.fail("request never reached the pending write")
            raise RuntimeError("late health probe failure")

    monkeypatch.setattr(runtime_module, "probe_chacha_connection", delayed_failure)

    @f.app.post("/probe/late")
    async def late(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)) -> dict[str, object]:
        """Wait for eviction before resolving the same owner again."""
        raw = db._get_thread_connection()
        db.execute_query("UPDATE notes SET title=? WHERE id=?", ("Pending title", f.note))
        release.set()
        await asyncio.gather(*tuple(runtime._probes.values()))
        assert db not in runtime.cached_instances()
        nested = await deps.get_chacha_db_for_user_id(1)
        title = nested.get_note_by_id(f.note)["title"]
        raw.rollback()
        return {"same": nested is db, "title": title}

    @f.app.get("/probe/fresh")
    async def fresh(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)) -> dict[str, object]:
        """The next request must open a replacement after eviction."""
        return {"replaced": db is not f.db, "title": db.get_note_by_id(f.note)["title"]}

    async def operation(client: httpx.AsyncClient) -> None:
        """Check transaction visibility and normal recovery on the next request."""
        try:
            response = await client.post("/probe/late")
            assert response.json() == {"same": True, "title": "Pending title"}
            _assert_finished(f, "/probe/late")
            response = await client.get("/probe/fresh")
            assert response.json() == {"replaced": True, "title": "Committed title"}
        finally:
            release.set()

    asyncio.run(_run(f, operation))


def test_nested_accessor_keeps_request_instance_when_reprobe_would_evict(
    pg_http: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mid-request health re-probe must not split the request across two instances.

    The cached-instance probe has a 1s deadline. When it expired for the nested
    accessor in CI, the cache evicted the instance the request was using and
    rebuilt it, so the nested lookup got a separate connection and could not see
    the caller's pending write (TASK-13412).
    """
    f = pg_http
    real_probe = runtime_module.probe_chacha_connection
    probed: list[CharactersRAGDB] = []

    def fail_after_first_probe(database: CharactersRAGDB) -> None:
        """Stand in for the deadline expiring on any probe after the dependency's."""
        probed.append(database)
        if len(probed) > 1:
            raise RuntimeError("Emulate an expired mid-request health probe")
        return real_probe(database)

    monkeypatch.setattr(runtime_module, "probe_chacha_connection", fail_after_first_probe)

    @f.app.post("/probe/nested-reprobe")
    async def nested_reprobe(
        db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user),
    ) -> dict[str, object]:
        """Write without committing, then resolve the DB again mid-request and read back."""
        raw = db._get_thread_connection()
        db.execute_query("UPDATE notes SET title=? WHERE id=?", ("Pending title", f.note))
        nested = await deps.get_chacha_db_for_user_id(1)
        title = nested.get_note_by_id(f.note)["title"]
        raw.rollback()
        return {"same_instance": nested is db, "title": title}

    async def operation(client: httpx.AsyncClient) -> None:
        """Run the nested lookup and check it shared the request's instance and connection."""
        response = await client.post("/probe/nested-reprobe")
        assert response.json() == {"same_instance": True, "title": "Pending title"}
        assert probed == [f.db], "Only the request's first resolution should probe"
        assert f.backend.execute("SELECT title FROM notes WHERE id=%s", (f.note,)).scalar == "Committed title"
        _assert_finished(f, "/probe/nested-reprobe")

    asyncio.run(_run(f, operation))


@pytest.mark.parametrize("settle_check", [False, True], ids=["no-auto-commit-control", "owned-teardown"])
def test_http_success_does_not_commit_an_undecided_write(pg_http, settle_check):
    f = pg_http

    @f.app.post("/probe/undecided")
    async def undecided(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        db.execute_query("UPDATE notes SET title=? WHERE id=?", ("Pending title", f.note))
        assert db.get_note_by_id(f.note)["title"] == "Pending title"
        return {"accepted": True}

    async def operation(client):
        assert (await client.post("/probe/undecided")).status_code == 200
        assert f.backend.execute("SELECT title FROM notes WHERE id=%s", (f.note,)).scalar == "Committed title"
        if settle_check:
            _assert_finished(f, "/probe/undecided")

    asyncio.run(_run(f, operation))


def test_another_http_owner_cannot_observe_or_settle_pending_work(pg_http):
    f = pg_http
    entered = asyncio.Event()
    release = asyncio.Event()

    @f.app.post("/probe/held-write")
    async def held_write(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        raw = db._get_thread_connection()
        db.execute_query("UPDATE notes SET title=? WHERE id=?", ("Pending title", f.note))
        entered.set()
        try:
            await release.wait()
            assert not raw.closed
            assert raw.info.transaction_status.name == "INTRANS"
            assert db.get_note_by_id(f.note)["title"] == "Pending title"
            return {"pending_preserved": True}
        finally:
            raw.rollback()

    async def operation(client):
        pending = asyncio.create_task(client.post("/probe/held-write"))
        await asyncio.wait_for(entered.wait(), timeout=5)
        try:
            other = await client.get(NOTES_PATH)
            assert other.status_code == 200
            title = other.json()["notes"][0]["title"]
        finally:
            release.set()
            first = await pending
        assert first.status_code == 200
        assert first.json() == {"pending_preserved": True}
        assert title == "Committed title", "A different HTTP request observed another owner's uncommitted write"

    asyncio.run(_run(f, operation))


@pytest.mark.parametrize("independent_child", [False, True], ids=["closed-owner-rejected", "explicit-new-owner"])
def test_detached_task_must_not_reuse_finished_http_owner(pg_http, independent_child):
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
        ClosedChaChaOperationError,
        chacha_operation,
    )

    f = pg_http
    release = asyncio.Event()
    children = []

    @f.app.get("/probe/detached")
    async def detach(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        db.workspace_store.list_due_source_review_occurrences(now_utc="2026-09-17T00:00:00Z")

        async def child():
            await release.wait()
            if independent_child:
                with chacha_operation(independent=True):
                    db.workspace_store.list_due_source_review_occurrences(now_utc="2026-09-17T00:00:00Z")
            else:
                with pytest.raises(ClosedChaChaOperationError):
                    db.get_note_by_id(f.note)

        children.append(asyncio.create_task(child()))
        return {"scheduled": True}

    async def operation(client):
        assert (await client.get("/probe/detached")).status_code == 200
        release.set()
        await asyncio.gather(*children)
        _assert_finished(f, "/probe/detached")

    asyncio.run(_run(f, operation))


@pytest.mark.parametrize("bind", [False, True], ids=["legacy-not-adopted", "explicit-external-binding"])
@pytest.mark.parametrize("commit", [False, True], ids=["rollback", "commit"])
def test_http_scope_preserves_preexisting_external_write(pg_http, bind, commit):
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ExternalConnection, chacha_operation

    f = pg_http
    raw = f.db._get_thread_connection()
    f.db.execute_query("UPDATE notes SET title=? WHERE id=?", ("External pending", f.note))
    assert raw.info.transaction_status.name == "INTRANS"

    @f.app.get("/probe/external")
    async def external(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        if bind:
            with chacha_operation(independent=True, bindings=(ExternalConnection(db, raw, f.backend),)):
                with db.transaction():
                    assert db._get_thread_connection() is raw
                    title = db.get_note_by_id(f.note)["title"]
                db.close_connection()  # A borrowed checkout cannot be returned by this helper.
                assert not raw.closed and raw.info.transaction_status.name == "INTRANS"
        else:
            assert db._get_thread_connection() is not raw
            title = db.get_note_by_id(f.note)["title"]
        return {"title": title}

    async def operation(client):
        response = await client.get("/probe/external")
        assert response.status_code == 200
        assert response.json()["title"] == ("External pending" if bind else "Committed title")
        assert not raw.closed and raw.info.transaction_status.name == "INTRANS"
        assert f.backend.execute("SELECT title FROM notes WHERE id=%s", (f.note,)).scalar == "Committed title"
        (raw.commit if commit else raw.rollback)()
        assert f.backend.execute("SELECT title FROM notes WHERE id=%s", (f.note,)).scalar == (
            "External pending" if commit else "Committed title"
        )

    try:
        asyncio.run(_run(f, operation))
    finally:
        raw.rollback()
        f.db.close_connection()


@pytest.mark.parametrize("failure", [False, True], ids=["complete", "background-failure"])
def test_http_owner_lives_through_stream_and_background_work(pg_http, failure):
    from starlette.background import BackgroundTask
    from starlette.responses import StreamingResponse

    f = pg_http
    raw_connections = []
    phases = []

    @f.app.get("/probe/stream")
    async def stream(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        def read(phase):
            raw = db._get_thread_connection()
            raw_connections.append(raw)
            db.workspace_store.list_due_source_review_occurrences(now_utc="2026-09-17T00:00:00Z")
            assert raw.info.transaction_status.name == "INTRANS"
            phases.append(phase)

        async def body():
            read("stream-start")
            yield b"first "
            await asyncio.sleep(0)
            read("stream-end")
            yield b"last"

        def background():
            read("background")
            if failure:
                raise RuntimeError("Expected background failure")

        return StreamingResponse(body(), background=BackgroundTask(background))

    async def operation(client):
        response = await client.get("/probe/stream")
        assert response.status_code == 200 and response.text == "first last"
        assert phases == ["stream-start", "stream-end", "background"]
        assert len({id(raw) for raw in raw_connections}) == 1
        _assert_finished(f, "/probe/stream")

    asyncio.run(_run(f, operation))


def test_two_account_databases_have_separate_checkouts_and_visible_notes(pg_http, monkeypatch):
    from fastapi import Request

    f = pg_http
    other = CharactersRAGDB(f.tmp_path / "second-owner.db", client_id="2", backend=f.backend)
    other_note = other.add_note(title="Other owner", content="Private second owner fixture")
    other.close_connection()
    f.observe_database(other)
    owner_dirs = {1: f.tmp_path / "owner", 2: f.tmp_path / "other-owner"}
    monkeypatch.setattr(
        deps.DatabasePaths, "get_user_base_directory", staticmethod(lambda user_id: owner_dirs[int(user_id)])
    )
    get_chacha_runtime()._instances[str(owner_dirs[2])] = other
    raw_by_user = {}

    async def identity(request: Request):
        return User(id=int(request.headers.get("X-Fixture-User", "1")), username="fixture", email=None, is_active=True)

    f.app.dependency_overrides[deps.get_request_user] = identity
    f.app.dependency_overrides[auth_deps.get_request_user] = identity
    entered = asyncio.Event()
    release = asyncio.Event()

    @f.app.get("/probe/account")
    async def account(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        owner = int(db.client_id)
        raw_by_user[owner] = db._get_thread_connection()
        selected = f.note if owner == 1 else other_note
        note = db.get_note_by_id(selected)
        if owner == 1:
            db.execute_query("UPDATE notes SET title=? WHERE id=?", ("Private pending", f.note))
            entered.set()
            await release.wait()
            assert db.get_note_by_id(f.note)["title"] == "Private pending"
        return {"title": note["title"]}

    async def operation(client):
        first = asyncio.create_task(client.get("/probe/account", headers={"X-Fixture-User": "1"}))
        await asyncio.wait_for(entered.wait(), timeout=5)
        try:
            second = await client.get("/probe/account", headers={"X-Fixture-User": "2"})
            assert second.status_code == 200 and second.json() == {"title": "Other owner"}
            assert raw_by_user[1] is not raw_by_user[2]
            assert raw_by_user[1].info.transaction_status.name == "INTRANS"
        finally:
            release.set()
            completed = await first
        assert completed.status_code == 200
        _assert_finished(f, "/probe/account")
        assert f.backend.execute("SELECT title FROM notes WHERE id=%s", (f.note,)).scalar == "Committed title"

    asyncio.run(_run(f, operation))


def test_request_can_finalize_repeatedly_without_reusing_closed_owner(pg_http):
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
        ClosedChaChaOperationError,
        chacha_operation,
    )

    f = pg_http

    @f.app.get("/probe/finish")
    async def finish(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        with chacha_operation() as owner:
            db.workspace_store.list_due_source_review_occurrences(now_utc="2026-09-17T00:00:00Z")
            owner.close()
            owner.close()
            _assert_finished(f, "/probe/finish")
            with pytest.raises(ClosedChaChaOperationError):
                db.get_note_by_id(f.note)
        return {"finished": True}

    async def operation(client):
        assert (await client.get("/probe/finish")).json() == {"finished": True}
        assert (await client.get(NOTES_PATH)).status_code == 200
        _assert_finished(f)

    asyncio.run(_run(f, operation))


def test_real_initializer_and_default_worker_finish_independent_scopes(pg_http, monkeypatch):
    """Observe initializer ownership and default-worker cleanup before pool reuse."""
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import current_connection_state

    f = pg_http
    created = []
    initialization_states = []

    def construct(*args, **kwargs):
        db = CharactersRAGDB(*args, **kwargs, backend=f.backend)
        initialization_states.append(current_connection_state(db))
        f.observe_database(db, path="default-worker")
        created.append(db)
        return db

    monkeypatch.setattr(chacha_db_provider, "CharactersRAGDB", construct)
    monkeypatch.setattr(chacha_db_provider, "_get_chacha_db_path_for_user", lambda _: f.tmp_path / "published.db")
    published = chacha_db_provider.create_and_prepare_chacha_db(3, "3")
    assert published is created[0]
    assert initialization_states[0] is not None
    assert initialization_states[0].conn is None
    # PostgreSQL intentionally skips the SQLite-only bundled visual seed.
    # Exercise the real default-character worker, which does use a checkout.
    asyncio.run(chacha_db_provider._ensure_default_character_async(published, 3))
    _assert_finished(f, "default-worker")
    assert published._get_pinned_backend() is None


def test_closed_borrowed_connection_is_not_replaced_or_returned_by_http_scope(pg_http, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ExternalConnection, chacha_operation

    f = pg_http
    pool = f.backend.get_pool()
    raw = pool.get_connection()
    returned = []
    original_return = pool.return_connection

    def record(connection):
        returned.append(connection)
        return original_return(connection)

    monkeypatch.setattr(pool, "return_connection", record)

    @f.app.get("/probe/closed-borrowed")
    async def borrowed():
        with chacha_operation(independent=True, bindings=(ExternalConnection(f.db, raw, f.backend),)):
            raw.close()  # Only the external owner closes its borrowed connection.
            with pytest.raises(CharactersRAGDBError, match="borrowed"):
                f.db.get_connection()
        assert raw not in returned
        return {"external_preserved": True}

    async def operation(client):
        response = await client.get("/probe/closed-borrowed")
        assert response.status_code == 200
        assert response.json() == {"external_preserved": True}

    try:
        asyncio.run(_run(f, operation))
    finally:
        original_return(raw)


@pytest.mark.parametrize("cancel", [False, True], ids=["response-finishes", "request-cancelled"])
@pytest.mark.parametrize("surface", ["db", "connection", "cursor"])
@pytest.mark.parametrize("query_error", [False, True], ids=["success", "backend-error"])
def test_inflight_detached_worker_cannot_use_a_returned_http_checkout(
    pg_http, monkeypatch, cancel, surface, query_error
):
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperation

    f = pg_http
    entered = threading.Event()
    finalizing = threading.Event()
    release = threading.Event()
    returned = threading.Event()
    query_finished = threading.Event()
    ready = asyncio.Event()
    workers = []
    checkouts = []
    premature_returns = []
    worker_context = ContextVar("inflight_fixture_worker", default=False)
    original_execute = f.backend.execute
    pool = f.backend.get_pool()
    original_return = pool.return_connection
    original_close = ChaChaOperation.close

    def execute(*args, **kwargs):
        if not worker_context.get():
            return original_execute(*args, **kwargs)
        checkouts.append(kwargs["connection"])
        entered.set()
        assert release.wait(timeout=5)
        try:
            return original_execute(*args, **kwargs)
        finally:
            query_finished.set()

    def return_connection(raw):
        if any(raw is item for item in checkouts):
            premature_returns.append(not query_finished.is_set())
            returned.set()
        return original_return(raw)

    def close(owner):
        if entered.is_set() and not query_finished.is_set():
            finalizing.set()
        return original_close(owner)

    monkeypatch.setattr(f.backend, "execute", execute)
    monkeypatch.setattr(pool, "return_connection", return_connection)
    monkeypatch.setattr(ChaChaOperation, "close", close)

    def controller():
        try:
            assert finalizing.wait(timeout=5)
            returned.wait(timeout=0.2)
        finally:
            release.set()

    control = threading.Thread(target=controller)
    control.start()

    @f.app.get("/probe/inflight")
    async def inflight(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        connection = db.get_connection()

        def worker():
            token = worker_context.set(True)
            try:
                query = (
                    "SELECT missing_inflight_column FROM notes WHERE id=?"
                    if query_error
                    else "SELECT id FROM notes WHERE id=?"
                )
                if surface == "db":
                    return db.execute_query(query, (f.note,)).fetchone()
                target = connection if surface == "connection" else connection.cursor()
                return target.execute(query, (f.note,)).fetchone()
            finally:
                worker_context.reset(token)

        workers.append(asyncio.create_task(asyncio.to_thread(worker)))
        assert await asyncio.to_thread(entered.wait, 5)
        ready.set()
        if cancel:
            await asyncio.Event().wait()
        return {"launched": True}

    async def operation(client):
        request = asyncio.create_task(client.get("/probe/inflight"))
        await asyncio.wait_for(ready.wait(), timeout=5)
        if cancel:
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
        else:
            assert (await request).status_code == 200
        rows = await asyncio.gather(*workers, return_exceptions=True)
        if query_error:
            from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError

            assert isinstance(rows[0], (CharactersRAGDBError, DatabaseError))
        else:
            assert rows[0]["id"] == f.note
        assert premature_returns == [False], "The pool received the checkout before its in-flight query finished"
        _assert_finished(f, "/probe/inflight")

    try:
        asyncio.run(_run(f, operation))
    finally:
        release.set()
        control.join(timeout=5)


@pytest.mark.parametrize("decision", ["commit", "rollback", "error"])
def test_inflight_explicit_transaction_retains_checkout_through_its_decision(pg_http, monkeypatch, decision):
    f = pg_http
    entered = threading.Event()
    release = threading.Event()
    workers = []
    raw_connections = []
    returns = []
    pool = f.backend.get_pool()
    original_return = pool.return_connection

    def record(raw):
        if any(raw is item for item in raw_connections):
            returns.append(raw)
        return original_return(raw)

    monkeypatch.setattr(pool, "return_connection", record)

    @f.app.post("/probe/inflight-transaction")
    async def transaction(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        def worker():
            with db.transaction() as conn:
                raw_connections.append(conn._connection)
                conn.execute("UPDATE notes SET title=? WHERE id=?", ("Explicit pending", f.note))
                entered.set()
                assert release.wait(timeout=5)
                if decision == "rollback":
                    conn.rollback()
                elif decision == "error":
                    raise ValueError("Explicit transaction failure")

        workers.append(asyncio.create_task(asyncio.to_thread(worker)))
        assert await asyncio.to_thread(entered.wait, 5)
        return {"transaction_running": True}

    async def operation(client):
        response = await client.post("/probe/inflight-transaction")
        assert response.status_code == 200
        assert not returns, "Response completion returned a checkout with an active explicit transaction"
        assert f.backend.execute("SELECT title FROM notes WHERE id=%s", (f.note,)).scalar == "Committed title"
        release.set()
        result = await asyncio.gather(*workers, return_exceptions=True)
        assert isinstance(result[0], ValueError) if decision == "error" else result == [None]
        assert returns == raw_connections
        _assert_finished(f, "/probe/inflight-transaction")
        assert f.backend.execute("SELECT title FROM notes WHERE id=%s", (f.note,)).scalar == (
            "Explicit pending" if decision == "commit" else "Committed title"
        )

    try:
        asyncio.run(_run(f, operation))
    finally:
        release.set()


def test_retained_wrapper_cannot_execute_from_a_later_http_owner(pg_http):
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ClosedChaChaOperationError

    f = pg_http
    retained = []

    @f.app.get("/probe/capture-wrapper")
    async def capture(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        retained.append(db.get_connection())
        retained.append(retained[0].cursor())
        return {"captured": True}

    @f.app.get("/probe/reuse-wrapper")
    async def reuse(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        assert db.get_note_by_id(f.note)["title"] == "Committed title"
        for wrapper in retained:
            with pytest.raises(ClosedChaChaOperationError):
                wrapper.execute("SELECT id FROM notes WHERE id=?", (f.note,))
        return {"rejected": True}

    async def operation(client):
        assert (await client.get("/probe/capture-wrapper")).status_code == 200
        assert (await client.get("/probe/reuse-wrapper")).json() == {"rejected": True}

    asyncio.run(_run(f, operation))


@pytest.mark.parametrize("later_request", [False, True], ids=["outside-owner", "later-owner"])
def test_retained_connection_cannot_rebind_a_new_cursor_after_return(pg_http, monkeypatch, later_request):
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ClosedChaChaOperationError

    f = pg_http
    retained = []

    @f.app.get("/probe/cursor-source")
    async def capture(db: CharactersRAGDB = Depends(deps.get_chacha_db_for_user)):
        retained.append(db.get_connection())
        return {"captured": True}

    @f.app.get("/probe/new-cursor")
    async def attempt():
        assert f.db.get_note_by_id(f.note)["title"] == "Committed title"
        assert f.db.get_connection()._connection is retained[0]._connection
        with pytest.raises(ClosedChaChaOperationError):
            retained[0].cursor()
        return {"rejected": True}

    async def operation(client):
        assert (await client.get("/probe/cursor-source")).status_code == 200
        if later_request:
            await asyncio.sleep(0)
            if get_chacha_runtime()._tasks:
                await asyncio.gather(*tuple(get_chacha_runtime()._tasks))
            _prefer_returned_checkout(f, retained[0]._connection, monkeypatch)
            assert (await client.get("/probe/new-cursor")).json() == {"rejected": True}
        else:
            with pytest.raises(ClosedChaChaOperationError):
                retained[0].cursor()

    asyncio.run(_run(f, operation))


def test_cold_and_warm_notes_ignore_inactive_corrupt_sqlite(pg_http, monkeypatch):
    """The selected PostgreSQL content store alone serves both mounted notes reads."""
    from tldw_Server_API.app.core.DB_Management import sqlite_policy

    f = pg_http
    inactive = f.tmp_path / "inactive.db"
    inactive.write_bytes(b"invalid sqlite")
    monkeypatch.setattr(chacha_db_provider, "_get_chacha_db_path_for_user", lambda _: inactive)
    runtime = get_chacha_runtime()
    runtime._instances.clear()
    statements = []
    original_execute = f.backend.execute
    original_quick_check = sqlite_policy.run_sqlite_quick_check
    checked = []

    def observe_query(query, *args, **kwargs):
        statements.append(query.strip().upper())
        return original_execute(query, *args, **kwargs)

    def observe_check(path, *args, **kwargs):
        checked.append(path)
        return original_quick_check(path, *args, **kwargs)

    monkeypatch.setattr(f.backend, "execute", observe_query)
    monkeypatch.setattr(sqlite_policy, "run_sqlite_quick_check", observe_check)

    async def operation(client):
        for _ in range(2):
            response = await client.get(NOTES_PATH)
            assert response.status_code == 200
            assert response.json()["notes"][0]["title"] == "Committed title"
        await runtime._drain_tasks()
        assert runtime.health_snapshot()["init_attempts"] == 1
        assert runtime.health_snapshot()["default_char_ensures"] == 1

    asyncio.run(_run(f, operation))
    assert not checked
    assert inactive.read_bytes() == b"invalid sqlite"
    assert not any(statement.startswith("PRAGMA") for statement in statements)
