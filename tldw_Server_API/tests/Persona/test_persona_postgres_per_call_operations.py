"""The persona live WebSocket's per-session handle returns each checkout per call (TASK-13861), off the event loop (TASK-13896)."""

import ast
import asyncio
import re
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Persona.exemplar_runtime import resolve_persona_exemplar_runtime_context
from tldw_Server_API.app.core.Persona.exemplar_turn_classifier import PersonaTurnClassification

pytestmark = pytest.mark.integration

_APP = Path(__file__).resolve().parents[2] / "app"
_ENDPOINT = "api/v1/endpoints/persona.py"
_STATE_PREFIX = re.compile(r"\bst\.(?:deps\.)?")


def _bare(text: str) -> str:
    """The name without the per-call state's ``st.`` / ``st.deps.`` prefix (the rewrite put the handle there)."""
    return _STATE_PREFIX.sub("", text)


def _persona_sources() -> dict[str, str]:
    """The endpoint and every ``core/Persona/live_stream_*.py``: the code that holds the session's handle."""
    paths = [_APP / _ENDPOINT, *sorted((_APP / "core/Persona").glob("live_stream_*.py"))]
    return {p.relative_to(_APP).as_posix(): p.read_text(encoding="utf-8") for p in paths}


# Off-loop uses of a persona session's handle, and the wrapper each must use: the WebSocket owns
# every call, and the two helpers its turns call join an HTTP request's operation when there is one.
_OWNED = ("persona_scope_db", "chacha_operation(independent=True)(")
_HANDLE_SITES = {
    "core/Persona/live_conversation.py": ("profile_store", "chacha_operation()("),
    "core/Persona/exemplar_runtime.py": ("persona_scope_db", "chacha_operation()("),
}


def wrapper_violations(sources: dict[str, str]) -> tuple[list[str], int]:
    """``(unwrapped to_thread calls on the handle, wrapped count)``; a file not in ``_HANDLE_SITES`` uses ``_OWNED``."""
    unwrapped, wrapped = [], 0
    for rel, text in sources.items():
        handle, wrapper = _HANDLE_SITES.get(rel, _OWNED)
        for node in ast.walk(ast.parse(text)):
            if not (isinstance(node, ast.Call) and ast.unparse(node.func) == "asyncio.to_thread" and node.args):
                continue
            if handle not in _bare(ast.unparse(node)):
                continue
            callable_text = _bare(ast.unparse(node.args[0]))
            if callable_text.startswith(wrapper):
                wrapped += 1
            else:
                unwrapped.append(f"{rel}:{node.lineno} {callable_text}")
    return unwrapped, wrapped


def test_every_off_loop_persona_handle_call_runs_in_its_own_operation():
    sources = {rel: (_APP / rel).read_text(encoding="utf-8") for rel in _HANDLE_SITES} | _persona_sources()
    unwrapped, wrapped = wrapper_violations(sources)
    assert unwrapped == [], f"wrap these in the file's chacha_operation(...)(callable): {unwrapped}"
    assert wrapped == 24  # persona.py's 19 original calls + 3 admission/transcript calls, and the helpers' 2


# Calls that receive the session's handle but own their ChaCha work themselves, or end the session.
_SELF_OWNING = {
    "asyncio.to_thread",
    "resolve_persona_exemplar_runtime_context",
    "live_conversation.complete_persona_turn",
    "handle_skill_tool_call",
    "persona_scope_db.close_all_connections",
    "persona_scope_db.close_connection",
}
# The session's analytics helpers close over the handle; they are async, so every call is awaited.
_HANDLE_HELPERS = {
    "_resolve_persona_live_event_persona_id",
    "_upsert_persona_live_session_summary_safe",
    "_record_persona_live_voice_event_safe",
}


def event_loop_violations(sources: dict[str, str]) -> tuple[list[str], list[str], int]:
    """``(handle calls on the loop, unawaited helper calls, handle calls examined)``."""
    on_loop, unawaited, examined = [], [], 0
    for rel, text in sources.items():
        tree = ast.parse(text)
        awaited = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Await)}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            target = node.func
            if _bare(ast.unparse(target)) in _HANDLE_HELPERS and id(node) not in awaited:
                unawaited.append(f"{rel}:{node.lineno} {ast.unparse(target)}")
            per_call = isinstance(target, ast.Call) and ast.unparse(target.func).startswith("chacha_operation(")
            callee = target.args[0] if per_call else target
            passes_handle = "persona_scope_db" in {
                _bare(ast.unparse(v)) for v in [*node.args, *(k.value for k in node.keywords)]
            }
            calls_handle = isinstance(callee, ast.Attribute) and _bare(ast.unparse(callee.value)) == "persona_scope_db"
            if passes_handle or calls_handle:
                examined += 1
                if _bare(ast.unparse(callee)) not in _SELF_OWNING:
                    on_loop.append(f"{rel}:{node.lineno} {ast.unparse(target)}")
    return on_loop, unawaited, examined


def test_no_persona_handle_call_runs_on_the_event_loop():
    """On the loop, a call's checkout would stall the whole server for pool_timeout when the pool is full."""
    on_loop, unawaited, examined = event_loop_violations(_persona_sources())
    assert (
        on_loop == []
    ), f"run these as await asyncio.to_thread(chacha_operation(independent=True)(fn), ...): {on_loop}"
    assert unawaited == [], f"await these: {unawaited}"
    # Counted at 0ea4687079 with this logic on the base source: every call that passes or calls the handle.
    assert examined == 23, "the guard no longer sees the handle calls it was written for"


# The session's writes. Each must finish once queued, even if the session's task is cancelled meanwhile.
_WRITES = {
    "persona_scope_db.upsert_persona_live_voice_session_summary",
    "record_persona_live_voice_event",
    "_persist_persona_session_preferences",
}


def shield_violations(sources: dict[str, str]) -> tuple[list[str], int]:
    """``(queued writes not under run_quiescent_operation, shielded count)``."""
    unshielded, shielded = [], 0
    for rel, text in sources.items():
        tree = ast.parse(text)
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and ast.unparse(node.func) == "asyncio.to_thread" and node.args):
                continue
            wrapped = node.args[0]
            inner = _bare(ast.unparse(wrapped.args[0])) if isinstance(wrapped, ast.Call) and wrapped.args else ""
            if inner not in _WRITES:
                continue
            parent = parents.get(node)
            if isinstance(parent, ast.Call) and ast.unparse(parent.func) == "run_quiescent_operation":
                shielded += 1
            else:
                unshielded.append(f"{rel}:{node.lineno} {inner}")
    return unshielded, shielded


def test_every_persona_write_is_shielded_once_queued():
    """A cancel that lands while a write's executor job is still queued would drop the write."""
    assert shield_violations(_persona_sources()) == ([], 4), "wrap these as run_quiescent_operation(asyncio.to_thread(...))"


_GOOD = """
async def f(st, x):
    await asyncio.to_thread(chacha_operation(independent=True)(get_persona_profile), st.persona_scope_db, x)
    await st._record_persona_live_voice_event_safe(x)
    await run_quiescent_operation(asyncio.to_thread(chacha_operation(independent=True)(
        st.persona_scope_db.upsert_persona_live_voice_session_summary), x))
    st._emit = st._emit
    _emit = st._emit
"""
# name -> (source, expected (on-loop, unwrapped, unshielded, unawaited) counts)
_MUTATIONS = {
    "handle-called-on-the-loop": ("async def g(st, x):\n    st.persona_scope_db.get_persona_profile(x)\n", (1, 0, 0, 0)),
    "unwrapped-to-thread": (
        "async def g(st, x):\n    await asyncio.to_thread(st.persona_scope_db.get_persona_profile, x)\n",
        (0, 1, 0, 0),
    ),
    "unshielded-write": (
        "async def g(st, x):\n    await asyncio.to_thread(chacha_operation(independent=True)("
        "st.persona_scope_db.upsert_persona_live_voice_session_summary), x)\n",
        (0, 0, 1, 0),
    ),
    "unawaited-helper": ("async def g(st, x):\n    st._record_persona_live_voice_event_safe(x)\n", (0, 0, 0, 1)),
}


def test_the_source_guards_accept_the_state_prefixed_form():
    sources = {_ENDPOINT: _GOOD}
    assert wrapper_violations(sources) == ([], 2)
    assert event_loop_violations(sources) == ([], [], 1)
    assert shield_violations(sources) == ([], 1)


@pytest.mark.parametrize("filename", [_ENDPOINT, "core/Persona/live_stream_events.py"])
@pytest.mark.parametrize("name", sorted(_MUTATIONS))
def test_the_source_guards_report_each_seeded_mutation(name, filename):
    text, expected = _MUTATIONS[name]
    sources = {filename: _GOOD + "\n" + text}
    on_loop, unawaited, _ = event_loop_violations(sources)
    unwrapped, _ = wrapper_violations(sources)
    unshielded, _ = shield_violations(sources)
    assert (len(on_loop), len(unwrapped), len(unshielded), len(unawaited)) == expected
    assert all(filename in v for v in [*on_loop, *unwrapped, *unshielded, *unawaited])


@pytest.fixture
def session_handles(pg_database_config, tmp_path, monkeypatch):
    """Four persona sessions' own handles on one ten-connection pool that records its holders."""
    pg_database_config.pool_timeout = 5.0
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    pool = backend.get_pool()
    holders, taken, returned = {}, Counter(), Counter()
    original_get, original_return = pool.get_connection, pool.return_connection

    def get_connection():
        raw = original_get()
        taken[id(raw)] += 1
        holders[id(raw)] = threading.current_thread().name
        return raw

    def return_connection(raw):
        returned[id(raw)] += 1
        return original_return(raw)

    monkeypatch.setattr(pool, "get_connection", get_connection)
    monkeypatch.setattr(pool, "return_connection", return_connection)
    handles = [CharactersRAGDB(tmp_path / f"session{n}.db", client_id="1", backend=backend) for n in range(4)]
    for handle in handles:
        handle.close_connection()

    def outstanding():
        return sorted(holders[key] for key, count in (taken - returned).items() for _ in range(count))

    try:
        yield handles, outstanding
    finally:
        for handle in handles:
            handle.close_connection()
        pool.close_all()


async def test_concurrent_persona_sessions_hold_no_checkout_between_calls(session_handles):
    handles, outstanding = session_handles

    async def session(handle):
        for _turn in range(12):
            await resolve_persona_exemplar_runtime_context(
                persona_scope_db=handle,
                user_id="1",
                persona_id="persona-1",
                classifier=PersonaTurnClassification(),
                current_turn_text="hello",
            )

    await asyncio.gather(*(session(handle) for handle in handles))

    # The loop and its default executor threads are alive, as during live sessions.
    assert outstanding() == []


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


@pytest.fixture
def live_session_on_a_small_pool(pg_database_config, tmp_path, monkeypatch):
    """A live persona WebSocket over a PostgreSQL handle whose two-connection pool the test can fill.

    It records, for each checkout, whether it was taken on an event-loop thread and how long
    it waited, and the server loop's gaps between 20 ms heartbeat ticks.
    """
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints import persona as persona_ep
    from tldw_Server_API.tests.Persona.test_persona_ws import fastapi_app

    pg_database_config.pool_size = 2
    pg_database_config.pool_timeout = 10.0
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    pool = backend.get_pool()
    original_get = pool.get_connection
    takes, gaps, stop = [], [], threading.Event()

    def get_connection():
        started = time.monotonic()
        raw = original_get()
        takes.append((_on_event_loop(), round(time.monotonic() - started, 1)))
        return raw

    monkeypatch.setattr(pool, "get_connection", get_connection)
    db = None
    try:
        db = CharactersRAGDB(tmp_path / "persona.db", client_id="1", backend=backend)
        persona_id = db.create_persona_profile(
            {
                "id": "research_assistant",
                "user_id": "1",
                "name": "Research Assistant",
                "mode": "session_scoped",
                "system_prompt": "Helper",
                "is_active": True,
            }
        )
        db.create_persona_session(
            {"id": "pg-live", "persona_id": persona_id, "user_id": "1", "mode": "session_scoped", "status": "active"}
        )
        db.close_connection()

        async def heartbeat():
            last = time.monotonic()
            while not stop.is_set():
                await asyncio.sleep(0.02)
                now = time.monotonic()
                gaps.append(now - last)
                last = now

        beats = []

        async def authenticate(*_args, **_kwargs):
            beats.append(asyncio.get_running_loop().create_task(heartbeat()))  # on the server's loop
            return "1", True, True

        monkeypatch.setattr(persona_ep, "_resolve_authenticated_user_id", authenticate)
        monkeypatch.setattr(persona_ep, "_open_persona_ws_db", lambda _user_id: db)
        with TestClient(fastapi_app) as client, client.websocket_connect("/api/v1/persona/stream") as ws:
            ws.receive_json()
            takes.clear()
            gaps.clear()
            yield SimpleNamespace(ws=ws, pool=pool, hold=original_get, takes=takes, gaps=gaps)
            stop.set()
    finally:
        stop.set()
        try:
            if db is not None:
                db.close_connection()
        finally:
            pool.close_all()


@pytest.mark.parametrize("target", ["live", "queued"])
@pytest.mark.parametrize("failure_stage", ["constructor", "seed"])
async def test_new_persona_fixtures_release_pool_after_setup_failure(monkeypatch, tmp_path, target, failure_stage):
    """A failed handle or seed must not outlive its test-owned pool."""
    import sys
    from types import SimpleNamespace

    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig

    closed = []
    failure = RuntimeError("persona fixture setup failed")
    pool = SimpleNamespace(get_connection=lambda: None, close_all=lambda: closed.append("pool"))
    backend = SimpleNamespace(get_pool=lambda: pool)

    def construct(*_args, **_kwargs):
        if failure_stage == "constructor":
            raise failure

        def seed(_data):
            raise failure

        return SimpleNamespace(create_persona_profile=seed, close_connection=lambda: closed.append("db"))

    monkeypatch.setattr(DatabaseBackendFactory, "create_backend", lambda _config: backend)
    monkeypatch.setattr(sys.modules[__name__], "CharactersRAGDB", construct)
    config = DatabaseConfig(BackendType.POSTGRESQL)
    with pytest.raises(RuntimeError, match="persona fixture setup failed") as caught:
        if target == "live":
            next(live_session_on_a_small_pool.__wrapped__(config, tmp_path, monkeypatch))
        else:
            await test_a_queued_preferences_write_survives_its_task_being_cancelled(config, tmp_path, True)
    assert caught.value is failure  # nosec B101 - setup errors propagate unchanged after owned-resource cleanup.
    assert closed == (
        ["pool"] if failure_stage == "constructor" else ["db", "pool"]
    )  # nosec B101 # Each newly acquired handle and pool must close on setup failure.


def test_a_persona_call_waits_for_a_full_pool_without_stalling_the_event_loop(live_session_on_a_small_pool):
    from tldw_Server_API.tests.Persona.test_persona_ws import _recv_until

    live = live_session_on_a_small_pool
    held = [live.hold() for _ in range(2)]  # other work holds the whole pool for 1.5 s
    release = threading.Timer(1.5, lambda: [live.pool.return_connection(conn) for conn in held])
    release.start()
    try:
        live.ws.send_json({"type": "voice_config", "session_id": "pg-live", "stt": {"model": "tiny"}})
        _recv_until(live.ws, lambda event: event.get("reason_code") == "VOICE_CONFIG_UPDATED", timeout=20)
    finally:
        release.join()

    on_loop = [waited for loop, waited in live.takes if loop]
    longest_wait = max((waited for loop, waited in live.takes if not loop), default=0.0)
    assert (on_loop, longest_wait >= 1.0, max(live.gaps) < 0.75) == ([], True, True), (live.takes, max(live.gaps))


@pytest.mark.parametrize("shielded", [True, False], ids=["shielded", "plain-to-thread"])
async def test_a_queued_preferences_write_survives_its_task_being_cancelled(pg_database_config, tmp_path, shielded):
    """The shield persona.py puts around its writes: a cancel while the write is still queued must not drop it.

    The default executor gets one worker, held busy, so the write's job is queued when its task is cancelled,
    as when a session ends while the executor is saturated. A plain to_thread drops the queued job.
    """
    from concurrent.futures import ThreadPoolExecutor

    from tldw_Server_API.app.api.v1.endpoints import persona as persona_ep
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.Notes_Graph.semantic_publication import run_quiescent_operation

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = None
    release = threading.Event()
    try:
        db = CharactersRAGDB(tmp_path / "persona.db", client_id="1", backend=backend)
        persona_id = db.create_persona_profile(
            {
                "id": "research_assistant",
                "user_id": "1",
                "name": "Research Assistant",
                "mode": "session_scoped",
                "system_prompt": "Helper",
                "is_active": True,
            }
        )
        db.create_persona_session(
            {"id": "pg-live", "persona_id": persona_id, "user_id": "1", "mode": "session_scoped", "status": "active"}
        )
        db.close_connection()
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        busy = loop.run_in_executor(None, release.wait, 5)  # the only worker is taken
        write = asyncio.to_thread(
            chacha_operation(independent=True)(persona_ep._persist_persona_session_preferences),
            db,
            session_id="pg-live",
            user_id="1",
            base_preferences={},
            patch_preferences={"use_memory_context": False},
        )
        task = asyncio.create_task(run_quiescent_operation(write) if shielded else write)
        await asyncio.sleep(0.1)  # the write's job is queued behind the busy worker
        task.cancel()
        await asyncio.sleep(0)  # the cancel reaches the queued job before the worker frees up
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await busy
        await asyncio.to_thread(time.sleep, 0)  # anything still queued has run
        with chacha_operation(independent=True):
            saved = db.get_persona_session("pg-live", user_id="1")["preferences"]
        assert saved.get("use_memory_context") is (False if shielded else None)
    finally:
        release.set()
        try:
            if db is not None:
                db.close_connection()
        finally:
            backend.get_pool().close_all()
