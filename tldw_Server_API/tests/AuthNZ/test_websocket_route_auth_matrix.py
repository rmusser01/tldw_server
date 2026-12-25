"""Every mounted WebSocket route rejects missing credentials and revoked JWTs (TASK-13950.7).

WebSocket routes authenticate inside their handlers, which the route-auth ratchet cannot
see, so it only lists them (kind 4 in Helper_Scripts/ci/route_auth_baseline.txt). This
matrix proves the behaviour on the full app, built with the ratchet's own route policy,
and checks its route list against the ratchet's ``WS`` baseline lines:

- Handshake routes must refuse before accept: a policy close (4401, 1008) or an HTTP 401
  denial.
- First-message-frame routes (audio streams, voice) resolve on the core
  resolve_ws_principal_first_frame: they accept only to read the auth frame, then must close
  with a policy code, without answering anything but an error, when the first frame is data
  (4400, refused unread) or carries a missing or revoked token (4401). A data frame sent
  before a valid auth frame is never processed. The audio streams verify a handshake
  credential before accept and read no frame; voice reads only its frame.
- The revoked token is tried in the Authorization header, in the ``token`` query
  parameter, and, for first-frame routes, in the auth frame.
- A valid AuthNZ access token must get past authentication on every route (the control
  column), so a refusal above means something.
- ACP, prompt-studio, watchlists and persona still take the query ``token``/``api_key`` that
  shipped clients send (ACP and prompt-studio also the ``x-api-key`` subprotocol), through a
  deprecated shim that hands them to the resolver's own verification. Their section below
  proves the shim admits, refuses and warns like the resolver, and that the retired
  channels are refused. Sandbox had no such client, so its query credentials are retired.
  Voice reads a deprecated ``?token=`` only when its auth frame carries none.

The revoked token is a real AuthNZ access token whose jti is on the token blacklist, the
check HTTP auth runs in verify_jwt_and_fetch_user. Known gaps are strict xfails naming
the slice that fixes them (none today), so the fix turns them red until the mark goes.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import sys
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FrameTimeout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock

import anyio
import pytest
from anyio.from_thread import start_blocking_portal
from fastapi import FastAPI, WebSocket
from fastapi.routing import APIWebSocketRoute
from fastapi.testclient import TestClient
from Helper_Scripts.ci.route_auth_ratchet import ROUTE_POLICY_ENV, read_baseline
from starlette.testclient import WebSocketDenialResponse
from starlette.websockets import WebSocketDisconnect

from tldw_Server_API.app.api.v1.endpoints import workflows as wf_mod
from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Agent_Client_Protocol.config import ACPRunnerConfig
from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import ACPRunnerClient
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes
from tldw_Server_API.tests.helpers.app_main_state import reload_app_main, restore_app_main, snapshot_app_main

pytestmark = pytest.mark.integration

HANDSHAKE, FIRST_FRAME = "handshake", "first_frame"

# Served path -> (URL to connect to, where the route reads credentials).
ROUTES: dict[str, tuple[str, str]] = {
    "/api/v1/acp/multiplex": ("/api/v1/acp/multiplex", HANDSHAKE),
    "/api/v1/acp/sessions/{session_id}/ssh": ("/api/v1/acp/sessions/s1/ssh", HANDSHAKE),
    "/api/v1/acp/sessions/{session_id}/stream": ("/api/v1/acp/sessions/s1/stream", HANDSHAKE),
    "/api/v1/audio/chat/stream": ("/api/v1/audio/chat/stream", FIRST_FRAME),
    "/api/v1/audio/realtime": ("/api/v1/audio/realtime", HANDSHAKE),
    "/api/v1/audio/stream/transcribe": ("/api/v1/audio/stream/transcribe", FIRST_FRAME),
    "/api/v1/audio/stream/tts": ("/api/v1/audio/stream/tts", FIRST_FRAME),
    "/api/v1/audio/stream/tts/realtime": ("/api/v1/audio/stream/tts/realtime", FIRST_FRAME),
    "/api/v1/mcp/ws": ("/api/v1/mcp/ws", HANDSHAKE),
    "/api/v1/meetings/sessions/{session_id}/stream": ("/api/v1/meetings/sessions/s1/stream", HANDSHAKE),
    "/api/v1/persona/stream": ("/api/v1/persona/stream", HANDSHAKE),
    "/api/v1/prompt-studio/ws": ("/api/v1/prompt-studio/ws", HANDSHAKE),
    "/api/v1/prompt-studio/ws/{project_id}": ("/api/v1/prompt-studio/ws/1", HANDSHAKE),
    "/api/v1/sandbox/runs/{run_id}/stream": ("/api/v1/sandbox/runs/r1/stream", HANDSHAKE),
    "/api/v1/voice/assistant": ("/api/v1/voice/assistant", FIRST_FRAME),
    "/api/v1/watchlists/runs/{run_id}/stream": ("/api/v1/watchlists/runs/1/stream", HANDSHAKE),
    "/api/v1/workflows/ws": ("/api/v1/workflows/ws?run_id=matrix-run", HANDSHAKE),
    "/api/v1/workspaces/{workspace_id}/terminals/{terminal_id}/stream": (
        "/api/v1/workspaces/ws1/terminals/t1/stream",
        HANDSHAKE,
    ),
    "/v1/realtime": ("/v1/realtime", HANDSHAKE),
}

# Outcomes: "close N" / "http N" is a refusal before accept; "closed N" is a close after it.
REFUSED = {"close 1008", "close 4401", "http 401"}
# A revoked token in an auth frame: refused before accept or closed right after it.
FRAME_REFUSED = REFUSED | {"closed 1008", "closed 4401"}
# A data frame before auth also counts as refused unread with voice's 4400 ("Expected AUTH message").
FIRST_FRAME_REFUSED = FRAME_REFUSED | {"closed 4400"}
AUTH_CODES = {1008, 4400, 4401, 4403}
# Before accept, only "this resource does not exist" shows a valid caller got past authentication.
RESOURCE_MISSING = {"close 4404", "http 404"}
DATA_FRAME = {"type": "config"}
SINGLE_USER_KEY = "ws-auth-matrix-single-user-key-0123456789"
FRAME_TIMEOUT_S = 10.0
# A refused auth frame is answered at once; a route still silent after this has taken the
# credential and is waiting for its config frame.
ADMITTED_AFTER_S = 1.0
MAX_FRAMES = 8
SANDBOX = "/api/v1/sandbox/runs/{run_id}/stream"
WATCHLISTS = "/api/v1/watchlists/runs/{run_id}/stream"
PERSONA = "/api/v1/persona/stream"
VOICE = "/api/v1/voice/assistant"
# Routes whose deprecated credential shim (websocket_principal.resolve_ws_principal_or_deprecated_query)
# reads the query, and for ACP and prompt-studio (agent_client_protocol._authenticate_ws) the
# x-api-key subprotocol too; and of those, the ones that accept once authenticated, with the
# API-key scope each needs. The watchlists URL names run 1, which the fixture seeds.
SHIM_ROUTES = {path for path in ROUTES if path.startswith(("/api/v1/acp/", "/api/v1/prompt-studio/", WATCHLISTS, PERSONA))}
SHIM_ACCEPTING = {"/api/v1/acp/multiplex": "write", "/api/v1/prompt-studio/ws": "read", WATCHLISTS: "read", PERSONA: "read"}
QUERY_CHANNELS = ("query token", "query api_key")
DEPRECATED_CHANNELS = (*QUERY_CHANNELS, "x-api-key subprotocol")
SHIM_CASES = [
    (route, channel)
    for route in SHIM_ACCEPTING
    for channel in (QUERY_CHANNELS if route in {WATCHLISTS, PERSONA} else DEPRECATED_CHANNELS)
]
DEPRECATION_MARK = "Deprecated WebSocket credential channel"

def _with_query(url: str, name: str, value: str) -> str:
    return f"{url}{'&' if '?' in url else '?'}{name}={value}"


async def _seed_user_and_tokens() -> tuple[int, str, str, str, str, int, str, str]:
    from tldw_Server_API.app.core.AuthNZ.api_key_manager import get_api_key_manager, reset_api_key_manager
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.token_blacklist import get_token_blacklist, reset_token_blacklist
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

    await reset_db_pool()
    await reset_token_blacklist()
    pool = await get_db_pool()
    assert pool.db_path, "the matrix needs the SQLite AuthNZ store"
    ensure_authnz_tables(Path(pool.db_path))
    user_id = await create_authnz_test_user(pool, username="ws-matrix", email="ws-matrix@example.com")
    jwt_service = get_jwt_service()
    valid = jwt_service.create_access_token(user_id=user_id, username="ws-matrix", role="user")
    revoked = jwt_service.create_access_token(user_id=user_id, username="ws-matrix", role="user")
    assert await get_token_blacklist().revoke_token(
        jti=jwt_service.decode_access_token(revoked)["jti"],
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        user_id=user_id,
        token_type="access",  # nosec B106 - token kind label, not a credential
        reason="ws-auth-matrix",
    )
    api_keys = await get_api_key_manager()
    api_key = (await api_keys.create_api_key(user_id=user_id, name="ws-matrix", scope="read"))["key"]
    write_key = (await api_keys.create_api_key(user_id=user_id, name="ws-matrix-write", scope="write"))["key"]
    audio_key = (
        await api_keys.create_api_key(user_id=user_id, name="ws-matrix-audio", metadata={"max_calls": 5})
    )["key"]
    # A second real user, for cross-user ownership checks.
    other_id = await create_authnz_test_user(pool, username="ws-matrix-other", email="ws-matrix-other@example.com")
    other_valid = jwt_service.create_access_token(user_id=other_id, username="ws-matrix-other", role="user")
    # The TestClient runs the app on its own loop, which opens its own pool.
    await reset_api_key_manager()
    await reset_token_blacklist()
    await reset_db_pool()
    return user_id, valid, revoked, api_key, write_key, other_id, other_valid, audio_key


def _seed_watchlists_runs(user_id: int) -> None:
    """Give the matrix user and the single user a completed run 1, so the watchlists URL in
    ROUTES names a run each owns."""
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

    for owner in {user_id, get_settings().SINGLE_USER_FIXED_ID}:
        db = WatchlistsDatabase.for_user(owner)
        job = db.create_job(
            name="ws-auth-matrix",
            description=None,
            scope_json="{}",
            schedule_expr=None,
            schedule_timezone=None,
            active=False,
            max_concurrency=None,
            per_host_delay_ms=None,
            retry_policy_json=None,
            output_prefs_json=None,
        )
        assert db.create_run(job_id=job.id, status="completed").id == 1


def _reset_auth_singletons() -> None:
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
    from tldw_Server_API.app.core.Utils.app_services import app_services

    reset_settings()
    app_services().jwt_service = None


@pytest.fixture(scope="module")
def full_app(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SimpleNamespace]:
    """The full app on a SQLite AuthNZ store, plus a user, a valid and a revoked token, and
    read-scope and write-scope API keys.

    The root conftest restores auth env vars and ``app.main`` after every test, so the
    import-time route switches apply only while the app is built here, and ``env``
    re-applies the auth settings for each test.
    """
    data_dir = tmp_path_factory.mktemp("ws_auth_matrix")
    environ = {
        "AUTH_MODE": "multi_user",
        "DATABASE_URL": f"sqlite:///{data_dir / 'users.db'}",
        "JWT_SECRET_KEY": "ws-auth-matrix-jwt-secret-0123456789abcdef",
        "SINGLE_USER_API_KEY": SINGLE_USER_KEY,
        "USER_DB_BASE_DIR": str(data_dir / "user_databases"),
    }
    original_main = snapshot_app_main()
    with pytest.MonkeyPatch.context() as patch:
        for key, value in {**environ, **ROUTE_POLICY_ENV}.items():  # the ratchet's own route policy
            patch.setenv(key, value)
        patch.setenv("MINIMAL_TEST_APP", "0")
        patch.setenv("MINIMAL_TEST_INCLUDE_AUDIO", "1")
        _reset_auth_singletons()
        user_id, valid, revoked, api_key, write_key, other_id, other_valid, audio_key = asyncio.run(_seed_user_and_tokens())
        config._route_toggle_policy.cache_clear()
        app = reload_app_main().app
        _seed_watchlists_runs(user_id)
    client = TestClient(app)
    workflows_db = WorkflowsDatabase(str(data_dir / "workflows.db"))
    try:
        yield SimpleNamespace(
            app=app,
            client=client,
            environ=environ,
            user_id=user_id,
            valid=valid,
            revoked=revoked,
            api_key=api_key,
            write_key=write_key,
            audio_key=audio_key,
            other_id=other_id,
            other_valid=other_valid,
            workflows_db=workflows_db,
        )
    finally:
        client.close()
        workflows_db.close()
        restore_app_main(original_main)
        config._route_toggle_policy.cache_clear()
        _reset_auth_singletons()


@pytest.fixture(scope="module")
def acp_runner(full_app: SimpleNamespace) -> Iterator[ACPRunnerClient]:
    """Own a real stub-agent transport independently of each WebSocket's event loop."""
    runner = ACPRunnerClient(
        ACPRunnerConfig(
            command=sys.executable,
            args=[str(Path(__file__).resolve().parents[3] / "Helper_Scripts" / "acp_stub_agent.py")],
        )
    )
    with start_blocking_portal() as portal:
        try:
            portal.call(runner.start)
            yield runner
        finally:
            portal.call(runner.shutdown)


@pytest.fixture()
def multiplex_runner(acp_runner: ACPRunnerClient, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Observe requests for the real fixture-owned runner without replacing its transport."""
    from tldw_Server_API.app.api.v1.endpoints import acp_multiplex

    async def _get_matrix_runner() -> ACPRunnerClient:
        if not acp_runner.is_running:
            raise RuntimeError("WebSocket auth matrix ACP runner stopped")
        return acp_runner

    loader = AsyncMock(wraps=_get_matrix_runner)
    monkeypatch.setattr(acp_multiplex, "get_runner_client", loader)
    return loader


@pytest.fixture()
def env(
    full_app: SimpleNamespace, multiplex_runner: AsyncMock, monkeypatch: pytest.MonkeyPatch,
) -> SimpleNamespace:
    for key, value in full_app.environ.items():
        monkeypatch.setenv(key, value)
    _reset_auth_singletons()
    # The AuthNZ conftest clears overrides before every test; keep workflows off the shared DB.
    full_app.app.dependency_overrides[wf_mod._get_db] = lambda: full_app.workflows_db
    return full_app


@pytest.mark.parametrize(
    "credential_attr,admitted,runner_calls", [("valid", True, 1), ("revoked", False, 0)]
)
def test_multiplex_checks_credentials_before_requesting_runner(
    env: SimpleNamespace,
    multiplex_runner: AsyncMock,
    credential_attr: str,
    admitted: bool,
    runner_calls: int,
) -> None:
    outcome = _outcome(
        env.client,
        "/api/v1/acp/multiplex",
        headers={"Authorization": f"Bearer {getattr(env, credential_attr)}"},
    )
    if admitted:
        assert outcome == "accepted"
    else:
        assert outcome in REFUSED
    assert multiplex_runner.await_count == runner_calls


def _receive(ws: object, timeout: float) -> dict[str, object] | None:
    """The next server message, or None if none arrives within ``timeout`` seconds.

    WebSocketTestSession.receive() blocks forever, and a route that accepts and then
    waits would hang the required gate instead of failing it.
    """
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        message: dict[str, object] = pool.submit(ws.receive).result(timeout=timeout)  # type: ignore[attr-defined]
        return message
    except FrameTimeout:
        return None
    finally:
        pool.shutdown(wait=False)


def _past_auth(outcome: str) -> bool:
    """True when ``outcome`` shows the credential was taken: anything but an auth refusal.

    After accept, any close other than an auth code counts (a route may close 1000, or 1011
    when its backend is unavailable); before accept, only a missing resource does.
    """
    if outcome in {"accepted", "silent"} or outcome.startswith("answered "):
        return True
    if outcome.startswith("closed "):
        return int(outcome.split()[1]) not in AUTH_CODES
    return outcome in RESOURCE_MISSING


def _is_teardown_noise(exc: Exception) -> bool:
    """The route reacting to the disconnect our teardown sends.

    Starlette refuses a send or receive on a closed socket with a RuntimeError ("Cannot
    call ..."; WebSocketDisconnected from 1.10), e.g. a handler that closes twice.
    """
    return isinstance(exc, WebSocketDisconnect) or (
        isinstance(exc, RuntimeError) and str(exc).startswith('Cannot call "')
    )


def _outcome(
    client: TestClient,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    subprotocols: list[str] | None = None,
    frame: Mapping[str, object] | None = None,
    then: Mapping[str, object] | None = None,
    timeout: float = FRAME_TIMEOUT_S,
) -> str:
    """Connect, send ``frame`` (and ``then`` right behind it) if accepted, and describe what the
    server did.

    Returns ``"close <code>"`` or ``"http <status>"`` when refused before accept,
    ``"accepted"`` when a handshake succeeds and no frame is sent, ``"closed <code>"`` for a
    close after accept, ``"answered <type>"`` for the first non-error reply to the frame,
    ``"silent"`` when nothing arrives in time, and ``"gone"`` when the route's side of the
    socket vanished without a close (its exception then surfaces from the teardown).
    """
    try:
        ws = client.websocket_connect(url, headers=dict(headers or {}), subprotocols=subprotocols).__enter__()
    except WebSocketDenialResponse as denial:
        return f"http {denial.status_code}"
    except WebSocketDisconnect as closed:
        return f"close {closed.code}"
    try:
        if frame is None:
            return "accepted"
        # A route that already closed still has its close queued for the reads below.
        with contextlib.suppress(WebSocketDisconnect, anyio.ClosedResourceError, anyio.BrokenResourceError):
            ws.send_json(frame)
            if then is not None:
                ws.send_json(then)
        for _ in range(MAX_FRAMES):
            try:
                message = _receive(ws, timeout)
            except (anyio.ClosedResourceError, anyio.BrokenResourceError, anyio.EndOfStream):
                return "gone"
            if message is None:
                return "silent"
            if message["type"] == "websocket.close":
                return f"closed {message.get('code')}"
            payload = json.loads(str(message.get("text") or "{}"))
            if payload.get("type") not in {"error", "auth_error"}:
                return f"answered {payload.get('type')}"
        return "silent"
    finally:
        # Leaving delivers a disconnect. A route's reaction to it is not part of the outcome
        # (CI saw audio/stream/tts close twice there); any other exception is a real crash.
        try:
            ws.__exit__(None, None, None)
        except Exception as exc:
            if not _is_teardown_noise(exc):
                raise


def _accepted_subprotocol(
    client: TestClient,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    subprotocols: list[str] | None = None,
) -> str | None:
    """Open a socket the route must accept, and return the subprotocol it echoed.

    A refusal raises, so the test fails. Leaving uses ``_outcome``'s teardown, so a route's
    reaction to our disconnect is not mistaken for a failure. The headers are copied, because
    TestClient writes the handshake headers into the dict it is given.
    """
    ws = client.websocket_connect(url, headers=dict(headers or {}), subprotocols=subprotocols).__enter__()
    try:
        accepted: str | None = ws.accepted_subprotocol
        return accepted
    finally:
        try:
            ws.__exit__(None, None, None)
        except Exception as exc:
            if not _is_teardown_noise(exc):
                raise


@contextlib.contextmanager
def _warnings() -> Iterator[list[str]]:
    """Collect the server's WARNING log messages while the block runs."""
    from loguru import logger

    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
    try:
        yield messages
    finally:
        logger.remove(sink)


def _deprecations(messages: list[str]) -> list[str]:
    return [message for message in messages if DEPRECATION_MARK in message]


def _scratch_app() -> FastAPI:
    """Routes shaped like the matrix's routes' reactions to a valid auth frame."""
    app = FastAPI()

    @app.websocket("/waits")
    async def waits(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.receive_json()
        await websocket.receive_json()  # never arrives

    @app.websocket("/backend-missing")
    async def backend_missing(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.receive_json()
        await websocket.close(code=1011)

    @app.websocket("/closes-twice")
    async def closes_twice(websocket: WebSocket) -> None:
        # audio/stream/tts on CI: our teardown disconnect lands in its prompt wait, and its
        # error path closes the socket twice, which Starlette refuses.
        await websocket.accept()
        await websocket.receive_json()
        try:
            await websocket.receive_json()
        except WebSocketDisconnect:
            await websocket.close(code=1008)
            await websocket.close(code=4400)

    @app.websocket("/refuses")
    async def refuses(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.receive_json()
        await websocket.close(code=4401)

    @app.websocket("/refuses-before-accept")
    async def refuses_before_accept(websocket: WebSocket) -> None:
        await websocket.close(code=1000)

    return app


@pytest.mark.parametrize(
    ("path", "expected", "past_auth"),
    [
        ("/waits", "silent", True),
        ("/backend-missing", "closed 1011", True),
        ("/closes-twice", "silent", True),
        ("/refuses", "closed 4401", False),
        ("/refuses-before-accept", "close 1000", False),
    ],
)
def test_outcome_classifies_without_hanging_or_raising(
    path: str, expected: str, past_auth: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Self-test of the helper: bounded waits, close classification, and teardown races.

    The TestClient's teardown is slowed so a route always handles our disconnect before it
    is cancelled, which is how CI ran into audio/stream/tts closing twice.
    """
    from starlette.testclient import WebSocketTestSession

    close = WebSocketTestSession.close

    def slow_close(self: WebSocketTestSession, code: int = 1000, reason: str | None = None) -> None:
        close(self, code, reason)
        time.sleep(0.2)

    monkeypatch.setattr(WebSocketTestSession, "close", slow_close)
    with TestClient(_scratch_app()) as client:
        outcome = _outcome(client, path, frame={"type": "auth", "token": "t"}, timeout=0.2)
    assert outcome == expected
    assert _past_auth(outcome) is past_auth


def test_matrix_covers_every_mounted_websocket_route(env: SimpleNamespace) -> None:
    served = {
        route.path for route in iter_served_routes(env.app.routes) if isinstance(route.route, APIWebSocketRoute)
    }
    assert served == set(ROUTES), "Add the new WebSocket route to ROUTES (and its auth to resolve_ws_principal)"


def test_matrix_matches_the_route_auth_ratchet_baseline() -> None:
    """The ratchet lists every WebSocket route as a reviewed entry; each must be proven here."""
    baselined = {entry.removeprefix("WS ") for entry in read_baseline() if entry.startswith("WS ")}
    assert baselined == set(ROUTES)


@pytest.mark.parametrize("route", ROUTES)
def test_rejects_missing_credentials(env: SimpleNamespace, route: str) -> None:
    url, style = ROUTES[route]
    if style == HANDSHAKE:
        assert _outcome(env.client, url) in REFUSED
    else:
        assert _outcome(env.client, url, frame=DATA_FRAME) in FIRST_FRAME_REFUSED


@pytest.mark.parametrize("route", ROUTES)
def test_rejects_missing_credentials_in_single_user_mode(
    env: SimpleNamespace, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings

    monkeypatch.setenv("AUTH_MODE", "single_user")
    reset_settings()
    assert get_settings().AUTH_MODE == "single_user"
    url, style = ROUTES[route]
    if style == HANDSHAKE:
        assert _outcome(env.client, url) in REFUSED
    else:
        assert _outcome(env.client, url, frame=DATA_FRAME) in FIRST_FRAME_REFUSED


@pytest.mark.parametrize("route", ROUTES)
def test_rejects_a_revoked_jwt(env: SimpleNamespace, route: str) -> None:
    url, style = ROUTES[route]
    revoked_header = {"Authorization": f"Bearer {env.revoked}"}
    if style == HANDSHAKE:
        assert _outcome(env.client, url, headers=revoked_header) in REFUSED
    else:
        assert _outcome(env.client, url, frame={"type": "auth", "token": env.revoked}) in FRAME_REFUSED
        assert _outcome(env.client, url, headers=revoked_header, frame=DATA_FRAME) in FIRST_FRAME_REFUSED


@pytest.mark.parametrize("route", ROUTES)
def test_rejects_a_revoked_jwt_in_the_query(env: SimpleNamespace, route: str) -> None:
    url, style = ROUTES[route]
    url = _with_query(url, "token", env.revoked)
    with _warnings() as warned:
        if style == HANDSHAKE:
            assert _outcome(env.client, url) in REFUSED
        else:
            # An auth frame without a token makes a route fall back to the query token.
            assert _outcome(env.client, url, frame={"type": "auth"}) in FIRST_FRAME_REFUSED
    if route in SHIM_ROUTES | {VOICE}:
        # Refused because the shim verified the token, not because it ignored it.
        assert [message for message in _deprecations(warned) if "query token" in message], warned
        assert not [message for message in warned if env.revoked in message]


@pytest.mark.parametrize("route", ROUTES)
def test_lets_a_valid_authnz_access_token_through(env: SimpleNamespace, route: str) -> None:
    """Control column: without it, a route that refuses everyone passes the matrix."""
    url, style = ROUTES[route]
    if style == HANDSHAKE:
        outcome = _outcome(env.client, url, headers={"Authorization": f"Bearer {env.valid}"})
    else:
        outcome = _outcome(env.client, url, frame={"type": "auth", "token": env.valid}, timeout=ADMITTED_AFTER_S)
    if route == "/api/v1/workspaces/{workspace_id}/terminals/{terminal_id}/stream":
        # Host PTY terminals are opt-in + admin-only: valid regular user clears auth (not 4401)
        # and is explicitly refused by the server opt-in / admin authorization gate (4403).
        assert outcome == "close 4403", outcome
        return
    assert _past_auth(outcome), outcome


def test_workflows_ws_accepts_an_authnz_access_token_and_rejects_it_revoked(env: SimpleNamespace) -> None:
    """AC#5: the workflows WebSocket verified tokens with the MCP JWT manager, so it
    rejected every AuthNZ access token and never consulted the blacklist."""
    env.workflows_db.create_run(
        run_id="matrix-run",
        tenant_id="default",
        user_id=str(env.user_id),
        inputs={},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={"name": "ws-auth-matrix", "version": 1, "steps": []},
    )
    url = ROUTES["/api/v1/workflows/ws"][0]

    with env.client.websocket_connect(url, headers={"Authorization": f"Bearer {env.valid}"}) as ws:
        assert ws.receive_json()["run"]["run_id"] == "matrix-run"
    with env.client.websocket_connect(url, subprotocols=["bearer", env.valid]) as ws:
        assert ws.accepted_subprotocol == "bearer"  # browsers fail a handshake that echoes nothing
        assert ws.receive_json()["type"] == "snapshot"
    with env.client.websocket_connect(url, headers={"X-API-KEY": env.api_key}) as ws:  # multi-user key
        assert ws.receive_json()["type"] == "snapshot"
    assert _outcome(env.client, url, headers={"Authorization": f"Bearer {env.revoked}"}) == "close 4401"


def test_bearer_subprotocol_rides_with_the_handshake_api_key_as_http_headers_do(env: SimpleNamespace) -> None:
    """The bearer subprotocol stands in for ``Authorization``, so beside an ``X-API-KEY`` it resolves as
    the two HTTP headers do: the JWT first, the key when the JWT is refused with 401. (A first-frame
    token stands alone; see test_voice_frame_token_is_not_rescued_by_a_handshake_api_key.)"""
    env.workflows_db.create_run(
        run_id="matrix-run-subprotocol-key",
        tenant_id="default",
        user_id=str(env.user_id),
        inputs={},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={"name": "ws-auth-matrix", "version": 1, "steps": []},
    )
    url = "/api/v1/workflows/ws?run_id=matrix-run-subprotocol-key"
    revoked = ["bearer", env.revoked]

    assert _outcome(env.client, url, subprotocols=revoked) == "close 4401"
    assert _accepted_subprotocol(env.client, url, headers={"X-API-KEY": env.api_key}, subprotocols=revoked) == "bearer"


def _deprecated_request(env: SimpleNamespace, route: str, channel: str, *, valid: bool) -> tuple[str, dict[str, object]]:
    """The credential, and the websocket_connect arguments that send it on ``channel``."""
    url = ROUTES[route][0]
    if channel == "query token":
        token = env.valid if valid else env.revoked
        return token, {"url": _with_query(url, "token", token)}
    key = (env.write_key if SHIM_ACCEPTING[route] == "write" else env.api_key) if valid else "tldw_ws-matrix-unknown-key"
    if channel == "query api_key":
        return key, {"url": _with_query(url, "api_key", key)}
    return key, {"url": url, "subprotocols": ["x-api-key", key]}


@pytest.mark.parametrize(("route", "channel"), SHIM_CASES)
def test_deprecated_channel_admits_a_valid_credential_with_one_warning(
    env: SimpleNamespace, route: str, channel: str
) -> None:
    """Shipped clients (useACPSession, ACPWebSocketClient, prompt-studio-stream, the ACP SSH
    panel, watchlists-stream) still send these; the shim keeps them working until the clients move."""
    credential, request = _deprecated_request(env, route, channel, valid=True)
    with _warnings() as warned:
        echoed = _accepted_subprotocol(env.client, **request)  # type: ignore[arg-type]
    # Browsers fail a handshake that echoes nothing; never echo the key itself.
    assert echoed == ("x-api-key" if channel == "x-api-key subprotocol" else None)
    deprecations = _deprecations(warned)
    assert len(deprecations) == 1 and channel in deprecations[0], warned
    assert not [message for message in warned if credential in message]


@pytest.mark.parametrize(("route", "channel"), SHIM_CASES)
def test_deprecated_channel_refuses_a_revoked_or_unknown_credential(
    env: SimpleNamespace, route: str, channel: str
) -> None:
    credential, request = _deprecated_request(env, route, channel, valid=False)
    with _warnings() as warned:
        assert _outcome(env.client, **request) == "close 4401"  # type: ignore[arg-type]
    assert [message for message in _deprecations(warned) if channel in message], warned
    assert not [message for message in warned if credential in message]


@pytest.mark.parametrize("route", SHIM_ACCEPTING)
def test_retired_channels_are_refused(env: SimpleNamespace, route: str) -> None:
    """``Authorization: X-API-KEY <key>`` and the ``api-key, <key>`` subprotocol had no client."""
    url = ROUTES[route][0]
    key = env.write_key if SHIM_ACCEPTING[route] == "write" else env.api_key
    assert _outcome(env.client, url, headers={"Authorization": f"X-API-KEY {key}"}) == "close 4401"
    assert _outcome(env.client, url, subprotocols=["api-key", key]) == "close 4401"


@pytest.mark.parametrize("route", SHIM_ACCEPTING)
def test_header_credentials_need_no_shim(env: SimpleNamespace, route: str) -> None:
    """The resolver's own channels: no deprecation warning, and the bearer marker is echoed. A header
    credential wins over the query (watchlists used to verify ``?token=`` first), so a revoked
    query token beside a valid header is never read."""
    key = env.write_key if SHIM_ACCEPTING[route] == "write" else env.api_key
    url = ROUTES[route][0]
    with _warnings() as warned:
        assert _accepted_subprotocol(env.client, url, subprotocols=["bearer", env.valid]) == "bearer"
        assert _accepted_subprotocol(env.client, url, subprotocols=["bearer", key]) == "bearer"  # key as bearer
        assert _accepted_subprotocol(env.client, url, headers={"X-API-KEY": key}) is None
        revoked_query = _with_query(url, "token", env.revoked)
        assert _accepted_subprotocol(env.client, revoked_query, headers={"Authorization": f"Bearer {env.valid}"}) is None
    assert _deprecations(warned) == []


def _single_user(monkeypatch: pytest.MonkeyPatch, **environ: str) -> None:
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    monkeypatch.setenv("AUTH_MODE", "single_user")
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    reset_settings()


@pytest.mark.parametrize("route", SHIM_ACCEPTING)
def test_deprecated_query_admits_the_single_user_key(
    env: SimpleNamespace, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The single-user WebUI outside cookie quickstart, and the extension, send ``?api_key=``."""
    _single_user(monkeypatch)
    url = ROUTES[route][0]
    with _warnings() as warned:
        assert _accepted_subprotocol(env.client, _with_query(url, "api_key", SINGLE_USER_KEY)) is None
        assert _outcome(env.client, _with_query(url, "api_key", f"{SINGLE_USER_KEY}-wrong")) == "close 4401"
    deprecations = _deprecations(warned)
    assert len(deprecations) == 2 and all("query api_key" in message for message in deprecations), warned
    assert not [message for message in warned if SINGLE_USER_KEY in message]


@pytest.mark.parametrize("route", SHIM_ACCEPTING)
def test_deprecated_query_keeps_the_single_user_ip_allowlist(
    env: SimpleNamespace, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The verifier sees the socket's peer (request.client), so the allowlist still binds."""
    _single_user(monkeypatch, SINGLE_USER_ALLOWED_IPS="10.1.2.3")
    url = _with_query(ROUTES[route][0], "api_key", SINGLE_USER_KEY)
    outside, inside = TestClient(env.app, client=("10.9.9.9", 50000)), TestClient(env.app, client=("10.1.2.3", 50000))
    try:
        assert _outcome(outside, url) in {"close 4401", "close 4403"}
        assert _outcome(inside, url) == "accepted"
    finally:
        outside.close()
        inside.close()


BASIC_PROXY_AUTH = {"Authorization": "Basic cHJveHktdXNlcjpwcm94eS1wYXNz"}


@pytest.mark.parametrize("route", SHIM_ACCEPTING)
def test_a_proxy_basic_authorization_is_not_a_credential(
    env: SimpleNamespace, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Basic-auth reverse proxy makes the browser attach its ``Authorization`` to the upgrade.
    It neither blocks the deprecated query nor shadows the bearer subprotocol, and alone it
    authenticates no one."""
    url = ROUTES[route][0]
    assert _outcome(env.client, url, headers=BASIC_PROXY_AUTH) == "close 4401"
    echoed = _accepted_subprotocol(env.client, url, headers=BASIC_PROXY_AUTH, subprotocols=["bearer", env.valid])
    assert echoed == "bearer"
    _single_user(monkeypatch)
    with _warnings() as warned:
        query_key = _with_query(url, "api_key", SINGLE_USER_KEY)
        assert _accepted_subprotocol(env.client, query_key, headers=BASIC_PROXY_AUTH) is None
    assert [message for message in _deprecations(warned) if "query api_key" in message], warned


@pytest.mark.parametrize("route", SHIM_ACCEPTING)
def test_deprecated_query_pair_resolves_like_both_http_headers(env: SimpleNamespace, route: str) -> None:
    """``?token=&api_key=`` goes to the verifier as both headers, as HTTP resolves them: the JWT
    first, and the API key only when the JWT is refused with 401."""
    url = ROUTES[route][0]
    key = env.write_key if SHIM_ACCEPTING[route] == "write" else env.api_key
    assert _outcome(env.client, f"{url}?token={env.valid}&api_key=tldw_ws-matrix-unknown-key") == "accepted"
    assert _outcome(env.client, f"{url}?token={env.revoked}&api_key={key}") == "accepted"
    assert _outcome(env.client, f"{url}?token={env.revoked}&api_key=tldw_ws-matrix-unknown-key") == "close 4401"


def test_sandbox_retired_its_query_credentials(env: SimpleNamespace) -> None:
    """``?auth_token=`` and, with signed URLs off, ``?token=`` had no client, so they are gone
    rather than deprecated (TASK-13950.7). A signed URL's ``token`` is its HMAC, not a credential."""
    url = ROUTES[SANDBOX][0]
    with _warnings() as warned:
        assert _outcome(env.client, _with_query(url, "auth_token", env.valid)) == "close 4401"
        assert _outcome(env.client, _with_query(url, "token", env.valid)) == "close 4401"
    assert _deprecations(warned) == []


@pytest.mark.parametrize("route", [SANDBOX, WATCHLISTS, PERSONA])
def test_browser_bearer_subprotocol_and_single_user_key(
    env: SimpleNamespace, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Browsers cannot set WebSocket headers. Before the core resolver sandbox and watchlists ignored
    the bearer subprotocol, so a browser could only reach them through a query credential; the
    single-user key in ``X-API-KEY`` already worked there and still does. Persona read the
    subprotocol but refused the single-user key on every channel: it checked the key with the
    multi-user API-key manager."""
    url = ROUTES[route][0]
    assert _accepted_subprotocol(env.client, url, subprotocols=["bearer", env.valid]) == "bearer"
    _single_user(monkeypatch)
    assert _accepted_subprotocol(env.client, url, headers={"X-API-KEY": SINGLE_USER_KEY}) is None
    assert _accepted_subprotocol(env.client, url, subprotocols=["bearer", SINGLE_USER_KEY]) == "bearer"
    assert _accepted_subprotocol(env.client, url, headers={"Authorization": f"Bearer {SINGLE_USER_KEY}"}) is None


def test_persona_refuses_an_mcp_issued_token(env: SimpleNamespace) -> None:
    """Persona fell back to the MCP JWT manager when AuthNZ refused a token, a second token family
    with no AuthNZ revocation check (as workflows did). No client sent one, so it is gone."""
    from tldw_Server_API.app.core.MCP_unified.auth.jwt_manager import get_jwt_manager

    mcp_token = get_jwt_manager().create_access_token(subject=str(env.user_id))
    assert get_jwt_manager().verify_token(mcp_token).sub == str(env.user_id)  # a token MCP itself accepts
    url = ROUTES[PERSONA][0]
    assert _outcome(env.client, url, headers={"Authorization": f"Bearer {mcp_token}"}) == "close 4401"
    assert _outcome(env.client, url, subprotocols=["bearer", mcp_token]) == "close 4401"


FIRST_FRAME_ROUTES = [route for route, (_url, style) in ROUTES.items() if style == FIRST_FRAME]


AUDIO_STREAMS = [route for route in FIRST_FRAME_ROUTES if route.startswith("/api/v1/audio/")]


@pytest.fixture()
def audio_admissions(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Acknowledge admission at the work boundary without invoking a provider."""
    from tldw_Server_API.app.api.v1.endpoints.audio import audio_streaming

    users: list[int] = []

    async def admit(websocket: WebSocket, **_kwargs: object) -> bool:
        users.append(websocket.state.auth_principal.user_id)
        await websocket.send_json({"type": "admitted"})
        await websocket.close()
        return False

    monkeypatch.setattr(audio_streaming, "_guard_audio_ws_work_start", admit)
    return users


@pytest.mark.parametrize("route", AUDIO_STREAMS)
def test_audio_stream_requires_a_live_account_before_charging(
    env: SimpleNamespace, route: str, audio_admissions: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A valid signature alone cannot authorize work or consume a scoped call."""
    from tldw_Server_API.app.core.AuthNZ import quotas
    from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo

    quota = AsyncMock(return_value=(True, 1))
    monkeypatch.setattr(quotas, "increment_and_check_jwt_quota", quota)
    issue = get_jwt_service().create_access_token
    scoped = issue(env.user_id, "ws-matrix", "user", additional_claims={"max_calls": 5})
    expired = issue(env.user_id, "ws-matrix", "user", expires_delta=timedelta(minutes=-5))
    for token in (env.revoked, expired):
        assert _outcome(env.client, route, headers={"Authorization": f"Bearer {token}"}) == "close 4401"

    row = {"id": env.user_id, "username": "ws-matrix", "is_active": False}
    monkeypatch.setattr(AuthnzUsersRepo, "get_user_by_id", AsyncMock(return_value=row))
    assert _outcome(env.client, route, headers={"Authorization": f"Bearer {scoped}"}) == "close 4401"
    assert audio_admissions == []
    quota.assert_not_awaited()

    row["is_active"] = True
    assert _outcome(env.client, route, headers={"Authorization": f"Bearer {scoped}"}, frame=DATA_FRAME) == (
        "answered admitted"
    )
    assert audio_admissions == [env.user_id]
    quota.assert_awaited_once()


@pytest.mark.parametrize("route", AUDIO_STREAMS)
def test_audio_stream_query_dispatch_and_precedence(
    env: SimpleNamespace, route: str, audio_admissions: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the winning credential can be charged, regardless of the channel."""
    from tldw_Server_API.app.core.AuthNZ import quotas
    from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service

    monkeypatch.setenv("AUDIO_WS_ALLOW_QUERY_TOKEN_AUTH", "1")
    jwt_quota = AsyncMock(return_value=(True, 1))
    key_quota = AsyncMock(return_value=(True, 1))
    monkeypatch.setattr(quotas, "increment_and_check_jwt_quota", jwt_quota)
    monkeypatch.setattr(quotas, "increment_and_check_api_key_quota", key_quota)
    jwt = get_jwt_service().create_access_token(
        env.user_id, "ws-matrix", "user", additional_claims={"max_calls": 5}
    )
    key = env.audio_key
    with _warnings() as warned:
        for value, headers, expected in (
            (jwt, {}, jwt_quota),
            (key, {}, key_quota),
            (jwt, {"X-API-KEY": key}, key_quota),
            (key, {"Authorization": f"Bearer {jwt}"}, jwt_quota),
        ):
            jwt_quota.reset_mock()
            key_quota.reset_mock()
            url = _with_query(route, "token", value)
            assert _outcome(env.client, url, headers=headers, frame=DATA_FRAME) == "answered admitted"
            expected.assert_awaited_once()
            assert jwt_quota.await_count + key_quota.await_count == 1
        assert len(_deprecations(warned)) == 2
        assert all(jwt not in message and key not in message for message in warned)

    for credential, expected in ((jwt, jwt_quota), (key, key_quota)):
        jwt_quota.reset_mock()
        key_quota.reset_mock()
        frame = {"type": "auth", "token": credential}
        assert _outcome(env.client, route, frame=frame) == "answered admitted"
        expected.assert_awaited_once()
        assert jwt_quota.await_count + key_quota.await_count == 1

    jwt_quota.reset_mock()
    key_quota.reset_mock()
    valid_query = _with_query(route, "token", key)
    assert _outcome(env.client, valid_query, headers={"Authorization": f"Bearer {env.revoked}"}) == "close 4401"
    for invalid in (env.revoked, "invalid-audio-key"):
        assert _outcome(env.client, _with_query(route, "token", invalid)) == "close 4401"
    jwt_quota.assert_not_awaited()
    key_quota.assert_not_awaited()
    assert audio_admissions == [env.user_id] * 6


@pytest.mark.parametrize(
    "client_ip,entries,allowed",
    [
        ("2001:db8::1", "2001:0db8:0000:0000:0000:0000:0000:0001", True),
        ("2001:0db8:0000:0000:0000:0000:0000:0001", "2001:db8::1", True),
        ("192.0.2.1", "192.0.2.1", True),
        ("192.0.2.1", "192.0.2.0/24", True),
        ("192.0.2.1", "198.51.100.0/24", False),
        ("192.0.2.1", "invalid", False),
        ("192.0.2.1", "", True),
    ],
)
def test_audio_stream_single_user_header_and_frame_match_http_allowlist(
    env: SimpleNamespace,
    audio_admissions: list[int],
    monkeypatch: pytest.MonkeyPatch,
    client_ip: str,
    entries: str,
    allowed: bool,
) -> None:
    """Canonical IP and CIDR matching applies both before and after WebSocket accept."""
    from tldw_Server_API.app.core.AuthNZ.ip_allowlist import is_single_user_ip_allowed

    _single_user(monkeypatch, SINGLE_USER_ALLOWED_IPS=entries)
    assert is_single_user_ip_allowed(client_ip) is allowed
    client = TestClient(env.app, client=(client_ip, 50000))
    route = "/api/v1/audio/stream/tts"
    try:
        header = _outcome(client, route, headers={"X-API-KEY": SINGLE_USER_KEY}, frame=DATA_FRAME)
        frame = _outcome(client, route, frame={"type": "auth", "token": SINGLE_USER_KEY})
    finally:
        client.close()
    assert header == ("answered admitted" if allowed else "close 4401")
    assert frame == ("answered admitted" if allowed else "closed 4401")
    assert len(audio_admissions) == (2 if allowed else 0)


@pytest.mark.parametrize("route", FIRST_FRAME_ROUTES)
def test_first_frame_routes_refuse_with_their_policy_codes(env: SimpleNamespace, route: str) -> None:
    """Exact codes for the four kinds of refusal (the shared refusal sets above accept any)."""
    url = ROUTES[route][0]
    revoked_header = {"Authorization": f"Bearer {env.revoked}"}

    assert _outcome(env.client, url, frame=DATA_FRAME) == "closed 4400"  # not an auth frame, read no further
    assert _outcome(env.client, url, frame={"type": "auth"}) == "closed 4401"  # no credential
    assert _outcome(env.client, url, frame={"type": "auth", "token": env.revoked}) == "closed 4401"
    # The audio streams verify a handshake credential before accept; voice reads only its frame.
    expected = "closed 4400" if route == VOICE else "close 4401"
    assert _outcome(env.client, url, headers=revoked_header, frame=DATA_FRAME) == expected


def _first_work_control(client: TestClient, url: str, frame: Mapping[str, object]) -> str:
    """Keep the auth-frame socket open for its explicit first-work acknowledgement."""
    return _outcome(client, url, frame=frame, timeout=FRAME_TIMEOUT_S)


@pytest.fixture()
def first_work_started(route: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Observe the first real work gate and acknowledge allowed audio work."""
    from tldw_Server_API.app.api.v1.endpoints import voice_assistant
    from tldw_Server_API.app.api.v1.endpoints.audio import audio_streaming

    started: list[str] = []
    if route == VOICE:  # the first thing voice does for a known caller
        sessions = voice_assistant.get_voice_session_manager

        def first_work() -> object:
            started.append(route)
            return sessions()

        monkeypatch.setattr("tldw_Server_API.app.core.VoiceAssistant.get_voice_session_manager", first_work)
    else:  # the first thing an audio stream does for a known caller
        guard = audio_streaming._guard_audio_ws_work_start

        async def first_work_async(websocket: WebSocket, **kwargs: object) -> bool:
            started.append(route)
            allowed = await guard(websocket, **kwargs)  # type: ignore[arg-type]  # Forward keyword arguments unchanged to the actual work-start guard.
            if allowed:
                # Acknowledge the real work boundary before the control disconnects.
                await websocket.send_json({"type": "matrix_work_started"})
            return allowed

        monkeypatch.setattr(audio_streaming, "_guard_audio_ws_work_start", first_work_async)
    return started


@pytest.mark.parametrize("route", FIRST_FRAME_ROUTES)
def test_a_data_frame_before_the_auth_frame_is_never_processed(
    env: SimpleNamespace, route: str, first_work_started: list[str]
) -> None:
    """A valid auth frame right behind a data frame does not rescue it: the route closes 4400 at the
    data frame and its work never starts. The control shows the spy sees a caller who gets through."""
    url, valid = ROUTES[route][0], {"type": "auth", "token": env.valid}

    assert _outcome(env.client, url, frame=DATA_FRAME, then=valid) == "closed 4400"
    assert first_work_started == []
    outcome = _first_work_control(env.client, url, valid)
    assert _past_auth(outcome)
    assert outcome == ("answered auth_ok" if route == VOICE else "answered matrix_work_started")
    assert first_work_started == [route]


@pytest.mark.parametrize(
    "route",
    [
        pytest.param("/api/v1/audio/chat/stream", id="delayed-real-auth-chat"),
        pytest.param("/api/v1/audio/stream/tts", id="delayed-real-auth-tts"),
    ],
)
def test_first_work_control_waits_for_delayed_real_auth(
    env: SimpleNamespace,
    route: str,
    monkeypatch: pytest.MonkeyPatch,
    first_work_started: list[str],
) -> None:
    """A positive control must not disconnect while real frame authentication is pending."""
    from tldw_Server_API.app.core.AuthNZ import websocket_principal

    verify = websocket_principal.verify_ws_credential
    auth_waiting, release_auth = Event(), asyncio.Event()

    async def delayed_verify(*args: object, **kwargs: object) -> websocket_principal.AuthPrincipal:
        auth_waiting.set()
        await release_auth.wait()
        return await verify(*args, **kwargs)  # type: ignore[arg-type]  # The delay wrapper passes the original verifier arguments through unchanged.

    receive = _receive

    def receive_after_auth_waits(ws: object, timeout: float) -> dict[str, object] | None:
        assert auth_waiting.wait(FRAME_TIMEOUT_S)
        # Silence while the real verifier is pending is not evidence of admission.
        if timeout == ADMITTED_AFTER_S:
            return None
        ws.portal.call(release_auth.set)  # type: ignore[attr-defined]  # The test client supplies the portal for waking the async verifier.
        return receive(ws, timeout)

    monkeypatch.setattr(websocket_principal, "verify_ws_credential", delayed_verify)
    monkeypatch.setitem(globals(), "_receive", receive_after_auth_waits)
    outcome = _first_work_control(env.client, ROUTES[route][0], {"type": "auth", "token": env.valid})
    assert _past_auth(outcome)
    assert outcome == "answered matrix_work_started"
    assert first_work_started == [route]


@pytest.mark.parametrize("opt_in", [False, True], ids=["query-auth-off", "AUDIO_WS_ALLOW_QUERY_TOKEN_AUTH"])
@pytest.mark.parametrize("route", FIRST_FRAME_ROUTES)
def test_first_frame_routes_never_read_a_query_api_key(
    env: SimpleNamespace, route: str, opt_in: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Voice read only ``?token=`` before TASK-13950.7, and the audio streams only ``?token=``, behind
    their opt-in. The shared query shim also reads ``?api_key=``; these routes must not gain it, alone
    or as HTTP's fall-back beside a refused ``?token=``."""
    if opt_in:
        monkeypatch.setenv("AUDIO_WS_ALLOW_QUERY_TOKEN_AUTH", "1")
    else:
        monkeypatch.delenv("AUDIO_WS_ALLOW_QUERY_TOKEN_AUTH", raising=False)
    url = _with_query(ROUTES[route][0], "api_key", env.api_key)
    beside_revoked = _with_query(url, "token", env.revoked)
    # Behind the opt-in the audio streams verify ?token= before accept; voice reads it after its frame.
    revoked_query = "close 4401" if opt_in and route != VOICE else "closed 4401"

    with _warnings() as warned:
        assert _outcome(env.client, url, frame={"type": "auth"}) == "closed 4401"
        assert _outcome(env.client, beside_revoked, frame={"type": "auth"}) == revoked_query

    assert not [message for message in _deprecations(warned) if "api_key" in message], warned


@pytest.mark.parametrize("route", ["/api/v1/audio/realtime", "/v1/realtime"])
def test_realtime_speech_echoes_the_bearer_subprotocol(env: SimpleNamespace, route: str) -> None:
    """Realtime verifies a ``bearer, <token>`` subprotocol credential, so it must echo the marker: a browser
    fails a handshake that echoes nothing (and after a scoped credential's quota was charged)."""
    assert _accepted_subprotocol(env.client, ROUTES[route][0], subprotocols=["bearer", env.valid]) == "bearer"
    assert _outcome(env.client, ROUTES[route][0], subprotocols=["bearer", env.revoked]) == "close 4401"


def _voice_auth(client: TestClient, url: str = ROUTES[VOICE][0], **frame: object) -> str:
    """Voice acknowledges auth after session/DB setup; silence is not its success signal."""
    return _outcome(client, url, frame={"type": "auth", **frame}, timeout=FRAME_TIMEOUT_S)


@pytest.mark.parametrize(
    ("path", "expected"),
    [("/auth-ok", "answered auth_ok"), ("/refuses", "closed 4401"), ("/waits", "silent")],
)
def test_voice_auth_waits_for_a_bounded_frame_reply(path: str, expected: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit voice reply uses the frame budget, not the silent-admission probe."""
    app = _scratch_app()

    @app.websocket("/auth-ok")
    async def acknowledge(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.receive_json()
        await websocket.send_json({"type": "auth_ok"})

    monkeypatch.setitem(globals(), "FRAME_TIMEOUT_S", 0.2)
    monkeypatch.setitem(globals(), "ADMITTED_AFTER_S", 0.01)
    receive = _receive
    reply_budgets: list[float] = []

    def observed_receive(ws: object, timeout: float) -> dict[str, object] | None:
        reply_budgets.append(timeout)
        return receive(ws, timeout)

    monkeypatch.setitem(globals(), "_receive", observed_receive)
    with TestClient(app) as client:
        outcome = _voice_auth(client, path)

    assert outcome == expected
    assert reply_budgets == [FRAME_TIMEOUT_S]


def test_voice_reads_a_deprecated_query_token_only_without_a_frame_token(env: SimpleNamespace) -> None:
    """The voice SDKs send the token in the auth frame and in ``?token=``; the frame wins, and the
    query is read, with a warning, only when the frame carries no token."""
    url = ROUTES[VOICE][0]
    with _warnings() as warned:
        assert _voice_auth(env.client, _with_query(url, "token", env.valid)) == "answered auth_ok"
    deprecations = _deprecations(warned)
    assert len(deprecations) == 1 and "query token" in deprecations[0], warned
    assert not [message for message in warned if env.valid in message]
    with _warnings() as warned:
        assert _voice_auth(env.client, _with_query(url, "token", env.revoked), token=env.valid) == "answered auth_ok"
        assert _voice_auth(env.client, _with_query(url, "token", env.valid), token=env.revoked) == "closed 4401"
    assert _deprecations(warned) == []


def test_voice_frame_token_is_not_rescued_by_a_handshake_api_key(env: SimpleNamespace) -> None:
    """The auth frame's token decides alone: a valid ``X-API-KEY`` on the upgrade must not turn a
    revoked frame JWT into ``auth_ok`` through HTTP's key fallback."""
    url = ROUTES[VOICE][0]
    assert _outcome(env.client, url, headers={"X-API-KEY": env.api_key}, frame={"type": "auth", "token": env.revoked}) == (
        "closed 4401"
    )
    assert _outcome(env.client, url, headers={"X-API-KEY": env.api_key}, frame={"type": "auth", "token": env.valid}) == (
        "answered auth_ok"
    )


def test_voice_auth_frame_takes_the_single_user_key_and_keeps_its_ip_allowlist(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _single_user(monkeypatch, SINGLE_USER_ALLOWED_IPS="10.1.2.3")
    outside, inside = TestClient(env.app, client=("10.9.9.9", 50000)), TestClient(env.app, client=("10.1.2.3", 50000))
    try:
        assert _voice_auth(inside, token=SINGLE_USER_KEY) == "answered auth_ok"
        assert _voice_auth(inside, token=f"{SINGLE_USER_KEY}-wrong") == "closed 4401"
        assert _voice_auth(outside, token=SINGLE_USER_KEY) == "closed 4401"
    finally:
        outside.close()
        inside.close()


def test_voice_auth_frame_is_not_shadowed_by_a_proxy_basic_authorization(env: SimpleNamespace) -> None:
    """The frame's token is verified as ``Authorization: Bearer``, replacing a proxy's Basic header."""
    url = ROUTES[VOICE][0]
    assert _outcome(env.client, url, headers=BASIC_PROXY_AUTH, frame={"type": "auth", "token": env.valid}) == (
        "answered auth_ok"
    )
    assert _outcome(env.client, url, headers=BASIC_PROXY_AUTH, frame={"type": "auth"}) == "closed 4401"


def _track_sandbox_run(owner_id: int) -> str:
    """A run the sandbox store records as ``owner_id``'s, as ``POST /sandbox/runs`` leaves it.

    Only a tracked run is owner-checked: in test mode an untracked one is streamed to anyone.
    """
    from tldw_Server_API.app.core.Sandbox import default_service
    from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunStatus

    run_id = f"ws-matrix-owned-by-{owner_id}"
    default_service.sandbox_service._orch._store.put_run(owner_id, RunStatus(id=run_id, phase=RunPhase.completed))
    return run_id


def _signed_sandbox_url(run_id: str, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """Turn signed stream URLs on and return a valid one for ``run_id``, and its signature."""
    secret, exp = "ws-matrix-signing-secret", int(time.time()) + 300
    monkeypatch.setenv("SANDBOX_WS_SIGNED_URLS", "true")
    monkeypatch.setenv("SANDBOX_WS_SIGNING_SECRET", secret)
    signature = hmac.new(secret.encode(), f"{run_id}:{exp}".encode(), hashlib.sha256).hexdigest()
    return f"/api/v1/sandbox/runs/{run_id}/stream?token={signature}&exp={exp}", signature


@pytest.mark.parametrize("signed_url", [False, True], ids=["unsigned", "signed"])
def test_sandbox_stream_refuses_another_users_run(
    env: SimpleNamespace, signed_url: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A valid credential is not enough: the run must be the caller's. A signed URL names the run,
    not the user, so a leaked one plus anyone's credential still meets the owner check (4404)."""
    run_id = _track_sandbox_run(env.user_id)
    if signed_url:
        url, _signature = _signed_sandbox_url(run_id, monkeypatch)
    else:
        url = f"/api/v1/sandbox/runs/{run_id}/stream"
        monkeypatch.setenv("SANDBOX_WS_SIGNED_URLS", "false")

    assert _outcome(env.client, url, headers={"Authorization": f"Bearer {env.other_valid}"}) == "close 4404"
    assert _outcome(env.client, url, headers={"Authorization": f"Bearer {env.valid}"}) == "accepted"


def test_sandbox_signed_url_with_the_browser_bearer_subprotocol(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The documented browser path: the signed ``log_stream_url`` plus ``bearer, <token>``. The
    signature is checked in addition to the credential, and is not a credential itself."""
    url, signature = _signed_sandbox_url(_track_sandbox_run(env.user_id), monkeypatch)
    bad_signature = url.replace(signature, signature[:-1] + ("0" if signature[-1] != "0" else "1"))

    assert _accepted_subprotocol(env.client, url, subprotocols=["bearer", env.valid]) == "bearer"
    assert _outcome(env.client, bad_signature, subprotocols=["bearer", env.valid]) == "close 1008"
    assert _outcome(env.client, url) == "close 4401"


@pytest.mark.parametrize("channel", ["X-API-KEY", "bearer subprotocol"])
def test_sandbox_single_user_key_keeps_the_ip_allowlist(
    env: SimpleNamespace, channel: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The old sandbox resolver checked SINGLE_USER_ALLOWED_IPS itself; the HTTP verifier now does,
    from the socket's peer."""
    _single_user(monkeypatch, SINGLE_USER_ALLOWED_IPS="10.1.2.3")
    if channel == "X-API-KEY":
        request: dict[str, object] = {"headers": {"X-API-KEY": SINGLE_USER_KEY}}
    else:
        request = {"subprotocols": ["bearer", SINGLE_USER_KEY]}
    url = ROUTES[SANDBOX][0]
    outside, inside = TestClient(env.app, client=("10.9.9.9", 50000)), TestClient(env.app, client=("10.1.2.3", 50000))
    try:
        assert _outcome(outside, url, **request) == "close 4401"  # type: ignore[arg-type]
        assert _outcome(inside, url, **request) == "accepted"  # type: ignore[arg-type]
    finally:
        outside.close()
        inside.close()
