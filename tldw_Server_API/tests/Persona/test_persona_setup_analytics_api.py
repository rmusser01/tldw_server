from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from threading import Barrier

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import check_rate_limit
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    get_chacha_db_for_user,
)
from tldw_Server_API.app.api.v1.endpoints import persona as persona_ep
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation


pytestmark = pytest.mark.unit

fastapi_app = FastAPI()
fastapi_app.add_middleware(ChaChaOperationMiddleware)
fastapi_app.include_router(persona_ep.router, prefix="/api/v1/persona")


def _client_for_user(user_id: int, db: CharactersRAGDB) -> TestClient:
    async def override_user() -> User:
        return User(
            id=user_id,
            username=f"persona-user-{user_id}",
            email=None,
            is_active=True,
        )

    fastapi_app.dependency_overrides[get_request_user] = override_user
    fastapi_app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    fastapi_app.dependency_overrides[check_rate_limit] = lambda: None
    return TestClient(fastapi_app)


@pytest.fixture(params=["sqlite", "postgresql"])
def persona_db(tmp_path, request):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgresql" else None
    db = CharactersRAGDB(
        str(tmp_path / "persona_setup_analytics_api.db"),
        client_id="1",
        backend=backend,
    )
    yield db
    db.close_connection()


@contextmanager
def _second_user(db: CharactersRAGDB):
    """Yield a handle that may write user 2's rows: PostgreSQL policies refuse them to user 1."""
    if db.backend_type != BackendType.POSTGRESQL:
        yield db
        return
    other = CharactersRAGDB(":memory:", client_id="2", backend=db.backend)
    try:
        yield other
    finally:
        other.close_connection()


def _create_persona(client: TestClient, *, name: str) -> str:
    response = client.post(
        "/api/v1/persona/profiles",
        json={
            "name": name,
            "mode": "persistent_scoped",
            "setup": {
                "status": "in_progress",
                "version": 1,
                "run_id": "setup-run-1",
                "current_step": "persona",
                "completed_steps": [],
                "completed_at": None,
                "last_test_type": None,
            },
        },
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_persona_setup_events_dedupe_by_event_key(persona_db: CharactersRAGDB):
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Setup Analytics Persona")
        body = {
            "event_id": "evt-1",
            "event_key": "step_viewed:test",
            "run_id": "setup-run-1",
            "event_type": "step_viewed",
            "step": "test",
        }

        first = client.post(
            f"/api/v1/persona/profiles/{persona_id}/setup-events",
            json=body,
        )
        second = client.post(
            f"/api/v1/persona/profiles/{persona_id}/setup-events",
            json={**body, "event_id": "evt-2"},
        )

        assert first.status_code == 201, first.text
        assert first.json()["deduped"] is False
        assert second.status_code == 200, second.text
        assert second.json()["deduped"] is True
        assert second.json()["event_id"] == first.json()["event_id"] == "evt-1"

        other_persona = _create_persona(client, name="Other setup persona")
        conflict = client.post(f"/api/v1/persona/profiles/{other_persona}/setup-events", json=body)
        assert conflict.status_code == 409, conflict.text
        assert "evt-1" not in conflict.json()["detail"]

        rows = persona_db.execute_query(
            """
            SELECT event_id, run_id, event_type, event_key, step
            FROM persona_setup_events
            WHERE user_id = ? AND persona_id = ?
            ORDER BY created_at ASC, event_id ASC
            """,
            (1, persona_id),
        ).fetchall()
        assert len(rows) == 1
        assert dict(rows[0]) == {
            "event_id": "evt-1",
            "run_id": "setup-run-1",
            "event_type": "step_viewed",
            "event_key": "step_viewed:test",
            "step": "test",
        }

    fastapi_app.dependency_overrides.clear()


def test_persona_setup_analytics_summary_returns_recent_runs_and_rates(
    persona_db: CharactersRAGDB,
):
    with _client_for_user(1, persona_db) as client:
        persona_id = _create_persona(client, name="Setup Summary Persona")

        run_one_events = [
            {
                "event_id": "run-1-start",
                "event_key": "setup_started",
                "run_id": "setup-run-1",
                "event_type": "setup_started",
            },
            {
                "event_id": "run-1-view-test",
                "event_key": "step_viewed:test",
                "run_id": "setup-run-1",
                "event_type": "step_viewed",
                "step": "test",
            },
            {
                "event_id": "run-1-complete",
                "event_key": "setup_completed",
                "run_id": "setup-run-1",
                "event_type": "setup_completed",
                "step": "test",
                "completion_type": "dry_run",
            },
            {
                "event_id": "run-1-handoff-click",
                "run_id": "setup-run-1",
                "event_type": "handoff_action_clicked",
                "action_target": "live",
            },
            {
                "event_id": "run-1-handoff-target",
                "event_key": "handoff_target_reached:commands.command_list",
                "run_id": "setup-run-1",
                "event_type": "handoff_target_reached",
                "action_target": "commands.command_list",
            },
            {
                "event_id": "run-1-first-action",
                "event_key": "first_post_setup_action",
                "run_id": "setup-run-1",
                "event_type": "first_post_setup_action",
                "action_target": "live",
            },
        ]
        run_two_events = [
            {
                "event_id": "run-2-start",
                "event_key": "setup_started",
                "run_id": "setup-run-2",
                "event_type": "setup_started",
            },
            {
                "event_id": "run-2-view-commands",
                "event_key": "step_viewed:commands",
                "run_id": "setup-run-2",
                "event_type": "step_viewed",
                "step": "commands",
            },
            {
                "event_id": "run-2-detour-start",
                "run_id": "setup-run-2",
                "event_type": "detour_started",
                "step": "test",
                "detour_source": "live_failure",
            },
            {
                "event_id": "run-2-detour-return",
                "event_key": "detour_returned:live_failure",
                "run_id": "setup-run-2",
                "event_type": "detour_returned",
                "step": "test",
                "detour_source": "live_failure",
            },
            {
                "event_id": "run-2-error",
                "run_id": "setup-run-2",
                "event_type": "step_error",
                "step": "commands",
            },
        ]

        for event in [*run_one_events, *run_two_events]:
            response = client.post(
                f"/api/v1/persona/profiles/{persona_id}/setup-events",
                json=event,
            )
            assert response.status_code in {200, 201}, response.text

        analytics = client.get(f"/api/v1/persona/profiles/{persona_id}/setup-analytics")
        assert analytics.status_code == 200, analytics.text
        payload = analytics.json()

        assert payload["persona_id"] == persona_id
        assert payload["summary"] == {
            "total_runs": 2,
            "completed_runs": 1,
            "completion_rate": 0.5,
            "dry_run_completion_count": 1,
            "live_session_completion_count": 0,
            "most_common_dropoff_step": "commands",
            "handoff_click_rate": 0.5,
            "handoff_target_reach_rate": 1.0,
            "first_post_setup_action_rate": 0.5,
            "handoff_target_reached_counts": {"commands.command_list": 1},
            "detour_started_counts": {"live_failure": 1},
            "detour_returned_counts": {"live_failure": 1},
        }
        assert [run["run_id"] for run in payload["recent_runs"]] == [
            "setup-run-2",
            "setup-run-1",
        ]
        assert payload["recent_runs"][0]["completed_at"] is None
        assert payload["recent_runs"][0]["completion_type"] is None
        assert payload["recent_runs"][0]["terminal_step"] == "commands"
        assert payload["recent_runs"][0]["handoff_clicked"] is False
        assert payload["recent_runs"][0]["handoff_target_reached"] is False
        assert payload["recent_runs"][0]["handoff_dismissed"] is False
        assert payload["recent_runs"][0]["first_post_setup_action"] is False
        assert payload["recent_runs"][1]["completion_type"] == "dry_run"
        assert payload["recent_runs"][1]["terminal_step"] == "test"
        assert payload["recent_runs"][1]["handoff_clicked"] is True
        assert payload["recent_runs"][1]["handoff_target_reached"] is True
        assert payload["recent_runs"][1]["handoff_dismissed"] is False
        assert payload["recent_runs"][1]["first_post_setup_action"] is True
        assert payload["recent_runs"][1]["completed_at"]

    fastapi_app.dependency_overrides.clear()

@pytest.mark.parametrize("identity", ["event_id", "event_key"])
def test_simultaneous_replays_have_one_canonical_event(persona_db, monkeypatch, identity):
    db = persona_db
    if identity == "event_key":
        db._ensure_persona_setup_events_table()
    # The event-ID case is the first use of an uninitialized store.
    # PostgreSQL lets both writers reach INSERT; SQLite serializes the transactions at BEGIN.
    entrants = Barrier(2)
    inserts = Barrier(2)
    execute = db.execute_query

    def synchronize_insert(sql, *args, **kwargs):
        if db.backend_type.value == "postgresql" and sql.strip().startswith("INSERT INTO persona_setup_events"):
            inserts.wait(timeout=10)
        return execute(sql, *args, **kwargs)

    monkeypatch.setattr(db, "execute_query", synchronize_insert)

    def write(peer):
        with chacha_operation():
            entrants.wait(timeout=10)
            return db.record_persona_setup_event(
                user_id=1, persona_id="p", run_id="run", event_type="step_viewed",
                event_id="same" if identity == "event_id" else f"event-{peer}",
                event_key="viewed" if identity == "event_key" else None,
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(write, range(2)))
    assert sorted(row["deduped"] for row in results) == [False, True]
    assert len({row["event_id"] for row in results}) == 1
    assert len(db.list_persona_setup_events(user_id=1, persona_id="p")) == 1


def test_setup_event_identity_collisions_scope_and_rollback(persona_db):
    db = persona_db

    def write(event_id, key=None, *, user_id=1, persona_id="p", db=db):
        return db.record_persona_setup_event(
            user_id=user_id, persona_id=persona_id, event_id=event_id, run_id="r",
            event_type="step_viewed", event_key=key,
        )

    assert not write("mine", "first")["deduped"]
    assert not write("other-local", "second")["deduped"]
    with _second_user(db) as other:
        assert not write("foreign", "first", user_id=2, persona_id="elsewhere", db=other)["deduped"]
    if db.backend_type == BackendType.POSTGRESQL:
        # The owner policy hides the foreign row, so only this user's own replay is visible.
        replay = write("foreign", "first")
        assert (replay["deduped"], replay["event_id"], replay["persona_id"]) == (True, "mine", "p")
    else:
        with pytest.raises(ConflictError):
            write("foreign", "first")
    with pytest.raises(ConflictError):
        write("other-local", "first")
    with pytest.raises(ConflictError):
        write("foreign")
    assert not write("null-one")["deduped"]
    assert not write("null-two")["deduped"]
    assert write("mine", "first")["deduped"]

    with pytest.raises(RuntimeError, match="rollback"):
        with db.transaction():
            write("rollback")
            raise RuntimeError("rollback")
    assert not write("rollback")["deduped"]
    assert len(db.list_persona_setup_events(user_id=1, persona_id="p")) == 5


def test_setup_event_writes_join_driver_owned_transaction(persona_db):
    db = persona_db
    with chacha_operation():
        conn = db.get_connection()
        conn.execute("BEGIN")
        try:
            for event_id in ("raw-one", "raw-two"):
                db.record_persona_setup_event(
                    user_id=1, persona_id="p", run_id="run", event_type="step_viewed", event_id=event_id,
                )
        finally:
            conn.rollback()
    assert db.list_persona_setup_events(user_id=1, persona_id="p") == []


def test_complete_setup_window_and_metadata_free_recent_runs(persona_db, monkeypatch):
    db = persona_db
    with _client_for_user(1, db) as client:
        persona_id = _create_persona(client, name="Complete window")
        path = f"/api/v1/persona/profiles/{persona_id}/setup-analytics"
        assert client.get(path).json()["summary"]["total_runs"] == 0

        now = datetime.now(timezone.utc)
        def stamp(hours):
            return (now - timedelta(hours=hours)).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        early, latest, expired = stamp(4), stamp(1), stamp(48)
        rows = []

        def add(run, kind, ts=latest, step=None, completion=None, source=None, target=None,
                owner=1, persona=persona_id, metadata="{}"):
            rows.append((f"window-{len(rows)}", owner, persona, run, kind, ts, step, completion, source, target, metadata))

        add("old", "setup_completed", early, "test", "live_session")
        add("split", "setup_started", early)
        add("split", "handoff_action_clicked", early, metadata='{"large":"' + "x" * 65536 + '"}')
        add("split", "handoff_target_reached", early, target="chat")
        add("split", "setup_completed", early, "test", "live_session")
        for _ in range(5001):
            add("drop", "step_viewed", step="persona")
        add("drop", "detour_started", source="\tfailure\u3000")
        add("drop", "detour_returned", source="failure")
        add("drop", "step_error", step="commands")
        add("split", "setup_completed", step="test", completion="live_session")
        add("split", "setup_completed", step="test", completion="dry_run")
        add("\u2000split\u2000", "handoff_target_reached", target="\tchat\n")
        add("split", "handoff_target_reached", target="commands")
        add("split", "handoff_dismissed")
        add("split", "first_post_setup_action")
        add("split", "step_viewed", early, step="persona")  # last inserted step, not last timestamp
        add("\t\u2005", "setup_started")
        add("outside", "setup_started", expired)
        add("another", "setup_started", persona="another")
        insert = """
            INSERT INTO persona_setup_events(event_id, user_id, persona_id, run_id, event_type,
                created_at, step, completion_type, detour_source, action_target, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        db.execute_many(insert, rows, commit=True)
        add("foreign", "setup_started", owner=2)
        with _second_user(db) as other:
            other.execute_many(insert, rows[-1:], commit=True)
        response = client.get(path, params={"days": 1, "limit": 2})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["summary"] == {
            "total_runs": 3, "completed_runs": 2, "completion_rate": 2 / 3,
            "dry_run_completion_count": 1, "live_session_completion_count": 1,
            "most_common_dropoff_step": "commands", "handoff_click_rate": 1 / 3,
            "handoff_target_reach_rate": 1.0, "first_post_setup_action_rate": 1 / 3,
            "handoff_target_reached_counts": {"chat": 1, "commands": 1},
            "detour_started_counts": {"failure": 1}, "detour_returned_counts": {"failure": 1},
        }
        assert result["recent_runs"] == [
            {"run_id": "split", "started_at": early, "completed_at": latest, "completion_type": "dry_run",
             "terminal_step": "persona", "handoff_clicked": True, "handoff_target_reached": True,
             "handoff_dismissed": True, "first_post_setup_action": True},
            {"run_id": "drop", "started_at": latest, "completed_at": None, "completion_type": None,
             "terminal_step": "commands", "handoff_clicked": False, "handoff_target_reached": False,
             "handoff_dismissed": False, "first_post_setup_action": False},
        ]

        def no_event_metadata(*args, **kwargs):
            pytest.fail("Analytics decoded a full event row")

        execute = db.execute_query

        def check_projection(sql, *args, **kwargs):
            cursor = execute(sql, *args, **kwargs)
            assert "metadata_json" not in {column[0] for column in (cursor.description or ())}
            return cursor

        monkeypatch.setattr(db, "execute_query", check_projection)
        monkeypatch.setattr(db.persona_state_store, "_persona_setup_event_row_to_dict", no_event_metadata)
        assert db.get_persona_setup_analytics_summary(user_id=1, persona_id=persona_id, days=1)["summary"] == result["summary"]
    fastapi_app.dependency_overrides.clear()
