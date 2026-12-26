"""The off-loop graph build on PostgreSQL (W7-2 review, #3101).

Every HTTP request runs in one ChaCha operation (``ChaChaOperationMiddleware``),
and ``run_in_threadpool`` copies the request's context into the worker, so the
worker builds the graph on the request's own connection state. Releasing that
state on the worker retired it, and every later database call in the request
failed: the semantic projection then failed open as ``vector_unavailable`` with
no notes counted. The request's operation returns the checkout instead. Outside
an operation, the worker's own thread-local checkout still goes back.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import pytest

from tldw_Server_API.app.api.v1.endpoints import notes_graph as endpoint
from tldw_Server_API.app.api.v1.schemas.notes_graph import NoteGraphRequest
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Notes_Graph.graph_service import NoteGraphService
from tldw_Server_API.app.services import notes_trash_purge_service
from tldw_Server_API.app.services.notes_graph_projection_worker import run_notes_graph_projection_maintenance_once

from .test_graph_endpoint import _headers, graph_app_client

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


@pytest.fixture()
def pg_db(pg_database_config: DatabaseConfig, tmp_path):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(str(tmp_path / "graph-off-loop.db"), client_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_connection()
        backend.get_pool().close_all()


def test_semantic_graph_reads_the_database_after_the_off_loop_build(pg_db, monkeypatch) -> None:
    focus = pg_db.add_note("Focus", "focus body")
    pg_db.add_note("Other", "other body")

    async def no_rate_limit(*_args, **_kwargs) -> None:
        return None

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.enforce_rbac_rate_limit", no_rate_limit)

    with graph_app_client(pg_db, monkeypatch) as client:
        response = client.get(
            "/api/v1/notes/graph",
            params={"center_note_id": focus, "edge_types": ["manual", "semantic"]},
            headers=_headers(),
        )

    assert response.status_code == 200, response.text
    status = response.json()["semantic_status"]
    # The projection reads the database in the same request, after the build.
    assert status["detail_reason"] != "vector_unavailable"
    assert status["active_notes"] == 2


@pytest.mark.asyncio
async def test_off_loop_build_leaves_the_request_operation_usable(pg_db) -> None:
    focus = pg_db.add_note("Focus", "focus body")
    service = NoteGraphService(user_id="1", db=pg_db)

    with chacha_operation(independent=True):
        graph = await endpoint._generate_graph_off_loop(service, NoteGraphRequest(center_note_id=focus), pg_db)
        row = pg_db.execute_query("SELECT COUNT(*) AS notes FROM notes WHERE client_id = ?", ("1",)).fetchone()

    assert {node.id for node in graph.nodes if node.type == "note"} == {focus}
    assert row["notes"] == 1


@pytest.mark.asyncio
async def test_off_loop_build_returns_its_own_checkout_outside_an_operation(pg_db, monkeypatch) -> None:
    focus = pg_db.add_note("Focus", "focus body")
    service = NoteGraphService(user_id="1", db=pg_db)
    builds: list[int] = []
    releases: list[int] = []
    original_generate = service.generate_graph
    original_close = pg_db.close_connection

    def generate(req):
        builds.append(threading.get_ident())
        return original_generate(req)

    def close():
        releases.append(threading.get_ident())
        original_close()

    monkeypatch.setattr(service, "generate_graph", generate)
    monkeypatch.setattr(pg_db, "close_connection", close)

    await endpoint._generate_graph_off_loop(service, NoteGraphRequest(center_note_id=focus), pg_db)

    assert builds and builds[0] in releases


@pytest.mark.asyncio
@pytest.mark.parametrize("in_request", [False, True])
async def test_hub_read_uses_worker_and_respects_operation_checkout(pg_db, monkeypatch, in_request: bool) -> None:
    """A full-library hub scan must not block the loop or retire the caller's connection."""
    loop_thread = threading.get_ident()
    scans: list[int] = []
    releases: list[int] = []
    read = NoteGraphService.most_linked_note_id
    close = pg_db.close_connection

    def record_scan(service: NoteGraphService) -> str | None:
        scans.append(threading.get_ident())
        return read(service)

    def record_release() -> None:
        releases.append(threading.get_ident())
        close()

    monkeypatch.setattr(NoteGraphService, "most_linked_note_id", record_scan)
    monkeypatch.setattr(pg_db, "close_connection", record_release)
    user = endpoint.User(id=1, username="tester", is_active=True)
    note_id = pg_db.add_note("Unlinked", "body")
    with chacha_operation(independent=True) if in_request else nullcontext():
        result = await endpoint.get_graph_hub_note(dataset_id=None, current_user=user, db=pg_db)
        assert result == {"note_id": None}
        assert len(scans) == 1 and scans[0] != loop_thread
        if in_request:
            assert scans[0] not in releases
            assert pg_db.get_note_by_id(note_id)["title"] == "Unlinked"
        else:
            assert scans[0] in releases


def _purge_trash(db) -> None:
    """One owner's part of a Notes Trash pass."""
    notes_trash_purge_service._purge_and_release(
        db, owner_id="1", cutoff="2020-01-01T00:00:00Z", batch_size=10, sync_service=None
    )


@pytest.mark.parametrize("background_pass", [run_notes_graph_projection_maintenance_once, _purge_trash])
def test_background_pass_returns_its_checkout_while_its_thread_lives(pg_db, background_pass) -> None:
    """The workers' threads outlive a pass, so a kept checkout is lost to the shared pool."""
    pg_db.add_note("Focus", "focus body")
    pg_db.close_connection()
    pool = pg_db.backend.get_pool()._pool

    with ThreadPoolExecutor(max_workers=1) as thread:
        thread.submit(background_pass, pg_db).result()
        stats = pool.get_stats()

    assert stats["pool_available"] == stats["pool_size"]
