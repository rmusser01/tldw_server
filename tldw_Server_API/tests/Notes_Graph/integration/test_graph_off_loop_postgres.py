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

import pytest

from tldw_Server_API.app.api.v1.endpoints import notes_graph as endpoint
from tldw_Server_API.app.api.v1.schemas.notes_graph import NoteGraphRequest
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Notes_Graph.graph_service import NoteGraphService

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
