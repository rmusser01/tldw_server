"""Notes product reads must verify owner-wide recovery before touching product content."""

import secrets

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import notes
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import NotePurgeSelection
from tldw_Server_API.tests.e2e import test_chatbook_sync_v2_restore as restore
from tldw_Server_API.tests.e2e import test_notes_deletion_sync_admission as sync_cases

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]

enrolled = sync_cases.enrolled
recovery_transport = restore.harness


@pytest.fixture(autouse=True)
def test_auth(monkeypatch):
    monkeypatch.setenv("SINGLE_USER_TEST_API_KEY", secrets.token_urlsafe(32))


def client_for(user, product_db, touched):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(notes.router, prefix="/notes")
    app.dependency_overrides[notes.get_request_user] = lambda: user

    def open_db():
        touched.append(True)
        return product_db

    app.dependency_overrides[notes.get_chacha_db_for_user] = open_db
    app.dependency_overrides[notes.get_rate_limiter_dep] = lambda: restore._NoopRateLimiter()
    return TestClient(app)


@pytest.mark.parametrize("cause", ["missing-ledger", "quarantined", "missing-home", "removed-binding"])
def test_paused_owner_notes_never_open_product_db_or_return_content(enrolled, monkeypatch, cause, tmp_path):
    harness, dataset, ledger, genesis, _ = enrolled
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(harness.service.store.db.backend.config.sqlite_path))
    missing = tmp_path / "missing" / "old-sync.db"
    if cause == "missing-ledger":
        ledger.location.path.unlink()
    elif cause == "missing-home":
        monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(missing))
    elif cause == "removed-binding":
        monkeypatch.delenv(sync_cases.BINDINGS)
    else:
        ledger.append(
            genesis,
            "decision",
            NotePurgeSelection(sync_cases.OWNER, dataset, "original", "purge-1", (("note-1", "origin"),)),
        )
    touched = []
    client = client_for(restore._test_user(), harness.chacha_db, touched)
    for path in [
        "/notes/",
        "/notes/search/?query=fixture",
        "/notes/note-1",
        "/notes/export",
        "/notes/note-1/attachments/x.png",
    ]:
        response = client.get(path)
        assert response.status_code == 503, (path, response.text)
        assert response.json()["detail"]["error_code"] in {
            "notes_purge_cleanup_pending",
            "notes_purge_recovery_unavailable",
        }
    assert not touched
    assert not missing.exists()


def test_independent_owner_notes_remain_available(enrolled, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    harness, _, ledger, _, _ = enrolled
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(harness.service.store.db.backend.config.sqlite_path))
    ledger.location.path.unlink()
    touched = []
    unrelated = restore._user("unrelated")
    product = CharactersRAGDB(str(tmp_path / "independent.db"), client_id="unrelated")
    try:
        product.add_note("Available", "independent owner content")
        response = client_for(unrelated, product, touched).get("/notes/")
        assert touched
        assert response.status_code == 200, response.text
        assert "independent owner content" in response.text
        # Accidentally handing the unrelated request the affected product must
        # still honor that specific product's missing recovery authority.
        wrong_handle = client_for(unrelated, harness.chacha_db, []).get("/notes/")
        assert wrong_handle.status_code == 503
    finally:
        product.close_connection()


def test_unprovisioned_notes_access_never_creates_sync_storage(tmp_path, monkeypatch, harness_for_rest):
    missing = tmp_path / "absent-user" / "Sync.db"
    monkeypatch.delenv(sync_cases.BINDINGS, raising=False)
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(missing))
    response = client_for(restore._test_user(), harness_for_rest.chacha_db, []).get("/notes/")
    assert response.status_code == 200, response.text
    assert not missing.parent.exists()


@pytest.fixture
def harness_for_rest(recovery_transport):
    return recovery_transport


def test_postgres_owner_probe_never_initializes_sync_schema(pg_database_config, tmp_path, monkeypatch):
    """Start with a real fresh fixture DB then verify an enrolled and a missing ledger."""
    import base64
    import json
    from types import SimpleNamespace
    from urllib.parse import quote

    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.notes_deletion_home import (
        ensure_notes_deletion_schema,
        require_owner_notes_reads,
    )
    from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import (
        LedgerLocation,
        LedgerUnavailable,
        NotesDeletionLedger,
    )

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    monkeypatch.setenv("AUTH_MODE", "single_user")
    url = (
        f"postgresql://{quote(pg_database_config.pg_user, safe='')}:{quote(pg_database_config.pg_password or '', safe='')}"
        f"@{pg_database_config.pg_host}:{pg_database_config.pg_port}/{quote(pg_database_config.pg_database, safe='')}"
    )
    monkeypatch.setenv("SYNC_V2_DATABASE_URL", url)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "home"))
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(tmp_path / "backups"))
    monkeypatch.delenv(sync_cases.BINDINGS, raising=False)
    assert not require_owner_notes_reads("owner")
    assert not backend.table_exists("sync_notes_deletion_home")
    ext = tmp_path / "external"
    ext.mkdir(mode=0o700)
    key = secrets.token_bytes(32)
    ledger, genesis = NotesDeletionLedger.provision(
        LedgerLocation(ext / "ledger.db", tmp_path / "home", tmp_path / "backups"), authority_id="authority", key=key
    )
    binding = {
        "generation": "gen",
        "authority_id": "authority",
        "ledger_id": ledger.ledger_id,
        "default_personal": True,
        "path": str(ledger.location.path),
        "key": base64.b64encode(key).decode(),
        "genesis_mac": genesis.mac,
    }
    monkeypatch.setenv(sync_cases.BINDINGS, json.dumps({"owner": {"dataset": binding}}))
    with pytest.raises(LedgerUnavailable):
        require_owner_notes_reads("owner")
    assert not backend.table_exists("sync_notes_deletion_home")
    with backend.transaction() as conn:
        db = SimpleNamespace(
            execute=backend.execute, backend=backend, backend_type=pg_database_config.backend_type
        )
        ensure_notes_deletion_schema(db, conn)
        backend.execute(
            """INSERT INTO sync_notes_deletion_home
        (owner_id,dataset_id,generation,authority_id,ledger_id,sequence,stamp_mac,default_personal,genesis_mac)
        VALUES (?,?,?,?,?,?,?,?,?)""",
            ("owner", "dataset", "gen", "authority", ledger.ledger_id, 0, genesis.mac, 1, genesis.mac),
            connection=conn,
        )
    assert require_owner_notes_reads("owner")
    ledger.location.path.unlink()
    with pytest.raises(LedgerUnavailable):
        require_owner_notes_reads("owner")
    assert not require_owner_notes_reads("other-owner")


def test_product_response_rechecks_enrollment_before_publishing_prepared_rows(enrolled, monkeypatch):
    harness, _, ledger, _, _ = enrolled
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(harness.service.store.db.backend.config.sqlite_path))
    client = client_for(restore._test_user(), harness.chacha_db, [])

    def open_then_lose_ledger():
        ledger.location.path.unlink()
        return harness.chacha_db

    client.app.dependency_overrides[notes.get_chacha_db_for_user] = open_then_lose_ledger
    response = client.get("/notes/")
    assert response.status_code == 503, response.text
    assert response.json()["detail"]["error_code"] == "notes_purge_recovery_unavailable"


def test_graph_tasks_suggestions_and_semantic_routes_share_the_owner_gate(enrolled, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import (
        notes_graph,
        notes_graph_suggestions,
        notes_semantic_index,
        notes_tasks,
    )

    harness, _, ledger, _, _ = enrolled
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(harness.service.store.db.backend.config.sqlite_path))
    ledger.location.path.unlink()
    for module, path in [
        (notes_graph, "/graph"),
        (notes_tasks, "/tasks"),
        (notes_graph_suggestions, "/note-1/graph/suggestions/capabilities"),
        (notes_semantic_index, "/graph/semantic-index/capabilities"),
    ]:
        app = FastAPI()
        app.add_middleware(ChaChaOperationMiddleware)
        app.include_router(module.router, prefix="/notes")
        app.dependency_overrides[notes.get_request_user] = restore._test_user
        response = TestClient(app).get("/notes" + path)
        assert response.status_code == 503, (path, response.text)
        assert "notes_purge_recovery_unavailable" in response.text


def test_protected_file_delivery_disables_unchecked_transport_shortcuts(enrolled, monkeypatch):
    from starlette.requests import Request

    from tldw_Server_API.app.api.v1.API_Deps.notes_recovery import require_product_notes_admission

    harness, _, _, _, _ = enrolled
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(harness.service.store.db.backend.config.sqlite_path))
    request = Request(
        {"type": "http", "extensions": {"http.response.pathsend": {}, "http.response.zerocopysend": {}, "other": {}}}
    )
    require_product_notes_admission(request, restore._test_user())
    assert request.scope["extensions"] == {"other": {}}


@pytest.mark.asyncio
async def test_in_flight_protected_stream_aborts_before_sending_unverified_bytes(enrolled, monkeypatch):
    from fastapi import APIRouter, Depends
    from starlette.responses import StreamingResponse

    from tldw_Server_API.app.api.v1.API_Deps.notes_recovery import NotesRecoveryRoute, require_product_notes_admission
    from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerUnavailable

    harness, _, ledger, _, _ = enrolled
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(harness.service.store.db.backend.config.sqlite_path))
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    guarded = APIRouter(route_class=NotesRecoveryRoute, dependencies=[Depends(require_product_notes_admission)])

    @guarded.get("/protected-file")
    def file():
        def chunks():
            yield b"previously-admitted"
            ledger.location.path.unlink()
            yield b"unverified-after-loss"

        return StreamingResponse(chunks())

    app.include_router(guarded)
    app.dependency_overrides[notes.get_request_user] = restore._test_user
    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/protected-file",
        "query_string": b"",
        "headers": [],
    }
    with pytest.raises(LedgerUnavailable):
        await app(scope, receive, send)
    assert [message.get("body") for message in sent if message["type"] == "http.response.body"] == [
        b"previously-admitted"
    ]
