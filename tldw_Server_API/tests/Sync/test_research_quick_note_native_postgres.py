"""Restricted native roles retain tenant isolation and cannot claim an unavailable Notes ledger."""

from uuid import uuid4

from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
from tldw_Server_API.app.core.DB_Management import research_quick_note_exchange as quick
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import native_dependency_inventory_visible
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.tests.DB_Management import test_postgres_nonowner_runtime as runtime_fixtures

migrated_runtime = runtime_fixtures.migrated_runtime

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]


def test_migrated_nonowner_workspace_quick_notes_and_tenant_isolation(request):
    backend = request.getfixturevalue("migrated_runtime").backend
    visible = str(uuid4())
    with scoped_context(user_id=101, org_ids=[], team_ids=[], is_admin=False):
        db = CharactersRAGDB(":memory:", "101", backend=backend)
        try:
            db.workspace_store.upsert_workspace(visible, "Private workspace")
            epoch = parents.selection(db, "home", "device")["owner_epoch"]
            parents.selection(db, "home", "device", enable_epoch=epoch)
            quick.selection(db, "home", "device", enable_epoch=epoch)
            note = db.add_note("Private canonical Note", "Single original")
            linked = db.workspace_store.link_canonical_quick_note(visible, note, owner_id="101", tags=["Visible"])
            assert linked["content"] == "Single original" and linked["canonical_note_id"] == note
            with db.transaction() as conn:
                # A filtered role cannot promise cross-domain deletion. The HTTP
                # capability is available only when the external Notes owner qualifies.
                assert not native_dependency_inventory_visible(db, conn)
        finally:
            db.close_connection()
    with scoped_context(user_id=102, org_ids=[], team_ids=[], is_admin=False):
        other = CharactersRAGDB(":memory:", "102", backend=backend)
        try:
            with other.transaction() as conn:
                assert not conn.execute("SELECT 1 FROM research_quick_note_links WHERE note_id=?", (note,)).fetchone()
                assert not conn.execute("SELECT 1 FROM research_quick_note_devices WHERE owner_id='101'").fetchone()
        finally:
            other.close_all_connections()


def test_only_purge_qualified_native_postgres_advertises_and_serves_quick_notes(
    request, tmp_path, tmp_path_factory, monkeypatch
):
    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
    from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
    from tldw_Server_API.app.core.Sync.v2.materializers import NotesMaterializer
    from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service, SyncV2Settings
    from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
    from tldw_Server_API.app.core.Sync_Contracts.research_quick_notes import FEATURE
    from tldw_Server_API.tests.e2e import test_chatbook_sync_v2_restore as transport
    from tldw_Server_API.tests.e2e import test_notes_purge_authority as purge

    runtime = request.getfixturevalue("migrated_runtime")
    owner = "101"
    monkeypatch.setattr(purge, "OWNER", owner)
    with scoped_context(user_id=int(owner), org_ids=[], team_ids=[], is_admin=False):
        product = CharactersRAGDB(":memory:", owner, backend=runtime.admin)
        limited = CharactersRAGDB(":memory:", owner, backend=runtime.backend)
        request.addfinalizer(product.close_all_connections)
        request.addfinalizer(limited.close_all_connections)
        service = SyncV2Service(
            store=SyncV2Store(SyncDatabase(sqlite_path=tmp_path / "quick-journal.db")),
            adapters=transport.default_sync_v2_registry(),
            materializers={
                "notes.note": NotesMaterializer(product),
                "chat.conversation": transport.ChatConversationMaterializer(product),
                "chat.message": transport.ChatMessageMaterializer(product),
            },
            settings=SyncV2Settings(server_trusted_encryption=transport._ready_encryption()),
        )
        client = transport._sync_client(service, transport._user(owner))
        client.app.dependency_overrides[get_chacha_db_for_user] = lambda: product
        server = transport.SyncE2EHarness(client, service, product, set())
        _, authority, _, verified, *_ = purge.provision_home(server, tmp_path_factory, tmp_path, monkeypatch)
        dataset = authority["dataset_id"]
        device = "device-a"
        cap = "/api/v1/sync/capabilities"
        path = "/api/v1/sync/research-workspace-quick-notes"
        assert client.get(cap, params={"dataset_id": dataset}).json()["compatibility_flags"][FEATURE]
        assert client.get(cap).json()["compatibility_flags"][FEATURE]
        product.workspace_store.upsert_workspace("actual", "PostgreSQL Research")
        epoch = parents.selection(product, dataset, device)["owner_epoch"]
        parents.selection(product, dataset, device, enable_epoch=epoch)
        (ws,) = parents.scan(product, dataset, device, epoch, None, 100)["items"]
        args = {"dataset_id": dataset, "device_id": device, "owner_epoch": epoch}
        enabled = client.post(path + "/enable", json=args)
        assert enabled.is_success, enabled.text
        entry = {"note_id": verified["note_id"], "tags": ["Native"], "sources": [], "messages": []}
        saved = client.put(
            path + "/items/" + ws["id"],
            json={**args, "record": {"v": 1, "notes": [entry]}, "expected_head": None, "mutation_id": str(uuid4())},
        )
        assert saved.is_success, saved.text
        assert product.workspace_store.list_workspace_notes("actual")[0]["content"] == "private body"
        service.materializers["notes.note"] = NotesMaterializer(limited)
        client.app.dependency_overrides[get_chacha_db_for_user] = lambda: limited
        assert not client.get(cap, params={"dataset_id": dataset}).json()["compatibility_flags"][FEATURE]
        assert not client.get(cap).json()["compatibility_flags"][FEATURE]
        assert client.post(path + "/scan", json=args).status_code == 403
