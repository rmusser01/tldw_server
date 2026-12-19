"""ChaCha owner scope survives cold acquisition, writer changes and legacy repair."""

from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from tldw_Server_API.app.api.v1.API_Deps import ChaCha_Notes_DB_Deps as deps
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider as provider
from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB as db_module
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager
from tldw_Server_API.app.core.Utils.app_services import app_services

pytestmark = pytest.mark.integration
DATABASE_DOCS = Path(__file__).resolve().parents[3] / "Docs" / "Deployment" / "Database"


def _apply_documented_policies(backend):
    policies = (DATABASE_DOCS / "postgres-rls-policies.sql").read_text(encoding="utf-8")
    with backend.transaction() as conn:
        conn.execute(policies.split("-- Prompt Studio tables", 1)[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["sqlite", pytest.param("postgresql", marks=pytest.mark.postgres)])
async def test_cache_entry_points_preserve_owner_and_sync_writer(request, tmp_path, monkeypatch, kind):
    backend = request.getfixturevalue("pg_restricted_backend") if kind == "postgresql" else None
    monkeypatch.setattr(db_module, "get_content_backend", lambda _config: backend)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    # Keep the real provider, cache, schema and connection lifecycle without bundled assets.
    monkeypatch.setattr(provider, "_schedule_default_character_ensure", lambda *_: None)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Visual_Identities.builtin_pixel_migu.ensure_pixel_migu_character",
        lambda *_args, **_kwargs: None,
    )
    runtime = ChaChaRuntimeManager(max_cached=4)
    monkeypatch.setattr(app_services(), "chacha_runtime", runtime)

    async def acquire(owner, route):
        if route == "http":
            return await deps.get_chacha_db_for_user(SimpleNamespace(id=owner))
        if route == "worker":
            return await provider.get_chacha_db_for_user_id(owner, client_id=f"vn-asset-worker-{owner}")
        if route == "voice":
            return await deps.get_chacha_db_for_user_id(owner, client_id="voice_assistant")
        return await deps._get_or_init_db_instance(owner, "voice_assistant")

    routes = ["compat", "voice", "worker", "http"]
    previous = None
    try:
        for i, first in enumerate(routes):
            owner = 8701 + i
            db = await acquire(owner, first)
            assert db.client_id == db.owner_user_id == str(owner)
            if backend is not None and i == 0:
                _apply_documented_policies(backend)
            with chacha_operation(independent=True):
                note = db.add_note("Owned note", str(owner))
                card = db.add_character_card({"name": "Owned card"})
                assert note and card
                if backend is None:
                    synced = str(uuid4())
                    db.upsert_note_from_sync(
                        note_id=synced,
                        title="Replica",
                        content="Offline",
                        conversation_id=None,
                        message_id=None,
                        sync_client_id="tablet",
                        object_revision=1,
                        object_hash="snapshot",
                    )
                    assert db.get_note_by_id(synced)["client_id"] == "tablet"
                elif previous:
                    # Raw reads exercise the deployed policies without the stores' owner filters.
                    with db.transaction() as conn:
                        assert conn.execute("SELECT id FROM notes WHERE id=?", (previous[0],)).fetchone() is None
                        assert (
                            conn.execute("SELECT id FROM character_cards WHERE id=?", (previous[1],)).fetchone() is None
                        )
                previous = note, card
            for route in reversed(routes):
                later = await acquire(owner, route)
                assert later is db
                with chacha_operation(independent=True):
                    assert later.get_note_by_id(note)["client_id"] == str(owner)
                    assert later.get_character_card_by_id(card)["client_id"] == str(owner)
    finally:
        await runtime.aclose()


@pytest.mark.postgres
def test_postgres_recheckout_uses_owner_despite_writer_change(pg_restricted_backend):
    db = db_module.CharactersRAGDB(
        ":memory:",
        client_id="voice_assistant",
        owner_user_id="8710",
        backend=pg_restricted_backend,
    )
    try:
        _apply_documented_policies(pg_restricted_backend)
        for label in ("voice_assistant", "vn-asset-worker-8710"):
            db.client_id = label
            with chacha_operation(independent=True), db.transaction() as conn:
                scope = conn.execute(
                    "SELECT current_setting('app.current_user_id') AS owner, current_setting('app.user_id') AS legacy"
                ).fetchone()
                assert scope["owner"] == scope["legacy"] == "8710"
                note = db.add_note("Owned", label)
                card = db.add_character_card({"name": label})
                assert db.get_note_by_id(note)["client_id"] == "8710"
                assert db.get_character_card_by_id(card)["client_id"] == "8710"
    finally:
        db.close_all_connections()


def test_sqlite_legacy_label_and_distinct_device_attribution_survive_reopen(tmp_path):
    path = tmp_path / "ChaChaNotes.db"
    db = db_module.CharactersRAGDB(path, client_id="voice_assistant", owner_user_id="8711")
    try:
        note = db.add_note("Historical", "voice")
        card = db.add_character_card({"name": "Historical"})
    finally:
        db.close_all_connections()
    reopened = db_module.CharactersRAGDB(path, client_id="tablet", owner_user_id="8711")
    try:
        assert reopened.owner_user_id == "8711"
        assert reopened.get_note_by_id(note)["client_id"] == "voice_assistant"
        assert reopened.get_character_card_by_id(card)["client_id"] == "voice_assistant"
        fresh = reopened.add_note("Local", "tablet")
        assert reopened.get_note_by_id(fresh)["client_id"] == "tablet"
        reopened.client_id = "phone"
        assert reopened.get_note_by_id(reopened.add_note("Local", "phone"))["client_id"] == "phone"
        assert reopened.owner_user_id == "8711"
    finally:
        reopened.close_all_connections()


@pytest.mark.postgres
def test_reviewed_legacy_repair_preserves_unassigned_rows_and_rejects_stale_batches(
    pg_restricted_backend,
    pg_database_config,
):
    from psycopg.errors import RaiseException

    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    admin = DatabaseBackendFactory.create_backend(pg_database_config)
    db = db_module.CharactersRAGDB(":memory:", client_id="8740", backend=pg_restricted_backend)
    try:
        _apply_documented_policies(pg_restricted_backend)
        note, unresolved = str(uuid4()), str(uuid4())
        with admin.transaction() as conn:
            for row_id in (note, unresolved):
                conn.execute(
                    "INSERT INTO notes(id,title,content,client_id) VALUES(%s,'Legacy','Text','voice_assistant')",
                    (row_id,),
                )
            card = conn.execute(
                "INSERT INTO character_cards(name,client_id) VALUES('Legacy','vn-asset-worker-8740') RETURNING id"
            ).fetchone()["id"]
        assert db.get_note_by_id(note) is None
        assert db.get_character_card_by_id(card) is None
        db.close_connection()

        script = (DATABASE_DOCS / "chacha-legacy-owners.sql").read_text(encoding="utf-8")
        prepare, apply = script.split("-- Load reviewed mappings here.")
        with admin.transaction() as conn:
            conn.execute(prepare)
            conn.execute(
                "INSERT INTO chacha_owner_map VALUES ('notes',%s,'voice_assistant',1,'8740','record-a'),"
                "('character_cards',%s,'vn-asset-worker-8740',2,'8740','record-b')",
                (note, str(card)),
            )
            with pytest.raises(RaiseException, match="mapping mismatch"), conn.transaction():
                conn.execute(apply)
            original = conn.execute("SELECT client_id FROM notes WHERE id=%s", (note,)).fetchone()
            assert original["client_id"] == "voice_assistant"
            conn.execute("UPDATE chacha_owner_map SET expected_version=1 WHERE kind='character_cards'")
            with pytest.raises(RaiseException, match="linked"), conn.transaction():
                conn.execute(
                    "INSERT INTO notes_sync_first_create_receipts(note_id,owner_user_id,receipt) "
                    "VALUES(%s,'voice_assistant','existing')",
                    (note,),
                )
                conn.execute(apply)
            with pytest.raises(RaiseException, match="linked"), conn.transaction():
                conn.execute(
                    "INSERT INTO character_exemplars(id,character_id,text,length_tokens) VALUES('example',%s,'test',1)",
                    (card,),
                )
                conn.execute(apply)
            conn.execute(apply)
            unchanged = conn.execute("SELECT client_id FROM notes WHERE id=%s", (unresolved,)).fetchone()
            assert unchanged["client_id"] == "voice_assistant"
            dirty = conn.execute("SELECT owner_user_id FROM note_graph_dirty WHERE note_id=%s", (note,)).fetchall()
            assert [row["owner_user_id"] for row in dirty] == ["8740"]
        assert db.get_note_by_id(note)["content"] == "Text"
        assert db.get_note_by_id(note)["client_id"] == "8740"
        assert db.get_character_card_by_id(card)["name"] == "Legacy"
        assert db.get_character_card_by_id(card)["client_id"] == "8740"
        assert db.get_note_by_id(unresolved) is None
    finally:
        db.close_all_connections()
        admin.get_pool().close_all()
