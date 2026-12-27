"""Unit tests for workflow notes ownership and fail-closed user resolution."""

from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.AuthNZ import settings
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Notes.Notes_Library import NotesInteropService
from tldw_Server_API.app.core.Workflows.adapters.integration import messaging
from tldw_Server_API.app.core.Workflows.adapters.knowledge import crud

OWNER = 786

pytestmark = pytest.mark.unit


def test_borrowed_store_cannot_be_rebound_or_closed(tmp_path):
    db = Mock(client_id="11")
    with pytest.raises(ValueError, match="tenant ID"):
        NotesInteropService(None, "12", borrowed_db=db)
    with pytest.raises(ValueError, match="no directory"):
        NotesInteropService(tmp_path, "11", borrowed_db=db)
    service = NotesInteropService(None, "11", borrowed_db=db)
    assert service.base_db_directory is None  # nosec B101
    with pytest.raises(ValueError, match="owner mismatch"):
        service.list_notes("12")
    service.close_user_connection("11")
    service.close_all_user_connections()
    db.list_notes.assert_not_called()
    db.close_all_connections.assert_not_called()


@pytest.fixture
def production(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    monkeypatch.setattr(crud, "is_test_mode", lambda: False)
    monkeypatch.setattr(messaging, "is_test_mode", lambda: False)
    monkeypatch.setattr(settings, "is_single_user_mode", lambda: False)
    monkeypatch.setattr(chacha_db_provider, "_schedule_default_character_ensure", lambda *args: None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("adapter", "config"),
    [
        (crud.run_notes_adapter, {"action": "list"}),
        (crud.run_collections_adapter, {"action": "list"}),
        (crud.run_claims_extract_adapter, {"action": "list"}),
        (messaging.run_character_chat_adapter, {"action": "load", "conversation_id": "conv-1"}),
    ],
)
@pytest.mark.parametrize("context", [{}, {"inputs": {"user_id": "42"}}, {"user_id": None, "inputs": {"user_id": "42"}}])
async def test_no_multi_user_store_opens_without_owner(adapter, config, context, production, monkeypatch):
    denied = Mock(side_effect=AssertionError("unexpected storage access"))
    monkeypatch.setattr(DatabasePaths, "get_single_user_id", denied)
    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", denied)
    monkeypatch.setattr(chacha_db_provider, "get_chacha_db_for_user_id", denied)
    monkeypatch.setattr("tldw_Server_API.app.core.Collections.reading_service.ReadingService", denied)
    monkeypatch.setattr("tldw_Server_API.app.core.Notes.Notes_Library.NotesInteropService", denied)
    monkeypatch.setattr(crud, "_workflow_media_db", denied)
    result = await adapter(config, context)
    denied.assert_not_called()
    assert result == {"error": "missing_user_id"}  # nosec B101


@pytest.mark.parametrize("owner", [True, 0, -5, "operator", "", "   ", object()])
def test_invalid_owner_never_falls_back_even_in_single_user_mode(owner, monkeypatch):
    monkeypatch.setattr(settings, "is_single_user_mode", lambda: True)
    fallback = Mock(return_value=OWNER)
    monkeypatch.setattr(DatabasePaths, "get_single_user_id", fallback)
    assert crud._resolve_workflow_user_id({"user_id": owner, "inputs": {"user_id": "43"}}) is None  # nosec B101
    fallback.assert_not_called()


def test_resolve_workflow_user_id_trims_whitespace():
    assert crud._resolve_workflow_user_id({"user_id": " 42 "}) == "42"  # nosec B101


@pytest.mark.asyncio
async def test_versioned_update_missing_note_returns_not_found_when_service_returns_false(production, monkeypatch):
    fake_db = Mock(client_id=str(OWNER))
    monkeypatch.setattr(chacha_db_provider, "get_chacha_db_for_user_id", Mock(return_value=fake_db))

    async def _fake_get_db(_user_id: int):
        return fake_db

    monkeypatch.setattr(chacha_db_provider, "get_chacha_db_for_user_id", _fake_get_db)
    monkeypatch.setattr(NotesInteropService, "update_note", lambda *args, **kwargs: False)
    result = await crud.run_notes_adapter(
        {"action": "update", "note_id": "missing-id", "expected_version": 1, "title": "Updated"},
        {"user_id": str(OWNER)},
    )
    assert result == {"error": "note_not_found", "note_id": "missing-id"}  # nosec B101
