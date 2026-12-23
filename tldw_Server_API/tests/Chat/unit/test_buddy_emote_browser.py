"""Isolation contract for the opt-in Chromium fixture."""

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.tests.Chat.buddy_emote_browser import create_fixture


@pytest.mark.unit
def test_browser_fixture_owns_only_temporary_sqlite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never look up a shared content store, even when the operator normally uses PostgreSQL."""
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    with patch.object(ChaChaNotes_DB, "get_content_backend", side_effect=AssertionError("shared backend lookup")):
        app = create_fixture(tmp_path)
        db = app.dependency_overrides[get_chacha_db_for_user]()
        assert db.backend_type == BackendType.SQLITE
        assert Path(db.backend.config.sqlite_path).resolve() == (tmp_path / "chacha.db").resolve()
        with patch.object(db, "close_all_connections", wraps=db.close_all_connections) as close:
            with TestClient(app) as client:
                response = client.post("/fixture/prepare")
                assert response.status_code == 200, response.text
                assert db.get_conversation_by_id(response.json()["id"])
            close.assert_called_once_with()
