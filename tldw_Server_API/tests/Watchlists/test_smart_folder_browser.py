"""Isolation checks for the disposable browser profile."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.tests.Watchlists.smart_folder_browser import OWNER, configure

pytestmark = pytest.mark.unit


def test_profile_overrides_configured_content_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A custom config file must never redirect fixture writes to an existing owner."""
    competing = tmp_path / "configured"
    monkeypatch.setattr(settings, "USER_DB_BASE_DIR", str(competing))
    with patch.dict(os.environ, TLDW_E2E_API_KEY="synthetic"):
        configure(tmp_path)
        if DatabasePaths.resolve_user_base_directory(OWNER) != tmp_path / "content" / str(OWNER):
            pytest.fail("The fixture would open a store outside its disposable profile")
        if competing.exists():
            pytest.fail("The fixture touched the configured root")


def test_profile_rejects_unexpected_owner_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Abort before seeding if the effective path still points to a different store."""
    monkeypatch.setattr(settings, "USER_DB_BASE_DIR", str(tmp_path / "configured"))
    monkeypatch.setattr(DatabasePaths, "resolve_user_base_directory", lambda owner: tmp_path / "unexpected")
    with patch.dict(os.environ, TLDW_E2E_API_KEY="synthetic"):
        with pytest.raises(RuntimeError, match="disposable profile"):
            configure(tmp_path)
