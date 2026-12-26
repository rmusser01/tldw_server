"""Prompt Studio converts SQLite timestamps without process-wide defaults."""

from datetime import datetime
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase


@pytest.mark.unit
@pytest.mark.filterwarnings("error:The default timestamp converter is deprecated:DeprecationWarning")
def test_project_timestamp_round_trip(tmp_path: Path) -> None:
    """SQLite writes and reads must both return datetime objects."""
    db = PromptStudioDatabase(tmp_path / "studio.db", client_id="timestamp-test")
    try:
        project = db.create_project("Timestamp test", "Round trip")
        saved = db.get_project(project["id"])
        assert saved is not None
        for key in ("created_at", "updated_at"):
            assert isinstance(project[key], datetime)
            assert saved[key] == project[key]
    finally:
        db.close()
