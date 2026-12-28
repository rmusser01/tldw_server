"""Shared clock for privilege snapshot collision tests."""

from datetime import datetime, timezone

import pytest


@pytest.fixture
def frozen_snapshot_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force distinct snapshot requests to receive the same timestamp."""
    from tldw_Server_API.app.api.v1.endpoints import privileges

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1, 12, 0, tzinfo=tz or timezone.utc)

    monkeypatch.setattr(privileges, "datetime", Frozen)
