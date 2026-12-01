import contextlib
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import get_user_media_db_path
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.services import claims_alerts_scheduler
from tldw_Server_API.app.services.claims_alerts_scheduler import run_claims_alerts_once


@pytest.mark.asyncio
async def test_claims_alerts_scheduler_scans_sqlite_users(tmp_path, monkeypatch):
    base_dir = tmp_path / "user_dbs"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    settings["USER_DB_BASE_DIR"] = str(base_dir)

    for user_id in (1, 2):
        db_path = get_user_media_db_path(user_id)
        db = MediaDatabase(db_path=db_path, client_id="test")
        db.initialize_db()
        db.close_connection()

    called: list[str] = []

    def _evaluator(*, target_user_id: str, window_sec: int, baseline_sec: int, db: MediaDatabase):
        called.append(str(target_user_id))
        return {"status": "ok"}

    processed = await run_claims_alerts_once(
        evaluator=_evaluator,
        window_sec=60,
        baseline_sec=120,
    )
    assert processed == 2
    assert set(called) == {"1", "2"}


# A locked or deactivated owner (TASK-15852): no evaluation, which would create alert events, and no email.


def _recorders(monkeypatch):
    """An evaluator and an email sender that record the user ids they were called for; user 1 is blocked."""
    called: list[str] = []
    sent: list[str] = []

    def _evaluator(*, target_user_id: str, window_sec: int, baseline_sec: int, db):
        called.append(str(target_user_id))
        return {"status": "ok"}

    async def _send(*, target_user_id: str, db) -> None:
        sent.append(str(target_user_id))

    monkeypatch.setattr(claims_alerts_scheduler, "send_claims_alert_email_digest_for_scheduler", _send)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({1}))
    return _evaluator, called, sent


@pytest.mark.asyncio
async def test_claims_alerts_skip_a_blocked_owner_on_sqlite(tmp_path, monkeypatch):
    base_dir = tmp_path / "user_dbs"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setitem(settings, "USER_DB_BASE_DIR", str(base_dir))
    for user_id in (1, 2):
        db = MediaDatabase(db_path=get_user_media_db_path(user_id), client_id="test")
        db.initialize_db()
        db.close_connection()
    evaluator, called, sent = _recorders(monkeypatch)

    processed = await run_claims_alerts_once(evaluator=evaluator, window_sec=60, baseline_sec=120)

    assert (processed, called, sent) == (1, ["2"], ["2"])


@pytest.mark.asyncio
async def test_claims_alerts_skip_a_blocked_owner_on_postgres(monkeypatch):
    @contextlib.contextmanager
    def _shared_db(**_kwargs):
        yield SimpleNamespace(list_claims_monitoring_user_ids=lambda: [1, 2])

    monkeypatch.setattr(
        claims_alerts_scheduler, "content_db_settings", SimpleNamespace(backend_type=BackendType.POSTGRESQL)
    )
    monkeypatch.setattr(claims_alerts_scheduler, "managed_media_database", _shared_db)
    evaluator, called, sent = _recorders(monkeypatch)

    processed = await run_claims_alerts_once(evaluator=evaluator, window_sec=60, baseline_sec=120)

    assert (processed, called, sent) == (1, ["2"], ["2"])
