"""Fixtures for dual-backend workflow tests."""

from __future__ import annotations

from collections.abc import Generator
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

# Note: pytest >= 8 forbids defining `pytest_plugins` in non top-level
# conftest files. The unified Postgres fixtures are loaded globally via
# `pyproject.toml` under `[tool.pytest.ini_options].plugins`.
from tldw_Server_API.app.core.DB_Management.DB_Manager import (
    create_workflows_database,
)
from tldw_Server_API.app.core.Workflows import daily_ledger as _workflows_daily_ledger


@pytest.fixture
def step_scheduler(tmp_path, monkeypatch):
    """Isolate schedule_workflow from the installed user's schedule store."""
    from tldw_Server_API.app.services import workflows_scheduler

    monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", f"sqlite:///{tmp_path / 'step.db'}")
    service = workflows_scheduler._WFRecurringScheduler()
    monkeypatch.setattr(workflows_scheduler, "get_workflows_scheduler", lambda: service)
    yield service
    service._db.backend.get_pool().close_all()


@pytest.fixture(autouse=True)
def _isolate_workflows_daily_ledger(monkeypatch):
    """Keep workflow runs out of the AuthNZ ResourceDailyLedger (TASK-13367).

    Locally the ledger lives in the checkout's Databases/users.db, so every run
    spent real daily quota and the suite started returning 429 after enough runs
    in one day. Quota enforcement is covered in tests/Resource_Governance with a
    per-test AuthNZ DB.
    """
    monkeypatch.setenv("WORKFLOWS_DISABLE_QUOTAS", "1")

    async def _no_ledger():
        return None

    monkeypatch.setattr(_workflows_daily_ledger, "get_workflows_daily_ledger", _no_ledger)


@pytest.fixture
def failing_prompt_adapter(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Fail only prompt dispatch while keeping the real scheduler and other adapters."""
    from tldw_Server_API.app.core.Workflows import engine

    original = engine.get_adapter
    prompt = AsyncMock(side_effect=engine.AdapterError("prompt unavailable"))
    monkeypatch.setattr(engine, "get_adapter", lambda kind: prompt if kind == "prompt" else original(kind))
    return prompt


@pytest.fixture()
def auth_headers():
    settings = get_settings()
    return {"X-API-KEY": settings.SINGLE_USER_API_KEY}


@pytest.fixture(params=["sqlite", "postgres"])
def workflows_dual_backend_db(
    request: pytest.FixtureRequest,
    tmp_path,
) -> Generator[tuple[str, object], None, None]:
    """Yield workflow database instances for both SQLite and PostgreSQL backends."""

    label: str = request.param
    backend = None

    if label == "sqlite":
        db_path = tmp_path / "workflows_sqlite.db"
        db_instance = create_workflows_database(db_path=db_path, backend=None)
    else:
        # Resolve unified pg temp database config only for the postgres branch
        config: DatabaseConfig = request.getfixturevalue("pg_database_config")
        backend = DatabaseBackendFactory.create_backend(config)
        db_instance = create_workflows_database(
            db_path=tmp_path / "workflows_pg_placeholder.db",
            backend=backend,
        )

    try:
        yield label, db_instance
    finally:
        if backend is not None:
            try:
                backend.get_pool().close_all()
            except Exception:
                _ = None
        # No explicit drop; pg_database_config fixture cleans up the temp DB


@pytest.fixture
def saved_schedule_target(tmp_path, monkeypatch):
    """Seed a real worker definition for tests of schedule timing and delivery."""
    from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
    from tldw_Server_API.app.core.Scheduler.handlers import workflows

    def open_db():
        return WorkflowsDatabase(db_path=str(tmp_path / "schedule-definitions.db"))

    monkeypatch.setattr(workflows, "_get_wf_db", open_db)

    def save(owner="1"):
        db = open_db()
        try:
            return db.create_definition(
                tenant_id="default", name="timing", version=1, owner_id=owner,
                visibility="private", description=None, tags=[],
                definition={"name": "timing", "steps": [{"id": "marker", "type": "template_render",
                            "config": {"template": "scheduled"}}]},
            )
        finally:
            db.close()

    return save
