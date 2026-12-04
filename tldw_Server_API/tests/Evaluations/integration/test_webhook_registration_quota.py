"""Registration quota and ownership contracts on real, isolated evaluation databases."""

import asyncio
import json
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.Evaluations import webhook_manager, webhook_security
from tldw_Server_API.app.core.Evaluations.db_adapter import create_adapter_from_backend
from tldw_Server_API.app.core.Evaluations.webhook_manager import WebhookEvent, WebhookManager
from tldw_Server_API.app.core.Evaluations.webhook_security import WebhookValidationResult

pytestmark = pytest.mark.integration

FIRST = "https://alpha.example.test/events"
SECOND = "https://beta.example.test/events"
EVENT = WebhookEvent.EVALUATION_STARTED


@pytest.fixture(params=["sqlite", "unified-sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def managers(request, tmp_path, monkeypatch):
    """Build two independent managers over the same fixture database."""
    path = tmp_path / "evaluations.db"
    config = webhook_security.get_config

    def limits(key, default=None):
        if key == "webhooks.registration_limits.per_user_max":
            return 1
        return config(key, default)

    monkeypatch.setattr(webhook_security, "get_config", limits)
    monkeypatch.setattr(webhook_manager, "log_webhook_registration", lambda **kwargs: None)
    monkeypatch.setattr(webhook_manager, "log_webhook_unregistration", lambda **kwargs: None)
    if request.param == "sqlite":
        pair = [WebhookManager(db_path=str(path)) for _ in range(2)]
        try:
            yield pair
        finally:
            for manager in pair:
                manager.db_adapter.close()
        return
    if request.param == "postgres":
        pg = request.getfixturevalue("pg_eval_params")
        cfg = DatabaseConfig(
            backend_type=BackendType.POSTGRESQL,
            pg_host=pg["host"],
            pg_port=pg["port"],
            pg_database=pg["database"],
            pg_user=pg["user"],
            pg_password=pg["password"],
        )
        backend = DatabaseBackendFactory.create_backend(cfg)
    else:
        # pytest may reuse a path after teardown. This fixture owns and closes its pool.
        backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))
    try:
        yield [WebhookManager(adapter=create_adapter_from_backend(backend)) for _ in range(2)]
    finally:
        backend.get_pool().close_all()


def register(manager, owner, url, **kwargs):
    return asyncio.run(manager.register_webhook(user_id=owner, url=url, events=[EVENT], skip_validation=True, **kwargs))


def test_active_owner_update_rotation_and_reactivation(managers):
    first, second = managers
    created = register(first, "owner", FIRST)
    saved = register(second, "owner", FIRST)
    assert (saved["webhook_id"], saved["action"], saved["secret"]) == (created["webhook_id"], "updated", "***hidden***")
    row = first.db_adapter.fetch_one("SELECT secret FROM webhook_registrations WHERE id = ?", (created["webhook_id"],))
    assert row["secret"] == created["secret"]
    replacement = secrets.token_hex(16)
    rotated = asyncio.run(
        second.register_webhook(
            user_id="owner",
            url=FIRST,
            events=[WebhookEvent.EVALUATION_FAILED],
            secret=replacement,
            retry_count=2,
            timeout_seconds=4,
            skip_validation=True,
        )
    )
    assert (rotated["events"], rotated["retry_count"], rotated["timeout_seconds"], rotated["secret"]) == (
        ["evaluation.failed"],
        2,
        4,
        "***hidden***",
    )
    with pytest.raises(ValueError, match="Maximum webhook limit reached"):
        register(first, "owner", SECOND)
    with pytest.raises(ValueError, match="URL already has maximum registrations"):
        register(second, "other", FIRST)
    assert asyncio.run(first.unregister_webhook("owner", FIRST))
    register(second, "owner", SECOND)
    with pytest.raises(ValueError, match="Maximum webhook limit reached"):
        register(first, "owner", FIRST)
    assert asyncio.run(first.unregister_webhook("owner", SECOND))
    restored = register(second, "owner", FIRST)
    assert restored["webhook_id"] == created["webhook_id"]
    row = first.db_adapter.fetch_one(
        "SELECT secret, active FROM webhook_registrations WHERE id = ?", (created["webhook_id"],)
    )
    assert row["secret"] == replacement and row["active"]


@pytest.mark.parametrize("scope", ["owner", "url"])
@pytest.mark.parametrize("shared_manager", [False, True], ids=["independent", "shared"])
def test_one_active_slot_between_new_registration_and_reactivation(managers, monkeypatch, scope, shared_manager):
    first, second = managers
    owner2, url2 = ("owner", SECOND) if scope == "owner" else ("other", FIRST)
    register(first, "owner", FIRST)
    assert asyncio.run(first.unregister_webhook("owner", FIRST))
    at_write = threading.Barrier(2, timeout=8)

    def synchronize(transaction):
        @contextmanager
        def start_writer(*, write=False):
            if write:
                at_write.wait()
            with transaction(write=write) as adapter:
                yield adapter

        return start_writer

    for manager in {first, first if shared_manager else second}:
        monkeypatch.setattr(manager.db_adapter, "transaction", synchronize(manager.db_adapter.transaction))

    async def validate(**kwargs):
        return WebhookValidationResult(True, [], [], 1.0, {})

    monkeypatch.setattr(webhook_manager.webhook_validator, "validate_webhook_url", validate)

    def subscribe(manager, owner, url):
        try:
            return asyncio.run(manager.register_webhook(user_id=owner, url=url, events=[EVENT]))["action"]
        except ValueError as exc:
            return str(exc)

    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = [
            workers.submit(subscribe, first, "owner", FIRST),
            workers.submit(subscribe, first if shared_manager else second, owner2, url2),
        ]
        results = [job.result(timeout=15) for job in jobs]
    expected = "Maximum webhook limit reached" if scope == "owner" else "URL already has maximum registrations"
    assert sum(value in {"updated", "registered"} for value in results) == 1
    assert sum(expected in value for value in results) == 1
    assert first.db_adapter.fetch_value("SELECT COUNT(*) FROM webhook_registrations WHERE active = ?", (True,)) == 1


def test_registration_leaves_commit_to_an_outer_transaction(managers):
    writer, reader = managers
    with pytest.raises(RuntimeError, match="cancel"):
        with writer.db_adapter.transaction():
            assert register(writer, "owner", FIRST)["action"] == "registered"
            raise RuntimeError("cancel outer operation")
    assert reader.db_adapter.fetch_value("SELECT COUNT(*) FROM webhook_registrations") == 0


def test_configured_shared_url_capacity_and_owner_update(managers, monkeypatch):
    first, second = managers
    previous = webhook_security.get_config

    def limits(key, default=None):
        if key == "webhooks.registration_limits.per_url_max":
            return 2
        return previous(key, default)

    monkeypatch.setattr(webhook_security, "get_config", limits)
    register(first, "one", FIRST)
    register(second, "two", FIRST)
    assert register(second, "two", FIRST)["action"] == "updated"
    with pytest.raises(ValueError, match="URL already has maximum registrations"):
        register(first, "three", FIRST)


def test_owner_update_still_validates_url_and_known_quota_denial_avoids_probe(managers, monkeypatch):
    first, second = managers
    created = register(first, "owner", FIRST)
    checked = []

    async def reject(url, **kwargs):
        checked.append(url)
        issue = webhook_security.WebhookValidationError("unreachable", "unreachable", "error")
        return WebhookValidationResult(False, [issue], [], 0.0, {})

    monkeypatch.setattr(webhook_manager.webhook_validator, "validate_webhook_url", reject)
    with pytest.raises(ValueError, match="URL validation failed"):
        asyncio.run(second.register_webhook("owner", FIRST, [WebhookEvent.EVALUATION_FAILED]))
    with pytest.raises(ValueError, match="Maximum webhook limit reached"):
        asyncio.run(second.register_webhook("owner", SECOND, [EVENT]))
    assert checked == [FIRST]
    row = first.db_adapter.fetch_one(
        "SELECT secret, events FROM webhook_registrations WHERE id = ?", (created["webhook_id"],)
    )
    assert row["secret"] == created["secret"] and json.loads(row["events"]) == [EVENT.value]
