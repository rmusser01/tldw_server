"""Check managed and standalone redelivery after refused completion for TASK-13246 and TASK-15721.1127."""

import asyncio
import json
from contextlib import closing, contextmanager
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Chatbooks.chatbook_models import ImportJob, ImportStatus
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.Chatbooks.services import jobs_worker as standalone
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import core_jobs_worker as managed
from tldw_Server_API.tests.Chatbooks.test_chatbooks_startup_openwebui import (
    ANSWER,
    QUESTION,
    source_chat,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture(params=("sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)))
def ledger(request, tmp_path):
    if request.param == "postgres":
        from tldw_Server_API.tests._plugins.postgres import _temp_db_generator

        with contextmanager(_temp_db_generator)(request.getfixturevalue("pg_server")) as db:
            yield JobManager(backend="postgres", db_url=db["dsn"])
    else:
        yield JobManager(backend="sqlite", db_path=tmp_path / "jobs.db")


@pytest.fixture
def service(ledger, request, tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    backend = request.getfixturevalue("pg_restricted_backend") if ledger.backend == "postgres" else None
    with scoped_context(user_id=101, is_admin=False):
        db = CharactersRAGDB(db_path=tmp_path / "chacha.db", client_id="101", owner_user_id="101", backend=backend)
        svc = ChatbookService(user_id="101", user_id_int=101, db=db)
        svc._core_jobs = ledger
        try:
            yield svc
        finally:
            if svc._media_db is not None:
                svc._media_db.close_connection()
            db.close_all_connections()


def reclaim(ledger, claimed):
    with closing(ledger._connect()) as conn, closing(conn.cursor()) as cur:
        placeholder = "%s" if ledger.backend == "postgres" else "?"
        cur.execute(f"UPDATE jobs SET leased_until='2000-01-01 00:00:00' WHERE id={placeholder}", (claimed["id"],))  # nosec B608
        conn.commit()
    assert ledger.recover_expired_lease(claimed["id"], claimed["lease_id"])


def seed(ledger, business_id, action, **payload):
    return ledger.create_job(
        domain="chatbooks",
        queue="default",
        job_type=action,
        owner_user_id="101",
        payload={"action": action, "chatbooks_job_id": business_id, **payload},
    )


def delivery(mode, ledger, svc, monkeypatch):
    claimed = []
    stop = asyncio.Event()
    sdk = None

    class OneDelivery:
        def __getattr__(self, name):
            return getattr(ledger, name)

        def acquire_next_job(self, **kwargs):
            if claimed:
                stop.set()
                if sdk:
                    sdk.stop()
                return None
            job = ledger.acquire_next_job(**kwargs)
            if job:
                claimed.append(job)
            return job

    manager = OneDelivery()
    if mode == "managed":
        monkeypatch.setattr(managed, "JobManager", lambda: manager)
        monkeypatch.setattr(managed, "_build_chacha_db_for_user", lambda _: svc.db)
        monkeypatch.setattr(managed, "ChatbookService", lambda *args, **kwargs: svc)
        monkeypatch.setenv("JOBS_POLL_INTERVAL_SECONDS", "0.01")
        return claimed, managed.run_chatbooks_core_jobs_worker(stop)
    monkeypatch.setattr(standalone, "_get_service", lambda _: svc)
    monkeypatch.setattr(standalone, "_jobs_manager", lambda: manager)

    async def run():
        nonlocal sdk
        from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK

        cfg = WorkerConfig(domain="chatbooks", queue="default", worker_id="cb-sidecar", bind_completion_token=True)
        sdk = WorkerSDK(manager, cfg)
        # The fixture owns the shared service across deliveries and closes it at teardown.
        services = standalone._WorkerServices(1)

        async def handle(job):
            return await standalone._handle_job(job, services=services)

        await sdk.run(handler=handle)

    return claimed, run()


@pytest.mark.parametrize("mode", ["managed", "standalone"])
@pytest.mark.usefixtures("service")
async def test_reclaim_after_import_result_before_jobs_ack(mode, request, monkeypatch):
    """After the destination commit, a replacement must finish without another import."""
    ledger = request.getfixturevalue("ledger")
    service = request.getfixturevalue("service")
    service.db.add_character_card({"name": "Rowan import assistant"})
    source = service.temp_dir / "unacknowledged.json"
    source.write_text(json.dumps([{"id": "source-rowan", "chat": source_chat()}]))
    business = ImportJob(
        job_id=str(uuid4()),
        user_id="101",
        status=ImportStatus.PENDING,
        chatbook_path=str(source),
        metadata={"source_format": "openwebui_json"},
    )
    service._save_import_job(business)
    root = seed(
        ledger,
        business.job_id,
        "import",
        file_token=str(source),
        source_format="openwebui_json",
        conflict_resolution="rename",
    )
    rejected = []

    def reject_completion(job_id, **kwargs):
        rejected.append(job_id)
        return False

    with monkeypatch.context() as first:
        first.setattr(ledger, "complete_job", reject_completion)
        claims, initial = delivery("managed", ledger, service, first)
        await asyncio.wait_for(initial, 8)
        assert rejected == [root["id"]]
        assert len(service.db.search_conversations_by_title("S02 startup Rowan")) == 1
        reclaim(ledger, claims[0])

    def no_second_import(*args, **kwargs):
        pytest.fail("The worker repeated a committed import")

    monkeypatch.setattr(service, "import_openwebui_json", no_second_import)
    _, retry = delivery(mode, ledger, service, monkeypatch)
    await asyncio.wait_for(retry, 8)
    row = ledger.get_job(root["id"])
    final = service._get_import_job(business.job_id)
    assert (row["status"], final.status.value, source.exists()) == ("completed", "completed", False)
    assert service._get_import_job(business.job_id).successful_items == 1
    conversations = service.db.search_conversations_by_title("S02 startup Rowan")
    assert len(conversations) == 1
    messages = service.db.get_messages_for_conversation(conversations[0]["id"])
    assert [row["content"] for row in messages] == [QUESTION, ANSWER]
