from __future__ import annotations

import asyncio
import json
import threading
from contextlib import suppress
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.schemas.study_packs import StudyPackCreateJobRequest, StudyPackSourceSelection
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.core.Provider_Credentials import own_key as own_key_module

pytestmark = pytest.mark.asyncio


def _load_modules():
    try:
        types_mod = import_module("tldw_Server_API.app.core.StudyPacks.types")
        generation_mod = import_module("tldw_Server_API.app.core.StudyPacks.generation_service")
        worker_mod = import_module("tldw_Server_API.app.services.study_pack_jobs_worker")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Study pack jobs worker modules are missing: {exc}")
    except ImportError as exc:
        pytest.fail(f"Study pack jobs worker imports are not yet usable: {exc}")
    return types_mod, generation_mod, worker_mod


@pytest.fixture
def db(tmp_path):
    chacha = CharactersRAGDB(str(tmp_path / "study-pack-worker.db"), client_id="study-pack-worker-tests")
    chacha.workspace_store.upsert_workspace("ws-1", "Workspace 1")
    try:
        yield chacha
    finally:
        chacha.close_connection()


@pytest.fixture
def jobs_db_path(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "study-pack-worker-jobs.db"
    monkeypatch.setenv("JOBS_DB_PATH", str(path))
    return path


def _use_worker_databases(monkeypatch, worker, db):
    async def get_notes(user_id):
        assert user_id == 1
        return db

    monkeypatch.setattr(worker, "get_chacha_db_for_user_id", get_notes)
    monkeypatch.setattr(worker, "get_media_db_for_owner", lambda _: SimpleNamespace())


def _bundle(types_mod: Any):
    return types_mod.StudySourceBundle(
        items=[
            types_mod.StudySourceBundleItem(
                source_type="note",
                source_id="note-1",
                label="Slow Start Notes",
                evidence_text="Slow start doubles the congestion window each RTT.",
                locator={"note_id": "note-1"},
            )
        ]
    )


def _request() -> StudyPackCreateJobRequest:
    return StudyPackCreateJobRequest(
        title="TCP Fundamentals",
        workspace_id="ws-1",
        source_items=[StudyPackSourceSelection(source_type="note", source_id="note-1")],
    )


def _generation_result(types_mod: Any):
    return types_mod.StudyPackGenerationResult(
        cards=[
            types_mod.StudyPackCardDraft(
                front="What is TCP slow start?",
                back="It doubles the congestion window each RTT.",
                citations=[
                    types_mod.StudyCitationDraft(
                        source_type="note",
                        source_id="note-1",
                        citation_text="Slow start doubles the congestion window each RTT.",
                        locator={"note_id": "note-1"},
                    )
                ],
            )
        ]
    )


def _fake_job(
    *,
    job_id: int = 1,
    regenerate_from_pack_id: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "title": "TCP Fundamentals",
        "workspace_id": "ws-1",
        "source_items": [{"source_type": "note", "source_id": "note-1"}],
    }
    if regenerate_from_pack_id is not None:
        payload["regenerate_from_pack_id"] = regenerate_from_pack_id
    return {
        "id": job_id,
        "owner_user_id": "1",
        "payload": payload,
    }


@pytest.mark.parametrize("regenerate", [False, True])
async def test_committed_study_job_replays_before_model_or_source_lookup(db, jobs_db_path, monkeypatch, regenerate):
    types_mod, generation, worker = _load_modules()
    original_id = None
    if regenerate:
        deck_id = db.flashcard_store.add_deck("Seed")
        original_id = db.flashcard_store.create_study_pack(
            title="Seed", workspace_id=None, deck_id=deck_id,
            source_bundle_json={"items": []}, generation_options_json={},
        )
    payload = _fake_job(regenerate_from_pack_id=original_id)["payload"]
    if regenerate:
        payload["expected_version"] = 1
    jobs = JobManager(db_path=jobs_db_path, backend="sqlite")
    queued = jobs.create_job(
        domain="study_packs", queue="default", job_type="study_pack_generate", payload=payload, owner_user_id="1",
    )
    job = jobs.acquire_next_job(domain="study_packs", queue="default", lease_seconds=60, worker_id="worker-1")
    assert job["uuid"] == queued["uuid"]

    calls = []

    async def generate(self, *args):
        calls.append(1)
        return _generation_result(types_mod)

    _use_worker_databases(monkeypatch, worker, db)
    monkeypatch.setattr(generation.StudySourceResolver, "resolve", lambda *_: _bundle(types_mod))
    monkeypatch.setattr(generation.StudyPackGenerationService, "generate_validated_cards", generate)
    first = await worker.handle_study_pack_job(job)

    assert jobs.get_job(job["id"])["status"] == "processing"
    assert jobs.release_job(job["id"], worker_id="worker-1", lease_id=job["lease_id"], enforce=True)
    retry = jobs.acquire_next_job(domain="study_packs", queue="default", lease_seconds=60, worker_id="worker-2")
    assert retry["lease_id"] != job["lease_id"] and retry["uuid"] == job["uuid"]

    def unavailable(*args, **kwargs):
        pytest.fail("a committed job must be recovered before generation setup")

    monkeypatch.setattr(worker, "get_media_db_for_owner", unavailable)
    monkeypatch.setattr(own_key_module, "users_own_key_credentials", unavailable)
    monkeypatch.setattr(generation.StudySourceResolver, "resolve", unavailable)
    recovered = await worker.handle_study_pack_job(retry)
    assert recovered == first
    assert jobs.complete_job(
        job["id"], worker_id="worker-2", lease_id=retry["lease_id"], expected_uuid=retry["uuid"], result=recovered,
    )
    assert jobs.get_job(job["id"])["result"] == first
    assert len(calls) == 1
    assert db.execute_query("SELECT COUNT(*) AS n FROM flashcards").fetchone()["n"] == 1
    assert db.execute_query("SELECT COUNT(*) AS n FROM flashcard_citations").fetchone()["n"] == 1
    assert db.execute_query("SELECT COUNT(*) AS n FROM study_pack_job_receipts").fetchone()["n"] == 1
    if regenerate:
        original = db.flashcard_store.get_study_pack(original_id)
        assert original["version"] == 2 and original["superseded_by_pack_id"] == first["pack_id"]


@pytest.mark.parametrize("backend_kind", ["sqlite", "postgresql"])
@pytest.mark.parametrize("regenerate", [False, True])
async def test_concurrent_study_pack_deliveries_publish_one_result(
    request, tmp_path, monkeypatch, backend_kind, regenerate,
):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    types_mod, generation, worker = _load_modules()
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if backend_kind == "postgresql" else None
    )
    store = CharactersRAGDB(tmp_path / "concurrent.db", client_id="1", backend=backend)
    try:
        store.workspace_store.upsert_workspace("ws-1", "Workspace 1")
        original = None
        if regenerate:
            original = store.flashcard_store.create_study_pack(
                title="Original", workspace_id=None, deck_id=None, source_bundle_json=[], generation_options_json={},
            )
        job = _fake_job(regenerate_from_pack_id=original)
        job["uuid"] = "e376a786-cccb-412a-ab18-d0aa9b101a92"
        if regenerate:
            job["payload"]["expected_version"] = 1
        after_generation = threading.Barrier(2, timeout=10)

        async def generate(*args):
            after_generation.wait()
            return _generation_result(types_mod)

        _use_worker_databases(monkeypatch, worker, store)
        monkeypatch.setattr(generation.StudySourceResolver, "resolve", lambda *_: _bundle(types_mod))
        monkeypatch.setattr(generation.StudyPackGenerationService, "generate_validated_cards", generate)

        def deliver():
            return asyncio.run(worker.handle_study_pack_job(job))

        first, second = await asyncio.gather(asyncio.to_thread(deliver), asyncio.to_thread(deliver))
        assert first == second
        assert store.execute_query("SELECT COUNT(*) AS n FROM flashcards").fetchone()["n"] == 1
        assert store.execute_query("SELECT COUNT(*) AS n FROM study_pack_job_receipts").fetchone()["n"] == 1
        assert store.execute_query("SELECT COUNT(*) AS n FROM study_packs").fetchone()["n"] == 1 + regenerate
    finally:
        store.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


async def test_jobs_row_id_reuse_publishes_for_each_uuid(db, monkeypatch):
    types_mod, generation, worker = _load_modules()
    _use_worker_databases(monkeypatch, worker, db)
    monkeypatch.setattr(generation.StudySourceResolver, "resolve", lambda *_: _bundle(types_mod))

    async def generate(*args):
        return _generation_result(types_mod)

    monkeypatch.setattr(generation.StudyPackGenerationService, "generate_validated_cards", generate)
    row = _fake_job()
    old_job = {**row, "uuid": "6ea468b9-c917-46ac-9bc3-af227ff34016"}
    new_job = {**row, "uuid": "4e20557e-8dde-48f8-a617-d3c227e9de88"}
    first = await worker.handle_study_pack_job(old_job)
    second = await worker.handle_study_pack_job(new_job)
    assert first["pack_id"] != second["pack_id"]
    assert await worker.handle_study_pack_job(old_job) == first


async def test_handle_study_pack_job_rolls_back_late_persistence_failures(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    types_mod, generation_mod, worker_mod = _load_modules()
    _use_worker_databases(monkeypatch, worker_mod, db)

    def resolve_in_worker_thread(self, selections):
        scope = get_scope()
        assert scope is not None and scope.user_id == 1 and not scope.is_admin  # nosec B101
        return _bundle(types_mod)

    monkeypatch.setattr(generation_mod.StudySourceResolver, "resolve", resolve_in_worker_thread)

    async def fake_generate_validated_cards(self, resolved_bundle: Any, request: Any):
        return _generation_result(types_mod)

    monkeypatch.setattr(
        generation_mod.StudyPackGenerationService,
        "generate_validated_cards",
        fake_generate_validated_cards,
    )

    original_add_study_pack_cards = db.flashcard_store.add_study_pack_cards

    def fail_membership_insert(study_pack_id: int, flashcard_uuids: list[str]) -> int:
        original_add_study_pack_cards(study_pack_id, flashcard_uuids)
        raise CharactersRAGDBError("membership write failed")

    monkeypatch.setattr(db.flashcard_store, "add_study_pack_cards", fail_membership_insert)

    with pytest.raises(CharactersRAGDBError, match="membership write failed"):
        await worker_mod.handle_study_pack_job(_fake_job())

    deck_names = [deck["name"] for deck in db.flashcard_store.list_decks(include_workspace_items=True)]
    study_packs = db.execute_query("SELECT COUNT(*) AS count FROM study_packs WHERE deleted = 0").fetchone()

    assert "TCP Fundamentals" not in deck_names  # nosec B101
    assert int(study_packs["count"]) == 0  # nosec B101
    assert db.flashcard_store.get_study_pack_job_result("1", "id:1") is None


async def test_handle_study_pack_job_regeneration_supersedes_only_after_successful_commit(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    types_mod, generation_mod, worker_mod = _load_modules()
    original_deck_id = db.flashcard_store.add_deck("TCP Fundamentals Original", workspace_id="ws-1")
    original_pack_id = db.flashcard_store.create_study_pack(
        title="TCP Fundamentals Original",
        workspace_id="ws-1",
        deck_id=original_deck_id,
        source_bundle_json={"items": [{"source_type": "note", "source_id": "note-seed"}]},
        generation_options_json={"deck_mode": "new"},
    )

    _use_worker_databases(monkeypatch, worker_mod, db)
    monkeypatch.setattr(generation_mod.StudySourceResolver, "resolve", lambda self, selections: _bundle(types_mod))

    async def fake_generate_validated_cards(self, resolved_bundle: Any, request: Any):
        return _generation_result(types_mod)

    monkeypatch.setattr(
        generation_mod.StudyPackGenerationService,
        "generate_validated_cards",
        fake_generate_validated_cards,
    )

    original_persist = generation_mod.FlashcardProvenanceStore.persist_flashcard_citations
    failure_state = {"should_fail": True}

    def fail_once(self, flashcard_uuid: str, citations: list[dict[str, Any]]) -> dict[str, Any]:
        if failure_state["should_fail"]:
            raise CharactersRAGDBError("citation persistence failed")
        return original_persist(self, flashcard_uuid, citations)

    monkeypatch.setattr(generation_mod.FlashcardProvenanceStore, "persist_flashcard_citations", fail_once)

    with pytest.raises(CharactersRAGDBError, match="citation persistence failed"):
        await worker_mod.handle_study_pack_job(
            _fake_job(job_id=2, regenerate_from_pack_id=original_pack_id)
        )

    failed_original_row = db.execute_query(
        "SELECT status, superseded_by_pack_id FROM study_packs WHERE id = ?",
        (original_pack_id,),
    ).fetchone()

    assert db.flashcard_store.get_study_pack_job_result("1", "id:2") is None
    assert failed_original_row["status"] == "active"  # nosec B101
    assert failed_original_row["superseded_by_pack_id"] is None  # nosec B101

    failure_state["should_fail"] = False
    result = await worker_mod.handle_study_pack_job(
        _fake_job(job_id=2, regenerate_from_pack_id=original_pack_id)
    )

    original_row = db.execute_query(
        "SELECT status, superseded_by_pack_id FROM study_packs WHERE id = ?",
        (original_pack_id,),
    ).fetchone()

    assert int(result["pack_id"]) > 0  # nosec B101
    assert original_row["status"] == "superseded"  # nosec B101
    assert int(original_row["superseded_by_pack_id"]) == int(result["pack_id"])  # nosec B101


@pytest.mark.parametrize("repair_succeeds", [True, False])
async def test_worker_finishes_only_after_citation_validation(
    db: CharactersRAGDB,
    jobs_db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    repair_succeeds: bool,
):
    types_mod, generation_mod, worker_mod = _load_modules()
    jm = JobManager(db_path=jobs_db_path, backend="sqlite")
    job = jm.create_job(
        domain="study_packs", queue="default", job_type="study_pack_generate",
        payload=_request().model_dump(), owner_user_id="1", max_retries=2,
    )
    job_id = int(job["id"])
    sdk = WorkerSDK(jm, WorkerConfig(domain="study_packs", queue="default", worker_id="citation-test"))
    resolved = _bundle(types_mod)
    calls = []

    async def generate(**kwargs):
        running = jm.get_job(job_id)
        assert running is not None and not running.get("result")  # nosec B101
        assert db.flashcard_store.get_study_pack(1) is None  # nosec B101
        calls.append(kwargs)
        if kwargs["system_message"].startswith("Verify each flashcard"):
            return {"content": '{"supported":[true]}'}
        quote = resolved.items[0].evidence_text if repair_succeeds and len(calls) == 2 else "Invented quote."
        return {"content": json.dumps({"cards": [{
            "front": "What is slow start?",
            "back": "It doubles the congestion window each RTT.",
            "citations": [{"source_type": "note", "source_id": "note-1", "citation_text": quote}],
        }]})}

    async def handler(job_row):
        try:
            return await worker_mod.handle_study_pack_job(job_row)
        finally:
            sdk.stop()

    _use_worker_databases(monkeypatch, worker_mod, db)
    monkeypatch.setattr(generation_mod.StudySourceResolver, "resolve", lambda *_: resolved)
    monkeypatch.setattr(generation_mod, "perform_chat_api_call_async", generate)
    await asyncio.wait_for(sdk.run(handler=handler), timeout=10)

    stored = jm.get_job(job_id)
    assert stored is not None  # nosec B101
    assert len(calls) == (3 if repair_succeeds else 2)  # nosec B101
    if repair_succeeds:
        assert stored["status"] == "completed"  # nosec B101
        pack = db.flashcard_store.get_study_pack(stored["result"]["pack_id"])
        assert pack is not None and pack["deck_id"] == stored["result"]["deck_id"]  # nosec B101
    else:
        assert stored["status"] == "failed"  # nosec B101
        assert stored["error_code"] == "study_pack_invalid_citations"  # nosec B101
        assert not stored.get("result")  # nosec B101
        assert db.flashcard_store.get_study_pack(1) is None  # nosec B101


async def test_worker_sdk_cancellation_marks_study_pack_job_cancelled_without_running_handler(
    jobs_db_path: Path,
):
    _types_mod, _generation_mod, worker_mod = _load_modules()
    jm = JobManager(db_path=jobs_db_path)
    job = jm.create_job(
        domain="study_packs",
        queue="default",
        job_type="study_pack_generate",
        payload=_request().model_dump(),
        owner_user_id="1",
        priority=5,
        max_retries=2,
    )

    cfg = WorkerConfig(
        domain="study_packs",
        queue="default",
        worker_id="study-pack-worker-test",
        lease_seconds=5,
        renew_threshold_seconds=1,
        renew_jitter_seconds=0,
    )
    sdk = WorkerSDK(jm, cfg)

    async def handler(job_row: dict[str, Any]):
        pytest.fail("Study-pack handler should not run when cancel_check returns true")

    cancel_check_started = asyncio.Event()

    async def cancel_check(job_row: dict[str, Any]) -> bool:
        cancel_check_started.set()
        jm.cancel_job(int(job_row["id"]), reason="requested")
        return await worker_mod._should_cancel(job_row, job_manager=jm)

    task = asyncio.create_task(sdk.run(handler=handler, cancel_check=cancel_check))
    await asyncio.wait_for(cancel_check_started.wait(), timeout=1)
    sdk.stop()
    task.cancel()
    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)

    stored = jm.get_job(int(job["id"]))

    assert stored is not None  # nosec B101
    assert stored["status"] == "cancelled"  # nosec B101


async def test_worker_closes_note_db_when_media_lookup_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    _types_mod, _generation_mod, worker_mod = _load_modules()

    class FakeNoteDb:
        def __init__(self) -> None:
            self.closed = False
            self.flashcard_store = SimpleNamespace(get_study_pack_job_result=lambda *_: None)

        def close_connection(self) -> None:
            self.closed = True

    note_db = FakeNoteDb()

    async def fake_get_chacha_db_for_user_id(user_id: int):
        assert user_id == 1  # nosec B101
        return note_db

    def fake_get_media_db_for_owner(user_id: int):
        assert user_id == 1  # nosec B101
        raise RuntimeError("media lookup failed")

    monkeypatch.setattr(worker_mod, "get_chacha_db_for_user_id", fake_get_chacha_db_for_user_id)
    monkeypatch.setattr(worker_mod, "get_media_db_for_owner", fake_get_media_db_for_owner)

    with pytest.raises(RuntimeError, match="media lookup failed"):
        await worker_mod.handle_study_pack_job(_fake_job())

    assert note_db.closed is True  # nosec B101


async def test_handle_study_pack_job_resolves_default_provider_and_model(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    types_mod, generation_mod, worker_mod = _load_modules()
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("DEFAULT_MODEL_OPENAI", "gpt-default-study-pack")
    _use_worker_databases(monkeypatch, worker_mod, db)

    captured: dict[str, Any] = {}

    async def fake_create_job_result(
        self,
        request: Any,
        *,
        owner_id: str,
        job_key: str,
        regenerate_from_pack_id: int | None = None,
        expected_regenerate_version: int | None = None,
    ):
        captured["provider"] = self.provider
        captured["model"] = self.model
        captured["expected_regenerate_version"] = expected_regenerate_version
        return {"pack_id": 11, "deck_id": 22, "deck_name": "TCP Fundamentals"}

    monkeypatch.setattr(generation_mod.StudyPackGenerationService, "create_job_result", fake_create_job_result)

    result = await worker_mod.handle_study_pack_job(_fake_job())

    assert captured["provider"] == "openai"  # nosec B101
    assert captured["model"] == "gpt-default-study-pack"  # nosec B101
    assert captured["expected_regenerate_version"] is None  # nosec B101
    assert int(result["pack_id"]) == 11  # nosec B101
