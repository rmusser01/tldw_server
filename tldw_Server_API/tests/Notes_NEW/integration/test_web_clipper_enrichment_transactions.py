"""Mounted clip enrichment preserves note bytes and both native product stores."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_rate_limiter_dep
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import try_get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.jobs_deps import try_get_job_manager
from tldw_Server_API.app.api.v1.endpoints import web_clipper
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendType,
    CharactersRAGDB,
    CharactersRAGDBError,
    InputError,
)
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2 import server_origin
from tldw_Server_API.tests.Sync.notes_organization_test_support import build_ready_notes_sync_stack

pytestmark = pytest.mark.integration
ROOT = "/api/v1/web-clipper"
START = "<!-- web-clipper-enrichment:start -->"
END = "<!-- web-clipper-enrichment:end -->"


class Allowed:
    async def check_user_rate_limit(self, *_args, **_kwargs):
        return True, {}


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def stores(request, tmp_path, monkeypatch):
    pools, handles = [], []
    config = request.getfixturevalue("pg_database_config") if request.param == "postgres" else None
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(server_origin, "get_active_server_origin_sync_service_for_user", lambda _: None)

    def backend():
        if config is None:
            return None
        result = DatabaseBackendFactory.create_backend(config)
        pools.append(result.get_pool())
        return result

    def open_db(owner="1"):
        db = CharactersRAGDB(tmp_path / f"notes-{owner}.sqlite", client_id=owner, backend=backend())
        handles.append(db)
        return db

    def ready(db):
        sync_db = SyncDatabase(backend=backend()) if config else None
        _, store, service = build_ready_notes_sync_stack(tmp_path, user_id="1", notes_db=db, sync_db=sync_db)
        monkeypatch.setattr(server_origin, "get_active_server_origin_sync_service_for_user", lambda _: service)
        return store

    yield open_db, ready
    for db in handles:
        db.close_all_connections()
    for pool in pools:
        pool.close_all()


@contextmanager
def mounted(db):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(web_clipper.router, prefix=ROOT)
    app.dependency_overrides[get_request_user] = lambda: User(
        id=int(db.client_id), username="tester", email="t@example.org", is_active=True
    )
    app.dependency_overrides[get_rate_limiter_dep] = Allowed
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[try_get_media_db_for_user] = lambda: None
    app.dependency_overrides[try_get_job_manager] = lambda: None
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def capture(client, clip="article", title="Story", source_url="https://example.org/story"):
    response = client.post(
        f"{ROOT}/save",
        json={
            "clip_id": clip,
            "clip_type": "article",
            "source_url": source_url,
            "source_title": title,
            "destination_mode": "note",
            "note": {"title": title, "comment": "First paragraph.\n\nSecond paragraph."},
            "content": {"visible_body": "Author body."},
        },
    )
    assert response.status_code == 200, response.text  # nosec B101
    return response.json()["note"]


def deliver(client, version, summary, kind="ocr", clip="article", status="complete"):
    return client.post(
        f"{ROOT}/{clip}/enrichments",
        json={
            "clip_id": clip,
            "enrichment_type": kind,
            "source_note_version": version,
            "status": status,
            "inline_summary": summary,
            "structured_payload": {"extracted": summary or kind},
        },
    )


def state(client, clip="article"):
    response = client.get(f"{ROOT}/{clip}")
    assert response.status_code == 200, response.text  # nosec B101
    return response.json()["analysis"]


def fail_sidecar(db, install):
    with db.transaction() as conn:
        if db.backend_type == BackendType.POSTGRESQL:
            if install:
                conn.execute(
                    "CREATE FUNCTION stop_clip_update() RETURNS trigger LANGUAGE plpgsql AS $$ "
                    "BEGIN RAISE EXCEPTION 'sidecar unavailable'; END $$"
                )
                conn.execute(
                    "CREATE TRIGGER stop_clip_update BEFORE UPDATE OF analysis_json ON note_clipper_documents "
                    "FOR EACH ROW EXECUTE FUNCTION stop_clip_update()"
                )
            else:
                conn.execute("DROP TRIGGER stop_clip_update ON note_clipper_documents")
        elif install:
            conn.execute(
                "CREATE TRIGGER stop_clip_update BEFORE UPDATE OF analysis_json ON note_clipper_documents "
                "BEGIN SELECT RAISE(ABORT,'sidecar unavailable'); END"
            )
        else:
            conn.execute("DROP TRIGGER stop_clip_update")


@pytest.mark.parametrize("sync", [False, True])
def test_sidecar_failure_rolls_back_note_and_retry_reuses_one_delivery(stores, sync):
    open_db, ready = stores
    db = open_db()
    sync_store = ready(db) if sync else None
    with mounted(db) as client:
        saved = capture(client)
        before = db.get_note_by_id(saved["id"])
        fail_sidecar(db, True)
        result = deliver(client, saved["version"], "A summary")
        assert result.status_code >= 500, result.text  # nosec B101
        after = db.get_note_by_id(saved["id"])
        assert (after["content"], after["version"], state(client)) == (before["content"], before["version"], {})  # nosec B101
        fail_sidecar(db, False)
        retry = deliver(client, saved["version"], "A summary")
        assert retry.status_code == 200 and retry.json()["inline_applied"]  # nosec B101
        again = deliver(client, saved["version"], "A summary")
        assert again.json() == retry.json()  # nosec B101
        saved_note = db.get_note_by_id(saved["id"])
        assert saved_note["content"].count(START) == 1 and saved_note["version"] == before["version"] + 1  # nosec B101
        assert state(client)["ocr"]["structured_payload"] == {"extracted": "A summary"}  # nosec B101
        if sync_store:
            dataset = sync_store.list_datasets_for_user("1")[0]
            events = [
                e
                for e in sync_store.list_envelopes_after(dataset.dataset_id, 0, limit=50)
                if e.routing_metadata.get("source") == "web-clipper-enrichment"
            ]
            assert len(events) == 1 and events[0].apply_status == "applied"  # nosec B101


def test_exact_user_text_outside_machine_section_and_stale_slot_history(stores):
    open_db, _ = stores
    db = open_db()
    with mounted(db) as client:
        saved = capture(client)
        orig = db.get_note_by_id(saved["id"])
        prefix = "  Preface.\r\n\r\n" + orig["content"].replace("Source:", "My introduction.\n\nSource:") + "  \r\n"
        db.update_note(saved["id"], {"content": prefix}, expected_version=orig["version"])
        first = deliver(client, orig["version"] + 1, "First", "ocr")
        assert first.json()["inline_applied"]  # nosec B101
        content = db.get_note_by_id(saved["id"])["content"]
        assert content.startswith(prefix) and content.count(START) == content.count(END) == 1  # nosec B101
        suffix = "\n\n  My unchanged footnote. \n\n"
        before, rest = content.split(START)
        _, after = rest.split(END)
        note = db.get_note_by_id(saved["id"])
        db.update_note(saved["id"], {"content": content + suffix}, expected_version=note["version"])
        v = note["version"] + 1
        later = deliver(client, v, "New OCR", "ocr")
        assert later.json()["inline_applied"]  # nosec B101
        final = db.get_note_by_id(saved["id"])
        assert final["content"].split(START)[0] == before and final["content"].split(END)[1] == after + suffix  # nosec B101
        stale = deliver(client, v - 1, "Delayed OCR", "ocr")
        assert stale.json()["conflict_reason"] == "source_note_version_mismatch"  # nosec B101
        slot = state(client)["ocr"]
        assert slot["inline_summary"] == "New OCR" and "Delayed OCR" in str(slot["last_conflict"])  # nosec B101
        assert db.get_note_by_id(saved["id"])["content"] == final["content"]  # nosec B101


def test_stale_structured_evidence_does_not_appear_in_later_inline_summary(stores):
    open_db, _ = stores
    db = open_db()
    with mounted(db) as client:
        saved = capture(client)
        db.update_note(saved["id"], {"content": "User revision."}, expected_version=saved["version"])
        assert deliver(client, saved["version"], "obsolete").json()["conflict_reason"] == "source_note_version_mismatch"  # nosec B101
        assert deliver(client, saved["version"] + 1, "valid", "vlm").json()["inline_applied"]  # nosec B101
        assert "obsolete" not in db.get_note_by_id(saved["id"])["content"]  # nosec B101
        assert state(client)["ocr"]["structured_payload"] == {"extracted": "obsolete"}  # nosec B101


def test_interleaved_native_deliveries_keep_each_type_and_private_owner(stores, monkeypatch):
    open_db, _ = stores
    a, b, foreign = open_db(), open_db(), open_db("2")
    read, attempted, release = Event(), Event(), Event()
    with mounted(a) as first, mounted(b) as second, mounted(foreign) as other:
        capture(first)
        capture(other, title="Other owner")
        original = a.note_clipper_store._fetch_note_clipper_document_row

        def hold_first(*args, **kwargs):
            record = original(*args, **kwargs)
            if not read.is_set():
                read.set()
                if not release.wait(10):
                    raise TimeoutError("first delivery did not resume")
            return record

        monkeypatch.setattr(a.note_clipper_store, "_fetch_note_clipper_document_row", hold_first)

        def vlm():
            attempted.set()
            return deliver(second, 1, None, "vlm", status="running")

        with ThreadPoolExecutor(2) as pool:
            one = pool.submit(deliver, first, 1, None, "ocr", "article", "running")
            assert read.wait(5)  # nosec B101
            two = pool.submit(vlm)
            assert attempted.wait(5)  # nosec B101
            # SQLite and PG block the second writer once the first holds the product lock.
            from concurrent.futures import wait

            wait([two], timeout=0.3)
            release.set()
            assert [f.result(timeout=12).status_code for f in (one, two)] == [200, 200]  # nosec B101
        assert set(state(first)) == {"ocr", "vlm"}  # nosec B101
        assert state(other) == {}  # nosec B101


@pytest.mark.parametrize("sync", [False, True])
def test_recapture_finalization_preserves_a_racing_callback(stores, monkeypatch, sync):
    from concurrent.futures import wait

    open_db, ready = stores
    saving, callback = open_db(), open_db()
    if sync:
        ready(saving)
    paused, started, release = Event(), Event(), Event()
    # Sync finalizes through the sidecar row; a local save records its outcome separately.
    finalizer = "upsert_note_clipper_document" if sync else "record_note_clipper_save_outcome"
    original = getattr(saving.note_clipper_store, finalizer)
    with mounted(saving) as page, mounted(callback) as worker:
        capture(page)

        def pause_final(**kwargs):
            if (
                kwargs.get("source_title", "Refreshed") == "Refreshed"
                and "last_save_status" in kwargs["content_budget"]
                and not paused.is_set()
            ):
                paused.set()
                if not release.wait(10):
                    raise TimeoutError("capture did not resume")
            return original(**kwargs)

        monkeypatch.setattr(saving.note_clipper_store, finalizer, pause_final)

        def finish_worker():
            started.set()
            return deliver(worker, 2, None, "vlm", status="running")

        with ThreadPoolExecutor(2) as pool:
            save = pool.submit(capture, page, "article", "Refreshed")
            assert paused.wait(5)  # nosec B101
            apply = pool.submit(finish_worker)
            assert started.wait(5)  # nosec B101
            wait([apply], timeout=0.3)
            release.set()
            assert save.result(timeout=12)["title"] == "Refreshed"  # nosec B101
            assert apply.result(timeout=12).status_code == 200  # nosec B101
        assert state(page)["vlm"]["structured_payload"] == {"extracted": "vlm"}  # nosec B101


def test_future_delivery_can_apply_after_user_reaches_its_source_version(stores):
    db = stores[0]()
    with mounted(db) as client:
        saved = capture(client)
        early = deliver(client, saved["version"] + 1, "future")
        assert early.json()["conflict_reason"] == "source_note_version_mismatch"  # nosec B101
        db.update_note(saved["id"], {"content": "New source bytes."}, expected_version=saved["version"])
        result = deliver(client, saved["version"] + 1, "future")
        assert result.json()["inline_applied"]  # nosec B101
        assert db.get_note_by_id(saved["id"])["content"].startswith("New source bytes.")  # nosec B101


def test_caller_can_commit_unrelated_work_after_failed_enrichment(stores):
    from tldw_Server_API.app.core.WebClipper.schemas import WebClipperEnrichmentPayload
    from tldw_Server_API.app.core.WebClipper.service import WebClipperService

    open_db, _ = stores
    db = open_db()
    with mounted(db) as client:
        saved = capture(client)
    fail_sidecar(db, True)

    def enrich():
        WebClipperService(db, 1).persist_enrichment(
            "article",
            WebClipperEnrichmentPayload(
                clip_id="article",
                enrichment_type="ocr",
                status="complete",
                source_note_version=1,
                inline_summary="atomic",
            ),
        )

    # Inside an ordinary transaction the enrichment is refused without settling the caller's work.
    with db.transaction():
        db.add_note("Before", "kept", note_id="before")
        with pytest.raises(InputError, match="Keyword publication requires a fresh"):
            enrich()
        db.add_note("After", "kept", note_id="after")
    # On its own, a failed sidecar write takes the note edit down with it.
    with pytest.raises(CharactersRAGDBError, match="Local WebClipper database write failed"):
        enrich()
    visible = open_db()
    assert visible.get_note_by_id("before") and visible.get_note_by_id("after")  # nosec B101
    assert visible.get_note_by_id(saved["id"])["version"] == 1  # nosec B101


def test_ready_sync_authored_text_and_partial_sync_rejection(stores, monkeypatch):
    from dataclasses import replace

    from tldw_Server_API.app.core.Notes.organization_capture import capture_note_upsert
    from tldw_Server_API.app.core.Sync.v2.notes_organization_coordinator import NotesOrganizationCoordinator

    db = stores[0]()
    store = stores[1](db)
    sync = server_origin.get_active_server_origin_sync_service_for_user("1")
    with mounted(db) as client:
        saved = capture(client)
        authored = "  First.\r\n\r\nSecond.  \n\nSource: arbitrary authored block\n\nLast. \n\n"
        coordinator = NotesOrganizationCoordinator(service=sync, note_db=db, user_id="1")
        capture_note_upsert(
            coordinator, note_id=saved["id"], title="Story", content=authored, source="notes-api", expected_version=1
        )
        dataset = store.list_datasets_for_user("1")[0]
        partial = replace(dataset, domains=[d for d in dataset.domains if d != "notes.folder_link"])
        with monkeypatch.context() as local:
            local.setattr(store, "list_datasets_for_user", lambda _: [partial])
            result = deliver(client, 2, "test")
            assert result.status_code in {409, 503}  # nosec B101
            assert db.get_note_by_id(saved["id"])["content"] == authored and state(client) == {}  # nosec B101
        assert deliver(client, 2, "test").json()["inline_applied"]  # nosec B101
        assert db.get_note_by_id(saved["id"])["content"].startswith(authored)  # nosec B101


@pytest.mark.parametrize("sync", [False, True])
def test_same_source_complete_deliveries_keep_the_losing_evidence(stores, monkeypatch, sync):
    from concurrent.futures import wait
    from threading import Barrier

    from tldw_Server_API.app.core.Sync.v2.notes_organization_coordinator import NotesOrganizationCoordinator

    open_db, ready = stores
    one, two = open_db(), open_db()
    sync_store = ready(one) if sync else None
    read, release, started = Event(), Event(), Event()
    barrier = Barrier(2)
    with mounted(one) as first, mounted(two) as second:
        saved = capture(first)
        if sync:
            original = NotesOrganizationCoordinator.capture

            def planned(obj, *args, **kwargs):
                if kwargs.get("source") == "web-clipper-enrichment":
                    barrier.wait(timeout=10)
                return original(obj, *args, **kwargs)

            monkeypatch.setattr(NotesOrganizationCoordinator, "capture", planned)
        else:
            original = one.note_clipper_store._fetch_note_clipper_document_row

            def hold(*args, **kwargs):
                row = original(*args, **kwargs)
                if not read.is_set():
                    read.set()
                    assert release.wait(10)  # nosec B101
                return row

            monkeypatch.setattr(one.note_clipper_store, "_fetch_note_clipper_document_row", hold)

        def submit_other():
            started.set()
            return deliver(second, 1, "Observed drawing", "vlm")

        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(deliver, first, 1, "Extracted words", "ocr")
            if not sync:
                assert read.wait(5)  # nosec B101
            b = pool.submit(submit_other)
            if not sync:
                assert started.wait(5)  # nosec B101
                wait([b], timeout=0.3)
                release.set()
            results = [f.result(timeout=20) for f in [a, b]]
        assert [r.status_code for r in results] == [200, 200], [r.text for r in results]  # nosec B101
        body = [r.json() for r in results]
        (won,) = [r for r in body if r["inline_applied"]]
        (lost,) = [r for r in body if not r["inline_applied"]]
        assert lost["conflict_reason"] == "source_note_version_mismatch"  # nosec B101
        note = one.get_note_by_id(saved["id"])
        assert (
            note["version"] == 2
            and won["inline_summary"] in note["content"]
            and lost["inline_summary"] not in note["content"]
        )  # nosec B101
        analysis = state(first)
        assert {k: v["structured_payload"]["extracted"] for k, v in analysis.items()} == {
            "ocr": "Extracted words",
            "vlm": "Observed drawing",
        }  # nosec B101
        if sync_store:
            dataset = sync_store.list_datasets_for_user("1")[0]
            history = [
                e
                for e in sync_store.list_envelopes_after(dataset.dataset_id, 0, limit=30)
                if e.routing_metadata.get("source") == "web-clipper-enrichment"
            ]
            assert len(history) == 1 and history[0].apply_status == "applied"  # nosec B101


@pytest.mark.parametrize("legacy_visible", [False, True])
def test_only_verified_legacy_summary_is_adopted_and_fenced_examples_survive(stores, legacy_visible):
    db = stores[0]()
    with mounted(db) as client:
        saved = capture(client)
        doc = db.note_clipper_store.get_note_clipper_document_by_clip_id("article")
        example = f"  User Markdown\r\n\r\n```html\r\n{START}\r\n## Web Clipper Analysis\r\n\r\n### OCR\r\n\r\nold OCR\r\n{END}\r\n```\r\n\r\n"
        old = f"{START}\n## Web Clipper Analysis\n\n### OCR\n\nold OCR\n{END}"
        base = example + "Body."
        initial = base + ("\n\n" + old if legacy_visible else "")
        db.update_note(saved["id"], {"content": initial}, expected_version=1)
        db.note_clipper_store.upsert_note_clipper_document(
            clip_id="article",
            note_id=saved["id"],
            clip_type="article",
            source_url=doc["source_url"],
            source_title=doc["source_title"],
            capture_metadata=doc["capture_metadata_json"],
            enrichments={
                "ocr": {
                    "status": "complete",
                    "inline_summary": "old OCR",
                    "source_note_version": 1,
                    "structured_payload": {"text": "old"},
                }
            },
            source_note_version=2,
        )
        assert deliver(client, 2, "new VLM", "vlm").json()["inline_applied"]  # nosec B101
        updated = db.get_note_by_id(saved["id"])
        assert updated["content"].startswith(base)  # nosec B101
        real = updated["content"][len(base) :]
        assert real.count(START) == real.count(END) == 1 and ("old OCR" in real) == legacy_visible  # nosec B101
        assert deliver(client, 3, "new OCR", "ocr").json()["inline_applied"]  # nosec B101
        again = db.get_note_by_id(saved["id"])["content"]
        assert again.startswith(base) and again[len(base) :].count(START) == 1  # nosec B101


def test_unguarded_sync_retry_cannot_publish_half_the_clip(stores):
    from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
    from tldw_Server_API.app.core.Sync.v2.server_origin_batch import materialize_accepted_mutation_group

    db = stores[0]()
    store = stores[1](db)
    service = server_origin.get_active_server_origin_sync_service_for_user("1")
    with mounted(db) as client:
        saved = capture(client)
        fail_sidecar(db, True)
        assert deliver(client, 1, "retry").status_code >= 500  # nosec B101
        fail_sidecar(db, False)
        ds = store.list_datasets_for_user("1")[0]
        members = [
            e
            for e in store.list_envelopes_after(ds.dataset_id, 0, limit=30)
            if e.routing_metadata.get("source") == "web-clipper-enrichment"
        ]
        assert len(members) == 1  # nosec B101
        with pytest.raises((ValueError, SyncStoreError)):
            materialize_accepted_mutation_group(service=service, dataset=ds, envelopes=members)
        assert db.get_note_by_id(saved["id"])["version"] == 1 and state(client) == {}  # nosec B101
        assert deliver(client, 1, "retry").json()["inline_applied"]  # nosec B101


def test_competing_governed_user_edit_retains_evidence_and_only_user_text(stores, monkeypatch):
    from tldw_Server_API.app.core.Notes.organization_capture import capture_note_upsert
    from tldw_Server_API.app.core.Sync.v2.notes_organization_coordinator import NotesOrganizationCoordinator

    db = stores[0]()
    store = stores[1](db)
    sync = server_origin.get_active_server_origin_sync_service_for_user("1")
    owner = NotesOrganizationCoordinator(service=sync, note_db=db, user_id="1")
    original = NotesOrganizationCoordinator.capture
    authored = "User won the edit.\n\n  All whitespace stays. \n"
    with mounted(db) as client:
        saved = capture(client)

        def user_first(coordinator, *args, **kwargs):
            if kwargs.get("source") == "web-clipper-enrichment":
                capture_note_upsert(
                    owner, note_id=saved["id"], title="Story", content=authored, expected_version=1, source="notes-api"
                )
            return original(coordinator, *args, **kwargs)

        monkeypatch.setattr(NotesOrganizationCoordinator, "capture", user_first)
        result = deliver(client, 1, "Stale OCR")
        assert result.status_code == 200 and result.json()["conflict_reason"] == "source_note_version_mismatch", (
            result.text
        )  # nosec B101
        assert db.get_note_by_id(saved["id"])["content"] == authored  # nosec B101
        assert state(client)["ocr"]["structured_payload"] == {"extracted": "Stale OCR"}  # nosec B101
        ds = store.list_datasets_for_user("1")[0]
        assert not any(e.apply_status == "failed" for e in store.list_envelopes_after(ds.dataset_id, 0, limit=30))  # nosec B101


def test_retry_after_product_commit_repairs_sync_checkpoint_without_another_note_edit(stores, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
    from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store

    db = stores[0]()
    store = stores[1](db)
    with mounted(db) as client:
        saved = capture(client)
        original = SyncV2Store.upsert_object_state

        def fail_checkpoint(instance, object_state):
            if object_state.domain == "notes.note" and object_state.object_id == saved["id"]:
                raise SyncStoreError("checkpoint interrupted")
            return original(instance, object_state)

        with monkeypatch.context() as patch:
            patch.setattr(SyncV2Store, "upsert_object_state", fail_checkpoint)
            result = deliver(client, 1, "Checkpointed")
            assert result.status_code >= 500, result.text  # nosec B101
        before = db.get_note_by_id(saved["id"])
        assert before["version"] == 2 and state(client)["ocr"]["inline_summary"] == "Checkpointed"  # nosec B101
        retry = deliver(client, 1, "Checkpointed")
        assert retry.json()["inline_applied"] and db.get_note_by_id(saved["id"])["version"] == 2  # nosec B101
        ds = store.list_datasets_for_user("1")[0]
        members = [
            e
            for e in store.list_envelopes_after(ds.dataset_id, 0, limit=30)
            if e.routing_metadata.get("source") == "web-clipper-enrichment"
        ]
        assert len(members) == 1 and members[0].apply_status == "applied"  # nosec B101


@pytest.mark.parametrize("copy_position", ["before", "after", "legacy"])
def test_unfenced_user_copies_are_never_chosen_as_the_owned_section(stores, copy_position):
    db = stores[0]()
    block = f"{START}\n## Web Clipper Analysis\n\n### OCR\n\nfirst OCR\n{END}"
    copied = "The copied analysis is part of my note:\n" + block + "\nEnd of my own copy.\n"
    with mounted(db) as client:
        saved = capture(client)
        authored = copied if copy_position == "before" else "My opening paragraph."
        if copy_position == "legacy":
            authored = copied + "\n" + copied
        db.update_note(saved["id"], {"content": authored}, expected_version=1)
        if copy_position == "legacy":
            document = db.note_clipper_store.get_note_clipper_document_by_clip_id("article")
            db.note_clipper_store.upsert_note_clipper_document(
                clip_id="article",
                note_id=saved["id"],
                clip_type="article",
                source_url=document["source_url"],
                enrichments={"ocr": {"status": "complete", "inline_summary": "first OCR", "source_note_version": 1}},
                source_note_version=2,
            )
        else:
            assert deliver(client, 2, "first OCR").json()["inline_applied"]  # nosec B101
        note = db.get_note_by_id(saved["id"])
        if copy_position == "after":
            db.update_note(saved["id"], {"content": note["content"] + "\n" + copied}, expected_version=note["version"])
            note = db.get_note_by_id(saved["id"])
        assert deliver(client, note["version"], "new vision", "vlm").json()["inline_applied"]  # nosec B101
        updated = db.get_note_by_id(saved["id"])
        if copy_position == "after":
            assert updated["content"].endswith(copied)  # nosec B101
        else:
            assert updated["content"].startswith(authored)  # nosec B101
        blocks = updated["content"].count(START)
        assert blocks == (3 if copy_position == "legacy" else 2)  # nosec B101
        assert deliver(client, updated["version"], "later OCR").json()["inline_applied"]  # nosec B101
        final = db.get_note_by_id(saved["id"])["content"]
        assert final.count(START) == blocks and final.count("later OCR") == 1  # nosec B101
        assert final.endswith(copied) if copy_position == "after" else final.startswith(authored)  # nosec B101


def test_rejected_same_kind_evidence_cannot_strand_a_previously_accepted_sync_group(stores):
    db = stores[0]()
    sync = stores[1](db)
    with mounted(db) as client:
        saved = capture(client)
        fail_sidecar(db, True)
        assert deliver(client, 1, "winning OCR").status_code >= 500  # nosec B101
        fail_sidecar(db, False)
        competing = deliver(client, 1, "competing OCR")
        assert competing.status_code == 200 and competing.json()["conflict_reason"] == "source_note_version_mismatch"  # nosec B101
        retry = deliver(client, 1, "winning OCR")
        assert retry.json()["inline_applied"], retry.text  # nosec B101
        note = db.get_note_by_id(saved["id"])
        assert note["version"] == 2 and "winning OCR" in note["content"] and "competing OCR" not in note["content"]  # nosec B101
        slot = state(client)["ocr"]
        assert slot["inline_summary"] == "winning OCR" and slot["last_conflict"]["inline_summary"] == "competing OCR"  # nosec B101
        ds = sync.list_datasets_for_user("1")[0]
        assert all(e.apply_status == "applied" for e in sync.list_envelopes_after(ds.dataset_id, 0, limit=30))  # nosec B101


@pytest.mark.parametrize("sync", [False, True])
def test_unchanged_inline_summary_updates_structured_source_without_new_note_revision(stores, sync):
    db = stores[0]()
    ledger = stores[1](db) if sync else None
    with mounted(db) as client:
        saved = capture(client)
        assert deliver(client, 1, "same summary").json()["inline_applied"]  # nosec B101
        result = deliver(client, 2, "same summary")
        assert result.json()["inline_applied"] and result.json()["source_note_version"] == 2, result.text  # nosec B101
        assert deliver(client, 2, "same summary").json() == result.json()  # nosec B101
        assert state(client)["ocr"]["source_note_version"] == 2 and db.get_note_by_id(saved["id"])["version"] == 2  # nosec B101
        if ledger:
            ds = ledger.list_datasets_for_user("1")[0]
            assert (
                len(
                    [
                        e
                        for e in ledger.list_envelopes_after(ds.dataset_id, 0, limit=30)
                        if e.routing_metadata.get("source") == "web-clipper-enrichment"
                    ]
                )
                == 1
            )  # nosec B101


@pytest.mark.parametrize("sync", [False, True])
def test_capture_finalization_keeps_the_source_from_a_newer_save(stores, monkeypatch, sync):
    from tldw_Server_API.app.core.WebClipper.service import WebClipperService

    db, other = stores[0](), stores[0]()
    if sync:
        stores[1](db)
    latest_url = "https://example.org/updated-source"
    original = WebClipperService._persist_attachments
    with mounted(db) as original_client, mounted(other) as later_client:

        def newer_capture(service, **kwargs):
            if service.db is db:
                capture(later_client, source_url=latest_url)
            return original(service, **kwargs)

        monkeypatch.setattr(WebClipperService, "_persist_attachments", newer_capture)
        saved = capture(original_client)
        latest_note = db.get_note_by_id(saved["id"])
        assert latest_url in latest_note["content"]  # nosec B101
        assert db.note_clipper_store.get_note_clipper_document_by_clip_id("article")["source_url"] == latest_url  # nosec B101
