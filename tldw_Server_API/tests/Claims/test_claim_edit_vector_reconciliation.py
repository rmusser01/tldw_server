"""Durable edit delivery with native Media/Chroma and a controlled embedding provider."""

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Claims_Extraction.claims_embeddings import claim_embedding_id
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as chroma
from tldw_Server_API.tests.DB_Management.test_claim_cluster_rebuild_snapshot import seed
from tldw_Server_API.tests.helpers.embedding_policy import (
    DENIAL_CASES,
    DENIED_MODEL,
    deny,
    engine_must_not_run,  # noqa: F401 - a pytest fixture, used by name
    provider_503,
    record_runtime_calls,
)

pytestmark = pytest.mark.integration

HF_MODEL_ID = f"huggingface:{DENIED_MODEL}"
HF_EMBEDDING_CONFIG = {
    "default_model_id": HF_MODEL_ID,
    "models": {HF_MODEL_ID: {"provider": "huggingface", "model_name_or_path": DENIED_MODEL}},
}


@pytest.fixture
def storage(tmp_path, monkeypatch):
    monkeypatch.setitem(config.settings, "CLAIMS_EMBED", True)
    monkeypatch.setitem(config.settings, "EMBEDDING_CONFIG", {"default_model_id": "fixture"})
    monkeypatch.setitem(config.settings, "USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    path = str(tmp_path / "42" / "Media_DB_v2.db")
    with managed_media_database(client_id="42", db_path=path) as db:
        media, cid = seed(db, text="original")
        row = db.get_claim_with_media(cid)
        yield path, db, media, cid, row["uuid"]


def vectors(owner="42"):
    return chroma.ChromaDBManager(owner, {"USER_DB_BASE_DIR": config.settings["USER_DB_BASE_DIR"]})


def indexed(owner="42"):
    with vectors(owner) as manager:
        return set(manager.get_or_create_collection(f"claims_for_{owner}").get(include=[])["ids"])


@pytest.mark.parametrize("writer", ["update", "review"])
def test_provider_failure_retains_searchable_aliases_then_reopen_converges(storage, monkeypatch, writer):
    from tldw_Server_API.app.core.Claims_Extraction import claim_vector_reconciliation as repair
    from tldw_Server_API.app.core.Claims_Extraction.claims_embeddings import claim_embedding_ids

    path, db, media, cid, uuid = storage
    original = claim_embedding_ids(media, 0, "original")
    with vectors() as manager:
        manager.get_or_create_collection("claims_for_42").upsert(ids=list(original), embeddings=[[1.0, 0.0]] * 2)

    if writer == "update":
        db.update_claim(cid, claim_text="corrected", reconcile_vectors=True)
    else:
        db.update_claim_review(cid, corrected_text="corrected", expected_version=1, reconcile_vectors=True)

    def offline(**kwargs):
        raise OSError("provider offline")

    monkeypatch.setattr(chroma, "create_embeddings_batch", offline)
    with pytest.raises(OSError):
        repair.reconcile_claim(db, "42", uuid)
    assert indexed() == set(original)

    def restored(*, texts, user_app_config, model_id_override):
        assert texts == ["corrected"]
        assert user_app_config["embedding_config"]["default_model_id"] == model_id_override == "fixture"
        return [[0.0, 1.0]]

    monkeypatch.setattr(chroma, "create_embeddings_batch", restored)
    with managed_media_database(client_id="42", db_path=path, existing_only=True) as reopened:
        repair.reconcile_claim(reopened, "42", uuid)
        assert repair.work.pending_claims(reopened, "42") == []
    assert indexed() == {claim_embedding_id(media, 0, "corrected")}


def test_newer_edit_wins_while_previous_provider_is_blocked(storage, monkeypatch):
    from tldw_Server_API.app.core.Claims_Extraction import claim_vector_reconciliation as repair

    path, db, media, cid, uuid = storage
    started, release = threading.Event(), threading.Event()

    def embed(*, texts, **kwargs):
        if texts == ["second"]:
            started.set()
            assert release.wait(10)
        return [[1.0, 0.0]]

    monkeypatch.setattr(chroma, "create_embeddings_batch", embed)
    db.update_claim(cid, claim_text="second", reconcile_vectors=True)

    def deliver():
        with managed_media_database(client_id="42", db_path=path, existing_only=True) as other:
            repair.reconcile_claim(other, "42", uuid)

    with ThreadPoolExecutor(max_workers=1) as pool:
        attempt = pool.submit(deliver)
        try:
            assert started.wait(10)
            db.update_claim(cid, claim_text="original", reconcile_vectors=True)
            repair.reconcile_claim(db, "42", uuid)
        finally:
            release.set()
        attempt.result(timeout=10)
    assert indexed() == {claim_embedding_id(media, 0, "original")}


@pytest.mark.parametrize("stage", ["upsert", "delete", "acknowledge"])
def test_chroma_failure_or_lost_ack_is_replayable(storage, monkeypatch, stage):
    from tldw_Server_API.app.core.Claims_Extraction import claim_vector_reconciliation as repair
    from tldw_Server_API.app.core.Claims_Extraction.claims_embeddings import claim_embedding_ids

    _, db, media, cid, uuid = storage
    old = set(claim_embedding_ids(media, 0, "original"))
    with vectors() as manager:
        collection = manager.get_or_create_collection("claims_for_42")
        collection.upsert(ids=sorted(old), embeddings=[[1.0, 0.0]] * 2)
    db.update_claim(cid, claim_text="changed", reconcile_vectors=True)
    monkeypatch.setattr(chroma, "create_embeddings_batch", lambda **kwargs: [[0.0, 1.0]])
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise OSError("interrupted operation")

        target = repair.work if stage == "acknowledge" else type(collection)
        patch.setattr(target, stage, fail, raising=False)
        with pytest.raises(OSError):
            repair.reconcile_claim(db, "42", uuid)
    assert repair.work.pending_claims(db, "42") == [uuid]
    if stage == "upsert":
        assert indexed() == old
    repair.reconcile_claim(db, "42", uuid)
    assert indexed() == {claim_embedding_id(media, 0, "changed")}
    assert not repair.work.pending_claims(db, "42")


def test_shared_live_and_pending_aliases_survive_until_last_reference(storage, monkeypatch):
    from tldw_Server_API.app.core.Claims_Extraction import claim_vector_reconciliation as repair
    from tldw_Server_API.app.core.Claims_Extraction.claims_embeddings import claim_embedding_ids

    _, db, media, cid, uuid = storage
    db.upsert_claims([{"media_id": media, "claim_text": "original", "chunk_hash": "sibling", "chunk_index": 0}])
    second = db.execute_query("SELECT id, uuid FROM Claims WHERE media_id = ? AND id <> ?", (media, cid)).fetchone()
    old = set(claim_embedding_ids(media, 0, "original"))
    other_chunk = claim_embedding_id(media, 1, "original")
    with vectors() as manager:
        ids = [*old, other_chunk]
        manager.get_or_create_collection("claims_for_42").upsert(ids=ids, embeddings=[[1.0, 0.0]] * 3)
    monkeypatch.setattr(chroma, "create_embeddings_batch", lambda **kwargs: [[1.0, 0.0]])
    db.update_claim(cid, claim_text="alpha", reconcile_vectors=True)
    repair.reconcile_claim(db, "42", uuid)
    assert old <= indexed()  # Live sibling still uses both historical forms.
    db.update_claim(cid, claim_text="original", reconcile_vectors=True)
    db.update_claim(second["id"], claim_text="beta", reconcile_vectors=True)
    db.update_claim(cid, deleted=True, reconcile_vectors=True)
    repair.reconcile_claim(db, "42", uuid)
    assert old <= indexed()  # Sibling still needs its fallback until beta is published.
    repair.reconcile_claim(db, "42", second["uuid"])
    assert indexed() == {other_chunk, claim_embedding_id(media, 0, "beta")}


@pytest.mark.parametrize("route", ["review", "items"])
async def test_mounted_edits_use_actual_owner_without_blocking_provider(storage, monkeypatch, route):
    import asyncio
    from types import SimpleNamespace

    import httpx
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.endpoints import claims
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal

    _, db, media, cid, uuid = storage
    db.update_claim_review(cid, reviewer_id=17)
    principal = AuthPrincipal(
        kind="user",
        user_id=17,
        roles=["reviewer"] if route == "review" else ["admin"],
        permissions=["claims.review", "claims.admin"],
        subject="reviewer",
    )
    app = FastAPI()
    app.include_router(claims.router, prefix="/api/v1")
    app.dependency_overrides[claims.get_auth_principal] = lambda: principal
    app.dependency_overrides[claims.get_request_user] = lambda: SimpleNamespace(id=17, is_admin=False)
    app.dependency_overrides[claims.get_media_db_for_user] = lambda: db
    started, release = threading.Event(), threading.Event()

    def provider(**kwargs):
        started.set()
        assert release.wait(30)
        return [[0.0, 1.0]]

    monkeypatch.setattr(chroma, "create_embeddings_batch", provider)
    suffix = f"{cid}/review" if route == "review" else f"items/{cid}"
    body = (
        {"status": "approved", "corrected_text": "changed", "review_version": 2}
        if route == "review"
        else {"claim_text": "changed"}
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        task = asyncio.create_task(client.patch(f"/api/v1/claims/{suffix}", json=body))
        try:
            assert await asyncio.to_thread(started.wait, 10), (await task).text
            assert not task.done()
        finally:
            release.set()
        response = await task
        assert response.status_code == 200, response.text
    assert indexed() == {claim_embedding_id(media, 0, "changed")}
    assert not (Path(config.settings["USER_DB_BASE_DIR"]) / "17" / "chroma_storage").exists()


async def test_restart_worker_recovers_source_without_another_edit(storage, monkeypatch):
    import asyncio

    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.services import claim_vector_recovery

    _, db, media, cid, uuid = storage
    db.update_claim(cid, claim_text="after restart", reconcile_vectors=True)
    base = Path(config.settings["USER_DB_BASE_DIR"])
    monkeypatch.setattr(DatabasePaths, "resolve_user_db_base_dir", lambda *args, **kwargs: base)
    monkeypatch.setattr(chroma, "create_embeddings_batch", lambda **kwargs: [[1.0, 0.0]])
    await claim_vector_recovery.recover_once(asyncio.Event())
    assert indexed() == {claim_embedding_id(media, 0, "after restart")}


async def test_cancelled_delivery_cannot_publish_after_newer_edit(storage, monkeypatch):
    import asyncio

    from tldw_Server_API.app.core.Claims_Extraction import claim_vector_reconciliation as repair
    from tldw_Server_API.app.core.Claims_Extraction import claims_service

    _, db, media, cid, uuid = storage
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    released = []

    def embed(*, texts, **kwargs):
        if texts == ["delayed"]:
            started.set()
            released.append(release.wait(30))
        return [[1.0, 0.0]]

    original = repair.deliver

    def observe(*args):
        try:
            original(*args)
        finally:
            finished.set()

    monkeypatch.setattr(repair, "deliver", observe)
    monkeypatch.setattr(chroma, "create_embeddings_batch", embed)
    row = db.update_claim(cid, claim_text="delayed", reconcile_vectors=True)
    task = asyncio.create_task(claims_service._deliver_claim_vector(db, row))
    try:
        assert await asyncio.to_thread(started.wait, 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        db.update_claim(cid, claim_text="latest", reconcile_vectors=True)
        await asyncio.to_thread(repair.reconcile_claim, db, "42", uuid)
    finally:
        release.set()
    assert await asyncio.to_thread(finished.wait, 10)
    assert released == [True]  # The old edit really tried to publish after the new one.
    assert indexed() == {claim_embedding_id(media, 0, "latest")}


@pytest.mark.parametrize("stage", ["provider", "rollback"])
def test_disabled_or_rolled_back_edit_never_loses_source_atomicity(storage, monkeypatch, stage):
    import asyncio
    from types import SimpleNamespace

    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.Claims_Extraction import claim_vector_reconciliation as repair
    from tldw_Server_API.app.core.Claims_Extraction import claims_service

    _, db, _, cid, _ = storage
    if stage == "rollback":

        def fail(*args, **kwargs):
            raise OSError("transaction write failed")

        monkeypatch.setattr(repair.work, "record_edit", fail)
        with pytest.raises(OSError):
            db.update_claim(cid, claim_text="rollback", reconcile_vectors=True)
        assert db.get_claim_with_media(cid)["claim_text"] == "original"
    else:
        monkeypatch.setitem(config.settings, "CLAIMS_EMBED", False)
        monkeypatch.setattr(repair, "deliver", lambda *args: pytest.fail("disabled edit issued indexing work"))
        row = asyncio.run(
            claims_service.update_claim_item(
                claim_id=cid,
                payload={"claim_text": "plain"},
                user_id=None,
                principal=AuthPrincipal(kind="user", user_id=42),
                current_user=SimpleNamespace(id=42),
                db=db,
            )
        )
        assert row["claim_text"] == "plain"
    assert not repair.work.pending_claims(db, "42")


async def test_cancelled_source_write_commits_with_outbox_before_request_db_closes(storage, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.Claims_Extraction import claims_service
    from tldw_Server_API.app.core.DB_Management.media_db.runtime import claim_vector_work

    _, db, _, cid, uuid = storage
    entered, finish = threading.Event(), threading.Event()
    real_record = claim_vector_work.record_edit

    def pause(*args):
        entered.set()
        assert finish.wait(5)
        return real_record(*args)

    monkeypatch.setattr(claim_vector_work, "record_edit", pause)
    task = asyncio.create_task(
        claims_service.update_claim_item(
            claim_id=cid,
            payload={"claim_text": "committing"},
            user_id=None,
            principal=AuthPrincipal(kind="user", user_id=42),
            current_user=SimpleNamespace(id=42),
            db=db,
        )
    )
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert db.get_claim_with_media(cid)["claim_text"] == "committing"
    assert claim_vector_work.pending_claims(db, "42") == [uuid]


def test_existing_sqlite_workspace_upgrades_on_write_and_recovery_only_reads(storage, tmp_path):
    import sqlite3

    from tldw_Server_API.app.core.DB_Management.media_db.runtime import claim_vector_work

    path, _, _, cid, uuid = storage
    legacy_path = str(tmp_path / "legacy.db")
    with sqlite3.connect(path) as source, sqlite3.connect(legacy_path) as legacy:
        source.backup(legacy)
        legacy.execute("DROP TABLE claim_vector_work")
    with managed_media_database(client_id="42", db_path=legacy_path, existing_only=True) as old:
        assert claim_vector_work.pending_claims(old, "42") == []
        assert old.execute_query("SELECT name FROM sqlite_master WHERE name = 'claim_vector_work'").fetchone() is None
    with managed_media_database(client_id="42", db_path=legacy_path) as upgraded:
        upgraded.update_claim(cid, claim_text="edited after upgrade", reconcile_vectors=True)
        assert claim_vector_work.pending_claims(upgraded, "42") == [uuid]


async def test_failed_mounted_edit_keeps_previous_vectors_and_committed_text(storage, monkeypatch):
    from types import SimpleNamespace

    import httpx
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.endpoints import claims
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.Claims_Extraction.claims_embeddings import claim_embedding_ids

    _, db, media, cid, _ = storage
    original = set(claim_embedding_ids(media, 0, "original"))
    with vectors() as manager:
        manager.get_or_create_collection("claims_for_42").upsert(ids=sorted(original), embeddings=[[1.0, 0.0]] * 2)

    def offline(**kwargs):
        raise OSError("provider offline")

    monkeypatch.setattr(chroma, "create_embeddings_batch", offline)
    app = FastAPI()
    app.include_router(claims.router, prefix="/api/v1")
    app.dependency_overrides[claims.get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=42)
    app.dependency_overrides[claims.get_request_user] = lambda: SimpleNamespace(id=42)
    app.dependency_overrides[claims.get_media_db_for_user] = lambda: db
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.patch(f"/api/v1/claims/items/{cid}", json={"claim_text": "committed"})
    assert response.status_code == 200, response.text
    assert db.get_claim_with_media(cid)["claim_text"] == "committed"
    assert indexed() == original


@pytest.mark.parametrize("initial_owner", [None, 17])
@pytest.mark.parametrize("route", ["review", "items"])
async def test_restart_resolves_durable_owner_inside_existing_workspace(storage, monkeypatch, initial_owner, route):
    import asyncio
    from types import SimpleNamespace

    import httpx
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.endpoints import claims
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.media_db.runtime import claim_vector_work
    from tldw_Server_API.app.services import claim_vector_recovery

    _, db, media, cid, uuid = storage
    base = Path(config.settings["USER_DB_BASE_DIR"])
    monkeypatch.setattr(DatabasePaths, "resolve_user_db_base_dir", lambda *args, **kwargs: base)
    db.execute_query(
        "UPDATE Media SET owner_user_id = ?, client_id = 'api_client', version = version + 1 WHERE id = ?",
        (initial_owner, media),
        commit=True,
    )
    principal = AuthPrincipal(kind="user", user_id=91, roles=["admin"], permissions=["claims.admin", "claims.review"])
    app = FastAPI()
    app.include_router(claims.router, prefix="/api/v1")
    app.dependency_overrides[claims.get_auth_principal] = lambda: principal
    app.dependency_overrides[claims.get_request_user] = lambda: SimpleNamespace(id=91, is_admin=True)
    app.dependency_overrides[claims.get_media_db_for_user] = lambda: db

    def offline(**kwargs):
        raise OSError("provider unavailable before restart")

    monkeypatch.setattr(chroma, "create_embeddings_batch", offline)
    suffix = f"{cid}/review" if route == "review" else f"items/{cid}"
    payload = (
        {"status": "approved", "corrected_text": "corrected", "review_version": 1}
        if route == "review"
        else {"claim_text": "corrected"}
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
    ) as client:
        response = await client.patch(f"/api/v1/claims/{suffix}", json=payload)
    assert response.status_code == 200, response.text
    assert db.get_claim_with_media(cid)["claim_text"] == "corrected"
    assert db.execute_query("SELECT 1 FROM claim_vector_work WHERE claim_uuid = ?", (uuid,)).fetchone()
    monkeypatch.setattr(chroma, "create_embeddings_batch", lambda **kwargs: [[0.0, 1.0]])
    if initial_owner is None:
        await claim_vector_recovery.recover_once(asyncio.Event())
        assert list(base.glob("*/chroma_storage")) == []
        db.execute_query(
            "UPDATE Media SET owner_user_id = 17, version = version + 1 WHERE id = ?", (media,), commit=True
        )
    await claim_vector_recovery.recover_once(asyncio.Event())
    assert not claim_vector_work.pending_claims(db, "17")
    assert not db.execute_query("SELECT 1 FROM claim_vector_work WHERE claim_uuid = ?", (uuid,)).fetchone()
    assert indexed("17") == {claim_embedding_id(media, 0, "corrected")}
    assert not (base / "17" / DatabasePaths.MEDIA_DB_NAME).exists()
    assert not (base / "91").exists()
    assert not (base / "42" / "chroma_storage").exists()


async def test_foreign_workspace_defers_if_owner_has_the_same_local_media_id(storage, monkeypatch):
    import asyncio

    from tldw_Server_API.app.core.Claims_Extraction import claim_vector_reconciliation as repair
    from tldw_Server_API.app.core.Claims_Extraction.claims_embeddings import claim_embedding_ids
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.services import claim_vector_recovery

    path, db, media, cid, uuid = storage
    base = Path(config.settings["USER_DB_BASE_DIR"])
    monkeypatch.setattr(DatabasePaths, "resolve_user_db_base_dir", lambda *args, **kwargs: base)
    monkeypatch.setattr(chroma, "create_embeddings_batch", lambda **kwargs: [[0.0, 1.0]])
    db.execute_query("UPDATE Media SET owner_user_id = 17, version = version + 1 WHERE id = ?", (media,), commit=True)
    owner_path = base / "17" / DatabasePaths.MEDIA_DB_NAME
    with managed_media_database(client_id="17", db_path=str(owner_path)) as owner_db:
        other_media, _ = seed(owner_db, owner=17, text="original")
        assert media == other_media
    shared = set(claim_embedding_ids(media, 0, "original"))
    with vectors("17") as manager:
        manager.get_or_create_collection("claims_for_17").upsert(ids=sorted(shared), embeddings=[[1.0, 0.0]] * 2)
    db.update_claim(cid, claim_text="foreign edit", reconcile_vectors=True)
    repair.deliver("17", uuid, path)
    await claim_vector_recovery.recover_once(asyncio.Event())
    assert indexed("17") == shared
    assert repair.work.pending_claims(db, "17") == [uuid]


# ---- TASK-13950.222/.221 (R1, M10): the claim seam reaches the runtime; a refusal stays pending with its code ------


@pytest.fixture
def hf_storage(storage, monkeypatch):
    """The storage fixture with a configured Hugging Face model, so the seam reaches the runtime's own resolution."""
    monkeypatch.setitem(config.settings, "EMBEDDING_CONFIG", HF_EMBEDDING_CONFIG)
    return storage


async def _patch_item(db, cid: int, text: str):
    from types import SimpleNamespace

    import httpx
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.endpoints import claims
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal

    app = FastAPI()
    app.include_router(claims.router, prefix="/api/v1")
    app.dependency_overrides[claims.get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=42)
    app.dependency_overrides[claims.get_request_user] = lambda: SimpleNamespace(id=42)
    app.dependency_overrides[claims.get_media_db_for_user] = lambda: db
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.patch(f"/api/v1/claims/items/{cid}", json={"claim_text": text})


@pytest.fixture
def pending_warnings():
    from loguru import logger

    records: list[dict] = []
    handler = logger.add(
        lambda message: records.append(dict(message.record["extra"])),
        level="WARNING",
        filter=lambda record: record["message"] == "Claim vector reconciliation remains pending",
    )
    yield records
    logger.remove(handler)


async def test_claim_reconcile_reaches_the_batch_function(hf_storage, monkeypatch):
    from tldw_Server_API.app.core.Claims_Extraction import claim_vector_reconciliation as repair

    _, db, media, cid, _uuid = hf_storage
    runtime_calls = record_runtime_calls(monkeypatch)

    response = await _patch_item(db, cid, "changed")

    assert response.status_code == 200, response.text
    assert [(c["texts"], c["provider"], c["model_id"], c["thread"]) for c in runtime_calls] == [
        (["changed"], "huggingface", HF_MODEL_ID, "embeddings-sync-loop")
    ]
    assert indexed() == {claim_embedding_id(media, 0, "changed")}
    assert repair.work.pending_claims(db, "42") == []


async def test_claims_degrades_on_a_provider_503_as_before(hf_storage, monkeypatch, pending_warnings):
    from tldw_Server_API.app.core.Claims_Extraction import claim_vector_reconciliation as repair

    _, db, _media, cid, uuid = hf_storage
    provider_503(monkeypatch)

    response = await _patch_item(db, cid, "changed")

    assert response.status_code == 200, response.text
    assert repair.work.pending_claims(db, "42") == [uuid]
    assert [(r.get("error_type"), r.get("error_code")) for r in pending_warnings] == [("EmbeddingsBridgeError", None)]


@pytest.mark.parametrize("case", DENIAL_CASES)
@pytest.mark.usefixtures("engine_must_not_run")
async def test_admin_denied_claim_embedding_stays_pending_and_logs_the_code(case, hf_storage, pending_warnings):
    from tldw_Server_API.app.core.Claims_Extraction import claim_vector_reconciliation as repair

    _, db, _media, cid, uuid = hf_storage
    deny(case)

    response = await _patch_item(db, cid, "changed")

    assert response.status_code == 200, response.text
    assert [record.get("error_code") for record in pending_warnings] == [case]
    assert repair.work.pending_claims(db, "42") == [uuid]
