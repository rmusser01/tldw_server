"""Exercise publication across independent connections to one owner's registry."""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.API_Deps import auth_deps, vector_store_deps
from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as api
from tldw_Server_API.app.core.Embeddings import vector_store_catalog as catalog
from tldw_Server_API.app.core.Embeddings import vector_store_meta_db as meta

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
USER = SimpleNamespace(id=7)


class Provider:
    """Small persistent provider with one record per page and controllable I/O."""

    def __init__(self):
        self.collections = {"legacy": {"name": "Source", "embedding_model": "model", "tag": "keep"}}
        self.records = {"legacy": ["a", "b", "c"]}
        self.config = SimpleNamespace(embedding_dim=2)
        self.manager = self
        self.scans = self.reads = self.creates = 0
        self.fail = None
        self.pause = asyncio.Event()
        self.resume = asyncio.Event()

    async def initialize(self):
        pass

    async def list_collections(self):
        self.scans += 1
        return list(self.collections)

    async def get_collection_stats(self, name):
        self.reads += 1
        return {"metadata": self.collections[name].copy(), "dimension": 2, "count": len(self.records[name])}

    def get_or_create_collection(self, name):
        def modify(*, metadata):
            self.collections[name] = metadata.copy()

        return SimpleNamespace(modify=modify)

    async def create_collection(self, name, metadata):
        self.creates += 1
        self.collections[name] = metadata.copy()
        self.records[name] = []
        if self.fail == "create":
            raise RuntimeError("failed after provisioning")
        if self.fail == "wait":
            self.pause.set()
            await self.resume.wait()

    async def delete_collection(self, name):
        if self.fail == "cleanup":
            raise RuntimeError("provider unavailable")
        del self.collections[name]
        del self.records[name]

    async def list_vectors_with_embeddings_paginated(self, name, limit, offset, where):
        if offset == 1:
            if self.fail in ("read", "cleanup"):
                raise RuntimeError("page failed")
            if self.fail == "short":
                return {"items": [], "total": 3}
            if self.fail == "pause":
                self.pause.set()
                await self.resume.wait()
        ids = self.records[name]
        return {"items": [{"id": key, "vector": [1, 2]} for key in ids[offset : offset + 1]], "total": len(ids)}

    async def upsert_vectors(self, name, *, ids, **kwargs):
        self.records[name].extend(ids)


@pytest.fixture
def provider(monkeypatch, tmp_path):
    adapter = Provider()
    monkeypatch.setattr(meta, "_db_path", lambda uid: tmp_path / f"{uid}.db")
    async def _get_adapter(*_args, **_kwargs):
        return adapter

    monkeypatch.setattr(vector_store_deps, "get_adapter_for_user", _get_adapter)
    monkeypatch.setattr(auth_deps, "resolve_user_id_for_request", lambda *a, **k: "7")
    return adapter


async def create(name):
    return await api.create_vector_store(api.VectorStoreCreate(name=name, dimensions=2), USER)


async def copy(dim=None):
    return await api.duplicate_vector_store("legacy", api.DuplicateStoreRequest(new_name="Copy", dimensions=dim), USER)


async def test_discover_once_and_use_index_on_warm_create_and_rename(provider):
    with pytest.raises(HTTPException) as error:
        await create(" SOURCE ")
    assert error.value.status_code == 409
    for index in range(30):
        await create(f"name{index}")
    provider.reads = 0
    dest = await create("mine")
    await api.update_vector_store(dest.id, api.VectorStoreUpdate(name="New"), USER)
    assert (provider.scans, provider.reads) <= (1, 2)
    assert meta.find_store_by_name("7", "new")["id"] == dest.id


@pytest.mark.parametrize("rename", [True, False])
async def test_first_claim_blocks_competing_worker_before_provisioning(provider, rename):
    provider.fail = "wait"
    first = asyncio.create_task(create("Taken"))
    await asyncio.wait_for(provider.pause.wait(), timeout=3)
    try:
        with pytest.raises(HTTPException) as error:
            if rename:
                await api.update_vector_store("legacy", api.VectorStoreUpdate(name=" TAKEN "), USER)
            else:
                await create(" taken ")
        assert error.value.status_code == 409
        assert provider.creates == 1
    finally:
        provider.resume.set()
        await first


async def test_partly_provisioned_store_can_retry(provider):
    provider.fail = "create"
    with pytest.raises((RuntimeError, HTTPException)):
        await create("Retry")
    assert list(provider.collections) == ["legacy"]
    provider.fail = None
    await create("retry")


@pytest.mark.parametrize("failure", ["read", "cleanup", "short", "pause"])
async def test_page_two_abort_hides_destination_and_allows_retry(provider, failure):
    provider.fail = failure
    if failure == "pause":
        job = asyncio.create_task(copy())
        await asyncio.wait_for(provider.pause.wait(), timeout=3)
        try:
            (dest,) = set(provider.collections) - {"legacy"}
            assert [row["id"] for row in (await api.list_vector_stores(USER))["data"]] == ["legacy"]
            with pytest.raises(HTTPException) as error:
                await api.get_vector_store(dest, USER)
            assert error.value.status_code == 404
        finally:
            job.cancel()
            with pytest.raises(asyncio.CancelledError):
                await job
    else:
        with pytest.raises(HTTPException):
            await copy()
    assert [row["id"] for row in (await api.list_vector_stores(USER))["data"]] == ["legacy"]
    provider.fail = None
    result = await copy()
    dest = result["destination_id"]
    assert provider.records[dest] == provider.records["legacy"]
    assert result["upserted"] == result["estimated_total"] == 3
    assert provider.collections[dest]["tag"] == "keep"


async def test_incompatible_width_rejected_before_provisioning(provider):
    with pytest.raises(HTTPException) as error:
        await copy(4)
    assert error.value.status_code == 400
    assert provider.creates == 0


async def test_empty_copy_preserves_declared_geometry(provider):
    provider.records["legacy"] = []
    provider.collections["legacy"]["embedding_dimension"] = 16
    result = await copy()
    assert provider.collections[result["destination_id"]]["embedding_dimension"] == 16


@pytest.mark.parametrize("key", ["embedding_model", "embedding_provider"])
async def test_embedding_identity_patch_rejects_the_entire_edit(provider, key):
    """An invalid identity edit must not rename the store or apply other metadata."""
    dest = await create("mine")
    before = provider.collections[dest.id].copy()
    edit = api.VectorStoreUpdate(name="renamed", metadata={key: "other", "tag": "updated"})
    with pytest.raises(HTTPException) as error:
        await api.update_vector_store(dest.id, edit, USER)
    assert error.value.status_code == 400
    assert provider.collections[dest.id] == before
    assert meta.find_store_by_name("7", "mine")["id"] == dest.id
    assert meta.find_store_by_name("7", "renamed") is None
    assert (await api.get_vector_store(dest.id, USER))["metadata"] == dest.metadata


async def test_patch_protects_identity_and_keeps_custom_metadata(provider):
    dest = await create("mine")
    changed = dict.fromkeys(
        ["owner", "name", "openai_id", "created_at", "embedding_dimension"], "wrong"
    )
    changed["tag"] = "updated"
    patched = await api.update_vector_store(dest.id, api.VectorStoreUpdate(metadata=changed), USER)
    assert patched.metadata == {**dest.metadata, "tag": "updated"}
    assert (await api.get_vector_store(dest.id, USER))["metadata"] == patched.metadata


async def test_registry_survives_adapter_restart_without_chroma(provider, monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import PGVectorAdapter

    async def query(sql, params=None):
        if "pg_attribute" in sql:
            assert params[0].startswith("vs_u7_")
            return [(8,)]
        if "COUNT" in sql:
            return [(0,)]
        if "pg_tables" in sql:
            return [("vs_u7_old",)]
        pytest.fail(sql)

    async def noop(*args, **kwargs):
        return None

    async def fresh_adapter(user, width):
        adapter = PGVectorAdapter(
            VectorStoreConfig(
                store_type=VectorStoreType.PGVECTOR, connection_params={}, user_id="7", embedding_dim=width
            )
        )
        adapter.initialize = noop
        adapter._query = query
        adapter.create_collection = noop
        return adapter

    monkeypatch.setattr(vector_store_deps, "get_adapter_for_user", fresh_adapter)
    dest = await api.create_vector_store(api.VectorStoreCreate(name="mine", dimensions=8, metadata={"a": 1}), USER)
    api._STORE_DIMENSIONS.pop(dest.id, None)
    assert (await api.get_vector_store("old", USER))["dimensions"] == 8
    patched = await api.update_vector_store(dest.id, api.VectorStoreUpdate(name="new", metadata={"b": 2}), USER)
    assert patched.dimensions == 8
    for obj in (
        await api.get_vector_store(dest.id, USER),
        next(r for r in (await api.list_vector_stores(USER))["data"] if r["id"] == dest.id),
    ):
        assert obj["metadata"] == {**dest.metadata, "b": 2, "name": "new"}
        assert (obj["created_at"], obj["dimensions"]) == (dest.created_at, 8)


async def test_two_workers_compete_before_provider_io(provider):
    """Separate threads and event loops cannot both win even before a collection exists."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    await create("Warm")
    gate = threading.Barrier(2)

    def worker(name):
        gate.wait(timeout=5)
        try:
            return asyncio.run(create(name)).id
        except HTTPException as exc:
            return exc.status_code

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(worker, ["Claim", " CLAIM "]))
    assert results.count(409) == 1
    assert provider.creates == 2
    assert meta.find_store_by_name("7", "claim")["id"] in results


async def test_delete_removes_published_details_and_releases_name(provider):
    dest = await create("mine")
    await api.delete_vector_store(dest.id, USER)
    with pytest.raises(HTTPException) as error:
        await api.get_vector_store(dest.id, USER)
    assert error.value.status_code == 404
    assert (await create("mine")).id != dest.id


@pytest.mark.parametrize("issue", ["wrong_width", "changing_total"])
async def test_inconsistent_source_cannot_publish(provider, monkeypatch, issue):
    read = provider.list_vectors_with_embeddings_paginated

    async def bad_page(name, limit, offset, where):
        page = await read(name, limit, offset, where)
        if offset == 1:
            if issue == "wrong_width":
                page["items"][0]["vector"] = [1]
            else:
                page["total"] = 2
        return page

    monkeypatch.setattr(provider, "list_vectors_with_embeddings_paginated", bad_page)
    with pytest.raises(HTTPException):
        await copy()
    assert list(provider.collections) == ["legacy"]
    assert meta.find_store_by_name("7", "copy") is None


async def test_delayed_patch_cannot_republish_a_deleted_store(provider, monkeypatch):
    """Deletion can finish while a PATCH waits for its provider snapshot."""
    dest = await create("mine")
    read = provider.get_collection_stats

    async def delayed_stats(sid):
        stats = await read(sid)
        provider.pause.set()
        await provider.resume.wait()
        return stats

    monkeypatch.setattr(provider, "get_collection_stats", delayed_stats)
    pending = asyncio.create_task(api.update_vector_store(dest.id, api.VectorStoreUpdate(name="new"), USER))
    try:
        await asyncio.wait_for(provider.pause.wait(), timeout=3)
        await api.delete_vector_store(dest.id, USER)
    finally:
        provider.resume.set()
    with pytest.raises(HTTPException) as error:
        await pending
    assert error.value.status_code == 404
    assert dest.id not in provider.collections
    assert meta.find_store_by_name("7", "new") is None


async def test_delete_excludes_patch_until_provider_returns(provider, monkeypatch):
    """A delete in progress must retain ownership until its registry cleanup."""
    dest = await create("mine")
    delete = provider.delete_collection

    async def delayed_delete(sid):
        provider.pause.set()
        await provider.resume.wait()
        await delete(sid)

    monkeypatch.setattr(provider, "delete_collection", delayed_delete)
    pending = asyncio.create_task(api.delete_vector_store(dest.id, USER))
    try:
        await asyncio.wait_for(provider.pause.wait(), timeout=3)
        with pytest.raises(HTTPException) as error:
            await api.update_vector_store(dest.id, api.VectorStoreUpdate(name="new"), USER)
        assert error.value.status_code == 409
    finally:
        provider.resume.set()
        await pending
    assert (await create("mine")).id != dest.id


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
async def test_failed_delete_releases_the_claim(provider, monkeypatch, failure):
    """A provider failure leaves the original store available for another writer."""
    dest = await create("mine")

    async def fail_delete(sid):
        raise failure("provider unavailable")

    monkeypatch.setattr(provider, "delete_collection", fail_delete)
    with pytest.raises(failure, match="provider unavailable"):
        await api.delete_vector_store(dest.id, USER)
    renamed = await api.update_vector_store(dest.id, api.VectorStoreUpdate(name="new"), USER)
    assert renamed.name == "new"
    assert meta.find_store_by_name("7", "new")["id"] == dest.id


@pytest.mark.parametrize("issue", ["short_source", "dropped_write", "missing_count", "overrun"])
async def test_copy_checks_stored_count_before_publication(provider, monkeypatch, issue):
    """A plausible page total or successful upsert alone does not prove a complete copy."""
    read = provider.list_vectors_with_embeddings_paginated
    write = provider.upsert_vectors
    stats = provider.get_collection_stats

    async def page(name, limit, offset, where):
        result = await read(name, limit, offset, where)
        if issue == "short_source":
            result["total"] = 2
        if issue == "overrun" and offset == 2:
            result["items"].append({"id": "extra", "vector": [1, 2]})
        return result

    attempted = []

    async def upsert(name, *, ids, **kwargs):
        attempted.extend(ids)
        if issue != "dropped_write" or ids != ["b"]:
            await write(name, ids=ids, **kwargs)

    async def measure(name):
        result = await stats(name)
        if issue == "missing_count" and name != "legacy":
            result.pop("count")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(provider, "list_vectors_with_embeddings_paginated", page)
        patch.setattr(provider, "upsert_vectors", upsert)
        patch.setattr(provider, "get_collection_stats", measure)
        with pytest.raises(HTTPException) as error:
            await copy()
        assert error.value.status_code == 500
    assert "extra" not in attempted
    assert list(provider.collections) == ["legacy"]
    assert meta.find_store_by_name("7", "copy") is None
    retry = await copy()
    assert provider.records[retry["destination_id"]] == ["a", "b", "c"]


async def test_patch_refuses_to_publish_a_stale_snapshot(provider, monkeypatch):
    """Another worker can finish a rename in the gap before claim acquisition."""
    store = await create("start")
    reserve = catalog.reserve_store

    def interleaved(uid, sid, name, **kwargs):
        reserve(uid, sid, "winner", creating=False)
        committed = {**store.metadata, "name": "winner", "tag": "kept"}
        provider.collections[sid] = committed.copy()
        catalog.publish_store(uid, sid, committed)
        reserve(uid, sid, name, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(catalog, "reserve_store", interleaved)
        with pytest.raises(HTTPException) as error:
            await api.update_vector_store(store.id, api.VectorStoreUpdate(metadata={"edit": 1}), USER)
        assert error.value.status_code == 409
    updated = await api.update_vector_store(store.id, api.VectorStoreUpdate(metadata={"edit": 1}), USER)
    assert updated.name == "winner"
    assert updated.metadata["tag"] == "kept"
    assert provider.collections[store.id] == updated.metadata


async def test_failed_rename_keeps_writer_claim_until_provider_rollback(provider, monkeypatch):
    """A second writer cannot be admitted while the first is restoring provider metadata."""
    store = await create("before")
    original = provider.get_or_create_collection
    admitted = []

    def fail(*args):
        raise RuntimeError("registry unavailable")

    def collection(sid):
        target = original(sid)

        def modify(*, metadata):
            if metadata["name"] == "before":
                try:
                    catalog.reserve_store("7", sid, "other", creating=False)
                except catalog.NameConflict:
                    admitted.append(False)
                else:
                    admitted.append(True)
                    catalog.release_store("7", sid)
            target.modify(metadata=metadata)

        return SimpleNamespace(modify=modify)

    with monkeypatch.context() as patch:
        patch.setattr(catalog, "publish_store", fail)
        patch.setattr(provider, "get_or_create_collection", collection)
        with pytest.raises(HTTPException) as error:
            await api.update_vector_store(store.id, api.VectorStoreUpdate(name="after"), USER)
        assert error.value.status_code == 503
    assert admitted == [False]
    assert provider.collections[store.id] == store.metadata
    assert (await api.update_vector_store(store.id, api.VectorStoreUpdate(name="after"), USER)).name == "after"


@pytest.mark.parametrize("route", ["get", "list"])
async def test_registration_name_takes_precedence_over_stale_metadata(provider, route):
    """A name-only registry update must not discard the rest of a published store."""
    store = await api.create_vector_store(
        api.VectorStoreCreate(name="old", dimensions=8, metadata={"custom": "kept"}), USER
    )
    meta.rename_store("7", store.id, "current")
    if route == "get":
        item = await api.get_vector_store(store.id, USER)
    else:
        listing = await api.list_vector_stores(USER)
        item = next(row for row in listing["data"] if row["id"] == store.id)
    assert item["name"] == item["metadata"]["name"] == "current"
    assert item["metadata"]["custom"] == "kept"
    assert item["dimensions"] == 8


async def test_legacy_registration_is_visible_before_first_mutation(provider):
    """Read the owner registry before the new details table has been created."""
    meta.init_meta_db("7")
    meta.register_store("7", "legacy", "registered")
    item = await api.get_vector_store("legacy", USER)
    assert item["name"] == item["metadata"]["name"] == "registered"
    assert provider.scans == 0
