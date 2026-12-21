import os
import shutil
import tempfile
from contextlib import contextmanager

import numpy as np
import pytest

from tldw_Server_API.app.core.Claims_Extraction.claims_clustering import rebuild_claim_clusters_embeddings
from tldw_Server_API.app.core.Claims_Extraction.claims_embeddings import claim_embedding_id
from tldw_Server_API.app.core.DB_Management.backends.factory import reset_managed_sqlite_backends
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase


class _StubCollection:
    def __init__(self, embedding_map):
        self._embedding_map = embedding_map

    def get(self, ids=None, include=None):  # noqa: D401 - stub for chroma
        result_ids = []
        result_embeddings = []
        for item_id in ids or []:
            if item_id in self._embedding_map:
                result_ids.append(item_id)
                result_embeddings.append(self._embedding_map[item_id])
        return {"ids": result_ids, "embeddings": result_embeddings}


class _StubManager:
    def __init__(self, user_id, user_embedding_config):
        self._collection = user_embedding_config.get("_test_collection")

    def get_or_create_collection(self, name):  # noqa: D401 - stub for chroma
        return self._collection


def _stub_manager_for(collection):
    class _BoundStubManager:
        def __init__(self, user_id, user_embedding_config):
            del user_id, user_embedding_config
            self._collection = collection

        def get_or_create_collection(self, name):  # noqa: D401 - stub for chroma
            del name
            return self._collection

    return _BoundStubManager


def _restore_setting(settings, key, original):
    if original is None:
        settings.pop(key, None)
    else:
        settings[key] = original


@contextmanager
def _temporary_claims_database(tmp_path):
    with tempfile.TemporaryDirectory(prefix="claims_cluster_embed_", dir=tmp_path) as root:
        path = os.path.join(root, "media.db")
        try:
            yield path
        finally:
            # close_connection alone returns the handle to the pool, which still owns the file.
            reset_managed_sqlite_backends(sqlite_targets=[path])


@pytest.fixture
def db_path(tmp_path):
    with _temporary_claims_database(tmp_path) as path:
        yield path


def test_seed_failure_releases_claims_pool_before_directory_cleanup(tmp_path):
    with pytest.raises(RuntimeError, match="seed failure"):
        with _temporary_claims_database(tmp_path) as path:
            db = MediaDatabase(db_path=path, client_id="1")
            pool = db.backend.get_pool()
            db.close_connection()
            raise RuntimeError("seed failure")

    stats = pool.get_stats()
    assert stats["closed"] and not stats["active_connections"]  # nosec B101 -- pytest local pool teardown.
    assert not os.path.exists(os.path.dirname(path))  # nosec B101 -- pytest temporary directory removed.


def _seed_claims_db(db_path):
    db = MediaDatabase(db_path=db_path, client_id="1")
    db.initialize_db()
    content = "Cats are great. Cats are great. Different topic."
    media_id, _, _ = db.add_media_with_keywords(title="Doc", media_type="text", content=content, keywords=None)
    db.upsert_claims(
        [
            {
                "media_id": media_id,
                "chunk_index": 0,
                "span_start": None,
                "span_end": None,
                "claim_text": "Cats are great.",
                "confidence": 0.9,
                "extractor": "heuristic",
                "extractor_version": "v1",
                "chunk_hash": "hash1",
            },
            {
                "media_id": media_id,
                "chunk_index": 0,
                "span_start": None,
                "span_end": None,
                "claim_text": "Cats are very great.",
                "confidence": 0.9,
                "extractor": "heuristic",
                "extractor_version": "v1",
                "chunk_hash": "hash1",
            },
            {
                "media_id": media_id,
                "chunk_index": 0,
                "span_start": None,
                "span_end": None,
                "claim_text": "Different topic.",
                "confidence": 0.9,
                "extractor": "heuristic",
                "extractor_version": "v1",
                "chunk_hash": "hash1",
            },
        ]
    )
    rows = db.execute_query(
        "SELECT id, claim_text, chunk_index FROM Claims WHERE media_id = ? AND deleted = 0 ORDER BY id ASC",
        (media_id,),
    ).fetchall()
    claim_rows = [dict(r) for r in rows]
    db.close_connection()
    return media_id, claim_rows


def test_rebuild_claim_clusters_embeddings(db_path, monkeypatch):


    from tldw_Server_API.app.core.config import settings as app_settings
    from tldw_Server_API.app.core.Claims_Extraction import claims_clustering

    media_id, claim_rows = _seed_claims_db(db_path)
    base_dir = tempfile.mkdtemp(prefix="chroma_user_base_")
    orig_user_db = app_settings.get("USER_DB_BASE_DIR")
    orig_embedding_cfg = app_settings.get("EMBEDDING_CONFIG")
    app_settings["USER_DB_BASE_DIR"] = base_dir

    db = None
    try:
        embeddings = {}
        for row in claim_rows:
            claim_text = row["claim_text"]
            embed_id = claim_embedding_id(media_id, row["chunk_index"], claim_text)
            if "Different" in claim_text:
                embeddings[embed_id] = [0.0, 1.0]
            elif "very" in claim_text:
                embeddings[embed_id] = [0.99, 0.01]
            else:
                embeddings[embed_id] = [1.0, 0.0]

        stub_collection = _StubCollection(embeddings)
        monkeypatch.setattr(claims_clustering, "ChromaDBManager", _stub_manager_for(stub_collection))
        app_settings["EMBEDDING_CONFIG"] = {}

        db = MediaDatabase(db_path=db_path, client_id="1")
        db.initialize_db()
        result = rebuild_claim_clusters_embeddings(
            db=db,
            user_id="1",
            min_size=2,
            similarity_threshold=0.9,
        )
        assert result.get("clusters_created") == 1
        assert result.get("claims_assigned") == 2

        clusters = db.list_claim_clusters("1", limit=10, offset=0)
        assert len(clusters) == 1
        cluster_id = int(clusters[0]["id"])
        members = db.list_claim_cluster_members(cluster_id, limit=10, offset=0)
        assert len(members) == 2
    finally:
        if db is not None:
            try:
                db.close_connection()
            except Exception:
                _ = None
        _restore_setting(app_settings, "USER_DB_BASE_DIR", orig_user_db)
        _restore_setting(app_settings, "EMBEDDING_CONFIG", orig_embedding_cfg)
        try:
            shutil.rmtree(base_dir, ignore_errors=True)
        except Exception:
            _ = None


def test_rebuild_claim_clusters_embeddings_without_embeddings(db_path, monkeypatch):


    from tldw_Server_API.app.core.config import settings as app_settings
    from tldw_Server_API.app.core.Claims_Extraction import claims_clustering

    _seed_claims_db(db_path)
    base_dir = tempfile.mkdtemp(prefix="chroma_user_base_")
    orig_user_db = app_settings.get("USER_DB_BASE_DIR")
    orig_embedding_cfg = app_settings.get("EMBEDDING_CONFIG")
    app_settings["USER_DB_BASE_DIR"] = base_dir

    db = None
    try:
        stub_collection = _StubCollection({})
        monkeypatch.setattr(claims_clustering, "ChromaDBManager", _stub_manager_for(stub_collection))
        app_settings["EMBEDDING_CONFIG"] = {}

        db = MediaDatabase(db_path=db_path, client_id="1")
        db.initialize_db()
        result = rebuild_claim_clusters_embeddings(
            db=db,
            user_id="1",
            min_size=2,
            similarity_threshold=0.9,
        )
        assert result.get("clusters_created") == 0
        assert result.get("status") == "no_embeddings"

        clusters = db.list_claim_clusters("1", limit=10, offset=0)
        assert clusters == []
    finally:
        if db is not None:
            try:
                db.close_connection()
            except Exception:
                _ = None
        _restore_setting(app_settings, "USER_DB_BASE_DIR", orig_user_db)
        _restore_setting(app_settings, "EMBEDDING_CONFIG", orig_embedding_cfg)
        try:
            shutil.rmtree(base_dir, ignore_errors=True)
        except Exception:
            _ = None


@pytest.mark.parametrize("native", [False, True], ids=["list", "ndarray"])
@pytest.mark.parametrize("count", [0, 1, 3])
def test_rebuild_persists_memberships_by_returned_embedding_id(db_path, monkeypatch, tmp_path, native, count):
    from tldw_Server_API.app.core.Claims_Extraction import claims_clustering

    media_id, rows = _seed_claims_db(db_path)
    monkeypatch.setitem(claims_clustering.settings, "USER_DB_BASE_DIR", str(tmp_path))
    selected = rows[:count]
    keys = [claim_embedding_id(media_id, row["chunk_index"], row["claim_text"]) for row in selected]
    vectors = [[1., 0., 0.], [1., 0., 0.], [0., 1., 0.]][:count]

    class Collection:
        def get(self, *, ids, include):
            assert set(keys).issubset(ids)
            return {"ids": keys[::-1], "embeddings": np.array(vectors[::-1]) if native else vectors[::-1]}

    monkeypatch.setattr(claims_clustering, "ChromaDBManager", _stub_manager_for(Collection()))
    db = MediaDatabase(db_path=db_path, client_id="1")
    try:
        result = rebuild_claim_clusters_embeddings(db=db, user_id="1", min_size=1)
        assert result["claims_skipped"] == len(rows) - count
        assert result["claims_assigned"] == count
        if count == 0:
            assert result["status"] == "no_embeddings"
        clusters = db.list_claim_clusters("1")
        memberships = {frozenset(m["id"] for m in db.list_claim_cluster_members(c["id"])) for c in clusters}
        expected = {frozenset(r["id"] for r in selected[:2])} if selected else set()
        if count == 3:
            expected.add(frozenset([selected[2]["id"]]))
        assert memberships == expected
    finally:
        db.close_connection()


@pytest.mark.parametrize("batch_size", [1, 200])
@pytest.mark.parametrize("missing", [False, True])
def test_rebuild_counts_rows_and_fetches_shared_vector_once(db_path, tmp_path, monkeypatch, batch_size, missing):
    """Preserve each claim UUID even when two claims address the same Chroma record."""
    from tldw_Server_API.app.core.Claims_Extraction import claims_clustering

    db = MediaDatabase(db_path=db_path, client_id="1")
    try:
        media_id, _, _ = db.add_media_with_keywords(
            title="Doc", media_type="text", content="Same. Same. Other.", keywords=None
        )
        db.upsert_claims(
            [
                {
                    "media_id": media_id,
                    "chunk_index": 0,
                    "claim_text": text,
                    "extractor": "heuristic",
                    "extractor_version": "v1",
                    "chunk_hash": "hash1",
                }
                for text in ("Same.", "Same.", "Other.")
            ]
        )
        rows = db.list_claims(media_id=media_id)
        assert len({row["uuid"] for row in rows}) == 3
        shared_id = claim_embedding_id(media_id, 0, "Same.")
        other_id = claim_embedding_id(media_id, 0, "Other.")
        vectors = {other_id: [0.0, 1.0]}
        if not missing:
            vectors[shared_id] = [1.0, 0.0]
        requests = []

        class Collection(_StubCollection):
            def get(self, ids, include):
                requests.extend(ids)
                if len(set(ids)) != len(ids):
                    raise ValueError("Repeated embedding ID")
                return super().get(ids[::-1], include)

        monkeypatch.setattr(claims_clustering, "ChromaDBManager", _stub_manager_for(Collection(vectors)))
        monkeypatch.setitem(claims_clustering.settings, "USER_DB_BASE_DIR", str(tmp_path))
        monkeypatch.setitem(claims_clustering.settings, "CLAIMS_CLUSTER_BATCH_SIZE", batch_size)
        result = rebuild_claim_clusters_embeddings(db=db, user_id="1", min_size=1, similarity_threshold=1.0)

        assert sorted(requests) == sorted([shared_id, other_id])
        assert result["claims_skipped"] == (2 if missing else 0)
        expected = {row["uuid"] for row in rows if not missing or row["claim_text"] == "Other."}
        members = [row for row in db.list_claims(media_id=media_id) if row["claim_cluster_id"] is not None]
        assert {row["uuid"] for row in members} == expected
        assert result["clusters_created"] == (1 if missing else 2)
    finally:
        db.close_connection()
