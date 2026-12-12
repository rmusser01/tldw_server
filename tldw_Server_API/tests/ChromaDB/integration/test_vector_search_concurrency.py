"""Query embedding should leave the persistent Chroma store available to other managers."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as chroma

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("change", ["upsert", "delete", "replace", "close"])
def test_search_reads_live_collection_after_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """A peer can read and write the same store while the query provider waits."""
    config = {
        "USER_DB_BASE_DIR": str(tmp_path),
        "embedding_config": {"default_model_id": "manual"},
        "chroma_client_settings": {"backend": "persistent", "storage_lock_timeout": 2},
    }
    started = Event()
    resume = Event()

    def embed(**_kwargs: object) -> list[float]:
        started.set()
        if not resume.wait(timeout=30):
            raise TimeoutError("peer operation never released the test provider")
        return [1.0, 0.0]

    monkeypatch.setattr(chroma, "create_embedding", embed)
    with (
        chroma.ChromaDBManager("7", config) as searcher,
        chroma.ChromaDBManager("7", config) as peer,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        collection = peer.get_or_create_collection("notes")
        collection.upsert(ids=["old"], documents=["original"], embeddings=[[0.0, 1.0]])
        search = pool.submit(searcher.vector_search, "query", "notes", k=2)
        try:
            assert started.wait(timeout=15)
            assert peer.count_items_in_collection("notes") == 1
            if change in {"delete", "replace"}:
                peer.delete_collection("notes")
            if change == "close":
                searcher.close()
            elif change != "delete":
                peer.get_or_create_collection("notes").upsert(
                    ids=["new"], documents=["closest"], embeddings=[[1.0, 0.0]]
                )
        finally:
            resume.set()

        if change == "close":
            with pytest.raises(chroma.ChromaStorageError, match="vector_closed"):
                search.result(timeout=15)
            return

        results = search.result(timeout=15)
        expected = {"upsert": ["new", "old"], "delete": [], "replace": ["new"]}
        assert [item["id"] for item in results] == expected[change]
        if change == "delete":
            assert not peer.list_collections()
