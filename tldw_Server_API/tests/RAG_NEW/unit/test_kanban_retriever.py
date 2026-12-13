import asyncio

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.DB_Management.Kanban_DB import KanbanDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import (
    KanbanDBRetriever,
    MultiDatabaseRetriever,
    RetrievalConfig,
)
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource
from tldw_Server_API.tests.helpers.embedding_policy import (
    DENIED_MODEL,
    deny,
    engine_must_not_run,  # noqa: F401 - a pytest fixture, used by name
    record_runtime_calls,
)


pytestmark = pytest.mark.unit


@pytest.fixture
def kanban_db(tmp_path, monkeypatch):
    base_dir = tmp_path / "user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    db_path = DatabasePaths.get_kanban_db_path("1")
    db = KanbanDB(db_path=str(db_path), user_id="1")
    yield db
    db.close()


@pytest.fixture
def sample_card(kanban_db):
    board = kanban_db.create_board(name="Test Board", client_id="board-1")
    lst = kanban_db.create_list(board_id=board["id"], name="Todo", client_id="list-1")
    return kanban_db.create_card(
        list_id=lst["id"],
        title="RAG Card",
        description="Hello from kanban",
        client_id="card-1",
    )


@pytest.mark.asyncio
async def test_kanban_retriever_fts(kanban_db, sample_card):
    retriever = KanbanDBRetriever(
        db_path=str(kanban_db.db_path),
        config=RetrievalConfig(max_results=5, use_fts=True, use_vector=False),
        user_id="1",
    )
    docs = await retriever.retrieve("RAG")
    assert docs
    doc = docs[0]
    assert doc.source == DataSource.KANBAN
    assert "RAG Card" in doc.content
    assert doc.metadata.get("card_id") == sample_card["id"]


def test_multi_retriever_includes_kanban(kanban_db):
    retriever = MultiDatabaseRetriever({"kanban_db": str(kanban_db.db_path)}, user_id="1")
    assert DataSource.KANBAN in retriever.retrievers


# ---- TASK-13950.222 fix round 1 (I1): vector retrieval over Kanban embeds off the event loop ----------------------


@pytest.fixture
def vector_kanban(tmp_path, monkeypatch):
    """A card DB whose vector index is a real KanbanVectorSearch (stub Chroma client) holding one card's vector.

    The card's text shares no word with the query, so only the vector search can find it.
    """
    from tldw_Server_API.app.core.Kanban.vector_search import KanbanVectorSearch

    base_dir = tmp_path / "user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    model_id = f"huggingface:{DENIED_MODEL}"
    vectors = {
        "USER_DB_BASE_DIR": str(tmp_path / "vectors"),
        "embedding_config": {
            "default_model_id": model_id,
            "models": {model_id: {"provider": "huggingface", "model_name_or_path": DENIED_MODEL}},
        },
        "chroma_client_settings": {"backend": "stub"},
    }
    db = KanbanDB(
        db_path=str(DatabasePaths.get_kanban_db_path("1")),
        user_id="1",
        vector_search_factory=lambda user_id, _config: KanbanVectorSearch(user_id, vectors),
    )
    board = db.create_board(name="Board", client_id="board-v")
    card_list = db.create_list(board_id=board["id"], name="Todo", client_id="list-v")
    card = db.create_card(list_id=card_list["id"], title="Quarterly roadmap", client_id="card-v")
    index = db.get_vector_search()
    index._manager.store_in_chroma(
        collection_name=index._collection_name,
        texts=["Quarterly roadmap"],
        embeddings=[[1.0, 0.0]],
        ids=[f"card_{card['id']}"],
        metadatas=[{"card_id": card["id"], "board_id": board["id"], "list_id": card_list["id"]}],
    )
    yield db, card
    db.close()


def _vector_retriever(db: KanbanDB, *, use_fts: bool) -> KanbanDBRetriever:
    return KanbanDBRetriever(
        None, config=RetrievalConfig(max_results=5, use_fts=use_fts, use_vector=True), user_id="1", kanban_db=db
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_fts", [False, True], ids=["vector", "hybrid"])
async def test_vector_retrieval_embeds_off_the_event_loop(use_fts, vector_kanban, monkeypatch):
    from tldw_Server_API.app.core.Embeddings import ChromaDB_Library

    db, card = vector_kanban
    runtime_calls = record_runtime_calls(monkeypatch)
    seam = ChromaDB_Library.create_embedding
    on_loop: list[bool] = []

    def spy(*args, **kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop.append(False)
        else:
            on_loop.append(True)
        return seam(*args, **kwargs)

    monkeypatch.setattr(ChromaDB_Library, "create_embedding", spy)

    docs = await _vector_retriever(db, use_fts=use_fts).retrieve("semantic neighbour")

    assert [doc.metadata.get("card_id") for doc in docs] == [card["id"]]
    assert on_loop == [False]
    assert [call["thread"] for call in runtime_calls] == ["embeddings-sync-loop"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("engine_must_not_run")
async def test_a_refused_kanban_vector_retrieval_is_the_rag_answer(vector_kanban):
    # Kanban is a propagating caller (owner decision 8): the refusal is the request's answer, not a source outage.
    db, _card = vector_kanban
    status, detail = deny("model_denied")
    multi = MultiDatabaseRetriever({}, user_id="1")
    multi.retrievers[DataSource.KANBAN] = KanbanDBRetriever(None, user_id="1", kanban_db=db)
    failures: set[DataSource] = set()

    with pytest.raises(HTTPException) as refused:
        await multi.retrieve(
            "semantic neighbour",
            sources=[DataSource.KANBAN],
            config=RetrievalConfig(max_results=5, use_fts=True, use_vector=True),
            source_failures=failures,
        )

    assert (refused.value.status_code, refused.value.detail, failures) == (status, detail, set())
