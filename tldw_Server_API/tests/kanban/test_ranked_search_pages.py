"""Search a real SQLite board and native Chroma collection without loading an embedding model."""

from types import SimpleNamespace

import chromadb
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.kanban_deps import get_kanban_db_for_user
from tldw_Server_API.app.api.v1.endpoints.kanban import kanban_search
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as cdl
from tldw_Server_API.app.core.Kanban.vector_search import KanbanVectorSearch


@pytest.fixture
def ranked_board(kanban_db, tmp_path, monkeypatch):
    db = kanban_db
    board = db.create_board(name="Main", client_id="b")
    other = db.create_board(name="Other", client_id="o")
    lists = [db.create_list(board_id=b["id"], name="Inbox", client_id=str(b["id"])) for b in (board, other)]
    label = db.create_label(board["id"], "keep", "blue")
    vector = KanbanVectorSearch(
        "1",
        {
            "USER_DB_BASE_DIR": str(tmp_path),
            "chroma_client_settings": {"backend": "stub"},
            "embedding_config": {"default_model_id": "offline"},
        },
    )
    native = chromadb.PersistentClient(path=str(tmp_path / "native")).create_collection("ranked-cards")

    def existing_collection(name: str):
        assert name == vector._collection_name
        return native

    monkeypatch.setattr(vector._manager, "get_or_create_collection", existing_collection)
    monkeypatch.setattr(vector._manager, "get_existing_collection_strict", existing_collection)
    monkeypatch.setattr(cdl, "create_embedding", lambda **_kwargs: [0.0, 0.0])
    monkeypatch.setattr(db, "get_vector_search", lambda: vector)
    rows = []
    vectors = {}
    for i in range(53):
        priority = "low" if i == 49 else "high"
        lst = lists[int(i == 48)]
        card = db.create_card(
            list_id=lst["id"],
            title=f"signal {i}" if i < 50 else f"semantic {i}",
            client_id=f"card-{i}",
            priority=priority,
        )
        cid = card["id"]
        if i < 51:
            rows.append((cid, card["board_id"], priority, i))
        if i in (2, 50, 51):
            db.assign_label_to_card(cid, label["id"])
        if i in (51, 52):
            db.archive_card(cid)
        if i != 0:  # The first lexical card has never been indexed.
            vectors[cid] = (card["board_id"], priority, max(0, 51 - i) // 2)
    vectors[99999] = (board["id"], "high", 0)  # Stale vector for a missing card.
    native.add(
        ids=[f"card_{cid}" for cid in vectors],
        metadatas=[{"card_id": cid, "board_id": b, "priority": p} for cid, (b, p, _) in vectors.items()],
        embeddings=[[float(d), 0.0] for _, _, d in vectors.values()],
    )
    app = FastAPI()
    app.include_router(kanban_search.router, prefix="/kanban")
    app.dependency_overrides[get_kanban_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: User(id=1, username="t", email="t@e.com", is_active=True)
    with TestClient(app) as client:
        yield SimpleNamespace(
            db=db,
            client=client,
            vector=vector,
            board=board["id"],
            label=label["id"],
            rows=rows,
            vectors=vectors,
            native=native,
        )


def page(fixture, mode, offset=0, limit=10, **filters):
    request = {"query": "signal", "search_mode": mode, "offset": offset, "limit": limit, **filters}
    response = fixture.client.post("/kanban/search", json=request)
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_ranked_pages_and_filters(ranked_board, mode):
    f = ranked_board
    for filters in (
        {},
        {"board_id": f.board},
        {"priority": "high"},
        {"board_id": f.board, "priority": "high"},
        {"label_ids": [f.label]},
    ):
        lexical, _ = f.db.search_cards("signal", **filters, limit=100)
        lexical_scores = {r["id"]: 1 - i / len(lexical) for i, r in enumerate(lexical)}
        scores = {}
        for cid, board, priority, i in f.rows:
            if board != filters.get("board_id", board) or priority != filters.get("priority", priority):
                continue
            if filters.get("label_ids") and i not in (2, 50):
                continue
            sim = 1 / (1 + f.vectors[cid][2] ** 2) if cid in f.vectors else 0
            if mode == "vector" and cid in f.vectors:
                scores[cid] = sim
            if mode == "hybrid":
                scores[cid] = (0.6 * lexical_scores[cid] + 0.4 * sim) if cid in lexical_scores else 0.3 * sim
        ranking = sorted(scores, key=lambda cid: (-scores[cid], cid))
        for offset in range(0, len(ranking) + 10, 10):
            result = page(f, mode, offset, **filters)
            assert result["search_mode"] == mode
            assert result["pagination"] == {
                "total": len(ranking),
                "limit": 10,
                "offset": offset,
                "has_more": offset + 10 < len(ranking),
            }
            assert [r["id"] for r in result["results"]] == ranking[offset : offset + 10]


def test_vector_unavailable_uses_requested_fts_page(ranked_board, monkeypatch):
    f = ranked_board
    monkeypatch.setattr(f.db, "get_vector_search", lambda: None)
    reference, count = f.db.search_cards("signal", limit=100)
    assert count == 50
    for mode in ("hybrid", "vector"):
        for offset in range(0, 60, 10):
            result = page(f, mode, offset)
            assert result["search_mode"] == "fts"
            assert result["pagination"]["has_more"] == (offset + 10 < count)
            assert [r["id"] for r in result["results"]] == [r["id"] for r in reference[offset : offset + 10]]


def test_actual_chroma_predicate_survives_both_manager_entrypoints(ranked_board):
    f = ranked_board
    predicate = {"$and": [{"board_id": f.board}, {"priority": "high"}]}
    manager = f.vector._manager
    text = manager.vector_search("offline", collection_name=f.vector._collection_name, k=100, where_filter=predicate)
    computed = manager.query_collection_with_precomputed_embeddings(
        [[0.0, 0.0]],
        n_results=100,
        where_clause=predicate,
        collection_name=f.vector._collection_name,
        include_fields=["metadatas"],
    )
    direct = f.vector.search("offline", board_id=f.board, priority="high", limit=100)
    expected = {cid for cid, (b, p, _) in f.vectors.items() if b == f.board and p == "high"}
    assert {r["metadata"]["card_id"] for r in text} == expected
    assert {m["card_id"] for m in computed["metadatas"][0]} == expected
    assert {r["card_id"] for r in direct} == expected


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_first_page_bounds_queries_and_only_hydrates_its_winner(ranked_board, monkeypatch, mode):
    f = ranked_board
    monkeypatch.setattr(kanban_search, "_SEARCH_BATCH_SIZE", 4)
    # The smallest indexed ID has the best possible similarity. Later ID batches
    # can contribute to the exact total without computing any more distances.
    best = f.rows[1][0]
    f.native.update(ids=[f"card_{best}"], embeddings=[[0.0, 0.0]])
    scored = []
    counted = []
    described = []
    hydrated = []
    fts_pages = []
    embeddings = []

    def embed_once(**kwargs):
        embeddings.append(kwargs["text"])
        return [0.0, 0.0]

    monkeypatch.setattr(cdl, "create_embedding", embed_once)
    query = f.native.query
    get = f.native.get
    fetch = f.db.get_cards_by_ids
    fts = f.db.search_cards

    def record_query(**kwargs):
        scored.append(kwargs["n_results"])
        return query(**kwargs)

    def record_get(**kwargs):
        rows = get(**kwargs)
        # An exact ranking reads the vectors it scores instead of calling query().
        if "embeddings" in kwargs["include"]:
            scored.append(len(rows["ids"]))
        elif kwargs["include"] == ["metadatas"] and kwargs.get("ids"):
            described.append(len(rows["ids"]))
        else:
            counted.append(kwargs["include"])
        return rows

    def record_fetch(**kwargs):
        hydrated.append(kwargs["card_ids"])
        return fetch(**kwargs)

    def record_fts(*args, **kwargs):
        fts_pages.append((kwargs["limit"], kwargs.get("ids_only")))
        return fts(*args, **kwargs)

    monkeypatch.setattr(f.native, "query", record_query)
    monkeypatch.setattr(f.native, "get", record_get)
    monkeypatch.setattr(f.db, "get_cards_by_ids", record_fetch)
    monkeypatch.setattr(f.db, "search_cards", record_fts)
    result = page(f, mode, limit=1)
    assert result["search_mode"] == mode
    assert result["pagination"]["total"] == (50 if mode == "vector" else 51)
    assert hydrated == [[best]]
    assert embeddings == ["signal"]
    assert len(scored) == 1 and scored[0] <= 4, scored  # One batch, though a card may have no vector.
    assert counted and all(fields == [] for fields in counted)
    assert described == scored  # Details are read once, for the rows of that batch only.
    assert all(size <= 4 and ids_only for size, ids_only in fts_pages)
    assert sum(size for size, _ in fts_pages) < 50


def test_archived_lexical_and_semantic_only_cards_are_ranked_once(ranked_board):
    f = ranked_board
    archived = f.rows[-1][0] + 1
    f.db.update_card(archived, title="signal archive")
    lexical, total = f.db.search_cards("signal", include_archived=True, limit=100)
    assert len(lexical) == total == 51
    for mode, count in (("hybrid", 53), ("vector", 52)):
        result = page(f, mode, include_archived=True, limit=100)
        assert result["search_mode"] == mode
        assert result["pagination"]["total"] == count
        ids = [card["id"] for card in result["results"]]
        assert len(set(ids)) == len(ids) == count
        assert archived in ids
        assert 99999 not in ids


def test_get_and_post_agree_on_filtered_ranked_pages(ranked_board):
    f = ranked_board
    for mode in ("vector", "hybrid"):
        response = f.client.get(
            "/kanban/search",
            params={
                "q": "signal",
                "board_id": f.board,
                "priority": "high",
                "search_mode": mode,
                "limit": 3,
                "offset": 2,
            },
        )
        assert response.status_code == 200
        assert response.json() == page(f, mode, board_id=f.board, priority="high", limit=3, offset=2)


def test_repeated_label_selects_the_same_ranked_and_lexical_results(ranked_board):
    f = ranked_board
    for mode in ("vector", "hybrid", "fts"):
        single = page(f, mode, label_ids=[f.label])
        assert single["results"] and single["search_mode"] == mode
        assert page(f, mode, label_ids=[f.label, f.label]) == single
