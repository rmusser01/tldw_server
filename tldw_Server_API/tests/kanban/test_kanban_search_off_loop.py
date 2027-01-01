"""TASK-13950.222: Kanban vector search embeds on a worker thread, through the runtime with the 30-second deadline."""

from __future__ import annotations

import asyncio

import pytest

from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as cdl
from tldw_Server_API.app.core.Embeddings import provider_runtime as rt

pytestmark = pytest.mark.unit


# ---- the search embeds on a worker thread ------------------------------------------------


def test_vector_search_runs_on_a_worker_thread(kanban_search_client, monkeypatch):
    on_loop: list[bool] = []

    def spy(text, user_app_config, model_id_override=None, **_kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop.append(False)
        else:
            on_loop.append(True)
        return [1.0, 0.0]

    monkeypatch.setattr(cdl, "create_embedding", spy)

    get = kanban_search_client.get("/api/v1/kanban/search", params={"q": "calm", "search_mode": "vector"})
    post = kanban_search_client.post("/api/v1/kanban/search", json={"query": "calm", "search_mode": "vector"})

    assert (get.status_code, post.status_code) == (200, 200), (get.text, post.text)
    assert on_loop == [False, False]


# ---- the seam reaches the runtime with the search deadline -------------------------------


def test_kanban_vector_search_passes_the_30_second_deadline(kanban_search_client, monkeypatch):
    from tldw_Server_API.app.core.Embeddings import sync_loop_thread

    deadlines: list[float | None] = []

    def bridge(_args, _kwargs, timeout):
        deadlines.append(timeout)
        return [[1.0, 0.0]]

    monkeypatch.setattr(sync_loop_thread, "run", bridge)

    response = kanban_search_client.get("/api/v1/kanban/search", params={"q": "calm", "search_mode": "vector"})

    assert response.status_code == 200, response.text
    assert deadlines == [rt.REQUEST_TIMEOUT]  # 30 s unless EMBEDDINGS_REQUEST_TIMEOUT says otherwise
