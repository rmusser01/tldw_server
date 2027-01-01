"""TASK-13950.221 (owner decision 8): Kanban vector and hybrid search return the embeddings refusal.

A refusal is the response, with the runtime's status and detail and no keyword results. ``search_mode=fts`` never
embeds, and a provider outage still falls back to keyword search.
"""

from __future__ import annotations

import pytest

from tldw_Server_API.tests.helpers.embedding_policy import (
    DENIAL_CASES,
    deny,
    engine_must_not_run,  # noqa: F401 - a pytest fixture, used by name
    provider_503,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
@pytest.mark.parametrize("case", DENIAL_CASES)
@pytest.mark.usefixtures("engine_must_not_run")
def test_vector_and_hybrid_search_return_the_refusal(case, mode, kanban_search_client):
    status, detail = deny(case)

    get = kanban_search_client.get("/api/v1/kanban/search", params={"q": "calm", "search_mode": mode})
    post = kanban_search_client.post("/api/v1/kanban/search", json={"query": "calm", "search_mode": mode})

    for response in (get, post):
        assert (response.status_code, response.json()) == (status, {"detail": detail})


@pytest.mark.usefixtures("engine_must_not_run")
def test_fts_mode_ignores_the_embeddings_policy(kanban_search_client):
    deny("model_denied")

    response = kanban_search_client.get("/api/v1/kanban/search", params={"q": "calm", "search_mode": "fts"})

    assert response.status_code == 200, response.text
    assert [card["title"] for card in response.json()["results"]] == ["Calm card"]


def test_kanban_degrades_on_a_provider_503_as_before(kanban_search_client, monkeypatch):
    provider_503(monkeypatch)

    response = kanban_search_client.get("/api/v1/kanban/search", params={"q": "calm", "search_mode": "vector"})

    assert response.status_code == 200, response.text
    assert response.json()["search_mode"] == "fts"
    assert [card["title"] for card in response.json()["results"]] == ["Calm card"]
