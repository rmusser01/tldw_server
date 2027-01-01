"""Mounted literal GET operations must win over sibling resource-ID routes."""

from uuid import uuid4

import httpx
import pytest
from cachetools import LRUCache

from tldw_Server_API.app.api.v1.API_Deps import kanban_deps
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user_id
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_single_user_instance
from tldw_Server_API.app.core.Chat.document_generator import DocumentGeneratorService, DocumentType
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.jobs_adapter import PromptStudioJobsAdapter
from tldw_Server_API.tests.helpers.app_main_state import app_main_isolated, reload_app_main

pytestmark = pytest.mark.integration


@pytest.fixture
async def api(tmp_path, monkeypatch, auth_headers):
    """Use the full route table, real single-user authentication and temporary SQLite stores."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'auth.db'}")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("MINIMAL_TEST_APP", "0")
    monkeypatch.setenv("ULTRA_MINIMAL_APP", "0")
    monkeypatch.setenv("TEST_MODE", "0")
    monkeypatch.setenv("TLDW_TEST_MODE", "0")
    with app_main_isolated():
        transport = httpx.ASGITransport(app=reload_app_main().app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test", headers=auth_headers) as client:
            yield client


@pytest.fixture
def isolated_kanban_cache(monkeypatch):
    # The production cache is keyed by user ID alone, independent of USER_DB_BASE_DIR.
    monkeypatch.setattr(kanban_deps, "_kanban_db_instances", LRUCache(maxsize=1))
    monkeypatch.setattr(kanban_deps, "_kanban_db_health_checks", {})
    yield
    kanban_deps.close_all_kanban_db_instances()


async def test_document_statistics_and_numeric_detail(api):
    db = await get_chacha_db_for_user_id(get_single_user_instance().id)
    document_id = DocumentGeneratorService(db).create_manual_document(
        title="Project summary", content="A short summary.", document_type=DocumentType.SUMMARY,
        provider="local", model="fixture-model", conversation_id="fixture-conversation", token_count=3,
    )
    base = "/api/v1/chat/documents"
    detail = await api.get(f"{base}/{document_id}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["title"] == "Project summary"

    response = await api.get(f"{base}/statistics")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "total_documents": 1,
        "by_type": {"summary": 1},
        "by_provider": {"local": 1},
        "average_generation_time_ms": 0,
        "total_tokens_used": 3,
        "last_generated": detail.json()["created_at"],
        "most_used_model": "fixture-model",
    }
    invalid_id = await api.get(f"{base}/not-an-id")
    assert invalid_id.status_code == 422
    assert invalid_id.json()["detail"][0]["loc"] == ["path", "document_id"]
    assert (await api.get(f"{base}/{document_id + 1}")).status_code == 404
    assert (await api.post(f"{base}/statistics")).status_code == 405


async def test_card_search_by_get_and_post_and_numeric_detail(api, isolated_kanban_cache):
    base = "/api/v1/kanban"
    board = await api.post(f"{base}/boards", json={"name": "Release", "client_id": "release-board"})
    assert board.status_code == 201, board.text
    board_id = board.json()["id"]
    column = await api.post(
        f"{base}/boards/{board_id}/lists", json={"name": "To do", "client_id": "release-list"}
    )
    assert column.status_code == 201, column.text
    card = await api.post(
        f"{base}/lists/{column.json()['id']}/cards",
        json={"title": "Prepare itinerary", "client_id": "release-card"},
    )
    assert card.status_code == 201, card.text
    card_id = card.json()["id"]
    detail = await api.get(f"{base}/cards/{card_id}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["title"] == "Prepare itinerary"

    search = f"{base}/cards/search"
    post_result = await api.post(search, json={"query": "itinerary", "board_id": board_id, "limit": 10})
    assert post_result.status_code == 200, post_result.text
    response = await api.get(search, params={"q": "itinerary", "board_id": board_id, "limit": 10})
    assert response.status_code == 200, response.text
    assert response.json() == post_result.json()
    assert [c["id"] for c in response.json()["cards"]] == [card_id]
    assert response.json()["pagination"] == {"limit": 10, "offset": 0, "total": 1, "has_more": False}
    invalid_id = await api.get(f"{base}/cards/not-an-id")
    assert invalid_id.status_code == 422
    assert invalid_id.json()["detail"][0]["loc"] == ["path", "card_id"]
    assert (await api.get(f"{base}/cards/{card_id + 1}")).status_code == 404


async def test_optimization_strategies_and_string_job_status(api):
    base = "/api/v1/prompt-studio/optimizations"
    created = PromptStudioJobsAdapter().create_job(
        user_id=str(get_single_user_instance().id), job_type="optimization",
        entity_id=3, payload={"optimization_uuid": str(uuid4())},
    )
    response = await api.get(f"{base}/strategies")
    assert response.status_code == 200, response.text
    assert response.json()["success"] is True
    assert "iterative" in {entry["name"] for entry in response.json()["data"]}

    status = await api.get(f"{base}/{created['uuid']}")
    assert status.status_code == 200, status.text
    assert status.json()["id"] == created["uuid"]
    assert status.json()["job_type"] == "optimization"
    assert status.json()["status"] == "queued"
    missing = await api.get(f"{base}/missing-job")
    assert missing.status_code == 404
    assert missing.json()["detail"] == "Job not found"
    assert (await api.post(f"{base}/strategies")).status_code == 405
