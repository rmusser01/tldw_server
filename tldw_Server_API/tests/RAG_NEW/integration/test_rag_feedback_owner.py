"""RAG routes read and write personalization feedback only as the signed-in user (TASK-18020).

Real SQLite media and real personalization stores sit behind the routes. User 73 has clicked the
matching document, so a request that reaches that user's store shows a raised score.
"""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import ChaCha_Notes_DB_Deps, DB_Deps, Prompts_DB_Deps
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import check_rate_limit, get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import rag_unified as rag_ep
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.RAG.rag_service import analytics_db, analytics_system
from tldw_Server_API.app.core.RAG.rag_service import checkpoint as cp_mod
from tldw_Server_API.app.core.RAG.rag_service.user_personalization_store import UserPersonalizationStore

pytestmark = pytest.mark.integration

CALLER = "42"
OTHER = "73"
ADMIN = "1"
UNKNOWN = "9999"
QUERY = "Rowan observatory"


@pytest.fixture
def rag(media_database, tmp_path, monkeypatch):
    """A client signed in as user 42, with one matching media item."""
    users = tmp_path / "users"
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(users))
    monkeypatch.setenv("IMPLICIT_FEEDBACK_ENABLED", "true")
    monkeypatch.setattr(cp_mod.CheckpointManager, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    # The default analytics database is the checkout's own.
    analytics = analytics_db.AnalyticsDatabase(str(tmp_path / "Analytics.db"))
    monkeypatch.setattr(analytics_system, "get_analytics_db", lambda _path: analytics)
    media_id = media_database.add_media_with_keywords(
        title="Rowan observatory",
        content="Rowan observatory station record.",
        media_type="document",
        keywords=["rowan"],
        owner_user_id=int(CALLER),
    )[0]
    signed_in = SimpleNamespace(id=int(CALLER), roles=[])

    app = FastAPI()
    app.include_router(rag_ep.router)
    app.dependency_overrides.update(
        {
            get_request_user: lambda: User(id=signed_in.id, username="reader", email=None, is_active=True),
            get_auth_principal: lambda: AuthPrincipal(
                kind="user", user_id=signed_in.id, roles=signed_in.roles, permissions=["media.read", "system.logs"]
            ),
            check_rate_limit: lambda: None,
            rag_ep.get_media_db_for_user: lambda: media_database,
            rag_ep.get_chacha_db_for_user: lambda: None,
            rag_ep.get_prompts_db_for_user: lambda: None,
            rag_ep.get_collections_db_for_user: lambda: None,
        }
    )

    # A resumed batch opens its owner's stores itself.
    async def no_store(*_args):
        return None

    monkeypatch.setattr(DB_Deps, "managed_media_db_for_owner", lambda _owner: nullcontext(media_database))
    monkeypatch.setattr(ChaCha_Notes_DB_Deps, "get_chacha_db_for_owner", no_store)
    monkeypatch.setattr(Prompts_DB_Deps, "get_prompts_db_for_user", no_store)

    with TestClient(app) as client:
        yield SimpleNamespace(client=client, users=users, doc=str(media_id), signed_in=signed_in)


def _click(user_id, doc_id):
    assert UserPersonalizationStore(user_id).record_event(event_type="click", doc_id=doc_id, impression=[doc_id])


def _body(**extra):
    return {
        "sources": ["media_db"],
        "search_mode": "fts",
        "enable_reranking": False,
        "enable_cache": False,
        "enable_generation": False,
        "collect_feedback": True,
        "apply_feedback_boost": True,
        **extra,
    }


def _search(rag, **extra):
    response = rag.client.post("/api/v1/rag/search", json=_body(query=QUERY, **extra))
    assert response.status_code == 200, response.text
    assert response.json()["errors"] == []
    return [doc["score"] for doc in response.json()["documents"]]


def _stream(rag, **extra):
    body = _body(query=QUERY, **{"enable_generation": True, **extra})
    response = rag.client.post("/api/v1/rag/search/stream", json=body)
    assert response.status_code == 200, response.text
    events = [json.loads(line) for line in response.text.splitlines() if line]
    (contexts,) = [event["contexts"] for event in events if event["type"] == "contexts"]
    return [context["score"] for context in contexts]


def _batch(rag, **extra):
    response = rag.client.post("/api/v1/rag/batch", json=_body(queries=[QUERY], **extra))
    assert response.status_code == 200, response.text
    (result,) = response.json()["results"]
    assert result["errors"] == []
    return [doc["score"] for doc in result["documents"]]


ROUTES = pytest.mark.parametrize("run", [_search, _stream, _batch])


@ROUTES
@pytest.mark.parametrize("field", ["feedback_user_id", "user_id"])
def test_another_users_feedback_does_not_change_the_callers_scores(rag, run, field):
    plain = run(rag)
    assert len(plain) == 1
    _click(OTHER, rag.doc)
    assert run(rag, **{field: OTHER}) == pytest.approx(plain)


@ROUTES
def test_naming_an_unknown_user_creates_no_directory(rag, run):
    run(rag, feedback_user_id=UNKNOWN)
    assert not (rag.users / UNKNOWN).exists()


@ROUTES
@pytest.mark.parametrize("named", [{}, {"feedback_user_id": "single_user"}, {"feedback_user_id": OTHER}])
def test_the_callers_own_feedback_still_raises_the_score(rag, run, named):
    (plain,) = run(rag)
    _click(CALLER, rag.doc)
    (boosted,) = run(rag, **named)
    assert boosted > plain


@pytest.mark.parametrize(("owner_recorded", "reader"), [(True, CALLER), (False, ADMIN)])
def test_a_resumed_batch_uses_its_owners_feedback_or_else_the_administrators(rag, owner_recorded, reader):
    (plain,) = _batch(rag)
    _click(reader, rag.doc)
    response = rag.client.post("/api/v1/rag/batch", json=_body(queries=[QUERY], enable_checkpoint=True))
    assert response.status_code == 200, response.text
    manager = cp_mod.CheckpointManager()
    done = manager.load_by_id(response.json()["checkpoint_id"])
    config = {**done.config, "feedback_user_id": OTHER}
    metadata = done.metadata if owner_recorded else {}
    stopped = manager.create("rag_batch", total_items=1, config=config, metadata=metadata)

    rag.signed_in.id, rag.signed_in.roles = int(ADMIN), ["admin"]
    resumed = rag.client.post(f"/api/v1/rag/batch/resume/{stopped.checkpoint_id}")

    assert resumed.status_code == 200, resumed.text
    (result,) = resumed.json()["results"]
    assert result["documents"][0]["score"] > plain
    assert not (rag.users / OTHER).exists()


@pytest.mark.parametrize("named", [{}, {"user_id": "single_user"}, {"user_id": OTHER}])
def test_implicit_feedback_is_saved_for_the_signed_in_user(rag, named):
    event = {"event_type": "click", "doc_id": rag.doc, "impression_list": [rag.doc], **named}
    response = rag.client.post("/api/v1/rag/feedback/implicit", json=event)
    assert response.json() == {"ok": True}
    assert UserPersonalizationStore(CALLER).get_prior(rag.doc) > 0
    assert not (rag.users / OTHER).exists()


@pytest.mark.parametrize(("path", "query"), [("batch", {"queries": [QUERY]}), ("search/stream", {"query": QUERY})])
def test_a_principal_without_a_usable_id_is_refused_not_an_error(rag, path, query):
    rag.client.app.dependency_overrides[get_request_user] = lambda: User(id=" ", username="reader")
    body = _body(**{**query, "enable_generation": True})
    assert rag.client.post(f"/api/v1/rag/{path}", json=body).status_code == 401
