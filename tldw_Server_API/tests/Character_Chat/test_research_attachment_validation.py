"""Research run visibility and read counts through the mounted settings API."""

from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions as sessions
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
from tldw_Server_API.tests.Character_Chat.test_chat_settings_endpoints import _valid_attachment

pytestmark = pytest.mark.integration
PATH = "/api/v1/chats/research-chat/settings"


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """Resolve real, isolated research session stores for each user."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    return ResearchSessionsDB.for_user("1")


def _create_run(runs: ResearchSessionsDB, owner: str = "1", status: str = "completed") -> str:
    return runs.create_session(
        owner_user_id=owner,
        query="Compare evidence",
        source_policy="balanced",
        autonomy_mode="checkpointed",
        limits_json={},
        status=status,
        phase="completed" if status == "completed" else "collecting",
    ).id


@contextmanager
def _chat(tmp_path, owner: str = "1", *, stored: dict | None = None):
    db = CharactersRAGDB(tmp_path / f"chat-{owner}.db", client_id=owner)
    try:
        db.add_conversation({"id": "research-chat", "client_id": owner, "title": "Research"})
        if stored:
            db.upsert_conversation_settings("research-chat", stored)
        app = FastAPI()
        app.include_router(sessions.router, prefix="/api/v1/chats")
        app.dependency_overrides[sessions.get_chacha_db_for_user] = lambda: db
        app.dependency_overrides[sessions.get_request_user] = lambda: SimpleNamespace(id=int(owner))
        app.dependency_overrides[sessions.require_expected_user] = lambda: None
        with TestClient(app) as client:
            yield client
    finally:
        db.close_all_connections()


def _observe_reads(monkeypatch):
    """Count constructors and session lookups while retaining the real SQLite reads."""
    opened, reads = [], []
    init = ResearchSessionsDB.__init__
    get_session = ResearchSessionsDB.get_session

    def tracked_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        opened.append(self.db_path)

    def tracked_read(self, session_id):
        reads.append(session_id)
        return get_session(self, session_id)

    monkeypatch.setattr(ResearchSessionsDB, "__init__", tracked_init)
    monkeypatch.setattr(ResearchSessionsDB, "get_session", tracked_read)
    return opened, reads


def _repeated(run_id: str) -> dict:
    entry = {**_valid_attachment(run_id=run_id), "research_url": "/stale"}
    return {
        "deepResearchAttachment": entry,
        "deepResearchPinnedAttachment": entry,
        "deepResearchAttachmentHistory": [entry, entry, entry],
    }


def test_put_reuses_run_status_for_incoming_and_merged_settings(runs, tmp_path, monkeypatch):
    run_id, older = _create_run(runs), _create_run(runs)
    stored = {"deepResearchAttachmentHistory": [_valid_attachment(run_id=older)]}
    with _chat(tmp_path, stored=stored) as client:
        opened, reads = _observe_reads(monkeypatch)
        result = client.put(PATH, json={"settings": _repeated(run_id)})
        assert result.status_code == 200, result.text
        settings = result.json()["settings"]
        assert settings["deepResearchAttachment"]["research_url"] == f"/research?run={run_id}"
        assert settings["deepResearchPinnedAttachment"]["run_id"] == run_id
        assert [item["run_id"] for item in settings["deepResearchAttachmentHistory"]] == [older]
        assert (len(opened), Counter(reads)) == (1, Counter([run_id, older]))


@pytest.mark.parametrize("kind", ["missing", "other_owner", "running"])
def test_invalid_references_strip_on_get_and_fail_on_put(runs, tmp_path, monkeypatch, kind):
    run_id = "absent"
    if kind == "other_owner":
        run_id = _create_run(runs, owner="2")
    elif kind == "running":
        run_id = _create_run(runs, status="running")
    stored = _repeated(run_id)
    with _chat(tmp_path, stored=stored) as client:
        opened, reads = _observe_reads(monkeypatch)
        result = client.get(PATH)
        assert result.status_code == 200, result.text
        assert stored.keys().isdisjoint(result.json()["settings"])
        assert (len(opened), reads) == (1, [run_id])
        rejected = client.put(PATH, json={"settings": stored})
        assert rejected.status_code == 422, rejected.text
        reason = (
            "Attachment must reference a completed deep research run"
            if kind == "running"
            else "Expected an owned completed deep research run"
        )
        assert rejected.json()["detail"] == f"Invalid deepResearchAttachment.run_id. {reason}"
        assert (len(opened), reads) == (2, [run_id, run_id])


def test_research_validation_is_fresh_for_each_owner_and_request(runs, tmp_path, monkeypatch):
    run_id = _create_run(runs)
    body = {"settings": _repeated(run_id)}
    with _chat(tmp_path) as client, _chat(tmp_path, "2") as other:
        opened, reads = _observe_reads(monkeypatch)
        assert client.get(PATH).status_code == 200
        assert not opened
        assert client.put(PATH, json=body).status_code == 200
        rejected = other.put(PATH, json=body)
        assert rejected.status_code == 422
        assert "Expected an owned completed" in rejected.json()["detail"]
        assert opened == [runs.db_path, DatabasePaths.get_research_sessions_db_path("2")]
        assert reads == [run_id, run_id]

        runs.update_status(run_id, status="failed")
        reads.clear()  # The status update reads back its own row.
        result = client.get(PATH)
        assert result.status_code == 200
        assert "deepResearchAttachment" not in result.json()["settings"]
        assert reads == [run_id]
