from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi import status

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


@pytest.mark.integration
def test_conversation_tree_pagination_and_truncation(
    test_client,
    chacha_db: CharactersRAGDB,
    auth_headers,
):
    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user

    character_id = chacha_db.add_character_card(
        {
            "name": "Tree Character",
            "description": "desc",
            "personality": "helpful",
            "system_prompt": "You are helpful.",
            "client_id": "1",
        }
    )
    conversation_id = chacha_db.add_conversation(
        {
            "character_id": character_id,
            "title": "Tree Conversation",
            "client_id": "1",
        }
    )

    base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    root_1 = chacha_db.add_message(
        {
            "conversation_id": conversation_id,
            "sender": "user",
            "content": "Root 1",
            "client_id": "1",
            "timestamp": base_time.isoformat(),
        }
    )
    child_1 = chacha_db.add_message(
        {
            "conversation_id": conversation_id,
            "parent_message_id": root_1,
            "sender": "assistant",
            "content": "Child 1",
            "client_id": "1",
            "timestamp": (base_time + timedelta(minutes=1)).isoformat(),
        }
    )
    chacha_db.add_message(
        {
            "conversation_id": conversation_id,
            "parent_message_id": child_1,
            "sender": "user",
            "content": "Grandchild",
            "client_id": "1",
            "timestamp": (base_time + timedelta(minutes=2)).isoformat(),
        }
    )
    root_2 = chacha_db.add_message(
        {
            "conversation_id": conversation_id,
            "sender": "user",
            "content": "Root 2",
            "client_id": "1",
            "timestamp": (base_time + timedelta(hours=1)).isoformat(),
        }
    )
    assert root_1 and root_2

    def override_get_db():
        return chacha_db

    test_client.app.dependency_overrides[get_chacha_db_for_user] = override_get_db
    try:
        resp = test_client.get(
            f"/api/v1/chat/conversations/{conversation_id}/tree",
            params={"limit": 1, "offset": 0, "max_depth": 1},
            headers=auth_headers,
        )

        assert resp.status_code == status.HTTP_200_OK, resp.text
        data = resp.json()
        assert data["pagination"]["total_root_threads"] == 2
        assert data["pagination"]["has_more"] is True
        assert data["depth_cap"] == 1
        assert len(data["root_threads"]) == 1
        root = data["root_threads"][0]
        assert root["id"] == root_1
        assert root["truncated"] is True
        assert root["children"] == []
    finally:
        test_client.app.dependency_overrides.pop(get_chacha_db_for_user, None)


@pytest.mark.integration
def test_chat_analytics_pagination_edges(
    test_client,
    chacha_db: CharactersRAGDB,
    auth_headers,
):
    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user

    character_id = chacha_db.add_character_card(
        {
            "name": "Analytics Character",
            "description": "desc",
            "personality": "helpful",
            "system_prompt": "You are helpful.",
            "client_id": "1",
        }
    )
    conv_a = chacha_db.add_conversation(
        {
            "character_id": character_id,
            "title": "Analytics A",
            "state": "in-progress",
            "client_id": "1",
        }
    )
    conv_b = chacha_db.add_conversation(
        {
            "character_id": character_id,
            "title": "Analytics B",
            "state": "in-progress",
            "client_id": "1",
        }
    )

    day_one = datetime.now(timezone.utc) - timedelta(days=2)
    day_two = datetime.now(timezone.utc) - timedelta(days=1)
    chacha_db.execute_query(
        "UPDATE conversations SET last_modified = ? WHERE id = ?",
        (day_one.isoformat(), conv_a),
        commit=True,
    )
    chacha_db.execute_query(
        "UPDATE conversations SET last_modified = ? WHERE id = ?",
        (day_two.isoformat(), conv_b),
        commit=True,
    )

    def override_get_db():
        return chacha_db

    test_client.app.dependency_overrides[get_chacha_db_for_user] = override_get_db
    try:
        start_date = (day_one - timedelta(days=1)).date().isoformat()
        end_date = (day_two + timedelta(days=1)).date().isoformat()
        params = {
            "start_date": start_date,
            "end_date": end_date,
            "bucket_granularity": "day",
            "limit": 1,
            "offset": 0,
        }
        resp = test_client.get("/api/v1/chat/analytics", params=params, headers=auth_headers)
        assert resp.status_code == status.HTTP_200_OK, resp.text
        data = resp.json()
        assert data["pagination"]["total"] >= 2
        assert data["pagination"]["has_more"] is True

        params["offset"] = 1
        resp_page_2 = test_client.get("/api/v1/chat/analytics", params=params, headers=auth_headers)
        assert resp_page_2.status_code == status.HTTP_200_OK, resp_page_2.text
        data_page_2 = resp_page_2.json()
        assert data_page_2["pagination"]["offset"] == 1
    finally:
        test_client.app.dependency_overrides.pop(get_chacha_db_for_user, None)


@pytest.fixture(params=["sqlite", "postgres"])
def tree_db(tmp_path, request):
    """Exercise the same tree queries against both supported backends."""
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    try:
        db = CharactersRAGDB(tmp_path / "tree.db", client_id="1", owner_user_id="1", backend=backend)
        try:
            yield db
        finally:
            db.close_all_connections()
    finally:
        if backend is not None:
            backend.get_pool().close_all()


@pytest.mark.integration
def test_conversation_tree_respects_message_cap(test_client, tree_db, auth_headers, monkeypatch):
    """A wide sibling list must not displace an earlier subtree or load hidden content."""
    from types import SimpleNamespace

    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
    from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

    cap = 5
    monkeypatch.setattr(chat_endpoint, "TREE_MESSAGE_CAP_DEFAULT", cap)
    monkeypatch.setattr(chat_endpoint, "TREE_MESSAGE_CAP_MAX", cap)
    monkeypatch.setitem(test_client.app.dependency_overrides, get_chacha_db_for_user, lambda: tree_db)
    foreign = tree_db.add_conversation({"title": "Other owner", "client_id": "2"})
    tree_db.workspace_store.upsert_workspace("ws-1", "Tree workspace")
    conversation = tree_db.add_conversation(
        {"title": "Wide", "client_id": "1", "scope_type": "workspace", "workspace_id": "ws-1"}
    )
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)

    def add(label, parent=None):
        return tree_db.add_message(
            {
                "conversation_id": conversation,
                "parent_message_id": parent,
                "sender": "user",
                "content": str(label),
                "timestamp": (base + timedelta(seconds=label)).isoformat(),
            }
        )

    add(0)
    root = add(1)
    first = add(2, root)
    deep = add(3, first)
    add(4, deep)
    second = add(5, root)
    for i in range(6, 46):
        add(i, root)
        add(i + 100, second)
    last = add(46)
    execute = tree_db.execute_query
    content_ids = []
    binds = []

    def observe(query, params=None, **kwargs):
        cursor = execute(query, params, **kwargs)
        sql = query.lower()
        if "from messages" not in sql:
            return cursor
        binds.append(len(params or ()))
        if "content" not in sql:
            return cursor
        rows = cursor.fetchall()
        content_ids.extend(row["id"] for row in rows)
        return SimpleNamespace(description=cursor.description, fetchall=lambda: rows)

    monkeypatch.setattr(tree_db, "execute_query", observe)
    scope = {"scope_type": "workspace", "workspace_id": "ws-1"}
    for mount in ("chat", "chats"):
        url = f"/api/v1/{mount}/conversations/{conversation}/tree"
        content_ids.clear()
        binds.clear()
        other = f"/api/v1/{mount}/conversations/{foreign}/tree"
        assert test_client.get(other, headers=auth_headers).status_code == 403
        assert test_client.get(url, headers=auth_headers).status_code == 404
        assert not content_ids

        response = test_client.get(url, params={**scope, "limit": 2, "offset": 1, "max_depth": 4}, headers=auth_headers)
        assert response.status_code == 200, response.text
        page = response.json()
        assert page["pagination"] == {"total_root_threads": 3, "limit": 2, "offset": 1, "has_more": True}
        (node,) = page["root_threads"]
        assert node["id"] == root and node["truncated"]
        left, right = node["children"]
        assert left["id"] == first and not left["truncated"]
        assert left["children"][0]["children"][0]["content"] == "4"
        assert right["id"] == second and right["truncated"] and not right["children"]
        assert len(content_ids) == cap
        assert max(binds) <= cap + 1

        content_ids.clear()
        response = test_client.get(url, params={**scope, "offset": 1, "max_depth": 1}, headers=auth_headers)
        assert response.status_code == 200, response.text
        roots = response.json()["root_threads"]
        assert [(item["id"], item["truncated"]) for item in roots] == [(root, True), (last, False)]
        assert not response.json()["pagination"]["has_more"]
        assert len(content_ids) == 2 and set(content_ids) == {root, last}


@pytest.mark.integration
def test_chat_analytics_range_limit(
    test_client,
    chacha_db: CharactersRAGDB,
    auth_headers,
):
    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user

    character_id = chacha_db.add_character_card(
        {
            "name": "Range Character",
            "description": "desc",
            "personality": "helpful",
            "system_prompt": "You are helpful.",
            "client_id": "1",
        }
    )
    chacha_db.add_conversation(
        {
            "character_id": character_id,
            "title": "Range Conversation",
            "state": "in-progress",
            "client_id": "1",
        }
    )

    def override_get_db():
        return chacha_db

    test_client.app.dependency_overrides[get_chacha_db_for_user] = override_get_db
    try:
        start_date = (datetime.now(timezone.utc) - timedelta(days=190)).date().isoformat()
        end_date = datetime.now(timezone.utc).date().isoformat()
        resp = test_client.get(
            "/api/v1/chat/analytics",
            params={"start_date": start_date, "end_date": end_date, "bucket_granularity": "day"},
            headers=auth_headers,
        )
        assert resp.status_code == status.HTTP_400_BAD_REQUEST, resp.text
    finally:
        test_client.app.dependency_overrides.pop(get_chacha_db_for_user, None)
