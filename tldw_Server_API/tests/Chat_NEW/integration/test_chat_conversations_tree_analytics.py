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


@pytest.fixture(params=["sqlite", "postgresql"])
def tree_db(tmp_path, request):
    """Exercise the same tree queries against SQLite and RLS-enforced PostgreSQL."""
    if request.param == "sqlite":
        db = CharactersRAGDB(tmp_path / "tree.db", client_id="1", owner_user_id="1")
        try:
            foreign = db.add_conversation({"title": "Other owner", "client_id": "2"})
            yield request.param, db, foreign
        finally:
            db.close_all_connections()
        return

    backend = request.getfixturevalue("pg_restricted_backend")
    db = CharactersRAGDB(":memory:", client_id="1", owner_user_id="1", backend=backend)
    other_db = CharactersRAGDB(":memory:", client_id="2", owner_user_id="2", backend=backend)
    try:
        foreign = other_db.add_conversation({"title": "Other owner", "client_id": "2"})
        other_db.add_message(
            {
                "conversation_id": foreign,
                "sender": "user",
                "content": "foreign-secret",
                "timestamp": datetime(2024, 1, 1, tzinfo=timezone.utc).isoformat(),
            }
        )
        yield request.param, db, foreign
    finally:
        other_db.close_all_connections()
        db.close_all_connections()


@pytest.fixture
def tree_cap_client(test_client, tree_db, monkeypatch):
    """Configure the mounted app with tree_db and a tight message cap for tree cap tests."""
    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
    from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

    backend_name, db, foreign = tree_db
    cap = 5
    monkeypatch.setattr(chat_endpoint, "TREE_MESSAGE_CAP_DEFAULT", cap)
    monkeypatch.setattr(chat_endpoint, "TREE_MESSAGE_CAP_MAX", cap)
    monkeypatch.setitem(test_client.app.dependency_overrides, get_chacha_db_for_user, lambda: db)
    return backend_name, db, foreign, cap


@pytest.mark.integration
def test_conversation_tree_respects_message_cap(test_client, tree_cap_client, auth_headers, monkeypatch):
    """A wide sibling list must not displace an earlier subtree or load hidden content."""
    from types import SimpleNamespace

    backend_name, tree_db, foreign, cap = tree_cap_client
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
    expected_foreign_status = 404 if backend_name == "postgresql" else 403
    if backend_name == "postgresql":
        assert (
            tree_db.message_store.get_message_tree_page(
                foreign, limit=10, offset=0, max_depth=4, node_limit=10
            )
            == []
        )
    for mount in ("chat", "chats"):
        url = f"/api/v1/{mount}/conversations/{conversation}/tree"
        content_ids.clear()
        binds.clear()
        other = f"/api/v1/{mount}/conversations/{foreign}/tree"
        assert test_client.get(other, headers=auth_headers).status_code == expected_foreign_status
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
        assert max(binds) <= cap + (2 if backend_name == "postgresql" else 1)

        content_ids.clear()
        response = test_client.get(url, params={**scope, "offset": 1, "max_depth": 1}, headers=auth_headers)
        assert response.status_code == 200, response.text
        roots = response.json()["root_threads"]
        assert [(item["id"], item["truncated"]) for item in roots] == [(root, True), (last, False)]
        assert not response.json()["pagination"]["has_more"]
        assert len(content_ids) == 2 and set(content_ids) == {root, last}

        overflow = test_client.get(url, params={**scope, "offset": 2**63}, headers=auth_headers)
        assert overflow.status_code == 200, overflow.text
        overflow_data = overflow.json()
        assert overflow_data["root_threads"] == []
        assert overflow_data["pagination"]["has_more"] is False


@pytest.mark.integration
def test_message_tree_page_batching_and_validation(chacha_db: CharactersRAGDB):
    """Hydrating >400 nodes chunks bind parameters cleanly and invalid bounds fail fast."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import InputError

    conversation = chacha_db.add_conversation({"title": "Batch", "client_id": "1"})
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    expected_ids = [
        chacha_db.add_message(
            {
                "conversation_id": conversation,
                "parent_message_id": None,
                "sender": "user",
                "content": f"msg-{i}",
                "timestamp": (base + timedelta(seconds=i)).isoformat(),
            }
        )
        for i in range(425)
    ]
    rows = chacha_db.message_store.get_message_tree_page(
        conversation, limit=500, offset=0, max_depth=2, node_limit=425
    )
    assert [row["id"] for row in rows] == expected_ids
    assert chacha_db.message_store.get_message_tree_page(
        conversation, limit=10, offset=2**63, max_depth=2, node_limit=10
    ) == []
    for bad_kwargs in (
        {"limit": 0, "offset": 0, "max_depth": 1, "node_limit": 1},
        {"limit": 1, "offset": -1, "max_depth": 1, "node_limit": 1},
        {"limit": 1, "offset": 0, "max_depth": 0, "node_limit": 1},
        {"limit": 1, "offset": 0, "max_depth": 1, "node_limit": 0},
    ):
        with pytest.raises(InputError):
            chacha_db.message_store.get_message_tree_page(conversation, **bad_kwargs)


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


@pytest.fixture(params=["sqlite", "postgresql"])
def analytics_db(request):
    """Use the standard isolated ChaCha database for each analytics backend."""
    if request.param == "sqlite":
        yield request.getfixturevalue("chacha_db")
        return

    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(":memory:", client_id="1", owner_user_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_connection()
        backend.get_pool().close_all()


@pytest.fixture
def analytics_request(test_client, auth_headers, analytics_db, monkeypatch):
    """Exercise mounted analytics without changing the shared chat tree fixture."""
    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user

    monkeypatch.setitem(test_client.app.dependency_overrides, get_chacha_db_for_user, lambda: analytics_db)

    def request_page(**params):
        return test_client.get(
            "/api/v1/chat/analytics",
            headers=auth_headers,
            params={"start_date": "2024-02-04", "end_date": "2024-02-06", **params},
        )

    return request_page


@pytest.mark.integration
def test_chat_analytics_hydrates_only_requested_aggregate(analytics_db, analytics_request, monkeypatch):
    """Bound the database result for both high row and high bucket cardinality."""
    from types import SimpleNamespace

    analytics_db.execute_many(
        "INSERT INTO conversations (id, root_id, client_id, last_modified) VALUES (?, ?, ?, ?)",
        [(f"c{n}", f"c{n}", "1", "2024-02-05T00:00:00Z") for n in range(1200)],
        commit=True,
    )
    execute = analytics_db.execute_query
    results = []

    def observe(query, *args, **kwargs):
        cursor = execute(query, *args, **kwargs)
        if "FROM conversations" not in query:
            return cursor
        rows = cursor.fetchall()
        results.append([dict(row) for row in rows])
        return SimpleNamespace(fetchall=lambda: rows)

    monkeypatch.setattr(analytics_db, "execute_query", observe)
    first = analytics_request(limit=1)
    assert first.status_code == 200, first.text
    assert first.json()["buckets"][0]["count"] == 1200
    assert first.json()["buckets"][0]["state"] == "in-progress"
    assert first.json()["pagination"]["total"] == 1
    assert [len(rows) for rows in results] == [1]
    assert "id" not in results[0][0]

    analytics_db.execute_query("UPDATE conversations SET topic_label = id", commit=True)
    results.clear()
    page = analytics_request(limit=1, offset=1)
    assert page.status_code == 200, page.text
    assert page.json()["buckets"][0]["topic_label"] == "c1"
    assert page.json()["pagination"] == {"total": 1200, "limit": 1, "offset": 1, "has_more": True}
    assert [len(rows) for rows in results] == [1]


@pytest.mark.integration
def test_chat_analytics_utc_paging_and_filters(analytics_db, analytics_request):
    """Cover inclusive limits, Monday rollover, nulls last and owner filtering."""
    analytics_db.execute_many(
        "INSERT INTO conversations (id, root_id, client_id, last_modified, topic_label, state, deleted) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (key, key, owner, timestamp, topic, state, deleted)
            for key, owner, timestamp, topic, state, deleted in [
                ("before", "1", "2024-02-03T23:59:59Z", None, "resolved", False),
                ("start", "1", "2024-02-04T00:00:00Z", None, "resolved", False),
                ("sunday", "1", "2024-02-05T00:30:00+01:00", None, "resolved", False),
                ("monday", "1", "2024-02-04T19:00:00-05:00", "Z", "resolved", False),
                ("other-state", "1", "2024-02-05T01:00:00Z", "Z", "backlog", False),
                ("lower", "1", "2024-02-05T01:00:00Z", "a", "resolved", False),
                ("end", "1", "2024-02-06T00:00:00Z", None, "in-progress", False),
                ("after", "1", "2024-02-06T00:00:01Z", None, "in-progress", False),
                ("deleted", "1", "2024-02-05T01:00:00Z", "gone", "resolved", True),
                ("other", "2", "2024-02-05T01:00:00Z", "foreign", "resolved", False),
            ]
        ],
        commit=True,
    )

    def read(**params):
        response = analytics_request(**params)
        assert response.status_code == 200, response.text
        return response.json()

    weekly = read(bucket_granularity="week")
    assert [(row["bucket_start"], row["topic_label"], row["state"], row["count"]) for row in weekly["buckets"]] == [
        ("2024-01-29T00:00:00Z", None, "resolved", 2),
        ("2024-02-05T00:00:00Z", "Z", "backlog", 1),
        ("2024-02-05T00:00:00Z", "Z", "resolved", 1),
        ("2024-02-05T00:00:00Z", "a", "resolved", 1),
        ("2024-02-05T00:00:00Z", None, "in-progress", 1),
    ]
    pages = [read(bucket_granularity="week", limit=2, offset=n) for n in (0, 2, 4, 6)]
    assert [row for page in pages for row in page["buckets"]] == weekly["buckets"]
    assert [page["pagination"]["has_more"] for page in pages] == [True, True, False, False]
    assert pages[-1]["pagination"]["total"] == 5
    assert pages[-1]["buckets"] == []
    beyond_bigint = read(offset=2**63)
    assert beyond_bigint["buckets"] == []
    assert beyond_bigint["pagination"] == {"total": 5, "limit": 100, "offset": 2**63, "has_more": False}
    assert read()["buckets"][-1]["bucket_start"] == "2024-02-06T00:00:00Z"
    empty = read(start_date="2024-03-01", end_date="2024-03-02")
    assert empty["pagination"]["total"] == 0
    assert empty["buckets"] == []
    assert analytics_request(start_date="bad").status_code == 400
    assert analytics_request(start_date="2024-02-07").status_code == 400
    assert analytics_request(start_date="2020-01-01").status_code == 400
    assert analytics_request(limit=0).status_code == 422
    assert analytics_request(offset=-1).status_code == 422
