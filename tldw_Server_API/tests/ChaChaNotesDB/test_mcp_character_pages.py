"""MCP character search selects only the visible card summaries for a page."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.characters_module import CharactersModule
from tldw_Server_API.app.core.MCP_unified.modules.implementations.knowledge_module import KnowledgeModule

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def cards(request, tmp_path, monkeypatch):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    db = CharactersRAGDB(str(tmp_path / "cards.db"), client_id="1", backend=backend)
    request.addfinalizer(db.close_all_connections)
    monkeypatch.setattr(db, "close_all_connections", db.close_connection)
    module = CharactersModule(ModuleConfig(name="characters"))
    monkeypatch.setattr(module, "_open_db", lambda context: db)
    return module, db


def context(ids=None):
    rules = {} if ids is None else {"character_id": [str(i) for i in ids]}
    return SimpleNamespace(user_id="1", client_id="cli", metadata={"persona_scope": {"explicit_ids": rules}})


async def test_character_search_filters_before_limiting_direct_and_knowledge_results(cards):
    module, db = cards
    for i in range(112):
        db.add_character_card({"name": f"Lantern {i}", "description": "A guide"})
    # Choose an actual deep hit independently of backend timestamps and ranking.
    matches = db.search_character_cards("Lantern", limit=112)
    assert len(matches) == 112
    first, allowed = matches[0]["id"], matches[-1]["id"]
    args = {"query": "Lantern", "limit": 10}
    result = await module.execute_tool("characters.search", args, context([allowed]))
    assert [item["id"] for item in result["results"]] == [allowed]
    assert result["has_more"] is False
    for ids, requested in [([], None), ([allowed], [first]), ([allowed], []), ([f"0{first}"], [first])]:
        limited = await module.execute_tool(
            "characters.search", dict(args, character_ids_filter=requested), context(ids)
        )
        assert limited["results"] == []
        assert limited["total_estimated"] == 0

    knowledge = KnowledgeModule(ModuleConfig(name="knowledge"))
    knowledge._tool_allowed = AsyncMock(return_value=True)
    knowledge._call_tool = module.execute_tool
    page = await knowledge.execute_tool("knowledge.search", dict(args, sources=["characters"]), context([allowed]))
    assert [item["id"] for item in page["results"]] == [allowed]


async def test_character_pages_fetch_only_visible_summary_fields_and_lookahead(cards, monkeypatch):
    module, db = cards
    for i in range(12):
        db.add_character_card({"name": f"Lantern {i}", "system_prompt": "Guiding light"})
    expected = [row["id"] for row in db.search_character_cards("Lantern", limit=12)]
    fetched = []
    original = db.character_store.search_character_cards

    def capture(*args, **kwargs):
        rows = original(*args, **kwargs)
        fetched.append(rows)
        return rows

    monkeypatch.setattr(db.character_store, "search_character_cards", capture)
    args = {"query": "Lantern", "limit": 10}
    first = await module.execute_tool("characters.search", args, context())
    assert (first["has_more"], first["next_offset"]) == (True, 10)
    last = await module.execute_tool("characters.search", dict(args, offset=10), context())
    assert (last["has_more"], last["next_offset"], last["total_estimated"]) == (False, None, 12)
    assert [row["id"] for row in first["results"] + last["results"]] == expected
    assert last["results"][0]["snippet"] == "Guiding light"
    assert [len(rows) for rows in fetched] == [11, 2]
    for rows in fetched:
        for row in rows:
            assert set(row) <= {
                "id",
                "name",
                "description",
                "system_prompt",
                "created_at",
                "last_modified",
                "version",
                "rank",
            }
    restricted = await module.execute_tool(
        "characters.search", dict(args, character_ids_filter=expected[8:]), context(expected[:10])
    )
    assert [row["id"] for row in restricted["results"]] == expected[8:10]


async def test_character_search_uses_authenticated_owner_for_the_store(monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.MCP_unified.modules.implementations import characters_module

    closed = []

    def _fake_db(**kwargs):
        return SimpleNamespace(
            **kwargs,
            backend_type=BackendType.POSTGRESQL if kwargs.get("db_path") == "pg" else BackendType.SQLITE,
            close_all_connections=lambda: closed.append(kwargs["db_path"]),
        )

    monkeypatch.setattr(characters_module, "CharactersRAGDB", _fake_db)
    module = CharactersModule(ModuleConfig(name="characters"))

    ctx = context()
    ctx.db_paths = {"chacha": "cards.db"}
    assert module._open_db(ctx).client_id == "1"

    missing_pg = SimpleNamespace(user_id="   ", client_id="cli", db_paths={"chacha": "pg"})
    with pytest.raises(ValueError, match="user ID"):
        module._open_db(missing_pg)
    assert closed == ["pg"]

    missing_sqlite = SimpleNamespace(user_id="   ", client_id="cli", db_paths={"chacha": "cards.db"})
    assert module._open_db(missing_sqlite).client_id == "mcp_characters_characters"

    for bad_filter in ("12", {"id": 12}, [True]):
        with pytest.raises(ValueError, match="character_ids_filter"):
            module.validate_tool_arguments("characters.search", {"query": "Lantern", "character_ids_filter": bad_filter})
