"""Knowledge paging, scope and retrieval against the source argument contracts."""

from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.MCP_unified import persona_scope
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.characters_module import CharactersModule
from tldw_Server_API.app.core.MCP_unified.modules.implementations.chats_module import ChatsModule
from tldw_Server_API.app.core.MCP_unified.modules.implementations.knowledge_module import KnowledgeModule
from tldw_Server_API.app.core.MCP_unified.modules.implementations.media_module import MediaModule
from tldw_Server_API.app.core.MCP_unified.modules.implementations.notes_module import NotesModule
from tldw_Server_API.app.core.MCP_unified.modules.implementations.prompts_module import PromptsModule
from tldw_Server_API.app.core.MCP_unified.protocol import RequestContext

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("allow_knowledge_source_tools")]

SOURCES = {
    "notes": NotesModule,
    "media": MediaModule,
    "chats": ChatsModule,
    "characters": CharactersModule,
    "prompts": PromptsModule,
}


@pytest.fixture
def ctx():
    return RequestContext(request_id="knowledge", user_id="1", client_id="cli", metadata={"seen_uris": []})


def row(source, i, **fields):
    return {"source": source, "uri": f"{source}://{i}", **fields}


def knowledge(monkeypatch, buckets, calls):
    """Validate actual child arguments before serving deterministic pages."""
    children = {src: SOURCES[src](ModuleConfig(name=src)) for src in buckets}
    module = KnowledgeModule(ModuleConfig(name="knowledge"))

    async def call(tool, args, context):
        source, action = tool.split(".")
        calls.append(args)
        children[source].validate_tool_arguments(tool, args)
        if action == "get":
            return {"source": source, "retrieval": args.get("retrieval")}
        start, size = args["offset"], args["limit"]
        rows = buckets[source]
        # characters.search never reports a continuation, even for a full page.
        more = source != "characters" and start + size < len(rows)
        return {
            "results": rows[start : start + size],
            "has_more": more,
            "next_offset": start + size if more else None,
        }

    monkeypatch.setattr(module, "_call_tool", call)
    return module


@pytest.mark.parametrize("sources", [["chats"], ["characters"], ["chats", "prompts"]])
async def test_pages_replay_in_rank_order_across_independent_queries(sources, ctx, monkeypatch):
    buckets = {src: [row(src, i, score=400 - 2 * i - n) for i in range(153)] for n, src in enumerate(sources)}
    expected = [f"{src}://{i}" for i in range(153) for src in sources]
    calls = []
    module = knowledge(monkeypatch, buckets, calls)
    for offset in range(0, len(expected), 100):
        for query in ("one", "two"):
            page = await module.execute_tool(
                "knowledge.search", {"query": query, "sources": sources, "limit": 100, "offset": offset}, ctx
            )
            assert all(0 < call["limit"] <= 100 for call in calls)
            assert [r["uri"] for r in page["results"]] == expected[offset : offset + 100]
            assert set(ctx.metadata["seen_uris"]) == set(expected[: offset + 100])
            more = offset + 100 < len(expected)
            assert page["has_more"] is more
            assert page["next_offset"] == (offset + 100 if more else None)


async def test_replay_handles_score_resets_duplicate_uris_and_filtered_pages(ctx, monkeypatch):
    ctx.metadata["persona_scope"] = {"explicit_ids": {"note_id": ["1", "2", "3"]}}
    rows = [row("notes", 1, score=0.5)] * 100
    rows += [row("notes", 4, score=1.0)] * 100
    rows += [row("notes", 2, score=1.0), row("notes", 3, score=0.75)]
    module = knowledge(monkeypatch, {"notes": rows}, [])
    args = {"query": "q", "sources": ["notes"], "limit": 1}
    first = await module.execute_tool("knowledge.search", args, ctx)
    assert first["results"] == [rows[0]]
    assert first["next_offset"] == 1
    second = await module.execute_tool("knowledge.search", dict(args, offset=1, limit=2), ctx)
    assert second["results"] == rows[-2:]
    assert not second["has_more"]


async def test_recent_normalizes_utc_and_keeps_stable_ties(ctx, monkeypatch):
    buckets = {
        "media": [
            row("media", 1, last_modified="2025-01-01T12:00:00+02:00"),
            row("media", 2, last_modified=""),
            row("media", 3, last_modified="2025-01-01T10:30:00"),
        ],
        "notes": [
            row("notes", 1, last_modified="2025-01-01T10:00:00Z"),
            row("notes", 2),
            row("notes", 3, last_modified="invalid"),
            row("notes", 4, last_modified="2025-01-01T09:00:00-02:00"),
        ],
    }
    module = knowledge(monkeypatch, buckets, [])
    result = await module.execute_tool(
        "knowledge.search", {"query": "q", "sources": list(buckets), "order_by": "recent"}, ctx
    )
    assert [r["uri"] for r in result["results"]] == [
        "notes://4",
        "media://3",
        "notes://1",
        "media://1",
        "notes://2",
        "notes://3",
        "media://2",
    ]


async def test_one_nested_scope_snapshot_for_all_candidates(ctx, monkeypatch):
    ctx.metadata["persona_scope"] = {
        "scope_snapshot": {
            "materialized_scope": {
                "explicit_ids": {
                    "note_id": ["1", " 1 ", "2"],
                    "conversation_id": ["3"],
                    "prompt_id": [],
                    "media_id": ["4"],
                }
            }
        }
    }
    normalize = Mock(wraps=persona_scope.normalize_persona_scope_payload)
    monkeypatch.setattr(persona_scope, "normalize_persona_scope_payload", normalize)
    buckets = {source: [row(source, f"{i}#anchor") for i in range(20)] for source in SOURCES}
    calls = []
    module = knowledge(monkeypatch, buckets, calls)
    check = Mock(wraps=module._id_matches_scope)
    monkeypatch.setattr(module, "_id_matches_scope", check)
    result = await module.execute_tool("knowledge.search", {"query": "q", "limit": 100}, ctx)
    assert normalize.call_count == 1
    assert check.call_count == 100
    assert calls[0]["note_ids_filter"] == ["1", "2"]
    assert calls[-1]["prompt_ids_filter"] == []
    assert {r["uri"] for r in result["results"]} == {
        "notes://1#anchor",
        "notes://2#anchor",
        "chats://3#anchor",
        "media://4#anchor",
        *(f"characters://{i}#anchor" for i in range(20)),
    }


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("mode", ["snippet", "full", "chunk", "chunk_with_siblings", "auto", "budgeted_auto"])
async def test_retrieval_uses_source_mode_contract(source, mode, ctx, monkeypatch):
    module = knowledge(monkeypatch, {source: []}, [])
    retrieval = {"mode": "auto", "max_tokens": 128} if mode == "budgeted_auto" else {"mode": mode}
    if source == "chats" and mode in {"chunk", "chunk_with_siblings", "budgeted_auto"}:
        retrieval["loc"] = {"message_id": "m1"}
    result = await module.execute_tool("knowledge.get", {"source": source, "id": 1, "retrieval": retrieval}, ctx)
    if source in {"characters", "prompts"}:
        assert result == {"source": source, "retrieval": None}
        return
    expected = mode
    if mode == "auto" or (source == "notes" and mode != "full"):
        expected = "snippet"
    elif mode == "budgeted_auto" or (source == "chats" and mode == "chunk"):
        expected = "chunk_with_siblings"
    assert result["retrieval"] == {**retrieval, "mode": expected}


async def test_chat_auto_without_anchor_uses_snippet_even_with_budget(ctx, monkeypatch):
    module = knowledge(monkeypatch, {"chats": []}, [])
    args = {"source": "chats", "id": "a", "retrieval": {"mode": "auto", "max_tokens": 400}}
    result = await module.execute_tool("knowledge.get", args, ctx)
    assert result["retrieval"] == {"mode": "snippet", "max_tokens": 400}


@pytest.mark.parametrize("mode", ["chunk", "chunk_with_siblings"])
async def test_explicit_chat_window_requires_an_anchor(ctx, monkeypatch, mode):
    calls = []
    module = knowledge(monkeypatch, {"chats": []}, calls)
    args = {"source": "chats", "id": "a", "retrieval": {"mode": mode}}
    with pytest.raises(ValueError, match=rf"chats.*{mode}.*message_id"):
        await module.execute_tool("knowledge.get", args, ctx)
    assert not calls


async def test_implicit_paging_stops_when_child_ignores_offset(ctx, monkeypatch):
    module = KnowledgeModule(ModuleConfig(name="knowledge"))
    calls = []

    async def repeat(tool, args, context):
        calls.append(args["offset"])
        if len(calls) > 2:
            raise RuntimeError("repeated page")
        return {"results": [row("characters", i) for i in range(100)], "has_more": False}

    monkeypatch.setattr(module, "_call_tool", repeat)
    args = {"query": "q", "sources": ["characters"], "limit": 100}
    result = await module.execute_tool("knowledge.search", args, ctx)
    assert calls == [0, 100]
    assert len(result["results"]) == 100
    assert not result["has_more"]


async def test_permission_checked_before_following_an_empty_page_cursor(ctx, monkeypatch):
    module = KnowledgeModule(ModuleConfig(name="knowledge"))
    calls = []

    async def allowed(tool, context):
        return tool != "media.search"

    async def search(tool, args, context):
        calls.append((tool, args["offset"]))
        if tool == "prompts.search":
            raise RuntimeError("temporarily unavailable")
        if args["offset"] == 0:
            return {"results": [], "has_more": True, "next_offset": 12}
        return {"results": [row("notes", 15)], "has_more": True, "next_offset": 12}

    monkeypatch.setattr(module, "_tool_allowed", allowed)
    monkeypatch.setattr(module, "_call_tool", search)
    args = {"query": "q", "sources": ["notes", "media", "prompts"]}
    result = await module.execute_tool("knowledge.search", args, ctx)
    assert calls == [("notes.search", 0), ("prompts.search", 0), ("notes.search", 12)]
    assert result["results"] == [row("notes", 15)]
    assert not result["has_more"]
