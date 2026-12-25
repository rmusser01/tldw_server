"""A fork budgets individual tool attempts and preserves the last provider turn."""

from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.Skills.exceptions import SkillExecutionError
from tldw_Server_API.app.core.Skills.skill_executor import RequestContext, SkillExecutor

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

SKILL = {"name": "greet", "content": "Say hello.", "context": "fork", "allowed_tools": ["Echo"]}


def _response(size: int, round_id: int = 0) -> dict:
    calls = [
        {"id": f"{round_id}-{i}", "function": {"name": "Echo", "arguments": '{"text":"hello"}'}} for i in range(size)
    ]
    return {"choices": [{"message": {"tool_calls": calls, "content": None}}]}


def _context(limit: int) -> RequestContext:
    tools = AsyncMock()
    tools.execute.return_value = {"text": "hello"}
    return RequestContext(
        user_id=1,
        default_provider="fake",
        tool_executor=tools,
        max_tool_calls=limit,
        available_tools=["Echo"],
        tool_definitions=[{"name": "Echo", "inputSchema": {}}],
    )


@pytest.mark.parametrize(
    ("limit", "batches", "answer", "executed"),
    [
        (0, [], "", 0),
        (2, [], "hello", 0),
        (2, [2], "both", 2),
        (2, [5], "first two", 2),
        (3, [2, 4], "first three", 3),
        (4, [1, 1], "enough", 2),
    ],
)
async def test_call_limit_and_final_answer(monkeypatch, limit, batches, answer, executed):
    ctx = _context(limit)
    turns = []

    async def provider(**kwargs):
        turns.append(deepcopy(kwargs))
        index = len(turns) - 1
        return _response(batches[index], index) if index < len(batches) else answer

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", provider)
    result = await SkillExecutor().execute(SKILL, "", context=ctx)
    assert ctx.tool_executor.execute.await_count == executed
    assert result.fork_output == answer
    assert len(turns) == len(batches) + 1
    assert bool(turns[-1]["tools"]) == (executed < limit)
    final = turns[-1]["messages"]
    replies = [m for m in final if m["role"] == "tool"]
    assert len(replies) == executed
    assert [m["tool_call_id"] for m in replies] == [call["id"] for m in final for call in m.get("tool_calls", [])]


@pytest.mark.parametrize(("limit", "turns"), [(0, 1), (-1, 1), (1, 2), (3, 3)])
async def test_continued_requests_fail_without_extra_calls_even_if_tools_fail(monkeypatch, limit, turns):
    ctx = _context(limit)
    ctx.tool_executor.execute.side_effect = RuntimeError("echo unavailable")
    provider = AsyncMock(return_value=_response(2))
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", provider)
    with pytest.raises(SkillExecutionError, match="skill_tool_budget_exhausted"):
        await SkillExecutor().execute(SKILL, "", context=ctx)
    assert ctx.tool_executor.execute.await_count == max(limit, 0)
    assert provider.await_count == turns
    assert provider.await_args.kwargs["tools"] is None


async def test_malformed_batch_cannot_repeat_without_spending_budget(monkeypatch):
    ctx = _context(2)
    invalid = {"choices": [{"message": {"tool_calls": [None, {"function": {}}]}}]}
    provider = AsyncMock(side_effect=[invalid, "unexpected extra round"])
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", provider)
    with pytest.raises(SkillExecutionError, match="Invalid tool calls"):
        await SkillExecutor().execute(SKILL, "", context=ctx)
    provider.assert_awaited_once()
    ctx.tool_executor.execute.assert_not_awaited()
