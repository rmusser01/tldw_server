"""Exercise the Cohere request body produced by the registered chat gateway."""

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from tldw_Server_API.app.core.exceptions import ChatBadRequestError
from tldw_Server_API.app.core.LLM_Calls import chat_calls, http_helpers
from tldw_Server_API.app.core.LLM_Calls.gateway import perform_chat_api_call

pytestmark = pytest.mark.unit

_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}


@pytest.fixture
def sent_payloads(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """Keep both HTTP paths local and capture the serialized Cohere POST."""
    payloads: list[dict[str, Any]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        payloads.append(payload)
        if payload["stream"]:
            return httpx.Response(200, text='data: {"event_type":"stream-end"}\n\n')
        return httpx.Response(200, json={"text": "ok"})

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:

        def fetch(*, method: str, url: str, headers: dict, json: dict, **_kwargs: Any) -> httpx.Response:
            return client.request(method, url, headers=headers, json=json)

        monkeypatch.setattr(chat_calls, "fetch", fetch)
        monkeypatch.setattr(http_helpers, "_hc_create_client", lambda: client)
        yield payloads


def _submit(messages: list[dict[str, Any]], streaming: bool) -> None:
    result = perform_chat_api_call(
        api_provider="cohere",
        messages=messages,
        model="command-r",
        api_key="test",
        app_config={"cohere_api": {"api_base_url": "https://cohere.invalid"}},
        streaming=streaming,
    )
    if streaming:
        assert list(result)[-1] == "data: [DONE]\n\n"  # nosec B101 -- Verify the completed test stream.
    else:
        assert result["choices"][0]["message"]["content"] == "ok"  # nosec B101 -- Verify the test completion.


@pytest.mark.parametrize("streaming", [False, True], ids=["chat", "stream"])
def test_cohere_preserves_each_text_part_in_current_and_historical_turns(sent_payloads, streaming):
    def parts(label: str) -> list[dict]:
        return [
            {"type": "text", "text": f"  {label} first"},
            _IMAGE,
            {"type": "text", "text": "二\nlines"},
            {"type": "text", "text": "last  "},
        ]

    _submit(
        [
            {"role": "system", "content": "System preamble"},
            {"role": "user", "content": parts("history")},
            {"role": "assistant", "content": parts("reply")},
            {"role": "user", "content": [_IMAGE]},
            {"role": "assistant", "content": "  plain reply  "},
            {"role": "user", "content": parts("current")},
        ],
        streaming,
    )
    (payload,) = sent_payloads
    assert payload["message"] == "  current first\n二\nlines\nlast  "  # nosec B101 -- Wire payload assertion.
    assert payload["chat_history"] == [  # nosec B101 -- Verify role, order, and exact historic content.
        {"role": "USER", "message": "  history first\n二\nlines\nlast  "},
        {"role": "CHATBOT", "message": "  reply first\n二\nlines\nlast  "},
        {"role": "USER", "message": ""},
        {"role": "CHATBOT", "message": "  plain reply  "},
    ]
    assert payload["preamble"] == "System preamble"  # nosec B101 -- Wire payload assertion.


@pytest.mark.parametrize("streaming", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("  plain question  ", "  plain question  "),
        ([{"type": "text", "text": ""}, _IMAGE, {"type": "text", "text": "later"}], "\nlater"),
    ],
)
def test_cohere_sends_nonempty_current_text(sent_payloads, streaming, content, expected):
    _submit([{"role": "user", "content": content}], streaming)
    (payload,) = sent_payloads
    assert payload["message"] == expected  # nosec B101 -- Retain whitespace and later nonempty text.


@pytest.mark.parametrize("streaming", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("content", [[], [_IMAGE], [{"type": "text", "text": "  "}, _IMAGE]])
def test_cohere_rejects_empty_effective_current_text_before_sending(sent_payloads, streaming, content):
    with pytest.raises(ChatBadRequestError, match="empty after processing"):
        _submit([{"role": "user", "content": content}], streaming)
    assert sent_payloads == []  # nosec B101 -- Verify that no provider request was sent.
