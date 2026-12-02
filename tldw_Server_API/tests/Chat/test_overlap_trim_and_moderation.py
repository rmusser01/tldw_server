"""Batch 2 Stage 4: hashed overlap-trim matching and moderation resend boundary."""

import asyncio
import random
from typing import Any, Dict, List, Optional, Tuple

import pytest

pytestmark = pytest.mark.unit

from tldw_Server_API.app.core.Chat import chat_service


# ---------------------------------------------------------------------------
# Reference implementation of the legacy O(m^2) (k, i) slice-scan overlap
# search, kept here to assert parity with the single-scan replacement.
# ---------------------------------------------------------------------------
def _reference_tail_overlap(
    hist_sigs: List[Any], req_sigs: List[Any]
) -> Tuple[Optional[int], int]:
    max_k = min(len(hist_sigs), len(req_sigs))
    for k in range(max_k, 0, -1):
        tail = hist_sigs[-k:]
        for i in range(0, len(req_sigs) - k + 1):
            if req_sigs[i : i + k] == tail:
                return i, k
    return None, 0


def _reference_prefix_in_hist(
    hist_sigs: List[Any], req_sigs: List[Any], req_has_assistant_prefix: List[bool]
) -> int:
    """Longest k where req[:k] occurs in hist and req[:k] contains an assistant."""
    max_k = min(len(hist_sigs), len(req_sigs))
    for k in range(max_k, 0, -1):
        if not req_has_assistant_prefix[k - 1]:
            continue
        if any(
            hist_sigs[i : i + k] == req_sigs[:k]
            for i in range(len(hist_sigs) - k + 1)
        ):
            return k
    return 0


def _random_sig_lists(rng: random.Random):
    alphabet_size = rng.randint(1, 4)
    hist_len = rng.randint(0, 12)
    req_len = rng.randint(0, 12)
    hist = [bytes([rng.randrange(alphabet_size)]) for _ in range(hist_len)]
    # Requests frequently overlap the history tail: build some by mutating a
    # tail slice so matches (both aligned and offset) are common.
    if hist and req_len and rng.random() < 0.7:
        take = min(hist_len, req_len, rng.randint(1, max(1, min(hist_len, req_len))))
        offset = rng.randint(0, req_len - take)
        req = [bytes([rng.randrange(alphabet_size)]) for _ in range(req_len)]
        req[offset : offset + take] = hist[-take:]
    else:
        req = [bytes([rng.randrange(alphabet_size)]) for _ in range(req_len)]
    return hist, req


def test_overlap_trim_parity_randomized():
    """Seeded random conversations: new matcher == legacy (k, i) slice-scan."""
    rng = random.Random(20261006)
    for _ in range(200):
        hist, req = _random_sig_lists(rng)
        expected = _reference_tail_overlap(hist, req)
        actual = chat_service._find_history_tail_overlap(hist, req)
        assert actual == expected, (hist, req, expected, actual)

        assistant_prefix = [rng.random() < 0.4 for _ in req]
        running = False
        prefix_has_assistant: List[bool] = []
        for flag in assistant_prefix:
            running = running or flag
            prefix_has_assistant.append(running)
        expected_k = _reference_prefix_in_hist(hist, req, prefix_has_assistant)
        actual_k = chat_service._longest_request_prefix_in_history(
            hist, req, has_assistant_prefix=prefix_has_assistant
        )
        assert actual_k == expected_k, (hist, req, prefix_has_assistant, expected_k, actual_k)


def test_msg_signature_hashing_is_stable_and_bounded():
    payload = {"role": "user", "content": [{"type": "text", "text": "hi"}]}
    first = chat_service._hash_message_signature(payload)
    second = chat_service._hash_message_signature(
        {"content": [{"text": "hi", "type": "text"}], "role": "user"}
    )
    assert isinstance(first, bytes) and len(first) == 16
    assert first == second
    assert chat_service._hash_message_signature({"role": "user"}) != first


# ---------------------------------------------------------------------------
# Moderation boundary
# ---------------------------------------------------------------------------
class _MessageStub:
    def __init__(self, role: str, content: Any):
        self.role = role
        self.content = content


class _RequestStub:
    def __init__(self, messages: List[_MessageStub], conversation_id: str):
        self.messages = messages
        self.conversation_id = conversation_id
        self.tldw_history_selection_v1 = None


class _ModerationPolicy:
    enabled = True
    input_enabled = True


class _CountingModeration:
    def __init__(self):
        self.evaluations = 0

    def get_effective_policy(self, _client_id: str, surface: str | None = None):
        return _ModerationPolicy()

    def evaluate_action_with_match(self, text, _policy, _phase):
        self.evaluations += 1
        return ("pass", text, None, None, None)


class _BoundaryChatDB:
    """Serves persisted rows for one conversation."""

    def __init__(self, rows: List[Dict[str, Any]]):
        self._rows = rows
        self.fetches = 0

    def get_messages_for_conversation(self, conversation_id, limit, offset, order, **_kw):
        assert conversation_id == "conv" and offset == 0
        ordered = sorted(self._rows, key=lambda r: r["timestamp"], reverse=(order == "DESC"))
        self.fetches += 1
        return ordered[:limit]

    def get_message_metadata_map(self, _ids):
        return {}


def _persisted_row(idx: int, sender: str, content: str) -> Dict[str, Any]:
    return {
        "id": f"m{idx}",
        "conversation_id": "conv",
        "sender": sender,
        "content": content,
        "timestamp": idx,
        "images": [],
    }


async def _run_moderation(request_data, chat_db):
    moderation = _CountingModeration()
    metrics = type("M", (), {"track_moderation": lambda *_a, **_k: None})()
    await chat_service.moderate_input_messages(
        request_data,
        request=None,
        moderation_service=moderation,
        topic_monitoring_service=None,
        metrics=metrics,
        audit_service=None,
        audit_context=None,
        client_id="client",
        chat_db=chat_db,
        loop=asyncio.get_running_loop(),
    )
    return moderation


@pytest.mark.asyncio
async def test_moderation_skips_resent_history():
    """20 resent messages + 1 new user turn -> exactly one moderation check."""
    rows = []
    messages = []
    idx = 0
    for turn in range(10):
        rows.append(_persisted_row(idx, "user", f"user-{turn}"))
        messages.append(_MessageStub("user", f"user-{turn}"))
        idx += 1
        rows.append(_persisted_row(idx, "assistant", f"assistant-{turn}"))
        messages.append(_MessageStub("assistant", f"assistant-{turn}"))
        idx += 1
    messages.append(_MessageStub("user", "brand new question"))

    moderation = await _run_moderation(_RequestStub(messages, "conv"), _BoundaryChatDB(rows))

    assert moderation.evaluations == 1


@pytest.mark.asyncio
async def test_moderation_all_when_no_boundary():
    """No persisted overlap -> every user/tool message is still moderated."""
    messages = [
        _MessageStub("user", "q1"),
        _MessageStub("assistant", "a1"),
        _MessageStub("user", "q2"),
        _MessageStub("tool", "tool-result"),
    ]
    db = _BoundaryChatDB([_persisted_row(0, "user", "unrelated")])

    moderation = await _run_moderation(_RequestStub(messages, "conv"), db)

    assert moderation.evaluations == 3


@pytest.mark.asyncio
async def test_moderation_no_chat_db_falls_back_to_all():
    """Without a chat_db the boundary cannot be computed; moderate everything."""
    messages = [
        _MessageStub("user", "q1"),
        _MessageStub("assistant", "a1"),
        _MessageStub("user", "q2"),
    ]

    moderation = await _run_moderation(_RequestStub(messages, "conv"), None)

    assert moderation.evaluations == 2
