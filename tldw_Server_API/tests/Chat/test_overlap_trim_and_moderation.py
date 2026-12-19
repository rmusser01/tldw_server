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


@pytest.mark.parametrize(
    ("history", "request_text", "expected"),
    [
        ("a" * 200, "b" * 1000, (None, 0)),
        ("b" + "a" * 199, "a" * 1000, (0, 199)),
        ("ab" * 100, "x" * 200 + "ab" * 400, (200, 200)),
    ],
    ids=["disjoint", "repeated-prefix", "earliest-middle-match"],
)
def test_tail_overlap_has_linear_comparisons_without_request_slices(history, request_text, expected):
    """Count work independently of CPU speed and the cost of hashing messages."""
    comparisons = 0

    class Signature:
        def __init__(self, value: str) -> None:
            self.value = value

        def __eq__(self, other: object) -> bool:
            nonlocal comparisons
            comparisons += 1
            return isinstance(other, Signature) and self.value == other.value

    class RequestSignatures(list):
        def __getitem__(self, key):
            if isinstance(key, slice):
                pytest.fail("overlap detection copied a request slice")
            return super().__getitem__(key)

    saved = [Signature(value) for value in history]
    supplied = RequestSignatures(Signature(value) for value in request_text)
    assert chat_service._find_history_tail_overlap(saved, supplied) == expected
    assert comparisons <= 4 * (len(saved) + len(supplied))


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
    def __init__(
        self,
        messages: List[_MessageStub],
        conversation_id: str,
        *,
        history_message_limit: Optional[int] = None,
        tldw_continuation: Any = None,
        tldw_history_selection_v1: Any = None,
        tldw_history_server_existing_input_v1: Any = None,
    ):
        self.messages = messages
        self.conversation_id = conversation_id
        self.history_message_limit = history_message_limit
        self.tldw_continuation = tldw_continuation
        self.tldw_history_selection_v1 = tldw_history_selection_v1
        self.tldw_history_server_existing_input_v1 = tldw_history_server_existing_input_v1


class _ModerationPolicy:
    enabled = True
    input_enabled = True


class _CountingModeration:
    def __init__(self, blocked_substrings: Optional[List[str]] = None):
        self.evaluations = 0
        self.evaluated_texts: List[str] = []
        self._blocked = list(blocked_substrings or [])

    def get_effective_policy(self, _client_id: str, surface: str | None = None):
        return _ModerationPolicy()

    def evaluate_action_with_match(self, text, _policy, _phase):
        self.evaluations += 1
        self.evaluated_texts.append(text)
        for token in self._blocked:
            if token in text:
                return ("block", text, "blocked", token, token)
        return ("pass", text, None, None, None)


class _BoundaryChatDB:
    """Serves persisted rows for one conversation."""

    def __init__(self, rows: List[Dict[str, Any]]):
        self._rows = rows
        self.fetches = 0

    def get_messages_for_conversation(self, conversation_id, limit, offset, order, **_kw):
        rows = [r for r in self._rows if r["conversation_id"] == conversation_id]
        ordered = sorted(rows, key=lambda r: r["timestamp"], reverse=(order == "DESC"))
        self.fetches += 1
        return ordered[offset : offset + limit]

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


class _NoopAuditService:
    async def log_event(self, **_kwargs):
        return None

    async def flush(self, **_kwargs):
        return None


async def _run_moderation(
    request_data,
    chat_db,
    *,
    blocked_substrings: Optional[List[str]] = None,
    supervised_policy_engine: Any = None,
    self_monitoring_service: Any = None,
):
    moderation = _CountingModeration(blocked_substrings=blocked_substrings)
    metrics = type(
        "M",
        (),
        {
            "track_moderation": lambda *_a, **_k: None,
            "track_moderation_input": lambda *_a, **_k: None,
        },
    )()
    audit_service = _NoopAuditService() if blocked_substrings else None
    audit_context = object() if blocked_substrings else None
    await chat_service.moderate_input_messages(
        request_data,
        request=None,
        moderation_service=moderation,
        topic_monitoring_service=None,
        metrics=metrics,
        audit_service=audit_service,
        audit_context=audit_context,
        client_id="client",
        supervised_policy_engine=supervised_policy_engine,
        self_monitoring_service=self_monitoring_service,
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


@pytest.mark.asyncio
async def test_moderation_blocks_prepended_message_when_overlap_start_gt_zero():
    """Prepending an unpersisted blocked user turn before persisted history must not bypass moderation."""
    from fastapi import HTTPException

    rows = [
        _persisted_row(0, "user", "saved-q"),
        _persisted_row(1, "assistant", "saved-a"),
    ]
    messages = [
        _MessageStub("user", "FORBIDDEN payload"),
        _MessageStub("user", "saved-q"),
        _MessageStub("assistant", "saved-a"),
        _MessageStub("user", "innocent tail"),
    ]

    with pytest.raises(HTTPException) as excinfo:
        await _run_moderation(
            _RequestStub(messages, "conv"),
            _BoundaryChatDB(rows),
            blocked_substrings=["FORBIDDEN"],
        )
    assert excinfo.value.status_code == 400


@pytest.mark.asyncio
async def test_moderation_all_user_resend_moderates_all_without_db_query():
    """User-only messages are not trimmed by default, so moderate all and skip DB lookup."""
    rows = [
        _persisted_row(0, "user", "u1"),
        _persisted_row(1, "user", "u2"),
    ]
    messages = [
        _MessageStub("user", "u1"),
        _MessageStub("user", "u2"),
        _MessageStub("user", "u3"),
    ]
    db = _BoundaryChatDB(rows)

    moderation = await _run_moderation(_RequestStub(messages, "conv"), db)

    assert db.fetches == 0
    assert moderation.evaluated_texts == ["u1", "u2", "u3"]


@pytest.mark.asyncio
async def test_moderation_history_message_limit_zero_moderates_all_without_db_query():
    """history_message_limit=0 disables history loading; moderate every message with zero DB queries."""
    rows = [
        _persisted_row(0, "user", "saved-q"),
        _persisted_row(1, "assistant", "saved-a"),
    ]
    messages = [
        _MessageStub("user", "saved-q"),
        _MessageStub("assistant", "saved-a"),
        _MessageStub("user", "new-q"),
    ]
    db = _BoundaryChatDB(rows)

    moderation = await _run_moderation(
        _RequestStub(messages, "conv", history_message_limit=0),
        db,
    )

    assert db.fetches == 0
    assert moderation.evaluated_texts == ["saved-q", "new-q"]


@pytest.mark.asyncio
async def test_moderation_trailing_tool_message_always_moderated():
    """A trailing tool message must still be moderated even when its text matches persisted history."""
    rows = [
        _persisted_row(0, "user", "saved-q"),
        _persisted_row(1, "assistant", "saved-a"),
        _persisted_row(2, "tool", "tool-output"),
    ]
    messages = [
        _MessageStub("user", "saved-q"),
        _MessageStub("assistant", "saved-a"),
        _MessageStub("tool", "tool-output"),
    ]
    db = _BoundaryChatDB(rows)

    moderation = await _run_moderation(_RequestStub(messages, "conv"), db)

    assert "tool-output" in moderation.evaluated_texts


@pytest.mark.asyncio
async def test_moderation_single_message_short_circuits_without_db_query():
    """Single-message requests never touch chat_db for boundary detection."""
    db = _BoundaryChatDB([_persisted_row(0, "user", "hello")])
    messages = [_MessageStub("user", "hello")]

    moderation = await _run_moderation(_RequestStub(messages, "conv"), db)

    assert db.fetches == 0
    assert moderation.evaluated_texts == ["hello"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_kwargs,extra_mod_kwargs",
    [
        ({"tldw_continuation": {"from_message_id": "m1", "mode": "branch"}}, {}),
        ({"tldw_history_selection_v1": object()}, {}),
        ({"tldw_history_server_existing_input_v1": object()}, {}),
        ({}, {"supervised_policy_engine": object()}),
        ({}, {"self_monitoring_service": object()}),
    ],
)
async def test_moderation_special_modes_moderate_all_without_db_query(
    request_kwargs: Dict[str, Any],
    extra_mod_kwargs: Dict[str, Any],
):
    """Continuation, versioned selection, guardian, and self-monitoring moderate all with 0 DB queries."""
    rows = [
        _persisted_row(0, "user", "saved-q"),
        _persisted_row(1, "assistant", "saved-a"),
    ]
    messages = [
        _MessageStub("user", "saved-q"),
        _MessageStub("assistant", "saved-a"),
        _MessageStub("user", "new-q"),
    ]
    db = _BoundaryChatDB(rows)

    moderation = await _run_moderation(
        _RequestStub(messages, "conv", **request_kwargs),
        db,
        **extra_mod_kwargs,
    )

    assert db.fetches == 0
    assert moderation.evaluated_texts == ["saved-q", "new-q"]
