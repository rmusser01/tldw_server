"""Batch 2 Stage 4: hashed overlap-trim matching and moderation resend boundary."""

import asyncio
import random
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

pytestmark = pytest.mark.unit

from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


# ---------------------------------------------------------------------------
# Reference implementation of the legacy O(m^2) (k, i) slice-scan overlap
# search, kept here to assert parity with the single-scan replacement.
# ---------------------------------------------------------------------------
def _reference_tail_overlap(hist_sigs: list[Any], req_sigs: list[Any]) -> tuple[int | None, int]:
    max_k = min(len(hist_sigs), len(req_sigs))
    for k in range(max_k, 0, -1):
        tail = hist_sigs[-k:]
        for i in range(0, len(req_sigs) - k + 1):
            if req_sigs[i : i + k] == tail:
                return i, k
    return None, 0


def _reference_prefix_in_hist(hist_sigs: list[Any], req_sigs: list[Any], req_has_assistant_prefix: list[bool]) -> int:
    """Longest k where req[:k] occurs in hist and req[:k] contains an assistant."""
    max_k = min(len(hist_sigs), len(req_sigs))
    for k in range(max_k, 0, -1):
        if not req_has_assistant_prefix[k - 1]:
            continue
        if any(hist_sigs[i : i + k] == req_sigs[:k] for i in range(len(hist_sigs) - k + 1)):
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
        prefix_has_assistant: list[bool] = []
        for flag in assistant_prefix:
            running = running or flag
            prefix_has_assistant.append(running)
        expected_k = _reference_prefix_in_hist(hist, req, prefix_has_assistant)
        actual_k = chat_service._longest_request_prefix_in_history(hist, req, has_assistant_prefix=prefix_has_assistant)
        assert actual_k == expected_k, (hist, req, prefix_has_assistant, expected_k, actual_k)


def test_msg_signature_hashing_is_stable_and_bounded():
    payload = {"role": "user", "content": [{"type": "text", "text": "hi"}]}
    first = chat_service._hash_message_signature(payload)
    second = chat_service._hash_message_signature({"content": [{"text": "hi", "type": "text"}], "role": "user"})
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
        messages: list[_MessageStub],
        conversation_id: str,
        *,
        history_message_limit: int | None = None,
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
    def __init__(self, blocked_substrings: list[str] | None = None):
        self.evaluations = 0
        self.evaluated_texts: list[str] = []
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


@pytest.fixture
def persisted_chat_db(tmp_path, monkeypatch):
    """Seed actual history and observe reads without replacing database behavior."""
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend

    databases = []
    backends = []

    def create(rows):
        path = tmp_path / f"history-{len(databases)}.db"
        backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))
        backends.append(backend)
        db = CharactersRAGDB(path, client_id="client", backend=backend)
        databases.append(db)
        assert db.add_conversation({"id": "conv", "title": "Moderation history"}) == "conv"
        for row in rows:
            timestamp = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=row["timestamp"])
            assert db.add_message({**row, "timestamp": timestamp.isoformat()}) == row["id"]
        db.fetches = 0
        get_messages = db.get_messages_for_conversation

        def record_fetch(conversation_id, limit, offset, order, **kwargs):
            assert conversation_id == "conv" and offset == 0
            db.fetches += 1
            return get_messages(conversation_id, limit, offset, order, **kwargs)

        monkeypatch.setattr(db, "get_messages_for_conversation", record_fetch)
        return db

    yield create
    for db in databases:
        db.close_all_connections()
    for backend in backends:
        backend.get_pool().close_all()


def _persisted_row(idx: int, sender: str, content: str) -> dict[str, Any]:
    return {
        "id": f"m{idx}",
        "conversation_id": "conv",
        "sender": sender,
        "content": content,
        "timestamp": idx,
        "images": [],
    }


def test_persisted_history_fixture_never_selects_an_ambient_backend(
    tmp_path,
    monkeypatch,
    persisted_chat_db,
):
    from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB as chacha_module
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

    def reject_ambient(*args, **kwargs):
        raise AssertionError("private history fixture consulted the ambient backend")

    monkeypatch.setattr(chacha_module, "get_content_backend", reject_ambient)
    db = persisted_chat_db([_persisted_row(0, "user", "persisted locally")])
    assert db.backend_type == BackendType.SQLITE
    assert db.db_path.parent == tmp_path
    assert db.get_message_by_id("m0")["content"] == "persisted locally"


class _NoopAuditService:
    async def log_event(self, **_kwargs):
        return None

    async def flush(self, **_kwargs):
        return None


async def _run_moderation(
    request_data,
    chat_db,
    *,
    blocked_substrings: list[str] | None = None,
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
async def test_moderation_skips_resent_history(persisted_chat_db):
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

    moderation = await _run_moderation(_RequestStub(messages, "conv"), persisted_chat_db(rows))

    assert moderation.evaluations == 1


@pytest.mark.asyncio
async def test_moderation_all_when_no_boundary(persisted_chat_db):
    """No persisted overlap -> every user/tool message is still moderated."""
    messages = [
        _MessageStub("user", "q1"),
        _MessageStub("assistant", "a1"),
        _MessageStub("user", "q2"),
        _MessageStub("tool", "tool-result"),
    ]
    db = persisted_chat_db([_persisted_row(0, "user", "unrelated")])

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
async def test_moderation_blocks_prepended_message_when_overlap_start_gt_zero(persisted_chat_db):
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
            persisted_chat_db(rows),
            blocked_substrings=["FORBIDDEN"],
        )
    assert excinfo.value.status_code == 400


@pytest.mark.asyncio
async def test_moderation_all_user_resend_moderates_all_without_db_query(persisted_chat_db):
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
    db = persisted_chat_db(rows)

    moderation = await _run_moderation(_RequestStub(messages, "conv"), db)

    assert db.fetches == 0
    assert moderation.evaluated_texts == ["u1", "u2", "u3"]


@pytest.mark.asyncio
async def test_moderation_history_message_limit_zero_moderates_all_without_db_query(persisted_chat_db):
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
    db = persisted_chat_db(rows)

    moderation = await _run_moderation(
        _RequestStub(messages, "conv", history_message_limit=0),
        db,
    )

    assert db.fetches == 0
    assert moderation.evaluated_texts == ["saved-q", "new-q"]


@pytest.mark.asyncio
async def test_moderation_trailing_tool_message_always_moderated(persisted_chat_db):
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
    db = persisted_chat_db(rows)

    moderation = await _run_moderation(_RequestStub(messages, "conv"), db)

    assert "tool-output" in moderation.evaluated_texts


@pytest.mark.asyncio
async def test_moderation_single_message_short_circuits_without_db_query(persisted_chat_db):
    """Single-message requests never touch chat_db for boundary detection."""
    db = persisted_chat_db([_persisted_row(0, "user", "hello")])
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
    request_kwargs: dict[str, Any],
    extra_mod_kwargs: dict[str, Any],
    persisted_chat_db,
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
    db = persisted_chat_db(rows)

    moderation = await _run_moderation(
        _RequestStub(messages, "conv", **request_kwargs),
        db,
        **extra_mod_kwargs,
    )

    assert db.fetches == 0
    assert moderation.evaluated_texts == ["saved-q", "new-q"]
