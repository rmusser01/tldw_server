"""Strict, content-free frozen authority for trusted DSR orchestration."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from tldw_Server_API.app.core.exceptions import TransactionPassthroughError

DSR_CATEGORIES = frozenset({"media_records", "chat_messages", "notes", "audit_events", "embeddings"})
DSR_BLOCK_CODES = frozenset(
    {
        "dsr_category_outcome_unknown",
        "dsr_category_failed",
        "chat_cleanup_blocked",
        "chat_cleanup_unavailable",
        "chat_cleanup_incomplete",
    }
)


class DsrExecutionError(ValueError, TransactionPassthroughError):
    """Fixed safe failure codes survive the repository rollback boundary."""


def _counter(value: Any, *, minimum: int = 0) -> None:
    if type(value) is not int or not minimum <= value <= 2**63 - 1:
        raise DsrExecutionError("dsr_invalid_counter")


def _opaque(value: Any) -> None:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise DsrExecutionError("dsr_invalid_identity")


@dataclass(frozen=True)
class FrozenChatSubject:
    """Original configured store and permanent pool, independent of mutable names."""

    user_id: int
    user_pool_id: str
    client_id: str
    owner_namespace_id: str

    def __post_init__(self) -> None:
        _counter(self.user_id, minimum=1)
        if (
            type(self.user_pool_id) is not str
            or not self.user_pool_id
            or len(self.user_pool_id) > 128
            or type(self.client_id) is not str
            or self.client_id != str(self.user_id)
        ):
            raise DsrExecutionError("dsr_invalid_subject")
        _opaque(self.owner_namespace_id)


def validate_category_outcome(category: str, value: Mapping[str, Any]) -> dict[str, Any]:
    """Accept only bounded acknowledged results, including the paired chat proof."""
    try:
        keys = {"status", "deleted_count"}
        if category == "chat_messages":
            keys |= {"closed_epoch", "completion_id"}
        if not isinstance(value, Mapping) or set(value) != keys or value["status"] not in {"completed", "ok"}:
            raise ValueError
        _counter(value["deleted_count"])
        if category == "chat_messages":
            _counter(value["closed_epoch"], minimum=1)
            _opaque(value["completion_id"])
        return dict(value)
    except (ValueError, TypeError, KeyError):
        raise DsrExecutionError("dsr_invalid_outcome") from None


@dataclass(frozen=True)
class DsrExecutionReceipt:
    """Detached immutable view of one request's retained category CAS state."""

    request_id: int
    execution_id: str
    subject: FrozenChatSubject
    categories: tuple[str, ...]
    revision: int
    state: str
    outcomes: Mapping[str, Mapping[str, Any]]

    def __post_init__(self) -> None:
        _counter(self.request_id, minimum=1)
        _counter(self.revision)
        _opaque(self.execution_id)
        if not isinstance(self.subject, FrozenChatSubject):
            raise DsrExecutionError("dsr_invalid_subject")
        if (
            type(self.categories) not in (list, tuple)
            or not self.categories
            or any(type(key) is not str or key not in DSR_CATEGORIES for key in self.categories)
            or len(set(self.categories)) != len(self.categories)
        ):
            raise DsrExecutionError("dsr_invalid_categories")
        if type(self.state) is not str or self.state not in {"recorded", "executing", "failed", "completed"}:
            raise DsrExecutionError("dsr_invalid_state")
        if not isinstance(self.outcomes, Mapping) or set(self.outcomes) != set(self.categories):
            raise DsrExecutionError("dsr_invalid_outcome")
        outcomes = {}
        for category, value in self.outcomes.items():
            if not isinstance(value, Mapping):
                raise DsrExecutionError("dsr_invalid_outcome")
            state = value.get("state")
            if type(state) is not str:
                raise DsrExecutionError("dsr_invalid_outcome")
            if state in {"pending", "running"}:
                if set(value) != {"state"}:
                    raise DsrExecutionError("dsr_invalid_outcome")
            elif state == "acknowledged":
                validate_category_outcome(category, {key: item for key, item in value.items() if key != "state"})
            elif state == "blocked_unknown":
                if (
                    set(value) != {"state", "code"}
                    or type(value["code"]) is not str
                    or value["code"] not in DSR_BLOCK_CODES
                ):
                    raise DsrExecutionError("dsr_invalid_blocker")
            else:
                raise DsrExecutionError("dsr_invalid_outcome")
            outcomes[category] = MappingProxyType(dict(value))
        states = {value["state"] for value in outcomes.values()}
        if (
            (self.state == "completed" and states != {"acknowledged"})
            or (self.state == "recorded" and states != {"pending"})
            or (self.state == "failed" and "blocked_unknown" not in states)
        ):
            raise DsrExecutionError("dsr_invalid_state")
        object.__setattr__(self, "categories", tuple(self.categories))
        object.__setattr__(self, "outcomes", MappingProxyType(outcomes))


def execution_json(value: Any) -> str:
    """Canonical finite JSON; callers supply validated values."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in items:
        if key in result:
            raise DsrExecutionError("dsr_invalid_receipt")
        result[key] = value
    return result


def execution_receipt_from_row(row: Mapping[str, Any]) -> DsrExecutionReceipt:
    """Fail closed on malformed, duplicate-key, incomplete or unknown-version authority."""
    try:
        if type(row["version"]) is not int or row["version"] != 1:
            raise ValueError
        decoded: dict[str, Any] = {}
        for key, shape in (("subject_json", dict), ("categories_json", list), ("outcomes_json", dict)):
            raw = row[key]
            if type(raw) is not str or len(raw.encode("utf-8")) > 8192:
                raise ValueError
            value = json.loads(raw, object_pairs_hook=_unique_object)
            if type(value) is not shape:
                raise ValueError
            decoded[key] = value
        return DsrExecutionReceipt(
            row["request_id"],
            row["execution_id"],
            FrozenChatSubject(**decoded["subject_json"]),
            tuple(decoded["categories_json"]),
            row["revision"],
            row["state"],
            decoded["outcomes_json"],
        )
    except (ValueError, KeyError, TypeError):
        raise DsrExecutionError("dsr_invalid_receipt") from None
