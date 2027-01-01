"""Bounded, conditional snapshots of a single owned workspace conversation."""

from datetime import datetime, timezone
from uuid import NAMESPACE_URL, UUID, uuid5

from .owned_workspaces import encoded
from .owned_workspaces import fingerprint as fingerprint

FEATURE = "research_workspace_chat_v1"
ROUTE = "/api/v1/sync/research-workspace-chat"
MAX_BYTES = 4 * 1024 * 1024
MAX_MESSAGES = 4096
DETAILS_FEATURE = "research_workspace_chat_details_v2"
DETAILS_ROUTE = ROUTE + "-details"
CHUNK_BYTES = 256 * 1024
_DETAIL_FIELDS = {"attachments", "tools", "citations"}


def attachment_scope(workspace_id: str, conversation_id: str) -> str:
    """Bind ordered slots to the exact portable parent independently of device IDs."""
    return fingerprint(["research-chat-files-v2", workspace_id, conversation_id])


def version(messages: list[dict]) -> int:
    """Retain the same head for an unchanged text-only graph."""
    return 2 if any(_DETAIL_FIELDS.intersection(m) for m in messages) else 1


def _validate_details(record: dict) -> None:
    from .chat_files import MAX_TOTAL_BYTES, validate_descriptors
    from .research_chat_citations import validate_citations
    from .research_chat_tools import validate_tools

    scope = attachment_scope(record["workspace_id"], record["id"])
    total = 0
    for message in record["messages"]:
        if message["deleted"] and _DETAIL_FIELDS.intersection(message):
            raise ValueError("Deleted messages cannot carry details")
        if "attachments" in message:
            files = message["attachments"]
            validate_descriptors(scope, message["id"], files)
            total += sum(f["size_bytes"] for f in files)
            if total > MAX_TOTAL_BYTES:
                raise ValueError("Workspace conversation attachments exceed the byte limit")
        validate_citations(message)
    validate_tools(record["messages"])


def _token(value: str) -> str:
    if not isinstance(value, str) or not 0 < len(value) <= 1024 or value != value.strip() or "\0" in value:
        raise ValueError("Invalid Research Chat identifier")
    return value


def portable_id(conversation_id: str) -> str:
    """Use the same exchange address on every device while retaining native Chat IDs."""
    return str(uuid5(NAMESPACE_URL, "tldw:research-chat:v1:" + _token(conversation_id)))


def timestamp(value: str | datetime) -> str:
    """Normalize SQLite UTC text and timezone-aware PostgreSQL timestamps."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime):
        raise ValueError("Missing Chat timestamp")
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    try:
        return value.astimezone(timezone.utc).isoformat(timespec="microseconds")
    except OverflowError as exc:
        raise ValueError("Invalid Chat timestamp") from exc


def _check_graph(messages: list[dict]) -> None:
    parents = {}
    previous = None
    for row in messages:
        if not isinstance(row, dict) or row.keys() - _DETAIL_FIELDS != {
            "id",
            "parent_message_id",
            "sender",
            "content",
            "timestamp",
            "deleted",
        }:
            raise ValueError("Invalid Research message fields")
        key = _token(row["id"])
        _token(row["sender"])
        order = timestamp(row["timestamp"]), key
        if key in parents or row["timestamp"] != order[0] or (previous and order <= previous):
            raise ValueError("Invalid Research message order or identity")
        previous = order
        if (
            type(row["deleted"]) is not bool
            or not isinstance(row["content"], str)
            or "\0" in row["content"]
            or (row["deleted"] and row["content"])
        ):
            raise ValueError("Invalid Research message content")
        parent = row["parent_message_id"]
        parents[key] = _token(parent) if parent is not None else None

    # Resolve each edge once. A child can sort before its parent at the same instant.
    resolved = set()
    for start in parents:
        current: str | None = start
        chain = set()
        while current is not None and current not in resolved:
            if current in chain or current not in parents:
                raise ValueError("Cyclic or incomplete Research message graph")
            chain.add(current)
            current = parents[current]
        resolved.update(chain)


def validate_record(record: dict, *, details: bool = False) -> dict:
    """Validate complete conversation revisions before comparing or installing them."""
    if not isinstance(record, dict) or record.keys() != {
        "v",
        "id",
        "workspace_id",
        "title",
        "state",
        "created_at",
        "deleted",
        "messages",
    }:
        raise ValueError("Invalid Research conversation fields")
    _token(record["id"])
    workspace = _token(record["workspace_id"])
    messages = record["messages"]
    if (
        type(record["v"]) is not int
        or record["v"] not in ((1, 2) if details else (1,))
        or type(record["deleted"]) is not bool
        or str(UUID(workspace)) != workspace
        or record["created_at"] != timestamp(record["created_at"])
        or not isinstance(messages, list)
        or len(messages) > MAX_MESSAGES
    ):
        raise ValueError("Invalid Research conversation scope or revision")
    if not record["deleted"] and record["state"] not in ("in-progress", "resolved", "backlog", "non-viable"):
        raise ValueError("Unsupported Research conversation state")
    for field in ("title", "state"):
        value = record[field]
        if value is not None and (not isinstance(value, str) or "\0" in value or record["deleted"]):
            raise ValueError("Invalid Research conversation metadata")
    if record["deleted"] and messages:
        raise ValueError("A deleted conversation cannot carry messages")
    _check_graph(messages)
    if len(encoded(record)) > MAX_BYTES:
        raise ValueError("Research conversation exceeds the exchange limit")
    if record["v"] != version(messages):
        raise ValueError("Research conversation revision does not match its messages")
    if record["v"] == 2:
        _validate_details(record)
    return record
