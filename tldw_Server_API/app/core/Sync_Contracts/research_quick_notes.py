"""Workspace placements of canonical Notes, without note bodies or device-local provenance."""

import re

from .owned_workspaces import encoded
from .research_sources import canonical_id

FEATURE = "research_workspace_quick_notes_v1"
ROUTE = "/api/v1/sync/research-workspace-quick-notes"
MAX_NOTES = 4096
MAX_BYTES = 1 << 20
RESERVED = ("research-source-id:", "research-message-id:")
PROOF = re.compile(r"research-receipt-proof:[0-9a-f]{64}")


def token(value, limit=1024):
    if not isinstance(value, str) or not 0 < len(value) <= limit or value != value.strip() or "\0" in value:
        raise ValueError("Invalid Quick Note identity or tag")
    return value


def validate_link(row):
    if not isinstance(row, dict) or row.keys() != {"note_id", "tags", "sources", "messages"}:
        raise ValueError("Invalid Quick Note membership")
    token(row["note_id"])
    for field, count in (("tags", 50), ("sources", 100), ("messages", 20)):
        values = row[field]
        if not isinstance(values, list) or len(values) > count:
            raise ValueError("Invalid Quick Note reference count")
        for value in values:
            token(value, 200 if field == "tags" else 1024)
            if field == "sources":
                canonical_id(value)
            if field == "tags" and (value.startswith(RESERVED) or PROOF.fullmatch(value)):
                raise ValueError("Unresolved private Research reference")
        keys = [v.casefold() for v in values] if field == "tags" else values
        if len(set(keys)) != len(keys) or values != sorted(values):
            raise ValueError("Quick Note references must be unique and ordered")
    return row


def validate_record(record):
    if (
        not isinstance(record, dict)
        or record.keys() != {"v", "notes"}
        or type(record["v"]) is not int
        or record["v"] != 1
    ):
        raise ValueError("Invalid Quick Notes record")
    rows = record["notes"]
    if not isinstance(rows, list) or len(rows) > MAX_NOTES:
        raise ValueError("Invalid Quick Notes count")
    ids = [validate_link(row)["note_id"] for row in rows]
    if ids != sorted(set(ids)) or len(encoded(record)) > MAX_BYTES:
        raise ValueError("Invalid Quick Notes order or record size")
    return record
