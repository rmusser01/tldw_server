"""Portable authored fields of an owned named workspace."""

import hashlib
import json

FEATURE = "owned_workspaces_v1"
ROUTE = "/api/v1/sync/owned-workspaces"
MAX_BYTES = 65_536


def encoded(value: object) -> bytes:
    """Encode the bounded JSON used for revision fingerprints and byte limits."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def fingerprint(value: object) -> str:
    """Digest canonical JSON for idempotent requests and bound scan cursors."""
    return "sha256:" + hashlib.sha256(encoded(value)).hexdigest()


def validate_record(record: dict) -> dict:
    """Preserve the native text exactly, or hold the workspace for an author edit."""
    if not isinstance(record, dict) or record.keys() != {"v", "name", "description", "archived"}:
        raise ValueError("Invalid workspace fields")
    if type(record["v"]) is not int or record["v"] != 1 or type(record["archived"]) is not bool:
        raise ValueError("Invalid workspace version or archive state")
    for key in ("name", "description"):
        value = record[key]
        if not isinstance(value, str) or value.strip() != value or "\0" in value:
            raise ValueError("Unrepresentable workspace text")
    if not record["name"] or len(encoded(record)) > MAX_BYTES:
        raise ValueError("Unrepresentable workspace name or size")
    return record
